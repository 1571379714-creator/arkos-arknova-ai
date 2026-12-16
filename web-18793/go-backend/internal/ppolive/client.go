// Package ppolive routes eligible live seats to a frozen neural policy.
// The projector sees private State only to form the normal RL observation;
// the Python policy receives only that actor's projected decision/public history.
package ppolive

import (
	"arknova.training/internal/game"
	"arknova.training/internal/server"
	"arknova.training/pkg/legacyfull"
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"sync"
	"syscall"
	"time"
)

type Routes struct {
	Default  bool                         `json:"map0Draft"`
	Selector string                       `json:"selector"`
	Rooms    map[string]map[string]string `json:"rooms"`
}
type pipe struct {
	cmd *exec.Cmd
	in  io.WriteCloser
	out chan []byte
}

func start(args ...string) (*pipe, error) {
	c := exec.Command(args[0], args[1:]...)
	c.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	c.Env = append(os.Environ(), "GOMAXPROCS=1", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1")
	in, e := c.StdinPipe()
	if e != nil {
		return nil, e
	}
	stdout, e := c.StdoutPipe()
	if e != nil {
		return nil, e
	}
	c.Stderr = os.Stderr
	if e = c.Start(); e != nil {
		return nil, e
	}
	p := &pipe{c, in, make(chan []byte, 2)}
	go func() {
		scan := bufio.NewScanner(stdout)
		scan.Buffer(make([]byte, 65536), 32<<20)
		for scan.Scan() {
			p.out <- append([]byte{}, scan.Bytes()...)
		}
		close(p.out)
		c.Wait()
	}()
	return p, nil
}
func (p *pipe) receive() (map[string]json.RawMessage, error) {
	select {
	case raw, ok := <-p.out:
		if !ok {
			return nil, fmt.Errorf("u180 inference process exited")
		}
		var ans map[string]json.RawMessage
		if e := json.Unmarshal(raw, &ans); e != nil {
			return nil, e
		}
		if s := ans["error"]; s != nil {
			return nil, fmt.Errorf("u180: %s", s)
		}
		return ans, nil
	case <-time.After(30 * time.Second):
		p.cmd.Process.Kill()
		return nil, fmt.Errorf("u180 inference timed out")
	}
}
func (p *pipe) ask(v any) (map[string]json.RawMessage, error) {
	b, e := json.Marshal(v)
	if e != nil {
		return nil, e
	}
	if _, e = p.in.Write(append(b, '\n')); e != nil {
		return nil, e
	}
	return p.receive()
}
func (p *pipe) close() {
	if p != nil {
		p.in.Close()
		p.cmd.Process.Kill()
	}
}

type Client struct {
	mu               sync.Mutex
	root, python     string
	observer, policy *pipe
}

func New(root, python string) *Client { return &Client{root: root, python: python} }
func (c *Client) Eligible(ctx server.BotContext, who int) (bool, string, error) {
	if who < 0 || who >= len(ctx.State.Players) || ctx.State.Players[who].MapID != "0" || ctx.State.Options.ActionCards != "draft" || len(ctx.State.Options.PromoPacks) != 0 {
		return false, "", nil
	}
	b, e := os.ReadFile(filepath.Join(c.root, "routes.json"))
	if e != nil {
		return false, "", e
	}
	var r Routes
	if e = json.Unmarshal(b, &r); e != nil {
		return false, "", e
	}
	enabled := r.Default
	if seats := r.Rooms[ctx.Code]; seats != nil {
		if policy, ok := seats[fmt.Sprint(who+1)]; ok {
			if policy != "u180" && policy != "legacy-full" {
				return false, "", fmt.Errorf("unknown seat policy")
			}
			enabled = policy == "u180"
		}
	}
	if r.Selector == "" {
		r.Selector = "root-majority"
	}
	if r.Selector != "flat" && r.Selector != "root-majority" && r.Selector != "root-marginal" {
		return false, "", fmt.Errorf("unknown u180 selector")
	}
	return enabled, r.Selector, nil
}
func (c *Client) Close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.observer.close()
	c.policy.close()
	c.observer = nil
	c.policy = nil
}

func publicHistory(ctx server.BotContext, d map[string]any) {
	n := len(ctx.State.Players)
	known := make([]map[string]bool, n)
	acquired := make([]map[string]bool, n)
	last := make([]string, n)
	for i := range known {
		known[i] = map[string]bool{}
		acquired[i] = map[string]bool{}
	}
	for step := 1; step < len(ctx.History); step++ {
		pre, post := ctx.History[step-1], ctx.History[step]
		pub := map[string]bool{}
		for _, id := range append(append([]string{}, pre.Display...), pre.Revealed...) {
			pub[id] = true
		}
		for seat := 0; seat < n; seat++ {
			before, after := map[string]bool{}, map[string]bool{}
			for _, id := range pre.Players[seat].Hand {
				before[id] = true
			}
			for _, id := range post.Players[seat].Hand {
				after[id] = true
				if !before[id] && pub[id] {
					known[seat][id] = true
					acquired[seat][id] = true
				}
			}
			for id := range known[seat] {
				if !after[id] {
					delete(known[seat], id)
				}
			}
		}
	}
	for _, ev := range ctx.Events {
		if ev.Command.Kind == "action" && ev.Command.Player >= 0 && ev.Command.Player < n {
			last[ev.Command.Player] = ev.Command.Action
		}
	}
	v := d["observation"].(map[string]any)
	v["history"] = map[string]any{"discards": ctx.State.Discard, "lastAction": last}
	players := v["players"].([]any)
	for seat := range known {
		h, a := []string{}, []string{}
		for id := range known[seat] {
			h = append(h, id)
		}
		for id := range acquired[seat] {
			a = append(a, id)
		}
		sort.Strings(h)
		sort.Strings(a)
		p := players[seat].(map[string]any)
		p["knownHand"] = h
		p["knownAcquired"] = a
	}
}

func (c *Client) Advice(ctx server.BotContext, who, limit int) (game.Advice, error) {
	eligible, selector, e := c.Eligible(ctx, who)
	if e != nil {
		return game.Advice{}, e
	}
	if !eligible {
		if ctx.Recovery {
			return game.StrategyRepairAdvice(ctx.State, who)
		}
		return legacyfull.Advice(ctx.State, who, limit)
	}
	if r := ctx.State.Resolution; r != nil && r.Action == "venom_repair" {
		return game.Advice{Player: who, Turn: ctx.State.Turn, Method: "ppo-r4-u180", NeedsUndo: true}, nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.policy == nil {
		c.observer, e = start(filepath.Join(c.root, "live-observe.exe"))
		if e != nil {
			return game.Advice{}, e
		}
		c.policy, e = start(c.python, "-X", "utf8", "-u", filepath.Join(c.root, "policy_worker.py"))
		if e != nil {
			c.observer.close()
			c.observer = nil
			return game.Advice{}, e
		}
		if _, e = c.policy.receive(); e != nil {
			return game.Advice{}, e
		}
	}
	reply, e := c.observer.ask(map[string]any{"state": ctx.State})
	if e != nil {
		return game.Advice{}, e
	}
	var cmd game.Command
	prob := 1.0
	for step := 0; step < 80; step++ {
		if raw := reply["command"]; raw != nil {
			if e = json.Unmarshal(raw, &cmd); e != nil {
				return game.Advice{}, e
			}
			break
		}
		var d map[string]any
		if e = json.Unmarshal(reply["decision"], &d); e != nil {
			return game.Advice{}, e
		}
		publicHistory(ctx, d)
		picked, err := c.policy.ask(map[string]any{"decision": d, "selector": selector})
		if err != nil {
			return game.Advice{}, err
		}
		var index int
		if e = json.Unmarshal(picked["index"], &index); e != nil {
			return game.Advice{}, e
		}
		json.Unmarshal(picked["probability"], &prob)
		var candidates []game.Command
		if e = json.Unmarshal(mustJSON(d["candidates"]), &candidates); e != nil {
			return game.Advice{}, e
		}
		if index < 0 || index >= len(candidates) {
			return game.Advice{}, fmt.Errorf("u180 candidate index out of range")
		}
		cmd = candidates[index]
		if cmd.Kind != "rlParameter" {
			break
		}
		reply, e = c.observer.ask(map[string]any{"parameter": cmd})
		if e != nil {
			return game.Advice{}, e
		}
	}
	if cmd.Kind == "rlParameter" || cmd.Kind == "" {
		return game.Advice{}, fmt.Errorf("u180 parameter chain incomplete")
	}
	if _, e = game.Apply(ctx.State, cmd); e != nil {
		return game.Advice{}, fmt.Errorf("u180 selected command rejected by live rules: %w", e)
	}
	audit := map[string]any{"time": time.Now().Format(time.RFC3339), "room": ctx.Code, "seat": who + 1, "seq": len(ctx.Events), "model": "PPO R4 u180 raw", "selector": selector, "probability": prob, "command": cmd}
	if f, err := os.OpenFile(filepath.Join(c.root, "decisions.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600); err == nil {
		json.NewEncoder(f).Encode(audit)
		f.Close()
	}
	return game.Advice{Player: who, Turn: ctx.State.Turn, Method: "ppo-r4-u180-" + selector, Recommendations: []game.StrategyRecommendation{{Command: cmd, Label: "PPO R4 u180", Score: prob, Reasons: []string{"冻结神经网络独立推理；此数值是概率，不是走法收益。"}}}}, nil
}
func mustJSON(x any) []byte { b, _ := json.Marshal(x); return b }
