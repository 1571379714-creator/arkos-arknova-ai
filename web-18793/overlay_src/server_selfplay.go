package server

import (
	"arknova.training/internal/game"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Bot identity is explicit: a configuration name is not evidence of executable
// implementation, benchmark performance, or learned strength.
type BotInfo struct {
	ID      string `json:"id"`
	Name    string `json:"name"`
	Source  string `json:"source,omitempty"`
	SHA256  string `json:"sha256,omitempty"`
	Warning string `json:"warning,omitempty"`
}
type BotAdvisor func(*game.State, int, int) (game.Advice, error)

func (s *Server) advise(st *game.State, who, limit int) (game.Advice, error) {
	if s.botAdvice == nil {
		return game.StrategyAdvice(st, who, limit)
	}
	return s.botAdvice(st, who, limit)
}

type SelfPlay struct {
	sync.Mutex
	root    string
	bot     BotInfo
	advisor BotAdvisor
	room    *Room
	writer  *Server
	id      string
	phase   string
	started string
	updated string
	err     string
}
type selfplayRequest struct {
	Players     int    `json:"players"`
	Map         string `json:"map"`
	Ruleset     string `json:"ruleset"`
	ActionCards string `json:"actionCards"`
	Seed        uint64 `json:"seed"`
}

// EnableSelfPlay installs a separate synthetic journal writer. Human rooms and
// their save directory are never passed to this writer. Called before serving.
func (s *Server) EnableSelfPlay(root string) error {
	abs, err := filepath.Abs(root)
	if err != nil {
		return err
	}
	saves, err := filepath.Abs(s.saves)
	if err != nil {
		return err
	}
	rel, err := filepath.Rel(saves, abs)
	if err != nil || rel == "." || rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return errors.New("自战目录必须在真人存档目录之外")
	}
	if err = os.MkdirAll(abs, 0700); err != nil {
		return err
	}
	s.selfplay = &SelfPlay{root: abs, bot: s.botInfo, advisor: s.botAdvice, phase: "idle"}
	return nil
}

func isLoopbackIPList(raw string) bool {
	for _, part := range strings.Split(raw, ",") {
		s := strings.TrimSpace(part)
		if s == "" {
			return false
		}
		if h, _, err := net.SplitHostPort(s); err == nil {
			s = h
		}
		ip := net.ParseIP(strings.Trim(s, "[]"))
		if ip == nil || !ip.IsLoopback() {
			return false
		}
	}
	return true
}

func isLoopbackHostList(raw string) bool {
	for _, part := range strings.Split(raw, ",") {
		s := strings.TrimSpace(strings.ToLower(part))
		if s == "" {
			return false
		}
		if h, _, err := net.SplitHostPort(s); err == nil {
			s = h
		}
		s = strings.Trim(s, "[]")
		if s == "localhost" {
			continue
		}
		ip := net.ParseIP(s)
		if ip == nil || !ip.IsLoopback() {
			return false
		}
	}
	return true
}

// RT-48 / RT-69: Harden loopback check against reverse-proxy / tunnel forwarding & Host spoofing,
// while permitting verified pure-loopback local Vite proxy traffic (127.0.0.1:18795 -> 127.0.0.1:18796).
func localSelfplayRequest(r *http.Request, mutation bool) bool {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return false
	}
	ip := net.ParseIP(host)
	if ip == nil || !ip.IsLoopback() {
		return false
	}
	// Reject external / tunnel / RFC-7239 proxied traffic (inspect ALL header values against duplicate-header smuggling).
	for _, hdr := range []string{"CF-Connecting-IP", "CF-Ray", "True-Client-IP", "Forwarded"} {
		for _, v := range r.Header.Values(hdr) {
			if strings.TrimSpace(v) != "" {
				return false
			}
		}
	}
	for _, xff := range r.Header.Values("X-Forwarded-For") {
		if strings.TrimSpace(xff) != "" && !isLoopbackIPList(xff) {
			return false
		}
	}
	for _, xri := range r.Header.Values("X-Real-IP") {
		if strings.TrimSpace(xri) != "" && !isLoopbackIPList(xri) {
			return false
		}
	}
	for _, xfh := range r.Header.Values("X-Forwarded-Host") {
		if strings.TrimSpace(xfh) != "" && !isLoopbackHostList(xfh) {
			return false
		}
	}
	if !isLoopbackHostList(r.Host) {
		return false
	}
	if mutation {
		if r.Header.Get("Sec-Fetch-Site") == "cross-site" {
			return false
		}
		if origin := r.Header.Get("Origin"); origin != "" {
			u, err := url.Parse(origin)
			if err != nil || u.Host != r.Host || (u.Scheme != "http" && u.Scheme != "https") {
				return false
			}
		}
		if !strings.HasPrefix(r.Header.Get("Content-Type"), "application/json") {
			return false
		}
	}
	return true
}
func (s *Server) requireSelfplay(w http.ResponseWriter, r *http.Request, mutation bool) *SelfPlay {
	if !localSelfplayRequest(r, mutation) {
		sendError(w, 403, errors.New("自战控制和双方观战信息仅允许本机同源访问"))
		return nil
	}
	if s.selfplay == nil {
		sendError(w, 404, errors.New("此服务未开启自战观战"))
		return nil
	}
	return s.selfplay
}

func (s *Server) selfplayState(w http.ResponseWriter, r *http.Request) {
	p := s.requireSelfplay(w, r, false)
	if p == nil {
		return
	}
	p.Lock()
	defer p.Unlock()
	send(w, 200, p.statusLocked())
}
func (p *SelfPlay) statusLocked() map[string]any {
	state := map[string]any{"enabled": true, "bot": p.bot, "id": p.id, "phase": p.phase, "startedAt": p.started, "updatedAt": p.updated, "error": p.err, "training": false}
	if p.room != nil {
		p.room.Lock()
		state["steps"] = len(p.room.Events)
		state["players"] = len(p.room.State.Players)
		p.room.Unlock()
	}
	return state
}
func (s *Server) startSelfplay(w http.ResponseWriter, r *http.Request) {
	p := s.requireSelfplay(w, r, true)
	if p == nil {
		return
	}
	var in selfplayRequest
	if !read(w, r, &in) {
		return
	}
	if in.Players == 0 {
		in.Players = 2
	}
	if in.Players < 2 || in.Players > 4 {
		sendError(w, 400, errors.New("自战人数须为2–4"))
		return
	}
	if in.Map == "" {
		in.Map = "0"
	}
	if in.Ruleset == "" {
		in.Ruleset = "marine"
	}
	if in.ActionCards == "" {
		in.ActionCards = "draft"
	}
	if in.Seed == 0 {
		var b [8]byte
		if _, e := rand.Read(b[:]); e != nil {
			sendError(w, 500, e)
			return
		}
		in.Seed = binary.LittleEndian.Uint64(b[:]) & ((1 << 53) - 1)
	}
	names := make([]string, in.Players)
	maps := make([]string, in.Players)
	for i := range names {
		names[i] = fmt.Sprintf("AI %d", i+1)
		maps[i] = in.Map
	}
	options, e := game.NormalizeOptions(game.GameOptions{PlayMode: "early-access", RulesProfile: "bga", Ruleset: in.Ruleset, ActionCards: in.ActionCards, MapMode: "chosen", Maps: maps, AllowDuplicateMaps: true}, in.Players)
	if e != nil {
		sendError(w, 400, e)
		return
	}
	if e = game.ValidateEarlyAccess(options, in.Players); e != nil {
		sendError(w, 400, e)
		return
	}
	st, e := game.NewConfigured(names, in.Seed, options)
	if e != nil {
		sendError(w, 400, e)
		return
	}
	p.Lock()
	defer p.Unlock()
	if p.phase == "running" || p.phase == "stopping" {
		sendError(w, 409, errors.New("已有自战正在运行；请先停止"))
		return
	}
	id := "selfplay-" + time.Now().Format("20060102-150405") + "-" + randomToken(4)
	dir := filepath.Join(p.root, id)
	if e = os.Mkdir(dir, 0700); e != nil {
		sendError(w, 500, e)
		return
	}
	room := &Room{Record: Record{InitialReputation: newInitialReputation(), UpgradeRulesFromSeq: newUpgradeRuleEpoch(), Code: strings.ToUpper(randomToken(4)), Capacity: in.Players, Seed: in.Seed, Options: options, Version: game.RulesVersion, ContentHash: game.ContentHash(), Started: true, Requests: map[string]int{}}, State: st, History: []*game.State{st}, subscribers: map[chan struct{}]bool{}}
	for i := range names {
		room.Seats = append(room.Seats, Seat{names[i], hash(randomToken(32))})
		room.BotSeats = append(room.BotSeats, i)
	}
	writer := &Server{saves: dir, botDelay: 40 * time.Millisecond, botAdvice: p.advisor, botInfo: p.bot}
	if e = writer.save(room); e != nil {
		sendError(w, 500, e)
		return
	}
	manifest := map[string]any{"id": id, "kind": "selfplay-observation-not-training", "bot": p.bot, "seed": in.Seed, "options": options, "players": in.Players, "initialReputation": game.InitialReputation, "reputationRuleId": game.ReputationRuleID, "rulesVersion": game.RulesVersion, "contentHash": game.ContentHash(), "startedAt": time.Now().UTC().Format(time.RFC3339Nano)}
	if e = writeSelfplayJSON(filepath.Join(dir, "manifest.json"), manifest); e != nil {
		sendError(w, 500, e)
		return
	}
	p.id = id
	p.room = room
	p.writer = writer
	p.phase = "running"
	p.err = ""
	p.started = time.Now().UTC().Format(time.RFC3339Nano)
	p.updated = p.started
	room.Lock()
	writer.scheduleBotLocked(room)
	room.Unlock()
	go p.watch(room, dir)
	send(w, 201, p.statusLocked())
}
func writeSelfplayJSON(path string, v any) error {
	b, e := json.MarshalIndent(v, "", "  ")
	if e != nil {
		return e
	}
	if e = os.WriteFile(path+".tmp", b, 0600); e != nil {
		return e
	}
	return replaceJournal(path+".tmp", path)
}
func (p *SelfPlay) watch(room *Room, dir string) {
	ticker := time.NewTicker(150 * time.Millisecond)
	defer ticker.Stop()
	for range ticker.C {
		p.Lock()
		room.Lock()
		p.updated = time.Now().UTC().Format(time.RFC3339Nano)
		if len(room.Events) >= 6000 {
			room.botStop = true
			p.err = "达到6000次子决策保护上限；记录为截断，不作完局"
		}
		done := !room.botRunning
		if !done {
			room.Unlock()
			p.Unlock()
			continue
		}
		switch {
		case room.State.Phase == "ended":
			p.phase = "completed"
		case room.botError != "":
			p.phase = "failed"
			p.err = room.botError
		default:
			p.phase = "stopped"
		}
		var rewards []int
		if p.phase == "completed" {
			var e error
			rewards, e = room.State.TerminalRewards()
			if e != nil {
				p.phase = "failed"
				p.err = e.Error()
			}
		}
		scores := []int{}
		turns := []int{}
		for _, pl := range room.State.Players {
			scores = append(scores, pl.Score)
			turns = append(turns, pl.TurnsTaken)
		}
		summary := map[string]any{"id": p.id, "phase": p.phase, "error": p.err, "subdecisions": len(room.Events), "scores": scores, "ownTurns": turns, "terminalRewards": rewards, "finishedAt": p.updated, "bot": p.bot, "training": false}
		room.Unlock()
		if e := writeSelfplayJSON(filepath.Join(dir, "summary.json"), summary); e != nil {
			p.phase = "failed"
			p.err = "保存自战结果失败：" + e.Error()
		}
		p.Unlock()
		return
	}
}
func (s *Server) stopSelfplay(w http.ResponseWriter, r *http.Request) {
	p := s.requireSelfplay(w, r, true)
	if p == nil {
		return
	}
	var in struct{}
	if !read(w, r, &in) {
		return
	}
	p.Lock()
	defer p.Unlock()
	if p.room != nil && p.phase == "running" {
		p.room.Lock()
		p.room.botStop = true
		p.room.Unlock()
		p.phase = "stopping"
	}
	send(w, 200, p.statusLocked())
}
func (s *Server) selfplayTraining(w http.ResponseWriter, r *http.Request) {
	p := s.requireSelfplay(w, r, false)
	if p == nil {
		return
	}
	p.Lock()
	defer p.Unlock()
	frames := []map[string]any{}
	results := []map[string]any{}
	active, completed, failed := 0, 0, 0
	if p.phase == "running" || p.phase == "stopping" {
		active = 1
	}
	if p.phase == "completed" {
		completed = 1
	}
	if p.phase == "failed" {
		failed = 1
	}
	if p.room != nil {
		room := p.room
		room.Lock()
		views := make([]game.View, len(room.State.Players))
		for i := range views {
			views[i] = room.State.Project(i)
		}
		frame := map[string]any{"id": p.id, "seed": room.Seed, "ruleset": room.State.Ruleset, "map": room.State.Players[0].MapID, "policySeat": 0, "step": len(room.Events), "updatedAt": p.updated, "finished": active == 0, "error": p.err, "views": views}
		frames = append(frames, frame)
		if completed == 1 {
			scores := []int{}
			players := []map[string]any{}
			for i, pl := range room.State.Players {
				scores = append(scores, pl.Score)
				players = append(players, map[string]any{"seat": i, "ownTurns": pl.TurnsTaken, "score": pl.Score})
			}
			rewards, _ := room.State.TerminalRewards()
			result := "draw"
			if len(rewards) > 0 && rewards[0] > 0 {
				result = "win"
			} else if len(rewards) > 0 && rewards[0] < 0 {
				result = "loss"
			}
			results = append(results, map[string]any{"id": p.id, "seed": room.Seed, "ruleset": room.State.Ruleset, "map": room.State.Players[0].MapID, "policySeat": 0, "scores": scores, "players": players, "terminalRewards": rewards, "result": result, "finishedAt": p.updated})
		}
		room.Unlock()
	}
	send(w, 200, map[string]any{"selfplay": p.statusLocked(), "status": map[string]any{"state": p.phase, "completed": completed, "total": 1, "active": active, "failed": failed}, "summary": map[string]any{"games": completed, "errors": failed}, "snapshots": frames, "recentGames": results, "updatedAt": p.updated, "experiment": p.bot.Name + " · 自战观战"})
}
