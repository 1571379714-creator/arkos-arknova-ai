package server

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	pathpkg "path"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"arknova.training/internal/game"
	"github.com/gorilla/websocket"
)

type Seat struct {
	Name string `json:"name"`
	Hash string `json:"hash"`
}

type Record struct {
	PythonMergeEffects  bool             `json:"pythonMergeEffects,omitempty"`
	Engine              string           `json:"engine,omitempty"`
	BotPolicy           string           `json:"botPolicy,omitempty"`
	BotBudget           string           `json:"botBudget,omitempty"`
	BotCompute          string           `json:"botCompute,omitempty"`
	AiAssist            map[int]bool     `json:"aiAssist,omitempty"`
	AiAssistMuted       map[int]string   `json:"aiAssistMuted,omitempty"`
	ExamSeats           map[int]bool     `json:"examSeats,omitempty"`
	ForceUndoUsed       map[int]bool     `json:"forceUndoUsed,omitempty"`
	InitialReputation   *int             `json:"initialReputation,omitempty"`
	UpgradeRulesFromSeq *int             `json:"upgradeRulesFromSeq,omitempty"`
	UpgradeRepairs      []UpgradeRepair  `json:"upgradeRepairs,omitempty"`
	TimeoutSeconds      int              `json:"timeoutSeconds,omitempty"`
	DecisionClock       *DecisionClock   `json:"decisionClock,omitempty"`
	DecisionTimings     []DecisionTiming `json:"decisionTimings,omitempty"`
	HostHash            string           `json:"hostHash,omitempty"`
	Spectators          []Seat           `json:"spectators,omitempty"`
	BotSeats            []int            `json:"botSeats,omitempty"`
	TurnClock           *TurnClock       `json:"turnClock,omitempty"`
	Options             game.GameOptions `json:"options"`
	ConfigRevision      int              `json:"configRevision"`
	Exercise            string           `json:"exercise,omitempty"`
	ContentHash         string           `json:"contentHash"`
	Version             int              `json:"version"`
	Code                string           `json:"code"`
	Capacity            int              `json:"capacity"`
	Seed                uint64           `json:"seed"`
	Seats               []Seat           `json:"seats"`
	Events              []game.Event     `json:"events"`
	Started             bool             `json:"started"`
	Requests            map[string]int   `json:"requests"`
}

type Room struct {
	sync.Mutex
	Record
	State                 *game.State
	History               []*game.State
	pyWorker              *PyWorker
	subscribers           map[chan struct{}]bool
	timeoutTimer          *time.Timer
	botRunning            bool
	botStartedAt          int64
	botError              string
	botStop               bool
	aiAssistRunning       bool
	aiAssistVisual        *AiAssistVisual
	reviewCache           map[int]TrainingAnalysis
	deviceTickets         map[int]deviceTicket
	lastExecutedAction    *ExecutedAction
	recentExecutedActions []ExecutedAction
	pyRebuildMu           sync.Mutex
	pyBuiltGen            uint64
	pyBuiltSeq            int
	legalOptsCacheSeq     int
	legalOptsCache        map[int][]PyLegalOption
	undoCacheSeq          int
	undoCache             map[int]UndoStatus
	forceUndoReq          *ForceUndoRequest
	forceUndoNotice       *ForceUndoNotice
	lastAccessUnix        atomic.Int64
}

func (r *Room) touchAccess() {
	if r != nil {
		r.lastAccessUnix.Store(time.Now().Unix())
	}
}

func (r *Room) invalidatePyCachesLocked() {
	if r == nil {
		return
	}
	r.legalOptsCache = nil
	r.undoCache = nil
}

func shouldAutoRebuildAndRetry(pw *PyWorker, genBefore uint64, err error) bool {
	if pw == nil || err == nil {
		return false
	}
	msg := err.Error()
	if strings.Contains(msg, "超时") {
		return false
	}
	return pw.Gen() != genBefore || strings.Contains(msg, "未找到房间") || strings.Contains(msg, "序号不一致") || strings.Contains(msg, "序号落后")
}

func (r *Room) ensurePyRoomLocked(pw *PyWorker) error {
	if r == nil || !r.Started || normalizedRoomEngine(r.Engine) != "python" {
		return nil
	}
	if pw == nil {
		pw = r.pyWorker
	}
	if pw == nil {
		return errors.New("Python worker 未初始化")
	}
	r.pyWorker = pw
	curGen := pw.Gen()
	curSeq := len(r.Events)
	if curGen != 0 && r.pyBuiltGen == curGen && r.pyBuiltSeq == curSeq && len(r.History) == curSeq+1 {
		return nil
	}
	hs, stale, err := pw.RebuildRoomEx(r.Code, r.Seed, roomSeatNames(r), r.Options, r.Events, r.PythonMergeEffects, false)
	if err != nil {
		return err
	}
	if !stale {
		r.History = hs
		if len(hs) > 0 {
			r.State = hs[len(hs)-1]
		}
		r.pyBuiltGen = pw.Gen()
		r.pyBuiltSeq = curSeq
		r.invalidatePyCachesLocked()
	}
	return nil
}

// RT-61: Serialized lock-free rebuild helper (NEVER call while holding r.Lock()).
// Acquires r.pyRebuildMu -> brief r.Lock() -> IPC outside r.Lock() -> brief r.Lock() commit.
// Combined with Python monotonic seq guard, eliminates TOCTOU state rollback completely.
func (r *Room) ensurePyRoomUnlocked(pw *PyWorker) error {
	if r == nil || pw == nil {
		return errors.New("Python worker 未初始化")
	}
	r.pyRebuildMu.Lock()
	defer r.pyRebuildMu.Unlock()

	r.Lock()
	if !r.Started || normalizedRoomEngine(r.Engine) != "python" {
		r.Unlock()
		return nil
	}
	curGen := pw.Gen()
	seq := len(r.Events)
	if curGen != 0 && r.pyBuiltGen == curGen && r.pyBuiltSeq == seq && len(r.History) == seq+1 {
		r.Unlock()
		return nil
	}
	code := r.Code
	seed := r.Seed
	names := roomSeatNames(r)
	opts := r.Options
	evs := append([]game.Event{}, r.Events...)
	merge := r.PythonMergeEffects
	r.Unlock()

	hs, stale, err := pw.RebuildRoomEx(code, seed, names, opts, evs, merge, false)
	if err != nil {
		return err
	}
	genAfter := pw.Gen()
	r.Lock()
	if !stale && len(r.Events) == seq {
		r.History = hs
		if len(hs) > 0 {
			r.State = hs[len(hs)-1]
		}
		r.pyBuiltGen = genAfter
		r.pyBuiltSeq = seq
		r.invalidatePyCachesLocked()
	}
	r.Unlock()
	return nil
}

type ExecutedAction struct {
	Seq          int    `json:"seq"`
	Player       int    `json:"player"`
	PyKey        string `json:"pyKey"`
	OptionIndex  int    `json:"optionIndex"`
	FrameKind    string `json:"frameKind,omitempty"`
	TotalOptions int    `json:"totalOptions,omitempty"`
	Private      bool   `json:"private,omitempty"`
}

// RT-58: Strictly scope ExecutedAction receipts to the acting seat (`you == act.Player`).
// Opponents and spectators (`you < 0`) NEVER receive another player's raw `pyKey`, card IDs,
// or option indices across action_draft, setup_keep, discard_final, discard_hand, ab_pick,
// ab_resist, ab_pouch, marine_pouch, marine_adapt, map_store_card, or any other frame.
func sanitizeExecutedActionForViewer(act *ExecutedAction, you int) *ExecutedAction {
	if act == nil || you < 0 || act.Player != you {
		return nil
	}
	cp := *act
	return &cp
}

func (r *Room) recordExecutedAction(act *ExecutedAction) {
	if r == nil || act == nil || act.PyKey == "" {
		return
	}
	cp := *act
	r.lastExecutedAction = &cp
	r.recentExecutedActions = append(r.recentExecutedActions, cp)
	if len(r.recentExecutedActions) > 16 {
		r.recentExecutedActions = append([]ExecutedAction(nil), r.recentExecutedActions[len(r.recentExecutedActions)-16:]...)
	}
}

type StagingConfig struct {
	BackendID     string
	Saves         string
	Web           string
	Assets        string
	Advisor       BotAdvisor
	Info          BotInfo
	ResumeBots    bool
	BotDelay      time.Duration
	PyPython      string
	PyWorkerPath  string
	DefaultEngine string
	U180Eligible  func(BotContext, int) (bool, string, error)
	U180Advisor   ContextBotAdvisor
}

type Server struct {
	sync.Mutex
	maintenance            atomic.Bool
	backendID              string
	rooms                  map[string]*Room
	saves                  string
	mux                    *http.ServeMux
	loadErrors             []string
	botDelay               time.Duration
	botAdvice              BotAdvisor
	contextBotAdvice       ContextBotAdvisor
	u180Eligible           func(BotContext, int) (bool, string, error)
	u180Advisor            ContextBotAdvisor
	pyWorker               *PyWorker
	pyPython               string
	pyWorkerPath           string
	analysisInitMu         sync.Mutex
	analysisWorker         *PyWorker
	defaultEngine          string
	botInfo                BotInfo
	selfplay               *SelfPlay
	allowUnverifiedFixture bool
	exerciseTTL            time.Duration
	stopCleanupCh          chan struct{}
	stopCleanupOnce        sync.Once
}

type PyLegalOption struct {
	Index int    `json:"index"`
	Key   any    `json:"key"`
	PyKey string `json:"pyKey,omitempty"`
	Label string `json:"label"`
}

type PyHBridgeCandidate struct {
	Command game.Command `json:"command"`
	Summary string       `json:"summary"`
}

type AiAssistVisual struct {
	Seq         int    `json:"seq"`
	Seat        int    `json:"seat"`
	Phase       string `json:"phase"`
	FrameKind   string `json:"frameKind,omitempty"`
	CardID      string `json:"cardId,omitempty"`
	EffectIndex int    `json:"effectIndex"`
	ButtonHint  string `json:"buttonHint,omitempty"`
	Label       string `json:"label,omitempty"`
	Nonce       int64  `json:"nonce"`
}

type Envelope struct {
	Engine                string              `json:"engine"`
	BotPolicy             string              `json:"botPolicy"`
	BotBudget             string              `json:"botBudget,omitempty"`
	BotCompute            string              `json:"botCompute,omitempty"`
	PyLegalOptions        []PyLegalOption     `json:"pyLegalOptions,omitempty"`
	LastExecutedAction    *ExecutedAction     `json:"lastExecutedAction,omitempty"`
	RecentExecutedActions []ExecutedAction    `json:"recentExecutedActions,omitempty"`
	AiAssistEnabled       bool                `json:"aiAssistEnabled"`
	AiAssistMuted         bool                `json:"aiAssistMuted,omitempty"`
	AiAssistVisual        *AiAssistVisual     `json:"aiAssistVisual,omitempty"`
	ExamMode              bool                `json:"examMode,omitempty"`
	ForceUndoUsed         bool                `json:"forceUndoUsed,omitempty"`
	ForceUndo             *ForceUndoView      `json:"forceUndo,omitempty"`
	TimeoutSeconds        int                 `json:"timeoutSeconds"`
	IsHost         bool                `json:"isHost"`
	Role           string              `json:"role"`
	Seats          []SeatView          `json:"seats"`
	Spectators     []SpectatorView     `json:"spectators"`
	BotSeats       []int               `json:"botSeats"`
	BotStatus      *BotStatus          `json:"botStatus,omitempty"`
	TurnClock      *TurnClock          `json:"turnClock,omitempty"`
	Journal        []game.JournalEntry `json:"journal"`
	Undo           UndoStatus          `json:"undo"`
	Options        game.GameOptions    `json:"options"`
	ConfigRevision int                 `json:"configRevision"`
	Code           string              `json:"code"`
	Capacity       int                 `json:"capacity"`
	Names          []string            `json:"names"`
	Started        bool                `json:"started"`
	Seq            int                 `json:"seq"`
	State          *game.View          `json:"state,omitempty"`
	You            int                 `json:"you"`
}

var codePattern = regexp.MustCompile(`^[A-F0-9]{8}$`)

func normalizedRoomEngine(raw string) string {
	if strings.EqualFold(strings.TrimSpace(raw), "python") {
		return "python"
	}
	return "go"
}

func normalizedBotPolicy(eng, raw string) string {
	p := strings.ToLower(strings.TrimSpace(raw))
	if p == "" {
		if eng == "python" {
			return "python-ppo"
		}
		return "go-h"
	}
	return p
}

func isValidBotBudget(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "none", "fast", "standard", "deep", "low", "medium", "high", "max", "ultra",
		"greedy", "light", "macrofast", "macropro", "v43_fast", "v43_pro", "studentt_v64",
		"v43_titan", "titan", "gen4_titan", "v43",
		"v10_light", "v10_fast", "v10_pro", "v10_apex", "v10",
		"v10_light_mp", "v10_fast_mp", "v10_pro_mp", "v10_apex_mp":
		return true
	default:
		return false
	}
}

func normalizedBotBudget(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "low", "fast", "greedy", "none":
		return "low"
	case "medium", "light", "macrofast", "v10_light", "v10_light_mp":
		return "medium"
	case "high", "standard", "macropro", "v43_fast", "v10_fast", "v10_fast_mp":
		return "high"
	case "max", "v43_pro", "studentt_v64", "v10_pro", "v10_pro_mp":
		return "max"
	case "ultra", "deep", "v43_titan", "titan", "gen4_titan", "v43", "v10_apex", "v10_apex_mp", "v10":
		return "ultra"
	default:
		// RT-31: Never silently escalate empty/unknown budget to the slowest `ultra` tier.
		return "high"
	}
}

func normalizedBotCompute(raw string) string {
	if strings.EqualFold(strings.TrimSpace(raw), "cpu") {
		return "cpu"
	}
	return "gpu"
}

func normalizeEnginePolicy(rawEng, rawPol string) (string, string, error) {
	engTrim := strings.ToLower(strings.TrimSpace(rawEng))
	if engTrim == "" {
		engTrim = "go"
	}
	if engTrim != "go" && engTrim != "python" {
		return "", "", fmt.Errorf("未知引擎类型 %q（仅支持 go 或 python）", rawEng)
	}
	pol := normalizedBotPolicy(engTrim, rawPol)
	switch engTrim {
	case "go":
		if pol != "go-h" && pol != "go-u180" {
			return "", "", fmt.Errorf("Go 引擎不支持机器人策略 %q（仅支持 go-h 或 go-u180）", rawPol)
		}
	case "python":
		if pol != "python-ppo" && pol != "python-heuristic" && pol != "go-h-bridge" {
			return "", "", fmt.Errorf("Python 引擎不支持机器人策略 %q（可用策略为 python-ppo 和 python-heuristic）", rawPol)
		}
	}
	return engTrim, pol, nil
}

func validatePythonOptions(o game.GameOptions, capacity int) error {
	if o.Ruleset != "base" && o.Ruleset != "marine" {
		return fmt.Errorf("Python 引擎不支持规则集 %q", o.Ruleset)
	}
	if o.Ruleset == "marine" && capacity < 2 {
		return errors.New("Python 海洋世界至少需要 2 名玩家")
	}
	if o.Ruleset == "base" && o.ActionCards == "draft" {
		return errors.New("行动卡轮抽只开放给海洋世界")
	}
	return nil
}

func validatePythonBotOptions(policy string, options game.GameOptions) error {
	_ = policy
	_ = options
	return nil
}

func roomSeatNames(r *Room) []string {
	names := make([]string, len(r.Seats))
	for i, seat := range r.Seats {
		if strings.TrimSpace(seat.Name) != "" {
			names[i] = seat.Name
		} else {
			names[i] = fmt.Sprintf("Player %d", i+1)
		}
	}
	return names
}

type PyWorkerStatus struct {
	Ready                   bool           `json:"ready"`
	GPULocked               bool           `json:"gpuLocked"`
	GPULockInfo             map[string]any `json:"gpuLockInfo,omitempty"`
	EffectiveDefaultCompute string         `json:"effectiveDefaultCompute"`
	HasHipGraph             bool           `json:"hasHipGraph"`
}

type PyWorker struct {
	mu          sync.Mutex
	pythonBin   string
	scriptPath  string
	closed      bool
	cmd         *exec.Cmd
	stdin       io.WriteCloser
	scanner     *bufio.Scanner
	alive       atomic.Bool
	gen         atomic.Uint64
	statusMu    sync.Mutex
	statusAt    time.Time
	statusCache PyWorkerStatus
}

func (w *PyWorker) Gen() uint64 {
	if w == nil {
		return 0
	}
	return w.gen.Load()
}

func NewPyWorker(pythonBin, scriptPath string) (*PyWorker, error) {
	if strings.TrimSpace(pythonBin) == "" {
		pythonBin = "python"
	}
	if strings.TrimSpace(scriptPath) == "" {
		return nil, errors.New("py-worker 脚本路径不能为空")
	}
	w := &PyWorker{
		pythonBin:  pythonBin,
		scriptPath: scriptPath,
		statusCache: PyWorkerStatus{
			Ready:                   false,
			EffectiveDefaultCompute: "gpu",
		},
	}
	w.mu.Lock()
	err := w.startLocked()
	w.mu.Unlock()
	if err != nil {
		return nil, err
	}
	return w, nil
}

func (w *PyWorker) startLocked() error {
	if w.closed {
		return errors.New("Python worker 已关闭")
	}
	cmd := exec.Command(w.pythonBin, "-X", "utf8", "-u", w.scriptPath)
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
	env := make([]string, 0, len(os.Environ())+1)
	for _, entry := range os.Environ() {
		if strings.HasPrefix(strings.ToUpper(entry), "ARKNOVA_FASTFORWARD=") {
			continue
		}
		env = append(env, entry)
	}
	env = append(env, "ARKNOVA_FASTFORWARD=0")
	cmd.Env = env
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return err
	}
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		return err
	}
	sc := bufio.NewScanner(stdout)
	sc.Buffer(make([]byte, 64*1024), 32<<20)
	w.cmd = cmd
	w.stdin = stdin
	w.scanner = sc
	w.alive.Store(true)
	w.gen.Add(1)
	return nil
}

func killProcessTree(pid int) {
	if pid <= 0 {
		return
	}
	if runtime.GOOS == "windows" {
		// RT-75: On Windows, killing only the venv shim python.exe leaves the real child python.exe
		// and WSL subtrees orphaned. Reap the entire process tree via `taskkill /T /F /PID`.
		tk := exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(pid))
		tk.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: 0x08000000}
		_ = tk.Run()
	}
}

func (w *PyWorker) killLocked() {
	w.alive.Store(false)
	if w.stdin != nil {
		_ = w.stdin.Close()
		w.stdin = nil
	}
	w.scanner = nil
	if w.cmd != nil && w.cmd.Process != nil {
		cmd := w.cmd
		pid := cmd.Process.Pid
		w.cmd = nil
		done := make(chan error, 1)
		go func(c *exec.Cmd) { done <- c.Wait() }(cmd)
		select {
		case <-done:
		case <-time.After(1500 * time.Millisecond):
			killProcessTree(pid)
			_ = cmd.Process.Kill()
			select {
			case <-done:
			case <-time.After(3 * time.Second):
			}
		}
	}
}

func (w *PyWorker) killLockedImmediate() {
	w.alive.Store(false)
	if w.stdin != nil {
		_ = w.stdin.Close()
		w.stdin = nil
	}
	w.scanner = nil
	if w.cmd != nil && w.cmd.Process != nil {
		cmd := w.cmd
		pid := cmd.Process.Pid
		w.cmd = nil
		done := make(chan error, 1)
		go func(c *exec.Cmd) { done <- c.Wait() }(cmd)
		killProcessTree(pid)
		_ = cmd.Process.Kill()
		select {
		case <-done:
		case <-time.After(3 * time.Second):
		}
	}
}

func (w *PyWorker) Close() error {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.closed = true
	w.killLocked()
	return nil
}

// RT-33: Timeout-protected IPC with automatic 1-shot crash restart.
func (w *PyWorker) askLockedWithTimeout(req any, out any, timeout time.Duration) error {
	payload, err := json.Marshal(req)
	if err != nil {
		return err
	}
	var opName string
	if m, ok := req.(map[string]any); ok {
		opName, _ = m["op"].(string)
	}
	if timeout <= 0 {
		timeout = 90 * time.Second
	}
	canRetry := opName == "ping" || opName == "init_room" || opName == "rebuild_room" || opName == "delete_room"
	maxAttempts := 1
	if canRetry {
		maxAttempts = 2
	}
	var lastErr error
	for attempt := 0; attempt < maxAttempts; attempt++ {
		if w.closed {
			return errors.New("Python worker 已关闭")
		}
		if w.stdin == nil || w.scanner == nil {
			if err := w.startLocked(); err != nil {
				return err
			}
		}
		if _, err := w.stdin.Write(append(payload, '\n')); err != nil {
			lastErr = err
			w.killLocked()
			if attempt+1 < maxAttempts {
				continue
			}
			_ = w.startLocked()
			return fmt.Errorf("Python worker 写入失败（已触发重启）: %w", err)
		}
		type scanRes struct {
			ok  bool
			raw []byte
			err error
		}
		sc := w.scanner
		ch := make(chan scanRes, 1)
		go func() {
			if !sc.Scan() {
				ch <- scanRes{ok: false, err: sc.Err()}
				return
			}
			b := append([]byte(nil), sc.Bytes()...)
			ch <- scanRes{ok: true, raw: b}
		}()
		select {
		case res := <-ch:
			if !res.ok {
				if res.err != nil {
					lastErr = res.err
				} else {
					lastErr = errors.New("Python worker 意外退出")
				}
				w.killLocked()
				if attempt+1 < maxAttempts {
					continue
				}
				_ = w.startLocked()
				return lastErr
			}
			var head struct {
				OK    bool   `json:"ok"`
				Error string `json:"error"`
			}
			if err := json.Unmarshal(res.raw, &head); err != nil {
				return fmt.Errorf("Python worker 返回无效 JSON: %w", err)
			}
			if !head.OK {
				if head.Error != "" {
					return errors.New(head.Error)
				}
				return errors.New("Python worker 调用失败")
			}
			if out != nil {
				if err := json.Unmarshal(res.raw, out); err != nil {
					return fmt.Errorf("解析 Python worker 响应失败: %w", err)
				}
			}
			w.alive.Store(true)
			return nil
		case <-time.After(timeout):
			w.killLockedImmediate()
			_ = w.startLocked()
			return fmt.Errorf("Python worker 请求 %s 超时（>%v），已整树清理并重启子进程", opName, timeout)
		}
	}
	return lastErr
}

func (w *PyWorker) askWithTimeout(req any, out any, timeout time.Duration) error {
	if w == nil {
		return errors.New("Python worker 未初始化")
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.askLockedWithTimeout(req, out, timeout)
}

func (w *PyWorker) ask(req any, out any) error {
	return w.askWithTimeout(req, out, 90*time.Second)
}

func (w *PyWorker) LiveStatus(force bool) PyWorkerStatus {
	if w == nil {
		return PyWorkerStatus{Ready: false, EffectiveDefaultCompute: "gpu"}
	}
	w.statusMu.Lock()
	cached := w.statusCache
	fresh := !force && !w.statusAt.IsZero() && time.Since(w.statusAt) < 2500*time.Millisecond
	w.statusMu.Unlock()
	if fresh {
		return cached
	}
	if !w.mu.TryLock() {
		// Worker is currently busy handling an active request -> alive; return cached lock/graph flags without stalling /api/health.
		cached.Ready = w.alive.Load()
		if cached.EffectiveDefaultCompute == "" {
			cached.EffectiveDefaultCompute = "gpu"
		}
		return cached
	}
	var resp struct {
		Fastforward             string         `json:"fastforward"`
		GPULocked               bool           `json:"gpuLocked"`
		GPULockInfo             map[string]any `json:"gpuLockInfo"`
		EffectiveDefaultCompute string         `json:"effectiveDefaultCompute"`
		HasHipGraph             bool           `json:"hasHipGraph"`
	}
	err := w.askLockedWithTimeout(map[string]any{"op": "ping", "force": force}, &resp, 5*time.Second)
	w.mu.Unlock()
	st := PyWorkerStatus{
		Ready:                   err == nil && resp.Fastforward == "0",
		GPULocked:               resp.GPULocked,
		GPULockInfo:             resp.GPULockInfo,
		EffectiveDefaultCompute: resp.EffectiveDefaultCompute,
		HasHipGraph:             resp.HasHipGraph,
	}
	if st.EffectiveDefaultCompute == "" {
		if st.GPULocked {
			st.EffectiveDefaultCompute = "cpu"
		} else {
			st.EffectiveDefaultCompute = "gpu"
		}
	}
	w.statusMu.Lock()
	w.statusCache = st
	w.statusAt = time.Now()
	w.statusMu.Unlock()
	return st
}

func (w *PyWorker) Ping() error {
	var resp struct {
		Fastforward string `json:"fastforward"`
	}
	if err := w.askWithTimeout(map[string]any{"op": "ping", "force": true}, &resp, 5*time.Second); err != nil {
		return err
	}
	if resp.Fastforward != "0" {
		return fmt.Errorf("Python worker ARKNOVA_FASTFORWARD=%q（预期为 \"0\"）", resp.Fastforward)
	}
	return nil
}

func (w *PyWorker) DeleteRoom(code string) error {
	if w == nil || strings.TrimSpace(code) == "" {
		return nil
	}
	return w.askWithTimeout(map[string]any{"op": "delete_room", "code": code}, nil, 5*time.Second)
}

func (w *PyWorker) InitRoom(code string, seed uint64, names []string, opts game.GameOptions, mergeEffects bool) (*game.State, error) {
	var resp struct {
		State *game.State `json:"state"`
	}
	err := w.ask(map[string]any{
		"op":                   "init_room",
		"code":                 code,
		"seed":                 seed,
		"names":                names,
		"options":              opts,
		"merge_effect_choices": mergeEffects,
	}, &resp)
	if err != nil {
		return nil, err
	}
	if resp.State == nil {
		return nil, errors.New("Python worker init_room 未返回状态")
	}
	return resp.State, nil
}

func (w *PyWorker) RebuildRoomEx(code string, seed uint64, names []string, opts game.GameOptions, events []game.Event, mergeEffects bool, force bool) ([]*game.State, bool, error) {
	var resp struct {
		States []*game.State `json:"states"`
		Stale  bool          `json:"stale"`
	}
	err := w.ask(map[string]any{
		"op":                   "rebuild_room",
		"code":                 code,
		"seed":                 seed,
		"names":                names,
		"options":              opts,
		"events":               events,
		"merge_effect_choices": mergeEffects,
		"force":                force,
	}, &resp)
	if err != nil {
		return nil, false, err
	}
	if len(resp.States) != len(events)+1 {
		return nil, resp.Stale, fmt.Errorf("Python worker rebuild_room 状态数量不匹配：%d != %d", len(resp.States), len(events)+1)
	}
	return resp.States, resp.Stale, nil
}

func (w *PyWorker) RebuildRoom(code string, seed uint64, names []string, opts game.GameOptions, events []game.Event, mergeEffects bool) ([]*game.State, error) {
	hs, _, err := w.RebuildRoomEx(code, seed, names, opts, events, mergeEffects, false)
	return hs, err
}

func (w *PyWorker) ApplyCommand(code string, player int, c game.Command, expectedSeq int) (*game.State, *ExecutedAction, error) {
	var resp struct {
		State          *game.State     `json:"state"`
		ExecutedAction *ExecutedAction `json:"executedAction,omitempty"`
	}
	payload := map[string]any{
		"op":      "apply_command",
		"code":    code,
		"player":  player,
		"command": c,
	}
	if expectedSeq >= 0 {
		payload["expected_seq"] = expectedSeq
	}
	err := w.ask(payload, &resp)
	if err != nil {
		return nil, nil, err
	}
	if resp.State == nil {
		return nil, nil, errors.New("Python worker apply_command 未返回状态")
	}
	return resp.State, resp.ExecutedAction, nil
}

func (w *PyWorker) PreviewCommand(code string, player int, c game.Command) (bool, string, error) {
	var resp struct {
		RequiresConfirmation bool   `json:"requiresConfirmation"`
		Reason               string `json:"reason"`
	}
	err := w.ask(map[string]any{
		"op":      "preview_command",
		"code":    code,
		"player":  player,
		"command": c,
	}, &resp)
	if err != nil {
		return false, "", err
	}
	return resp.RequiresConfirmation, resp.Reason, nil
}

func (w *PyWorker) LegalOptionsView(code string, viewer int) ([]PyLegalOption, error) {
	var resp struct {
		Options []PyLegalOption `json:"options"`
	}
	err := w.ask(map[string]any{
		"op":     "legal_options_view",
		"code":   code,
		"viewer": viewer,
	}, &resp)
	if err != nil {
		return nil, err
	}
	return resp.Options, nil
}

func (w *PyWorker) UndoStatus(code string, viewer int) (UndoStatus, error) {
	var resp struct {
		Undo UndoStatus `json:"undo"`
	}
	err := w.ask(map[string]any{
		"op":     "undo_status",
		"code":   code,
		"viewer": viewer,
	}, &resp)
	if err != nil {
		return UndoStatus{}, err
	}
	return resp.Undo, nil
}

func (w *PyWorker) UndoCommand(code string, player int, c game.Command, expectedSeq int) (*game.State, int, bool, error) {
	return w.undoCommandWithFlag(code, player, c, expectedSeq, false)
}

func (w *PyWorker) ForceUndoCommand(code string, player int, c game.Command, expectedSeq int) (*game.State, int, bool, error) {
	return w.undoCommandWithFlag(code, player, c, expectedSeq, true)
}

func (w *PyWorker) undoCommandWithFlag(code string, player int, c game.Command, expectedSeq int, allowForce bool) (*game.State, int, bool, error) {
	var resp struct {
		State         *game.State `json:"state"`
		UndoTo        int         `json:"undoTo"`
		ObjectiveOnly bool        `json:"objectiveOnly"`
	}
	payload := map[string]any{
		"op":      "undo_command",
		"code":    code,
		"player":  player,
		"command": c,
	}
	if allowForce {
		payload["allow_force"] = true
	}
	if expectedSeq >= 0 {
		payload["expected_seq"] = expectedSeq
	}
	err := w.ask(payload, &resp)
	if err != nil {
		return nil, -1, false, err
	}
	if resp.State == nil {
		return nil, -1, false, errors.New("Python worker undo_command 未返回状态")
	}
	return resp.State, resp.UndoTo, resp.ObjectiveOnly, nil
}

func (w *PyWorker) PythonAdvice(code string, seat int, policy string, budget string, compute string) (string, game.Command, string, error) {
	var resp struct {
		Method  string       `json:"method"`
		Command game.Command `json:"command"`
		Summary string       `json:"summary"`
	}
	err := w.ask(map[string]any{
		"op":      "ppo_advice",
		"code":    code,
		"seat":    seat,
		"policy":  policy,
		"budget":  normalizedBotBudget(budget),
		"compute": normalizedBotCompute(compute),
	}, &resp)
	if err != nil {
		return "", game.Command{}, "", err
	}
	return resp.Method, resp.Command, resp.Summary, nil
}

func (w *PyWorker) PythonAnalysis(code string, seat int, names []string, compute string) (TrainingAnalysis, error) {
	var resp struct {
		Analysis TrainingAnalysis `json:"analysis"`
	}
	err := w.askWithTimeout(map[string]any{
		"op":      "ppo_analysis",
		"code":    code,
		"seat":    seat,
		"names":   names,
		"compute": normalizedBotCompute(compute),
	}, &resp, 180*time.Second)
	if err != nil {
		return TrainingAnalysis{}, err
	}
	return resp.Analysis, nil
}

func (w *PyWorker) PythonHint(code string, seat int, turn int, topK int, budget string, compute string, evalOnly bool, atSeq int) (game.Advice, json.RawMessage, error) {
	var resp struct {
		Advice   game.Advice     `json:"advice"`
		HintMeta json.RawMessage `json:"hintMeta,omitempty"`
	}
	payload := map[string]any{
		"op":       "ppo_hint",
		"code":     code,
		"seat":     seat,
		"turn":     turn,
		"topK":     topK,
		"budget":   normalizedBotBudget(budget),
		"compute":  normalizedBotCompute(compute),
		"evalOnly": evalOnly,
	}
	if atSeq >= 0 {
		payload["atSeq"] = atSeq
	}
	err := w.ask(payload, &resp)
	if err != nil {
		return game.Advice{}, nil, err
	}
	return resp.Advice, resp.HintMeta, nil
}

func (w *PyWorker) PythonMatchStatistics(code string) ([]json.RawMessage, error) {
	var resp struct {
		Players []json.RawMessage `json:"players"`
	}
	err := w.ask(map[string]any{
		"op":   "match_statistics",
		"code": code,
	}, &resp)
	if err != nil {
		return nil, err
	}
	return resp.Players, nil
}

func (w *PyWorker) AiAssistStep(code string, seat int) (bool, game.Command, string, *AiAssistVisual, error) {
	var resp struct {
		ShouldAssist bool            `json:"shouldAssist"`
		Command      game.Command    `json:"command"`
		Summary      string          `json:"summary"`
		Visual       *AiAssistVisual `json:"visual"`
	}
	err := w.ask(map[string]any{
		"op":   "ai_assist_step",
		"code": code,
		"seat": seat,
	}, &resp)
	if err != nil {
		return false, game.Command{}, "", nil, err
	}
	return resp.ShouldAssist, resp.Command, resp.Summary, resp.Visual, nil
}

func (w *PyWorker) PrepareHBridge(code string, seat int) (*game.State, *game.Command, error) {
	var resp struct {
		Supported   bool          `json:"supported"`
		FrameKind   string        `json:"frame_kind"`
		BridgeState *game.State   `json:"bridge_state"`
		Forced      *game.Command `json:"forced_command"`
	}
	err := w.ask(map[string]any{
		"op":   "prepare_h_bridge",
		"code": code,
		"seat": seat,
	}, &resp)
	if err != nil {
		return nil, nil, err
	}
	if !resp.Supported || resp.BridgeState == nil && resp.Forced == nil {
		return nil, nil, fmt.Errorf("go-h-bridge 不支持当前 Python 窗口 %q", resp.FrameKind)
	}
	return resp.BridgeState, resp.Forced, nil
}

func (w *PyWorker) ApplyHBridge(code string, seat int, cands []PyHBridgeCandidate) (game.Command, string, string, *game.State, error) {
	var resp struct {
		Command game.Command `json:"command"`
		Method  string       `json:"method"`
		Summary string       `json:"summary"`
		State   *game.State  `json:"state"`
	}
	err := w.ask(map[string]any{
		"op":         "apply_h_bridge",
		"code":       code,
		"seat":       seat,
		"candidates": cands,
	}, &resp)
	if err != nil {
		return game.Command{}, "", "", nil, err
	}
	if resp.State == nil {
		return game.Command{}, "", "", nil, errors.New("Python worker apply_h_bridge 未返回状态")
	}
	return resp.Command, resp.Method, resp.Summary, resp.State, nil
}

func randomToken(n int) string {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b)
}

func hash(t string) string { b := sha256.Sum256([]byte(t)); return hex.EncodeToString(b[:]) }

func New(saves, web, assets string) (*Server, error) {
	return NewWithBot(saves, web, assets, nil, BotInfo{ID: "released-H", Name: "内置启发式 H"})
}

func NewWithBot(saves, web, assets string, advisor BotAdvisor, info BotInfo) (*Server, error) {
	return NewWithBotRestore(saves, web, assets, advisor, info, true)
}

func NewWithBotRestore(saves, web, assets string, advisor BotAdvisor, info BotInfo, resumeBots bool) (*Server, error) {
	return NewStaging(StagingConfig{
		Saves:      saves,
		Web:        web,
		Assets:     assets,
		Advisor:    advisor,
		Info:       info,
		ResumeBots: resumeBots,
		BotDelay:   350 * time.Millisecond,
	})
}

func NewStaging(cfg StagingConfig) (*Server, error) {
	defaultEngine, _, err := normalizeEnginePolicy(cfg.DefaultEngine, "")
	if err != nil {
		return nil, err
	}
	if defaultEngine == "python" && strings.TrimSpace(cfg.PyWorkerPath) == "" {
		return nil, errors.New("默认使用 Python 引擎时须配置 Python worker")
	}
	if err := os.MkdirAll(cfg.Saves, 0700); err != nil {
		return nil, err
	}
	advisor := cfg.Advisor
	if advisor == nil {
		advisor = game.StrategyAdvice
	}
	botDelay := cfg.BotDelay
	if botDelay <= 0 {
		botDelay = 350 * time.Millisecond
	}
	var worker *PyWorker
	if strings.TrimSpace(cfg.PyWorkerPath) != "" {
		w, err := NewPyWorker(cfg.PyPython, cfg.PyWorkerPath)
		if err != nil {
			return nil, err
		}
		if err := w.Ping(); err != nil {
			_ = w.Close()
			return nil, err
		}
		worker = w
	}
	backendID := strings.TrimSpace(cfg.BackendID)
	if backendID == "" {
		backendID = "arkos-2.0-18796"
	}
	exerciseTTL := 60 * time.Minute
	if rawTTL := strings.TrimSpace(os.Getenv("ARKNOVA_EXERCISE_TTL_SEC")); rawTTL != "" {
		if sec, perr := strconv.Atoi(rawTTL); perr == nil && sec >= 1 {
			exerciseTTL = time.Duration(sec) * time.Second
		}
	}
	s := &Server{
		backendID:     backendID,
		rooms:         map[string]*Room{},
		saves:         cfg.Saves,
		mux:           http.NewServeMux(),
		loadErrors:    []string{},
		botDelay:      botDelay,
		botAdvice:     advisor,
		u180Eligible:  cfg.U180Eligible,
		u180Advisor:   cfg.U180Advisor,
		pyWorker:      worker,
		pyPython:      cfg.PyPython,
		pyWorkerPath:  cfg.PyWorkerPath,
		defaultEngine: defaultEngine,
		botInfo:       cfg.Info,
		exerciseTTL:   exerciseTTL,
		stopCleanupCh: make(chan struct{}),
	}
	if err := s.load(); err != nil {
		_ = worker.Close()
		return nil, err
	}
	go s.runExerciseCleanupLoop()
	s.mux.HandleFunc("GET /api/health", func(w http.ResponseWriter, r *http.Request) {
		ws := s.pyWorker.LiveStatus(false)
		u180Ready := s.u180Eligible != nil && s.u180Advisor != nil
		send(w, 200, map[string]any{
			"ok":                      true,
			"staging":                 true,
			"backendId":               s.backendID,
			"initialReputation":       game.InitialReputation,
			"reputationRuleId":        game.ReputationRuleID,
			"rulesVersion":            game.RulesVersion,
			"contentHash":             game.ContentHash(),
			"restoreWarnings":         s.loadErrors,
			"competitiveReady":        game.CompetitiveReady(),
			"bot":                     s.botInfo,
			"pythonWorkerReady":       ws.Ready,
			"defaultEngine":           s.defaultEngine,
			"u180Ready":               u180Ready,
			"gpuLocked":               ws.GPULocked,
			"gpuLockInfo":             ws.GPULockInfo,
			"effectiveDefaultCompute": ws.EffectiveDefaultCompute,
			"hasHipGraph":             ws.HasHipGraph,
			"features": map[string]bool{
				"timeoutAI":       true,
				"hostKick":        true,
				"matchStatistics": true,
				"pythonEngine":    ws.Ready,
				"arkos20":         true,
				"arkos22":         true,
				"forceUndo":       true,
				"learnedBelief":   false,
				"hintBudgetLink":  true,
			},
		})
	})
	s.mux.HandleFunc("GET /api/staging-info", func(w http.ResponseWriter, r *http.Request) {
		ws := s.pyWorker.LiveStatus(false)
		u180Ready := s.u180Eligible != nil && s.u180Advisor != nil
		goPolicies := []string{"go-h"}
		if u180Ready {
			goPolicies = append(goPolicies, "go-u180")
		}
		send(w, 200, map[string]any{
			"ok":                      true,
			"staging":                 true,
			"backendId":               s.backendID,
			"engines":                 []string{"go", "python"},
			"botPolicies":             map[string][]string{"go": goPolicies, "python": {"python-ppo", "python-heuristic"}},
			"pythonNativeHExists":     false,
			"pythonWorkerReady":       ws.Ready,
			"u180Ready":               u180Ready,
			"gpuLocked":               ws.GPULocked,
			"gpuLockInfo":             ws.GPULockInfo,
			"effectiveDefaultCompute": ws.EffectiveDefaultCompute,
			"hasHipGraph":             ws.HasHipGraph,
			"hintSupportsBudget":      true,
			"hintQueryParams":         []string{"budget", "compute", "topK", "evalOnly", "atSeq"},
			"activeModels": map[string]any{
				"p2MarineDraftAll25": map[string]any{
					"id":               "arkos-2.2-1.80b-v21fp",
					"name":             "Arkos 2.2 (1.80B v21_fp) + MacroSearch v10 (SemanticSubStrat + DynamicSC)",
					"maxSeats":         2,
					"maps":             "all25",
					"supportsPromo":    true,
					"beliefFinalTemp":  0.0,
					"hasVObs":          true,
					"hasLearnedBelief": false,
					"hasHipGraph":      ws.HasHipGraph,
					"gpuLocked":        ws.GPULocked,
				},
				"universal": map[string]any{
					"id":               "arkos-2.2-universal-600m",
					"name":             "Arkos 2.2 Universal 600M (v21u_fp + V_obs v2) + MacroSearch v10 / v10-MP",
					"maxSeats":         4,
					"maps":             "all25",
					"supportsPromo":    true,
					"hasVObs":          true,
					"hasLearnedBelief": false,
					"hasHipGraph":      ws.HasHipGraph,
					"gpuLocked":        ws.GPULocked,
				},
			},
			"budgetTiers": []map[string]any{
				{
					"value":        "low",
					"aliases":      []string{"none", "greedy", "fast"},
					"arkos20Label": "low · 0-sim 直出 (Arkos 2.2 1.80B + V_obs v2)",
					"u19Label":     "low · 0-sim 直出 (Arkos 2.2 Universal + V_obs v2)",
					"gpuRef":       "<0.01s/步（瞬出）",
					"cpuRef":       "<0.05s/步（6核瞬出）",
				},
				{
					"value":        "medium",
					"aliases":      []string{"v10_light", "v10_light_mp", "light", "macrofast"},
					"arkos20Label": "medium · v10-Light (SemanticSubStrat)",
					"u19Label":     "medium · v10-Light / v10-Light-MP",
					"gpuRef":       "~0.08–0.2s/步",
					"cpuRef":       "约 0.5–1.5s/步（6核可用）",
				},
				{
					"value":        "high",
					"aliases":      []string{"v10_fast", "v10_fast_mp", "v43_fast", "standard", "macropro"},
					"arkos20Label": "high · v10-Fast (GPU 2.5s / CPU 6s cap)",
					"u19Label":     "high · v10-Fast / v10-Fast-MP (GPU 2.5s / CPU 6s cap)",
					"gpuRef":       "~0.2–0.6s/步",
					"cpuRef":       "约 2–6s/步（6核上限）",
				},
				{
					"value":        "max",
					"aliases":      []string{"v10_pro", "v10_pro_mp", "v43_pro", "studentt_v64"},
					"arkos20Label": "max · v10-Pro (bpb=3 · 3-ply)",
					"u19Label":     "max · v10-Pro / v10-Pro-MP（3P/4P 1-ply）",
					"gpuRef":       "~0.4–1.0s/步",
					"cpuRef":       "约 6–18s/步（6核）",
				},
				{
					"value":        "ultra",
					"aliases":      []string{"v10_apex", "v10_apex_mp", "v10", "v43_titan", "titan", "deep", "gen4_titan", "v43"},
					"arkos20Label": "ultra · v10-Apex (1.80B 旗舰)",
					"u19Label":     "ultra · v10-Apex / v10-Apex-MP（3P/4P 1-ply）",
					"gpuRef":       "~0.8–1.8s/步",
					"cpuRef":       "约 12–30s/步（6核慢棋）",
				},
			},
		})
	})
	s.mux.HandleFunc("GET /staging-controls.js", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/javascript; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = io.WriteString(w, strings.ReplaceAll(stagingControlsJS, "__DEFAULT_ROOM_ENGINE__", s.defaultEngine))
	})
	s.mux.HandleFunc("GET /api/reference", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("download") == "1" {
			w.Header().Set("Content-Disposition", "attachment; filename=arknova-original-base-and-marine.json")
		}
		send(w, 200, game.Reference())
	})
	s.mux.HandleFunc("GET /api/rulesets/{set}", func(w http.ResponseWriter, r *http.Request) {
		set := r.PathValue("set")
		deck, err := game.OriginalDeck(set)
		if err != nil {
			sendError(w, 400, err)
			return
		}
		audit, err := game.AuditRuleset(set)
		if err != nil {
			sendError(w, 500, err)
			return
		}
		send(w, 200, map[string]any{"set": set, "deck": deck, "audit": audit})
	})
	s.mux.HandleFunc("GET /api/decks/{set}", func(w http.ResponseWriter, r *http.Request) {
		set := r.PathValue("set")
		deck, err := game.AssembledDeck(set)
		if err != nil {
			sendError(w, 400, err)
			return
		}
		if r.URL.Query().Get("download") == "1" {
			w.Header().Set("Content-Disposition", "attachment; filename=arknova-"+set+"-deck.json")
		}
		send(w, 200, deck)
	})
	s.mux.HandleFunc("GET /api/catalog", func(w http.ResponseWriter, r *http.Request) {
		send(w, 200, map[string]any{"cards": game.Catalog(), "board": game.Board(), "shapes": game.Shapes(), "projects": game.BaseProjects(), "coverage": game.Coverage()})
	})
	s.mux.HandleFunc("GET /api/rule-options", func(w http.ResponseWriter, r *http.Request) { send(w, 200, game.RuleOptionsData()) })
	s.mux.HandleFunc("GET /api/maps", func(w http.ResponseWriter, r *http.Request) { send(w, 200, game.MapData()) })
	s.mux.HandleFunc("GET /api/building-shapes", func(w http.ResponseWriter, r *http.Request) { send(w, 200, buildingShapesWithSponsors()) })
	s.mux.HandleFunc("POST /api/setup-preview", s.setupPreview)
	s.mux.HandleFunc("POST /api/rooms", s.create)
	s.mux.HandleFunc("GET /api/exercises", func(w http.ResponseWriter, r *http.Request) { send(w, 200, game.Exercises()) })
	s.mux.HandleFunc("POST /api/exercises/{id}", s.createExerciseWithTTL)
	s.mux.HandleFunc("POST /api/rooms/{code}/join", s.join)
	s.mux.HandleFunc("POST /api/rooms/{code}/seat", s.changeSeat)
	s.mux.HandleFunc("POST /api/rooms/{code}/start", s.start)
	s.mux.HandleFunc("POST /api/rooms/{code}/options", s.configure)
	s.mux.HandleFunc("POST /api/rooms/{code}/map", s.pickMap)
	s.mux.HandleFunc("GET /api/rooms/{code}", s.view)
	s.mux.HandleFunc("GET /api/rooms/{code}/maintenance-state", s.maintenanceState)
	s.mux.HandleFunc("POST /api/rooms/{code}/commands", s.command)
	s.mux.HandleFunc("POST /api/rooms/{code}/command-preview", s.commandPreview)
	s.mux.HandleFunc("POST /api/rooms/{code}/exam-mode", s.setExamMode)
	s.mux.HandleFunc("POST /api/rooms/{code}/force-undo", s.forceUndoHandler)
	s.mux.HandleFunc("POST /api/rooms/{code}/force-undo/respond", s.respondForceUndoHandler)
	s.mux.HandleFunc("POST /api/rooms/{code}/bots", s.addBots)
	s.mux.HandleFunc("POST /api/rooms/{code}/bot-budget", s.setBotBudget)
	s.mux.HandleFunc("POST /api/rooms/{code}/bot-compute", s.setBotBudget)
	s.mux.HandleFunc("POST /api/rooms/{code}/ai-assist", s.setAiAssist)
	s.mux.HandleFunc("GET /api/saves", s.listSaves)
	s.mux.HandleFunc("GET /api/saves/{code}/export", s.exportSave)
	s.mux.HandleFunc("DELETE /api/saves/{code}", s.deleteSave)
	s.mux.HandleFunc("DELETE /api/saves", s.clearSaves)
	s.mux.HandleFunc("POST /api/rooms/{code}/takeover", s.takeover)
	s.mux.HandleFunc("POST /api/rooms/{code}/reclaim", s.reclaim)
	s.mux.HandleFunc("POST /api/rooms/{code}/device-transfer", s.createDeviceTransfer)
	s.mux.HandleFunc("POST /api/rooms/{code}/device-transfer/cancel", s.cancelDeviceTransfer)
	s.mux.HandleFunc("POST /api/rooms/{code}/device-transfer/claim", s.claimDeviceTransfer)
	s.mux.HandleFunc("POST /api/rooms/{code}/kick", s.kick)
	s.mux.HandleFunc("GET /api/rooms/{code}/statistics", s.statistics)
	s.mux.HandleFunc("POST /api/rooms/{code}/bots/retry", s.retryBots)
	s.mux.HandleFunc("GET /api/rooms/{code}/hint", s.hint)
	s.mux.HandleFunc("GET /api/rooms/{code}/analysis", s.analysis)
	s.mux.HandleFunc("GET /api/rooms/{code}/replay", s.replay)
	s.mux.HandleFunc("GET /api/rooms/{code}/ws", s.ws)
	s.mux.HandleFunc("GET /api/selfplay", s.selfplayState)
	s.mux.HandleFunc("POST /api/selfplay/start", s.startSelfplay)
	s.mux.HandleFunc("POST /api/selfplay/stop", s.stopSelfplay)
	s.mux.HandleFunc("GET /api/training", s.selfplayTraining)
	if cfg.Assets != "" {
		s.mux.Handle("/assets-local/", http.StripPrefix("/assets-local/", http.FileServer(http.Dir(cfg.Assets))))
	}
	s.mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "GET" && r.Method != "HEAD" {
			http.NotFound(w, r)
			return
		}
		cleanURL := pathpkg.Clean("/" + r.URL.Path)
		if cleanURL != "/" && cleanURL != "/index.html" {
			p := filepath.Join(cfg.Web, filepath.FromSlash(cleanURL))
			if f, err := os.Stat(p); err == nil && !f.IsDir() {
				http.ServeFile(w, r, p)
				return
			}
		}
		serveIndexWithStaging(w, r, filepath.Join(cfg.Web, "index.html"))
	})
	for _, room := range s.rooms {
		if !cfg.ResumeBots {
			continue
		}
		room.Lock()
		s.scheduleBotLocked(room)
		room.Unlock()
	}
	return s, nil
}

// RT-75: Dedicated isolated PyWorker for long-running post-game `/analysis` (up to 180s)
// so Room A analysis NEVER holds `s.pyWorker.mu` or stalls live `/commands` & `/hint` in Room B.
func (s *Server) getOrStartAnalysisWorker() (*PyWorker, error) {
	if strings.TrimSpace(s.pyWorkerPath) == "" {
		return nil, errors.New("Python worker 未配置")
	}
	s.analysisInitMu.Lock()
	defer s.analysisInitMu.Unlock()
	if s.analysisWorker != nil {
		return s.analysisWorker, nil
	}
	w, err := NewPyWorker(s.pyPython, s.pyWorkerPath)
	if err != nil {
		return nil, err
	}
	if err := w.Ping(); err != nil {
		_ = w.Close()
		return nil, err
	}
	s.analysisWorker = w
	return w, nil
}

// RT-84: In-memory `/exercises` room idle TTL + capacity reaper (zero disk writes, zero memory leak).
func (s *Server) createExerciseWithTTL(w http.ResponseWriter, r *http.Request) {
	s.pruneIdleExerciseRooms()
	s.createExercise(w, r)
	now := time.Now().Unix()
	s.Lock()
	for _, rm := range s.rooms {
		if rm != nil && strings.TrimSpace(rm.Exercise) != "" && rm.lastAccessUnix.Load() == 0 {
			rm.lastAccessUnix.Store(now)
		}
	}
	s.Unlock()
}

func (s *Server) pruneIdleExerciseRooms() {
	ttl := s.exerciseTTL
	if ttl <= 0 {
		ttl = 60 * time.Minute
	}
	cutoff := time.Now().Add(-ttl).Unix()
	type exItem struct {
		code   string
		rm     *Room
		lastAt int64
	}
	var toEvict []*Room
	s.Lock()
	var activeExercises []exItem
	now := time.Now().Unix()
	for code, rm := range s.rooms {
		if rm == nil || strings.TrimSpace(rm.Exercise) == "" {
			continue
		}
		la := rm.lastAccessUnix.Load()
		if la == 0 {
			rm.lastAccessUnix.Store(now)
			la = now
		}
		rm.Lock()
		subs := len(rm.subscribers)
		rm.Unlock()
		if subs == 0 && la <= cutoff {
			delete(s.rooms, code)
			toEvict = append(toEvict, rm)
			continue
		}
		activeExercises = append(activeExercises, exItem{code: code, rm: rm, lastAt: la})
	}
	// Hard cap at 64 in-memory exercise rooms, evicting oldest subscriber-free rooms first.
	if len(activeExercises) > 64 {
		slices.SortFunc(activeExercises, func(a, b exItem) int {
			if a.lastAt < b.lastAt {
				return -1
			}
			if a.lastAt > b.lastAt {
				return 1
			}
			return strings.Compare(a.code, b.code)
		})
		for _, item := range activeExercises {
			if len(activeExercises)-len(toEvict) <= 64 {
				break
			}
			item.rm.Lock()
			subs := len(item.rm.subscribers)
			item.rm.Unlock()
			if subs == 0 {
				delete(s.rooms, item.code)
				toEvict = append(toEvict, item.rm)
			}
		}
	}
	s.Unlock()
	for _, rm := range toEvict {
		stopRoomResources(rm)
	}
}

func (s *Server) runExerciseCleanupLoop() {
	interval := s.exerciseTTL / 2
	if interval > 5*time.Minute {
		interval = 5 * time.Minute
	}
	if interval < time.Second {
		interval = time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-s.stopCleanupCh:
			return
		case <-ticker.C:
			s.pruneIdleExerciseRooms()
		}
	}
}

func (s *Server) Close() error {
	s.stopCleanupOnce.Do(func() {
		if s.stopCleanupCh != nil {
			close(s.stopCleanupCh)
		}
	})
	s.Lock()
	rooms := make([]*Room, 0, len(s.rooms))
	for _, r := range s.rooms {
		rooms = append(rooms, r)
	}
	w := s.pyWorker
	s.pyWorker = nil
	s.Unlock()

	s.analysisInitMu.Lock()
	aw := s.analysisWorker
	s.analysisWorker = nil
	s.analysisInitMu.Unlock()

	for _, r := range rooms {
		r.Lock()
		r.botStop = true
		if r.timeoutTimer != nil {
			r.timeoutTimer.Stop()
		}
		r.Unlock()
	}
	var err1, err2 error
	if aw != nil {
		err2 = aw.Close()
	}
	if w != nil {
		err1 = w.Close()
	}
	if err1 != nil {
		return err1
	}
	return err2
}

func serveIndexWithStaging(w http.ResponseWriter, r *http.Request, indexPath string) {
	raw, err := os.ReadFile(indexPath)
	if err != nil {
		http.NotFound(w, r)
		return
	}
	const injectTag = `<script src="/staging-controls.js"></script>`
	if !bytes.Contains(raw, []byte(injectTag)) {
		if bytes.Contains(raw, []byte("</body>")) {
			raw = bytes.Replace(raw, []byte("</body>"), []byte(injectTag+"</body>"), 1)
		} else {
			raw = append(raw, []byte(injectTag)...)
		}
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	if r.Method == "HEAD" {
		w.WriteHeader(200)
		return
	}
	_, _ = w.Write(raw)
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/api/maintenance/release" && r.Method == "POST" {
		if !localSelfplayRequest(r, true) {
			sendError(w, 403, errors.New("维护操作仅允许本机访问"))
			return
		}
		s.maintenance.Store(false)
		if s.contextBotAdvice != nil {
			s.ResumeBotRooms()
		}
		send(w, 200, map[string]any{"maintenance": false})
		return
	}
	if s.maintenance.Load() && r.Method != "GET" && r.Method != "HEAD" {
		sendError(w, 503, errors.New("短暂维护校验中，请稍后重试；对局已保留"))
		return
	}
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")
	if strings.HasPrefix(r.URL.Path, "/api/") {
		w.Header().Set("Cache-Control", "no-store")
	}
	if (r.Method == "POST" || r.Method == "DELETE") && r.Header.Get("Origin") != "" && !sameOrigin(r) {
		sendError(w, 403, errors.New("跨站请求已拒绝"))
		return
	}
	s.mux.ServeHTTP(w, r)
	// Drain tiny unread request bodies (e.g. POST /start with "{}") before net/http closes Connection: close sockets on Windows.
	if r.Body != nil && r.Header.Get("Upgrade") == "" && (r.Method == "POST" || r.Method == "PUT" || r.Method == "PATCH") {
		_, _ = io.Copy(io.Discard, io.LimitReader(r.Body, 1<<20))
	}
}

func (s *Server) SetMaintenance(enabled bool) { s.maintenance.Store(enabled) }

func sameOrigin(r *http.Request) bool {
	u, err := url.Parse(r.Header.Get("Origin"))
	if err != nil {
		return false
	}
	return u.Host == r.Host || (strings.HasPrefix(u.Host, "localhost:") && strings.HasPrefix(r.Host, "127.0.0.1:"))
}

func read(w http.ResponseWriter, r *http.Request, v any) bool {
	r.Body = http.MaxBytesReader(w, r.Body, 64<<10)
	d := json.NewDecoder(r.Body)
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		sendError(w, 400, fmt.Errorf("请求格式错误：%w", err))
		return false
	}
	var extra any
	if err := d.Decode(&extra); err != io.EOF {
		sendError(w, 400, errors.New("请求只能包含一个 JSON 对象"))
		return false
	}
	return true
}

func send(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func sendError(w http.ResponseWriter, status int, e error) {
	send(w, status, map[string]string{"error": e.Error()})
}

func (s *Server) get(r *http.Request) (*Room, error) {
	code := strings.ToUpper(r.PathValue("code"))
	if !codePattern.MatchString(code) {
		return nil, errors.New("房间码无效")
	}
	s.Lock()
	room := s.rooms[code]
	s.Unlock()
	if room == nil {
		return nil, errors.New("找不到这个房间")
	}
	room.touchAccess()
	return room, nil
}

func seat(room *Room, token string) int {
	if token == "" {
		return -1
	}
	h := hash(token)
	for i, p := range room.Seats {
		if p.Hash == h {
			return i
		}
	}
	return -1
}

func auth(r *http.Request, room *Room) int {
	return seat(room, requestToken(r))
}

func envelope(room *Room, you int) Envelope {
	eng := normalizedRoomEngine(room.Engine)
	pol := normalizedBotPolicy(eng, room.BotPolicy)
	budget := normalizedBotBudget(room.BotBudget)
	compute := normalizedBotCompute(room.BotCompute)
	e := Envelope{
		Engine:         eng,
		BotPolicy:      pol,
		BotBudget:      budget,
		BotCompute:     compute,
		Code:           room.Code,
		Capacity:       room.Capacity,
		Started:        room.Started,
		Seq:            len(room.Events),
		You:            you,
		Names:          []string{},
		TurnClock:      room.clockView(),
		TimeoutSeconds: room.TimeoutSeconds,
		Options:        room.Options,
		ConfigRevision: room.ConfigRevision,
		BotSeats:       append([]int{}, room.BotSeats...),
	}
	if len(room.BotSeats) > 0 && room.State != nil {
		e.BotStatus = &BotStatus{
			Player:    game.DecisionPlayer(room.State),
			Running:   room.botRunning,
			StartedAt: room.botStartedAt,
			ServerNow: time.Now().UnixMilli(),
			Budget:    budget,
			Compute:   compute,
			Error:     room.botError,
		}
	}
	decorateEnvelope(room, &e, "")
	if you >= 0 && room.AiAssist != nil && room.AiAssist[you] {
		e.AiAssistEnabled = true
		if room.State != nil && room.AiAssistMuted != nil {
			if sk := aiAssistSeriesKey(room.State, you); sk != "" && room.AiAssistMuted[you] == sk {
				e.AiAssistMuted = true
			}
		}
	}
	if room.aiAssistVisual != nil && you >= 0 && you == room.aiAssistVisual.Seat {
		visCopy := *room.aiAssistVisual
		e.AiAssistVisual = &visCopy
	}
	if act := sanitizeExecutedActionForViewer(room.lastExecutedAction, you); act != nil {
		e.LastExecutedAction = act
	}
	if you >= 0 && len(room.recentExecutedActions) > 0 {
		filtered := make([]ExecutedAction, 0, len(room.recentExecutedActions))
		for i := range room.recentExecutedActions {
			if act := sanitizeExecutedActionForViewer(&room.recentExecutedActions[i], you); act != nil {
				filtered = append(filtered, *act)
			}
		}
		if len(filtered) > 0 {
			e.RecentExecutedActions = filtered
		}
	}
	if you >= 0 && room.ExamSeats != nil && room.ExamSeats[you] {
		e.ExamMode = true
	}
	if you >= 0 && room.ForceUndoUsed != nil && room.ForceUndoUsed[you] {
		e.ForceUndoUsed = true
	}
	if room.State != nil {
		v := projectedStateView(room.State, you)
		e.State = &v
		e.Undo = room.undoStatus(you)
		e.ForceUndo = room.forceUndoView(you, e.Undo)
		e.Journal = room.journal()
		// RT-33/RT-35: Only fetch Python legal options when `you` can actually decide, and cache per (seq, gen, you)
		// to eliminate redundant serial IPC calls while holding `room.Lock()`.
		if eng == "python" && room.pyWorker != nil && you >= 0 && playerCanDecide(room.State, you) {
			curSeq := len(room.Events)
			curGen := room.pyWorker.Gen()
			if curGen == 0 || room.pyBuiltGen != curGen || room.legalOptsCacheSeq != curSeq || room.legalOptsCache == nil {
				room.legalOptsCacheSeq = curSeq
				room.legalOptsCache = map[int][]PyLegalOption{}
			}
			opts, cached := room.legalOptsCache[you]
			if !cached {
				if err := room.ensurePyRoomLocked(room.pyWorker); err == nil {
					genBefore := room.pyWorker.Gen()
					fetched, err := room.pyWorker.LegalOptionsView(room.Code, you)
					if shouldAutoRebuildAndRetry(room.pyWorker, genBefore, err) {
						if rerr := room.ensurePyRoomLocked(room.pyWorker); rerr == nil {
							fetched, err = room.pyWorker.LegalOptionsView(room.Code, you)
						}
					}
					if err == nil {
						opts = fetched
						if room.legalOptsCache == nil || room.legalOptsCacheSeq != curSeq {
							room.legalOptsCacheSeq = curSeq
							room.legalOptsCache = map[int][]PyLegalOption{}
						}
						room.legalOptsCache[you] = opts
					}
				}
			}
			if opts != nil {
				e.PyLegalOptions = opts
				syncPythonAssociationProjectOptions(e.State, you, opts)
				syncPythonAvailableBuilds(e.State, you, opts)
				syncPythonCardPlayability(e.State, you, opts)
			}
		}
	}
	return e
}

func projectedStateView(st *game.State, you int) game.View {
	v := roomProjection(st, you)
	// RT-28: Defense-in-depth — private card picks (`ab_pick` / `scavenging` / `perception`)
	// must NEVER leak in `Revealed` or `Resolution.Input` to opponents or spectators.
	if st != nil && st.Resolution != nil && st.Resolution.Input != nil && you != st.Resolution.Player {
		switch st.Resolution.Input.Kind {
		case "scavenging", "perception", "ab_pick":
			v.Revealed = nil
			if v.Resolution != nil {
				v.Resolution.Input = nil
			}
		}
	}
	stripDisplaySlotFees(&v)
	return v
}

// Keep display card cost badges focused on card admission discounts (such as partner zoos)
// without folding the slot fee in only during direct-play windows; direct-play slot fees are
// still shown explicitly alongside the card cost in the UI and playability checks.
func stripDisplaySlotFees(v *game.View) {
	if v == nil || len(v.CardValues) == 0 {
		return
	}
	for _, id := range v.Display {
		if id == "" {
			continue
		}
		cv, ok := v.CardValues[id]
		if !ok || cv.Cost == nil {
			continue
		}
		kept := make([]game.CardValueSource, 0, len(cv.Cost.Sources))
		current := cv.Cost.Current
		removedDisplay := false
		for _, src := range cv.Cost.Sources {
			if src.Source == "display" {
				current -= src.Delta
				removedDisplay = true
				continue
			}
			kept = append(kept, src)
		}
		if !removedDisplay {
			continue
		}
		costCopy := *cv.Cost
		costCopy.Current = max(0, current)
		costCopy.Sources = kept
		if len(kept) == 0 && costCopy.Printed == 0 && costCopy.Current == 0 {
			cv.Cost = nil
		} else {
			cv.Cost = &costCopy
		}
		v.CardValues[id] = cv
	}
}

var (
	sponsorBuildingShapesOnce sync.Once
	sponsorBuildingShapesData map[string][]game.Hex
)

func buildingShapesWithSponsors() map[string][]game.Hex {
	sponsorBuildingShapesOnce.Do(func() {
		shapes := map[string][]game.Hex{}
		for k, v := range game.BuildingShapes() {
			cp := make([]game.Hex, len(v))
			copy(cp, v)
			shapes[k] = cp
		}
		var ref struct {
			Cards []struct {
				ID    string `json:"id"`
				Set   string `json:"set"`
				Facts struct {
					UniqueBuilding struct {
						Present bool     `json:"present"`
						Cells   [][2]int `json:"cells"`
					} `json:"uniqueBuilding"`
				} `json:"facts"`
			} `json:"cards"`
		}
		if err := json.Unmarshal(game.Reference(), &ref); err == nil {
			seenSet := map[string]string{}
			for _, c := range ref.Cards {
				ub := c.Facts.UniqueBuilding
				if !ub.Present || len(ub.Cells) == 0 || c.ID == "" {
					continue
				}
				if prev, ok := seenSet[c.ID]; ok && prev == "marine" && c.Set != "marine" {
					continue
				}
				baseQ, baseR := ub.Cells[0][0], ub.Cells[0][1]
				norm := make([]game.Hex, 0, len(ub.Cells))
				for _, cell := range ub.Cells {
					norm = append(norm, game.Hex{Q: cell[0] - baseQ, R: cell[1] - baseR})
				}
				shapes["sponsor_"+c.ID] = norm
				seenSet[c.ID] = c.Set
			}
		}
		sponsorBuildingShapesData = shapes
	})
	return sponsorBuildingShapesData
}

func syncPythonAvailableBuilds(v *game.View, you int, opts []PyLegalOption) {
	if v == nil || len(v.Pending) == 0 || v.Pending[0].Kind != "buildNext" || v.Pending[0].Player != you {
		return
	}
	seen := map[string]bool{}
	avail := []game.BuildOption{}
	add := func(kind string, size int, extra bool) {
		if kind == "" || size <= 0 {
			return
		}
		if kind == "aviary" {
			kind = "large_bird_aviary"
		}
		k := fmt.Sprintf("%s:%d:%v", kind, size, extra)
		if seen[k] {
			return
		}
		seen[k] = true
		avail = append(avail, game.BuildOption{Kind: kind, Size: size, Extra: extra})
	}
	for _, opt := range opts {
		keySlice, ok := opt.Key.([]any)
		if !ok || len(keySlice) < 3 {
			continue
		}
		verb, _ := keySlice[0].(string)
		if verb != "build" && verb != "build_extra" && verb != "engineer" {
			continue
		}
		kind, _ := keySlice[1].(string)
		size := 0
		switch n := keySlice[2].(type) {
		case float64:
			size = int(n)
		case int:
			size = n
		default:
			continue
		}
		if verb == "engineer" {
			if v.Resolution == nil || !v.Resolution.Upgraded || size > v.Resolution.Remaining {
				continue
			}
			add(kind, size, false)
			continue
		}
		add(kind, size, verb == "build_extra")
	}
	v.AvailableBuilds = &avail
}

func syncPythonAssociationProjectOptions(v *game.View, you int, opts []PyLegalOption) {
	if v == nil || len(v.Pending) == 0 || v.Pending[0].Kind != "associationNext" || v.Pending[0].Player != you {
		return
	}
	projOpts := map[string][]int{}
	addTier := func(pid string, tier int) {
		if pid == "" || tier < 0 {
			return
		}
		tiers := projOpts[pid]
		for _, t := range tiers {
			if t == tier {
				return
			}
		}
		projOpts[pid] = append(tiers, tier)
	}
	for _, opt := range opts {
		keySlice, ok := opt.Key.([]any)
		if !ok || len(keySlice) < 3 {
			continue
		}
		verb, _ := keySlice[0].(string)
		var pid string
		switch verb {
		case "support", "release", "play_project", "play_release":
			pid, _ = keySlice[1].(string)
		case "play_project_display", "play_release_display":
			if idxF, ok := keySlice[1].(float64); ok {
				idx := int(idxF)
				if idx >= 0 && idx < len(v.Display) {
					pid = v.Display[idx]
				}
			}
		default:
			continue
		}
		if posF, ok := keySlice[2].(float64); ok {
			addTier(pid, int(posF)-1)
		}
	}
	v.AssociationProjectOptions = projOpts
}

func syncPythonCardPlayability(v *game.View, you int, opts []PyLegalOption) {
	if v == nil || len(v.Pending) == 0 || v.Pending[0].Player != you {
		return
	}
	pkind := v.Pending[0].Kind
	if pkind != "sponsorNext" && pkind != "animalNext" {
		return
	}
	ctx := "sponsors"
	if pkind == "animalNext" {
		ctx = "animals"
	}
	legalIDs := map[string]bool{}
	for _, opt := range opts {
		keySlice, ok := opt.Key.([]any)
		if !ok || len(keySlice) < 2 {
			continue
		}
		verb, _ := keySlice[0].(string)
		switch verb {
		case "play", "aquarium_play":
			if cid, ok := keySlice[1].(string); ok && cid != "" {
				legalIDs[cid] = true
			}
		case "play_display", "aquarium_play_display":
			if idxF, ok := keySlice[1].(float64); ok {
				idx := int(idxF)
				if idx >= 0 && idx < len(v.Display) && v.Display[idx] != "" {
					legalIDs[v.Display[idx]] = true
				}
			}
		}
	}
	if len(legalIDs) == 0 {
		return
	}
	if v.CardPlayability == nil {
		v.CardPlayability = map[string]game.CardPlayability{}
	}
	for cid := range legalIDs {
		cur, exists := v.CardPlayability[cid]
		if !exists || !cur.Playable {
			cCtx := cur.Context
			if cCtx == "" {
				cCtx = ctx
			}
			v.CardPlayability[cid] = game.CardPlayability{Playable: true, Reasons: nil, Context: cCtx}
		}
		if v.CardConditions != nil {
			if cond, ok := v.CardConditions[cid]; ok && !cond.Playable {
				cCtx := cond.Context
				if cCtx == "" || cCtx == "root" {
					cCtx = ctx
				}
				v.CardConditions[cid] = game.CardPlayability{Playable: true, Reasons: nil, Context: cCtx}
			}
		}
	}
}

func (s *Server) save(room *Room) error {
	// RT-34: Keep tactical exercise rooms strictly in-memory so `/exercises` never pollutes `saves/`.
	if room != nil && strings.TrimSpace(room.Exercise) != "" {
		return nil
	}
	b, err := json.MarshalIndent(room.Record, "", "  ")
	if err != nil {
		return err
	}
	path := filepath.Join(s.saves, room.Code+".json")
	tmp := path + ".tmp"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	_, err = f.Write(b)
	if err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return replaceJournal(tmp, path)
}

func replaceJournal(tmp, path string) error {
	var err error
	for i := 0; i < 6; i++ {
		err = os.Rename(tmp, path)
		if err == nil || !os.IsPermission(err) {
			return err
		}
		if i < 5 {
			time.Sleep(time.Duration(25*(1<<i)) * time.Millisecond)
		}
	}
	return err
}

func rebuild(rec Record, at int) (*game.State, error) {
	h, err := rebuildHistory(rec, at)
	if err != nil || len(h) == 0 {
		return nil, err
	}
	return h[len(h)-1], nil
}

func rebuildHistory(rec Record, at int) ([]*game.State, error) {
	if !rec.Started {
		return nil, nil
	}
	if err := freezeUpgradeRuleEpoch(&rec); err != nil {
		return nil, err
	}
	upgradeCutover := *rec.UpgradeRulesFromSeq
	names := []string{}
	for _, p := range rec.Seats {
		names = append(names, p.Name)
	}
	initialRep, repErr := recordInitialReputation(rec)
	if repErr != nil {
		return nil, repErr
	}
	st, err := game.NewConfiguredForReplay(names, rec.Seed, rec.Options, initialRep)
	if err != nil {
		return nil, err
	}
	if rec.Exercise != "" {
		var err error
		st, err = game.NewExerciseForReplay(rec.Exercise, rec.Seed, initialRep)
		if err != nil {
			return nil, err
		}
	}
	st.LegacyMap11UpgradeCap = upgradeCutover > 0
	st, err = applyUpgradeRepairs(rec, st, 0)
	if err != nil {
		return nil, err
	}
	history := []*game.State{st}
	for i := 0; i < at; i++ {
		var err error
		if rec.Events[i].Seq != i+1 {
			return nil, fmt.Errorf("事件序号损坏")
		}
		ev := rec.Events[i]
		if ev.Command.Kind == "undo" {
			prefix := rec
			prefix.Events = rec.Events[:i]
			room := &Room{Record: prefix, State: st, History: history}
			var expected game.Event
			if isForceUndoMode(ev.Command.Mode) {
				st, expected, err = room.forceUndo(ev.Command)
			} else {
				st, expected, err = room.undo(ev.Command)
			}
			if err == nil && (ev.UndoTo == nil || expected.UndoTo == nil || *ev.UndoTo != *expected.UndoTo || ev.ObjectiveOnly != expected.ObjectiveOnly) {
				err = fmt.Errorf("撤回目标不符合当时的合法范围")
			}
		} else if ev.UndoTo != nil || ev.ObjectiveOnly {
			err = fmt.Errorf("普通命令包含撤回字段")
		} else {
			st, err = game.Apply(st, ev.Command)
		}
		if err != nil {
			return nil, fmt.Errorf("事件 %d: %w", i+1, err)
		}
		st.LegacyMap11UpgradeCap = i+1 < upgradeCutover
		st, err = applyUpgradeRepairs(rec, st, i+1)
		if err != nil {
			return nil, fmt.Errorf("事件 %d 升级补偿: %w", i+1, err)
		}
		history = append(history, st)
	}
	return history, nil
}

func (s *Server) load() error {
	return filepath.WalkDir(s.saves, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || !strings.HasSuffix(path, ".json") {
			return nil
		}
		b, e := os.ReadFile(path)
		if e != nil {
			return e
		}
		var rec Record
		if e = json.Unmarshal(b, &rec); e == nil && rec.Version != game.RulesVersion {
			e = errors.New("规则版本不兼容")
		}
		if e == nil && normalizedRoomEngine(rec.Engine) != "python" && !compatibleContent(rec.Version, rec.ContentHash, game.ContentHash()) {
			e = errors.New("结算规则或卡牌内容版本不兼容，原存档已保留")
		}
		if e == nil && (!codePattern.MatchString(rec.Code) || rec.Capacity < 1 || rec.Capacity > 4 || len(rec.Seats) > rec.Capacity || (rec.Started && len(rec.Seats) != rec.Capacity)) {
			e = errors.New("存档头无效")
		}
		if e == nil {
			eng, pol, errEP := normalizeEnginePolicy(rec.Engine, rec.BotPolicy)
			if errEP != nil {
				e = errEP
			} else {
				rec.Engine, rec.BotPolicy = eng, pol
				if eng == "python" {
					e = validatePythonOptions(rec.Options, rec.Capacity)
				}
			}
		}
		if e == nil {
			normalizeLobby(&rec)
			for _, p := range rec.Seats {
				if rec.Started && p.Hash == "" {
					e = errors.New("开局存档有空席位")
				}
			}
		}
		if e == nil {
			seen := map[int]bool{}
			for _, bot := range rec.BotSeats {
				if bot < 0 || bot >= len(rec.Seats) || rec.Seats[bot].Hash == "" || seen[bot] {
					e = errors.New("机器人席位无效")
					break
				}
				seen[bot] = true
			}
		}
		var st *game.State
		var history []*game.State
		if e == nil {
			if normalizedRoomEngine(rec.Engine) == "python" {
				if rec.Started {
					if s.pyWorker == nil {
						e = errors.New("Python 存档需要启用 -py-worker")
					} else {
						names := make([]string, len(rec.Seats))
						for i, seat := range rec.Seats {
							if strings.TrimSpace(seat.Name) != "" {
								names[i] = seat.Name
							} else {
								names[i] = fmt.Sprintf("Player %d", i+1)
							}
						}
						history, e = s.pyWorker.RebuildRoom(rec.Code, rec.Seed, names, rec.Options, rec.Events, rec.PythonMergeEffects)
						if e == nil && len(history) > 0 {
							st = history[len(history)-1]
						}
					}
				}
			} else {
				e = freezeUpgradeRuleEpoch(&rec)
				if e == nil {
					e = freezeInitialReputation(&rec)
				}
				if e == nil {
					history, e = rebuildHistory(rec, len(rec.Events))
					if len(history) > 0 {
						st = history[len(history)-1]
					}
				}
			}
		}
		if e != nil {
			s.loadErrors = append(s.loadErrors, filepath.Base(path)+": "+e.Error())
			log.Printf("Skipping damaged save %s: %v", path, e)
			return nil
		}
		if rec.Requests == nil {
			rec.Requests = map[string]int{}
		}
		rec.ContentHash = game.ContentHash()
		var pyGen uint64
		if normalizedRoomEngine(rec.Engine) == "python" && rec.Started && s.pyWorker != nil {
			pyGen = s.pyWorker.Gen()
		}
		s.rooms[rec.Code] = &Room{
			Record:      rec,
			State:       st,
			History:     history,
			pyWorker:    s.pyWorker,
			pyBuiltGen:  pyGen,
			pyBuiltSeq:  len(rec.Events),
			subscribers: map[chan struct{}]bool{},
		}
		return nil
	})
}

func notify(r *Room) {
	for c := range r.subscribers {
		select {
		case c <- struct{}{}:
		default:
		}
	}
}

func (s *Server) create(w http.ResponseWriter, r *http.Request) {
	var in struct {
		TimeoutSeconds int              `json:"timeoutSeconds"`
		Name           string           `json:"name"`
		Role           string           `json:"role"`
		Capacity       int              `json:"capacity"`
		Seed           uint64           `json:"seed"`
		Local          bool             `json:"local"`
		Bots           int              `json:"bots"`
		Engine         string           `json:"engine"`
		BotPolicy      string           `json:"botPolicy"`
		BotBudget      string           `json:"botBudget"`
		BotCompute     string           `json:"botCompute"`
		AiAssist       *bool            `json:"aiAssist,omitempty"`
		ExamMode       *bool            `json:"examMode,omitempty"`
		Options        game.GameOptions `json:"options"`
	}
	if !read(w, r, &in) {
		return
	}
	if !validTimeout(in.TimeoutSeconds) {
		sendError(w, 400, errors.New("操作超时须为0（关闭）或30–3600秒"))
		return
	}
	if in.Capacity < 1 || in.Capacity > 4 {
		sendError(w, 400, errors.New("人数须为 1–4"))
		return
	}
	if !validRole(in.Role) || in.Role == "spectator" && in.Local {
		sendError(w, 400, errors.New("房间身份无效"))
		return
	}
	maxBots := in.Capacity - 1
	if in.Role == "spectator" {
		maxBots = in.Capacity
	}
	if in.Bots < 0 || in.Bots > maxBots || in.Local && in.Bots > 0 {
		sendError(w, 400, errors.New("机器人数须少于总人数；机器人对局请关闭本机多席模式"))
		return
	}
	in.Name = strings.TrimSpace(in.Name)
	if in.Name == "" || len([]rune(in.Name)) > 24 {
		sendError(w, 400, errors.New("昵称须为 1–24 字"))
		return
	}
	if strings.TrimSpace(in.Engine) == "" {
		in.Engine = s.defaultEngine
	}
	eng, pol, err := normalizeEnginePolicy(in.Engine, in.BotPolicy)
	if err != nil {
		sendError(w, 400, err)
		return
	}
	if pol == "go-u180" && (s.u180Eligible == nil || s.u180Advisor == nil) {
		sendError(w, 400, errors.New("当前后端未安装 go-u180 适配器，请改用 go-h 或 Python 引擎"))
		return
	}
	if strings.TrimSpace(in.BotBudget) != "" && !isValidBotBudget(in.BotBudget) {
		sendError(w, 400, errors.New("无效的 AI 思考深度 botBudget 参数"))
		return
	}
	if eng == "python" && s.pyWorker == nil {
		sendError(w, 400, errors.New("Python worker 未配置（请通过 -py-worker 启动暂存服）"))
		return
	}
	if in.Seed == 0 {
		in.Seed = uint64(time.Now().UnixNano())
	}
	options, err := game.NormalizeOptions(in.Options, in.Capacity)
	if err != nil {
		sendError(w, 400, err)
		return
	}
	if eng == "python" {
		if err := validatePythonOptions(options, in.Capacity); err != nil {
			sendError(w, 400, err)
			return
		}
		if in.Bots > 0 {
			if err := validatePythonBotOptions(pol, options); err != nil {
				sendError(w, 400, err)
				return
			}
		}
	}
	t := randomToken(32)
	room := &Room{
		Record: Record{
			Engine:              eng,
			BotPolicy:           pol,
			BotBudget:           normalizedBotBudget(in.BotBudget),
			BotCompute:          normalizedBotCompute(in.BotCompute),
			InitialReputation:   newInitialReputation(),
			UpgradeRulesFromSeq: newUpgradeRuleEpoch(),
			HostHash:            hash(t),
			Version:             game.RulesVersion,
			ContentHash:         game.ContentHash(),
			Code:                strings.ToUpper(randomToken(4)),
			Capacity:            in.Capacity,
			Seed:                in.Seed,
			Seats:               make([]Seat, in.Capacity),
			Events:              []game.Event{},
			Requests:            map[string]int{},
		},
		pyWorker:    s.pyWorker,
		subscribers: map[chan struct{}]bool{},
	}
	if in.Role == "spectator" {
		room.Spectators = []Seat{{in.Name, hash(t)}}
	} else {
		room.Seats[0] = Seat{in.Name, hash(t)}
		if in.AiAssist != nil && *in.AiAssist {
			room.AiAssist = map[int]bool{0: true}
		}
		if in.ExamMode != nil && *in.ExamMode {
			room.ExamSeats = map[int]bool{0: true}
		}
	}
	room.TimeoutSeconds = in.TimeoutSeconds
	room.Options = options
	for i := 0; i < in.Bots; i++ {
		room.appendBot()
	}
	tokens := []string{t}
	if in.Local {
		for i := 1; i < in.Capacity; i++ {
			tk := randomToken(32)
			tokens = append(tokens, tk)
			room.Seats[i] = Seat{fmt.Sprintf("训练员 %d", i+1), hash(tk)}
		}
	}
	if err := s.save(room); err != nil {
		sendError(w, 500, err)
		return
	}
	s.Lock()
	s.rooms[room.Code] = room
	s.Unlock()
	send(w, 201, map[string]any{"room": tokenEnvelope(room, t), "token": t, "localTokens": tokens})
}

func (s *Server) join(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Name     string `json:"name"`
		Role     string `json:"role"`
		Seat     *int   `json:"seat"`
		AiAssist *bool  `json:"aiAssist,omitempty"`
		ExamMode *bool  `json:"examMode,omitempty"`
	}
	if !read(w, r, &in) {
		return
	}
	room, e := s.get(r)
	if e != nil {
		sendError(w, 404, e)
		return
	}
	room.Lock()
	defer room.Unlock()
	if !validRole(in.Role) {
		sendError(w, 400, errors.New("房间身份无效"))
		return
	}
	index := emptySeat(room)
	if in.Seat != nil && in.Role != "spectator" {
		index = *in.Seat
		if index < 0 || index >= room.Capacity {
			sendError(w, 400, errors.New("座位无效"))
			return
		}
		if index < len(room.Seats) && room.Seats[index].Hash != "" {
			index = -1
		}
	}
	if in.Role != "spectator" && (room.Started || index < 0) {
		sendError(w, 409, errors.New("房间已满或已开始；原玩家请使用本浏览器保存的身份重连"))
		return
	}
	in.Name = strings.TrimSpace(in.Name)
	if in.Name == "" || len([]rune(in.Name)) > 24 {
		sendError(w, 400, errors.New("昵称须为 1–24 字"))
		return
	}
	token := randomToken(32)
	normalizeLobby(&room.Record)
	oldSeats := append([]Seat{}, room.Seats...)
	oldSpectators := append([]Seat{}, room.Spectators...)
	if in.Role == "spectator" {
		room.Spectators = append(room.Spectators, Seat{in.Name, hash(token)})
	} else {
		room.Seats[index] = Seat{in.Name, hash(token)}
		if in.AiAssist != nil && *in.AiAssist {
			if room.AiAssist == nil {
				room.AiAssist = map[int]bool{}
			}
			room.AiAssist[index] = true
		}
		if in.ExamMode != nil && *in.ExamMode {
			if room.ExamSeats == nil {
				room.ExamSeats = map[int]bool{}
			}
			room.ExamSeats[index] = true
		}
	}
	room.ConfigRevision++
	if err := s.save(room); err != nil {
		room.Seats, room.Spectators = oldSeats, oldSpectators
		room.ConfigRevision--
		sendError(w, 500, err)
		return
	}
	notify(room)
	send(w, 200, map[string]any{"token": token, "room": tokenEnvelope(room, token)})
}

func (s *Server) start(w http.ResponseWriter, r *http.Request) {
	room, e := s.get(r)
	if e != nil {
		sendError(w, 404, e)
		return
	}
	room.Lock()
	defer room.Unlock()
	if !host(room, requestToken(r)) {
		sendError(w, 403, errors.New("只有房主可以开始"))
		return
	}
	eng := normalizedRoomEngine(room.Engine)
	if eng == "python" {
		if err := validatePythonOptions(room.Options, room.Capacity); err != nil {
			sendError(w, 409, err)
			return
		}
		if len(room.BotSeats) > 0 {
			if err := validatePythonBotOptions(room.BotPolicy, room.Options); err != nil {
				sendError(w, 409, err)
				return
			}
		}
	} else if !game.CompetitiveReady() && !s.allowUnverifiedFixture {
		if err := game.ValidateEarlyAccess(room.Options, room.Capacity); err != nil {
			sendError(w, 409, err)
			return
		}
	}
	if !room.Started {
		if len(room.Seats) != room.Capacity || emptySeat(room) >= 0 {
			sendError(w, 409, errors.New("请等待所有席位加入"))
			return
		}
		room.InitialReputation = newInitialReputation()
		room.ContentHash = game.ContentHash()
		room.Started = true
		var err error
		if eng == "python" {
			if room.pyWorker == nil {
				room.pyWorker = s.pyWorker
			}
			if room.pyWorker == nil {
				room.Started = false
				sendError(w, 500, errors.New("Python worker 未初始化"))
				return
			}
			room.PythonMergeEffects = true
			room.State, err = room.pyWorker.InitRoom(room.Code, room.Seed, roomSeatNames(room), room.Options, room.PythonMergeEffects)
			if err == nil {
				room.pyBuiltGen = room.pyWorker.Gen()
				room.pyBuiltSeq = 0
				room.invalidatePyCachesLocked()
			}
		} else {
			room.State, err = rebuild(room.Record, 0)
		}
		if err != nil {
			room.Started = false
			room.State = nil
			room.History = nil
			sendError(w, 400, err)
			return
		}
		room.History = []*game.State{room.State}
		room.TurnClock = nextTurnClock(room.TurnClock, nil, room.State, game.Command{}, time.Now().UnixMilli())
		room.DecisionClock = decisionClock(room.State, len(room.Events), time.Now().UnixMilli())
		if e := s.save(room); e != nil {
			room.Started = false
			room.State = nil
			room.History = nil
			room.DecisionClock = nil
			room.TurnClock = nil
			sendError(w, 500, e)
			return
		}
		notify(room)
	}
	s.scheduleBotLocked(room)
	send(w, 200, responseEnvelope(room, r))
}

func (s *Server) view(w http.ResponseWriter, r *http.Request) {
	room, e := s.get(r)
	if e != nil {
		sendError(w, 404, e)
		return
	}
	room.Lock()
	defer room.Unlock()
	if !registered(room, requestToken(r)) {
		sendError(w, 401, errors.New("玩家身份已失效，请使用原浏览器恢复"))
		return
	}
	send(w, 200, responseEnvelope(room, r))
}

func (s *Server) command(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Expected int          `json:"expected"`
		ID       string       `json:"id"`
		Command  game.Command `json:"command"`
	}
	if !read(w, r, &in) {
		return
	}
	room, e := s.get(r)
	if e != nil {
		sendError(w, 404, e)
		return
	}
	room.Lock()
	defer room.Unlock()
	you := auth(r, room)
	if you < 0 {
		sendError(w, 401, errors.New("未登录此席位"))
		return
	}
	key := fmt.Sprintf("%d:%s", you, in.ID)
	if _, ok := room.Requests[key]; ok {
		send(w, 200, envelope(room, you))
		return
	}
	if len(in.ID) < 8 || len(in.ID) > 80 {
		sendError(w, 400, errors.New("缺少有效请求 ID"))
		return
	}
	if room.State == nil {
		sendError(w, 409, errors.New("房间尚未开始"))
		return
	}
	if in.Expected != len(room.Events) {
		sendError(w, 409, errors.New("局面已更新，请按最新局面重新操作"))
		return
	}
	in.Command.Player = you
	if in.Command.Kind == "undo" && isForceUndoMode(in.Command.Mode) {
		sendError(w, 403, errors.New("强制撤回必须通过专用强制撤回流程执行"))
		return
	}
	eng := normalizedRoomEngine(room.Engine)
	var next *game.State
	event := game.Event{Seq: len(room.Events) + 1, Command: in.Command}
	if eng == "python" {
		if room.pyWorker == nil {
			room.pyWorker = s.pyWorker
		}
		if room.pyWorker == nil {
			sendError(w, 500, errors.New("Python worker 未初始化"))
			return
		}
		if e = room.ensurePyRoomLocked(room.pyWorker); e != nil {
			sendError(w, 500, e)
			return
		}
		var execAct *ExecutedAction
		curSeq := len(room.Events)
		if in.Command.Kind == "undo" {
			var undoTo int
			var objectiveOnly bool
			genBefore := room.pyWorker.Gen()
			next, undoTo, objectiveOnly, e = room.pyWorker.UndoCommand(room.Code, you, in.Command, curSeq)
			if shouldAutoRebuildAndRetry(room.pyWorker, genBefore, e) {
				room.pyBuiltSeq = -1
				if rerr := room.ensurePyRoomLocked(room.pyWorker); rerr == nil {
					next, undoTo, objectiveOnly, e = room.pyWorker.UndoCommand(room.Code, you, in.Command, curSeq)
				}
			}
			if e != nil {
				sendError(w, 422, e)
				return
			}
			event.UndoTo = &undoTo
			event.ObjectiveOnly = objectiveOnly
			room.lastExecutedAction = nil
		} else {
			genBefore := room.pyWorker.Gen()
			next, execAct, e = room.pyWorker.ApplyCommand(room.Code, you, in.Command, curSeq)
			if shouldAutoRebuildAndRetry(room.pyWorker, genBefore, e) {
				room.pyBuiltSeq = -1
				if rerr := room.ensurePyRoomLocked(room.pyWorker); rerr == nil {
					next, execAct, e = room.pyWorker.ApplyCommand(room.Code, you, in.Command, curSeq)
				}
			}
			if e != nil {
				sendError(w, 422, e)
				return
			}
			room.recordExecutedAction(execAct)
		}
	} else {
		if len(room.History) == 0 {
			room.History, e = rebuildHistory(room.Record, len(room.Events))
			if e != nil {
				sendError(w, 500, e)
				return
			}
		}
		if in.Command.Kind == "undo" {
			next, event, e = room.undo(in.Command)
		} else {
			next, e = game.Apply(room.State, in.Command)
		}
		if e != nil {
			sendError(w, 422, e)
			return
		}
		next.LegacyMap11UpgradeCap = false
		next, e = applyUpgradeRepairs(room.Record, next, len(room.Events)+1)
		if e != nil {
			sendError(w, 422, e)
			return
		}
	}
	prevEventsLen := len(room.Events)
	prevHistoryLen := len(room.History)
	prevState := room.State
	prevDecisionClock, prevTimings := room.DecisionClock, len(room.DecisionTimings)
	prevClock := room.TurnClock
	hadMuted, prevMutedKey := false, ""
	if room.AiAssistMuted != nil {
		prevMutedKey, hadMuted = room.AiAssistMuted[you]
	}

	if in.Command.Kind == "undo" && event.UndoTo != nil && !event.ObjectiveOnly {
		undidAi := false
		for idx := *event.UndoTo; idx < prevEventsLen; idx++ {
			if idx >= 0 && room.Events[idx].Command.Mode == "ai-assist" {
				undidAi = true
				break
			}
		}
		if undidAi {
			if sk := aiAssistSeriesKey(next, you); sk != "" {
				if room.AiAssistMuted == nil {
					room.AiAssistMuted = map[int]string{}
				}
				room.AiAssistMuted[you] = sk
			}
		}
	}

	room.Events = append(room.Events, event)
	room.Requests[key] = event.Seq
	room.appendDecisionTiming(in.Command.Player, time.Now().UnixMilli())
	room.DecisionClock = decisionClock(next, len(room.Events), time.Now().UnixMilli())
	room.TurnClock = nextTurnClock(room.TurnClock, prevState, next, in.Command, time.Now().UnixMilli())
	room.State = next
	room.History = append(room.History, next)
	if eng == "python" && room.pyWorker != nil {
		room.pyBuiltGen = room.pyWorker.Gen()
		room.pyBuiltSeq = len(room.Events)
	}
	room.invalidatePyCachesLocked()
	room.aiAssistVisual = nil

	if e = s.save(room); e != nil {
		room.Events = room.Events[:prevEventsLen]
		room.History = room.History[:prevHistoryLen]
		room.State = prevState
		delete(room.Requests, key)
		room.DecisionClock = prevDecisionClock
		room.DecisionTimings = room.DecisionTimings[:prevTimings]
		room.TurnClock = prevClock
		if hadMuted {
			room.AiAssistMuted[you] = prevMutedKey
		} else if room.AiAssistMuted != nil {
			delete(room.AiAssistMuted, you)
		}
		if eng == "python" && room.pyWorker != nil {
			if rebuilt, _, rerr := room.pyWorker.RebuildRoomEx(room.Code, room.Seed, roomSeatNames(room), room.Options, room.Events, room.PythonMergeEffects, true); rerr == nil && len(rebuilt) > 0 {
				room.History = rebuilt
				room.State = rebuilt[len(rebuilt)-1]
				room.pyBuiltGen = room.pyWorker.Gen()
				room.pyBuiltSeq = len(room.Events)
				room.invalidatePyCachesLocked()
			}
		}
		sendError(w, 500, e)
		return
	}
	room.forceUndoReq = nil
	room.forceUndoNotice = nil
	notify(room)
	s.scheduleBotLocked(room)
	if eng == "python" && in.Command.Kind != "undo" {
		s.scheduleAiAssistLocked(room)
	}
	send(w, 200, envelope(room, you))
}

func aiAssistSeriesKey(st *game.State, seat int) string {
	if st == nil || st.Phase == "ended" || seat < 0 || seat >= len(st.Players) {
		return ""
	}
	return fmt.Sprintf("turn:%d:%d", seat, st.Players[seat].TurnsTaken)
}

func canAiAssistNowLocked(room *Room) (int, bool) {
	if room == nil || room.pyWorker == nil || normalizedRoomEngine(room.Engine) != "python" {
		return -1, false
	}
	if room.forceUndoReq != nil {
		return -1, false
	}
	if room.State == nil || room.State.Phase == "ended" {
		return -1, false
	}
	who := game.DecisionPlayer(room.State)
	if who < 0 || who >= room.Capacity || slices.Contains(room.BotSeats, who) {
		return -1, false
	}
	if room.AiAssist == nil || !room.AiAssist[who] {
		return -1, false
	}
	sk := aiAssistSeriesKey(room.State, who)
	if sk != "" && room.AiAssistMuted != nil && room.AiAssistMuted[who] == sk {
		return -1, false
	}
	return who, true
}

func (s *Server) scheduleAiAssistLocked(room *Room) {
	if room == nil || room.aiAssistRunning {
		return
	}
	if _, ok := canAiAssistNowLocked(room); !ok {
		return
	}
	room.aiAssistRunning = true
	go s.runAiAssistLoop(room)
}

func (s *Server) runAiAssistLoop(room *Room) {
	for steps := 0; steps < 24; steps++ {
		room.Lock()
		who, ok := canAiAssistNowLocked(room)
		if !ok {
			room.aiAssistRunning = false
			room.Unlock()
			return
		}
		expectedSeq := len(room.Events)
		code := room.Code
		pw := room.pyWorker
		if pw == nil {
			pw = s.pyWorker
			room.pyWorker = pw
		}
		if pw == nil {
			room.aiAssistRunning = false
			room.Unlock()
			return
		}
		needRebuild := pw.Gen() == 0 || room.pyBuiltGen != pw.Gen() || room.pyBuiltSeq != expectedSeq || len(room.History) != expectedSeq+1
		room.Unlock()

		// RT-35 / RT-61: Serialized lock-free RebuildRoom + AiAssistStep IPC OUTSIDE room.Lock()
		// with monotonic (gen, seq) protection so concurrent commands can never be rolled back.
		if needRebuild {
			if rerr := room.ensurePyRoomUnlocked(pw); rerr != nil {
				room.Lock()
				room.aiAssistRunning = false
				room.Unlock()
				return
			}
		}

		genBefore := pw.Gen()
		assistOK, cmd, summary, vis, err := pw.AiAssistStep(code, who)
		if shouldAutoRebuildAndRetry(pw, genBefore, err) {
			if rerr := room.ensurePyRoomUnlocked(pw); rerr == nil {
				assistOK, cmd, summary, vis, err = pw.AiAssistStep(code, who)
			}
		}
		if err != nil || !assistOK {
			room.Lock()
			room.aiAssistRunning = false
			room.Unlock()
			return
		}

		room.Lock()
		whoMid, okMid := canAiAssistNowLocked(room)
		if !okMid || whoMid != who || len(room.Events) != expectedSeq {
			room.aiAssistRunning = false
			room.Unlock()
			return
		}
		if vis == nil {
			vis = &AiAssistVisual{EffectIndex: -1}
		}
		vis.Seq = expectedSeq
		vis.Seat = who
		vis.Phase = "clicking"
		if vis.Label == "" {
			vis.Label = summary
		}
		vis.Nonce = time.Now().UnixNano()
		room.aiAssistVisual = vis
		notify(room)
		room.Unlock()

		time.Sleep(600 * time.Millisecond)

		room.Lock()
		who2, ok2 := canAiAssistNowLocked(room)
		if !ok2 || who2 != who || len(room.Events) != expectedSeq {
			room.aiAssistVisual = nil
			room.aiAssistRunning = false
			notify(room)
			room.Unlock()
			return
		}
		if rerr := room.ensurePyRoomLocked(pw); rerr != nil {
			room.aiAssistVisual = nil
			room.aiAssistRunning = false
			notify(room)
			room.Unlock()
			return
		}
		cmd.Player = who
		cmd.Mode = "ai-assist"
		genApply := pw.Gen()
		next, execAct, err := pw.ApplyCommand(room.Code, who, cmd, expectedSeq)
		if shouldAutoRebuildAndRetry(pw, genApply, err) {
			room.pyBuiltSeq = -1
			if rerr := room.ensurePyRoomLocked(pw); rerr == nil {
				next, execAct, err = pw.ApplyCommand(room.Code, who, cmd, expectedSeq)
			}
		}
		if err != nil {
			room.aiAssistVisual = nil
			room.aiAssistRunning = false
			notify(room)
			room.Unlock()
			return
		}
		ev := game.Event{Seq: len(room.Events) + 1, Command: cmd}
		room.Events = append(room.Events, ev)
		room.recordExecutedAction(execAct)
		room.DecisionClock = decisionClock(next, len(room.Events), time.Now().UnixMilli())
		room.TurnClock = nextTurnClock(room.TurnClock, room.State, next, cmd, time.Now().UnixMilli())
		room.State = next
		room.History = append(room.History, next)
		room.pyBuiltGen = pw.Gen()
		room.pyBuiltSeq = len(room.Events)
		room.invalidatePyCachesLocked()
		doneVis := *vis
		doneVis.Seq = len(room.Events)
		doneVis.Phase = "done"
		room.aiAssistVisual = &doneVis
		if serr := s.save(room); serr != nil {
			log.Printf("ai-assist save room %s (seq=%d) failed: %v", room.Code, len(room.Events), serr)
		}
		notify(room)
		s.scheduleBotLocked(room)
		room.Unlock()
	}
	room.Lock()
	room.aiAssistRunning = false
	room.Unlock()
}

func (s *Server) setAiAssist(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Enabled bool `json:"enabled"`
	}
	if !read(w, r, &in) {
		return
	}
	room, e := s.get(r)
	if e != nil {
		sendError(w, 404, e)
		return
	}
	room.Lock()
	defer room.Unlock()
	you := auth(r, room)
	if you < 0 {
		sendError(w, 403, errors.New("只有已入座玩家可独立开关 AI 决策辅助"))
		return
	}
	if room.AiAssist == nil {
		room.AiAssist = map[int]bool{}
	}
	hadPrev := room.AiAssist[you]
	hadMuted, prevMuted := false, ""
	if room.AiAssistMuted != nil {
		prevMuted, hadMuted = room.AiAssistMuted[you]
	}
	room.AiAssist[you] = in.Enabled
	if room.AiAssistMuted != nil {
		delete(room.AiAssistMuted, you)
	}
	room.aiAssistVisual = nil
	if e = s.save(room); e != nil {
		room.AiAssist[you] = hadPrev
		if hadMuted {
			room.AiAssistMuted[you] = prevMuted
		}
		sendError(w, 500, e)
		return
	}
	if in.Enabled && room.Started && normalizedRoomEngine(room.Engine) == "python" {
		if room.pyWorker == nil {
			room.pyWorker = s.pyWorker
		}
		if room.pyWorker != nil {
			s.scheduleAiAssistLocked(room)
		}
	}
	notify(room)
	s.scheduleBotLocked(room)
	send(w, 200, envelope(room, you))
}

func (s *Server) setBotBudget(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Budget  string `json:"budget"`
		Compute string `json:"compute"`
	}
	if !read(w, r, &in) {
		return
	}
	mode := strings.ToLower(strings.TrimSpace(in.Budget))
	compRaw := strings.ToLower(strings.TrimSpace(in.Compute))
	if mode == "" && compRaw == "" {
		sendError(w, 400, errors.New("请提供 AI 思考深度或算力模式"))
		return
	}
	if mode != "" && !isValidBotBudget(mode) {
		sendError(w, 400, errors.New("AI 思考深度仅支持 fast / standard / deep / low / medium / high / max / ultra"))
		return
	}
	if compRaw != "" && compRaw != "gpu" && compRaw != "cpu" {
		sendError(w, 400, errors.New("AI 算力模式仅支持 gpu 或 cpu"))
		return
	}
	room, e := s.get(r)
	if e != nil {
		sendError(w, 404, e)
		return
	}
	room.Lock()
	defer room.Unlock()
	you := auth(r, room)
	if you < 0 {
		sendError(w, 403, errors.New("只有房间内玩家可调整 AI 思考深度"))
		return
	}
	oldBudget, oldCompute := room.BotBudget, room.BotCompute
	if mode != "" {
		room.BotBudget = normalizedBotBudget(mode)
	}
	if compRaw != "" {
		room.BotCompute = normalizedBotCompute(compRaw)
	}
	if e = s.save(room); e != nil {
		room.BotBudget, room.BotCompute = oldBudget, oldCompute
		sendError(w, 500, e)
		return
	}
	notify(room)
	send(w, 200, envelope(room, you))
}

type SaveSummary struct {
	Code           string   `json:"code"`
	Started        bool     `json:"started"`
	Capacity       int      `json:"capacity"`
	Names          []string `json:"names"`
	Engine         string   `json:"engine"`
	BotPolicy      string   `json:"botPolicy"`
	BotBudget      string   `json:"botBudget"`
	BotCompute     string   `json:"botCompute,omitempty"`
	BotSeats       []int    `json:"botSeats,omitempty"`
	Events         int      `json:"events"`
	Phase          string   `json:"phase"`
	Turn           int      `json:"turn"`
	UpdatedAt      int64    `json:"updatedAt"`
	SizeBytes      int64    `json:"sizeBytes"`
	ActiveInMemory bool     `json:"activeInMemory"`
}

func (s *Server) listSaves(w http.ResponseWriter, r *http.Request) {
	entries, err := os.ReadDir(s.saves)
	if err != nil {
		sendError(w, 500, err)
		return
	}
	s.Lock()
	memRooms := make(map[string]*Room, len(s.rooms))
	for k, rm := range s.rooms {
		memRooms[k] = rm
	}
	s.Unlock()

	out := make([]SaveSummary, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		code := strings.TrimSuffix(entry.Name(), ".json")
		if !codePattern.MatchString(code) {
			continue
		}
		info, ierr := entry.Info()
		if ierr != nil {
			continue
		}
		path := filepath.Join(s.saves, entry.Name())
		b, rerr := os.ReadFile(path)
		if rerr != nil {
			continue
		}
		var rec Record
		if jerr := json.Unmarshal(b, &rec); jerr != nil {
			continue
		}
		names := make([]string, 0, len(rec.Seats))
		for idx, seat := range rec.Seats {
			if strings.TrimSpace(seat.Name) != "" {
				names = append(names, seat.Name)
			} else if idx < rec.Capacity {
				names = append(names, fmt.Sprintf("空位 %d", idx+1))
			}
		}
		eng := normalizedRoomEngine(rec.Engine)
		item := SaveSummary{
			Code:      code,
			Started:   rec.Started,
			Capacity:  rec.Capacity,
			Names:     names,
			Engine:    eng,
			BotPolicy:  normalizedBotPolicy(eng, rec.BotPolicy),
			BotBudget:  normalizedBotBudget(rec.BotBudget),
			BotCompute: normalizedBotCompute(rec.BotCompute),
			BotSeats:   append([]int{}, rec.BotSeats...),
			Events:    len(rec.Events),
			Phase:     "lobby",
			Turn:      0,
			UpdatedAt: info.ModTime().UnixMilli(),
			SizeBytes: info.Size(),
		}
		if rec.Started {
			item.Phase = "playing"
		}
		if rm, ok := memRooms[code]; ok {
			item.ActiveInMemory = true
			rm.Lock()
			if rm.State != nil {
				item.Phase = rm.State.Phase
				item.Turn = rm.State.Turn
			}
			rm.Unlock()
		}
		out = append(out, item)
	}
	slices.SortFunc(out, func(a, b SaveSummary) int {
		if b.UpdatedAt > a.UpdatedAt {
			return 1
		}
		if b.UpdatedAt < a.UpdatedAt {
			return -1
		}
		return strings.Compare(a.Code, b.Code)
	})
	send(w, 200, map[string]any{"saves": out})
}

func (s *Server) exportSave(w http.ResponseWriter, r *http.Request) {
	code := strings.ToUpper(r.PathValue("code"))
	if !codePattern.MatchString(code) {
		sendError(w, 400, errors.New("无效的存档房间号"))
		return
	}
	// RT-59: Block exporting raw `seed + events` while a match is not yet finished (`!gameOver`),
	// preventing mid-game deck/hidden-card reconstruction and `exam` bypass. Finished matches
	// remain unauthenticated per RT-46 user exemption.
	s.Lock()
	rm := s.rooms[code]
	s.Unlock()
	path := filepath.Join(s.saves, code+".json")
	if _, statErr := os.Stat(path); statErr != nil {
		if errors.Is(statErr, os.ErrNotExist) {
			sendError(w, 404, errors.New("存档不存在"))
			return
		}
		sendError(w, 500, statErr)
		return
	}
	ended := false
	if rm != nil {
		rm.Lock()
		ended = rm.Started && rm.State != nil && rm.State.Phase == "ended"
		rm.Unlock()
	}
	if !ended {
		sendError(w, 409, errors.New("对局结束后方可导出完整复盘存档（防止对局进行中泄露牌库种子与对手暗牌）"))
		return
	}
	b, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			sendError(w, 404, errors.New("存档不存在"))
			return
		}
		sendError(w, 500, err)
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="%s.json"`, code))
	w.WriteHeader(200)
	_, _ = w.Write(b)
}

func stopRoomResources(rm *Room) {
	if rm == nil {
		return
	}
	rm.Lock()
	rm.botStop = true
	if rm.timeoutTimer != nil {
		rm.timeoutTimer.Stop()
		rm.timeoutTimer = nil
	}
	rm.Unlock()
}

func (s *Server) deleteSave(w http.ResponseWriter, r *http.Request) {
	code := strings.ToUpper(r.PathValue("code"))
	if !codePattern.MatchString(code) {
		sendError(w, 400, errors.New("无效的存档房间号"))
		return
	}
	s.Lock()
	rm := s.rooms[code]
	delete(s.rooms, code)
	s.Unlock()
	stopRoomResources(rm)
	if s.pyWorker != nil {
		_ = s.pyWorker.DeleteRoom(code)
	}

	path := filepath.Join(s.saves, code+".json")
	err := os.Remove(path)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		sendError(w, 500, err)
		return
	}
	if rm == nil && errors.Is(err, os.ErrNotExist) {
		sendError(w, 404, errors.New("存档或房间不存在"))
		return
	}
	send(w, 200, map[string]any{"deleted": code})
}

func (s *Server) clearSaves(w http.ResponseWriter, r *http.Request) {
	s.Lock()
	oldRooms := make([]*Room, 0, len(s.rooms))
	for _, rm := range s.rooms {
		oldRooms = append(oldRooms, rm)
	}
	s.rooms = map[string]*Room{}
	s.Unlock()
	for _, rm := range oldRooms {
		stopRoomResources(rm)
		if s.pyWorker != nil {
			_ = s.pyWorker.DeleteRoom(rm.Code)
		}
	}

	entries, err := os.ReadDir(s.saves)
	if err != nil {
		sendError(w, 500, err)
		return
	}
	removed := 0
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		if err := os.Remove(filepath.Join(s.saves, entry.Name())); err == nil {
			removed++
		}
	}
	send(w, 200, map[string]any{"cleared": removed, "roomsCleared": len(oldRooms)})
}

func (s *Server) replay(w http.ResponseWriter, r *http.Request) {
	room, e := s.get(r)
	if e != nil {
		sendError(w, 404, e)
		return
	}
	room.Lock()
	defer room.Unlock()
	you := auth(r, room)
	if !registered(room, requestToken(r)) {
		sendError(w, 401, errors.New("回放需要此房间玩家身份"))
		return
	}
	at := len(room.Events)
	if raw := r.URL.Query().Get("at"); raw != "" {
		if _, e = fmt.Sscanf(raw, "%d", &at); e != nil {
			sendError(w, 400, e)
			return
		}
	}
	if at < 0 || at > len(room.Events) {
		sendError(w, 400, errors.New("回放位置超出范围"))
		return
	}
	var history []*game.State
	if normalizedRoomEngine(room.Engine) == "python" {
		if !room.Started {
			sendError(w, 400, errors.New("暂无回放"))
			return
		}
		if room.pyWorker == nil {
			room.pyWorker = s.pyWorker
		}
		if e = room.ensurePyRoomLocked(room.pyWorker); e != nil {
			sendError(w, 500, e)
			return
		}
		history = room.History[:at+1]
	} else {
		history, e = rebuildHistory(room.Record, at)
		if e != nil || len(history) == 0 {
			sendError(w, 400, errors.New("暂无回放"))
			return
		}
	}
	v := projectedStateView(history[len(history)-1], you)
	env := responseEnvelope(room, r)
	env.TurnClock = nil
	env.State = &v
	env.Seq = at
	env.Journal = journalHistory(history, room.Events[:at])
	env.Undo = UndoStatus{Reason: "回放仅供查看，返回最新局面后操作"}
	send(w, 200, env)
}

var upgrader = websocket.Upgrader{CheckOrigin: func(r *http.Request) bool { return r.Header.Get("Origin") == "" || sameOrigin(r) }}

func (s *Server) ws(w http.ResponseWriter, r *http.Request) {
	room, e := s.get(r)
	if e != nil {
		sendError(w, 404, e)
		return
	}
	conn, e := upgrader.Upgrade(w, r, nil)
	if e != nil {
		return
	}
	defer conn.Close()
	conn.SetReadLimit(1024)
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	var hello struct {
		Token string `json:"token"`
	}
	if e = conn.ReadJSON(&hello); e != nil {
		return
	}
	room.Lock()
	valid := registered(room, hello.Token)
	room.Unlock()
	if !valid {
		return
	}
	_ = conn.SetReadDeadline(time.Time{})
	ch := make(chan struct{}, 1)
	room.Lock()
	room.subscribers[ch] = true
	room.Unlock()
	defer func() { room.Lock(); delete(room.subscribers, ch); room.Unlock() }()
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			if _, _, e := conn.ReadMessage(); e != nil {
				return
			}
		}
	}()
	tick := time.NewTicker(20 * time.Second)
	defer tick.Stop()
	ch <- struct{}{}
	for {
		select {
		case <-done:
			return
		case <-ch:
			room.Lock()
			if !registered(room, hello.Token) {
				room.Unlock()
				return
			}
			v := tokenEnvelope(room, hello.Token)
			b, _ := json.Marshal(v)
			room.Unlock()
			_ = conn.SetWriteDeadline(time.Now().Add(5 * time.Second))
			if e := conn.WriteMessage(websocket.TextMessage, b); e != nil {
				return
			}
		case <-tick.C:
			_ = conn.SetWriteDeadline(time.Now().Add(5 * time.Second))
			if e := conn.WriteMessage(websocket.PingMessage, nil); e != nil {
				return
			}
		}
	}
}

const stagingControlsJS = `(function () {
  if (window.__arkStagingInit) return;
  window.__arkStagingInit = true;

  var POLICIES = {
    go: ["go-h"],
    python: ["python-ppo", "python-heuristic"]
  };
  var POLICY_LABELS = {
    "go-h": "go-h (legacy-full R3)",
    "python-ppo": "python-ppo (Arkos 2.2 1.80B + v10 / Arkos 2.2 Universal 600M + v10-MP)",
    "python-heuristic": "Python 启发式 Greedy（支持推广卡）",
    "go-h-bridge": "Go H 桥接（旧房间，仅部分阶段）"
  };

  var defaultEngine = "__DEFAULT_ROOM_ENGINE__";
  var selectedEngine = localStorage.getItem("arknova-live-engine-v1") || defaultEngine;
  if (!POLICIES[selectedEngine]) selectedEngine = defaultEngine;
  var selectedPolicy = localStorage.getItem("arknova-staging-bot-policy") || POLICIES[selectedEngine][0];
  if (POLICIES[selectedEngine].indexOf(selectedPolicy) < 0) selectedPolicy = POLICIES[selectedEngine][0];
  var selectedAiAssist = localStorage.getItem("arknova-ai-assist-v1") === "on";

  var currentRoom = null;
  var roomGeneration = 0;
  var sessionKey = "arknova-match";
  var lastRoomToken = "";
  var settingsError = "";
  var panelExpanded = false;
  var busyCommand = false;
  var busyAiAssist = false;
  var deadRooms = Object.create(null);
  var origFetch = window.fetch.bind(window);
  var OrigWebSocket = window.WebSocket;

  function genReqId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID().replace(/-/g, "").slice(0, 16);
    }
    return "st" + Date.now().toString(16) + Math.random().toString(16).slice(2, 10);
  }

  function readSession() {
    try {
      return JSON.parse(localStorage.getItem(sessionKey));
    } catch (_) {
      return null;
    }
  }

  function getSessionToken() {
    if (lastRoomToken) return lastRoomToken;
    var session = readSession();
    return session && currentRoom && session.code === currentRoom.code ? session.token : "";
  }

  function clearCurrentRoom() {
    roomGeneration++;
    currentRoom = null;
    window.__arkStagingRoom = null;
    lastRoomToken = "";
    busyCommand = false;
    busyAiAssist = false;
    panelExpanded = false;
    settingsError = "";
    renderBar();
  }

  function pruneDeadRoom(code) {
    var norm = String(code || "").toUpperCase();
    if (!norm) return;
    deadRooms[norm] = true;
    try {
      var cur = readSession();
      if (cur && String(cur.code || "").toUpperCase() === norm) {
        removeItem.call(localStorage, sessionKey);
      }
      var rawHist = localStorage.getItem("arknova-room-history");
      if (rawHist) {
        var arr = JSON.parse(rawHist);
        if (Array.isArray(arr)) {
          var nextArr = arr.filter(function (item) {
            return !(item && String(item.code || "").toUpperCase() === norm);
          });
          localStorage.setItem("arknova-room-history", JSON.stringify(nextArr));
        }
      }
    } catch (_) {}
    if (currentRoom && String(currentRoom.code || "").toUpperCase() === norm) {
      clearCurrentRoom();
    }
  }

  var removeItem = Storage.prototype.removeItem;
  Storage.prototype.removeItem = function (key) {
    removeItem.call(this, key);
    if (this === localStorage && key === sessionKey) clearCurrentRoom();
  };

  function toggleAiAssistSetting(wantEnabled) {
    if (currentRoom && currentRoom.code) {
      if (currentRoom.you < 0 || busyAiAssist) return;
      var tk = getSessionToken();
      if (!tk) return;
      busyAiAssist = true;
      var generation = roomGeneration;
      syncAiAssistUI();
      origFetch("/api/rooms/" + currentRoom.code + "/ai-assist", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": "Bearer " + tk
        },
        body: JSON.stringify({ enabled: !!wantEnabled })
      }).then(async function (r) {
        var data = await r.json().catch(function () { return null; });
        if (!r.ok) throw new Error((data && data.error) || "设置 AI 辅助失败");
        if (generation === roomGeneration) handleRoomEnvelope(data);
      }).catch(function (err) {
        if (generation === roomGeneration) settingsError = err.message || String(err);
      }).finally(function () {
        if (generation === roomGeneration) {
          busyAiAssist = false;
          renderBar();
        }
      });
      return;
    }
    selectedAiAssist = !!wantEnabled;
    localStorage.setItem("arknova-ai-assist-v1", selectedAiAssist ? "on" : "off");
    syncAiAssistUI();
  }

  function ensureTurnBarAiButton() {
    var turnBar = document.querySelector(".turn-bar");
    if (!turnBar) return null;
    var btn = document.getElementById("ark-staging-ai-btn");
    if (!btn) {
      btn = document.createElement("button");
      btn.type = "button";
      btn.id = "ark-staging-ai-btn";
      btn.style.cssText = "height:27px;min-height:27px;padding:3px 9px;font-size:11px;border:1px solid #8aab9c;border-radius:5px;background:#edf2e4;color:#345449;cursor:pointer;white-space:nowrap;flex:none;";
      btn.addEventListener("click", function () {
        var on = !!(currentRoom && currentRoom.aiAssistEnabled);
        var muted = !!(currentRoom && currentRoom.aiAssistMuted);
        toggleAiAssistSetting(on && muted ? true : !on);
      });
      var tools = turnBar.querySelector(".training-tools");
      if (tools) {
        tools.insertAdjacentElement("afterend", btn);
      } else {
        turnBar.appendChild(btn);
      }
    }
    return btn;
  }

  function syncAiAssistUI() {
    var cb = document.getElementById("ark-staging-ai-assist");
    var btn = ensureTurnBarAiButton();
    var inRoom = !!(currentRoom && currentRoom.code);
    var isSeatedPy = inRoom && currentRoom.you >= 0 && (currentRoom.engine || "go") === "python";
    var enabled = inRoom ? !!currentRoom.aiAssistEnabled : selectedAiAssist;
    var muted = inRoom && !!currentRoom.aiAssistMuted;
    if (cb) {
      var cbDis = busyAiAssist || (inRoom && !isSeatedPy);
      if (cb.checked !== enabled) cb.checked = enabled;
      if (cb.disabled !== cbDis) cb.disabled = cbDis;
    }
    if (btn) {
      var nextDisp = isSeatedPy ? "inline-flex" : "none";
      var nextStateKey = (enabled && muted) ? "muted" : (enabled ? "on" : "off");
      if (btn.style.display !== nextDisp) btn.style.display = nextDisp;
      if (btn.style.alignItems !== "center") btn.style.alignItems = "center";
      if (btn.disabled !== busyAiAssist) btn.disabled = busyAiAssist;
      if (btn.getAttribute("data-ai-state") !== nextStateKey) {
        btn.setAttribute("data-ai-state", nextStateKey);
        if (nextStateKey === "muted") {
          btn.textContent = "AI辅助: 本系列暂停";
          btn.style.background = "#f7edd4";
          btn.style.borderColor = "#c6a45b";
          btn.style.color = "#7c5b28";
          btn.title = "撤回后已在该系列行动临时关闭 AI 辅助；下回合自动恢复，点击可立即重新开启";
        } else if (nextStateKey === "on") {
          btn.textContent = "AI辅助: 开";
          btn.style.background = "#dbeadd";
          btn.style.borderColor = "#629c78";
          btn.style.color = "#1f593b";
          btn.title = "仅在顺序选择或单一合理路径时自动辅助（按玩家席位独立开关）";
        } else {
          btn.textContent = "AI辅助: 关";
          btn.style.background = "#edf2e4";
          btn.style.borderColor = "#8aab9c";
          btn.style.color = "#345449";
          btn.title = "开启后仅在顺序选择或单一合理路径时自动辅助（按玩家席位独立开关）";
        }
      }
    }
  }

  function ensureUI() {
    var createdBtn = !document.getElementById("ark-staging-ai-btn") && !!document.querySelector(".turn-bar");
    if (createdBtn) ensureTurnBarAiButton();
    if (document.getElementById("ark-staging-bar")) {
      if (createdBtn) syncAiAssistUI();
      return;
    }
    var menu = document.querySelector(".table-header .table-menu nav");
    if (!menu) return;
    menu.style.width = "min(290px, calc(100vw - 24px))";
    menu.style.overflowY = "auto";
    menu.style.maxHeight = "calc(100vh - 72px)";
    var bar = document.createElement("section");
    bar.id = "ark-staging-bar";
    bar.style.cssText = "display:grid;gap:7px;padding:8px 9px;border-bottom:1px solid #ddd4c6;color:#233a29;";
    bar.innerHTML = '' +
      '<label style="display:grid;gap:3px;">引擎' +
        '<select id="ark-staging-engine">' +
          '<option value="go">Go</option>' +
          '<option value="python">Python</option>' +
        '</select></label>' +
      '<label style="display:grid;gap:3px;">机器人策略' +
        '<select id="ark-staging-bot-policy"></select></label>' +
      '<label style="display:flex;align-items:center;gap:6px;font-size:12px;cursor:pointer;">' +
        '<input type="checkbox" id="ark-staging-ai-assist" style="width:auto;min-height:0;" />' +
        '<span>AI 决策辅助（个人开关）</span></label>' +
      '<small id="ark-staging-status" role="status"></small>' +
      '<button type="button" id="ark-staging-add-bot" style="display:none;">添加机器人</button>' +
      '<button type="button" id="ark-staging-py-toggle" style="display:none;" aria-controls="ark-staging-py-panel" aria-expanded="false">Python 合法动作</button>' +
      '<div id="ark-staging-py-panel" style="display:none;max-height:220px;overflow:auto;"></div>';
    menu.prepend(bar);

    var engSel = document.getElementById("ark-staging-engine");
    var polSel = document.getElementById("ark-staging-bot-policy");
    var aiCb = document.getElementById("ark-staging-ai-assist");
    var addBotBtn = document.getElementById("ark-staging-add-bot");
    var toggleBtn = document.getElementById("ark-staging-py-toggle");

    engSel.value = selectedEngine;
    syncPolicySelect(selectedEngine, selectedPolicy);
    aiCb.checked = selectedAiAssist;
    aiCb.addEventListener("change", function () {
      toggleAiAssistSetting(aiCb.checked);
    });

    engSel.addEventListener("change", function () {
      selectedEngine = engSel.value === "python" ? "python" : "go";
      selectedPolicy = POLICIES[selectedEngine][0];
      localStorage.setItem("arknova-live-engine-v1", selectedEngine);
      localStorage.setItem("arknova-staging-bot-policy", selectedPolicy);
      syncPolicySelect(selectedEngine, selectedPolicy);
      applyLobbyOptionsIfActive();
    });

    polSel.addEventListener("change", function () {
      selectedPolicy = polSel.value;
      localStorage.setItem("arknova-staging-bot-policy", selectedPolicy);
      applyLobbyOptionsIfActive();
    });

    addBotBtn.addEventListener("click", function () {
      if (!currentRoom || currentRoom.started || !currentRoom.isHost) return;
      var tk = getSessionToken();
      if (!tk) return;
      var generation = roomGeneration;
      origFetch("/api/rooms/" + currentRoom.code + "/bots", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": "Bearer " + tk
        },
        body: JSON.stringify({ expected: currentRoom.configRevision, count: 1, action: "add" })
      }).then(function (r) { return r.json().catch(function () { return null; }); })
        .then(function (data) { if (generation === roomGeneration) handleRoomEnvelope(data); });
    });

    toggleBtn.addEventListener("click", function () {
      panelExpanded = !panelExpanded;
      renderBar();
    });

    renderBar();
  }

  function syncPolicySelect(eng, targetPolicy) {
    var polSel = document.getElementById("ark-staging-bot-policy");
    if (!polSel) return;
    var list = POLICIES[eng] || POLICIES.go;
    if (list.indexOf(targetPolicy) < 0) {
      list = list.concat(targetPolicy);
    }
    polSel.innerHTML = "";
    for (var i = 0; i < list.length; i++) {
      var opt = document.createElement("option");
      opt.value = list[i];
      opt.textContent = POLICY_LABELS[list[i]] || list[i];
      polSel.appendChild(opt);
    }
    polSel.value = targetPolicy;
  }

  function applyLobbyOptionsIfActive() {
    if (!currentRoom || currentRoom.started || !currentRoom.isHost) {
      renderBar();
      return;
    }
    var tk = getSessionToken();
    if (!tk) return;
    var generation = roomGeneration;
    settingsError = "";
    origFetch("/api/rooms/" + currentRoom.code + "/options", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + tk
      },
      body: JSON.stringify({
        expected: currentRoom.configRevision,
        options: currentRoom.options,
        engine: selectedEngine,
        botPolicy: selectedPolicy
      })
    }).then(async function (response) {
      var data = await response.json();
      if (!response.ok) throw new Error(data.error || "无法修改房间设置");
      if (generation === roomGeneration) handleRoomEnvelope(data);
    }).catch(function (err) {
      if (generation !== roomGeneration) return;
      settingsError = err.message;
      renderBar();
    });
  }

  function submitPyOption(opt) {
    if (!currentRoom || !currentRoom.code || busyCommand) return;
    var tk = getSessionToken();
    if (!tk) return;
    busyCommand = true;
    var generation = roomGeneration;
    renderBar();
    origFetch("/api/rooms/" + currentRoom.code + "/commands", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + tk
      },
      body: JSON.stringify({
        expected: currentRoom.seq,
        id: genReqId(),
        command: {
          kind: "choice",
          choice: "pyopt:" + opt.index,
          target: JSON.stringify(opt.key)
        }
      })
    }).then(function (r) { return r.json().catch(function () { return null; }); })
      .then(function (data) {
        if (generation !== roomGeneration) return;
        busyCommand = false;
        if (data && data.code) {
          handleRoomEnvelope(data);
        } else {
          renderBar();
        }
      })
      .catch(function () {
        if (generation !== roomGeneration) return;
        busyCommand = false;
        renderBar();
      });
  }

  function renderBar() {
    ensureUI();
    ensureLobbyNote();
    syncAiAssistUI();
    var engSel = document.getElementById("ark-staging-engine");
    var polSel = document.getElementById("ark-staging-bot-policy");
    var addBotBtn = document.getElementById("ark-staging-add-bot");
    var statusEl = document.getElementById("ark-staging-status");
    var toggleBtn = document.getElementById("ark-staging-py-toggle");
    var panel = document.getElementById("ark-staging-py-panel");
    if (!statusEl || !panel) return;

    if (currentRoom) {
      var eng = currentRoom.engine || "go";
      var pol = currentRoom.botPolicy || POLICIES[eng][0];
      engSel.value = eng;
      syncPolicySelect(eng, pol);
      var lockSettings = !!(currentRoom.started || !currentRoom.isHost);
      engSel.disabled = lockSettings;
      polSel.disabled = lockSettings;
      var emptySeats = 0;
      if (Array.isArray(currentRoom.seats)) {
        for (var i = 0; i < currentRoom.seats.length; i++) {
          if (currentRoom.seats[i] && currentRoom.seats[i].kind === "empty") emptySeats++;
        }
      }
      addBotBtn.style.display = (!currentRoom.started && currentRoom.isHost && emptySeats > 0) ? "inline-block" : "none";

      statusEl.textContent = settingsError || (lockSettings ? (currentRoom.started ? "开局时的设置" : "仅房主可修改") : "");
      statusEl.style.color = settingsError ? "#a83c24" : "";
      statusEl.hidden = !statusEl.textContent;
      var rSt = currentRoom.state && currentRoom.state.resolution;
      var isCardsI = eng === "python" && !!(rSt && rSt.action === "cards" && !rSt.upgraded && rSt.input && rSt.input.kind === "cardsMode");
      if (document.body) document.body.classList.toggle("ark-cards-i-mode", isCardsI);
      var opts = Array.isArray(currentRoom.pyLegalOptions) ? currentRoom.pyLegalOptions : [];
      var showPy = eng === "python" && opts.length > 0;
      toggleBtn.style.display = showPy ? "inline-block" : "none";
      toggleBtn.setAttribute("aria-expanded", String(showPy && panelExpanded));
      panel.style.display = showPy && panelExpanded ? "block" : "none";
      panel.innerHTML = "";
      if (!showPy || !panelExpanded) return;
      if (opts.length > 0) {
        var listDiv = document.createElement("div");
        listDiv.style.cssText = "display:flex;flex-wrap:wrap;gap:6px;";
        for (var j = 0; j < opts.length; j++) {
          (function (opt) {
            var btn = document.createElement("button");
            btn.type = "button";
            btn.className = "ark-pyopt-btn";
            btn.setAttribute("data-pyopt-index", String(opt.index));
            btn.textContent = opt.label || JSON.stringify(opt.key);
            btn.disabled = busyCommand;
            btn.style.cssText = "background:#225340;color:#f3faf6;border:1px solid #4c8c73;border-radius:4px;padding:4px 8px;font-size:12px;cursor:pointer;text-align:left;";
            btn.addEventListener("click", function () { submitPyOption(opt); });
            listDiv.appendChild(btn);
          })(opts[j]);
        }
        panel.appendChild(listDiv);
      }
    } else {
      if (document.body) document.body.classList.remove("ark-cards-i-mode");
      engSel.value = selectedEngine;
      syncPolicySelect(selectedEngine, selectedPolicy);
      engSel.disabled = false;
      polSel.disabled = false;
      addBotBtn.style.display = "none";
      toggleBtn.style.display = "none";
      panel.style.display = "none";
      statusEl.hidden = true;
    }
  }

  function handleRoomEnvelope(obj) {
    if (!obj || typeof obj !== "object") return;
    if (obj.room && obj.room.code) {
      delete deadRooms[String(obj.room.code).toUpperCase()];
      currentRoom = obj.room;
      window.__arkStagingRoom = currentRoom;
      renderBar();
      syncRepeatActionButton();
      syncSponsorBuildingFallbackUI();
      maybeShowAiCursor(currentRoom);
    } else if (obj.code && Object.prototype.hasOwnProperty.call(obj, "seq")) {
      delete deadRooms[String(obj.code).toUpperCase()];
      currentRoom = obj;
      window.__arkStagingRoom = currentRoom;
      renderBar();
      syncRepeatActionButton();
      syncSponsorBuildingFallbackUI();
      maybeShowAiCursor(currentRoom);
    }
  }

  window.fetch = function (input, init) {
    var url = typeof input === "string" ? input : (input && input.url ? input.url : "");
    var nextInit = init;
    var generation = roomGeneration;
    try {
      var u = new URL(url, location.origin);
      var method = ((init && init.method) || (input && input.method) || "GET").toUpperCase();
      if (u.pathname.indexOf("/api/rooms") === 0 && init && init.headers) {
        var authHdr = init.headers.Authorization || init.headers.authorization || "";
        if (typeof authHdr === "string" && authHdr.indexOf("Bearer ") === 0) {
          lastRoomToken = authHdr.slice(7).trim();
        }
      }
      if (u.pathname === "/api/rooms" && method === "POST" && init && typeof init.body === "string") {
        var parsed = JSON.parse(init.body);
        if (parsed && typeof parsed === "object") {
          if (!Object.prototype.hasOwnProperty.call(parsed, "engine")) {
            parsed.engine = selectedEngine;
          }
          if (!Object.prototype.hasOwnProperty.call(parsed, "botPolicy")) {
            parsed.botPolicy = selectedPolicy;
          }
          if (!Object.prototype.hasOwnProperty.call(parsed, "aiAssist") && parsed.role !== "spectator") {
            parsed.aiAssist = selectedAiAssist;
          }
          nextInit = Object.assign({}, init, { body: JSON.stringify(parsed) });
        }
      } else if (/^\/api\/rooms\/[A-Za-z0-9]+\/join$/.test(u.pathname) && method === "POST" && init && typeof init.body === "string") {
        var jParsed = JSON.parse(init.body);
        if (jParsed && typeof jParsed === "object" && !Object.prototype.hasOwnProperty.call(jParsed, "aiAssist") && jParsed.role !== "spectator") {
          jParsed.aiAssist = selectedAiAssist;
          nextInit = Object.assign({}, init, { body: JSON.stringify(jParsed) });
        }
      }
    } catch (_) {}

    return origFetch(input, nextInit).then(function (resp) {
      try {
        var u2 = new URL(url, location.origin);
        var rmGet = /^\/api\/rooms\/([A-Za-z0-9]+)$/i.exec(u2.pathname);
        if (rmGet && (!nextInit || !nextInit.method || String(nextInit.method).toUpperCase() === "GET") && resp.status === 404) {
          pruneDeadRoom(rmGet[1]);
        }
        if (u2.pathname.indexOf("/api/rooms") === 0 && resp.ok) {
          resp.clone().json().then(function (data) {
            if (generation === roomGeneration) handleRoomEnvelope(data);
          }).catch(function () {});
        }
      } catch (_) {}
      return resp;
    });
  };

  if (typeof OrigWebSocket === "function") {
    window.WebSocket = function (url, protocols) {
      try {
        var wsUrl = new URL(String(url || ""), location.origin);
        var wsMatch = /^\/api\/rooms\/([A-Za-z0-9]+)\/ws$/i.exec(wsUrl.pathname);
        if (wsMatch && deadRooms[String(wsMatch[1]).toUpperCase()]) {
          return {
            readyState: 3,
            url: wsUrl.href,
            send: function () {},
            close: function () {},
            addEventListener: function () {},
            removeEventListener: function () {}
          };
        }
      } catch (_) {}
      var ws = protocols !== undefined ? new OrigWebSocket(url, protocols) : new OrigWebSocket(url);
      var generation = roomGeneration;
      ws.addEventListener("message", function (ev) {
        if (generation !== roomGeneration) return;
        try {
          handleRoomEnvelope(JSON.parse(ev.data));
        } catch (_) {}
      });
      return ws;
    };
    window.WebSocket.prototype = OrigWebSocket.prototype;
    window.WebSocket.CONNECTING = OrigWebSocket.CONNECTING;
    window.WebSocket.OPEN = OrigWebSocket.OPEN;
    window.WebSocket.CLOSING = OrigWebSocket.CLOSING;
    window.WebSocket.CLOSED = OrigWebSocket.CLOSED;
  }

  function ensureLobbyNote() {
    var settings = document.querySelector(".room-settings .settings-note");
    if (!settings) return;
    var eng = currentRoom ? (currentRoom.engine || "go") : selectedEngine;
    var pol = currentRoom ? (currentRoom.botPolicy || POLICIES[eng][0]) : selectedPolicy;
    var nextText = "当前开局引擎：" + eng.toUpperCase() + " · 机器人：" + (POLICY_LABELS[pol] || pol) + "。双人海洋轮抽全 25 图（含异图与推广卡）自动使用 Arkos 2.2 (1.80B v21_fp) + MacroSearch v10 (SemanticSubStrat + DynamicSC) + 零泄密 V_obs v2；其余 2–4 人全模式接入 Arkos 2.2 Universal 600M (v21u_fp + V_obs v2) + MacroSearch v10 (2P) / v10-MP (3P/4P 1-ply)；训练期自动检测 .coop_locks 降级至 6 核 CPU。";
    var note = document.getElementById("ark-staging-lobby-note");
    if (!note) {
      note = document.createElement("p");
      note.id = "ark-staging-lobby-note";
      note.style.cssText = "margin:8px 0 0;font-size:11px;line-height:1.5;color:#5a6b5f;";
      note.textContent = nextText;
      settings.insertAdjacentElement("afterend", note);
      return;
    }
    if (note.textContent !== nextText) {
      note.textContent = nextText;
    }
  }

  function ensureCompactStyle() {
    if (document.getElementById("ark-staging-compact-style")) return;
    var style = document.createElement("style");
    style.id = "ark-staging-compact-style";
    style.textContent = "" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .marine-extra-build{flex:0 0 auto;width:auto;display:flex;flex-wrap:nowrap;align-items:center;gap:4px 10px;padding:4px 9px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .marine-extra-build .extra-building-badge{height:28px;gap:6px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .marine-extra-build .extra-building-badge svg{width:24px;height:24px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .marine-extra-build .extra-building-badge>span{flex-direction:row;align-items:baseline;gap:6px;font-size:12px;line-height:1.2;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .marine-extra-build .extra-building-badge>b{font-size:14px;margin-left:6px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .marine-extra-build>p{display:none;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .marine-extra-build .extra-building-controls{gap:5px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .marine-extra-build .extra-building-controls button," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .normal-build{width:auto;min-width:0;height:30px;min-height:30px;padding:0 10px;font-size:12px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .marine-extra-build>small{margin-top:0;font-size:11px;line-height:1.3;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .association-alternative{flex:0 0 auto;width:auto;min-width:0;padding:4px 8px;gap:5px;white-space:nowrap;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .association-alternative button{width:auto;min-width:0;height:34px;min-height:34px;padding:0 10px;font-size:11px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .association-alternative small{display:none;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .hire-worker-choice{flex:0 0 auto;width:auto;min-width:0;height:46px;min-height:46px;padding:4px 10px;gap:5px;font-size:11px;white-space:nowrap;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .hire-worker-choice>small{display:none;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .association-terminal{flex:0 0 auto;width:auto;min-width:0;padding-top:0;border-top:0;gap:5px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .association-terminal button{width:auto;min-width:0;height:34px;min-height:34px;padding:0 10px;font-size:11px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .association-extra-workers{flex:0 0 auto;width:auto;gap:4px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .association-extra-workers>button{width:auto;min-width:0;height:32px;min-height:32px;padding:0 8px;font-size:11px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .sponsor-coupon," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .sponsor-bonus-status," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .animal-source-readout," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .animal-waiver{flex:0 0 auto;width:auto;min-width:0;min-height:34px;padding:3px 8px;gap:5px;font-size:11px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .sponsor-coupon>button{width:auto;min-width:0;height:32px;min-height:32px;padding:0 10px;font-size:11px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control :is(.sponsor-coupon,.sponsor-bonus-status,.animal-waiver,.animal-reputation-choice) small," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control :is(.animal-hunter-proof,.animal-reputation-choice)>p," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .animal-reputation-choice>div>p," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .sponsor-four-choice>p," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .sponsor-four-choice>small," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .copy-chain-help{display:none;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .sponsor-four-choice>h3{margin:0;white-space:nowrap;font-size:11px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .sponsor-four-choice .sponsor-four-confirm{display:flex;flex-wrap:nowrap;align-items:center;gap:6px;margin-top:0;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control :is(.animal-hunter-proof,.animal-reputation-choice,.sponsor-four-choice,.extra-action-buttons,.free-small-buildings,.copy-abilities){flex:0 0 auto;width:auto;min-width:0;display:flex;align-items:center;gap:6px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .animal-reputation-choice>svg," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .animal-hunter-proof>svg," +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .sponsor-bonus-status>svg{width:22px;height:22px;float:none;margin:0;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control :is(.animal-hunter-proof,.animal-reputation-choice,.sponsor-four-confirm) button:not(.card-choice){width:auto;min-width:0;height:34px;min-height:34px;padding:0 10px;font-size:11px;}" +
      "div.exercise-shell.bga-layout .bga-action-bar:not(.controls-expanded) .control .cards-after-digging>button.primary{width:auto;min-width:0;height:38px;margin-bottom:0;padding:4px 12px;}" +
      "body.ark-cards-i-mode .control .cards-after-digging .card-choices," +
      "body.ark-cards-i-mode .control .cards-after-digging>small{display:none!important;}" +
      "#ark-ai-cursor{position:fixed;left:0;top:0;z-index:2147483000;pointer-events:none;opacity:0;transform:translate3d(-160px,-160px,0);transition:transform 210ms cubic-bezier(.22,1,.36,1),opacity 160ms ease;display:flex;align-items:flex-start;gap:4px;}" +
      "#ark-ai-cursor.visible{opacity:1;}" +
      "#ark-ai-cursor .ark-ai-pointer{width:24px;height:24px;filter:drop-shadow(0 2px 5px rgba(0,0,0,.45));transition:transform 110ms ease;flex:none;}" +
      "#ark-ai-cursor.clicking .ark-ai-pointer{transform:scale(.82) translate(-1px,-1px);}" +
      "#ark-ai-cursor .ark-ai-badge{margin-top:16px;padding:3px 9px;border-radius:999px;background:rgba(15,44,34,.94);color:#ebfff5;border:1px solid #59c996;font-size:11px;font-weight:700;line-height:1.25;white-space:nowrap;box-shadow:0 3px 10px rgba(0,0,0,.35);max-width:280px;overflow:hidden;text-overflow:ellipsis;}" +
      "#ark-ai-cursor .ark-ai-ripple{position:absolute;left:-10px;top:-10px;width:24px;height:24px;border-radius:50%;border:2px solid #49e09b;opacity:0;transform:scale(.35);pointer-events:none;}" +
      "#ark-ai-cursor.clicking .ark-ai-ripple{animation:arkAiRipple 360ms ease-out forwards;}" +
      "@keyframes arkAiRipple{0%{opacity:.95;transform:scale(.35);}100%{opacity:0;transform:scale(2.1);}}" +
      ".ark-ai-click-target{outline:2.5px solid #49e09b!important;outline-offset:2px!important;box-shadow:0 0 0 5px rgba(73,224,155,.3)!important;transition:box-shadow 180ms ease,outline-color 180ms ease;}" +
      ".project-strip .project-identity svg.reference-artwork{visibility:hidden!important;}";
    document.head.appendChild(style);
  }

  var CUBE_LABELS_ZH = {
    income_marketing: "营销：按等级付钱打1张赞助商（以后每次休息再领）",
    conservation_1: "立即获得 1 保护点数",
    determination_1: "立即执行 1 次果断额外行动",
    university_1: "立即领取 1 所可用大学",
    free_special_enclosure: "免费建造 1 座爬行馆或鸟禽馆",
    income_clever_2: "机灵 2：移动最多 2 张行动卡（以后每次休息再领）",
    income_pouch_2: "压牌 2：可垫入最多 2 张手牌（以后每次休息再领）",
    partner_zoo_1: "立即领取 1 个可用合作动物园",
    remove_continent_marker: "可移除 1 个合格洲区标记并领奖",
    reputation_3: "立即获得 3 声望",
    upgrade_action_1: "立即升级 1 张行动卡",
    animal_magnet: "立即拿取展示区全部动物牌",
    income_free_person_sponsor: "免费打出 1 张人物赞助商（以后每次休息再领）"
  };

  function localizeCubeButtons() {
    if (!currentRoom || currentRoom.engine !== "python") return;
    var rSt = currentRoom.state && currentRoom.state.resolution;
    if (!rSt || !rSt.input || rSt.input.kind !== "projectCube") return;
    var btns = document.querySelectorAll(".control button");
    for (var i = 0; i < btns.length; i++) {
      var txt = (btns[i].textContent || "").trim();
      if (Object.prototype.hasOwnProperty.call(CUBE_LABELS_ZH, txt)) {
        btns[i].textContent = CUBE_LABELS_ZH[txt];
      }
    }
  }

  var lastAiCursorKey = "";
  var aiCursorHideTimer = null;
  var aiCursorClickTimer = null;
  var aiCursorTargetEl = null;

  function ensureAiCursorEl() {
    var el = document.getElementById("ark-ai-cursor");
    if (el) return el;
    el = document.createElement("div");
    el.id = "ark-ai-cursor";
    el.setAttribute("aria-hidden", "true");
    el.innerHTML =
      '<span class="ark-ai-ripple"></span>' +
      '<svg class="ark-ai-pointer" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">' +
      '<path d="M4 2.5L20.5 11.2L13.1 13.4L10.3 20.8L4 2.5Z" fill="#49e09b" stroke="#0d261d" stroke-width="1.8" stroke-linejoin="round"/>' +
      '</svg>' +
      '<span class="ark-ai-badge">AI辅助</span>';
    document.body.appendChild(el);
    return el;
  }

  function clearAiCursorHighlight() {
    if (aiCursorTargetEl) {
      aiCursorTargetEl.classList.remove("ark-ai-click-target");
      aiCursorTargetEl = null;
    }
  }

  function isVisibleRect(r) {
    return !!r && r.width > 2 && r.height > 2 && r.bottom >= 0 && r.top <= window.innerHeight && r.right >= 0 && r.left <= window.innerWidth;
  }

  function findAiAssistTarget(vis) {
    if (!vis || typeof vis !== "object") return null;
    var effIdx = typeof vis.effectIndex === "number" ? vis.effectIndex : -1;
    if (effIdx >= 0) {
      var effBtns = document.querySelectorAll(".control .effect-buttons button");
      if (effBtns && effBtns[effIdx]) return effBtns[effIdx];
    }
    var cid = String(vis.cardId || "").trim();
    if (cid) {
      var choices = document.querySelectorAll(".control .card-choice");
      for (var i = 0; i < choices.length; i++) {
        var aria = String(choices[i].getAttribute("aria-label") || "");
        var txt = String(choices[i].textContent || "");
        if (aria.indexOf(" " + cid + " ") >= 0 || aria.indexOf(cid) >= 0 || txt.indexOf(cid) >= 0) {
          return choices[i];
        }
      }
      var cardEls = document.querySelectorAll('[data-motion-key="card:' + cid + '"]');
      for (var c = 0; c < cardEls.length; c++) {
        if (isVisibleRect(cardEls[c].getBoundingClientRect())) return cardEls[c];
      }
    }
    var hint = String(vis.buttonHint || "").trim();
    if (hint) {
      var zhHint = Object.prototype.hasOwnProperty.call(CUBE_LABELS_ZH, hint) ? CUBE_LABELS_ZH[hint] : "";
      var hintTokens = [];
      if (zhHint) hintTokens.push(zhHint);
      if (hint === "finish") {
        hintTokens.push("结束", "完成");
      } else if (hint === "skip") {
        hintTokens.push("跳过", "不");
      } else if (hint === "deck") {
        hintTokens.push("牌库", "抽牌");
      } else if (hint === "money") {
        hintTokens.push("休息", "钱币", "推进");
      } else if (hint === "worker") {
        hintTokens.push("事务员");
      } else if (hint === "kiosk") {
        hintTokens.push("贩售亭");
      } else if (hint === "pavilion") {
        hintTokens.push("休憩亭");
      } else {
        hintTokens.push(hint);
      }
      var ctrlBtns = document.querySelectorAll(".control button");
      for (var t = 0; t < hintTokens.length; t++) {
        var tok = hintTokens[t];
        if (!tok) continue;
        for (var b = 0; b < ctrlBtns.length; b++) {
          var bTxt = (ctrlBtns[b].textContent || "").trim();
          var bAria = String(ctrlBtns[b].getAttribute("aria-label") || "");
          if ((bTxt.indexOf(tok) >= 0 || bAria.indexOf(tok) >= 0) && isVisibleRect(ctrlBtns[b].getBoundingClientRect())) {
            return ctrlBtns[b];
          }
        }
      }
    }
    var fallback = document.querySelector(".control button.primary") || document.querySelector(".control button") || document.querySelector(".control");
    return fallback;
  }

  function showAiAssistCursor(vis) {
    if (!vis || typeof vis !== "object" || !document.body) return false;
    ensureCompactStyle();
    var cursor = ensureAiCursorEl();
    var badge = cursor.querySelector(".ark-ai-badge");
    var labelText = String(vis.label || "").trim();
    if (badge) {
      badge.textContent = labelText ? ("AI辅助 · " + labelText) : "AI辅助";
    }
    var target = findAiAssistTarget(vis);
    clearAiCursorHighlight();
    var x = Math.round(window.innerWidth * 0.5);
    var y = Math.round(window.innerHeight * 0.78);
    if (target) {
      var rect = target.getBoundingClientRect();
      if (isVisibleRect(rect)) {
        x = Math.round(rect.left + Math.min(rect.width * 0.5, Math.max(18, rect.width - 18)));
        y = Math.round(rect.top + Math.min(rect.height * 0.5, Math.max(14, rect.height - 14)));
        target.classList.add("ark-ai-click-target");
        aiCursorTargetEl = target;
      }
    }
    cursor.classList.remove("clicking");
    cursor.classList.add("visible");
    cursor.style.transform = "translate3d(" + x + "px," + y + "px,0)";
    if (aiCursorClickTimer) {
      clearTimeout(aiCursorClickTimer);
      aiCursorClickTimer = null;
    }
    aiCursorClickTimer = setTimeout(function () {
      cursor.classList.add("clicking");
    }, 90);
    if (aiCursorHideTimer) {
      clearTimeout(aiCursorHideTimer);
      aiCursorHideTimer = null;
    }
    aiCursorHideTimer = setTimeout(function () {
      cursor.classList.remove("visible");
      cursor.classList.remove("clicking");
      clearAiCursorHighlight();
    }, vis.phase === "done" ? 520 : 1200);
    return true;
  }

  function maybeShowAiCursor(room) {
    if (!room || !room.aiAssistVisual) {
      var curEl = document.getElementById("ark-ai-cursor");
      if (curEl) {
        curEl.classList.remove("visible");
        curEl.classList.remove("clicking");
      }
      clearAiCursorHighlight();
      return;
    }
    var vis = room.aiAssistVisual;
    var you = typeof room.you === "number" ? room.you : -1;
    if (you >= 0 && typeof vis.seat === "number" && vis.seat !== you) return;
    var key = String(vis.nonce || 0) + ":" + String(vis.phase || "");
    if (key === lastAiCursorKey) return;
    lastAiCursorKey = key;
    if (vis.phase === "clicking") {
      setTimeout(function () { showAiAssistCursor(vis); }, 16);
    } else if (vis.phase === "done") {
      var el = document.getElementById("ark-ai-cursor");
      if (!el || !el.classList.contains("visible")) {
        setTimeout(function () { showAiAssistCursor(vis); }, 16);
      } else {
        if (aiCursorHideTimer) clearTimeout(aiCursorHideTimer);
        aiCursorHideTimer = setTimeout(function () {
          el.classList.remove("visible");
          el.classList.remove("clicking");
          clearAiCursorHighlight();
        }, 420);
      }
    }
  }

  window.__arkShowAiCursor = showAiAssistCursor;

  function enhanceBottomError() {
    var el = document.querySelector(".exercise-shell > p.error[role='alert']");
    if (!el) return;
    var txt = (el.textContent || "").trim();
    if (el.getAttribute("data-ark-err-text") === txt) return;
    el.setAttribute("data-ark-err-text", txt);
    el.style.display = "";
    el.style.cursor = "pointer";
    el.title = "点击关闭错误提示";
    if (!el.getAttribute("data-ark-err-bound")) {
      el.setAttribute("data-ark-err-bound", "1");
      el.addEventListener("click", function () {
        el.style.display = "none";
      });
    }
    if (el._arkTimer) {
      clearTimeout(el._arkTimer);
      el._arkTimer = null;
    }
    if (txt.indexOf("找不到这个房间") >= 0) {
      el._arkTimer = setTimeout(function () {
        el.style.display = "none";
      }, 3500);
    }
  }

  function restoreProjectStripIcons() {
    var imgs = document.querySelectorAll(".project-strip .project-identity svg.reference-artwork image");
    for (var i = 0; i < imgs.length; i++) {
      if (imgs[i].getAttribute("data-ark-icon-fallback")) continue;
      imgs[i].setAttribute("data-ark-icon-fallback", "1");
      try {
        imgs[i].dispatchEvent(new Event("error"));
      } catch (_) {}
    }
  }

  function syncRepeatActionButton() {
    if (!currentRoom || currentRoom.engine !== "python") return;
    var rSt = currentRoom.state && currentRoom.state.resolution;
    var ctrl = document.querySelector(".control");
    var note = document.getElementById("ark-repeat-unavail-note");
    if (!rSt || !rSt.input || rSt.input.kind !== "repeatAction" || !ctrl) {
      if (note) note.remove();
      return;
    }
    var opts = Array.isArray(currentRoom.pyLegalOptions) ? currentRoom.pyLegalOptions : [];
    var canRepeat = false;
    for (var i = 0; i < opts.length; i++) {
      var k = opts[i] && opts[i].key;
      if (Array.isArray(k) && (k[0] === "act" || k[0] === "repeat")) {
        canRepeat = true;
        break;
      }
    }
    var primBtn = ctrl.querySelector("button.primary");
    if (!canRepeat && opts.length > 0) {
      if (primBtn) {
        primBtn.setAttribute("data-ark-repeat-disabled", "1");
        primBtn.disabled = true;
        primBtn.title = "当前无可用目标（如可用协会事务员、饲养区、钱币或强度不足），无法再次执行；可先用灰片或点击「放弃剩余次数」";
      }
      if (!note) {
        note = document.createElement("small");
        note.id = "ark-repeat-unavail-note";
        note.style.cssText = "color:#9a3b2c;font-weight:600;margin-left:6px;";
        note.textContent = "当前无可执行目标（如无可用事务员/饲养区/强度），可先用灰片或点「放弃剩余次数」";
        if (primBtn && primBtn.parentNode) {
          primBtn.insertAdjacentElement("afterend", note);
        }
      }
    } else {
      if (primBtn && primBtn.getAttribute("data-ark-repeat-disabled") === "1") {
        primBtn.removeAttribute("data-ark-repeat-disabled");
        primBtn.disabled = false;
        primBtn.title = "";
      }
      if (note) note.remove();
    }
  }

  function syncSponsorBuildingFallbackUI() {
    var ctrl = document.querySelector(".control");
    if (!ctrl) return;
    var rSt = currentRoom && currentRoom.state && currentRoom.state.resolution;
    var inp = rSt && rSt.input;
    var isSponsorBld = !!(
      currentRoom &&
      currentRoom.engine === "python" &&
      inp &&
      inp.kind === "freeBuilding" &&
      Array.isArray(inp.cards) &&
      inp.cards.length === 1 &&
      typeof inp.cards[0] === "string" &&
      inp.cards[0].indexOf("sponsor_") === 0
    );
    var btns = ctrl.querySelectorAll("button");
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      var txt = (b.textContent || "").trim();
      if (isSponsorBld) {
        if (txt === "跳过免费建造") {
          b.setAttribute("data-ark-spbld-hidden", "1");
          b.style.display = "none";
        } else if (txt.indexOf("翻面") === 0 && b.closest(".placement-tools")) {
          b.setAttribute("data-ark-spbld-noflip", "1");
          b.disabled = true;
          b.textContent = "不可镜像";
        }
      } else {
        if (b.getAttribute("data-ark-spbld-hidden") === "1") {
          b.removeAttribute("data-ark-spbld-hidden");
          b.style.display = "";
        }
        if (b.getAttribute("data-ark-spbld-noflip") === "1") {
          b.removeAttribute("data-ark-spbld-noflip");
          b.disabled = false;
        }
      }
    }
    if (isSponsorBld) {
      var walker = document.createTreeWalker(ctrl, NodeFilter.SHOW_TEXT, null);
      var node;
      while ((node = walker.nextNode())) {
        if (node.nodeValue && /sponsor_\d+/.test(node.nodeValue)) {
          node.nodeValue = node.nodeValue.replace(/sponsor_\d+/g, "独有建筑");
        }
      }
    }
  }

  function mountSettings() {
    ensureCompactStyle();
    var isPlay = location.pathname === "/play";
    var observer = new MutationObserver(function () {
      restoreProjectStripIcons();
      if (isPlay) {
        ensureUI();
        ensureLobbyNote();
        localizeCubeButtons();
        syncRepeatActionButton();
        syncSponsorBuildingFallbackUI();
        enhanceBottomError();
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });
    restoreProjectStripIcons();
    if (isPlay) {
      ensureUI();
      ensureLobbyNote();
      localizeCubeButtons();
      syncRepeatActionButton();
      syncSponsorBuildingFallbackUI();
      enhanceBottomError();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountSettings);
  } else {
    mountSettings();
  }
})();`
