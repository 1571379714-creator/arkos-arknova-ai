package server

import (
	"context"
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
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"arknova.training/internal/game"
	"github.com/gorilla/websocket"
)

type Seat struct {
	Name string `json:"name"`
	Hash string `json:"hash"`
}
type Record struct {
	InitialReputation   *int             `json:"initialReputation,omitempty"`
	UpgradeRulesFromSeq *int             `json:"upgradeRulesFromSeq,omitempty"`
	UpgradeRepairs      []UpgradeRepair  `json:"upgradeRepairs,omitempty"`
	TimeoutSeconds      int              `json:"timeoutSeconds,omitempty"`
	DecisionClock       *DecisionClock   `json:"decisionClock,omitempty"`
	DecisionTimings     []DecisionTiming `json:"decisionTimings,omitempty"`
	HostHash            string           `json:"hostHash,omitempty"`
	Spectators          []Seat           `json:"spectators,omitempty"`
	BotSeats            []int            `json:"botSeats,omitempty"`
	BotPreset           string           `json:"botPreset,omitempty"`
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
	State         *game.State
	History       []*game.State
	subscribers   map[chan struct{}]bool
	timeoutTimer  *time.Timer
	botRunning    bool
	botError      string
	botStop       bool
	reviewCache   map[string]TrainingAnalysis
	deviceTickets map[int]deviceTicket
}
type Server struct {
	sync.Mutex
	maintenance           atomic.Bool
	rooms                 map[string]*Room
	saves                 string
	saveHook              func(code string, data []byte) error
	loadHook              func() (map[string][]byte, error)
	offlineOnly           bool
	mux                   *http.ServeMux
	loadErrors            []string
	botDelay              time.Duration
	botAdvice             BotAdvisor
	contextBotAdvice      ContextBotAdvisor
	botInfo               BotInfo
	botRegistry           map[string]RegisteredBot
	botPresetOrder        []string
	defaultBotPreset      string
	analysisDefaultPreset string
	h2ModeMask            uint32
	weightsSha256         string
	yieldHook             func()
	selfplay              *SelfPlay
	// Only transport tests in this package may bypass the unfinished rules gate.
	allowUnverifiedFixture bool
}
type Envelope struct {
	TimeoutSeconds int                 `json:"timeoutSeconds"`
	IsHost         bool                `json:"isHost"`
	Role           string              `json:"role"`
	Seats          []SeatView          `json:"seats"`
	Spectators     []SpectatorView     `json:"spectators"`
	BotSeats       []int               `json:"botSeats"`
	BotPreset      string              `json:"botPreset,omitempty"`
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

// Production upgrades can preserve all saved rooms without automatically
// resuming old bot-v-bot experiments when the service process starts.
func NewWithBotRestore(saves, web, assets string, advisor BotAdvisor, info BotInfo, resumeBots bool) (*Server, error) {
	return newServer(saves, web, assets, advisor, info, resumeBots, nil, nil, false)
}

func NewOfflineWasm(advisor BotAdvisor, info BotInfo, loadHook func() (map[string][]byte, error), saveHook func(code string, data []byte) error) (*Server, error) {
	return newServer("", "", "", advisor, info, false, loadHook, saveHook, true)
}

func newServer(saves, web, assets string, advisor BotAdvisor, info BotInfo, resumeBots bool, loadHook func() (map[string][]byte, error), saveHook func(code string, data []byte) error, offlineOnly bool) (*Server, error) {
	if saves != "" {
		if err := os.MkdirAll(saves, 0700); err != nil {
			return nil, err
		}
	}
	if advisor == nil {
		advisor = game.StrategyAdvice
	}
	s := &Server{rooms: map[string]*Room{}, saves: saves, saveHook: saveHook, loadHook: loadHook, offlineOnly: offlineOnly, mux: http.NewServeMux(), loadErrors: []string{}, botDelay: 250 * time.Millisecond, botAdvice: advisor, botInfo: info}
	if err := s.load(); err != nil {
		return nil, err
	}
	s.mux.HandleFunc("GET /api/health", func(w http.ResponseWriter, r *http.Request) {
		presets := s.botPresetsInfo()
		s.Lock()
		defaultPreset := s.defaultBotPreset
		modeMask := s.h2ModeMask
		weightsSHA := s.weightsSha256
		s.Unlock()
		send(w, 200, map[string]any{
			"ok":                true,
			"offlineStatic":     s.offlineOnly,
			"initialReputation": game.InitialReputation,
			"reputationRuleId":  game.ReputationRuleID,
			"rulesVersion":      game.RulesVersion,
			"contentHash":       game.ContentHash(),
			"restoreWarnings":   s.loadErrors,
			"competitiveReady":  game.CompetitiveReady(),
			"bot":               s.botInfo,
			"buildTags":         game.BuildTags(),
			"fastClone":         game.FastCloneEnabled(),
			"botPresets":        presets,
			"defaultBotPreset":  defaultPreset,
			"h2ModeMask":        modeMask,
			"weightsSha256":     weightsSHA,
			"features":          map[string]bool{"timeoutAI": !s.offlineOnly, "hostKick": !s.offlineOnly, "matchStatistics": true, "offlineWasm": s.offlineOnly},
		})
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
	s.mux.HandleFunc("GET /api/building-shapes", func(w http.ResponseWriter, r *http.Request) { send(w, 200, game.BuildingShapes()) })
	s.mux.HandleFunc("POST /api/setup-preview", s.setupPreview)
	s.mux.HandleFunc("POST /api/rooms", s.create)
	s.mux.HandleFunc("GET /api/exercises", func(w http.ResponseWriter, r *http.Request) { send(w, 200, game.Exercises()) })
	s.mux.HandleFunc("POST /api/exercises/{id}", s.createExercise)
	if !s.offlineOnly {
		s.mux.HandleFunc("POST /api/rooms/{code}/join", s.join)
		s.mux.HandleFunc("POST /api/rooms/{code}/device-transfer", s.createDeviceTransfer)
		s.mux.HandleFunc("POST /api/rooms/{code}/device-transfer/cancel", s.cancelDeviceTransfer)
		s.mux.HandleFunc("POST /api/rooms/{code}/device-transfer/claim", s.claimDeviceTransfer)
		s.mux.HandleFunc("POST /api/rooms/{code}/kick", s.kick)
	}
	s.mux.HandleFunc("POST /api/rooms/{code}/seat", s.changeSeat)
	s.mux.HandleFunc("POST /api/rooms/{code}/start", s.start)
	s.mux.HandleFunc("POST /api/rooms/{code}/options", s.configure)
	s.mux.HandleFunc("POST /api/rooms/{code}/map", s.pickMap)
	s.mux.HandleFunc("GET /api/rooms/{code}", s.view)
	s.mux.HandleFunc("GET /api/rooms/{code}/maintenance-state", s.maintenanceState)
	s.mux.HandleFunc("POST /api/rooms/{code}/commands", s.command)
	s.mux.HandleFunc("POST /api/rooms/{code}/command-preview", s.commandPreview)
	s.mux.HandleFunc("POST /api/rooms/{code}/bots", s.addBots)
	s.mux.HandleFunc("POST /api/rooms/{code}/takeover", s.takeover)
	s.mux.HandleFunc("POST /api/rooms/{code}/reclaim", s.reclaim)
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
	if assets != "" {
		s.mux.Handle("/assets-local/", http.StripPrefix("/assets-local/", http.FileServer(http.Dir(assets))))
	}
	s.mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "GET" && r.Method != "HEAD" {
			http.NotFound(w, r)
			return
		}
		clean := filepath.Clean("/" + r.URL.Path)
		p := filepath.Join(web, clean)
		if f, err := os.Stat(p); err == nil && !f.IsDir() {
			http.ServeFile(w, r, p)
			return
		}
		http.ServeFile(w, r, filepath.Join(web, "index.html"))
	})
	for _, room := range s.rooms {
		if !resumeBots {
			continue
		}
		room.Lock()
		s.scheduleBotLocked(room)
		room.Unlock()
	}
	return s, nil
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
	if r.Method == "POST" && r.Header.Get("Origin") != "" && !sameOrigin(r) {
		sendError(w, 403, errors.New("跨站请求已拒绝"))
		return
	}
	s.mux.ServeHTTP(w, r)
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
	e := Envelope{Code: room.Code, Capacity: room.Capacity, Started: room.Started, Seq: len(room.Events), You: you, Names: []string{}}
	e.TurnClock = room.clockView()
	e.TimeoutSeconds = room.TimeoutSeconds
	e.Options = room.Options
	e.ConfigRevision = room.ConfigRevision
	e.BotSeats = append([]int{}, room.BotSeats...)
	e.BotPreset = room.BotPreset
	if len(room.BotSeats) > 0 && room.State != nil {
		e.BotStatus = &BotStatus{Player: game.DecisionPlayer(room.State), Running: room.botRunning, Error: room.botError, Model: room.BotPreset}
	}
	decorateEnvelope(room, &e, "")
	if room.State != nil {
		v := roomProjection(room.State, you)
		e.State = &v
		e.Undo = room.undoStatus(you)
		e.Journal = room.journal()
	}
	return e
}
func (s *Server) save(room *Room) error {
	b, err := json.Marshal(room.Record)
	if err != nil {
		return err
	}
	if s.saveHook != nil {
		return s.saveHook(room.Code, b)
	}
	if s.saves == "" {
		return nil
	}
	b, err = json.MarshalIndent(room.Record, "", "  ")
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

// Windows virus scanners and concurrent read-only watchers can briefly deny
// replacement. Retry only the atomic rename, never a game action or append.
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
			st, expected, err = room.undo(ev.Command)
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
	if s.loadHook != nil {
		rawMap, err := s.loadHook()
		if err != nil {
			return nil
		}
		for name, b := range rawMap {
			s.loadRawSave(name, b)
		}
		return nil
	}
	if s.saves == "" {
		return nil
	}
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
		s.loadRawSave(filepath.Base(path), b)
		return nil
	})
}

func (s *Server) loadRawSave(label string, b []byte) {
		var e error
		var rec Record
		if e = json.Unmarshal(b, &rec); e == nil && rec.Version != game.RulesVersion {
			e = errors.New("规则版本不兼容")
		}
		if e == nil && !compatibleContent(rec.Version, rec.ContentHash, game.ContentHash()) {
			e = errors.New("结算规则或卡牌内容版本不兼容，原存档已保留")
		}
		if e == nil && (!codePattern.MatchString(rec.Code) || rec.Capacity < 1 || rec.Capacity > 4 || len(rec.Seats) > rec.Capacity || (rec.Started && len(rec.Seats) != rec.Capacity)) {
			e = errors.New("存档头无效")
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
			e = freezeUpgradeRuleEpoch(&rec)
			if e == nil {
				e = freezeInitialReputation(&rec)
			}
		}
		if e == nil {
			history, e = rebuildHistory(rec, len(rec.Events))
			if len(history) > 0 {
				st = history[len(history)-1]
			}
		}
		if e != nil {
			s.loadErrors = append(s.loadErrors, label+": "+e.Error())
			log.Printf("Skipping damaged save %s: %v", label, e)
			return
		}
		if rec.Requests == nil {
			rec.Requests = map[string]int{}
		}
		// The old file remains untouched until a successfully replayed room is
		// saved by its next operation. Subsequent saves carry the new fingerprint.
		rec.ContentHash = game.ContentHash()
		s.rooms[rec.Code] = &Room{Record: rec, State: st, History: history, subscribers: map[chan struct{}]bool{}}
}

// Subscribe attaches an in-memory push subscriber (used by browser WASM bridge).
func (s *Server) Subscribe(code, token string, onUpdate func([]byte)) (func(), error) {
	s.Lock()
	room, ok := s.rooms[strings.ToUpper(code)]
	s.Unlock()
	if !ok {
		return nil, errors.New("房间不存在")
	}
	room.Lock()
	valid := registered(room, token)
	room.Unlock()
	if !valid {
		return nil, errors.New("未登录此席位")
	}
	ch := make(chan struct{}, 1)
	stop := make(chan struct{})
	room.Lock()
	room.subscribers[ch] = true
	room.Unlock()
	ch <- struct{}{}
	go func() {
		defer func() {
			room.Lock()
			delete(room.subscribers, ch)
			room.Unlock()
		}()
		for {
			select {
			case <-stop:
				return
			case <-ch:
				room.Lock()
				if !registered(room, token) {
					room.Unlock()
					return
				}
				v := tokenEnvelope(room, token)
				b, _ := json.Marshal(v)
				room.Unlock()
				onUpdate(b)
			}
		}
	}()
	var once sync.Once
	return func() { once.Do(func() { close(stop) }) }, nil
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
		BotPreset      string           `json:"botPreset,omitempty"`
		Options        game.GameOptions `json:"options"`
	}
	if !read(w, r, &in) {
		return
	}
	botPreset, presetErr := s.validateBotPreset(in.BotPreset)
	if presetErr != nil {
		sendError(w, 400, presetErr)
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
	if in.Seed == 0 {
		in.Seed = uint64(time.Now().UnixNano())
	}
	options, err := game.NormalizeOptions(in.Options, in.Capacity)
	if err != nil {
		sendError(w, 400, err)
		return
	}
	t := randomToken(32)
	room := &Room{Record: Record{InitialReputation: newInitialReputation(), UpgradeRulesFromSeq: newUpgradeRuleEpoch(), HostHash: hash(t), Version: game.RulesVersion, ContentHash: game.ContentHash(), Code: strings.ToUpper(randomToken(4)), Capacity: in.Capacity, Seed: in.Seed, Seats: make([]Seat, in.Capacity), Events: []game.Event{}, Requests: map[string]int{}}, subscribers: map[chan struct{}]bool{}}
	if in.Role == "spectator" {
		room.Spectators = []Seat{{in.Name, hash(t)}}
	} else {
		room.Seats[0] = Seat{in.Name, hash(t)}
	}
	room.TimeoutSeconds = in.TimeoutSeconds
	room.BotPreset = botPreset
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
		Name string `json:"name"`
		Role string `json:"role"`
		Seat *int   `json:"seat"`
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
	if !game.CompetitiveReady() && !s.allowUnverifiedFixture {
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
		room.State, err = rebuild(room.Record, 0)
		if err != nil {
			room.Started = false
			sendError(w, 400, err)
			return
		}
		room.TurnClock = nextTurnClock(room.TurnClock, nil, room.State, game.Command{}, time.Now().UnixMilli())
		room.DecisionClock = decisionClock(room.State, len(room.Events), time.Now().UnixMilli())
		if e := s.save(room); e != nil {
			room.Started = false
			room.State = nil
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
	if len(room.History) == 0 {
		room.History, e = rebuildHistory(room.Record, len(room.Events))
		if e != nil {
			sendError(w, 500, e)
			return
		}
	}
	var next *game.State
	event := game.Event{Seq: len(room.Events) + 1, Command: in.Command}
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
	room.Events = append(room.Events, event)
	room.Requests[key] = event.Seq
	previousDecisionClock, previousTimings := room.DecisionClock, len(room.DecisionTimings)
	room.appendDecisionTiming(in.Command.Player, time.Now().UnixMilli())
	room.DecisionClock = decisionClock(next, len(room.Events), time.Now().UnixMilli())
	previousClock := room.TurnClock
	room.TurnClock = nextTurnClock(room.TurnClock, room.State, next, in.Command, time.Now().UnixMilli())
	if e = s.save(room); e != nil {
		room.Events = room.Events[:len(room.Events)-1]
		delete(room.Requests, key)
		room.DecisionClock = previousDecisionClock
		room.DecisionTimings = room.DecisionTimings[:previousTimings]
		room.TurnClock = previousClock
		sendError(w, 500, e)
		return
	}
	room.State = next
	room.History = append(room.History, next)
	notify(room)
	s.scheduleBotLocked(room)
	send(w, 200, envelope(room, you))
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
	history, e := rebuildHistory(room.Record, at)
	if e != nil || len(history) == 0 {
		sendError(w, 400, errors.New("暂无回放"))
		return
	}
	v := roomProjection(history[len(history)-1], you)
	env := responseEnvelope(room, r)
	// Replay states have no historical wall clock; do not display the live turn
	// clock alongside a different player's historical position.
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

// BotPresetInfo describes a selectable bot difficulty/strategy preset exposed via /api/health.
type BotPresetInfo struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	NameEn      string `json:"nameEn,omitempty"`
	Description string `json:"description,omitempty"`
	DescEn      string `json:"descEn,omitempty"`
	Default     bool   `json:"default,omitempty"`
	ModeMask    uint32 `json:"modeMask,omitempty"`
	WeightsSHA  string `json:"weightsSha256,omitempty"`
}

// ContextPresetAdvisor evaluates a state with cancellation context and locale ("zh" or "en").
type ContextPresetAdvisor func(ctx context.Context, st *game.State, viewer, limit int, lang string) (game.Advice, error)

// StepAnalysisResult captures unified single-pipeline evaluation of best vs actual command.
type StepAnalysisResult struct {
	Best   game.StrategyRecommendation
	Actual game.StrategyRecommendation
	Method string
}

// StepAnalyzer evaluates both the best alternative and actual command in one horizon-aligned pass.
type StepAnalyzer func(ctx context.Context, st *game.State, viewer int, actual game.Command, lang string) (StepAnalysisResult, error)

// RegisteredBot binds a preset ID to its metadata, advisor, and optional unified step analyzer.
type RegisteredBot struct {
	Info    BotPresetInfo
	Advise  ContextPresetAdvisor
	Analyze StepAnalyzer
}

// RegisterBotPreset registers or replaces a named bot preset (e.g. legacy-full, h2-fast, h2-balanced, h2-strong).
func (s *Server) RegisterBotPreset(bot RegisteredBot) {
	if bot.Info.ID == "" {
		return
	}
	s.Lock()
	defer s.Unlock()
	if s.botRegistry == nil {
		s.botRegistry = map[string]RegisteredBot{}
	}
	if _, exists := s.botRegistry[bot.Info.ID]; !exists {
		s.botPresetOrder = append(s.botPresetOrder, bot.Info.ID)
	}
	s.botRegistry[bot.Info.ID] = bot
	if bot.Info.Default || s.defaultBotPreset == "" {
		s.defaultBotPreset = bot.Info.ID
	}
}

// SetDefaultBotPreset sets the default preset ID used for new rooms and legacy saves without botPreset.
func (s *Server) SetDefaultBotPreset(id string) {
	s.Lock()
	defer s.Unlock()
	s.defaultBotPreset = id
}

// SetAnalysisDefaultPreset sets the default preset ID used for post-game /analysis when no query preset is given.
func (s *Server) SetAnalysisDefaultPreset(id string) {
	s.Lock()
	defer s.Unlock()
	s.analysisDefaultPreset = id
}

// SetH2HealthMeta sets Arkos-H2 ModeMask and embedded weights SHA256 reported by /api/health.
func (s *Server) SetH2HealthMeta(modeMask uint32, weightsSHA string) {
	s.Lock()
	defer s.Unlock()
	s.h2ModeMask = modeMask
	s.weightsSha256 = weightsSHA
}

// SetYieldHook installs a cooperative yield callback (used in single-threaded js/wasm loops).
func (s *Server) SetYieldHook(fn func()) {
	s.Lock()
	defer s.Unlock()
	s.yieldHook = fn
}

func (s *Server) yield() {
	s.Lock()
	fn := s.yieldHook
	s.Unlock()
	if fn != nil {
		fn()
		return
	}
	if runtime.GOOS == "js" && runtime.GOARCH == "wasm" {
		time.Sleep(time.Millisecond)
	}
}

func (s *Server) botPresetsInfo() []BotPresetInfo {
	s.Lock()
	defer s.Unlock()
	out := make([]BotPresetInfo, 0, len(s.botPresetOrder))
	for _, id := range s.botPresetOrder {
		info := s.botRegistry[id].Info
		info.Default = (id == s.defaultBotPreset)
		out = append(out, info)
	}
	return out
}

func (s *Server) validateBotPreset(id string) (string, error) {
	id = strings.TrimSpace(id)
	s.Lock()
	defer s.Unlock()
	if id == "" {
		return s.defaultBotPreset, nil
	}
	if len(s.botRegistry) == 0 {
		return "", fmt.Errorf("未启用可选 AI 预设：%s", id)
	}
	if _, ok := s.botRegistry[id]; !ok {
		return "", fmt.Errorf("未知的 AI 难度预设：%s", id)
	}
	return id, nil
}

func (s *Server) lookupBotPreset(id string) (RegisteredBot, string, bool) {
	s.Lock()
	defer s.Unlock()
	if len(s.botRegistry) == 0 {
		return RegisteredBot{}, "", false
	}
	if id != "" {
		if b, ok := s.botRegistry[id]; ok {
			return b, id, true
		}
	}
	if s.defaultBotPreset != "" {
		if b, ok := s.botRegistry[s.defaultBotPreset]; ok {
			return b, s.defaultBotPreset, true
		}
	}
	return RegisteredBot{}, "", false
}

func (s *Server) effectiveAnalysisPreset(queryPreset, roomPreset string) string {
	queryPreset = strings.TrimSpace(queryPreset)
	s.Lock()
	defer s.Unlock()
	if queryPreset != "" {
		if _, ok := s.botRegistry[queryPreset]; ok {
			return queryPreset
		}
	}
	if s.analysisDefaultPreset != "" {
		if _, ok := s.botRegistry[s.analysisDefaultPreset]; ok {
			return s.analysisDefaultPreset
		}
	}
	if roomPreset != "" {
		if _, ok := s.botRegistry[roomPreset]; ok {
			return roomPreset
		}
	}
	return s.defaultBotPreset
}

func (s *Server) advisePreset(ctx context.Context, preset string, st *game.State, who, limit int, lang string) (game.Advice, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return game.Advice{}, err
	}
	if b, _, ok := s.lookupBotPreset(preset); ok && b.Advise != nil {
		return b.Advise(ctx, st, who, limit, normalizeLang(lang))
	}
	return s.advise(st, who, limit)
}

func normalizeLang(lang string) string {
	l := strings.ToLower(strings.TrimSpace(lang))
	if l == "en" || strings.HasPrefix(l, "en-") || strings.HasPrefix(l, "en_") {
		return "en"
	}
	return "zh"
}
