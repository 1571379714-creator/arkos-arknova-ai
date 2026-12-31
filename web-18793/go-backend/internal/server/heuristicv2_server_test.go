package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"arknova.training/internal/game"
	"arknova.training/pkg/legacyfull"
)

func newTestPresetServer(t *testing.T, loadHook func() (map[string][]byte, error)) *Server {
	t.Helper()
	srv, err := NewOfflineWasm(legacyfull.Advice, BotInfo{ID: "test-wasm", Name: "Test WASM"}, loadHook, nil)
	if err != nil {
		t.Fatal(err)
	}
	srv.botDelay = 0
	return srv
}

func TestBotPresetRegistryAndHealth(t *testing.T) {
	srv := newTestPresetServer(t, nil)
	srv.RegisterBotPreset(RegisteredBot{
		Info: BotPresetInfo{ID: "legacy-full", Name: "经典启发", NameEn: "Classic (Easy)"},
		Advise: func(ctx context.Context, st *game.State, viewer, limit int, lang string) (game.Advice, error) {
			return legacyfull.Advice(st, viewer, limit)
		},
	})
	srv.RegisterBotPreset(RegisteredBot{
		Info: BotPresetInfo{ID: "h2-fast", Name: "Arkos-H2 极速", NameEn: "Arkos-H2 Fast"},
		Advise: func(ctx context.Context, st *game.State, viewer, limit int, lang string) (game.Advice, error) {
			a, err := legacyfull.Advice(st, viewer, limit)
			a.Method = "h2-fast-" + lang
			return a, err
		},
	})
	srv.RegisterBotPreset(RegisteredBot{
		Info: BotPresetInfo{ID: "h2-balanced", Name: "Arkos-H2 均衡", NameEn: "Arkos-H2 Balanced", Default: true},
		Advise: func(ctx context.Context, st *game.State, viewer, limit int, lang string) (game.Advice, error) {
			a, err := legacyfull.Advice(st, viewer, limit)
			a.Method = "h2-balanced-" + lang
			return a, err
		},
	})
	srv.SetAnalysisDefaultPreset("h2-fast")
	srv.SetH2HealthMeta(0x01, "deadbeef01234567")

	req := httptest.NewRequest("GET", "http://wasm.local/api/health", nil)
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("health status=%d body=%s", rec.Code, rec.Body.String())
	}
	var payload struct {
		OK               bool            `json:"ok"`
		FastClone        bool            `json:"fastClone"`
		BuildTags        []string        `json:"buildTags"`
		DefaultBotPreset string          `json:"defaultBotPreset"`
		H2ModeMask       uint32          `json:"h2ModeMask"`
		WeightsSHA256    string          `json:"weightsSha256"`
		BotPresets       []BotPresetInfo `json:"botPresets"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatal(err)
	}
	if !payload.OK || payload.DefaultBotPreset != "h2-balanced" || payload.H2ModeMask != 0x01 || payload.WeightsSHA256 != "deadbeef01234567" {
		t.Fatalf("unexpected health metadata: %+v", payload)
	}
	if len(payload.BotPresets) != 3 {
		t.Fatalf("expected 3 bot presets, got %d", len(payload.BotPresets))
	}
	if payload.FastClone != game.FastCloneEnabled() {
		t.Fatalf("health fastClone=%v != game.FastCloneEnabled()=%v", payload.FastClone, game.FastCloneEnabled())
	}
}

func TestRoomBotPresetCreateConfigureHintAndCancel(t *testing.T) {
	srv := newTestPresetServer(t, nil)
	var calledPreset, calledLang string
	srv.RegisterBotPreset(RegisteredBot{
		Info: BotPresetInfo{ID: "h2-balanced", Name: "均衡", Default: true},
		Advise: func(ctx context.Context, st *game.State, viewer, limit int, lang string) (game.Advice, error) {
			calledPreset = "h2-balanced"
			calledLang = lang
			a, err := legacyfull.Advice(st, viewer, limit)
			a.Method = "h2-balanced-" + lang
			return a, err
		},
	})
	srv.RegisterBotPreset(RegisteredBot{
		Info: BotPresetInfo{ID: "h2-strong", Name: "强力"},
		Advise: func(ctx context.Context, st *game.State, viewer, limit int, lang string) (game.Advice, error) {
			calledPreset = "h2-strong"
			calledLang = lang
			a, err := legacyfull.Advice(st, viewer, limit)
			a.Method = "h2-strong-" + lang
			return a, err
		},
	})

	// Reject unknown preset at room creation.
	badBody := `{"name":"Tester","capacity":2,"bots":1,"botPreset":"nonexistent","options":{"ruleset":"marine","actionCards":"base","mapMode":"chosen","maps":["0","0"],"allowDuplicateMaps":true}}`
	badReq := httptest.NewRequest("POST", "http://wasm.local/api/rooms", bytes.NewBufferString(badBody))
	badRec := httptest.NewRecorder()
	srv.ServeHTTP(badRec, badReq)
	if badRec.Code != 400 {
		t.Fatalf("expected 400 for unknown botPreset, got %d: %s", badRec.Code, badRec.Body.String())
	}

	// Create room with h2-balanced, reconfigure to h2-strong, then start.
	createBody := `{"name":"Tester","capacity":2,"bots":1,"seed":20475300,"botPreset":"h2-balanced","options":{"playMode":"early-access","rulesProfile":"bga","ruleset":"marine","actionCards":"base","mapMode":"chosen","maps":["0","0"],"allowDuplicateMaps":true}}`
	createReq := httptest.NewRequest("POST", "http://wasm.local/api/rooms", bytes.NewBufferString(createBody))
	createRec := httptest.NewRecorder()
	srv.ServeHTTP(createRec, createReq)
	if createRec.Code != 201 {
		t.Fatalf("create status=%d body=%s", createRec.Code, createRec.Body.String())
	}
	var created struct {
		Token string   `json:"token"`
		Room  Envelope `json:"room"`
	}
	if err := json.Unmarshal(createRec.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}
	if created.Room.BotPreset != "h2-balanced" {
		t.Fatalf("expected botPreset=h2-balanced, got %q", created.Room.BotPreset)
	}

	// Reconfigure preset to h2-strong pre-start.
	optBody := `{"expected":0,"capacity":2,"botPreset":"h2-strong","options":{"playMode":"early-access","rulesProfile":"bga","ruleset":"marine","actionCards":"base","mapMode":"chosen","maps":["0","0"],"allowDuplicateMaps":true}}`
	optReq := httptest.NewRequest("POST", "http://wasm.local/api/rooms/"+created.Room.Code+"/options", bytes.NewBufferString(optBody))
	optReq.Header.Set("Authorization", "Bearer "+created.Token)
	optRec := httptest.NewRecorder()
	srv.ServeHTTP(optRec, optReq)
	if optRec.Code != 200 {
		t.Fatalf("options status=%d body=%s", optRec.Code, optRec.Body.String())
	}
	var updated Envelope
	if err := json.Unmarshal(optRec.Body.Bytes(), &updated); err != nil {
		t.Fatal(err)
	}
	if updated.BotPreset != "h2-strong" {
		t.Fatalf("expected updated botPreset=h2-strong, got %q", updated.BotPreset)
	}

	// Start room (seat 0 has initial keep pending).
	startReq := httptest.NewRequest("POST", "http://wasm.local/api/rooms/"+created.Room.Code+"/start", bytes.NewBufferString(`{}`))
	startReq.Header.Set("Authorization", "Bearer "+created.Token)
	startRec := httptest.NewRecorder()
	srv.ServeHTTP(startRec, startReq)
	if startRec.Code != 200 {
		t.Fatalf("start status=%d body=%s", startRec.Code, startRec.Body.String())
	}

	// Hint in English uses room preset (h2-strong).
	hintReq := httptest.NewRequest("GET", "http://wasm.local/api/rooms/"+created.Room.Code+"/hint?lang=en", nil)
	hintReq.Header.Set("Authorization", "Bearer "+created.Token)
	hintRec := httptest.NewRecorder()
	srv.ServeHTTP(hintRec, hintReq)
	if hintRec.Code != 200 {
		t.Fatalf("hint status=%d body=%s", hintRec.Code, hintRec.Body.String())
	}
	if calledPreset != "h2-strong" || calledLang != "en" {
		t.Fatalf("hint dispatch mismatch: preset=%q lang=%q", calledPreset, calledLang)
	}

	// Cancelled context returns 408 immediately.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	cancelReq := httptest.NewRequest("GET", "http://wasm.local/api/rooms/"+created.Room.Code+"/hint?lang=en", nil).WithContext(ctx)
	cancelReq.Header.Set("Authorization", "Bearer "+created.Token)
	cancelRec := httptest.NewRecorder()
	srv.ServeHTTP(cancelRec, cancelReq)
	if cancelRec.Code != 408 {
		t.Fatalf("expected 408 on cancelled hint context, got %d: %s", cancelRec.Code, cancelRec.Body.String())
	}
}

func TestLegacySaveBackwardCompatibilityWithoutBotPreset(t *testing.T) {
	// Construct a valid legacy JSON save WITHOUT any "botPreset" field.
	tok := "0123456789abcdef0123456789abcdef"
	rec := Record{
		InitialReputation:   newInitialReputation(),
		UpgradeRulesFromSeq: newUpgradeRuleEpoch(),
		HostHash:            hash(tok),
		Version:             game.RulesVersion,
		ContentHash:         game.ContentHash(),
		Code:                "AABBCCDD",
		Capacity:            2,
		Seed:                20475310,
		Seats:               []Seat{{Name: "LegacyUser", Hash: hash(tok)}, {Name: "Bot", Hash: hash("bot-tok")}},
		BotSeats:            []int{1},
		Options:             game.GameOptions{PlayMode: "early-access", RulesProfile: "bga", Ruleset: "marine", ActionCards: "base", MapMode: "chosen", Maps: []string{"0", "0"}, AllowDuplicateMaps: true},
		Started:             false,
		Requests:            map[string]int{},
	}
	raw, err := json.Marshal(rec)
	if err != nil {
		t.Fatal(err)
	}
	// Ensure botPreset is omitted from legacy JSON payload.
	if bytes.Contains(raw, []byte("botPreset")) {
		t.Fatalf("expected legacy fixture to omit botPreset: %s", string(raw))
	}

	srv := newTestPresetServer(t, func() (map[string][]byte, error) {
		return map[string][]byte{"AABBCCDD": raw}, nil
	})
	if len(srv.loadErrors) != 0 {
		t.Fatalf("unexpected loadErrors on legacy save: %v", srv.loadErrors)
	}
	srv.RegisterBotPreset(RegisteredBot{
		Info: BotPresetInfo{ID: "h2-balanced", Name: "均衡", Default: true},
		Advise: func(ctx context.Context, st *game.State, viewer, limit int, lang string) (game.Advice, error) {
			return legacyfull.Advice(st, viewer, limit)
		},
	})

	viewReq := httptest.NewRequest("GET", "http://wasm.local/api/rooms/AABBCCDD", nil)
	viewReq.Header.Set("Authorization", "Bearer "+tok)
	viewRec := httptest.NewRecorder()
	srv.ServeHTTP(viewRec, viewReq)
	if viewRec.Code != 200 {
		t.Fatalf("legacy room view failed: %d %s", viewRec.Code, viewRec.Body.String())
	}
}

func TestAnalysisUnifiedStepAnalyzerCacheAndCancel(t *testing.T) {
	srv := newTestPresetServer(t, nil)
	var analyzeCalls atomic.Int32
	var yieldCalls atomic.Int32
	srv.SetYieldHook(func() { yieldCalls.Add(1) })

	srv.RegisterBotPreset(RegisteredBot{
		Info: BotPresetInfo{ID: "h2-fast", Name: "极速", Default: true},
		Advise: func(ctx context.Context, st *game.State, viewer, limit int, lang string) (game.Advice, error) {
			return legacyfull.Advice(st, viewer, limit)
		},
		Analyze: func(ctx context.Context, st *game.State, viewer int, actual game.Command, lang string) (StepAnalysisResult, error) {
			analyzeCalls.Add(1)
			label := "建议动作"
			if lang == "en" {
				label = "Recommended Action"
			}
			return StepAnalysisResult{
				Best:   game.StrategyRecommendation{Command: actual, Label: label, Score: 10.0, Reasons: []string{"best-" + lang}},
				Actual: game.StrategyRecommendation{Command: actual, Label: label, Score: 5.0, Reasons: []string{"actual-" + lang}},
				Method: "h2-fast-analyze-" + lang,
			}, nil
		},
	})
	srv.SetAnalysisDefaultPreset("h2-fast")

	// Prepare a synthetic ended room with 2 player decisions in History/Events.
	tok := "fedcba9876543210fedcba9876543210"
	opts, err := game.NormalizeOptions(game.GameOptions{Ruleset: "marine", ActionCards: "base", MapMode: "chosen", Maps: []string{"0", "0"}, AllowDuplicateMaps: true}, 2)
	if err != nil {
		t.Fatal(err)
	}
	st0, err := game.NewConfigured([]string{"Me", "Bot"}, 20475320, opts)
	if err != nil {
		t.Fatal(err)
	}
	cmd1 := game.Command{Kind: "choice", Player: 0, Cards: st0.Players[0].Hand[:4], ConfirmTurn: true}
	st1, err := game.Apply(st0, cmd1)
	if err != nil {
		t.Fatal(err)
	}
	stEnd := game.Clone(st1)
	stEnd.Phase = "ended"

	room := &Room{
		Record: Record{
			Code:        "11223344",
			Capacity:    2,
			Version:     game.RulesVersion,
			ContentHash: game.ContentHash(),
			Started:     true,
			Seats:       []Seat{{Name: "Me", Hash: hash(tok)}, {Name: "Bot", Hash: hash("bot")}},
			Events:      []game.Event{{Seq: 1, Command: cmd1}},
		},
		State:       stEnd,
		History:     []*game.State{st0, stEnd},
		subscribers: map[chan struct{}]bool{},
	}
	srv.rooms["11223344"] = room

	// 1. Request zh analysis -> invokes AnalyzeStep + yieldHook.
	reqZh := httptest.NewRequest("GET", "http://wasm.local/api/rooms/11223344/analysis?lang=zh", nil)
	reqZh.Header.Set("Authorization", "Bearer "+tok)
	recZh := httptest.NewRecorder()
	srv.ServeHTTP(recZh, reqZh)
	if recZh.Code != 200 {
		t.Fatalf("zh analysis failed: %d %s", recZh.Code, recZh.Body.String())
	}
	var repZh TrainingAnalysis
	if err := json.Unmarshal(recZh.Body.Bytes(), &repZh); err != nil {
		t.Fatal(err)
	}
	if repZh.Method != "h2-fast-analyze-zh" || repZh.Decisions != 1 || yieldCalls.Load() < 1 {
		t.Fatalf("unexpected zh analysis: %+v yields=%d", repZh, yieldCalls.Load())
	}

	// 2. Second zh call hits cache (analyzeCalls stays 1).
	recZh2 := httptest.NewRecorder()
	srv.ServeHTTP(recZh2, reqZh)
	if analyzeCalls.Load() != 1 {
		t.Fatalf("expected cached zh analysis, got analyzeCalls=%d", analyzeCalls.Load())
	}

	// 3. Request en analysis -> distinct cache key -> invokes AnalyzeStep again with lang=en.
	reqEn := httptest.NewRequest("GET", "http://wasm.local/api/rooms/11223344/analysis?lang=en", nil)
	reqEn.Header.Set("Authorization", "Bearer "+tok)
	recEn := httptest.NewRecorder()
	srv.ServeHTTP(recEn, reqEn)
	if recEn.Code != 200 {
		t.Fatalf("en analysis failed: %d %s", recEn.Code, recEn.Body.String())
	}
	var repEn TrainingAnalysis
	if err := json.Unmarshal(recEn.Body.Bytes(), &repEn); err != nil {
		t.Fatal(err)
	}
	if repEn.Method != "h2-fast-analyze-en" || analyzeCalls.Load() != 2 {
		t.Fatalf("expected separate en analysis cache entry: method=%q calls=%d", repEn.Method, analyzeCalls.Load())
	}

	// 4. Cancelled context on uncached preset returns 408 immediately.
	srv.RegisterBotPreset(RegisteredBot{
		Info: BotPresetInfo{ID: "h2-strong", Name: "强力"},
		Analyze: func(ctx context.Context, st *game.State, viewer int, actual game.Command, lang string) (StepAnalysisResult, error) {
			return StepAnalysisResult{}, ctx.Err()
		},
	})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	reqCancel := httptest.NewRequest("GET", "http://wasm.local/api/rooms/11223344/analysis?preset=h2-strong&lang=en", nil).WithContext(ctx)
	reqCancel.Header.Set("Authorization", "Bearer "+tok)
	recCancel := httptest.NewRecorder()
	srv.ServeHTTP(recCancel, reqCancel)
	if recCancel.Code != 408 {
		t.Fatalf("expected 408 on cancelled analysis, got %d: %s", recCancel.Code, recCancel.Body.String())
	}
}
