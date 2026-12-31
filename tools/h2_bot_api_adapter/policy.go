package main

import (
	"context"
	"fmt"
	"log"
	"strings"
	"sync"
	"time"

	"arknova.training/internal/game"
	"arknova.training/pkg/legacyfull"
)

// PolicyFunc computes ranked recommendations for viewer on a zero-leak Go *game.State.
type PolicyFunc func(ctx context.Context, st *game.State, viewer, limit int) (game.Advice, error)

// PresetSpec defines a registered strategy preset.
type PresetSpec struct {
	Name        string
	Description string
	Available   bool
	Advice      PolicyFunc
}

// FrameTelemetry tracks per-frame exact match vs fallback counts.
type FrameTelemetry struct {
	Requests         int64 `json:"requests"`
	SingleLegal      int64 `json:"single_legal"`
	ExactMatches     int64 `json:"exact_matches"`
	TurnPlanMatches  int64 `json:"turn_plan_matches"`
	RankedMatches    int64 `json:"ranked_matches"`
	RelaxedMatches   int64 `json:"relaxed_matches"`
	SemanticFallback int64 `json:"semantic_fallbacks"`
	SafeFallback     int64 `json:"safe_fallbacks"`
}

// TelemetrySnapshot is returned by GET /health and GET /stats so zero silent mismatches occur.
type TelemetrySnapshot struct {
	TotalRequests     int64                      `json:"total_requests"`
	SingleLegal       int64                      `json:"single_legal"`
	MultiLegal        int64                      `json:"multi_legal"`
	ExactMatches      int64                      `json:"exact_matches"`
	TurnPlanMatches   int64                      `json:"turn_plan_matches"`
	RankedMatches     int64                      `json:"ranked_matches"`
	RelaxedMatches    int64                      `json:"relaxed_matches"`
	SemanticFallbacks int64                      `json:"semantic_fallbacks"`
	SafeFallbacks     int64                      `json:"safe_fallbacks"`
	PolicyErrors      int64                      `json:"policy_errors"`
	MatchRate         float64                    `json:"match_rate"`
	ExactMatchRate    float64                    `json:"exact_match_rate"`
	FallbackRate      float64                    `json:"fallback_rate"`
	AvgLatencyMs      float64                    `json:"avg_latency_ms"`
	MaxLatencyMs      float64                    `json:"max_latency_ms"`
	ByFrame           map[string]*FrameTelemetry `json:"by_frame"`
}

type turnPlanEntry struct {
	seat        int
	historyLen  int
	lastHistKey string
	plannedCmd  game.Command
	usedMain    bool
	updatedAt   time.Time
}

// Adapter translates arkos_bot_api POST /choose_action calls into Go policy evaluations
// and maps ranked recommendations back to verbatim legal_actions strings.
type Adapter struct {
	defaultPreset string
	limit         int
	logFallbacks  bool

	presets map[string]PresetSpec

	mu           sync.Mutex
	plans        map[string]*turnPlanEntry
	maxPlans     int
	telemetry    TelemetrySnapshot
	totalLatMs   float64
}

// NewAdapter initializes the adapter with registered Go policies.
func NewAdapter(defaultPreset string, limit int, logFallbacks bool) (*Adapter, error) {
	if limit <= 0 {
		limit = 16
	}
	a := &Adapter{
		limit:        limit,
		logFallbacks: logFallbacks,
		presets:      defaultPresetRegistry(),
		plans:        make(map[string]*turnPlanEntry, 32),
		maxPlans:     64,
		telemetry: TelemetrySnapshot{
			ByFrame: make(map[string]*FrameTelemetry),
		},
	}
	preset := NormalizePresetName(defaultPreset)
	spec, ok := a.presets[preset]
	if !ok {
		return nil, fmt.Errorf("unknown preset %q (valid: %s)", defaultPreset, strings.Join(a.PresetNames(), ", "))
	}
	if !spec.Available {
		return nil, fmt.Errorf("preset %q is not yet compiled in this build (%s); available: %s", preset, spec.Description, strings.Join(a.AvailablePresetNames(), ", "))
	}
	a.defaultPreset = preset
	return a, nil
}

// NormalizePresetName canonicalizes CLI/HTTP preset names.
func NormalizePresetName(name string) string {
	s := strings.ToLower(strings.TrimSpace(name))
	switch s {
	case "", "default":
		return "h2-balanced"
	case "legacy", "legacyfull", "legacy-full", "r3":
		return "legacy-full"
	case "fast", "h2-fast", "h2fast":
		return "h2-fast"
	case "balanced", "h2-balanced", "h2balanced", "h2":
		return "h2-balanced"
	case "strong", "h2-strong", "h2strong":
		return "h2-strong"
	default:
		return s
	}
}

func defaultPresetRegistry() map[string]PresetSpec {
	reg := map[string]PresetSpec{
		"legacy-full": {
			Name:        "legacy-full",
			Description: "Frozen R3 heuristic baseline (pkg/legacyfull)",
			Available:   true,
			Advice: func(_ context.Context, st *game.State, viewer, limit int) (game.Advice, error) {
				return legacyfull.Advice(st, viewer, limit)
			},
		},
	}
	registerH2Presets(reg)
	return reg
}

// RegisterPreset allows injecting custom/test presets dynamically.
func (a *Adapter) RegisterPreset(spec PresetSpec) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.presets[NormalizePresetName(spec.Name)] = spec
}

func (a *Adapter) DefaultPreset() string { return a.defaultPreset }

func (a *Adapter) PresetNames() []string {
	return []string{"legacy-full", "h2-fast", "h2-balanced", "h2-strong"}
}

func (a *Adapter) AvailablePresetNames() []string {
	var out []string
	for _, k := range a.PresetNames() {
		if sp, ok := a.presets[k]; ok && sp.Available {
			out = append(out, k)
		}
	}
	return out
}

// Telemetry returns a deep copy of current match/fallback metrics.
func (a *Adapter) Telemetry() TelemetrySnapshot {
	a.mu.Lock()
	defer a.mu.Unlock()
	snap := a.telemetry
	snap.ByFrame = make(map[string]*FrameTelemetry, len(a.telemetry.ByFrame))
	for k, v := range a.telemetry.ByFrame {
		cp := *v
		snap.ByFrame[k] = &cp
	}
	if snap.MultiLegal > 0 {
		matched := snap.ExactMatches + snap.TurnPlanMatches + snap.RankedMatches + snap.RelaxedMatches
		snap.MatchRate = float64(matched) / float64(snap.MultiLegal)
		snap.ExactMatchRate = float64(snap.ExactMatches+snap.TurnPlanMatches) / float64(snap.MultiLegal)
		snap.FallbackRate = float64(snap.SemanticFallbacks+snap.SafeFallbacks) / float64(snap.MultiLegal)
	}
	if snap.TotalRequests > 0 {
		snap.AvgLatencyMs = a.totalLatMs / float64(snap.TotalRequests)
	}
	return snap
}

// ChooseAction handles a single arkos_bot_api decision point.
func (a *Adapter) ChooseAction(ctx context.Context, req *ChooseActionRequest) (ChooseActionResponse, error) {
	start := time.Now()
	if req == nil || len(req.LegalActions) == 0 {
		return ChooseActionResponse{}, fmt.Errorf("legal_actions must be non-empty")
	}

	presetName := a.defaultPreset
	if strings.TrimSpace(req.Preset) != "" {
		presetName = NormalizePresetName(req.Preset)
	}
	spec, ok := a.presets[presetName]
	if !ok || !spec.Available {
		return ChooseActionResponse{}, fmt.Errorf("preset %q unavailable", presetName)
	}

	parsed := ParseLegalActions(req.LegalActions)

	// Fast path: forced single legal action.
	if len(parsed) == 1 {
		frame := "unknown"
		if req.Observation.StackTop != nil && req.Observation.StackTop.Kind != "" {
			frame = req.Observation.StackTop.Kind
		}
		latMs := float64(time.Since(start).Microseconds()) / 1000.0
		a.recordTelemetry(frame, MatchSingleLegal, false, latMs)
		return ChooseActionResponse{
			ActionKey: parsed[0].Raw,
			ActionIdx: 0,
			MatchKind: string(MatchSingleLegal),
			Preset:    presetName,
			Frame:     frame,
			LatencyMs: latMs,
		}, nil
	}

	st, info, err := BuildGoState(req, parsed)
	if err != nil {
		latMs := float64(time.Since(start).Microseconds()) / 1000.0
		a.recordTelemetry("build_error", MatchSafeFallback, true, latMs)
		if a.logFallbacks {
			log.Printf("[h2-adapter][fallback] game=%s seat=%d state_build_err=%v -> legal[0]=%s",
				req.GameID, req.Seat, err, parsed[0].Raw)
		}
		return ChooseActionResponse{
			ActionKey: parsed[0].Raw,
			ActionIdx: 0,
			MatchKind: string(MatchSafeFallback),
			Preset:    presetName,
			Frame:     "build_error",
			LatencyMs: latMs,
		}, nil
	}

	goMapID := "0"
	if req.Seat >= 0 && req.Seat < len(st.Players) && st.Players[req.Seat].MapID != "" {
		goMapID = st.Players[req.Seat].MapID
	}

	// Step 1: Check if a valid turn-plan continuation from this seat's root `turn`
	// decision directly answers this sub-frame (e.g. turn -> act_build / act_animals /
	// sponsors_mode / act_sponsors / act_cards / act_association).
	if idx, ok := a.tryTurnPlan(req, info.Kind, parsed, goMapID); ok {
		latMs := float64(time.Since(start).Microseconds()) / 1000.0
		a.recordTelemetry(info.Kind, MatchTurnPlan, false, latMs)
		return ChooseActionResponse{
			ActionKey: parsed[idx].Raw,
			ActionIdx: idx,
			MatchKind: string(MatchTurnPlan),
			Preset:    presetName,
			Frame:     info.Kind,
			LatencyMs: latMs,
		}, nil
	}

	// Step 2: For pure Rust ordering micro-frames (token break-income order, marine_reef_order,
	// marine_project_reward_order), Go does not model Rust's internal group indices;
	// use deterministic SemanticFallback directly.
	if isRustOrderingFrame(info.Kind) {
		idx, q := SemanticFallback(info.Kind, &req.Observation, parsed, req.Seat, goMapID)
		latMs := float64(time.Since(start).Microseconds()) / 1000.0
		a.recordTelemetry(info.Kind, q, false, latMs)
		return ChooseActionResponse{
			ActionKey: parsed[idx].Raw,
			ActionIdx: idx,
			MatchKind: string(q),
			Preset:    presetName,
			Frame:     info.Kind,
			LatencyMs: latMs,
		}, nil
	}

	// Step 3: Evaluate Go policy on the reconstructed zero-leak Go *game.State.
	adv, policyErr := spec.Advice(ctx, st, req.Seat, a.limit)
	if policyErr == nil && len(adv.Recommendations) > 0 {
		// Pass A: try exact matches in ranked recommendation order.
		relaxedIdx := -1
		var relaxedCmd game.Command
		for rank, rec := range adv.Recommendations {
			idx, exact, matched := MatchCommandToLegal(rec.Command, info.Kind, &req.Observation, parsed, req.Seat, goMapID)
			if !matched {
				continue
			}
			if exact {
				if info.Kind == "turn" || info.Kind == "sponsors_mode" {
					a.saveTurnPlan(req, rec.Command)
				}
				q := MatchExact
				if rank > 0 {
					q = MatchRanked
				}
				latMs := float64(time.Since(start).Microseconds()) / 1000.0
				a.recordTelemetry(info.Kind, q, false, latMs)
				return ChooseActionResponse{
					ActionKey: parsed[idx].Raw,
					ActionIdx: idx,
					MatchKind: string(q),
					Preset:    presetName,
					Method:    adv.Method,
					Frame:     info.Kind,
					LatencyMs: latMs,
				}, nil
			}
			if relaxedIdx < 0 {
				relaxedIdx = idx
				relaxedCmd = rec.Command
			}
		}
		if relaxedIdx >= 0 {
			if info.Kind == "turn" {
				a.saveTurnPlan(req, relaxedCmd)
			}
			latMs := float64(time.Since(start).Microseconds()) / 1000.0
			a.recordTelemetry(info.Kind, MatchRelaxed, false, latMs)
			return ChooseActionResponse{
				ActionKey: parsed[relaxedIdx].Raw,
				ActionIdx: relaxedIdx,
				MatchKind: string(MatchRelaxed),
				Preset:    presetName,
				Method:    adv.Method,
				Frame:     info.Kind,
				LatencyMs: latMs,
			}, nil
		}
	}

	// Step 4: Deterministic safe fallback with explicit telemetry logging (zero silent mismatches).
	idx, q := SemanticFallback(info.Kind, &req.Observation, parsed, req.Seat, goMapID)
	latMs := float64(time.Since(start).Microseconds()) / 1000.0
	a.recordTelemetry(info.Kind, q, policyErr != nil, latMs)
	if a.logFallbacks {
		sampleTop := ""
		if len(adv.Recommendations) > 0 {
			c := adv.Recommendations[0].Command
			sampleTop = fmt.Sprintf("kind=%s act=%s mode=%s choice=%s cards=%v", c.Kind, c.Action, c.Mode, c.Choice, c.Cards)
		}
		log.Printf("[h2-adapter][%s] game=%s seat=%d frame=%s policyErr=%v recs=%d top=(%s) chosen=%s (num_legal=%d)",
			q, req.GameID, req.Seat, info.Kind, policyErr, len(adv.Recommendations), sampleTop, parsed[idx].Raw, len(parsed))
	}
	return ChooseActionResponse{
		ActionKey: parsed[idx].Raw,
		ActionIdx: idx,
		MatchKind: string(q),
		Preset:    presetName,
		Method:    adv.Method,
		Frame:     info.Kind,
		LatencyMs: latMs,
	}, nil
}

func isRustOrderingFrame(kind string) bool {
	switch kind {
	case "token", "marine_reef_order", "marine_project_reward_order":
		return true
	default:
		return false
	}
}

func (a *Adapter) saveTurnPlan(req *ChooseActionRequest, cmd game.Command) {
	if req.GameID == "" || cmd.Kind != "action" || cmd.Mode == "x" {
		return
	}
	hasFollowup := len(cmd.Buildings) > 0 || len(cmd.Cards) > 0 || len(cmd.Tasks) > 0 ||
		len(cmd.Slots) > 0 || cmd.Donate || cmd.Mode == "money" || cmd.Mode == "snap" || cmd.Mode == "draw"
	if !hasFollowup {
		return
	}
	lastKey := ""
	if len(req.HistoryKeys) > 0 {
		lastKey = req.HistoryKeys[len(req.HistoryKeys)-1]
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.plans[req.GameID] = &turnPlanEntry{
		seat:        req.Seat,
		historyLen:  len(req.HistoryKeys),
		lastHistKey: lastKey,
		plannedCmd:  cmd,
		usedMain:    false,
		updatedAt:   time.Now(),
	}
	if len(a.plans) > a.maxPlans {
		var oldestKey string
		var oldestTime time.Time
		for k, v := range a.plans {
			if oldestKey == "" || v.updatedAt.Before(oldestTime) {
				oldestKey = k
				oldestTime = v.updatedAt
			}
		}
		if oldestKey != "" {
			delete(a.plans, oldestKey)
		}
	}
}

func (a *Adapter) tryTurnPlan(req *ChooseActionRequest, frame string, parsed []ParsedActionKey, goMapID string) (int, bool) {
	if req.GameID == "" {
		return -1, false
	}
	a.mu.Lock()
	entry, ok := a.plans[req.GameID]
	if !ok {
		a.mu.Unlock()
		return -1, false
	}
	// Validate continuity: same seat, monotonically advancing within a few steps of the planned root turn.
	if frame == "turn" || entry.seat != req.Seat ||
		len(req.HistoryKeys) <= entry.historyLen ||
		len(req.HistoryKeys) > entry.historyLen+4 ||
		(entry.historyLen > 0 && req.HistoryKeys[entry.historyLen-1] != entry.lastHistKey) {
		delete(a.plans, req.GameID)
		a.mu.Unlock()
		return -1, false
	}
	cmd := entry.plannedCmd
	usedMain := entry.usedMain
	a.mu.Unlock()

	if usedMain {
		return -1, false
	}

	// Only apply turn plan to the matching action's immediate sub-frames.
	switch frame {
	case "sponsors_mode":
		if cmd.Action != "sponsors" {
			return -1, false
		}
		if idx, exact, ok := MatchCommandToLegal(cmd, frame, &req.Observation, parsed, req.Seat, goMapID); ok && exact {
			// Keep plan alive so subsequent act_sponsors executes planned card/break.
			return idx, true
		}
	case "act_sponsors":
		if cmd.Action != "sponsors" {
			return -1, false
		}
		if idx, exact, ok := MatchCommandToLegal(cmd, frame, &req.Observation, parsed, req.Seat, goMapID); ok && exact {
			a.markPlanUsed(req.GameID)
			return idx, true
		}
	case "act_build":
		if cmd.Action != "build" || len(cmd.Buildings) == 0 {
			return -1, false
		}
		if idx, exact, ok := MatchCommandToLegal(cmd, frame, &req.Observation, parsed, req.Seat, goMapID); ok && exact {
			a.markPlanUsed(req.GameID)
			return idx, true
		}
	case "act_animals":
		if cmd.Action != "animals" || len(cmd.Cards) == 0 {
			return -1, false
		}
		if idx, exact, ok := MatchCommandToLegal(cmd, frame, &req.Observation, parsed, req.Seat, goMapID); ok && exact {
			a.markPlanUsed(req.GameID)
			return idx, true
		}
	case "act_cards":
		if cmd.Action != "cards" {
			return -1, false
		}
		if idx, exact, ok := MatchCommandToLegal(cmd, frame, &req.Observation, parsed, req.Seat, goMapID); ok && exact {
			a.markPlanUsed(req.GameID)
			return idx, true
		}
	case "act_association":
		if cmd.Action != "association" || (len(cmd.Tasks) == 0 && !cmd.Donate) {
			return -1, false
		}
		if idx, exact, ok := MatchCommandToLegal(cmd, frame, &req.Observation, parsed, req.Seat, goMapID); ok && exact {
			a.markPlanUsed(req.GameID)
			return idx, true
		}
	case "sponsor_building":
		if cmd.Action == "sponsors" && len(cmd.Cells) > 0 {
			if idx, exact, ok := MatchCommandToLegal(cmd, frame, &req.Observation, parsed, req.Seat, goMapID); ok && exact {
				a.markPlanUsed(req.GameID)
				return idx, true
			}
		}
	}
	return -1, false
}

func (a *Adapter) markPlanUsed(gameID string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if e, ok := a.plans[gameID]; ok {
		e.usedMain = true
	}
}

func (a *Adapter) recordTelemetry(frame string, q MatchQuality, policyErr bool, latMs float64) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.telemetry.TotalRequests++
	a.totalLatMs += latMs
	if latMs > a.telemetry.MaxLatencyMs {
		a.telemetry.MaxLatencyMs = latMs
	}
	if policyErr {
		a.telemetry.PolicyErrors++
	}
	ft := a.telemetry.ByFrame[frame]
	if ft == nil {
		ft = &FrameTelemetry{}
		a.telemetry.ByFrame[frame] = ft
	}
	ft.Requests++

	switch q {
	case MatchSingleLegal:
		a.telemetry.SingleLegal++
		ft.SingleLegal++
	case MatchExact:
		a.telemetry.MultiLegal++
		a.telemetry.ExactMatches++
		ft.ExactMatches++
	case MatchTurnPlan:
		a.telemetry.MultiLegal++
		a.telemetry.TurnPlanMatches++
		ft.TurnPlanMatches++
	case MatchRanked:
		a.telemetry.MultiLegal++
		a.telemetry.RankedMatches++
		ft.RankedMatches++
	case MatchRelaxed:
		a.telemetry.MultiLegal++
		a.telemetry.RelaxedMatches++
		ft.RelaxedMatches++
	case MatchSemanticFallback:
		a.telemetry.MultiLegal++
		a.telemetry.SemanticFallbacks++
		ft.SemanticFallback++
	default:
		a.telemetry.MultiLegal++
		a.telemetry.SafeFallbacks++
		ft.SafeFallback++
	}
}
