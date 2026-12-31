package heuristicv2

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"

	"arknova.training/internal/game"
	"arknova.training/pkg/legacyfull"
)

// Presets returns all supported AI difficulty presets in UI display order
// (legacy-full, h2-fast, h2-balanced, h2-strong).
func Presets() []PresetConfig {
	return DefaultPresets()
}

// ModeMaskStatus reports embedded Arkos 2.2 weights/priors SHA256 hashes,
// active ModeMask, and provenance metadata for /api/health and UI badges.
func ModeMaskStatus() EngineModeStatus {
	vn := DefaultValueNet()
	pr := DefaultPriors()
	prov := vn.Header.Provenance
	if prov == "" {
		prov = pr.Header.Provenance
	}
	return EngineModeStatus{
		Version:       Version,
		ModeMask:      vn.ModeMask(),
		WeightsSHA256: vn.Header.FileSHA256Hex,
		PriorsSHA256:  pr.Header.FileSHA256Hex,
		Provenance:    prov,
		ValueNetReady: vn.Enabled(),
		PriorsReady:   pr.Enabled(),
	}
}

// Identity returns a deterministic SHA256 digest uniquely identifying the
// compiled engine version, preset configuration, and embedded 2.2 assets.
func Identity(preset Preset) string {
	preset = NormalizePreset(string(preset))
	if preset == PresetLegacyFull {
		return legacyfull.Identity()
	}
	cfg, _ := LookupPreset(string(preset))
	st := ModeMaskStatus()
	raw := fmt.Sprintf("%s|%s|budget=%d|k1=%d|k2=%d|b2=%d|beta=%.4f|mask=%d|w=%s|p=%s",
		Version, cfg.ID, cfg.ApplyBudget, cfg.K1, cfg.K2, cfg.B2, cfg.Beta,
		st.ModeMask, st.WeightsSHA256, st.PriorsSHA256)
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:])
}

// Advice returns recommendations using the default preset (PresetH2Balanced) in Chinese.
func Advice(s *game.State, viewer, limit int) (game.Advice, error) {
	return AdviceWithContext(context.Background(), s, viewer, limit, PresetH2Balanced, "zh")
}

// AdviceForPreset evaluates legal visible moves for viewer using the requested preset and locale.
func AdviceForPreset(s *game.State, viewer, limit int, preset Preset, lang string) (game.Advice, error) {
	return AdviceWithContext(context.Background(), s, viewer, limit, preset, lang)
}

// AdviceWithContext evaluates legal visible moves for viewer with cooperative
// cancellation (ctx), deterministic Apply budgets, zero hidden-information leakage,
// and S10 4-layer bilingual (zh/en) explanations.
func AdviceWithContext(
	ctx context.Context,
	s *game.State,
	viewer, limit int,
	preset Preset,
	lang string,
) (game.Advice, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return game.Advice{Player: viewer}, err
	}
	preset = NormalizePreset(string(preset))
	if preset == PresetLegacyFull {
		return legacyfull.Advice(s, viewer, limit)
	}
	adv, _, err := adviseInternal(ctx, s, viewer, limit, preset, lang, nil, false, SearchOverrides{})
	return adv, err
}

// SearchOverrides allows controlled A/B benchmarking and unit testing of Path B
// bounded residual and lightweight search toggles without mutating PresetConfig defaults.
type SearchOverrides struct {
	OverrideResidual   bool
	ResAlpha           float64
	ResClampVP         float64
	ResScale           float64
	DisableOppThreat   bool
	DisableEndgameRace bool
	DisableLayer3      bool
}

// AdviceWithOverrides runs Arkos-H2 with explicit Path B search/residual overrides.
func AdviceWithOverrides(
	ctx context.Context,
	s *game.State,
	viewer, limit int,
	preset Preset,
	lang string,
	ov SearchOverrides,
) (game.Advice, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return game.Advice{Player: viewer}, err
	}
	preset = NormalizePreset(string(preset))
	if preset == PresetLegacyFull {
		return legacyfull.Advice(s, viewer, limit)
	}
	adv, _, err := adviseInternal(ctx, s, viewer, limit, preset, lang, nil, false, ov)
	return adv, err
}

// AdviceWithContextMech evaluates legal visible moves forcing pure H2-Mech mode
// (bypassing embedded ValueNet and empirical Priors as if ModeMask==0), strictly
// goroutine-safe for direct Phase A / Phase B ValueNet vs H2-Mech CRN ablations.
func AdviceWithContextMech(
	ctx context.Context,
	s *game.State,
	viewer, limit int,
	preset Preset,
	lang string,
) (game.Advice, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return game.Advice{Player: viewer}, err
	}
	preset = NormalizePreset(string(preset))
	if preset == PresetLegacyFull {
		return legacyfull.Advice(s, viewer, limit)
	}
	adv, _, err := adviseInternal(ctx, s, viewer, limit, preset, lang, nil, true, SearchOverrides{})
	return adv, err
}

// AnalyzeStep performs unified same-horizon move review (fixing A-P1-4(b)):
// actual is normalized (ConfirmTurn=true) and injected directly into the exact
// same candidate pool and Layer-1/Layer-2 evaluation pipeline as the best move,
// preventing premature pruning and ensuring best & actual share identical scale/horizon.
func AnalyzeStep(
	ctx context.Context,
	before *game.State,
	who int,
	actual game.Command,
	preset Preset,
	lang string,
) (StepAnalysis, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return StepAnalysis{}, err
	}
	preset = NormalizePreset(string(preset))
	isEn := isEnglishLang(lang)

	if before == nil || who < 0 || who >= len(before.Players) || game.DecisionPlayer(before) != who {
		return StepAnalysis{}, fmt.Errorf("invalid or inactive decision player")
	}
	if actual.Player != who {
		return StepAnalysis{}, fmt.Errorf("actual command player %d differs from viewer %d", actual.Player, who)
	}

	// Legacy preset delegates to frozen legacy-full path.
	if preset == PresetLegacyFull {
		adv, err := legacyfull.Advice(before, who, 1)
		if err != nil || len(adv.Recommendations) == 0 {
			return StepAnalysis{}, fmt.Errorf("legacy advice unavailable: %w", err)
		}
		actRec, err := game.EvaluateStableStrategyCommand(before, who, actual)
		if err != nil {
			return StepAnalysis{}, err
		}
		best := adv.Recommendations[0]
		gap := math.Max(0, best.Score-actRec.Score)
		return StepAnalysis{
			Best:    best,
			Actual:  actRec,
			Gap:     math.Round(gap*100) / 100,
			Rating:  classifyReviewGap(best.Score, actRec.Score, gap, isEn),
			Reasons: mergeReviewReasons(best, actRec, gap),
			Preset:  preset,
			Method:  legacyfull.Version,
			UsedNet: false,
		}, nil
	}

	// ActionDraft review: match actual against exact draft options on same scale.
	if before.ActionDraft != nil {
		priors := DefaultPriors()
		modeBit := ModeBitForState(before)
		adv, err := adviseActionDraft(before, who, 12, priors, modeBit, lang)
		if err != nil || len(adv.Recommendations) == 0 {
			return StepAnalysis{}, err
		}
		actKey := IntentKey(actual)
		var actRec *game.StrategyRecommendation
		for i := range adv.Recommendations {
			if IntentKey(adv.Recommendations[i].Command) == actKey {
				cp := adv.Recommendations[i]
				cp.Command = actual
				actRec = &cp
				break
			}
		}
		if actRec == nil {
			return StepAnalysis{}, fmt.Errorf("invalid action draft selection")
		}
		best := adv.Recommendations[0]
		gap := math.Max(0, best.Score-actRec.Score)
		return StepAnalysis{
			Best:    best,
			Actual:  *actRec,
			Gap:     math.Round(gap*100) / 100,
			Rating:  classifyReviewGap(best.Score, actRec.Score, gap, isEn),
			Reasons: mergeReviewReasons(best, *actRec, gap),
			Preset:  preset,
			Method:  adv.Method,
			UsedNet: false,
		}, nil
	}

	// Inject normalized actual command into the exact same H2 pipeline!
	forced := actual
	forced.Player = who
	forced.ConfirmTurn = true
	adv, forcedRec, err := adviseInternal(ctx, before, who, 12, preset, lang, &forced, false, SearchOverrides{})
	if err != nil {
		return StepAnalysis{}, err
	}
	if adv.NeedsUndo {
		return StepAnalysis{
			Preset:    preset,
			Method:    adv.Method,
			NeedsUndo: true,
		}, nil
	}
	if len(adv.Recommendations) == 0 {
		return StepAnalysis{}, fmt.Errorf("no recommendations produced for step analysis")
	}
	best := adv.Recommendations[0]
	if forcedRec == nil {
		// Check if actual matched by IntentKey inside adv.Recommendations.
		actKey := IntentKey(forced)
		for i := range adv.Recommendations {
			if IntentKey(adv.Recommendations[i].Command) == actKey {
				cp := adv.Recommendations[i]
				forcedRec = &cp
				break
			}
		}
	}
	if forcedRec == nil {
		return StepAnalysis{}, fmt.Errorf("actual command could not be legally applied in sandbox")
	}
	// Preserve caller's original command payload (e.g. ConfirmTurn flag).
	forcedRec.Command = actual

	cfg, ok := LookupPreset(string(preset))
	if !ok {
		cfg, _ = LookupPreset(string(PresetH2Balanced))
	}
	vn := DefaultValueNet()
	usedNet := cfg.ResAlpha > 0 && cfg.ResClampVP > 0 && vn.SupportsMode(ModeBitForState(before))
	gap := math.Max(0, best.Score-forcedRec.Score)
	return StepAnalysis{
		Best:    best,
		Actual:  *forcedRec,
		Gap:     math.Round(gap*100) / 100,
		Rating:  classifyReviewGap(best.Score, forcedRec.Score, gap, isEn),
		Reasons: mergeReviewReasons(best, *forcedRec, gap),
		Preset:  preset,
		Method:  adv.Method,
		UsedNet: usedNet,
	}, nil
}

func adviseInternal(
	ctx context.Context,
	s *game.State,
	viewer, limit int,
	preset Preset,
	lang string,
	forcedCmd *game.Command,
	forceMech bool,
	ov SearchOverrides,
) (game.Advice, *game.StrategyRecommendation, error) {
	if s == nil || viewer < 0 || viewer >= len(s.Players) || game.DecisionPlayer(s) != viewer {
		return game.Advice{Player: viewer}, nil, fmt.Errorf("invalid or inactive decision player")
	}
	if limit <= 0 {
		limit = 3
	}
	if limit > 12 {
		limit = 12
	}

	cfg, ok := LookupPreset(string(preset))
	if !ok {
		cfg, _ = LookupPreset(string(PresetH2Balanced))
	}
	if ov.OverrideResidual {
		cfg.ResAlpha = ov.ResAlpha
		cfg.ResClampVP = ov.ResClampVP
		if ov.ResScale > 0 {
			cfg.ResScale = ov.ResScale
		}
	}
	if ov.DisableOppThreat {
		cfg.UseOppThreatProbe = false
	}
	if ov.DisableEndgameRace {
		cfg.EndgameRaceBeam = 0
	}
	if ov.DisableLayer3 {
		cfg.UseLayer3 = false
	}

	var vn *ValueNet
	var priors *Priors
	if forceMech {
		// Disabled ModeMask=0 structs keep SelBonus and H2-Mech path bit-identical to bootstrap.
		vn = &ValueNet{}
		priors = &Priors{}
		cfg.ResAlpha = 0
		cfg.ResClampVP = 0
	} else if cfg.ResAlpha <= 0 || cfg.ResClampVP <= 0 {
		// Zero-residual mode (e.g. PresetH2Fast or alpha=0 ablation): pure H2-Mech leaf
		// evaluation while retaining real Arkos 2.2 priors_22.bin for ActionDraft/SetupKeep/tempo.
		vn = &ValueNet{}
		priors = DefaultPriors()
	} else {
		vn = DefaultValueNet()
		priors = DefaultPriors()
	}
	modeBit := ModeBitForState(s)

	// 1. Action Draft (zero Apply, zero hidden info, < 0.1 ms).
	if s.ActionDraft != nil {
		adv, err := adviseActionDraft(s, viewer, limit, priors, modeBit, lang)
		return adv, nil, err
	}

	// 2. Construct zero-JSON, zero-leakage sandbox via StableObservationModelFast.
	m, known, err := game.StableObservationModelFast(s, viewer)
	if err != nil {
		return game.Advice{Player: viewer}, nil, err
	}

	// 3. Explicit Venom Repair window: never mutate or invent rollback; return NeedsUndo=true.
	if m.Resolution != nil && m.Resolution.Input != nil && m.Resolution.Input.Kind == "venomRepair" {
		return game.Advice{
			Player:          viewer,
			Turn:            m.Turn,
			Method:          Version + "-repair",
			Recommendations: []game.StrategyRecommendation{},
			Warnings:        engineWarnings(vn.SupportsMode(modeBit), len(m.Players) == 1, isEnglishLang(lang)),
			NeedsUndo:       true,
		}, nil, nil
	}

	// 4. Already awaiting turn confirmation (O7 clean confirmTurn return).
	if m.AwaitingConfirmation && len(m.Pending) == 0 && m.Resolution == nil {
		cmd := game.Command{Kind: "confirmTurn", Player: viewer, ConfirmTurn: true}
		rec := game.StrategyRecommendation{
			Command: cmd,
			Label:   FormatCommandLabel(m, cmd, lang),
			Score:   0,
			Reasons: ReasonBundle{Immediate: FormatCommandLabel(m, cmd, lang)}.Render(lang),
		}
		var fRec *game.StrategyRecommendation
		if forcedCmd != nil {
			cp := rec
			fRec = &cp
		}
		return game.Advice{
			Player:          viewer,
			Turn:            m.Turn,
			Method:          Version,
			Recommendations: []game.StrategyRecommendation{rec},
			Warnings:        engineWarnings(vn.SupportsMode(modeBit), len(m.Players) == 1, isEnglishLang(lang)),
		}, fRec, nil
	}

	// 5. SetupKeep (70-combo 8-choose-4 or Map 14 126-combo 9-choose-5 + Stage-2 RT-22 symmetry).
	if isSetupKeepDecision(m, viewer) {
		return adviseSetupKeep(ctx, m, viewer, limit, known, cfg, vn, priors, modeBit, lang, forcedCmd)
	}

	// 6. Standard playing/choice turn: M5 Two-Layer Tactical Beam Search (or Endgame Exact Beam).
	return runTacticalSearch(ctx, m, viewer, limit, known, cfg, vn, priors, modeBit, lang, forcedCmd)
}

func classifyReviewGap(bestScore, actualScore, gap float64, isEn bool) string {
	if isEn {
		if actualScore > bestScore+0.5 {
			return "Higher estimated value than top suggestion"
		}
		if gap >= 4.0 {
			return "Key moment to review"
		}
		if gap >= 1.5 {
			return "Worth comparing alternatives"
		}
		return "Close to top recommendation"
	}
	if actualScore > bestScore+0.5 {
		return "已选方案估值更高"
	}
	if gap >= 4.0 {
		return "值得重点复盘"
	}
	if gap >= 1.5 {
		return "可比较其他方案"
	}
	return "接近策略建议"
}

func mergeReviewReasons(best, actual game.StrategyRecommendation, gap float64) []string {
	out := append([]string{}, actual.Reasons...)
	if gap >= 1.5 {
		out = append(out, best.Reasons...)
	}
	return out
}
