package heuristicv2

import (
	"context"
	"strings"
	"testing"

	"arknova.training/internal/game"
)

func TestPresetsIdentityAndModeMaskStatus(t *testing.T) {
	presets := Presets()
	if len(presets) != 4 {
		t.Fatalf("expected 4 presets, got %d", len(presets))
	}
	ids := map[Preset]bool{}
	for _, p := range presets {
		ids[p.ID] = true
		id1 := Identity(p.ID)
		id2 := Identity(p.ID)
		if len(id1) != 64 || id1 != id2 {
			t.Fatalf("Identity(%s) invalid or nondeterministic: %q", p.ID, id1)
		}
	}
	for _, want := range []Preset{PresetLegacyFull, PresetH2Fast, PresetH2Balanced, PresetH2Strong} {
		if !ids[want] {
			t.Errorf("missing preset %s", want)
		}
	}
	if Identity(PresetH2Fast) == Identity(PresetH2Balanced) || Identity(PresetH2Balanced) == Identity(PresetH2Strong) {
		t.Errorf("distinct H2 presets must have distinct Identity digests")
	}

	st := ModeMaskStatus()
	if st.Version != Version || len(st.WeightsSHA256) != 64 || len(st.PriorsSHA256) != 64 {
		t.Fatalf("invalid ModeMaskStatus: %+v", st)
	}
}

// G4: AnalyzeStep unified same-horizon consistency (fixes A-P1-4(b)) across ActionDraft,
// SetupKeep, and Playing turns, including ConfirmTurn=false/true O7 equivalence and
// evaluating suboptimal actual commands outside Top-K without pruning them!
func TestAnalyzeStepUnifiedSameHorizon(t *testing.T) {
	ctx := context.Background()

	// 1. ActionDraft phase
	sDraft := newTestGame(t, 2, 20475850, "marine", "draft", "0")
	whoD := game.DecisionPlayer(sDraft)
	advD, err := AdviceWithContext(ctx, sDraft, whoD, 12, PresetH2Fast, "zh")
	if err != nil || len(advD.Recommendations) == 0 {
		t.Fatalf("draft advice failed: %v", err)
	}
	resD, err := AnalyzeStep(ctx, sDraft, whoD, advD.Recommendations[0].Command, PresetH2Fast, "zh")
	if err != nil {
		t.Fatalf("AnalyzeStep draft failed: %v", err)
	}
	if resD.Gap != 0 {
		t.Errorf("expected Gap==0 for best draft pick, got %.3f", resD.Gap)
	}

	// 2. SetupKeep phase
	sSetup := newTestGame(t, 2, 20475851, "marine", "base", "0")
	advS, err := AdviceWithContext(ctx, sSetup, 0, 12, PresetH2Fast, "en")
	if err != nil || len(advS.Recommendations) == 0 {
		t.Fatalf("setup advice failed: %v", err)
	}
	resS, err := AnalyzeStep(ctx, sSetup, 0, advS.Recommendations[0].Command, PresetH2Fast, "en")
	if err != nil {
		t.Fatalf("AnalyzeStep setup failed: %v", err)
	}
	if resS.Gap != 0 {
		t.Errorf("expected Gap==0 for best setup keep, got %.3f", resS.Gap)
	}

	// 3. Playing phase: test BOTH best command (with ConfirmTurn=false -> O7!) AND weak Take-X command!
	sPlay := makePlayingState(t, 2, 20475852, "marine", "0")
	advP, err := AdviceWithContext(ctx, sPlay, 0, 5, PresetH2Balanced, "zh")
	if err != nil || len(advP.Recommendations) == 0 {
		t.Fatalf("playing advice failed: %v", err)
	}
	bestCmdNoConfirm := advP.Recommendations[0].Command
	bestCmdNoConfirm.ConfirmTurn = false
	resBest, err := AnalyzeStep(ctx, sPlay, 0, bestCmdNoConfirm, PresetH2Balanced, "zh")
	if err != nil {
		t.Fatalf("AnalyzeStep best (ConfirmTurn=false) failed: %v", err)
	}
	if resBest.Gap != 0 {
		t.Errorf("O7/AnalyzeStep violation: best command with ConfirmTurn=false had Gap=%.3f (best=%.2f, actual=%.2f)",
			resBest.Gap, resBest.Best.Score, resBest.Actual.Score)
	}

	// Suboptimal actual command (Take X on animals slot 1) MUST be injected & scored cleanly!
	weakCmd := game.Command{Kind: "action", Player: 0, Action: sPlay.Players[0].Actions[0].Kind, Mode: "x", ConfirmTurn: false}
	resWeak, err := AnalyzeStep(ctx, sPlay, 0, weakCmd, PresetH2Balanced, "en")
	if err != nil {
		t.Fatalf("AnalyzeStep weak actual command failed: %v", err)
	}
	if resWeak.Actual.Label == "" || resWeak.Best.Label == "" || len(resWeak.Reasons) == 0 {
		t.Errorf("AnalyzeStep missing labels/reasons: %+v", resWeak)
	}
	if resWeak.Gap < 0 {
		t.Errorf("AnalyzeStep Gap must be >= 0, got %.3f", resWeak.Gap)
	}
}

func TestBilingualExplainS10Layers(t *testing.T) {
	s := makePlayingState(t, 2, 20475860, "marine", "0")
	advZh, err := AdviceForPreset(s, 0, 3, PresetH2Balanced, "zh")
	if err != nil || len(advZh.Recommendations) == 0 {
		t.Fatalf("zh advice failed: %v", err)
	}
	advEn, err := AdviceForPreset(s, 0, 3, PresetH2Balanced, "en")
	if err != nil || len(advEn.Recommendations) == 0 {
		t.Fatalf("en advice failed: %v", err)
	}
	// Same state -> identical chosen command and score regardless of display language!
	if IntentKey(advZh.Recommendations[0].Command) != IntentKey(advEn.Recommendations[0].Command) {
		t.Errorf("language changed chosen command! zh=%+v en=%+v", advZh.Recommendations[0].Command, advEn.Recommendations[0].Command)
	}
	if advZh.Recommendations[0].Score != advEn.Recommendations[0].Score {
		t.Errorf("language changed score! zh=%.2f en=%.2f", advZh.Recommendations[0].Score, advEn.Recommendations[0].Score)
	}
	zhReasons := strings.Join(advZh.Recommendations[0].Reasons, " ")
	enReasons := strings.Join(advEn.Recommendations[0].Reasons, " ")
	if !strings.Contains(zhReasons, "【首命令】") {
		t.Errorf("expected Chinese S10 【首命令】 layer, got: %s", zhReasons)
	}
	if !strings.Contains(enReasons, "[Immediate]") {
		t.Errorf("expected English S10 [Immediate] layer, got: %s", enReasons)
	}
}

// Regression test for Red-Team Class-A P1: WinPct is standardized on [0, 100] everywhere
// (matching valuenet.go:EvalDetailed), so buildTransitionSummary MUST NOT multiply by 100 again!
func TestWinPctScaleConsistencyInExplanations(t *testing.T) {
	s := makePlayingState(t, 2, 20475861, "marine", "0")
	cmd := game.Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money", ConfirmTurn: true}
	for _, lang := range []string{"zh", "en"} {
		reasons := buildTransitionSummary(s, s, 0, cmd, 0, nil, 0, false, "", 62.5, true, 1.2, 0.5, lang)
		joined := strings.Join(reasons, " ")
		if strings.Contains(joined, "100%") {
			t.Fatalf("WinPct 100x corruption regression (%s): rendered 100%% for winPct=62.5: %s", lang, joined)
		}
		if !strings.Contains(joined, "62%") && !strings.Contains(joined, "63%") {
			t.Fatalf("expected 62%%/63%% for winPct=62.5 (%s), got: %s", lang, joined)
		}
		// Reverse check: winPct=0 renders 0% cleanly.
		reasons0 := buildTransitionSummary(s, s, 0, cmd, 0, nil, 0, false, "", 0.0, true, 0.0, 0.0, lang)
		if !strings.Contains(strings.Join(reasons0, " "), "0%") {
			t.Fatalf("expected 0%% for winPct=0 (%s), got: %v", lang, reasons0)
		}
	}
}

func TestAdviceWithContextMechBypass(t *testing.T) {
	s := newTestGame(t, 2, 20475862, "marine", "draft", "0")
	// Finish action draft cleanly to reach SetupKeep, then Playing on ModeBit2PMarineDraft.
	for step := 0; step < 12 && s.ActionDraft != nil; step++ {
		who := game.DecisionPlayer(s)
		adv, err := AdviceWithContextMech(context.Background(), s, who, 3, PresetH2Fast, "en")
		if err != nil || len(adv.Recommendations) == 0 {
			t.Fatalf("mech draft step %d failed: %v", step, err)
		}
		var aErr error
		s, aErr = game.Apply(s, adv.Recommendations[0].Command)
		if aErr != nil {
			t.Fatalf("mech draft apply step %d failed: %v", step, aErr)
		}
	}
	// SetupKeep in forced H2-Mech mode must report -mech even when ModeMask=0x001!
	advSetup, err := AdviceWithContextMech(context.Background(), s, game.DecisionPlayer(s), 3, PresetH2Balanced, "en")
	if err != nil || len(advSetup.Recommendations) == 0 {
		t.Fatalf("mech setup failed: %v", err)
	}
	if advSetup.Method != Version+"-mech" {
		t.Errorf("expected Method=%s-mech under AdviceWithContextMech, got %q", Version, advSetup.Method)
	}
	// Advance to Playing and verify Method is strictly -mech and legal.
	for step := 0; step < 4 && s.Phase == "setup"; step++ {
		who := game.DecisionPlayer(s)
		adv, err := AdviceWithContextMech(context.Background(), s, who, 3, PresetH2Fast, "en")
		if err != nil || len(adv.Recommendations) == 0 {
			t.Fatalf("mech setup advance %d failed: %v", step, err)
		}
		s, err = game.Apply(s, adv.Recommendations[0].Command)
		if err != nil {
			t.Fatalf("mech setup apply %d failed: %v", step, err)
		}
	}
	if s.Phase == "playing" {
		who := game.DecisionPlayer(s)
		advPlay, err := AdviceWithContextMech(context.Background(), s, who, 3, PresetH2Balanced, "en")
		if err != nil || len(advPlay.Recommendations) == 0 {
			t.Fatalf("mech playing failed: %v", err)
		}
		if advPlay.Method != Version+"-mech" {
			t.Errorf("expected playing Method=%s-mech under AdviceWithContextMech, got %q", Version, advPlay.Method)
		}
		if _, err := game.Apply(s, advPlay.Recommendations[0].Command); err != nil {
			t.Fatalf("mech playing recommendation illegal: %v", err)
		}
	}
}

// Regression test for Option B1 (#101): on ModeMask=0x001 (2P Marine+Draft),
// 1-ply PresetH2Fast routes cleanly to H2-Mech (Method="-mech", UsedNet=false) while
// Layer-2 PresetH2Balanced and PresetH2Strong run ValueNet (Method="-net", UsedNet=true).
// Uncovered modes (e.g. 2P Base) remain strictly H2-Mech across all presets.
func TestOptionB1PresetRoutingAndHonestUsedNet(t *testing.T) {
	ctx := context.Background()
	vn := DefaultValueNet()
	if !vn.Enabled() {
		t.Skip("ValueNet disabled (ModeMask=0)")
	}

	// Build a real 2P Marine+Draft playing state (ModeBit2PMarineDraft covered by ModeMask=0x001).
	s := newTestGame(t, 2, 20475863, "marine", "draft", "0")
	for step := 0; step < 16 && s.Phase != "playing"; step++ {
		who := game.DecisionPlayer(s)
		adv, err := AdviceWithContext(ctx, s, who, 3, PresetH2Fast, "en")
		if err != nil || len(adv.Recommendations) == 0 {
			t.Fatalf("advance step %d failed: %v", step, err)
		}
		s, err = game.Apply(s, adv.Recommendations[0].Command)
		if err != nil {
			t.Fatalf("advance apply step %d failed: %v", step, err)
		}
	}
	if s.Phase != "playing" {
		t.Fatalf("failed to reach playing phase, stuck in %s", s.Phase)
	}
	who := game.DecisionPlayer(s)

	// 1. All 3 H2 presets on covered 2P Marine+Draft -> Path B bounded residual active
	//    (Method == arkos-h2-v1-hybrid && AnalyzeStep.UsedNet == true).
	for _, pr := range []Preset{PresetH2Fast, PresetH2Balanced, PresetH2Strong} {
		adv, err := AdviceWithContext(ctx, s, who, 3, pr, "en")
		if err != nil || len(adv.Recommendations) == 0 {
			t.Fatalf("%s advice failed: %v", pr, err)
		}
		if adv.Method != Version+"-hybrid" {
			t.Fatalf("%s on 2P Marine+Draft expected Method=%s-hybrid, got %q", pr, Version, adv.Method)
		}
		an, err := AnalyzeStep(ctx, s, who, adv.Recommendations[0].Command, pr, "en")
		if err != nil {
			t.Fatalf("AnalyzeStep(%s) failed: %v", pr, err)
		}
		if !an.UsedNet || an.Method != Version+"-hybrid" {
			t.Fatalf("AnalyzeStep(%s) expected UsedNet=true & Method=%s-hybrid, got UsedNet=%v Method=%q",
				pr, Version, an.UsedNet, an.Method)
		}
	}

	// 2. Reverse check: alpha=0 override on covered mode -> cleanly routes to -mech.
	advA0, err := AdviceWithOverrides(ctx, s, who, 3, PresetH2Balanced, "en", SearchOverrides{
		OverrideResidual: true, ResAlpha: 0, ResClampVP: 0,
	})
	if err != nil || len(advA0.Recommendations) == 0 {
		t.Fatalf("alpha=0 override advice failed: %v", err)
	}
	if advA0.Method != Version+"-mech" {
		t.Fatalf("alpha=0 override expected Method=%s-mech, got %q", Version, advA0.Method)
	}

	// 3. Multi-mode coverage check (2P Base, 2P Peaceful, 3P Marine, 4P Base):
	//    must match vn.SupportsMode(ModeBitForState(s)) -> -hybrid/UsedNet=true under Phase B 0x1FF,
	//    or -mech/UsedNet=false if uncovered.
	modeCases := []struct {
		name     string
		players  int
		seed     uint64
		ruleset  string
		peaceful bool
	}{
		{"2P_Base", 2, 20475864, "base", false},
		{"2P_Peaceful", 2, 20475865, "marine", true},
		{"3P_Marine", 3, 20475866, "marine", false},
		{"4P_Base", 4, 20475867, "base", false},
	}
	for _, mc := range modeCases {
		st := makePlayingState(t, mc.players, mc.seed, mc.ruleset, "0")
		st.Options.Peaceful = mc.peaceful
		wantNet := vn.SupportsMode(ModeBitForState(st))
		wantMethod := Version + "-mech"
		if wantNet {
			wantMethod = Version + "-hybrid"
		}
		advM, err := AdviceWithContext(ctx, st, 0, 3, PresetH2Balanced, "en")
		if err != nil || len(advM.Recommendations) == 0 {
			t.Fatalf("%s advice failed: %v", mc.name, err)
		}
		if advM.Method != wantMethod {
			t.Fatalf("%s expected Method=%s, got %q", mc.name, wantMethod, advM.Method)
		}
		anM, err := AnalyzeStep(ctx, st, 0, advM.Recommendations[0].Command, PresetH2Balanced, "en")
		if err != nil {
			t.Fatalf("AnalyzeStep(%s) failed: %v", mc.name, err)
		}
		if anM.UsedNet != wantNet || anM.Method != wantMethod {
			t.Fatalf("AnalyzeStep(%s) expected UsedNet=%v Method=%s, got UsedNet=%v Method=%q",
				mc.name, wantNet, wantMethod, anM.UsedNet, anM.Method)
		}
	}

	// 4. Reverse check: 1P Solo (ModeBit==0) ALWAYS stays -solo / UsedNet=false even under 0x1FF.
	sSolo := makePlayingState(t, 1, 20475868, "marine", "0")
	advSolo, err := AdviceWithContext(ctx, sSolo, 0, 3, PresetH2Balanced, "en")
	if err != nil || len(advSolo.Recommendations) == 0 {
		t.Fatalf("1P Solo advice failed: %v", err)
	}
	if advSolo.Method != Version+"-solo" {
		t.Fatalf("1P Solo expected Method=%s-solo, got %q", Version, advSolo.Method)
	}
	anSolo, err := AnalyzeStep(ctx, sSolo, 0, advSolo.Recommendations[0].Command, PresetH2Balanced, "en")
	if err != nil {
		t.Fatalf("AnalyzeStep(1P Solo) failed: %v", err)
	}
	if anSolo.UsedNet || anSolo.Method != Version+"-solo" {
		t.Fatalf("AnalyzeStep(1P Solo) expected UsedNet=false Method=%s-solo, got UsedNet=%v Method=%q",
			Version, anSolo.UsedNet, anSolo.Method)
	}
}
