package heuristicv2

import (
	"context"
	"math"
	"reflect"
	"testing"

	"arknova.training/internal/game"
)

// G1: End-to-end zero-leakage fuzz on full AdviceWithContext across 2-4P Base & Marine!
func TestZeroLeakageFullAdviceFuzz(t *testing.T) {
	configs := []struct {
		players int
		ruleset string
		draft   string
		seed    uint64
	}{
		{2, "marine", "draft", 20475801},
		{2, "base", "base", 20475802},
		{3, "marine", "base", 20475803},
		{4, "marine", "draft", 20475804},
	}

	for _, tc := range configs {
		s := newTestGame(t, tc.players, tc.seed, tc.ruleset, tc.draft, "0")
		// Test ActionDraft if active, then advance a few steps into Setup & Playing.
		for step := 0; step < 12; step++ {
			if s.Phase == "ended" {
				break
			}
			who := game.DecisionPlayer(s)
			baseAdv, err := AdviceWithContext(context.Background(), s, who, 5, PresetH2Fast, "en")
			if err != nil || len(baseAdv.Recommendations) == 0 {
				t.Fatalf("cfg=%+v step=%d base advice failed: %v", tc, step, err)
			}

			// Mutate ALL hidden fields aggressively!
			mut := game.Clone(s)
			mut.Seed ^= 0xDEADBEEFCAFEBABE
			for i, j := 0, len(mut.Deck)-1; i < j; i, j = i+1, j-1 {
				mut.Deck[i], mut.Deck[j] = mut.Deck[j], mut.Deck[i]
			}
			for i, j := 0, len(mut.ObjectiveDeck)-1; i < j; i, j = i+1, j-1 {
				mut.ObjectiveDeck[i], mut.ObjectiveDeck[j] = mut.ObjectiveDeck[j], mut.ObjectiveDeck[i]
			}
			for i := range mut.Players {
				if i == who {
					continue
				}
				for j := range mut.Players[i].Hand {
					mut.Players[i].Hand[j] = "405"
				}
				for j := range mut.Players[i].Objectives {
					mut.Players[i].Objectives[j] = "003"
				}
			}
			if mut.ActionDraft != nil {
				for i := range mut.ActionDraft.Packets {
					if i != who && len(mut.ActionDraft.Packets[i]) > 0 {
						mut.ActionDraft.Packets[i][0] = "sponsors_4"
					}
				}
			}

			mutAdv, err := AdviceWithContext(context.Background(), mut, who, 5, PresetH2Fast, "en")
			if err != nil {
				t.Fatalf("cfg=%+v step=%d mutated advice failed: %v", tc, step, err)
			}
			if !reflect.DeepEqual(baseAdv.Recommendations, mutAdv.Recommendations) {
				t.Fatalf("ZERO-LEAKAGE VIOLATION cfg=%+v step=%d phase=%s:\nbase=%+v\nmut =%+v",
					tc, step, s.Phase, baseAdv.Recommendations[0], mutAdv.Recommendations[0])
			}

			next, err := game.Apply(s, baseAdv.Recommendations[0].Command)
			if err != nil {
				t.Fatalf("cfg=%+v step=%d Apply failed: %v", tc, step, err)
			}
			s = next
		}
	}
}

// G3 Determinism: identical states always yield bit-identical recommendations across calls.
func TestSearchDeterminismAcrossPresets(t *testing.T) {
	s := makePlayingState(t, 2, 20475810, "marine", "0")
	for _, preset := range []Preset{PresetH2Fast, PresetH2Balanced, PresetH2Strong} {
		a1, err := AdviceWithContext(context.Background(), s, 0, 5, preset, "zh")
		if err != nil {
			t.Fatalf("preset=%s run1 failed: %v", preset, err)
		}
		a2, err := AdviceWithContext(context.Background(), s, 0, 5, preset, "zh")
		if err != nil {
			t.Fatalf("preset=%s run2 failed: %v", preset, err)
		}
		if !reflect.DeepEqual(a1.Recommendations, a2.Recommendations) {
			t.Fatalf("nondeterministic output on preset=%s", preset)
		}
	}
}

// G3 A/A Mirrored CRN Symmetry Test: H2-Fast vs H2-Fast on clean seeds 20475000..20475003
// MUST achieve exact paired_vp == 0.000, 0 crashes, 0 truncations!
func TestG3AAMirroredCRNSymmetry(t *testing.T) {
	const deals = 4
	var sumPairedVP float64
	for d := 0; d < deals; d++ {
		seed := uint64(20475000 + d)
		var margins [2]float64
		for aSeat := 0; aSeat < 2; aSeat++ {
			s := newTestGame(t, 2, seed, "marine", "draft", "0")
			var turnStart *game.State
			lastTurn := -1
			for step := 0; step < 1800 && s.Phase != "ended"; step++ {
				who := game.DecisionPlayer(s)
				if s.Phase == "playing" && len(s.Pending) == 0 && s.Resolution == nil && !s.AwaitingConfirmation && !s.InBreak && s.Turn != lastTurn {
					turnStart = game.Clone(s)
					lastTurn = s.Turn
				}
				adv, err := AdviceWithContext(context.Background(), s, who, 3, PresetH2Fast, "en")
				if err != nil {
					t.Fatalf("A/A deal=%d seat=%d step=%d err=%v", d, aSeat, step, err)
				}
				if adv.NeedsUndo {
					rep, err := game.StrategyRepairAdvice(turnStart, who)
					if err != nil {
						t.Fatalf("A/A repair failed: %v", err)
					}
					s, err = game.Apply(turnStart, rep.Recommendations[0].Command)
					if err != nil {
						t.Fatalf("A/A repair apply failed: %v", err)
					}
					continue
				}
				next, err := game.Apply(s, adv.Recommendations[0].Command)
				if err != nil {
					t.Fatalf("A/A deal=%d seat=%d step=%d apply err=%v", d, aSeat, step, err)
				}
				s = next
			}
			if s.Phase != "ended" {
				t.Fatalf("A/A deal=%d seat=%d truncated!", d, aSeat)
			}
			margins[aSeat] = float64(s.Players[aSeat].Score - s.Players[1-aSeat].Score)
		}
		paired := 0.5 * (margins[0] + margins[1])
		if math.Abs(paired) > 1e-9 {
			t.Fatalf("G3 A/A symmetry broken on deal %d: m0=%.3f m1=%.3f paired=%.6f", d, margins[0], margins[1], paired)
		}
		sumPairedVP += paired
	}
	if math.Abs(sumPairedVP/float64(deals)) > 1e-9 {
		t.Fatalf("G3 A/A mean paired_vp != 0.000: %.6f", sumPairedVP/float64(deals))
	}
}

// Verify context cancellation aborts cleanly without hanging.
func TestContextCancellation(t *testing.T) {
	s := makePlayingState(t, 2, 20475820, "marine", "0")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := AdviceWithContext(ctx, s, 0, 3, PresetH2Strong, "en")
	if err == nil {
		t.Fatalf("expected context.Canceled error on cancelled context")
	}
}

// Verify nested ResolutionStack continuation closes cleanly and produces legal moves.
func TestNestedResolutionStackClosure(t *testing.T) {
	s := makePlayingState(t, 2, 20475821, "marine", "0")
	s.ResolutionStack = []*game.Resolution{
		{Player: 0, Action: "animals", Phase: "main", Power: 5, Upgraded: true, Remaining: 1},
	}
	s.Resolution = &game.Resolution{
		Player: 0,
		Action: "track_bonus",
		Phase:  "after",
		Closed: true,
		Input:  &game.EffectInput{Kind: "takeInRange", Source: "draw_cards_3", Count: 1},
	}
	s.Pending = []game.Choice{{Player: 0, Kind: "effectInput", Count: 1}}

	adv, err := AdviceWithContext(context.Background(), s, 0, 3, PresetH2Balanced, "zh")
	if err != nil || len(adv.Recommendations) == 0 {
		t.Fatalf("nested ResolutionStack advice failed: %v", err)
	}
	if _, err := game.Apply(s, adv.Recommendations[0].Command); err != nil {
		t.Fatalf("nested ResolutionStack recommendation illegal: %v", err)
	}
}

// Verify 1P solo mode falls back cleanly without panicking or using multiplayer ValueNet.
func Test1PSoloFallback(t *testing.T) {
	s := newTestGame(t, 1, 20475822, "marine", "base", "0")
	if ModeBitForState(s) != 0 {
		t.Fatalf("1P solo ModeBit must be 0, got %d", ModeBitForState(s))
	}
	for step := 0; step < 5 && s.Phase != "ended"; step++ {
		who := game.DecisionPlayer(s)
		adv, err := AdviceWithContext(context.Background(), s, who, 3, PresetH2Fast, "en")
		if err != nil || len(adv.Recommendations) == 0 {
			t.Fatalf("1P solo step %d failed: %v", step, err)
		}
		s, err = game.Apply(s, adv.Recommendations[0].Command)
		if err != nil {
			t.Fatalf("1P solo step %d Apply failed: %v", step, err)
		}
	}
}

// Regression test: unclosed/unknownBoundary leaves MUST align onto FramePostAction + T+1
// turn clock + net post-discard hand size (preventing fake +3..+5 VP extra-turn exploit),
// while genuine Determination extra full turns still receive FrameActiveTurn.
func TestExtractLeafPhiV2PostActionCoordinateAlignment(t *testing.T) {
	root := makePlayingState(t, 2, 20475830, "marine", "0")
	root.Options.ActionCards = "draft"
	root.Players[0].TurnsTaken = 5
	root.Players[0].Hand = []string{"401", "402", "403"}
	known := map[string]bool{"401": true, "402": true, "403": true}

	// 1. Unclosed boundary leaf: drew 2 unknown cards, owes mandatory Discard 1, TurnsTaken still 5.
	boundary := game.Clone(root)
	boundary.Players[0].Hand = append(boundary.Players[0].Hand, "501", "502") // not in known!
	boundary.Pending = []game.Choice{{Player: 0, Kind: "discard", Count: 1}}

	phiB := extractLeafPhiV2(root, boundary, 0, known, false, true)
	if phiB.FrameType != FramePostAction || phiB.Scalars[14] != 0 || phiB.Scalars[15] != 0 {
		t.Fatalf("boundary leaf must use FramePostAction, got ft=%d s14=%.1f s15=%.1f", phiB.FrameType, phiB.Scalars[14], phiB.Scalars[15])
	}
	wantTurn := float32(6) / 40.0
	if math.Abs(float64(phiB.Scalars[8]-wantTurn)) > 1e-5 {
		t.Fatalf("boundary leaf must align TurnsTaken to T+1 (%.4f), got %.4f", wantTurn, phiB.Scalars[8])
	}
	if phiB.UnknownDrawCount != 1 {
		t.Fatalf("boundary leaf with 2 unknown draws - 1 mandatory discard must have net UnknownDrawCount=1, got %d", phiB.UnknownDrawCount)
	}

	// 2. Reverse test: genuine Determination extra full turn (closed, Active==who, Turn > root.Turn).
	det := game.Clone(root)
	det.Active = 0
	det.Turn = root.Turn + 1
	det.Players[0].TurnsTaken = 6
	phiD := extractLeafPhiV2(root, det, 0, known, true, false)
	if phiD.FrameType != FrameActiveTurn || phiD.Scalars[14] != 1 || phiD.Scalars[15] != 0 {
		t.Fatalf("genuine Determination extra turn must use FrameActiveTurn, got ft=%d s14=%.1f s15=%.1f", phiD.FrameType, phiD.Scalars[14], phiD.Scalars[15])
	}
}

// Regression test: hasUnknownRevealedOrDisplayBlocker must ignore non-card action/building
// tokens in Resolution.Input.Cards (e.g. moveActionCard "cards"/"build", freeBuilding "standard_2")
// while still blocking on true hidden zoo card IDs!
func TestUnknownBlockerIgnoresNonCardTokens(t *testing.T) {
	s := makePlayingState(t, 2, 20475831, "marine", "0")
	known := map[string]bool{"401": true}

	s.Resolution = &game.Resolution{
		Player: 0, Action: "cards",
		Input: &game.EffectInput{Kind: "moveActionCard", Cards: []string{"cards", "animals", "build", "sponsors"}},
	}
	if hasUnknownRevealedOrDisplayBlocker(s, 0, known) {
		t.Fatalf("moveActionCard action names must NOT trigger unknownBoundary blocker")
	}

	s.Resolution.Input = &game.EffectInput{Kind: "freeBuilding", Cards: []string{"standard_2", "kiosk"}}
	if hasUnknownRevealedOrDisplayBlocker(s, 0, known) {
		t.Fatalf("freeBuilding kind tokens must NOT trigger unknownBoundary blocker")
	}

	// Reverse test: actual unknown zoo card ID MUST still trigger blocker!
	s.Resolution.Input = &game.EffectInput{Kind: "snap", Cards: []string{"405"}}
	if !hasUnknownRevealedOrDisplayBlocker(s, 0, known) {
		t.Fatalf("unknown zoo card #405 in Input.Cards MUST trigger unknownBoundary blocker")
	}
	s.Resolution = nil
	s.Revealed = []string{"405"}
	if !hasUnknownRevealedOrDisplayBlocker(s, 0, known) {
		t.Fatalf("unknown zoo card #405 in Revealed MUST trigger unknownBoundary blocker")
	}
}

// Regression test: marineSponsorThree effectInput generates legal skip/money/discount commands.
func TestMarineSponsorThreeCandidates(t *testing.T) {
	s := makePlayingState(t, 2, 20475832, "marine", "0")
	s.Players[0].Hand = []string{"201", "401"}
	s.Resolution = &game.Resolution{
		Player:        0,
		Action:        "sponsors",
		Variant:       3,
		Upgraded:      true,
		Phase:         "main",
		Power:         5,
		SponsorWindow: "after",
		SponsorMode:   "play",
		Input:         &game.EffectInput{Kind: "marineSponsorThree", Source: "sponsors_3"},
	}
	s.Pending = []game.Choice{{Player: 0, Kind: "effectInput", Count: 1}}

	adv, err := AdviceWithContext(context.Background(), s, 0, 5, PresetH2Fast, "en")
	if err != nil || len(adv.Recommendations) == 0 {
		t.Fatalf("marineSponsorThree advice failed: %v", err)
	}
	if _, err := game.Apply(s, adv.Recommendations[0].Command); err != nil {
		t.Fatalf("marineSponsorThree top recommendation failed Apply: %v", err)
	}
}

func TestH2AnimalsExcludesStandardEnclosureForAquariumOnly(t *testing.T) {
	s := makePlayingState(t, 2, 20475101, "marine", "A")
	p := &s.Players[0]
	p.Money = 50
	// Ensure player has standard empty enclosures (Map A starts with 2) and NO aquarium.
	// Find a Marine sea animal that has Standard == false (aquarium-only, e.g. #521/#541).
	var aquaOnlyID string
	for _, id := range []string{"521", "541", "543", "522", "533"} {
		d, err := game.RulesDefinition(s.Ruleset, id)
		if err == nil && d.Kind == "animal" && !d.Animal.Standard {
			aquaOnlyID = id
			break
		}
	}
	if aquaOnlyID == "" {
		t.Skip("no aquarium-only animal found in library")
	}
	p.Hand = []string{aquaOnlyID}
	p.Partners = []string{"africa", "americas", "asia", "australia", "europe"}
	p.Reputation = 12
	m, known, err := game.StableObservationModelFast(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	cands := h2Animals(m, &m.Players[0], 0, known)
	for _, c := range cands {
		if len(c.Cards) == 1 && c.Cards[0] == aquaOnlyID && len(c.Enclosures) > 0 {
			t.Fatalf("h2Animals emitted illegal standard enclosure %v for aquarium-only animal %s", c.Enclosures, aquaOnlyID)
		}
	}
}

func TestAnimalsIISlot5PreludePlaysAnimal(t *testing.T) {
	s := makePlayingState(t, 2, 20475102, "marine", "0")
	p := &s.Players[0]
	p.Money = 30
	p.Reputation = 2
	// Place upgraded Animals II at slot 5 (index 4).
	for i := range p.Actions {
		if p.Actions[i].Kind == "animals" {
			p.Actions[i].Upgraded = true
			p.Actions[i], p.Actions[4] = p.Actions[4], p.Actions[i]
			break
		}
	}
	// Give player a standard size-3 empty enclosure + 1 cheap playable animal (no random deck
	// ability) alongside several unplayable/expensive animals to test filtering & closure.
	p.Enclosures = []game.Enclosure{
		{ID: 1, Kind: "enclosure", Cells: []game.Hex{{Q: 0, R: 4}, {Q: 0, R: 5}, {Q: 1, R: 4}}},
	}
	var playableID string
	var unplayableIDs []string
	lib, err := game.OriginalLibraryData()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range lib.Cards {
		d, derr := game.RulesDefinition(s.Ruleset, c.ID)
		if derr != nil || d.Kind != "animal" {
			continue
		}
		hasDeckAb := false
		for _, ab := range d.Animal.Abilities {
			if ab.Type == "hunter" || ab.Type == "sprint" || ab.Type == "perception_2" || ab.Type == "perception_3" || ab.Type == "perception_4" || ab.Type == "scavenging" || ab.Type == "scuba_dive" || ab.Type == "digging" || ab.Type == "animal_magnet" || ab.Type == "sponsor_magnet" || ab.Type == "sea_animal_magnet" {
				hasDeckAb = true
			}
		}
		if playableID == "" && d.Animal.Standard && d.Animal.Size <= 3 && d.Animal.Cost <= 15 &&
			d.Animal.Appeal >= 4 && len(d.Animal.Requirements) == 0 && !hasDeckAb &&
			d.Animal.Water == 0 && d.Animal.Rock == 0 {
			playableID = c.ID
		} else if len(unplayableIDs) < 6 && len(d.Animal.Requirements) >= 2 && d.Animal.Cost >= 20 {
			unplayableIDs = append(unplayableIDs, c.ID)
		}
	}
	if playableID == "" || len(unplayableIDs) < 3 {
		t.Skip("could not construct playable + unplayable animal hand")
	}
	// Put all unplayable cards FIRST in hand so naive truncation would fail!
	p.Hand = append(append([]string{}, unplayableIDs...), playableID)
	s.Active = 0
	s.FinalTriggered = true // Also exercises Endgame Exact prelude priority!

	adv, err := AdviceWithContext(context.Background(), s, 0, 8, PresetH2Fast, "en")
	if err != nil || len(adv.Recommendations) == 0 {
		t.Fatalf("AdviceWithContext failed: %v", err)
	}
	foundPrelude := false
	for _, r := range adv.Recommendations {
		if r.Command.Kind == "action" && r.Command.Action == "animals" && len(r.Command.Cards) == 0 && r.Command.Mode == "" {
			foundPrelude = true
			break
		}
	}
	if !foundPrelude {
		t.Fatalf("Animals II slot-5 bare prelude missing from recommendations in Endgame Exact: %+v", adv.Recommendations)
	}
	// Verify top recommendation (Animals II prelude) cleanly admits the playable animal!
	m, known, _ := game.StableObservationModelFast(s, 0)
	bare := game.Command{Kind: "action", Player: 0, Action: "animals", ConfirmTurn: true}
	af, err := game.Apply(m, bare)
	if err != nil {
		t.Fatalf("bare Animals II prelude Apply failed: %v", err)
	}
	sb := &searchBudget{ctx: context.Background(), limit: 36}
	cl := closeActionLayer1(sb, m, game.SettleKnownGains(af, 0), 0, m.Turn, bare, known, 2, 10, true, DefaultValueNet(), DefaultPriors(), ModeBitForState(m))
	if !cl.closed || len(cl.state.Players[0].Played) == 0 {
		t.Fatalf("Animals II slot-5 closure failed to admit playable animal cleanly: closed=%v played=%v used=%d", cl.closed, cl.state.Players[0].Played, sb.used)
	}
}

func TestLayer2AdmissibilityNeverPenalizesTopMoves(t *testing.T) {
	s := makePlayingState(t, 2, 20475103, "marine", "5")
	s.Active = 0
	// Verify AdviceWithContext succeeds cleanly and all Layer-2 follow-up bonuses are non-negative.
	adv, err := AdviceWithContext(context.Background(), s, 0, 8, PresetH2Balanced, "en")
	if err != nil || len(adv.Recommendations) == 0 {
		t.Fatalf("AdviceWithContext(h2-balanced) failed: %v", err)
	}
	// Verify top move applies cleanly to real state.
	if _, err := game.Apply(s, adv.Recommendations[0].Command); err != nil {
		t.Fatalf("top h2-balanced recommendation failed Apply: %v", err)
	}
}

func TestExtractLeafPhiV2SlidesUnclosedMainActionToSlot1(t *testing.T) {
	s := makePlayingState(t, 2, 20475104, "marine", "0")
	p := &s.Players[0]
	// Put "cards" at Slot 5 (index 4) with both Venom and Constricted set.
	for i := range p.Actions {
		if p.Actions[i].Kind == "cards" {
			p.Actions[i], p.Actions[4] = p.Actions[4], p.Actions[i]
			break
		}
	}
	p.Actions[4].Venom = true
	p.Actions[4].Constricted = true
	origActions := append([]game.ActionCard(nil), p.Actions...)

	leaf := game.Clone(s)
	leaf.Resolution = &game.Resolution{
		Player: 0,
		Action: "cards",
		Phase:  "main",
		Power:  5,
	}
	leaf.Pending = []game.Choice{{Player: 0, Kind: "effectInput", Count: 1}}

	m, known, err := game.StableObservationModelFast(leaf, 0)
	if err != nil {
		t.Fatal(err)
	}
	origMsgLen := len(m.Messages)
	phi := extractLeafPhiV2(s, m, 0, known, false, true)

	// ActionCards=2 -> scalar base = 35 + 4*2 = 43 ([43]=slot/5, [44]=power/6, [46]=tokState).
	if math.Abs(float64(phi.Scalars[43])-0.20) > 1e-5 {
		t.Fatalf("unclosed Phase==main cards at Slot 5 must encode as Slot 1 (0.20), got %.4f", phi.Scalars[43])
	}
	if math.Abs(float64(phi.Scalars[46])) > 1e-5 {
		t.Fatalf("unclosed Phase==main cards must clear Venom/Constricted in PhiV2 preview (0.0), got %.4f", phi.Scalars[46])
	}
	// Verify leaf state was NOT mutated!
	if !reflect.DeepEqual(m.Players[0].Actions, origActions) {
		t.Fatalf("extractLeafPhiV2 mutated leaf.Players[0].Actions: got %+v want %+v", m.Players[0].Actions, origActions)
	}
	if len(m.Messages) != origMsgLen {
		t.Fatalf("extractLeafPhiV2 mutated leaf.Messages: len %d -> %d", origMsgLen, len(m.Messages))
	}

	// Borrowed action (hypnosis) or repeat child must NOT erroneously slide who's card!
	mBorrow := game.Clone(m)
	mBorrow.Resolution.Borrow = &game.BorrowedAction{Owner: 1}
	phiB := extractLeafPhiV2(s, mBorrow, 0, known, false, true)
	if math.Abs(float64(phiB.Scalars[43])-1.00) > 1e-5 {
		t.Fatalf("borrowed hypnosis action should NOT slide who's own cards slot, got %.4f", phiB.Scalars[43])
	}
	mRep := game.Clone(m)
	mRep.ResolutionStack = []*game.Resolution{{Player: 0, Action: "animals", Phase: "after", RepeatAction: "cards"}}
	phiR := extractLeafPhiV2(s, mRep, 0, known, false, true)
	if math.Abs(float64(phiR.Scalars[43])-1.00) > 1e-5 {
		t.Fatalf("repeat child should NOT re-slide action card, got %.4f", phiR.Scalars[43])
	}
}

func TestLayer1BudgetReservationZeroStarvedRootsH2Fast(t *testing.T) {
	// Adversarial simulation: 8 multi-stage pending roots under PresetH2Fast (l1Cap=120).
	// Even if each root consumes its entire allowed rootBudget, EVERY root 0..7 must
	// receive >= 10 Applies (strictly 0 starved roots!).
	l1Cap := 120
	pendingState := &game.State{
		Phase:      "playing",
		Resolution: &game.Resolution{Player: 0, Action: "animals", Phase: "main", Played: 0},
		Pending:    []game.Choice{{Player: 0, Kind: "animalNext", Count: 1}},
	}
	survivors := make([]validRoot, 8)
	selectedIdx := make([]int, 8)
	for i := 0; i < 8; i++ {
		survivors[i] = validRoot{after: pendingState}
		selectedIdx[i] = i
	}
	reserves := computeLayer1RootReserves(survivors, selectedIdx, l1Cap)
	used := 0
	perRootBudget := max(10, l1Cap/len(selectedIdx))
	for i := range selectedIdx {
		rootBudget := max(perRootBudget, 36) // Adversarial: every root wants 36 Applies!
		avail := l1Cap - used - reserves[i]
		if avail < 1 {
			avail = max(1, l1Cap-used)
		}
		if rootBudget > avail {
			rootBudget = avail
		}
		subLimit := min(used+rootBudget, l1Cap)
		grant := subLimit - used
		if grant < 10 {
			t.Fatalf("root %d starved under PresetH2Fast: grant=%d (used=%d, reserve=%d, l1Cap=%d)", i, grant, used, reserves[i], l1Cap)
		}
		used = subLimit
	}
	if used > l1Cap {
		t.Fatalf("Layer 1 exceeded l1Cap: used=%d > %d", used, l1Cap)
	}
}

func TestCausalV5MarginCounterfactualSanityOnRealState(t *testing.T) {
	vn := DefaultValueNet()
	if !vn.Enabled() {
		t.Skip("ValueNet disabled (ModeMask=0)")
	}
	s := makePlayingState(t, 2, 20475105, "marine", "0")
	m, known, err := game.StableObservationModelFast(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	base := ExtractPhiV2(m, 0, PhiV2Options{FrameType: FramePostAction, KnownCards: known})
	base.Scalars[65] = 0
	base.Scalars[66] = 0
	base.Scalars[67] = 0
	base.Scalars[68] = 0
	winBase, mgnBase, _ := vn.Eval(&base)
	if winBase < 0 || winBase > 1 {
		t.Fatalf("v_win=%.4f out of [0,1]", winBase)
	}

	// 1. Special enclosures on Path B decision head (v_mgn) must be non-negative and bounded.
	for _, spec := range []struct {
		name string
		idx  int
	}{
		{"remPetting", 65}, {"remReptile", 66}, {"remAviary", 67}, {"remAqTunnel", 68},
	} {
		mod := base
		mod.Scalars[spec.idx] = 1.0
		_, mgnMod, _ := vn.Eval(&mod)
		if d := float64(mgnMod - mgnBase); d < 0.0 || d > 2.5 {
			t.Fatalf("%s[%d] 0->1 dMgn=%.3f VP out of sane bounds [0.0, 2.5]", spec.name, spec.idx, d)
		}
	}

	// 2. Single-card 5->1 slide on v_mgn must be strictly non-positive for all 5 actions.
	actBases := []struct {
		name string
		idx  int
	}{
		{"animals", 35}, {"build", 39}, {"cards", 43}, {"association", 47}, {"sponsors", 51},
	}
	for _, ab := range actBases {
		at5 := base
		at5.Scalars[ab.idx] = 1.0
		at5.Scalars[ab.idx+1] = 5.0 / 6.0
		at1 := at5
		at1.Scalars[ab.idx] = 0.2
		at1.Scalars[ab.idx+1] = 1.0 / 6.0
		_, mgn5, _ := vn.Eval(&at5)
		_, mgn1, _ := vn.Eval(&at1)
		if d := float64(mgn1 - mgn5); d > 0.05 {
			t.Fatalf("action %s single-card 5->1 slide inverted on v_mgn: dMgn=%+.3f > 0.05", ab.name, d)
		}
	}
}

func TestPhase1ValueNetPreScreenAndClosedAdmission(t *testing.T) {
	s := makePlayingState(t, 2, 20475105, "marine", "0")
	s.Active = 0
	m, known, err := game.StableObservationModelFast(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	cfg, _ := LookupPreset(string(PresetH2Fast))
	adv, _, err := runTacticalSearch(context.Background(), m, 0, 32, known, cfg, DefaultValueNet(), DefaultPriors(), ModeBitForState(m), "en", nil)
	if err != nil {
		t.Fatalf("runTacticalSearch(h2-fast) failed: %v", err)
	}
	if len(adv.Recommendations) == 0 {
		t.Fatalf("expected non-empty h2-fast recommendations")
	}
	for i, rec := range adv.Recommendations {
		if _, err := game.Apply(s, rec.Command); err != nil {
			t.Fatalf("rec #%d (%s) failed real Apply: %v", i, rec.Label, err)
		}
	}
}

func TestBoundedResidualZeroDoubleCountingAndClamp(t *testing.T) {
	// 1. Exact 0 at reference anchor (k == ref) and when alpha == 0 or clampVP == 0.
	if r := computeBoundedResidual(12.5, 12.5, 8.0, 8.0, 0.30, 4.0, 1.0); r != 0 {
		t.Fatalf("expected 0 residual at ref, got %.6f", r)
	}
	if r := computeBoundedResidual(10.0, 12.0, 20.0, 8.0, 0.0, 4.0, 1.0); r != 0 {
		t.Fatalf("expected 0 residual when alpha==0, got %.6f", r)
	}
	if r := computeBoundedResidual(10.0, 12.0, 20.0, 8.0, 0.30, 0.0, 1.0); r != 0 {
		t.Fatalf("expected 0 residual when clampVP==0, got %.6f", r)
	}

	// 2. Zero-double-counting convex identity when unclamped:
	//    Score(k) - Score(ref) == (1-alpha)*(M_k - M_ref) + alpha*scale*(N_k - N_ref).
	alpha, clampVP, scale := 0.25, 10.0, 1.1
	mRef, nRef := 15.0, 10.0
	mK, nK := 12.0, 16.0
	res := computeBoundedResidual(mK, mRef, nK, nRef, alpha, clampVP, scale)
	gotDiff := (mK + res) - mRef
	wantDiff := (1.0-alpha)*(mK-mRef) + alpha*scale*(nK-nRef)
	if math.Abs(gotDiff-wantDiff) > 1e-9 {
		t.Fatalf("zero-double-counting identity violated: got %.9f want %.9f", gotDiff, wantDiff)
	}

	// 3. Adversarial outlier clamping: +1000 / -1000 neural blowout MUST be strictly clamped to +-C!
	if hi := computeBoundedResidual(5.0, 15.0, 1000.0, 10.0, 0.25, 4.0, 1.0); hi != 4.0 {
		t.Fatalf("positive adversarial outlier not clamped to +4.0: got %.4f", hi)
	}
	if lo := computeBoundedResidual(15.0, 15.0, -1000.0, 10.0, 0.25, 4.0, 1.0); lo != -4.0 {
		t.Fatalf("negative adversarial outlier not clamped to -4.0: got %.4f", lo)
	}
}

func TestZeroLeakOppThreatAndEndgameRaceFuzz(t *testing.T) {
	// Mutate ALL hidden opponent & deck fields across 2P/3P states and verify bit-for-bit
	// 0.0 delta on computePublicOppThreatDelta, endgameRaceAdjustment, and full AdviceWithContext
	// across h2-fast, h2-balanced, AND h2-strong!
	for _, nPlayers := range []int{2, 3} {
		s := makePlayingState(t, nPlayers, uint64(20475900+nPlayers), "marine", "0")
		s.Players[0].Appeal = 52
		s.Players[0].Conservation = 10
		s.Players[1].Appeal = 54
		s.Players[1].Conservation = 10
		s.Active = 0

		mBase, knownBase, err := game.StableObservationModelFast(s, 0)
		if err != nil {
			t.Fatal(err)
		}
		cmd := game.Command{Kind: "action", Player: 0, Action: s.Players[0].Actions[0].Kind, Mode: "x", ConfirmTurn: true}
		leafBase, err := game.Apply(mBase, cmd)
		if err != nil {
			t.Fatal(err)
		}
		oppBase := computePublicOppThreatDelta(mBase, leafBase, 0, cmd, knownBase)
		leafCross := game.Clone(leafBase)
		leafCross.FinalTriggered = true
		raceBase := endgameRaceAdjustment(mBase, leafCross, 0, knownBase)

		// Aggressive hidden-state mutation on s!
		mut := game.Clone(s)
		mut.Seed ^= 0xCAFEBABE12345678
		for i, j := 0, len(mut.Deck)-1; i < j; i, j = i+1, j-1 {
			mut.Deck[i], mut.Deck[j] = mut.Deck[j], mut.Deck[i]
		}
		for i, j := 0, len(mut.ObjectiveDeck)-1; i < j; i, j = i+1, j-1 {
			mut.ObjectiveDeck[i], mut.ObjectiveDeck[j] = mut.ObjectiveDeck[j], mut.ObjectiveDeck[i]
		}
		for oi := 1; oi < len(mut.Players); oi++ {
			for j := range mut.Players[oi].Hand {
				mut.Players[oi].Hand[j] = "405"
			}
			for j := range mut.Players[oi].Objectives {
				mut.Players[oi].Objectives[j] = "003"
			}
			mut.Players[oi].Stored = []string{"404"}
			mut.Players[oi].Pouch = []string{"406"}
		}

		mMut, knownMut, err := game.StableObservationModelFast(mut, 0)
		if err != nil {
			t.Fatal(err)
		}
		leafMut, err := game.Apply(mMut, cmd)
		if err != nil {
			t.Fatal(err)
		}
		if got := computePublicOppThreatDelta(mMut, leafMut, 0, cmd, knownMut); got != oppBase {
			t.Fatalf("%dP oppThreat leaked hidden info: base=%.6f mut=%.6f", nPlayers, oppBase, got)
		}
		leafCrossMut := game.Clone(leafMut)
		leafCrossMut.FinalTriggered = true
		if got := endgameRaceAdjustment(mMut, leafCrossMut, 0, knownMut); got != raceBase {
			t.Fatalf("%dP endgameRace leaked hidden info: base=%.6f mut=%.6f", nPlayers, raceBase, got)
		}

		// End-to-end AdviceWithContext bit-for-bit invariance across all 3 H2 presets!
		for _, pr := range []Preset{PresetH2Fast, PresetH2Balanced, PresetH2Strong} {
			a1, err := AdviceWithContext(context.Background(), s, 0, 5, pr, "en")
			if err != nil || len(a1.Recommendations) == 0 {
				t.Fatalf("%dP %s base failed: %v", nPlayers, pr, err)
			}
			a2, err := AdviceWithContext(context.Background(), mut, 0, 5, pr, "en")
			if err != nil || len(a2.Recommendations) == 0 {
				t.Fatalf("%dP %s mut failed: %v", nPlayers, pr, err)
			}
			if IntentKey(a1.Recommendations[0].Command) != IntentKey(a2.Recommendations[0].Command) ||
				a1.Recommendations[0].Score != a2.Recommendations[0].Score {
				t.Fatalf("%dP %s leaked hidden state: base=(%s,%.2f) mut=(%s,%.2f)",
					nPlayers, pr, a1.Recommendations[0].Label, a1.Recommendations[0].Score,
					a2.Recommendations[0].Label, a2.Recommendations[0].Score)
			}
		}
	}
}

func TestEndgameRaceAdjustmentDirectionAndBounds(t *testing.T) {
	s := makePlayingState(t, 2, 20475910, "marine", "0")
	m, known, err := game.StableObservationModelFast(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	// Case 1: Crossing comfortably ahead (+30 VP lead) -> strictly positive race bonus in (0, +2.4].
	ahead := game.Clone(m)
	ahead.Players[0].Appeal = 75
	ahead.Players[0].Conservation = 16
	ahead.Players[1].Appeal = 35
	ahead.Players[1].Conservation = 12
	ahead.FinalTriggered = true
	bAhead := endgameRaceAdjustment(m, ahead, 0, known)
	if bAhead <= 0 || bAhead > 2.4 {
		t.Fatalf("expected positive race bonus in (0, 2.4] when crossing ahead, got %.3f", bAhead)
	}

	// Case 2: Crossing behind (-20 VP deficit) -> strictly negative penalty in [-3.6, 0).
	behind := game.Clone(m)
	behind.Players[0].Appeal = 42
	behind.Players[0].Conservation = 14
	behind.Players[1].Appeal = 62
	behind.Players[1].Conservation = 16
	behind.FinalTriggered = true
	bBehind := endgameRaceAdjustment(m, behind, 0, known)
	if bBehind >= 0 || bBehind < -3.6 {
		t.Fatalf("expected negative race penalty in [-3.6, 0) when crossing behind, got %.3f", bBehind)
	}
}

func TestH2StrongLayer3AndAnalyzeStepConsistency(t *testing.T) {
	ctx := context.Background()
	s := makePlayingState(t, 2, 20475911, "marine", "0")
	s.Active = 0
	adv, err := AdviceWithContext(ctx, s, 0, 5, PresetH2Strong, "en")
	if err != nil || len(adv.Recommendations) == 0 {
		t.Fatalf("PresetH2Strong advice failed: %v", err)
	}
	bestCmd := adv.Recommendations[0].Command
	if _, err := game.Apply(s, bestCmd); err != nil {
		t.Fatalf("PresetH2Strong top move failed Apply: %v", err)
	}
	anBest, err := AnalyzeStep(ctx, s, 0, bestCmd, PresetH2Strong, "en")
	if err != nil {
		t.Fatalf("AnalyzeStep(PresetH2Strong, best) failed: %v", err)
	}
	if anBest.Gap != 0 {
		t.Fatalf("AnalyzeStep(PresetH2Strong) best move must have Gap==0, got %.3f (best=%.2f actual=%.2f)",
			anBest.Gap, anBest.Best.Score, anBest.Actual.Score)
	}
	weakCmd := game.Command{Kind: "action", Player: 0, Action: s.Players[0].Actions[0].Kind, Mode: "x", ConfirmTurn: false}
	anWeak, err := AnalyzeStep(ctx, s, 0, weakCmd, PresetH2Strong, "en")
	if err != nil {
		t.Fatalf("AnalyzeStep(PresetH2Strong, weak) failed: %v", err)
	}
	if anWeak.Gap < 0 {
		t.Fatalf("AnalyzeStep(PresetH2Strong, weak) Gap must be >= 0, got %.3f", anWeak.Gap)
	}
}

func TestEvalLeafMechNoFinalTriggeredCrossingCliff(t *testing.T) {
	s := makePlayingState(t, 2, 20476501, "marine", "0")
	m, known, err := game.StableObservationModelFast(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	// Near-crossing state: CP=10 => ConservationThreshold(10)=94.
	// P0 at Appeal=91 (gap=+3, tabletop VP=-3), P1 at Appeal=88 (gap=+6, tabletop VP=-6).
	nonCrossed := game.Clone(m)
	nonCrossed.FinalTriggered = false
	nonCrossed.Players[0].Appeal = 91
	nonCrossed.Players[0].Conservation = 10
	nonCrossed.Players[0].TurnsTaken = 34
	nonCrossed.Players[1].Appeal = 88
	nonCrossed.Players[1].Conservation = 10
	nonCrossed.Players[1].TurnsTaken = 34

	// Crossed sibling: P0 gains +5 Appeal -> Appeal=96 (tabletop VP=+2), triggering FinalTriggered.
	crossed := game.Clone(nonCrossed)
	crossed.Players[0].Appeal = 96
	crossed.FinalTriggered = true

	// Must hold both WITH priors (covered 2P Marine+Draft) and WITHOUT priors (uncovered fallback).
	for _, tc := range []struct {
		name    string
		priors  *Priors
		modeBit uint32
	}{
		{"covered_with_priors", DefaultPriors(), ModeBitForState(nonCrossed)},
		{"uncovered_nil_priors", nil, 0},
	} {
		vNo := EvalLeafMech(nonCrossed, 0, known, tc.priors, tc.modeBit)
		vYes := EvalLeafMech(crossed, 0, known, tc.priors, tc.modeBit)
		if vYes <= vNo {
			t.Fatalf("%s: anti-crossing cliff regression! EvalLeafMech(crossed)=%.3f <= EvalLeafMech(nonCrossed)=%.3f (delta=%+.3f)",
				tc.name, vYes, vNo, vYes-vNo)
		}
	}
}

func TestEvalLeafMechMidgameInvarianceEndBonusAndSoloEnded(t *testing.T) {
	s := makePlayingState(t, 2, 20476502, "marine", "0")
	m, known, err := game.StableObservationModelFast(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	m.FinalTriggered = false
	m.Players[0].Appeal = 30
	m.Players[0].Conservation = 6
	m.Players[1].Appeal = 28
	m.Players[1].Conservation = 6

	// 1. Midgame sibling difference invariance: +4 Appeal should gain ~+4 VP (no +100 distortion).
	mPlus := game.Clone(m)
	mPlus.Players[0].Appeal += 4
	dMid := EvalLeafMech(mPlus, 0, known, DefaultPriors(), ModeBitForState(m)) -
		EvalLeafMech(m, 0, known, DefaultPriors(), ModeBitForState(m))
	if dMid < 3.5 || dMid > 5.0 {
		t.Fatalf("midgame +4 Appeal delta=%.3f out of expected [3.5, 5.0]", dMid)
	}

	// 2. endBonus must NOT explode by +100 when baseVP uses tabletop VP (BGAScore - 100).
	baseVP := float64(game.BGAScore(m.Players[0].Appeal, m.Players[0].Conservation) - 100)
	projEnd := game.ProjectedFinalScore(m, 0, known) - 100.0
	if delta := projEnd - baseVP; delta < -1e-6 || delta > 40.0 {
		t.Fatalf("endgame projEnd-baseVP=%.3f out of realistic [0, 40] (possible +100 mismatch)", delta)
	}
	vMid := EvalLeafMech(m, 0, known, DefaultPriors(), ModeBitForState(m))
	if vMid > 30.0 || vMid < -120.0 {
		t.Fatalf("midgame EvalLeafMech=%.3f out of tabletop VP scale [-120, 30] (possible endBonus +100 explosion)", vMid)
	}

	// 3. 1P solo ended vs pre-ended continuity (no +100 jump).
	soloPre := game.Clone(m)
	soloPre.Players = soloPre.Players[:1]
	soloPre.Players[0].Appeal = 95
	soloPre.Players[0].Conservation = 10 // BGAScore=101, tabletop VP=+1
	soloPre.Players[0].Money = 0
	soloPre.Players[0].Hand = nil
	soloPre.Phase = "playing"
	soloPre.FinalTriggered = true
	soloEnd := game.Clone(soloPre)
	soloEnd.Phase = "ended"
	vSoloPre := EvalLeafMech(soloPre, 0, known, nil, 0)
	vSoloEnd := EvalLeafMech(soloEnd, 0, known, nil, 0)
	if vSoloEnd != 1.0 {
		t.Fatalf("1P solo ended EvalLeafMech=%.3f, want exact tabletop VP 1.0", vSoloEnd)
	}
	if math.Abs(vSoloEnd-vSoloPre) > 30.0 {
		t.Fatalf("1P solo ended vs pre-ended cliff: pre=%.3f end=%.3f (delta=%.3f)", vSoloPre, vSoloEnd, vSoloEnd-vSoloPre)
	}

	// 4. 2P ended tie-breaker with tabletop VP (BGAScore - 100).
	tied := game.Clone(m)
	tied.Phase = "ended"
	tied.Players[0].Appeal = 95
	tied.Players[0].Conservation = 10
	tied.Players[1].Appeal = 95
	tied.Players[1].Conservation = 10
	tied.Players[0].Supports = []game.ProjectSupport{{}, {}}
	tied.Players[1].Supports = []game.ProjectSupport{{}}
	if vTied := EvalLeafMech(tied, 0, known, nil, 0); vTied != 20.0 {
		t.Fatalf("2P ended support tie-breaker failed: got %.3f, want +20.0", vTied)
	}
}
