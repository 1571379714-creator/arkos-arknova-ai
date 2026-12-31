package heuristicv2

import (
	"math"
	"testing"

	"arknova.training/internal/game"
)

func newTestMarineState(t *testing.T, players int, ruleset string, actionCards string, peaceful bool) *game.State {
	t.Helper()
	names := []string{"P0", "P1", "P2", "P3"}[:players]
	maps := []string{"0", "A", "1a", "14"}[:players]
	if ruleset == "base" {
		maps = []string{"0", "A", "1", "2"}[:players]
	}
	opts := game.GameOptions{
		Ruleset:     ruleset,
		ActionCards: actionCards,
		Peaceful:    peaceful,
		MapMode:     "chosen",
		Maps:        maps,
		PromoPacks:  []string{"arcade", "dice-tower-2024"},
	}
	s, err := game.NewConfigured(names, 20475001, opts)
	if err != nil {
		t.Fatalf("NewConfigured failed: %v", err)
	}
	return s
}

func TestPhiV2DimensionsModesAndInvariants(t *testing.T) {
	// 1. 2P Marine + Draft: verify Mode flags, FinalLeft=-1 -> 0.0, 2P opp_extra == 0.0!
	s2 := newTestMarineState(t, 2, "marine", "draft", false)
	s2.Phase = "playing"
	s2.FinalTriggered = false
	s2.FinalLeft = -1
	s2.Round = 2
	s2.Players[0].TurnsTaken = 10
	s2.Players[0].Appeal = 30
	s2.Players[0].Conservation = 6
	s2.Players[0].Money = 24
	s2.Players[0].Reputation = 5
	s2.Players[1].Appeal = 22
	s2.Players[1].Conservation = 4

	m2, known2, err := game.StableObservationModelFast(s2, 0)
	if err != nil {
		t.Fatalf("StableObservationModelFast failed: %v", err)
	}
	phi2 := ExtractPhiV2(m2, 0, PhiV2Options{FrameType: FramePostAction, KnownCards: known2})

	if phi2.Scalars[0] != 1.0 || phi2.Scalars[1] != 0.0 || phi2.Scalars[2] != 0.0 {
		t.Fatalf("2P mode indicators wrong: [%v,%v,%v]", phi2.Scalars[0], phi2.Scalars[1], phi2.Scalars[2])
	}
	if phi2.Scalars[3] != 1.0 || phi2.Scalars[4] != 1.0 || phi2.Scalars[5] != 0.0 {
		t.Fatalf("Marine/Draft/Peaceful indicators wrong: [%v,%v,%v]", phi2.Scalars[3], phi2.Scalars[4], phi2.Scalars[5])
	}
	if phi2.Scalars[6] != 1.0 || phi2.Scalars[7] != 1.0 {
		t.Fatalf("Promo indicators wrong: [%v,%v]", phi2.Scalars[6], phi2.Scalars[7])
	}
	if phi2.Scalars[10] != 0.0 || phi2.Scalars[11] != 0.0 {
		t.Fatalf("FinalLeft=-1 when not triggered MUST map to 0.0, got [%v,%v]", phi2.Scalars[10], phi2.Scalars[11])
	}
	if phi2.Scalars[14] != 0.0 || phi2.Scalars[15] != 0.0 {
		t.Fatalf("FramePostAction must set is_active_turn=0, is_setup_keep=0; got [%v,%v]", phi2.Scalars[14], phi2.Scalars[15])
	}
	// Crucial invariant: 2P opp_extra [112..119] MUST be strictly 0.0!
	for i := 112; i < 120; i++ {
		if phi2.Scalars[i] != 0.0 {
			t.Fatalf("2P opp_extra[%d]=%v, MUST be 0.0", i, phi2.Scalars[i])
		}
	}
	// Verify hand_playable / hand_housed self-consistency invariant (A22_EXPORT_SPEC §5 #9).
	sumPlay, sumHoused := 0, 0
	for i := 0; i < MaxHandSlots; i++ {
		sumPlay += int(phi2.HandPlayable[i])
		sumHoused += int(phi2.HandHoused[i])
	}
	if math.Abs(float64(phi2.Scalars[91])-float64(sumPlay)/5.0) > 1e-5 {
		t.Fatalf("Scalars[91]=%v != sum(HandPlayable)/5=%v", phi2.Scalars[91], float64(sumPlay)/5.0)
	}
	if math.Abs(float64(phi2.Scalars[92])-float64(sumHoused)/5.0) > 1e-5 {
		t.Fatalf("Scalars[92]=%v != sum(HandHoused)/5=%v", phi2.Scalars[92], float64(sumHoused)/5.0)
	}

	// 2. FrameSetupKeep (1) symmetry: disp_cids all 0, opp.HandCount normalized (4 normal, 5 Map 14).
	s2.Players[1].Hand = []string{"401", "402", "403", "404", "405", "406", "407", "408"} // 8 cards pre-keep
	m2Sym, known2Sym, err := game.StableObservationModelFast(s2, 0)
	if err != nil {
		t.Fatalf("StableObservationModelFast failed: %v", err)
	}
	phiSetup := ExtractPhiV2(m2Sym, 0, PhiV2Options{FrameType: FrameSetupKeep, KnownCards: known2Sym})
	if phiSetup.Scalars[14] != 1.0 || phiSetup.Scalars[15] != 1.0 {
		t.Fatalf("FrameSetupKeep must set is_active_turn=1, is_setup_keep=1; got [%v,%v]", phiSetup.Scalars[14], phiSetup.Scalars[15])
	}
	if phiSetup.Scalars[105] != 4.0/8.0 {
		t.Fatalf("FrameSetupKeep opp_pri hand count must normalize to 4/8=0.5, got %v", phiSetup.Scalars[105])
	}
	for i := 0; i < MaxDisplaySlots; i++ {
		if phiSetup.DispCIDs[i] != CardIDUnknown {
			t.Fatalf("FrameSetupKeep disp_cids[%d]=%d, MUST be 0 (E_unknown_draw)", i, phiSetup.DispCIDs[i])
		}
		if phiSetup.DispWeights[i] != 1.0 && phiSetup.DispWeights[i] != 0.4 {
			t.Fatalf("FrameSetupKeep disp_weights[%d]=%v, expected 1.0 or 0.4", i, phiSetup.DispWeights[i])
		}
	}

	// 3. Unknown blind-draw card in me.Hand (!knownCards) MUST map to cid=0 and increment unknown_draw_count.
	m2Blind := game.Clone(m2)
	m2Blind.Players[0].Hand = append(m2Blind.Players[0].Hand, "501") // NOT in known2!
	phiBlind := ExtractPhiV2(m2Blind, 0, PhiV2Options{FrameType: FrameActiveTurn, KnownCards: known2})
	if phiBlind.Scalars[14] != 1.0 || phiBlind.Scalars[15] != 0.0 {
		t.Fatalf("FrameActiveTurn flags wrong: [%v,%v]", phiBlind.Scalars[14], phiBlind.Scalars[15])
	}
	if phiBlind.UnknownDrawCount != 1 || math.Abs(float64(phiBlind.Scalars[32])-0.2) > 1e-5 {
		t.Fatalf("unknown blind draw not routed to cid=0: cnt=%d scalar32=%v", phiBlind.UnknownDrawCount, phiBlind.Scalars[32])
	}
	foundUnknownSlot := false
	for _, cid := range phiBlind.HandCIDs {
		if cid == CardIDUnknown {
			foundUnknownSlot = true
		}
		if cid == CanonicalCardID("501") {
			t.Fatalf("LEAK: unknown hand card #501 appeared in HandCIDs!")
		}
	}
	if !foundUnknownSlot {
		t.Fatalf("expected CardIDUnknown (0) slot in HandCIDs for blind draw")
	}

	// 4. 4P state: verify opp_extra [112..119] is populated and all 120 scalars are finite within [-4, 4].
	s4 := newTestMarineState(t, 4, "marine", "base", true)
	s4.Phase = "playing"
	s4.Players[0].Appeal = 20
	s4.Players[1].Appeal = 35
	s4.Players[2].Appeal = 28
	s4.Players[3].Appeal = 15
	m4, known4, err := game.StableObservationModelFast(s4, 0)
	if err != nil {
		t.Fatalf("StableObservationModelFast 4P failed: %v", err)
	}
	phi4 := ExtractPhiV2(m4, 0, PhiV2Options{FrameType: FramePostAction, KnownCards: known4})
	if phi4.Scalars[2] != 1.0 || phi4.Scalars[5] != 1.0 || phi4.Scalars[112] != 1.0 {
		t.Fatalf("4P peaceful flags wrong: is4p=%v peaceful=%v isMP=%v", phi4.Scalars[2], phi4.Scalars[5], phi4.Scalars[112])
	}
	if math.Abs(float64(phi4.Scalars[119])-2.0/3.0) > 1e-5 {
		t.Fatalf("expected 2 opps ahead on VP (2/3), got %v", phi4.Scalars[119])
	}
	for i, v := range phi4.Scalars {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < -4.0 || v > 4.0 {
			t.Fatalf("Scalar[%d]=%v out of [-4,4] or non-finite", i, v)
		}
	}
}

// TestPhiV2D1D3ProjectSlotEncodingParity verifies that PhiV2 project slot weights and readiness
// match the frozen Phase A D1/D3 Rust exporter convention (non-player-occupied slot < 0, ensuring
// 0.0 OOD distribution shift vs D1's 663,651 training frames) and exclude player-occupied (>=0) slots.
func TestPhiV2D1D3ProjectSlotEncodingParity(t *testing.T) {
	s := newTestMarineState(t, 2, "marine", "draft", false)
	s.Phase = "playing"
	// Base project "101" (Species Diversity Marine: slots [min=5, min=4, min=3]).
	// Seat 1 occupies slot 2 (min=3), slot 0 is blocked (-2), slot 1 is open (-1).
	s.Projects = []game.Project{
		{
			Row:        "base",
			ID:         "101",
			Name:       "Species Diversity",
			Thresholds: []int{5, 4, 3},
			Rewards:    []int{5, 3, 2},
			Occupied:   []int{-2, -1, 1},
		},
	}
	s.Players[0].Available = 1
	s.Players[0].X = 5
	s.Players[0].Played = nil
	s.Players[0].Universities = []string{"animal:bird", "animal:predator", "animal:herbivore"}

	m, known, err := game.StableObservationModelFast(s, 0)
	if err != nil {
		t.Fatalf("StableObservationModelFast failed: %v", err)
	}
	phi := ExtractPhiV2(m, 0, PhiV2Options{FrameType: FramePostAction, KnownCards: known})

	// 1. proj_obj_weights[0] = 2/3 (slots 0,1 non-player-occupied; slot 2 occupied by seat 1).
	wantW := float32(2.0 / 3.0)
	if math.Abs(float64(phi.ProjObjWeights[0]-wantW)) > 1e-5 {
		t.Fatalf("ProjObjWeights[0]=%v, want 2/3=%v", phi.ProjObjWeights[0], wantW)
	}
	// 2. [93] can_support_any_proj == 0.0 (only player-occupied slot 2 had min=3 <= mv=3; slots 0,1 need 5,4).
	if phi.Scalars[93] != 0.0 {
		t.Fatalf("Scalars[93] can_support_any_proj=%v, want 0.0", phi.Scalars[93])
	}
	// 3. [94] max_open_proj_readiness == 3/4 = 0.75 (from slot 1 [min=4], ignoring player-occupied slot 2).
	if math.Abs(float64(phi.Scalars[94]-0.75)) > 1e-5 {
		t.Fatalf("Scalars[94] max_open_proj_readiness=%v, want 0.75", phi.Scalars[94])
	}

	// Reverse check: fresh 2P base project [-2, -1, -1] matches D1/D3 exporter weight == 1.0 (0-OOD).
	m.Projects[0].Occupied = []int{-2, -1, -1}
	phiFresh := ExtractPhiV2(m, 0, PhiV2Options{FrameType: FramePostAction, KnownCards: known})
	if math.Abs(float64(phiFresh.ProjObjWeights[0]-1.0)) > 1e-5 || phiFresh.Scalars[93] != 1.0 || math.Abs(float64(phiFresh.Scalars[94]-1.0)) > 1e-5 {
		t.Fatalf("fresh 2P base project D1/D3 parity failed: w=%v canSupp=%v ready=%v", phiFresh.ProjObjWeights[0], phiFresh.Scalars[93], phiFresh.Scalars[94])
	}
}
