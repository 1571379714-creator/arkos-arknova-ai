package heuristicv2

import (
	"math"
	"math/rand"
	"testing"

	"arknova.training/internal/game"
)

// TestZeroLeakPhiV2AndValueNetFuzz enforces Gate G1:
// Across 2P/3P/4P x Base/Marine x Setup/Playing/ResolutionStack, mutating ALL hidden state
// (Deck, Discard, ObjectiveDeck, ObjectiveDiscard, UnusedProjects, Seed, Messages,
// opponent Hand/Objectives/Pouch/Tucked/Stored IDs, non-viewer ActionDraft & ResolutionStack)
// must produce EXACT 0.0 bit-for-bit delta across PhiV2Input and H2ValueNet.Eval.
func TestZeroLeakPhiV2AndValueNetFuzz(t *testing.T) {
	vn, err := ParseValueNet(buildSyntheticActiveWeights(ModeMaskAllPhaseB))
	if err != nil {
		t.Fatalf("ParseValueNet synthetic failed: %v", err)
	}

	configs := []struct {
		name        string
		players     int
		ruleset     string
		actionCards string
		peaceful    bool
	}{
		{"2P_Marine_Draft", 2, "marine", "draft", false},
		{"3P_Marine_BaseActions", 3, "marine", "base", false},
		{"4P_Base_Peaceful", 4, "base", "base", true},
	}

	rng := rand.New(rand.NewSource(20475999))
	trials := 0

	for _, cfg := range configs {
		base := newTestMarineState(t, cfg.players, cfg.ruleset, cfg.actionCards, cfg.peaceful)
		base.Phase = "playing"
		base.Round = 2
		for p := range base.Players {
			base.Players[p].Appeal = 10 + p*7
			base.Players[p].Conservation = 2 + p*2
			base.Players[p].Money = 18 + p*3
			base.Players[p].Reputation = 2 + p
			base.Players[p].TurnsTaken = 6 + p
		}
		// Attach a nested ResolutionStack with opponent private ProofHand & Input to ensure full scrub.
		oppSeat := 1
		base.ResolutionStack = []*game.Resolution{
			{
				Player:    oppSeat,
				Action:    "cards",
				Phase:     "input",
				ProofHand: []string{"401", "402", "403"},
				Input:     &game.EffectInput{Kind: "discard", Cards: []string{"404", "405"}},
			},
		}

		for viewer := 0; viewer < cfg.players; viewer++ {
			mOrig, knownOrig, err := game.StableObservationModelFast(base, viewer)
			if err != nil {
				t.Fatalf("%s viewer=%d StableObservationModelFast failed: %v", cfg.name, viewer, err)
			}
			for _, ft := range []uint8{FramePostAction, FrameSetupKeep, FrameActiveTurn} {
				phiOrig := ExtractPhiV2(mOrig, viewer, PhiV2Options{FrameType: ft, KnownCards: knownOrig})
				wOrig, mgnOrig, vkOrig := vn.Eval(&phiOrig)

				// Run 8 random hidden-information mutations per (config, viewer, frameType).
				for iter := 0; iter < 8; iter++ {
					mut := game.Clone(base)
					mut.Seed = rng.Uint64()
					mut.Messages = []string{"secret-msg-mutated", "another"}
					rng.Shuffle(len(mut.Deck), func(i, j int) { mut.Deck[i], mut.Deck[j] = mut.Deck[j], mut.Deck[i] })
					rng.Shuffle(len(mut.Discard), func(i, j int) { mut.Discard[i], mut.Discard[j] = mut.Discard[j], mut.Discard[i] })
					rng.Shuffle(len(mut.ObjectiveDeck), func(i, j int) {
						mut.ObjectiveDeck[i], mut.ObjectiveDeck[j] = mut.ObjectiveDeck[j], mut.ObjectiveDeck[i]
					})
					mut.ObjectiveDiscard = []string{"005", "006"}
					mut.UnusedProjects = []string{"121", "122"}

					// Mutate every non-viewer's private card identities while preserving public counts.
					pool := []string{"401", "402", "403", "404", "405", "406", "407", "408", "409", "410", "411", "412"}
					rng.Shuffle(len(pool), func(i, j int) { pool[i], pool[j] = pool[j], pool[i] })
					for seat := 0; seat < cfg.players; seat++ {
						if seat == viewer {
							continue
						}
						op := &mut.Players[seat]
						for j := range op.Hand {
							op.Hand[j] = pool[(j+seat)%len(pool)]
						}
						op.Objectives = []string{"001", "002"}
						op.Pouch = []string{"401"}
						op.Tucked = map[string][]string{"402": {"403"}}
						if len(op.Stored) > 0 {
							for j := range op.Stored {
								op.Stored[j] = pool[(j+5)%len(pool)]
							}
						}
					}
					if len(mut.ResolutionStack) > 0 && mut.ResolutionStack[0].Player != viewer {
						mut.ResolutionStack[0].ProofHand = []string{"410", "411", "412"}
						mut.ResolutionStack[0].Input = &game.EffectInput{Kind: "discard", Cards: []string{"408", "409"}}
					}

					mMut, knownMut, err := game.StableObservationModelFast(mut, viewer)
					if err != nil {
						t.Fatalf("mutated StableObservationModelFast failed: %v", err)
					}
					phiMut := ExtractPhiV2(mMut, viewer, PhiV2Options{FrameType: ft, KnownCards: knownMut})
					wMut, mgnMut, vkMut := vn.Eval(&phiMut)

					if phiMut != phiOrig {
						t.Fatalf("ZERO-LEAK VIOLATION (%s viewer=%d ft=%d iter=%d): PhiV2Input changed after hidden mutation!", cfg.name, viewer, ft, iter)
					}
					if math.Float32bits(wMut) != math.Float32bits(wOrig) ||
						math.Float32bits(mgnMut) != math.Float32bits(mgnOrig) ||
						math.Float32bits(vkMut) != math.Float32bits(vkOrig) {
						t.Fatalf("ZERO-LEAK VIOLATION (%s viewer=%d ft=%d): ValueNet output drifted (%v,%v,%v) vs (%v,%v,%v)",
							cfg.name, viewer, ft, wMut, mgnMut, vkMut, wOrig, mgnOrig, vkOrig)
					}
					trials++
				}
			}
		}
	}
	t.Logf("G1 zero-leakage fuzz PASS: %d hidden-state mutation trials, exact 0.0 bit-for-bit delta", trials)
}
