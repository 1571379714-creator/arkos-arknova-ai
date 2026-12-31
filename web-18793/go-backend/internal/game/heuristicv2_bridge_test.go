package game

import (
	"encoding/json"
	"math/rand"
	"reflect"
	"slices"
	"testing"
)

func TestBuildTagsFastCloneFlag(t *testing.T) {
	tags := BuildTags()
	if FastCloneEnabled() {
		if !slices.Contains(tags, "fastclone") {
			t.Fatalf("expected fastclone in BuildTags, got %v", tags)
		}
	} else {
		if len(tags) != 0 {
			t.Fatalf("expected empty BuildTags without fastclone, got %v", tags)
		}
	}
}

func TestFastCloneRawMessageParityAndIsolation(t *testing.T) {
	// Verify SponsorEffect and SponsorCondition with nil, empty, and non-empty json.RawMessage
	// match JSON clone semantics and share zero backing arrays.
	s, err := NewConfigured([]string{"甲", "乙"}, 20475001, GameOptions{
		Ruleset: "marine", ActionCards: "base", MapMode: "chosen", Maps: []string{"0", "1a"}, AllowDuplicateMaps: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	s.Phase = "playing"
	s.Pending = nil
	s.Resolution = &Resolution{
		Player: 0,
		Action: "sponsors",
		Phase:  "main",
		Groups: [][]RuntimeEffect{{
			{
				ID:     "e1",
				Source: "201",
				Op:     "sponsor_effect",
				Sponsor: &SponsorEffect{
					Op:       "gain",
					Trigger:  json.RawMessage(`"immediate"`),
					Count:    json.RawMessage(`2`),
					Resource: "appeal",
					Reveal:   nil, // nil RawMessage must normalize cleanly to JSON null
					Conditions: []SponsorCondition{
						{Op: "gte", Left: json.RawMessage(`{"var":"cp"}`), Right: 3},
						{Op: "eq", Left: nil, Right: 0},
					},
					Compute: map[string]json.RawMessage{
						"a": json.RawMessage(`{"op":"count"}`),
						"b": nil,
					},
				},
			},
		}},
	}

	raw, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	var jsonCloned State
	if err := json.Unmarshal(raw, &jsonCloned); err != nil {
		t.Fatal(err)
	}

	got := Clone(s)
	if !reflect.DeepEqual(got, &jsonCloned) {
		t.Fatalf("Clone differs from JSON roundtrip")
	}

	// Verify mutating cloned json.RawMessage bytes does not mutate source state.
	origTrigger := string(s.Resolution.Groups[0][0].Sponsor.Trigger)
	got.Resolution.Groups[0][0].Sponsor.Trigger[0] = 'X'
	if string(s.Resolution.Groups[0][0].Sponsor.Trigger) != origTrigger {
		t.Fatalf("Clone aliased Sponsor.Trigger backing array")
	}
	origCond := string(s.Resolution.Groups[0][0].Sponsor.Conditions[0].Left)
	got.Resolution.Groups[0][0].Sponsor.Conditions[0].Left[0] = 'Y'
	if string(s.Resolution.Groups[0][0].Sponsor.Conditions[0].Left) != origCond {
		t.Fatalf("Clone aliased SponsorCondition.Left backing array")
	}
	origCompute := string(s.Resolution.Groups[0][0].Sponsor.Compute["a"])
	got.Resolution.Groups[0][0].Sponsor.Compute["a"][0] = 'Z'
	if string(s.Resolution.Groups[0][0].Sponsor.Compute["a"]) != origCompute {
		t.Fatalf("Clone aliased Sponsor.Compute backing array")
	}
}

func TestStableObservationModelFastEquivalence(t *testing.T) {
	configs := []struct {
		name    string
		players []string
		options GameOptions
		seed    uint64
	}{
		{
			name:    "2P_Marine_Draft",
			players: []string{"P0", "P1"},
			options: GameOptions{Ruleset: "marine", ActionCards: "draft", MapMode: "chosen", Maps: []string{"0", "11"}, AllowDuplicateMaps: true},
			seed:    20475010,
		},
		{
			name:    "3P_Marine_BaseActions",
			players: []string{"P0", "P1", "P2"},
			options: GameOptions{Ruleset: "marine", ActionCards: "base", MapMode: "chosen", Maps: []string{"1a", "13", "14"}, AllowDuplicateMaps: true},
			seed:    20475011,
		},
		{
			name:    "4P_Base_Peaceful",
			players: []string{"P0", "P1", "P2", "P3"},
			options: GameOptions{Ruleset: "base", ActionCards: "base", Peaceful: true, MapMode: "chosen", Maps: []string{"0", "A", "2", "3"}, AllowDuplicateMaps: true},
			seed:    20475012,
		},
	}

	for _, tc := range configs {
		t.Run(tc.name, func(t *testing.T) {
			s, err := NewConfigured(tc.players, tc.seed, tc.options)
			if err != nil {
				t.Fatal(err)
			}
			// Inject venom flags, Caves stored cards, and nested ResolutionStack frame owned by opp.
			s.VenomRemovedOwn = true
			s.VenomSettled = false
			if len(s.Players) > 1 {
				s.Players[1].Stored = []string{"401", "402"}
				s.Players[1].Pouch = []string{"403"}
				s.Players[1].Tucked = map[string][]string{"404": {"405"}}
				s.ResolutionStack = []*Resolution{
					{Player: 1, Action: "animals", Phase: "main", Power: 4, ProofHand: []string{"406", "407"}, Input: &EffectInput{Kind: "hunter", Cards: []string{"408"}}},
					{Player: 0, Action: "build", Phase: "main", Power: 3, Input: &EffectInput{Kind: "freeBuilding", Cards: []string{"standard_2"}}},
				}
			}

			for viewer := range s.Players {
				mFast, known, err := StableObservationModelFast(s, viewer)
				if err != nil {
					t.Fatalf("viewer %d: %v", viewer, err)
				}
				mRef, vRef, err := stableStrategyModel(s, viewer)
				if err != nil {
					t.Fatalf("viewer %d ref: %v", viewer, err)
				}

				// Public & control-flow fields must match stableStrategyModel.
				if mFast.Phase != mRef.Phase || mFast.Turn != mRef.Turn || mFast.Active != mRef.Active ||
					mFast.Break != mRef.Break || mFast.BreakLimit != mRef.BreakLimit ||
					mFast.VenomRemovedOwn != mRef.VenomRemovedOwn || mFast.VenomSettled != mRef.VenomSettled ||
					mFast.ObjectivesChosen != mRef.ObjectivesChosen || mFast.FinalTriggerTurn != mRef.FinalTriggerTurn ||
					len(mFast.ResolutionStack) != len(mRef.ResolutionStack) ||
					len(mFast.Deck) != len(mRef.Deck) || len(mFast.Discard) != len(mRef.Discard) {
					t.Fatalf("viewer %d: core control-flow mismatch between fast and ref models", viewer)
				}
				if !reflect.DeepEqual(mFast.Display, mRef.Display) {
					t.Fatalf("viewer %d: Display mismatch: fast=%v ref=%v", viewer, mFast.Display, mRef.Display)
				}

				// Non-viewer ResolutionStack frame MUST have Input and ProofHand scrubbed.
				for idx, frame := range mFast.ResolutionStack {
					if frame.Player != viewer {
						if frame.Input != nil || len(frame.ProofHand) != 0 {
							t.Fatalf("viewer %d: frame %d leaked non-viewer Input or ProofHand", viewer, idx)
						}
					}
				}

				// ActionDraft projection must match Project(viewer).ActionDraft identically.
				if !reflect.DeepEqual(ActionDraftViewFor(mFast, viewer), vRef.ActionDraft) {
					t.Fatalf("viewer %d: ActionDraftView mismatch", viewer)
				}

				// Verify mFast.Project(viewer) matches s.Project(viewer) on handCount, storedCount, icons, display.
				vFast := mFast.Project(viewer)
				for i := range vFast.Players {
					if vFast.Players[i].HandCount != vRef.Players[i].HandCount {
						t.Fatalf("viewer %d seat %d: HandCount fast=%d ref=%d", viewer, i, vFast.Players[i].HandCount, vRef.Players[i].HandCount)
					}
					if vFast.Players[i].StoredCount != vRef.Players[i].StoredCount {
						t.Fatalf("viewer %d seat %d: StoredCount fast=%d ref=%d", viewer, i, vFast.Players[i].StoredCount, vRef.Players[i].StoredCount)
					}
					if i != viewer && mFast.Phase != "ended" {
						// Opponent hand dummies must NEVER appear in knownCards.
						for _, id := range mFast.Players[i].Hand {
							if known[id] {
								t.Fatalf("viewer %d: opponent dummy card %s leaked into knownCards", viewer, id)
							}
						}
						if len(mFast.Players[i].Objectives) != 0 || mFast.Players[i].Pouch != nil || mFast.Players[i].Tucked != nil {
							t.Fatalf("viewer %d seat %d: opponent private fields not scrubbed", viewer, i)
						}
					}
				}

				// Verify Deck dummies never appear in knownCards.
				for _, id := range mFast.Deck {
					if known[id] {
						t.Fatalf("viewer %d: deck dummy %s leaked into knownCards", viewer, id)
					}
				}
			}
		})
	}
}

func TestStableObservationModelFastZeroLeakageFuzz(t *testing.T) {
	rng := rand.New(rand.NewSource(20475099))
	for trial := 0; trial < 80; trial++ {
		nPlayers := 2 + (trial % 3) // 2P, 3P, 4P
		names := make([]string, nPlayers)
		maps := make([]string, nPlayers)
		mapPool := []string{"0", "A", "1a", "4a", "11", "13", "14", "T1"}
		for i := 0; i < nPlayers; i++ {
			names[i] = string(rune('A' + i))
			maps[i] = mapPool[(trial+i)%len(mapPool)]
		}
		ruleset := "marine"
		actionCards := "draft"
		if trial%3 == 0 {
			ruleset = "base"
			actionCards = "base"
		}
		s, err := NewConfigured(names, uint64(20475100+trial), GameOptions{
			Ruleset: ruleset, ActionCards: actionCards, MapMode: "chosen", Maps: maps, AllowDuplicateMaps: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		if trial%2 == 1 {
			// Transition into playing phase with revealed display & mixed private hands/discard.
			s.ActionDraft = nil
			s.Phase = "playing"
			s.Pending = nil
			if len(s.Deck) >= 20 {
				s.Display = slices.Clone(s.Deck[:6])
				s.Deck = s.Deck[6:]
				for i := range s.Players {
					s.Players[i].Hand = slices.Clone(s.Deck[:5])
					s.Deck = s.Deck[5:]
					if len(s.ObjectiveDeck) >= 2 {
						s.Players[i].Objectives = slices.Clone(s.ObjectiveDeck[:2])
						s.ObjectiveDeck = s.ObjectiveDeck[2:]
					}
				}
				s.Discard = slices.Clone(s.Deck[:4])
				s.Deck = s.Deck[4:]
			}
			s.ResolutionStack = []*Resolution{
				{Player: (trial + 1) % nPlayers, Action: "animals", Phase: "main", ProofHand: []string{"401", "402"}, Input: &EffectInput{Kind: "hunter", Cards: []string{"403"}}},
			}
		}

		viewer := trial % nPlayers
		baseModel, baseKnown, err := StableObservationModelFast(s, viewer)
		if err != nil {
			t.Fatalf("trial %d base: %v", trial, err)
		}

		// Perturb ALL hidden fields while keeping public lengths identical.
		p := Clone(s)
		p.Seed = rng.Uint64() + 17
		rng.Shuffle(len(p.Deck), func(i, j int) { p.Deck[i], p.Deck[j] = p.Deck[j], p.Deck[i] })
		rng.Shuffle(len(p.Discard), func(i, j int) { p.Discard[i], p.Discard[j] = p.Discard[j], p.Discard[i] })
		rng.Shuffle(len(p.ObjectiveDeck), func(i, j int) { p.ObjectiveDeck[i], p.ObjectiveDeck[j] = p.ObjectiveDeck[j], p.ObjectiveDeck[i] })
		p.UnusedProjects = []string{"101", "102", "103"}
		p.ObjectiveDiscard = []string{"001", "002"}
		if p.ActionDraft != nil {
			for i := range p.ActionDraft.Packets {
				if i != viewer {
					p.ActionDraft.Packets[i] = []string{"animals_4", "build_4", "cards_4"}
					p.ActionDraft.Kept[i] = []string{"sponsors_4"}
				}
			}
			p.ActionDraft.Pool = []string{"association_4"}
		}
		for i := range p.Players {
			if i == viewer {
				continue
			}
			for j := range p.Players[i].Hand {
				p.Players[i].Hand[j] = "999_hidden"
			}
			p.Players[i].Objectives = []string{"009", "010"}
			p.Players[i].Pouch = []string{"410", "411"}
			p.Players[i].Tucked = map[string][]string{"412": {"413"}}
			if len(p.Players[i].Stored) > 0 {
				p.Players[i].Stored[0] = "998_stored"
			}
		}
		for _, frame := range p.ResolutionStack {
			if frame.Player != viewer {
				frame.ProofHand = []string{"888_secret"}
				frame.Input = &EffectInput{Kind: "hunter", Cards: []string{"887_secret"}}
			}
		}

		pertModel, pertKnown, err := StableObservationModelFast(p, viewer)
		if err != nil {
			t.Fatalf("trial %d pert: %v", trial, err)
		}
		if !reflect.DeepEqual(baseModel, pertModel) {
			t.Fatalf("trial %d (n=%d phase=%s): StableObservationModelFast leaked hidden state perturbation!", trial, nPlayers, s.Phase)
		}
		if !reflect.DeepEqual(baseKnown, pertKnown) {
			t.Fatalf("trial %d: knownCards changed under hidden state perturbation!", trial)
		}
	}
}

// TestStableObservationModelFastMultiCardBreakAndBlindDrawDiscard verifies A-P0-2 closure:
// opponents holding handLimit+3 cards during a 2-4P Break and viewer discarding 3 freshly
// drawn blind cards MUST pass Apply without duplicate-ID errors ("手牌选择无效").
func TestStableObservationModelFastMultiCardBreakAndBlindDrawDiscard(t *testing.T) {
	for _, nPlayers := range []int{2, 3, 4} {
		names := make([]string, nPlayers)
		maps := make([]string, nPlayers)
		for i := 0; i < nPlayers; i++ {
			names[i] = string(rune('A' + i))
			maps[i] = "0"
		}
		s, err := NewConfigured(names, uint64(20475200+nPlayers), GameOptions{
			Ruleset: "marine", ActionCards: "base", MapMode: "chosen", Maps: maps, AllowDuplicateMaps: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		s.Phase = "playing"
		s.Pending = nil
		s.Display = slices.Clone(s.Deck[:6])
		s.Deck = s.Deck[6:]

		// Give EVERY player handLimit+3 (=6) cards, then trigger a break discard sequence.
		for i := range s.Players {
			s.Players[i].Hand = slices.Clone(s.Deck[:6])
			s.Deck = s.Deck[6:]
		}
		s.Break = s.BreakLimit
		s.InBreak = true
		for i := range s.Players {
			s.Pending = append(s.Pending, Choice{Player: i, Kind: "discard", Count: 3, Reason: "休息弃牌"})
		}

		// Build sandbox from viewer=0 perspective.
		m, known, err := StableObservationModelFast(s, 0)
		if err != nil {
			t.Fatal(err)
		}

		// Verify all opponent hands have 6 MUTUALLY DISTINCT dummy IDs.
		for opp := 1; opp < nPlayers; opp++ {
			seen := map[string]bool{}
			for _, id := range m.Players[opp].Hand {
				if seen[id] {
					t.Fatalf("%dP opp %d has duplicate dummy ID %s", nPlayers, opp, id)
				}
				seen[id] = true
				if known[id] {
					t.Fatalf("%dP opp %d dummy %s leaked into knownCards", nPlayers, opp, id)
				}
			}
		}

		// Settle EVERY player's 3-card Break discard through real Apply!
		cur := m
		for len(cur.Pending) > 0 && cur.Pending[0].Kind == "discard" {
			who := cur.Pending[0].Player
			cnt := cur.Pending[0].Count
			cardsToDiscard := slices.Clone(cur.Players[who].Hand[:cnt])
			next, err := Apply(cur, Command{Kind: "choice", Player: who, Cards: cardsToDiscard, ConfirmTurn: true})
			if err != nil {
				t.Fatalf("%dP Break multi-card discard failed for player %d (cnt=%d, cards=%v): %v", nPlayers, who, cnt, cardsToDiscard, err)
			}
			cur = next
		}
		if cur.InBreak {
			t.Fatalf("%dP Break failed to complete after all multi-card discards", nPlayers)
		}

		// Also verify viewer drawing 4 blind cards from dummy Deck and discarding 3 of them via Apply!
		blindState := Clone(cur)
		blindState.Pending = nil
		drawn := slices.Clone(blindState.Deck[:4])
		blindState.Deck = blindState.Deck[4:]
		blindState.Players[0].Hand = append(blindState.Players[0].Hand, drawn...)
		blindState.Pending = []Choice{{Player: 0, Kind: "discard", Count: 3, Reason: "盲抽弃牌测试"}}
		afterBlindDiscard, err := Apply(blindState, Command{Kind: "choice", Player: 0, Cards: drawn[:3], ConfirmTurn: true})
		if err != nil {
			t.Fatalf("%dP blind-draw 3-card discard failed (drawn=%v): %v", nPlayers, drawn, err)
		}
		if len(afterBlindDiscard.Players[0].Hand) != len(cur.Players[0].Hand)+1 {
			t.Fatalf("%dP unexpected hand size after blind discard: got %d want %d", nPlayers, len(afterBlindDiscard.Players[0].Hand), len(cur.Players[0].Hand)+1)
		}
	}
}

func BenchmarkStableObservationModelFastVsLegacy(b *testing.B) {
	s := speedScene(b)
	b.Run("legacy_stableStrategyModel", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, _, err := stableStrategyModel(s, 0); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("fast_StableObservationModelFast", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, _, err := StableObservationModelFast(s, 0); err != nil {
				b.Fatal(err)
			}
		}
	})
}
