package game

import (
	"encoding/json"
	"os"
	"reflect"
	"testing"
)

func TestStableVisibleInformationAndPurity(t *testing.T) {
	testStrategyVisibleInformationAndPurity(t, StableStrategyAdvice, EvaluateStableStrategyCommand)
}

func TestStableMatchesHWithoutAdditionalControlContext(t *testing.T) {
	for _, s := range []*State{speedScene(t), mapped(t, "0")} {
		who := DecisionPlayer(s)
		a, e := StableStrategyAdvice(s, who, 12)
		if e != nil {
			t.Fatal(e)
		}
		b, e := StrategyAdvice(s, who, 12)
		if e != nil || !reflect.DeepEqual(a.Recommendations, b.Recommendations) {
			t.Fatal("unintended H retuning", e)
		}
	}
}

func TestStablePublicControlContextAndCloneIsolation(t *testing.T) {
	s := mapped(t, "0")
	s.VenomRemovedOwn, s.VenomSettled = true, true
	s.ResolutionStack = []*Resolution{{Player: 0, Action: "repeat", Phase: "repeat", RepeatAction: "animals", Power: 5, Remaining: 1}}
	before, _ := json.Marshal(s)
	m, _, err := stableStrategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !m.VenomRemovedOwn || !m.VenomSettled || len(m.ResolutionStack) != 1 || m.ResolutionStack[0].RepeatAction != "animals" {
		t.Fatal("public whole-turn flags or continuation lost")
	}
	m.ResolutionStack[0].Remaining = 999
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("model aliases source context")
	}
	if m.Seed != 1 || reflect.DeepEqual(m.Deck, s.Deck) || len(m.Players[1].Objectives) != 0 {
		t.Fatal("real hidden state copied into strategy")
	}
}

func TestStableAllPlayerSeatsAndHiddenIdentityInvariance(t *testing.T) {
	for count := 2; count <= 4; count++ {
		names := make([]string, count)
		maps := make([]string, count)
		for i := range names {
			names[i] = "bot"
			maps[i] = "0"
		}
		s, e := NewConfigured(names, 77330+uint64(count), GameOptions{PlayMode: "early-access", Ruleset: "marine", ActionCards: "base", Maps: maps, AllowDuplicateMaps: true})
		if e != nil {
			t.Fatal(e)
		}
		for who := 0; who < count; who++ {
			s.Active = who
			s.Phase = "playing"
			s.Pending = nil
			s.Resolution = nil
			a, e := StableStrategyAdvice(s, who, 3)
			if e != nil {
				t.Fatal(count, who, e)
			}
			h := Clone(s)
			h.Seed ^= 987654321
			for i, j := 0, len(h.Deck)-1; i < j; i, j = i+1, j-1 {
				h.Deck[i], h.Deck[j] = h.Deck[j], h.Deck[i]
			}
			for i := range h.Players {
				if i != who {
					for j := range h.Players[i].Hand {
						h.Players[i].Hand[j] = "405"
					}
					for j := range h.Players[i].Objectives {
						h.Players[i].Objectives[j] = "003"
					}
				}
			}
			b, e := StableStrategyAdvice(h, who, 3)
			if e != nil || !reflect.DeepEqual(a.Recommendations, b.Recommendations) {
				t.Fatal("hidden identities changed a multiplayer decision", count, who, e)
			}
			for _, r := range a.Recommendations {
				if _, e := Apply(s, r.Command); e != nil {
					t.Fatal(count, who, e)
				}
			}
		}
	}
}

func TestStableMandatoryPerceptionAndTakeInRange(t *testing.T) {
	s := effectState(t)
	s.Players[0].Hand = []string{"201"}
	s.Deck = []string{"401", "405", "417", "422"}
	if e := s.executeEffect(RuntimeEffect{Source: "503", Op: "perception_4"}); e != nil {
		t.Fatal(e)
	}
	a, e := StableStrategyAdvice(s, 0, 12)
	if e != nil {
		t.Fatal(e)
	}
	for _, r := range a.Recommendations {
		if len(r.Command.Cards) != 2 {
			t.Fatal("perception exact count missing", r.Command)
		}
		if _, e := Apply(s, r.Command); e != nil {
			t.Fatal(e)
		}
	}
	s = effectState(t)
	s.Resolution = &Resolution{Player: 0, Action: "track_bonus", Phase: "after", Closed: true}
	s.input("takeInRange", "draw_cards_3", 1, nil)
	a, e = StableStrategyAdvice(s, 0, 12)
	if e != nil {
		t.Fatal(e)
	}
	for _, r := range a.Recommendations {
		if r.Command.Choice == "skip" {
			t.Fatal("mandatory draw skipped")
		}
		if _, e := Apply(s, r.Command); e != nil {
			t.Fatal(e)
		}
	}
}

func TestStableNestedAnimalDrawRestrictionUsesRealParent(t *testing.T) {
	s := animalDrawContractFixture(t)
	s.ResolutionStack = []*Resolution{s.Resolution}
	s.Resolution = &Resolution{Player: 0, Action: "track_bonus", Input: &EffectInput{Kind: "takeInRange", Source: "draw_cards_3", Count: 1}}
	s.Pending = []Choice{{Player: 0, Kind: "effectInput"}}
	s.Players[0].Hand = []string{"401"}
	s.Players[0].Money = 0
	a, e := StableStrategyAdvice(s, 0, 12)
	if e == nil || len(a.Recommendations) != 0 {
		t.Fatal("must refuse unknown draw without an affordable known witness")
	}
	s.Players[0].Money = 50
	a, e = StableStrategyAdvice(s, 0, 12)
	if e != nil {
		t.Fatal("legal nested continuation lost", e)
	}
	for _, r := range a.Recommendations {
		if _, e := Apply(s, r.Command); e != nil {
			t.Fatalf("parent restriction lost: %+v: %v", r.Command, e)
		}
	}
}

func TestStableSharkActualSnapshot(t *testing.T) {
	b, e := os.ReadFile("testdata/strategy_shark_stall.json")
	if e != nil {
		t.Fatal(e)
	}
	var s State
	if e = json.Unmarshal(b, &s); e != nil {
		t.Fatal(e)
	}
	a, e := StableStrategyAdvice(&s, 0, 1)
	if e != nil {
		t.Fatal(e)
	}
	if !reflect.DeepEqual(a.Recommendations[0].Command.Cards, []string{"526", "535"}) {
		t.Fatal("exact shark targets lost")
	}
	if _, e = Apply(&s, a.Recommendations[0].Command); e != nil {
		t.Fatal(e)
	}
}

func TestStableVenomRepairIsExplicitAndDoesNotMutate(t *testing.T) {
	s := mapped(t, "0")
	s.Resolution = &Resolution{Player: 0, Action: "venom_repair", Input: &EffectInput{Kind: "venomRepair"}}
	before, _ := json.Marshal(s)
	a, e := StableStrategyAdvice(s, 0, 12)
	if e != nil || !a.NeedsUndo || len(a.Recommendations) != 0 {
		t.Fatal("must request server-authorized venom revision", a, e)
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("advice performed rollback")
	}
}

func TestStableInvalidActorsFailWithoutPanic(t *testing.T) {
	s := mapped(t, "0")
	for _, x := range []struct {
		s   *State
		who int
	}{{nil, 0}, {s, -1}, {s, 99}, {s, 1}} {
		if _, e := StableStrategyAdvice(x.s, x.who, 1); e == nil {
			t.Fatal("invalid actor accepted")
		}
	}
}

// Diagnostic scoring must use the same draft path as advice; the visible model
// deliberately does not reconstruct private draft packets as a full State.
func TestStableDraftDiagnosticMatchesAdvice(t *testing.T) {
	s := draftScene(t, 2, 202610249999)
	for steps := 0; s.ActionDraft != nil && steps < 100; steps++ {
		who := DecisionPlayer(s)
		a, e := StableStrategyAdvice(s, who, 12)
		if e != nil || len(a.Recommendations) == 0 {
			t.Fatal(e)
		}
		for _, r := range a.Recommendations {
			got, e := EvaluateStableStrategyCommand(s, who, r.Command)
			if e != nil || !reflect.DeepEqual(got, r) {
				t.Fatal("draft diagnostic differs", e, got, r)
			}
		}
		s, e = Apply(s, a.Recommendations[0].Command)
		if e != nil {
			t.Fatal(e)
		}
	}
	if s.ActionDraft != nil {
		t.Fatal("draft did not finish")
	}
}
