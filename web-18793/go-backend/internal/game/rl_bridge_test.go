//go:build rlbridge

package game

import (
	"encoding/json"
	"testing"
)

func rlFixture(t *testing.T) *State {
	t.Helper()
	s, e := NewConfigured([]string{"a", "b"}, 190140001, GameOptions{Ruleset: "base", ActionCards: "base", MapMode: "chosen", Maps: []string{"0", "0"}, AllowDuplicateMaps: true})
	if e != nil {
		t.Fatal(e)
	}
	return s
}
func TestRLHiddenStateInvariance(t *testing.T) {
	s := rlFixture(t)
	d, e := RLObserve(s)
	if e != nil {
		t.Fatal(e)
	}
	other := Clone(s)
	other.Seed = 987654321
	for i, j := 0, len(other.Deck)-1; i < j; i, j = i+1, j-1 {
		other.Deck[i], other.Deck[j] = other.Deck[j], other.Deck[i]
	}
	other.Players[1-d.Player].Hand = []string{"401", "402", "403", "404", "405", "406", "407", "408"}
	other.Players[1-d.Player].Objectives = []string{"001", "002"}
	x, e := RLObserve(other)
	if e != nil {
		t.Fatal(e)
	}
	a, _ := json.Marshal(d)
	b, _ := json.Marshal(x)
	if string(a) != string(b) {
		t.Fatal("hidden state changed actor decision")
	}
}
func TestRLCandidatesActuallyLegalAndNoMutation(t *testing.T) {
	s := rlFixture(t)
	before, _ := json.Marshal(s)
	d, e := RLObserve(s)
	if e != nil {
		t.Fatal(e)
	}
	if len(d.Candidates) != 70 {
		t.Fatalf("8 choose 4 should enumerate 70, got %d", len(d.Candidates))
	}
	for _, c := range d.Candidates {
		if _, err := Apply(s, c); err != nil {
			t.Fatal(err)
		}
	}
	after, _ := json.Marshal(s)
	if string(after) != string(before) {
		t.Fatal("enumeration mutated engine")
	}
}
func TestRLPlacementsNotHeuristicShortlist(t *testing.T) {
	s := rlFixture(t)
	p := &s.Players[0]
	all := rlPlacementsUncached(p, BuildingShape("enclosure", 1), false, 1)
	if len(all) <= 5 {
		t.Fatalf("expected more than old shortlist, got %d", len(all))
	}
	limited := strategyPlacements(p, BuildingShape("enclosure", 1), false, 5)
	if len(limited) >= len(all) {
		t.Fatal("test needs geometry larger than shortlist")
	}
}

func TestRLBoostedAnimalsIIReputationWindow(t *testing.T) {
	s := actionFixture(t)
	setAction(&s.Players[0], "animals", 4, true)
	s.Players[0].X = 1
	c := Command{Kind: "action", Player: 0, Action: "animals", Boost: 1, ConfirmTurn: true}
	next, err := Apply(s, c)
	if err != nil {
		t.Fatal(err)
	}
	if next.Resolution.Input.Kind != "animalReputation" {
		t.Fatal("missing pre-admission window")
	}
	for _, got := range rlRoot(s, &s.Players[0]) {
		if got.Action == "animals" && got.Boost == 1 && len(got.Cards) == 0 {
			return
		}
	}
	t.Fatal("boost crossing strength 5 was omitted")
}

func TestRLAnimalPrefixCannotOfferKnownDeadEnd(t *testing.T) {
	s := actionFixture(t)
	s.Ruleset = "base"
	s.Options.ActionCards = "base"
	setAction(&s.Players[0], "animals", 5, true)
	s.Players[0].Hand = nil
	s.Players[0].Reputation = 0
	s.Display = nil
	d, e := RLObserve(s)
	if e != nil {
		t.Fatal(e)
	}
	for _, c := range d.Candidates {
		if c.Action == "animals" && c.Mode != "x" {
			t.Fatal("no-animal opening exposed a known dead end", c)
		}
	}
	// Keep the exact underlying failure as evidence; do not invent a finish.
	next, e := Apply(s, Command{Kind: "action", Action: "animals"})
	if e != nil {
		t.Fatal(e)
	}
	next, e = Apply(next, Command{Kind: "choice", Choice: "skip"})
	if e != nil {
		t.Fatal(e)
	}
	if _, e = Apply(next, Command{Kind: "choice", Choice: "finish"}); e == nil {
		t.Fatal("rule must require first animal")
	}
}

func TestRLAnimalPrefixPreservesRewardAndOrdinaryAdmission(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := actionFixture(t)
		s.Ruleset = "base"
		s.Options.ActionCards = "base"
		setAction(&s.Players[0], "animals", 4, up)
		s.Players[0].X = 1
		s.Players[0].Reputation = 4
		d, e := RLObserve(s)
		if e != nil {
			t.Fatal(e)
		}
		found := false
		for _, c := range d.Candidates {
			if c.Action == "animals" && c.Mode != "x" && c.Boost == 1 {
				found = true
			}
		}
		if !found {
			t.Fatal("ordinary/boosted playable action filtered", up)
		}
		if up {
			next, e := Apply(s, Command{Kind: "action", Action: "animals", Boost: 1})
			if e != nil {
				t.Fatal(e)
			}
			d, e = RLObserve(next)
			if e != nil {
				t.Fatal(e)
			}
			choices := map[string]bool{}
			for _, c := range d.Candidates {
				choices[c.Choice] = true
			}
			if !choices["gain"] || !choices["skip"] {
				t.Fatal("pre-admission reward alternatives omitted", choices)
			}
		}
	}
}
