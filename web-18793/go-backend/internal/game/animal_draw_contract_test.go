package game

import (
	"encoding/json"
	"testing"
)

func animalDrawContractFixture(t *testing.T) *State {
	s := actionFixture(t)
	s.Ruleset = "base"
	s.Options.ActionCards = "base"
	setAction(&s.Players[0], "animals", 5, true)
	s.Players[0].Reputation = 10
	s.Resolution = &Resolution{Player: 0, Action: "animals", Power: 5, Upgraded: true, Remaining: 2, Phase: "main"}
	s.Pending = []Choice{{Player: 0, Kind: "reputationDraw", Count: 6}}
	s.Display = nil
	return s
}

func TestAnimalDrawContractNoGamblingOrHiddenDeckProbe(t *testing.T) {
	for _, deck := range [][]string{{"401"}, {"499"}} {
		s := animalDrawContractFixture(t)
		s.Players[0].Hand = nil
		s.Deck = deck
		before, _ := json.Marshal(s)
		if _, ok := s.KnownAnimalWitness(0); ok {
			t.Fatal("witness depended on unknown deck")
		}
		if _, e := Apply(s, Command{Kind: "choice", Player: 0, Choice: "deck"}); e == nil {
			t.Fatal("blind draw allowed without known animal")
		}
		after, _ := json.Marshal(s)
		if string(before) != string(after) {
			t.Fatal("rejected draw changed state or RNG")
		}
	}
}

func TestAnimalDrawContractWitnessDoesNotBindOrPlay(t *testing.T) {
	s := animalDrawContractFixture(t)
	s.Deck = []string{"417"}
	s.Players[0].Hand = []string{"401"}
	before, _ := json.Marshal(s)
	witness, ok := s.KnownAnimalWitness(0)
	if !ok {
		t.Fatal("known playable animal not found")
	}
	if witness.Cards[0] != "401" {
		t.Fatal(witness)
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("query spent money/played/locked card")
	}
	next, e := Apply(s, Command{Kind: "choice", Player: 0, Choice: "deck"})
	if e != nil {
		t.Fatal(e)
	}
	if len(next.Players[0].Played) != 0 || !contains(next.Players[0].Hand, "401") || !contains(next.Players[0].Hand, "417") {
		t.Fatal("witness executed automatically")
	}
	// The player can explicitly choose the newly revealed card instead of 401.
	played, e := Apply(next, Command{Kind: "choice", Player: 0, Cards: []string{"417"}, Enclosures: []int{2}})
	if e != nil {
		t.Fatal("new revealed legal alternative was locked out", e)
	}
	if !contains(played.Players[0].Played, "417") {
		t.Fatal("alternative not executed")
	}
}

func TestAnimalDrawContractPublicRewardCanUnlockAdmission(t *testing.T) {
	s := animalDrawContractFixture(t)
	s.Players[0].Hand = nil
	s.Players[0].Money = 0
	s.Display = []string{"401"}
	// Find the exact hand admission cost using the existing valuation reducer.
	d, e := s.definition("401")
	if e != nil {
		t.Fatal(e)
	}
	value, e := s.animalAdmissionValue(&s.Players[0], d, s.Resolution, -1)
	if e != nil {
		t.Fatal(e)
	}
	s.Players[0].Money = value.Current
	if _, ok := s.KnownAnimalWitness(0); ok {
		t.Fatal("fixture should not afford display surcharge")
	}
	next, e := Apply(s, Command{Kind: "choice", Player: 0, Slots: []int{0}})
	if e != nil {
		t.Fatal("public card reward was incorrectly blocked", e)
	}
	if _, ok := next.KnownAnimalWitness(0); !ok {
		t.Fatal("taking known display card did not unlock hand admission")
	}
}

func TestAnimalDrawContractRechecksSpentResourcesAndNestedFrame(t *testing.T) {
	s := animalDrawContractFixture(t)
	s.ResolutionStack = []*Resolution{s.Resolution}
	s.Resolution = &Resolution{Player: 0, Action: "track_bonus", Input: &EffectInput{Kind: "takeInRange", Source: "draw_cards_3", Count: 1}}
	s.Pending = []Choice{{Player: 0, Kind: "effectInput"}}
	if _, ok := s.KnownAnimalWitness(0); !ok {
		t.Fatal("nested frame lost animal obligation")
	}
	s.Players[0].Money = 0
	if _, ok := s.KnownAnimalWitness(0); ok {
		t.Fatal("stale witness ignored spent funds")
	}
	if _, e := Apply(s, Command{Kind: "choice", Player: 0, Choice: "deck"}); e == nil {
		t.Fatal("nested bonus bypassed draw restriction")
	}
}
