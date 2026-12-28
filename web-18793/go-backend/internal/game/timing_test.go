package game

import "testing"

func TestFinalTriggerOnlyAtOwnTurnOrBreak(t *testing.T) {
	s := ready(t, 2, 27)
	s.Players[1].Appeal = 76
	s.Players[1].Conservation = 16
	next, e := Apply(s, Command{Kind: "action", Player: 0, Action: "build", Mode: "x"})
	if e != nil {
		t.Fatal(e)
	}
	if next.FinalTriggered {
		t.Fatal("inactive player's crossed tracks incorrectly triggered during opponent turn")
	}
	next, e = Apply(next, Command{Kind: "action", Player: 1, Action: "build", Mode: "x"})
	if e != nil || !next.FinalTriggered || next.FinalLeft != 1 {
		t.Fatal("own turn crossing should leave one opponent turn", e)
	}
}
func TestBreakDoesNotResetAlreadyTriggeredFinalRound(t *testing.T) {
	s := ready(t, 2, 28)
	for i := range s.Players {
		s.Players[i].Hand = []string{}
	}
	s.Players[0].Appeal = 76
	s.Players[0].Conservation = 16
	s.Break = s.BreakLimit
	next, e := Apply(s, Command{Kind: "action", Player: 0, Action: "build", Mode: "x"})
	if e != nil {
		t.Fatal(e)
	}
	if !next.FinalTriggered || next.FinalLeft != 1 || next.Round != 2 {
		t.Fatal("turn crossing then break must leave only other players' final turns")
	}
}
func TestBreakFirstCrossingGivesEveryPlayerOneFinalTurn(t *testing.T) {
	s := ready(t, 2, 29)
	for i := range s.Players {
		s.Players[i].Hand = []string{}
	}
	s.Players[1].Appeal = 76
	s.Players[1].Conservation = 16
	s.Break = s.BreakLimit
	next, e := Apply(s, Command{Kind: "action", Player: 0, Action: "build", Mode: "x"})
	if e != nil {
		t.Fatal(e)
	}
	if !next.FinalTriggered || next.FinalLeft != 2 {
		t.Fatal("first detection in break must give all players a last turn")
	}
	for _, p := range []int{1, 0} {
		next, e = Apply(next, Command{Kind: "action", Player: p, Action: "cards", Mode: "x"})
		if e != nil {
			t.Fatal(e)
		}
	}
	next = finishObjectiveChoices(t, next)
	if next.Phase != "ended" {
		t.Fatal("final round count incorrect")
	}
}
func TestBGAScoreUsesTrackConversionRatherThanThreeTimesCP(t *testing.T) {
	for _, p := range []struct{ appeal, cp, expected int }{{0, 0, -14}, {76, 16, 100}, {32, 2, 22}, {75, 16, 99}, {77, 16, 101}} {
		if got := BGAScore(p.appeal, p.cp); got != p.expected {
			t.Fatalf("appeal=%d cp=%d: got %d expected %d", p.appeal, p.cp, got, p.expected)
		}
	}
}
func TestMarineZeroCapacityAnimalsStillRequireEligibleAquarium(t *testing.T) {
	full := []Aquarium{{ID: "small", Capacity: 2, Used: 2, WaterNeighbors: 1, RockNeighbors: 0}}
	if e := AquariumAllocation(AquariumAnimal{Capacity: 0}, full, map[string]int{"small": 0}); e != nil {
		t.Fatal("532 can use a full tank without tokens", e)
	}
	if e := AquariumAllocation(AquariumAnimal{Capacity: 0, Rock: 1}, full, map[string]int{"small": 0}); e == nil {
		t.Fatal("547 must still meet rock requirement")
	}
	if e := AquariumAllocation(AquariumAnimal{Capacity: 0}, nil, map[string]int{}); e == nil {
		t.Fatal("zero capacity is not permission to omit an aquarium")
	}
	full[0].RockNeighbors = 1
	if e := AquariumAllocation(AquariumAnimal{Capacity: 0, Rock: 1}, full, map[string]int{"small": 0}); e != nil {
		t.Fatal(e)
	}
}
