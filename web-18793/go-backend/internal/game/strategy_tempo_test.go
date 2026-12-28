package game

import (
	"reflect"
	"testing"
)

func TestStrategyTempoUsesOwnTurnsAndPublicEndDistance(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	s.Turn = 160 // Opponent actions alone must not age this player's horizon.
	p.TurnsTaken = 5
	if strategyTempo(s, p) != 0 {
		t.Fatal("global turn counter replaced own turns")
	}
	p.TurnsTaken = 50
	if strategyTempo(s, p) != 1 {
		t.Fatal("50 own turns should reach endgame horizon")
	}
	p.TurnsTaken = 5
	s.Players[1].Appeal = ConservationThreshold(s.Players[1].Conservation) - 1
	if strategyTempo(s, p) < .9 {
		t.Fatal("visible opponent finish ignored")
	}
}

func TestStrategyTempoHasNoPositiveGainValuationCliff(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Conservation = 15
	p.Appeal = 45 // Former urgency threshold at appeal+2*CP=75.
	for _, tempo := range []float64{0, .5, 1} {
		before := strategyPositionAtTempo(s, p, nil, tempo)
		p.Appeal++
		after := strategyPositionAtTempo(s, p, nil, tempo)
		if after <= before {
			t.Fatal("positive appeal lost value at old CP weight boundary")
		}
		p.Appeal--
	}
	early := strategyPositionAtTempo(s, p, nil, 0)
	late := strategyPositionAtTempo(s, p, nil, 1)
	p.Appeal += 3
	if strategyPositionAtTempo(s, p, nil, 1)-late <= strategyPositionAtTempo(s, p, nil, 0)-early {
		t.Fatal("late horizon failed to prioritize immediate track progress")
	}
}

func TestStrategySameActionOpportunityUsesOnlyKnownLegalCards(t *testing.T) {
	s := marineAnimalsScene(t, 0, 3, true, "405")
	s.Players[0].Money = 62
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", ConfirmTurn: true})
	view := s.Project(0)
	before := Clone(s)
	if strategySameActionOpportunity(s, view, 0, 2) <= 0 {
		t.Fatal("ready visible animal was not valued")
	}
	if !reflect.DeepEqual(s, before) {
		t.Fatal("lookahead mutated real state")
	}
	view.Players[0].Hand = nil
	view.Display = nil
	view.Revealed = nil
	if strategySameActionOpportunity(s, view, 0, 2) != 0 {
		t.Fatal("unknown simulated card influenced admission forecast")
	}
	s.Resolution.Input = &EffectInput{Kind: "hunter", Count: 3}
	s.Pending = []Choice{{Player: 0, Kind: "effectInput", Count: 1}}
	if strategySameActionOpportunity(s, s.Project(0), 0, 2) != 0 {
		t.Fatal("lookahead crossed hidden reveal boundary")
	}
}
