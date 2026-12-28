package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestStrategyFinalValueMatchesFinalReducerAndDoesNotDoubleCount(t *testing.T) {
	s := sponsorScene(t)
	s.Exercise = ""
	s.ObjectivesChosen = true
	p := &s.Players[0]
	p.Appeal, p.Conservation = 62, 15
	p.Reputation, p.X = 9, 4
	p.Universities = []string{"hand", "science", "reputation"}
	p.Played = []string{"201", "209", "220", "274", "401", "407", "417"}
	p.Objectives = []string{"001"}
	s.Players[1].Appeal = 80
	s.Players[1].Objectives = nil
	known := map[string]bool{"001": true}
	before, _ := json.Marshal(s)
	projection := strategyFinalValue(s, p, known)
	finished := Clone(s)
	if err := finished.finish(); err != nil {
		t.Fatal(err)
	}
	if finished.Phase != "ended" || projection != float64(finished.Players[0].Score) {
		t.Fatalf("visible final projection %.1f disagrees with real final score %d", projection, finished.Players[0].Score)
	}
	if actual := strategyFinalValue(finished, &finished.Players[0], known); actual != projection {
		t.Fatalf("ended state double counted already settled final rewards: %.1f vs %.1f", actual, projection)
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("final projection mutated authoritative state")
	}
}

func TestStrategyFinalValueDiscardsExactlyOneInitialObjective(t *testing.T) {
	s := scoreFixture()
	s.Phase = "playing"
	p := &s.Players[0]
	p.Played = []string{"401", "407", "417"}
	p.Universities = []string{"science", "science", "science"}
	p.Reputation = 9
	p.Objectives = []string{"001", "003", "007"}
	known := map[string]bool{"001": true, "003": true, "007": true}
	best := -1000.0
	for _, discard := range p.Objectives {
		candidate := Clone(s)
		candidate.ObjectivesChosen = true
		candidate.Players[0].Objectives = remove(candidate.Players[0].Objectives, discard)
		best = max(best, strategyFinalValue(candidate, &candidate.Players[0], known))
	}
	if got := strategyFinalValue(s, p, known); got != best {
		t.Fatalf("must keep every additional objective after one discard: got %.1f want %.1f", got, best)
	}
	s.ObjectivesChosen = true
	all := strategyFinalValue(s, p, known)
	if all <= best {
		t.Fatal("fixture must distinguish already chosen additional objectives")
	}
	s.Pending = []Choice{{Player: 0, Kind: "objective", Count: 1}}
	if got := strategyFinalValue(s, p, known); got != best {
		t.Fatalf("queued objective choice still requires exactly one discard: got %.1f want %.1f", got, best)
	}
}

func TestStrategyFinalValueSponsorScoringChangesWithItsActualMetric(t *testing.T) {
	s := sponsorScene(t)
	s.ObjectivesChosen = true
	s.Players[0].Objectives = nil
	s.Players[0].Played = []string{"214"}
	low := strategyFinalValue(s, &s.Players[0], nil)
	s.Players[0].X = 4
	high := strategyFinalValue(s, &s.Players[0], nil)
	if high-low != 4 {
		t.Fatalf("four X must count actual sponsor final 4 appeal, got %.1f", high-low)
	}
	without := Clone(s)
	without.Players[0].Played = nil
	without.Players[0].Money, without.Players[0].Income = 200, 100
	without.Players[0].Hand = []string{"401", "402", "403"}
	if value := strategyFinalValue(without, &without.Players[0], nil); value != low {
		t.Fatal("unscored idle resources received intrinsic terminal value")
	}
}

func TestStrategyModelRetainsChosenFlagForAdditionalFinalObjectives(t *testing.T) {
	s := sponsorScene(t)
	s.ObjectivesChosen = true
	s.Players[0].Objectives = []string{"001", "007"}
	s.Players[0].Reputation = 9
	s.Players[0].Played = []string{"401", "407", "417"}
	s.Players[1].Objectives = nil
	m, v, err := strategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !m.ObjectivesChosen {
		t.Fatal("additional objectives incorrectly reopened the initial discard rule")
	}
	known := strategyKnown(m, v, 0)
	if expected, actual := strategyFinalValue(s, &s.Players[0], known), strategyFinalValue(m, &m.Players[0], known); expected != actual {
		t.Fatalf("visible model discarded an additional final objective: %.1f vs %.1f", expected, actual)
	}
}

func terminalRecommendation(t *testing.T, s *State, c Command) StrategyRecommendation {
	t.Helper()
	m, v, err := strategyModel(s, c.Player)
	if err != nil {
		t.Fatal(err)
	}
	r, err := strategyEvaluateTerminal(m, v, c, BaselineStrategyPolicy())
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestStrategyTerminalAnimalBeatsIdleLastTurn(t *testing.T) {
	s := marineAnimalsScene(t, 0, 2, false, "405")
	s.Exercise = ""
	s.FinalTriggered, s.ObjectivesChosen = true, true
	s.FinalTriggerTurn, s.Turn, s.FinalLeft = 0, 1, 1
	s.Players[0].Money = 62
	s.Players[0].Objectives = nil
	s.Players[1].Objectives = nil
	play := Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"405"}, Enclosures: []int{s.Players[0].Enclosures[0].ID}, ConfirmTurn: true}
	paid := terminalRecommendation(t, s, play)
	if paid.Score != 3 {
		t.Fatalf("animal's printed final appeal should settle through optional clever: %+v", paid)
	}
	for _, idle := range []Command{
		{Kind: "action", Player: 0, Action: "sponsors", Mode: "money", ConfirmTurn: true},
		{Kind: "action", Player: 0, Action: "cards", Mode: "x", ConfirmTurn: true},
		{Kind: "action", Player: 0, Action: "cards", Mode: "draw", ConfirmTurn: true},
	} {
		r := terminalRecommendation(t, s, idle)
		if r.Score >= paid.Score || r.Score != 0 {
			t.Fatalf("idle final action received score value: %+v vs %+v", r, paid)
		}
	}
}

func TestStrategyTerminalUsesPublicSponsorFinalRewardAndHiddenInformationIsInvariant(t *testing.T) {
	s := sponsorScene(t, "209")
	s.Exercise = ""
	s.FinalTriggered, s.ObjectivesChosen = true, true
	s.FinalTriggerTurn, s.Turn, s.FinalLeft = 0, 1, 1
	s.Players[0].Reputation = 9
	s.Players[0].Universities = []string{"hand", "science", "reputation"}
	s.Players[0].Objectives = nil
	s.Players[1].Objectives = nil
	setAction(&s.Players[0], "sponsors", 5, true)
	c := Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"209"}, ConfirmTurn: true}
	a := terminalRecommendation(t, s, c)
	if a.Score < 2 {
		t.Fatalf("played sponsor's actual final conservation missing: %+v", a)
	}
	hidden := Clone(s)
	hidden.Seed = 9384
	hidden.Deck = []string{"530", "201", "279"}
	hidden.Players[1].Hand = []string{"401", "402", "403"}
	hidden.Players[1].Objectives = []string{"001", "003"}
	b := terminalRecommendation(t, hidden, c)
	if !reflect.DeepEqual(a, b) {
		t.Fatalf("opponent hidden identities altered terminal estimate: %+v / %+v", a, b)
	}
}
