package game

import (
	"encoding/json"
	"testing"
)

func TestStrategyFreeMovementValuesUnlockedVisibleAction(t *testing.T) {
	s := sponsorScene(t)
	s.Players[0].Money = 60
	s.Players[0].Available = 0
	s.Players[0].Actions = []ActionCard{{Kind: "cards"}, {Kind: "animals"}, {Kind: "build"}, {Kind: "association"}, {Kind: "sponsors"}}
	s.Resolution = &Resolution{Player: 0, Action: "cards", Phase: "after", Closed: true, Input: &EffectInput{Kind: "clever", Count: 1}}
	s.Pending = []Choice{{Player: 0, Kind: "effectInput", Count: 1}}
	original, _ := json.Marshal(s)
	skip := Command{Kind: "choice", Player: 0, Choice: "skip", ConfirmTurn: true}
	move := Command{Kind: "choice", Player: 0, Target: "sponsors", ConfirmTurn: true}
	model, v, err := strategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	next, err := Apply(model, move)
	if err != nil {
		t.Fatal(err)
	}
	gain := strategyMovementOpportunity(model, v, move, next, BaselineStrategyPolicy())
	if gain <= 0 {
		t.Fatalf("free movement still discards visible draw opportunity: %f", gain)
	}
	a, err := EvaluateStrategyCommand(s, 0, move)
	if err != nil {
		t.Fatal(err)
	}
	b, err := EvaluateStrategyCommand(s, 0, skip)
	if err != nil {
		t.Fatal(err)
	}
	if a.Score <= b.Score {
		t.Fatalf("beneficial movement %.2f should beat skip %.2f", a.Score, b.Score)
	}
	// Future-action probes must not access the real card sequence.
	hidden := Clone(s)
	for i, j := 0, len(hidden.Deck)-1; i < j; i, j = i+1, j-1 {
		hidden.Deck[i], hidden.Deck[j] = hidden.Deck[j], hidden.Deck[i]
	}
	hidden.Seed = 987123
	hidden.Players[1].Hand = []string{"401", "402", "403", "404"}
	c, err := EvaluateStrategyCommand(hidden, 0, move)
	if err != nil {
		t.Fatal(err)
	}
	if c.Score != a.Score {
		t.Fatal("movement estimate read hidden identities")
	}
	after, _ := json.Marshal(s)
	if string(original) != string(after) {
		t.Fatal("movement estimate mutated input")
	}
}

func TestStrategyFreeMovementHasNoNextOrdinaryTurnAfterFinalTrigger(t *testing.T) {
	s := sponsorScene(t)
	s.Players[0].Money = 60
	s.Players[0].Available = 0
	s.Players[0].Actions = []ActionCard{{Kind: "cards"}, {Kind: "animals"}, {Kind: "build"}, {Kind: "association"}, {Kind: "sponsors"}}
	s.Resolution = &Resolution{Player: 0, Action: "cards", Phase: "after", Closed: true, Input: &EffectInput{Kind: "clever", Count: 1}}
	s.Pending = []Choice{{Player: 0, Kind: "effectInput", Count: 1}}
	s.FinalTriggered = true
	s.FinalLeft = 1
	s.FinalTriggerTurn = 0
	s.Turn = 1
	model, v, err := strategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	move := Command{Kind: "choice", Player: 0, Target: "sponsors", ConfirmTurn: true}
	next, err := Apply(model, move)
	if err != nil {
		t.Fatal(err)
	}
	if !next.FinalTriggered {
		t.Fatal("actual last-turn movement lost final-round state")
	}
	if gain := strategyMovementOpportunity(model, v, move, next, BaselineStrategyPolicy()); gain != 0 {
		t.Fatal("movement valued another normal action after the final turn", gain)
	}
}
