package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestStrategyUpgradeHorizonUsesVisibleLegalMarketHousing(t *testing.T) {
	s := strategySynergyScene(t, "405")
	s.Players[0].Hand = nil
	s.Display = []string{"405"}
	s.Pending = []Choice{{Player: 0, Kind: "upgrade", Count: 1}}
	s.Players[0].Reputation = 2
	m, v, err := strategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	h := newStrategyHorizon(m, v, 0, ReleasedStrategyPolicy())
	a, b := h.probe("animals", 2, false), h.probe("animals", 2, true)
	if b.value <= max(0, a.value) {
		t.Fatalf("II did not unlock visible housed market animal: I=%+v II=%+v", a, b)
	}
	before, _ := json.Marshal(m)
	c := Command{Kind: "choice", Player: 0, Choice: "upgrade", Target: "animals", ConfirmTurn: true}
	useful, err := h.evaluate(c)
	if err != nil {
		t.Fatal(err)
	}
	after, _ := json.Marshal(m)
	if string(before) != string(after) {
		t.Fatal("probe mutated source")
	}
	// Same upgrade, same card, but no legal housing: no promised animal payoff.
	s.Players[0].Enclosures = nil
	m, v, err = strategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	h = newStrategyHorizon(m, v, 0, ReleasedStrategyPolicy())
	blocked, err := h.evaluate(c)
	if err != nil {
		t.Fatal(err)
	}
	if useful.Score <= blocked.Score {
		t.Fatalf("housing has no impact on upgrade priority: %v <= %v", useful.Score, blocked.Score)
	}
	if h.probe("animals", 2, true).legal {
		t.Fatal("unhoused animal considered legal")
	}
}

func TestStrategyOrdinarySlideUnlocksCardsThresholdAndCaches(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Hand = nil
	p.Available = 0
	p.Money = 60
	p.Actions = []ActionCard{{Kind: "cards"}, {Kind: "animals"}, {Kind: "build"}, {Kind: "association"}, {Kind: "sponsors"}}
	m, v, err := strategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	h := newStrategyHorizon(m, v, 0, ReleasedStrategyPolicy())
	c := Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "x", ConfirmTurn: true}
	n, err := Apply(m, c)
	if err != nil {
		t.Fatal(err)
	}
	gain, kind := h.slidingOpportunity(c, n)
	if gain <= 0 || kind != "cards" {
		t.Fatalf("normal action failed to value pushing Cards 1→2: %v %s", gain, kind)
	}
	count := len(h.probes)
	again, _ := h.slidingOpportunity(c, n)
	if again != gain || len(h.probes) != count {
		t.Fatal("identical per-decision probe not reused")
	}
	baseline, err := strategyEvaluateImmediate(m, v, c, h.policy)
	if err != nil {
		t.Fatal(err)
	}
	ranked, err := h.evaluate(c)
	if err != nil || ranked.Score <= baseline.Score {
		t.Fatal("sliding not included in action choice", err, ranked.Score, baseline.Score)
	}
	// Forward planning must defer legality to the authoritative reducer.
	illegal := Command{Kind: "action", Player: 0, Action: "cards", Mode: "x", Boost: 1, ConfirmTurn: true}
	if _, err = h.evaluate(illegal); err == nil {
		t.Fatal("planner bypassed the prohibition on boosting take-X")
	}
}

func TestStrategyHorizonRechecksSpentResourcesAndHiddenInformation(t *testing.T) {
	s := strategySynergyScene(t, "405")
	p := &s.Players[0]
	p.Actions = []ActionCard{{Kind: "animals"}, {Kind: "cards"}, {Kind: "build"}, {Kind: "association"}, {Kind: "sponsors"}}
	m, v, err := strategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	h := newStrategyHorizon(m, v, 0, ReleasedStrategyPolicy())
	probe := h.probe("animals", 2, false)
	if !probe.legal {
		t.Fatal("fixture animal not legal")
	}
	future := strategyFutureRoot(m, 0)
	_ = moveAction(&future.Players[0], "animals", 2)
	if h.recheck(future, probe) <= 0 {
		t.Fatal("ready admission ignored")
	}
	future.Players[0].Money = 0
	if h.recheck(future, probe) != 0 {
		t.Fatal("spent cash still funds future animal")
	}
	future.Players[0].Money = 60
	future.Players[0].Enclosures = nil
	if h.recheck(future, probe) != 0 {
		t.Fatal("spent housing still funds future animal")
	}
	original := Clone(s)
	s.Seed = 9988
	for i, j := 0, len(s.Deck)-1; i < j; i, j = i+1, j-1 {
		s.Deck[i], s.Deck[j] = s.Deck[j], s.Deck[i]
	}
	s.Players[1].Hand = []string{"401", "403", "407"}
	m2, v2, err := strategyModel(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	other := newStrategyHorizon(m2, v2, 0, ReleasedStrategyPolicy()).probe("animals", 2, false)
	if !reflect.DeepEqual(probe, other) {
		t.Fatal("hidden identities changed future opportunity", probe, other)
	}
	original.Players[0].TurnsTaken = 50
	original.Pending = []Choice{{Player: 0, Kind: "upgrade", Count: 1}}
	m, v, err = strategyModel(original, 0)
	if err != nil {
		t.Fatal(err)
	}
	c := Command{Kind: "choice", Player: 0, Choice: "upgrade", Target: "animals", ConfirmTurn: true}
	immediate, err := strategyEvaluateImmediate(m, v, c, ReleasedStrategyPolicy())
	if err != nil {
		t.Fatal(err)
	}
	horizon, err := newStrategyHorizon(m, v, 0, ReleasedStrategyPolicy()).evaluate(c)
	if err != nil || horizon.Score != immediate.Score {
		t.Fatal("late horizon invented future uses", err)
	}
}
