package game

import (
	"encoding/json"
	"testing"
)

func TestStrategyIncomeDiminishingReturns(t *testing.T) {
	previous := 2.0
	for income := 0; income < 80; income++ {
		delta := strategyIncomeUtility(income+1) - strategyIncomeUtility(income)
		if delta <= 0 || delta > previous+1e-9 {
			t.Fatalf("income %d has marginal utility %f after %f", income, delta, previous)
		}
		previous = delta
	}
	if strategyIncomeLiquidity(80, 90) <= strategyIncomeLiquidity(80, 0) {
		t.Fatal("a feasible funding need should retain income value even above the old cash cap")
	}
}

func TestStrategyIncomeDemandRealRequirementsAndPurity(t *testing.T) {
	s := strategySynergyScene(t, "403")
	p := &s.Players[0]
	p.Money = 0
	known := map[string]bool{"403": true}
	p.Partners = []string{"asia"}
	if strategyIncomeDemand(s, p, known) != 0 {
		t.Fatal("unmet partner requirement created funding demand")
	}
	p.Partners = []string{"africa"}
	before, _ := json.Marshal(s)
	if demand := strategyIncomeDemand(s, p, known); demand != 17 {
		t.Fatalf("expected real discounted admission cost17, got %d", demand)
	}
	if strategyIncomeDemand(s, p, map[string]bool{}) != 0 {
		t.Fatal("unknown animal created demand")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("income estimate mutated game state")
	}
}

func TestStrategyIncomeCashBreakAndTerminal(t *testing.T) {
	s := strategySynergyScene(t, "403")
	p := &s.Players[0]
	p.Partners = []string{"asia"} // No feasible demand in this fixture.
	p.Money = 0
	p.Income = 15
	v := strategyRecurringIncomeValue(s, p, nil, 0)
	p.Money = 80
	if strategyRecurringIncomeValue(s, p, nil, 0) >= v {
		t.Fatal("excess cash failed to reduce income value")
	}
	p.Money = 0
	s.Break = s.BreakLimit
	if strategyRecurringIncomeValue(s, p, nil, 0) <= v {
		t.Fatal("closer break failed to increase realization value")
	}
	if strategyRecurringIncomeValue(s, p, nil, 1) >= strategyRecurringIncomeValue(s, p, nil, 0) {
		t.Fatal("late tempo failed to discount future investment")
	}
	s.FinalTriggered = true
	if strategyRecurringIncomeValue(s, p, nil, 0) != 0 || strategyIncomeDemand(s, p, nil) != 0 {
		t.Fatal("terminal estimate promised future income")
	}
}

func TestStrategyIncomeDemandReservesSharedHousingAndIgnoresOpponentHand(t *testing.T) {
	s := strategySynergyScene(t, "403")
	p := &s.Players[0]
	p.Money = 0
	p.Partners = []string{"africa"}
	p.Hand = []string{"403", "403"}
	known := map[string]bool{"403": true}
	if strategyIncomeDemand(s, p, known) != 17 {
		t.Fatal("duplicated card or shared enclosure double counted")
	}
	s.Players[1].Hand = []string{"401", "433", "546"}
	if strategyIncomeDemand(s, p, known) != 17 {
		t.Fatal("another player's hidden hand affected income demand")
	}
	p.Enclosures = nil
	if strategyIncomeDemand(s, p, known) != 0 {
		t.Fatal("speculative housing contributed demand")
	}
}
