package game

import (
	"encoding/json"
	"testing"
)

func TestMultiplierTwoTokensMeanThreeIndependentStrengthBudgets(t *testing.T) {
	s := sponsorScene(t)
	s.BreakLimit = 100
	setAction(&s.Players[0], "sponsors", 5, false)
	s.Players[0].Multipliers = map[string]int{"sponsors": 2}
	s.Players[0].X = 3
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money", Boost: 1})
	if s.Players[0].Money != 26 || s.Players[0].X != 2 || s.Turn != 0 || s.Players[0].Actions[4].Kind != "sponsors" {
		t.Fatal("first repeated execution or slide incorrect")
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Mode: "x"}); err == nil {
		t.Fatal("mixed X and ordinary action")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Mode: "money", Boost: 2})
	if s.Players[0].Money != 33 || s.Resolution.Remaining != 1 {
		t.Fatal("X boosted multiple executions")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Mode: "money"})
	if s.Players[0].Money != 38 || s.Turn != 1 || s.Players[0].Actions[0].Kind != "sponsors" || s.Players[0].Multipliers["sponsors"] != 0 {
		t.Fatal("two tokens are not exactly three actions")
	}
}
func TestMultiplierDefersCleverUntilSingleSlideAndRoundTrips(t *testing.T) {
	s, err := NewExercise("clever-timing", 91)
	if err != nil {
		t.Fatal(err)
	}
	s.Players[0].Multipliers = map[string]int{"animals": 1}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"405"}, Enclosures: []int{1}})
	s = resolveGains(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "finish"})
	if s.Resolution.Input.Kind != "repeatAction" || s.Players[0].Actions[4].Kind != "animals" {
		t.Fatal("clever or slide before all executions")
	}
	raw, _ := json.Marshal(s)
	var restored State
	json.Unmarshal(raw, &restored)
	s = &restored
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"417"}, Enclosures: []int{2}})
	s = resolveGains(t, s)
	s = chooseEffect(t, s, "pack")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "finish"})
	if s.Players[0].Actions[0].Kind != "animals" || s.Resolution.Groups[0][0].Op != "clever" {
		t.Fatal("after-action effects not transferred")
	}
	s = chooseEffect(t, s, "clever")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "build"})
	if s.Turn != 1 || s.Phase != "exerciseComplete" || s.Players[0].Actions[0].Kind != "build" {
		t.Fatal("lost outer completion")
	}
}
func TestMultiplierDoesNotInterruptAtFullBreakAndClearsUnusedTokens(t *testing.T) {
	s := sponsorScene(t)
	s.Exercise = ""
	setAction(&s.Players[0], "sponsors", 5, false)
	for i := range s.Players {
		s.Players[i].Hand = nil
		s.Players[i].Played = nil
	}
	s.Players[0].Multipliers = map[string]int{"sponsors": 1, "build": 2}
	s.Break = 8
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money"})
	if s.Round != 1 || s.InBreak || s.Resolution.Input.Kind != "repeatAction" {
		t.Fatal("break interrupted repeated action")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Mode: "money"})
	if s.Round != 2 || len(s.Players[0].Multipliers) > 0 || s.Turn != 1 {
		t.Fatal("break did not clear unused multipliers")
	}
}
func TestGrayMarketingBeforeActionDoesNotConsumeTurn(t *testing.T) {
	s := sponsorScene(t, "223")
	s.Players[0].BonusTiles = []string{"marketing"}
	s = applyOK(t, s, Command{Kind: "useBonus", Player: 0, Choice: "marketing"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"223"}})
	if s.Active != 0 || s.Turn != 0 || s.Phase != "playing" || s.Resolution != nil {
		t.Fatal("pre-action bonus consumed ordinary turn")
	}
	if s.Players[0].Money != 17 || s.Players[0].hasBonus("marketing") {
		t.Fatal("gray tile not paid/consumed")
	}
	if _, err := Apply(s, Command{Kind: "useBonus", Player: 0, Choice: "marketing"}); err == nil {
		t.Fatal("reused gray marketing")
	}
}

func TestUnusedAndNewMultipliersStayOnActionUntilLater(t *testing.T) {
	s := sponsorScene(t)
	s.BreakLimit = 100
	s.Players[0].Multipliers = map[string]int{"sponsors": 2}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money"})
	// A tile earned during the chain is present physically but not in its
	// captured allowance. Skipping must neither spend old nor erase new tokens.
	s.Players[0].Multipliers["sponsors"]++
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Mode: "money"})
	if s.Resolution.Remaining != 1 || s.Players[0].Multipliers["sponsors"] != 2 {
		t.Fatal("new multiplier joined current chain")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "finish"})
	if s.Players[0].Multipliers["sponsors"] != 2 || s.Turn != 1 {
		t.Fatal("unused/new tokens were discarded")
	}
}
