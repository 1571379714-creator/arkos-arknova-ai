package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func marineCardsScene(t *testing.T, variant, power int, up bool) *State {
	t.Helper()
	s := ready(t, 2, 314)
	s.Ruleset = "marine"
	s.Exercise = "marine-action-unit"
	s.Players[0].Hand = nil
	s.Players[0].Money = 20
	setAction(&s.Players[0], "cards", power, up)
	s.Players[0].Actions[power-1].Variant = variant
	s.Display = []string{"201", "202", "203", "204", "205", "206"}
	s.Deck = []string{"417", "405", "419", "550", "223", "247"}
	return s
}

func TestMarineCardsOnePreservesDrawTableButRemovesOnlyActionDiscard(t *testing.T) {
	for _, up := range []bool{false, true} {
		for power := 1; power <= 5; power++ {
			s := marineCardsScene(t, 1, power, up)
			s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
			for s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "cardsDraw" {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "deck"})
			}
			n := []int{0, 1, 1, 2, 2, 3}[power]
			if up {
				n = []int{0, 1, 2, 2, 3, 4}[power]
			}
			if len(s.Players[0].Hand) != n || len(s.Pending) != 0 || s.Turn != 1 || s.Break != 2 {
				t.Fatalf("wrong draw or discard up=%v power=%d", up, power)
			}
			if s.Players[0].Actions[0].Variant != 1 {
				t.Fatal("variant lost on slide")
			}
		}
	}
	s := marineCardsScene(t, 1, 5, true)
	s.Pending = []Choice{{Player: 0, Kind: "discard", Count: 1, Reason: "休息手牌上限"}}
	s.Players[0].Hand = []string{"417", "405"}
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"417"}})
	if contains(s.Players[0].Hand, "417") || !contains(s.Discard, "417") {
		t.Fatal("variant cancelled unrelated discard")
	}
}

func TestMarineCardsThreeThresholdsAndNoIntermediateRefill(t *testing.T) {
	one := marineCardsScene(t, 3, 5, true)
	one = applyOK(t, one, Command{Kind: "action", Action: "cards", Mode: "snap", Slots: []int{5}})
	if !reflect.DeepEqual(one.Players[0].Hand, []string{"206"}) {
		t.Fatal("strength5 may still use single snap")
	}
	for _, tc := range []struct {
		up                 bool
		power, need, count int
	}{{false, 3, 3, 1}, {true, 2, 2, 1}, {true, 5, 2, 2}} {
		s := marineCardsScene(t, 3, tc.power, tc.up)
		s.Players[0].Multipliers = map[string]int{"cards": 1}
		slots := []int{5}
		if tc.count == 2 {
			slots = []int{1, 5}
		}
		deck := append([]string{}, s.Deck...)
		s = applyOK(t, s, Command{Kind: "action", Action: "cards", Mode: "snap", Slots: slots})
		if len(s.Players[0].Hand) != tc.count || !reflect.DeepEqual(s.Deck, deck) || s.Resolution.Input.Kind != "repeatAction" {
			t.Fatal("snap drew or refilled early")
		}
		for _, slot := range slots {
			if s.Display[slot] != "" {
				t.Fatal("display gap prematurely filled")
			}
		}
		if tc.power == tc.need {
			bad := marineCardsScene(t, 3, tc.need-1, tc.up)
			if _, err := Apply(bad, Command{Kind: "action", Action: "cards", Mode: "snap", Slots: []int{5}}); err == nil {
				t.Fatal("low strength snap allowed")
			}
		}
	}
	s := marineCardsScene(t, 3, 5, true)
	before, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "action", Action: "cards", Mode: "snap", Slots: []int{1, 1}}); err == nil {
		t.Fatal("duplicate slot allowed")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("invalid snap mutated state")
	}
}

func TestMarineCardsFourWaitsForDiscardAndSlideAndLocksFace(t *testing.T) {
	s := marineCardsScene(t, 4, 3, false)
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	if s.Pending[0].Kind != "discard" || s.Players[0].Actions[2].Kind != "cards" {
		t.Fatal("clever or slide before discard")
	}
	// An upgrade during a nested reward must not change this locked I-face cost.
	s.Players[0].Actions[2].Upgraded = true
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"405"}})
	if s.Players[0].Actions[0].Kind != "cards" {
		t.Fatal("missing normal slide")
	}
	s = chooseEffect(t, s, "marine_clever")
	if s.Resolution.Input.Count != 2 {
		t.Fatal("current upgraded face replaced locked cost")
	}
	raw, _ := json.Marshal(s)
	var restored State
	json.Unmarshal(raw, &restored)
	s = &restored
	s = applyOK(t, s, Command{Kind: "choice", Choice: "pay"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "move", Target: "sponsors"})
	if s.Players[0].Money != 18 || s.Players[0].Actions[0].Kind != "sponsors" || s.Turn != 1 || actionVariant(&s.Players[0], "cards") != 4 {
		t.Fatal("paid clever result")
	}
}

func TestMarineCardsFourRepeatsDeferAndChargeEachEarnedClever(t *testing.T) {
	s := marineCardsScene(t, 4, 2, false)
	s.Players[0].Multipliers = map[string]int{"cards": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	if s.Resolution.Input.Kind != "repeatAction" || s.Players[0].Actions[1].Kind != "cards" {
		t.Fatal("clever inside repeats")
	}
	s = applyOK(t, s, Command{Kind: "choice"})
	if s.Players[0].Actions[0].Kind != "cards" || len(s.Resolution.Groups[0]) != 2 || s.Break != 4 {
		t.Fatal("lost deferred repeat effects")
	}
	for _, target := range []string{"sponsors", "cards"} {
		s = chooseEffect(t, s, "marine_clever")
		s = applyOK(t, s, Command{Kind: "choice", Choice: "pay"})
		s = applyOK(t, s, Command{Kind: "choice", Choice: "move", Target: target})
	}
	if s.Players[0].Money != 16 || s.Turn != 1 {
		t.Fatal("each I-face clever has own cost")
	}
}

func TestMarineCardsFourFreeSnapCleverAndUnaffordableSkip(t *testing.T) {
	s := marineCardsScene(t, 4, 3, true)
	s.Players[0].Money = 0
	s = applyOK(t, s, Command{Kind: "action", Action: "cards", Mode: "snap", Slots: []int{5}})
	s = chooseEffect(t, s, "marine_clever")
	s = applyOK(t, s, Command{Kind: "choice", Choice: "move", Target: "build"})
	if s.Players[0].Money != 0 || s.Players[0].Actions[0].Kind != "build" {
		t.Fatal("II snap clever not free")
	}
	s = marineCardsScene(t, 4, 2, false)
	s.Players[0].Money = 1
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	s = chooseEffect(t, s, "marine_clever")
	if _, err := Apply(s, Command{Kind: "choice", Choice: "move", Target: "build"}); err == nil {
		t.Fatal("unpaid clever")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if s.Turn != 1 || s.Players[0].Money != 1 {
		t.Fatal("cannot decline paid bonus")
	}
}

func TestMarineVariantTakingXNeverExecutesPrintedBonus(t *testing.T) {
	for variant := 1; variant <= 4; variant++ {
		s := marineCardsScene(t, variant, 5, true)
		s.Players[0].X = 0
		s = applyOK(t, s, Command{Kind: "action", Action: "cards", Mode: "x"})
		if len(s.Players[0].Hand) != 0 || s.Players[0].X != 1 || s.Break != 0 || s.Resolution != nil || s.Players[0].Actions[0].Variant != variant {
			t.Fatal("taking X executed card text")
		}
	}
}
