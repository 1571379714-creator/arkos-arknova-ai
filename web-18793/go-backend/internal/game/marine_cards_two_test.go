package game

import (
	"reflect"
	"testing"
)

func TestCardsTwoDiggingBeforeDrawBothFaces(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := marineCardsScene(t, 2, 3, up)
		s.Players[0].Hand = []string{"223"}
		before := Clone(s)
		rejectUnchanged(t, s, Command{Kind: "action", Action: "cards", Mode: "snap", Slots: []int{5}})
		s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
		if s.Resolution.Input.Kind != "digging" || !reflect.DeepEqual(s.Deck, before.Deck) || s.Break != 2 {
			t.Fatal("ordinary cards ran before digging")
		}
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: "hand", Cards: []string{"201"}})
		s = applyOK(t, s, Command{Kind: "choice", Choice: "hand", Cards: []string{"223"}})
		if !reflect.DeepEqual(s.Players[0].Hand, []string{"417"}) || !contains(s.Discard, "223") {
			t.Fatal("digging must replace exactly the chosen hand card")
		}
		if up {
			if s.Resolution.Input.Kind != "digging" || s.Resolution.Input.Count != 1 {
				t.Fatal("II face lost second independent digging choice")
			}
			s = applyOK(t, s, Command{Kind: "choice", Choice: "display", Slots: []int{5}})
			if s.Display[5] != "405" || !contains(s.Discard, "206") {
				t.Fatal("display digging did not replenish immediately")
			}
		}
		if s.Resolution.Input.Kind != "cardsMode" || s.Turn != 0 || s.Players[0].Actions[2].Kind != "cards" {
			t.Fatal("digging must be followed by the ordinary action, not a slide")
		}
		s = restoreAssociationState(t, s)
		s = applyOK(t, s, Command{Kind: "choice", Mode: "draw"})
		if up {
			for i := 0; i < 2; i++ {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "deck"})
			}
		} else {
			if s.Pending[0].Kind != "discard" || s.Pending[0].Count != 1 {
				t.Fatal("digging incorrectly suppressed the ordinary discard")
			}
			s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"417"}})
		}
		if s.Break != 2 || s.Turn != 1 || s.Players[0].Actions[0].Variant != 2 {
			t.Fatal("one Cards execution must advance break once and slide once")
		}
	}
}

func TestCardsTwoSkipStillRequiresNormalActionAndLocksFaceAndStrength(t *testing.T) {
	s := marineCardsScene(t, 2, 2, false)
	s.Players[0].X = 1
	s = applyOK(t, s, Command{Kind: "action", Action: "cards", Boost: 1})
	s.Players[0].Actions[1].Upgraded = true // Current execution remains I.
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	rejectUnchanged(t, s, Command{Kind: "choice", Mode: "snap", Slots: []int{0}})
	rejectUnchanged(t, s, Command{Kind: "choice", Mode: "x"})
	s = applyOK(t, s, Command{Kind: "choice", Mode: "draw"})
	if len(s.Players[0].Hand) != 2 || s.Pending[0].Kind != "discard" || s.Break != 2 || s.Players[0].X != 0 {
		t.Fatal("normal I draw at locked strength 3 must follow the skipped digging")
	}
}

func TestCardsTwoSnapChoosesAfterRefillAndKeepsPhysicalGap(t *testing.T) {
	s := marineCardsScene(t, 2, 3, true)
	s.Players[0].Multipliers = map[string]int{"cards": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "display", Slots: []int{5}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if s.Display[5] != "417" {
		t.Fatal("refill not available to the subsequent snap")
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Mode: "snap", Slots: []int{0, 5}})
	s = applyOK(t, s, Command{Kind: "choice", Mode: "snap", Slots: []int{5}})
	if !contains(s.Players[0].Hand, "417") || s.Display[5] != "" || s.Resolution.Input.Kind != "repeatAction" {
		t.Fatal("snap must take refreshed card without a premature normal refill")
	}
	s = applyOK(t, s, Command{Kind: "choice"})
	if s.Resolution.Input.Kind != "digging" || s.Resolution.Input.Count != 2 || s.Break != 4 {
		t.Fatal("repeat must renew digging and advance break for the new execution")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	s = applyOK(t, s, Command{Kind: "choice", Mode: "snap", Slots: []int{0}})
	if s.Turn != 1 || s.Players[0].Actions[0].Variant != 2 || len(s.Players[0].Hand) != 2 {
		t.Fatal("multiplier did not finish its two independent executions")
	}
}

func TestCardsTwoBreakWaitsThroughDiggingNormalDiscardAndConfirmation(t *testing.T) {
	s := marineCardsScene(t, 2, 3, false)
	s.Exercise = ""
	s.Break = s.BreakLimit - 1
	s.Players[0].Hand = []string{"223", "225", "247"}
	round := s.Round
	s = applyOK(t, s, Command{Kind: "action", Action: "cards", ConfirmTurn: true})
	if s.Break != s.BreakLimit || s.Players[0].X != 1 || s.InBreak || s.Round != round {
		t.Fatal("break reached must award X, but no break resolution may interrupt digging")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "hand", Cards: []string{"223"}})
	s = applyOK(t, s, Command{Kind: "choice", Mode: "draw"})
	if s.Pending[0].Count != 1 || len(s.Players[0].Hand) != 5 || s.InBreak || s.Players[0].Money != 20 {
		t.Fatal("ordinary draw/discard must precede break hand-limit and income")
	}
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"225"}})
	if !s.AwaitingConfirmation || s.InBreak || s.Players[0].Money != 20 {
		t.Fatal("normal action must finish before break")
	}
	s = applyOK(t, s, Command{Kind: "confirmTurn"})
	if !s.InBreak || s.Pending[0].Kind != "discard" || s.Pending[0].Count != 1 || s.Players[0].Money != 20 {
		t.Fatal("break hand limit must now precede income")
	}
}

func TestCardsTwoDiggingMarksWavesAndPrivateDrawBoundary(t *testing.T) {
	s := marineCardsScene(t, 2, 3, true)
	s.Display[0] = "417"
	s.DisplayMarks = map[string]int{"417": 1}
	s.Deck = []string{"529", "405", "419", "223"} // 529 has a wave.
	otherMoney := s.Players[1].Money
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	before := s
	s = applyOK(t, s, Command{Kind: "choice", Choice: "display", Slots: []int{0}})
	if !contains(s.Players[1].Hand, "417") || contains(s.Discard, "417") || s.Players[1].Money != otherMoney {
		t.Fatal("marked discarded animal must go to marker owner without money")
	}
	if !contains(s.Discard, "202") || len(s.Display) != 6 || !contains(s.Display, "529") || !contains(s.Display, "405") {
		t.Fatal("immediate digging refill must fully resolve the wave before next choice")
	}
	if InformationBoundary(before, s) == "" || s.Resolution.Input.Count != 1 || s.Break != 2 {
		t.Fatal("refill must create information boundary without another break advance")
	}
	s.Players[0].Hand = []string{"247"}
	before = s
	s = applyOK(t, s, Command{Kind: "choice", Choice: "hand", Cards: []string{"247"}})
	if InformationBoundary(before, s) == "" || len(s.Project(1).Players[0].Hand) != 0 || s.Resolution.Input.Kind != "cardsMode" {
		t.Fatal("private replacement draw must lock undo and remain private")
	}
}

// No card draw, wave or mark-transfer branch of digging changes break or X.
// Conversely, advancing break changes no digging eligibility or card source.
// This checks the implementation's chosen base-Cards ordering without claiming
// a dedicated BGA ruling for the relative order of those two pre-draw steps.
func TestCardsTwoPreDrawBreakAndDiggingCommute(t *testing.T) {
	for _, branch := range []string{"hand", "display"} {
		for _, x := range []int{0, 5} {
			a := marineCardsScene(t, 2, 3, true)
			a.Break = a.BreakLimit - 1
			a.Players[0].X = x
			a.Players[0].Hand = []string{"247"}
			a.Display[0] = "417"
			a.DisplayMarks = map[string]int{"417": 1}
			a.Deck = []string{"529", "405", "419"}
			a.Resolution = &Resolution{Player: 0, Action: "cards", Variant: 2, Phase: "cardsPrelude"}
			b := Clone(a)
			c := Command{Choice: branch, Cards: []string{"247"}, Slots: []int{0}}
			in := &EffectInput{Kind: "digging", Source: "cards_2", Count: 1}
			a.advanceBreak(&a.Players[0], 2)
			if _, err := a.animalChoiceInput(c, in); err != nil {
				t.Fatal(err)
			}
			if _, err := b.animalChoiceInput(c, in); err != nil {
				t.Fatal(err)
			}
			b.advanceBreak(&b.Players[0], 2)
			a.Messages, b.Messages = nil, nil
			if !reflect.DeepEqual(a, b) {
				t.Fatal("relative pre-draw order changed rules state", branch, x)
			}
		}
	}
}
