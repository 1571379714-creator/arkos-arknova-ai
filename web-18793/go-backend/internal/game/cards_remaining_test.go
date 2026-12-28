package game

import (
	"reflect"
	"testing"
)

func TestCardsDeckRemainingMatchesSingleDrawsAndStopsAtDiscard(t *testing.T) {
	s := marineCardsScene(t, 0, 5, true)
	s.Exercise = ""
	s = applyOK(t, s, Command{Kind: "action", Action: "cards", ConfirmTurn: true})
	before := Clone(s)
	batch := applyOK(t, s, Command{Kind: "choice", Choice: "deckRemaining"})
	for i := 0; i < 4; i++ {
		s = applyOK(t, s, Command{Kind: "choice", Choice: "deck"})
	}
	if !reflect.DeepEqual(batch, s) {
		t.Fatal("remaining-deck shortcut differs from four ordinary draws")
	}
	if len(batch.Pending) != 1 || batch.Pending[0].Kind != "discard" || batch.Resolution.Remaining != 0 || len(batch.Players[0].Hand) != 4 {
		t.Fatal("shortcut skipped mandatory discard or drew beyond current budget")
	}
	if InformationBoundary(before, batch) == "" || RollbackBoundary(before, batch, Command{Kind: "choice", Choice: "deckRemaining"}) == "" {
		t.Fatal("shortcut omitted hidden-information checkpoint")
	}
	if !reflect.DeepEqual(batch.Display, before.Display) || len(batch.Project(1).Players[0].Hand) != 0 {
		t.Fatal("shortcut refilled display early or leaked the hand")
	}
	rejectUnchanged(t, batch, Command{Kind: "choice", Choice: "deckRemaining"})
	if restored := restoreAssociationState(t, batch); !reflect.DeepEqual(batch, restored) {
		t.Fatal("shortcut changed after persistence")
	}
}

func TestCardsDeckRemainingStopsWhenDeckSourcesExhausted(t *testing.T) {
	s := marineCardsScene(t, 0, 5, true)
	s.Deck, s.Discard = []string{"417"}, nil
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	single := applyOK(t, s, Command{Kind: "choice", Choice: "deck"})
	batch := applyOK(t, s, Command{Kind: "choice", Choice: "deckRemaining"})
	if !reflect.DeepEqual(single, batch) || batch.Resolution.Input.Kind != "cardsDraw" || batch.Resolution.Remaining != 3 {
		t.Fatal("shortcut must leave display choices available after deck exhaustion")
	}
	rejectUnchanged(t, batch, Command{Kind: "choice", Choice: "deckRemaining"})
	batch = applyOK(t, batch, Command{Kind: "choice", Slots: []int{0}})
	if !contains(batch.Players[0].Hand, "201") {
		t.Fatal("remaining display source could not be selected")
	}
}

func TestCardsDeckRemainingCompletesNoDiscardActionLikeSingleDraws(t *testing.T) {
	s := marineCardsScene(t, 1, 5, true)
	s.Exercise = ""
	s = applyOK(t, s, Command{Kind: "action", Action: "cards", ConfirmTurn: true})
	batch := applyOK(t, s, Command{Kind: "choice", Choice: "deckRemaining"})
	for i := 0; i < 4; i++ {
		s = applyOK(t, s, Command{Kind: "choice", Choice: "deck"})
	}
	if !reflect.DeepEqual(batch, s) || batch.Resolution != nil || batch.Turn != 1 || batch.Players[0].Actions[0].Kind != "cards" {
		t.Fatal("shortcut did not settle no-discard Cards action like ordinary draws")
	}
}

func TestCardsDeckRemainingUsesOrdinaryDiscardRecycle(t *testing.T) {
	s := marineCardsScene(t, 0, 5, true)
	s.Deck, s.Discard = []string{"417"}, []string{"405", "419", "550"}
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	batch := applyOK(t, s, Command{Kind: "choice", Choice: "deckRemaining"})
	for i := 0; i < 4; i++ {
		s = applyOK(t, s, Command{Kind: "choice", Choice: "deck"})
	}
	if !reflect.DeepEqual(batch, s) {
		t.Fatal("shortcut changed ordinary recycling, random order or logs")
	}
}

func TestCardsDeckRemainingStopsAtMultiplierAndDeferredChoice(t *testing.T) {
	for _, multiplier := range []bool{false, true} {
		s := marineCardsScene(t, 4, 3, true)
		if multiplier {
			s.Players[0].Multipliers = map[string]int{"cards": 1}
		}
		s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
		s = applyOK(t, s, Command{Kind: "choice", Choice: "deckRemaining"})
		if len(s.Players[0].Hand) != 2 {
			t.Fatal("shortcut crossed into another Cards execution")
		}
		if multiplier {
			if s.Resolution.Input == nil || s.Resolution.Input.Kind != "repeatAction" {
				t.Fatal("shortcut skipped multiplier choice")
			}
		} else if len(s.Resolution.Groups) == 0 || s.Pending[0].Kind != "effect" {
			t.Fatal("shortcut skipped deferred clever choice")
		}
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: "deckRemaining"})
	}
}

func TestCardsDeckRemainingRejectsOtherWindowsAndSources(t *testing.T) {
	s := marineCardsScene(t, 2, 3, true)
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "deckRemaining"})
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "deckRemaining"})
	s = marineCardsScene(t, 0, 5, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "deckRemaining", Slots: []int{0}})
	rejectUnchanged(t, s, Command{Kind: "choice", Player: 1, Choice: "deckRemaining"})
}
