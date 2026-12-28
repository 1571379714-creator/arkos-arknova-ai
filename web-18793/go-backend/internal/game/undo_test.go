package game

import (
	"reflect"
	"testing"
)

func TestTurnConfirmationDelaysRefillAndDoesNotRepeatAction(t *testing.T) {
	s := marineCardsScene(t, 3, 3, false)
	deck := append([]string{}, s.Deck...)
	s = applyOK(t, s, Command{Kind: "action", Action: "cards", Mode: "snap", Slots: []int{5}, ConfirmTurn: true})
	if !s.AwaitingConfirmation || s.Active != 0 || s.Display[5] != "" || !reflect.DeepEqual(s.Deck, deck) || s.Turn != 1 {
		t.Fatal("snap must remain reversible before end-turn refill")
	}
	if _, err := Apply(s, Command{Kind: "action", Action: "sponsors", Mode: "money"}); err == nil {
		t.Fatal("new action bypassed confirmation")
	}
	if _, err := Apply(s, Command{Kind: "confirmTurn", Player: 1}); err == nil {
		t.Fatal("opponent confirmed turn")
	}
	s = applyOK(t, s, Command{Kind: "confirmTurn"})
	if s.AwaitingConfirmation || s.Phase != "exerciseComplete" || len(s.Deck) != len(deck)-1 || s.Turn != 1 {
		t.Fatal("confirmation failed or repeated the action")
	}
}

func TestFinalUnknownDrawSkipsConfirmationUnlessFreeOperationRemains(t *testing.T) {
	for _, bonus := range []bool{false, true} {
		s := marineCardsScene(t, 1, 2, false)
		if bonus {
			s.Players[0].BonusTiles = []string{"marketing"}
		}
		s = applyOK(t, s, Command{Kind: "action", Action: "cards", ConfirmTurn: true})
		if s.AwaitingConfirmation != bonus {
			t.Fatalf("confirmation=%v bonus=%v", s.AwaitingConfirmation, bonus)
		}
		if bonus {
			s = applyOK(t, s, Command{Kind: "useBonus", Choice: "marketing"})
			if s.Resolution == nil || s.Resolution.Input.Kind != "marketing" {
				t.Fatal("available optional operation skipped")
			}
			if _, err := Apply(s, Command{Kind: "confirmTurn"}); err == nil {
				t.Fatal("confirmed with unresolved optional action")
			}
			s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
			if !s.AwaitingConfirmation || s.Resolution != nil {
				t.Fatal("did not return to confirmation")
			}
		}
	}
}

func TestInformationAndControlHandoffBarriers(t *testing.T) {
	s := marineCardsScene(t, 4, 2, false)
	after := applyOK(t, s, Command{Kind: "action", Action: "cards", ConfirmTurn: true})
	if InformationBoundary(s, after) == "" {
		t.Fatal("deck draw reversible")
	}
	known := Clone(after)
	known.Players[0].Money++
	if RollbackBoundary(after, known, Command{Kind: "choice", Player: 0}) != "" {
		t.Fatal("known step after draw was locked forever")
	}
	handoff := Clone(known)
	handoff.Pending = append(handoff.Pending, Choice{Player: 1, Kind: "effectInput"})
	if RollbackBoundary(known, handoff, Command{Kind: "choice", Player: 0}) == "" {
		t.Fatal("opponent reaction reversible")
	}
	query := Clone(known)
	query.InformationVersion++
	if InformationBoundary(known, query) == "" {
		t.Fatal("empty project search did not block rollback")
	}
}
