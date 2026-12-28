package game

import (
	"reflect"
	"testing"
)

func TestCardsIIMixedSourcesPersistPhysicalSlotsAndDiscardLast(t *testing.T) {
	s := marineCardsScene(t, 0, 5, true)
	s.Exercise = ""
	s.Players[0].Reputation = 4 // folders 1–3
	initial := Clone(s)
	commands := []Command{
		{Kind: "action", Action: "cards", ConfirmTurn: true},
		{Kind: "choice", Choice: "deck"},
		{Kind: "choice", Slots: []int{1}},
		{Kind: "choice", Choice: "deck"},
		{Kind: "choice", Slots: []int{2}},
		{Kind: "choice", Cards: []string{"417"}},
	}
	s = applyOK(t, s, commands[0])
	if len(s.Players[0].Hand) != 0 || s.Resolution.Input.Kind != "cardsDraw" || s.Resolution.Remaining != 4 || s.Break != 2 {
		t.Fatal("starting action must wait before revealing a card")
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Slots: []int{0, 1}})
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "skip"})
	for i, c := range commands[1:5] {
		before := s
		s = applyOK(t, s, c)
		s = restoreAssociationState(t, s)
		if s.Break != 2 || s.Turn != 0 || s.Players[0].Actions[4].Kind != "cards" {
			t.Fatal("break repeated, premature slide or early turn end")
		}
		if (InformationBoundary(before, s) != "") != (c.Choice == "deck") {
			t.Fatal("only the hidden deck draw must create an information boundary")
		}
		if len(s.Project(1).Players[0].Hand) != 0 {
			t.Fatal("incremental draws leaked to the opponent")
		}
		if i == 1 {
			if s.Display[1] != "" || s.Display[2] != "203" || s.Display[3] != "204" {
				t.Fatal("display compacted or refilled between picks")
			}
			rejectUnchanged(t, s, Command{Kind: "choice", Slots: []int{1}})
			rejectUnchanged(t, s, Command{Kind: "choice", Slots: []int{3}})
			rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"417"}})
		}
	}
	if !reflect.DeepEqual(s.Players[0].Hand, []string{"417", "202", "405", "203"}) || s.Pending[0].Kind != "discard" || s.Display[2] != "" {
		t.Fatal("must finish all four sources before the single discard")
	}
	s = applyOK(t, s, commands[5])
	if !s.AwaitingConfirmation || s.Display[1] != "" || s.Players[0].Actions[0].Kind != "cards" {
		t.Fatal("discard must finish the action but not refill before confirmation")
	}
	for _, c := range commands {
		initial = applyOK(t, initial, c)
	}
	if !reflect.DeepEqual(initial, s) {
		t.Fatal("persisted incremental choices changed replay")
	}
}

func TestCardsIIRejectsPreselectedBatchAndFinishesOnSourceExhaustion(t *testing.T) {
	s := marineCardsScene(t, 0, 5, true)
	rejectUnchanged(t, s, Command{Kind: "action", Action: "cards", Slots: []int{0}})
	s.Deck, s.Discard = nil, nil
	s.Display = []string{"201", "202", "203", "204", "205", "206"}
	s.Players[0].Reputation = 0
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "deck"})
	s = applyOK(t, s, Command{Kind: "choice", Slots: []int{0}})
	if s.Pending[0].Kind != "discard" || s.Resolution.Remaining != 0 {
		t.Fatal("exhausted reachable sources must not leave an impossible draw prompt")
	}
}

func TestCardsIIMultiplierWaitsForSourcesAndDefersClever(t *testing.T) {
	s := marineCardsScene(t, 4, 3, true)
	s.Players[0].Reputation = 13
	s.Players[0].Multipliers = map[string]int{"cards": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "cards"})
	for _, slot := range []int{0, 1} {
		s = applyOK(t, s, Command{Kind: "choice", Slots: []int{slot}})
	}
	if s.Resolution.Input.Kind != "repeatAction" || s.Players[0].Actions[2].Kind != "cards" {
		t.Fatal("repeat started before first draws, or slid before repeat")
	}
	s = applyOK(t, s, Command{Kind: "choice"})
	for _, slot := range []int{2, 3} {
		s = applyOK(t, s, Command{Kind: "choice", Slots: []int{slot}})
	}
	if len(s.Resolution.Groups[0]) != 2 || s.Break != 4 || s.Players[0].Actions[0].Kind != "cards" || s.Display[0] != "" {
		t.Fatal("each execution must earn one deferred clever without intermediate refill")
	}
}

func TestAnimalsIIOptionalReputationPrecedesAdmissionAndTrackChoice(t *testing.T) {
	for _, take := range []bool{false, true} {
		s := actionFixture(t)
		setAction(&s.Players[0], "animals", 5, true)
		s.Players[0].Reputation = 4
		s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
		if s.Players[0].Reputation != 4 || s.Resolution.Input.Kind != "animalReputation" {
			t.Fatal("reputation must be optional, before animal selection")
		}
		rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"401"}, Enclosures: []int{1}})
		s = restoreAssociationState(t, s)
		choice := "skip"
		if take {
			choice = "gain"
		}
		s = applyOK(t, s, Command{Kind: "choice", Choice: choice})
		if take {
			if s.Players[0].Reputation != 5 || s.Pending[0].Kind != "upgrade" {
				t.Fatal("reputation track reward must interrupt admission")
			}
			s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "cards"})
		} else if s.Players[0].Reputation != 4 {
			t.Fatal("declining changed reputation")
		}
		if s.Pending[0].Kind != "animalNext" {
			t.Fatal("animal selection not resumed")
		}
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: "finish"})
		s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"401"}, Enclosures: []int{1}})
		if !contains(s.Players[0].Played, "401") {
			t.Fatal("unable to admit after optional reward")
		}
	}
}
