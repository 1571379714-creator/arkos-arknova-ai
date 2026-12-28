package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func effectState(t *testing.T) *State {
	s := mapped(t, "0")
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Remaining: 1}
	return s
}

func TestPouchCardsHaveNoIconsRemainPrivateAndFollowReleasedAnimal(t *testing.T) {
	s := effectState(t)
	p := &s.Players[0]
	p.Hand = []string{"401", "201"}
	p.Played = []string{"425"}
	p.Appeal = 20
	if err := s.executeEffect(RuntimeEffect{Source: "425", Op: "pouch", Amount: 1}); err != nil {
		t.Fatal(err)
	}
	if err := s.resolveEffectInput(Command{Cards: []string{"401"}}); err != nil {
		t.Fatal(err)
	}
	icons, err := s.Icons(0)
	if err != nil {
		t.Fatal(err)
	}
	if icons["predator"] != 1 || len(p.Tucked["425"]) != 1 || p.Appeal != 22 || contains(s.Discard, "401") {
		t.Fatal("pouch incorrectly counted or discarded")
	}
	raw, _ := json.Marshal(s.Project(1))
	if len(s.Project(1).Players[0].Tucked) > 0 {
		t.Fatalf("private tucked identities leaked %s", raw)
	}
	if err = s.releaseAnimal(p, "425", 0); err != nil {
		t.Fatal(err)
	}
	if !contains(s.Discard, "401") || len(p.Tucked["425"]) != 0 {
		t.Fatal("released pouch animal didn't take tucked cards to discard")
	}
}

func TestDiggingReplenishesBetweenEachChoiceAndAllowsMixedModes(t *testing.T) {
	s := effectState(t)
	s.Display = []string{"401", "405", "407", "417", "422", "425"}
	s.Deck = []string{"445", "446", "450"}
	p := &s.Players[0]
	p.Hand = []string{"201"}
	if err := s.executeEffect(RuntimeEffect{Source: "435", Op: "digging", Amount: 3}); err != nil {
		t.Fatal(err)
	}
	s.Pending = nil
	if err := s.resolveEffectInput(Command{Choice: "display", Slots: []int{0}}); err != nil {
		t.Fatal(err)
	}
	if s.Display[5] != "445" || s.Resolution.Input.Count != 2 {
		t.Fatal("display didn't immediately replenish")
	}
	s.Pending = nil
	if err := s.resolveEffectInput(Command{Choice: "hand", Cards: []string{"201"}}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(p.Hand, []string{"446"}) || s.Resolution.Input.Count != 1 {
		t.Fatal("second step didn't use current deck")
	}
}

func TestPerceptionOnlyAllowsItsPrivateNewCards(t *testing.T) {
	s := effectState(t)
	p := &s.Players[0]
	p.Hand = []string{"201"}
	s.Deck = []string{"401", "405", "417", "422"}
	if err := s.executeEffect(RuntimeEffect{Source: "503", Op: "perception_4"}); err != nil {
		t.Fatal(err)
	}
	if len(s.Project(1).Revealed) != 0 || s.Project(1).Resolution.Input != nil {
		t.Fatal("perception revealed a private draw")
	}
	old, _ := json.Marshal(s)
	if _, err := s.animalChoiceInput(Command{Cards: []string{"201", "401"}}, s.Resolution.Input); err == nil {
		t.Fatal("allowed old hand into perception choice")
	}
	after, _ := json.Marshal(s)
	if string(old) != string(after) {
		t.Fatal("rejected private choice mutated state")
	}
	if err := s.resolveEffectInput(Command{Cards: []string{"405", "422"}}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(p.Hand, []string{"201", "405", "422"}) || !contains(s.Discard, "401") || !contains(s.Discard, "417") {
		t.Fatal("perception keep/discard wrong")
	}
}

func TestSpecificExtraActionCannotTakeXAndUsesCurrentSlot(t *testing.T) {
	s := effectState(t)
	s.Resolution.Phase = "after"
	s.Resolution.Remaining = 0
	if err := s.executeEffect(RuntimeEffect{Source: "409", Op: "action_association"}); err != nil {
		t.Fatal(err)
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Action: "association", Mode: "x"}); err == nil {
		t.Fatal("Sun Bear changed specified action to take X")
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Action: "cards"}); err == nil {
		t.Fatal("Sun Bear selected another action")
	}
}

func TestAssertionBaseProjectTakenIntoHandCanBePublished(t *testing.T) {
	s := effectState(t)
	p := &s.Players[0]
	s.UnusedProjects = []string{"110"}
	s.Projects = nil
	p.Played = []string{"401"}
	if err := s.executeEffect(RuntimeEffect{Source: "427", Op: "assertion"}); err != nil {
		t.Fatal(err)
	}
	if err := s.resolveEffectInput(Command{Choice: "110"}); err != nil {
		t.Fatal(err)
	}
	if len(s.UnusedProjects) != 0 || !contains(p.Hand, "110") {
		t.Fatal("assertion didn't consume unused project")
	}
	plan, err := s.CheckSupport(0, "110", 2, "")
	if err != nil {
		t.Fatal(err)
	}
	if !plan.Publish || plan.Row != "published" {
		t.Fatal("asserted project incorrectly entered starting base row")
	}
}
