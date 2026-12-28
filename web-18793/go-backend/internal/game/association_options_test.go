package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestAssociationProjectOptionsRequirementsOccupiedAndClaimed(t *testing.T) {
	s := supportScene(t)
	if got := s.Project(0).AssociationProjectOptions["110"]; !reflect.DeepEqual(got, []int{2}) {
		t.Fatalf("two predator icons should allow only tier 2: %v", got)
	}
	s.Projects[0].Occupied[2] = 1
	if got := s.Project(0).AssociationProjectOptions["110"]; len(got) != 0 {
		t.Fatalf("occupied tier remains selectable: %v", got)
	}
	s.Projects[0].Occupied[2] = -1
	s.Players[0].Claimed = []string{"110"}
	if got := s.Project(0).AssociationProjectOptions["110"]; len(got) != 0 {
		t.Fatalf("already supported project remains selectable: %v", got)
	}
}

func TestAssociationProjectOptionsPreserveOptionalSubstitutionTiers(t *testing.T) {
	s := supportScene(t)
	p := &s.Players[0]
	s.Projects[0].Occupied[0] = -1
	p.Played = append(p.Played, "215", "218")
	p.CardTokens = map[string]int{"215": 1, "218": 1}
	p.BonusTiles = []string{"base_project_requirement_icon_1"}
	if got := s.Project(0).AssociationProjectOptions["110"]; !reflect.DeepEqual(got, []int{0, 1, 2}) {
		t.Fatalf("held substitutions should keep higher tiers visible: %v", got)
	}
	p.UsedBonusTiles = append([]string{}, p.BonusTiles...)
	p.CardTokens["218"] = 0
	if got := s.Project(0).AssociationProjectOptions["110"]; !reflect.DeepEqual(got, []int{2}) {
		t.Fatalf("spent bonus and exhausted tokens still counted: %v", got)
	}
	p.UsedBonusTiles = nil
	p.CardTokens["218"] = 1
	s.Projects[0].Row = "published"
	if got := s.Project(0).AssociationProjectOptions["110"]; !reflect.DeepEqual(got, []int{2}) {
		t.Fatalf("substitutions applied outside base row: %v", got)
	}
}

func TestAssociationProjectOptionsReleaseSelectionsAndNoMutation(t *testing.T) {
	s := marineSpaceFixture(t)
	p := &s.Players[0]
	p.Hand = []string{"121"}
	before, _ := json.Marshal(s)
	if got := s.Project(0).AssociationProjectOptions["121"]; !reflect.DeepEqual(got, []int{1}) {
		t.Fatalf("release with explicitly split aquarium sources hidden: %v", got)
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("projecting release options mutated source counters or state")
	}
	p.Rescued = []string{"552"}
	if got := s.Project(0).AssociationProjectOptions["121"]; len(got) != 0 {
		t.Fatalf("rescued animal allowed for release: %v", got)
	}
	p.Rescued = nil
	p.Claimed = []string{"121"}
	if got := s.Project(0).AssociationProjectOptions["121"]; len(got) != 0 {
		t.Fatalf("claimed release without repeat sponsor allowed: %v", got)
	}
	p.Played = append(p.Played, "224")
	if got := s.Project(0).AssociationProjectOptions["121"]; !reflect.DeepEqual(got, []int{1}) {
		t.Fatalf("release repeat sponsor ignored: %v", got)
	}
}

func TestAssociationProjectOptionsUseEditionAndViewerHand(t *testing.T) {
	s := scoreFixture()
	p := &s.Players[0]
	p.Hand = []string{"131"}
	p.Played = []string{"401"}
	s.Players[1].Hand = []string{"132"}
	options := s.Project(0).AssociationProjectOptions
	if !reflect.DeepEqual(options["131"], []int{2}) {
		t.Fatalf("marine large-animal tier not visible: %v", options)
	}
	if _, leaked := options["132"]; leaked {
		t.Fatal("other player's hand project leaked")
	}
	s.Ruleset = "base"
	if got := s.Project(0).AssociationProjectOptions["131"]; len(got) != 0 {
		t.Fatalf("base project used marine requirements: %v", got)
	}
	if got := s.Project(-1).AssociationProjectOptions; len(got) != 0 || got == nil {
		t.Fatalf("spectator should have explicit empty options: %v", got)
	}
}
