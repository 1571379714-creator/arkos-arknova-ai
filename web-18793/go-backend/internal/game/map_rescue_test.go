package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func rescueScene(t *testing.T, id string) *State {
	s := sponsorScene(t, id)
	p := &s.Players[0]
	p.MapID = "10"
	s.Deck = []string{"201", "417", "223", "405"}
	s.Discard = nil
	s.Resolution = &Resolution{Player: 0, Action: "build", Power: 1, Phase: "main", Closed: true}
	s.input("rescueDigging", "地图10", 1, nil)
	return s
}
func TestRescueKeepsHeaderFactsWithoutCostConditionsHousingOrOwnAbilities(t *testing.T) {
	s := rescueScene(t, "407")
	p := &s.Players[0]
	p.Played = []string{"239"}
	p.Appeal = 0
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "hand", Cards: []string{"407"}})
	if !contains(s.Players[0].Hand, "201") || s.Resolution.Input.Kind != "rescueAnimal" {
		t.Fatal("digging did not precede rescue")
	}
	data, _ := json.Marshal(s)
	var restored State
	_ = json.Unmarshal(data, &restored)
	s = &restored
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "407"})
	s = sponsorPick(t, s, "239", "gain")
	p = &s.Players[0]
	icons, err := s.Icons(0)
	if err != nil {
		t.Fatal(err)
	}
	if p.Money != 23 || p.Appeal != 0 || p.Reputation != 0 || len(p.Enclosures) != 0 || !reflect.DeepEqual(p.Rescued, []string{"407"}) || contains(s.Discard, "407") {
		t.Fatal("rescued animal ran own effects or paid cost")
	}
	if icons["predator"] != 2 || icons["asia"] != 1 || icons["water"] != 2 {
		t.Fatal("header icons lost", icons)
	}
	n, err := s.metric(0, Metric{Type: "count_animals", MinSize: 4})
	if err != nil || n != 1 {
		t.Fatal("rescued large animal not counted")
	}
	if n, err = s.printedConditions(p); err != nil || n != 0 {
		t.Fatal("rescued conditions counted", n, err)
	}
}
func TestRescueIgnoresUnimplementedOwnAttackAndCannotReleaseOrMigrate(t *testing.T) {
	s := rescueScene(t, "475")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "hand", Cards: []string{"475"}})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "475"})
	if s.Phase != "exerciseComplete" || s.Players[0].Appeal != 0 {
		t.Fatal("ran rescued hypnosis")
	}
	p := &s.Players[0]
	before, _ := json.Marshal(s)
	if err := s.releaseAnimal(p, "475", 0); err == nil {
		t.Fatal("rescued animal released")
	}
	s.Resolution = &Resolution{Player: 0, Action: "build", MigrationDestination: 1}
	if err := s.migrateAnimal(Command{Cards: []string{"475"}}); err == nil {
		t.Fatal("rescued animal migrated")
	}
	s.Resolution = nil
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("rejected release changed state")
	}
}
func TestRescuePettingAnimalsExcludedAndFullSlotsStillAllowDigging(t *testing.T) {
	for _, id := range []string{"524", "407"} {
		s := rescueScene(t, id)
		if id == "407" {
			s.Players[0].Rescued = []string{"405", "477", "401"}
			s.Players[0].Played = append([]string{}, s.Players[0].Rescued...)
		}
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "hand", Cards: []string{id}})
		if s.Phase != "exerciseComplete" || !contains(s.Discard, id) || !contains(s.Players[0].Hand, "201") {
			t.Fatal("ineligible rescue prevented digging or allowed replacement", id)
		}
	}
}
func TestOrdinaryDiggingOnMap10NeverOffersRescue(t *testing.T) {
	s := rescueScene(t, "407")
	s.Resolution.Input.Kind = "digging"
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "hand", Cards: []string{"407"}})
	if s.Phase != "exerciseComplete" || len(s.Players[0].Rescued) != 0 || !contains(s.Discard, "407") {
		t.Fatal("ordinary digging became map reward")
	}
}
func TestRescuedReefNeverTriggersOnLaterReefOrReefProject(t *testing.T) {
	s := rescueScene(t, "530")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "hand", Cards: []string{"530"}})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "530"})
	if s.Players[0].Appeal != 0 {
		t.Fatal("rescue ran coral effect")
	}
	s.Phase = "playing"
	s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "main"}
	if err := s.executeEffect(s.Resolution.effect("项目", "reef_all", 1, "")); err != nil {
		t.Fatal(err)
	}
	for _, g := range s.Resolution.Groups {
		if len(g) > 0 {
			t.Fatal("project triggered rescued coral")
		}
	}
	s.Phase = "playing"
	s.Resolution = nil
	s.Pending = nil
	s.Active = 0
	p := &s.Players[0]
	p.Hand = []string{"536"}
	p.Money = 60
	// Admission through the common reef path also excludes the rescued card.
	p.Enclosures = []Enclosure{{ID: 1, Kind: "small_aquarium", Cells: []Hex{{3, -1}, {4, -2}}, Spaces: map[string]int{}}}
	setAction(p, "animals", 2, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"536"}, Allocation: map[int]int{1: 1}})
	for _, g := range s.Resolution.Groups {
		for _, e := range g {
			if e.Source == "530" {
				t.Fatal("new reef triggered rescued ability")
			}
		}
	}
}
func TestMap10PlacementProducesRescueContinuationAndDeclineLeavesDiscard(t *testing.T) {
	s := sponsorScene(t, "407")
	s.Players[0].MapID = "10"
	setAction(&s.Players[0], "build", 1, false)
	s.Deck = []string{"201", "417", "223", "405"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "build", Cells: []Hex{{0, 0}}})
	s = chooseEffect(t, s, "rescue_digging")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "hand", Cards: []string{"407"}})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	if s.Players[0].Money != 18 || len(s.Players[0].Rescued) != 0 || !contains(s.Discard, "407") {
		t.Fatal("decline incorrect")
	}
}
