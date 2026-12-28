package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestAnimalUniversitySingletonSupplyGenericAndOnePerPlayer(t *testing.T) {
	for _, tag := range animalUniversityTags {
		s := searchScene(t)
		p := &s.Players[0]
		if err := s.takeUniversity(p, "animal:"+tag); err != nil {
			t.Fatal(err)
		}
		icons, err := s.Icons(0)
		if err != nil || icons["science"] != 1 || icons[tag] != 1 {
			t.Fatal("wrong persistent icons", tag, icons)
		}
		if s.animalUniversityAvailable(&s.Players[1], "animal:primate") == nil {
			t.Fatal("generic not consumed")
		}
		for i := range s.Players {
			s.Players[i].Used = map[string]int{}
		}
		if s.animalUniversityAvailable(&s.Players[1], "animal:"+tag) == nil {
			t.Fatal("specific tile duplicated after generic reset")
		}
		if s.animalUniversityAvailable(p, "animal:sea_animal") == nil {
			t.Fatal("second animal university allowed normally")
		}
		other := "bird"
		if tag == other {
			other = "primate"
		}
		if err := s.animalUniversityAvailable(&s.Players[1], "animal:"+other); err != nil {
			t.Fatal("unused specific tile did not reopen", err)
		}
	}
	s := searchScene(t)
	s.Ruleset = "base"
	if s.takeUniversity(&s.Players[0], "animal:bird") == nil {
		t.Fatal("marine tile in base")
	}
}
func TestUniversitySearchFirstSponsorOrderedBottomNoWaves(t *testing.T) {
	s := searchScene(t)
	p := &s.Players[0]
	p.Hand = nil
	s.Deck = []string{"550", "201", "231", "236", "456", "417"}
	s.Discard = []string{"407"}
	display := append([]string{}, s.Display...)
	if err := s.universitySearch("primate"); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(p.Hand, []string{"236"}) || !reflect.DeepEqual(s.Deck, []string{"456", "417", "550", "201", "231"}) || !reflect.DeepEqual(s.Discard, []string{"407"}) || !reflect.DeepEqual(s.Display, display) {
		t.Fatal("wrong search ordering or card type")
	}
}
func TestUniversitySearchOptionalAndNoPublicSelection(t *testing.T) {
	s := searchScene(t)
	s.Deck = []string{"236", "456"}
	s.Resolution.Remaining = 0
	if err := s.takeUniversity(&s.Players[0], "animal:primate"); err != nil {
		t.Fatal(err)
	}
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: s.Resolution.Groups[0][0].ID})
	before, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Choice: "search", Slots: []int{0}}); err == nil {
		t.Fatal("search took display")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("invalid search mutated state")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	if !reflect.DeepEqual(s.Deck, []string{"236", "456"}) || !contains(s.Players[0].Universities, "animal:primate") {
		t.Fatal("skip lost university or searched deck")
	}
}
func TestUniversityExhaustedDeckIsNotSilentlyRecycled(t *testing.T) {
	s := searchScene(t)
	s.Deck = []string{"201"}
	s.Discard = []string{"236"}
	s.input("universitySearch", "animal:primate", 1, []string{"primate"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "search"})
	if !reflect.DeepEqual(s.Deck, []string{"201"}) || !reflect.DeepEqual(s.Discard, []string{"236"}) || contains(s.Players[0].Hand, "236") {
		t.Fatal("no-hit search recycled the discard or changed pile order")
	}
}
func TestAnimalUniversityQueuesBothIconsWithSlotAndOptionalSearch(t *testing.T) {
	s := searchScene(t)
	p := &s.Players[0]
	p.Played = []string{"208", "236"}
	p.Universities = []string{"hand"}
	if err := s.takeUniversity(p, "animal:primate"); err != nil {
		t.Fatal(err)
	}
	if len(s.Pending) != 0 {
		t.Fatal("slot upgrade forced before other simultaneous gains")
	}
	seen := map[string]int{}
	for _, e := range s.Resolution.Groups[0] {
		if e.Sponsor != nil {
			seen[e.Source]++
		} else {
			seen[e.Op]++
		}
	}
	if seen["208"] != 1 || seen["236"] != 1 || seen["upgrade_action"] != 1 || seen["university_search"] != 1 {
		t.Fatal("missing atomic tile-entry trigger", seen)
	}
}
func TestAnimalUniversityNormalAssociationCostsAndRestore(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	setAction(p, "association", 4, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "university", Target: "animal:sea_animal"}}})
	if s.Players[0].Available != 0 || workersOnTask(&s.Players[0], "university") != 1 || s.Players[0].Money != 20 {
		t.Fatal("normal university cost")
	}
	raw, _ := json.Marshal(s)
	var restored State
	if err := json.Unmarshal(raw, &restored); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(s.Project(0), restored.Project(0)) {
		t.Fatal("university continuation changed after restore")
	}
}
