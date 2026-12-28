package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestWazaSearchUsesEditionSpecificMissDestinationAndPersistsChoice(t *testing.T) {
	for _, set := range []string{"base", "marine"} {
		s := sponsorScene(t, "227")
		s.Ruleset = set
		s.Players[0].Reputation = 6
		s.Deck = []string{"201", "417", "405", "208"}
		s.Discard = nil
		s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"227"}})
		s = sponsorPick(t, s, "227", "choose_and_store")
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "small"})
		if s.Players[0].SponsorChoices["227"] != "small" || !contains(s.Players[0].Hand, "405") {
			t.Fatal("did not keep chosen class and first matching animal")
		}
		if set == "base" && !reflect.DeepEqual(s.Discard, []string{"201", "417"}) {
			t.Fatal("base misses must be discarded", s.Discard)
		}
		// Turn-end display refill may draw 208 but must not discard search misses.
		if set == "marine" && (len(s.Discard) != 0 || !contains(s.Deck, "201") || !contains(s.Deck, "417")) {
			t.Fatal("marine misses must remain at bottom", s.Deck, s.Discard)
		}
		b, _ := json.Marshal(s)
		var restored State
		_ = json.Unmarshal(b, &restored)
		if restored.Players[0].SponsorChoices["227"] != "small" {
			t.Fatal("lost size choice on restore")
		}
	}
}
func TestWazaSearchNoMatchTerminatesAndDoesNotTriggerWaves(t *testing.T) {
	s := sponsorScene(t)
	s.Deck = []string{"201", "273"}
	s.Discard = []string{"208"}
	before := append([]string{}, s.Display...)
	if err := s.chooseWazaSize(&s.Players[0], "227", "large"); err != nil {
		t.Fatal(err)
	}
	if len(s.Deck) != 3 || len(s.Discard) != 0 || !reflect.DeepEqual(before, s.Display) || len(s.Players[0].Hand) != 0 {
		t.Fatal("exhausted search changed public display or lost cards")
	}
	if err := s.chooseWazaSize(&s.Players[0], "227", "small"); err == nil {
		t.Fatal("changed permanent size choice")
	}
}
func TestWazaAppliesToPrintedSizeNotHousingAndCannotBeWaived(t *testing.T) {
	for _, tc := range []struct {
		class, card string
		extra       int
	}{{"small", "405", 2}, {"large", "417", 4}, {"small", "408", 0}, {"large", "408", 0}} {
		s := sponsorScene(t, tc.card)
		p := &s.Players[0]
		p.Played = []string{"227"}
		p.SponsorChoices = map[string]string{"227": tc.class}
		p.Money = 60
		p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: Shapes()[5]}}
		setAction(p, "animals", 2, false)
		s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{tc.card}, Enclosures: []int{1}})
		n := 0
		for _, e := range s.Resolution.Groups[0] {
			if e.Source == "227" {
				n++
			}
		}
		if (tc.extra == 0 && n != 0) || (tc.extra > 0 && n != 1) {
			t.Fatal("3-grid animal or big housing classified incorrectly", tc, n)
		}
		if tc.extra > 0 {
			s = sponsorPick(t, s, "227", "gain")
			if s.Players[0].Appeal != tc.extra {
				t.Fatal("printed size reward", tc, s.Players[0].Appeal)
			}
		}
	}
	s := sponsorScene(t, "417")
	p := &s.Players[0]
	p.Played = []string{"227"}
	p.SponsorChoices = map[string]string{"227": "small"}
	p.BonusTiles = []string{"ignore_animal_requirements_3"}
	p.Money = 60
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: Shapes()[5]}}
	setAction(p, "animals", 2, false)
	if _, err := Apply(s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"417"}, Enclosures: []int{1}, UseBonus: "ignore_animal_requirements_3"}); err == nil {
		t.Fatal("prerequisite waiver bypassed sponsor prohibition")
	}
	if !p.hasBonus("ignore_animal_requirements_3") || p.Money != 60 {
		t.Fatal("rejected animal spent resources")
	}
}
