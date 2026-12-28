package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func expeditionChoice(t *testing.T, s *State) *State {
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"270"}})
	return sponsorPick(t, s, "270", "optional_choose_one")
}
func TestExpeditionOwnSeaTriggerMayDiveWithoutDiscardingPerson(t *testing.T) {
	s := sponsorScene(t, "270")
	s.Deck = []string{"550", "223", "201", "417"}
	before := append([]string{}, s.Display...)
	s = expeditionChoice(t, s)
	if len(s.Resolution.Input.Cards) != 0 {
		t.Fatal("invented person target")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "diving"})
	if !reflect.DeepEqual(s.Revealed, []string{"550", "223", "201"}) || !reflect.DeepEqual(s.Resolution.Input.Cards, []string{"223", "201"}) || !reflect.DeepEqual(s.Display, before) {
		t.Fatal("not exactly three public reveals or waves fired")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"223"}})
	s = finishSponsor(t, s)
	if !reflect.DeepEqual(s.Players[0].Hand, []string{"223"}) || s.Players[0].Conservation != 0 || s.Players[0].Money != 20 || !contains(s.Discard, "201") || !contains(s.Discard, "550") {
		t.Fatal("dive charged a person, money or CP")
	}
}
func TestExpeditionDiscardsOnlyPlayedPersonAndPreservesPastGains(t *testing.T) {
	s := sponsorScene(t, "270", "203")
	p := &s.Players[0]
	p.Played = []string{"216", "208"}
	p.Workers = 4
	p.Available = 3
	p.Appeal = 19
	p.Money = 27
	s = expeditionChoice(t, s)
	for _, id := range []string{"203", "208", "270"} {
		if _, err := Apply(s, Command{Kind: "choice", Player: 0, Choice: "discard", Cards: []string{id}}); err == nil {
			t.Fatal("accepted hand, building or expedition", id)
		}
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "discard", Cards: []string{"216"}})
	p = &s.Players[0]
	if contains(p.Played, "216") || !contains(s.Discard, "216") || p.Conservation != 1 || p.Workers != 4 || p.Available != 3 || p.Appeal != 19 || p.Money != 27 {
		t.Fatal("removal revoked past benefits", p)
	}
	icons, _ := s.Icons(0)
	if icons["science"] != 2 {
		t.Fatal("remaining library/expedition science", icons)
	}
}
func TestExpeditionSourceRemovalStopsDiscountAndDiscardsPouchedCards(t *testing.T) {
	for _, id := range []string{"229", "212"} {
		s := sponsorScene(t, "270")
		p := &s.Players[0]
		p.Played = []string{id}
		p.Appeal = 8
		if id == "212" {
			p.Tucked = map[string][]string{"212": {"201", "417"}}
		}
		s = expeditionChoice(t, s)
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "discard", Cards: []string{id}})
		if s.Players[0].Appeal != 8 || len(s.sponsorModifiers(&s.Players[0], "discount_animal_cost")) != 0 {
			t.Fatal("past score revoked or discount remains")
		}
		if id == "212" && (!contains(s.Discard, "201") || !contains(s.Discard, "417") || len(s.Players[0].Tucked[id]) != 0) {
			t.Fatal("pouch not discarded with source")
		}
	}
}
func TestExpeditionDoubleSeaIconsTriggerTwiceAndChoicesSurviveRestore(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"270", "229", "230"}
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main"}
	before, _ := s.Icons(0)
	p.Played = append(p.Played, "545")
	if err := s.queueIconTriggers(p, before); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups[0]) != 2 {
		t.Fatal("double sea icon is not two triggers")
	}
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	s = sponsorPick(t, s, "270", "optional_choose_one")
	b, _ := json.Marshal(s)
	var restored State
	_ = json.Unmarshal(b, &restored)
	c := Command{Kind: "choice", Player: 0, Choice: "discard", Cards: []string{"229"}}
	a, both := applyOK(t, s, c), applyOK(t, &restored, c)
	if !reflect.DeepEqual(a, both) || a.Players[0].Conservation != 1 || len(a.Resolution.Groups[0]) != 1 {
		t.Fatal("lost second trigger or restored choice")
	}
}
func TestExpeditionQueuedSourceIsKeptAfterRemoval(t *testing.T) {
	s := sponsorScene(t, "270")
	s.Players[0].Played = []string{"214"}
	s = expeditionChoice(t, s)
	s.Resolution.After = []RuntimeEffect{{ID: "delayed", Source: "214", Op: "clever"}}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "discard", Cards: []string{"214"}})
	if contains(s.Players[0].Played, "214") || len(s.Resolution.After) != 1 || s.Resolution.After[0].Source != "214" {
		t.Fatal("removal erased earned event")
	}
}
