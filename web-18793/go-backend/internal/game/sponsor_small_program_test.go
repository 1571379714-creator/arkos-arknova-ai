package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func smallProgramScene(t *testing.T) *State {
	s := sponsorScene(t, "405", "419")
	p := &s.Players[0]
	p.Played = []string{"228"}
	p.Money = 30
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 2}}}, {ID: 2, Kind: "enclosure", Cells: []Hex{{1, 2}, {2, 2}}}}
	s.Display = []string{"201", "208", "223", "229", "417", "404"}
	setAction(p, "animals", 2, false)
	return s
}
func smallProgramHand(t *testing.T, s *State) *State {
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"405"}, Enclosures: []int{1}})
	s = resolveGains(t, s)
	if s.Resolution.Input == nil || s.Resolution.Input.Kind != "wazaSmallAnimal" {
		t.Fatal("did not offer extension before clever", s.Pending)
	}
	return s
}
func TestSmallAnimalProgramOrdersExtraThenMarketBeforeSlideAndClever(t *testing.T) {
	s := smallProgramHand(t, smallProgramScene(t))
	if s.Players[0].Actions[1].Kind != "animals" {
		t.Fatal("slid before extension")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"419"}, Enclosures: []int{2}})
	s = resolveGains(t, s)
	if s.Resolution.Input == nil || s.Resolution.Input.Kind != "wazaSmallDisplay" || s.Resolution.Remaining != 0 {
		t.Fatal("extra play recursed or omitted display")
	}
	// Public slot six ignores reputation; it was unavailable as the prior play.
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"404"}})
	if !contains(s.Players[0].Hand, "404") || s.Display[5] != "" || s.Players[0].Actions[0].Kind != "animals" || s.Turn != 0 {
		t.Fatal("market refill or slide timing")
	}
	if s.Players[0].Money != 17 || s.Players[0].Appeal != 6 {
		t.Fatal("extra animal did not pay its printed cost/reward", s.Players[0])
	}
	s = chooseEffect(t, s, "clever")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	s = chooseEffect(t, s, "boost_animal")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	if s.Phase != "exerciseComplete" || s.Turn != 1 || s.Display[5] == "" {
		t.Fatal("did not finish one action")
	}
}
func TestSmallAnimalProgramSkipExtraStillTakesMarkedPublicCardAndRestores(t *testing.T) {
	s := smallProgramHand(t, smallProgramScene(t))
	s.DisplayMarks = map[string]int{"404": 0}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	raw, _ := json.Marshal(s)
	var restored State
	if err := json.Unmarshal(raw, &restored); err != nil {
		t.Fatal(err)
	}
	c := Command{Kind: "choice", Player: 0, Cards: []string{"404"}}
	a, b := applyOK(t, s, c), applyOK(t, &restored, c)
	if !reflect.DeepEqual(a, b) || a.Players[0].Money != 24 || !contains(a.Players[0].Hand, "404") {
		t.Fatal("restore or mark departure reward failed", a.Players[0].Money)
	}
}
func TestSmallAnimalProgramRejectsDisplayPlayLargeAnimalAndUnfundedChoiceAtomically(t *testing.T) {
	s := smallProgramHand(t, smallProgramScene(t))
	s.Players[0].Hand = append(s.Players[0].Hand, "417")
	before, _ := json.Marshal(s)
	for _, id := range []string{"404", "417"} {
		if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{id}, Enclosures: []int{2}}); err == nil {
			t.Fatal("illegal extra admitted", id)
		}
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("invalid choice consumed extension")
	}
	s.Players[0].Money = 0
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"419"}, Enclosures: []int{2}}); err == nil {
		t.Fatal("future public card or reward financed admission")
	}
}
func TestSmallAnimalProgramRequiresAllPrintedSmallAndDoesNotAffectX(t *testing.T) {
	for _, id := range []string{"408", "417"} {
		s := smallProgramScene(t)
		s.Players[0].Hand = []string{id}
		s.Players[0].Enclosures[0].Cells = Shapes()[5]
		s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{id}, Enclosures: []int{1}})
		s = resolveGains(t, s)
		if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "wazaSmallAnimal" {
			t.Fatal("medium or large granted extension")
		}
	}
	s := smallProgramScene(t)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Mode: "x"})
	if s.Resolution != nil || s.Players[0].X != 1 {
		t.Fatal("X incorrectly opened WAZA")
	}
}
func TestSmallAnimalProgramExtraHasNormalDiscountAndWazaProhibition(t *testing.T) {
	s := smallProgramScene(t)
	s.Players[0].Played = append(s.Players[0].Played, "229")
	s = smallProgramHand(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"419"}, Enclosures: []int{2}})
	if s.Players[0].Money != 23 {
		t.Fatal("small animal discount not shared", s.Players[0].Money)
	}
	// A changed continuous prohibition is still enforced at the extra admission.
	s = smallProgramHand(t, smallProgramScene(t))
	s.Players[0].Played = append(s.Players[0].Played, "227")
	s.Players[0].SponsorChoices = map[string]string{"227": "large"}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"419"}, Enclosures: []int{2}}); err == nil {
		t.Fatal("extension ignored prohibition")
	}
}
