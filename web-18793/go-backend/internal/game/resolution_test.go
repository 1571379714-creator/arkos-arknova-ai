package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func applyOK(t *testing.T, s *State, c Command) *State {
	t.Helper()
	next, e := Apply(s, c)
	if e != nil {
		t.Fatalf("%+v: %v", c, e)
	}
	return next
}
func chooseEffect(t *testing.T, s *State, op string) *State {
	t.Helper()
	if s.Resolution == nil || len(s.Resolution.Groups) == 0 {
		t.Fatal("no effect group")
	}
	for _, e := range s.Resolution.Groups[0] {
		if e.Op == op {
			return applyOK(t, s, Command{Kind: "choice", Player: s.Resolution.Player, Choice: e.ID})
		}
	}
	t.Fatal("missing effect", op)
	return nil
}
func resolveGains(t *testing.T, s *State) *State {
	t.Helper()
	for s.Resolution != nil && len(s.Pending) > 0 && s.Pending[0].Kind == "effect" {
		found := false
		for _, e := range s.Resolution.Groups[0] {
			if e.Op == "gain" {
				s = chooseEffect(t, s, "gain")
				found = true
				break
			}
		}
		if !found {
			break
		}
	}
	return s
}
func actionFixture(t *testing.T) *State {
	s := ready(t, 2, 125)
	p := &s.Players[0]
	p.Money = 60
	p.Hand = []string{"401"}
	p.Played = []string{}
	p.Partners = []string{}
	p.Universities = []string{}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: Shapes()[5]}, {ID: 2, Kind: "enclosure", Cells: Transform(Shapes()[4], 0, false, Hex{3, 3})}}
	setAction(p, "animals", 5, false)
	s.Deck = []string{"417", "407", "410"}
	return s
}
func TestFirstAnimalDrawCanBecomeSecondAnimalAndNoEarlySlide(t *testing.T) {
	s := actionFixture(t)
	before := Clone(s)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"401"}, Enclosures: []int{1}})
	if s.Turn != 0 || s.Active != 0 || s.Players[0].Actions[4].Kind != "animals" {
		t.Fatal("action prematurely ended")
	}
	s = chooseEffect(t, s, "sprint")
	if !contains(s.Players[0].Hand, "417") || len(s.Players[0].Hand) != 3 {
		t.Fatal("sprint must draw 3, discard none")
	}
	b, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"417"}, Enclosures: []int{2}}); err == nil {
		t.Fatal("second animal admitted before outstanding printed reward")
	}
	after, _ := json.Marshal(s)
	if string(b) != string(after) {
		t.Fatal("rejection mutated state")
	}
	s = resolveGains(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"417"}, Enclosures: []int{2}})
	s = chooseEffect(t, s, "pack")
	s = resolveGains(t, s)
	if s.Players[0].Appeal != 13 || s.Players[0].Money != 31 {
		t.Fatalf("printed 6+4 and three predator icons; got %+v", s.Players[0])
	}
	if s.Resolution != nil || s.Turn != 1 || s.Active != 1 || s.Players[0].Actions[0].Kind != "animals" {
		t.Fatal("whole action not completed once")
	}
	if len(before.Players[0].Played) != 0 || before.Players[0].Money != 60 {
		t.Fatal("input state mutated")
	}
}
func TestAfterFinishingWaitsForWholeActionAndNormalSlide(t *testing.T) {
	s := actionFixture(t)
	s.Players[0].Hand = []string{"405"}
	s.Players[0].Partners = []string{"asia"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"405"}, Enclosures: []int{1}})
	s = resolveGains(t, s)
	if s.Pending[0].Kind != "animalNext" || s.Players[0].Actions[4].Kind != "animals" {
		t.Fatal("clever fired between animals")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "finish"})
	if s.Players[0].Actions[0].Kind != "animals" || s.Turn != 0 {
		t.Fatal("normal slide must precede clever and turn end must wait")
	}
	s = chooseEffect(t, s, "clever")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "build"})
	if s.Players[0].Actions[0].Kind != "build" || s.Players[0].Actions[1].Kind != "animals" || s.Turn != 1 {
		t.Fatal("clever must shift, not execute")
	}
}
func TestResistanceSecretsPersistAcrossSerialization(t *testing.T) {
	s := actionFixture(t)
	s.Players[0].Hand = []string{"426"}
	setAction(&s.Players[0], "animals", 4, true)
	s.ObjectiveDeck = []string{"003", "004"}
	s.ObjectiveDiscard = []string{}
	s.Players[0].Objectives = []string{"001", "002"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"426"}, Enclosures: []int{1}})
	s = chooseEffect(t, s, "resistance")
	if len(s.Project(0).Resolution.Input.Cards) != 2 || s.Project(1).Resolution.Input != nil {
		t.Fatal("private final-card draw leaked or disappeared")
	}
	b, _ := json.Marshal(s)
	var restored State
	if err := json.Unmarshal(b, &restored); err != nil {
		t.Fatal(err)
	}
	cmd := Command{Kind: "choice", Player: 0, Cards: []string{"004"}}
	a := applyOK(t, s, cmd)
	other := applyOK(t, &restored, cmd)
	if !reflect.DeepEqual(a, other) {
		t.Fatal("choice continuation not replayable")
	}
	if !reflect.DeepEqual(a.Players[0].Objectives, []string{"001", "002", "004"}) || !contains(a.ObjectiveDiscard, "003") {
		t.Fatal("resistance must add one new card, not discard an old card")
	}
}
func TestMarineReefReexecutesOnlyReefAndDefersBoost(t *testing.T) {
	s := actionFixture(t)
	s.Ruleset = "marine"
	p := &s.Players[0]
	p.Hand = []string{"536"}
	p.Played = []string{"530"}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "small_aquarium", Cells: Shapes()[2], Spaces: map[string]int{"530": 1}}, {ID: 2, Kind: "large_aquarium", Cells: Shapes()[5], Spaces: map[string]int{}}}
	p.Universities = []string{"science"}
	setAction(p, "animals", 2, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"536"}, Allocation: map[int]int{2: 1}})
	start := s.Players[0].Appeal
	s = chooseEffect(t, s, "appeal")
	if s.Players[0].Appeal-start != 2 {
		t.Fatal("existing 530 reef effect should add exactly 2")
	}
	s = resolveGains(t, s)
	if s.Resolution.Phase != "after" || s.Players[0].Actions[0].Kind != "animals" {
		t.Fatal("reef boost must wait until normal slide")
	}
	s = chooseEffect(t, s, "boost_sponsors")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "5"})
	if s.Players[0].Actions[4].Kind != "sponsors" || s.Turn != 1 {
		t.Fatal("reef boost failed")
	}
}
