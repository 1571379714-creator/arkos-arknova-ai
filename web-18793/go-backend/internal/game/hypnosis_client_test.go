package game

import (
	"encoding/json"
	"os"
	"reflect"
	"testing"
)

// These isolated transport fixtures record actual Apply transitions. Five
// start at a controlled borrowed-action window; target_tie starts after an
// actual 485 admission. No production exercise or user room is added.
func TestHypnosisClientTraces(t *testing.T) {
	type trace struct {
		States   []View    `json:"states"`
		Commands []Command `json:"commands"`
	}
	traces := map[string]*trace{}
	start := func(name string, s *State) *trace {
		tr := &trace{States: []View{s.Project(0)}}
		traces[name] = tr
		return tr
	}
	step := func(tr *trace, s *State, c Command) *State {
		t.Helper()
		s = applyOK(t, s, c)
		tr.Commands = append(tr.Commands, c)
		tr.States = append(tr.States, s.Project(0))
		return s
	}
	effect := func(tr *trace, s *State, op string) *State {
		t.Helper()
		for _, e := range s.Resolution.Groups[0] {
			if e.Op == op {
				return step(tr, s, Command{Kind: "choice", Choice: e.ID})
			}
		}
		t.Fatal("missing client effect", op)
		return nil
	}
	finishGains := func(tr *trace, s *State) *State {
		t.Helper()
		for s.Resolution != nil && len(s.Pending) > 0 && s.Pending[0].Kind == "effect" {
			found := false
			for _, e := range s.Resolution.Groups[0] {
				if e.Op == "gain" {
					s = effect(tr, s, "gain")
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

	s, err := NewExercise("peaceful-hypnosis", 78)
	if err != nil {
		t.Fatal(err)
	}
	s.Options.Peaceful = false
	s.Players[0].Appeal, s.Players[1].Appeal = 10, 10
	setAction(&s.Players[1], "sponsors", 3, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"485"}, Enclosures: []int{1}})
	tr := start("target_tie", s)
	s = effect(tr, s, "hypnosis")
	if !reflect.DeepEqual(s.Resolution.Input.Cards, []string{"0", "1"}) {
		t.Fatal("actual source did not expose tied target seats before appeal")
	}
	s = step(tr, s, Command{Kind: "choice", Choice: "1"})
	s = finishGains(tr, s)
	s = effect(tr, s, "hypnosis_execute")
	before := append([]ActionCard{}, s.Players[0].Actions...)
	s = step(tr, s, Command{Kind: "choice", Action: "sponsors", Mode: "money"})
	if s.Players[1].Actions[0].Kind != "sponsors" || !reflect.DeepEqual(before, s.Players[0].Actions) || s.Turn != 1 {
		t.Fatal("actual source borrowing did not complete with only owner slide")
	}

	s = hypnosisWindow(t, "sponsors", 3, true)
	s.Players[1].Actions[2].Constricted, s.Players[1].Actions[2].Venom = true, true
	s.Players[0].Actions[4].Venom = true
	tr = start("income_boost_tokens", s)
	before = append([]ActionCard{}, s.Players[0].Actions...)
	otherMoney, otherX := s.Players[1].Money, s.Players[1].X
	s = step(tr, s, Command{Kind: "choice", Action: "sponsors", Mode: "money", Boost: 2})
	if s.Players[0].Money != 104 || s.Players[0].X != 1 || s.Players[1].Money != otherMoney || s.Players[1].X != otherX || !reflect.DeepEqual(before, s.Players[0].Actions) || s.Players[1].Actions[0].Constricted || s.Players[1].Actions[0].Venom {
		t.Fatal("client income must spend own X, clear owner's tokens and pay own venom tax")
	}

	s = hypnosisWindow(t, "animals", 2, true)
	s.Players[0].Hand = []string{"426"}
	d, err := s.definition("426")
	if err != nil {
		t.Fatal(err)
	}
	s.Players[0].Enclosures = nil
	if err = seedAnimalEnclosure(&s.Players[0], d.Animal); err != nil {
		t.Fatal(err)
	}
	tr = start("animals_ii", s)
	before = append([]ActionCard{}, s.Players[0].Actions...)
	otherMoney = s.Players[1].Money
	s = step(tr, s, Command{Kind: "choice", Action: "animals"})
	s = restoreAssociationState(t, s)
	s = step(tr, s, Command{Kind: "choice", Cards: []string{"426"}, Enclosures: []int{1}})
	s = finishGains(tr, s)
	s = effect(tr, s, "resistance")
	s = step(tr, s, Command{Kind: "choice", Cards: []string{s.Resolution.Input.Cards[0]}})
	if !contains(s.Players[0].Played, "426") || s.Players[0].Money >= 100 || s.Players[1].Money != otherMoney || s.Players[1].Actions[0].Kind != "animals" || !reflect.DeepEqual(before, s.Players[0].Actions) || s.Turn != 1 {
		t.Fatal("borrowed Animals II admission must use own money and slide owner")
	}

	s = hypnosisWindow(t, "build", 3, true)
	s.Players[0].Enclosures = nil
	for i, a := range s.Players[0].Actions {
		if a.Kind == "build" {
			s.Players[0].Actions[i].Upgraded = false
		}
	}
	var target Hex
	found := false
	for _, c := range boardFor(&s.Players[0]) {
		if !c.Restricted || c.Terrain != "land" || c.Bonus != "" {
			continue
		}
		for _, seed := range boardFor(&s.Players[0]) {
			if seed.Terrain == "land" && !seed.Restricted && adjacent(c.Hex, seed.Hex) {
				s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{seed.Hex}}}
				if ValidateBuild(&s.Players[0], []Hex{c.Hex}, true) == nil {
					target, found = c.Hex, true
					break
				}
			}
		}
		if found {
			break
		}
	}
	if !found {
		t.Fatal("no legal Build II cell for transport fixture")
	}
	tr = start("build_ii", s)
	before = append([]ActionCard{}, s.Players[0].Actions...)
	s = step(tr, s, Command{Kind: "choice", Action: "build"})
	s = restoreAssociationState(t, s)
	s = step(tr, s, Command{Kind: "choice", Buildings: []Building{{Kind: "enclosure", Cells: []Hex{target}}}})
	s = finishGains(tr, s)
	if s.Resolution != nil && len(s.Pending) > 0 && s.Pending[0].Kind == "buildNext" {
		s = step(tr, s, Command{Kind: "choice", Choice: "finish"})
	}
	if len(s.Players[0].Enclosures) != 2 || s.Players[0].Money != 98 || !reflect.DeepEqual(before, s.Players[0].Actions) || s.Players[1].Actions[0].Kind != "build" {
		t.Fatal("borrowed Build II must use own map and money without upgrading own card")
	}

	s = hypnosisWindow(t, "build", 2, false)
	s.Players[1].Actions[1].Constricted, s.Players[1].Actions[1].Venom = true, true
	s.Players[0].X = 4
	tr = start("take_x", s)
	before = append([]ActionCard{}, s.Players[0].Actions...)
	s = step(tr, s, Command{Kind: "choice", Action: "build", Mode: "x"})
	if s.Players[0].X != 5 || !reflect.DeepEqual(before, s.Players[0].Actions) || s.Players[1].Actions[0].Kind != "build" || s.Players[1].Actions[0].Constricted || s.Players[1].Actions[0].Venom {
		t.Fatal("borrowed take X did not clear and slide owner")
	}

	s = hypnosisWindow(t, "cards", 3, true)
	s.Players[0].Hand = nil
	tr = start("cards_ii", s)
	before = append([]ActionCard{}, s.Players[0].Actions...)
	id := s.Display[5]
	s = step(tr, s, Command{Kind: "choice", Action: "cards", Mode: "snap", Slots: []int{5}})
	if !contains(s.Players[0].Hand, id) || s.Players[1].Actions[0].Kind != "cards" || !reflect.DeepEqual(before, s.Players[0].Actions) {
		t.Fatal("borrowed Cards II snap ignored borrowed face or own hand")
	}
	if path := os.Getenv("ARKNOVA_HYPNOSIS_TRACE"); path != "" {
		raw, err := json.MarshalIndent(traces, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
}
