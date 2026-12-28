package game

import (
	"encoding/json"
	"os"
	"testing"
)

// Developer-only traces for matching client commands against existing Apply.
func TestHeldBonusesClientTraces(t *testing.T) {
	path := os.Getenv("ARKNOVA_HELD_BONUSES_TRACE")
	type trace struct {
		States   []View    `json:"states"`
		Commands []Command `json:"commands"`
	}
	traces := map[string]trace{}
	record := func(name string, s *State, commands ...Command) *State {
		t.Helper()
		tr := trace{States: []View{s.Project(0)}, Commands: commands}
		for _, c := range commands {
			s = applyOK(t, s, c)
			tr.States = append(tr.States, s.Project(0))
		}
		traces[name] = tr
		return s
	}
	s := sponsorScene(t, "401", "405")
	setAction(&s.Players[0], "animals", 2, false)
	s.Players[0].Money = 60
	s.Players[0].BonusTiles = []string{"ignore_animal_requirements_3"}
	s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: Shapes()[5]}}
	s = record("animal", s, Command{Kind: "action", Action: "animals"}, Command{Kind: "choice", Cards: []string{"401"}, Enclosures: []int{1}, UseBonus: "ignore_animal_requirements_3"})
	if s.Players[0].hasBonus("ignore_animal_requirements_3") {
		t.Fatal("animal did not spend tile")
	}

	s = supportScene(t)
	s.Players[0].Played = []string{"417"}
	s.Players[0].BonusTiles = []string{"base_project_requirement_icon_1"}
	s = record("project", s, Command{Kind: "action", Action: "association"}, Command{Kind: "choice", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}, UseBonus: "base_project_requirement_icon_1"})
	if s.Players[0].hasBonus("base_project_requirement_icon_1") {
		t.Fatal("project did not spend tile")
	}

	for _, published := range []bool{false, true} {
		s = supportScene(t)
		s.Players[0].Hand = []string{"132"}
		s.Players[0].Universities = []string{"science"}
		s.Players[0].BonusTiles = []string{"base_project_requirement_icon_1"}
		name := "hand_project"
		if published {
			name = "published_project"
			s.Projects = append(s.Projects, Project{ID: "132", Row: "published", Occupied: []int{-1, -1, -1}})
		}
		s = record(name, s, Command{Kind: "action", Action: "association"}, Command{Kind: "choice", Tasks: []Task{{Kind: "project", Target: "132", Tier: 2}}})
		if !s.Players[0].hasBonus("base_project_requirement_icon_1") {
			t.Fatal("non-base project consumed tile")
		}
	}

	s = sponsorScene(t, "223")
	s.Players[0].BonusTiles = []string{"marketing"}
	s = record("marketing", s, Command{Kind: "useBonus", Choice: "marketing"}, Command{Kind: "choice", Cards: []string{"223"}})
	if s.Players[0].hasBonus("marketing") {
		t.Fatal("marketing did not spend tile")
	}

	s = sponsorScene(t)
	s.Players[0].BonusTiles = []string{"extra_shift_1"}
	s.Players[0].AssociationWorkers = map[string]int{"reputation": 1}
	s.Players[0].Available = 0
	s = record("extra_shift", s, Command{Kind: "useBonus", Choice: "extra_shift_1"}, Command{Kind: "choice", Target: "reputation"})
	if s.Players[0].Available != 1 || s.Players[0].hasBonus("extra_shift_1") {
		t.Fatal("extra shift did not return worker or spend tile")
	}

	s = effectState(t)
	s.Players[0].Objectives = []string{"001", "002"}
	if err := s.executeEffect(RuntimeEffect{Source: "adaptation_3", Op: "adapt", Amount: 3}); err != nil {
		t.Fatal(err)
	}
	s = record("adapt", s, Command{Kind: "choice", Cards: append([]string{}, s.Players[0].Objectives[:3]...)})
	if path == "" {
		return
	}
	raw, err := json.MarshalIndent(traces, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
}
