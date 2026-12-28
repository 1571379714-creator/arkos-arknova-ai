package game

import (
	"encoding/json"
	"os"
	"testing"
)

// Fixture setup uses existing test scenes. Every recorded transition is actual
// Apply; no exercise, user save or claimed historical match is created.
func TestVariantActionsClientTrace(t *testing.T) {
	path := os.Getenv("ARKNOVA_VARIANT_UI_TRACE")
	if path == "" {
		t.Skip("opt-in real Apply UI projections")
	}
	cases := map[string]any{}
	record := func(name string, s *State, commands ...Command) *State {
		t.Helper()
		states := []View{s.Project(0)}
		for _, c := range commands {
			s = applyOK(t, s, c)
			states = append(states, s.Project(0))
		}
		cases[name] = map[string]any{"states": states, "commands": commands, "method": "test fixture setup; every recorded transition is real game.Apply"}
		return s
	}
	s := hypnosisWindow(t, "cards", 3, true)
	s.Exercise = ""
	s.Players[1].Actions[2].Variant = 3
	s.Players[0].Hand = nil
	record("hypnosisSnapTwo", s, Command{Kind: "choice", Action: "cards", Mode: "snap", Boost: 2, Slots: []int{0, 5}})
	s = hypnosisWindow(t, "cards", 3, true)
	s.Exercise = ""
	s.Players[1].Actions[2].Variant = 2
	record("hypnosisCardsTwo", s, Command{Kind: "choice", Action: "cards"})

	s, err := NewExercise("marine-association-4-determination", 1)
	if err != nil {
		t.Fatal(err)
	}
	s.Players[0].Actions = []ActionCard{{Kind: "animals"}, {Kind: "build"}, {Kind: "sponsors"}, {Kind: "cards", Variant: 3, Upgraded: true}, {Kind: "association", Variant: 4}}
	s = applyOK(t, s, Command{Kind: "action", Action: "association"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "determination"})
	s = chooseEffect(t, s, "determination")
	s.Exercise = ""
	s.Players[0].Hand = nil
	record("extraSnapTwo", s, Command{Kind: "choice", Action: "cards", Mode: "snap", Slots: []int{0, 5}})

	s = marineCardsScene(t, 3, 5, true)
	s.Players[0].Hand = nil
	s.Players[0].Multipliers = map[string]int{"cards": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "cards", Mode: "snap", Slots: []int{0, 1}})
	s.Exercise = ""
	record("repeatSnapTwo", s, Command{Kind: "choice", Mode: "snap", Slots: []int{2, 3}})

	s = extraBuildScene(t, 1, false)
	s = applyOK(t, s, Command{Kind: "action", Action: "build"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "extraBuilding", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{0, 3}}}}})
	s.Exercise = ""
	record("extraBuildingFinish", s, Command{Kind: "choice", Choice: "finish"})

	s = marineAnimalsScene(t, 3, 3, true, "405", "419")
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	s.Exercise = ""
	before := s.Players[0].Money
	d, err := s.definition("405")
	if err != nil {
		t.Fatal(err)
	}
	s = record("animalExtraPayment", s, Command{Kind: "choice", Cards: []string{"405"}, Enclosures: []int{1}, AnimalExtraPayment: true})
	if s.Players[0].Money != before-d.Animal.Cost-2 {
		t.Fatal("optional payment not included in admission cost")
	}
	found := false
	for _, group := range s.Resolution.Groups {
		for _, e := range group {
			if e.Source == "animals_3" && e.Op == "gain" && e.Resource == "appeal" && e.Amount == 1 {
				found = true
			}
		}
	}
	if !found {
		t.Fatal("missing optional payment appeal reward")
	}
	b, err := json.MarshalIndent(map[string]any{"cases": cases, "method": "Actual game.Apply projected transitions from existing isolated test fixtures; no network engine, persisted match, exercise or historical replay."}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
}
