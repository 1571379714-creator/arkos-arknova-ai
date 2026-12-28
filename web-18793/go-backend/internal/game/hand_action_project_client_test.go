package game

import (
	"encoding/json"
	"os"
	"testing"
)

// Client transport fixtures use existing Apply; no game rules or exercises are added.
func TestHandActionProjectClientTraces(t *testing.T) {
	type trace struct {
		States   []View    `json:"states"`
		Commands []Command `json:"commands"`
	}
	traces := map[string]trace{}
	record := func(name string, s *State, commands ...Command) *State {
		t.Helper()
		tr := trace{States: []View{s.Project(0)}, Commands: commands}
		for _, command := range commands {
			s = applyOK(t, s, command)
			tr.States = append(tr.States, s.Project(0))
		}
		traces[name] = tr
		return s
	}
	for _, actionKind := range []string{"animals", "sponsors"} {
		for _, boosted := range []bool{false, true} {
			s := sponsorScene(t, "405", "223")
			setAction(&s.Players[0], actionKind, 2, false)
			s.Players[0].X = 2
			n := 0
			name := actionKind + "_changed"
			if boosted {
				n = 2
				name = actionKind + "_same"
			}
			s = record(name, s, Command{Kind: "action", Action: actionKind, Boost: n, ConfirmTurn: true})
			if s.Resolution == nil || s.Resolution.Power != 2+n || s.Players[0].X != 2-n {
				t.Fatalf("%s did not lock expected power and spend X", name)
			}
		}
	}
	// 427's assertion acquires 110 through a real choice, then a later
	// Association action publishes it in the published row, preserving its tile.
	s := supportScene(t)
	s.Players[0].Hand = nil
	s.Players[0].Played = []string{"401", "215", "218"}
	s.Players[0].CardTokens = map[string]int{"215": 1, "218": 1}
	s.Players[0].BonusTiles = []string{"base_project_requirement_icon_1"}
	s.Projects = []Project{{ID: "103", Row: "base", Occupied: []int{-2, -1, -1}}}
	s.UnusedProjects = []string{"110"}
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Remaining: 0}
	if err := s.executeEffect(RuntimeEffect{Source: "427", Op: "assertion"}); err != nil {
		t.Fatal(err)
	}
	s = record("assertion_acquire", s, Command{Kind: "choice", Choice: "110"})
	if !contains(s.Players[0].Hand, "110") {
		t.Fatal("assertion did not acquire base project")
	}
	// Establish a fresh action window without altering production continuation rules.
	s.Phase = "playing"
	s.Resolution = nil
	s.Pending = nil
	s.Active = 0
	s.AwaitingConfirmation = false
	s.ConfirmationEnabled = false
	checking := applyOK(t, s, Command{Kind: "action", Action: "association", ConfirmTurn: true})
	for _, invalid := range []Command{
		{Kind: "choice", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}, UseBonus: "base_project_requirement_icon_1"},
		{Kind: "choice", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}, SpendCardTokens: []string{"215", "218"}},
	} {
		if _, err := Apply(checking, invalid); err == nil {
			t.Fatal("hand base project accepted starting-base-row substitution")
		}
	}
	s = record("assertion_publish", s, Command{Kind: "action", Action: "association", ConfirmTurn: true}, Command{Kind: "choice", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
	if len(s.Projects) != 2 || s.Projects[0].Row != "published" || s.Projects[0].Occupied[2] != 0 || contains(s.Players[0].Hand, "110") || !s.Players[0].hasBonus("base_project_requirement_icon_1") || s.Players[0].CardTokens["215"] != 1 || s.Players[0].CardTokens["218"] != 1 {
		t.Fatal("hand base project was not published or incorrectly consumed its tile")
	}
	s = supportScene(t)
	s.Players[0].Played = []string{"417", "215", "218"}
	s.Players[0].CardTokens = map[string]int{"215": 1, "218": 1}
	s.Players[0].BonusTiles = []string{"base_project_requirement_icon_1"}
	s = record("base_substitutions", s, Command{Kind: "action", Action: "association", ConfirmTurn: true}, Command{Kind: "choice", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}, UseBonus: "base_project_requirement_icon_1", SpendCardTokens: []string{"215", "218"}})
	if s.Players[0].hasBonus("base_project_requirement_icon_1") || s.Players[0].CardTokens["215"] != 0 || s.Players[0].CardTokens["218"] != 0 {
		t.Fatal("starting base row did not spend requested substitutions")
	}
	if path := os.Getenv("ARKNOVA_HAND_ACTION_PROJECT_TRACE"); path != "" {
		raw, err := json.MarshalIndent(traces, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
}
