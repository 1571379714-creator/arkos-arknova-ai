package game

import (
	"encoding/json"
	"os"
	"testing"
)

func TestExtraActionClientTrace(t *testing.T) {
	path := os.Getenv("ARKNOVA_EXTRA_ACTION_TRACE")
	if path == "" {
		t.Skip("developer UI trace; no exercise added")
	}
	s, err := NewExercise("marine-association-4-determination", 1)
	if err != nil {
		t.Fatal(err)
	}
	s.Players[0].X = 1
	s = applyOK(t, s, Command{Kind: "action", Action: "association"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "determination"})
	s = chooseEffect(t, s, "determination")
	if s.Resolution == nil || s.Resolution.Input == nil || s.Resolution.Input.Kind != "extraAction" || s.Players[0].X != 1 {
		t.Fatal("expected extra action with one X")
	}
	command := Command{Kind: "choice", Action: "cards", Boost: 1}
	states := []View{s.Project(0)}
	s = applyOK(t, s, command)
	if s.Players[0].X != 0 {
		t.Fatalf("extra action should spend one X; got %d", s.Players[0].X)
	}
	states = append(states, s.Project(0))
	data, err := json.Marshal(map[string]any{"states": states, "commands": []Command{command}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
}
