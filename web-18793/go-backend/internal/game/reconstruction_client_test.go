package game

import (
	"encoding/json"
	"os"
	"testing"
)

func TestReconstructionClientTrace(t *testing.T) {
	path := os.Getenv("ARKNOVA_RECONSTRUCTION_TRACE")
	if path == "" {
		t.Skip("developer UI trace; no user exercise added")
	}
	s := reconstructionScene(t)
	commands := []Command{{Kind: "choice", Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: []Hex{{1, 2}}}, {Building: 2, Cells: []Hex{{0, 2}}}}}}
	states := []View{s.Project(0)}
	for _, c := range commands {
		s = applyOK(t, s, c)
		states = append(states, s.Project(0))
	}
	data, _ := json.Marshal(map[string]any{"states": states, "commands": commands})
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
}
