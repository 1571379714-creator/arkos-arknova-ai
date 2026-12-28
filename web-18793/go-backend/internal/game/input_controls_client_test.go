package game

import (
	"encoding/json"
	"os"
	"testing"
)

func TestInputControlsClientTrace(t *testing.T) {
	path := os.Getenv("ARKNOVA_INPUT_CONTROLS_TRACE")
	if path == "" {
		t.Skip("developer UI trace")
	}
	type trace struct {
		States   []View    `json:"states"`
		Commands []Command `json:"commands"`
	}
	result := map[string]trace{}
	for _, name := range []string{"posturing", "assertion", "perception", "pouch", "mapPouch", "harbor", "hunter", "resistance"} {
		s := effectState(t)
		s.Players[0].Hand = []string{"201", "401", "405"}
		s.Players[0].Played = []string{"425"}
		s.Deck = []string{"401", "405", "417", "422"}
		var cmds []Command
		var effect RuntimeEffect
		switch name {
		case "posturing":
			effect = RuntimeEffect{Source: "513", Op: "posturing", Amount: 2}
			cmds = []Command{{Kind: "choice", Target: "pavilion", Cells: []Hex{{0, 2}}}, {Kind: "choice", Choice: "skip"}}
		case "assertion":
			effect = RuntimeEffect{Source: "499", Op: "assertion"}
		case "perception":
			effect = RuntimeEffect{Source: "503", Op: "perception_4"}
			cmds = []Command{{Kind: "choice", Cards: []string{"405", "417"}}}
		case "pouch":
			effect = RuntimeEffect{Source: "425", Op: "pouch", Amount: 2}
			cmds = []Command{{Kind: "choice", Cards: []string{"201", "401"}}}
		case "mapPouch":
			s.input("mapPouch", "地图奖励", 2, []string{"3"})
			cmds = []Command{{Kind: "choice", Cards: []string{"201"}}}
		case "harbor":
			s = mapped(t, "4")
			s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "kiosk", Cells: []Hex{{0, 5}}}}
			s.Players[0].Hand = []string{"401", "417"}
			s = applyOK(t, s, Command{Kind: "action", Action: "build", Mode: "x"})
			cmds = []Command{{Kind: "choice", Cards: []string{"417"}}}
		case "hunter":
			effect = RuntimeEffect{Source: "401", Op: "hunter", Amount: 2}
			cmds = []Command{{Kind: "choice", Cards: []string{"405"}}}
		case "resistance":
			effect = RuntimeEffect{Source: "401", Op: "resistance"}
		}
		if effect.Op != "" {
			if err := s.executeEffect(effect); err != nil {
				t.Fatal(name, err)
			}
		}
		if name == "assertion" {
			cmds = []Command{{Kind: "choice", Choice: s.Resolution.Input.Cards[0]}}
		}
		if name == "resistance" {
			cmds = []Command{{Kind: "choice", Cards: []string{s.Resolution.Input.Cards[0]}}}
		}
		tr := trace{States: []View{s.Project(0)}}
		for _, c := range cmds {
			s = applyOK(t, restoreAssociationState(t, s), c)
			tr.Commands = append(tr.Commands, c)
			tr.States = append(tr.States, s.Project(0))
			// Building effects settle before the next free-building decision.
			for len(s.Pending) > 0 && s.Pending[0].Kind == "effect" {
				c = Command{Kind: "choice", Choice: s.Resolution.Groups[0][0].ID}
				s = applyOK(t, s, c)
				tr.Commands = append(tr.Commands, c)
				tr.States = append(tr.States, s.Project(0))
			}
		}
		result[name] = tr
	}
	b, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
}
