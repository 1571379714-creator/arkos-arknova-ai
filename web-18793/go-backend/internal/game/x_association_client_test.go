package game

import (
	"encoding/json"
	"os"
	"testing"
)

// Development-only UI traces, generated with the actual command reducer.
// No production exercise or state injection endpoint is added.
func TestXAssociationClientTrace(t *testing.T) {
	path := os.Getenv("ARKNOVA_X_ASSOCIATION_TRACE")
	if path == "" {
		t.Skip("developer trace export")
	}
	type trace struct {
		States   []View    `json:"states"`
		Commands []Command `json:"commands"`
	}
	result := map[string]trace{}
	for _, name := range []string{"first", "repeat", "extra", "specified", "donation", "reward"} {
		s := ready(t, 2, 88)
		setAction(&s.Players[0], "sponsors", 1, false)
		s.Players[0].X = 4
		cmds := []Command{{Kind: "action", Action: "sponsors", Mode: "x"}}
		switch name {
		case "repeat":
			s.Players[0].X = 3
			s.Players[0].Multipliers = map[string]int{"sponsors": 2}
			s = applyOK(t, s, cmds[0])
			cmds = []Command{{Kind: "choice", Mode: "x"}, {Kind: "choice", Choice: "finish"}}
		case "extra":
			s = associationFourScene(t, 5, false)
			s = applyOK(t, s, Command{Kind: "action", Action: "association", Mode: "determination"})
			s = chooseEffect(t, s, "determination")
			cmds = []Command{{Kind: "choice", Action: "association", Mode: "x"}}
		case "specified":
			s = effectState(t)
			s.Resolution.Phase = "after"
			s.Resolution.Remaining = 0
			if err := s.executeEffect(RuntimeEffect{Source: "409", Op: "action_association"}); err != nil {
				t.Fatal(err)
			}
			cmds = nil
		case "donation":
			s = associationThreeScene(t, 3, true)
			s.Players[0].X = 3
			s = applyOK(t, s, Command{Kind: "action", Action: "association", Boost: 1, Tasks: []Task{{Kind: "reputation"}}})
			cmds = []Command{{Kind: "choice", Choice: "donate"}}
		case "reward":
			s = associationThreeScene(t, 3, false)
			s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
			cmds = []Command{{Kind: "choice", Choice: s.Resolution.Groups[0][0].ID}}
		}
		tr := trace{Commands: cmds, States: []View{s.Project(0)}}
		for _, c := range cmds {
			s = applyOK(t, restoreAssociationState(t, s), c)
			tr.States = append(tr.States, s.Project(0))
		}
		result[name] = tr
	}
	b, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
}
