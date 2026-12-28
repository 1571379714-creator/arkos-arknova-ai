package game

import (
	"encoding/json"
	"os"
	"testing"
)

func TestMapControlsClientTrace(t *testing.T) {
	path := os.Getenv("ARKNOVA_MAP_CONTROLS_TRACE")
	if path == "" {
		t.Skip("opt-in browser check fixtures")
	}
	rows := map[string]any{}
	for _, id := range []string{"T1", "4"} {
		s := mapped(t, id)
		p := &s.Players[0]
		p.Hand = []string{"401", "417"}
		s.Options.Peaceful = true
		var command Command
		if id == "T1" {
			p.DiscardBoostUnlocked = true
			p.X = 2
			setAction(p, "sponsors", 5, false)
			command = Command{Kind: "action", Action: "sponsors", Mode: "money", Boost: 1, DiscardBoost: "401", ConfirmTurn: true}
		} else {
			p.Enclosures = []Enclosure{{ID: 1, Kind: "kiosk", Cells: []Hex{{0, 5}}}}
			command = Command{Kind: "harbor", Cards: []string{"401"}}
		}
		next := applyOK(t, s, command)
		rows[id] = map[string]any{"before": s.Project(0), "after": next.Project(0), "command": command}
	}
	b, _ := json.Marshal(rows)
	if err := os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
}
