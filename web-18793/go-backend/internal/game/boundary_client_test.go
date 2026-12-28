package game

import (
	"encoding/json"
	"os"
	"testing"
)

// Browser fixtures use genuine Apply transitions. These controlled states
// supplement, but do not stand in for, the random multiplayer matrix.
func TestBoundaryClientTrace28(t *testing.T) {
	path := os.Getenv("ARKNOVA_BOUNDARY_UI_TRACE")
	if path == "" {
		t.Skip("opt-in browser projections")
	}
	cases := map[string]any{}
	record := func(name string, s *State, commands ...Command) {
		t.Helper()
		s.Exercise = ""
		states := []View{s.Project(0)}
		for _, c := range commands {
			s = applyOK(t, s, c)
			states = append(states, s.Project(0))
		}
		cases[name] = map[string]any{"states": states, "commands": commands}
	}
	s := searchScene(t)
	s.Players[0].Played = []string{"535", "547", "548"}
	s.Players[0].Hand = []string{"401", "201"}
	if err := s.executeEffect(RuntimeEffect{Source: "535", Op: "symbiosis"}); err != nil {
		t.Fatal(err)
	}
	s.Pending = []Choice{{Player: 0, Kind: "effectInput", Count: 1, Reason: "选择共生能力"}}
	record("symbiosis", s, Command{Kind: "choice", Choice: "547:0"}, Command{Kind: "choice", Choice: "548:1"}, Command{Kind: "choice", Cards: []string{"401"}})
	s = marineSponsorsScene(t, 4, 5, false, "202", "405")
	s.Display = []string{"401", "402", "403", "404", "406", "407"}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	record("discardOnly", s, Command{Kind: "choice", Discard: []string{"202"}})
	s = associationTwoScene(t, 2, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "association"})
	record("zeroTask", s, Command{Kind: "choice", Tasks: []Task{{Kind: "reputation", ExtraWorkers: 2}}})
	s = marineSponsorsScene(t, 3, 1, true, "405", "223")
	coverHollywood(s, "8")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discount", Discard: []string{"405"}})
	record("zeroSponsor", s, Command{Kind: "choice", Cards: []string{"223"}, SponsorDiscount: true})
	b, err := json.MarshalIndent(map[string]any{"cases": cases, "method": "Controlled scene setup, every recorded transition is real Apply"}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
}
