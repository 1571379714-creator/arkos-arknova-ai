package game

import "testing"

func TestHarborCoverBonusChoosesAnyActionAndDoesNotRepeatCurrentBuild(t *testing.T) {
	for _, id := range []string{"4", "4a"} {
		for _, target := range []string{"build", "animals", "sponsors"} {
			t.Run(id+"/"+target, func(t *testing.T) {
				s := mapped(t, id)
				p := &s.Players[0]
				var reward Hex
				found := false
				for _, cell := range boardFor(p) {
					if cell.Bonus == "multiplier_1" {
						reward, found = cell.Hex, true
						break
					}
				}
				if !found {
					t.Fatal("map has no printed multiplier reward")
				}
				for _, cell := range boardFor(p) {
					if cell.Terrain == "land" && adjacent(cell.Hex, reward) {
						p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{cell.Hex}}}
						break
					}
				}
				setAction(p, "build", 1, true)
				s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "build", Buildings: []Building{{Kind: "enclosure", Cells: []Hex{reward}}}})
				s = chooseEffect(t, s, "place_multiplier")
				if s.Resolution.Input == nil || s.Resolution.Input.Kind != "attachMultiplier" {
					t.Fatal("reward lacks action-card choice")
				}
				rejectUnchanged(t, s, Command{Kind: "choice", Player: 0, Target: "invalid"})
				s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: target})
				if s.Players[0].Multipliers[target] != 1 || s.Turn != 1 || s.Resolution != nil || s.Players[0].Actions[0].Kind != "build" {
					t.Fatal("new token was lost or joined the current build")
				}
				if target == "sponsors" {
					s.Active, s.BreakLimit = 0, 100
					before := s.Players[0].Money
					power, _ := action(&s.Players[0], "sponsors")
					s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money"})
					if s.Resolution.Input.Kind != "repeatAction" {
						t.Fatal("next action did not offer repeat")
					}
					s = applyOK(t, s, Command{Kind: "choice", Player: 0, Mode: "money"})
					if s.Players[0].Money != before+2*power || s.Players[0].Multipliers[target] != 0 || s.Turn != 2 {
						t.Fatal("reward did not grant exactly one extra execution")
					}
				}
			})
		}
	}
}
