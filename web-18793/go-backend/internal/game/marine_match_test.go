package game

import (
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"testing"
)

func TestMarineMapZeroAndAFullMatches(t *testing.T) {
	for _, players := range []int{2, 3, 4} {
		for _, mapID := range []string{"0", "A"} {
			t.Run(fmt.Sprintf("%dp-map%s", players, mapID), func(t *testing.T) {
				names := []string{}
				maps := []string{}
				for i := 0; i < players; i++ {
					names = append(names, fmt.Sprintf("园长%d", i+1))
					maps = append(maps, mapID)
				}
				options := matchOptions()
				options.Maps = maps
				options.Ruleset = "marine"
				seed := uint64(180 + players)
				s, err := NewConfigured(names, seed, options)
				if err != nil {
					t.Fatal(err)
				}
				if s.BreakLimit != map[int]int{2: 9, 3: 12, 4: 15}[players] || len(s.Projects) != map[int]int{2: 3, 3: 3, 4: 4}[players] {
					t.Fatal("player count setup incorrect")
				}
				initial := Clone(s)
				commands := []Command{}
				actions := map[string]int{}
				for step := 0; s.Phase != "ended" && step < 3500; step++ {
					var next *State
					var chosen Command
					failures := []string{}
					for _, c := range matchCandidates(s) {
						next, err = Apply(s, c)
						if err == nil {
							chosen = c
							break
						}
						if len(failures) < 4 {
							failures = append(failures, err.Error())
						}
					}
					if next == nil {
						t.Fatalf("stuck turn=%d pending=%+v failures=%v resolution=%+v last=%+v", s.Turn, s.Pending, failures, s.Resolution, commands[max(0, len(commands)-4):])
					}
					commands = append(commands, chosen)
					s = next
					if chosen.Kind == "action" {
						actions[chosen.Action]++
					}
					for _, p := range s.Players {
						if p.Money < 0 || p.Available < 0 || p.X < 0 || p.X > 5 {
							t.Fatal("invalid resources", p.ID)
						}
					}
					if s.Phase != "ended" {
						for who := range s.Players {
							for other, p := range s.Project(who).Players {
								if other != who && (len(p.Hand) > 0 || len(p.Objectives) > 0) {
									t.Fatal("private information leaked")
								}
							}
						}
					}
					if step%75 == 0 {
						s = restoreAssociationState(t, s)
					}
				}
				if s.Phase != "ended" || s.Round < 3 || len(actions) != 5 || len(s.ScoreDetails) == 0 {
					t.Fatalf("did not complete match turn=%d round=%d actions=%v", s.Turn, s.Round, actions)
				}
				for _, c := range commands {
					initial, err = Apply(initial, c)
					if err != nil {
						t.Fatal("replay", err)
					}
				}
				if !reflect.DeepEqual(initial, s) {
					t.Fatal("replay diverged")
				}
				t.Logf("players=%d map=%s turns=%d breaks=%d commands=%d actions=%v", players, mapID, s.Turn, s.Round-1, len(commands), actions)
				if dir := os.Getenv("ARKNOVA_MARINE_MATCH_TRACE_DIR"); dir != "" {
					b, _ := json.Marshal(map[string]any{"seed": seed, "players": players, "options": options, "commands": commands, "final": s.Project(0)})
					if err = os.WriteFile(fmt.Sprintf("%s/marine-match-%dp-map%s.json", dir, players, mapID), b, 0600); err != nil {
						t.Fatal(err)
					}
				}
			})
		}
	}
}
