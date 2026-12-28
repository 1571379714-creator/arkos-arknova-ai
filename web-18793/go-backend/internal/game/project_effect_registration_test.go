package game

import (
	"fmt"
	"reflect"
	"sort"
	"testing"
)

func TestEveryPrintedProjectRewardConvertsAndHasRuntimeHandler(t *testing.T) {
	for _, set := range []string{"base", "marine"} {
		t.Run(set, func(t *testing.T) {
			cards, err := OriginalDeck(set)
			if err != nil {
				t.Fatal(err)
			}
			count, projectCount := 0, 0
			ops := map[string]bool{}
			for _, card := range cards {
				if card.Kind != "project" && card.Kind != "baseProject" {
					continue
				}
				projectCount++
				d, err := RulesDefinition(set, card.ID)
				if err != nil {
					t.Fatal(err)
				}
				var rewards [][]byte
				for _, slot := range d.Project.Slots {
					for _, raw := range slot.Effects {
						rewards = append(rewards, raw)
					}
				}
				for _, raw := range d.Project.OnPublish {
					rewards = append(rewards, raw)
				}
				for i, raw := range rewards {
					t.Run(fmt.Sprintf("%s-%d", card.ID, i), func(t *testing.T) {
						s := sponsorScene(t)
						s.Ruleset = set
						s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "main"}
						e, err := s.projectEffect(card.ID, raw)
						if err != nil {
							t.Fatal("printed reward is not registered", err)
						}
						if err = s.executeEffect(e); err != nil {
							t.Fatal("registered reward has no executable handler", err)
						}
						ops[e.Op] = true
						count++
					})
				}
			}
			var names []string
			for op := range ops {
				names = append(names, op)
			}
			sort.Strings(names)
			t.Logf("%s: %d project cards, %d printed effect registrations, runtime ops=%v", set, projectCount, count, names)
		})
	}
}

func TestMarineProject139RightRewardMandatorySearchAndRestore(t *testing.T) {
	for _, hit := range []bool{false, true} {
		t.Run(map[bool]string{false: "no-hit", true: "sponsor-hit"}[hit], func(t *testing.T) {
			s := associationFourScene(t, 5, false)
			s.Players[0].Actions[4].Variant = 0
			s.Players[0].Universities = []string{"animal:primate"}
			s.Players[0].Played = []string{"456"}
			s.Players[0].Hand = nil
			s.Projects = []Project{{ID: "139", Row: "published", Occupied: []int{-1, -1, -1}}}
			s.Deck = []string{"201", "223", "236", "417"}
			if !hit {
				s.Deck = []string{"201", "223", "417"}
			}
			s.Discard = []string{"236"}
			s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "project", Target: "139", Tier: 2}}})
			s = chooseEffect(t, s, "group")
			s = restoreAssociationState(t, s)
			rejectUnchanged(t, s, Command{Kind: "choice", Choice: "skip"})
			s = chooseEffect(t, s, "project_search")
			wantDeck := []string{"201", "223", "417"}
			if hit {
				wantDeck = []string{"417", "201", "223"}
			}
			if !reflect.DeepEqual(s.Deck, wantDeck) || !reflect.DeepEqual(s.Discard, []string{"236"}) || contains(s.Players[0].Hand, "236") != hit || len(s.Project(1).Players[0].Hand) != 0 {
				t.Fatal("mandatory search changed miss order, recycled discard, or leaked private hand", s.Deck, s.Players[0].Hand)
			}
			s = chooseEffect(t, s, "gain")
			s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "cards"})
			s = chooseEffect(t, s, "project_cube")
			s = applyOK(t, s, Command{Kind: "choice", Choice: "income_money_5"})
			if s.Turn != 1 || !contains(s.Players[0].Claimed, "139") || s.Players[0].Conservation != 2 {
				t.Fatal("139 reward did not finish the real action")
			}
		})
	}
}
