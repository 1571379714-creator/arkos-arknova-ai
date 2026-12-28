package game

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func draftMatchCandidates(s *State) []Command {
	if s.ActionDraft != nil {
		who := s.Pending[0].Player
		cards := []string{}
		if s.ActionDraft.Round < 3 {
			cards = append(cards, s.ActionDraft.Packets[who][0])
		} else {
			d := s.ActionDraft
			for i, a := range d.Kept[who] {
				first, _ := actionDraftCard(a)
				for _, b := range d.Kept[who][i+1:] {
					second, _ := actionDraftCard(b)
					pair := []string{a, b}
					if first.Kind == second.Kind || len(d.Required[who]) > 0 && !contains(pair, d.Required[who][0]) {
						continue
					}
					cards = pair
					break
				}
				if len(cards) > 0 {
					break
				}
			}
		}
		return []Command{{Kind: "actionDraft", Player: who, Cards: cards}}
	}
	if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "pilferPayment" {
		out := []Command{}
		for _, choice := range s.Resolution.Input.Cards {
			out = append(out, Command{Kind: "choice", Player: s.Pending[0].Player, Choice: choice, ConfirmTurn: true})
		}
		return out
	}
	return standardMatchCandidates(s)
}
func TestMarineDraftRandomOpeningToFinalScore(t *testing.T) {
	for _, ruleset := range []string{"marine"} {
		for _, count := range []int{2, 3, 4} {
			t.Run(fmt.Sprintf("%s-%dp", ruleset, count), func(t *testing.T) {
				names, maps := []string{}, []string{}
				for i := 0; i < count; i++ {
					names = append(names, fmt.Sprintf("园长%d", i+1))
					maps = append(maps, "0")
				}
				options := matchOptions()
				options.Peaceful, options.Ruleset, options.Maps, options.ActionCards = false, ruleset, maps, "draft"
				seed := uint64(2300 + count)
				s, err := NewConfigured(names, seed, options)
				if err != nil {
					t.Fatal(err)
				}
				initial := Clone(s)
				commands := []Command{}
				retries := []standardMatchRetry{}
				actions, attacks := map[string]int{}, map[string]int{}
				variants := map[string]int{}
				var turnStart *State
				turnCommandStart := 0
				repairNext := false
				for step := 0; s.Phase != "ended" && step < 4000; step++ {
					if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "venomRepair" {
						if turnStart == nil || turnStart.Turn != s.Turn || turnStart.Active != s.Active || len(retries) > 25 {
							t.Fatalf("venom repair missing a turn checkpoint: turn=%d retry=%d", s.Turn, len(retries))
						}
						retries = append(retries, standardMatchRetry{Turn: s.Turn, Player: s.Active, Reason: "mandatory venom insolvency: reset whole turn and prefer poisoned-card X or sponsor income", RemovedCommands: len(commands) - turnCommandStart})
						commands = commands[:turnCommandStart]
						s = Clone(turnStart)
						repairNext = true
					}
					if len(s.Pending) == 0 && s.Resolution == nil && !s.AwaitingConfirmation && !s.InBreak {
						turnStart, turnCommandStart = Clone(s), len(commands)
					}
					candidates := draftMatchCandidates(s)
					if repairNext {
						candidates = standardMatchRepairCandidates(s)
					}
					var next *State
					var accepted Command
					failures := []string{}
					for _, c := range candidates {
						next, err = Apply(s, c)
						if err == nil {
							accepted = c
							break
						}
						if standardMatchUnimplemented(err) {
							if dir := os.Getenv("ARKNOVA_STANDARD_MATCH_TRACE_DIR"); dir != "" {
								if saveErr := os.MkdirAll(dir, 0700); saveErr != nil {
									t.Fatal(saveErr)
								}
								var facts Definition
								if len(c.Tasks) > 0 {
									facts, _ = s.definition(c.Tasks[0].Target)
								}
								data, saveErr := json.Marshal(map[string]any{"state": s, "command": c, "error": err.Error(), "facts": facts, "acceptedCommands": commands, "seed": seed, "options": options})
								if saveErr != nil {
									t.Fatal(saveErr)
								}
								if saveErr = os.WriteFile(filepath.Join(dir, fmt.Sprintf("blocked-%dp.json", count)), data, 0600); saveErr != nil {
									t.Fatal(saveErr)
								}
							}
							t.Fatalf("unsupported standard match rule at turn=%d: %+v: %v", s.Turn, c, err)
						}
						if len(failures) < 8 {
							failures = append(failures, err.Error())
						}
					}
					if next == nil {
						t.Fatalf("stuck standard match turn=%d pending=%+v resolution=%+v failures=%v last=%+v", s.Turn, s.Pending, s.Resolution, failures, commands[max(0, len(commands)-4):])
					}
					if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "hypnosisAction" && accepted.Action != "" {
						attacks["hypnosisBorrow"]++
					}
					if len(s.Pending) > 0 && s.Pending[0].Kind == "effect" && s.Resolution != nil {
						for _, group := range s.Resolution.Groups {
							for _, e := range group {
								if e.ID == accepted.Choice && contains([]string{"venom", "constriction", "pilfering_1", "pilfering_2", "hypnosis"}, e.Op) {
									attacks[e.Op]++
								}
							}
						}
					}
					commands = append(commands, accepted)
					s = next
					repairNext = false
					for _, p := range s.Players {
						if p.Money < 0 || p.Available < 0 || p.X < 0 || p.X > 5 || s.Phase != "actionDraft" && len(p.Actions) != 5 {
							t.Fatalf("resource invariant: %+v", p)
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
				}
				for _, c := range commands {
					if c.Kind == "action" {
						actions[c.Action]++
						if v := actionVariant(&initial.Players[c.Player], c.Action); v > 0 && c.Mode != "x" {
							variants[fmt.Sprintf("%s_%d", c.Action, v)]++
						}
					}
					initial, err = Apply(initial, c)
					if err != nil {
						t.Fatal("whole-match replay", err)
					}
				}
				if s.Phase != "ended" || s.Round < 3 || len(actions) != 5 || len(variants) < 2 || len(s.ScoreDetails) == 0 || !reflect.DeepEqual(initial, s) {
					t.Fatalf("standard match incomplete or replay diverged: turn=%d round=%d actions=%v phase=%s", s.Turn, s.Round, actions, s.Phase)
				}
				t.Logf("ruleset=%s players=%d seed=%d turns=%d breaks=%d commands=%d variants=%v attacks=%v venomRetries=%d", ruleset, count, seed, s.Turn, s.Round-1, len(commands), variants, attacks, len(retries))
				if dir := os.Getenv("ARKNOVA_STANDARD_MATCH_TRACE_DIR"); dir != "" {
					if err := os.MkdirAll(dir, 0700); err != nil {
						t.Fatal(err)
					}
					trace := map[string]any{"schema": "arknova-training-draft-match-trace/v1", "ruleset": ruleset, "players": count, "names": names, "seed": seed, "options": options, "commands": commands, "final": s.Project(0), "variantExecutions": variants, "attacks": attacks, "venomRetries": retries, "validation": "ordinary random action draft and opening, distinct drafted variants actually executed, all five actions, final score, resource/privacy invariants, deterministic replay; continuity only, not exhaustive rules certification"}
					data, err := json.Marshal(trace)
					if err != nil {
						t.Fatal(err)
					}
					if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("draft-%s-%dp.json", ruleset, count)), data, 0600); err != nil {
						t.Fatal(err)
					}
				}
			})
		}
	}
}
