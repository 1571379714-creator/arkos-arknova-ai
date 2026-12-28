package game

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// This driver supplements the existing public-intent candidates for standard
// attacks. It does not modify the opening, deck, resources, or game reducer.
func standardMatchCandidates(s *State) []Command {
	out := []Command{}
	if s.Resolution != nil && s.Resolution.Input != nil && len(s.Pending) > 0 {
		in := s.Resolution.Input
		who := s.Pending[0].Player
		p := &s.Players[who]
		if in.Kind == "hypnosisAction" {
			for _, kind := range []string{"sponsors", "cards", "association", "build", "animals"} {
				if !contains(in.Cards, kind) {
					continue
				}
				for boost := 0; boost <= p.X; boost++ {
					c := Command{Kind: "choice", Player: who, Action: kind, Boost: boost, ConfirmTurn: true}
					if kind == "sponsors" {
						c.Mode = "money"
					}
					out = append(out, c)
				}
			}
		}
	}
	return append(out, matchCandidates(s)...)
}

func standardMatchRepairCandidates(s *State) []Command {
	p := &s.Players[s.Active]
	out := []Command{}
	for _, kind := range venomCards(p) {
		out = append(out, Command{Kind: "action", Player: p.ID, Action: kind, Mode: "x", ConfirmTurn: true})
	}
	for boost := 0; boost <= p.X; boost++ {
		out = append(out, Command{Kind: "action", Player: p.ID, Action: "sponsors", Mode: "money", Boost: boost, ConfirmTurn: true})
	}
	return out
}

type standardMatchRetry struct {
	Turn            int    `json:"turn"`
	Player          int    `json:"player"`
	Reason          string `json:"reason"`
	RemovedCommands int    `json:"removedCommands"`
}

func standardMatchUnimplemented(err error) bool {
	for _, phrase := range []string{"未实现", "尚未接入", "尚待", "尚未核实", "未核实"} {
		if strings.Contains(err.Error(), phrase) {
			return true
		}
	}
	return false
}

func TestStandardRandomOpeningToFinalScore(t *testing.T) {
	for _, ruleset := range []string{"base", "marine"} {
		for _, count := range []int{2, 3, 4} {
			t.Run(fmt.Sprintf("%s-%dp", ruleset, count), func(t *testing.T) {
				names, maps := []string{}, []string{}
				for i := 0; i < count; i++ {
					names = append(names, fmt.Sprintf("园长%d", i+1))
					maps = append(maps, "0")
				}
				options := matchOptions()
				options.Peaceful, options.Ruleset, options.Maps = false, ruleset, maps
				seed := uint64(180 + count)
				if ruleset == "base" && count == 2 {
					seed = 88
				}
				s, err := NewConfigured(names, seed, options)
				if err != nil {
					t.Fatal(err)
				}
				initial := Clone(s)
				commands := []Command{}
				retries := []standardMatchRetry{}
				actions, attacks := map[string]int{}, map[string]int{}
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
					candidates := standardMatchCandidates(s)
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
						if p.Money < 0 || p.Available < 0 || p.X < 0 || p.X > 5 || len(p.Actions) != 5 {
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
					}
					initial, err = Apply(initial, c)
					if err != nil {
						t.Fatal("whole-match replay", err)
					}
				}
				if s.Phase != "ended" || s.Round < 3 || len(actions) != 5 || len(s.ScoreDetails) == 0 || !reflect.DeepEqual(initial, s) {
					t.Fatalf("standard match incomplete or replay diverged: turn=%d round=%d actions=%v phase=%s", s.Turn, s.Round, actions, s.Phase)
				}
				t.Logf("ruleset=%s players=%d seed=%d turns=%d breaks=%d commands=%d attacks=%v venomRetries=%d", ruleset, count, seed, s.Turn, s.Round-1, len(commands), attacks, len(retries))
				if dir := os.Getenv("ARKNOVA_STANDARD_MATCH_TRACE_DIR"); dir != "" {
					if err := os.MkdirAll(dir, 0700); err != nil {
						t.Fatal(err)
					}
					trace := map[string]any{"schema": "arknova-training-standard-match-trace/v1", "ruleset": ruleset, "players": count, "names": names, "seed": seed, "options": options, "commands": commands, "final": s.Project(0), "attacks": attacks, "venomRetries": retries, "validation": "ordinary random opening, all five actions, final score, resource/privacy invariants, deterministic replay; continuity only, not exhaustive rules certification"}
					data, err := json.Marshal(trace)
					if err != nil {
						t.Fatal(err)
					}
					if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("standard-%s-%dp.json", ruleset, count)), data, 0600); err != nil {
						t.Fatal(err)
					}
				}
			})
		}
	}
}
