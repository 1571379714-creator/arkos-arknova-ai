package game

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

var matrixMapIDs = []string{"0", "A", "1", "1a", "2", "2a", "3", "3a", "4", "4a", "5", "5a", "6", "6a", "7", "7a", "8", "8a", "9", "10", "11", "12", "13", "14", "T1"}

func matrixCandidates(s *State) []Command {
	// Prefer a legal target to voluntarily skipping a tied hypnosis attack.
	if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "hypnosisTarget" {
		out := []Command{}
		for _, target := range s.Resolution.Input.Cards {
			out = append(out, Command{Kind: "choice", Player: s.Pending[0].Player, Choice: target, ConfirmTurn: true})
		}
		return append(out, draftMatchCandidates(s)...)
	}
	return draftMatchCandidates(s)
}

func matrixSave(t *testing.T, file string, data any) {
	t.Helper()
	dir := os.Getenv("ARKNOVA_MATRIX_TRACE_DIR")
	if dir == "" {
		return
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(data)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(dir, file), b, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestMarineDraftAdvancedMapMatrix(t *testing.T) {
	for index, focus := range matrixMapIDs {
		count := 2 + index%3
		t.Run(fmt.Sprintf("M%02d-%dp-map%s", index, count, focus), func(t *testing.T) {
			names, maps := []string{}, []string{}
			for who := 0; who < count; who++ {
				names = append(names, fmt.Sprintf("园长%d", who+1))
				maps = append(maps, matrixMapIDs[(index+7*who)%len(matrixMapIDs)])
			}
			o := matchOptions()
			o.Ruleset, o.Peaceful, o.ActionCards, o.Maps = "marine", false, "draft", maps
			seed := uint64(280000 + index)
			s, err := NewConfigured(names, seed, o)
			if err != nil {
				t.Fatal(err)
			}
			initial := Clone(s)
			commands := []Command{}
			retries := []standardMatchRetry{}
			var turnStart *State
			turnCommandStart := 0
			repairNext := false
			for step := 0; s.Phase != "ended" && step < 5000; step++ {
				if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "venomRepair" {
					if turnStart == nil || turnStart.Turn != s.Turn || turnStart.Active != s.Active || len(retries) >= 30 {
						t.Fatal("venom repair checkpoint missing or retry bound exceeded")
					}
					retries = append(retries, standardMatchRetry{Turn: s.Turn, Player: s.Active, Reason: "mandatory insolvency: reset entire current turn and prefer poisoned-card X or sponsor income", RemovedCommands: len(commands) - turnCommandStart})
					commands = commands[:turnCommandStart]
					s = Clone(turnStart)
					repairNext = true
				}
				if s.Phase == "playing" && len(s.Pending) == 0 && s.Resolution == nil && !s.AwaitingConfirmation && !s.InBreak {
					turnStart, turnCommandStart = Clone(s), len(commands)
				}
				candidates := matrixCandidates(s)
				if repairNext {
					candidates = standardMatchRepairCandidates(s)
				}
				var next *State
				var chosen Command
				failures := []string{}
				for _, c := range candidates {
					next, err = Apply(s, c)
					if err == nil {
						chosen = c
						break
					}
					if standardMatchUnimplemented(err) {
						matrixSave(t, fmt.Sprintf("blocked-matrix-%02d.json", index), map[string]any{"index": index, "maps": maps, "seed": seed, "options": o, "state": s, "command": c, "error": err.Error(), "acceptedCommands": commands})
						t.Fatalf("unsupported matrix rule turn=%d maps=%v seed=%d command=%+v: %v", s.Turn, maps, seed, c, err)
					}
					if len(failures) < 12 {
						failures = append(failures, err.Error())
					}
				}
				if next == nil {
					matrixSave(t, fmt.Sprintf("blocked-matrix-%02d.json", index), map[string]any{"index": index, "maps": maps, "seed": seed, "options": o, "state": s, "error": "candidate driver stuck", "failures": failures, "acceptedCommands": commands})
					t.Fatalf("matrix stuck turn=%d maps=%v seed=%d pending=%+v failures=%v", s.Turn, maps, seed, s.Pending, failures)
				}
				commands = append(commands, chosen)
				s = next
				repairNext = false
				for _, p := range s.Players {
					if p.Money < 0 || p.X < 0 || p.X > 5 || p.Available < 0 || p.Available > p.Workers || s.Phase != "actionDraft" && len(p.Actions) != 5 {
						t.Fatal("matrix resource invariant", p.ID)
					}
				}
				if s.Phase != "ended" {
					for who := range s.Players {
						for other, p := range s.Project(who).Players {
							if other != who && (len(p.Hand) > 0 || len(p.Objectives) > 0) {
								t.Fatal("matrix private cards leaked")
							}
						}
					}
				}
			}
			actions, faces, attacks := map[string]int{}, map[string]int{}, map[string]int{}
			for _, c := range commands {
				if c.Kind == "action" {
					actions[c.Action]++
					if variant := actionVariant(&initial.Players[c.Player], c.Action); variant > 0 && c.Mode != "x" {
						_, up := action(&initial.Players[c.Player], c.Action)
						face := "I"
						if up {
							face = "II"
						}
						faces[fmt.Sprintf("%s_%d:%s", c.Action, variant, face)]++
					}
				}
				if initial.Resolution != nil && initial.Resolution.Input != nil && initial.Resolution.Input.Kind == "hypnosisAction" && c.Action != "" {
					attacks["hypnosisBorrow"]++
				}
				if initial.Resolution != nil && len(initial.Pending) > 0 && initial.Pending[0].Kind == "effect" {
					for _, group := range initial.Resolution.Groups {
						for _, e := range group {
							if e.ID == c.Choice && contains([]string{"venom", "constriction", "pilfering_1", "pilfering_2", "hypnosis"}, e.Op) {
								attacks[e.Op]++
							}
						}
					}
				}
				initial, err = Apply(initial, c)
				if err != nil {
					t.Fatal("matrix deterministic replay", err)
				}
			}
			if s.Phase != "ended" || len(s.ScoreDetails) == 0 || s.Round < 3 || len(actions) != 5 || !reflect.DeepEqual(initial, s) {
				t.Fatalf("matrix incomplete or replay differs: phase=%s turn=%d round=%d actions=%v", s.Phase, s.Turn, s.Round, actions)
			}
			file := fmt.Sprintf("matrix-%02d-%dp.json", index, count)
			matrixSave(t, file, map[string]any{"schema": "arknova-training-matrix-match/v1", "index": index, "focusMap": focus, "maps": maps, "players": count, "names": names, "seed": seed, "options": o, "commands": commands, "final": s.Project(0), "variantFaces": faces, "attacks": attacks, "venomRetries": retries, "validation": "ordinary random action draft and opening; mixed maps; deterministic complete replay, private/resource checks, final score; limited continuity evidence"})
			t.Logf("index=%02d players=%d maps=%v seed=%d turns=%d breaks=%d commands=%d faces=%v attacks=%v retries=%d", index, count, maps, seed, s.Turn, s.Round-1, len(commands), faces, attacks, len(retries))
		})
	}
}

// These deliberately prepared scenes supplement faces absent from random games.
// They validate one ordinary action and its follow-up, not every printed branch.
func TestMarineAllVariantFacesOrdinaryActionSupplement(t *testing.T) {
	for _, kind := range []string{"animals", "build", "cards", "association", "sponsors"} {
		for variant := 1; variant <= 4; variant++ {
			for _, up := range []bool{false, true} {
				face := "I"
				if up {
					face = "II"
				}
				t.Run(fmt.Sprintf("%s_%d-%s", kind, variant, face), func(t *testing.T) {
					var s *State
					c := Command{Kind: "action", Action: kind}
					switch kind {
					case "animals":
						s = marineAnimalsScene(t, variant, 5, up, "486")
						c.Cards, c.Enclosures = []string{"486"}, []int{1}
						c.AnimalExtraPayment = variant == 3 && up
						if up {
							// Strength five first asks about its normal reputation bonus.
							c.Cards, c.Enclosures, c.AnimalExtraPayment = nil, nil, false
						}
					case "build":
						s = marineBuildScene(t, variant, 5, up)
						c.Buildings = []Building{{Kind: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)}}
					case "cards":
						s = marineCardsScene(t, variant, 5, up)
					case "association":
						s = associationFourScene(t, 5, up)
						s.Players[0].Actions[4].Variant = variant
						c.Tasks = []Task{{Kind: "reputation"}}
					case "sponsors":
						s = marineSponsorsScene(t, variant, 5, up)
						c.Mode = "money"
					}
					start := Clone(s)
					commands := []Command{c}
					var err error
					s, err = Apply(s, c)
					if err != nil {
						t.Fatal(err)
					}
					for step := 0; s.Turn == 0 && step < 100; step++ {
						var next *State
						for _, choice := range matrixCandidates(s) {
							next, err = Apply(s, choice)
							if err == nil {
								commands = append(commands, choice)
								break
							}
							if standardMatchUnimplemented(err) {
								t.Fatal(err)
							}
						}
						if next == nil {
							t.Fatalf("supplement stuck: pending=%+v last error=%v", s.Pending, err)
						}
						s = next
					}
					if s.Turn != 1 || s.Resolution != nil || len(s.Pending) != 0 {
						t.Fatal("ordinary variant action did not finish")
					}
					p, before := s.Players[0], start.Players[0]
					switch kind {
					case "animals":
						if !contains(p.Played, "486") {
							t.Fatal("animal did not enter zoo")
						}
					case "build":
						if len(p.Enclosures) <= len(before.Enclosures) {
							t.Fatal("building not placed")
						}
					case "cards":
						if len(p.Hand) == 0 {
							t.Fatal("cards were not drawn")
						}
					case "association":
						if p.Reputation <= before.Reputation {
							t.Fatal("association task not completed")
						}
					case "sponsors":
						if p.Money <= before.Money {
							t.Fatal("sponsor income not paid")
						}
					}
					for _, accepted := range commands {
						start, err = Apply(start, accepted)
						if err != nil {
							t.Fatal(err)
						}
					}
					if !reflect.DeepEqual(start, s) {
						t.Fatal("supplement replay differs")
					}
					matrixSave(t, fmt.Sprintf("supplement-%s-%d-%s.json", kind, variant, face), map[string]any{"kind": kind, "variant": variant, "face": face, "commands": len(commands), "prepared": true, "passed": true, "scope": "one ordinary action and continuation; deterministic replay; no claim to exhaustive printed branches"})
					t.Logf("prepared %s_%d:%s ordinary action and continuation: %d commands", kind, variant, face, len(commands))
				})
			}
		}
	}
}
