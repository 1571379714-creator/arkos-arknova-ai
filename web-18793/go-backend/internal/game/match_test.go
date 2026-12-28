package game

import (
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"sort"
	"strings"
	"testing"
)

// These are ordinary random openings, not altered exercise states. The simple
// legal-move driver verifies continuity, not strategy quality or rule fidelity.
func matchOptions() GameOptions {
	return GameOptions{PlayMode: "early-access", Ruleset: "base", RulesProfile: "bga", Peaceful: true, MapMode: "chosen", Maps: []string{"0", "0"}}
}

func matchTasks(s *State, p *Player) []Task {
	out := []Task{}
	ids := append([]string{}, p.Hand...)
	for _, q := range s.Projects {
		ids = append(ids, q.ID)
	}
	for _, id := range ids {
		d, _ := s.definition(id)
		if d.Kind != "project" && d.Kind != "baseProject" {
			continue
		}
		for tier := len(d.Project.Slots) - 1; tier >= 0; tier-- {
			animals := []string{""}
			if d.Project.Condition.Type == "release_animal" {
				animals = p.Played
			}
			for _, animal := range animals {
				if _, err := s.CheckSupport(p.ID, id, tier, animal); err == nil {
					out = append(out, Task{Kind: "project", Target: id, Tier: tier, Animal: animal})
				}
			}
		}
	}
	for _, id := range []string{"science", "reputation", "hand"} {
		out = append(out, Task{Kind: "university", Target: id})
	}
	for _, id := range continentTags {
		out = append(out, Task{Kind: "partner", Target: id})
	}
	out = append(out, Task{Kind: "reputation"})
	return out
}

func matchAnimalChoices(s *State, p *Player) []Command {
	out := []Command{}
	for _, id := range p.Hand {
		d, _ := s.definition(id)
		if d.Kind != "animal" {
			continue
		}
		for _, e := range p.Enclosures {
			if e.Animal == "" && e.Kind == "enclosure" && len(e.Cells) >= d.Animal.Size {
				out = append(out, Command{Cards: []string{id}, Enclosures: []int{e.ID}})
			}
		}
	}
	return out
}

func matchBuildings(s *State, p *Player) []Building {
	_, up := action(p, "build")
	power, _ := action(p, "build")
	if s.Resolution != nil && s.Resolution.Action == "build" {
		power = s.Resolution.Remaining
		up = s.Resolution.Upgraded
	}
	out := []Building{}
	// Prefer a useful enclosure; leave existing empty enclosures available.
	sizes := []int{}
	if len(p.Enclosures) < 14 {
		for _, id := range p.Hand {
			d, _ := s.definition(id)
			if d.Kind != "animal" || d.Animal.Size > power || d.Animal.Size*2 > p.Money {
				continue
			}
			available := false
			for _, e := range p.Enclosures {
				if e.Animal == "" && e.Kind == "enclosure" && len(e.Cells) >= d.Animal.Size {
					available = true
				}
			}
			if !available && !contains(sizes, d.Animal.Size) {
				sizes = append(sizes, d.Animal.Size)
			}
		}
	}
	for _, size := range sizes {
		shape := BuildingShapes()[fmt.Sprintf("enclosure:%d", size)]
		for _, cell := range boardFor(p) {
			for rotation := 0; rotation < 6; rotation++ {
				cells := []Hex{}
				for _, h := range shape {
					q, r := h.Q, h.R
					for j := 0; j < rotation; j++ {
						q, r = -r, q+r
					}
					cells = append(cells, Hex{Q: q + cell.Q, R: r + cell.R})
				}
				if ValidateBuild(p, cells, up) == nil {
					out = append(out, Building{Kind: "enclosure", Cells: cells})
					break
				}
			}
			if len(out) > 6 {
				break
			}
		}
	}
	for _, cell := range boardFor(p) {
		cells := []Hex{cell.Hex}
		if ValidateBuild(p, cells, up) == nil {
			out = append(out, Building{Kind: "pavilion", Cells: cells})
		}
	}
	return out
}

func matchCandidates(s *State) []Command {
	who := s.Active
	kind := "action"
	if len(s.Pending) > 0 {
		who = s.Pending[0].Player
		kind = "choice"
	}
	p := &s.Players[who]
	out := []Command{}
	if len(s.Pending) > 0 {
		q := s.Pending[0]
		switch q.Kind {
		case "returnWorker":
			for _, task := range []string{"reputation", "partner", "university", "project"} {
				if p.AssociationWorkers[task] > 0 {
					out = append(out, Command{Target: task})
				}
			}
			out = append(out, Command{Choice: "skip"})
		case "keep":
			out = append(out, Command{Cards: append([]string{}, p.Hand[:q.Count]...)})
		case "discard":
			out = append(out, Command{Cards: append([]string{}, p.Hand[:q.Count]...)})
		case "objective":
			out = append(out, Command{Choice: p.Objectives[0]})
		case "upgrade", "milestone":
			for _, a := range []string{"association", "build", "cards", "animals", "sponsors"} {
				out = append(out, Command{Choice: "upgrade", Target: a})
			}
			out = append(out, Command{Choice: "worker"})
		case "conservationBonus":
			out = append(out, Command{Choice: "money"})
		case "reputationBonus":
			out = append(out, Command{Choice: "appeal"})
		case "reputationDraw":
			out = append(out, Command{Choice: "deck"})
		case "effect":
			for _, e := range s.Resolution.Groups[0] {
				out = append(out, Command{Choice: e.ID})
			}
		case "associationNext":
			if s.Resolution.Played > 0 {
				out = append(out, Command{Choice: "donate"}, Command{Choice: "finish"})
			}
			for _, task := range matchTasks(s, p) {
				out = append(out, Command{Tasks: []Task{task}})
			}
		case "animalNext":
			out = append(out, matchAnimalChoices(s, p)...)
			out = append(out, Command{Choice: "finish"})
		case "sponsorNext":
			for _, id := range p.Hand {
				d, _ := s.definition(id)
				if d.Kind == "sponsor" && !d.Sponsor.UniqueBuilding.Present {
					out = append(out, Command{Cards: []string{id}})
				}
			}
			out = append(out, Command{Choice: "finish"})
		case "buildNext":
			if s.Resolution.Played > 0 {
				out = append(out, Command{Choice: "finish"})
			}
			for _, b := range matchBuildings(s, p) {
				out = append(out, Command{Buildings: []Building{b}})
			}
		case "effectInput":
			in := s.Resolution.Input
			switch in.Kind {
			case "repeatAction":
				if s.Resolution.RepeatAction == "sponsors" {
					out = append(out, Command{Mode: "money"})
				}
				out = append(out, Command{})
			case "projectCube":
				for _, id := range []string{"income_conservation_1", "worker_1", "income_money_5", "money_12", "x_3", "reputation_2", "snap", "free_standard_2"} {
					out = append(out, Command{Choice: id})
				}
			case "extraAction":
				out = append(out, Command{Action: "sponsors", Mode: "money"}, Command{Choice: "skip"}, Command{Action: "cards"})
			case "adapt":
				out = append(out, Command{Cards: append([]string{}, p.Objectives[:in.Count]...)})
			case "hunter":
				for _, id := range s.Revealed {
					out = append(out, Command{Cards: []string{id}})
				}
			case "perception":
				if len(in.Cards) >= in.Count {
					out = append(out, Command{Cards: append([]string{}, in.Cards[:in.Count]...)})
				}
			case "resistance", "scavengingPick", "drawKeep":
				for _, id := range in.Cards {
					out = append(out, Command{Cards: []string{id}, Choice: id})
				}
			case "animalReputation":
				out = append(out, Command{Choice: "gain"})
			case "takeInRange", "cardsDraw":
				out = append(out, Command{Choice: "deck"})
			case "snap":
				for i, id := range s.Display {
					if id != "" {
						out = append(out, Command{Slots: []int{i}})
					}
				}
			default:
				out = append(out, Command{Choice: "skip"}, Command{Choice: "finish"}, Command{Choice: "small"}, Command{Choice: "large"})
				for _, id := range in.Cards {
					out = append(out, Command{Choice: id, Target: id, Cards: []string{id}})
				}
				out = append(out, Command{})
			}
		}
	} else if s.AwaitingConfirmation {
		kind = "confirmTurn"
		out = append(out, Command{})
	} else {
		// Exercise all five actions through the same public intents as a person.
		if s.Turn%10 == 0 && len(p.Hand) < 8 {
			out = append(out, Command{Action: "cards"})
		}
		for _, c := range matchAnimalChoices(s, p) {
			c.Action = "animals"
			out = append(out, c)
		}
		for _, id := range p.Hand {
			d, _ := s.definition(id)
			if d.Kind == "sponsor" && !d.Sponsor.UniqueBuilding.Present {
				out = append(out, Command{Action: "sponsors", Cards: []string{id}})
			}
		}
		if p.Available > 0 {
			for _, task := range matchTasks(s, p) {
				out = append(out, Command{Action: "association", Tasks: []Task{task}})
			}
		}
		if p.Money >= 6 {
			for _, b := range matchBuildings(s, p) {
				out = append(out, Command{Action: "build", Buildings: []Building{b}})
			}
		}
		out = append(out, Command{Action: "sponsors", Mode: "money"}, Command{Action: "cards"})
	}
	for i := range out {
		out[i].Kind = kind
		out[i].Player = who
		out[i].ConfirmTurn = true
	}
	return out
}

func TestEarlyAccessRandomOpeningToFinalScore(t *testing.T) {
	seeds := []uint64{88, 20261009, 71421}
	for _, seed := range seeds {
		t.Run(fmt.Sprint(seed), func(t *testing.T) {
			s, err := NewConfigured([]string{"红方园长", "蓝方园长"}, seed, matchOptions())
			if err != nil {
				t.Fatal(err)
			}
			initial := Clone(s)
			commands := []Command{}
			actions := map[string]int{}
			played := map[string]bool{}
			for step := 0; s.Phase != "ended" && step < 2400; step++ {
				var next *State
				var accepted Command
				failures := []string{}
				for _, c := range matchCandidates(s) {
					next, err = Apply(s, c)
					if err == nil {
						accepted = c
						break
					}
					if strings.Contains(err.Error(), "未实现") || strings.Contains(err.Error(), "尚未接入") {
						t.Fatalf("unimplemented base match rule: %+v: %v", c, err)
					}
					if len(failures) < 4 {
						failures = append(failures, err.Error())
					}
				}
				if next == nil {
					t.Fatalf("stuck turn=%d round=%d pending=%+v resolution=%+v failures=%v", s.Turn, s.Round, s.Pending, s.Resolution, failures)
				}
				commands = append(commands, accepted)
				if accepted.Kind == "action" {
					actions[accepted.Action]++
				}
				s = next
				for _, p := range s.Players {
					if p.Money < 0 || p.Available < 0 || p.X < 0 || p.X > 5 || len(p.Actions) != 5 {
						t.Fatalf("resource invariant: %+v", p)
					}
					for _, id := range p.Played {
						played[id] = true
					}
				}
			}
			if s.Phase != "ended" {
				t.Fatalf("did not finish: turn=%d appeal/cp=%d/%d,%d/%d", s.Turn, s.Players[0].Appeal, s.Players[0].Conservation, s.Players[1].Appeal, s.Players[1].Conservation)
			}
			if s.Round < 3 || len(actions) != 5 || len(s.ScoreDetails) == 0 {
				t.Fatalf("insufficient match coverage round=%d actions=%v details=%d", s.Round, actions, len(s.ScoreDetails))
			}
			for _, c := range commands {
				initial, err = Apply(initial, c)
				if err != nil {
					t.Fatal("replay", err)
				}
			}
			if !reflect.DeepEqual(initial, s) {
				t.Fatal("whole-match replay diverged")
			}
			ids := []string{}
			for id := range played {
				ids = append(ids, id)
			}
			sort.Strings(ids)
			t.Logf("seed=%d turns=%d breaks=%d commands=%d actions=%v played=%v scores=%d/%d", seed, s.Turn, s.Round-1, len(commands), actions, ids, s.Players[0].Score, s.Players[1].Score)
			if path := os.Getenv("ARKNOVA_MATCH_TRACE"); path != "" && seed == 88 {
				b, _ := json.MarshalIndent(map[string]any{"seed": seed, "options": matchOptions(), "commands": commands, "final": s.Project(0)}, "", "  ")
				if err = os.WriteFile(path, b, 0600); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}
