package game

import (
	"encoding/json"
	"os"
	"reflect"
	"testing"
)

func TestStrategyPaidAnimalValuesEarnedRewardsBeforeOptionalInput(t *testing.T) {
	s := marineAnimalsScene(t, 0, 2, false, "405")
	p := &s.Players[0]
	p.Money, p.Appeal = 62, 5
	p.Available = 0
	p.Objectives = nil
	for i := range p.Actions {
		if p.Actions[i].Kind == "cards" {
			p.Actions[i].Upgraded = true
		}
	}
	s.Display = []string{"101", "102", "103", "104", "105", "106"}
	play := Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"405"}, Enclosures: []int{p.Enclosures[0].ID}, ConfirmTurn: true}
	immediate, err := Apply(s, play)
	if err != nil {
		t.Fatal(err)
	}
	if immediate.Players[0].Appeal != p.Appeal || immediate.Players[0].Money >= p.Money || len(immediate.Resolution.Groups) == 0 {
		t.Fatal("fixture must charge before its animal reward")
	}
	settled := strategySettleKnownGains(immediate, 0)
	if settled.Players[0].Appeal != p.Appeal+3 || settled.Resolution == nil || len(settled.Resolution.Groups) == 0 || settled.Resolution.Groups[0][0].Op != "clever" {
		t.Fatal("must credit printed appeal and stop before optional clever")
	}
	assertStrategyPlayBeatsIdleAlternatives(t, s, play)
	a, err := StrategyAdvice(s, 0, 1)
	if err != nil || a.Recommendations[0].Command.Action != "animals" || !contains(a.Recommendations[0].Command.Cards, "405") {
		t.Fatalf("ready paid animal still lost to an idle action: %v %+v", err, a.Recommendations)
	}
}

func TestStrategySponsorValuesQueuedRewardsAndInstalledEngine(t *testing.T) {
	for _, id := range []string{"261", "219"} {
		t.Run(id, func(t *testing.T) {
			s := sponsorScene(t, id)
			p := &s.Players[0]
			p.Money, p.Appeal = 62, 5
			p.Available = 0
			p.Objectives = nil
			setAction(p, "sponsors", 5, true)
			for i := range p.Actions {
				if p.Actions[i].Kind == "cards" {
					p.Actions[i].Upgraded = true
				}
			}
			s.Display = []string{"101", "102", "103", "104", "105", "106"}
			play := Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{id}, ConfirmTurn: true}
			assertStrategyPlayBeatsIdleAlternatives(t, s, play)
			if id == "219" {
				known := map[string]bool{}
				installed := Clone(s)
				installed.Players[0].Played = []string{id}
				installed.Players[0].Hand = nil
				empty := Clone(installed)
				empty.Players[0].Played = nil
				if strategyPosition(installed, &installed.Players[0], known)-strategyPosition(empty, &empty.Players[0], known) < 2 {
					t.Fatal("installed terrain/adjoining-requirement engine lost its value")
				}
			}
		})
	}
}

func assertStrategyPlayBeatsIdleAlternatives(t *testing.T, s *State, play Command) {
	t.Helper()
	r, err := EvaluateStrategyCommand(s, 0, play)
	if err != nil {
		t.Fatal(err)
	}
	for _, idle := range []Command{{Kind: "action", Player: 0, Action: "cards", Mode: "snap", Slots: []int{0}, ConfirmTurn: true}, {Kind: "action", Player: 0, Action: "sponsors", Mode: "money", ConfirmTurn: true}} {
		alternative, err := EvaluateStrategyCommand(s, 0, idle)
		if err != nil {
			t.Fatal(err)
		}
		if r.Score <= alternative.Score {
			t.Fatalf("earned card payoff %.2f lost to %s %.2f", r.Score, alternative.Label, alternative.Score)
		}
	}
}

func TestStrategyKnownSettlementDoesNotDrawOrChooseOptionalEffects(t *testing.T) {
	s := sponsorScene(t)
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Groups: [][]RuntimeEffect{{{ID: "gain", Op: "gain", Resource: "appeal", Amount: 3}, {ID: "hunter", Op: "hunter", Amount: 4}}}}
	s.Pending = []Choice{{Player: 0, Kind: "effect", Count: 2}}
	before, _ := json.Marshal(s)
	settled := strategySettleKnownGains(s, 0)
	if settled.Players[0].Appeal != 3 || !reflect.DeepEqual(settled.Deck, s.Deck) || !reflect.DeepEqual(settled.Revealed, s.Revealed) || settled.Resolution.Groups[0][0].Op != "hunter" {
		t.Fatal("known settlement crossed an unknown-card boundary")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("settlement mutated the input state")
	}
	settled.Resolution.Input = &EffectInput{Kind: "animalReputation"}
	if strategySettleKnownGains(settled, 0) != settled {
		t.Fatal("settlement selected an optional input")
	}
	if strategyMoneyValue(62) != strategyMoneyValue(620) {
		t.Fatal("idle excess cash still grows heuristic value")
	}
}

// Opt-in diagnosis reads only the room's replay fields. Authentication hashes
// are neither decoded nor printed, and the save is never modified.
func TestStrategySavedBotDiagnosis(t *testing.T) {
	path := os.Getenv("ARKNOVA_STRATEGY_DIAG_SAVE")
	if path == "" {
		t.Skip("set ARKNOVA_STRATEGY_DIAG_SAVE to inspect a local replay")
	}
	var record struct {
		Seed    uint64      `json:"seed"`
		Options GameOptions `json:"options"`
		Seats   []struct {
			Name string `json:"name"`
		} `json:"seats"`
		Events []Event `json:"events"`
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(raw, &record); err != nil {
		t.Fatal(err)
	}
	names := []string{}
	for _, seat := range record.Seats {
		names = append(names, seat.Name)
	}
	s, err := NewConfigured(names, record.Seed, record.Options)
	if err != nil {
		t.Fatal(err)
	}
	history := []*State{s}
	snaps, admissions := 0, 0
	for _, event := range record.Events {
		if event.UndoTo != nil && !event.ObjectiveOnly {
			s = Clone(history[*event.UndoTo])
		} else {
			s, err = Apply(s, event.Command)
			if err != nil {
				t.Fatalf("replay event %d: %v", event.Seq, err)
			}
		}
		history = append(history, s)
		if event.Command.Player == 1 && event.Command.Action == "cards" && event.Command.Mode == "snap" {
			snaps++
		}
		if event.Command.Player == 1 && len(event.Command.Cards) > 0 && contains([]string{"animals", "sponsors"}, event.Command.Action) {
			admissions++
		}
	}
	t.Logf("saved bot cash=%d appeal=%d conservation=%d played=%d snaps=%d directAdmissions=%d", s.Players[1].Money, s.Players[1].Appeal, s.Players[1].Conservation, len(s.Players[1].Played), snaps, admissions)
	// Find an actual historical bot decision with a legal direct admission.
	for i, state := range history {
		if DecisionPlayer(state) != 1 || state.Phase != "playing" || len(state.Pending) > 0 || state.Resolution != nil {
			continue
		}
		m, v, err := strategyModel(state, 1)
		if err != nil {
			t.Fatal(err)
		}
		for _, candidate := range strategyCandidates(m, 1) {
			if len(candidate.Cards) == 0 || !contains([]string{"animals", "sponsors"}, candidate.Action) {
				continue
			}
			immediate, err := Apply(m, candidate)
			if err != nil || len(immediate.Players[1].Played) <= len(m.Players[1].Played) {
				continue
			}
			old, err := strategyEvaluateTransition(m, v, candidate, immediate)
			if err != nil {
				t.Fatal(err)
			}
			fixed, err := strategyEvaluate(m, v, candidate)
			if err != nil {
				t.Fatal(err)
			}
			if fixed.Score > old.Score {
				t.Logf("historical event=%d action=%s immediate=%.2f settled=%.2f", i, candidate.Action, old.Score, fixed.Score)
				return
			}
		}
	}
	t.Fatal("no historical admission reproduced the missing queued-gain valuation")
}
