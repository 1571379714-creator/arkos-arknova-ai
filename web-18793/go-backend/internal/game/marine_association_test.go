package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func associationFourScene(t *testing.T, power int, up bool) *State {
	t.Helper()
	s := marineCardsScene(t, 0, 2, false)
	p := &s.Players[0]
	p.MapID = "0"
	p.Workers, p.Available = 4, 4
	p.Reputation, p.Conservation = 0, 0
	p.Partners, p.Universities = nil, nil
	setAction(p, "association", power, up)
	p.Actions[power-1].Variant = 4
	return s
}

func rejectUnchanged(t *testing.T, s *State, c Command) {
	t.Helper()
	before, _ := json.Marshal(s)
	if _, err := Apply(s, c); err == nil {
		t.Fatalf("unexpected accepted command: %+v", c)
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("rejected choice changed original state")
	}
}

func restoreAssociationState(t *testing.T, s *State) *State {
	t.Helper()
	raw, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	var restored State
	if err = json.Unmarshal(raw, &restored); err != nil {
		t.Fatal(err)
	}
	return &restored
}

func TestAssociationFourDeterminationSlidesBeforeExtraActionWithoutWorkers(t *testing.T) {
	for _, direct := range []bool{false, true} {
		s := associationFourScene(t, 5, false)
		s.Players[0].Available = 0
		c := Command{Kind: "action", Action: "association"}
		if direct {
			c.Mode = "determination"
		}
		s = applyOK(t, s, c)
		if !direct {
			s = applyOK(t, s, Command{Kind: "choice", Choice: "determination"})
		}
		if s.Turn != 0 || s.Players[0].Actions[0].Kind != "association" || s.Players[0].Available != 0 || s.Break != 0 {
			t.Fatal("determination must slide without worker cost and keep the same turn")
		}
		s = chooseEffect(t, s, "determination")
		s = restoreAssociationState(t, s)
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: "skip"})
		strength, _ := action(&s.Players[0], "sponsors")
		money := s.Players[0].Money
		s = applyOK(t, s, Command{Kind: "choice", Action: "sponsors", Mode: "money"})
		if s.Turn != 1 || s.Players[0].Money != money+strength || s.Players[0].Actions[0].Kind != "sponsors" {
			t.Fatal("extra action used stale strength or ended the turn twice")
		}
	}
}

func TestAssociationFourDeterminationGuardsAndDoesNotSurviveUpgrade(t *testing.T) {
	for _, tc := range []struct {
		power      int
		up, repeat bool
	}{{4, false, false}, {5, true, false}} {
		s := associationFourScene(t, tc.power, tc.up)
		if tc.repeat {
			s.Players[0].Multipliers = map[string]int{"association": 1}
		}
		rejectUnchanged(t, s, Command{Kind: "action", Action: "association", Mode: "determination"})
	}
	s := associationFourScene(t, 4, false)
	s.Players[0].X = 1
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Mode: "determination", Boost: 1})
	if s.Resolution.Power != 5 || s.Players[0].X != 0 {
		t.Fatal("X boost must apply before the threshold")
	}
	ordinary := associationFourScene(t, 5, false)
	ordinary = applyOK(t, ordinary, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
	if ordinary.Turn != 1 || ordinary.Players[0].Reputation != 2 || ordinary.Players[0].Available != 3 {
		t.Fatal("I must still permit the ordinary task without granting determination")
	}
	upgraded := associationFourScene(t, 5, true)
	upgraded = applyOK(t, upgraded, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
	rejectUnchanged(t, upgraded, Command{Kind: "choice", Choice: "determination"})
}

func TestAssociationFourTakeCardIsFreeTerminalStepBeforeSlide(t *testing.T) {
	for _, deck := range []bool{true, false} {
		s := associationFourScene(t, 5, true)
		s.Players[0].Money = 0
		s = applyOK(t, s, Command{Kind: "action", Action: "association"})
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: "takeCard"})
		s = applyOK(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "reputation"}}})
		s = applyOK(t, s, Command{Kind: "choice", Choice: "takeCard"})
		if s.Resolution.Input.Kind != "takeInRange" || !s.Resolution.Closed || s.Players[0].Actions[4].Kind != "association" || s.Turn != 0 {
			t.Fatal("take option should close tasks but delay slide until card selection")
		}
		s = restoreAssociationState(t, s)
		rejectUnchanged(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "partner", Target: "africa"}}})
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: "donate"})
		rejectUnchanged(t, s, Command{Kind: "choice", Slots: []int{2}})
		c := Command{Kind: "choice", Slots: []int{1}}
		want := "202"
		if deck {
			c = Command{Kind: "choice", Choice: "deck"}
			want = "417"
		}
		s = applyOK(t, s, c)
		if !reflect.DeepEqual(s.Players[0].Hand, []string{want}) || s.Players[0].Money != 0 || s.Break != 0 || len(s.Donations) != 0 || s.Players[0].Conservation != 0 || s.Turn != 1 {
			t.Fatal("terminal card applied donation, break, old reputation range, or extra cost")
		}
		if len(s.Project(1).Players[0].Hand) != 0 {
			t.Fatal("drawn card leaked to opponent")
		}
	}
}

func TestAssociationFourDonateSkipAndRepeatAreSeparateAlternatives(t *testing.T) {
	for _, choice := range []string{"finish", "donate"} {
		s := associationFourScene(t, 5, true)
		s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
		s = applyOK(t, s, Command{Kind: "choice", Choice: choice})
		if s.Turn != 1 || len(s.Players[0].Hand) != 0 {
			t.Fatal("donate or skip also granted card")
		}
		if choice == "donate" && (s.Players[0].Money != 18 || s.Players[0].Conservation != 1) {
			t.Fatal("ordinary donation changed")
		}
	}
	s := associationFourScene(t, 5, true)
	s.Players[0].Multipliers = map[string]int{"association": 1}
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "takeCard"})
	s = applyOK(t, s, Command{Kind: "choice", Slots: []int{1}})
	if s.Display[1] != "" || s.Resolution.Input.Kind != "repeatAction" || s.Players[0].Actions[4].Kind != "association" {
		t.Fatal("refilled or slid between repeated executions")
	}
	s = restoreAssociationState(t, s)
	s = applyOK(t, s, Command{Kind: "choice", Tasks: []Task{{Kind: "partner", Target: "africa"}}})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "takeCard"})
	s = applyOK(t, s, Command{Kind: "choice", Choice: "deck"})
	if s.Turn != 1 || !reflect.DeepEqual(s.Players[0].Hand, []string{"202", "417"}) || !contains(s.Players[0].Partners, "africa") || s.Players[0].Actions[0].Kind != "association" {
		t.Fatal("terminal lock spilled into the next execution")
	}
}
