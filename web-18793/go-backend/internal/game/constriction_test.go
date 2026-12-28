package game

import (
	"encoding/json"
	"testing"
)

func TestConstrictionAffectsAllEligibleOpponentsByStrictTrackLead(t *testing.T) {
	s := ready(t, 4, 621)
	s.Players[0].Appeal = 10
	s.Players[0].Conservation = 3
	s.Players[1].Appeal = 15
	s.Players[1].Conservation = 3
	s.Players[2].Appeal = 10
	s.Players[2].Conservation = 4
	s.Players[3].Appeal = 12
	s.Players[3].Conservation = 4
	if err := s.placeConstriction(&s.Players[0], "483"); err != nil {
		t.Fatal(err)
	}
	for player, slots := range map[int][]int{0: {}, 1: {4}, 2: {4}, 3: {3, 4}} {
		for slot, a := range s.Players[player].Actions {
			want := false
			for _, n := range slots {
				if slot == n {
					want = true
				}
			}
			if a.Constricted != want {
				t.Fatalf("player %d slot %d", player, slot)
			}
		}
	}
	if err := s.placeConstriction(&s.Players[0], "483"); err != nil {
		t.Fatal(err)
	}
	if s.Players[1].Actions[3].Constricted {
		t.Fatal("duplicate redirected")
	}
	s.Players[2].Appeal = 4
	clearConstriction(&s.Players[2], s.Players[2].Actions[4].Kind)
	s.Players[3].Played = []string{"225"}
	clearConstriction(&s.Players[3], s.Players[3].Actions[3].Kind)
	s.placeConstriction(&s.Players[0], "483")
	if s.Players[2].Actions[4].Constricted || s.Players[3].Actions[3].Constricted {
		t.Fatal("minimum appeal or immunity failed")
	}
	if !s.Players[3].Actions[4].Constricted {
		t.Fatal("new immunity removed existing token")
	}
}

func TestConstrictionUsesScoresWhenChosenWithinAnimalEffects(t *testing.T) {
	for _, appealFirst := range []bool{false, true} {
		s, err := NewExercise("peaceful-constriction", 79)
		if err != nil {
			t.Fatal(err)
		}
		s.Options.Peaceful = false
		s.Players[1].Appeal = 5
		s.Players[1].Conservation = 0
		s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"483"}, Enclosures: []int{1}})
		if appealFirst {
			s = resolveGains(t, s)
		}
		s = chooseEffect(t, s, "constriction")
		if s.Players[1].Actions[4].Constricted == appealFirst {
			t.Fatal("rank was snapshotted at admission")
		}
	}
}

func TestConstrictionRetainsMinusTwoUntilAllMultiplierExecutionsFinish(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	setAction(p, "sponsors", 5, false)
	p.Actions[4].Constricted = true
	p.Multipliers = map[string]int{"sponsors": 1}
	p.X = 2
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	if s.Players[0].Money != 23 || !s.Players[0].Actions[4].Constricted || s.Resolution.Power != 3 {
		t.Fatal("first weakened execution")
	}
	raw, _ := json.Marshal(s)
	var restored State
	json.Unmarshal(raw, &restored)
	s = &restored
	s = applyOK(t, s, Command{Kind: "choice", Mode: "money", Boost: 2})
	if s.Players[0].Money != 28 || s.Break != 8 || s.Players[0].Actions[0].Constricted || s.Turn != 1 {
		t.Fatal("second execution or cleanup", s.Players[0].Money, s.Break)
	}
}

func TestConstrictionZeroLockedPowerCanBeBoostedInEachRepeat(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	setAction(p, "sponsors", 2, false)
	p.Actions[1].Constricted = true
	p.Multipliers = map[string]int{"sponsors": 1}
	p.X = 2
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money", Boost: 1})
	if s.Resolution.Power != 0 {
		t.Fatal("base weakened zero must remain locked")
	}
	s = applyOK(t, s, Command{Kind: "choice", Mode: "money", Boost: 1})
	if s.Players[0].Money != 22 || s.Break != 2 || s.Players[0].X != 0 {
		t.Fatal("zero mistaken for unset lock")
	}
}

func TestConstrictionMoveOnlyPersistsAndXRequiresRoomBelowCap(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	setAction(p, "sponsors", 5, false)
	p.Actions[4].Constricted = true
	moveAction(p, "sponsors", 1)
	if !p.Actions[0].Constricted || actionStrengths(p)[0] != -1 {
		t.Fatal("sliding cleared token")
	}
	p.X = 5
	for _, c := range []Command{{Kind: "action", Action: "sponsors", Mode: "money"}, {Kind: "action", Action: "sponsors", Mode: "x"}} {
		if _, err := Apply(s, c); err == nil {
			t.Fatal("illegal low-strength or capped-X action")
		}
	}
	p.X = 4
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "x"})
	if s.Players[0].X != 5 || s.Players[0].Actions[0].Constricted || s.Players[0].Money != 20 {
		t.Fatal("legal X must clear used token")
	}
}

func TestConstrictionBreakClearsAllPlayersBeforeIncome(t *testing.T) {
	s := sponsorScene(t)
	for i := range s.Players {
		for j := range s.Players[i].Actions {
			s.Players[i].Actions[j].Constricted = true
		}
	}
	if err := s.doBreak(); err != nil {
		t.Fatal(err)
	}
	for _, p := range s.Players {
		for _, a := range p.Actions {
			if a.Constricted {
				t.Fatal("token survived break")
			}
		}
	}
}
