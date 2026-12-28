package game

import (
	"encoding/json"
	"fmt"
	"reflect"
	"testing"
)

func TestConfiguredOpeningReputationByRulesetAndPlayerCount(t *testing.T) {
	for _, ruleset := range []string{"base", "marine"} {
		for _, count := range []int{2, 3, 4} {
			t.Run(fmt.Sprintf("%s/%d", ruleset, count), func(t *testing.T) {
				names := make([]string, count)
				maps := make([]string, count)
				for i := range names {
					names[i] = fmt.Sprintf("seat-%d", i)
					maps[i] = "0"
				}
				s, err := NewConfigured(names, 20261027, GameOptions{
					Ruleset:            ruleset,
					ActionCards:        "base",
					MapMode:            "chosen",
					Maps:               maps,
					AllowDuplicateMaps: true,
				})
				if err != nil {
					t.Fatal(err)
				}
				if len(s.Players) != count {
					t.Fatalf("players=%d want %d", len(s.Players), count)
				}
				for seat, p := range s.Players {
					if p.Reputation != 1 || p.Money != 25 || p.Conservation != 0 || p.Appeal != seat {
						t.Errorf("seat %d: reputation=%d money=%d protection=%d appeal=%d", seat, p.Reputation, p.Money, p.Conservation, p.Appeal)
					}
				}
			})
		}
	}
}

func TestInitialReputationDraftMapsAndRandomStream(t *testing.T) {
	var maps []struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(MapData(), &maps); err != nil {
		t.Fatal(err)
	}
	for _, m := range maps {
		s, e := NewConfigured([]string{"a", "b"}, 271028001, GameOptions{Ruleset: "marine", ActionCards: "draft", Maps: []string{m.ID, m.ID}})
		if e != nil {
			t.Fatal(m.ID, e)
		}
		if s.InitialReputation != 1 || s.Project(0).InitialReputation != 1 || s.ActionDraft == nil {
			t.Fatal("missing corrected setup context", m.ID)
		}
		for _, p := range s.Players {
			if p.Reputation != 1 || len(p.Hand) != 0 || len(p.Objectives) != 0 {
				t.Fatal("draft starts before hand/objectives, with one reputation", m.ID)
			}
		}
	}
	for _, mode := range []string{"base", "draft"} {
		options := GameOptions{Ruleset: "marine", ActionCards: mode, Maps: []string{"0", "0"}}
		fresh, e := NewConfigured([]string{"a", "b"}, 271028002, options)
		if e != nil {
			t.Fatal(e)
		}
		old, e := NewConfiguredForReplay([]string{"a", "b"}, 271028002, options, 0)
		if e != nil {
			t.Fatal(e)
		}
		fresh.InitialReputation = 0
		for i := range fresh.Players {
			fresh.Players[i].Reputation--
		}
		if !reflect.DeepEqual(fresh, old) {
			t.Fatal("setup consumed different randomness or changed resources", mode)
		}
	}
	if _, e := NewConfiguredForReplay([]string{"a", "b"}, 1, GameOptions{}, 2); e == nil {
		t.Fatal("unknown replay epoch accepted")
	}
}

func TestCorrectedReputationHitsPrintedUpgradeAfterFourGains(t *testing.T) {
	s := New([]string{"a", "b"}, 271028003)
	s.Pending = nil
	if e := s.gainReputation(&s.Players[0], 4); e != nil {
		t.Fatal(e)
	}
	if s.Players[0].Reputation != 5 || len(s.Pending) != 1 || s.Pending[0].Kind != "upgrade" {
		t.Fatal("printed upgrade shifted or duplicated", s.Pending)
	}
	for rep, want := range map[int]int{1: 1, 2: 2, 3: 2, 4: 3, 6: 3, 7: 4, 9: 4, 10: 5, 12: 5, 13: 6, 15: 6} {
		if ReputationRange(rep) != want {
			t.Fatal("display threshold moved", rep)
		}
	}
}
