package game

import (
	"reflect"
	"strings"
	"testing"
)

func TestLegacyHunterSelectionAndMiss(t *testing.T) {
	for _, success := range []bool{false, true} {
		s := actionFixture(t)
		s.Resolution = nil
		s.Pending = []Choice{{0, "hunter", 2, "fixture"}}
		s.Players[0].Hand = nil
		s.Deck = []string{"201", "117"}
		s.Discard = nil
		if success {
			s.Deck = []string{"201", "401"}
		}
		if err := s.choose(Command{Kind: "choice", Player: 0, Choice: "resolve"}); err != nil {
			t.Fatal(err)
		}
		if success {
			if len(s.Pending) == 0 || s.Pending[0].Kind != "huntPick" {
				t.Fatal("no legacy selection")
			}
			if err := s.choose(Command{Kind: "choice", Player: 0, Cards: []string{"401"}}); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(s.Players[0].Hand, []string{"401"}) {
				t.Fatal("legacy animal lost")
			}
		} else if len(s.Players[0].Hand) != 0 || !strings.Contains(strings.Join(s.Messages, "\n"), "未翻到动物") {
			t.Fatal("legacy miss not explained")
		}
	}
}

func TestHunterPublicResultsDoNotLoseAnimal(t *testing.T) {
	for _, deck := range [][]string{{"201", "117"}, {"201", "401", "117"}} {
		s := actionFixture(t)
		s.Deck = append([]string{}, deck...)
		s.Discard = nil
		s.Players[0].Hand = nil
		s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main"}
		if err := s.executeEffect(RuntimeEffect{Op: "hunter", Source: "fixture", Amount: len(deck)}); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(strings.Join(s.Messages, "\n"), "狩猎公开翻牌") {
			t.Fatal("missing public reveal log")
		}
		if contains(deck, "401") {
			if !reflect.DeepEqual(s.Revealed, deck) || s.Resolution.Input == nil || s.Resolution.Input.Kind != "hunter" {
				t.Fatal("animal selection not preserved")
			}
			for who := 0; who < 2; who++ {
				if !reflect.DeepEqual(s.Project(who).Revealed, deck) {
					t.Fatal("hunter cards are public")
				}
			}
			if err := s.resolveEffectInput(Command{Kind: "choice", Player: 0, Cards: []string{"401"}}); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(s.Players[0].Hand, []string{"401"}) || len(s.Revealed) != 0 || !reflect.DeepEqual(s.Discard, []string{"201", "117"}) {
				t.Fatal("kept animal or discard lost")
			}
		} else if len(s.Revealed) != 0 || len(s.Players[0].Hand) != 0 || !reflect.DeepEqual(s.Discard, deck) || !strings.Contains(strings.Join(s.Messages, "\n"), "未翻到动物") {
			t.Fatal("miss not correctly explained")
		}
	}
}
