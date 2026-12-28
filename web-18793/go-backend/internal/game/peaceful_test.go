package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestPrintedBlueAlternativesForAllSixteenCardsAndSolo(t *testing.T) {
	// Expected values transcribed independently from printed blue alternatives.
	expected := map[string]struct {
		normal, replacement string
		n                   int
	}{
		"449": {"venom", "inventive", 1}, "456": {"pilfering_1", "sprint", 1}, "458": {"pilfering_2", "sprint", 2},
		"463": {"pilfering_1", "sprint", 1}, "470": {"venom", "inventive", 2}, "474": {"constriction", "clever", 0},
		"475": {"hypnosis", "determination", 0}, "482": {"constriction", "clever", 0}, "483": {"constriction", "clever", 0},
		"485": {"hypnosis", "determination", 0}, "492": {"venom", "inventive", 2}, "534": {"venom", "inventive", 1},
		"537": {"constriction", "clever", 0}, "538": {"venom", "inventive", 1}, "540": {"venom", "inventive", 1}, "555": {"pilfering_1", "sprint", 1},
	}
	for id, want := range expected {
		t.Run(id, func(t *testing.T) {
			s := searchScene(t)
			d, err := s.definition(id)
			if err != nil {
				t.Fatal(err)
			}
			before, _ := json.Marshal(d)
			if !reflect.DeepEqual(s.animalAbilities(d), d.Animal.Abilities) {
				t.Fatal("standard mode was replaced")
			}
			for _, solo := range []bool{false, true} {
				s.Options.Peaceful = !solo
				if solo {
					s.Players = s.Players[:1]
				}
				a := s.animalAbilities(d)
				if len(a) != len(d.Animal.Abilities) {
					t.Fatal("changed other abilities")
				}
				changed := 0
				for i, old := range d.Animal.Abilities {
					if old.Type == want.normal {
						changed++
						if a[i].Type != want.replacement || a[i].Number() != want.n {
							t.Fatal("wrong blue box", a[i])
						}
					} else if !reflect.DeepEqual(a[i], old) {
						t.Fatal("unrelated ability replaced")
					}
				}
				if changed != 1 {
					t.Fatal("wrong number of substitutions")
				}
				if err = s.animalProgram(d); err != nil {
					t.Fatal(err)
				}
			}
			after, _ := json.Marshal(d)
			if string(before) != string(after) {
				t.Fatal("shared definition or reef was mutated")
			}
		})
	}
}

func TestPeacefulAdmissionKeepsSeparateReefAndPrintedReward(t *testing.T) {
	s, err := NewExercise("peaceful-venom", 712)
	if err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"538"}, Allocation: map[int]int{1: 1}})
	if s.Players[0].Money != 4 {
		t.Fatal("wrong normal cost")
	}
	xEffects := 0
	for _, e := range s.Resolution.Groups[0] {
		if e.Op == "inventive" {
			xEffects++
		}
	}
	if xEffects != 2 {
		t.Fatal("blue replacement and reef must be separate", s.Resolution.Groups)
	}
	for s.Phase != "exerciseComplete" {
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: s.Resolution.Groups[0][0].ID})
	}
	if s.Players[0].X != 2 || s.Players[0].Appeal != 6 || s.Players[0].Money != 4 {
		t.Fatal("wrong combined rewards")
	}
}

func TestPeacefulDelayedAbilitiesWaitUntilNormalActionSlides(t *testing.T) {
	for _, id := range []string{"peaceful-constriction", "peaceful-hypnosis"} {
		t.Run(id, func(t *testing.T) {
			s, err := NewExercise(id, 714)
			if err != nil {
				t.Fatal(err)
			}
			s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: s.Players[0].Hand, Enclosures: []int{1}})
			if s.Players[0].Actions[1].Kind != "animals" || len(s.Resolution.After) != 1 {
				t.Fatal("delayed ability fired before immediate rewards")
			}
			s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: s.Resolution.Groups[0][0].ID})
			if s.Players[0].Actions[0].Kind != "animals" || s.Resolution.Groups[0][0].Op == "gain" {
				t.Fatal("delayed ability did not follow slide")
			}
			s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: s.Resolution.Groups[0][0].ID})
			if id == "peaceful-constriction" {
				s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "sponsors"})
				if s.Players[0].Money != 4 || s.Players[0].Actions[0].Kind != "sponsors" {
					t.Fatal("wrong clever")
				}
			} else {
				s = applyOK(t, s, Command{Kind: "choice", Player: 0, Action: "sponsors", Mode: "money"})
				if s.Players[0].Money != 18 || s.Break != 5 || s.Players[0].Actions[0].Kind != "sponsors" {
					t.Fatal("wrong own extra action", s.Players[0], s.Resolution)
				}
			}
			if s.Phase != "exerciseComplete" || s.Turn != 1 {
				t.Fatal("turn advanced more than once")
			}
		})
	}
}

func TestPeacefulSymbiosisCopiesBlueAbilityWithoutReefOrScore(t *testing.T) {
	s := searchScene(t)
	s.Options.Peaceful = true
	s.Players[0].Played = []string{"535", "538"}
	s.Players[0].X = 0
	if err := s.executeEffect(RuntimeEffect{Source: "535", Op: "symbiosis"}); err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "538:0"})
	if s.Players[0].X != 1 || s.Players[0].Appeal != 0 {
		t.Fatal("copied normal attack, own reef or printed points")
	}
}
