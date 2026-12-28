package game

import (
	"fmt"
	"reflect"
	"testing"
)

func TestOpeningDisplayReservedBeforeHandsAndHiddenUntilEveryoneKeeps(t *testing.T) {
	for _, set := range []string{"base", "marine"} {
		for n := 1; n <= 4; n++ {
			t.Run(fmt.Sprintf("%s-%d", set, n), func(t *testing.T) {
				names := []string{}
				for i := 0; i < n; i++ {
					names = append(names, fmt.Sprintf("P%d", i))
				}
				s, err := NewRuleset(names, 773, set)
				if err != nil {
					t.Fatal(err)
				}
				library, _ := OriginalDeck(set)
				expected := []string{}
				for _, d := range library {
					if contains([]string{"animal", "sponsor", "project"}, d.Kind) {
						expected = append(expected, d.ID)
					}
				}
				rng := State{Seed: 773}
				rng.shuffle(expected)
				if !reflect.DeepEqual(s.Display, expected[:6]) {
					t.Fatal("public display was dealt after hands or opening waves fired")
				}
				for i := range s.Players {
					if !reflect.DeepEqual(s.Players[i].Hand, expected[6+8*i:14+8*i]) {
						t.Fatal("opening hand order differs", i)
					}
				}
				reserved := append([]string{}, s.Display...)
				// Choices are independent: last seat can confirm first.
				for seat := n - 1; seat >= 0; seat-- {
					for viewer := -1; viewer < n; viewer++ {
						v := s.Project(viewer)
						if len(v.Display) != 0 {
							t.Fatal("opening display leaked", viewer)
						}
						for i, p := range v.Players {
							if i != viewer && len(p.Hand) > 0 {
								t.Fatal("other opening hand leaked")
							}
						}
					}
					s = applyOK(t, s, Command{Kind: "choice", Player: seat, Cards: append([]string{}, s.Players[seat].Hand[:4]...)})
					if !reflect.DeepEqual(s.Display, reserved) {
						t.Fatal("keeping hand drew a different display")
					}
					if seat > 0 && s.Phase != "setup" {
						t.Fatal("revealed before all kept")
					}
				}
				if s.Phase != "playing" || s.Turn != 0 || len(s.Discard) != 4*n {
					t.Fatal("opening completion")
				}
				for viewer := -1; viewer < n; viewer++ {
					if !reflect.DeepEqual(s.Project(viewer).Display, reserved) {
						t.Fatal("display not revealed")
					}
				}
			})
		}
	}
}
