//go:build rlbridge

package game

import "testing"

func TestRLWazaAdditionalAnimalHasEveryOrdinaryHousingAndOptionalPayment(t *testing.T) {
	s := actionFixture(t)
	s.Ruleset, s.Options.ActionCards = "base", "base"
	p := &s.Players[0]
	p.Hand = []string{"405"}
	p.Played = []string{"228", "401"}
	p.BonusTiles = []string{"ignore_animal_requirements_3"}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: Shapes()[3]}, {ID: 2, Kind: "enclosure", Cells: Shapes()[5]}}
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Power: 1, Remaining: 0, Played: 1,
		AnimalsPlayed: []string{"401"}, SmallProgramStep: "hand", Input: &EffectInput{Kind: "wazaSmallAnimal", Source: "228", Count: 1}}
	s.Pending = []Choice{{Kind: "effectInput", Player: 0}}
	d, err := RLObserve(s)
	if err != nil {
		t.Fatal(err)
	}
	// Independent parameter domain: each ordinary enclosure, with and without
	// the held optional waiver. The rule reducer decides which are executable.
	for _, housing := range []int{1, 2} {
		for _, payment := range []string{"", "ignore_animal_requirements_3"} {
			c := Command{Kind: "choice", Player: 0, Cards: []string{"405"}, Enclosures: []int{housing}, UseBonus: payment, ConfirmTurn: true}
			if _, err := Apply(s, c); err != nil {
				t.Fatal("fixture domain invalid", err)
			}
			found := false
			for _, got := range d.Candidates {
				if len(got.Cards) == 1 && got.Cards[0] == "405" && len(got.Enclosures) == 1 && got.Enclosures[0] == housing && got.UseBonus == payment {
					found = true
				}
			}
			if !found {
				t.Fatalf("omitted housing=%d payment=%q", housing, payment)
			}
		}
	}
	for _, c := range d.Candidates {
		if _, err := Apply(s, c); err != nil {
			t.Fatal("unsound candidate", err)
		}
	}
}
