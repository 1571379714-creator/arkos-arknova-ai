package game

import "testing"

// Registration coverage is not exhaustive interaction certification. It does
// prevent opening a standard deck whose printed abilities have no handler.
func TestStandardDeckHasProgramsForEveryAnimalAndSponsor(t *testing.T) {
	for _, set := range []string{"base", "marine"} {
		s, err := NewRuleset([]string{"one", "two"}, 99, set)
		if err != nil {
			t.Fatal(err)
		}
		s.Options.Peaceful = false
		s.Resolution = &Resolution{Player: 0, Action: "animals"}
		deck, err := OriginalDeck(set)
		if err != nil {
			t.Fatal(err)
		}
		animals, sponsors := 0, 0
		for _, c := range deck {
			d, err := s.definition(c.ID)
			if err != nil {
				t.Fatal(err)
			}
			if d.Kind == "animal" {
				animals++
				if err = s.animalProgram(d); err != nil {
					t.Error(set, c.ID, err)
				}
			}
			if d.Kind == "sponsor" {
				sponsors++
				if err = sponsorProgram(d); err != nil {
					t.Error(set, c.ID, err)
				}
			}
		}
		t.Logf("%s: %d animals and %d sponsors have programs; combinations not certified", set, animals, sponsors)
	}
}
