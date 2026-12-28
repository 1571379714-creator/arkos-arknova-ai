package game

import (
	"encoding/json"
	"os"
	"testing"
)

type housingClientTrace struct {
	States   []View    `json:"states"`
	Commands []Command `json:"commands"`
}

func TestHousingClientTraces(t *testing.T) {
	traces := map[string]housingClientTrace{}
	record := func(name string, initial *State, commands ...Command) *State {
		t.Helper()
		trace := housingClientTrace{States: []View{initial.Project(0)}, Commands: commands}
		state := initial
		for _, command := range commands {
			state = applyOK(t, state, command)
			trace.States = append(trace.States, state.Project(0))
		}
		traces[name] = trace
		return state
	}

	for _, tc := range []struct {
		name, card, building string
		capacity             int
		cells                []Hex
	}{
		{"reptile_zero", "486", "reptile_house", 0, []Hex{{0, 4}, {0, 3}, {1, 3}, {1, 4}, {2, 3}}},
		{"bird_positive", "495", "large_bird_aviary", 1, Shapes()[5]},
		{"petting_positive", "519", "petting_zoo", 1, Shapes()[3]},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := sponsorScene(t, tc.card)
			p := &s.Players[0]
			p.Money = 60
			p.Enclosures = []Enclosure{{ID: 1, Kind: tc.building, Cells: tc.cells}}
			setAction(p, "animals", 5, false)
			s = record(tc.name, s, Command{Kind: "action", Player: 0, Action: "animals"}, Command{Kind: "choice", Player: 0, Cards: []string{tc.card}, Allocation: map[int]int{1: tc.capacity}})
			if p := s.Players[0]; p.Enclosures[0].Spaces[tc.card] != tc.capacity || !contains(p.Played, tc.card) {
				t.Fatalf("special housing admission failed: %+v", p)
			}
		})
	}

	t.Run("aquarium_split", func(t *testing.T) {
		s := marineSpaceFixture(t)
		p := &s.Players[0]
		p.Played = nil
		p.Hand = []string{"552"}
		p.Money = 60
		s = record("aquarium_split", s, Command{Kind: "action", Player: 0, Action: "animals"}, Command{Kind: "choice", Player: 0, Cards: []string{"552"}, Allocation: map[int]int{1: 1, 2: 1}})
		if s.Players[0].Enclosures[0].Spaces["552"] != 1 || s.Players[0].Enclosures[1].Spaces["552"] != 1 {
			t.Fatal("aquarium split was not applied to both buildings")
		}
	})

	t.Run("migration_split_source", func(t *testing.T) {
		s := marineSpaceFixture(t)
		p := &s.Players[0]
		p.Enclosures = append(p.Enclosures, Enclosure{ID: 4, Kind: "reptile_house", Cells: Shapes()[5]})
		s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main", MigrationDestination: 4, Input: &EffectInput{Kind: "migration"}}
		s.Pending = nil
		s.input("migration", "新建特殊饲养区", 4, nil)
		beforeAppeal, beforeMoney := p.Appeal, p.Money
		s = record("migration_split_source", s, Command{Kind: "choice", Player: 0, Cards: []string{"552"}, SourceAllocation: map[int]int{1: 1, 2: 1}, Allocation: map[int]int{4: 2}})
		p = &s.Players[0]
		if enclosureLoad(p.Enclosures[0]) != 0 || enclosureLoad(p.Enclosures[1]) != 2 || p.Enclosures[3].Spaces["552"] != 2 || p.Appeal != beforeAppeal || p.Money != beforeMoney || len(p.Hand) != 0 {
			t.Fatalf("migration did not transfer two counters without card replay: %+v", p)
		}
	})

	t.Run("migration_split_destination", func(t *testing.T) {
		// A constructed state exercises the destination-allocation command shape.
		// It does not assert that two reptile houses are buildable in a normal game.
		s := marineSpaceFixture(t)
		p := &s.Players[0]
		p.Enclosures = append(p.Enclosures, Enclosure{ID: 4, Kind: "reptile_house", Cells: Shapes()[5]}, Enclosure{ID: 5, Kind: "reptile_house", Cells: Transform(Shapes()[5], 0, false, Hex{3, 2})})
		s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main", MigrationDestination: 4, Input: &EffectInput{Kind: "migration"}}
		s.Pending = nil
		s.input("migration", "新建特殊饲养区", 4, nil)
		s = record("migration_split_destination", s, Command{Kind: "choice", Player: 0, Cards: []string{"552"}, SourceAllocation: map[int]int{1: 1, 2: 1}, Allocation: map[int]int{4: 1, 5: 1}})
		p = &s.Players[0]
		if p.Enclosures[3].Spaces["552"] != 1 || p.Enclosures[4].Spaces["552"] != 1 || enclosureLoad(p.Enclosures[0]) != 0 || enclosureLoad(p.Enclosures[1]) != 2 || p.Appeal != 20 {
			t.Fatalf("migration destination split changed counters or replayed benefits: %+v", p)
		}
	})

	t.Run("release_split_source", func(t *testing.T) {
		s := marineSpaceFixture(t)
		p := &s.Players[0]
		p.Hand = []string{"121"}
		setAction(p, "association", 5, false)
		s = record("release_split_source", s, Command{Kind: "action", Player: 0, Action: "association"}, Command{Kind: "choice", Player: 0, Tasks: []Task{{Kind: "project", Target: "121", Tier: 1, Animal: "552"}}, SourceAllocation: map[int]int{1: 1, 2: 1}})
		p = &s.Players[0]
		if enclosureLoad(p.Enclosures[0]) != 0 || enclosureLoad(p.Enclosures[1]) != 2 || contains(p.Played, "552") || p.Appeal != 14 {
			t.Fatalf("release did not remove one counter from each aquarium: %+v", p)
		}
	})

	t.Run("flock_no_flip", func(t *testing.T) {
		s := actionFixture(t)
		p := &s.Players[0]
		p.Hand = []string{"438"}
		p.Played = []string{"428"}
		p.Enclosures[0].Animal = "428"
		before := p.Enclosures[0]
		s = record("flock_no_flip", s, Command{Kind: "action", Player: 0, Action: "animals"}, Command{Kind: "choice", Player: 0, Cards: []string{"438"}, Mode: "flock"})
		if s.Players[0].Enclosures[0].Animal != before.Animal || !contains(s.Players[0].Played, "438") {
			t.Fatal("flock admission flipped or changed the occupied fence")
		}
	})

	if path := os.Getenv("ARKNOVA_HOUSING_TRACE"); path != "" {
		data, err := json.MarshalIndent(map[string]any{"cases": traces}, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
}
