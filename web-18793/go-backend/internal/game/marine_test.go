package game

import (
	"reflect"
	"testing"
)

// Symbols are fixture identities, not extra cards admitted to an original deck.
func resolveWaveFixture(t *testing.T, display, deck []string, opening bool) WaveResolution {
	t.Helper()
	i := 0
	r, e := ResolveWaves(display, func() (string, bool) {
		if i >= len(deck) {
			return "", false
		}
		id := deck[i]
		i++
		return id, true
	}, func([]string) {}, func(s string) bool { return s == "wave-1" || s == "wave-2" || s == "wave-3" }, opening)
	if e != nil {
		t.Fatal(e)
	}
	return r
}
func TestMarineWavesResolveWholeRefillBatch(t *testing.T) {
	r := resolveWaveFixture(t, []string{"a", "b", "c", "d"}, []string{"wave-1", "wave-2", "e", "f"}, false)
	if len(r.Batches) != 2 || !reflect.DeepEqual(r.Batches[0].Added, []string{"wave-1", "wave-2"}) || !reflect.DeepEqual(r.Batches[0].Discarded, []string{"a", "b"}) {
		t.Fatalf("must fill both slots before discarding both: %+v", r)
	}
	if !reflect.DeepEqual(r.Display, []string{"c", "d", "wave-1", "wave-2", "e", "f"}) {
		t.Fatal(r.Display)
	}
}
func TestMarineWaveCascadeDoesNotRetriggerExistingWaves(t *testing.T) {
	r := resolveWaveFixture(t, []string{"a", "b", "c", "d", "old-wave"}, []string{"wave-1", "wave-2", "e"}, false)
	if len(r.Batches) != 3 || !reflect.DeepEqual(r.Batches[1].Discarded, []string{"b"}) {
		t.Fatal(r)
	}
	if !reflect.DeepEqual(r.Display, []string{"c", "d", "old-wave", "wave-1", "wave-2", "e"}) {
		t.Fatal(r.Display)
	}
}
func TestMarineOpeningAndNoRefillIgnoreWaveIcons(t *testing.T) {
	r := resolveWaveFixture(t, nil, []string{"wave-1", "wave-2", "a", "b", "c", "d"}, true)
	if len(r.Batches) != 1 || len(r.Batches[0].Discarded) != 0 {
		t.Fatal("opening waves must not discard")
	}
	r = resolveWaveFixture(t, r.Display, []string{"wave-3"}, false)
	if len(r.Batches) != 0 {
		t.Fatal("old display waves cannot retrigger")
	}
}
func TestMarineAquariumSplitRequiresBothTerrainChecks(t *testing.T) {
	tanks := []Aquarium{{ID: "small", Capacity: 2, Used: 1, WaterNeighbors: 2, RockNeighbors: 1}, {ID: "large", Capacity: 5, Used: 3, WaterNeighbors: 1, RockNeighbors: 1}}
	allocation := map[string]int{"small": 1, "large": 2}
	if e := AquariumAllocation(AquariumAnimal{Capacity: 3, Water: 2}, tanks, allocation); e == nil {
		t.Fatal("small aquarium cannot satisfy large aquarium's terrain requirement")
	}
	tanks[1].WaterNeighbors = 2
	if e := AquariumAllocation(AquariumAnimal{Capacity: 3, Water: 2}, tanks, allocation); e != nil {
		t.Fatal(e)
	}
	if e := AquariumAllocation(AquariumAnimal{Capacity: 4, Water: 1}, tanks, allocation); e == nil {
		t.Fatal("partial placement accepted")
	}
	if e := AquariumAllocation(AquariumAnimal{Capacity: 3}, tanks, map[string]int{"large": 3}); e == nil {
		t.Fatal("occupied capacity ignored")
	}
}
