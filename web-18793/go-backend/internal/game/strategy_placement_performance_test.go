package game

import (
	"encoding/json"
	"fmt"
	"reflect"
	"sort"
	"testing"
)

// Frozen pre-optimization implementation. Public rule validators deliberately
// stay authoritative; this oracle preserves placement enumeration, deduplication
// and the stable reward/coverage/packing ordering independently of its fast path.
func strategyPlacementsReference(p *Player, shape []Hex, up bool, limit int) [][]Hex {
	if limit <= 0 {
		return nil
	}
	type placement struct {
		cells             []Hex
		value             int
		coverage, packing float64
	}
	options := []placement{}
	seen := map[string]bool{}
	board := boardFor(p)
	occupied := strategyCoverageOccupied(p)
	goals := strategyCoverageGoals(p)
	for _, cell := range board {
		for rotation := 0; rotation < 6; rotation++ {
			for _, flip := range []bool{false, true} {
				cells := Transform(shape, rotation, flip, cell.Hex)
				if ValidateBuild(p, cells, up) != nil {
					continue
				}
				// Equivalent rotations must not consume multiple shortlist slots.
				sort.Slice(cells, func(i, j int) bool {
					if cells[i].Q != cells[j].Q {
						return cells[i].Q < cells[j].Q
					}
					return cells[i].R < cells[j].R
				})
				b, _ := json.Marshal(cells)
				if seen[string(b)] {
					continue
				}
				seen[string(b)] = true
				value := 0
				for _, h := range cells {
					for _, square := range board {
						if square.Hex == h && square.Bonus != "" {
							value += 4
						}
					}
					value += terrainNeighborCount(p, []Hex{h}, "water") + terrainNeighborCount(p, []Hex{h}, "rock")
				}
				options = append(options, placement{cells: cells, value: value, coverage: strategyCoveragePlacementValue(goals, occupied, cells), packing: strategyCoveragePackingCost(board, occupied, cells)})
			}
		}
	}
	sort.SliceStable(options, func(i, j int) bool { return options[i].value > options[j].value })
	out := [][]Hex{}
	selected := map[int]bool{}
	add := func(i int) {
		if i >= 0 && !selected[i] && len(out) < limit {
			selected[i] = true
			out = append(out, options[i].cells)
		}
	}
	bestCoverage, bestPacking := -1, -1
	for i, option := range options {
		if option.coverage > 0 && (bestCoverage < 0 || option.coverage > options[bestCoverage].coverage) {
			bestCoverage = i
		}
		if bestPacking < 0 || option.packing < options[bestPacking].packing {
			bestPacking = i
		}
	}
	// Keep one reward-progress option and one compact packing option even
	// when terrain adjacency and immediate printed bonuses rank them lower.
	add(bestCoverage)
	add(bestPacking)
	for i := range options {
		add(i)
		if len(out) >= limit {
			break
		}
	}
	return out
}

func strategyPlacementPerformancePlayer(tb testing.TB, mapID string, existing, terrainAllowed bool) Player {
	tb.Helper()
	p := Player{ID: 0, MapID: mapID}
	if _, ok := mapDefinition(mapID); !ok {
		tb.Fatalf("unknown test map %s", mapID)
	}
	if terrainAllowed {
		p.Played = []string{"219"}
	}
	if !existing {
		return p
	}
	for _, cell := range boardFor(&p) {
		if ValidateBuild(&p, []Hex{cell.Hex}, true) == nil {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: 1, Kind: "enclosure", Cells: []Hex{cell.Hex}})
			break
		}
	}
	if len(p.Enclosures) == 0 {
		tb.Fatal("fixture has no legal first building")
	}
	// Occupied terrain must stop contributing water/rock adjacency under 219.
	// Prefer such a legal neighboring cell when this map supplies one.
	for _, cell := range boardFor(&p) {
		if terrainAllowed && cell.Terrain == "land" {
			continue
		}
		if ValidateBuild(&p, []Hex{cell.Hex}, true) == nil {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: 2, Kind: "pavilion", Cells: []Hex{cell.Hex}})
			break
		}
	}
	return p
}

func TestStrategyPlacementsOrderedReferenceParity(t *testing.T) {
	shapes := []struct {
		name  string
		shape []Hex
	}{
		{"standard1", BuildingShape("enclosure", 1)},
		{"standard2", BuildingShape("enclosure", 2)},
		{"standard5", BuildingShape("enclosure", 5)},
		{"smallAquarium", BuildingShape("small_aquarium", 0)},
		{"largeAquarium", BuildingShape("large_aquarium", 0)},
		{"reptileHouse", BuildingShape("reptile_house", 0)},
		{"birdAviary", BuildingShape("large_bird_aviary", 0)},
		{"pettingZoo", BuildingShape("petting_zoo", 0)},
	}
	for _, mapID := range []string{"0", "A", "9", "13"} {
		for _, existing := range []bool{false, true} {
			for _, terrainAllowed := range []bool{false, true} {
				p := strategyPlacementPerformancePlayer(t, mapID, existing, terrainAllowed)
				for _, upgraded := range []bool{false, true} {
					for _, shape := range shapes {
						name := fmt.Sprintf("map%s/%s/existing%t/buildII%t/terrain%t", mapID, shape.name, existing, upgraded, terrainAllowed)
						t.Run(name, func(t *testing.T) {
							before, _ := json.Marshal(p)
							// 4096 exceeds all positions on these finite maps and
							// compares the complete ordered list, not just the winner.
							want := strategyPlacementsReference(&p, shape.shape, upgraded, 4096)
							got := strategyPlacements(&p, shape.shape, upgraded, 4096)
							if !reflect.DeepEqual(got, want) {
								t.Fatalf("ordered placements differ: got %v; want %v", got, want)
							}
							for _, limit := range []int{-1, 0, 1, 5} {
								expected := want[:min(max(limit, 0), len(want))]
								if limit <= 0 {
									expected = nil
								}
								if actual := strategyPlacements(&p, shape.shape, upgraded, limit); !reflect.DeepEqual(actual, expected) {
									t.Fatalf("limit %d ordering differs: got %v; want %v", limit, actual, expected)
								}
							}
							after, _ := json.Marshal(p)
							if string(before) != string(after) {
								t.Fatal("placement enumeration mutated the player")
							}
						})
					}
				}
			}
		}
	}
}

var strategyPlacementBenchmarkResult [][]Hex

func BenchmarkStrategyPlacements(b *testing.B) {
	for _, mapID := range []string{"0", "A", "9", "13"} {
		for _, terrainAllowed := range []bool{false, true} {
			name := fmt.Sprintf("map%s/standard5/terrain%t", mapID, terrainAllowed)
			b.Run(name, func(b *testing.B) {
				p := strategyPlacementPerformancePlayer(b, mapID, true, terrainAllowed)
				shape := BuildingShape("enclosure", 5)
				for _, implementation := range []struct {
					name      string
					enumerate func(*Player, []Hex, bool, int) [][]Hex
				}{{"reference", strategyPlacementsReference}, {"current", strategyPlacements}} {
					b.Run(implementation.name, func(b *testing.B) {
						b.ReportAllocs()
						b.ResetTimer()
						for i := 0; i < b.N; i++ {
							strategyPlacementBenchmarkResult = implementation.enumerate(&p, shape, true, 5)
						}
					})
				}
			})
		}
	}
}

func TestStrategyPlacementsLiveTerrainReferenceParity(t *testing.T) {
	for _, mapID := range []string{"0", "A", "9", "13"} {
		p := Player{ID: 0, MapID: mapID}
		water := Hex{}
		found := false
		for _, cell := range boardFor(&p) {
			if cell.Terrain == "water" {
				water, found = cell.Hex, true
				break
			}
		}
		if !found {
			t.Fatalf("map %s fixture has no printed water", mapID)
		}
		for _, kind := range []string{"enclosure", "tunnel"} {
			t.Run(fmt.Sprintf("map%s/%s", mapID, kind), func(t *testing.T) {
				// Researcher may have left after covering water; tunnel keeps
				// the printed water exception even without that sponsor.
				p.Enclosures = []Enclosure{{ID: 1, Kind: kind, Cells: []Hex{water}}}
				shape := BuildingShape("enclosure", 5)
				got := strategyPlacements(&p, shape, true, 4096)
				want := strategyPlacementsReference(&p, shape, true, 4096)
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("covered water or tunnel exception changed ordering: got %v; want %v", got, want)
				}
			})
		}
	}
}
