package game

import (
	"encoding/json"
	"fmt"
	"testing"
)

func terrainNeighborCountReference(p *Player, cells []Hex, terrain string) int {
	seen := map[Hex]bool{}
	for _, h := range cells {
		for _, c := range boardFor(p) {
			if liveTerrain(p, c) == terrain && adjacent(h, c.Hex) {
				seen[c.Hex] = true
			}
		}
	}
	return len(seen)
}

func TestTerrainNeighborCountAllMapsReferenceParity(t *testing.T) {
	var definitions []MapDefinition
	if err := json.Unmarshal(MapData(), &definitions); err != nil {
		t.Fatal(err)
	}
	ids := []string{"", "unknown"}
	for _, d := range definitions {
		ids = append(ids, d.ID)
	}
	for _, id := range ids {
		t.Run(id, func(t *testing.T) {
			p := Player{MapID: id}
			board := boardForReference(&p)
			candidates := [][]Hex{nil, {{999, 999}}, {{0, 0}, {0, 0}}, {{0, 0}, {999, 999}}}
			for _, c := range board {
				// The same terrain neighbor can border several input cells.
				for size := 1; size <= 5; size++ {
					candidates = append(candidates, Transform(BuildingShape("enclosure", size), 0, false, c.Hex))
				}
				candidates = append(candidates, []Hex{c.Hex, c.Hex})
			}
			covered := []Hex{}
			for _, c := range board {
				if c.Terrain == "water" || c.Terrain == "rock" {
					covered = append(covered, c.Hex)
				}
			}
			for _, kind := range []string{"", "enclosure", "tunnel"} {
				p.Enclosures = nil
				if kind != "" {
					p.Enclosures = []Enclosure{{ID: 1, Kind: kind, Cells: covered}}
				}
				for _, researcher := range []bool{false, true} {
					p.Played = nil
					if researcher {
						p.Played = []string{"219"}
					}
					for _, cells := range candidates {
						for _, terrain := range []string{"water", "rock", "land", "unknown", ""} {
							want := terrainNeighborCountReference(&p, cells, terrain)
							if got := terrainNeighborCount(&p, cells, terrain); got != want {
								t.Fatalf("cells %v kind=%s researcher=%t terrain=%q: %d / %d", cells, kind, researcher, terrain, got, want)
							}
						}
					}
				}
			}
		})
	}
}

var terrainBenchmarkResult int

func BenchmarkTerrainNeighborCountSameInput(b *testing.B) {
	for _, id := range []string{"0", "9", "13"} {
		p := Player{MapID: id, Enclosures: []Enclosure{{ID: 1, Kind: "tunnel", Cells: []Hex{{1, 0}}}}}
		cells := []Hex{{0, 0}, {1, 0}, {2, 0}, {2, 1}, {3, 1}}
		for _, impl := range []struct {
			name  string
			count func(*Player, []Hex, string) int
		}{{"reference", terrainNeighborCountReference}, {"current", terrainNeighborCount}} {
			b.Run(fmt.Sprintf("map%s/%s", id, impl.name), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					terrainBenchmarkResult = impl.count(&p, cells, "water")
				}
			})
		}
	}
}
