package game

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

// Keep the old board construction as an independent ordering/value oracle.
func boardForReference(p *Player) []Cell {
	if p.MapID == "" {
		return Board()
	}
	d, ok := mapDefinition(p.MapID)
	if !ok {
		return nil
	}
	out := make([]Cell, 0, len(d.Cells))
	areas := map[string]string{}
	for _, area := range specialFor(p).ContinentAreas {
		for _, key := range area.Cells {
			areas[key] = area.Continent
		}
	}
	for _, c := range d.Cells {
		out = append(out, Cell{Hex: Hex{c.Q, c.R}, Area: areas[fmt.Sprintf("%d,%d", c.Q, c.R)], Terrain: c.Terrain, Restricted: c.Restricted, Bonus: c.Bonus})
	}
	return out
}

func TestBoardForReferenceParityAndIsolation(t *testing.T) {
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
			for _, raw := range []string{id, " " + id + " ", strings.ToLower(id)} {
				p := Player{MapID: raw}
				got, want := boardFor(&p), boardForReference(&p)
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("board differs for %q", raw)
				}
				if len(got) > 0 {
					got[0].Terrain = "changed"
					if next := boardFor(&p); !reflect.DeepEqual(next, want) {
						t.Fatal("board caller changed later board construction")
					}
				}
			}
		})
	}
}

func TestBuildValidationCachedIndexReferenceParity(t *testing.T) {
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
			// Include invalid inputs and every board position for each shape.
			candidates := [][]Hex{nil, {{999, 999}}, {{0, 0}, {0, 0}}, {{0, 0}, {999, 999}}}
			for _, cell := range board {
				for size := 1; size <= 5; size++ {
					for rotation := 0; rotation < 6; rotation++ {
						candidates = append(candidates, Transform(BuildingShape("enclosure", size), rotation, false, cell.Hex))
					}
				}
			}
			staticBefore := map[Hex]Cell{}
			for h, c := range newBuildValidation(&p).board {
				staticBefore[h] = c
			}
			for phase := 0; phase < 4; phase++ {
				if phase == 1 && len(board) > 0 {
					p.Enclosures = []Enclosure{{ID: 1, Cells: []Hex{board[0].Hex}}}
				}
				if phase == 2 && len(board) > 1 {
					p.Enclosures = append(p.Enclosures, Enclosure{ID: 2, Cells: []Hex{board[1].Hex}})
				}
				if phase == 3 {
					p.Enclosures = nil // removal must immediately clear occupancy
				}
				want := buildValidationForBoard(&p, board)
				got := newBuildValidation(&p)
				if !reflect.DeepEqual(got.occupied, want.occupied) {
					t.Fatalf("occupied differs at phase %d", phase)
				}
				for _, cells := range candidates {
					for _, upgraded := range []bool{false, true} {
						for _, disconnected := range []bool{false, true} {
							for _, terrain := range []bool{false, true} {
								expected := fmt.Sprint(want.validate(cells, upgraded, disconnected, terrain))
								actual := fmt.Sprint(got.validate(cells, upgraded, disconnected, terrain))
								if actual != expected {
									t.Fatalf("phase %d cells %v up=%t disconnected=%t terrain=%t: %s / %s", phase, cells, upgraded, disconnected, terrain, actual, expected)
								}
							}
						}
					}
				}
				// A validation snapshot must not share mutable occupancy.
				got.occupied[Hex{999, 999}] = true
				if newBuildValidation(&p).occupied[Hex{999, 999}] {
					t.Fatal("occupied snapshot leaked into later validation")
				}
			}
			staticAfter := map[Hex]Cell{}
			for h, c := range newBuildValidation(&p).board {
				staticAfter[h] = c
			}
			if !reflect.DeepEqual(staticBefore, staticAfter) {
				t.Fatal("validation mutated the static board index")
			}
		})
	}
}

var buildValidationBenchmarkResult buildValidation

func BenchmarkBuildValidationSameInput(b *testing.B) {
	p := Player{MapID: "9", Enclosures: []Enclosure{{ID: 1, Cells: []Hex{{1, 0}, {2, 0}}}}}
	for _, impl := range []struct {
		name       string
		validation func(*Player) buildValidation
	}{{"reference", func(p *Player) buildValidation { return buildValidationForBoard(p, boardFor(p)) }}, {"current", newBuildValidation}} {
		b.Run(impl.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				buildValidationBenchmarkResult = impl.validation(&p)
			}
		})
	}
}

var boardBenchmarkResult []Cell

func BenchmarkBoardForSameInput(b *testing.B) {
	for _, id := range []string{"0", "A", "9", "13"} {
		p := Player{MapID: id}
		for _, impl := range []struct {
			name  string
			board func(*Player) []Cell
		}{{"reference", boardForReference}, {"current", boardFor}} {
			b.Run(id+"/"+impl.name, func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					boardBenchmarkResult = impl.board(&p)
				}
			})
		}
	}
}
