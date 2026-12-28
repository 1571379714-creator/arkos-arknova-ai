package game

import (
	"reflect"
	"testing"
)

func TestAlternateSilverLakeFeatureMatchesItsOwnWater(t *testing.T) {
	p := Player{MapID: "3a"}
	want := [][2]int{{3, 1}, {4, -1}, {4, 0}, {4, 1}}
	if got := specialFor(&p).Cells; !reflect.DeepEqual(got, want) {
		t.Fatalf("3a reused original map 3 lake: %v", got)
	}
	rewards := 0
	for _, cell := range boardFor(&p) {
		if cell.Bonus == "money_2" {
			rewards++
		}
		for _, h := range want {
			if cell.Q == h[0] && cell.R == h[1] && cell.Terrain != "water" {
				t.Fatal("silver lake feature is not on water")
			}
		}
	}
	if rewards != 11 {
		t.Fatal("silver lake printed bonuses changed", rewards)
	}
}

func TestOriginalMap0GeometryAndLockedHexes(t *testing.T) {
	p := Player{MapID: "0"}
	board := boardFor(&p)
	counts := map[string]int{}
	locked, bonuses := 0, 0
	for _, c := range board {
		counts[c.Terrain]++
		if c.Restricted {
			locked++
		}
		if c.Bonus != "" {
			bonuses++
		}
		if c.Bonus == "clever_1" && c.Terrain != "land" {
			t.Fatal("invalid bonus terrain")
		}
	}
	if len(board) != 58 || counts["land"] != 39 || counts["water"] != 10 || counts["rock"] != 9 || locked != 2 || bonuses != 12 {
		t.Fatal("official map geometry mismatch", counts, locked, bonuses)
	}
	if ValidateBuild(&p, []Hex{{0, 0}}, true) == nil {
		t.Fatal("building over Map 0 water accepted")
	}
	d, _ := mapDefinition("0")
	for _, shape := range d.Shapes {
		if len(shape.ID) > 9 && shape.ID[:9] == "standard_" {
			cells := []Hex{}
			for _, h := range shape.Cells {
				cells = append(cells, Hex{h[0], h[1]})
			}
			if shapeKey(cells) != shapeKey(Shapes()[len(cells)]) {
				t.Fatal("ordinary shape differs from original", shape.ID)
			}
		}
	}
	if shapeKey(BuildingShape("large_aquarium", 5)) == shapeKey(Shapes()[5]) {
		t.Fatal("large aquarium must not use ordinary enclosure shape")
	}
}
func TestExercisesUseCompleteOriginalPoolAndLegalBuildingFootprints(t *testing.T) {
	for _, info := range Exercises() {
		t.Run(info.ID, func(t *testing.T) {
			s, e := NewExercise(info.ID, 20261007)
			if e != nil {
				t.Fatal(e)
			}
			seen := map[string]bool{}
			cards := append(append(append([]string{}, s.Deck...), s.Discard...), s.Display...)
			for _, p := range s.Players {
				cards = append(cards, p.Hand...)
				cards = append(cards, p.Played...)
			}
			for _, id := range cards {
				if id == "" {
					continue
				}
				if seen[id] {
					t.Fatal("duplicate physical card", id)
				}
				seen[id] = true
			}
			want := 212
			if info.Set == "marine" {
				want = 266
			}
			if len(seen) != want {
				t.Fatalf("full pool lost cards: %d want %d", len(seen), want)
			}
			p := Player{MapID: s.Players[0].MapID}
			if e := ApplyMap(&p, p.MapID); e != nil {
				t.Fatal(e)
			}
			initial := len(p.Enclosures)
			for _, b := range s.Players[0].Enclosures[initial:] {
				if e := ValidateBuild(&p, b.Cells, false); e != nil {
					t.Fatal("illegal fixture geometry", e)
				}
				shape := BuildingShape(b.Kind, len(b.Cells))
				if shapeKey(shape) != shapeKey(b.Cells) {
					t.Fatal("wrong building shape", b.Kind)
				}
				p.Enclosures = append(p.Enclosures, b)
			}
		})
	}
}
