package game

import (
	"encoding/json"
	"testing"
)

func marineBuildScene(t *testing.T, variant, power int, up bool) *State {
	s := sponsorScene(t)
	setAction(&s.Players[0], "build", power, up)
	s.Players[0].Actions[power-1].Variant = variant
	return s
}

func TestMarineBuildThreeAddsBudgetNotStrengthAndIPermitsOneBuilding(t *testing.T) {
	s := marineBuildScene(t, 3, 1, false)
	cells := plainBuilding(t, s, "enclosure", 2)
	s = applyOK(t, s, Command{Kind: "action", Action: "build"})
	if s.Resolution.Power != 1 || s.Resolution.Remaining != 2 {
		t.Fatal("wrong budget or strength")
	}
	s = applyOK(t, s, Command{Kind: "choice", Buildings: []Building{{Kind: "enclosure", Cells: cells}}})
	if s.Players[0].Money != 16 || s.Turn != 1 || s.Players[0].Actions[0].Variant != 3 {
		t.Fatal("size2 at power1")
	}
	s = marineBuildScene(t, 3, 3, false)
	cells = plainBuilding(t, s, "enclosure", 1)
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: cells})
	if s.Resolution != nil || s.Turn != 1 {
		t.Fatal("I allowed second ordinary building")
	}
}

func TestMarineBuildThreeIIDuplicatesStandardSizesButNotPavilions(t *testing.T) {
	s := marineBuildScene(t, 3, 3, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "build"})
	for j := 0; j < 2; j++ {
		s = applyOK(t, s, Command{Kind: "choice", Cells: plainBuilding(t, s, "enclosure", 2)})
	}
	if s.Players[0].Money != 12 || len(s.Players[0].Enclosures) != 2 || s.Turn != 1 {
		t.Fatal("duplicate standard budget")
	}
	s = marineBuildScene(t, 3, 3, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Buildings: []Building{{Kind: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)}}})
	if _, err := Apply(s, Command{Kind: "choice", Buildings: []Building{{Kind: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)}}}); err == nil {
		t.Fatal("duplicate pavilion accepted")
	}
	s.Players[0].Played = []string{"217"}
	s.Resolution.Tasks = []string{"enclosure:2", "enclosure:2"}
	if len(s.engineerOptions(&s.Players[0], s.Resolution)) != 1 {
		t.Fatal("duplicate identical engineer choices")
	}
}

func TestMarineBuildFourChargesBeforeCoverageAndReturnsIIGainAfterPayment(t *testing.T) {
	for _, up := range []bool{false, true} {
		s := marineBuildScene(t, 4, 1, up)
		s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 0}}})
		want := 16
		if up {
			want = 18
		}
		if s.Players[0].Money != want {
			t.Fatal("coverage price wrong")
		}
		if up {
			if s.Turn != 0 || s.Resolution.TerrainCovered != 1 {
				t.Fatal("missing separate terrain gain")
			}
			s = resolveGains(t, s)
			if s.Players[0].Money != 20 {
				t.Fatal("II gain")
			}
		}
		if s.Turn != 1 || liveTerrain(&s.Players[0], Cell{Hex: Hex{0, 0}, Terrain: "water"}) != "land" {
			t.Fatal("coverage or finish")
		}
	}
	s := marineBuildScene(t, 4, 1, true)
	s.Players[0].Money = 1
	if _, err := Apply(s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 0}}}); err == nil {
		t.Fatal("borrowed future2money to pay")
	}
}

func TestMarineBuildFourLimitPersistsAcrossBuildingsAndRestarts(t *testing.T) {
	s := marineBuildScene(t, 4, 4, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 0}}})
	s = resolveGains(t, s)
	raw, _ := json.Marshal(s)
	var restored State
	json.Unmarshal(raw, &restored)
	s = &restored
	before, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "choice", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{0, 1}}}}}); err == nil {
		t.Fatal("covered second water")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("bad placement changed state")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
	if s.Turn != 1 {
		t.Fatal("cannot finish after declined second water")
	}
	s = marineBuildScene(t, 4, 2, false)
	if _, err := Apply(s, Command{Kind: "action", Action: "build", Cells: []Hex{{0, 0}, {0, 1}}}); err == nil {
		t.Fatal("two water in one building")
	}
}

func TestMarineBuildFourDoesNotAuthorizeRewardBuildingOrIgnoreConnection(t *testing.T) {
	s := marineBuildScene(t, 4, 1, true)
	s.Resolution = &Resolution{Player: 0, Action: "build", Variant: 4, Phase: "main"}
	if err := s.freeBuilding(&s.Players[0], Command{Target: "pavilion", Cells: []Hex{{0, 0}}}, []string{"pavilion"}); err == nil {
		t.Fatal("free reward borrowed terrain permission")
	}
	s = marineBuildScene(t, 4, 1, true)
	s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 2}}}}
	if _, err := Apply(s, Command{Kind: "action", Action: "build", Cells: []Hex{{8, 1}}}); err == nil {
		t.Fatal("disconnected water build")
	}
}

func TestCoveredWaterInsideProposedAquariumCountsAtPlacementBeforeCoverage(t *testing.T) {
	s := marineBuildScene(t, 4, 2, false)
	p := &s.Players[0]
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 0}}}}
	cells := []Hex{{0, 1}, {0, 2}}
	if terrainNeighborCount(p, cells, "water") == 0 || outsideTerrainNeighborCount(p, cells, "water") != 0 {
		t.Fatal("fixture does not isolate internal water")
	}
	money := p.Money
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Buildings: []Building{{Kind: "small_aquarium", Cells: cells}}})
	if s.Players[0].Money != money-6 || len(s.Players[0].Enclosures) != 2 || s.Players[0].Enclosures[1].Kind != "small_aquarium" {
		t.Fatal("preplacement water did not satisfy adjacency or incorrect Build4I price")
	}
	if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "migration" {
		s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	}
	if s.Turn != 1 || s.Resolution != nil {
		t.Fatal("aquarium construction did not finish")
	}
}
