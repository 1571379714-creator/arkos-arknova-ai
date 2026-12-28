package game

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func availableBuildScene(t *testing.T, variant, power int, upgraded bool) *State {
	t.Helper()
	s := marineBuildScene(t, variant, power, upgraded)
	return applyOK(t, s, Command{Kind: "action", Action: "build"})
}

func hasBuildOption(options *[]BuildOption, kind string, size int, extra bool) bool {
	if options == nil {
		return false
	}
	for _, option := range *options {
		if option.Kind == kind && option.Size == size && option.Extra == extra {
			return true
		}
	}
	return false
}

func TestAvailableBuildProjectionWindowAndEmptyList(t *testing.T) {
	s := availableBuildScene(t, 0, 5, true)
	before, _ := json.Marshal(s)
	if s.Project(0).AvailableBuilds == nil || s.Project(1).AvailableBuilds != nil || s.Project(-1).AvailableBuilds != nil {
		t.Fatal("projection must belong only to the player choosing a building")
	}
	after, _ := json.Marshal(s)
	if !reflect.DeepEqual(before, after) {
		t.Fatal("projection mutated the game")
	}
	s.Players[0].Money = 1
	v := s.Project(0)
	raw, _ := json.Marshal(v)
	if v.AvailableBuilds == nil || len(*v.AvailableBuilds) != 0 || !strings.Contains(string(raw), `"availableBuilds":[]`) {
		t.Fatalf("no affordable buildings must serialize as authoritative []: %s", raw)
	}
	s.Pending[0].Kind = "effect"
	if s.Project(0).AvailableBuilds != nil {
		t.Fatal("ordinary options leaked into a placement-reward choice")
	}
	s.Pending[0].Kind = "buildNext"
	s.Resolution.Input = &EffectInput{Kind: "freeBuilding"}
	if s.Project(0).AvailableBuilds != nil {
		t.Fatal("ordinary options leaked into a free-building effect")
	}
	root := marineBuildScene(t, 0, 5, true)
	if root.Project(0).AvailableBuilds != nil {
		t.Fatal("projection must wait until the action has started")
	}
}

func TestAvailableBuildStrengthMoneyAndRepeatedTypes(t *testing.T) {
	s := availableBuildScene(t, 0, 1, false)
	options := s.Project(0).AvailableBuilds
	if !hasBuildOption(options, "enclosure", 1, false) || hasBuildOption(options, "enclosure", 2, false) || hasBuildOption(options, "reptile_house", 5, false) {
		t.Fatal("strength / Build I restrictions were not applied", options)
	}
	s = availableBuildScene(t, 0, 5, true)
	s.Players[0].Money = 3
	options = s.Project(0).AvailableBuilds
	if !hasBuildOption(options, "enclosure", 1, false) || hasBuildOption(options, "enclosure", 2, false) {
		t.Fatal("cannot use future coverage rewards to pay for a building", options)
	}
	s.Players[0].Money = 20
	s.Resolution.Tasks = []string{"enclosure:2", "pavilion:1"}
	options = s.Project(0).AvailableBuilds
	if hasBuildOption(options, "enclosure", 2, false) || hasBuildOption(options, "pavilion", 1, false) {
		t.Fatal("same-action ordinary type/size appeared again")
	}
	s.Resolution.Variant = 3
	options = s.Project(0).AvailableBuilds
	if !hasBuildOption(options, "enclosure", 2, false) || hasBuildOption(options, "pavilion", 1, false) {
		t.Fatal("Build 3 II should permit only repeated standard sizes")
	}
}

func TestAvailableBuildExtraHasIndependentLockedAllowance(t *testing.T) {
	for _, variant := range []int{1, 2} {
		for _, upgraded := range []bool{false, true} {
			s := availableBuildScene(t, variant, 1, upgraded)
			kind := "pavilion"
			if variant == 2 {
				kind = "kiosk"
			}
			s.Resolution.Remaining = 0
			s.Resolution.Played = 1
			s.Resolution.Tasks = []string{kind + ":1"}
			price := 3
			if upgraded {
				price = 2
			}
			s.Players[0].Money = price - 1
			if hasBuildOption(s.Project(0).AvailableBuilds, kind, 1, true) {
				t.Fatal("extra building price ignored", variant, upgraded)
			}
			s.Players[0].Money = price
			options := s.Project(0).AvailableBuilds
			if options == nil || len(*options) != 1 || !hasBuildOption(options, kind, 1, true) {
				t.Fatal("normal exhaustion must preserve an affordable extra", variant, upgraded, options)
			}
			s.Resolution.ExtraBuildingDone = true
			if options := s.Project(0).AvailableBuilds; options == nil || len(*options) != 0 {
				t.Fatal("extra allowance used twice")
			}
		}
	}
}

// Fill the map except a controlled footprint, so existence cannot be satisfied
// by an unrelated easier placement elsewhere on the board.
func leaveBuildFootprint(p *Player, free []Hex) {
	occupied := []Hex{}
	for _, cell := range boardFor(p) {
		if !contains(free, cell.Hex) {
			occupied = append(occupied, cell.Hex)
		}
	}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: occupied}}
}

func TestAvailableBuildRequiresActualMapPlacementAndTerrainBudget(t *testing.T) {
	s := availableBuildScene(t, 0, 5, true)
	p := &s.Players[0]
	leaveBuildFootprint(p, nil)
	if options := s.Project(0).AvailableBuilds; options == nil || len(*options) != 0 {
		t.Fatal("full map still offered buildings")
	}
	var water, restricted Hex
	for _, cell := range boardFor(p) {
		if cell.Terrain == "water" {
			water = cell.Hex
		}
		if cell.Restricted {
			restricted = cell.Hex
		}
	}
	leaveBuildFootprint(p, []Hex{restricted})
	s.Resolution.Upgraded = false
	setAction(p, "build", 5, false)
	if len(*s.Project(0).AvailableBuilds) != 0 {
		t.Fatal("only remaining cell requires Build II")
	}
	setAction(p, "build", 5, true)
	s.Resolution.Upgraded = true
	if !hasBuildOption(s.Project(0).AvailableBuilds, "enclosure", 1, false) {
		t.Fatal("Build II failed to reopen the restricted cell")
	}
	leaveBuildFootprint(p, []Hex{water})
	s.Resolution.Variant = 4
	s.Resolution.Upgraded = false
	p.Money = 3
	if len(*s.Project(0).AvailableBuilds) != 0 {
		t.Fatal("Build 4 I ignored the water surcharge")
	}
	p.Money = 4
	if !hasBuildOption(s.Project(0).AvailableBuilds, "enclosure", 1, false) {
		t.Fatal("Build 4 I omitted its only legal terrain placement")
	}
	s.Resolution.TerrainCovered = 1
	if len(*s.Project(0).AvailableBuilds) != 0 {
		t.Fatal("Build 4 allowed a second water cell this execution")
	}
	s.Resolution.TerrainCovered = 0
	s.Resolution.Upgraded = true
	p.Money = 2
	if !hasBuildOption(s.Project(0).AvailableBuilds, "enclosure", 1, false) {
		t.Fatal("Build 4 II charged the I-face surcharge")
	}
}

func TestAvailableBuildSpecialUniquenessAquariumAndKioskSpacing(t *testing.T) {
	s := availableBuildScene(t, 0, 5, true)
	p := &s.Players[0]
	options := s.Project(0).AvailableBuilds
	if !hasBuildOption(options, "small_aquarium", 2, false) {
		t.Fatal("marine water-adjacent aquarium missing")
	}
	s.Ruleset = "base"
	if hasBuildOption(s.Project(0).AvailableBuilds, "small_aquarium", 2, false) {
		t.Fatal("base edition offered an aquarium")
	}
	s.Ruleset = "marine"
	p.Enclosures = []Enclosure{{ID: 1, Kind: "small_aquarium", Cells: plainBuilding(t, s, "small_aquarium", 2)}}
	if hasBuildOption(s.Project(0).AvailableBuilds, "small_aquarium", 2, false) {
		t.Fatal("existing unique aquarium offered again")
	}
	var free, kiosk Hex
	found := false
	for _, cell := range boardFor(p) {
		if cell.Terrain != "land" {
			continue
		}
		for _, neighbor := range boardFor(p) {
			if neighbor.Terrain == "land" && adjacent(cell.Hex, neighbor.Hex) {
				free, kiosk, found = cell.Hex, neighbor.Hex, true
				break
			}
		}
		if found {
			break
		}
	}
	if !found {
		t.Fatal("missing adjacent land fixture")
	}
	leaveBuildFootprint(p, []Hex{free})
	p.Enclosures = append(p.Enclosures, Enclosure{ID: 2, Kind: "kiosk", Cells: []Hex{kiosk}})
	options = s.Project(0).AvailableBuilds
	if !hasBuildOption(options, "enclosure", 1, false) || hasBuildOption(options, "kiosk", 1, false) {
		t.Fatal("kiosk spacing must remove only the kiosk option")
	}
}

func TestAvailableBuildAquariumUsesLiveWaterAndWaiver(t *testing.T) {
	s := availableBuildScene(t, 0, 5, true)
	p := &s.Players[0]
	cells := plainBuilding(t, s, "small_aquarium", 2)
	leaveBuildFootprint(p, cells)
	// The map's printed water is now covered; only this two-cell footprint is free.
	if hasBuildOption(s.Project(0).AvailableBuilds, "small_aquarium", 2, false) {
		t.Fatal("aquarium borrowed water already covered by another building")
	}
	p.Played = []string{"219"}
	if !hasBuildOption(s.Project(0).AvailableBuilds, "small_aquarium", 2, false) {
		t.Fatal("219's aquarium water waiver was ignored")
	}
	applyOK(t, s, Command{Kind: "choice", Buildings: []Building{{Kind: "small_aquarium", Cells: cells}}})
}

func TestAvailableBuildFindsTransformedFootprintAndReducerAcceptsIt(t *testing.T) {
	s := availableBuildScene(t, 0, 5, true)
	p := &s.Players[0]
	p.Played = []string{"219"}
	shape := BuildingShape("large_aquarium", 0)
	var footprint []Hex
	for _, cell := range boardFor(p) {
		for rotation := 0; rotation < 6; rotation++ {
			cells := Transform(shape, rotation, true, cell.Hex)
			if ValidateBuild(p, cells, true) == nil {
				footprint = cells
				break
			}
		}
		if footprint != nil {
			break
		}
	}
	if footprint == nil {
		t.Fatal("missing reflected aquarium fixture")
	}
	leaveBuildFootprint(p, footprint)
	if !hasBuildOption(s.Project(0).AvailableBuilds, "large_aquarium", 5, false) {
		t.Fatal("constrained transformed placement was omitted")
	}
	applyOK(t, s, Command{Kind: "choice", Buildings: []Building{{Kind: "large_aquarium", Cells: footprint}}})
}
