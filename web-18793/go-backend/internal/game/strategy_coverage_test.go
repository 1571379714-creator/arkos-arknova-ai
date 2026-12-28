package game

import "testing"

func coverageSceneLeaving(s *State, gaps []Hex) {
	p := &s.Players[0]
	p.Enclosures = nil
	p.Hand = nil
	p.Money = 60
	setAction(p, "build", 5, true)
	for _, cell := range boardFor(p) {
		if cell.Terrain == "land" && !contains(gaps, cell.Hex) {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Kind: "enclosure", Cells: []Hex{cell.Hex}})
		}
	}
}

func TestStrategyCandidateCompletesCoverageWithoutMatchingAnimal(t *testing.T) {
	s := mapped(t, "0")
	p := &s.Players[0]
	var gap []Hex
	for _, cell := range boardFor(p) {
		candidate := Transform(Shapes()[4], 0, false, cell.Hex)
		if ValidateBuild(p, candidate, true) != nil {
			continue
		}
		gap = candidate
		break
	}
	if len(gap) != 4 {
		t.Fatal("fixture cannot find a legal four-cell gap")
	}
	coverageSceneLeaving(s, gap)
	command := requireStrategyCandidate(t, s, func(c Command) bool {
		return c.Action == "build" && len(c.Buildings) == 1 && c.Buildings[0].Kind == "enclosure" && len(c.Buildings[0].Cells) == 4
	})
	next, err := Apply(s, command)
	if err != nil {
		t.Fatal(err)
	}
	full, err := boardCondition(&next.Players[0], "every_buildable_hex_covered")
	if err != nil || !full {
		t.Fatalf("candidate did not complete the actual land: %v", err)
	}
	found := false
	for _, group := range next.Resolution.Groups {
		for _, effect := range group {
			if effect.Op == "gain" && effect.Resource == "appeal" && effect.Amount == 7 {
				found = true
			}
		}
	}
	if !found {
		t.Fatal("completion candidate did not queue the map's actual seven appeal reward")
	}
}

func TestStrategyCoveragePotentialUsesNearbyActualRewards(t *testing.T) {
	s := mapped(t, "0")
	p := &s.Players[0]
	if got := strategyCoveragePotential(s, p); got != 0 {
		t.Fatalf("distant coverage got generic per-cell value: %v", got)
	}
	land := []Hex{}
	for _, cell := range boardFor(p) {
		if cell.Terrain == "land" {
			land = append(land, cell.Hex)
		}
	}
	coverageSceneLeaving(s, land[:8])
	far := strategyCoveragePotential(s, p)
	coverageSceneLeaving(s, land[:2])
	near := strategyCoveragePotential(s, p)
	if near <= far || near <= 0 || near > 5 {
		t.Fatalf("near completion potential %.3f should exceed farther %.3f within bound", near, far)
	}
	coverageSceneLeaving(s, nil)
	if got := strategyCoveragePotential(s, p); got != 0 {
		t.Fatalf("actual completed appeal reward must replace potential: %.3f", got)
	}
	p.MapID = ""
	if got := strategyCoveragePotential(s, p); got != 0 {
		t.Fatalf("synthetic map without a reward invented payout: %.3f", got)
	}
}

func TestStrategyDrawingBoardPreservesRegionCompletionPlacement(t *testing.T) {
	s := mapped(t, "13")
	p := &s.Players[0]
	goals := strategyCoverageGoals(p)
	if len(goals) != 4 {
		t.Fatalf("Drawing Board must have four regional goals, no full-board goal: %+v", goals)
	}
	region := specialFor(p).Regions[1]
	last := Hex{region.Cells[len(region.Cells)-1][0], region.Cells[len(region.Cells)-1][1]}
	for _, h := range region.Cells[:len(region.Cells)-1] {
		p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Kind: "enclosure", Cells: []Hex{{h[0], h[1]}}})
	}
	if ValidateBuild(p, []Hex{last}, true) != nil {
		t.Fatal("region's remaining cell must be buildable")
	}
	found := false
	placements := strategyPlacements(p, Shapes()[1], true, 5)
	for _, cells := range placements {
		if contains(cells, last) {
			found = true
		}
	}
	if !found || len(placements) > 5 {
		t.Fatal("bounded shortlist pruned region completion in favor of terrain and immediate bonuses")
	}
	before := strategyCoveragePotential(s, p)
	p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Kind: "pavilion", Cells: []Hex{last}})
	if got := strategyCoveragePotential(s, p); got <= 0 || got > 5 || before <= 0 {
		t.Fatalf("real recurring region reward lost planning value: before%.3f after%.3f", before, got)
	}
}

func TestStrategyPackingAvoidsCreatingSmallPockets(t *testing.T) {
	board := []Cell{}
	for q := 0; q < 5; q++ {
		board = append(board, Cell{Hex: Hex{q, 0}, Terrain: "land"})
	}
	occupied := map[Hex]bool{}
	end := strategyCoveragePackingCost(board, occupied, []Hex{{0, 0}})
	middle := strategyCoveragePackingCost(board, occupied, []Hex{{2, 0}})
	if middle <= end {
		t.Fatalf("split two-cell pockets cost%.3f should exceed intact remainder%.3f", middle, end)
	}
}

func TestStrategyPlacementsDeduplicateRotations(t *testing.T) {
	p := &Player{}
	placements := strategyPlacements(p, Shapes()[2], true, 5)
	if len(placements) != 5 {
		t.Fatalf("expected bounded placements, got%d", len(placements))
	}
	for i, cells := range placements {
		for _, other := range placements[i+1:] {
			if contains(other, cells[0]) && contains(other, cells[1]) {
				t.Fatal("equivalent rotations consumed multiple shortlist slots")
			}
		}
	}
}

func TestStrategyCandidateSplitAnimalHousing(t *testing.T) {
	s := marineSpaceFixture(t)
	p := &s.Players[0]
	p.Played = nil
	p.Hand = []string{"552"}
	p.Money = 60
	// Neither aquarium can independently house the two-capacity animal.
	p.Enclosures[1].Spaces = map[string]int{"536": 4}
	requireStrategyCandidate(t, s, func(c Command) bool {
		return c.Action == "animals" && contains(c.Cards, "552") && c.Allocation[1] == 1 && c.Allocation[2] == 1
	})
}

func TestStrategyCandidateZeroCapacityAnimalHousing(t *testing.T) {
	s := sponsorScene(t, "486")
	p := &s.Players[0]
	p.Money = 60
	p.Enclosures = []Enclosure{{ID: 1, Kind: "reptile_house", Cells: []Hex{{0, 4}, {0, 3}, {1, 3}, {1, 4}, {2, 3}}, Spaces: map[string]int{"old": 5}}}
	setAction(p, "animals", 5, false)
	requireStrategyCandidate(t, s, func(c Command) bool {
		count, present := c.Allocation[1]
		return c.Action == "animals" && contains(c.Cards, "486") && present && count == 0
	})
}

func TestStrategyCandidateReleaseSplitSource(t *testing.T) {
	s := marineSpaceFixture(t)
	p := &s.Players[0]
	p.Hand = []string{"121"}
	setAction(p, "association", 5, false)
	requireStrategyCandidate(t, s, func(c Command) bool {
		return c.Action == "association" && len(c.Tasks) == 1 && c.Tasks[0].Animal == "552" && c.SourceAllocation[1] == 1 && c.SourceAllocation[2] == 1
	})
}

func TestStrategyCandidateMigrationSplitSource(t *testing.T) {
	s := marineSpaceFixture(t)
	p := &s.Players[0]
	p.Enclosures = append(p.Enclosures, Enclosure{ID: 4, Kind: "reptile_house", Cells: Shapes()[5]})
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main", MigrationDestination: 4}
	s.Pending = nil
	s.input("migration", "新建特殊饲养区", 4, nil)
	requireStrategyCandidate(t, s, func(c Command) bool {
		return contains(c.Cards, "552") && c.SourceAllocation[1] == 1 && c.SourceAllocation[2] == 1 && c.Allocation[4] == 2
	})
}
