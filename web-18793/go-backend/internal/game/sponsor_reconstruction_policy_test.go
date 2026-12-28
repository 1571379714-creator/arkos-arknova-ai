package game

import (
	"reflect"
	"slices"
	"testing"
)

func reconstructionPolicyScene(t *testing.T, mapID string) *State {
	t.Helper()
	s := sponsorScene(t)
	p := &s.Players[0]
	if err := ApplyMap(p, mapID); err != nil {
		t.Fatal(err)
	}
	p.Played = []string{"280"}
	p.Enclosures = nil
	for i := range p.Actions {
		if p.Actions[i].Kind == "build" {
			p.Actions[i].Upgraded = true
		}
	}
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "main"}
	return s
}

// Filler buildings make both proposed footprints adjacent to surviving tiles.
// The moved tile has ID 1, allowing the assertions to track the same object.
func reconstructionPolicyFill(p *Player, excluded ...[]Hex) {
	for _, cell := range boardFor(p) {
		if cell.Terrain != "land" {
			continue
		}
		skip := false
		for _, cells := range excluded {
			skip = skip || slices.Contains(cells, cell.Hex)
		}
		if !skip {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: []Hex{cell.Hex}})
		}
	}
}

func reconstructionPolicyLayouts(p *Player, size int) [][]Hex {
	out := [][]Hex{}
	for _, anchor := range boardFor(p) {
		for rotation := 0; rotation < 6; rotation++ {
			cells := Transform(BuildingShape("enclosure", size), rotation, false, anchor.Hex)
			if validateBuildTerrain(p, cells, true, true, false) == nil {
				out = append(out, cells)
			}
		}
	}
	return out
}

func TestReconstructionPolicyMovesPavilionWithoutRepeatingConstruction(t *testing.T) {
	s := reconstructionScene(t)
	p := &s.Players[0]
	p.Enclosures[0].Kind = "pavilion"
	p.Played = append(p.Played, "276", "241", "242")
	beforeMoney, beforeAppeal, beforeX := p.Money, p.Appeal, p.X
	s = applyOK(t, s, Command{Kind: "choice", Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: []Hex{{0, 3}}}}})
	p = &s.Players[0]
	if p.Enclosures[0].Kind != "pavilion" || p.Enclosures[0].Cells[0] != (Hex{0, 3}) || p.Appeal != beforeAppeal || p.Money != beforeMoney || p.X != beforeX {
		t.Fatal("relocation repeated pavilion or terrain construction rewards", p.Enclosures[0])
	}
	if len(s.Resolution.BuildingTriggers) != 0 {
		t.Fatal("relocation consumed the landscape gardener construction window")
	}
	for _, group := range s.Resolution.Groups {
		for _, e := range group {
			if e.Source == "276" || e.Source == "241" || e.Source == "242" {
				t.Fatal("relocation queued a new construction effect", e)
			}
		}
	}
}

func TestReconstructionPolicyPreservesOccupiedTileAfterLosingTerrain(t *testing.T) {
	s := reconstructionPolicyScene(t, "0")
	p := &s.Players[0]
	d, err := s.definition("449")
	if err != nil {
		t.Fatal(err)
	}
	layouts := reconstructionPolicyLayouts(p, d.Animal.Size)
	var origin, destination []Hex
	for _, a := range layouts {
		if !animalTerrainSatisfied(p, a, d.Animal) {
			continue
		}
		for _, b := range layouts {
			if animalTerrainSatisfied(p, b, d.Animal) {
				continue
			}
			overlaps := false
			for _, h := range a {
				overlaps = overlaps || slices.Contains(b, h)
			}
			if !overlaps {
				origin, destination = a, b
				break
			}
		}
		if len(origin) > 0 {
			break
		}
	}
	if len(origin) == 0 {
		t.Fatal("fixture has no terrain-changing relocation")
	}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: origin, Animal: "449"}}
	p.Played = append(p.Played, "449")
	reconstructionPolicyFill(p, origin, destination)
	if err := s.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: destination}}}); err != nil {
		t.Fatal(err)
	}
	if p.Enclosures[0].Animal != "449" || animalTerrainSatisfied(p, p.Enclosures[0].Cells, d.Animal) || len(s.Resolution.Groups) != 0 || s.Resolution.MigrationDestination != 0 {
		t.Fatal("terrain relocation changed residents or replayed animal admission")
	}
}

func TestReconstructionPolicyPreservesOccupiedTileAfterLosingEffectiveSize(t *testing.T) {
	s := reconstructionPolicyScene(t, "0")
	p := &s.Players[0]
	p.Played = append(p.Played, "272", "426")
	layouts := reconstructionPolicyLayouts(p, 3)
	var origin, destination []Hex
	for _, cells := range layouts {
		b := Enclosure{Kind: "enclosure", Cells: cells}
		if effectiveEnclosureSize(p, b) == 5 && origin == nil {
			origin = cells
		}
		if effectiveEnclosureSize(p, b) == 3 && destination == nil {
			destination = cells
		}
	}
	if origin == nil || destination == nil {
		t.Fatal("fixture has no effective-size-changing relocation")
	}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: origin, Animal: "426"}}
	reconstructionPolicyFill(p, origin, destination)
	if err := s.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: destination}}}); err != nil {
		t.Fatal(err)
	}
	if p.Enclosures[0].Animal != "426" || effectiveEnclosureSize(p, p.Enclosures[0]) != 3 || len(p.Enclosures[0].Cells) != 3 || len(s.Resolution.Groups) != 0 {
		t.Fatal("effective size change removed occupants, enlarged footprint or replayed admission")
	}
}

func TestReconstructionPolicyCompletedRegionDoesNotReopenDuringLift(t *testing.T) {
	s := reconstructionPolicyScene(t, "13")
	p := &s.Players[0]
	reconstructionPolicyFill(p)
	region := specialFor(p).Regions[0]
	index := slices.IndexFunc(p.Enclosures, func(b Enclosure) bool { return b.Cells[0] == (Hex{region.Cells[0][0], region.Cells[0][1]}) })
	if index < 0 || !allCovered(p, region.Cells) {
		t.Fatal("region fixture is not complete")
	}
	b := p.Enclosures[index]
	if err := s.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{{Building: b.ID, Cells: b.Cells}}}); err != nil {
		t.Fatal(err)
	}
	if !allCovered(p, region.Cells) || len(s.Resolution.Groups) != 0 {
		t.Fatal("temporary lift retriggered complete region")
	}
}

func TestReconstructionPolicyFinalRegionTransitionQueuesOnce(t *testing.T) {
	s := reconstructionPolicyScene(t, "13")
	p := &s.Players[0]
	regions := specialFor(p).Regions
	target := Hex{regions[0].Cells[0][0], regions[0].Cells[0][1]}
	origin := Hex{regions[1].Cells[0][0], regions[1].Cells[0][1]}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{origin}}}
	reconstructionPolicyFill(p, []Hex{origin}, []Hex{target})
	if allCovered(p, regions[0].Cells) || !allCovered(p, regions[1].Cells) {
		t.Fatal("region fixture lacks expected initial states")
	}
	if err := s.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: []Hex{target}}}}); err != nil {
		t.Fatal(err)
	}
	if !allCovered(p, regions[0].Cells) || allCovered(p, regions[1].Cells) || len(s.Resolution.Groups) != 1 || len(s.Resolution.Groups[0]) != 1 {
		t.Fatal("region transition was not computed from final coverage", s.Resolution.Groups)
	}
	es, err := s.mapEffects("分区建成："+regions[0].Name, regions[0].Immediate, "")
	if err != nil || es[0].Op != s.Resolution.Groups[0][0].Op || es[0].Amount != s.Resolution.Groups[0][0].Amount {
		t.Fatal("wrong completed region reward", es, err)
	}
	// The region-income operation must use current coverage, including loss.
	s.Resolution.Groups = nil
	_, err = s.executeMapEffect(s.Resolution.effect("分区收入", "region_income", 0, regions[1].ID))
	if err != nil || len(s.Resolution.Groups) != 0 {
		t.Fatal("uncovered region retained break income", err)
	}
}

func TestReconstructionPolicyAIMapStrengthFollowsFinalCoverage(t *testing.T) {
	s := reconstructionPolicyScene(t, "12")
	p := &s.Players[0]
	feature := specialFor(p).Cells[0]
	origin := Hex{feature[0], feature[1]}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{origin}}}
	before := actionStrengths(p)
	var destination Hex
	found := false
	for _, cell := range boardFor(p) {
		if cell.Hex == origin || cell.Terrain != "land" {
			continue
		}
		probe := Clone(s)
		if probe.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: []Hex{cell.Hex}}}}) == nil && !reflect.DeepEqual(before, actionStrengths(&probe.Players[0])) {
			destination, found = cell.Hex, true
			break
		}
	}
	if !found {
		t.Fatal("fixture has no AI feature-clearing move")
	}
	if err := s.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: []Hex{destination}}}}); err != nil {
		t.Fatal(err)
	}
	if reflect.DeepEqual(before, actionStrengths(p)) {
		t.Fatal("AI map kept strength for the uncovered feature")
	}
	if err := s.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: []Hex{origin}}}}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(before, actionStrengths(p)) || len(s.Resolution.Groups) != 0 {
		t.Fatal("AI feature failed to restore derived strength or repeated rewards")
	}
}

func TestReconstructionPolicyNewBuildingRefillsOpenedFullZooWithoutRepeat(t *testing.T) {
	s := reconstructionPolicyScene(t, "0")
	p := &s.Players[0]
	p.Played = append(p.Played, "219")
	reconstructionPolicyFill(p)
	var move Relocation
	for _, cell := range boardFor(p) {
		if cell.Terrain == "land" {
			continue
		}
		for _, b := range p.Enclosures {
			probe := Clone(s)
			candidate := Relocation{Building: b.ID, Cells: []Hex{cell.Hex}}
			if probe.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{candidate}}) == nil {
				move = candidate
				break
			}
		}
		if move.Building != 0 {
			break
		}
	}
	if move.Building == 0 {
		t.Fatal("fixture has no move from complete land to terrain")
	}
	old := p.Enclosures[slices.IndexFunc(p.Enclosures, func(b Enclosure) bool { return b.ID == move.Building })]
	if err := s.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{move}}); err != nil {
		t.Fatal(err)
	}
	if !s.reconstructionCompletionSuppressed(p) {
		t.Fatal("relocation did not mark the previously complete zoo")
	}
	// A nested relocation returning the old tile must honor the same marker.
	probe := Clone(s)
	probe.ResolutionStack = []*Resolution{probe.Resolution}
	probe.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "main"}
	if err := probe.reconstruct(Command{Choice: "relocate", Relocations: []Relocation{{Building: move.Building, Cells: old.Cells}}}); err != nil {
		t.Fatal(err)
	}
	if len(probe.Resolution.Groups) != 0 || probe.Players[0].Appeal != 0 {
		t.Fatal("nested relocation repeated full-zoo completion reward")
	}
	if err := s.placePaidBuildingWithPrice(p, Building{Kind: "pavilion", Cells: old.Cells}, true, 0, false); err != nil {
		t.Fatal("new construction was blocked", err)
	}
	if p.Appeal != 1 || len(s.Resolution.Groups) != 0 {
		t.Fatal("new pavilion repeated full-zoo completion reward", p.Appeal, s.Resolution.Groups)
	}
	parent := s.Resolution
	s.ResolutionStack = []*Resolution{parent}
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "main"}
	if !s.reconstructionCompletionSuppressed(p) {
		t.Fatal("nested placement lost completion suppression")
	}
	s.ResolutionStack = nil
	if s.reconstructionCompletionSuppressed(p) {
		t.Fatal("completion suppression escaped the reconstruction resolution")
	}
}

func TestReconstructionPolicyBatchErrorRemainsAtomicWithPavilionAndAnimal(t *testing.T) {
	s := reconstructionScene(t)
	s.Players[0].Enclosures[0].Kind = "pavilion"
	s.Players[0].Enclosures[1].Animal = "405"
	s.Players[0].Played = append(s.Players[0].Played, "405", "276")
	before := Clone(s)
	rejectUnchanged(t, s, Command{Kind: "choice", Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: []Hex{{0, 3}}}, {Building: 2, Cells: []Hex{{99, 99}}}}})
	if !reflect.DeepEqual(before.Players, s.Players) {
		t.Fatal("invalid batch changed pavilion or animal occupancy")
	}
}
