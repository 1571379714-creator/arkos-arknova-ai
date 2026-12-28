package game

import (
	"reflect"
	"testing"
)

func reconstructionScene(t *testing.T) *State {
	s := sponsorScene(t, "280")
	s.Players[0].Enclosures = []Enclosure{
		{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 2}}},
		{ID: 2, Kind: "enclosure", Cells: []Hex{{1, 2}}},
		{ID: 3, Kind: "enclosure", Cells: []Hex{{2, 2}}},
	}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"280"}})
	return sponsorPick(t, s, "280", "optional_relocate_buildings")
}

func TestReconstructionLiftsAllThenPreservesIdentityAndOrder(t *testing.T) {
	s := reconstructionScene(t)
	p := &s.Players[0]
	p.Enclosures[0].Animal = "405"
	p.Played = append(p.Played, "405")
	beforeMoney, beforeAppeal := p.Money, p.Appeal
	// Swapping occupied cells requires lifting both before either replacement.
	s = applyOK(t, s, Command{Kind: "choice", Choice: "relocate", Relocations: []Relocation{
		{Building: 1, Cells: []Hex{{1, 2}}}, {Building: 2, Cells: []Hex{{0, 2}}},
	}})
	p = &s.Players[0]
	if p.Enclosures[0].ID != 1 || p.Enclosures[0].Animal != "405" || p.Enclosures[0].Cells[0] != (Hex{1, 2}) || p.Enclosures[1].ID != 2 || p.Enclosures[1].Cells[0] != (Hex{0, 2}) {
		t.Fatal("reconstruction lost tile identity, occupants or order", p.Enclosures)
	}
	if p.Money != beforeMoney || p.Appeal != beforeAppeal || s.Resolution.Input != nil {
		t.Fatal("relocation charged money, replayed animal, or queued migration")
	}
	for _, group := range s.Resolution.Groups {
		for _, e := range group {
			if e.Op != "sponsor_effect" {
				t.Fatal("relocation generated a map/animal reward", e)
			}
		}
	}
}

func TestReconstructionInvalidBatchIsAtomic(t *testing.T) {
	s := reconstructionScene(t)
	for _, moves := range [][]Relocation{
		nil,
		{{Building: 999, Cells: []Hex{{0, 3}}}},
		{{Building: 1, Cells: []Hex{{0, 3}}}, {Building: 1, Cells: []Hex{{1, 3}}}},
		{{Building: 1, Cells: []Hex{{0, 3}}}, {Building: 2, Cells: []Hex{{0, 3}}}},
		{{Building: 1, Cells: []Hex{{0, 3}}}, {Building: 2, Cells: []Hex{{99, 99}}}},
		{{Building: 1, Cells: []Hex{{0, 0}}}}, // printed water
		{{Building: 1, Cells: []Hex{{0, 3}, {1, 3}}}},
		{{Building: 1, Cells: []Hex{{0, 3}}}, {Building: 2}, {Building: 3}, {Building: 4}},
	} {
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: "relocate", Relocations: moves})
	}
}

func TestReconstructionSuppressesPrintedBonusesButNotPavilion(t *testing.T) {
	s := reconstructionScene(t)
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	for _, e := range s.Resolution.Groups[0] {
		if e.Sponsor != nil && e.Sponsor.Building == "pavilion" {
			s = applyOK(t, s, Command{Kind: "choice", Choice: e.ID})
			break
		}
	}
	p := &s.Players[0]
	money, appeal := p.Money, p.Appeal
	// Find a valid printed-bonus cell, so this checks the real placement path.
	placed := false
	for _, cell := range boardFor(p) {
		if cell.Bonus == "" {
			continue
		}
		next, err := Apply(s, Command{Kind: "choice", Target: "pavilion", Cells: []Hex{cell.Hex}})
		if err == nil {
			s, placed = next, true
			break
		}
	}
	if !placed || s.Players[0].Money != money || s.Players[0].Appeal != appeal+1 || len(s.Pending) != 1 || s.Pending[0].Kind != "effect" {
		t.Fatal("free pavilion/placement suppression incorrect", s.Pending)
	}
}

func TestReconstructionFullZooRewardAndScoring(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"280"}
	p.Enclosures = nil
	for _, cell := range boardFor(p) {
		if cell.Terrain == "land" {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: []Hex{cell.Hex}})
		}
	}
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "main"}
	s.input("reconstruction", "280", 3, nil)
	old := p.Enclosures[0]
	s = applyOK(t, s, Command{Kind: "choice", Choice: "relocate", Relocations: []Relocation{{Building: old.ID, Cells: old.Cells}}})
	if s.Players[0].Appeal != 0 {
		t.Fatal("moving existing tile retriggered full zoo")
	}
	result, err := s.EvaluateSponsor(0, "280")
	if err != nil || result.Appeal != 5 {
		t.Fatal("full zoo final bonus", result, err)
	}
	// New completion outside relocation remains valid even while 280 is active.
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
	if err := s.placementRewards(&s.Players[0], old.Cells); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups) != 1 || len(s.Resolution.Groups[0]) != 1 || s.Resolution.Groups[0][0].Amount != 7 {
		t.Fatal("280 suppressed normal complete-zoo reward")
	}
}

func TestReconstructionOpponentDoesNotBlockProject(t *testing.T) {
	s := supportScene(t)
	s.Ruleset = "marine"
	s.Players[1].Played = []string{"280"}
	before := append([]Enclosure{}, s.Players[1].Enclosures...)
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
	if !reflect.DeepEqual(before, s.Players[1].Enclosures) {
		t.Fatal("opponent's reconstruction changed their zoo")
	}
}

func TestReconstructionPreservesAquariumTokensWithoutMigration(t *testing.T) {
	s := reconstructionScene(t)
	p := &s.Players[0]
	var aquarium Enclosure
	for _, cell := range boardFor(p) {
		for rotation := 0; rotation < 6; rotation++ {
			cells := Transform(BuildingShape("small_aquarium", 2), rotation, false, cell.Hex)
			probe := Clone(s)
			if probe.placePaidBuildingWithPrice(&probe.Players[0], Building{Kind: "small_aquarium", Cells: cells}, true, 0, false) == nil {
				aquarium = probe.Players[0].Enclosures[len(probe.Players[0].Enclosures)-1]
				break
			}
		}
		if aquarium.ID != 0 {
			break
		}
	}
	if aquarium.ID == 0 {
		t.Fatal("fixture has no legal aquarium")
	}
	aquarium.Spaces = map[string]int{"529": 1}
	p.Enclosures = append(p.Enclosures, aquarium)
	p.Played = append(p.Played, "529")
	p.BuiltSpecialFamilies = map[string]bool{"aquarium": true}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "relocate", Relocations: []Relocation{{Building: aquarium.ID, Cells: aquarium.Cells}}})
	if !reflect.DeepEqual(s.Players[0].Enclosures[len(p.Enclosures)-1], aquarium) || !s.Players[0].BuiltSpecialFamilies["aquarium"] {
		t.Fatal("aquarium identity or capacity counters lost")
	}
	if s.Resolution.MigrationDestination != 0 || s.Resolution.Input != nil {
		t.Fatal("moving an existing aquarium granted a construction/migration window")
	}
}

func TestReconstructionPreservesBuildIIPlacementRestriction(t *testing.T) {
	s := reconstructionScene(t)
	s.Players[0].Played = append(s.Players[0].Played, "219")
	// The Build-II restriction remains a placement rule even with 219.
	for _, cell := range boardFor(&s.Players[0]) {
		if cell.Restricted {
			rejectUnchanged(t, s, Command{Kind: "choice", Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: []Hex{cell.Hex}}}})
		}
	}
}

func TestReconstructionSuppressesHollywoodAndArchaeologist(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	if err := ApplyMap(p, "8"); err != nil {
		t.Fatal(err)
	}
	p.Played = []string{"280", "221"}
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
	for _, h := range specialFor(p).Cells {
		p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: []Hex{{h[0], h[1]}}})
		if err := s.placementRewards(p, []Hex{{h[0], h[1]}}); err != nil {
			t.Fatal(err)
		}
	}
	if len(s.Resolution.Groups) != 0 {
		t.Fatal("suppressed H-space or printed coverage retriggered rewards", s.Resolution.Groups)
	}
}
