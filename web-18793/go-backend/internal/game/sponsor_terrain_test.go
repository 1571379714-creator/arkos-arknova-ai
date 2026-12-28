package game

import "testing"

func TestResearcherWaterRockCoverRetainsConnectionOverlapAndUpgradeGates(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	if ValidateBuild(p, []Hex{{0, 0}}, false) == nil {
		t.Fatal("water build without researcher")
	}
	p.Played = []string{"219"}
	for _, h := range []Hex{{0, 0}, {0, 5}} {
		if err := ValidateBuild(p, []Hex{h}, false); err != nil {
			t.Fatal("border water/rock permit", err)
		}
	}
	if ValidateBuild(p, []Hex{{4, 1}}, false) == nil {
		t.Fatal("disconnected first building")
	}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 0}}}}
	if ValidateBuild(p, []Hex{{0, 0}}, true) == nil {
		t.Fatal("overlap allowed")
	}
	if ValidateBuild(p, []Hex{{8, 1}}, true) == nil {
		t.Fatal("disconnected water allowed")
	}
	if err := ValidateBuild(p, []Hex{{0, 1}}, false); err != nil {
		t.Fatal(err)
	}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{6, -2}}}}
	if ValidateBuild(p, []Hex{{7, -2}}, false) == nil {
		t.Fatal("researcher bypassed map II")
	}
	if err := ValidateBuild(p, []Hex{{7, -2}}, true); err != nil {
		t.Fatal(err)
	}
}
func TestResearcherWaivesHousingTerrainButNotSizeConditionsOrCost(t *testing.T) {
	s := sponsorScene(t, "486")
	p := &s.Players[0]
	p.Played = []string{"219"}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 2}}}}
	setAction(p, "animals", 2, false)
	if terrainNeighborCount(p, p.Enclosures[0].Cells, "rock") != 0 {
		t.Fatal("fixture touches rock")
	}
	x := applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}})
	x = resolveGains(t, x)
	icons, err := x.Icons(0)
	if err != nil || icons["rock"] != 1 || x.Players[0].Money != 16 || x.Players[0].Appeal != 2 {
		t.Fatal("printed icon, cost or reward changed", icons)
	}
	p.Money = 3
	if _, err := Apply(s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"486"}, Enclosures: []int{1}}); err == nil {
		t.Fatal("cost waived")
	}
	p.Money = 40
	p.Hand = []string{"498"}
	if _, err := Apply(s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"498"}, Enclosures: []int{1}}); err == nil {
		t.Fatal("two science waived")
	}
	p.Hand = []string{"417"}
	if _, err := Apply(s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"417"}, Enclosures: []int{1}}); err == nil {
		t.Fatal("size waived")
	}
}
func TestCoveredTerrainStopsAdjacencyEvenAfterResearcherRemoval(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	if terrainNeighborCount(p, []Hex{{0, 2}}, "water") != 1 {
		t.Fatal("fixture")
	}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 1}}}}
	if terrainNeighborCount(p, []Hex{{0, 2}}, "water") != 0 {
		t.Fatal("covered printed water still counts")
	}
	p.Enclosures[0].Kind = "tunnel"
	if terrainNeighborCount(p, []Hex{{0, 2}}, "water") != 1 {
		t.Fatal("tunnel must retain water")
	}
}
func TestResearcherImmediateAndEndgameCountPrintedIconsNotMapHexes(t *testing.T) {
	s := sponsorScene(t, "219")
	s.Players[0].Played = []string{"245", "246"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"219"}})
	s = sponsorPick(t, s, "219", "gain")
	if s.Players[0].Money != 28 {
		t.Fatal("should pay 2 for each of 2 water and 2 rock icons", s.Players[0].Money)
	}
	s = finishSponsor(t, s)
	r, err := s.EvaluateSponsor(0, "219")
	if err != nil || r.Appeal != 4 {
		t.Fatal("pair score", r, err)
	}
	s.Players[0].Played = append(s.Players[0].Played, "444", "484")
	r, err = s.EvaluateSponsor(0, "219")
	if err != nil || r.Appeal != 6 {
		t.Fatal("pair cap", r, err)
	}
}
func TestResearcherAllowsUniqueBuildingTerrainWaiverAndMigrationSource(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"219", "484"}
	d, _ := s.definition("245")
	_, up := action(p, "build")
	_ = up
	// Rotate-only original sponsor shape on a dry patch, no changed metadata.
	shape := []Hex{}
	for _, h := range d.Sponsor.UniqueBuilding.Cells {
		shape = append(shape, Hex{h[0], h[1]})
	}
	found := false
	for _, cell := range boardFor(p) {
		for rot := 0; rot < 6; rot++ {
			cells := Transform(shape, rot, false, cell.Hex)
			if ValidateBuild(p, cells, true) != nil || terrainNeighborCount(p, cells, "water") > 0 {
				continue
			}
			setAction(p, "build", 2, true)
			if err := s.placeSponsorBuilding(p, d, cells); err != nil {
				t.Fatal(err)
			}
			found = true
			break
		}
		if found {
			break
		}
	}
	if !found {
		t.Fatal("no dry sponsor fixture")
	}
	// Release takes matching special counters, with the same terrain waiver.
	p.Enclosures = []Enclosure{{ID: 1, Kind: "reptile_house", Cells: []Hex{{0, 2}}, Spaces: map[string]int{"other": 1}}, {ID: 2, Kind: "enclosure", Cells: []Hex{{0, 3}}, Animal: "484"}}
	a, _ := s.definition("484")
	if err := s.freeAnimalSpace(p, a, 0, nil, 0); err != nil {
		t.Fatal(err)
	}
	if enclosureLoad(p.Enclosures[0]) != 0 || p.Enclosures[1].Animal != "484" {
		t.Fatal("waiver not used for special release source")
	}
}
