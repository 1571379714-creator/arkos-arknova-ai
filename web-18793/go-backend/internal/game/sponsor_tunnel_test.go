package game

import "testing"

func TestTunnelPlacementAndWaterIdentityNoPrintedIcon(t *testing.T) {
	s, err := NewExercise("sponsor-tunnel", 31)
	if err != nil {
		t.Fatal(err)
	}
	c := Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"279"}, Cells: []Hex{{0, 0}, {0, 1}}}
	for _, cells := range [][]Hex{{{0, 3}, {1, 2}}, {{8, 0}, {8, 1}}, {{0, 0}, {0, 2}}} {
		bad := c
		bad.Cells = cells
		if _, err := Apply(s, bad); err == nil {
			t.Fatal("tunnel accepted dry, disconnected or wrong shape", cells)
		}
	}
	s = applyOK(t, s, c)
	s = resolveGains(t, s)
	p := &s.Players[0]
	icons, err := s.Icons(0)
	if err != nil || icons["water"] != 0 || p.Enclosures[1].Kind != "tunnel" || p.Money != 20 || p.Appeal != 2 {
		t.Fatal("tunnel building/icon/reward", icons, p)
	}
	if terrainNeighborCount(p, []Hex{{0, 2}}, "water") != 1 || s.Resolution.Input.Kind != "migration" {
		t.Fatal("water identity or migration omitted")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	s = finishSponsor(t, s)
	if s.Phase != "exerciseComplete" {
		t.Fatal("tunnel action did not complete")
	}
}
func TestTunnelCapacitySharesAquariumFamilyAndRespectsEachHousingTerrain(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Enclosures = []Enclosure{{ID: 1, Kind: "tunnel", Cells: []Hex{{0, 0}, {0, 1}}, Spaces: map[string]int{}}, {ID: 2, Kind: "large_aquarium", Cells: []Hex{{1, 0}}, Spaces: map[string]int{}}}
	d, _ := s.definition("551")
	if err := s.accommodate(p, d, Command{Allocation: map[int]int{1: 2, 2: 1}}); err != nil {
		t.Fatal(err)
	}
	if enclosureLoad(p.Enclosures[0]) != 2 || enclosureLoad(p.Enclosures[1]) != 1 {
		t.Fatal("split capacity")
	}
	if err := s.accommodate(p, d, Command{Allocation: map[int]int{1: 3}}); err == nil {
		t.Fatal("exceeded tunnel capacity")
	}
}
func TestTunnelEndgameCountsDistinctSmallAndLargeNotSponsorAquarium(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"279", "245"}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "tunnel", Cells: []Hex{{0, 0}, {0, 1}}}, {ID: 2, Kind: "sponsor:245", Cells: []Hex{{1, 0}}}}
	for _, tc := range []struct {
		kind  string
		score int
	}{{"sponsor:245", 0}, {"small_aquarium", 3}} {
		p.Enclosures[1].Kind = tc.kind
		r, err := s.EvaluateSponsor(0, "279")
		if err != nil || r.Appeal != tc.score {
			t.Fatal("wrong adjacent building class", r, err)
		}
	}
	p.Enclosures = append(p.Enclosures, Enclosure{ID: 3, Kind: "large_aquarium", Cells: []Hex{{1, -1}, {1, 0}}})
	r, err := s.EvaluateSponsor(0, "279")
	if err != nil || r.Appeal != 5 {
		t.Fatal("same aquarium touching two tunnel cells counted twice", r, err)
	}
}
