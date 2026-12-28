package game

import "testing"

func TestFullZooRewardRequiresNewLandCoverageAndRepeatsAfterCutDown(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"219"}
	// Fill the original land cells; the next coverage call represents placing
	// the last tile. Printed water and rock are intentionally still uncovered.
	p.Enclosures = nil
	for _, c := range boardFor(p) {
		if c.Terrain == "land" {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Kind: "enclosure", Cells: []Hex{c.Hex}})
		}
	}
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
	if err := s.placementRewards(p, []Hex{{0, 2}}); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups) != 1 || len(s.Resolution.Groups[0]) != 1 || s.Resolution.Groups[0][0].Amount != 7 {
		t.Fatal("full-map printed reward not queued once")
	}
	s.Resolution.Groups = nil
	p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: []Hex{{0, 0}}})
	if err := s.placementRewards(p, []Hex{{0, 0}}); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups) != 0 {
		t.Fatal("covering extra water reissued full-zoo reward")
	}
	// Official Marine glossary, Cut Down: covering the exposed land again
	// can earn full-zoo appeal again. This is not a lifetime-only reward.
	old := p.Enclosures[0]
	p.Enclosures = p.Enclosures[1:]
	p.Enclosures = append(p.Enclosures, old)
	if err := s.placementRewards(p, old.Cells); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups) != 1 || s.Resolution.Groups[0][0].Amount != 7 {
		t.Fatal("refilling exposed land did not reissue full-zoo reward")
	}
}
