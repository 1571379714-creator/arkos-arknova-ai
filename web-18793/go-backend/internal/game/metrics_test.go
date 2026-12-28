package game

import "testing"

func scoreFixture() *State {
	return &State{Ruleset: "marine", Players: []Player{{ID: 0, Name: "甲", Played: []string{}, Enclosures: []Enclosure{}, Supports: []ProjectSupport{}}, {ID: 1, Name: "乙"}, {ID: 2, Name: "丙"}}}
}
func expectFinal(t *testing.T, s *State, id string, metric, cp int) {
	t.Helper()
	r, e := s.EvaluateFinalCard(0, id)
	if e != nil {
		t.Fatal(e)
	}
	if r.Metric != metric || r.Conservation != cp {
		t.Fatalf("%s: metric/CP = %d/%d, want %d/%d", r.Key, r.Metric, r.Conservation, metric, cp)
	}
}
func TestEditionAwareIconCounting(t *testing.T) {
	s := scoreFixture()
	p := &s.Players[0]
	p.Played = []string{"545", "250", "241", "407"}
	p.Partners = []string{"asia"}
	p.Universities = []string{"science", "animal:sea_animal"}
	p.Enclosures = []Enclosure{{Kind: "small_aquarium"}, {Kind: "tunnel"}}
	i, e := s.Icons(0)
	if e != nil {
		t.Fatal(e)
	}
	if i["sea_animal"] != 4 || i["science"] != 3 || i["water"] != 6 || i["asia"] != 2 {
		t.Fatal("icons, not cards or prerequisites; no double-counted water", i)
	}
	s.Ruleset = "base"
	p.Played = []string{"250", "241", "407"}
	p.Universities = nil
	p.Enclosures = nil
	i, e = s.Icons(0)
	if e != nil {
		t.Fatal(e)
	}
	if i["water"] != 4 || i["sea_animal"] != 0 {
		t.Fatal("marine reprint leaked into base", i)
	}
}
func TestOriginalAndMarineFinalThresholdsDiffer(t *testing.T) {
	s := scoreFixture()
	s.Players[0].Played = []string{"401", "407", "417"}
	s.Ruleset = "base"
	expectFinal(t, s, "001", 3, 2)
	s.Ruleset = "marine"
	expectFinal(t, s, "001", 3, 3)
	// Each objective scores the highest reached tier, not the sum of tiers.
	s.Players[0].Universities = []string{"science", "science", "science"}
	expectFinal(t, s, "003", 6, 3)
	s.Ruleset = "base"
	expectFinal(t, s, "003", 6, 4)
}
func TestEndgameNeighborIsStrictAndOnlyOwnPartnersDouble(t *testing.T) {
	s := scoreFixture()
	s.Players[0].Partners = []string{"africa", "asia"}
	s.Players[2].Partners = []string{"africa", "asia"}
	s.Players[2].Played = []string{"407"}
	expectFinal(t, s, "017", 1, 1) // Own Asia 2 versus neighbor Asia 2 is a tie.
	s.Players[0].Played = []string{"545", "417"}
	s.Players[2].Played = []string{"530", "401"}
	expectFinal(t, s, "009", 1, 1) // Sea 2>1, predator 1<2, continents irrelevant.
	s.Players = s.Players[:1]
	if _, e := s.EvaluateFinalCard(0, "009"); e == nil {
		t.Fatal("solo relative objective should have been redrawn")
	}
}
func TestMarineFocusExcludesOnlyOwnBaseRowSupport(t *testing.T) {
	s := scoreFixture()
	s.Players[0].Played = []string{"407", "250", "545"}
	s.Players[0].Partners = []string{"asia"}
	s.Players[0].Universities = []string{"animal:sea_animal"}
	expectFinal(t, s, "014", 4, 2)
	s.Players[1].Supports = []ProjectSupport{{ID: "133", Row: "base", Tag: "sea_animal"}}
	expectFinal(t, s, "014", 4, 2)
	s.Players[0].Supports = []ProjectSupport{{ID: "133", Row: "published", Tag: "sea_animal"}}
	expectFinal(t, s, "014", 4, 2)
	s.Players[0].Supports = append(s.Players[0].Supports, ProjectSupport{ID: "133", Row: "base", Tag: "sea_animal"})
	expectFinal(t, s, "014", 1, 0)
	s.Players[0].Supports = []ProjectSupport{{ID: "106", Row: "base", Tag: "asia"}}
	expectFinal(t, s, "013", 1, 0)
}
func TestShapeIdentityAndParkPairs(t *testing.T) {
	s := scoreFixture()
	p := &s.Players[0]
	for i, k := range []string{"kiosk", "pavilion", "enclosure"} {
		p.Enclosures = append(p.Enclosures, Enclosure{ID: i, Kind: k, Cells: []Hex{{i * 3, 0}}})
	}
	for i := 0; i < 3; i++ {
		p.Enclosures = append(p.Enclosures, Enclosure{ID: 10 + i, Kind: "enclosure", Cells: Transform(Shapes()[2], i, true, Hex{i * 3, 3})})
	}
	expectFinal(t, s, "012", 2, 0)
	p.Enclosures = append(p.Enclosures, Enclosure{Kind: "kiosk", Cells: []Hex{{10, 10}}}, Enclosure{Kind: "pavilion", Cells: []Hex{{20, 20}}})
	expectFinal(t, s, "015", 2, 1) // Pairs need not be adjacent.
}
func TestPrintedPrerequisitesAndOtherFinalMetrics(t *testing.T) {
	s := scoreFixture()
	p := &s.Players[0]
	p.Played = []string{"407", "278"}
	expectFinal(t, s, "016", 5, 1) // 2 science + Sponsors II + Americas + reputation; terrain excluded.
	expectFinal(t, s, "010", 1, 1)
	expectFinal(t, s, "011", 3, 1)
	p.Reputation = 15
	expectFinal(t, s, "007", 15, 4)
	p.Supports = []ProjectSupport{{ID: "113"}, {ID: "113"}, {ID: "114"}, {ID: "115"}, {ID: "116"}}
	expectFinal(t, s, "005", 5, 4)
	p.Played = []string{"201", "202", "203", "204", "205"}
	expectFinal(t, s, "008", 5, 2)
	p.Played = []string{"404", "405", "410"}
	expectFinal(t, s, "002", 3, 1)
}
func TestBorderObjectiveRequiresCoveringRatherThanAdjacentBuilding(t *testing.T) {
	s := scoreFixture()
	p := &s.Players[0]
	// Interior construction cannot count as covering all border cells.
	p.Enclosures = []Enclosure{{Kind: "enclosure", Cells: []Hex{{1, 1}, {1, 2}, {1, 3}}}}
	r, e := s.EvaluateFinalCard(0, "004")
	if e != nil {
		t.Fatal(e)
	}
	if r.Checks["every_border_buildable_hex_covered"] {
		t.Fatal("adjacent was mistaken for covered")
	}
	p.Enclosures = nil
	for _, c := range boardFor(p) {
		if c.Terrain == "land" {
			p.Enclosures = append(p.Enclosures, Enclosure{Cells: []Hex{c.Hex}})
		}
	}
	r, e = s.EvaluateFinalCard(0, "004")
	if e != nil {
		t.Fatal(e)
	}
	if !r.Checks["every_border_buildable_hex_covered"] || !r.Checks["every_buildable_hex_covered"] {
		t.Fatal("covered map failed")
	}
	expectFinal(t, s, "006", 0, 0)
}
func TestUnknownMetricAndEditionFailClosed(t *testing.T) {
	s := scoreFixture()
	if _, e := s.metric(0, Metric{Type: "invented"}); e == nil {
		t.Fatal("unknown metric silently became zero")
	}
	if _, e := RulesDefinition("base", "545"); e == nil {
		t.Fatal("marine card accepted in base")
	}
}
