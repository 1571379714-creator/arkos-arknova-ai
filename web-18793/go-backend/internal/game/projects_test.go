package game

import "testing"

func TestProjectConditionsUseOriginalMetricAndEdition(t *testing.T) {
	s := scoreFixture()
	p := &s.Players[0]
	p.Hand = []string{"131", "124", "128", "132", "134"}
	p.Played = []string{"401"}
	plan, e := s.CheckSupport(0, "131", 2, "")
	if e != nil || !plan.Publish || plan.Reward.Conservation != 2 {
		t.Fatal("Marine 131 right slot needs one large animal", plan, e)
	}
	s.Ruleset = "base"
	if _, e = s.CheckSupport(0, "131", 2, ""); e == nil {
		t.Fatal("base 131 needs two large animals")
	}
	p.Played = []string{"401", "407"}
	if _, e = s.CheckSupport(0, "131", 2, ""); e != nil {
		t.Fatal(e)
	}
	if _, e = s.CheckSupport(0, "124", 2, ""); e == nil {
		t.Fatal("breeding needs a matching partner")
	}
	p.Partners = []string{"africa"}
	if _, e = s.CheckSupport(0, "124", 2, ""); e != nil {
		t.Fatal(e)
	}
	if _, e = s.CheckSupport(0, "128", 2, ""); e != nil {
		t.Fatal("407 has two printed water requirements", e)
	}
	p.Universities = []string{"science"}
	if _, e = s.CheckSupport(0, "132", 2, ""); e != nil {
		t.Fatal("university contributes science", e)
	}
	s.Ruleset = "marine"
	p.Played = []string{"401"}
	plan, e = s.CheckSupport(0, "134", 0, "")
	if e != nil || plan.Metric != 2 {
		t.Fatal("one cheetah is two predator icons", plan, e)
	}
}
func TestProjectSlotsAndRepeatedReleaseException(t *testing.T) {
	s := scoreFixture()
	p := &s.Players[0]
	p.Hand = []string{"113"}
	p.Played = []string{"417"}
	p.Supports = []ProjectSupport{{ID: "113", Tier: 0}}
	p.Claimed = []string{"113"}
	if _, e := s.CheckSupport(0, "113", 0, "417"); e == nil {
		t.Fatal("normal repeat support accepted")
	}
	p.Played = append(p.Played, "224")
	if _, e := s.CheckSupport(0, "113", 0, "417"); e != nil {
		t.Fatal("224 allows release support again", e)
	}
	if _, e := s.CheckSupport(0, "113", 1, "417"); e == nil {
		t.Fatal("size-4 animal cannot use exact size-3 slot")
	}
	s.Projects = []Project{{ID: "113", Row: "published", Occupied: []int{-2, -1, 1}}}
	if _, e := s.CheckSupport(0, "113", 0, "417"); e == nil {
		t.Fatal("blocked slot accepted")
	}
}
func TestReleaseFreesSmallestOccupiedNotOriginalEnclosure(t *testing.T) {
	s := scoreFixture()
	p := &s.Players[0]
	p.Played = []string{"417", "401"}
	p.Appeal = 20
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: Shapes()[5], Animal: "417"}, {ID: 2, Kind: "enclosure", Cells: Shapes()[4], Animal: "401"}}
	if e := s.releaseAnimal(p, "417", 0); e != nil {
		t.Fatal(e)
	}
	if p.Enclosures[0].Animal == "" || p.Enclosures[1].Animal != "" || p.Appeal != 16 || contains(p.Played, "417") {
		t.Fatal("release must lose only printed 4 appeal and free smallest size-4", p)
	}
}
func TestPublishingDisplacesOnlyHandProjectAndPreservesHistory(t *testing.T) {
	s := scoreFixture()
	s.Players = s.Players[:2]
	p := &s.Players[0]
	p.Hand = []string{"132"}
	p.Supports = []ProjectSupport{{ID: "128", Row: "published", Tier: 1}}
	p.Universities = []string{"science"}
	s.Projects = []Project{{ID: "101", Row: "base", Occupied: []int{-2, -1, -1}}, {ID: "129", Row: "published", Occupied: []int{-1, -1, -1}}, {ID: "128", Row: "published", Occupied: []int{-1, 0, -1}}}
	plan, e := s.CheckSupport(0, "132", 2, "")
	if e != nil {
		t.Fatal(e)
	}
	if e = s.publishProject(p, plan); e != nil {
		t.Fatal(e)
	}
	if s.Projects[0].ID != "132" || len(s.Projects) != 3 || !contains(s.Discard, "128") || s.Projects[1].ID != "101" {
		t.Fatal("wrong project row displacement", s.Projects)
	}
	if n, e := s.metric(0, Metric{Type: "supported_projects"}); e != nil || n != 1 {
		t.Fatal("displaced project lost scoring history")
	}
}
