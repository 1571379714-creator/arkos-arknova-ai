package game

import (
	"strings"
	"testing"
)

func TestDrawingBoardRegionsTransitionAndRewardTypes(t *testing.T) {
	for _, tt := range []struct {
		id, op, resource string
		amount           int
	}{{"north", "gain", "money", 3}, {"east", "gain", "appeal", 2}, {"south", "gain", "reputation", 1}, {"west", "hunter", "", 4}} {
		s := mapped(t, "13")
		p := &s.Players[0]
		var region MapRegion
		for _, v := range specialFor(p).Regions {
			if v.ID == tt.id {
				region = v
			}
		}
		if len(region.Cells) != 10 {
			t.Fatal("region geometry missing")
		}
		for _, h := range region.Cells[:9] {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: []Hex{{h[0], h[1]}}})
		}
		s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
		h := region.Cells[9]
		last := Hex{h[0], h[1]}
		if allCovered(p, region.Cells) {
			t.Fatal("incomplete region considered covered")
		}
		p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: []Hex{last}})
		if err := s.placementRewards(p, []Hex{last}); err != nil {
			t.Fatal(err)
		}
		n := 0
		for _, g := range s.Resolution.Groups {
			for _, e := range g {
				if strings.HasPrefix(e.Source, "分区建成") {
					n++
					if e.Op != tt.op || e.Resource != tt.resource || e.Amount != tt.amount {
						t.Fatalf("%s incorrect reward %+v", tt.id, e)
					}
				}
			}
		}
		if n != 1 {
			t.Fatalf("%s region triggered %d times", tt.id, n)
		}
		s.Resolution.Groups = nil
		if err := s.placementRewards(p, []Hex{{4, 0}}); err != nil {
			t.Fatal(err)
		}
		for _, g := range s.Resolution.Groups {
			for _, e := range g {
				if strings.HasPrefix(e.Source, "分区建成") {
					t.Fatal("already complete region rewarded unrelated construction")
				}
			}
		}
		id := p.Enclosures[len(p.Enclosures)-1].ID
		if _, err := s.mapInput(Command{Enclosures: []int{id}}, &EffectInput{Kind: "sawing"}); err != nil {
			t.Fatal(err)
		}
		if allCovered(p, region.Cells) {
			t.Fatal("demolition left completed region")
		}
		p.Enclosures = append(p.Enclosures, Enclosure{ID: id, Kind: "enclosure", Cells: []Hex{last}})
		s.Resolution.Groups = nil
		if err := s.placementRewards(p, []Hex{last}); err != nil {
			t.Fatal(err)
		}
		n = 0
		for _, g := range s.Resolution.Groups {
			for _, e := range g {
				if strings.HasPrefix(e.Source, "分区建成") {
					n++
				}
			}
		}
		if n != 1 {
			t.Fatal("recompletion did not reward again")
		}
	}
}

func TestDrawingBoardSawingAndCurrentRegionIncome(t *testing.T) {
	s := mapped(t, "13")
	p := &s.Players[0]
	s.Resolution = &Resolution{Player: 0, Action: "break", Phase: "break"}
	start := p.Money
	if _, err := s.mapInput(Command{Enclosures: []int{1}}, &EffectInput{Kind: "sawing"}); err != nil {
		t.Fatal("initial central enclosure is eligible", err)
	}
	if len(p.Enclosures) != 0 || p.Money != start+4 {
		t.Fatal("wrong removed tile/refund")
	}
	var north MapRegion
	for _, v := range specialFor(p).Regions {
		if v.ID == "north" {
			north = v
		}
	}
	for _, h := range north.Cells {
		p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: []Hex{{h[0], h[1]}}})
	}
	if err := s.executeEffect(RuntimeEffect{Source: "分区收入", Op: "region_income", Tag: "north"}); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups) != 1 || len(s.Resolution.Groups[0]) != 1 {
		t.Fatal("completed region omitted")
	}
	e := s.Resolution.Groups[0][0]
	s.Resolution.Groups = nil
	if err := s.executeEffect(e); err != nil {
		t.Fatal(err)
	}
	if p.Money != start+7 {
		t.Fatal("north income incorrect")
	}
	if _, err := s.mapInput(Command{Enclosures: []int{1}}, &EffectInput{Kind: "sawing"}); err != nil {
		t.Fatal(err)
	}
	if err := s.executeEffect(RuntimeEffect{Source: "分区收入", Op: "region_income", Tag: "north"}); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups) != 0 {
		t.Fatal("uncovered region retained income")
	}
	p.Enclosures[0].Animal = "417"
	if _, err := s.mapInput(Command{Enclosures: []int{p.Enclosures[0].ID}}, &EffectInput{Kind: "sawing"}); err == nil {
		t.Fatal("removed occupied enclosure")
	}
	p.Enclosures[0].Animal = ""
	p.Enclosures[0].Kind = "small_aquarium"
	if _, err := s.mapInput(Command{Enclosures: []int{p.Enclosures[0].ID}}, &EffectInput{Kind: "sawing"}); err == nil {
		t.Fatal("removed special enclosure")
	}
	if len(mapFor(p).FullCoverage.Effects) != 0 {
		t.Fatal("drawing board must not award standard full-map appeal")
	}
}

func TestCavesStorageLimitAndBreakHandLimit(t *testing.T) {
	s := mapped(t, "11")
	p := &s.Players[0]
	p.Stored = []string{"401", "405", "417"}
	p.Hand = []string{"407", "402", "403", "404"}
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
	if err := s.executeEffect(RuntimeEffect{Op: "store_card"}); err != nil {
		t.Fatal(err)
	}
	if len(s.Pending) > 0 {
		t.Fatal("full caves offered nonexistent slot")
	}
	s.InBreak = true
	s.Pending = []Choice{{0, "discard", 1, "休息"}}
	s.Resolution = nil
	s.Active = 1
	n, err := Apply(s, Command{Kind: "returnStored", Player: 0, Cards: []string{"401"}})
	if err != nil {
		t.Fatal(err)
	}
	if n.Pending[0].Count != 2 || n.Active != 1 || len(n.Players[0].Stored) != 2 {
		t.Fatal("return during break failed to update hand limit")
	}
}
