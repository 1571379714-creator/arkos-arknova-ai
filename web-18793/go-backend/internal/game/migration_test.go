package game

import (
	"encoding/json"
	"testing"
)

func marineSpaceFixture(t *testing.T) *State {
	t.Helper()
	s := actionFixture(t)
	s.Ruleset = "marine"
	s.Players[0].Hand = nil
	s.Players[0].Played = []string{"552"}
	s.Players[0].Appeal = 20
	s.Players[0].Enclosures = []Enclosure{
		{ID: 1, Kind: "small_aquarium", Cells: Shapes()[2], Spaces: map[string]int{"530": 1}},
		{ID: 2, Kind: "large_aquarium", Cells: Shapes()[5], Spaces: map[string]int{"536": 3}},
		{ID: 3, Kind: "enclosure", Cells: Shapes()[4], Animal: "417"},
	}
	return s
}

func TestReleaseUsesInterchangeableSpecialCountersAndExplicitSplit(t *testing.T) {
	s := marineSpaceFixture(t)
	p := &s.Players[0]
	if err := s.releaseAnimalWithAllocation(p, "552", 0, map[int]int{1: 1, 2: 1}); err != nil {
		t.Fatal(err)
	}
	if enclosureLoad(p.Enclosures[0]) != 0 || enclosureLoad(p.Enclosures[1]) != 2 || p.Enclosures[2].Animal != "417" || p.Appeal != 14 {
		t.Fatalf("release must remove two special counters and only six printed appeal: %+v", p)
	}
	if contains(p.Played, "552") || !contains(s.Discard, "552") {
		t.Fatal("released animal remains in zoo")
	}
}

func TestMigrationFreesExistingSpecialBeforeOrdinaryAndDoesNotReplayCard(t *testing.T) {
	s := marineSpaceFixture(t)
	p := &s.Players[0]
	p.Enclosures = append(p.Enclosures, Enclosure{ID: 4, Kind: "reptile_house", Cells: Shapes()[5]})
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main", MigrationDestination: 4, Input: &EffectInput{Kind: "migration"}}
	s.Pending = nil
	s.input("migration", "新建特殊饲养区", 4, nil)
	before, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"552"}, Enclosures: []int{3}}); err == nil {
		t.Fatal("ordinary enclosure freed despite enough special capacity")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("rejected migration changed state")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"552"}, SourceAllocation: map[int]int{2: 2}})
	p = &s.Players[0]
	if enclosureLoad(p.Enclosures[1]) != 1 || enclosureLoad(p.Enclosures[3]) != 2 || p.Enclosures[2].Animal != "417" || p.Appeal != 20 || len(p.Hand) != 0 {
		t.Fatal("migration must move counters without replaying printed appeal or Scuba Dive")
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"552"}, SourceAllocation: map[int]int{1: 1, 2: 1}}); err == nil {
		t.Fatal("same animal migrated twice into one newly built enclosure")
	}
}

func TestSpecialAccountingLabelCannotOverwriteExistingCounter(t *testing.T) {
	s := marineSpaceFixture(t)
	p := &s.Players[0]
	p.Enclosures[1].Spaces = map[string]int{"530": 2}
	d, err := s.definition("530")
	if err != nil {
		t.Fatal(err)
	}
	if err = s.accommodate(p, d, Command{Allocation: map[int]int{2: 1}}); err != nil {
		t.Fatal(err)
	}
	if enclosureLoad(p.Enclosures[1]) != 3 {
		t.Fatal("a replayed identity overwrote anonymous occupied counters")
	}
}

func TestAssociationReleasePassesSourceAllocationAndRejectsMalformedRelease(t *testing.T) {
	s := marineSpaceFixture(t)
	p := &s.Players[0]
	p.Hand = []string{"121"}
	setAction(p, "association", 5, false)
	c := Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "project", Target: "121", Tier: 1, Animal: "552"}}, SourceAllocation: map[int]int{1: 1, 2: 1}}
	bad := c
	bad.SourceAllocation = map[int]int{1: 2}
	if _, err := Apply(s, bad); err == nil {
		t.Fatal("release removed more counters than a source aquarium held")
	}
	bad = c
	bad.Enclosures = []int{3, 3}
	if _, err := Apply(s, bad); err == nil {
		t.Fatal("extra enclosure selection silently ignored")
	}
	s = applyOK(t, s, c)
	p = &s.Players[0]
	if enclosureLoad(p.Enclosures[0]) != 0 || enclosureLoad(p.Enclosures[1]) != 2 || contains(p.Played, "552") || p.Appeal != 14 {
		t.Fatal("association did not route explicit source selection to release")
	}
}
