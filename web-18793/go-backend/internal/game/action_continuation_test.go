package game

import (
	"reflect"
	"testing"
)

func TestExtraActionWaitsForOuterActionAndDelaysTurnEnd(t *testing.T) {
	s := mapped(t, "3")
	p := &s.Players[0]
	p.Actions = []ActionCard{{Kind: "cards"}, {Kind: "build"}, {Kind: "animals"}, {Kind: "sponsors"}, {Kind: "association"}}
	s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "main", Played: 1, Closed: true, After: []RuntimeEffect{{ID: "1", Op: "extra_action", Source: "银湖"}, {ID: "2", Op: "clever", Source: "其他行动后效果"}}}
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	if p.Actions[0].Kind != "association" || s.Turn != 0 {
		t.Fatal("parent didn't slide before extra action")
	}
	var err error
	s, err = Apply(s, Command{Kind: "choice", Player: 0, Choice: "1"})
	if err != nil {
		t.Fatal(err)
	}
	s, err = Apply(s, Command{Kind: "choice", Player: 0, Action: "build", Mode: "x"})
	if err != nil {
		t.Fatal(err)
	}
	p = &s.Players[0]
	if p.X != 1 || s.Turn != 0 || s.Active != 0 || s.Resolution == nil || len(s.ResolutionStack) != 0 || p.Actions[0].Kind != "build" {
		t.Fatal("extra action ended the turn or lost outer continuation")
	}
	s, err = Apply(s, Command{Kind: "choice", Player: 0, Choice: "2"})
	if err != nil {
		t.Fatal(err)
	}
	s, err = Apply(s, Command{Kind: "choice", Player: 0, Target: "cards"})
	if err != nil {
		t.Fatal(err)
	}
	if s.Turn != 1 || s.Active != 1 || s.Resolution != nil || s.Players[0].Actions[0].Kind != "cards" {
		t.Fatal("parent action did not finish exactly once")
	}
}

func TestHarborWorksBeforeDuringAndAfterButOnlyOncePerTurn(t *testing.T) {
	base := mapped(t, "4")
	p := &base.Players[0]
	p.Enclosures = []Enclosure{{ID: 1, Kind: "kiosk", Cells: []Hex{{0, 5}}}}
	p.Hand = []string{"401", "417"}
	if !base.Project(0).Players[0].HarborAvailable || base.Project(1).Players[0].HarborAvailable {
		t.Fatal("harbor control offered to wrong seat")
	}
	s, err := Apply(base, Command{Kind: "harbor", Player: 0, Cards: []string{"401"}})
	if err != nil {
		t.Fatal(err)
	}
	if s.Players[0].Money != 28 || s.Turn != 0 || base.Players[0].Money != 25 {
		t.Fatal("harbor changed action or input")
	}
	if s.Project(0).Players[0].HarborAvailable {
		t.Fatal("used harbor still offered")
	}
	if _, err = Apply(s, Command{Kind: "harbor", Player: 0, Cards: []string{"417"}}); err == nil {
		t.Fatal("harbor repeated in same turn")
	}
	s, err = Apply(base, Command{Kind: "action", Player: 0, Action: "build", Mode: "x"})
	if err != nil {
		t.Fatal(err)
	}
	if s.Resolution == nil || s.Resolution.Input.Kind != "harborAfter" || s.Turn != 0 || s.Active != 0 {
		t.Fatal("no after-action harbor window")
	}
	s, err = Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"417"}})
	if err != nil {
		t.Fatal(err)
	}
	if s.Players[0].Money != 28 || s.Players[0].X != 1 || s.Turn != 1 || s.Active != 1 {
		t.Fatal("harbor after action resolved incorrectly")
	}
}

func TestCardDrawDiscardContinuationSlidesOnlyAfterDiscard(t *testing.T) {
	s := mapped(t, "0")
	p := &s.Players[0]
	p.Actions = []ActionCard{{Kind: "build"}, {Kind: "animals"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors"}}
	before := append([]ActionCard{}, p.Actions...)
	s, err := Apply(s, Command{Kind: "action", Player: 0, Action: "cards"})
	if err != nil {
		t.Fatal(err)
	}
	if s.Resolution == nil || s.Pending[0].Kind != "discard" || !reflect.DeepEqual(before, s.Players[0].Actions) || s.Turn != 0 {
		t.Fatal("card action slid before its mandatory discard")
	}
	s, err = Apply(s, Command{Kind: "choice", Player: 0, Cards: s.Players[0].Hand[:1]})
	if err != nil {
		t.Fatal(err)
	}
	if s.Players[0].Actions[0].Kind != "cards" || s.Turn != 1 {
		t.Fatal("draw action didn't complete")
	}
}
