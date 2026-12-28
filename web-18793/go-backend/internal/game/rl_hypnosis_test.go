//go:build rlbridge

package game

import "testing"

func TestRLHypnosisBorrowedBuildIIFaceHasSpecialBuildingParameters(t *testing.T) {
	s := hypnosisWindow(t, "build", 1, true)
	s.Ruleset = "base"
	s.Options.ActionCards = "base"
	p := &s.Players[0]
	p.MapID = "0"
	p.X = 4
	setAction(p, "build", 1, false)
	d, e := RLObserve(s)
	if e != nil {
		t.Fatal(e)
	}
	found := false
	for _, c := range d.Candidates {
		if c.Action == "build" && c.Boost == 4 && len(c.Buildings) == 1 && c.Buildings[0].Kind == "reptile_house" {
			if _, e := Apply(s, c); e != nil {
				t.Fatal(e)
			}
			found = true
		}
	}
	if !found {
		t.Fatal("actor's unupgraded card suppressed borrowed Build II")
	}
}

func TestRLHypnosisBorrowedAnimalsIIPreAdmissionWindow(t *testing.T) {
	s := hypnosisWindow(t, "animals", 3, true)
	s.Ruleset = "base"
	s.Options.ActionCards = "base"
	p := &s.Players[0]
	p.MapID = "0"
	p.Hand = []string{"401"}
	p.X = 2
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: Shapes()[5]}}
	setAction(p, "animals", 1, false)
	d, e := RLObserve(s)
	if e != nil {
		t.Fatal(e)
	}
	found := false
	for _, c := range d.Candidates {
		if c.Action == "animals" && c.Boost == 2 && len(c.Cards) == 0 {
			next, e := Apply(s, c)
			if e != nil {
				t.Fatal(e)
			}
			if next.Resolution.Input == nil || next.Resolution.Input.Kind != "animalReputation" {
				t.Fatal("borrowed face lost pre-admission timing")
			}
			found = true
		}
	}
	if !found {
		t.Fatal("borrowed Animals II + X crossing five omitted")
	}
}
