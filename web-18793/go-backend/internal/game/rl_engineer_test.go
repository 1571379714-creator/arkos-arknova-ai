//go:build rlbridge

package game

import (
	"encoding/json"
	"sort"
	"strconv"
	"testing"
)

func rlCellKey(cells []Hex) string {
	c := append([]Hex{}, cells...)
	sort.Slice(c, func(i, j int) bool {
		if c[i].Q != c[j].Q {
			return c[i].Q < c[j].Q
		}
		return c[i].R < c[j].R
	})
	b, _ := json.Marshal(c)
	return string(b)
}

func TestRLEngineerFullGeometryMatchesIndependentRuleDomain(t *testing.T) {
	for _, up := range []bool{false, true} {
		for size := 1; size <= 5; size++ {
			s := sponsorScene(t)
			s.Ruleset = "base"
			s.Options.ActionCards = "base"
			p := &s.Players[0]
			p.MapID = "0"
			p.Played = []string{"217"}
			p.Money = 60
			setAction(p, "build", size, up)
			cells := plainBuilding(t, s, "enclosure", size)
			s = applyOK(t, s, Command{Kind: "action", Action: "build", Buildings: []Building{{Kind: "enclosure", Cells: cells}}})
			// Upgraded build keeps its remaining window until explicitly finished.
			if s.Pending[0].Kind == "buildNext" {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
			}
			if s.Resolution.Input == nil || s.Resolution.Input.Kind != "engineerCopy" {
				t.Fatal("fixture missing Engineer", size, up)
			}
			target := "enclosure:" + strconv.Itoa(size)
			expected := map[string]bool{}
			// Independent finite domain: all map anchors, six rotations, both mirrors;
			// no use of the candidate generator or its placement validator.
			for _, cell := range boardFor(&s.Players[0]) {
				for rot := 0; rot < 6; rot++ {
					for _, flip := range []bool{false, true} {
						placement := Transform(BuildingShape("enclosure", size), rot, flip, cell.Hex)
						c := Command{Kind: "choice", Player: 0, Target: target, Cells: placement, ConfirmTurn: true}
						if _, e := Apply(s, c); e == nil {
							expected[rlCellKey(placement)] = true
						}
					}
				}
			}
			d, e := RLObserve(s)
			if e != nil {
				t.Fatal(e)
			}
			actual := map[string]bool{}
			skip := false
			for _, c := range d.Candidates {
				if _, e := Apply(s, c); e != nil {
					t.Fatal(e)
				}
				if c.Choice == "skip" {
					skip = true
				}
				if c.Target == target {
					actual[rlCellKey(c.Cells)] = true
				}
			}
			if !skip || len(expected) == 0 || len(actual) != len(expected) {
				t.Fatalf("size%d/up%v expected%d actual%d skip%v", size, up, len(expected), len(actual), skip)
			}
			for key := range expected {
				if !actual[key] {
					t.Fatal("legal copy omitted", size, up, key)
				}
			}
		}
	}
}

func TestRLEngineerSmallBuildingsPaymentBoundary(t *testing.T) {
	for _, kind := range []string{"kiosk", "pavilion"} {
		for _, money := range []int{1, 2} {
			s := actionFixture(t)
			s.Ruleset, s.Options.ActionCards = "base", "base"
			p := &s.Players[0]
			p.MapID, p.Money, p.Played = "0", money, []string{"217"}
			p.Enclosures = nil
			key := kind + ":1"
			s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "after", Closed: true, EngineerOffered: true,
				Input: &EffectInput{Kind: "engineerCopy", Source: "217", Cards: []string{key}}}
			s.Pending = []Choice{{Kind: "effectInput", Player: 0}}
			expected := map[string]bool{}
			for _, cell := range boardFor(p) {
				c := Command{Kind: "choice", Player: 0, Target: key, Cells: []Hex{cell.Hex}, ConfirmTurn: true}
				if _, err := Apply(s, c); err == nil {
					expected[rlCellKey(c.Cells)] = true
				}
			}
			d, err := RLObserve(s)
			if err != nil {
				t.Fatal(err)
			}
			actual := map[string]bool{}
			skip := false
			for _, c := range d.Candidates {
				if _, err := Apply(s, c); err != nil {
					t.Fatal(err)
				}
				if c.Choice == "skip" {
					skip = true
				}
				if c.Target == key {
					actual[rlCellKey(c.Cells)] = true
				}
			}
			if !skip || len(expected) != len(actual) {
				t.Fatalf("%s money%d expected%d actual%d", kind, money, len(expected), len(actual))
			}
			for key := range expected {
				if !actual[key] {
					t.Fatal("legal placement omitted", key)
				}
			}
			if money == 1 && len(actual) > 0 || money == 2 && len(actual) == 0 {
				t.Fatal("payment boundary not exercised", kind, money)
			}
		}
	}
}
