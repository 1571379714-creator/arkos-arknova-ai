package game

import (
	"encoding/json"
	"testing"
)

func plainBuilding(t *testing.T, s *State, kind string, size int) []Hex {
	t.Helper()
	p := &s.Players[0]
	for _, c := range boardFor(p) {
		for rot := 0; rot < 6; rot++ {
			for _, flip := range []bool{false, true} {
				cells := Transform(BuildingShape(kind, size), rot, flip, c.Hex)
				if ValidateBuild(p, cells, true) != nil {
					continue
				}
				plain := true
				for _, h := range cells {
					for _, b := range boardFor(p) {
						if b.Hex == h && b.Bonus != "" {
							plain = false
						}
					}
				}
				if kind == "kiosk" {
					for _, e := range p.Enclosures {
						if e.Kind == "kiosk" && hexDistance(e.Cells[0], cells[0]) < 3 {
							plain = false
						}
					}
				}
				if plain {
					return cells
				}
			}
		}
	}
	t.Fatal("no plain fixture placement", kind, size)
	return nil
}

func TestArcheologistCopiesUncoveredRewardWithoutCoveringOrRecursion(t *testing.T) {
	s := sponsorScene(t)
	s.Players[0].Played = []string{"221"}
	s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 3}}}}
	setAction(&s.Players[0], "build", 1, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "build", Cells: []Hex{{0, 4}}})
	s = chooseEffect(t, s, "archeologist")
	if contains(s.Resolution.Input.Cards, "0,4") {
		t.Fatal("newly covered bonus offered")
	}
	before, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Choice: "0,4"}); err == nil {
		t.Fatal("covered selection accepted")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("invalid choice mutated state")
	}
	// Another border bonus is a valid target but must not trigger 221 again.
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "8,-1"})
	s = resolveGains(t, s)
	if s.Phase != "exerciseComplete" || s.Players[0].Money != 23 || s.Players[0].Reputation != 2 || covered(&s.Players[0], Hex{8, -1}) {
		t.Fatal("copy changed coverage, recursed or omitted original reward")
	}
}
func TestArcheologistEachBorderTriggerMayChooseTheSameUncoveredBonus(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"221"}
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "after", Closed: true}
	// Two actual border bonus cells in one placement each produce one trigger.
	if err := s.placementRewards(p, []Hex{{0, 4}, {4, -2}}); err != nil {
		t.Fatal(err)
	}
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		s = chooseEffect(t, s, "archeologist")
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "4,0"})
		s = resolveGains(t, s)
	}
	s = resolveGains(t, s)
	if s.Players[0].Money != 40 || s.Players[0].X != 1 || s.Players[0].Reputation != 2 {
		t.Fatal("separate triggers consumed the uncovered target")
	}
}
func TestArcheologistNoTargetAndHollywoodAreNotInventedBonuses(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"221"}
	for _, c := range boardFor(p) {
		if c.Bonus != "" {
			p.Enclosures = append(p.Enclosures, Enclosure{Kind: "enclosure", Cells: []Hex{c.Hex}})
		}
	}
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "after", Closed: true}
	if err := s.executeEffect(s.Resolution.effect("221", "archeologist", 1, "")); err != nil {
		t.Fatal(err)
	}
	if s.Resolution.Input != nil {
		t.Fatal("empty choice blocks action")
	}
	p.MapID = "8"
	p.Enclosures = nil
	x := specialFor(p)
	for _, h := range x.Cells {
		s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "after", Closed: true}
		if err := s.placementRewards(p, []Hex{{h[0], h[1]}}); err != nil {
			t.Fatal(err)
		}
		for _, g := range s.Resolution.Groups {
			for _, e := range g {
				if e.Op == "archeologist" {
					t.Fatal("H treated as ordinary bonus")
				}
			}
		}
	}
}
func TestExcavationRewardsAreConsecutiveAcrossSaveAndCannotInterleave(t *testing.T) {
	s := sponsorScene(t)
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "after", Closed: true}
	if err := s.placementRewardsRepeated(&s.Players[0], []Hex{{4, 0}, {4, -2}}, 2); err != nil {
		t.Fatal(err)
	}
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	other := s.Resolution.Groups[0][1].ID
	s = chooseEffect(t, s, "repeat_map_bonus")
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Choice: other}); err == nil {
		t.Fatal("other bonus interrupted first pair")
	}
	s = chooseEffect(t, s, "gain")
	if s.Players[0].Money != 30 {
		t.Fatal("first money reward missing")
	}
	data, _ := json.Marshal(s)
	var restored State
	if err := json.Unmarshal(data, &restored); err != nil {
		t.Fatal(err)
	}
	s = &restored
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Choice: other}); err == nil {
		t.Fatal("save lost consecutive pair barrier")
	}
	s = chooseEffect(t, s, "gain")
	if s.Players[0].Money != 40 {
		t.Fatal("second reward missing")
	}
	s = chooseEffect(t, s, "repeat_map_bonus")
	s = resolveGains(t, s)
	if s.Phase != "exerciseComplete" || s.Players[0].X != 2 {
		t.Fatal("second pair/completion incorrect")
	}
}
func TestExcavationActualBuildingAndArcheologistCombination(t *testing.T) {
	s := sponsorScene(t, "271")
	s.Players[0].Actions[1].Upgraded = true
	cells := sponsorPlacement(t, s, "271")
	t.Log("271 legal fixture", cells)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"271"}, Cells: cells})
	if s.Players[0].Money != 20 || len(s.Players[0].Enclosures) != 1 {
		t.Fatal("paid for unique building")
	}
	for _, g := range s.Resolution.Groups {
		for _, e := range g {
			if e.Op != "repeat_map_bonus" {
				t.Fatal("ordinary bonus not wrapped", e.Op)
			}
		}
	}
	s = sponsorScene(t)
	s.Players[0].Played = []string{"221"}
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "after", Closed: true}
	if err := s.placementRewardsRepeated(&s.Players[0], []Hex{{4, 0}}, 2); err != nil {
		t.Fatal("unambiguous interior bonus blocked", err)
	}
	if err := s.placementRewardsRepeated(&s.Players[0], []Hex{{0, 4}}, 2); err != nil {
		t.Fatal("provisional border combination blocked", err)
	}
	count := 0
	for _, group := range s.Resolution.Groups {
		for _, effect := range group {
			if effect.Op == "archeologist" {
				count++
			}
		}
	}
	if count != 1 {
		t.Fatal("one physically covered border reward must trigger once", count)
	}
}
func TestEngineerBuildIExtraCostsMoneyNotStrengthAndSlidesOnlyAfterCopy(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"217"}
	setAction(p, "build", 2, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "build", Cells: []Hex{{0, 2}}})
	if s.Resolution.Input.Kind != "engineerCopy" || s.Resolution.Remaining != 1 || s.Players[0].Actions[1].Kind != "build" {
		t.Fatal("wrong extra window")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "enclosure:1", Cells: []Hex{{0, 3}}})
	if len(s.Players[0].Enclosures) != 2 || s.Players[0].Money != 16 || s.Turn != 1 || s.Players[0].Actions[0].Kind != "build" {
		t.Fatal("wrong copy cost or completion")
	}
}
func TestEngineerBuildIICopiesOneExactDefinitionFromWholeAction(t *testing.T) {
	s := sponsorScene(t)
	s.Players[0].Played = []string{"217"}
	setAction(&s.Players[0], "build", 4, true)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "build", Buildings: []Building{{Kind: "enclosure", Cells: plainBuilding(t, s, "enclosure", 1)}}})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Buildings: []Building{{Kind: "enclosure", Cells: plainBuilding(t, s, "enclosure", 2)}}})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Buildings: []Building{{Kind: "kiosk", Cells: plainBuilding(t, s, "kiosk", 1)}}})
	if len(s.Resolution.Input.Cards) != 3 || s.Resolution.Remaining != 0 {
		t.Fatal("copy should offer all three normal definitions")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "enclosure:2", Cells: plainBuilding(t, s, "enclosure", 2)})
	if s.Players[0].Money != 8 || len(s.Players[0].Enclosures) != 4 || s.Turn != 1 {
		t.Fatal("official strength4 example should cost12")
	}
}
func TestEngineerRejectsWrongSizeTypeAndPrepaymentWithoutMutation(t *testing.T) {
	s := sponsorScene(t)
	s.Players[0].Played = []string{"217"}
	setAction(&s.Players[0], "build", 2, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "build", Cells: []Hex{{0, 2}}})
	for _, c := range []Command{{Target: "enclosure:2", Cells: []Hex{{0, 3}, {1, 2}}}, {Target: "pavilion:1", Cells: []Hex{{0, 3}}}, {Target: "enclosure:1", Cells: []Hex{{0, 2}}}} {
		c.Kind = "choice"
		c.Player = 0
		before, _ := json.Marshal(s)
		if _, err := Apply(s, c); err == nil {
			t.Fatal("invalid copy accepted", c)
		}
		after, _ := json.Marshal(s)
		if string(before) != string(after) {
			t.Fatal("failed copy mutated state")
		}
	}
	s.Players[0].Money = 1
	// 0,4 offers reputation, but even a money reward could not fund admission.
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Target: "enclosure:1", Cells: []Hex{{0, 3}}}); err == nil {
		t.Fatal("copied without paying")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	if len(s.Players[0].Enclosures) != 1 || s.Players[0].Money != 1 {
		t.Fatal("skip charged copy")
	}
}
func TestEngineerDoesNotCopyFreeRewardOrSpecialEnclosure(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"217"}
	r := &Resolution{Player: 0, Action: "build", Phase: "main", Tasks: []string{"small_aquarium:2", "petting_zoo:3"}}
	if len(s.engineerOptions(p, r)) != 0 {
		t.Fatal("special enclosure copy offered")
	}
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "after"}
	if err := s.freeBuilding(p, Command{Target: "standard_1", Cells: []Hex{{0, 2}}}, []string{"standard_1"}); err != nil {
		t.Fatal(err)
	}
	if s.Resolution.Played != 0 || len(s.Resolution.Tasks) != 0 {
		t.Fatal("free reward recorded as normal Build placement")
	}
}
func TestGardenerEngineerAndMultiplierEachUseCorrectActionWindow(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"217", "276"}
	p.Multipliers = map[string]int{"build": 1}
	setAction(p, "build", 2, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "build", Buildings: []Building{{Kind: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)}}})
	s = sponsorPick(t, s, "276", "gain")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "pavilion:1", Cells: plainBuilding(t, s, "pavilion", 1)})
	if s.Players[0].X != 1 || s.Players[0].Appeal != 2 || s.Resolution.Input.Kind != "repeatAction" {
		t.Fatal("engineer counted as second action")
	}
	data, _ := json.Marshal(s)
	var restored State
	_ = json.Unmarshal(data, &restored)
	s = applyOK(t, &restored, Command{Kind: "choice", Player: 0})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Buildings: []Building{{Kind: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)}}})
	s = sponsorPick(t, s, "276", "gain")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "pavilion:1", Cells: plainBuilding(t, s, "pavilion", 1)})
	if s.Players[0].X != 2 || s.Players[0].Appeal != 4 || s.Players[0].Money != 12 || s.Turn != 1 {
		t.Fatal("repeat lost its own allowance or copied more than once")
	}
}
func TestGardenerOwnFreePavilionPrecedesDynamicCountAndXIsImmediate(t *testing.T) {
	s := sponsorScene(t, "276")
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"276"}})
	s = sponsorPick(t, s, "276", "optional_build")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "pavilion", Cells: []Hex{{0, 2}}})
	if s.Players[0].Appeal != 1 || s.Resolution.Groups[0][0].Sponsor.Resource != "x_tokens" {
		t.Fatal("pavilion or immediate X omitted")
	}
	s = sponsorPick(t, s, "276", "gain")
	s = sponsorPick(t, s, "276", "gain")
	if s.Players[0].Appeal != 2 || s.Players[0].X != 1 || s.Players[0].Money != 20 {
		t.Fatal("free pavilion should yield 2 total appeal and1X")
	}
}
func TestGardenerBreakSharesOneAllowanceButNestedExtraActionDoesNot(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"276"}
	s.Resolution = &Resolution{Player: 0, Action: "break", Phase: "break"}
	s.InBreak = true
	for _, h := range []Hex{{0, 2}, {0, 3}} {
		if err := s.freeBuilding(p, Command{Target: "pavilion", Cells: []Hex{h}}, []string{"pavilion"}); err != nil {
			t.Fatal(err)
		}
	}
	if len(s.Resolution.Groups) != 1 {
		t.Fatal("income placements got multiple X triggers")
	}
	outer := &Resolution{Player: 0, Action: "animals", Phase: "after", BuildingTriggers: map[string]bool{"0:276": true}}
	s.ResolutionStack = []*Resolution{outer}
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
	s.InBreak = false
	if err := s.queueBuildingTriggers(p, "pavilion"); err != nil || len(s.Resolution.Groups) != 1 {
		t.Fatal("extra action inherited parent's used limit", err)
	}
}
func TestAustraliaExpansionPreservesHousingAndRewardsOnlyNewHex(t *testing.T) {
	s := sponsorScene(t, "269")
	p := &s.Players[0]
	p.Played = []string{"405"}
	p.Appeal = 3
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 3}}, Animal: "405"}}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"269"}})
	s = sponsorPick(t, s, "269", "optional_expand_standard_enclosure")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Enclosures: []int{1}, Cells: []Hex{{0, 4}}})
	if len(s.Players[0].Enclosures[0].Cells) != 2 || s.Players[0].Enclosures[0].Animal != "405" || s.Players[0].Money != 20 {
		t.Fatal("expansion changed occupancy or cost")
	}
	s = resolveGains(t, s)
	if s.Players[0].Appeal != 5 || s.Players[0].Reputation != 2 {
		t.Fatal("new hex reward or occupied appeal incorrect")
	}
}
func TestAustraliaExpansionRejectsRelocationOverlapWrongShapeAndSpecial(t *testing.T) {
	s := sponsorScene(t)
	p := &s.Players[0]
	p.Played = []string{"269"}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 2}, {0, 3}}}, {ID: 2, Kind: "kiosk", Cells: []Hex{{1, 2}}}}
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "main"}
	s.input("expandEnclosure", "269", 1, nil)
	for _, c := range []Command{{Enclosures: []int{1}, Cells: []Hex{{0, 2}}}, {Enclosures: []int{1}, Cells: []Hex{{1, 2}}}, {Enclosures: []int{1}, Cells: []Hex{{7, 0}}}, {Enclosures: []int{2}, Cells: []Hex{{2, 1}}}} {
		c.Kind = "choice"
		c.Player = 0
		before, _ := json.Marshal(s)
		if _, err := Apply(s, c); err == nil {
			t.Fatal("invalid expansion accepted", c)
		}
		after, _ := json.Marshal(s)
		if string(before) != string(after) {
			t.Fatal("rejected expansion mutated footprint")
		}
	}
}
