package game

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestCardPlayabilityAnimalPaymentHousingAndPrivacy(t *testing.T) {
	s := marineAnimalsScene(t, 0, 2, false, "405")
	s.Players[0].Money = 60
	s.Players[1].Hand = []string{"202"}
	s.Deck = []string{"203"}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
	before, _ := json.Marshal(s)
	v := s.Project(0).CardPlayability
	if !v["405"].Playable || v["405"].Context != "animals" {
		t.Fatal("legal animal disabled", v["405"])
	}
	if _, ok := v["202"]; ok {
		t.Fatal("opponent hand exposed")
	}
	if _, ok := v["203"]; ok {
		t.Fatal("deck exposed")
	}
	if len(s.Project(1).CardPlayability) != 0 {
		t.Fatal("non-active viewer received private playability")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("projection mutated state")
	}
	s.Players[0].Money = 0
	if v = s.Project(0).CardPlayability; v["405"].Playable || !strings.Contains(strings.Join(v["405"].Reasons, ""), "钱币不足") {
		t.Fatal("unaffordable animal enabled", v["405"])
	}
	s.Players[0].Money = 60
	s.Players[0].Enclosures = nil
	if s.Project(0).CardPlayability["405"].Playable {
		t.Fatal("homeless animal enabled")
	}
}

func TestCardPlayabilityOptionalWaiversRemainSelectable(t *testing.T) {
	for _, optional := range []string{"marine", "camouflage", "tile"} {
		t.Run(optional, func(t *testing.T) {
			s := marineAnimalsScene(t, 0, 5, false, "420")
			s = applyOK(t, s, Command{Kind: "action", Action: "animals"})
			if s.Project(0).CardPlayability["420"].Playable {
				t.Fatal("missing prerequisite enabled")
			}
			switch optional {
			case "marine":
				s.Resolution.Variant = 1
			case "camouflage":
				s.Players[0].Camouflages = []string{"other-animal"}
			case "tile":
				s.Players[0].BonusTiles = []string{"ignore_animal_requirements_3"}
			}
			if v := s.Project(0).CardPlayability["420"]; !v.Playable {
				t.Fatal("optional waiver disabled", v)
			}
		})
	}
}

func TestCardPlayabilitySpecialHousingReusesAllocationRules(t *testing.T) {
	s := marineSpaceFixture(t)
	p := &s.Players[0]
	p.Played = nil
	d, _ := s.definition("552")
	before, _ := json.Marshal(s)
	if !s.animalHasHousing(p, d) {
		t.Fatal("split aquarium housing disabled")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("housing preview changed space counters")
	}
	p.Enclosures[1].Spaces["536"] = 5
	if s.animalHasHousing(p, d) {
		t.Fatal("insufficient split capacity enabled")
	}
	s = sponsorScene(t, "486")
	p = &s.Players[0]
	p.Enclosures = []Enclosure{{ID: 1, Kind: "reptile_house", Cells: []Hex{{0, 4}, {0, 3}, {1, 3}, {1, 4}, {2, 3}}, Spaces: map[string]int{"old": 5}}}
	d, _ = s.definition("486")
	if !s.animalHasHousing(p, d) {
		t.Fatal("zero capacity animal disabled in full legal habitat")
	}
}

func TestCardPlayabilityResearcherAndMandatorySponsorPlacement(t *testing.T) {
	s := sponsorScene(t, "486")
	p := &s.Players[0]
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 2}}}}
	d, _ := s.definition("486")
	if s.animalHasHousing(p, d) {
		t.Fatal("unmet rock adjacency enabled")
	}
	p.Played = []string{"219"}
	if !s.animalHasHousing(p, d) {
		t.Fatal("researcher terrain waiver disabled")
	}
	p.Played = nil
	p.Actions[1].Upgraded = true
	d, _ = s.definition("245")
	if !s.sponsorHasPlacement(p, d) {
		t.Fatal("legal unique building disabled")
	}
	cells := []Hex{}
	for _, cell := range boardFor(p) {
		cells = append(cells, cell.Hex)
	}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: cells}}
	if s.sponsorHasPlacement(p, d) {
		t.Fatal("unique building enabled on full board")
	}
}

func TestCardPlayabilitySponsorOptionalDiscountAndPaidWindow(t *testing.T) {
	s := sponsorScene(t, "223", "202")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	d, _ := s.definition("223")
	s.Resolution.Remaining = effectiveSponsorLevel(&s.Players[0], d) - 2
	if s.Project(0).CardPlayability["223"].Playable {
		t.Fatal("over-budget sponsor enabled")
	}
	s.Resolution.Variant = 3
	s.Resolution.SponsorDiscountAvailable = true
	s.Resolution.SponsorWindow = ""
	if v := s.Project(0).CardPlayability["223"]; !v.Playable {
		t.Fatal("optional sponsor discount with empty SponsorWindow disabled", v)
	}
	s.Resolution.SponsorWindow = "main"
	if v := s.Project(0).CardPlayability["223"]; !v.Playable {
		t.Fatal("optional sponsor discount disabled", v)
	}
	if s.Project(0).CardPlayability["202"].Playable {
		t.Fatal("missing sponsor condition enabled")
	}
	s.Resolution.Input = &EffectInput{Kind: "marketing", Source: "marketing"}
	s.Resolution.Remaining = 0
	s.Players[0].Money = 30
	if v := s.Project(0).CardPlayability["223"]; !v.Playable || v.Context != "marketing" {
		t.Fatal("paid sponsor incorrectly used action budget", v)
	}
	s.Players[0].Money = 0
	if s.Project(0).CardPlayability["223"].Playable {
		t.Fatal("unaffordable paid sponsor enabled")
	}
}

func TestCardPlayabilityRootAndUnrelatedSelections(t *testing.T) {
	s := marineAnimalsScene(t, 0, 2, false, "405")
	s.Players[0].Money = 60
	if v := s.Project(0).CardPlayability["405"]; !v.Playable || v.Context != "root" {
		t.Fatal("idle projection invalid", v)
	}
	s.Pending = []Choice{{Player: 0, Kind: "discard", Count: 1}}
	if len(s.Project(0).CardPlayability) != 0 {
		t.Fatal("playability applied to discard selection")
	}
	s.Pending = nil
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Input: &EffectInput{Kind: "animalPouch"}}
	if len(s.Project(0).CardPlayability) != 0 {
		t.Fatal("playability applied to pouch selection")
	}
	s = smallProgramHand(t, smallProgramScene(t))
	if v := s.Project(0).CardPlayability["419"]; !v.Playable || v.Context != "wazaSmallAnimal" {
		t.Fatal("WAZA extra opportunity disabled", v)
	}
}
