package game

import (
	"encoding/json"
	"testing"
)

func geographicalScene(t *testing.T) *State {
	s := sponsorScene(t, "405")
	s.Ruleset = "base"
	p := &s.Players[0]
	p.MapID = "9"
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{1, 4}}}}
	setAction(p, "animals", 2, false)
	return s
}
func TestGeographicalLastMarkerRewardAndCleverWaitForSlide(t *testing.T) {
	s := geographicalScene(t)
	s.Players[0].ClaimedContinents = []string{"americas", "europe", "asia", "australia"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"405"}, Enclosures: []int{1}})
	s = chooseEffect(t, s, "continent_marker")
	data, _ := json.Marshal(s)
	var restored State
	if err := json.Unmarshal(data, &restored); err != nil {
		t.Fatal(err)
	}
	s = &restored
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "africa", Choice: "appeal_2"})
	s = resolveGains(t, s)
	if s.Players[0].Money != 12 || s.Players[0].Appeal != 5 || s.Players[0].Conservation != 1 || len(s.Players[0].ClaimedContinents) != 5 {
		t.Fatal("last marker result")
	}
	s = chooseEffect(t, s, "clever")
	if s.Resolution.Input.Kind != "clever" || s.Players[0].Actions[0].Kind != "animals" {
		t.Fatal("fox clever before slide")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	if s.Phase != "exerciseComplete" {
		t.Fatal("no completion")
	}
}
func TestGeographicalOnlyActualMatchingAccommodationTriggers(t *testing.T) {
	s := geographicalScene(t)
	p := &s.Players[0]
	d, _ := s.definition("405")
	for _, c := range []Command{{}, {Enclosures: []int{2}}, {Mode: "flock", Enclosures: []int{1}}} {
		s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main"}
		if err := s.queueContinentTriggers(p, d, c); err != nil {
			t.Fatal(err)
		}
		if len(s.Resolution.Groups) > 0 {
			t.Fatal("unused or flock housing got reward", c)
		}
	}
	p.Enclosures[0].Cells = []Hex{{0, 1}} // Americas, not Africa.
	if err := s.queueContinentTriggers(p, d, Command{Enclosures: []int{1}}); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups) > 0 {
		t.Fatal("wrong continent")
	}
	p.Enclosures[0].Cells = []Hex{{1, 4}, {0, 4}} // Only one matching hex is sufficient.
	p.Enclosures[0].Kind = "large_bird_aviary"
	if err := s.queueContinentTriggers(p, d, Command{Allocation: map[int]int{1: 0}}); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups) != 1 || len(s.Resolution.Groups[0]) != 1 {
		t.Fatal("special or zero-capacity placement ignored")
	}
}
func TestGeographicalSkipKeepsMarkerAndProjectMayRepeatRewardAcrossAreas(t *testing.T) {
	s := geographicalScene(t)
	p := &s.Players[0]
	s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "after", Closed: true}
	if err := s.offerContinentReward(p, "africa"); err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	if len(s.Players[0].ClaimedContinents) != 0 {
		t.Fatal("skip consumed marker")
	}
	s.Phase = "playing"
	s.Turn = 0
	s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "after", Closed: true}
	d := mapFor(&s.Players[0])
	fs := d.ProjectBonuses[3].Immediate
	if err := s.queueMapEffects("项目方块", fs); err != nil {
		t.Fatal(err)
	}
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	s = chooseEffect(t, s, "continent_marker")
	if len(s.Resolution.Input.Cards) != 5 {
		t.Fatal("project requires an animal")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "americas", Choice: "money_4"})
	s = resolveGains(t, s)
	s.Phase = "playing"
	s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "after", Closed: true}
	if err := s.offerContinentReward(&s.Players[0], ""); err != nil {
		t.Fatal(err)
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Target: "americas", Choice: "money_4"}); err == nil {
		t.Fatal("claimed marker reused")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "asia", Choice: "money_4"})
	s = resolveGains(t, s)
	if s.Players[0].Money != 28 || len(s.Players[0].ClaimedContinents) != 2 {
		t.Fatal("reward choice consumed after first area")
	}
}
func TestGeographicalCleverAndFreeBuildingUseExistingActionTiming(t *testing.T) {
	for _, reward := range []string{"clever_1", "free_kiosk_or_pavilion"} {
		s := geographicalScene(t)
		s.Resolution = &Resolution{Player: 0, Action: "animals", Power: 2, Phase: "main", Closed: true}
		if err := s.offerContinentReward(&s.Players[0], "africa"); err != nil {
			t.Fatal(err)
		}
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "africa", Choice: reward})
		if reward == "clever_1" {
			s = chooseEffect(t, s, "clever")
			if s.Resolution.Input.Kind != "clever" || s.Players[0].Actions[0].Kind != "animals" {
				t.Fatal("clever did not defer")
			}
		} else {
			s = chooseEffect(t, s, "free_build_choice")
			if s.Resolution.Input.Kind != "freeBuilding" || len(s.Resolution.Input.Cards) != 2 {
				t.Fatal("missing free building choices")
			}
			s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "pavilion", Cells: plainBuilding(t, s, "pavilion", 1)})
			if s.Players[0].Money != 20 || s.Players[0].Appeal != 1 {
				t.Fatal("free pavilion cost or appeal")
			}
		}
	}
}
func TestGeographicalMigrationFromStandardTriggersButFreesNoExtraIcons(t *testing.T) {
	s := geographicalScene(t)
	p := &s.Players[0]
	p.Hand = nil
	p.Played = []string{"477"}
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 1}}, Animal: "477"}, {ID: 2, Kind: "reptile_house", Cells: []Hex{{6, -1}, {7, -2}, {7, -1}, {8, -2}, {8, -1}}, Spaces: map[string]int{}}}
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main", MigrationDestination: 2}
	before, _ := s.Icons(0)
	if err := s.migrateAnimal(Command{Cards: []string{"477"}, Enclosures: []int{1}}); err != nil {
		t.Fatal(err)
	}
	if p.Enclosures[0].Animal != "" || len(s.Resolution.Groups) != 1 || s.Resolution.Groups[0][0].Tag != "asia" {
		t.Fatal("migration ignored continent")
	}
	after, _ := s.Icons(0)
	if before["asia"] != after["asia"] || len(p.Played) != 1 {
		t.Fatal("migration re-added card/icons")
	}
}
