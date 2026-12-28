package game

import (
	"reflect"
	"testing"
)

func mapped(t *testing.T, id string) *State {
	t.Helper()
	s, err := NewConfigured([]string{"甲", "乙"}, 271, GameOptions{Maps: []string{id, "0"}})
	if err != nil {
		t.Fatal(err)
	}
	s.Phase = "playing"
	s.Pending = nil
	s.Players[0].Hand = nil
	return s
}

func TestEachOriginalMapDevelopmentRewards(t *testing.T) {
	for _, tt := range []struct {
		id                   string
		partner, uni, worker int
	}{{"0", 2, 2, 2}, {"1", 2, 1, 0}, {"2", 0, 2, 1}, {"3", 1, 2, 0}, {"4", 1, 1, 1}, {"6", 1, 0, 2}, {"7", 0, 1, 2}, {"8", 1, 1, 1}} {
		t.Run(tt.id, func(t *testing.T) {
			s := mapped(t, tt.id)
			p := &s.Players[0]
			p.Partners = []string{"africa", "asia", "europe", "americas"}
			if err := s.developmentReward(p, "partner"); err != nil {
				t.Fatal(err)
			}
			if p.Conservation != tt.partner {
				t.Fatalf("partner CP %d", p.Conservation)
			}
			p.Conservation = 0
			p.Universities = []string{"science", "hand", "reputation"}
			if err := s.developmentReward(p, "university"); err != nil {
				t.Fatal(err)
			}
			if p.Conservation != tt.uni {
				t.Fatalf("university CP %d", p.Conservation)
			}
			p.Conservation = 0
			p.Workers = 3
			s.gain(p, "worker", 1)
			if p.Conservation != tt.worker {
				t.Fatalf("worker CP %d", p.Conservation)
			}
		})
	}
}
func TestOutdoorAreasUsesEffectiveCapacityNotPhysicalSize(t *testing.T) {
	s := mapped(t, "2")
	p := &s.Players[0]
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{4, 1}, {4, 2}}}}
	d, err := s.definition("417")
	if err != nil {
		t.Fatal(err)
	}
	if effectiveEnclosureSize(p, p.Enclosures[0]) != 4 || len(p.Enclosures[0].Cells) != 2 {
		t.Fatal("capacity changed physical footprint")
	}
	if err = s.accommodate(p, d, Command{Enclosures: []int{1}}); err != nil {
		t.Fatal("printed four-size wolf should fit two-plus-two enclosure", err)
	}
	p.Played = []string{"417"}
	p.Appeal = 4
	if err = s.releaseAnimal(p, "417", 1); err != nil {
		t.Fatal(err)
	}
	if p.Enclosures[0].Animal != "" {
		t.Fatal("release ignored effective size")
	}
	p.Enclosures[0].Kind = "reptile_house"
	if effectiveEnclosureSize(p, p.Enclosures[0]) != 2 {
		t.Fatal("outdoor bonus incorrectly applied to special enclosure")
	}
}
func TestRestaurantAndIceCreamIncomeCountDifferentThings(t *testing.T) {
	p := &Player{MapID: "5", Enclosures: []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{3, 0}, {3, 1}}}, {ID: 2, Kind: "kiosk", Cells: []Hex{{4, 1}}}}}
	if mapIncome(p) != 3 {
		t.Fatalf("restaurant counts each covered adjacent hex even empty: %d", mapIncome(p))
	}
	p.MapID = "7"
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{1, 0}, {5, -1}}}, {ID: 2, Kind: "kiosk", Cells: []Hex{{8, 0}}}}
	if mapIncome(p) != 0 {
		t.Fatal("ice-cream bonus active before all three cells")
	}
	p.Enclosures[0].Cells = append(p.Enclosures[0].Cells, Hex{5, 2})
	if mapIncome(p) != 1 {
		t.Fatal("zero-normal-income kiosk must still gain extra money")
	}
}
func TestResearchInstituteWaivesOneUnitNotWholeRequirementGroup(t *testing.T) {
	s := mapped(t, "6")
	p := &s.Players[0]
	p.Enclosures = []Enclosure{{ID: 1, Kind: "kiosk", Cells: []Hex{{0, 5}}}}
	p.Universities = []string{"reputation"}
	a := AnimalFacts{Requirements: []string{"research", "research"}}
	if err := s.animalConditions(p, a); err != nil {
		t.Fatal(err)
	}
	a.Requirements = append(a.Requirements, "research")
	if s.animalConditions(p, a) == nil {
		t.Fatal("ignored two science requirements instead of one")
	}
	a.Requirements = []string{"animals_ii"}
	if err := s.animalConditions(p, a); err != nil {
		t.Fatal("may waive the Animals II prerequisite", err)
	}
	p.Enclosures = nil
	if s.animalConditions(p, a) == nil {
		t.Fatal("institute works before access hex covered")
	}
}
func TestHollywoodRevealIsNotPlacementBonusAndDoesNotResolveWaves(t *testing.T) {
	s := mapped(t, "8")
	s.Ruleset = "marine"
	p := &s.Players[0]
	s.Deck = []string{"529", "401", "201", "417"}
	s.Discard = nil
	before := append([]string{}, s.Display...)
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
	if err := s.placementRewards(p, []Hex{{1, 4}}); err != nil {
		t.Fatal(err)
	}
	if len(s.Resolution.Groups) != 1 || len(s.Resolution.Groups[0]) != 1 || s.Resolution.Groups[0][0].Op != "reveal_sponsor" {
		t.Fatal("H effect missing or incorrectly duplicated as normal coverage")
	}
	if err := s.executeEffect(s.Resolution.Groups[0][0]); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(p.Hand, []string{"201"}) || !reflect.DeepEqual(s.Discard, []string{"529", "401"}) || !reflect.DeepEqual(s.Display, before) {
		t.Fatal("reveal, discard or waves incorrect")
	}
}
func TestObservationTowerRequiresTheExactRockCellAndAnEmptyStandard(t *testing.T) {
	p := &Player{MapID: "1", Enclosures: []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{2, 1}}}}}
	c := Command{Enclosures: []int{1}}
	if !towerReward(p, c) {
		t.Fatal("adjacent empty enclosure should trigger")
	}
	p.Enclosures[0].Animal = "417"
	if towerReward(p, c) {
		t.Fatal("flock without flipping must not trigger")
	}
	p.Enclosures[0].Animal = ""
	p.Enclosures[0].Kind = "reptile_house"
	if towerReward(p, c) {
		t.Fatal("special enclosure must not trigger")
	}
}
func TestBuildPaymentsBeforeCoverageAndIICannotRepeatSameType(t *testing.T) {
	s := mapped(t, "0")
	p := &s.Players[0]
	p.Money = 1
	for i := range p.Actions {
		if p.Actions[i].Kind == "build" {
			p.Actions[i].Upgraded = true
		}
	}
	var reward Hex
	found := false
	for _, c := range boardFor(p) {
		if c.Bonus == "money_5" && ValidateBuild(p, []Hex{c.Hex}, true) == nil {
			reward = c.Hex
			found = true
			break
		}
	}
	if !found {
		t.Fatal("fixture needs edge money reward")
	}
	if _, err := Apply(s, Command{Player: 0, Kind: "action", Action: "build", Buildings: []Building{{Kind: "enclosure", Cells: []Hex{reward}}}}); err == nil {
		t.Fatal("used unpaid building's bonus to fund itself")
	}
	if p.Money != 1 || len(p.Enclosures) != 0 {
		t.Fatal("rejected build mutated input")
	}
	p.Money = 20
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main", Power: 5, Remaining: 5, Upgraded: true}
	if err := s.buildStep(Command{Cells: []Hex{reward}}); err != nil {
		t.Fatal(err)
	}
	if s.buildStep(Command{Cells: []Hex{{0, 1}}}) == nil {
		t.Fatal("Build II allowed duplicate size-one ordinary enclosure")
	}
}
