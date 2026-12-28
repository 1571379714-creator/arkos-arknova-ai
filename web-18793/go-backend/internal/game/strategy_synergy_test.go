package game

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func strategySynergyScene(t *testing.T, id string) *State {
	t.Helper()
	s := mapped(t, "0")
	s.Projects = nil
	s.Display = nil
	p := &s.Players[0]
	p.Hand = []string{id}
	p.Money = 40
	setAction(p, "animals", 2, false)
	d, err := s.definition(id)
	if err != nil {
		t.Fatal(err)
	}
	if err := seedAnimalEnclosure(p, d.Animal); err != nil {
		t.Fatal(err)
	}
	return s
}

func TestStrategyVisiblePlanPartnerUsesRealConditionsAndPrice(t *testing.T) {
	s := strategySynergyScene(t, "403")
	p := &s.Players[0]
	p.Money = 17
	known := map[string]bool{"403": true}
	p.Partners = []string{"asia"}
	wrong, _ := strategyVisiblePlanPotential(s, p, known)
	if wrong != 0 {
		t.Fatal("unmet matching-partner prerequisite contributed executable potential")
	}
	p.Partners = []string{"africa"}
	price, err := s.animalAdmissionValue(p, mustStrategyDefinition(t, s, "403"), nil, -1)
	if err != nil || price.Current != 17 {
		t.Fatal("real partner discount fixture", price, err)
	}
	right, reasons := strategyVisiblePlanPotential(s, p, known)
	if right <= wrong || len(reasons) != 1 || !strings.Contains(reasons[0], "403") || !strings.Contains(reasons[0], "至少1步，需17钱币") {
		t.Fatal(right, reasons)
	}
	p.Money = 16
	poor, _ := strategyVisiblePlanPotential(s, p, known)
	if poor != 0 {
		t.Fatal("unaffordable admission contributed potential")
	}
	// Both partners leave prerequisites satisfied; the real repeated continent
	// discounts still distinguish their economic value.
	s = strategySynergyScene(t, "401")
	p = &s.Players[0]
	known = map[string]bool{"401": true}
	p.Partners = []string{"asia"}
	wrong, _ = strategyVisiblePlanPotential(s, p, known)
	p.Partners = []string{"africa"}
	right, _ = strategyVisiblePlanPotential(s, p, known)
	if right <= wrong {
		t.Fatal("actual repeated continent discount had no planning value", right, wrong)
	}
}

func mustStrategyDefinition(t *testing.T, s *State, id string) Definition {
	t.Helper()
	d, err := s.definition(id)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestStrategyVisiblePlanPublicProjectChainAndRace(t *testing.T) {
	s := strategySynergyScene(t, "409")
	p := &s.Players[0]
	p.Partners = []string{"asia"}
	known := map[string]bool{"409": true}
	plain, _ := strategyVisiblePlanPotential(s, p, known)
	s.Projects = []Project{{ID: "106", Row: "base", Occupied: []int{-2, -2, -1}}}
	future := Clone(s)
	future.Players[0].Played = append(future.Players[0].Played, "409")
	if _, err := future.CheckSupport(0, "106", 2, ""); err != nil {
		t.Fatal("actual future continent project fixture", err)
	}
	chain, reasons := strategyVisiblePlanPotential(s, p, known)
	if chain <= plain || !strings.Contains(strings.Join(reasons, " "), "项目106") {
		t.Fatal("public project chain absent", plain, chain, reasons)
	}
	other := &s.Players[1]
	other.Played = []string{"409"}
	other.Partners = []string{"asia"}
	other.Available = 1
	setAction(other, "association", 5, false)
	raced, _ := strategyVisiblePlanPotential(s, p, known)
	if raced >= chain {
		t.Fatal("ready public competitor did not discount shared project", raced, chain)
	}
	other.Available = 0
	waiting, _ := strategyVisiblePlanPotential(s, p, known)
	if waiting != chain {
		t.Fatal("opponent without available worker treated as immediate race", waiting, chain)
	}
	other.Available = 1
	other.AssociationWorkers = map[string]int{"project": 1}
	repeatCost, _ := strategyVisiblePlanPotential(s, p, known)
	if repeatCost != chain {
		t.Fatal("opponent cannot pay repeated worker cost but was treated as ready", repeatCost, chain)
	}
	s.Projects[0].Occupied[2] = 1
	occupied, _ := strategyVisiblePlanPotential(s, p, known)
	if occupied != plain {
		t.Fatal("occupied project gave future reward", occupied, plain)
	}
	s.Projects[0].Occupied[2] = -2
	blocked, _ := strategyVisiblePlanPotential(s, p, known)
	if blocked != plain {
		t.Fatal("blocked project gave future reward", blocked, plain)
	}
	s.Projects[0].Occupied[2] = -1
	p.Claimed = []string{"106"}
	claimed, _ := strategyVisiblePlanPotential(s, p, known)
	if claimed != plain {
		t.Fatal("claimed project gave another future reward", claimed, plain)
	}
}

func TestStrategyVisiblePlanMarketAccessAndPublicCompetition(t *testing.T) {
	s := strategySynergyScene(t, "405")
	p := &s.Players[0]
	known := map[string]bool{"405": true}
	hand, _ := strategyVisiblePlanPotential(s, p, known)
	p.Hand = nil
	s.Display = []string{"", "405"}
	p.Reputation = 0
	setAction(p, "animals", 2, true)
	inaccessible, _ := strategyVisiblePlanPotential(s, p, known)
	if inaccessible != 0 {
		t.Fatal("inaccessible display card became guaranteed admission")
	}
	p.Reputation = 2
	market, _ := strategyVisiblePlanPotential(s, p, known)
	if market <= 0 || market >= hand {
		t.Fatal("public display access must earn discounted potential", market, hand)
	}
	other := &s.Players[1]
	other.Reputation = 2
	other.Money = 40
	setAction(other, "animals", 2, true)
	other.Enclosures = append([]Enclosure{}, p.Enclosures...)
	raced, _ := strategyVisiblePlanPotential(s, p, known)
	if raced >= market {
		t.Fatal("public opponent affordability/housing/access not reflected", raced, market)
	}
	other.Money = 0
	poorOpponent, _ := strategyVisiblePlanPotential(s, p, known)
	if poorOpponent != market {
		t.Fatal("unaffordable opponent discounted market access", poorOpponent, market)
	}
	other.Enclosures = nil
	setAction(other, "cards", 5, false)
	snapRace, _ := strategyVisiblePlanPotential(s, p, known)
	if snapRace >= market {
		t.Fatal("opponent public snap opportunity ignored without housing or cash", snapRace, market)
	}
	setAction(p, "animals", 2, false)
	setAction(p, "cards", 1, true)
	acquired, reasons := strategyVisiblePlanPotential(s, p, known)
	if acquired <= 0 || !strings.Contains(strings.Join(reasons, " "), "取展示牌") {
		t.Fatal("visible Cards II acquire→animal chain absent", acquired, reasons)
	}
	p.Reputation = 0
	setAction(p, "cards", 5, false)
	snapped, _ := strategyVisiblePlanPotential(s, p, known)
	if snapped <= 0 {
		t.Fatal("legal public Cards I snap could not acquire a card outside reputation range")
	}
}

func TestStrategyVisiblePlanBuildPreviewUsesActualGeometryAndUpfrontMoney(t *testing.T) {
	s := strategySynergyScene(t, "403")
	p := &s.Players[0]
	p.Partners = []string{"africa"}
	p.Enclosures = nil
	setAction(p, "build", 3, false)
	known := map[string]bool{"403": true}
	value, reasons := strategyVisiblePlanPotential(s, p, known)
	if value <= 0 || !strings.Contains(strings.Join(reasons, " "), "建造→入园") {
		t.Fatal("affordable real build chain absent", value, reasons)
	}
	for _, preview := range strategyVisibleBuildPreviews(s, p, 3) {
		if _, err := Apply(s, Command{Kind: "action", Player: 0, Action: "build", Buildings: []Building{preview.building}}); err != nil {
			t.Fatal("preview rejected by real build action", preview, err)
		}
	}
	d := mustStrategyDefinition(t, s, "403")
	price, err := s.animalAdmissionValue(p, d, nil, -1)
	if err != nil {
		t.Fatal(err)
	}
	p.Money = price.Current + 2*d.Animal.Size - 1
	value, _ = strategyVisiblePlanPotential(s, p, known)
	if value != 0 {
		t.Fatal("animal gains financed an unpaid build/admission", value)
	}
	p.Money = 40
	setAction(p, "build", 2, false)
	value, _ = strategyVisiblePlanPotential(s, p, known)
	if value != 0 {
		t.Fatal("insufficient build strength contributed future housing", value)
	}
}

func TestStrategyVisiblePlanSpecialCapacityAndPurity(t *testing.T) {
	s := strategySynergyScene(t, "405")
	s.Ruleset = "marine"
	p := &s.Players[0]
	p.Hand = []string{"552"}
	p.Enclosures = nil
	d := mustStrategyDefinition(t, s, "552")
	if err := seedAquarium(p, "small_aquarium", d.Animal.Water, d.Animal.Rock); err != nil {
		t.Fatal(err)
	}
	p.Enclosures[0].Spaces = map[string]int{"530": 1}
	if err := seedAquarium(p, "large_aquarium", d.Animal.Water, d.Animal.Rock); err != nil {
		t.Fatal(err)
	}
	p.Enclosures[1].Spaces = map[string]int{"536": 4}
	known := map[string]bool{"552": true}
	before, _ := json.Marshal(s)
	value, _ := strategyVisiblePlanPotential(s, p, known)
	after, _ := json.Marshal(s)
	if value <= 0 || string(before) != string(after) {
		t.Fatal("split special accommodation absent or state mutated", value)
	}
	p.Enclosures[1].Spaces["536"] = 5
	full, _ := strategyVisiblePlanPotential(s, p, known)
	if full != 0 {
		t.Fatal("occupied special slots counted as available", full)
	}
}

func TestStrategyVisiblePlanUnknownCardsAndHiddenInformation(t *testing.T) {
	s := strategySynergyScene(t, "403")
	p := &s.Players[0]
	p.Partners = []string{"africa"}
	known := map[string]bool{"403": true}
	value, reasons := strategyVisiblePlanPotential(s, p, known)
	before, _ := json.Marshal(s)
	hidden := Clone(s)
	hidden.Seed = 999
	hidden.Deck = []string{"405", "406", "407"}
	hidden.Players[1].Hand = []string{"403", "409", "422"}
	hidden.Players[1].Objectives = []string{"001", "002"}
	hidden.ObjectiveDeck = []string{"003", "004"}
	changed, changedReasons := strategyVisiblePlanPotential(hidden, &hidden.Players[0], known)
	if value != changed || !reflect.DeepEqual(reasons, changedReasons) {
		t.Fatal("hidden cards changed plan potential", value, changed, reasons, changedReasons)
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("plan calculation mutated caller")
	}
	p.Hand = append(p.Hand, "401") // Simulated unknown draw, never added to known.
	unknown, unknownReasons := strategyVisiblePlanPotential(s, p, known)
	if value != unknown || !reflect.DeepEqual(reasons, unknownReasons) {
		t.Fatal("unknown synthetic draw contributed plan value")
	}
}

func TestStrategyVisiblePlanCapsSharedHousingAndMoney(t *testing.T) {
	s := strategySynergyScene(t, "401")
	p := &s.Players[0]
	p.Partners = []string{"africa"}
	known := map[string]bool{"401": true, "403": true, "405": true}
	p.Hand = []string{"401", "403", "405"}
	_, reasons := strategyVisiblePlanPotential(s, p, known)
	if len(reasons) != 1 {
		t.Fatal("multiple cards counted the same standard enclosure", reasons)
	}
}

func TestStrategyVisiblePlanFinalTurnsRejectLongPlans(t *testing.T) {
	s := strategySynergyScene(t, "403")
	p := &s.Players[0]
	p.Partners = []string{"africa"}
	known := map[string]bool{"403": true}
	ready, _ := strategyVisiblePlanPotential(s, p, known)
	if ready <= 0 {
		t.Fatal("ready fixture has no plan")
	}
	p.Enclosures = nil
	setAction(p, "build", 3, false)
	early, _ := strategyVisiblePlanPotential(s, p, known)
	if early <= 0 {
		t.Fatal("early build chain absent")
	}
	p.TurnsTaken = 50
	late, _ := strategyVisiblePlanPotential(s, p, known)
	if late >= early {
		t.Fatal("late multistep investment was not diminished", late, early)
	}
	s.FinalTriggered = true
	final, _ := strategyVisiblePlanPotential(s, p, known)
	if final != 0 {
		t.Fatal("impossible final-turn build→animal chain retained", final)
	}
}

func TestStrategyVisiblePlanCrossingAnimalCannotPromiseLaterProject(t *testing.T) {
	s := strategySynergyScene(t, "410")
	p := &s.Players[0]
	p.Partners = []string{"asia"}
	p.Appeal, p.Conservation = 75, 16
	s.Deck = []string{"405"}
	known := map[string]bool{"410": true}
	plain, _ := strategyVisiblePlanPotential(s, p, known)
	s.Projects = []Project{{ID: "106", Row: "base", Occupied: []int{-2, -2, -1}}}
	chain, reasons := strategyVisiblePlanPotential(s, p, known)
	if chain != plain || strings.Contains(strings.Join(reasons, " "), "项目106") {
		t.Fatal("admission that ends our ordinary turns promised a later project", plain, chain, reasons)
	}
	// The real admission qualifies that slot, but completing this same turn
	// triggers the final round and leaves only the opponent a normal turn.
	next := applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"410"}, Enclosures: []int{p.Enclosures[0].ID}})
	next = strategySettleKnownGains(next, 0)
	if _, err := next.CheckSupport(0, "106", 2, ""); err != nil {
		t.Fatal("future icons should truly qualify the shared project", err)
	}
	next = chooseEffect(t, next, "hunter")
	next = applyOK(t, next, Command{Kind: "choice", Player: 0, Cards: []string{"405"}})
	if !next.FinalTriggered || next.FinalLeft != 1 || next.Active != 1 {
		t.Fatal("actual crossing did not end this player's normal turns")
	}
}

func TestStrategyVisiblePlanFinalTurnSelectsOnlyOneImmediateAnimal(t *testing.T) {
	s := strategySynergyScene(t, "405")
	p := &s.Players[0]
	p.Hand = []string{"405", "401"}
	p.Partners = []string{"africa"}
	if err := seedAnimalEnclosure(p, mustStrategyDefinition(t, s, "401").Animal); err != nil {
		t.Fatal(err)
	}
	known := map[string]bool{"405": true, "401": true}
	_, ordinary := strategyVisiblePlanPotential(s, p, known)
	if len(ordinary) != 2 {
		t.Fatal("fixture must offer two independently housed plans", ordinary)
	}
	s.FinalTriggered = true
	s.FinalLeft = 1
	_, final := strategyVisiblePlanPotential(s, p, known)
	if len(final) != 1 {
		t.Fatal("last ordinary turn promised more than one immediate admission", final)
	}
	next := applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"405"}, Enclosures: []int{p.Enclosures[0].ID}, ConfirmTurn: true})
	if next.Resolution == nil || next.Resolution.Remaining != 0 {
		t.Fatal("Animals I fixture must consume its only admission")
	}
	if err := next.admitAnimal(Command{Cards: []string{"401"}, Enclosures: []int{p.Enclosures[1].ID}}); err == nil {
		t.Fatal("actual Animals I unexpectedly allowed the second animal")
	}
}

func BenchmarkStrategyVisiblePlanPotential(b *testing.B) {
	s, err := NewConfigured([]string{"甲", "乙"}, 391, GameOptions{Maps: []string{"0", "0"}})
	if err != nil {
		b.Fatal(err)
	}
	s.Phase = "playing"
	s.Pending = nil
	s.Display = []string{"405", "420", "422"}
	p := &s.Players[0]
	p.Hand = []string{"401", "403", "409", "407"}
	p.Money = 60
	p.Partners = []string{"africa", "asia"}
	setAction(p, "animals", 2, true)
	setAction(p, "build", 5, true)
	p.Enclosures = nil
	known := map[string]bool{}
	for _, id := range append(append([]string{}, p.Hand...), s.Display...) {
		known[id] = true
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		strategyVisiblePlanPotential(s, p, known)
	}
}
