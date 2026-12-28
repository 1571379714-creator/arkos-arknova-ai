package game

import (
	"encoding/json"
	"strings"
	"testing"
)

func sponsorScene(t *testing.T, ids ...string) *State {
	s := mapped(t, "0")
	s.Ruleset = "marine"
	s.Exercise = "sponsor-test"
	s.Players[0].Hand = ids
	s.Players[0].Played = nil
	s.Players[0].Universities = nil
	s.Players[0].Partners = nil
	s.Players[0].Money = 20
	s.Players[0].Appeal = 0
	s.Players[0].Conservation = 0
	s.Players[0].Reputation = 0
	s.Players[0].Actions = []ActionCard{{Kind: "animals"}, {Kind: "build"}, {Kind: "cards"}, {Kind: "association"}, {Kind: "sponsors", Upgraded: true}}
	return s
}
func sponsorPick(t *testing.T, s *State, id, op string) *State {
	t.Helper()
	if s.Resolution == nil || len(s.Resolution.Groups) == 0 {
		t.Fatal("no sponsor group")
	}
	for _, e := range s.Resolution.Groups[0] {
		if e.Source == id && e.Sponsor != nil && e.Sponsor.Op == op {
			return applyOK(t, s, Command{Kind: "choice", Player: s.Resolution.Player, Choice: e.ID})
		}
	}
	t.Fatal("missing sponsor effect", id, op)
	return nil
}
func finishSponsor(t *testing.T, s *State) *State {
	return applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "finish"})
}
func TestSponsorsIISequentialBudgetAndNewIconsPayLaterCards(t *testing.T) {
	s := sponsorScene(t, "223", "205")
	s.Players[0].Played = []string{"208"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"223"}})
	if s.Resolution.Remaining != 3 || len(s.Resolution.Groups[0]) != 2 {
		t.Fatal("dual research must produce two separate triggers")
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"205"}}); err == nil {
		t.Fatal("next sponsor bypassed prior triggers")
	}
	s = sponsorPick(t, s, "208", "gain")
	s = sponsorPick(t, s, "208", "gain")
	if s.Players[0].Money != 24 {
		t.Fatal("two research triggers did not pay four")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"205"}})
	s = sponsorPick(t, s, "208", "gain")
	s = resolveGains(t, s)
	if s.Phase != "exerciseComplete" || s.Players[0].Money != 26 || s.Players[0].Conservation != 1 || s.Players[0].Reputation != 2 {
		t.Fatal("sequential sponsor result", s.Players[0])
	}
}
func TestSponsorRequirementsUsePreAdmissionIconsAndRejectWithoutMutation(t *testing.T) {
	s := sponsorScene(t, "202")
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors"})
	before, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"202"}}); err == nil {
		t.Fatal("own icon satisfied entry requirement")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("rejection changed state")
	}
	s.Players[0].Played = []string{"201"}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"202"}})
	if len(s.Resolution.Groups[0]) != 1 {
		t.Fatal("old science retroactively triggered new spokesperson")
	}
	s = sponsorPick(t, s, "202", "gain")
	s = finishSponsor(t, s)
	if s.Players[0].Reputation != 1 {
		t.Fatal("self icon did not trigger")
	}
}
func TestSponsorScienceMuseumSeparatesCurrentCountAndSelfTrigger(t *testing.T) {
	s := sponsorScene(t, "204")
	s.Players[0].Played = []string{"223", "201", "209"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"204"}})
	if len(s.Resolution.Groups[0]) != 2 {
		t.Fatal("museum missed immediate or self trigger")
	}
	s = sponsorPick(t, s, "204", "gain")
	s = sponsorPick(t, s, "204", "gain")
	s = finishSponsor(t, s)
	if s.Players[0].Money != 30 || s.Players[0].Conservation != 1 {
		t.Fatal("museum count excludes self or triggered on old icons")
	}
}
func TestSponsorCrossPlayerTriggersAreImmediateAndUseIconMultiplicity(t *testing.T) {
	s := sponsorScene(t, "223")
	s.Players[1].Played = []string{"208"}
	s.Players[1].Money = 10
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"223"}})
	if s.Players[1].Money != 14 || s.Pending[0].Kind != "sponsorNext" {
		t.Fatal("other owner did not get immediate four money")
	}
	s.Players[1].Played = []string{"239"}
	s.Players[1].Money = 10
	s.Players[0].Hand = []string{"401"}
	s.Players[0].Money = 60
	s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: Shapes()[5]}}
	s.Resolution = nil
	s.Pending = nil
	s.Players[0].X = 1
	s.Players[0].Actions[0] = ActionCard{Kind: "animals"}
	s.Exercise = ""
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Boost: 1, Cards: []string{"401"}, Enclosures: []int{1}})
	if s.Players[1].Money != 16 {
		t.Fatal("double predator did not trigger expert twice")
	}
}
func TestSponsorPairedGrantsDoNotShareOtherConservation(t *testing.T) {
	s := sponsorScene(t, "207")
	s.Players[0].Played = []string{"204", "401"}
	s.Players[0].Conservation = 2
	s.Players[1].Money = 10
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"207"}})
	s = sponsorPick(t, s, "204", "gain")
	s = sponsorPick(t, s, "207", "paired_gains")
	s = finishSponsor(t, s)
	// Cheetah: Africa + predator = 2 distinct types. Museum adds a
	// separate conservation point that must not increase opponents' grant.
	if s.Players[0].Conservation != 4 || s.Players[1].Money != 12 {
		t.Fatal("grant shared a different source's conservation")
	}
}
func TestSponsorPublicCostAndLevelBudgetAreSeparate(t *testing.T) {
	s := sponsorScene(t)
	s.Display[0] = "226"
	s.Players[0].Money = 1
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"226"}})
	if s.Players[0].Money != 0 || s.Resolution.Remaining != 0 || s.Display[0] != "" {
		t.Fatal("charged sponsor level as money or refilled early")
	}
	s = resolveGains(t, s)
	if s.Players[0].Reputation != 2 {
		t.Fatal("printed sponsor reward omitted")
	}
}
func sponsorPlacement(t *testing.T, s *State, id string) []Hex {
	t.Helper()
	d, err := s.definition(id)
	if err != nil {
		t.Fatal(err)
	}
	shape := []Hex{}
	for _, h := range d.Sponsor.UniqueBuilding.Cells {
		shape = append(shape, Hex{h[0], h[1]})
	}
	for _, cell := range boardFor(&s.Players[0]) {
		for r := 0; r < 6; r++ {
			hs := Transform(shape, r, false, cell.Hex)
			cp := Clone(s)
			if cp.placeSponsorBuilding(&cp.Players[0], d, hs) == nil {
				return hs
			}
		}
	}
	t.Fatal("no placement", id)
	return nil
}
func TestSponsorUniqueBuildingSelfWaterIconsAndMandatoryPlacement(t *testing.T) {
	s := sponsorScene(t, "245")
	s.Players[0].Reputation = 3
	s.Players[0].Actions[1].Upgraded = true
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors"})
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"245"}}); err == nil {
		t.Fatal("unique building optional")
	}
	cells := sponsorPlacement(t, s, "245")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"245"}, Cells: cells})
	icons, err := s.Icons(0)
	if err != nil || icons["water"] != 2 {
		t.Fatal("building counted water icons twice")
	}
	n := 0
	for _, group := range s.Resolution.Groups {
		for _, e := range group {
			if e.Source == "245" && e.Sponsor != nil {
				n++
			}
		}
	}
	if n != 2 {
		t.Fatal("two water icons did not trigger twice")
	}
	if s.Players[0].Enclosures[0].Kind != "sponsor:245" {
		t.Fatal("unique building became animal enclosure")
	}
}
func TestSponsorAnimalDiscountUsesPrintedClass(t *testing.T) {
	s, _ := NewExercise("sprint-chain", 88)
	s.Players[0].Played = []string{"229", "230"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"401"}, Enclosures: []int{1}})
	if s.Players[0].Money != 47 {
		t.Fatal("large discount not 4")
	}
}
func TestSponsorIncomeAndFinalScoringRemainSeparate(t *testing.T) {
	s := sponsorScene(t)
	s.Players[0].Played = []string{"201", "209", "220", "223"}
	s.Players[0].Universities = []string{"hand", "science", "reputation"}
	s.Players[0].Reputation = 9
	s.Players[0].X = 4
	s.Resolution = &Resolution{Player: 0, Action: "break", Phase: "break"}
	if err := s.queueBreakIncome(); err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, e := range s.Resolution.Groups[0] {
		if e.Sponsor != nil {
			n++
		}
	}
	if n != 3 {
		t.Fatal("income sources not individually queued")
	}
	for _, test := range []struct {
		id string
		cp int
	}{{"201", 2}, {"209", 1}, {"220", 1}} {
		r, err := s.EvaluateSponsor(0, test.id)
		if err != nil || r.Conservation != test.cp {
			t.Fatal(test.id, r, err)
		}
	}
	if s.Players[0].X != 4 {
		t.Fatal("pure scoring mutated resources")
	}
}
func TestSponsorProgramsExposeUnsupportedEffectsRatherThanSkip(t *testing.T) {
	for _, set := range []string{"base", "marine"} {
		deck, err := OriginalDeck(set)
		if err != nil {
			t.Fatal(err)
		}
		supported := 0
		for _, card := range deck {
			if card.Kind != "sponsor" {
				continue
			}
			d, _ := RulesDefinition(set, card.ID)
			if sponsorProgram(d) == nil {
				supported++
			}
		}
		t.Log(set, "supported sponsor programs", supported)
		if supported < 45 {
			t.Fatal("unexpected sponsor coverage regression")
		}
	}
	d, _ := RulesDefinition("marine", "280")
	if err := sponsorProgram(d); err != nil {
		t.Fatal("reconstruction program missing", err)
	}
	d.Sponsor.Effects = append(append([]json.RawMessage{}, d.Sponsor.Effects...), json.RawMessage(`{"trigger":"on_play","op":"unknown_relocation"}`))
	if err := sponsorProgram(d); err == nil || !strings.Contains(err.Error(), "尚未接入") {
		t.Fatal("unknown operation silently accepted")
	}
}

func TestExplorerDeduplicatesNewDoubleIconButIncludesNewContinent(t *testing.T) {
	s, _ := NewExercise("sprint-chain", 88)
	s.Players[0].Played = []string{"262"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"401"}, Enclosures: []int{1}})
	n := 0
	for _, e := range s.Resolution.Groups[0] {
		if e.Source == "262" {
			n++
		}
	}
	if n != 2 {
		t.Fatal("double predator should be one new type, plus Africa", n)
	}
	s = sponsorPick(t, s, "262", "gain_resources")
	s = sponsorPick(t, s, "262", "gain_resources")
	if s.Players[0].Money != 47 || s.Players[0].Appeal != 2 {
		t.Fatal("explorer resource pair")
	}
}
func TestHyenaDoublePredatorTriggersTwoHuntersAtFullPostAdmissionCount(t *testing.T) {
	s, _ := NewExercise("sprint-chain", 88)
	s.Players[0].Played = []string{"252"}
	s.Deck = []string{"201", "202", "203", "204", "205", "206"}
	s.Discard = nil
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"401"}, Enclosures: []int{1}})
	s = sponsorPick(t, s, "252", "hunter")
	if len(s.Deck) != 3 {
		t.Fatal("first hunter did not use all 3 predators")
	}
	s = sponsorPick(t, s, "252", "hunter")
	if len(s.Deck) != 0 || len(s.Discard) != 6 {
		t.Fatal("second hunter did not use full post-admission count")
	}
}
func TestVeterinarianChangesStrengthButNotWorkerRequirements(t *testing.T) {
	s := supportScene(t)
	s.Players[0].Played = append(s.Players[0].Played, "203")
	setAction(&s.Players[0], "association", 4, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
	if s.Players[0].Available != 0 || s.Players[0].AssociationWorkers["project"] != 1 {
		t.Fatal("veterinarian changed worker cost")
	}
}
func TestSponsorIncomeCanPrecedeAppealIncomeWithNestedBonus(t *testing.T) {
	s := bonusScene(t, "marine")
	s.Players[0].Played = []string{"206"}
	s.Players[1].Played = nil
	s.InBreak = true
	s.BonusTiles["5"] = []string{"posturing_3"}
	s.Resolution = &Resolution{Player: 0, Action: "break", Phase: "break"}
	if err := s.queueBreakIncome(); err != nil {
		t.Fatal(err)
	}
	s.resumeResolution()
	s = sponsorPick(t, s, "206", "gain")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "posturing_3"})
	s = chooseEffect(t, s, "free_build_choice")
	var cell Hex
	found := false
	for _, h := range boardFor(&s.Players[0]) {
		if h.Bonus == "" && h.Terrain == "land" && ValidateBuild(&s.Players[0], []Hex{h.Hex}, false) == nil {
			cell = h.Hex
			found = true
			break
		}
	}
	if !found {
		t.Fatal("no clear starting cell")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "pavilion", Cells: []Hex{cell}})
	for i := 0; i < 2; i++ {
		s = chooseEffect(t, s, "free_build_choice")
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "skip"})
	}
	s = chooseEffect(t, s, "appeal_income")
	s = chooseEffect(t, s, "kiosk_income")
	s = chooseEffect(t, s, "map_income")
	if s.Players[0].Appeal != 1 || s.Players[0].Money != 26 || s.InBreak {
		t.Fatal("income was snapshotted before nested bonus or lost break continuation", s.Players[0].Money)
	}
}
