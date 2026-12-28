package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func searchScene(t *testing.T) *State {
	s := sponsorScene(t)
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Remaining: 1}
	return s
}
func TestScavengingPrivateRandomSubsetRestoresOthersAndReplays(t *testing.T) {
	s := searchScene(t)
	s.Discard = []string{"201", "401", "407", "417", "223", "405"}
	original := append([]string{}, s.Discard...)
	s.Players[0].Hand = []string{"490"}
	prior := Clone(s)
	for _, v := range []*State{s, prior} {
		if err := v.executeEffect(RuntimeEffect{Source: "490", Op: "scavenging", Amount: 2}); err != nil {
			t.Fatal(err)
		}
	}
	b1, _ := json.Marshal(s)
	b2, _ := json.Marshal(prior)
	if string(b1) != string(b2) {
		t.Fatal("seeded discard search changed during replay")
	}
	input := s.Resolution.Input
	if len(input.Cards) != 2 || len(s.Discard) != 4 || s.Project(1).Resolution.Input != nil || len(s.Project(1).Revealed) != 0 {
		t.Fatal("private scavenging draw exposed or wrong count")
	}
	outside := ""
	for _, id := range original {
		if !contains(input.Cards, id) {
			outside = id
			break
		}
	}
	before, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{outside}}); err == nil {
		t.Fatal("searched entire discard")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("invalid search mutated piles")
	}
	chosen := input.Cards[0]
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{chosen}})
	if !contains(s.Players[0].Hand, chosen) || len(s.Discard) != 5 || contains(s.Discard, chosen) {
		t.Fatal("search did not restore unchosen")
	}
}
func TestScavengingNeverDrawsFromZooDeckWhenDiscardEmpty(t *testing.T) {
	s := searchScene(t)
	s.Discard = nil
	deck := append([]string{}, s.Deck...)
	if err := s.executeEffect(RuntimeEffect{Source: "506", Op: "scavenging", Amount: 5}); err != nil {
		t.Fatal(err)
	}
	if s.Resolution.Input != nil || !reflect.DeepEqual(deck, s.Deck) {
		t.Fatal("empty discard drew zoo deck")
	}
}
func TestScubaCountsBothIconsAndSponsorsAndNeverRunsWaves(t *testing.T) {
	s := searchScene(t)
	p := &s.Players[0]
	p.Played = []string{"552", "245"}
	// 552 provides one sea and one reptile; 245 provides no sea icons.
	icons, err := s.Icons(0)
	if err != nil {
		t.Fatal(err)
	}
	n := icons["sea_animal"] + icons["reptile"]
	if n != 2 {
		t.Fatal("fixture", icons)
	}
	s.Deck = []string{"550", "201", "417"}
	s.Discard = nil
	display := append([]string{}, s.Display...)
	if err = s.executeEffect(RuntimeEffect{Source: "552", Op: "scuba_dive"}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(s.Revealed, []string{"550", "201"}) || !reflect.DeepEqual(s.Project(1).Revealed, s.Revealed) || !reflect.DeepEqual(display, s.Display) {
		t.Fatal("scuba reveal/wave behavior")
	}
	if _, err = Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"550"}}); err == nil {
		t.Fatal("scuba took an animal")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"201"}})
	if !contains(s.Players[0].Hand, "201") || !reflect.DeepEqual(s.Discard, []string{"550"}) || len(s.Revealed) > 0 {
		t.Fatal("scuba zone transfer")
	}
}
func TestScubaNoSponsorDiscardsAllWithoutChoice(t *testing.T) {
	s := searchScene(t)
	s.Players[0].Played = []string{"552"}
	s.Deck = []string{"550", "417"}
	s.Discard = nil
	if err := s.executeEffect(RuntimeEffect{Source: "552", Op: "scuba_dive"}); err != nil {
		t.Fatal(err)
	}
	if s.Resolution.Input != nil || len(s.Revealed) > 0 || !reflect.DeepEqual(s.Discard, []string{"550", "417"}) {
		t.Fatal("no-sponsor search")
	}
}
func TestMonkeyGangFirstSponsorMatchAndOrderedBottom(t *testing.T) {
	s := searchScene(t)
	s.Deck = []string{"550", "201", "236", "456", "417"}
	s.Discard = []string{"407"}
	d, _ := s.definition("236")
	if d.Sponsor.ProvidedIcons["primate"] != 1 {
		t.Fatal("fixture needs primate sponsor")
	}
	if err := s.executeEffect(RuntimeEffect{Source: "558", Op: "monkey_gang"}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(s.Players[0].Hand, []string{"236"}) || !reflect.DeepEqual(s.Deck, []string{"456", "417", "550", "201"}) || !reflect.DeepEqual(s.Discard, []string{"407"}) {
		t.Fatal("monkey search skipped sponsor or reordered rejects")
	}
}
func TestMonkeyGangNoMatchTerminatesWithoutLosingCards(t *testing.T) {
	s := searchScene(t)
	s.Deck = []string{"201", "417"}
	s.Discard = []string{"407"}
	if err := s.executeEffect(RuntimeEffect{Source: "558", Op: "monkey_gang"}); err != nil {
		t.Fatal(err)
	}
	if len(s.Players[0].Hand) != 0 || !reflect.DeepEqual(s.Deck, []string{"201", "417", "407"}) || len(s.Discard) != 0 {
		t.Fatal("no-match search lost cards")
	}
}
func TestGlideDoubleIconSponsorAndZeroIconCards(t *testing.T) {
	s := searchScene(t)
	p := &s.Players[0]
	p.Hand = []string{"545", "279", "201"}
	s.Discard = nil
	// Tunnel provides no sea icon; choose a real marine sponsor that does.
	sponsor := ""
	deck, _ := OriginalDeck("marine")
	for _, c := range deck {
		d, _ := s.definition(c.ID)
		if d.Kind == "sponsor" && d.Sponsor.ProvidedIcons["sea_animal"] == 1 {
			sponsor = c.ID
			break
		}
	}
	if sponsor == "" {
		t.Fatal("missing sea sponsor fixture")
	}
	p.Hand[1] = sponsor
	if err := s.executeEffect(RuntimeEffect{Source: "543", Op: "glide", Amount: 3}); err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: append([]string{}, p.Hand...)})
	if len(s.Resolution.Groups[0]) != 3 || len(s.Players[0].Hand) != 0 || len(s.Discard) != 3 {
		t.Fatal("glide counted cards rather than icons")
	}
	for i := 0; i < 3; i++ {
		s = chooseEffect(t, s, "glide_reward")
		s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "appeal"})
	}
	if s.Players[0].Appeal != 6 {
		t.Fatal("repeated same reward not allowed")
	}
}
func TestGlideOptionalButRejectsDuplicateAndExcessCardsAtomically(t *testing.T) {
	s := searchScene(t)
	s.Players[0].Hand = []string{"545", "550", "201"}
	_ = s.executeEffect(RuntimeEffect{Source: "550", Op: "glide", Amount: 2})
	for _, cards := range [][]string{{"545", "545"}, {"545", "550", "201"}, {"550", "999"}} {
		if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: cards}); err == nil {
			t.Fatal("invalid glide", cards)
		}
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0})
	if len(s.Players[0].Hand) != 3 || len(s.Discard) > 0 {
		t.Fatal("declining glide spent cards")
	}
}
func TestGlideFreeKioskStillChecksSpacingAndDoesNotChargeMoney(t *testing.T) {
	s := searchScene(t)
	p := &s.Players[0]
	p.Money = 0
	cells := plainBuilding(t, s, "kiosk", 1)
	_ = s.executeEffect(RuntimeEffect{Source: "550", Op: "glide_reward", Amount: 1})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "kiosk"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Target: "kiosk", Cells: cells})
	if s.Players[0].Money != 0 || len(s.Players[0].Enclosures) != 1 {
		t.Fatal("free kiosk")
	}
	s.Pending = nil
	_ = s.executeEffect(RuntimeEffect{Source: "550", Op: "glide_reward", Amount: 1})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "kiosk"})
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Target: "kiosk", Cells: []Hex{{cells[0].Q, cells[0].R + 1}}}); err == nil {
		t.Fatal("adjacent kiosks")
	}
}
func TestPeacockingBuildIAllowsAviaryButPreservesMapGateAndUniqueness(t *testing.T) {
	s := searchScene(t)
	p := &s.Players[0]
	p.Money = 0
	var cells []Hex
	for _, cell := range boardFor(p) {
		for rot := 0; rot < 6; rot++ {
			shape := Transform(BuildingShape("large_bird_aviary", 0), rot, false, cell.Hex)
			if ValidateBuild(p, shape, false) == nil {
				cells = shape
				break
			}
		}
		if cells != nil {
			break
		}
	}
	if cells == nil {
		t.Fatal("no legal aviary fixture")
	}
	_ = s.executeEffect(RuntimeEffect{Source: "514", Op: "peacocking"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cells: cells})
	p = &s.Players[0]
	if p.Money != 0 || len(p.Enclosures) != 1 || p.Enclosures[0].Kind != "large_bird_aviary" || s.Resolution.MigrationDestination != 1 {
		t.Fatal("peacocking free build or migration")
	}
	s.Pending = nil
	s.Resolution.Input = nil
	s.Resolution.MigrationDestination = 0
	_ = s.executeEffect(RuntimeEffect{Source: "514", Op: "peacocking"})
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cells: cells}); err == nil {
		t.Fatal("second aviary")
	}
	// Existing placement validator still checks Build II gates for this free effect.
	p.Enclosures = nil
	for _, h := range boardFor(p) {
		if h.Restricted {
			if ValidateBuild(p, []Hex{h.Hex}, false) == nil {
				t.Fatal("waived locked hex")
			}
			break
		}
	}
}
func TestScubaThenMarketingCanUseNewSponsorAndPaysBeforeItsReward(t *testing.T) {
	s := searchScene(t)
	p := &s.Players[0]
	p.Played = []string{"551"}
	p.Money = 3
	s.Deck = []string{"223", "417"}
	s.Discard = nil
	_ = s.executeEffect(RuntimeEffect{Source: "551", Op: "scuba_dive"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"223"}})
	s.Pending = nil
	_ = s.executeEffect(RuntimeEffect{Source: "551", Op: "marketing"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"223"}})
	if s.Players[0].Money != 0 || !contains(s.Players[0].Played, "223") || s.Turn != 0 {
		t.Fatal("marketing treated as another sponsor action")
	}
}
