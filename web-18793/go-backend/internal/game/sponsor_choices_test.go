package game

import "testing"

func TestPublicationsUsesNewScienceForDonationButNotEntry(t *testing.T) {
	s := sponsorScene(t, "273")
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors"})
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: []string{"273"}}); err == nil {
		t.Fatal("self science satisfied entry")
	}
	s.Players[0].Played = []string{"201"}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"273"}})
	s = sponsorPick(t, s, "273", "optional_donate")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "donate"})
	if s.Players[0].Money != 20 || s.Players[0].Conservation != 1 || len(s.Donations) != 1 {
		t.Fatal("first slot 2 minus two science must be free and occupied")
	}
	cost, err := s.playerDonationCost(&s.Players[0])
	if err != nil || cost != 3 {
		t.Fatal("next price must be 5 minus 2", cost, err)
	}
	s.Players[0].Played = remove(s.Players[0].Played, "273")
	cost, err = s.playerDonationCost(&s.Players[0])
	if err != nil || cost != 5 {
		t.Fatal("removed source kept discount")
	}
}
func TestFarmCatUsesCombinedPavilionCountAndRealEmptyLand(t *testing.T) {
	s := sponsorScene(t, "267")
	p := &s.Players[0]
	p.Appeal = 25
	for _, h := range boardFor(p) {
		if h.Terrain == "land" {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Kind: "pavilion", Cells: []Hex{h.Hex}})
			if len(p.Enclosures) == 7 {
				break
			}
		}
	}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"267"}})
	s = sponsorPick(t, s, "267", "gain")
	if s.Players[0].Appeal != 30 {
		t.Fatal("7 pavilions did not award only highest tier 5")
	}
	s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "kiosk", Cells: []Hex{{3, 1}}}}
	r, err := s.EvaluateSponsor(0, "267")
	if err != nil || r.Conservation != 1 {
		t.Fatal("kiosk with three empty land neighbours", r, err)
	}
	cells := []Hex{}
	for _, h := range boardFor(&s.Players[0]) {
		if h.Terrain == "land" && adjacent(h.Hex, Hex{3, 1}) {
			cells = append(cells, h.Hex)
		}
	}
	for i, h := range cells {
		s.Players[0].Enclosures = append(s.Players[0].Enclosures, Enclosure{ID: 2 + i, Kind: "pavilion", Cells: []Hex{h}})
	}
	r, err = s.EvaluateSponsor(0, "267")
	if err != nil || r.Conservation != 0 {
		t.Fatal("covered land still counted", r, err)
	}
}
func TestSideEntranceMayBeDisconnectedAndCountsEachAdjacentBuildingOnce(t *testing.T) {
	s := sponsorScene(t, "257")
	p := &s.Players[0]
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 5}}}}
	setAction(p, "build", 2, true)
	d, _ := s.definition("257")
	var selected []Hex
	for _, h := range boardFor(p) {
		for rot := 0; rot < 6; rot++ {
			cells := Transform([]Hex{{0, 0}, {1, 0}}, rot, false, h.Hex)
			if ValidateBuild(p, cells, true) == nil {
				continue
			}
			cp := Clone(s)
			if cp.placeSponsorBuilding(&cp.Players[0], d, cells) == nil {
				selected = cells
				break
			}
		}
		if selected != nil {
			break
		}
	}
	if selected == nil {
		t.Fatal("no disconnected two-border placement")
	}
	if err := s.placeSponsorBuilding(p, d, selected); err != nil {
		t.Fatal(err)
	}
	if err := s.placeSponsorBuilding(p, d, selected); err == nil {
		t.Fatal("disconnection exception permitted overlap")
	}
	// This geometric count is deliberately independent of income resolution.
	p.Enclosures = []Enclosure{{ID: 1, Kind: "sponsor:257", Cells: []Hex{{0, 0}, {1, 0}}}, {ID: 2, Kind: "pavilion", Cells: []Hex{{0, 1}}}, {ID: 3, Kind: "enclosure", Cells: []Hex{{1, -1}}, Animal: "401"}, {ID: 4, Kind: "enclosure", Cells: []Hex{{2, 0}}}}
	es, _ := sponsorEffects(d)
	for _, e := range es {
		if e.when() == "break_income" {
			n, err := s.sponsorNumber(0, e.Count, nil)
			if err != nil || n != 4 {
				t.Fatal("side entrance duplicates touch or counted empty standard", n, err)
			}
		}
	}
}
func TestFarmShopSearchHappensAfterAdmissionAndOwnPetTrigger(t *testing.T) {
	s := sponsorScene(t, "275")
	s.Players[0].Reputation = 6
	s.Discard = []string{"401", "519"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"275"}})
	s = sponsorPick(t, s, "275", "search_discard")
	if s.Resolution.Input == nil || len(s.Resolution.Input.Cards) != 1 || s.Resolution.Input.Cards[0] != "519" {
		t.Fatal("discard pet filter")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"519"}})
	s = sponsorPick(t, s, "275", "gain")
	if !contains(s.Players[0].Hand, "519") || contains(s.Discard, "519") || s.Players[0].Money != 22 {
		t.Fatal("search removed wrong card or missed self-trigger")
	}
}
func TestNaturalPlaygroundWaitsForOthersFinalAppeal(t *testing.T) {
	s := sponsorScene(t)
	s.ObjectivesChosen = true
	s.Pending = nil
	s.Resolution = nil
	for i := range s.Players {
		s.Players[i].Objectives = nil
		s.Players[i].Played = nil
	}
	s.Players[0].Played = []string{"274"}
	s.Players[0].Appeal = 10
	s.Players[1].Played = []string{"257"}
	s.Players[1].Appeal = 9
	for i, h := range boardFor(&s.Players[1]) {
		if h.Terrain == "land" {
			s.Players[1].Enclosures = append(s.Players[1].Enclosures, Enclosure{ID: i + 1, Kind: "pavilion", Cells: []Hex{h.Hex}})
		}
	}
	if err := s.finish(); err != nil {
		t.Fatal(err)
	}
	if s.Players[1].Appeal != 14 || s.Players[0].Appeal != 12 {
		t.Fatal("274 compared pre-scoring appeal", s.Players[0].Appeal, s.Players[1].Appeal)
	}
	if len(s.Pending) != 0 || s.Phase != "ended" {
		t.Fatal("endgame scoring opened turn choices")
	}
}
