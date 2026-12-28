package game

import (
	"slices"
	"strings"
	"testing"
)

func TestPromoPacksComposeBeforeDealing(t *testing.T) {
	for _, set := range []string{"base", "marine"} {
		names := []string{"a", "b"}
		standard, err := NewConfigured(names, 77, GameOptions{Ruleset: set})
		if err != nil {
			t.Fatal(err)
		}
		empty, err := NewConfigured(names, 77, GameOptions{Ruleset: set, PromoPacks: []string{}})
		if err != nil || !slices.Equal(standard.Deck, empty.Deck) || !slices.Equal(standard.Display, empty.Display) || standard.Seed != empty.Seed {
			t.Fatalf("%s: empty promotion configuration changed setup: %v", set, err)
		}
		for _, packs := range [][]string{{"arcade"}, {"dice-tower-2024"}, {"dice-tower-2024", "arcade"}} {
			s, err := NewConfigured(names, 77, GameOptions{Ruleset: set, PromoPacks: packs})
			if err != nil {
				t.Fatal(err)
			}
			all := append(slices.Clone(s.Deck), s.Display...)
			for _, p := range s.Players {
				all = append(all, p.Hand...)
			}
			for id, pack := range map[string]string{"281": "arcade", "282": "dice-tower-2024", "561": "dice-tower-2024"} {
				count := 0
				for _, card := range all {
					if card == id {
						count++
					}
				}
				_, err = s.definition(id)
				enabled := slices.Contains(packs, pack)
				if (err == nil) != enabled || count > 1 || (count == 1) != enabled {
					t.Fatalf("%s %v: %s count=%d err=%v", set, packs, id, count, err)
				}
			}
		}
	}
	for _, packs := range [][]string{{"unknown"}, {"arcade", "arcade"}} {
		if _, err := NormalizeOptions(GameOptions{PromoPacks: packs}, 2); err == nil {
			t.Fatalf("accepted invalid pack list %v", packs)
		}
	}
}

func TestCardHoverConditionsUseCurrentResourcesAndPrivateHand(t *testing.T) {
	s := ready(t, 2, 64)
	s.Players[0].Hand = []string{"405"}
	s.Players[1].Hand = []string{"263"}
	s.Players[1].Reputation = 1
	setAction(&s.Players[1], "sponsors", 5, false)
	s.Display = []string{"401"}
	s.Deck = []string{"202"}
	read := func() map[string]CardPlayability { return s.CardHoverConditions(s.Project(1)) }
	first := read()
	reasons := strings.Join(first["263"].Reasons, " ")
	if !strings.Contains(reasons, "行动卡须升到 II") || !strings.Contains(reasons, "声望还差 5") {
		t.Fatalf("wrong requirements: %v", first["263"])
	}
	if _, ok := first["405"]; ok {
		t.Fatal("opponent's hand exposed")
	}
	if _, ok := first["202"]; ok {
		t.Fatal("deck exposed")
	}
	s.Players[1].Reputation = 6
	setAction(&s.Players[1], "sponsors", 5, true)
	reasons = strings.Join(read()["263"].Reasons, " ")
	if strings.Contains(reasons, "行动卡须升到 II") || strings.Contains(reasons, "声望还差") {
		t.Fatalf("conditions were stale: %s", reasons)
	}
	if len(s.CardHoverConditions(s.Project(-1))) != 0 {
		t.Fatal("spectator received private hover data")
	}
}

func TestPromoArcadePlayIncomeAndScoring(t *testing.T) {
	s := ready(t, 4, 123)
	s.Options.PromoPacks = []string{"arcade"}
	p := &s.Players[0]
	p.Hand = []string{"281"}
	p.Enclosures = nil
	p.Appeal = 26
	setAction(p, "sponsors", 3, false)
	for _, cell := range Board() {
		if cell.Terrain != "land" || cell.Bonus != "" || cell.Restricted {
			continue
		}
		c := Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"281"}, Cells: []Hex{cell.Hex}}
		if result, err := Apply(s, c); err == nil {
			s = resolveGains(t, result)
			break
		}
	}
	p = &s.Players[0]
	if len(p.Enclosures) != 1 || p.Enclosures[0].Kind != "sponsor:281" || p.Appeal != 28 {
		t.Fatalf("Arcade placement or printed appeal failed: %+v", p)
	}
	s.Resolution = &Resolution{Player: 0}
	if err := s.queueBreakIncome(); err != nil {
		t.Fatal(err)
	}
	start := p.Money
	var income bool
	for _, effect := range s.Resolution.Groups[0] {
		if effect.Source == "281" {
			income = true
			if err := s.executeEffect(effect); err != nil {
				t.Fatal(err)
			}
		}
	}
	if !income || p.Money != start+2 {
		t.Fatal("Arcade income should floor 28 appeal to 2 money")
	}
	s.Players[1].Appeal, s.Players[2].Appeal, s.Players[3].Appeal = 27, 28, 29
	if result, err := s.EvaluateSponsor(0, "281"); err != nil || result.Appeal != 2 {
		t.Fatalf("Arcade must count only strictly lower appeal: %+v %v", result, err)
	}
	s.Players[2].Appeal, s.Players[3].Appeal = 26, 25
	if result, err := s.EvaluateSponsor(0, "281"); err != nil || result.Appeal != 4 {
		t.Fatalf("Arcade must cap at 4: %+v %v", result, err)
	}
}

func TestPromoTeamOwnAndOpponentTriggers(t *testing.T) {
	s := ready(t, 2, 333)
	s.Options.PromoPacks = []string{"dice-tower-2024"}
	p := &s.Players[0]
	p.Hand = []string{"282"}
	setAction(p, "sponsors", 5, false)
	s.Deck = []string{"401", "201", "203", "402"}
	money, appeal, info := p.Money, p.Appeal, s.InformationVersion
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"282"}})
	s = sponsorPick(t, s, "282", "find_person_sponsor")
	s = sponsorPick(t, s, "282", "gain")
	s = sponsorPick(t, s, "282", "gain")
	p = &s.Players[0]
	if !slices.Equal(p.Hand, []string{"203"}) || !slices.Equal(s.Deck, []string{"402", "401", "201"}) || s.InformationVersion <= info || p.Money != money+2 || p.Appeal != appeal+1 {
		t.Fatalf("own entry/search failed: deck=%v hand=%v money=%d appeal=%d", s.Deck, p.Hand, p.Money, p.Appeal)
	}
	money, appeal = p.Money, p.Appeal
	s.Active = 1
	s.Resolution = nil
	s.Pending = nil
	s.AwaitingConfirmation = false
	opponent := &s.Players[1]
	opponent.Hand = []string{"203"}
	p.Hand = nil
	setAction(opponent, "sponsors", 5, false)
	s = applyOK(t, s, Command{Kind: "action", Player: 1, Action: "sponsors", Cards: []string{"203"}})
	if p = &s.Players[0]; p.Money != money+2 || p.Appeal != appeal+1 {
		t.Fatal("opponent's person sponsor did not trigger the correct owner")
	}
	p.Played = append([]string{"282"}, s.personSponsors()[:3]...)
	if result, err := s.EvaluateSponsor(0, "282"); err != nil || result.Conservation != 0 {
		t.Fatalf("4 person sponsors should score 0: %+v %v", result, err)
	}
	p.Played = append([]string{"282"}, s.personSponsors()[:4]...)
	if result, err := s.EvaluateSponsor(0, "282"); err != nil || result.Conservation != 1 {
		t.Fatalf("5 person sponsors should score 1: %+v %v", result, err)
	}
	p.Played = append([]string{"282"}, s.personSponsors()[:9]...)
	if result, err := s.EvaluateSponsor(0, "282"); err != nil || result.Conservation != 1 {
		t.Fatalf("10 person sponsors should still score flat 1 CP (not per 5): %+v %v", result, err)
	}
}

func TestPromoCapybaraOccupancyAndWaterAffinity(t *testing.T) {
	for _, wet := range []bool{false, true} {
		s := ready(t, 2, 42)
		s.Options.PromoPacks = []string{"dice-tower-2024"}
		p := &s.Players[0]
		p.Hand = []string{"561"}
		for _, cell := range Board() {
			cells := []Hex{cell.Hex}
			if cell.Terrain == "land" && (terrainNeighborCount(p, cells, "water") > 0) == wet {
				p.Enclosures = []Enclosure{{ID: 1, Kind: "petting_zoo", Cells: cells}}
				break
			}
		}
		if len(p.Enclosures) != 1 {
			t.Fatal("missing housing fixture")
		}
		appeal, money := p.Appeal, p.Money
		setAction(p, "animals", 2, false)
		s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"561"}, Allocation: map[int]int{1: 1}})
		s = chooseEffect(t, s, "petting_zoo_animal")
		s = chooseEffect(t, s, "water_affinity")
		want := appeal + 3
		if wet {
			want += 2
		}
		p = &s.Players[0]
		if p.Appeal != want || p.Money != money-7 || p.Enclosures[0].Spaces["561"] != 1 {
			t.Fatalf("wet=%v: appeal=%d want=%d, money=%d, housing=%v", wet, p.Appeal, want, p.Money, p.Enclosures)
		}
	}
}
