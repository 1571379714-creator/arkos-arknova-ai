package game

import (
	"reflect"
	"testing"
)

// Find component-shaped legal footprints; no custom card/rule data or rewards.
func remaining28AquariumCells(t *testing.T, s *State, kind string, dry bool) []Hex {
	t.Helper()
	p := &s.Players[0]
	for _, c := range boardFor(p) {
		for rot := 0; rot < 6; rot++ {
			for _, flip := range []bool{false, true} {
				cells := Transform(BuildingShape(kind, 0), rot, flip, c.Hex)
				if ValidateBuild(p, cells, true) != nil || (terrainNeighborCount(p, cells, "water") == 0) != dry {
					continue
				}
				plain := true
				for _, h := range cells {
					for _, cell := range boardFor(p) {
						if cell.Hex == h && cell.Bonus != "" {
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
	t.Fatal("no aquarium fixture", kind, dry)
	return nil
}

func TestRemaining28ResearcherDryAquariumPaidAndFree(t *testing.T) {
	for _, kind := range []string{"small_aquarium", "large_aquarium"} {
		for _, free := range []bool{false, true} {
			s := sponsorScene(t)
			if kind == "large_aquarium" {
				s.Players[0].Enclosures = nil
				if err := ApplyMap(&s.Players[0], "1a"); err != nil {
					t.Fatal(err)
				}
			}
			s.Players[0].Played = []string{"219"}
			s.Players[0].Money = 30
			setAction(&s.Players[0], "build", len(BuildingShape(kind, 0)), true)
			cells := remaining28AquariumCells(t, s, kind, true)
			cmd := Command{Kind: "action", Action: "build", Buildings: []Building{{Kind: kind, Cells: cells}}}
			if free {
				s.Resolution = &Resolution{Player: 0, Action: "track_bonus", Phase: "after", Closed: true}
				s.input("freeBuilding", "verified-fixture", 1, []string{kind})
				cmd = Command{Kind: "choice", Target: kind, Cells: cells}
			}
			bad := cmd
			bad.Cells = []Hex{{99, 99}}
			if !free {
				bad.Buildings = []Building{{Kind: kind, Cells: []Hex{{99, 99}}}}
			}
			rejectUnchanged(t, s, bad)
			without := Clone(s)
			without.Players[0].Played = nil
			rejectUnchanged(t, without, cmd)
			s = applyOK(t, restoreAssociationState(t, s), cmd)
			if s.Resolution != nil && s.Resolution.Input != nil && s.Resolution.Input.Kind == "migration" {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
			}
			cost := 2 * len(cells)
			if free {
				cost = 0
			}
			wantTurn := 1
			if free { // Independent track reward window has no enclosing turn.
				wantTurn = 0
			}
			if len(s.Players[0].Enclosures) != 1 || s.Players[0].Enclosures[0].Kind != kind || s.Players[0].Money != 30-cost || s.Turn != wantTurn || s.Resolution != nil {
				t.Fatal("dry aquarium must complete once with its actual price", kind, free, s.Resolution)
			}
		}
	}
	// 219 does not invent an expansion component in the base edition.
	s := sponsorScene(t)
	s.Ruleset = "base"
	s.Players[0].Played = []string{"219"}
	setAction(&s.Players[0], "build", 2, true)
	cells := remaining28AquariumCells(t, s, "small_aquarium", true)
	rejectUnchanged(t, s, Command{Kind: "action", Action: "build", Buildings: []Building{{Kind: "small_aquarium", Cells: cells}}})
}

func TestRemaining28ResearcherDryAquariumRelocationPreservesResidents(t *testing.T) {
	s := sponsorScene(t, "280")
	s.Players[0].Played = []string{"219", "529"}
	setAction(&s.Players[0], "build", 2, true)
	dry := remaining28AquariumCells(t, s, "small_aquarium", true)
	wet := remaining28AquariumCells(t, s, "small_aquarium", false)
	s.Players[0].Enclosures = []Enclosure{{ID: 1, Kind: "small_aquarium", Cells: wet, Spaces: map[string]int{"529": 1}}}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"280"}})
	s = sponsorPick(t, s, "280", "optional_relocate_buildings")
	command := Command{Kind: "choice", Choice: "relocate", Relocations: []Relocation{{Building: 1, Cells: dry}}}
	without := Clone(s)
	without.Players[0].Played = remove(without.Players[0].Played, "219")
	rejectUnchanged(t, without, command)
	bad := command
	bad.Relocations = []Relocation{{Building: 1, Cells: []Hex{{99, 99}, {100, 99}}}}
	rejectUnchanged(t, s, bad)
	s = applyOK(t, restoreAssociationState(t, s), command)
	b := s.Players[0].Enclosures[0]
	if b.ID != 1 || b.Spaces["529"] != 1 || !reflect.DeepEqual(b.Cells, dry) || s.Players[0].Money != 20 || s.Resolution.Input != nil {
		t.Fatal("relocation replayed construction/migration or lost occupants", b, s.Resolution)
	}
	for s.Resolution != nil && len(s.Pending) > 0 && s.Pending[0].Kind == "effect" {
		s = sponsorPick(t, s, "280", "optional_build")
		s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	}
	if s.Resolution != nil {
		s = finishSponsor(t, s)
	}
	if s.Turn != 1 {
		t.Fatal("relocation did not finish the enclosing sponsor action")
	}
}

func TestRemaining28ResearcherDoesNotWaiveTunnelTwoWaterFootprint(t *testing.T) {
	s := sponsorScene(t, "279")
	s.Players[0].Played = []string{"219"}
	s.Players[0].Reputation = 6
	setAction(&s.Players[0], "build", 2, true)
	dry := remaining28AquariumCells(t, s, "small_aquarium", true)
	rejectUnchanged(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"279"}, Cells: dry})
}

func TestRemaining28RescueWazaMatchingAndOppositeBothExecute(t *testing.T) {
	for _, class := range []string{"small", "large"} {
		for _, card := range []string{"405", "417"} {
			s := rescueScene(t, card)
			s.Players[0].Played = []string{"227"}
			s.Players[0].SponsorChoices = map[string]string{"227": class}
			s = applyOK(t, s, Command{Kind: "choice", Choice: "hand", Cards: []string{card}})
			s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Choice: card})
			match := class == "small" && card == "405" || class == "large" && card == "417"
			want := 0
			if match {
				s = sponsorPick(t, s, "227", "gain")
				want = 2
				if class == "large" {
					want = 4
				}
			}
			if s.Turn != 1 || s.Players[0].Money != 20 || s.Players[0].Appeal != want || !contains(s.Players[0].Rescued, card) || contains(s.Discard, card) {
				t.Fatal("rescue prohibition/reward policy", class, card, s.Resolution)
			}
		}
	}
}

func TestRemaining28ExcavationArcheologistPhysicalTriggerAndNoRecursion(t *testing.T) {
	s := sponsorScene(t, "271")
	s.Players[0].Played = []string{"221"}
	setAction(&s.Players[0], "build", 4, true)
	setAction(&s.Players[0], "sponsors", 5, true)
	d, _ := s.definition("271")
	shape := []Hex{}
	for _, h := range d.Sponsor.UniqueBuilding.Cells {
		shape = append(shape, Hex{h[0], h[1]})
	}
	var cells []Hex
	for _, cell := range boardFor(&s.Players[0]) {
		for rot := 0; rot < 6; rot++ {
			candidate := Transform(shape, rot, false, cell.Hex)
			cp := Clone(s)
			if cp.placeSponsorBuilding(&cp.Players[0], d, candidate) != nil {
				continue
			}
			for _, h := range candidate {
				for _, b := range boardFor(&s.Players[0]) {
					if b.Hex == h && b.Bonus != "" && borderHex(&s.Players[0], h) {
						cells = candidate
					}
				}
			}
			if len(cells) > 0 {
				break
			}
		}
		if len(cells) > 0 {
			break
		}
	}
	if len(cells) == 0 {
		t.Fatal("no real 271 border fixture")
	}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"271"}, Cells: cells})
	borderCount, copies := 0, 0
	for _, h := range cells {
		for _, b := range boardFor(&s.Players[0]) {
			if b.Hex == h && b.Bonus != "" && borderHex(&s.Players[0], h) {
				borderCount++
			}
		}
	}
	for _, effect := range s.Resolution.Groups[0] {
		if effect.Op == "archeologist" {
			copies++
		}
	}
	if copies != borderCount {
		t.Fatal("221 trigger count follows duplicate claim instead of physical cells", copies, borderCount)
	}
	// Copy the same uncovered 10-money cell for every independent 221 event.
	for i := 0; i < copies; i++ {
		s = chooseEffect(t, s, "archeologist")
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: "99,99"})
		s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Choice: "4,0"})
		s = chooseEffect(t, s, "gain")
	}
	if s.Players[0].Money != 20+10*copies || covered(&s.Players[0], Hex{4, 0}) {
		t.Fatal("archeologist consumed target or duplicated reward twice")
	}
	for _, effect := range s.Resolution.Groups[0] {
		if effect.Op == "archeologist" {
			t.Fatal("copied reward recursively triggered coverage")
		}
	}
	// Every 271 wrapper creates two consecutive child groups. Any remaining
	// outer wrapper/choice ID must be rejected inside that pair.
	for s.Resolution != nil && len(s.Pending) > 0 && s.Pending[0].Kind == "effect" {
		e := s.Resolution.Groups[0][0]
		if e.Op == "repeat_map_bonus" {
			outer := "missing-outer-effect"
			if len(s.Resolution.Groups[0]) > 1 {
				outer = s.Resolution.Groups[0][1].ID
			}
			s = chooseEffect(t, s, "repeat_map_bonus")
			rejectUnchanged(t, s, Command{Kind: "choice", Choice: outer})
			continue
		}
		s = applyOK(t, s, Command{Kind: "choice", Choice: e.ID})
		if s.Resolution != nil && s.Resolution.Input != nil {
			if s.Resolution.Input.Kind == "takeInRange" {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "deck"})
			} else if s.Resolution.Input.Kind == "clever" {
				s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
			} else {
				t.Fatal("unhandled fixture reward", s.Resolution.Input)
			}
		}
		if len(s.Pending) > 0 && s.Pending[0].Kind == "upgrade" {
			s = applyOK(t, s, Command{Kind: "choice", Choice: "upgrade", Target: "cards"})
		}
	}
	if s.Resolution != nil {
		s = finishSponsor(t, s)
	}
	if s.Turn != 1 || len(s.Players[0].Enclosures) != 1 {
		t.Fatal("271+221 did not complete real sponsor action", s.Pending)
	}
}

func TestRemaining28ExpansionAreaOutdoorCapacityAddsAndHousingWorks(t *testing.T) {
	s := sponsorScene(t, "272", "401")
	p := &s.Players[0]
	if err := ApplyMap(p, "2"); err != nil {
		t.Fatal(err)
	}
	p.Enclosures = nil
	x := specialFor(p)
	var cells []Hex
	for _, c := range boardFor(p) {
		for rot := 0; rot < 6; rot++ {
			candidate := Transform(BuildingShape("enclosure", 3), rot, false, c.Hex)
			if ValidateBuild(p, candidate, true) != nil {
				continue
			}
			border, outside := false, false
			for _, h := range candidate {
				border = border || borderHex(p, h)
				outside = outside || adjacent(h, Hex{x.Cell[0], x.Cell[1]})
			}
			if border && outside {
				cells = candidate
				break
			}
		}
		if cells != nil {
			break
		}
	}
	if cells == nil {
		t.Fatal("no physical 3-grid border/outdoor footprint")
	}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Cards: []string{"272"}})
	s = sponsorPick(t, s, "272", "optional_build")
	s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Cells: cells})
	s = resolveGains(t, s)
	if s.Resolution != nil && s.Pending[0].Kind == "effectInput" {
		t.Fatal("unexpected capacity placement reward", s.Resolution.Input)
	}
	if s.Resolution != nil {
		s = finishSponsor(t, s)
	}
	b := s.Players[0].Enclosures[0]
	if len(b.Cells) != 3 || effectiveEnclosureSize(&s.Players[0], b) != 7 || s.Players[0].Money != 20 {
		t.Fatal("272 and map2 did not independently add capacity", b)
	}
	// Separate actual animal action window; no production exercise is added.
	s.Phase, s.Active = "playing", 0
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"401"}, Enclosures: []int{b.ID}, Boost: 0})
	if s.Players[0].Enclosures[0].Animal != "401" || s.Players[0].Money != 3 {
		t.Fatal("capacity was display-only; large animal admission failed")
	}
	s = resolveGains(t, s)
	s = chooseEffect(t, s, "sprint")
	if s.Resolution != nil {
		t.Fatalf("unhandled large animal reward: %+v", s.Resolution)
	}
	if s.Turn != 2 {
		t.Fatal("capacity admission did not complete animal window")
	}
}

func TestRemaining28ExpeditionRemoved266PaysEarnedEventOnly(t *testing.T) {
	s := sponsorScene(t, "270")
	s.Players[0].Played = []string{"266"}
	s = expeditionChoice(t, s) // 270's sea icon registers both triggers.
	s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Choice: "discard", Cards: []string{"266"}})
	s = sponsorPick(t, s, "266", "gain")
	if s.Players[0].Money != 23 || s.Players[0].Conservation != 1 || contains(s.Players[0].Played, "266") {
		t.Fatal("earned source program was erased or paid twice")
	}
	s = finishSponsor(t, s)
	s.Phase, s.Active = "playing", 0
	s.Players[0].Hand = []string{"536"}
	if err := seedAquarium(&s.Players[0], "small_aquarium", 1, 0); err != nil {
		t.Fatal(err)
	}
	setAction(&s.Players[0], "animals", 2, false)
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"536"}, Allocation: map[int]int{1: 1}})
	for _, group := range s.Resolution.Groups {
		for _, e := range group {
			if e.Source == "266" {
				t.Fatal("removed person earned future sea event")
			}
		}
	}
	s = sponsorPick(t, s, "270", "optional_choose_one")
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	s = resolveGains(t, s)
	s = chooseEffect(t, s, "boost_sponsors")
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if s.Turn != 2 || s.Resolution != nil || s.Players[0].Money != 14 {
		t.Fatal("subsequent sea action did not finish or removed266 paid again")
	}
}

func TestRemaining28ExpeditionRemoved214DeferredCleverStillMovesCard(t *testing.T) {
	s := marineAnimalsScene(t, 0, 2, false, "536")
	s.Players[0].Enclosures = nil
	if err := seedAquarium(&s.Players[0], "small_aquarium", 1, 0); err != nil {
		t.Fatal(err)
	}
	s.Players[0].Played = []string{"214", "270"}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"536"}, Allocation: map[int]int{1: 1}})
	s = sponsorPick(t, s, "270", "optional_choose_one")
	s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Choice: "discard", Cards: []string{"214"}})
	s = resolveGains(t, s)
	if s.Players[0].Actions[0].Kind != "animals" {
		t.Fatal("deferred effect ran before aggregate slide")
	}
	s = sponsorPick(t, s, "214", "optional_move_action_card")
	s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Target: "cards"})
	s = chooseEffect(t, s, "boost_sponsors") // 536's own deferred reef reward.
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	if s.Turn != 1 || s.Players[0].Actions[0].Kind != "cards" || contains(s.Players[0].Played, "214") {
		t.Fatal("removed214 earned clever could not actually execute", s.Resolution)
	}
}

func TestRemaining28ExpeditionRemoved212PouchDoesNotAttachToMissingSource(t *testing.T) {
	s := marineAnimalsScene(t, 0, 2, false, "529", "223")
	s.Players[0].Enclosures = nil
	if err := seedAquarium(&s.Players[0], "small_aquarium", 1, 0); err != nil {
		t.Fatal(err)
	}
	s.Players[0].Played = []string{"212", "270"}
	s = applyOK(t, s, Command{Kind: "action", Action: "animals", Cards: []string{"529"}, Allocation: map[int]int{1: 1}})
	s = sponsorPick(t, s, "270", "optional_choose_one")
	s = applyOK(t, s, Command{Kind: "choice", Choice: "discard", Cards: []string{"212"}})
	s = sponsorPick(t, restoreAssociationState(t, s), "212", "optional_tuck_from_hand")
	if s.Resolution.Input.Source != "removed:212" {
		t.Fatal("source instance removal was not retained through restore")
	}
	rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"missing"}})
	s = applyOK(t, s, Command{Kind: "choice", Cards: []string{"223"}})
	s = resolveGains(t, s)
	s = chooseEffect(t, s, "mark") // 529's printed reef ability still runs.
	marked := s.Resolution.Input.Cards[0]
	for slot, id := range s.Display {
		if id == marked {
			s = applyOK(t, s, Command{Kind: "choice", Slots: []int{slot}})
			break
		}
	}
	if s.Turn != 1 || len(s.Players[0].Tucked["212"]) != 0 || !contains(s.Discard, "223") || contains(s.Players[0].Hand, "223") {
		t.Fatal("paid pouch card was duplicated under a missing person")
	}
}

func TestRemaining28NoTargetDevelopmentTilesClaimConsumeAndResume(t *testing.T) {
	for _, tile := range []string{"university_1", "partner_zoo_1"} {
		s := bonusScene(t, "marine")
		s.BonusTiles["5"] = []string{tile}
		if tile == "university_1" {
			s.Players[0].Universities = []string{"hand", "science", "reputation"}
		} else {
			s.Players[0].Partners = []string{"africa", "asia"}
			setAction(&s.Players[0], "association", 4, false) // Third partner gated.
		}
		money, workers := s.Players[0].Money, s.Players[0].Available
		if err := s.gain(&s.Players[0], "conservation", 1); err != nil {
			t.Fatal(err)
		}
		s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Choice: tile})
		if s.Turn != 1 || s.Resolution != nil || len(s.BonusTiles["5"]) != 0 || !contains(s.Players[0].UsedBonusTiles, tile) || s.Players[0].Money != money || s.Players[0].Available != workers {
			t.Fatal("no target reward failed to consume tile/finish without substitution", tile, s.Pending)
		}
		rejectUnchanged(t, s, Command{Kind: "choice", Choice: tile})
	}
}

func TestRemaining28SponsorFourNoTargetDiscardBeforeOrAfter(t *testing.T) {
	for _, after := range []bool{false, true} {
		s := marineSponsorsScene(t, 4, 2, false, "202")
		s.Display = []string{"401", "402", "403", "404", "405", "406"}
		s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
		if after {
			s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
		}
		rejectUnchanged(t, s, Command{Kind: "choice", Discard: []string{"202"}, Slots: []int{0}})
		s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Discard: []string{"202"}})
		if s.Turn != 1 || s.Players[0].Money != 22 || s.Break != 2 || len(s.Players[0].Hand) != 0 || !contains(s.Discard, "202") || s.Display[0] != "401" {
			t.Fatal("discard-only invented a draw, missed income or stranded sponsor action", after, s.Resolution)
		}
	}
	s := marineSponsorsScene(t, 4, 2, false, "202")
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors", Mode: "money"})
	rejectUnchanged(t, s, Command{Kind: "choice", Discard: []string{"202"}})
}

func TestRemaining28NoTargetBoardTilesDoNotBorrowAssociationOneReserve(t *testing.T) {
	for _, tile := range []string{"university_1", "partner_zoo_1"} {
		s := bonusScene(t, "marine")
		s.BonusTiles["5"] = []string{tile}
		s.Players[0].Universities, s.Players[0].Partners = nil, nil
		setAction(&s.Players[0], "association", 4, true)
		s.Players[0].Actions[3].Variant = 1
		for _, id := range []string{"hand", "science", "reputation", "animal"} {
			s.Players[1].Used["university:"+id] = 1
		}
		for _, id := range continentTags {
			s.Players[1].Used["partner:"+id] = 1
		}
		if len(s.developmentOptions(&s.Players[0], "university")) != 0 || len(s.developmentOptions(&s.Players[0], "partner")) != 0 {
			t.Fatal("board fixture contains targets")
		}
		if s.developmentSupplyRemaining("university", "science") == 0 || s.developmentSupplyRemaining("partner", "africa") == 0 {
			t.Fatal("no reserve to distinguish")
		}
		if err := s.gain(&s.Players[0], "conservation", 1); err != nil {
			t.Fatal(err)
		}
		s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Choice: tile})
		if s.Resolution != nil || s.Turn != 1 || len(s.Players[0].Universities) != 0 || len(s.Players[0].Partners) != 0 || !contains(s.Players[0].UsedBonusTiles, tile) {
			t.Fatal("no-target track tile substituted reserve")
		}
	}
}

// A controlled prior building makes the printed reward cell reachable. These
// are separate real Apply action windows, not a claim to a full opening replay.
func remaining28RewardApproach(t *testing.T, p *Player, target Hex) {
	t.Helper()
	if ValidateBuild(p, []Hex{target}, true) == nil {
		return
	}
	for _, cell := range boardFor(p) {
		if cell.Terrain == "land" && cell.Bonus == "" && adjacent(cell.Hex, target) && !covered(p, cell.Hex) {
			p.Enclosures = append(p.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: []Hex{cell.Hex}})
			return
		}
	}
	t.Fatal("no controlled prior building beside reward", target)
}

func TestRemaining28Map12ActualBuildDrawsObjectiveAndDiscardsOldOrNew(t *testing.T) {
	for _, discardNew := range []bool{false, true} {
		s := mapped(t, "12")
		s.Players[0].Money = 20
		setAction(&s.Players[0], "build", 1, true)
		remaining28RewardApproach(t, &s.Players[0], Hex{7, 1})
		old := append([]string{}, s.Players[0].Objectives...)
		oldDeck := append([]string{}, s.ObjectiveDeck...)
		s = applyOK(t, s, Command{Kind: "action", Action: "build", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{7, 1}}}}})
		s = chooseEffect(t, s, "adapt")
		if s.Resolution.Input.Kind != "adapt" || s.Resolution.Input.Count != 1 || len(s.Players[0].Objectives) != len(old)+1 || len(s.ObjectiveDeck) != len(oldDeck)-1 {
			t.Fatal("map12 did not draw exactly one final scoring card", s.Resolution.Input)
		}
		card := old[0]
		if discardNew {
			card = s.Players[0].Objectives[len(old)]
		}
		rejectUnchanged(t, s, Command{Kind: "choice"})
		rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{old[0], card}})
		s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Cards: []string{card}})
		if len(s.Players[0].Objectives) != len(old) || contains(s.Players[0].Objectives, card) || !contains(s.ObjectiveDiscard, card) || s.Turn != 1 || s.Resolution != nil || s.Players[0].Money != 18 {
			t.Fatal("map12 adaptation did not finish its real build action", s.Pending)
		}
	}
}

func TestRemaining28T1ActualBuildScavengesOnlyDiscardAndRestoresOthers(t *testing.T) {
	for _, count := range []int{0, 1, 2, 5} {
		s := mapped(t, "T1")
		s.Players[0].Money = 20
		setAction(&s.Players[0], "build", 1, true)
		remaining28RewardApproach(t, &s.Players[0], Hex{3, 0})
		pool := []string{"401", "402", "403", "404", "405"}[:count]
		s.Discard = append([]string{}, pool...)
		deck := append([]string{}, s.Deck...)
		s = applyOK(t, s, Command{Kind: "action", Action: "build", Buildings: []Building{{Kind: "pavilion", Cells: []Hex{{3, 0}}}}})
		s = chooseEffect(t, s, "scavenging")
		if count == 0 {
			if s.Resolution != nil || s.Turn != 1 {
				t.Fatal("empty scavenging did not complete")
			}
			continue
		}
		in := s.Resolution.Input
		if in.Kind != "scavenging" || len(in.Cards) != min(3, count) || len(s.Discard) != max(0, count-3) {
			t.Fatal("wrong discard sample", in)
		}
		rejectUnchanged(t, s, Command{Kind: "choice", Cards: []string{"missing"}})
		chosen := in.Cards[0]
		s = applyOK(t, restoreAssociationState(t, s), Command{Kind: "choice", Cards: []string{chosen}})
		if s.Turn != 1 || s.Resolution != nil || !reflect.DeepEqual(s.Deck, deck) || !reflect.DeepEqual(s.Players[0].Hand, []string{chosen}) || len(s.Discard) != count-1 || contains(s.Discard, chosen) {
			t.Fatal("T1 drew deck/lost unchosen cards/failed completion")
		}
		for _, id := range pool {
			if id != chosen && !contains(s.Discard, id) {
				t.Fatal("lost discarded card", id)
			}
		}
	}
}
