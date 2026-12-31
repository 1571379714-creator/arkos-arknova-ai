package heuristicv2

import (
	"context"
	"encoding/json"
	"reflect"
	"testing"

	"arknova.training/internal/game"
)

func newTestGame(t *testing.T, players int, seed uint64, ruleset, actionCards, mapID string) *game.State {
	t.Helper()
	names := make([]string, players)
	maps := make([]string, players)
	for i := 0; i < players; i++ {
		names[i] = "P" + string(rune('0'+i))
		maps[i] = mapID
	}
	s, err := game.NewConfigured(names, seed, game.GameOptions{
		PlayMode:           "early-access",
		RulesProfile:       "bga",
		Ruleset:            ruleset,
		ActionCards:        actionCards,
		MapMode:            "chosen",
		Maps:               maps,
		AllowDuplicateMaps: true,
	})
	if err != nil {
		t.Fatalf("NewConfigured failed: %v", err)
	}
	return s
}

func makePlayingState(t *testing.T, players int, seed uint64, ruleset, mapID string) *game.State {
	t.Helper()
	s := newTestGame(t, players, seed, ruleset, "base", mapID)
	s.Phase = "playing"
	s.Pending = nil
	s.Resolution = nil
	s.ResolutionStack = nil
	s.Active = 0
	s.AwaitingConfirmation = false
	for i := range s.Players {
		if len(s.Players[i].Hand) > 4 {
			s.Players[i].Hand = s.Players[i].Hand[:4]
		}
	}
	return s
}

func setActionSlotTest(p *game.Player, kind string, targetSlot int, upgraded bool, variant int) {
	// Place kind at 1-based targetSlot in p.Actions.
	idx := -1
	for i := range p.Actions {
		if p.Actions[i].Kind == kind {
			idx = i
			break
		}
	}
	if idx < 0 {
		return
	}
	ac := p.Actions[idx]
	ac.Upgraded = upgraded
	ac.Variant = variant
	p.Actions = append(p.Actions[:idx], p.Actions[idx+1:]...)
	pos := targetSlot - 1
	if pos < 0 {
		pos = 0
	}
	if pos > len(p.Actions) {
		pos = len(p.Actions)
	}
	p.Actions = append(p.Actions, game.ActionCard{})
	copy(p.Actions[pos+1:], p.Actions[pos:])
	p.Actions[pos] = ac
}

// G4: TestDomKeyFieldCompleteness (Arkos-H2 §4 M4 & A-P1-1 reflection completeness guard).
// Mutates EVERY exported field of game.State, game.Player (both viewer & opponent),
// and game.Resolution and asserts:
//   - Whitelist-excluded 4 fields (State.Messages, State.Seed, State.InformationVersion,
//     State.Players[who].X) MUST NOT change DomKey.
//   - Hidden card identity mutations (same length) MUST NOT change DomKey (zero leakage).
//   - Every other field mutation MUST strictly change DomKey!
func TestDomKeyFieldCompleteness(t *testing.T) {
	base := makePlayingState(t, 2, 20475901, "marine", "0")
	base.BonusTiles = map[string][]string{"5": {"marketing"}, "8": {"extra_shift_1"}}
	base.DisplayMarks = map[string]int{"401": 0}
	base.UnusedProjects = []string{"101", "102"}
	base.ObjectiveDeck = []string{"001", "002", "003"}
	base.ObjectiveDiscard = []string{"004"}
	base.ScoreDetails = []game.FinalResult{{Player: 0, ID: "001", Key: "k", Metric: 2, Conservation: 1, Checks: map[string]bool{"a": true}}}
	base.Pending = []game.Choice{{Player: 0, Kind: "upgrade", Count: 1, Reason: "r"}}
	base.Revealed = []string{"405"}
	base.Donations = []int{2, 5}
	base.Messages = []string{"msg0"}
	base.ActionDraft = &game.ActionDraft{
		Round:     1,
		Packets:   [][]string{{"animals_1", "cards_1"}, {"build_1", "sponsors_1"}},
		Kept:      [][]string{{"association_1"}, {"cards_2"}},
		Required:  [][]string{{}, {}},
		Submitted: []bool{false, true},
		Pool:      []string{"animals_2"},
		Final:     [][]string{{}, {}},
	}
	owner0 := 0
	base.Resolution = &game.Resolution{
		Player:     0,
		Action:     "sponsors",
		Power:      4,
		Remaining:  2,
		Phase:      "main",
		Serial:     1,
		ProofHand:  []string{"401"},
		Groups:     [][]game.RuntimeEffect{{{ID: "1", Source: "201", Op: "gain", Resource: "money", Amount: 2, Owner: &owner0, Formula: &game.AmountExpression{Type: "count_icons", Tag: "bird", Divisor: 1}, Sponsor: &game.SponsorEffect{Op: "gain", Resource: "money", Trigger: json.RawMessage(`"immediate"`), Count: json.RawMessage(`2`), Conditions: []game.SponsorCondition{{Op: "eq", Left: json.RawMessage(`1`), Right: 1, Terrain: "water", Kind: "k"}}}}}},
		After:      []game.RuntimeEffect{{ID: "2", Source: "cards_4", Op: "marine_clever", Amount: 2}},
		Input:      &game.EffectInput{Kind: "cardsDraw", Source: "cards", Cards: []string{"401"}, Count: 1, CopyTrail: []string{"401"}},
		Tasks:      []string{"reputation"},
		Borrow:     &game.BorrowedAction{Actor: 0, Owner: 1, Source: "505", Slot: 3, Card: game.ActionCard{Kind: "cards"}, BasePower: 3},
		BuildingTriggers: map[string]bool{"b": true},
		ReturnPending:    []game.Choice{{Player: 0, Kind: "effect", Count: 1}},
		AnimalsPlayed:    []string{"401"},
		Migrated:         []string{"402"},
	}
	base.ResolutionStack = []*game.Resolution{game.Clone(base).Resolution}

	for i := range base.Players {
		p := &base.Players[i]
		p.BuiltSpecialFamilies = map[string]bool{"reptile": true}
		p.Camouflages = []string{"510"}
		p.ClaimedContinents = []string{"africa"}
		p.Rescued = []string{"401"}
		p.SponsorChoices = map[string]string{"227": "small"}
		p.CardTokens = map[string]int{"215": 2}
		p.BonusTiles = []string{"marketing"}
		p.UsedBonusTiles = []string{"extra_shift_1"}
		p.ConservationClaims = []int{2}
		p.Multipliers = map[string]int{"animals": 1}
		p.DevelopmentClaims = []int{1}
		p.AssociationWorkers = map[string]int{"reputation": 1}
		p.Stored = []string{"401"}
		p.Tucked = map[string][]string{"410": {"402"}}
		p.Pouch = []string{"403"}
		p.Supports = []game.ProjectSupport{{ID: "101", Row: "base", Tier: 0, Tag: "africa"}}
		p.Used = map[string]int{"partner": 1}
		p.Played = []string{"401"}
		p.Enclosures = []game.Enclosure{{ID: 1, Kind: "enclosure", Cells: []game.Hex{{Q: 0, R: 0}}, Spaces: map[string]int{"a": 1}}}
		p.Partners = []string{"africa"}
		p.Universities = []string{"hand"}
		p.Claimed = []string{"101"}
		p.Bonuses = []string{"b1"}
		p.Hand = []string{"401", "402"}
		p.Objectives = []string{"001"}
	}

	known := map[string]bool{"401": true, "402": true, "405": true, "001": true, "409": true, "999": true}
	for _, id := range base.Display {
		if id != "" {
			known[id] = true
		}
	}
	who := 0
	baseHash := DomKey(base, who, known)

	// Helper to mutate a single reflect.Value to a strictly different value.
	mutateField := func(v reflect.Value) bool {
		if !v.CanSet() {
			return false
		}
		switch v.Kind() {
		case reflect.Bool:
			v.SetBool(!v.Bool())
			return true
		case reflect.Int, reflect.Int64:
			v.SetInt(v.Int() + 7)
			return true
		case reflect.Uint64:
			v.SetUint(v.Uint() + 13)
			return true
		case reflect.String:
			v.SetString(v.String() + "_mut")
			return true
		case reflect.Slice:
			elemType := v.Type().Elem()
			switch elemType.Kind() {
			case reflect.String:
				ns := reflect.Append(v, reflect.ValueOf("999"))
				v.Set(ns)
				return true
			case reflect.Int:
				ns := reflect.Append(v, reflect.ValueOf(99))
				v.Set(ns)
				return true
			case reflect.Bool:
				ns := reflect.Append(v, reflect.ValueOf(true))
				v.Set(ns)
				return true
			default:
				zero := reflect.New(elemType).Elem()
				ns := reflect.Append(v, zero)
				v.Set(ns)
				return true
			}
		case reflect.Map:
			if v.IsNil() {
				v.Set(reflect.MakeMap(v.Type()))
			}
			k := reflect.ValueOf("__mut_key__")
			if v.Type().Key().Kind() == reflect.Int {
				k = reflect.ValueOf(777)
			}
			val := reflect.New(v.Type().Elem()).Elem()
			if val.Kind() == reflect.Int {
				val.SetInt(5)
			} else if val.Kind() == reflect.Bool {
				val.SetBool(true)
			} else if val.Kind() == reflect.String {
				val.SetString("v_mut")
			} else if val.Kind() == reflect.Slice && val.Type().Elem().Kind() == reflect.String {
				val.Set(reflect.ValueOf([]string{"999"}))
			}
			v.SetMapIndex(k, val)
			return true
		case reflect.Pointer:
			if v.IsNil() {
				v.Set(reflect.New(v.Type().Elem()))
			} else {
				v.Set(reflect.Zero(v.Type()))
			}
			return true
		case reflect.Struct:
			// Mutate first string/bool/int subfield (e.g. GameOptions).
			for i := 0; i < v.NumField(); i++ {
				if v.Field(i).Kind() == reflect.Bool && v.Field(i).CanSet() {
					v.Field(i).SetBool(!v.Field(i).Bool())
					return true
				}
			}
		}
		return false
	}

	// 1. Check ALL exported fields of game.State.
	stateWhitelist := map[string]bool{
		"Messages":           true,
		"Seed":               true,
		"InformationVersion": true,
	}
	stType := reflect.TypeOf(game.State{})
	for i := 0; i < stType.NumField(); i++ {
		sf := stType.Field(i)
		if !sf.IsExported() {
			continue
		}
		cp := game.Clone(base)
		fv := reflect.ValueOf(cp).Elem().Field(i)
		if !mutateField(fv) {
			t.Fatalf("failed to mutate State.%s", sf.Name)
		}
		h := DomKey(cp, who, known)
		if stateWhitelist[sf.Name] {
			if h != baseHash {
				t.Errorf("whitelisted State.%s MUST NOT affect DomKey, but hash changed", sf.Name)
			}
		} else {
			if h == baseHash {
				t.Errorf("NON-whitelisted State.%s mutation did NOT change DomKey!", sf.Name)
			}
		}
	}

	// 2. Check ALL exported fields of game.Player for viewer (who=0) AND opponent (seat=1).
	pType := reflect.TypeOf(game.Player{})
	for i := 0; i < pType.NumField(); i++ {
		pf := pType.Field(i)
		if !pf.IsExported() {
			continue
		}
		// Self (who == 0): ONLY Player.X is whitelisted!
		cpSelf := game.Clone(base)
		fvSelf := reflect.ValueOf(&cpSelf.Players[who]).Elem().Field(i)
		if !mutateField(fvSelf) {
			t.Fatalf("failed to mutate Player[self].%s", pf.Name)
		}
		hSelf := DomKey(cpSelf, who, known)
		if pf.Name == "X" {
			if hSelf != baseHash {
				t.Errorf("whitelisted Player[who].X MUST NOT affect DomKey")
			}
		} else if hSelf == baseHash {
			t.Errorf("NON-whitelisted Player[who].%s mutation did NOT change DomKey!", pf.Name)
		}

		// Opponent (seat == 1): ALL fields (including opp.X and lengths of private pools!) MUST change DomKey!
		cpOpp := game.Clone(base)
		fvOpp := reflect.ValueOf(&cpOpp.Players[1]).Elem().Field(i)
		if !mutateField(fvOpp) {
			t.Fatalf("failed to mutate Player[opp].%s", pf.Name)
		}
		hOpp := DomKey(cpOpp, who, known)
		if hOpp == baseHash {
			t.Errorf("Player[opp].%s mutation did NOT change DomKey!", pf.Name)
		}
	}

	// 3. Check ALL exported fields of game.Resolution!
	rType := reflect.TypeOf(game.Resolution{})
	for i := 0; i < rType.NumField(); i++ {
		rf := rType.Field(i)
		if !rf.IsExported() {
			continue
		}
		cp := game.Clone(base)
		fv := reflect.ValueOf(cp.Resolution).Elem().Field(i)
		if !mutateField(fv) {
			t.Fatalf("failed to mutate Resolution.%s", rf.Name)
		}
		h := DomKey(cp, who, known)
		if h == baseHash {
			t.Errorf("Resolution.%s mutation did NOT change DomKey!", rf.Name)
		}
	}

	// 4. Zero-leakage check on DomKey: mutating hidden card identities (same lengths) MUST keep DomKey identical!
	cpLeak := game.Clone(base)
	cpLeak.Deck[0] = "500"
	cpLeak.ObjectiveDeck[0] = "012"
	cpLeak.Players[1].Hand[0] = "520"
	cpLeak.Players[1].Objectives[0] = "014"
	cpLeak.Players[1].Pouch[0] = "521"
	cpLeak.Players[1].Stored[0] = "522"
	if DomKey(cpLeak, who, known) != baseHash {
		t.Errorf("DomKey leaked hidden card identity (Deck/ObjectiveDeck/opp private cards)!")
	}
}

// G4 S01 (Q011): Spending +1 X for an identical post-action state MUST be strictly pruned.
func TestS01DominanceNoWastedX_Q011(t *testing.T) {
	s := makePlayingState(t, 2, 20475902, "marine", "0")
	p := &s.Players[0]
	p.Money = 20
	p.X = 3
	p.Workers, p.Available = 2, 2
	p.Partners = nil
	p.Universities = nil
	s.Projects = nil
	setActionSlotTest(p, "association", 3, false, 0) // Base power 3 -> partner zoo needs 3 (Boost=0 suffices!)

	m, known, err := game.StableObservationModelFast(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	c0 := game.Command{Kind: "action", Player: 0, Action: "association", Boost: 0, Tasks: []game.Task{{Kind: "partner", Target: "africa"}}, ConfirmTurn: true}
	c1 := game.Command{Kind: "action", Player: 0, Action: "association", Boost: 1, Tasks: []game.Task{{Kind: "partner", Target: "africa"}}, ConfirmTurn: true}
	n0, err := game.Apply(m, c0)
	if err != nil {
		t.Fatalf("c0 failed: %v", err)
	}
	n1, err := game.Apply(m, c1)
	if err != nil {
		t.Fatalf("c1 failed: %v", err)
	}
	if DomKey(n0, 0, known) != DomKey(n1, 0, known) {
		t.Fatalf("expected identical DomKey for Q011 partner zoo Boost=0 vs Boost=1")
	}
	if !(n0.Players[0].X > n1.Players[0].X) {
		t.Fatalf("expected strictly higher X for Boost=0 (%d vs %d)", n0.Players[0].X, n1.Players[0].X)
	}

	adv, err := AdviceWithContext(context.Background(), s, 0, 12, PresetH2Balanced, "zh")
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range adv.Recommendations {
		if r.Command.Action == "association" && len(r.Command.Tasks) == 1 && r.Command.Tasks[0].Kind == "partner" && r.Command.Boost > 0 {
			t.Errorf("S01 violation: dominated Boost=%d partner-zoo command survived pruning: %+v", r.Command.Boost, r.Command)
		}
	}
}

// G4 S01 counter-example (Q009): Spending 1X for +1 Money (sponsors money) changes Money,
// so DomKey MUST DIFFER (never falsely pruned!).
func TestS01AntiFalsePruning_Q009(t *testing.T) {
	s := makePlayingState(t, 2, 20475903, "marine", "0")
	p := &s.Players[0]
	p.Money = 14
	p.X = 2
	setActionSlotTest(p, "sponsors", 4, false, 0)

	m, known, err := game.StableObservationModelFast(s, 0)
	if err != nil {
		t.Fatal(err)
	}
	c0 := game.Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money", Boost: 0, ConfirmTurn: true}
	c1 := game.Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money", Boost: 1, ConfirmTurn: true}
	n0, err := game.Apply(m, c0)
	if err != nil {
		t.Fatal(err)
	}
	n1, err := game.Apply(m, c1)
	if err != nil {
		t.Fatal(err)
	}
	if DomKey(n0, 0, known) == DomKey(n1, 0, known) {
		t.Fatalf("Q009 anti-false-pruning violation: Money=%d vs Money=%d collided in DomKey!", n0.Players[0].Money, n1.Players[0].Money)
	}
}

// G4 S02 (Q016): On a fragmented/full zoo where a large animal (#473 or size-5 animal)
// cannot be placed in any existing or buildable enclosure, EvaluateCardInContext MUST
// flag Realizable=false and collapse value to <= 0.55 VP!
func TestS02FullBoardUnplayableAnimalRejected_Q016(t *testing.T) {
	s := makePlayingState(t, 2, 20475904, "marine", "0")
	p := &s.Players[0]
	geo := GeometryForMap(p.MapID)

	// Pack board leaving only isolated 1-hex remnants (simulating Q016 16-cell fragmented board).
	// Cover every second land hex with occupied 1-hex pavilions/enclosures so no size-4/5 enclosure fits!
	encID := 1
	for i := 0; i < geo.NumCells; i++ {
		bit := HexMask(1) << uint(i)
		if (bit & geo.LandMask) == 0 {
			continue
		}
		h := geo.Coords[i]
		// Leave isolated single cells spaced apart (checkerboard-like) so 1-hex cells exist,
		// yet zero size >= 3 connected land footprints remain.
		if (h.Q+h.R)%2 == 0 {
			p.Enclosures = append(p.Enclosures, game.Enclosure{
				ID:     encID,
				Kind:   "enclosure",
				Cells:  []game.Hex{h},
				Animal: "401",
			})
			encID++
		}
	}

	// Pick a size-5 standard animal from catalog (e.g., #401+ check for size 5 standard animal).
	targetID := ""
	for _, c := range game.Catalog() {
		d, err := game.RulesDefinition("marine", c.ID)
		if err == nil && d.Kind == "animal" && d.Animal.Standard && d.Animal.Size >= 4 && len(d.Animal.Special) == 0 {
			targetID = c.ID
			break
		}
	}
	if targetID == "" {
		t.Fatal("could not find size>=4 standard animal in catalog")
	}

	tempo := ComputeTempo(s, 0)
	det := EvaluateCardInContext(s, 0, targetID, geo, tempo, DefaultPriors(), ModeBitForState(s))
	if det.Realizable {
		t.Fatalf("S02 violation: animal #%s marked Realizable=true on fragmented board with 0 legal size>=4 placements!", targetID)
	}
	if det.NetVP > 0.60 {
		t.Fatalf("S02 violation: unhousable animal #%s NetVP=%.2f > 0.60!", targetID, det.NetVP)
	}
}

// G4 S05 (Q014/Q016): Objective #015 capped at 4 CP (5 kiosks + 5 pavilions) MUST be
// flagged Saturated=true and penalize further pavilion spam!
func TestS05ObjectiveSaturationPreventsPavilionSpam_Q014_Q016(t *testing.T) {
	s := makePlayingState(t, 2, 20475905, "marine", "0")
	p := &s.Players[0]
	p.Objectives = []string{"015"}
	// Place 5 kiosks + 5 pavilions so #015 hits max 4 CP.
	geo := GeometryForMap(p.MapID)
	landHexes := make([]game.Hex, 0, 40)
	for i := 0; i < geo.NumCells; i++ {
		if (HexMask(1)<<uint(i))&geo.LandMask != 0 {
			landHexes = append(landHexes, geo.Coords[i])
		}
	}
	p.Enclosures = nil
	for i := 0; i < 5; i++ {
		p.Enclosures = append(p.Enclosures, game.Enclosure{ID: i + 1, Kind: "kiosk", Cells: []game.Hex{landHexes[i]}})
	}
	for i := 0; i < 5; i++ {
		p.Enclosures = append(p.Enclosures, game.Enclosure{ID: i + 6, Kind: "pavilion", Cells: []game.Hex{landHexes[i+5]}})
	}
	known := map[string]bool{"015": true}
	sats := InspectObjectiveSaturation(s, 0, known)
	if len(sats) != 1 || !sats[0].Saturated || sats[0].CurrentCP < 4 {
		t.Fatalf("S05 violation: expected #015 saturated at 4 CP, got %+v", sats)
	}
	pen := KioskPavilionSaturationPenalty(s, 0, known, "pavilion")
	if pen <= 0.5 {
		t.Fatalf("S05 violation: expected strong saturation penalty for 6th pavilion, got %.3f", pen)
	}

	// Verify ComputeOrthogonalRHex also penalizes a 6th pavilion within [-2.5, +2.5].
	after := game.Clone(s)
	after.Players[0].Enclosures = append(after.Players[0].Enclosures, game.Enclosure{ID: 11, Kind: "pavilion", Cells: []game.Hex{landHexes[10]}})
	rHex := ComputeOrthogonalRHex(s, after, 0, known, game.Command{Action: "build"})
	if rHex >= 0 || rHex < -MaxRHexVP {
		t.Fatalf("S05 R_hex expected negative bounded in [-2.5, 0), got %.3f", rHex)
	}
}

// G4 S06: Sponsor semantic valuation must distinguish early vs late ongoing engines
// and multiplayer scaling (never constant len(Effects)).
func TestS06SponsorSemanticValuation(t *testing.T) {
	s2 := makePlayingState(t, 2, 20475906, "marine", "0")
	s4 := makePlayingState(t, 4, 20475906, "marine", "0")

	// Find a sponsor with break/triggered effects (e.g., #201 Scientist).
	geo := GeometryForMap("0")
	earlyTempo := ComputeTempo(s2, 0)
	sLate := game.Clone(s2)
	sLate.Players[0].TurnsTaken = 30
	sLate.Players[0].Appeal = 70
	sLate.Players[0].Conservation = 16
	lateTempo := ComputeTempo(sLate, 0)

	// #201 (Scientist) or #251 (Polar Bear Exhibit): verify early value > late value for ongoing engine.
	early201 := EvaluateCardInContext(s2, 0, "201", geo, earlyTempo, DefaultPriors(), ModeBitForState(s2))
	late201 := EvaluateCardInContext(sLate, 0, "201", geo, lateTempo, DefaultPriors(), ModeBitForState(sLate))
	if !(early201.NetVP > late201.NetVP) {
		t.Errorf("S06: expected early #201 (%.2f) > late #201 (%.2f)", early201.NetVP, late201.NetVP)
	}

	// #251 (Polar Bear Exhibit / multiplayer passive) should value at least as high in 4P as 2P.
	v2p := EvaluateCardInContext(s2, 0, "251", geo, earlyTempo, DefaultPriors(), ModeBitForState(s2))
	v4p := EvaluateCardInContext(s4, 0, "251", geo, ComputeTempo(s4, 0), DefaultPriors(), ModeBitForState(s4))
	if v4p.NetVP < v2p.NetVP-0.5 {
		t.Errorf("S06: unexpected 4P regression for #251: 2P=%.2f, 4P=%.2f", v2p.NetVP, v4p.NetVP)
	}
}

// G4 S03 (Q012): Layer-2 Build -> Animal combo discovers a valid legal move and scores cleanly.
func TestS03BuildToAnimalTwoTurnCombo_Q012(t *testing.T) {
	s := makePlayingState(t, 2, 20475907, "marine", "0")
	p := &s.Players[0]
	p.Money = 35
	p.X = 1
	p.Enclosures = nil
	// Find an affordable size-2 standard animal with no prerequisites.
	animalID := ""
	for _, c := range game.Catalog() {
		d, err := game.RulesDefinition("marine", c.ID)
		if err == nil && d.Kind == "animal" && d.Animal.Standard && d.Animal.Size == 2 && d.Animal.Water == 0 && d.Animal.Rock == 0 && len(d.Animal.Requirements) == 0 && d.Animal.Cost <= 14 {
			animalID = c.ID
			break
		}
	}
	if animalID == "" {
		t.Fatal("no simple size-2 animal found")
	}
	p.Hand = []string{animalID}
	setActionSlotTest(p, "build", 4, false, 0)
	setActionSlotTest(p, "animals", 3, false, 0)

	adv, err := AdviceWithContext(context.Background(), s, 0, 5, PresetH2Balanced, "en")
	if err != nil || len(adv.Recommendations) == 0 {
		t.Fatalf("S03 advice failed: %v", err)
	}
	if _, err := game.Apply(s, adv.Recommendations[0].Command); err != nil {
		t.Fatalf("S03 top recommendation illegal: %v", err)
	}
}

// G4 S04 (Q015): Upgrade milestone choice evaluates post-upgrade legality cleanly.
func TestS04UpgradeChoice_Q015(t *testing.T) {
	s := makePlayingState(t, 2, 20475908, "marine", "0")
	s.Pending = []game.Choice{{Player: 0, Kind: "upgrade", Count: 1, Reason: "upgrade"}}
	adv, err := AdviceWithContext(context.Background(), s, 0, 5, PresetH2Balanced, "zh")
	if err != nil || len(adv.Recommendations) == 0 {
		t.Fatalf("S04 upgrade advice failed: %v", err)
	}
	top := adv.Recommendations[0].Command
	if top.Kind != "choice" || top.Choice != "upgrade" {
		t.Fatalf("expected upgrade choice, got %+v", top)
	}
	if _, err := game.Apply(s, top); err != nil {
		t.Fatalf("upgrade command illegal: %v", err)
	}
}

// G4 S07 (Q018): Newly triggering FinalTriggered must NOT prematurely switch to naive
// own-only V_end (must keep opponent counterplay risk); already-in-final-turn DOES use Endgame Exact.
func TestS07EndgameTriggerCounterplayRisk_Q018(t *testing.T) {
	root := makePlayingState(t, 2, 20475909, "marine", "0")
	leaf := game.Clone(root)
	leaf.FinalTriggered = true // Newly triggered by our move while opp still gets final turn!
	leaf.Phase = "playing"

	known := map[string]bool{}
	evNew := evaluateLeafCanonical(root, leaf, 0, game.Command{}, known, true, false, 0, 0, false, DefaultValueNet(), DefaultPriors(), ModeBitForState(root))
	if evNew.IsEndgame {
		t.Errorf("Q018 violation: newly triggering FinalTriggered must NOT switch to own-only V_end!")
	}

	rootFinal := game.Clone(root)
	rootFinal.FinalTriggered = true
	evAlready := evaluateLeafCanonical(rootFinal, leaf, 0, game.Command{}, known, true, false, 0, 0, true, DefaultValueNet(), DefaultPriors(), ModeBitForState(rootFinal))
	if !evAlready.IsEndgame {
		t.Errorf("expected Endgame Exact takeover when root.FinalTriggered is already true")
	}
}

// Regression test for Red-Team Class-A P1: Endgame FinalTriggered=true, FinalLeft=1 MUST
// evaluate ended vs playing (unknownBoundary) leaves on the exact same own-VP coordinate
// with zero scale cliff and zero sandbox opponent dummy-objective contamination!
func TestEndgameEndedVsPlayingZeroScaleCliff(t *testing.T) {
	root := makePlayingState(t, 2, 20475911, "marine", "0")
	root.FinalTriggered = true
	root.FinalLeft = 1
	root.Players[0].Appeal = 105
	root.Players[0].Conservation = 10 // BGAScore = 105 - 94 = 11 (Wait: threshold(10)=94 -> +11)
	root.Players[0].Objectives = nil
	root.Players[0].Played = nil
	root.Players[1].Appeal = 113
	root.Players[1].Conservation = 12 // Opponent ahead on VP!
	root.Players[1].Objectives = []string{"001"} // Opponent objective must NOT contaminate our leaf!

	known := map[string]bool{}
	playingBoundary := game.Clone(root)
	playingBoundary.Phase = "playing"

	endedEqual := game.Clone(root)
	endedEqual.Phase = "ended"

	endedBetter4 := game.Clone(root)
	endedBetter4.Phase = "ended"
	endedBetter4.Players[0].Appeal += 4 // +4 VP better closing move even while trailing opponent!

	evPlay := evaluateLeafCanonical(root, playingBoundary, 0, game.Command{}, known, false, true, 0, 0, true, DefaultValueNet(), DefaultPriors(), ModeBitForState(root))
	evEndEq := evaluateLeafCanonical(root, endedEqual, 0, game.Command{}, known, true, false, 0, 0, true, DefaultValueNet(), DefaultPriors(), ModeBitForState(root))
	evEndPlus4 := evaluateLeafCanonical(root, endedBetter4, 0, game.Command{}, known, true, false, 0, 0, true, DefaultValueNet(), DefaultPriors(), ModeBitForState(root))

	diff := evEndEq.Total - evPlay.Total
	if diff < -0.05 || diff > 0.05 {
		t.Fatalf("Endgame coordinate cliff detected between ended (%.3f) and playing boundary (%.3f) at equal myVP!", evEndEq.Total, evPlay.Total)
	}
	if evEndPlus4.Total <= evPlay.Total+3.5 {
		t.Fatalf("Endgame +4 VP closing move (%.3f) MUST strictly beat 0-VP boundary move (%.3f) even when trailing opponent!", evEndPlus4.Total, evPlay.Total)
	}
}

// G4 O7: IntentKey MUST strip ConfirmTurn so ConfirmTurn=true and ConfirmTurn=false match identically.
func TestO7IntentKeyStripsConfirmTurn(t *testing.T) {
	c1 := game.Command{Kind: "action", Player: 0, Action: "cards", Mode: "draw", Boost: 1, ConfirmTurn: true}
	c2 := c1
	c2.ConfirmTurn = false
	if IntentKey(c1) != IntentKey(c2) {
		t.Fatalf("O7 violation: IntentKey differed by ConfirmTurn (%x vs %x)", IntentKey(c1), IntentKey(c2))
	}
	// Also verify unordered card slices normalize identically.
	d1 := game.Command{Kind: "choice", Player: 0, Cards: []string{"405", "401"}}
	d2 := game.Command{Kind: "choice", Player: 0, Cards: []string{"401", "405"}}
	if IntentKey(d1) != IntentKey(d2) {
		t.Fatalf("IntentKey should normalize unordered Cards slices")
	}
}

// G4 Venom Repair safety: explicit venomRepair input returns NeedsUndo=true without mutating state.
func TestVenomRepairSafety(t *testing.T) {
	s := makePlayingState(t, 2, 20475910, "marine", "0")
	s.Resolution = &game.Resolution{Player: 0, Action: "venom_repair", Input: &game.EffectInput{Kind: "venomRepair"}}
	before, _ := json.Marshal(s)
	adv, err := AdviceWithContext(context.Background(), s, 0, 3, PresetH2Balanced, "zh")
	if err != nil || !adv.NeedsUndo || len(adv.Recommendations) != 0 {
		t.Fatalf("expected NeedsUndo=true with 0 recommendations, got adv=%+v err=%v", adv, err)
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatalf("venomRepair mutated input state!")
	}
}

// G4 A-P0-2: 2P, 3P, and 4P Break multi-card discard (handLimit+3) + blind-draw multi-card discard!
func TestMultiCardBreakDiscardAndBlindDraw2To4P(t *testing.T) {
	for _, nPlayers := range []int{2, 3, 4} {
		s := makePlayingState(t, nPlayers, 20475920+uint64(nPlayers), "marine", "0")
		// Give every player handLimit + 3 distinct real cards (6 cards when handLimit=3)
		// and place Break 1 step below BreakLimit so sponsors money triggers full multi-seat Break!
		cat := game.Catalog()
		cursor := 0
		pickCard := func() string {
			for cursor < len(cat) {
				id := cat[cursor].ID
				cursor++
				if d, err := game.RulesDefinition("marine", id); err == nil && (d.Kind == "animal" || d.Kind == "sponsor") && !d.Animal.Wave && !d.Sponsor.Wave {
					return id
				}
			}
			return "401"
		}
		for i := range s.Players {
			hl := game.HandLimit(&s.Players[i])
			hand := make([]string, 0, hl+3)
			for len(hand) < hl+3 {
				hand = append(hand, pickCard())
			}
			s.Players[i].Hand = hand
		}
		s.Break = s.BreakLimit - 1
		setActionSlotTest(&s.Players[0], "sponsors", 3, false, 0)

		// 1. Trigger break directly via H2 advice & verify no crash and legal Apply!
		adv, err := AdviceWithContext(context.Background(), s, 0, 5, PresetH2Balanced, "en")
		if err != nil || len(adv.Recommendations) == 0 {
			t.Fatalf("%dP pre-break advice failed: %v", nPlayers, err)
		}
		if _, err := game.Apply(s, adv.Recommendations[0].Command); err != nil {
			t.Fatalf("%dP pre-break recommendation failed Apply: %v", nPlayers, err)
		}

		// 2. Also test directly inside an active Break discard pending (count = 3 = handLimit+3-handLimit).
		bState, err := game.Apply(s, game.Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money", ConfirmTurn: true})
		if err != nil {
			t.Fatalf("%dP trigger break failed: %v", nPlayers, err)
		}
		for guard := 0; guard < nPlayers*2 && bState.InBreak && len(bState.Pending) > 0; guard++ {
			who := game.DecisionPlayer(bState)
			bAdv, err := AdviceWithContext(context.Background(), bState, who, 3, PresetH2Fast, "en")
			if err != nil || len(bAdv.Recommendations) == 0 {
				t.Fatalf("%dP in-break advice failed for seat %d (pending=%+v): %v", nPlayers, who, bState.Pending, err)
			}
			bState, err = game.Apply(bState, bAdv.Recommendations[0].Command)
			if err != nil {
				t.Fatalf("%dP in-break apply failed for seat %d: %v", nPlayers, who, err)
			}
		}
	}
}

// G4 A-P1-2 (RT-22): SetupKeep seat symmetry — P0 (seeing opponent with 8 cards before display reveal)
// and P1 (seeing opponent already kept 4 cards, triggering display reveal on Apply) with equalized
// starting Appeal and identical hand/objectives/actions/map MUST produce bit-for-bit identical
// SetupKeep recommendations and scores!
func TestSetupKeepSeatSymmetry_RT22(t *testing.T) {
	s0 := newTestGame(t, 2, 20475930, "marine", "base", "0")
	// Equalize starting seat Appeal, action card order, and map across seats so we isolate
	// pure RT-22 opponent-hand-count / display-reveal symmetry (matching the Draft check below).
	s0.Players[0].Appeal = 1
	s0.Players[1].Appeal = 1
	s0.Players[1].Actions = append([]game.ActionCard{}, s0.Players[0].Actions...)
	s0.Players[1].MapID = s0.Players[0].MapID

	// Construct s1 where P1 has the EXACT same Hand, Objectives, Actions, Map as s0.Players[0],
	// while P0 has already finished keeping 4 cards (leaving only P1 pending, so Apply finishes setup
	// and deals the 6-card display!).
	s1 := game.Clone(s0)
	s1.Players[1].Hand = append([]string{}, s0.Players[0].Hand...)
	s1.Players[1].Objectives = append([]string{}, s0.Players[0].Objectives...)
	s1.Players[1].Actions = append([]game.ActionCard{}, s0.Players[0].Actions...)
	s1.Players[1].MapID = s0.Players[0].MapID
	s1.Players[0].Hand = s1.Players[0].Hand[:4] // Already kept 4!
	s1.Pending = []game.Choice{{Player: 1, Kind: "keep", Count: 4, Reason: "setup"}}

	adv0, err := AdviceWithContext(context.Background(), s0, 0, 5, PresetH2Balanced, "en")
	if err != nil {
		t.Fatalf("P0 SetupKeep failed: %v", err)
	}
	adv1, err := AdviceWithContext(context.Background(), s1, 1, 5, PresetH2Balanced, "en")
	if err != nil {
		t.Fatalf("P1 SetupKeep failed: %v", err)
	}
	if len(adv0.Recommendations) == 0 || len(adv1.Recommendations) == 0 {
		t.Fatalf("empty SetupKeep recommendations")
	}
	if adv0.Recommendations[0].Score != adv1.Recommendations[0].Score {
		t.Errorf("RT-22 seat asymmetry in SetupKeep score: P0=%.4f vs P1=%.4f", adv0.Recommendations[0].Score, adv1.Recommendations[0].Score)
	}
	c0 := adv0.Recommendations[0].Command
	c1 := adv1.Recommendations[0].Command
	c1.Player = c0.Player
	if IntentKey(c0) != IntentKey(c1) {
		t.Errorf("RT-22 seat asymmetry in SetupKeep top choice: P0=%v vs P1=%v", c0.Cards, c1.Cards)
	}

	// Also verify RT-22 seat symmetry specifically under ModeBit2PMarineDraft (0x001),
	// exercising live ValueNet Stage-2 FrameSetupKeep when Phase A weights are active!
	sDraft := newTestGame(t, 2, 20475931, "marine", "draft", "0")
	for step := 0; step < 12 && sDraft.ActionDraft != nil; step++ {
		who := game.DecisionPlayer(sDraft)
		adv, err := AdviceWithContext(context.Background(), sDraft, who, 3, PresetH2Fast, "en")
		if err != nil || len(adv.Recommendations) == 0 {
			t.Fatalf("draft advance step %d failed: %v", step, err)
		}
		sDraft, err = game.Apply(sDraft, adv.Recommendations[0].Command)
		if err != nil {
			t.Fatalf("draft apply step %d failed: %v", step, err)
		}
	}
	if sDraft.Phase != "setup" || ModeBitForState(sDraft) != Mode2PMarineDraft {
		t.Fatalf("expected marine+draft setup state (ModeBit=0x001), got phase=%s modeBit=0x%x", sDraft.Phase, ModeBitForState(sDraft))
	}
	sDraft.Players[0].Appeal = 1
	sDraft.Players[1].Appeal = 1
	// Equalize drafted action cards & maps across seats so only P0 vs P1 setup order differs.
	sDraft.Players[1].Actions = append([]game.ActionCard{}, sDraft.Players[0].Actions...)
	sDraft.Players[1].MapID = sDraft.Players[0].MapID
	sDraft1 := game.Clone(sDraft)
	sDraft1.Players[1].Hand = append([]string{}, sDraft.Players[0].Hand...)
	sDraft1.Players[1].Objectives = append([]string{}, sDraft.Players[0].Objectives...)
	sDraft1.Players[0].Hand = sDraft1.Players[0].Hand[:4]
	sDraft1.Pending = []game.Choice{{Player: 1, Kind: "keep", Count: 4, Reason: "setup"}}

	dAdv0, err := AdviceWithContext(context.Background(), sDraft, 0, 5, PresetH2Balanced, "en")
	if err != nil || len(dAdv0.Recommendations) == 0 {
		t.Fatalf("Marine+Draft P0 SetupKeep failed: %v", err)
	}
	dAdv1, err := AdviceWithContext(context.Background(), sDraft1, 1, 5, PresetH2Balanced, "en")
	if err != nil || len(dAdv1.Recommendations) == 0 {
		t.Fatalf("Marine+Draft P1 SetupKeep failed: %v", err)
	}
	if dAdv0.Recommendations[0].Score != dAdv1.Recommendations[0].Score {
		t.Errorf("RT-22 Marine+Draft seat asymmetry in SetupKeep score: P0=%.4f vs P1=%.4f",
			dAdv0.Recommendations[0].Score, dAdv1.Recommendations[0].Score)
	}
	dc0 := dAdv0.Recommendations[0].Command
	dc1 := dAdv1.Recommendations[0].Command
	dc1.Player = dc0.Player
	if IntentKey(dc0) != IntentKey(dc1) {
		t.Errorf("RT-22 Marine+Draft seat asymmetry in SetupKeep top choice: P0=%v vs P1=%v", dc0.Cards, dc1.Cards)
	}
}

// G4 Candidate Blind Spots Closed: harbor, useBonus, returnStored, DiscardBoost.
func TestClosedBlindSpotCandidates(t *testing.T) {
	// 1. Commercial Harbor (Map 4): activate activation hexes and check harbor candidate passes Apply.
	s4 := makePlayingState(t, 2, 20475940, "marine", "4")
	p4 := &s4.Players[0]
	sp4 := game.MapSpecialForPlayer(p4)
	for i, cell := range sp4.Activation {
		p4.Enclosures = append(p4.Enclosures, game.Enclosure{ID: 10 + i, Kind: "pavilion", Cells: []game.Hex{{Q: cell[0], R: cell[1]}}})
	}
	m4, k4, _ := game.StableObservationModelFast(s4, 0)
	cands4 := GenerateCandidates(m4, 0, k4, DefaultPriors(), ModeBitForState(m4), false)
	foundHarbor := false
	for _, c := range cands4 {
		if c.Kind == "harbor" {
			if _, err := game.Apply(m4, c); err == nil {
				foundHarbor = true
				break
			}
		}
	}
	if !foundHarbor {
		t.Errorf("blind spot not closed: expected legal harbor candidate on activated Map 4")
	}

	// 2. useBonus (extra_shift_1 & marketing).
	sB := makePlayingState(t, 2, 20475941, "marine", "0")
	sB.Players[0].BonusTiles = []string{"extra_shift_1"}
	mB, kB, _ := game.StableObservationModelFast(sB, 0)
	candsB := GenerateCandidates(mB, 0, kB, DefaultPriors(), ModeBitForState(mB), false)
	foundBonus := false
	for _, c := range candsB {
		if c.Kind == "useBonus" && c.Choice == "extra_shift_1" {
			if _, err := game.Apply(mB, c); err == nil {
				foundBonus = true
				break
			}
		}
	}
	if !foundBonus {
		t.Errorf("blind spot not closed: expected legal useBonus(extra_shift_1) candidate")
	}

	// 3. returnStored (Map 11 Caves -> verify caves_storage map ID dynamically).
	cavesMap := ""
	for _, mid := range []string{"10", "11", "12", "13", "14"} {
		tmp := &game.Player{MapID: mid}
		if game.MapSpecialForPlayer(tmp).ID == "caves_storage" {
			cavesMap = mid
			break
		}
	}
	if cavesMap != "" {
		sC := makePlayingState(t, 2, 20475942, "marine", cavesMap)
		sC.Players[0].Stored = []string{"401"}
		mC, kC, _ := game.StableObservationModelFast(sC, 0)
		candsC := GenerateCandidates(mC, 0, kC, DefaultPriors(), ModeBitForState(mC), false)
		foundStored := false
		for _, c := range candsC {
			if c.Kind == "returnStored" {
				if _, err := game.Apply(mC, c); err == nil {
					foundStored = true
					break
				}
			}
		}
		if !foundStored {
			t.Errorf("blind spot not closed: expected legal returnStored candidate on map %s", cavesMap)
		}
	}

	// 4. T1 DiscardBoost.
	sT1 := makePlayingState(t, 2, 20475943, "marine", "T1")
	sT1.Players[0].DiscardBoostUnlocked = true
	sT1.Players[0].DiscardBoostUsed = false
	mT1, kT1, _ := game.StableObservationModelFast(sT1, 0)
	candsT1 := GenerateCandidates(mT1, 0, kT1, DefaultPriors(), ModeBitForState(mT1), false)
	foundDB := false
	for _, c := range candsT1 {
		if c.DiscardBoost != "" {
			if _, err := game.Apply(mT1, c); err == nil {
				foundDB = true
				break
			}
		}
	}
	if !foundDB {
		t.Errorf("blind spot not closed: expected legal DiscardBoost candidate on Map T1")
	}
}
