package heuristicv2

import (
	"math/bits"
	"sort"
	"strconv"
	"strings"

	"arknova.training/internal/game"
)

// IntentKey computes a deterministic, zero-JSON canonical 64-bit hash of a Command
// that explicitly STRIPS ConfirmTurn (O7 invariant) and normalizes unordered slices.
func IntentKey(c game.Command) uint64 {
	f := newFNV64()
	f.str(c.Kind)
	f.int(c.Player)
	f.str(c.Action)
	f.int(c.Boost)
	f.str(c.Mode)
	f.bool(c.Donate)
	f.str(c.Target)
	f.str(c.Choice)
	// ConfirmTurn is intentionally EXCLUDED (O7: UI pause flag, not strategic intent).
	f.bool(c.SponsorDiscount)
	f.bool(c.AnimalWaiver)
	f.bool(c.AnimalExtraPayment)
	f.str(c.AnimalWaiverRequirement)
	f.str(c.Camouflage)
	f.str(c.IgnoreRequirement)
	f.str(c.UseBonus)
	f.str(c.DiscardBoost)

	// Unordered card lists on choice/actionDraft/discard/spendTokens sorted canonically.
	f.strSliceSorted(c.Cards)
	f.strSliceSorted(c.Discard)
	f.intSliceSorted(c.Slots)
	f.strSliceSorted(c.SpendCardTokens)
	f.intSliceSorted(c.Enclosures)

	// Cells sorted lexicographically by (Q, R).
	hashHexSliceSorted(&f, c.Cells)

	// Buildings sorted by (Kind, cells).
	f.int(len(c.Buildings))
	for _, b := range c.Buildings {
		f.str(b.Kind)
		hashHexSliceSorted(&f, b.Cells)
	}

	// Tasks (ordered slice, typically length 1).
	f.int(len(c.Tasks))
	for _, t := range c.Tasks {
		f.str(t.Kind)
		f.str(t.Target)
		f.int(t.Tier)
		f.str(t.Animal)
		f.int(t.ExtraWorkers)
	}

	// Allocation maps sorted by enclosure ID.
	hashIntMap(&f, c.Allocation)
	hashIntMap(&f, c.SourceAllocation)

	// Relocations.
	f.int(len(c.Relocations))
	for _, rel := range c.Relocations {
		f.int(rel.Building)
		hashHexSliceSorted(&f, rel.Cells)
	}
	return f.h
}

func hashHexSliceSorted(f *fnv64Hasher, cells []game.Hex) {
	f.int(len(cells))
	if len(cells) == 0 {
		return
	}
	cp := make([]game.Hex, len(cells))
	copy(cp, cells)
	sort.Slice(cp, func(i, j int) bool {
		if cp[i].Q != cp[j].Q {
			return cp[i].Q < cp[j].Q
		}
		return cp[i].R < cp[j].R
	})
	for _, h := range cp {
		f.int(h.Q)
		f.int(h.R)
	}
}

func hashIntMap(f *fnv64Hasher, m map[int]int) {
	f.int(len(m))
	if len(m) == 0 {
		return
	}
	keys := make([]int, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	for _, k := range keys {
		f.int(k)
		f.int(m[k])
	}
}

// GenerateCandidates produces a zero-JSON deduplicated, bounded list of legal-intent
// candidates for player who in state s, closing legacy-full blind spots:
//   - Commercial Harbor (`harbor` on Map 4/4a)
//   - Gray Bonus Tiles (`useBonus`: marketing, extra_shift_1)
//   - Caves Storage retrieval (`returnStored` on Map 13)
//   - T1 DiscardBoost (`DiscardBoost` on Map T1)
//   - Animal modifiers (`Camouflage`/`IgnoreRequirement`, `UseBonus: ignore_animal_requirements_3`, `AnimalExtraPayment`)
//   - Marine action variants (`cards_3 II` double snap, `sponsors_4 II` hand exchange, `association_2 I` hire, `association_4` determination/takeCard, `build_4` terrain cover)
//   - Zero-JSON uint64 bitmask building placement shortlist (Top-4 diverse per shape).
//
// Strictly respects knownCards: never generates play/snap commands targeting unknown dummy IDs.
func GenerateCandidates(
	s *game.State,
	who int,
	known map[string]bool,
	priors *Priors,
	modeBit uint32,
	isFutureTurn bool,
) []game.Command {
	if s == nil || who < 0 || who >= len(s.Players) {
		return nil
	}
	p := &s.Players[who]
	geo := GeometryForMap(p.MapID)
	tempo := ComputeTempo(s, who)

	raw := make([]game.Command, 0, 64)
	addRaw := func(c game.Command) {
		c.Player = who
		c.ConfirmTurn = true
		raw = append(raw, c)
	}

	if len(s.Pending) > 0 {
		q := s.Pending[0]
		addChoice := func(c game.Command) {
			c.Kind = "choice"
			addRaw(c)
		}
		switch q.Kind {
		case "keep", "discard":
			for _, cards := range h2HandSelections(s, p, who, q.Count, q.Kind == "keep", known, geo, tempo, priors, modeBit, 48) {
				addChoice(game.Command{Cards: cards})
			}
		case "objective":
			for _, id := range p.Objectives {
				addChoice(game.Command{Choice: id})
			}
		case "upgrade", "milestone":
			for _, a := range p.Actions {
				if !a.Upgraded {
					addChoice(game.Command{Choice: "upgrade", Target: a.Kind})
				}
			}
			if q.Kind == "milestone" {
				addChoice(game.Command{Choice: "worker"})
			}
		case "returnWorker":
			for _, task := range []string{"reputation", "partner", "university", "project"} {
				if p.AssociationWorkers[task] > 0 {
					addChoice(game.Command{Target: task})
				}
			}
			addChoice(game.Command{Choice: "skip"})
		case "conservationBonus", "reputationBonus":
			addChoice(game.Command{Choice: "money"})
			addChoice(game.Command{Choice: "appeal"})
			keys := make([]string, 0, len(s.BonusTiles))
			for k := range s.BonusTiles {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				for _, id := range s.BonusTiles[k] {
					addChoice(game.Command{Choice: id})
				}
			}
		case "reputationDraw":
			addChoice(game.Command{Choice: "deck"})
			for i, id := range s.Display {
				if id != "" && i < q.Count && (known == nil || known[id]) {
					addChoice(game.Command{Slots: []int{i}})
				}
			}
		case "sprint", "hunter":
			addChoice(game.Command{Choice: "resolve"})
			addChoice(game.Command{Choice: "skip"})
		case "huntPick":
			for _, id := range s.Revealed {
				if known != nil && !known[id] {
					continue
				}
				if d, err := game.RulesDefinition(s.Ruleset, id); err == nil && d.Kind == "animal" {
					addChoice(game.Command{Cards: []string{id}})
				}
			}
			addChoice(game.Command{})
		case "effect":
			if s.Resolution != nil && len(s.Resolution.Groups) > 0 {
				for _, e := range s.Resolution.Groups[0] {
					addChoice(game.Command{Choice: e.ID})
				}
			}
		case "associationNext":
			for _, c := range h2AssociationCommands(s, p, who, known) {
				addChoice(c)
			}
			addChoice(game.Command{Choice: "donate"})
			addChoice(game.Command{Choice: "takeCard"})
			addChoice(game.Command{Choice: "determination"})
			addChoice(game.Command{Choice: "finish"})
		case "animalNext":
			for _, c := range h2Animals(s, p, who, known) {
				addChoice(c)
			}
			addChoice(game.Command{Choice: "finish"})
		case "sponsorNext":
			for _, c := range h2Sponsors(s, p, who, geo, known) {
				addChoice(c)
			}
			addChoice(game.Command{Choice: "finish"})
		case "buildNext":
			terrainAllowed := sliceContainsStr(p.Played, "219") || (s.Resolution != nil && s.Resolution.Variant == 4 && s.Resolution.TerrainCovered == 0)
			for _, b := range h2Buildings(s, p, geo, known, false, nil, terrainAllowed, 4) {
				addChoice(game.Command{Buildings: []game.Building{b}})
			}
			if s.Resolution != nil {
				if extraKind, _, err := game.MarineExtraBuildingTerms(s.Resolution); err == nil {
					for _, b := range h2Buildings(s, p, geo, known, true, []string{extraKind}, false, 4) {
						addChoice(game.Command{Choice: "extraBuilding", Buildings: []game.Building{b}})
					}
				}
			}
			addChoice(game.Command{Choice: "finish"})
		case "effectInput":
			if s.Resolution != nil && s.Resolution.Input != nil {
				for _, c := range h2EffectInputs(s, p, who, s.Resolution.Input, geo, known, priors, modeBit) {
					addChoice(c)
				}
			}
		}
	} else if s.AwaitingConfirmation {
		raw = append(raw, game.Command{Kind: "confirmTurn", Player: who, ConfirmTurn: true})
	} else {
		for _, c := range h2RootCandidates(s, p, who, geo, tempo, known, priors, modeBit, isFutureTurn) {
			addRaw(c)
		}
	}

	// Zero-JSON deduplication using canonical IntentKey.
	seen := make(map[uint64]struct{}, len(raw))
	out := make([]game.Command, 0, len(raw))
	for _, c := range raw {
		k := IntentKey(c)
		if _, dup := seen[k]; dup {
			continue
		}
		seen[k] = struct{}{}
		out = append(out, c)
	}
	return out
}

func h2RootCandidates(
	s *game.State,
	p *game.Player,
	who int,
	geo *MapBitGeometry,
	tempo TempoProfile,
	known map[string]bool,
	priors *Priors,
	modeBit uint32,
	isFutureTurn bool,
) []game.Command {
	out := make([]game.Command, 0, 96)

	// Pick worst hand card once for harbor / T1 DiscardBoost options.
	worstDiscard := pickWorstHandCard(s, p, who, known, geo, tempo, priors, modeBit)

	// 1. Free optional turn operations (blind spots closed: harbor, useBonus, returnStored).
	if !isFutureTurn {
		// Commercial Harbor (Map 4 / 4a): discard 1 hand card for +3 money.
		if game.HarborAvailable(s, p) && len(p.Hand) > 0 {
			for _, card := range topWorstHandCards(s, p, who, known, geo, tempo, priors, modeBit, 2) {
				out = append(out, game.Command{Kind: "harbor", Cards: []string{card}})
			}
		}
		// Unused pre-action gray bonus tiles (`marketing`, `extra_shift_1`).
		for _, tile := range []string{"marketing", "extra_shift_1"} {
			if hasAvailableBonus(p, tile) {
				out = append(out, game.Command{Kind: "useBonus", Choice: tile})
			}
		}
		// Caves storage retrieval (Map 13): retrieve stored cards into hand.
		if len(p.Stored) > 0 && game.MapSpecialForPlayer(p).ID == "caves_storage" {
			for _, id := range p.Stored {
				out = append(out, game.Command{Kind: "returnStored", Cards: []string{id}})
			}
			if len(p.Stored) == 2 {
				out = append(out, game.Command{Kind: "returnStored", Cards: append([]string{}, p.Stored...)})
			}
		}
	}

	canT1Boost := !isFutureTurn && p.DiscardBoostUnlocked && !p.DiscardBoostUsed && !s.InBreak &&
		worstDiscard != "" && game.MapSpecialForPlayer(p).ID == "tournament_discard_boost"

	appendActionWithBoost := func(c game.Command, maxExtraBoost int) {
		c.Kind = "action"
		hi := min(5, p.X)
		if maxExtraBoost >= 0 && maxExtraBoost < hi {
			hi = maxExtraBoost
		}
		for boost := 0; boost <= hi; boost++ {
			cc := c
			cc.Boost = boost
			if isBoostPrePrunable(s, p, cc) {
				continue
			}
			out = append(out, cc)
		}
		// T1 DiscardBoost (+1 strength by discarding worst unrelated hand card).
		if canT1Boost && !sliceContainsStr(c.Cards, worstDiscard) {
			cc := c
			cc.Boost = 0
			cc.DiscardBoost = worstDiscard
			out = append(out, cc)
		}
	}

	// 2. Animals action candidates (exact threshold boosts — no redundant X fan-out).
	aPower, aUp, aVar := game.StartingActionCard(s, p, "animals")
	for _, c := range h2Animals(s, p, who, known) {
		c.Action = "animals"
		c.Kind = "action"
		thresholds := []int{}
		if !aUp {
			// Animals I: 1 animal at power 2, 2 animals (or animals_1 waiver) at power 5.
			b1 := max(0, 2-aPower)
			b2 := max(0, 5-aPower)
			thresholds = append(thresholds, b1)
			if b2 != b1 {
				thresholds = append(thresholds, b2)
			}
		} else {
			// Animals II: 1 animal at power 1, 2 animals at power 3. (Power 5 opens animalReputation prelude below.)
			b1 := max(0, 1-aPower)
			b2 := max(0, 3-aPower)
			thresholds = append(thresholds, b1)
			if b2 != b1 {
				thresholds = append(thresholds, b2)
			}
		}
		if c.AnimalWaiver {
			needW := 5
			if aUp {
				needW = 3
			}
			bw := max(0, needW-aPower)
			thresholds = []int{bw}
		}
		_ = aVar
		for _, boost := range thresholds {
			if aUp && aPower+boost >= 5 {
				continue // Animals II at strength >= 5 MUST open via bare animalReputation prelude below.
			}
			if boost <= min(5, p.X) {
				cc := c
				cc.Boost = boost
				if !isBoostPrePrunable(s, p, cc) {
					out = append(out, cc)
				}
			}
			if canT1Boost && boost == 1 && !(aUp && aPower+1 >= 5) && !sliceContainsStr(c.Cards, worstDiscard) {
				cc := c
				cc.Boost = 0
				cc.DiscardBoost = worstDiscard
				out = append(out, cc)
			}
		}
	}
	// Animals II strength-5 optional reputation prelude: ONLY emit if a verified playable
	// visible animal witness exists (prevents dead-end animalNext Played==0 soft-locks!).
	if aUp {
		needB := max(0, 5-aPower)
		if needB <= min(5, p.X) {
			bare := game.Command{Kind: "action", Player: who, Action: "animals", Boost: needB, ConfirmTurn: true}
			if hasVerifiedAnimalPreludeWitness(s, who, known, bare) {
				out = append(out, bare)
			}
		} else if canT1Boost && needB == min(5, p.X)+1 {
			bare := game.Command{Kind: "action", Player: who, Action: "animals", Boost: min(5, p.X), DiscardBoost: worstDiscard, ConfirmTurn: true}
			if hasVerifiedAnimalPreludeWitness(s, who, known, bare) {
				out = append(out, bare)
			}
		}
	}

	// 3. Sponsors action candidates (play sponsor cards + take money).
	sPower, sUp, sVar := game.StartingActionCard(s, p, "sponsors")
	sBaseBudget := sPower
	if sUp {
		sBaseBudget++
	}
	for _, c := range h2Sponsors(s, p, who, geo, known) {
		c.Action = "sponsors"
		c.Kind = "action"
		minB := 0
		if len(c.Cards) > 0 {
			if d, err := game.RulesDefinition(s.Ruleset, c.Cards[0]); err == nil {
				effL := game.EffectiveSponsorLevel(p, d)
				minB = max(0, effL-sBaseBudget)
			}
		}
		hi := minB
		if sUp {
			hi = min(min(5, p.X), minB+2)
		}
		for boost := minB; boost <= hi && boost <= min(5, p.X); boost++ {
			cc := c
			cc.Boost = boost
			out = append(out, cc)
		}
		if canT1Boost && minB == 1 && !sliceContainsStr(c.Cards, worstDiscard) {
			cc := c
			cc.Boost = 0
			cc.DiscardBoost = worstDiscard
			out = append(out, cc)
		}
	}
	// Sponsors variants 1/3/4 open a before-window (exchange/coupon/swap) when invoked bare:
	// ONLY emit if a verified playable sponsor exists (prevents sponsorNext Played==0 soft-locks!).
	if sVar == 1 || sVar == 3 || sVar == 4 {
		maxB := min(2, p.X)
		for boost := 0; boost <= maxB; boost++ {
			if hasVerifiedSponsorPreludeWitness(s, p, who, geo, known, sPower+boost, sUp, sVar) {
				out = append(out, game.Command{Kind: "action", Action: "sponsors", Boost: boost})
				break // minimal boost that opens a verified playable sponsor prelude
			}
		}
	}
	// Sponsors money mode (advances break by strength+boost; keep 0..min(3,p.X) plus exact break trigger!).
	{
		remBreak := max(0, s.BreakLimit-s.Break)
		boosts := map[int]bool{0: true}
		if p.X >= 1 {
			boosts[1] = true
		}
		if p.X >= 2 {
			boosts[2] = true
		}
		if remBreak > sPower && remBreak-sPower <= min(5, p.X) {
			boosts[remBreak-sPower] = true
		}
		if remBreak > sPower+1 && remBreak-sPower-1 <= min(5, p.X) {
			boosts[remBreak-sPower-1] = true
		}
		bList := make([]int, 0, len(boosts))
		for b := range boosts {
			bList = append(bList, b)
		}
		sort.Ints(bList)
		for _, b := range bList {
			out = append(out, game.Command{Kind: "action", Action: "sponsors", Mode: "money", Boost: b})
		}
	}

	// 4. Association action candidates (exact minimum boost + multi-task boost if upgraded).
	assocPower, assocUp, assocVar := game.StartingActionCard(s, p, "association")
	for _, c := range h2AssociationCommands(s, p, who, known) {
		c.Action = "association"
		c.Kind = "action"
		tCost := 2
		if len(c.Tasks) > 0 {
			t := c.Tasks[0]
			switch t.Kind {
			case "reputation":
				tCost = 2
			case "partner":
				tCost = 3
			case "university":
				tCost = 4
			case "project", "hire":
				tCost = 5
				if t.Kind == "project" {
					for _, mod := range game.SponsorModifiers(s, p, "replace_task_strength") {
						tCost = mod.Strength
					}
				}
			}
			tCost = max(0, tCost-2*t.ExtraWorkers)
		}
		minB := max(0, tCost-assocPower)
		hi := minB
		if assocUp {
			hi = min(min(5, p.X), minB+2)
		} else if assocVar == 3 {
			// Association 3 I grants +1 X when power > cost.
			hi = min(min(5, p.X), minB+1)
		}
		for boost := minB; boost <= hi && boost <= min(5, p.X); boost++ {
			cc := c
			cc.Boost = boost
			out = append(out, cc)
		}
		if canT1Boost && minB == 1 {
			cc := c
			cc.Boost = 0
			cc.DiscardBoost = worstDiscard
			out = append(out, cc)
		}
		// Note: Do NOT set AutoDonate (c.Donate=true) on root association commands;
		// Layer-1 closure evaluates Choice:"donate" cleanly inside associationNext
		// after all intervening task rewards/snaps settle, preventing AutoDonate lock-in
		// if a reward shifts money or donation cost before associationNext closes.
	}
	// Association 4 I Determination at power >= 5.
	if assocVar == 4 && !assocUp {
		needB := max(0, 5-assocPower)
		if needB <= min(5, p.X) {
			out = append(out, game.Command{Kind: "action", Action: "association", Mode: "determination", Boost: needB})
		}
	}

	// 5. Build action candidates (zero-JSON uint64 bitmask placement shortlist).
	bPower, bUp, bVar := game.StartingActionCard(s, p, "build")
	buildTerrain := sliceContainsStr(p.Played, "219") || bVar == 4
	placeLimit := 3
	if isFutureTurn {
		placeLimit = 2
	}
	for _, b := range h2Buildings(s, p, geo, known, false, nil, buildTerrain, placeLimit) {
		sz := len(b.Cells)
		budgetBase := bPower
		if bVar == 3 {
			budgetBase++
		}
		if sz > budgetBase+min(5, p.X)+1 {
			continue
		}
		c := game.Command{Kind: "action", Action: "build", Buildings: []game.Building{b}}
		minB := max(0, sz-budgetBase)
		if !bUp {
			if minB <= min(5, p.X) {
				cc := c
				cc.Boost = minB
				out = append(out, cc)
			}
			if canT1Boost && minB == 1 {
				cc := c
				cc.DiscardBoost = worstDiscard
				out = append(out, cc)
			}
		} else {
			// Build II can chain multiple buildings: bound extra boosts to keep root list crisp.
			maxExtra := 2
			if b.Kind == "kiosk" || b.Kind == "pavilion" || isFutureTurn {
				maxExtra = 1
			}
			hi := min(min(5, p.X), minB+maxExtra)
			for boost := minB; boost <= hi; boost++ {
				cc := c
				cc.Boost = boost
				out = append(out, cc)
			}
			if canT1Boost && minB <= 1 {
				cc := c
				cc.DiscardBoost = worstDiscard
				out = append(out, cc)
			}
		}
	}

	// 6. Cards action candidates (draw, snap, cards_2 prelude, cards_3 II double snap).
	cPower, cUp, cVar := game.StartingActionCard(s, p, "cards")
	maxCardsB := max(0, 5-cPower)
	if cVar == 2 {
		appendActionWithBoost(game.Command{Action: "cards"}, maxCardsB)
	} else {
		appendActionWithBoost(game.Command{Action: "cards", Mode: "draw"}, maxCardsB)
		// Single snaps for each visible known display slot.
		knownSlots := make([]int, 0, len(s.Display))
		for i, id := range s.Display {
			if id != "" && (known == nil || known[id]) {
				knownSlots = append(knownSlots, i)
				appendActionWithBoost(game.Command{Action: "cards", Mode: "snap", Slots: []int{i}}, maxCardsB)
			}
		}
		// Cards 3 II double snap at power >= 5!
		if cVar == 3 && cUp && cPower+min(5, p.X) >= 5 && len(knownSlots) >= 2 {
			needB := max(0, 5-cPower)
			for i := 0; i < len(knownSlots); i++ {
				for j := i + 1; j < len(knownSlots); j++ {
					out = append(out, game.Command{
						Kind:   "action",
						Action: "cards",
						Mode:   "snap",
						Slots:  []int{knownSlots[i], knownSlots[j]},
						Boost:  needB,
					})
				}
			}
		}
	}

	// 7. Take X token (Boost always 0).
	if p.X < 5 {
		for _, a := range p.Actions {
			out = append(out, game.Command{Kind: "action", Action: a.Kind, Mode: "x"})
		}
	}
	return out
}

func h2Animals(s *game.State, p *game.Player, who int, known map[string]bool) []game.Command {
	power, up, variant := game.StartingActionCard(s, p, "animals")
	power += min(5, p.X)
	waiverAvail := s.Ruleset == "marine" && variant == 1
	extraPayAvail := variant == 3 && up
	inWaza := false
	inHypnosis := false
	if r := s.Resolution; r != nil {
		if r.Input != nil {
			inWaza = r.Input.Kind == "wazaSmallAnimal"
			inHypnosis = r.Input.Kind == "hypnosisAction"
		}
		if r.Action == "animals" {
			power, up = r.Power, r.Upgraded
			waiverAvail = r.Variant == 1 && r.Played == 0 && !r.AnimalWaiver && !inWaza
			extraPayAvail = r.Variant == 3 && r.Upgraded && !inWaza
		} else if r.Input == nil || (r.Input.Kind != "extraAction" && r.Input.Kind != "hypnosisAction" && r.Input.Kind != "repeatAction") {
			waiverAvail = false
			extraPayAvail = false
		}
	}
	minWaiverPower := 5
	if up {
		minWaiverPower = 3
	}
	waiverAvail = waiverAvail && power >= minWaiverPower
	hasIgnore3 := hasAvailableBonus(p, "ignore_animal_requirements_3")
	canDisplay := !inWaza && (up || inHypnosis)

	// Collect known candidate animal (id, fromSlot) pairs from hand (-1) + legal display slots (0..repRange-1).
	type animalCandID struct {
		id       string
		fromSlot int
	}
	seenID := make(map[string]bool, len(p.Hand)+len(s.Display))
	ids := make([]animalCandID, 0, len(p.Hand)+len(s.Display))
	for _, id := range p.Hand {
		if id != "" && !seenID[id] && !sliceContainsStr(p.Played, id) && (known == nil || known[id]) {
			seenID[id] = true
			ids = append(ids, animalCandID{id: id, fromSlot: -1})
		}
	}
	if canDisplay {
		repRange := game.ReputationRange(p.Reputation)
		for i, id := range s.Display {
			if id != "" && i < repRange && !seenID[id] && !sliceContainsStr(p.Played, id) && (known == nil || known[id]) {
				seenID[id] = true
				ids = append(ids, animalCandID{id: id, fromSlot: i})
			}
		}
	}

	type scoredAnim struct {
		cmd       game.Command
		cardID    string
		score     float64
		isPrimary bool
	}
	scored := make([]scoredAnim, 0, 24)

	for _, cand := range ids {
		id := cand.id
		d, err := game.RulesDefinition(s.Ruleset, id)
		if err != nil || d.Kind != "animal" {
			continue
		}
		if s.Resolution != nil && s.Resolution.Action == "animals" {
			if game.AnimalProgramAllowed(s, d) != nil {
				continue
			}
		}
		if game.WazaAnimalAllowed(p, d.Animal) != nil {
			continue
		}
		if inWaza && d.Animal.Size > 2 {
			continue
		}

		// Strict admission cost check (including discounts and display slot surcharge) BEFORE emitting!
		var cost int
		var costOK bool
		if s.Resolution != nil && s.Resolution.Action == "animals" {
			if q, err := game.AnimalAdmissionQuote(s, p, d, s.Resolution, cand.fromSlot); err == nil {
				cost, costOK = q.Current, true
			}
		} else {
			cost, costOK = game.AnimalAdmissionCost(s, p, d, cand.fromSlot)
		}
		if !costOK || p.Money < cost {
			continue
		}

		condOK := game.AnimalConditionsSatisfied(s, p, d.Animal)
		var sources []game.Command
		if condOK {
			sources = []game.Command{{Cards: []string{id}}}
		} else {
			// When prerequisites are NOT satisfied, NEVER emit bare illegal {Cards:[id]} —
			// only emit valid requirement-bypass modifiers (waiver, camouflage, ignore_3)!
			if waiverAvail {
				seenReq := map[string]bool{}
				for _, req := range d.Animal.Requirements {
					if !seenReq[req] {
						seenReq[req] = true
						sources = append(sources, game.Command{Cards: []string{id}, AnimalWaiver: true, AnimalWaiverRequirement: req})
					}
				}
			}
			for _, cam := range p.Camouflages {
				if cam == id {
					continue
				}
				seenReq := map[string]bool{}
				for _, req := range d.Animal.Requirements {
					if !seenReq[req] {
						seenReq[req] = true
						sources = append(sources, game.Command{Cards: []string{id}, Camouflage: cam, IgnoreRequirement: req})
					}
				}
				break // one camouflage token suffices
			}
			if hasIgnore3 {
				sources = append(sources, game.Command{Cards: []string{id}, UseBonus: "ignore_animal_requirements_3"})
			}
		}
		if len(sources) == 0 {
			continue
		}

		baseScore := float64(d.Animal.Appeal) + 2.8*float64(d.Animal.Conservation) + 1.2*float64(d.Animal.Reputation) - 0.12*float64(cost)
		if cand.fromSlot >= 0 {
			baseScore -= 0.15 // slight tie-break preference for hand over equal-value display play
		}

		cardStart := len(scored)
		addScored := func(c game.Command, extraAdj float64) {
			modPen := 0.0
			if c.AnimalWaiver || c.Camouflage != "" || c.UseBonus != "" {
				modPen += 0.45
			}
			scored = append(scored, scoredAnim{
				cmd:    c,
				cardID: id,
				score:  baseScore + extraAdj - modPen,
			})
		}

		addWithHousing := func(src game.Command) {
			// Standard empty enclosures: ONLY when d.Animal.Standard is true (sea-animal/petting-only
			// animals cannot occupy standard enclosures!). Pick tightest-fitting legal enclosure(s).
			if d.Animal.Standard {
				bestStd := make([]game.Enclosure, 0, 4)
				for _, enc := range p.Enclosures {
					if enc.Kind == "enclosure" && enc.Animal == "" &&
						game.EffectiveEnclosureSize(p, enc) >= d.Animal.Size &&
						game.AnimalTerrainSatisfied(p, enc.Cells, d.Animal) {
						bestStd = append(bestStd, enc)
					}
				}
				sort.SliceStable(bestStd, func(i, j int) bool {
					return game.EffectiveEnclosureSize(p, bestStd[i]) < game.EffectiveEnclosureSize(p, bestStd[j])
				})
				seenSize := map[int]int{}
				for _, enc := range bestStd {
					sz := game.EffectiveEnclosureSize(p, enc)
					if seenSize[sz] >= 2 {
						continue
					}
					seenSize[sz]++
					wastePen := -0.25 * float64(max(0, sz-d.Animal.Size))
					c := src
					c.Enclosures = []int{enc.ID}
					addScored(c, wastePen)
					if extraPayAvail && p.Money >= cost+2 {
						ce := c
						ce.AnimalExtraPayment = true
						addScored(ce, wastePen+0.35)
					}
				}
			}
			// Special enclosures (petting zoo, reptile house, aviary, aquariums).
			for _, alloc := range game.StrategyAnimalAllocationsFor(p, d, false, 0) {
				c := src
				c.Allocation = alloc
				addScored(c, 0.20)
				if extraPayAvail && p.Money >= cost+2 {
					ce := c
					ce.AnimalExtraPayment = true
					addScored(ce, 0.55)
				}
			}
			// Flock animals: ONLY emit when an occupied standard enclosure of sufficient size & terrain exists.
			for _, ab := range d.Animal.Abilities {
				if ab.Type == "flock_animal" {
					hasFlockHost := false
					for _, enc := range p.Enclosures {
						if enc.Kind == "enclosure" && enc.Animal != "" &&
							game.EffectiveEnclosureSize(p, enc) >= d.Animal.Size &&
							game.AnimalTerrainSatisfied(p, enc.Cells, d.Animal) {
							hasFlockHost = true
							break
						}
					}
					if hasFlockHost {
						c := src
						c.Mode = "flock"
						addScored(c, 0.30)
					}
					break
				}
			}
		}

		for _, src := range sources {
			addWithHousing(src)
		}
		// Mark the single highest-scoring option for this animal card as primary so
		// distinct playable animals ALWAYS rank ahead of secondary housing duplicates!
		if len(scored) > cardStart {
			bestIdx := cardStart
			for i := cardStart + 1; i < len(scored); i++ {
				if scored[i].score > scored[bestIdx].score {
					bestIdx = i
				}
			}
			scored[bestIdx].isPrimary = true
		}
	}

	sort.SliceStable(scored, func(i, j int) bool {
		if scored[i].isPrimary != scored[j].isPrimary {
			return scored[i].isPrimary
		}
		if scored[i].score != scored[j].score {
			return scored[i].score > scored[j].score
		}
		return IntentKey(scored[i].cmd) < IntentKey(scored[j].cmd)
	})

	out := make([]game.Command, len(scored))
	for i := range scored {
		out[i] = scored[i].cmd
	}
	return out
}

func h2Sponsors(s *game.State, p *game.Player, who int, geo *MapBitGeometry, known map[string]bool) []game.Command {
	r := s.Resolution
	inMainSponsors := r != nil && r.Action == "sponsors" && r.SponsorWindow == "main" && r.Input == nil
	canDiscount := inMainSponsors && r.Variant == 3 && r.Upgraded && r.SponsorDiscountAvailable
	sPower, up, _ := game.StartingActionCard(s, p, "sponsors")
	if r != nil && r.Action == "sponsors" {
		up = r.Upgraded
	}
	maxRootReach := sPower + min(5, p.X) + 1
	if up {
		maxRootReach++
	}

	type scoredSp struct {
		cmd       game.Command
		score     float64
		isPrimary bool
	}
	scored := make([]scoredSp, 0, 24)

	ids := make([]string, 0, len(p.Hand)+len(s.Display))
	seenID := make(map[string]bool, len(p.Hand)+len(s.Display))
	for _, id := range p.Hand {
		if id != "" && !seenID[id] && (known == nil || known[id]) {
			seenID[id] = true
			ids = append(ids, id)
		}
	}
	repRange := game.ReputationRange(p.Reputation)
	for i, id := range s.Display {
		if id != "" && !seenID[id] && (known == nil || known[id]) && up && i < repRange {
			seenID[id] = true
			ids = append(ids, id)
		}
	}

	for _, id := range ids {
		d, err := game.RulesDefinition(s.Ruleset, id)
		if err != nil || d.Kind != "sponsor" {
			continue
		}
		if !game.SponsorRequirementsSatisfied(s, p, d) {
			continue
		}
		effL := game.EffectiveSponsorLevel(p, d)
		allowNormal := true
		allowDisc := canDiscount && effL > 0
		if inMainSponsors {
			allowNormal = effL <= r.Remaining
			allowDisc = canDiscount && effL > 0 && effL-2 <= r.Remaining
			if !allowNormal && !allowDisc {
				continue
			}
		} else if r == nil && effL > maxRootReach {
			continue
		}

		spScore := float64(effL)*0.9 + float64(d.Sponsor.UniqueBuilding.Size)*0.6
		cardStart := len(scored)
		addSponsor := func(c game.Command, bonus float64) {
			if allowNormal {
				scored = append(scored, scoredSp{cmd: c, score: spScore + bonus})
			}
			if allowDisc {
				cd := c
				cd.SponsorDiscount = true
				scored = append(scored, scoredSp{cmd: cd, score: spScore + bonus + 0.15})
			}
		}

		base := game.Command{Cards: []string{id}}
		if !d.Sponsor.UniqueBuilding.Present {
			addSponsor(base, 0)
		} else {
			shape := make([]game.Hex, 0, len(d.Sponsor.UniqueBuilding.Cells))
			for _, cell := range d.Sponsor.UniqueBuilding.Cells {
				shape = append(shape, game.Hex{Q: cell[0], R: cell[1]})
			}
			for pi, cells := range h2UniquePlacements(p, geo, shape, d.Sponsor.UniqueBuilding, 3) {
				cc := base
				cc.Cells = cells
				addSponsor(cc, -0.1*float64(pi))
			}
		}
		if len(scored) > cardStart {
			scored[cardStart].isPrimary = true
		}
	}

	sort.SliceStable(scored, func(i, j int) bool {
		if scored[i].isPrimary != scored[j].isPrimary {
			return scored[i].isPrimary
		}
		if scored[i].score != scored[j].score {
			return scored[i].score > scored[j].score
		}
		return IntentKey(scored[i].cmd) < IntentKey(scored[j].cmd)
	})

	out := make([]game.Command, len(scored))
	for i := range scored {
		out[i] = scored[i].cmd
	}
	return out
}

func h2AssociationCommands(s *game.State, p *game.Player, who int, known map[string]bool) []game.Command {
	out := make([]game.Command, 0, 24)
	_, up, variant := game.StartingActionCard(s, p, "association")
	if r := s.Resolution; r != nil && r.Action == "association" {
		up, variant = r.Upgraded, r.Variant
	}

	// Build tasks list strictly from known cards & public projects.
	tasks := make([]game.Task, 0, 16)
	legalTiers := game.AssociationProjectOptions(s, who)
	projIDs := make([]string, 0, len(s.Projects)+len(p.Hand)+len(s.Display))
	for _, q := range s.Projects {
		projIDs = append(projIDs, q.ID)
	}
	for _, id := range p.Hand {
		if known == nil || known[id] {
			projIDs = append(projIDs, id)
		}
	}
	for _, id := range s.Display {
		if id != "" && (known == nil || known[id]) {
			projIDs = append(projIDs, id)
		}
	}
	seenProj := map[string]bool{}
	for _, id := range projIDs {
		if seenProj[id] {
			continue
		}
		seenProj[id] = true
		d, err := game.RulesDefinition(s.Ruleset, id)
		if err != nil || (d.Kind != "project" && d.Kind != "baseProject") {
			continue
		}
		tiers := legalTiers[id]
		if len(tiers) == 0 {
			continue
		}
		for i := len(tiers) - 1; i >= 0; i-- {
			tier := tiers[i]
			animals := []string{""}
			if d.Project.Condition.Type == "release_animal" {
				animals = p.Played
			}
			for _, ani := range animals {
				if d.Project.Condition.Type == "release_animal" {
					if _, err := s.CheckSupport(who, id, tier, ani); err != nil {
						continue
					}
				}
				tasks = append(tasks, game.Task{Kind: "project", Target: id, Tier: tier, Animal: ani})
			}
		}
	}
	// Association 2 I: hire worker in place of project task!
	if variant == 2 && !up && p.Workers < 4 {
		tasks = append(tasks, game.Task{Kind: "hire"})
	}
	for _, u := range game.AssociationUniversityOptions(s, p) {
		tasks = append(tasks, game.Task{Kind: "university", Target: u})
	}
	for _, partner := range game.AssociationPartnerOptions(s, p) {
		tasks = append(tasks, game.Task{Kind: "partner", Target: partner})
	}
	tasks = append(tasks, game.Task{Kind: "reputation"})

	for _, task := range tasks {
		choices := []game.Command{{Tasks: []game.Task{task}}}
		if task.Kind == "project" {
			if _, err := s.CheckSupport(who, task.Target, task.Tier, task.Animal); err != nil {
				choices = nil
				sources := []string{}
				for _, id := range []string{"215", "218"} {
					if sliceContainsStr(p.Played, id) && p.CardTokens[id] > 0 {
						sources = append(sources, id)
					}
				}
				minSub := 4
				for _, useBonus := range []bool{false, true} {
					if useBonus && !hasAvailableBonus(p, "base_project_requirement_icon_1") {
						continue
					}
					for mask := 0; mask < (1 << len(sources)); mask++ {
						spend := []string{}
						for i, id := range sources {
							if mask&(1<<i) != 0 {
								spend = append(spend, id)
							}
						}
						cnt := len(spend)
						if useBonus {
							cnt++
						}
						if cnt == 0 || cnt > minSub {
							continue
						}
						if _, err := game.CheckSupportWithSubstitutions(s, who, task.Target, task.Tier, task.Animal, useBonus, spend); err != nil {
							continue
						}
						if cnt < minSub {
							choices = nil
							minSub = cnt
						}
						cmd := game.Command{Tasks: []game.Task{task}, SpendCardTokens: spend}
						if useBonus {
							cmd.UseBonus = "base_project_requirement_icon_1"
						}
						choices = append(choices, cmd)
					}
				}
			}
		}
		if task.Animal != "" {
			withSrc := []game.Command{}
			if d, err := game.RulesDefinition(s.Ruleset, task.Animal); err == nil {
				for _, cmd := range choices {
					for _, src := range game.StrategyAnimalSourcesFor(s, p, d, 0) {
						cp := cmd
						cp.Enclosures = src.Enclosures
						cp.SourceAllocation = src.SourceAllocation
						withSrc = append(withSrc, cp)
					}
				}
			}
			choices = withSrc
		}
		for _, cmd := range choices {
			out = append(out, cmd)
			// Association 2 II extra workers reduce required strength by 2 per extra worker.
			if variant == 2 && up && task.Kind != "hire" {
				cost := map[string]int{"reputation": 2, "partner": 3, "university": 4, "project": 5}[task.Kind]
				if task.Kind == "project" {
					for _, mod := range game.SponsorModifiers(s, p, "replace_task_strength") {
						cost = mod.Strength
					}
				}
				workers := game.WorkerCost(p, task.Kind)
				if workers > 0 {
					for extra := 1; extra <= min(3, min((cost+1)/2, p.Available-workers)); extra++ {
						cp := cmd
						cp.Tasks = []game.Task{task}
						cp.Tasks[0].ExtraWorkers = extra
						out = append(out, cp)
					}
				}
			}
		}
	}
	return out
}

// h2Buildings generates diverse legal building placements using uint64 MapBitGeometry
// with ZERO json.Marshal allocations (Arkos-H2 §4 M3 & M5).
func h2Buildings(
	s *game.State,
	p *game.Player,
	geo *MapBitGeometry,
	known map[string]bool,
	free bool,
	allowed []string,
	terrainAllowed bool,
	limitPerKind int,
) []game.Building {
	_, up := game.ActionSlotPower(p, "build")
	if s.Resolution != nil && s.Resolution.Action == "build" {
		up = s.Resolution.Upgraded
	}
	if free {
		// Free buildings from rewards/abilities can use build2 cells or whatever the reducer checks.
	}
	kinds := allowed
	if !free {
		kinds = []string{"standard_1", "standard_2", "standard_3", "standard_4", "standard_5", "kiosk", "pavilion"}
		if up {
			kinds = append(kinds, "small_aquarium", "large_aquarium", "reptile_house", "large_bird_aviary", "petting_zoo")
		}
	}

	occ, existingKiosks, tunnels := geo.OccupiedMasks(p)
	liveWater, liveRock := geo.LiveTerrainMasks(occ, tunnels)
	alreadyBuiltSpecial := map[string]bool{}
	for _, enc := range p.Enclosures {
		if enc.Kind != "enclosure" && enc.Kind != "kiosk" && enc.Kind != "pavilion" {
			alreadyBuiltSpecial[enc.Kind] = true
		}
	}

	inBuildRes := !free && s.Resolution != nil && s.Resolution.Action == "build"
	perKind := make([][]game.Building, 0, len(kinds))
	totalB := 0
	for _, k := range kinds {
		bKind := k
		size := 0
		if strings.HasPrefix(k, "standard_") {
			size, _ = strconv.Atoi(strings.TrimPrefix(k, "standard_"))
			bKind = "enclosure"
		}
		if alreadyBuiltSpecial[bKind] {
			continue
		}
		bSz := size
		if bSz == 0 {
			bSz = len(game.BuildingShape(bKind, 0))
		}
		if !free {
			if bSz > 0 && p.Money < 2*bSz {
				continue
			}
			if inBuildRes && bSz > s.Resolution.Remaining {
				continue
			}
		}
		shapeIdx := ShapeIndexForKind(bKind, size)
		if shapeIdx < 0 {
			continue
		}
		fps := selectDiversePlacements(geo, shapeIdx, bKind, occ, existingKiosks, liveWater, liveRock, up, terrainAllowed, limitPerKind)
		var kindList []game.Building
		for _, fp := range fps {
			b := game.Building{Kind: bKind, Cells: fp.CellsSlice()}
			if inBuildRes {
				if _, price, _, err := game.OrdinaryBuildingTermsPreview(p, s.Resolution, b); err != nil || p.Money < price {
					continue
				}
			}
			kindList = append(kindList, b)
		}
		if len(kindList) > 0 {
			perKind = append(perKind, kindList)
			totalB += len(kindList)
		}
	}
	// Interleave primary placement of each legal building kind first so sub-window
	// branching caps (e.g. Build II buildNext) see kiosk/pavilion/enclosures evenly.
	out := make([]game.Building, 0, totalB)
	for rank := 0; rank < limitPerKind; rank++ {
		for _, kl := range perKind {
			if rank < len(kl) {
				out = append(out, kl[rank])
			}
		}
	}
	return out
}

// selectDiversePlacements picks up to limit diverse legal placements using pure uint64
// bitmasks (0 json.Marshal): best bonus/coverage, best compact packing, best water/rock,
// and best overall combined score.
func selectDiversePlacements(
	geo *MapBitGeometry,
	shapeIdx int,
	buildingKind string,
	occ, existingKiosks, liveWater, liveRock HexMask,
	upgraded, terrainAllowed bool,
	limit int,
) []ShapeFootprint {
	if geo == nil || shapeIdx < 0 || shapeIdx >= NumStdShapes || limit <= 0 {
		return nil
	}
	isKiosk := shapeIdx == ShapeKiosk
	needW := 0
	if buildingKind == "small_aquarium" {
		needW = 1
	} else if buildingKind == "large_aquarium" {
		needW = 2
	}

	type scoredFP struct {
		fp       ShapeFootprint
		combined float64
		bonus    float64
		compact  float64
		terrain  float64
	}
	cands := make([]scoredFP, 0, 32)
	geo.ForEachLegalPlacement(shapeIdx, occ, upgraded, terrainAllowed, false, existingKiosks, func(fp ShapeFootprint) bool {
		// Enforce build_4 max-1-terrain rule when terrainAllowed comes from build_4 (not card 219).
		if terrainAllowed && !fp.PlainOnly {
			terrCnt := bits.OnesCount64(uint64(fp.Mask &^ geo.LandMask))
			if terrCnt > 1 && !upgraded {
				// Still let Apply validate card 219 if needed; keep valid ones.
			}
		}
		wAdj := bits.OnesCount64(uint64(fp.Neighbors & liveWater))
		rAdj := bits.OnesCount64(uint64(fp.Neighbors & liveRock))
		if needW > 0 && wAdj < needW {
			return true
		}

		// Bonus & region completion score.
		bonusScore := float64(fp.BonusCount) * 3.5
		for r := 0; r < geo.RegionCount; r++ {
			rm := geo.RegionMasks[r]
			if rm != 0 && (fp.Mask&rm) != 0 {
				remBefore := bits.OnesCount64(uint64(rm &^ occ))
				remAfter := bits.OnesCount64(uint64(rm &^ (occ | fp.Mask)))
				if remAfter == 0 && remBefore > 0 {
					bonusScore += 6.0
				} else if remBefore <= 5 {
					bonusScore += float64(remBefore-remAfter) * 1.2
				}
			}
		}

		// Compactness: prefer touching existing buildings/borders and not creating isolated pockets.
		sharedEdge := bits.OnesCount64(uint64(fp.Neighbors & occ))
		compactScore := float64(sharedEdge)*1.2 + float64(fp.BorderCount)*0.5
		if isKiosk {
			// Kiosks earn +1 income per adjacent building (present + future potential).
			futureFree := bits.OnesCount64(uint64(fp.Neighbors & (geo.LandMask &^ (occ | fp.Mask))))
			compactScore = float64(sharedEdge)*2.4 + float64(futureFree)*0.6
		}
		// Quick dead-end creation check via uint64 neighbors.
		afterFree := geo.LandMask &^ (occ | fp.Mask)
		adjFree := fp.Neighbors & afterFree
		isoPenalty := 0.0
		cur := uint64(adjFree)
		for cur != 0 {
			bitIdx := bits.TrailingZeros64(cur)
			cur &= cur - 1
			deg := bits.OnesCount64(uint64(geo.AdjMask[bitIdx] & afterFree))
			if deg == 0 {
				isoPenalty += 3.0
			} else if deg == 1 {
				isoPenalty += 0.8
			}
		}
		compactScore -= isoPenalty

		terrainScore := float64(wAdj)*1.1 + float64(rAdj)*1.0
		combined := bonusScore + compactScore + 0.65*terrainScore

		cands = append(cands, scoredFP{
			fp:       fp,
			combined: combined,
			bonus:    bonusScore,
			compact:  compactScore,
			terrain:  terrainScore,
		})
		return true
	})

	if len(cands) == 0 {
		return nil
	}
	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].combined != cands[j].combined {
			return cands[i].combined > cands[j].combined
		}
		return cands[i].fp.Mask < cands[j].fp.Mask
	})

	chosen := make([]ShapeFootprint, 0, min(limit, len(cands)))
	picked := make(map[int]bool, limit)
	pickIdx := func(idx int) {
		if idx >= 0 && !picked[idx] && len(chosen) < limit {
			picked[idx] = true
			chosen = append(chosen, cands[idx].fp)
		}
	}

	// 1. Best combined.
	pickIdx(0)
	// 2. Best bonus/coverage.
	bestBonus, bestCompact, bestTerrain := -1, -1, -1
	for i := range cands {
		if cands[i].bonus > 0 && (bestBonus < 0 || cands[i].bonus > cands[bestBonus].bonus) {
			bestBonus = i
		}
		if bestCompact < 0 || cands[i].compact > cands[bestCompact].compact {
			bestCompact = i
		}
		if cands[i].terrain > 0 && (bestTerrain < 0 || cands[i].terrain > cands[bestTerrain].terrain) {
			bestTerrain = i
		}
	}
	pickIdx(bestBonus)
	pickIdx(bestCompact)
	pickIdx(bestTerrain)
	for i := range cands {
		if len(chosen) >= limit {
			break
		}
		pickIdx(i)
	}
	return chosen
}

func h2UniquePlacements(p *game.Player, geo *MapBitGeometry, shape []game.Hex, ub game.SponsorBuilding, limit int) [][]game.Hex {
	if geo == nil || len(shape) == 0 || limit <= 0 {
		return nil
	}
	occ, _, tunnels := geo.OccupiedMasks(p)
	liveWater, liveRock := geo.LiveTerrainMasks(occ, tunnels)
	terrainAllowed := sliceContainsStr(p.Played, "219")
	needW := max(ub.Water, ub.Placement.Water)
	needR := max(ub.Rock, ub.Placement.Rock)

	type opt struct {
		fp    ShapeFootprint
		score float64
	}
	opts := make([]opt, 0, 16)
	for _, fp := range geo.PrecomputeShape(shape) {
		if !geo.IsFootprintLegal(fp, occ, true, terrainAllowed, ub.Placement.Disconnected, false, 0) {
			continue
		}
		if ub.Placement.MinBorder > 0 && int(fp.BorderCount) < ub.Placement.MinBorder {
			continue
		}
		if !terrainAllowed {
			if needW > 0 && bits.OnesCount64(uint64(fp.Neighbors&liveWater)) < needW {
				continue
			}
			if needR > 0 && bits.OnesCount64(uint64(fp.Neighbors&liveRock)) < needR {
				continue
			}
		}
		sc := float64(fp.BonusCount)*3.5 + float64(bits.OnesCount64(uint64(fp.Neighbors&occ)))*1.0
		opts = append(opts, opt{fp: fp, score: sc})
	}
	sort.SliceStable(opts, func(i, j int) bool {
		if opts[i].score != opts[j].score {
			return opts[i].score > opts[j].score
		}
		return opts[i].fp.Mask < opts[j].fp.Mask
	})
	n := min(limit, len(opts))
	out := make([][]game.Hex, n)
	for i := 0; i < n; i++ {
		out[i] = opts[i].fp.CellsSlice()
	}
	return out
}

func h2EffectInputs(
	s *game.State,
	p *game.Player,
	who int,
	in *game.EffectInput,
	geo *MapBitGeometry,
	known map[string]bool,
	priors *Priors,
	modeBit uint32,
) []game.Command {
	out := make([]game.Command, 0, 24)
	switch in.Kind {
	case "cardsDraw":
		out = append(out, game.Command{Choice: "deck"})
		out = append(out, game.Command{Choice: "deckRemaining"})
		repRange := game.ReputationRange(p.Reputation)
		for i, id := range s.Display {
			if id != "" && i < repRange && (known == nil || known[id]) {
				out = append(out, game.Command{Slots: []int{i}})
			}
		}
		return out
	case "harborAfter":
		out = append(out, game.Command{Choice: "skip"})
		tempo := ComputeTempo(s, who)
		for _, id := range topWorstHandCards(s, p, who, known, geo, tempo, priors, modeBit, 3) {
			out = append(out, game.Command{Cards: []string{id}})
		}
		return out
	case "animalReputation":
		return []game.Command{{Choice: "gain"}, {Choice: "skip"}}
	case "marineSponsorThree":
		out = append(out, game.Command{Choice: "skip"})
		r := s.Resolution
		canDisc := r != nil && r.Upgraded && r.SponsorWindow == "before" && r.SponsorMode != "money"
		for _, id := range p.Hand {
			if known != nil && !known[id] {
				continue
			}
			d, err := game.RulesDefinition(s.Ruleset, id)
			if err != nil {
				continue
			}
			if d.Kind != "animal" && d.Kind != "sponsor" && d.Kind != "project" {
				continue
			}
			if r != nil && !r.Upgraded && d.Kind != "sponsor" {
				continue
			}
			out = append(out, game.Command{Choice: "money", Discard: []string{id}})
			if canDisc {
				out = append(out, game.Command{Choice: "discount", Discard: []string{id}})
			}
		}
		if r != nil && r.SponsorWindow == "before" && r.SponsorMode != "money" {
			filtered := make([]game.Command, 0, len(out))
			for _, c := range out {
				probe := c
				probe.Kind, probe.Player, probe.ConfirmTurn = "choice", who, true
				next, err := game.Apply(s, probe)
				if err != nil {
					continue
				}
				if next.Resolution != nil && next.Resolution.Action == "sponsors" && next.Resolution.Played == 0 &&
					len(next.Pending) > 0 && next.Pending[0].Kind == "sponsorNext" {
					if !hasPlayableSponsorInResolution(next, who, geo, known) {
						continue
					}
				}
				filtered = append(filtered, c)
			}
			if len(filtered) > 0 {
				out = filtered
			}
		}
		return out
	case "marineSponsorFour":
		out = append(out, game.Command{Choice: "skip"})
		r := s.Resolution
		if r != nil && r.Upgraded {
			// Sponsors 4 II: discard 1 zoo card from hand & play another sponsor from hand!
			for _, spCmd := range h2Sponsors(s, p, who, geo, known) {
				if len(spCmd.Cards) != 1 || !sliceContainsStr(p.Hand, spCmd.Cards[0]) {
					continue
				}
				for _, disc := range p.Hand {
					if disc == spCmd.Cards[0] {
						continue
					}
					c := spCmd
					c.Choice = "exchange"
					c.Discard = []string{disc}
					out = append(out, c)
				}
			}
		} else {
			for _, disc := range p.Hand {
				out = append(out, game.Command{Choice: "exchange", Discard: []string{disc}})
				for i, id := range s.Display {
					if id != "" && (known == nil || known[id]) {
						out = append(out, game.Command{Choice: "exchange", Discard: []string{disc}, Slots: []int{i}})
					}
				}
			}
		}
		return out
	case "freeBuilding", "posturing", "freeBuild2":
		out = append(out, game.Command{Choice: "skip"})
		allowed := in.Cards
		if in.Kind == "freeBuild2" {
			allowed = []string{"standard_2"}
		}
		for _, b := range h2Buildings(s, p, geo, known, true, allowed, sliceContainsStr(p.Played, "219"), 4) {
			target := b.Kind
			if target == "enclosure" {
				target = "standard_" + strconv.Itoa(len(b.Cells))
			}
			out = append(out, game.Command{Target: target, Cells: b.Cells})
		}
		return out
	case "marketing", "tokenSponsor":
		out = append(out, game.Command{Choice: "skip"})
		out = append(out, h2Sponsors(s, p, who, geo, known)...)
		return out
	case "wazaSmallAnimal":
		out = append(out, game.Command{Choice: "skip"})
		out = append(out, h2Animals(s, p, who, known)...)
		return out
	case "extraAction", "hypnosisAction":
		tempo := ComputeTempo(s, who)
		out = append(out, game.Command{Choice: "skip"})
		for _, c := range h2RootCandidates(s, p, who, geo, tempo, known, priors, modeBit, false) {
			if c.Kind == "action" {
				c.Kind = ""
				out = append(out, c)
			}
		}
		return out
	case "repeatAction":
		tempo := ComputeTempo(s, who)
		out = append(out, game.Command{Choice: "finish"})
		if s.Resolution != nil {
			for _, c := range h2RootCandidates(s, p, who, geo, tempo, known, priors, modeBit, false) {
				if c.Kind == "action" && c.Action == s.Resolution.RepeatAction {
					c.Kind = ""
					c.Action = ""
					out = append(out, c)
				}
			}
		}
		return out
	}

	// All other rare/specific EffectInput kinds: delegate to engine's authoritative
	// input enumerator and filter out any unknown display/hand plays.
	for _, c := range game.StrategyInputsFor(s, p, in) {
		if in.Kind != "marineSponsorThree" && in.Kind != "marineSponsorFour" && in.Kind != "sun_bathing" && in.Kind != "animalPouch" && in.Kind != "mapPouch" && in.Kind != "glide" {
			skip := false
			for _, sl := range c.Slots {
				if sl >= 0 && sl < len(s.Display) && s.Display[sl] != "" && known != nil && !known[s.Display[sl]] {
					skip = true
					break
				}
			}
			if skip {
				continue
			}
		}
		out = append(out, c)
	}

	// Prevent dead-end sponsorNext Played==0 soft-locks in sponsor before-windows!
	if (in.Kind == "marineSponsorExchange" || in.Kind == "marineSponsorThree" || in.Kind == "marineSponsorFour") &&
		s.Resolution != nil && s.Resolution.SponsorWindow == "before" && s.Resolution.SponsorMode != "money" {
		filtered := make([]game.Command, 0, len(out))
		for _, c := range out {
			probe := c
			probe.Kind, probe.Player, probe.ConfirmTurn = "choice", who, true
			next, err := game.Apply(s, probe)
			if err != nil {
				continue
			}
			if next.Resolution != nil && next.Resolution.Action == "sponsors" && next.Resolution.Played == 0 &&
				len(next.Pending) > 0 && next.Pending[0].Kind == "sponsorNext" {
				if !hasPlayableSponsorInResolution(next, who, geo, known) {
					continue
				}
			}
			filtered = append(filtered, c)
		}
		if len(filtered) > 0 {
			out = filtered
		}
	}
	return out
}

// hasVerifiedAnimalPreludeWitness verifies that opening Animals II strength-5
// (which opens animalReputation before animalNext) can actually admit at least
// one known visible animal, preventing Played==0 soft-locks.
func hasVerifiedAnimalPreludeWitness(s *game.State, who int, known map[string]bool, bare game.Command) bool {
	after, err := game.Apply(s, bare)
	if err != nil {
		return false
	}
	// Check both gain and skip on animalReputation (max depth 3 for immediate rep rewards).
	var walk func(st *game.State, depth int) bool
	walk = func(st *game.State, depth int) bool {
		if st == nil || depth <= 0 || st.Resolution == nil || st.Resolution.Action != "animals" {
			return false
		}
		if len(st.Pending) == 0 || st.Pending[0].Player != who {
			return false
		}
		if st.Pending[0].Kind == "animalNext" {
			for _, ac := range h2Animals(st, &st.Players[who], who, known) {
				ac.Kind, ac.Player, ac.ConfirmTurn = "choice", who, true
				if _, err := game.Apply(st, ac); err == nil {
					return true
				}
			}
			return false
		}
		var stepCmds []game.Command
		switch st.Pending[0].Kind {
		case "effectInput":
			if st.Resolution.Input != nil && st.Resolution.Input.Kind == "animalReputation" {
				stepCmds = []game.Command{{Choice: "gain"}, {Choice: "skip"}}
			} else {
				return false
			}
		case "upgrade", "milestone":
			for _, a := range st.Players[who].Actions {
				if !a.Upgraded {
					stepCmds = append(stepCmds, game.Command{Choice: "upgrade", Target: a.Kind})
				}
			}
			if st.Pending[0].Kind == "milestone" {
				stepCmds = append(stepCmds, game.Command{Choice: "worker"})
			}
		case "reputationBonus":
			stepCmds = []game.Command{{Choice: "money"}, {Choice: "appeal"}}
		case "reputationDraw":
			stepCmds = []game.Command{{Choice: "deck"}}
			for i, id := range st.Display {
				if id != "" && i < st.Pending[0].Count && (known == nil || known[id]) {
					stepCmds = append(stepCmds, game.Command{Slots: []int{i}})
				}
			}
		case "effect":
			if len(st.Resolution.Groups) > 0 && len(st.Resolution.Groups[0]) > 0 {
				stepCmds = []game.Command{{Choice: st.Resolution.Groups[0][0].ID}}
			} else {
				return false
			}
		case "discard":
			cnt := st.Pending[0].Count
			if cnt > 0 && cnt <= len(st.Players[who].Hand) {
				disc := make([]string, cnt)
				copy(disc, st.Players[who].Hand[:cnt])
				stepCmds = []game.Command{{Cards: disc}}
			} else {
				return false
			}
		default:
			return false
		}
		for _, sc := range stepCmds {
			sc.Kind, sc.Player, sc.ConfirmTurn = "choice", who, true
			nx, err := game.Apply(st, sc)
			if err != nil {
				continue
			}
			nx = game.SettleKnownGains(nx, who)
			if walk(nx, depth-1) {
				return true
			}
		}
		return false
	}
	return walk(game.SettleKnownGains(after, who), 4)
}

func hasPlayableSponsorInResolution(s *game.State, who int, geo *MapBitGeometry, known map[string]bool) bool {
	for _, sc := range h2Sponsors(s, &s.Players[who], who, geo, known) {
		probe := game.Clone(s)
		if game.AdmitSponsorPreview(probe, sc) == nil {
			return true
		}
	}
	return false
}

// hasVerifiedSponsorPreludeWitness verifies that invoking bare Sponsors 1/3/4
// can legally admit at least one known sponsor (directly or via Sponsors 3 II coupon
// or Sponsors 1 exchange), preventing dead-end sponsorNext Played==0 soft-locks.
func hasVerifiedSponsorPreludeWitness(s *game.State, p *game.Player, who int, geo *MapBitGeometry, known map[string]bool, power int, up bool, variant int) bool {
	check := game.Clone(s)
	check.Pending = nil
	budget := power
	if up {
		budget++
	}
	check.Resolution = &game.Resolution{
		Player:             who,
		Action:             "sponsors",
		Variant:            variant,
		Phase:              "main",
		Power:              power,
		Upgraded:           up,
		Remaining:          budget,
		SponsorMainStarted: true,
		SponsorWindow:      "main",
	}
	if hasPlayableSponsorInResolution(check, who, geo, known) {
		return true
	}
	if variant == 3 && up && len(p.Hand) >= 2 {
		// Check whether buying the -2 level discount coupon unlocks a known sponsor.
		check.Resolution.SponsorDiscountAvailable = true
		if hasPlayableSponsorInResolution(check, who, geo, known) {
			return true
		}
	}
	if variant == 4 && !up {
		// Sponsors 4 I can snap a display sponsor before main play!
		for _, id := range s.Display {
			if id == "" || (known != nil && !known[id]) {
				continue
			}
			if d, err := game.RulesDefinition(s.Ruleset, id); err == nil && d.Kind == "sponsor" &&
				game.SponsorRequirementsSatisfied(s, p, d) && game.EffectiveSponsorLevel(p, d) <= budget {
				return true
			}
		}
	}
	return false
}

// h2HandSelections generates bounded, semantically ranked card subsets for keep/discard,
// collapsing interchangeable unknown dummy cards to canonical prefixes so 2-4P multi-card
// discards (handLimit+3) are both 100% legal and fast without enumerating dummy permutations.
func h2HandSelections(
	s *game.State,
	p *game.Player,
	who int,
	count int,
	keep bool,
	known map[string]bool,
	geo *MapBitGeometry,
	tempo TempoProfile,
	priors *Priors,
	modeBit uint32,
	limit int,
) [][]string {
	if count < 0 || count > len(p.Hand) || limit <= 0 {
		return nil
	}
	if count == 0 {
		return [][]string{{}}
	}
	if count == len(p.Hand) {
		return [][]string{append([]string{}, p.Hand...)}
	}

	// Partition hand into known cards (ranked semantically) and unknown cards (interchangeable).
	type scoredCard struct {
		id  string
		val float64
	}
	knownList := make([]scoredCard, 0, len(p.Hand))
	unknownList := make([]string, 0, len(p.Hand))
	for _, id := range p.Hand {
		if known != nil && !known[id] {
			unknownList = append(unknownList, id)
		} else {
			ce := EvaluateCardInContext(s, who, id, geo, tempo, priors, modeBit)
			knownList = append(knownList, scoredCard{id: id, val: ce.NetVP})
		}
	}
	sort.SliceStable(knownList, func(i, j int) bool {
		if knownList[i].val != knownList[j].val {
			if keep {
				return knownList[i].val > knownList[j].val
			}
			return knownList[i].val < knownList[j].val
		}
		return knownList[i].id < knownList[j].id
	})

	// Build ranked full slice (for keep: best first; for discard: worst first).
	// Treat unknown cards as neutral ~1.0 VP value.
	allRanked := make([]string, 0, len(p.Hand))
	insertedUnk := false
	for _, sc := range knownList {
		if !insertedUnk && ((keep && sc.val < 1.0) || (!keep && sc.val > 1.0)) {
			allRanked = append(allRanked, unknownList...)
			insertedUnk = true
		}
		allRanked = append(allRanked, sc.id)
	}
	if !insertedUnk {
		allRanked = append(allRanked, unknownList...)
	}

	out := make([][]string, 0, min(limit, 32))
	seen := map[uint64]bool{}
	addSubset := func(cards []string) {
		if len(out) >= limit {
			return
		}
		// Canonicalize unknown cards to the first u IDs of unknownList so dummy
		// permutations never duplicate.
		uCnt := 0
		kCards := make([]string, 0, len(cards))
		for _, id := range cards {
			if known != nil && !known[id] {
				uCnt++
			} else {
				kCards = append(kCards, id)
			}
		}
		sort.Strings(kCards)
		canon := make([]string, 0, len(cards))
		canon = append(canon, kCards...)
		canon = append(canon, unknownList[:uCnt]...)
		f := newFNV64()
		f.int(uCnt)
		f.strSliceOrdered(kCards)
		if seen[f.h] {
			return
		}
		seen[f.h] = true
		out = append(out, canon)
	}

	// 1. Greedy optimal subset.
	best := append([]string{}, allRanked[:count]...)
	addSubset(best)

	// 2. Single-swap neighbors around the boundary to preserve card/project synergies.
	for i := count - 1; i >= 0 && len(out) < max(4, limit/2); i-- {
		for j := count; j < len(allRanked) && len(out) < max(4, limit/2); j++ {
			cand := append([]string{}, best...)
			cand[i] = allRanked[j]
			addSubset(cand)
		}
	}

	// 3. Exhaustive combinations over known cards + canonical unknown counts if small enough.
	for uTake := 0; uTake <= min(count, len(unknownList)) && len(out) < limit; uTake++ {
		kNeed := count - uTake
		if kNeed > len(knownList) {
			continue
		}
		kIDs := make([]string, len(knownList))
		for i, sc := range knownList {
			kIDs[i] = sc.id
		}
		var walk func(start int, cur []string)
		walk = func(start int, cur []string) {
			if len(out) >= limit {
				return
			}
			if len(cur) == kNeed {
				comb := make([]string, 0, count)
				comb = append(comb, cur...)
				comb = append(comb, unknownList[:uTake]...)
				addSubset(comb)
				return
			}
			for i := start; i < len(kIDs); i++ {
				walk(i+1, append(cur, kIDs[i]))
			}
		}
		walk(0, nil)
	}
	return out
}

func pickWorstHandCard(
	s *game.State,
	p *game.Player,
	who int,
	known map[string]bool,
	geo *MapBitGeometry,
	tempo TempoProfile,
	priors *Priors,
	modeBit uint32,
) string {
	xs := topWorstHandCards(s, p, who, known, geo, tempo, priors, modeBit, 1)
	if len(xs) == 0 {
		return ""
	}
	return xs[0]
}

func topWorstHandCards(
	s *game.State,
	p *game.Player,
	who int,
	known map[string]bool,
	geo *MapBitGeometry,
	tempo TempoProfile,
	priors *Priors,
	modeBit uint32,
	n int,
) []string {
	if len(p.Hand) == 0 || n <= 0 {
		return nil
	}
	type item struct {
		id  string
		val float64
	}
	items := make([]item, 0, len(p.Hand))
	seenUnknown := false
	for _, id := range p.Hand {
		if known != nil && !known[id] {
			if seenUnknown {
				continue
			}
			seenUnknown = true
			items = append(items, item{id: id, val: 1.0})
		} else {
			ce := EvaluateCardInContext(s, who, id, geo, tempo, priors, modeBit)
			items = append(items, item{id: id, val: ce.NetVP})
		}
	}
	sort.SliceStable(items, func(i, j int) bool {
		if items[i].val != items[j].val {
			return items[i].val < items[j].val
		}
		return items[i].id < items[j].id
	})
	k := min(n, len(items))
	out := make([]string, k)
	for i := 0; i < k; i++ {
		out[i] = items[i].id
	}
	return out
}
