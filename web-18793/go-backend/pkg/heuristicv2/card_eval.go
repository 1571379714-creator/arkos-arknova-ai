package heuristicv2

import (
	"encoding/json"
	"math"
	"math/bits"
	"sort"

	"arknova.training/internal/game"
)

// CardEvalDetail holds the M2 semantic valuation and S02 realizability status
// of a single known card in the current board/hand context (VP-equivalent units).
type CardEvalDetail struct {
	CardID          string
	Kind            string
	NetVP           float64 // Full play/keep value if realizable
	HandOptionVP    float64 // Value of holding in hand (strictly < playing payoff)
	Realizable      bool    // S02 gate: false if unhousable animal or unplaceable unique sponsor
	HasReadyHousing bool
	CanBuildHousing bool
	CondsMet        bool
	EffectiveCost   int
}

// EvaluateCardInContext performs M2 semantic evaluation of cardID for player who,
// incorporating real rule conditions, S02 housing/geometry realizability via uint64
// bitmasks, S06 sponsor effect semantics, and T1 Arkos 2.2 priors when active.
func EvaluateCardInContext(
	s *game.State,
	who int,
	cardID string,
	geo *MapBitGeometry,
	tempo TempoProfile,
	priors *Priors,
	modeBit uint32,
) CardEvalDetail {
	det := CardEvalDetail{CardID: cardID}
	if s == nil || who < 0 || who >= len(s.Players) || cardID == "" {
		return det
	}
	p := &s.Players[who]
	d, err := game.RulesDefinition(s.Ruleset, cardID)
	if err != nil {
		return det
	}
	det.Kind = d.Kind
	if geo == nil {
		geo = GeometryForMap(p.MapID)
	}
	isMarine := s.Ruleset == "marine"

	// T1 Arkos 2.2 empirical prior adjustment (strictly 0 when ModeMask=0 bootstrap).
	t1Bonus := 0.0
	if priors != nil && priors.SupportsMode(modeBit) {
		cp := priors.CardPriorFor(cardID, isMarine, modeBit)
		t1Bonus = float64(cp.WinDeltaPlayed)*10.0 + float64(cp.MgnDeltaPlayed)*0.15
		if len(s.Players) >= 3 {
			t1Bonus += float64(cp.MPWinDelta)*8.0 + float64(cp.MPMgnDelta)*0.15
		}
		t1Bonus = clampF(t1Bonus, -3.5, 4.5)
	}

	switch d.Kind {
	case "animal":
		return evalAnimalCard(s, p, who, d, geo, tempo, t1Bonus)
	case "sponsor":
		return evalSponsorCard(s, p, who, d, geo, tempo, t1Bonus)
	case "project", "baseProject":
		return evalProjectCard(s, p, who, d, tempo, t1Bonus)
	default:
		det.Realizable = true
		det.NetVP = 1.0
		det.HandOptionVP = 0.5
		return det
	}
}

func evalAnimalCard(
	s *game.State,
	p *game.Player,
	who int,
	d game.Definition,
	geo *MapBitGeometry,
	tempo TempoProfile,
	t1Bonus float64,
) CardEvalDetail {
	det := CardEvalDetail{
		CardID: d.ID,
		Kind:   "animal",
	}
	a := d.Animal
	// Effective discounted admission cost.
	cost := a.Cost
	if qCost, ok := game.AnimalAdmissionCost(s, p, d, -1); ok {
		cost = qCost
	}
	det.EffectiveCost = cost

	// Core VP payoff from printed tracks + animal abilities.
	cpWeight := 2.6
	if p.Conservation >= 10 {
		cpWeight = 3.0
	} else {
		cpWeight = 2.85 - 0.35*tempo.Progress
	}
	repWeight := 1.15 * (1.0 - 0.45*tempo.Progress)
	if p.Reputation >= 15 {
		repWeight = 0.9 // marine overflow appeal/bonus
	}
	abilityVP := evalAnimalAbilities(s, p, d, tempo)
	// Coin cost in VP-equivalent units (~0.30 early -> ~0.12 late).
	coinPrice := 0.30 - 0.18*tempo.Progress
	baseVP := float64(a.Appeal) + float64(a.Conservation)*cpWeight + float64(a.Reputation)*repWeight + abilityVP - float64(cost)*coinPrice

	// Tag synergy toward open public conservation projects and own endgame objectives.
	tagSyn := animalTagSynergy(s, who, a, tempo)

	// Prerequisite check.
	det.CondsMet = game.AnimalConditionsSatisfied(s, p, a)
	condFactor := 1.0
	if !det.CondsMet {
		missing := countMissingAnimalReqs(s, p, who, a)
		if missing <= 1 {
			condFactor = 0.68 - 0.28*tempo.Urgency
		} else {
			condFactor = 0.38 - 0.24*tempo.Urgency
		}
		if hasAvailableBonus(p, "ignore_animal_requirements_3") || len(p.Camouflages) > 0 {
			condFactor = max(condFactor, 0.85)
		}
	}

	// S02 Realizability Gate: check existing housing, buildable geometry via uint64
	// bitmasks, flock, or release route.
	det.HasReadyHousing = game.AnimalHasHousing(s, p, d)
	if !det.HasReadyHousing {
		det.CanBuildHousing = canBuildAnimalHousing(p, d, geo, tempo)
	}
	hasRelease := hasReleaseRouteForSize(s, p, a.Size)
	det.Realizable = det.HasReadyHousing || det.CanBuildHousing || hasRelease

	if !det.Realizable {
		// S02 hard gate (fixes Q016 #473): an unhousable animal on a full/fragmented
		// board has ONLY minimal discard/pouch/tag residual (<= 15%, capped at 0.55 VP).
		residual := clampF(0.25+0.10*tagSyn, 0.10, 0.55)
		det.NetVP = residual
		det.HandOptionVP = residual * 0.6
		return det
	}

	housingFactor := 1.0
	buildPenalty := 0.0
	if !det.HasReadyHousing {
		if det.CanBuildHousing {
			// Account for the build action + 2*size money needed to build housing.
			housingFactor = 0.78 - 0.25*tempo.Urgency
			buildPenalty = float64(a.Size) * (0.45 - 0.15*tempo.Progress)
		} else {
			// Only release route exists.
			housingFactor = 0.45
			buildPenalty = 1.5
		}
	}

	// Affordability check near endgame: an animal costing way more than cash + upcoming
	// income when only 1-2 turns remain is hard to realize.
	cashGap := cost - p.Money
	if cashGap > 0 {
		if tempo.IsEndgame || tempo.EstRemTurns <= 2.0 {
			if cashGap > game.TotalBreakIncome(p)+6 {
				housingFactor *= 0.25
			} else {
				housingFactor *= 0.65
			}
		} else if cashGap > 18 {
			housingFactor *= 0.80
		}
	}

	net := (baseVP+tagSyn+t1Bonus)*condFactor*housingFactor - buildPenalty
	if net < 0.3 {
		net = 0.3
	}
	det.NetVP = net
	// Holding an animal in hand is worth a bounded fraction of playing it so that
	// actually playing it produces a decisive positive delta.
	handFrac := 0.24
	if det.HasReadyHousing && det.CondsMet {
		handFrac = 0.30
	}
	det.HandOptionVP = clampF(net*handFrac, 0.20, 4.8)
	return det
}

func evalAnimalAbilities(s *game.State, p *game.Player, d game.Definition, tempo TempoProfile) float64 {
	val := 0.0
	invest := 1.0 - 0.65*tempo.Progress
	isMP := len(s.Players) >= 3
	for _, ab := range d.Animal.Abilities {
		n := ab.Number()
		if n <= 0 {
			n = 1
		}
		switch ab.Type {
		case "sprint":
			val += float64(n) * (0.85 * (0.4 + 0.6*invest))
		case "hunter":
			val += (0.75 + 0.22*float64(min(n, 5))) * (0.4 + 0.6*invest)
		case "clever":
			val += 1.6 * (0.5 + 0.5*invest)
		case "determination":
			val += 4.2 // Extra full action is huge in every phase
		case "multiplier":
			val += 2.6 * (0.45 + 0.55*invest)
		case "full_throated", "snapping_1":
			val += 1.3 * (0.45 + 0.55*invest)
		case "snapping_2":
			val += 2.2 * (0.45 + 0.55*invest)
		case "pack":
			// Extra appeal per predator/icon; rough modest estimate.
			val += 1.5
		case "iconic_animal":
			val += 1.8
		case "sun_bathing":
			val += float64(min(n, 3)) * 0.9
		case "pouch":
			val += float64(min(n, 3)) * 1.35
		case "resistance":
			val += 1.4 * invest
		case "adapt":
			val += 1.0 * invest
		case "perception_2", "perception_3", "perception_4":
			val += 1.5 * (0.4 + 0.6*invest)
		case "digging":
			val += 0.9 * invest
		case "scavenging", "scuba_dive":
			val += 1.1 * (0.4 + 0.6*invest)
		case "camouflage":
			val += 1.4 * (0.5 + 0.5*invest)
		case "symbiosis":
			val += 1.5 * (0.5 + 0.5*invest)
		case "venom", "constriction", "hypnosis", "pilfering", "shark_attack":
			if s.Options.Peaceful {
				val += 1.2
			} else if isMP {
				val += 1.1
			} else {
				val += 1.6
			}
		case "boost_animal", "boost_association", "boost_sponsors", "boost_card", "boost_building":
			val += 1.2 * (0.5 + 0.5*invest)
		case "sponsor_magnet", "animal_magnet", "sea_animal_magnet":
			val += 1.5 * (0.4 + 0.6*invest)
		case "extra_shift", "peacocking", "glide", "jump", "posturing", "flocking":
			val += 1.1
		case "conservation_point":
			val += float64(n) * 2.6
		case "reputation":
			val += float64(n) * 1.1
		case "appeal":
			val += float64(n) * 1.0
		case "money":
			val += float64(n) * (0.30 - 0.15*tempo.Progress)
		}
	}
	// Reef dweller engine: triggers every time any reef dweller is played!
	if d.Animal.IsReef {
		reefCount := 0
		for _, id := range p.Played {
			if pd, err := game.RulesDefinition(s.Ruleset, id); err == nil && pd.Kind == "animal" && pd.Animal.IsReef {
				reefCount++
			}
		}
		val += float64(1+reefCount) * 1.25 * (0.4 + 0.6*invest)
	}
	return val
}

func canBuildAnimalHousing(p *game.Player, d game.Definition, geo *MapBitGeometry, tempo TempoProfile) bool {
	if geo == nil {
		return true
	}
	a := d.Animal
	// Check flock ability: can share an existing occupied standard enclosure of size >= a.Size.
	for _, ab := range a.Abilities {
		if ab.Type == "flock_animal" {
			for _, enc := range p.Enclosures {
				if enc.Kind == "enclosure" && enc.Animal != "" &&
					game.EffectiveEnclosureSize(p, enc) >= a.Size &&
					game.AnimalTerrainSatisfied(p, enc.Cells, a) {
					return true
				}
			}
		}
	}

	occ, _, tunnels := geo.OccupiedMasks(p)
	_, buildUp := game.ActionSlotPower(p, "build")
	// Check whether player has Build II or could plausibly upgrade Build before game ends.
	canReachBuild2 := buildUp || (!tempo.IsEndgame && tempo.EstRemTurns >= 4.0)
	terrainAllowed := sliceContainsStr(p.Played, "219")

	// Check standard enclosure buildability across sizes >= a.Size.
	if a.Standard {
		for sz := max(1, a.Size); sz <= 5; sz++ {
			shapeIdx := ShapeIndexForKind("enclosure", sz)
			if geo.HasLegalPlacement(shapeIdx, occ, tunnels, canReachBuild2, terrainAllowed, false, a.Water, a.Rock) {
				// Also verify player isn't completely broke on last turns.
				if !tempo.IsEndgame || p.Money >= 2*sz {
					return true
				}
			}
		}
	}

	// Check special enclosure buildability (reptile house, aviary, petting zoo, aquariums).
	for _, sp := range a.Special {
		var kinds []string
		switch sp.Type {
		case "petting_zoo":
			kinds = []string{"petting_zoo"}
		case "reptile_house":
			kinds = []string{"reptile_house"}
		case "large_bird_aviary", "aviary":
			kinds = []string{"large_bird_aviary"}
		case "aquarium":
			kinds = []string{"small_aquarium", "large_aquarium"}
		}
		for _, k := range kinds {
			alreadyBuilt := false
			for _, enc := range p.Enclosures {
				if enc.Kind == k {
					alreadyBuilt = true
					break
				}
			}
			if alreadyBuilt {
				continue
			}
			needUp := k == "reptile_house" || k == "large_bird_aviary"
			if needUp && !canReachBuild2 {
				continue
			}
			shapeIdx := ShapeIndexForKind(k, 0)
			needW, needR := a.Water, a.Rock
			if k == "small_aquarium" {
				needW = max(needW, 1)
			} else if k == "large_aquarium" {
				needW = max(needW, 2)
			}
			if geo.HasLegalPlacement(shapeIdx, occ, tunnels, canReachBuild2, terrainAllowed, false, needW, needR) {
				return true
			}
		}
	}
	return false
}

func hasReleaseRouteForSize(s *game.State, p *game.Player, minSize int) bool {
	if len(p.Played) == 0 || minSize <= 0 {
		return false
	}
	for _, proj := range s.Projects {
		pd, err := game.RulesDefinition(s.Ruleset, proj.ID)
		if err != nil || pd.Project.Condition.Type != "release_animal" {
			continue
		}
		if sliceContainsStr(p.Claimed, proj.ID) {
			continue
		}
		for _, enc := range p.Enclosures {
			if enc.Kind == "enclosure" && enc.Animal != "" && game.EffectiveEnclosureSize(p, enc) >= minSize {
				return true
			}
		}
	}
	return false
}

func evalSponsorCard(
	s *game.State,
	p *game.Player,
	who int,
	d game.Definition,
	geo *MapBitGeometry,
	tempo TempoProfile,
	t1Bonus float64,
) CardEvalDetail {
	det := CardEvalDetail{
		CardID:     d.ID,
		Kind:       "sponsor",
		Realizable: true,
	}
	effLevel := game.EffectiveSponsorLevel(p, d)
	det.EffectiveCost = effLevel
	det.CondsMet = game.SponsorRequirementsSatisfied(s, p, d)

	// S02/S06 unique building geometric realizability check via uint64 bitmasks.
	if d.Sponsor.UniqueBuilding.Present {
		det.Realizable = canPlaceUniqueSponsorBuilding(p, d, geo)
		if !det.Realizable {
			det.NetVP = 0.35
			det.HandOptionVP = 0.20
			return det
		}
	}

	// Rule-grounded valuation of printed rewards + parsed effects (replaces len(Effects)!).
	invest := 1.0 - 0.65*tempo.Progress
	val := 0.0
	pr := d.Sponsor.PrintedRewards
	val += float64(pr.Appeal) * 1.0
	val += float64(pr.Conservation) * (2.6 + 0.3*tempo.Progress)
	val += float64(pr.Reputation) * (1.1 * (0.5 + 0.5*invest))
	val += float64(pr.Money) * (0.30 - 0.16*tempo.Progress)

	// Provided icons contribute toward projects, animal prereqs, and endgame cards.
	iconCount := 0
	for _, cnt := range d.Sponsor.ProvidedIcons {
		iconCount += cnt
	}
	val += float64(iconCount) * (0.85 * (0.45 + 0.55*invest))

	// Parse every SponsorEffect semantically.
	effects, err := game.SponsorEffectsParsed(d)
	if err == nil {
		nPlayers := float64(max(1, len(s.Players)))
		for _, eff := range effects {
			val += scoreSingleSponsorEffect(eff, tempo, nPlayers, invest)
		}
	}

	// Evaluate live endgame scoring value directly using the real engine evaluator!
	if res, err := s.EvaluateSponsor(who, d.ID); err == nil {
		endVP := float64(res.Appeal) + float64(res.Conservation)*2.75
		if endVP > 0 {
			val += endVP * (0.55 + 0.45*tempo.Progress)
		}
	}

	// Unique building gives board coverage + enclosure/income potential.
	if d.Sponsor.UniqueBuilding.Present {
		val += float64(d.Sponsor.UniqueBuilding.Size) * 0.45 * (0.5 + 0.5*invest)
	}

	// Higher sponsor level requires more action strength (opportunity cost).
	levelCost := float64(max(0, effLevel-2)) * 0.35
	condFactor := 1.0
	if !det.CondsMet {
		condFactor = 0.55 - 0.30*tempo.Urgency
	}

	net := (val+t1Bonus)*condFactor - levelCost
	if net < 0.35 {
		net = 0.35
	}
	det.NetVP = net
	handFrac := 0.25
	if det.CondsMet && effLevel <= 5 {
		handFrac = 0.30
	}
	det.HandOptionVP = clampF(net*handFrac, 0.20, 4.5)
	return det
}

func scoreSingleSponsorEffect(eff game.SponsorEffect, tempo TempoProfile, nPlayers, invest float64) float64 {
	when := game.SponsorEffectWhen(eff)
	switch when {
	case "immediate":
		return scoreSponsorGainMagnitude(eff, tempo, invest)
	case "break":
		// Break income/appeal/card effects scale with real remaining breaks (EstRemBreaks)!
		perBreak := scoreSponsorGainMagnitude(eff, tempo, invest)
		return perBreak * clampF(tempo.EstRemBreaks, 0, 4.5) * 0.85
	case "continuous":
		switch eff.Op {
		case "discount_animal_cost":
			return 2.8 * invest
		case "donation_money_discount":
			return 2.2 * invest
		case "allow_cover_terrain", "ignore_terrain_adjacency_requirements":
			return 2.4 * invest
		case "override_effective_enclosure_size":
			return 2.0 * invest
		case "replace_task_strength":
			return 2.6 * invest
		case "allow_repeat_support":
			return 1.8 * invest
		case "waive_one_animal_requirement":
			return 2.4 * invest
		default:
			return 1.5 * invest
		}
	case "end", "endgame":
		// Baseline future potential of endgame-scoring sponsors (actual current progress is
		// already added via EvaluateSponsor, so keep this modest to avoid double counting).
		return 1.6 * invest
	default:
		// Triggered ongoing effects (e.g. #201 Scientist, #231, #251 Polar Bear Exhibit, #282).
		trig := game.SponsorEffectEvent(eff)
		if trig.Event == "" {
			return 0.6 * invest
		}
		perTrig := scoreSponsorGainMagnitude(eff, tempo, invest)
		if perTrig <= 0 {
			perTrig = 1.0
		}
		// Estimate realistic trigger frequency over remaining turns!
		// Crucial S06 insight: late-game passive draw/money engines decay sharply as EstRemTurns drops.
		ratePerTurn := 0.22
		switch trig.Event {
		case "play_animal", "animal_played":
			ratePerTurn = 0.28
		case "play_sponsor", "sponsor_played":
			ratePerTurn = 0.16
		case "build", "building_placed":
			ratePerTurn = 0.24
		case "support_project", "project_supported":
			ratePerTurn = 0.12
		case "break":
			return perTrig * clampF(tempo.EstRemBreaks, 0, 4.5) * 0.85
		}
		// Multi-player triggers (scope="any_player" or "other_players", e.g. #251 / #282)
		// scale directly with player count!
		scopeMult := 1.0
		if trig.Scope == "any_player" {
			scopeMult = nPlayers
		} else if trig.Scope == "other_players" {
			scopeMult = max(1.0, nPlayers-1.0)
		}
		expectedTriggers := clampF(ratePerTurn*scopeMult*tempo.EstRemTurns, 0, 8.0)
		return clampF(perTrig*expectedTriggers*0.65, 0, 7.5)
	}
}

func scoreSponsorGainMagnitude(eff game.SponsorEffect, tempo TempoProfile, invest float64) float64 {
	total := 0.0
	resPrice := func(res string, amt int) float64 {
		a := float64(amt)
		switch res {
		case "appeal":
			return a * 1.0
		case "conservation":
			return a * 2.7
		case "reputation":
			return a * (1.0 * (0.4 + 0.6*invest))
		case "money":
			return a * (0.30 - 0.16*tempo.Progress)
		case "x", "x_tokens":
			return a * (1.15 * (0.5 + 0.5*invest))
		case "draw", "card", "cards":
			return a * (0.95 * (0.35 + 0.65*invest))
		default:
			return a * 0.5
		}
	}
	if len(eff.Resources) > 0 {
		for k, v := range eff.Resources {
			total += resPrice(k, v)
		}
	}
	if eff.Resource != "" {
		cnt := 1
		if len(eff.Count) > 0 {
			var n int
			if json.Unmarshal(eff.Count, &n) == nil && n > 0 {
				cnt = n
			} else {
				cnt = 2 // dynamic expression (icon count etc.)
			}
		}
		total += resPrice(eff.Resource, cnt)
	}
	if eff.Draw > 0 {
		total += resPrice("draw", eff.Draw)
	}
	for _, g := range eff.Gains {
		total += scoreSponsorGainMagnitude(g, tempo, invest)
	}
	if eff.Building != "" {
		total += 2.2 * (0.5 + 0.5*invest)
	}
	if total == 0 {
		total = 0.8 * (0.4 + 0.6*invest)
	}
	return total
}

func canPlaceUniqueSponsorBuilding(p *game.Player, d game.Definition, geo *MapBitGeometry) bool {
	if !d.Sponsor.UniqueBuilding.Present || geo == nil {
		return true
	}
	shape := make([]game.Hex, 0, len(d.Sponsor.UniqueBuilding.Cells))
	for _, cell := range d.Sponsor.UniqueBuilding.Cells {
		shape = append(shape, game.Hex{Q: cell[0], R: cell[1]})
	}
	if len(shape) == 0 {
		return true
	}
	occ, _, tunnels := geo.OccupiedMasks(p)
	liveWater, liveRock := geo.LiveTerrainMasks(occ, tunnels)
	terrainAllowed := sliceContainsStr(p.Played, "219")
	pl := d.Sponsor.UniqueBuilding.Placement
	needW := max(d.Sponsor.UniqueBuilding.Water, pl.Water)
	needR := max(d.Sponsor.UniqueBuilding.Rock, pl.Rock)

	footprints := geo.PrecomputeShape(shape)
	for _, fp := range footprints {
		if !geo.IsFootprintLegal(fp, occ, true, terrainAllowed, pl.Disconnected, false, 0) {
			continue
		}
		if pl.MinBorder > 0 && int(fp.BorderCount) < pl.MinBorder {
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
		return true
	}
	return false
}

func evalProjectCard(
	s *game.State,
	p *game.Player,
	who int,
	d game.Definition,
	tempo TempoProfile,
	t1Bonus float64,
) CardEvalDetail {
	det := CardEvalDetail{
		CardID:     d.ID,
		Kind:       d.Kind,
		Realizable: true,
		CondsMet:   true,
	}
	metric, err := game.EvaluateMetric(s, who, d.Project.Condition)
	if err != nil {
		det.NetVP = 2.0
		det.HandOptionVP = 0.8
		return det
	}
	best := 0.0
	for _, slot := range d.Project.Slots {
		req := max(d.Project.Condition.Minimum, slot.Condition.Minimum)
		if req <= 0 {
			continue
		}
		ratio := clampF(float64(metric)/float64(req), 0, 1)
		cpVal := float64(slot.Reward.Conservation) * 2.8
		best = max(best, cpVal*ratio*ratio)
	}
	det.NetVP = max(1.2, 1.5+best+t1Bonus)
	det.HandOptionVP = clampF(det.NetVP*0.32, 0.4, 4.5)
	return det
}

func animalTagSynergy(s *game.State, who int, a game.AnimalFacts, tempo TempoProfile) float64 {
	if s == nil || who < 0 || who >= len(s.Players) {
		return 0
	}
	p := &s.Players[who]
	syn := 0.0
	for _, proj := range s.Projects {
		if sliceContainsStr(p.Claimed, proj.ID) {
			continue
		}
		pd, err := game.RulesDefinition(s.Ruleset, proj.ID)
		if err != nil {
			continue
		}
		matches := false
		if pd.Project.Condition.Tag != "" {
			for _, t := range a.Tags {
				if CanonicalTag(t) == CanonicalTag(pd.Project.Condition.Tag) {
					matches = true
					break
				}
			}
		} else if pd.Project.Condition.Type == "distinct_animal_tags" || pd.Project.Condition.Type == "distinct_continent_tags" {
			matches = true
		}
		if matches {
			// Check open slots on this project (-1 == open; -2 == blocked 2P slot, >=0 == occupied).
			open := 0
			for tier := range pd.Project.Slots {
				if tier < len(proj.Occupied) && proj.Occupied[tier] == -1 {
					open++
				}
			}
			if open > 0 {
				syn += 0.55 * float64(open) / float64(max(1, len(pd.Project.Slots)))
			}
		}
	}
	return clampF(syn*(1.0-0.3*tempo.Progress), 0, 2.2)
}

func countMissingAnimalReqs(s *game.State, p *game.Player, who int, a game.AnimalFacts) int {
	if len(a.Requirements) == 0 {
		return 0
	}
	icons, err := s.Icons(who)
	if err != nil {
		return len(a.Requirements)
	}
	needed := map[string]int{}
	for _, r := range a.Requirements {
		needed[r]++
	}
	missing := 0
	for req, cnt := range needed {
		have := 0
		switch req {
		case "animals_2", "build_2", "cards_2", "association_2", "sponsors_2":
			kind := req[:len(req)-2]
			if _, up := game.ActionSlotPower(p, kind); up {
				have = cnt
			}
		case "reputation_3", "reputation_6", "reputation_9":
			// Simplified threshold check.
			if p.Reputation >= 9 || (req == "reputation_6" && p.Reputation >= 6) || (req == "reputation_3" && p.Reputation >= 3) {
				have = cnt
			}
		default:
			if v, ok := icons[req]; ok {
				have = v
			} else if req == "pet" {
				have = icons["petting"]
			} else if req == "research" {
				have = icons["science"]
			}
		}
		if have < cnt {
			missing += cnt - have
		}
	}
	return missing
}

func hasAvailableBonus(p *game.Player, id string) bool {
	if p == nil {
		return false
	}
	have, used := 0, 0
	for _, b := range p.BonusTiles {
		if b == id {
			have++
		}
	}
	for _, b := range p.UsedBonusTiles {
		if b == id {
			used++
		}
	}
	return have > used
}

// EvalLeafMech computes the principled, rule-grounded VP-equivalent state evaluation
// for H2-Mech (used when ModeMask == 0 bootstrap, Phase A uncovered modes, or 1P solo).
//
// Zero legacy 1.8/1.9/2.0-v3 weights are imported. Every term is grounded directly
// in Ark Nova's real scoring track (BGAScore), real EvaluateFinalCard/EvaluateSponsor,
// real break income * remaining breaks, real housing/packing bitmasks, and public
// opponent comparison (strictly zero dark-information leakage).
func EvalLeafMech(
	s *game.State,
	who int,
	known map[string]bool,
	priors *Priors,
	modeBit uint32,
) float64 {
	if s == nil || who < 0 || who >= len(s.Players) {
		return 0
	}
	// Terminal state: exact tabletop VP margin (or pure tabletop VP in 1P solo).
	// Using BGAScore - 100 keeps 1P solo continuous with evalPlayerMechVP (zero +100 cliff).
	if s.Phase == "ended" || s.Phase == "exerciseComplete" {
		myVP := float64(game.BGAScore(s.Players[who].Appeal, s.Players[who].Conservation) - 100)
		if len(s.Players) == 1 {
			return myVP
		}
		bestOpp := math.Inf(-1)
		for i := range s.Players {
			if i == who {
				continue
			}
			ov := float64(game.BGAScore(s.Players[i].Appeal, s.Players[i].Conservation) - 100)
			if ov > bestOpp {
				bestOpp = ov
			}
		}
		// Exact win/loss bonus + score margin (matches 20*win + 0.2*mgn scale).
		diff := myVP - bestOpp
		winTerm := 0.0
		if diff > 0 {
			winTerm = 20.0
		} else if diff < 0 {
			winTerm = -20.0
		} else {
			// Tie-breaker: supported conservation projects.
			mySup := len(s.Players[who].Supports)
			oppSup := 0
			for i := range s.Players {
				if i != who && float64(game.BGAScore(s.Players[i].Appeal, s.Players[i].Conservation)-100) == bestOpp {
					if len(s.Players[i].Supports) > oppSup {
						oppSup = len(s.Players[i].Supports)
					}
				}
			}
			if mySup > oppSup {
				winTerm = 20.0
			} else if mySup < oppSup {
				winTerm = -20.0
			}
		}
		return winTerm + diff
	}

	tempo := ComputeTempo(s, who)
	// If T4 priors are active for this mode, refine remaining turns & breaks.
	if priors != nil && priors.SupportsMode(modeBit) {
		tp := priors.TempoFor(len(s.Players), s.Ruleset == "marine", s.Players[who].TurnsTaken, modeBit)
		if tp.EstRemTurns > 0 {
			tempo.EstRemTurns = float64(tp.EstRemTurns)
		}
		if tp.EstRemBreaks >= 0 {
			tempo.EstRemBreaks = float64(tp.EstRemBreaks)
		}
	}

	ownVP := evalPlayerMechVP(s, who, true, known, tempo, priors, modeBit)

	// 1P solo mode: optimize pure own score & turn efficiency (no opponent reference).
	if len(s.Players) == 1 {
		return ownVP
	}

	// 2-4P multiplayer: compare against strongest public opponent(s) to properly
	// account for break externalities, denial, attack/venom, and endgame races.
	bestOpp := math.Inf(-1)
	sumOpp := 0.0
	oppCount := 0
	for i := range s.Players {
		if i == who {
			continue
		}
		ov := evalPlayerMechVP(s, i, false, nil, tempo, priors, modeBit)
		if ov > bestOpp {
			bestOpp = ov
		}
		sumOpp += ov
		oppCount++
	}
	oppRef := bestOpp
	if oppCount > 1 {
		meanOpp := sumOpp / float64(oppCount)
		oppRef = 0.72*bestOpp + 0.28*meanOpp
	}

	// Keep oppWeight constant (0.65) across FinalTriggered: switching oppWeight across
	// FinalTriggered (e.g. 0.65 -> 0.85) introduces a phantom -22..-27 VP anti-crossing
	// cliff (especially under BGA +100 offset or positive endgame oppRef), while midgame
	// sibling differences remain 100% invariant (constant -35.0 shift from BGA->tabletop VP).
	const oppWeight = 0.65
	return ownVP - oppWeight*oppRef
}

// evalPlayerMechVP evaluates one player's VP-equivalent position.
// For isSelf==false, strictly inspects ONLY public fields (zero dark-info leakage).
func evalPlayerMechVP(
	s *game.State,
	seat int,
	isSelf bool,
	known map[string]bool,
	tempo TempoProfile,
	priors *Priors,
	modeBit uint32,
) float64 {
	p := &s.Players[seat]
	geo := GeometryForMap(p.MapID)
	invest := 1.0 - 0.70*tempo.Progress

	// 1. Exact tabletop VP track score (Appeal - ConservationThreshold(CP) = BGAScore - 100).
	baseVP := float64(game.BGAScore(p.Appeal, p.Conservation) - 100)

	// Early CP track milestone option value (CP 0..10 unlocks upgrades/workers/bonuses
	// and bridges toward 3-VP/CP territory above CP 10).
	cpMilestoneOpt := float64(min(p.Conservation, 10)) * 0.90 * (1.0 - 0.65*tempo.Progress)

	// 2. Real endgame scoring potential (EvaluateFinalCard for own known objectives +
	// EvaluateSponsor + delayedSponsorScoring for public played sponsors).
	// Subtract 100 from ProjectedFinalScore (which is in BGAScore units) so projEnd - baseVP
	// stays an exact invariant endgame bonus delta!
	endBonus := 0.0
	if isSelf {
		projEnd := game.ProjectedFinalScore(s, seat, known) - 100.0
		endBonus = (projEnd - baseVP) * (0.55 + 0.45*tempo.Progress)
	} else {
		// Opponents: ONLY evaluate public played sponsors (never private objectives).
		for _, id := range p.Played {
			d, err := game.RulesDefinition(s.Ruleset, id)
			if err != nil || d.Kind != "sponsor" {
				continue
			}
			if res, err := s.EvaluateSponsor(seat, id); err == nil {
				endBonus += (float64(res.Appeal) + float64(res.Conservation)*2.6) * (0.55 + 0.45*tempo.Progress)
			}
		}
	}

	// 3. Liquid cash (concave marginal utility) & recurring break income * EstRemBreaks.
	moneyVP := mechMoneyVP(p.Money) * (1.0 - 0.60*tempo.Urgency)
	breakInc := game.TotalBreakIncome(p)
	incomeVP := mechIncomeUtility(breakInc) * clampF(tempo.EstRemBreaks, 0, 4.2) * 0.25 * (1.0 - 0.50*tempo.Urgency)

	// 4. Development & action efficiency assets.
	upgrades := 0
	assocUp := false
	venomCnt := 0
	constrictCnt := 0
	for _, a := range p.Actions {
		if a.Upgraded {
			upgrades++
			if a.Kind == "association" {
				assocUp = true
			}
		}
		if a.Venom {
			venomCnt++
		}
		if a.Constricted {
			constrictCnt++
		}
	}
	upgLimit := game.ActionUpgradeLimit(s, p)
	effUpg := min(upgrades, upgLimit)
	upgradeVP := float64(effUpg) * 4.2 * invest
	if assocUp {
		upgradeVP += 1.1 * invest
	}

	workerVP := float64(max(0, p.Workers-1)) * 4.0 * invest
	availWorkerVP := float64(p.Available) * 0.75 * (0.35 + 0.65*(1.0-tempo.BreakRatio)) * (0.35 + 0.65*invest)
	partnerVP := float64(len(p.Partners)) * 2.4 * invest
	uniVP := float64(len(p.Universities)) * 2.5 * invest
	if sliceContainsStr(p.Universities, "hand") {
		uniVP += 0.7 * invest
	}
	repVP := float64(p.Reputation)*(0.90+0.55*invest) + float64(game.ReputationRange(p.Reputation))*0.30*invest
	xVP := mechXTokenVP(p.X) * (0.45 + 0.55*invest)

	// Unused gray bonus tiles & active multipliers.
	bonusTileVP := 0.0
	usedCount := map[string]int{}
	for _, u := range p.UsedBonusTiles {
		usedCount[u]++
	}
	for _, b := range p.BonusTiles {
		if usedCount[b] > 0 {
			usedCount[b]--
			continue
		}
		bonusTileVP += 2.0 * (0.4 + 0.6*invest)
	}
	multVP := 0.0
	for _, cnt := range p.Multipliers {
		multVP += float64(cnt) * 2.3 * (0.45 + 0.55*invest)
	}
	debuffVP := -float64(venomCnt)*1.45 - float64(constrictCnt)*0.90

	// 5. Installed ongoing sponsor engines & remaining card tokens (S06).
	sponsorEngineVP := 0.0
	nPlayers := float64(max(1, len(s.Players)))
	for _, id := range p.Played {
		d, err := game.RulesDefinition(s.Ruleset, id)
		if err != nil || d.Kind != "sponsor" {
			continue
		}
		effs, err := game.SponsorEffectsParsed(d)
		if err != nil {
			continue
		}
		cardEng := 0.0
		for _, eff := range effs {
			when := game.SponsorEffectWhen(eff)
			if when == "immediate" || when == "end" || when == "endgame" {
				continue // immediate already realized; endgame already scored via EvaluateSponsor
			}
			cardEng += scoreSingleSponsorEffect(eff, tempo, nPlayers, invest)
		}
		sponsorEngineVP += clampF(cardEng, 0, 5.5) * 0.45
	}
	for _, tok := range p.CardTokens {
		if tok > 0 {
			sponsorEngineVP += float64(min(tok, 4)) * 0.95 * (0.4 + 0.6*invest)
		}
	}

	// 6. Unclaimed public conservation project progress (convex readiness).
	projProgressVP := 0.0
	for _, proj := range s.Projects {
		if sliceContainsStr(p.Claimed, proj.ID) {
			continue
		}
		pd, err := game.RulesDefinition(s.Ruleset, proj.ID)
		if err != nil {
			continue
		}
		metric, err := game.EvaluateMetric(s, seat, pd.Project.Condition)
		if err != nil || metric <= 0 {
			continue
		}
		best := 0.0
		for tier, slot := range pd.Project.Slots {
			if tier < len(proj.Occupied) && proj.Occupied[tier] != -1 {
				continue
			}
			req := max(pd.Project.Condition.Minimum, slot.Condition.Minimum)
			if req <= 0 {
				continue
			}
			r := clampF(float64(metric)/float64(req), 0, 1)
			// Keep strictly below actual claim reward so claiming always beats waiting.
			best = max(best, float64(slot.Reward.Conservation)*1.15*r*r)
		}
		projProgressVP += best
	}

	// 7. Hand valuation (S02 realizability-gated for self; anonymous count for opponents).
	handVP := 0.0
	hLim := game.HandLimit(p)
	if isSelf {
		cardVals := make([]float64, 0, len(p.Hand))
		for _, id := range p.Hand {
			if known != nil && known[id] {
				ce := EvaluateCardInContext(s, seat, id, geo, tempo, priors, modeBit)
				cardVals = append(cardVals, ce.HandOptionVP)
			} else {
				// Unknown drawn card: neutral expected option value (never leaks identity).
				cardVals = append(cardVals, 0.95*(0.40+0.60*invest))
			}
		}
		sort.Slice(cardVals, func(i, j int) bool { return cardVals[i] > cardVals[j] })
		for idx, cv := range cardVals {
			if idx < hLim {
				handVP += cv
			} else if tempo.BreakDist <= 2 {
				// Cards above hand limit right before a break only provide selection value.
				handVP += min(0.25, cv*0.25)
			} else {
				handVP += cv * 0.55
			}
		}
		// Stored cards (Map 13 Caves) retain modest retrieval option value.
		handVP += float64(len(p.Stored)) * 0.70 * (0.4 + 0.6*invest)
	} else {
		// Strictly hand count only for opponents.
		keepable := min(len(p.Hand), hLim)
		excess := max(0, len(p.Hand)-hLim)
		handVP = float64(keepable)*1.05*(0.4+0.6*invest) + float64(excess)*0.30*(0.4+0.6*invest)
	}

	// 8. Housing, board packing (uint64 bitmask), map coverage, and S05 saturation.
	housingVP := evalHousingAndBoardMech(s, p, seat, isSelf, known, geo, tempo, invest)

	// 9. Queued mandatory gains if evaluating an unclosed/boundary state.
	queuedVP := 0.0
	if s.Resolution != nil && s.Resolution.Player == seat {
		for _, grp := range s.Resolution.Groups {
			for _, eff := range grp {
				if eff.Owner != nil && *eff.Owner != seat {
					continue
				}
				if eff.Op == "gain" || eff.Op == "project_gain" {
					switch eff.Resource {
					case "appeal":
						queuedVP += float64(eff.Amount) * 1.0
					case "conservation":
						queuedVP += float64(eff.Amount) * 2.7
					case "reputation":
						queuedVP += float64(eff.Amount) * 1.1
					case "money":
						queuedVP += float64(eff.Amount) * 0.25
					case "x":
						queuedVP += float64(eff.Amount) * 1.1
					}
				}
			}
		}
	}

	return baseVP + cpMilestoneOpt + endBonus + moneyVP + incomeVP +
		upgradeVP + workerVP + availWorkerVP + partnerVP + uniVP + repVP + xVP +
		bonusTileVP + multVP + debuffVP + sponsorEngineVP + projProgressVP +
		handVP + housingVP + queuedVP
}

func evalHousingAndBoardMech(
	s *game.State,
	p *game.Player,
	seat int,
	isSelf bool,
	known map[string]bool,
	geo *MapBitGeometry,
	tempo TempoProfile,
	invest float64,
) float64 {
	val := 0.0
	// Empty standard enclosures & special enclosures remaining capacity.
	emptyStd := 0
	for _, enc := range p.Enclosures {
		switch enc.Kind {
		case "enclosure":
			if enc.Animal == "" {
				emptyStd++
				// Diminishing returns for hoarding too many empty enclosures simultaneously.
				mult := 1.0
				if emptyStd > 2 {
					mult = 0.55
				}
				sz := game.EffectiveEnclosureSize(p, enc)
				val += (0.65 + 0.30*float64(sz)) * mult * (0.35 + 0.65*invest)
			}
		case "petting_zoo":
			rem := max(0, 3-game.EnclosureLoad(enc))
			val += float64(rem) * 0.65 * invest
		case "reptile_house", "large_bird_aviary", "large_aquarium":
			rem := max(0, 5-game.EnclosureLoad(enc))
			val += float64(rem) * 0.55 * invest
		case "small_aquarium":
			rem := max(0, 2-game.EnclosureLoad(enc))
			val += float64(rem) * 0.65 * invest
		}
	}

	// Self-only: extra ready-housing synergy for known playable animals in hand,
	// strictly capped so actually playing the animal always gains VP.
	if isSelf && known != nil {
		matched := 0
		usedEnc := map[int]bool{}
		for _, id := range p.Hand {
			if !known[id] || matched >= 2 {
				continue
			}
			d, err := game.RulesDefinition(s.Ruleset, id)
			if err != nil || d.Kind != "animal" || !d.Animal.Standard {
				continue
			}
			for _, enc := range p.Enclosures {
				if enc.Kind == "enclosure" && enc.Animal == "" && !usedEnc[enc.ID] &&
					game.EffectiveEnclosureSize(p, enc) >= d.Animal.Size &&
					game.AnimalTerrainSatisfied(p, enc.Cells, d.Animal) {
					usedEnc[enc.ID] = true
					matched++
					val += 0.95 * (0.45 + 0.55*invest)
					break
				}
			}
		}
	}

	if geo == nil {
		return val
	}
	occ, _, _ := geo.OccupiedMasks(p)
	pm := geo.ComputePackingMetrics(occ)

	// Packing cleanliness: avoid creating dead 1-hex / 2-hex islands.
	val -= float64(pm.Isolated1Count) * 0.38
	val -= float64(pm.Isolated2Count) * 0.16
	val -= float64(pm.DeadEndCount) * 0.05

	// Full-map coverage and Map 13 regional coverage closeness.
	if geo.HasFullCover {
		if pm.FreeLandCount == 0 {
			// Full cover immediate reward is already on tracks; no double count.
		} else if pm.FreeLandCount < 10 {
			closeness := float64(10-pm.FreeLandCount) / 10.0
			val += 2.6 * closeness * closeness * (0.4 + 0.6*invest)
		}
	}
	for r := 0; r < geo.RegionCount; r++ {
		rm := geo.RegionMasks[r]
		if rm == 0 {
			continue
		}
		missing := bits.OnesCount64(uint64(rm &^ occ))
		if missing > 0 && missing < 6 {
			closeness := float64(6-missing) / 6.0
			val += 1.4 * closeness * closeness * (0.4 + 0.6*invest)
		}
	}

	// S05 saturation guard on board state for excess pavilions/kiosks.
	if isSelf {
		pavPen := KioskPavilionSaturationPenalty(s, seat, known, "pavilion")
		kioskPen := KioskPavilionSaturationPenalty(s, seat, known, "kiosk")
		val -= 0.55*pavPen + 0.45*kioskPen
	}
	return val
}

func mechMoneyVP(money int) float64 {
	if money <= 0 {
		return 0
	}
	v := float64(min(money, 15)) * 0.42
	if money > 15 {
		v += float64(min(money, 35)-15) * 0.24
	}
	if money > 35 {
		v += float64(min(money, 55)-35) * 0.10
	}
	if money > 55 {
		v += float64(money-55) * 0.02
	}
	return v
}

func mechIncomeUtility(inc int) float64 {
	if inc <= 0 {
		return 0
	}
	v := float64(min(inc, 15)) * 1.0
	if inc > 15 {
		v += float64(min(inc, 28)-15) * 0.65
	}
	if inc > 28 {
		v += float64(min(inc, 42)-28) * 0.35
	}
	if inc > 42 {
		v += float64(inc-42) * 0.15
	}
	return v
}

func mechXTokenVP(x int) float64 {
	if x <= 0 {
		return 0
	}
	v := float64(min(x, 2)) * 1.35
	if x > 2 {
		v += float64(min(x, 4)-2) * 0.95
	}
	if x > 4 {
		v += float64(x-4) * 0.55
	}
	return v
}

// ComputeOrthogonalRHex computes the strictly bounded orthogonal residual R_hex
// in [-2.5, +2.5] VP when ValueNet is active and the candidate placed a building.
// Zero double counting: never credits immediate coverage bonuses or income already
// applied to s_leaf by Apply.
func ComputeOrthogonalRHex(
	before, after *game.State,
	who int,
	known map[string]bool,
	c game.Command,
) float32 {
	if before == nil || after == nil || who < 0 || who >= len(before.Players) || who >= len(after.Players) {
		return 0
	}
	bp := &before.Players[who]
	ap := &after.Players[who]
	if len(ap.Enclosures) <= len(bp.Enclosures) {
		return 0
	}
	geo := GeometryForMap(ap.MapID)
	beforeOcc, _, _ := geo.OccupiedMasks(bp)
	afterOcc, _, _ := geo.OccupiedMasks(ap)
	placedMask := afterOcc &^ beforeOcc
	if placedMask == 0 {
		return 0
	}

	// Identify the newly built structure kind & adjacency for kiosks.
	newEnc := ap.Enclosures[len(ap.Enclosures)-1]
	kind := newEnc.Kind
	kioskAdj := 0
	if kind == "kiosk" {
		if m, ok := geo.CellsToMask(newEnc.Cells); ok {
			kioskAdj = bits.OnesCount64(uint64(geo.NeighborsOf(m) & afterOcc))
		}
	}

	// S05 objective saturation flags.
	sats := InspectObjectiveSaturation(after, who, known)
	kioskSat := false
	pavSat := false
	for _, info := range sats {
		if info.Saturated && info.CardID == "015" {
			kioskSat = true
			pavSat = true
		}
	}
	kiosks, pavs := 0, 0
	for _, e := range ap.Enclosures {
		if e.Kind == "kiosk" {
			kiosks++
		} else if e.Kind == "pavilion" {
			pavs++
		}
	}
	if !pavSat && pavs >= 4 {
		wantsPav := false
		for _, info := range sats {
			if info.WantsPavilion && !info.Saturated {
				wantsPav = true
			}
		}
		if !wantsPav || pavs > kiosks+1 {
			pavSat = true
		}
	}
	if !kioskSat && kiosks >= 5 {
		wantsK := false
		for _, info := range sats {
			if info.WantsKiosk && !info.Saturated {
				wantsK = true
			}
		}
		if !wantsK {
			kioskSat = true
		}
	}

	rHex := geo.ComputeRHex(beforeOcc, afterOcc, placedMask, kind, kioskAdj, kioskSat, pavSat)
	return clampF32(rHex, -MaxRHexVP, MaxRHexVP)
}
