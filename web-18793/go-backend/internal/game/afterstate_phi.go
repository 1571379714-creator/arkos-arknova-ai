package game

import (
	"fmt"
	"math"
)

// AfterstatePhi extracts a zero-leakage, de-aliased, debiased 105-dimensional continuous feature vector phi(s, a).
// It strictly respects information boundaries:
// - Unknown draws from hidden deck are counted only (never inspecting hidden card identities).
// - Opponent unknown hand cards and hidden final objectives are never inspected.
// - All features are deterministic functions of the public observation state and legal post-action transition.
// - Debiased in P05-D: Unconditional action-category one-hot biases are eliminated and replaced by
//   explicit board synergy, hand-matching enclosure utility, and endgame tempo interaction features.
func AfterstatePhi(s *State, who int, cmd Command) ([]float64, error) {
	if who < 0 || who >= len(s.Players) {
		return nil, fmt.Errorf("invalid player index %d", who)
	}
	oppWho := 1 - who
	if len(s.Players) <= 1 {
		oppWho = who
	}

	pBefore := &s.Players[who]

	// Track known cards in own hand and public display before action
	knownCards := make(map[string]bool)
	for _, id := range pBefore.Hand {
		knownCards[id] = true
	}
	for _, id := range s.Display {
		knownCards[id] = true
	}

	// Record original slot and power for the action
	origSlot := 1
	origUpgraded := false
	for i, ac := range pBefore.Actions {
		if ac.Kind == cmd.Action {
			origSlot = i + 1
			origUpgraded = ac.Upgraded
			break
		}
	}
	origPower := origSlot
	if origUpgraded && origPower < 5 {
		// power rule for upgraded
	}

	// Execute single-step transition
	sPrime, err := Apply(Clone(s), cmd)
	if err != nil {
		return nil, fmt.Errorf("failed to apply action %s: %w", cmd.Action, err)
	}

	pAfter := &sPrime.Players[who]
	oppAfter := &sPrime.Players[oppWho]

	// Determine unknown card draws: cards in hand after action that were not in knownCards
	unknownDrawCount := 0
	for _, id := range pAfter.Hand {
		if !knownCards[id] {
			unknownDrawCount++
		}
	}

	features := make([]float64, 0, 105)

	// Helper for income
	calcIncome := func(p *Player) float64 {
		return float64(appealIncome(p.Appeal) + kioskIncome(p) + mapIncome(p) + p.Income)
	}
	incBefore := calcIncome(pBefore)
	incAfter := calcIncome(pAfter)

	// Group 1: Player Tracks & Core Resources (15 dims)
	features = append(features,
		float64(pAfter.Appeal)/100.0,
		float64(pAfter.Appeal-pBefore.Appeal)/20.0,
		float64(pAfter.Conservation)/40.0,
		float64(pAfter.Conservation-pBefore.Conservation)/10.0,
		float64(pAfter.Reputation)/15.0,
		float64(pAfter.Reputation-pBefore.Reputation)/5.0,
		float64(pAfter.Money)/100.0,
		float64(pAfter.Money-pBefore.Money)/50.0,
		float64(pAfter.X)/5.0,
		float64(pAfter.X-pBefore.X)/5.0,
		incAfter/30.0,
		(incAfter-incBefore)/10.0,
		float64(sPrime.Break)/float64(max(1, sPrime.BreakLimit)),
		float64(sPrime.Break-s.Break)/10.0,
		float64(ConservationThreshold(pAfter.Conservation)-pAfter.Appeal)/100.0,
	)

	// Group 2: Action Cards State Post-Action (5 kinds * 4 = 20 dims)
	// Debiased: wasExecuted set to 0.0 to prevent unconditional action class bias
	canonicalActions := []string{"animals", "build", "cards", "sponsors", "association"}
	for _, act := range canonicalActions {
		slot := 1
		upgraded := false
		for i, ac := range pAfter.Actions {
			if ac.Kind == act {
				slot = i + 1
				upgraded = ac.Upgraded
				break
			}
		}
		wasExecuted := 0.0 // debiased in P05-D
		boostSpent := 0.0
		if act == cmd.Action {
			boostSpent = float64(cmd.Boost) / 5.0
		}
		upVal := 0.0
		if upgraded {
			upVal = 1.0
		}
		features = append(features,
			float64(slot)/5.0,
			upVal,
			wasExecuted,
			boostSpent,
		)
	}

	// Group 3: Zoo Board & Enclosures (16 dims)
	countHexes := func(p *Player) int {
		total := 0
		for _, b := range p.Enclosures {
			total += len(b.Cells)
		}
		return total
	}
	hexesBefore := countHexes(pBefore)
	hexesAfter := countHexes(pAfter)

	emptyCount := 0
	totalCap := 0
	maxCap := 0
	sizeCounts := make([]int, 6) // sizes 1..5
	specialCap := 0
	kiosks := 0
	pavilions := 0

	for _, b := range pAfter.Enclosures {
		if b.Kind == "kiosk" {
			kiosks++
		} else if b.Kind == "pavilion" {
			pavilions++
		} else if b.Kind == "enclosure" && b.Animal == "" {
			emptyCount++
			cap := effectiveEnclosureSize(pAfter, b)
			totalCap += cap
			if cap > maxCap {
				maxCap = cap
			}
			if cap >= 1 && cap <= 5 {
				sizeCounts[cap]++
			}
		} else if b.Kind == "reptile_house" || b.Kind == "large_bird_aviary" || b.Kind == "petting_zoo" {
			specialCap += effectiveEnclosureSize(pAfter, b)
		}
	}

	kiosksBefore := 0
	pavilionsBefore := 0
	for _, b := range pBefore.Enclosures {
		if b.Kind == "kiosk" {
			kiosksBefore++
		} else if b.Kind == "pavilion" {
			pavilionsBefore++
		}
	}

	features = append(features,
		float64(hexesAfter)/35.0,
		float64(hexesAfter-hexesBefore)/10.0,
		float64(emptyCount)/8.0,
		float64(totalCap)/30.0,
		float64(maxCap)/8.0,
		float64(sizeCounts[1])/5.0,
		float64(sizeCounts[2])/5.0,
		float64(sizeCounts[3])/5.0,
		float64(sizeCounts[4])/5.0,
		float64(sizeCounts[5])/5.0,
		float64(specialCap)/15.0,
		float64(kiosks)/6.0,
		float64(pavilions)/6.0,
		float64(kiosks-kiosksBefore)/3.0,
		float64(pavilions-pavilionsBefore)/3.0,
		float64(len(pAfter.Enclosures))/20.0,
	)

	// Group 4: Icons, Badges & Association Supplies (23 dims)
	// Own Icons
	ownIcons, _ := sPrime.Icons(who)
	continentList := []string{"africa", "americas", "asia", "australia", "europe"}
	animalList := []string{"bird", "predator", "herbivore", "reptile", "primate"}

	ownContTotal := 0
	for _, c := range continentList {
		ownContTotal += ownIcons[c]
	}
	ownAnimalTotal := 0
	for _, a := range animalList {
		ownAnimalTotal += ownIcons[a]
	}

	features = append(features,
		float64(ownContTotal)/10.0,
		float64(ownAnimalTotal)/10.0,
		float64(ownIcons["science"])/6.0,
		float64(len(pAfter.Partners))/5.0,
		float64(len(pAfter.Partners)-len(pBefore.Partners))/3.0,
		float64(len(pAfter.Universities))/4.0,
		float64(len(pAfter.Universities)-len(pBefore.Universities))/3.0,
		float64(len(pAfter.Supports))/5.0,
		float64(len(pAfter.Supports)-len(pBefore.Supports))/3.0,
		float64(pAfter.Available)/5.0,
		float64(pAfter.Available-pBefore.Available)/3.0,
		float64(pAfter.Workers)/5.0,
	)

	// Opponent public observation (Zero leakage)
	oppIcons, _ := sPrime.Icons(oppWho)
	oppContTotal := 0
	for _, c := range continentList {
		oppContTotal += oppIcons[c]
	}
	oppAnimalTotal := 0
	for _, a := range animalList {
		oppAnimalTotal += oppIcons[a]
	}

	features = append(features,
		float64(oppAfter.Appeal)/100.0,
		float64(oppAfter.Conservation)/40.0,
		float64(oppAfter.Reputation)/15.0,
		float64(oppAfter.Money)/100.0,
		float64(len(oppAfter.Hand))/10.0,
		float64(oppAfter.Available)/5.0,
		float64(len(oppAfter.Partners))/5.0,
		float64(len(oppAfter.Universities))/4.0,
		float64(len(oppAfter.Supports))/5.0,
		float64(oppContTotal)/10.0,
		float64(oppAnimalTotal)/10.0,
	)

	// Specific continent & animal breakdown (10 dims)
	for _, c := range continentList {
		features = append(features, float64(ownIcons[c])/5.0)
	}
	for _, a := range animalList {
		features = append(features, float64(ownIcons[a])/5.0)
	}

	// Group 5: Playability, Board Synergy & Action Metadata (16 dims)
	// Evaluate only KNOWN cards remaining in hand
	knownPlayable := 0
	knownConditionsMet := 0
	knownHousingMet := 0
	knownCashReady := 0
	minKnownCost := 999.0

	// Check if any animal in hand has exact housing match from this build
	handAnimalMatched := 0.0

	for _, id := range pAfter.Hand {
		if !knownCards[id] {
			continue // zero-leakage: do NOT inspect unknown drawn cards
		}
		d, err := sPrime.definition(id)
		if err != nil || d.Kind != "animal" {
			continue
		}
		condErr := sPrime.animalConditions(pAfter, d.Animal)
		if condErr == nil {
			knownConditionsMet++
		}
		hasHouse := sPrime.animalHasHousing(pAfter, d)
		if hasHouse {
			knownHousingMet++
			if condErr == nil {
				handAnimalMatched = 1.0
			}
		}
		cost := float64(nt19QuotedCost(sPrime, pAfter, d, -1, 0))
		if cost <= float64(pAfter.Money) {
			knownCashReady++
			if cost < minKnownCost {
				minKnownCost = cost
			}
		}
		if condErr == nil && hasHouse && cost <= float64(pAfter.Money) {
			knownPlayable++
		}
	}
	if minKnownCost > 500.0 {
		minKnownCost = float64(pAfter.Money)
	}

	displayPlayable := 0
	for _, id := range sPrime.Display {
		d, err := sPrime.definition(id)
		if err == nil && d.Kind == "animal" {
			if sPrime.animalConditions(pAfter, d.Animal) == nil && sPrime.animalHasHousing(pAfter, d) && float64(d.Animal.Cost) <= float64(pAfter.Money) {
				displayPlayable++
			}
		}
	}

	// P05-D Debiased & Board Synergy Features (5 dims, replacing raw one-hot)
	// Immediate track point gain: appeal + 2*conservation
	trackPointsGain := float64((pAfter.Appeal-pBefore.Appeal) + 2*(pAfter.Conservation-pBefore.Conservation))
	myGap := float64(ConservationThreshold(pAfter.Conservation) - pAfter.Appeal)
	oppGap := float64(ConservationThreshold(oppAfter.Conservation) - oppAfter.Appeal)
	isEndgame := sPrime.Turn >= 34 || myGap <= 22 || oppGap <= 22
	endgameTrackInteraction := 0.0
	if isEndgame {
		endgameTrackInteraction = trackPointsGain / 5.0
	}

	wastedSlotPenalty := 0.0
	if origSlot == 5 && cmd.Boost == 0 && trackPointsGain == 0 {
		wastedSlotPenalty = 1.0
	}

	features = append(features,
		handAnimalMatched,
		trackPointsGain/10.0,
		endgameTrackInteraction,
		wastedSlotPenalty,
		float64(trackPointsGain)/float64(max(1, pBefore.Money-pAfter.Money+5)),
	)

	// Mode flag
	modeFlag := 0.0
	if cmd.Mode == "money" || cmd.Mode == "snap" || cmd.Donate {
		modeFlag = 1.0
	}

	powerUsed := float64(origSlot + cmd.Boost)
	efficiency := powerUsed / float64(max(1, origSlot))

	relAppeal := float64(pAfter.Appeal-oppAfter.Appeal) / 50.0
	relConservation := float64(pAfter.Conservation-oppAfter.Conservation) / 20.0
	netProjectionGap := (myGap - oppGap) / 100.0

	features = append(features,
		float64(unknownDrawCount)/5.0,
		float64(knownPlayable)/6.0,
		float64(knownConditionsMet)/6.0,
		float64(knownHousingMet)/6.0,
		float64(knownCashReady)/6.0,
		float64(displayPlayable)/6.0,
		float64(len(sPrime.Display))/6.0,
		(float64(pAfter.Money)-minKnownCost)/50.0,
		powerUsed/10.0,
		efficiency/2.0,
		modeFlag,
		relAppeal,
		relConservation,
		netProjectionGap,
		float64(sPrime.Turn)/60.0,
		float64(len(pAfter.Hand))/10.0,
	)

	// Clean sanity check and bounds clamping [-3.0, 3.0]
	for i, f := range features {
		if math.IsNaN(f) || math.IsInf(f, 0) {
			features[i] = 0.0
		} else if f > 3.0 {
			features[i] = 3.0
		} else if f < -3.0 {
			features[i] = -3.0
		}
	}

	if len(features) != 105 {
		return nil, fmt.Errorf("expected 105 features, got %d", len(features))
	}

	return features, nil
}
