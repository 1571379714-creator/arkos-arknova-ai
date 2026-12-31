package heuristicv2

import (
	"math"
	"math/bits"
	"slices"
	"sort"
	"strings"

	"arknova.training/internal/game"
)

// ExtractPhiV2 computes the zero-leakage deterministic PhiV2Input bit-for-bit aligned
// with A22_EXPORT_SPEC_FOR_H2.md §2.2 (all 120 scalars) and §2.3 (discrete & weight arrays).
//
// Zero-leakage contract:
//   - Never reads Deck/Discard/ObjectiveDeck/ObjectiveDiscard card IDs, Seed, Messages,
//     or any opponent Hand/Objectives/Pouch/Tucked/Stored card IDs.
//   - Only inspects own Hand cards present in opts.KnownCards (when opts.KnownCards != nil);
//     any own Hand card absent from KnownCards is routed to cid=0 (E_unknown_draw) and counted
//     in unknown_draw_count without ever reading its underlying dummy ID.
//   - When opts.FrameType == FrameSetupKeep (1) (or opts.SymmetrizeSetup), normalizes
//     opponent HandCount to 4 (5 on Map 14 Lagoon) and sets all 6 Display slots to cid=0
//     with reputation-range weights (fixing RT-22 seat asymmetry & empty-Display OOD).
func ExtractPhiV2(s *game.State, viewer int, opts PhiV2Options) PhiV2Input {
	var out PhiV2Input
	for i := range out.HandCIDs {
		out.HandCIDs[i] = CardIDPad
	}
	for i := range out.ZooCIDs {
		out.ZooCIDs[i] = CardIDPad
	}
	for i := range out.DispCIDs {
		out.DispCIDs[i] = CardIDPad
	}
	for i := range out.ProjObjCIDs {
		out.ProjObjCIDs[i] = CardIDPad
	}
	if s == nil || viewer < 0 || viewer >= len(s.Players) {
		return out
	}

	me := &s.Players[viewer]
	nPlayers := len(s.Players)
	frameType := opts.FrameType
	if opts.SymmetrizeSetup {
		frameType = FrameSetupKeep
	}
	out.FrameType = frameType

	// Canonical map ID (0..24) & uint64 bitmask geometry.
	mapIdx, _ := CanonicalMapID(me.MapID)
	out.MapID = mapIdx
	geo := GeometryForMap(me.MapID)
	occ, _, tunnels := geo.OccupiedMasks(me)
	liveWater, liveRock := geo.LiveTerrainMasks(occ, tunnels)

	// =========================================================================
	// Group A — Mode, Global Clock & Turn Phase (17 dims: [0..16])
	// =========================================================================
	if nPlayers == 2 {
		out.Scalars[0] = 1.0
	} else if nPlayers == 3 {
		out.Scalars[1] = 1.0
	} else if nPlayers == 4 {
		out.Scalars[2] = 1.0
	}
	if strings.EqualFold(s.Ruleset, "marine") {
		out.Scalars[3] = 1.0
	}
	if IsActionDraftEnabled(s) {
		out.Scalars[4] = 1.0
	}
	if s.Options.Peaceful {
		out.Scalars[5] = 1.0
	}
	for _, pack := range s.Options.PromoPacks {
		switch pack {
		case "arcade":
			out.Scalars[6] = 1.0
		case "dice-tower-2024":
			out.Scalars[7] = 1.0
		}
	}
	out.Scalars[8] = float32(me.TurnsTaken) / 40.0
	breakLimit := s.BreakLimit
	if breakLimit <= 0 {
		switch nPlayers {
		case 2:
			breakLimit = 9
		case 3:
			breakLimit = 12
		default:
			breakLimit = 15
		}
	}
	breakRem := breakLimit - s.Break
	if breakRem < 0 {
		breakRem = 0
	}
	out.Scalars[9] = float32(breakRem) / float32(breakLimit)
	if s.FinalTriggered {
		out.Scalars[10] = 1.0
		if s.FinalLeft > 0 {
			out.Scalars[11] = float32(s.FinalLeft) / 4.0
		}
	}
	out.Scalars[12] = float32(len(s.Deck)) / 266.0
	out.Scalars[13] = float32(len(s.Donations)) / 7.0
	if frameType == FramePostAction {
		out.Scalars[14] = 0.0
		out.Scalars[15] = 0.0
	} else if frameType == FrameSetupKeep {
		out.Scalars[14] = 1.0
		out.Scalars[15] = 1.0
	} else {
		out.Scalars[14] = 1.0
		out.Scalars[15] = 0.0
	}
	roundVal := s.Round
	if roundVal <= 0 {
		roundVal = 1
	}
	out.Scalars[16] = float32(roundVal) / 6.0

	// =========================================================================
	// Group B — Own Tracks & Economy (18 dims: [17..34])
	// =========================================================================
	meVP := playerVP(me)
	meRepRange := game.ReputationRange(me.Reputation)
	meHandLimit := game.HandLimit(me)
	out.Scalars[17] = float32(me.Appeal) / 100.0
	out.Scalars[18] = float32(me.Conservation) / 40.0
	out.Scalars[19] = float32(meVP) / 50.0
	if me.Conservation < 10 {
		out.Scalars[20] = float32(10-me.Conservation) / 10.0
	}
	out.Scalars[21] = float32(me.Reputation) / 15.0
	out.Scalars[22] = float32(meRepRange) / 6.0
	out.Scalars[23] = float32(me.Money) / 60.0
	out.Scalars[24] = float32(me.X) / 5.0
	out.Scalars[25] = float32(estBreakIncome(me, geo, occ)) / 40.0
	out.Scalars[26] = float32(me.Workers) / 4.0
	out.Scalars[27] = float32(me.Available) / 4.0
	out.Scalars[28] = float32(len(me.Partners)) / 4.0
	out.Scalars[29] = float32(len(me.Universities)) / 4.0
	out.Scalars[30] = float32(len(me.Supports)) / 5.0

	// [31] ownLiveObjCP: ONLY viewer's known Objectives!
	ownObjCP := 0
	for _, oid := range me.Objectives {
		if opts.KnownCards != nil && !opts.KnownCards[oid] {
			continue
		}
		if res, err := s.EvaluateFinalCard(viewer, oid); err == nil {
			ownObjCP += res.Conservation
		}
	}
	out.Scalars[31] = float32(ownObjCP) / 8.0
	// [32] unknownDrawCount filled after scanning me.Hand below.
	out.Scalars[33] = float32(meHandLimit) / 5.0
	out.Scalars[34] = float32(game.DonationCost(s)) / 12.0

	// =========================================================================
	// Group C — Own 5 Action Cards (20 dims: [35..54]) + variant_ids[5]
	// =========================================================================
	meStrengths := game.ActionStrengths(me)
	for slotIdx, ac := range me.Actions {
		aIdx, ok := CanonicalActionKind(ac.Kind)
		if !ok {
			continue
		}
		if ac.Variant >= 1 && ac.Variant <= 4 {
			out.VariantIDs[aIdx] = uint8(ac.Variant)
		}
		base := 35 + 4*int(aIdx)
		out.Scalars[base+0] = float32(slotIdx+1) / 5.0
		effPower := slotIdx + 1
		if slotIdx < len(meStrengths) {
			effPower = meStrengths[slotIdx]
		}
		out.Scalars[base+1] = float32(effPower) / 6.0
		if ac.Upgraded {
			out.Scalars[base+2] = 1.0
		}
		multCnt := 0
		if me.Multipliers != nil {
			multCnt = me.Multipliers[ac.Kind]
		}
		venomCnt := 0
		if ac.Venom {
			venomCnt = 1
		}
		constrCnt := 0
		if ac.Constricted {
			constrCnt = 1
		}
		tokState := 0.5*float32(multCnt) - 0.5*float32(venomCnt) - 1.0*float32(constrCnt)
		out.Scalars[base+3] = clampF32(tokState, -2.0, 2.0)
	}

	// =========================================================================
	// Group D — Own Board Space & Enclosures (18 dims: [55..72])
	// =========================================================================
	occHexes := bits.OnesCount64(uint64(occ))
	freePlain := bits.OnesCount64(uint64(geo.LandMask &^ occ))
	out.Scalars[55] = float32(occHexes) / 39.0
	out.Scalars[56] = float32(freePlain) / 39.0

	var (
		emptyEncCnt    int
		emptyBySize    [5]int
		emptyNearWater int
		emptyNearRock  int
		remPetting     int
		remReptile     int
		remAviary      int
		remAqTunnel    int
		kiosks         int
		pavilions      int
	)
	for i := range me.Enclosures {
		e := &me.Enclosures[i]
		switch CanonicalBuildingKind(e.Kind) {
		case "enclosure":
			if e.Animal == "" {
				emptyEncCnt++
				sz := game.EffectiveEnclosureSize(me, *e)
				if sz < 1 {
					sz = len(e.Cells)
				}
				if sz > 5 {
					sz = 5
				}
				if sz >= 1 {
					emptyBySize[sz-1]++
				}
				if encMask, ok := geo.CellsToMask(e.Cells); ok {
					nbr := geo.NeighborsOf(encMask) &^ encMask
					if (nbr & liveWater) != 0 {
						emptyNearWater++
					}
					if (nbr & liveRock) != 0 {
						emptyNearRock++
					}
				}
			}
		case "petting_zoo":
			rem := 3 - game.EnclosureLoad(*e)
			if rem > 0 {
				remPetting += rem
			}
		case "reptile_house":
			rem := 5 - game.EnclosureLoad(*e)
			if rem > 0 {
				remReptile += rem
			}
		case "aviary":
			rem := 5 - game.EnclosureLoad(*e)
			if rem > 0 {
				remAviary += rem
			}
		case "small_aquarium":
			rem := 2 - game.EnclosureLoad(*e)
			if rem > 0 {
				remAqTunnel += rem
			}
		case "large_aquarium":
			rem := 5 - game.EnclosureLoad(*e)
			if rem > 0 {
				remAqTunnel += rem
			}
		case "tunnel":
			rem := 2 - game.EnclosureLoad(*e)
			if rem > 0 {
				remAqTunnel += rem
			}
		case "kiosk":
			kiosks++
		case "pavilion":
			pavilions++
		}
	}
	out.Scalars[57] = float32(emptyEncCnt) / 6.0
	for k := 0; k < 5; k++ {
		out.Scalars[58+k] = float32(emptyBySize[k]) / 3.0
	}
	out.Scalars[63] = float32(emptyNearWater) / 4.0
	out.Scalars[64] = float32(emptyNearRock) / 4.0
	out.Scalars[65] = float32(remPetting) / 3.0
	out.Scalars[66] = float32(remReptile) / 5.0
	out.Scalars[67] = float32(remAviary) / 5.0
	out.Scalars[68] = float32(remAqTunnel) / 7.0
	out.Scalars[69] = float32(kiosks) / 5.0
	out.Scalars[70] = float32(pavilions) / 5.0
	out.Scalars[71] = float32(mapRegionsOrAIMarkers(me, geo, occ)) / 4.0
	if geo.LandMask != 0 && freePlain == 0 {
		out.Scalars[72] = 1.0
	}

	// =========================================================================
	// Group E — Own Icons & Known-Hand Realizability (22 dims: [73..94])
	// =========================================================================
	icons, _ := s.Icons(viewer)
	// [73..77] continents: africa, americas, asia, australia, europe
	out.Scalars[73] = float32(icons["africa"]) / 5.0
	out.Scalars[74] = float32(icons["americas"]) / 5.0
	out.Scalars[75] = float32(icons["asia"]) / 5.0
	out.Scalars[76] = float32(icons["australia"]) / 5.0
	out.Scalars[77] = float32(icons["europe"]) / 5.0
	// [78..85] animals: bird, predator, herbivore, primate, reptile, bear, pet/petting, sea_animal
	out.Scalars[78] = float32(icons["bird"]) / 5.0
	out.Scalars[79] = float32(icons["predator"]) / 5.0
	out.Scalars[80] = float32(icons["herbivore"]) / 5.0
	out.Scalars[81] = float32(icons["primate"]) / 5.0
	out.Scalars[82] = float32(icons["reptile"]) / 5.0
	out.Scalars[83] = float32(icons["bear"]) / 5.0
	out.Scalars[84] = float32(icons["petting"]+icons["pet"]) / 5.0
	out.Scalars[85] = float32(icons["sea_animal"]) / 5.0
	// [86..88] science, water, rock
	out.Scalars[86] = float32(icons["science"]+icons["research"]) / 6.0
	out.Scalars[87] = float32(icons["water"]) / 5.0
	out.Scalars[88] = float32(icons["rock"]) / 5.0

	// Hand discrete arrays + known playability/housing (strictly filtered by KnownCards).
	type handEntry struct {
		cid      uint16
		playable uint8
		housed   uint8
	}
	knownHand := make([]handEntry, 0, len(me.Hand))
	unknownInHand := 0
	totalPlayable := 0
	totalHoused := 0
	for _, id := range me.Hand {
		if opts.KnownCards != nil && !opts.KnownCards[id] {
			unknownInHand++
			continue
		}
		cid := CanonicalCardID(id)
		if cid == CardIDUnknown {
			unknownInHand++
			continue
		}
		var playable, housed uint8
		if def, err := game.RulesDefinition(s.Ruleset, id); err == nil && def.Kind == "animal" {
			if game.AnimalHasHousing(s, me, def) {
				housed = 1
				totalHoused++
				if game.AnimalConditionsSatisfied(s, me, def.Animal) {
					if cost, ok := game.AnimalAdmissionCost(s, me, def, -1); ok && cost <= me.Money {
						playable = 1
						totalPlayable++
					}
				}
			}
		}
		knownHand = append(knownHand, handEntry{cid: cid, playable: playable, housed: housed})
	}
	sort.Slice(knownHand, func(i, j int) bool { return knownHand[i].cid < knownHand[j].cid })

	unknownTotal := unknownInHand
	if opts.UnknownDrawCount > unknownTotal {
		unknownTotal = opts.UnknownDrawCount
	}
	out.UnknownDrawCount = unknownTotal
	out.Scalars[32] = float32(unknownTotal) / 5.0

	slot := 0
	for _, he := range knownHand {
		if slot >= MaxHandSlots {
			break
		}
		out.HandCIDs[slot] = he.cid
		out.HandPlayable[slot] = he.playable
		out.HandHoused[slot] = he.housed
		slot++
	}
	for u := 0; u < unknownTotal && slot < MaxHandSlots; u++ {
		out.HandCIDs[slot] = CardIDUnknown
		out.HandPlayable[slot] = 0
		out.HandHoused[slot] = 0
		slot++
	}

	handTotalCount := len(me.Hand)
	if len(knownHand)+unknownTotal > handTotalCount {
		handTotalCount = len(knownHand) + unknownTotal
	}
	out.Scalars[89] = float32(handTotalCount) / 8.0
	if handTotalCount > meHandLimit {
		out.Scalars[90] = float32(handTotalCount-meHandLimit) / 5.0
	}
	out.Scalars[91] = float32(totalPlayable) / 5.0
	out.Scalars[92] = float32(totalHoused) / 5.0

	canSuppMe, maxReadinessMe := publicProjectReadiness(s, viewer)
	if canSuppMe {
		out.Scalars[93] = 1.0
	}
	out.Scalars[94] = maxReadinessMe

	// =========================================================================
	// Group F — Permutation-Invariant Multi-Opponent Public Features ([95..119])
	// =========================================================================
	if nPlayers >= 2 {
		opps := orderedOpponents(s, viewer)
		if len(opps) > 0 {
			priSeat := opps[0]
			pri := &s.Players[priSeat]
			priVP := playerVP(pri)
			priGeo := GeometryForMap(pri.MapID)
			priOcc, _, _ := priGeo.OccupiedMasks(pri)

			out.Scalars[95] = float32(meVP-priVP) / 50.0
			out.Scalars[96] = float32(me.Appeal-pri.Appeal) / 50.0
			out.Scalars[97] = float32(me.Conservation-pri.Conservation) / 20.0
			out.Scalars[98] = float32(priVP) / 50.0
			out.Scalars[99] = float32(pri.Appeal) / 100.0
			out.Scalars[100] = float32(pri.Conservation) / 40.0
			if pri.Conservation < 10 {
				out.Scalars[101] = float32(10-pri.Conservation) / 10.0
			}
			out.Scalars[102] = float32(pri.Money) / 60.0
			out.Scalars[103] = float32(estBreakIncome(pri, priGeo, priOcc)) / 40.0
			out.Scalars[104] = float32(pri.Reputation) / 15.0

			priHandCnt := len(pri.Hand)
			if frameType == FrameSetupKeep {
				// RT-22 seat symmetrization: normal maps keep 4, Map 14 Lagoon keeps 5.
				if strings.EqualFold(strings.TrimSpace(pri.MapID), "14") {
					priHandCnt = 5
				} else {
					priHandCnt = 4
				}
			}
			out.Scalars[105] = float32(priHandCnt) / 8.0
			out.Scalars[106] = float32(pri.Available) / 4.0
			out.Scalars[107] = float32(countUpgradedActions(pri)) / 4.0
			out.Scalars[108] = float32(maxBreakPushPower(pri)) / 5.0
			if canSuppPri, _ := publicProjectReadiness(s, priSeat); canSuppPri {
				out.Scalars[109] = 1.0
			}
			out.Scalars[110] = float32(actionSlot1Based(pri, "association")) / 5.0
			out.Scalars[111] = float32(actionSlot1Based(pri, "animals")) / 5.0

			// F2: opp_extra [112..119] — STRICTLY 0.0 for 2P!
			if nPlayers >= 3 && len(opps) >= 2 {
				extras := opps[1:]
				out.Scalars[112] = 1.0
				opp2VP := playerVP(&s.Players[extras[0]])
				out.Scalars[113] = float32(meVP-opp2VP) / 50.0

				var sumExtraDiff float32
				maxExtraCP := 0
				maxExtraBreak := 0
				anyExtraSupp := false
				for _, seat := range extras {
					ep := &s.Players[seat]
					sumExtraDiff += float32(meVP - playerVP(ep))
					if ep.Conservation > maxExtraCP {
						maxExtraCP = ep.Conservation
					}
					if bp := maxBreakPushPower(ep); bp > maxExtraBreak {
						maxExtraBreak = bp
					}
					if !anyExtraSupp {
						if cs, _ := publicProjectReadiness(s, seat); cs {
							anyExtraSupp = true
						}
					}
				}
				out.Scalars[114] = (sumExtraDiff / float32(len(extras))) / 50.0
				out.Scalars[115] = float32(maxExtraCP) / 40.0
				out.Scalars[116] = float32(maxExtraBreak) / 5.0
				if anyExtraSupp {
					out.Scalars[117] = 1.0
				}

				minGap := math.MaxInt
				nAhead := 0
				for _, seat := range opps {
					op := &s.Players[seat]
					gap := game.ConservationThreshold(op.Conservation) - op.Appeal
					if gap < minGap {
						minGap = gap
					}
					if playerVP(op) > meVP {
						nAhead++
					}
				}
				if minGap < math.MaxInt {
					out.Scalars[118] = float32(minGap) / 50.0
				}
				out.Scalars[119] = float32(nAhead) / 3.0
			}
		}
	}

	// =========================================================================
	// Discrete Card Arrays & Weights (§2.3)
	// =========================================================================
	// ZooCIDs[32]: me.Played sorted ascending by canonical CID.
	zooTmp := make([]uint16, 0, len(me.Played))
	for _, id := range me.Played {
		if cid := CanonicalCardID(id); cid != CardIDUnknown {
			zooTmp = append(zooTmp, cid)
		}
	}
	sort.Slice(zooTmp, func(i, j int) bool { return zooTmp[i] < zooTmp[j] })
	for i := 0; i < len(zooTmp) && i < MaxZooSlots; i++ {
		out.ZooCIDs[i] = zooTmp[i]
	}

	// DispCIDs[6] & DispWeights[6]:
	// For FrameSetupKeep (1), all 6 slots are masked to cid=0 (E_unknown_draw) with rep weights.
	if frameType == FrameSetupKeep {
		for i := 0; i < MaxDisplaySlots; i++ {
			out.DispCIDs[i] = CardIDUnknown
			if i < meRepRange {
				out.DispWeights[i] = 1.0
			} else {
				out.DispWeights[i] = 0.4
			}
		}
	} else {
		for i := 0; i < MaxDisplaySlots && i < len(s.Display); i++ {
			id := s.Display[i]
			if id == "" {
				continue
			}
			cid := CanonicalCardID(id)
			if opts.KnownCards != nil && !opts.KnownCards[id] {
				cid = CardIDUnknown
			}
			out.DispCIDs[i] = cid
			if i < meRepRange {
				out.DispWeights[i] = 1.0
			} else {
				out.DispWeights[i] = 0.4
			}
		}
	}

	// ProjObjCIDs[10] & ProjObjWeights[10]:
	// Public projects sorted ascending by CID, followed by viewer's own known Objectives sorted ascending.
	type projItem struct {
		cid uint16
		w   float32
	}
	projItems := make([]projItem, 0, len(s.Projects))
	for i := range s.Projects {
		pr := &s.Projects[i]
		cid := CanonicalCardID(pr.ID)
		if cid == CardIDUnknown {
			continue
		}
		var w float32
		if !playerSupportedProject(me, pr.ID) {
			totalSlots := len(pr.Occupied)
			if totalSlots == 0 {
				totalSlots = len(pr.Thresholds)
			}
			if totalSlots > 0 {
				openSlots := 0
				// Match exported Phase A D1/D3 Rust PhiV2 encoder convention (occSeat < 0 = non-player-occupied,
				// including 2P blocked slots -2) so live H2ValueNet inputs have 0.0 OOD shift vs D1 training frames.
				for _, occSeat := range pr.Occupied {
					if occSeat < 0 {
						openSlots++
					}
				}
				if len(pr.Occupied) == 0 {
					openSlots = totalSlots
				}
				w = float32(openSlots) / float32(totalSlots)
			}
		}
		projItems = append(projItems, projItem{cid: cid, w: w})
	}
	sort.Slice(projItems, func(i, j int) bool { return projItems[i].cid < projItems[j].cid })

	objCIDs := make([]uint16, 0, len(me.Objectives))
	for _, oid := range me.Objectives {
		if opts.KnownCards != nil && !opts.KnownCards[oid] {
			continue
		}
		if cid := CanonicalCardID(oid); cid != CardIDUnknown {
			objCIDs = append(objCIDs, cid)
		}
	}
	sort.Slice(objCIDs, func(i, j int) bool { return objCIDs[i] < objCIDs[j] })

	pSlot := 0
	for _, pi := range projItems {
		if pSlot >= MaxProjObjSlots {
			break
		}
		out.ProjObjCIDs[pSlot] = pi.cid
		out.ProjObjWeights[pSlot] = pi.w
		pSlot++
	}
	for _, ocid := range objCIDs {
		if pSlot >= MaxProjObjSlots {
			break
		}
		out.ProjObjCIDs[pSlot] = ocid
		out.ProjObjWeights[pSlot] = 1.0
		pSlot++
	}

	// Final clamp [-4.0, +4.0] and NaN/Inf sanitization across all 120 scalars.
	for i := range out.Scalars {
		v := out.Scalars[i]
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			v = 0
		}
		out.Scalars[i] = clampF32(v, -4.0, 4.0)
	}
	return out
}

func playerVP(p *game.Player) int {
	return p.Appeal - game.ConservationThreshold(p.Conservation)
}

func estBreakIncome(p *game.Player, geo *MapBitGeometry, occ HexMask) int {
	inc := game.TotalBreakIncome(p)
	// Add uncovered left-edge project cube money bonuses stored in p.Bonuses.
	if len(p.Bonuses) > 0 {
		md := game.MapForPlayer(p)
		for _, pb := range md.ProjectBonuses {
			if slices.Contains(p.Bonuses, pb.ID) {
				for _, eff := range pb.Income {
					if eff.Op == "gain" && eff.Resource == "money" {
						inc += eff.Count
					}
				}
			}
		}
	}
	// Add Map 13 completed-region money income.
	if geo.RegionCount > 0 {
		sp := game.MapSpecialForPlayer(p)
		for idx, reg := range sp.Regions {
			if idx >= geo.RegionCount || geo.RegionMasks[idx] == 0 {
				continue
			}
			if (geo.RegionMasks[idx] &^ occ) == 0 {
				for _, eff := range reg.Income {
					if eff.Op == "gain" && eff.Resource == "money" {
						inc += eff.Count
					}
				}
			}
		}
	}
	return inc
}

func mapRegionsOrAIMarkers(p *game.Player, geo *MapBitGeometry, occ HexMask) int {
	sp := game.MapSpecialForPlayer(p)
	switch sp.ID {
	case "artificial_intelligence":
		n := 0
		for _, h := range sp.Cells {
			if b, ok := geo.BitOf(game.Hex{Q: h[0], R: h[1]}); ok && (occ&(HexMask(1)<<b)) != 0 {
				n++
			}
		}
		if len(p.Universities) >= 2 {
			n++
		}
		if p.Workers >= 3 {
			n++
		}
		if n > 4 {
			n = 4
		}
		return n
	case "drawing_board", "drawing_board_regions":
		n := 0
		for i := 0; i < geo.RegionCount; i++ {
			if geo.RegionMasks[i] != 0 && (geo.RegionMasks[i]&^occ) == 0 {
				n++
			}
		}
		return n
	case "geographical_zoo":
		return len(p.ClaimedContinents)
	default:
		return 0
	}
}

func orderedOpponents(s *game.State, viewer int) []int {
	n := len(s.Players)
	opps := make([]int, 0, n-1)
	for i := 0; i < n; i++ {
		if i != viewer {
			opps = append(opps, i)
		}
	}
	sort.Slice(opps, func(i, j int) bool {
		si, sj := opps[i], opps[j]
		vi, vj := playerVP(&s.Players[si]), playerVP(&s.Players[sj])
		if vi != vj {
			return vi > vj
		}
		cwI := (si + n - viewer) % n
		cwJ := (sj + n - viewer) % n
		return cwI < cwJ
	})
	return opps
}

func countUpgradedActions(p *game.Player) int {
	n := 0
	for _, ac := range p.Actions {
		if ac.Upgraded {
			n++
		}
	}
	return n
}

func actionSlot1Based(p *game.Player, kind string) int {
	for i, ac := range p.Actions {
		if ac.Kind == kind {
			return i + 1
		}
	}
	return 0
}

func maxBreakPushPower(p *game.Player) int {
	cPow, _ := game.ActionSlotPower(p, "cards")
	sPow, _ := game.ActionSlotPower(p, "sponsors")
	if cPow < 0 {
		cPow = 0
	}
	if sPow < 0 {
		sPow = 0
	}
	if sPow > cPow {
		return sPow
	}
	return cPow
}

func playerSupportedProject(p *game.Player, projID string) bool {
	if slices.Contains(p.Claimed, projID) {
		return true
	}
	for _, sup := range p.Supports {
		if sup.ID == projID {
			return true
		}
	}
	return false
}

// publicProjectReadiness computes [93] can_support_any_proj and [94] max_open_proj_readiness
// strictly from public state (s.Projects and p.Played; never touches p.Hand or s.Display).
func publicProjectReadiness(s *game.State, seat int) (canSupport bool, maxReadiness float32) {
	if s == nil || seat < 0 || seat >= len(s.Players) {
		return false, 0
	}
	p := &s.Players[seat]
	assocPow, _ := game.ActionSlotPower(p, "association")
	hasAssocAccess := p.Available > 0 && (assocPow+p.X >= 5)

	var tokenSources []string
	if hasAssocAccess {
		for _, sid := range []string{"215", "218"} {
			if slices.Contains(p.Played, sid) && p.CardTokens != nil && p.CardTokens[sid] > 0 {
				tokenSources = append(tokenSources, sid)
			}
		}
	}
	hasBaseReqBonus := hasAssocAccess && slices.Contains(p.BonusTiles, "base_project_requirement_icon_1") && !slices.Contains(p.UsedBonusTiles, "base_project_requirement_icon_1")

	for i := range s.Projects {
		pr := &s.Projects[i]
		if playerSupportedProject(p, pr.ID) {
			continue
		}
		def, err := game.RulesDefinition(s.Ruleset, pr.ID)
		if err != nil {
			continue
		}
		if def.Project.Condition.Type == "release_animal" {
			if hasAssocAccess && !canSupport {
				for tier := range def.Project.Slots {
					if tier < len(pr.Occupied) && pr.Occupied[tier] >= 0 {
						continue
					}
					for _, aid := range p.Played {
						if _, err := game.CheckSupportWithSubstitutions(s, seat, pr.ID, tier, aid, false, nil); err == nil {
							canSupport = true
							break
						}
					}
					if canSupport {
						break
					}
				}
			}
			continue
		}
		metricVal, err := game.EvaluateMetric(s, seat, def.Project.Condition)
		if err != nil {
			continue
		}
		useBonus := pr.Row == "base" && hasBaseReqBonus
		var useSources []string
		if pr.Row == "base" {
			useSources = tokenSources
		}
		// Iterate slots matching Phase A D1/D3 exporter convention (occ < 0 = non-player-occupied).
		for slotIdx, slotSpec := range def.Project.Slots {
			if slotIdx < len(pr.Occupied) && pr.Occupied[slotIdx] >= 0 {
				continue
			}
			minReq := slotSpec.Condition.Minimum
			if minReq <= 0 {
				continue
			}
			r := clampF32(float32(metricVal)/float32(minReq), 0.0, 1.0)
			if r > maxReadiness {
				maxReadiness = r
			}
			if hasAssocAccess && !canSupport {
				if metricVal >= minReq {
					canSupport = true
				} else if useBonus || len(useSources) > 0 {
					if _, err := game.CheckSupportWithSubstitutions(s, seat, pr.ID, slotIdx, "", useBonus, useSources); err == nil {
						canSupport = true
					}
				}
			}
		}
	}
	return canSupport, maxReadiness
}
