package p21a

import (
	"fmt"
	"time"

	"arknova.training/internal/game"
)

type PolicyP21AZeroH struct {
	Weights        *ModelWeightsP21A
	Maps           map[string]MapInfo
	H              game.StrategyPolicy
	Hash           string
	DraftEvaluator *ActionDraftEvaluator
}

func NewPolicy(weightsPath, mapsPath, hPath string) (*PolicyP21AZeroH, error) {
	mw, hash, err := LoadWeights(weightsPath)
	if err != nil {
		return nil, fmt.Errorf("failed to load weights: %w", err)
	}
	maps, err := LoadMapCatalog(mapsPath)
	if err != nil {
		return nil, fmt.Errorf("failed to load map catalog: %w", err)
	}
	h, err := LoadPolicyH(hPath)
	if err != nil {
		h = game.BaselineStrategyPolicy()
	}
	draftEval := NewActionDraftEvaluator(mw)
	return &PolicyP21AZeroH{
		Weights:        mw,
		Maps:           maps,
		H:              h,
		Hash:           hash,
		DraftEvaluator: draftEval,
	}, nil
}

func (p *PolicyP21AZeroH) TrackLeadingOpponents(st *game.State, who int) LeadingOpponentInfo {
	minGap := 999
	maxScore := -999
	leaderID := -1

	for pIdx := range st.Players {
		if pIdx == who {
			continue
		}
		opp := &st.Players[pIdx]
		gap := game.ConservationThreshold(opp.Conservation) - opp.Appeal
		score := opp.Appeal - game.ConservationThreshold(opp.Conservation)

		if gap < minGap {
			minGap = gap
			leaderID = pIdx
		}
		if score > maxScore {
			maxScore = score
		}
	}

	return LeadingOpponentInfo{
		MinOppTrackGap:       minGap,
		MaxOppProjectedScore: maxScore,
		LeaderPlayerID:       leaderID,
	}
}

func findActionCard(player *game.Player, kind string) *game.ActionCard {
	for i := range player.Actions {
		if player.Actions[i].Kind == kind {
			return &player.Actions[i]
		}
	}
	return nil
}

func getActionSlot(player *game.Player, kind string) int {
	for i := range player.Actions {
		if player.Actions[i].Kind == kind {
			return i + 1
		}
	}
	return 1
}

func getActionPower(player *game.Player, kind string) int {
	return getActionSlot(player, kind)
}

func countUnhousedAnimals(st *game.State, player *game.Player) int {
	unhoused := 0
	for _, cId := range player.Hand {
		if d, err := game.RulesDefinition(st.Ruleset, cId); err == nil && d.Kind == "animal" {
			unhoused++
		}
	}
	return unhoused
}

func evalBurstCombo(st *game.State, who int, cmd game.Command, isConstrained bool) (float64, bool) {
	p := &st.Players[who]
	if cmd.Action == "animals" && len(cmd.Cards) >= 2 {
		totalAppealGain := 0
		for _, cId := range cmd.Cards {
			if d, err := game.RulesDefinition(st.Ruleset, cId); err == nil {
				totalAppealGain += d.Animal.Appeal
			}
		}
		if totalAppealGain >= 6 {
			return 3.20, true
		}
		return 2.50, true
	}
	if cmd.Action == "build" && p.Money >= 12 {
		ac := findActionCard(p, "build")
		if ac != nil && ac.Upgraded {
			unhoused := countUnhousedAnimals(st, p)
			if unhoused >= 2 {
				if isConstrained {
					return 3.00, true
				}
				return 2.40, true
			}
		}
	}
	if cmd.Action == "association" && len(cmd.Tasks) >= 2 {
		return 2.80, true
	}
	return 0.0, false
}

func (p *PolicyP21AZeroH) resolveSubDecisionsFast(st *game.State, who int, mInfo MapInfo) {
	for sub := 0; sub < 8 && st.Phase != "ended" && (len(st.Pending) > 0 || st.Resolution != nil); sub++ {
		pPlayer := &st.Players[who]

		// Pending upgrade
		if len(st.Pending) > 0 && (st.Pending[0].Kind == "upgrade" || st.Pending[0].Kind == "milestone") {
			priority := []string{"animals", "association", "build", "cards", "sponsors"}
			if p.Weights.TopologyAdaptation && (mInfo.WaterRockRatio >= 0.27 || mInfo.OpennessIndex <= 5.10) {
				priority = []string{"animals", "build", "association", "cards", "sponsors"}
			}
			handled := false
			for _, targetKind := range priority {
				canUpgrade := false
				for _, a := range pPlayer.Actions {
					if a.Kind == targetKind && !a.Upgraded {
						canUpgrade = true
						break
					}
				}
				if canUpgrade {
					testCmd := game.Command{Player: who, Kind: "choice", Choice: "upgrade", Target: targetKind, ConfirmTurn: true}
					if nextSt, errU := game.Apply(st, testCmd); errU == nil {
						*st = *nextSt
						handled = true
						break
					}
				}
			}
			if handled {
				continue
			}
		}

		// Pending buildNext
		if len(st.Pending) > 0 && st.Pending[0].Kind == "buildNext" {
			testCmd := game.Command{Player: who, Kind: "choice", Choice: "finish"}
			if nextSt, errB := game.Apply(st, testCmd); errB == nil {
				*st = *nextSt
				continue
			}
		}

		// Pending associationNext
		if len(st.Pending) > 0 && st.Pending[0].Kind == "associationNext" {
			testDonateCmd := game.Command{Player: who, Kind: "choice", Choice: "donate"}
			if nextSt, errD := game.Apply(game.Clone(st), testDonateCmd); errD == nil {
				myGap := game.ConservationThreshold(pPlayer.Conservation) - pPlayer.Appeal
				if p.Weights.UnleashedEndgameDonation && myGap <= p.Weights.EndgameDonationGapThreshold && pPlayer.Money >= 5 {
					*st = *nextSt
					continue
				}
			}

			testCmd := game.Command{Player: who, Kind: "choice", Choice: "finish"}
			if nextSt, errA := game.Apply(st, testCmd); errA == nil {
				*st = *nextSt
				continue
			}
		}

		// Resolution animals
		if st.Resolution != nil && st.Resolution.Action == "animals" {
			testCmd := game.Command{Player: who, Kind: "choice", Choice: "finish"}
			if nextSt, errF := game.Apply(st, testCmd); errF == nil {
				*st = *nextSt
				continue
			}
		}

		fallbackCmd := game.Command{Player: who, Kind: "choice", Choice: "skip"}
		if nextSt, errS := game.Apply(st, fallbackCmd); errS == nil {
			*st = *nextSt
			continue
		}
		break
	}
}

func (p *PolicyP21AZeroH) ChooseAction(st *game.State, who int, stats *PlayerStats) (game.Command, error) {
	tStart := time.Now()
	defer func() {
		if stats != nil {
			stats.DecisionCount++
			stats.DecisionLatencyTotalMs += float64(time.Since(tStart).Nanoseconds()) / 1e6
		}
	}()

	// 2. Base Advice for secondary decisions and ordinary candidate ranking
	adv, errAdv := game.StrategyPolicyAdvice(st, who, 12, p.H)
	if errAdv != nil || len(adv.Recommendations) == 0 {
		return game.Command{}, fmt.Errorf("no verified H candidates: %v", errAdv)
	}
	chosenCmd := adv.Recommendations[0].Command
	pCurrent := &st.Players[who]

	mapInfo, ok := p.Maps[pCurrent.MapID]
	if !ok {
		mapInfo = MapInfo{ID: pCurrent.MapID, OpennessIndex: 5.0, WaterRockRatio: 0.28, PlacementBonusDensity: 0.6}
	}
	isBaseGame := (st.Options.Ruleset == "base")
	oppInfo := p.TrackLeadingOpponents(st, who)

	myGap := game.ConservationThreshold(pCurrent.Conservation) - pCurrent.Appeal
	oppCurrentScore := oppInfo.MaxOppProjectedScore
	minGap := myGap
	if oppInfo.MinOppTrackGap < minGap {
		minGap = oppInfo.MinOppTrackGap
	}

	minReadyAnimalCost := 99
	readyAnimalsCount := 0
	for _, cId := range pCurrent.Hand {
		if d, err := game.RulesDefinition(st.Ruleset, cId); err == nil && d.Kind == "animal" {
			readyAnimalsCount++
			if d.Animal.Cost < minReadyAnimalCost {
				minReadyAnimalCost = d.Animal.Cost
			}
		}
	}

	isConstrained := (mapInfo.OpennessIndex < 5.11 || mapInfo.WaterRockRatio >= 0.285)

	// Sub-decision Overrides
	if p.Weights.ActiveResolutionOverrides && (len(st.Pending) > 0 || st.Resolution != nil || !game.NT03Ordinary(st)) {
		// A. Card Action Upgrade Priority
		if len(st.Pending) > 0 && (st.Pending[0].Kind == "upgrade" || st.Pending[0].Kind == "milestone") {
			if p.Weights.WorkerUnlockingPriority && len(st.Pending) > 0 && st.Pending[0].Kind == "milestone" && pCurrent.Workers+pCurrent.Available <= 2 {
				for _, rec := range adv.Recommendations {
					if rec.Command.Choice == "worker" || rec.Command.Target == "worker" {
						chosenCmd = rec.Command
						break
					}
				}
			}

			priority := []string{"animals", "association", "build", "cards", "sponsors"}
			if p.Weights.TopologyAdaptation && (mapInfo.WaterRockRatio >= 0.27 || mapInfo.OpennessIndex <= 5.10) {
				priority = []string{"animals", "build", "association", "cards", "sponsors"}
			}

			for _, targetKind := range priority {
				canUpgrade := false
				for _, a := range pCurrent.Actions {
					if a.Kind == targetKind && !a.Upgraded {
						canUpgrade = true
						break
					}
				}
				if canUpgrade {
					testCmd := game.Command{Player: who, Kind: "choice", Choice: "upgrade", Target: targetKind, ConfirmTurn: true}
					if _, errU := game.Apply(game.Clone(st), testCmd); errU == nil {
						chosenCmd = testCmd
						if stats != nil {
							stats.Upgrades++
							if st.Turn <= 15 {
								stats.UpgradesByTurn15++
							}
							if stats.FirstUpgradeTurn == 0 {
								stats.FirstUpgradeTurn = st.Turn
							} else if stats.SecondUpgradeTurn == 0 {
								stats.SecondUpgradeTurn = st.Turn
							}
						}
						break
					}
				}
			}
		}

		// B. Pending associationNext: Multi-Task Association & Unleashed Endgame Donation
		if len(st.Pending) > 0 && st.Pending[0].Kind == "associationNext" {
			taskExecuted := false
			if p.Weights.MultiTaskAssoc && pCurrent.Available >= 1 {
				taskScore := func(cmd game.Command) int {
					if len(cmd.Tasks) == 0 {
						return 0
					}
					k := cmd.Tasks[0].Kind
					if k == "project" || k == "conservation" {
						return 100
					}
					if k == "partner" {
						return 80
					}
					if k == "university" {
						return 70
					}
					if k == "reputation" {
						return 50
					}
					return 10
				}

				var bestTaskCmd *game.Command
				bestScore := 0
				for _, rec := range adv.Recommendations {
					if len(rec.Command.Tasks) > 0 {
						score := taskScore(rec.Command)
						if score > bestScore {
							if _, errT := game.Apply(game.Clone(st), rec.Command); errT == nil {
								bestScore = score
								cmdCopy := rec.Command
								bestTaskCmd = &cmdCopy
							}
						}
					}
				}

				if bestTaskCmd != nil {
					chosenCmd = *bestTaskCmd
					if stats != nil {
						stats.MultiTasks++
					}
					taskExecuted = true
				}
			}

			if !taskExecuted && (chosenCmd.Choice == "finish" || chosenCmd.Choice == "skip") {
				testDonateCmd := game.Command{Player: who, Kind: "choice", Choice: "donate"}
				if stApplied, errD := game.Apply(game.Clone(st), testDonateCmd); errD == nil {
					donateCost := pCurrent.Money - stApplied.Players[who].Money
					remainingMoney := stApplied.Players[who].Money

					shouldDonate := false
					if p.Weights.UnleashedEndgameDonation && myGap <= p.Weights.EndgameDonationGapThreshold {
						shouldDonate = (remainingMoney >= 0)
					} else {
						if myGap <= 24 && donateCost <= 10 && remainingMoney >= 5 {
							shouldDonate = true
						}
					}

					if shouldDonate {
						chosenCmd = testDonateCmd
						if stats != nil {
							stats.Donations++
						}
					}
				}
			}
		}

		// C. Pending buildNext: Multi-Building Split Guard
		if len(st.Pending) > 0 && st.Pending[0].Kind == "buildNext" {
			if p.Weights.MultiBuildSplit && (chosenCmd.Choice == "finish" || len(chosenCmd.Buildings) == 0) {
				allowSplit := true
				if p.Weights.CashSyncedPipelineGuard {
					if pCurrent.Money < 6 && minReadyAnimalCost < 99 {
						allowSplit = false
					}
				}
				if allowSplit {
					for _, rec := range adv.Recommendations {
						if len(rec.Command.Buildings) > 0 && rec.Command.Choice != "finish" {
							if _, errB := game.Apply(game.Clone(st), rec.Command); errB == nil {
								chosenCmd = rec.Command
								if stats != nil {
									stats.MultiBuilds++
								}
								break
							}
						}
					}
				}
			}
		}

		// D. Resolution Animals (Dual Animals)
		if st.Resolution != nil && st.Resolution.Action == "animals" && (chosenCmd.Choice == "skip" || chosenCmd.Choice == "finish") {
			for _, rec := range adv.Recommendations {
				if len(rec.Command.Cards) > 0 && rec.Command.Choice != "skip" && rec.Command.Choice != "finish" {
					if _, errA := game.Apply(game.Clone(st), rec.Command); errA == nil {
						chosenCmd = rec.Command
						if stats != nil {
							stats.DualAnimals++
						}
						break
					}
				}
			}
		}

		// E. Venom Repair
		if st.Resolution != nil && st.Resolution.Input != nil && st.Resolution.Input.Kind == "venomRepair" {
			sponsorCard := findActionCard(pCurrent, "sponsors")
			repairCmd := game.Command{Player: who, Kind: "action", Action: "cards"}
			if sponsorCard != nil {
				repairCmd = game.Command{Player: who, Kind: "action", Action: "sponsors", Mode: "money"}
			}
			if _, errR := game.Apply(game.Clone(st), repairCmd); errR == nil {
				chosenCmd = repairCmd
			}
		}

		return chosenCmd, nil
	}

	// 3. Ordinary Root Action Evaluation
	if game.NT03Ordinary(st) {
		pBefore := pCurrent
		pCurrentScore := pBefore.Appeal - game.ConservationThreshold(pBefore.Conservation)

		eval, errEval := game.NT03Evaluate(st, who, 12, p.H, nil)
		if errEval == nil && len(eval.Candidates) > 0 {
			a1 := eval.Candidates[0]
			chosenCmd = a1.Command

			// Extreme Deadlock Guard: Turn 1~2 with unplayable hand
			if p.Weights.ExtremeDeadlockGuard && st.Turn <= 2 && len(pBefore.Hand) >= 3 {
				playableCount := 0
				for _, c := range pBefore.Hand {
					if d, err := game.RulesDefinition(st.Ruleset, c); err == nil && d.Kind == "animal" && d.Animal.Cost <= pBefore.Money {
						playableCount++
					}
				}
				if playableCount == 0 {
					for _, cand := range eval.Candidates {
						if cand.Command.Action == "cards" {
							if stats != nil {
								stats.OverrideCount++
							}
							return cand.Command, nil
						}
					}
				}
			}

			// Safe Endgame Lethal Closer (1-Step)
			if p.Weights.SafeEndgameLethalCloser && (myGap <= p.Weights.LethalScanGapThreshold || oppInfo.MinOppTrackGap <= 15) {
				var bestLethal1Cmd *game.Command
				bestLethal1Margin := -999.0

				for _, cand := range eval.Candidates {
					stPrime1, errP1 := game.Apply(game.Clone(st), cand.Command)
					if errP1 != nil {
						continue
					}
					p.resolveSubDecisionsFast(stPrime1, who, mapInfo)
					pAfter1 := &stPrime1.Players[who]
					afterGap := game.ConservationThreshold(pAfter1.Conservation) - pAfter1.Appeal
					myPostScore := pAfter1.Appeal - game.ConservationThreshold(pAfter1.Conservation)
					margin := float64(myPostScore - oppCurrentScore)
					safeMargin := margin - p.Weights.OppHiddenEndgameBuffer

					if afterGap <= 0 {
						if safeMargin >= p.Weights.SafeLethalMarginCloseThreshold {
							if safeMargin > bestLethal1Margin {
								bestLethal1Margin = safeMargin
								cmdCopy := cand.Command
								bestLethal1Cmd = &cmdCopy
							}
						}
					}
				}

				if bestLethal1Cmd != nil {
					if stats != nil {
						stats.LethalCloserExecutions++
						stats.SafeLethalExecutions++
						stats.OverrideCount++
					}
					return *bestLethal1Cmd, nil
				}
			}

			// Midgame Megaburst Solver
			var bestMegaburstCmd *game.Command
			bestMegaburstAdvance := 0
			if p.Weights.MidgameMegaburstSolver && myGap > p.Weights.MegaburstGapMin && myGap <= p.Weights.MegaburstGapMax {
				for _, cand := range eval.Candidates {
					if a1.BaseScore-cand.BaseScore > p.Weights.MegaburstMaxHGap {
						continue
					}
					stPrime1, errP1 := game.Apply(game.Clone(st), cand.Command)
					if errP1 != nil {
						continue
					}
					p.resolveSubDecisionsFast(stPrime1, who, mapInfo)
					pAfter1 := &stPrime1.Players[who]
					trackAdv1 := (pAfter1.Appeal - pBefore.Appeal) + 2*(pAfter1.Conservation - pBefore.Conservation)
					if trackAdv1 >= p.Weights.MegaburstSingleStepAdvanceThreshold {
						if trackAdv1 > bestMegaburstAdvance {
							bestMegaburstAdvance = trackAdv1
							cmdCopy := cand.Command
							bestMegaburstCmd = &cmdCopy
						}
					}
				}
			}

			// Opening Compound Solver
			var bestOpeningCmd *game.Command
			bestOpeningScore := -999.0
			if p.Weights.OpeningCompoundSolver && myGap > p.Weights.OpeningGapThreshold {
				for _, cand := range eval.Candidates {
					stPrime1, errP1 := game.Apply(game.Clone(st), cand.Command)
					if errP1 != nil {
						continue
					}
					p.resolveSubDecisionsFast(stPrime1, who, mapInfo)
					pAfter1 := &stPrime1.Players[who]
					trackAdv1 := float64((pAfter1.Appeal - pBefore.Appeal) + 2*(pAfter1.Conservation - pBefore.Conservation))
					upg1 := float64(pAfter1.Conservation/2 - pBefore.Conservation/2)
					if upg1 < 0 {
						upg1 = 0
					}
					part1 := float64(len(pAfter1.Partners) + len(pAfter1.Universities) - len(pBefore.Partners) - len(pBefore.Universities))

					opScore := trackAdv1 + p.Weights.OpeningUpgradeWeight*upg1 + p.Weights.OpeningPartnerWeight*part1
					if cand.Command.Action == "cards" && len(pBefore.Hand) >= 3 {
						opScore -= p.Weights.OpeningIdleTax
					}
					if opScore > bestOpeningScore {
						bestOpeningScore = opScore
						cmdCopy := cand.Command
						bestOpeningCmd = &cmdCopy
					}
				}
			}

			hasPlayableAnimalNow := false
			for _, c := range eval.Candidates {
				if c.Command.Action == "animals" && len(c.Command.Cards) > 0 {
					hasPlayableAnimalNow = true
					break
				}
			}

			isIdleH := false
			if a1.Command.Action == "cards" && (len(pBefore.Hand) >= 4 || hasPlayableAnimalNow) {
				isIdleH = true
			} else if a1.Command.Action == "sponsors" && (a1.Command.Mode == "money" || a1.Command.Mode == "break" || len(a1.Command.Cards) == 0) && pBefore.Money >= 8 {
				isIdleH = true
			}

			isSprint := p.Weights.EndgameSprintGuard && (st.Turn >= p.Weights.EndgameSprintTurn || minGap <= 24)
			horizonScale := float64(minGap) / 85.0
			if horizonScale > 1.0 {
				horizonScale = 1.0
			} else if horizonScale < 0.20 {
				horizonScale = 0.20
			}

			// Candidate Pool
			candsPool := []*game.NT03Candidate{&a1}
			seenCats := make(map[string]bool)
			seenCats[a1.Command.Action] = true
			for i := 1; i < min(6, len(eval.Candidates)); i++ {
				candsPool = append(candsPool, &eval.Candidates[i])
				seenCats[eval.Candidates[i].Command.Action] = true
			}
			for i := 6; i < len(eval.Candidates); i++ {
				cat := eval.Candidates[i].Command.Action
				if !seenCats[cat] {
					candsPool = append(candsPool, &eval.Candidates[i])
					seenCats[cat] = true
				}
			}

			phi1, err1 := game.AfterstatePhi(st, who, a1.Command)
			if err1 == nil {
				bestScore := a1.BaseScore
				bestCand := a1
				overrideSelected := false

				for _, cand := range candsPool {
					if cand == &a1 {
						continue
					}
					// Filter out idle / zero-progress actions
					if cand.Command.Mode == "x" || cand.Command.Action == "x" {
						continue
					}
					if cand.Command.Action == "build" && len(cand.Command.Buildings) == 0 {
						continue
					}
					if cand.Command.Action == "animals" && len(cand.Command.Cards) == 0 {
						continue
					}

					hGap := a1.BaseScore - cand.BaseScore

					stPrimeCand, errCand := game.Apply(game.Clone(st), cand.Command)
					if errCand != nil {
						continue
					}
					pCand := &stPrimeCand.Players[who]
					candTrackAdv := (pCand.Appeal - pBefore.Appeal) + 2*(pCand.Conservation - pBefore.Conservation)
					candScore := pCand.Appeal - game.ConservationThreshold(pCand.Conservation)
					candNetScoreAdv := candScore - pCurrentScore
					projectedNetMargin := candScore - oppCurrentScore
					candGap := game.ConservationThreshold(pCand.Conservation) - pCand.Appeal

					if isSprint {
						if candGap <= 0 && projectedNetMargin <= 0 {
							continue
						}
						_ = candNetScoreAdv
					}

					isHighTempoSprint := (cand.Command.Action == "animals" || cand.Command.Action == "association") && candTrackAdv >= 3
					isAntiIdle := isIdleH && isHighTempoSprint

					comboBonus, isBurst := evalBurstCombo(st, who, cand.Command, isConstrained)

					isMultiAssocCand := false
					multiAssocBonus := 0.0
					if p.Weights.MultiTaskAssoc && cand.Command.Action == "association" {
						assocCard := findActionCard(pBefore, "association")
						if assocCard != nil && assocCard.Upgraded && pBefore.Available >= 2 {
							power := getActionPower(pBefore, "association")
							if power >= 5 || cand.Command.Boost > 0 || len(cand.Command.Tasks) > 1 {
								isMultiAssocCand = true
								multiAssocBonus = 2.80 * horizonScale
							}
						}
					}

					isMultiBuildCand := false
					multiBuildBonus := 0.0
					if p.Weights.MultiBuildSplit && cand.Command.Action == "build" {
						buildCard := findActionCard(pBefore, "build")
						if buildCard != nil && buildCard.Upgraded {
							unhoused := countUnhousedAnimals(st, pBefore)
							power := getActionPower(pBefore, "build")
							if unhoused >= 2 && power >= 4 {
								isMultiBuildCand = true
								multiBuildBonus = 2.20 * horizonScale
							}
						}
					}

					upgradeImplicitBonus := 0.0
					if p.Weights.UpgradeImplicitHorizon {
						if pBefore.Conservation < 2 && pCand.Conservation >= 2 {
							upgradeImplicitBonus += 3.20 * horizonScale
						}
						if cand.Command.Action == "association" && len(pBefore.Universities) < 2 && len(pCand.Universities) >= 2 {
							upgradeImplicitBonus += 2.80 * horizonScale
						}
						if (pBefore.Reputation < 5 && pCand.Reputation >= 5) || (pBefore.Reputation < 8 && pCand.Reputation >= 8) {
							upgradeImplicitBonus += 2.50 * horizonScale
						}
					}

					isMegaburstCand := false
					if bestMegaburstCmd != nil && cand.Command.Action == bestMegaburstCmd.Action {
						isMegaburstCand = true
					}

					isOpeningCand := false
					if bestOpeningCmd != nil && cand.Command.Action == bestOpeningCmd.Action {
						isOpeningCand = true
					}

					maxGapAllowed := p.Weights.MaxOverrideHGap
					if isBurst || isMultiAssocCand || isMultiBuildCand {
						maxGapAllowed = p.Weights.MaxOverrideHGapBurst
					}
					if isAntiIdle {
						maxGapAllowed = p.Weights.MaxOverrideHGapAntiIdle
					}
					if isMegaburstCand && maxGapAllowed < p.Weights.MegaburstMaxHGap {
						maxGapAllowed = p.Weights.MegaburstMaxHGap
					}
					if isOpeningCand && maxGapAllowed < 3.80 {
						maxGapAllowed = 3.80
					}

					if hGap > maxGapAllowed && !isMegaburstCand && !isOpeningCand {
						continue
					}

					// Strict draw turns control
					if cand.Command.Action == "cards" && (len(pBefore.Hand) >= 2 || hasPlayableAnimalNow || pBefore.Money < 3) {
						continue
					}

					phiK, errK := game.AfterstatePhi(st, who, cand.Command)
					if errK != nil {
						continue
					}

					dPhi := make([]float64, len(phiK))
					for d := 0; d < len(phiK) && d < len(phi1); d++ {
						dPhi[d] = phiK[d] - phi1[d]
					}

					deltaU := p.Weights.PredictDeltaU(dPhi, mapInfo, cand.Command.Action, isBaseGame)

					// Action Slot 5 priority
					slot := getActionSlot(pBefore, cand.Command.Action)
					if slot == 5 {
						deltaU += p.Weights.CoreActionSlot5Priority
					}

					// Variant Draft Card Synergy Bonus
					if !isBaseGame && st.Options.ActionCards == "draft" {
						deltaU += p.Weights.VariantDraftCardSynergyBonus
					}

					if isMegaburstCand {
						deltaU += 3.50
						if stats != nil {
							stats.MegaburstExecutions++
						}
					}
					if isOpeningCand {
						deltaU += 2.80
						if stats != nil {
							stats.OpeningSolverOverrides++
						}
					}
					if isBurst {
						deltaU += comboBonus
					}
					if isAntiIdle {
						deltaU += 2.20
					}
					if isMultiAssocCand {
						deltaU += multiAssocBonus
					}
					if isMultiBuildCand {
						deltaU += multiBuildBonus
					}
					if upgradeImplicitBonus > 0 {
						deltaU += upgradeImplicitBonus
					}

					effThresh := p.Weights.OverrideThreshold
					if isBurst || isMultiAssocCand || isMultiBuildCand {
						effThresh -= 0.35
					}
					if isAntiIdle {
						effThresh -= 0.50
					}
					if isSprint {
						effThresh -= 0.30
					}

					candFinalScore := cand.BaseScore + deltaU
					if deltaU >= effThresh && candFinalScore > bestScore {
						bestScore = candFinalScore
						bestCand = *cand
						overrideSelected = true
					}
				}

				if overrideSelected {
					if stats != nil {
						stats.OverrideCount++
					}
					chosenCmd = bestCand.Command
				}
			}
		}
	}

	return chosenCmd, nil
}
