// Extracted from the existing P13-A executable source; not a P19 implementation.
package livepolicy

import (
	"arknova.training/internal/game"
	"encoding/json"
	"fmt"
	"os"
	"time"
)

type MapInfo struct {
	ID                    string  `json:"id"`
	Name                  string  `json:"name"`
	OpennessIndex         float64 `json:"opennessIndex"`
	WaterRockRatio        float64 `json:"waterRockRatio"`
	PlacementBonusDensity float64 `json:"placementBonusDensity"`
}

type ModelWeights struct {
	Model                               string    `json:"model"`
	Architecture                        string    `json:"architecture"`
	FeatureDims                         int       `json:"featureDims"`
	BaseDims                            int       `json:"baseDims"`
	MapDims                             int       `json:"mapDims"`
	Alpha                               float64   `json:"alpha"`
	OverrideThreshold                   float64   `json:"overrideThreshold"`
	MaxOverrideHGap                     float64   `json:"maxOverrideHGap"`
	MaxOverrideHGapBurst                float64   `json:"maxOverrideHGapBurst"`
	MaxOverrideHGapAntiIdle             float64   `json:"maxOverrideHGapAntiIdle"`
	MaxOverrideHGapRollout              float64   `json:"maxOverrideHGapRollout"`
	EndgameSprintGuard                  bool      `json:"endgameSprintGuard"`
	EndgameSprintTurn                   int       `json:"endgameSprintTurn"`
	EndgameSprintThreshold              int       `json:"endgameSprintThreshold"`
	ActiveResolutionOverrides           bool      `json:"activeResolutionOverrides"`
	MultiTaskAssoc                      bool      `json:"multiTaskAssoc"`
	MultiBuildSplit                     bool      `json:"multiBuildSplit"`
	UpgradeImplicitHorizon              bool      `json:"upgradeImplicitHorizon"`
	TopologyAdaptation                  bool      `json:"topologyAdaptation"`
	CardSlotAdvancement                 bool      `json:"cardSlotAdvancement"`
	ThreeStepWaveAlignment              bool      `json:"threeStepWaveAlignment"`
	WorkerRecallBreakCycling            bool      `json:"workerRecallBreakCycling"`
	ControlledTwoStepLookahead          bool      `json:"controlledTwoStepLookahead"`
	CashSyncedPipelineGuard             bool      `json:"cashSyncedPipelineGuard"`
	ActiveXTokenTempoRelease            bool      `json:"activeXTokenTempoRelease"`
	SmartBreakCadence                   bool      `json:"smartBreakCadence"`
	WorkerUnlockingPriority             bool      `json:"workerUnlockingPriority"`
	FastRolloutK3                       bool      `json:"fastRolloutK3"`
	FastRolloutK3Quota                  int       `json:"fastRolloutK3Quota"`
	FastRolloutMinHGap                  float64   `json:"fastRolloutMinHGap"`
	FastRolloutMaxHGap                  float64   `json:"fastRolloutMaxHGap"`
	DelayedStallRescue                  bool      `json:"delayedStallRescue"`
	StallRescueTurn1                    int       `json:"stallRescueTurn1"`
	StallRescueTurn2                    int       `json:"stallRescueTurn2"`
	StallRescueBonus                    float64   `json:"stallRescueBonus"`
	StallRescueMaxGap                   float64   `json:"stallRescueMaxGap"`
	ExactLethalCloser                   bool      `json:"exactLethalCloser"`
	LethalScanGapThreshold              int       `json:"lethalScanGapThreshold"`
	LethalMarginMin                     float64   `json:"lethalMarginMin"`
	UnleashedEndgameDonation            bool      `json:"unleashedEndgameDonation"`
	EndgameDonationGapThreshold         int       `json:"endgameDonationGapThreshold"`
	MidgameMegaburstSolver              bool      `json:"midgameMegaburstSolver"`
	MegaburstGapMin                     int       `json:"megaburstGapMin"`
	MegaburstGapMax                     int       `json:"megaburstGapMax"`
	MegaburstTwoStepAdvanceThreshold    int       `json:"megaburstTwoStepAdvanceThreshold"`
	MegaburstSingleStepAdvanceThreshold int       `json:"megaburstSingleStepAdvanceThreshold"`
	MegaburstEndgameEnterThreshold      int       `json:"megaburstEndgameEnterThreshold"`
	MegaburstDeltaMarginMin             float64   `json:"megaburstDeltaMarginMin"`
	MegaburstMaxHGap                    float64   `json:"megaburstMaxHGap"`
	CategoryGuaranteedNomination        bool      `json:"categoryGuaranteedNomination"`
	CategoryNominationLimit             int       `json:"categoryNominationLimit"`
	AnimalsDisplayDirectPlayBonus       float64   `json:"animalsDisplayDirectPlayBonus"`
	CardsSnipingTempoBonus              float64   `json:"cardsSnipingTempoBonus"`
	SafeEndgameLethalCloser             bool      `json:"safeEndgameLethalCloser"`
	OppHiddenEndgameBuffer              float64   `json:"oppHiddenEndgameBuffer"`
	SafeLethalMarginCloseThreshold      float64   `json:"safeLethalMarginCloseThreshold"`
	SafeLethalMarginFarmThreshold       float64   `json:"safeLethalMarginFarmThreshold"`
	OpeningCompoundSolver               bool      `json:"openingCompoundSolver"`
	OpeningGapThreshold                 int       `json:"openingGapThreshold"`
	OpeningCompoundHorizon              int       `json:"openingCompoundHorizon"`
	OpeningUpgradeWeight                float64   `json:"openingUpgradeWeight"`
	OpeningWorkerWeight                 float64   `json:"openingWorkerWeight"`
	OpeningPartnerWeight                float64   `json:"openingPartnerWeight"`
	OpeningIdleTax                      float64   `json:"openingIdleTax"`
	EfficientSponsorRecognition         bool      `json:"efficientSponsorRecognition"`
	FreeEnclosureSponsorBonus           float64   `json:"freeEnclosureSponsorBonus"`
	TrackAdvancingSponsorBonus          float64   `json:"trackAdvancingSponsorBonus"`
	Weights                             []float64 `json:"weights"`
	Std                                 []float64 `json:"std"`
}

func (mw *ModelWeights) PredictDeltaU(dPhi []float64, mInfo MapInfo, action string) float64 {
	mOpenness := (mInfo.OpennessIndex - 5.0) / 0.5
	mWR := (mInfo.WaterRockRatio - 0.28) / 0.1
	mBonus := (mInfo.PlacementBonusDensity - 0.6) / 0.2

	isBuild := 0.0
	isSponsor := 0.0
	if action == "build" {
		isBuild = 1.0
	} else if action == "sponsors" {
		isSponsor = 1.0
	}

	handMatched := 0.0
	trackGain := 0.0
	wastedSlot := 0.0
	if len(dPhi) > 84 {
		handMatched = dPhi[84]
	}
	if len(dPhi) > 85 {
		trackGain = dPhi[85]
	}
	if len(dPhi) > 87 {
		wastedSlot = dPhi[87]
	}

	mapFeats := []float64{
		mOpenness,
		mWR,
		mBonus,
		mOpenness * handMatched,
		mOpenness * trackGain,
		(1.0 - mOpenness) * wastedSlot,
		mOpenness * isBuild,
		mOpenness * isSponsor,
		mBonus * isBuild,
	}

	fullDPhi := append([]float64{}, dPhi...)
	fullDPhi = append(fullDPhi, mapFeats...)

	sum := 0.0
	for i := 0; i < len(fullDPhi) && i < len(mw.Weights); i++ {
		sum += mw.Weights[i] * fullDPhi[i]
	}
	return sum
}

func (mw *ModelWeights) PredictVGen(phi []float64, mInfo MapInfo, action string) float64 {
	mOpenness := (mInfo.OpennessIndex - 5.0) / 0.5
	mWR := (mInfo.WaterRockRatio - 0.28) / 0.1
	mBonus := (mInfo.PlacementBonusDensity - 0.6) / 0.2

	isBuild := 0.0
	isSponsor := 0.0
	if action == "build" {
		isBuild = 1.0
	} else if action == "sponsors" {
		isSponsor = 1.0
	}

	handMatched := 0.0
	trackGain := 0.0
	wastedSlot := 0.0
	if len(phi) > 84 {
		handMatched = phi[84]
	}
	if len(phi) > 85 {
		trackGain = phi[85]
	}
	if len(phi) > 87 {
		wastedSlot = phi[87]
	}

	mapFeats := []float64{
		mOpenness,
		mWR,
		mBonus,
		mOpenness * handMatched,
		mOpenness * trackGain,
		(1.0 - mOpenness) * wastedSlot,
		mOpenness * isBuild,
		mOpenness * isSponsor,
		mBonus * isBuild,
	}

	fullPhi := append([]float64{}, phi...)
	fullPhi = append(fullPhi, mapFeats...)

	sum := 0.0
	for i := 0; i < len(fullPhi) && i < len(mw.Weights); i++ {
		sum += mw.Weights[i] * fullPhi[i]
	}
	return sum
}

type MatchJob struct {
	Track       string `json:"track"`
	MatchID     int    `json:"matchId"`
	ClusterID   int    `json:"clusterId"`
	SourceGroup string `json:"sourceGroup"`
	OrigClID    int    `json:"origClId"`
	Seed        uint64 `json:"seed"`
	MapID       string `json:"mapId"`
	Seat0Policy string `json:"seat0Policy"`
	Seat1Policy string `json:"seat1Policy"`
}

type PlayerTurnStats struct {
	OwnTurns                  int     `json:"ownTurns"`
	DrawTurns                 int     `json:"drawTurns"`
	MoneyTurns                int     `json:"moneyTurns"`
	AnimalTurns               int     `json:"animalTurns"`
	ConservTurns              int     `json:"conservTurns"`
	Upgrades                  int     `json:"upgrades"`
	Donations                 int     `json:"donations"`
	DualAnimals               int     `json:"dualAnimals"`
	DecisionsCount            int     `json:"decisionsCount"`
	OverrideCount             int     `json:"overrideCount"`
	FastRolloutTriggers       int     `json:"fastRolloutTriggers"`
	FastRolloutPasses         int     `json:"fastRolloutPasses"`
	FastRolloutLatencySumMs   float64 `json:"fastRolloutLatencySumMs"`
	StallRescueTriggers       int     `json:"stallRescueTriggers"`
	LethalCloserExecutions    int     `json:"lethalCloserExecutions"`
	First2CPTurn              int     `json:"first2CPTurn"`
	FirstUpgradeTurn          int     `json:"firstUpgradeTurn"`
	SecondUpgradeTurn         int     `json:"secondUpgradeTurn"`
	ThirdUpgradeTurn          int     `json:"thirdUpgradeTurn"`
	UpgradesByTurn15          int     `json:"upgradesByTurn15"`
	FirstPartnerZooOrUnivTurn int     `json:"firstPartnerZooOrUnivTurn"`
	MultiTasks                int     `json:"multiTasks"`
	MultiBuilds               int     `json:"multiBuilds"`
	UpgradesByTurn20          int     `json:"upgradesByTurn20"`
	EndingConservation        int     `json:"endingConservation"`
	EndingAppeal              int     `json:"endingAppeal"`
	MegaburstExecutions       int     `json:"megaburstExecutions"`
	DirectDisplayPlays        int     `json:"directDisplayPlays"`
	SafeLethalExecutions      int     `json:"safeLethalExecutions"`
	OpeningSolverOverrides    int     `json:"openingSolverOverrides"`
	EfficientSponsorsPlayed   int     `json:"efficientSponsorsPlayed"`
}

type MatchOutcome struct {
	Track         string          `json:"track"`
	MatchID       int             `json:"matchId"`
	ClusterID     int             `json:"clusterId"`
	SourceGroup   string          `json:"sourceGroup"`
	OrigClID      int             `json:"origClId"`
	Seed          uint64          `json:"seed"`
	MapID         string          `json:"mapId"`
	Seat0Policy   string          `json:"seat0Policy"`
	Seat1Policy   string          `json:"seat1Policy"`
	Completed     bool            `json:"completed"`
	TotalTurns    int             `json:"totalTurns"`
	TotalSteps    int             `json:"totalSteps"`
	Seat0Score    int             `json:"seat0Score"`
	Seat1Score    int             `json:"seat1Score"`
	ScoreMargin   int             `json:"scoreMargin"`
	WinnerSeat    int             `json:"winnerSeat"`
	WinnerTurns   int             `json:"winnerTurns"`
	PolicyWon     bool            `json:"policyWon"`
	Tied          bool            `json:"tied"`
	PolicyHalfWin float64         `json:"policyHalfWin"`
	Seat0Turns    int             `json:"seat0Turns"`
	Seat1Turns    int             `json:"seat1Turns"`
	Seat0Stats    PlayerTurnStats `json:"seat0Stats"`
	Seat1Stats    PlayerTurnStats `json:"seat1Stats"`
}

func readPolicy(path string) (game.StrategyPolicy, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return game.StrategyPolicy{}, err
	}
	var p game.StrategyPolicy
	err = json.Unmarshal(b, &p)
	return p, err
}

func readWeights(path string) (ModelWeights, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return ModelWeights{}, err
	}
	var mw ModelWeights
	err = json.Unmarshal(b, &mw)
	return mw, err
}

func loadMapCatalog(path string) (map[string]MapInfo, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cat struct {
		Maps map[string]MapInfo `json:"maps"`
	}
	if err := json.Unmarshal(b, &cat); err != nil {
		return nil, err
	}
	return cat.Maps, nil
}

func findActionCard(p *game.Player, kind string) *game.ActionCard {
	for i := range p.Actions {
		if p.Actions[i].Kind == kind {
			return &p.Actions[i]
		}
	}
	return nil
}

func getActionSlot(p *game.Player, kind string) int {
	for i := range p.Actions {
		if p.Actions[i].Kind == kind {
			return i + 1
		}
	}
	return 1
}

func getActionPower(p *game.Player, kind string) int {
	return getActionSlot(p, kind)
}

func countUnhousedAnimals(st *game.State, p *game.Player) int {
	unhoused := 0
	for _, cId := range p.Hand {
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

func resolveSubDecisions(st *game.State, who int, mw ModelWeights, mInfo MapInfo) {
	for sub := 0; sub < 8 && st.Phase != "ended" && (len(st.Pending) > 0 || st.Resolution != nil); sub++ {
		p := &st.Players[who]

		// Pending upgrade
		if len(st.Pending) > 0 && (st.Pending[0].Kind == "upgrade" || st.Pending[0].Kind == "milestone") {
			priority := []string{"animals", "association", "build", "cards", "sponsors"}
			if mw.TopologyAdaptation && (mInfo.WaterRockRatio >= 0.27 || mInfo.OpennessIndex <= 5.10) {
				priority = []string{"animals", "build", "association", "cards", "sponsors"}
			}
			handled := false
			for _, targetKind := range priority {
				canUpgrade := false
				for _, a := range p.Actions {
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

		// Pending associationNext (With Unleashed Endgame Donation)
		if len(st.Pending) > 0 && st.Pending[0].Kind == "associationNext" {
			testDonateCmd := game.Command{Player: who, Kind: "choice", Choice: "donate"}
			if nextSt, errD := game.Apply(game.Clone(st), testDonateCmd); errD == nil {
				myGap := game.ConservationThreshold(p.Conservation) - p.Appeal
				if mw.UnleashedEndgameDonation && myGap <= mw.EndgameDonationGapThreshold && p.Money >= 5 {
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

func simulateK3Turns(st *game.State, who int, initCmd game.Command, mw ModelWeights, mInfo MapInfo) bool {
	st1, err := game.Apply(st, initCmd)
	if err != nil {
		return false
	}
	*st = *st1
	resolveSubDecisions(st, who, mw, mInfo)

	actionOrder := []string{"animals", "association", "build", "sponsors", "cards"}
	for ownTurn := 2; ownTurn <= 3; ownTurn++ {
		if st.Phase == "ended" {
			break
		}
		st.Active = who
		st.InBreak = false
		if st.Break < 9 {
			st.Break++
		}
		st.Pending = nil
		st.Resolution = nil

		applied := false
		for _, act := range actionOrder {
			testCmd := game.Command{Player: who, Kind: "action", Action: act}
			if nextSt, errA := game.Apply(game.Clone(st), testCmd); errA == nil {
				*st = *nextSt
				resolveSubDecisions(st, who, mw, mInfo)
				applied = true
				break
			}
		}
		if !applied {
			break
		}
	}
	return true
}

func runFastRolloutK3(st *game.State, who int, candCmd, a1Cmd game.Command, mw ModelWeights, mInfo MapInfo) (bool, float64) {
	tStart := time.Now()

	stCand := game.Clone(st)
	stA1 := game.Clone(st)

	okCand := simulateK3Turns(stCand, who, candCmd, mw, mInfo)
	okA1 := simulateK3Turns(stA1, who, a1Cmd, mw, mInfo)

	latencyMs := float64(time.Since(tStart).Microseconds()) / 1000.0

	if !okCand || !okA1 {
		return false, latencyMs
	}

	pCand := &stCand.Players[who]
	pA1 := &stA1.Players[who]

	trackCand := pCand.Appeal + 2*pCand.Conservation
	trackA1 := pA1.Appeal + 2*pA1.Conservation
	deltaTrack := trackCand - trackA1

	phiCand, errCand := game.AfterstatePhi(st, who, candCmd)
	phiA1, errA1 := game.AfterstatePhi(st, who, a1Cmd)
	if errCand != nil || errA1 != nil {
		return false, latencyMs
	}

	vCand := mw.PredictVGen(phiCand, mInfo, candCmd.Action)
	vA1 := mw.PredictVGen(phiA1, mInfo, a1Cmd.Action)
	deltaV := vCand - vA1

	// Mandatory K=3 Approval Criterion:
	// Delta_TrackSpaces >= +3 && Delta_V >= 0.0 OR Delta_V >= +2.5 && Delta_TrackSpaces >= 0
	if (deltaTrack >= 3 && deltaV >= 0.0) || (deltaV >= 2.5 && deltaTrack >= 0) {
		return true, latencyMs
	}
	return false, latencyMs
}

func chooseActionForPolicy(st *game.State, who int, policyType string, h game.StrategyPolicy,
	mwP13A, mwP12A, mwP11B, mwP11A, mwP09B, mwGen2, mwP07C ModelWeights, mInfo MapInfo, pStats *PlayerTurnStats) (game.Command, error) {

	if policyType == "H" {
		adv, errAdv := game.StrategyPolicyAdvice(st, who, 12, h)
		if errAdv != nil || len(adv.Recommendations) == 0 {
			return game.Command{}, fmt.Errorf("no H advice")
		}
		return adv.Recommendations[0].Command, nil
	}

	adv, errAdv := game.StrategyPolicyAdvice(st, who, 12, h)
	if errAdv != nil || len(adv.Recommendations) == 0 {
		return game.Command{}, fmt.Errorf("no advice")
	}
	chosenCmd := adv.Recommendations[0].Command
	pCurrent := &st.Players[who]

	mw := mwP13A
	if policyType == "P12A" {
		mw = mwP12A
	} else if policyType == "P11B" {
		mw = mwP11B
	} else if policyType == "P11A" {
		mw = mwP11A
	} else if policyType == "P09B" {
		mw = mwP09B
	} else if policyType == "P07C" {
		mw = mwP07C
	}

	myGap := game.ConservationThreshold(pCurrent.Conservation) - pCurrent.Appeal
	oppGap := game.ConservationThreshold(st.Players[1-who].Conservation) - st.Players[1-who].Appeal
	minGap := myGap
	if oppGap < minGap {
		minGap = oppGap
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

	isConstrained := (mInfo.OpennessIndex < 5.11 || mInfo.WaterRockRatio >= 0.285)

	// Delayed Stall-Rescue Watchdog: Turn 1~7 is 100% pure P09-B
	playerTurn := pStats.OwnTurns
	isStalled := false
	if (policyType == "P11B" || policyType == "P11A") && mw.DelayedStallRescue {
		if (playerTurn >= mw.StallRescueTurn1 && pStats.Upgrades == 0) || (playerTurn >= mw.StallRescueTurn2 && pStats.Upgrades <= 1) {
			isStalled = true
		}
	}

	// Sub-decision overrides
	if mw.ActiveResolutionOverrides {
		// A. Card Action Upgrade Priority
		if len(st.Pending) > 0 && (st.Pending[0].Kind == "upgrade" || st.Pending[0].Kind == "milestone") {
			if mw.WorkerUnlockingPriority && len(st.Pending) > 0 && st.Pending[0].Kind == "milestone" && pCurrent.Workers+pCurrent.Available <= 2 {
				for _, rec := range adv.Recommendations {
					if rec.Command.Choice == "worker" || rec.Command.Target == "worker" {
						chosenCmd = rec.Command
						break
					}
				}
			}

			priority := []string{"animals", "association", "build", "cards", "sponsors"}
			if mw.TopologyAdaptation && (mInfo.WaterRockRatio >= 0.27 || mInfo.OpennessIndex <= 5.10) {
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
						pStats.Upgrades++
						if st.Turn <= 15 {
							pStats.UpgradesByTurn15++
						}
						if pStats.FirstUpgradeTurn == 0 {
							pStats.FirstUpgradeTurn = st.Turn
						} else if pStats.SecondUpgradeTurn == 0 {
							pStats.SecondUpgradeTurn = st.Turn
						} else if pStats.ThirdUpgradeTurn == 0 {
							pStats.ThirdUpgradeTurn = st.Turn
						}
						break
					}
				}
			}
		}

		// B. Pending associationNext: Multi-Task Association & Unleashed Endgame Donation
		if len(st.Pending) > 0 && st.Pending[0].Kind == "associationNext" {
			taskExecuted := false
			if mw.MultiTaskAssoc && pCurrent.Available >= 1 {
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
					pStats.MultiTasks++
					taskExecuted = true
				}
			}

			if !taskExecuted && (chosenCmd.Choice == "finish" || chosenCmd.Choice == "skip") {
				testDonateCmd := game.Command{Player: who, Kind: "choice", Choice: "donate"}
				if stApplied, errD := game.Apply(game.Clone(st), testDonateCmd); errD == nil {
					donateCost := pCurrent.Money - stApplied.Players[who].Money
					remainingMoney := stApplied.Players[who].Money

					shouldDonate := false
					if policyType == "P11B" && mw.UnleashedEndgameDonation && myGap <= mw.EndgameDonationGapThreshold {
						// Core Upgrade 3: Unleashed Endgame Donation
						shouldDonate = (remainingMoney >= 0)
					} else if policyType == "P11B" || policyType == "P11A" || policyType == "P09B" {
						if minGap <= 22 {
							shouldDonate = true
						} else if donateCost <= 7 {
							if minReadyAnimalCost < 99 {
								shouldDonate = (remainingMoney >= minReadyAnimalCost+2)
							} else {
								shouldDonate = (remainingMoney >= 6)
							}
						}
					} else {
						if donateCost <= 7 && remainingMoney >= 2 {
							shouldDonate = true
						} else if (minGap <= 35 || st.Turn >= 28) && remainingMoney >= 5 {
							shouldDonate = true
						}
					}

					if shouldDonate {
						chosenCmd = testDonateCmd
						pStats.Donations++
					}
				}
			}
		}

		// C. Pending buildNext: Clean Multi-Building Split Guard
		if len(st.Pending) > 0 && st.Pending[0].Kind == "buildNext" {
			if mw.MultiBuildSplit && (chosenCmd.Choice == "finish" || len(chosenCmd.Buildings) == 0) {
				allowSplit := true
				if (policyType == "P11B" || policyType == "P11A" || policyType == "P09B") && mw.CashSyncedPipelineGuard {
					if pCurrent.Money < 6 && minReadyAnimalCost < 99 {
						allowSplit = false
					}
				}
				if allowSplit {
					for _, rec := range adv.Recommendations {
						if len(rec.Command.Buildings) > 0 && rec.Command.Choice != "finish" {
							if _, errB := game.Apply(game.Clone(st), rec.Command); errB == nil {
								chosenCmd = rec.Command
								pStats.MultiBuilds++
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
						pStats.DualAnimals++
						break
					}
				}
			}
		}
	}

	// Ordinary Root Action Hook
	if game.NT03Ordinary(st) {
		pBefore := &st.Players[who]
		oppBefore := &st.Players[1-who]
		pStats.DecisionsCount++

		eval, errEval := game.NT03Evaluate(st, who, 12, h, nil)
		if errEval == nil && len(eval.Candidates) > 1 {
			a1 := eval.Candidates[0]
			phi1, err1 := game.AfterstatePhi(st, who, a1.Command)
			if err1 == nil {
				pCurrentScore := pBefore.Appeal - game.ConservationThreshold(pBefore.Conservation)
				oppCurrentScore := oppBefore.Appeal - game.ConservationThreshold(oppBefore.Conservation)

				// ==============================================================
				// CORE UPGRADE 1: SAFE ENDGAME LETHAL CLOSING SOLVER
				// ==============================================================
				if (policyType == "P13A" || policyType == "P12A" || policyType == "P11B") && mw.ExactLethalCloser && myGap <= mw.LethalScanGapThreshold {
					var bestLethal1Cmd *game.Command
					bestLethal1Margin := -999.0

					for _, cand := range eval.Candidates {
						stPrime1, errP1 := game.Apply(game.Clone(st), cand.Command)
						if errP1 != nil {
							continue
						}
						resolveSubDecisions(stPrime1, who, mw, mInfo)
						pAfter1 := &stPrime1.Players[who]
						afterGap := game.ConservationThreshold(pAfter1.Conservation) - pAfter1.Appeal
						myPostScore := pAfter1.Appeal - game.ConservationThreshold(pAfter1.Conservation)
						margin := float64(myPostScore - oppCurrentScore)
						safeMargin := margin
						if mw.SafeEndgameLethalCloser {
							safeMargin = margin - mw.OppHiddenEndgameBuffer
						}

						// 1-Step Exact Lethal Closing
						if afterGap <= 0 {
							if mw.SafeEndgameLethalCloser {
								if safeMargin >= mw.SafeLethalMarginCloseThreshold {
									if safeMargin > bestLethal1Margin {
										bestLethal1Margin = safeMargin
										cmdCopy := cand.Command
										bestLethal1Cmd = &cmdCopy
									}
								}
							} else if margin >= mw.LethalMarginMin {
								if margin > bestLethal1Margin {
									bestLethal1Margin = margin
									cmdCopy := cand.Command
									bestLethal1Cmd = &cmdCopy
								}
							}
						}
					}

					// If 1-step lethal closing exists, 100% immediately execute it!
					if bestLethal1Cmd != nil {
						pStats.LethalCloserExecutions++
						pStats.SafeLethalExecutions++
						pStats.OverrideCount++
						return *bestLethal1Cmd, nil
					}

					// 2-Step Deterministic Lethal Closing Scan
					var bestLethal2Cmd *game.Command
					bestLethal2Margin := -999.0

					for _, cand := range eval.Candidates {
						stPrime1, errP1 := game.Apply(game.Clone(st), cand.Command)
						if errP1 != nil {
							continue
						}
						resolveSubDecisions(stPrime1, who, mw, mInfo)

						// Simulate next own turn step
						stPrime1.Active = who
						stPrime1.InBreak = false
						if stPrime1.Break < 9 {
							stPrime1.Break++
						}
						stPrime1.Pending = nil
						stPrime1.Resolution = nil

						for _, nextAct := range []string{"association", "animals", "build"} {
							testStep2Cmd := game.Command{Player: who, Kind: "action", Action: nextAct}
							stPrime2, errP2 := game.Apply(game.Clone(stPrime1), testStep2Cmd)
							if errP2 != nil {
								continue
							}
							resolveSubDecisions(stPrime2, who, mw, mInfo)
							pAfter2 := &stPrime2.Players[who]
							step2Gap := game.ConservationThreshold(pAfter2.Conservation) - pAfter2.Appeal
							step2Margin := float64((pAfter2.Appeal - game.ConservationThreshold(pAfter2.Conservation)) - oppCurrentScore)
							safeStep2Margin := step2Margin
							if mw.SafeEndgameLethalCloser {
								safeStep2Margin = step2Margin - mw.OppHiddenEndgameBuffer
							}

							if step2Gap <= 0 {
								if mw.SafeEndgameLethalCloser {
									if safeStep2Margin >= mw.SafeLethalMarginCloseThreshold {
										if safeStep2Margin > bestLethal2Margin {
											bestLethal2Margin = safeStep2Margin
											cmdCopy := cand.Command
											bestLethal2Cmd = &cmdCopy
										}
										break
									}
								} else if step2Margin >= 3.0 {
									if step2Margin > bestLethal2Margin {
										bestLethal2Margin = step2Margin
										cmdCopy := cand.Command
										bestLethal2Cmd = &cmdCopy
									}
									break
								}
							}
						}
					}

					if bestLethal2Cmd != nil && bestLethal2Margin >= 3.0 {
						pStats.LethalCloserExecutions++
						pStats.SafeLethalExecutions++
						pStats.OverrideCount++
						return *bestLethal2Cmd, nil
					}
				}

				// ==============================================================
				// P12-A UPGRADE 1: MIDGAME 2-STEP MEGABURST SOLVER (20 < myGap <= 48)
				// ==============================================================
				var bestMegaburstCmd *game.Command
				bestMegaburstAdvance := 0
				if (policyType == "P12A" || policyType == "P11B") && mw.MidgameMegaburstSolver && myGap > mw.MegaburstGapMin && myGap <= mw.MegaburstGapMax {
					for _, cand := range eval.Candidates {
						hGap := a1.BaseScore - cand.BaseScore
						if hGap > mw.MegaburstMaxHGap {
							continue
						}

						stPrime1, errP1 := game.Apply(game.Clone(st), cand.Command)
						if errP1 != nil {
							continue
						}
						resolveSubDecisions(stPrime1, who, mw, mInfo)
						pAfter1 := &stPrime1.Players[who]
						trackAdv1 := (pAfter1.Appeal - pBefore.Appeal) + 2*(pAfter1.Conservation-pBefore.Conservation)

						stPrime1.Active = who
						stPrime1.InBreak = false
						if stPrime1.Break < 9 {
							stPrime1.Break++
						}
						stPrime1.Pending = nil
						stPrime1.Resolution = nil

						for _, nextAct := range []string{"animals", "association", "build", "sponsors"} {
							testStep2Cmd := game.Command{Player: who, Kind: "action", Action: nextAct}
							stPrime2, errP2 := game.Apply(game.Clone(stPrime1), testStep2Cmd)
							if errP2 != nil {
								continue
							}
							resolveSubDecisions(stPrime2, who, mw, mInfo)
							pAfter2 := &stPrime2.Players[who]
							trackAdv12 := (pAfter2.Appeal - pBefore.Appeal) + 2*(pAfter2.Conservation-pBefore.Conservation)
							gap2 := game.ConservationThreshold(pAfter2.Conservation) - pAfter2.Appeal

							if trackAdv12 >= mw.MegaburstTwoStepAdvanceThreshold || trackAdv1 >= mw.MegaburstSingleStepAdvanceThreshold || gap2 <= mw.MegaburstEndgameEnterThreshold {
								if trackAdv12 > bestMegaburstAdvance {
									bestMegaburstAdvance = trackAdv12
									cmdCopy := cand.Command
									bestMegaburstCmd = &cmdCopy
								}
								break
							}
						}
					}
				}

				// ==============================================================
				// P13-A UPGRADE 2: OPENING COMPOUND IGNITION SOLVER (myGap > 48)
				// ==============================================================
				var bestOpeningCmd *game.Command
				bestOpeningScore := -999.0
				if (policyType == "P13A" || policyType == "P12A") && mw.OpeningCompoundSolver && myGap > mw.OpeningGapThreshold {
					for _, cand := range eval.Candidates {
						stPrime1, errP1 := game.Apply(game.Clone(st), cand.Command)
						if errP1 != nil {
							continue
						}
						resolveSubDecisions(stPrime1, who, mw, mInfo)
						pAfter1 := &stPrime1.Players[who]
						trackAdv1 := float64((pAfter1.Appeal - pBefore.Appeal) + 2*(pAfter1.Conservation-pBefore.Conservation))
						upg1 := float64(pAfter1.Conservation/2 - pBefore.Conservation/2)
						if upg1 < 0 {
							upg1 = 0
						}
						part1 := float64(len(pAfter1.Partners) + len(pAfter1.Universities) - len(pBefore.Partners) - len(pBefore.Universities))

						opScore := trackAdv1 + mw.OpeningUpgradeWeight*upg1 + mw.OpeningPartnerWeight*part1
						if cand.Command.Action == "cards" && len(pBefore.Hand) >= 3 {
							opScore -= mw.OpeningIdleTax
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
				} else if a1.Command.Mode == "x" || a1.Command.Action == "x" {
					isIdleH = true
				}

				isSprint := mw.EndgameSprintGuard && (st.Turn >= mw.EndgameSprintTurn || minGap <= 24)
				horizonScale := float64(minGap) / 85.0
				if horizonScale > 1.0 {
					horizonScale = 1.0
				} else if horizonScale < 0.20 {
					horizonScale = 0.20
				}

				var hTrackAdv int
				var hNetScoreAdv int
				if isSprint {
					if stPrimeA1, errA1 := game.Apply(game.Clone(st), a1.Command); errA1 == nil {
						pA1 := &stPrimeA1.Players[who]
						hTrackAdv = (pA1.Appeal - pBefore.Appeal) + 2*(pA1.Conservation-pBefore.Conservation)
						hScore := pA1.Appeal - game.ConservationThreshold(pA1.Conservation)
						hNetScoreAdv = hScore - pCurrentScore
					}
				}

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

				bestScore := a1.BaseScore
				bestCand := a1
				overrideSelected := false

				breakRemaining := 9 - st.Break
				if breakRemaining < 0 {
					breakRemaining = 0
				}
				assocSlot := getActionSlot(pBefore, "association")
				needsWorkerRecall := false
				if (policyType == "P11B" || policyType == "P11A" || policyType == "P09B") && mw.WorkerRecallBreakCycling {
					if (pBefore.Available == 0 && assocSlot >= 2) || (readyAnimalsCount >= 2 && pBefore.Money < minReadyAnimalCost && breakRemaining <= 4) {
						needsWorkerRecall = true
					}
				}

				for _, cand := range candsPool {
					if cand == &a1 {
						continue
					}
					hGap := a1.BaseScore - cand.BaseScore

					stPrimeCand, errCand := game.Apply(game.Clone(st), cand.Command)
					if errCand != nil {
						continue
					}
					pCand := &stPrimeCand.Players[who]
					candTrackAdv := (pCand.Appeal - pBefore.Appeal) + 2*(pCand.Conservation-pBefore.Conservation)
					candScore := pCand.Appeal - game.ConservationThreshold(pCand.Conservation)
					candNetScoreAdv := candScore - pCurrentScore
					projectedNetMargin := candScore - oppCurrentScore
					candGap := game.ConservationThreshold(pCand.Conservation) - pCand.Appeal

					if isSprint {
						if hTrackAdv > 0 && candTrackAdv <= 0 {
							continue
						}
						if candGap <= 0 && projectedNetMargin <= 0 {
							continue
						}
						if projectedNetMargin <= 2 && candNetScoreAdv < hNetScoreAdv {
							continue
						}
					}

					isHighTempoSprint := (cand.Command.Action == "animals" || cand.Command.Action == "association") && candTrackAdv >= 3
					isAntiIdle := isIdleH && isHighTempoSprint

					comboBonus, isBurst := evalBurstCombo(st, who, cand.Command, isConstrained)

					isMultiAssocCand := false
					multiAssocBonus := 0.0
					if mw.MultiTaskAssoc && cand.Command.Action == "association" {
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
					if mw.MultiBuildSplit && cand.Command.Action == "build" {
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

					cashSyncedPenalty := 0.0
					if (policyType == "P11B" || policyType == "P11A" || policyType == "P09B") && mw.CashSyncedPipelineGuard && cand.Command.Action == "build" {
						estBuildCost := 6
						if isMultiBuildCand {
							estBuildCost = 12
						}
						postBuildCash := pBefore.Money - estBuildCost
						if breakRemaining <= 2 {
							postBuildCash += pBefore.Appeal/5 + pBefore.Income
						}
						if minReadyAnimalCost < 99 && postBuildCash < minReadyAnimalCost-2 {
							cashSyncedPenalty = 2.20
							multiBuildBonus = 0.0
							isMultiBuildCand = false
						}
					}

					upgradeImplicitBonus := 0.0
					if mw.UpgradeImplicitHorizon {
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

					xTokenTempoBonus := 0.0
					if (policyType == "P11B" || policyType == "P11A" || policyType == "P09B") && mw.ActiveXTokenTempoRelease && pBefore.X >= 1 {
						actSlot := getActionSlot(pBefore, cand.Command.Action)
						if actSlot == 3 || actSlot == 4 {
							if cand.Command.Boost >= 1 {
								if cand.Command.Action == "animals" && (readyAnimalsCount >= 1 || pBefore.Money >= 12) {
									xTokenTempoBonus = 2.40 + 0.60*float64(cand.Command.Boost)
								} else if cand.Command.Action == "association" && isMultiAssocCand {
									xTokenTempoBonus = 2.40 + 0.60*float64(cand.Command.Boost)
								}
							}
						}
					}

					breakRecallBonus := 0.0
					if (policyType == "P11B" || policyType == "P11A" || policyType == "P09B") && needsWorkerRecall && breakRemaining <= 4 {
						if cand.Command.Action == "sponsors" && (cand.Command.Mode == "break" || cand.Command.Mode == "money") {
							breakRecallBonus = 2.40 + 0.50*float64(4-breakRemaining)
						} else if cand.Command.Action == "cards" {
							breakRecallBonus = 1.80 + 0.40*float64(4-breakRemaining)
						}
					}

					// DELAYED STALL-RESCUE WATCHDOG
					stallRescueBonus := 0.0
					stallMaxGap := 0.0
					if isStalled {
						triggersRescue := false
						if pBefore.Conservation < 2 && pCand.Conservation >= 2 {
							triggersRescue = true
						}
						if pBefore.Reputation < 5 && pCand.Reputation >= 5 {
							triggersRescue = true
						}
						assocCard := findActionCard(pBefore, "association")
						if assocCard != nil && assocCard.Upgraded {
							if len(pBefore.Partners) < 2 && len(pCand.Partners) >= 2 {
								triggersRescue = true
							}
						}
						if triggersRescue {
							stallRescueBonus = mw.StallRescueBonus
							stallMaxGap = mw.StallRescueMaxGap
							pStats.StallRescueTriggers++
						}
					}

					conservationChainBonus := 0.0
					isChain := false
					if cand.Command.Action == "association" {
						for _, t := range cand.Command.Tasks {
							if t.Kind == "project" || t.Kind == "conservation" {
								conservationChainBonus += 2.20
								isChain = true
								break
							}
						}
					}

					maxGapAllowed := mw.MaxOverrideHGap
					if isBurst || isChain || isMultiAssocCand || isMultiBuildCand || xTokenTempoBonus > 0 || breakRecallBonus > 0 {
						maxGapAllowed = mw.MaxOverrideHGapBurst
					}
					if isAntiIdle {
						maxGapAllowed = mw.MaxOverrideHGapAntiIdle
					}
					if stallMaxGap > maxGapAllowed {
						maxGapAllowed = stallMaxGap
					}

					// CORE UPGRADE 2: DEAD-ZONE FREE FASTROLLOUT-K3 (0.15 <= H_gap <= 4.00)
					fastRolloutTriggered := false
					fastRolloutApproved := false
					if (policyType == "P13A" || policyType == "P12A" || policyType == "P11B" || policyType == "P11A") && mw.FastRolloutK3 && (hGap >= mw.FastRolloutMinHGap && hGap <= mw.FastRolloutMaxHGap) && pStats.FastRolloutTriggers < mw.FastRolloutK3Quota {
						fastRolloutTriggered = true
						pStats.FastRolloutTriggers++
						approved, latMs := runFastRolloutK3(st, who, cand.Command, a1.Command, mwGen2, mInfo)
						pStats.FastRolloutLatencySumMs += latMs
						if approved {
							fastRolloutApproved = true
							pStats.FastRolloutPasses++
							if maxGapAllowed < mw.FastRolloutMaxHGap {
								maxGapAllowed = mw.FastRolloutMaxHGap
							}
						}
					}

					isMegaburstCand := false
					if bestMegaburstCmd != nil && cand.Command.Action == bestMegaburstCmd.Action {
						isMegaburstCand = true
						if maxGapAllowed < mw.MegaburstMaxHGap {
							maxGapAllowed = mw.MegaburstMaxHGap
						}
					}

					isOpeningCand := false
					if bestOpeningCmd != nil && cand.Command.Action == bestOpeningCmd.Action {
						isOpeningCand = true
						if maxGapAllowed < 3.80 {
							maxGapAllowed = 3.80
						}
					}

					if hGap > maxGapAllowed && !fastRolloutApproved && !isMegaburstCand && !isOpeningCand {
						continue
					}

					phiK, errK := game.AfterstatePhi(st, who, cand.Command)
					if errK != nil {
						continue
					}

					if isConstrained && cand.Command.Action == "build" && phiK[84] <= 0 {
						continue
					}
					// Strict draw turns control to push avg draw turns <= 5.80
					if cand.Command.Action == "cards" && (len(pBefore.Hand) >= 2 || hasPlayableAnimalNow || pBefore.Money < 3) && breakRecallBonus == 0.0 {
						continue
					}

					dPhi := make([]float64, len(phiK))
					for d := 0; d < len(phiK) && d < len(phi1); d++ {
						dPhi[d] = phiK[d] - phi1[d]
					}

					deltaU := mwGen2.PredictDeltaU(dPhi, mInfo, cand.Command.Action)

					isDirectDisplayPlay := false
					animalsCard := findActionCard(pBefore, "animals")
					if mw.AnimalsDisplayDirectPlayBonus > 0 && animalsCard != nil && animalsCard.Upgraded && cand.Command.Action == "animals" {
						for _, cId := range cand.Command.Cards {
							inHand := false
							for _, hCard := range pBefore.Hand {
								if hCard == cId {
									inHand = true
									break
								}
							}
							if !inHand {
								isDirectDisplayPlay = true
								break
							}
						}
					}
					if isDirectDisplayPlay {
						pStats.DirectDisplayPlays++
						deltaU += mw.AnimalsDisplayDirectPlayBonus
					}

					if isMegaburstCand {
						deltaU += 3.50
						pStats.MegaburstExecutions++
					}

					if isOpeningCand {
						deltaU += 2.80
						pStats.OpeningSolverOverrides++
					}

					if mw.EfficientSponsorRecognition && cand.Command.Action == "sponsors" {
						deltaU += mw.TrackAdvancingSponsorBonus
						pStats.EfficientSponsorsPlayed++
					}

					if isBurst {
						deltaU += comboBonus
					}
					if isAntiIdle {
						deltaU += 2.20
					}
					if isChain {
						deltaU += conservationChainBonus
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
					if xTokenTempoBonus > 0 {
						deltaU += xTokenTempoBonus
					}
					if breakRecallBonus > 0 {
						deltaU += breakRecallBonus
					}
					if stallRescueBonus > 0 {
						deltaU += stallRescueBonus
					}
					if fastRolloutApproved {
						deltaU += 2.60
					}

					if cashSyncedPenalty > 0 {
						deltaU -= cashSyncedPenalty
					}

					if (policyType == "P11B" || policyType == "P11A" || policyType == "P09B") && breakRecallBonus == 0.0 {
						if pBefore.Available >= 1 && (readyAnimalsCount >= 2 || pBefore.Money >= 12 || minGap <= 28) {
							if cand.Command.Action == "cards" {
								deltaU -= 3.20
							}
							if cand.Command.Action == "sponsors" && (cand.Command.Mode == "money" || cand.Command.Mode == "break" || len(cand.Command.Cards) == 0) && pBefore.Money >= 5 {
								deltaU -= 2.50
							}
						}
					}

					effThresh := mw.OverrideThreshold
					if isBurst || isChain || isMultiAssocCand || isMultiBuildCand || xTokenTempoBonus > 0 || breakRecallBonus > 0 || stallRescueBonus > 0 || fastRolloutApproved {
						effThresh -= 0.35
					}
					if isAntiIdle {
						effThresh -= 0.50
					}
					if isSprint {
						effThresh -= 0.30
					}

					candFinalScore := cand.BaseScore + deltaU
					if (deltaU >= effThresh || fastRolloutApproved) && candFinalScore > bestScore {
						bestScore = candFinalScore
						bestCand = *cand
						overrideSelected = true
					}
					_ = fastRolloutTriggered
				}

				if overrideSelected {
					pStats.OverrideCount++
					chosenCmd = bestCand.Command
				}
			}
		}
	}

	return chosenCmd, nil
}
