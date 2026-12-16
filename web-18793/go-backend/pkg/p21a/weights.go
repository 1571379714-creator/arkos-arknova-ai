package p21a

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"

	"arknova.training/internal/game"
)

type ModelWeightsP21A struct {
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
	ScoreAwareSprint                    bool      `json:"scoreAwareSprint"`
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
	BeamRolloutK3B3                     bool      `json:"beamRolloutK3B3"`
	CoreActionSlot5Priority             float64   `json:"coreActionSlot5Priority"`
	MultiplayerCompatibility            bool      `json:"multiplayerCompatibility"`
	MaxPlayersSupported                 int       `json:"maxPlayersSupported"`
	LeadingOpponentTracking             bool      `json:"leadingOpponentTracking"`
	MultiplayerLethalSafeguard          bool      `json:"multiplayerLethalSafeguard"`
	MultiplayerLeaderBufferMin          float64   `json:"multiplayerLeaderBufferMin"`
	ExtremeDeadlockGuard                bool      `json:"extremeDeadlockGuard"`
	ExtremeDeadlockThreshold            int       `json:"extremeDeadlockThreshold"`
	DeadlockRecoveryBonus               float64   `json:"deadlockRecoveryBonus"`
	EarlyReputationSnapOverride         bool      `json:"earlyReputationSnapOverride"`
	BaseGameOnlySupport                 bool      `json:"baseGameOnlySupport"`
	MarineFeatureMaskingInBase          bool      `json:"marineFeatureMaskingInBase"`
	BaseGameEnclosureWeightAdj          float64   `json:"baseGameEnclosureWeightAdj"`
	BaseGameAnimalPacingAdj             float64   `json:"baseGameAnimalPacingAdj"`
	BaseGameConservationWeightAdj       float64   `json:"baseGameConservationWeightAdj"`
	FullMarineVariantDraftSupport       bool      `json:"fullMarineVariantDraftSupport"`
	VariantActionDraftEvaluator         bool      `json:"variantActionDraftEvaluator"`
	VariantDraftCardSynergyBonus        float64   `json:"variantDraftCardSynergyBonus"`
	VariantAnimalsActionBonus           float64   `json:"variantAnimalsActionBonus"`
	VariantBuildActionBonus             float64   `json:"variantBuildActionBonus"`
	VariantCardsActionBonus             float64   `json:"variantCardsActionBonus"`
	VariantAssociationActionBonus       float64   `json:"variantAssociationActionBonus"`
	VariantSponsorsActionBonus          float64   `json:"variantSponsorsActionBonus"`
	Weights                             []float64 `json:"weights"`
	Std                                 []float64 `json:"std"`
}

func (mw *ModelWeightsP21A) PredictDeltaU(dPhi []float64, mInfo MapInfo, action string, isBaseGame bool) float64 {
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

	total := 0.0
	nBase := mw.BaseDims
	if nBase > len(mw.Weights) {
		nBase = len(mw.Weights)
	}

	for i := 0; i < nBase && i < len(dPhi); i++ {
		w := mw.Weights[i]
		val := dPhi[i]
		if isBaseGame && mw.MarineFeatureMaskingInBase {
			// Marine feature index offsets (aquarium, reef, wave cards)
			if (i >= 80 && i <= 88) || (i >= 95 && i <= 102) {
				val = 0.0
			}
		}
		total += w * val
	}

	// Map interaction terms
	for i := 0; i < len(mapFeats) && (nBase+i) < len(mw.Weights); i++ {
		total += mw.Weights[nBase+i] * mapFeats[i]
	}

	if isBaseGame {
		if action == "build" {
			total *= mw.BaseGameEnclosureWeightAdj
		} else if action == "animals" {
			total *= mw.BaseGameAnimalPacingAdj
		} else if action == "association" {
			total *= mw.BaseGameConservationWeightAdj
		}
	}

	return total
}

func LoadWeights(path string) (*ModelWeightsP21A, string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	var mw ModelWeightsP21A
	if err := json.Unmarshal(b, &mw); err != nil {
		return nil, "", err
	}
	for _, v := range mw.Weights {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, "", fmt.Errorf("non-finite weight value detected")
		}
	}
	digest := sha256.Sum256(b)
	return &mw, hex.EncodeToString(digest[:]), nil
}

func LoadPolicyH(path string) (game.StrategyPolicy, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return game.StrategyPolicy{}, err
	}
	var p game.StrategyPolicy
	err = json.Unmarshal(b, &p)
	return p, err
}

func LoadMapCatalog(path string) (map[string]MapInfo, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var raw struct {
		Maps map[string]MapInfo `json:"maps"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, err
	}
	return raw.Maps, nil
}
