package game

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"math"
)

//go:embed strategy_policy.json
var releasedStrategyPolicyJSON []byte

var releasedStrategyPolicy = func() StrategyPolicy {
	var p StrategyPolicy
	if err := json.Unmarshal(releasedStrategyPolicyJSON, &p); err != nil {
		panic(err)
	}
	if err := p.Validate(); err != nil {
		panic(err)
	}
	return p
}()

// ReleasedStrategyPolicy returns a value copy, never mutable shared weights.
func ReleasedStrategyPolicy() StrategyPolicy { return releasedStrategyPolicy }

// B3LegacyNumericWeights returns the 12-dimensional numeric weights verified in B3/g02-p07
func B3LegacyNumericWeights() StrategyPolicy {
	return StrategyPolicy{
		Name:         "b3-legacy-numeric-base",
		Progress:     0.750913,
		Money:        1.383887,
		Income:       0.524623,
		Reputation:   3.77239,
		X:            0.254243,
		Development:  4.0,
		Hand:         1.069234,
		Housing:      1.351466,
		Project:      1.896193,
		Sponsor:      1.21469,
		Continuation: 0.896238,
		Planning:     1.937321,
	}
}

// StrategyPolicy is an immutable set of evaluation weights and feature flags.
type StrategyPolicy struct {
	Name                    string  `json:"name"`
	Progress                float64 `json:"progress"`
	Money                   float64 `json:"money"`
	Income                  float64 `json:"income"`
	Reputation              float64 `json:"reputation"`
	X                       float64 `json:"x"`
	Development             float64 `json:"development"`
	Hand                    float64 `json:"hand"`
	Housing                 float64 `json:"housing"`
	Project                 float64 `json:"project"`
	Sponsor                 float64 `json:"sponsor"`
	Continuation            float64 `json:"continuation"`
	Planning                float64 `json:"planning"`

	// Feature flags
	ReserveReadyHousing      bool    `json:"reserveReadyHousing,omitempty"`
	KnownCardFit             bool    `json:"knownCardFit,omitempty"`
	KnownVenomEnd            bool    `json:"knownVenomEnd,omitempty"`
	ActionExecutionWindows   bool    `json:"actionExecutionWindows,omitempty"`
	Map11DevelopmentAware    bool    `json:"map11DevelopmentAware,omitempty"`
	PhaseInvestmentSchedule  bool    `json:"phaseInvestmentSchedule,omitempty"`
	InvestmentFadeStart      float64 `json:"investmentFadeStart,omitempty"`
	InvestmentFadeEnd        float64 `json:"investmentFadeEnd,omitempty"`
	SeparateUpgradeValue     bool    `json:"separateUpgradeValue,omitempty"`
	UpgradeResidualFactor    float64 `json:"upgradeResidualFactor,omitempty"`
	DeterministicTieBreak    bool    `json:"deterministicTieBreak,omitempty"`
	UpgradeAllSlots          bool    `json:"upgradeAllSlots,omitempty"`
	KnownContinuationTail    bool    `json:"knownContinuationTail,omitempty"`
	ContinuationAlternatives bool    `json:"continuationAlternatives,omitempty"`
	JointVisiblePlans        bool    `json:"jointVisiblePlans,omitempty"`
}

func BaselineStrategyPolicy() StrategyPolicy {
	return StrategyPolicy{Name: "tempo-baseline", Progress: 1, Money: 1, Income: 1, Reputation: 1, X: 1, Development: 1, Hand: 1, Housing: 1, Project: 1, Sponsor: 1, Continuation: 1, Planning: 0}
}

// Preset configurations for R3

// 1. released-control: current frozen cognate Stable-H, original Released weights, R3 features all OFF
func ConfigReleasedControlPolicy() StrategyPolicy {
	p := ReleasedStrategyPolicy()
	p.Name = "r3-released-control"
	return p
}

// 2. legacy-numeric: B3 control numeric weights, no R2/R3 features
func ConfigLegacyNumericPolicy() StrategyPolicy {
	p := B3LegacyNumericWeights()
	p.Name = "r3-legacy-numeric"
	return p
}

// 3. legacy-core: B3 numeric weights + verified windows/housing/card-fit/venom/upgrade/continuation improvements
// (Excludes arbitrary turn-based decay)
func ConfigLegacyCorePolicy() StrategyPolicy {
	p := B3LegacyNumericWeights()
	p.Name = "r3-legacy-core"
	p.ReserveReadyHousing = true
	p.KnownCardFit = true
	p.KnownVenomEnd = true
	p.ActionExecutionWindows = true
	p.Map11DevelopmentAware = true
	p.UpgradeAllSlots = true
	p.KnownContinuationTail = true
	p.ContinuationAlternatives = true
	p.JointVisiblePlans = true
	p.DeterministicTieBreak = true
	return p
}

// 4. legacy-full: legacy-core + explicitly declared phase recovery and separate upgrade residual
func ConfigLegacyFullPolicy() StrategyPolicy {
	p := ConfigLegacyCorePolicy()
	p.Name = "r3-legacy-full"
	p.PhaseInvestmentSchedule = true
	p.InvestmentFadeStart = 12
	p.InvestmentFadeEnd = 45
	p.SeparateUpgradeValue = true
	p.UpgradeResidualFactor = 0.35
	return p
}

// Backward-compatible aliases
func ConfigControlPolicy() StrategyPolicy        { return ConfigReleasedControlPolicy() }
func ConfigWindowsPolicy() StrategyPolicy        { return ConfigLegacyCorePolicy() }
func ConfigHousingWindowsPolicy() StrategyPolicy { return ConfigLegacyCorePolicy() }
func ConfigFullComboPolicy() StrategyPolicy      { return ConfigLegacyFullPolicy() }

func (p StrategyPolicy) Validate() error {
	if math.IsNaN(p.Planning) || math.IsInf(p.Planning, 0) || p.Planning < 0 || p.Planning > 4 {
		return fmt.Errorf("planning weight must be finite and between 0 and 4")
	}
	for _, v := range []float64{p.Progress, p.Money, p.Income, p.Reputation, p.X, p.Development, p.Hand, p.Housing, p.Project, p.Sponsor, p.Continuation} {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < .1 || v > 4 {
			return fmt.Errorf("strategy weights must be finite and between 0.1 and 4")
		}
	}
	return nil
}
