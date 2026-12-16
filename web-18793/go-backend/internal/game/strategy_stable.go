package game

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"sort"
)

const StableStrategyVersion = "stable-h-v1"

// StableDecisionAudit contains no hidden cards, RNG state, or hypothetical wins.
// Rejected candidates are proposals rejected before selection, not failed moves.
type StableDecisionAudit struct {
	EffectivePolicy             *StrategyPolicy `json:"effectivePolicy,omitempty"`
	Version                     string          `json:"version"`
	Generated                   int             `json:"generated"`
	Scored                      int             `json:"scored"`
	RejectedDuringEvaluation    int             `json:"rejectedDuringEvaluation"`
	ImmediateRevisionCandidates int             `json:"immediateRevisionCandidates"`
	PublicContinuationFrames    int             `json:"publicContinuationFrames"`
}

func StableStrategyIdentity() string {
	b, _ := json.Marshal(struct {
		Version string
		Policy  StrategyPolicy
	}{StableStrategyVersion, ReleasedStrategyPolicy()})
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

// stableStrategyModel keeps the original H visibility boundary and restores
// public control flow omitted from its older projection. In particular a nested
// placement/reward must return to its real parent, not finish a fictional turn.
// Never copy the original deck, private objectives, RNG, or whole state here.
func stableStrategyModel(s *State, viewer int) (*State, View, error) {
	m, v, err := strategyModel(s, viewer)
	if err != nil {
		return nil, v, err
	}
	m.VenomRemovedOwn, m.VenomSettled = s.VenomRemovedOwn, s.VenomSettled
	for _, frame := range s.ResolutionStack {
		if frame == nil {
			return nil, v, fmt.Errorf("nil public continuation frame")
		}
		copyState := *s
		copyState.Resolution = frame
		projected := copyState.Project(viewer).Resolution
		b, err := json.Marshal(projected)
		if err != nil {
			return nil, v, err
		}
		var safe Resolution
		if err := json.Unmarshal(b, &safe); err != nil {
			return nil, v, err
		}
		m.ResolutionStack = append(m.ResolutionStack, &safe)
	}
	return m, v, nil
}

func StableStrategyAdvice(s *State, viewer, limit int) (Advice, error) {
	a, _, err := StableStrategyAdviceDetailed(s, viewer, limit)
	return a, err
}

func EvaluateStableStrategyCommand(s *State, viewer int, c Command) (StrategyRecommendation, error) {
	m, v, err := stableStrategyModel(s, viewer)
	if err != nil {
		return StrategyRecommendation{}, err
	}
	if c.Player != viewer {
		return StrategyRecommendation{}, fmt.Errorf("command player differs from viewer")
	}
	if c.Kind == "actionDraft" && v.ActionDraft != nil {
		for _, r := range strategyDraft(v, viewer) {
			if reflectStrategyCards(r.Command.Cards, c.Cards) {
				r.Command = c
				return r, nil
			}
		}
		return StrategyRecommendation{}, fmt.Errorf("invalid action draft selection")
	}
	return strategyEvaluateWithPolicy(m, v, c, ReleasedStrategyPolicy())
}

// StableStrategyAdviceDetailed consolidates the working H evaluator rather than
// importing unvalidated weights, fake rollout turns, or P21's two-player index.
func StableStrategyAdviceDetailed(s *State, viewer, limit int) (Advice, StableDecisionAudit, error) {
	return stableStrategyAdviceWithPolicy(s, viewer, limit, ReleasedStrategyPolicy())
}

// CandidateStrategyAdviceDetailed evaluates advice with a specified policy configuration.
func CandidateStrategyAdviceDetailed(s *State, viewer, limit int, policy StrategyPolicy) (Advice, StableDecisionAudit, error) {
	effective := strategyDecisionPolicy(s, viewer, policy)
	a, d, err := stableStrategyAdviceWithPolicy(s, viewer, limit, effective)
	if policy.PhaseInvestmentSchedule || policy.SeparateUpgradeValue {
		d.EffectivePolicy = &effective
	}
	a.Method = StrategyR2Version
	d.Version = StrategyR2Version
	return a, d, err
}

func stableStrategyAdviceWithPolicy(s *State, viewer, limit int, policy StrategyPolicy) (Advice, StableDecisionAudit, error) {
	d := StableDecisionAudit{Version: StableStrategyVersion}
	a := Advice{Player: viewer, Method: StableStrategyVersion, Recommendations: []StrategyRecommendation{},
		Warnings: []string{"继承H的可见信息估值与有限候选；分数不是胜率，尚未证明棋力提升。"}}
	if s == nil || viewer < 0 || viewer >= len(s.Players) || DecisionPlayer(s) != viewer {
		return a, d, fmt.Errorf("invalid or inactive decision player")
	}
	m, v, err := stableStrategyModel(s, viewer)
	if err != nil {
		return a, d, err
	}
	a.Turn = v.Turn
	d.PublicContinuationFrames = len(m.ResolutionStack)
	if m.Resolution != nil && m.Resolution.Input != nil && m.Resolution.Input.Kind == "venomRepair" {
		a.NeedsUndo = true
		return a, d, nil
	}
	if limit <= 0 {
		limit = 3
	}
	limit = min(limit, 12)
	if v.ActionDraft != nil {
		a.Recommendations = strategyDraft(v, viewer)
		d.Generated, d.Scored = len(a.Recommendations), len(a.Recommendations)
		if len(a.Recommendations) > limit {
			a.Recommendations = a.Recommendations[:limit]
		}
		return a, d, nil
	}
	horizon := newStrategyHorizon(m, v, viewer, policy)
	revision := map[string]bool{}
	key := func(c Command) string { b, _ := json.Marshal(c); return string(b) }
	for _, c := range strategyWindowCandidates(m, v, viewer, policy) {
		d.Generated++
		r, e := horizon.evaluate(c)
		if e != nil || math.IsNaN(r.Score) || math.IsInf(r.Score, 0) {
			d.RejectedDuringEvaluation++
			continue
		}
		// Probe outstanding observable poison obligation
		if m.Active >= 0 && m.Active < len(m.Players) && !m.VenomSettled && !m.VenomRemovedOwn && len(venomCards(&m.Players[m.Active])) > 0 {
			n, e := Apply(m, c)
			if e != nil {
				d.RejectedDuringEvaluation++
				continue
			}
			risky := n.Resolution != nil && n.Resolution.Action == "venom_repair"
			if policy.KnownVenomEnd && n.AwaitingConfirmation && n.Resolution == nil && len(n.Pending) == 0 && n.Active == viewer {
				obligation, e := n.VenomTurnObligation()
				risky = risky || (e == nil && obligation == "revision-required")
			}
			if risky {
				revision[key(c)] = true
				d.ImmediateRevisionCandidates++
				r.Reasons = append(r.Reasons, "本次已知结算会立即要求毒液修订；保留合法选择，优先无需修订的替代项")
			}
		}
		d.Scored++
		a.Recommendations = append(a.Recommendations, r)
	}

	if policy.DeterministicTieBreak {
		sort.SliceStable(a.Recommendations, func(i, j int) bool {
			if a.Recommendations[i].Score != a.Recommendations[j].Score {
				return a.Recommendations[i].Score > a.Recommendations[j].Score
			}
			return key(a.Recommendations[i].Command) < key(a.Recommendations[j].Command)
		})
	} else {
		sort.SliceStable(a.Recommendations, func(i, j int) bool { return a.Recommendations[i].Score > a.Recommendations[j].Score })
	}

	strategyProtectSponsorFourBefore(m, viewer, a.Recommendations)
	if len(revision) > 0 {
		sort.SliceStable(a.Recommendations, func(i, j int) bool {
			return !revision[key(a.Recommendations[i].Command)] && revision[key(a.Recommendations[j].Command)]
		})
	}
	if len(a.Recommendations) == 0 {
		return a, d, fmt.Errorf("no verified visible strategy candidate (phase=%s, proposals=%d)", m.Phase, d.Generated)
	}
	if len(a.Recommendations) > limit {
		a.Recommendations = a.Recommendations[:limit]
	}
	return a, d, nil
}
