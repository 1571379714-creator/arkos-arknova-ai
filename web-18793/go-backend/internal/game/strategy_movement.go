package game

import "strings"

// Free action movement is useful only if it improves a visible next action.
// Probe ordinary legal commands, not card identities beyond the visible view.
// This is a single-step estimate, with no speculative draws or recursive turns.
func strategyMovementOpportunity(m *State, v View, c Command, n *State, policy StrategyPolicy) float64 {
	if m.FinalTriggered || n.FinalTriggered {
		return 0
	}
	if c.Kind != "choice" || m.Resolution == nil || m.Resolution.Input == nil {
		return 0
	}
	kind := m.Resolution.Input.Kind
	if kind != "clever" && kind != "marineCleverMove" && kind != "marineClever" && !strings.HasPrefix(kind, "boost_") {
		return 0
	}
	changed := false
	for i, a := range m.Players[c.Player].Actions {
		if a.Kind != n.Players[c.Player].Actions[i].Kind {
			changed = true
			break
		}
	}
	if !changed {
		return 0
	}
	before := Clone(m)
	before.Resolution = nil
	before.Pending = nil
	before.AwaitingConfirmation = false
	before.InBreak = false
	before.Phase = "playing"
	before.Active = c.Player
	after := Clone(before)
	copy(after.Players[c.Player].Actions, n.Players[c.Player].Actions)
	return .7 * policy.Continuation * (strategyNextVisibleValue(after, v, c.Player, policy) - strategyNextVisibleValue(before, v, c.Player, policy))
}

func strategyNextVisibleValue(s *State, v View, who int, policy StrategyPolicy) float64 {
	best := 0.0
	builds := 0
	for _, c := range strategyRoot(s, &s.Players[who]) {
		if c.Boost != 0 {
			continue
		}
		// Building placement is the largest branch. This preview compares the same
		// deterministic prefix on both sides, while real decisions keep all intents.
		if c.Action == "build" {
			builds++
			if builds > 12 {
				continue
			}
		}
		c.Kind, c.Player, c.ConfirmTurn = "action", who, true
		next, err := Apply(s, c)
		if err != nil {
			continue
		}
		next = strategySettleKnownGains(next, who)
		r, err := strategyEvaluateTransitionWithPolicy(s, v, c, next, policy)
		if err == nil {
			best = max(best, r.Score)
		}
	}
	return best
}
