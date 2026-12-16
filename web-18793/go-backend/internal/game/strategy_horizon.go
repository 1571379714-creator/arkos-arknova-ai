package game

import (
	"fmt"
	"math"
)

// A per-decision cache, never shared across games or successive observations.
// The probes retain public competition and our known hand, money and housing.
// They do not add future income, invent draws or revive spent workers.
type strategyHorizon struct {
	m      *State
	v      View
	who    int
	policy StrategyPolicy
	probes map[strategyProbeKey]strategyProbe
}
type strategyProbeKey struct {
	kind     string
	slot     int
	upgraded bool
}
type strategyProbe struct {
	value   float64
	command Command
	legal   bool
}

func newStrategyHorizon(m *State, v View, who int, policy StrategyPolicy) *strategyHorizon {
	return &strategyHorizon{m, v, who, policy, map[strategyProbeKey]strategyProbe{}}
}

func strategyFutureRoot(s *State, who int) *State {
	copyState := *s
	copyState.Resolution, copyState.ResolutionStack, copyState.Pending = nil, nil, nil
	copyState.InBreak, copyState.AwaitingConfirmation = false, false
	copyState.Active, copyState.Phase = who, "playing"
	copyState.Messages = nil
	return Clone(&copyState)
}

func (h *strategyHorizon) probe(kind string, slot int, upgraded bool) strategyProbe {
	key := strategyProbeKey{kind, slot, upgraded}
	if value, ok := h.probes[key]; ok {
		return value
	}
	s := strategyFutureRoot(h.m, h.who)
	p := &s.Players[h.who]
	if moveAction(p, kind, slot) != nil {
		return strategyProbe{}
	}
	for i := range p.Actions {
		if p.Actions[i].Kind == kind {
			p.Actions[i].Upgraded = upgraded
		}
	}
	best := strategyProbe{}
	leafPolicy := h.policy
	// The root already values visible build→animal→project plans. Do not
	// nest that same planning calculation inside every future action probe.
	leafPolicy.Planning = 0
	for _, base := range strategyWindowHorizonCommands(s, h.v, p, kind, h.policy) {
		lo, hi := base.Boost, base.Boost
		if h.policy.ActionExecutionWindows && !(kind == "animals" && len(base.Cards) == 0 && base.Mode == "") {
			lo = 0
			hi = min(5, p.X)
			if base.Boost > lo {
				lo = base.Boost
			}
		}
		for boost := lo; boost <= hi; boost++ {
			c := base
			c.Boost = boost
			c.Kind, c.Action, c.Player, c.ConfirmTurn = "action", kind, h.who, true
			r, err := strategyHorizonLeaf(s, h.v, c, leafPolicy)
			if err == nil && (!best.legal || r.Score > best.value) {
				best = strategyProbe{r.Score, c, true}
			}
		}
	}
	h.probes[key] = best
	return best
}

// Bounded ordinary intents. No X spending: the purpose is to measure an
// actual strength threshold unlocked by sliding or the printed upgraded face.
// Placements keep one deterministic representative per building family; the
// real root decision still evaluates its complete placement candidates.
func strategyHorizonCommands(s *State, p *Player, kind string) []Command {
	var out []Command
	switch kind {
	case "animals":
		out = strategyAnimals(s, p)
	case "sponsors":
		out = append(strategySponsors(s, p), Command{Mode: "money"})
	case "association":
		out = strategyAssociationCommands(s, p)
		if actionVariant(p, kind) == 4 {
			out = append(out, Command{Mode: "determination"})
		}
	case "cards":
		out = []Command{{}, {Mode: "draw"}}
		for slot, id := range s.Display {
			if id != "" {
				out = append(out, Command{Mode: "snap", Slots: []int{slot}})
			}
		}
	case "build":
		seen := map[string]bool{}
		for _, b := range strategyBuildings(s, p, false, nil) {
			if !seen[b.Kind] {
				out = append(out, Command{Buildings: []Building{b}})
				seen[b.Kind] = true
			}
		}
	}
	return out
}

func (h *strategyHorizon) evaluate(c Command) (StrategyRecommendation, error) {
	r, err := strategyEvaluateImmediate(h.m, h.v, c, h.policy)
	if err != nil || h.m.FinalTriggered || h.m.Phase != "playing" || h.policy == BaselineStrategyPolicy() {
		return r, err
	}
	upgrade := c.Kind == "choice" && c.Choice == "upgrade"
	ordinary := c.Kind == "action" && h.m.Resolution == nil && len(h.m.Pending) == 0
	if !upgrade && !ordinary {
		return r, nil
	}
	tempo := strategyTempo(h.m, &h.m.Players[h.who])
	if tempo >= 1 {
		return r, nil
	}
	n, err := Apply(h.m, c)
	if err != nil || n.FinalTriggered || n.Phase != "playing" {
		return r, err
	}
	n = strategySettleKnownGains(n, c.Player)
	if n.FinalTriggered {
		return r, nil
	}
	for _, p := range n.Players {
		if p.Appeal >= ConservationThreshold(p.Conservation) {
			return r, nil
		}
	}
	if upgrade {
		gain := 0.0
		slots := []int{2, 4, 5}
		if h.policy.UpgradeAllSlots {
			slots = []int{1, 2, 3, 4, 5}
		}
		for _, slot := range slots {
			before, after := h.probe(c.Target, slot, false), h.probe(c.Target, slot, true)
			gain += max(0, after.value) - max(0, before.value)
		}
		// Replace the generic fixed bonus with a smaller residual option value
		// and the measured improvement at three possible future positions.
		// Average those alternatives; don't promise repeated plays of one card.
		fixed := 4.8
		if c.Target == "association" {
			fixed += 1.8
		}
		investment := (1 - .65*tempo) * h.policy.Development
		residual := strategyUpgradeResidual(&h.m.Players[h.who], h.policy)
		bonus := (2.4*residual-fixed*residual)*investment + (1-tempo)*h.policy.Development*gain/3
		r.Score = math.Round((r.Score+bonus)*100) / 100
		r.Reasons = append(r.Reasons, fmt.Sprintf("升级比较强度2/4/5的可见合法机会；后续收益估计%+.2f，临近终局递减", gain/3))
	} else if c.Kind == "action" && h.m.Resolution == nil && len(h.m.Pending) == 0 {
		bonus, kind := h.slidingOpportunity(c, n)
		if bonus > .01 {
			r.Score = math.Round((r.Score+.45*(1-tempo)*h.policy.Continuation*min(8.0, bonus))*100) / 100
			r.Reasons = append(r.Reasons, "推动"+trainingLabel(kind)+"后出现更好的可见合法机会；已复核本行动支出后的钱币、手牌与空位")
		}
	}
	return r, nil
}

func (h *strategyHorizon) slidingOpportunity(c Command, after *State) (float64, string) {
	if r := after.Resolution; r != nil && r.Action == c.Action && r.Played == 0 && contains([]string{"animals", "sponsors", "association"}, c.Action) && c.Mode != "x" {
		// An unopened admission/task may still spend our money or housing.
		// Its same-action lookahead is already valued; don't reuse that budget.
		return 0, ""
	}
	old := &h.m.Players[h.who]
	// completeActionCard is the authoritative physical slide. The probe
	// forecasts only that mandatory movement, not the unfinished effects.
	future := strategyFutureRoot(after, h.who)
	if err := future.completeActionCard(&Resolution{Player: h.who, Action: c.Action}); err != nil {
		return 0, ""
	}
	p := &future.Players[h.who]
	best, bestKind := 0.0, ""
	for _, a := range old.Actions {
		if a.Kind == c.Action {
			continue
		}
		beforePower, _ := action(old, a.Kind)
		afterPower, up := action(p, a.Kind)
		if afterPower <= beforePower {
			continue
		}
		before := h.probe(a.Kind, beforePower, up)
		next := h.probe(a.Kind, afterPower, up)
		if !next.legal || next.value <= max(0, before.value) {
			continue
		}
		// Recheck the selected visible plans on the actual post-payment state.
		// This prevents counting the same money/housing/card twice. It is still
		// an estimate: an opponent may take a public card or project first.
		newValue := h.recheck(future, next)
		prior := strategyFutureRoot(future, h.who)
		_ = moveAction(&prior.Players[h.who], a.Kind, beforePower)
		oldValue := max(h.recheck(prior, before), h.recheck(prior, next))
		if delta := newValue - oldValue; delta > best {
			best, bestKind = delta, a.Kind
		}
	}
	return best, bestKind
}

func (h *strategyHorizon) recheck(s *State, probe strategyProbe) float64 {
	if !probe.legal {
		return 0
	}
	leafPolicy := h.policy
	leafPolicy.Planning = 0
	r, err := strategyHorizonLeaf(s, h.v, probe.command, leafPolicy)
	if err != nil {
		return 0
	}
	return max(0, r.Score)
}

func strategyHorizonLeaf(s *State, v View, c Command, policy StrategyPolicy) (StrategyRecommendation, error) {
	r, err := strategyEvaluateImmediate(s, v, c, policy)
	if err != nil {
		return r, err
	}
	strength, _ := action(&s.Players[c.Player], c.Action)
	// Higher printed numbers are not by themselves a future payoff.
	r.Score -= .15 * float64(strength)
	if c.Action != "cards" {
		return r, nil
	}
	n, err := Apply(s, c)
	if err != nil {
		return r, err
	}
	for _, pending := range n.Pending {
		if pending.Player == c.Player && pending.Kind == "discard" {
			// I-face draw counts cannot retain their mandatory discard as an
			// extra future card. No identity is assigned to a blind draw.
			r.Score -= .65 * float64(pending.Count) * policy.Hand
		}
	}
	if resolution := n.Resolution; resolution != nil && resolution.Input != nil && resolution.Input.Kind == "cardsDraw" && len(n.Players[c.Player].Hand) == len(s.Players[c.Player].Hand) {
		// Replace the generic unopened-draw guess with the reducer's actual
		// net card count; public acquisition quality is probed via snap intents.
		net := min(resolution.Remaining, len(n.Deck)+len(n.Discard)) - resolution.CardsDiscard
		r.Score += (.65*float64(net) - 1.4) * policy.Hand
	}
	return r, nil
}
