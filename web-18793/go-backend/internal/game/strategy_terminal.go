package game

import (
	"fmt"
	"math"
	"sort"
)

// strategyFinalValue projects only final rewards visible to this player. It
// evaluates all ordinary rewards before delayed comparative sponsor scoring,
// exactly as finish does, without asking opponents to reveal their objectives.
// Money, hand cards and income matter only through an actual scoring source.
func strategyFinalValue(s *State, p *Player, known map[string]bool) float64 {
	if s == nil || p == nil || p.ID < 0 || p.ID >= len(s.Players) {
		return 0
	}
	if s.Phase == "ended" {
		return float64(BGAScore(p.Appeal, p.Conservation))
	}
	discard := !s.ObjectivesChosen && len(p.Objectives) > 1
	for _, pending := range s.Pending {
		if pending.Player == p.ID && pending.Kind == "objective" {
			discard = true
			break
		}
	}
	if discard && len(p.Objectives) > 1 {
		best := math.Inf(-1)
		for _, id := range p.Objectives {
			best = max(best, strategyProjectedFinalValue(s, p, known, id))
		}
		return best
	}
	return strategyProjectedFinalValue(s, p, known, "")
}

func strategyProjectedFinalValue(s *State, p *Player, known map[string]bool, discard string) float64 {
	// Final-card and ordinary sponsor evaluators are read-only. Delayed scoring
	// changes only scalar player tracks, logs and ScoreDetails, so copying those
	// containers avoids cloning the deck, geometry and every effect queue on each
	// midgame transition while still keeping the caller's state untouched.
	copyState := *s
	copyState.Players = append([]Player{}, s.Players...)
	copyState.Messages = nil
	copyState.ScoreDetails = nil
	n := &copyState
	n.Players[p.ID] = *p
	details := []FinalResult{}
	for who := range n.Players {
		q := &n.Players[who]
		// An opponent's private objective never contributes to this estimate.
		if who == p.ID {
			for _, id := range q.Objectives {
				if id == discard || !known[id] {
					continue
				}
				if result, err := n.EvaluateFinalCard(who, id); err == nil {
					details = append(details, result)
				}
			}
		}
		for _, id := range q.Played {
			definition, err := n.definition(id)
			if err != nil || definition.Kind != "sponsor" {
				continue
			}
			if result, err := n.EvaluateSponsor(who, id); err == nil {
				details = append(details, result)
			}
		}
	}
	for _, result := range details {
		q := &n.Players[result.Player]
		q.Appeal = min(113, q.Appeal+result.Appeal)
		q.Conservation = min(41, q.Conservation+result.Conservation)
	}
	// Supported sponsors share the reducer's simultaneous delayed evaluation.
	// Unsupported definitions keep the already verified ordinary projection.
	_ = n.delayedSponsorScoring()
	q := &n.Players[p.ID]
	return float64(BGAScore(q.Appeal, q.Conservation))
}

const strategyTerminalBudget = 192
const strategyTerminalDepth = 24
const strategyTerminalBeam = 4

type strategyTerminalNode struct {
	s        *State
	value    float64
	boundary bool
}

// strategyEvaluateTerminal completes only the player's remaining actual turn.
// Every explored choice goes through Apply; an unknown category-sensitive
// effect or another player's choice is a boundary, never a fictional move.
func strategyEvaluateTerminal(m *State, v View, c Command, policy StrategyPolicy) (StrategyRecommendation, error) {
	if _, err := Apply(m, c); err != nil {
		return StrategyRecommendation{}, err
	}
	canonical := c
	canonical.ConfirmTurn = true
	known := strategyKnown(m, v, c.Player)
	pl := strategyPlanner{who: c.Player, known: known}
	start := strategyFinalValue(m, &m.Players[c.Player], known)
	value, complete := start, false
	if !strategyTerminalUncertain(&pl, m, canonical) {
		n, err := Apply(m, canonical)
		if err != nil {
			return StrategyRecommendation{}, err
		}
		n = strategySettleKnownGains(n, c.Player)
		value, complete = strategyTerminalBest(n, c.Player, m.Turn, known)
	}
	reasons := []string{fmt.Sprintf("最后回合按可见的实际终局计分估值：最终分数变化约 %+.1f", value-start)}
	if !complete {
		reasons = append(reasons, "后续未知牌、其他玩家选择或搜索上限未作收益假设")
	}
	return StrategyRecommendation{Command: c, Label: strategyLabel(m, c), Score: math.Round((value-start)*policy.Progress*100) / 100, Reasons: reasons}, nil
}

func strategyTerminalUncertain(pl *strategyPlanner, s *State, c Command) bool {
	if pl.uncertainCommand(s, c) {
		return true
	}
	// Legacy hunter choices classify freshly drawn cards inside Apply, before
	// the search could remove stand-ins from the exposed selection.
	return len(s.Pending) > 0 && s.Pending[0].Kind == "hunter" && c.Choice == "resolve" && len(s.Deck)+len(s.Discard) > 0
}

func strategyTerminalBest(initial *State, who, turn int, known map[string]bool) (float64, bool) {
	value := func(s *State) float64 { return strategyFinalValue(s, &s.Players[who], known) }
	beam := []strategyTerminalNode{{s: initial, value: value(initial)}}
	budget := strategyTerminalBudget
	pl := strategyPlanner{who: who, known: known}
	best, partial := math.Inf(-1), math.Inf(-1)
	for depth := 0; depth < strategyTerminalDepth && len(beam) > 0; depth++ {
		next := []strategyTerminalNode{}
		for _, node := range beam {
			s := node.s
			if s.Phase == "ended" || s.Phase == "exerciseComplete" || (s.Resolution == nil && !s.AwaitingConfirmation && (DecisionPlayer(s) != who || s.Turn > turn && len(s.Pending) == 0)) {
				best = max(best, node.value)
				continue
			}
			if node.boundary || DecisionPlayer(s) != who || budget <= 0 {
				partial = max(partial, node.value)
				continue
			}
			// Enumerate from the visible set, while keeping unknown cards in the
			// authoritative model for legal discard counts. They may be discarded,
			// but cannot be played, snapped, or used for their imagined tags.
			public := *s
			public.Players = append([]Player{}, s.Players...)
			if !(len(s.Pending) > 0 && contains([]string{"keep", "discard"}, s.Pending[0].Kind)) {
				public.Players[who].Hand = nil
				for _, id := range s.Players[who].Hand {
					if known[id] {
						public.Players[who].Hand = append(public.Players[who].Hand, id)
					}
				}
			}
			public.Display = append([]string{}, s.Display...)
			for slot, id := range public.Display {
				if !known[id] {
					public.Display[slot] = ""
				}
			}
			public.Revealed = nil
			for _, id := range s.Revealed {
				if known[id] {
					public.Revealed = append(public.Revealed, id)
				}
			}
			branchesBefore := len(next)
			for _, command := range strategyCandidates(&public, who) {
				if budget <= 0 {
					break
				}
				budget--
				if strategyTerminalUncertain(&pl, s, command) {
					next = append(next, strategyTerminalNode{s: s, value: node.value, boundary: true})
					continue
				}
				n, err := Apply(s, command)
				if err != nil {
					continue
				}
				n = strategySettleKnownGains(n, who)
				next = append(next, strategyTerminalNode{s: n, value: value(n)})
			}
			if len(next) == branchesBefore {
				partial = max(partial, node.value)
			}
		}
		sort.SliceStable(next, func(i, j int) bool { return next[i].value > next[j].value })
		if len(next) > strategyTerminalBeam {
			next = next[:strategyTerminalBeam]
		}
		beam = next
	}
	for _, node := range beam {
		partial = max(partial, node.value)
	}
	if !math.IsInf(best, -1) && best >= partial {
		return best, true
	}
	if !math.IsInf(partial, -1) {
		return partial, false
	}
	return value(initial), false
}
