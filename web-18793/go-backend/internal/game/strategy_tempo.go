package game

import "sort"

func strategyProjectReadiness(s *State, p *Player, project Project) float64 {
	d, err := s.definition(project.ID)
	if err != nil || d.Project.Condition.Type == "release_animal" {
		return 0
	}
	metric, err := s.metric(p.ID, d.Project.Condition)
	if err != nil {
		return 0
	}
	best := 0.0
	for tier, slot := range d.Project.Slots {
		if tier < len(project.Occupied) && project.Occupied[tier] >= 0 {
			continue
		}
		required := max(d.Project.Condition.Minimum, slot.Condition.Minimum)
		if required <= 0 {
			continue
		}
		ratio := min(1.0, float64(metric)/float64(required))
		best = max(best, min(4.0, float64(slot.Reward.Conservation)*.9)*ratio*ratio)
	}
	return best
}

// Bounded same-action lookahead. Never follows a blind draw, an ability choice,
// a track reward or another player's decision. It ranks the current command;
// subsequent choices are still made against the actual authoritative state.
func strategySameActionOpportunity(s *State, v View, who, depth int) float64 {
	return strategySameActionOpportunityWithPolicy(s, v, who, depth, BaselineStrategyPolicy())
}

func strategySameActionOpportunityWithPolicy(s *State, v View, who, depth int, policy StrategyPolicy) float64 {
	if depth <= 0 || s.Resolution == nil || s.Resolution.Player != who || len(s.Pending) == 0 || s.Pending[0].Player != who {
		return 0
	}
	r := s.Resolution
	p := &s.Players[who]
	var candidates []Command
	switch s.Pending[0].Kind {
	case "animalNext":
		candidates = strategyAnimals(s, p)
	case "sponsorNext":
		candidates = strategySponsors(s, p)
	case "associationNext":
		candidates = strategyAssociationCommands(s, p)
		candidates = append(candidates, Command{Choice: "donate"})
	case "effectInput":
		if r.Input == nil || r.Input.Kind != "animalReputation" {
			return 0
		}
		// Skipping the optional reputation exposes the actual legal animal
		// window without pretending that an unknown milestone is already earned.
		candidates = []Command{{Choice: "skip"}}
	default:
		return 0
	}
	best := 0.0
	var bestNext *State
	type branch struct {
		value float64
		next  *State
	}
	var alternatives []branch
	for _, c := range candidates {
		visible := true
		for _, id := range c.Cards {
			if !contains(v.Players[who].Hand, id) && !contains(v.Display, id) && !contains(v.Revealed, id) && !(v.Resolution != nil && v.Resolution.Input != nil && contains(v.Resolution.Input.Cards, id)) {
				visible = false
			}
		}
		if !visible {
			continue
		}
		c.Kind, c.Player, c.ConfirmTurn = "choice", who, true
		n, err := Apply(s, c)
		if err != nil {
			continue
		}
		n = strategySettleKnownGains(n, who)
		gain, err := strategyEvaluateTransitionWithPolicy(s, v, c, n, policy)
		if err != nil {
			continue
		}
		// At most one further admission/task; no exponential full-turn search.
		value := gain.Score
		if s.Pending[0].Kind == "effectInput" {
			value += strategySameActionOpportunityWithPolicy(n, v, who, depth-1, policy)
		}
		if value > best {
			best, bestNext = value, n
		}
		if policy.ContinuationAlternatives {
			alternatives = append(alternatives, branch{value, n})
		}
	}
	if policy.KnownContinuationTail && depth > 1 && s.Pending[0].Kind != "effectInput" && !s.FinalTriggered {
		if policy.ContinuationAlternatives {
			sort.SliceStable(alternatives, func(i, j int) bool { return alternatives[i].value > alternatives[j].value })
			combined := best
			for i, b := range alternatives {
				if i == 3 {
					break
				}
				if b.next.FinalTriggered || b.next.Turn != s.Turn || b.next.Resolution == nil || b.next.Resolution.Action != r.Action || b.next.Resolution.Player != who {
					continue
				}
				combined = max(combined, b.value+.85*policy.Continuation*strategySameActionOpportunityWithPolicy(b.next, v, who, depth-1, policy))
			}
			return combined
		}
		if bestNext != nil && !bestNext.FinalTriggered && bestNext.Turn == s.Turn && bestNext.Resolution != nil && bestNext.Resolution.Action == r.Action && bestNext.Resolution.Player == who {
			best += .85 * policy.Continuation * strategySameActionOpportunityWithPolicy(bestNext, v, who, depth-1, policy)
		}
	}
	return best
}
