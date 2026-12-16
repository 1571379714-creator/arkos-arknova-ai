package game

// strategyDecisionPolicy dynamically discounts long-term investments as the game
// progresses into the endgame, without altering rules or turn counters.
func strategyDecisionPolicy(s *State, who int, p StrategyPolicy) StrategyPolicy {
	if !p.PhaseInvestmentSchedule || s == nil || who < 0 || who >= len(s.Players) {
		return p
	}
	q := &s.Players[who]
	fadeRange := p.InvestmentFadeEnd - p.InvestmentFadeStart
	if fadeRange <= 0 {
		fadeRange = 33
	}
	urgency := min(1.0, max(0.0, (float64(q.TurnsTaken)-p.InvestmentFadeStart)/fadeRange))
	urgency = max(urgency, strategyTempo(s, q))
	decay := urgency * urgency
	bound := func(v float64) float64 { return min(4.0, max(.1, v)) }
	p.Development = bound(p.Development * (1 - .75*decay))
	p.Reputation = bound(p.Reputation * (1 - .75*decay))
	p.Income = bound(p.Income * (1 - .9*decay))
	p.Sponsor = bound(p.Sponsor * (1 - .75*decay))
	p.Hand = bound(p.Hand * (1 - .5*decay))
	p.Progress = bound(p.Progress * (1 + .5*urgency))
	return p
}

func strategyUpgradeLimit(p *Player) int {
	if p != nil && p.MapID == "11" {
		return 5
	}
	return 4
}

func strategyUpgradeResidual(p *Player, policy StrategyPolicy) float64 {
	factor := 1.0
	if policy.SeparateUpgradeValue {
		factor = policy.UpgradeResidualFactor
		if factor <= 0 {
			factor = 0.35
		}
	}
	if policy.Map11DevelopmentAware && p != nil {
		limit := strategyUpgradeLimit(p)
		upgradedCount := 0
		for _, a := range p.Actions {
			if a.Upgraded {
				upgradedCount++
			}
		}
		if upgradedCount >= limit {
			return 0.0
		}
	}
	return factor
}
