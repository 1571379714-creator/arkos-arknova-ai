package game

import (
	"fmt"
)

func strategyWindowCandidates(s *State, v View, who int, policy StrategyPolicy) []Command {
	commands := strategyCandidates(s, who)
	if !policy.ActionExecutionWindows || s.Resolution != nil || len(s.Pending) > 0 || s.AwaitingConfirmation {
		return commands
	}
	p := &s.Players[who]
	if c := strategyKnownAnimalOpening(s, v, p, policy); c != nil {
		alreadyPresent := false
		for _, old := range commands {
			if old.Kind == "action" && old.Action == "animals" && old.Mode == "" && len(old.Cards) == 0 && old.Boost == c.Boost {
				alreadyPresent = true
				break
			}
		}
		if !alreadyPresent {
			commands = append(commands, *c)
		}
	}
	return commands
}

func strategyWindowHorizonCommands(s *State, v View, p *Player, kind string, policy StrategyPolicy) []Command {
	if !policy.ActionExecutionWindows {
		return strategyHorizonCommands(s, p, kind)
	}
	var out []Command
	if kind == "build" {
		seen := map[string]bool{}
		for _, b := range strategyBuildings(s, p, false, nil) {
			key := fmt.Sprintf("%s:%d", b.Kind, len(b.Cells))
			if !seen[key] {
				out = append(out, Command{Buildings: []Building{b}})
				seen[key] = true
			}
		}
	} else if kind == "association" {
		out = strategyHorizonCommands(s, p, kind)
		// If current association power is below 5, but owned X can reach 5 and player has an available worker,
		// project candidates must be generated with appropriate Boost so horizon probe does not miss them.
		power, _ := action(p, "association")
		if power < 5 && p.Available > 0 && power+min(5, p.X) >= 5 {
			neededBoost := 5 - power
			tempState := Clone(s)
			tempPlayer := &tempState.Players[p.ID]
			_ = moveAction(tempPlayer, "association", 5)
			for _, c := range strategyAssociationCommands(tempState, tempPlayer) {
				if len(c.Tasks) > 0 && c.Tasks[0].Kind == "project" {
					c.Boost = neededBoost
					out = append(out, c)
				}
			}
		}
	} else {
		out = strategyHorizonCommands(s, p, kind)
	}

	if kind == "animals" {
		if c := strategyKnownAnimalOpening(s, v, p, policy); c != nil {
			out = append(out, *c)
		}
	}
	return out
}

// The real II strength-five action must open its optional reputation window
// before an animal can be submitted. A minimum owned-X boost may reach it.
func strategyKnownAnimalOpening(s *State, v View, p *Player, policy StrategyPolicy) *Command {
	power, up, _ := s.startingActionCard(p, "animals")
	boost := max(0, 5-power)
	if !up || boost > min(5, p.X) {
		return nil
	}
	c := Command{Kind: "action", Player: p.ID, Action: "animals", Boost: boost, ConfirmTurn: true}
	n, e := Apply(s, c)
	if e != nil {
		return nil
	}
	_, ok := strategyAnimalPrefixValue(n, v, p.ID, 2, policy, 4, new(int))
	if !ok {
		return nil
	}
	return &c
}

func strategyAnimalPrefixStage(s *State, who int) bool {
	if s == nil || s.Resolution == nil || s.Resolution.Action != "animals" || s.Resolution.Player != who || s.Resolution.Played != 0 || len(s.Pending) == 0 || s.Pending[0].Player != who {
		return false
	}
	switch s.Pending[0].Kind {
	case "effectInput":
		return s.Resolution.Input != nil && s.Resolution.Input.Kind == "animalReputation"
	case "upgrade", "milestone", "reputationBonus":
		return true
	}
	return false
}

func strategyVisibleAnimalCommand(v View, who int, c Command) bool {
	if who < 0 || who >= len(v.Players) || len(c.Cards) == 0 {
		return false
	}
	for _, id := range c.Cards {
		if !contains(v.Players[who].Hand, id) && !contains(v.Display, id) && !contains(v.Revealed, id) {
			return false
		}
	}
	return true
}

func strategyAnimalPrefixValue(s *State, v View, who, depth int, policy StrategyPolicy, budget int, nodes *int) (float64, bool) {
	if s == nil || depth <= 0 || who < 0 || who >= len(s.Players) || s.Resolution == nil || s.Resolution.Action != "animals" || s.Resolution.Player != who || len(s.Pending) == 0 || s.Pending[0].Player != who || *nodes >= 48 {
		return 0, false
	}
	(*nodes)++
	if s.Pending[0].Kind == "animalNext" {
		legal := false
		for _, c := range strategyAnimals(s, &s.Players[who]) {
			if !strategyVisibleAnimalCommand(v, who, c) {
				continue
			}
			c.Kind, c.Player, c.ConfirmTurn = "choice", who, true
			if _, e := Apply(s, c); e == nil {
				legal = true
				break
			}
		}
		if !legal {
			return 0, false
		}
		return strategySameActionOpportunityWithPolicy(s, v, who, depth, policy), true
	}
	if budget <= 0 || !strategyAnimalPrefixStage(s, who) {
		return 0, false
	}
	var choices []Command
	switch s.Pending[0].Kind {
	case "effectInput":
		choices = []Command{{Choice: "gain"}, {Choice: "skip"}}
	case "upgrade", "milestone":
		for _, c := range strategyCandidates(s, who) {
			if c.Choice == "upgrade" || c.Choice == "worker" {
				choices = append(choices, c)
			}
		}
	case "reputationBonus":
		choices = []Command{{Choice: "money"}, {Choice: "appeal"}}
	}
	best := 0.0
	found := false
	for _, c := range choices {
		c.Kind, c.Player, c.ConfirmTurn = "choice", who, true
		n, e := Apply(s, c)
		if e != nil {
			continue
		}
		n = strategySettleKnownGains(n, who)
		tail, ok := strategyAnimalPrefixValue(n, v, who, depth, policy, budget-1, nodes)
		if !ok {
			continue
		}
		r, e := strategyEvaluateTransitionWithPolicy(s, v, c, n, policy)
		if e != nil {
			continue
		}
		if !found || r.Score+tail > best {
			best = r.Score + tail
			found = true
		}
	}
	return best, found
}
