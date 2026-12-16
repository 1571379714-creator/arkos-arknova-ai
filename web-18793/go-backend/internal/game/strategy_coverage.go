package game

import "math"

type strategyCoverageGoal struct {
	cells             []Hex
	immediate, income float64
}

// Read the actual map programs. In particular Drawing Board has regional
// rewards and no full-map appeal reward. Legacy synthetic boards have none.
func strategyCoverageGoals(p *Player) []strategyCoverageGoal {
	if p.MapID == "" {
		return nil
	}
	d := mapFor(p)
	goals := []strategyCoverageGoal{}
	if value := strategyCoverageRewardValue(d.FullCoverage.Effects); value > 0 {
		goal := strategyCoverageGoal{immediate: value}
		for _, cell := range boardReadOnly(p) {
			if cell.Terrain == "land" {
				goal.cells = append(goal.cells, cell.Hex)
			}
		}
		goals = append(goals, goal)
	}
	for _, region := range specialFor(p).Regions {
		goal := strategyCoverageGoal{immediate: strategyCoverageRewardValue(region.Immediate), income: strategyCoverageRewardValue(region.Income)}
		for _, h := range region.Cells {
			goal.cells = append(goal.cells, Hex{h[0], h[1]})
		}
		if goal.immediate+goal.income > 0 {
			goals = append(goals, goal)
		}
	}
	return goals
}

func strategyCoverageRewardValue(effects []MapEffect) float64 {
	value := 0.0
	for _, effect := range effects {
		if effect.Op == "gain" {
			value += float64(effect.Count) * map[string]float64{"appeal": 1, "conservation": 3.2, "money": .45, "reputation": 1.4, "x_tokens": 1.2}[effect.Resource]
		} else if effect.Op == "hunter" {
			// An average opportunity to obtain one animal, never the value of
			// any hidden deck card or four cards supposedly entering the hand.
			value += .8
		}
	}
	return value
}

func strategyCoverageOccupied(p *Player) map[Hex]bool {
	occupied := map[Hex]bool{}
	for _, building := range p.Enclosures {
		for _, cell := range building.Cells {
			occupied[cell] = true
		}
	}
	return occupied
}

func strategyCoverageMissing(goal strategyCoverageGoal, occupied map[Hex]bool) int {
	missing := 0
	for _, cell := range goal.cells {
		if !occupied[cell] {
			missing++
		}
	}
	return missing
}

func strategyCoverageCloseness(missing int) float64 {
	if missing >= 10 {
		return 0
	}
	return math.Pow(float64(10-missing)/10, 2)
}

// Only nearby, specified rewards have planning value. Actual immediate
// rewards replace this potential on completion; regional break income stays
// valuable while that region remains covered. There is no per-cell payout.
func strategyCoveragePotential(s *State, p *Player) float64 {
	occupied := strategyCoverageOccupied(p)
	value := 0.0
	for _, goal := range strategyCoverageGoals(p) {
		missing := strategyCoverageMissing(goal, occupied)
		if missing == 0 {
			value += .65 * goal.income
		} else {
			value += (.45*goal.immediate + .65*goal.income) * strategyCoverageCloseness(missing)
		}
	}
	return min(5.0, value) * (1 - .65*strategyTempo(s, p))
}

func strategyCoveragePlacementValue(goals []strategyCoverageGoal, occupied map[Hex]bool, cells []Hex) float64 {
	value := 0.0
	for _, goal := range goals {
		before := strategyCoverageMissing(goal, occupied)
		after := before
		for _, cell := range cells {
			if !occupied[cell] && contains(goal.cells, cell) {
				after--
			}
		}
		value += (goal.immediate + .65*goal.income) * (strategyCoverageCloseness(after) - strategyCoverageCloseness(before))
	}
	return value
}

// Tiny disconnected remnants require extra small buildings, even when they
// remain legally reachable. Prefer fewer of those pockets and shorter exposed
// boundaries, rather than pretending a fully surrounded gap is unbuildable.
func strategyCoveragePackingCost(board []Cell, occupied map[Hex]bool, cells []Hex) float64 {
	remaining := map[Hex]bool{}
	for _, cell := range board {
		if cell.Terrain == "land" && !occupied[cell.Hex] && !contains(cells, cell.Hex) {
			remaining[cell.Hex] = true
		}
	}
	boundary := 0
	for cell := range remaining {
		for _, direction := range directions {
			if !remaining[Hex{cell.Q + direction.Q, cell.R + direction.R}] {
				boundary++
			}
		}
	}
	seen := map[Hex]bool{}
	cost := float64(boundary) * .02
	for cell := range remaining {
		if seen[cell] {
			continue
		}
		queue := []Hex{cell}
		seen[cell] = true
		for i := 0; i < len(queue); i++ {
			for _, direction := range directions {
				next := Hex{queue[i].Q + direction.Q, queue[i].R + direction.R}
				if remaining[next] && !seen[next] {
					seen[next] = true
					queue = append(queue, next)
				}
			}
		}
		if len(queue) < 3 {
			cost += float64(3 - len(queue))
		}
	}
	return cost
}
