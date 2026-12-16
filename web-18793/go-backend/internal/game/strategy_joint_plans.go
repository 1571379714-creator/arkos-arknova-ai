package game

// Exact selection among the existing, finite visible options, not an exact
// game plan. Both options use current cash, distinct animals/housing and
// nonduplicated project gains. No refreshed workers, income or draws appear.
// The source planner still uses conservative, bounded future construction.
func strategyJointPlanSelection(plans []strategyVisiblePlan, budget, limit int) (float64, []string) {
	best := 0.0
	var reasons []string
	compatible := func(a, b strategyVisiblePlan) bool {
		if a.animal == b.animal || a.cost+b.cost > budget || a.project != "" && a.project == b.project {
			return false
		}
		for _, x := range strategyPlanHousingResources(a.housing) {
			for _, y := range strategyPlanHousingResources(b.housing) {
				if x == y {
					return false
				}
			}
		}
		return true
	}
	for i, a := range plans {
		if limit < 1 || a.cost > budget {
			continue
		}
		if a.value > best {
			best = a.value
			reasons = []string{a.reason}
		}
		if limit < 2 {
			continue
		}
		for _, b := range plans[i+1:] {
			if compatible(a, b) && a.value+b.value > best {
				best = a.value + b.value
				reasons = []string{a.reason, b.reason}
			}
		}
	}
	return min(12.0, best), reasons
}
