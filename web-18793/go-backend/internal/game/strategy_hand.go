package game

import (
	"sort"
	"strings"
)

// Reserve candidates for the entire hand before taking a bounded combination
// prefix. Otherwise a large discard can force out valuable cards purely because
// they arrived first. Apply still evaluates the combinations and their synergies.
func strategyHandSelections(s *State, p *Player, count, limit int, keep bool) [][]string {
	if count < 0 || count > len(p.Hand) || limit <= 0 {
		return nil
	}
	ranked := append([]string{}, p.Hand...)
	sort.SliceStable(ranked, func(i, j int) bool {
		a, b := strategyCardValue(s, p, ranked[i]), strategyCardValue(s, p, ranked[j])
		if a == b {
			return ranked[i] < ranked[j]
		}
		if keep {
			return a > b
		}
		return a < b
	})
	out := [][]string{}
	seen := map[string]bool{}
	add := func(cards []string) {
		key := append([]string{}, cards...)
		sort.Strings(key)
		k := strings.Join(key, ",")
		if !seen[k] && len(out) < limit {
			seen[k] = true
			out = append(out, append([]string{}, cards...))
		}
	}
	best := append([]string{}, ranked[:count]...)
	add(best)
	// Include alternatives to the ranking to preserve paired tags or projects.
	for i := count - 1; i >= 0 && len(out) < max(1, limit/2); i-- {
		for j := count; j < len(ranked) && len(out) < max(1, limit/2); j++ {
			choice := append([]string{}, best...)
			choice[i] = ranked[j]
			add(choice)
		}
	}
	for _, choice := range strategySelections(p.Hand, count, limit) {
		add(choice)
	}
	return out
}
