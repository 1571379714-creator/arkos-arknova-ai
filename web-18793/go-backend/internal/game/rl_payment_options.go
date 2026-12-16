//go:build rlbridge

package game

// The finite payment domain follows checkSupportWithSubstitutions: one optional
// requirement tile, and at most one token from each of 215 and 218. Enumerate
// the whole Cartesian product, including spending when zero payment suffices.
// This covers this parameter domain, not the enclosing action's full legality.
func (s *State) rlProjectPayments(who int, task Task) []Command {
	p := &s.Players[who]
	out := []Command{}
	for mask := 0; mask < 8; mask++ {
		bonus := mask&1 != 0
		if bonus && !p.hasBonus("base_project_requirement_icon_1") {
			continue
		}
		sources := []string{}
		if mask&2 != 0 {
			sources = append(sources, "215")
		}
		if mask&4 != 0 {
			sources = append(sources, "218")
		}
		if _, e := s.checkSupportWithSubstitutions(who, task.Target, task.Tier, task.Animal, bonus, sources); e != nil {
			continue
		}
		c := Command{SpendCardTokens: sources}
		if bonus {
			c.UseBonus = "base_project_requirement_icon_1"
		}
		out = append(out, c)
	}
	return out
}
