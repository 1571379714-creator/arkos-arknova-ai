package game

// Solo always uses the printed blue alternative. In multiplayer, the option
// is agreed before setup and persists with the room; it is never a per-card
// choice. Only the matching normal ability changes, never printed rewards,
// another normal ability, or the separate reef-dweller trigger.
func (s *State) peaceful() bool { return len(s.Players) == 1 || s.Options.Peaceful }

func (s *State) animalAbilities(d Definition) []Ability {
	if !s.peaceful() || len(d.Animal.PeacefulAlternatives) == 0 {
		return d.Animal.Abilities
	}
	result := append([]Ability{}, d.Animal.Abilities...)
	for i, ability := range result {
		for _, alternative := range d.Animal.PeacefulAlternatives {
			if ability.Type == alternative.Normal.Type && ability.Number() == alternative.Normal.Number() && ability.Text() == alternative.Normal.Text() {
				result[i] = alternative.Replacement
				break
			}
		}
	}
	return result
}
