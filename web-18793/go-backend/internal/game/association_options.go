package game

// Project tiers describe requirement legality, independently of action strength
// and worker availability. A tier remains visible if a currently held optional
// icon substitution or any legal release-source selection can make it valid.
// The enclosing Association task still validates strength and workers.
func (s *State) projectAssociationProjectOptions(viewer int) map[string][]int {
	options := map[string][]int{}
	if viewer < 0 || viewer >= len(s.Players) {
		return options
	}
	p := &s.Players[viewer]
	ids := append([]string{}, p.Hand...)
	for _, q := range s.Projects {
		ids = append(ids, q.ID)
	}
	ids = append(ids, s.Display...)
	sources := []string{}
	for _, id := range []string{"215", "218"} {
		if contains(p.Played, id) && p.CardTokens[id] > 0 {
			sources = append(sources, id)
		}
	}
	for _, id := range ids {
		if _, exists := options[id]; exists {
			continue
		}
		d, err := s.definition(id)
		if err != nil || !contains([]string{"project", "baseProject"}, d.Kind) {
			continue
		}
		options[id] = []int{}
		base := false
		for _, q := range s.Projects {
			if q.ID == id {
				base = q.Row == "base"
				break
			}
		}
		bonus := base && p.hasBonus("base_project_requirement_icon_1")
		useSources := []string{}
		if base {
			useSources = sources
		}
		animals := []string{""}
		if d.Project.Condition.Type == "release_animal" {
			animals = p.Played
		}
		for tier := range d.Project.Slots {
			for _, animal := range animals {
				plan, err := s.checkSupportWithSubstitutions(viewer, id, tier, animal, bonus, useSources)
				if err != nil {
					continue
				}
				if plan.Release != "" {
					a, err := s.definition(plan.Release)
					if err != nil || !s.projectReleaseHasSource(p, a) {
						continue
					}
				}
				options[id] = append(options[id], tier)
				break
			}
		}
	}
	return options
}

// Use the release validator on private enclosure copies. Explicit sources are
// important: an ambiguous automatic choice is still a valid UI option when the
// player can select one of several standard enclosures or split special loads.
func (s *State) projectReleaseHasSource(p *Player, d Definition) bool {
	try := func(ordinary int, allocation map[int]int) bool {
		copyPlayer := *p
		copyPlayer.Enclosures = append([]Enclosure{}, p.Enclosures...)
		for i, enclosure := range copyPlayer.Enclosures {
			if enclosure.Spaces != nil {
				copyPlayer.Enclosures[i].Spaces = map[string]int{}
				for id, n := range enclosure.Spaces {
					copyPlayer.Enclosures[i].Spaces[id] = n
				}
			}
		}
		return s.freeAnimalSpace(&copyPlayer, d, ordinary, allocation, 0) == nil
	}
	if try(0, nil) {
		return true
	}
	for _, enclosure := range p.Enclosures {
		if enclosure.Kind == "enclosure" && try(enclosure.ID, nil) {
			return true
		}
	}
	for _, special := range d.Animal.Special {
		allocation := map[int]int{}
		remaining := special.Capacity
		for _, enclosure := range p.Enclosures {
			if specialFamily(enclosure.Kind) != special.Type || !animalTerrainSatisfied(p, enclosure.Cells, d.Animal) {
				continue
			}
			n := min(remaining, enclosureLoad(enclosure))
			if n > 0 {
				allocation[enclosure.ID] = n
				remaining -= n
			}
		}
		if remaining == 0 && try(0, allocation) {
			return true
		}
	}
	return false
}
