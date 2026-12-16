package game

// Known-card acquisition quality only; it is not a legality mask. Missing
// housing or prerequisites retain positive option value rather than deleting
// the card. No future card, opponent hand, or unearned money is inspected.
func strategyCardValueWithPolicy(s *State, p *Player, id string, policy StrategyPolicy) float64 {
	value := strategyCardValue(s, p, id)
	if !policy.KnownCardFit {
		return value
	}
	d, e := s.definition(id)
	if e != nil || d.Kind != "animal" {
		return value
	}
	// Use actual partner-discounted admission quote for owned hand context.
	price, e := s.animalAdmissionValue(p, d, nil, -1)
	if e == nil {
		value += .12 * float64(d.Animal.Cost-price.Current)
	}
	if s.animalConditions(p, d.Animal) != nil {
		value *= .55
	}
	if !s.animalHasHousing(p, d) {
		if d.Animal.Standard {
			value *= .85
		} else {
			value *= .45
		}
	}
	if e == nil && price.Current > p.Money && strategyTempo(s, p) > .6 {
		value *= .75
	}
	return max(.25, value)
}
