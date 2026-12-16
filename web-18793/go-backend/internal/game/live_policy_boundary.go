package game

// StrategyObservationModel exposes the existing observation-only H model to a
// policy adapter. Actual deck order, opponent hands/goals and RNG are excluded.
// Placeholder draws are not observations, samples, or exact future predictions.
func StrategyObservationModel(s *State, viewer int) (*State, error) {
	m, _, err := strategyModel(s, viewer)
	return m, err
}

// Shared admission quote used by the imported afterstate feature extractor.
func nt19QuotedCost(s *State, p *Player, d Definition, from, boost int) int {
	power, up, variant := s.startingActionCard(p, "animals")
	r := &Resolution{Player: p.ID, Action: "animals", Power: min(5, power+boost), Upgraded: up, Variant: variant, Phase: "main", Remaining: 1}
	price, e := s.animalAdmissionValue(p, d, r, from)
	if e != nil {
		return 1000
	}
	return price.Current
}
