package game

// Evaluate before admitting the card/placing its building. Covering the final
// H with this sponsor cannot retroactively discount the same admission.
func sponsorLevelDiscount(p *Player) int {
	x := specialFor(p)
	if x.ID == "hollywood_hills" && allCovered(p, x.Cells) {
		return 1
	}
	return 0
}
func effectiveSponsorLevel(p *Player, d Definition) int {
	return sponsorAdmissionValue(p, d).Current
}
func (s *State) hasZeroLevelSponsor(p *Player) bool {
	if sponsorLevelDiscount(p) == 0 {
		return false
	}
	ids := append([]string{}, p.Hand...)
	for i, id := range s.Display {
		if i+1 <= ReputationRange(p.Reputation) && p.Money >= i+1 {
			ids = append(ids, id)
		}
	}
	for _, id := range ids {
		d, err := s.definition(id)
		if err == nil && d.Kind == "sponsor" && effectiveSponsorLevel(p, d) == 0 {
			return true
		}
	}
	return false
}
