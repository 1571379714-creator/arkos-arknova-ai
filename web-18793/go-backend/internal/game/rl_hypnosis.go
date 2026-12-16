//go:build rlbridge

package game

// Generate parameters against the publicly borrowed face and slot, while all
// money/X/hand/map remain those of the controller. No card row is overwritten.
func rlHypnosisCommands(s *State, p *Player, in *EffectInput) []Command {
	if in.Count < 0 || in.Count >= len(s.Players) || in.Count == p.ID {
		return nil
	}
	out := []Command{}
	for slot, card := range s.Players[in.Count].Actions {
		if slot >= 3 || !contains(in.Cards, card.Kind) {
			continue
		}
		preview := Clone(s)
		borrow := &BorrowedAction{Actor: p.ID, Owner: in.Count, Source: in.Source, Slot: slot + 1, Card: card, BasePower: borrowedSlotPower(p, slot, card)}
		preview.Resolution = &Resolution{Player: p.ID, Action: "hypnosisBorrow", Phase: "after", Closed: true, Borrow: borrow}
		for _, c := range rlRoot(preview, &preview.Players[p.ID]) {
			if c.Action == card.Kind {
				out = append(out, c)
			}
		}
	}
	return out
}
