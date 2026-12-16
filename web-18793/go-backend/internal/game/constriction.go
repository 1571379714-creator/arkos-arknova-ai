package game

import "fmt"

func clearConstriction(p *Player, kind string) {
	for i := range p.Actions {
		if p.Actions[i].Kind == kind {
			p.Actions[i].Constricted = false
		}
	}
}

// Compare current scores when this simultaneous effect is selected. Printed
// appeal from the source animal may be resolved before or after this step.
func (s *State) placeConstriction(actor *Player, source string) error {
	for i := range s.Players {
		target := &s.Players[i]
		if target.ID == actor.ID || target.Appeal < 5 || attackImmune(target) {
			continue
		}
		n := 0
		if target.Appeal > actor.Appeal {
			n++
		}
		if target.Conservation > actor.Conservation {
			n++
		}
		for slot := 5 - n; slot < 5; slot++ {
			if slot >= len(target.Actions) {
				return fmt.Errorf("行动列不完整，无法放置缠绕")
			}
			// Duplicate tokens are discarded, never shifted to a different card.
			if !target.Actions[slot].Constricted {
				target.Actions[slot].Constricted = true
				s.log(fmt.Sprintf("%s 的%s缠绕%s第%d槽%s：执行强度减2，完整行动后移除", actor.Name, source, target.Name, slot+1, trainingLabel(target.Actions[slot].Kind)))
			}
		}
	}
	return nil
}
