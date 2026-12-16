package game

import "fmt"

// Designer ruling, Mathias Wigge, 16 January 2026:
// https://boardgamegeek.com/thread/3644133/animals-and-reputation
// Before the mandatory first animal, a blind draw cannot be used to gamble on
// becoming able to complete Animals. A known animal in hand/reputation range
// must already be playable. This query inspects no hidden deck or opponent hand.
func (s *State) unplayedAnimalObligation(who int) *Resolution {
	if r := s.Resolution; r != nil && r.Action == "animals" && r.Player == who && r.Played == 0 {
		return r
	}
	for i := len(s.ResolutionStack) - 1; i >= 0; i-- {
		r := s.ResolutionStack[i]
		if r.Action == "animals" && r.Player == who && r.Played == 0 {
			return r
		}
	}
	return nil
}

// KnownAnimalWitness checks the entire admission intent without resolving its
// queued gains. A witness is diagnostic only: it reserves/spends nothing and
// does not restrict which animal the player can later explicitly choose.
// Current certification scope is base rules/base action cards (variant 0).
func (s *State) KnownAnimalWitness(who int) (Command, bool) {
	r := s.unplayedAnimalObligation(who)
	if r == nil || r.Variant != 0 || who < 0 || who >= len(s.Players) {
		return Command{}, false
	}
	p := &s.Players[who]
	ids := append(append([]string{}, p.Hand...), s.Display...)
	for _, id := range ids {
		d, e := s.definition(id)
		if e != nil || d.Kind != "animal" {
			continue
		}
		choices := []Command{{Kind: "choice", Player: who, Cards: []string{id}, Mode: "flock"}}
		for _, b := range p.Enclosures {
			if b.Kind == "enclosure" {
				choices = append(choices, Command{Kind: "choice", Player: who, Cards: []string{id}, Enclosures: []int{b.ID}})
			}
		}
		for _, allocation := range animalHousingAllocations(p, d, false, 0) {
			choices = append(choices, Command{Kind: "choice", Player: who, Cards: []string{id}, Allocation: allocation})
		}
		for _, c := range choices {
			for _, bonus := range []bool{false, true} {
				if bonus {
					if !p.hasBonus("ignore_animal_requirements_3") {
						continue
					}
					c.UseBonus = "ignore_animal_requirements_3"
				}
				probe := Clone(s)
				frame := *r
				frame.Phase = "main"
				frame.Input = nil
				frame.Groups = nil
				frame.After = nil
				frame.Remaining = max(1, r.Remaining)
				probe.Resolution = &frame
				probe.ResolutionStack = nil
				probe.Pending = nil
				if probe.admitAnimal(c) == nil {
					return c, true
				}
			}
		}
	}
	return Command{}, false
}

func (s *State) requireAnimalWitnessBeforeBlindDraw(who int) error {
	if s.Ruleset != "base" || s.unplayedAnimalObligation(who) == nil {
		return nil
	}
	if r := s.unplayedAnimalObligation(who); r.Variant != 0 {
		return nil
	}
	if _, ok := s.KnownAnimalWitness(who); !ok {
		return fmt.Errorf("动物行动尚未打出首只动物，当前手牌或声望范围内无可入园动物，不能从未知牌库抽牌来赌完成行动")
	}
	return nil
}
