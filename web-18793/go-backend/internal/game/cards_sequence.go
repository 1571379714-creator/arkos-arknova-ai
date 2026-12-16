package game

import "fmt"

// This shortcut repeats the ordinary single-draw command so settlement, deck
// recycling, logging and information boundaries follow the same reducer path.
// It only owns the current Cards draw window; new choices remain for the player.
func (s *State) drawRemainingCards(c Command) (*State, error) {
	r := s.Resolution
	if r == nil || r.Action != "cards" || r.Input == nil || r.Input.Kind != "cardsDraw" || r.Remaining < 1 ||
		len(s.Pending) != 1 || s.Pending[0].Kind != "effectInput" || s.Pending[0].Player != c.Player || r.Player != c.Player || len(c.Slots) != 0 {
		return nil, fmt.Errorf("仅当前卡牌行动的逐张取牌步骤可选择剩余全部从牌库抽取")
	}
	source := r.Input.Source
	limit := r.Remaining
	c.Choice = "deck"
	next := s
	for drawn := 0; drawn < limit; drawn++ {
		previousRemaining := next.Resolution.Remaining
		var err error
		next, err = Apply(next, c)
		if err != nil {
			return nil, err
		}
		r = next.Resolution
		if r == nil || r.Player != c.Player || r.Action != "cards" || r.Input == nil || r.Input.Kind != "cardsDraw" || r.Input.Source != source ||
			r.Remaining >= previousRemaining || len(next.Pending) != 1 || next.Pending[0].Kind != "effectInput" || next.Pending[0].Player != c.Player ||
			len(next.Deck)+len(next.Discard) == 0 {
			break
		}
	}
	return next, nil
}

// Rulebook p9: choose each source after seeing previous draws; physical display
// folders remain unchanged until the complete turn (including repeats) ends.
func (s *State) nextCardsDraw() error {
	r := s.Resolution
	p := &s.Players[r.Player]
	available := len(s.Deck)+len(s.Discard) > 0
	for i, id := range s.Display {
		available = available || id != "" && i < ReputationRange(p.Reputation)
	}
	if r.Remaining > 0 && available {
		s.input("cardsDraw", "cards", r.Remaining, nil)
		return nil
	}
	r.Remaining = 0
	if n := min(r.CardsDiscard, len(p.Hand)); n > 0 {
		s.Pending = append(s.Pending, Choice{p.ID, "discard", n, "卡牌行动：全部取牌完成后弃 1 张（可以弃刚取的牌）"})
	}
	return s.queueCardsVariantAfter()
}

func (s *State) chooseCardsDraw(c Command) error {
	r := s.Resolution
	p := &s.Players[r.Player]
	if r.Action != "cards" || !r.Upgraded || r.Remaining < 1 {
		return fmt.Errorf("当前不是卡牌 II 的逐张取牌步骤")
	}
	if c.Choice == "deck" && len(c.Slots) == 0 {
		id := s.draw()
		if id == "" {
			return fmt.Errorf("牌库及弃牌堆均为空，请选择声望范围内的展示区卡牌")
		}
		p.Hand = append(p.Hand, id)
		s.log(p.Name + " 从牌库抽取 1 张牌")
	} else if (c.Choice == "" || c.Choice == "display") && len(c.Slots) == 1 {
		i := c.Slots[0]
		if i < 0 || i >= len(s.Display) || i >= ReputationRange(p.Reputation) || s.Display[i] == "" {
			return fmt.Errorf("请选择声望范围内仍有牌的实际槽位；空位不会提前补齐或左移")
		}
		id := s.Display[i]
		if err := s.takeDisplay(p, i); err != nil {
			return err
		}
		s.log(fmt.Sprintf("%s 从公共第 %d 槽取得 %s", p.Name, i+1, id))
	} else {
		return fmt.Errorf("每次只选一个来源：牌库或声望范围内一张展示区卡牌")
	}
	r.Remaining--
	r.Played++
	return s.nextCardsDraw()
}
