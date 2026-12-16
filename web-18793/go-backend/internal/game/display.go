package game

import "fmt"

// A mark follows a physical card, not its shifting folder number. Every
// runtime departure (including discarded refill batches) uses this event.
func (s *State) displayDeparture(id string, discard bool) error {
	owner, marked := s.DisplayMarks[id]
	if marked {
		if owner < 0 || owner >= len(s.Players) {
			return fmt.Errorf("展示区卡牌标记的玩家无效")
		}
		p := &s.Players[owner]
		delete(s.DisplayMarks, id)
		if discard {
			p.Hand = append(p.Hand, id)
			s.log(p.Name + " 的标记将展示区卡牌 " + id + " 的弃牌替换为加入手牌，收回标记")
			return nil
		}
		if err := s.gain(p, "money", 2); err != nil {
			return err
		}
		s.log(p.Name + " 因标记牌 " + id + " 被取走或打出，获得2钱币并收回标记")
	}
	if discard {
		s.Discard = append(s.Discard, id)
	}
	return nil
}

func (s *State) leaveDisplay(slot int, discard bool) (string, error) {
	if slot < 0 || slot >= len(s.Display) || s.Display[slot] == "" {
		return "", fmt.Errorf("展示区卡牌位置已变化")
	}
	id := s.Display[slot]
	if err := s.displayDeparture(id, discard); err != nil {
		return "", err
	}
	s.Display[slot] = ""
	return id, nil
}
func (s *State) takeDisplay(p *Player, slot int) error {
	id, err := s.leaveDisplay(slot, false)
	if err != nil {
		return err
	}
	p.Hand = append(p.Hand, id)
	return nil
}

func (s *State) markTargets() ([]string, error) {
	ids := []string{}
	for _, id := range s.Display {
		if id == "" {
			continue
		}
		if _, marked := s.DisplayMarks[id]; marked {
			continue
		}
		d, err := s.definition(id)
		if err != nil {
			return nil, err
		}
		if d.Kind == "animal" {
			ids = append(ids, id)
		}
	}
	return ids, nil
}
func (s *State) placeMark(p *Player, c Command) error {
	if c.Choice == "skip" {
		return nil
	}
	if len(c.Slots) != 1 {
		return fmt.Errorf("请选择一张未被标记的展示区动物牌")
	}
	i := c.Slots[0]
	if i < 0 || i >= len(s.Display) || s.Display[i] == "" {
		return fmt.Errorf("该槽位没有牌")
	}
	ids, err := s.markTargets()
	if err != nil {
		return err
	}
	id := s.Display[i]
	if !contains(ids, id) {
		return fmt.Errorf("只能标记没有任何玩家标记的展示区动物牌")
	}
	if s.DisplayMarks == nil {
		s.DisplayMarks = map[string]int{}
	}
	s.DisplayMarks[id] = p.ID
	s.log(p.Name + " 标记展示区动物 " + id + "；牌仍留在展示区，不检查声望范围")
	return nil
}

func (s *State) takeMatchingDisplay(p *Player, kind string) error {
	for i, id := range s.Display {
		if id == "" {
			continue
		}
		d, err := s.definition(id)
		if err != nil {
			return err
		}
		match := d.Kind == kind
		if kind == "sea_animal" {
			match = contains(d.Animal.Tags, "sea_animal") || d.Sponsor.ProvidedIcons["sea_animal"] > 0
		}
		if match {
			if err = s.takeDisplay(p, i); err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *State) singleWave() error {
	for i, id := range s.Display {
		if id != "" {
			if _, err := s.leaveDisplay(i, true); err != nil {
				return err
			}
			break
		}
	}
	return s.refillChecked(false)
}

func (s *State) sharkTargets(p *Player) ([]string, error) {
	ids := []string{}
	for i, id := range s.Display {
		if id == "" || i+1 > ReputationRange(p.Reputation) {
			continue
		}
		d, err := s.definition(id)
		if err != nil {
			return nil, err
		}
		if d.Kind == "animal" {
			ids = append(ids, id)
		}
	}
	return ids, nil
}

func (s *State) sharkAttack(p *Player, c Command, in *EffectInput) error {
	ids, err := s.sharkTargets(p)
	if err != nil {
		return err
	}
	if err = selectedCards(c.Cards, ids, in.Count, true); err != nil {
		return err
	}
	// Capture the printed values of the whole selection before resolving any
	// departure. Mark changes the card's destination, not its printed reward.
	total := 0
	for _, id := range c.Cards {
		d, err := s.definition(id)
		if err != nil {
			return err
		}
		total += d.Animal.Appeal
	}
	for i, id := range s.Display {
		if contains(c.Cards, id) {
			if _, err := s.leaveDisplay(i, true); err != nil {
				return err
			}
		}
	}
	s.log(fmt.Sprintf("%s 鲨鱼袭击 %d 张展示区动物，印刷魅力合计 %d，减半向下取整得 %d；回合末补列", p.Name, len(c.Cards), total, total/2))
	return s.gain(p, "appeal", total/2)
}
