package game

import "fmt"

func (s *State) rescueDigging(p *Player, c Command, in *EffectInput) error {
	if c.Choice == "skip" {
		return nil
	}
	if specialFor(p).ID != "rescue_station" {
		return fmt.Errorf("当前地图没有救助站")
	}
	id := ""
	if c.Choice == "hand" {
		if err := selectedCards(c.Cards, p.Hand, 1, true); err != nil {
			return err
		}
		id = c.Cards[0]
	} else if c.Choice == "display" {
		if len(c.Slots) != 1 || c.Slots[0] < 0 || c.Slots[0] >= len(s.Display) || s.Display[c.Slots[0]] == "" {
			return fmt.Errorf("请选择1张展示区卡牌")
		}
		id = s.Display[c.Slots[0]]
	} else {
		return fmt.Errorf("刨挖须选择手牌或展示区")
	}
	// Use the same discard/refill path as normal Digging, including marks and
	// Marine wave batches. An intercepted discard is never duplicated here.
	if _, err := s.animalChoiceInput(c, &EffectInput{Kind: "digging", Source: in.Source, Count: 1}); err != nil {
		return err
	}
	d, err := s.definition(id)
	if err != nil {
		return err
	}
	if d.Kind == "animal" && !contains(d.Animal.Tags, "pet") && len(p.Rescued) < 3 && contains(s.Discard, id) {
		s.input("rescueAnimal", in.Source, 1, []string{id})
	}
	return nil
}
func (s *State) rescueAnimal(p *Player, id string) error {
	if specialFor(p).ID != "rescue_station" || len(p.Rescued) >= 3 || !contains(s.Discard, id) || contains(p.Played, id) {
		return fmt.Errorf("没有空救护槽或本次弃牌已不在弃牌堆")
	}
	d, err := s.definition(id)
	if err != nil {
		return err
	}
	if d.Kind != "animal" || contains(d.Animal.Tags, "pet") {
		return fmt.Errorf("只能救护非萌宠动物")
	}
	if err = s.checkSponsors(); err != nil {
		return err
	}
	// v28 provisional policy: rescue ignores the normal admission prohibition
	// from 227. Its retained size still triggers matching external rewards.
	before, err := s.Icons(p.ID)
	if err != nil {
		return err
	}
	s.Discard = remove(s.Discard, id)
	p.Played = append(p.Played, id)
	p.Rescued = append(p.Rescued, id)
	if err = s.queueIconTriggers(p, before); err != nil {
		return err
	}
	if err = s.queueAnimalSponsorTriggers(p, d); err != nil {
		return err
	}
	s.log(fmt.Sprintf("%s 救护 %s：提供动物和牌首图标，不支付费用、不住饲养区、不执行自身分数或能力", p.Name, id))
	return nil
}
