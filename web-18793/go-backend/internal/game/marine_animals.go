package game

import (
	"fmt"
	"strings"
)

func (s *State) applyMarineAnimalWaiver(p *Player, c Command, a AnimalFacts) (AnimalFacts, error) {
	r := s.Resolution
	minPower := 5
	if r.Upgraded {
		minPower = 3
	}
	if r.Variant != 1 || r.Power < minPower || r.Played != 0 || r.AnimalWaiver {
		return a, fmt.Errorf("动物1仅在I强度5／II强度3起、尚未出牌时，可用单只模式忽略1项前置")
	}
	requirement := c.AnimalWaiverRequirement
	if requirement == "" {
		requirement = c.IgnoreRequirement
	}
	if !contains(a.Requirements, requirement) {
		return a, fmt.Errorf("须选择该动物左侧的一枚印刷前置；费用、饲养区、水岩和展示区范围不能忽略")
	}
	// Remove one printed unit, not every repeated icon of the same type.
	// Independent waivers consume other units afterward (v27 provisional policy).
	a.Requirements = remove(append([]string{}, a.Requirements...), requirement)
	r.AnimalWaiver = true
	r.Remaining = 1
	return a, nil
}

func (s *State) noAnimalsInHand(p *Player) (bool, error) {
	for _, id := range p.Hand {
		d, err := s.definition(id)
		if err != nil {
			return false, err
		}
		if d.Kind == "animal" {
			return false, nil
		}
	}
	return true, nil
}

func (s *State) marineHunterInput(c Command, in *EffectInput) error {
	if c.Choice == "skip" {
		return nil
	}
	if c.Choice != "reveal" {
		return fmt.Errorf("请选择展示动物园手牌并狩猎，或跳过")
	}
	r := s.Resolution
	p := &s.Players[r.Player]
	ok, err := s.noAnimalsInHand(p)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("手牌仍有动物，不能用动物2狩猎")
	}
	r.ProofHand = append([]string{}, p.Hand...)
	if len(p.Hand) > 0 {
		s.InformationVersion++
	}
	names := []string{}
	for _, id := range p.Hand {
		d, err := s.definition(id)
		if err != nil {
			return err
		}
		names = append(names, id+" "+d.Name)
	}
	proof := "空手牌"
	if len(names) > 0 {
		proof = strings.Join(names, "、")
	}
	s.log(p.Name + " 为动物2公开当前动物园手牌：" + proof + "；没有动物，终局计分卡牌不展示")
	return s.executeEffect(r.effect("animals_2", "hunter", in.Count, ""))
}
