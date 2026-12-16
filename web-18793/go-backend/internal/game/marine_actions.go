package game

import "fmt"

// Variant is the number printed beside the action category, not a replacement
// action kind. Upgrading, sliding and multipliers preserve this identity.
func actionVariant(p *Player, kind string) int {
	for _, a := range p.Actions {
		if a.Kind == kind {
			return a.Variant
		}
	}
	return 0
}

func (s *State) validateActionVariant(kind string, variant int, takeX bool) error {
	if variant == 0 {
		return nil
	}
	if s.Ruleset != "marine" || variant < 1 || variant > 4 {
		return fmt.Errorf("海洋行动卡编号或规则集无效")
	}
	// Taking X never executes the action-card text, including its extra bonus.
	if takeX {
		return nil
	}
	if kind == "cards" && variant >= 1 && variant <= 4 {
		return nil
	}
	if kind == "build" && variant >= 1 && variant <= 4 {
		return nil
	}
	if kind == "association" && variant >= 1 && variant <= 4 {
		return nil
	}
	if kind == "animals" && variant >= 1 && variant <= 4 {
		return nil
	}
	if kind == "sponsors" && variant >= 1 && variant <= 4 {
		return nil
	}
	return fmt.Errorf("%s%d海洋行动变体尚未接入完整结算，不能当作基础卡执行", trainingLabel(kind), variant)
}

func (s *State) queueCardsVariantAfter() error {
	r := s.Resolution
	if r != nil && r.Variant == 4 {
		cost := 2
		if r.Upgraded {
			cost = 0
		}
		r.After = append(r.After, r.effect("cards_4", "marine_clever", cost, ""))
	}
	return nil
}

func (s *State) marineActionInput(c Command, in *EffectInput) (bool, error) {
	if in.Kind == "cardsMode" {
		r := s.Resolution
		if r.Action != "cards" || r.Variant != 2 || r.Phase != "cardsPrelude" {
			return true, fmt.Errorf("当前不是刨挖后的卡牌行动")
		}
		r.Phase = "main"
		return true, s.cardsMain(&s.Players[r.Player], c, r.Power, r.Upgraded)
	}
	if in.Kind == "marineSponsorThree" {
		return true, s.marineSponsorThree(c)
	}
	if in.Kind == "marineSponsorFour" {
		return true, s.marineSponsorFour(c)
	}
	if in.Kind == "marineSponsorExchange" {
		return true, s.marineSponsorExchange(c)
	}
	if in.Kind == "marineHunter" {
		return true, s.marineHunterInput(c, in)
	}
	if in.Kind != "marineClever" && in.Kind != "marineCleverMove" {
		return false, nil
	}
	if c.Choice == "skip" && in.Kind == "marineClever" {
		return true, nil
	}
	p := &s.Players[s.Resolution.Player]
	if in.Kind == "marineClever" && in.Count > 0 {
		if c.Choice != "pay" {
			return true, fmt.Errorf("请先决定支付%d钱币，再选择机灵移动的行动卡", in.Count)
		}
		if p.Money < in.Count {
			return true, fmt.Errorf("本次机灵需支付%d钱币", in.Count)
		}
		p.Money -= in.Count
		s.log(fmt.Sprintf("%s 为卡牌4机灵支付%d钱币", p.Name, in.Count))
		s.input("marineCleverMove", in.Source, 0, nil)
		return true, nil
	}
	if c.Choice != "move" {
		return true, fmt.Errorf("请选择移动一张行动卡或跳过机灵")
	}
	if err := moveAction(p, c.Target, 1); err != nil {
		return true, err
	}
	s.log(fmt.Sprintf("%s 执行卡牌4的机灵，将%s移至1", p.Name, trainingLabel(c.Target)))
	return true, nil
}
