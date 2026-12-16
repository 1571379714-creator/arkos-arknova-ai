package game

import "fmt"

// BGA's current interpretation permits a before/after exchange, never a
// mid-action discard. A level coupon can only be bought before the main play.
func (s *State) marineSponsorThree(c Command) error {
	r := s.Resolution
	if r == nil || r.Action != "sponsors" || r.Variant != 3 || r.Phase != "main" || r.SponsorExtraUsed || !contains([]string{"before", "after"}, r.SponsorWindow) {
		return fmt.Errorf("当前不在赞助商3的行动前／后窗口")
	}
	if c.Choice == "skip" {
		r.finishSponsorExtra(false)
		return nil
	}
	if c.Choice != "money" && c.Choice != "discount" {
		return fmt.Errorf("请选择弃牌换4钱币、等级减2或跳过")
	}
	if c.Choice == "discount" && (!r.Upgraded || r.SponsorWindow != "before" || r.SponsorMode == "money") {
		return fmt.Errorf("等级减2仅能在赞助商3 II打牌分支的行动前选择")
	}
	p := &s.Players[r.Player]
	if len(c.Discard) != 1 || !contains(p.Hand, c.Discard[0]) {
		return fmt.Errorf("请选择一张可弃的手牌")
	}
	d, err := s.definition(c.Discard[0])
	if err != nil {
		return err
	}
	if !contains([]string{"animal", "sponsor", "project"}, d.Kind) || !r.Upgraded && d.Kind != "sponsor" {
		return fmt.Errorf("赞助商3 I只能弃赞助商；II可弃任意动物园手牌，不含终局计分卡牌")
	}
	p.Hand = remove(p.Hand, d.ID)
	s.Discard = append(s.Discard, d.ID)
	r.finishSponsorExtra(true)
	if c.Choice == "discount" {
		r.SponsorDiscountAvailable = true
		s.log(p.Name + " 弃置1张手牌，本次普通赞助商打牌可让一张牌等级减2")
		return nil
	}
	s.log(p.Name + " 因赞助商3弃置1张手牌，获得4钱币")
	return s.gain(p, "money", 4)
}
