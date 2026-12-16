package game

import "fmt"

func (r *Resolution) sponsorExtraInput() string {
	if r.Action != "sponsors" {
		return ""
	}
	if r.Variant == 1 {
		return "marineSponsorExchange"
	}
	if r.Variant == 3 {
		return "marineSponsorThree"
	}
	if r.Variant == 4 && (!r.Upgraded || r.SponsorMode == "money") {
		return "marineSponsorFour"
	}
	return ""
}

func (r *Resolution) finishSponsorExtra(used bool) {
	if used {
		r.SponsorExtraUsed = true
	}
	if r.SponsorWindow == "before" {
		r.SponsorWindow = "main"
	} else {
		r.SponsorWindow = "done"
	}
}

// Discard and the known destination are selected together. Apply clones the
// state, so a failed admission cannot strand the discarded card or its cost.
// No unknown information is revealed between these two parts of the exchange.
func (s *State) marineSponsorFour(c Command) error {
	r := s.Resolution
	if r == nil || r.Variant != 4 || r.sponsorExtraInput() != "marineSponsorFour" || r.Phase != "main" || r.SponsorExtraUsed || !contains([]string{"before", "after"}, r.SponsorWindow) {
		return fmt.Errorf("当前不在赞助商4的行动前／后窗口")
	}
	if c.Choice == "skip" {
		r.finishSponsorExtra(false)
		return nil
	}
	if c.Choice != "" && c.Choice != "exchange" {
		return fmt.Errorf("请选择赞助商4兑换或跳过")
	}
	p := &s.Players[r.Player]
	want := 0
	if r.Upgraded {
		want = 1
	}
	if len(c.Discard) != 1 || len(c.Cards) != want || !contains(p.Hand, c.Discard[0]) {
		return fmt.Errorf("请选择手牌弃牌及兑换目标")
	}
	discard, err := s.definition(c.Discard[0])
	if err != nil {
		return err
	}
	if !contains([]string{"animal", "sponsor", "project"}, discard.Kind) || !r.Upgraded && discard.Kind != "sponsor" {
		return fmt.Errorf("赞助商4 I须弃赞助商手牌；II可弃任意动物园手牌，不含终局计分卡牌")
	}
	if !r.Upgraded {
		if len(c.Slots) == 0 {
			available, err := s.hasDisplaySponsor()
			if err != nil {
				return err
			}
			if available {
				return fmt.Errorf("展示区存在赞助商，须同时选择一张精选目标")
			}
		} else if len(c.Slots) != 1 || c.Slots[0] < 0 || c.Slots[0] >= len(s.Display) || s.Display[c.Slots[0]] == "" {
			return fmt.Errorf("请选择展示区一张赞助商；没有目标时可只弃一张赞助商手牌")
		} else {
			target, err := s.definition(s.Display[c.Slots[0]])
			if err != nil {
				return err
			}
			if target.Kind != "sponsor" {
				return fmt.Errorf("赞助商4 I只能精选展示区赞助商")
			}
		}
	} else if len(c.Slots) != 0 || c.Discard[0] == c.Cards[0] || !contains(p.Hand, c.Cards[0]) {
		return fmt.Errorf("赞助商4 II须打出另一张赞助商手牌，不能从展示区打出")
	}
	window := r.SponsorWindow
	p.Hand = remove(p.Hand, discard.ID)
	s.Discard = append(s.Discard, discard.ID)
	r.finishSponsorExtra(true)
	s.log(fmt.Sprintf("%s 在赞助商4%s窗口弃置1张手牌", p.Name, map[string]string{"before": "行动前", "after": "行动后"}[window]))
	if r.Upgraded {
		return s.playPaidSponsor(Command{Cards: c.Cards, Cells: c.Cells}, "sponsors_4")
	}
	if len(c.Slots) == 0 {
		s.log(p.Name + " 因赞助商4弃牌；展示区没有赞助商，不精选、不改抽牌库")
		return nil
	}
	id := s.Display[c.Slots[0]]
	if err := s.takeDisplay(p, c.Slots[0]); err != nil {
		return err
	}
	s.log(fmt.Sprintf("%s 因赞助商4精选展示区赞助商%s：不限声望、不付槽位费用；公共空位暂不补", p.Name, id))
	return nil
}

// A money receipt belongs to the nearest actual execution, even through
// immediate track/marketing subwindows. Another action, the after-action
// phase, and break income are boundaries; never fall through them to a parent.
func (s *State) marineSponsorMoneyBonus(p *Player) {
	stack := append(append([]*Resolution{}, s.ResolutionStack...), s.Resolution)
	for i := len(stack) - 1; i >= 0; i-- {
		r := stack[i]
		if r == nil || !contains(ActionKinds, r.Action) && r.Action != "break" {
			continue
		}
		if r.Player != p.ID || r.Action != "sponsors" || r.Variant != 2 || r.Phase != "main" || r.SponsorMoneyBonusUsed {
			return
		}
		r.SponsorMoneyBonusUsed = true
		amount := 3
		if r.Upgraded {
			amount = 5
		}
		// Money has no intervening choice. Mark first and award directly so the
		// bonus cannot trigger itself or be delayed behind another admission.
		p.Money += amount
		s.log(fmt.Sprintf("%s 因本次赞助商2首次实际收入，立即额外获得%d钱币（本次执行仅一次）", p.Name, amount))
		return
	}
}

func (s *State) marineSponsorExchange(c Command) error {
	r := s.Resolution
	if r == nil || r.Action != "sponsors" || r.Variant != 1 || r.Phase != "main" || r.SponsorExtraUsed || !contains([]string{"before", "after"}, r.SponsorWindow) {
		return fmt.Errorf("当前不在赞助商1的行动前／后兑换窗口")
	}
	window := r.SponsorWindow
	if c.Choice == "skip" {
		if window == "before" {
			r.SponsorWindow = "main"
		} else {
			r.SponsorWindow = "done"
		}
		return nil
	}
	p := &s.Players[r.Player]
	resource, amount := "", 0
	switch c.Choice {
	case "xToMoney":
		resource, amount = "money", 5
	case "moneyToX":
		resource, amount = "x", 1
	case "xToReputation", "moneyToReputation":
		if !r.Upgraded {
			return fmt.Errorf("只有赞助商1 II能兑换声望，按开始时的面结算")
		}
		resource, amount = "reputation", 1
	default:
		return fmt.Errorf("请选择赞助商1的一项兑换或跳过")
	}
	if c.Choice == "xToMoney" || c.Choice == "xToReputation" {
		if p.X < 1 {
			return fmt.Errorf("当前不足1枚X，不能预支主行动收益")
		}
		p.X--
	} else {
		if p.Money < 5 {
			return fmt.Errorf("当前不足5钱币，不能预支主行动收益")
		}
		p.Money -= 5
	}
	r.SponsorExtraUsed = true
	r.SponsorWindow = "done"
	if window == "before" {
		r.SponsorWindow = "main"
	}
	s.log(fmt.Sprintf("%s 使用赞助商1的%s兑换：%s；本次不能再次兑换", p.Name, map[string]string{"before": "行动前", "after": "行动后"}[window], map[string]string{"xToMoney": "1枚X换5钱币", "moneyToX": "5钱币换1枚X", "xToReputation": "1枚X换1声望", "moneyToReputation": "5钱币换1声望"}[c.Choice]))
	return s.gain(p, resource, amount)
}
