package game

import "fmt"

// VenomTurnObligation queries the current whole-turn obligation without
// spending money, running effects, drawing cards or modifying flags. A pending
// action is not a completed turn; its later income/exemptions remain available.
func (s *State) VenomTurnObligation() (string, error) {
	if s.Active < 0 || s.Active >= len(s.Players) {
		return "", fmt.Errorf("毒液结算缺少有效回合玩家")
	}
	if s.Resolution != nil && s.Resolution.Action == "venom_repair" {
		return "revision-required", nil
	}
	if len(s.Pending) > 0 || s.Resolution != nil {
		return "pending", nil
	}
	p := &s.Players[s.Active]
	if s.VenomSettled || s.VenomRemovedOwn || len(venomCards(p)) == 0 {
		return "no-payment", nil
	}
	if p.Money >= 2 {
		return "payable", nil
	}
	return "revision-required", nil
}

// These flags belong to the whole active player's turn, including additional
// actions and multiplier executions. A borrowed card's owner is distinct from
// the active player and must not grant an exemption to the borrower.
func (s *State) beginVenomTurn() {
	s.VenomRemovedOwn = false
	s.VenomSettled = false
}

func (s *State) placeVenom(actor *Player, source string, n int) error {
	if actor == nil || n < 1 || n > 2 {
		return fmt.Errorf("毒液参数必须为1或2")
	}
	// Check all targets before mutation, including direct callers outside Apply.
	for i := range s.Players {
		p := &s.Players[i]
		if p.ID != actor.ID && p.Appeal >= 5 && p.Appeal > actor.Appeal && !attackImmune(p) && len(p.Actions) < n {
			return fmt.Errorf("行动列不完整，无法放置毒液")
		}
	}
	for i := range s.Players {
		p := &s.Players[i]
		if p.ID == actor.ID || p.Appeal < 5 || p.Appeal <= actor.Appeal || attackImmune(p) {
			continue
		}
		for slot := 0; slot < n; slot++ {
			if p.Actions[slot].Venom {
				continue
			}
			p.Actions[slot].Venom = true
			s.log(fmt.Sprintf("%s 的%s使%s第%d槽%s中毒", actor.Name, source, p.Name, slot+1, trainingLabel(p.Actions[slot].Kind)))
		}
	}
	return nil
}

// Call only for a successfully executed action, not for moving or upgrading a
// card. The caller supplies the physical card owner, even for borrowed actions.
func (s *State) clearVenom(owner int, kind string) {
	if owner < 0 || owner >= len(s.Players) {
		return
	}
	p := &s.Players[owner]
	for i := range p.Actions {
		if p.Actions[i].Kind != kind || !p.Actions[i].Venom {
			continue
		}
		p.Actions[i].Venom = false
		if owner == s.Active {
			s.VenomRemovedOwn = true
		}
		s.log(p.Name + " 清除" + trainingLabel(kind) + "的毒液")
	}
}

func venomCards(p *Player) []string {
	var kinds []string
	for _, a := range p.Actions {
		if a.Venom {
			kinds = append(kinds, a.Kind)
		}
	}
	return kinds
}

// Settle only after all actions and optional operations, before starting the
// break. The persisted flag prevents confirmation or break continuations from
// charging twice. Immunity prevents new attacks; it does not cure old venom.
func (s *State) settleVenom() error {
	if s.VenomSettled {
		return nil
	}
	obligation, err := s.VenomTurnObligation()
	if err != nil {
		return err
	}
	if obligation == "pending" {
		return fmt.Errorf("毒液费用必须在完整回合所有选择结束后结算")
	}
	p := &s.Players[s.Active]
	if obligation == "no-payment" {
		s.VenomSettled = true
		return nil
	}
	if obligation == "payable" {
		p.Money -= 2
		s.VenomSettled = true
		s.log(p.Name + " 本回合未清除自己的毒液，支付2钱币毒液费用")
		return nil
	}
	// Published rules require revising an unaffordable turn. The server implements
	// a narrowly authorized restart for this mandatory repair. Allowing that
	// restart across previously revealed information is an explicit provisional
	// product exception to the normal BGA information barrier, not a BGA rule.
	s.Resolution = &Resolution{Player: s.Active, Action: "venom_repair", Phase: "after", Closed: true}
	s.input("venomRepair", "毒液付款不足：必须修订本回合", 0, nil)
	s.Pending[len(s.Pending)-1].Reason = "不足2钱支付毒费，必须使用修订本回合按钮重新选择行动；跨隐藏信息的强制修订是暂定产品例外，非BGA规则"
	s.log(p.Name + " 不足2钱支付毒费，必须修订本回合（跨隐藏信息修订采用暂定产品例外）")
	return nil
}

func (s *State) resolveVenomRepair(c Command, in *EffectInput) error {
	return fmt.Errorf("毒液费用不足，请使用修订本回合按钮；不能通过普通效果选择跳过")
}

func (s *State) clearAllVenom() {
	for i := range s.Players {
		for j := range s.Players[i].Actions {
			s.Players[i].Actions[j].Venom = false
		}
	}
	// Break cleanup is not the active player's execution and grants no exemption.
}
