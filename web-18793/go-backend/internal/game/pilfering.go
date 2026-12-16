package game

import (
	"fmt"
	"strconv"
)

func attackImmune(p *Player) bool { return contains(p.Played, "225") }

func (s *State) pilferLeaders(track string) []string {
	highest := 0
	if track == "conservation" {
		highest = 1
	}
	leaders := []string{}
	for _, p := range s.Players {
		if attackImmune(&p) {
			continue
		}
		value := p.Appeal
		if track == "conservation" {
			value = p.Conservation
		}
		if value < highest {
			continue
		}
		if value > highest {
			highest = value
			leaders = nil
		}
		leaders = append(leaders, strconv.Itoa(p.ID))
	}
	return leaders
}

func (s *State) executePilfer(e RuntimeEffect) (bool, error) {
	r := s.Resolution
	switch e.Op {
	case "pilfering_1", "pilfering_2":
		groups := [][]RuntimeEffect{{r.effect(e.Source, "pilfer_rank", 1, "appeal")}}
		if e.Op == "pilfering_2" {
			groups = append(groups, []RuntimeEffect{r.effect(e.Source, "pilfer_rank", 1, "conservation")})
		}
		r.Groups = append(groups, r.Groups...)
	case "pilfer_rank":
		leaders := s.pilferLeaders(e.Tag)
		if len(leaders) == 0 {
			return true, nil
		}
		if len(leaders) == 1 {
			target, _ := strconv.Atoi(leaders[0])
			return true, s.pilferTarget(e.Source, r.Player, target)
		}
		s.input("pilferTarget", e.Source, 1, leaders)
	default:
		return false, nil
	}
	return true, nil
}

func (s *State) pilferTarget(source string, actor, target int) error {
	if target < 0 || target >= len(s.Players) {
		return fmt.Errorf("偷窃目标无效")
	}
	p := &s.Players[target]
	// First rank every nonimmune token, including the actor. The appeal guard
	// applies after selection; failing it never redirects to a lower rank.
	if actor == target || p.Appeal < 5 || attackImmune(p) {
		s.log("偷窃：所选领先者为自己、免疫或魅力不足5，本次不转移资源")
		return nil
	}
	choices := []string{}
	if p.Money >= 5 {
		choices = append(choices, "money")
	}
	if len(p.Hand) > 0 {
		choices = append(choices, "card")
	}
	if len(choices) < 2 {
		choice := "remainder"
		if len(choices) == 1 {
			choice = choices[0]
		}
		return s.pilferTransfer(actor, target, choice)
	}
	// The victim owns this nested decision. Only their token authorizes it;
	// the actor receives no projection of their hand or hidden input payload.
	s.ResolutionStack = append(s.ResolutionStack, s.Resolution)
	s.Resolution = &Resolution{Player: target, Action: "pilfer_choice", Phase: "after", Closed: true}
	s.input("pilferPayment", source, actor, choices)
	return nil
}

func (s *State) pilferTransfer(actor, target int, choice string) error {
	if actor < 0 || actor >= len(s.Players) || target < 0 || target >= len(s.Players) || actor == target {
		return fmt.Errorf("偷窃参与者无效")
	}
	from, to := &s.Players[target], &s.Players[actor]
	switch choice {
	case "money":
		if from.Money < 5 {
			return fmt.Errorf("支付5钱币需要至少5钱币")
		}
		from.Money -= 5
		to.Money += 5
		s.log(from.Name + " 因偷窃转交5钱币给 " + to.Name)
	case "card":
		if len(from.Hand) == 0 {
			return fmt.Errorf("没有可随机转交的动物园手牌")
		}
		index := s.random(len(from.Hand))
		id := from.Hand[index]
		from.Hand = append(from.Hand[:index], from.Hand[index+1:]...)
		to.Hand = append(to.Hand, id)
		s.log(from.Name + " 因偷窃随机转交1张动物园手牌给 " + to.Name)
	case "remainder":
		if len(from.Hand) > 0 || from.Money >= 5 {
			return fmt.Errorf("尚有正常付款选项，不能只付剩余钱")
		}
		n := from.Money
		from.Money = 0
		to.Money += n
		s.log(fmt.Sprintf("%s 无手牌且不足5钱币，因偷窃转交剩余%d钱币给 %s", from.Name, n, to.Name))
	default:
		return fmt.Errorf("选择支付5钱币或随机转交1张手牌")
	}
	return nil
}

func (s *State) pilferInput(c Command, in *EffectInput) (bool, error) {
	switch in.Kind {
	case "pilferTarget":
		if !contains(in.Cards, c.Choice) {
			return true, fmt.Errorf("只能在本次并列最高的玩家中选择")
		}
		target, err := strconv.Atoi(c.Choice)
		if err != nil {
			return true, err
		}
		return true, s.pilferTarget(in.Source, c.Player, target)
	case "pilferPayment":
		if len(c.Cards) > 0 {
			return true, fmt.Errorf("偷窃手牌由服务器随机决定，不能指定牌号")
		}
		if !contains(in.Cards, c.Choice) {
			return true, fmt.Errorf("请选择一个当前可用的偷窃付款方式")
		}
		return true, s.pilferTransfer(in.Count, c.Player, c.Choice)
	default:
		return false, nil
	}
}
