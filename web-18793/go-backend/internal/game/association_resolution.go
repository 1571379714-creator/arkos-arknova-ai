package game

import (
	"encoding/json"
	"fmt"
	"slices"
)

type AmountExpression struct {
	Type    string            `json:"type"`
	Tag     string            `json:"tag"`
	Metric  *AmountExpression `json:"metric,omitempty"`
	Divisor int               `json:"divisor"`
}

func (s *State) amount(player int, a AmountExpression) (int, error) {
	switch a.Type {
	case "count_icons":
		icons, e := s.Icons(player)
		return icons[canonicalTag(a.Tag)], e
	case "floor_divide":
		if a.Metric == nil || a.Divisor <= 0 {
			return 0, fmt.Errorf("计数表达式无效")
		}
		n, e := s.amount(player, *a.Metric)
		return n / a.Divisor, e
	default:
		return 0, fmt.Errorf("未知计数表达式 %s", a.Type)
	}
}
func (s *State) beginAssociation(p *Player, c Command, power int, up bool) error {
	if c.Donate && !up {
		return fmt.Errorf("协会 I 不能安排行动末尾捐赠")
	}
	if len(c.Tasks) > 1 {
		return fmt.Errorf("请逐项执行协会任务，在奖励结算后再决定下一项")
	}
	_, _, variant := s.startingActionCard(p, "association")
	s.Resolution = s.inheritStartingBorrow(&Resolution{Player: p.ID, Action: "association", Variant: variant, Power: power, Upgraded: up, Remaining: power, Phase: "main", AutoDonate: c.Donate, Groups: [][]RuntimeEffect{}, After: []RuntimeEffect{}})
	if c.Mode == "determination" {
		if len(c.Tasks) != 0 || c.Donate {
			return fmt.Errorf("协会4 I果断替代整个协会任务，不能同时派工或捐赠")
		}
		if err := s.associationDetermination(); err != nil {
			return err
		}
		return s.resumeResolution()
	}
	if len(c.Tasks) == 1 {
		if err := s.associationStep(c); err != nil {
			return err
		}
	}
	return s.resumeResolution()
}
func (s *State) donateInResolution() error {
	r := s.Resolution
	p := &s.Players[r.Player]
	if r.Closed || !r.Upgraded || r.Donated || r.Played == 0 {
		return fmt.Errorf("须协会 II 已完成至少一项任务，且本次尚未捐赠")
	}
	if err := s.commitDonation(p, s.associationDonationDiscount(p)); err != nil {
		return err
	}
	r.Donated = true
	// Designer clarification: a donation ends task selection, even if its
	// conservation reward subsequently unlocks another available worker.
	r.Closed = true
	return nil
}

// Association 4 has different abilities on its two faces. Neither one is an
// extra task: I replaces all tasks; II replaces the terminal donation option.
func (s *State) associationDetermination() error {
	r := s.Resolution
	if r.Action != "association" || r.Variant != 4 || r.Upgraded || r.Power < 5 || r.Played != 0 || r.Closed {
		return fmt.Errorf("仅协会4 I可在强度至少5、尚未派工时改用果断")
	}
	r.Closed = true
	r.After = append(r.After, r.effect("association_4", "determination", 1, ""))
	s.log(s.Players[r.Player].Name + " 以协会4 I果断替代派工；先将协会卡移至1，再执行一次行动")
	return nil
}

func (s *State) associationTakeCard() error {
	r := s.Resolution
	if r.Action != "association" || r.Variant != 4 || !r.Upgraded || r.Played == 0 || r.Closed || r.Donated {
		return fmt.Errorf("协会4 II须先完成至少一项任务，且本次未捐赠或取牌")
	}
	r.Closed = true
	r.AutoDonate = false
	s.input("takeInRange", "association_4", 1, nil)
	s.log(s.Players[r.Player].Name + " 结束协会任务，选择免费取1张牌代替本次捐赠")
	return nil
}

func (s *State) associationStep(c Command) error {
	r := s.Resolution
	p := &s.Players[r.Player]
	if r.Closed {
		return fmt.Errorf("本次协会任务已结束，不能继续派工")
	}
	if len(c.Tasks) != 1 {
		return fmt.Errorf("请选择一项协会任务")
	}
	t := c.Tasks[0]
	hire := t.Kind == "hire"
	if hire {
		if r.Variant != 2 || r.Upgraded || p.Workers >= 4 {
			return fmt.Errorf("仅协会2 I可用保护项目任务雇用尚未解锁的协会事务员")
		}
		t.Kind = "project"
	}
	if t.Kind == "release" {
		t.Kind = "project"
	}
	if contains(r.Tasks, t.Kind) || !r.Upgraded && r.Played > 0 {
		return fmt.Errorf("本次不能再执行该任务")
	}
	cost := map[string]int{"reputation": 2, "partner": 3, "university": 4, "project": 5}[t.Kind]
	if t.Kind == "project" {
		for _, m := range s.sponsorModifiers(p, "replace_task_strength") {
			cost = m.Strength
		}
	}
	if cost == 0 {
		return fmt.Errorf("未知协会任务")
	}
	baseCost := cost
	if t.ExtraWorkers < 0 || t.ExtraWorkers > 3 || t.ExtraWorkers > 0 && (r.Variant != 2 || !r.Upgraded) {
		return fmt.Errorf("只有协会2 II可额外派工减强度")
	}
	// v27 provisional policy: surplus workers can make this task free but
	// cannot create negative strength to finance a different task.
	cost = max(0, cost-2*t.ExtraWorkers)
	if cost > r.Remaining {
		return fmt.Errorf("协会剩余强度不足")
	}
	workers := workerCost(p, t.Kind)
	if workers == 0 || p.Available < workers+t.ExtraWorkers {
		return fmt.Errorf("任务格已放至少2名自己的协会事务员，或可用人数不足")
	}
	if t.Kind == "project" {
		if workers == 0 {
			return fmt.Errorf("支持项目格仍有至少2名自己的协会事务员，不能再次支持")
		}
		if p.Available < workers {
			return fmt.Errorf("支持项目需要 %d 名空闲协会事务员", workers)
		}
		if c.UseBonus != "" && c.UseBonus != "base_project_requirement_icon_1" {
			return fmt.Errorf("此奖励板块不能用于项目")
		}
		if hire {
			if c.UseBonus != "" || len(c.SpendCardTokens) > 0 {
				return fmt.Errorf("雇工替代任务不支持项目奖励或图标替代")
			}
			commitWorkers(p, "project", workers)
			if err := s.hireWorkers(p, 1); err != nil {
				return err
			}
			// The newly hired worker starts on this task, not on the notepad.
			p.Available--
			p.AssociationWorkers["project"]++
			s.log(p.Name + " 以协会2 I雇工替代支持项目，新协会事务员留在保护项目格")
		} else {
			plan, err := s.checkSupportWithSubstitutions(p.ID, t.Target, t.Tier, t.Animal, c.UseBonus != "", c.SpendCardTokens)
			if err != nil {
				return err
			}
			if c.UseBonus != "" {
				if err = p.spendBonus(c.UseBonus); err != nil {
					return err
				}
			}
			for _, source := range c.SpendCardTokens {
				p.CardTokens[source]--
			}
			if err = s.commitSupport(p, plan, c); err != nil {
				return err
			}
			commitWorkers(p, "project", workers+t.ExtraWorkers)
		}
	} else {
		if err := s.association(p, Command{Tasks: []Task{t}}, max(baseCost, r.Remaining), r.Upgraded); err != nil {
			return err
		}
		p.AssociationWorkers[t.Kind] += t.ExtraWorkers
		p.Available -= t.ExtraWorkers
	}
	r.Remaining -= cost
	r.Tasks = append(r.Tasks, t.Kind)
	r.Played++
	if r.Variant == 3 && !r.Upgraded && r.Power > cost {
		// v27 provisional policy: the completed task's X and its other
		// rewards share a choice group; already-open track choices finish first.
		e := r.effect("association_3", "gain", 1, "")
		e.Resource = "x"
		if len(r.Groups) == 0 {
			r.Groups = append(r.Groups, []RuntimeEffect{e})
		} else {
			r.Groups[0] = append(r.Groups[0], e)
		}
	}
	return nil
}

// Association 3 II counts tokens still held at donation, not tokens spent on
// action strength. The locked face prevents a mid-action upgrade changing it.
func (s *State) associationDonationDiscount(p *Player) int {
	r := s.Resolution
	if r != nil && r.Player == p.ID && r.Action == "association" && r.Variant == 3 && r.Upgraded && r.Played > 0 && !r.Closed {
		return p.X
	}
	return 0
}
func (s *State) projectEffect(source string, raw json.RawMessage) (RuntimeEffect, error) {
	var v struct {
		Type         string          `json:"type"`
		Resource     string          `json:"resource"`
		Amount       json.RawMessage `json:"amount"`
		MoneyEach    int             `json:"moneyEach"`
		Tag          string          `json:"tag"`
		TakeMatching bool            `json:"takeMatchingCardIntoHand"`
		AllowedKinds []string        `json:"allowedCardKinds"`
		PutOthers    string          `json:"putOtherRevealedCards"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return RuntimeEffect{}, err
	}
	op := v.Type
	switch op {
	case "gain":
		op = "project_gain"
	case "hunter":
		op = "project_hunter"
	case "clever":
		op = "defer_clever"
	case "trigger_reef_dwellers":
		op = "reef_all"
	case "posturing", "digging":
		// The same printed animal abilities already have complete handlers.
	case "reveal_until_icon":
		if !contains(animalUniversityTags, v.Tag) || !v.TakeMatching || len(v.AllowedKinds) != 2 || !contains(v.AllowedKinds, "animal") || !contains(v.AllowedKinds, "sponsor") || v.PutOthers != "bottom_of_deck_preserve_order" {
			return RuntimeEffect{}, fmt.Errorf("项目搜牌语义未接入")
		}
		op = "project_search"
	case "sun_bathing":
		if v.MoneyEach != 4 {
			return RuntimeEffect{}, fmt.Errorf("未知日光浴收益")
		}
	default:
		return RuntimeEffect{}, fmt.Errorf("项目效果 %s 尚未接入", op)
	}
	e := s.Resolution.effect(source, op, 0, "")
	e.Resource = v.Resource
	e.Tag = v.Tag
	if len(v.Amount) > 0 {
		if err := json.Unmarshal(v.Amount, &e.Amount); err != nil {
			var expr AmountExpression
			if err = json.Unmarshal(v.Amount, &expr); err != nil {
				return e, err
			}
			if _, err = s.amount(s.Resolution.Player, expr); err != nil {
				return e, err
			}
			e.Formula = &expr
		}
	}
	return e, nil
}
func (s *State) commitSupport(p *Player, plan SupportPlan, c Command) error {
	r := s.Resolution
	// Pay before any project/release rewards. Keep the physical display slot
	// empty until the normal turn-end refill; do not consume a random draw here.
	if plan.Publish && !contains(p.Hand, plan.ID) {
		slot, err := s.displayProjectSlot(p, plan.ID)
		if err != nil {
			return err
		}
		p.Money -= slot + 1
		if _, err = s.leaveDisplay(slot, false); err != nil {
			return err
		}
		s.log(fmt.Sprintf("%s 支付 %d 钱币，从展示区第 %d 槽支持保护项目 %s", p.Name, slot+1, slot+1, plan.ID))
	}
	if err := s.checkSponsors(); err != nil {
		return err
	}
	d, err := s.definition(plan.ID)
	if err != nil {
		return err
	}
	slot := d.Project.Slots[plan.Tier]
	rewards := []RuntimeEffect{}
	for _, x := range []struct {
		resource string
		n        int
	}{{"conservation", slot.Reward.Conservation}, {"reputation", slot.Reward.Reputation}} {
		if x.n > 0 {
			e := r.effect(plan.ID, "gain", x.n, "")
			e.Resource = x.resource
			rewards = append(rewards, e)
		}
	}
	raws := append([]json.RawMessage{}, slot.Effects...)
	if plan.Publish {
		raws = append(raws, d.Project.OnPublish...)
	}
	for _, raw := range raws {
		e, err := s.projectEffect(plan.ID, raw)
		if err != nil {
			return err
		}
		rewards = append(rewards, e)
	}
	// Release-program 224 also grants a separate conservation point, not just
	// permission to use the same release project again.
	for _, id := range p.Played {
		x, err := s.definition(id)
		if err != nil {
			return err
		}
		if x.Kind == "sponsor" && len(x.Sponsor.Effects) > 0 {
			if id != "224" {
				continue
			}
			if plan.Release != "" {
				e := r.effect("224", "gain", 1, "")
				e.Resource = "conservation"
				rewards = append(rewards, e)
			}
		}
	}
	if plan.Release != "" {
		selected := 0
		if len(c.Enclosures) > 1 {
			return fmt.Errorf("一次放归只能翻空一个标准饲养区")
		}
		if len(c.Enclosures) == 1 {
			selected = c.Enclosures[0]
		}
		if err = s.releaseAnimalWithAllocation(p, plan.Release, selected, c.SourceAllocation); err != nil {
			return err
		}
	}
	if plan.Publish {
		if err = s.publishProject(p, plan); err != nil {
			return err
		}
	}
	ix := slices.IndexFunc(s.Projects, func(q Project) bool { return q.ID == plan.ID })
	s.Projects[ix].Occupied[plan.Tier] = p.ID
	p.Claimed = append(p.Claimed, plan.ID)
	p.Supports = append(p.Supports, ProjectSupport{ID: plan.ID, Row: plan.Row, Tier: plan.Tier, Tag: d.Project.Condition.Tag})
	project := r.effect(plan.ID, "group", 0, "")
	project.Children = rewards
	group := []RuntimeEffect{project}
	if len(p.Bonuses) < len(cubeBonusIDs(p)) {
		group = append(group, r.effect(plan.ID, "project_cube", 1, ""))
	}
	r.Groups = append([][]RuntimeEffect{group}, r.Groups...)
	s.log(fmt.Sprintf("%s 支持原版 %s 第 %d 档；可选择先领项目或方块奖励", p.Name, plan.ID, plan.Tier+1))
	return nil
}
func cubeBonusIDs(p *Player) []string {
	ids := []string{}
	for _, b := range mapFor(p).ProjectBonuses {
		ids = append(ids, b.ID)
	}
	return ids
}
func (s *State) resolveCube(c Command, in *EffectInput) error {
	p := &s.Players[s.Resolution.Player]
	id := c.Choice
	if !contains(in.Cards, id) || contains(p.Bonuses, id) {
		return fmt.Errorf("请选择尚被覆盖的项目方块")
	}
	for _, b := range mapFor(p).ProjectBonuses {
		if b.ID == id {
			es, err := s.mapEffects("项目方块："+trainingLabel(id), b.Immediate, "")
			if err != nil {
				return err
			}
			p.Bonuses = append(p.Bonuses, id)
			s.log(p.Name + " 移走项目方块：" + trainingLabel(id))
			if len(es) == 1 {
				return s.executeEffect(es[0])
			}
			if len(es) > 0 {
				s.Resolution.Groups = append([][]RuntimeEffect{es}, s.Resolution.Groups...)
			}
			return nil
		}
	}
	return fmt.Errorf("未知地图方块")
}
