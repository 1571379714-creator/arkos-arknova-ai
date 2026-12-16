package game

import (
	"fmt"
	"slices"
)

type SupportPlan struct {
	ID      string    `json:"id"`
	Tier    int       `json:"tier"`
	Row     string    `json:"row"`
	Publish bool      `json:"publish"`
	Metric  int       `json:"metric"`
	Release string    `json:"release,omitempty"`
	Reward  Resources `json:"reward"`
}

// CheckSupport checks the actual card metric and selected printed slot. It
// deliberately has no rewards or other side effects; worker/budget checks are
// performed by the enclosing Association action before it commits the plan.
func (s *State) CheckSupport(player int, id string, tier int, animal string) (SupportPlan, error) {
	return s.checkSupportWithBonus(player, id, tier, animal, false)
}
func (s *State) checkSupportWithBonus(player int, id string, tier int, animal string, bonus bool) (SupportPlan, error) {
	return s.checkSupportWithSubstitutions(player, id, tier, animal, bonus, nil)
}
func (s *State) checkSupportWithSubstitutions(player int, id string, tier int, animal string, bonus bool, sources []string) (SupportPlan, error) {
	plan := SupportPlan{ID: id, Tier: tier, Row: "published"}
	if player < 0 || player >= len(s.Players) {
		return plan, fmt.Errorf("无效玩家")
	}
	p := &s.Players[player]
	d, err := s.definition(id)
	if err != nil {
		return plan, err
	}
	if d.Kind != "project" && d.Kind != "baseProject" {
		return plan, fmt.Errorf("%s 不是保护项目", id)
	}
	if tier < 0 || tier >= len(d.Project.Slots) {
		return plan, fmt.Errorf("项目档位无效")
	}
	ix := slices.IndexFunc(s.Projects, func(q Project) bool { return q.ID == id })
	if ix < 0 {
		if !contains(p.Hand, id) {
			if _, err := s.displayProjectSlot(p, id); err != nil {
				return plan, err
			}
		}
		plan.Publish = true
	} else {
		q := s.Projects[ix]
		plan.Row = q.Row
		if tier >= len(q.Occupied) || q.Occupied[tier] != -1 {
			return plan, fmt.Errorf("该档位已占用或被人数规则封闭")
		}
	}
	if (bonus || len(sources) > 0) && plan.Row != "base" {
		return plan, fmt.Errorf("图标替代仅能用于协会板图下方基础保护项目排")
	}
	seen := map[string]bool{}
	for _, source := range sources {
		if seen[source] || !contains([]string{"215", "218"}, source) || !contains(p.Played, source) || p.CardTokens[source] < 1 {
			return plan, fmt.Errorf("每张繁育赞助商每次至多花1枚仍在牌上的标记")
		}
		seen[source] = true
	}
	claimed := contains(p.Claimed, id)
	for _, q := range p.Supports {
		if q.ID == id {
			claimed = true
		}
	}
	if claimed {
		repeat := false
		for _, sponsor := range d.Project.RepeatWith {
			if contains(p.Played, sponsor) {
				repeat = true
			}
		}
		if !repeat {
			return plan, fmt.Errorf("你已经支持过该项目")
		}
	}
	slot := d.Project.Slots[tier]
	plan.Reward = slot.Reward
	if d.Project.Condition.Type == "release_animal" {
		if contains(p.Rescued, animal) {
			return plan, fmt.Errorf("救护槽中的动物不能放归")
		}
		if !contains(p.Played, animal) {
			return plan, fmt.Errorf("请指定园内可放归的动物")
		}
		a, e := s.definition(animal)
		if e != nil {
			return plan, e
		}
		if a.Kind != "animal" || !contains(a.Animal.Tags, d.Project.Condition.Tag) {
			return plan, fmt.Errorf("动物不具有放归项目所需的图标")
		}
		if slot.Condition.Type != "animal_printed_standard_size_in" || !contains(slot.Condition.Values, a.Animal.Size) {
			return plan, fmt.Errorf("本档要求印刷饲养区需求属于 %v，不能以实际建成饲养区替代", slot.Condition.Values)
		}
		plan.Release = animal
		plan.Metric = a.Animal.Size
		return plan, nil
	}
	plan.Metric, err = s.metric(player, d.Project.Condition)
	if err != nil {
		return plan, err
	}
	plan.Metric += len(sources)
	if d.Project.Condition.Type == "exists_animal_with_matching_partner" && plan.Metric == 0 {
		return plan, fmt.Errorf("需要一张类别符合且洲别匹配自己合作动物园的实际动物")
	}
	if bonus {
		if plan.Row != "base" {
			return plan, fmt.Errorf("此奖励板块仅能用于协会板图基础保护项目排")
		}
		if !p.hasBonus("base_project_requirement_icon_1") {
			return plan, fmt.Errorf("没有可用的基础保护项目图标奖励板块")
		}
		plan.Metric++
	}
	if plan.Metric < d.Project.Condition.Minimum {
		return plan, fmt.Errorf("项目需要至少 %d 枚图标", d.Project.Condition.Minimum)
	}
	switch slot.Condition.Type {
	case "metric_at_least":
		if plan.Metric < slot.Condition.Minimum {
			return plan, fmt.Errorf("本档需要计数 %d，目前 %d", slot.Condition.Minimum, plan.Metric)
		}
	case "same_as_card":
	default:
		return plan, fmt.Errorf("尚未实现项目档位条件 %s", slot.Condition.Type)
	}
	return plan, nil
}

// The Association face is locked when its action starts. A mid-action upgrade
// must not retroactively allow playing a display project with Association I.
func (s *State) displayProjectSlot(p *Player, id string) (int, error) {
	upgraded := false
	for _, a := range p.Actions {
		if a.Kind == "association" {
			upgraded = a.Upgraded
		}
	}
	if r := s.Resolution; r != nil && r.Player == p.ID && r.Action == "association" {
		upgraded = r.Upgraded
	}
	if !upgraded {
		return -1, fmt.Errorf("从展示区支持保护项目需要协会 II")
	}
	i := slices.Index(s.Display, id)
	if i < 0 || id == "" || i >= ReputationRange(p.Reputation) {
		return -1, fmt.Errorf("保护项目不在手牌、已公布项目或声望范围内")
	}
	if p.Money < i+1 {
		return -1, fmt.Errorf("钱币不足以支付展示区保护项目的 %d 钱币槽位费用", i+1)
	}
	return i, nil
}

// Standard enclosures have occupied faces, not permanent animal-to-enclosure
// ownership. Release therefore frees the smallest suitable occupied enclosure,
// even if the released animal originally entered a different one (or flocked).
func (s *State) releaseAnimal(p *Player, id string, selected int) error {
	return s.releaseAnimalWithAllocation(p, id, selected, nil)
}

func (s *State) releaseAnimalWithAllocation(p *Player, id string, selected int, allocation map[int]int) error {
	d, err := s.definition(id)
	if err != nil {
		return err
	}
	if d.Kind != "animal" || !contains(p.Played, id) {
		return fmt.Errorf("没有可放归动物")
	}
	if contains(p.Rescued, id) {
		return fmt.Errorf("救护槽中的动物不能放归")
	}
	if err = s.freeAnimalSpace(p, d, selected, allocation, 0); err != nil {
		return err
	}
	p.Played = remove(p.Played, id)
	s.Discard = append(s.Discard, p.Tucked[id]...)
	delete(p.Tucked, id)
	s.Discard = append(s.Discard, id)
	// Only printed appeal is lost; immediate ability rewards are never rewound.
	p.Appeal = max(0, p.Appeal-d.Animal.Appeal)
	s.log(fmt.Sprintf("%s 放归 %s，失去印刷魅力 %d", p.Name, id, d.Animal.Appeal))
	return nil
}

func (s *State) publishProject(p *Player, plan SupportPlan) error {
	d, err := s.definition(plan.ID)
	if err != nil {
		return err
	}
	p.Hand = remove(p.Hand, plan.ID)
	q := Project{ID: plan.ID, Name: d.Name, Row: "published", Tag: d.Project.Condition.Tag, Occupied: []int{-1, -1, -1}}
	for _, slot := range d.Project.Slots {
		q.Thresholds = append(q.Thresholds, slot.Condition.Minimum)
		q.Rewards = append(q.Rewards, slot.Reward.Conservation)
	}
	s.Projects = append([]Project{q}, s.Projects...)
	limit := max(2, len(s.Players))
	n := 0
	for i := 0; i < len(s.Projects); i++ {
		if s.Projects[i].Row == "published" {
			n++
			if n > limit {
				s.Discard = append(s.Discard, s.Projects[i].ID)
				s.Projects = append(s.Projects[:i], s.Projects[i+1:]...)
				i--
			}
		}
	}
	return nil
}
