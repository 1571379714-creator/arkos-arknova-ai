package game

import "fmt"

// These are the five choices printed on Map 9. The selected reward is not
// consumed: each separately removed continent marker has all five choices.
func (s *State) offerContinentReward(p *Player, tag string) error {
	x := specialFor(p)
	if x.ID != "geographical_zoo" {
		return fmt.Errorf("当前地图没有洲区标记")
	}
	choices := []string{}
	for _, area := range x.ContinentAreas {
		if !contains(p.ClaimedContinents, area.Continent) && (tag == "" || tag == area.Continent) {
			choices = append(choices, area.Continent)
		}
	}
	if len(choices) > 0 {
		s.input("continentReward", "地图9", 1, choices)
	}
	return nil
}
func (s *State) chooseContinentReward(p *Player, c Command, in *EffectInput) error {
	if c.Choice == "skip" {
		return nil
	}
	if !contains(in.Cards, c.Target) || contains(p.ClaimedContinents, c.Target) {
		return fmt.Errorf("请选择尚未领取的本次合格洲区")
	}
	var fs []MapEffect
	switch c.Choice {
	case "reputation_1":
		fs = []MapEffect{{Op: "gain", Resource: "reputation", Count: 1}}
	case "money_4":
		fs = []MapEffect{{Op: "gain", Resource: "money", Count: 4}}
	case "appeal_2":
		fs = []MapEffect{{Op: "gain", Resource: "appeal", Count: 2}}
	case "clever_1":
		fs = []MapEffect{{Op: "optional_move_action_card", Count: 1}}
	case "free_kiosk_or_pavilion":
		fs = []MapEffect{{Op: "optional_choose_and_build", Choices: []string{"kiosk", "pavilion"}, Count: 1}}
	default:
		return fmt.Errorf("请选择地图印刷的五种洲区奖励之一")
	}
	p.ClaimedContinents = append(p.ClaimedContinents, c.Target)
	if len(p.ClaimedContinents) == 5 {
		fs = append(fs, MapEffect{Op: "gain", Resource: "conservation", Count: 1})
	}
	s.log(p.Name + " 移除" + trainingLabel(c.Target) + "洲区标记；选择" + trainingLabel(c.Choice))
	return s.queueMapEffects("洲区："+trainingLabel(c.Target), fs)
}
func (s *State) queueContinentTriggers(p *Player, d Definition, c Command) error {
	x := specialFor(p)
	if x.ID != "geographical_zoo" || c.Mode == "flock" {
		return nil
	}
	used := map[string]bool{}
	for _, b := range p.Enclosures {
		_, allocated := c.Allocation[b.ID]
		if !allocated && !contains(c.Enclosures, b.ID) {
			continue
		}
		for _, h := range b.Cells {
			used[fmt.Sprintf("%d,%d", h.Q, h.R)] = true
		}
	}
	group := []RuntimeEffect{}
	for _, area := range x.ContinentAreas {
		if !contains(d.Animal.Tags, area.Continent) || contains(p.ClaimedContinents, area.Continent) {
			continue
		}
		for _, cell := range area.Cells {
			if used[cell] {
				group = append(group, s.Resolution.effect("地图9", "continent_marker", 1, area.Continent))
				break
			}
		}
	}
	if len(group) > 0 {
		if len(s.Resolution.Groups) == 0 {
			s.Resolution.Groups = append(s.Resolution.Groups, group)
		} else {
			s.Resolution.Groups[0] = append(s.Resolution.Groups[0], group...)
		}
	}
	return nil
}
