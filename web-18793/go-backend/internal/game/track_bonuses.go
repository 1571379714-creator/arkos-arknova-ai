package game

import (
	"fmt"
	"strconv"
)

// IDs are internal names for physical tiles, not invented cards. The shared
// pool contains one of each; the printed money alternative is never a tile.
var baseTrackTiles = []string{"reputation_2", "x_tokens_3", "standard_enclosure_3", "draw_cards_3", "money_10", "multiplier_1", "university_1", "partner_zoo_1", "marketing"}
var marineTrackTiles = []string{"ignore_animal_requirements_3", "base_project_requirement_icon_1", "extra_shift_1", "posturing_3", "adaptation_3", "snap_and_hand_limit_1"}

func (s *State) setupTrackBonuses() {
	pool := append([]string{}, baseTrackTiles...)
	if s.Ruleset == "marine" {
		pool = append(pool, marineTrackTiles...)
	}
	s.shuffle(pool)
	s.BonusTiles = map[string][]string{"5": append([]string{}, pool[:2]...), "8": append([]string{}, pool[2:4]...)}
	if s.Ruleset == "marine" {
		s.BonusTiles["reputation"] = []string{pool[4]}
	}
}

func (p *Player) hasBonus(id string) bool {
	return contains(p.BonusTiles, id) && !contains(p.UsedBonusTiles, id)
}
func (p *Player) spendBonus(id string) error {
	if !p.hasBonus(id) {
		return fmt.Errorf("没有可用的奖励板块 %s", trainingLabel(id))
	}
	p.UsedBonusTiles = append(p.UsedBonusTiles, id)
	return nil
}

// A bonus interrupts both the action continuation and remaining track choices.
// Keeping the latter on the child prevents a second milestone from being
// selected before all effects of the first selected reward have resolved.
func (s *State) beginTrackBonus(player int, tail []Choice) {
	if s.Resolution != nil {
		s.ResolutionStack = append(s.ResolutionStack, s.Resolution)
	}
	s.Resolution = &Resolution{Player: player, Action: "track_bonus", Phase: "after", Closed: true, ReturnPending: tail}
	s.Pending = nil
}
func (s *State) chooseTrackBonus(c Command) error {
	if len(s.Pending) == 0 || s.Pending[0].Player != c.Player {
		return fmt.Errorf("须先完成当前玩家的轨道奖励")
	}
	q := s.Pending[0]
	key := strconv.Itoa(q.Count)
	fallback := "money"
	if q.Kind == "reputationBonus" {
		key = "reputation"
		fallback = "appeal"
	}
	if c.Choice != fallback && !contains(s.BonusTiles[key], c.Choice) {
		return fmt.Errorf("奖励板块已被领取或不属于此处轨道")
	}
	tail := append([]Choice{}, s.Pending[1:]...)
	s.beginTrackBonus(c.Player, tail)
	p := &s.Players[c.Player]
	if c.Choice == fallback {
		n := 5
		if fallback == "appeal" {
			n = 1
		}
		s.log(p.Name + " 领取轨道固定奖励：" + trainingLabel(fallback))
		return s.gain(p, fallback, n)
	}
	s.BonusTiles[key] = remove(s.BonusTiles[key], c.Choice)
	p.BonusTiles = append(p.BonusTiles, c.Choice)
	s.log(p.Name + " 领取公共奖励板块：" + trainingLabel(c.Choice) + "；公共位置不补片")
	switch c.Choice {
	case "ignore_animal_requirements_3", "base_project_requirement_icon_1", "extra_shift_1":
		return nil
	case "marketing":
		if s.Ruleset == "marine" {
			return nil
		}
	case "snap_and_hand_limit_1":
		return s.executeEffect(s.Resolution.effect(c.Choice, "snapping_1", 1, ""))
	}
	p.UsedBonusTiles = append(p.UsedBonusTiles, c.Choice)
	return s.executeTrackTile(c.Choice)
}
func (s *State) executeTrackTile(id string) error {
	r := s.Resolution
	p := &s.Players[r.Player]
	switch id {
	case "money_10":
		return s.gain(p, "money", 10)
	case "reputation_2":
		return s.gain(p, "reputation", 2)
	case "x_tokens_3":
		return s.gain(p, "x", 3)
	case "standard_enclosure_3":
		s.input("freeBuilding", id, 1, []string{"standard_3"})
	case "draw_cards_3":
		for i := 0; i < 3; i++ {
			r.Groups = append(r.Groups, []RuntimeEffect{r.effect(id, "take_in_range", 1, "")})
		}
	case "university_1", "partner_zoo_1":
		kind := "university"
		if id == "partner_zoo_1" {
			kind = "partner"
		}
		choices := s.developmentOptions(p, kind)
		if len(choices) == 0 {
			// v28: taking this physical tile is still legal without a current
			// board target. It is spent, without a replacement tile or money.
			s.log(p.Name + " 领取" + trainingLabel(id) + "；当前没有合法目标，板块已消耗，不代换其他收益")
			return nil
		}
		s.input("free_"+kind, id, 1, choices)
	case "multiplier_1":
		s.input("attachMultiplier", id, 1, ActionKinds)
	case "marketing":
		s.input("marketing", id, 1, nil)
	case "extra_shift_1":
		s.offerReturnWorker(p)
	case "posturing_3":
		for i := 0; i < 3; i++ {
			e := r.effect(id, "free_build_choice", 1, "")
			e.Children = []RuntimeEffect{{Tag: "kiosk"}, {Tag: "pavilion"}}
			r.Groups = append(r.Groups, []RuntimeEffect{e})
		}
	case "adaptation_3":
		return s.executeEffect(r.effect(id, "adapt", 3, ""))
	default:
		return fmt.Errorf("奖励板块 %s 的使用时点尚未接入", id)
	}
	return nil
}
func (s *State) useTrackTile(c Command) error {
	if s.Active != c.Player || s.Phase != "playing" || s.InBreak {
		return fmt.Errorf("灰色奖励板块只能在自己的行动回合使用")
	}
	for _, q := range s.Pending {
		if q.Player != c.Player {
			return fmt.Errorf("须先完成其他玩家的中断选择")
		}
	}
	if !contains([]string{"marketing", "extra_shift_1"}, c.Choice) {
		return fmt.Errorf("此片须随对应动物或项目提交使用")
	}
	if err := s.Players[c.Player].spendBonus(c.Choice); err != nil {
		return err
	}
	beforeAction := s.Resolution == nil && len(s.Pending) == 0
	s.beginTrackBonus(c.Player, append([]Choice{}, s.Pending...))
	if beforeAction {
		s.Resolution.Action = "pre_action_bonus"
	}
	return s.executeTrackTile(c.Choice)
}
func (s *State) bonusInput(c Command, in *EffectInput) (bool, error) {
	p := &s.Players[s.Resolution.Player]
	switch in.Kind {
	case "attachMultiplier":
		if !contains(ActionKinds, c.Target) {
			return true, fmt.Errorf("请选择放置双重的行动卡")
		}
		if p.Multipliers == nil {
			p.Multipliers = map[string]int{}
		}
		p.Multipliers[c.Target]++
		if in.Count > 1 {
			s.input("attachMultiplier", in.Source, in.Count-1, ActionKinds)
		}
		return true, nil
	case "marketing":
		if c.Choice == "skip" {
			return true, nil
		}
		return true, s.playPaidSponsor(c, in.Source)
	}
	return false, nil
}
