package game

import (
	"fmt"
	"strings"
)

func additionalAnimalAbility(op string) bool {
	if op == "hypnosis" || op == "venom" || op == "water_affinity" {
		return true
	}
	if op == "constriction" {
		return true
	}
	if op == "pilfering_1" || op == "pilfering_2" {
		return true
	}
	if contains([]string{"scavenging", "peacocking", "glide", "scuba_dive", "marketing", "monkey_gang", "camouflage", "symbiosis"}, op) {
		return true
	}
	if contains([]string{"multiplier_association", "multiplier_building", "multiplier_card", "multiplier_sponsors"}, op) {
		return true
	}
	return contains([]string{"shark_attack", "mark", "trade", "reef_money", "take_card_in_range", "extra_shift", "cut_down", "inventive", "inventive_bear", "inventive_primary", "full_throated", "jumping", "pouch", "digging", "posturing", "perception_4", "assertion", "dominance", "petting_zoo_animal", "action_association", "action_building", "action_cards", "action_sponsors"}, op)
}
func afterActionAbility(op string) bool {
	return op == "mark" || op == "clever" || op == "determination" || strings.HasPrefix(op, "boost_") || strings.HasPrefix(op, "action_")
}

func (s *State) executeAnimalChoiceEffect(e RuntimeEffect) (bool, error) {
	if handled, err := s.executeHypnosis(e); handled || err != nil {
		return handled, err
	}
	if handled, err := s.executePilfer(e); handled || err != nil {
		return handled, err
	}
	if handled, err := s.executeAnimalSearch(e); handled || err != nil {
		return handled, err
	}
	r := s.Resolution
	p := &s.Players[r.Player]
	switch e.Op {
	case "venom":
		return true, s.placeVenom(p, e.Source, e.Amount)
	case "marine_hunter":
		ok, err := s.noAnimalsInHand(p)
		if err != nil {
			return true, err
		}
		if ok {
			s.input("marineHunter", e.Source, e.Amount, nil)
		}
		return true, nil
	case "constriction":
		return true, s.placeConstriction(p, e.Source)
	case "multiplier_association", "multiplier_building", "multiplier_card", "multiplier_sponsors":
		kind := map[string]string{"multiplier_association": "association", "multiplier_building": "build", "multiplier_card": "cards", "multiplier_sponsors": "sponsors"}[e.Op]
		if p.Multipliers == nil {
			p.Multipliers = map[string]int{}
		}
		p.Multipliers[kind]++
	case "shark_attack":
		ids, err := s.sharkTargets(p)
		if err != nil {
			return true, err
		}
		if n := min(e.Amount, len(ids)); n > 0 {
			s.input("sharkAttack", e.Source, n, ids)
		}
	case "mark":
		ids, err := s.markTargets()
		if err != nil {
			return true, err
		}
		if len(ids) > 0 {
			s.input("mark", e.Source, 1, ids)
		}
	case "trade":
		s.input("trade", e.Source, 1, nil)
	case "reef_money":
		return true, s.gain(p, "money", e.Amount)
	case "take_card_in_range":
		s.input("takeInRange", e.Source, 1, nil)
	case "extra_shift":
		s.offerReturnWorker(p)
	case "cut_down":
		return s.executeMapEffect(RuntimeEffect{Op: "sawing", Source: e.Source})
	case "inventive":
		s.gain(p, "x", max(1, e.Amount))
	case "inventive_bear":
		n := 0
		for i := range s.Players {
			icons, err := s.Icons(i)
			if err != nil {
				return true, err
			}
			n += icons["bear"]
		}
		s.gain(p, "x", min(3, n))
	case "inventive_primary":
		icons, err := s.Icons(p.ID)
		if err != nil {
			return true, err
		}
		n := 0
		for _, t := range []int{1, 3, 5} {
			if icons["primate"] >= t {
				n++
			}
		}
		s.gain(p, "x", n)
	case "full_throated":
		return true, s.gain(p, "worker", 1)
	case "jumping":
		s.gain(p, "money", e.Amount)
		if len(s.Players) > 1 {
			s.advanceBreak(p, e.Amount)
		}
	case "petting_zoo_animal":
		icons, err := s.Icons(p.ID)
		if err != nil {
			return true, err
		}
		s.gain(p, "appeal", 3*icons["petting"])
	case "water_affinity":
		for _, building := range p.Enclosures {
			if building.Kind == "petting_zoo" && building.Spaces[e.Source] > 0 && terrainNeighborCount(p, building.Cells, "water") > 0 {
				return true, s.gain(p, "appeal", e.Amount)
			}
		}
	case "pouch":
		s.input("animalPouch", e.Source, e.Amount, nil)
	case "digging":
		s.input("digging", e.Source, e.Amount, nil)
	case "posturing":
		s.input("posturing", e.Source, e.Amount, []string{"kiosk", "pavilion"})
	case "perception_4":
		cards := []string{}
		for i := 0; i < 4; i++ {
			if id := s.draw(); id != "" {
				cards = append(cards, id)
			}
		}
		if len(cards) > 0 {
			s.input("perception", e.Source, min(2, len(cards)), cards)
		}
	case "assertion", "dominance":
		// Even an empty result reveals which projects cannot be in opponents'
		// hands. BGA treats opening this search as an information boundary.
		s.InformationVersion++
		ids := []string{}
		for _, id := range s.UnusedProjects {
			d, err := s.definition(id)
			if err != nil {
				return true, err
			}
			if e.Op == "assertion" || d.Project.Condition.Tag == "primate" {
				ids = append(ids, id)
			}
		}
		if len(ids) > 0 {
			s.input("unusedProject", e.Source, 1, ids)
		}
	case "action_association", "action_building", "action_cards", "action_sponsors":
		kind := map[string]string{"action_association": "association", "action_building": "build", "action_cards": "cards", "action_sponsors": "sponsors"}[e.Op]
		s.input("extraAction", e.Source, 1, []string{"skip", "only:" + kind})
	default:
		return false, nil
	}
	return true, nil
}

func (s *State) animalChoiceInput(c Command, in *EffectInput) (bool, error) {
	if in.Kind == "venomRepair" {
		return true, s.resolveVenomRepair(c, in)
	}
	if handled, err := s.hypnosisInput(c, in); handled || err != nil {
		return handled, err
	}
	if handled, err := s.pilferInput(c, in); handled || err != nil {
		return handled, err
	}
	if handled, err := s.animalSearchInput(c, in); handled || err != nil {
		return handled, err
	}
	r := s.Resolution
	p := &s.Players[r.Player]
	switch in.Kind {
	case "sharkAttack":
		return true, s.sharkAttack(p, c, in)
	case "mark":
		return true, s.placeMark(p, c)
	case "trade":
		switch c.Choice {
		case "skip":
		case "xForMoney":
			if p.X < 1 {
				return true, fmt.Errorf("交换需要至少1枚X")
			}
			p.X--
			p.Money += 5
		case "moneyForX":
			if p.Money < 5 || p.X >= 5 {
				return true, fmt.Errorf("交换需要5钱币及一个空X位置")
			}
			p.Money -= 5
			p.X++
		default:
			return true, fmt.Errorf("请选择一种交换方向或跳过")
		}
		return true, nil
	case "animalPouch":
		if err := selectedCards(c.Cards, p.Hand, in.Count, false); err != nil {
			return true, err
		}
		if p.Tucked == nil {
			p.Tucked = map[string][]string{}
		}
		for _, id := range c.Cards {
			p.Hand = remove(p.Hand, id)
			p.Tucked[in.Source] = append(p.Tucked[in.Source], id)
		}
		s.gain(p, "appeal", 2*len(c.Cards))
		return true, nil
	case "digging":
		if c.Choice == "skip" {
			return true, nil
		}
		if c.Choice == "display" {
			if len(c.Slots) != 1 {
				return true, fmt.Errorf("请选择1张展示区卡牌")
			}
			i := c.Slots[0]
			if i < 0 || i >= len(s.Display) || s.Display[i] == "" {
				return true, fmt.Errorf("展示区卡牌位置无效")
			}
			if _, err := s.leaveDisplay(i, true); err != nil {
				return true, err
			}
			if err := s.refillChecked(false); err != nil {
				return true, err
			}
		} else if c.Choice == "hand" {
			if err := selectedCards(c.Cards, p.Hand, 1, true); err != nil {
				return true, err
			}
			p.Hand = remove(p.Hand, c.Cards[0])
			s.Discard = append(s.Discard, c.Cards[0])
			s.gain(p, "draw", 1)
		} else {
			return true, fmt.Errorf("刨挖须选择手牌或展示区换牌")
		}
		if in.Count > 1 {
			s.input("digging", in.Source, in.Count-1, nil)
		}
		return true, nil
	case "posturing":
		before := len(r.Groups)
		if err := s.freeBuilding(p, c, in.Cards); err != nil {
			return true, err
		}
		if c.Choice != "skip" && in.Count > 1 {
			next := r.effect(in.Source, "posturing", in.Count-1, "")
			at := len(r.Groups) - before
			tail := append([][]RuntimeEffect{}, r.Groups[at:]...)
			r.Groups = append(r.Groups[:at], []RuntimeEffect{next})
			r.Groups = append(r.Groups, tail...)
		}
		return true, nil
	case "perception":
		if err := selectedCards(c.Cards, in.Cards, in.Count, true); err != nil {
			return true, err
		}
		p.Hand = append(p.Hand, c.Cards...)
		for _, id := range in.Cards {
			if !contains(c.Cards, id) {
				s.Discard = append(s.Discard, id)
			}
		}
		return true, nil
	case "unusedProject":
		if c.Choice == "skip" {
			return true, nil
		}
		if !contains(in.Cards, c.Choice) || !contains(s.UnusedProjects, c.Choice) {
			return true, fmt.Errorf("请选择尚未入局的基础项目")
		}
		s.UnusedProjects = remove(s.UnusedProjects, c.Choice)
		p.Hand = append(p.Hand, c.Choice)
		return true, nil
	default:
		return false, nil
	}
}
