package game

import (
	"fmt"
	"strings"
)

var animalUniversityTags = []string{"bird", "predator", "primate", "herbivore", "reptile", "sea_animal"}

func (s *State) animalUniversityAvailable(p *Player, target string) error {
	return s.animalUniversityAvailableFrom(p, target, false)
}
func (s *State) animalUniversityAvailableFrom(p *Player, target string, fromSupply bool) error {
	if s.Ruleset != "marine" || !strings.HasPrefix(target, "animal:") || !contains(animalUniversityTags, strings.TrimPrefix(target, "animal:")) {
		return fmt.Errorf("这不是本规则集中的动物类大学")
	}
	if len(p.Universities) >= 3 {
		return fmt.Errorf("大学槽位已满")
	}
	for _, u := range p.Universities {
		if !fromSupply && strings.HasPrefix(u, "animal:") {
			return fmt.Errorf("普通大学任务每人最多取得1所动物类大学")
		}
	}
	for _, other := range s.Players {
		if contains(other.Universities, target) {
			return fmt.Errorf("所选动物类大学已被取走，实体板块只有一枚")
		}
		if !fromSupply && other.Used["university:animal"] > 0 {
			return fmt.Errorf("通用大学指示牌本轮已被领取，须等休息归还")
		}
	}
	return nil
}

func (s *State) takeAnimalUniversity(p *Player, target string) error {
	return s.takeAnimalUniversityFrom(p, target, false)
}
func (s *State) takeAnimalUniversityFrom(p *Player, target string, fromSupply bool) error {
	if err := s.animalUniversityAvailableFrom(p, target, fromSupply); err != nil {
		return err
	}
	if s.Resolution == nil {
		return fmt.Errorf("大学领取须有完整结算上下文")
	}
	before, err := s.Icons(p.ID)
	if err != nil {
		return err
	}
	p.Universities = append(p.Universities, target)
	if !fromSupply {
		p.Used["university:animal"] = 1
	}
	r := s.Resolution
	outer := r.Groups
	r.Groups = nil
	if err = s.queueIconTriggers(p, before); err != nil {
		return err
	}
	group := []RuntimeEffect{}
	for _, g := range r.Groups {
		group = append(group, g...)
	}
	for _, f := range s.developmentFacts(p, "university") {
		// The acquired university already changes the map12 strength mask.
		if f.Op == "mask_next_action_strength" {
			continue
		}
		es, e := s.mapEffects("大学槽位奖励", []MapEffect{f}, "")
		if e != nil {
			return e
		}
		group = append(group, es...)
	}
	group = append(group, r.effect(target, "university_search", 1, strings.TrimPrefix(target, "animal:")))
	r.Groups = append([][]RuntimeEffect{group}, outer...)
	if fromSupply {
		s.log(p.Name + " 通过协会1 II从板外取得" + trainingLabel(target) + "，不消耗通用指示牌；图标永久保留")
	} else {
		s.log(p.Name + " 取得" + trainingLabel(target) + "，通用指示牌移至协会板图旁；图标永久保留")
	}
	return nil
}

func (s *State) universitySearch(tag string) error {
	if !contains(animalUniversityTags, tag) {
		return fmt.Errorf("大学搜牌类型无效")
	}
	p := &s.Players[s.Resolution.Player]
	rejected, revealed := []string{}, []string{}
	// The published university paragraph doesn't settle searching past an
	// exhausted deck. Do not silently import another search ability's recycling.
	limit := len(s.Deck)
	for i := 0; i < limit; i++ {
		id := s.draw()
		if id == "" {
			break
		}
		if i == 0 {
			s.InformationVersion++
		}
		d, err := s.definition(id)
		if err != nil {
			return err
		}
		revealed = append(revealed, id)
		match := d.Kind == "sponsor" && d.Sponsor.ProvidedIcons[tag] > 0 || d.Kind == "animal" && contains(d.Animal.Tags, tag)
		if match {
			p.Hand = append(p.Hand, id)
			s.Deck = append(s.Deck, rejected...)
			s.log(fmt.Sprintf("%s 大学搜牌公开%v，首张%s图标牌%s入手，其余依原序放回牌库底，不触发冲浪", p.Name, revealed, trainingLabel(tag), id))
			return nil
		}
		rejected = append(rejected, id)
	}
	// v27 provisional policy: search one current-deck pass without recycling
	// the discard. With no hit, restore its order and finish the optional search.
	s.Deck = append(s.Deck, rejected...)
	s.log(fmt.Sprintf("%s 大学搜牌公开%v，当前牌库没有%s图标；不取得牌，依原序归还，不洗弃牌", p.Name, revealed, trainingLabel(tag)))
	return nil
}

func (s *State) associationUniversityOptions(p *Player) []string {
	options := []string{}
	fromSupply := s.associationUsesSupply(p, "university")
	for _, id := range []string{"hand", "science", "reputation"} {
		if s.universityAvailable(p, id, fromSupply) == nil {
			options = append(options, id)
		}
	}
	for _, tag := range animalUniversityTags {
		if s.animalUniversityAvailableFrom(p, "animal:"+tag, fromSupply) == nil {
			options = append(options, "animal:"+tag)
		}
	}
	return options
}
