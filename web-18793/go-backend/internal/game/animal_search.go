package game

import (
	"fmt"
	"strconv"
	"strings"
)

// Searches hold examined cards outside the source pile until the whole search
// finishes. Recycling can therefore never examine the same physical card twice.
func (s *State) searchPrimate(p *Player) error {
	misses := []string{}
	limit := len(s.Deck) + len(s.Discard)
	revealed := []string{}
	for i := 0; i < limit; i++ {
		id := s.draw()
		if id == "" {
			break
		}
		revealed = append(revealed, id)
		d, err := s.definition(id)
		if err != nil {
			return err
		}
		n := d.Sponsor.ProvidedIcons["primate"]
		for _, tag := range d.Animal.Tags {
			if canonicalTag(tag) == "primate" {
				n++
			}
		}
		if n > 0 {
			p.Hand = append(p.Hand, id)
			break
		}
		misses = append(misses, id)
	}
	s.Deck = append(s.Deck, misses...)
	if len(revealed) > 0 {
		s.InformationVersion++
	}
	s.log(fmt.Sprintf("%s 猴子帮公开翻到 %v；首张灵长类图标牌入手，其余依序置底", p.Name, revealed))
	return nil
}

func (s *State) executeAnimalSearch(e RuntimeEffect) (bool, error) {
	r := s.Resolution
	p := &s.Players[r.Player]
	switch e.Op {
	case "camouflage":
		p.Camouflages = append(p.Camouflages, e.Source)
		s.log(p.Name + " 获得一次伪装机会：可供本回合稍后一张动物忽略一个前置条件")
	case "symbiosis":
		return true, s.openSymbiosis(e.Source, []string{e.Source})
	case "scavenging":
		s.shuffle(s.Discard)
		n := min(e.Amount, len(s.Discard))
		if n > 0 {
			cards := append([]string{}, s.Discard[:n]...)
			s.Discard = s.Discard[n:]
			s.input("scavenging", e.Source, 1, cards)
		}
	case "peacocking":
		s.input("freeBuilding", e.Source, 1, []string{"large_bird_aviary"})
	case "marketing":
		s.input("marketing", e.Source, 1, nil)
	case "monkey_gang":
		return true, s.searchPrimate(p)
	case "glide":
		s.input("glide", e.Source, e.Amount, nil)
	case "glide_reward":
		s.input("glideReward", e.Source, 1, nil)
	case "scuba_dive":
		icons, err := s.Icons(p.ID)
		if err != nil {
			return true, err
		}
		return true, s.revealSponsorChoices(e.Source, icons["sea_animal"]+icons["reptile"])
	default:
		return false, nil
	}
	return true, nil
}

func (s *State) revealSponsorChoices(source string, count int) error {
	s.Revealed = []string{}
	candidates := []string{}
	for i := 0; i < count; i++ {
		id := s.draw()
		if id == "" {
			break
		}
		d, err := s.definition(id)
		if err != nil {
			return err
		}
		s.Revealed = append(s.Revealed, id)
		if d.Kind == "sponsor" {
			candidates = append(candidates, id)
		}
	}
	s.log(fmt.Sprintf("%s 的%s公开翻牌 %v；选择其中1张赞助商，其余弃置，不触发冲浪", s.Players[s.Resolution.Player].Name, source, s.Revealed))
	if len(candidates) > 0 {
		s.input("scubaDive", source, 1, candidates)
	} else {
		s.Discard = append(s.Discard, s.Revealed...)
		s.Revealed = nil
	}
	return nil
}

func (s *State) animalSearchInput(c Command, in *EffectInput) (bool, error) {
	r := s.Resolution
	p := &s.Players[r.Player]
	switch in.Kind {
	case "symbiosis":
		if !contains(in.Cards, c.Choice) {
			return true, fmt.Errorf("共生须选另一只园内海洋动物的一项普通能力")
		}
		bits := strings.Split(c.Choice, ":")
		if len(bits) != 2 || bits[0] == in.Source || !contains(p.Played, bits[0]) || contains(p.Rescued, bits[0]) {
			return true, fmt.Errorf("共生对象不可用")
		}
		d, err := s.definition(bits[0])
		if err != nil {
			return true, err
		}
		i, err := strconv.Atoi(bits[1])
		abilities := s.animalAbilities(d)
		if err != nil || i < 0 || i >= len(abilities) || !contains(d.Animal.Tags, "sea_animal") {
			return true, fmt.Errorf("共生能力选项无效")
		}
		a := abilities[i]
		if a.Type == "symbiosis" {
			if contains(in.CopyTrail, bits[0]) {
				return true, fmt.Errorf("同一条共生复制链不能重复选择已使用的共生")
			}
			trail := append(append([]string{}, in.CopyTrail...), bits[0])
			return true, s.openSymbiosis(in.Source, trail)
		}
		if !abilitySupported(a) {
			return true, fmt.Errorf("共生目标%s尚未接入，不能跳过", a.Type)
		}
		e := r.effect(in.Source, a.Type, a.Number(), a.Text())
		s.log(fmt.Sprintf("%s 的共生%s复制%s的%s；能力由%s执行", p.Name, in.Source, bits[0], trainingLabel(a.Type), in.Source))
		if afterActionAbility(a.Type) {
			r.After = append(r.After, e)
			return true, nil
		}
		return true, s.executeEffect(e)
	case "scavenging", "scubaDive":
		if err := selectedCards(c.Cards, in.Cards, 1, true); err != nil {
			return true, err
		}
		id := c.Cards[0]
		from := in.Cards
		if in.Kind == "scubaDive" {
			from = s.Revealed
		}
		for _, other := range from {
			if other != id {
				s.Discard = append(s.Discard, other)
			}
		}
		p.Hand = append(p.Hand, id)
		if in.Kind == "scubaDive" {
			s.Revealed = nil
		}
		s.log(p.Name + " 完成" + trainingLabel(in.Kind) + "，取得1张牌")
	case "glide":
		if err := selectedCards(c.Cards, p.Hand, in.Count, false); err != nil {
			return true, err
		}
		n := 0
		for _, id := range c.Cards {
			d, err := s.definition(id)
			if err != nil {
				return true, err
			}
			n += d.Sponsor.ProvidedIcons["sea_animal"]
			for _, tag := range d.Animal.Tags {
				if canonicalTag(tag) == "sea_animal" {
					n++
				}
			}
			p.Hand = remove(p.Hand, id)
			s.Discard = append(s.Discard, id)
		}
		rewards := []RuntimeEffect{}
		for i := 0; i < n; i++ {
			rewards = append(rewards, r.effect(in.Source, "glide_reward", 1, ""))
		}
		if len(rewards) > 0 {
			r.Groups = append([][]RuntimeEffect{rewards}, r.Groups...)
		}
		s.log(fmt.Sprintf("%s 滑翔弃%d张，共%d个海洋图标，分别选择奖励", p.Name, len(c.Cards), n))
	case "glideReward":
		switch c.Choice {
		case "reputation":
			return true, s.gain(p, "reputation", 1)
		case "appeal":
			return true, s.gain(p, "appeal", 2)
		case "kiosk":
			s.input("freeBuilding", in.Source, 1, []string{"kiosk"})
		default:
			return true, fmt.Errorf("每个海洋图标选择1声望、2魅力或免费贩售亭")
		}
	default:
		return false, nil
	}
	return true, nil
}
