package game

import "fmt"

func (s *State) personSponsors() []string {
	x := specialFor(&Player{MapID: "14"})
	ids := append([]string{}, x.People.Base...)
	if s.Ruleset == "marine" {
		ids = append(ids, x.People.Marine...)
	}
	if contains(s.Options.PromoPacks, "dice-tower-2024") {
		for _, card := range promoCards() {
			if card.Kind != "sponsor" || !contains(s.Options.PromoPacks, card.PromoPack) {
				continue
			}
			d, err := s.definition(card.ID)
			if err == nil && d.Sponsor.Person {
				ids = append(ids, card.ID)
			}
		}
	}
	return ids
}
func (s *State) expeditionPeople(p *Player) []string {
	ids := []string{}
	people := s.personSponsors()
	for _, id := range p.Played {
		if contains(people, id) {
			ids = append(ids, id)
		}
	}
	return ids
}
func effectsContainSource(es []RuntimeEffect, id string) bool {
	for _, e := range es {
		if e.Source == id || effectsContainSource(e.Children, id) {
			return true
		}
	}
	return false
}
func (s *State) sourceStillPending(id string) bool {
	for _, r := range append(append([]*Resolution{}, s.ResolutionStack...), s.Resolution) {
		if r == nil {
			continue
		}
		for _, g := range r.Groups {
			if effectsContainSource(g, id) {
				return true
			}
		}
		if effectsContainSource(r.After, id) {
			return true
		}
	}
	return false
}
func (s *State) chooseExpedition(c Command) error {
	p := &s.Players[s.Resolution.Player]
	switch c.Choice {
	case "skip":
		return nil
	case "diving":
		return s.revealSponsorChoices("270", 3)
	case "discard":
		if len(c.Cards) != 1 || !contains(s.expeditionPeople(p), c.Cards[0]) {
			return fmt.Errorf("只能弃自己园内的一张人物赞助商；手牌、实验室和远征不属于可弃目标")
		}
		id := c.Cards[0]
		s.detachQueuedSponsorSource(id)
		p.Played = remove(p.Played, id)
		s.Discard = append(s.Discard, id)
		s.Discard = append(s.Discard, p.Tucked[id]...)
		delete(p.Tucked, id)
		delete(p.CardTokens, id)
		delete(p.SponsorChoices, id)
		s.log(p.Name + " 的海洋科研远征弃置人物赞助商 " + id + "，其图标及持续效果停止；已获得的分数、钱币和建筑保留")
		return s.gain(p, "conservation", 1)
	default:
		return fmt.Errorf("远征每次触发可选弃人物、蛙潜3或跳过")
	}
}
