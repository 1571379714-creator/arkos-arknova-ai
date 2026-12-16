package game

import "fmt"

// Physical markers are initialized before this card's new icons trigger it.
// They are finite state on the source, never permanent icons in the zoo.
func (s *State) initializeSponsorTokens(p *Player, id string, effects []SponsorEffect) error {
	for _, e := range effects {
		if e.Op != "place_card_tokens" || e.when() != "on_play" {
			continue
		}
		n, err := s.sponsorNumber(p.ID, e.Count, nil)
		if err != nil {
			return err
		}
		if p.CardTokens == nil {
			p.CardTokens = map[string]int{}
		}
		p.CardTokens[id] = n
	}
	return nil
}

// The paid card is a separate reward continuation. It neither spends the
// interrupted action's budget nor slides that action. All checks still apply.
func (s *State) playPaidSponsor(c Command, source string) error {
	p := &s.Players[s.Resolution.Player]
	if len(c.Cards) != 1 || !contains(p.Hand, c.Cards[0]) {
		return fmt.Errorf("付钱赞助商只能打出一张手牌")
	}
	d, err := s.definition(c.Cards[0])
	if err != nil {
		return err
	}
	if d.Kind != "sponsor" {
		return fmt.Errorf("必须选择赞助商手牌")
	}
	level := effectiveSponsorLevel(p, d)
	if p.Money < level {
		return fmt.Errorf("必须先支付赞助商牌有效等级%d钱币", level)
	}
	if source == "253" {
		if !contains(p.Played, source) || p.CardTokens[source] < 1 {
			return fmt.Errorf("霍加狓厩舍已没有可用标记")
		}
		p.CardTokens[source]--
	}
	p.Money -= level
	s.beginTrackBonus(p.ID, append([]Choice{}, s.Pending...))
	s.Resolution.Remaining = level
	s.Resolution.Closed = false
	err = s.admitSponsor(c)
	s.Resolution.Closed = true
	if err == nil {
		s.log(fmt.Sprintf("%s 因%s付%d钱币打出赞助商%s（印刷等级%d）", p.Name, trainingLabel(source), level, d.ID, d.Sponsor.Level))
	}
	return err
}
