package game

import "fmt"

func (s *State) playerDonationCost(p *Player) (int, error) {
	cost := DonationCost(s)
	for _, e := range s.sponsorModifiers(p, "donation_money_discount") {
		n, err := s.sponsorNumber(p.ID, e.Count, nil)
		if err != nil {
			return 0, err
		}
		cost -= n
	}
	return max(0, cost), nil
}
func (s *State) commitDonation(p *Player, extraDiscount ...int) error {
	cost, err := s.playerDonationCost(p)
	if err != nil {
		return err
	}
	for _, discount := range extraDiscount {
		cost = max(0, cost-discount)
	}
	if p.Money < cost {
		return fmt.Errorf("本次捐赠需要%d钱币", cost)
	}
	p.Money -= cost
	s.Donations = append(s.Donations, p.ID)
	s.log(fmt.Sprintf("%s 捐赠%d钱币，保护点数+1，正常占用公共捐款格", p.Name, cost))
	return s.gain(p, "conservation", 1)
}
func (s *State) sponsorInput(c Command, in *EffectInput) (bool, error) {
	p := &s.Players[s.Resolution.Player]
	if in.Kind == "animalPouch" && in.Source == "removed:212" {
		if err := selectedCards(c.Cards, p.Hand, in.Count, false); err != nil {
			return true, err
		}
		// The old source is already in the discard. Earned choices still pay,
		// but their physical cards cannot become tucked under a missing card.
		for _, id := range c.Cards {
			p.Hand = remove(p.Hand, id)
			s.Discard = append(s.Discard, id)
		}
		return true, s.gain(p, "appeal", 2*len(c.Cards))
	}
	switch in.Kind {
	case "reconstruction":
		return true, s.reconstruct(c)
	case "expedition":
		return true, s.chooseExpedition(c)
	case "wazaSmallAnimal", "wazaSmallDisplay":
		return true, s.chooseSmallAnimalProgram(c, in)
	case "archeologistBonus":
		return true, s.chooseUncoveredMapBonus(p, c, in)
	case "engineerCopy":
		return true, s.copyBuiltBuilding(c, in)
	case "expandEnclosure":
		return true, s.expandStandardEnclosure(c)
	case "wazaSize":
		return true, s.chooseWazaSize(p, in.Source, c.Choice)
	case "tokenSponsor":
		if c.Choice == "skip" {
			return true, nil
		}
		return true, s.playPaidSponsor(c, in.Source)
	case "sponsorDonation":
		if c.Choice == "skip" {
			return true, nil
		}
		if c.Choice != "donate" {
			return true, fmt.Errorf("请选择捐赠或跳过")
		}
		// v27 provisional policy: a sponsor grants its own donation, so only
		// continuous discounts apply; Association 3 discounts its terminal one.
		return true, s.commitDonation(p)
	case "discardPet":
		if err := selectedCards(c.Cards, in.Cards, 1, true); err != nil {
			return true, err
		}
		if !contains(s.Discard, c.Cards[0]) {
			return true, fmt.Errorf("目标牌不在弃牌堆")
		}
		s.Discard = remove(s.Discard, c.Cards[0])
		p.Hand = append(p.Hand, c.Cards[0])
		return true, nil
	}
	return false, nil
}

// Delayed sponsor scoring observes every player's other final appeal. Compute
// the whole set before applying it, so seat order cannot affect the comparison.
func (s *State) delayedSponsorScoring() error {
	results := []FinalResult{}
	for i, p := range s.Players {
		for _, id := range p.Played {
			d, err := s.definition(id)
			if err != nil {
				return err
			}
			if d.Kind != "sponsor" {
				continue
			}
			es, _ := sponsorEffects(d)
			for _, e := range es {
				if e.when() != "after_all_other_endgame_appeal" {
					continue
				}
				n, err := s.sponsorNumber(i, e.Count, nil)
				if err != nil {
					return err
				}
				results = append(results, FinalResult{Player: i, ID: id, Key: d.Key, Appeal: n})
			}
		}
	}
	for _, r := range results {
		s.Players[r.Player].Appeal = min(113, s.Players[r.Player].Appeal+r.Appeal)
		s.ScoreDetails = append(s.ScoreDetails, r)
		s.log(fmt.Sprintf("%s 延后终局赞助商%s：其他终局魅力全部结算后，再加%d魅力", s.Players[r.Player].Name, r.ID, r.Appeal))
	}
	return nil
}
