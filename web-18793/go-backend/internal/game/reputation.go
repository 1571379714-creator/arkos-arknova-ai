package game

// The printed reputation track is advanced one space at a time. In particular,
// upgrading Cards at space 5 can open the gate at 9 during the same gain.
func (s *State) gainReputation(p *Player, n int) error {
	for n > 0 {
		_, cardsII := s.effectiveAction(p, "cards")
		if !cardsII && p.Reputation >= 9 {
			return nil
		}
		if p.Reputation >= 15 {
			if s.Ruleset == "marine" && len(s.BonusTiles["reputation"]) > 0 {
				s.Pending = append(s.Pending, Choice{p.ID, "reputationBonus", 1, "满声望：选择剩余公共奖励板块或1魅力"})
				if n > 1 {
					s.Pending = append(s.Pending, Choice{p.ID, "reputationContinue", n - 1, "继续结算溢出声望"})
				}
				return nil
			}
			return s.gain(p, "appeal", n)
		}
		p.Reputation++
		n--
		before := len(s.Pending)
		switch p.Reputation {
		case 5:
			upgrades := 0
			for _, a := range p.Actions {
				if a.Upgraded {
					upgrades++
				}
			}
			if upgrades < s.actionUpgradeLimit(p) {
				s.Pending = append(s.Pending, Choice{p.ID, "upgrade", 1, "声望到达 5：立即升级一张行动卡，再继续剩余声望"})
			}
		case 8:
			if err := s.gain(p, "worker", 1); err != nil {
				return err
			}
		case 10, 13:
			s.Pending = append(s.Pending, Choice{p.ID, "reputationDraw", ReputationRange(p.Reputation), "声望奖励：从牌库或当前声望范围内取 1 张，然后继续剩余声望"})
		case 11, 14:
			s.gain(p, "conservation", 1)
		case 12, 15:
			s.gain(p, "x", 1)
		}
		if len(s.Pending) > before {
			if n > 0 {
				s.Pending = append(s.Pending, Choice{p.ID, "reputationContinue", n, "继续尚未结算的声望步数"})
			}
			return nil
		}
	}
	return nil
}

// Continuations are server operations, never player-selectable rewards. They
// run after all nested choices from the previous space have completed.
func (s *State) settleTrackContinuations() error {
	for len(s.Pending) > 0 {
		if s.Pending[0].Kind == "upgrade" {
			p := &s.Players[s.Pending[0].Player]
			n := 0
			for _, a := range p.Actions {
				if a.Upgraded {
					n++
				}
			}
			if n >= s.actionUpgradeLimit(p) {
				s.Pending = s.Pending[1:]
				continue
			}
		}
		if s.Pending[0].Kind != "reputationContinue" {
			break
		}
		c := s.Pending[0]
		tail := append([]Choice{}, s.Pending[1:]...)
		s.Pending = nil
		if err := s.gainReputation(&s.Players[c.Player], c.Count); err != nil {
			return err
		}
		s.Pending = append(s.Pending, tail...)
	}
	return nil
}
