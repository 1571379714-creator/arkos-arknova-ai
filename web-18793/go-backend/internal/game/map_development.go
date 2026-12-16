package game

import "fmt"

// AI markers on the map move back when a building is removed. Derive the
// mask count from current coverage and permanent development, so replay and
// later demolition cannot leave a stale strength counter behind.
func actionStrengths(p *Player) []int {
	levels := [][]int{{1, 2, 3, 4, 5}, {2, 2, 3, 4, 5}, {3, 3, 3, 4, 5}, {3, 3, 3, 5, 5}, {3, 3, 3, 6, 6}}
	n := 0
	x := specialFor(p)
	if x.ID == "artificial_intelligence" {
		for _, h := range x.Cells {
			if covered(p, Hex{h[0], h[1]}) {
				n++
			}
		}
		if len(p.Universities) >= 2 {
			n++
		}
		if p.Workers >= 3 {
			n++
		}
	}
	strengths := append([]int{}, levels[n]...)
	for i, a := range p.Actions {
		if a.Constricted {
			strengths[i] -= 2
		}
	}
	return strengths
}

func (s *State) actionUpgradeLimit(p *Player) int {
	if p.MapID == "11" && !s.LegacyMap11UpgradeCap {
		return len(p.Actions)
	}
	return min(4, len(p.Actions))
}

func (s *State) offerUpgrade(p *Player, reason string) {
	n := 0
	for _, a := range p.Actions {
		if a.Upgraded {
			n++
		}
	}
	if n < s.actionUpgradeLimit(p) {
		s.Pending = append(s.Pending, Choice{p.ID, "upgrade", 1, reason})
	}
}

func (s *State) developmentEffects(p *Player, fs []MapEffect) error {
	for _, e := range fs {
		switch e.Op {
		case "gain":
			if err := s.gain(p, e.Resource, e.Count); err != nil {
				return err
			}
		case "hire_worker":
			if err := s.gain(p, "worker", e.Count); err != nil {
				return err
			}
		case "upgrade_action_card":
			s.offerUpgrade(p, "地图发展奖励：升级一张行动卡")
		case "mask_next_action_strength":
			// This source is already represented by the acquired worker/university.
			s.log(fmt.Sprintf("%s 获得 AI 标记；五槽基础强度 %v", p.Name, actionStrengths(p)))
		case "return_association_worker":
			s.offerReturnWorker(p)
		default:
			return fmt.Errorf("地图发展奖励 %s 尚未接入", e.Op)
		}
	}
	return nil
}

func (s *State) hireWorkers(p *Player, n int) error {
	for i := 0; i < n && p.Workers < 4; i++ {
		p.Workers++
		p.Available++
		d := mapFor(p)
		fs := []MapEffect{}
		if len(d.WorkerReserve.Slots) > 0 {
			for _, slot := range d.WorkerReserve.Slots {
				if slot.Workers == p.Workers {
					fs = slot.Effects
				}
			}
		} else if p.Workers == 4 {
			fs = d.WorkerReserve.Last
		}
		if err := s.developmentEffects(p, fs); err != nil {
			return err
		}
		if err := s.lagoonPerson(p); err != nil {
			return err
		}
	}
	return nil
}

// Nonmatching cards go to the bottom in reveal order, never to the discard.
// These reveals do not enter the public display and cannot trigger waves.
func (s *State) lagoonPerson(p *Player) error {
	x := specialFor(p)
	if x.ID != "lagoon" {
		return nil
	}
	return s.findPersonSponsor(p, "环礁湖新协会事务员奖励", false)
}

func (s *State) findPersonSponsor(p *Player, source string, recordReveal bool) error {
	people := s.personSponsors()
	rejected := []string{}
	limit := len(s.Deck) + len(s.Discard)
	for i := 0; i < limit; i++ {
		id := s.draw()
		if id == "" {
			break
		}
		if recordReveal && i == 0 {
			s.InformationVersion++
		}
		if contains(people, id) {
			p.Hand = append(p.Hand, id)
			s.Deck = append(s.Deck, rejected...)
			if recordReveal {
				s.log(fmt.Sprintf("%s 的%s公开翻牌 %v，人物赞助商 %s 入手", p.Name, source, append(rejected, id), id))
			}
			s.log(p.Name + " 因" + source + "获得 1 张人物赞助商；其余揭牌依序放回牌库底")
			return nil
		}
		rejected = append(rejected, id)
	}
	s.Deck = append(s.Deck, rejected...)
	if recordReveal {
		s.log(fmt.Sprintf("%s 的%s公开翻牌 %v，未找到人物赞助商", p.Name, source, rejected))
	}
	return nil
}

var associationTasks = []string{"reputation", "partner", "university", "project"}

func workersOnTask(p *Player, kind string) int {
	if p.AssociationWorkers != nil {
		return p.AssociationWorkers[kind]
	}
	// Fixtures predating explicit worker positions used completed task counts.
	n := p.Used[kind]
	if n == 0 {
		return 0
	}
	return 2*n - 1
}
func workerCost(p *Player, kind string) int {
	if workersOnTask(p, kind) >= 2 {
		return 0
	}
	if workersOnTask(p, kind) == 1 {
		return 2
	}
	return 1
}
func initWorkerPositions(p *Player) {
	if p.AssociationWorkers != nil {
		return
	}
	positions := map[string]int{}
	for _, k := range associationTasks {
		positions[k] = workersOnTask(p, k)
	}
	p.AssociationWorkers = positions
}
func commitWorkers(p *Player, kind string, n int) {
	initWorkerPositions(p)
	p.AssociationWorkers[kind] += n
	p.Available -= n
	p.Used[kind]++
}
func (s *State) offerReturnWorker(p *Player) {
	for _, k := range associationTasks {
		if workersOnTask(p, k) > 0 {
			s.Pending = append(s.Pending, Choice{p.ID, "returnWorker", 1, "加班：从协会板图的一个任务收回 1 名自己的协会事务员"})
			return
		}
	}
}
func returnWorker(p *Player, task string) error {
	if !contains(associationTasks, task) || workersOnTask(p, task) == 0 {
		return fmt.Errorf("所选任务没有可收回的自己的协会事务员")
	}
	initWorkerPositions(p)
	p.AssociationWorkers[task]--
	p.Available++
	return nil
}

func (s *State) discardActionBoost(p *Player, c Command) (int, error) {
	if c.DiscardBoost == "" {
		return 0, nil
	}
	if specialFor(p).ID != "tournament_discard_boost" || !p.DiscardBoostUnlocked {
		return 0, fmt.Errorf("尚未解锁 T1 弃牌增强能力")
	}
	if p.DiscardBoostUsed || s.InBreak || s.Active != p.ID || c.Mode == "x" {
		return 0, fmt.Errorf("T1 每个自己回合只能弃牌增强一次，不能用于取 X 或休息中的额外行动")
	}
	if !contains(p.Hand, c.DiscardBoost) {
		return 0, fmt.Errorf("增强用牌须是自己手中的牌")
	}
	p.Hand = remove(p.Hand, c.DiscardBoost)
	s.Discard = append(s.Discard, c.DiscardBoost)
	p.DiscardBoostUsed = true
	s.log(p.Name + " 弃 1 张手牌：本次行动强度 +1，本回合不能再次弃牌增强")
	return 1, nil
}

func (s *State) returnStored(p *Player, cards []string) error {
	if specialFor(p).ID != "caves_storage" || len(cards) == 0 {
		return fmt.Errorf("请选择要取回的洞穴储藏卡")
	}
	if err := selectedCards(cards, p.Stored, len(cards), true); err != nil {
		return err
	}
	for _, id := range cards {
		p.Stored = remove(p.Stored, id)
		p.Hand = append(p.Hand, id)
	}
	// If a break hand-limit decision is already pending, returning a card
	// changes its required count without consuming anyone's current action.
	for i := range s.Pending {
		c := &s.Pending[i]
		if c.Player == p.ID && c.Kind == "discard" && s.InBreak {
			c.Count = max(0, len(p.Hand)-handLimit(p))
		}
	}
	s.log(fmt.Sprintf("%s 取回 %d 张洞穴储藏卡", p.Name, len(cards)))
	return nil
}
