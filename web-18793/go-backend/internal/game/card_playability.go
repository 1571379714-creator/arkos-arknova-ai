package game

import "fmt"

// Playable means no obstacle was proved by this projection. The admission
// reducer remains authoritative: optional effects and unknown windows must
// never become a false negative in the client.
type CardPlayability struct {
	Playable bool     `json:"playable"`
	Reasons  []string `json:"reasons"`
	Context  string   `json:"context"`
}

func (s *State) projectCardPlayability(viewer int, display []string) map[string]CardPlayability {
	return s.cardPlayability(viewer, display, false)
}

// CardHoverConditions also checks the viewer's visible cards between actions.
// The preview is an estimate for a fresh action and never gates commands.
func (s *State) CardHoverConditions(view View) map[string]CardPlayability {
	conditions := s.cardPlayability(view.You, view.Display, true)
	for id, current := range view.CardPlayability {
		if current.Context != "root" {
			conditions[id] = current
		}
	}
	for id, tiers := range view.AssociationProjectOptions {
		d, err := s.definition(id)
		if err != nil {
			continue
		}
		var reasons []string
		for tier := range d.Project.Slots {
			if contains(tiers, tier) {
				continue
			}
			_, err := s.CheckSupport(view.You, id, tier, "")
			if err == nil {
				continue
			}
			reason := err.Error()
			if reason == "请指定园内可放归的动物" {
				reason = "没有符合这一档的可放归动物"
			}
			reasons = append(reasons, fmt.Sprintf("%s档：%s", []string{"左", "中", "右"}[tier], reason))
		}
		if len(reasons) == 0 {
			continue
		}
		if conditions == nil {
			conditions = map[string]CardPlayability{}
		}
		conditions[id] = CardPlayability{Playable: len(tiers) > 0, Reasons: reasons, Context: "project"}
	}
	return conditions
}

func (s *State) cardPlayability(viewer int, display []string, preview bool) map[string]CardPlayability {
	if viewer < 0 || viewer >= len(s.Players) || s.Phase != "playing" ||
		!preview && (s.Active != viewer || s.InBreak || s.AwaitingConfirmation) {
		return nil
	}
	p := &s.Players[viewer]
	r := s.Resolution
	if preview {
		r = nil
	}
	context := "root"
	if r != nil {
		if r.Player != viewer {
			return nil
		}
		if r.Input != nil {
			context = r.Input.Kind
			if !contains([]string{"wazaSmallAnimal", "marketing", "tokenSponsor"}, context) {
				return nil
			}
		} else {
			if r.Closed || r.Phase != "main" || !contains([]string{"animals", "sponsors"}, r.Action) {
				return nil
			}
			context = r.Action
			if r.Action == "sponsors" && r.SponsorWindow != "" && r.SponsorWindow != "main" {
				return nil
			}
			if len(s.Pending) > 0 && (s.Pending[0].Player != viewer || s.Pending[0].Kind != map[string]string{"animals": "animalNext", "sponsors": "sponsorNext"}[r.Action]) {
				return nil
			}
		}
	} else if !preview && len(s.Pending) > 0 {
		return nil
	}
	ids := append(append([]string{}, p.Hand...), display...)
	result := map[string]CardPlayability{}
	for _, id := range ids {
		if id == "" {
			continue
		}
		d, err := s.definition(id)
		if err != nil || !contains([]string{"animal", "sponsor"}, d.Kind) {
			continue
		}
		cardR := r
		if context == "root" {
			power, up, variant := s.startingActionCard(p, d.Kind+"s")
			power += min(5, p.X)
			// This upper bound deliberately does not require discarding a
			// different card: an uncertain boost keeps an option available.
			if p.DiscardBoostUnlocked && !p.DiscardBoostUsed && specialFor(p).ID == "tournament_discard_boost" && len(p.Hand) > 0 {
				power++
			}
			// These preludes can award money, cards, upgrades or buildings.
			// Project again after they finish instead of predicting rewards.
			if !preview && (d.Kind == "animal" && up && power >= 5 || d.Kind == "sponsor" && variant != 0) {
				continue
			}
			remaining := power
			if d.Kind == "animal" {
				remaining = 1
				if !up && power < 2 || power < 1 {
					remaining = 0
				}
			} else if up {
				remaining++
			}
			cardR = &Resolution{Player: viewer, Action: d.Kind + "s", Phase: "main", Power: power, Upgraded: up, Variant: variant, Remaining: remaining}
		}
		reasons := []string{}
		add := func(message string) { reasons = append(reasons, message) }
		wanted := cardR.Action
		paid := context == "marketing" || context == "tokenSponsor"
		if paid {
			wanted = "sponsors"
		}
		if d.Kind+"s" != wanted {
			add("当前窗口不能打出此类卡牌")
		} else if contains(p.Played, id) {
			add("此卡已在园内")
		} else {
			from := -1
			if !contains(p.Hand, id) {
				for i, shown := range display {
					if shown == id {
						from = i
						break
					}
				}
				if paid || context == "wazaSmallAnimal" {
					add("此窗口只能从手牌打出")
				} else if from >= 0 {
					if !cardR.Upgraded {
						add(fmt.Sprintf("从展示区打出须升级%s行动卡", trainingLabel(d.Kind+"s")))
					}
					if from+1 > ReputationRange(p.Reputation) {
						add(fmt.Sprintf("展示区第 %d 槽需要声望 %d，目前 %d", from+1, []int{0, 2, 4, 7, 10, 13}[from], p.Reputation))
					}
				}
			}
			if d.Kind == "animal" {
				if cardR.Remaining < 1 && context != "wazaSmallAnimal" {
					if context == "root" {
						add("动物行动 I 至少需要强度 2")
					} else {
						add("本次动物出牌次数已用完")
					}
				}
				if context == "wazaSmallAnimal" && !isSizeClass(d.Animal.Size, "small") {
					add("WAZA追加机会只能打出小型动物")
				}
				programState := *s
				programState.Resolution = cardR
				if err := programState.animalProgram(d); err != nil {
					add(err.Error())
				}
				if err := wazaAnimalAllowed(p, d.Animal); err != nil {
					add(err.Error())
				}
				extra := 0
				if p.hasBonus("ignore_animal_requirements_3") {
					extra += 3
				}
				for _, camouflage := range p.Camouflages {
					if camouflage != id {
						extra++
						break
					}
				}
				minPower := 5
				if cardR.Upgraded {
					minPower = 3
				}
				if cardR.Variant == 1 && cardR.Power >= minPower && cardR.Played == 0 && !cardR.AnimalWaiver {
					extra++
				}
				if err := s.animalConditionsWithAllowance(p, d.Animal, extra); err != nil {
					add(err.Error())
				}
				if value, err := s.animalAdmissionValue(p, d, cardR, from); err == nil && p.Money < value.Current {
					add(fmt.Sprintf("钱币不足：还缺 %d 元（需要 %d，现有 %d）", value.Current-p.Money, value.Current, p.Money))
				}
				if (preview || len(reasons) == 0) && !s.animalHasHousing(p, d) {
					add("缺少合适的饲养区或空位")
				}
			} else {
				if err := sponsorProgram(d); err != nil {
					add(err.Error())
				}
				if err := s.sponsorRequirements(p, d); err != nil {
					add(err.Error())
				}
				level := effectiveSponsorLevel(p, d)
				if paid {
					if p.Money < level {
						add(fmt.Sprintf("钱币不足：需要%d钱币", level))
					}
					if context == "tokenSponsor" && cardR.Input.Source == "253" && (!contains(p.Played, "253") || p.CardTokens["253"] < 1) {
						add("霍加狓厩舍已没有可用标记")
					}
				} else {
					if cardR.Variant == 3 && cardR.Upgraded && cardR.SponsorDiscountAvailable && (cardR.SponsorWindow == "" || cardR.SponsorWindow == "main") {
						level = max(0, level-2)
					}
					if level > cardR.Remaining {
						add(fmt.Sprintf("赞助商强度还差 %d（需要 %d，剩余 %d）", level-cardR.Remaining, level, cardR.Remaining))
					}
					if cardR.Played > 0 && !cardR.Upgraded {
						add("赞助商I本次已打出一张")
					}
					if from >= 0 && p.Money < from+1 {
						add(fmt.Sprintf("钱币不足：展示区槽位需要%d钱币", from+1))
					}
				}
				if (preview || len(reasons) == 0) && !s.sponsorHasPlacement(p, d) {
					add("地图上没有可放专属建筑的位置")
				}
			}
		}
		cardContext := context
		if preview {
			cardContext = "preview"
		}
		result[id] = CardPlayability{Playable: len(reasons) == 0, Reasons: reasons, Context: cardContext}
	}
	return result
}

// Try the actual housing validator on a private copy. Special allocations are
// enumerated, including split and zero-capacity animals; no housing rule is
// independently reimplemented here.
func (s *State) animalHasHousing(p *Player, d Definition) bool {
	try := func(c Command) bool {
		copyPlayer := *p
		copyPlayer.Enclosures = append([]Enclosure{}, p.Enclosures...)
		for i, e := range copyPlayer.Enclosures {
			if e.Spaces != nil {
				copyPlayer.Enclosures[i].Spaces = map[string]int{}
				for id, n := range e.Spaces {
					copyPlayer.Enclosures[i].Spaces[id] = n
				}
			}
		}
		return s.accommodate(&copyPlayer, d, c) == nil
	}
	for _, e := range p.Enclosures {
		if try(Command{Enclosures: []int{e.ID}}) {
			return true
		}
	}
	for _, a := range d.Animal.Abilities {
		if a.Type == "flock_animal" && try(Command{Mode: "flock"}) {
			return true
		}
	}
	for _, special := range d.Animal.Special {
		allocation := map[int]int{}
		var search func(int, int) bool
		search = func(index, remaining int) bool {
			if index == len(p.Enclosures) {
				return remaining == 0 && len(allocation) > 0 && try(Command{Allocation: allocation})
			}
			e := p.Enclosures[index]
			kind := e.Kind
			if contains([]string{"small_aquarium", "large_aquarium", "tunnel"}, kind) {
				kind = "aquarium"
			}
			if search(index+1, remaining) {
				return true
			}
			if kind != special.Type {
				return false
			}
			if special.Capacity == 0 {
				allocation[e.ID] = 0
				valid := try(Command{Allocation: allocation})
				delete(allocation, e.ID)
				return valid
			}
			for n := 1; n <= remaining; n++ {
				allocation[e.ID] = n
				if search(index+1, remaining-n) {
					return true
				}
			}
			delete(allocation, e.ID)
			return false
		}
		if search(0, special.Capacity) {
			return true
		}
	}
	return false
}

func (s *State) sponsorHasPlacement(p *Player, d Definition) bool {
	if !d.Sponsor.UniqueBuilding.Present {
		return true
	}
	shape := []Hex{}
	for _, h := range d.Sponsor.UniqueBuilding.Cells {
		shape = append(shape, Hex{h[0], h[1]})
	}
	for _, origin := range boardReadOnly(p) {
		for rotation := 0; rotation < 6; rotation++ {
			copyPlayer := *p
			copyPlayer.Enclosures = append([]Enclosure{}, p.Enclosures...)
			if s.placeSponsorBuilding(&copyPlayer, d, Transform(shape, rotation, false, origin.Hex)) == nil {
				return true
			}
		}
	}
	return false
}
