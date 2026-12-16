package game

import (
	"fmt"
	"slices"
)

const RulesVersion = 28

// Official setup: the printed reputation track starts at 1.
const InitialReputation = 1
const ReputationRuleID = "official-reputation-start-1-v1"

var ActionKinds = []string{"animals", "build", "cards", "association", "sponsors"}

func contains[T comparable](xs []T, x T) bool { return slices.Contains(xs, x) }
func remove(xs []string, x string) []string {
	for i, v := range xs {
		if v == x {
			return append(xs[:i], xs[i+1:]...)
		}
	}
	return xs
}

func (s *State) random(n int) int {
	s.Seed ^= s.Seed << 13
	s.Seed ^= s.Seed >> 7
	s.Seed ^= s.Seed << 17
	return int(s.Seed % uint64(n))
}
func (s *State) shuffle(cards []string) {
	for i := len(cards) - 1; i > 0; i-- {
		j := s.random(i + 1)
		cards[i], cards[j] = cards[j], cards[i]
	}
}
func (s *State) draw() string {
	if len(s.Deck) == 0 {
		s.Deck = s.Discard
		s.Discard = []string{}
		s.shuffle(s.Deck)
	}
	if len(s.Deck) == 0 {
		return ""
	}
	id := s.Deck[0]
	s.Deck = s.Deck[1:]
	return id
}
func (s *State) refill() {
	kept := []string{}
	for _, id := range s.Display {
		if id != "" {
			kept = append(kept, id)
		}
	}
	s.Display = kept
	for len(s.Display) < 6 {
		id := s.draw()
		if id == "" {
			break
		}
		s.Display = append(s.Display, id)
	}
}
func (s *State) refillChecked(opening bool) error {
	if s.Ruleset != "marine" {
		s.refill()
		return nil
	}
	var lookupErr error
	r, err := ResolveWaves(s.Display, func() (string, bool) {
		if lookupErr != nil {
			return "", false
		}
		id := s.draw()
		return id, id != ""
	}, func(ids []string) {
		for _, id := range ids {
			if e := s.displayDeparture(id, true); e != nil {
				lookupErr = e
				return
			}
		}
	}, func(id string) bool {
		d, e := s.definition(id)
		if e != nil {
			lookupErr = e
			return false
		}
		return d.Animal.Wave || d.Sponsor.Wave
	}, opening)
	if err != nil {
		return err
	}
	if lookupErr != nil {
		return lookupErr
	}
	s.Display = r.Display
	for _, batch := range r.Batches {
		if len(batch.Discarded) > 0 {
			s.log(fmt.Sprintf("冲浪：本批补牌完成后弃掉最左 %d 张，再补列", len(batch.Discarded)))
		}
	}
	return nil
}
func New(names []string, seed uint64) *State {
	s, err := NewRuleset(names, seed, "base")
	if err != nil {
		panic(err)
	}
	return s
}
func NewRuleset(names []string, seed uint64, set string) (*State, error) {
	return newRuleset(names, seed, set, false)
}

func newRuleset(names []string, seed uint64, set string, deferPersonalSetup bool) (*State, error) {
	return newRulesetWithInitialReputation(names, seed, set, deferPersonalSetup, InitialReputation, nil)
}

func newRulesetWithInitialReputation(names []string, seed uint64, set string, deferPersonalSetup bool, initialReputation int, promoPacks []string) (*State, error) {
	if initialReputation != 0 && initialReputation != InitialReputation {
		return nil, fmt.Errorf("unsupported replay reputation start: %d", initialReputation)
	}
	if len(names) < 1 || len(names) > 4 {
		return nil, fmt.Errorf("玩家数必须为 1–4")
	}
	deck, err := OriginalDeck(set)
	if err != nil {
		return nil, err
	}
	if seed == 0 {
		seed = 20261007
	}
	s := &State{InitialReputation: initialReputation, Version: RulesVersion, Seed: seed, Phase: "setup", BreakLimit: map[int]int{1: 9, 2: 9, 3: 12, 4: 15}[len(names)], Round: 1, FinalLeft: -1, Messages: []string{}, Deck: []string{}, Discard: []string{}, Display: []string{}, Players: []Player{}, Projects: BaseProjects(), Donations: []int{}, Pending: []Choice{}}
	s.Options.RulesProfile = "bga"
	s.Options.PromoPacks = promoPacks
	s.Ruleset = set
	s.ObjectiveDeck = []string{}
	s.ObjectiveDiscard = []string{}
	baseIDs := []string{}
	for _, c := range deck {
		switch c.Kind {
		case "animal", "sponsor", "project":
			s.Deck = append(s.Deck, c.ID)
		case "baseProject":
			baseIDs = append(baseIDs, c.ID)
		case "endgame":
			if len(names) > 1 || c.ID != "009" && c.ID != "017" {
				s.ObjectiveDeck = append(s.ObjectiveDeck, c.ID)
			}
		}
	}
	if len(promoPacks) != 0 {
		for _, c := range promoCards() {
			if contains(promoPacks, c.PromoPack) {
				s.Deck = append(s.Deck, c.ID)
			}
		}
	}
	s.shuffle(s.Deck)
	s.shuffle(baseIDs)
	s.shuffle(s.ObjectiveDeck)
	projectCount := 3
	if len(names) == 4 {
		projectCount = 4
	}
	for i, id := range baseIDs[:projectCount] {
		d, e := s.definition(id)
		if e != nil {
			return nil, e
		}
		q := Project{ID: id, Name: d.Name, Row: "base", Occupied: []int{-1, -1, -1}}
		for _, slot := range d.Project.Slots {
			q.Thresholds = append(q.Thresholds, slot.Condition.Minimum)
			q.Rewards = append(q.Rewards, slot.Reward.Conservation)
		}
		q.Tag = d.Project.Condition.Tag
		if len(names) == 2 {
			q.Occupied[i] = -2
		}
		s.Projects = append(s.Projects, q)
	}
	// Reserve the six face-down display cards before dealing opening hands.
	// Project hides these until every player has kept their opening four cards.
	if err = s.refillChecked(true); err != nil {
		return nil, err
	}
	for i, name := range names {
		if i == 0 {
			s.UnusedProjects = append([]string{}, baseIDs[projectCount:]...)
		}
		p := Player{ID: i, Name: name, Money: 25, Appeal: i, Reputation: initialReputation, Workers: 1, Available: 1, Used: map[string]int{}, Actions: []ActionCard{}, Hand: []string{}, Played: []string{}, Enclosures: []Enclosure{}, Partners: []string{}, Universities: []string{}, Claimed: []string{}, Bonuses: []string{}, Objectives: []string{}}
		if !deferPersonalSetup {
			p.Objectives = s.drawObjectives(2)
		}
		if err := ApplyMap(&p, "0"); err != nil {
			return nil, err
		}
		p.Supports = []ProjectSupport{}
		if !deferPersonalSetup {
			order := append([]string{}, ActionKinds[1:]...)
			s.shuffle(order)
			order = append([]string{"animals"}, order...)
			for _, a := range order {
				p.Actions = append(p.Actions, ActionCard{Kind: a})
			}
			for j := 0; j < 8; j++ {
				id := s.draw()
				if id != "" {
					p.Hand = append(p.Hand, id)
				}
			}
		}
		s.Players = append(s.Players, p)
		if !deferPersonalSetup {
			s.Pending = append(s.Pending, Choice{i, "keep", 4, "开局从 8 张手牌保留 4 张；所有人确认后揭示展示区"})
		}
	}
	s.setupTrackBonuses()
	s.log("对局使用原版对应牌池；抢先试玩仍在核验跨卡组合。")
	return s, nil
}
func (s *State) log(m string) { s.Messages = append(s.Messages, fmt.Sprintf("%03d · %s", s.Turn, m)) }
func (s *State) Project(viewer int) View {
	v := View{InitialReputation: s.InitialReputation, Version: s.Version, Turn: s.Turn, Active: s.Active, Phase: s.Phase, Display: s.Display, DeckCount: len(s.Deck), DiscardCount: len(s.Discard), Break: s.Break, BreakLimit: s.BreakLimit, Round: s.Round, FinalLeft: s.FinalLeft, FinalTriggered: s.FinalTriggered, Projects: s.Projects, Donations: s.Donations, Messages: s.Messages, Pending: s.Pending, Revealed: s.Revealed, You: viewer, Players: []PlayerView{}}
	v.Pending = append([]Choice{}, s.Pending...)
	v.BonusTiles = s.BonusTiles
	v.AwaitingConfirmation = s.AwaitingConfirmation
	v.Ruleset = s.Ruleset
	v.DisplayMarks = s.DisplayMarks
	v.Options = s.Options
	v.ActionDraft = s.projectActionDraft(viewer)
	v.Exercise = s.Exercise
	v.AssociationSupplies = map[string]AssociationTileSupply{}
	for _, kind := range []string{"partner", "university"} {
		ids := continentTags
		if kind == "university" {
			ids = []string{"hand", "science", "reputation"}
		}
		for _, id := range ids {
			v.AssociationSupplies[kind+":"+id] = AssociationTileSupply{Board: s.developmentBoardAvailable(kind, id), Reserve: s.developmentSupplyRemaining(kind, id)}
		}
	}
	if viewer >= 0 && viewer < len(s.Players) {
		v.Board = boardFor(&s.Players[viewer])
		v.UniversityOptions = s.associationUniversityOptions(&s.Players[viewer])
		v.PartnerOptions = s.associationPartnerOptions(&s.Players[viewer])
	}
	v.ScoreDetails = s.ScoreDetails
	if s.Resolution != nil {
		r := *s.Resolution
		if viewer != r.Player {
			r.Input = nil
		}
		v.Resolution = &r
	}
	if s.Phase == "setup" || s.Phase == "actionDraft" {
		v.Display = []string{}
	}
	for i, p := range s.Players {
		q := p
		// The public API represents an empty hand as [], including a fixture or
		// restored state whose internal slice is nil.
		q.Hand = append([]string{}, p.Hand...)
		q.Enclosures = append([]Enclosure{}, p.Enclosures...)
		q.Played = append([]string{}, p.Played...)
		q.Partners = append([]string{}, p.Partners...)
		q.Universities = append([]string{}, p.Universities...)
		if i != viewer && s.Phase != "ended" {
			q.Hand = []string{}
			q.Pouch = nil
			q.Tucked = nil
			q.Stored = nil
			q.Objectives = []string{}
		}
		donation, err := s.playerDonationCost(&p)
		donation = max(0, donation-s.associationDonationDiscount(&p))
		if err != nil {
			donation = -1
		}
		// Public icon totals come from the same calculation as project requirements.
		// A malformed definition stays unavailable, rather than displaying a false zero.
		icons, _ := s.Icons(i)
		v.Players = append(v.Players, PlayerView{HarborAvailable: i == viewer && s.Active == i && s.Phase == "playing" && s.harborAvailable(&p), SponsorLevelDiscount: sponsorLevelDiscount(&p), Icons: icons, DonationCost: donation, Player: q, HandCount: len(p.Hand), StoredCount: len(p.Stored), ActionStrengths: actionStrengths(&p)})
	}
	v.InBreak = s.InBreak
	v.CardValues = s.projectCardValues(viewer, v.Display)
	v.CardPlayability = s.projectCardPlayability(viewer, v.Display)
	v.AssociationProjectOptions = s.projectAssociationProjectOptions(viewer)
	v.AvailableBuilds = s.projectAvailableBuilds(viewer)
	return v
}
func countTag(p *Player, tag string) int {
	n := 0
	for _, id := range p.Played {
		c, ok := Lookup(id)
		if ok {
			for _, t := range c.Tags {
				if t == tag {
					n++
				}
			}
		}
	}
	for _, t := range p.Partners {
		if t == tag {
			n++
		}
	}
	if tag == "science" {
		for _, u := range p.Universities {
			if u == "science" {
				n += 2
			} else if u == "reputation" {
				n++
			}
		}
	}
	return n
}
func action(p *Player, kind string) (int, bool) {
	for i, a := range p.Actions {
		if a.Kind == kind {
			return actionStrengths(p)[i], a.Upgraded
		}
	}
	return 0, false
}
func handLimit(p *Player) int {
	n := 3
	if contains(p.Universities, "hand") {
		n = 5
	}
	if contains(p.BonusTiles, "snap_and_hand_limit_1") {
		n++
	}
	return n
}
func (s *State) gain(p *Player, kind string, n int) error {
	switch kind {
	case "money":
		p.Money += n
		if n > 0 {
			s.marineSponsorMoneyBonus(p)
		}
	case "appeal":
		p.Appeal = min(113, p.Appeal+n)
	case "x", "x_tokens":
		p.X = min(5, p.X+n)
	case "conservation":
		old := p.Conservation
		p.Conservation = min(41, p.Conservation+n)
		for _, m := range []int{2} {
			if old < m && p.Conservation >= m {
				s.Pending = append(s.Pending, Choice{p.ID, "milestone", 1, "保护点数里程碑：选择升级行动卡或解锁协会事务员"})
			}
		}
		for _, m := range []int{5, 8} {
			if old < m && p.Conservation >= m && !contains(p.ConservationClaims, m) {
				p.ConservationClaims = append(p.ConservationClaims, m)
				s.Pending = append(s.Pending, Choice{p.ID, "conservationBonus", m, fmt.Sprintf("保护点数%d：选择此处剩余奖励板块，或固定5钱币；拿走的片不补充", m)})
			}
		}
		if old < 10 && p.Conservation >= 10 && !s.ObjectivesChosen {
			s.ObjectivesChosen = true
			for i := range s.Players {
				if len(s.Players[i].Objectives) > 1 {
					s.Pending = append(s.Pending, Choice{i, "objective", 1, "首次达到 10 保护点数：弃掉一张终局计分卡牌"})
				}
			}
		}
	case "reputation":
		return s.gainReputation(p, n)
	case "draw":
		for j := 0; j < n; j++ {
			if id := s.draw(); id != "" {
				p.Hand = append(p.Hand, id)
			}
		}
	case "income":
		p.Income += n
	case "discount":
		p.Discount += n
	case "worker":
		return s.hireWorkers(p, n)
	}
	return nil
}
func (s *State) effects(p *Player, c Card, trigger string, played *Card) {
	for _, e := range c.Effects {
		if e.Trigger != trigger {
			continue
		}
		if e.Tag != "" && (played == nil || !contains(played.Tags, e.Tag)) {
			continue
		}
		switch e.Op {
		case "pack":
			s.gain(p, "appeal", countTag(p, "predator"))
		case "sprint", "hunter":
			s.Pending = append(s.Pending, Choice{p.ID, e.Op, e.Value, "选择是否执行动物能力"})
		default:
			s.gain(p, e.Op, e.Value)
		}
	}
}
func (s *State) triggers(p *Player, trigger string, played *Card) {
	ids := append([]string{}, p.Played...)
	for _, id := range ids {
		if c, ok := Lookup(id); ok {
			s.effects(p, c, trigger, played)
		}
	}
}
func (s *State) requirements(p *Player, c Card, e *Enclosure) error {
	for _, r := range c.Requirements {
		ok := false
		switch r.Kind {
		case "partner":
			ok = contains(p.Partners, r.Tag)
		case "tag":
			ok = countTag(p, r.Tag) >= r.Value
		case "reputation":
			ok = p.Reputation >= r.Value
		case "conservation":
			ok = p.Conservation >= r.Value
		case "science":
			ok = countTag(p, "science") >= r.Value
		case "water", "rock":
			ok = e != nil && neighborCount(e.Cells, r.Kind) >= r.Value
		case "upgraded":
			_, ok = s.effectiveAction(p, r.Tag)
		}
		if !ok {
			return fmt.Errorf("%s：未满足条件 %s %s（%d）", c.Name, r.Kind, r.Tag, r.Value)
		}
	}
	return nil
}
func AnimalCost(p *Player, c Card) int {
	cost := c.Cost - p.Discount - partnerDiscount(p, c.Tags)
	return max(0, cost)
}
func appealIncome(a int) int {
	thresholds := []int{0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15, 17, 20, 23, 26, 29, 32, 36, 40, 44, 48, 52, 56, 61, 66, 71, 76, 81, 86, 91, 96, 102, 108}
	income := 5
	for i, t := range thresholds {
		if a >= t {
			income = i + 5
		}
	}
	return income
}
func ReputationRange(rep int) int {
	n := 1
	for _, v := range []int{2, 4, 7, 10, 13} {
		if rep >= v {
			n++
		}
	}
	return n
}
func DonationCost(s *State) int {
	costs := []int{2, 5, 5, 7, 7, 10, 10, 12}
	if len(s.Players) <= 2 {
		costs = []int{2, 5, 7, 10, 12}
	}
	return costs[min(len(s.Donations), len(costs)-1)]
}
func (s *State) advanceBreak(p *Player, n int) {
	old := s.Break
	s.Break = min(s.BreakLimit, s.Break+n)
	if old < s.BreakLimit && s.Break == s.BreakLimit {
		s.gain(p, "x", 1)
		s.log(p.Name + " 触发休息，获得 1 个 X标记")
	}
}
func kioskIncome(p *Player) int {
	n := 0
	for _, k := range p.Enclosures {
		if k.Kind != "kiosk" {
			continue
		}
		for _, e := range p.Enclosures {
			if e.ID == k.ID || e.Kind == "kiosk" || (e.Kind == "enclosure" && e.Animal == "") {
				continue
			}
			for _, h := range e.Cells {
				if adjacent(k.Cells[0], h) {
					n++
					break
				}
			}
		}
	}
	return n
}

// Threshold table is replaced only with versioned, source-checked rule changes.
func ConservationThreshold(cp int) int {
	if cp <= 10 {
		return 114 - 2*cp
	}
	return 124 - 3*cp
}
func BGAScore(appeal, conservation int) int {
	return appeal - ConservationThreshold(conservation) + 100
}

func (s *State) checkFinalTrigger(duringBreak bool) {
	if s.FinalTriggered {
		return
	}
	for i, p := range s.Players {
		if !duringBreak && i != s.Active {
			continue
		}
		if p.Appeal < ConservationThreshold(p.Conservation) {
			continue
		}
		s.FinalTriggered = true
		s.FinalTriggerTurn = s.Turn
		s.FinalLeft = len(s.Players) - 1
		if duringBreak {
			s.FinalLeft = len(s.Players)
			s.log("休息中双轨相遇：所有玩家各有最后一个回合。")
		} else {
			s.log("本人回合结束时双轨相遇：其他玩家各有最后一个回合。")
		}
		return
	}
}
func (s *State) finish() error {
	s.Phase = "scoring"
	if !s.ObjectivesChosen {
		s.ObjectivesChosen = true
		for i := range s.Players {
			if len(s.Players[i].Objectives) > 1 {
				s.Pending = append(s.Pending, Choice{i, "objective", 1, "终局前仍未触发保护点数 10：每人弃一张终局计分卡牌；额外获得的牌保留"})
			}
		}
		if len(s.Pending) > 0 {
			return nil
		}
	}
	details := []FinalResult{}
	for i := range s.Players {
		for _, id := range s.Players[i].Objectives {
			result, err := s.EvaluateFinalCard(i, id)
			if err != nil {
				return err
			}
			details = append(details, result)
		}
		for _, id := range s.Players[i].Played {
			d, err := s.definition(id)
			if err != nil {
				return err
			}
			if d.Kind == "sponsor" {
				result, err := s.EvaluateSponsor(i, id)
				if err != nil {
					return err
				}
				details = append(details, result)
			}
		}
	}
	s.ScoreDetails = details
	for _, r := range details {
		p := &s.Players[r.Player]
		p.Conservation = min(41, p.Conservation+r.Conservation)
		p.Appeal = min(113, p.Appeal+r.Appeal)
		s.log(fmt.Sprintf("%s 终局来源 %s：计数 %d，保护点数 +%d，魅力 +%d", p.Name, r.ID, r.Metric, r.Conservation, r.Appeal))
	}
	if err := s.delayedSponsorScoring(); err != nil {
		return err
	}
	for i := range s.Players {
		p := &s.Players[i]
		p.Score = BGAScore(p.Appeal, p.Conservation)
	}
	s.Phase = "ended"
	s.log("终局计分卡牌结算完成；分数采用 BGA 的 100 分交叉点表示。")
	return nil
}
func (s *State) endTurn() error {
	if s.Phase == "ended" {
		return nil
	}
	if len(s.Pending) > 0 || s.Resolution != nil {
		return nil
	}
	if s.Phase == "scoring" {
		return s.finish()
	}
	if s.Phase == "setup" {
		s.Phase = "playing"
		s.log("所有玩家起手已确认。轮到 " + s.Players[s.Active].Name)
		return nil
	}
	if s.ConfirmationEnabled && s.Phase == "playing" && !s.InBreak {
		s.AwaitingConfirmation = true
		return nil
	}
	s.Players[s.Active].Camouflages = nil
	if !s.InBreak && s.Phase == "playing" {
		if err := s.settleVenom(); err != nil {
			return err
		}
		if s.Resolution != nil {
			return nil
		}
	}
	if err := s.refillChecked(false); err != nil {
		return err
	}
	// Finish the active player's turn first. A later queued break cannot change
	// an already triggered final round from 'others' into 'all players'.
	s.checkFinalTrigger(false)
	if s.Break >= s.BreakLimit {
		if !s.InBreak {
			s.InBreak = true
			for i := range s.Players {
				p := &s.Players[i]
				if len(p.Hand) > handLimit(p) {
					s.Pending = append(s.Pending, Choice{i, "discard", len(p.Hand) - handLimit(p), "休息：先弃至手牌上限，再结算收入"})
				}
			}
			if len(s.Pending) > 0 {
				return nil
			}
		}
		if err := s.doBreak(); err != nil {
			return err
		}
		if s.Resolution != nil {
			return nil
		}
		s.checkFinalTrigger(true)
		s.InBreak = false
		if len(s.Pending) > 0 {
			return nil
		}
	}
	if s.FinalTriggered {
		if s.Turn > s.FinalTriggerTurn {
			s.FinalLeft--
		}
		if s.FinalLeft <= 0 {
			return s.finish()
		}
	}
	s.Active = (s.Active + 1) % len(s.Players)
	s.beginVenomTurn()
	s.Players[s.Active].HarborUsed = false
	s.Players[s.Active].DiscardBoostUsed = false
	if s.Exercise != "" && s.Turn >= 1 {
		s.Phase = "exerciseComplete"
		s.log("本题的完整行动已结算，可回放每一步或重新练习。")
	}
	return nil
}
func (s *State) doBreak() error {
	if err := s.checkSponsors(); err != nil {
		return err
	}
	s.Round++
	s.clearAllVenom()
	s.Break = 0
	for i := range s.Players {
		s.Players[i].Multipliers = nil
		for j := range s.Players[i].Actions {
			s.Players[i].Actions[j].Constricted = false
		}
	}
	n := min(2, len(s.Display))
	for i := 0; i < n; i++ {
		if _, err := s.leaveDisplay(i, true); err != nil {
			return err
		}
	}
	s.Display = s.Display[n:]
	if err := s.refillChecked(false); err != nil {
		return err
	}
	for i := range s.Players {
		p := &s.Players[i]
		p.Available = p.Workers
		p.Used = map[string]int{}
		p.AssociationWorkers = map[string]int{}
	}
	s.log("休息：弃牌已结算，协会事务员返回，展示区前两张更新；从触发者依次结算收入。")
	s.Resolution = &Resolution{Player: s.Active, Action: "break", Phase: "break", Groups: [][]RuntimeEffect{}, After: []RuntimeEffect{}}
	if err := s.queueBreakIncome(); err != nil {
		return err
	}
	return s.resumeResolution()
}
func (s *State) queueBreakIncome() error {
	r := s.Resolution
	p := &s.Players[r.Player]
	effects := []RuntimeEffect{r.effect("魅力轨收入", "appeal_income", 0, ""), r.effect("贩售亭收入", "kiosk_income", 0, ""), r.effect("地图收入", "map_income", 0, "")}
	for _, region := range specialFor(p).Regions {
		// Resolve against current coverage: sawing or construction chosen
		// earlier in this income phase can change the region's eligibility.
		effects = append(effects, r.effect("分区收入："+region.Name, "region_income", 0, region.ID))
	}
	for _, b := range mapFor(p).ProjectBonuses {
		if contains(p.Bonuses, b.ID) {
			es, err := s.mapEffects("项目方块收入", b.Income, "during_income")
			if err != nil {
				return err
			}
			effects = append(effects, es...)
		}
	}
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
			if e.when() == "break_income" {
				effects = append(effects, s.sponsorRuntime(id, e))
			}
		}
	}
	if len(effects) == 3 {
		p.Money += appealIncome(p.Appeal) + kioskIncome(p) + mapIncome(p) + p.Income
		return nil
	}
	r.Groups = append(r.Groups, effects)
	return nil
}
