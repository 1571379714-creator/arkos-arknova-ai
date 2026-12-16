package game

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// Resolution is persisted with the private state and reconstructed by replay.
// The current action face/strength is locked, even if an effect upgrades it.
type Resolution struct {
	Borrow                      *BorrowedAction   `json:"borrow,omitempty"`
	ReconstructionOpenedFullZoo bool              `json:"reconstructionOpenedFullZoo,omitempty"`
	SponsorDiscountAvailable    bool              `json:"sponsorDiscountAvailable,omitempty"`
	CardsDiscard                int               `json:"cardsDiscard,omitempty"`
	SponsorMoneyBonusUsed       bool              `json:"sponsorMoneyBonusUsed,omitempty"`
	SponsorExtraUsed            bool              `json:"sponsorExtraUsed,omitempty"`
	SponsorWindow               string            `json:"sponsorWindow,omitempty"`
	SponsorMode                 string            `json:"sponsorMode,omitempty"`
	SponsorMainStarted          bool              `json:"sponsorMainStarted,omitempty"`
	AnimalWaiver                bool              `json:"animalWaiver,omitempty"`
	ProofHand                   []string          `json:"proofHand,omitempty"`
	Variant                     int               `json:"variant,omitempty"`
	TerrainCovered              int               `json:"terrainCovered,omitempty"`
	ExtraBuildingDone           bool              `json:"extraBuildingDone,omitempty"`
	SmallProgramAtStart         bool              `json:"smallProgramAtStart,omitempty"`
	SmallProgramStep            string            `json:"smallProgramStep,omitempty"`
	AnimalsPlayed               []string          `json:"animalsPlayed,omitempty"`
	EngineerOffered             bool              `json:"engineerOffered,omitempty"`
	BuildingTriggers            map[string]bool   `json:"buildingTriggers,omitempty"`
	RepeatAction                string            `json:"repeatAction,omitempty"`
	RepeatX                     bool              `json:"repeatX,omitempty"`
	ReturnPending               []Choice          `json:"returnPending,omitempty"`
	Migrated                    []string          `json:"migrated,omitempty"`
	HarborOffered               bool              `json:"harborOffered,omitempty"`
	MigrationDestination        int               `json:"migrationDestination,omitempty"`
	Player                      int               `json:"player"`
	Action                      string            `json:"action"`
	Power                       int               `json:"power"`
	Upgraded                    bool              `json:"upgraded"`
	Remaining                   int               `json:"remaining"`
	Played                      int               `json:"played"`
	Phase                       string            `json:"phase"`
	Serial                      int               `json:"serial"`
	Groups                      [][]RuntimeEffect `json:"groups"`
	After                       []RuntimeEffect   `json:"after"`
	Input                       *EffectInput      `json:"input,omitempty"`
	Tasks                       []string          `json:"tasks,omitempty"`
	Closed                      bool              `json:"closed,omitempty"`
	Donated                     bool              `json:"donated,omitempty"`
	AutoDonate                  bool              `json:"autoDonate,omitempty"`
	BreakIndex                  int               `json:"breakIndex,omitempty"`
}
type RuntimeEffect struct {
	Owner    *int              `json:"owner,omitempty"`
	Sponsor  *SponsorEffect    `json:"sponsor,omitempty"`
	ID       string            `json:"id"`
	Source   string            `json:"source"`
	Op       string            `json:"op"`
	Resource string            `json:"resource,omitempty"`
	Amount   int               `json:"amount,omitempty"`
	Tag      string            `json:"tag,omitempty"`
	Children []RuntimeEffect   `json:"children,omitempty"`
	Formula  *AmountExpression `json:"formula,omitempty"`
}
type EffectInput struct {
	CopyTrail []string `json:"copyTrail,omitempty"`
	Kind      string   `json:"kind"`
	Source    string   `json:"source"`
	Cards     []string `json:"cards,omitempty"`
	Count     int      `json:"count"`
}

func (r *Resolution) effect(source, op string, n int, tag string) RuntimeEffect {
	r.Serial++
	return RuntimeEffect{ID: strconv.Itoa(r.Serial), Source: source, Op: op, Amount: n, Tag: tag}
}
func (s *State) beginAnimals(p *Player, c Command, power int, up bool) error {
	_, _, variant := s.startingActionCard(p, "animals")
	limit := 0
	if power >= 2 {
		limit = 1
	}
	if power >= 5 {
		limit = 2
	}
	if up {
		limit = 1
		if power >= 3 {
			limit = 2
		}
	}
	if limit == 0 {
		return fmt.Errorf("动物 I 强度至少为 2")
	}
	if len(c.Cards) > 1 {
		return fmt.Errorf("请先打出并结算第一张动物，再决定第二张")
	}
	r := &Resolution{Player: p.ID, Action: "animals", Variant: variant, Power: power, Upgraded: up, Remaining: limit, Phase: "main", Groups: [][]RuntimeEffect{}, After: []RuntimeEffect{}}
	r.SmallProgramAtStart = contains(p.Played, "228")
	s.Resolution = s.inheritStartingBorrow(r)
	if variant == 2 {
		n := 4
		if up {
			n = 6
		}
		r.After = append(r.After, r.effect("animals_2", "marine_hunter", n, ""))
	}
	if variant == 4 {
		r.After = append(r.After, r.effect("animals_4", "mark", 1, ""))
	}
	if up && power >= 5 {
		// The optional reputation precedes admission and all its track rewards.
		if len(c.Cards) > 0 {
			return fmt.Errorf("强度 5 动物 II 请先选择是否获得声望，再选择动物")
		}
		s.input("animalReputation", "animals", 1, nil)
	} else if len(c.Cards) == 1 {
		if err := s.admitAnimal(c); err != nil {
			return err
		}
	}
	return s.resumeResolution()
}
func moveAction(p *Player, kind string, to int) error {
	ix := slices.IndexFunc(p.Actions, func(a ActionCard) bool { return a.Kind == kind })
	if ix < 0 || to < 1 || to > len(p.Actions) {
		return fmt.Errorf("行动卡移动无效")
	}
	a := p.Actions[ix]
	p.Actions = append(p.Actions[:ix], p.Actions[ix+1:]...)
	p.Actions = append(p.Actions, ActionCard{})
	copy(p.Actions[to:], p.Actions[to-1:])
	p.Actions[to-1] = a
	return nil
}

// No call to endTurn is allowed while this continuation or a nested choice is
// outstanding. Groups are a stack: new track rewards interrupt their parent.
func (s *State) resumeResolution() error {
	// A nested track reward can restore a continuation after the command's
	// first settle pass. Consume it before exposing the next player prompt.
	if err := s.settleTrackContinuations(); err != nil {
		return err
	}
	r := s.Resolution
	if r == nil || len(s.Pending) > 0 {
		return nil
	}
	if r.Input != nil {
		return fmt.Errorf("缺少效果输入提示")
	}
	for len(r.Groups) > 0 && len(r.Groups[0]) == 0 {
		r.Groups = r.Groups[1:]
	}
	// A ranked theft is an internal step of the already selected ability, not
	// a new simultaneous benefit. Stop only for a real tie or victim decision.
	if len(r.Groups) > 0 && len(r.Groups[0]) == 1 && r.Groups[0][0].Op == "pilfer_rank" {
		e := r.Groups[0][0]
		r.Groups = r.Groups[1:]
		if _, err := s.executePilfer(e); err != nil {
			return err
		}
		return s.resumeResolution()
	}
	if len(r.Groups) > 0 {
		s.Pending = append(s.Pending, Choice{r.Player, "effect", len(r.Groups[0]), "选择本次同时触发的下一项收益或效果；完成后再继续行动"})
		return nil
	}
	if r.MigrationDestination != 0 {
		s.input("migration", "新建特殊饲养区", r.MigrationDestination, nil)
		return nil
	}
	if r.Action == "break" {
		if len(r.After) > 0 {
			r.Groups = append(r.Groups, r.After)
			r.After = []RuntimeEffect{}
			return s.resumeResolution()
		}
		if err := s.refillChecked(false); err != nil {
			return err
		}
		r.BreakIndex++
		if r.BreakIndex < len(s.Players) {
			r.Player = (s.Active + r.BreakIndex) % len(s.Players)
			if err := s.queueBreakIncome(); err != nil {
				return err
			}
			return s.resumeResolution()
		}
		s.Resolution = nil
		s.InBreak = false
		s.checkFinalTrigger(true)
		s.log("所有玩家的收入与选择已完成，休息结束。")
		return nil
	}
	if r.Action == "cards" && r.Phase == "cardsPrelude" {
		s.input("cardsMode", "cards_2", r.Power, nil)
		return nil
	}
	if r.Action == "repeat" && r.Phase == "repeat" {
		if r.Remaining > 0 {
			s.input("repeatAction", r.RepeatAction, r.Remaining, nil)
			return nil
		}
		clearConstriction(&s.Players[r.Player], r.RepeatAction)
		s.clearVenom(r.Player, r.RepeatAction)
		if err := moveAction(&s.Players[r.Player], r.RepeatAction, 1); err != nil {
			return err
		}
		r.Phase = "after"
	}
	if r.Phase == "main" && r.Action == "build" && !r.Closed {
		if r.MigrationDestination != 0 {
			s.input("migration", "新建特殊饲养区", r.MigrationDestination, nil)
			return nil
		}
		if r.Played == 0 || r.Upgraded && r.Remaining > 0 || r.extraBuildingAvailable() {
			s.Pending = append(s.Pending, Choice{r.Player, "buildNext", r.Remaining, "选择下一栋建筑；必须先支付费用，再取得覆盖奖励"})
			return nil
		}
		r.Closed = true
	}
	if r.Phase == "main" && r.Action == "build" && r.Closed && !r.EngineerOffered {
		r.EngineerOffered = true
		if choices := s.engineerOptions(&s.Players[r.Player], r); len(choices) > 0 {
			s.input("engineerCopy", "217", 1, choices)
			return nil
		}
	}
	if r.Phase == "main" && r.sponsorExtraInput() != "" {
		if r.SponsorWindow == "before" {
			s.input(r.sponsorExtraInput(), fmt.Sprintf("sponsors_%d", r.Variant), 0, nil)
			return nil
		}
		if !r.SponsorMainStarted {
			r.SponsorMainStarted = true
			if r.SponsorMode == "money" {
				r.Closed = true
				if err := s.sponsors(&s.Players[r.Player], Command{Mode: "money"}, r.Power, r.Upgraded); err != nil {
					return err
				}
			}
		}
	}
	if r.Phase == "main" && r.Action == "sponsors" && !r.Closed {
		if r.Played == 0 || r.Upgraded && (r.Remaining > 0 || r.SponsorDiscountAvailable || s.hasZeroLevelSponsor(&s.Players[r.Player])) {
			s.Pending = append(s.Pending, Choice{r.Player, "sponsorNext", r.Remaining, "选择下一张赞助商，先检查条件与等级预算，结算后再继续"})
			return nil
		}
		r.Closed = true
	}
	if r.Phase == "main" && r.sponsorExtraInput() != "" && !r.SponsorExtraUsed && r.SponsorWindow != "done" {
		r.SponsorWindow = "after"
		s.input(r.sponsorExtraInput(), fmt.Sprintf("sponsors_%d", r.Variant), 1, nil)
		return nil
	}
	if r.Phase == "main" && r.Action == "association" && !r.Closed {
		if r.AutoDonate && r.Played > 0 {
			r.AutoDonate = false
			if err := s.donateInResolution(); err != nil {
				return err
			}
			if len(s.Pending) > 0 {
				return nil
			}
		}
		if !r.Closed && (r.Played == 0 || r.Upgraded) {
			s.Pending = append(s.Pending, Choice{r.Player, "associationNext", r.Remaining, "选择下一种协会任务，或完成任务后捐赠／结束行动"})
			return nil
		}
		r.Closed = true
	}
	if r.Phase == "main" && r.Action == "animals" && r.Remaining > 0 {
		s.Pending = append(s.Pending, Choice{r.Player, "animalNext", r.Remaining, "选择下一张动物与安置位置；已打出至少一张后也可结束行动"})
		return nil
	}
	if r.Phase == "main" && r.Action == "animals" {
		if waiting, err := s.continueSmallAnimalProgram(); waiting || err != nil {
			return err
		}
	}
	if r.Phase == "main" {
		if parent := s.repeatParent(); parent != nil && parent.RepeatAction == r.Action {
			for _, e := range r.After {
				parent.Serial++
				e.ID = "after-" + strconv.Itoa(parent.Serial)
				parent.After = append(parent.After, e)
			}
			r.After = nil
		} else {
			if err := s.completeActionCard(r); err != nil {
				return err
			}
		}
		r.Phase = "after"
		if len(r.After) > 0 {
			r.Groups = append(r.Groups, r.After)
			r.After = []RuntimeEffect{}
			return s.resumeResolution()
		}
	}
	if len(r.After) > 0 && contains([]string{"track_bonus", "pre_action_bonus", "sponsor_trigger"}, r.Action) {
		// A reward window is not a new action. Its deferred effects belong to
		// the interrupted owner's action (or their income phase), including
		// when another bonus window is nested between them.
		for i := len(s.ResolutionStack) - 1; i >= 0; i-- {
			parent := s.ResolutionStack[i]
			if parent.Player != r.Player || contains([]string{"track_bonus", "pre_action_bonus", "sponsor_trigger"}, parent.Action) {
				continue
			}
			for _, e := range r.After {
				parent.Serial++
				e.ID = "nested-after-" + strconv.Itoa(parent.Serial)
				parent.After = append(parent.After, e)
			}
			r.After = nil
			break
		}
	}
	if len(r.After) > 0 {
		r.Groups = append(r.Groups, r.After)
		r.After = nil
		return s.resumeResolution()
	}
	if len(r.ReturnPending) > 0 {
		s.Pending = append(r.ReturnPending, s.Pending...)
		r.ReturnPending = nil
	}
	if n := len(s.ResolutionStack); n > 0 {
		s.Resolution = s.ResolutionStack[n-1]
		s.ResolutionStack = s.ResolutionStack[:n-1]
		return s.resumeResolution()
	}
	if r.Action == "track_bonus" || r.Action == "pre_action_bonus" {
		s.Resolution = nil
		return s.settleTrackContinuations()
	}
	if !r.HarborOffered && s.harborAvailable(&s.Players[r.Player]) {
		r.HarborOffered = true
		s.input("harborAfter", "商业港口：可在行动后弃牌换钱", 1, nil)
		return nil
	}
	s.Resolution = nil
	s.Players[r.Player].TurnsTaken++
	s.Turn++
	return nil
}
func isResolutionChoice(kind string) bool {
	return kind == "sponsorNext" || kind == "animalNext" || kind == "associationNext" || kind == "buildNext" || kind == "effect" || kind == "effectInput"
}
func (s *State) chooseResolution(c Command) error {
	r := s.Resolution
	if r == nil || r.Player != c.Player || len(s.Pending) == 0 || s.Pending[0].Player != c.Player {
		return fmt.Errorf("当前没有可处理的行动效果")
	}
	q := s.Pending[0]
	if !isResolutionChoice(q.Kind) {
		return fmt.Errorf("须先结算里程碑或其他中断选择")
	}
	s.Pending = s.Pending[1:]
	switch q.Kind {
	case "sponsorNext":
		if c.Choice == "finish" {
			if r.Played == 0 {
				return fmt.Errorf("赞助商打牌行动至少须打出1张")
			}
			r.Closed = true
		} else if err := s.admitSponsor(c); err != nil {
			return err
		}
	case "buildNext":
		if c.Choice == "finish" {
			if r.Played == 0 && !r.ExtraBuildingDone {
				return fmt.Errorf("建造行动至少完成一栋建筑")
			}
			r.Closed = true
		} else {
			if err := s.buildStep(c); err != nil {
				return err
			}
		}
	case "associationNext":
		if c.Choice == "determination" {
			if err := s.associationDetermination(); err != nil {
				return err
			}
		} else if c.Choice == "takeCard" {
			if err := s.associationTakeCard(); err != nil {
				return err
			}
		} else if c.Choice == "finish" {
			if r.Played == 0 {
				return fmt.Errorf("协会行动至少完成一项任务")
			}
			r.Closed = true
		} else if c.Choice == "donate" {
			if err := s.donateInResolution(); err != nil {
				return err
			}
		} else {
			if err := s.associationStep(c); err != nil {
				return err
			}
		}
	case "animalNext":
		if c.Choice == "finish" {
			if r.Played == 0 {
				return fmt.Errorf("动物行动至少打出一张动物")
			}
			r.Remaining = 0
		} else {
			if err := s.admitAnimal(c); err != nil {
				return err
			}
		}
	case "effect":
		if len(r.Groups) == 0 {
			return fmt.Errorf("没有待结算的效果")
		}
		ix := slices.IndexFunc(r.Groups[0], func(e RuntimeEffect) bool { return e.ID == c.Choice })
		if ix < 0 {
			return fmt.Errorf("请选择当前效果组中的效果编号")
		}
		e := r.Groups[0][ix]
		r.Groups[0] = append(r.Groups[0][:ix], r.Groups[0][ix+1:]...)
		if err := s.executeEffect(e); err != nil {
			return err
		}
	case "effectInput":
		if err := s.resolveEffectInput(c); err != nil {
			return err
		}
	}
	return s.resumeResolution()
}
func (s *State) input(kind, source string, n int, cards []string) {
	r := s.Resolution
	r.Input = &EffectInput{Kind: kind, Source: source, Count: n, Cards: cards}
	s.Pending = append(s.Pending, Choice{r.Player, "effectInput", n, "处理 " + trainingLabel(source) + "：" + trainingLabel(kind)})
}
func abilitySupported(a Ability) bool {
	if additionalAnimalAbility(a.Type) {
		return true
	}
	if strings.HasPrefix(a.Type, "boost_") {
		return contains([]string{"boost_animal", "boost_association", "boost_sponsors", "boost_card", "boost_building"}, a.Type)
	}
	return contains([]string{"sprint", "pack", "hunter", "clever", "determination", "iconic_animal", "sun_bathing", "resistance", "sponsor_magnet", "snapping_1", "snapping_2", "flock_animal", "adapt", "sea_animal_magnet", "conservation_point", "reputation", "appeal", "money"}, a.Type)
}
func (s *State) animalProgram(d Definition) error {
	if d.Kind != "animal" {
		return fmt.Errorf("%s 不是动物", d.ID)
	}
	for _, a := range append(append([]Ability{}, s.animalAbilities(d)...), d.Animal.Reef...) {
		if !abilitySupported(a) {
			return fmt.Errorf("%s 的 %s 尚未实现完整结算，拒绝跳过", d.ID, a.Type)
		}
	}
	if err := s.checkSponsors(); err != nil {
		return err
	}
	for _, id := range s.Players[s.Resolution.Player].Played {
		if contains(s.Players[s.Resolution.Player].Rescued, id) {
			continue
		}
		x, err := s.definition(id)
		if err != nil {
			return err
		}
		if d.Animal.IsReef && x.Kind == "animal" {
			for _, a := range x.Animal.Reef {
				if !abilitySupported(a) {
					return fmt.Errorf("珊瑚触发 %s/%s 尚未接入", id, a.Type)
				}
			}
		}
	}
	return nil
}

func (s *State) admitAnimal(c Command) error {
	r := s.Resolution
	p := &s.Players[r.Player]
	if r.Phase != "main" || r.Remaining < 1 || len(c.Cards) != 1 {
		return fmt.Errorf("请为当前出牌选择恰好一张动物")
	}
	id := c.Cards[0]
	d, err := s.definition(id)
	if err != nil {
		return err
	}
	if err = s.animalProgram(d); err != nil {
		return err
	}
	from := -1
	if !contains(p.Hand, id) {
		if !r.Upgraded {
			return fmt.Errorf("动物 I 只能从手牌打出")
		}
		from = slices.Index(s.Display, id)
		if from < 0 || from+1 > ReputationRange(p.Reputation) {
			return fmt.Errorf("动物不在手牌或声望范围内")
		}
	}
	if contains(p.Played, id) {
		return fmt.Errorf("该动物已在园内")
	}
	if err = wazaAnimalAllowed(p, d.Animal); err != nil {
		return err
	}
	extraAllowance := 0
	if c.UseBonus != "" {
		if c.UseBonus != "ignore_animal_requirements_3" {
			return fmt.Errorf("此奖励板块不能用于动物前置条件")
		}
		if err = p.spendBonus(c.UseBonus); err != nil {
			return err
		}
		extraAllowance = 3
	}
	conditions := d.Animal
	if c.AnimalWaiverRequirement != "" && !c.AnimalWaiver {
		return fmt.Errorf("动物1前置选择须同时启用单只豁免模式")
	}
	if c.AnimalExtraPayment && (r.Variant != 3 || !r.Upgraded) {
		return fmt.Errorf("额外付2钱换1魅力仅用于动物3 II的本次入园")
	}
	if c.AnimalWaiver {
		var err error
		conditions, err = s.applyMarineAnimalWaiver(p, c, conditions)
		if err != nil {
			return err
		}
	}
	if c.Camouflage != "" {
		if !contains(p.Camouflages, c.Camouflage) || c.Camouflage == id || !contains(conditions.Requirements, c.IgnoreRequirement) {
			return fmt.Errorf("请选择尚未使用的伪装机会及本动物的一个印刷前置条件")
		}
		conditions.Requirements = remove(append([]string{}, conditions.Requirements...), c.IgnoreRequirement)
		p.Camouflages = remove(p.Camouflages, c.Camouflage)
	} else if c.IgnoreRequirement != "" && !c.AnimalWaiver {
		return fmt.Errorf("忽略条件须指定伪装机会")
	}
	if err = s.animalConditionsWithAllowance(p, conditions, extraAllowance); err != nil {
		return err
	}
	beforeIcons, err := s.Icons(p.ID)
	if err != nil {
		return err
	}
	tower := towerReward(p, c)
	if err = s.accommodate(p, d, c); err != nil {
		return err
	}
	if tower {
		tower = slices.ContainsFunc(p.Enclosures, func(e Enclosure) bool { return e.ID == c.Enclosures[0] && e.Animal == id })
	}
	price, err := s.animalAdmissionValue(p, d, r, from)
	if err != nil {
		return err
	}
	cost := price.Current
	// v27 provisional policy: choose each optional Animals 3 II payment at
	// admission, before any of this animal's immediate gains can finance it.
	if c.AnimalExtraPayment {
		cost += 2
	}
	if p.Money < cost {
		return fmt.Errorf("%s 需要先支付 %d 钱币", d.Name, cost)
	}
	p.Money -= cost
	markerOwner, wasMarked := s.DisplayMarks[id]
	ownMarkedPlay := from >= 0 && wasMarked && markerOwner == p.ID && r.Variant == 4 && r.Upgraded
	if from < 0 {
		p.Hand = remove(p.Hand, id)
	} else {
		if _, err = s.leaveDisplay(from, false); err != nil {
			return err
		}
	}
	p.Played = append(p.Played, id)
	r.AnimalsPlayed = append(r.AnimalsPlayed, id)
	r.Played++
	r.Remaining--
	group := []RuntimeEffect{}
	if c.AnimalExtraPayment {
		e := r.effect("animals_3", "gain", 1, "")
		e.Resource = "appeal"
		group = append(group, e)
	}
	if ownMarkedPlay {
		e := r.effect("animals_4", "gain", 1, "")
		e.Resource = "reputation"
		group = append(group, e)
	}
	if tower {
		e := r.effect("观测塔", "gain", 2, "")
		e.Resource = "appeal"
		group = append(group, e)
	}
	for _, item := range []struct {
		k string
		n int
	}{{"appeal", d.Animal.Appeal}, {"conservation", d.Animal.Conservation}, {"reputation", d.Animal.Reputation}} {
		if item.n > 0 {
			e := r.effect(id, "gain", item.n, "")
			e.Resource = item.k
			group = append(group, e)
		}
	}
	add := func(source string, a Ability) {
		if a.Type == "flock_animal" {
			return
		}
		e := r.effect(source, a.Type, a.Number(), a.Text())
		if afterActionAbility(a.Type) {
			r.After = append(r.After, e)
		} else {
			group = append(group, e)
		}
	}
	for _, a := range s.animalAbilities(d) {
		add(id, a)
	}
	if d.Animal.IsReef {
		for _, old := range p.Played {
			if contains(p.Rescued, old) {
				continue
			}
			x, e := s.definition(old)
			if e != nil {
				return e
			}
			for _, a := range x.Animal.Reef {
				add(old, a)
			}
		}
	}
	if len(group) > 0 {
		r.Groups = append([][]RuntimeEffect{group}, r.Groups...)
	}
	if err = s.queueIconTriggers(p, beforeIcons); err != nil {
		return err
	}
	if err = s.queueAnimalSponsorTriggers(p, d); err != nil {
		return err
	}
	if err = s.queueContinentTriggers(p, d, c); err != nil {
		return err
	}
	s.log(fmt.Sprintf("%s 安置 %s（%s），支付 %d；先结算即时效果", p.Name, d.Name, id, cost))
	return nil
}
func (s *State) animalConditions(p *Player, a AnimalFacts) error {
	return s.animalConditionsWithAllowance(p, a, 0)
}
func (s *State) animalConditionsWithAllowance(p *Player, a AnimalFacts, extra int) error {
	icons, err := s.Icons(p.ID)
	if err != nil {
		return err
	}
	counts := map[string]int{}
	order := []string{}
	for _, q := range a.Requirements {
		if counts[q] == 0 {
			order = append(order, q)
		}
		counts[q]++
	}
	allowance := extra
	for _, m := range s.sponsorModifiers(p, "waive_one_animal_requirement") {
		if isSizeClass(a.Size, m.SizeClass) {
			allowance++
		}
	}
	x := specialFor(p)
	if x.ID == "research_institute" && allCovered(p, x.Activation) {
		allowance++
	}
	missing := 0
	var reasons []string
	for _, q := range order {
		n := counts[q]
		deficit := 0
		reason := ""
		switch q {
		case "partner_zoo":
			found := false
			for _, t := range a.Tags {
				if contains(p.Partners, t) {
					found = true
				}
			}
			if !found {
				deficit = n
				reason = "缺少对应洲别的合作动物园"
			}
		case "animals_ii":
			_, ok := s.effectiveAction(p, "animals")
			if !ok {
				deficit = n
				reason = "动物行动卡须升到 II"
			}
		case "university":
			deficit = max(0, n-len(p.Universities))
			reason = fmt.Sprintf("还缺 %d 所大学", deficit)
		case "reputation_3":
			if p.Reputation < 3 {
				deficit = n
				reason = fmt.Sprintf("声望还差 %d（需要 3）", 3-p.Reputation)
			}
		default:
			deficit = max(0, n-icons[canonicalTag(q)])
			reason = fmt.Sprintf("还缺 %d 枚%s图标", deficit, trainingLabel(canonicalTag(q)))
		}
		missing += deficit
		if deficit > 0 {
			reasons = append(reasons, reason)
		}
	}
	if missing > allowance {
		if allowance > 0 {
			reasons = append(reasons, fmt.Sprintf("可减免其中 %d 项", allowance))
		}
		return fmt.Errorf("%s", strings.Join(reasons, "；"))
	}
	return nil
}

func (s *State) accommodate(p *Player, d Definition, c Command) error {
	a := d.Animal
	if c.Mode == "flock" {
		for _, ability := range a.Abilities {
			if ability.Type == "flock_animal" {
				for _, old := range p.Played {
					x, e := s.definition(old)
					if e != nil {
						return e
					}
					if x.Kind == "animal" && contains(x.Animal.Tags, "herbivore") && x.Animal.Size >= ability.Number() {
						return nil
					}
				}
			}
		}
		return fmt.Errorf("没有满足印刷饲养区需求的其他食草动物，不能群集动物入场")
	}
	if len(c.Allocation) > 0 {
		kind := ""
		sum := 0
		used := []*Enclosure{}
		for enclosure, n := range c.Allocation {
			ix := slices.IndexFunc(p.Enclosures, func(e Enclosure) bool { return e.ID == enclosure })
			if ix < 0 || n < 0 {
				return fmt.Errorf("安置容量无效")
			}
			e := &p.Enclosures[ix]
			thisKind := e.Kind
			if thisKind == "small_aquarium" || thisKind == "large_aquarium" || thisKind == "tunnel" {
				thisKind = "aquarium"
			}
			if kind != "" && kind != thisKind {
				return fmt.Errorf("动物不能跨不同类型特殊馆拆分")
			}
			kind = thisKind
			capacity := map[string]int{"small_aquarium": 2, "large_aquarium": 5, "tunnel": 2, "reptile_house": 7, "large_bird_aviary": 5, "petting_zoo": 3}[e.Kind]
			if capacity == 0 {
				return fmt.Errorf("这不是特殊动物馆")
			}
			busy := 0
			for _, v := range e.Spaces {
				busy += v
			}
			if busy+n > capacity {
				return fmt.Errorf("特殊馆容量不足")
			}
			if !animalTerrainSatisfied(p, e.Cells, a) {
				return fmt.Errorf("每个使用的馆都必须满足水岩邻接")
			}
			sum += n
			used = append(used, e)
		}
		need := -1
		for _, sp := range a.Special {
			if sp.Type == kind {
				need = sp.Capacity
			}
		}
		if need < 0 || need != sum || need == 0 && len(used) != 1 {
			return fmt.Errorf("该动物所需 %s 容量与分配不符", kind)
		}
		for _, e := range used {
			if need > 0 && c.Allocation[e.ID] == 0 {
				return fmt.Errorf("非零容量不能附加零格分配")
			}
			if e.Spaces == nil {
				e.Spaces = map[string]int{}
			}
			e.Spaces[d.ID] += c.Allocation[e.ID]
		}
		return nil
	}
	if !a.Standard || len(c.Enclosures) != 1 {
		return fmt.Errorf("请选择一种本牌允许的安置方式")
	}
	ix := slices.IndexFunc(p.Enclosures, func(e Enclosure) bool { return e.ID == c.Enclosures[0] })
	if ix < 0 {
		return fmt.Errorf("饲养区不存在")
	}
	e := &p.Enclosures[ix]
	if e.Kind != "enclosure" || e.Animal != "" || effectiveEnclosureSize(p, *e) < a.Size {
		return fmt.Errorf("需要至少 %d 格的空标准饲养区", a.Size)
	}
	if !animalTerrainSatisfied(p, e.Cells, a) {
		return fmt.Errorf("标准饲养区水岩邻接不足")
	}
	e.Animal = d.ID
	return nil
}
func terrainNeighborCount(p *Player, cells []Hex, terrain string) int {
	seen := map[Hex]bool{}
	if p.MapID == "" {
		// Retain the original board for legacy unit fixtures.
		for _, h := range cells {
			for _, c := range Board() {
				if liveTerrain(p, c) == terrain && adjacent(h, c.Hex) {
					seen[c.Hex] = true
				}
			}
		}
		return len(seen)
	}
	board := mapBoardIndex(p.MapID)
	for _, h := range cells {
		// Exactly these six coordinates can pass adjacent(h, c.Hex).
		// Only count each live terrain cell once across the entire building.
		for _, direction := range directions {
			neighbor := Hex{h.Q + direction.Q, h.R + direction.R}
			if c, ok := board[neighbor]; ok && !seen[neighbor] && liveTerrain(p, c) == terrain {
				seen[neighbor] = true
			}
		}
	}
	return len(seen)
}

func (s *State) executeEffect(e RuntimeEffect) error {
	r := s.Resolution
	if e.Owner != nil && *e.Owner != r.Player {
		owner := *e.Owner
		if owner < 0 || owner >= len(s.Players) {
			return fmt.Errorf("效果所有者无效")
		}
		e.Owner = nil
		s.ResolutionStack = append(s.ResolutionStack, r)
		s.Resolution = &Resolution{Player: owner, Action: "sponsor_trigger", Phase: "after", Closed: true, Groups: [][]RuntimeEffect{{e}}}
		return nil
	}
	p := &s.Players[r.Player]
	s.log(p.Name + " 结算 " + e.Source + "：" + effectLabel(e))
	if e.Op == "sponsor_effect" {
		return s.executeSponsorEffect(e)
	}
	if handled, err := s.executeAnimalChoiceEffect(e); handled || err != nil {
		return err
	}
	if handled, err := s.executeMapEffect(e); handled || err != nil {
		return err
	}
	switch e.Op {
	case "archeologist":
		if choices := s.uncoveredMapBonuses(p); len(choices) > 0 {
			s.input("archeologistBonus", "221", 1, choices)
		}
	case "repeat_map_bonus":
		bonus, ok := mapFor(p).PlacementBonuses[e.Tag]
		if !ok || e.Amount != 2 {
			return fmt.Errorf("发掘场的覆盖奖励定义无效")
		}
		groups := [][]RuntimeEffect{}
		for i := 0; i < e.Amount; i++ {
			es, err := s.mapEffects(e.Source+fmt.Sprintf("（第%d次）", i+1), bonus.Effects, bonus.Timing)
			if err != nil {
				return err
			}
			groups = append(groups, es)
		}
		r.Groups = append(groups, r.Groups...)
	case "appeal_income":
		return s.gain(p, "money", appealIncome(p.Appeal))
	case "kiosk_income":
		return s.gain(p, "money", kioskIncome(p))
	case "map_income":
		return s.gain(p, "money", mapIncome(p)+p.Income)
	case "break_income":
		s.gain(p, "money", appealIncome(p.Appeal)+kioskIncome(p)+mapIncome(p)+p.Income)
	case "take_in_range":
		s.input("takeInRange", e.Source, 1, nil)
	case "free_build_2":
		s.input("freeBuild2", e.Source, 1, nil)
	case "group":
		r.Groups = append([][]RuntimeEffect{e.Children}, r.Groups...)
	case "project_cube":
		available := []string{}
		for _, id := range cubeBonusIDs(p) {
			if !contains(p.Bonuses, id) {
				available = append(available, id)
			}
		}
		if len(available) > 0 {
			s.input("projectCube", e.Source, 1, available)
		}
	case "project_search":
		// A project reward is mandatory; unlike the university opportunity it
		// resolves the shared search directly without offering a skip input.
		return s.universitySearch(e.Tag)
	case "project_gain", "project_hunter":
		n := e.Amount
		if e.Formula != nil {
			v, err := s.amount(p.ID, *e.Formula)
			if err != nil {
				return err
			}
			n = v
		}
		if e.Op == "project_gain" {
			return s.gain(p, e.Resource, n)
		} else {
			return s.executeEffect(RuntimeEffect{Source: e.Source, Op: "hunter", Amount: n})
		}
	case "defer_clever":
		r.After = append(r.After, r.effect(e.Source, "clever", 0, ""))
	case "reef_all":
		group := []RuntimeEffect{}
		for _, id := range p.Played {
			if contains(p.Rescued, id) {
				continue
			}
			d, err := s.definition(id)
			if err != nil {
				return err
			}
			for _, a := range d.Animal.Reef {
				if !abilitySupported(a) {
					return fmt.Errorf("珊瑚效果 %s/%s 尚未接入", id, a.Type)
				}
				x := r.effect(id, a.Type, a.Number(), a.Text())
				if afterActionAbility(a.Type) {
					r.After = append(r.After, x)
				} else {
					group = append(group, x)
				}
			}
		}
		r.Groups = append([][]RuntimeEffect{group}, r.Groups...)
	case "gain":
		return s.gain(p, e.Resource, e.Amount)
	case "sprint":
		s.gain(p, "draw", e.Amount)
	case "pack":
		icons, err := s.Icons(p.ID)
		if err != nil {
			return err
		}
		s.gain(p, "appeal", icons["predator"])
	case "iconic_animal":
		n := 0
		for i := range s.Players {
			icons, err := s.Icons(i)
			if err != nil {
				return err
			}
			n += icons[e.Tag]
		}
		s.gain(p, "appeal", min(8, n))
	case "conservation_point":
		s.gain(p, "conservation", e.Amount)
	case "reputation", "appeal", "money":
		return s.gain(p, e.Op, e.Amount)
	case "hunter":
		s.Revealed = []string{}
		any := false
		for i := 0; i < e.Amount; i++ {
			id := s.draw()
			if id == "" {
				break
			}
			s.Revealed = append(s.Revealed, id)
			d, err := s.definition(id)
			if err != nil {
				return err
			}
			if d.Kind == "animal" {
				any = true
			}
		}
		s.log(fmt.Sprintf("%s 狩猎公开翻牌 %v", p.Name, s.Revealed))
		if any {
			s.input("hunter", e.Source, 1, nil)
		} else {
			s.Discard = append(s.Discard, s.Revealed...)
			s.log(p.Name + " 狩猎未翻到动物，全部置入弃牌堆，不取得牌")
			s.Revealed = []string{}
		}
	case "sun_bathing":
		s.input(e.Op, e.Source, e.Amount, nil)
	case "clever":
		s.input(e.Op, e.Source, 1, nil)
	case "marine_clever":
		s.input("marineClever", e.Source, e.Amount, nil)
	case "boost_animal", "boost_association", "boost_sponsors", "boost_card", "boost_building":
		s.input(e.Op, e.Source, 1, nil)
	case "resistance", "adapt":
		n := e.Amount
		if e.Op == "resistance" {
			n = 2
		}
		drawn := s.drawObjectives(n)
		if len(drawn) == 0 {
			return nil
		}
		if e.Op == "adapt" {
			p.Objectives = append(p.Objectives, drawn...)
			s.input(e.Op, e.Source, len(drawn), nil)
		} else {
			s.input(e.Op, e.Source, 1, drawn)
		}
	case "sponsor_magnet", "sea_animal_magnet", "animal_magnet":
		kind := "sponsor"
		if e.Op == "sea_animal_magnet" {
			kind = "sea_animal"
		}
		if e.Op == "animal_magnet" {
			kind = "animal"
		}
		return s.takeMatchingDisplay(p, kind)
	case "snapping_1", "snapping_2":
		n := 1
		if e.Op == "snapping_2" {
			n = 2
		}
		if slices.ContainsFunc(s.Display, func(id string) bool { return id != "" }) {
			s.input("snap", e.Source, n, nil)
		}
	default:
		return fmt.Errorf("未实现效果 %s，不能静默忽略", e.Op)
	}
	return nil
}
func selectedCards(cards, from []string, n int, exact bool) error {
	if len(cards) > n || exact && len(cards) != n {
		return fmt.Errorf("牌数选择无效，需要 %d 张（exact=%v）", n, exact)
	}
	seen := map[string]bool{}
	for _, id := range cards {
		if seen[id] || !contains(from, id) {
			return fmt.Errorf("牌不在可选范围或重复")
		}
		seen[id] = true
	}
	return nil
}
func (s *State) resolveEffectInput(c Command) error {
	r := s.Resolution
	in := r.Input
	if in == nil {
		return fmt.Errorf("没有待处理效果输入")
	}
	p := &s.Players[r.Player]
	r.Input = nil
	if handled, err := s.marineActionInput(c, in); handled || err != nil {
		return err
	}
	if handled, err := s.sponsorInput(c, in); handled || err != nil {
		return err
	}
	if handled, err := s.bonusInput(c, in); handled || err != nil {
		return err
	}
	if handled, err := s.animalChoiceInput(c, in); handled || err != nil {
		return err
	}
	if handled, err := s.mapInput(c, in); handled || err != nil {
		return err
	}
	switch in.Kind {
	case "cardsDraw":
		return s.chooseCardsDraw(c)
	case "animalReputation":
		if c.Choice == "gain" {
			s.log(p.Name + " 选择动物 II 行动开始时获得 1 声望")
			return s.gain(p, "reputation", 1)
		}
		if c.Choice != "skip" {
			return fmt.Errorf("请选择获得 1 声望或放弃；之后仍须打出至少一只动物")
		}
		s.log(p.Name + " 放弃动物 II 行动开始时的 1 声望")
	case "repeatAction":
		return s.continueMultiplier(c, in)
	case "migration":
		return s.migrateAnimal(c)
	case "projectCube":
		return s.resolveCube(c, in)
	case "freeBuild2":
		if c.Choice != "skip" {
			if len(c.Cells) != 2 || !validShape(c.Cells) {
				return fmt.Errorf("免费饲养区必须是固定 2 格形状")
			}
			_, up := s.effectiveAction(p, "build")
			if err := ValidateBuild(p, c.Cells, up); err != nil {
				return err
			}
			p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Kind: "enclosure", Cells: c.Cells})
			if err := s.placementRewards(p, c.Cells); err != nil {
				return err
			}
		}
	case "takeInRange":
		if c.Choice == "deck" {
			if err := s.requireAnimalWitnessBeforeBlindDraw(p.ID); err != nil {
				return err
			}
			s.gain(p, "draw", 1)
		} else {
			if len(c.Slots) != 1 {
				return fmt.Errorf("请选择牌库或声望范围内一张牌")
			}
			i := c.Slots[0]
			if i < 0 || i >= len(s.Display) || s.Display[i] == "" || i+1 > ReputationRange(p.Reputation) {
				return fmt.Errorf("超出声望范围")
			}
			if err := s.takeDisplay(p, i); err != nil {
				return err
			}
		}
	case "hunter":
		if err := selectedCards(c.Cards, s.Revealed, 1, true); err != nil {
			return err
		}
		d, err := s.definition(c.Cards[0])
		if err != nil {
			return err
		}
		if d.Kind != "animal" {
			return fmt.Errorf("狩猎只能保留动物")
		}
		p.Hand = append(p.Hand, c.Cards[0])
		s.log(fmt.Sprintf("%s 狩猎保留动物 %s，其余公开牌弃置", p.Name, c.Cards[0]))
		s.Discard = append(s.Discard, remove(s.Revealed, c.Cards[0])...)
		s.Revealed = []string{}
	case "sun_bathing":
		if err := selectedCards(c.Cards, p.Hand, in.Count, false); err != nil {
			return err
		}
		for _, id := range c.Cards {
			p.Hand = remove(p.Hand, id)
			s.Discard = append(s.Discard, id)
		}
		s.gain(p, "money", 4*len(c.Cards))
	case "clever":
		if c.Choice != "skip" {
			if err := moveAction(p, c.Target, 1); err != nil {
				return err
			}
		}
	case "boost_animal", "boost_association", "boost_sponsors", "boost_card", "boost_building":
		if c.Choice != "skip" {
			to, err := strconv.Atoi(c.Choice)
			if err != nil || to != 1 && to != 5 {
				return fmt.Errorf("推动只能移至 1 或 5，或跳过")
			}
			kind := map[string]string{"boost_animal": "animals", "boost_association": "association", "boost_sponsors": "sponsors", "boost_card": "cards", "boost_building": "build"}[in.Kind]
			if err := moveAction(p, kind, to); err != nil {
				return err
			}
		}
	case "resistance":
		if err := selectedCards(c.Cards, in.Cards, 1, true); err != nil {
			return err
		}
		p.Objectives = append(p.Objectives, c.Cards[0])
		s.ObjectiveDiscard = append(s.ObjectiveDiscard, remove(in.Cards, c.Cards[0])...)
	case "adapt":
		if err := selectedCards(c.Cards, p.Objectives, in.Count, true); err != nil {
			return err
		}
		for _, id := range c.Cards {
			p.Objectives = remove(p.Objectives, id)
			s.ObjectiveDiscard = append(s.ObjectiveDiscard, id)
		}
	case "snap":
		if len(c.Slots) != 1 {
			return fmt.Errorf("请选择一张展示区卡牌")
		}
		i := c.Slots[0]
		if i < 0 || i >= len(s.Display) || s.Display[i] == "" {
			return fmt.Errorf("该槽位没有牌")
		}
		if err := s.takeDisplay(p, i); err != nil {
			return err
		}
		if in.Count == 2 {
			s.input("snapRefill", in.Source, 1, nil)
		}
	case "snapRefill":
		if c.Choice == "refill" {
			if err := s.refillChecked(false); err != nil {
				return err
			}
		} else if c.Choice != "skip" {
			return fmt.Errorf("选择立即补列或保留空位")
		}
		if slices.ContainsFunc(s.Display, func(id string) bool { return id != "" }) {
			s.input("snap", in.Source, 1, nil)
		}
	default:
		return fmt.Errorf("未实现选择 %s", in.Kind)
	}
	return nil
}
func (s *State) drawObjectives(n int) []string {
	out := []string{}
	for i := 0; i < n; i++ {
		if len(s.ObjectiveDeck) == 0 {
			s.ObjectiveDeck = s.ObjectiveDiscard
			s.ObjectiveDiscard = []string{}
			s.shuffle(s.ObjectiveDeck)
		}
		if len(s.ObjectiveDeck) == 0 {
			break
		}
		out = append(out, s.ObjectiveDeck[0])
		s.ObjectiveDeck = s.ObjectiveDeck[1:]
	}
	return out
}
