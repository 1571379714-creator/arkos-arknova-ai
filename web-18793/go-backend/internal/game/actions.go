package game

import (
	"fmt"
	"slices"
)

// Apply never mutates input, including on a rejected or partially resolved action.
func Apply(old *State, cmd Command) (*State, error) {
	if cmd.Kind == "choice" && cmd.Choice == "deckRemaining" {
		return old.drawRemainingCards(cmd)
	}
	s, err := applyCommand(old, cmd)
	if err != nil {
		return nil, err
	}
	// A final reveal leaves no reversible work. Retain the window if a free
	// operation is still available; the player must be allowed to use it first.
	if s.AwaitingConfirmation && len(s.Pending) == 0 && s.Resolution == nil && InformationBoundary(old, s) != "" && !s.hasOptionalTurnOperation() {
		s.AwaitingConfirmation = false
		s.ConfirmationEnabled = false
		if err = s.endTurn(); err != nil {
			return nil, err
		}
	}
	return s, nil
}

func applyCommand(old *State, cmd Command) (*State, error) {
	s := Clone(old)
	if cmd.Player < 0 || cmd.Player >= len(s.Players) {
		return nil, fmt.Errorf("玩家身份无效")
	}
	if s.Phase == "ended" {
		return nil, fmt.Errorf("游戏已结束，可查看回放或新建房间")
	}
	if s.Phase == "actionDraft" {
		if cmd.Kind != "actionDraft" {
			return nil, fmt.Errorf("请先完成海洋行动卡轮抽")
		}
		if err := s.chooseActionDraft(cmd); err != nil {
			return nil, err
		}
		return s, nil
	}
	if s.Resolution != nil && s.Resolution.Action == "venom_repair" {
		return nil, fmt.Errorf("毒费不足，须先修订本回合；其他操作暂不可执行")
	}
	if cmd.Kind == "confirmTurn" {
		if !s.AwaitingConfirmation || s.Active != cmd.Player || len(s.Pending) > 0 || s.Resolution != nil {
			return nil, fmt.Errorf("当前不能确认结束回合")
		}
		s.AwaitingConfirmation = false
		s.ConfirmationEnabled = false
		if err := s.endTurn(); err != nil {
			return nil, err
		}
		return s, nil
	}
	if cmd.Kind == "returnStored" {
		if s.Phase != "playing" && s.Phase != "exerciseComplete" {
			return nil, fmt.Errorf("储藏卡只能在对局中取回")
		}
		if err := s.returnStored(&s.Players[cmd.Player], cmd.Cards); err != nil {
			return nil, err
		}
		return s, nil
	}
	if cmd.Kind == "harbor" {
		if s.Active != cmd.Player || s.Phase != "playing" || s.InBreak {
			return nil, fmt.Errorf("商业港口只能在自己的回合使用")
		}
		if err := s.useHarbor(&s.Players[cmd.Player], cmd.Cards); err != nil {
			return nil, err
		}
		return s, nil
	}
	if cmd.Kind == "useBonus" {
		if err := s.useTrackTile(cmd); err != nil {
			return nil, err
		}
		if err := s.resumeResolution(); err != nil {
			return nil, err
		}
		return s, nil
	}
	if cmd.Kind == "choice" {
		preActionBonus := s.awaitingActionAfterBonus()
		var err error
		if len(s.Pending) > 0 && (s.Pending[0].Kind == "conservationBonus" || s.Pending[0].Kind == "reputationBonus") {
			err = s.chooseTrackBonus(cmd)
		} else if s.Resolution != nil && len(s.Pending) > 0 && isResolutionChoice(s.Pending[0].Kind) {
			err = s.chooseResolution(cmd)
		} else {
			err = s.choose(cmd)
		}
		if err != nil {
			return nil, err
		}
		if err = s.settleTrackContinuations(); err != nil {
			return nil, err
		}
		if err = s.resumeResolution(); err != nil {
			return nil, err
		}
		if s.Resolution == nil && !preActionBonus {
			if err = s.endTurn(); err != nil {
				return nil, err
			}
		}
		return s, nil
	}
	if cmd.Kind != "action" {
		return nil, fmt.Errorf("未知命令类型")
	}
	if len(s.Pending) > 0 {
		return nil, fmt.Errorf("请先完成起手、弃牌或奖励选择")
	}
	if s.Active != cmd.Player {
		return nil, fmt.Errorf("现在不是你的回合")
	}
	if s.Phase != "playing" {
		return nil, fmt.Errorf("对局尚未开始")
	}
	if s.AwaitingConfirmation {
		return nil, fmt.Errorf("请先确认结束回合，或撤回当前操作")
	}
	s.ConfirmationEnabled = cmd.ConfirmTurn

	if err := s.startAction(cmd); err != nil {
		return nil, err
	}
	if s.Resolution == nil {
		if err := s.endTurn(); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// Every action, including draw/discard and taking X, keeps one continuation
// until its rewards, nested actions and after-action effects have resolved.
func (s *State) startSingleAction(cmd Command, lockedStrength int) error {
	p := &s.Players[cmd.Player]
	strength, up, variant := s.startingActionCard(p, cmd.Action)
	if err := s.validateActionVariant(cmd.Action, variant, cmd.Mode == "x"); err != nil {
		return err
	}
	// The startup helper locks a borrowed face without replacing either row.
	if lockedStrength != 0 || s.repeatParent() != nil {
		strength = lockedStrength
	}
	if !slices.ContainsFunc(p.Actions, func(a ActionCard) bool { return a.Kind == cmd.Action }) {
		return fmt.Errorf("未知行动卡")
	}
	if cmd.Boost < 0 || cmd.Boost > p.X || cmd.Boost > 5 {
		return fmt.Errorf("X标记 不足")
	}
	discardBoost, err := s.discardActionBoost(p, cmd)
	if err != nil {
		return err
	}
	power := strength + cmd.Boost + discardBoost
	if cmd.Mode != "x" && power < 1 {
		return fmt.Errorf("缠绕后的行动强度不足1；可用X增强或选择合法取X")
	}
	if cmd.Mode == "x" && cmd.Boost != 0 {
		return fmt.Errorf("拿 X 时不能使用 X")
	}
	p.X -= cmd.Boost
	if cmd.Mode != "x" {
		switch cmd.Action {
		case "animals":
			return s.beginAnimals(p, cmd, power, up)
		case "association":
			return s.beginAssociation(p, cmd, power, up)
		case "sponsors":
			return s.beginSponsors(p, cmd, power, up)
		case "build":
			if p.MapID != "" {
				return s.beginBuild(p, cmd, power, up)
			}
		}
	}
	s.Resolution = s.inheritStartingBorrow(&Resolution{Player: p.ID, Action: cmd.Action, Power: power, Upgraded: up, Phase: "main", Closed: true})
	if cmd.Mode == "x" {
		if p.X >= 5 {
			return fmt.Errorf("X标记 已达上限 5")
		}
		s.gain(p, "x", 1)
		s.log(p.Name + " 放弃执行行动，获得 1 个 X标记")
	} else {
		s.Resolution.Variant = variant
		for _, id := range cmd.Cards {
			card, found := Lookup(id)
			if !found {
				return fmt.Errorf("未知原版牌号 %s", id)
			}
			if !card.EngineReady {
				return fmt.Errorf("原版 %s 的完整效果尚未通过引擎验收；不能跳过效果执行", id)
			}
		}
		var err error
		switch cmd.Action {
		case "cards":
			err = s.cards(p, cmd, power, up)
		case "build":
			err = s.build(p, cmd, power, up)
		case "sponsors":
			err = s.sponsors(p, cmd, power, up)
		default:
			err = fmt.Errorf("未知行动")
		}
		if err != nil {
			return err
		}
	}
	return s.resumeResolution()
}

func (s *State) choose(cmd Command) error {
	ix := -1
	for i, c := range s.Pending {
		if c.Player == cmd.Player {
			ix = i
			break
		}
	}
	if ix < 0 {
		return fmt.Errorf("当前没有你的待处理选择")
	}
	c := s.Pending[ix]
	previousCount := len(s.Pending)
	p := &s.Players[cmd.Player]
	switch c.Kind {
	case "returnWorker":
		if cmd.Choice == "skip" {
			break
		}
		if err := returnWorker(p, cmd.Target); err != nil {
			return err
		}
		s.log(p.Name + " 从" + trainingLabel(cmd.Target) + "任务收回 1 名协会事务员")
	case "reputationDraw":
		if cmd.Choice == "deck" {
			if err := s.requireAnimalWitnessBeforeBlindDraw(p.ID); err != nil {
				return err
			}
			id := s.draw()
			if id == "" {
				return fmt.Errorf("抽牌库及弃牌堆均为空")
			}
			p.Hand = append(p.Hand, id)
		} else {
			if len(cmd.Slots) != 1 {
				return fmt.Errorf("请选择牌库或声望范围内的一张展示区卡牌")
			}
			i := cmd.Slots[0]
			if i < 0 || i >= len(s.Display) || i >= c.Count || s.Display[i] == "" {
				return fmt.Errorf("展示区卡牌不在领取该奖励时的声望范围内")
			}
			if err := s.takeDisplay(p, i); err != nil {
				return err
			}
		}
		s.log(p.Name + " 领取声望取牌奖励；展示区留待回合结束补齐")
	case "objective":
		if !contains(p.Objectives, cmd.Choice) {
			return fmt.Errorf("请选择一张自己的终局计分卡牌弃掉")
		}
		p.Objectives = remove(p.Objectives, cmd.Choice)
		// Rulebook p18: this particular discard goes face down beneath the
		// remaining final-scoring deck, rather than into a shuffled discard pile.
		s.ObjectiveDeck = append(s.ObjectiveDeck, cmd.Choice)
	case "sprint":
		if cmd.Choice != "skip" {
			if cmd.Choice != "resolve" {
				return fmt.Errorf("请选择执行或跳过疾跑")
			}
			s.gain(p, "draw", c.Count)
		}
	case "hunter":
		if cmd.Choice != "skip" {
			if cmd.Choice != "resolve" {
				return fmt.Errorf("请选择执行或跳过狩猎")
			}
			s.Revealed = []string{}
			animals := 0
			for j := 0; j < c.Count; j++ {
				if id := s.draw(); id != "" {
					s.Revealed = append(s.Revealed, id)
					if card, _ := Lookup(id); card.Kind == "animal" {
						animals++
					}
				}
			}
			s.log(fmt.Sprintf("%s 狩猎公开翻牌 %v", p.Name, s.Revealed))
			if animals > 0 {
				s.Pending = append(s.Pending, Choice{p.ID, "huntPick", 1, "狩猎：从公开牌选择至多 1 张动物"})
			} else {
				s.Discard = append(s.Discard, s.Revealed...)
				s.log(p.Name + " 狩猎未翻到动物，全部置入弃牌堆，不取得牌")
				s.Revealed = []string{}
			}
		}
	case "huntPick":
		if len(cmd.Cards) > 1 {
			return fmt.Errorf("狩猎最多保留一张动物")
		}
		for _, id := range cmd.Cards {
			card, ok := Lookup(id)
			if !ok || card.Kind != "animal" || !contains(s.Revealed, id) {
				return fmt.Errorf("请选择狩猎展示的动物")
			}
			p.Hand = append(p.Hand, id)
		}
		for _, id := range s.Revealed {
			if !contains(cmd.Cards, id) {
				s.Discard = append(s.Discard, id)
			}
		}
		s.Revealed = []string{}
	case "keep", "discard":
		want := c.Count
		if len(cmd.Cards) != want {
			return fmt.Errorf("请选择恰好 %d 张牌", want)
		}
		seen := map[string]bool{}
		for _, id := range cmd.Cards {
			if seen[id] || !contains(p.Hand, id) {
				return fmt.Errorf("手牌选择无效")
			}
			seen[id] = true
		}
		if c.Kind == "keep" {
			for _, id := range p.Hand {
				if !seen[id] {
					s.Discard = append(s.Discard, id)
				}
			}
			p.Hand = append([]string{}, cmd.Cards...)
		} else {
			for _, id := range cmd.Cards {
				p.Hand = remove(p.Hand, id)
				s.Discard = append(s.Discard, id)
			}
		}
		s.log(p.Name + " 完成手牌选择")
	case "projectBonus":
		return fmt.Errorf("原版保护点数方块奖励尚未接入，不能使用替代奖励")
	case "upgrade", "milestone":
		if c.Kind != "upgrade" && cmd.Choice == "worker" {
			if p.Workers >= 4 {
				return fmt.Errorf("已拥有全部 4 名协会事务员")
			}
			if err := s.gain(p, "worker", 1); err != nil {
				return err
			}
		} else {
			if cmd.Choice != "upgrade" {
				return fmt.Errorf("请选择升级行动卡或合法奖励")
			}
			count := 0
			for _, a := range p.Actions {
				if a.Upgraded {
					count++
				}
			}
			if count >= s.actionUpgradeLimit(p) {
				return fmt.Errorf("当前地图最多升级 %d 张行动卡", s.actionUpgradeLimit(p))
			}
			found := false
			for i, a := range p.Actions {
				if a.Kind == cmd.Target && !a.Upgraded {
					p.Actions[i].Upgraded = true
					found = true
					break
				}
			}
			if !found {
				return fmt.Errorf("该卡已升级或不存在")
			}
		}
		s.log(p.Name + " 领取奖励：" + trainingLabel(cmd.Choice) + " " + trainingLabel(cmd.Target))
	default:
		return fmt.Errorf("未知选择")
	}
	// Newly triggered rewards interrupt an existing track continuation. For
	// example, the fourth worker's conservation bonus precedes the next step.
	newChoices := append([]Choice{}, s.Pending[previousCount:]...)
	previous := append([]Choice{}, s.Pending[:previousCount]...)
	s.Pending = append(previous[:ix], append(newChoices, previous[ix+1:]...)...)
	return nil
}
func (s *State) cards(p *Player, c Command, power int, up bool) error {
	// A Cards 2 execution opens its own optional digging window. Do not lock
	// a folder or a draw/snap decision before the immediate refill is known.
	if s.Resolution != nil && s.Resolution.Variant == 2 {
		if c.Mode != "" || len(c.Slots) > 0 || len(c.Cards) > 0 {
			return fmt.Errorf("卡牌2请先完成或跳过刨挖，再选择抽牌或精选")
		}
		s.advanceBreak(p, 2)
		s.Resolution.Phase = "cardsPrelude"
		n := 1
		if up {
			n = 2
		}
		s.input("digging", "cards_2", n, nil)
		return nil
	}
	// The break reward precedes ordinary drawing. The break itself waits for
	// the entire turn, including repeated and additional actions.
	s.advanceBreak(p, 2)
	return s.cardsMain(p, c, power, up)
}

func (s *State) cardsMain(p *Player, c Command, power int, up bool) error {
	if c.Mode != "" && c.Mode != "draw" && c.Mode != "snap" {
		return fmt.Errorf("请选择抽牌或精选")
	}
	variant := 0
	if s.Resolution != nil {
		variant = s.Resolution.Variant
	}
	if c.Mode == "snap" {
		need := 5
		count := 1
		if up {
			need = 3
		}
		if variant == 3 {
			need = 3
			if up {
				need = 2
				if power >= 5 {
					count = 2
				}
			}
		}
		if power < need || len(c.Slots) < 1 || len(c.Slots) > count {
			return fmt.Errorf("本次精选需要强度至少 %d，请选1至%d张展示区卡牌", need, count)
		}
		seen := map[int]bool{}
		for _, i := range c.Slots {
			if i < 0 || i >= len(s.Display) || s.Display[i] == "" || seen[i] {
				return fmt.Errorf("展示区卡牌位置已变化或重复")
			}
			seen[i] = true
			if err := s.takeDisplay(p, i); err != nil {
				return err
			}
		}
		s.log(fmt.Sprintf("%s 精选 %d 张展示区卡牌，休息推进 2；两次取牌之间不补列", p.Name, len(c.Slots)))
		return s.queueCardsVariantAfter()
	}
	take := []int{0, 1, 1, 2, 2, 3}[min(5, power)]
	discard := []int{0, 1, 0, 1, 0, 1}[min(5, power)]
	if up {
		take = []int{0, 1, 2, 2, 3, 4}[min(5, power)]
		discard = []int{0, 0, 1, 0, 1, 1}[min(5, power)]
	}
	if variant == 1 {
		discard = 0
	}
	if len(c.Slots) > 0 {
		return fmt.Errorf("普通取牌请先开始行动；卡牌 II 再逐张选择来源，卡牌 I 只能抽牌库")
	}
	if up {
		s.Resolution.Remaining = take
		s.Resolution.CardsDiscard = discard
		s.log(fmt.Sprintf("%s 开始卡牌 II（强度 %d），逐张取 %d 张牌，休息推进 2", p.Name, power, take))
		return s.nextCardsDraw()
	}
	for i := 0; i < take; i++ {
		if id := s.draw(); id != "" {
			p.Hand = append(p.Hand, id)
		}
	}
	discard = min(discard, len(p.Hand))
	if discard > 0 {
		s.Pending = append(s.Pending, Choice{p.ID, "discard", discard, "卡牌行动：抽取后弃 1 张（可以弃刚抽的牌）"})
	}
	s.log(fmt.Sprintf("%s 执行卡牌（强度 %d），获得 %d 张牌，休息推进 2", p.Name, power, take))
	return s.queueCardsVariantAfter()
}
func (s *State) build(p *Player, c Command, power int, up bool) error {
	bs := c.Buildings
	if len(bs) == 0 {
		bs = []Building{{"enclosure", c.Cells}}
	}
	if !up && len(bs) != 1 {
		return fmt.Errorf("建造 I 一次只能建 1 栋")
	}
	if len(bs) > 5 {
		return fmt.Errorf("一次最多提交 5 栋建筑")
	}
	total := 0
	types := map[string]bool{}
	for _, b := range bs {
		total += len(b.Cells)
		if b.Kind != "enclosure" && b.Kind != "kiosk" && b.Kind != "pavilion" {
			return fmt.Errorf("该特殊建筑尚未纳入此版卡池")
		}
		key := fmt.Sprintf("%s%d", b.Kind, len(b.Cells))
		if up && types[key] {
			return fmt.Errorf("建造 II 的建筑须为不同类型/不同大小")
		}
		types[key] = true
	}
	if total > power || total == 0 {
		return fmt.Errorf("格数总和不可超过行动强度 %d", power)
	}
	cost := total * 2
	for _, b := range bs {
		price := len(b.Cells) * 2
		if p.Money < price {
			return fmt.Errorf("当前建筑需要 %d 钱币", price)
		}
		p.Money -= price
		if b.Kind != "enclosure" && len(b.Cells) != 1 {
			return fmt.Errorf("贩售亭/休憩亭只占 1 格")
		}
		if err := ValidateBuild(p, b.Cells, up); err != nil {
			return err
		}
		if b.Kind == "enclosure" && !validShape(b.Cells) {
			return fmt.Errorf("请使用面板中固定饲养区形状，可旋转或翻转")
		}
		if b.Kind == "kiosk" {
			for _, e := range p.Enclosures {
				if e.Kind == "kiosk" && hexDistance(e.Cells[0], b.Cells[0]) < 3 {
					return fmt.Errorf("贩售亭不可彼此相邻")
				}
			}
		}
		p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Cells: b.Cells, Kind: b.Kind})
		if b.Kind == "pavilion" {
			s.gain(p, "appeal", 1)
		}
		for _, h := range b.Cells {
			for _, cell := range Board() {
				if cell.Hex == h && cell.Bonus != "" {
					switch cell.Bonus {
					case "money":
						s.gain(p, "money", 5)
					case "card":
						s.gain(p, "draw", 1)
					default:
						s.gain(p, cell.Bonus, 1)
					}
					s.log(p.Name + " 覆盖地图奖励：" + trainingLabel(cell.Bonus))
				}
			}
		}
	}
	s.log(fmt.Sprintf("%s 建造 %d 栋，共 %d 格，支付 %d", p.Name, len(bs), total, cost))
	return nil
}
func (s *State) sponsors(p *Player, c Command, power int, up bool) error {
	if c.Mode == "money" {
		gain := power
		if up {
			gain *= 2
		}
		if err := s.gain(p, "money", gain); err != nil {
			return err
		}
		s.advanceBreak(p, power)
		s.log(fmt.Sprintf("%s 选择赞助商收入 +%d，休息推进 %d", p.Name, gain, power))
		return nil
	}
	if len(c.Cards) == 0 || (!up && len(c.Cards) > 1) {
		return fmt.Errorf("请选择赞助商；赞助商 I 只能打一张")
	}
	remaining := power
	if up {
		remaining++
	}
	for _, id := range c.Cards {
		card, ok := Lookup(id)
		if !ok || card.Kind != "sponsor" {
			return fmt.Errorf("不是赞助商牌")
		}
		displaySlot := -1
		if !contains(p.Hand, id) {
			if !up {
				return fmt.Errorf("赞助商 I 只能从手牌打出")
			}
			displaySlot = slices.Index(s.Display, id)
			if displaySlot < 0 || displaySlot+1 > ReputationRange(p.Reputation) {
				return fmt.Errorf("该赞助商不在声望范围内")
			}
			if p.Money < displaySlot+1 {
				return fmt.Errorf("钱币不足以支付公共槽位费用")
			}
			p.Money -= displaySlot + 1
		}
		if card.Level > remaining {
			return fmt.Errorf("赞助商等级总和超出强度预算")
		}
		if err := s.requirements(p, card, nil); err != nil {
			return err
		}
		remaining -= card.Level
		if displaySlot >= 0 {
			if _, err := s.leaveDisplay(displaySlot, false); err != nil {
				return err
			}
		} else {
			p.Hand = remove(p.Hand, id)
		}
		p.Played = append(p.Played, id)
		s.effects(p, card, "play", nil)
		s.log(p.Name + " 打出 " + card.Name)
	}
	return nil
}
func (s *State) association(p *Player, c Command, power int, up bool) error {
	if len(c.Tasks) == 0 {
		return fmt.Errorf("请选择协会任务")
	}
	if !up && len(c.Tasks) > 1 {
		return fmt.Errorf("协会 I 只能执行一项任务")
	}
	budget := power
	seenTasks := map[string]bool{}
	for _, t := range c.Tasks {
		if seenTasks[t.Kind] {
			return fmt.Errorf("一次协会行动不能重复同类任务")
		}
		seenTasks[t.Kind] = true
		cost := map[string]int{"reputation": 2, "partner": 3, "university": 4, "project": 5, "release": 5}[t.Kind]
		if cost == 0 || cost > budget {
			return fmt.Errorf("协会任务强度不足")
		}
		budget -= cost
		workers := workerCost(p, t.Kind)
		if workers == 0 {
			return fmt.Errorf("该任务格仍有至少2名自己的协会事务员，不能再次执行")
		}
		if p.Available < workers {
			return fmt.Errorf("%s 需要 %d 名空闲协会事务员（休息前重复任务递增）", t.Kind, workers)
		}
		commitWorkers(p, t.Kind, workers)
		switch t.Kind {
		case "reputation":
			if err := s.gain(p, "reputation", 2); err != nil {
				return err
			}
		case "partner":
			if err := s.takePartnerFrom(p, t.Target, up, s.associationUsesSupply(p, "partner")); err != nil {
				return err
			}
		case "university":
			if err := s.takeUniversityFrom(p, t.Target, s.associationUsesSupply(p, "university")); err != nil {
				return err
			}
		case "project":
			return fmt.Errorf("支持项目必须通过逐步协会结算器")
		case "release":
			return fmt.Errorf("放归项目尚未纳入此版支持卡池")
		}
		s.log(p.Name + " 执行协会任务：" + trainingLabel(t.Kind) + " " + trainingLabel(t.Target))
	}
	if c.Donate {
		if !up {
			return fmt.Errorf("捐赠需要协会 II")
		}
		if err := s.commitDonation(p); err != nil {
			return err
		}
	}
	return nil
}
func Shapes() map[int][]Hex {
	return map[int][]Hex{1: {{0, 0}}, 2: {{0, 0}, {1, 0}}, 3: {{0, 0}, {1, 0}, {0, 1}}, 4: {{0, 0}, {1, 0}, {0, 1}, {1, 1}}, 5: {{0, 0}, {1, 0}, {2, 0}, {0, 1}, {1, 1}}}
}
func validShape(cells []Hex) bool {
	template, ok := Shapes()[len(cells)]
	if !ok {
		return false
	}
	for _, origin := range cells {
		for r := 0; r < 6; r++ {
			for _, flip := range []bool{false, true} {
				xs := Transform(template, r, flip, origin)
				ok := true
				for _, h := range xs {
					if !contains(cells, h) {
						ok = false
					}
				}
				if ok {
					return true
				}
			}
		}
	}
	return false
}
