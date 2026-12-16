package game

import (
	"fmt"
	"strconv"
)

// BorrowedAction separates the controller's zoo from the physical card owner.
// Neither row is replaced: upgrade and clever effects still mutate the
// controller's real cards, while this immutable face lasts for this execution.
type BorrowedAction struct {
	Actor     int        `json:"actor"`
	Owner     int        `json:"owner"`
	Source    string     `json:"source"`
	Slot      int        `json:"slot"`
	Card      ActionCard `json:"card"`
	BasePower int        `json:"basePower"`
}

func (s *State) executeHypnosis(e RuntimeEffect) (bool, error) {
	if e.Op != "hypnosis" && e.Op != "hypnosis_execute" {
		return false, nil
	}
	if s.Resolution == nil {
		return true, fmt.Errorf("催眠缺少行动上下文")
	}
	if e.Op == "hypnosis" {
		leaders := s.pilferLeaders("appeal")
		if len(leaders) == 0 {
			return true, nil
		}
		if len(leaders) == 1 {
			target, _ := strconv.Atoi(leaders[0])
			return true, s.lockHypnosisTarget(e.Source, target)
		}
		s.input("hypnosisTarget", e.Source, 1, leaders)
		return true, nil
	}
	owner, err := strconv.Atoi(e.Tag)
	if err != nil || owner < 0 || owner >= len(s.Players) || owner == s.Resolution.Player {
		return true, fmt.Errorf("已锁定催眠目标无效")
	}
	// Target ranking was fixed in the immediate window. Do not rerank after
	// source appeal or later animals have changed either zoo's scores.
	options := []string{}
	for _, a := range s.Players[owner].Actions[:min(3, len(s.Players[owner].Actions))] {
		options = append(options, a.Kind)
	}
	if len(options) == 0 {
		return true, fmt.Errorf("催眠目标没有行动卡")
	}
	s.input("hypnosisAction", e.Source, owner, options)
	return true, nil
}

func (s *State) lockHypnosisTarget(source string, target int) error {
	r := s.Resolution
	if target < 0 || target >= len(s.Players) {
		return fmt.Errorf("催眠目标席位无效")
	}
	p := &s.Players[target]
	if target == r.Player || p.Appeal < 5 || attackImmune(p) {
		s.log("催眠：选定领先者为自己、免疫或魅力不足5，本次没有借用行动")
		return nil
	}
	e := r.effect(source, "hypnosis_execute", 3, strconv.Itoa(target))
	r.After = append(r.After, e)
	s.log(fmt.Sprintf("%s 锁定催眠%s；原行动结束并滑动后再选其第1至3槽行动卡", s.Players[r.Player].Name, p.Name))
	return nil
}

func (s *State) hypnosisInput(c Command, in *EffectInput) (bool, error) {
	if in.Kind != "hypnosisTarget" && in.Kind != "hypnosisAction" {
		return false, nil
	}
	if c.Choice == "skip" {
		return true, nil
	}
	if in.Kind == "hypnosisTarget" {
		if !contains(in.Cards, c.Choice) {
			return true, fmt.Errorf("须选择当前并列魅力最高席位或跳过催眠")
		}
		target, err := strconv.Atoi(c.Choice)
		if err != nil {
			return true, fmt.Errorf("催眠目标席位无效")
		}
		return true, s.lockHypnosisTarget(in.Source, target)
	}
	if !contains(in.Cards, c.Action) {
		return true, fmt.Errorf("须选择被催眠玩家当前第1至3槽行动卡")
	}
	owner := in.Count
	actor := s.Resolution.Player
	if owner < 0 || owner >= len(s.Players) || owner == actor {
		return true, fmt.Errorf("借用行动卡所有者无效")
	}
	index := -1
	for i, a := range s.Players[owner].Actions {
		if i < 3 && a.Kind == c.Action {
			index = i
			break
		}
	}
	if index < 0 {
		return true, fmt.Errorf("被借卡已不在第1至3槽")
	}
	card := s.Players[owner].Actions[index]
	base := borrowedSlotPower(&s.Players[actor], index, card)
	borrow := &BorrowedAction{Actor: actor, Owner: owner, Source: in.Source, Slot: index + 1, Card: card, BasePower: base}
	parent := s.Resolution
	s.ResolutionStack = append(s.ResolutionStack, parent)
	s.Resolution = &Resolution{Player: actor, Action: "hypnosisBorrow", Phase: "after", Closed: true, Borrow: borrow}
	c.Player = actor
	// Both players' multipliers stay on their own physical cards. Only the
	// borrowed card is executed once, using the actor's resources and X.
	return true, s.startSingleAction(c, base)
}

// Local decision for Map 12: use the borrowed slot number with the actor's AI
// development, never the owner's map bonus or the actor's unrelated token.
func borrowedSlotPower(actor *Player, index int, card ActionCard) int {
	strengths := actionStrengths(actor)
	base := index + 1
	if index < len(strengths) {
		base = strengths[index]
	}
	if index < len(actor.Actions) && actor.Actions[index].Constricted {
		base += 2
	}
	if card.Constricted {
		base -= 2
	}
	return base
}

func (s *State) startingBorrow() *BorrowedAction {
	if s.Resolution != nil && s.Resolution.Action == "hypnosisBorrow" {
		return s.Resolution.Borrow
	}
	return nil
}

func (s *State) startingActionCard(p *Player, kind string) (int, bool, int) {
	if borrow := s.startingBorrow(); borrow != nil && borrow.Actor == p.ID && borrow.Card.Kind == kind {
		return borrow.BasePower, borrow.Card.Upgraded, borrow.Card.Variant
	}
	power, up := action(p, kind)
	return power, up, actionVariant(p, kind)
}

// Must be called before each action's new Resolution replaces its startup
// wrapper. An ordinary additional action starts from a real core action, so it
// does not inherit its borrowed parent's face or physical owner.
func (s *State) inheritStartingBorrow(r *Resolution) *Resolution {
	if borrow := s.startingBorrow(); borrow != nil {
		r.Borrow = borrow
	}
	return r
}

func (s *State) effectiveBorrow(p *Player) (*BorrowedAction, int) {
	resolutions := []*Resolution{s.Resolution}
	for i := len(s.ResolutionStack) - 1; i >= 0; i-- {
		resolutions = append(resolutions, s.ResolutionStack[i])
	}
	for _, r := range resolutions {
		if r == nil || r.Player != p.ID {
			continue
		}
		if contains(ActionKinds, r.Action) || r.Action == "repeat" {
			// An intervening independent action uses the actor's cards, even
			// when another borrowed action is suspended beneath it.
			return r.Borrow, r.Power
		}
	}
	return nil, 0
}

func (s *State) effectiveAction(p *Player, kind string) (int, bool) {
	if borrow, power := s.effectiveBorrow(p); borrow != nil && borrow.Card.Kind == kind {
		return power, borrow.Card.Upgraded
	}
	return action(p, kind)
}

func (s *State) effectiveActionVariant(p *Player, kind string) int {
	if borrow, _ := s.effectiveBorrow(p); borrow != nil && borrow.Card.Kind == kind {
		return borrow.Card.Variant
	}
	return actionVariant(p, kind)
}

func (s *State) completeActionCard(r *Resolution) error {
	owner := r.Player
	if r.Borrow != nil {
		owner = r.Borrow.Owner
	}
	if owner < 0 || owner >= len(s.Players) {
		return fmt.Errorf("行动卡所有者无效")
	}
	clearConstriction(&s.Players[owner], r.Action)
	// Opponent token removal does not waive the actor's own turn tax.
	s.clearVenom(owner, r.Action)
	return moveAction(&s.Players[owner], r.Action, 1)
}
