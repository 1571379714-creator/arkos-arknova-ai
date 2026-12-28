package server

import (
	"arknova.training/internal/game"
	"fmt"
	"slices"
)

type UndoStatus struct {
	CanUndo       bool   `json:"canUndo"`
	CanRestart    bool   `json:"canRestart"`
	ObjectiveOnly bool   `json:"objectiveOnly,omitempty"`
	Reason        string `json:"reason"`
}

// Every accepted intent, including an undo, keeps its original sequence.
// A branch points at its effective head; an undo never becomes a redo.
func (r *Room) effectiveHead(at int) int {
	for at > 0 {
		e := r.Events[at-1]
		if e.UndoTo == nil || e.ObjectiveOnly {
			break
		}
		at = *e.UndoTo
	}
	return at
}

func objectivePending(s *game.State, who int) bool {
	for _, q := range s.Pending {
		if q.Kind == "objective" && (who < 0 || q.Player == who) {
			return true
		}
	}
	return false
}

// BGA's simultaneous objective choice is a scoped exception: undoing one's
// own choice cannot overwrite an opponent's selection made in the meantime.
func (r *Room) objectiveTarget(who int) int {
	if !objectivePending(r.State, -1) || objectivePending(r.State, who) {
		return -1
	}
	for h := r.effectiveHead(len(r.Events)); h > 0; h = r.effectiveHead(h - 1) {
		e := r.Events[h-1]
		if e.ObjectiveOnly && e.Command.Player == who {
			return -1
		}
		before, after := r.History[h-1], r.History[h]
		if e.Command.Player == who && e.Command.Kind == "choice" && objectivePending(before, who) && !objectivePending(after, who) {
			if slices.Equal(r.State.Players[who].Objectives, after.Players[who].Objectives) && slices.Contains(r.State.ObjectiveDeck, e.Command.Choice) {
				return h - 1
			}
			return -1
		}
		if !objectivePending(before, -1) {
			break
		}
	}
	return -1
}

func (r *Room) targets(who int) (step, restart int, objective bool, reason string) {
	step, restart = -1, -1
	if r.State == nil || who < 0 || who >= len(r.State.Players) || len(r.History) != len(r.Events)+1 {
		return step, restart, false, "当前没有可撤回的操作"
	}
	if r.State.Resolution != nil && r.State.Resolution.Action == "venom_repair" {
		return step, restart, false, "毒费不足，须使用修订本回合；普通撤回暂不可用"
	}
	if target := r.objectiveTarget(who); target >= 0 {
		return target, -1, true, "仍有玩家未确认终局计分卡牌，可重选自己的终局计分卡牌"
	}
	if r.State.Active != who {
		return step, restart, false, "现在不是你的行动阶段"
	}
	if r.State.Phase != "playing" || r.State.InBreak {
		return step, restart, false, "当前阶段不能撤回普通行动"
	}
	for h := r.effectiveHead(len(r.Events)); h > 0; h = r.effectiveHead(h - 1) {
		e := r.Events[h-1]
		if e.ObjectiveOnly || e.Command.Player != who {
			reason = "已经进入其他玩家的操作阶段"
			break
		}
		if stop := game.RollbackBoundary(r.History[h-1], r.History[h], e.Command); stop != "" {
			reason = stop
			break
		}
		if step < 0 {
			step = h - 1
		}
		restart = h - 1
	}
	if reason == "" {
		reason = "没有更早的可撤回步骤"
	}
	return
}

func (r *Room) undoStatus(who int) UndoStatus {
	if normalizedRoomEngine(r.Engine) == "python" {
		if r.pyWorker == nil || r.State == nil || who < 0 || who >= len(r.State.Players) {
			return UndoStatus{CanUndo: false, CanRestart: false, Reason: "当前没有可撤回的操作"}
		}
		curSeq := len(r.Events)
		curGen := r.pyWorker.Gen()
		if curGen != 0 && r.pyBuiltGen == curGen && r.undoCacheSeq == curSeq && r.undoCache != nil {
			if cached, ok := r.undoCache[who]; ok {
				return cached
			}
		}
		if err := r.ensurePyRoomLocked(r.pyWorker); err != nil {
			return UndoStatus{CanUndo: false, CanRestart: false, Reason: err.Error()}
		}
		genBefore := r.pyWorker.Gen()
		st, err := r.pyWorker.UndoStatus(r.Code, who)
		if shouldAutoRebuildAndRetry(r.pyWorker, genBefore, err) {
			if rerr := r.ensurePyRoomLocked(r.pyWorker); rerr == nil {
				st, err = r.pyWorker.UndoStatus(r.Code, who)
			}
		}
		if err != nil {
			return UndoStatus{CanUndo: false, CanRestart: false, Reason: err.Error()}
		}
		if r.undoCacheSeq != curSeq || r.undoCache == nil {
			r.undoCacheSeq = curSeq
			r.undoCache = map[int]UndoStatus{}
		}
		r.undoCache[who] = st
		return st
	}
	step, start, objective, reason := r.targets(who)
	return UndoStatus{CanUndo: step >= 0, CanRestart: start >= 0, ObjectiveOnly: objective, Reason: reason}
}

func (r *Room) undo(c game.Command) (*game.State, game.Event, error) {
	if c.Mode == "venom-restart" {
		return r.restartVenomTurn(c)
	}
	step, start, objective, reason := r.targets(c.Player)
	target := step
	if c.Mode == "turn" {
		target = start
		objective = false
	} else if c.Mode != "step" {
		return nil, game.Event{}, fmt.Errorf("请选择撤回上一步或重置可撤回部分")
	}
	if target < 0 {
		return nil, game.Event{}, fmt.Errorf("不能撤回：%s", reason)
	}
	next := game.Clone(r.History[target])
	if objective {
		next = game.Clone(r.State)
		previous := r.History[target]
		id := r.Events[target].Command.Choice
		ix := slices.Index(next.ObjectiveDeck, id)
		if ix < 0 {
			return nil, game.Event{}, fmt.Errorf("终局计分卡牌已不可重选")
		}
		next.ObjectiveDeck = slices.Delete(next.ObjectiveDeck, ix, ix+1)
		next.Players[c.Player].Objectives = slices.Clone(previous.Players[c.Player].Objectives)
		for _, q := range previous.Pending {
			if q.Player == c.Player && q.Kind == "objective" {
				next.Pending = append([]game.Choice{q}, next.Pending...)
				break
			}
		}
	}
	return next, game.Event{Seq: len(r.Events) + 1, Command: c, UndoTo: &target, ObjectiveOnly: objective}, nil
}

// Mandatory repair for an unaffordable poisoned turn. This explicit training
// policy follows the publisher's requirement to revise the turn, but permits
// crossing information boundaries ONLY here; it is not a verified BGA ruling.
func (r *Room) restartVenomTurn(c game.Command) (*game.State, game.Event, error) {
	s := r.State
	if s == nil || c.Player != s.Active || s.Phase != "playing" || s.InBreak ||
		s.Resolution == nil || s.Resolution.Action != "venom_repair" ||
		s.Resolution.Input == nil || s.Resolution.Input.Kind != "venomRepair" ||
		len(r.History) != len(r.Events)+1 {
		return nil, game.Event{}, fmt.Errorf("只有毒液费用不足且必须修订的本人回合可以执行此操作")
	}
	if c.Player < 0 || c.Player >= len(s.Players) || s.Players[c.Player].Money >= 2 || s.VenomRemovedOwn || s.VenomSettled || !slices.ContainsFunc(s.Players[c.Player].Actions, func(a game.ActionCard) bool { return a.Venom }) {
		return nil, game.Event{}, fmt.Errorf("毒费补救状态已失效，不能重置回合")
	}
	root := -1
	// First locate the actual root action. Sub-actions are choice commands;
	// another player's nested payment does not start a new root turn.
	for h := r.effectiveHead(len(r.Events)); h > 0; h = r.effectiveHead(h - 1) {
		before := r.History[h-1]
		if before.Active != c.Player || before.Phase != "playing" || before.InBreak {
			break
		}
		e := r.Events[h-1]
		if e.Command.Kind == "action" && e.Command.Player == c.Player && before.Resolution == nil && len(before.Pending) == 0 {
			root = h - 1
			break
		}
	}
	if root < 0 {
		return nil, game.Event{}, fmt.Errorf("未找到本回合起点，无法安全修订")
	}
	// Include any voluntary operations before the action, without reverting
	// the previous player's action or the opening/previous break choices.
	target := root
	turn := r.History[root].Turn
	for h := r.effectiveHead(root); h > 0; h = r.effectiveHead(h - 1) {
		before := r.History[h-1]
		if before.Active != c.Player || before.Turn != turn || before.Phase != "playing" || before.InBreak || before.AwaitingConfirmation {
			break
		}
		if before.Resolution == nil && len(before.Pending) == 0 {
			target = h - 1
		}
	}
	next := game.Clone(r.History[target])
	next.Messages = append(next.Messages, "毒液费用不足，已强制修订至本回合开始；此前揭示的信息可能已被记住，此项采用暂定训练规则。")
	return next, game.Event{Seq: len(r.Events) + 1, Command: c, UndoTo: &target}, nil
}
