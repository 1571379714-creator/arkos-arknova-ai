package server

import (
	"arknova.training/internal/game"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
)

type UndoStatus struct {
	CanUndo       bool   `json:"canUndo"`
	CanRestart    bool   `json:"canRestart"`
	ObjectiveOnly bool   `json:"objectiveOnly,omitempty"`
	RestartTarget *int   `json:"restartTarget,omitempty"`
	Reason        string `json:"reason"`
}

type ForceUndoRequest struct {
	ID             string       `json:"id"`
	Requester      int          `json:"requester"`
	RequesterName  string       `json:"requesterName"`
	Mode           string       `json:"mode"`
	TargetSeq      int          `json:"targetSeq"`
	TargetTurn     int          `json:"targetTurn"`
	BaseSeq        int          `json:"baseSeq"`
	StepsReverted  int          `json:"stepsReverted"`
	IncludesOthers bool         `json:"includesOthers"`
	RequiredSeats  []int        `json:"requiredSeats"`
	Approvals      map[int]bool `json:"approvals"`
	CreatedAt      int64        `json:"createdAt"`
}

type ForceUndoNotice struct {
	ID        string `json:"id"`
	Kind      string `json:"kind"` // "approved" | "rejected" | "cancelled"
	Requester int    `json:"requester"`
	Actor     int    `json:"actor"`
	ActorName string `json:"actorName"`
	TargetSeq int    `json:"targetSeq,omitempty"`
	Message   string `json:"message"`
	At        int64  `json:"at"`
}

type ForceUndoPendingView struct {
	ID             string `json:"id"`
	Requester      int    `json:"requester"`
	RequesterName  string `json:"requesterName"`
	Mode           string `json:"mode"`
	TargetSeq      int    `json:"targetSeq"`
	TargetTurn     int    `json:"targetTurn"`
	BaseSeq        int    `json:"baseSeq"`
	StepsReverted  int    `json:"stepsReverted"`
	IncludesOthers bool   `json:"includesOthers"`
	RequiredSeats  []int  `json:"requiredSeats"`
	ApprovedSeats  []int  `json:"approvedSeats"`
	PendingSeats   []int  `json:"pendingSeats"`
	NeedsYourVote  bool   `json:"needsYourVote"`
	YouApproved    bool   `json:"youApproved"`
	CanCancel      bool   `json:"canCancel"`
	CreatedAt      int64  `json:"createdAt"`
}

type ForceUndoView struct {
	Available       bool                  `json:"available"`
	CanForceTo      bool                  `json:"canForceTo"`
	RequiresConsent bool                  `json:"requiresConsent"`
	BlockedByExam   bool                  `json:"blockedByExam,omitempty"`
	DefaultTarget   int                   `json:"defaultTarget"`
	DefaultSteps    int                   `json:"defaultSteps"`
	DefaultTurn     int                   `json:"defaultTurn,omitempty"`
	IncludesOthers  bool                  `json:"includesOthers,omitempty"`
	ValidTargets    []int                 `json:"validTargets,omitempty"`
	Reason          string                `json:"reason,omitempty"`
	Pending         *ForceUndoPendingView `json:"pending,omitempty"`
	Notice          *ForceUndoNotice      `json:"notice,omitempty"`
}

func isForceUndoMode(mode string) bool {
	return mode == "force-step" || mode == "force-to"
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
	st := UndoStatus{CanUndo: step >= 0, CanRestart: start >= 0, ObjectiveOnly: objective, Reason: reason}
	if start >= 0 {
		sCopy := start
		st.RestartTarget = &sCopy
	}
	return st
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

func effectiveHeadForEvents(events []game.Event, at int) int {
	for at > 0 {
		e := events[at-1]
		if e.UndoTo == nil || e.ObjectiveOnly {
			break
		}
		at = *e.UndoTo
	}
	return at
}

func validForceUndoTargets(events []game.Event) (map[int]bool, []int) {
	set := map[int]bool{}
	h := effectiveHeadForEvents(events, len(events))
	for h > 0 {
		prev := effectiveHeadForEvents(events, h-1)
		set[h-1] = true
		set[prev] = true
		h = prev
	}
	list := make([]int, 0, len(set))
	for k := range set {
		list = append(list, k)
	}
	slices.Sort(list)
	return set, list
}

func humanOpponentSeats(r *Room, requester int) []int {
	if r == nil {
		return nil
	}
	out := []int{}
	limit := min(r.Capacity, len(r.Seats))
	for i := 0; i < limit; i++ {
		if i == requester {
			continue
		}
		if r.Seats[i].Hash == "" {
			continue
		}
		if slices.Contains(r.BotSeats, i) {
			continue
		}
		out = append(out, i)
	}
	return out
}

func forceUndoStepSummary(events []game.Event, requester int, target int) (steps int, includesOthers bool) {
	for h := effectiveHeadForEvents(events, len(events)); h > target; h = effectiveHeadForEvents(events, h-1) {
		ev := events[h-1]
		if ev.ObjectiveOnly {
			continue
		}
		steps++
		if ev.Command.Player != requester {
			includesOthers = true
		}
	}
	return steps, includesOthers
}

func (r *Room) forceStepTarget(who int, undoSt UndoStatus) (target int, steps int, includesOthers bool, reason string) {
	target = -1
	if r == nil || r.State == nil || who < 0 || who >= len(r.State.Players) {
		return -1, 0, false, "当前无法执行强制撤回"
	}
	head := effectiveHeadForEvents(r.Events, len(r.Events))
	if head <= 0 {
		return -1, 0, false, "当前已在开局初始局面，无更早步骤可撤回"
	}
	hasReversible := undoSt.CanRestart && undoSt.RestartTarget != nil
	revStart := -1
	if hasReversible {
		revStart = *undoSt.RestartTarget
	}
	for h := head; h > 0; h = effectiveHeadForEvents(r.Events, h-1) {
		ev := r.Events[h-1]
		if ev.ObjectiveOnly {
			continue
		}
		steps++
		if ev.Command.Player != who {
			includesOthers = true
		}
		if hasReversible && h > revStart {
			continue
		}
		if ev.Command.Player == who && ev.Command.Kind != "undo" {
			return h - 1, steps, includesOthers, ""
		}
	}
	if hasReversible {
		return -1, 0, false, "当前操作均可直接普通撤回，无需强制撤回"
	}
	return -1, 0, false, "你尚无更早的已执行操作可撤回"
}

func (r *Room) turnAtSeq(seq int) int {
	if r != nil && seq >= 0 && seq < len(r.History) && r.History[seq] != nil {
		return r.History[seq].Turn
	}
	return 0
}

func (r *Room) syncForceUndoReqLocked() {
	if r == nil || r.forceUndoReq == nil {
		return
	}
	req := r.forceUndoReq
	if req.BaseSeq != len(r.Events) {
		r.forceUndoReq = nil
		return
	}
	curOpps := humanOpponentSeats(r, req.Requester)
	if len(curOpps) == 0 || !slices.Equal(req.RequiredSeats, curOpps) {
		r.forceUndoReq = nil
		return
	}
}

func (r *Room) forceUndoPendingView(you int) *ForceUndoPendingView {
	r.syncForceUndoReqLocked()
	req := r.forceUndoReq
	if req == nil {
		return nil
	}
	approved := make([]int, 0, len(req.RequiredSeats))
	pending := make([]int, 0, len(req.RequiredSeats))
	for _, s := range req.RequiredSeats {
		if req.Approvals != nil && req.Approvals[s] {
			approved = append(approved, s)
		} else {
			pending = append(pending, s)
		}
	}
	needsVote := you >= 0 && slices.Contains(req.RequiredSeats, you) && !(req.Approvals != nil && req.Approvals[you])
	youApproved := you >= 0 && slices.Contains(req.RequiredSeats, you) && req.Approvals != nil && req.Approvals[you]
	return &ForceUndoPendingView{
		ID:             req.ID,
		Requester:      req.Requester,
		RequesterName:  req.RequesterName,
		Mode:           req.Mode,
		TargetSeq:      req.TargetSeq,
		TargetTurn:     req.TargetTurn,
		BaseSeq:        req.BaseSeq,
		StepsReverted:  req.StepsReverted,
		IncludesOthers: req.IncludesOthers,
		RequiredSeats:  slices.Clone(req.RequiredSeats),
		ApprovedSeats:  approved,
		PendingSeats:   pending,
		NeedsYourVote:  needsVote,
		YouApproved:    youApproved,
		CanCancel:      you >= 0 && you == req.Requester,
		CreatedAt:      req.CreatedAt,
	}
}

func (r *Room) forceUndoView(you int, undoSt UndoStatus) *ForceUndoView {
	if r == nil || !r.Started || r.State == nil || strings.TrimSpace(r.Exercise) != "" {
		return nil
	}
	pendingView := r.forceUndoPendingView(you)
	var noticeCopy *ForceUndoNotice
	if r.forceUndoNotice != nil {
		cp := *r.forceUndoNotice
		noticeCopy = &cp
	}
	if you < 0 {
		return &ForceUndoView{
			Available:     false,
			CanForceTo:    false,
			DefaultTarget: -1,
			Reason:        "观战模式不能发起强制撤回",
			Pending:       pendingView,
			Notice:        noticeCopy,
		}
	}
	if slices.Contains(r.BotSeats, you) {
		return &ForceUndoView{
			Available:     false,
			CanForceTo:    false,
			DefaultTarget: -1,
			Reason:        "当前席位由 AI 托管，请先结束接管",
			Pending:       pendingView,
			Notice:        noticeCopy,
		}
	}
	humanOpps := humanOpponentSeats(r, you)
	requiresConsent := len(humanOpps) > 0
	blockedByExam := !requiresConsent && r.ExamSeats != nil && r.ExamSeats[you]
	_, validList := validForceUndoTargets(r.Events)
	defaultTarget, defaultSteps, includesOthers, reason := r.forceStepTarget(you, undoSt)

	view := &ForceUndoView{
		Available:       defaultTarget >= 0 && !blockedByExam && pendingView == nil,
		CanForceTo:      len(validList) > 0 && !blockedByExam && pendingView == nil,
		RequiresConsent: requiresConsent,
		BlockedByExam:   blockedByExam,
		DefaultTarget:   defaultTarget,
		DefaultSteps:    defaultSteps,
		DefaultTurn:     r.turnAtSeq(defaultTarget),
		IncludesOthers:  includesOthers,
		ValidTargets:    validList,
		Reason:          reason,
		Pending:         pendingView,
		Notice:          noticeCopy,
	}
	if blockedByExam {
		view.Reason = "实战考核模式下禁用强制撤回"
	} else if pendingView != nil {
		view.Reason = "当前已有待处理的强制撤回请求"
	}
	return view
}

// forceUndo executes a committed or authorized force-undo on the Go rules engine.
// Used both by force-undo execution and deterministic save replay in rebuildHistory.
func (r *Room) forceUndo(c game.Command) (*game.State, game.Event, error) {
	if !isForceUndoMode(c.Mode) {
		return nil, game.Event{}, fmt.Errorf("无效的强制撤回模式：%s", c.Mode)
	}
	if r.State == nil || len(r.History) != len(r.Events)+1 {
		return nil, game.Event{}, fmt.Errorf("当前房间历史未就绪，无法强制撤回")
	}
	target, err := strconv.Atoi(strings.TrimSpace(c.Target))
	if err != nil {
		return nil, game.Event{}, fmt.Errorf("强制撤回缺少有效的目标序号")
	}
	validSet, _ := validForceUndoTargets(r.Events)
	if target < 0 || target >= len(r.History) || !validSet[target] {
		return nil, game.Event{}, fmt.Errorf("强制撤回目标 %d 不在当前有效对局路径上", target)
	}
	next := game.Clone(r.History[target])
	return next, game.Event{Seq: len(r.Events) + 1, Command: c, UndoTo: &target}, nil
}

func (s *Server) setExamMode(w http.ResponseWriter, req *http.Request) {
	var in struct {
		Enabled bool `json:"enabled"`
	}
	if !read(w, req, &in) {
		return
	}
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	defer r.Unlock()
	you := auth(req, r)
	if you < 0 {
		sendError(w, 403, errors.New("只有已入座玩家可同步实战考核模式状态"))
		return
	}
	if r.ExamSeats == nil {
		r.ExamSeats = map[int]bool{}
	}
	hadPrev := r.ExamSeats[you]
	if hadPrev == in.Enabled {
		send(w, 200, envelope(r, you))
		return
	}
	r.ExamSeats[you] = in.Enabled
	if err := s.save(r); err != nil {
		r.ExamSeats[you] = hadPrev
		sendError(w, 500, err)
		return
	}
	notify(r)
	send(w, 200, envelope(r, you))
}

func (s *Server) executeForceUndoLocked(room *Room, requester int, mode string, targetSeq int, reqKey string, hadHumanConsent bool) error {
	if !isForceUndoMode(mode) {
		mode = "force-step"
	}
	cmd := game.Command{
		Kind:   "undo",
		Player: requester,
		Mode:   mode,
		Target: strconv.Itoa(targetSeq),
	}
	if hadHumanConsent {
		cmd.Choice = "approved"
	}
	eng := normalizedRoomEngine(room.Engine)
	var next *game.State
	event := game.Event{Seq: len(room.Events) + 1, Command: cmd}
	if eng == "python" {
		if room.pyWorker == nil {
			room.pyWorker = s.pyWorker
		}
		if room.pyWorker == nil {
			return errors.New("Python worker 未初始化")
		}
		if err := room.ensurePyRoomLocked(room.pyWorker); err != nil {
			return err
		}
		curSeq := len(room.Events)
		genBefore := room.pyWorker.Gen()
		var undoTo int
		var objectiveOnly bool
		var err error
		next, undoTo, objectiveOnly, err = room.pyWorker.ForceUndoCommand(room.Code, requester, cmd, curSeq)
		if shouldAutoRebuildAndRetry(room.pyWorker, genBefore, err) {
			room.pyBuiltSeq = -1
			if rerr := room.ensurePyRoomLocked(room.pyWorker); rerr == nil {
				next, undoTo, objectiveOnly, err = room.pyWorker.ForceUndoCommand(room.Code, requester, cmd, curSeq)
			}
		}
		if err != nil {
			return err
		}
		if undoTo != targetSeq || objectiveOnly {
			return fmt.Errorf("强制撤回目标校验不一致（%d != %d）", undoTo, targetSeq)
		}
		event.UndoTo = &undoTo
		event.ObjectiveOnly = false
		room.lastExecutedAction = nil
	} else {
		if len(room.History) != len(room.Events)+1 {
			var err error
			room.History, err = rebuildHistory(room.Record, len(room.Events))
			if err != nil {
				return err
			}
		}
		var err error
		next, event, err = room.forceUndo(cmd)
		if err != nil {
			return err
		}
	}

	now := time.Now().UnixMilli()
	prevEventsLen := len(room.Events)
	prevHistoryLen := len(room.History)
	prevState := room.State
	prevDecisionClock, prevTimings := room.DecisionClock, len(room.DecisionTimings)
	prevClock := room.TurnClock
	prevBotError := room.botError
	prevReviewCache := room.reviewCache
	prevHadForceUsed := room.ForceUndoUsed != nil && room.ForceUndoUsed[requester]
	hadMuted, prevMutedKey := false, ""
	if room.AiAssistMuted != nil {
		prevMutedKey, hadMuted = room.AiAssistMuted[requester]
	}

	undidAi := false
	for idx := targetSeq; idx < prevEventsLen; idx++ {
		if idx >= 0 && room.Events[idx].Command.Mode == "ai-assist" {
			undidAi = true
			break
		}
	}
	if undidAi {
		if sk := aiAssistSeriesKey(next, requester); sk != "" {
			if room.AiAssistMuted == nil {
				room.AiAssistMuted = map[int]string{}
			}
			room.AiAssistMuted[requester] = sk
		}
	}

	room.Events = append(room.Events, event)
	if reqKey != "" {
		if room.Requests == nil {
			room.Requests = map[string]int{}
		}
		room.Requests[reqKey] = event.Seq
	}
	if room.ForceUndoUsed == nil {
		room.ForceUndoUsed = map[int]bool{}
	}
	room.ForceUndoUsed[requester] = true
	room.appendDecisionTiming(requester, now)
	room.DecisionClock = decisionClock(next, len(room.Events), now)
	if next != nil && next.Phase == "playing" && !next.InBreak &&
		(room.TurnClock == nil || room.TurnClock.StoppedAt != 0 || room.TurnClock.Player != next.Active) {
		room.TurnClock = &TurnClock{Key: fmt.Sprintf("%d:%d:%d", next.Active, next.Turn, now), Player: next.Active, StartedAt: now}
	} else {
		room.TurnClock = nextTurnClock(room.TurnClock, prevState, next, cmd, now)
	}
	room.State = next
	room.History = append(room.History, next)
	if eng == "python" && room.pyWorker != nil {
		room.pyBuiltGen = room.pyWorker.Gen()
		room.pyBuiltSeq = len(room.Events)
	}
	room.invalidatePyCachesLocked()
	room.aiAssistVisual = nil
	room.botError = ""
	room.reviewCache = nil

	if err := s.save(room); err != nil {
		room.Events = room.Events[:prevEventsLen]
		room.History = room.History[:prevHistoryLen]
		room.State = prevState
		if reqKey != "" {
			delete(room.Requests, reqKey)
		}
		if prevHadForceUsed {
			room.ForceUndoUsed[requester] = true
		} else {
			delete(room.ForceUndoUsed, requester)
		}
		room.DecisionClock = prevDecisionClock
		room.DecisionTimings = room.DecisionTimings[:prevTimings]
		room.TurnClock = prevClock
		room.botError = prevBotError
		room.reviewCache = prevReviewCache
		if hadMuted {
			room.AiAssistMuted[requester] = prevMutedKey
		} else if room.AiAssistMuted != nil {
			delete(room.AiAssistMuted, requester)
		}
		if eng == "python" && room.pyWorker != nil {
			if rebuilt, _, rerr := room.pyWorker.RebuildRoomEx(room.Code, room.Seed, roomSeatNames(room), room.Options, room.Events, room.PythonMergeEffects, true); rerr == nil && len(rebuilt) > 0 {
				room.History = rebuilt
				room.State = rebuilt[len(rebuilt)-1]
				room.pyBuiltGen = room.pyWorker.Gen()
				room.pyBuiltSeq = len(room.Events)
				room.invalidatePyCachesLocked()
			}
		}
		return err
	}
	return nil
}

func (s *Server) forceUndoHandler(w http.ResponseWriter, req *http.Request) {
	var in struct {
		ID        string `json:"id"`
		Mode      string `json:"mode"`
		TargetSeq *int   `json:"targetSeq,omitempty"`
		ExamMode  *bool  `json:"examMode,omitempty"`
	}
	if !read(w, req, &in) {
		return
	}
	room, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	room.Lock()
	defer room.Unlock()
	you := auth(req, room)
	if you < 0 {
		sendError(w, 403, errors.New("只有已入座玩家可发起强制撤回"))
		return
	}
	if strings.TrimSpace(room.Exercise) != "" {
		sendError(w, 409, errors.New("规则演练模式不支持强制撤回"))
		return
	}
	if !room.Started || room.State == nil {
		sendError(w, 409, errors.New("房间尚未开始"))
		return
	}
	if slices.Contains(room.BotSeats, you) {
		sendError(w, 409, errors.New("当前席位由 AI 托管，请先结束接管"))
		return
	}
	reqID := strings.TrimSpace(in.ID)
	if len(reqID) < 8 || len(reqID) > 80 {
		sendError(w, 400, errors.New("缺少有效请求 ID"))
		return
	}
	reqKey := fmt.Sprintf("%d:force-undo:%s", you, reqID)
	if _, ok := room.Requests[reqKey]; ok {
		send(w, 200, envelope(room, you))
		return
	}

	eng := normalizedRoomEngine(room.Engine)
	if eng == "python" {
		if room.pyWorker == nil {
			room.pyWorker = s.pyWorker
		}
		if err := room.ensurePyRoomLocked(room.pyWorker); err != nil {
			sendError(w, 500, err)
			return
		}
	} else if len(room.History) != len(room.Events)+1 {
		if hs, herr := rebuildHistory(room.Record, len(room.Events)); herr == nil {
			room.History = hs
		} else {
			sendError(w, 500, herr)
			return
		}
	}

	mode := strings.TrimSpace(in.Mode)
	if mode == "" {
		mode = "force-step"
	}
	if !isForceUndoMode(mode) {
		sendError(w, 400, errors.New("无效的强制撤回模式"))
		return
	}

	validSet, _ := validForceUndoTargets(room.Events)
	var targetSeq int
	var stepsReverted int
	var includesOthers bool
	if mode == "force-to" {
		if in.TargetSeq == nil {
			sendError(w, 400, errors.New("缺少目标局面序号 targetSeq"))
			return
		}
		targetSeq = *in.TargetSeq
		if !validSet[targetSeq] {
			sendError(w, 409, errors.New("所选回放节点不在当前有效对局路径上，无法强制撤回"))
			return
		}
		stepsReverted, includesOthers = forceUndoStepSummary(room.Events, you, targetSeq)
	} else {
		if in.TargetSeq != nil && validSet[*in.TargetSeq] {
			targetSeq = *in.TargetSeq
			stepsReverted, includesOthers = forceUndoStepSummary(room.Events, you, targetSeq)
		} else {
			undoSt := room.undoStatus(you)
			var reason string
			targetSeq, stepsReverted, includesOthers, reason = room.forceStepTarget(you, undoSt)
			if targetSeq < 0 {
				sendError(w, 409, errors.New(reason))
				return
			}
		}
	}
	if stepsReverted <= 0 {
		sendError(w, 409, errors.New("当前没有可强制撤回的步骤"))
		return
	}

	humanOpps := humanOpponentSeats(room, you)
	if len(humanOpps) == 0 {
		isExam := (room.ExamSeats != nil && room.ExamSeats[you]) || (in.ExamMode != nil && *in.ExamMode)
		if isExam {
			if room.ExamSeats == nil {
				room.ExamSeats = map[int]bool{}
			}
			if !room.ExamSeats[you] {
				room.ExamSeats[you] = true
				_ = s.save(room)
			}
			sendError(w, 403, errors.New("实战考核模式下禁用强制撤回"))
			return
		}
		room.forceUndoReq = nil
		if err := s.executeForceUndoLocked(room, you, mode, targetSeq, reqKey, false); err != nil {
			sendError(w, 422, err)
			return
		}
		room.forceUndoNotice = &ForceUndoNotice{
			ID:        reqID,
			Kind:      "approved",
			Requester: you,
			Actor:     you,
			ActorName: room.Seats[you].Name,
			TargetSeq: targetSeq,
			Message:   fmt.Sprintf("已强制撤回 %d 步至第 %d 回合（事件 #%d）", stepsReverted, room.turnAtSeq(targetSeq), targetSeq),
			At:        time.Now().UnixMilli(),
		}
		notify(room)
		s.scheduleBotLocked(room)
		send(w, 200, envelope(room, you))
		return
	}

	// Has >= 1 human opponent: require unanimous consent from all human opponents.
	room.syncForceUndoReqLocked()
	if room.forceUndoReq != nil {
		if room.forceUndoReq.Requester == you && room.forceUndoReq.TargetSeq == targetSeq && room.forceUndoReq.BaseSeq == len(room.Events) {
			send(w, 200, envelope(room, you))
			return
		}
		sendError(w, 409, errors.New("当前已有一条待处理的强制撤回请求，请先等待处理或取消"))
		return
	}
	room.forceUndoReq = &ForceUndoRequest{
		ID:             reqID,
		Requester:      you,
		RequesterName:  room.Seats[you].Name,
		Mode:           mode,
		TargetSeq:      targetSeq,
		TargetTurn:     room.turnAtSeq(targetSeq),
		BaseSeq:        len(room.Events),
		StepsReverted:  stepsReverted,
		IncludesOthers: includesOthers,
		RequiredSeats:  humanOpps,
		Approvals:      map[int]bool{},
		CreatedAt:      time.Now().UnixMilli(),
	}
	room.forceUndoNotice = nil
	notify(room)
	send(w, 200, envelope(room, you))
}

func (s *Server) respondForceUndoHandler(w http.ResponseWriter, req *http.Request) {
	var in struct {
		RequestID string `json:"requestId"`
		Decision  string `json:"decision"` // "approve" | "reject" | "cancel"
	}
	if !read(w, req, &in) {
		return
	}
	room, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	room.Lock()
	defer room.Unlock()
	you := auth(req, room)
	if you < 0 {
		sendError(w, 403, errors.New("只有已入座玩家可处理强制撤回请求"))
		return
	}
	room.syncForceUndoReqLocked()
	pending := room.forceUndoReq
	if pending == nil {
		sendError(w, 409, errors.New("当前没有待处理的强制撤回请求（可能已完成、已取消或局面已变化）"))
		return
	}
	if strings.TrimSpace(in.RequestID) != "" && pending.ID != strings.TrimSpace(in.RequestID) {
		sendError(w, 409, errors.New("强制撤回请求已更新，请按最新请求操作"))
		return
	}

	decision := strings.ToLower(strings.TrimSpace(in.Decision))
	now := time.Now().UnixMilli()
	actorName := room.Seats[you].Name
	switch decision {
	case "cancel":
		if you != pending.Requester {
			sendError(w, 403, errors.New("只有发起人可以取消强制撤回请求"))
			return
		}
		room.forceUndoReq = nil
		room.forceUndoNotice = &ForceUndoNotice{
			ID:        pending.ID,
			Kind:      "cancelled",
			Requester: pending.Requester,
			Actor:     you,
			ActorName: actorName,
			TargetSeq: pending.TargetSeq,
			Message:   fmt.Sprintf("%s 取消了强制撤回请求", actorName),
			At:        now,
		}
		notify(room)
		s.scheduleBotLocked(room)
		send(w, 200, envelope(room, you))
		return

	case "reject":
		if !slices.Contains(pending.RequiredSeats, you) {
			sendError(w, 403, errors.New("你不在本次强制撤回审批名单中"))
			return
		}
		room.forceUndoReq = nil
		room.forceUndoNotice = &ForceUndoNotice{
			ID:        pending.ID,
			Kind:      "rejected",
			Requester: pending.Requester,
			Actor:     you,
			ActorName: actorName,
			TargetSeq: pending.TargetSeq,
			Message:   fmt.Sprintf("%s 拒绝了 %s 的强制撤回请求", actorName, pending.RequesterName),
			At:        now,
		}
		notify(room)
		s.scheduleBotLocked(room)
		send(w, 200, envelope(room, you))
		return

	case "approve":
		if !slices.Contains(pending.RequiredSeats, you) {
			sendError(w, 403, errors.New("你不在本次强制撤回审批名单中"))
			return
		}
		if pending.Approvals == nil {
			pending.Approvals = map[int]bool{}
		}
		pending.Approvals[you] = true
		allApproved := true
		for _, seatIdx := range pending.RequiredSeats {
			if !pending.Approvals[seatIdx] {
				allApproved = false
				break
			}
		}
		if !allApproved {
			notify(room)
			send(w, 200, envelope(room, you))
			return
		}
		reqKey := fmt.Sprintf("%d:force-undo:%s", pending.Requester, pending.ID)
		if err := s.executeForceUndoLocked(room, pending.Requester, pending.Mode, pending.TargetSeq, reqKey, true); err != nil {
			sendError(w, 422, err)
			return
		}
		room.forceUndoReq = nil
		room.forceUndoNotice = &ForceUndoNotice{
			ID:        pending.ID,
			Kind:      "approved",
			Requester: pending.Requester,
			Actor:     you,
			ActorName: actorName,
			TargetSeq: pending.TargetSeq,
			Message:   fmt.Sprintf("全体真人对手已同意，已强制撤回 %d 步至第 %d 回合（事件 #%d）", pending.StepsReverted, pending.TargetTurn, pending.TargetSeq),
			At:        now,
		}
		notify(room)
		s.scheduleBotLocked(room)
		send(w, 200, envelope(room, you))
		return

	default:
		sendError(w, 400, errors.New("无效的审批决定，仅支持 approve / reject / cancel"))
		return
	}
}
