package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"net/http"
	"slices"
	"strings"
	"time"

	"arknova.training/internal/game"
)

// ExplicitBotPolicyError marks deterministic policy applicability/mapping errors
// whose message should surface verbatim on BotStatus.Error with zero fallback.
type ExplicitBotPolicyError struct {
	Msg string
}

func (e ExplicitBotPolicyError) Error() string { return e.Msg }

type BotStatus struct {
	Player    int    `json:"player"`
	Running   bool   `json:"running"`
	StartedAt int64  `json:"startedAt,omitempty"`
	ServerNow int64  `json:"serverNow,omitempty"`
	Budget    string `json:"budget,omitempty"`
	Compute   string `json:"compute,omitempty"`
	Error     string `json:"error,omitempty"`
	Model     string `json:"model,omitempty"`
}

func (r *Room) appendBot() {
	normalizeLobby(&r.Record)
	index := emptySeat(r)
	if index < 0 {
		return
	}
	r.placeBot(index)
}

func (r *Room) placeBot(index int) {
	r.Seats[index] = Seat{fmt.Sprintf("策略机器人 %d", index+1), hash(randomToken(32))}
	r.BotSeats = append(r.BotSeats, index)
	slices.Sort(r.BotSeats)
}

func (s *Server) addBots(w http.ResponseWriter, req *http.Request) {
	var in struct {
		Count    int    `json:"count"`
		Expected *int   `json:"expected"`
		Seat     *int   `json:"seat"`
		Action   string `json:"action"`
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
	if !host(r, requestToken(req)) {
		sendError(w, 403, errors.New("只有房主可以添加机器人"))
		return
	}
	if r.Started || in.Expected != nil && *in.Expected != r.ConfigRevision {
		sendError(w, 409, errors.New("请在开局前向空席位添加机器人"))
		return
	}
	if in.Action != "" && in.Action != "add" && in.Action != "remove" {
		sendError(w, 400, errors.New("机器人操作无效"))
		return
	}
	if in.Action != "remove" && normalizedRoomEngine(r.Engine) == "python" {
		if err := validatePythonBotOptions(r.BotPolicy, r.Options); err != nil {
			sendError(w, 409, err)
			return
		}
	}
	normalizeLobby(&r.Record)
	if in.Seat != nil {
		if *in.Seat < 0 || *in.Seat >= r.Capacity {
			sendError(w, 400, errors.New("座位无效"))
			return
		}
		if in.Action == "remove" {
			if !slices.Contains(r.BotSeats, *in.Seat) {
				sendError(w, 409, errors.New("这个座位没有机器人"))
				return
			}
		} else if r.Seats[*in.Seat].Hash != "" {
			sendError(w, 409, errors.New("请向空席位添加机器人"))
			return
		}
	} else {
		available := 0
		for _, p := range r.Seats {
			if p.Hash == "" {
				available++
			}
		}
		if in.Action == "remove" || in.Count < 1 || in.Count > available {
			sendError(w, 409, errors.New("请在开局前向空席位添加机器人"))
			return
		}
	}
	oldSeats, oldBots := slices.Clone(r.Seats), slices.Clone(r.BotSeats)
	if in.Seat != nil {
		if in.Action == "remove" {
			r.Seats[*in.Seat] = Seat{}
			r.BotSeats = slices.DeleteFunc(slices.Clone(r.BotSeats), func(i int) bool { return i == *in.Seat })
		} else {
			r.placeBot(*in.Seat)
		}
	} else {
		for i := 0; i < in.Count; i++ {
			r.appendBot()
		}
	}
	r.ConfigRevision++
	if err = s.save(r); err != nil {
		r.Seats, r.BotSeats = oldSeats, oldBots
		r.ConfigRevision--
		sendError(w, 500, err)
		return
	}
	notify(r)
	send(w, 200, responseEnvelope(r, req))
}

func (s *Server) retryBots(w http.ResponseWriter, req *http.Request) {
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	defer r.Unlock()
	if !host(r, requestToken(req)) {
		sendError(w, 403, errors.New("只有房主可以重试机器人"))
		return
	}
	if r.State == nil || !slices.Contains(r.BotSeats, game.DecisionPlayer(r.State)) {
		sendError(w, 409, errors.New("当前没有等待行动的机器人"))
		return
	}
	r.botError = ""
	s.scheduleBotLocked(r)
	notify(r)
	send(w, 200, responseEnvelope(r, req))
}

// Caller holds the room mutex. There is at most one runner per room, and each
// choice is committed through the same reducer and journal as human input.
func (s *Server) scheduleBotLocked(r *Room) {
	if s.maintenance.Load() {
		return
	}
	s.scheduleTimeoutLocked(r)
	if r.botStop || r.botRunning || r.botError != "" || r.forceUndoReq != nil || r.State == nil || r.State.Phase == "ended" || !slices.Contains(r.BotSeats, game.DecisionPlayer(r.State)) {
		return
	}
	r.botRunning = true
	r.botStartedAt = time.Now().UnixMilli()
	go s.runBots(r)
}

func (s *Server) runBots(r *Room) {
	steps, turn := 0, -1
	recovery := false
	repairs := map[string]int{}
	for {
		time.Sleep(s.botDelay)
		r.Lock()
		r.syncForceUndoReqLocked()
		if r.botStop || r.forceUndoReq != nil || r.State == nil || r.State.Phase == "ended" || !slices.Contains(r.BotSeats, game.DecisionPlayer(r.State)) {
			r.botRunning = false
			r.botStartedAt = 0
			if !r.botStop && r.forceUndoReq == nil && normalizedRoomEngine(r.Engine) == "python" {
				s.scheduleAiAssistLocked(r)
			}
			notify(r)
			r.Unlock()
			return
		}
		eng := normalizedRoomEngine(r.Engine)
		pol := normalizedBotPolicy(eng, r.BotPolicy)
		budget := normalizedBotBudget(r.BotBudget)
		compute := normalizedBotCompute(r.BotCompute)
		r.botStartedAt = time.Now().UnixMilli()
		state, seq := r.State, len(r.Events)
		roomCode := r.Code
		pyWorker := r.pyWorker
		if pyWorker == nil {
			pyWorker = s.pyWorker
			r.pyWorker = pyWorker
		}
		var pyNeedRebuild bool
		if eng == "python" && pyWorker != nil {
			pyNeedRebuild = pyWorker.Gen() == 0 || r.pyBuiltGen != pyWorker.Gen() || r.pyBuiltSeq != seq || len(r.History) != seq+1
		}
		if state.Turn != turn {
			turn = state.Turn
			steps = 0
		}
		steps++
		if steps > 250 {
			s.botFailureLocked(r, errors.New("decision chain exceeded 250 steps"))
			r.Unlock()
			return
		}
		who := game.DecisionPlayer(state)
		var context BotContext
		if eng == "go" && pol == "go-u180" {
			if len(r.History) == 0 {
				var err error
				r.History, err = rebuildHistory(r.Record, len(r.Events))
				if err != nil {
					s.botFailureLocked(r, err)
					r.Unlock()
					return
				}
			}
			context = BotContext{Code: r.Code, State: state, History: slices.Clone(r.History), Events: slices.Clone(r.Events), Recovery: recovery}
		}
		r.Unlock()

		if eng == "python" {
			if _, _, err := normalizeEnginePolicy(eng, pol); err != nil {
				r.Lock()
				s.botFailureLocked(r, ExplicitBotPolicyError{Msg: err.Error()})
				r.Unlock()
				return
			}
			if pyWorker == nil {
				r.Lock()
				s.botFailureLocked(r, ExplicitBotPolicyError{Msg: "Python worker 未初始化"})
				r.Unlock()
				return
			}
			if pyNeedRebuild {
				if rerr := r.ensurePyRoomUnlocked(pyWorker); rerr != nil {
					r.Lock()
					s.botFailureLocked(r, rerr)
					r.Unlock()
					return
				}
				r.Lock()
				if len(r.Events) == seq && r.State != nil {
					state = r.State
				}
				r.Unlock()
			}
			switch pol {
			case "python-ppo", "python-heuristic":
				genBefore := pyWorker.Gen()
				method, cmd, _, err := pyWorker.PythonAdvice(roomCode, who, pol, budget, compute)
				if shouldAutoRebuildAndRetry(pyWorker, genBefore, err) {
					if rerr := r.ensurePyRoomUnlocked(pyWorker); rerr == nil {
						r.Lock()
						if len(r.Events) == seq && r.State != nil {
							state = r.State
						}
						r.Unlock()
						method, cmd, _, err = pyWorker.PythonAdvice(roomCode, who, pol, budget, compute)
					}
				}
				r.Lock()
				r.syncForceUndoReqLocked()
				if r.botStop || r.forceUndoReq != nil {
					r.botRunning = false
					r.botStartedAt = 0
					r.Unlock()
					return
				}
				if seq != len(r.Events) || r.State != state || !slices.Contains(r.BotSeats, who) {
					r.Unlock()
					continue
				}
				if err != nil {
					s.botFailureLocked(r, ExplicitBotPolicyError{Msg: err.Error()})
					r.Unlock()
					return
				}
				if err = r.ensurePyRoomLocked(pyWorker); err != nil {
					s.botFailureLocked(r, err)
					r.Unlock()
					return
				}
				cmd.Player = who
				genApply := pyWorker.Gen()
				next, execAct, err := pyWorker.ApplyCommand(r.Code, who, cmd, seq)
				if shouldAutoRebuildAndRetry(pyWorker, genApply, err) {
					r.pyBuiltSeq = -1
					if rerr := r.ensurePyRoomLocked(pyWorker); rerr == nil {
						next, execAct, err = pyWorker.ApplyCommand(r.Code, who, cmd, seq)
					}
				}
				if err != nil {
					s.botFailureLocked(r, ExplicitBotPolicyError{Msg: err.Error()})
					r.Unlock()
					return
				}
				if !s.commitBotStepLocked(r, seq, state, next, game.Event{Seq: seq + 1, Command: cmd}, method) {
					r.Unlock()
					return
				}
				r.recordExecutedAction(execAct)
				recovery = false
				notify(r)
				r.Unlock()
				continue

			case "go-h-bridge":
				genBefore := pyWorker.Gen()
				bridgeState, forced, err := pyWorker.PrepareHBridge(roomCode, who)
				if shouldAutoRebuildAndRetry(pyWorker, genBefore, err) {
					if rerr := r.ensurePyRoomUnlocked(pyWorker); rerr == nil {
						r.Lock()
						if len(r.Events) == seq && r.State != nil {
							state = r.State
						}
						r.Unlock()
						bridgeState, forced, err = pyWorker.PrepareHBridge(roomCode, who)
					}
				}
				if err != nil {
					r.Lock()
					s.botFailureLocked(r, ExplicitBotPolicyError{Msg: err.Error()})
					r.Unlock()
					return
				}
				var cands []PyHBridgeCandidate
				if forced != nil {
					cands = []PyHBridgeCandidate{{Command: *forced}}
				} else {
					advice, err := s.advise(bridgeState, who, 12)
					if err != nil {
						r.Lock()
						s.botFailureLocked(r, ExplicitBotPolicyError{Msg: "go-h-bridge 无法生成 Go H 候选（禁止回退）：" + err.Error()})
						r.Unlock()
						return
					}
					for _, rec := range advice.Recommendations {
						cands = append(cands, PyHBridgeCandidate{Command: rec.Command, Summary: rec.Label})
					}
				}
				r.Lock()
				r.syncForceUndoReqLocked()
				if r.botStop || r.forceUndoReq != nil {
					r.botRunning = false
					r.botStartedAt = 0
					r.Unlock()
					return
				}
				if seq != len(r.Events) || r.State != state || !slices.Contains(r.BotSeats, who) {
					r.Unlock()
					continue
				}
				if err = r.ensurePyRoomLocked(pyWorker); err != nil {
					s.botFailureLocked(r, err)
					r.Unlock()
					return
				}
				genApply := pyWorker.Gen()
				cmd, method, _, next, err := pyWorker.ApplyHBridge(r.Code, who, cands)
				if shouldAutoRebuildAndRetry(pyWorker, genApply, err) {
					if rerr := r.ensurePyRoomLocked(pyWorker); rerr == nil {
						cmd, method, _, next, err = pyWorker.ApplyHBridge(r.Code, who, cands)
					}
				}
				if err != nil {
					s.botFailureLocked(r, ExplicitBotPolicyError{Msg: err.Error()})
					r.Unlock()
					return
				}
				cmd.Player = who
				if len(r.History) != len(r.Events)+1 {
					r.History = append([]*game.State{}, r.State)
				}
				if !s.commitBotStepLocked(r, seq, state, next, game.Event{Seq: seq + 1, Command: cmd}, method) {
					r.Unlock()
					return
				}
				recovery = false
				notify(r)
				r.Unlock()
				continue

			default:
				r.Lock()
				s.botFailureLocked(r, ExplicitBotPolicyError{Msg: fmt.Sprintf("Python 引擎不支持机器人策略 %q（Python 无原生 H）", pol)})
				r.Unlock()
				return
			}
		}

		// Go engine bot routing ("go-h" vs "go-u180")
		if _, _, err := normalizeEnginePolicy(eng, pol); err != nil {
			r.Lock()
			s.botFailureLocked(r, ExplicitBotPolicyError{Msg: err.Error()})
			r.Unlock()
			return
		}
		var advice game.Advice
		var err error
		if pol == "go-u180" {
			if s.u180Eligible == nil || s.u180Advisor == nil {
				err = ExplicitBotPolicyError{Msg: "go-u180 未配置（需启用 -ppo-live；禁止静默回退 legacy-full / H）"}
			} else {
				var ok bool
				ok, _, err = s.u180Eligible(context, who)
				if err != nil {
					err = ExplicitBotPolicyError{Msg: "go-u180 资格检查失败（禁止回退）：" + err.Error()}
				} else if !ok {
					err = ExplicitBotPolicyError{Msg: "go-u180 仅支持 map0 + 海洋轮抽且无扩充卡包（禁止回退 legacy-full / H）"}
				} else {
					advice, err = s.u180Advisor(context, who, 12)
					if err != nil {
						err = ExplicitBotPolicyError{Msg: err.Error()}
					}
				}
			}
		} else if recovery {
			advice, err = game.StrategyRepairAdvice(state, who)
		} else {
			advice, err = s.advise(state, who, 12)
		}

		r.Lock()
		r.syncForceUndoReqLocked()
		if r.botStop || r.forceUndoReq != nil {
			r.botRunning = false
			r.botStartedAt = 0
			r.Unlock()
			return
		}
		if seq != len(r.Events) || r.State != state || !slices.Contains(r.BotSeats, who) {
			r.Unlock()
			continue
		}
		if err != nil {
			s.botFailureLocked(r, err)
			r.Unlock()
			return
		}
		if len(r.History) == 0 {
			r.History, err = rebuildHistory(r.Record, len(r.Events))
			if err != nil {
				s.botFailureLocked(r, err)
				r.Unlock()
				return
			}
		}
		var next *game.State
		var event game.Event
		if advice.NeedsUndo {
			command := game.Command{Kind: "undo", Player: who, Mode: "venom-restart"}
			next, event, err = r.undo(command)
			if err == nil {
				key := fmt.Sprintf("%d/%d", next.Active, next.Turn)
				repairs[key]++
				if repairs[key] > 2 {
					err = errors.New("repeated venom repair")
				}
			}
		} else {
			for _, candidate := range advice.Recommendations {
				c := candidate.Command
				c.Player = who
				next, err = game.Apply(r.State, c)
				if err == nil {
					event = game.Event{Seq: seq + 1, Command: c}
					break
				}
			}
			if next == nil && err == nil {
				err = errors.New("no legal strategy command")
			}
		}
		if err != nil {
			s.botFailureLocked(r, err)
			r.Unlock()
			return
		}
		next.LegacyMap11UpgradeCap = false
		next, err = applyUpgradeRepairs(r.Record, next, seq+1)
		if err != nil {
			s.botFailureLocked(r, err)
			r.Unlock()
			return
		}
		if !s.commitBotStepLocked(r, seq, state, next, event, advice.Method) {
			r.Unlock()
			return
		}
		recovery = advice.NeedsUndo
		notify(r)
		r.Unlock()
	}
}

func (s *Server) commitBotStepLocked(r *Room, seq int, prevState, next *game.State, event game.Event, method string) bool {
	clock := r.TurnClock
	oldDecisionClock, oldTimings := r.DecisionClock, len(r.DecisionTimings)
	r.Events = append(r.Events, event)
	r.appendDecisionTiming(event.Command.Player, time.Now().UnixMilli())
	if len(r.DecisionTimings) > 0 {
		r.DecisionTimings[len(r.DecisionTimings)-1].Model = method
	}
	r.DecisionClock = decisionClock(next, len(r.Events), time.Now().UnixMilli())
	r.TurnClock = nextTurnClock(clock, prevState, next, event.Command, time.Now().UnixMilli())
	if err := s.save(r); err != nil {
		r.Events = r.Events[:seq]
		r.DecisionClock = oldDecisionClock
		r.DecisionTimings = r.DecisionTimings[:oldTimings]
		r.TurnClock = clock
		if normalizedRoomEngine(r.Engine) == "python" && r.pyWorker != nil {
			if rebuilt, _, rerr := r.pyWorker.RebuildRoomEx(r.Code, r.Seed, roomSeatNames(r), r.Options, r.Events, r.PythonMergeEffects, true); rerr == nil && len(rebuilt) > 0 {
				r.History = rebuilt
				r.State = rebuilt[len(rebuilt)-1]
				r.pyBuiltGen = r.pyWorker.Gen()
				r.pyBuiltSeq = len(r.Events)
				r.invalidatePyCachesLocked()
			}
		}
		s.botFailureLocked(r, err)
		return false
	}
	r.State = next
	r.History = append(r.History, next)
	if normalizedRoomEngine(r.Engine) == "python" && r.pyWorker != nil {
		r.pyBuiltGen = r.pyWorker.Gen()
		r.pyBuiltSeq = len(r.Events)
	}
	r.invalidatePyCachesLocked()
	s.scheduleTimeoutLocked(r)
	return true
}

func (s *Server) botFailureLocked(r *Room, err error) {
	log.Printf("bot room %s: %v", r.Code, err)
	r.botRunning = false
	r.botStartedAt = 0
	var exp ExplicitBotPolicyError
	if errors.As(err, &exp) {
		r.botError = exp.Msg
	} else {
		// Raw legality errors can contain the bot's private card IDs.
		r.botError = "机器人暂时无法处理当前选择。可以重试；若仍停住，请记录房间号反馈。"
	}
	notify(r)
}

func playerCanDecide(st *game.State, who int) bool {
	if st == nil || st.Phase == "ended" || who < 0 || who >= len(st.Players) {
		return false
	}
	if len(st.Pending) > 0 {
		for _, p := range st.Pending {
			if p.Player == who {
				return true
			}
		}
		return false
	}
	return game.DecisionPlayer(st) == who
}

func (s *Server) hint(w http.ResponseWriter, req *http.Request) {
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	who := auth(req, r)
	if who < 0 {
		r.Unlock()
		sendError(w, 401, errors.New("提示需要此席位身份"))
		return
	}
	if normalizedRoomEngine(r.Engine) == "python" {
		code := r.Code
		state, seq := r.State, len(r.Events)
		qEvalOnly := strings.ToLower(strings.TrimSpace(req.URL.Query().Get("evalOnly")))
		evalOnly := qEvalOnly == "1" || qEvalOnly == "true" || qEvalOnly == "yes"
		atSeq := -1
		if qAtSeq := strings.TrimSpace(req.URL.Query().Get("atSeq")); qAtSeq != "" {
			var parsedSeq int
			if _, perr := fmt.Sscanf(qAtSeq, "%d", &parsedSeq); perr != nil || parsedSeq < 0 || parsedSeq > seq {
				r.Unlock()
				sendError(w, 400, errors.New("无效的 atSeq 参数"))
				return
			}
			atSeq = parsedSeq
		}
		budget := normalizedBotBudget(r.BotBudget)
		if evalOnly {
			budget = "low"
		}
		compute := normalizedBotCompute(r.BotCompute)
		topK := 3
		if qBudget := strings.TrimSpace(req.URL.Query().Get("budget")); qBudget != "" {
			if !isValidBotBudget(qBudget) {
				r.Unlock()
				sendError(w, 400, errors.New("无效的提示搜索深度 budget 参数"))
				return
			}
			budget = normalizedBotBudget(qBudget)
		}
		if qCompute := strings.ToLower(strings.TrimSpace(req.URL.Query().Get("compute"))); qCompute != "" {
			if qCompute != "gpu" && qCompute != "cpu" {
				r.Unlock()
				sendError(w, 400, errors.New("提示算力 compute 仅支持 gpu 或 cpu"))
				return
			}
			compute = qCompute
		}
		if qTopK := strings.TrimSpace(req.URL.Query().Get("topK")); qTopK != "" {
			var parsedK int
			if _, perr := fmt.Sscanf(qTopK, "%d", &parsedK); perr == nil && parsedK >= 1 && parsedK <= 5 {
				topK = parsedK
			}
		}
		pw := r.pyWorker
		if pw == nil {
			pw = s.pyWorker
			r.pyWorker = pw
		}
		if pw == nil {
			r.Unlock()
			sendError(w, 503, errors.New("Python worker 尚未就绪"))
			return
		}
		// RT-61: Rebuild room history FIRST via serialized lock-free helper whenever missing/stale
		// (especially before validating historical `atSeq`, NEVER falling back to latest `r.State`!).
		needRebuild := pw.Gen() == 0 || r.pyBuiltGen != pw.Gen() || r.pyBuiltSeq != seq || len(r.History) != seq+1 || (atSeq >= 0 && atSeq >= len(r.History))
		if needRebuild {
			r.Unlock()
			if rerr := r.ensurePyRoomUnlocked(pw); rerr != nil {
				sendError(w, 500, rerr)
				return
			}
			r.Lock()
			state, seq = r.State, len(r.Events)
		}
		var targetState *game.State
		if atSeq >= 0 {
			if atSeq >= len(r.History) {
				r.Unlock()
				sendError(w, 409, errors.New("历史局面尚未重建完成，请重试"))
				return
			}
			targetState = r.History[atSeq]
		} else {
			targetState = state
		}
		if evalOnly {
			if state == nil || targetState == nil {
				r.Unlock()
				sendError(w, 409, errors.New("对局尚未开始"))
				return
			}
		} else {
			// RT-39 & RT-34 & RT-61: Support simultaneous multi-seat decisions (`playerCanDecide`) AND verified historical `atSeq`.
			if targetState == nil || targetState.Phase == "ended" || !playerCanDecide(targetState, who) {
				r.Unlock()
				sendError(w, 409, errors.New("请在轮到自己选择时查看提示"))
				return
			}
		}
		turnNum := targetState.Turn
		r.Unlock()

		genBefore := pw.Gen()
		advice, hintMeta, err := pw.PythonHint(code, who, turnNum, topK, budget, compute, evalOnly, atSeq)
		if shouldAutoRebuildAndRetry(pw, genBefore, err) {
			if rerr := r.ensurePyRoomUnlocked(pw); rerr == nil {
				advice, hintMeta, err = pw.PythonHint(code, who, turnNum, topK, budget, compute, evalOnly, atSeq)
			}
		}
		if err != nil {
			sendError(w, 422, err)
			return
		}
		send(w, 200, struct {
			Seq      int             `json:"seq"`
			Budget   string          `json:"budget"`
			Compute  string          `json:"compute"`
			HintMeta json.RawMessage `json:"hintMeta,omitempty"`
			game.Advice
		}{seq, budget, compute, hintMeta, advice})
		return
	}
	state, seq := r.State, len(r.Events)
	if state == nil || state.Phase == "ended" || !playerCanDecide(state, who) {
		r.Unlock()
		sendError(w, 409, errors.New("请在轮到自己选择时查看提示"))
		return
	}
	r.Unlock()
	advice, err := s.advise(state, who, 3)
	if err != nil {
		sendError(w, 422, errors.New("当前选择暂未形成可靠建议，请按规则自行决定"))
		return
	}
	send(w, 200, struct {
		Seq int `json:"seq"`
		game.Advice
	}{seq, advice})
}

type TrainingEntry struct {
	Seq       int      `json:"seq"`
	Turn      int      `json:"turn"`
	Chosen    string   `json:"chosen"`
	Suggested string   `json:"suggested"`
	Gap       float64  `json:"gap"`
	Rating    string   `json:"rating"`
	WinBefore *float64 `json:"winBefore,omitempty"`
	WinAfter  *float64 `json:"winAfter,omitempty"`
	WinDelta  *float64 `json:"winDelta,omitempty"`
	Category  string   `json:"category,omitempty"`
	Reasons   []string `json:"reasons"`
}
type TrainingAnalysis struct {
	Player        int             `json:"player"`
	Name          string          `json:"name"`
	Method        string          `json:"method"`
	Fallback      bool            `json:"fallback,omitempty"`
	FallbackSteps int             `json:"fallbackSteps,omitempty"`
	FallbackModel string          `json:"fallbackModel,omitempty"`
	Summary       string          `json:"summary"`
	Decisions     int             `json:"decisions"`
	Overview   json.RawMessage `json:"overview,omitempty"`
	Kline      json.RawMessage `json:"kline,omitempty"`
	Breaks     json.RawMessage `json:"breaks,omitempty"`
	Phases     json.RawMessage `json:"phases,omitempty"`
	Insights   json.RawMessage `json:"insights,omitempty"`
	KeyMoments json.RawMessage `json:"keyMoments,omitempty"`
	Entries    []TrainingEntry `json:"entries"`
	Unrated    int             `json:"unrated"`
}

func (s *Server) analysis(w http.ResponseWriter, req *http.Request) {
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	who := auth(req, r)
	if who < 0 {
		r.Unlock()
		sendError(w, 401, errors.New("评价需要此席位身份"))
		return
	}
	if normalizedRoomEngine(r.Engine) == "python" {
		if r.State == nil || r.State.Phase != "ended" {
			r.Unlock()
			sendError(w, 409, errors.New("对局结束后可查看赛后评价"))
			return
		}
		if cached, ok := r.reviewCache[who]; ok {
			r.Unlock()
			send(w, 200, cached)
			return
		}
		code := r.Code
		names := roomSeatNames(r)
		seed := r.Seed
		opts := r.Options
		evs := append([]game.Event{}, r.Events...)
		merge := r.PythonMergeEffects
		compute := normalizedBotCompute(r.BotCompute)
		if qCompute := strings.ToLower(strings.TrimSpace(req.URL.Query().Get("compute"))); qCompute != "" {
			if qCompute != "gpu" && qCompute != "cpu" {
				r.Unlock()
				sendError(w, 400, errors.New("赛后分析算力 compute 仅支持 gpu 或 cpu"))
				return
			}
			compute = qCompute
		}
		r.Unlock()

		// RT-75: Run 180s post-game `/analysis` on a dedicated `analysisWorker` process
		// completely isolated from `s.pyWorker.mu` so live `/commands` & `/hint` never block!
		apw, werr := s.getOrStartAnalysisWorker()
		if werr != nil {
			sendError(w, 503, fmt.Errorf("赛后分析 worker 尚未就绪: %w", werr))
			return
		}
		if _, _, rerr := apw.RebuildRoomEx(code, seed, names, opts, evs, merge, true); rerr != nil {
			sendError(w, 500, rerr)
			return
		}
		defer func() { _ = apw.DeleteRoom(code) }()
		genBefore := apw.Gen()
		report, aerr := apw.PythonAnalysis(code, who, names, compute)
		if shouldAutoRebuildAndRetry(apw, genBefore, aerr) {
			if _, _, rerr := apw.RebuildRoomEx(code, seed, names, opts, evs, merge, true); rerr == nil {
				report, aerr = apw.PythonAnalysis(code, who, names, compute)
			}
		}
		if aerr != nil {
			sendError(w, 422, aerr)
			return
		}
		r.Lock()
		if r.reviewCache == nil {
			r.reviewCache = map[int]TrainingAnalysis{}
		}
		r.reviewCache[who] = report
		r.Unlock()
		send(w, 200, report)
		return
	}
	if r.State == nil || r.State.Phase != "ended" {
		r.Unlock()
		sendError(w, 409, errors.New("对局结束后可查看赛后评价"))
		return
	}
	if cached, ok := r.reviewCache[who]; ok {
		r.Unlock()
		send(w, 200, cached)
		return
	}
	if len(r.History) != len(r.Events)+1 {
		r.History, err = rebuildHistory(r.Record, len(r.Events))
		if err != nil {
			r.Unlock()
			sendError(w, 500, err)
			return
		}
	}
	history := append([]*game.State{}, r.History...)
	events := append([]game.Event{}, r.Events...)
	name := r.Seats[who].Name
	r.Unlock()
	report, err := analyzeTraining(req, history, events, who, name)
	if err != nil {
		sendError(w, 408, err)
		return
	}
	r.Lock()
	if r.reviewCache == nil {
		r.reviewCache = map[int]TrainingAnalysis{}
	}
	r.reviewCache[who] = report
	r.Unlock()
	send(w, 200, report)
}

func trainingUndone(events []game.Event) map[int]bool {
	removed := map[int]bool{}
	head := func(at int) int {
		for at > 0 && events[at-1].UndoTo != nil && !events[at-1].ObjectiveOnly {
			at = *events[at-1].UndoTo
		}
		return at
	}
	for i, e := range events {
		if e.UndoTo == nil {
			continue
		}
		if e.ObjectiveOnly {
			removed[*e.UndoTo+1] = true
			continue
		}
		for h := head(i); h > *e.UndoTo; h = head(h - 1) {
			removed[h] = true
		}
	}
	return removed
}

func analyzeTraining(req *http.Request, history []*game.State, events []game.Event, who int, name string) (TrainingAnalysis, error) {
	report := TrainingAnalysis{Player: who, Name: name, Method: "本地启发式评估：比较当时可见信息下的有限候选；估值差距不是实际失分，也不是最优解证明。", Entries: []TrainingEntry{}}
	removed := trainingUndone(events)
	for i, e := range events {
		if err := req.Context().Err(); err != nil {
			return report, err
		}
		if e.Command.Player != who || removed[e.Seq] || e.Command.Kind == "undo" || e.Command.Kind == "confirmTurn" {
			continue
		}
		before := history[i]
		advice, err := game.StrategyAdvice(before, who, 1)
		if err != nil || len(advice.Recommendations) == 0 {
			report.Unrated++
			continue
		}
		actual, err := game.EvaluateStrategyCommand(before, who, e.Command)
		if err != nil {
			report.Unrated++
			continue
		}
		best := advice.Recommendations[0]
		gap := math.Max(0, best.Score-actual.Score)
		rating := "接近策略建议"
		if actual.Score > best.Score+.5 {
			rating = "已选方案估值更高"
		} else if gap >= 4 {
			rating = "值得重点复盘"
		} else if gap >= 1 {
			rating = "可比较其他方案"
		}
		reasons := append([]string{}, actual.Reasons...)
		if gap >= 1 {
			reasons = append(reasons, best.Reasons...)
		}
		report.Entries = append(report.Entries, TrainingEntry{Seq: e.Seq, Turn: before.Turn, Chosen: actual.Label, Suggested: best.Label, Gap: math.Round(gap*10) / 10, Rating: rating, Reasons: reasons})
	}
	report.Decisions = len(report.Entries)
	important := 0
	for _, e := range report.Entries {
		if e.Gap >= 4 {
			important++
		}
	}
	report.Summary = fmt.Sprintf("已评价 %d 个决策，其中 %d 个值得重点复盘。已排除撤回分支；%d 个步骤未评价。", report.Decisions, important, report.Unrated)
	return report, nil
}
