package server

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math"
	"net/http"
	"slices"
	"time"

	"arknova.training/internal/game"
)

type BotStatus struct {
	Player  int    `json:"player"`
	Running bool   `json:"running"`
	Error   string `json:"error,omitempty"`
	Model   string `json:"model,omitempty"`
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
	if r.botStop || r.botRunning || r.botError != "" || r.State == nil || r.State.Phase == "ended" || !slices.Contains(r.BotSeats, game.DecisionPlayer(r.State)) {
		return
	}
	r.botRunning = true
	go s.runBots(r)
}

func (s *Server) runBots(r *Room) {
	steps, turn := 0, -1
	recovery := false
	repairs := map[string]int{}
	for {
		// Preserve visible settlement steps and allow human undo/other requests
		// between bot intentions. Strategy calculations never hold the room lock.
		time.Sleep(s.botDelay)
		r.Lock()
		if r.botStop || r.State == nil || r.State.Phase == "ended" || !slices.Contains(r.BotSeats, game.DecisionPlayer(r.State)) {
			r.botRunning = false
			notify(r)
			r.Unlock()
			return
		}
		state, seq, roomPreset := r.State, len(r.Events), r.BotPreset
		var context BotContext
		if s.contextBotAdvice != nil {
			if len(r.History) == 0 {
				var err error
				r.History, err = rebuildHistory(r.Record, len(r.Events))
				if err != nil {
					s.botFailureLocked(r, err)
					r.Unlock()
					return
				}
			}
			context = BotContext{Code: r.Code, State: state, History: slices.Clone(r.History), Events: slices.Clone(r.Events)}
		}
		who := game.DecisionPlayer(state)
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
		r.Unlock()
		var advice game.Advice
		var err error
		if s.contextBotAdvice != nil {
			context.Recovery = recovery
			advice, err = s.contextBotAdvice(context, who, 12)
		} else if recovery {
			advice, err = game.StrategyRepairAdvice(state, who)
		} else {
			advice, err = s.advisePreset(ctxBackground(), roomPreset, state, who, 12, "zh")
		}
		r.Lock()
		if r.botStop {
			r.botRunning = false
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
			// The hidden actual state is used only for final legality/settlement,
			// never to score candidate outcomes or select lucky future draws.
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
		clock := r.TurnClock
		oldDecisionClock, oldTimings := r.DecisionClock, len(r.DecisionTimings)
		r.Events = append(r.Events, event)
		r.appendDecisionTiming(event.Command.Player, time.Now().UnixMilli())
		if len(r.DecisionTimings) > 0 {
			r.DecisionTimings[len(r.DecisionTimings)-1].Model = advice.Method
		}
		r.DecisionClock = decisionClock(next, len(r.Events), time.Now().UnixMilli())
		r.TurnClock = nextTurnClock(clock, r.State, next, event.Command, time.Now().UnixMilli())
		if err = s.save(r); err != nil {
			r.Events = r.Events[:seq]
			r.DecisionClock = oldDecisionClock
			r.DecisionTimings = r.DecisionTimings[:oldTimings]
			r.TurnClock = clock
			s.botFailureLocked(r, err)
			r.Unlock()
			return
		}
		r.State = next
		r.History = append(r.History, next)
		s.scheduleTimeoutLocked(r)
		recovery = advice.NeedsUndo
		notify(r)
		r.Unlock()
	}
}

func (s *Server) botFailureLocked(r *Room, err error) {
	log.Printf("bot room %s: %v", r.Code, err)
	r.botRunning = false
	// Raw legality errors can contain the bot's private card IDs.
	r.botError = "机器人暂时无法处理当前选择。可以重试；若仍停住，请记录房间号反馈。"
	notify(r)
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
	state, seq, roomPreset := r.State, len(r.Events), r.BotPreset
	if state == nil || state.Phase == "ended" || game.DecisionPlayer(state) != who {
		r.Unlock()
		sendError(w, 409, errors.New("请在轮到自己选择时查看提示"))
		return
	}
	r.Unlock()
	lang := normalizeLang(req.URL.Query().Get("lang"))
	preset := roomPreset
	if qPreset := req.URL.Query().Get("preset"); qPreset != "" {
		validPreset, pErr := s.validateBotPreset(qPreset)
		if pErr != nil {
			sendError(w, 400, pErr)
			return
		}
		preset = validPreset
	}
	advice, err := s.advisePreset(req.Context(), preset, state, who, 3, lang)
	if err != nil {
		if req.Context().Err() != nil {
			sendError(w, 408, req.Context().Err())
			return
		}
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
	Reasons   []string `json:"reasons"`
}
type TrainingAnalysis struct {
	Player    int             `json:"player"`
	Name      string          `json:"name"`
	Method    string          `json:"method"`
	Summary   string          `json:"summary"`
	Decisions int             `json:"decisions"`
	Entries   []TrainingEntry `json:"entries"`
	Unrated   int             `json:"unrated"`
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
	if r.State == nil || r.State.Phase != "ended" {
		r.Unlock()
		sendError(w, 409, errors.New("对局结束后可查看赛后评价"))
		return
	}
	lang := normalizeLang(req.URL.Query().Get("lang"))
	preset := s.effectiveAnalysisPreset(req.URL.Query().Get("preset"), r.BotPreset)
	cacheKey := fmt.Sprintf("%d:%s:%s", who, lang, preset)
	if cached, ok := r.reviewCache[cacheKey]; ok {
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
	report, err := s.analyzeTraining(req, history, events, who, name, preset, lang)
	if err != nil {
		sendError(w, 408, err)
		return
	}
	r.Lock()
	if r.reviewCache == nil {
		r.reviewCache = map[string]TrainingAnalysis{}
	}
	r.reviewCache[cacheKey] = report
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

func ctxBackground() context.Context { return context.Background() }

func (s *Server) analyzeTraining(req *http.Request, history []*game.State, events []game.Event, who int, name, preset, lang string) (TrainingAnalysis, error) {
	defaultMethod := "本地启发式评估：比较当时可见信息下的有限候选；估值差距不是实际失分，也不是最优解证明。"
	if lang == "en" {
		defaultMethod = "Local visible-information evaluation comparing legal candidates; score gaps are relative estimates, not exact VP loss."
	}
	report := TrainingAnalysis{Player: who, Name: name, Method: defaultMethod, Entries: []TrainingEntry{}}
	removed := trainingUndone(events)
	regBot, _, hasReg := s.lookupBotPreset(preset)
	for i, e := range events {
		if err := req.Context().Err(); err != nil {
			return report, err
		}
		if e.Command.Player != who || removed[e.Seq] || e.Command.Kind == "undo" || e.Command.Kind == "confirmTurn" {
			continue
		}
		s.yield()
		if err := req.Context().Err(); err != nil {
			return report, err
		}
		before := history[i]
		// Focus on actual decisions; confirmation/automatic settlement is not a
		// strategic mistake. Every evaluation sees the pre-move information only.
		var best, actual game.StrategyRecommendation
		if hasReg && regBot.Analyze != nil {
			stepRes, err := regBot.Analyze(req.Context(), before, who, e.Command, lang)
			if err != nil {
				if req.Context().Err() != nil {
					return report, req.Context().Err()
				}
				report.Unrated++
				continue
			}
			best, actual = stepRes.Best, stepRes.Actual
			if stepRes.Method != "" {
				report.Method = stepRes.Method
			}
		} else {
			advice, err := game.StrategyAdvice(before, who, 1)
			if err != nil || len(advice.Recommendations) == 0 {
				report.Unrated++
				continue
			}
			act, err := game.EvaluateStrategyCommand(before, who, e.Command)
			if err != nil {
				report.Unrated++
				continue
			}
			best, actual = advice.Recommendations[0], act
		}
		gap := math.Max(0, best.Score-actual.Score)
		rating := "接近策略建议"
		if lang == "en" {
			rating = "Close to top recommendation"
			if actual.Score > best.Score+.5 {
				rating = "Higher estimated value than top suggestion"
			} else if gap >= 4 {
				rating = "Key moment to review"
			} else if gap >= 1.5 {
				rating = "Worth comparing alternatives"
			}
		} else {
			if actual.Score > best.Score+.5 {
				rating = "已选方案估值更高"
			} else if gap >= 4 {
				rating = "值得重点复盘"
			} else if gap >= 1.5 {
				rating = "可比较其他方案"
			}
		}
		reasons := append([]string{}, actual.Reasons...)
		if gap >= 1.5 {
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
	if lang == "en" {
		report.Summary = fmt.Sprintf("Evaluated %d decisions (%d key review moments). Undone branches excluded; %d steps unrated.", report.Decisions, important, report.Unrated)
	} else {
		report.Summary = fmt.Sprintf("已评价 %d 个决策，其中 %d 个值得重点复盘。已排除撤回分支；%d 个步骤未评价。", report.Decisions, important, report.Unrated)
	}
	return report, nil
}
