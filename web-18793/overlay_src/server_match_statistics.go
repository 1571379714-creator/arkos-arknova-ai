package server

import (
	"arknova.training/internal/game"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"slices"
	"strings"
)

type PlayerStatistics struct {
	Player         int             `json:"player"`
	Actions        map[string]int  `json:"actions"`
	Decisions      int             `json:"decisions"`
	UndoCount      int             `json:"undoCount"`
	TimedDecisions int             `json:"timedDecisions"`
	TotalMs        int64           `json:"totalMs"`
	MaxMs          int64           `json:"maxMs"`
	MedianMs       int64           `json:"medianMs"`
	P90Ms          int64           `json:"p90Ms"`
	MoneyGained    int             `json:"moneyGained"`
	MoneySpent     int             `json:"moneySpent"`
	AnimalsPlayed  int             `json:"animalsPlayed"`
	SponsorsPlayed int             `json:"sponsorsPlayed"`
	ArkNova        json.RawMessage `json:"arkNova,omitempty"`
}

func isMainActionKind(act string) bool {
	switch act {
	case "animals", "build", "cards", "association", "sponsors":
		return true
	default:
		return false
	}
}

func effectiveActionName(ev game.Event, before *game.State) string {
	cmd := ev.Command
	if (cmd.Kind == "action" || cmd.Kind == "choice") && isMainActionKind(cmd.Action) {
		return cmd.Action
	}
	if (cmd.Kind == "choice" || cmd.Kind == "pyOption") && strings.HasPrefix(cmd.Target, "[") {
		var arr []any
		if err := json.Unmarshal([]byte(cmd.Target), &arr); err == nil && len(arr) >= 1 {
			tag, _ := arr[0].(string)
			if (tag == "act" || tag == "xtoken") && len(arr) >= 2 {
				act, _ := arr[1].(string)
				if isMainActionKind(act) {
					return act
				}
			}
			if tag == "repeat" && before != nil && before.Resolution != nil && isMainActionKind(before.Resolution.RepeatAction) {
				return before.Resolution.RepeatAction
			}
		}
	}
	if cmd.Kind == "choice" && !strings.HasPrefix(cmd.Choice, "pyopt:") && before != nil && before.Resolution != nil && before.Resolution.Input != nil && before.Resolution.Input.Kind == "repeatAction" {
		if cmd.Choice != "finish" && cmd.Choice != "skip" && isMainActionKind(before.Resolution.RepeatAction) {
			return before.Resolution.RepeatAction
		}
	}
	return ""
}

func matchStatistics(history []*game.State, events []game.Event, timings []DecisionTiming) []PlayerStatistics {
	if len(history) != len(events)+1 || len(history) == 0 {
		return nil
	}
	rows := make([]PlayerStatistics, len(history[0].Players))
	samples := make([][]int64, len(rows))
	for i := range rows {
		rows[i] = PlayerStatistics{Player: i, Actions: map[string]int{}}
	}
	// Match the actual effective undo ancestry, including objective-only branches.
	removed := trainingUndone(events)
	for i, ev := range events {
		who := ev.Command.Player
		if who < 0 || who >= len(rows) {
			continue
		}
		rows[who].Decisions++
		if ev.UndoTo != nil {
			rows[who].UndoCount++
			continue
		}
		if removed[i+1] {
			continue
		}
		before, after := history[i], history[i+1]
		if act := effectiveActionName(ev, before); act != "" {
			rows[who].Actions[act]++
		}
		for p := range rows {
			delta := after.Players[p].Money - before.Players[p].Money
			if delta > 0 {
				rows[p].MoneyGained += delta
			} else {
				rows[p].MoneySpent -= delta
			}
			for _, id := range after.Players[p].Played {
				if slices.Contains(before.Players[p].Played, id) {
					continue
				}
				d, err := game.RulesDefinition(after.Ruleset, id)
				if err != nil {
					continue
				}
				if d.Kind == "animal" {
					rows[p].AnimalsPlayed++
				}
				if d.Kind == "sponsor" {
					rows[p].SponsorsPlayed++
				}
			}
		}
	}
	// Time spent on undo/abandoned branches still happened. Never erase it, and
	// never invent timings for legacy events lacking transport timestamps.
	seen := map[int]bool{}
	for _, t := range timings {
		if !t.Timed || t.Seq < 1 || t.Seq > len(events) || seen[t.Seq] || t.Player < 0 || t.Player >= len(rows) || events[t.Seq-1].Command.Player != t.Player || t.ElapsedMs < 0 {
			continue
		}
		seen[t.Seq] = true
		row := &rows[t.Player]
		row.TimedDecisions++
		row.TotalMs += t.ElapsedMs
		row.MaxMs = max(row.MaxMs, t.ElapsedMs)
		samples[t.Player] = append(samples[t.Player], t.ElapsedMs)
	}
	for i := range rows {
		ss := samples[i]
		if len(ss) > 0 {
			slices.Sort(ss)
			rows[i].MedianMs = ss[(len(ss)-1)/2]
			rows[i].P90Ms = ss[int(math.Ceil(.9*float64(len(ss))))-1]
		}
	}
	return rows
}
func (s *Server) statistics(w http.ResponseWriter, req *http.Request) {
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	defer r.Unlock()
	if !registered(r, requestToken(req)) {
		sendError(w, 401, errors.New("请先加入此房间"))
		return
	}
	if r.State == nil || r.State.Phase != "ended" {
		sendError(w, 409, errors.New("统计在正式结算后开放"))
		return
	}
	if normalizedRoomEngine(r.Engine) == "python" {
		pw := r.pyWorker
		if pw == nil {
			pw = s.pyWorker
		}
		if pw != nil {
			if err := r.ensurePyRoomLocked(pw); err != nil {
				sendError(w, 500, err)
				return
			}
		}
	}
	hs := r.History
	if len(hs) != len(r.Events)+1 {
		if normalizedRoomEngine(r.Engine) == "python" && s.pyWorker != nil {
			if err := r.ensurePyRoomLocked(s.pyWorker); err != nil {
				sendError(w, 500, err)
				return
			}
			hs = r.History
		} else {
			hs, err = rebuildHistory(r.Record, len(r.Events))
		}
		if err != nil {
			sendError(w, 500, err)
			return
		}
	}
	rows := matchStatistics(hs, r.Events, r.DecisionTimings)
	if normalizedRoomEngine(r.Engine) == "python" {
		pw := r.pyWorker
		if pw == nil {
			pw = s.pyWorker
		}
		if pw != nil {
			genBefore := pw.Gen()
			arkRows, aerr := pw.PythonMatchStatistics(r.Code)
			if shouldAutoRebuildAndRetry(pw, genBefore, aerr) {
				if rerr := r.ensurePyRoomLocked(pw); rerr == nil {
					arkRows, aerr = pw.PythonMatchStatistics(r.Code)
				}
			}
			if aerr == nil && len(arkRows) == len(rows) {
				for i := range rows {
					rows[i].ArkNova = arkRows[i]
				}
			}
		}
	}
	send(w, 200, map[string]any{"players": rows, "note": "终局统计完整对齐 Ark Nova Stat（62项单局指标 + 回合/资金转化效率与果断计数），均按有效分支（排除撤回）精确回放统计。计时包含真实发生过的撤回等待、离席及机器人思考；中位数采用较低中位数，P90采用最近秩。"})
}
