package server

import (
	"arknova.training/internal/game"
	"errors"
	"net/http"
	"slices"
	"time"
)

// Room metadata, never part of the deterministic rules or policy observation.
type DecisionClock struct {
	Player    int   `json:"player"`
	Seq       int   `json:"seq"`
	StartedAt int64 `json:"startedAt"`
}
type DecisionTiming struct {
	Model     string `json:"model,omitempty"`
	Seq       int    `json:"seq"`
	Player    int    `json:"player"`
	ElapsedMs int64  `json:"elapsedMs"`
	Timed     bool   `json:"timed"`
	Bot       bool   `json:"bot"`
}

func validTimeout(seconds int) bool { return seconds == 0 || seconds >= 30 && seconds <= 3600 }
func decisionClock(st *game.State, seq int, now int64) *DecisionClock {
	who := game.DecisionPlayer(st)
	if who < 0 {
		return nil
	}
	return &DecisionClock{Player: who, Seq: seq, StartedAt: now}
}
func (r *Room) appendDecisionTiming(actor int, now int64) {
	c := r.DecisionClock
	row := DecisionTiming{Seq: len(r.Events), Player: actor, Bot: slices.Contains(r.BotSeats, actor)}
	if c != nil && c.Player == actor && c.Seq == len(r.Events)-1 && now >= c.StartedAt {
		row.Timed = true
		row.ElapsedMs = now - c.StartedAt
	}
	r.DecisionTimings = append(r.DecisionTimings, row)
}

// Caller holds r. Each room has at most one inactivity timer. Only a committed
// operation resets it; refresh, hint requests and invalid commands cannot do so.
func (s *Server) scheduleTimeoutLocked(r *Room) {
	if r.timeoutTimer != nil {
		r.timeoutTimer.Stop()
		r.timeoutTimer = nil
	}
	if !r.Started || r.State == nil || r.State.Phase == "ended" || r.botStop {
		return
	}
	if r.DecisionClock == nil {
		r.DecisionClock = decisionClock(r.State, len(r.Events), time.Now().UnixMilli())
	}
	c := r.DecisionClock
	if r.TimeoutSeconds == 0 || c == nil || slices.Contains(r.BotSeats, c.Player) {
		return
	}
	seq, player, started := c.Seq, c.Player, c.StartedAt
	wait := time.Until(time.UnixMilli(started + int64(r.TimeoutSeconds)*1000))
	if wait < 0 {
		wait = 0
	}
	r.timeoutTimer = time.AfterFunc(wait, func() {
		r.Lock()
		defer r.Unlock()
		current := r.DecisionClock
		if current == nil || current.Seq != seq || current.Player != player || current.StartedAt != started || r.botStop || len(r.Events) != seq || game.DecisionPlayer(r.State) != player {
			return
		}
		if !slices.Contains(r.BotSeats, player) {
			old := slices.Clone(r.BotSeats)
			r.BotSeats = append(r.BotSeats, player)
			slices.Sort(r.BotSeats)
			if err := s.save(r); err != nil {
				r.BotSeats = old
				r.botError = "超时托管保存失败，尚未接管，请房主处理。"
				notify(r)
				return
			}
		}
		r.botError = ""
		s.scheduleBotLocked(r)
		notify(r)
	})
}

func (s *Server) kick(w http.ResponseWriter, req *http.Request) {
	var in struct {
		Expected int `json:"expected"`
		Seat     int `json:"seat"`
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
		sendError(w, 403, errors.New("只有房主可以移出玩家"))
		return
	}
	if r.Started || in.Expected != r.ConfigRevision {
		sendError(w, 409, errors.New("仅能在准备时移出玩家；设置有变化请刷新"))
		return
	}
	if in.Seat < 0 || in.Seat >= len(r.Seats) || r.Seats[in.Seat].Hash == "" {
		sendError(w, 400, errors.New("座位无效"))
		return
	}
	if r.Seats[in.Seat].Hash == r.HostHash {
		sendError(w, 400, errors.New("房主不能移出自己"))
		return
	}
	oldSeat, oldBots := r.Seats[in.Seat], slices.Clone(r.BotSeats)
	r.Seats[in.Seat] = Seat{}
	r.BotSeats = slices.DeleteFunc(slices.Clone(r.BotSeats), func(seat int) bool { return seat == in.Seat })
	r.ConfigRevision++
	if err = s.save(r); err != nil {
		r.Seats[in.Seat] = oldSeat
		r.BotSeats = oldBots
		r.ConfigRevision--
		sendError(w, 500, err)
		return
	}
	notify(r)
	send(w, 200, responseEnvelope(r, req))
}
