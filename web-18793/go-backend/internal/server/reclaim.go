package server

import (
	"errors"
	"net/http"
	"slices"
	"time"
)

// Reclaim only the seat authenticated by this request, never a supplied name.
func (s *Server) reclaim(w http.ResponseWriter, req *http.Request) {
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	defer r.Unlock()
	who := auth(req, r)
	if who < 0 {
		sendError(w, 403, errors.New("请使用原玩家身份结束接管"))
		return
	}
	if !r.Started || r.State == nil || r.State.Phase == "ended" {
		sendError(w, 409, errors.New("需要进行中的对局"))
		return
	}
	if slices.Contains(r.BotSeats, who) {
		oldSeats, oldClock := r.BotSeats, r.DecisionClock
		r.BotSeats = slices.DeleteFunc(slices.Clone(r.BotSeats), func(i int) bool { return i == who })
		// Grant a full timeout window, without changing the game or turn clock.
		if r.DecisionClock != nil && r.DecisionClock.Player == who {
			clock := *r.DecisionClock
			clock.StartedAt = time.Now().UnixMilli()
			r.DecisionClock = &clock
		}
		if err := s.save(r); err != nil {
			r.BotSeats, r.DecisionClock = oldSeats, oldClock
			sendError(w, 500, err)
			return
		}
		r.botError = ""
		s.scheduleBotLocked(r)
		notify(r)
	}
	// runBots rechecks BotSeats after inference, so pending AI advice is discarded.
	send(w, 200, envelope(r, who))
}
