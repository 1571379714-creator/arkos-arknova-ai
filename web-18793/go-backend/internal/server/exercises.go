package server

import (
	"net/http"
	"strings"
	"time"

	"arknova.training/internal/game"
)

func (s *Server) createExercise(w http.ResponseWriter, r *http.Request) {
	var in struct{}
	if !read(w, r, &in) {
		return
	}
	id := r.PathValue("id")
	st, err := game.NewExercise(id, 20261007)
	if err != nil {
		sendError(w, 400, err)
		return
	}
	token := randomToken(32)
	opponentToken := randomToken(32)
	room := &Room{Record: Record{InitialReputation: newInitialReputation(), UpgradeRulesFromSeq: newUpgradeRuleEpoch(), Exercise: id, Version: game.RulesVersion, ContentHash: game.ContentHash(), Code: strings.ToUpper(randomToken(4)), Capacity: 2, Seed: 20261007, Started: true, Seats: []Seat{{"你的动物园", hash(token)}, {"对手（预设）", hash(opponentToken)}}, Events: []game.Event{}, Requests: map[string]int{}}, State: st, subscribers: map[chan struct{}]bool{}}
	room.TurnClock = nextTurnClock(nil, nil, st, game.Command{}, time.Now().UnixMilli())
	if err = s.save(room); err != nil {
		sendError(w, 500, err)
		return
	}
	s.Lock()
	s.rooms[room.Code] = room
	s.Unlock()
	send(w, 201, map[string]any{"token": token, "localTokens": []string{token, opponentToken}, "room": envelope(room, 0)})
}
