package server

import (
	"arknova.training/internal/game"
	"errors"
	"net/http"
	"slices"
	"strings"
)

type SeatView struct {
	Index int    `json:"index"`
	Name  string `json:"name"`
	Kind  string `json:"kind"`
	IsYou bool   `json:"isYou"`
}

type SpectatorView struct {
	Name  string `json:"name"`
	IsYou bool   `json:"isYou"`
}

func requestToken(r *http.Request) string {
	return strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
}

// Legacy records identified the host by seat zero. Migrate that identity before
// anyone can stand up, so an empty seat or replacement never inherits authority.
func normalizeLobby(r *Record) {
	if r.HostHash == "" && len(r.Seats) > 0 {
		r.HostHash = r.Seats[0].Hash
	}
	for len(r.Seats) < r.Capacity {
		r.Seats = append(r.Seats, Seat{})
	}
}

func host(room *Room, token string) bool {
	if token == "" {
		return false
	}
	h := room.HostHash
	if h == "" && len(room.Seats) > 0 {
		h = room.Seats[0].Hash
	}
	return h != "" && h == hash(token)
}

func spectator(room *Room, token string) int {
	if token == "" {
		return -1
	}
	h := hash(token)
	for i, p := range room.Spectators {
		if p.Hash == h {
			return i
		}
	}
	return -1
}

func registered(room *Room, token string) bool {
	return seat(room, token) >= 0 || spectator(room, token) >= 0
}

func emptySeat(room *Room) int {
	for i := 0; i < room.Capacity; i++ {
		if i >= len(room.Seats) || room.Seats[i].Hash == "" {
			return i
		}
	}
	return -1
}

func decorateEnvelope(room *Room, e *Envelope, token string) {
	e.Role = "spectator"
	if e.You >= 0 {
		e.Role = "player"
	}
	e.IsHost = host(room, token)
	// Preserve the historical helper's seated-host result for fixture callers.
	if token == "" && e.You >= 0 && e.You < len(room.Seats) {
		h := room.HostHash
		if h == "" && len(room.Seats) > 0 {
			h = room.Seats[0].Hash
		}
		e.IsHost = h != "" && room.Seats[e.You].Hash == h
	}
	e.Names = []string{}
	e.Seats = []SeatView{}
	e.Spectators = []SpectatorView{}
	for i := 0; i < room.Capacity; i++ {
		p := Seat{}
		if i < len(room.Seats) {
			p = room.Seats[i]
		}
		kind := "empty"
		if p.Hash != "" {
			kind = "human"
		}
		if slices.Contains(room.BotSeats, i) {
			kind = "bot"
		}
		e.Names = append(e.Names, p.Name)
		e.Seats = append(e.Seats, SeatView{Index: i, Name: p.Name, Kind: kind, IsYou: e.You == i})
	}
	for i, p := range room.Spectators {
		e.Spectators = append(e.Spectators, SpectatorView{Name: p.Name, IsYou: spectator(room, token) == i})
	}
}

func tokenEnvelope(room *Room, token string) Envelope {
	e := envelope(room, seat(room, token))
	decorateEnvelope(room, &e, token)
	return e
}

func responseEnvelope(room *Room, r *http.Request) Envelope {
	return tokenEnvelope(room, requestToken(r))
}

func roomProjection(state *game.State, you int) game.View {
	v := state.Project(you)
	v.CardConditions = state.CardHoverConditions(v)
	// The engine's end-of-match player view reveals all hands. Spectator
	// credentials remain public-only even once the score has been settled.
	if you < 0 {
		for i := range v.Players {
			v.Players[i].Hand = []string{}
			v.Players[i].Objectives = []string{}
			v.Players[i].Pouch = nil
			v.Players[i].Tucked = nil
			v.Players[i].Stored = nil
		}
	}
	return v
}

func validRole(role string) bool { return role == "" || role == "player" || role == "spectator" }

func (s *Server) changeSeat(w http.ResponseWriter, req *http.Request) {
	var in struct {
		Expected int  `json:"expected"`
		Seat     *int `json:"seat"`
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
	token := requestToken(req)
	if !registered(r, token) {
		sendError(w, 401, errors.New("请先加入此房间"))
		return
	}
	if r.Started || in.Expected != r.ConfigRevision {
		sendError(w, 409, errors.New("对局已开始或座位已更新，请刷新后再试"))
		return
	}
	normalizeLobby(&r.Record)
	current, watching := seat(r, token), spectator(r, token)
	if in.Seat != nil && (*in.Seat < 0 || *in.Seat >= r.Capacity) {
		sendError(w, 400, errors.New("座位无效"))
		return
	}
	if in.Seat != nil && *in.Seat != current && r.Seats[*in.Seat].Hash != "" {
		sendError(w, 409, errors.New("这个座位已有玩家"))
		return
	}
	if in.Seat == nil && current < 0 || in.Seat != nil && *in.Seat == current {
		send(w, 200, responseEnvelope(r, req))
		return
	}
	oldSeats, oldSpectators := slices.Clone(r.Seats), slices.Clone(r.Spectators)
	member := Seat{}
	if current >= 0 {
		member = r.Seats[current]
		r.Seats[current] = Seat{}
	}
	if watching >= 0 {
		member = r.Spectators[watching]
		r.Spectators = slices.Delete(slices.Clone(r.Spectators), watching, watching+1)
	}
	if in.Seat == nil {
		r.Spectators = append(r.Spectators, member)
	} else {
		r.Seats[*in.Seat] = member
	}
	r.ConfigRevision++
	if err = s.save(r); err != nil {
		r.Seats, r.Spectators = oldSeats, oldSpectators
		r.ConfigRevision--
		sendError(w, 500, err)
		return
	}
	notify(r)
	send(w, 200, responseEnvelope(r, req))
}
