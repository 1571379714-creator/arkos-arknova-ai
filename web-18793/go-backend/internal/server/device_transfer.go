package server

import (
	"encoding/json"
	"errors"
	"net/http"
	"time"
)

// Tickets live only in memory. Restarting the service revokes outstanding links.
// Stored hashes never reveal either the ticket or the player's session token.
type deviceTicket struct {
	Hash, OwnerHash string
	Expires         time.Time
}

func (s *Server) createDeviceTransfer(w http.ResponseWriter, req *http.Request) {
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	defer r.Unlock()
	who := auth(req, r)
	if who < 0 {
		sendError(w, 403, errors.New("只有玩家本人可以转移设备"))
		return
	}
	if r.deviceTickets == nil {
		r.deviceTickets = map[int]deviceTicket{}
	}
	ticket := randomToken(32)
	expires := time.Now().Add(5 * time.Minute)
	r.deviceTickets[who] = deviceTicket{hash(ticket), r.Seats[who].Hash, expires}
	w.Header().Set("Cache-Control", "no-store")
	send(w, 200, map[string]any{"ticket": ticket, "expiresAt": expires.UnixMilli()})
}

func (s *Server) cancelDeviceTransfer(w http.ResponseWriter, req *http.Request) {
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	defer r.Unlock()
	who := auth(req, r)
	if who < 0 {
		sendError(w, 403, errors.New("只有玩家本人可以取消转移"))
		return
	}
	delete(r.deviceTickets, who)
	send(w, 200, map[string]bool{"ok": true})
}

func (s *Server) claimDeviceTransfer(w http.ResponseWriter, req *http.Request) {
	var in struct {
		Ticket string `json:"ticket"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, req.Body, 1024)).Decode(&in); err != nil || len(in.Ticket) != 64 {
		sendError(w, 400, errors.New("无效的换设备链接"))
		return
	}
	r, err := s.get(req)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	r.Lock()
	defer r.Unlock()
	who := -1
	for i, t := range r.deviceTickets {
		if t.Hash == hash(in.Ticket) && time.Now().Before(t.Expires) && i < len(r.Seats) && r.Seats[i].Hash == t.OwnerHash {
			who = i
			break
		}
	}
	if who < 0 {
		sendError(w, 403, errors.New("换设备链接已过期、已使用或已取消，请在原设备重新生成"))
		return
	}
	oldHash, oldHost := r.Seats[who].Hash, r.HostHash
	newToken := randomToken(32)
	r.Seats[who].Hash = hash(newToken)
	if oldHost == oldHash || oldHost == "" && who == 0 {
		r.HostHash = r.Seats[who].Hash
	}
	if err := s.save(r); err != nil {
		r.Seats[who].Hash, r.HostHash = oldHash, oldHost
		sendError(w, 500, err)
		return
	}
	delete(r.deviceTickets, who)
	notify(r) // Existing sockets recheck their token and close on revocation.
	w.Header().Set("Cache-Control", "no-store")
	send(w, 200, map[string]any{"token": newToken, "room": tokenEnvelope(r, newToken), "localTokens": []string{}})
}
