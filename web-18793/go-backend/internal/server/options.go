package server

import (
	"arknova.training/internal/game"
	"errors"
	"net/http"
	"slices"
)

func (s *Server) setupPreview(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Players int              `json:"players"`
		Seed    uint64           `json:"seed"`
		Options game.GameOptions `json:"options"`
	}
	if !read(w, r, &in) {
		return
	}
	if in.Players < 1 || in.Players > 4 {
		sendError(w, 400, errors.New("玩家数必须为1–4"))
		return
	}
	names := make([]string, in.Players)
	st, err := game.NewConfigured(names, in.Seed, in.Options)
	if err != nil {
		sendError(w, 400, err)
		return
	}
	// Return only public map assignments. No starting hands, random deck state,
	// hidden objectives or room credentials are part of the preview contract.
	seats := []map[string]any{}
	for _, p := range st.Players {
		seats = append(seats, map[string]any{"seat": p.ID, "mapId": p.MapID, "enclosures": p.Enclosures})
	}
	send(w, 200, map[string]any{"options": st.Options, "seats": seats, "competitiveReady": game.CompetitiveReady()})
}

func (s *Server) configure(w http.ResponseWriter, r *http.Request) {
	var in struct {
		TimeoutSeconds *int             `json:"timeoutSeconds"`
		Expected       int              `json:"expected"`
		Options        game.GameOptions `json:"options"`
		Capacity       *int             `json:"capacity"`
		BotPreset      *string          `json:"botPreset,omitempty"`
	}
	if !read(w, r, &in) {
		return
	}
	room, err := s.get(r)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	room.Lock()
	defer room.Unlock()
	if !host(room, requestToken(r)) {
		sendError(w, 403, errors.New("只有房主可以修改规则和随机地图池"))
		return
	}
	if room.Started || in.Expected != room.ConfigRevision {
		sendError(w, 409, errors.New("房间已经开始或设置已更新，请刷新后再试"))
		return
	}
	capacity := room.Capacity
	if in.Capacity != nil {
		capacity = *in.Capacity
	}
	if capacity < 1 || capacity > 4 {
		sendError(w, 400, errors.New("人数须为 1–4"))
		return
	}
	for i := capacity; i < len(room.Seats); i++ {
		if room.Seats[i].Hash != "" {
			sendError(w, 409, errors.New("请先清空超出新人数的座位"))
			return
		}
	}
	o, err := game.NormalizeOptions(in.Options, capacity)
	if err != nil {
		sendError(w, 400, err)
		return
	}
	timeout := room.TimeoutSeconds
	if in.TimeoutSeconds != nil {
		timeout = *in.TimeoutSeconds
	}
	if !validTimeout(timeout) {
		sendError(w, 400, errors.New("操作超时须为0（关闭）或30–3600秒"))
		return
	}
	botPreset := room.BotPreset
	if in.BotPreset != nil {
		var presetErr error
		botPreset, presetErr = s.validateBotPreset(*in.BotPreset)
		if presetErr != nil {
			sendError(w, 400, presetErr)
			return
		}
	}
	oldTimeout := room.TimeoutSeconds
	oldBotPreset := room.BotPreset
	room.TimeoutSeconds = timeout
	room.BotPreset = botPreset
	old := room.Options
	oldCapacity, oldSeats := room.Capacity, slices.Clone(room.Seats)
	room.Options = o
	normalizeLobby(&room.Record)
	room.Capacity = capacity
	if len(room.Seats) > capacity {
		room.Seats = slices.Clone(room.Seats[:capacity])
	}
	normalizeLobby(&room.Record)
	room.ConfigRevision++
	if err = s.save(room); err != nil {
		room.TimeoutSeconds = oldTimeout
		room.BotPreset = oldBotPreset
		room.Options = old
		room.Capacity, room.Seats = oldCapacity, oldSeats
		room.ConfigRevision--
		sendError(w, 500, err)
		return
	}
	notify(room)
	send(w, 200, responseEnvelope(room, r))
}

func (s *Server) pickMap(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Expected int    `json:"expected"`
		Map      string `json:"map"`
	}
	if !read(w, r, &in) {
		return
	}
	room, err := s.get(r)
	if err != nil {
		sendError(w, 404, err)
		return
	}
	room.Lock()
	defer room.Unlock()
	you := auth(r, room)
	if you < 0 {
		sendError(w, 401, errors.New("未登录此席位"))
		return
	}
	if room.Started || in.Expected != room.ConfigRevision || room.Options.MapMode != "chosen" {
		sendError(w, 409, errors.New("当前不能自选地图，或设置已更新"))
		return
	}
	o := room.Options
	o.Maps = append([]string{}, o.Maps...)
	o.Maps[you] = in.Map
	o, err = game.NormalizeOptions(o, room.Capacity)
	if err != nil {
		sendError(w, 400, err)
		return
	}
	old := room.Options
	room.Options = o
	room.ConfigRevision++
	if err = s.save(room); err != nil {
		room.Options = old
		room.ConfigRevision--
		sendError(w, 500, err)
		return
	}
	notify(room)
	send(w, 200, envelope(room, you))
}
