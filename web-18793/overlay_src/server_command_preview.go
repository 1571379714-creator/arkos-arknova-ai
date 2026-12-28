package server

import (
	"arknova.training/internal/game"
	"errors"
	"net/http"
)

type CommandPreview struct {
	Seq                  int    `json:"seq"`
	RequiresConfirmation bool   `json:"requiresConfirmation"`
	Reason               string `json:"reason,omitempty"`
}

// Preview only returns the undo boundary. Never return the simulated state,
// cards, log, random results or a cached alternative branch to the client.
func (s *Server) commandPreview(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Expected int          `json:"expected"`
		Command  game.Command `json:"command"`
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
	who := auth(r, room)
	if who < 0 {
		sendError(w, 401, errors.New("未登录此席位"))
		return
	}
	if room.State == nil {
		sendError(w, 409, errors.New("房间尚未开始"))
		return
	}
	if in.Expected != len(room.Events) {
		sendError(w, 409, errors.New("局面已更新，请按最新局面重新操作"))
		return
	}
	in.Command.Player = who
	if normalizedRoomEngine(room.Engine) == "python" {
		if room.pyWorker == nil {
			room.pyWorker = s.pyWorker
		}
		if room.pyWorker == nil {
			sendError(w, 500, errors.New("Python worker 未初始化"))
			return
		}
		if err := room.ensurePyRoomLocked(room.pyWorker); err != nil {
			sendError(w, 500, err)
			return
		}
		genBefore := room.pyWorker.Gen()
		reqConf, reason, err := room.pyWorker.PreviewCommand(room.Code, who, in.Command)
		if shouldAutoRebuildAndRetry(room.pyWorker, genBefore, err) {
			if rerr := room.ensurePyRoomLocked(room.pyWorker); rerr == nil {
				reqConf, reason, err = room.pyWorker.PreviewCommand(room.Code, who, in.Command)
			}
		}
		if err != nil {
			sendError(w, 422, err)
			return
		}
		send(w, 200, CommandPreview{Seq: len(room.Events), RequiresConfirmation: reqConf, Reason: reason})
		return
	}
	result := CommandPreview{Seq: len(room.Events)}
	if in.Command.Kind == "undo" || in.Command.Kind == "confirmTurn" {
		send(w, 200, result)
		return
	}
	next, err := game.Apply(room.State, in.Command)
	if err != nil {
		sendError(w, 422, err)
		return
	}
	result.Reason = confirmationBoundary(room.State, next, in.Command)
	result.RequiresConfirmation = result.Reason != ""
	send(w, 200, result)
}

func confirmationBoundary(before, after *game.State, c game.Command) string {
	if c.Kind == "undo" || c.Kind == "confirmTurn" || before.Phase != "playing" {
		return ""
	}
	if game.InformationBoundary(before, after) != "" {
		return "此操作会揭示新的卡牌或信息，之后无法撤回到这一步之前。"
	}
	// Break choices and simultaneous objective choices already have their own
	// confirmation controls; do not warn just because they are in that phase.
	if before.InBreak {
		return ""
	}
	for _, q := range before.Pending {
		if q.Kind == "objective" {
			return ""
		}
	}
	if game.RollbackBoundary(before, after, c) != "" {
		return "此操作会结束当前可撤回阶段或交由其他玩家处理，之后无法撤回到这一步之前。"
	}
	return ""
}
