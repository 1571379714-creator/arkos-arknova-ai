package server

import "arknova.training/internal/game"

// Context advice is optional; ordinary legacy-only servers retain their prior path.
type BotContext struct {
	Code     string
	State    *game.State
	History  []*game.State
	Events   []game.Event
	Recovery bool
}
type ContextBotAdvisor func(BotContext, int, int) (game.Advice, error)

func (s *Server) SetContextBotAdvisor(f ContextBotAdvisor) { s.contextBotAdvice = f }
func (s *Server) ResumeBotRooms() {
	for _, r := range s.rooms {
		r.Lock()
		s.scheduleBotLocked(r)
		r.Unlock()
	}
}

// Read-only fixture loader for isolated policy/restore verification.
func ReadBotContext(rec Record) (BotContext, error) {
	h, e := rebuildHistory(rec, len(rec.Events))
	if e != nil {
		return BotContext{}, e
	}
	return BotContext{Code: rec.Code, State: h[len(h)-1], History: h, Events: rec.Events}, nil
}
