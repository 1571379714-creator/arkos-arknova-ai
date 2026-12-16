package server

import (
	"fmt"
	"time"

	"arknova.training/internal/game"
)

// TurnClock is transport metadata, separate from the deterministic rules state.
// Millisecond timestamps survive a browser refresh and a server restart.
type TurnClock struct {
	Key       string `json:"key"`
	Player    int    `json:"player"`
	StartedAt int64  `json:"startedAt"`
	StoppedAt int64  `json:"stoppedAt,omitempty"`
	ServerNow int64  `json:"serverNow,omitempty"`
}

func nextTurnClock(clock *TurnClock, before, after *game.State, command game.Command, now int64) *TurnClock {
	if after == nil {
		return nil
	}
	playing := after.Phase == "playing" && !after.InBreak
	// Turn increments when the action closes, before the user confirms the turn.
	// A root undo may decrement it again; neither starts another turn.
	handedOff := before != nil && command.Kind != "undo" && (before.Active != after.Active ||
		before.Phase != "playing" && playing || before.InBreak && playing ||
		playing && !after.AwaitingConfirmation && (before.Turn != after.Turn || before.AwaitingConfirmation))
	if playing && (clock == nil || handedOff) {
		return &TurnClock{Key: fmt.Sprintf("%d:%d:%d", after.Active, after.Turn, now), Player: after.Active, StartedAt: now}
	}
	if clock == nil {
		return nil
	}
	next := *clock
	next.ServerNow = 0
	if !playing && next.StoppedAt == 0 {
		next.StoppedAt = now
	}
	return &next
}

func (room *Room) clockView() *TurnClock {
	if room.State == nil {
		return nil
	}
	now := time.Now().UnixMilli()
	// Existing saves without transport metadata start timing when first opened.
	if room.TurnClock == nil {
		room.TurnClock = nextTurnClock(nil, nil, room.State, game.Command{}, now)
	}
	if room.TurnClock == nil {
		return nil
	}
	clock := *room.TurnClock
	clock.ServerNow = now
	return &clock
}
