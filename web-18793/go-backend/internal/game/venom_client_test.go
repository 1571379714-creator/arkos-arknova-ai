package game

import (
	"encoding/json"
	"os"
	"testing"
)

// The UI consumes real Apply projections. The mandatory server restart is
// explicitly a transport expectation, not falsely represented as game.Apply.
func TestVenomClientTrace(t *testing.T) {
	path := os.Getenv("ARKNOVA_VENOM_TRACE")
	if path == "" {
		t.Skip("opt-in browser validation trace")
	}
	s := sponsorScene(t)
	s.Exercise = ""
	s.Options.Peaceful = false
	s.Players[0].Money = 1
	s.Players[0].X = 0
	for i := range s.Players[0].Actions {
		if s.Players[0].Actions[i].Kind == "build" {
			s.Players[0].Actions[i].Venom = true
		}
	}
	s.Players[1].Actions[0].Venom = true
	start := Clone(s)
	states := []View{s.Project(0)}
	commands := []Command{}
	origins := []string{}
	record := func(c Command) {
		t.Helper()
		s = applyOK(t, s, c)
		commands = append(commands, c)
		origins = append(origins, "real_game_Apply")
		states = append(states, s.Project(0))
	}
	record(Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "x", ConfirmTurn: true})
	if !s.AwaitingConfirmation {
		t.Fatal("missing ordinary turn confirmation")
	}
	record(Command{Kind: "confirmTurn", Player: 0})
	if s.Resolution == nil || s.Resolution.Input == nil || s.Resolution.Input.Kind != "venomRepair" || s.Active != 0 || s.Players[0].Money != 1 {
		t.Fatal("real Apply did not stop at mandatory insolvency repair")
	}
	repairIndex := len(states) - 1
	commands = append(commands, Command{Kind: "undo", Player: 0, Mode: "venom-restart"})
	origins = append(origins, "expected_server_route_command_not_Apply; whole-turn server restoration separately tested in internal/server/venom_repair_test.go")
	s = Clone(start)
	states = append(states, s.Project(0))
	record(Command{Kind: "action", Player: 0, Action: "build", Mode: "x", ConfirmTurn: true})
	record(Command{Kind: "confirmTurn", Player: 0})
	if s.Active != 1 || s.Players[0].Money != 1 {
		t.Fatal("revised real Apply turn failed to clear own venom and continue")
	}
	data := map[string]any{
		"method": "Real game.Apply projected states before and after every game command; restart transition is explicitly a router expectation verified separately by real server Room.undo test. No exercise or user save created.",
		"states": states, "commands": commands, "commandOrigins": origins, "repairIndex": repairIndex,
	}
	b, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
}
