package game

import (
	"encoding/json"
	"testing"
)

func TestUnknownOpponentCardPreventsSupportWithoutMutation(t *testing.T) {
	s := supportScene(t)
	s.Ruleset = "marine"
	s.Players[1].Played = []string{"unknown-card"}
	before, _ := json.Marshal(s)
	_, err := Apply(s, Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}})
	if err == nil {
		t.Fatal("support omitted an unimplemented opponent sponsor")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("rejected support changed the project, workers, or resources")
	}
}
