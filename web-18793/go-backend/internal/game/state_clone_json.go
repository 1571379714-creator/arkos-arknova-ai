//go:build !fastclone

package game

import "encoding/json"

func Clone(s *State) *State {
	b, _ := json.Marshal(s)
	var c State
	_ = json.Unmarshal(b, &c)
	return &c
}
