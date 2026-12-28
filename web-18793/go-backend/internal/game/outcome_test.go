package game

import (
	"reflect"
	"testing"
)

func TestTerminalRewardsTieProjectsAndIncomplete(t *testing.T) {
	s := &State{Phase: "ended", Players: []Player{{Score: 120, Supports: []ProjectSupport{{ID: "101"}}}, {Score: 120}}}
	r, e := s.TerminalRewards()
	if e != nil || !reflect.DeepEqual(r, []int{1, -1}) {
		t.Fatal(r, e)
	}
	s.Players[1].Supports = []ProjectSupport{{ID: "102"}}
	r, e = s.TerminalRewards()
	if e != nil || !reflect.DeepEqual(r, []int{0, 0}) {
		t.Fatal(r, e)
	}
	s.Players[1].Score = 121
	r, e = s.TerminalRewards()
	if e != nil || !reflect.DeepEqual(r, []int{-1, 1}) {
		t.Fatal(r, e)
	}
	s.Phase = "scoring"
	if _, e = s.TerminalRewards(); e == nil {
		t.Fatal("unfinished scoring cannot yield terminal labels")
	}
}
