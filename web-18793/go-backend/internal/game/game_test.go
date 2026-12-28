package game

import (
	"encoding/json"
	"fmt"
	"testing"
)

func ready(t *testing.T, n int, seed uint64) *State {
	t.Helper()
	names := []string{}
	for i := 0; i < n; i++ {
		names = append(names, fmt.Sprintf("玩家%d", i+1))
	}
	s := New(names, seed)
	// Legacy transport/geometry fixtures use the explicitly synthetic board.
	// Configured production games always receive an original map identifier.
	for i := range s.Players {
		s.Players[i].MapID = ""
	}
	for len(s.Pending) > 0 {
		p := s.Pending[0].Player
		next, e := Apply(s, Command{Kind: "choice", Player: p, Cards: append([]string{}, s.Players[p].Hand[:4]...)})
		if e != nil {
			t.Fatal(e)
		}
		s = next
	}
	return s
}
func setAction(p *Player, kind string, power int, up bool) {
	a := []ActionCard{}
	for _, k := range ActionKinds {
		if k != kind {
			a = append(a, ActionCard{Kind: k})
		}
	}
	p.Actions = append(a[:power-1], append([]ActionCard{{Kind: kind, Upgraded: up}}, a[power-1:]...)...)
}
func TestCardsTables(t *testing.T) {
	for _, up := range []bool{false, true} {
		for power := 1; power <= 5; power++ {
			s := ready(t, 2, 88)
			p := &s.Players[0]
			p.Hand = []string{}
			setAction(p, "cards", power, up)
			before := len(s.Deck)
			next, e := Apply(s, Command{Kind: "action", Player: 0, Action: "cards"})
			if e != nil {
				t.Fatal(e)
			}
			for next.Resolution != nil && next.Resolution.Input != nil && next.Resolution.Input.Kind == "cardsDraw" {
				next = applyOK(t, next, Command{Kind: "choice", Player: 0, Choice: "deck"})
			}
			draw := []int{0, 1, 1, 2, 2, 3}[power]
			discard := []int{0, 1, 0, 1, 0, 1}[power]
			if up {
				draw = []int{0, 1, 2, 2, 3, 4}[power]
				discard = []int{0, 0, 1, 0, 1, 1}[power]
			}
			if before-len(next.Deck) != draw || len(next.Players[0].Hand) != draw {
				t.Fatalf("up=%v power=%d draw mismatch", up, power)
			}
			if discard > 0 && (len(next.Pending) != 1 || next.Pending[0].Count != discard) {
				t.Fatal("discard missing")
			}
			if next.Break != 2 {
				t.Fatal("cards must advance break by 2")
			}
		}
	}
}
func TestIllegalCommandsAreAtomic(t *testing.T) {
	s := ready(t, 2, 55)
	setAction(&s.Players[0], "build", 5, false)
	before, _ := json.Marshal(s)
	bad := []Command{{Kind: "action", Player: 1, Action: "build", Cells: []Hex{{0, 0}}}, {Kind: "action", Player: 0, Action: "build", Cells: []Hex{{2, 1}}}, {Kind: "action", Player: 0, Action: "build", Cells: []Hex{{0, 0}, {4, 4}}}, {Kind: "action", Player: 0, Action: "build", Boost: -1, Cells: []Hex{{0, 0}}}, {Kind: "action", Player: 0, Action: "build", Cells: []Hex{{0, 0}, {0, 0}}}}
	for _, c := range bad {
		if _, e := Apply(s, c); e == nil {
			t.Fatalf("accepted bad command %+v", c)
		}
		after, _ := json.Marshal(s)
		if string(before) != string(after) {
			t.Fatal("rejected action mutated state")
		}
	}
}
func TestMapTransformAndAdjacency(t *testing.T) {
	for _, shape := range Shapes() {
		for r := 0; r < 6; r++ {
			for _, f := range []bool{false, true} {
				out := Transform(shape, r, f, Hex{3, 3})
				if !connected(out) || !validShape(out) {
					t.Fatalf("transform broke shape %+v", out)
				}
			}
		}
	}
	if neighborCount([]Hex{{2, 0}, {3, 0}}, "water") != 2 {
		t.Fatal("water must count distinct cells")
	}
	p := Player{}
	if ValidateBuild(&p, []Hex{{3, 3}}, false) == nil {
		t.Fatal("first build must touch border")
	}
	p.Enclosures = []Enclosure{{Cells: []Hex{{0, 0}}}}
	if ValidateBuild(&p, []Hex{{4, 5}}, false) == nil {
		t.Fatal("disconnected later build accepted")
	}
}
func TestPrivacy(t *testing.T) {
	s := ready(t, 2, 77)
	s.Players[0].Hand = []string{"406"}
	s.Players[1].Hand = []string{"407"}
	v := s.Project(0)
	if len(v.Players[1].Hand) != 0 || len(v.Players[1].Objectives) != 0 || v.Players[1].HandCount != 1 {
		t.Fatal("opponent secret leaked")
	}
	b, _ := json.Marshal(v)
	var m map[string]any
	_ = json.Unmarshal(b, &m)
	for _, key := range []string{"seed", "deck", "discard"} {
		if _, ok := m[key]; ok {
			t.Fatalf("private %s leaked", key)
		}
	}
}
func TestTerminalTrackAndLastTurn(t *testing.T) {
	for c, target := range map[int]int{0: 114, 1: 112, 10: 94, 16: 76, 18: 70, 20: 64} {
		if ConservationThreshold(c) != target {
			t.Fatalf("target %d", c)
		}
	}
	s := ready(t, 2, 11)
	s.Players[0].Appeal = 76
	s.Players[0].Conservation = 16
	s, e := Apply(s, Command{Kind: "action", Player: 0, Action: "build", Mode: "x"})
	if e != nil {
		t.Fatal(e)
	}
	if !s.FinalTriggered || s.Active != 1 || s.Phase == "ended" {
		t.Fatal("opponent did not receive final turn")
	}
	s, e = Apply(s, Command{Kind: "action", Player: 1, Action: "build", Mode: "x"})
	if e == nil {
		s = finishObjectiveChoices(t, s)
	}
	if e != nil || s.Phase != "ended" {
		t.Fatal("final turn failed")
	}
}
func finishObjectiveChoices(t *testing.T, s *State) *State {
	t.Helper()
	for s.Phase == "scoring" && len(s.Pending) > 0 {
		q := s.Pending[0]
		if q.Kind != "objective" {
			t.Fatal("unexpected scoring choice", q)
		}
		next, err := Apply(s, Command{Kind: "choice", Player: q.Player, Choice: s.Players[q.Player].Objectives[0]})
		if err != nil {
			t.Fatal(err)
		}
		s = next
	}
	return s
}
func TestWorkersAndDonationRollback(t *testing.T) {
	s := ready(t, 2, 3)
	p := &s.Players[0]
	p.Workers = 4
	p.Available = 4
	p.Used["reputation"] = 1
	p.Money = 1
	setAction(p, "association", 5, true)
	cmd := Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "reputation"}}, Donate: true}
	if _, e := Apply(s, cmd); e == nil {
		t.Fatal("unaffordable donation accepted")
	}
	if p.Available != 4 || p.Reputation != InitialReputation {
		t.Fatal("partial task committed")
	}
	cmd.Donate = false
	next, e := Apply(s, cmd)
	if e != nil {
		t.Fatal(e)
	}
	if next.Players[0].Available != 2 {
		t.Fatal("repeat task requires two additional workers")
	}
}
func TestSprintAndHunterChoices(t *testing.T) {
	s := ready(t, 2, 8)
	p := &s.Players[0]
	s.Pending = []Choice{{0, "sprint", 2, "test"}}
	before := len(p.Hand)
	next, e := Apply(s, Command{Kind: "choice", Player: 0, Choice: "resolve"})
	if e != nil {
		t.Fatal(e)
	}
	if len(next.Players[0].Hand) != before+2 || len(next.Pending) != 0 {
		t.Fatal("sprint draws without discarding")
	}
	s.Pending = []Choice{{0, "hunter", 2, "test"}}
	s.Deck = []string{"486", "201"}
	next, e = Apply(s, Command{Kind: "choice", Player: 0, Choice: "resolve"})
	if e != nil || next.Pending[0].Kind != "huntPick" {
		t.Fatal("hunter did not reveal")
	}
	if _, e = Apply(next, Command{Kind: "choice", Player: 0, Cards: []string{"201"}}); e == nil {
		t.Fatal("hunter kept sponsor")
	}
	next, e = Apply(next, Command{Kind: "choice", Player: 0, Cards: []string{"486"}})
	if e != nil || len(next.Revealed) != 0 || !contains(next.Players[0].Hand, "486") {
		t.Fatal("hunter resolution failed")
	}
}
