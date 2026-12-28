package game

import (
	"bytes"
	"encoding/json"
	"reflect"
	"testing"
)

func TestAIStrengthVectorsAndRemoval(t *testing.T) {
	s := mapped(t, "12")
	p := &s.Players[0]
	want := [][]int{{1, 2, 3, 4, 5}, {2, 2, 3, 4, 5}, {3, 3, 3, 4, 5}, {3, 3, 3, 5, 5}, {3, 3, 3, 6, 6}}
	for n := 0; n <= 4; n++ {
		if got := actionStrengths(p); !reflect.DeepEqual(got, want[n]) {
			t.Fatalf("%d: %v", n, got)
		}
		switch n {
		case 0:
			p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{0, 5}}}}
		case 1:
			p.Universities = []string{"hand", "science"}
		case 2:
			p.Workers = 3
		case 3:
			p.Enclosures = append(p.Enclosures, Enclosure{ID: 2, Kind: "enclosure", Cells: []Hex{{8, -4}}})
		}
	}
	if len(p.Actions) != 5 {
		t.Fatal("AI added a sixth action slot")
	}
	for i, a := range p.Actions {
		n, _ := action(p, a.Kind)
		if n != want[4][i] {
			t.Fatal("action did not use AI strength")
		}
	}
	p.Enclosures = p.Enclosures[1:]
	if !reflect.DeepEqual(actionStrengths(p), want[3]) {
		t.Fatal("demolition did not return rightmost marker")
	}
	if !reflect.DeepEqual(actionStrengths(&Clone(s).Players[0]), want[3]) {
		t.Fatal("clone lost derived strength")
	}
}

func TestAICoverDoesNotIncreaseCurrentBuildBudget(t *testing.T) {
	s := mapped(t, "12")
	p := &s.Players[0]
	p.Actions = []ActionCard{{Kind: "build"}, {Kind: "cards"}, {Kind: "animals"}, {Kind: "sponsors"}, {Kind: "association"}}
	n, err := Apply(s, Command{Kind: "action", Player: 0, Action: "build"})
	if err != nil {
		t.Fatal(err)
	}
	n, err = Apply(n, Command{Kind: "choice", Player: 0, Buildings: []Building{{Kind: "enclosure", Cells: []Hex{{0, 5}}}}})
	if err != nil {
		t.Fatal(err)
	}
	if n.Players[0].Money != p.Money-2 || actionStrengths(&n.Players[0])[0] != 2 || n.Turn != 1 {
		t.Fatalf("coverage changed cost/failed to end locked strength-1 action: %+v", n.Players[0])
	}
}

func TestPairedDevelopmentRequiresBothSidesAndOnlyOnce(t *testing.T) {
	for _, id := range []string{"11", "12", "T1"} {
		s := mapped(t, id)
		p := &s.Players[0]
		p.Universities = []string{"hand", "science"}
		if err := s.developmentReward(p, "university"); err != nil {
			t.Fatal(err)
		}
		if len(s.Pending) != 0 {
			t.Fatalf("%s rewarded universities alone", id)
		}
		p.Partners = []string{"asia"}
		if err := s.developmentReward(p, "partner"); err != nil {
			t.Fatal(err)
		}
		if len(s.Pending) != 1 || s.Pending[0].Kind != "upgrade" {
			t.Fatalf("%s missing first pair", id)
		}
		s.Pending = nil
		p.Partners = append(p.Partners, "africa")
		p.Workers = 3
		p.Available = 2
		p.AssociationWorkers = map[string]int{"partner": 1}
		if err := s.developmentReward(p, "partner"); err != nil {
			t.Fatal(err)
		}
		kind := "upgrade"
		if id == "11" {
			kind = "returnWorker"
		}
		if len(s.Pending) != 1 || s.Pending[0].Kind != kind {
			t.Fatalf("%s wrong second pair: %+v", id, s.Pending)
		}
		s.Pending = nil
		if err := s.developmentReward(p, "partner"); err != nil {
			t.Fatal(err)
		}
		if len(s.Pending) != 0 || len(p.DevelopmentClaims) != 2 {
			t.Fatalf("%s repeated paired reward", id)
		}
	}
}

func TestReserveSlotsRewardOnceAndAtCorrectHire(t *testing.T) {
	s := mapped(t, "T1")
	p := &s.Players[0]
	for i, wantRep := range []int{InitialReputation + 1, InitialReputation + 2, InitialReputation + 2} {
		if err := s.gain(p, "worker", 1); err != nil {
			t.Fatal(err)
		}
		if p.Workers != i+2 || p.Reputation != wantRep {
			t.Fatal("wrong reserve reward")
		}
	}
	if p.Conservation != 1 {
		t.Fatal("last worker reward counted twice")
	}
	if err := s.gain(p, "worker", 1); err != nil {
		t.Fatal(err)
	}
	if p.Conservation != 1 || p.Reputation != InitialReputation+2 {
		t.Fatal("reward repeated without a new worker")
	}
	s = mapped(t, "11")
	p = &s.Players[0]
	s.gain(p, "worker", 1)
	if len(s.Pending) != 0 {
		t.Fatal("first reserve worker upgraded")
	}
	s.gain(p, "worker", 1)
	if len(s.Pending) != 1 || s.Pending[0].Kind != "upgrade" {
		t.Fatal("second reserve worker did not upgrade")
	}
}

func TestExtraShiftTracksRemainingWorkersInsteadOfTaskCount(t *testing.T) {
	s := mapped(t, "11")
	p := &s.Players[0]
	p.Workers = 4
	p.Available = 4
	commitWorkers(p, "reputation", 1)
	commitWorkers(p, "reputation", 2)
	if err := returnWorker(p, "reputation"); err != nil {
		t.Fatal(err)
	}
	if p.Available != 2 || workerCost(p, "reputation") != 0 {
		t.Fatal("a task with two own workers remaining must be unavailable")
	}
	if err := s.association(p, Command{Tasks: []Task{{Kind: "reputation"}}}, 2, false); err == nil {
		t.Fatal("third performance with two workers remaining was accepted")
	}
	if err := returnWorker(p, "reputation"); err != nil {
		t.Fatal(err)
	}
	if workerCost(p, "reputation") != 2 {
		t.Fatal("one remaining worker must allow dispatching two")
	}
	if err := s.association(p, Command{Tasks: []Task{{Kind: "reputation"}}}, 2, false); err != nil {
		t.Fatal(err)
	}
	if workersOnTask(p, "reputation") != 3 || p.Available != 1 {
		t.Fatal("incorrect worker positions")
	}
	for i := 0; i < 3; i++ {
		if err := returnWorker(p, "reputation"); err != nil {
			t.Fatal(err)
		}
	}
	if workerCost(p, "reputation") != 1 {
		t.Fatal("fully cleared task must cost one worker again")
	}
}

func TestCavesStoragePrivacyReturnAndIncome(t *testing.T) {
	s := mapped(t, "11")
	p := &s.Players[0]
	p.Hand = []string{"401", "417"}
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
	if err := s.executeEffect(RuntimeEffect{Op: "store_card"}); err != nil {
		t.Fatal(err)
	}
	beforeMoney := p.Money
	if _, err := s.mapInput(Command{Cards: []string{"401"}}, s.Resolution.Input); err != nil {
		t.Fatal(err)
	}
	if p.Money != beforeMoney || mapIncome(p) != 2 || len(p.Hand) != 1 {
		t.Fatal("storage incorrectly paid immediately or kept card in hand")
	}
	for _, viewer := range []int{1, -1} {
		v := s.Project(viewer)
		if len(v.Players[0].Stored) != 0 || v.Players[0].StoredCount != 1 {
			t.Fatal("storage privacy/count projection")
		}
		b, _ := json.Marshal(v.Players[0])
		if bytes.Contains(b, []byte("401")) {
			t.Fatal("stored identity leaked")
		}
	}
	s.Active = 1
	s.Pending = nil
	s.Resolution = nil
	n, err := Apply(s, Command{Kind: "returnStored", Player: 0, Cards: []string{"401"}})
	if err != nil {
		t.Fatal("must allow return on opponent turn", err)
	}
	if n.Active != 1 || n.Turn != s.Turn || len(n.Players[0].Stored) != 0 || len(n.Players[0].Hand) != 2 || mapIncome(&n.Players[0]) != 0 {
		t.Fatal("return used an action or retained income")
	}
	if len(s.Players[0].Stored) != 1 {
		t.Fatal("return mutated prior state")
	}
	if _, err = Apply(n, Command{Kind: "returnStored", Player: 0, Cards: []string{"401"}}); err == nil {
		t.Fatal("duplicate return")
	}
}

func TestTournamentBoostLocksPowerAndRejectsInvalidUsesAtomically(t *testing.T) {
	s := mapped(t, "T1")
	p := &s.Players[0]
	p.Hand = []string{"401", "417"}
	p.X = 5
	p.DiscardBoostUnlocked = true
	p.Actions = []ActionCard{{Kind: "animals"}, {Kind: "cards"}, {Kind: "build"}, {Kind: "sponsors"}, {Kind: "association"}}
	n, err := Apply(s, Command{Kind: "action", Player: 0, Action: "animals", Boost: 5, DiscardBoost: "417"})
	if err != nil {
		t.Fatal(err)
	}
	if n.Resolution.Power != 7 || n.Players[0].X != 0 || !n.Players[0].DiscardBoostUsed || contains(n.Players[0].Hand, "417") {
		t.Fatal("wrong combined boost")
	}
	if len(s.Players[0].Hand) != 2 || s.Players[0].DiscardBoostUsed {
		t.Fatal("mutated source")
	}
	for _, c := range []Command{
		{Kind: "action", Action: "animals", Mode: "x", DiscardBoost: "401"},
		{Kind: "action", Action: "animals", DiscardBoost: "999"},
		{Kind: "action", Action: "animals", Boost: 6, DiscardBoost: "401"},
	} {
		if _, err := Apply(s, c); err == nil {
			t.Fatal("invalid boost accepted", c)
		}
	}
	parent := Clone(n)
	parent.Pending = nil
	parent.Resolution = &Resolution{Player: 0, Action: "build", Phase: "after"}
	parent.input("extraAction", "测试同回合额外行动", 1, nil)
	if _, err = Apply(parent, Command{Kind: "choice", Player: 0, Action: "association", DiscardBoost: "401"}); err == nil {
		t.Fatal("second action reused turn boost")
	}
	p.DiscardBoostUnlocked = false
	if _, err = Apply(s, Command{Kind: "action", Action: "animals", DiscardBoost: "417"}); err == nil {
		t.Fatal("locked ability used")
	}
	s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "main"}
	d := mapFor(p)
	if err = s.queueMapEffects("方块", d.ProjectBonuses[0].Immediate); err != nil {
		t.Fatal(err)
	}
	for _, e := range s.Resolution.Groups[0] {
		if e.Op == "unlock_discard_boost" {
			if err = s.executeEffect(e); err != nil {
				t.Fatal(err)
			}
		}
	}
	if !p.DiscardBoostUnlocked {
		t.Fatal("project cube did not unlock permanent boost")
	}
}

func TestLagoonSetupAndSearchOrder(t *testing.T) {
	s, err := NewConfigured([]string{"甲", "乙"}, 77, GameOptions{Maps: []string{"14", "0"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Players[0].Hand) != 9 || s.Pending[0].Count != 5 || len(s.Players[1].Hand) != 8 || s.Pending[1].Count != 4 {
		t.Fatal("lagoon must discard four from nine")
	}
	s = mapped(t, "14")
	p := &s.Players[0]
	s.Ruleset = "marine"
	s.Deck = []string{"529", "417", "266", "401"}
	s.Discard = nil
	before := append([]string{}, s.Display...)
	if err = s.gain(p, "worker", 1); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(p.Hand, []string{"266"}) || !reflect.DeepEqual(s.Deck, []string{"401", "529", "417"}) || !reflect.DeepEqual(s.Display, before) {
		t.Fatal("lagoon reveal triggered waves or lost order")
	}
	p.Workers = 3
	s.Deck = []string{"202", "203"}
	if err = s.gain(p, "worker", 1); err != nil {
		t.Fatal(err)
	}
	if p.Conservation != 1 || len(p.Hand) != 2 || s.Deck[0] != "203" {
		t.Fatal("last worker duplicated person or missed conservation")
	}
}
