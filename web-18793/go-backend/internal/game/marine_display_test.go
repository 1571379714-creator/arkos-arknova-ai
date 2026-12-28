package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestSharkAttackCountsPrintedSumThenRoundsOnceAndKeepsGaps(t *testing.T) {
	s := markedScene(t)
	p := &s.Players[0]
	p.Reputation = 2
	p.Appeal = 0
	s.Display = []string{"405", "529", "417", "201", "401", "101"}
	s.DisplayMarks = map[string]int{"529": 1}
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main"}
	deck := append([]string{}, s.Deck...)
	if err := s.executeEffect(RuntimeEffect{Op: "shark_attack", Source: "546", Amount: 2}); err != nil {
		t.Fatal(err)
	}
	for _, ids := range [][]string{{"405"}, {"405", "417"}, {"405", "405"}} {
		if _, err := Apply(s, Command{Kind: "choice", Player: 0, Cards: ids}); err == nil {
			t.Fatal("invalid shark selection", ids)
		}
	}
	if err := s.resolveEffectInput(Command{Cards: []string{"405", "529"}}); err != nil {
		t.Fatal(err)
	}
	if p.Appeal != 3 || s.Display[0] != "" || s.Display[1] != "" || !reflect.DeepEqual(deck, s.Deck) {
		t.Fatal("shark rounded each card or refilled before action end")
	}
	if !contains(s.Players[1].Hand, "529") || contains(s.Discard, "529") || s.Players[1].Money != 20 {
		t.Fatal("shark did not use marked discard replacement")
	}
	if len(s.Resolution.After) != 0 {
		t.Fatal("shark executed discarded Fennec clever")
	}
}

func TestSharkAttackHandlesFewerEligibleCardsAndMap14Binding(t *testing.T) {
	for _, count := range []int{0, 1} {
		s := markedScene(t)
		s.Display = []string{"201", "417", "405", "529", "401", "101"}
		if count == 1 {
			s.Display[0] = "531"
		}
		s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main"}
		if err := s.executeEffect(RuntimeEffect{Op: "shark_attack", Amount: 2}); err != nil {
			t.Fatal(err)
		}
		if count == 0 && s.Resolution.Input != nil {
			t.Fatal("no targets still prompted")
		}
		if count == 1 {
			if s.Resolution.Input.Count != 1 {
				t.Fatal("did not reduce to available animal")
			}
			if err := s.resolveEffectInput(Command{Cards: []string{"531"}}); err != nil {
				t.Fatal(err)
			}
		}
	}
	s := mapped(t, "14")
	s.Resolution = &Resolution{Player: 0, Action: "build", Phase: "main"}
	es, err := s.mapEffects("潟湖鲨鱼袭击", mapFor(&s.Players[0]).PlacementBonuses["shark_attack_1"].Effects, "")
	if err != nil || len(es) != 1 || es[0].Op != "shark_attack" || es[0].Amount != 1 {
		t.Fatal("wrong map14 shark program", es, err)
	}
}

func TestOriginal529MarkWaitsForNormalActionSlide(t *testing.T) {
	s, err := NewExercise("mark-reef", 77)
	if err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Cards: []string{"529"}, Allocation: map[int]int{2: 1}})
	if s.Players[0].Money != 54 || s.Players[0].Actions[1].Kind != "animals" || len(s.Resolution.After) != 1 {
		t.Fatal("529 did not pay before effects or mark was not deferred")
	}
	s = resolveGains(t, s)
	s = chooseEffect(t, s, "mark")
	if s.Players[0].Actions[0].Kind != "animals" || s.Resolution.Phase != "after" || s.Players[0].Appeal != 3 {
		t.Fatal("mark must follow printed rewards and action slide")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Slots: []int{5}})
	owner, exists := s.DisplayMarks["417"]
	if !exists || owner != 0 || s.Display[5] != "417" || s.Players[0].Hand != nil && len(s.Players[0].Hand) != 0 || s.Phase != "exerciseComplete" {
		t.Fatal("mark took the card or completed incorrectly")
	}
}

func TestReefTradeChargesOnceAndCannotFinanceAdmission(t *testing.T) {
	s, err := NewExercise("reef-trade", 77)
	if err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals"})
	s.Players[0].Money = 8
	admit := Command{Kind: "choice", Player: 0, Cards: []string{"531"}, Allocation: map[int]int{2: 1}}
	if _, err = Apply(s, admit); err == nil {
		t.Fatal("trade income financed the same admission")
	}
	s.Players[0].Money = 60
	s = applyOK(t, s, admit)
	s = chooseEffect(t, s, "trade")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "xForMoney"})
	s = resolveGains(t, s)
	if s.Players[0].Money != 56 || s.Players[0].X != 0 || s.Players[0].Appeal != 4 || s.Phase != "exerciseComplete" {
		t.Fatal("wrong trade result")
	}
	if _, err = Apply(s, Command{Kind: "choice", Player: 0, Choice: "xForMoney"}); err == nil {
		t.Fatal("reused completed trade")
	}
	for _, choice := range []string{"xForMoney", "moneyForX"} {
		s = effectState(t)
		s.Players[0].Money = 0
		s.Players[0].X = 0
		if err = s.executeEffect(RuntimeEffect{Source: "531", Op: "trade"}); err != nil {
			t.Fatal(err)
		}
		before, _ := json.Marshal(s)
		if _, err = Apply(s, Command{Kind: "choice", Player: 0, Choice: choice}); err == nil {
			t.Fatal("exchange without payment", choice)
		}
		after, _ := json.Marshal(s)
		if string(before) != string(after) {
			t.Fatal("failed trade mutated state")
		}
	}
}

func TestCutDownUsesEffectiveMapTwoCapacityAndRejectsOccupied(t *testing.T) {
	s := effectState(t)
	p := &s.Players[0]
	p.MapID = "2"
	x := specialFor(p)
	p.Enclosures = []Enclosure{{ID: 1, Kind: "enclosure", Cells: []Hex{{x.Cell[0] + 1, x.Cell[1]}}}, {ID: 2, Kind: "enclosure", Cells: []Hex{{0, 0}}, Animal: "401"}}
	p.Money = 20
	if err := s.executeEffect(RuntimeEffect{Source: "545", Op: "cut_down"}); err != nil {
		t.Fatal(err)
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Enclosures: []int{2}}); err == nil {
		t.Fatal("cut down occupied enclosure")
	}
	if err := s.resolveEffectInput(Command{Enclosures: []int{1}}); err != nil {
		t.Fatal(err)
	}
	if p.Money != 26 || len(p.Enclosures) != 1 || p.Enclosures[0].ID != 2 {
		t.Fatal("outdoor area was not included in refund", p.Money)
	}
}
