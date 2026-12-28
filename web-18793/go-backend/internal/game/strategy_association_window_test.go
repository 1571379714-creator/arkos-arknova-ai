package game

import "testing"

func TestStrategyRepeatAssociationWithoutWorkersFinishes(t *testing.T) {
	s := mapped(t, "0")
	p := &s.Players[0]
	setAction(p, "association", 5, true)
	p.Available = 0
	p.Multipliers = map[string]int{"association": 1}
	s.Resolution = &Resolution{Player: 0, Action: "repeat", Phase: "repeat", RepeatAction: "association", Power: 5, Upgraded: true, Remaining: 1}
	s.input("repeatAction", "association", 1, nil)
	legal := 0
	for _, c := range strategyCandidates(s, 0) {
		if c.Choice == "skip" {
			t.Fatal("skip opens another compulsory association execution")
		}
		if _, err := Apply(s, c); err == nil {
			legal++
			if c.Choice != "finish" {
				t.Fatalf("unexpected taskless repeat candidate: %+v", c)
			}
		}
	}
	if legal != 1 {
		t.Fatalf("want exactly one legal finish, got %d", legal)
	}
	a, err := StrategyAdvice(s, 0, 12)
	if err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, a.Recommendations[0].Command)
	if s.Resolution != nil || s.Players[0].TurnsTaken != 1 || s.Turn != 1 {
		t.Fatal("declining repeat must complete the existing turn exactly once")
	}
}

func TestStrategyRepeatAssociationRetainsConcreteTasks(t *testing.T) {
	s := mapped(t, "0")
	p := &s.Players[0]
	setAction(p, "association", 5, true)
	p.Multipliers = map[string]int{"association": 1}
	s.Resolution = &Resolution{Player: 0, Action: "repeat", Phase: "repeat", RepeatAction: "association", Power: 5, Upgraded: true, Remaining: 1}
	s.input("repeatAction", "association", 1, nil)
	requireStrategyCandidate(t, s, func(c Command) bool {
		return len(c.Tasks) == 1 && c.Tasks[0].Kind == "reputation"
	})
}

func TestStrategySponsorBeforeExchangeRetainsMandatoryPublicPayment(t *testing.T) {
	s := marineSponsorsScene(t, 1, 5, true)
	s.Players[0].Money, s.Players[0].Reputation = 5, 4
	s.Display = []string{"", "", "223"}
	s = applyOK(t, s, Command{Kind: "action", Action: "sponsors"})
	for _, c := range strategyCandidates(s, 0) {
		if c.Choice == "moneyToX" || c.Choice == "moneyToReputation" {
			t.Fatal("exchange spends the only money available for mandatory sponsor play")
		}
	}
	requireStrategyCandidate(t, s, func(c Command) bool { return c.Choice == "skip" })
	s.Players[0].Money = 10
	requireStrategyCandidate(t, s, func(c Command) bool { return c.Choice == "moneyToX" })
}
