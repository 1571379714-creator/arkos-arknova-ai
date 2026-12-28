package game

import "testing"

func assertOwnTurns(t *testing.T, s *State, want ...int) {
	t.Helper()
	for player, count := range want {
		if s.Players[player].TurnsTaken != count {
			t.Fatalf("player %d has %d completed turns, want %d (global turn %d)", player, s.Players[player].TurnsTaken, count, s.Turn)
		}
	}
}

func TestStrategyTurnsTakenOrdinaryActionCountsItsOwner(t *testing.T) {
	s := mapped(t, "0")
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "build", Mode: "x"})
	assertOwnTurns(t, s, 1, 0)
	s = applyOK(t, s, Command{Kind: "action", Player: 1, Action: "build", Mode: "x"})
	assertOwnTurns(t, s, 1, 1)
	if s.Turn != 2 {
		t.Fatal("ordinary actions should complete two global turns")
	}
}

func TestStrategyTurnsTakenPreActionBonusConsumesNoTurn(t *testing.T) {
	s := sponsorScene(t)
	s.Players[0].BonusTiles = []string{"marketing"}
	s = applyOK(t, s, Command{Kind: "useBonus", Choice: "marketing"})
	assertOwnTurns(t, s, 0, 0)
	s = applyOK(t, s, Command{Kind: "choice", Choice: "skip"})
	assertOwnTurns(t, s, 0, 0)
	if s.Turn != 0 || s.Resolution != nil {
		t.Fatal("independent bonus should finish without consuming a turn")
	}
	s = applyOK(t, s, Command{Kind: "action", Action: "build", Mode: "x"})
	assertOwnTurns(t, s, 1, 0)
}

func TestStrategyTurnsTakenTrackInterruptionWaitsForOuterAction(t *testing.T) {
	s := reputationScene(t, 10)
	s.Resolution = nil
	s.Players[0].Conservation = 4
	setAction(&s.Players[0], "association", 2, true)
	for i := range s.Players[0].Actions {
		if s.Players[0].Actions[i].Kind == "cards" {
			s.Players[0].Actions[i].Upgraded = true
		}
	}
	s = applyOK(t, s, Command{Kind: "action", Action: "association", Tasks: []Task{{Kind: "reputation"}}, ConfirmTurn: true})
	assertOwnTurns(t, s, 0, 0)
	s = applyOK(t, s, Command{Kind: "choice", Choice: "money"})
	assertOwnTurns(t, s, 0, 0)
	s = applyOK(t, s, Command{Kind: "choice", Choice: "finish"})
	assertOwnTurns(t, s, 1, 0)
}

func TestStrategyTurnsTakenNestedExtraActionCountsOnlyOuterTurn(t *testing.T) {
	s := mapped(t, "3")
	s.Players[0].Actions = []ActionCard{{Kind: "cards"}, {Kind: "build"}, {Kind: "animals"}, {Kind: "sponsors"}, {Kind: "association"}}
	s.Resolution = &Resolution{Player: 0, Action: "association", Phase: "main", Played: 1, Closed: true, After: []RuntimeEffect{{ID: "1", Op: "extra_action", Source: "银湖"}, {ID: "2", Op: "clever", Source: "其他行动后效果"}}}
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "1"})
	s = applyOK(t, s, Command{Kind: "choice", Action: "build", Mode: "x"})
	assertOwnTurns(t, s, 0, 0)
	if s.Turn != 0 || s.Resolution == nil {
		t.Fatal("completed child action must return to the outer continuation")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "2"})
	s = applyOK(t, s, Command{Kind: "choice", Target: "cards"})
	assertOwnTurns(t, s, 1, 0)
	if s.Turn != 1 || s.Resolution != nil {
		t.Fatal("outer action should finish exactly once")
	}
}

func TestStrategyTurnsTakenConfirmationDoesNotCountAgain(t *testing.T) {
	s := marineCardsScene(t, 3, 3, false)
	s = applyOK(t, s, Command{Kind: "action", Action: "cards", Mode: "snap", Slots: []int{5}, ConfirmTurn: true})
	if !s.AwaitingConfirmation {
		t.Fatal("expected completed action awaiting confirmation")
	}
	assertOwnTurns(t, s, 1, 0)
	s = applyOK(t, s, Command{Kind: "confirmTurn"})
	assertOwnTurns(t, s, 1, 0)
	if s.Turn != 1 {
		t.Fatal("confirmation repeated the completed turn")
	}
}
