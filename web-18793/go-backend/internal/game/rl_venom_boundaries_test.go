//go:build rlbridge

package game

import (
	"encoding/json"
	"errors"
	"testing"
)

func TestVenomObligationQueryIsPureAndWholeTurnScoped(t *testing.T) {
	for _, tc := range []struct {
		money                     int
		removed, settled, pending bool
		want                      string
	}{
		{0, false, false, true, "pending"}, {2, false, false, true, "pending"},
		{1, false, false, false, "revision-required"}, {2, false, false, false, "payable"},
		{0, true, false, false, "no-payment"}, {0, false, true, false, "no-payment"},
	} {
		s := venomScene()
		s.Players[0].Money = tc.money
		s.Players[0].Actions[0].Venom = true
		s.VenomRemovedOwn, s.VenomSettled = tc.removed, tc.settled
		if tc.pending {
			s.Pending = []Choice{{Kind: "effect", Player: 0}}
		}
		before, _ := json.Marshal(s)
		got, err := s.VenomTurnObligation()
		if err != nil || got != tc.want {
			t.Fatal(tc, got, err)
		}
		after, _ := json.Marshal(s)
		if string(before) != string(after) {
			t.Fatal("obligation query mutated state")
		}
	}
	s := venomScene()
	s.Players[0].Actions[0].Venom = true
	s.Players[0].Money = 0
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "after", Closed: true}
	if got, _ := s.VenomTurnObligation(); got != "pending" {
		t.Fatal("individual action mistaken for whole turn")
	}
	s.Resolution = nil
	s.Players[0].Money = 2
	if got, _ := s.VenomTurnObligation(); got != "payable" {
		t.Fatal("earned income not available")
	}
	if err := s.settleVenom(); err != nil || s.Players[0].Money != 0 {
		t.Fatal(err)
	}
	if err := s.settleVenom(); err != nil || s.Players[0].Money != 0 {
		t.Fatal("payment repeated", err)
	}
}

func TestRLVenomUnrevealedDeckCannotAffectChoices(t *testing.T) {
	s := actionFixture(t)
	s.Ruleset, s.Options.ActionCards = "base", "base"
	s.Players[0].Money = 1
	s.Players[0].Actions[0].Venom = true
	s.Resolution = &Resolution{Player: 0, Action: "cards", Phase: "main", Upgraded: true, Remaining: 1, Input: &EffectInput{Kind: "cardsDraw", Count: 1}}
	s.Pending = []Choice{{Kind: "effectInput", Player: 0}}
	s.Deck = []string{"413", "405", "201"}
	other := Clone(s)
	other.Deck = []string{"201", "405", "413"}
	other.Seed = 199
	before, _ := json.Marshal(s)
	a, ea := RLObserve(s)
	b, eb := RLObserve(other)
	if ea != nil || eb != nil {
		t.Fatal(ea, eb)
	}
	x, _ := json.Marshal(a)
	y, _ := json.Marshal(b)
	if string(x) != string(y) {
		t.Fatal("future deck changed visible candidates")
	}
	for _, state := range []*State{s, other} {
		c := Command{Kind: "choice", Player: 0, Choice: "deck", ConfirmTurn: true}
		status, err := RLPreviewTurnObligation(state, c)
		if err != nil || status != "outcome-dependent" {
			t.Fatal("unknown reveal falsely proved safe or invalid", status, err)
		}
		next, err := Apply(state, c)
		if err != nil {
			t.Fatal(err)
		}
		if InformationBoundary(state, next) == "" || !contains(next.Players[0].Hand, state.Deck[0]) {
			t.Fatal("fixture did not reveal actual new information")
		}
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("candidate query consumed RNG/state")
	}
}

func TestRLVenomOtherPlayerPaymentRemainsTheirDecision(t *testing.T) {
	s := actionFixture(t)
	s.Ruleset, s.Options.ActionCards = "base", "base"
	s.Active = 0
	s.ConfirmationEnabled = true
	s.Players[0].Money = 11
	s.Players[0].Hand = []string{"456"}
	s.Players[0].Partners = []string{"africa"}
	setAction(&s.Players[0], "animals", 2, false)
	for i := range s.Players[0].Actions {
		s.Players[0].Actions[i].Venom = s.Players[0].Actions[i].Kind == "cards"
	}
	s.Players[1].Money = 5
	s.Players[1].Appeal = 20
	s.Players[1].Hand = []string{"405"}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"456"}, Enclosures: []int{1}, ConfirmTurn: true})
	s = resolveGains(t, s)
	s = chooseEffect(t, s, "pilfering_1")
	if s.Players[0].Money != 1 {
		t.Fatal("fixture must leave one money after discounted admission")
	}
	if DecisionPlayer(s) != 1 {
		t.Fatal("victim must own the choice")
	}
	d, err := RLObserve(s)
	if err != nil {
		t.Fatal(err)
	}
	for _, choice := range []string{"money", "card"} {
		found := false
		for _, c := range d.Candidates {
			if c.Choice == choice && len(c.Cards) == 0 {
				found = true
			}
		}
		if !found {
			t.Fatal("noncooperative legal response omitted", choice)
		}
		next, err := Apply(s, Command{Kind: "choice", Player: 1, Choice: choice, ConfirmTurn: true})
		if err != nil {
			t.Fatal(err)
		}
		if next.AwaitingConfirmation {
			next, err = Apply(next, Command{Kind: "confirmTurn", Player: 0})
			if err != nil {
				t.Fatal(err)
			}
		}
		repair := next.Resolution != nil && next.Resolution.Action == "venom_repair"
		if repair != (choice == "card") {
			t.Fatal("wrong payment branch", choice, next.Players[0].Money, next.Resolution)
		}
	}
}

func TestRLVenomRepairIsTypedConflictWithoutMutationOrResult(t *testing.T) {
	s := actionFixture(t)
	s.Players[0].Actions[0].Venom = true
	s.Players[0].Money = 1
	s.Resolution = nil
	s.Pending = nil
	if err := s.settleVenom(); err != nil {
		t.Fatal(err)
	}
	before, _ := json.Marshal(s)
	d, err := RLObserve(s)
	var conflict *RLContractError
	if !errors.As(err, &conflict) || conflict.Code != "MANDATORY_REVISION_CONFLICTS_WITH_NO_UNDO" {
		t.Fatal(err)
	}
	if len(d.Candidates) != 0 || s.Phase == "ended" {
		t.Fatal("conflict turned into action or win/loss")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("conflict handling rewound state")
	}
}
