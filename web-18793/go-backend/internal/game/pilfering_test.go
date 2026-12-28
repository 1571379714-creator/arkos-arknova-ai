package game

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func pilferScene(t *testing.T, op string) *State {
	s := searchScene(t)
	s.Players[0].Appeal = 6
	s.Players[0].Money = 10
	s.Players[0].Hand = nil
	s.Players[1].Appeal = 12
	s.Players[1].Conservation = 2
	s.Players[1].Money = 7
	s.Players[1].Hand = []string{"201", "407"}
	s.Resolution.Remaining = 0
	if err := s.executeEffect(RuntimeEffect{Source: "458", Op: op}); err != nil {
		t.Fatal(err)
	}
	return s
}
func pilferRank(t *testing.T, s *State) *State {
	t.Helper()
	if err := s.resumeResolution(); err != nil {
		t.Fatal(err)
	}
	return s
}
func TestPilferVictimOwnsPaymentAndOnlyTheirHandIsVisible(t *testing.T) {
	s := pilferRank(t, pilferScene(t, "pilfering_1"))
	if s.Resolution.Player != 1 || s.Pending[0].Player != 1 || s.Resolution.Input.Kind != "pilferPayment" {
		t.Fatal("actor owns victim's decision")
	}
	if s.Project(0).Resolution.Input != nil || len(s.Project(0).Players[1].Hand) != 0 || len(s.Project(1).Players[1].Hand) != 2 {
		t.Fatal("private hand exposure")
	}
	before, _ := json.Marshal(s)
	for _, c := range []Command{{Kind: "choice", Player: 0, Choice: "money"}, {Kind: "choice", Player: 1, Choice: "card", Cards: []string{"407"}}, {Kind: "choice", Player: 1, Choice: "remainder"}} {
		if _, err := Apply(s, c); err == nil {
			t.Fatal("invalid payment accepted", c)
		}
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("bad choice mutated state")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 1, Choice: "money"})
	if s.Players[0].Money != 15 || s.Players[1].Money != 2 || s.Turn != 1 || s.Phase != "exerciseComplete" {
		t.Fatal("wrong transfer or parent resumption", s.Resolution, s.Turn)
	}
}
func TestPilferTwoSameVictimPaysAgainFromUpdatedResources(t *testing.T) {
	s := pilferRank(t, pilferScene(t, "pilfering_2"))
	s = applyOK(t, s, Command{Kind: "choice", Player: 1, Choice: "money"})
	// Only a random card remains available for the second theft. It resolves
	// automatically, without a false second payment or ranking confirmation.
	if len(s.Players[0].Hand) != 1 || len(s.Players[1].Hand) != 1 || s.Players[0].Money != 15 || s.Players[1].Money != 2 || s.Turn != 1 {
		t.Fatal("second payment ignored new resources")
	}
}
func TestPilferRandomTransferReplaysAndDoesNotExposeIdentityInPublicLog(t *testing.T) {
	s := pilferRank(t, pilferScene(t, "pilfering_1"))
	saved, _ := json.Marshal(s)
	var restored State
	if err := json.Unmarshal(saved, &restored); err != nil {
		t.Fatal(err)
	}
	a := applyOK(t, s, Command{Kind: "choice", Player: 1, Choice: "card"})
	b := applyOK(t, &restored, Command{Kind: "choice", Player: 1, Choice: "card"})
	if !reflect.DeepEqual(a, b) || len(a.Players[0].Hand) != 1 || len(a.Players[1].Hand) != 1 {
		t.Fatal("random transfer replay changed")
	}
	for _, m := range a.Messages {
		if strings.Contains(m, "201") || strings.Contains(m, "407") {
			t.Fatal("public log disclosed random card", m)
		}
	}
	if len(a.Project(-1).Players[0].Hand) > 0 || len(a.Project(-1).Players[1].Hand) > 0 {
		t.Fatal("spectator sees transferred cards")
	}
}
func TestPilferLeaderSelectionIncludesActorAndSkipsQuarantineOnly(t *testing.T) {
	s := pilferScene(t, "pilfering_1")
	s.Players[0].Appeal = 12
	s = pilferRank(t, s)
	if !reflect.DeepEqual(s.Resolution.Input.Cards, []string{"0", "1"}) {
		t.Fatal("actor excluded from tie")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "0"})
	if s.Players[0].Money != 10 || s.Players[1].Money != 7 {
		t.Fatal("choosing self redirected to second place")
	}
	s = pilferScene(t, "pilfering_1")
	s.Players[1].Played = []string{"225"}
	if got := s.pilferLeaders("appeal"); !reflect.DeepEqual(got, []string{"0"}) {
		t.Fatal("225 not ignored", got)
	}
	s = pilferRank(t, s)
	if s.Players[0].Money != 10 {
		t.Fatal("225 robbed")
	}
}
func TestPilferGuardsAfterRankingAndEmptyHands(t *testing.T) {
	for _, money := range []int{0, 3, 5} {
		s := pilferScene(t, "pilfering_1")
		s.Players[1].Hand = nil
		s.Players[1].Money = money
		s = pilferRank(t, s)
		if s.Players[0].Money != 10+money || s.Players[1].Money != 0 {
			t.Fatal("wrong forced transfer", money)
		}
	}
	s := pilferScene(t, "pilfering_2")
	s.Players[0].Appeal = 8
	s.Players[1].Appeal = 4
	s = pilferRank(t, s)
	if s.Players[0].Money != 10 || s.Players[1].Money != 7 || len(s.Players[0].Hand) != 0 {
		t.Fatal("conservation leader under5 was robbed")
	}
	s = pilferScene(t, "pilfering_2")
	s.Players[0].Conservation = 0
	s.Players[1].Conservation = 0
	if len(s.pilferLeaders("conservation")) != 0 {
		t.Fatal("zero conservation produced target")
	}
}
func TestQuarantineCanBeAdmittedAndKeepsPrintedRewards(t *testing.T) {
	s := sponsorScene(t, "225")
	s.Players[0].X = 0
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Cards: []string{"225"}})
	s = sponsorPick(t, s, "225", "gain")
	if !attackImmune(&s.Players[0]) || s.Players[0].X != 1 {
		t.Fatal("missing immunity or printedX")
	}
	icons, err := s.Icons(0)
	if err != nil || icons["science"] != 1 {
		t.Fatal("science icon lost")
	}
}
