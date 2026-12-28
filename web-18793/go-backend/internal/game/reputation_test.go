package game

import (
	"encoding/json"
	"testing"
)

func reputationScene(t *testing.T, rep int) *State {
	t.Helper()
	s := actionFixture(t)
	s.Players[0].Reputation = rep
	s.Resolution = &Resolution{Player: 0, Action: "animals", Power: 5, Remaining: 1, Phase: "main"}
	return s
}

func TestReputationRangesMatchPrintedFolders(t *testing.T) {
	// Official rulebook p9, corroborated by p13: reputation 4 accesses 1–3.
	want := []int{1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6}
	for rep, folders := range want {
		if got := ReputationRange(rep); got != folders {
			t.Fatalf("reputation %d: got %d folders, want %d", rep, got, folders)
		}
	}
}

func TestReputationContinuesAfterConservationTileRestoresParent(t *testing.T) {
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
	if s.Players[0].Reputation != 11 || s.Pending[0].Kind != "conservationBonus" {
		t.Fatal("CP5 tile must interrupt the gain at reputation11")
	}
	s = applyOK(t, s, Command{Kind: "choice", Choice: "money"})
	if s.Players[0].Reputation != 12 || s.Pending[0].Kind != "associationNext" {
		t.Fatalf("automatic continuation stranded: rep=%d pending=%+v", s.Players[0].Reputation, s.Pending)
	}
}

func TestAssociationIRejectsDeferredDonationBeforeOpeningChoice(t *testing.T) {
	s := reputationScene(t, 4)
	s.Resolution = nil
	setAction(&s.Players[0], "association", 2, false)
	before, _ := json.Marshal(s)
	if _, err := Apply(s, Command{Kind: "action", Action: "association", Donate: true, Tasks: []Task{{Kind: "reputation"}}}); err == nil {
		t.Fatal("invalid donation intent must not open a reward that cannot finish")
	}
	after, _ := json.Marshal(s)
	if string(before) != string(after) {
		t.Fatal("rejected action mutated original")
	}
}

func TestReputationUpgradeCanOpenGateDuringSameGain(t *testing.T) {
	s := reputationScene(t, 4)
	s.gain(&s.Players[0], "reputation", 7)
	if s.Players[0].Reputation != 5 || s.Pending[0].Kind != "upgrade" {
		t.Fatal("must stop at upgrade before applying remaining reputation")
	}
	// A save in the middle of the gain must retain the six remaining steps.
	data, _ := json.Marshal(s)
	var restored State
	if err := json.Unmarshal(data, &restored); err != nil {
		t.Fatal(err)
	}
	s = applyOK(t, &restored, Command{Kind: "choice", Player: 0, Choice: "upgrade", Target: "cards"})
	if s.Players[0].Reputation != 10 || s.Players[0].Workers != 2 || s.Pending[0].Kind != "reputationDraw" || s.Players[0].Conservation != 0 {
		t.Fatal("worker at 8 and draw at 10 must precede conservation at 11")
	}
	if _, err := Apply(s, Command{Kind: "choice", Player: 0, Slots: []int{5}}); err == nil {
		t.Fatal("folder 6 is not reachable at reputation 10")
	}
	want := s.Display[4]
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Slots: []int{4}})
	if s.Players[0].Reputation != 11 || s.Players[0].Conservation != 1 || s.Display[4] != "" || !contains(s.Players[0].Hand, want) || s.Pending[0].Kind != "animalNext" || s.Turn != 0 {
		t.Fatal("track continuation or delayed public refill incorrect")
	}
	if len(s.Project(1).Players[0].Hand) != 0 {
		t.Fatal("reputation draw exposed hidden hand")
	}
}

func TestWorkerTrackBonusInterruptsBeforeRemainingReputation(t *testing.T) {
	s := reputationScene(t, 7)
	setAction(&s.Players[0], "cards", 2, true)
	s.Players[0].Workers = 3
	s.gain(&s.Players[0], "reputation", 4)
	if s.Players[0].Reputation != 8 || s.Players[0].Workers != 4 || s.Players[0].Conservation != 2 || s.Pending[0].Kind != "milestone" {
		t.Fatal("fourth worker must interrupt with CP2 reward at reputation 8")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "upgrade", Target: "build"})
	if s.Players[0].Reputation != 10 || s.Pending[0].Kind != "reputationDraw" {
		t.Fatal("did not resume after nested worker reward")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "deck"})
	if s.Players[0].Conservation != 3 || s.Players[0].Reputation != 11 || s.Pending[0].Kind != "animalNext" {
		t.Fatal("remaining track rewards lost or duplicated")
	}
}

func TestReputationCapsAndPrintedUpperRewards(t *testing.T) {
	s := reputationScene(t, 4)
	s.gain(&s.Players[0], "reputation", 12)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "upgrade", Target: "build"})
	if s.Players[0].Reputation != 9 || s.Players[0].Appeal != 0 {
		t.Fatal("Cards I must stop at 9 without appeal conversion")
	}
	s = reputationScene(t, 12)
	setAction(&s.Players[0], "cards", 2, true)
	s.gain(&s.Players[0], "reputation", 5)
	if s.Players[0].Reputation != 13 || s.Pending[0].Kind != "reputationDraw" || s.Pending[0].Count != 6 {
		t.Fatal("reputation 13 must allow all six folders before later rewards")
	}
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "deck"})
	if s.Players[0].Reputation != 15 || s.Players[0].Conservation != 1 || s.Players[0].X != 1 || s.Players[0].Appeal != 2 {
		t.Fatal("upper track rewards or excess reputation conversion incorrect")
	}
}

func TestConservationTenReturnsDiscardedFinalCardToBottom(t *testing.T) {
	s := reputationScene(t, 0)
	s.ObjectiveDeck = []string{"003", "004"}
	s.ObjectiveDiscard = nil
	s.Players[0].Objectives = []string{"001", "002"}
	s.Players[0].Conservation = 9
	s.Players[1].Objectives = []string{"005", "006"}
	s.gain(&s.Players[0], "conservation", 1)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: "001"})
	s = applyOK(t, s, Command{Kind: "choice", Player: 1, Choice: "006"})
	got := s.drawObjectives(4)
	want := []string{"003", "004", "001", "006"}
	for i := range want {
		if got[i] != want[i] {
			t.Fatal("CP10 cards must stay below remaining deck without a reshuffle", got)
		}
	}
	if len(s.ObjectiveDiscard) != 0 {
		t.Fatal("CP10 created a separate discard pile")
	}
}
