package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func venomScene() *State {
	s := &State{Active: 0, Phase: "playing", Players: make([]Player, 4)}
	for i := range s.Players {
		s.Players[i].ID = i
		s.Players[i].Money = 5
		for _, kind := range ActionKinds {
			s.Players[i].Actions = append(s.Players[i].Actions, ActionCard{Kind: kind})
		}
	}
	return s
}

func TestVenomPlacementStrictLeadAllOpponentsAndNoDuplicateRedirect(t *testing.T) {
	s := venomScene()
	s.Players[0].Appeal = 5
	s.Players[1].Appeal = 5
	s.Players[2].Appeal = 6
	s.Players[3].Appeal = 9
	s.Players[2].Actions[0].Venom = true
	if err := s.placeVenom(&s.Players[0], "470", 2); err != nil {
		t.Fatal(err)
	}
	for i, p := range s.Players {
		for slot, a := range p.Actions {
			if a.Venom != (i >= 2 && slot < 2) {
				t.Fatalf("unexpected venom on player %d slot %d", i, slot)
			}
		}
	}
	if err := s.placeVenom(&s.Players[0], "470", 2); err != nil {
		t.Fatal(err)
	}
	if s.Players[2].Actions[2].Venom || s.Players[3].Actions[2].Venom {
		t.Fatal("duplicate was redirected")
	}
}

func TestVenomPlacementMinimumAppealImmunityAndCurrentScores(t *testing.T) {
	s := venomScene()
	s.Players[0].Appeal = 0
	s.Players[1].Appeal = 4
	s.Players[2].Appeal = 5
	s.Players[3].Appeal = 10
	s.Players[3].Played = []string{"225"}
	if err := s.placeVenom(&s.Players[0], "449", 1); err != nil {
		t.Fatal(err)
	}
	if s.Players[1].Actions[0].Venom || !s.Players[2].Actions[0].Venom || s.Players[3].Actions[0].Venom {
		t.Fatal("minimum appeal or immunity ignored")
	}
	s.Players[2].Actions[0].Venom = false
	s.Players[0].Appeal = 6
	if err := s.placeVenom(&s.Players[0], "449", 1); err != nil {
		t.Fatal(err)
	}
	if s.Players[2].Actions[0].Venom {
		t.Fatal("placement used an earlier score snapshot")
	}
	before := Clone(s)
	s.Players[2].Actions = nil
	s.Players[0].Appeal = 0
	invalidBefore := Clone(s)
	if err := s.placeVenom(&s.Players[0], "470", 2); err == nil || !reflect.DeepEqual(s, invalidBefore) {
		t.Fatal("incomplete target accepted or partial mutation")
	}
	if err := before.placeVenom(&before.Players[0], "470", 3); err == nil {
		t.Fatal("unsupported venom strength accepted")
	}
}

func TestVenomClearingFollowsCardAndBorrowedClearDoesNotExemptActor(t *testing.T) {
	s := venomScene()
	p := &s.Players[0]
	p.Actions[4].Venom = true
	p.Actions[0].Venom = true
	if err := moveAction(p, p.Actions[4].Kind, 1); err != nil {
		t.Fatal(err)
	}
	if !p.Actions[0].Venom || s.VenomRemovedOwn {
		t.Fatal("movement must preserve venom without granting exemption")
	}
	s.Players[1].Actions[0].Venom = true
	s.clearVenom(1, s.Players[1].Actions[0].Kind)
	if s.VenomRemovedOwn || s.Players[1].Actions[0].Venom {
		t.Fatal("borrowed-card clearing granted actor an exemption")
	}
	s.clearVenom(0, p.Actions[0].Kind)
	if !s.VenomRemovedOwn || p.Actions[0].Venom || !p.Actions[1].Venom {
		t.Fatal("owned-card clearing lost root turn record or cleared another card")
	}
	if err := s.settleVenom(); err != nil || p.Money != 5 {
		t.Fatal("owned clear must exempt remaining venom for this whole turn", err)
	}
	s.beginVenomTurn()
	if s.VenomRemovedOwn || s.VenomSettled {
		t.Fatal("next root turn retained previous exemption")
	}
	if err := s.settleVenom(); err != nil || p.Money != 3 {
		t.Fatal("next turn must pay if remaining venom was not cleared", err)
	}
}

func TestVenomTaxOnceAcrossSerializationAndQuarantineKeepsOldVenom(t *testing.T) {
	s := venomScene()
	s.Players[0].Actions[0].Venom = true
	s.Players[0].Actions[1].Venom = true
	s.Players[0].Played = []string{"225"}
	if err := s.settleVenom(); err != nil || s.Players[0].Money != 3 {
		t.Fatal("old venom must cost exactly two despite quarantine", err)
	}
	raw, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	var restored State
	if err := json.Unmarshal(raw, &restored); err != nil {
		t.Fatal(err)
	}
	if err := restored.settleVenom(); err != nil || restored.Players[0].Money != 3 {
		t.Fatal("restored tax was charged twice", err)
	}
	if !restored.Players[0].Actions[0].Venom || !restored.Players[0].Actions[1].Venom {
		t.Fatal("paying tax must not cure venom")
	}
}

func TestVenomCannotSettleBeforeAllChoicesAndAllowsEarnedMoney(t *testing.T) {
	s := venomScene()
	s.Players[0].Actions[0].Venom = true
	s.Players[0].Money = 0
	s.Resolution = &Resolution{Player: 0, Action: "sponsors", Phase: "main"}
	if err := s.settleVenom(); err == nil || s.VenomSettled {
		t.Fatal("tax checked before all actions finished")
	}
	s.Resolution = nil
	s.Pending = []Choice{{Player: 0, Kind: "effect"}}
	if err := s.settleVenom(); err == nil {
		t.Fatal("tax checked with pending choices")
	}
	s.Pending = nil
	s.Players[0].Money = 5 // Money earned by actions in this same root turn.
	if err := s.settleVenom(); err != nil || s.Players[0].Money != 3 || s.Resolution != nil {
		t.Fatal("same-turn income was unavailable to the final tax", err)
	}
}

func TestVenomInsufficientMoneyRequiresRestartWithoutAwardOrOrdinaryChoice(t *testing.T) {
	for _, money := range []int{0, 1} {
		s := venomScene()
		s.Turn = 7
		s.Players[0].Money = money
		s.Players[0].X = 5
		s.Players[0].Actions[0].Venom = true
		beforePlayers := Clone(s).Players
		if err := s.settleVenom(); err != nil {
			t.Fatal(err)
		}
		if s.Resolution == nil || s.Resolution.Action != "venom_repair" || s.Resolution.Player != 0 || s.Resolution.Input.Kind != "venomRepair" || len(s.Pending) != 1 || s.Pending[0].Player != 0 || s.VenomSettled {
			t.Fatal("unaffordable turn did not enter mandatory repair")
		}
		if s.Active != 0 || s.Turn != 7 || !reflect.DeepEqual(s.Players, beforePlayers) {
			t.Fatal("repair granted resources, cleared venom, moved cards or advanced turn")
		}
		before := Clone(s)
		for _, who := range []int{0, 1} {
			if err := s.resolveVenomRepair(Command{Player: who, Choice: "finish"}, s.Resolution.Input); err == nil || !reflect.DeepEqual(before, s) {
				t.Fatal("ordinary choice bypassed mandatory server restart")
			}
		}
	}
}

func TestVenomBreakCleanupAllPlayersDoesNotCountAsExecutedClear(t *testing.T) {
	s := venomScene()
	for i := range s.Players {
		for j := range s.Players[i].Actions {
			s.Players[i].Actions[j].Venom = true
			s.Players[i].Actions[j].Constricted = true
		}
	}
	s.clearAllVenom()
	for _, p := range s.Players {
		for _, a := range p.Actions {
			if a.Venom || !a.Constricted {
				t.Fatal("venom cleanup retained venom or changed constriction")
			}
		}
	}
	if s.VenomRemovedOwn {
		t.Fatal("break cleanup was recorded as an action clearing venom")
	}
}

func TestVenomApplyStandardAnimalUsesChosenImmediateOrderAndKeepsReef(t *testing.T) {
	for _, appealFirst := range []bool{false, true} {
		s, err := NewExercise("peaceful-venom", 712)
		if err != nil {
			t.Fatal(err)
		}
		s.Options.Peaceful = false
		s.Players[1].Appeal = 5
		s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: []string{"538"}, Allocation: map[int]int{1: 1}})
		if appealFirst {
			s = resolveGains(t, s)
		}
		s = chooseEffect(t, s, "venom")
		if s.Players[1].Actions[0].Venom == appealFirst {
			t.Fatal("standard animal venom did not use scores at chosen resolution")
		}
		for steps := 0; s.Phase != "exerciseComplete" && steps < 10; steps++ {
			if s.Resolution == nil || len(s.Resolution.Groups) == 0 {
				t.Fatal("standard venom animal failed to finish immediate rewards")
			}
			s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: s.Resolution.Groups[0][0].ID})
		}
		if s.Phase != "exerciseComplete" || s.Players[0].Money != 4 || s.Players[0].X != 1 || s.Players[0].Appeal != 6 {
			t.Fatal("standard venom admission lost cost, printed appeal or separate reef inventive")
		}
	}
}

func TestVenomApplyLegalTakeXClearsOnlyUsedCardAndCapRejectsWithoutMutation(t *testing.T) {
	s := sponsorScene(t)
	s.Players[0].Actions[4].Venom = true
	s.Players[0].Actions[0].Venom = true
	s.Players[0].X = 5
	before, _ := json.Marshal(s)
	_, capErr := Apply(s, Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "x"})
	after, _ := json.Marshal(s)
	if capErr == nil || string(before) != string(after) {
		t.Fatal("full-cap take-X cleared venom or was accepted")
	}
	s.Players[0].X = 4
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "x"})
	if s.Players[0].X != 5 || s.Players[0].Actions[0].Venom || !s.Players[0].Actions[1].Venom || s.Players[0].Money != 20 || s.Turn != 1 {
		t.Fatal("legal take-X failed clearing or exemption for other remaining venom")
	}
}

func TestVenomApplyAdditionalActionClearExemptsEntireRootTurn(t *testing.T) {
	s, err := NewExercise("peaceful-hypnosis", 714)
	if err != nil {
		t.Fatal(err)
	}
	// Reuse the existing determination fixture; no new exercise or saved replay.
	s.Players[0].Actions[4].Venom = true
	s.Players[0].Actions[0].Venom = true
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "animals", Cards: s.Players[0].Hand, Enclosures: []int{1}})
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Choice: s.Resolution.Groups[0][0].ID})
	s = chooseEffect(t, s, "determination")
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Action: "sponsors", Mode: "money"})
	if s.Players[0].Money != 18 || s.Players[0].Actions[0].Kind != "sponsors" || s.Players[0].Actions[0].Venom || s.Turn != 1 || s.Phase != "exerciseComplete" {
		t.Fatal("additional owned-card clear did not exempt whole root turn")
	}
	foundOtherVenom := false
	for _, a := range s.Players[0].Actions {
		foundOtherVenom = foundOtherVenom || a.Venom
	}
	if !foundOtherVenom {
		t.Fatal("clearing additional action also cleared untouched poisonous card")
	}
}

func TestVenomApplyMultiplierOwnCardClearSurvivesRestartAndExemptsOnce(t *testing.T) {
	s := sponsorScene(t)
	setAction(&s.Players[0], "sponsors", 5, false)
	s.Players[0].Actions[4].Venom = true
	s.Players[0].Actions[0].Venom = true
	s.Players[0].Multipliers = map[string]int{"sponsors": 1}
	s = applyOK(t, s, Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money"})
	if s.Players[0].Money != 25 || s.Active != 0 || s.Turn != 0 {
		t.Fatal("tax or turn end occurred between multiplier executions")
	}
	s = Clone(s)
	s = applyOK(t, s, Command{Kind: "choice", Player: 0, Mode: "money"})
	if s.Players[0].Money != 30 || s.Players[0].Actions[0].Venom || !s.Players[0].Actions[1].Venom || s.Turn != 1 {
		t.Fatal("multiplier completion lost clearance or charged tax", s.Players[0].Money)
	}
}

func TestVenomRepairFreezesOtherPlayersStoredCardsAndOptionalOperations(t *testing.T) {
	s := sponsorScene(t)
	s.Players[0].Money = 1
	s.Players[0].Actions[1].Venom = true
	s.Players[1].MapID = "11"
	s.Players[1].Stored = []string{"201"}
	s.Players[0].BonusTiles = []string{"marketing"}
	if err := s.settleVenom(); err != nil {
		t.Fatal(err)
	}
	before, _ := json.Marshal(s)
	for _, c := range []Command{
		{Kind: "returnStored", Player: 1, Cards: []string{"201"}},
		{Kind: "useBonus", Player: 0, Choice: "marketing"},
		{Kind: "harbor", Player: 0, Cards: []string{"201"}},
		{Kind: "action", Player: 0, Action: "sponsors", Mode: "money"},
		{Kind: "confirmTurn", Player: 0},
	} {
		if _, err := Apply(s, c); err == nil {
			t.Fatal("optional command accepted during mandatory root-turn repair", c.Kind)
		}
		after, _ := json.Marshal(s)
		if string(before) != string(after) {
			t.Fatal("rejected repair-time operation changed state")
		}
	}
}
