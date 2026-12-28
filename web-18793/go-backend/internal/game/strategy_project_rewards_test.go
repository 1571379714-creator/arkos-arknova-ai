package game

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestStrategyProjectAdmissionValuesMandatoryConservationGroup(t *testing.T) {
	s := supportScene(t)
	command := Command{Kind: "action", Player: 0, Action: "association", Tasks: []Task{{Kind: "project", Target: "110", Tier: 2}}, ConfirmTurn: true}
	admitted := applyOK(t, s, command)
	if admitted.Players[0].Conservation != s.Players[0].Conservation || admitted.Resolution.Groups[0][0].Op != "group" {
		t.Fatal("fixture must defer printed project conservation in a group")
	}
	before, _ := json.Marshal(admitted)
	settled := strategySettleKnownGains(admitted, 0)
	if settled.Players[0].Conservation != s.Players[0].Conservation+2 || settled.Pending[0].Kind != "milestone" {
		t.Fatal("project payout was lost or settlement crossed the milestone input")
	}
	after, _ := json.Marshal(admitted)
	if string(before) != string(after) {
		t.Fatal("project settlement mutated the original state")
	}
	missingGain, err := strategyEvaluateTransition(s, s.Project(0), command, admitted)
	if err != nil {
		t.Fatal(err)
	}
	actual, err := EvaluateStrategyCommand(s, 0, command)
	if err != nil {
		t.Fatal(err)
	}
	if actual.Score-missingGain.Score < 6 {
		t.Fatalf("two earned conservation points were not valued: grouped %.2f, evaluated %.2f", missingGain.Score, actual.Score)
	}
}

func TestStrategySameActionOpportunityIncludesProjectGroupPayoff(t *testing.T) {
	s := supportScene(t)
	setAction(&s.Players[0], "association", 5, true)
	s = applyOK(t, s, Command{Kind: "action", Action: "association", ConfirmTurn: true})
	before := Clone(s)
	if value := strategySameActionOpportunity(s, s.Project(0), 0, 2); value < 6 {
		t.Fatalf("support's earned two conservation points missing from continuation: %.2f", value)
	}
	if !reflect.DeepEqual(s, before) {
		t.Fatal("project lookahead mutated the input state")
	}
}

func TestStrategyProjectGroupSettlementGuardsUnknownOptionalAndOtherOwner(t *testing.T) {
	other := 1
	for _, child := range []RuntimeEffect{{ID: "hunter", Op: "hunter", Amount: 4}, {ID: "clever", Op: "clever", Amount: 1}, {ID: "other", Op: "gain", Resource: "appeal", Amount: 3, Owner: &other}} {
		s := sponsorScene(t)
		s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Groups: [][]RuntimeEffect{{{ID: "group", Op: "group", Children: []RuntimeEffect{child}}}}}
		s.Pending = []Choice{{Player: 0, Kind: "effect", Count: 1}}
		if strategySettleKnownGains(s, 0) != s {
			t.Fatalf("settlement opened a group with no known owned payout: %s", child.Op)
		}
	}
	s := sponsorScene(t)
	s.Resolution = &Resolution{Player: 0, Action: "animals", Phase: "main", Groups: [][]RuntimeEffect{{{ID: "group", Op: "group", Children: []RuntimeEffect{{ID: "gain", Op: "gain", Resource: "appeal", Amount: 3}, {ID: "hunter", Op: "hunter", Amount: 4}}}}}}
	s.Pending = []Choice{{Player: 0, Kind: "effect", Count: 1}}
	settled := strategySettleKnownGains(s, 0)
	if settled.Players[0].Appeal != s.Players[0].Appeal+3 || !reflect.DeepEqual(settled.Deck, s.Deck) || !reflect.DeepEqual(settled.Revealed, s.Revealed) || settled.Resolution.Groups[0][0].Op != "hunter" {
		t.Fatal("mixed group settlement crossed the unknown-card boundary")
	}
}
