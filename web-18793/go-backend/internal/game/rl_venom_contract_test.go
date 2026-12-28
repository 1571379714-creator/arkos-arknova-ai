//go:build rlbridge

package game

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// This is a retained blocking witness, not a certification of the adapter.
// Base rules can require revising a whole turn. AI undo is intentionally absent.
func TestRLVenomMandatoryRepairCoverageWitness(t *testing.T) {
	s := actionFixture(t)
	s.Ruleset, s.Options.Ruleset, s.Options.ActionCards = "base", "base", "base"
	p := &s.Players[0]
	p.Money, p.X = 0, 1
	setAction(p, "sponsors", 1, false)
	for i := range p.Actions {
		p.Actions[i].Venom = p.Actions[i].Kind == "cards"
	}
	c := Command{Kind: "action", Player: 0, Action: "sponsors", Mode: "money", ConfirmTurn: true}
	beforeQuery, _ := json.Marshal(s)
	status, queryErr := RLPreviewTurnObligation(s, c)
	if queryErr != nil || status != "revision-required" {
		t.Fatal("preview did not identify the ending obligation", status, queryErr)
	}
	afterQuery, _ := json.Marshal(s)
	if string(beforeQuery) != string(afterQuery) {
		t.Fatal("preview executed/rewound a command")
	}
	d, err := RLObserve(s)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, candidate := range d.Candidates {
		if candidate.Action == c.Action && candidate.Mode == c.Mode && candidate.Boost == 0 {
			found = true
		}
	}
	if !found {
		t.Fatal("blocking fixture changed: unboosted money action no longer offered")
	}
	next, err := Apply(s, c)
	if err != nil {
		t.Fatal(err)
	}
	if next.AwaitingConfirmation {
		next, err = Apply(next, Command{Kind: "confirmTurn", Player: 0})
		if err != nil {
			t.Fatal(err)
		}
	}
	if next.Resolution == nil || next.Resolution.Action != "venom_repair" {
		t.Fatal("expected mandatory repair", next.Resolution)
	}
	if _, err = RLObserve(next); err == nil {
		t.Fatal("mandatory repair was silently completed")
	}
	// A real, publicly affordable alternative exists. It must remain available;
	// reserving two money before action would incorrectly exclude earned income.
	safe := c
	safe.Boost = 1
	status, queryErr = RLPreviewTurnObligation(s, safe)
	if queryErr != nil || status != "payable" {
		t.Fatal("same-turn income filtered", status, queryErr)
	}
	ok, err := Apply(s, safe)
	if err != nil {
		t.Fatal(err)
	}
	if ok.AwaitingConfirmation {
		ok, err = Apply(ok, Command{Kind: "confirmTurn", Player: 0})
		if err != nil {
			t.Fatal(err)
		}
	}
	if ok.Resolution != nil && ok.Resolution.Action == "venom_repair" {
		t.Fatal("earned money must pay the fee")
	}
	if root := os.Getenv("ARK_RL_WITNESS_OUT"); root != "" {
		if err := os.MkdirAll(root, 0755); err != nil {
			t.Fatal(err)
		}
		for name, value := range map[string]any{"venom-before.json": s, "venom-command.json": c, "venom-after.json": next} {
			b, e := json.MarshalIndent(value, "", "  ")
			if e != nil {
				t.Fatal(e)
			}
			if e = os.WriteFile(filepath.Join(root, name), b, 0644); e != nil {
				t.Fatal(e)
			}
		}
	}
}
