package server

import (
	"arknova.training/internal/game"
	"fmt"
)

// Exact previously accepted rule builds. Their recorded initial setup remains
// zero on replay; it is never a migration that grants a point mid-game.
var legacyZeroReputationBuilds = map[string]bool{
	"2239a264fbd3524b534f788013c3f02dd0f0d89542a0a0b825c91625f1832137": true,
	"53dc13a4d549cd47aec3c6b528d2eeda57795cdc5443839fb058eaee8904ab87": true,
	"7fd3526404200839d42a7a65d5cacae45e012842f110f022981ba324c2f63918": true,
	"beb9d4668e6e0eb1c32e87976b567accb50201617898908e2ca0aa2ca2ed2117": true,
	"f33d4c708418cd8f387ee9104905444341ab0a5ab934cec3f8eae7fd7c4cccc3": true,
}

const previousProductionRules = "53dc13a4d549cd47aec3c6b528d2eeda57795cdc5443839fb058eaee8904ab87"

func newInitialReputation() *int { n := game.InitialReputation; return &n }

func recordInitialReputation(rec Record) (int, error) {
	if rec.InitialReputation != nil {
		if *rec.InitialReputation != 0 && *rec.InitialReputation != game.InitialReputation {
			return 0, fmt.Errorf("invalid recorded initial reputation")
		}
		return *rec.InitialReputation, nil
	}
	if legacyZeroReputationBuilds[rec.ContentHash] {
		return 0, nil
	}
	if rec.ContentHash == "" || rec.ContentHash == game.ContentHash() {
		return game.InitialReputation, nil
	}
	return 0, fmt.Errorf("missing initial reputation epoch for unknown rule build")
}

func freezeInitialReputation(rec *Record) error {
	n, e := recordInitialReputation(*rec)
	if e != nil {
		return e
	}
	if rec.InitialReputation == nil {
		rec.InitialReputation = &n
	}
	return nil
}
