package server

import (
	"arknova.training/internal/game"
	"fmt"
)

func newUpgradeRuleEpoch() *int { zero := 0; return &zero }

// Freeze the boundary once. Never reinterpret earlier accepted commands with
// a newly generated fifth-upgrade choice that the old engine silently skipped.
func freezeUpgradeRuleEpoch(rec *Record) error {
	if rec.UpgradeRulesFromSeq == nil {
		cut := 0
		if rec.ContentHash != game.ContentHash() && rec.ContentHash != previousProductionRules {
			cut = len(rec.Events)
		}
		rec.UpgradeRulesFromSeq = &cut
	}
	if *rec.UpgradeRulesFromSeq < 0 || *rec.UpgradeRulesFromSeq > len(rec.Events) {
		return fmt.Errorf("行动升级规则迁移边界无效")
	}
	return nil
}
