// Package legacyfull exposes the frozen, evaluated R3 policy through the live
// engine's observation boundary. It does not load P13/P21 weights or train.
package legacyfull

import (
	"arknova.training/internal/game"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
)

const Version = "legacy-full-r3"

func BasePolicy() game.StrategyPolicy { return game.ConfigLegacyFullPolicy() }

// Identity hashes the actual compiled configuration, including feature flags.
func Identity() string {
	b, _ := json.Marshal(BasePolicy())
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func Advice(st *game.State, viewer, limit int) (game.Advice, error) {
	a, _, err := game.CandidateStrategyAdviceDetailed(st, viewer, limit, BasePolicy())
	a.Method = Version
	a.Warnings = []string{"legacy-full：可见信息启发式与有限候选估值；评分不是获胜概率。双人冻结评测支持其优于旧基线，多人仅做过兼容性验证。"}
	return a, err
}
