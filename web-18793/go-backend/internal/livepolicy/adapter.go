package livepolicy

import (
	"arknova.training/internal/game"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// Adapter reuses P13-A's actual implementation with a stricter observation
// boundary. It never claims to implement P14-P19's unsupported configuration.
type Adapter struct {
	weights ModelWeights
	h       game.StrategyPolicy
	maps    map[string]MapInfo
	Hash    string
}

func Load(weightsPath, hPath, mapsPath string) (*Adapter, error) {
	b, e := os.ReadFile(weightsPath)
	if e != nil {
		return nil, e
	}
	var mw ModelWeights
	if e = json.Unmarshal(b, &mw); e != nil {
		return nil, e
	}
	if mw.Model != "Policy_P13A-SafeEndgameLethal-OpeningCompound-v1" || len(mw.Weights) != 114 {
		return nil, fmt.Errorf("only executable P13-A 114-feature weights are supported; P19 is not implemented")
	}
	for _, v := range mw.Weights {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("nonfinite weights")
		}
	}
	h, e := readPolicy(hPath)
	if e != nil {
		return nil, e
	}
	if e = h.Validate(); e != nil {
		return nil, e
	}
	maps, e := loadMapCatalog(mapsPath)
	if e != nil {
		return nil, e
	}
	digest := sha256.Sum256(b)
	return &Adapter{weights: mw, h: h, maps: maps, Hash: hex.EncodeToString(digest[:])}, nil
}
func (a *Adapter) Advice(st *game.State, who, limit int) (game.Advice, error) {
	base, e := game.StrategyPolicyAdvice(st, who, limit, a.h)
	if e != nil {
		return base, e
	}
	base.Method = "P13-A-observation-adapter"
	base.Warnings = append(base.Warnings, "实际可执行P13-A接入版；不是P19-A，也未复现其报告成绩。未知后续只使用固定占位，不代表真实结果。")
	if len(st.Players) != 2 {
		base.Method = "H-multiplayer"
		base.Warnings = append(base.Warnings, "3–4人明确使用H；P13双人策略不支持多人。")
		return base, nil
	}
	if !game.NT03Ordinary(st) {
		return base, nil
	}
	m, e := game.StrategyObservationModel(st, who)
	if e != nil {
		return base, e
	}
	info, ok := a.maps[m.Players[who].MapID]
	if !ok {
		return base, fmt.Errorf("missing map features for %s", m.Players[who].MapID)
	}
	stats := PlayerTurnStats{OwnTurns: m.Players[who].TurnsTaken}
	for _, ac := range m.Players[who].Actions {
		if ac.Upgraded {
			stats.Upgrades++
		}
	}
	cmd, e := chooseActionForPolicy(m, who, "P13A", a.h, a.weights, a.weights, a.weights, a.weights, a.weights, a.weights, a.weights, info, &stats)
	if e != nil {
		return base, e
	}
	cmd.Player = who
	// Validate against the observation model, never probe the real hidden state
	// to select a different future. The normal reducer performs final settlement.
	if _, e = game.Apply(m, cmd); e != nil {
		return base, fmt.Errorf("P13 selected command rejected by observation model: %w", e)
	}
	base.Recommendations = []game.StrategyRecommendation{{Command: cmd, Label: "P13-A 接入版选择", Reasons: []string{"来自现有P13-A代码的规则与线性参数策略；未将其输出解释为胜率。"}}}
	return base, nil
}
