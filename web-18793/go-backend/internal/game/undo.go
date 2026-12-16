package game

import "slices"

// InformationBoundary is private-server policy. Its public message never
// contains the newly discovered card, deck order or an opponent's objective.
func InformationBoundary(before, after *State) string {
	// Public proof is itself a reveal, even if Hunter finds an empty deck.
	if after.Resolution != nil && len(after.Resolution.ProofHand) > 0 &&
		(before.Resolution == nil || !slices.Equal(before.Resolution.ProofHand, after.Resolution.ProofHand)) {
		return "已经公开原先私密的手牌证明"
	}
	// Provisional trainer policy: opening private Scavenging candidates is a
	// checkpoint even with a one-card discard pile (shuffle consumes no RNG).
	if after.Resolution != nil && after.Resolution.Input != nil && after.Resolution.Input.Kind == "scavenging" && len(after.Resolution.Input.Cards) > 0 {
		if before.Resolution == nil || before.Resolution.Input == nil || before.Resolution.Input.Kind != "scavenging" || !slices.Equal(before.Resolution.Input.Cards, after.Resolution.Input.Cards) {
			return "已经查看食腐搜牌候选"
		}
	}
	if before.InformationVersion != after.InformationVersion {
		return "已经揭示原先未知的牌或项目信息"
	}
	if before.Seed != after.Seed || !slices.Equal(before.Deck, after.Deck) {
		return "已经抽牌、翻牌或补充展示区"
	}
	if !slices.Equal(before.ObjectiveDeck, after.ObjectiveDeck) {
		return "终局计分卡牌信息或选择已更新"
	}
	return ""
}

func RollbackBoundary(before, after *State, c Command) string {
	if c.Kind == "confirmTurn" || before.Active != after.Active || after.Phase == "ended" || after.Phase == "exerciseComplete" {
		return "回合已经结束或交给下一位玩家"
	}
	if before.Phase != "playing" || after.Phase != "playing" || before.InBreak || after.InBreak {
		return "开局、休息或终局流程不能按普通行动撤回"
	}
	if reason := InformationBoundary(before, after); reason != "" {
		return reason
	}
	for _, q := range before.Pending {
		if q.Player != c.Player {
			return "已经进入其他玩家的操作阶段"
		}
	}
	for _, q := range after.Pending {
		if q.Player != c.Player {
			return "已将操作交给其他玩家"
		}
	}
	return ""
}

func (s *State) hasOptionalTurnOperation() bool {
	p := &s.Players[s.Active]
	if s.harborAvailable(p) || len(p.Stored) > 0 {
		return true
	}
	for _, id := range p.BonusTiles {
		if id == "marketing" || id == "extra_shift_1" {
			return true
		}
	}
	return false
}
