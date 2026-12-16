package game

import "fmt"

// A multiplier is an additional complete execution, not extra strength. The
// enclosing continuation owns the single slide and all after-action effects.
func (s *State) repeatParent() *Resolution {
	if len(s.ResolutionStack) == 0 {
		return nil
	}
	p := s.ResolutionStack[len(s.ResolutionStack)-1]
	if p.Action == "repeat" && p.Phase == "repeat" {
		return p
	}
	return nil
}
func (s *State) startAction(c Command) error {
	p := &s.Players[c.Player]
	if parent := s.repeatParent(); parent != nil && parent.RepeatAction == c.Action {
		if (c.Mode == "x") != parent.RepeatX {
			return fmt.Errorf("双重不能混合正常行动和取X")
		}
		return s.startSingleAction(c, parent.Power)
	}
	if p.Multipliers[c.Action] > 0 {
		strength, up := action(p, c.Action)
		r := &Resolution{Player: c.Player, Action: "repeat", Phase: "repeat", RepeatAction: c.Action, Power: strength, Upgraded: up, Remaining: p.Multipliers[c.Action], RepeatX: c.Mode == "x"}
		s.ResolutionStack = append(s.ResolutionStack, r)
		return s.startSingleAction(c, strength)
	}
	return s.startSingleAction(c, 0)
}
func (s *State) continueMultiplier(c Command, in *EffectInput) error {
	r := s.Resolution
	if c.Choice == "finish" {
		r.Remaining = 0
		return nil
	}
	if r.Remaining <= 0 {
		return fmt.Errorf("双重次数已用完")
	}
	c.Action = r.RepeatAction
	if r.RepeatX {
		if c.Mode != "" && c.Mode != "x" {
			return fmt.Errorf("取X双重不能切换为牌面行动")
		}
		c.Mode = "x"
	} else if c.Mode == "x" {
		return fmt.Errorf("本组双重已经选择正常行动，不能改成取X")
	}
	r.Remaining--
	s.Players[r.Player].Multipliers[r.RepeatAction]--
	s.ResolutionStack = append(s.ResolutionStack, r)
	return s.startAction(c)
}
func (s *State) awaitingActionAfterBonus() bool {
	r := s.Resolution
	if len(s.ResolutionStack) > 0 {
		r = s.ResolutionStack[0]
	}
	return r != nil && r.Action == "pre_action_bonus"
}
