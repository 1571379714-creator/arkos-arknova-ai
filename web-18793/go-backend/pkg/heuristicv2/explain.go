package heuristicv2

import (
	"fmt"
	"strings"

	"arknova.training/internal/game"
)

// ReasonBundle holds the 4 explicit S10 explanation layers (Arkos-H2 §4 M6):
//   - Immediate: first concrete command & instant resource delta
//   - Closure:   Layer-1 complete action closure chain (nested choices/rewards/break)
//   - Plan2Turn: Layer-2 conditional follow-up plan on the next own turn
//   - Boundary:  unknown-draw boundary, H2-Mech / H2ValueNet status, or 2.2 win% note
type ReasonBundle struct {
	Immediate string
	Closure   string
	Plan2Turn string
	Boundary  string
}

// Render converts a ReasonBundle into clean bilingual ([]string) reasons for game.StrategyRecommendation.
func (rb ReasonBundle) Render(lang string) []string {
	out := make([]string, 0, 4)
	isEn := isEnglishLang(lang)
	if rb.Immediate != "" {
		if isEn {
			out = append(out, "[Immediate] "+rb.Immediate)
		} else {
			out = append(out, "【首命令】"+rb.Immediate)
		}
	}
	if rb.Closure != "" {
		if isEn {
			out = append(out, "[Action Closure] "+rb.Closure)
		} else {
			out = append(out, "【本行动闭环】"+rb.Closure)
		}
	}
	if rb.Plan2Turn != "" {
		if isEn {
			out = append(out, "[Next-Turn Plan] "+rb.Plan2Turn)
		} else {
			out = append(out, "【下回合衔接】"+rb.Plan2Turn)
		}
	}
	if rb.Boundary != "" {
		if isEn {
			out = append(out, "[Boundary] "+rb.Boundary)
		} else {
			out = append(out, "【边界与标尺】"+rb.Boundary)
		}
	}
	if len(out) == 0 {
		if isEn {
			out = append(out, "[Immediate] Advance current legal choice while preserving flexibility.")
		} else {
			out = append(out, "【首命令】处理当前合法选择，保留后续行动空间。")
		}
	}
	return out
}

func isEnglishLang(lang string) bool {
	l := strings.ToLower(strings.TrimSpace(lang))
	return strings.HasPrefix(l, "en")
}

// FormatCommandLabel produces a clear bilingual (zh/en) human-readable label for any command.
func FormatCommandLabel(s *game.State, c game.Command, lang string) string {
	if !isEnglishLang(lang) {
		return formatCommandLabelZh(s, c)
	}
	return formatCommandLabelEn(s, c)
}

func formatCommandLabelZh(s *game.State, c game.Command) string {
	switch c.Kind {
	case "harbor":
		return "商业港口：弃置" + cardNamesLabel(s, c.Cards, false) + "换3钱"
	case "returnStored":
		return "洞穴取回储藏卡：" + cardNamesLabel(s, c.Cards, false)
	case "useBonus":
		return "使用奖励板块：" + game.TrainingLabelFor(c.Choice)
	case "actionDraft":
		parts := make([]string, 0, len(c.Cards))
		for _, id := range c.Cards {
			if ac, ok := game.ActionDraftCardInfo(id); ok {
				parts = append(parts, fmt.Sprintf("%s%d", game.TrainingLabelFor(ac.Kind), ac.Variant))
			} else {
				parts = append(parts, id)
			}
		}
		return "轮抽：" + strings.Join(parts, "、")
	}
	base := game.StrategyLabelFor(s, c)
	extras := make([]string, 0, 4)
	if c.DiscardBoost != "" {
		extras = append(extras, "T1弃"+c.DiscardBoost+"+1强")
	}
	if c.UseBonus != "" && c.Kind != "useBonus" {
		extras = append(extras, "用奖励"+game.TrainingLabelFor(c.UseBonus))
	}
	if c.AnimalExtraPayment {
		extras = append(extras, "加付2钱+1魅力")
	}
	if c.Camouflage != "" {
		extras = append(extras, "伪装免"+game.TrainingLabelFor(c.IgnoreRequirement))
	}
	if c.SponsorDiscount {
		extras = append(extras, "等级-2")
	}
	if len(c.Slots) >= 2 && c.Action == "cards" && c.Mode == "snap" {
		parts := make([]string, 0, len(c.Slots))
		for _, sl := range c.Slots {
			if sl >= 0 && sl < len(s.Display) && s.Display[sl] != "" {
				parts = append(parts, fmt.Sprintf("#%d %s", sl+1, cardNamesLabel(s, []string{s.Display[sl]}, false)))
			}
		}
		if len(parts) > 0 {
			base = "双精选展示区：" + strings.Join(parts, " + ")
		}
	}
	if len(extras) > 0 {
		base += "（" + strings.Join(extras, "，") + "）"
	}
	return base
}

var enActionLabels = map[string]string{
	"animals":     "Animals",
	"build":       "Build",
	"cards":       "Cards",
	"association": "Association",
	"sponsors":    "Sponsors",
}

var enBuildingLabels = map[string]string{
	"enclosure":         "Enclosure",
	"kiosk":             "Kiosk",
	"pavilion":          "Pavilion",
	"petting_zoo":       "Petting Zoo",
	"reptile_house":     "Reptile House",
	"large_bird_aviary": "Large Bird Aviary",
	"small_aquarium":    "Small Aquarium",
	"large_aquarium":    "Large Aquarium",
}

var enChoiceLabels = map[string]string{
	"skip":              "Skip optional effect",
	"finish":            "Finish current action",
	"deck":              "Draw from deck",
	"deckRemaining":     "Draw remaining from deck",
	"pay":               "Pay cost to continue",
	"move":              "Move action card",
	"donate":            "Donate for Conservation",
	"determination":     "Determination (Association 4)",
	"takeCard":          "Take display/deck card (Association 4 II)",
	"gain":              "Gain bonus",
	"resolve":           "Resolve ability",
	"refill":            "Refill display",
	"search":            "Search deck",
	"exchange":          "Exchange",
	"money":             "Take money",
	"appeal":            "Gain Appeal",
	"reputation":        "Gain Reputation",
	"worker":            "Hire Association Worker",
	"upgrade":           "Upgrade Action Card",
	"discount":          "Discard for -2 Sponsor Level",
	"xToMoney":          "1X -> 5 Money",
	"moneyToX":          "5 Money -> 1X",
	"xToReputation":     "1X -> 1 Reputation",
	"moneyToReputation": "5 Money -> 1 Reputation",
	"1":                 "Move to slot 1",
	"5":                 "Move to slot 5",
	"marketing":         "Marketing bonus tile",
	"extra_shift_1":     "Extra shift bonus tile",
}

func formatCommandLabelEn(s *game.State, c game.Command) string {
	switch c.Kind {
	case "confirmTurn":
		return "Confirm turn"
	case "harbor":
		return "Commercial Harbor: discard " + cardNamesLabel(s, c.Cards, true) + " for +3 Money"
	case "returnStored":
		return "Caves: retrieve stored " + cardNamesLabel(s, c.Cards, true)
	case "useBonus":
		lbl := enChoiceLabels[c.Choice]
		if lbl == "" {
			lbl = c.Choice
		}
		return "Use bonus tile: " + lbl
	case "actionDraft":
		parts := make([]string, 0, len(c.Cards))
		for _, id := range c.Cards {
			if ac, ok := game.ActionDraftCardInfo(id); ok {
				parts = append(parts, fmt.Sprintf("%s %d", enActionName(ac.Kind), ac.Variant))
			} else {
				parts = append(parts, id)
			}
		}
		return "Draft: " + strings.Join(parts, " + ")
	}

	var label string
	if len(s.Pending) > 0 && s.Pending[0].Kind == "effect" && s.Resolution != nil && len(s.Resolution.Groups) > 0 {
		for _, e := range s.Resolution.Groups[0] {
			if e.ID == c.Choice {
				return fmt.Sprintf("Resolve %s (%s)", e.Op, e.Source)
			}
		}
	}

	if c.Action != "" {
		label = enActionName(c.Action)
		switch c.Mode {
		case "money":
			label += ": Take Money (Break)"
		case "x":
			label += ": Take X Token"
		case "draw":
			label += ": Draw"
		case "snap":
			if len(c.Slots) > 0 {
				parts := make([]string, 0, len(c.Slots))
				for _, sl := range c.Slots {
					if sl >= 0 && sl < len(s.Display) && s.Display[sl] != "" {
						parts = append(parts, fmt.Sprintf("slot %d (%s)", sl+1, cardNamesLabel(s, []string{s.Display[sl]}, true)))
					}
				}
				label += ": Snap " + strings.Join(parts, " + ")
			} else {
				label += ": Snap"
			}
		case "determination":
			label += ": Determination"
		}
	}

	if len(c.Tasks) > 0 {
		t := c.Tasks[0]
		switch t.Kind {
		case "project":
			label = fmt.Sprintf("Association: Support %s (Tier %d)", cardNamesLabel(s, []string{t.Target}, true), t.Tier+1)
		case "hire":
			label = "Association: Hire Worker (Assoc 2)"
		case "university":
			label = "Association: University (" + t.Target + ")"
		case "partner":
			label = "Association: Partner Zoo (" + t.Target + ")"
		default:
			label = "Association: Gain Reputation"
		}
	} else if len(c.Buildings) > 0 {
		b := c.Buildings[0]
		bName := enBuildingLabels[b.Kind]
		if bName == "" {
			bName = b.Kind
		}
		if b.Kind == "enclosure" {
			label = fmt.Sprintf("Build Size-%d %s at %s", len(b.Cells), bName, formatHexes(b.Cells))
		} else {
			label = fmt.Sprintf("Build %s at %s", bName, formatHexes(b.Cells))
		}
		if c.Choice == "extraBuilding" {
			label = "Extra " + label
		}
	} else if len(c.Cards) > 0 {
		verb := "Choose"
		if len(s.Pending) > 0 {
			switch s.Pending[0].Kind {
			case "keep":
				verb = "Keep"
			case "discard":
				verb = "Discard"
			}
		}
		if c.Action == "animals" || c.Action == "sponsors" || len(c.Enclosures) > 0 || len(c.Allocation) > 0 {
			verb = "Play"
		}
		label = verb + " " + cardNamesLabel(s, c.Cards, true)
	} else if len(c.Slots) > 0 && label == "" {
		sl := c.Slots[0]
		if sl >= 0 && sl < len(s.Display) && s.Display[sl] != "" {
			label = fmt.Sprintf("Take display slot %d (%s)", sl+1, cardNamesLabel(s, []string{s.Display[sl]}, true))
		} else {
			label = fmt.Sprintf("Select slot %d", sl+1)
		}
	} else if len(c.Cells) > 0 {
		label = fmt.Sprintf("Place %s at %s", c.Target, formatHexes(c.Cells))
	}

	if label == "" {
		if d, err := game.RulesDefinition(s.Ruleset, c.Choice); err == nil {
			label = "Select #" + d.ID + " " + d.Name
		} else if tr, ok := enChoiceLabels[c.Choice]; ok {
			label = tr
		} else if c.Choice != "" {
			label = c.Choice
		} else {
			label = "Proceed"
		}
		if c.Target != "" {
			tgt := enActionName(c.Target)
			label += ": " + tgt
		}
	}

	mods := make([]string, 0, 5)
	if c.Boost > 0 {
		mods = append(mods, fmt.Sprintf("+%dX", c.Boost))
	}
	if c.DiscardBoost != "" {
		mods = append(mods, "T1 discard #"+c.DiscardBoost)
	}
	if c.AnimalExtraPayment {
		mods = append(mods, "+2$ -> +1 Appeal")
	}
	if c.SponsorDiscount {
		mods = append(mods, "-2 Level")
	}
	if c.Camouflage != "" {
		mods = append(mods, "Camouflage:"+c.IgnoreRequirement)
	}
	if c.UseBonus != "" && c.Kind != "useBonus" {
		mods = append(mods, "Bonus:"+c.UseBonus)
	}
	if len(mods) > 0 {
		label += " (" + strings.Join(mods, ", ") + ")"
	}
	return label
}

func enActionName(kind string) string {
	if s, ok := enActionLabels[kind]; ok {
		return s
	}
	return kind
}

func cardNamesLabel(s *game.State, ids []string, isEn bool) string {
	parts := make([]string, 0, len(ids))
	for _, id := range ids {
		if s != nil {
			if d, err := game.RulesDefinition(s.Ruleset, id); err == nil {
				if isEn {
					parts = append(parts, "#"+id)
				} else {
					parts = append(parts, id+" "+d.Name)
				}
				continue
			}
		}
		parts = append(parts, "#"+id)
	}
	if isEn {
		return strings.Join(parts, ", ")
	}
	return strings.Join(parts, "、")
}

func formatHexes(cells []game.Hex) string {
	parts := make([]string, 0, len(cells))
	for _, h := range cells {
		parts = append(parts, fmt.Sprintf("(%d,%d)", h.Q, h.R))
	}
	return strings.Join(parts, " ")
}

// buildTransitionSummary generates the S10 Immediate + Closure strings by comparing
// the root state before the command with the closed Layer-1 leaf state.
// winPct is already on the canonical [0, 100] percentage scale matching EvalResult.WinPct.
func buildTransitionSummary(before, closed *game.State, who int, c game.Command, closureSteps int, followCmd *game.Command, followDelta float64, hitBoundary bool, evalMode string, winPct float64, hasWinProb bool, netResidual float64, oppThreatVP float64, lang string) []string {
	isEn := isEnglishLang(lang)
	p := &before.Players[who]
	q := &closed.Players[who]

	dAppeal := q.Appeal - p.Appeal
	dCP := q.Conservation - p.Conservation
	dMoney := q.Money - p.Money
	dRep := q.Reputation - p.Reputation
	dX := q.X - p.X
	dHand := len(q.Hand) - len(p.Hand)
	dVP := game.BGAScore(q.Appeal, q.Conservation) - game.BGAScore(p.Appeal, p.Conservation)
	dEnc := len(q.Enclosures) - len(p.Enclosures)
	dPlayed := len(q.Played) - len(p.Played)

	rb := ReasonBundle{}
	deltas := make([]string, 0, 7)
	if isEn {
		if dVP != 0 {
			deltas = append(deltas, fmt.Sprintf("VP %+d", dVP))
		}
		if dAppeal != 0 {
			deltas = append(deltas, fmt.Sprintf("Appeal %+d", dAppeal))
		}
		if dCP != 0 {
			deltas = append(deltas, fmt.Sprintf("CP %+d", dCP))
		}
		if dRep != 0 {
			deltas = append(deltas, fmt.Sprintf("Rep %+d", dRep))
		}
		if dMoney != 0 {
			deltas = append(deltas, fmt.Sprintf("Money %+d", dMoney))
		}
		if dX != 0 {
			deltas = append(deltas, fmt.Sprintf("X %+d", dX))
		}
		if dHand != 0 {
			deltas = append(deltas, fmt.Sprintf("Hand %+d", dHand))
		}
		if len(deltas) > 0 {
			rb.Immediate = FormatCommandLabel(before, c, lang) + " -> " + strings.Join(deltas, ", ")
		} else {
			rb.Immediate = FormatCommandLabel(before, c, lang)
		}
		if closureSteps > 0 || dPlayed > 0 || dEnc > 0 || q.Workers > p.Workers {
			parts := []string{}
			if dPlayed > 0 {
				parts = append(parts, fmt.Sprintf("played %d card(s)", dPlayed))
			}
			if dEnc > 0 {
				parts = append(parts, fmt.Sprintf("built %d structure(s)", dEnc))
			}
			if q.Workers > p.Workers {
				parts = append(parts, fmt.Sprintf("hired +%d worker", q.Workers-p.Workers))
			}
			if closed.Round > before.Round {
				parts = append(parts, "settled break income & workers")
			}
			if closureSteps > 0 {
				parts = append(parts, fmt.Sprintf("%d nested step(s) resolved", closureSteps))
			}
			rb.Closure = strings.Join(parts, "; ")
		}
		if followCmd != nil && followDelta > 0.15 {
			rb.Plan2Turn = fmt.Sprintf("Conditional next turn: %s (net synergy %+.1f VP vs avg turn).", FormatCommandLabel(closed, *followCmd, lang), followDelta)
		}
		bParts := []string{}
		if hitBoundary {
			bParts = append(bParts, "stopped at unknown-draw/deck boundary (unrevealed cards valued by expectation only)")
		}
		if hasWinProb {
			modelLbl := "Arkos 2.2 (1.80B)"
			if DefaultValueNet().ModeMask()&ModeMaskAllPhaseB == ModeMaskAllPhaseB {
				modelLbl = "Arkos 2.2 Universal"
			}
			refSuffix := ""
			if closed != nil && len(closed.Players) >= 3 {
				refSuffix = " standing"
			}
			bParts = append(bParts, fmt.Sprintf("%s bounded residual %+.1f VP (ref %.0f%%%s; H2-Mech anchored)", modelLbl, netResidual, clampF(winPct, 0, 100), refSuffix))
		} else if evalMode != "" {
			bParts = append(bParts, evalMode)
		}
		if oppThreatVP >= 0.35 || oppThreatVP <= -0.35 {
			bParts = append(bParts, fmt.Sprintf("public race/threat %+.1f VP", oppThreatVP))
		}
		rb.Boundary = strings.Join(bParts, "; ")
	} else {
		if dVP != 0 {
			deltas = append(deltas, fmt.Sprintf("总分 %+d", dVP))
		}
		if dAppeal != 0 {
			deltas = append(deltas, fmt.Sprintf("魅力 %+d", dAppeal))
		}
		if dCP != 0 {
			deltas = append(deltas, fmt.Sprintf("保护 %+d", dCP))
		}
		if dRep != 0 {
			deltas = append(deltas, fmt.Sprintf("声望 %+d", dRep))
		}
		if dMoney != 0 {
			deltas = append(deltas, fmt.Sprintf("钱币 %+d", dMoney))
		}
		if dX != 0 {
			deltas = append(deltas, fmt.Sprintf("X %+d", dX))
		}
		if dHand != 0 {
			deltas = append(deltas, fmt.Sprintf("手牌 %+d", dHand))
		}
		if len(deltas) > 0 {
			rb.Immediate = FormatCommandLabel(before, c, lang) + "：" + strings.Join(deltas, "、")
		} else {
			rb.Immediate = FormatCommandLabel(before, c, lang)
		}
		if closureSteps > 0 || dPlayed > 0 || dEnc > 0 || q.Workers > p.Workers {
			parts := []string{}
			if dPlayed > 0 {
				parts = append(parts, fmt.Sprintf("完整打出%d张牌", dPlayed))
			}
			if dEnc > 0 {
				parts = append(parts, fmt.Sprintf("新建%d座建筑", dEnc))
			}
			if q.Workers > p.Workers {
				parts = append(parts, fmt.Sprintf("事务员+%d", q.Workers-p.Workers))
			}
			if closed.Round > before.Round {
				parts = append(parts, "含破休全员结算与收入")
			}
			if closureSteps > 0 {
				parts = append(parts, fmt.Sprintf("闭环推演%d步子选择", closureSteps))
			}
			rb.Closure = strings.Join(parts, "；")
		}
		if followCmd != nil && followDelta > 0.15 {
			rb.Plan2Turn = fmt.Sprintf("下回合可见衔接：%s（相对均值净协同 %+.1f VP，不假设对手暗牌）", FormatCommandLabel(closed, *followCmd, lang), followDelta)
		}
		bParts := []string{}
		if hitBoundary {
			bParts = append(bParts, "触及未知牌库/暗抽边界，未预知未知卡身份")
		}
		if hasWinProb {
			modelLbl := "Arkos 2.2 (1.80B)"
			if DefaultValueNet().ModeMask()&ModeMaskAllPhaseB == ModeMaskAllPhaseB {
				modelLbl = "Arkos 2.2 Universal"
			}
			refSuffix := ""
			if closed != nil && len(closed.Players) >= 3 {
				refSuffix = " 位次势"
			}
			bParts = append(bParts, fmt.Sprintf("%s 有界残差 %+.1f VP（参考 %.0f%%%s，H2-Mech 锚定）", modelLbl, netResidual, clampF(winPct, 0, 100), refSuffix))
		} else if evalMode != "" {
			bParts = append(bParts, evalMode)
		}
		if oppThreatVP >= 0.35 || oppThreatVP <= -0.35 {
			bParts = append(bParts, fmt.Sprintf("公开竞速/威胁 %+.1f VP", oppThreatVP))
		}
		rb.Boundary = strings.Join(bParts, "；")
	}
	return rb.Render(lang)
}
