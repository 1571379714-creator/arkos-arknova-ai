package heuristicv2

import (
	"context"
	"fmt"
	"math"
	"math/bits"
	"sort"
	"strings"

	"arknova.training/internal/game"
)

// adviseActionDraft implements M1: 2.2-calibrated Marine Worlds Action Card Draft
// with zero Apply calls (< 0.1 ms) and zero hidden-information access.
func adviseActionDraft(
	s *game.State,
	viewer, limit int,
	priors *Priors,
	modeBit uint32,
	lang string,
) (game.Advice, error) {
	isEn := isEnglishLang(lang)
	adv := game.Advice{
		Player:          viewer,
		Turn:            s.Turn,
		Method:          Version + "-draft",
		Recommendations: []game.StrategyRecommendation{},
		Warnings:        draftWarnings(priors.SupportsMode(modeBit), isEn),
	}
	dv := game.ActionDraftViewFor(s, viewer)
	if dv == nil {
		return adv, fmt.Errorf("no active action draft view")
	}
	p := &s.Players[viewer]
	mapIdx, _ := CanonicalMapID(p.MapID)
	geo := GeometryForMap(p.MapID)
	nPlayers := len(s.Players)
	useT2 := priors != nil && priors.SupportsMode(modeBit)

	cardVal := func(id string) float64 {
		ac, ok := game.ActionDraftCardInfo(id)
		if !ok {
			return 0
		}
		if useT2 {
			v20, okV := CanonicalActionVariant(ac.Kind, ac.Variant)
			if okV {
				return float64(priors.DraftVal(v20, mapIdx, nPlayers, modeBit))
			}
		}
		return mechDraftVariantValue(ac, p, geo, nPlayers)
	}
	pairSyn := func(id1, id2 string) float64 {
		ac1, ok1 := game.ActionDraftCardInfo(id1)
		ac2, ok2 := game.ActionDraftCardInfo(id2)
		if !ok1 || !ok2 {
			return 0
		}
		if useT2 {
			v1, okV1 := CanonicalActionVariant(ac1.Kind, ac1.Variant)
			v2, okV2 := CanonicalActionVariant(ac2.Kind, ac2.Variant)
			if okV1 && okV2 {
				return float64(priors.DraftPair(v1, v2, modeBit))
			}
		}
		return mechDraftPairSynergy(ac1, ac2)
	}

	recs := make([]game.StrategyRecommendation, 0, 8)
	if dv.Stage == "pick" {
		// Round 1 (3 pick 1) or Round 2 (2 pick 1 with dv.Kept[0]).
		vals := make([]float64, len(dv.Packet))
		maxV := math.Inf(-1)
		for i, id := range dv.Packet {
			vals[i] = cardVal(id)
			if vals[i] > maxV {
				maxV = vals[i]
			}
		}
		for i, id := range dv.Packet {
			sc := vals[i]
			ac, _ := game.ActionDraftCardInfo(id)
			if dv.Round == 1 {
				// Pass-risk term (strictly from own visible 3-card packet): prefer taking
				// the standout card rather than passing it to the next seat.
				secondBest := math.Inf(-1)
				for j, ov := range vals {
					if j != i && ov > secondBest {
						secondBest = ov
					}
				}
				if !math.IsInf(secondBest, -1) {
					sc += 0.15 * (vals[i] - secondBest)
				}
			} else if len(dv.Kept) > 0 {
				// Round 2: incorporate pair synergy and avoid locking into a duplicate category
				// unless replacing a weak R1 card beats taking a terrible second category.
				keptAC, okK := game.ActionDraftCardInfo(dv.Kept[0])
				if okK {
					if keptAC.Kind == ac.Kind {
						if useT2 {
							vKept := cardVal(dv.Kept[0])
							sc = max(vKept, vals[i]) - vKept - 0.65
						} else {
							sc -= 1.85
						}
					} else {
						sc += pairSyn(dv.Kept[0], id)
					}
				}
			}
			cmd := game.Command{Kind: "actionDraft", Player: viewer, Cards: []string{id}}
			rb := ReasonBundle{
				Immediate: FormatCommandLabel(s, cmd, lang),
				Boundary:  draftEvalBoundaryNote(useT2, dv.Round, isEn),
			}
			if dv.Round == 2 && len(dv.Kept) > 0 {
				if isEn {
					rb.Closure = fmt.Sprintf("Evaluated synergy with R1 pick %s and distinct-category flexibility for R3.", dv.Kept[0])
				} else {
					rb.Closure = fmt.Sprintf("结合首轮已留 %s 的协同效应与第 3 轮双类别互斥约束综合估值。", dv.Kept[0])
				}
			}
			recs = append(recs, game.StrategyRecommendation{
				Command: cmd,
				Label:   FormatCommandLabel(s, cmd, lang),
				Score:   math.Round(sc*100) / 100,
				Reasons: rb.Render(lang),
			})
		}
	} else {
		// Round 3: pick 2 distinct categories from dv.Kept, strictly respecting dv.Required.
		for i := 0; i < len(dv.Kept); i++ {
			for j := i + 1; j < len(dv.Kept); j++ {
				a, b := dv.Kept[i], dv.Kept[j]
				acA, okA := game.ActionDraftCardInfo(a)
				acB, okB := game.ActionDraftCardInfo(b)
				if !okA || !okB || acA.Kind == acB.Kind {
					continue
				}
				pair := []string{a, b}
				reqOK := true
				for _, req := range dv.Required {
					if !sliceContainsStr(pair, req) {
						reqOK = false
						break
					}
				}
				if !reqOK {
					continue
				}
				sc := cardVal(a) + cardVal(b) + pairSyn(a, b)
				cmd := game.Command{Kind: "actionDraft", Player: viewer, Cards: pair}
				rb := ReasonBundle{
					Immediate: FormatCommandLabel(s, cmd, lang),
					Closure:   draftR3Note(a, b, isEn),
					Boundary:  draftEvalBoundaryNote(useT2, 3, isEn),
				}
				recs = append(recs, game.StrategyRecommendation{
					Command: cmd,
					Label:   FormatCommandLabel(s, cmd, lang),
					Score:   math.Round(sc*100) / 100,
					Reasons: rb.Render(lang),
				})
			}
		}
	}

	sort.SliceStable(recs, func(i, j int) bool {
		if recs[i].Score != recs[j].Score {
			return recs[i].Score > recs[j].Score
		}
		return IntentKey(recs[i].Command) < IntentKey(recs[j].Command)
	})
	if len(recs) == 0 {
		return adv, fmt.Errorf("no legal action draft options")
	}
	if limit > 0 && len(recs) > limit {
		recs = recs[:limit]
	}
	adv.Recommendations = recs
	return adv, nil
}

// mechDraftVariantValue provides a principled, rules-grounded variant valuation
// for H2-Mech when T2 empirical 2.2 priors are not yet active (ModeMask=0 or uncovered mode).
// Uses map geometry (water/rock/special) and real Marine variant rules — zero legacy weights.
func mechDraftVariantValue(ac game.ActionCard, p *game.Player, geo *MapBitGeometry, nPlayers int) float64 {
	waterCnt := 0
	rockCnt := 0
	if geo != nil {
		waterCnt = bits.OnesCount64(uint64(geo.WaterMask))
		rockCnt = bits.OnesCount64(uint64(geo.RockMask))
	}
	terrainDensity := float64(waterCnt+rockCnt) / 14.0
	spID := game.MapSpecialForPlayer(p).ID
	mpBoost := 0.0
	if nPlayers >= 3 {
		mpBoost = 0.25
	}

	switch ac.Kind {
	case "cards":
		switch ac.Variant {
		case 1: // No mandatory discard -> pure +1 card economy
			return 2.55
		case 2: // Digging 1/2 before draw/snap -> strong display refresh
			return 2.45 + mpBoost
		case 3: // Snap at 3 / double snap at 5 II -> strong display control
			return 2.75 + 0.5*mpBoost
		case 4: // Clever after cards (free when II) -> strong action-tempo control
			return 2.85
		}
	case "association":
		switch ac.Variant {
		case 1: // Reputation/flexibility bonus
			return 2.35
		case 2: // I: hire worker at 5, II: extra workers discount strength
			return 2.90
		case 3: // Lower-strength task grants +1 X token
			return 2.70
		case 4: // I: determination at 5, II: take card instead of donate
			return 2.65
		}
	case "animals":
		switch ac.Variant {
		case 1: // Waive 1 prerequisite once per action
			return 2.60
		case 2: // Marine hunter 4/6 after animals -> card engine
			return 2.75
		case 3: // Pay 2 -> +1 appeal / reputation
			return 2.40
		case 4: // Mark display card & +1 rep on play
			return 2.45 + 0.5*mpBoost
		}
	case "build":
		switch ac.Variant {
		case 1: // Extra pavilion (3/2 money)
			return 2.35
		case 2: // Extra kiosk (3/2 money) -> strong income engine
			v := 2.75 + 0.4*mpBoost
			if spID == "silver_lake" || spID == "park_restaurant" {
				v += 0.30
			}
			return v
		case 3: // +1 build strength budget & duplicate enclosures on II
			return 2.65
		case 4: // Cover 1 water/rock hex (+2 money when II) -> shines on high-terrain maps
			return 2.15 + 0.55*clampF(terrainDensity, 0, 1.5)
		}
	case "sponsors":
		switch ac.Variant {
		case 1: // X <-> money/rep exchange before/after
			return 2.55
		case 2: // +3 / +5 bonus money on first income
			return 2.70
		case 3: // Discard for +4 money or -2 sponsor level
			return 2.60
		case 4: // Discard to snap/play paid sponsor
			return 2.30
		}
	}
	return 2.0
}

func mechDraftPairSynergy(a, b game.ActionCard) float64 {
	// Complementary tempo + economy + card-flow pairs.
	pairKey := a.Kind + ":" + b.Kind
	if a.Kind > b.Kind {
		pairKey = b.Kind + ":" + a.Kind
	}
	syn := 0.0
	switch pairKey {
	case "association:cards", "animals:cards", "animals:build", "association:build":
		syn += 0.35
	case "build:sponsors", "animals:sponsors", "cards:sponsors":
		syn += 0.25
	default:
		syn += 0.15
	}
	// Specific mechanical synergies:
	// cards_4 (clever) pairs nicely with high-impact slot-5 actions (association_2/4, animals_2).
	if (a.Kind == "cards" && a.Variant == 4) || (b.Kind == "cards" && b.Variant == 4) {
		syn += 0.20
	}
	// association_3 (+X) + sponsors_1 (X<->money/rep) or build_3 (extra budget).
	if (a.Kind == "association" && a.Variant == 3 && b.Kind == "sponsors" && b.Variant == 1) ||
		(b.Kind == "association" && b.Variant == 3 && a.Kind == "sponsors" && a.Variant == 1) {
		syn += 0.25
	}
	return syn
}

func draftWarnings(useT2, isEn bool) []string {
	if isEn {
		if useT2 {
			return []string{"Arkos-H2 Action Draft using Arkos 2.2 empirical T2 priors (viewer packet only, zero hidden info)."}
		}
		return []string{"Arkos-H2-Mech Action Draft using rule-grounded variant & map mechanics (viewer packet only, zero hidden info)."}
	}
	if useT2 {
		return []string{"Arkos-H2 行动卡轮抽：基于 Arkos 2.2 实证先验 T2（仅读取己方轮抽包，零暗信息）。"}
	}
	return []string{"Arkos-H2-Mech 行动卡轮抽：基于海洋变体规则与地图机制（仅读取己方轮抽包，零暗信息）。"}
}

func draftEvalBoundaryNote(useT2 bool, round int, isEn bool) string {
	if isEn {
		if useT2 {
			return fmt.Sprintf("Draft R%d scored by Arkos 2.2 T2 matrix (zero hidden info).", round)
		}
		return fmt.Sprintf("Draft R%d scored by H2-Mech variant & map mechanics (Phase A/bootstrap; zero hidden info).", round)
	}
	if useT2 {
		return fmt.Sprintf("第 %d 轮轮抽使用 Arkos 2.2 实证矩阵 T2（零暗信息）。", round)
	}
	return fmt.Sprintf("第 %d 轮轮抽使用 H2-Mech 变体与地图机制评估（零暗信息）。", round)
}

func draftR3Note(a, b string, isEn bool) string {
	if isEn {
		return fmt.Sprintf("Final distinct-category pair (%s + %s) maximizing combined map fit and synergy.", a, b)
	}
	return fmt.Sprintf("最终双类别组合（%s + %s），兼顾地图适配与协同效应。", a, b)
}

// isSetupKeepDecision reports whether state m is currently asking viewer for the
// opening hand keep decision (8-choose-4 or Map 14 Lagoon 9-choose-5).
func isSetupKeepDecision(m *game.State, viewer int) bool {
	if m == nil || m.Phase != "setup" || len(m.Pending) == 0 {
		return false
	}
	q := m.Pending[0]
	return q.Player == viewer && q.Kind == "keep" && q.Count > 0 && q.Count < len(m.Players[viewer].Hand)
}

// adviseSetupKeep implements M1 Stage-1 full enumeration (all 70 or 126 combos, 0 Clone)
// followed by Stage-2 Top-12 RT-22 seat-symmetrized canonical proxy evaluation.
// If forcedCmd != nil (from AnalyzeStep), it is guaranteed to be evaluated in Stage 2
// on the exact same pipeline without ever being pruned.
func adviseSetupKeep(
	ctx context.Context,
	m *game.State,
	viewer, limit int,
	known map[string]bool,
	cfg PresetConfig,
	vn *ValueNet,
	priors *Priors,
	modeBit uint32,
	lang string,
	forcedCmd *game.Command,
) (game.Advice, *game.StrategyRecommendation, error) {
	isEn := isEnglishLang(lang)
	p := &m.Players[viewer]
	keepCount := m.Pending[0].Count
	hand := p.Hand
	geo := GeometryForMap(p.MapID)
	tempo := ComputeTempo(m, viewer)
	useNet := vn != nil && vn.SupportsMode(modeBit) && cfg.ResAlpha > 0 && cfg.ResClampVP > 0
	useT1 := priors != nil && priors.SupportsMode(modeBit)

	// Enumerate ALL combinations C(len(hand), keepCount) — 70 for 8-choose-4, 126 for Map 14 9-choose-5.
	combos := make([][]string, 0, 128)
	var walk func(start int, cur []string)
	walk = func(start int, cur []string) {
		if len(cur) == keepCount {
			cp := make([]string, keepCount)
			copy(cp, cur)
			combos = append(combos, cp)
			return
		}
		need := keepCount - len(cur)
		for i := start; i <= len(hand)-need; i++ {
			walk(i+1, append(cur, hand[i]))
		}
	}
	walk(0, nil)

	// Precompute per-card opening scores (0 Clone).
	cardScores := make(map[string]float64, len(hand))
	cardDefs := make(map[string]game.Definition, len(hand))
	cardEval := make(map[string]CardEvalDetail, len(hand))
	for _, id := range hand {
		ce := EvaluateCardInContext(m, viewer, id, geo, tempo, priors, modeBit)
		cardEval[id] = ce
		sc := ce.NetVP
		if useT1 {
			cp := priors.CardPriorFor(id, m.Ruleset == "marine", modeBit)
			// Use unconfounded empirical KeepRate (centered at 0.50) rather than raw
			// kept-minus-discarded V_obs difference (which suffers selection collider bias
			// on 98-100%-kept S-tier cards).
			sc += (float64(cp.KeepRate) - 0.50) * 6.5
		}
		cardScores[id] = sc
		if d, err := game.RulesDefinition(m.Ruleset, id); err == nil {
			cardDefs[id] = d
		}
	}

	// Precompute starting action slot positions (slot 1..5).
	slotOf := make(map[string]int, 5)
	for i, ac := range p.Actions {
		slotOf[ac.Kind] = i + 1
	}

	// Precompute public base project & starting objective tag affinities.
	wantedTags := map[string]float64{}
	for _, proj := range m.Projects {
		if pd, err := game.RulesDefinition(m.Ruleset, proj.ID); err == nil && pd.Project.Condition.Tag != "" {
			wantedTags[CanonicalTag(pd.Project.Condition.Tag)] += 1.0
		}
	}
	for _, objID := range p.Objectives {
		if od, err := game.RulesDefinition(m.Ruleset, objID); err == nil && od.Final.Metric.Tag != "" {
			wantedTags[CanonicalTag(od.Final.Metric.Tag)] += 0.85
		}
	}

	// Stage 1: score every combination in pure memory (0 Clone).
	type scoredCombo struct {
		cards  []string
		stage1 float64
		cmd    game.Command
		forced bool
	}
	var forcedKey uint64
	if forcedCmd != nil {
		fc := *forcedCmd
		fc.ConfirmTurn = true
		forcedKey = IntentKey(fc)
	}

	allScored := make([]scoredCombo, 0, len(combos))
	for _, cards := range combos {
		s1 := scoreSetupComboStage1(m, p, cards, cardScores, cardDefs, cardEval, slotOf, wantedTags)
		cmd := game.Command{Kind: "choice", Player: viewer, Cards: cards, ConfirmTurn: true}
		allScored = append(allScored, scoredCombo{
			cards:  cards,
			stage1: s1,
			cmd:    cmd,
			forced: forcedCmd != nil && IntentKey(cmd) == forcedKey,
		})
	}

	sort.SliceStable(allScored, func(i, j int) bool {
		if allScored[i].stage1 != allScored[j].stage1 {
			return allScored[i].stage1 > allScored[j].stage1
		}
		return IntentKey(allScored[i].cmd) < IntentKey(allScored[j].cmd)
	})

	// Pick Top-12 for Stage-2 canonical symmetrized proxy evaluation (+ forcedCmd if outside Top-12).
	topN := min(12, len(allScored))
	stage2List := make([]scoredCombo, 0, topN+1)
	forcedIncluded := false
	for i := 0; i < topN; i++ {
		stage2List = append(stage2List, allScored[i])
		if allScored[i].forced {
			forcedIncluded = true
		}
	}
	if forcedCmd != nil && !forcedIncluded {
		for i := topN; i < len(allScored); i++ {
			if allScored[i].forced {
				stage2List = append(stage2List, allScored[i])
				break
			}
		}
		// Fallback if forcedCmd used a non-standard order or custom card slice.
		if len(stage2List) == topN {
			fc := *forcedCmd
			fc.ConfirmTurn = true
			stage2List = append(stage2List, scoredCombo{
				cards:  append([]string{}, fc.Cards...),
				stage1: scoreSetupComboStage1(m, p, fc.Cards, cardScores, cardDefs, cardEval, slotOf, wantedTags),
				cmd:    fc,
				forced: true,
			})
		}
	}

	// Stage 2: Apply + RT-22 Seat-Symmetrized Canonical Proxy Evaluation!
	// Guarantees P0 (who sees opponents with 8 cards) and last seat (who sees opponents
	// with 4 cards) evaluate identical hands with bit-for-bit identical scores!
	// Under Path B, evaluates both H2-Mech anchor M_k and non-saturating Arkos 2.2
	// margin N_k (FrameSetupKeep RT-22 symmetrized), applying zero-double-counting
	// bounded relative residual fusion anchored at the best-Mech Stage-2 combo.
	type stage2Eval struct {
		sc      scoredCombo
		mechVP  float64
		netMgn  float64
		winProb float64
		hasWin  bool
		resVP   float64
		total   float64
	}
	evals := make([]stage2Eval, 0, len(stage2List))
	refIdx := -1
	for _, sc := range stage2List {
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				return game.Advice{}, nil, err
			}
		}
		after, err := game.Apply(m, sc.cmd)
		if err != nil {
			continue
		}
		proxy := symmetrizeSetupProxy(after, viewer)
		mechVP := 0.50*EvalLeafMech(proxy, viewer, known, priors, modeBit) + 0.50*(sc.stage1*0.55)
		ev := stage2Eval{
			sc:     sc,
			mechVP: mechVP,
			total:  mechVP,
		}
		if useNet {
			phi := ExtractPhiV2(proxy, viewer, PhiV2Options{
				FrameType:       FrameSetupKeep,
				KnownCards:      known,
				SymmetrizeSetup: true,
			})
			w, mgn, _ := vn.Eval(&phi)
			ev.netMgn = float64(mgn)
			ev.winProb = 0.5 * (float64(w) + 1.0)
			ev.hasWin = true
		}
		curIdx := len(evals)
		evals = append(evals, ev)
		if refIdx < 0 || ev.mechVP > evals[refIdx].mechVP ||
			(ev.mechVP == evals[refIdx].mechVP && IntentKey(ev.sc.cmd) < IntentKey(evals[refIdx].sc.cmd)) {
			refIdx = curIdx
		}
	}

	if useNet && refIdx >= 0 && len(evals) > 1 {
		// SetupKeep has high 1.80B fidelity (~84% argmax, R2_delta~0.68): allow up to
		// min(0.55, 1.8*ResAlpha) bounded at max(ResClampVP, 5.0) VP around best-Mech ref.
		alphaSK := clampF(cfg.ResAlpha*1.8, 0, 0.55)
		clampSK := max(cfg.ResClampVP, 5.0)
		mRef := evals[refIdx].mechVP
		nRef := evals[refIdx].netMgn
		for i := range evals {
			rVP := computeBoundedResidual(evals[i].mechVP, mRef, evals[i].netMgn, nRef, alphaSK, clampSK, cfg.ResScale)
			evals[i].resVP = rVP
			evals[i].total = evals[i].mechVP + rVP
		}
	}

	recs := make([]game.StrategyRecommendation, 0, len(evals))
	var forcedRec *game.StrategyRecommendation
	for _, ev := range evals {
		lbl := FormatCommandLabel(m, ev.sc.cmd, lang)
		rb := ReasonBundle{
			Immediate: lbl,
			Closure:   setupKeepClosureNote(ev.sc.cards, cardDefs, isEn),
			Boundary:  setupKeepBoundaryNote(useNet, ev.winProb, ev.hasWin, len(combos), isEn),
		}
		rec := game.StrategyRecommendation{
			Command: ev.sc.cmd,
			Label:   lbl,
			Score:   math.Round(ev.total*100) / 100,
			Reasons: rb.Render(lang),
		}
		if ev.sc.forced {
			rCopy := rec
			forcedRec = &rCopy
		}
		recs = append(recs, rec)
	}

	sort.SliceStable(recs, func(i, j int) bool {
		if recs[i].Score != recs[j].Score {
			return recs[i].Score > recs[j].Score
		}
		return IntentKey(recs[i].Command) < IntentKey(recs[j].Command)
	})
	if len(recs) == 0 {
		return game.Advice{}, nil, fmt.Errorf("no legal setup keep candidates")
	}
	if limit > 0 && len(recs) > limit {
		recs = recs[:limit]
	}

	method := Version + "-mech"
	if useNet {
		method = Version + "-hybrid"
	}
	adv := game.Advice{
		Player:          viewer,
		Turn:            m.Turn,
		Method:          method,
		Recommendations: recs,
		Warnings:        engineWarnings(useNet, len(m.Players) == 1, isEn),
	}
	return adv, forcedRec, nil
}

func scoreSetupComboStage1(
	m *game.State,
	p *game.Player,
	cards []string,
	cardScores map[string]float64,
	cardDefs map[string]game.Definition,
	cardEval map[string]CardEvalDetail,
	slotOf map[string]int,
	wantedTags map[string]float64,
) float64 {
	sum := 0.0
	playableOpeners := 0
	affordableAnimals := 0
	playableSponsors := 0
	projectCards := 0
	tagCounts := map[string]int{}
	totalEarlyCost := 0

	spSlot := slotOf["sponsors"]
	buildSlot := slotOf["build"]

	for _, id := range cards {
		sum += cardScores[id]
		d, ok := cardDefs[id]
		if !ok {
			continue
		}
		ce := cardEval[id]
		switch d.Kind {
		case "animal":
			for _, t := range d.Animal.Tags {
				tagCounts[CanonicalTag(t)]++
			}
			// Check turn 1-2 playability under 25 starting money.
			totalCost := ce.EffectiveCost + 2*d.Animal.Size
			if ce.CondsMet && d.Animal.Standard && d.Animal.Size <= 4 && totalCost <= 25 {
				affordableAnimals++
				playableOpeners++
				totalEarlyCost += totalCost
				// Extra curve fit if Build is in slot 4 or 5 for quick turn-1 build!
				if buildSlot >= 4 && d.Animal.Size <= buildSlot {
					sum += 0.9
				}
			} else if !ce.CondsMet && len(d.Animal.Requirements) >= 2 {
				sum -= 0.7 // Heavy multi-requirement brick in opening hand
			}
		case "sponsor":
			for t, cnt := range d.Sponsor.ProvidedIcons {
				tagCounts[CanonicalTag(t)] += cnt
			}
			effLvl := game.EffectiveSponsorLevel(p, d)
			if ce.CondsMet && ce.Realizable && effLvl <= 5 {
				playableSponsors++
				playableOpeners++
				// High-slot starting Sponsors card plays an opening sponsor right away!
				if spSlot >= effLvl {
					sum += 1.25
				}
			} else if effLvl >= 6 {
				sum -= 0.8
			}
		case "project", "baseProject":
			projectCards++
			if d.Project.Condition.Tag != "" {
				// Bonus if our other kept cards share this project's tag!
				tagCounts["proj:"+CanonicalTag(d.Project.Condition.Tag)]++
			}
		}
	}

	// Opening curve balance: having at least 1-2 concrete early plays is crucial;
	// keeping 0 playable openers or 3+ conservation projects stalls opening tempo.
	if playableOpeners == 0 {
		sum -= 4.0
	} else if playableOpeners >= 2 {
		sum += 1.4
	}
	if affordableAnimals >= 1 && playableSponsors >= 1 {
		sum += 0.9
	}
	if projectCards >= 2 {
		sum -= 1.8 * float64(projectCards-1)
	}
	if totalEarlyCost > 0 && totalEarlyCost <= 25 {
		sum += 0.6
	}

	// Icon synergy with public base projects, starting objectives, and kept project cards.
	for tag, cnt := range tagCounts {
		if strings.HasPrefix(tag, "proj:") {
			rawTag := strings.TrimPrefix(tag, "proj:")
			if tagCounts[rawTag] > 0 {
				sum += 1.1 * float64(min(tagCounts[rawTag], 3))
			}
			continue
		}
		if w := wantedTags[tag]; w > 0 {
			sum += w * 0.75 * float64(min(cnt, 3))
		}
		if cnt >= 2 {
			sum += 0.45 * float64(cnt-1)
		}
	}
	return sum
}

// symmetrizeSetupProxy constructs a canonical, seat-symmetric post-setup proxy
// state for Stage-2 evaluation (fixing A-P1-2 RT-22 P0 vs last-seat asymmetry).
func symmetrizeSetupProxy(after *game.State, viewer int) *game.State {
	proxy := game.Clone(after)
	// When an earlier seat keeps 4 cards, the 6-card display has not yet been dealt from Deck,
	// whereas the last seat's keep deals 6 cards to Display. Normalize Deck length so both see
	// the exact post-display-deal deck count in PhiV2.Scalars[12].
	if len(proxy.Display) == 0 && len(proxy.Deck) >= 6 {
		proxy.Deck = proxy.Deck[6:]
	}
	proxy.Phase = "playing"
	proxy.Active = viewer
	proxy.Pending = nil
	proxy.AwaitingConfirmation = false
	proxy.Display = []string{} // Masked display: ExtractPhiV2 fills 6 x cid=0 with rep weights.
	for i := range proxy.Players {
		if i == viewer {
			continue
		}
		targetKeep := 4
		if game.MapSpecialForPlayer(&proxy.Players[i]).ID == "lagoon" {
			targetKeep = 5
		}
		if len(proxy.Players[i].Hand) > targetKeep {
			proxy.Players[i].Hand = proxy.Players[i].Hand[:targetKeep]
		} else {
			for len(proxy.Players[i].Hand) < targetKeep {
				proxy.Players[i].Hand = append(proxy.Players[i].Hand, "401")
			}
		}
	}
	return proxy
}

func setupKeepClosureNote(cards []string, defs map[string]game.Definition, isEn bool) string {
	ani, sp, pr := 0, 0, 0
	for _, id := range cards {
		if d, ok := defs[id]; ok {
			switch d.Kind {
			case "animal":
				ani++
			case "sponsor":
				sp++
			case "project", "baseProject":
				pr++
			}
		}
	}
	if isEn {
		return fmt.Sprintf("Opening mix: %d animal(s), %d sponsor(s), %d project(s); balanced for 25-money curve and starting action slots.", ani, sp, pr)
	}
	return fmt.Sprintf("起手结构：%d动物 / %d赞助商 / %d保护项目；兼顾 25 钱开局节奏、初始行动卡槽位与目标图标协同。", ani, sp, pr)
}

func setupKeepBoundaryNote(useNet bool, winProb float64, hasWin bool, totalCombos int, isEn bool) string {
	if isEn {
		if useNet && hasWin {
			return fmt.Sprintf("Evaluated all %d combinations + Top-12 seat-symmetric Stage-2 Arkos 2.2 kernel (ref %.0f%%; display masked).", totalCombos, clampF(winProb*100, 0, 100))
		}
		return fmt.Sprintf("Evaluated all %d combinations + Top-12 seat-symmetric Stage-2 H2-Mech proxy (display masked, zero hidden info).", totalCombos)
	}
	if useNet && hasWin {
		return fmt.Sprintf("全量枚举 %d 组 + Top-12 席位对称化 Arkos 2.2 核评估（参考 %.0f%%；展示区严格掩码）。", totalCombos, clampF(winProb*100, 0, 100))
	}
	return fmt.Sprintf("全量枚举 %d 组 + Top-12 席位对称化 H2-Mech 代理评估（展示区严格掩码，零暗信息）。", totalCombos)
}
