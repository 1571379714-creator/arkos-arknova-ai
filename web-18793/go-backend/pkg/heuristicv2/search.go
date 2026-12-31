package heuristicv2

import (
	"context"
	"fmt"
	"math"
	"sort"

	"arknova.training/internal/game"
)

// searchBudget enforces strict deterministic Apply caps (zero wall-clock cutoffs)
// and cooperative js/wasm yielding every YieldApplyInterval (64) Apply calls.
type searchBudget struct {
	ctx       context.Context
	used      int
	limit     int
	cancelled bool
}

func (b *searchBudget) canApply() bool {
	if b.cancelled {
		return false
	}
	if b.limit > 0 && b.used >= b.limit {
		return false
	}
	return true
}

func (b *searchBudget) apply(s *game.State, c game.Command) (*game.State, error) {
	if b.cancelled {
		return nil, context.Canceled
	}
	if b.limit > 0 && b.used >= b.limit {
		return nil, errBudgetExhausted
	}
	b.used++
	if b.used%YieldApplyInterval == 0 {
		if b.ctx != nil && b.ctx.Err() != nil {
			b.cancelled = true
			return nil, b.ctx.Err()
		}
		Yield()
		if b.ctx != nil && b.ctx.Err() != nil {
			b.cancelled = true
			return nil, b.ctx.Err()
		}
	}
	return game.Apply(s, c)
}

var errBudgetExhausted = fmt.Errorf("search apply budget exhausted")

type closureResult struct {
	state           *game.State
	closed          bool
	unknownBoundary bool
	selK            int
	selM            int
	steps           int
	venomRisk       bool
}

type validRoot struct {
	cmd       game.Command
	after     *game.State
	domKey    uint64
	xAfter    int
	prescore  float64
	boundary  bool
	selK      int
	selM      int
	venomRisk bool
	isForced  bool
}

type evaluatedRoot struct {
	cmd            game.Command
	afterImmediate *game.State
	closed         closureResult
	eval           EvalResult
	prescore       float64
	finalScore     float64
	followCmd      *game.Command
	followState    *game.State
	followDelta    float64
	followDelta3   float64
	domKey         uint64
	xAfter         int
	isForced       bool
	venomRisk      bool
}

// runTacticalSearch executes the complete M5 deterministic Two-Layer Tactical Beam
// Search (or Endgame Exact Beam when m.FinalTriggered is already true).
// When forcedCmd != nil (AnalyzeStep), forcedCmd is guaranteed to be included and
// evaluated through the exact same Layer-1/Layer-2 pipeline as the top candidates.
func runTacticalSearch(
	ctx context.Context,
	m *game.State,
	who int,
	limit int,
	known map[string]bool,
	cfg PresetConfig,
	vn *ValueNet,
	priors *Priors,
	modeBit uint32,
	lang string,
	forcedCmd *game.Command,
) (game.Advice, *game.StrategyRecommendation, error) {
	isEn := isEnglishLang(lang)
	useNet := vn != nil && vn.SupportsMode(modeBit) && cfg.ResAlpha > 0 && cfg.ResClampVP > 0
	endgameExact := m.FinalTriggered || m.Phase == "ended" || m.Phase == "scoring"
	tempoRoot := ComputeTempo(m, who)
	endgameRaceMode := !endgameExact && m.Phase == "playing" && len(m.Pending) == 0 &&
		m.Resolution == nil && !m.AwaitingConfirmation && cfg.EndgameRaceBeam > 0 && tempoRoot.MinGapToEnd <= 16
	hasActiveVenom := m.Active >= 0 && m.Active < len(m.Players) && !m.VenomSettled && !m.VenomRemovedOwn && len(game.VenomCards(&m.Players[m.Active])) > 0

	// Root candidate generation (zero-JSON deduplicated).
	cands := GenerateCandidates(m, who, known, priors, modeBit, false)
	var forcedKey uint64
	if forcedCmd != nil {
		fc := *forcedCmd
		fc.Player = who
		fc.ConfirmTurn = true
		forcedKey = IntentKey(fc)
		found := false
		for _, c := range cands {
			if IntentKey(c) == forcedKey {
				found = true
				break
			}
		}
		if !found {
			cands = append(cands, fc)
		}
	}

	budget := &searchBudget{
		ctx:   ctx,
		limit: cfg.ApplyBudget,
	}
	if budget.limit <= 0 {
		budget.limit = 320
	}

	// Phase 1: Validate roots through real Apply + S01 exhaustive DomKey dominance pruning.
	// Root validation uses its own bounded pass (yielding every 64 calls) so all legal
	// root actions are seen before Layer-1/2 allocates the main search budget.
	rootValBudget := &searchBudget{ctx: ctx, limit: max(256, len(cands)+16)}
	roots := make([]validRoot, 0, len(cands))
	bestXByDom := make(map[uint64]int, len(cands))

	var firstApplyErr error
	validateCandidateList := func(list []game.Command) {
		for _, c := range list {
			isForced := forcedCmd != nil && IntentKey(c) == forcedKey
			uncertain, sK, sM := isUncertainCommand(m, who, c, known)

			after, err := rootValBudget.apply(m, c)
			if err != nil {
				if rootValBudget.cancelled {
					return
				}
				if firstApplyErr == nil || len(c.Slots) > 0 {
					firstApplyErr = err
				}
				continue
			}
			after = game.SettleKnownGains(after, who)

			// Detect immediate venom revision obligation (strategy_stable.go alignment).
			vRisk := false
			if hasActiveVenom {
				vRisk = checkVenomRisk(after, who)
			}

			// Record DomKey & X for S01 strict dominance pruning.
			dk := DomKey(after, who, known)
			xAfter := after.Players[who].X
			if !uncertain {
				if prev, ok := bestXByDom[dk]; !ok || xAfter > prev {
					bestXByDom[dk] = xAfter
				}
			}

			// Ultra-fast O(1) pre-screening score (STRICTLY discarded at final leaf ranking per Invariant 3).
			// Scans queued mandatory Resolution.Groups gains (e.g. conservation project CP) that have
			// not yet flushed to Player tracks prior to Layer-1 closure.
			pre := quickRootPreScoreFast(m, after, who, c, known, endgameExact)
			if vRisk {
				pre -= 80.0
			}

			roots = append(roots, validRoot{
				cmd:       c,
				after:     after,
				domKey:    dk,
				xAfter:    xAfter,
				prescore:  pre,
				boundary:  uncertain,
				selK:      sK,
				selM:      sM,
				venomRisk: vRisk,
				isForced:  isForced,
			})
		}
	}

	validateCandidateList(cands)
	if rootValBudget.cancelled {
		return game.Advice{}, nil, ctx.Err()
	}

	// Safety net: if custom generator yielded 0 verified legal candidates on an unusual
	// card/input edge case, fall back to the engine's authoritative StrategyCandidatesFor.
	if len(roots) == 0 {
		fallback := game.StrategyCandidatesFor(m, who)
		rootValBudget.limit = max(rootValBudget.limit, rootValBudget.used+len(fallback)+16)
		validateCandidateList(fallback)
		if rootValBudget.cancelled {
			return game.Advice{}, nil, ctx.Err()
		}
	}

	if len(roots) == 0 {
		pKind, inKind, rAct := "", "", ""
		if len(m.Pending) > 0 {
			pKind = m.Pending[0].Kind
		}
		if m.Resolution != nil {
			rAct = m.Resolution.Action
			if m.Resolution.Input != nil {
				inKind = m.Resolution.Input.Kind
			}
		}
		return game.Advice{}, nil, fmt.Errorf("no verified legal candidate (phase=%s, pending=%d kind=%s res=%s input=%s cands=%d disp=%v firstErr=%v)", m.Phase, len(m.Pending), pKind, rAct, inKind, len(cands), m.Display, firstApplyErr)
	}

	// S01 Exhaustive Dominance Filter:
	// Prune any candidate A where another non-boundary candidate B reached the EXACT
	// same DomKey (all non-hidden State/Player/Resolution/Stack fields identical)
	// with strictly higher X (xAfter(B) > xAfter(A))!
	// Also deduplicate identical (domKey, xAfter) states keeping lowest Boost / IntentKey.
	survivors := make([]validRoot, 0, len(roots))
	seenDomExact := make(map[uint64]int, len(roots))
	for _, r := range roots {
		if !r.isForced && !r.boundary {
			if maxX, ok := bestXByDom[r.domKey]; ok && maxX > r.xAfter {
				continue // Strictly dominated: wasted X for identical post-state!
			}
			// If identical (domKey, xAfter) already kept, prefer smaller Boost (deterministic).
			if idx, dup := seenDomExact[r.domKey]; dup {
				if r.cmd.Boost < survivors[idx].cmd.Boost ||
					(r.cmd.Boost == survivors[idx].cmd.Boost && IntentKey(r.cmd) < IntentKey(survivors[idx].cmd)) {
					survivors[idx] = r
				}
				continue
			}
			seenDomExact[r.domKey] = len(survivors)
		}
		survivors = append(survivors, r)
	}

	// Sort survivors by pre-screen score (deterministic tie-break).
	sort.SliceStable(survivors, func(i, j int) bool {
		if survivors[i].prescore != survivors[j].prescore {
			return survivors[i].prescore > survivors[j].prescore
		}
		return IntentKey(survivors[i].cmd) < IntentKey(survivors[j].cmd)
	})

	// Select Top-K1 roots for Layer-1 full-action closure with cross-family diversity guarantee!
	k1 := cfg.K1
	if endgameExact && cfg.EndgameBeam > k1 {
		k1 = cfg.EndgameBeam
	} else if endgameRaceMode && cfg.EndgameRaceBeam > k1 {
		k1 = cfg.EndgameRaceBeam
	}
	if k1 <= 0 {
		k1 = 8
	}
	// If we are inside a simple sub-choice (e.g. upgrade/milestone/objective/keep/discard/effect),
	// evaluate more candidates directly since each needs very few closure Applies.
	if len(m.Pending) > 0 && k1 < 16 {
		k1 = min(len(survivors), max(k1, 16))
	}

	selectedIdx := selectDiverseRoots(survivors, k1, m, who, known)

	// Phase 2: Layer 1 — Full-Action Closure for each selected root!
	// Enforce a strict Layer-1 budget cap (l1Cap) and dynamic suffix reservation for all
	// remaining unvisited roots so earlier multi-stage roots NEVER starve roots #4..#7 to
	// 0 Applies in PresetH2Fast or starve Layer 2/3 in Balanced/Strong (P0 #2 fix).
	evalRoots := make([]evaluatedRoot, 0, len(selectedIdx))
	l1Cap := budget.limit
	if cfg.UseLayer2 && !endgameExact && len(m.Pending) == 0 && m.Resolution == nil {
		// Reserve ~45% for Layer 2 (or ~55% for Layer 2 + selective Layer 3 in h2-strong).
		l1Pct := 55
		if cfg.UseLayer3 {
			l1Pct = 45
		}
		l1Cap = max(len(selectedIdx)*4, budget.limit*l1Pct/100)
		if l1Cap > budget.limit {
			l1Cap = budget.limit
		}
	}
	perRootBudget := max(10, l1Cap/max(1, len(selectedIdx)))
	remReserve := computeLayer1RootReserves(survivors, selectedIdx, l1Cap)

	for i, idx := range selectedIdx {
		if budget.cancelled {
			return game.Advice{}, nil, ctx.Err()
		}
		r := survivors[idx]
		er := evaluatedRoot{
			cmd:            r.cmd,
			afterImmediate: r.after,
			domKey:         r.domKey,
			xAfter:         r.xAfter,
			prescore:       r.prescore,
			isForced:       r.isForced,
			venomRisk:      r.venomRisk,
		}

		if r.boundary {
			er.closed = closureResult{
				state:           r.after,
				closed:          false,
				unknownBoundary: true,
				selK:            r.selK,
				selM:            r.selM,
			}
		} else {
			rootBudget := perRootBudget
			if r.after.Resolution != nil && len(r.after.Pending) > 0 {
				// Multi-stage pending resolutions (especially Animals II strength-5 prelude:
				// animalReputation -> animalNext -> animalNext -> confirmTurn) need enough
				// closure Applies to admit animals and reach a closed leaf cleanly.
				minNeed := 24
				if r.after.Resolution.Action == "animals" && r.after.Resolution.Played == 0 {
					minNeed = 36
				}
				if rootBudget < minNeed {
					rootBudget = minNeed
				}
			}
			avail := l1Cap - budget.used - remReserve[i]
			if avail < 1 {
				avail = max(1, l1Cap-budget.used)
			}
			if rootBudget > avail {
				rootBudget = avail
			}
			subLimit := min(budget.used+rootBudget, l1Cap)
			if r.isForced && subLimit <= budget.used {
				subLimit = budget.used + 16 // Never starve forcedCmd in AnalyzeStep
			}
			subBudget := &searchBudget{ctx: ctx, used: budget.used, limit: subLimit}
			er.closed = closeActionLayer1(
				subBudget, m, r.after, who, m.Turn, r.cmd, known,
				cfg.NestedBeam, cfg.MaxDepth, endgameExact,
				vn, priors, modeBit,
			)
			budget.used = subBudget.used
			budget.cancelled = subBudget.cancelled
			if budget.cancelled {
				return game.Advice{}, nil, ctx.Err()
			}
		}

		// Re-check venom risk on the closed state as well.
		if hasActiveVenom && !er.venomRisk && checkVenomRisk(er.closed.state, who) {
			er.venomRisk = true
		}

		// Reject dead-end mandatory windows (e.g., entering animalNext/sponsorNext with
		// Played==0 and zero playable cards) unless it is the caller's forcedCmd!
		if !r.isForced && isDeadEndMandatoryWindow(er.closed.state, who) && !er.closed.closed {
			continue
		}

		// Canonical Path B leaf evaluation (H2-Mech anchor + public opp threat + endgame race + non-saturating 2.2 v_mgn).
		er.eval = evaluateLeafPathB(
			m, er.closed.state, who, r.cmd, known,
			er.closed.closed, er.closed.unknownBoundary,
			er.closed.selK, er.closed.selM,
			endgameExact, endgameRaceMode, cfg, vn, priors, modeBit,
		)
		er.finalScore = er.eval.Total
		evalRoots = append(evalRoots, er)
	}
	// If every selected root hit a dead-end (should never happen), keep the first survivor safely.
	if len(evalRoots) == 0 && len(selectedIdx) > 0 {
		r := survivors[selectedIdx[0]]
		ev := evaluateLeafPathB(m, r.after, who, r.cmd, known, false, r.boundary, r.selK, r.selM, endgameExact, endgameRaceMode, cfg, vn, priors, modeBit)
		evalRoots = append(evalRoots, evaluatedRoot{
			cmd:            r.cmd,
			afterImmediate: r.after,
			closed:         closureResult{state: r.after},
			eval:           ev,
			finalScore:     ev.Total,
			isForced:       r.isForced,
			venomRisk:      r.venomRisk,
		})
	}

	// Post-Layer-1 S01 exact dominance check on CLOSED leaf states!
	// Catches multi-step X waste where two different root commands converge to the
	// exact same closed leaf state except for X tokens.
	bestClosedX := make(map[uint64]int, len(evalRoots))
	closedDomKeys := make([]uint64, len(evalRoots))
	for i := range evalRoots {
		er := &evalRoots[i]
		if !er.closed.unknownBoundary {
			dk := DomKey(er.closed.state, who, known)
			closedDomKeys[i] = dk
			xA := er.closed.state.Players[who].X
			if prev, ok := bestClosedX[dk]; !ok || xA > prev {
				bestClosedX[dk] = xA
			}
		}
	}
	filteredRoots := make([]evaluatedRoot, 0, len(evalRoots))
	for i, er := range evalRoots {
		if !er.isForced && !er.closed.unknownBoundary {
			if maxX, ok := bestClosedX[closedDomKeys[i]]; ok && maxX > er.closed.state.Players[who].X {
				continue // Strictly dominated after full closure!
			}
		}
		filteredRoots = append(filteredRoots, er)
	}
	if len(filteredRoots) > 0 {
		evalRoots = filteredRoots
	}

	// Path B Zero-Double-Counting Bounded Relative Residual Fusion:
	//   Score(k) = M_k + clamp(alpha * (scale*(N_k - N_ref) - (M_k - M_ref)), -C, +C)
	// Anchored at the highest-M_k non-endgame root (deterministic IntentKey tie-break) so
	// AnalyzeStep preserves Gap==0 invariance and neural outliers are strictly capped to +-C VP.
	if useNet && !endgameExact && len(evalRoots) > 1 {
		refIdx := -1
		for i := range evalRoots {
			if evalRoots[i].eval.IsEndgame || !evalRoots[i].eval.UsedValueNet {
				continue
			}
			if refIdx < 0 || evalRoots[i].eval.MechVP > evalRoots[refIdx].eval.MechVP ||
				(evalRoots[i].eval.MechVP == evalRoots[refIdx].eval.MechVP && IntentKey(evalRoots[i].cmd) < IntentKey(evalRoots[refIdx].cmd)) {
				refIdx = i
			}
		}
		if refIdx >= 0 {
			mRef := evalRoots[refIdx].eval.MechVP
			nRef := netMarginScore(evalRoots[refIdx].eval)
			for i := range evalRoots {
				if evalRoots[i].eval.IsEndgame || !evalRoots[i].eval.UsedValueNet {
					continue
				}
				mK := evalRoots[i].eval.MechVP
				nK := netMarginScore(evalRoots[i].eval)
				resVP := computeBoundedResidual(mK, mRef, nK, nRef, cfg.ResAlpha, cfg.ResClampVP, cfg.ResScale)
				evalRoots[i].eval.NetResidual = resVP
				evalRoots[i].eval.Total = mK + resVP
				evalRoots[i].finalScore = evalRoots[i].eval.Total
			}
		}
	}

	// Sort by Layer-1 fused evaluation before selecting Top-K2 for Layer 2.
	sort.SliceStable(evalRoots, func(i, j int) bool {
		if evalRoots[i].finalScore != evalRoots[j].finalScore {
			return evalRoots[i].finalScore > evalRoots[j].finalScore
		}
		return IntentKey(evalRoots[i].cmd) < IntentKey(evalRoots[j].cmd)
	})

	// Phase 3: Layer 2 — Short-Horizon 2-Turn Beam Search with Zero-Sum Drift Correction,
	// Milestone/Upgrade priority expansion, Endgame Race comparison, & DomKey transposition cache!
	l2EvalCache := make(map[uint64]EvalResult, 64)
	if cfg.UseLayer2 && cfg.Beta > 0 && cfg.K2 > 0 && cfg.B2 > 0 && !endgameExact &&
		m.Phase == "playing" && len(m.Pending) == 0 && m.Resolution == nil && !m.AwaitingConfirmation {
		l2Indices := selectLayer2Roots(evalRoots, m, who, cfg.K2)
		for _, idx := range l2Indices {
			if budget.cancelled {
				return game.Advice{}, nil, ctx.Err()
			}
			er := &evalRoots[idx]
			s1 := er.closed.state
			// Invariant 5: if s1 triggered endgame, ended, hit unknownBoundary, or is inBreak,
			// force beta = 0 so terminal and non-terminal candidates remain strictly co-scaled!
			if !er.closed.closed || er.closed.unknownBoundary || s1 == nil ||
				s1.FinalTriggered || s1.Phase != "playing" || s1.InBreak ||
				len(s1.Pending) > 0 || s1.Resolution != nil {
				continue
			}
			if !budget.canApply() && !er.isForced {
				break
			}
			followCmd, followState, adj := searchLayer2Followup(
				budget, s1, who, er.eval, known,
				cfg, endgameRaceMode, cfg.B2, l2EvalCache, vn, priors, modeBit,
			)
			if budget.cancelled {
				return game.Advice{}, nil, ctx.Err()
			}
			if followCmd != nil {
				synergy := clampF(adj, 0.0, 12.0)
				er.followCmd = followCmd
				er.followState = followState
				er.followDelta = synergy
				if synergy > 0 {
					er.finalScore = er.eval.Total + cfg.Beta*synergy
				}
			}
		}

		// Phase 4 (h2-strong): Selective Layer-3 own 3rd-turn combo probe on Top-2 roots
		// (plus forcedCmd for AnalyzeStep same-horizon invariance), reusing DomKey cache.
		if cfg.UseLayer3 && budget.limit-budget.used >= 40 {
			l3Candidates := make([]int, 0, 3)
			pickedL3 := make(map[int]bool, 3)
			for i := range evalRoots {
				if evalRoots[i].isForced && isCleanContinuationState(evalRoots[i].followState) {
					pickedL3[i] = true
					l3Candidates = append(l3Candidates, i)
				}
			}
			order := make([]int, len(evalRoots))
			for i := range evalRoots {
				order[i] = i
			}
			sort.SliceStable(order, func(a, b int) bool {
				ia, ib := order[a], order[b]
				if evalRoots[ia].finalScore != evalRoots[ib].finalScore {
					return evalRoots[ia].finalScore > evalRoots[ib].finalScore
				}
				return IntentKey(evalRoots[ia].cmd) < IntentKey(evalRoots[ib].cmd)
			})
			topAdded := 0
			for _, idx := range order {
				if topAdded >= 2 {
					break
				}
				if !isCleanContinuationState(evalRoots[idx].followState) {
					continue
				}
				topAdded++
				if !pickedL3[idx] {
					pickedL3[idx] = true
					l3Candidates = append(l3Candidates, idx)
				}
			}
			for _, idx := range l3Candidates {
				if budget.cancelled || (!budget.canApply() && !evalRoots[idx].isForced) {
					break
				}
				er := &evalRoots[idx]
				s2 := er.followState
				subLim := min(budget.used+24, budget.limit)
				if er.isForced && subLim <= budget.used {
					subLim = budget.used + 20
				}
				subB := &searchBudget{ctx: ctx, used: budget.used, limit: subLim}
				ev2Ref := evaluateLeafPathB(er.closed.state, s2, who, *er.followCmd, known, true, false, 0, 0, false, endgameRaceMode, cfg, vn, priors, modeBit)
				_, _, adj3 := searchLayer2Followup(
					subB, s2, who, ev2Ref, known,
					cfg, endgameRaceMode, 3, l2EvalCache, vn, priors, modeBit,
				)
				budget.used = subB.used
				budget.cancelled = subB.cancelled
				if budget.cancelled {
					return game.Advice{}, nil, ctx.Err()
				}
				syn3 := clampF(adj3, 0.0, 8.0)
				if syn3 > 0 {
					er.followDelta3 = syn3
					er.finalScore += 0.22 * cfg.Beta * syn3
				}
			}
		}
	}

	// Build final StrategyRecommendation list with S10 4-layer bilingual explanations.
	evalModeNote := mechModeLabel(len(m.Players) == 1, isEn)
	recs := make([]game.StrategyRecommendation, 0, len(evalRoots))
	venomRevKeys := make(map[uint64]bool)
	var forcedRec *game.StrategyRecommendation

	for _, er := range evalRoots {
		lbl := FormatCommandLabel(m, er.cmd, lang)
		reasons := buildTransitionSummary(
			m, er.closed.state, who, er.cmd, er.closed.steps,
			er.followCmd, er.followDelta+0.22*er.followDelta3, er.closed.unknownBoundary,
			evalModeNote, er.eval.WinPct, er.eval.UsedValueNet, er.eval.NetResidual, er.eval.OppThreatVP, lang,
		)
		if er.venomRisk {
			venomRevKeys[IntentKey(er.cmd)] = true
			if isEn {
				reasons = append(reasons, "[Venom] This move leaves an unpayable venom obligation requiring turn revision; non-revision legal moves are ranked ahead.")
			} else {
				reasons = append(reasons, "【毒液修订提示】本次结算将要求毒液修订；保留合法选项但优先排在无需修订的替代项之后。")
			}
		}
		rec := game.StrategyRecommendation{
			Command: er.cmd,
			Label:   lbl,
			Score:   math.Round(er.finalScore*100) / 100,
			Reasons: reasons,
		}
		if er.isForced {
			cp := rec
			forcedRec = &cp
		}
		recs = append(recs, rec)
	}

	// Final deterministic ranking: score descending, IntentKey ascending tie-break.
	sort.SliceStable(recs, func(i, j int) bool {
		if recs[i].Score != recs[j].Score {
			return recs[i].Score > recs[j].Score
		}
		return IntentKey(recs[i].Command) < IntentKey(recs[j].Command)
	})

	// Protect Sponsor-4 before-window prefixes (matches engine safety contract).
	game.ProtectSponsorFourBefore(m, who, recs)

	// Demote venom-revision candidates strictly behind all non-revision legal candidates.
	if len(venomRevKeys) > 0 {
		sort.SliceStable(recs, func(i, j int) bool {
			ri := venomRevKeys[IntentKey(recs[i].Command)]
			rj := venomRevKeys[IntentKey(recs[j].Command)]
			return !ri && rj
		})
	}

	if limit > 0 && len(recs) > limit {
		recs = recs[:limit]
	}

	method := Version + "-mech"
	if useNet {
		method = Version + "-hybrid"
	} else if len(m.Players) == 1 {
		method = Version + "-solo"
	}
	adv := game.Advice{
		Player:          who,
		Turn:            m.Turn,
		Method:          method,
		Recommendations: recs,
		Warnings:        engineWarnings(useNet, len(m.Players) == 1, isEn),
	}
	return adv, forcedRec, nil
}

// closeActionLayer1 deterministically closes all nested stages of the current action
// (ResolutionStack, milestones, break settlement across all seats) within budget.
func closeActionLayer1(
	budget *searchBudget,
	root, start *game.State,
	who, rootTurn int,
	rootCmd game.Command,
	known map[string]bool,
	beamWidth, maxDepth int,
	endgameExact bool,
	vn *ValueNet,
	priors *Priors,
	modeBit uint32,
) closureResult {
	if beamWidth <= 0 {
		beamWidth = 2
	}
	if maxDepth <= 0 {
		maxDepth = 10
	}

	type node struct {
		s        *game.State
		steps    int
		boundary bool
		selK     int
		selM     int
		score    float64
	}

	isClosed := func(s *game.State) bool {
		if s.Phase == "ended" || s.Phase == "exerciseComplete" {
			return true
		}
		if s.Resolution == nil && len(s.ResolutionStack) == 0 && !s.AwaitingConfirmation && !s.InBreak {
			if game.DecisionPlayer(s) != who || (s.Turn > rootTurn && len(s.Pending) == 0) {
				return true
			}
		}
		return false
	}

	// Under Path B, H2-Mech is the rock-solid nested closure anchor (zero neural Goodharting
	// during intermediate unclosed beams; final closed leaves get bounded 2.2 residual fusion).
	scoreNode := func(s *game.State) float64 {
		if endgameExact {
			return game.ProjectedFinalScore(s, who, known)
		}
		return EvalLeafMech(s, who, known, priors, modeBit)
	}
	scoreClosed := func(s *game.State) float64 {
		if endgameExact {
			return game.ProjectedFinalScore(s, who, known)
		}
		return EvalLeafMech(s, who, known, priors, modeBit)
	}
	scoreBoundary := func(s *game.State, sK, sM int) float64 {
		base := scoreNode(s)
		if sK > sM && sM > 0 && priors != nil {
			base += float64(priors.SelBonus(sK, sM))
		}
		return base
	}

	// Helper: deterministically settle opponent break discards using distinct neutral dummies!
	settleBreakOpponents := func(s *game.State) *game.State {
		for guard := 0; guard < 8 && s.InBreak && len(s.Pending) > 0; guard++ {
			q := s.Pending[0]
			if q.Player == who {
				break
			}
			opp := &s.Players[q.Player]
			var cmd game.Command
			switch q.Kind {
			case "discard":
				if q.Count > len(opp.Hand) {
					return s
				}
				// Distinct neutral dummies assigned by StableObservationModelFast guarantee legality!
				disc := make([]string, q.Count)
				copy(disc, opp.Hand[:q.Count])
				cmd = game.Command{Kind: "choice", Player: q.Player, Cards: disc, ConfirmTurn: true}
			case "effect":
				if s.Resolution != nil && len(s.Resolution.Groups) > 0 && len(s.Resolution.Groups[0]) > 0 {
					cmd = game.Command{Kind: "choice", Player: q.Player, Choice: s.Resolution.Groups[0][0].ID, ConfirmTurn: true}
				} else {
					return s
				}
			default:
				return s
			}
			next, err := budget.apply(s, cmd)
			if err != nil {
				return s
			}
			s = game.SettleKnownGains(next, who)
		}
		return s
	}

	startSettled := settleBreakOpponents(start)
	if isClosed(startSettled) {
		return closureResult{state: startSettled, closed: true}
	}

	beam := []node{{s: startSettled, score: scoreNode(startSettled)}}
	var bestClosed *node
	var bestBoundary *node
	var bestUnexpanded *node

	for depth := 0; depth < maxDepth && len(beam) > 0 && budget.canApply(); depth++ {
		nextBeam := make([]node, 0, beamWidth*4)
		for _, nd := range beam {
			cur := settleBreakOpponents(nd.s)
			if isClosed(cur) {
				cand := node{s: cur, steps: nd.steps, score: scoreClosed(cur)}
				if bestClosed == nil || cand.score > bestClosed.score {
					cCopy := cand
					bestClosed = &cCopy
				}
				continue
			}
			if nd.boundary {
				cand := nd
				cand.s = cur
				cand.score = scoreBoundary(cur, nd.selK, nd.selM)
				if bestBoundary == nil || cand.score > bestBoundary.score {
					cCopy := cand
					bestBoundary = &cCopy
				}
				continue
			}
			if game.DecisionPlayer(cur) != who {
				// Non-break opponent interruption (e.g., pilfer victim): stop cleanly as boundary.
				cand := node{s: cur, steps: nd.steps, boundary: true, score: scoreBoundary(cur, 0, 0)}
				if bestBoundary == nil || cand.score > bestBoundary.score {
					cCopy := cand
					bestBoundary = &cCopy
				}
				continue
			}
			if cur.AwaitingConfirmation && len(cur.Pending) == 0 && cur.Resolution == nil {
				if !budget.canApply() {
					break
				}
				after, err := budget.apply(cur, game.Command{Kind: "confirmTurn", Player: who, ConfirmTurn: true})
				if err == nil {
					after = settleBreakOpponents(game.SettleKnownGains(after, who))
					if isClosed(after) {
						cand := node{s: after, steps: nd.steps + 1, score: scoreClosed(after)}
						if bestClosed == nil || cand.score > bestClosed.score {
							cCopy := cand
							bestClosed = &cCopy
						}
					} else {
						nextBeam = append(nextBeam, node{s: after, steps: nd.steps + 1, score: scoreNode(after)})
					}
				}
				continue
			}

			// Generate nested legal choices (strictly using knownCards!).
			subCands := GenerateCandidates(cur, who, known, priors, modeBit, false)
			// Omit strictly illegal Choice:"finish" when Played==0 in mandatory play windows.
			omitFinish := cur.Resolution != nil && cur.Resolution.Played == 0 && len(cur.Pending) > 0 &&
				(cur.Pending[0].Kind == "animalNext" || cur.Pending[0].Kind == "sponsorNext" ||
					cur.Pending[0].Kind == "buildNext" || cur.Pending[0].Kind == "associationNext")
			// Taper branching by depth while ALWAYS preserving terminal/control commands so
			// multi-stage closures (Animals II slot-5, Build II, Association II) close cleanly
			// in ~15-22 Applies instead of burning 45+ Applies unclosed!
			maxSub := 8
			if depth == 1 {
				maxSub = 5
			} else if depth >= 2 {
				maxSub = 4
			}
			subCands = capSubCandidates(subCands, maxSub, omitFinish)
			isAnimalRep := cur.Resolution != nil && cur.Resolution.Input != nil && cur.Resolution.Input.Kind == "animalReputation"
			animalRepGainOK := false
			expandedAny := false
			for _, sc := range subCands {
				if isAnimalRep && sc.Choice == "skip" && animalRepGainOK {
					// Free +1 Reputation strictly dominates skipping unless gaining hit unknownBoundary;
					// avoids doubling the entire downstream 2-animal closure tree!
					continue
				}
				if !budget.canApply() {
					break
				}
				uncertain, sK, sM := isUncertainCommand(cur, who, sc, known)
				if uncertain {
					expandedAny = true
					bScore := scoreBoundary(cur, sK, sM)
					nextBeam = append(nextBeam, node{
						s:        cur,
						steps:    nd.steps,
						boundary: true,
						selK:     sK,
						selM:     sM,
						score:    bScore,
					})
					continue
				}
				after, err := budget.apply(cur, sc)
				if err != nil {
					if budget.cancelled {
						return closureResult{state: start, closed: false}
					}
					continue
				}
				after = settleBreakOpponents(game.SettleKnownGains(after, who))
				expandedAny = true
				hitUnk := hasUnknownRevealedOrDisplayBlocker(after, who, known)
				if isAnimalRep && sc.Choice == "gain" && !hitUnk {
					animalRepGainOK = true
				}
				if !hitUnk && isClosed(after) {
					cand := node{s: after, steps: nd.steps + 1, score: scoreClosed(after)}
					if bestClosed == nil || cand.score > bestClosed.score {
						cCopy := cand
						bestClosed = &cCopy
					}
					continue
				}
				nScore := scoreNode(after)
				if hitUnk {
					nScore = scoreBoundary(after, 0, 0)
				}
				nextBeam = append(nextBeam, node{
					s:        after,
					steps:    nd.steps + 1,
					boundary: hitUnk,
					score:    nScore,
				})
			}
			if !expandedAny {
				cand := node{s: cur, steps: nd.steps, boundary: true, score: nd.score}
				if bestUnexpanded == nil || cand.score > bestUnexpanded.score {
					cCopy := cand
					bestUnexpanded = &cCopy
				}
			}
		}

		sort.SliceStable(nextBeam, func(i, j int) bool {
			return nextBeam[i].score > nextBeam[j].score
		})
		keepW := beamWidth
		if depth >= 1 && keepW > 1 {
			keepW = 1
		}
		if len(nextBeam) > keepW {
			nextBeam = nextBeam[:keepW]
		}
		beam = nextBeam
	}

	// Genuine unknownBoundary leaves (e.g., hunter/perception resolve with R_sel) compete
	// fairly against bestClosed on the exact canonical scale; budget-exhausted unexpanded
	// nodes only act as fallback when neither bestClosed nor bestBoundary was reached.
	if bestClosed != nil && (bestBoundary == nil || bestClosed.score >= bestBoundary.score) {
		return closureResult{state: bestClosed.s, closed: true, steps: bestClosed.steps}
	}
	if bestBoundary != nil {
		return closureResult{
			state:           bestBoundary.s,
			closed:          false,
			unknownBoundary: true,
			selK:            bestBoundary.selK,
			selM:            bestBoundary.selM,
			steps:           bestBoundary.steps,
		}
	}
	if bestUnexpanded != nil {
		return closureResult{
			state:           bestUnexpanded.s,
			closed:          false,
			unknownBoundary: true,
			selK:            bestUnexpanded.selK,
			selM:            bestUnexpanded.selM,
			steps:           bestUnexpanded.steps,
		}
	}
	if len(beam) > 0 {
		b0 := beam[0]
		return closureResult{
			state:           b0.s,
			closed:          isClosed(b0.s),
			unknownBoundary: b0.boundary,
			selK:            b0.selK,
			selM:            b0.selM,
			steps:           b0.steps,
		}
	}
	return closureResult{state: startSettled, closed: isClosed(startSettled)}
}

// searchLayer2Followup simulates our deterministic next turn from closed state s1
// (holding opponents frozen) and applies the Invariant-5 zero-sum drift correction
// Delta_opp(s1), public-competition discount gamma_race(s1, a2), Path B self-consistent
// bounded 2.2 residual anchored at s1, and DomKey transposition caching.
func searchLayer2Followup(
	budget *searchBudget,
	s1 *game.State,
	who int,
	s1Eval EvalResult,
	known map[string]bool,
	cfg PresetConfig,
	endgameRaceMode bool,
	bLimit int,
	evalCache map[uint64]EvalResult,
	vn *ValueNet,
	priors *Priors,
	modeBit uint32,
) (*game.Command, *game.State, float64) {
	if !budget.canApply() || bLimit <= 0 {
		return nil, nil, 0
	}
	future := game.Clone(s1)
	future.Active = who
	future.Phase = "playing"
	future.AwaitingConfirmation = false
	future.Pending = nil
	future.Resolution = nil
	future.ResolutionStack = nil

	cands := GenerateCandidates(future, who, known, priors, modeBit, true)
	if len(cands) == 0 {
		return nil, nil, 0
	}

	// Quick pre-screen to pick Top-bLimit diverse next-turn actions.
	useNet := vn != nil && vn.SupportsMode(modeBit) && cfg.ResAlpha > 0 && cfg.ResClampVP > 0
	type cand2 struct {
		cmd       game.Command
		after     *game.State
		pre       float64
		unk       bool
		immClosed bool
		selK      int
		selM      int
	}
	c2List := make([]cand2, 0, min(len(cands), 24))
	maxPre := min(len(cands), max(10, bLimit*4))
	famProbed := make(map[string]int, 8)
	for i := 0; i < len(cands) && len(c2List) < maxPre && budget.canApply(); i++ {
		c := cands[i]
		// Never waste Layer-2/3 budget on weak Take-X when real plays exist.
		if c.Mode == "x" && len(c2List) >= bLimit {
			continue
		}
		famKey := c.Action
		if famKey == "" {
			famKey = c.Kind
		}
		if famProbed[famKey] >= 5 && len(c2List) >= bLimit {
			continue
		}
		uncertain, sK, sM := isUncertainCommand(future, who, c, known)
		after, err := budget.apply(future, c)
		if err != nil {
			if budget.cancelled {
				return nil, nil, 0
			}
			continue
		}
		after = game.SettleKnownGains(after, who)
		famProbed[famKey]++
		immClosed := !uncertain && isClosedLeafState(future, after, who)
		pre := quickRootPreScoreFast(future, after, who, c, known, false)
		c2List = append(c2List, cand2{
			cmd:       c,
			after:     after,
			pre:       pre,
			unk:       uncertain,
			immClosed: immClosed,
			selK:      sK,
			selM:      sM,
		})
	}
	if len(c2List) == 0 {
		return nil, nil, 0
	}

	sort.SliceStable(c2List, func(i, j int) bool {
		if c2List[i].pre != c2List[j].pre {
			return c2List[i].pre > c2List[j].pre
		}
		return IntentKey(c2List[i].cmd) < IntentKey(c2List[j].cmd)
	})

	// Pick Top-bLimit with action-family diversity.
	b2 := min(bLimit, len(c2List))
	picked := make([]cand2, 0, b2)
	seenFam := map[string]bool{}
	usedIdx := map[int]bool{}
	for i, c2 := range c2List {
		if len(picked) >= b2 {
			break
		}
		fam := c2.cmd.Action
		if !seenFam[fam] {
			seenFam[fam] = true
			usedIdx[i] = true
			picked = append(picked, c2)
		}
	}
	for i, c2 := range c2List {
		if len(picked) >= b2 {
			break
		}
		if !usedIdx[i] {
			usedIdx[i] = true
			picked = append(picked, c2)
		}
	}

	// Calibrated 1-turn average VP progression drift Delta_opp(s1) (Invariant 5).
	tempo1 := ComputeTempo(s1, who)
	deltaOpp := tempo1.OppDriftVP
	if priors != nil && priors.SupportsMode(modeBit) {
		tp := priors.TempoFor(len(s1.Players), s1.Ruleset == "marine", s1.Players[who].TurnsTaken, modeBit)
		if tp.DeltaOppVP > 0 {
			deltaOpp = float64(tp.DeltaOppVP)
		}
	}

	m1 := s1Eval.MechVP
	n1 := netMarginScore(s1Eval)

	bestAdj := math.Inf(-1)
	var bestCmd *game.Command
	var bestState *game.State

	for _, c2 := range picked {
		var cl closureResult
		if c2.unk {
			cl = closureResult{state: c2.after, closed: false, unknownBoundary: true, selK: c2.selK, selM: c2.selM}
		} else if c2.immClosed {
			cl = closureResult{state: c2.after, closed: true}
		} else {
			if !budget.canApply() {
				break
			}
			subLimit := min(budget.used+14, budget.limit)
			subB := &searchBudget{ctx: budget.ctx, used: budget.used, limit: subLimit}
			cl = closeActionLayer1(subB, future, c2.after, who, future.Turn, c2.cmd, known, 1, 6, false, vn, priors, modeBit)
			budget.used = subB.used
			budget.cancelled = subB.cancelled
			if budget.cancelled {
				return nil, nil, 0
			}
		}

		// DomKey transposition cache for closed follow-up leaves (zero duplicate Eval!).
		var ev2 EvalResult
		var cached bool
		var dk uint64
		if evalCache != nil && cl.closed && !cl.unknownBoundary && cl.state != nil {
			dk = DomKey(cl.state, who, known)
			ev2, cached = evalCache[dk]
		}
		if !cached {
			ev2 = evaluateLeafPathB(
				future, cl.state, who, c2.cmd, known,
				cl.closed, cl.unknownBoundary, cl.selK, cl.selM,
				false, endgameRaceMode, cfg, vn, priors, modeBit,
			)
			if evalCache != nil && dk != 0 {
				evalCache[dk] = ev2
			}
		}

		dM := ev2.MechVP - m1
		fusedGain := dM
		if useNet && !ev2.IsEndgame && ev2.UsedValueNet && s1Eval.UsedValueNet {
			dN := netMarginScore(ev2) - n1
			fusedGain = dM + computeBoundedResidual(dM, 0, dN, 0, cfg.ResAlpha, cfg.ResClampVP*0.75, cfg.ResScale)
		}
		gamma := RaceDiscount(s1, who, c2.cmd)
		adj := gamma * (fusedGain - deltaOpp)
		if adj > bestAdj {
			bestAdj = adj
			cp := c2.cmd
			bestCmd = &cp
			if cl.closed && !cl.unknownBoundary {
				bestState = cl.state
			} else {
				bestState = nil
			}
		}
	}
	if bestCmd == nil || math.IsInf(bestAdj, -1) {
		return nil, nil, 0
	}
	return bestCmd, bestState, bestAdj
}

func netMarginScore(ev EvalResult) float64 {
	return float64(ev.Margin) + float64(ev.RHex) + float64(ev.RSel)
}

func isCleanContinuationState(s *game.State) bool {
	return s != nil && !s.FinalTriggered && s.Phase == "playing" && !s.InBreak &&
		len(s.Pending) == 0 && s.Resolution == nil
}

// evaluateLeafPathB evaluates a closed or boundary leaf under Path B:
//   - Endgame Exact (ONLY when root.FinalTriggered already true, OR leaf ended): exact known VP.
//   - Non-endgame: principled VP-equivalent H2-Mech anchor (+ optional public opponent threat
//     probe + optional Endgame Race cross-now adjustment), plus non-saturating Arkos 2.2
//     ValueNet v_mgn and calibrated v_win WinPct when ModeMask & ResAlpha > 0 are active.
//     Root-anchored bounded residual fusion runs once across all siblings in runTacticalSearch
//     so zero double-counting holds identically across every candidate.
func evaluateLeafPathB(
	root, leaf *game.State,
	who int,
	rootCmd game.Command,
	known map[string]bool,
	isClosed bool,
	hitBoundary bool,
	selK, selM int,
	rootFinalTriggered bool,
	endgameRaceMode bool,
	cfg PresetConfig,
	vn *ValueNet,
	priors *Priors,
	modeBit uint32,
) EvalResult {
	res := EvalResult{
		ModeBit:         modeBit,
		UnknownBoundary: hitBoundary,
	}
	if leaf == nil {
		return res
	}

	// Strictly bounded selection residual R_sel in [0, 1.2] VP (0 unless hitBoundary && k > m).
	var rSel float32
	if hitBoundary && selK > selM && selM > 0 {
		if priors != nil {
			rSel = priors.SelBonus(selK, selM)
		}
	}
	res.RSel = rSel

	// Invariant 3 Endgame Exact Takeover (ONLY when root was ALREADY in final round OR game ended).
	if rootFinalTriggered || leaf.Phase == "ended" || leaf.Phase == "exerciseComplete" {
		res.IsEndgame = true
		exactVP := game.ProjectedFinalScore(leaf, who, known)
		if leaf.Phase == "exerciseComplete" {
			exactVP = float64(game.BGAScore(leaf.Players[who].Appeal, leaf.Players[who].Conservation))
		}
		supportTie := float64(len(leaf.Players[who].Supports)) * 1e-4
		tie := 0.0
		if vn != nil && vn.SupportsMode(modeBit) {
			phi := extractLeafPhiV2(root, leaf, who, known, isClosed, hitBoundary)
			w, mgn, vk := vn.Eval(&phi)
			res.Win = w
			res.Margin = mgn
			res.VKernel = vk
			res.WinPct = clampF((float64(w)+1.0)*50.0, 0, 100)
			res.UsedValueNet = cfg.ResAlpha > 0 && cfg.ResClampVP > 0
			tie = float64(mgn) * 1e-3
		}
		res.MechVP = exactVP + float64(rSel)
		res.Total = exactVP + float64(rSel) + supportTie + tie
		return res
	}

	// Principled VP-equivalent H2-Mech anchor (+ optional public opponent threat probe).
	// Note: EndgameRaceMode widens search beam breadth (K1=EndgameRaceBeam) without adding
	// ad-hoc leaf cross penalties that double-count EvalEndgame and Causal-v5 FinalTriggered.
	mech := EvalLeafMech(leaf, who, known, priors, modeBit) + float64(rSel)
	oppThreat := 0.0
	if cfg.UseOppThreatProbe {
		oppThreat = computePublicOppThreatDelta(root, leaf, who, rootCmd, known)
	}
	res.OppThreatVP = oppThreat
	res.MechVP = mech + oppThreat
	res.Total = res.MechVP

	// Non-saturating Arkos 2.2 margin + calibrated win% when Path B residual is active.
	if vn != nil && vn.SupportsMode(modeBit) && cfg.ResAlpha > 0 && cfg.ResClampVP > 0 {
		phi := extractLeafPhiV2(root, leaf, who, known, isClosed, hitBoundary)
		w, mgn, vk := vn.Eval(&phi)
		rHex := ComputeOrthogonalRHex(root, leaf, who, known, rootCmd)
		res.Win = w
		res.Margin = mgn
		res.VKernel = vk
		res.RHex = rHex
		res.WinPct = clampF((float64(w)+1.0)*50.0, 0, 100)
		res.UsedValueNet = true
	}
	return res
}

// evaluateLeafCanonical is kept for unit-test compatibility (delegates to evaluateLeafPathB).
func evaluateLeafCanonical(
	root, leaf *game.State,
	who int,
	rootCmd game.Command,
	known map[string]bool,
	isClosed bool,
	hitBoundary bool,
	selK, selM int,
	rootFinalTriggered bool,
	vn *ValueNet,
	priors *Priors,
	modeBit uint32,
) EvalResult {
	cfg := PresetConfig{}
	if vn != nil && vn.SupportsMode(modeBit) {
		cfg.ResAlpha = 0.25
		cfg.ResClampVP = 4.0
		cfg.ResScale = 1.0
	}
	return evaluateLeafPathB(root, leaf, who, rootCmd, known, isClosed, hitBoundary, selK, selM, rootFinalTriggered, false, cfg, vn, priors, modeBit)
}

// quickRootPreScoreFast computes an O(1) zero-BFS pre-screening delta for sorting
// candidates before Layer-1/Layer-2 closure. Strictly discarded at final leaf ranking.
func quickRootPreScoreFast(
	m, after *game.State,
	who int,
	c game.Command,
	known map[string]bool,
	endgameExact bool,
) float64 {
	if endgameExact {
		delta := game.ProjectedFinalScore(after, who, known) - game.ProjectedFinalScore(m, who, known)
		// Multi-stage preludes (Animals II slot-5 animalReputation, bare Sponsors prelude)
		// have zero immediate VP on step 0 before Layer-1 admits the card(s); give them
		// priority in pre-screening (strictly discarded at final canonical evaluation!).
		if after.Resolution != nil && after.Resolution.Player == who {
			if c.Action == "animals" && len(c.Cards) == 0 {
				delta += 6.0
			} else if c.Action == "sponsors" && c.Mode != "money" && len(c.Cards) == 0 {
				delta += 3.0
			}
		}
		return delta
	}
	p := &m.Players[who]
	q := &after.Players[who]

	dVP := float64(game.BGAScore(q.Appeal, q.Conservation) - game.BGAScore(p.Appeal, p.Conservation))
	dCP := float64(q.Conservation - p.Conservation)
	dRep := float64(q.Reputation - p.Reputation)
	dMoney := float64(q.Money - p.Money)
	dX := float64(q.X - p.X)
	dHand := float64(len(q.Hand) - len(p.Hand))
	dPlayed := float64(len(q.Played) - len(p.Played))
	dEnc := float64(len(q.Enclosures) - len(p.Enclosures))
	dWork := float64(q.Workers - p.Workers)
	dPart := float64(len(q.Partners) - len(p.Partners))
	dUni := float64(len(q.Universities) - len(p.Universities))
	dInc := float64(game.TotalBreakIncome(q) - game.TotalBreakIncome(p))

	upgBefore, upgAfter := 0, 0
	for _, a := range p.Actions {
		if a.Upgraded {
			upgBefore++
		}
	}
	for _, a := range q.Actions {
		if a.Upgraded {
			upgAfter++
		}
	}
	dUpg := float64(upgAfter - upgBefore)

	delta := dVP + dCP*0.6 + dRep*1.2 + dMoney*0.28 + dX*1.1 + dHand*0.85 +
		dPlayed*2.2 + dEnc*1.2 + dWork*3.8 + dPart*2.3 + dUni*2.4 + dUpg*4.0 + dInc*0.75

	// Queued mandatory gains not yet flushed.
	if after.Resolution != nil && after.Resolution.Player == who {
		for _, grp := range after.Resolution.Groups {
			for _, eff := range grp {
				if eff.Owner != nil && *eff.Owner != who {
					continue
				}
				if eff.Op == "gain" || eff.Op == "project_gain" {
					switch eff.Resource {
					case "appeal":
						delta += float64(eff.Amount) * 1.0
					case "conservation":
						delta += float64(eff.Amount) * 2.7
					case "reputation":
						delta += float64(eff.Amount) * 1.2
					case "money":
						delta += float64(eff.Amount) * 0.28
					case "x":
						delta += float64(eff.Amount) * 1.1
					}
				}
			}
		}
		if c.Action == "animals" && len(c.Cards) == 0 {
			delta += 2.8
		} else if c.Action == "sponsors" && c.Mode != "money" && len(c.Cards) == 0 {
			delta += 2.2
		} else if c.Action == "cards" {
			delta += 1.6
		}
	}
	return delta
}

func isDeadEndMandatoryWindow(s *game.State, who int) bool {
	if s == nil || s.Resolution == nil || s.Resolution.Player != who || s.Resolution.Played > 0 || len(s.Pending) == 0 {
		return false
	}
	switch s.Pending[0].Kind {
	case "animalNext", "sponsorNext", "buildNext", "associationNext":
		return true
	}
	return false
}

func rootActionFamily(m *game.State, c game.Command) string {
	switch c.Kind {
	case "harbor":
		return "harbor"
	case "useBonus":
		return "useBonus:" + c.Choice
	case "returnStored":
		return "returnStored"
	case "choice":
		if c.Choice != "" {
			return "choice:" + c.Choice
		}
		if len(c.Buildings) > 0 {
			return "choice:build:" + c.Buildings[0].Kind
		}
		if len(c.Tasks) > 0 {
			return "choice:assoc:" + c.Tasks[0].Kind
		}
		return "choice"
	}
	if c.Mode == "x" {
		return "take_x"
	}
	switch c.Action {
	case "build":
		if len(c.Buildings) > 0 {
			k := c.Buildings[0].Kind
			if k == "enclosure" {
				return fmt.Sprintf("build:enc:%d", len(c.Buildings[0].Cells))
			}
			return "build:" + k
		}
		return "build"
	case "sponsors":
		if c.Mode == "money" {
			return "sponsors:money"
		}
		return "sponsors:play"
	case "cards":
		if c.Mode == "snap" {
			return "cards:snap"
		}
		return "cards:draw"
	case "association":
		if len(c.Tasks) > 0 {
			return "assoc:" + c.Tasks[0].Kind
		}
		return "assoc:" + c.Mode
	case "animals":
		if len(c.Cards) == 0 {
			return "animals:prelude"
		}
		return "animals:play"
	}
	return c.Action
}

func isSubControlCommand(c game.Command) bool {
	switch c.Choice {
	case "finish", "skip", "donate", "takeCard", "determination":
		return true
	}
	// Empty choice skip (e.g. huntPick declining to take a revealed animal).
	if c.Kind == "choice" && c.Choice == "" && c.Target == "" &&
		len(c.Cards) == 0 && len(c.Slots) == 0 && len(c.Buildings) == 0 &&
		len(c.Tasks) == 0 && len(c.Cells) == 0 && len(c.Discard) == 0 {
		return true
	}
	return false
}

func capSubCandidates(subCands []game.Command, maxNonControl int, omitFinish bool) []game.Command {
	out := make([]game.Command, 0, min(len(subCands), maxNonControl+4))
	ctrl := make([]game.Command, 0, 4)
	nonCtrl := 0
	for _, c := range subCands {
		if omitFinish && c.Choice == "finish" {
			continue
		}
		if isSubControlCommand(c) {
			ctrl = append(ctrl, c)
			continue
		}
		if nonCtrl < maxNonControl {
			out = append(out, c)
			nonCtrl++
		}
	}
	out = append(out, ctrl...)
	return out
}

func rootCoarseCategory(m *game.State, c game.Command) string {
	switch c.Kind {
	case "harbor", "useBonus", "returnStored", "choice":
		return c.Kind
	}
	if c.Mode == "x" {
		return "take_x"
	}
	switch c.Action {
	case "animals":
		if len(c.Cards) == 0 {
			return "animals:prelude"
		}
		return "animals:play"
	case "sponsors":
		if c.Mode == "money" {
			return "sponsors:money"
		}
		return "sponsors:play"
	case "association":
		if len(c.Tasks) > 0 && c.Tasks[0].Kind == "project" {
			return "assoc:project"
		}
		return "association"
	case "build":
		return "build"
	case "cards":
		return "cards"
	}
	return c.Action
}

// selectDiverseRoots chooses up to k1 indices from sorted survivors while guaranteeing
// coarse cross-action diversity (so build sub-types NEVER crowd out animals:prelude /
// animals:play / assoc:project / sponsors:play even at k1=8), fine family diversity,
// AND always including forcedCmd (AnalyzeStep).
func selectDiverseRoots(survivors []validRoot, k1 int, m *game.State, who int, known map[string]bool) []int {
	if len(survivors) == 0 {
		return nil
	}
	picked := make(map[int]bool, k1+1)
	out := make([]int, 0, min(len(survivors), k1+1))

	// Always include forced command first if present (AnalyzeStep invariant).
	for i, r := range survivors {
		if r.isForced {
			picked[i] = true
			out = append(out, i)
		}
	}

	// Tier 1: Coarse action-category guarantee (at most ~10 categories; ensures
	// animals:prelude / animals:play / assoc:project / sponsors:play / build / cards
	// ALWAYS reach Layer-1 even under tight k1=8).
	seenCoarse := make(map[string]bool, 12)
	seenFam := make(map[string]bool, 16)
	for i, r := range survivors {
		if len(out) >= k1 {
			break
		}
		if picked[i] {
			continue
		}
		cat := rootCoarseCategory(m, r.cmd)
		if !seenCoarse[cat] {
			seenCoarse[cat] = true
			seenFam[rootActionFamily(m, r.cmd)] = true
			picked[i] = true
			out = append(out, i)
		}
	}

	// Tier 2: Fine action-family diversity (e.g. build:enc:*, assoc:partner/uni, cards:snap/draw).
	for i, r := range survivors {
		if len(out) >= k1 {
			break
		}
		if picked[i] {
			continue
		}
		fam := rootActionFamily(m, r.cmd)
		if !seenFam[fam] {
			seenFam[fam] = true
			picked[i] = true
			out = append(out, i)
		}
	}

	// Tier 3: Fill remaining slots with top pre-screened survivors.
	for i := range survivors {
		if len(out) >= k1 {
			break
		}
		if !picked[i] {
			picked[i] = true
			out = append(out, i)
		}
	}
	return out
}

func selectLayer2Roots(evalRoots []evaluatedRoot, root *game.State, who int, k2 int) []int {
	if len(evalRoots) == 0 || k2 <= 0 {
		return nil
	}
	picked := make(map[int]bool, k2+1)
	out := make([]int, 0, min(len(evalRoots), k2+1))

	// 1. Always include forced command in Layer 2 so AnalyzeStep evaluates best & actual on identical horizon!
	for i, er := range evalRoots {
		if er.isForced {
			picked[i] = true
			out = append(out, i)
		}
	}

	// 2. Priority expansion (up to 2 slots) for branches unlocking an Action Upgrade or Extra Worker
	//    so immediate next-turn combo chains (Upgrade -> Double Action / Worker -> Project) are never missed!
	if root != nil && who >= 0 && who < len(root.Players) {
		baseUpg := countPlayerUpgrades(&root.Players[who])
		baseW := root.Players[who].Workers
		prioAdded := 0
		for i, er := range evalRoots {
			if len(out) >= k2 || prioAdded >= 2 {
				break
			}
			if picked[i] || er.closed.state == nil || who >= len(er.closed.state.Players) {
				continue
			}
			q := &er.closed.state.Players[who]
			if countPlayerUpgrades(q) > baseUpg || q.Workers > baseW {
				picked[i] = true
				out = append(out, i)
				prioAdded++
			}
		}
	}

	// 3. Guarantee top representatives across distinct action categories.
	seenAct := make(map[string]bool, 6)
	for i, er := range evalRoots {
		if len(out) >= k2 {
			break
		}
		if picked[i] {
			continue
		}
		act := er.cmd.Action
		if act == "" {
			act = er.cmd.Kind
		}
		if !seenAct[act] {
			seenAct[act] = true
			picked[i] = true
			out = append(out, i)
		}
	}
	for i := range evalRoots {
		if len(out) >= k2 {
			break
		}
		if !picked[i] {
			picked[i] = true
			out = append(out, i)
		}
	}
	return out
}

func countPlayerUpgrades(p *game.Player) int {
	if p == nil {
		return 0
	}
	n := 0
	for _, a := range p.Actions {
		if a.Upgraded {
			n++
		}
	}
	return n
}

// isUncertainCommand reports whether executing c crosses an unknown deck/discard
// category-dependent boundary, and if so returns (true, selK, selM) for R_sel.
func isUncertainCommand(s *game.State, who int, c game.Command, known map[string]bool) (uncertain bool, selK, selM int) {
	hasDeck := len(s.Deck) > 0 || len(s.Discard) > 0
	if len(s.Pending) > 0 && s.Pending[0].Kind == "hunter" && c.Choice == "resolve" && hasDeck {
		return true, max(2, s.Pending[0].Count), 1
	}
	if s.Resolution == nil {
		return false, 0, 0
	}
	if s.Resolution.Input != nil && s.Resolution.Input.Kind == "universitySearch" && c.Choice != "skip" && len(s.Deck) > 0 {
		return true, 3, 1
	}
	if len(s.Pending) > 0 && s.Pending[0].Kind == "effect" && len(s.Resolution.Groups) > 0 {
		for _, e := range s.Resolution.Groups[0] {
			if e.ID != c.Choice {
				continue
			}
			switch e.Op {
			case "hunter", "marine_hunter":
				if hasDeck {
					return true, max(2, e.Amount), 1
				}
			case "project_hunter", "project_search":
				if hasDeck {
					return true, max(3, e.Amount), 1
				}
			case "scavenging", "scuba_dive":
				if hasDeck {
					return true, 3, 1
				}
			case "perception_2":
				if hasDeck {
					return true, 2, 1
				}
			case "perception_3":
				if hasDeck {
					return true, 3, 1
				}
			case "perception_4":
				if hasDeck {
					return true, 4, 2
				}
			case "monkey_gang":
				if hasDeck {
					return true, 2, 1
				}
			case "animal_magnet", "sponsor_magnet", "sea_animal_magnet":
				for _, id := range s.Display {
					if id != "" && known != nil && !known[id] {
						return true, 0, 0
					}
				}
			}
		}
	}
	return false, 0, 0
}

func hasUnknownRevealedOrDisplayBlocker(s *game.State, who int, known map[string]bool) bool {
	if s == nil || known == nil {
		return false
	}
	// If revealed cards appeared from unknown deck (e.g. hunter/perception), stop further
	// identity-dependent resolution.
	for _, id := range s.Revealed {
		if id != "" && CanonicalCardID(id) != CardIDUnknown && !known[id] {
			return true
		}
	}
	// If waiting on a cardsDraw / effectInput whose Input.Cards contain actual unknown zoo card IDs
	// (NOT action names like "cards"/"build" or building kinds like "standard_2"!), stop cleanly.
	if s.Resolution != nil && s.Resolution.Input != nil {
		for _, id := range s.Resolution.Input.Cards {
			if id != "" && CanonicalCardID(id) != CardIDUnknown && !known[id] {
				return true
			}
		}
	}
	return false
}

func isClosedLeafState(root, s *game.State, who int) bool {
	if s == nil {
		return false
	}
	if s.Phase == "ended" || s.Phase == "exerciseComplete" {
		return true
	}
	if s.Resolution == nil && len(s.ResolutionStack) == 0 && !s.AwaitingConfirmation && !s.InBreak {
		if game.DecisionPlayer(s) != who || (root != nil && s.Turn > root.Turn && len(s.Pending) == 0) {
			return true
		}
	}
	return false
}

// layer1RootMinFloor returns the minimum closure Apply floor reserved for root r
// so earlier multi-stage roots never starve later selected roots to 0 Applies.
func layer1RootMinFloor(r validRoot, pendingFloor int) int {
	if r.boundary || r.after == nil {
		return 0
	}
	a := r.after
	if a.Phase == "ended" || a.Phase == "exerciseComplete" {
		return 0
	}
	if a.Resolution == nil && len(a.ResolutionStack) == 0 && len(a.Pending) == 0 && !a.InBreak {
		if a.AwaitingConfirmation {
			return 1
		}
		return 0
	}
	return pendingFloor
}

// computeLayer1RootReserves computes, for each index i in selectedIdx, the total
// minimum Apply budget reserved for all remaining unvisited roots j > i, scaled
// cleanly if the sum of raw floors exceeds l1Cap.
func computeLayer1RootReserves(survivors []validRoot, selectedIdx []int, l1Cap int) []int {
	n := len(selectedIdx)
	reserves := make([]int, n)
	if n <= 1 || l1Cap <= 0 {
		return reserves
	}
	pendingFloor := min(12, max(4, l1Cap/max(1, n)))
	floors := make([]int, n)
	totalFloor := 0
	for i, idx := range selectedIdx {
		f := layer1RootMinFloor(survivors[idx], pendingFloor)
		floors[i] = f
		totalFloor += f
	}
	if totalFloor > l1Cap && totalFloor > 0 {
		for i := range floors {
			if floors[i] > 0 {
				floors[i] = max(1, (floors[i]*l1Cap)/totalFloor)
			}
		}
	}
	running := 0
	for i := n - 1; i >= 0; i-- {
		reserves[i] = running
		running += floors[i]
	}
	return reserves
}

func isPrimaryActionKind(action string) bool {
	switch action {
	case "animals", "build", "cards", "association", "sponsors":
		return true
	}
	return false
}

// collectUnslidMainActions returns primary action card kinds belonging to who that are
// still in Phase=="main" (i.e. completeActionCard has not yet slid them to Slot 1 or
// cleared venom/constriction), excluding borrowed hypnosis actions and repeat children.
func collectUnslidMainActions(leaf *game.State, who int) []string {
	if leaf == nil {
		return nil
	}
	var out []string
	addIfUnslid := func(r *game.Resolution, ancestors []*game.Resolution) {
		if r == nil || r.Player != who || r.Phase != "main" || r.Borrow != nil || !isPrimaryActionKind(r.Action) {
			return
		}
		for _, anc := range ancestors {
			if anc != nil && anc.RepeatAction == r.Action {
				return // Repeat child does not re-slide the action card (resolution.go:285).
			}
		}
		for _, prev := range out {
			if prev == r.Action {
				return
			}
		}
		out = append(out, r.Action)
	}
	// Check active resolution first (innermost), then outer interrupted resolutions on the stack.
	addIfUnslid(leaf.Resolution, leaf.ResolutionStack)
	for i := len(leaf.ResolutionStack) - 1; i >= 0; i-- {
		addIfUnslid(leaf.ResolutionStack[i], leaf.ResolutionStack[:i])
	}
	return out
}

// extractLeafPhiV2 aligns all candidate leaves (closed AND unclosed/unknownBoundary) onto
// the exact same canonical post-action coordinate so boundary/unclosed leaves NEVER receive
// a phantom FrameActiveTurn (+2.4..+5 VP), unslid Slot-5 action card (+2..+5 VP),
// unincremented-TurnsTaken (+0.7..+1.3 VP), or un-discarded-extra-card (+0.8..+1.5 VP)
// exploit over cleanly closed actions.
// Only genuine Determination extra full turns (closed with leaf.Active == who and leaf.Turn > root.Turn)
// legitimately receive FrameActiveTurn.
func extractLeafPhiV2(
	root, leaf *game.State,
	who int,
	known map[string]bool,
	isClosed, hitBoundary bool,
) PhiV2Input {
	ft := FramePostAction
	if isClosed && leaf.Active == who && leaf.Phase == "playing" &&
		len(leaf.Pending) == 0 && leaf.Resolution == nil && !leaf.AwaitingConfirmation &&
		root != nil && leaf.Turn > root.Turn {
		ft = FrameActiveTurn
	}

	evalState := leaf
	if !isClosed && who >= 0 && who < len(leaf.Players) {
		// 1. Check mandatory pending discard trim (strictly zero-leak: checks only !known[id]).
		trim := 0
		pendingDisc := 0
		if len(leaf.Pending) > 0 && leaf.Pending[0].Player == who && leaf.Pending[0].Kind == "discard" {
			pendingDisc = leaf.Pending[0].Count
		} else if leaf.Resolution != nil && leaf.Resolution.Player == who && leaf.Resolution.Action == "cards" && leaf.Resolution.CardsDiscard > 0 {
			pendingDisc = leaf.Resolution.CardsDiscard
		}
		if pendingDisc > 0 && known != nil {
			unkInHand := countUnknownHandCards(leaf, who, known)
			trim = min(pendingDisc, unkInHand)
		}

		// 2. Check uncompleted primary Phase=="main" actions whose card has not yet slid
		//    to Slot 1 / cleared venom & constriction (P0 #1 fix: closes free Slot-5 exploit!).
		unslid := collectUnslidMainActions(leaf, who)

		if trim > 0 || len(unslid) > 0 {
			cp := *leaf
			cp.Messages = nil // Prevent clearVenom log append from mutating leaf.Messages backing array.
			cpPlayers := make([]game.Player, len(leaf.Players))
			copy(cpPlayers, leaf.Players)
			if trim > 0 {
				origHand := leaf.Players[who].Hand
				newHand := make([]string, 0, len(origHand)-trim)
				dropped := 0
				for _, id := range origHand {
					if dropped < trim && id != "" && !known[id] {
						dropped++
						continue
					}
					newHand = append(newHand, id)
				}
				cpPlayers[who].Hand = newHand
			}
			if len(unslid) > 0 {
				cpActions := make([]game.ActionCard, len(leaf.Players[who].Actions))
				copy(cpActions, leaf.Players[who].Actions)
				cpPlayers[who].Actions = cpActions
			}
			cp.Players = cpPlayers
			for _, actKind := range unslid {
				_ = game.CompleteActionCardPreview(&cp, who, actKind)
			}
			evalState = &cp
		}
	}

	phi := ExtractPhiV2(evalState, who, PhiV2Options{
		FrameType:        ft,
		KnownCards:       known,
		UnknownDrawCount: countUnknownHandCards(evalState, who, known),
	})
	// Align turn clock for unclosed/boundary leaves whose confirmTurn has not yet incremented TurnsTaken.
	if !isClosed && root != nil && who >= 0 && who < len(root.Players) && who < len(leaf.Players) {
		if leaf.Players[who].TurnsTaken <= root.Players[who].TurnsTaken {
			phi.Scalars[8] = clampF32(float32(root.Players[who].TurnsTaken+1)/40.0, -4.0, 4.0)
		}
	}
	return phi
}

func countUnknownHandCards(s *game.State, who int, known map[string]bool) int {
	if s == nil || who < 0 || who >= len(s.Players) || known == nil {
		return 0
	}
	cnt := 0
	for _, id := range s.Players[who].Hand {
		if id != "" && !known[id] {
			cnt++
		}
	}
	return cnt
}

func checkVenomRisk(n *game.State, who int) bool {
	if n == nil {
		return false
	}
	if n.Resolution != nil && n.Resolution.Action == "venom_repair" {
		return true
	}
	if n.AwaitingConfirmation && n.Resolution == nil && len(n.Pending) == 0 && n.Active == who {
		if ob, err := n.VenomTurnObligation(); err == nil && ob == "revision-required" {
			return true
		}
	}
	return false
}

func mechModeLabel(isSolo, isEn bool) string {
	if isSolo {
		if isEn {
			return "1P Solo H2-Mech mode (VP-equivalent efficiency scale; zero hidden info)"
		}
		return "1P 单人 H2-Mech 效率标尺（零暗信息）"
	}
	if isEn {
		return "H2-Mech (VP-equivalent rule-grounded scale; zero hidden info)"
	}
	return "H2-Mech（纯规则机制与 2 回合战术搜索；VP 等价标尺，零暗信息）"
}

func engineWarnings(useNet, isSolo, isEn bool) []string {
	if isEn {
		if isSolo {
			return []string{"Arkos-H2 Solo Fallback: pure visible-information mechanism evaluation and tactical search; scores are VP-equivalent progress, not win probabilities."}
		}
		if useNet {
			return []string{"Arkos-H2 Path B: zero-leakage tactical beam search anchoring H2-Mech with an Arkos 2.2 bounded residual; reference index is an estimate, not an exact win probability."}
		}
		return []string{"Arkos-H2-Mech: pure visible-information rule-grounded mechanism + tactical search on VP-equivalent scale (zero hidden info)."}
	}
	if isSolo {
		return []string{"Arkos-H2 单人回退模式：纯可见信息规则机制与束搜索，采用单人效率 VP 等价标尺。"}
	}
	if useNet {
		return []string{"Arkos-H2 Path B：零暗信息战术束搜索（H2-Mech 锚定 + Arkos 2.2 有界残差）；参考值非精确胜率。"}
	}
	return []string{"Arkos-H2-Mech：纯可见信息规则机制与战术搜索（VP 等价标尺，零暗信息）。"}
}
