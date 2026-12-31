package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"arknova.training/internal/game"
	"arknova.training/pkg/heuristicv2"
	"arknova.training/pkg/legacyfull"
)

// All 25 canonical Ark Nova maps (Go string IDs aligned with MapId::ALL_25).
var all25Maps = []string{
	"0", "A", "1a", "2a", "3a", "4a", "5a", "6a", "7a", "8a",
	"1", "2", "3", "4", "5", "6", "7", "8",
	"T1", "9", "10", "11", "12", "13", "14",
}

// Fast-tempo 9-map slice (16 remaining maps form NonFast).
var fastMapSet = map[string]bool{
	"0": true, "A": true, "3": true, "3a": true,
	"5": true, "5a": true, "8": true, "8a": true, "12": true,
}

type gameResult struct {
	seed       uint64
	mapID      string
	aSeat      int
	scores     []int
	supports   []int
	turns      []int
	aWinShare  float64
	aMargin    float64
	aVP        float64
	bVP        float64
	aEF        float64
	bEF        float64
	aTurns     float64
	bTurns     float64
	aSummary   string
	bSummary   string
	aLatMs     []float64
	bLatMs     []float64
	completed  bool
	truncated  bool
	errStr     string
	totalSteps int
}

type dealResult struct {
	seed      uint64
	mapID     string
	isFast    bool
	games     []gameResult
	pairedVP  float64
	pairedWR  float64
	aVP       float64
	bVP       float64
	aEF       float64
	bEF       float64
	aTurns    float64
	bTurns    float64
	completed int
	truncated int
	errors    int
}

type blockSummary struct {
	Name          string   `json:"name"`
	Deals         int      `json:"deals"`
	Games         int      `json:"games"`
	Completed     int      `json:"completed"`
	Truncated     int      `json:"truncated"`
	Errors        int      `json:"errors"`
	WinRatePct    float64  `json:"win_rate_pct"`
	PairedVP      float64  `json:"paired_vp"`
	PairedSD      float64  `json:"paired_sd"`
	SE            float64  `json:"se"`
	TStat         float64  `json:"t_stat"`
	PValue        float64  `json:"p_value"`
	MDE80         float64  `json:"mde_80"`
	PowerAt1VP    float64  `json:"power_at_1vp"`
	PowerWarnings []string `json:"power_warnings"`
	AvgVPA        float64  `json:"avg_vp_a"`
	AvgVPB        float64  `json:"avg_vp_b"`
	EFA           float64  `json:"ef_a"`
	EFB           float64  `json:"ef_b"`
	EFRatioA      float64  `json:"ef_ratio_a"`
	EFRatioB      float64  `json:"ef_ratio_b"`
	TurnsA        float64  `json:"turns_a"`
	TurnsB        float64  `json:"turns_b"`
}

// tabletopVP converts BGA-style p.Score (BGAScore = Appeal - ConservationThreshold(CP) + 100)
// to canonical Ark Nova tabletop VP (= Appeal - ConservationThreshold(CP) = BGAScore - 100).
// Turn-0 (Appeal=0, CP=0) has BGAScore=-14, tabletopVP=-114; track crossing has BGAScore=100, tabletopVP=0.
func tabletopVP(bgaScore int) int {
	return bgaScore - 100
}

// computeEF computes Arkos's canonical Efficiency metric:
//
//	EF = (VP + 114) / max(1, TurnsTaken) = (BGAScore + 14) / max(1, TurnsTaken)
//
// i.e., total track points advanced from Turn-0 (0, 0) divided by turns taken.
func computeEF(bgaScore, turns int) float64 {
	return float64(tabletopVP(bgaScore)+114) / float64(max(1, turns))
}

type benchReport struct {
	PresetA        string       `json:"preset_a"`
	PresetB        string       `json:"preset_b"`
	Players        int          `json:"players"`
	Ruleset        string       `json:"ruleset"`
	ActionDraft    bool         `json:"action_draft"`
	Peaceful       bool         `json:"peaceful"`
	Promos         []string     `json:"promos"`
	Maps           []string     `json:"maps"`
	SeedStart      uint64       `json:"seed_start"`
	SeedEnd        uint64       `json:"seed_end"`
	FastClone      bool         `json:"fast_clone"`
	ModeMask       uint32       `json:"h2_mode_mask"`
	WeightsSHA256  string       `json:"weights_sha256"`
	PriorsSHA256   string       `json:"priors_sha256"`
	ElapsedSec     float64      `json:"elapsed_sec"`
	All            blockSummary `json:"all"`
	Fast           blockSummary `json:"fast"`
	NonFast        blockSummary `json:"nonfast"`
	LatencyAP50Ms  float64      `json:"latency_a_p50_ms"`
	LatencyAP95Ms  float64      `json:"latency_a_p95_ms"`
	LatencyBP50Ms  float64      `json:"latency_b_p50_ms"`
	LatencyBP95Ms  float64      `json:"latency_b_p95_ms"`
	DecisionsA     int          `json:"decisions_a"`
	DecisionsB     int          `json:"decisions_b"`
	FirstErrors    []string     `json:"first_errors,omitempty"`
}

func isSacredHoldoutSeed(seed uint64) bool {
	return (seed >= 20261200 && seed <= 20261299) || (seed >= 20262000 && seed <= 20264499)
}

type botSpec struct {
	label     string
	preset    heuristicv2.Preset
	forceMech bool
	useOv     bool
	ov        heuristicv2.SearchOverrides
}

func parseBotSpec(raw string) botSpec {
	s := strings.ToLower(strings.TrimSpace(raw))
	switch s {
	case "legacy-full":
		return botSpec{label: "legacy-full", preset: heuristicv2.PresetLegacyFull}
	case "h2-mech", "h2-mech-balanced":
		return botSpec{label: "h2-mech-balanced", preset: heuristicv2.PresetH2Balanced, forceMech: true}
	case "h2-mech-fast":
		return botSpec{label: "h2-mech-fast", preset: heuristicv2.PresetH2Fast, forceMech: true}
	case "h2-mech-strong":
		return botSpec{label: "h2-mech-strong", preset: heuristicv2.PresetH2Strong, forceMech: true}
	case "h2-balanced-a0":
		return botSpec{
			label:  "h2-balanced-a0",
			preset: heuristicv2.PresetH2Balanced,
			useOv:  true,
			ov:     heuristicv2.SearchOverrides{OverrideResidual: true, ResAlpha: 0, ResClampVP: 0},
		}
	case "h2-fast-a0":
		return botSpec{
			label:  "h2-fast-a0",
			preset: heuristicv2.PresetH2Fast,
			useOv:  true,
			ov:     heuristicv2.SearchOverrides{OverrideResidual: true, ResAlpha: 0, ResClampVP: 0},
		}
	case "h2-strong-a0":
		return botSpec{
			label:  "h2-strong-a0",
			preset: heuristicv2.PresetH2Strong,
			useOv:  true,
			ov:     heuristicv2.SearchOverrides{OverrideResidual: true, ResAlpha: 0, ResClampVP: 0},
		}
	default:
		p := heuristicv2.NormalizePreset(s)
		return botSpec{label: string(p), preset: p}
	}
}

func main() {
	presetA := flag.String("a", "h2-balanced", "Bot A (legacy-full, h2-fast, h2-balanced, h2-strong, h2-mech, h2-mech-fast, h2-mech-strong)")
	presetB := flag.String("b", "legacy-full", "Bot B (legacy-full, h2-fast, h2-balanced, h2-strong, h2-mech, h2-mech-fast, h2-mech-strong)")
	players := flag.Int("players", 2, "Number of players (2, 3, or 4)")
	ruleset := flag.String("ruleset", "marine", "Ruleset (marine or base)")
	draftFlag := flag.Bool("draft", true, "Enable Marine Worlds Action Draft (ignored for base)")
	peaceful := flag.Bool("peaceful", false, "Enable Peaceful mode")
	promosFlag := flag.String("promos", "all", "Promo packs: none, arcade, dt24, all")
	mapsFlag := flag.String("maps", "all25", "Maps: all25, fast, nonfast, or comma-separated Go map IDs")
	deals := flag.Int("deals", 20, "Number of CRN paired deals")
	seedStart := flag.Uint64("seed-start", 20475000, "Clean starting seed (must not overlap Sacred Holdout)")
	workers := flag.Int("workers", min(runtime.NumCPU(), 8), "Parallel CPU worker goroutines")
	maxSteps := flag.Int("max-steps", 2200, "Max reducer steps per game before truncation")
	jsonOut := flag.String("json", "", "Optional path to write full JSON report")
	traceGames := flag.Bool("trace", false, "Print per-game score/action breakdown for diagnostics")
	alphaA := flag.Float64("alpha-a", -1, "Optional Path B ResAlpha override for Bot A (>=0)")
	clampA := flag.Float64("clamp-a", -1, "Optional Path B ResClampVP override for Bot A (>=0)")
	scaleA := flag.Float64("scale-a", -1, "Optional Path B ResScale override for Bot A (>0)")
	noOppA := flag.Bool("no-opp-a", false, "Disable public opponent threat probe for Bot A")
	noRaceA := flag.Bool("no-race-a", false, "Disable Endgame Race beam for Bot A")
	noL3A := flag.Bool("no-l3-a", false, "Disable selective Layer 3 for Bot A")
	alphaB := flag.Float64("alpha-b", -1, "Optional Path B ResAlpha override for Bot B (>=0)")
	clampB := flag.Float64("clamp-b", -1, "Optional Path B ResClampVP override for Bot B (>=0)")
	scaleB := flag.Float64("scale-b", -1, "Optional Path B ResScale override for Bot B (>0)")
	noOppB := flag.Bool("no-opp-b", false, "Disable public opponent threat probe for Bot B")
	noRaceB := flag.Bool("no-race-b", false, "Disable Endgame Race beam for Bot B")
	noL3B := flag.Bool("no-l3-b", false, "Disable selective Layer 3 for Bot B")
	flag.Parse()

	if *players < 2 || *players > 4 {
		fmt.Fprintf(os.Stderr, "error: -players must be 2, 3, or 4\n")
		os.Exit(2)
	}
	if *deals <= 0 {
		fmt.Fprintf(os.Stderr, "error: -deals must be > 0\n")
		os.Exit(2)
	}
	for d := 0; d < *deals; d++ {
		sd := *seedStart + uint64(d)
		if isSacredHoldoutSeed(sd) {
			fmt.Fprintf(os.Stderr, "ABORT: seed %d overlaps Sacred Holdout [20261200..20261299] or [20262000..20264499]!\n", sd)
			os.Exit(2)
		}
	}

	game.P03Configure(true)

	actionCards := "base"
	useDraft := *draftFlag && strings.EqualFold(*ruleset, "marine")
	if useDraft {
		actionCards = "draft"
	}

	var promos []string
	switch strings.ToLower(strings.TrimSpace(*promosFlag)) {
	case "none", "":
		promos = nil
	case "arcade":
		promos = []string{"arcade"}
	case "dt24", "dice-tower-2024":
		promos = []string{"dice-tower-2024"}
	case "all":
		promos = []string{"arcade", "dice-tower-2024"}
	default:
		fmt.Fprintf(os.Stderr, "error: unknown -promos %q\n", *promosFlag)
		os.Exit(2)
	}

	mapPool := resolveMapList(*mapsFlag)
	if len(mapPool) == 0 {
		fmt.Fprintf(os.Stderr, "error: empty map pool\n")
		os.Exit(2)
	}

	botA := parseBotSpec(*presetA)
	botB := parseBotSpec(*presetB)
	applyOverrides := func(b *botSpec, alpha, clamp, scale float64, noOpp, noRace, noL3 bool) {
		if alpha >= 0 || clamp >= 0 || scale > 0 {
			b.useOv = true
			b.ov.OverrideResidual = true
			if alpha >= 0 {
				b.ov.ResAlpha = alpha
			}
			if clamp >= 0 {
				b.ov.ResClampVP = clamp
			}
			if scale > 0 {
				b.ov.ResScale = scale
			}
			b.label = fmt.Sprintf("%s(a=%.2f,c=%.1f,s=%.2f)", b.label, b.ov.ResAlpha, b.ov.ResClampVP, b.ov.ResScale)
		}
		if noOpp {
			b.useOv = true
			b.ov.DisableOppThreat = true
			b.label += "-noOpp"
		}
		if noRace {
			b.useOv = true
			b.ov.DisableEndgameRace = true
			b.label += "-noRace"
		}
		if noL3 {
			b.useOv = true
			b.ov.DisableLayer3 = true
			b.label += "-noL3"
		}
	}
	applyOverrides(&botA, *alphaA, *clampA, *scaleA, *noOppA, *noRaceA, *noL3A)
	applyOverrides(&botB, *alphaB, *clampB, *scaleB, *noOppB, *noRaceB, *noL3B)

	t0 := time.Now()
	dealIndices := make(chan int, *deals)
	for d := 0; d < *deals; d++ {
		dealIndices <- d
	}
	close(dealIndices)

	results := make([]dealResult, *deals)
	wCount := max(1, min(*workers, *deals))
	var wg sync.WaitGroup
	for w := 0; w < wCount; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for d := range dealIndices {
				seed := *seedStart + uint64(d)
				mapID := mapPool[d%len(mapPool)]
				results[d] = runPairedDeal(seed, mapID, *players, *ruleset, actionCards, *peaceful, promos, botA, botB, *maxSteps)
			}
		}()
	}
	wg.Wait()
	elapsed := time.Since(t0).Seconds()

	var allDeals, fastDeals, nonFastDeals []dealResult
	var latA, latB []float64
	var firstErrors []string
	for _, dr := range results {
		allDeals = append(allDeals, dr)
		if dr.isFast {
			fastDeals = append(fastDeals, dr)
		} else {
			nonFastDeals = append(nonFastDeals, dr)
		}
		for _, g := range dr.games {
			latA = append(latA, g.aLatMs...)
			latB = append(latB, g.bLatMs...)
			if g.errStr != "" && len(firstErrors) < 10 {
				firstErrors = append(firstErrors, fmt.Sprintf("seed=%d map=%s seatA=%d: %s", g.seed, g.mapID, g.aSeat, g.errStr))
			}
		}
	}

	status := heuristicv2.ModeMaskStatus()
	rep := benchReport{
		PresetA:       botA.label,
		PresetB:       botB.label,
		Players:       *players,
		Ruleset:       *ruleset,
		ActionDraft:   useDraft,
		Peaceful:      *peaceful,
		Promos:        promos,
		Maps:          mapPool,
		SeedStart:     *seedStart,
		SeedEnd:       *seedStart + uint64(*deals-1),
		FastClone:     game.FastCloneEnabled(),
		ModeMask:      status.ModeMask,
		WeightsSHA256: status.WeightsSHA256,
		PriorsSHA256:  status.PriorsSHA256,
		ElapsedSec:    round3(elapsed),
		All:           summarizeBlock("ALL", allDeals),
		Fast:          summarizeBlock("Fast", fastDeals),
		NonFast:       summarizeBlock("NonFast", nonFastDeals),
		LatencyAP50Ms: round2(percentile(latA, 0.50)),
		LatencyAP95Ms: round2(percentile(latA, 0.95)),
		LatencyBP50Ms: round2(percentile(latB, 0.50)),
		LatencyBP95Ms: round2(percentile(latB, 0.95)),
		DecisionsA:    len(latA),
		DecisionsB:    len(latB),
		FirstErrors:   firstErrors,
	}

	if *traceGames {
		for _, dr := range results {
			for _, g := range dr.games {
				fmt.Printf("TRACE seed=%d map=%-3s seatA=%d mgn=%+5.0f | A: %s | B: %s\n",
					g.seed, g.mapID, g.aSeat, g.aMargin, g.aSummary, g.bSummary)
			}
		}
	}
	printReport(rep)
	if *jsonOut != "" {
		raw, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			fmt.Fprintf(os.Stderr, "marshal json: %v\n", err)
			os.Exit(1)
		}
		if err := os.WriteFile(*jsonOut, raw, 0644); err != nil {
			fmt.Fprintf(os.Stderr, "write json: %v\n", err)
			os.Exit(1)
		}
	}
}

func resolveMapList(spec string) []string {
	switch strings.ToLower(strings.TrimSpace(spec)) {
	case "all25":
		return append([]string{}, all25Maps...)
	case "fast":
		out := []string{}
		for _, m := range all25Maps {
			if fastMapSet[m] {
				out = append(out, m)
			}
		}
		return out
	case "nonfast":
		out := []string{}
		for _, m := range all25Maps {
			if !fastMapSet[m] {
				out = append(out, m)
			}
		}
		return out
	default:
		parts := strings.Split(spec, ",")
		out := make([]string, 0, len(parts))
		for _, p := range parts {
			p = strings.TrimSpace(p)
			if p != "" {
				out = append(out, p)
			}
		}
		return out
	}
}

func runPairedDeal(
	seed uint64,
	mapID string,
	nPlayers int,
	ruleset, actionCards string,
	peaceful bool,
	promos []string,
	botA, botB botSpec,
	maxSteps int,
) dealResult {
	dr := dealResult{
		seed:   seed,
		mapID:  mapID,
		isFast: fastMapSet[mapID],
		games:  make([]gameResult, 0, nPlayers),
	}
	var sumMgn, sumWR, sumVPA, sumVPB, sumEFA, sumEFB, sumTA, sumTB float64
	valid := 0
	for aSeat := 0; aSeat < nPlayers; aSeat++ {
		gr := runSingleGame(seed, mapID, nPlayers, ruleset, actionCards, peaceful, promos, aSeat, botA, botB, maxSteps)
		dr.games = append(dr.games, gr)
		if gr.errStr != "" {
			dr.errors++
		} else if gr.truncated {
			dr.truncated++
		} else if gr.completed {
			dr.completed++
			valid++
			sumMgn += gr.aMargin
			sumWR += gr.aWinShare
			sumVPA += gr.aVP
			sumVPB += gr.bVP
			sumEFA += gr.aEF
			sumEFB += gr.bEF
			sumTA += gr.aTurns
			sumTB += gr.bTurns
		}
	}
	if valid > 0 {
		fv := float64(valid)
		dr.pairedVP = sumMgn / fv
		dr.pairedWR = sumWR / fv
		dr.aVP = sumVPA / fv
		dr.bVP = sumVPB / fv
		dr.aEF = sumEFA / fv
		dr.bEF = sumEFB / fv
		dr.aTurns = sumTA / fv
		dr.bTurns = sumTB / fv
	}
	return dr
}

func runSingleGame(
	seed uint64,
	mapID string,
	nPlayers int,
	ruleset, actionCards string,
	peaceful bool,
	promos []string,
	aSeat int,
	botA, botB botSpec,
	maxSteps int,
) gameResult {
	gr := gameResult{seed: seed, mapID: mapID, aSeat: aSeat}
	names := make([]string, nPlayers)
	maps := make([]string, nPlayers)
	for i := 0; i < nPlayers; i++ {
		names[i] = fmt.Sprintf("P%d", i)
		maps[i] = mapID
	}
	opts := game.GameOptions{
		PlayMode:           "early-access",
		RulesProfile:       "bga",
		Peaceful:           peaceful,
		Ruleset:            ruleset,
		ActionCards:        actionCards,
		PromoPacks:         promos,
		MapMode:            "chosen",
		Maps:               maps,
		AllowDuplicateMaps: true,
	}
	st, err := game.NewConfigured(names, seed, opts)
	if err != nil {
		gr.errStr = "NewConfigured: " + err.Error()
		return gr
	}

	ctx := context.Background()
	var turnStartState *game.State
	lastTurnKey := -1
	actCounts := make([]map[string]int, nPlayers)
	for i := 0; i < nPlayers; i++ {
		actCounts[i] = map[string]int{}
	}

	for step := 0; step < maxSteps; step++ {
		if st.Phase == "ended" || st.Phase == "exerciseComplete" {
			gr.completed = true
			gr.totalSteps = step
			break
		}
		who := game.DecisionPlayer(st)
		if who < 0 || who >= len(st.Players) {
			gr.errStr = fmt.Sprintf("invalid decision player %d at step %d phase=%s", who, step, st.Phase)
			return gr
		}

		// Track turn-start snapshot for clean venom repair rollback if ever triggered.
		if st.Phase == "playing" && len(st.Pending) == 0 && st.Resolution == nil && !st.AwaitingConfirmation && !st.InBreak {
			if st.Turn != lastTurnKey {
				turnStartState = game.Clone(st)
				lastTurnKey = st.Turn
			}
		}

		bot := botB
		isA := who == aSeat
		if isA {
			bot = botA
		}

		tStart := time.Now()
		var adv game.Advice
		if bot.preset == heuristicv2.PresetLegacyFull {
			adv, err = legacyfull.Advice(st, who, 3)
		} else if bot.forceMech {
			adv, err = heuristicv2.AdviceWithContextMech(ctx, st, who, 3, bot.preset, "en")
		} else if bot.useOv {
			adv, err = heuristicv2.AdviceWithOverrides(ctx, st, who, 3, bot.preset, "en", bot.ov)
		} else {
			adv, err = heuristicv2.AdviceWithContext(ctx, st, who, 3, bot.preset, "en")
		}
		latMs := float64(time.Since(tStart).Microseconds()) / 1000.0
		if isA {
			gr.aLatMs = append(gr.aLatMs, latMs)
		} else {
			gr.bLatMs = append(gr.bLatMs, latMs)
		}
		if err != nil {
			gr.errStr = fmt.Sprintf("advise(%s) step=%d phase=%s: %v", bot.label, step, st.Phase, err)
			return gr
		}
		if adv.NeedsUndo {
			if turnStartState == nil {
				gr.errStr = fmt.Sprintf("venom repair requested without turnStartState at step %d", step)
				return gr
			}
			repAdv, rErr := game.StrategyRepairAdvice(turnStartState, who)
			if rErr != nil || len(repAdv.Recommendations) == 0 {
				gr.errStr = fmt.Sprintf("venom repair failed at step %d: %v", step, rErr)
				return gr
			}
			st, err = game.Apply(turnStartState, repAdv.Recommendations[0].Command)
			if err != nil {
				gr.errStr = fmt.Sprintf("venom repair apply failed at step %d: %v", step, err)
				return gr
			}
			continue
		}
		if len(adv.Recommendations) == 0 {
			gr.errStr = fmt.Sprintf("empty recommendations from %s at step %d phase=%s", bot.label, step, st.Phase)
			return gr
		}
		if st.Phase == "playing" && len(st.Pending) == 0 && st.Resolution == nil && !st.AwaitingConfirmation && !st.InBreak {
			c0 := adv.Recommendations[0].Command
			key := c0.Action
			if c0.Mode != "" {
				key += ":" + c0.Mode
			}
			if c0.Kind != "action" {
				key = c0.Kind
			}
			actCounts[who][key]++
		}
		next, err := game.Apply(st, adv.Recommendations[0].Command)
		if err != nil {
			// Try fallback recommendations before failing.
			applied := false
			for j := 1; j < len(adv.Recommendations); j++ {
				if n2, e2 := game.Apply(st, adv.Recommendations[j].Command); e2 == nil {
					next = n2
					applied = true
					break
				}
			}
			if !applied {
				gr.errStr = fmt.Sprintf("Apply(%s) step=%d phase=%s cmd=%+v: %v", bot.label, step, st.Phase, adv.Recommendations[0].Command, err)
				return gr
			}
		}
		st = next
	}

	if !gr.completed {
		gr.truncated = true
		gr.totalSteps = maxSteps
		return gr
	}

	gr.scores = make([]int, nPlayers)
	gr.supports = make([]int, nPlayers)
	gr.turns = make([]int, nPlayers)
	for i, p := range st.Players {
		gr.scores[i] = p.Score
		gr.supports[i] = len(p.Supports)
		gr.turns[i] = max(1, p.TurnsTaken)
	}

	// Compute A's win share (with exact Ark Nova tiebreaker: supported projects) and margin vs best opponent.
	bestScore, bestSup := gr.scores[0], gr.supports[0]
	for i := 1; i < nPlayers; i++ {
		if gr.scores[i] > bestScore || (gr.scores[i] == bestScore && gr.supports[i] > bestSup) {
			bestScore = gr.scores[i]
			bestSup = gr.supports[i]
		}
	}
	winners := 0
	aWon := false
	for i := 0; i < nPlayers; i++ {
		if gr.scores[i] == bestScore && gr.supports[i] == bestSup {
			winners++
			if i == aSeat {
				aWon = true
			}
		}
	}
	if aWon {
		gr.aWinShare = 1.0 / float64(winners)
	}

	bestOppScore := math.MinInt32
	sumBOppVP := 0.0
	sumBOppEF := 0.0
	sumBOppTurns := 0.0
	for i := 0; i < nPlayers; i++ {
		if i == aSeat {
			continue
		}
		if gr.scores[i] > bestOppScore {
			bestOppScore = gr.scores[i]
		}
		sumBOppVP += float64(tabletopVP(gr.scores[i]))
		sumBOppEF += computeEF(gr.scores[i], gr.turns[i])
		sumBOppTurns += float64(gr.turns[i])
	}
	gr.aMargin = float64(gr.scores[aSeat] - bestOppScore)
	// BGAScore = VP + 100 (Turn-0 (0,0) -> BGAScore=-14, VP=-114; crossing -> BGAScore=100, VP=0).
	// Canonical EF = (VP + 114) / TurnsTaken = (BGAScore + 14) / TurnsTaken.
	gr.aVP = float64(tabletopVP(gr.scores[aSeat]))
	gr.bVP = sumBOppVP / float64(nPlayers-1)
	gr.aEF = computeEF(gr.scores[aSeat], gr.turns[aSeat])
	gr.bEF = sumBOppEF / float64(nPlayers-1)
	gr.aTurns = float64(gr.turns[aSeat])
	gr.bTurns = sumBOppTurns / float64(nPlayers-1)
	fmtSeat := func(seat int) string {
		p := &st.Players[seat]
		upg := 0
		for _, ac := range p.Actions {
			if ac.Upgraded {
				upg++
			}
		}
		return fmt.Sprintf("Sc=%3d(App=%2d CP=%2d T=%2d Mon=%2d X=%d Ply=%2d Enc=%2d Sup=%d Upg=%d W=%d | ani=%d bld=%d asc=%d spn=%d spM=%d crdD=%d crdS=%d x=%d)",
			p.Score, p.Appeal, p.Conservation, p.TurnsTaken, p.Money, p.X, len(p.Played), len(p.Enclosures), len(p.Supports), upg, p.Workers,
			actCounts[seat]["animals"], actCounts[seat]["build"], actCounts[seat]["association"],
			actCounts[seat]["sponsors"], actCounts[seat]["sponsors:money"],
			actCounts[seat]["cards:draw"], actCounts[seat]["cards:snap"],
			actCounts[seat]["animals:x"]+actCounts[seat]["build:x"]+actCounts[seat]["cards:x"]+actCounts[seat]["association:x"]+actCounts[seat]["sponsors:x"])
	}
	gr.aSummary = fmtSeat(aSeat)
	if nPlayers == 2 {
		gr.bSummary = fmtSeat(1 - aSeat)
	}
	return gr
}

func summarizeBlock(name string, deals []dealResult) blockSummary {
	bs := blockSummary{Name: name, PowerWarnings: []string{}}
	vals := make([]float64, 0, len(deals))
	var sumWR, sumVPA, sumVPB, sumEFA, sumEFB, sumTA, sumTB float64
	for _, d := range deals {
		bs.Games += len(d.games)
		bs.Completed += d.completed
		bs.Truncated += d.truncated
		bs.Errors += d.errors
		if d.completed == len(d.games) && len(d.games) > 0 {
			vals = append(vals, d.pairedVP)
			sumWR += d.pairedWR
			sumVPA += d.aVP
			sumVPB += d.bVP
			sumEFA += d.aEF
			sumEFB += d.bEF
			sumTA += d.aTurns
			sumTB += d.bTurns
		}
	}
	n := len(vals)
	bs.Deals = n
	if n == 0 {
		bs.PValue = 1.0
		bs.PowerWarnings = append(bs.PowerWarnings, "no_completed_deals")
		return bs
	}
	fn := float64(n)
	mean := 0.0
	for _, v := range vals {
		mean += v
	}
	mean /= fn
	meanVPA := sumVPA / fn
	meanVPB := sumVPB / fn
	meanTA := sumTA / fn
	meanTB := sumTB / fn
	bs.PairedVP = round3(mean)
	bs.WinRatePct = round2(100.0 * sumWR / fn)
	bs.AvgVPA = round2(meanVPA)
	bs.AvgVPB = round2(meanVPB)
	bs.EFA = round3(sumEFA / fn)
	bs.EFB = round3(sumEFB / fn)
	if meanTA > 0 {
		bs.EFRatioA = round3((meanVPA + 114.0) / meanTA)
	}
	if meanTB > 0 {
		bs.EFRatioB = round3((meanVPB + 114.0) / meanTB)
	}
	bs.TurnsA = round2(meanTA)
	bs.TurnsB = round2(meanTB)

	if n < 2 {
		bs.PValue = 1.0
		bs.PowerWarnings = append(bs.PowerWarnings, "insufficient_deals_n<2")
		return bs
	}
	var sumSq float64
	for _, v := range vals {
		diff := v - mean
		sumSq += diff * diff
	}
	sd := math.Sqrt(sumSq / float64(n-1))
	se := sd / math.Sqrt(fn)
	bs.PairedSD = round3(sd)
	bs.SE = round3(se)

	df := float64(n - 1)
	if se == 0 {
		if mean == 0 {
			bs.TStat = 0
			bs.PValue = 1.0
		} else {
			bs.TStat = math.Copysign(999.0, mean)
			bs.PValue = 0.0
		}
		bs.MDE80 = 0
		bs.PowerAt1VP = 1.0
		return bs
	}

	tStat := mean / se
	pVal := studentTTwoSidedP(math.Abs(tStat), df)
	tCrit975 := studentTQuantile(0.975, df)
	tCrit80 := studentTQuantile(0.80, df)
	mde80 := (tCrit975 + tCrit80) * se
	// Approximate exact power at 1.0 VP using non-central t shifted normal/t tail.
	pwr1 := powerAtEffect(1.0, se, df, tCrit975)

	bs.TStat = round3(tStat)
	bs.PValue = pVal
	bs.MDE80 = round3(mde80)
	bs.PowerAt1VP = round3(pwr1)

	if n < 20 {
		bs.PowerWarnings = append(bs.PowerWarnings, fmt.Sprintf("small_sample(n=%d<20)", n))
	}
	if mde80 > 2.0 {
		bs.PowerWarnings = append(bs.PowerWarnings, fmt.Sprintf("wide_mde80(%.2fVP>2.0VP)", mde80))
	}
	if pwr1 < 0.80 {
		bs.PowerWarnings = append(bs.PowerWarnings, fmt.Sprintf("underpowered_at_1vp(%.1f%%<80%%)", pwr1*100))
	}
	return bs
}

// studentTTwoSidedP computes the EXACT two-sided Student-t p-value via
// regularized incomplete beta function I_{df/(df+t^2)}(df/2, 1/2).
func studentTTwoSidedP(absT, df float64) float64 {
	if absT <= 0 || math.IsNaN(absT) {
		return 1.0
	}
	if math.IsInf(absT, 1) {
		return 0.0
	}
	x := df / (df + absT*absT)
	return clamp01(regIncBeta(x, 0.5*df, 0.5))
}

// studentTQuantile solves F_t(q; df) = p via bisection using exact studentTTwoSidedP.
func studentTQuantile(p, df float64) float64 {
	if p <= 0.5 {
		return 0
	}
	targetTwoSided := 2.0 * (1.0 - p)
	lo, hi := 0.0, 20.0
	for studentTTwoSidedP(hi, df) > targetTwoSided && hi < 1e4 {
		hi *= 2.0
	}
	for iter := 0; iter < 60; iter++ {
		mid := 0.5 * (lo + hi)
		if studentTTwoSidedP(mid, df) > targetTwoSided {
			lo = mid
		} else {
			hi = mid
		}
	}
	return 0.5 * (lo + hi)
}

func powerAtEffect(effect, se, df, tCrit float64) float64 {
	if se <= 0 {
		return 1.0
	}
	ncp := effect / se
	// Two-sided power P(|T| > tCrit | delta=ncp) evaluated cleanly via shifted t-CDF.
	pRight := 1.0 - studentTCDF(tCrit-ncp, df)
	pLeft := studentTCDF(-tCrit-ncp, df)
	return clamp01(pRight + pLeft)
}

func studentTCDF(t, df float64) float64 {
	p2 := studentTTwoSidedP(math.Abs(t), df)
	if t >= 0 {
		return 1.0 - 0.5*p2
	}
	return 0.5 * p2
}

// regIncBeta computes the regularized incomplete beta function I_x(a, b) via
// Lentz's continued fraction (Numerical Recipes betai/betacf, < 1e-12 accuracy).
func regIncBeta(x, a, b float64) float64 {
	if x <= 0 {
		return 0
	}
	if x >= 1 {
		return 1
	}
	la, _ := math.Lgamma(a)
	lb, _ := math.Lgamma(b)
	lab, _ := math.Lgamma(a + b)
	bt := math.Exp(lab - la - lb + a*math.Log(x) + b*math.Log(1.0-x))
	if x < (a+1.0)/(a+b+2.0) {
		return bt * betaCF(a, b, x) / a
	}
	return 1.0 - bt*betaCF(b, a, 1.0-x)/b
}

func betaCF(a, b, x float64) float64 {
	const maxIter = 200
	const eps = 3e-12
	const fpMin = 1e-30

	qab := a + b
	qap := a + 1.0
	qam := a - 1.0
	c := 1.0
	d := 1.0 - qab*x/qap
	if math.Abs(d) < fpMin {
		d = fpMin
	}
	d = 1.0 / d
	h := d
	for m := 1; m <= maxIter; m++ {
		fm := float64(m)
		m2 := 2.0 * fm
		aa := fm * (b - fm) * x / ((qam + m2) * (a + m2))
		d = 1.0 + aa*d
		if math.Abs(d) < fpMin {
			d = fpMin
		}
		c = 1.0 + aa/c
		if math.Abs(c) < fpMin {
			c = fpMin
		}
		d = 1.0 / d
		h *= d * c
		aa = -(a + fm) * (qab + fm) * x / ((a + m2) * (qap + m2))
		d = 1.0 + aa*d
		if math.Abs(d) < fpMin {
			d = fpMin
		}
		c = 1.0 + aa/c
		if math.Abs(c) < fpMin {
			c = fpMin
		}
		d = 1.0 / d
		del := d * c
		h *= del
		if math.Abs(del-1.0) < eps {
			break
		}
	}
	return h
}

func percentile(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := make([]float64, len(xs))
	copy(cp, xs)
	sort.Float64s(cp)
	idx := int(math.Ceil(p*float64(len(cp)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(cp) {
		idx = len(cp) - 1
	}
	return cp[idx]
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func round2(v float64) float64 { return math.Round(v*100) / 100 }
func round3(v float64) float64 { return math.Round(v*1000) / 1000 }

func printReport(rep benchReport) {
	fmt.Printf("=== Arkos-H2 CRN Paired Benchmark ===\n")
	fmt.Printf("Matchup:   %s (A) vs %s (B) | %dP | %s | draft=%v | peaceful=%v | promos=%v\n",
		rep.PresetA, rep.PresetB, rep.Players, rep.Ruleset, rep.ActionDraft, rep.Peaceful, rep.Promos)
	wShort := rep.WeightsSHA256
	if len(wShort) > 12 {
		wShort = wShort[:12]
	}
	pShort := rep.PriorsSHA256
	if len(pShort) > 12 {
		pShort = pShort[:12]
	}
	fmt.Printf("Seeds:     %d..%d (%d deals) | fastclone=%v | H2 ModeMask=0x%03X (w=%s p=%s) | elapsed=%.2fs\n",
		rep.SeedStart, rep.SeedEnd, rep.All.Deals, rep.FastClone, rep.ModeMask, wShort, pShort, rep.ElapsedSec)
	fmt.Printf("Latency A: P50=%.2f ms, P95=%.2f ms (%d decisions)\n", rep.LatencyAP50Ms, rep.LatencyAP95Ms, rep.DecisionsA)
	fmt.Printf("Latency B: P50=%.2f ms, P95=%.2f ms (%d decisions)\n", rep.LatencyBP50Ms, rep.LatencyBP95Ms, rep.DecisionsB)
	fmt.Println("-------------------------------------------------------------------------------------------------------------------------------------------")
	fmt.Printf("%-8s | %5s | %7s | %6s | %16s | %8s | %11s | %7s | %7s | %13s | %11s | %11s | %s\n",
		"Block", "Deals", "Done/Gm", "WR%", "PairedVP +/- SE", "SD", "t / p", "MDE80%", "Pwr@1VP", "AvgVP (A / B)", "EF (A / B)", "EFrat (A/B)", "Turns (A/B)")
	fmt.Println("-------------------------------------------------------------------------------------------------------------------------------------------")
	for _, b := range []blockSummary{rep.All, rep.Fast, rep.NonFast} {
		if b.Games == 0 {
			continue
		}
		fmt.Printf("%-8s | %5d | %3d/%-3d | %5.1f%% | %+7.3f +/- %5.3f | %8.3f | %+.2f/%.4g | %7.3f | %6.1f%% | %+6.1f/%-+6.1f | %5.2f/%-5.2f | %5.2f/%-5.2f | %4.1f / %4.1f\n",
			b.Name, b.Deals, b.Completed, b.Games, b.WinRatePct,
			b.PairedVP, b.SE, b.PairedSD, b.TStat, b.PValue, b.MDE80, b.PowerAt1VP*100,
			b.AvgVPA, b.AvgVPB, b.EFA, b.EFB, b.EFRatioA, b.EFRatioB, b.TurnsA, b.TurnsB)
		if len(b.PowerWarnings) > 0 {
			fmt.Printf("         power_warnings: %v\n", b.PowerWarnings)
		}
	}
	fmt.Println("-------------------------------------------------------------------------------------------------------------------------------------------")
	if len(rep.FirstErrors) > 0 {
		fmt.Printf("ERRORS (%d total):\n", rep.All.Errors)
		for _, e := range rep.FirstErrors {
			fmt.Printf("  - %s\n", e)
		}
	}
}
