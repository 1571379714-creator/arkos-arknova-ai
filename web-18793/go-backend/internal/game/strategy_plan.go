package game

import (
	"fmt"
	"math"
	"sort"
)

// The planner uses fixed node limits, not a clock cutoff: identical public
// information always produces identical advice, independent of server load.
// It completes this action, then estimates one of our next actions. Opponents
// are not assigned fictional hidden hands or simulated moves.
const strategyPlanRoots = 10
const strategyPlanBudget = 1500

type strategyPlanNode struct {
	s        *State
	score    float64
	boundary bool
}

type strategyPlanner struct {
	who       int
	known     map[string]bool
	remaining int
}

// StrategyPlannedAdvice is an experimental policy. Complete-match experiments
// have not established an improvement over the production baseline.
func StrategyPlannedAdvice(s *State, viewer, limit int) (Advice, error) {
	if s != nil && s.ActionDraft != nil {
		return StrategyBaselineAdvice(s, viewer, limit)
	}
	a := Advice{Player: viewer, Method: "visible-action-planner-v2", Recommendations: []StrategyRecommendation{}, Warnings: []string{"估值只使用当前可见信息；未知抽牌按张数估计，估值不代表最终分数或胜率。"}}
	m, v, err := strategyModel(s, viewer)
	if err != nil {
		return a, err
	}
	a.Turn = v.Turn
	if DecisionPlayer(s) != viewer {
		return a, fmt.Errorf("当前等待其他玩家操作")
	}
	if m.Resolution != nil && m.Resolution.Input != nil && m.Resolution.Input.Kind == "venomRepair" {
		a.NeedsUndo = true
		return a, nil
	}
	a.Recommendations = strategyPlanRank(m, v)
	if len(a.Recommendations) == 0 {
		return a, fmt.Errorf("当前选择没有已验证的策略候选，请手动处理")
	}
	if limit <= 0 {
		limit = 3
	}
	if limit > 12 {
		limit = 12
	}
	if len(a.Recommendations) > limit {
		a.Recommendations = a.Recommendations[:limit]
	}
	a.Warnings = append(a.Warnings, "规划结算当前行动，并估计自己的下一行动；对手期间的行动与未知新牌不作预测。")
	return a, nil
}

// EvaluatePlannedStrategyCommand uses the same experimental planning scores.
func EvaluatePlannedStrategyCommand(s *State, viewer int, c Command) (StrategyRecommendation, error) {
	return evaluateStrategyCommand(s, viewer, c, strategyPlanCommand)
}

func strategyKnown(m *State, v View, who int) map[string]bool {
	k := map[string]bool{}
	for _, ids := range [][]string{m.Players[who].Hand, m.Players[who].Objectives, v.Display, v.Revealed} {
		for _, id := range ids {
			k[id] = true
		}
	}
	if m.Resolution != nil && m.Resolution.Input != nil {
		for _, id := range m.Resolution.Input.Cards {
			k[id] = true
		}
	}
	if len(m.Deck) > 0 {
		delete(k, m.Deck[0])
	}
	if len(m.ObjectiveDeck) > 0 {
		delete(k, m.ObjectiveDeck[0])
	}
	return k
}

func strategyPlanCommand(m *State, v View, c Command) (StrategyRecommendation, error) {
	// Validate the actual intent, then plan its complete action. Confirmation
	// is a UI pause, not a strategic difference: both paths include settlement.
	if _, e := Apply(m, c); e != nil {
		return StrategyRecommendation{}, e
	}
	canonical := c
	canonical.ConfirmTurn = true
	n, e := Apply(m, canonical)
	if e != nil {
		return StrategyRecommendation{}, e
	}
	r, e := strategyEvaluateTransition(m, v, canonical, n)
	if e != nil {
		return r, e
	}
	pl := strategyPlanner{who: v.You, known: strategyKnown(m, v, v.You)}
	boundary := pl.uncertainCommand(m, canonical)
	if boundary {
		n = m
		r.Reasons = []string{"后续涉及未知牌类别，采用已知收益的保守估计"}
	}
	r = pl.evaluateRoot(r, n, m.Turn, pl.value(m), boundary)
	r.Command = c
	return r, nil
}

func strategyPlanRank(m *State, v View) []StrategyRecommendation {
	who := v.You
	pl := strategyPlanner{who: who, known: strategyKnown(m, v, who), remaining: strategyPlanBudget}
	start := pl.value(m)
	type root struct {
		r        StrategyRecommendation
		n        *State
		score    float64
		boundary bool
	}
	roots := []root{}
	commands := strategyCandidates(m, who)
	for _, c := range commands {
		n, e := Apply(m, c)
		if e != nil {
			continue
		}
		r, e := strategyEvaluateTransition(m, v, c, n)
		if e != nil {
			continue
		}
		boundary := pl.uncertainCommand(m, c)
		if boundary {
			n = m
			r.Reasons = []string{"后续涉及未知牌类别，采用已知收益的保守估计"}
		}
		value := pl.orderValue(n) - start
		if c.Kind == "action" {
			power, _ := action(&m.Players[who], c.Action)
			value += float64(power) * .08
		}
		// An action whose before-effects have not reached its main operation
		// needs a modest priority to survive pruning, not an invented payoff.
		if n.Resolution != nil && n.Resolution.Player == who {
			value += min(4.0, max(0, r.Score-value)*.25)
		}
		r.Score = value
		roots = append(roots, root{r, n, value, boundary})
	}
	sort.SliceStable(roots, func(i, j int) bool { return roots[i].score > roots[j].score })
	// Keep action diversity: a profitable income option must not eliminate
	// all building or association plans before their delayed payoff is seen.
	selected := map[int]bool{}
	actions := map[string]int{}
	for i, r := range roots {
		family := r.r.Command.Action
		if family == "build" && len(r.r.Command.Buildings) > 0 {
			family += ":" + r.r.Command.Buildings[0].Kind
			if r.r.Command.Buildings[0].Kind == "enclosure" {
				// Cheap generic enclosures must not prune the larger investment
				// that actually prepares housing for a known animal. Reserve a
				// separate root for that delayed construction/admission chain.
				family += ":coverage"
				player := &r.n.Players[who]
				for _, id := range player.Hand {
					if !pl.known[id] {
						continue
					}
					d, err := r.n.definition(id)
					if err != nil || d.Kind != "animal" || !d.Animal.Standard {
						continue
					}
					for _, building := range player.Enclosures {
						if building.Kind == "enclosure" && building.Animal == "" && effectiveEnclosureSize(player, building) >= d.Animal.Size && animalTerrainSatisfied(player, building.Cells, d.Animal) {
							family = "build:enclosure:animal"
							break
						}
					}
					if family == "build:enclosure:animal" {
						break
					}
				}
			}
		}
		if family == "" {
			family = r.r.Command.Kind
		}
		if actions[family] < 1 && len(selected) < strategyPlanRoots {
			selected[i] = true
			actions[family]++
		}
	}
	for i := range roots {
		if len(selected) >= strategyPlanRoots {
			break
		}
		selected[i] = true
	}
	out := make([]StrategyRecommendation, 0, len(selected))
	for i, r := range roots {
		if selected[i] {
			out = append(out, pl.evaluateRoot(r.r, r.n, m.Turn, start, r.boundary))
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Score > out[j].Score })
	return out
}

// Advice and arbitrary actual intents use exactly this evaluator. An actual
// command never changes the advice shortlist or another root's node budget.
func (pl strategyPlanner) evaluateRoot(r StrategyRecommendation, initial *State, turn int, start float64, boundary bool) StrategyRecommendation {
	pl.remaining = strategyPlanBudget / strategyPlanRoots
	if boundary {
		r.Score = math.Round((pl.orderValue(initial)-start-2)*100) / 100
		return r
	}
	n, settled := pl.complete(initial, turn)
	value := pl.value(n) - start
	if !settled {
		value = pl.orderValue(n) - start
		// A blind draw has a known count even though its card identities
		// block continuation. Penalizing that count makes income/X loops
		// preferable forever when the hand needs refreshing.
		if !pl.hasUnknownFaceUp(n) {
			value -= 2
		}
		r.Reasons = append(r.Reasons, "后续不确定或超出规划预算，未继续假设未知牌收益")
	}
	if settled && !pl.hasUnknownFaceUp(n) && n.Phase == "playing" && !n.FinalTriggered && !n.InBreak && len(n.Pending) == 0 && n.Resolution == nil {
		future := Clone(n)
		future.Active = pl.who
		base := pl.value(future)
		best := 0.0
		for j, next := range pl.expand(future) {
			if j >= 3 {
				break
			}
			end, ok := pl.complete(next.s, future.Turn)
			if ok {
				best = max(best, pl.value(end)-base)
			} else {
				estimate := pl.orderValue(end) - base
				if !pl.hasUnknownFaceUp(end) {
					estimate -= 2
				}
				best = max(best, estimate)
			}
		}
		value += .7 * best
		if best > 1 {
			r.Reasons = append(r.Reasons, fmt.Sprintf("完整行动结算后，下一行动可见收益约 %.1f（含建造、动物和项目衔接）", best))
		}
	}
	r.Score = math.Round(value*100) / 100
	return r
}

func (p *strategyPlanner) expand(s *State) []strategyPlanNode {
	out := []strategyPlanNode{}
	// Enumerate future intents without unknown placeholder identities. This
	// also prevents a fictitious drawn animal's size from suggesting a build.
	public := *s
	public.Players = append([]Player{}, s.Players...)
	if !(len(s.Pending) > 0 && contains([]string{"keep", "discard"}, s.Pending[0].Kind)) {
		public.Players[p.who].Hand = nil
		for _, id := range s.Players[p.who].Hand {
			if p.known[id] {
				public.Players[p.who].Hand = append(public.Players[p.who].Hand, id)
			}
		}
	}
	public.Display = append([]string{}, s.Display...)
	for i, id := range public.Display {
		if !p.known[id] {
			public.Display[i] = ""
		}
	}
	public.Revealed = nil
	for _, id := range s.Revealed {
		if p.known[id] {
			public.Revealed = append(public.Revealed, id)
		}
	}
	for _, c := range strategyCandidates(&public, p.who) {
		// Unknown replacements may be discarded, but can never become an
		// animal/sponsor or a chosen display card in the hypothetical future.
		unknown := false
		for _, id := range c.Cards {
			if !p.known[id] && !(len(s.Pending) > 0 && contains([]string{"keep", "discard"}, s.Pending[0].Kind)) {
				unknown = true
			}
		}
		for _, slot := range c.Slots {
			if slot >= 0 && slot < len(s.Display) && !p.known[s.Display[slot]] {
				unknown = true
			}
		}
		if unknown {
			continue
		}
		if p.remaining <= 0 {
			break
		}
		p.remaining--
		n, e := Apply(s, c)
		if e == nil {
			if p.uncertainCommand(s, c) {
				out = append(out, strategyPlanNode{s, p.orderValue(s) - 2, true})
			} else {
				out = append(out, strategyPlanNode{n, p.orderValue(n), p.hasUnknownFaceUp(n)})
			}
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].score > out[j].score })
	return out
}

func (p *strategyPlanner) complete(s *State, turn int) (*State, bool) {
	beam := []strategyPlanNode{{s, p.orderValue(s), p.hasUnknownFaceUp(s)}}
	var best *State
	var boundary *State
	boundaryValue := math.Inf(-1)
	bestValue := math.Inf(-1)
	for depth := 0; depth < 12 && len(beam) > 0; depth++ {
		next := []strategyPlanNode{}
		for _, node := range beam {
			n := node.s
			if n.Phase == "ended" || n.Phase == "exerciseComplete" || (n.Resolution == nil && !n.AwaitingConfirmation && (DecisionPlayer(n) != p.who || (n.Turn > turn && len(n.Pending) == 0))) {
				if node.score > bestValue {
					best = n
					bestValue = node.score
				}
				continue
			}
			if node.boundary {
				if node.score > boundaryValue {
					boundary = n
					boundaryValue = node.score
				}
				continue
			}
			if DecisionPlayer(n) != p.who {
				continue
			}
			next = append(next, p.expand(n)...)
		}
		sort.SliceStable(next, func(i, j int) bool { return next[i].score > next[j].score })
		if len(next) > 2 {
			next = next[:2]
		}
		beam = next
	}
	if best != nil {
		return best, true
	}
	if boundary != nil {
		return boundary, false
	}
	if len(beam) > 0 {
		return beam[0].s, false
	}
	return s, false
}

// Unknown draws retain count value, but stop continuation before any card
// type, tag, accommodation or automatic category effect can use a stand-in.
func (p *strategyPlanner) hasUnknownFaceUp(s *State) bool {
	for _, ids := range [][]string{s.Players[p.who].Hand, s.Players[p.who].Objectives, s.Display, s.Revealed} {
		for _, id := range ids {
			if id != "" && !p.known[id] {
				return true
			}
		}
	}
	return false
}

func (p *strategyPlanner) uncertainCommand(s *State, c Command) bool {
	if s.Resolution == nil {
		return false
	}
	if s.Resolution.Input != nil && s.Resolution.Input.Kind == "universitySearch" && c.Choice != "skip" {
		return len(s.Deck) > 0
	}
	if len(s.Pending) > 0 && s.Pending[0].Kind == "effect" && len(s.Resolution.Groups) > 0 {
		for _, e := range s.Resolution.Groups[0] {
			if e.ID == c.Choice {
				if contains([]string{"project_search", "project_hunter", "hunter", "marine_hunter", "monkey_gang", "scuba_dive", "scavenging"}, e.Op) {
					return len(s.Deck) > 0 || len(s.Discard) > 0
				}
				if contains([]string{"animal_magnet", "sponsor_magnet", "sea_animal_magnet"}, e.Op) {
					for _, id := range s.Display {
						if id != "" && !p.known[id] {
							return true
						}
					}
				}
			}
		}
	}
	return false
}

func (p *strategyPlanner) value(s *State) float64 {
	q := &s.Players[p.who]
	v := strategyPosition(s, q, p.known)
	// The original heuristic priced an idle empty enclosure as though its
	// animal had already paid off, then removed that bonus on admission. A
	// planning evaluator must reserve that payoff for actually playing it.
	for _, id := range q.Hand {
		if !p.known[id] {
			continue
		}
		d, e := s.definition(id)
		if e != nil || d.Kind != "animal" {
			continue
		}
		for _, b := range q.Enclosures {
			if b.Kind == "enclosure" && b.Animal == "" && effectiveEnclosureSize(q, b) >= d.Animal.Size && animalTerrainSatisfied(q, b.Cells, d.Animal) {
				v -= min(4.5, strategyCardValue(s, q, id)*.35)
				break
			}
		}
	}
	oldMoney := strategyMoneyValue(q.Money)
	newMoney := float64(min(q.Money, 15))*.3 + float64(max(0, min(q.Money, 40)-15))*.15 + float64(max(0, min(q.Money, 60)-40))*.04
	v += newMoney - oldMoney + float64(q.Appeal)*.25 + strategyRecurringIncomeValue(s, q, p.known, strategyTempo(s, q))*.7
	// A reserve is useful; hundreds of idle X or coins are not progress.
	newX := float64(min(q.X, 2))*1.2 + float64(max(0, min(q.X, 4)-2))*.6 + float64(max(0, min(q.X, 6)-4))*.15
	v += newX - float64(q.X)*1.35
	// Marginal progress toward still-open conservation slots gives animals
	// and sponsor icons value before the project itself becomes affordable.
	for _, project := range s.Projects {
		d, e := s.definition(project.ID)
		if e != nil || contains(q.Claimed, project.ID) {
			continue
		}
		metric, e := s.metric(p.who, d.Project.Condition)
		if e != nil {
			continue
		}
		best := 0.0
		for tier, slot := range d.Project.Slots {
			if tier < len(project.Occupied) && project.Occupied[tier] >= 0 {
				continue
			}
			required := max(d.Project.Condition.Minimum, slot.Condition.Minimum)
			if required <= 0 {
				continue
			}
			progress := min(1, float64(metric)/float64(required))
			best = max(best, float64(slot.Reward.Conservation)*1.1*progress*progress)
		}
		v += best
	}
	return v
}

// Paid cards enqueue their printed rewards before resolving them. Rank that
// unfinished node by its queued gains, so spending to play an animal is not
// pruned simply because its appeal effect is the next mandatory choice.
func (p *strategyPlanner) orderValue(s *State) float64 {
	v := p.value(s)
	if s.Resolution == nil || s.Resolution.Player != p.who {
		return v
	}
	queuedAppeal := 0
	for _, group := range s.Resolution.Groups {
		for _, e := range group {
			if e.Op == "gain" {
				v += float64(e.Amount) * map[string]float64{"appeal": 1.25, "conservation": 3.5, "reputation": 1.7, "money": .22, "x": 1.35}[e.Resource]
				if e.Resource == "appeal" {
					queuedAppeal += e.Amount
				}
			}
			if e.Op == "sprint" {
				v += float64(e.Amount) * .65
			}
		}
	}
	v += float64(appealIncome(s.Players[p.who].Appeal+queuedAppeal)-appealIncome(s.Players[p.who].Appeal)) * 1.5
	return v
}
