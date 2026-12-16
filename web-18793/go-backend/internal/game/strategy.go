package game



import (

	"encoding/json"

	"fmt"

	"math"

	"sort"

	"strings"

)



// Advice is an estimate of useful progress, never a predicted final score or win rate.

type Advice struct {

	Player          int                      `json:"player"`

	Turn            int                      `json:"turn"`

	Method          string                   `json:"method"`

	Recommendations []StrategyRecommendation `json:"recommendations"`

	Warnings        []string                 `json:"warnings"`

	NeedsUndo       bool                     `json:"needsUndo"`

}

type StrategyRecommendation struct {

	Command Command  `json:"command"`

	Label   string   `json:"label"`

	Score   float64  `json:"score"`

	Reasons []string `json:"reasons"`

}



func DecisionPlayer(s *State) int {

	if s == nil || s.Phase == "ended" || s.Phase == "exerciseComplete" {

		return -1

	}

	if len(s.Pending) > 0 {

		return s.Pending[0].Player

	}

	return s.Active

}



// strategyModel deliberately starts at the connection projection. Neither real

// RNG state nor an unknown card identity is copied into the search model.

func strategyModel(s *State, viewer int) (*State, View, error) {

	if s == nil || viewer < 0 || viewer >= len(s.Players) {

		return nil, View{}, fmt.Errorf("玩家身份无效")

	}

	v := s.Project(viewer)

	serialized := v

	serialized.ActionDraft = nil

	b, err := json.Marshal(serialized)

	if err != nil {

		return nil, v, err

	}

	m := &State{}

	if err = json.Unmarshal(b, m); err != nil {

		return nil, v, err

	}

	m.Seed = 1

	m.ConfirmationEnabled = true

	// Public rule state, not hidden card identities. Additional adaptation

	// objectives do not reopen the one-time mandatory discard.

	m.ObjectivesChosen = s.ObjectivesChosen

	m.FinalTriggerTurn = s.FinalTriggerTurn

	// These fixed stand-ins are only used to let the reducer settle a draw.

	// Newly drawn identities are excluded from all card-quality evaluation.

	standin := ""

	objective := ""

	visible := map[string]bool{}

	for _, p := range v.Players {

		for _, id := range p.Hand {

			visible[id] = true

		}

		for _, id := range p.Played {

			visible[id] = true

		}

		for _, id := range p.Objectives {

			visible[id] = true

		}

	}

	for _, id := range v.Display {

		visible[id] = true

	}

	for _, id := range v.Revealed {

		visible[id] = true

	}

	if v.Resolution != nil && v.Resolution.Input != nil {

		for _, id := range v.Resolution.Input.Cards {

			visible[id] = true

		}

	}

	for _, c := range Catalog() {

		d, e := m.definition(c.ID)

		if e != nil {

			continue

		}

		if standin == "" && !visible[c.ID] && d.Kind == "animal" && !d.Animal.Wave && len(d.Animal.Abilities) == 0 {

			standin = c.ID

		}

		if objective == "" && !visible[c.ID] && d.Kind == "endgame" {

			objective = c.ID

		}

	}

	if standin == "" {

		for _, c := range Catalog() {

			d, e := m.definition(c.ID)

			if e == nil && !visible[c.ID] && !d.Animal.Wave && !d.Sponsor.Wave && contains([]string{"animal", "sponsor", "project"}, d.Kind) {

				standin = c.ID

				break

			}

		}

		if standin == "" {

			standin = "401"

		}

	}

	for i := 0; i < v.DeckCount; i++ {

		m.Deck = append(m.Deck, standin)

	}

	for i := 0; i < v.DiscardCount; i++ {

		m.Discard = append(m.Discard, standin)

	}

	for i := 0; i < 12; i++ {

		m.ObjectiveDeck = append(m.ObjectiveDeck, objective)

	}

	for i := range m.Players {

		if i != viewer {

			for j := 0; j < v.Players[i].HandCount; j++ {

				m.Players[i].Hand = append(m.Players[i].Hand, standin)

			}

		}

	}

	if m.Resolution != nil && m.Resolution.Input != nil {

		in := m.Resolution.Input

		if in.Kind == "discardPet" {

			m.Discard = append(m.Discard, in.Cards...)

		}

		if in.Kind == "unusedProject" {

			m.UnusedProjects = append([]string{}, in.Cards...)

		}

	}

	return m, v, nil

}



// StrategyAdvice shares the released, measured policy with live hints and reviews.

func StrategyAdvice(s *State, viewer, limit int) (Advice, error) {

	return strategyAdviceWithPolicy(s, viewer, limit, ReleasedStrategyPolicy())

}



// StrategyBaselineAdvice retains the original one-command policy for paired

// strength measurements.

func StrategyBaselineAdvice(s *State, viewer, limit int) (Advice, error) {

	return strategyAdviceWithPolicy(s, viewer, limit, BaselineStrategyPolicy())

}



func StrategyPolicyAdvice(s *State, viewer, limit int, policy StrategyPolicy) (Advice, error) {

	if err := policy.Validate(); err != nil {

		return Advice{}, err

	}

	return strategyAdviceWithPolicy(s, viewer, limit, policy)

}



func strategyAdviceWithPolicy(s *State, viewer, limit int, policy StrategyPolicy) (Advice, error) {

	a := Advice{Player: viewer, Method: "visible-heuristic-v1", Recommendations: []StrategyRecommendation{}, Warnings: []string{"估值只使用当前可见信息；未知抽牌按张数估计，估值不代表最终分数或胜率。"}}

	if policy != BaselineStrategyPolicy() {

		a.Method = "visible-learned-plan-v1"

	}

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

	if limit <= 0 {

		limit = 3

	}

	if limit > 12 {

		limit = 12

	}

	if v.ActionDraft != nil {

		a.Recommendations = strategyDraft(v, viewer)

		if len(a.Recommendations) > limit {

			a.Recommendations = a.Recommendations[:limit]

		}

		return a, nil

	}

	horizon := newStrategyHorizon(m, v, viewer, policy)

	for _, c := range strategyCandidates(m, viewer) {

		r, e := horizon.evaluate(c)

		if e == nil {

			a.Recommendations = append(a.Recommendations, r)

		}

	}

	sort.SliceStable(a.Recommendations, func(i, j int) bool { return a.Recommendations[i].Score > a.Recommendations[j].Score })

	strategyProtectSponsorFourBefore(m, viewer, a.Recommendations)

	if len(a.Recommendations) == 0 {

		kind := v.Phase

		if len(v.Pending) > 0 {

			kind = v.Pending[0].Kind

		}

		if v.Resolution != nil && v.Resolution.Input != nil {

			kind = v.Resolution.Input.Kind

		}

		return a, fmt.Errorf("当前选择 %s 没有已验证的策略候选，请手动处理", kind)

	}

	if len(a.Recommendations) > limit {

		a.Recommendations = a.Recommendations[:limit]

	}

	return a, nil

}



func EvaluateStrategyCommand(s *State, viewer int, c Command) (StrategyRecommendation, error) {

	return evaluateStrategyCommand(s, viewer, c, func(m *State, v View, command Command) (StrategyRecommendation, error) {

		return strategyEvaluateWithPolicy(m, v, command, ReleasedStrategyPolicy())

	})

}



func evaluateStrategyCommand(s *State, viewer int, c Command, evaluate func(*State, View, Command) (StrategyRecommendation, error)) (StrategyRecommendation, error) {

	m, v, err := strategyModel(s, viewer)

	if err != nil {

		return StrategyRecommendation{}, err

	}

	if c.Player != viewer {

		return StrategyRecommendation{}, fmt.Errorf("命令身份与评估玩家不符")

	}

	if c.Kind == "actionDraft" && v.ActionDraft != nil {

		for _, r := range strategyDraft(v, viewer) {

			if reflectStrategyCards(r.Command.Cards, c.Cards) {

				r.Command = c

				return r, nil

			}

		}

		return StrategyRecommendation{}, fmt.Errorf("轮抽选择不合法")

	}

	return evaluate(m, v, c)

}



// StrategyRepairAdvice is used only after the server's authorized turn restart.

// It removes an existing poison or earns money through ordinary legal intents.

func StrategyRepairAdvice(s *State, viewer int) (Advice, error) {

	a := Advice{Player: viewer, Method: "visible-heuristic-repair-v1", Recommendations: []StrategyRecommendation{}, Warnings: []string{"优先清除自己的毒液，或通过赞助商收入保留毒费。"}}

	m, v, e := strategyModel(s, viewer)

	if e != nil {

		return a, e

	}

	a.Turn = v.Turn

	if m.Active != viewer || len(m.Pending) > 0 || m.Resolution != nil || m.AwaitingConfirmation {

		return a, fmt.Errorf("修订策略须在重新开始的本人回合使用")

	}

	p := &m.Players[viewer]

	for _, action := range venomCards(p) {

		c := Command{Kind: "action", Player: viewer, Action: action, Mode: "x", ConfirmTurn: true}

		r, e := strategyEvaluate(m, v, c)

		if e == nil {

			r.Score += 50

			r.Reasons = append(r.Reasons, "取X将清除本行动卡毒液，避免本回合毒费")

			a.Recommendations = append(a.Recommendations, r)

		}

	}

	for boost := 0; boost <= p.X; boost++ {

		c := Command{Kind: "action", Player: viewer, Action: "sponsors", Mode: "money", Boost: boost, ConfirmTurn: true}

		r, e := strategyEvaluate(m, v, c)

		if e == nil {

			a.Recommendations = append(a.Recommendations, r)

		}

	}

	sort.SliceStable(a.Recommendations, func(i, j int) bool { return a.Recommendations[i].Score > a.Recommendations[j].Score })

	if len(a.Recommendations) == 0 {

		return a, fmt.Errorf("没有可验证的修订行动")

	}

	return a, nil

}



func reflectStrategyCards(a, b []string) bool {

	if len(a) != len(b) {

		return false

	}

	for _, id := range a {

		if !contains(b, id) {

			return false

		}

	}

	return true

}



func strategyEvaluate(m *State, v View, c Command) (StrategyRecommendation, error) {

	return strategyEvaluateWithPolicy(m, v, c, BaselineStrategyPolicy())

}



func strategyEvaluateWithPolicy(m *State, v View, c Command, policy StrategyPolicy) (StrategyRecommendation, error) {

	return newStrategyHorizon(m, v, c.Player, policy).evaluate(c)

}



// The horizon probes use this leaf evaluator; they never recursively expand

// another ordinary turn or imagine the identities of blind draws.

func strategyEvaluateImmediate(m *State, v View, c Command, policy StrategyPolicy) (StrategyRecommendation, error) {

	if m.FinalTriggered || m.Phase == "scoring" || m.Phase == "ended" {

		return strategyEvaluateTerminal(m, v, c, policy)

	}

	n, err := Apply(m, c)

	if err != nil {

		return StrategyRecommendation{}, err

	}

	if n.FinalTriggered || n.Phase == "ended" || n.Phase == "scoring" {

		return strategyEvaluateTerminal(m, v, c, policy)

	}

	n = strategySettleKnownGains(n, c.Player)

	r, err := strategyEvaluateTransitionWithPolicy(m, v, c, n, policy)

	if err == nil && (c.Action == "animals" || c.Action == "sponsors" || c.Action == "association" || c.Kind == "choice") {

		bonus := strategySameActionOpportunityWithPolicy(n, v, c.Player, 2, policy)

		if bonus > 0 {

			// The verified continuation replaces the older startup guess.

			p, q := &m.Players[c.Player], &n.Players[c.Player]

			if c.Kind == "action" && n.Resolution != nil && n.Resolution.Player == p.ID && len(q.Played) == len(p.Played) {

				if c.Action == "animals" {

					r.Score -= strategyPlayablePotential(m, p, "animal") * .7

				}

				if c.Action == "sponsors" && c.Mode != "money" {

					r.Score -= strategyPlayablePotential(m, p, "sponsor") * .45

				}

			}

			r.Score = math.Round((r.Score+.85*bonus*policy.Continuation)*100) / 100

			r.Reasons = append(r.Reasons, "计入同一行动内仍可合法完成的可见出牌或协会任务")

		}

	}

	return r, err

}



// Admission pays and removes the card before its printed rewards are settled.

// Evaluate those mandatory public gains through the reducer, but never choose

// an optional effect, search an unknown deck, or decide a track-reward input.

func strategySettleKnownGains(s *State, who int) *State {

	for step := 0; step < 24; step++ {

		r := s.Resolution

		if r == nil || r.Player != who || r.Input != nil || len(r.Groups) == 0 || len(s.Pending) == 0 || s.Pending[0].Kind != "effect" || s.Pending[0].Player != who {

			break

		}

		choice := ""

		// Take appeal/money before reputation or conservation can interrupt the

		// group with a milestone choice. These are all already earned gains.

		for _, resource := range []string{"appeal", "money", "x", "conservation", "reputation"} {

			for _, e := range r.Groups[0] {

				if e.Owner != nil && *e.Owner != who {

					continue

				}

				if strategyKnownGainResource(e) == resource {

					choice = e.ID

					break

				}

			}

			if choice != "" {

				break

			}

		}

		if choice == "" {

			// Project rewards are wrapped in a mandatory group. Opening the

			// wrapper only exposes its children; settle known gains next and

			// leave unknown draws, optional abilities and cube inputs untouched.

			for _, e := range r.Groups[0] {

				if e.Op != "group" || e.Owner != nil && *e.Owner != who {

					continue

				}

				for _, child := range e.Children {

					if (child.Owner == nil || *child.Owner == who) && strategyKnownGainResource(child) != "" {

						choice = e.ID

						break

					}

				}

				if choice != "" {

					break

				}

			}

		}

		if choice == "" {

			break

		}

		next, err := Apply(s, Command{Kind: "choice", Player: who, Choice: choice, ConfirmTurn: true})

		if err != nil {

			break

		}

		s = next

	}

	return s

}



func strategyKnownGainResource(e RuntimeEffect) string {

	resource := ""

	switch e.Op {

	case "gain", "project_gain":

		resource = canonicalResource(e.Resource)

	case "appeal", "money", "reputation":

		resource = e.Op

	case "conservation_point":

		resource = "conservation"

	case "sponsor_effect":

		if e.Sponsor == nil {

			return ""

		}

		switch e.Sponsor.Op {

		case "gain":

			resource = canonicalResource(e.Sponsor.Resource)

		case "gain_resources":

			resource = "appeal"

		}

	}

	if contains([]string{"appeal", "money", "x", "conservation", "reputation"}, resource) {

		return resource

	}

	return ""

}



func strategyEvaluateTransition(m *State, v View, c Command, n *State) (StrategyRecommendation, error) {

	return strategyEvaluateTransitionWithPolicy(m, v, c, n, BaselineStrategyPolicy())

}



func strategyEvaluateTransitionWithPolicy(m *State, v View, c Command, n *State, policy StrategyPolicy) (StrategyRecommendation, error) {

	p, q := &m.Players[c.Player], &n.Players[c.Player]

	known := map[string]bool{}

	for _, id := range p.Objectives {

		known[id] = true

	}

	for _, id := range p.Hand {

		known[id] = true

	}

	for _, id := range v.Display {

		known[id] = true

	}

	for _, id := range v.Revealed {

		known[id] = true

	}

	if m.Resolution != nil && m.Resolution.Input != nil {

		for _, id := range m.Resolution.Input.Cards {

			known[id] = true

		}

	}

	// A malformed fixture can exhaust all neutral identities. In that case

	// sacrifice the stand-in's known-card quality rather than value fake draws.

	if len(m.Deck) > 0 {

		delete(known, m.Deck[0])

	}

	if len(m.ObjectiveDeck) > 0 {

		delete(known, m.ObjectiveDeck[0])

	}

	beforeKnown := map[string]bool{}

	for id, visible := range known {

		beforeKnown[id] = visible

	}

	realizedCards := 0

	for _, id := range q.Played {

		if !contains(p.Played, id) && contains(p.Hand, id) {

			// A played card has realized its hand/ready-housing option value.

			// Removing that old option is not a second cost of playing the card.

			delete(beforeKnown, id)

			realizedCards++

		}

	}

	// Freeze the horizon for both sides: advancing the turn must not make

	// already-owned resources spontaneously lose value in this transition.

	tempo := strategyTempo(m, p)

	score := strategyPositionWithPolicy(n, q, known, tempo, policy) - strategyPositionWithPolicy(m, p, beforeKnown, tempo, policy) + float64(realizedCards)*.65*policy.Hand

	// Public project races give useful tags value before the support action.

	// Freeze eligible projects at the starting position so claiming a project

	// does not charge the disappearance of its setup value a second time.

	for _, project := range m.Projects {

		if contains(p.Claimed, project.ID) {

			continue

		}

		score += policy.Project * (strategyProjectReadiness(n, q, project) - strategyProjectReadiness(m, p, project))

	}

	score += strategyMovementOpportunity(m, v, c, n, policy)

	progress := BGAScore(q.Appeal, q.Conservation) - BGAScore(p.Appeal, p.Conservation)



	reasons := []string{}

	if policy.Planning > 0 {

		beforePlan, _ := strategyVisiblePlanPotential(m, p, beforeKnown)

		afterPlan, plans := strategyVisiblePlanPotential(n, q, known)

		score += policy.Planning * (afterPlan - beforePlan)

		if afterPlan > beforePlan+.15 {

			reasons = append(reasons, plans...)

		}

	}

	if progress > 0 && tempo > .3 {

		reasons = append(reasons, fmt.Sprintf("自身第%d回合：双轨距离缩短%d，优先推进终局", p.TurnsTaken+1, progress))

	}

	if q.Conservation != p.Conservation {

		reasons = append(reasons, fmt.Sprintf("保护点数 %+d，推进双轨相遇", q.Conservation-p.Conservation))

	}

	if q.Appeal != p.Appeal {

		reasons = append(reasons, fmt.Sprintf("魅力 %+d，提升收入与终局进度", q.Appeal-p.Appeal))

	}

	if q.Money != p.Money {

		reasons = append(reasons, fmt.Sprintf("钱币 %+d；按当前资金紧张程度估值", q.Money-p.Money))

	}

	if len(q.Hand) != len(p.Hand) {

		reasons = append(reasons, fmt.Sprintf("手牌张数 %+d；未知牌只计平均取牌收益", len(q.Hand)-len(p.Hand)))

	}

	if len(q.Enclosures) > len(p.Enclosures) {

		reasons = append(reasons, "新增建筑：考虑手牌动物的安置需求、地图覆盖与收入")

	}

	if len(q.Universities) > len(p.Universities) || len(q.Partners) > len(p.Partners) {

		reasons = append(reasons, "协会板块：考虑科研、折扣与手牌条件的协同")

	}

	if c.Boost > 0 {

		reasons = append(reasons, fmt.Sprintf("消耗 %d 个X标记，已扣除保留价值", c.Boost))

	}

	if c.Kind == "action" {

		strength, _ := action(p, c.Action)

		score += 0.15 * float64(strength)

		if c.Action == "cards" && len(p.Hand) > handLimit(p)+2 {

			score -= 2.5

			reasons = append(reasons, "手牌已高于休息上限，额外抽牌价值降低")

		}

		if len(c.Tasks) > 0 && c.Tasks[0].Kind == "reputation" && q.Reputation == p.Reputation && len(n.Pending) > 0 {

			score += 2.1 * policy.Progress

			reasons = append(reasons, "声望已满，溢出声望可选魅力，继续推进终局")

		}

		if c.Action == "sponsors" && c.Mode == "money" && q.Money == p.Money {

			score += (strategyMoneyValue(p.Money+strength+c.Boost) - strategyMoneyValue(p.Money)) * (1 - .55*tempo) * policy.Money

			reasons = append(reasons, fmt.Sprintf("收入行动尚待兑换选择：预计主行动获得约%d钱币", strength+c.Boost))

		}

		if c.Action == "cards" && len(q.Hand) == len(p.Hand) && n.Resolution != nil {

			score += 1.4 * policy.Hand

			reasons = append(reasons, "逐张取牌或前置效果尚未结算；未知抽牌只按平均收益估计")

		}

		if n.Resolution != nil && n.Resolution.Player == p.ID && len(q.Played) == len(p.Played) {

			// This estimate is for an unstarted admission window. Once the

			// card is played, its actual earned rewards replace that estimate.

			if c.Action == "animals" {

				score += strategyPlayablePotential(m, p, "animal") * 0.7

			}

			if c.Action == "sponsors" && c.Mode != "money" {

				score += strategyPlayablePotential(m, p, "sponsor") * 0.45

			}

		}

	}

	if c.Kind == "choice" && c.Choice == "finish" {

		score -= 0.15

	}

	if n.Resolution != nil && n.Resolution.Action == "venom_repair" {

		score -= 80

		reasons = append(reasons, "该选择可能无法支付毒费，需要修订回合")

	}

	if len(reasons) == 0 {

		reasons = append(reasons, "处理当前选择，保留后续行动空间")

	}

	label := strategyLabel(m, c)

	if len(c.Tasks) > 0 {

		t := c.Tasks[0]

		if t.Kind == "project" {

			reasons = append(reasons, fmt.Sprintf("支持%s的第%d档保护项目", t.Target, t.Tier+1))

		} else {

			reasons = append(reasons, "选择"+trainingLabel(t.Target)+"，兼顾当前手牌前置与后续项目")

		}

	}

	if len(c.Cards) > 0 && len(q.Played) > len(p.Played) {

		reasons = append(reasons, "出牌收益与可见的持续效果计入估值："+strategyCardNames(m, c.Cards))

	}

	if len(c.Buildings) > 0 {

		reasons = append(reasons, fmt.Sprintf("建筑位置%s；覆盖奖励按本次合法结算估计", strategyCoordinates(c.Buildings[0].Cells)))

	}

	return StrategyRecommendation{Command: c, Label: label, Score: math.Round(score*100) / 100, Reasons: reasons}, nil

}



// A soft strategy horizon, never a game rule or a forced game ending.

// Count the player's completed turns; nested card effects are not extra turns.

func strategyTempo(s *State, p *Player) float64 {

	elapsed := min(1.0, max(0.0, float64(p.TurnsTaken-25)/25))

	// A faster opponent also shortens the time available to recoup investments.

	for _, other := range s.Players {

		proximity := min(1.0, max(0.0, float64(BGAScore(other.Appeal, other.Conservation)-75)/25))

		elapsed = max(elapsed, proximity)

	}

	if s.FinalTriggered {

		return 1

	}

	return elapsed

}



func strategyPosition(s *State, p *Player, known map[string]bool) float64 {

	return strategyPositionAtTempo(s, p, known, strategyTempo(s, p))

}



func strategyPositionAtTempo(s *State, p *Player, known map[string]bool, tempo float64) float64 {

	return strategyPositionWithPolicy(s, p, known, tempo, BaselineStrategyPolicy())

}



func strategyPositionWithPolicy(s *State, p *Player, known map[string]bool, tempo float64, policy StrategyPolicy) float64 {

	if s.Phase == "ended" || s.Phase == "scoring" || s.FinalTriggered {

		return strategyFinalValue(s, p, known)

	}

	// Use the real piecewise track distance; the old late-game CP coefficient

	// changed abruptly and could score a positive gain as a loss.

	progress := float64(p.Appeal + 114 - ConservationThreshold(p.Conservation))

	investment := 1 - .65*tempo

	money := strategyMoneyValue(p.Money) * (1 - .55*tempo)

	v := (progress*(1+.9*tempo)+float64(min(p.Conservation, 10))*1.5)*policy.Progress + money*policy.Money

	v += (float64(p.Reputation)*1.7*policy.Reputation + float64(p.X)*1.35*policy.X + (float64(p.Workers)*3+float64(p.Available)*.7)*policy.Development) * investment

	v += strategyRecurringIncomeValue(s, p, known, tempo) * policy.Income

	v += float64(len(p.Hand)) * .65 * policy.Hand

	for _, id := range p.Hand {

		if known[id] {

			v += strategyCardValueWithPolicy(s, p, id, policy) * .22 * policy.Hand

		}

	}

	residual := strategyUpgradeResidual(p, policy)

	for _, a := range p.Actions {

		if a.Upgraded {

			v += 4.8 * residual * investment * policy.Development

		}

		if a.Kind == "association" && a.Upgraded {

			v += 1.8 * residual * investment * policy.Development

		}

	}

	v += (float64(len(p.Universities))*2.4 + float64(len(p.Partners))*2.4) * investment * policy.Development

	for _, id := range p.Played {

		d, err := s.definition(id)

		if err != nil || d.Kind != "sponsor" {

			continue

		}

		effects, err := sponsorEffects(d)

		if err != nil {

			continue

		}

		engine := 0.0

		for _, effect := range effects {

			if effect.when() == "continuous" && contains([]string{"discount_animal_cost", "donation_money_discount", "allow_cover_terrain", "ignore_terrain_adjacency_requirements", "override_effective_enclosure_size", "replace_task_strength", "allow_repeat_support", "waive_one_animal_requirement"}, effect.Op) {

				// A modest installed-ability value, not a forecast of future triggers.

				engine += 1.25

			}

		}

		v += min(2.5, engine) * investment * policy.Sponsor

	}

	for _, id := range p.Hand {

		if !known[id] {

			continue

		}

		d, e := s.definition(id)

		if e != nil || d.Kind != "animal" {

			continue

		}

		if s.animalConditions(p, d.Animal) == nil {

			v += .8 * policy.Housing

		}

		if !policy.ReserveReadyHousing {

			for _, b := range p.Enclosures {

				if b.Kind == "enclosure" && b.Animal == "" && effectiveEnclosureSize(p, b) >= d.Animal.Size && animalTerrainSatisfied(p, b.Cells, d.Animal) {

					v += min(4.5, strategyCardValue(s, p, id)*.35) * policy.Housing

					break

				}

			}

		}

	}

	if policy.ReserveReadyHousing {

		v += strategyReservedReadyHousing(s, p, known).Value * policy.Housing

	}

	for _, b := range p.Enclosures {

		v += float64(len(b.Cells)) * .16 * policy.Housing

	}

	// Endgame sponsors and objectives use the same scoring facts as the game.

	// This is current earned potential, not an assumed future trigger count.

	v += (strategyFinalValue(s, p, known) - float64(BGAScore(p.Appeal, p.Conservation))) * (.4 + .6*tempo) * policy.Progress

	v += strategyCoveragePotential(s, p) * policy.Housing

	return v

}



func strategyMoneyValue(money int) float64 {

	// Keep a useful reserve; accumulating more than 60 idle coins adds no

	// progress. Use the same marginal price for unresolved income actions.

	return float64(min(money, 15))*.55 + float64(max(0, min(money, 40)-15))*.27 + float64(max(0, min(money, 60)-40))*.08

}



func strategyCardNames(s *State, ids []string) string {

	out := []string{}

	for _, id := range ids {

		d, e := s.definition(id)

		if e == nil {

			out = append(out, id+" "+d.Name)

		} else {

			out = append(out, id)

		}

	}

	return strings.Join(out, "、")

}

func strategyCoordinates(cells []Hex) string {

	out := []string{}

	for _, h := range cells {

		out = append(out, fmt.Sprintf("(%d,%d)", h.Q, h.R))

	}

	return strings.Join(out, " ")

}

func strategyLabel(s *State, c Command) string {

	if c.Kind == "confirmTurn" {

		return "确认结束回合"

	}

	label := trainingLabel(c.Action)

	if len(s.Pending) > 0 && s.Pending[0].Kind == "effect" && s.Resolution != nil && len(s.Resolution.Groups) > 0 {

		for _, e := range s.Resolution.Groups[0] {

			if e.ID == c.Choice {

				return "结算" + effectLabel(e) + "（" + strategyCardNames(s, []string{e.Source}) + "）"

			}

		}

	}

	if c.Mode == "money" {

		label += "：获取钱币"

	}

	if c.Mode == "x" {

		label += "：获取X标记"

	}

	if len(c.Tasks) > 0 {

		t := c.Tasks[0]

		switch t.Kind {

		case "project":

			label = "协会：支持" + strategyCardNames(s, []string{t.Target}) + fmt.Sprintf("第%d档", t.Tier+1)

		case "university":

			name := trainingLabel(t.Target)

			if !strings.HasSuffix(name, "大学") {

				name += "大学"

			}

			label = "协会：" + name

		case "partner":

			label = "协会：" + trainingLabel(t.Target) + "合作动物园"

		default:

			label = "协会：提升声望"

		}

	}

	if len(c.Cards) > 0 {

		prefix := "选择"

		if len(s.Pending) > 0 {

			if s.Pending[0].Kind == "keep" {

				prefix = "保留"

			}

			if s.Pending[0].Kind == "discard" {

				prefix = "弃置"

			}

		}

		if c.Action == "animals" || c.Action == "sponsors" || len(c.Enclosures) > 0 || len(c.Allocation) > 0 {

			prefix = "打出"

		}

		label = prefix + strategyCardNames(s, c.Cards)

	}

	if len(c.Buildings) > 0 {

		b := c.Buildings[0]

		label = fmt.Sprintf("建造%s（%d格）：%s", trainingLabel(b.Kind), len(b.Cells), strategyCoordinates(b.Cells))

	} else if len(c.Cells) > 0 {

		label = "放置" + trainingLabel(c.Target) + "：" + strategyCoordinates(c.Cells)

	}

	if len(c.Slots) > 0 {

		label = "领取展示区第" + fmt.Sprint(c.Slots[0]+1) + "槽"

		if c.Slots[0] >= 0 && c.Slots[0] < len(s.Display) {

			label += "：" + strategyCardNames(s, []string{s.Display[c.Slots[0]]})

		}

	}

	if label == "" {

		if d, e := s.definition(c.Choice); e == nil {

			label = "选择" + d.ID + " " + d.Name

		} else {

			label = trainingLabel(c.Choice)

		}

		if translated, ok := map[string]string{"skip": "放弃可选效果", "finish": "结束当前行动", "deck": "从未知牌库抽牌", "pay": "支付费用继续", "move": "移动行动卡", "donate": "捐赠获得保护点数", "small": "选择小型动物", "large": "选择大型动物", "refill": "立即补充展示区", "search": "搜索未知牌库", "money": "支付钱币", "card": "随机转交一张手牌", "xToMoney": "1个X换5钱币", "moneyToX": "5钱币换1个X", "xToReputation": "1个X换1声望", "moneyToReputation": "5钱币换1声望", "1": "移至行动卡位1", "5": "移至行动卡位5"}[c.Choice]; ok {

			label = translated

		}

		if label == "deck" {

			label = "从未知牌库抽牌"

		}

		if label == "" {

			label = "处理当前选择"

		}

		if c.Target != "" {

			label += "：" + trainingLabel(c.Target)

		}

	}

	if c.Boost > 0 {

		label += fmt.Sprintf("（使用%d个X）", c.Boost)

	}

	return label

}



func strategyCardValue(s *State, p *Player, id string) float64 {

	d, e := s.definition(id)

	if e != nil {

		return 1

	}

	switch d.Kind {

	case "animal":

		v := float64(d.Animal.Appeal) + float64(d.Animal.Conservation)*3.2 - float64(d.Animal.Cost)*.12

		if s.animalConditions(p, d.Animal) == nil {

			v += 2

		}

		return max(1, v)

	case "sponsor":

		return 4 + float64(len(d.Sponsor.Effects))*.7

	case "project":

		metric, err := s.metric(p.ID, d.Project.Condition)

		if err != nil {

			return 2

		}

		best := 0.0

		for _, slot := range d.Project.Slots {

			required := max(d.Project.Condition.Minimum, slot.Condition.Minimum)

			if required > 0 {

				ratio := min(1.0, float64(metric)/float64(required))

				best = max(best, ratio*ratio)

			}

		}

		return 2 + 3*best

	}

	return 1

}

func strategyPlayablePotential(s *State, p *Player, kind string) float64 {

	best := 0.0

	for _, id := range p.Hand {

		d, e := s.definition(id)

		if e == nil && d.Kind == kind {

			best = max(best, strategyCardValue(s, p, id))

		}

	}

	return best

}



func strategyDraft(v View, viewer int) []StrategyRecommendation {

	d := v.ActionDraft

	out := []StrategyRecommendation{}

	add := func(cards []string) {

		score := 0.0

		labels := []string{}

		for _, id := range cards {

			a, _ := actionDraftCard(id)

			labels = append(labels, trainingLabel(a.Kind)+fmt.Sprint(a.Variant))

			score += map[string]float64{"association": 4, "build": 3, "cards": 3.5, "animals": 3.7, "sponsors": 3.2}[a.Kind]

		}

		out = append(out, StrategyRecommendation{Command: Command{Kind: "actionDraft", Player: viewer, Cards: cards}, Label: "轮抽：" + strings.Join(labels, "、"), Score: score, Reasons: []string{"按科研、经济与行动灵活性估值，仅查看自己的轮抽包"}})

	}

	if d.Stage == "pick" {

		for _, id := range d.Packet {

			add([]string{id})

		}

	} else {

		for i, a := range d.Kept {

			for _, b := range d.Kept[i+1:] {

				aa, _ := actionDraftCard(a)

				bb, _ := actionDraftCard(b)

				pair := []string{a, b}

				if aa.Kind != bb.Kind && (len(d.Required) == 0 || contains(pair, d.Required[0])) {

					add(pair)

				}

			}

		}

	}

	sort.SliceStable(out, func(i, j int) bool { return out[i].Score > out[j].Score })

	return out

}

