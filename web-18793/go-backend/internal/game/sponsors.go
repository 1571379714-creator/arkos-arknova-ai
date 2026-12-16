package game

import (
	"encoding/json"
	"fmt"
	"slices"
	"sort"
	"strings"
)

type SponsorTrigger struct {
	Event        string             `json:"event"`
	Scope        string             `json:"scope"`
	Tag          string             `json:"tag"`
	Groups       []string           `json:"groups"`
	AllowedTypes []string           `json:"allowedTypes"`
	Multiplicity string             `json:"multiplicity"`
	Timing       string             `json:"timing"`
	Conditions   []SponsorCondition `json:"conditions"`
}
type SponsorEffect struct {
	Op              string                     `json:"op"`
	Trigger         json.RawMessage            `json:"trigger"`
	Resource        string                     `json:"resource"`
	Target          string                     `json:"target"`
	Count           json.RawMessage            `json:"count"`
	Conditions      []SponsorCondition         `json:"conditions"`
	Resources       map[string]int             `json:"resources"`
	Compute         map[string]json.RawMessage `json:"compute"`
	Gains           []SponsorEffect            `json:"gains"`
	Building        string                     `json:"building"`
	MaxCards        int                        `json:"maxCards"`
	MoneyPerCard    int                        `json:"moneyPerCard"`
	Draw            int                        `json:"draw"`
	Keep            int                        `json:"keep"`
	Reveal          json.RawMessage            `json:"reveal"`
	SizeClass       string                     `json:"sizeClass"`
	Strength        int                        `json:"strength"`
	PlacementRepeat int                        `json:"placementBonusRepeatEachImmediately"`
}

func (e SponsorEffect) when() string {
	var text string
	_ = json.Unmarshal(e.Trigger, &text)
	return text
}
func (e SponsorEffect) event() SponsorTrigger {
	var t SponsorTrigger
	_ = json.Unmarshal(e.Trigger, &t)
	return t
}
func sponsorEffectsUncached(d Definition) ([]SponsorEffect, error) {
	result := []SponsorEffect{}
	for _, raw := range d.Sponsor.Effects {
		var e SponsorEffect
		if err := json.Unmarshal(raw, &e); err != nil {
			return nil, err
		}
		result = append(result, e)
	}
	return result, nil
}

func validateSponsorExpression(raw json.RawMessage) error {
	if len(raw) == 0 {
		return nil
	}
	var n int
	if json.Unmarshal(raw, &n) == nil {
		return nil
	}
	var e SponsorExpression
	if err := json.Unmarshal(raw, &e); err != nil {
		return err
	}
	if e.Var == "cp" || e.Var == "component_size" {
		return nil
	}
	switch e.Op {
	case "switch":
		if e.Key != "chosen_size_class" {
			return fmt.Errorf("未接入赞助商选择变量 %s", e.Key)
		}
	case "count_icons", "track":
	case "sum", "min", "multiply":
		for _, a := range e.Operands {
			if err := validateSponsorExpression(a); err != nil {
				return err
			}
		}
	case "floor_divide":
		return validateSponsorExpression(e.Numerator)
	case "highest_threshold":
		return validateSponsorExpression(e.Metric)
	case "sum_over_components":
		return validateSponsorExpression(e.ComponentMetric)
	case "count":
		if !contains([]string{"other_players", "person_sponsors", "adjacent_distinct_buildings", "universities", "supported_project_tokens", "x_tokens", "donations", "distinct_icons", "animals", "buildings", "uncovered_terrain_hexes", "uncovered_buildable_hexes", "uncovered_placement_bonus_hexes", "uncovered_bonus_hexes", "pouched_cards"}, e.Collection) {
			return fmt.Errorf("未接入赞助商计数 %s", e.Collection)
		}
		var extra struct {
			Conditions []json.RawMessage `json:"conditions"`
		}
		_ = json.Unmarshal(raw, &extra)
		for _, raw := range extra.Conditions {
			var c struct {
				AdjacentEmpty int `json:"adjacentUncoveredBuildableHexesAtLeast"`
			}
			_ = json.Unmarshal(raw, &c)
			if e.Collection != "buildings" || c.AdjacentEmpty <= 0 {
				return fmt.Errorf("建筑计数附加条件尚未接入")
			}
		}
	default:
		return fmt.Errorf("未接入赞助商表达式 %s", e.Op)
	}
	return nil
}
func sponsorProgramUncached(d Definition) error {
	if d.Kind != "sponsor" {
		return fmt.Errorf("%s 不是赞助商牌", d.ID)
	}
	es, err := sponsorEffectsUncached(d)
	if err != nil {
		return err
	}
	for _, e := range es {
		if d.ID == "280" && (e.Op == "suppress_placement_bonuses" && e.when() == "continuous" || e.Op == "optional_relocate_buildings" && e.when() == "on_play") {
			continue
		}
		if e.Op == "immunity" && d.ID == "225" && e.when() == "continuous" {
			// Attack selection reads current ownership of 225. Existing attack
			// markers are not erased or made inactive by admitting this sponsor.
			continue
		}
		if !contains([]string{"optional_choose_one", "special_enclosure_capacity", "ordered_optional_choices", "allow_cover_terrain", "ignore_terrain_adjacency_requirements", "choose_extra_uncovered_map_bonus", "optional_expand_standard_enclosure", "optional_duplicate_built_definition", "choose_and_store", "prohibit_play", "place_card_tokens", "optional_spend_card_token_as_icon", "optional_spend_token_and_play_sponsor", "donation_money_discount", "optional_donate", "search_discard", "find_person_sponsor", "gain", "gain_resources", "paired_gains", "choose_card_source", "optional_build", "optional_tuck_from_hand", "optional_move_action_card", "hire_association_worker", "place_unique_building", "draw_keep_discard", "optional_sell_hand_cards", "hunter", "mark_display_animal", "replace_task_strength", "allow_repeat_support", "discount_animal_cost", "waive_one_animal_requirement", "override_effective_enclosure_size"}, e.Op) {
			return fmt.Errorf("赞助商 %s 的 %s 尚未接入", d.ID, e.Op)
		}
		when := e.when()
		event := e.event()
		if when == "" && !contains([]string{"main_animals_action_plays_completed", "placement_bonus_gained_from_covering_hex", "building_placed", "build_action_placements_completed", "animal_played", "person_sponsor_played", "before_support_project", "icons_added", "hex_covered", "conservation_project_supported"}, event.Event) {
			return fmt.Errorf("赞助商 %s 的触发 %s 尚未接入", d.ID, event.Event)
		}
		if when != "" && !contains([]string{"after_all_other_endgame_appeal", "on_play", "break_income", "game_end", "continuous"}, when) {
			return fmt.Errorf("赞助商时序 %s 尚未接入", when)
		}
		for _, expr := range []json.RawMessage{e.Count, e.Reveal} {
			if err := validateSponsorExpression(expr); err != nil {
				return fmt.Errorf("赞助商 %s: %w", d.ID, err)
			}
		}
		for _, expr := range e.Compute {
			if err := validateSponsorExpression(expr); err != nil {
				return err
			}
		}
		for _, c := range e.Conditions {
			if !contains([]string{"gte", "all_buildable_hexes_covered", "all_border_buildable_hexes_covered", "all_remaining_terrain_hexes_connected", "all_placement_bonus_hexes_covered"}, c.Op) {
				return fmt.Errorf("赞助商条件 %s 尚未接入", c.Op)
			}
			if c.Op == "gte" {
				if err := validateSponsorExpression(c.Left); err != nil {
					return err
				}
			}
		}
	}
	return nil
}
func (s *State) checkSponsors() error {
	for _, p := range s.Players {
		for _, id := range p.Played {
			d, err := s.definition(id)
			if err != nil {
				return err
			}
			if d.Kind == "sponsor" {
				if err = sponsorProgram(d); err != nil {
					return err
				}
			}
		}
	}
	return nil
}
func (s *State) sponsorRequirements(p *Player, d Definition) error {
	icons, err := s.Icons(p.ID)
	if err != nil {
		return err
	}
	var reasons []string
	for _, c := range d.Sponsor.Requirements {
		ok := false
		reason := ""
		switch c.Op {
		case "action_card_upgraded":
			_, ok = s.effectiveAction(p, c.Action)
			reason = trainingLabel(c.Action) + "行动卡须升到 II"
		case "icon_count_at_least":
			ok = icons[canonicalTag(c.Tag)] >= c.Count
			reason = fmt.Sprintf("还缺 %d 枚%s图标", c.Count-icons[canonicalTag(c.Tag)], trainingLabel(canonicalTag(c.Tag)))
		case "building_count_at_least":
			count := 0
			for _, b := range p.Enclosures {
				if b.Kind == c.Building {
					count++
				}
			}
			ok = count >= c.Count
			reason = fmt.Sprintf("还缺 %d 个%s", c.Count-count, trainingLabel(c.Building))
		case "owned_partner_zoos_at_least":
			ok = len(p.Partners) >= c.Count
			reason = fmt.Sprintf("还缺 %d 个合作动物园", c.Count-len(p.Partners))
		case "track_at_most", "track_at_least":
			value, exists := map[string]int{"appeal": p.Appeal, "reputation": p.Reputation, "conservation": p.Conservation}[c.Track]
			if !exists {
				return fmt.Errorf("未知条件轨道")
			}
			if c.Op == "track_at_most" {
				ok = value <= c.Count
				reason = fmt.Sprintf("%s至多 %d，目前 %d", trainingLabel(c.Track), c.Count, value)
			} else {
				ok = value >= c.Count
				reason = fmt.Sprintf("%s还差 %d（需要 %d）", trainingLabel(c.Track), c.Count-value, c.Count)
			}
		default:
			return fmt.Errorf("未接入赞助商条件 %s", c.Op)
		}
		if !ok {
			reasons = append(reasons, reason)
		}
	}
	if len(reasons) > 0 {
		return fmt.Errorf("%s", strings.Join(reasons, "；"))
	}
	return nil
}
func (s *State) beginSponsors(p *Player, c Command, power int, up bool) error {
	if len(c.Cards) > 1 {
		return fmt.Errorf("赞助商牌须逐张打出并完整结算，再选择下一张")
	}
	if err := s.checkSponsors(); err != nil {
		return err
	}
	budget := power
	if up {
		budget++
	}
	_, _, variant := s.startingActionCard(p, "sponsors")
	s.Resolution = s.inheritStartingBorrow(&Resolution{Player: p.ID, Action: "sponsors", Variant: variant, Power: power, Upgraded: up, Remaining: budget, Phase: "main", SponsorMode: c.Mode})
	s.Resolution.SponsorMainStarted = s.Resolution.sponsorExtraInput() == ""
	if !s.Resolution.SponsorMainStarted {
		if len(c.Cards) > 0 {
			return fmt.Errorf("赞助商%d须先选择行动前兑换或保留兑换，再执行主行动", variant)
		}
		s.Resolution.SponsorWindow = "before"
		return s.resumeResolution()
	}
	if c.Mode == "money" {
		if len(c.Cards) > 0 {
			return fmt.Errorf("收入与打牌只能选择一项")
		}
		s.Resolution.Closed = true
		if err := s.sponsors(p, c, power, up); err != nil {
			return err
		}
	} else if len(c.Cards) == 1 {
		if err := s.admitSponsor(c); err != nil {
			return err
		}
	}
	return s.resumeResolution()
}
func sponsorShapeKey(cells []Hex) string {
	xs := append([]Hex{}, cells...)
	sort.Slice(xs, func(i, j int) bool {
		if xs[i].Q == xs[j].Q {
			return xs[i].R < xs[j].R
		}
		return xs[i].Q < xs[j].Q
	})
	if len(xs) == 0 {
		return ""
	}
	origin := xs[0]
	var out strings.Builder
	for _, h := range xs {
		fmt.Fprintf(&out, "%d,%d;", h.Q-origin.Q, h.R-origin.R)
	}
	return out.String()
}
func (s *State) placeSponsorBuilding(p *Player, d Definition, cells []Hex) error {
	b := d.Sponsor.UniqueBuilding
	if !b.Present {
		if len(cells) > 0 {
			return fmt.Errorf("本赞助商没有独有建筑")
		}
		return nil
	}
	shape := []Hex{}
	for _, h := range b.Cells {
		shape = append(shape, Hex{h[0], h[1]})
	}
	match := false
	for rotation := 0; rotation < 6; rotation++ {
		if sponsorShapeKey(Transform(shape, rotation, false, Hex{})) == sponsorShapeKey(cells) {
			match = true
		}
	}
	if !match {
		return fmt.Errorf("独有建筑必须使用本牌形状，只能旋转，不能镜像")
	}
	_, up := s.effectiveAction(p, "build")
	if d.ID == "279" {
		if len(p.Enclosures) == 0 {
			return fmt.Errorf("海底隧道必须连接已有建筑")
		}
		for _, h := range cells {
			water := false
			for _, cell := range boardReadOnly(p) {
				if cell.Hex == h && liveTerrain(p, cell) == "water" {
					water = true
				}
			}
			if !water {
				return fmt.Errorf("海底隧道的两格必须都覆盖水域")
			}
		}
	}
	if err := validateBuildTerrain(p, cells, up, d.ID == "257", d.ID == "279" || contains(p.Played, "219")); err != nil {
		return err
	}
	if !contains(p.Played, "219") && (terrainNeighborCount(p, cells, "water") < max(b.Water, b.Placement.Water) || terrainNeighborCount(p, cells, "rock") < max(b.Rock, b.Placement.Rock)) {
		return fmt.Errorf("独有建筑的水岩邻接不足")
	}
	n := 0
	for _, h := range cells {
		if borderHex(p, h) {
			n++
		}
	}
	if n < b.Placement.MinBorder {
		return fmt.Errorf("独有建筑须覆盖至少%d个边界格", b.Placement.MinBorder)
	}
	building := Enclosure{ID: nextBuildingID(p), Kind: "sponsor:" + d.ID, Cells: cells}
	if d.ID == "279" {
		building.Kind = "tunnel"
		building.Spaces = map[string]int{}
	}
	p.Enclosures = append(p.Enclosures, building)
	return nil
}
func (s *State) sponsorRuntime(id string, e SponsorEffect) RuntimeEffect {
	x := s.Resolution.effect(id, "sponsor_effect", 0, "")
	x.Sponsor = &e
	return x
}
func (s *State) admitSponsor(c Command) error {
	r := s.Resolution
	previousGroups := len(r.Groups)
	p := &s.Players[r.Player]
	if len(c.Cards) != 1 || r.Closed || r.Played > 0 && !r.Upgraded {
		return fmt.Errorf("请选择本次仍可打出的1张赞助商")
	}
	id := c.Cards[0]
	d, err := s.definition(id)
	if err != nil {
		return err
	}
	if err = sponsorProgram(d); err != nil {
		return err
	}
	if err = s.sponsorRequirements(p, d); err != nil {
		return err
	}
	level := effectiveSponsorLevel(p, d)
	if c.SponsorDiscount {
		if r.Action != "sponsors" || r.Variant != 3 || !r.Upgraded || !r.SponsorDiscountAvailable || r.SponsorWindow != "main" {
			return fmt.Errorf("本次没有可用的赞助商3等级折扣")
		}
		// v27 provisional policy: discounts may make a card free, never add
		// strength to the budget by making its effective level negative.
		level = max(0, level-2)
	}
	if level > r.Remaining {
		return fmt.Errorf("剩余赞助商等级预算%d不足", r.Remaining)
	}
	if contains(p.Played, id) {
		return fmt.Errorf("赞助商已经在园内")
	}
	from := -1
	if !contains(p.Hand, id) {
		from = slices.Index(s.Display, id)
		if !r.Upgraded || from < 0 || from+1 > ReputationRange(p.Reputation) {
			return fmt.Errorf("赞助商不在手牌或当前声望范围内")
		}
	}
	if from >= 0 && p.Money < from+1 {
		return fmt.Errorf("必须先支付公共槽位费用%d", from+1)
	}
	before, err := s.Icons(p.ID)
	if err != nil {
		return err
	}
	if err = s.placeSponsorBuilding(p, d, c.Cells); err != nil {
		return err
	}
	if from >= 0 {
		p.Money -= from + 1
		if _, err = s.leaveDisplay(from, false); err != nil {
			return err
		}
	} else {
		p.Hand = remove(p.Hand, id)
	}
	p.Played = append(p.Played, id)
	if c.SponsorDiscount {
		r.SponsorDiscountAvailable = false
	}
	r.Played++
	r.Remaining -= level
	group := []RuntimeEffect{}
	for _, reward := range []struct {
		kind string
		n    int
	}{{"appeal", d.Sponsor.PrintedRewards.Appeal}, {"conservation", d.Sponsor.PrintedRewards.Conservation}, {"reputation", d.Sponsor.PrintedRewards.Reputation}} {
		if reward.n > 0 {
			e := r.effect(id, "gain", reward.n, "")
			e.Resource = reward.kind
			group = append(group, e)
		}
	}
	es, _ := sponsorEffects(d)
	if err = s.initializeSponsorTokens(p, id, es); err != nil {
		return err
	}
	for _, e := range es {
		if e.when() == "on_play" && e.Op != "place_unique_building" && e.Op != "place_card_tokens" {
			group = append(group, s.sponsorRuntime(id, e))
		}
	}
	if len(group) > 0 {
		r.Groups = append([][]RuntimeEffect{group}, r.Groups...)
	}
	personPlayed := contains(s.Options.PromoPacks, "dice-tower-2024") && contains(s.personSponsors(), id)
	if err = s.queueCardTriggers(p, before, personPlayed); err != nil {
		return err
	}
	if d.Sponsor.UniqueBuilding.Present {
		if d.ID == "279" {
			s.queueNewSpecialEnclosure(p, p.Enclosures[len(p.Enclosures)-1])
		}
		repeat := 1
		for _, e := range es {
			if e.Op == "place_unique_building" && e.PlacementRepeat == 2 {
				repeat = 2
			}
		}
		if err = s.placementRewardsRepeated(p, c.Cells, repeat); err != nil {
			return err
		}
	}
	// Admission, printed icons and the mandatory building are simultaneous
	// rewards of this card. Preserve the player's choice of their order.
	added := len(r.Groups) - previousGroups
	if added > 1 {
		combined := []RuntimeEffect{}
		for _, g := range r.Groups[:added] {
			combined = append(combined, g...)
		}
		r.Groups = append([][]RuntimeEffect{combined}, r.Groups[added:]...)
	}
	s.log(fmt.Sprintf("%s 打出原版赞助商 %s，等级%d，剩余预算%d；先结算全部即时效果", p.Name, id, level, r.Remaining))
	return nil
}
func (s *State) queueIconTriggers(actor *Player, before map[string]int) error {
	return s.queueCardTriggers(actor, before, false)
}

func (s *State) queueCardTriggers(actor *Player, before map[string]int, personPlayed bool) error {
	after, err := s.Icons(actor.ID)
	if err != nil {
		return err
	}
	if s.Resolution == nil {
		return nil
	}
	for owner, q := range s.Players {
		group := []RuntimeEffect{}
		for _, id := range q.Played {
			d, err := s.definition(id)
			if err != nil {
				return err
			}
			if d.Kind != "sponsor" {
				continue
			}
			if err = sponsorProgram(d); err != nil {
				return err
			}
			es, _ := sponsorEffects(d)
			for _, e := range es {
				t := e.event()
				if owner != actor.ID && t.Scope != "any_zoo" {
					continue
				}
				var n int
				switch t.Event {
				case "person_sponsor_played":
					if personPlayed {
						n = 1
					}
				case "icons_added":
					n = max(0, after[canonicalTag(t.Tag)]-before[canonicalTag(t.Tag)])
					if t.Multiplicity == "per_new_distinct_type" {
						n = 0
						for _, tag := range iconTypes(t.Groups, t.AllowedTypes) {
							tag = canonicalTag(tag)
							if before[tag] == 0 && after[tag] > 0 {
								n++
							}
						}
					}
				default:
					continue
				}
				for i := 0; i < n; i++ {
					x := s.sponsorRuntime(id, e)
					if strings.HasPrefix(t.Timing, "after_action") {
						s.Resolution.After = append(s.Resolution.After, x)
					} else {
						group = append(group, x)
					}
				}
			}
		}
		if len(group) == 0 {
			continue
		}
		if owner != s.Resolution.Player {
			// Money/appeal-only reactions require no choice and cannot interrupt
			// with track milestones. Resolve them immediately for their owner.
			automatic := true
			for _, x := range group {
				if x.Sponsor == nil || x.Sponsor.Op != "gain" || !contains([]string{"money", "appeal"}, x.Sponsor.Resource) {
					automatic = false
				}
			}
			if automatic {
				for _, x := range group {
					n, err := s.sponsorNumber(owner, x.Sponsor.Count, nil)
					if err != nil {
						return err
					}
					if err = s.gain(&s.Players[owner], x.Sponsor.Resource, n); err != nil {
						return err
					}
					s.log(fmt.Sprintf("%s 的赞助商 %s 即时触发：%s +%d", q.Name, x.Source, trainingLabel(x.Sponsor.Resource), n))
				}
				continue
			}
			e := s.Resolution.effect(q.Name, "group", 0, "")
			e.Owner = &owner
			e.Children = group
			group = []RuntimeEffect{e}
		}
		// Effects caused by the same admission share one owner-controlled group.
		if len(s.Resolution.Groups) > 0 {
			s.Resolution.Groups[0] = append(s.Resolution.Groups[0], group...)
		} else {
			s.Resolution.Groups = append(s.Resolution.Groups, group)
		}
	}
	return nil
}
func (s *State) executeSponsorEffect(runtime RuntimeEffect) error {
	e := runtime.Sponsor
	p := &s.Players[s.Resolution.Player]
	if e == nil {
		return fmt.Errorf("缺少赞助商效果程序")
	}
	ok, err := s.sponsorConditions(p.ID, e.Conditions)
	if err != nil || !ok {
		return err
	}
	n := 0
	if len(e.Count) > 0 {
		n, err = s.sponsorNumber(p.ID, e.Count, nil)
		if err != nil {
			return err
		}
	}
	switch e.Op {
	case "find_person_sponsor":
		return s.findPersonSponsor(p, "宣传团队", true)
	case "optional_relocate_buildings":
		if runtime.Source != "280" {
			return fmt.Errorf("未知建筑搬迁来源")
		}
		s.input("reconstruction", runtime.Source, 3, nil)
	case "optional_choose_one":
		if runtime.Source != "270" {
			return fmt.Errorf("尚未接入该赞助商的多选效果")
		}
		s.input("expedition", runtime.Source, 1, s.expeditionPeople(p))
	case "optional_expand_standard_enclosure":
		s.input("expandEnclosure", runtime.Source, 1, nil)
	case "choose_and_store":
		if runtime.Source != "227" {
			return fmt.Errorf("未知赞助商持久选择")
		}
		s.input("wazaSize", runtime.Source, 1, []string{"small", "large"})
	case "optional_spend_token_and_play_sponsor":
		if p.CardTokens[runtime.Source] > 0 && contains(p.Played, runtime.Source) {
			s.input("tokenSponsor", runtime.Source, 1, nil)
		}
	case "optional_donate":
		s.input("sponsorDonation", runtime.Source, 1, nil)
	case "search_discard":
		if runtime.Source != "275" {
			return fmt.Errorf("未知弃牌检索过滤条件")
		}
		ids := []string{}
		for _, id := range s.Discard {
			d, err := s.definition(id)
			if err != nil {
				return err
			}
			if d.Kind == "animal" {
				for _, tag := range d.Animal.Tags {
					if canonicalTag(tag) == "petting" {
						ids = append(ids, id)
						break
					}
				}
			}
		}
		if len(ids) > 0 {
			s.input("discardPet", runtime.Source, 1, ids)
		}
	case "gain":
		return s.gain(p, canonicalResource(e.Resource), n)
	case "gain_resources":
		for _, kind := range []string{"money", "appeal", "conservation", "reputation", "x_tokens"} {
			if v := e.Resources[kind]; v > 0 {
				if err := s.gain(p, canonicalResource(kind), v); err != nil {
					return err
				}
			}
		}
		return nil
	case "paired_gains":
		vars := map[string]int{}
		keys := []string{}
		for k := range e.Compute {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			v, err := s.sponsorNumber(p.ID, e.Compute[k], vars)
			if err != nil {
				return err
			}
			vars[k] = v
		}
		for _, g := range e.Gains {
			v, err := s.sponsorNumber(p.ID, g.Count, vars)
			if err != nil {
				return err
			}
			for i := range s.Players {
				if g.Target == "owner" && i != p.ID || g.Target == "each_other_player" && i == p.ID {
					continue
				}
				if err = s.gain(&s.Players[i], canonicalResource(g.Resource), v); err != nil {
					return err
				}
			}
		}
		return nil
	case "choose_card_source":
		s.input("takeInRange", runtime.Source, 1, nil)
	case "optional_build":
		s.input("freeBuilding", runtime.Source, 1, []string{strings.Replace(e.Building, "standard_enclosure_", "standard_", 1)})
	case "optional_tuck_from_hand":
		source := runtime.Source
		if runtime.Tag == "source_removed" {
			source = "removed:" + source
		}
		s.input("animalPouch", source, e.MaxCards, nil)
	case "optional_move_action_card":
		s.input("clever", runtime.Source, 1, nil)
	case "mark_display_animal":
		_, err = s.executeAnimalChoiceEffect(RuntimeEffect{Op: "mark", Source: runtime.Source})
		return err
	case "hire_association_worker":
		return s.gain(p, "worker", max(1, n))
	case "optional_sell_hand_cards":
		s.input("sun_bathing", runtime.Source, e.MaxCards, nil)
	case "draw_keep_discard":
		cards := []string{}
		for i := 0; i < e.Draw; i++ {
			if id := s.draw(); id != "" {
				cards = append(cards, id)
			}
		}
		if len(cards) > 0 {
			s.input("perception", runtime.Source, min(e.Keep, len(cards)), cards)
		}
	case "hunter":
		v, err := s.sponsorNumber(p.ID, e.Reveal, nil)
		if err != nil {
			return err
		}
		return s.executeEffect(RuntimeEffect{Op: "hunter", Source: runtime.Source, Amount: v})
	default:
		return fmt.Errorf("赞助商操作 %s 不能在此时执行", e.Op)
	}
	return nil
}
func canonicalResource(r string) string {
	if r == "x_tokens" {
		return "x"
	}
	return r
}
func (s *State) sponsorModifiers(p *Player, op string) []SponsorEffect {
	es := []SponsorEffect{}
	for _, modifier := range s.sponsorModifierSources(p, op) {
		es = append(es, modifier.Effect)
	}
	return es
}

type sponsorModifierSource struct {
	ID     string
	Name   string
	Effect SponsorEffect
}

func (s *State) sponsorModifierSources(p *Player, op string) []sponsorModifierSource {
	es := []sponsorModifierSource{}
	for _, id := range p.Played {
		d, err := s.definition(id)
		if err != nil || d.Kind != "sponsor" {
			continue
		}
		fs, _ := sponsorEffects(d)
		for _, e := range fs {
			if e.when() == "continuous" && e.Op == op {
				es = append(es, sponsorModifierSource{ID: id, Name: d.Name, Effect: e})
			}
		}
	}
	return es
}

func (s *State) sponsorCoverageEffects(p *Player, cells []Hex) ([]RuntimeEffect, error) {
	result := []RuntimeEffect{}
	for _, id := range p.Played {
		d, err := s.definition(id)
		if err != nil {
			return nil, err
		}
		if d.Kind != "sponsor" {
			continue
		}
		if err = sponsorProgram(d); err != nil {
			return nil, err
		}
		es, _ := sponsorEffects(d)
		for _, e := range es {
			t := e.event()
			if t.Event != "hex_covered" {
				continue
			}
			for _, h := range cells {
				match := true
				for _, c := range t.Conditions {
					if c.Op != "adjacent_to_at_least_one_uncovered_terrain_hex" {
						return nil, fmt.Errorf("覆盖赞助商条件尚未接入")
					}
					touch := false
					for _, cell := range boardReadOnly(p) {
						if cell.Terrain == c.Terrain && !covered(p, cell.Hex) && adjacent(h, cell.Hex) {
							touch = true
						}
					}
					match = match && touch
				}
				if match {
					result = append(result, s.sponsorRuntime(id, e))
				}
			}
		}
	}
	return result, nil
}
func (s *State) EvaluateSponsor(player int, id string) (FinalResult, error) {
	r := FinalResult{Player: player, ID: id}
	d, err := s.definition(id)
	if err != nil {
		return r, err
	}
	r.Key = d.Key
	if err = sponsorProgram(d); err != nil {
		return r, err
	}
	es, _ := sponsorEffects(d)
	for _, e := range es {
		if e.when() != "game_end" {
			continue
		}
		if e.Op != "gain" {
			return r, fmt.Errorf("赞助商终局操作尚未接入")
		}
		ok, err := s.sponsorConditions(player, e.Conditions)
		if err != nil {
			return r, err
		}
		if !ok {
			continue
		}
		n, err := s.sponsorNumber(player, e.Count, nil)
		if err != nil {
			return r, err
		}
		switch e.Resource {
		case "appeal":
			r.Appeal += n
		case "conservation":
			r.Conservation += n
		default:
			return r, fmt.Errorf("未知赞助商终局收益")
		}
	}
	return r, nil
}
