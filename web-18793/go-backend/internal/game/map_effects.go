package game

import (
	"encoding/json"
	"fmt"
	"slices"
)

type MapEffect struct {
	RescueHandler         string          `json:"rescueHandler"`
	Op                    string          `json:"op"`
	Resource              string          `json:"resource"`
	Count                 int             `json:"count"`
	CountAll              bool            `json:"-"`
	Repeat                int             `json:"repeat"`
	Maximum               int             `json:"maximum"`
	AppealEach            int             `json:"appealPerCard"`
	Definition            string          `json:"definitionId"`
	Choices               []string        `json:"choices"`
	Timing                string          `json:"timing"`
	AbilityID             string          `json:"abilityId"`
	Choice                json.RawMessage `json:"choice"`
	OtherDrawnDestination string          `json:"otherDrawnCardsDestination"`
	Filter                struct {
		Kind string `json:"kind"`
	} `json:"filter"`
}

// "all" is a distinct quantity, never an implicit zero. Catalog definitions
// retain it even when the corresponding operation is not implemented yet.
func (f *MapEffect) UnmarshalJSON(data []byte) error {
	type plain MapEffect
	v := struct {
		*plain
		Count json.RawMessage `json:"count"`
	}{plain: (*plain)(f)}
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	if len(v.Count) == 0 {
		return nil
	}
	if err := json.Unmarshal(v.Count, &f.Count); err == nil {
		return nil
	}
	var text string
	if err := json.Unmarshal(v.Count, &text); err != nil || text != "all" {
		return fmt.Errorf("地图效果 %s 的数量无效：%s", f.Op, v.Count)
	}
	f.CountAll = true
	return nil
}

type MapBonus struct {
	ID        string      `json:"id"`
	Immediate []MapEffect `json:"immediate"`
	Income    []MapEffect `json:"income"`
}
type MapSlot struct {
	Ordinal int         `json:"ordinal"`
	Effects []MapEffect `json:"effects"`
}
type MapSpecial struct {
	ContinentAreas []struct {
		Continent string   `json:"continent"`
		Cells     []string `json:"cells"`
	} `json:"continentAreas"`
	ID         string      `json:"id"`
	Cell       [2]int      `json:"cell"`
	Cells      [][2]int    `json:"cells"`
	Activation [][2]int    `json:"activationCells"`
	Regions    []MapRegion `json:"regions"`
	People     struct {
		Base   []string `json:"baseCardIds"`
		Marine []string `json:"marineCardIds"`
	} `json:"personClassification"`
}

type MapRegion struct {
	ID        string      `json:"id"`
	Name      string      `json:"nameZh"`
	Cells     [][2]int    `json:"cells"`
	Immediate []MapEffect `json:"immediateOnTransitionToComplete"`
	Income    []MapEffect `json:"incomeWhileComplete"`
}

func mapFor(p *Player) MapDefinition {
	id := p.MapID
	if id == "" {
		id = "0"
	}
	d, _ := mapDefinition(id)
	return d
}
func specialFor(p *Player) MapSpecial {
	var x MapSpecial
	_ = json.Unmarshal(mapFor(p).Special, &x)
	return x
}
func covered(p *Player, h Hex) bool {
	for _, b := range p.Enclosures {
		if slices.Contains(b.Cells, h) {
			return true
		}
	}
	return false
}
func allCovered(p *Player, hs [][2]int) bool {
	if len(hs) == 0 {
		return false
	}
	for _, h := range hs {
		if !covered(p, Hex{h[0], h[1]}) {
			return false
		}
	}
	return true
}
func effectiveEnclosureSize(p *Player, b Enclosure) int {
	return combinedStandardCapacity(p, b)
}
func mapIncome(p *Player) int {
	x := specialFor(p)
	n := 0
	if x.ID == "caves_storage" {
		n += 2 * len(p.Stored)
	}
	if x.ID == "park_restaurant" {
		for _, b := range p.Enclosures {
			for _, h := range b.Cells {
				if adjacent(h, Hex{x.Cell[0], x.Cell[1]}) {
					n++
				}
			}
		}
	}
	if x.ID == "ice_cream_parlors" && allCovered(p, x.Cells) {
		for _, b := range p.Enclosures {
			if b.Kind == "kiosk" {
				n++
			}
		}
	}
	return n
}

// The geometry files are also the source of development and cube rewards.
// Compiling an unknown operation fails; it never becomes a no-op.
func (s *State) mapEffects(source string, facts []MapEffect, timing string) ([]RuntimeEffect, error) {
	r := s.Resolution
	if r == nil {
		return nil, fmt.Errorf("地图奖励缺少结算上下文")
	}
	// Some independently transcribed sources spell a single ability as a
	// multi-operation program. Recognize the exact program, never silently
	// drop its selection, departure, or refill instructions.
	if len(facts) == 2 && facts[0].Op == "choose_unmarked_display_animal" && facts[1].Op == "place_owner_marker_on_selected_card" {
		facts = []MapEffect{{Op: "mark_display_animal", Count: 1}}
	}
	if len(facts) == 2 && facts[0].Op == "discard_lowest_occupied_display_folder" && facts[0].Count == 1 && facts[1].Op == "replenish_display" {
		facts = []MapEffect{{Op: "map_wave", Count: 1}}
	}
	if len(facts) == 3 && facts[0].Op == "select_display_animals" && facts[0].Count == 1 && facts[1].Op == "discard_selected_display_card_and_gain_appeal" && facts[2].Op == "defer_display_refill_to_turn_end" {
		facts = []MapEffect{{Op: "shark_attack", Count: 1}}
	}
	if len(facts) == 2 && facts[0].Op == "draw_final_scoring_cards" && facts[0].Count == 1 && facts[1].Op == "discard_final_scoring_cards" && facts[1].Count == 1 && string(facts[1].Choice) == `"any_currently_held_including_newly_drawn"` {
		// Map 12's exact program is Adapt 1: draw a final-scoring card,
		// then discard one from the combined old and new objectives.
		facts = []MapEffect{{Op: "adaptation", Count: 1}}
	}
	if len(facts) == 3 && facts[0].Op == "shuffle_discard_pile_face_down_and_draw" && facts[0].Count == 3 && facts[1].Op == "choose_one_drawn_card_to_hand" && facts[1].Count == 1 && facts[1].OtherDrawnDestination == "discard" && facts[2].Op == "restore_discard_pile_face_up" {
		facts = []MapEffect{{Op: "scavenging", Count: 3}}
	}
	out := []RuntimeEffect{}
	for _, f := range facts {
		allAnimals := f.CountAll && f.Op == "take_display_cards" && f.Filter.Kind == "animal"
		if f.CountAll && !allAnimals {
			return nil, fmt.Errorf("地图奖励 %s 的全部目标操作 %s 尚未接入", source, f.Op)
		}
		e := r.effect(source, "", f.Count, "")
		e.Resource = f.Resource
		if e.Resource == "x_tokens" {
			e.Resource = "x"
		}
		switch f.Op {
		case "optional_digging":
			if f.RescueHandler != "map10_rescue_station" || f.Count != 1 {
				return nil, fmt.Errorf("未知地图刨挖处理器")
			}
			e.Op = "rescue_digging"
		case "remove_continent_area_marker":
			e.Op = "continent_marker"
		case "shark_attack":
			e.Op = "shark_attack"
		case "take_display_cards":
			if !allAnimals {
				return nil, fmt.Errorf("地图取牌过滤器尚未接入")
			}
			e.Op = "animal_magnet"
		case "map_wave":
			e.Op = "map_wave"
		case "mark_display_animal":
			e.Op = "mark"
			if r.Action != "break" && r.Phase == "main" {
				r.After = append(r.After, e)
			} else {
				out = append(out, e)
			}
			continue
		case "gain":
			e.Op = "gain"
		case "hire_worker":
			e.Op = "gain"
			e.Resource = "worker"
		case "store_hand_card":
			e.Op = "store_card"
		case "hunter":
			e.Op = "hunter"
		case "scavenging":
			e.Op = "scavenging"
		case "adaptation":
			e.Op = "adapt"
		case "optional_remove_empty_standard_enclosure":
			e.Op = "sawing"
		case "return_association_worker":
			e.Op = "return_worker"
		case "unlock_map_ability":
			if f.AbilityID != "tournament_discard_boost" {
				return nil, fmt.Errorf("地图能力 %s 尚未接入", f.AbilityID)
			}
			e.Op = "unlock_discard_boost"
		case "upgrade_action_card":
			e.Op = "upgrade_action"
		case "snap":
			e.Op = "snapping_1"
			if e.Amount == 0 {
				e.Amount = 1
			}
		case "take_card":
			e.Op = "take_in_range"
		case "optional_build":
			e.Op = "free_build"
			e.Tag = f.Definition
		case "optional_choose_and_build":
			e.Op = "free_build_choice"
			for _, id := range f.Choices {
				e.Children = append(e.Children, RuntimeEffect{Tag: id})
			}
		case "optional_move_action_card":
			count := max(1, f.Repeat)
			e.Op = "clever"
			e.Amount = 0
			for j := 0; j < count; j++ {
				if j > 0 {
					e = r.effect(source, "clever", 0, "")
				}
				if r.Action != "break" && r.Phase == "main" {
					r.After = append(r.After, e)
				} else {
					out = append(out, e)
				}
			}
			continue
		case "gain_partner_zoo":
			e.Op = "gain_partner"
		case "gain_university":
			e.Op = "gain_university"
		case "optional_pouch_hand_cards":
			e.Op = "pouch"
			e.Amount = f.Maximum
			e.Resource = fmt.Sprint(f.AppealEach)
		case "optional_play_sponsor_for_money":
			e.Op = "marketing"
		case "optional_play_sponsor":
			// Map 9 uses the same printed pay-card-level icon.
			e.Op = "marketing"
		case "optional_extra_action":
			e.Op = "extra_action"
			r.After = append(r.After, e)
			continue
		case "place_multiplier_token":
			e.Op = "place_multiplier"
		default:
			return nil, fmt.Errorf("地图奖励 %s 的 %s 尚未接入", source, f.Op)
		}
		out = append(out, e)
	}
	return out, nil
}
func (s *State) queueMapEffects(source string, fs []MapEffect) error {
	es, err := s.mapEffects(source, fs, "")
	if err != nil {
		return err
	}
	if len(es) > 0 {
		s.Resolution.Groups = append([][]RuntimeEffect{es}, s.Resolution.Groups...)
	}
	return nil
}
func (s *State) developmentReward(p *Player, kind string) error {
	return s.developmentEffects(p, s.developmentFacts(p, kind))
}

// Snapshot the earned slot before later choices can grant more universities.
func (s *State) developmentFacts(p *Player, kind string) []MapEffect {
	result := []MapEffect{}
	d := mapFor(p)
	slots := d.PartnerSlots
	n := len(p.Partners)
	if kind == "university" {
		slots = d.UniversitySlots
		n = len(p.Universities)
	}
	for _, v := range slots {
		if v.Ordinal == n {
			result = append(result, v.Effects...)
		}
	}
	for _, v := range d.PairedDevelopment {
		if len(p.Partners) >= v.Partners && len(p.Universities) >= v.Universities && !contains(p.DevelopmentClaims, v.Ordinal) {
			p.DevelopmentClaims = append(p.DevelopmentClaims, v.Ordinal)
			result = append(result, v.Effects...)
		}
	}
	return result
}
func (s *State) placementRewards(p *Player, cells []Hex) error {
	return s.placementRewardsRepeated(p, cells, 1)
}
func (s *State) placementRewardsRepeated(p *Player, cells []Hex, repeat int) error {
	r := s.Resolution
	effects, err := s.sponsorCoverageEffects(p, cells)
	if err != nil {
		return err
	}
	d := mapFor(p)
	suppressed := len(s.sponsorModifiers(p, "suppress_placement_bonuses")) > 0
	for _, h := range cells {
		for _, c := range boardReadOnly(p) {
			if suppressed || c.Hex != h || c.Bonus == "" {
				continue
			}
			b, ok := d.PlacementBonuses[c.Bonus]
			if !ok {
				return fmt.Errorf("地图奖励 %s 没有定义", c.Bonus)
			}
			if repeat > 1 {
				effects = append(effects, r.effect("发掘场："+b.Name, "repeat_map_bonus", repeat, c.Bonus))
			} else {
				es, err := s.mapEffects("地图覆盖："+b.Name, b.Effects, b.Timing)
				if err != nil {
					return err
				}
				effects = append(effects, es...)
			}
			if contains(p.Played, "221") && borderHex(p, h) {
				// v28: one archeologist event per physically covered border
				// bonus. Duplicating its reward does not cover the cell again.
				effects = append(effects, r.effect("221", "archeologist", 1, ""))
			}
		}
	}
	x := specialFor(p)
	for _, region := range x.Regions {
		if !allCovered(p, region.Cells) {
			continue
		}
		newlyComplete := false
		for _, h := range region.Cells {
			if slices.Contains(cells, Hex{h[0], h[1]}) {
				newlyComplete = true
				break
			}
		}
		if newlyComplete {
			es, err := s.mapEffects("分区建成："+region.Name, region.Immediate, "")
			if err != nil {
				return err
			}
			effects = append(effects, es...)
		}
	}
	if x.ID == "artificial_intelligence" {
		for _, h := range x.Cells {
			if slices.Contains(cells, Hex{h[0], h[1]}) {
				s.log(p.Name + " 盖住 AI 标记：后续行动使用新的强度，正在执行的行动强度不变")
			}
		}
	}
	if x.ID == "hollywood_hills" && !suppressed {
		for _, h := range x.Cells {
			if slices.Contains(cells, Hex{h[0], h[1]}) {
				effects = append(effects, r.effect("好莱坞 H 格", "reveal_sponsor", 1, ""))
			}
		}
	}
	// Completion concerns the originally buildable land. Covering additional
	// water/rock with 219 cannot turn an already complete zoo into a new one.
	// Cut Down can expose land again; filling that gap earns completion again.
	addedLand := false
	for _, c := range boardReadOnly(p) {
		if c.Terrain == "land" && slices.Contains(cells, c.Hex) {
			addedLand = true
			break
		}
	}
	if full, err := boardCondition(p, "every_buildable_hex_covered"); err != nil {
		return err
	} else if full && addedLand && !s.reconstructionCompletionSuppressed(p) {
		es, err := s.mapEffects("地图铺满", d.FullCoverage.Effects, "")
		if err != nil {
			return err
		}
		effects = append(effects, es...)
	}
	if len(effects) > 0 {
		r.Groups = append([][]RuntimeEffect{effects}, r.Groups...)
	}
	return nil
}
