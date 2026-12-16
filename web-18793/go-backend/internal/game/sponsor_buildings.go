package game

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

func (s *State) engineerOptions(p *Player, r *Resolution) []string {
	if !contains(p.Played, "217") {
		return nil
	}
	result := []string{}
	for _, key := range r.Tasks {
		kind, _, _ := strings.Cut(key, ":")
		if contains([]string{"enclosure", "kiosk", "pavilion"}, kind) && !contains(result, key) {
			result = append(result, key)
		}
	}
	// The marine extra is built by this execution too. Keep it separate from
	// Tasks so it does not consume the ordinary type allowance (glossary + 217).
	if r.ExtraBuildingDone {
		key := "pavilion:1"
		if r.Variant == 2 {
			key = "kiosk:1"
		}
		if !contains(result, key) {
			result = append(result, key)
		}
	}
	return result
}
func (s *State) copyBuiltBuilding(c Command, in *EffectInput) error {
	if c.Choice == "skip" {
		return nil
	}
	if !contains(in.Cards, c.Target) {
		return fmt.Errorf("工程师只能复制本次建造行动所建的一种非特殊建筑")
	}
	kind, sizeText, _ := strings.Cut(c.Target, ":")
	size, err := strconv.Atoi(sizeText)
	if err != nil || size != len(c.Cells) {
		return fmt.Errorf("复制的建筑须匹配原来的种类和格数")
	}
	r := s.Resolution
	if r.Action != "build" || !r.Closed || !r.EngineerOffered {
		return fmt.Errorf("不在工程师的额外建造窗口")
	}
	p := &s.Players[r.Player]
	price, credited, err := marineBuildTerrainPrice(p, r, c.Cells)
	if err != nil {
		return err
	}
	if err := s.placePaidBuildingWithPrice(p, Building{Kind: kind, Cells: c.Cells}, r.Upgraded, price, r.Variant == 4); err != nil {
		return err
	}
	s.recordMarineBuildTerrain(r, credited)
	return nil
}

// Bonus windows belong to the action that caused them. A nested extra action
// and each multiplier execution have their own limit; an entire break shares
// one limit even though income may contain multiple free placements. Trainer
// policy: an independent bonus operation without an action/break parent owns
// one limit across its outermost same-player bonus window and all its children.
func (s *State) buildingTriggerWindow(player int) *Resolution {
	stack := append(append([]*Resolution{}, s.ResolutionStack...), s.Resolution)
	for i := len(stack) - 1; i >= 0; i-- {
		r := stack[i]
		if r != nil && r.Player == player && (contains(ActionKinds, r.Action) || r.Action == "break") {
			return r
		}
	}
	for _, r := range stack {
		if r != nil && r.Player == player && contains([]string{"pre_action_bonus", "track_bonus"}, r.Action) {
			return r
		}
	}
	return nil
}
func (s *State) queueBuildingTriggers(p *Player, kind string) error {
	if kind != "pavilion" || !contains(p.Played, "276") {
		return nil
	}
	window := s.buildingTriggerWindow(p.ID)
	if window == nil {
		return fmt.Errorf("景观设计师在行动外奖励的触发额度尚待核实")
	}
	key := fmt.Sprintf("%d:276", p.ID)
	if window.BuildingTriggers[key] {
		return nil
	}
	if window.BuildingTriggers == nil {
		window.BuildingTriggers = map[string]bool{}
	}
	window.BuildingTriggers[key] = true
	d, err := s.definition("276")
	if err != nil {
		return err
	}
	es, _ := sponsorEffects(d)
	for _, e := range es {
		if e.event().Event == "building_placed" {
			x := s.sponsorRuntime("276", e)
			s.Resolution.Groups = append([][]RuntimeEffect{{x}}, s.Resolution.Groups...)
		}
	}
	return nil
}

func (s *State) expandStandardEnclosure(c Command) error {
	if c.Choice == "skip" {
		return nil
	}
	r := s.Resolution
	p := &s.Players[r.Player]
	if len(c.Enclosures) != 1 || len(c.Cells) != 1 {
		return fmt.Errorf("请选择一个标准饲养区和一个新增格")
	}
	ix := slices.IndexFunc(p.Enclosures, func(e Enclosure) bool { return e.ID == c.Enclosures[0] })
	if ix < 0 {
		return fmt.Errorf("饲养区不存在")
	}
	old := p.Enclosures[ix]
	if old.Kind != "enclosure" || len(old.Cells) >= 5 {
		return fmt.Errorf("只能把1至4格标准饲养区扩大一格")
	}
	combined := append(append([]Hex{}, old.Cells...), c.Cells...)
	if shapeKey(combined) != shapeKey(BuildingShape("enclosure", len(combined))) {
		return fmt.Errorf("扩建后须为下一格数的原版固定形状，且保留所有原格")
	}
	_, up := s.effectiveAction(p, "build")
	if err := ValidateBuild(p, c.Cells, up); err != nil {
		return err
	}
	p.Enclosures[ix].Cells = combined
	if err := s.placementRewards(p, c.Cells); err != nil {
		return err
	}
	if old.Animal != "" {
		e := r.effect("269", "gain", 2, "")
		e.Resource = "appeal"
		if len(r.Groups) == 0 {
			r.Groups = append(r.Groups, []RuntimeEffect{})
		}
		r.Groups[0] = append(r.Groups[0], e)
	}
	s.log(fmt.Sprintf("%s 将%d号标准饲养区扩大为%d格，仅新格产生覆盖奖励", p.Name, old.ID, len(combined)))
	return nil
}

func (s *State) uncoveredMapBonuses(p *Player) []string {
	choices := []string{}
	for _, c := range boardReadOnly(p) {
		if c.Bonus != "" && !covered(p, c.Hex) {
			choices = append(choices, fmt.Sprintf("%d,%d", c.Q, c.R))
		}
	}
	return choices
}
func (s *State) chooseUncoveredMapBonus(p *Player, c Command, in *EffectInput) error {
	if !contains(in.Cards, c.Choice) || !contains(s.uncoveredMapBonuses(p), c.Choice) {
		return fmt.Errorf("请选择当前仍未覆盖的普通地图奖励格")
	}
	for _, cell := range boardReadOnly(p) {
		if fmt.Sprintf("%d,%d", cell.Q, cell.R) != c.Choice {
			continue
		}
		b, ok := mapFor(p).PlacementBonuses[cell.Bonus]
		if !ok {
			return fmt.Errorf("奖励格没有定义")
		}
		es, err := s.mapEffects("考古学家："+b.Name, b.Effects, b.Timing)
		if err != nil {
			return err
		}
		if len(es) > 0 {
			s.Resolution.Groups = append([][]RuntimeEffect{es}, s.Resolution.Groups...)
		}
		s.log(p.Name + " 复制未覆盖格 " + c.Choice + " 的奖励；不覆盖该格，不触发新的边界覆盖")
		return nil
	}
	return fmt.Errorf("地图奖励不存在")
}
