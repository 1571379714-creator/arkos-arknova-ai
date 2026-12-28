package game

import (
	"encoding/json"
	"fmt"
)

// Expressions retain their declarative spelling from the independent facts.
// Unknown operations are errors; neither zero nor a missing trigger is a fallback.
type SponsorExpression struct {
	Key        string         `json:"key"`
	Cases      map[string]int `json:"cases"`
	Anchor     string         `json:"anchor"`
	Where      string         `json:"where"`
	Conditions []struct {
		AdjacentEmpty int `json:"adjacentUncoveredBuildableHexesAtLeast"`
	} `json:"conditions"`
	Op           string            `json:"op"`
	Var          string            `json:"var"`
	Tag          string            `json:"tag"`
	Name         string            `json:"name"`
	Scope        string            `json:"scope"`
	Collection   string            `json:"collection"`
	Groups       []string          `json:"groups"`
	AllowedTypes []string          `json:"allowedTypes"`
	Operands     []json.RawMessage `json:"operands"`
	Metric       json.RawMessage   `json:"metric"`
	Numerator    json.RawMessage   `json:"numerator"`
	Denominator  int               `json:"denominator"`
	Default      int               `json:"default"`
	Thresholds   []struct {
		AtLeast int `json:"atLeast"`
		Value   int `json:"value"`
	} `json:"thresholds"`
	SizeClass            string          `json:"sizeClass"`
	Definition           string          `json:"definition"`
	EffectiveSize        int             `json:"effectiveSize"`
	Occupied             *bool           `json:"occupied"`
	Terrain              string          `json:"terrain"`
	Adjacent             *bool           `json:"adjacentToBuilding"`
	Border               bool            `json:"border"`
	SourceBuilding       string          `json:"sourceBuilding"`
	Definitions          []string        `json:"definitions"`
	ExcludeEmptyStandard bool            `json:"excludeEmptyStandardEnclosures"`
	ComponentMetric      json.RawMessage `json:"componentMetric"`
}
type SponsorCondition struct {
	Op      string          `json:"op"`
	Left    json.RawMessage `json:"left"`
	Right   int             `json:"right"`
	Terrain string          `json:"terrain"`
	Kind    string          `json:"kind"`
}

func iconTypes(groups, allowed []string) []string {
	if len(allowed) > 0 {
		return allowed
	}
	tags := []string{}
	if contains(groups, "continent") {
		tags = append(tags, continentTags...)
	}
	if contains(groups, "animal_category") {
		tags = append(tags, animalTags...)
	}
	return tags
}
func isSizeClass(size int, class string) bool {
	return class == "small" && size <= 2 || class == "large" && size >= 4
}
func borderHex(p *Player, h Hex) bool {
	board := map[Hex]bool{}
	for _, c := range boardReadOnly(p) {
		board[c.Hex] = true
	}
	for _, d := range directions {
		if !board[Hex{h.Q + d.Q, h.R + d.R}] {
			return true
		}
	}
	return false
}
func nextToBuilding(p *Player, h Hex) bool {
	for c := range occupiedHexes(p) {
		if adjacent(h, c) {
			return true
		}
	}
	return false
}
func (s *State) sponsorNumber(player int, raw json.RawMessage, vars map[string]int) (int, error) {
	var literal int
	if err := json.Unmarshal(raw, &literal); err == nil {
		return literal, nil
	}
	var e SponsorExpression
	if err := json.Unmarshal(raw, &e); err != nil {
		return 0, err
	}
	if e.Var != "" {
		n, ok := vars[e.Var]
		if !ok {
			return 0, fmt.Errorf("未绑定赞助商变量 %s", e.Var)
		}
		return n, nil
	}
	p := &s.Players[player]
	icons, err := s.Icons(player)
	if err != nil {
		return 0, err
	}
	switch e.Op {
	case "switch":
		if e.Key != "chosen_size_class" {
			return 0, fmt.Errorf("未知选择变量 %s", e.Key)
		}
		n, ok := e.Cases[p.SponsorChoices["227"]]
		if !ok {
			return 0, fmt.Errorf("尚未选择体型")
		}
		return n, nil
	case "count_icons":
		return icons[canonicalTag(e.Tag)], nil
	case "track":
		switch e.Name {
		case "reputation":
			return p.Reputation, nil
		case "appeal":
			return p.Appeal, nil
		case "conservation":
			return p.Conservation, nil
		}
	case "sum", "multiply", "min":
		if len(e.Operands) == 0 {
			return 0, fmt.Errorf("空计算表达式")
		}
		n, err := s.sponsorNumber(player, e.Operands[0], vars)
		if err != nil {
			return 0, err
		}
		for _, operand := range e.Operands[1:] {
			v, err := s.sponsorNumber(player, operand, vars)
			if err != nil {
				return 0, err
			}
			switch e.Op {
			case "sum":
				n += v
			case "multiply":
				n *= v
			case "min":
				n = min(n, v)
			}
		}
		return n, nil
	case "floor_divide":
		if e.Denominator <= 0 {
			return 0, fmt.Errorf("除数无效")
		}
		n, err := s.sponsorNumber(player, e.Numerator, vars)
		return n / e.Denominator, err
	case "highest_threshold":
		n, err := s.sponsorNumber(player, e.Metric, vars)
		if err != nil {
			return 0, err
		}
		v := e.Default
		threshold := -1
		for _, t := range e.Thresholds {
			if n >= t.AtLeast && t.AtLeast > threshold {
				threshold = t.AtLeast
				v = t.Value
			}
		}
		return v, nil
	case "sum_over_components":
		if e.Collection != "uncovered_buildable_hexes" {
			break
		}
		remaining := map[Hex]bool{}
		occupied := occupiedHexes(p)
		for _, c := range boardReadOnly(p) {
			if c.Terrain == "land" && !occupied[c.Hex] {
				remaining[c.Hex] = true
			}
		}
		total := 0
		for len(remaining) > 0 {
			var start Hex
			for h := range remaining {
				start = h
				break
			}
			queue := []Hex{start}
			delete(remaining, start)
			for i := 0; i < len(queue); i++ {
				for _, d := range directions {
					h := Hex{queue[i].Q + d.Q, queue[i].R + d.R}
					if remaining[h] {
						delete(remaining, h)
						queue = append(queue, h)
					}
				}
			}
			v, err := s.sponsorNumber(player, e.ComponentMetric, map[string]int{"component_size": len(queue)})
			if err != nil {
				return 0, err
			}
			total += v
		}
		return total, nil
	case "count":
		n := 0
		switch e.Collection {
		case "universities":
			return len(p.Universities), nil
		case "supported_project_tokens":
			if p.Supports != nil {
				return len(p.Supports), nil
			}
			return len(p.Claimed), nil
		case "x_tokens":
			return p.X, nil
		case "person_sponsors":
			return len(s.expeditionPeople(p)), nil
		case "donations":
			for _, owner := range s.Donations {
				if owner == player {
					n++
				}
			}
			return n, nil
		case "distinct_icons":
			for _, tag := range iconTypes(e.Groups, e.AllowedTypes) {
				if icons[canonicalTag(tag)] > 0 {
					n++
				}
			}
			return n, nil
		case "animals":
			for _, id := range p.Played {
				d, err := s.definition(id)
				if err != nil {
					return 0, err
				}
				if d.Kind == "animal" && (e.SizeClass == "" || isSizeClass(d.Animal.Size, e.SizeClass)) {
					n++
				}
			}
			return n, nil
		case "buildings":
			for i, q := range s.Players {
				if e.Scope == "all_other_zoos" && i == player || e.Scope != "all_other_zoos" && i != player {
					continue
				}
				for _, b := range q.Enclosures {
					kind := b.Kind
					if kind == "enclosure" {
						kind = "standard_enclosure"
					}
					if kind != e.Definition && !contains(e.Definitions, kind) {
						continue
					}
					eligible := true
					for _, condition := range e.Conditions {
						empty := map[Hex]bool{}
						for _, cell := range boardReadOnly(&q) {
							if cell.Terrain == "land" && !covered(&q, cell.Hex) {
								for _, h := range b.Cells {
									if adjacent(cell.Hex, h) {
										empty[cell.Hex] = true
									}
								}
							}
						}
						if len(empty) < condition.AdjacentEmpty {
							eligible = false
						}
					}
					if !eligible {
						continue
					}
					if e.EffectiveSize > 0 && effectiveEnclosureSize(&q, b) != e.EffectiveSize {
						continue
					}
					if e.Occupied != nil && *e.Occupied != (b.Animal != "" || len(b.Spaces) > 0) {
						continue
					}
					n++
				}
			}
			return n, nil
		case "adjacent_distinct_buildings":
			if e.Anchor != "unique_building_257" && e.SourceBuilding != "279" {
				return 0, fmt.Errorf("未知邻接计数锚点")
			}
			for _, anchor := range p.Enclosures {
				if e.Anchor == "unique_building_257" && anchor.Kind == "sponsor:257" || e.SourceBuilding == "279" && anchor.Kind == "tunnel" {
					for _, b := range p.Enclosures {
						if e.SourceBuilding == "279" && !contains(e.Definitions, b.Kind) {
							continue
						}
						if b.ID == anchor.ID || b.Kind == "enclosure" && b.Animal == "" {
							continue
						}
						touch := false
						for _, a := range anchor.Cells {
							for _, h := range b.Cells {
								if adjacent(a, h) {
									touch = true
								}
							}
						}
						if touch {
							n++
						}
					}
				}
			}
			return n, nil
		case "other_players":
			if e.Where != "appeal_strictly_above_owner" && e.Where != "appeal_strictly_below_owner" {
				return 0, fmt.Errorf("未知对手计数条件")
			}
			for i, q := range s.Players {
				if i != player && (e.Where == "appeal_strictly_above_owner" && q.Appeal > p.Appeal ||
					e.Where == "appeal_strictly_below_owner" && q.Appeal < p.Appeal) {
					n++
				}
			}
			return n, nil
		case "uncovered_terrain_hexes", "uncovered_buildable_hexes", "uncovered_placement_bonus_hexes", "uncovered_bonus_hexes":
			occupied := occupiedHexes(p)
			for _, c := range boardReadOnly(p) {
				if e.Collection == "uncovered_terrain_hexes" {
					if liveTerrain(p, c) != e.Terrain {
						continue
					}
				} else if occupied[c.Hex] {
					continue
				}
				if e.Collection == "uncovered_buildable_hexes" && c.Terrain != "land" {
					continue
				}
				if (e.Collection == "uncovered_placement_bonus_hexes" || e.Collection == "uncovered_bonus_hexes") && c.Bonus == "" {
					continue
				}
				if e.Border && !borderHex(p, c.Hex) {
					continue
				}
				if e.Adjacent != nil && nextToBuilding(p, c.Hex) != *e.Adjacent {
					continue
				}
				n++
			}
			return n, nil
		case "pouched_cards":
			for _, cards := range p.Tucked {
				n += len(cards)
			}
			n += len(p.Pouch)
			return n, nil
		}
	}
	return 0, fmt.Errorf("未实现赞助商计算 %s/%s", e.Op, e.Collection)
}
func (s *State) sponsorConditions(player int, conditions []SponsorCondition) (bool, error) {
	p := &s.Players[player]
	for _, c := range conditions {
		switch c.Op {
		case "gte":
			n, err := s.sponsorNumber(player, c.Left, nil)
			if err != nil {
				return false, err
			}
			if n < c.Right {
				return false, nil
			}
		case "all_buildable_hexes_covered", "all_border_buildable_hexes_covered", "all_remaining_terrain_hexes_connected":
			kind := map[string]string{"all_buildable_hexes_covered": "every_buildable_hex_covered", "all_border_buildable_hexes_covered": "every_border_buildable_hex_covered"}[c.Op]
			if c.Op == "all_remaining_terrain_hexes_connected" {
				kind = "every_" + c.Terrain + "_hex_adjacent_to_building"
			}
			ok, err := boardCondition(p, kind)
			if err != nil || !ok {
				return ok, err
			}
		case "all_placement_bonus_hexes_covered":
			for _, cell := range boardReadOnly(p) {
				if cell.Bonus != "" && !covered(p, cell.Hex) {
					return false, nil
				}
			}
		default:
			return false, fmt.Errorf("未实现赞助商判断 %s", c.Op)
		}
	}
	return true, nil
}
