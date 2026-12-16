package game

import (
	"fmt"
	"sort"
	"strings"
)

// Support history persists after public project cards are displaced. Row is
// recorded at the time of support (important for Marine endgame 013/014).
type ProjectSupport struct {
	ID   string `json:"id"`
	Row  string `json:"row"`
	Tier int    `json:"tier"`
	Tag  string `json:"tag,omitempty"`
}
type FinalResult struct {
	Appeal       int             `json:"appeal,omitempty"`
	Player       int             `json:"player"`
	ID           string          `json:"id"`
	Key          string          `json:"key"`
	Metric       int             `json:"metric"`
	Conservation int             `json:"conservation"`
	Checks       map[string]bool `json:"checks,omitempty"`
}

func occupiedHexes(p *Player) map[Hex]bool {
	m := map[Hex]bool{}
	for _, b := range p.Enclosures {
		for _, h := range b.Cells {
			m[h] = true
		}
	}
	return m
}
func boardCondition(p *Player, kind string) (bool, error) {
	board := boardReadOnly(p)
	if len(board) == 0 {
		return false, fmt.Errorf("未知地图 %s", p.MapID)
	}
	all := map[Hex]bool{}
	for _, c := range board {
		all[c.Hex] = true
	}
	occupied := occupiedHexes(p)
	for _, c := range board {
		switch kind {
		case "every_water_hex_adjacent_to_building", "every_rock_hex_adjacent_to_building":
			terrain := "water"
			if strings.Contains(kind, "rock") {
				terrain = "rock"
			}
			if c.Terrain != terrain || occupied[c.Hex] {
				continue
			}
			connected := false
			for h := range occupied {
				if adjacent(h, c.Hex) {
					connected = true
					break
				}
			}
			if !connected {
				return false, nil
			}
		case "every_border_buildable_hex_covered":
			if c.Terrain != "land" {
				continue
			}
			for _, d := range directions {
				if !all[Hex{c.Q + d.Q, c.R + d.R}] && !occupied[c.Hex] {
					return false, nil
				}
			}
		case "every_buildable_hex_covered":
			if c.Terrain == "land" && !occupied[c.Hex] {
				return false, nil
			}
		default:
			return false, fmt.Errorf("未知地图计分条件 %s", kind)
		}
	}
	return true, nil
}

// Shape identity ignores position, rotation and reflection, and intentionally
// does not use building names: a kiosk and a size-1 enclosure are the same shape.
func shapeKey(cells []Hex) string {
	best := ""
	for r := 0; r < 6; r++ {
		for _, flip := range []bool{false, true} {
			xs := Transform(cells, r, flip, Hex{})
			sort.Slice(xs, func(i, j int) bool {
				if xs[i].Q == xs[j].Q {
					return xs[i].R < xs[j].R
				}
				return xs[i].Q < xs[j].Q
			})
			if len(xs) == 0 {
				continue
			}
			origin := xs[0]
			var b strings.Builder
			for _, h := range xs {
				fmt.Fprintf(&b, "%d,%d;", h.Q-origin.Q, h.R-origin.R)
			}
			k := b.String()
			if best == "" || k < best {
				best = k
			}
		}
	}
	return best
}

func (s *State) metric(player int, m Metric) (int, error) {
	if player < 0 || player >= len(s.Players) {
		return 0, fmt.Errorf("无效玩家")
	}
	p := &s.Players[player]
	icons, err := s.Icons(player)
	if err != nil {
		return 0, err
	}
	n := 0
	switch m.Type {
	case "count_icons":
		return icons[canonicalTag(m.Tag)], nil
	case "distinct_animal_tags", "distinct_continent_tags":
		tags := m.Include
		if m.Type == "distinct_continent_tags" {
			tags = continentTags
		}
		for _, t := range tags {
			if icons[canonicalTag(t)] > 0 {
				n++
			}
		}
	case "count_animals":
		for _, id := range p.Played {
			d, e := s.definition(id)
			if e != nil {
				return 0, e
			}
			if d.Kind != "animal" {
				continue
			}
			if m.MinSize > 0 && d.Animal.Size < m.MinSize {
				continue
			}
			if m.MaxSize > 0 && d.Animal.Size > m.MaxSize {
				continue
			}
			n++
		}
	case "exists_animal_with_matching_partner":
		for _, id := range p.Played {
			d, e := s.definition(id)
			if e != nil {
				return 0, e
			}
			if d.Kind != "animal" || !contains(d.Animal.Tags, m.AnimalTag) {
				continue
			}
			for _, t := range d.Animal.Tags {
				if contains(p.Partners, t) {
					return 1, nil
				}
			}
		}
	case "supported_projects":
		// Claimed remains a legacy save field; Supports is the new authoritative
		// cube history, including repeated releases allowed by sponsor 224.
		if p.Supports != nil {
			return len(p.Supports), nil
		}
		return len(p.Claimed), nil
	case "empty_buildable_hexes":
		o := occupiedHexes(p)
		for _, c := range boardReadOnly(p) {
			if c.Terrain == "land" && !o[c.Hex] {
				n++
			}
		}
	case "track":
		switch m.Track {
		case "reputation":
			return p.Reputation, nil
		case "appeal":
			return p.Appeal, nil
		case "conservation":
			return p.Conservation, nil
		default:
			return 0, fmt.Errorf("未知计分轨 %s", m.Track)
		}
	case "played_sponsor_cards":
		for _, id := range p.Played {
			d, e := s.definition(id)
			if e != nil {
				return 0, e
			}
			if d.Kind == "sponsor" {
				n++
			}
		}
	case "strictly_more_icons_than_right_neighbor":
		if len(s.Players) < 2 {
			return 0, fmt.Errorf("此终局计分卡牌单人应立即弃掉重抽")
		}
		// Seat order is clockwise; the player immediately to one's right is the
		// preceding seat. This convention is shared with turn order and the UI.
		right := (player + len(s.Players) - 1) % len(s.Players)
		other, e := s.Icons(right)
		if e != nil {
			return 0, e
		}
		tags := m.AnimalTags
		if m.TagClass == "continent" {
			tags = continentTags
		}
		for _, t := range tags {
			own := icons[t]
			if contains(p.Partners, t) && m.OwnPartnerWeight > 1 {
				own += m.OwnPartnerWeight - 1
			}
			if own > other[t] {
				n++
			}
		}
	case "maximum_icons_among_eligible_tags":
		tags := m.AnimalTags
		if m.TagClass == "continent" {
			tags = continentTags
		}
		excluded := map[string]bool{}
		for _, support := range p.Supports {
			if support.Row == "base" && contains(m.ExcludedProjects, support.ID) {
				excluded[support.Tag] = true
			}
		}
		for _, t := range tags {
			if !excluded[t] {
				n = max(n, icons[t])
			}
		}
	case "min_building_counts":
		counts := map[string]int{}
		for _, b := range p.Enclosures {
			counts[b.Kind]++
		}
		if len(m.BuildingTypes) == 0 {
			return 0, fmt.Errorf("缺少建筑类别")
		}
		n = counts[m.BuildingTypes[0]]
		for _, k := range m.BuildingTypes[1:] {
			n = min(n, counts[k])
		}
	case "distinct_building_shapes":
		shapes := map[string]bool{}
		for _, b := range p.Enclosures {
			if len(b.Cells) > 0 {
				shapes[shapeKey(b.Cells)] = true
			}
		}
		n = len(shapes)
	case "count_printed_conditions":
		return s.printedConditions(p)
	default:
		return 0, fmt.Errorf("未实现原版计数器 %s，不能按 0 结算", m.Type)
	}
	return n, nil
}

// EvaluateFinalCard is pure, so the same evaluator can explain a live score,
// test edge cases, and produce the final trace without changing the game.
func (s *State) EvaluateFinalCard(player int, id string) (FinalResult, error) {
	r := FinalResult{Player: player, ID: id}
	d, err := s.definition(id)
	if err != nil {
		return r, err
	}
	if d.Kind != "endgame" {
		return r, fmt.Errorf("%s 不是终局计分卡牌", id)
	}
	if player < 0 || player >= len(s.Players) {
		return r, fmt.Errorf("无效玩家")
	}
	r.Key = d.Key
	f := d.Final
	if f.Scoring.Type == "sum_satisfied" {
		r.Checks = map[string]bool{}
		for _, o := range f.Scoring.Objectives {
			ok, e := boardCondition(&s.Players[player], o.Type)
			if e != nil {
				return r, e
			}
			r.Checks[o.Type] = ok
			if ok {
				r.Conservation += o.Conservation
				r.Metric++
			}
		}
		return r, nil
	}
	r.Metric, err = s.metric(player, f.Metric)
	if err != nil {
		return r, err
	}
	switch f.Scoring.Type {
	case "threshold":
		for _, t := range f.Scoring.Thresholds {
			if r.Metric >= t.Minimum {
				r.Conservation = max(r.Conservation, t.Conservation)
			}
		}
	case "per_qualifying_tag":
		r.Conservation = min(f.Scoring.Cap, r.Metric*f.Scoring.ConservationEach)
	default:
		return r, fmt.Errorf("未实现终局计分方式 %s", f.Scoring.Type)
	}
	return r, nil
}
