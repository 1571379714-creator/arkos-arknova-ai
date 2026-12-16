package game

import (
	"fmt"
	"slices"
	"strings"
)

// A relocation batch is a single intent: lift all selected tiles, then validate
// their proposed placements in the submitted order. No incomplete lifted state
// can strand a player or change the identity/occupants of a building.
type Relocation struct {
	Building int   `json:"building"`
	Cells    []Hex `json:"cells"`
}

func (s *State) reconstruct(c Command) error {
	if c.Choice == "skip" {
		return nil
	}
	if c.Choice != "relocate" || len(c.Relocations) < 1 || len(c.Relocations) > 3 {
		return fmt.Errorf("重建须选择1至3栋建筑并给出各自的新位置，或跳过搬迁")
	}
	r := s.Resolution
	p := &s.Players[r.Player]
	if !contains(p.Played, "280") {
		return fmt.Errorf("重建不在园内")
	}
	before := append([]Enclosure{}, p.Enclosures...)
	originalPlayer := *p
	originalPlayer.Enclosures = append([]Enclosure{}, before...)
	selected := map[int]Enclosure{}
	for _, move := range c.Relocations {
		i := slices.IndexFunc(before, func(b Enclosure) bool { return b.ID == move.Building })
		if i < 0 {
			return fmt.Errorf("待搬迁建筑不存在")
		}
		if _, duplicate := selected[move.Building]; duplicate {
			return fmt.Errorf("同一栋建筑不能重复搬迁")
		}
		b := before[i]
		selected[b.ID] = b
	}
	fullBefore, err := boardCondition(p, "every_buildable_hex_covered")
	if err != nil {
		return err
	}
	p.Enclosures = nil
	for _, b := range before {
		if _, moving := selected[b.ID]; !moving {
			p.Enclosures = append(p.Enclosures, b)
		}
	}
	_, up := s.effectiveAction(p, "build")
	for _, move := range c.Relocations {
		b := selected[move.Building]
		if len(b.Cells) != len(move.Cells) {
			return fmt.Errorf("搬迁不能改变建筑格数")
		}
		if strings.HasPrefix(b.Kind, "sponsor:") || b.Kind == "tunnel" {
			id := strings.TrimPrefix(b.Kind, "sponsor:")
			if b.Kind == "tunnel" {
				id = "279"
			}
			d, err := s.definition(id)
			if err != nil {
				return err
			}
			if err = s.placeSponsorBuilding(p, d, move.Cells); err != nil {
				return err
			}
			// Reuse placement validation, but preserve the old tile and occupants.
			p.Enclosures = p.Enclosures[:len(p.Enclosures)-1]
		} else {
			shape := BuildingShape(b.Kind, len(b.Cells))
			if len(shape) == 0 || shapeKey(shape) != shapeKey(move.Cells) {
				return fmt.Errorf("搬迁须保留原建筑形状，可旋转或翻面")
			}
			if err = validateBuildTerrain(p, move.Cells, up, false, contains(p.Played, "219")); err != nil {
				return err
			}
			if b.Kind == "kiosk" {
				for _, other := range p.Enclosures {
					if other.Kind == "kiosk" && hexDistance(move.Cells[0], other.Cells[0]) < 3 {
						return fmt.Errorf("两个贩售亭之间至少间隔两格")
					}
				}
			}
			if contains([]string{"small_aquarium", "large_aquarium"}, b.Kind) {
				if err := s.aquariumConstructionTerrain(p, move.Cells); err != nil {
					return err
				}
			}
		}
		b.Cells = append([]Hex{}, move.Cells...)
		p.Enclosures = append(p.Enclosures, b)
	}
	// Keep stable IDs/order for housing, release, special enclosure counters and
	// rendering. The order above affects legal placement, not card ownership.
	for i, old := range before {
		for _, b := range p.Enclosures {
			if b.ID == old.ID {
				before[i] = b
				break
			}
		}
	}
	p.Enclosures = before
	// Trainer policy for combinations without a specific publisher ruling:
	// moving a tile preserves its residents and tokens. Admission conditions
	// are not checked again, and relocation is not a new building/animal event.
	// Current map geometry still governs future admissions and income.
	fullAfter, err := boardCondition(p, "every_buildable_hex_covered")
	if err != nil {
		return err
	}
	if fullBefore && !fullAfter {
		r.ReconstructionOpenedFullZoo = true
	}
	// Compare completed regions across the whole batch. Temporary lifting
	// cannot reopen a completed region or produce a second completion reward.
	// Break income already checks the final coverage dynamically.
	effects := []RuntimeEffect{}
	for _, region := range specialFor(p).Regions {
		if allCovered(&originalPlayer, region.Cells) || !allCovered(p, region.Cells) {
			continue
		}
		es, err := s.mapEffects("分区建成："+region.Name, region.Immediate, "")
		if err != nil {
			return err
		}
		effects = append(effects, es...)
	}
	if fullAfter && !fullBefore && !s.reconstructionCompletionSuppressed(p) {
		es, err := s.mapEffects("地图首次铺满", mapFor(p).FullCoverage.Effects, "")
		if err != nil {
			return err
		}
		effects = append(effects, es...)
	}
	if len(effects) > 0 {
		r.Groups = append([][]RuntimeEffect{effects}, r.Groups...)
	}
	s.log(fmt.Sprintf("%s 重建搬迁%d栋建筑，保留编号及原有动物；不领取覆盖或重复铺满奖励", p.Name, len(c.Relocations)))
	return nil
}

// A genuinely new building remains legal after rearranging a full zoo, but
// filling a gap opened by that rearrangement does not award completion again
// within the same resolution, including its nested placement continuations.
func (s *State) reconstructionCompletionSuppressed(p *Player) bool {
	for _, r := range append(append([]*Resolution{}, s.ResolutionStack...), s.Resolution) {
		if r != nil && r.Player == p.ID && r.ReconstructionOpenedFullZoo {
			return true
		}
	}
	return false
}
