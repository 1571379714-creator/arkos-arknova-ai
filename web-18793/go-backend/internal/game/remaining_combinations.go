package game

import "fmt"

// v28 product policy extends 219's terrain waiver to ordinary aquariums.
// Edition, shape, map gates and connection are checked by the caller. Without
// 219, count water before the footprint is covered (also for Build 4).
func (s *State) aquariumConstructionTerrain(p *Player, cells []Hex) error {
	if s.Ruleset != "marine" {
		return fmt.Errorf("水族馆须启用海洋世界")
	}
	if !contains(p.Played, "219") && terrainNeighborCount(p, cells, "water") == 0 {
		return fmt.Errorf("水族馆必须在放置时邻接至少一格水域")
	}
	return nil
}

// The two capacity changes belong to different physical properties. The 272
// predicate uses printed size, then map 2 independently adds its +2 (v28).
func combinedStandardCapacity(p *Player, b Enclosure) int {
	n := len(b.Cells)
	if b.Kind != "enclosure" {
		return n
	}
	if n == 3 && contains(p.Played, "272") {
		for _, h := range b.Cells {
			if borderHex(p, h) {
				n += 2
				break
			}
		}
	}
	x := specialFor(p)
	if x.ID == "outdoor_areas" {
		for _, h := range b.Cells {
			if adjacent(h, Hex{x.Cell[0], x.Cell[1]}) {
				n += 2
				break
			}
		}
	}
	return n
}

// Queue entries already hold their effect program. Mark the removed source
// instance without erasing earned events or granting future triggers. A tag
// persists through save/restore and does not attach an old pouch to a replay.
func (s *State) detachQueuedSponsorSource(id string) {
	var mark func([]RuntimeEffect)
	mark = func(es []RuntimeEffect) {
		for i := range es {
			if es[i].Source == id && es[i].Sponsor != nil {
				es[i].Tag = "source_removed"
			}
			mark(es[i].Children)
		}
	}
	for _, r := range append(append([]*Resolution{}, s.ResolutionStack...), s.Resolution) {
		if r == nil {
			continue
		}
		for _, group := range r.Groups {
			mark(group)
		}
		mark(r.After)
	}
}

func (s *State) hasDisplaySponsor() (bool, error) {
	for _, id := range s.Display {
		if id == "" {
			continue
		}
		d, err := s.definition(id)
		if err != nil {
			return false, err
		}
		if d.Kind == "sponsor" {
			return true, nil
		}
	}
	return false, nil
}
