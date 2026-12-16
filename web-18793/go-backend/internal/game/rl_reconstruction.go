//go:build rlbridge

package game

import (
	"encoding/json"
	"fmt"
	"slices"
	"sort"
)

// Parameter drafts do not mutate a rule state. The original atomic relocate
// reducer lifts ALL selected tiles before placing them in the chosen order.
type RLRelocationDraft struct {
	Stage       string       `json:"stage"`
	Buildings   []int        `json:"buildings"`
	Relocations []Relocation `json:"relocations"`
}

// This deliberately enumerates geometry before occupancy/connectivity tests.
// Testing individual relocations against the original zoo would lose swaps.
func rlRelocationDomain(p *Player, b Enclosure) [][]Hex {
	shape := BuildingShape(b.Kind, len(b.Cells))
	if len(shape) == 0 {
		shape = append([]Hex{}, b.Cells...)
	}
	if len(shape) > 0 {
		anchor := shape[0]
		for i := range shape {
			shape[i] = Hex{Q: shape[i].Q - anchor.Q, R: shape[i].R - anchor.R}
		}
	}
	board := boardReadOnly(p)
	valid := map[Hex]bool{}
	for _, c := range board {
		valid[c.Hex] = true
	}
	seen := map[string]bool{}
	out := [][]Hex{}
	for _, origin := range board {
		for rot := 0; rot < 6; rot++ {
			for _, flip := range []bool{false, true} {
				cells := Transform(shape, rot, flip, origin.Hex)
				ok := true
				for _, h := range cells {
					if !valid[h] {
						ok = false
						break
					}
				}
				if !ok {
					continue
				}
				sort.Slice(cells, func(i, j int) bool {
					if cells[i].Q != cells[j].Q {
						return cells[i].Q < cells[j].Q
					}
					return cells[i].R < cells[j].R
				})
				raw, _ := json.Marshal(cells)
				key := string(raw)
				if !seen[key] {
					seen[key] = true
					out = append(out, cells)
				}
			}
		}
	}
	return out
}

// Completion existence is exact in this finite parameter domain. No top-k,
// reward ranking, individual-move prefilter or hidden-state probe is used.
func rlRelocationCompletable(s *State, who int, ids []int, prefix []Relocation) bool {
	p := &s.Players[who]
	if len(ids) < 1 || len(ids) > 3 || len(prefix) > len(ids) {
		return false
	}
	selected := map[int]bool{}
	domains := map[int][][]Hex{}
	for _, id := range ids {
		if selected[id] {
			return false
		}
		selected[id] = true
		ix := slices.IndexFunc(p.Enclosures, func(b Enclosure) bool { return b.ID == id })
		if ix < 0 {
			return false
		}
		domains[id] = rlRelocationDomain(p, p.Enclosures[ix])
	}
	occupied := map[Hex]bool{}
	for _, b := range p.Enclosures {
		if !selected[b.ID] {
			for _, h := range b.Cells {
				occupied[h] = true
			}
		}
	}
	for i, m := range prefix {
		if m.Building != ids[i] {
			return false
		}
		for _, h := range m.Cells {
			if occupied[h] {
				return false
			}
			occupied[h] = true
		}
	}
	var walk func([]Relocation) bool
	walk = func(moves []Relocation) bool {
		if len(moves) == len(ids) {
			_, e := Apply(s, Command{Kind: "choice", Player: who, Choice: "relocate", Relocations: moves, ConfirmTurn: true})
			return e == nil
		}
		id := ids[len(moves)]
		for _, cells := range domains[id] {
			overlap := false
			for _, h := range cells {
				if occupied[h] {
					overlap = true
					break
				}
			}
			if overlap {
				continue
			}
			for _, h := range cells {
				occupied[h] = true
			}
			ok := walk(append(moves, Relocation{Building: id, Cells: cells}))
			for _, h := range cells {
				delete(occupied, h)
			}
			if ok {
				return true
			}
		}
		return false
	}
	return walk(append([]Relocation{}, prefix...))
}

func RLReconstructionParameters(s *State, draft *RLRelocationDraft) (RLDecision, error) {
	who := DecisionPlayer(s)
	m, v, frames, e := rlProjectedModel(s, who)
	if e != nil {
		return RLDecision{}, e
	}
	d := RLDecision{Player: who, Observation: v, Coverage: "experimental-command-grammar-not-certified", Draft: draft, Continuations: frames}
	if m.Resolution == nil || m.Resolution.Input == nil || m.Resolution.Input.Kind != "reconstruction" {
		return d, fmt.Errorf("not a reconstruction window")
	}
	p := &m.Players[who]
	ids := []int{}
	prefix := []Relocation{}
	stage := "buildings"
	if draft != nil {
		ids = draft.Buildings
		prefix = draft.Relocations
		stage = draft.Stage
	}
	add := func(c Command) { c.Player = who; d.Candidates = append(d.Candidates, c) }
	if stage == "buildings" {
		if len(ids) == 0 {
			add(Command{Kind: "choice", Choice: "skip", ConfirmTurn: true})
		}
		if len(ids) > 0 && rlRelocationCompletable(m, who, ids, nil) {
			add(Command{Kind: "rlParameter", Choice: "positions"})
		}
		if len(ids) < 3 {
			for _, b := range p.Enclosures {
				if !slices.Contains(ids, b.ID) && rlRelocationCompletable(m, who, append(append([]int{}, ids...), b.ID), nil) {
					add(Command{Kind: "rlParameter", Choice: "building", Enclosures: []int{b.ID}})
				}
			}
		}
	} else if stage == "placements" && len(prefix) < len(ids) {
		id := ids[len(prefix)]
		ix := slices.IndexFunc(p.Enclosures, func(b Enclosure) bool { return b.ID == id })
		if ix < 0 {
			return d, fmt.Errorf("draft building missing")
		}
		for _, cells := range rlRelocationDomain(p, p.Enclosures[ix]) {
			move := Relocation{Building: id, Cells: cells}
			if rlRelocationCompletable(m, who, ids, append(append([]Relocation{}, prefix...), move)) {
				add(Command{Kind: "rlParameter", Choice: "place", Relocations: []Relocation{move}})
			}
		}
	} else {
		return d, fmt.Errorf("invalid reconstruction draft stage")
	}
	for _, c := range d.Candidates {
		raw, _ := json.Marshal(c)
		d.IDs = append(d.IDs, rlCommandID(raw))
	}
	if len(d.Candidates) == 0 {
		return d, fmt.Errorf("no completable reconstruction parameter")
	}
	return d, nil
}
