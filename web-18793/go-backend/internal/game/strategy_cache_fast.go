//go:build fastclone

package game

import (
	"encoding/json"
	"strings"
	"sync"
)

// Internal read-only consumers never mutate these catalog slices. Projected
// UI views retain boardFor's independent copy.
func boardReadOnly(p *Player) []Cell {
	if p.MapID == "" {
		return Board()
	}
	d, ok := mapDefinition(p.MapID)
	if !ok {
		return nil
	}
	return mapBoards[strings.ToUpper(d.ID)]
}

var placementMemo = struct {
	sync.Mutex
	entries map[string][][]Hex
}{entries: make(map[string][][]Hex)}

func resetPlacementCache() {
	placementMemo.Lock()
	placementMemo.entries = make(map[string][][]Hex)
	placementMemo.Unlock()
}
func copyPlacements(src [][]Hex) [][]Hex {
	if src == nil {
		return nil
	}
	out := make([][]Hex, len(src))
	for i := range src {
		out[i] = append([]Hex{}, src[i]...)
	}
	return out
}

// Exact geometry memoization: these are all inputs used by placement
// validation, live terrain, fixed map rewards and packing. Money, hands and
// policy weights do not enter that computation. Copy both cache boundaries.
func strategyPlacements(p *Player, shape []Hex, up bool, limit int) [][]Hex {
	if limit <= 0 {
		return nil
	}
	keyBytes, _ := json.Marshal(struct {
		Map         string
		Buildings   []Enclosure
		Shape       []Hex
		Up, Terrain bool
		Limit       int
	}{
		p.MapID, p.Enclosures, shape, up, contains(p.Played, "219"), limit})
	key := string(keyBytes)
	placementMemo.Lock()
	hit, ok := placementMemo.entries[key]
	placementMemo.Unlock()
	if ok {
		return copyPlacements(hit)
	}
	out := strategyPlacementsUncached(p, shape, up, limit)
	saved := copyPlacements(out)
	placementMemo.Lock()
	if len(placementMemo.entries) >= 1024 {
		placementMemo.entries = make(map[string][][]Hex)
	}
	placementMemo.entries[key] = saved
	placementMemo.Unlock()
	return out
}
