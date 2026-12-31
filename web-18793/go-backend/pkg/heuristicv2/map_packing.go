package heuristicv2

import (
	"encoding/json"
	"math/bits"
	"sort"
	"strings"
	"sync"

	"arknova.training/internal/game"
)

// Standard/special shape indices precomputed in MapBitGeometry.StdShapes.
const (
	ShapeEnc1          = 0
	ShapeEnc2          = 1
	ShapeEnc3          = 2
	ShapeEnc4          = 3
	ShapeEnc5          = 4
	ShapeKiosk         = 5
	ShapePavilion      = 6
	ShapePettingZoo    = 7
	ShapeReptileHouse  = 8
	ShapeAviary        = 9
	ShapeSmallAquarium = 10
	ShapeLargeAquarium = 11
	NumStdShapes       = 12
)

var hexDirs = [6]game.Hex{
	{Q: 1, R: 0}, {Q: 0, R: 1}, {Q: -1, R: 1},
	{Q: -1, R: 0}, {Q: 0, R: -1}, {Q: 1, R: -1},
}

// ShapeFootprint is one unique precomputed on-map placement of a building shape.
// Deduplication uses Mask (uint64) directly — zero json.Marshal allocations.
type ShapeFootprint struct {
	Mask          HexMask
	Neighbors     HexMask // External on-board neighbors (excluding Mask itself)
	WaterAdjMask  HexMask // Static water hexes adjacent to Mask (outside Mask)
	RockAdjMask   HexMask // Static rock hexes adjacent to Mask (outside Mask)
	Cells         [5]game.Hex
	CellCount     uint8
	PlainOnly     bool  // All cells have terrain == "land"
	HasBuild2Only bool  // At least one cell requires Build II
	TouchesBorder bool  // At least one cell is on the map border
	BorderCount   uint8 // Number of cells on map border
	BonusCount    uint8 // Number of cells carrying a placement bonus
	WaterAdjCount uint8 // Count of distinct static water hexes adjacent to Mask
	RockAdjCount  uint8 // Count of distinct static rock hexes adjacent to Mask
}

// CellsSlice returns a freshly copied slice of the footprint's hexes.
func (f ShapeFootprint) CellsSlice() []game.Hex {
	out := make([]game.Hex, f.CellCount)
	copy(out, f.Cells[:f.CellCount])
	return out
}

const (
	gridOffsetQ = 2
	gridOffsetR = 6
	gridDim     = 16
)

// MapBitGeometry stores static uint64 bitmask tables and precomputed shapes for a map.
// All 25 official Ark Nova maps have 58 cells (< 64); legacy Training Grove has 42 cells.
type MapBitGeometry struct {
	MapID         string
	CanonicalID   uint8
	NumCells      int
	Coords        [64]game.Hex
	Grid          [gridDim][gridDim]int8 // [q+gridOffsetQ][r+gridOffsetR] -> bit index or -1
	AllMask       HexMask
	LandMask      HexMask
	WaterMask     HexMask
	RockMask      HexMask
	Build2Mask    HexMask
	BorderMask    HexMask
	BonusMask     HexMask
	BonusID       [64]string
	AdjMask       [64]HexMask
	KioskExclMask [64]HexMask // Cells within hex distance < 3 (<= 2)
	WaterAdjLand  HexMask     // Land hexes adjacent to >= 1 water hex
	RockAdjLand   HexMask     // Land hexes adjacent to >= 1 rock hex
	RegionMasks   [4]HexMask  // Map 13 regions (0 if N/A)
	RegionCount   int
	AreaMasks     [5]HexMask // Map 9 continent areas (0 if N/A)
	AreaCount     int
	HasFullCover  bool
	StdShapes     [NumStdShapes][]ShapeFootprint
}

var (
	geoOnce        sync.Once
	geoByCanonID   [NumMaps]*MapBitGeometry
	geoLegacyBoard *MapBitGeometry
)

type rawMapJSON struct {
	ID      string          `json:"id"`
	Special json.RawMessage `json:"mapSpecialAbility"`
	FullCov struct {
		Effects []json.RawMessage `json:"effects"`
	} `json:"fullCoverageReward"`
	Cells []struct {
		Q          int    `json:"q"`
		R          int    `json:"r"`
		Terrain    string `json:"terrain"`
		Restricted bool   `json:"requiresBuildII"`
		Bonus      string `json:"placementBonusId"`
	} `json:"cells"`
}

type rawMapSpecialJSON struct {
	Regions []struct {
		Cells [][2]int `json:"cells"`
	} `json:"regions"`
	ContinentAreas []struct {
		Continent string   `json:"continent"`
		Cells     []string `json:"cells"`
	} `json:"continentAreas"`
}

func initGeometries() {
	geoOnce.Do(func() {
		var rawMaps []rawMapJSON
		if err := json.Unmarshal(game.MapData(), &rawMaps); err != nil {
			panic("heuristicv2: parse game.MapData: " + err.Error())
		}
		for _, rm := range rawMaps {
			mid, ok := CanonicalMapID(rm.ID)
			if !ok {
				continue
			}
			cells := make([]game.Cell, 0, len(rm.Cells))
			for _, c := range rm.Cells {
				cells = append(cells, game.Cell{
					Hex:        game.Hex{Q: c.Q, R: c.R},
					Terrain:    c.Terrain,
					Restricted: c.Restricted,
					Bonus:      c.Bonus,
				})
			}
			var sp rawMapSpecialJSON
			_ = json.Unmarshal(rm.Special, &sp)
			geo := buildMapBitGeometry(rm.ID, mid, cells, len(rm.FullCov.Effects) > 0, sp)
			geoByCanonID[mid] = geo
		}
		// Legacy synthetic Board() fallback for tests with empty MapID.
		geoLegacyBoard = buildMapBitGeometry("", 0, game.Board(), false, rawMapSpecialJSON{})
	})
}

func buildMapBitGeometry(mapID string, canonID uint8, rawCells []game.Cell, hasFullCover bool, sp rawMapSpecialJSON) *MapBitGeometry {
	// Sort cells lexicographically by (Q, R) for canonical deterministic bit indices.
	cells := make([]game.Cell, len(rawCells))
	copy(cells, rawCells)
	sort.Slice(cells, func(i, j int) bool {
		if cells[i].Q != cells[j].Q {
			return cells[i].Q < cells[j].Q
		}
		return cells[i].R < cells[j].R
	})
	if len(cells) > 64 {
		panic("heuristicv2: map has > 64 cells")
	}

	g := &MapBitGeometry{
		MapID:        mapID,
		CanonicalID:  canonID,
		NumCells:     len(cells),
		HasFullCover: hasFullCover,
	}
	for q := 0; q < gridDim; q++ {
		for r := 0; r < gridDim; r++ {
			g.Grid[q][r] = -1
		}
	}

	for i, c := range cells {
		bit := HexMask(1) << uint(i)
		g.Coords[i] = c.Hex
		g.setGridBit(c.Hex, int8(i))
		g.AllMask |= bit
		switch c.Terrain {
		case "water":
			g.WaterMask |= bit
		case "rock":
			g.RockMask |= bit
		default:
			g.LandMask |= bit
		}
		if c.Restricted {
			g.Build2Mask |= bit
		}
		if c.Bonus != "" {
			g.BonusMask |= bit
			g.BonusID[i] = c.Bonus
		}
	}

	for i := 0; i < g.NumCells; i++ {
		ci := g.Coords[i]
		bitI := HexMask(1) << uint(i)
		var adj HexMask
		isBorder := false
		for _, d := range hexDirs {
			if nb, ok := g.BitOf(game.Hex{Q: ci.Q + d.Q, R: ci.R + d.R}); ok {
				adj |= HexMask(1) << nb
			} else {
				isBorder = true
			}
		}
		g.AdjMask[i] = adj
		if isBorder {
			g.BorderMask |= bitI
		}
		if (bitI & g.LandMask) != 0 {
			if (adj & g.WaterMask) != 0 {
				g.WaterAdjLand |= bitI
			}
			if (adj & g.RockMask) != 0 {
				g.RockAdjLand |= bitI
			}
		}

		var kExcl HexMask
		for j := 0; j < g.NumCells; j++ {
			if hexDist(ci, g.Coords[j]) < 3 {
				kExcl |= HexMask(1) << uint(j)
			}
		}
		g.KioskExclMask[i] = kExcl
	}

	// Optional regions (Map 13)
	for idx, reg := range sp.Regions {
		if idx >= 4 {
			break
		}
		var rm HexMask
		for _, pair := range reg.Cells {
			if b, ok := g.BitOf(game.Hex{Q: pair[0], R: pair[1]}); ok {
				rm |= HexMask(1) << b
			}
		}
		g.RegionMasks[idx] = rm
		g.RegionCount = idx + 1
	}

	// Optional continent areas (Map 9)
	for idx, area := range sp.ContinentAreas {
		if idx >= 5 {
			break
		}
		var am HexMask
		for _, coordStr := range area.Cells {
			if h, ok := parsePairStr(coordStr); ok {
				if b, okB := g.BitOf(h); okB {
					am |= HexMask(1) << b
				}
			}
		}
		g.AreaMasks[idx] = am
		g.AreaCount = idx + 1
	}

	// Precompute all 12 standard/special building shape footprints (deduped via uint64 mask).
	shapeDefs := [NumStdShapes][]game.Hex{
		ShapeEnc1:          game.BuildingShape("enclosure", 1),
		ShapeEnc2:          game.BuildingShape("enclosure", 2),
		ShapeEnc3:          game.BuildingShape("enclosure", 3),
		ShapeEnc4:          game.BuildingShape("enclosure", 4),
		ShapeEnc5:          game.BuildingShape("enclosure", 5),
		ShapeKiosk:         game.BuildingShape("kiosk", 0),
		ShapePavilion:      game.BuildingShape("pavilion", 0),
		ShapePettingZoo:    game.BuildingShape("petting_zoo", 0),
		ShapeReptileHouse:  game.BuildingShape("reptile_house", 0),
		ShapeAviary:        game.BuildingShape("large_bird_aviary", 0),
		ShapeSmallAquarium: game.BuildingShape("small_aquarium", 0),
		ShapeLargeAquarium: game.BuildingShape("large_aquarium", 0),
	}
	for sIdx, shape := range shapeDefs {
		if len(shape) > 0 {
			g.StdShapes[sIdx] = g.PrecomputeShape(shape)
		}
	}
	return g
}

// GeometryForMap returns the cached uint64 bitmask geometry for mapID.
// Empty mapID returns the legacy Training Grove fallback board.
func GeometryForMap(mapID string) *MapBitGeometry {
	initGeometries()
	if strings.TrimSpace(mapID) == "" {
		return geoLegacyBoard
	}
	if idx, ok := CanonicalMapID(mapID); ok && geoByCanonID[idx] != nil {
		return geoByCanonID[idx]
	}
	return geoByCanonID[0]
}

// GeometryForMapID returns the cached uint64 bitmask geometry for canonical map index 0..24.
func GeometryForMapID(canonID uint8) *MapBitGeometry {
	initGeometries()
	if int(canonID) >= NumMaps || geoByCanonID[canonID] == nil {
		return geoByCanonID[0]
	}
	return geoByCanonID[canonID]
}

// ShapeIndexForKind maps (buildingKind, size) to a StdShapes index, or -1 if unique/unknown.
func ShapeIndexForKind(kind string, size int) int {
	switch CanonicalBuildingKind(kind) {
	case "enclosure":
		if size >= 1 && size <= 5 {
			return ShapeEnc1 + (size - 1)
		}
		return -1
	case "kiosk":
		return ShapeKiosk
	case "pavilion":
		return ShapePavilion
	case "petting_zoo":
		return ShapePettingZoo
	case "reptile_house":
		return ShapeReptileHouse
	case "aviary":
		return ShapeAviary
	case "small_aquarium":
		return ShapeSmallAquarium
	case "large_aquarium":
		return ShapeLargeAquarium
	default:
		return -1
	}
}

func (g *MapBitGeometry) setGridBit(h game.Hex, bit int8) {
	qi, ri := h.Q+gridOffsetQ, h.R+gridOffsetR
	if qi >= 0 && qi < gridDim && ri >= 0 && ri < gridDim {
		g.Grid[qi][ri] = bit
	}
}

// BitOf maps an axial hex coordinate to its bit index (0..NumCells-1) in O(1), 0 allocs.
func (g *MapBitGeometry) BitOf(h game.Hex) (uint8, bool) {
	qi, ri := h.Q+gridOffsetQ, h.R+gridOffsetR
	if qi < 0 || qi >= gridDim || ri < 0 || ri >= gridDim {
		return 0, false
	}
	b := g.Grid[qi][ri]
	if b < 0 {
		return 0, false
	}
	return uint8(b), true
}

// CellsToMask converts a hex slice into a HexMask (0 allocs).
func (g *MapBitGeometry) CellsToMask(cells []game.Hex) (HexMask, bool) {
	var m HexMask
	for _, h := range cells {
		b, ok := g.BitOf(h)
		if !ok {
			return 0, false
		}
		m |= HexMask(1) << b
	}
	return m, true
}

// MaskToCells appends coordinates for every set bit in m into dst.
func (g *MapBitGeometry) MaskToCells(m HexMask, dst []game.Hex) []game.Hex {
	cur := uint64(m)
	for cur != 0 {
		i := bits.TrailingZeros64(cur)
		cur &= cur - 1
		dst = append(dst, g.Coords[i])
	}
	return dst
}

// NeighborsOf returns the bitmask of all on-board hexes adjacent to at least one bit in m (0 allocs).
func (g *MapBitGeometry) NeighborsOf(m HexMask) HexMask {
	var adj HexMask
	cur := uint64(m)
	for cur != 0 {
		i := bits.TrailingZeros64(cur)
		cur &= cur - 1
		adj |= g.AdjMask[i]
	}
	return adj
}

// OccupiedMasks extracts occupied, kiosk, and tunnel bitmasks for player p in one pass (0 allocs).
func (g *MapBitGeometry) OccupiedMasks(p *game.Player) (occ, kiosks, tunnels HexMask) {
	if p == nil {
		return 0, 0, 0
	}
	for i := range p.Enclosures {
		e := &p.Enclosures[i]
		var em HexMask
		for _, h := range e.Cells {
			if b, ok := g.BitOf(h); ok {
				em |= HexMask(1) << b
			}
		}
		occ |= em
		if e.Kind == "kiosk" {
			kiosks |= em
		} else if e.Kind == "tunnel" {
			tunnels |= em
		}
	}
	return occ, kiosks, tunnels
}

// LiveTerrainMasks computes live water/rock bitmasks matching internal/game/sponsor_terrain.go:liveTerrain.
func (g *MapBitGeometry) LiveTerrainMasks(occ, tunnels HexMask) (liveWater, liveRock HexMask) {
	liveWater = g.WaterMask &^ (occ &^ tunnels)
	liveRock = g.RockMask &^ occ
	return liveWater, liveRock
}

// PrecomputeShape enumerates all unique rotated/reflected placements of shape on g,
// deduplicated strictly by uint64 HexMask (zero json.Marshal).
func (g *MapBitGeometry) PrecomputeShape(shape []game.Hex) []ShapeFootprint {
	if len(shape) == 0 || len(shape) > 5 {
		return nil
	}
	seen := make(map[HexMask]struct{}, g.NumCells*4)
	out := make([]ShapeFootprint, 0, g.NumCells*2)

	for i := 0; i < g.NumCells; i++ {
		origin := g.Coords[i]
		for rot := 0; rot < 6; rot++ {
			for flipIdx := 0; flipIdx < 2; flipIdx++ {
				flip := flipIdx == 1
				var mask HexMask
				valid := true
				for _, c := range shape {
					th := transformHex(c, rot, flip, origin)
					b, ok := g.BitOf(th)
					if !ok {
						valid = false
						break
					}
					mask |= HexMask(1) << b
				}
				if !valid || bits.OnesCount64(uint64(mask)) != len(shape) {
					continue
				}
				if _, dup := seen[mask]; dup {
					continue
				}
				seen[mask] = struct{}{}
				out = append(out, g.makeFootprint(mask))
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Mask < out[j].Mask })
	return out
}

func (g *MapBitGeometry) makeFootprint(mask HexMask) ShapeFootprint {
	fp := ShapeFootprint{
		Mask:          mask,
		PlainOnly:     (mask &^ g.LandMask) == 0,
		HasBuild2Only: (mask & g.Build2Mask) != 0,
		TouchesBorder: (mask & g.BorderMask) != 0,
		BorderCount:   uint8(bits.OnesCount64(uint64(mask & g.BorderMask))),
		BonusCount:    uint8(bits.OnesCount64(uint64(mask & g.BonusMask))),
	}
	var nbr HexMask
	var cnt uint8
	cur := uint64(mask)
	for cur != 0 {
		idx := bits.TrailingZeros64(cur)
		cur &= cur - 1
		fp.Cells[cnt] = g.Coords[idx]
		cnt++
		nbr |= g.AdjMask[idx]
	}
	fp.CellCount = cnt
	outNbr := nbr &^ mask
	fp.Neighbors = outNbr
	fp.WaterAdjMask = outNbr & g.WaterMask
	fp.RockAdjMask = outNbr & g.RockMask
	fp.WaterAdjCount = uint8(bits.OnesCount64(uint64(fp.WaterAdjMask)))
	fp.RockAdjCount = uint8(bits.OnesCount64(uint64(fp.RockAdjMask)))
	return fp
}

// IsFootprintLegal checks geometric legality of fp in pure bitwise operations (0 allocs).
func (g *MapBitGeometry) IsFootprintLegal(fp ShapeFootprint, occ HexMask, upgraded, terrainAllowed, disconnected, isKiosk bool, existingKiosks HexMask) bool {
	if (fp.Mask & occ) != 0 {
		return false
	}
	if !terrainAllowed && !fp.PlainOnly {
		return false
	}
	if !upgraded && fp.HasBuild2Only {
		return false
	}
	if !disconnected {
		if occ == 0 {
			if !fp.TouchesBorder {
				return false
			}
		} else if (fp.Neighbors & occ) == 0 {
			return false
		}
	}
	if isKiosk && existingKiosks != 0 {
		idx := bits.TrailingZeros64(uint64(fp.Mask))
		if idx < 64 && (g.KioskExclMask[idx]&existingKiosks) != 0 {
			return false
		}
	}
	return true
}

// ForEachLegalPlacement invokes fn for every geometrically legal placement of shapeIdx (0 allocs).
func (g *MapBitGeometry) ForEachLegalPlacement(shapeIdx int, occ HexMask, upgraded, terrainAllowed, disconnected bool, existingKiosks HexMask, fn func(ShapeFootprint) bool) {
	if shapeIdx < 0 || shapeIdx >= NumStdShapes {
		return
	}
	isKiosk := shapeIdx == ShapeKiosk
	for _, fp := range g.StdShapes[shapeIdx] {
		if !g.IsFootprintLegal(fp, occ, upgraded, terrainAllowed, disconnected, isKiosk, existingKiosks) {
			continue
		}
		if !fn(fp) {
			return
		}
	}
}

// HasLegalPlacement checks in < 1 us (0 allocs) whether shapeIdx has at least one geometrically
// legal placement satisfying live water/rock adjacency requirements (S02 realizability gate).
func (g *MapBitGeometry) HasLegalPlacement(shapeIdx int, occ, tunnels HexMask, upgraded, terrainAllowed, disconnected bool, needWater, needRock int) bool {
	if shapeIdx < 0 || shapeIdx >= NumStdShapes {
		return false
	}
	liveWater, liveRock := g.LiveTerrainMasks(occ, tunnels)
	for _, fp := range g.StdShapes[shapeIdx] {
		if !g.IsFootprintLegal(fp, occ, upgraded, terrainAllowed, disconnected, false, 0) {
			continue
		}
		if !terrainAllowed {
			if needWater > 0 && bits.OnesCount64(uint64(fp.Neighbors&liveWater)) < needWater {
				continue
			}
			if needRock > 0 && bits.OnesCount64(uint64(fp.Neighbors&liveRock)) < needRock {
				continue
			}
		}
		return true
	}
	return false
}

// ComputePackingMetrics executes zero-allocation uint64 bitmask flood-fill BFS over remaining
// free land hexes to quantify dead-ends, isolated 1/2-hex pockets, boundary length, and adjacency.
func (g *MapBitGeometry) ComputePackingMetrics(occ HexMask) PackingMetrics {
	freeLand := g.LandMask &^ occ
	pm := PackingMetrics{
		FreeLandCount:       bits.OnesCount64(uint64(freeLand)),
		OccupiedCount:       bits.OnesCount64(uint64(occ)),
		UncoveredBorderLand: bits.OnesCount64(uint64(freeLand & g.BorderMask)),
	}

	// Count water/rock hexes not yet adjacent to any building.
	occNbr := g.NeighborsOf(occ)
	pm.UncoveredWaterAdj = bits.OnesCount64(uint64(g.WaterMask &^ occNbr))
	pm.UncoveredRockAdj = bits.OnesCount64(uint64(g.RockMask &^ occNbr))

	// Degree & exposed boundary scan over freeLand (0 allocs).
	cur := uint64(freeLand)
	for cur != 0 {
		i := bits.TrailingZeros64(cur)
		cur &= cur - 1
		freeNbrs := bits.OnesCount64(uint64(g.AdjMask[i] & freeLand))
		if freeNbrs <= 1 {
			pm.DeadEndCount++
		}
		pm.ExposedBoundary += 6 - freeNbrs
	}

	// Pure bitwise BFS connected components over freeLand (0 allocs).
	unvisited := freeLand
	for unvisited != 0 {
		seedBit := HexMask(1) << uint(bits.TrailingZeros64(uint64(unvisited)))
		comp := seedBit
		frontier := seedBit
		for frontier != 0 {
			next := (g.NeighborsOf(frontier) & freeLand) &^ comp
			comp |= next
			frontier = next
		}
		unvisited &^= comp
		sz := bits.OnesCount64(uint64(comp))
		pm.ComponentCount++
		if sz > pm.MaxComponentSize {
			pm.MaxComponentSize = sz
		}
		if sz == 1 {
			pm.Isolated1Count++
		} else if sz == 2 {
			pm.Isolated2Count++
		}
	}
	return pm
}

// ComputeRHex computes the strictly orthogonal bounded micro-residual R_hex in [-2.5, +2.5] VP
// for a placement action. Never counts already-applied placement bonuses or immediate income.
func (g *MapBitGeometry) ComputeRHex(
	beforeOcc, afterOcc, placedMask HexMask,
	buildingKind string,
	kioskAdjBuildings int,
	kioskGoalSaturated bool,
	pavilionGoalSaturated bool,
) float32 {
	if placedMask == 0 || afterOcc == beforeOcc {
		return 0
	}
	before := g.ComputePackingMetrics(beforeOcc)
	after := g.ComputePackingMetrics(afterOcc)

	// 1. Penalize creating new isolated 1-hex / 2-hex pockets and dead-end hexes.
	dIso1 := after.Isolated1Count - before.Isolated1Count
	dIso2 := after.Isolated2Count - before.Isolated2Count
	dDead := after.DeadEndCount - before.DeadEndCount
	dBound := after.ExposedBoundary - before.ExposedBoundary

	var score float32
	score -= 0.45 * float32(dIso1)
	score -= 0.22 * float32(dIso2)
	score -= 0.10 * float32(dDead)
	score -= 0.015 * float32(dBound)

	// 2. Kiosk future unrealized adjacency potential & S05 saturation guard.
	kind := CanonicalBuildingKind(buildingKind)
	switch kind {
	case "kiosk":
		// Future adjacent free land hexes not yet monetized in s_leaf income.
		futureAdjFree := bits.OnesCount64(uint64(g.NeighborsOf(placedMask) & (g.LandMask &^ afterOcc)))
		score += 0.12 * float32(futureAdjFree)
		if kioskGoalSaturated && kioskAdjBuildings <= 1 {
			score -= 0.75
		}
	case "pavilion":
		// S05 saturation guard: discourage spamming pavilions once #015 or pavilion target is capped.
		if pavilionGoalSaturated {
			score -= 0.85
		}
	}

	return clampF32(score, -MaxRHexVP, MaxRHexVP)
}

func transformHex(c game.Hex, rotation int, flip bool, origin game.Hex) game.Hex {
	q, r := c.Q, c.R
	if flip {
		q, r = r, q
	}
	steps := ((rotation % 6) + 6) % 6
	for j := 0; j < steps; j++ {
		q, r = -r, q+r
	}
	return game.Hex{Q: q + origin.Q, R: r + origin.R}
}

func hexDist(a, b game.Hex) int {
	dq := a.Q - b.Q
	dr := a.R - b.R
	ds := dq + dr
	if dq < 0 {
		dq = -dq
	}
	if dr < 0 {
		dr = -dr
	}
	if ds < 0 {
		ds = -ds
	}
	return (dq + dr + ds) / 2
}

func parsePairStr(s string) (game.Hex, bool) {
	parts := strings.SplitN(strings.TrimSpace(s), ",", 2)
	if len(parts) != 2 {
		return game.Hex{}, false
	}
	q, okQ := parseIntSimple(parts[0])
	r, okR := parseIntSimple(parts[1])
	if !okQ || !okR {
		return game.Hex{}, false
	}
	return game.Hex{Q: q, R: r}, true
}

func parseIntSimple(s string) (int, bool) {
	s = strings.TrimSpace(s)
	if len(s) == 0 {
		return 0, false
	}
	neg := false
	i := 0
	if s[0] == '-' {
		neg = true
		i = 1
	} else if s[0] == '+' {
		i = 1
	}
	if i >= len(s) {
		return 0, false
	}
	v := 0
	for ; i < len(s); i++ {
		c := s[i]
		if c < '0' || c > '9' {
			return 0, false
		}
		v = v*10 + int(c-'0')
	}
	if neg {
		v = -v
	}
	return v, true
}
