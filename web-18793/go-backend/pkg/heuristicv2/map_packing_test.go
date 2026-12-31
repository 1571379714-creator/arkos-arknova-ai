package heuristicv2

import (
	"math/bits"
	"testing"

	"arknova.training/internal/game"
)

func TestMapPackingAll25MapsGeometryAndLegality(t *testing.T) {
	for mid := uint8(0); mid < NumMaps; mid++ {
		g := GeometryForMapID(mid)
		if g == nil {
			t.Fatalf("nil geometry for map %d", mid)
		}
		if g.NumCells != 58 {
			t.Fatalf("map %s (%d): NumCells=%d, want 58", g.MapID, mid, g.NumCells)
		}
		if bits.OnesCount64(uint64(g.AllMask)) != 58 {
			t.Fatalf("map %s: AllMask popcount != 58", g.MapID)
		}
		// Land, Water, Rock partition AllMask cleanly.
		if (g.LandMask|g.WaterMask|g.RockMask) != g.AllMask ||
			(g.LandMask&g.WaterMask) != 0 || (g.LandMask&g.RockMask) != 0 || (g.WaterMask&g.RockMask) != 0 {
			t.Fatalf("map %s: terrain masks do not partition AllMask", g.MapID)
		}
		// Verify BitOf roundtrip for every cell.
		for i := 0; i < g.NumCells; i++ {
			b, ok := g.BitOf(g.Coords[i])
			if !ok || int(b) != i {
				t.Fatalf("map %s: BitOf(%v)=(%d,%v), want (%d,true)", g.MapID, g.Coords[i], b, ok, i)
			}
		}
		// Verify precomputed shapes exist and every opening legal Enc1/Enc3 placement matches game.ValidateBuild.
		p := &game.Player{MapID: g.MapID}
		for _, sIdx := range []int{ShapeEnc1, ShapeEnc3, ShapeEnc5} {
			if len(g.StdShapes[sIdx]) == 0 {
				t.Fatalf("map %s: empty StdShapes[%d]", g.MapID, sIdx)
			}
			checked := 0
			g.ForEachLegalPlacement(sIdx, 0, false, false, false, 0, func(fp ShapeFootprint) bool {
				if err := game.ValidateBuild(p, fp.CellsSlice(), false); err != nil {
					t.Fatalf("map %s shape %d footprint %v failed ValidateBuild: %v", g.MapID, sIdx, fp.CellsSlice(), err)
				}
				checked++
				return checked < 8
			})
			if checked == 0 {
				t.Fatalf("map %s shape %d had 0 opening legal placements", g.MapID, sIdx)
			}
		}
	}

	// Verify legacy Training Grove fallback (empty MapID) works safely with 42 cells.
	leg := GeometryForMap("")
	if leg == nil || leg.NumCells != 42 {
		t.Fatalf("legacy board fallback NumCells=%d, want 42", leg.NumCells)
	}
}

func TestMapPackingBFSZeroAllocAndRHexBounds(t *testing.T) {
	g := GeometryForMap("0")
	// Empty board: single connected land component (or few components), zero dead-end crash.
	m0 := g.ComputePackingMetrics(0)
	if m0.FreeLandCount != bits.OnesCount64(uint64(g.LandMask)) || m0.OccupiedCount != 0 {
		t.Fatalf("unexpected empty board metrics: %+v", m0)
	}

	// Pick a legal opening Enc3 placement and verify RHex is strictly bounded in [-2.5, +2.5].
	var fp ShapeFootprint
	found := false
	g.ForEachLegalPlacement(ShapeEnc3, 0, false, false, false, 0, func(cand ShapeFootprint) bool {
		fp = cand
		found = true
		return false
	})
	if !found {
		t.Fatalf("no opening Enc3 found on map 0")
	}
	rHex := g.ComputeRHex(0, fp.Mask, fp.Mask, "enclosure", 0, false, false)
	if rHex < -MaxRHexVP || rHex > MaxRHexVP {
		t.Fatalf("RHex %v out of bounds [-%v, +%v]", rHex, MaxRHexVP, MaxRHexVP)
	}

	// Verify S05 pavilion saturation penalty is strictly negative relative to unsaturated.
	var pav ShapeFootprint
	g.ForEachLegalPlacement(ShapePavilion, fp.Mask, false, false, false, 0, func(cand ShapeFootprint) bool {
		pav = cand
		return false
	})
	rUnsat := g.ComputeRHex(fp.Mask, fp.Mask|pav.Mask, pav.Mask, "pavilion", 0, false, false)
	rSat := g.ComputeRHex(fp.Mask, fp.Mask|pav.Mask, pav.Mask, "pavilion", 0, false, true)
	if !(rSat < rUnsat) {
		t.Fatalf("expected S05 pavilion saturation penalty: sat=%v unsat=%v", rSat, rUnsat)
	}

	// Verify HasLegalPlacement checks water/rock adjacency accurately on Map 0.
	if !g.HasLegalPlacement(ShapeEnc2, 0, 0, false, false, false, 1, 0) {
		t.Fatalf("map 0 should have opening Enc2 adjacent to water")
	}
	if !g.HasLegalPlacement(ShapeEnc2, 0, 0, false, false, false, 0, 1) {
		t.Fatalf("map 0 should have opening Enc2 adjacent to rock")
	}

	// Verify zero heap allocations on ComputePackingMetrics and HasLegalPlacement!
	allocsBFS := testing.AllocsPerRun(200, func() {
		_ = g.ComputePackingMetrics(fp.Mask)
	})
	if allocsBFS != 0 {
		t.Fatalf("ComputePackingMetrics allocated %.2f allocs/op, want 0", allocsBFS)
	}
	allocsHas := testing.AllocsPerRun(200, func() {
		_ = g.HasLegalPlacement(ShapeEnc3, fp.Mask, 0, false, false, false, 1, 0)
	})
	if allocsHas != 0 {
		t.Fatalf("HasLegalPlacement allocated %.2f allocs/op, want 0", allocsHas)
	}
}
