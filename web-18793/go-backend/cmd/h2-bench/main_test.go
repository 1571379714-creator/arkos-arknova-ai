package main

import (
	"math"
	"testing"

	"arknova.training/internal/game"
)

func TestTabletopVPAndComputeEF(t *testing.T) {
	cases := []struct {
		name     string
		appeal   int
		cp       int
		turns    int
		wantBGA  int
		wantVP   int
		wantEF   float64
	}{
		{
			name:    "turn0_origin_0_0",
			appeal:  0,
			cp:      0,
			turns:   1,
			wantBGA: -14,
			wantVP:  -114,
			wantEF:  0.0,
		},
		{
			name:    "track_crossing_94_10",
			appeal:  94,
			cp:      10,
			turns:   30,
			wantBGA: 100,
			wantVP:  0,
			wantEF:  114.0 / 30.0, // 3.800
		},
		{
			name:    "post_crossing_100_10",
			appeal:  100,
			cp:      10,
			turns:   30,
			wantBGA: 106,
			wantVP:  6,
			wantEF:  120.0 / 30.0, // 4.000
		},
		{
			name:    "high_cp_90_20",
			appeal:  90,
			cp:      20,
			turns:   35,
			wantBGA: 126,
			wantVP:  26,
			wantEF:  140.0 / 35.0, // 4.000
		},
		{
			name:    "zero_turns_guard",
			appeal:  94,
			cp:      10,
			turns:   0,
			wantBGA: 100,
			wantVP:  0,
			wantEF:  114.0, // guarded to turns=1, no divide-by-zero / Inf / NaN
		},
		{
			name:    "negative_turns_guard",
			appeal:  0,
			cp:      0,
			turns:   -5,
			wantBGA: -14,
			wantVP:  -114,
			wantEF:  0.0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			bga := game.BGAScore(tc.appeal, tc.cp)
			if bga != tc.wantBGA {
				t.Fatalf("game.BGAScore(%d, %d) = %d, want %d", tc.appeal, tc.cp, bga, tc.wantBGA)
			}
			vp := tabletopVP(bga)
			if vp != tc.wantVP {
				t.Fatalf("tabletopVP(%d) = %d, want %d", bga, vp, tc.wantVP)
			}
			ef := computeEF(bga, tc.turns)
			if math.IsNaN(ef) || math.IsInf(ef, 0) {
				t.Fatalf("computeEF(%d, %d) returned non-finite %v", bga, tc.turns, ef)
			}
			if math.Abs(ef-tc.wantEF) > 1e-9 {
				t.Fatalf("computeEF(%d, %d) = %.9f, want %.9f", bga, tc.turns, ef, tc.wantEF)
			}
		})
	}
}

func TestSummarizeBlockVPAndEFRatio(t *testing.T) {
	// Deal 1: A gets VP=+26 (BGA=126) in 35 turns -> EF=140/35=4.000; B gets VP=0 (BGA=100) in 40 turns -> EF=114/40=2.850.
	// Deal 2: A gets VP=+6  (BGA=106) in 45 turns -> EF=120/45=2.6667; B gets VP=-14 (BGA=86) in 40 turns -> EF=100/40=2.500.
	deals := []dealResult{
		{
			seed: 1, mapID: "0", isFast: true,
			games:     make([]gameResult, 2),
			completed: 2,
			pairedVP:  26,
			pairedWR:  1.0,
			aVP:       float64(tabletopVP(126)),
			bVP:       float64(tabletopVP(100)),
			aEF:       computeEF(126, 35),
			bEF:       computeEF(100, 40),
			aTurns:    35,
			bTurns:    40,
		},
		{
			seed: 2, mapID: "1", isFast: false,
			games:     make([]gameResult, 2),
			completed: 2,
			pairedVP:  20,
			pairedWR:  1.0,
			aVP:       float64(tabletopVP(106)),
			bVP:       float64(tabletopVP(86)),
			aEF:       computeEF(106, 45),
			bEF:       computeEF(86, 40),
			aTurns:    45,
			bTurns:    40,
		},
	}

	bs := summarizeBlock("ALL", deals)
	if bs.AvgVPA != 16.0 || bs.AvgVPB != -7.0 {
		t.Fatalf("AvgVP got (%.2f, %.2f), want (16.00, -7.00)", bs.AvgVPA, bs.AvgVPB)
	}
	wantEFA := round3((4.0 + 120.0/45.0) / 2.0) // 3.333
	wantEFB := round3((2.85 + 2.50) / 2.0)      // 2.675
	if bs.EFA != wantEFA || bs.EFB != wantEFB {
		t.Fatalf("EF got (%.3f, %.3f), want (%.3f, %.3f)", bs.EFA, bs.EFB, wantEFA, wantEFB)
	}
	// EFRatioA = (16 + 114) / 40 = 130 / 40 = 3.250 (strictly different from mean per-game EF 3.333 via Jensen!)
	// EFRatioB = (-7 + 114) / 40 = 107 / 40 = 2.675 (same turns => equals EFB).
	if bs.EFRatioA != 3.25 || bs.EFRatioB != 2.675 {
		t.Fatalf("EFRatio got (%.3f, %.3f), want (3.250, 2.675)", bs.EFRatioA, bs.EFRatioB)
	}
}
