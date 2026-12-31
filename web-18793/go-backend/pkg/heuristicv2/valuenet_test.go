package heuristicv2

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
	"testing"
)

func buildSyntheticActiveWeights(modeMask uint32) []byte {
	buf := make([]byte, ValueNetBinarySize)
	payload := buf[ValueNetHeaderSize:]
	off := 0

	putF32 := func(v float32) {
		binary.LittleEndian.PutUint32(payload[off:off+4], math.Float32bits(v))
		off += 4
	}
	fillTable := func(rows, cols int, scale float32) {
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				q := int8(((r*7 + c*13) % 11) - 5)
				payload[off] = byte(q)
				off++
			}
		}
		for c := 0; c < cols; c++ {
			putF32(scale * float32(c+1))
		}
	}

	fillTable(eVariantRows, eVariantDim, 0.01)
	fillTable(eMapRows, eMapDim, 0.01)
	fillTable(eCardRows, eCardDim, 0.005)
	fillTable(eCardRows, eCardDim, 0.005)

	// W1 [96][168] + s1[96] + b1[96] + g1[96]
	for o := 0; o < ValueNetHidden1; o++ {
		for i := 0; i < ValueNetInputDim; i++ {
			payload[off] = byte(int8(((o*5 + i*3) % 9) - 4))
			off++
		}
	}
	for o := 0; o < ValueNetHidden1; o++ {
		putF32(0.01)
	}
	for o := 0; o < ValueNetHidden1; o++ {
		putF32(0.02 * float32((o%5)-2))
	}
	for o := 0; o < ValueNetHidden1; o++ {
		putF32(1.0)
	}

	// W2 [48][96] + s2[48] + b2[48] + g2[48]
	for o := 0; o < ValueNetHidden2; o++ {
		for i := 0; i < ValueNetHidden1; i++ {
			payload[off] = byte(int8(((o*11 + i*7) % 9) - 4))
			off++
		}
	}
	for o := 0; o < ValueNetHidden2; o++ {
		putF32(0.01)
	}
	for o := 0; o < ValueNetHidden2; o++ {
		putF32(0.01 * float32((o%3)-1))
	}
	for o := 0; o < ValueNetHidden2; o++ {
		putF32(1.0)
	}

	// W_head[2][48] + b_head[2] + vp_skip_w + mgn_skip_w
	for h := 0; h < ValueNetOutputDim; h++ {
		for i := 0; i < ValueNetHidden2; i++ {
			putF32(0.02 * float32(((h*17+i*3)%7)-3))
		}
	}
	putF32(0.05)  // b_head[0] (win)
	putF32(-0.03) // b_head[1] (mgn_s)
	putF32(0.35)  // vp_skip_w
	putF32(0.85)  // mgn_skip_w

	if off != ValueNetPayloadSize {
		panic("synthetic payload cursor mismatch")
	}

	sum := sha256.Sum256(payload)
	writeValueNetHeader(buf[:ValueNetHeaderSize], ValueNetHeader{
		FormatVersion: ValueNetFormatVer,
		ModeMask:      modeMask,
		ScalarDim:     PhiScalarDim,
		InputDim:      ValueNetInputDim,
		Hidden1:       ValueNetHidden1,
		Hidden2:       ValueNetHidden2,
		PayloadSHA256: sum,
		Provenance:    "synthetic-unit-test",
	})
	return buf
}

func makeSamplePhiInput() PhiV2Input {
	var in PhiV2Input
	for i := range in.HandCIDs {
		in.HandCIDs[i] = CardIDPad
	}
	for i := range in.ZooCIDs {
		in.ZooCIDs[i] = CardIDPad
	}
	for i := range in.DispCIDs {
		in.DispCIDs[i] = CardIDPad
	}
	for i := range in.ProjObjCIDs {
		in.ProjObjCIDs[i] = CardIDPad
	}
	in.Scalars[0] = 1.0
	in.Scalars[3] = 1.0
	in.Scalars[4] = 1.0
	in.Scalars[17] = 0.45
	in.Scalars[18] = 0.30
	in.Scalars[23] = 0.50
	in.Scalars[PhiIdxOppPriVPDiff] = 0.24 // +12 VP lead
	in.MapID = 5
	in.VariantIDs = [NumActions]uint8{1, 2, 3, 4, 0}
	in.HandCIDs[0], in.HandCIDs[1], in.HandCIDs[2] = 12, 88, CardIDUnknown
	in.ZooCIDs[0], in.ZooCIDs[1] = 45, 299
	for i := 0; i < 6; i++ {
		in.DispCIDs[i] = uint16(10 + i*15)
		if i < 3 {
			in.DispWeights[i] = 1.0
		} else {
			in.DispWeights[i] = 0.4
		}
	}
	in.ProjObjCIDs[0], in.ProjObjCIDs[1] = 101, 1
	in.ProjObjWeights[0], in.ProjObjWeights[1] = 0.6667, 1.0
	return in
}

func TestValueNetBootstrapAndValidation(t *testing.T) {
	// 1. Verify ModeMask=0 bootstrap disabled state via BuildBootstrapWeightsBinary & BuildBootstrapPriorsBinary.
	bootVN, err := ParseValueNet(BuildBootstrapWeightsBinary("test-bootstrap"))
	if err != nil {
		t.Fatalf("ParseValueNet(bootstrap) failed: %v", err)
	}
	if bootVN.Enabled() || bootVN.ModeMask() != 0 {
		t.Fatalf("bootstrap weights must have ModeMask=0 (disabled)")
	}
	if bootVN.SupportsMode(Mode2PMarineDraft) || bootVN.SupportsMode(ModeMaskAllPhaseB) {
		t.Fatalf("bootstrap ModeMask=0 must not support any mode")
	}
	in := makeSamplePhiInput()
	if w, m, vk := bootVN.Eval(&in); w != 0 || m != 0 || vk != 0 {
		t.Fatalf("disabled bootstrap Eval=(%v,%v,%v), want (0,0,0)", w, m, vk)
	}
	bootPR, err := ParsePriors(BuildBootstrapPriorsBinary("test-bootstrap"))
	if err != nil {
		t.Fatalf("ParsePriors(bootstrap) failed: %v", err)
	}
	if bootPR.Enabled() || bootPR.Header.ModeMask != 0 {
		t.Fatalf("bootstrap priors must have ModeMask=0")
	}

	// 2. Verify embedded live Phase B Universal assets/weights_22.bin & priors_22.bin (ModeMask=0x1FF).
	vn := DefaultValueNet()
	if len(vn.Header.FileSHA256Hex) != 64 {
		t.Fatalf("expected 64-hex FileSHA256Hex, got %q", vn.Header.FileSHA256Hex)
	}
	if vn.ModeMask() != ModeMaskAllPhaseB || !vn.Enabled() {
		t.Fatalf("embedded Phase B weights ModeMask=0x%03x enabled=%v, want 0x%03x true", vn.ModeMask(), vn.Enabled(), ModeMaskAllPhaseB)
	}
	for name, req := range map[string]uint32{
		"2P_Marine_Draft":          Mode2PMarineDraft,
		"2P_Marine_Draft_Peaceful": Mode2PMarineDraft | ModeBitPeaceful,
		"2P_Marine_NoDraft":        Mode2PMarineNoDraft,
		"2P_Base":                  Mode2PBase,
		"2P_Base_Peaceful":         Mode2PBase | ModeBitPeaceful,
		"3P_Marine_Draft":          Mode3PMarineDraft,
		"3P_Marine_NoDraft":        Mode3PMarineNoDraft,
		"3P_Base":                  Mode3PBase,
		"3P_Base_Peaceful":         Mode3PBase | ModeBitPeaceful,
		"4P_Marine_Draft":          Mode4PMarineDraft,
		"4P_Marine_Draft_Peaceful": Mode4PMarineDraft | ModeBitPeaceful,
		"4P_Base_Or_NoDraft":       Mode4PBaseOrNoDraft,
	} {
		if !vn.SupportsMode(req) {
			t.Fatalf("embedded Phase B ModeMask=0x1FF MUST support %s (0x%03x)", name, req)
		}
	}
	if vn.SupportsMode(0) {
		t.Fatalf("embedded Phase B ModeMask=0x1FF MUST still reject 1P_Solo (requiredBits=0)")
	}
	wLive, mLive, vkLive := vn.Eval(&in)
	if math.IsNaN(float64(wLive)) || math.IsNaN(float64(mLive)) || math.IsNaN(float64(vkLive)) || vkLive == 0 {
		t.Fatalf("embedded Phase B live Eval invalid: (%v,%v,%v)", wLive, mLive, vkLive)
	}
	if allocs := testing.AllocsPerRun(200, func() { _, _, _ = vn.Eval(&in) }); allocs != 0 {
		t.Fatalf("embedded live ValueNet.Eval allocated %.2f allocs/op, want 0", allocs)
	}

	pr := DefaultPriors()
	if !pr.Enabled() || pr.Header.ModeMask != ModeMaskAllPhaseB {
		t.Fatalf("embedded Phase B priors ModeMask=0x%03x enabled=%v, want 0x%03x true", pr.Header.ModeMask, pr.Enabled(), ModeMaskAllPhaseB)
	}
	if !pr.SupportsMode(Mode2PMarineDraft) || !pr.SupportsMode(Mode2PMarineDraft|ModeBitPeaceful) || !pr.SupportsMode(Mode2PBase) || !pr.SupportsMode(Mode3PMarineDraft) || !pr.SupportsMode(Mode4PBaseOrNoDraft|ModeBitPeaceful) || pr.SupportsMode(0) {
		t.Fatalf("embedded Phase B priors ModeMask gating mismatch")
	}
	// Verify all 48/48 T4 frozen-opp DeltaOppVP buckets are populated and positive across 2P/3P/4P x Base/Marine.
	for _, np := range []int{2, 3, 4} {
		for _, isMar := range []bool{true, false} {
			req := Mode2PBase
			if np == 2 && isMar {
				req = Mode2PMarineDraft
			} else if np == 3 && isMar {
				req = Mode3PMarineDraft
			} else if np == 3 && !isMar {
				req = Mode3PBase
			} else if np == 4 && isMar {
				req = Mode4PMarineDraft
			} else if np == 4 && !isMar {
				req = Mode4PBaseOrNoDraft
			}
			for _, turn := range []int{2, 7, 12, 17, 22, 27, 32, 38} {
				tp := pr.TempoFor(np, isMar, turn, req)
				if math.IsNaN(float64(tp.DeltaOppVP)) || tp.DeltaOppVP <= 0 || tp.DeltaOppVP > 12 {
					t.Fatalf("invalid live T4 DeltaOppVP for %dP marine=%v turn=%d: %+v", np, isMar, turn, tp)
				}
			}
		}
	}
	if len(pr.Header.FileSHA256Hex) != 64 {
		t.Fatalf("expected 64-hex priors FileSHA256Hex, got %q", pr.Header.FileSHA256Hex)
	}

	// 3. Corrupt SHA256, bad magic, and truncated inputs must fail cleanly.
	bad := append([]byte(nil), embeddedWeights22...)
	bad[ValueNetHeaderSize+10] ^= 0xFF
	if _, err := ParseValueNet(bad); err == nil {
		t.Fatalf("corrupted payload SHA256 must fail ParseValueNet")
	}
	badMagic := append([]byte(nil), embeddedWeights22...)
	badMagic[0] = 'X'
	if _, err := ParseValueNet(badMagic); err == nil {
		t.Fatalf("bad magic must fail ParseValueNet")
	}
	if _, err := ParseValueNet(embeddedWeights22[:100]); err == nil {
		t.Fatalf("truncated binary must fail ParseValueNet")
	}
	badP := append([]byte(nil), embeddedPriors22...)
	badP[PriorsHeaderSize+5] ^= 0xAA
	if _, err := ParsePriors(badP); err == nil {
		t.Fatalf("corrupted priors payload SHA256 must fail ParsePriors")
	}
}

func TestValueNetForwardParityAndModeMask(t *testing.T) {
	raw := buildSyntheticActiveWeights(ModeMaskPhaseA)
	vn, err := ParseValueNet(raw)
	if err != nil {
		t.Fatalf("ParseValueNet synthetic failed: %v", err)
	}
	if !vn.Enabled() || !vn.SupportsMode(Mode2PMarineDraft) {
		t.Fatalf("Phase A ValueNet must support Mode2PMarineDraft")
	}
	if vn.SupportsMode(Mode2PMarineDraft|ModeBitPeaceful) || vn.SupportsMode(Mode3PMarineDraft) || vn.SupportsMode(0) {
		t.Fatalf("Phase A ValueNet must reject Peaceful, 3P, and 1P solo")
	}

	in := makeSamplePhiInput()
	win, mgn, vk := vn.Eval(&in)
	if math.IsNaN(float64(win)) || math.IsNaN(float64(mgn)) || math.IsNaN(float64(vk)) {
		t.Fatalf("Eval returned NaN: (%v, %v, %v)", win, mgn, vk)
	}
	// Verify V_kernel = 20 * win + 0.20 * mgn.
	wantVK := 20.0*win + 0.20*mgn
	if math.Abs(float64(vk-wantVK)) > 1e-5 {
		t.Fatalf("V_kernel=%v != 20*win+0.2*mgn=%v", vk, wantVK)
	}
	// Verify monotonic response to VP lead via positive vp_skip_w / mgn_skip_w anchors.
	inAhead := in
	inAhead.Scalars[PhiIdxOppPriVPDiff] = 0.80 // +40 VP
	inBehind := in
	inBehind.Scalars[PhiIdxOppPriVPDiff] = -0.80 // -40 VP
	wHi, mHi, vkHi := vn.Eval(&inAhead)
	wLo, mLo, vkLo := vn.Eval(&inBehind)
	if !(wHi > wLo && mHi > mLo && vkHi > vkLo) {
		t.Fatalf("expected higher score when +40 VP ahead: ahead=(%v,%v,%v) behind=(%v,%v,%v)", wHi, mHi, vkHi, wLo, mLo, vkLo)
	}

	// Verify EvalDetailed clamps RHex and RSel strictly within bounds.
	det := vn.EvalDetailed(&in, Mode2PMarineDraft, 9.9, 5.5)
	if !det.UsedValueNet || det.RHex != MaxRHexVP || det.RSel != MaxRSelVP {
		t.Fatalf("EvalDetailed bounds failed: %+v", det)
	}
	detGated := vn.EvalDetailed(&in, Mode2PMarineDraft|ModeBitPeaceful, 1.0, 0.5)
	if detGated.UsedValueNet {
		t.Fatalf("Peaceful mode must be gated out on Phase A ValueNet")
	}

	// Verify zero heap allocations per Eval call!
	allocs := testing.AllocsPerRun(200, func() {
		_, _, _ = vn.Eval(&in)
	})
	if allocs != 0 {
		t.Fatalf("ValueNet.Eval allocated %.2f allocs/op, MUST be 0 allocs/op", allocs)
	}
}

func BenchmarkValueNetEval(b *testing.B) {
	vn, err := ParseValueNet(buildSyntheticActiveWeights(ModeMaskAllPhaseB))
	if err != nil {
		b.Fatal(err)
	}
	in := makeSamplePhiInput()
	var sink float32
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _, vk := vn.Eval(&in)
		sink += vk
	}
	if sink == 123456789.0 {
		b.Log(sink)
	}
}

// TestValueNetIndependentFloat64Reference independently executes the Appendix A.1 equations
// in float64 from raw dequantized parameters and verifies Go's unrolled float32 Eval agrees to < 1e-5.
func TestValueNetIndependentFloat64Reference(t *testing.T) {
	vn, err := ParseValueNet(buildSyntheticActiveWeights(ModeMaskAllPhaseB))
	if err != nil {
		t.Fatal(err)
	}
	in := makeSamplePhiInput()

	var x [ValueNetInputDim]float64
	for i := 0; i < PhiScalarDim; i++ {
		x[i] = float64(in.Scalars[i])
	}
	for a := 0; a < NumActions; a++ {
		v := in.VariantIDs[a]
		x[120+a*2] = float64(vn.eVariant[a*5+int(v)][0])
		x[120+a*2+1] = float64(vn.eVariant[a*5+int(v)][1])
	}
	for d := 0; d < 6; d++ {
		x[130+d] = float64(vn.eMap[in.MapID][d])
	}
	for _, cid := range in.HandCIDs {
		if cid != CardIDPad {
			for d := 0; d < 8; d++ {
				x[136+d] += 0.25 * float64(vn.eHandDisp[cid][d])
			}
		}
	}
	for i, cid := range in.DispCIDs {
		if cid != CardIDPad {
			for d := 0; d < 8; d++ {
				x[144+d] += 0.25 * float64(in.DispWeights[i]) * float64(vn.eHandDisp[cid][d])
			}
		}
	}
	for _, cid := range in.ZooCIDs {
		if cid != CardIDPad {
			for d := 0; d < 8; d++ {
				x[152+d] += 0.125 * float64(vn.eZooProj[cid][d])
			}
		}
	}
	for i, cid := range in.ProjObjCIDs {
		if cid != CardIDPad {
			for d := 0; d < 8; d++ {
				x[160+d] += 0.25 * float64(in.ProjObjWeights[i]) * float64(vn.eZooProj[cid][d])
			}
		}
	}

	hswish64 := func(z float64) float64 {
		t := z + 3.0
		if t < 0 {
			t = 0
		} else if t > 6 {
			t = 6
		}
		return z * t / 6.0
	}

	var h1 [ValueNetHidden1]float64
	var ms1 float64
	for o := 0; o < ValueNetHidden1; o++ {
		acc := float64(vn.b1[o])
		for i := 0; i < ValueNetInputDim; i++ {
			acc += float64(vn.w1[o][i]) * x[i]
		}
		h1[o] = acc
		ms1 += acc * acc
	}
	inv1 := 1.0 / math.Sqrt(ms1/float64(ValueNetHidden1)+1e-5)
	for o := 0; o < ValueNetHidden1; o++ {
		h1[o] = hswish64(h1[o] * inv1 * float64(vn.g1[o]))
	}

	var h2 [ValueNetHidden2]float64
	var ms2 float64
	for o := 0; o < ValueNetHidden2; o++ {
		acc := float64(vn.b2[o])
		for i := 0; i < ValueNetHidden1; i++ {
			acc += float64(vn.w2[o][i]) * h1[i]
		}
		h2[o] = acc
		ms2 += acc * acc
	}
	inv2 := 1.0 / math.Sqrt(ms2/float64(ValueNetHidden2)+1e-5)
	for o := 0; o < ValueNetHidden2; o++ {
		h2[o] = hswish64(h2[o] * inv2 * float64(vn.g2[o]))
	}

	rw := float64(vn.b3[0])
	rm := float64(vn.b3[1])
	for i := 0; i < ValueNetHidden2; i++ {
		rw += float64(vn.w3[0][i]) * h2[i]
		rm += float64(vn.w3[1][i]) * h2[i]
	}
	vpLead := 50.0 * float64(in.Scalars[PhiIdxOppPriVPDiff])
	vpSkip := math.Max(0, float64(vn.vpSkip))
	refWin := rw + vpSkip*math.Tanh(vpLead/20.0)
	refMgn := 20.0*rm + float64(vn.mgnSkip)*vpLead
	refVK := 20.0*refWin + 0.20*refMgn

	gotWin, gotMgn, gotVK := vn.Eval(&in)
	if math.Abs(float64(gotWin)-refWin) > 1e-5 ||
		math.Abs(float64(gotMgn)-refMgn) > 1e-4 ||
		math.Abs(float64(gotVK)-refVK) > 1e-4 {
		t.Fatalf("Eval mismatch vs float64 ref: got=(%v,%v,%v) ref=(%v,%v,%v)",
			gotWin, gotMgn, gotVK, refWin, refMgn, refVK)
	}
}

func TestPriorsSyntheticActiveRoundtrip(t *testing.T) {
	buf := make([]byte, PriorsBinarySize)
	payload := buf[PriorsHeaderSize:]
	putI16 := func(off int, v int16) {
		binary.LittleEndian.PutUint16(payload[off:off+2], uint16(v))
	}

	// 1. Set T1 card #001 (reprint index 0): marine win_delta = +0.120, mgn_delta/20 = +0.250 (5.0 VP).
	cid001 := int(CanonicalCardID("001"))
	baseOff001 := cid001 * 12 * 2
	putI16(baseOff001+5*2, 120) // win_delta = 0.120
	putI16(baseOff001+6*2, 250) // mgn_delta = 5.0 VP

	// 2. Set T1_base_reprints[0] (card #001 Base override): win_delta = -0.050, mgn_delta/20 = -0.100 (-2.0 VP).
	repBaseOff := 7200 // payload offset of T1_base_reprints
	putI16(repBaseOff+5*2, -50)
	putI16(repBaseOff+6*2, -100)

	// 3. Set T2_draft_20x25[0][0] (animals_1 on map0): win=+0.080, mgn/20=+0.150 (+3.0 VP).
	t2Off := 7200 + 288
	putI16(t2Off+0, 80)
	putI16(t2Off+2, 150)

	// 4. Set T2_pair_20x20[0][5] = 50 -> win_delta = 0.10 -> VP = 2.0.
	t2PairOff := t2Off + 2000
	payload[t2PairOff+0*20+5] = byte(int8(50))

	// 5. Set T4_tempo_curves[0][2] (2P_Mar, turns 10..14): delta_opp_1turn_vp = 4.25 (425).
	t4Off := 7200 + 288 + 2000 + 400 + 80 + 1200
	putI16(t4Off+(0*8+2)*6*2+5*2, 425)

	sum := sha256.Sum256(payload)
	copy(buf[0:8], priorsMagic[:])
	binary.LittleEndian.PutUint32(buf[8:12], PriorsFormatVer)
	binary.LittleEndian.PutUint32(buf[12:16], ModeMaskAllPhaseB)
	copy(buf[16:48], sum[:])
	copy(buf[80:128], "synthetic-priors-test")

	pr, err := ParsePriors(buf)
	if err != nil {
		t.Fatalf("ParsePriors synthetic failed: %v", err)
	}
	if !pr.Enabled() || !pr.SupportsMode(Mode2PMarineDraft) || !pr.SupportsMode(Mode2PBase|ModeBitPeaceful) {
		t.Fatalf("Phase B priors ModeMask mismatch")
	}
	if pr.SupportsMode(0) {
		t.Fatalf("1P solo (0) must never match priors ModeMask")
	}

	cpMar := pr.CardPriorFor("001", true, Mode2PMarineDraft)
	if math.Abs(float64(cpMar.WinDeltaPlayed)-0.12) > 1e-5 || math.Abs(float64(cpMar.MgnDeltaPlayed)-5.0) > 1e-4 {
		t.Fatalf("Marine #001 prior mismatch: %+v", cpMar)
	}
	cpBase := pr.CardPriorFor("001", false, Mode2PBase)
	if math.Abs(float64(cpBase.WinDeltaPlayed)+0.05) > 1e-5 || math.Abs(float64(cpBase.MgnDeltaPlayed)+2.0) > 1e-4 {
		t.Fatalf("Base reprint #001 override mismatch: %+v", cpBase)
	}
	dv := pr.DraftVal(0, 0, 2, Mode2PMarineDraft)
	wantDV := float32(20.0*0.08 + 0.20*3.0) // 1.6 + 0.6 = 2.2 VP
	if math.Abs(float64(dv-wantDV)) > 1e-4 {
		t.Fatalf("DraftVal=%v, want %v", dv, wantDV)
	}
	dp := pr.DraftPair(0, 5, Mode2PMarineDraft)
	if math.Abs(float64(dp-2.0)) > 1e-4 {
		t.Fatalf("DraftPair=%v, want 2.0", dp)
	}
	tp := pr.TempoFor(2, true, 12, Mode2PMarineDraft)
	if math.Abs(float64(tp.DeltaOppVP)-4.25) > 1e-4 {
		t.Fatalf("TempoFor DeltaOppVP=%v, want 4.25", tp.DeltaOppVP)
	}
}
