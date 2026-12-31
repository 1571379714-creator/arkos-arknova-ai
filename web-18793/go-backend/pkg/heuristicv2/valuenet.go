package heuristicv2

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
	"sync"
)

//go:embed assets/weights_22.bin
var embeddedWeights22 []byte

// Exact binary layout constants locked to A22_EXPORT_SPEC_FOR_H2.md Appendix A.1:
// 256 B header + 27,960 B payload = 28,216 B total.
const (
	ValueNetHeaderSize  = 256
	ValueNetPayloadSize = 27960
	ValueNetBinarySize  = ValueNetHeaderSize + ValueNetPayloadSize // 28,216 bytes
	ValueNetFormatVer   = uint32(1)
	rmsNormEps          = 1e-5 // Appendix A.1 exact RMSNorm epsilon

	eVariantRows = NumVariantSlots // 25
	eVariantDim  = 2
	eMapRows     = NumMaps // 25
	eMapDim      = 6
	eCardRows    = NumCardSlots // 300 (0 = unknown/mean-card slot, 1..299 = cards)
	eCardDim     = 8
)

var valueNetMagic = [8]byte{'H', '2', 'W', 'T', '0', '0', '0', '1'}

// ValueNetHeader holds parsed, integrity-verified metadata from weights_22.bin (Appendix A.1).
type ValueNetHeader struct {
	FormatVersion uint32
	ModeMask      uint32
	ScalarDim     uint32
	InputDim      uint32
	Hidden1       uint32
	Hidden2       uint32
	PayloadSHA256 [32]byte
	TeacherSHA256 [32]byte
	Provenance    string
	FileSHA256Hex string
}

// ValueNet is the pure-Go L2-resident dequantized Arkos 2.2 distilled value kernel.
// Eval uses strictly stack-allocated arrays (0 heap allocs/op).
type ValueNet struct {
	Header ValueNetHeader

	// Dequantized L2-resident flat parameter arrays (~88 KB total).
	eVariant  [eVariantRows][eVariantDim]float32
	eMap      [eMapRows][eMapDim]float32
	eHandDisp [eCardRows][eCardDim]float32
	eZooProj  [eCardRows][eCardDim]float32

	w1 [ValueNetHidden1][ValueNetInputDim]float32
	b1 [ValueNetHidden1]float32
	g1 [ValueNetHidden1]float32

	w2 [ValueNetHidden2][ValueNetHidden1]float32
	b2 [ValueNetHidden2]float32
	g2 [ValueNetHidden2]float32

	w3      [ValueNetOutputDim][ValueNetHidden2]float32
	b3      [ValueNetOutputDim]float32
	vpSkip  float32
	mgnSkip float32
}

var (
	defaultVNOnce sync.Once
	defaultVN     *ValueNet
	defaultVNErr  error
)

// DefaultValueNet returns the process-wide embedded ValueNet initialized once from assets/weights_22.bin.
func DefaultValueNet() *ValueNet {
	defaultVNOnce.Do(func() {
		defaultVN, defaultVNErr = ParseValueNet(embeddedWeights22)
		if defaultVNErr != nil {
			panic("heuristicv2: invalid embedded weights_22.bin: " + defaultVNErr.Error())
		}
	})
	return defaultVN
}

// Enabled reports whether this ValueNet has any active mode bits (false for ModeMask=0 bootstrap).
func (vn *ValueNet) Enabled() bool {
	return vn != nil && vn.Header.ModeMask != 0
}

// ModeMask returns the supported mode bitmask from the verified binary header.
func (vn *ValueNet) ModeMask() uint32 {
	if vn == nil {
		return 0
	}
	return vn.Header.ModeMask
}

// SupportsMode reports whether this ValueNet authorizes requiredBits (enforcing compound Peaceful bits).
// requiredBits=0 (1P solo) always returns false.
func (vn *ValueNet) SupportsMode(requiredBits uint32) bool {
	if vn == nil {
		return false
	}
	return ModeMaskMatches(vn.Header.ModeMask, requiredBits)
}

// ParseValueNet validates the 256-byte Appendix A.1 header, verifies the SHA256 payload digest,
// and dequantizes all Int8 tables into L2-resident float32 arrays.
func ParseValueNet(raw []byte) (*ValueNet, error) {
	if len(raw) != ValueNetBinarySize {
		return nil, fmt.Errorf("weights_22.bin size mismatch: got %d bytes, want %d", len(raw), ValueNetBinarySize)
	}
	if !bytes.Equal(raw[0:8], valueNetMagic[:]) {
		return nil, fmt.Errorf("weights_22.bin bad magic %q, want %q", raw[0:8], valueNetMagic[:])
	}

	var h ValueNetHeader
	h.FormatVersion = binary.LittleEndian.Uint32(raw[8:12])
	h.ModeMask = binary.LittleEndian.Uint32(raw[12:16])
	h.ScalarDim = binary.LittleEndian.Uint32(raw[16:20])
	h.InputDim = binary.LittleEndian.Uint32(raw[20:24])
	h.Hidden1 = binary.LittleEndian.Uint32(raw[24:28])
	h.Hidden2 = binary.LittleEndian.Uint32(raw[28:32])
	copy(h.PayloadSHA256[:], raw[32:64])
	copy(h.TeacherSHA256[:], raw[64:96])
	h.Provenance = strings.TrimRight(string(raw[96:256]), "\x00 ")

	if h.FormatVersion != ValueNetFormatVer {
		return nil, fmt.Errorf("weights_22.bin unsupported format version %d", h.FormatVersion)
	}
	if h.ScalarDim != PhiScalarDim || h.InputDim != ValueNetInputDim || h.Hidden1 != ValueNetHidden1 || h.Hidden2 != ValueNetHidden2 {
		return nil, fmt.Errorf("weights_22.bin dims mismatch: [%d,%d,%d,%d]", h.ScalarDim, h.InputDim, h.Hidden1, h.Hidden2)
	}

	payload := raw[ValueNetHeaderSize:]
	sumPayload := sha256.Sum256(payload)
	if !bytes.Equal(sumPayload[:], h.PayloadSHA256[:]) {
		return nil, fmt.Errorf("weights_22.bin payload SHA256 verification failed")
	}
	sumFile := sha256.Sum256(raw)
	h.FileSHA256Hex = hex.EncodeToString(sumFile[:])

	vn := &ValueNet{Header: h}

	// Clean disabled bootstrap state: ModeMask == 0 falls back to H2-Mech without evaluating zeros.
	if h.ModeMask == 0 {
		return vn, nil
	}

	off := 0
	// 1. E_variant[25][2]: 50 int8 + 2 float32 col scales = 58 B (file offset 256..314)
	off = dequantColTable2(payload, off, &vn.eVariant)
	// 2. E_map[25][6]: 150 int8 + 6 float32 col scales = 174 B (file offset 314..488)
	off = dequantColTable6(payload, off, &vn.eMap)
	// 3. E_hand_disp[300][8]: 2400 int8 + 8 float32 col scales = 2,432 B (file offset 488..2920)
	off = dequantColTable8(payload, off, &vn.eHandDisp)
	// 4. E_zoo_proj[300][8]: 2400 int8 + 8 float32 col scales = 2,432 B (file offset 2920..5352)
	off = dequantColTable8(payload, off, &vn.eZooProj)

	// 5. Layer1 (168->96): 16,128 int8 W1 + 96 f32 scales + 96 f32 bias + 96 f32 gamma = 17,280 B (5352..22632)
	w1Raw := payload[off : off+ValueNetHidden1*ValueNetInputDim]
	off += ValueNetHidden1 * ValueNetInputDim
	var s1 [ValueNetHidden1]float32
	off = readFloat32Slice(payload, off, s1[:])
	off = readFloat32Slice(payload, off, vn.b1[:])
	off = readFloat32Slice(payload, off, vn.g1[:])
	for o := 0; o < ValueNetHidden1; o++ {
		sc := s1[o]
		rowOff := o * ValueNetInputDim
		for i := 0; i < ValueNetInputDim; i++ {
			vn.w1[o][i] = float32(int8(w1Raw[rowOff+i])) * sc
		}
	}

	// 6. Layer2 (96->48): 4,608 int8 W2 + 48 f32 scales + 48 f32 bias + 48 f32 gamma = 5,184 B (22632..27816)
	w2Raw := payload[off : off+ValueNetHidden2*ValueNetHidden1]
	off += ValueNetHidden2 * ValueNetHidden1
	var s2 [ValueNetHidden2]float32
	off = readFloat32Slice(payload, off, s2[:])
	off = readFloat32Slice(payload, off, vn.b2[:])
	off = readFloat32Slice(payload, off, vn.g2[:])
	for o := 0; o < ValueNetHidden2; o++ {
		sc := s2[o]
		rowOff := o * ValueNetHidden1
		for i := 0; i < ValueNetHidden1; i++ {
			vn.w2[o][i] = float32(int8(w2Raw[rowOff+i])) * sc
		}
	}

	// 7. DualHead (48->2) + vp_skip_w + mgn_skip_w = 400 B (27816..28216)
	off = readFloat32Slice(payload, off, vn.w3[0][:])
	off = readFloat32Slice(payload, off, vn.w3[1][:])
	off = readFloat32Slice(payload, off, vn.b3[:])
	vn.vpSkip = math.Float32frombits(binary.LittleEndian.Uint32(payload[off : off+4]))
	off += 4
	vn.mgnSkip = math.Float32frombits(binary.LittleEndian.Uint32(payload[off : off+4]))
	off += 4

	if off != ValueNetPayloadSize {
		return nil, fmt.Errorf("weights_22.bin internal cursor mismatch: %d != %d", off, ValueNetPayloadSize)
	}
	return vn, nil
}

// Eval evaluates in using strictly stack-allocated buffers (0 heap allocs/op),
// matching A22_EXPORT_SPEC_FOR_H2.md Appendix A.1 forward equations bit-for-bit:
//   - v_win  = (W_head[0] · h2 + b_head[0]) + max(0, vp_skip_w) * tanh(vp_lead / 20.0)
//   - v_mgn  = 20.0 * (W_head[1] · h2 + b_head[1]) + mgn_skip_w * vp_lead
//   - V_kernel = 20.0 * v_win + 0.20 * v_mgn
//
// When ModeMask == 0 (disabled bootstrap), cleanly returns (0, 0, 0).
func (vn *ValueNet) Eval(in *PhiV2Input) (win, margin, vKernel float32) {
	if vn == nil || vn.Header.ModeMask == 0 || in == nil {
		return 0, 0, 0
	}

	var x [ValueNetInputDim]float32
	// [0..120): deterministic continuous scalars
	copy(x[0:PhiScalarDim], in.Scalars[:])

	// [120..130): E_variant[5 * 2]
	for a := 0; a < NumActions; a++ {
		v := in.VariantIDs[a]
		if v > 4 {
			v = 0
		}
		row := &vn.eVariant[a*5+int(v)]
		x[120+a*2] = row[0]
		x[120+a*2+1] = row[1]
	}

	// [130..136): E_map[6]
	mid := int(in.MapID)
	if mid >= NumMaps {
		mid = 0
	}
	copy(x[130:136], vn.eMap[mid][:])

	// [136..144): Set A hand_cids pooled * 0.25 (cid=0 -> E_unknown_draw)
	for i := 0; i < MaxHandSlots; i++ {
		cid := in.HandCIDs[i]
		if cid == CardIDPad {
			continue
		}
		if cid >= NumCardSlots {
			cid = CardIDUnknown
		}
		row := &vn.eHandDisp[cid]
		x[136] += row[0]
		x[137] += row[1]
		x[138] += row[2]
		x[139] += row[3]
		x[140] += row[4]
		x[141] += row[5]
		x[142] += row[6]
		x[143] += row[7]
	}
	for d := 136; d < 144; d++ {
		x[d] *= 0.25
	}

	// [144..152): Set C disp_cids weighted by disp_weights * 0.25
	for i := 0; i < MaxDisplaySlots; i++ {
		cid := in.DispCIDs[i]
		if cid == CardIDPad {
			continue
		}
		w := in.DispWeights[i]
		if w == 0 {
			continue
		}
		if cid >= NumCardSlots {
			cid = CardIDUnknown
		}
		row := &vn.eHandDisp[cid]
		x[144] += w * row[0]
		x[145] += w * row[1]
		x[146] += w * row[2]
		x[147] += w * row[3]
		x[148] += w * row[4]
		x[149] += w * row[5]
		x[150] += w * row[6]
		x[151] += w * row[7]
	}
	for d := 144; d < 152; d++ {
		x[d] *= 0.25
	}

	// [152..160): Set B zoo_cids pooled * 0.125
	for i := 0; i < MaxZooSlots; i++ {
		cid := in.ZooCIDs[i]
		if cid == CardIDPad {
			continue
		}
		if cid >= NumCardSlots {
			cid = CardIDUnknown
		}
		row := &vn.eZooProj[cid]
		x[152] += row[0]
		x[153] += row[1]
		x[154] += row[2]
		x[155] += row[3]
		x[156] += row[4]
		x[157] += row[5]
		x[158] += row[6]
		x[159] += row[7]
	}
	for d := 152; d < 160; d++ {
		x[d] *= 0.125
	}

	// [160..168): Set D proj_obj_cids weighted by proj_obj_weights * 0.25
	for i := 0; i < MaxProjObjSlots; i++ {
		cid := in.ProjObjCIDs[i]
		if cid == CardIDPad {
			continue
		}
		w := in.ProjObjWeights[i]
		if w == 0 {
			continue
		}
		if cid >= NumCardSlots {
			cid = CardIDUnknown
		}
		row := &vn.eZooProj[cid]
		x[160] += w * row[0]
		x[161] += w * row[1]
		x[162] += w * row[2]
		x[163] += w * row[3]
		x[164] += w * row[4]
		x[165] += w * row[5]
		x[166] += w * row[6]
		x[167] += w * row[7]
	}
	for d := 160; d < 168; d++ {
		x[d] *= 0.25
	}

	// Layer 1: Linear(168->96) + RMSNorm(96, eps=1e-5) + HardSwish
	// 168 = 42 * 4: 4-way unrolled independent accumulators break FMA dependency chains.
	var h1 [ValueNetHidden1]float32
	var sq1 float32
	for o := 0; o < ValueNetHidden1; o++ {
		wRow := &vn.w1[o]
		a0, a1, a2, a3 := vn.b1[o], float32(0), float32(0), float32(0)
		for i := 0; i < ValueNetInputDim; i += 4 {
			a0 += wRow[i] * x[i]
			a1 += wRow[i+1] * x[i+1]
			a2 += wRow[i+2] * x[i+2]
			a3 += wRow[i+3] * x[i+3]
		}
		acc := (a0 + a1) + (a2 + a3)
		h1[o] = acc
		sq1 += acc * acc
	}
	inv1 := float32(1.0 / math.Sqrt(float64(sq1)*(1.0/float64(ValueNetHidden1))+rmsNormEps))
	for o := 0; o < ValueNetHidden1; o++ {
		h1[o] = hardSwish(h1[o] * inv1 * vn.g1[o])
	}

	// Layer 2: Linear(96->48) + RMSNorm(48, eps=1e-5) + HardSwish
	// 96 = 24 * 4: 4-way unrolled accumulators.
	var h2 [ValueNetHidden2]float32
	var sq2 float32
	for o := 0; o < ValueNetHidden2; o++ {
		wRow := &vn.w2[o]
		a0, a1, a2, a3 := vn.b2[o], float32(0), float32(0), float32(0)
		for i := 0; i < ValueNetHidden1; i += 4 {
			a0 += wRow[i] * h1[i]
			a1 += wRow[i+1] * h1[i+1]
			a2 += wRow[i+2] * h1[i+2]
			a3 += wRow[i+3] * h1[i+3]
		}
		acc := (a0 + a1) + (a2 + a3)
		h2[o] = acc
		sq2 += acc * acc
	}
	inv2 := float32(1.0 / math.Sqrt(float64(sq2)*(1.0/float64(ValueNetHidden2))+rmsNormEps))
	for o := 0; o < ValueNetHidden2; o++ {
		h2[o] = hardSwish(h2[o] * inv2 * vn.g2[o])
	}

	// DualHead(48->2) + vp_skip_w / mgn_skip_w anchors (Appendix A.1)
	rawWin := vn.b3[0]
	rawMgnScaled := vn.b3[1]
	w30 := &vn.w3[0]
	w31 := &vn.w3[1]
	for i := 0; i < ValueNetHidden2; i += 4 {
		v0, v1, v2, v3 := h2[i], h2[i+1], h2[i+2], h2[i+3]
		rawWin += (w30[i]*v0 + w30[i+1]*v1) + (w30[i+2]*v2 + w30[i+3]*v3)
		rawMgnScaled += (w31[i]*v0 + w31[i+1]*v1) + (w31[i+2]*v2 + w31[i+3]*v3)
	}

	vpLead := in.Scalars[PhiIdxOppPriVPDiff] * 50.0
	vpSkipPos := vn.vpSkip
	if vpSkipPos < 0 {
		vpSkipPos = 0
	}
	win = rawWin + vpSkipPos*float32(math.Tanh(float64(vpLead*0.05)))
	margin = 20.0*rawMgnScaled + vn.mgnSkip*vpLead
	vKernel = DefaultWinScaleVP*win + DefaultLambdaMargin*margin
	return win, margin, vKernel
}

// EvalDetailed evaluates in with ModeMask check and packs an EvalResult.
func (vn *ValueNet) EvalDetailed(in *PhiV2Input, requiredModeBits uint32, rHex, rSel float32) EvalResult {
	res := EvalResult{
		RHex:    clampF32(rHex, -MaxRHexVP, MaxRHexVP),
		RSel:    clampF32(rSel, 0, MaxRSelVP),
		ModeBit: requiredModeBits,
	}
	if !vn.SupportsMode(requiredModeBits) {
		return res
	}
	win, mgn, vk := vn.Eval(in)
	res.Win = win
	res.Margin = mgn
	res.VKernel = vk
	res.Total = float64(vk + res.RHex + res.RSel)
	res.WinPct = float64(clampF32((win+1.0)*50.0, 0, 100))
	res.UsedValueNet = true
	return res
}

// BuildBootstrapWeightsBinary builds a valid 28,216-byte ModeMask=0 bootstrap weights_22.bin
// conforming to A22_EXPORT_SPEC_FOR_H2.md Appendix A.1.
func BuildBootstrapWeightsBinary(provenance string) []byte {
	buf := make([]byte, ValueNetBinarySize)
	payload := buf[ValueNetHeaderSize:]
	sum := sha256.Sum256(payload)
	writeValueNetHeader(buf[:ValueNetHeaderSize], ValueNetHeader{
		FormatVersion: ValueNetFormatVer,
		ModeMask:      ModeMaskBootstrap,
		ScalarDim:     PhiScalarDim,
		InputDim:      ValueNetInputDim,
		Hidden1:       ValueNetHidden1,
		Hidden2:       ValueNetHidden2,
		PayloadSHA256: sum,
		Provenance:    provenance,
	})
	return buf
}

func writeValueNetHeader(dst []byte, h ValueNetHeader) {
	copy(dst[0:8], valueNetMagic[:])
	binary.LittleEndian.PutUint32(dst[8:12], h.FormatVersion)
	binary.LittleEndian.PutUint32(dst[12:16], h.ModeMask)
	binary.LittleEndian.PutUint32(dst[16:20], h.ScalarDim)
	binary.LittleEndian.PutUint32(dst[20:24], h.InputDim)
	binary.LittleEndian.PutUint32(dst[24:28], h.Hidden1)
	binary.LittleEndian.PutUint32(dst[28:32], h.Hidden2)
	copy(dst[32:64], h.PayloadSHA256[:])
	copy(dst[64:96], h.TeacherSHA256[:])
	if len(h.Provenance) > 160 {
		copy(dst[96:256], h.Provenance[:160])
	} else {
		copy(dst[96:256], h.Provenance)
	}
}

func dequantColTable2(payload []byte, off int, dst *[eVariantRows][eVariantDim]float32) int {
	qLen := eVariantRows * eVariantDim
	q := payload[off : off+qLen]
	off += qLen
	var sc [eVariantDim]float32
	off = readFloat32Slice(payload, off, sc[:])
	for r := 0; r < eVariantRows; r++ {
		base := r * eVariantDim
		for c := 0; c < eVariantDim; c++ {
			dst[r][c] = float32(int8(q[base+c])) * sc[c]
		}
	}
	return off
}

func dequantColTable6(payload []byte, off int, dst *[eMapRows][eMapDim]float32) int {
	qLen := eMapRows * eMapDim
	q := payload[off : off+qLen]
	off += qLen
	var sc [eMapDim]float32
	off = readFloat32Slice(payload, off, sc[:])
	for r := 0; r < eMapRows; r++ {
		base := r * eMapDim
		for c := 0; c < eMapDim; c++ {
			dst[r][c] = float32(int8(q[base+c])) * sc[c]
		}
	}
	return off
}

func dequantColTable8(payload []byte, off int, dst *[eCardRows][eCardDim]float32) int {
	qLen := eCardRows * eCardDim
	q := payload[off : off+qLen]
	off += qLen
	var sc [eCardDim]float32
	off = readFloat32Slice(payload, off, sc[:])
	for r := 0; r < eCardRows; r++ {
		base := r * eCardDim
		for c := 0; c < eCardDim; c++ {
			dst[r][c] = float32(int8(q[base+c])) * sc[c]
		}
	}
	return off
}

func readFloat32Slice(src []byte, off int, dst []float32) int {
	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[off : off+4]))
		off += 4
	}
	return off
}

func hardSwish(z float32) float32 {
	t := z + 3.0
	if t <= 0 {
		return 0
	}
	if t >= 6.0 {
		return z
	}
	return z * t * (1.0 / 6.0)
}

func clampF32(v, lo, hi float32) float32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
