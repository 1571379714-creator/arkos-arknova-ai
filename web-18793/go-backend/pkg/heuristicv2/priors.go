package heuristicv2

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"strings"
	"sync"
)

//go:embed assets/priors_22.bin
var embeddedPriors22 []byte

// Exact binary layout constants locked to A22_EXPORT_SPEC_FOR_H2.md Appendix A.2:
// 128 B header + 12,060 B payload (7200 + 288 + 2000 + 400 + 80 + 1200 + 576 + 316) = 12,188 B.
const (
	PriorsHeaderSize   = 128
	PriorsReservedSize = 316
	PriorsPayloadSize  = 7200 + 288 + 2000 + 400 + 80 + 1200 + 576 + PriorsReservedSize // 12,060 B
	PriorsBinarySize   = PriorsHeaderSize + PriorsPayloadSize                           // 12,188 B
	PriorsFormatVer    = uint32(1)

	NumTempoModes   = 6 // [2P_Mar, 2P_Base, 3P_Mar, 3P_Base, 4P_Mar, 4P_Base]
	NumTempoBuckets = 8 // Turn edges: [0..4, 5..9, 10..14, 15..19, 20..24, 25..29, 30..35, 36+]
)

var priorsMagic = [8]byte{'H', '2', 'P', 'R', '0', '0', '0', '1'}

// PriorsHeader holds integrity-verified metadata from priors_22.bin (Appendix A.2).
type PriorsHeader struct {
	FormatVersion uint32
	ModeMask      uint32
	PayloadSHA256 [32]byte
	TeacherSHA256 [32]byte
	Provenance    string
	FileSHA256Hex string
}

// CardPrior holds T1 Arkos 2.2 empirical statistics for a canonical card (1..299, 0=mean).
type CardPrior struct {
	KeepRate       float32 // [0..1]
	KeepVobsDelta  float32 // V_obs win/value delta when kept at setup
	PlayRateEarly  float32 // [0..1]
	PlayRateMid    float32 // [0..1]
	PlayRateLate   float32 // [0..1]
	WinDeltaPlayed float32 // [-1..+1]
	MgnDeltaPlayed float32 // VP units (unscaled from mgn_delta/20)
	MeanPlayTurn   float32 // Turns (unscaled from mean_play_turn/40)
	SnapRate       float32 // [0..1]
	BaseWinDelta   float32 // Base ruleset win delta
	MPWinDelta     float32 // 3P/4P win delta
	MPMgnDelta     float32 // 3P/4P VP margin delta (unscaled from /20)
}

// DraftEntry holds T2 action variant empirical win & margin deltas.
type DraftEntry struct {
	WinDelta float32
	MgnDelta float32 // VP units (unscaled from /20)
}

// MapPrior holds T3 Arkos 2.2 empirical upgrade/tempo statistics for a map (0..24).
type MapPrior struct {
	FirstUpgProb     [NumActions]float32
	SecondUpgProb    [NumActions]float32
	MedianUpgTurns   [3]float32 // Unscaled turns (*40)
	WorkerTurns      [2]float32 // Unscaled turns (*40)
	FullCoverRate    float32
	Turns2P          float32
	Turns3P          float32
	Turns4P          float32
	WinVP2P          float32
	WinVP3P          float32
	WinVP4P          float32
	Breaks2P         float32
	BreaksMP         float32
}

// TempoPrior holds T4 Arkos 2.2 tempo, resource shadow values, and Layer-2 zero-sum drift curves.
type TempoPrior struct {
	DVMoney      float32 // dV_mgn per money
	DVIncome     float32 // dV_mgn per break income
	DVX          float32 // dV_mgn per X token
	EstRemBreaks float32
	EstRemTurns  float32
	DeltaOppVP   float32 // Layer-2 1-turn frozen-opponent drift correction (VP)
}

// Priors holds the parsed T1-T4 Arkos 2.2 empirical prior tables (Appendix A.2).
// When ModeMask == 0 (bootstrap), lookup helpers return neutral/principled defaults.
type Priors struct {
	Header PriorsHeader

	// T1: 300 cards (0=mean, 1..299=cards) + 18 Base reprint overrides (first 8 fields).
	Cards        [NumCardSlots]CardPrior
	BaseReprints [NumBaseReprints][8]float32

	// T2: Action Draft matrices.
	DraftMapVal  [NumActionVariants][NumMaps]DraftEntry
	DraftPairSyn [NumActionVariants][NumActionVariants]float32 // R3 win_delta synergy
	DraftMPDelta [NumActionVariants]DraftEntry

	// T3: 25 maps.
	Maps [NumMaps]MapPrior

	// T4: [6 modes][8 turn buckets].
	Tempo [NumTempoModes][NumTempoBuckets]TempoPrior
}

var (
	defaultPriorsOnce sync.Once
	defaultPriors     *Priors
	defaultPriorsErr  error
)

// DefaultPriors returns the process-wide embedded Priors parsed once from assets/priors_22.bin.
func DefaultPriors() *Priors {
	defaultPriorsOnce.Do(func() {
		defaultPriors, defaultPriorsErr = ParsePriors(embeddedPriors22)
		if defaultPriorsErr != nil {
			panic("heuristicv2: invalid embedded priors_22.bin: " + defaultPriorsErr.Error())
		}
	})
	return defaultPriors
}

// Enabled reports whether empirical 2.2 priors are populated (false for ModeMask=0 bootstrap).
func (pr *Priors) Enabled() bool {
	return pr != nil && pr.Header.ModeMask != 0
}

// SupportsMode reports whether priors cover requiredModeBits (enforcing compound Peaceful bits).
func (pr *Priors) SupportsMode(requiredModeBits uint32) bool {
	if pr == nil {
		return false
	}
	return ModeMaskMatches(pr.Header.ModeMask, requiredModeBits)
}

// CardPriorFor returns T1 empirical stats for a card ID (applying Base reprint overrides when !isMarine).
// Returns zero CardPrior when priors are disabled or do not cover requiredModeBits.
func (pr *Priors) CardPriorFor(cardID string, isMarine bool, requiredModeBits uint32) CardPrior {
	if !pr.SupportsMode(requiredModeBits) {
		return CardPrior{}
	}
	cid := CanonicalCardID(cardID)
	cp := pr.Cards[cid]
	if !isMarine {
		if rIdx := BaseReprintIndex(cardID); rIdx >= 0 {
			ov := pr.BaseReprints[rIdx]
			cp.KeepRate = ov[0]
			cp.KeepVobsDelta = ov[1]
			cp.PlayRateEarly = ov[2]
			cp.PlayRateMid = ov[3]
			cp.PlayRateLate = ov[4]
			cp.WinDeltaPlayed = ov[5]
			cp.MgnDeltaPlayed = ov[6] * 20.0
			cp.MeanPlayTurn = ov[7] * 40.0
		}
	}
	return cp
}

// DraftVal returns T2 combined VP-equivalent value for (variantIdx20, mapIdx, nPlayers).
// Returns 0 when priors are disabled for requiredModeBits.
func (pr *Priors) DraftVal(variantIdx20 uint8, mapIdx uint8, nPlayers int, requiredModeBits uint32) float32 {
	if !pr.SupportsMode(requiredModeBits) || int(variantIdx20) >= NumActionVariants || int(mapIdx) >= NumMaps {
		return 0
	}
	e := pr.DraftMapVal[variantIdx20][mapIdx]
	val := DefaultWinScaleVP*e.WinDelta + DefaultLambdaMargin*e.MgnDelta
	if nPlayers >= 3 {
		alpha := float32(0.5)
		if nPlayers >= 4 {
			alpha = 1.0
		}
		mp := pr.DraftMPDelta[variantIdx20]
		val += alpha * (DefaultWinScaleVP*mp.WinDelta + DefaultLambdaMargin*mp.MgnDelta)
	}
	return val
}

// DraftPair returns T2 pairwise R3 synergy in VP-equivalent units for two action variants (0..19).
func (pr *Priors) DraftPair(v1, v2 uint8, requiredModeBits uint32) float32 {
	if !pr.SupportsMode(requiredModeBits) || int(v1) >= NumActionVariants || int(v2) >= NumActionVariants {
		return 0
	}
	return DefaultWinScaleVP * pr.DraftPairSyn[v1][v2]
}

// MapPriorFor returns T3 empirical map statistics for mapIdx (0..24).
func (pr *Priors) MapPriorFor(mapIdx uint8, requiredModeBits uint32) (MapPrior, bool) {
	if !pr.SupportsMode(requiredModeBits) || int(mapIdx) >= NumMaps {
		return MapPrior{}, false
	}
	return pr.Maps[mapIdx], true
}

// TurnBucketFor maps turnsTaken to T4 bucket index 0..7 ([0..4,5..9,10..14,15..19,20..24,25..29,30..35,36+]).
func TurnBucketFor(turnsTaken int) int {
	switch {
	case turnsTaken < 5:
		return 0
	case turnsTaken < 10:
		return 1
	case turnsTaken < 15:
		return 2
	case turnsTaken < 20:
		return 3
	case turnsTaken < 25:
		return 4
	case turnsTaken < 30:
		return 5
	case turnsTaken < 36:
		return 6
	default:
		return 7
	}
}

// TempoFor returns T4 tempo/break/drift statistics for (nPlayers, isMarine, turnsTaken).
// When priors are disabled for requiredModeBits, returns principled analytical fallback values
// (strictly zero legacy 1.8/1.9/2.0-v3 weights).
func (pr *Priors) TempoFor(nPlayers int, isMarine bool, turnsTaken int, requiredModeBits uint32) TempoPrior {
	bucket := TurnBucketFor(turnsTaken)
	modeIdx := 0
	switch {
	case nPlayers <= 2 && isMarine:
		modeIdx = 0
	case nPlayers <= 2 && !isMarine:
		modeIdx = 1
	case nPlayers == 3 && isMarine:
		modeIdx = 2
	case nPlayers == 3 && !isMarine:
		modeIdx = 3
	case nPlayers >= 4 && isMarine:
		modeIdx = 4
	default:
		modeIdx = 5
	}
	if pr.SupportsMode(requiredModeBits) {
		return pr.Tempo[modeIdx][bucket]
	}
	// Principled analytical fallback when ModeMask=0 / H2-Mech mode.
	baseTurns := float32(30.0)
	if nPlayers == 3 {
		baseTurns = 26.0
	} else if nPlayers >= 4 {
		baseTurns = 24.0
	}
	remTurns := baseTurns - float32(turnsTaken)
	if remTurns < 1.0 {
		remTurns = 1.0
	}
	frac := clampF32(float32(turnsTaken)/baseTurns, 0, 1)
	remBreaks := remTurns / 6.0
	deltaOpp := 3.0 + 2.5*frac
	return TempoPrior{
		DVMoney:      0.40 * (1.0 - 0.5*frac),
		DVIncome:     remBreaks * 0.35,
		DVX:          1.25,
		EstRemBreaks: remBreaks,
		EstRemTurns:  remTurns,
		DeltaOppVP:   deltaOpp,
	}
}

// SelBonus returns the bounded order-statistic selection residual R_sel in [0, 1.2] VP
// for drawing k and keeping m (k > m). Strictly 0 whenever k <= m.
func (pr *Priors) SelBonus(k, m int) float32 {
	if k <= m || m <= 0 {
		return 0
	}
	extra := float32(k - m)
	val := 0.35 * extra / (1.0 + 0.25*extra)
	return clampF32(val, 0, MaxRSelVP)
}

// ParsePriors validates and parses priors_22.bin conforming to Appendix A.2 (12,188 B).
func ParsePriors(raw []byte) (*Priors, error) {
	if len(raw) != PriorsBinarySize {
		return nil, fmt.Errorf("priors_22.bin size mismatch: got %d bytes, want %d", len(raw), PriorsBinarySize)
	}
	if !bytes.Equal(raw[0:8], priorsMagic[:]) {
		return nil, fmt.Errorf("priors_22.bin bad magic %q, want %q", raw[0:8], priorsMagic[:])
	}

	var h PriorsHeader
	h.FormatVersion = binary.LittleEndian.Uint32(raw[8:12])
	h.ModeMask = binary.LittleEndian.Uint32(raw[12:16])
	copy(h.PayloadSHA256[:], raw[16:48])
	copy(h.TeacherSHA256[:], raw[48:80])
	h.Provenance = strings.TrimRight(string(raw[80:128]), "\x00 ")

	if h.FormatVersion != PriorsFormatVer {
		return nil, fmt.Errorf("priors_22.bin unsupported format version %d", h.FormatVersion)
	}

	payload := raw[PriorsHeaderSize:]
	sumPayload := sha256.Sum256(payload)
	if !bytes.Equal(sumPayload[:], h.PayloadSHA256[:]) {
		return nil, fmt.Errorf("priors_22.bin payload SHA256 verification failed")
	}
	sumFile := sha256.Sum256(raw)
	h.FileSHA256Hex = hex.EncodeToString(sumFile[:])

	pr := &Priors{Header: h}
	if h.ModeMask == 0 {
		return pr, nil
	}

	off := 0
	readI16 := func() int16 {
		v := int16(binary.LittleEndian.Uint16(payload[off : off+2]))
		off += 2
		return v
	}

	// 1. T1_cards: int16[300][12] scaled x1000 (7,200 B; file offset 128..7328)
	for i := 0; i < NumCardSlots; i++ {
		pr.Cards[i] = CardPrior{
			KeepRate:       float32(readI16()) * 1e-3,
			KeepVobsDelta:  float32(readI16()) * 1e-3,
			PlayRateEarly:  float32(readI16()) * 1e-3,
			PlayRateMid:    float32(readI16()) * 1e-3,
			PlayRateLate:   float32(readI16()) * 1e-3,
			WinDeltaPlayed: float32(readI16()) * 1e-3,
			MgnDeltaPlayed: float32(readI16()) * 20e-3, // unscale /20 -> VP
			MeanPlayTurn:   float32(readI16()) * 40e-3, // unscale /40 -> turns
			SnapRate:       float32(readI16()) * 1e-3,
			BaseWinDelta:   float32(readI16()) * 1e-3,
			MPWinDelta:     float32(readI16()) * 1e-3,
			MPMgnDelta:     float32(readI16()) * 20e-3, // unscale /20 -> VP
		}
	}

	// 2. T1_base_reprints: int16[18][8] scaled x1000 (288 B; file offset 7328..7616)
	for i := 0; i < NumBaseReprints; i++ {
		for c := 0; c < 8; c++ {
			pr.BaseReprints[i][c] = float32(readI16()) * 1e-3
		}
	}

	// 3. T2_draft_20x25: int16[20][25][2] scaled x1000 (2,000 B; file offset 7616..9616)
	for v := 0; v < NumActionVariants; v++ {
		for m := 0; m < NumMaps; m++ {
			pr.DraftMapVal[v][m] = DraftEntry{
				WinDelta: float32(readI16()) * 1e-3,
				MgnDelta: float32(readI16()) * 20e-3,
			}
		}
	}

	// 4. T2_pair_20x20: int8[20][20] scaled x500 (400 B; file offset 9616..10016)
	for v1 := 0; v1 < NumActionVariants; v1++ {
		for v2 := 0; v2 < NumActionVariants; v2++ {
			pr.DraftPairSyn[v1][v2] = float32(int8(payload[off])) * (1.0 / 500.0)
			off++
		}
	}

	// 5. T2_mp_delta: int16[20][2] scaled x1000 (80 B; file offset 10016..10096)
	for v := 0; v < NumActionVariants; v++ {
		pr.DraftMPDelta[v] = DraftEntry{
			WinDelta: float32(readI16()) * 1e-3,
			MgnDelta: float32(readI16()) * 20e-3,
		}
	}

	// 6. T3_maps_25: int16[25][24] scaled x1000 (1,200 B; file offset 10096..11296)
	for m := 0; m < NumMaps; m++ {
		var mp MapPrior
		for a := 0; a < NumActions; a++ {
			mp.FirstUpgProb[a] = float32(readI16()) * 1e-3
		}
		for a := 0; a < NumActions; a++ {
			mp.SecondUpgProb[a] = float32(readI16()) * 1e-3
		}
		for k := 0; k < 3; k++ {
			mp.MedianUpgTurns[k] = float32(readI16()) * 40e-3
		}
		for k := 0; k < 2; k++ {
			mp.WorkerTurns[k] = float32(readI16()) * 40e-3
		}
		mp.FullCoverRate = float32(readI16()) * 1e-3
		mp.Turns2P = float32(readI16()) * 40e-3
		mp.Turns3P = float32(readI16()) * 40e-3
		mp.Turns4P = float32(readI16()) * 40e-3
		mp.WinVP2P = float32(readI16()) * 50e-3
		mp.WinVP3P = float32(readI16()) * 50e-3
		mp.WinVP4P = float32(readI16()) * 50e-3
		mp.Breaks2P = float32(readI16()) * 10e-3
		mp.BreaksMP = float32(readI16()) * 10e-3
		pr.Maps[m] = mp
	}

	// 7. T4_tempo_curves: int16[6][8][6] scaled x100 (576 B; file offset 11296..11872)
	for mode := 0; mode < NumTempoModes; mode++ {
		for b := 0; b < NumTempoBuckets; b++ {
			pr.Tempo[mode][b] = TempoPrior{
				DVMoney:      float32(readI16()) * 1e-2,
				DVIncome:     float32(readI16()) * 1e-2,
				DVX:          float32(readI16()) * 1e-2,
				EstRemBreaks: float32(readI16()) * 1e-2,
				EstRemTurns:  float32(readI16()) * 1e-2,
				DeltaOppVP:   float32(readI16()) * 1e-2,
			}
		}
	}

	// 8. Reserved: 316 bytes (file offset 11872..12188)
	off += PriorsReservedSize

	if off != PriorsPayloadSize {
		return nil, fmt.Errorf("priors_22.bin internal cursor mismatch: %d != %d", off, PriorsPayloadSize)
	}
	return pr, nil
}

// BuildBootstrapPriorsBinary builds a valid 12,188-byte ModeMask=0 bootstrap priors_22.bin
// conforming to A22_EXPORT_SPEC_FOR_H2.md Appendix A.2.
func BuildBootstrapPriorsBinary(provenance string) []byte {
	buf := make([]byte, PriorsBinarySize)
	payload := buf[PriorsHeaderSize:]
	sum := sha256.Sum256(payload)
	copy(buf[0:8], priorsMagic[:])
	binary.LittleEndian.PutUint32(buf[8:12], PriorsFormatVer)
	binary.LittleEndian.PutUint32(buf[12:16], ModeMaskBootstrap)
	copy(buf[16:48], sum[:])
	if len(provenance) > 48 {
		copy(buf[80:128], provenance[:48])
	} else {
		copy(buf[80:128], provenance)
	}
	return buf
}
