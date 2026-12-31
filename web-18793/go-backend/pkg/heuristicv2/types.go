// Package heuristicv2 implements the Arkos-H2 pure-Go strategy engine:
// canonical Arkos 2.2 encoding, zero-allocation Int8 distilled value kernel,
// uint64 bitmask map packing, and deterministic two-layer tactical beam search.
package heuristicv2

import (
	"context"

	"arknova.training/internal/game"
)

// Core engine dimensions and invariant constants aligned with A22_EXPORT_SPEC_FOR_H2.md.
const (
	Version = "arkos-h2-v1"

	NumCards          = 299 // Valid canonical card IDs: 1..299 (0 = unknown/mean-card slot)
	NumCardSlots      = 300 // Embedding table rows: 0..299
	NumBaseReprints   = 18  // Base -> Marine reprinted cards with distinct Base rules
	CardIDUnknown     = uint16(0)
	CardIDPad         = uint16(65535)
	NumMaps           = 25 // Canonical Rust MapId::ALL_25 indices: 0..24
	NumMapFamilies    = 17 // 17 mechanic families
	NumActions        = 5  // [animals, build, cards, association, sponsors]
	NumActionVariants = 20 // 5 actions * 4 Marine variants (1..4)
	NumVariantSlots   = 25 // 5 actions * 5 faces (0=base, 1..4=Marine)

	PhiScalarDim      = 120
	ValueNetInputDim  = 168 // 120 scalars + 10 variant + 6 map + 16 hand/disp + 16 zoo/proj
	ValueNetHidden1   = 96
	ValueNetHidden2   = 48
	ValueNetOutputDim = 2

	MaxHandSlots    = 12
	MaxZooSlots     = 32
	MaxDisplaySlots = 6
	MaxProjObjSlots = 10

	// PhiV2 scalar anchor indices used by H2ValueNet skip connections.
	PhiIdxOppPriVPDiff = 95 // (me.VP - bestOpp.VP) / 50.0, clamped to [-4, +4]

	// Canonical leaf scaling and strictly bounded orthogonal micro-residuals (VP units).
	DefaultWinScaleVP   = float32(20.0)
	DefaultLambdaMargin = float32(0.20)
	MaxRHexVP           = float32(2.5)
	MaxRSelVP           = float32(1.2)

	// Cooperative yield cadence for single-threaded js/wasm execution.
	YieldApplyInterval = 64
)

// Canonical action indices matching Rust ActionKind::ALL order.
const (
	ActionAnimals     uint8 = 0
	ActionBuild       uint8 = 1
	ActionCards       uint8 = 2
	ActionAssociation uint8 = 3
	ActionSponsors    uint8 = 4
)

// FrameType distinguishes the three Tower-Property evaluation regimes in PhiV2.
const (
	FramePostAction uint8 = 0 // is_active_turn=0, is_setup_keep=0 (closed post-action leaf)
	FrameSetupKeep  uint8 = 1 // is_active_turn=1, is_setup_keep=1 (symmetrized setup proxy)
	FrameActiveTurn uint8 = 2 // is_active_turn=1, is_setup_keep=0 (active turn / unknownBoundary)
)

// ModeMask bitflags locked to A22_EXPORT_SPEC_FOR_H2.md Appendix A.1.
// Peaceful games require BOTH their base mode bit AND ModeBitPeaceful (0x100) so
// Phase A (ModeMask=0x001) cleanly gates out Peaceful games to H2-Mech.
// 1P solo mode yields 0 and never matches any ModeMask bit.
const (
	Mode2PMarineDraft   uint32 = 1 << 0 // 0x001: 2P Marine + Action Draft [Phase A target]
	Mode2PMarineNoDraft uint32 = 1 << 1 // 0x002: 2P Marine + Base Actions
	Mode2PBase          uint32 = 1 << 2 // 0x004: 2P Base Game
	Mode3PMarineDraft   uint32 = 1 << 3 // 0x008: 3P Marine + Action Draft
	Mode3PMarineNoDraft uint32 = 1 << 4 // 0x010: 3P Marine + Base Actions
	Mode3PBase          uint32 = 1 << 5 // 0x020: 3P Base Game
	Mode4PMarineDraft   uint32 = 1 << 6 // 0x040: 4P Marine + Action Draft
	Mode4PBaseOrNoDraft uint32 = 1 << 7 // 0x080: 4P Base or 4P Marine NoDraft
	ModeBitPeaceful     uint32 = 1 << 8 // 0x100: Peaceful modifier (combined with base mode bit)

	ModeMaskBootstrap uint32 = 0x000 // Disabled -> H2-Mech everywhere
	ModeMaskPhaseA    uint32 = 0x001 // 1.80B: 2P Marine+Draft Standard ONLY
	ModeMaskAllPhaseB uint32 = 0x1FF // 2.2 Universal: all 2P-4P Standard & Peaceful modes
)

// Preset identifies one of the four user-selectable AI presets.
type Preset string

const (
	PresetLegacyFull Preset = "legacy-full"
	PresetH2Fast     Preset = "h2-fast"
	PresetH2Balanced Preset = "h2-balanced"
	PresetH2Strong   Preset = "h2-strong"
)

// PresetConfig defines deterministic search budgets and UI metadata for a preset.
type PresetConfig struct {
	ID                Preset  `json:"id"`
	NameZh            string  `json:"nameZh"`
	NameEn            string  `json:"nameEn"`
	DescriptionZh     string  `json:"descriptionZh"`
	DescriptionEn     string  `json:"descriptionEn"`
	ApplyBudget       int     `json:"applyBudget"`
	K1                int     `json:"k1"`
	K2                int     `json:"k2"`
	B2                int     `json:"b2"`
	NestedBeam        int     `json:"nestedBeam"`
	MaxDepth          int     `json:"maxDepth"`
	Beta              float64 `json:"beta"`
	EndgameBeam       int     `json:"endgameBeam"`
	UseLayer2         bool    `json:"useLayer2"`
	ResAlpha          float64 `json:"resAlpha,omitempty"`          // bounded 2.2 residual weight alpha in [0, 1]
	ResClampVP        float64 `json:"resClampVP,omitempty"`        // symmetric clamp C in VP ([-C, +C])
	ResScale          float64 `json:"resScale,omitempty"`          // scale s aligning ValueNet v_mgn to H2-Mech VP units (default 1.0)
	UseOppThreatProbe bool    `json:"useOppThreatProbe,omitempty"` // public zero-leak opponent threat & contest probe
	EndgameRaceBeam   int     `json:"endgameRaceBeam,omitempty"`   // dedicated 2-turn Endgame Race Beam width when MinGapToEnd <= 16
	UseLayer3         bool    `json:"useLayer3,omitempty"`         // selective 3rd-step own combo lookahead on top-2 roots (h2-strong)
	IsLegacy          bool    `json:"isLegacy,omitempty"`
}

var defaultPresets = []PresetConfig{
	{
		ID:            PresetLegacyFull,
		NameZh:        "经典启发（简单）",
		NameEn:        "Classic Heuristic (Easy)",
		DescriptionZh: "冻结的 legacy-full 经典启发式基线",
		DescriptionEn: "Frozen legacy-full heuristic baseline",
		IsLegacy:      true,
	},
	{
		ID:                PresetH2Fast,
		NameZh:            "Arkos-H2 极速",
		NameEn:            "Arkos-H2 Fast",
		DescriptionZh:     "完整行动闭环与机制战术（适合快速复盘与移动端）",
		DescriptionEn:     "Full-action closure and tactical rules (ideal for fast analysis and mobile)",
		ApplyBudget:       120,
		K1:                8,
		K2:                0,
		B2:                0,
		NestedBeam:        2,
		MaxDepth:          10,
		Beta:              0.0,
		EndgameBeam:       8,
		UseLayer2:         false,
		ResAlpha:          0.30,
		ResClampVP:        5.0,
		ResScale:          1.35,
		UseOppThreatProbe: true,
		EndgameRaceBeam:   6,
		UseLayer3:         false,
	},
	{
		ID:                PresetH2Balanced,
		NameZh:            "Arkos-H2 均衡",
		NameEn:            "Arkos-H2 Balanced",
		DescriptionZh:     "默认档：完整行动闭环 + 2 回合战术束搜索",
		DescriptionEn:     "Default: full-action closure + 2-turn tactical beam search",
		ApplyBudget:       320,
		K1:                10,
		K2:                6,
		B2:                4,
		NestedBeam:        2,
		MaxDepth:          10,
		Beta:              0.35,
		EndgameBeam:       12,
		UseLayer2:         true,
		ResAlpha:          0.35,
		ResClampVP:        5.5,
		ResScale:          1.35,
		UseOppThreatProbe: true,
		EndgameRaceBeam:   10,
		UseLayer3:         false,
	},
	{
		ID:                PresetH2Strong,
		NameZh:            "Arkos-H2 强力",
		NameEn:            "Arkos-H2 Strong",
		DescriptionZh:     "更宽 2 回合束搜索与终局深束",
		DescriptionEn:     "Wider 2-turn beam search and deeper endgame exact search",
		ApplyBudget:       780,
		K1:                14,
		K2:                10,
		B2:                6,
		NestedBeam:        2,
		MaxDepth:          10,
		Beta:              0.42,
		EndgameBeam:       20,
		UseLayer2:         true,
		ResAlpha:          0.35,
		ResClampVP:        5.5,
		ResScale:          1.35,
		UseOppThreatProbe: true,
		EndgameRaceBeam:   16,
		UseLayer3:         true,
	},
}

// DefaultPresets returns a copy of all supported AI presets in display order.
func DefaultPresets() []PresetConfig {
	out := make([]PresetConfig, len(defaultPresets))
	copy(out, defaultPresets)
	return out
}

// LookupPreset resolves a preset ID string to its configuration.
func LookupPreset(id string) (PresetConfig, bool) {
	switch Preset(id) {
	case PresetLegacyFull:
		return defaultPresets[0], true
	case PresetH2Fast:
		return defaultPresets[1], true
	case PresetH2Balanced:
		return defaultPresets[2], true
	case PresetH2Strong:
		return defaultPresets[3], true
	default:
		return PresetConfig{}, false
	}
}

// NormalizePreset returns a valid Preset, defaulting unknown/empty inputs to PresetH2Balanced.
func NormalizePreset(id string) Preset {
	if cfg, ok := LookupPreset(id); ok {
		return cfg.ID
	}
	return PresetH2Balanced
}

// PhiV2Input is the zero-leakage deterministic input bundle shared bit-for-bit
// between Go (pkg/heuristicv2/phi_v2.go) and the Arkos 2.2 exporter.
type PhiV2Input struct {
	Scalars          [PhiScalarDim]float32    `json:"phi_v2_scalars"`
	MapID            uint8                    `json:"map_id"`
	VariantIDs       [NumActions]uint8        `json:"variant_ids"`
	HandCIDs         [MaxHandSlots]uint16     `json:"hand_cids"`
	HandPlayable     [MaxHandSlots]uint8      `json:"hand_playable"`
	HandHoused       [MaxHandSlots]uint8      `json:"hand_housed"`
	ZooCIDs          [MaxZooSlots]uint16      `json:"zoo_cids"`
	DispCIDs         [MaxDisplaySlots]uint16  `json:"disp_cids"`
	DispWeights      [MaxDisplaySlots]float32 `json:"disp_weights"`
	ProjObjCIDs      [MaxProjObjSlots]uint16  `json:"proj_obj_cids"`
	ProjObjWeights   [MaxProjObjSlots]float32 `json:"proj_obj_weights"`
	FrameType        uint8                    `json:"frame_type"`
	UnknownDrawCount int                      `json:"unknown_draw_count"`
}

// PhiV2Options controls zero-leakage feature extraction context.
type PhiV2Options struct {
	FrameType        uint8
	KnownCards       map[string]bool
	UnknownDrawCount int
	SymmetrizeSetup  bool
}

// EvalResult stores decomposed leaf scores on the unified VP-equivalent scale.
type EvalResult struct {
	Win             float32 `json:"win"`
	Margin          float32 `json:"margin"`
	VKernel         float32 `json:"vKernel"`
	RHex            float32 `json:"rHex"`
	RSel            float32 `json:"rSel"`
	Total           float64 `json:"total"`
	WinPct          float64 `json:"winPct"`
	UsedValueNet    bool    `json:"usedValueNet"`
	IsEndgame       bool    `json:"isEndgame"`
	UnknownBoundary bool    `json:"unknownBoundary"`
	ModeBit         uint32  `json:"modeBit"`
	MechVP          float64 `json:"mechVP,omitempty"`
	NetResidual     float64 `json:"netResidual,omitempty"`
	OppThreatVP     float64 `json:"oppThreatVP,omitempty"`
}

// HexMask is a 64-bit bitmask over a map's hex cells (all 25 maps have 58 <= 64 cells).
type HexMask uint64

// PackingMetrics summarizes pure-geometry packing properties computed via uint64 BFS.
type PackingMetrics struct {
	FreeLandCount       int `json:"freeLandCount"`
	OccupiedCount       int `json:"occupiedCount"`
	Isolated1Count      int `json:"isolated1Count"`
	Isolated2Count      int `json:"isolated2Count"`
	DeadEndCount        int `json:"deadEndCount"`
	ExposedBoundary     int `json:"exposedBoundary"`
	MaxComponentSize    int `json:"maxComponentSize"`
	ComponentCount      int `json:"componentCount"`
	UncoveredBorderLand int `json:"uncoveredBorderLand"`
	UncoveredWaterAdj   int `json:"uncoveredWaterAdj"`
	UncoveredRockAdj    int `json:"uncoveredRockAdj"`
}

// ExplainLayers captures the S10 4-layer structured bilingual explanation.
type ExplainLayers struct {
	Immediate string   `json:"immediate,omitempty"`
	Closure   string   `json:"closure,omitempty"`
	Plan2Turn string   `json:"plan2Turn,omitempty"`
	Boundary  string   `json:"boundary,omitempty"`
	Engine    string   `json:"engine,omitempty"`
	WinPct    *float64 `json:"winPct,omitempty"`
}

// StepAnalysis is returned by AnalyzeStep for unified same-horizon move review.
type StepAnalysis struct {
	Best      game.StrategyRecommendation `json:"best"`
	Actual    game.StrategyRecommendation `json:"actual"`
	Gap       float64                     `json:"gap"`
	Rating    string                      `json:"rating"`
	Reasons   []string                    `json:"reasons"`
	Preset    Preset                      `json:"preset"`
	Method    string                      `json:"method"`
	UsedNet   bool                        `json:"usedValueNet"`
	NeedsUndo bool                        `json:"needsUndo,omitempty"`
}

// EngineModeStatus reports embedded asset hashes and ModeMask status for /api/health.
type EngineModeStatus struct {
	Version       string `json:"version"`
	ModeMask      uint32 `json:"modeMask"`
	WeightsSHA256 string `json:"weightsSha256"`
	PriorsSHA256  string `json:"priorsSha256"`
	Provenance    string `json:"provenance"`
	ValueNetReady bool   `json:"valueNetReady"`
	PriorsReady   bool   `json:"priorsReady"`
}

// Function signature contracts implemented in policy.go (h2-tactics):
//   - AdviceForPreset(s *game.State, viewer, limit int, preset Preset, lang string) (game.Advice, error)
//   - AdviceWithContext(ctx context.Context, s *game.State, viewer, limit int, preset Preset, lang string) (game.Advice, error)
//   - AnalyzeStep(ctx context.Context, before *game.State, who int, actual game.Command, preset Preset, lang string) (StepAnalysis, error)
type AdviceWithContextFunc func(ctx context.Context, s *game.State, viewer, limit int, preset Preset, lang string) (game.Advice, error)
type AnalyzeStepFunc func(ctx context.Context, before *game.State, who int, actual game.Command, preset Preset, lang string) (StepAnalysis, error)
