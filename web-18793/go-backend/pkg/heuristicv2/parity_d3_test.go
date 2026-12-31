package heuristicv2

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"testing"

	"arknova.training/internal/game"
)

const (
	defaultD3GoldenPath    = `f:\ark nova ai\exports\h2_phase_a_180b\a22_180b_parity_golden_256.jsonl`
	defaultD3EvalRefPhaseA = `C:\Temp\arkos-arknova-ai-sync\scripts\distill_h2\out_phase_a_180b\d3_eval_ref.json`
	defaultD3EvalRefPhaseB = `C:\Temp\arkos-arknova-ai-sync\scripts\distill_h2\out_phase_b_u22\d3_eval_ref.json`
)

type d3Sample struct {
	SampleID       int      `json:"sample_id"`
	DealSeed       uint64   `json:"deal_seed"`
	Viewer         int      `json:"viewer"`
	NPlayers       int      `json:"n_players"`
	Ruleset        string   `json:"ruleset"`
	DraftEnabled   bool     `json:"draft_enabled"`
	Peaceful       bool     `json:"peaceful"`
	PromoPacks     []string `json:"promo_packs"`
	Round          int      `json:"round"`
	FrameType      uint8    `json:"frame_type"`
	PublicState    struct {
		GoCompatibleView d3View `json:"go_compatible_view"`
	} `json:"public_state"`
	ExpectedInputs d3ExpectedInputs `json:"expected_inputs"`
	TeacherVObs    struct {
		Win float32 `json:"v_obs_win"`
		Mgn float32 `json:"v_obs_mgn"`
	} `json:"teacher_v_obs"`
}

type d3View struct {
	Viewer         int            `json:"viewer"`
	NPlayers       int            `json:"n_players"`
	Ruleset        string         `json:"ruleset"`
	DraftEnabled   bool           `json:"draft_enabled"`
	Peaceful       bool           `json:"peaceful"`
	PromoPacks     []string       `json:"promo_packs"`
	Round          int            `json:"round"`
	FrameType      uint8          `json:"frame_type"`
	Phase          string         `json:"phase"`
	Break          int            `json:"break"`
	BreakLimit     int            `json:"break_limit"`
	FinalTriggered bool           `json:"final_triggered"`
	FinalLeft      int            `json:"final_left"`
	DeckCount      int            `json:"deck_count"`
	DiscardCount   int            `json:"discard_count"`
	Donations      int            `json:"donations"`
	Display        []string       `json:"display"`
	DisplayMarks   map[string]int `json:"display_marks"`
	Projects       []d3Project    `json:"projects"`
	Players        []d3Player     `json:"players"`
}

type d3Project struct {
	ID       string `json:"id"`
	Row      string `json:"row"`
	Occupied []int  `json:"occupied"`
}

type d3Player struct {
	Seat                  int            `json:"seat"`
	MapID                 string         `json:"map_id"`
	Appeal                int            `json:"appeal"`
	Conservation          int            `json:"conservation"`
	Reputation            int            `json:"reputation"`
	Money                 int            `json:"money"`
	X                     int            `json:"x"`
	Workers               int            `json:"workers"`
	AvailableWorkers      int            `json:"available_workers"`
	Partners              []string       `json:"partners"`
	Universities          []string       `json:"universities"`
	Supports              []d3Support    `json:"supports"`
	Actions               []d3Action     `json:"actions"`
	Enclosures            []d3Enclosure  `json:"enclosures"`
	Played                []string       `json:"played"`
	RescuedAnimals        []string       `json:"rescued_animals"`
	ClaimedContinents     []string       `json:"claimed_continents"`
	ClaimedTrackTiles     []string       `json:"claimed_track_tiles"`
	UsedTrackTiles        []string       `json:"used_track_tiles"`
	UncoveredProjectCubes []int          `json:"uncovered_project_cubes"`
	CardTokens            map[string]any `json:"card_tokens"`
	HandCount             int            `json:"hand_count"`
	TurnsTaken            int            `json:"turns_taken"`
	FullCoverScored       bool           `json:"full_cover_scored"`
	StoredCount           int            `json:"stored_count"`
	RegionsOrAI           int            `json:"regions_or_ai"`
	EstBreakIncome        int            `json:"est_break_income"`
	Hand                  []string       `json:"hand"`
	UnknownHandCount      int            `json:"unknown_hand_count"`
	Objectives            []string       `json:"objectives"`
}

type d3Support struct {
	ID  string `json:"id"`
	Row string `json:"row"`
	Tag string `json:"tag"`
}

type d3Action struct {
	Kind        string `json:"kind"`
	Slot        int    `json:"slot"`
	Upgraded    bool   `json:"upgraded"`
	Variant     int    `json:"variant"`
	Venom       bool   `json:"venom"`
	Constricted bool   `json:"constricted"`
	Multiplier  int    `json:"multiplier"`
}

type d3Enclosure struct {
	ID            int      `json:"id"`
	Kind          string   `json:"kind"`
	CellsQR       [][2]int `json:"cells_qr"`
	Occupied      bool     `json:"occupied"`
	Used          int      `json:"used"`
	EffectiveSize int      `json:"effective_size"`
}

type d3ExpectedInputs struct {
	PhiV2Scalars   []float32 `json:"phi_v2_scalars"`
	MapID          uint8     `json:"map_id"`
	VariantIDs     []uint8   `json:"variant_ids"`
	HandCIDs       []uint16  `json:"hand_cids"`
	HandPlayable   []uint8   `json:"hand_playable"`
	HandHoused     []uint8   `json:"hand_housed"`
	ZooCIDs        []uint16  `json:"zoo_cids"`
	DispCIDs       []uint16  `json:"disp_cids"`
	DispWeights    []float32 `json:"disp_weights"`
	ProjObjCIDs    []uint16  `json:"proj_obj_cids"`
	ProjObjWeights []float32 `json:"proj_obj_weights"`
}

func reconstructGoStateFromD3(sample d3Sample) (*game.State, map[string]bool) {
	v := sample.PublicState.GoCompatibleView
	actionCards := "base"
	if v.DraftEnabled {
		actionCards = "draft"
	}
	s := &game.State{
		Ruleset:        v.Ruleset,
		Phase:          v.Phase,
		Round:          v.Round,
		Break:          v.Break,
		BreakLimit:     v.BreakLimit,
		FinalTriggered: v.FinalTriggered,
		FinalLeft:      v.FinalLeft,
		Active:         v.Viewer,
		Deck:           make([]string, v.DeckCount),
		Discard:        make([]string, v.DiscardCount),
		Display:        append([]string(nil), v.Display...),
		DisplayMarks:   v.DisplayMarks,
		Donations:      make([]int, v.Donations),
		Options: game.GameOptions{
			Ruleset:     v.Ruleset,
			ActionCards: actionCards,
			Peaceful:    v.Peaceful,
			PromoPacks:  append([]string(nil), v.PromoPacks...),
		},
	}

	// Reconstruct public projects.
	s.Projects = make([]game.Project, 0, len(v.Projects))
	for _, rp := range v.Projects {
		occ := append([]int(nil), rp.Occupied...)
		s.Projects = append(s.Projects, game.Project{
			ID:       rp.ID,
			Row:      rp.Row,
			Occupied: occ,
		})
	}

	known := make(map[string]bool, 32)
	for _, id := range s.Display {
		if id != "" {
			known[id] = true
		}
	}

	// Reconstruct players (public info + viewer's own Hand/Objectives only).
	s.Players = make([]game.Player, len(v.Players))
	for i, rp := range v.Players {
		p := game.Player{
			ID:                rp.Seat,
			Name:              fmt.Sprintf("P%d", rp.Seat),
			MapID:             rp.MapID,
			Appeal:            rp.Appeal,
			Conservation:      rp.Conservation,
			Reputation:        rp.Reputation,
			Money:             rp.Money,
			X:                 rp.X,
			Workers:           rp.Workers,
			Available:         rp.AvailableWorkers,
			TurnsTaken:        rp.TurnsTaken,
			Partners:          append([]string(nil), rp.Partners...),
			Universities:      append([]string(nil), rp.Universities...),
			Played:            append([]string(nil), rp.Played...),
			Rescued:           append([]string(nil), rp.RescuedAnimals...),
			ClaimedContinents: append([]string(nil), rp.ClaimedContinents...),
			BonusTiles:        append([]string(nil), rp.ClaimedTrackTiles...),
			UsedBonusTiles:    append([]string(nil), rp.UsedTrackTiles...),
			CardTokens:        make(map[string]int),
			SponsorChoices:    make(map[string]string),
			Multipliers:       make(map[string]int),
		}
		for k, rawVal := range rp.CardTokens {
			switch v := rawVal.(type) {
			case float64:
				p.CardTokens[k] = int(v)
			case string:
				p.SponsorChoices[k] = v
			}
		}
		if rp.StoredCount > 0 {
			p.Stored = make([]string, rp.StoredCount)
		}

		// Map uncovered project cube 1-based ordinals -> Go MapDefinition.ProjectBonuses[ord-1].ID.
		if len(rp.UncoveredProjectCubes) > 0 {
			md := game.MapForPlayer(&p)
			for _, ord := range rp.UncoveredProjectCubes {
				idx := ord - 1
				if idx >= 0 && idx < len(md.ProjectBonuses) {
					p.Bonuses = append(p.Bonuses, md.ProjectBonuses[idx].ID)
				}
			}
		}

		// Supports & Claimed project IDs.
		for _, sp := range rp.Supports {
			p.Supports = append(p.Supports, game.ProjectSupport{
				ID:  sp.ID,
				Row: sp.Row,
				Tag: sp.Tag,
			})
			p.Claimed = append(p.Claimed, sp.ID)
		}

		// Action cards sorted by 1-based Slot.
		acts := append([]d3Action(nil), rp.Actions...)
		sort.Slice(acts, func(a, b int) bool { return acts[a].Slot < acts[b].Slot })
		p.Actions = make([]game.ActionCard, 0, len(acts))
		for _, ac := range acts {
			p.Actions = append(p.Actions, game.ActionCard{
				Kind:        ac.Kind,
				Upgraded:    ac.Upgraded,
				Variant:     ac.Variant,
				Venom:       ac.Venom,
				Constricted: ac.Constricted,
			})
			if ac.Multiplier > 0 {
				p.Multipliers[ac.Kind] = ac.Multiplier
			}
		}

		// Enclosures (preserving cells, occupied flag, and special load).
		p.Enclosures = make([]game.Enclosure, 0, len(rp.Enclosures))
		for _, re := range rp.Enclosures {
			cells := make([]game.Hex, 0, len(re.CellsQR))
			for _, qr := range re.CellsQR {
				cells = append(cells, game.Hex{Q: qr[0], R: qr[1]})
			}
			enc := game.Enclosure{
				ID:    re.ID + 1,
				Kind:  re.Kind,
				Cells: cells,
			}
			if re.Kind == "enclosure" && re.Occupied {
				enc.Animal = "occupied"
			}
			if re.Used > 0 {
				enc.Spaces = map[string]int{"used": re.Used}
			}
			p.Enclosures = append(p.Enclosures, enc)
		}

		// Hand & Objectives: viewer gets real known cards; opponents get anonymous count only.
		if rp.Seat == v.Viewer {
			p.Hand = append([]string(nil), rp.Hand...)
			for _, id := range rp.Hand {
				if id != "" {
					known[id] = true
				}
			}
			p.Objectives = append([]string(nil), rp.Objectives...)
			for _, id := range rp.Objectives {
				if id != "" {
					known[id] = true
				}
			}
		} else {
			p.Hand = make([]string, rp.HandCount)
		}

		s.Players[i] = p
	}
	return s, known
}

func loadGoldenSamples(t *testing.T, label, envVar, defaultPath string, wantCount int) []d3Sample {
	t.Helper()
	path := os.Getenv(envVar)
	if path == "" {
		path = defaultPath
	}
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			t.Skipf("%s golden file not present at %s (skipping G2 parity)", label, path)
		}
		t.Fatalf("open %s golden file %s: %v", label, path, err)
	}
	defer f.Close()

	var samples []d3Sample
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 1024*1024), 8*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var smp d3Sample
		if err := json.Unmarshal([]byte(line), &smp); err != nil {
			t.Fatalf("unmarshal %s line %d: %v", label, len(samples), err)
		}
		samples = append(samples, smp)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan %s golden: %v", label, err)
	}
	if len(samples) != wantCount {
		t.Fatalf("expected %d %s golden samples, got %d", wantCount, label, len(samples))
	}
	return samples
}

func loadD3Samples(t *testing.T) []d3Sample {
	t.Helper()
	return loadGoldenSamples(t, "D3", "H2_D3_GOLDEN_PATH", defaultD3GoldenPath, 256)
}

func verifyGoldenParity(t *testing.T, label string, samples []d3Sample) {
	t.Helper()

	var (
		maxScalarDiff float64
		maxWeightDiff float64
		scalarBad     int
		discreteBad   int
		perIdxMax     [PhiScalarDim]float64
		perIdxCount   [PhiScalarDim]int
		sampleErrors  []string
	)
	recordErr := func(msg string) {
		if len(sampleErrors) < 60 {
			sampleErrors = append(sampleErrors, msg)
		}
	}

	for _, smp := range samples {
		s, known := reconstructGoStateFromD3(smp)
		got := ExtractPhiV2(s, smp.Viewer, PhiV2Options{
			FrameType:        smp.FrameType,
			KnownCards:       known,
			UnknownDrawCount: smp.PublicState.GoCompatibleView.Players[smp.Viewer].UnknownHandCount,
		})
		exp := smp.ExpectedInputs

		// 1. Discrete checks (MUST be 0 mismatches)
		if got.MapID != exp.MapID {
			discreteBad++
			recordErr(fmt.Sprintf("sample=%d (%dP %s draft=%v peace=%v) map_id got=%d want=%d",
				smp.SampleID, smp.NPlayers, smp.Ruleset, smp.DraftEnabled, smp.Peaceful, got.MapID, exp.MapID))
		}
		for i := 0; i < NumActions; i++ {
			if got.VariantIDs[i] != exp.VariantIDs[i] {
				discreteBad++
				recordErr(fmt.Sprintf("sample=%d (%dP %s draft=%v) variant_ids[%d] got=%d want=%d",
					smp.SampleID, smp.NPlayers, smp.Ruleset, smp.DraftEnabled, i, got.VariantIDs[i], exp.VariantIDs[i]))
			}
		}
		for i := 0; i < MaxHandSlots; i++ {
			if got.HandCIDs[i] != exp.HandCIDs[i] {
				discreteBad++
				recordErr(fmt.Sprintf("sample=%d (%dP %s) hand_cids[%d] got=%d want=%d",
					smp.SampleID, smp.NPlayers, smp.Ruleset, i, got.HandCIDs[i], exp.HandCIDs[i]))
			}
			if got.HandPlayable[i] != exp.HandPlayable[i] {
				discreteBad++
				recordErr(fmt.Sprintf("sample=%d (seed=%d %dP %s ft=%d) hand_playable[%d] (cid=%d %s) got=%d want=%d",
					smp.SampleID, smp.DealSeed, smp.NPlayers, smp.Ruleset, smp.FrameType, i, got.HandCIDs[i], CardIDString(got.HandCIDs[i]), got.HandPlayable[i], exp.HandPlayable[i]))
			}
			if got.HandHoused[i] != exp.HandHoused[i] {
				discreteBad++
				recordErr(fmt.Sprintf("sample=%d (seed=%d %dP %s ft=%d) hand_housed[%d] (cid=%d %s) got=%d want=%d",
					smp.SampleID, smp.DealSeed, smp.NPlayers, smp.Ruleset, smp.FrameType, i, got.HandCIDs[i], CardIDString(got.HandCIDs[i]), got.HandHoused[i], exp.HandHoused[i]))
			}
		}
		for i := 0; i < MaxZooSlots; i++ {
			if got.ZooCIDs[i] != exp.ZooCIDs[i] {
				discreteBad++
				recordErr(fmt.Sprintf("sample=%d (%dP %s) zoo_cids[%d] got=%d want=%d",
					smp.SampleID, smp.NPlayers, smp.Ruleset, i, got.ZooCIDs[i], exp.ZooCIDs[i]))
			}
		}
		for i := 0; i < MaxDisplaySlots; i++ {
			if got.DispCIDs[i] != exp.DispCIDs[i] {
				discreteBad++
				recordErr(fmt.Sprintf("sample=%d (%dP %s) disp_cids[%d] got=%d want=%d",
					smp.SampleID, smp.NPlayers, smp.Ruleset, i, got.DispCIDs[i], exp.DispCIDs[i]))
			}
			d := math.Abs(float64(got.DispWeights[i] - exp.DispWeights[i]))
			if d > maxWeightDiff {
				maxWeightDiff = d
			}
			if d >= 1e-5 {
				scalarBad++
				recordErr(fmt.Sprintf("sample=%d (%dP %s) disp_weights[%d] got=%v want=%v (d=%g)",
					smp.SampleID, smp.NPlayers, smp.Ruleset, i, got.DispWeights[i], exp.DispWeights[i], d))
			}
		}
		for i := 0; i < MaxProjObjSlots; i++ {
			if got.ProjObjCIDs[i] != exp.ProjObjCIDs[i] {
				discreteBad++
				recordErr(fmt.Sprintf("sample=%d (%dP %s) proj_obj_cids[%d] got=%d want=%d",
					smp.SampleID, smp.NPlayers, smp.Ruleset, i, got.ProjObjCIDs[i], exp.ProjObjCIDs[i]))
			}
			d := math.Abs(float64(got.ProjObjWeights[i] - exp.ProjObjWeights[i]))
			if d > maxWeightDiff {
				maxWeightDiff = d
			}
			if d >= 1e-5 {
				scalarBad++
				recordErr(fmt.Sprintf("sample=%d (%dP %s) proj_obj_weights[%d] got=%v want=%v (d=%g)",
					smp.SampleID, smp.NPlayers, smp.Ruleset, i, got.ProjObjWeights[i], exp.ProjObjWeights[i], d))
			}
		}

		// 2. Continuous 120 scalars check (max|d| < 1e-5)
		for i := 0; i < PhiScalarDim; i++ {
			d := math.Abs(float64(got.Scalars[i] - exp.PhiV2Scalars[i]))
			if d > maxScalarDiff {
				maxScalarDiff = d
			}
			if d > perIdxMax[i] {
				perIdxMax[i] = d
			}
			if d >= 1e-5 {
				scalarBad++
				perIdxCount[i]++
				recordErr(fmt.Sprintf("sample=%d (seed=%d %dP %s draft=%v peace=%v ft=%d map=%s) scalar[%d] got=%.6f want=%.6f (d=%g)",
					smp.SampleID, smp.DealSeed, smp.NPlayers, smp.Ruleset, smp.DraftEnabled, smp.Peaceful, smp.FrameType,
					smp.PublicState.GoCompatibleView.Players[smp.Viewer].MapID,
					i, got.Scalars[i], exp.PhiV2Scalars[i], d))
			}
		}
	}

	if discreteBad > 0 || scalarBad > 0 {
		t.Logf("G2 %s parity summary: discreteBad=%d scalarBad=%d maxScalarDiff=%g maxWeightDiff=%g",
			label, discreteBad, scalarBad, maxScalarDiff, maxWeightDiff)
		for idx := 0; idx < PhiScalarDim; idx++ {
			if perIdxCount[idx] > 0 {
				t.Logf("  scalar[%d]: %d/%d mismatches, maxDiff=%g", idx, perIdxCount[idx], len(samples), perIdxMax[idx])
			}
		}
		for _, m := range sampleErrors {
			t.Logf("  %s", m)
		}
		t.Fatalf("Gate G2 %s parity FAILED: discreteBad=%d scalarBad=%d", label, discreteBad, scalarBad)
	}
	t.Logf("Gate G2 %s parity PASS: %d/%d states, 0 discrete mismatches, maxScalarDiff=%g (<1e-5), maxWeightDiff=%g (<1e-5)",
		label, len(samples), len(samples), maxScalarDiff, maxWeightDiff)
}

// TestParityD3Golden256 enforces Gate G2:
// Across all 256 real Arkos 2.2 (1.80B) D3 public states (all 25 maps, 3 frame types,
// #129/#251/#261/#281/#282/#482/#561, ReptileHouse & Aviary), Go ExtractPhiV2 must match
// Rust D3 with 0 discrete mismatches and max|d| < 1e-5 across all 120 scalars and weight arrays.
func TestParityD3Golden256(t *testing.T) {
	samples := loadD3Samples(t)
	verifyGoldenParity(t, "D3", samples)
}

func verifyValueNetPythonVsGo(t *testing.T, label, refPath string, samples []d3Sample) {
	t.Helper()
	raw, err := os.ReadFile(refPath)
	if err != nil {
		if os.IsNotExist(err) {
			t.Skipf("%s eval ref not present yet at %s (awaiting @distill-v3)", label, refPath)
		}
		t.Fatalf("read %s: %v", refPath, err)
	}
	vn := DefaultValueNet()
	if !vn.Enabled() {
		t.Skipf("embedded weights_22.bin is still ModeMask=0 bootstrap; install weights first")
	}

	var ref struct {
		Summary struct {
			NStates       int    `json:"n_states"`
			ModeMask      uint32 `json:"mode_mask"`
			WeightsSHA256 string `json:"weights_sha256"`
		} `json:"summary"`
		Samples []struct {
			SampleID int     `json:"sample_id"`
			Int8Win  float32 `json:"int8_win"`
			Int8Mgn  float32 `json:"int8_mgn"`
			Int8VK   float32 `json:"int8_v_kernel"`
			FP32Win  float32 `json:"fp32_win"`
			FP32Mgn  float32 `json:"fp32_mgn"`
			FP32VK   float32 `json:"fp32_v_kernel"`
		} `json:"samples"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatalf("unmarshal %s: %v", refPath, err)
	}
	if ref.Summary.WeightsSHA256 != "" && !strings.EqualFold(ref.Summary.WeightsSHA256, vn.Header.FileSHA256Hex) {
		t.Fatalf("%s weights SHA256 mismatch: ref=%s embedded=%s", label, ref.Summary.WeightsSHA256, vn.Header.FileSHA256Hex)
	}
	if len(ref.Samples) != len(samples) {
		t.Fatalf("%s eval ref samples=%d != %s samples=%d", label, len(ref.Samples), label, len(samples))
	}

	var maxDWinInt8, maxDMgnInt8, maxDVKInt8, maxDWinFP32, maxDMgnFP32 float64
	for i, smp := range samples {
		s, known := reconstructGoStateFromD3(smp)
		phi := ExtractPhiV2(s, smp.Viewer, PhiV2Options{
			FrameType:        smp.FrameType,
			KnownCards:       known,
			UnknownDrawCount: smp.PublicState.GoCompatibleView.Players[smp.Viewer].UnknownHandCount,
		})
		gotWin, gotMgn, gotVK := vn.Eval(&phi)
		r := ref.Samples[i]
		if r.SampleID != smp.SampleID {
			t.Fatalf("row %d sample_id mismatch: ref=%d %s=%d", i, r.SampleID, label, smp.SampleID)
		}
		if d := math.Abs(float64(gotWin - r.Int8Win)); d > maxDWinInt8 {
			maxDWinInt8 = d
		}
		if d := math.Abs(float64(gotMgn - r.Int8Mgn)); d > maxDMgnInt8 {
			maxDMgnInt8 = d
		}
		if d := math.Abs(float64(gotVK - r.Int8VK)); d > maxDVKInt8 {
			maxDVKInt8 = d
		}
		if d := math.Abs(float64(gotWin - r.FP32Win)); d > maxDWinFP32 {
			maxDWinFP32 = d
		}
		if d := math.Abs(float64(gotMgn - r.FP32Mgn)); d > maxDMgnFP32 {
			maxDMgnFP32 = d
		}
	}
	if maxDWinInt8 >= 1e-4 || maxDMgnInt8 >= 1e-3 || maxDWinFP32 >= 0.01 {
		t.Fatalf("Python↔Go ValueNet %s parity FAILED: max|d_win_int8|=%g max|d_mgn_int8|=%g max|d_vk_int8|=%g max|d_win_fp32|=%g max|d_mgn_fp32|=%g",
			label, maxDWinInt8, maxDMgnInt8, maxDVKInt8, maxDWinFP32, maxDMgnFP32)
	}
	t.Logf("Python↔Go ValueNet %s parity PASS (%d/%d): max|d_win_int8|=%g (<1e-4), max|d_mgn_int8|=%g (<1e-3), max|d_vk_int8|=%g, max|d_win_fp32|=%g (<0.01), max|d_mgn_fp32|=%g",
		label, len(samples), len(samples), maxDWinInt8, maxDMgnInt8, maxDVKInt8, maxDWinFP32, maxDMgnFP32)
}

// TestParityD3ValueNetPythonVsGo verifies live Go H2ValueNet.Eval against Python Int8 & FP32
// predictions exported by scripts/distill_h2 (automatically selecting Phase B ref when ModeMask==0x1FF).
func TestParityD3ValueNetPythonVsGo(t *testing.T) {
	vn := DefaultValueNet()
	if !vn.Enabled() {
		t.Skipf("embedded weights_22.bin is still ModeMask=0 bootstrap; install weights first")
	}
	refPath := os.Getenv("H2_D3_EVAL_REF_PATH")
	if refPath == "" {
		if vn.ModeMask() == ModeMaskAllPhaseB {
			refPath = defaultD3EvalRefPhaseB
		} else {
			refPath = defaultD3EvalRefPhaseA
		}
	}
	samples := loadD3Samples(t)
	verifyValueNetPythonVsGo(t, "D3", refPath, samples)
}
