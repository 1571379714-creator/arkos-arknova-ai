package heuristicv2

import (
	"os"
	"strings"
	"testing"
)

const (
	defaultD6GoldenPath = `f:\ark nova ai\exports\h2_phase_b_u22\a22_u22_parity_golden_512.jsonl`
	defaultD6EvalRef    = `C:\Temp\arkos-arknova-ai-sync\scripts\distill_h2\out_phase_b_u22\d6_eval_ref.json`
)

func loadD6Samples(t *testing.T) []d3Sample {
	t.Helper()
	return loadGoldenSamples(t, "D6", "H2_D6_GOLDEN_PATH", defaultD6GoldenPath, 512)
}

// TestParityD6Golden512 enforces Gate G2 across all 512 real Arkos 2.2 Universal (600M)
// D6 public states spanning all 25 maps, 2/3/4P, Base + Marine, Draft + NoDraft,
// Peaceful + Standard, 3 frame types, 7/7 special cards, 18/18 Base reprints,
// ReptileHouse, Aviary, and Base archived_published_{k} project supports.
func TestParityD6Golden512(t *testing.T) {
	samples := loadD6Samples(t)

	// Verify structural coverage invariants across all 512 D6 states.
	mapsSeen := make(map[uint8]bool)
	nPlayersSeen := make(map[int]bool)
	rulesetsSeen := make(map[string]bool)
	draftSeen := make(map[bool]bool)
	peacefulSeen := make(map[bool]bool)
	framesSeen := make(map[uint8]bool)
	cardsSeen := make(map[string]bool)
	baseReprintsSeen := make(map[string]bool)
	hasReptileHouse := false
	hasAviary := false
	archivedSupportsSeen := 0
	archivedLenMismatch := 0

	for _, smp := range samples {
		v := smp.PublicState.GoCompatibleView
		mapsSeen[smp.ExpectedInputs.MapID] = true
		nPlayersSeen[smp.NPlayers] = true
		rulesetsSeen[smp.Ruleset] = true
		draftSeen[smp.DraftEnabled] = true
		peacefulSeen[smp.Peaceful] = true
		framesSeen[smp.FrameType] = true

		recordCard := func(id string) {
			if id == "" {
				return
			}
			cardsSeen[id] = true
			if smp.Ruleset == "base" {
				if BaseReprintIndex(id) >= 0 {
					baseReprintsSeen[id] = true
				}
			}
		}
		for _, id := range v.Display {
			recordCard(id)
		}
		for _, pr := range v.Projects {
			recordCard(pr.ID)
		}
		for _, p := range v.Players {
			for _, id := range p.Played {
				recordCard(id)
			}
			for _, id := range p.Hand {
				recordCard(id)
			}
			for _, id := range p.Objectives {
				recordCard(id)
			}
			for _, enc := range p.Enclosures {
				switch CanonicalBuildingKind(enc.Kind) {
				case "reptile_house":
					hasReptileHouse = true
				case "aviary":
					hasAviary = true
				}
			}
			hasArchived := false
			for _, sup := range p.Supports {
				if strings.HasPrefix(sup.ID, "archived_published_") {
					hasArchived = true
					archivedSupportsSeen++
				}
			}
			if hasArchived && len(p.Supports) != len(p.UncoveredProjectCubes) {
				archivedLenMismatch++
			}
		}
	}

	if len(mapsSeen) != NumMaps {
		t.Fatalf("D6 maps coverage = %d, want %d", len(mapsSeen), NumMaps)
	}
	for _, np := range []int{2, 3, 4} {
		if !nPlayersSeen[np] {
			t.Fatalf("D6 missing n_players=%d", np)
		}
	}
	if !rulesetsSeen["base"] || !rulesetsSeen["marine"] {
		t.Fatalf("D6 missing base/marine ruleset coverage: %v", rulesetsSeen)
	}
	if !draftSeen[false] || !draftSeen[true] {
		t.Fatalf("D6 missing draft/nodraft coverage: %v", draftSeen)
	}
	if !peacefulSeen[false] || !peacefulSeen[true] {
		t.Fatalf("D6 missing peaceful/std coverage: %v", peacefulSeen)
	}
	for _, ft := range []uint8{0, 1, 2} {
		if !framesSeen[ft] {
			t.Fatalf("D6 missing frame_type=%d", ft)
		}
	}
	for _, cid := range []string{"129", "251", "261", "281", "282", "482", "561"} {
		if !cardsSeen[cid] {
			t.Fatalf("D6 missing required special card %s", cid)
		}
	}
	if len(baseReprintsSeen) != NumBaseReprints {
		t.Fatalf("D6 Base reprints seen = %d, want %d", len(baseReprintsSeen), NumBaseReprints)
	}
	if !hasReptileHouse || !hasAviary {
		t.Fatalf("D6 missing special enclosures: reptile_house=%v aviary=%v", hasReptileHouse, hasAviary)
	}
	if archivedLenMismatch > 0 {
		t.Fatalf("D6 archived_published_{k} supports count mismatch vs uncovered_project_cubes on %d players", archivedLenMismatch)
	}

	t.Logf("D6 coverage verified: maps=%d/25 players=2/3/4 rulesets=base+marine draft=F/T peaceful=F/T frames=0/1/2 specialCards=7/7 baseReprints=%d/18 reptileHouse=%v aviary=%v archivedSupports=%d (lenMismatch=0)",
		len(mapsSeen), len(baseReprintsSeen), hasReptileHouse, hasAviary, archivedSupportsSeen)

	// Run full bit-for-bit Go ExtractPhiV2 vs Rust D6 parity check across all 512 states.
	verifyGoldenParity(t, "D6", samples)
}

// TestParityD6ValueNetPythonVsGo verifies live Go H2ValueNet.Eval against Python Int8 & FP32
// predictions exported into out_phase_b_u22/d6_eval_ref.json (ModeMask=0x1FF).
func TestParityD6ValueNetPythonVsGo(t *testing.T) {
	vn := DefaultValueNet()
	if vn.ModeMask() != ModeMaskAllPhaseB {
		t.Skipf("embedded weights_22.bin ModeMask=0x%03x != 0x%03x (awaiting Phase B weights)", vn.ModeMask(), ModeMaskAllPhaseB)
	}
	refPath := os.Getenv("H2_D6_EVAL_REF_PATH")
	if refPath == "" {
		refPath = defaultD6EvalRef
	}
	samples := loadD6Samples(t)
	verifyValueNetPythonVsGo(t, "D6", refPath, samples)
}
