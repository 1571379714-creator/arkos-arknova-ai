package heuristicv2

import (
	"testing"

	"arknova.training/internal/game"
)

func TestCanonicalCardsAndReprints(t *testing.T) {
	all := AllCanonicalCardIDs()
	if len(all) != NumCards {
		t.Fatalf("expected %d canonical cards, got %d", NumCards, len(all))
	}
	seen := make(map[string]bool, NumCards)
	for i, id := range all {
		if id == "" {
			t.Fatalf("empty card ID at index %d", i)
		}
		if seen[id] {
			t.Fatalf("duplicate card ID %q", id)
		}
		seen[id] = true
		cid := CanonicalCardID(id)
		if int(cid) != i+1 {
			t.Fatalf("card %q: CanonicalCardID=%d, want %d", id, cid, i+1)
		}
		if back := CardIDString(cid); back != id {
			t.Fatalf("CardIDString(%d)=%q, want %q", cid, back, id)
		}
	}

	// Verify exact promo tail slots (297=281, 298=282, 299=561) and exclusion of deprecated #341.
	if got := CardIDString(297); got != "281" {
		t.Fatalf("slot 297=%q, want 281", got)
	}
	if got := CardIDString(298); got != "282" {
		t.Fatalf("slot 298=%q, want 282", got)
	}
	if got := CardIDString(299); got != "561" {
		t.Fatalf("slot 299=%q, want 561 (Capybara)", got)
	}
	if cid := CanonicalCardID("341"); cid != CardIDUnknown {
		t.Fatalf("deprecated #341 must map to 0, got %d", cid)
	}
	if cid := CanonicalCardID(""); cid != CardIDUnknown {
		t.Fatalf("empty ID must map to 0, got %d", cid)
	}
	if cid := CanonicalCardID("nonexistent"); cid != CardIDUnknown {
		t.Fatalf("unknown ID must map to 0, got %d", cid)
	}

	// Verify 235 base cards occupy slots 1..235 in sorted order, and 61 marine-only occupy 236..296.
	for i := 0; i < 235; i++ {
		if !IsBaseGameCard(all[i]) {
			t.Fatalf("slot %d (%s) expected base card", i+1, all[i])
		}
		if i > 0 && all[i-1] >= all[i] {
			t.Fatalf("base cards not sorted at %d: %s >= %s", i, all[i-1], all[i])
		}
	}
	for i := 235; i < 296; i++ {
		if IsBaseGameCard(all[i]) {
			t.Fatalf("slot %d (%s) expected marine-only card", i+1, all[i])
		}
		if i > 235 && all[i-1] >= all[i] {
			t.Fatalf("marine-only cards not sorted at %d: %s >= %s", i, all[i-1], all[i])
		}
	}

	// Verify 18 Base reprints.
	reprints := BaseReprintIDs()
	if len(reprints) != NumBaseReprints {
		t.Fatalf("reprints len=%d, want %d", len(reprints), NumBaseReprints)
	}
	for i, id := range reprints {
		if !IsBaseReprint(id) || BaseReprintIndex(id) != i {
			t.Fatalf("reprint %s index mismatch: got %d, want %d", id, BaseReprintIndex(id), i)
		}
		if CanonicalCardID(id) == 0 {
			t.Fatalf("reprint %s missing from canonical card table", id)
		}
	}
	if IsBaseReprint("401") || BaseReprintIndex("401") != -1 {
		t.Fatalf("non-reprint #401 falsely flagged as reprint")
	}
}

func TestCanonicalMapsAndActionVariants(t *testing.T) {
	// Verify all 25 maps biject between Go and Rust IDs and cover 17 families.
	families := make(map[uint8]bool)
	for i := uint8(0); i < NumMaps; i++ {
		goID := MapIDGoString(i)
		rustID := MapIDRustString(i)
		gotGo, okGo := CanonicalMapID(goID)
		gotRust, okRust := CanonicalMapID(rustID)
		if !okGo || gotGo != i {
			t.Fatalf("Go map %q -> (%d, %v), want (%d, true)", goID, gotGo, okGo, i)
		}
		if !okRust || gotRust != i {
			t.Fatalf("Rust map %q -> (%d, %v), want (%d, true)", rustID, gotRust, okRust, i)
		}
		families[MapFamilyID(i)] = true
	}
	if len(families) != NumMapFamilies {
		t.Fatalf("expected %d unique map families, got %d", NumMapFamilies, len(families))
	}
	// Spot-check key Rust MapId::ALL_25 positions.
	checks := map[string]uint8{"0": 0, "A": 1, "1a": 2, "8a": 9, "1": 10, "8": 17, "T1": 18, "9": 19, "14": 24}
	for id, want := range checks {
		if got, ok := CanonicalMapID(id); !ok || got != want {
			t.Fatalf("CanonicalMapID(%q)=(%d,%v), want (%d,true)", id, got, ok, want)
		}
	}

	// Verify 5 actions in Rust ActionKind::ALL order and 20 variants.
	wantActions := []string{"animals", "build", "cards", "association", "sponsors"}
	for idx, name := range wantActions {
		a, ok := CanonicalActionKind(name)
		if !ok || int(a) != idx {
			t.Fatalf("CanonicalActionKind(%q)=(%d,%v), want (%d,true)", name, a, ok, idx)
		}
		for v := 1; v <= 4; v++ {
			v20, okV := CanonicalActionVariant(name, v)
			wantV20 := uint8(idx*4 + (v - 1))
			if !okV || v20 != wantV20 {
				t.Fatalf("CanonicalActionVariant(%q,%d)=(%d,%v), want (%d,true)", name, v, v20, okV, wantV20)
			}
			aP, vP, v20P, okP := ParseActionVariantID(name + "_" + string(rune('0'+v)))
			if !okP || int(aP) != idx || int(vP) != v || v20P != wantV20 {
				t.Fatalf("ParseActionVariantID mismatch for %s_%d", name, v)
			}
		}
	}

	// Verify tag / building / university aliases.
	if CanonicalTag("petting") != "pet" || CanonicalTag("research") != "science" {
		t.Fatalf("tag normalization failed")
	}
	if CanonicalBuildingKind("large_bird_aviary") != "aviary" || CanonicalBuildingKind("standard_3") != "enclosure" {
		t.Fatalf("building kind normalization failed")
	}
	if CanonicalUniversity("science") != "science2" || CanonicalUniversity("reputation") != "science_rep" {
		t.Fatalf("university normalization failed")
	}
}

func TestCanonicalModeBitAndPeacefulGating(t *testing.T) {
	mkState := func(np int, ruleset, actionCards string, peaceful bool) *game.State {
		return &game.State{
			Ruleset: ruleset,
			Players: make([]game.Player, np),
			Options: game.GameOptions{
				Ruleset:     ruleset,
				ActionCards: actionCards,
				Peaceful:    peaceful,
			},
		}
	}

	// Phase A ModeMask = 0x001 must ONLY allow 2P Marine+Draft Standard.
	s2pMarDraft := mkState(2, "marine", "draft", false)
	s2pMarDraftPeace := mkState(2, "marine", "draft", true)
	s2pMarNoDraft := mkState(2, "marine", "base", false)
	s2pBase := mkState(2, "base", "base", false)
	s3pMarDraft := mkState(3, "marine", "draft", false)
	s4pBasePeace := mkState(4, "base", "base", true)
	s1pSolo := mkState(1, "marine", "base", false)

	if bit := ModeBitForState(s2pMarDraft); bit != Mode2PMarineDraft {
		t.Fatalf("2P Marine+Draft bit=0x%x, want 0x%x", bit, Mode2PMarineDraft)
	}
	if !ModeMaskMatches(ModeMaskPhaseA, ModeBitForState(s2pMarDraft)) {
		t.Fatalf("Phase A must match 2P Marine+Draft Standard")
	}
	// Redteam #22 enforcement: Peaceful requires BOTH base mode bit AND bit8 (0x100)!
	if bit := ModeBitForState(s2pMarDraftPeace); bit != (Mode2PMarineDraft | ModeBitPeaceful) {
		t.Fatalf("2P Marine+Draft Peaceful bit=0x%x, want 0x%x", bit, Mode2PMarineDraft|ModeBitPeaceful)
	}
	if ModeMaskMatches(ModeMaskPhaseA, ModeBitForState(s2pMarDraftPeace)) {
		t.Fatalf("Phase A (0x001) MUST gate out 2P Marine+Draft Peaceful!")
	}
	for name, st := range map[string]*game.State{
		"2p_nodraft": s2pMarNoDraft,
		"2p_base":    s2pBase,
		"3p_draft":   s3pMarDraft,
		"4p_peace":   s4pBasePeace,
		"1p_solo":    s1pSolo,
	} {
		if ModeMaskMatches(ModeMaskPhaseA, ModeBitForState(st)) {
			t.Fatalf("Phase A must NOT match %s", name)
		}
		if ModeMaskMatches(ModeMaskBootstrap, ModeBitForState(st)) {
			t.Fatalf("Bootstrap (0x0) must NOT match %s", name)
		}
	}

	// Phase B (0x1FF) must match ALL 2P-4P Standard & Peaceful modes, and still reject 1P solo!
	for name, st := range map[string]*game.State{
		"2p_draft":       s2pMarDraft,
		"2p_draft_peace": s2pMarDraftPeace,
		"2p_nodraft":     s2pMarNoDraft,
		"2p_base":        s2pBase,
		"3p_draft":       s3pMarDraft,
		"4p_peace":       s4pBasePeace,
	} {
		if !ModeMaskMatches(ModeMaskAllPhaseB, ModeBitForState(st)) {
			t.Fatalf("Phase B (0x1FF) must match %s", name)
		}
	}
	if ModeBitForState(s1pSolo) != 0 || ModeMaskMatches(ModeMaskAllPhaseB, ModeBitForState(s1pSolo)) {
		t.Fatalf("1P solo must return 0 and NEVER match any ModeMask")
	}
}
