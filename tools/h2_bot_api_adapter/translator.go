package main

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"arknova.training/internal/game"
)

// MatchQuality classifies how a Go Command matched Rust's legal_actions.
type MatchQuality string

const (
	MatchSingleLegal       MatchQuality = "single_legal"
	MatchExact             MatchQuality = "exact"
	MatchRanked            MatchQuality = "ranked"
	MatchTurnPlan          MatchQuality = "turn_plan"
	MatchRelaxed           MatchQuality = "relaxed"
	MatchSemanticFallback  MatchQuality = "semantic_fallback"
	MatchSafeFallback      MatchQuality = "safe_fallback"
)

// MatchCommandToLegal matches a Go game.Command to an index in parsed legal_actions.
// Returns (index, exactFlag, ok). exactFlag=true means exact semantic match (not relaxed housing/boost).
func MatchCommandToLegal(
	cmd game.Command,
	frame string,
	obs *RawObservation,
	parsed []ParsedActionKey,
	seat int,
	goMapID string,
) (int, bool, bool) {
	if len(parsed) == 0 {
		return -1, false, false
	}

	// Cross-frame auxiliary commands (available at turn or certain windows).
	switch cmd.Kind {
	case "harbor":
		if len(cmd.Cards) > 0 {
			for _, p := range parsed {
				if (p.Verb == "harbor" || p.Verb == "sell") && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0] {
					return p.Index, true, true
				}
			}
		}
		return -1, false, false
	case "returnStored":
		for _, p := range parsed {
			if p.Verb == "return_stored" {
				if len(cmd.Cards) == 0 || (len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0]) {
					return p.Index, true, true
				}
			}
		}
		return -1, false, false
	case "useBonus":
		want := goTileToPy(cmd.Choice)
		for _, p := range parsed {
			if p.Verb == "use_track_tile" && len(p.Args) >= 2 && asString(p.Args[1]) == want {
				return p.Index, true, true
			}
		}
		return -1, false, false
	}

	switch frame {
	case "action_draft":
		return matchActionDraft(cmd, parsed)
	case "setup_keep":
		return matchSetupKeep(cmd, parsed)
	case "turn":
		return matchTurnAction(cmd, parsed)
	case "act_build", "free_build", "sponsor_building":
		return matchBuildFrame(cmd, frame, parsed)
	case "act_animals":
		return matchAnimalsFrame(cmd, obs, parsed, seat)
	case "marine_animals_reputation":
		want := "skip"
		if cmd.Choice == "gain" || cmd.Choice == "reputation" {
			want = "reputation"
		}
		return findSoleVerb(parsed, want)
	case "marine_hunter_proof":
		want := "skip"
		if cmd.Choice == "reveal" {
			want = "reveal"
		}
		return findSoleVerb(parsed, want)
	case "sponsors_mode":
		if cmd.Action != "" && cmd.Action != "sponsors" {
			return -1, false, false
		}
		if cmd.Mode == "x" {
			return -1, false, false
		}
		want := "sponsor_play_mode"
		if cmd.Mode == "money" {
			want = "sponsor_money_mode"
		}
		return findSoleVerb(parsed, want)
	case "act_sponsors", "paid_sponsor":
		return matchSponsorsFrame(cmd, obs, parsed)
	case "sponsors_extra_before", "sponsors_extra_after":
		return matchSponsorsExtraFrame(cmd, parsed)
	case "act_cards":
		return matchCardsFrame(cmd, parsed)
	case "cards_variant_clever":
		return matchCardsCleverFrame(cmd, parsed)
	case "act_association":
		return matchAssociationFrame(cmd, obs, parsed, seat, goMapID)
	case "discard_hand":
		return matchDiscardHand(cmd, parsed)
	case "discard_final":
		return matchDiscardFinal(cmd, parsed)
	case "upgrade", "upgrade_or_worker":
		return matchUpgradeOrWorker(cmd, parsed)
	case "conservation_tile":
		return matchConservationTile(cmd, parsed)
	case "ab_snap":
		return matchAbSnap(cmd, parsed)
	case "take_card", "marine_take_in_range":
		return matchTakeInRange(cmd, parsed)
	case "ab_hunter":
		if len(cmd.Cards) > 0 {
			for _, p := range parsed {
				if p.Verb == "take" && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0] {
					return p.Index, true, true
				}
			}
		}
		return findAnyVerb(parsed, "skip", "done")
	case "ab_pick":
		if len(cmd.Cards) > 0 {
			for _, p := range parsed {
				if p.Verb == "pick" && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0] {
					return p.Index, true, true
				}
			}
		}
		return -1, false, false
	case "ab_resist":
		cid := cmd.Choice
		if len(cmd.Cards) > 0 {
			cid = cmd.Cards[0]
		}
		for _, p := range parsed {
			if p.Verb == "keep" && len(p.Args) >= 2 && asString(p.Args[1]) == cid {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "ab_project":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		want := cmd.Choice
		if want == "" && len(cmd.Cards) > 0 {
			want = cmd.Cards[0]
		}
		for _, p := range parsed {
			if p.Verb == "take" && len(p.Args) >= 2 && asString(p.Args[1]) == want {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "clever":
		act := cmd.Target
		if act == "" {
			act = cmd.Choice
		}
		if act == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		for _, p := range parsed {
			if p.Verb == "clever" && len(p.Args) >= 2 && asString(p.Args[1]) == act {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "place_multiplier":
		act := cmd.Target
		if act == "" {
			act = cmd.Choice
		}
		for _, p := range parsed {
			if p.Verb == "multiplier" && len(p.Args) >= 2 && asString(p.Args[1]) == act {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "gain_partner_zoo":
		val := cmd.Choice
		if val == "" {
			val = cmd.Target
		}
		for _, p := range parsed {
			if p.Verb == "partner_zoo" && len(p.Args) >= 2 && asString(p.Args[1]) == val {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "gain_university":
		val := cmd.Choice
		if val == "" {
			val = cmd.Target
		}
		want := goUniToPy(val)
		for _, p := range parsed {
			if p.Verb == "university" && len(p.Args) >= 2 && asString(p.Args[1]) == want {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "marine_digging", "ab_dig", "map_rescue_digging":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		if cmd.Choice == "hand" && len(cmd.Cards) > 0 {
			for _, p := range parsed {
				if p.Verb == "discard_hand" && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0] {
					return p.Index, true, true
				}
			}
		}
		if cmd.Choice == "display" && len(cmd.Slots) > 0 {
			for _, p := range parsed {
				if p.Verb == "discard_display" && len(p.Args) >= 2 {
					if sl, ok := asInt(p.Args[1]); ok && sl == cmd.Slots[0] {
						return p.Index, true, true
					}
				}
			}
		}
		return -1, false, false
	case "marine_return_worker":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		t := cmd.Target
		if t == "" {
			t = cmd.Choice
		}
		want := goTaskToPy(t)
		for _, p := range parsed {
			if p.Verb == "return_worker" && len(p.Args) >= 2 && asString(p.Args[1]) == want {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "marine_adapt", "marine_pouch", "marine_glide", "marine_shark_attack":
		return matchCardSetVerb(cmd, parsed, map[string]string{
			"marine_adapt":        "adapt",
			"marine_pouch":        "tuck",
			"marine_glide":        "glide",
			"marine_shark_attack": "shark_attack",
		}[frame])
	case "ab_pouch", "ab_sun", "sell":
		wantVerb := "tuck"
		if frame != "ab_pouch" {
			wantVerb = "sell"
		}
		if cmd.Choice == "skip" || cmd.Choice == "finish" || len(cmd.Cards) == 0 {
			return findAnyVerb(parsed, "done", "skip")
		}
		for _, p := range parsed {
			if p.Verb == wantVerb && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0] {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "marine_mark":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		if len(cmd.Slots) > 0 {
			for _, p := range parsed {
				if p.Verb == "mark" && len(p.Args) >= 2 {
					if sl, ok := asInt(p.Args[1]); ok && sl == cmd.Slots[0] {
						return p.Index, true, true
					}
				}
			}
		}
		return -1, false, false
	case "marine_trade":
		switch cmd.Choice {
		case "xForMoney", "x_for_money":
			return findSoleVerb(parsed, "x_for_money")
		case "moneyForX", "money_for_x":
			return findSoleVerb(parsed, "money_for_x")
		case "skip":
			return findSoleVerb(parsed, "skip")
		}
		return -1, false, false
	case "marine_sawing":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		if len(cmd.Enclosures) > 0 {
			bid := cmd.Enclosures[0] - 1
			if fp, ok := buildingFootprint(obs, seat, bid); ok {
				for _, p := range parsed {
					if p.Verb == "sawing" && len(p.Args) >= 2 && footprintFromAny(p.Args[1]) == fp {
						return p.Index, true, true
					}
				}
			}
		}
		return -1, false, false
	case "marine_glide_reward":
		return findSoleVerb(parsed, cmd.Choice)
	case "marine_scuba", "marine_sponsor_pets":
		if cmd.Choice == "skip" || cmd.Choice == "finish" {
			return findAnyVerb(parsed, "skip", "done")
		}
		if len(cmd.Cards) > 0 {
			for _, p := range parsed {
				if p.Verb == "take" && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0] {
					return p.Index, true, true
				}
			}
		}
		return -1, false, false
	case "marine_symbiosis":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		if parts := strings.SplitN(cmd.Choice, ":", 2); len(parts) == 2 {
			for _, p := range parsed {
				if p.Verb == "copy" && len(p.Args) >= 3 && asString(p.Args[1]) == parts[0] && asString(p.Args[2]) == parts[1] {
					return p.Index, true, true
				}
			}
		}
		return -1, false, false
	case "marine_sponsor_waza", "waza_kind":
		for _, p := range parsed {
			if p.Verb == "kind" && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Choice {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "marine_sponsor_donate":
		if cmd.Choice == "donate" || cmd.Donate {
			return findSoleVerb(parsed, "donate")
		}
		return findSoleVerb(parsed, "skip")
	case "marine_sponsor_expedition":
		if cmd.Choice == "diving" || cmd.Choice == "dive" {
			return findAnyVerb(parsed, "dive", "diving")
		}
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		if len(cmd.Cards) > 0 {
			for _, p := range parsed {
				if (p.Verb == "discard_person" || p.Verb == "discard") && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0] {
					return p.Index, true, true
				}
			}
		}
		return -1, false, false
	case "marine_sponsor_expand":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		if len(cmd.Enclosures) > 0 && len(cmd.Cells) > 0 {
			bid := cmd.Enclosures[0] - 1
			fp := footprintFromHexes(cmd.Cells[:1])
			for _, p := range parsed {
				if p.Verb == "expand_enclosure" && len(p.Args) >= 3 {
					if b, ok := asInt(p.Args[1]); ok && b == bid && footprintFromAny(p.Args[2]) == fp {
						return p.Index, true, true
					}
				}
			}
		}
		return -1, false, false
	case "marine_university_search":
		if cmd.Choice == "search" {
			return findSoleVerb(parsed, "search")
		}
		return findSoleVerb(parsed, "skip")
	case "map_store_card":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		if len(cmd.Cards) > 0 {
			for _, p := range parsed {
				if p.Verb == "store_card" && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0] {
					return p.Index, true, true
				}
			}
		}
		return -1, false, false
	case "map_continent_reward":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		for _, p := range parsed {
			if p.Verb == "claim_continent" && len(p.Args) >= 3 && asString(p.Args[1]) == cmd.Target && asString(p.Args[2]) == cmd.Choice {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "map_rescue_animal":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		cid := cmd.Choice
		if cid == "" && len(cmd.Cards) > 0 {
			cid = cmd.Cards[0]
		}
		for _, p := range parsed {
			if p.Verb == "rescue" && len(p.Args) >= 2 && asString(p.Args[1]) == cid {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "extra_action":
		if cmd.Choice == "skip" || cmd.Choice == "finish" {
			return findSoleVerb(parsed, "skip")
		}
		return matchTurnAction(cmd, parsed)
	case "multiplier_repeat":
		if cmd.Choice == "skip" || cmd.Choice == "finish" {
			return findSoleVerb(parsed, "skip")
		}
		if idx, exact, ok := findSoleVerb(parsed, "repeat"); ok {
			return idx, exact, true
		}
		// Marine multiplier repeat uses ["act", action, boost, ...]
		return matchTurnAction(cmd, parsed)
	case "archaeologist_bonus":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		var fp string
		if len(cmd.Cells) > 0 {
			fp = footprintFromHexes(cmd.Cells[:1])
		} else if parts := strings.SplitN(cmd.Choice, ",", 2); len(parts) == 2 {
			q, e1 := strconv.Atoi(strings.TrimSpace(parts[0]))
			r, e2 := strconv.Atoi(strings.TrimSpace(parts[1]))
			if e1 == nil && e2 == nil {
				fp = footprintFromHexes([]game.Hex{{Q: q, R: r}})
			}
		}
		if fp != "" {
			for _, p := range parsed {
				if p.Verb == "copy_uncovered_bonus" && len(p.Args) >= 2 && footprintFromAny(p.Args[1]) == fp {
					return p.Index, true, true
				}
			}
		}
		return -1, false, false
	case "move_aquarium":
		if cmd.Choice == "skip" || cmd.Choice == "finish" {
			return findAnyVerb(parsed, "skip", "done")
		}
		if len(cmd.Cards) > 0 {
			return matchMigrateAquarium(cmd, parsed)
		}
		return -1, false, false
	case "move_animals":
		if cmd.Choice == "skip" || cmd.Choice == "finish" {
			return findAnyVerb(parsed, "skip", "done")
		}
		if len(cmd.Cards) > 0 {
			for _, p := range parsed {
				if p.Verb == "move" && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Cards[0] {
					return p.Index, true, true
				}
			}
		}
		return -1, false, false
	case "ab_boost":
		for _, p := range parsed {
			if p.Verb == "boost" && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Choice {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "ab_pilfer_pick", "ab_hypnosis_pick":
		if cmd.Choice == "skip" {
			return findSoleVerb(parsed, "skip")
		}
		for _, p := range parsed {
			if p.Verb == "target" && len(p.Args) >= 2 && asString(p.Args[1]) == cmd.Choice {
				return p.Index, true, true
			}
		}
		return -1, false, false
	case "ab_pilfer":
		return findSoleVerb(parsed, cmd.Choice)
	case "okapi_stable":
		if cmd.Choice == "skip" || cmd.Choice == "no" {
			return findSoleVerb(parsed, "no")
		}
		if len(cmd.Cards) > 0 || cmd.Choice == "yes" {
			return findSoleVerb(parsed, "yes")
		}
		return -1, false, false
	}

	// Generic last-chance exact sole-verb match (e.g. ["skip"], ["done"], ["yes"], ["no"]).
	if cmd.Choice != "" {
		return findSoleVerb(parsed, cmd.Choice)
	}
	return -1, false, false
}

func matchActionDraft(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	if len(cmd.Cards) == 1 {
		want := cmd.Cards[0]
		for _, p := range parsed {
			if p.Verb == "draft" && len(p.Args) == 2 && asString(p.Args[1]) == want {
				return p.Index, true, true
			}
		}
	} else if len(cmd.Cards) == 2 {
		want := sortedStrings(cmd.Cards)
		for _, p := range parsed {
			if p.Verb == "draft" && len(p.Args) == 3 {
				got := sortedStrings([]string{asString(p.Args[1]), asString(p.Args[2])})
				if got[0] == want[0] && got[1] == want[1] {
					return p.Index, true, true
				}
			}
		}
	}
	return -1, false, false
}

func matchSetupKeep(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	if len(cmd.Cards) == 0 {
		return -1, false, false
	}
	want := sortedStrings(cmd.Cards)
	bestIdx := -1
	bestOverlap := -1
	for _, p := range parsed {
		if p.Verb != "keep" || len(p.Args) != 1+len(want) {
			continue
		}
		got := make([]string, len(p.Args)-1)
		for i := 1; i < len(p.Args); i++ {
			got[i-1] = asString(p.Args[i])
		}
		sort.Strings(got)
		if slicesEqual(got, want) {
			return p.Index, true, true
		}
		ov := stringOverlap(got, want)
		if ov > bestOverlap {
			bestOverlap = ov
			bestIdx = p.Index
		}
	}
	if bestIdx >= 0 && bestOverlap >= max(1, len(want)-1) {
		return bestIdx, false, true
	}
	return -1, false, false
}

func matchTurnAction(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	act := cmd.Action
	if act == "" {
		// In repeatAction, Go clears cmd.Action; infer from first legal "act" option.
		for _, p := range parsed {
			if p.Verb == "act" && len(p.Args) >= 2 {
				act = asString(p.Args[1])
				break
			}
		}
	}
	if act == "" {
		return -1, false, false
	}
	if cmd.Mode == "x" {
		for _, p := range parsed {
			if p.Verb == "xtoken" && len(p.Args) >= 2 && asString(p.Args[1]) == act {
				return p.Index, true, true
			}
		}
		return -1, false, false
	}

	// Exact (action, boost, discardBoost) match.
	for _, p := range parsed {
		if p.Verb != "act" || len(p.Args) < 3 || asString(p.Args[1]) != act {
			continue
		}
		boost, ok := asInt(p.Args[2])
		if !ok || boost != cmd.Boost {
			continue
		}
		if cmd.DiscardBoost == "" {
			if len(p.Args) == 3 {
				return p.Index, true, true
			}
		} else {
			if len(p.Args) >= 4 && asString(p.Args[len(p.Args)-1]) == cmd.DiscardBoost {
				return p.Index, true, true
			}
		}
	}
	// Relaxed match: same action with closest legal boost (when minor rule delta shifts min boost by 1).
	bestIdx := -1
	bestDiff := 99
	for _, p := range parsed {
		if p.Verb != "act" || len(p.Args) < 3 || asString(p.Args[1]) != act {
			continue
		}
		if cmd.DiscardBoost == "" && len(p.Args) > 3 {
			continue
		}
		boost, ok := asInt(p.Args[2])
		if !ok {
			continue
		}
		diff := absInt(boost - cmd.Boost)
		if diff < bestDiff {
			bestDiff = diff
			bestIdx = p.Index
		}
	}
	if bestIdx >= 0 && bestDiff <= 1 {
		return bestIdx, false, true
	}
	return -1, false, false
}

func matchBuildFrame(cmd game.Command, frame string, parsed []ParsedActionKey) (int, bool, bool) {
	if cmd.Choice == "finish" || cmd.Choice == "skip" {
		return findAnyVerb(parsed, "done", "skip")
	}

	var wantKind string
	var wantFP string
	var wantVerb string

	if cmd.Choice == "extraBuilding" && len(cmd.Buildings) > 0 {
		wantVerb = "build_extra"
		wantKind = normGoBuildingToRust(cmd.Buildings[0].Kind)
		wantFP = footprintFromHexes(cmd.Buildings[0].Cells)
	} else if frame == "act_build" && cmd.Target != "" && len(cmd.Cells) > 0 {
		wantVerb = "engineer"
		wantKind = normGoBuildingToRust(strings.SplitN(cmd.Target, ":", 2)[0])
		wantFP = footprintFromHexes(cmd.Cells)
	} else if len(cmd.Buildings) > 0 {
		wantKind = normGoBuildingToRust(cmd.Buildings[0].Kind)
		wantFP = footprintFromHexes(cmd.Buildings[0].Cells)
	} else if len(cmd.Cells) > 0 {
		if cmd.Target != "" {
			wantKind = normGoBuildingToRust(strings.SplitN(cmd.Target, ":", 2)[0])
		}
		wantFP = footprintFromHexes(cmd.Cells)
	} else {
		return -1, false, false
	}

	// Pass 1: exact verb (if specified) + kind + footprint.
	for _, p := range parsed {
		if wantVerb != "" && p.Verb != wantVerb {
			continue
		}
		if p.Verb == "place" && len(p.Args) == 2 {
			if footprintFromAny(p.Args[1]) == wantFP {
				return p.Index, true, true
			}
			continue
		}
		if (p.Verb == "build" || p.Verb == "build_extra" || p.Verb == "engineer" || p.Verb == "place") && len(p.Args) >= 4 {
			gotKind := normGoBuildingToRust(asString(p.Args[1]))
			if wantKind != "" && gotKind != wantKind {
				continue
			}
			if footprintFromAny(p.Args[3]) == wantFP {
				return p.Index, true, true
			}
		}
	}

	// Pass 2 (relaxed): same building kind & size, highest cell overlap.
	wantSize := 0
	if len(cmd.Buildings) > 0 {
		wantSize = len(cmd.Buildings[0].Cells)
	} else {
		wantSize = len(cmd.Cells)
	}
	bestIdx := -1
	bestScore := -1
	wantCells := parseFootprintCells(wantFP)
	for _, p := range parsed {
		if wantVerb != "" && p.Verb != wantVerb {
			continue
		}
		if (p.Verb == "build" || p.Verb == "build_extra" || p.Verb == "engineer" || p.Verb == "place") && len(p.Args) >= 4 {
			gotKind := normGoBuildingToRust(asString(p.Args[1]))
			gotSize, _ := asInt(p.Args[2])
			if wantKind != "" && gotKind != wantKind {
				continue
			}
			if wantSize > 0 && gotSize != wantSize {
				continue
			}
			ov := cellOverlap(wantCells, parseFootprintCells(footprintFromAny(p.Args[3])))
			if ov > bestScore {
				bestScore = ov
				bestIdx = p.Index
			}
		}
	}
	if bestIdx >= 0 {
		return bestIdx, false, true
	}
	return -1, false, false
}

func matchAnimalsFrame(cmd game.Command, obs *RawObservation, parsed []ParsedActionKey, seat int) (int, bool, bool) {
	if cmd.Choice == "finish" || cmd.Choice == "skip" {
		return findAnyVerb(parsed, "done", "skip")
	}
	// Waza small display take.
	if len(cmd.Slots) > 0 {
		for _, p := range parsed {
			if p.Verb == "take_small" && len(p.Args) >= 2 {
				if sl, ok := asInt(p.Args[1]); ok && sl == cmd.Slots[0] {
					return p.Index, true, true
				}
			}
		}
	}
	if len(cmd.Cards) == 0 {
		return findAnyVerb(parsed, "done", "skip")
	}
	cid := cmd.Cards[0]

	// Check take_small by card ID.
	dispSlot := findDisplaySlot(obs, cid)
	if dispSlot >= 0 {
		for _, p := range parsed {
			if p.Verb == "take_small" && len(p.Args) >= 2 {
				if sl, ok := asInt(p.Args[1]); ok && sl == dispSlot {
					return p.Index, true, true
				}
			}
		}
	}

	// Collect all legal options targeting this animal card.
	var cands []ParsedActionKey
	for _, p := range parsed {
		if len(p.Args) < 3 {
			continue
		}
		if (p.Verb == "play" || p.Verb == "aquarium_play") && asString(p.Args[1]) == cid {
			cands = append(cands, p)
		} else if (p.Verb == "play_display" || p.Verb == "aquarium_play_display") && dispSlot >= 0 {
			if sl, ok := asInt(p.Args[1]); ok && sl == dispSlot {
				cands = append(cands, p)
			}
		}
	}
	if len(cands) == 0 {
		return -1, false, false
	}

	targetBID := -1
	if len(cmd.Enclosures) > 0 {
		targetBID = cmd.Enclosures[0] - 1
	}
	hasAlloc := len(cmd.Allocation) > 0
	wantAlloc := normAllocPairs(cmd.Allocation)
	var allocBIDs []int
	for k := range cmd.Allocation {
		allocBIDs = append(allocBIDs, k-1)
	}
	waiverReq := ""
	if cmd.AnimalWaiver {
		waiverReq = cmd.AnimalWaiverRequirement
	}
	camoSrc := cmd.Camouflage
	camoReq := ""
	if camoSrc != "" {
		camoReq = cmd.IgnoreRequirement
	}

	matchesMods := func(mods []any) bool {
		modStrs := make([]string, len(mods))
		for i, m := range mods {
			modStrs[i] = asString(m)
		}
		hasExtraPay := containsStr(modStrs, "extra_payment")
		if cmd.AnimalExtraPayment != hasExtraPay {
			return false
		}
		hasWaiver := containsStr(modStrs, "variant_waiver")
		if waiverReq != "" {
			if !containsPair(modStrs, "variant_waiver", waiverReq) {
				return false
			}
		} else if hasWaiver {
			return false
		}
		if camoSrc != "" && camoReq != "" {
			if !containsPair(modStrs, camoSrc, camoReq) {
				return false
			}
		}
		hasIgnore := containsStr(modStrs, "ignore_animal_requirements_3")
		if cmd.UseBonus == "ignore_animal_requirements_3" {
			if !hasIgnore {
				return false
			}
		} else if hasIgnore {
			return false
		}
		return true
	}

	// Pass 1: exact housing + exact modifiers.
	for _, p := range cands {
		if !matchesMods(p.Args[3:]) {
			continue
		}
		isAq := strings.HasPrefix(p.Verb, "aquarium_")
		if cmd.Mode == "flock" {
			if !isAq {
				if bid, ok := asInt(p.Args[2]); ok && isBuildingOccupied(obs, seat, bid) {
					return p.Index, true, true
				}
			}
		} else if hasAlloc {
			if isAq {
				if allocFromAny(p.Args[2]) == wantAlloc {
					return p.Index, true, true
				}
			} else if len(allocBIDs) == 1 {
				if bid, ok := asInt(p.Args[2]); ok && bid == allocBIDs[0] {
					return p.Index, true, true
				}
			}
		} else if targetBID >= 0 {
			if !isAq {
				if bid, ok := asInt(p.Args[2]); ok && bid == targetBID {
					return p.Index, true, true
				}
			}
		} else {
			return p.Index, true, true
		}
	}

	// Pass 2 (relaxed): same animal + exact modifiers, any legal housing.
	for _, p := range cands {
		if matchesMods(p.Args[3:]) {
			return p.Index, false, true
		}
	}
	// Pass 3 (relaxed): same animal card.
	return cands[0].Index, false, true
}

func matchSponsorsFrame(cmd game.Command, obs *RawObservation, parsed []ParsedActionKey) (int, bool, bool) {
	if cmd.Mode == "money" {
		return findSoleVerb(parsed, "break")
	}
	if cmd.Choice == "finish" || cmd.Choice == "skip" {
		return findAnyVerb(parsed, "done", "skip", "break")
	}
	if len(cmd.Cards) == 0 {
		return findAnyVerb(parsed, "done", "skip", "break")
	}
	cid := cmd.Cards[0]
	dispSlot := findDisplaySlot(obs, cid)

	matchDisc := func(p ParsedActionKey) bool {
		hasDisc := len(p.Args) > 2 && asString(p.Args[2]) == "sponsor_discount"
		return hasDisc == cmd.SponsorDiscount
	}

	for _, p := range parsed {
		if p.Verb == "play" && len(p.Args) >= 2 && asString(p.Args[1]) == cid && matchDisc(p) {
			return p.Index, true, true
		}
		if p.Verb == "play_display" && len(p.Args) >= 2 && dispSlot >= 0 {
			if sl, ok := asInt(p.Args[1]); ok && sl == dispSlot && matchDisc(p) {
				return p.Index, true, true
			}
		}
	}
	// Relaxed: ignore sponsorDiscount mismatch if card is playable.
	for _, p := range parsed {
		if p.Verb == "play" && len(p.Args) >= 2 && asString(p.Args[1]) == cid {
			return p.Index, false, true
		}
		if p.Verb == "play_display" && len(p.Args) >= 2 && dispSlot >= 0 {
			if sl, ok := asInt(p.Args[1]); ok && sl == dispSlot {
				return p.Index, false, true
			}
		}
	}
	return -1, false, false
}

func matchSponsorsExtraFrame(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	if cmd.Choice == "skip" || cmd.Choice == "finish" {
		return findSoleVerb(parsed, "skip")
	}
	// Sponsors 1 exchanges
	switch cmd.Choice {
	case "xToMoney", "x_for_money":
		return findSoleVerb(parsed, "x_for_money")
	case "moneyToX", "money_for_x":
		return findSoleVerb(parsed, "money_for_x")
	case "xToReputation", "x_for_reputation":
		return findSoleVerb(parsed, "x_for_reputation")
	case "moneyToReputation", "money_for_reputation":
		return findSoleVerb(parsed, "money_for_reputation")
	}
	if len(cmd.Discard) > 0 {
		disc := cmd.Discard[0]
		if cmd.Choice == "discount" {
			for _, p := range parsed {
				if p.Verb == "sponsor_discard_coupon" && len(p.Args) >= 2 && asString(p.Args[1]) == disc {
					return p.Index, true, true
				}
			}
		}
		if cmd.Choice == "money" {
			for _, p := range parsed {
				if p.Verb == "sponsor_discard_money" && len(p.Args) >= 2 && asString(p.Args[1]) == disc {
					return p.Index, true, true
				}
			}
		}
		if len(cmd.Cards) > 0 {
			for _, p := range parsed {
				if p.Verb == "sponsor_discard_play" && len(p.Args) >= 3 && asString(p.Args[1]) == disc && asString(p.Args[2]) == cmd.Cards[0] {
					return p.Index, true, true
				}
			}
		}
		if len(cmd.Slots) > 0 {
			for _, p := range parsed {
				if p.Verb == "sponsor_discard_snap" && len(p.Args) >= 3 && asString(p.Args[1]) == disc {
					if sl, ok := asInt(p.Args[2]); ok && sl == cmd.Slots[0] {
						return p.Index, true, true
					}
				}
			}
		}
		for _, p := range parsed {
			if p.Verb == "sponsor_discard_snap" && len(p.Args) == 2 && asString(p.Args[1]) == disc {
				return p.Index, true, true
			}
		}
	}
	return -1, false, false
}

func matchCardsFrame(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	if cmd.Action != "" && cmd.Action != "cards" {
		return -1, false, false
	}
	if cmd.Mode == "x" {
		return -1, false, false
	}
	if cmd.Choice == "deck" || cmd.Choice == "deckRemaining" {
		return findSoleVerb(parsed, "deck")
	}
	if cmd.Mode == "snap" && len(cmd.Slots) > 0 {
		if len(cmd.Slots) == 2 {
			a, b := cmd.Slots[0], cmd.Slots[1]
			if a > b {
				a, b = b, a
			}
			for _, p := range parsed {
				if p.Verb == "snap_two" && len(p.Args) >= 3 {
					s1, ok1 := asInt(p.Args[1])
					s2, ok2 := asInt(p.Args[2])
					if ok1 && ok2 && ((s1 == a && s2 == b) || (s1 == b && s2 == a)) {
						return p.Index, true, true
					}
				}
			}
		}
		for _, p := range parsed {
			if p.Verb == "snap" && len(p.Args) >= 2 {
				if sl, ok := asInt(p.Args[1]); ok && sl == cmd.Slots[0] {
					return p.Index, true, true
				}
			}
		}
	}
	if len(cmd.Slots) > 0 {
		for _, p := range parsed {
			if (p.Verb == "display" || p.Verb == "snap") && len(p.Args) >= 2 {
				if sl, ok := asInt(p.Args[1]); ok && sl == cmd.Slots[0] {
					return p.Index, true, true
				}
			}
		}
	}
	if cmd.Mode == "draw" || (len(cmd.Slots) == 0 && cmd.Choice == "") {
		return findSoleVerb(parsed, "deck")
	}
	return -1, false, false
}

func matchCardsCleverFrame(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	if cmd.Choice == "skip" {
		return findSoleVerb(parsed, "skip")
	}
	if cmd.Choice == "pay" {
		return findSoleVerb(parsed, "pay")
	}
	act := cmd.Target
	if act == "" && cmd.Choice != "move" {
		act = cmd.Choice
	}
	if act != "" {
		for _, p := range parsed {
			if p.Verb == "clever" && len(p.Args) >= 2 && asString(p.Args[1]) == act {
				return p.Index, true, true
			}
		}
	}
	return -1, false, false
}

func matchAssociationFrame(cmd game.Command, obs *RawObservation, parsed []ParsedActionKey, seat int, goMapID string) (int, bool, bool) {
	if cmd.Choice == "finish" || cmd.Choice == "skip" {
		return findAnyVerb(parsed, "done", "skip")
	}
	if cmd.Choice == "takeCard" {
		return findSoleVerb(parsed, "take_card_instead")
	}
	if cmd.Choice == "determination" || cmd.Mode == "determination" {
		return findSoleVerb(parsed, "determination")
	}
	if (cmd.Choice == "donate" || cmd.Donate) && len(cmd.Tasks) == 0 {
		return findSoleVerb(parsed, "donate")
	}
	if len(cmd.Tasks) == 0 {
		return findAnyVerb(parsed, "done", "skip")
	}

	t := cmd.Tasks[0]
	extraW := t.ExtraWorkers
	switch t.Kind {
	case "reputation":
		for _, p := range parsed {
			base, ew := stripExtraWorkers(p.Args)
			if len(base) == 1 && asString(base[0]) == "reputation" && ew == extraW {
				return p.Index, true, true
			}
		}
	case "partner", "partner_zoo":
		for _, p := range parsed {
			base, ew := stripExtraWorkers(p.Args)
			if len(base) == 2 && asString(base[0]) == "partner_zoo" && asString(base[1]) == t.Target && ew == extraW {
				return p.Index, true, true
			}
		}
	case "university":
		wantU := goUniToPy(t.Target)
		for _, p := range parsed {
			base, ew := stripExtraWorkers(p.Args)
			if len(base) == 2 && asString(base[0]) == "university" && asString(base[1]) == wantU && ew == extraW {
				return p.Index, true, true
			}
		}
	case "hire":
		for _, p := range parsed {
			base, ew := stripExtraWorkers(p.Args)
			if len(base) >= 1 && asString(base[0]) == "hire_worker" && ew == extraW {
				return p.Index, true, true
			}
		}
	case "project", "release":
		return matchAssociationProject(cmd, t, obs, parsed, seat, goMapID)
	}
	return -1, false, false
}

func matchAssociationProject(cmd game.Command, t game.Task, obs *RawObservation, parsed []ParsedActionKey, seat int, goMapID string) (int, bool, bool) {
	wantPos := t.Tier + 1
	dispSlot := findDisplaySlot(obs, t.Target)
	turnsTaken := 0
	for _, pl := range obs.Players {
		if pl.Idx == seat {
			turnsTaken = pl.TurnsTaken
			break
		}
	}

	var cands []ParsedActionKey
	for _, p := range parsed {
		base, ew := stripExtraWorkers(p.Args)
		if ew != t.ExtraWorkers || len(base) < 4 {
			continue
		}
		verb := asString(base[0])
		isProjVerb := verb == "support" || verb == "play_project" || verb == "play_project_display" ||
			verb == "release" || verb == "play_release" || verb == "play_release_display"
		if !isProjVerb {
			continue
		}
		pidOK := asString(base[1]) == t.Target
		if !pidOK && strings.HasSuffix(verb, "_display") && dispSlot >= 0 {
			if sl, ok := asInt(base[1]); ok && sl == dispSlot {
				pidOK = true
			}
		}
		if !pidOK {
			continue
		}
		pos, ok := asInt(base[2])
		if !ok || pos != wantPos {
			continue
		}
		isRel := verb == "release" || verb == "play_release" || verb == "play_release_display"
		if isRel && t.Animal != "" {
			if !argsContainString(base[4:], t.Animal) {
				continue
			}
		}
		if cmd.UseBonus != "" && !argsContainString(base[4:], cmd.UseBonus) {
			continue
		}
		allTokensOK := true
		for _, tk := range cmd.SpendCardTokens {
			if !argsContainString(base[4:], "token:"+tk) && !argsContainString(base[4:], tk) {
				allTokensOK = false
				break
			}
		}
		if !allTokensOK {
			continue
		}
		cands = append(cands, p)
	}

	if len(cands) == 0 {
		return -1, false, false
	}

	// If Go specified release source enclosure/allocation, prefer candidates matching it.
	if len(cmd.Enclosures) > 0 || len(cmd.SourceAllocation) > 0 {
		wantOrd := -1
		if len(cmd.Enclosures) > 0 {
			wantOrd = cmd.Enclosures[0] - 1
		}
		wantAlloc := normAllocPairs(cmd.SourceAllocation)
		var filtered []ParsedActionKey
		for _, p := range cands {
			base, _ := stripExtraWorkers(p.Args)
			if matchReleaseSource(base, wantOrd, wantAlloc) {
				filtered = append(filtered, p)
			}
		}
		if len(filtered) > 0 {
			cands = filtered
		}
	}

	// Pick the best cube token (base[3]) deterministically using map projectCubeBonuses.
	best := cands[0]
	bestScore := -1e9
	for _, p := range cands {
		tokIdx, _ := asInt(p.Args[3])
		sc := scoreProjectCubeBonus(goMapID, tokIdx, turnsTaken)
		if sc > bestScore {
			bestScore = sc
			best = p
		}
	}
	return best.Index, true, true
}

func matchDiscardHand(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	for _, cid := range cmd.Cards {
		for _, p := range parsed {
			if p.Verb == "discard" && len(p.Args) >= 2 && asString(p.Args[1]) == cid {
				return p.Index, true, true
			}
		}
	}
	return -1, false, false
}

func matchDiscardFinal(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	want := cmd.Choice
	if want == "" && len(cmd.Cards) > 0 {
		want = cmd.Cards[0]
	}
	for _, p := range parsed {
		if p.Verb == "discard_final" && len(p.Args) >= 2 && asString(p.Args[1]) == want {
			return p.Index, true, true
		}
	}
	return -1, false, false
}

func matchUpgradeOrWorker(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	if cmd.Choice == "worker" {
		return findSoleVerb(parsed, "worker")
	}
	act := cmd.Target
	if act == "" || act == "upgrade" {
		act = cmd.Choice
	}
	for _, p := range parsed {
		if p.Verb == "upgrade" && len(p.Args) >= 2 && asString(p.Args[1]) == act {
			return p.Index, true, true
		}
	}
	return -1, false, false
}

func matchConservationTile(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	if cmd.Choice == "money" || cmd.Choice == "appeal" {
		return findSoleVerb(parsed, cmd.Choice)
	}
	want := goTileToPy(cmd.Choice)
	for _, p := range parsed {
		if p.Verb == "tile" && len(p.Args) >= 2 && asString(p.Args[1]) == want {
			return p.Index, true, true
		}
	}
	return -1, false, false
}

func matchAbSnap(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	if cmd.Choice == "refill" {
		return findSoleVerb(parsed, "replenish")
	}
	if cmd.Choice == "skip" || cmd.Choice == "finish" {
		return findAnyVerb(parsed, "skip", "done")
	}
	if len(cmd.Slots) > 0 {
		for _, p := range parsed {
			if p.Verb == "take" && len(p.Args) >= 2 {
				if sl, ok := asInt(p.Args[1]); ok && sl == cmd.Slots[0] {
					return p.Index, true, true
				}
			}
		}
	}
	return -1, false, false
}

func matchTakeInRange(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	if cmd.Choice == "deck" || len(cmd.Slots) == 0 {
		return findSoleVerb(parsed, "deck")
	}
	for _, p := range parsed {
		if p.Verb == "display" && len(p.Args) >= 2 {
			if sl, ok := asInt(p.Args[1]); ok && sl == cmd.Slots[0] {
				return p.Index, true, true
			}
		}
	}
	return -1, false, false
}

func matchCardSetVerb(cmd game.Command, parsed []ParsedActionKey, verb string) (int, bool, bool) {
	if cmd.Choice == "skip" || cmd.Choice == "finish" || len(cmd.Cards) == 0 {
		if idx, exact, ok := findAnyVerb(parsed, "skip", "done"); ok {
			return idx, exact, true
		}
		for _, p := range parsed {
			if p.Verb == verb && len(p.Args) == 1 {
				return p.Index, true, true
			}
		}
		return -1, false, false
	}
	want := sortedStrings(cmd.Cards)
	for _, p := range parsed {
		if p.Verb != verb || len(p.Args) != 1+len(want) {
			continue
		}
		got := make([]string, len(want))
		for i := 1; i < len(p.Args); i++ {
			got[i-1] = asString(p.Args[i])
		}
		sort.Strings(got)
		if slicesEqual(got, want) {
			return p.Index, true, true
		}
	}
	// Relaxed: single-card match if multi-card set differs slightly.
	for _, p := range parsed {
		if p.Verb == verb && len(p.Args) >= 2 && argsContainString(p.Args[1:], cmd.Cards[0]) {
			return p.Index, false, true
		}
	}
	return -1, false, false
}

func matchMigrateAquarium(cmd game.Command, parsed []ParsedActionKey) (int, bool, bool) {
	cid := cmd.Cards[0]
	wantTarget := normAllocPairs(cmd.Allocation)
	wantSrc := normAllocPairs(cmd.SourceAllocation)
	var cands []ParsedActionKey
	for _, p := range parsed {
		if p.Verb == "migrate_aquarium" && len(p.Args) >= 4 && asString(p.Args[1]) == cid {
			cands = append(cands, p)
		}
	}
	if len(cands) == 0 {
		return -1, false, false
	}
	for _, p := range cands {
		if wantTarget != "" && allocFromAny(p.Args[3]) != wantTarget {
			continue
		}
		if wantSrc != "" && allocFromAny(p.Args[2]) != wantSrc {
			continue
		}
		return p.Index, true, true
	}
	return cands[0].Index, false, true
}

// SemanticFallback provides a deterministic, domain-aware legal chooser when
// a frame is a Rust-only micro-ordering step (e.g. token break income order,
// marine_reef_order, marine_project_reward_order) or an unmapped edge action.
func SemanticFallback(frame string, obs *RawObservation, parsed []ParsedActionKey, seat int, goMapID string) (int, MatchQuality) {
	if len(parsed) == 0 {
		return 0, MatchSafeFallback
	}
	switch frame {
	case "token", "marine_reef_order", "marine_project_reward_order":
		// Prefer immediate resource gains / appeal / money before card/cube choices deterministically.
		if idx, _, ok := findAnyVerb(parsed, "done", "project", "cube", "reef", "token"); ok {
			return idx, MatchSemanticFallback
		}
		return 0, MatchSemanticFallback
	case "marine_reconstruct_lift", "marine_reconstruct_place":
		if idx, _, ok := findAnyVerb(parsed, "skip", "cancel_relocation"); ok {
			return idx, MatchSemanticFallback
		}
	case "move_aquarium", "move_animals":
		if idx, _, ok := findAnyVerb(parsed, "skip", "done"); ok {
			return idx, MatchSemanticFallback
		}
	case "sponsors_mode":
		if idx, _, ok := findSoleVerb(parsed, "sponsor_play_mode"); ok {
			return idx, MatchSemanticFallback
		}
		if idx, _, ok := findSoleVerb(parsed, "sponsor_money_mode"); ok {
			return idx, MatchSemanticFallback
		}
	case "marine_animals_reputation":
		if idx, _, ok := findSoleVerb(parsed, "reputation"); ok {
			return idx, MatchSemanticFallback
		}
	case "act_build", "act_animals", "act_sponsors", "act_association":
		// Never panic; prefer finishing if nothing matched, otherwise first non-trivial option.
		if idx, _, ok := findAnyVerb(parsed, "done", "skip"); ok {
			return idx, MatchSafeFallback
		}
	case "turn":
		// Deterministic safe preference: act with lowest boost before xtoken.
		bestIdx := 0
		bestRank := 999
		for _, p := range parsed {
			rank := 100
			if p.Verb == "act" && len(p.Args) >= 3 {
				b, _ := asInt(p.Args[2])
				rank = b
			} else if p.Verb == "xtoken" {
				rank = 50
			}
			if rank < bestRank {
				bestRank = rank
				bestIdx = p.Index
			}
		}
		return bestIdx, MatchSafeFallback
	}
	return 0, MatchSafeFallback
}

// --- Helper functions ---

func findSoleVerb(parsed []ParsedActionKey, verb string) (int, bool, bool) {
	if verb == "" {
		return -1, false, false
	}
	for _, p := range parsed {
		if p.Verb == verb {
			return p.Index, true, true
		}
	}
	return -1, false, false
}

func findAnyVerb(parsed []ParsedActionKey, verbs ...string) (int, bool, bool) {
	for _, v := range verbs {
		if idx, exact, ok := findSoleVerb(parsed, v); ok {
			return idx, exact, true
		}
	}
	return -1, false, false
}

func stripExtraWorkers(args []any) ([]any, int) {
	if len(args) >= 3 && asString(args[len(args)-2]) == "extra_workers" {
		if ew, ok := asInt(args[len(args)-1]); ok {
			return args[:len(args)-2], ew
		}
	}
	return args, 0
}

func findDisplaySlot(obs *RawObservation, cid string) int {
	if obs == nil || cid == "" {
		return -1
	}
	for i, sp := range obs.Display {
		if sp != nil && *sp == cid {
			return i
		}
	}
	return -1
}

func buildingFootprint(obs *RawObservation, seat, bid int) (string, bool) {
	if obs == nil {
		return "", false
	}
	for _, pl := range obs.Players {
		if pl.Idx != seat {
			continue
		}
		for _, b := range pl.Buildings {
			if b.ID == bid {
				hs := make([]game.Hex, len(b.Cells))
				for i, c := range b.Cells {
					hs[i] = game.Hex{Q: c[0], R: c[1]}
				}
				return footprintFromHexes(hs), true
			}
		}
	}
	return "", false
}

func isBuildingOccupied(obs *RawObservation, seat, bid int) bool {
	if obs == nil {
		return false
	}
	for _, pl := range obs.Players {
		if pl.Idx != seat {
			continue
		}
		for _, b := range pl.Buildings {
			if b.ID == bid {
				return b.Occupied
			}
		}
	}
	return false
}

func footprintFromHexes(cells []game.Hex) string {
	cp := append([]game.Hex{}, cells...)
	sort.Slice(cp, func(i, j int) bool {
		if cp[i].Q != cp[j].Q {
			return cp[i].Q < cp[j].Q
		}
		return cp[i].R < cp[j].R
	})
	parts := make([]string, len(cp))
	for i, h := range cp {
		parts[i] = fmt.Sprintf("%d,%d", h.Q, h.R)
	}
	return strings.Join(parts, ";")
}

func footprintFromAny(v any) string {
	arr, ok := v.([]any)
	if !ok {
		return ""
	}
	cells := make([]game.Hex, 0, len(arr))
	for _, item := range arr {
		pair, ok := item.([]any)
		if !ok || len(pair) < 2 {
			continue
		}
		q, ok1 := asInt(pair[0])
		r, ok2 := asInt(pair[1])
		if ok1 && ok2 {
			cells = append(cells, game.Hex{Q: q, R: r})
		}
	}
	return footprintFromHexes(cells)
}

func parseFootprintCells(fp string) map[string]bool {
	out := map[string]bool{}
	if fp == "" {
		return out
	}
	for _, tok := range strings.Split(fp, ";") {
		out[tok] = true
	}
	return out
}

func cellOverlap(a, b map[string]bool) int {
	n := 0
	for k := range a {
		if b[k] {
			n++
		}
	}
	return n
}

func normAllocPairs(alloc map[int]int) string {
	if len(alloc) == 0 {
		return ""
	}
	type pair struct{ b, n int }
	var pos []pair
	var all []pair
	for k, v := range alloc {
		all = append(all, pair{k - 1, v})
		if v > 0 {
			pos = append(pos, pair{k - 1, v})
		}
	}
	use := pos
	if len(use) == 0 {
		use = all
	}
	sort.Slice(use, func(i, j int) bool {
		if use[i].b != use[j].b {
			return use[i].b < use[j].b
		}
		return use[i].n < use[j].n
	})
	parts := make([]string, len(use))
	for i, p := range use {
		parts[i] = fmt.Sprintf("%d:%d", p.b, p.n)
	}
	return strings.Join(parts, ",")
}

func allocFromAny(v any) string {
	arr, ok := v.([]any)
	if !ok {
		return ""
	}
	type pair struct{ b, n int }
	var ps []pair
	for _, item := range arr {
		p, ok := item.([]any)
		if !ok || len(p) < 2 {
			continue
		}
		b, ok1 := asInt(p[0])
		n, ok2 := asInt(p[1])
		if ok1 && ok2 {
			ps = append(ps, pair{b, n})
		}
	}
	sort.Slice(ps, func(i, j int) bool {
		if ps[i].b != ps[j].b {
			return ps[i].b < ps[j].b
		}
		return ps[i].n < ps[j].n
	})
	parts := make([]string, len(ps))
	for i, p := range ps {
		parts[i] = fmt.Sprintf("%d:%d", p.b, p.n)
	}
	return strings.Join(parts, ",")
}

func sortedStrings(in []string) []string {
	cp := append([]string{}, in...)
	sort.Strings(cp)
	return cp
}

func slicesEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func stringOverlap(a, b []string) int {
	set := map[string]bool{}
	for _, x := range a {
		set[x] = true
	}
	n := 0
	for _, y := range b {
		if set[y] {
			n++
		}
	}
	return n
}

func containsStr(xs []string, target string) bool {
	for _, x := range xs {
		if x == target {
			return true
		}
	}
	return false
}

func containsPair(xs []string, a, b string) bool {
	for i := 0; i+1 < len(xs); i++ {
		if xs[i] == a && xs[i+1] == b {
			return true
		}
	}
	return false
}

func argsContainString(args []any, target string) bool {
	for _, a := range args {
		if asString(a) == target {
			return true
		}
	}
	return false
}

func matchReleaseSource(base []any, wantOrd int, wantAlloc string) bool {
	// In Rust ProjectSupport with release, the last element before extra_workers
	// is [ordinary_bid|null, [[bid, count], ...]].
	if len(base) < 6 {
		return true
	}
	srcPair, ok := base[len(base)-1].([]any)
	if !ok || len(srcPair) < 2 {
		return true
	}
	if wantOrd >= 0 {
		ord, ok := asInt(srcPair[0])
		if !ok || ord != wantOrd {
			return false
		}
	}
	if wantAlloc != "" {
		if allocFromAny(srcPair[1]) != wantAlloc {
			return false
		}
	}
	return true
}

func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
