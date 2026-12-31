package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"arknova.training/internal/game"
)

func strPtr(s string) *string { return &s }
func intPtr(n int) *int       { return &n }

// helper: base midgame 2P Marine observation with valid real cards & board.
func makeSampleMidgameObs(stackKind string, seat int) RawObservation {
	return RawObservation{
		ViewerSeat:         intPtr(seat),
		Current:            seat,
		BreakPos:           3,
		Donations:          1,
		DeckSize:           150,
		Discard:            []string{"408", "205"},
		Display:            []*string{strPtr("401"), strPtr("405"), strPtr("201"), strPtr("410"), strPtr("415"), strPtr("115")},
		BaseProjects:       []string{"101", "102", "103"},
		BaseProjectDeckSize: 7,
		Projects:           []string{},
		ProjectTokens: map[string]map[string]any{
			"101": {"1": "blocked"},
			"102": {"2": "blocked"},
			"103": {"3": "blocked"},
		},
		PartnerZoosAvailable:  []string{"africa", "americas", "asia", "australia", "europe"},
		UniversitiesAvailable: []string{"hand", "science2", "science_rep"},
		BonusTiles: map[string][]string{
			"5":  {"money10", "xtoken3"},
			"8":  {"reputation2", "sponsor"},
			"15": {"enclosure3"},
		},
		StackDepth: 2,
		StackTop:   &RawStackTop{Kind: stackKind, Player: seat},
		Players: []RawPlayer{
			{
				Idx:            0,
				Appeal:         8,
				Conservation:   2,
				Money:          22,
				Reputation:     3,
				XTokens:        2,
				Workers:        2,
				WorkersOut:     map[string]int{},
				Slots:          []string{"animals", "build", "cards", "association", "sponsors"},
				Upgraded:       []string{"build"},
				ActionVariants: map[string]int{"build": 1, "sponsors": 3},
				ActionTokens:   map[string][]string{},
				Hand:           []string{"402", "403", "202", "206"},
				FinalCards:     []string{"001", "002"},
				ZooCards:       []string{"404"},
				Housing:        map[string][2]int{"404": {0, 2}},
				Tokens:         []bool{true, true, true, true, true, true, true},
				TurnsTaken:     6,
				Buildings: []RawBuilding{
					{ID: 0, Kind: "enclosure", Size: 2, Cells: [][2]int{{0, 0}, {1, 0}}, Occupied: true},
					{ID: 1, Kind: "enclosure", Size: 3, Cells: [][2]int{{0, 1}, {1, 1}, {0, 2}}, Occupied: false},
				},
			},
			{
				Idx:             1,
				Appeal:          6,
				Conservation:    0,
				Money:           18,
				Reputation:      2,
				XTokens:         1,
				Workers:         1,
				WorkersOut:      map[string]int{"partner_zoo": 1},
				Slots:           []string{"animals", "cards", "sponsors", "build", "association"},
				Upgraded:        []string{},
				ActionVariants:  map[string]int{"cards": 2, "animals": 1},
				HandSize:        intPtr(5),
				FinalCardsCount: intPtr(2),
				ZooCards:        []string{},
				Tokens:          []bool{true, true, true, true, true, true, true},
				PartnerZoos:     []string{"africa"},
				TurnsTaken:      5,
				Buildings:       []RawBuilding{},
			},
		},
	}
}

func TestMapAndEnumBijections(t *testing.T) {
	maps25 := [][2]string{
		{"map0", "0"}, {"plana", "A"}, {"plant1", "T1"},
		{"plan1", "1"}, {"plan2", "2"}, {"plan3", "3"}, {"plan4", "4"},
		{"plan5", "5"}, {"plan6", "6"}, {"plan7", "7"}, {"plan8", "8"},
		{"plan1a", "1a"}, {"plan2a", "2a"}, {"plan3a", "3a"}, {"plan4a", "4a"},
		{"plan5a", "5a"}, {"plan6a", "6a"}, {"plan7a", "7a"}, {"plan8a", "8a"},
		{"plan9", "9"}, {"plan10", "10"}, {"plan11", "11"},
		{"plan12", "12"}, {"plan13", "13"}, {"plan14", "14"},
	}
	for _, pair := range maps25 {
		if got := PyMapToGo(pair[0]); got != pair[1] {
			t.Fatalf("PyMapToGo(%q) = %q, want %q", pair[0], got, pair[1])
		}
		if got := GoMapToPy(pair[1]); got != pair[0] {
			t.Fatalf("GoMapToPy(%q) = %q, want %q", pair[1], got, pair[0])
		}
	}
	// Bonus tiles roundtrip (all 15)
	for py, goT := range pyToGoTile {
		if goTileToPy(goT) != py {
			t.Fatalf("tile roundtrip broken for %q <-> %q", py, goT)
		}
	}
	// Universities roundtrip
	for py, goU := range pyToGoUni {
		if goUniToPy(goU) != py {
			t.Fatalf("uni roundtrip broken for %q <-> %q", py, goU)
		}
	}
}

func TestZeroLeakageInvariance(t *testing.T) {
	// Payload A and Payload B differ ONLY in hidden fields (seed, unstripped deck,
	// opponent hand, opponent final_cards, opponent stored_cards, opponent draft packet/kept).
	rawA := `{
		"game_id": "zleak_1",
		"seat": 0,
		"config": {"seed": 11111, "n_players": 2, "ruleset": "marine", "marine_draft": true, "peaceful": false, "seat_maps": ["map0", "plana"]},
		"observation": {
			"viewer_seat": 0, "current": 0, "break_pos": 2, "deck_size": 120,
			"deck": ["401", "402", "403"],
			"final_deck": ["005", "006"],
			"final_deck_size": 12,
			"display": ["410", "411", "412", "413", "414", "415"],
			"base_projects": ["101", "102", "103"],
			"base_project_deck_size": 7,
			"projects": [],
			"partner_zoos_available": ["africa", "americas", "asia", "australia", "europe"],
			"universities_available": ["hand", "science2", "science_rep"],
			"bonus_tiles": {"5": ["money10", "xtoken3"], "8": ["reputation2", "sponsor"], "15": ["enclosure3"]},
			"stack_top": {"kind": "turn", "player": 0},
			"players": [
				{"idx": 0, "appeal": 5, "conservation": 0, "money": 25, "reputation": 1, "xtokens": 1, "workers": 1,
				 "slots": ["animals", "build", "cards", "association", "sponsors"], "upgraded": [],
				 "hand": ["420", "421", "201", "202"], "final_cards": ["001", "002"], "zoo_cards": [],
				 "tokens": [true,true,true,true,true,true,true], "turns_taken": 2, "buildings": []},
				{"idx": 1, "appeal": 4, "conservation": 0, "money": 20, "reputation": 1, "xtokens": 0, "workers": 1,
				 "slots": ["animals", "cards", "build", "sponsors", "association"], "upgraded": [],
				 "hand": ["450", "451", "452", "453"], "hand_size": 4,
				 "final_cards": ["010", "011"], "final_cards_count": 2,
				 "stored_cards": ["460"], "stored_cards_count": 1,
				 "zoo_cards": [], "tokens": [true,true,true,true,true,true,true], "turns_taken": 2, "buildings": []}
			]
		},
		"legal_actions": ["[\"act\",\"build\",0]", "[\"act\",\"build\",1]", "[\"act\",\"cards\",0]", "[\"act\",\"sponsors\",0]", "[\"xtoken\",\"animals\"]"],
		"history_keys": []
	}`
	rawB := `{
		"game_id": "zleak_1",
		"seat": 0,
		"config": {"seed": 99999999, "n_players": 2, "ruleset": "marine", "marine_draft": true, "peaceful": false, "seat_maps": ["map0", "plana"]},
		"observation": {
			"viewer_seat": 0, "current": 0, "break_pos": 2, "deck_size": 120,
			"deck": ["555", "556", "557"],
			"final_deck": ["014", "015"],
			"final_deck_size": 12,
			"display": ["410", "411", "412", "413", "414", "415"],
			"base_projects": ["101", "102", "103"],
			"base_project_deck_size": 7,
			"projects": [],
			"partner_zoos_available": ["africa", "americas", "asia", "australia", "europe"],
			"universities_available": ["hand", "science2", "science_rep"],
			"bonus_tiles": {"5": ["money10", "xtoken3"], "8": ["reputation2", "sponsor"], "15": ["enclosure3"]},
			"stack_top": {"kind": "turn", "player": 0},
			"players": [
				{"idx": 0, "appeal": 5, "conservation": 0, "money": 25, "reputation": 1, "xtokens": 1, "workers": 1,
				 "slots": ["animals", "build", "cards", "association", "sponsors"], "upgraded": [],
				 "hand": ["420", "421", "201", "202"], "final_cards": ["001", "002"], "zoo_cards": [],
				 "tokens": [true,true,true,true,true,true,true], "turns_taken": 2, "buildings": []},
				{"idx": 1, "appeal": 4, "conservation": 0, "money": 20, "reputation": 1, "xtokens": 0, "workers": 1,
				 "slots": ["animals", "cards", "build", "sponsors", "association"], "upgraded": [],
				 "hand": ["501", "502", "503", "504"], "hand_size": 4,
				 "final_cards": ["016", "017"], "final_cards_count": 2,
				 "stored_cards": ["510"], "stored_cards_count": 1,
				 "zoo_cards": [], "tokens": [true,true,true,true,true,true,true], "turns_taken": 2, "buildings": []}
			]
		},
		"legal_actions": ["[\"act\",\"build\",0]", "[\"act\",\"build\",1]", "[\"act\",\"cards\",0]", "[\"act\",\"sponsors\",0]", "[\"xtoken\",\"animals\"]"],
		"history_keys": []
	}`

	var reqA, reqB ChooseActionRequest
	if err := json.Unmarshal([]byte(rawA), &reqA); err != nil {
		t.Fatalf("unmarshal A: %v", err)
	}
	if err := json.Unmarshal([]byte(rawB), &reqB); err != nil {
		t.Fatalf("unmarshal B: %v", err)
	}
	stA, _, err := BuildGoState(&reqA, ParseLegalActions(reqA.LegalActions))
	if err != nil {
		t.Fatalf("BuildGoState A: %v", err)
	}
	stB, _, err := BuildGoState(&reqB, ParseLegalActions(reqB.LegalActions))
	if err != nil {
		t.Fatalf("BuildGoState B: %v", err)
	}
	if !reflect.DeepEqual(stA, stB) {
		t.Fatalf("zero-leakage violation: Go State changed when hidden fields were mutated!")
	}
	if stA.Seed != 1 {
		t.Fatalf("expected constant dummy Seed=1, got %d", stA.Seed)
	}
	// Verify opponent dummy hand contains distinct cards and none of the leaked opponent cards.
	oppHand := stA.Players[1].Hand
	if len(oppHand) != 4 {
		t.Fatalf("expected opp hand size 4, got %d", len(oppHand))
	}
	seen := map[string]bool{}
	for _, id := range oppHand {
		if seen[id] {
			t.Fatalf("opponent dummy hand contains duplicate ID %q", id)
		}
		seen[id] = true
		if slices.Contains([]string{"450", "451", "452", "453", "501", "502", "503", "504"}, id) {
			t.Fatalf("leaked opponent hand card %q into Go state", id)
		}
	}

	for _, preset := range []string{"legacy-full", "h2-balanced"} {
		adapter, err := NewAdapter(preset, 12, false)
		if err != nil {
			t.Fatalf("NewAdapter(%s): %v", preset, err)
		}
		resA, err := adapter.ChooseAction(context.Background(), &reqA)
		if err != nil {
			t.Fatalf("ChooseAction(%s) A: %v", preset, err)
		}
		resB, err := adapter.ChooseAction(context.Background(), &reqB)
		if err != nil {
			t.Fatalf("ChooseAction(%s) B: %v", preset, err)
		}
		if resA.ActionKey != resB.ActionKey {
			t.Fatalf("zero-leakage decision mismatch (%s): A=%s B=%s", preset, resA.ActionKey, resB.ActionKey)
		}
	}
}

func TestTranslatorRoundtripAllPhases(t *testing.T) {
	obs := makeSampleMidgameObs("turn", 0)

	cases := []struct {
		name      string
		frame     string
		cmd       game.Command
		legal     []string
		wantIdx   int
		wantExact bool
	}{
		// 1. ActionDraft (Round 1 & Round 3 unordered pair)
		{
			name:      "ActionDraft_Round1",
			frame:     "action_draft",
			cmd:       game.Command{Kind: "actionDraft", Cards: []string{"cards_2"}},
			legal:     []string{`["draft","build_1"]`, `["draft","cards_2"]`, `["draft","animals_3"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "ActionDraft_Round3_Unordered",
			frame:     "action_draft",
			cmd:       game.Command{Kind: "actionDraft", Cards: []string{"cards_2", "animals_1"}},
			legal:     []string{`["draft","animals_1","build_3"]`, `["draft","animals_1","cards_2"]`},
			wantIdx:   1,
			wantExact: true,
		},
		// 2. SetupKeep (standard 4 & Lagoon 5)
		{
			name:      "SetupKeep_4",
			frame:     "setup_keep",
			cmd:       game.Command{Kind: "choice", Cards: []string{"410", "401", "205", "402"}},
			legal:     []string{`["keep","201","401","402","405"]`, `["keep","205","401","402","410"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "SetupKeep_Lagoon5",
			frame:     "setup_keep",
			cmd:       game.Command{Kind: "choice", Cards: []string{"405", "404", "403", "402", "401"}},
			legal:     []string{`["keep","401","402","403","404","405"]`, `["keep","401","402","403","404","406"]`},
			wantIdx:   0,
			wantExact: true,
		},
		// 3. Turn actions (act, boost, discardBoost, xtoken, use_track_tile, harbor, return_stored)
		{
			name:      "Turn_Act_Boost",
			frame:     "turn",
			cmd:       game.Command{Kind: "action", Action: "build", Boost: 1},
			legal:     []string{`["act","build",0]`, `["act","build",1]`, `["xtoken","build"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Turn_Act_DiscardBoost",
			frame:     "turn",
			cmd:       game.Command{Kind: "action", Action: "animals", Boost: 0, DiscardBoost: "402"},
			legal:     []string{`["act","animals",0]`, `["act","animals",0,"402"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Turn_XToken",
			frame:     "turn",
			cmd:       game.Command{Kind: "action", Action: "sponsors", Mode: "x"},
			legal:     []string{`["act","sponsors",0]`, `["xtoken","sponsors"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Turn_UseBonus_Marketing",
			frame:     "turn",
			cmd:       game.Command{Kind: "useBonus", Choice: "marketing"},
			legal:     []string{`["act","cards",0]`, `["use_track_tile","sponsor"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Turn_Harbor",
			frame:     "turn",
			cmd:       game.Command{Kind: "harbor", Cards: []string{"402"}},
			legal:     []string{`["act","build",0]`, `["harbor","402"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Turn_ReturnStored",
			frame:     "turn",
			cmd:       game.Command{Kind: "returnStored", Cards: []string{"403"}},
			legal:     []string{`["act","build",0]`, `["return_stored","403"]`},
			wantIdx:   1,
			wantExact: true,
		},
		// 4. Build (standard, cell order permutation, aviary alias, build_extra, engineer, place, done)
		{
			name:  "Build_Standard_PermutedCells",
			frame: "act_build",
			cmd: game.Command{
				Kind:      "choice",
				Buildings: []game.Building{{Kind: "enclosure", Cells: []game.Hex{{Q: 2, R: 1}, {Q: 2, R: 0}}}},
			},
			legal:     []string{`["build","enclosure",2,[[2,0],[2,1]]]`, `["build","kiosk",1,[[3,0]]]`, `["done"]`},
			wantIdx:   0,
			wantExact: true,
		},
		{
			name:  "Build_LargeBirdAviary_Alias",
			frame: "act_build",
			cmd: game.Command{
				Kind:      "choice",
				Buildings: []game.Building{{Kind: "large_bird_aviary", Cells: []game.Hex{{Q: 1, R: 0}, {Q: 2, R: 0}, {Q: 1, R: 1}, {Q: 2, R: 1}, {Q: 3, R: 0}}}},
			},
			legal:     []string{`["build","aviary",5,[[1,0],[1,1],[2,0],[2,1],[3,0]]]`, `["done"]`},
			wantIdx:   0,
			wantExact: true,
		},
		{
			name:  "Build_MarineExtra_Pavilion",
			frame: "act_build",
			cmd: game.Command{
				Kind:      "choice",
				Choice:    "extraBuilding",
				Buildings: []game.Building{{Kind: "pavilion", Cells: []game.Hex{{Q: 4, R: 0}}}},
			},
			legal:     []string{`["build","pavilion",1,[[4,0]]]`, `["build_extra","pavilion",1,[[4,0]]]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Build_SponsorBuilding_Place",
			frame:     "sponsor_building",
			cmd:       game.Command{Kind: "choice", Cells: []game.Hex{{Q: 3, R: 1}, {Q: 3, R: 0}}},
			legal:     []string{`["place",[[2,0],[2,1]]]`, `["place",[[3,0],[3,1]]]`},
			wantIdx:   1,
			wantExact: true,
		},
		// 5. Animals (hand, display folder, aquarium split, flock, modifiers, take_small)
		{
			name:      "Animals_Hand_Enclosure",
			frame:     "act_animals",
			cmd:       game.Command{Kind: "choice", Cards: []string{"402"}, Enclosures: []int{2}},
			legal:     []string{`["play","402",0]`, `["play","402",1]`, `["done"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Animals_Display_WithModifiers",
			frame:     "act_animals",
			cmd:       game.Command{Kind: "choice", Cards: []string{"405"}, Enclosures: []int{2}, AnimalWaiver: true, AnimalWaiverRequirement: "africa", AnimalExtraPayment: true},
			legal:     []string{`["play_display",1,1]`, `["play_display",1,1,"variant_waiver","africa","extra_payment"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Animals_Aquarium_SplitAlloc",
			frame:     "act_animals",
			cmd:       game.Command{Kind: "choice", Cards: []string{"402"}, Allocation: map[int]int{2: 2, 3: 1}},
			legal:     []string{`["aquarium_play","402",[[1,3]]]`, `["aquarium_play","402",[[1,2],[2,1]]]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Animals_Flock_OccupiedBuilding",
			frame:     "act_animals",
			cmd:       game.Command{Kind: "choice", Cards: []string{"402"}, Mode: "flock"},
			legal:     []string{`["play","402",1]`, `["play","402",0]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Animals_TakeSmall",
			frame:     "act_animals",
			cmd:       game.Command{Kind: "choice", Cards: []string{"405"}},
			legal:     []string{`["take_small",0]`, `["take_small",1]`, `["skip"]`},
			wantIdx:   1,
			wantExact: true,
		},
		// 6. Sponsors (mode, break, play_display + discount, extra variants 1/3/4)
		{
			name:      "Sponsors_Mode_Money",
			frame:     "sponsors_mode",
			cmd:       game.Command{Kind: "action", Action: "sponsors", Mode: "money"},
			legal:     []string{`["sponsor_play_mode"]`, `["sponsor_money_mode"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Sponsors_PlayDisplay_Discount",
			frame:     "act_sponsors",
			cmd:       game.Command{Kind: "choice", Cards: []string{"201"}, SponsorDiscount: true},
			legal:     []string{`["play_display",2]`, `["play_display",2,"sponsor_discount"]`, `["break"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Sponsors_Extra_Variant3_Coupon",
			frame:     "sponsors_extra_before",
			cmd:       game.Command{Kind: "choice", Choice: "discount", Discard: []string{"402"}},
			legal:     []string{`["skip"]`, `["sponsor_discard_money","402"]`, `["sponsor_discard_coupon","402"]`},
			wantIdx:   2,
			wantExact: true,
		},
		{
			name:      "Sponsors_Extra_Variant1_Exchange",
			frame:     "sponsors_extra_after",
			cmd:       game.Command{Kind: "choice", Choice: "moneyToReputation"},
			legal:     []string{`["skip"]`, `["x_for_reputation"]`, `["money_for_reputation"]`},
			wantIdx:   2,
			wantExact: true,
		},
		// 7. Cards (deck, display, snap, snap_two, digging, cards_4 clever)
		{
			name:      "Cards_SnapTwo",
			frame:     "act_cards",
			cmd:       game.Command{Kind: "choice", Mode: "snap", Slots: []int{4, 1}},
			legal:     []string{`["deck"]`, `["snap",1]`, `["snap_two",1,4]`},
			wantIdx:   2,
			wantExact: true,
		},
		{
			name:      "Cards_Digging_Display",
			frame:     "marine_digging",
			cmd:       game.Command{Kind: "choice", Choice: "display", Slots: []int{2}},
			legal:     []string{`["skip"]`, `["discard_display",0]`, `["discard_display",2]`},
			wantIdx:   2,
			wantExact: true,
		},
		{
			name:      "Cards_Clever_Move",
			frame:     "cards_variant_clever",
			cmd:       game.Command{Kind: "choice", Choice: "move", Target: "association"},
			legal:     []string{`["skip"]`, `["clever","build"]`, `["clever","association"]`},
			wantIdx:   2,
			wantExact: true,
		},
		// 8. Association (partner, uni mapping, project cube scoring, release, extra_workers, donate)
		{
			name:      "Association_University_ScienceRep",
			frame:     "act_association",
			cmd:       game.Command{Kind: "choice", Tasks: []game.Task{{Kind: "university", Target: "reputation", ExtraWorkers: 1}}},
			legal:     []string{`["university","science_rep"]`, `["university","science_rep","extra_workers",1]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:  "Association_ProjectSupport_PrefersWorkerCubeEarly",
			frame: "act_association",
			cmd: game.Command{
				Kind:     "choice",
				Tasks:    []game.Task{{Kind: "project", Target: "101", Tier: 1}},
				UseBonus: "base_project_requirement_icon_1",
			},
			// On map0: token 0=snap, token 4=worker_1 -> early game (turns=6) should select token 4!
			legal: []string{
				`["support","101",2,0,"base_project_requirement_icon_1"]`,
				`["support","101",2,4,"base_project_requirement_icon_1"]`,
			},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Association_Donate",
			frame:     "act_association",
			cmd:       game.Command{Kind: "choice", Choice: "donate"},
			legal:     []string{`["done"]`, `["donate"]`},
			wantIdx:   1,
			wantExact: true,
		},
		// 9. Break & Endgame (discard_hand, discard_final, conservation_tile, upgrade_or_worker)
		{
			name:      "Break_DiscardHand",
			frame:     "discard_hand",
			cmd:       game.Command{Kind: "choice", Cards: []string{"403", "202"}},
			legal:     []string{`["discard","402"]`, `["discard","403"]`, `["discard","202"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Endgame_DiscardFinal",
			frame:     "discard_final",
			cmd:       game.Command{Kind: "choice", Choice: "002"},
			legal:     []string{`["discard_final","001"]`, `["discard_final","002"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "ConservationTile_Marketing",
			frame:     "conservation_tile",
			cmd:       game.Command{Kind: "choice", Choice: "marketing"},
			legal:     []string{`["money"]`, `["tile","reputation2"]`, `["tile","sponsor"]`},
			wantIdx:   2,
			wantExact: true,
		},
		{
			name:      "Milestone_UpgradeOrWorker",
			frame:     "upgrade_or_worker",
			cmd:       game.Command{Kind: "choice", Choice: "upgrade", Target: "cards"},
			legal:     []string{`["worker"]`, `["upgrade","animals"]`, `["upgrade","cards"]`},
			wantIdx:   2,
			wantExact: true,
		},
		// 10. Base-game & Map special keys
		{
			name:      "BaseGame_MoveAnimal",
			frame:     "move_animals",
			cmd:       game.Command{Kind: "choice", Cards: []string{"404"}},
			legal:     []string{`["done"]`, `["move","404"]`},
			wantIdx:   1,
			wantExact: true,
		},
		{
			name:      "Map9_ClaimContinent",
			frame:     "map_continent_reward",
			cmd:       game.Command{Kind: "choice", Target: "africa", Choice: "appeal_2"},
			legal:     []string{`["skip"]`, `["claim_continent","africa","money_4"]`, `["claim_continent","africa","appeal_2"]`},
			wantIdx:   2,
			wantExact: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			parsed := ParseLegalActions(tc.legal)
			idx, exact, ok := MatchCommandToLegal(tc.cmd, tc.frame, &obs, parsed, 0, "0")
			if !ok {
				t.Fatalf("expected match for %s, got ok=false", tc.name)
			}
			if idx != tc.wantIdx {
				t.Fatalf("matched idx=%d (%s), want idx=%d (%s)", idx, tc.legal[idx], tc.wantIdx, tc.legal[tc.wantIdx])
			}
			if exact != tc.wantExact {
				t.Fatalf("exact=%v, want %v", exact, tc.wantExact)
			}
		})
	}
}

func TestTurnPlanContinuationAndInvalidation(t *testing.T) {
	adapter, err := NewAdapter("legacy-full", 8, false)
	if err != nil {
		t.Fatalf("NewAdapter: %v", err)
	}
	// Register a deterministic custom policy that chooses sponsors money mode at turn.
	adapter.RegisterPreset(PresetSpec{
		Name:      "test-bot",
		Available: true,
		Advice: func(_ context.Context, st *game.State, viewer, limit int) (game.Advice, error) {
			return game.Advice{
				Player: viewer,
				Recommendations: []game.StrategyRecommendation{
					{
						Command: game.Command{
							Kind:   "action",
							Player: viewer,
							Action: "sponsors",
							Boost:  0,
							Mode:   "money",
						},
						Score: 10.0,
					},
				},
			}, nil
		},
	})

	cfg := MatchConfig{
		Seed: 20475001, NPlayers: 2, Ruleset: "marine", MarineDraft: true,
		SeatMaps: []string{"map0", "map0"},
	}

	// Step 1: Turn -> picks ["act","sponsors",0] and caches turn plan (Mode="money").
	obsTurn := makeSampleMidgameObs("turn", 0)
	req1 := &ChooseActionRequest{
		GameID:       "plan_g1:s0",
		Seat:         0,
		Config:       cfg,
		Observation:  obsTurn,
		LegalActions: []string{`["act","build",0]`, `["act","sponsors",0]`, `["xtoken","sponsors"]`},
		HistoryKeys:  []string{`["draft","build_1"]`},
		Preset:       "test-bot",
	}
	res1, err := adapter.ChooseAction(context.Background(), req1)
	if err != nil || res1.ActionKey != `["act","sponsors",0]` || res1.MatchKind != string(MatchExact) {
		t.Fatalf("step 1 unexpected: res=%+v err=%v", res1, err)
	}

	// Step 2: sponsors_mode -> turn plan answers ["sponsor_money_mode"] directly!
	obsMode := makeSampleMidgameObs("sponsors_mode", 0)
	req2 := &ChooseActionRequest{
		GameID:       "plan_g1:s0",
		Seat:         0,
		Config:       cfg,
		Observation:  obsMode,
		LegalActions: []string{`["sponsor_play_mode"]`, `["sponsor_money_mode"]`},
		HistoryKeys:  []string{`["draft","build_1"]`, `["act","sponsors",0]`},
		Preset:       "test-bot",
	}
	res2, err := adapter.ChooseAction(context.Background(), req2)
	if err != nil || res2.ActionKey != `["sponsor_money_mode"]` || res2.MatchKind != string(MatchTurnPlan) {
		t.Fatalf("step 2 unexpected: res=%+v err=%v", res2, err)
	}

	// Step 3: act_sponsors -> turn plan answers ["break"] directly and marks plan consumed!
	obsSp := makeSampleMidgameObs("act_sponsors", 0)
	req3 := &ChooseActionRequest{
		GameID:       "plan_g1:s0",
		Seat:         0,
		Config:       cfg,
		Observation:  obsSp,
		LegalActions: []string{`["play","202"]`, `["break"]`},
		HistoryKeys:  []string{`["draft","build_1"]`, `["act","sponsors",0]`, `["sponsor_money_mode"]`},
		Preset:       "test-bot",
	}
	res3, err := adapter.ChooseAction(context.Background(), req3)
	if err != nil || res3.ActionKey != `["break"]` || res3.MatchKind != string(MatchTurnPlan) {
		t.Fatalf("step 3 unexpected: res=%+v err=%v", res3, err)
	}
}

func TestEndToEndHTTPSmokeAllKeyPhases(t *testing.T) {
	for _, preset := range []string{"legacy-full", "h2-fast", "h2-balanced", "h2-strong"} {
		t.Run(preset, func(t *testing.T) {
			runEndToEndHTTPSmokeForPreset(t, preset)
		})
	}
}

func runEndToEndHTTPSmokeForPreset(t *testing.T, preset string) {
	adapter, err := NewAdapter(preset, 12, false)
	if err != nil {
		t.Fatalf("NewAdapter(%s): %v", preset, err)
	}
	srv := httptest.NewServer(NewHTTPHandler(adapter))
	defer srv.Close()

	// 1. Check GET /health
	resp, err := http.Get(srv.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /health status=%d", resp.StatusCode)
	}
	var health map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&health); err != nil {
		t.Fatalf("decode health: %v", err)
	}
	if health["ok"] != true || health["zero_leakage"] != true {
		t.Fatalf("unexpected health body: %+v", health)
	}
	if health["default_preset"] != preset {
		t.Fatalf("default_preset=%v, want %s", health["default_preset"], preset)
	}
	if avail, ok := health["available_presets"].([]any); !ok || len(avail) != 4 {
		t.Fatalf("expected all 4 presets available, got %+v", health["available_presets"])
	}
	if mask, ok := health["h2ModeMask"].(float64); !ok || mask != 0x1FF {
		t.Fatalf("expected top-level h2ModeMask=511 (0x1FF) in /health, got %+v", health["h2ModeMask"])
	}
	h2st, ok := health["h2_status"].(map[string]any)
	if !ok {
		t.Fatalf("missing h2_status in /health: %+v", health)
	}
	if m, ok := h2st["modeMask"].(float64); !ok || m != 0x1FF || h2st["valueNetReady"] != true || h2st["priorsReady"] != true {
		t.Fatalf("unexpected Phase B h2_status in /health: %+v", h2st)
	}

	postChoose := func(t *testing.T, name string, req ChooseActionRequest) ChooseActionResponse {
		t.Helper()
		b, err := json.Marshal(req)
		if err != nil {
			t.Fatalf("%s marshal: %v", name, err)
		}
		r, err := http.Post(srv.URL+"/choose_action", "application/json", bytes.NewReader(b))
		if err != nil {
			t.Fatalf("%s POST: %v", name, err)
		}
		defer r.Body.Close()
		if r.StatusCode != http.StatusOK {
			t.Fatalf("%s status=%d", name, r.StatusCode)
		}
		var out ChooseActionResponse
		if err := json.NewDecoder(r.Body).Decode(&out); err != nil {
			t.Fatalf("%s decode: %v", name, err)
		}
		if !slices.Contains(req.LegalActions, out.ActionKey) {
			t.Fatalf("%s returned illegal action %q not in %v", name, out.ActionKey, req.LegalActions)
		}
		if out.ActionIdx < 0 || out.ActionIdx >= len(req.LegalActions) || req.LegalActions[out.ActionIdx] != out.ActionKey {
			t.Fatalf("%s inconsistent action_idx=%d vs action_key=%q", name, out.ActionIdx, out.ActionKey)
		}
		return out
	}

	cfg := MatchConfig{
		Seed: 20475100, NPlayers: 2, Ruleset: "marine", MarineDraft: true, Peaceful: false,
		SeatMaps: []string{"map0", "plana"},
	}

	// Phase 1: ActionDraft Round 1
	draftObs := makeSampleMidgameObs("action_draft", 0)
	draftObs.ActionDraft = &RawActionDraft{
		Round:     1,
		Packets:   []DraftPacket{{Cards: []string{"build_1", "cards_2", "association_3"}}, {Hidden: true, HiddenCount: 3}},
		Kept:      [][]string{{}, {}},
		Required:  []*string{nil, nil},
		Final:     [][]string{{}, {}},
		Submitted: []bool{false, false},
	}
	resDraft := postChoose(t, "ActionDraft", ChooseActionRequest{
		GameID: "smoke:s0", Seat: 0, Config: cfg, Observation: draftObs,
		LegalActions: []string{`["draft","build_1"]`, `["draft","cards_2"]`, `["draft","association_3"]`},
	})
	if resDraft.MatchKind != string(MatchExact) {
		t.Fatalf("ActionDraft expected exact match, got %s", resDraft.MatchKind)
	}

	// Phase 2: SetupKeep (8 -> 4)
	setupObs := makeSampleMidgameObs("setup_keep", 0)
	setupObs.Players[0].Hand = []string{"401", "402", "403", "404", "405", "201", "202", "203"}
	setupObs.Players[0].ZooCards = nil
	setupObs.Players[0].Buildings = nil
	setupObs.Players[0].Housing = nil
	// Generate all C(8,4)=70 legal keep keys just like Rust!
	var keepLegal []string
	hand := setupObs.Players[0].Hand
	for a := 0; a < len(hand); a++ {
		for b := a + 1; b < len(hand); b++ {
			for c := b + 1; c < len(hand); c++ {
				for d := c + 1; d < len(hand); d++ {
					ids := []string{hand[a], hand[b], hand[c], hand[d]}
					slices.Sort(ids)
					kb, _ := json.Marshal([]string{"keep", ids[0], ids[1], ids[2], ids[3]})
					keepLegal = append(keepLegal, string(kb))
				}
			}
		}
	}
	resKeep := postChoose(t, "SetupKeep", ChooseActionRequest{
		GameID: "smoke:s0", Seat: 0, Config: cfg, Observation: setupObs,
		LegalActions: keepLegal,
	})
	if resKeep.MatchKind != string(MatchExact) && resKeep.MatchKind != string(MatchRanked) {
		t.Fatalf("SetupKeep expected exact/ranked match, got %s", resKeep.MatchKind)
	}

	// Phase 3: Turn (Midgame)
	turnObs := makeSampleMidgameObs("turn", 0)
	resTurn := postChoose(t, "Turn", ChooseActionRequest{
		GameID: "smoke_turn:s0", Seat: 0, Config: cfg, Observation: turnObs,
		LegalActions: []string{
			`["act","animals",0]`, `["act","animals",1]`, `["act","animals",2]`,
			`["act","build",0]`, `["act","build",1]`, `["act","build",2]`,
			`["act","cards",0]`, `["act","cards",1]`, `["act","cards",2]`,
			`["act","association",0]`, `["act","association",1]`, `["act","association",2]`,
			`["act","sponsors",0]`, `["act","sponsors",1]`, `["act","sponsors",2]`,
			`["xtoken","animals"]`, `["xtoken","build"]`, `["xtoken","cards"]`,
			`["xtoken","association"]`, `["xtoken","sponsors"]`,
		},
	})
	if resTurn.MatchKind != string(MatchExact) && resTurn.MatchKind != string(MatchRanked) {
		t.Fatalf("Turn expected exact/ranked match, got %s", resTurn.MatchKind)
	}
	if strings.HasPrefix(preset, "h2-") && resTurn.Method != "arkos-h2-v1-hybrid" {
		t.Fatalf("2P Marine+Draft Turn for %s expected Path B hybrid method arkos-h2-v1-hybrid, got %q", preset, resTurn.Method)
	}

	// Phase 4: ActBuild
	buildObs := makeSampleMidgameObs("act_build", 0)
	resBuild := postChoose(t, "ActBuild", ChooseActionRequest{
		GameID: "smoke_build:s0", Seat: 0, Config: cfg, Observation: buildObs,
		LegalActions: []string{
			`["build","kiosk",1,[[1,0]]]`,
			`["build","pavilion",1,[[2,0]]]`,
			`["build","enclosure",1,[[2,0]]]`,
			`["build","enclosure",2,[[2,0],[2,1]]]`,
			`["build","enclosure",2,[[1,2],[2,1]]]`,
		},
		HistoryKeys: []string{`["act","build",0]`},
	})
	if resBuild.MatchKind == string(MatchSafeFallback) {
		t.Fatalf("ActBuild fell back unexpectedly: %+v", resBuild)
	}

	// Phase 5: ActAssociation
	assocObs := makeSampleMidgameObs("act_association", 0)
	resAssoc := postChoose(t, "ActAssociation", ChooseActionRequest{
		GameID: "smoke_assoc:s0", Seat: 0, Config: cfg, Observation: assocObs,
		LegalActions: []string{
			`["reputation"]`,
			`["partner_zoo","africa"]`,
			`["partner_zoo","americas"]`,
			`["university","hand"]`,
			`["university","science2"]`,
			`["university","science_rep"]`,
		},
		HistoryKeys: []string{`["act","association",0]`},
	})
	if resAssoc.MatchKind != string(MatchExact) && resAssoc.MatchKind != string(MatchRanked) {
		t.Fatalf("ActAssociation expected exact/ranked match, got %s", resAssoc.MatchKind)
	}

	// Phase 6: ActCards (Cards I snap vs draw at power 5 via 2 X boost)
	cardsObs := makeSampleMidgameObs("act_cards", 0)
	resCards := postChoose(t, "ActCards", ChooseActionRequest{
		GameID: "smoke_cards:s0", Seat: 0, Config: cfg, Observation: cardsObs,
		LegalActions: []string{`["deck"]`, `["snap",0]`, `["snap",1]`, `["snap",2]`},
		HistoryKeys:  []string{`["act","cards",2]`},
	})
	if resCards.MatchKind != string(MatchExact) && resCards.MatchKind != string(MatchRanked) {
		t.Fatalf("ActCards expected exact/ranked match, got %s", resCards.MatchKind)
	}

	// Phase 6b: ActCards II draw-by-draw (deck vs display)
	cards2Obs := makeSampleMidgameObs("act_cards", 0)
	cards2Obs.Players[0].Upgraded = append(cards2Obs.Players[0].Upgraded, "cards")
	resCards2 := postChoose(t, "ActCardsII_Draw", ChooseActionRequest{
		GameID: "smoke_cards2:s0", Seat: 0, Config: cfg, Observation: cards2Obs,
		LegalActions: []string{`["deck"]`, `["display",0]`, `["display",1]`, `["display",2]`},
		HistoryKeys:  []string{`["act","cards",0]`},
	})
	if resCards2.MatchKind != string(MatchExact) && resCards2.MatchKind != string(MatchRanked) {
		t.Fatalf("ActCardsII_Draw expected exact/ranked match, got %s", resCards2.MatchKind)
	}

	// Phase 6c: ActAnimals (real unconditionally playable animals: 404 Caracal sz2 $9, 405 Fennec Fox sz1 $8)
	animObs := makeSampleMidgameObs("act_animals", 0)
	animObs.Display[1] = strPtr("411")
	animObs.Players[0].Slots = []string{"build", "cards", "association", "sponsors", "animals"}
	animObs.Players[0].ZooCards = []string{"412"}
	animObs.Players[0].Housing = map[string][2]int{"412": {0, 2}}
	animObs.Players[0].Hand = []string{"404", "405", "202", "206"}
	resAnim := postChoose(t, "ActAnimals", ChooseActionRequest{
		GameID: "smoke_anim:s0", Seat: 0, Config: cfg, Observation: animObs,
		LegalActions: []string{`["play","404",1]`, `["play","405",1]`},
		HistoryKeys:  []string{`["act","animals",0]`},
	})
	if resAnim.MatchKind != string(MatchExact) && resAnim.MatchKind != string(MatchRanked) {
		t.Fatalf("ActAnimals expected exact/ranked match, got %+v", resAnim)
	}

	// Phase 6d: SponsorsMode & ActSponsors
	spModeObs := makeSampleMidgameObs("sponsors_mode", 0)
	resSpMode := postChoose(t, "SponsorsMode", ChooseActionRequest{
		GameID: "smoke_spmode:s0", Seat: 0, Config: cfg, Observation: spModeObs,
		LegalActions: []string{`["sponsor_play_mode"]`, `["sponsor_money_mode"]`},
		HistoryKeys:  []string{`["act","sponsors",0]`},
	})
	if resSpMode.MatchKind != string(MatchExact) && resSpMode.MatchKind != string(MatchRanked) {
		t.Fatalf("SponsorsMode expected exact/ranked match, got %s", resSpMode.MatchKind)
	}

	spObs := makeSampleMidgameObs("act_sponsors", 0)
	spObs.Display[2] = strPtr("209")
	spObs.Players[0].Hand = []string{"404", "405", "201", "208"}
	resSp := postChoose(t, "ActSponsors", ChooseActionRequest{
		GameID: "smoke_sp:s0", Seat: 0, Config: cfg, Observation: spObs,
		LegalActions: []string{`["play","201"]`, `["play","208"]`, `["break"]`},
		HistoryKeys:  []string{`["act","sponsors",0]`, `["sponsor_play_mode"]`},
	})
	if resSp.MatchKind != string(MatchExact) && resSp.MatchKind != string(MatchRanked) {
		t.Fatalf("ActSponsors expected exact/ranked match, got %s", resSp.MatchKind)
	}

	// Phase 7: Break DiscardHand (5 cards over hand limit 3)
	breakObs := makeSampleMidgameObs("discard_hand", 0)
	breakObs.BreakPos = 9
	breakObs.Players[0].Hand = []string{"402", "403", "202", "206", "409"}
	resBreak := postChoose(t, "Break_DiscardHand", ChooseActionRequest{
		GameID: "smoke_break:s0", Seat: 0, Config: cfg, Observation: breakObs,
		LegalActions: []string{
			`["discard","402"]`, `["discard","403"]`, `["discard","202"]`,
			`["discard","206"]`, `["discard","409"]`,
		},
	})
	if resBreak.MatchKind != string(MatchExact) && resBreak.MatchKind != string(MatchRanked) {
		t.Fatalf("Break discard expected exact/ranked match, got %s", resBreak.MatchKind)
	}

	// Phase 8: Break Token Ordering (Rust micro-ordering frame)
	tokObs := makeSampleMidgameObs("token", 0)
	tokObs.BreakPos = 9
	resTok := postChoose(t, "Break_TokenOrder", ChooseActionRequest{
		GameID: "smoke_tok:s0", Seat: 0, Config: cfg, Observation: tokObs,
		LegalActions: []string{`["token","appeal","track",0]`, `["token","map","income",1]`},
	})
	if resTok.MatchKind != string(MatchSemanticFallback) {
		t.Fatalf("Token ordering expected semantic_fallback, got %s", resTok.MatchKind)
	}

	// Phase 9: Endgame DiscardFinal + FinalTriggered
	endObs := makeSampleMidgameObs("discard_final", 0)
	endObs.EndBy = intPtr(1)
	endObs.FinalTurns = intPtr(1)
	endObs.Players[0].Appeal = 75
	endObs.Players[0].Conservation = 16
	resEnd := postChoose(t, "Endgame_DiscardFinal", ChooseActionRequest{
		GameID: "smoke_end:s0", Seat: 0, Config: cfg, Observation: endObs,
		LegalActions: []string{`["discard_final","001"]`, `["discard_final","002"]`},
	})
	if resEnd.MatchKind != string(MatchExact) && resEnd.MatchKind != string(MatchRanked) {
		t.Fatalf("Endgame discard_final expected exact/ranked match, got %s", resEnd.MatchKind)
	}

	// Phase 10: ConservationTile (space 5)
	tileObs := makeSampleMidgameObs("conservation_tile", 0)
	tileObs.Players[0].Conservation = 5
	resTile := postChoose(t, "ConservationTile", ChooseActionRequest{
		GameID: "smoke_tile:s0", Seat: 0, Config: cfg, Observation: tileObs,
		LegalActions: []string{`["money"]`, `["tile","money10"]`, `["tile","xtoken3"]`},
	})
	if resTile.MatchKind != string(MatchExact) && resTile.MatchKind != string(MatchRanked) {
		t.Fatalf("ConservationTile expected exact/ranked match, got %s", resTile.MatchKind)
	}

	// Check telemetry summary
	tel := adapter.Telemetry()
	t.Logf("Smoke telemetry: total=%d multi=%d exact=%d ranked=%d relaxed=%d semFB=%d safeFB=%d matchRate=%.1f%% exactRate=%.1f%%",
		tel.TotalRequests, tel.MultiLegal, tel.ExactMatches, tel.RankedMatches, tel.RelaxedMatches,
		tel.SemanticFallbacks, tel.SafeFallbacks, tel.MatchRate*100, tel.ExactMatchRate*100)
	if tel.SafeFallbacks != 0 {
		t.Fatalf("expected 0 safe_fallbacks across all key phases, got %d (by_frame=%+v)", tel.SafeFallbacks, tel.ByFrame)
	}
	if tel.PolicyErrors != 0 {
		t.Fatalf("expected 0 policy_errors, got %d", tel.PolicyErrors)
	}
}

func TestActionDraftZeroLeakage(t *testing.T) {
	makeDraftReq := func(oppKept []string, oppPacket []string) *ChooseActionRequest {
		raw := map[string]any{
			"game_id": "draft_leak",
			"seat":    1,
			"config": map[string]any{
				"seed": 12345, "n_players": 2, "ruleset": "marine",
				"marine_draft": true, "peaceful": false, "seat_maps": []string{"map0", "plan13"},
			},
			"observation": map[string]any{
				"viewer_seat": 1, "current": 1, "deck_size": 200,
				"display":       []string{"401", "402", "403", "404", "405", "406"},
				"base_projects": []string{"101", "102", "103"},
				"stack_top":     map[string]any{"kind": "action_draft", "player": 1},
				"action_draft": map[string]any{
					"round":     3,
					"packets":   []any{oppPacket, []string{}},
					"kept":      [][]string{oppKept, {"build_1", "cards_2", "animals_3"}},
					"required":  []any{"sponsors_1", nil},
					"final":     []any{oppKept, nil},
					"submitted": []bool{true, false},
				},
				"players": []any{
					map[string]any{"idx": 0, "money": 25, "reputation": 1, "workers": 1, "hand_size": 0},
					map[string]any{"idx": 1, "money": 25, "reputation": 1, "workers": 1, "hand": []string{}},
				},
			},
			"legal_actions": []string{
				`["draft","animals_3","build_1"]`,
				`["draft","animals_3","cards_2"]`,
				`["draft","build_1","cards_2"]`,
			},
		}
		b, _ := json.Marshal(raw)
		var req ChooseActionRequest
		if err := json.Unmarshal(b, &req); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		return &req
	}

	r1 := makeDraftReq([]string{"sponsors_1", "association_2", "build_4"}, []string{"cards_4"})
	r2 := makeDraftReq([]string{"animals_4", "cards_3", "sponsors_2"}, []string{"build_2"})
	st1, _, err := BuildGoState(r1, ParseLegalActions(r1.LegalActions))
	if err != nil {
		t.Fatalf("BuildGoState r1: %v", err)
	}
	st2, _, err := BuildGoState(r2, ParseLegalActions(r2.LegalActions))
	if err != nil {
		t.Fatalf("BuildGoState r2: %v", err)
	}
	if !reflect.DeepEqual(st1, st2) {
		t.Fatalf("ActionDraft zero-leakage violation: opponent draft fields affected Go state")
	}
	if len(st1.ActionDraft.Kept[0]) != 0 || len(st1.ActionDraft.Packets[0]) != 0 || len(st1.ActionDraft.Required[0]) != 0 {
		t.Fatalf("opponent draft state not scrubbed: %+v", st1.ActionDraft)
	}
}

func TestMultiPlayerBaseAndHTTPErrors(t *testing.T) {
	// 4P Base Peaceful state reconstruction check
	obs4p := RawObservation{
		ViewerSeat:            intPtr(2),
		Current:               2,
		BreakPos:              7,
		DeckSize:              140,
		Display:               []*string{strPtr("404"), strPtr("405"), strPtr("201"), strPtr("208"), nil, strPtr("410")},
		BaseProjects:          []string{"101", "102", "103", "104"},
		PartnerZoosAvailable:  []string{"africa", "americas", "asia", "australia", "europe"},
		UniversitiesAvailable: []string{"hand", "science2", "science_rep"},
		BonusTiles:            map[string][]string{"5": {"money10", "xtoken3"}, "8": {"reputation2", "sponsor"}},
		StackTop:              &RawStackTop{Kind: "turn", Player: 2},
		Players: []RawPlayer{
			{Idx: 0, Appeal: 10, Money: 15, Reputation: 2, Workers: 1, Slots: []string{"animals", "build", "cards", "association", "sponsors"}, HandSize: intPtr(4), FinalCardsCount: intPtr(2), TurnsTaken: 4},
			{Idx: 1, Appeal: 12, Money: 18, Reputation: 1, Workers: 1, Slots: []string{"animals", "cards", "build", "sponsors", "association"}, HandSize: intPtr(3), FinalCardsCount: intPtr(2), TurnsTaken: 4},
			{Idx: 2, Appeal: 11, Money: 25, Reputation: 3, Workers: 2, Slots: []string{"animals", "build", "cards", "association", "sponsors"}, Hand: []string{"404", "405", "208"}, FinalCards: []string{"001", "002"}, TurnsTaken: 3},
			{Idx: 3, Appeal: 9, Money: 20, Reputation: 1, Workers: 1, Slots: []string{"animals", "sponsors", "cards", "build", "association"}, HandSize: intPtr(5), FinalCardsCount: intPtr(2), TurnsTaken: 3},
		},
	}
	req4p := &ChooseActionRequest{
		GameID: "mp4_base:s2",
		Seat:   2,
		Config: MatchConfig{
			Seed: 20475200, NPlayers: 4, Ruleset: "base", MarineDraft: false, Peaceful: true,
			SeatMaps:   []string{"map0", "plan1", "plan2", "plan3"},
			PromoPacks: []string{"all"},
		},
		Observation:  obs4p,
		LegalActions: []string{`["act","build",0]`, `["act","cards",0]`, `["act","association",0]`, `["act","sponsors",0]`, `["xtoken","animals"]`},
	}
	st4, _, err := BuildGoState(req4p, ParseLegalActions(req4p.LegalActions))
	if err != nil {
		t.Fatalf("BuildGoState 4P: %v", err)
	}
	if len(st4.Players) != 4 || st4.BreakLimit != 15 || st4.Ruleset != "base" || !st4.Options.Peaceful {
		t.Fatalf("unexpected 4P base peaceful state: n=%d breakLim=%d ruleset=%s peaceful=%v",
			len(st4.Players), st4.BreakLimit, st4.Ruleset, st4.Options.Peaceful)
	}
	if len(st4.Options.PromoPacks) != 2 || st4.Display[4] != "" {
		t.Fatalf("unexpected promo packs %v or display null slot %q", st4.Options.PromoPacks, st4.Display[4])
	}

	adapter, err := NewAdapter("h2-balanced", 12, false)
	if err != nil {
		t.Fatalf("NewAdapter: %v", err)
	}
	res4, err := adapter.ChooseAction(context.Background(), req4p)
	if err != nil {
		t.Fatalf("ChooseAction 4P: %v", err)
	}
	if !slices.Contains(req4p.LegalActions, res4.ActionKey) {
		t.Fatalf("4P illegal action %q", res4.ActionKey)
	}
	if res4.MatchKind != string(MatchExact) && res4.MatchKind != string(MatchRanked) {
		t.Fatalf("4P Base Peaceful h2-balanced expected exact/ranked match, got %+v", res4)
	}
	if res4.Method != "arkos-h2-v1-hybrid" {
		t.Fatalf("4P Base Peaceful under Phase B 0x1FF expected arkos-h2-v1-hybrid, got %q", res4.Method)
	}

	// HTTP error codes & /stats endpoint
	srv := httptest.NewServer(NewHTTPHandler(adapter))
	defer srv.Close()

	rStats, err := http.Get(srv.URL + "/stats")
	if err != nil || rStats.StatusCode != http.StatusOK {
		t.Fatalf("GET /stats failed: err=%v resp=%v", err, rStats)
	}
	rStats.Body.Close()

	rMethod, err := http.Get(srv.URL + "/choose_action")
	if err != nil || rMethod.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET /choose_action expected 405, got err=%v resp=%v", err, rMethod)
	}
	rMethod.Body.Close()

	rBad, err := http.Post(srv.URL+"/choose_action", "application/json", bytes.NewBufferString(`{"legal_actions":[]}`))
	if err != nil || rBad.StatusCode != http.StatusBadRequest {
		t.Fatalf("empty legal_actions expected 400, got err=%v resp=%v", err, rBad)
	}
	rBad.Body.Close()

	r404, err := http.Get(srv.URL + "/does-not-exist")
	if err != nil || r404.StatusCode != http.StatusNotFound {
		t.Fatalf("unknown route expected 404, got err=%v resp=%v", err, r404)
	}
	r404.Body.Close()
}

func TestPhaseBUniversalModeMaskAndConcurrentHTTP(t *testing.T) {
	adapter, err := NewAdapter("h2-balanced", 12, false)
	if err != nil {
		t.Fatalf("NewAdapter: %v", err)
	}
	srv := httptest.NewServer(NewHTTPHandler(adapter))
	defer srv.Close()

	// 1. Verify GET /health reports h2ModeMask=511 (0x1FF) and live Phase B Universal assets.
	hResp, err := http.Get(srv.URL + "/health")
	if err != nil || hResp.StatusCode != http.StatusOK {
		t.Fatalf("GET /health failed: err=%v resp=%v", err, hResp)
	}
	var health map[string]any
	if err := json.NewDecoder(hResp.Body).Decode(&health); err != nil {
		hResp.Body.Close()
		t.Fatalf("decode /health: %v", err)
	}
	hResp.Body.Close()

	if mask, ok := health["h2ModeMask"].(float64); !ok || mask != 0x1FF {
		t.Fatalf("GET /health h2ModeMask=%v, want 511 (0x1FF)", health["h2ModeMask"])
	}
	h2st, ok := health["h2_status"].(map[string]any)
	if !ok {
		t.Fatalf("GET /health missing h2_status: %+v", health)
	}
	if m, ok := h2st["modeMask"].(float64); !ok || m != 0x1FF {
		t.Fatalf("h2_status.modeMask=%v, want 511 (0x1FF)", h2st["modeMask"])
	}
	if h2st["valueNetReady"] != true || h2st["priorsReady"] != true {
		t.Fatalf("expected valueNetReady & priorsReady true, got %+v", h2st)
	}
	const (
		wantWeightsSHA = "643c9199c22cd6fca50525730fac1500978246f5efb8709c57386b8b0037a310"
		wantPriorsSHA  = "5387fcafb7aa461949bcd9e200a4a6eed288973674f6bd8e347c0da5e6663fec"
	)
	if h2st["weightsSha256"] != wantWeightsSHA {
		t.Fatalf("weightsSha256=%v, want %s", h2st["weightsSha256"], wantWeightsSHA)
	}
	if h2st["priorsSha256"] != wantPriorsSHA {
		t.Fatalf("priorsSha256=%v, want %s", h2st["priorsSha256"], wantPriorsSHA)
	}
	t.Logf("Phase B /health: h2ModeMask=%v weights=%v priors=%v provenance=%v",
		health["h2ModeMask"], h2st["weightsSha256"], h2st["priorsSha256"], h2st["provenance"])

	// 2. Verify live Phase B Universal (0x1FF) hybrid activation across all 2P/3P/4P Base/Marine/Peaceful modes.
	legalTurn := []string{
		`["act","animals",0]`, `["act","build",0]`, `["act","cards",0]`,
		`["act","association",0]`, `["act","sponsors",0]`,
		`["xtoken","animals"]`, `["xtoken","build"]`,
	}
	makeNPlayerObs := func(n int, marineDraft bool) RawObservation {
		obs := makeSampleMidgameObs("turn", 0)
		for len(obs.Players) < n {
			idx := len(obs.Players)
			opp := obs.Players[1]
			opp.Idx = idx
			obs.Players = append(obs.Players, opp)
		}
		obs.Players = obs.Players[:n]
		if !marineDraft {
			for i := range obs.Players {
				obs.Players[i].ActionVariants = nil
			}
		}
		return obs
	}
	cases := []struct {
		name       string
		cfg        MatchConfig
		wantMethod string
	}{
		{
			name: "2P_Marine_Draft_Standard",
			cfg: MatchConfig{
				Seed: 20478001, NPlayers: 2, Ruleset: "marine", MarineDraft: true, Peaceful: false,
				SeatMaps: []string{"map0", "plana"},
			},
			wantMethod: "arkos-h2-v1-hybrid",
		},
		{
			name: "2P_Marine_Draft_Peaceful",
			cfg: MatchConfig{
				Seed: 20478002, NPlayers: 2, Ruleset: "marine", MarineDraft: true, Peaceful: true,
				SeatMaps: []string{"map0", "plana"},
			},
			wantMethod: "arkos-h2-v1-hybrid",
		},
		{
			name: "2P_Marine_NoDraft",
			cfg: MatchConfig{
				Seed: 20478003, NPlayers: 2, Ruleset: "marine", MarineDraft: false, Peaceful: false,
				SeatMaps: []string{"map0", "plana"},
			},
			wantMethod: "arkos-h2-v1-hybrid",
		},
		{
			name: "2P_Base",
			cfg: MatchConfig{
				Seed: 20478004, NPlayers: 2, Ruleset: "base", MarineDraft: false, Peaceful: false,
				SeatMaps: []string{"map0", "plan1"},
			},
			wantMethod: "arkos-h2-v1-hybrid",
		},
		{
			name: "3P_Marine_Draft",
			cfg: MatchConfig{
				Seed: 20478005, NPlayers: 3, Ruleset: "marine", MarineDraft: true, Peaceful: false,
				SeatMaps: []string{"map0", "plana", "plan1"},
			},
			wantMethod: "arkos-h2-v1-hybrid",
		},
		{
			name: "3P_Base",
			cfg: MatchConfig{
				Seed: 20478006, NPlayers: 3, Ruleset: "base", MarineDraft: false, Peaceful: false,
				SeatMaps: []string{"map0", "plan1", "plan2"},
			},
			wantMethod: "arkos-h2-v1-hybrid",
		},
		{
			name: "4P_Marine_Draft",
			cfg: MatchConfig{
				Seed: 20478007, NPlayers: 4, Ruleset: "marine", MarineDraft: true, Peaceful: false,
				SeatMaps: []string{"map0", "plana", "plan1", "plan2"},
			},
			wantMethod: "arkos-h2-v1-hybrid",
		},
		{
			name: "4P_Base_Peaceful",
			cfg: MatchConfig{
				Seed: 20478008, NPlayers: 4, Ruleset: "base", MarineDraft: false, Peaceful: true,
				SeatMaps: []string{"map0", "plan1", "plan2", "plan3"},
			},
			wantMethod: "arkos-h2-v1-hybrid",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			obs := makeNPlayerObs(tc.cfg.NPlayers, tc.cfg.MarineDraft)
			req := ChooseActionRequest{
				GameID:       "gate_" + tc.name,
				Seat:         0,
				Config:       tc.cfg,
				Observation:  obs,
				LegalActions: legalTurn,
				Preset:       "h2-balanced",
			}
			b, _ := json.Marshal(req)
			r, err := http.Post(srv.URL+"/choose_action", "application/json", bytes.NewReader(b))
			if err != nil {
				t.Fatalf("POST /choose_action: %v", err)
			}
			defer r.Body.Close()
			if r.StatusCode != http.StatusOK {
				t.Fatalf("status=%d", r.StatusCode)
			}
			var out ChooseActionResponse
			if err := json.NewDecoder(r.Body).Decode(&out); err != nil {
				t.Fatalf("decode: %v", err)
			}
			if !slices.Contains(legalTurn, out.ActionKey) {
				t.Fatalf("illegal action %q", out.ActionKey)
			}
			if out.Method != tc.wantMethod {
				t.Fatalf("%s: method=%q, want %q (resp=%+v)", tc.name, out.Method, tc.wantMethod, out)
			}
			if out.MatchKind != string(MatchExact) && out.MatchKind != string(MatchRanked) {
				t.Fatalf("%s: expected exact/ranked match, got %+v", tc.name, out)
			}
		})
	}

	// 3. Concurrent HTTP requests under -race across presets, /health, /stats, and modes.
	var wg sync.WaitGroup
	errCh := make(chan error, 16)
	presets := []string{"h2-balanced", "h2-fast", "h2-strong", "legacy-full"}
	for g := 0; g < 8; g++ {
		g := g
		wg.Add(1)
		go func() {
			defer wg.Done()
			hr, err := http.Get(srv.URL + "/health")
			if err != nil {
				errCh <- fmt.Errorf("goroutine %d /health: %w", g, err)
				return
			}
			hr.Body.Close()
			if hr.StatusCode != http.StatusOK {
				errCh <- fmt.Errorf("goroutine %d /health status=%d", g, hr.StatusCode)
				return
			}
			obs := makeSampleMidgameObs("turn", 0)
			cfg := MatchConfig{
				Seed: int64(20478100 + g), NPlayers: 2, Ruleset: "marine", MarineDraft: true,
				Peaceful: g%2 == 1, SeatMaps: []string{"map0", "plana"},
			}
			req := ChooseActionRequest{
				GameID:       fmt.Sprintf("race_g%d", g),
				Seat:         0,
				Config:       cfg,
				Observation:  obs,
				LegalActions: legalTurn,
				Preset:       presets[g%len(presets)],
			}
			b, _ := json.Marshal(req)
			pr, err := http.Post(srv.URL+"/choose_action", "application/json", bytes.NewReader(b))
			if err != nil {
				errCh <- fmt.Errorf("goroutine %d /choose_action: %w", g, err)
				return
			}
			defer pr.Body.Close()
			if pr.StatusCode != http.StatusOK {
				errCh <- fmt.Errorf("goroutine %d status=%d", g, pr.StatusCode)
				return
			}
			var out ChooseActionResponse
			if err := json.NewDecoder(pr.Body).Decode(&out); err != nil {
				errCh <- fmt.Errorf("goroutine %d decode: %w", g, err)
				return
			}
			if !slices.Contains(legalTurn, out.ActionKey) {
				errCh <- fmt.Errorf("goroutine %d illegal action %q", g, out.ActionKey)
				return
			}
			sr, err := http.Get(srv.URL + "/stats")
			if err != nil {
				errCh <- fmt.Errorf("goroutine %d /stats: %w", g, err)
				return
			}
			sr.Body.Close()
		}()
	}
	wg.Wait()
	close(errCh)
	for e := range errCh {
		t.Fatal(e)
	}
}
