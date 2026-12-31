package main

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"arknova.training/internal/game"
)

// FrameInfo summarizes the resolved Rust decision frame and turn context extracted
// purely from public observation, legal_actions, and public history_keys.
type FrameInfo struct {
	Kind           string
	Actor          int
	InferredAction string
	TurnBoost      int
	DiscardBoost   string
	LegalVerbs     map[string]int
}

// BuildGoState constructs a strictly zero-leak Go *game.State from arkos_bot_api's
// ChooseActionRequest. Hidden fields (deck order, opponent hands, opponent final cards,
// opponent stored cards, opponent draft packets, RNG seed) are NEVER read.
func BuildGoState(req *ChooseActionRequest, parsed []ParsedActionKey) (*game.State, FrameInfo, error) {
	obs := &req.Observation
	seat := req.Seat
	nPlayers := req.Config.NPlayers
	if nPlayers <= 0 {
		nPlayers = len(obs.Players)
	}
	if nPlayers <= 0 {
		nPlayers = 2
	}
	if seat < 0 || seat >= nPlayers {
		return nil, FrameInfo{}, fmt.Errorf("invalid seat %d for n_players=%d", seat, nPlayers)
	}

	ruleset := strings.ToLower(strings.TrimSpace(req.Config.Ruleset))
	if ruleset != "base" && ruleset != "marine" {
		ruleset = "marine"
	}

	verbs := make(map[string]int, 8)
	for _, p := range parsed {
		if p.Verb != "" {
			verbs[p.Verb]++
		}
	}
	frameKind := resolveFrameKind(obs, parsed, verbs)
	info := FrameInfo{
		Kind:       frameKind,
		Actor:      seat,
		LegalVerbs: verbs,
	}

	goMaps := make([]string, nPlayers)
	for i := 0; i < nPlayers; i++ {
		if i < len(req.Config.SeatMaps) && req.Config.SeatMaps[i] != "" {
			goMaps[i] = PyMapToGo(req.Config.SeatMaps[i])
		} else if len(req.Config.SeatMaps) > 0 {
			goMaps[i] = PyMapToGo(req.Config.SeatMaps[0])
		} else {
			goMaps[i] = "0"
		}
	}

	promos := normalizePromoPacks(req.Config.PromoPacks)
	actionCardsMode := "base"
	if ruleset == "marine" && req.Config.MarineDraft {
		actionCardsMode = "draft"
	}

	// Collect all visible card IDs (strictly public + viewer's own cards) so neutral dummy
	// cards assigned to deck/hidden opponent zones NEVER collide with any visible card.
	visible := collectVisibleCards(obs, seat, parsed)
	dummies := newDummyPool(ruleset, visible)

	// Build State shell with constant deterministic Seed=1 (never config.Seed).
	st := &game.State{
		InitialReputation: game.InitialReputation,
		Version:           game.RulesVersion,
		Seed:              1,
		Ruleset:           ruleset,
		Options: game.GameOptions{
			PlayMode:     "early-access",
			RulesProfile: "bga",
			Peaceful:     req.Config.Peaceful,
			Ruleset:      ruleset,
			ActionCards:  actionCardsMode,
			PromoPacks:   promos,
			MapMode:      "chosen",
			Maps:         goMaps,
		},
		Break:            obs.BreakPos,
		BreakLimit:       breakLimitForPlayers(nPlayers),
		Round:            1,
		FinalTriggered:   obs.EndBy != nil,
		FinalLeft:        projectedFinalLeft(obs, frameKind),
		ObjectivesChosen: obs.FinalCardDiscarded,
		InBreak:          frameKind == "break" || frameKind == "token",
		BonusTiles:       convertBonusTiles(obs.BonusTiles, ruleset),
		DisplayMarks:     copyStringIntMap(obs.DisplayMarks),
		Discard:          append([]string{}, obs.Discard...),
		Donations:        make([]int, max(0, obs.Donations)),
		Messages:         []string{},
		Pending:          []game.Choice{},
		Revealed:         []string{},
	}

	// Display (hidden during setup/actionDraft to match Go State.Project contract).
	if frameKind == "action_draft" || frameKind == "setup_keep" {
		st.Display = []string{}
	} else {
		st.Display = make([]string, len(obs.Display))
		for i, sp := range obs.Display {
			if sp != nil {
				st.Display[i] = *sp
			}
		}
	}

	// Projects (base + published).
	st.Projects = buildProjects(obs, ruleset)

	// Players (strict zero-leakage for idx != seat).
	st.Players = make([]game.Player, nPlayers)
	rawByIdx := make(map[int]*RawPlayer, len(obs.Players))
	for i := range obs.Players {
		rawByIdx[obs.Players[i].Idx] = &obs.Players[i]
	}

	totalTurns := 0
	for i := 0; i < nPlayers; i++ {
		rp := rawByIdx[i]
		pl := buildGoPlayer(i, goMaps[i], rp, obs, seat, dummies)
		totalTurns += pl.TurnsTaken
		st.Players[i] = pl
	}
	st.Turn = totalTurns
	if st.Turn == 0 && frameKind != "action_draft" && frameKind != "setup_keep" {
		st.Turn = 1
	}
	st.Round = estimateRoundFromHistory(req.HistoryKeys, totalTurns)
	st.Active = obs.Current
	if st.Active < 0 || st.Active >= nPlayers {
		st.Active = seat
	}

	// Synchronize association board availability (Used map) with Rust's partner_zoos_available,
	// universities_available, and animal_university_taken.
	syncAssociationSupplies(st, obs)

	// Fill hidden piles with distinct neutral non-wave dummy IDs so Go's Apply (including
	// multi-card discards in Break and blind draws) never collides or fails uniqueness.
	deckSize := obs.DeckSize
	if deckSize <= 0 && !obs.Over {
		deckSize = 0
	}
	st.Deck = dummies.takeZoo(deckSize)
	st.ObjectiveDeck = dummies.takeEndgame(obs.FinalDeckSize)
	st.ObjectiveDiscard = dummies.takeEndgame(obs.FinalDiscardSize)
	st.UnusedProjects = dummies.takeBaseProject(obs.BaseProjectDeckSize)

	// Populate Phase, ActionDraft, Pending, Resolution, and turn-history flags.
	configureFrameState(st, obs, seat, parsed, req.HistoryKeys, &info)

	return st, info, nil
}

func resolveFrameKind(obs *RawObservation, parsed []ParsedActionKey, verbs map[string]int) string {
	if obs.StackTop != nil && obs.StackTop.Kind != "" {
		return obs.StackTop.Kind
	}
	if obs.Over {
		return "final_scoring"
	}
	if obs.ActionDraft != nil || verbs["draft"] > 0 {
		return "action_draft"
	}
	if verbs["keep"] > 0 {
		// Distinguish setup_keep (4/5 cards) from ab_resist (1 card).
		for _, p := range parsed {
			if p.Verb == "keep" && len(p.Args) > 2 {
				return "setup_keep"
			}
		}
		return "ab_resist"
	}
	if verbs["act"] > 0 || verbs["xtoken"] > 0 {
		return "turn"
	}
	if verbs["build"] > 0 || verbs["build_extra"] > 0 || verbs["engineer"] > 0 {
		return "act_build"
	}
	if verbs["place"] > 0 {
		for _, p := range parsed {
			if p.Verb == "place" && len(p.Args) == 2 {
				return "sponsor_building"
			}
		}
		return "free_build"
	}
	if verbs["sponsor_money_mode"] > 0 || verbs["sponsor_play_mode"] > 0 {
		return "sponsors_mode"
	}
	if verbs["break"] > 0 {
		return "act_sponsors"
	}
	if verbs["aquarium_play"] > 0 || verbs["aquarium_play_display"] > 0 || verbs["take_small"] > 0 {
		return "act_animals"
	}
	if verbs["play"] > 0 || verbs["play_display"] > 0 {
		// Distinguish animals vs sponsors by arg structure (animals have housing arg at index 2).
		for _, p := range parsed {
			if p.Verb == "play" || p.Verb == "play_display" {
				if len(p.Args) >= 3 && asString(p.Args[2]) != "sponsor_discount" {
					return "act_animals"
				}
			}
		}
		return "act_sponsors"
	}
	if verbs["partner_zoo"] > 0 || verbs["university"] > 0 || verbs["support"] > 0 ||
		verbs["play_project"] > 0 || verbs["play_project_display"] > 0 ||
		verbs["release"] > 0 || verbs["play_release"] > 0 || verbs["play_release_display"] > 0 ||
		verbs["donate"] > 0 || verbs["determination"] > 0 || verbs["hire_worker"] > 0 ||
		verbs["take_card_instead"] > 0 {
		return "act_association"
	}
	if verbs["snap"] > 0 || verbs["snap_two"] > 0 || verbs["deck"] > 0 || verbs["display"] > 0 {
		return "act_cards"
	}
	if verbs["discard_final"] > 0 {
		return "discard_final"
	}
	if verbs["discard"] > 0 {
		return "discard_hand"
	}
	if verbs["worker"] > 0 {
		return "upgrade_or_worker"
	}
	if verbs["upgrade"] > 0 {
		return "upgrade"
	}
	if verbs["tile"] > 0 || verbs["money"] > 0 || verbs["appeal"] > 0 {
		return "conservation_tile"
	}
	if verbs["token"] > 0 {
		return "token"
	}
	if verbs["reef"] > 0 {
		return "marine_reef_order"
	}
	if verbs["cube"] > 0 || verbs["project"] > 0 {
		return "marine_project_reward_order"
	}
	if verbs["take"] > 0 || verbs["replenish"] > 0 {
		return "ab_snap"
	}
	if verbs["pick"] > 0 {
		return "ab_pick"
	}
	if verbs["clever"] > 0 || verbs["pay"] > 0 {
		return "clever"
	}
	if verbs["multiplier"] > 0 {
		return "place_multiplier"
	}
	if verbs["discard_display"] > 0 || verbs["discard_hand"] > 0 {
		return "marine_digging"
	}
	if verbs["return_worker"] > 0 {
		return "marine_return_worker"
	}
	if verbs["adapt"] > 0 {
		return "marine_adapt"
	}
	if verbs["mark"] > 0 {
		return "marine_mark"
	}
	if verbs["sell"] > 0 {
		return "sell"
	}
	if verbs["tuck"] > 0 {
		return "marine_pouch"
	}
	if verbs["glide"] > 0 {
		return "marine_glide"
	}
	if verbs["shark_attack"] > 0 {
		return "marine_shark_attack"
	}
	if verbs["sawing"] > 0 {
		return "marine_sawing"
	}
	if verbs["migrate_aquarium"] > 0 {
		return "move_aquarium"
	}
	if verbs["move"] > 0 {
		return "move_animals"
	}
	if verbs["repeat"] > 0 {
		return "multiplier_repeat"
	}
	if verbs["store_card"] > 0 {
		return "map_store_card"
	}
	if verbs["claim_continent"] > 0 {
		return "map_continent_reward"
	}
	if verbs["rescue"] > 0 {
		return "map_rescue_animal"
	}
	if verbs["copy"] > 0 {
		return "marine_symbiosis"
	}
	if verbs["expand_enclosure"] > 0 {
		return "marine_sponsor_expand"
	}
	if verbs["lift"] > 0 || verbs["relocate_selected"] > 0 {
		return "marine_reconstruct_lift"
	}
	if verbs["relocate_building"] > 0 || verbs["cancel_relocation"] > 0 {
		return "marine_reconstruct_place"
	}
	if verbs["copy_uncovered_bonus"] > 0 {
		return "archaeologist_bonus"
	}
	if verbs["kind"] > 0 {
		return "marine_sponsor_waza"
	}
	if verbs["dive"] > 0 || verbs["discard_person"] > 0 {
		return "marine_sponsor_expedition"
	}
	if verbs["search"] > 0 {
		return "marine_university_search"
	}
	if verbs["reveal"] > 0 {
		return "marine_hunter_proof"
	}
	if verbs["boost"] > 0 {
		return "ab_boost"
	}
	if verbs["target"] > 0 {
		return "ab_pilfer_pick"
	}
	if verbs["card"] > 0 {
		return "ab_pilfer"
	}
	if verbs["kiosk"] > 0 {
		return "marine_glide_reward"
	}
	if verbs["x_for_reputation"] > 0 || verbs["money_for_reputation"] > 0 ||
		verbs["sponsor_discard_money"] > 0 || verbs["sponsor_discard_coupon"] > 0 ||
		verbs["sponsor_discard_play"] > 0 || verbs["sponsor_discard_snap"] > 0 {
		return "sponsors_extra_before"
	}
	if verbs["x_for_money"] > 0 || verbs["money_for_x"] > 0 {
		return "marine_trade"
	}
	return "turn"
}

func normalizePromoPacks(packs []string) []string {
	if len(packs) == 0 {
		return nil
	}
	seen := map[string]bool{}
	var out []string
	for _, raw := range packs {
		s := strings.ToLower(strings.TrimSpace(raw))
		switch s {
		case "", "none":
			continue
		case "all":
			for _, p := range []string{"arcade", "dice-tower-2024"} {
				if !seen[p] {
					seen[p] = true
					out = append(out, p)
				}
			}
		case "arcade", "dice-tower-2024":
			if !seen[s] {
				seen[s] = true
				out = append(out, s)
			}
		}
	}
	sort.Strings(out)
	return out
}

func projectedFinalLeft(obs *RawObservation, frameKind string) int {
	if obs.EndBy == nil || obs.FinalTurns == nil {
		return -1
	}
	if obs.Over || frameKind == "final_scoring" {
		return 0
	}
	if frameKind == "next_turn" {
		return max(0, *obs.FinalTurns)
	}
	return max(1, *obs.FinalTurns+1)
}

func convertBonusTiles(raw map[string][]string, ruleset string) map[string][]string {
	out := map[string][]string{
		"5": {},
		"8": {},
	}
	if ruleset == "marine" {
		out["reputation"] = []string{}
	}
	for k, list := range raw {
		gk := k
		if k == "15" {
			gk = "reputation"
		}
		mapped := make([]string, 0, len(list))
		for _, t := range list {
			mapped = append(mapped, pyTileToGo(t))
		}
		out[gk] = mapped
	}
	return out
}

func copyStringIntMap(in map[string]int) map[string]int {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string]int, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func buildProjects(obs *RawObservation, ruleset string) []game.Project {
	meta := getCatalogMeta().projectsByRuleset[ruleset]
	makeProj := func(pid, row string) game.Project {
		pm := meta[pid]
		p := game.Project{
			Row:        row,
			ID:         pid,
			Name:       pm.Name,
			Tag:        pm.Tag,
			Thresholds: append([]int{}, pm.Thresholds...),
			Rewards:    append([]int{}, pm.Rewards...),
		}
		if p.Name == "" {
			p.Name = pid
		}
		nSlots := len(p.Thresholds)
		if nSlots == 0 {
			nSlots = 3
		}
		p.Occupied = make([]int, nSlots)
		for i := range p.Occupied {
			p.Occupied[i] = -1
		}
		if tokMap, ok := obs.ProjectTokens[pid]; ok {
			for posStr, owner := range tokMap {
				pos, err := strconv.Atoi(posStr)
				if err != nil || pos < 1 || pos > len(p.Occupied) {
					continue
				}
				if s, ok := owner.(string); ok && s == "blocked" {
					p.Occupied[pos-1] = -2
				} else if seatIdx, ok := asInt(owner); ok {
					p.Occupied[pos-1] = seatIdx
				}
			}
		}
		return p
	}

	out := make([]game.Project, 0, len(obs.BaseProjects)+len(obs.Projects))
	for _, pid := range obs.BaseProjects {
		out = append(out, makeProj(pid, "base"))
	}
	for _, pid := range obs.Projects {
		out = append(out, makeProj(pid, "published"))
	}
	return out
}

func buildGoPlayer(idx int, goMapID string, rp *RawPlayer, obs *RawObservation, viewerSeat int, dummies *dummyPool) game.Player {
	p := game.Player{
		ID:                 idx,
		Name:               fmt.Sprintf("P%d", idx),
		MapID:              goMapID,
		Money:              25,
		Appeal:             idx,
		Reputation:         1,
		Workers:            1,
		Available:          1,
		Used:               map[string]int{},
		AssociationWorkers: map[string]int{},
		Actions:            []game.ActionCard{},
		Hand:               []string{},
		Played:             []string{},
		Enclosures:         []game.Enclosure{},
		Partners:           []string{},
		Universities:       []string{},
		Claimed:            []string{},
		Bonuses:            []string{},
		Supports:           []game.ProjectSupport{},
		Objectives:         []string{},
	}
	if rp == nil {
		for _, k := range game.ActionKinds {
			p.Actions = append(p.Actions, game.ActionCard{Kind: k})
		}
		return p
	}

	p.Money = rp.Money
	p.Appeal = rp.Appeal
	p.Conservation = rp.Conservation
	p.Reputation = rp.Reputation
	p.X = rp.XTokens
	p.Workers = rp.Workers
	p.TurnsTaken = rp.TurnsTaken
	p.Income = appealIncome(rp.Appeal)
	p.Score = game.BGAScore(rp.Appeal, rp.Conservation)
	p.DiscardBoostUnlocked = rp.DiscardBoostUnlocked
	p.Played = append([]string{}, rp.ZooCards...)
	p.Rescued = append([]string{}, rp.RescuedAnimals...)
	p.Partners = append([]string{}, rp.PartnerZoos...)
	p.Camouflages = append([]string{}, rp.Camouflages...)
	p.ClaimedContinents = append([]string{}, rp.ClaimedContinents...)

	for _, u := range rp.Universities {
		p.Universities = append(p.Universities, pyUniToGo(u))
	}

	// Workers out / available.
	workersOutSum := 0
	for k, v := range rp.WorkersOut {
		if v <= 0 {
			continue
		}
		gk := pyTaskToGo(k)
		p.AssociationWorkers[gk] += v
		p.Used[gk] += v
		workersOutSum += v
	}
	p.Available = max(0, rp.Workers-workersOutSum)

	// Actions, upgrades, variants, venom/constriction/multipliers.
	upSet := map[string]bool{}
	for _, u := range rp.Upgraded {
		upSet[u] = true
	}
	slots := rp.Slots
	if len(slots) == 0 {
		slots = game.ActionKinds
	}
	mults := map[string]int{}
	for _, ak := range slots {
		ac := game.ActionCard{
			Kind:     ak,
			Upgraded: upSet[ak],
			Variant:  rp.ActionVariants[ak],
		}
		for _, tok := range rp.ActionTokens[ak] {
			switch tok {
			case "venom":
				ac.Venom = true
			case "constriction":
				ac.Constricted = true
			case "multiplier":
				mults[ak]++
			}
		}
		p.Actions = append(p.Actions, ac)
	}
	if len(mults) > 0 {
		p.Multipliers = mults
	}

	// Buildings / Enclosures (preserving Rust 0-based ID -> Go 1-based ID+1).
	housingByBld := map[int][]string{}
	housingSpaces := map[int]map[string]int{}
	for aid, pair := range rp.Housing {
		bid, sp := pair[0], pair[1]
		housingByBld[bid] = append(housingByBld[bid], aid)
		if housingSpaces[bid] == nil {
			housingSpaces[bid] = map[string]int{}
		}
		housingSpaces[bid][aid] = sp
	}
	for bid := range housingByBld {
		sort.Strings(housingByBld[bid])
	}
	for _, b := range rp.Buildings {
		if b.Kind == "removed" || len(b.Cells) == 0 {
			continue
		}
		cells := make([]game.Hex, len(b.Cells))
		for j, c := range b.Cells {
			cells[j] = game.Hex{Q: c[0], R: c[1]}
		}
		sort.Slice(cells, func(a, b int) bool {
			if cells[a].Q != cells[b].Q {
				return cells[a].Q < cells[b].Q
			}
			return cells[a].R < cells[b].R
		})
		enc := game.Enclosure{
			ID:    b.ID + 1,
			Kind:  normRustBuildingToGo(b.Kind, b.Name),
			Cells: cells,
		}
		aids := housingByBld[b.ID]
		if len(aids) == 1 && enc.Kind == "enclosure" {
			enc.Animal = aids[0]
		} else if enc.Kind == "enclosure" && b.Occupied {
			enc.Animal = "_occupied"
		}
		if len(housingSpaces[b.ID]) > 0 || b.Used > 0 {
			spMap := map[string]int{}
			coveredUsed := 0
			for aid, n := range housingSpaces[b.ID] {
				spMap[aid] = n
				coveredUsed += n
			}
			if b.Used > coveredUsed {
				spMap["_used"] = b.Used - coveredUsed
			}
			if len(spMap) > 0 {
				enc.Spaces = spMap
			}
		}
		p.Enclosures = append(p.Enclosures, enc)
	}

	// Bonus tiles (claimed & used).
	for _, t := range rp.ClaimedTrackTiles {
		p.BonusTiles = append(p.BonusTiles, pyTileToGo(t))
	}
	for _, t := range rp.UsedTrackTiles {
		p.UsedBonusTiles = append(p.UsedBonusTiles, pyTileToGo(t))
	}

	// Conservation milestone claims (5 and 8) inferred from conservation count.
	if p.Conservation >= 5 {
		p.ConservationClaims = append(p.ConservationClaims, 5)
	}
	if p.Conservation >= 8 {
		p.ConservationClaims = append(p.ConservationClaims, 8)
	}

	// Development claims.
	for _, ds := range rp.DevelopmentClaims {
		if n, err := strconv.Atoi(ds); err == nil {
			p.DevelopmentClaims = append(p.DevelopmentClaims, n)
		}
	}
	sort.Ints(p.DevelopmentClaims)

	// Card tokens vs Sponsor choices (Waza small/large).
	cardToks := map[string]int{}
	spChoices := map[string]string{}
	for cid, v := range rp.CardTokens {
		if s, ok := v.(string); ok {
			spChoices[cid] = s
		} else if n, ok := asInt(v); ok {
			cardToks[cid] = n
		}
	}
	if len(cardToks) > 0 {
		p.CardTokens = cardToks
	}
	if len(spChoices) > 0 {
		p.SponsorChoices = spChoices
	}

	// Project cube bonuses already removed from map left edge (`tokens[tk] == false`).
	for tk, onMap := range rp.Tokens {
		if !onMap {
			if bid := projectCubeID(goMapID, tk); bid != "" {
				p.Bonuses = append(p.Bonuses, bid)
			}
		}
	}

	// Claimed projects & support history.
	claimedSet := map[string]bool{}
	for pid, slotsMap := range obs.ProjectTokens {
		for _, owner := range slotsMap {
			if seatIdx, ok := asInt(owner); ok && seatIdx == idx {
				claimedSet[pid] = true
			}
		}
	}
	for pid := range claimedSet {
		p.Claimed = append(p.Claimed, pid)
	}
	sort.Strings(p.Claimed)

	for _, item := range rp.SupportHistory {
		if len(item) >= 3 {
			p.Supports = append(p.Supports, game.ProjectSupport{
				ID:  asString(item[0]),
				Row: asString(item[1]),
				Tag: asString(item[2]),
			})
		}
	}

	// STRICT ZERO-LEAKAGE BOUNDARY:
	// Only the active viewer seat receives its own private cards.
	// Opponents NEVER have their private cards read even if accidentally populated in JSON.
	if idx == viewerSeat {
		p.Hand = append([]string{}, rp.Hand...)
		p.Objectives = append([]string{}, rp.FinalCards...)
		p.Stored = append([]string{}, rp.StoredCards...)
		if len(rp.Tucked) > 0 {
			p.Pouch = append([]string{}, rp.Tucked...)
		}
		if len(rp.MarinePouches) > 0 {
			p.Tucked = make(map[string][]string, len(rp.MarinePouches))
			for k, v := range rp.MarinePouches {
				p.Tucked[k] = append([]string{}, v...)
			}
		}
	} else {
		handSize := 0
		if rp.HandSize != nil {
			handSize = *rp.HandSize
		} else {
			handSize = len(rp.Hand)
		}
		p.Hand = dummies.takeZoo(handSize)

		finalCount := 0
		if rp.FinalCardsCount != nil {
			finalCount = *rp.FinalCardsCount
		} else {
			finalCount = len(rp.FinalCards)
		}
		p.Objectives = dummies.takeEndgame(finalCount)

		storedCount := 0
		if rp.StoredCardsCount != nil {
			storedCount = *rp.StoredCardsCount
		} else {
			storedCount = len(rp.StoredCards)
		}
		if storedCount > 0 {
			p.Stored = dummies.takeZoo(storedCount)
		}
	}

	return p
}

func syncAssociationSupplies(st *game.State, obs *RawObservation) {
	if len(st.Players) == 0 {
		return
	}
	availPartner := map[string]bool{}
	for _, c := range obs.PartnerZoosAvailable {
		availPartner[c] = true
	}
	if len(obs.PartnerZoosAvailable) > 0 || obs.StackTop != nil {
		for _, cont := range allContinents {
			if !availPartner[cont] {
				holder := 0
				for i, pl := range st.Players {
					for _, pc := range pl.Partners {
						if pc == cont {
							holder = i
							break
						}
					}
				}
				st.Players[holder].Used["partner:"+cont] = 1
			}
		}
	}

	availUni := map[string]bool{}
	for _, u := range obs.UniversitiesAvailable {
		availUni[u] = true
	}
	if len(obs.UniversitiesAvailable) > 0 || obs.StackTop != nil {
		for _, pyU := range baseUnisPy {
			if !availUni[pyU] {
				goU := pyUniToGo(pyU)
				holder := 0
				for i, pl := range st.Players {
					for _, pu := range pl.Universities {
						if pu == goU {
							holder = i
							break
						}
					}
				}
				st.Players[holder].Used["university:"+goU] = 1
			}
		}
	}
	if obs.AnimalUniversityTaken {
		holder := 0
		for i, pl := range st.Players {
			for _, pu := range pl.Universities {
				if strings.HasPrefix(pu, "animal:") {
					holder = i
					break
				}
			}
		}
		st.Players[holder].Used["university:animal"] = 1
	}
}

func collectVisibleCards(obs *RawObservation, viewerSeat int, parsed []ParsedActionKey) map[string]bool {
	vis := map[string]bool{}
	for _, sp := range obs.Display {
		if sp != nil && *sp != "" {
			vis[*sp] = true
		}
	}
	for _, id := range obs.Discard {
		vis[id] = true
	}
	for _, id := range obs.BaseProjects {
		vis[id] = true
	}
	for _, id := range obs.Projects {
		vis[id] = true
	}
	for _, pl := range obs.Players {
		for _, id := range pl.ZooCards {
			vis[id] = true
		}
		for _, id := range pl.PublicHand {
			vis[id] = true
		}
		if pl.Idx == viewerSeat {
			for _, id := range pl.Hand {
				vis[id] = true
			}
			for _, id := range pl.FinalCards {
				vis[id] = true
			}
			for _, id := range pl.StoredCards {
				vis[id] = true
			}
			for _, id := range pl.Tucked {
				vis[id] = true
			}
			for _, arr := range pl.MarinePouches {
				for _, id := range arr {
					vis[id] = true
				}
			}
		}
	}
	// Also mark any card IDs explicitly revealed in legal_actions (e.g. ab_hunter/ab_pick/ab_resist).
	for _, p := range parsed {
		if len(p.Args) < 2 {
			continue
		}
		for _, arg := range p.Args[1:] {
			if s, ok := arg.(string); ok && len(s) == 3 && s[0] >= '0' && s[0] <= '9' {
				vis[s] = true
			}
		}
	}
	return vis
}

type dummyPool struct {
	zoo      []string
	zooPos   int
	endgame  []string
	endPos   int
	baseProj []string
	bpPos    int
}

func newDummyPool(ruleset string, visible map[string]bool) *dummyPool {
	meta := getCatalogMeta()
	dp := &dummyPool{}
	// First prefer non-wave cards not visible anywhere; then fall back to remaining non-visible cards.
	added := map[string]bool{}
	for _, id := range meta.neutralZooCards[ruleset] {
		if !visible[id] && !added[id] {
			dp.zoo = append(dp.zoo, id)
			added[id] = true
		}
	}
	for _, id := range meta.allZooCards[ruleset] {
		if !visible[id] && !added[id] {
			dp.zoo = append(dp.zoo, id)
			added[id] = true
		}
	}
	if len(dp.zoo) == 0 {
		dp.zoo = []string{"401"}
	}
	for _, id := range meta.endgameCards[ruleset] {
		if !visible[id] {
			dp.endgame = append(dp.endgame, id)
		}
	}
	if len(dp.endgame) == 0 {
		dp.endgame = []string{"001"}
	}
	for _, id := range meta.baseProjectCards[ruleset] {
		if !visible[id] {
			dp.baseProj = append(dp.baseProj, id)
		}
	}
	if len(dp.baseProj) == 0 {
		dp.baseProj = []string{"101"}
	}
	return dp
}

func (d *dummyPool) takeZoo(n int) []string {
	if n <= 0 {
		return []string{}
	}
	out := make([]string, n)
	for i := 0; i < n; i++ {
		out[i] = d.zoo[d.zooPos%len(d.zoo)]
		d.zooPos++
	}
	return out
}

func (d *dummyPool) takeEndgame(n int) []string {
	if n <= 0 {
		return []string{}
	}
	out := make([]string, n)
	for i := 0; i < n; i++ {
		out[i] = d.endgame[d.endPos%len(d.endgame)]
		d.endPos++
	}
	return out
}

func (d *dummyPool) takeBaseProject(n int) []string {
	if n <= 0 {
		return []string{}
	}
	out := make([]string, n)
	for i := 0; i < n; i++ {
		out[i] = d.baseProj[d.bpPos%len(d.baseProj)]
		d.bpPos++
	}
	return out
}

type turnTailContext struct {
	action          string
	boost           int
	discardBoost    string
	harborUsed      bool
	builtTasks      []string
	builtSpaces     int
	extraBuildDone  bool
	animalsPlayed   []string
	sponsorsPlayed  []string
	assocTasks      []string
	assocSpentPower int
	donated         bool
	cardsDrawn      int
	sponsorMode     string
}

func parseTurnHistoryTail(historyKeys []string) turnTailContext {
	ctx := turnTailContext{}
	if len(historyKeys) == 0 {
		return ctx
	}
	// Scan backward to find the start of the active action (["act", action, x, ...]).
	startIdx := -1
	parsedTail := make([][]any, 0, 16)
	limit := max(0, len(historyKeys)-24)
	for i := len(historyKeys) - 1; i >= limit; i-- {
		_, args, err := CanonicalizeActionKey(historyKeys[i])
		if err != nil || len(args) == 0 {
			continue
		}
		verb := asString(args[0])
		if verb == "draft" || verb == "keep" || verb == "xtoken" {
			break
		}
		parsedTail = append(parsedTail, args)
		if verb == "act" {
			startIdx = len(parsedTail) - 1
			break
		}
	}
	if startIdx < 0 {
		// Still inspect recent pre-action harbor in current turn.
		for _, args := range parsedTail {
			if asString(args[0]) == "harbor" {
				ctx.harborUsed = true
			}
		}
		return ctx
	}
	// Walk forward from startIdx down to 0 (chronological order).
	for j := startIdx; j >= 0; j-- {
		args := parsedTail[j]
		verb := asString(args[0])
		switch verb {
		case "act":
			if len(args) >= 3 {
				ctx.action = asString(args[1])
				if b, ok := asInt(args[2]); ok {
					ctx.boost = b
				}
			}
			if len(args) >= 4 {
				ctx.discardBoost = asString(args[len(args)-1])
			}
		case "harbor":
			ctx.harborUsed = true
		case "build":
			if len(args) >= 3 {
				bk := normRustBuildingToGo(asString(args[1]), nil)
				sz, _ := asInt(args[2])
				ctx.builtTasks = append(ctx.builtTasks, fmt.Sprintf("%s:%d", bk, sz))
				ctx.builtSpaces += sz
			}
		case "build_extra":
			ctx.extraBuildDone = true
		case "play", "play_display", "aquarium_play", "aquarium_play_display":
			if ctx.action == "animals" {
				ctx.animalsPlayed = append(ctx.animalsPlayed, asString(args[1]))
			} else if ctx.action == "sponsors" {
				ctx.sponsorsPlayed = append(ctx.sponsorsPlayed, asString(args[1]))
			}
		case "sponsor_money_mode":
			ctx.sponsorMode = "money"
		case "sponsor_play_mode":
			ctx.sponsorMode = "play"
		case "reputation":
			if ctx.action == "association" {
				ctx.assocTasks = append(ctx.assocTasks, "reputation")
				ctx.assocSpentPower += max(0, 2-2*extractExtraWorkers(args))
			}
		case "partner_zoo":
			if ctx.action == "association" {
				ctx.assocTasks = append(ctx.assocTasks, "partner")
				ctx.assocSpentPower += max(0, 3-2*extractExtraWorkers(args))
			}
		case "university":
			if ctx.action == "association" {
				ctx.assocTasks = append(ctx.assocTasks, "university")
				ctx.assocSpentPower += max(0, 4-2*extractExtraWorkers(args))
			}
		case "hire_worker", "support", "play_project", "play_project_display", "release", "play_release", "play_release_display":
			if ctx.action == "association" {
				ctx.assocTasks = append(ctx.assocTasks, "project")
				ctx.assocSpentPower += max(0, 5-2*extractExtraWorkers(args))
			}
		case "donate":
			ctx.donated = true
		case "deck", "display":
			if ctx.action == "cards" {
				ctx.cardsDrawn++
			}
		}
	}
	return ctx
}

func extractExtraWorkers(args []any) int {
	if len(args) >= 3 && asString(args[len(args)-2]) == "extra_workers" {
		if n, ok := asInt(args[len(args)-1]); ok {
			return n
		}
	}
	return 0
}

func playerActionCard(p *game.Player, kind string) (slotStrength int, upgraded bool, variant int) {
	str, up := game.ActionSlotPower(p, kind)
	if str <= 0 {
		str = 1
	}
	for _, a := range p.Actions {
		if a.Kind == kind {
			return str, up || a.Upgraded, a.Variant
		}
	}
	return str, up, 0
}

func configureFrameState(st *game.State, obs *RawObservation, seat int, parsed []ParsedActionKey, historyKeys []string, info *FrameInfo) {
	if obs.Over || info.Kind == "final_scoring" {
		st.Phase = "ended"
		return
	}

	tail := parseTurnHistoryTail(historyKeys)
	info.InferredAction = tail.action
	info.TurnBoost = tail.boost
	info.DiscardBoost = tail.discardBoost

	p := &st.Players[seat]
	if tail.harborUsed {
		p.HarborUsed = true
	}
	if tail.discardBoost != "" {
		p.DiscardBoostUsed = true
	}

	switch info.Kind {
	case "action_draft":
		st.Phase = "actionDraft"
		n := len(st.Players)
		ad := &game.ActionDraft{
			Round:     1,
			Packets:   make([][]string, n),
			Kept:      make([][]string, n),
			Required:  make([][]string, n),
			Submitted: make([]bool, n),
			Final:     make([][]string, n),
		}
		if obs.ActionDraft != nil {
			ad.Round = obs.ActionDraft.Round
			if len(obs.ActionDraft.Submitted) == n {
				copy(ad.Submitted, obs.ActionDraft.Submitted)
			}
			// STRICT ZERO-LEAK: Only copy viewer seat's packet/kept/required/final.
			if seat < len(obs.ActionDraft.Packets) && !obs.ActionDraft.Packets[seat].Hidden {
				ad.Packets[seat] = append([]string{}, obs.ActionDraft.Packets[seat].Cards...)
			}
			if seat < len(obs.ActionDraft.Kept) {
				ad.Kept[seat] = append([]string{}, obs.ActionDraft.Kept[seat]...)
			}
			if seat < len(obs.ActionDraft.Required) && obs.ActionDraft.Required[seat] != nil && *obs.ActionDraft.Required[seat] != "" {
				ad.Required[seat] = []string{*obs.ActionDraft.Required[seat]}
			}
			if seat < len(obs.ActionDraft.Final) {
				ad.Final[seat] = append([]string{}, obs.ActionDraft.Final[seat]...)
			}
		}
		// Fallback: infer packet/kept directly from legal_actions if observation omitted them.
		if ad.Round < 3 && len(ad.Packets[seat]) == 0 {
			for _, lk := range parsed {
				if lk.Verb == "draft" && len(lk.Args) == 2 {
					ad.Packets[seat] = append(ad.Packets[seat], asString(lk.Args[1]))
				}
			}
		} else if ad.Round == 3 && len(ad.Kept[seat]) == 0 {
			seen := map[string]bool{}
			for _, lk := range parsed {
				if lk.Verb == "draft" && len(lk.Args) == 3 {
					for _, idx := range []int{1, 2} {
						id := asString(lk.Args[idx])
						if !seen[id] {
							seen[id] = true
							ad.Kept[seat] = append(ad.Kept[seat], id)
						}
					}
				}
			}
		}
		st.ActionDraft = ad
		if ad.Round == 3 {
			st.Pending = []game.Choice{{Player: seat, Kind: "actionDraftFinal", Count: 2, Reason: "Action draft final"}}
		} else {
			st.Pending = []game.Choice{{Player: seat, Kind: "actionDraftPick", Count: 1, Reason: "Action draft pick"}}
		}

	case "setup_keep":
		st.Phase = "setup"
		want := 4
		for _, lk := range parsed {
			if lk.Verb == "keep" && len(lk.Args) > 1 {
				want = len(lk.Args) - 1
				break
			}
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "keep", Count: want, Reason: "Opening keep"}}

	case "turn":
		st.Phase = "playing"
		st.Active = seat
		st.Pending = nil
		st.Resolution = nil

	case "discard_hand":
		st.Phase = "playing"
		// In Break, player may need to discard down to handLimit; Go evaluates keeping best subset.
		handLim := 3
		for _, u := range p.Universities {
			if u == "hand" {
				handLim = 5
			}
		}
		for _, bt := range p.BonusTiles {
			if bt == "snap_and_hand_limit_1" {
				handLim++
			}
		}
		cnt := 1
		if obs.BreakPos >= st.BreakLimit && len(p.Hand) > handLim {
			cnt = len(p.Hand) - handLim
			st.InBreak = true
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "discard", Count: cnt, Reason: "Discard hand"}}

	case "discard_final":
		st.Phase = "playing"
		st.Pending = []game.Choice{{Player: seat, Kind: "objective", Count: 1, Reason: "Discard final scoring card"}}

	case "upgrade":
		st.Phase = "playing"
		st.Pending = []game.Choice{{Player: seat, Kind: "upgrade", Count: 1, Reason: "Upgrade action card"}}

	case "upgrade_or_worker":
		st.Phase = "playing"
		st.Pending = []game.Choice{{Player: seat, Kind: "milestone", Count: 1, Reason: "Upgrade or hire worker"}}

	case "conservation_tile":
		st.Phase = "playing"
		if info.LegalVerbs["appeal"] > 0 {
			st.Pending = []game.Choice{{Player: seat, Kind: "reputationBonus", Count: 15, Reason: "Reputation bonus tile"}}
		} else {
			space := inferConservationTileSpace(st, parsed)
			st.Pending = []game.Choice{{Player: seat, Kind: "conservationBonus", Count: space, Reason: "Conservation bonus tile"}}
		}

	case "act_build":
		st.Phase = "playing"
		slotStr, up, variant := playerActionCard(p, "build")
		power := slotStr + tail.boost
		if tail.discardBoost != "" {
			power++
		}
		budget := power
		if variant == 3 {
			budget++
		}
		rem := max(0, budget-tail.builtSpaces)
		// Ensure Remaining covers the largest legal build size.
		maxLegalBuild := 0
		onlyEngineer := info.LegalVerbs["engineer"] > 0 && info.LegalVerbs["build"] == 0 && info.LegalVerbs["build_extra"] == 0
		var engTargets []string
		seenEng := map[string]bool{}
		for _, lk := range parsed {
			if lk.Verb == "build" && len(lk.Args) >= 3 {
				if sz, ok := asInt(lk.Args[2]); ok && sz > maxLegalBuild {
					maxLegalBuild = sz
				}
			}
			if lk.Verb == "engineer" && len(lk.Args) >= 3 {
				tk := fmt.Sprintf("%s:%s", normRustBuildingToGo(asString(lk.Args[1]), nil), asString(lk.Args[2]))
				if !seenEng[tk] {
					seenEng[tk] = true
					engTargets = append(engTargets, tk)
				}
			}
		}
		if maxLegalBuild > rem {
			rem = maxLegalBuild
		}
		if rem > power && variant != 3 {
			power = rem
		}
		played := len(tail.builtTasks)
		if played == 0 && info.LegalVerbs["done"] > 0 && !tail.extraBuildDone {
			played = 1
		}
		r := &game.Resolution{
			Player:            seat,
			Action:            "build",
			Power:             max(1, power),
			Upgraded:          up,
			Variant:           variant,
			Remaining:         rem,
			Played:            played,
			Tasks:             append([]string{}, tail.builtTasks...),
			ExtraBuildingDone: tail.extraBuildDone,
			Phase:             "main",
			Groups:            [][]game.RuntimeEffect{},
			After:             []game.RuntimeEffect{},
		}
		if onlyEngineer {
			r.Phase = "after"
			r.Closed = true
			r.Input = &game.EffectInput{Kind: "engineerCopy", Source: "217", Cards: engTargets, Count: 1}
			st.Resolution = r
			st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: 1, Reason: "Engineer copy"}}
		} else {
			st.Resolution = r
			st.Pending = []game.Choice{{Player: seat, Kind: "buildNext", Count: rem, Reason: "Build next"}}
		}

	case "free_build", "sponsor_building":
		st.Phase = "playing"
		allowed := inferAllowedFreeBuildings(parsed)
		src := "free_build"
		if info.Kind == "sponsor_building" {
			src = "sponsor_building"
		}
		st.Resolution = &game.Resolution{
			Player:    seat,
			Action:    "effect",
			Power:     1,
			Remaining: 1,
			Phase:     "after",
			Groups:    [][]game.RuntimeEffect{},
			After:     []game.RuntimeEffect{},
			Input:     &game.EffectInput{Kind: "freeBuilding", Source: src, Cards: allowed, Count: 1},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: 1, Reason: "Free building"}}

	case "act_animals":
		st.Phase = "playing"
		slotStr, up, variant := playerActionCard(p, "animals")
		power := slotStr + tail.boost
		if tail.discardBoost != "" {
			power++
		}
		if info.LegalVerbs["take_small"] > 0 {
			var takeCards []string
			for _, lk := range parsed {
				if lk.Verb == "take_small" && len(lk.Args) >= 2 {
					if sl, ok := asInt(lk.Args[1]); ok && sl >= 0 && sl < len(st.Display) && st.Display[sl] != "" {
						takeCards = append(takeCards, st.Display[sl])
					}
				}
			}
			st.Resolution = &game.Resolution{
				Player:   seat,
				Action:   "animals",
				Power:    max(1, power),
				Upgraded: up,
				Variant:  variant,
				Played:   max(1, len(tail.animalsPlayed)),
				Phase:    "after",
				Groups:   [][]game.RuntimeEffect{},
				After:    []game.RuntimeEffect{},
				Input:    &game.EffectInput{Kind: "wazaSmallDisplay", Source: "waza_small", Cards: takeCards, Count: 1},
			}
			st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: 1, Reason: "Waza small display"}}
		} else {
			limit := 1
			if (!up && power >= 5) || (up && power >= 3) {
				limit = 2
			}
			played := len(tail.animalsPlayed)
			if played == 0 && info.LegalVerbs["done"] > 0 {
				played = 1
			}
			rem := max(1, limit-played)
			st.Resolution = &game.Resolution{
				Player:        seat,
				Action:        "animals",
				Power:         max(2, power),
				Upgraded:      up,
				Variant:       variant,
				Remaining:     rem,
				Played:        played,
				AnimalsPlayed: append([]string{}, tail.animalsPlayed...),
				Phase:         "main",
				Groups:        [][]game.RuntimeEffect{},
				After:         []game.RuntimeEffect{},
			}
			st.Pending = []game.Choice{{Player: seat, Kind: "animalNext", Count: rem, Reason: "Animal next"}}
		}

	case "marine_animals_reputation":
		st.Phase = "playing"
		slotStr, up, variant := playerActionCard(p, "animals")
		st.Resolution = &game.Resolution{
			Player:   seat,
			Action:   "animals",
			Power:    max(5, slotStr+tail.boost),
			Upgraded: up,
			Variant:  variant,
			Remaining: 2,
			Phase:    "main",
			Groups:   [][]game.RuntimeEffect{},
			After:    []game.RuntimeEffect{},
			Input:    &game.EffectInput{Kind: "animalReputation", Source: "animals", Count: 1},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: 1, Reason: "Animal reputation"}}

	case "marine_hunter_proof":
		st.Phase = "playing"
		st.Resolution = &game.Resolution{
			Player:    seat,
			Action:    "animals",
			Power:     1,
			Remaining: 1,
			Phase:     "after",
			Groups:    [][]game.RuntimeEffect{},
			After:     []game.RuntimeEffect{},
			Input:     &game.EffectInput{Kind: "marineHunter", Source: "animals_2", Count: 4},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: 1, Reason: "Marine hunter proof"}}

	case "sponsors_mode":
		// Restrict Go's reducer to ONLY "sponsors" (both money mode and play mode,
		// excluding other actions and Mode=="x") via native extraAction["only:sponsors"].
		st.Phase = "playing"
		st.Active = seat
		p.X = min(5, p.X+tail.boost)
		setEffectInput(st, seat, "extraAction", "sponsors", []string{"only:sponsors"}, 1)

	case "act_sponsors":
		st.Phase = "playing"
		slotStr, up, variant := playerActionCard(p, "sponsors")
		power := max(1, slotStr+tail.boost)
		if tail.discardBoost != "" {
			power++
		}
		budget := power
		if up {
			budget++
		}
		hasCoupon := false
		for _, lk := range parsed {
			if len(lk.Args) <= 2 {
				continue
			}
			for _, arg := range lk.Args[2:] {
				if asString(arg) == "sponsor_discount" {
					hasCoupon = true
				}
			}
		}
		played := len(tail.sponsorsPlayed)
		if played == 0 && info.LegalVerbs["done"] > 0 {
			played = 1
		}
		st.Resolution = &game.Resolution{
			Player:                   seat,
			Action:                   "sponsors",
			Power:                    power,
			Upgraded:                 up,
			Variant:                  variant,
			Remaining:                max(1, budget),
			Played:                   played,
			SponsorWindow:            "main",
			SponsorMode:              tail.sponsorMode,
			SponsorMainStarted:       true,
			SponsorDiscountAvailable: hasCoupon,
			Phase:                    "main",
			Groups:                   [][]game.RuntimeEffect{},
			After:                    []game.RuntimeEffect{},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "sponsorNext", Count: max(1, budget), Reason: "Sponsor next"}}

	case "sponsors_extra_before", "sponsors_extra_after":
		st.Phase = "playing"
		slotStr, up, variant := playerActionCard(p, "sponsors")
		power := max(1, slotStr+tail.boost)
		inKind := "marineSponsorExchange"
		if variant == 3 || info.LegalVerbs["sponsor_discard_money"] > 0 || info.LegalVerbs["sponsor_discard_coupon"] > 0 {
			inKind = "marineSponsorThree"
		} else if variant == 4 || info.LegalVerbs["sponsor_discard_play"] > 0 || info.LegalVerbs["sponsor_discard_snap"] > 0 {
			inKind = "marineSponsorFour"
		}
		win := "before"
		if info.Kind == "sponsors_extra_after" {
			win = "after"
		}
		st.Resolution = &game.Resolution{
			Player:        seat,
			Action:        "sponsors",
			Power:         power,
			Upgraded:      up,
			Variant:       variant,
			Remaining:     power,
			Played:        len(tail.sponsorsPlayed),
			SponsorWindow: win,
			SponsorMode:   tail.sponsorMode,
			Phase:         "main",
			Groups:        [][]game.RuntimeEffect{},
			After:         []game.RuntimeEffect{},
			Input:         &game.EffectInput{Kind: inKind, Source: fmt.Sprintf("sponsors_%d", variant), Count: 1},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: 1, Reason: "Sponsor variant extra"}}

	case "paid_sponsor":
		st.Phase = "playing"
		st.Resolution = &game.Resolution{
			Player:    seat,
			Action:    "effect",
			Power:     1,
			Remaining: 1,
			Phase:     "after",
			Groups:    [][]game.RuntimeEffect{},
			After:     []game.RuntimeEffect{},
			Input:     &game.EffectInput{Kind: "marketing", Source: "marketing", Count: 1},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: 1, Reason: "Paid sponsor"}}

	case "act_cards":
		st.Phase = "playing"
		slotStr, up, variant := playerActionCard(p, "cards")
		power := max(1, slotStr+tail.boost)
		if tail.discardBoost != "" {
			power++
		}
		if info.LegalVerbs["snap"] > 0 || info.LegalVerbs["snap_two"] > 0 {
			if variant == 2 {
				// Cards 2 post-digging prelude natively uses cardsMode in Go's reducer.
				st.Resolution = &game.Resolution{
					Player:    seat,
					Action:    "cards",
					Power:     power,
					Upgraded:  up,
					Variant:   2,
					Remaining: 1,
					Phase:     "cardsPrelude",
					Groups:    [][]game.RuntimeEffect{},
					After:     []game.RuntimeEffect{},
					Input:     &game.EffectInput{Kind: "cardsMode", Source: "cards_2", Count: power},
				}
				st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: power, Reason: "Cards mode"}}
			} else {
				// For base / Cards 1/3/4, restrict Go's reducer to ONLY "cards"
				// via native extraAction["only:cards"], restoring X spent on ["act","cards",boost]
				// so Go evaluates draw vs snap at the exact boosted strength with true variant.
				p.X = min(5, p.X+tail.boost)
				st.Active = seat
				setEffectInput(st, seat, "extraAction", "cards", []string{"only:cards"}, 1)
			}
		} else {
			// Cards II draw-by-draw ("deck" vs "display" slot).
			st.Resolution = &game.Resolution{
				Player:    seat,
				Action:    "cards",
				Power:     power,
				Upgraded:  true,
				Variant:   variant,
				Remaining: max(1, 3-tail.cardsDrawn),
				Played:    tail.cardsDrawn,
				Phase:     "main",
				Groups:    [][]game.RuntimeEffect{},
				After:     []game.RuntimeEffect{},
				Input:     &game.EffectInput{Kind: "cardsDraw", Source: "cards", Count: max(1, 3-tail.cardsDrawn)},
			}
			st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: max(1, 3-tail.cardsDrawn), Reason: "Cards draw"}}
		}

	case "cards_variant_clever":
		st.Phase = "playing"
		inKind := "marineClever"
		cnt := 2
		if info.LegalVerbs["clever"] > 0 && info.LegalVerbs["pay"] == 0 {
			inKind = "marineCleverMove"
			cnt = 0
		}
		st.Resolution = &game.Resolution{
			Player:    seat,
			Action:    "cards",
			Power:     1,
			Variant:   4,
			Remaining: 1,
			Phase:     "after",
			Groups:    [][]game.RuntimeEffect{},
			After:     []game.RuntimeEffect{},
			Input:     &game.EffectInput{Kind: inKind, Source: "cards_4", Count: cnt},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: cnt, Reason: "Cards 4 clever"}}

	case "act_association":
		st.Phase = "playing"
		slotStr, up, variant := playerActionCard(p, "association")
		power := max(1, slotStr+tail.boost)
		if tail.discardBoost != "" {
			power++
		}
		rem := max(0, power-tail.assocSpentPower)
		// Clamp remaining upward based on legal tasks visible.
		if info.LegalVerbs["support"] > 0 || info.LegalVerbs["play_project"] > 0 || info.LegalVerbs["play_project_display"] > 0 ||
			info.LegalVerbs["release"] > 0 || info.LegalVerbs["play_release"] > 0 || info.LegalVerbs["play_release_display"] > 0 ||
			info.LegalVerbs["hire_worker"] > 0 {
			if rem < 5 {
				rem = 5
			}
		} else if info.LegalVerbs["university"] > 0 && rem < 4 {
			rem = 4
		} else if info.LegalVerbs["partner_zoo"] > 0 && rem < 3 {
			rem = 3
		} else if info.LegalVerbs["reputation"] > 0 && rem < 2 {
			rem = 2
		}
		played := len(tail.assocTasks)
		if played == 0 && (info.LegalVerbs["done"] > 0 || info.LegalVerbs["donate"] > 0 || info.LegalVerbs["take_card_instead"] > 0) {
			played = 1
		}
		st.Resolution = &game.Resolution{
			Player:    seat,
			Action:    "association",
			Power:     max(power, rem),
			Upgraded:  up,
			Variant:   variant,
			Remaining: rem,
			Played:    played,
			Tasks:     append([]string{}, tail.assocTasks...),
			Donated:   tail.donated,
			Phase:     "main",
			Groups:    [][]game.RuntimeEffect{},
			After:     []game.RuntimeEffect{},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "associationNext", Count: rem, Reason: "Association next"}}

	case "ab_hunter":
		st.Phase = "playing"
		var rev []string
		for _, lk := range parsed {
			if lk.Verb == "take" && len(lk.Args) >= 2 {
				rev = append(rev, asString(lk.Args[1]))
			}
		}
		st.Revealed = rev
		st.Pending = []game.Choice{{Player: seat, Kind: "huntPick", Count: 1, Reason: "Hunter pick"}}

	case "take_card", "marine_take_in_range":
		st.Phase = "playing"
		st.Pending = []game.Choice{{Player: seat, Kind: "reputationDraw", Count: game.ReputationRange(p.Reputation), Reason: "Take card in range"}}

	case "marine_return_worker":
		st.Phase = "playing"
		st.Pending = []game.Choice{{Player: seat, Kind: "returnWorker", Count: 1, Reason: "Return worker"}}

	case "ab_snap":
		st.Phase = "playing"
		inKind := "snap"
		if info.LegalVerbs["replenish"] > 0 {
			inKind = "snapRefill"
		}
		setEffectInput(st, seat, inKind, "ab_snap", nil, 1)

	case "ab_pick":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if lk.Verb == "pick" && len(lk.Args) >= 2 {
				cards = append(cards, asString(lk.Args[1]))
			}
		}
		setEffectInput(st, seat, "scavenging", "ab_pick", cards, 1)

	case "ab_resist":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if lk.Verb == "keep" && len(lk.Args) >= 2 {
				cards = append(cards, asString(lk.Args[1]))
			}
		}
		setEffectInput(st, seat, "resistance", "ab_resist", cards, 1)

	case "ab_project":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if lk.Verb == "take" && len(lk.Args) >= 2 {
				cards = append(cards, asString(lk.Args[1]))
			}
		}
		setEffectInput(st, seat, "unusedProject", "ab_project", cards, 1)

	case "clever":
		st.Phase = "playing"
		setEffectInput(st, seat, "clever", "clever", nil, 1)

	case "place_multiplier":
		st.Phase = "playing"
		setEffectInput(st, seat, "attachMultiplier", "place_multiplier", game.ActionKinds, 1)

	case "gain_partner_zoo":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if lk.Verb == "partner_zoo" && len(lk.Args) >= 2 {
				cards = append(cards, asString(lk.Args[1]))
			}
		}
		setEffectInput(st, seat, "free_partner", "gain_partner_zoo", cards, 1)

	case "gain_university":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if lk.Verb == "university" && len(lk.Args) >= 2 {
				cards = append(cards, pyUniToGo(asString(lk.Args[1])))
			}
		}
		setEffectInput(st, seat, "free_university", "gain_university", cards, 1)

	case "marine_digging", "ab_dig", "map_rescue_digging":
		st.Phase = "playing"
		setEffectInput(st, seat, "digging", info.Kind, nil, 1)

	case "marine_adapt":
		st.Phase = "playing"
		cnt := 1
		for _, lk := range parsed {
			if lk.Verb == "adapt" && len(lk.Args) > 1 {
				cnt = len(lk.Args) - 1
				break
			}
		}
		setEffectInput(st, seat, "adapt", "marine_adapt", nil, cnt)

	case "marine_mark":
		st.Phase = "playing"
		setEffectInput(st, seat, "mark", "marine_mark", nil, 1)

	case "marine_trade":
		st.Phase = "playing"
		setEffectInput(st, seat, "trade", "marine_trade", nil, 1)

	case "marine_sawing":
		st.Phase = "playing"
		setEffectInput(st, seat, "sawing", "marine_sawing", nil, 1)

	case "ab_sun":
		st.Phase = "playing"
		setEffectInput(st, seat, "sun_bathing", "ab_sun", nil, 1)

	case "sell":
		st.Phase = "playing"
		setEffectInput(st, seat, "harborAfter", "commercialHarbor", nil, 1)

	case "ab_pouch", "marine_pouch":
		st.Phase = "playing"
		setEffectInput(st, seat, "animalPouch", info.Kind, nil, 1)

	case "marine_glide":
		st.Phase = "playing"
		maxCnt := 1
		for _, lk := range parsed {
			if lk.Verb == "glide" && len(lk.Args)-1 > maxCnt {
				maxCnt = len(lk.Args) - 1
			}
		}
		setEffectInput(st, seat, "glide", "marine_glide", nil, maxCnt)

	case "marine_glide_reward":
		st.Phase = "playing"
		setEffectInput(st, seat, "glideReward", "marine_glide_reward", nil, 1)

	case "marine_scuba":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if lk.Verb == "take" && len(lk.Args) >= 2 {
				cards = append(cards, asString(lk.Args[1]))
			}
		}
		setEffectInput(st, seat, "scubaDive", "marine_scuba", cards, 1)

	case "marine_sponsor_pets":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if lk.Verb == "take" && len(lk.Args) >= 2 {
				cards = append(cards, asString(lk.Args[1]))
			}
		}
		setEffectInput(st, seat, "discardPet", "marine_sponsor_pets", cards, 1)

	case "marine_symbiosis":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if lk.Verb == "copy" && len(lk.Args) >= 3 {
				cards = append(cards, fmt.Sprintf("%s:%s", asString(lk.Args[1]), asString(lk.Args[2])))
			}
		}
		setEffectInput(st, seat, "symbiosis", "marine_symbiosis", cards, 1)

	case "marine_sponsor_waza", "waza_kind":
		st.Phase = "playing"
		setEffectInput(st, seat, "wazaSize", info.Kind, nil, 1)

	case "marine_sponsor_donate":
		st.Phase = "playing"
		setEffectInput(st, seat, "sponsorDonation", "marine_sponsor_donate", nil, 1)

	case "marine_sponsor_expedition":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if (lk.Verb == "discard_person" || lk.Verb == "discard") && len(lk.Args) >= 2 {
				cards = append(cards, asString(lk.Args[1]))
			}
		}
		setEffectInput(st, seat, "expedition", "marine_sponsor_expedition", cards, 1)

	case "marine_sponsor_expand":
		st.Phase = "playing"
		setEffectInput(st, seat, "expandEnclosure", "marine_sponsor_expand", nil, 1)

	case "marine_university_search":
		st.Phase = "playing"
		var icon string
		for _, lk := range parsed {
			if lk.Verb == "search" && len(lk.Args) >= 2 {
				icon = asString(lk.Args[1])
				break
			}
		}
		setEffectInput(st, seat, "universitySearch", "marine_university_search", []string{icon}, 1)

	case "marine_shark_attack":
		st.Phase = "playing"
		seen := map[string]bool{}
		var cards []string
		cnt := 1
		for _, lk := range parsed {
			if lk.Verb == "shark_attack" && len(lk.Args) > 1 {
				cnt = len(lk.Args) - 1
				for _, a := range lk.Args[1:] {
					id := asString(a)
					if !seen[id] {
						seen[id] = true
						cards = append(cards, id)
					}
				}
			}
		}
		setEffectInput(st, seat, "sharkAttack", "marine_shark_attack", cards, cnt)

	case "map_store_card":
		st.Phase = "playing"
		setEffectInput(st, seat, "storeCard", "map_store_card", append([]string{}, p.Hand...), 1)

	case "map_continent_reward":
		st.Phase = "playing"
		seen := map[string]bool{}
		var conts []string
		for _, lk := range parsed {
			if lk.Verb == "claim_continent" && len(lk.Args) >= 2 {
				c := asString(lk.Args[1])
				if !seen[c] {
					seen[c] = true
					conts = append(conts, c)
				}
			}
		}
		setEffectInput(st, seat, "continentReward", "map9", conts, 1)

	case "map_rescue_animal":
		st.Phase = "playing"
		var cards []string
		for _, lk := range parsed {
			if lk.Verb == "rescue" && len(lk.Args) >= 2 {
				cards = append(cards, asString(lk.Args[1]))
			}
		}
		setEffectInput(st, seat, "rescueAnimal", "map10", cards, 1)

	case "extra_action":
		st.Phase = "playing"
		var allowed []string
		seenAct := map[string]bool{}
		for _, lk := range parsed {
			if (lk.Verb == "act" || lk.Verb == "xtoken") && len(lk.Args) >= 2 {
				ak := asString(lk.Args[1])
				if !seenAct[ak] {
					seenAct[ak] = true
					allowed = append(allowed, "only:"+ak)
				}
			}
		}
		if len(allowed) == 5 {
			allowed = nil
		}
		if info.LegalVerbs["skip"] > 0 {
			allowed = append(allowed, "skip")
		}
		setEffectInput(st, seat, "extraAction", "extra_action", allowed, 1)

	case "multiplier_repeat":
		st.Phase = "playing"
		actR := tail.action
		for _, lk := range parsed {
			if lk.Verb == "act" && len(lk.Args) >= 2 {
				actR = asString(lk.Args[1])
				break
			}
		}
		st.Resolution = &game.Resolution{
			Player:       seat,
			Action:       "repeat",
			RepeatAction: actR,
			Power:        1,
			Remaining:    1,
			Phase:        "repeat",
			Groups:       [][]game.RuntimeEffect{},
			After:        []game.RuntimeEffect{},
			Input:        &game.EffectInput{Kind: "repeatAction", Source: "multiplier", Count: 1},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: 1, Reason: "Multiplier repeat"}}

	case "archaeologist_bonus":
		st.Phase = "playing"
		setEffectInput(st, seat, "archeologistBonus", "archaeologist_bonus", nil, 1)

	case "move_aquarium", "move_animals":
		st.Phase = "playing"
		destID := 0
		if len(p.Enclosures) > 0 {
			destID = p.Enclosures[len(p.Enclosures)-1].ID
		}
		st.Resolution = &game.Resolution{
			Player:               seat,
			Action:               "build",
			Power:                1,
			Remaining:            1,
			Phase:                "after",
			MigrationDestination: destID,
			Groups:               [][]game.RuntimeEffect{},
			After:                []game.RuntimeEffect{},
			Input:                &game.EffectInput{Kind: "migration", Source: "migration", Count: destID},
		}
		st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: 1, Reason: "Migration"}}

	case "ab_boost":
		st.Phase = "playing"
		setEffectInput(st, seat, "boost_animals", "ab_boost", nil, 1)

	case "ab_pilfer_pick", "ab_hypnosis_pick":
		st.Phase = "playing"
		var cands []string
		for _, lk := range parsed {
			if lk.Verb == "target" && len(lk.Args) >= 2 {
				cands = append(cands, asString(lk.Args[1]))
			}
		}
		inKind := "pilferTarget"
		if info.Kind == "ab_hypnosis_pick" {
			inKind = "hypnosisTarget"
		}
		setEffectInput(st, seat, inKind, info.Kind, cands, 1)

	case "ab_pilfer":
		st.Phase = "playing"
		setEffectInput(st, seat, "pilferPayment", "ab_pilfer", []string{"money", "card"}, 1)

	default:
		// Ordering frames (token, marine_reef_order, marine_project_reward_order) or rare frames:
		// keep valid playing state; translator's SemanticFallback handles non-Go ordering frames cleanly.
		st.Phase = "playing"
		st.Active = seat
	}
}

func setEffectInput(st *game.State, seat int, kind, source string, cards []string, count int) {
	st.Resolution = &game.Resolution{
		Player:    seat,
		Action:    "effect",
		Power:     1,
		Remaining: 1,
		Phase:     "after",
		Groups:    [][]game.RuntimeEffect{},
		After:     []game.RuntimeEffect{},
		Input:     &game.EffectInput{Kind: kind, Source: source, Cards: cards, Count: count},
	}
	st.Pending = []game.Choice{{Player: seat, Kind: "effectInput", Count: count, Reason: kind}}
}

func inferConservationTileSpace(st *game.State, parsed []ParsedActionKey) int {
	tile5 := map[string]bool{}
	for _, t := range st.BonusTiles["5"] {
		tile5[t] = true
	}
	tile8 := map[string]bool{}
	for _, t := range st.BonusTiles["8"] {
		tile8[t] = true
	}
	for _, lk := range parsed {
		if lk.Verb == "tile" && len(lk.Args) >= 2 {
			gt := pyTileToGo(asString(lk.Args[1]))
			if tile8[gt] && !tile5[gt] {
				return 8
			}
			if tile5[gt] && !tile8[gt] {
				return 5
			}
		}
	}
	if len(st.BonusTiles["5"]) > 0 {
		return 5
	}
	return 8
}

func estimateRoundFromHistory(historyKeys []string, totalTurns int) int {
	breaks := 0
	inBreakBlock := false
	for _, raw := range historyKeys {
		trimmed := strings.TrimSpace(raw)
		isTok := strings.HasPrefix(trimmed, `["token",`)
		if isTok && !inBreakBlock {
			breaks++
			inBreakBlock = true
		} else if !isTok {
			inBreakBlock = false
		}
	}
	if breaks > 0 {
		return 1 + breaks
	}
	if totalTurns > 0 {
		return 1 + totalTurns/14
	}
	return 1
}

func inferAllowedFreeBuildings(parsed []ParsedActionKey) []string {
	seen := map[string]bool{}
	var out []string
	for _, lk := range parsed {
		if (lk.Verb == "place" || lk.Verb == "build") && len(lk.Args) >= 4 {
			goKind := normRustBuildingToGo(asString(lk.Args[1]), nil)
			sz, _ := asInt(lk.Args[2])
			key := goKind
			if goKind == "enclosure" {
				key = fmt.Sprintf("standard_%d", sz)
			}
			if !seen[key] {
				seen[key] = true
				out = append(out, key)
			}
		}
	}
	return out
}
