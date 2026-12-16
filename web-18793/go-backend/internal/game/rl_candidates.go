//go:build rlbridge

package game

import (
	"encoding/json"
	"sort"
	"strconv"
	"strings"
)

// Experimental command grammar. Geometric and subset caps removed.
// Coverage is NOT certified; see RLDecision.Coverage. This is not the legal-mask API.
func rlCandidates(s *State, who int) []Command {
	p := &s.Players[who]
	out := []Command{}
	kind := "action"
	add := func(c Command) { c.Player = who; c.Kind = kind; c.ConfirmTurn = true; out = append(out, c) }
	if len(s.Pending) > 0 {
		kind = "choice"
		q := s.Pending[0]
		switch q.Kind {
		case "keep", "discard":
			for _, cards := range rlSelections(p.Hand, q.Count, 0) {
				add(Command{Cards: cards})
			}
		case "objective":
			for _, id := range p.Objectives {
				add(Command{Choice: id})
			}
		case "upgrade", "milestone":
			for _, a := range p.Actions {
				if !a.Upgraded {
					add(Command{Choice: "upgrade", Target: a.Kind})
				}
			}
			if q.Kind == "milestone" {
				add(Command{Choice: "worker"})
			}
		case "returnWorker":
			for _, task := range []string{"reputation", "partner", "university", "project"} {
				if p.AssociationWorkers[task] > 0 {
					add(Command{Target: task})
				}
			}
			add(Command{Choice: "skip"})
		case "conservationBonus", "reputationBonus":
			add(Command{Choice: "money"})
			add(Command{Choice: "appeal"})
			keys := []string{}
			for k := range s.BonusTiles {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for _, k := range keys {
				for _, id := range s.BonusTiles[k] {
					add(Command{Choice: id})
				}
			}
		case "reputationDraw":
			add(Command{Choice: "deck"})
			for i, id := range s.Display {
				if id != "" && i < q.Count {
					add(Command{Slots: []int{i}})
				}
			}
		case "sprint", "hunter":
			add(Command{Choice: "resolve"})
			add(Command{Choice: "skip"})
		case "huntPick":
			for _, id := range s.Revealed {
				d, _ := s.definition(id)
				if d.Kind == "animal" {
					add(Command{Cards: []string{id}})
				}
			}
			add(Command{})
		case "effect":
			if s.Resolution != nil && len(s.Resolution.Groups) > 0 {
				for _, e := range s.Resolution.Groups[0] {
					add(Command{Choice: e.ID})
				}
			}
		case "associationNext":
			for _, c := range rlAssociationCommands(s, p) {
				add(c)
			}
			add(Command{Choice: "donate"})
			add(Command{Choice: "finish"})
		case "animalNext":
			for _, c := range rlAnimals(s, p) {
				add(c)
			}
			add(Command{Choice: "finish"})
		case "sponsorNext":
			for _, c := range rlSponsors(s, p) {
				add(c)
			}
			add(Command{Choice: "finish"})
		case "buildNext":
			for _, b := range rlBuildings(s, p, false, nil) {
				add(Command{Buildings: []Building{b}})
			}
			if r := s.Resolution; r != nil {
				if extraKind, _, err := marineExtraBuildingTerms(r); err == nil {
					for _, b := range rlBuildings(s, p, true, []string{extraKind}) {
						add(Command{Choice: "extraBuilding", Buildings: []Building{b}})
					}
				}
			}
			add(Command{Choice: "finish"})
		case "effectInput":
			if s.Resolution != nil && s.Resolution.Input != nil {
				for _, c := range rlInputs(s, p, s.Resolution.Input) {
					add(c)
				}
			}
		}
	} else if s.AwaitingConfirmation {
		kind = "confirmTurn"
		add(Command{})
	} else {
		for _, c := range rlRoot(s, p) {
			add(c)
		}
	}
	seen := map[string]bool{}
	unique := []Command{}
	for _, c := range out {
		b, _ := json.Marshal(c)
		k := string(b)
		if !seen[k] {
			seen[k] = true
			unique = append(unique, c)
		}
	}
	return unique
}

func rlRoot(s *State, p *Player) []Command {
	out := []Command{}
	appendBoost := func(c Command) {
		for boost := 0; boost <= min(5, p.X); boost++ {
			cc := c
			cc.Boost = boost
			out = append(out, cc)
		}
	}
	for _, c := range rlAnimals(s, p) {
		c.Action = "animals"
		appendBoost(c)
	}
	strength, up, _ := s.startingActionCard(p, "animals")
	if up {
		for boost := 0; boost <= min(5, p.X); boost++ {
			if strength+boost >= 5 {
				// Reputation and its rewards happen BEFORE selecting an animal.
				// Current admission feasibility must not suppress this window.
				out = append(out, Command{Action: "animals", Boost: boost})
			}
		}
	}
	for _, c := range rlSponsors(s, p) {
		c.Action = "sponsors"
		appendBoost(c)
	}
	spower, sup, svariant := s.startingActionCard(p, "sponsors")
	if svariant == 1 || svariant == 3 || svariant == 4 {
		check := Clone(s)
		check.Pending = nil
		budget := spower
		if sup {
			budget++
		}
		check.Resolution = &Resolution{Player: p.ID, Action: "sponsors", Variant: svariant, Phase: "main", Power: spower, Upgraded: sup, Remaining: budget, SponsorMainStarted: true, SponsorWindow: "main"}
		found := false
		for _, c := range rlSponsors(check, &check.Players[p.ID]) {
			probe := Clone(check)
			if probe.admitSponsor(c) == nil {
				out = append(out, Command{Action: "sponsors"})
				found = true
				break
			}
		}
		if !found && svariant == 3 && sup {
			// A coupon can make the first card playable. Buy it through the
			// actual before-window reducer so the discarded card is unavailable.
			check.Resolution.SponsorWindow = "before"
			check.Resolution.SponsorMainStarted = false
			check.input("marineSponsorThree", "sponsors_3", 1, nil)
			for _, discard := range p.Hand {
				prepared, err := Apply(check, Command{Kind: "choice", Player: p.ID, Choice: "discount", Discard: []string{discard}})
				if err != nil {
					continue
				}
				for _, c := range rlSponsors(prepared, &prepared.Players[p.ID]) {
					probe := Clone(prepared)
					if probe.admitSponsor(c) == nil {
						out = append(out, Command{Action: "sponsors"})
						found = true
						break
					}
				}
				if found {
					break
				}
			}
		}
	}
	for _, c := range rlAssociationCommands(s, p) {
		c.Action = "association"
		appendBoost(c)
	}
	for _, b := range rlBuildings(s, p, false, nil) {
		appendBoost(Command{Action: "build", Buildings: []Building{b}})
	}
	for _, c := range []Command{{Action: "cards"}, {Action: "cards", Mode: "draw"}, {Action: "sponsors", Mode: "money"}} {
		appendBoost(c)
	}
	for i, id := range s.Display {
		if id != "" {
			appendBoost(Command{Action: "cards", Mode: "snap", Slots: []int{i}})
		}
	}
	for _, a := range p.Actions {
		out = append(out, Command{Action: a.Kind, Mode: "x"})
	}
	return out
}

func rlTasks(s *State, p *Player) []Task {
	out := []Task{}
	legalProjectTiers := s.projectAssociationProjectOptions(p.ID)
	ids := append([]string{}, p.Hand...)
	ids = append(ids, s.Display...)
	for _, q := range s.Projects {
		ids = append(ids, q.ID)
	}
	for _, id := range ids {
		d, e := s.definition(id)
		if e != nil || !contains([]string{"project", "baseProject"}, d.Kind) {
			continue
		}
		for tier := len(d.Project.Slots) - 1; tier >= 0; tier-- {
			animals := []string{""}
			if d.Project.Condition.Type == "release_animal" {
				animals = p.Played
			}
			for _, animal := range animals {
				if contains(legalProjectTiers[id], tier) {
					if _, e = s.CheckSupport(p.ID, id, tier, animal); e != nil && d.Project.Condition.Type == "release_animal" {
						continue
					}
					out = append(out, Task{Kind: "project", Target: id, Tier: tier, Animal: animal})
				}
			}
		}
	}
	for _, id := range s.associationUniversityOptions(p) {
		out = append(out, Task{Kind: "university", Target: id})
	}
	for _, id := range continentTags {
		out = append(out, Task{Kind: "partner", Target: id})
	}
	out = append(out, Task{Kind: "reputation"})
	return out
}

func rlAssociationCommands(s *State, p *Player) []Command {
	out := []Command{}
	_, up, variant := s.startingActionCard(p, "association")
	if r := s.Resolution; r != nil && r.Action == "association" {
		up, variant = r.Upgraded, r.Variant
	}
	for _, task := range rlTasks(s, p) {
		choices := []Command{{Tasks: []Task{task}}}
		if task.Kind == "project" {
			choices = nil
			for _, payment := range s.rlProjectPayments(p.ID, task) {
				choices = append(choices, Command{Tasks: []Task{task}, UseBonus: payment.UseBonus, SpendCardTokens: payment.SpendCardTokens})
			}
		}
		if task.Animal != "" {
			withSources := []Command{}
			if animal, err := s.definition(task.Animal); err == nil {
				for _, command := range choices {
					for _, source := range rlAnimalSources(s, p, animal, 0) {
						copy := command
						copy.Enclosures, copy.SourceAllocation = source.Enclosures, source.SourceAllocation
						withSources = append(withSources, copy)
					}
				}
			}
			choices = withSources
		}
		for _, command := range choices {
			out = append(out, command)
			if variant != 2 || !up {
				continue
			}
			cost := map[string]int{"reputation": 2, "partner": 3, "university": 4, "project": 5}[task.Kind]
			if task.Kind == "project" {
				for _, modifier := range s.sponsorModifiers(p, "replace_task_strength") {
					cost = modifier.Strength
				}
			}
			workers := workerCost(p, task.Kind)
			if workers == 0 {
				continue
			}
			for extra := 1; extra <= min(3, min((cost+1)/2, p.Available-workers)); extra++ {
				copy := command
				copy.Tasks = []Task{task}
				copy.Tasks[0].ExtraWorkers = extra
				out = append(out, copy)
			}
		}
	}
	return out
}

func rlAnimals(s *State, p *Player) []Command {
	out := []Command{}
	power, up, variant := s.startingActionCard(p, "animals")
	power += min(5, p.X)
	waiverAvailable := s.Ruleset == "marine" && variant == 1
	if r := s.Resolution; r != nil {
		if r.Action == "animals" {
			power, up = r.Power, r.Upgraded
			waiverAvailable = r.Variant == 1 && r.Played == 0 && !r.AnimalWaiver
		} else if r.Input == nil || !contains([]string{"extraAction", "hypnosisAction", "repeatAction"}, r.Input.Kind) {
			waiverAvailable = false
		}
	}
	minPower := 5
	if up {
		minPower = 3
	}
	waiverAvailable = waiverAvailable && power >= minPower
	ids := append([]string{}, p.Hand...)
	ids = append(ids, s.Display...)
	for _, id := range ids {
		d, e := s.definition(id)
		if e != nil || d.Kind != "animal" {
			continue
		}
		sources := []Command{{Cards: []string{id}}}
		if waiverAvailable && s.animalConditions(p, d.Animal) != nil {
			seen := map[string]bool{}
			for _, requirement := range d.Animal.Requirements {
				if !seen[requirement] {
					seen[requirement] = true
					sources = append(sources, Command{Cards: []string{id}, AnimalWaiver: true, AnimalWaiverRequirement: requirement})
				}
			}
		}
		// This is an independently selectable legal payment/waiver parameter,
		// including when printed requirements were already satisfied.
		if p.hasBonus("ignore_animal_requirements_3") {
			for _, source := range append([]Command{}, sources...) {
				source.UseBonus = "ignore_animal_requirements_3"
				sources = append(sources, source)
			}
		}
		for _, source := range sources {
			for _, b := range p.Enclosures {
				if b.Kind == "enclosure" && b.Animal == "" && effectiveEnclosureSize(p, b) >= d.Animal.Size {
					c := source
					c.Enclosures = []int{b.ID}
					out = append(out, c)
				}
			}
			for _, allocation := range animalHousingAllocations(p, d, false, 0) {
				c := source
				c.Allocation = allocation
				out = append(out, c)
			}
			for _, a := range d.Animal.Abilities {
				if a.Type == "flock_animal" {
					c := source
					c.Mode = "flock"
					out = append(out, c)
				}
			}
		}
	}
	return out
}

// Enumerate a small set of positive special-space allocations, including
// splits across aquariums. Zero-capacity animals still select exactly one
// eligible facility. Existing counters are interchangeable release sources.

func rlHousingCopy(p *Player) Player {
	copy := *p
	copy.Enclosures = append([]Enclosure{}, p.Enclosures...)
	for i, building := range copy.Enclosures {
		copy.Enclosures[i].Spaces = map[string]int{}
		for id, count := range building.Spaces {
			copy.Enclosures[i].Spaces[id] = count
		}
	}
	return copy
}

func rlAnimalSources(s *State, p *Player, d Definition, exclude int) []Command {
	options := []Command{{}}
	for _, building := range p.Enclosures {
		if building.ID != exclude && building.Kind == "enclosure" {
			options = append(options, Command{Enclosures: []int{building.ID}})
		}
	}
	for _, allocation := range animalHousingAllocations(p, d, true, exclude) {
		options = append(options, Command{SourceAllocation: allocation})
	}
	out := []Command{}
	for _, option := range options {
		copy := rlHousingCopy(p)
		ordinary := 0
		if len(option.Enclosures) > 0 {
			ordinary = option.Enclosures[0]
		}
		if s.freeAnimalSpace(&copy, d, ordinary, option.SourceAllocation, exclude) == nil {
			out = append(out, option)
		}
	}
	return out
}

func rlSponsors(s *State, p *Player) []Command {
	out := []Command{}
	add := func(c Command) {
		out = append(out, c)
		r := s.Resolution
		if r != nil && r.Action == "sponsors" && r.Variant == 3 && r.Upgraded && r.SponsorDiscountAvailable && r.SponsorWindow == "main" && r.Input == nil {
			d, err := s.definition(c.Cards[0])
			if err == nil && effectiveSponsorLevel(p, d) > 0 {
				c.SponsorDiscount = true
				out = append(out, c)
			}
		}
	}
	ids := append(append([]string{}, p.Hand...), s.Display...)
	for _, id := range ids {
		d, e := s.definition(id)
		if e != nil || d.Kind != "sponsor" {
			continue
		}
		c := Command{Cards: []string{id}}
		if !d.Sponsor.UniqueBuilding.Present {
			add(c)
		} else {
			shape := []Hex{}
			for _, cell := range d.Sponsor.UniqueBuilding.Cells {
				shape = append(shape, Hex{Q: cell[0], R: cell[1]})
			}
			for _, cells := range rlPlacementsUncached(p, shape, true, 4) {
				cc := c
				cc.Cells = cells
				add(cc)
			}
		}
	}
	return out
}

// Enumerate every distinct rule-valid geometric placement; no quality ranking.
func rlPlacementsUncached(p *Player, shape []Hex, up bool, _ int) [][]Hex {
	out := [][]Hex{}
	seen := map[string]bool{}
	validation := buildValidationForBoard(p, boardReadOnly(p))
	for _, cell := range boardReadOnly(p) {
		for rot := 0; rot < 6; rot++ {
			for _, flip := range []bool{false, true} {
				cells := Transform(shape, rot, flip, cell.Hex)
				if validation.validate(cells, up, false, contains(p.Played, "219")) != nil {
					continue
				}
				sort.Slice(cells, func(i, j int) bool {
					if cells[i].Q != cells[j].Q {
						return cells[i].Q < cells[j].Q
					}
					return cells[i].R < cells[j].R
				})
				key, _ := json.Marshal(cells)
				if !seen[string(key)] {
					seen[string(key)] = true
					out = append(out, cells)
				}
			}
		}
	}
	return out
}

func rlBuildings(s *State, p *Player, free bool, allowed []string) []Building {
	_, up, _ := s.startingActionCard(p, "build")
	if s.Resolution != nil && s.Resolution.Action == "build" {
		up = s.Resolution.Upgraded
	}
	kinds := []string{}
	if free {
		kinds = allowed
	} else {
		// Empty enclosures can complete coverage, collect map rewards or
		// prepare for visible animals. Those moves cannot depend on owning
		// an animal of exactly that size already. Five sizes remain bounded.
		for size := 1; size <= 5; size++ {
			kinds = append(kinds, "standard_"+strconv.Itoa(size))
		}
		kinds = append(kinds, "kiosk", "pavilion")
		if up {
			kinds = append(kinds, "small_aquarium", "large_aquarium", "reptile_house", "large_bird_aviary", "petting_zoo")
		}
	}
	out := []Building{}
	for _, kind := range kinds {
		buildingKind := kind
		size := 0
		if strings.HasPrefix(kind, "standard_") {
			size, _ = strconv.Atoi(strings.TrimPrefix(kind, "standard_"))
			buildingKind = "enclosure"
		}
		shape := BuildingShape(buildingKind, size)
		if len(shape) == 0 {
			continue
		}
		for _, cells := range rlPlacementsUncached(p, shape, up, 5) {
			out = append(out, Building{Kind: buildingKind, Cells: cells})
		}
	}
	return out
}

func rlSelections(ids []string, count, limit int) [][]string {
	out := [][]string{}
	var walk func(int, []string)
	walk = func(start int, cards []string) {

		if len(cards) == count {
			out = append(out, append([]string{}, cards...))
			return
		}
		for i := start; i < len(ids); i++ {
			walk(i+1, append(cards, ids[i]))
		}
	}
	if count >= 0 && count <= len(ids) {
		walk(0, nil)
	}
	return out
}

func rlInputs(s *State, p *Player, in *EffectInput) []Command {
	out := []Command{}
	add := func(c Command) { out = append(out, c) }
	// A generic finite choice vocabulary covers public list choices. Rejected
	// alternatives are discarded by the real reducer in the sanitized model.
	for _, choice := range []string{"skip", "finish", "gain", "deck", "refill", "resolve", "pay", "move", "donate", "small", "large", "search", "exchange", "reputation", "appeal", "money", "kiosk", "reveal", "diving", "discard", "xForMoney", "moneyForX", "xToMoney", "moneyToX", "xToReputation", "moneyToReputation"} {
		add(Command{Choice: choice})
	}
	for _, id := range in.Cards {
		add(Command{Choice: id, Target: id, Cards: []string{id}})
		add(Command{Choice: id})
	}
	for i, id := range s.Display {
		if id != "" {
			add(Command{Slots: []int{i}})
		}
	}
	for _, a := range p.Actions {
		add(Command{Choice: "move", Target: a.Kind})
		add(Command{Target: a.Kind})
		add(Command{Choice: a.Kind, Target: a.Kind})
		add(Command{Choice: "1", Target: a.Kind})
		add(Command{Choice: "5", Target: a.Kind})
	}
	for _, id := range p.Hand {
		add(Command{Cards: []string{id}})
		add(Command{Discard: []string{id}, Choice: "money"})
		add(Command{Discard: []string{id}, Choice: "discount"})
	}
	add(Command{})
	switch in.Kind {
	case "hunter":
		for _, id := range s.Revealed {
			add(Command{Cards: []string{id}})
		}
	case "digging", "rescueDigging":
		for _, id := range p.Hand {
			add(Command{Choice: "hand", Cards: []string{id}})
		}
		for i, id := range s.Display {
			if id != "" {
				add(Command{Choice: "display", Slots: []int{i}})
			}
		}
	case "continentReward":
		for _, target := range in.Cards {
			for _, reward := range []string{"reputation_1", "money_4", "appeal_2", "clever_1", "free_kiosk_or_pavilion"} {
				add(Command{Choice: reward, Target: target})
			}
		}
	case "expedition":
		for _, id := range in.Cards {
			add(Command{Choice: "discard", Cards: []string{id}})
		}
	case "perception", "resistance", "sharkAttack":
		// Shark attack must select exactly Count public targets at once.
		// At most six display cards exist, so 40 covers every combination.
		for _, cards := range rlSelections(in.Cards, in.Count, 40) {
			add(Command{Cards: cards})
		}
	case "adapt":
		for _, cards := range rlSelections(p.Objectives, in.Count, 40) {
			add(Command{Cards: cards})
		}
	case "sun_bathing", "animalPouch", "mapPouch", "glide":
		for count := 1; count <= min(in.Count, len(p.Hand)); count++ {
			for _, cards := range rlSelections(p.Hand, count, 12) {
				add(Command{Cards: cards})
			}
		}
	case "clever":
		for _, a := range p.Actions {
			add(Command{Target: a.Kind})
		}
	case "freeBuilding", "posturing", "freeBuild2":
		allowed := in.Cards
		if in.Kind == "freeBuild2" {
			allowed = []string{"standard_2"}
		}
		for _, b := range rlBuildings(s, p, true, allowed) {
			target := b.Kind
			if target == "enclosure" {
				target = "standard_" + strconv.Itoa(len(b.Cells))
			}
			add(Command{Target: target, Cells: b.Cells})
		}
	case "marketing", "tokenSponsor":
		for _, c := range rlSponsors(s, p) {
			add(c)
		}
	case "wazaSmallAnimal":
		// The rule handler admits an animal from hand with its full housing
		// and optional payment parameters. A bare card ID is not sufficient.
		for _, c := range rlAnimals(s, p) {
			add(c)
		}
	case "extraAction":
		for _, c := range rlRoot(s, p) {
			add(c)
		}
	case "hypnosisAction":
		out = []Command{{Choice: "skip"}}
		for _, c := range rlHypnosisCommands(s, p, in) {
			add(c)
		}
	case "repeatAction":
		// Only finish declines a multiplier. Generic choice words (including
		// skip) otherwise start another execution with no task/card supplied.
		out = []Command{{Choice: "finish"}}
		for _, c := range rlRoot(s, p) {
			if c.Action == s.Resolution.RepeatAction {
				c.Action = ""
				add(c)
			}
		}
	case "cardsMode":
		add(Command{Mode: "draw"})
		for i, id := range s.Display {
			if id != "" {
				add(Command{Mode: "snap", Slots: []int{i}})
			}
		}
	case "engineerCopy":
		out = []Command{{Choice: "skip"}}
		for _, key := range in.Cards {
			kind, sizeText, _ := strings.Cut(key, ":")
			size, err := strconv.Atoi(sizeText)
			if err != nil {
				continue
			}
			for _, cells := range rlPlacementsUncached(p, BuildingShape(kind, size), true, 0) {
				add(Command{Target: key, Cells: cells})
			}
		}
	case "sawing", "expandEnclosure":
		for _, b := range p.Enclosures {
			add(Command{Enclosures: []int{b.ID}})
			add(Command{Choice: strconv.Itoa(b.ID), Target: strconv.Itoa(b.ID)})
			for _, cell := range boardReadOnly(p) {
				add(Command{Enclosures: []int{b.ID}, Cells: []Hex{cell.Hex}})
			}
		}
	case "migration":
		for _, id := range p.Played {
			d, err := s.definition(id)
			if err != nil || d.Kind != "animal" {
				continue
			}
			exclude := s.Resolution.MigrationDestination
			for _, source := range rlAnimalSources(s, p, d, exclude) {
				copy := rlHousingCopy(p)
				ordinary := 0
				if len(source.Enclosures) > 0 {
					ordinary = source.Enclosures[0]
				}
				if s.freeAnimalSpace(&copy, d, ordinary, source.SourceAllocation, exclude) != nil {
					continue
				}
				for _, allocation := range animalHousingAllocations(&copy, d, false, 0) {
					if _, ok := allocation[exclude]; !ok {
						continue
					}
					command := source
					command.Cards, command.Allocation = []string{id}, allocation
					add(command)
				}
			}
		}
	case "marineSponsorFour":
		for _, discard := range p.Hand {
			add(Command{Choice: "exchange", Discard: []string{discard}})
			for i, id := range s.Display {
				if id != "" {
					add(Command{Choice: "exchange", Discard: []string{discard}, Slots: []int{i}})
				}
			}
		}
	case "reconstruction":
		// Atomic relocation parameters are provided by RLReconstructionParameters.
		// Never substitute single-tile removal for a simultaneous relocation.
		out = []Command{{Choice: "skip"}}
	case "archeologistBonus":
		for _, cell := range boardReadOnly(p) {
			if cell.Bonus != "" {
				add(Command{Cells: []Hex{cell.Hex}})
			}
		}
	case "attachMultiplier":
		for _, a := range p.Actions {
			add(Command{Choice: a.Kind})
		}
	}
	return out
}
