package game

import (
	"encoding/json"
	"sort"
	"strconv"
	"strings"
)

// Bounded, deterministic public-intent enumeration. Apply remains the rule
// authority; unsupported compulsory choices produce an error, never a skip.
func strategyCandidates(s *State, who int) []Command {
	p := &s.Players[who]
	out := []Command{}
	kind := "action"
	add := func(c Command) { c.Player = who; c.Kind = kind; c.ConfirmTurn = true; out = append(out, c) }
	if len(s.Pending) > 0 {
		kind = "choice"
		q := s.Pending[0]
		switch q.Kind {
		case "keep", "discard":
			for _, cards := range strategyHandSelections(s, p, q.Count, 80, q.Kind == "keep") {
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
			for _, c := range strategyAssociationCommands(s, p) {
				add(c)
			}
			add(Command{Choice: "donate"})
			add(Command{Choice: "finish"})
		case "animalNext":
			for _, c := range strategyAnimals(s, p) {
				add(c)
			}
			add(Command{Choice: "finish"})
		case "sponsorNext":
			for _, c := range strategySponsors(s, p) {
				add(c)
			}
			add(Command{Choice: "finish"})
		case "buildNext":
			for _, b := range strategyBuildings(s, p, false, nil) {
				add(Command{Buildings: []Building{b}})
			}
			if r := s.Resolution; r != nil {
				if extraKind, _, err := marineExtraBuildingTerms(r); err == nil {
					for _, b := range strategyBuildings(s, p, true, []string{extraKind}) {
						add(Command{Choice: "extraBuilding", Buildings: []Building{b}})
					}
				}
			}
			add(Command{Choice: "finish"})
		case "effectInput":
			if s.Resolution != nil && s.Resolution.Input != nil {
				for _, c := range strategyInputs(s, p, s.Resolution.Input) {
					add(c)
				}
			}
		}
	} else if s.AwaitingConfirmation {
		kind = "confirmTurn"
		add(Command{})
	} else {
		for _, c := range strategyRoot(s, p) {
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

func strategyRoot(s *State, p *Player) []Command {
	out := []Command{}
	appendBoost := func(c Command) {
		for boost := 0; boost <= min(5, p.X); boost++ {
			cc := c
			cc.Boost = boost
			out = append(out, cc)
		}
	}
	for _, c := range strategyAnimals(s, p) {
		c.Action = "animals"
		appendBoost(c)
	}
	strength, up := action(p, "animals")
	if up && strength >= 5 {
		check := Clone(s)
		check.Pending = nil
		check.Resolution = &Resolution{Player: p.ID, Action: "animals", Phase: "main", Power: strength, Upgraded: true, Remaining: 2}
		for _, c := range strategyAnimals(check, &check.Players[p.ID]) {
			probe := Clone(check)
			if probe.admitAnimal(c) == nil {
				out = append(out, Command{Action: "animals"})
				break
			}
		}
	}
	for _, c := range strategySponsors(s, p) {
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
		for _, c := range strategySponsors(check, &check.Players[p.ID]) {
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
				for _, c := range strategySponsors(prepared, &prepared.Players[p.ID]) {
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
	for _, c := range strategyAssociationCommands(s, p) {
		c.Action = "association"
		appendBoost(c)
	}
	for _, b := range strategyBuildings(s, p, false, nil) {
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

func strategyTasks(s *State, p *Player) []Task {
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

func strategyAssociationCommands(s *State, p *Player) []Command {
	out := []Command{}
	_, up, variant := s.startingActionCard(p, "association")
	if r := s.Resolution; r != nil && r.Action == "association" {
		up, variant = r.Upgraded, r.Variant
	}
	for _, task := range strategyTasks(s, p) {
		choices := []Command{{Tasks: []Task{task}}}
		if task.Kind == "project" {
			if _, err := s.CheckSupport(p.ID, task.Target, task.Tier, task.Animal); err != nil {
				choices = nil
				sources := []string{}
				for _, id := range []string{"215", "218"} {
					if contains(p.Played, id) && p.CardTokens[id] > 0 {
						sources = append(sources, id)
					}
				}
				minimum := 4
				for _, bonus := range []bool{false, true} {
					if bonus && !p.hasBonus("base_project_requirement_icon_1") {
						continue
					}
					for mask := 0; mask < 1<<len(sources); mask++ {
						spend := []string{}
						for i, id := range sources {
							if mask&(1<<i) != 0 {
								spend = append(spend, id)
							}
						}
						count := len(spend)
						if bonus {
							count++
						}
						if count == 0 || count > minimum {
							continue
						}
						if _, err := s.checkSupportWithSubstitutions(p.ID, task.Target, task.Tier, task.Animal, bonus, spend); err != nil {
							continue
						}
						if count < minimum {
							choices = nil
							minimum = count
						}
						command := Command{Tasks: []Task{task}, SpendCardTokens: spend}
						if bonus {
							command.UseBonus = "base_project_requirement_icon_1"
						}
						choices = append(choices, command)
					}
				}
			}
		}
		if task.Animal != "" {
			withSources := []Command{}
			if animal, err := s.definition(task.Animal); err == nil {
				for _, command := range choices {
					for _, source := range strategyAnimalSources(s, p, animal, 0) {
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

func strategyAnimals(s *State, p *Player) []Command {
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
		for _, source := range sources {
			for _, b := range p.Enclosures {
				if b.Kind == "enclosure" && b.Animal == "" && effectiveEnclosureSize(p, b) >= d.Animal.Size {
					c := source
					c.Enclosures = []int{b.ID}
					out = append(out, c)
				}
			}
			for _, allocation := range strategyAnimalAllocations(p, d, false, 0) {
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
func strategyAnimalAllocations(p *Player, d Definition, existing bool, exclude int) []map[int]int {
	out := []map[int]int{}
	for _, special := range d.Animal.Special {
		facilities := []Enclosure{}
		available := []int{}
		for _, building := range p.Enclosures {
			if building.ID == exclude || specialFamily(building.Kind) != special.Type || !animalTerrainSatisfied(p, building.Cells, d.Animal) {
				continue
			}
			capacity := map[string]int{"small_aquarium": 2, "large_aquarium": 5, "tunnel": 2, "reptile_house": 7, "large_bird_aviary": 5, "petting_zoo": 3}[building.Kind]
			space := capacity - enclosureLoad(building)
			if existing {
				space = enclosureLoad(building)
			}
			if special.Capacity == 0 {
				if !existing || len(building.Spaces) > 0 {
					out = append(out, map[int]int{building.ID: 0})
				}
				continue
			}
			if space > 0 {
				facilities = append(facilities, building)
				available = append(available, space)
			}
		}
		if special.Capacity == 0 {
			continue
		}
		allocation := map[int]int{}
		var walk func(int, int)
		walk = func(index, remaining int) {
			if len(out) >= 16 {
				return
			}
			if remaining == 0 {
				copy := map[int]int{}
				for id, count := range allocation {
					copy[id] = count
				}
				out = append(out, copy)
				return
			}
			if index >= len(facilities) {
				return
			}
			// Fill the earlier facility first; then retain legal split variants.
			for count := min(available[index], remaining); count >= 0; count-- {
				if count > 0 {
					allocation[facilities[index].ID] = count
				} else {
					delete(allocation, facilities[index].ID)
				}
				walk(index+1, remaining-count)
			}
			delete(allocation, facilities[index].ID)
		}
		walk(0, special.Capacity)
	}
	return out
}

func strategyHousingCopy(p *Player) Player {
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

func strategyAnimalSources(s *State, p *Player, d Definition, exclude int) []Command {
	options := []Command{{}}
	for _, building := range p.Enclosures {
		if building.ID != exclude && building.Kind == "enclosure" {
			options = append(options, Command{Enclosures: []int{building.ID}})
		}
	}
	for _, allocation := range strategyAnimalAllocations(p, d, true, exclude) {
		options = append(options, Command{SourceAllocation: allocation})
	}
	out := []Command{}
	for _, option := range options {
		copy := strategyHousingCopy(p)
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

func strategySponsors(s *State, p *Player) []Command {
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
			for _, cells := range strategyPlacements(p, shape, true, 4) {
				cc := c
				cc.Cells = cells
				add(cc)
			}
		}
	}
	return out
}

func strategyPlacementsUncached(p *Player, shape []Hex, up bool, limit int) [][]Hex {
	if limit <= 0 {
		return nil
	}
	type placement struct {
		cells             []Hex
		value             int
		coverage, packing float64
	}
	options := []placement{}
	seen := map[string]bool{}
	board := boardReadOnly(p)
	validation := buildValidationForBoard(p, board)
	terrainAllowed := contains(p.Played, "219")
	// Per-cell scoring is unchanged, including terrain covered by buildings.
	// Compute it once rather than rebuilding the board for each candidate cell.
	cellValues := make(map[Hex]int, len(board))
	for _, square := range board {
		value := 0
		if square.Bonus != "" {
			value += 4
		}
		for _, neighbor := range board {
			terrain := liveTerrain(p, neighbor)
			if (terrain == "water" || terrain == "rock") && adjacent(square.Hex, neighbor.Hex) {
				value++
			}
		}
		cellValues[square.Hex] = value
	}
	occupied := strategyCoverageOccupied(p)
	goals := strategyCoverageGoals(p)
	for _, cell := range board {
		for rotation := 0; rotation < 6; rotation++ {
			for _, flip := range []bool{false, true} {
				cells := Transform(shape, rotation, flip, cell.Hex)
				if validation.validate(cells, up, false, terrainAllowed) != nil {
					continue
				}
				// Equivalent rotations must not consume multiple shortlist slots.
				sort.Slice(cells, func(i, j int) bool {
					if cells[i].Q != cells[j].Q {
						return cells[i].Q < cells[j].Q
					}
					return cells[i].R < cells[j].R
				})
				b, _ := json.Marshal(cells)
				if seen[string(b)] {
					continue
				}
				seen[string(b)] = true
				value := 0
				for _, h := range cells {
					value += cellValues[h]
				}
				options = append(options, placement{cells: cells, value: value, coverage: strategyCoveragePlacementValue(goals, occupied, cells), packing: strategyCoveragePackingCost(board, occupied, cells)})
			}
		}
	}
	sort.SliceStable(options, func(i, j int) bool { return options[i].value > options[j].value })
	out := [][]Hex{}
	selected := map[int]bool{}
	add := func(i int) {
		if i >= 0 && !selected[i] && len(out) < limit {
			selected[i] = true
			out = append(out, options[i].cells)
		}
	}
	bestCoverage, bestPacking := -1, -1
	for i, option := range options {
		if option.coverage > 0 && (bestCoverage < 0 || option.coverage > options[bestCoverage].coverage) {
			bestCoverage = i
		}
		if bestPacking < 0 || option.packing < options[bestPacking].packing {
			bestPacking = i
		}
	}
	// Keep one reward-progress option and one compact packing option even
	// when terrain adjacency and immediate printed bonuses rank them lower.
	add(bestCoverage)
	add(bestPacking)
	for i := range options {
		add(i)
		if len(out) >= limit {
			break
		}
	}
	return out
}

func strategyBuildings(s *State, p *Player, free bool, allowed []string) []Building {
	_, up := action(p, "build")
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
		for _, cells := range strategyPlacements(p, shape, up, 5) {
			out = append(out, Building{Kind: buildingKind, Cells: cells})
		}
	}
	return out
}

func strategySelections(ids []string, count, limit int) [][]string {
	out := [][]string{}
	var walk func(int, []string)
	walk = func(start int, cards []string) {
		if len(out) >= limit {
			return
		}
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

func strategyInputs(s *State, p *Player, in *EffectInput) []Command {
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
		for _, cards := range strategySelections(in.Cards, in.Count, 40) {
			add(Command{Cards: cards})
		}
	case "adapt":
		for _, cards := range strategySelections(p.Objectives, in.Count, 40) {
			add(Command{Cards: cards})
		}
	case "sun_bathing", "animalPouch", "mapPouch", "glide":
		for count := 1; count <= min(in.Count, len(p.Hand)); count++ {
			for _, cards := range strategySelections(p.Hand, count, 12) {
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
		for _, b := range strategyBuildings(s, p, true, allowed) {
			target := b.Kind
			if target == "enclosure" {
				target = "standard_" + strconv.Itoa(len(b.Cells))
			}
			add(Command{Target: target, Cells: b.Cells})
		}
	case "marketing", "tokenSponsor":
		for _, c := range strategySponsors(s, p) {
			add(c)
		}
	case "wazaSmallAnimal":
		for _, c := range strategyAnimals(s, p) {
			add(c)
		}
	case "extraAction", "hypnosisAction":
		for _, c := range strategyRoot(s, p) {
			add(c)
		}
	case "repeatAction":
		// Only finish declines a multiplier. Generic choice words (including
		// skip) otherwise start another execution with no task/card supplied.
		out = []Command{{Choice: "finish"}}
		for _, c := range strategyRoot(s, p) {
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
	case "sawing", "expandEnclosure", "engineerCopy":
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
			for _, source := range strategyAnimalSources(s, p, d, exclude) {
				copy := strategyHousingCopy(p)
				ordinary := 0
				if len(source.Enclosures) > 0 {
					ordinary = source.Enclosures[0]
				}
				if s.freeAnimalSpace(&copy, d, ordinary, source.SourceAllocation, exclude) != nil {
					continue
				}
				for _, allocation := range strategyAnimalAllocations(&copy, d, false, 0) {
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
		for _, b := range p.Enclosures {
			add(Command{Choice: "remove", Enclosures: []int{b.ID}})
		}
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
	if contains([]string{"marineSponsorExchange", "marineSponsorThree"}, in.Kind) && s.Resolution.SponsorWindow == "before" && s.Resolution.SponsorMode != "money" {
		filtered := []Command{}
		for _, c := range out {
			spendsCash := in.Kind == "marineSponsorExchange" && (c.Choice == "moneyToX" || c.Choice == "moneyToReputation")
			finishesCouponWindow := in.Kind == "marineSponsorThree" && contains([]string{"skip", "money", "discount"}, c.Choice)
			if spendsCash || finishesCouponWindow {
				probeCommand := c
				probeCommand.Kind, probeCommand.Player = "choice", p.ID
				if next, err := Apply(s, probeCommand); err == nil && next.Resolution != nil && next.Resolution.Action == "sponsors" {
					playable := false
					for _, card := range strategySponsors(next, &next.Players[p.ID]) {
						probe := Clone(next)
						if probe.admitSponsor(card) == nil {
							playable = true
							break
						}
					}
					if !playable {
						continue
					}
				}
			}
			filtered = append(filtered, c)
		}
		out = filtered
	}
	return out
}
