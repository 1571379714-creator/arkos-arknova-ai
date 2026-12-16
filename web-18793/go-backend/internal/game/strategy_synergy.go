package game

import (
	"fmt"
	"sort"
)

type strategyVisiblePlan struct {
	value   float64
	cost    int
	housing string
	project string
	reason  string
	animal  string
}

type strategyPlanBuilding struct {
	building Building
	price    int
}

// strategyVisiblePlanPotential prices future options, not committed rewards.
// It never draws, executes an ability or inspects another player's private cards.
// Failed prerequisites/affordability contribute nothing; a legal partner or
// upgrade can therefore improve the same estimate used for every action.
func strategyVisiblePlanPotential(s *State, p *Player, known map[string]bool) (float64, []string) {
	return strategyVisiblePlanPotentialMode(s, p, known, false)
}

func strategyVisiblePlanPotentialMode(s *State, p *Player, known map[string]bool, joint bool) (float64, []string) {
	if s == nil || p == nil || p.ID < 0 || p.ID >= len(s.Players) || s.Phase == "ended" {
		return 0, nil
	}
	power, up, variant := s.startingActionCard(p, "animals")
	r := &Resolution{Player: p.ID, Action: "animals", Power: power, Upgraded: up, Variant: variant, Phase: "main", Remaining: 1}
	programState := *s
	programState.Resolution = r
	buildCache := map[int][]strategyPlanBuilding{}
	projectBefore := strategyVisibleProjectPlans(s, p.ID)
	plans := []strategyVisiblePlan{}
	seen := map[string]bool{}
	ids := append(append([]string{}, p.Hand...), s.Display...)
	for _, id := range ids {
		if !known[id] || seen[id] || contains(p.Played, id) {
			continue
		}
		seen[id] = true
		d, err := s.definition(id)
		if err != nil || d.Kind != "animal" || programState.animalProgram(d) != nil || wazaAnimalAllowed(p, d.Animal) != nil || s.animalConditions(p, d.Animal) != nil {
			continue
		}
		steps := 1
		if power < 1 || !up && power < 2 {
			steps++ // Moving this action to an admission strength costs time.
		}
		from := -1
		access := 1.0
		if !contains(p.Hand, id) {
			for i, shown := range s.Display {
				if shown == id {
					from = i
					break
				}
			}
			if from < 0 {
				continue
			}
			if !up || from+1 > ReputationRange(p.Reputation) {
				if !strategyVisibleCardAccess(s, p, from) {
					continue
				}
				steps++ // A public Cards II draw, followed by hand admission.
				from = -1
			}
			access = .65 * strategyVisibleMarketSafety(s, p, d, id)
		}
		price, err := s.animalAdmissionValue(p, d, r, from)
		if err != nil || price.Current > p.Money {
			continue
		}
		cost := price.Current
		housing := strategyVisibleHousingKey(s, p, d)
		path := "入园"
		if housing == "" {
			if !d.Animal.Standard {
				continue
			}
			choices, found := buildCache[d.Animal.Size]
			if !found {
				choices = strategyVisibleBuildPreviews(s, p, d.Animal.Size)
				buildCache[d.Animal.Size] = choices
			}
			for _, choice := range choices {
				if choice.price+cost > p.Money || !animalTerrainSatisfied(p, choice.building.Cells, d.Animal) {
					continue
				}
				future := strategyPlanPlayerCopy(p)
				future.Enclosures = append(future.Enclosures, Enclosure{ID: nextBuildingID(p), Kind: "enclosure", Cells: choice.building.Cells})
				if s.accommodate(&future, d, Command{Enclosures: []int{nextBuildingID(p)}}) != nil {
					continue
				}
				cost += choice.price
				// Reserve every hex so two plans cannot count overlapping previews.
				housing = "future"
				for _, cell := range choice.building.Cells {
					housing += fmt.Sprintf("|%d,%d", cell.Q, cell.R)
				}
				steps++
				path = "建造→入园"
				break
			}
			if housing == "" {
				continue
			}
		}
		if s.FinalTriggered && steps > 1 {
			continue
		}
		future := *s
		future.Players = append([]Player{}, s.Players...)
		future.Players[p.ID] = *p
		if joint {
			future.Players[p.ID].Money -= cost
		}
		future.Players[p.ID].Played = append(append([]string{}, p.Played...), id)
		// Printed headers and public icons only. Hunter, draw, choice and
		// triggered abilities are deliberately not imagined in this state.
		future.Players[p.ID].Appeal += d.Animal.Appeal
		future.Players[p.ID].Conservation += d.Animal.Conservation
		future.Players[p.ID].Reputation += d.Animal.Reputation
		project, projectGain := "", 0.0
		// Crossing on this admission ends our ordinary turns before a later
		// support action. Actual extra actions remain the reducer lookahead's
		// responsibility, rather than an imagined second ordinary turn.
		if !s.FinalTriggered && future.Players[p.ID].Appeal < ConservationThreshold(future.Players[p.ID].Conservation) {
			for key, value := range strategyVisibleProjectPlans(&future, p.ID) {
				gain := value - projectBefore[key]
				if gain > projectGain || gain == projectGain && gain > 0 && key < project {
					project, projectGain = key, gain
				}
			}
		}
		gain := float64(d.Animal.Appeal) + 2.5*float64(d.Animal.Conservation) + .35*float64(d.Animal.Reputation)
		value := access * .55 * (gain + projectGain) / (1 + .4*float64(steps-1)) / (1 + .025*float64(cost))
		value /= 1 + strategyTempo(s, p)*.6*float64(steps-1+boolInt(project != ""))
		if project != "" {
			path += "→项目" + project
		}
		if !contains(p.Hand, id) && from < 0 {
			path = "取展示牌→" + path
		}
		if value > 0 {
			plan := strategyVisiblePlan{value: value, cost: cost, housing: housing, project: project, reason: fmt.Sprintf("可见计划 %s %s：%s，至少%d步，需%d钱币", id, d.Name, path, steps+boolInt(project != ""), cost), animal: id}
			plans = append(plans, plan)
			if joint && len(housing) >= 9 && housing[:9] == "existing:" {
				for _, e := range p.Enclosures {
					key := fmt.Sprintf("existing:%d", e.ID)
					if key == housing {
						continue
					}
					q := strategyPlanPlayerCopy(p)
					if s.accommodate(&q, d, Command{Enclosures: []int{e.ID}}) != nil {
						continue
					}
					alternative := plan
					alternative.housing = key
					alternative.reason += fmt.Sprintf("，预留已有住房%d", e.ID)
					plans = append(plans, alternative)
				}
			}
		}
	}
	if joint {
		limit := 2
		if s.FinalTriggered {
			limit = 1
		}
		return strategyJointPlanSelection(plans, p.Money, limit)
	}
	sort.SliceStable(plans, func(i, j int) bool { return plans[i].value > plans[j].value })
	value, budget := 0.0, p.Money
	reasons := []string{}
	reserved := map[string]bool{}
	projects := map[string]bool{}
	planLimit := 2
	if s.FinalTriggered {
		planLimit = 1
	}
	for _, plan := range plans {
		if len(reasons) == planLimit {
			break
		}
		if plan.cost > budget || plan.project != "" && projects[plan.project] {
			continue
		}
		keys := strategyPlanHousingResources(plan.housing)
		conflict := false
		for _, key := range keys {
			conflict = conflict || reserved[key]
		}
		if conflict {
			continue
		}
		for _, key := range keys {
			reserved[key] = true
		}
		projects[plan.project] = true
		budget -= plan.cost
		value += plan.value
		reasons = append(reasons, plan.reason)
	}
	return min(12.0, value), reasons
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func strategyPlanPlayerCopy(p *Player) Player {
	q := *p
	q.Enclosures = append([]Enclosure{}, p.Enclosures...)
	for i, e := range q.Enclosures {
		if e.Spaces != nil {
			q.Enclosures[i].Spaces = map[string]int{}
			for id, n := range e.Spaces {
				q.Enclosures[i].Spaces[id] = n
			}
		}
	}
	return q
}

func strategyVisibleHousingKey(s *State, p *Player, d Definition) string {
	for _, e := range p.Enclosures {
		q := strategyPlanPlayerCopy(p)
		if s.accommodate(&q, d, Command{Enclosures: []int{e.ID}}) == nil {
			return fmt.Sprintf("existing:%d", e.ID)
		}
	}
	// Reuse actual split/zero-capacity/flock validation, reserving this shared
	// housing conservatively rather than inventing a second capacity rule.
	if s.animalHasHousing(p, d) {
		return "shared-special-or-flock"
	}
	return ""
}

// At most 24 geometry probes and 6 legal previews per size, cached by caller.
// Missing a difficult placement is conservative; no illegal one earns value.
func strategyVisibleBuildPreviews(s *State, p *Player, size int) []strategyPlanBuilding {
	power, up, variant := s.startingActionCard(p, "build")
	remaining := power
	if variant == 3 {
		remaining++
	}
	r := &Resolution{Player: p.ID, Action: "build", Power: power, Upgraded: up, Variant: variant, Phase: "main", Remaining: remaining}
	shape := BuildingShape("enclosure", size)
	if len(shape) == 0 || size > remaining || 2*size > p.Money {
		return nil
	}
	_, currentBuildII := s.effectiveAction(p, "build")
	terrainAllowed := variant == 4 || contains(p.Played, "219")
	out := []strategyPlanBuilding{}
	probes := 0
	for _, cell := range boardReadOnly(p) {
		if cell.Terrain != "land" {
			continue
		}
		for rotation := 0; rotation < 6; rotation++ {
			for _, flip := range []bool{false, true} {
				probes++
				b := Building{Kind: "enclosure", Cells: Transform(shape, rotation, flip, cell.Hex)}
				_, price, _, err := ordinaryBuildingTerms(p, r, b)
				// This is a transformed printed standard shape, with no uniqueness
				// or kiosk spacing rules. Reuse the reducer's terrain/connection
				// validator directly, avoiding its redundant shape normalization.
				if err == nil && p.Money >= price && validateBuildTerrain(p, b.Cells, currentBuildII, false, terrainAllowed) == nil {
					out = append(out, strategyPlanBuilding{b, price})
				}
				if probes >= 24 || len(out) == 6 {
					return out
				}
			}
		}
	}
	return out
}

func strategyPlanHousingResources(key string) []string {
	if len(key) < 6 || key[:6] != "future" {
		return []string{key}
	}
	// Deliberately reserve all future construction as one action as well as
	// all cells; this prevents overvaluing two hypothetical I-face builds.
	return []string{"future-build"}
}

// A real public support check supplies reward/conditions/occupied/claimed rules.
// Opportunity is lower when an opponent is already publicly qualified.
func strategyVisibleProjectPlans(s *State, who int) map[string]float64 {
	out := map[string]float64{}
	p := &s.Players[who]
	_, associationUp, _ := s.startingActionCard(p, "association")
	for _, project := range s.Projects {
		if project.Row != "base" && !associationUp {
			continue
		}
		d, err := s.definition(project.ID)
		if err != nil || d.Project.Condition.Type == "release_animal" {
			continue
		}
		for tier := range d.Project.Slots {
			plan, err := s.CheckSupport(who, project.ID, tier, "")
			if err != nil {
				continue
			}
			race := 1.0
			for other := range s.Players {
				if other != who {
					q := &s.Players[other]
					power, up, _ := s.startingActionCard(q, "association")
					workers := workerCost(q, "project")
					if workers > 0 && q.Available >= workers && power+min(5, q.X) >= 5 && (project.Row == "base" || up) {
						if _, err := s.CheckSupport(other, project.ID, tier, ""); err == nil {
							race *= .75
						}
					}
				}
			}
			workers := workerCost(p, "project")
			if workers == 0 || p.Available < workers {
				race *= .65
			}
			value := race * (2.5*float64(plan.Reward.Conservation) + .35*float64(plan.Reward.Reputation))
			out[project.ID] = max(out[project.ID], value)
		}
	}
	return out
}

func strategyVisibleMarketSafety(s *State, p *Player, d Definition, id string) float64 {
	safety := 1.0
	for other := range s.Players {
		if other == p.ID {
			continue
		}
		q := &s.Players[other]
		power, up, variant := s.startingActionCard(q, "animals")
		for slot, shown := range s.Display {
			if shown != id {
				continue
			}
			if strategyVisibleCardAccess(s, q, slot) {
				safety *= .8
				continue
			}
			if !up || power < 1 || slot+1 > ReputationRange(q.Reputation) || s.animalConditions(q, d.Animal) != nil {
				continue
			}
			price, err := s.animalAdmissionValue(q, d, &Resolution{Upgraded: up, Variant: variant}, slot)
			if err == nil && q.Money >= price.Current && s.animalHasHousing(q, d) {
				safety *= .8
			}
		}
	}
	return safety
}

// Run only public-card acquisition on a tiny private state. This reuses the
// actual snap thresholds (including marine variants) and Cards II range check
// without cloning or reading either player's hand or the hidden decks.
func strategyVisibleCardAccess(s *State, p *Player, slot int) bool {
	if slot < 0 || slot >= len(s.Display) || s.Display[slot] == "" {
		return false
	}
	power, up, variant := s.startingActionCard(p, "cards")
	if power < 1 {
		return false
	}
	preview := State{Ruleset: s.Ruleset, Display: append([]string{}, s.Display...), Players: make([]Player, p.ID+1), Resolution: &Resolution{Player: p.ID, Action: "cards", Power: power, Upgraded: up, Variant: variant, Phase: "main", Remaining: 1}}
	preview.Players[p.ID] = Player{ID: p.ID, Name: p.Name, Reputation: p.Reputation}
	q := &preview.Players[p.ID]
	if preview.cardsMain(q, Command{Mode: "snap", Slots: []int{slot}}, power, up) == nil {
		return true
	}
	// A failed snap only checks thresholds before mutating the tiny state.
	return up && preview.chooseCardsDraw(Command{Choice: "display", Slots: []int{slot}}) == nil
}
