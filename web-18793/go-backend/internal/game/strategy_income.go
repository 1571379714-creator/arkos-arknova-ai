package game

import "sort"

// Utility of recurring income, not actual cash or scoring rewards. Each band
// has a lower marginal value; accumulating a second large income engine is
// worth less than establishing the first one.
func strategyIncomeUtility(income int) float64 {
	income = max(0, income)
	return float64(min(income, 10)) + .55*float64(max(0, min(income, 20)-10)) +
		.25*float64(max(0, min(income, 35)-20)) + .08*float64(max(0, income-35))
}

// At most two owned, known animals with real prerequisites and already legal
// standard housing. This deliberately excludes speculative construction, public
// card acquisition, special/flock housing and unseen draws. Those opportunities
// still belong to the separate visible-plan evaluator; this liquidity signal
// must be cheap enough to evaluate for every candidate position.
func strategyIncomeDemand(s *State, p *Player, known map[string]bool) int {
	if s == nil || p == nil || s.FinalTriggered || s.Phase == "ended" || s.Phase == "scoring" || p.Money >= 120 || len(known) == 0 || len(p.Enclosures) == 0 {
		return 0
	}
	hasEmpty := false
	for _, enclosure := range p.Enclosures {
		hasEmpty = hasEmpty || enclosure.Kind == "enclosure" && enclosure.Animal == ""
	}
	if !hasEmpty {
		return 0
	}
	type option struct {
		d     Definition
		cost  int
		value int
	}
	options := []option{}
	power, up, variant := s.startingActionCard(p, "animals")
	r := &Resolution{Player: p.ID, Action: "animals", Power: power, Upgraded: up, Variant: variant, Phase: "main", Remaining: 1}
	model := *s
	model.Resolution = r
	seen := map[string]bool{}
	for _, id := range p.Hand {
		if !known[id] || seen[id] || contains(p.Played, id) {
			continue
		}
		seen[id] = true
		d, err := s.definition(id)
		if err != nil || d.Kind != "animal" || !d.Animal.Standard || model.animalProgram(d) != nil ||
			wazaAnimalAllowed(p, d.Animal) != nil || s.animalConditions(p, d.Animal) != nil {
			continue
		}
		price, err := s.animalAdmissionValue(p, d, r, -1)
		if err == nil && price.Current <= p.Money+60 {
			options = append(options, option{d, price.Current, d.Animal.Appeal + 3*d.Animal.Conservation})
		}
	}
	sort.SliceStable(options, func(i, j int) bool { return options[i].value > options[j].value })
	// Only standard enclosures are touched; special Spaces maps remain read-only.
	q := *p
	q.Enclosures = append([]Enclosure{}, p.Enclosures...)
	spend, count := 0, 0
	for _, op := range options {
		if count == 2 {
			break
		}
		if spend+op.cost > p.Money+60 {
			continue
		}
		for _, building := range q.Enclosures {
			if building.Kind == "enclosure" && s.accommodate(&q, op.d, Command{Enclosures: []int{building.ID}}) == nil {
				spend += op.cost
				count++
				break
			}
		}
	}
	return spend
}

func strategyIncomeLiquidity(cash, demand int) float64 {
	surplus := min(120, max(0, cash-demand))
	return .25 + .75/(1+float64(surplus)/20)
}

func strategyRecurringIncomeValue(s *State, p *Player, known map[string]bool, tempo float64) float64 {
	if s == nil || p == nil || s.FinalTriggered || s.Phase == "ended" || s.Phase == "scoring" {
		return 0
	}
	income := appealIncome(p.Appeal) + kioskIncome(p) + mapIncome(p) + p.Income
	demand := strategyIncomeDemand(s, p, known)
	// Nearer public break progress makes realization less speculative. Tempo
	// discounts remaining development time; exact terminal evaluation takes over
	// when the final round is triggered. Neither factor promises future breaks.
	breakProgress := 0.0
	if s.BreakLimit > 0 {
		breakProgress = min(1.0, max(0.0, float64(s.Break)/float64(s.BreakLimit)))
	}
	return strategyIncomeUtility(income) * strategyIncomeLiquidity(p.Money, demand) *
		(.8 - .5*min(1.0, max(0.0, tempo))) * (.6 + .4*breakProgress)
}
