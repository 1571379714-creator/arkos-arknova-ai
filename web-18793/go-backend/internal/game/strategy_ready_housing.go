package game

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"sort"
)

const StrategyR3Version = "agy-directed-r3-20261025"
const StrategyR2Version = "agy-directed-r3-20261025"

func StrategyR3PrimaryPolicy() StrategyPolicy {
	return ConfigLegacyFullPolicy()
}

func StrategyR2PrimaryPolicy() StrategyPolicy {
	return ConfigLegacyFullPolicy()
}

func StrategyR3Identity(policy StrategyPolicy) string {
	b, _ := json.Marshal(struct {
		Version string
		Policy  StrategyPolicy
	}{StrategyR3Version, policy})
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func StrategyR2Identity(policy StrategyPolicy) string {
	return StrategyR3Identity(policy)
}

// ReadyHousingOption represents one animal card's compatibility with standard empty enclosures.
type ReadyHousingOption struct {
	Card       string  `json:"card"`
	Weight     float64 `json:"weight"`
	Enclosures []int   `json:"enclosures"`
}

type ReadyHousingEstimate struct {
	LegacyIndependentValue float64              `json:"legacyIndependentValue"`
	IndependentValue       float64              `json:"independentValue"`
	Value                  float64              `json:"reservedValue"`
	Options                []ReadyHousingOption `json:"options"`
	Assignments            map[string]int       `json:"assignments"`
}

func strategyReadyHousingOptions(s *State, p *Player, known map[string]bool) []ReadyHousingOption {
	out := []ReadyHousingOption{}
	for _, id := range p.Hand {
		if !known[id] {
			continue
		}
		d, err := s.definition(id)
		if err != nil || d.Kind != "animal" {
			continue
		}
		op := ReadyHousingOption{Card: id, Weight: min(4.5, strategyCardValue(s, p, id)*.35)}
		for _, b := range p.Enclosures {
			if b.Kind != "enclosure" || b.Animal != "" {
				continue
			}
			trial := *p
			trial.Enclosures = append([]Enclosure{}, p.Enclosures...)
			if s.accommodate(&trial, d, Command{Enclosures: []int{b.ID}}) == nil {
				op.Enclosures = append(op.Enclosures, b.ID)
			}
		}
		if len(op.Enclosures) > 0 {
			out = append(out, op)
		}
	}
	return out
}

// Greedy descending weights with augmenting paths produces maximum-weight
// bipartite matching on the standard enclosure readiness matroid.
func strategyMatchReadyHousing(options []ReadyHousingOption) ReadyHousingEstimate {
	r := ReadyHousingEstimate{Options: options, Assignments: map[string]int{}}
	for _, op := range options {
		r.IndependentValue += op.Weight
	}
	ordered := append([]ReadyHousingOption{}, options...)
	sort.SliceStable(ordered, func(i, j int) bool { return ordered[i].Weight > ordered[j].Weight })
	owner := map[int]int{}
	var augment func(int, map[int]bool) bool
	augment = func(index int, visited map[int]bool) bool {
		for _, id := range ordered[index].Enclosures {
			if visited[id] {
				continue
			}
			visited[id] = true
			prior, used := owner[id]
			if !used || augment(prior, visited) {
				owner[id] = index
				return true
			}
		}
		return false
	}
	for i := range ordered {
		if augment(i, map[int]bool{}) {
			r.Value += ordered[i].Weight
		}
	}
	for id, index := range owner {
		r.Assignments[ordered[index].Card] = id
	}
	return r
}

func strategyReservedReadyHousing(s *State, p *Player, known map[string]bool) ReadyHousingEstimate {
	return strategyMatchReadyHousing(strategyReadyHousingOptions(s, p, known))
}

// Diagnostic accessor applies the same observation boundary as the policy.
func AuditReadyHousing(s *State, who int) (ReadyHousingEstimate, error) {
	m, v, err := stableStrategyModel(s, who)
	if err != nil {
		return ReadyHousingEstimate{}, err
	}
	known := strategyKnown(m, v, who)
	p := &m.Players[who]
	r := strategyReservedReadyHousing(m, p, known)
	for _, id := range p.Hand {
		if !known[id] {
			continue
		}
		d, e := m.definition(id)
		if e != nil || d.Kind != "animal" {
			continue
		}
		for _, b := range p.Enclosures {
			if b.Kind == "enclosure" && b.Animal == "" && effectiveEnclosureSize(p, b) >= d.Animal.Size && animalTerrainSatisfied(p, b.Cells, d.Animal) {
				r.LegacyIndependentValue += min(4.5, strategyCardValue(m, p, id)*.35)
				break
			}
		}
	}
	return r, nil
}
