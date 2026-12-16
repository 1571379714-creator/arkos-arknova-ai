package game

import (
	"encoding/json"
	"fmt"
	"strings"
	"sync"
)

// Definitions are compiled from the independently recorded mechanism facts.
// A printed ID is resolved against the selected edition before any rule runs.
type Definition struct {
	OriginalCard
	Animal  AnimalFacts
	Sponsor SponsorFacts
	Project ProjectFacts
	Final   FinalFacts
}
type Ability struct {
	Type  string          `json:"type"`
	Value json.RawMessage `json:"value"`
}

func (a Ability) Number() int  { var n int; _ = json.Unmarshal(a.Value, &n); return n }
func (a Ability) Text() string { var t string; _ = json.Unmarshal(a.Value, &t); return t }

type Accommodation struct {
	Type     string `json:"type"`
	Capacity int    `json:"capacity"`
}
type AnimalFacts struct {
	PeacefulAlternatives []AbilityAlternative `json:"peacefulAlternatives"`
	Size                 int                  `json:"size"`
	Cost                 int                  `json:"cost"`
	Water                int                  `json:"water"`
	Rock                 int                  `json:"rock"`
	Tags                 []string             `json:"tags"`
	Requirements         []string             `json:"requirements"`
	Abilities            []Ability            `json:"abilities"`
	Reef                 []Ability            `json:"reefDwellerEffects"`
	IsReef               bool                 `json:"isReefDweller"`
	Wave                 bool                 `json:"wave"`
	Standard             bool                 `json:"canBeInStandardEnclosure"`
	Special              []Accommodation      `json:"specialEnclosures"`
	Appeal               int                  `json:"appeal"`
	Conservation         int                  `json:"conservation"`
	Reputation           int                  `json:"reputation"`
}
type AbilityAlternative struct {
	Normal      Ability `json:"normal"`
	Replacement Ability `json:"replacement"`
}
type PrintedCondition struct {
	Building string `json:"building"`
	Op       string `json:"op"`
	Tag      string `json:"tag"`
	Action   string `json:"action"`
	Track    string `json:"track"`
	Count    int    `json:"count"`
}
type SponsorFacts struct {
	Person         bool               `json:"person"`
	PrintedRewards Resources          `json:"printedRewards"`
	UniqueBuilding SponsorBuilding    `json:"uniqueBuilding"`
	Level          int                `json:"level"`
	ProvidedIcons  map[string]int     `json:"providedIcons"`
	Requirements   []PrintedCondition `json:"requirements"`
	Effects        []json.RawMessage  `json:"effects"`
	Wave           bool               `json:"wave"`
}

type SponsorBuilding struct {
	Present   bool     `json:"present"`
	Cells     [][2]int `json:"cells"`
	Size      int      `json:"size"`
	Water     int      `json:"adjacentWaterHexes"`
	Rock      int      `json:"adjacentRockHexes"`
	Placement struct {
		Water        int  `json:"adjacentWaterHexes"`
		Rock         int  `json:"adjacentRockHexes"`
		MinBorder    int  `json:"minBorderHexes"`
		Disconnected bool `json:"mayBeDisconnected"`
	} `json:"placement"`
}
type Metric struct {
	Type             string   `json:"type"`
	Tag              string   `json:"tag"`
	Track            string   `json:"track"`
	Include          []string `json:"include"`
	MinSize          int      `json:"printedStandardSizeMin"`
	MaxSize          int      `json:"printedStandardSizeMax"`
	Minimum          int      `json:"minimum"`
	AnimalTag        string   `json:"animalTag"`
	TagClass         string   `json:"tagClass"`
	AnimalTags       []string `json:"includedAnimalTags"`
	OwnPartnerWeight int      `json:"ownPartnerIconsWeight"`
	ExcludedProjects []string `json:"excludedProjectIds"`
	BuildingTypes    []string `json:"buildingTypes"`
}
type SlotCondition struct {
	Type    string `json:"type"`
	Minimum int    `json:"minimum"`
	Values  []int  `json:"values"`
}
type Resources struct {
	Appeal       int `json:"appeal"`
	Conservation int `json:"conservation"`
	Reputation   int `json:"reputation"`
	Money        int `json:"money"`
}
type ProjectSlot struct {
	Position  int               `json:"position"`
	Condition SlotCondition     `json:"condition"`
	Reward    Resources         `json:"reward"`
	Effects   []json.RawMessage `json:"effects"`
}
type ProjectFacts struct {
	Mechanism  string            `json:"mechanism"`
	Condition  Metric            `json:"condition"`
	Slots      []ProjectSlot     `json:"slots"`
	OnPublish  []json.RawMessage `json:"onPublish"`
	RepeatWith []string          `json:"allowRepeatSupportWithSponsorIds"`
}
type ScoreThreshold struct {
	Minimum      int `json:"minimum"`
	Conservation int `json:"conservation"`
}
type BoardObjective struct {
	Type         string `json:"type"`
	Conservation int    `json:"conservation"`
}
type FinalFacts struct {
	Metric  Metric `json:"metric"`
	Scoring struct {
		Type             string           `json:"type"`
		Thresholds       []ScoreThreshold `json:"thresholds"`
		Objectives       []BoardObjective `json:"objectives"`
		ConservationEach int              `json:"conservationEach"`
		Cap              int              `json:"cap"`
	} `json:"scoring"`
}

var definitionsOnce sync.Once
var definitions map[string]map[string]Definition

func compileDefinitions() {
	definitions = map[string]map[string]Definition{}
	for _, set := range []string{"base", "marine"} {
		cards, err := OriginalDeck(set)
		if err != nil {
			panic(err)
		}
		definitions[set] = map[string]Definition{}
		for _, card := range append(cards, promoCards()...) {
			d := Definition{OriginalCard: card}
			var target any
			switch card.Kind {
			case "animal":
				target = &d.Animal
			case "sponsor":
				target = &d.Sponsor
			case "project", "baseProject":
				target = &d.Project
			case "endgame":
				target = &d.Final
			default:
				panic("unknown definition kind " + card.Kind)
			}
			if err := json.Unmarshal(card.Facts, target); err != nil {
				panic(err)
			}
			if _, exists := definitions[set][card.ID]; exists {
				panic("duplicate resolved ID " + card.ID)
			}
			definitions[set][card.ID] = d
		}
	}
}
func RulesDefinition(set, id string) (Definition, error) {
	definitionsOnce.Do(compileDefinitions)
	if set == "" {
		set = "base"
	}
	d, ok := definitions[set][id]
	if !ok {
		return Definition{}, fmt.Errorf("%s 规则集没有牌号 %s", set, id)
	}
	return d, nil
}
func (s *State) definition(id string) (Definition, error) {
	d, err := RulesDefinition(s.Ruleset, id)
	if err == nil && d.PromoPack != "" && !contains(s.Options.PromoPacks, d.PromoPack) {
		return Definition{}, fmt.Errorf("本局未启用推广卡 %s", id)
	}
	return d, err
}
func canonicalTag(tag string) string {
	switch tag {
	case "research":
		return "science"
	case "pet":
		return "petting"
	}
	return tag
}

var continentTags = []string{"africa", "americas", "asia", "australia", "europe"}
var animalTags = []string{"bird", "predator", "herbivore", "primate", "reptile", "bear", "petting", "sea_animal"}

// Icon counts include printed housing terrain icons, but never prerequisite
// icons. Sponsors have a separate providedIcons field to prevent double counts.
func (s *State) Icons(player int) (map[string]int, error) {
	if player < 0 || player >= len(s.Players) {
		return nil, fmt.Errorf("无效玩家")
	}
	p := &s.Players[player]
	icons := map[string]int{}
	for _, id := range p.Played {
		d, err := s.definition(id)
		if err != nil {
			return nil, err
		}
		switch d.Kind {
		case "animal":
			for _, t := range d.Animal.Tags {
				icons[canonicalTag(t)]++
			}
			icons["water"] += d.Animal.Water
			icons["rock"] += d.Animal.Rock
		case "sponsor":
			for t, n := range d.Sponsor.ProvidedIcons {
				icons[canonicalTag(t)] += n
			}
		default:
			return nil, fmt.Errorf("%s 不是可置于动物园的牌", id)
		}
	}
	for _, t := range p.Partners {
		icons[t]++
	}
	for _, u := range p.Universities {
		switch u {
		case "hand":
		case "science":
			icons["science"] += 2
		case "reputation":
			icons["science"]++
		default:
			if !strings.HasPrefix(u, "animal:") || !contains(animalTags, strings.TrimPrefix(u, "animal:")) {
				return nil, fmt.Errorf("未知大学 %s", u)
			}
			icons["science"]++
			icons[strings.TrimPrefix(u, "animal:")]++
		}
	}
	for _, e := range p.Enclosures {
		if e.Kind == "small_aquarium" || e.Kind == "large_aquarium" {
			icons["water"]++
		}
	}
	return icons, nil
}
func (s *State) printedConditions(p *Player) (int, error) {
	n := 0
	for _, id := range p.Played {
		if contains(p.Rescued, id) {
			continue
		}
		d, err := s.definition(id)
		if err != nil {
			return 0, err
		}
		if d.Kind == "animal" {
			n += len(d.Animal.Requirements)
		}
		if d.Kind == "sponsor" {
			for _, c := range d.Sponsor.Requirements {
				if c.Op == "icon_count_at_least" {
					n += c.Count
				} else {
					n++
				}
			}
		}
	}
	return n, nil
}
