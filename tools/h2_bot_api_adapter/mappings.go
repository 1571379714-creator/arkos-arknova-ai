package main

import (
	"encoding/json"
	"sort"
	"strings"
	"sync"

	"arknova.training/internal/game"
)

var (
	pyToGoTile = map[string]string{
		"money10":                         "money_10",
		"xtoken3":                         "x_tokens_3",
		"reputation2":                     "reputation_2",
		"university":                      "university_1",
		"partner_zoo":                     "partner_zoo_1",
		"enclosure3":                      "standard_enclosure_3",
		"cards3":                          "draw_cards_3",
		"multiplier":                      "multiplier_1",
		"sponsor":                         "marketing",
		"ignore_animal_requirements_3":    "ignore_animal_requirements_3",
		"base_project_requirement_icon_1": "base_project_requirement_icon_1",
		"extra_shift_1":                   "extra_shift_1",
		"posturing_3":                     "posturing_3",
		"adaptation_3":                    "adaptation_3",
		"snap_and_hand_limit_1":           "snap_and_hand_limit_1",
	}

	goToPyTile = map[string]string{
		"money_10":                        "money10",
		"x_tokens_3":                      "xtoken3",
		"reputation_2":                    "reputation2",
		"university_1":                    "university",
		"partner_zoo_1":                   "partner_zoo",
		"standard_enclosure_3":            "enclosure3",
		"draw_cards_3":                    "cards3",
		"multiplier_1":                    "multiplier",
		"marketing":                       "sponsor",
		"ignore_animal_requirements_3":    "ignore_animal_requirements_3",
		"base_project_requirement_icon_1": "base_project_requirement_icon_1",
		"extra_shift_1":                   "extra_shift_1",
		"posturing_3":                     "posturing_3",
		"adaptation_3":                    "adaptation_3",
		"snap_and_hand_limit_1":           "snap_and_hand_limit_1",
	}

	pyToGoUni = map[string]string{
		"science_rep": "reputation",
		"science2":    "science",
		"hand":        "hand",
	}

	goToPyUni = map[string]string{
		"reputation": "science_rep",
		"science":    "science2",
		"hand":       "hand",
	}

	defaultCubeBonuses = []string{
		"snap",
		"free_standard_2",
		"income_money_5",
		"income_conservation_1",
		"worker_1",
		"money_12",
		"x_3",
	}

	allContinents = []string{"africa", "americas", "asia", "australia", "europe"}
	baseUnisPy    = []string{"hand", "science2", "science_rep"}
)

func pyTileToGo(t string) string {
	if g, ok := pyToGoTile[t]; ok {
		return g
	}
	return t
}

func goTileToPy(t string) string {
	if p, ok := goToPyTile[t]; ok {
		return p
	}
	return t
}

func pyUniToGo(u string) string {
	if g, ok := pyToGoUni[u]; ok {
		return g
	}
	return u
}

func goUniToPy(u string) string {
	if p, ok := goToPyUni[u]; ok {
		return p
	}
	return u
}

func pyTaskToGo(t string) string {
	if t == "partner_zoo" {
		return "partner"
	}
	return t
}

func goTaskToPy(t string) string {
	if t == "partner" {
		return "partner_zoo"
	}
	return t
}

// PyMapToGo maps all 25 Rust/Python map names (and friendly aliases) to Go MapIDs.
func PyMapToGo(name string) string {
	s := strings.TrimSpace(strings.ToLower(name))
	s = strings.ReplaceAll(s, "-", "")
	s = strings.ReplaceAll(s, "_", "")
	if s == "" || s == "0" || s == "map0" || s == "plan0" {
		return "0"
	}
	if s == "a" || s == "mapa" || s == "plana" {
		return "A"
	}
	if s == "t1" || s == "mapt1" || s == "plant1" {
		return "T1"
	}
	if strings.HasPrefix(s, "plan") {
		rest := s[4:]
		if rest == "a" {
			return "A"
		}
		if rest == "t1" {
			return "T1"
		}
		return rest
	}
	if strings.HasPrefix(s, "map") {
		rest := s[3:]
		if rest == "a" {
			return "A"
		}
		if rest == "t1" {
			return "T1"
		}
		return rest
	}
	if s == "a" {
		return "A"
	}
	return s
}

// GoMapToPy maps all 25 Go MapIDs to canonical Rust MapId::as_str names.
func GoMapToPy(id string) string {
	s := strings.TrimSpace(strings.ToLower(id))
	switch s {
	case "", "0", "map0":
		return "map0"
	case "a", "plana", "mapa":
		return "plana"
	case "t1", "plant1", "mapt1":
		return "plant1"
	default:
		if strings.HasPrefix(s, "plan") {
			return s
		}
		return "plan" + s
	}
}

func normRustBuildingToGo(kind string, name *string) string {
	switch kind {
	case "aviary":
		return "large_bird_aviary"
	case "tunnel", "sponsor:279":
		return "tunnel"
	case "unique":
		if name != nil && *name != "" {
			if *name == "279" {
				return "tunnel"
			}
			return "sponsor:" + *name
		}
		return "unique"
	default:
		return kind
	}
}

func normGoBuildingToRust(kind string) string {
	switch kind {
	case "large_bird_aviary":
		return "aviary"
	case "tunnel":
		return "tunnel"
	default:
		if strings.HasPrefix(kind, "standard_") {
			return "enclosure"
		}
		return kind
	}
}

func breakLimitForPlayers(n int) int {
	switch n {
	case 3:
		return 12
	case 4:
		return 15
	default:
		return 9
	}
}

func appealIncome(a int) int {
	thresholds := []int{0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15, 17, 20, 23, 26, 29, 32, 36, 40, 44, 48, 52, 56, 61, 66, 71, 76, 81, 86, 91, 96, 102, 108}
	income := 5
	for i, t := range thresholds {
		if a >= t {
			income = i + 5
		}
	}
	return income
}

type projectMeta struct {
	ID         string
	Name       string
	Tag        string
	Thresholds []int
	Rewards    []int
}

type staticCatalogMeta struct {
	projectsByRuleset map[string]map[string]projectMeta
	cubeBonusesByMap  map[string][]string
	neutralZooCards   map[string][]string // sorted non-wave zoo card IDs
	allZooCards       map[string][]string // fallback sorted zoo card IDs
	endgameCards      map[string][]string // sorted endgame card IDs
	baseProjectCards  map[string][]string // sorted baseProject card IDs
	cardKind          map[string]map[string]string
}

var (
	metaOnce sync.Once
	metaData staticCatalogMeta
)

func getCatalogMeta() *staticCatalogMeta {
	metaOnce.Do(func() {
		metaData = staticCatalogMeta{
			projectsByRuleset: map[string]map[string]projectMeta{},
			cubeBonusesByMap:  map[string][]string{},
			neutralZooCards:   map[string][]string{},
			allZooCards:       map[string][]string{},
			endgameCards:      map[string][]string{},
			baseProjectCards:  map[string][]string{},
			cardKind:          map[string]map[string]string{},
		}

		// Load map project cube bonuses from Go's embedded maps.json.
		var mapDefs []game.MapDefinition
		if err := json.Unmarshal(game.MapData(), &mapDefs); err == nil {
			for _, md := range mapDefs {
				cbs := make([]string, 0, len(md.ProjectBonuses))
				for _, b := range md.ProjectBonuses {
					cbs = append(cbs, b.ID)
				}
				if len(cbs) > 0 {
					metaData.cubeBonusesByMap[strings.ToUpper(md.ID)] = cbs
				}
			}
		}

		for _, ruleset := range []string{"base", "marine"} {
			pmap := map[string]projectMeta{}
			kmap := map[string]string{}
			var neutralZoo, allZoo, endgames, baseProjs []string

			deck, err := game.OriginalDeck(ruleset)
			if err == nil {
				for _, c := range deck {
					kmap[c.ID] = c.Kind
					switch c.Kind {
					case "project", "baseProject":
						var pf game.ProjectFacts
						_ = json.Unmarshal(c.Facts, &pf)
						th := make([]int, 0, len(pf.Slots))
						rw := make([]int, 0, len(pf.Slots))
						for _, sl := range pf.Slots {
							th = append(th, sl.Condition.Minimum)
							rw = append(rw, sl.Reward.Conservation)
						}
						pmap[c.ID] = projectMeta{
							ID:         c.ID,
							Name:       c.Name,
							Tag:        pf.Condition.Tag,
							Thresholds: th,
							Rewards:    rw,
						}
						if c.Kind == "baseProject" {
							baseProjs = append(baseProjs, c.ID)
						} else {
							allZoo = append(allZoo, c.ID)
							neutralZoo = append(neutralZoo, c.ID)
						}
					case "endgame":
						endgames = append(endgames, c.ID)
					case "animal":
						allZoo = append(allZoo, c.ID)
						var af game.AnimalFacts
						_ = json.Unmarshal(c.Facts, &af)
						if !af.Wave {
							neutralZoo = append(neutralZoo, c.ID)
						}
					case "sponsor":
						allZoo = append(allZoo, c.ID)
						var sf game.SponsorFacts
						_ = json.Unmarshal(c.Facts, &sf)
						if !sf.Wave {
							neutralZoo = append(neutralZoo, c.ID)
						}
					}
				}
			}
			// Include promo cards in kind lookup.
			if lib, err := game.OriginalLibraryData(); err == nil {
				for _, c := range lib.Cards {
					if c.Set == "promo" {
						kmap[c.ID] = c.Kind
					}
				}
			}

			sort.Strings(neutralZoo)
			sort.Strings(allZoo)
			sort.Strings(endgames)
			sort.Strings(baseProjs)

			metaData.projectsByRuleset[ruleset] = pmap
			metaData.cardKind[ruleset] = kmap
			metaData.neutralZooCards[ruleset] = neutralZoo
			metaData.allZooCards[ruleset] = allZoo
			metaData.endgameCards[ruleset] = endgames
			metaData.baseProjectCards[ruleset] = baseProjs
		}
	})
	return &metaData
}

func projectCubeID(goMapID string, tokenIdx int) string {
	m := getCatalogMeta()
	cbs := m.cubeBonusesByMap[strings.ToUpper(goMapID)]
	if len(cbs) == 0 {
		cbs = defaultCubeBonuses
	}
	if tokenIdx >= 0 && tokenIdx < len(cbs) && cbs[tokenIdx] != "" {
		return cbs[tokenIdx]
	}
	if tokenIdx >= 0 && tokenIdx < len(defaultCubeBonuses) {
		return defaultCubeBonuses[tokenIdx]
	}
	return ""
}

// scoreProjectCubeBonus provides a deterministic strategic preference when Rust
// exposes multiple identical project support keys that differ only in which map cube
// token (0..6) to lift.
func scoreProjectCubeBonus(goMapID string, tokenIdx int, turnsTaken int) float64 {
	if tokenIdx < 0 {
		return 0.0
	}
	cid := projectCubeID(goMapID, tokenIdx)
	early := turnsTaken < 20
	late := turnsTaken >= 32
	switch cid {
	case "worker_1":
		if early {
			return 100.0
		}
		if late {
			return 20.0
		}
		return 65.0
	case "income_conservation_1":
		if late {
			return 25.0
		}
		return 88.0
	case "income_money_5":
		if late {
			return 18.0
		}
		return 78.0
	case "income_take_card_and_unlock_discard_boost":
		if early {
			return 92.0
		}
		return 55.0
	case "upgrade_action_1":
		return 85.0
	case "partner_zoo_1", "university_1":
		return 82.0
	case "determination_1":
		return 80.0
	case "free_standard_2", "free_special_enclosure":
		return 72.0
	case "conservation_1":
		if late {
			return 90.0
		}
		return 60.0
	case "money_12":
		return 68.0
	case "reputation_3":
		return 66.0
	case "reputation_2":
		return 62.0
	case "x_3":
		return 58.0
	case "snap", "animal_magnet":
		return 56.0
	case "income_clever_2", "income_free_person_sponsor", "income_marketing", "income_pouch_2", "income_sawing_1":
		if late {
			return 15.0
		}
		return 54.0
	case "adaptation_3", "remove_continent_marker":
		return 50.0
	default:
		return float64(10 - tokenIdx)
	}
}
