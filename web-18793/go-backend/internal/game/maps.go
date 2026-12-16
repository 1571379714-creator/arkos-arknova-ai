package game

import (
	"encoding/json"
	"fmt"
	"strings"
	"sync"
)

type MapDefinition struct {
	ID                string          `json:"id"`
	Name              string          `json:"nameZh"`
	Summary           string          `json:"mechanismSummaryZh"`
	Edition           string          `json:"edition"`
	Special           json.RawMessage `json:"mapSpecialAbility"`
	StartingBuildings []struct {
		Definition string   `json:"definitionId"`
		Cells      [][2]int `json:"cells"`
	} `json:"startingBuildings"`
	ProjectBonuses   []MapBonus `json:"projectCubeBonuses"`
	PlacementBonuses map[string]struct {
		Name    string      `json:"nameZh"`
		Timing  string      `json:"timing"`
		Effects []MapEffect `json:"effects"`
	} `json:"placementBonusDefinitions"`
	PartnerSlots      []MapSlot `json:"partnerZooSlots"`
	UniversitySlots   []MapSlot `json:"universitySlots"`
	PairedDevelopment []struct {
		Ordinal      int         `json:"ordinal"`
		Partners     int         `json:"requiredPartnerZoos"`
		Universities int         `json:"requiredUniversities"`
		Effects      []MapEffect `json:"effects"`
	} `json:"pairedDevelopmentBonuses"`
	WorkerReserve struct {
		Last  []MapEffect `json:"lastReserveWorkerHiredReward"`
		Slots []struct {
			Workers int         `json:"totalWorkersAfterHire"`
			Effects []MapEffect `json:"effects"`
		} `json:"reserveSlots"`
	} `json:"workerReserve"`
	FullCoverage struct {
		Effects []MapEffect `json:"effects"`
	} `json:"fullCoverageReward"`
	Cells []struct {
		Q          int    `json:"q"`
		R          int    `json:"r"`
		Terrain    string `json:"terrain"`
		Restricted bool   `json:"requiresBuildII"`
		Bonus      string `json:"placementBonusId"`
	} `json:"cells"`
	Shapes []struct {
		ID       string   `json:"id"`
		Cells    [][2]int `json:"cells"`
		Capacity int      `json:"printedCapacity"`
	} `json:"fixedBuildingShapes"`
}

func ApplyMap(p *Player, id string) error {
	d, ok := mapDefinition(id)
	if !ok {
		return fmt.Errorf("未知地图 %s", id)
	}
	if len(p.Enclosures) > 0 || len(p.Played) > 0 {
		return fmt.Errorf("只能在开局时设置地图")
	}
	p.MapID = d.ID
	for _, b := range d.StartingBuildings {
		kind := b.Definition
		if strings.HasPrefix(kind, "standard_") {
			kind = "enclosure"
		}
		cells := []Hex{}
		for _, h := range b.Cells {
			cells = append(cells, Hex{h[0], h[1]})
		}
		if !contains([]string{"enclosure", "kiosk", "pavilion", "petting_zoo", "reptile_house", "large_bird_aviary", "small_aquarium", "large_aquarium"}, kind) {
			return fmt.Errorf("地图 %s 的初始建筑 %s 尚未接入", id, kind)
		}
		p.Enclosures = append(p.Enclosures, Enclosure{ID: len(p.Enclosures) + 1, Kind: kind, Cells: cells})
	}
	return nil
}

var mapOnce sync.Once
var mapDefinitions map[string]MapDefinition
var mapBoards map[string][]Cell
var mapBoardIndices map[string]map[Hex]Cell

func MapData() json.RawMessage {
	b, e := content.ReadFile("data/maps.json")
	if e != nil {
		panic(e)
	}
	return b
}
func mapDefinition(id string) (MapDefinition, bool) {
	mapOnce.Do(func() {
		var data []MapDefinition
		if err := json.Unmarshal(MapData(), &data); err != nil {
			panic(err)
		}
		mapDefinitions = map[string]MapDefinition{}
		mapBoards = map[string][]Cell{}
		mapBoardIndices = map[string]map[Hex]Cell{}
		for _, d := range data {
			key := strings.ToUpper(d.ID)
			mapDefinitions[key] = d
			// Geometry and continent labels depend only on the map catalog.
			// Compile them once; boardFor retains a private slice per caller.
			var special MapSpecial
			_ = json.Unmarshal(d.Special, &special)
			areas := map[string]string{}
			for _, area := range special.ContinentAreas {
				for _, cell := range area.Cells {
					areas[cell] = area.Continent
				}
			}
			board := make([]Cell, 0, len(d.Cells))
			for _, c := range d.Cells {
				board = append(board, Cell{Hex: Hex{c.Q, c.R}, Area: areas[fmt.Sprintf("%d,%d", c.Q, c.R)], Terrain: c.Terrain, Restricted: c.Restricted, Bonus: c.Bonus})
			}
			mapBoards[key] = board
			index := make(map[Hex]Cell, len(board))
			for _, cell := range board {
				index[cell.Hex] = cell
			}
			mapBoardIndices[key] = index
		}
	})
	d, ok := mapDefinitions[strings.ToUpper(strings.TrimSpace(id))]
	return d, ok
}
func boardFor(p *Player) []Cell {
	if p.MapID == "" {
		return Board()
	} // Retained only for legacy unit fixtures.
	d, ok := mapDefinition(p.MapID)
	if !ok {
		return nil
	}
	board := mapBoards[strings.ToUpper(d.ID)]
	out := make([]Cell, len(board))
	copy(out, board)
	return out
}

// The index is shared catalog data. Validation only reads it; callers that need
// an editable board still use boardFor's independent slice.
func mapBoardIndex(id string) map[Hex]Cell {
	d, ok := mapDefinition(id)
	if !ok {
		return nil
	}
	return mapBoardIndices[strings.ToUpper(d.ID)]
}

// This is also the frontend shape supply. Placement still validates the final
// cells on the server, so a client cannot substitute a free-form polyhex.
func BuildingShapes() map[string][]Hex {
	result := map[string][]Hex{}
	for size := 1; size <= 5; size++ {
		result[fmt.Sprintf("enclosure:%d", size)] = BuildingShape("enclosure", size)
	}
	for _, kind := range []string{"kiosk", "pavilion", "petting_zoo", "small_aquarium", "large_aquarium", "reptile_house", "large_bird_aviary"} {
		result[kind] = BuildingShape(kind, 0)
	}
	return result
}

func BuildingShape(kind string, size int) []Hex {
	if kind == "enclosure" {
		return Shapes()[size]
	}
	if kind == "small_aquarium" {
		return []Hex{{0, 0}, {1, 0}}
	}
	if kind == "large_aquarium" {
		return []Hex{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {1, 1}}
	}
	if d, ok := mapDefinition("0"); ok {
		for _, shape := range d.Shapes {
			if shape.ID == kind {
				out := []Hex{}
				for _, h := range shape.Cells {
					out = append(out, Hex{h[0], h[1]})
				}
				return out
			}
		}
	}
	return nil
}
