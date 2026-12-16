package game

import "fmt"

func (s *State) beginBuild(p *Player, c Command, power int, up bool) error {
	if len(c.Buildings) > 1 {
		return fmt.Errorf("建造须逐栋结算覆盖奖励，然后选择下一栋")
	}
	_, _, variant := s.startingActionCard(p, "build")
	budget := power
	if variant == 3 {
		budget++
	}
	s.Resolution = s.inheritStartingBorrow(&Resolution{Player: p.ID, Action: "build", Power: power, Upgraded: up, Variant: variant, Remaining: budget, Phase: "main"})
	if len(c.Buildings) == 1 || len(c.Cells) > 0 {
		if err := s.buildStep(c); err != nil {
			return err
		}
	}
	return s.resumeResolution()
}

func nextBuildingID(p *Player) int {
	n := 0
	for _, b := range p.Enclosures {
		n = max(n, b.ID)
	}
	return n + 1
}

func (s *State) buildStep(c Command) error {
	r := s.Resolution
	p := &s.Players[r.Player]
	if c.Choice == "extraBuilding" {
		return s.buildMarineExtra(c)
	}
	if len(c.Buildings) > 1 {
		return fmt.Errorf("一次提交一栋建筑")
	}
	b := Building{Kind: "enclosure", Cells: c.Cells}
	if len(c.Buildings) == 1 {
		b = c.Buildings[0]
	}
	key, price, terrain, err := ordinaryBuildingTerms(p, r, b)
	if err != nil {
		return err
	}
	if err := s.placePaidBuildingWithPrice(p, b, r.Upgraded, price, r.Variant == 4); err != nil {
		return err
	}
	s.recordMarineBuildTerrain(r, terrain)
	r.Tasks = append(r.Tasks, key)
	r.Played++
	r.Remaining -= len(b.Cells)
	return nil
}

// Shared read-only checks for the reducer and available-building projection.
func ordinaryBuildingTerms(p *Player, r *Resolution, b Building) (key string, price, terrain int, err error) {
	key, err = ordinaryBuildingAllowance(r, b)
	if err != nil {
		return
	}
	price, terrain, err = marineBuildTerrainPrice(p, r, b.Cells)
	return
}

func ordinaryBuildingAllowance(r *Resolution, b Building) (key string, err error) {
	if r.Played > 0 && !r.Upgraded {
		return "", fmt.Errorf("建造I本次只能建造一栋")
	}
	n := len(b.Cells)
	key = fmt.Sprintf("%s:%d", b.Kind, n)
	duplicatesAllowed := r.Variant == 3 && r.Upgraded && b.Kind == "enclosure"
	if n == 0 || n > r.Remaining || contains(r.Tasks, key) && !duplicatesAllowed {
		return "", fmt.Errorf("剩余强度不足，或同次重复建筑种类／大小")
	}
	return
}

// Explicit provisional combination policy: 219 supplies its own unrestricted
// terrain permission without Build 4 I's surcharge. Build 4 II grants at most
// one terrain reward per execution, including an Engineer copy. This is not a
// claim that the publisher/BGA has ruled on these combinations.
func marineBuildTerrainPrice(p *Player, r *Resolution, cells []Hex) (price, credited int, err error) {
	price = 2 * len(cells)
	if r.Variant != 4 {
		return price, 0, nil
	}
	terrain := buildingTerrainCount(p, cells)
	if contains(p.Played, "219") {
		if r.Upgraded {
			credited = min(terrain, max(0, 1-r.TerrainCovered))
		}
		return price, credited, nil
	}
	if terrain+r.TerrainCovered > 1 {
		return 0, 0, fmt.Errorf("建造4整个本次执行（含工程师复制）最多覆盖1格水域或岩石")
	}
	if !r.Upgraded {
		price += 2 * terrain
	}
	return price, terrain, nil
}

func (s *State) recordMarineBuildTerrain(r *Resolution, credited int) {
	r.TerrainCovered += credited
	if credited == 0 || !r.Upgraded {
		return
	}
	e := r.effect("build_4", "gain", 2, "")
	e.Resource = "money"
	if len(r.Groups) > 0 {
		r.Groups[0] = append(r.Groups[0], e)
	} else {
		r.Groups = [][]RuntimeEffect{{e}}
	}
}

func (r *Resolution) extraBuildingAvailable() bool {
	return r.Action == "build" && (r.Variant == 1 || r.Variant == 2) && !r.ExtraBuildingDone && !r.Closed
}

func (s *State) buildMarineExtra(c Command) error {
	r := s.Resolution
	kind, price, err := marineExtraBuildingTerms(r)
	if err != nil {
		return err
	}
	p := &s.Players[r.Player]
	if len(c.Buildings) != 1 || c.Buildings[0].Kind != kind || len(c.Buildings[0].Cells) != 1 {
		return fmt.Errorf("本行动只能额外建造一座%s", trainingLabel(kind))
	}
	if err := s.placePaidBuildingWithPrice(p, c.Buildings[0], r.Upgraded, price, false); err != nil {
		return err
	}
	r.ExtraBuildingDone = true
	// Do not consume strength, the ordinary I-face count, or the normal type
	// slot: the same type can still be built through the ordinary action.
	s.log(fmt.Sprintf("%s 完成建造%d的额外%s；不占常规强度和建筑种类额度", p.Name, r.Variant, trainingLabel(kind)))
	return nil
}

func marineExtraBuildingTerms(r *Resolution) (kind string, price int, err error) {
	if !r.extraBuildingAvailable() || r.Phase != "main" {
		return "", 0, fmt.Errorf("本次没有可用的海洋额外亭子")
	}
	kind = "pavilion"
	if r.Variant == 2 {
		kind = "kiosk"
	}
	price = 3
	if r.Upgraded {
		price = 2
	}
	return
}

// Both the ordinary action and Engineer use identical payment, placement and
// reward rules. Only the ordinary action consumes strength and a type slot.
func (s *State) placePaidBuilding(p *Player, b Building, up bool) error {
	return s.placePaidBuildingWithPrice(p, b, up, 2*len(b.Cells), false)
}

func buildingTerrainCount(p *Player, cells []Hex) int {
	n := 0
	for _, c := range boardReadOnly(p) {
		if contains(cells, c.Hex) && (c.Terrain == "water" || c.Terrain == "rock") {
			n++
		}
	}
	return n
}

func (s *State) validatePaidBuildingWithPrice(p *Player, b Building, up bool, price int, terrainAllowed bool) error {
	n := len(b.Cells)
	if b.Kind == "small_aquarium" || b.Kind == "large_aquarium" {
		if err := s.aquariumConstructionTerrain(p, b.Cells); err != nil {
			return err
		}
	}
	if (b.Kind == "reptile_house" || b.Kind == "large_bird_aviary") && !up {
		return fmt.Errorf("爬行馆和鸟禽馆须使用建造II")
	}
	shape := BuildingShape(b.Kind, n)
	if len(shape) == 0 || shapeKey(shape) != shapeKey(b.Cells) {
		return fmt.Errorf("建筑不是对应的固定形状，可旋转和翻面")
	}
	if b.Kind != "enclosure" && b.Kind != "kiosk" && b.Kind != "pavilion" {
		for _, e := range p.Enclosures {
			if e.Kind == b.Kind {
				return fmt.Errorf("同类特殊饲养区至多一栋")
			}
		}
	}
	if b.Kind == "kiosk" {
		for _, e := range p.Enclosures {
			if e.Kind == "kiosk" && hexDistance(e.Cells[0], b.Cells[0]) < 3 {
				return fmt.Errorf("两个贩售亭之间至少间隔两格")
			}
		}
	}
	_, currentBuildII := s.effectiveAction(p, "build")
	if err := validateBuildTerrain(p, b.Cells, currentBuildII, false, terrainAllowed || contains(p.Played, "219")); err != nil {
		return err
	}
	if p.Money < price {
		return fmt.Errorf("本栋建筑需先支付%d钱币，不能提前使用它的覆盖奖励", price)
	}
	return nil
}

func (s *State) placePaidBuildingWithPrice(p *Player, b Building, up bool, price int, terrainAllowed bool) error {
	if err := s.validatePaidBuildingWithPrice(p, b, up, price, terrainAllowed); err != nil {
		return err
	}
	p.Money -= price
	beforeIcons, err := s.Icons(p.ID)
	if err != nil {
		return err
	}
	building := Enclosure{ID: nextBuildingID(p), Kind: b.Kind, Cells: b.Cells}
	if b.Kind != "enclosure" {
		building.Spaces = map[string]int{}
	}
	p.Enclosures = append(p.Enclosures, building)
	if err := s.queueIconTriggers(p, beforeIcons); err != nil {
		return err
	}
	if b.Kind == "pavilion" {
		s.gain(p, "appeal", 1)
	}
	if err := s.queueBuildingTriggers(p, b.Kind); err != nil {
		return err
	}
	if err := s.placementRewards(p, b.Cells); err != nil {
		return err
	}
	if b.Kind == "reptile_house" || b.Kind == "large_bird_aviary" || b.Kind == "small_aquarium" || b.Kind == "large_aquarium" {
		// The destination is fixed at construction; the choice is made after
		// placement rewards and before proceeding to another building.
		s.queueNewSpecialEnclosure(p, building)
	}
	s.log(fmt.Sprintf("%s 建造%s%d格，支付%d；先领取覆盖奖励", p.Name, trainingLabel(b.Kind), len(b.Cells), price))
	return nil
}
