package game

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

func (s *State) takePartner(p *Player, target string, up bool) error {
	return s.takePartnerFrom(p, target, up, false)
}
func (s *State) partnerAvailable(p *Player, target string, up, fromSupply bool) error {
	if !contains(continentTags, target) || !fromSupply && contains(p.Partners, target) {
		return fmt.Errorf("合作动物园选项无效或已拥有")
	}
	limit := 2
	if up {
		limit = 4
	}
	if len(p.Partners) >= limit {
		return fmt.Errorf("更多合作动物园需要协会 II")
	}
	if fromSupply {
		if s.developmentSupplyRemaining("partner", target) == 0 {
			return fmt.Errorf("板外没有此洲合作动物园；协会板图上的板块不可代用")
		}
	} else if !s.developmentBoardAvailable("partner", target) {
		return fmt.Errorf("协会板图上没有此洲合作动物园")
	}
	return nil
}
func (s *State) takePartnerFrom(p *Player, target string, up, fromSupply bool) error {
	if err := s.partnerAvailable(p, target, up, fromSupply); err != nil {
		return err
	}
	beforeIcons, iconErr := s.Icons(p.ID)
	if iconErr != nil {
		return iconErr
	}
	p.Partners = append(p.Partners, target)
	if !fromSupply {
		p.Used["partner:"+target] = 1
	}
	if err := s.queueIconTriggers(p, beforeIcons); err != nil {
		return err
	}
	return s.developmentReward(p, "partner")
}
func (s *State) takeUniversity(p *Player, target string) error {
	return s.takeUniversityFrom(p, target, false)
}
func (s *State) universityAvailable(p *Player, target string, fromSupply bool) error {
	if strings.HasPrefix(target, "animal:") {
		return s.animalUniversityAvailableFrom(p, target, fromSupply)
	}
	if !contains([]string{"hand", "science", "reputation"}, target) || !fromSupply && contains(p.Universities, target) {
		return fmt.Errorf("大学选项无效或已拥有")
	}
	if len(p.Universities) >= 3 {
		return fmt.Errorf("大学槽位已满")
	}
	if fromSupply {
		if s.developmentSupplyRemaining("university", target) == 0 {
			return fmt.Errorf("板外没有此种大学；协会板图上的板块不可代用")
		}
	} else if !s.developmentBoardAvailable("university", target) {
		return fmt.Errorf("协会板图上没有此种大学")
	}
	return nil
}
func (s *State) takeUniversityFrom(p *Player, target string, fromSupply bool) error {
	if strings.HasPrefix(target, "animal:") {
		return s.takeAnimalUniversityFrom(p, target, fromSupply)
	}
	if err := s.universityAvailable(p, target, fromSupply); err != nil {
		return err
	}
	beforeIcons, iconErr := s.Icons(p.ID)
	if iconErr != nil {
		return iconErr
	}
	p.Universities = append(p.Universities, target)
	if !fromSupply {
		p.Used["university:"+target] = 1
	}
	if target == "reputation" {
		if err := s.gain(p, "reputation", 2); err != nil {
			return err
		}
	}
	if target == "hand" {
		if err := s.gain(p, "reputation", 1); err != nil {
			return err
		}
	}
	if err := s.queueIconTriggers(p, beforeIcons); err != nil {
		return err
	}
	return s.developmentReward(p, "university")
}
func (s *State) developmentOptions(p *Player, kind string) []string {
	candidates := continentTags
	if kind == "university" {
		candidates = []string{"hand", "science", "reputation"}
		if s.Ruleset == "marine" {
			for _, tag := range animalUniversityTags {
				candidates = append(candidates, "animal:"+tag)
			}
		}
	}
	out := []string{}
	for _, id := range candidates {
		cp := Clone(s)
		q := &cp.Players[p.ID]
		_, up := action(q, "association")
		var err error
		if kind == "university" {
			err = cp.takeUniversity(q, id)
		} else {
			err = cp.takePartner(q, id, up)
		}
		if err == nil {
			out = append(out, id)
		}
	}
	return out
}
func (s *State) freeBuilding(p *Player, c Command, allowed []string) error {
	if c.Choice == "skip" {
		return nil
	}
	kind := c.Target
	if kind == "" && len(allowed) == 1 {
		kind = allowed[0]
	}
	if !contains(allowed, kind) {
		return fmt.Errorf("请选择本奖励允许的建筑")
	}
	size := len(c.Cells)
	buildingKind := kind
	if strings.HasPrefix(kind, "standard_") {
		n, err := strconv.Atoi(strings.TrimPrefix(kind, "standard_"))
		if err != nil || n != size {
			return fmt.Errorf("免费饲养区的大小不符")
		}
		buildingKind = "enclosure"
	}
	shape := BuildingShape(buildingKind, size)
	if len(shape) == 0 || shapeKey(shape) != shapeKey(c.Cells) {
		return fmt.Errorf("建筑须为原版固定形状")
	}
	if buildingKind == "small_aquarium" || buildingKind == "large_aquarium" {
		if err := s.aquariumConstructionTerrain(p, c.Cells); err != nil {
			return err
		}
	}
	for _, b := range p.Enclosures {
		if b.Kind == buildingKind && buildingKind != "enclosure" && buildingKind != "kiosk" && buildingKind != "pavilion" {
			return fmt.Errorf("同类特殊馆只能建一座")
		}
		if buildingKind == "kiosk" && b.Kind == "kiosk" && hexDistance(c.Cells[0], b.Cells[0]) < 3 {
			return fmt.Errorf("贩售亭之间须间隔至少两格")
		}
	}
	_, up := s.effectiveAction(p, "build")
	if err := ValidateBuild(p, c.Cells, up); err != nil {
		return err
	}
	beforeIcons, err := s.Icons(p.ID)
	if err != nil {
		return err
	}
	e := Enclosure{ID: nextBuildingID(p), Kind: buildingKind, Cells: c.Cells}
	if buildingKind != "enclosure" {
		e.Spaces = map[string]int{}
	}
	p.Enclosures = append(p.Enclosures, e)
	if err := s.queueIconTriggers(p, beforeIcons); err != nil {
		return err
	}
	if buildingKind == "pavilion" {
		s.gain(p, "appeal", 1)
	}
	if err := s.queueBuildingTriggers(p, buildingKind); err != nil {
		return err
	}
	if err := s.placementRewards(p, c.Cells); err != nil {
		return err
	}
	if contains([]string{"reptile_house", "large_bird_aviary", "small_aquarium", "large_aquarium"}, buildingKind) {
		s.queueNewSpecialEnclosure(p, e)
	}
	return nil
}
func (s *State) revealSponsor(p *Player) error {
	n := len(s.Deck) + len(s.Discard)
	rejected := []string{}
	for i := 0; i < n; i++ {
		id := s.draw()
		if id == "" {
			break
		}
		d, err := s.definition(id)
		if err != nil {
			return err
		}
		if d.Kind == "sponsor" {
			p.Hand = append(p.Hand, id)
			s.Discard = append(s.Discard, rejected...)
			s.log(p.Name + " 从 H 格效果揭到一张赞助商，加入手牌")
			return nil
		}
		rejected = append(rejected, id)
	}
	s.Discard = append(s.Discard, rejected...)
	return nil
}
func (s *State) executeMapEffect(e RuntimeEffect) (bool, error) {
	r := s.Resolution
	p := &s.Players[r.Player]
	switch e.Op {
	case "place_multiplier":
		s.input("attachMultiplier", e.Source, max(1, e.Amount), ActionKinds)
	case "rescue_digging":
		if specialFor(p).ID != "rescue_station" {
			return true, fmt.Errorf("本奖励必须来自救助站地图")
		}
		s.input("rescueDigging", e.Source, 1, nil)
	case "continent_marker":
		return true, s.offerContinentReward(p, e.Tag)
	case "map_wave":
		return true, s.singleWave()
	case "region_income":
		for _, region := range specialFor(p).Regions {
			if region.ID == e.Tag && allCovered(p, region.Cells) {
				return true, s.queueMapEffects(e.Source, region.Income)
			}
		}
	case "sawing":
		eligible := false
		for _, b := range p.Enclosures {
			if b.Kind == "enclosure" && b.Animal == "" {
				eligible = true
			}
		}
		if eligible {
			s.input("sawing", e.Source, 1, nil)
		}
	case "store_card":
		if len(p.Stored) < 3 && len(p.Hand) > 0 {
			s.input("storeCard", e.Source, 1, nil)
		}
	case "return_worker":
		s.offerReturnWorker(p)
	case "unlock_discard_boost":
		if specialFor(p).ID != "tournament_discard_boost" {
			return true, fmt.Errorf("弃牌增强不属于当前地图")
		}
		p.DiscardBoostUnlocked = true
	case "extra_action", "determination":
		choices := []string{}
		if e.Op == "extra_action" {
			choices = append(choices, "skip")
		}
		s.input("extraAction", e.Source, 1, choices)
	case "university_search":
		s.input("universitySearch", e.Source, 1, []string{e.Tag})
	case "upgrade_action":
		s.offerUpgrade(p, e.Source+"：升级行动卡")
	case "free_build":
		s.input("freeBuilding", e.Source, 1, []string{e.Tag})
	case "free_build_choice":
		ids := []string{}
		for _, ch := range e.Children {
			ids = append(ids, ch.Tag)
		}
		s.input("freeBuilding", e.Source, 1, ids)
	case "gain_partner", "gain_university":
		kind := "partner"
		if e.Op == "gain_university" {
			kind = "university"
		}
		ids := s.developmentOptions(p, kind)
		if len(ids) > 0 {
			s.input("free_"+kind, e.Source, 1, ids)
		}
	case "pouch":
		s.input("mapPouch", e.Source, e.Amount, []string{e.Resource})
	case "reveal_sponsor":
		return true, s.revealSponsor(p)
	default:
		return false, nil
	}
	return true, nil
}
func (s *State) mapInput(c Command, in *EffectInput) (bool, error) {
	if in.Kind == "universitySearch" {
		if c.Choice == "skip" {
			return true, nil
		}
		if c.Choice != "search" || len(c.Cards) > 0 || len(c.Slots) > 0 {
			return true, fmt.Errorf("大学搜牌只能选择牌库检索或跳过，不能直接取展示区卡牌或指定牌号")
		}
		return true, s.universitySearch(in.Cards[0])
	}
	p := &s.Players[s.Resolution.Player]
	switch in.Kind {
	case "rescueDigging":
		return true, s.rescueDigging(p, c, in)
	case "rescueAnimal":
		if c.Choice == "skip" {
			return true, nil
		}
		if len(in.Cards) != 1 || c.Choice != in.Cards[0] {
			return true, fmt.Errorf("只能救护本次刨挖弃掉的动物")
		}
		return true, s.rescueAnimal(p, c.Choice)
	case "continentReward":
		return true, s.chooseContinentReward(p, c, in)
	case "sawing":
		if c.Choice == "skip" {
			return true, nil
		}
		if len(c.Enclosures) != 1 {
			return true, fmt.Errorf("请选择一个空标准饲养区")
		}
		for i, b := range p.Enclosures {
			if b.ID != c.Enclosures[0] {
				continue
			}
			if b.Kind != "enclosure" || b.Animal != "" {
				return true, fmt.Errorf("只能锯除空标准饲养区，不能移除特殊馆或已占用饲养区")
			}
			refund := 2 * effectiveEnclosureSize(p, b)
			p.Enclosures = append(p.Enclosures[:i], p.Enclosures[i+1:]...)
			if err := s.gain(p, "money", refund); err != nil {
				return true, err
			}
			s.log(fmt.Sprintf("%s 锯除 %d 格空饲养区，获得 %d 钱币；原覆盖格重新露出", p.Name, len(b.Cells), refund))
			return true, nil
		}
		return true, fmt.Errorf("饲养区不存在")
	case "storeCard":
		if c.Choice == "skip" {
			return true, nil
		}
		if specialFor(p).ID != "caves_storage" || len(p.Stored) >= 3 {
			return true, fmt.Errorf("没有空储藏槽")
		}
		if err := selectedCards(c.Cards, p.Hand, 1, true); err != nil {
			return true, err
		}
		p.Hand = remove(p.Hand, c.Cards[0])
		p.Stored = append(p.Stored, c.Cards[0])
		s.log(p.Name + " 将 1 张手牌放入洞穴；存入时不领取钱币")
		return true, nil
	case "extraAction":
		if c.Choice == "skip" {
			if !contains(in.Cards, "skip") {
				return true, fmt.Errorf("本效果须执行一次额外行动，也可选择取 X")
			}
			return true, nil
		}
		for _, v := range in.Cards {
			if strings.HasPrefix(v, "only:") && (c.Action != strings.TrimPrefix(v, "only:") || c.Mode == "x") {
				return true, fmt.Errorf("只能执行指定的 %s 行动，不能改为取 X", trainingLabel(strings.TrimPrefix(v, "only:")))
			}
		}
		s.ResolutionStack = append(s.ResolutionStack, s.Resolution)
		return true, s.startAction(c)
	case "harborAfter":
		if c.Choice == "skip" || c.Choice == "finish" {
			return true, nil
		}
		return true, s.useHarbor(p, c.Cards)
	case "freeBuilding":
		return true, s.freeBuilding(p, c, in.Cards)
	case "free_partner", "free_university":
		if !contains(in.Cards, c.Choice) {
			return true, fmt.Errorf("请选择可用的协会板图块")
		}
		if in.Kind == "free_partner" {
			_, up := s.effectiveAction(p, "association")
			return true, s.takePartner(p, c.Choice, up)
		}
		return true, s.takeUniversity(p, c.Choice)
	case "mapPouch":
		if err := selectedCards(c.Cards, p.Hand, in.Count, false); err != nil {
			return true, err
		}
		value, err := strconv.Atoi(in.Cards[0])
		if err != nil {
			return true, err
		}
		for _, id := range c.Cards {
			p.Hand = remove(p.Hand, id)
			p.Pouch = append(p.Pouch, id)
		}
		s.gain(p, "appeal", value*len(c.Cards))
		return true, nil
	default:
		return false, nil
	}
}

func (s *State) harborAvailable(p *Player) bool {
	x := specialFor(p)
	return x.ID == "commercial_harbor" && !s.InBreak && !p.HarborUsed && allCovered(p, x.Activation) && len(p.Hand) > 0
}
func (s *State) useHarbor(p *Player, cards []string) error {
	if !s.harborAvailable(p) {
		return fmt.Errorf("商业港口未开启、本回合已使用，或没有可弃手牌")
	}
	if err := selectedCards(cards, p.Hand, 1, true); err != nil {
		return err
	}
	p.Hand = remove(p.Hand, cards[0])
	s.Discard = append(s.Discard, cards[0])
	p.HarborUsed = true
	s.gain(p, "money", 3)
	s.log(p.Name + " 使用商业港口弃置1张手牌，钱币+3")
	return nil
}

func towerReward(p *Player, c Command) bool {
	x := specialFor(p)
	if x.ID != "observation_tower" || len(c.Enclosures) != 1 {
		return false
	}
	i := slices.IndexFunc(p.Enclosures, func(b Enclosure) bool { return b.ID == c.Enclosures[0] && b.Kind == "enclosure" && b.Animal == "" })
	if i < 0 {
		return false
	}
	for _, h := range p.Enclosures[i].Cells {
		if adjacent(h, Hex{x.Cell[0], x.Cell[1]}) {
			return true
		}
	}
	return false
}
