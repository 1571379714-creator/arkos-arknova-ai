package game

import (
	"fmt"
	"slices"
	"sort"
)

func enclosureLoad(e Enclosure) int {
	n := 0
	for _, v := range e.Spaces {
		n += v
	}
	return n
}
func specialFamily(kind string) string {
	if contains([]string{"small_aquarium", "large_aquarium", "tunnel"}, kind) {
		return "aquarium"
	}
	return kind
}

// BGA developer rulings #170947 and #243689 treat the small aquarium,
// large aquarium and tunnel as one family: only its first construction opens
// migration. Publisher rules p3 retain a separate optional reference profile.
func (s *State) queueNewSpecialEnclosure(p *Player, building Enclosure) {
	family := specialFamily(building.Kind)
	prior := p.BuiltSpecialFamilies[family]
	for _, old := range p.Enclosures {
		if old.ID != building.ID && specialFamily(old.Kind) == family {
			prior = true
		}
	}
	if p.BuiltSpecialFamilies == nil {
		p.BuiltSpecialFamilies = map[string]bool{}
	}
	p.BuiltSpecialFamilies[family] = true
	if family == "aquarium" && s.Options.RulesProfile != "publisher" && prior {
		s.log(p.Name + " 按BGA规则建成后续水族馆：大小馆与隧道共同计算首次，本次不开放迁移")
		return
	}
	s.Resolution.MigrationDestination = building.ID
}
func removeCapacity(e *Enclosure, n int) {
	keys := []string{}
	for k := range e.Spaces {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		take := min(n, e.Spaces[k])
		e.Spaces[k] -= take
		n -= take
		if e.Spaces[k] == 0 {
			delete(e.Spaces, k)
		}
		if n == 0 {
			return
		}
	}
}

// Special-enclosure counters are interchangeable. Their optional source-card
// keys are accounting labels, never animal ownership. This is also the source
// selection used by migration, as required by Marine Worlds rules p3.
func (s *State) freeAnimalSpace(p *Player, d Definition, ordinary int, selection map[int]int, exclude int) error {
	type family struct {
		kind    string
		need    int
		indices []int
	}
	available := []family{}
	for _, sp := range d.Animal.Special {
		f := family{kind: sp.Type, need: sp.Capacity}
		total := 0
		for i, b := range p.Enclosures {
			if b.ID == exclude || specialFamily(b.Kind) != sp.Type {
				continue
			}
			if !animalTerrainSatisfied(p, b.Cells, d.Animal) {
				continue
			}
			if enclosureLoad(b) > 0 || sp.Capacity == 0 {
				f.indices = append(f.indices, i)
				total += enclosureLoad(b)
			}
		}
		if len(f.indices) > 0 && total >= f.need {
			available = append(available, f)
		}
	}
	if len(available) > 0 {
		if ordinary != 0 {
			return fmt.Errorf("存在足够的合格特殊馆容量标记，必须优先移除，不能翻标准饲养区")
		}
		if len(selection) == 0 {
			if len(available) > 1 {
				return fmt.Errorf("多类特殊馆均可释放，请明确选择来源容量")
			}
			f := available[0]
			if f.need == 0 {
				return nil
			}
			if len(f.indices) > 1 {
				return fmt.Errorf("多个水族馆可释放容量，请指定各馆移除的标记数")
			}
			removeCapacity(&p.Enclosures[f.indices[0]], f.need)
			return nil
		}
		for _, f := range available {
			total := 0
			valid := true
			for id, n := range selection {
				ix := slices.IndexFunc(p.Enclosures, func(b Enclosure) bool { return b.ID == id })
				if n <= 0 || ix < 0 || !contains(f.indices, ix) || enclosureLoad(p.Enclosures[ix]) < n {
					valid = false
					break
				}
				total += n
			}
			if valid && total == f.need {
				for id, n := range selection {
					ix := slices.IndexFunc(p.Enclosures, func(b Enclosure) bool { return b.ID == id })
					removeCapacity(&p.Enclosures[ix], n)
				}
				return nil
			}
		}
		return fmt.Errorf("所选来源特殊馆不符合容量、类别或邻接要求")
	}
	if len(selection) > 0 {
		return fmt.Errorf("没有足额的合格特殊馆容量，须按标准饲养区规则释放")
	}
	best := -1
	candidates := []int{}
	for _, strict := range []bool{true, false} {
		for i, b := range p.Enclosures {
			if b.Kind != "enclosure" || b.Animal == "" || effectiveEnclosureSize(p, b) < d.Animal.Size {
				continue
			}
			if strict && !animalTerrainSatisfied(p, b.Cells, d.Animal) {
				continue
			}
			size := effectiveEnclosureSize(p, b)
			if best < 0 || size < best {
				best = size
				candidates = []int{i}
			} else if size == best {
				candidates = append(candidates, i)
			}
		}
		if best >= 0 {
			break
		}
	}
	if len(candidates) == 0 {
		if ordinary != 0 {
			return fmt.Errorf("没有符合要求的已占用标准饲养区")
		}
		return nil
	}
	chosen := candidates[0]
	if len(candidates) > 1 && ordinary == 0 {
		return fmt.Errorf("有多个最小合格饲养区，请选择要翻空的饲养区")
	}
	if ordinary != 0 {
		chosen = -1
		for _, i := range candidates {
			if p.Enclosures[i].ID == ordinary {
				chosen = i
			}
		}
		if chosen < 0 {
			return fmt.Errorf("所选饲养区不是本次可释放的最小合格饲养区")
		}
	}
	p.Enclosures[chosen].Animal = ""
	return nil
}

func (s *State) migrateAnimal(c Command) error {
	r := s.Resolution
	p := &s.Players[r.Player]
	if c.Choice == "finish" || c.Choice == "skip" {
		r.MigrationDestination = 0
		r.Migrated = nil
		return nil
	}
	if len(c.Cards) != 1 || !contains(p.Played, c.Cards[0]) {
		return fmt.Errorf("请选择园内的一只可迁移动物")
	}
	id := c.Cards[0]
	if contains(p.Rescued, id) {
		return fmt.Errorf("救护槽中的动物不能迁入饲养区")
	}
	if contains(r.Migrated, id) {
		return fmt.Errorf("本次新馆建成时每只动物至多迁移一次")
	}
	d, err := s.definition(id)
	if err != nil {
		return err
	}
	if d.Kind != "animal" {
		return fmt.Errorf("只有动物能迁入特殊馆")
	}
	destination := slices.IndexFunc(p.Enclosures, func(b Enclosure) bool { return b.ID == r.MigrationDestination })
	if destination < 0 {
		return fmt.Errorf("新馆不存在")
	}
	b := p.Enclosures[destination]
	capacity := -1
	for _, sp := range d.Animal.Special {
		if sp.Type == specialFamily(b.Kind) {
			capacity = sp.Capacity
		}
	}
	if capacity < 0 {
		return fmt.Errorf("这只动物不能安置在新馆")
	}
	allocation := c.Allocation
	if len(allocation) == 0 {
		allocation = map[int]int{b.ID: capacity}
	}
	if _, ok := allocation[b.ID]; !ok {
		return fmt.Errorf("迁入容量必须包含刚建成的新馆")
	}
	ordinary := 0
	if len(c.Enclosures) > 1 {
		return fmt.Errorf("一次只能翻空一个标准饲养区")
	}
	if len(c.Enclosures) == 1 {
		ordinary = c.Enclosures[0]
	}
	occupiedBefore := map[int]bool{}
	for _, old := range p.Enclosures {
		if old.Kind == "enclosure" && old.Animal != "" {
			occupiedBefore[old.ID] = true
		}
	}
	if err = s.freeAnimalSpace(p, d, ordinary, c.SourceAllocation, b.ID); err != nil {
		return err
	}
	if err = s.accommodate(p, d, Command{Allocation: allocation}); err != nil {
		return err
	}
	for _, old := range p.Enclosures {
		if occupiedBefore[old.ID] && old.Animal == "" {
			if err = s.queueContinentTriggers(p, d, Command{Allocation: allocation}); err != nil {
				return err
			}
			break
		}
	}
	r.Migrated = append(r.Migrated, id)
	s.log(fmt.Sprintf("%s 迁移 %s 至新建%s；不重新触发入场奖励", p.Name, d.Name, trainingLabel(b.Kind)))
	return nil
}
