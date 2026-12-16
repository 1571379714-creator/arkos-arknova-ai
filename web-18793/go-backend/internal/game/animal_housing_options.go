package game

// Exhaustive finite capacity assignments; the admission reducer validates them.
func animalHousingAllocations(p *Player, d Definition, existing bool, exclude int) []map[int]int {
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
