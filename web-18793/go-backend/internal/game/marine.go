package game

import "fmt"

// WaveBatch describes one complete refill, then one wave discard. The official
// Marine Worlds rules p.4 and p.5 example 3 require batch semantics: never
// interrupt a batch as soon as its first wave appears.
type WaveBatch struct {
	Added     []string `json:"added"`
	Discarded []string `json:"discarded"`
}
type WaveResolution struct {
	Display []string    `json:"display"`
	Batches []WaveBatch `json:"batches"`
}

// ResolveWaves is a subsystem, not a complete expansion action implementation.
// The caller supplies transactional draw/discard functions so deck recycling
// sees each discarded batch. On error it must roll back all of those changes.
func ResolveWaves(display []string, draw func() (string, bool), discard func([]string), isWave func(string) bool, opening bool) (WaveResolution, error) {
	r := WaveResolution{Display: []string{}, Batches: []WaveBatch{}}
	for _, id := range display {
		if id != "" {
			r.Display = append(r.Display, id)
		}
	}
	if len(r.Display) > 6 {
		return r, fmt.Errorf("展示区不能超过 6 张")
	}
	for batchCount := 0; batchCount < 10000; batchCount++ {
		batch := WaveBatch{Added: []string{}, Discarded: []string{}}
		waves := 0
		for len(r.Display) < 6 {
			id, ok := draw()
			if !ok {
				break
			}
			if id == "" {
				return r, fmt.Errorf("抽牌源返回空牌号")
			}
			r.Display = append(r.Display, id)
			batch.Added = append(batch.Added, id)
			if !opening && isWave(id) {
				waves++
			}
		}
		if waves > 0 {
			if waves > len(r.Display) {
				return r, fmt.Errorf("冲浪数量超过牌列")
			}
			batch.Discarded = append(batch.Discarded, r.Display[:waves]...)
			r.Display = append([]string{}, r.Display[waves:]...)
			discard(batch.Discarded)
		}
		if len(batch.Added) > 0 || len(batch.Discarded) > 0 {
			r.Batches = append(r.Batches, batch)
		}
		if waves == 0 {
			return r, nil
		}
	}
	return r, fmt.Errorf("补牌未能收敛，请保留原状态以检查牌库；不能跳过冲浪")
}

type Aquarium struct {
	ID             string `json:"id"`
	Kind           string `json:"kind"`
	Capacity       int    `json:"capacity"`
	Used           int    `json:"used"`
	WaterNeighbors int    `json:"waterNeighbors"`
	RockNeighbors  int    `json:"rockNeighbors"`
}
type AquariumAnimal struct {
	Capacity int
	Water    int
	Rock     int
}

// AquariumAllocation validates the animal's capacity, not its printed ordinary
// enclosure size. A legal split may use both aquariums; each used aquarium must
// independently meet this animal's terrain requirements (official p.3).
func AquariumAllocation(animal AquariumAnimal, tanks []Aquarium, allocation map[string]int) error {
	if animal.Capacity < 0 {
		return fmt.Errorf("该动物没有水族箱安置容量")
	}
	byID := map[string]Aquarium{}
	kinds := map[string]bool{}
	for _, a := range tanks {
		if a.ID == "" || a.Capacity != 2 && a.Capacity != 5 || a.Used < 0 || a.Used > a.Capacity {
			return fmt.Errorf("水族箱状态无效")
		}
		if _, ok := byID[a.ID]; ok {
			return fmt.Errorf("重复水族箱")
		}
		kind := a.Kind
		if kind == "" {
			if a.Capacity == 2 {
				kind = "small"
			} else {
				kind = "large"
			}
		}
		if kind != "small" && kind != "large" && kind != "tunnel" || kinds[kind] {
			return fmt.Errorf("同种水族馆只能有一个")
		}
		if kind == "large" && a.Capacity != 5 || kind != "large" && a.Capacity != 2 {
			return fmt.Errorf("水族馆容量与种类不符")
		}
		kinds[kind] = true
		byID[a.ID] = a
	}
	// 532 and 547 require an existing qualifying aquarium but place zero tokens.
	// A chosen witness preserves the terrain check even when all tanks are full.
	if animal.Capacity == 0 {
		if len(allocation) != 1 {
			return fmt.Errorf("零容量动物仍须选择一个合格水族馆")
		}
		for id, n := range allocation {
			a, ok := byID[id]
			if !ok || n != 0 || a.WaterNeighbors < animal.Water || a.RockNeighbors < animal.Rock {
				return fmt.Errorf("零容量动物的水族馆或地形条件不满足")
			}
		}
		return nil
	}
	sum := 0
	for id, n := range allocation {
		a, ok := byID[id]
		if !ok || n < 1 {
			return fmt.Errorf("无效的水族箱容量分配")
		}
		if n > a.Capacity-a.Used {
			return fmt.Errorf("水族箱剩余容量不足")
		}
		if a.WaterNeighbors < animal.Water || a.RockNeighbors < animal.Rock {
			return fmt.Errorf("每个使用的水族箱都必须满足该动物的水岩邻接要求")
		}
		sum += n
	}
	if sum != animal.Capacity {
		return fmt.Errorf("必须完整分配所需容量 %d，实际分配 %d", animal.Capacity, sum)
	}
	if len(allocation) > 3 {
		return fmt.Errorf("水族馆数量无效")
	}
	return nil
}
