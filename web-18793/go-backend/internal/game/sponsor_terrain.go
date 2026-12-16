package game

// A newly placed building covers all of its own printed terrain. Check its
// construction adjacency against the terrain that will remain outside it.
func outsideTerrainNeighborCount(p *Player, cells []Hex, terrain string) int {
	seen := map[Hex]bool{}
	for _, h := range cells {
		for _, c := range boardReadOnly(p) {
			if !contains(cells, c.Hex) && liveTerrain(p, c) == terrain && adjacent(h, c.Hex) {
				seen[c.Hex] = true
			}
		}
	}
	return len(seen)
}

// Covering printed terrain permanently changes adjacency while the building
// remains there, even if Researcher later leaves. Tunnel is the printed exception.
func liveTerrain(p *Player, c Cell) string {
	for _, b := range p.Enclosures {
		if contains(b.Cells, c.Hex) {
			if b.Kind == "tunnel" && c.Terrain == "water" {
				return "water"
			}
			return "land"
		}
	}
	return c.Terrain
}

func animalTerrainSatisfied(p *Player, cells []Hex, a AnimalFacts) bool {
	return contains(p.Played, "219") || terrainNeighborCount(p, cells, "water") >= a.Water && terrainNeighborCount(p, cells, "rock") >= a.Rock
}
