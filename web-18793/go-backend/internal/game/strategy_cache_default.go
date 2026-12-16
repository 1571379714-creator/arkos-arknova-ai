//go:build !fastclone

package game

func boardReadOnly(p *Player) []Cell { return boardFor(p) }
func strategyPlacements(p *Player, shape []Hex, up bool, limit int) [][]Hex {
	return strategyPlacementsUncached(p, shape, up, limit)
}
func resetPlacementCache() {}
