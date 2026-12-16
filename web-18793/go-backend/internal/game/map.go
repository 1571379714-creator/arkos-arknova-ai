package game

import "fmt"

// Training Grove is an original, explicitly labelled layout, not a traced retail board.
func Board() []Cell {
	var out []Cell
	terrain := map[Hex]string{{2, 1}: "water", {3, 1}: "water", {2, 2}: "water", {5, 3}: "rock", {5, 4}: "rock"}
	bonuses := map[Hex]string{{1, 0}: "money", {4, 0}: "x", {0, 3}: "reputation", {3, 3}: "card", {6, 5}: "conservation", {1, 5}: "money"}
	for r := 0; r < 6; r++ {
		for q := 0; q < 7; q++ {
			t := terrain[Hex{q, r}]
			if t == "" {
				t = "land"
			}
			out = append(out, Cell{Hex: Hex{q, r}, Terrain: t, Bonus: bonuses[Hex{q, r}], Restricted: q == 6 && r < 3})
		}
	}
	return out
}

var directions = []Hex{{1, 0}, {0, 1}, {-1, 1}, {-1, 0}, {0, -1}, {1, -1}}

func hexDistance(a, b Hex) int {
	abs := func(x int) int {
		if x < 0 {
			return -x
		}
		return x
	}
	dq, dr := a.Q-b.Q, a.R-b.R
	return (abs(dq) + abs(dr) + abs(dq+dr)) / 2
}

func adjacent(a, b Hex) bool {
	for _, d := range directions {
		if a.Q+d.Q == b.Q && a.R+d.R == b.R {
			return true
		}
	}
	return false
}
func neighbors(cells []Hex, terrain string) bool {
	for _, c := range cells {
		for _, b := range Board() {
			if b.Terrain == terrain && adjacent(c, b.Hex) {
				return true
			}
		}
	}
	return false
}
func neighborCount(cells []Hex, terrain string) int {
	seen := map[Hex]bool{}
	for _, c := range cells {
		for _, b := range Board() {
			if b.Terrain == terrain && adjacent(c, b.Hex) {
				seen[b.Hex] = true
			}
		}
	}
	return len(seen)
}
func connected(cells []Hex) bool {
	if len(cells) == 0 {
		return false
	}
	seen := map[Hex]bool{cells[0]: true}
	for {
		n := len(seen)
		for _, c := range cells {
			for d := range seen {
				if adjacent(c, d) {
					seen[c] = true
				}
			}
		}
		if len(seen) == n {
			break
		}
	}
	return len(seen) == len(cells)
}
func ValidateBuild(p *Player, cells []Hex, upgraded bool) error {
	return validateBuildConnection(p, cells, upgraded, false)
}
func validateBuildConnection(p *Player, cells []Hex, upgraded, disconnected bool) error {
	return validateBuildTerrain(p, cells, upgraded, disconnected, contains(p.Played, "219"))
}
func validateBuildTerrain(p *Player, cells []Hex, upgraded, disconnected, terrainAllowed bool) error {
	return newBuildValidation(p).validate(cells, upgraded, disconnected, terrainAllowed)
}

// The board index is read-only catalog data; occupied is a local snapshot and
// must be rebuilt for each current player, including after building/removal.
type buildValidation struct {
	board    map[Hex]Cell
	occupied map[Hex]bool
}

func newBuildValidation(p *Player) buildValidation {
	if p.MapID == "" {
		return buildValidationForBoard(p, Board())
	}
	return buildValidation{board: mapBoardIndex(p.MapID), occupied: occupiedHexes(p)}
}

func buildValidationForBoard(p *Player, squares []Cell) buildValidation {
	board := make(map[Hex]Cell, len(squares))
	for _, c := range squares {
		board[c.Hex] = c
	}
	occupied := map[Hex]bool{}
	for _, e := range p.Enclosures {
		for _, c := range e.Cells {
			occupied[c] = true
		}
	}
	return buildValidation{board: board, occupied: occupied}
}

func (v buildValidation) validate(cells []Hex, upgraded, disconnected, terrainAllowed bool) error {
	if len(cells) < 1 || len(cells) > 5 {
		return fmt.Errorf("标准饲养区须占 1–5 个格子")
	}
	board, occupied := v.board, v.occupied
	seen := map[Hex]bool{}
	touches := false
	for _, h := range cells {
		b, ok := board[h]
		if !ok || b.Terrain != "land" && !terrainAllowed {
			return fmt.Errorf("不能覆盖地图外、水域或岩石")
		}
		if occupied[h] || seen[h] {
			return fmt.Errorf("建筑重叠或格子重复")
		}
		if b.Restricted && !upgraded {
			return fmt.Errorf("右侧带 II 标记的格子需要建造行动升级")
		}
		seen[h] = true
		if len(occupied) == 0 {
			for _, d := range directions {
				if _, ok := board[Hex{h.Q + d.Q, h.R + d.R}]; !ok {
					touches = true
				}
			}
		} else {
			for c := range occupied {
				if adjacent(h, c) {
					touches = true
				}
			}
		}
	}
	if !connected(cells) {
		return fmt.Errorf("饲养区必须连成一片")
	}
	if !touches && !disconnected {
		return fmt.Errorf("首栋建筑须接地图边缘；后续建筑须接已有建筑")
	}
	return nil
}

// Transform preserves axial hex adjacency. The client may preview; the server validates final cells.
func Transform(cells []Hex, rotation int, flip bool, origin Hex) []Hex {
	out := make([]Hex, len(cells))
	for i, c := range cells {
		if flip {
			c.Q, c.R = c.R, c.Q
		}
		for j := 0; j < ((rotation%6)+6)%6; j++ {
			c.Q, c.R = -c.R, c.Q+c.R
		}
		out[i] = Hex{c.Q + origin.Q, c.R + origin.R}
	}
	return out
}
