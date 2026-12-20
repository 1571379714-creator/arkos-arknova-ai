"""Hex geometry, map definition and per-player zoo state for Ark Nova."""
from dataclasses import dataclass, field

DIRS = [(0, -1), (1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0)]  # N NE SE S SW NW


def neighbors(c):
    """The six axial neighbours of c."""
    return [(c[0] + dq, c[1] + dr) for dq, dr in DIRS]


def distance(a, b):
    """Hex distance between two axial cells."""
    dq, dr = a[0] - b[0], a[1] - b[1]
    return (abs(dq) + abs(dr) + abs(dq + dr)) // 2


@dataclass
class Cell:
    terrain: str
    bonus: str | None = None
    build2_only: bool = False


@dataclass
class MapDef:
    name: str
    cells: dict = field(default_factory=dict)
    ai_markers: tuple = ()

    @staticmethod
    def from_columns(name, columns):
        """Build a map from column token lists (W, R, ., .:bonus, .:build2)."""
        cells = {}
        for col, toks in enumerate(columns):
            for row, t in enumerate(toks):
                c = (col, row - (col + 1) // 2)
                if t == 'W':
                    cells[c] = Cell('water')
                elif t == 'R':
                    cells[c] = Cell('rock')
                elif t == '.':
                    cells[c] = Cell('plain')
                elif t == '.:build2':
                    cells[c] = Cell('plain', None, True)
                elif t.startswith('.:'):
                    cells[c] = Cell('plain', t[2:])
                else:
                    raise ValueError(f"bad token {t!r}")
        return MapDef(name, cells)

    def is_border(self, c):
        return c in self.cells and any(n not in self.cells for n in neighbors(c))

    def buildable_cells(self):
        return {c for c, v in self.cells.items() if v.terrain == 'plain'}


def _cols(s):
    return [t for t in s.split()]


MAP0 = MapDef.from_columns("Map 0", [
    _cols("W W . . .:rep2 R"),
    _cols("W .:card . . . W R"),
    _cols("R . .:card W . ."),
    _cols("W R . . .:xtoken . .:card"),
    _cols(".:xtoken . .:money10 . . ."),
    _cols(". . W .:clever R .:xtoken R"),
    _cols(". R .:build2 . R R"),
    _cols(". .:money5 .:build2 . . .:rep2 W"),
    _cols(". . . .:money5 W W"),
])

SHAPES = {
    ('enclosure', 1): {(0, 0)}, ('enclosure', 2): {(0, 0), (1, 0)},
    ('enclosure', 3): {(0, 0), (1, 0), (0, 1)},
    ('enclosure', 4): {(0, 0), (1, -1), (1, 0), (2, -1)},
    ('enclosure', 5): {(0, 0), (1, -1), (1, 0), (2, -1), (2, 0)},
    ('kiosk', 1): {(0, 0)}, ('pavilion', 1): {(0, 0)},
    ('petting_zoo', 3): {(0, 0), (1, -1), (2, -1)},
    ('reptile_house', 5): {(0, 0), (-1, 0), (-1, 1), (1, -1), (1, 0)},
    ('aviary', 5): {(0, 0), (-1, 0), (1, -1), (-1, 1), (0, 1)},
    ('small_aquarium', 2): {(0, 0), (1, 0)},
    ('large_aquarium', 5): {(0, 0), (0, 1), (0, 2), (0, 3), (1, 1)},
}
SPECIAL = ('petting_zoo', 'reptile_house', 'aviary', 'small_aquarium', 'large_aquarium')
MARINE_SHAPES = {
    **SHAPES,
    ('enclosure', 4): {(0, 0), (1, 0), (0, 1), (1, 1)},
    ('enclosure', 5): {(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)},
    ('reptile_house', 5): {(0, 0), (0, 1), (1, 0), (2, -1), (2, 0)},
    ('aviary', 5): {(0, 0), (0, 1), (1, 0), (1, 1), (2, -1)},
}


def _norm(cells):
    m = min(cells)
    return frozenset((q - m[0], r - m[1]) for q, r in cells)


def orientations(offsets, reflect=False):
    """Distinct rotations and, when allowed, reflections of a shape."""
    out = []
    bases = [set(offsets)]
    if reflect:
        bases.append({(r, q) for q, r in offsets})
    for cur in bases:
        for _ in range(6):
            n = _norm(cur)
            if n not in out:
                out.append(n)
            cur = {(-r, q + r) for q, r in cur}
    return out


@dataclass
class Building:
    id: int
    kind: str
    size: int
    cells: frozenset
    occupied: bool = False
    used: int = 0
    name: str | None = None
    extra_size: int = 0  # spaces added by a map rule (Map 2 outdoor area); see capacity

    @property
    def capacity(self):
        return self.size + self.extra_size


def _map_bit_tables(mapdef):
    """Static per-map bitmask lookup tables (all Ark Nova maps have <= 58 cells, fitting in one 64-bit int)."""
    tables = mapdef.__dict__.get("_bit_tables")
    if tables is None:
        cells = mapdef.cells
        cell_bit = {c: 1 << i for i, c in enumerate(cells)}
        all_mask = (1 << len(cells)) - 1
        nbr_mask = {}
        kiosk_excl = {}
        rock_mask = water_mask = plain_mask = build2_mask = border_mask = 0
        for c, v in cells.items():
            bit = cell_bit[c]
            nm = 0
            border = False
            for n in neighbors(c):
                nb = cell_bit.get(n)
                if nb is not None:
                    nm |= nb
                else:
                    border = True
            nbr_mask[c] = nm
            if border:
                border_mask |= bit
            if v.terrain == 'plain':
                plain_mask |= bit
            elif v.terrain == 'rock':
                rock_mask |= bit
            elif v.terrain == 'water':
                water_mask |= bit
            if v.build2_only:
                build2_mask |= bit
            km = 0
            for x, xb in cell_bit.items():
                if distance(c, x) < 3:
                    km |= xb
            kiosk_excl[c] = km
        tables = (cell_bit, all_mask, nbr_mask, kiosk_excl, rock_mask, water_mask, plain_mask, build2_mask, border_mask)
        mapdef.__dict__["_bit_tables"] = tables
    return tables


def _shape_positions(mapdef, base, reflect):
    """Static bitmask footprint, gate, border count and nearby terrain for each on-map position, pre-sorted."""
    positions = mapdef.__dict__.setdefault("_positions", {})  # kept on the map: it never changes
    key = (tuple(sorted(base)), reflect)
    if key not in positions:
        cell_bit, _, nbr_mask, _, rock_mask, water_mask, plain_mask, build2_mask, border_mask = _map_bit_tables(mapdef)
        cells, seen, out = mapdef.cells, set(), []
        non_plain_mask = ~plain_mask
        for o in orientations(base, reflect):
            for (aq, ar) in cells:
                mask = 0
                near_mask = 0
                placed = []
                valid = True
                for q, r in o:
                    c = (aq + q, ar + r)
                    b = cell_bit.get(c)
                    if b is None:
                        valid = False
                        break
                    mask |= b
                    near_mask |= nbr_mask[c]
                    placed.append(c)
                if not valid or mask in seen:
                    continue
                seen.add(mask)
                fs = frozenset(placed)
                out_near = near_mask & ~mask
                out.append((
                    tuple(sorted(placed)),
                    fs,
                    mask,
                    (mask & non_plain_mask) == 0,
                    (mask & build2_mask) != 0,
                    (mask & border_mask).bit_count(),
                    out_near & rock_mask,
                    out_near & water_mask,
                    near_mask & water_mask,
                ))
        out.sort(key=lambda row: row[0])
        # Drop the sort key now that positions are permanently in canonical sorted order.
        positions[key] = [row[1:] for row in out]
    return positions[key]


class Zoo:
    """One player's map state."""

    def __init__(self, mapdef, *, marine=False):
        self.mapdef = mapdef
        self.marine = marine
        self.buildings = []
        self.cell_owner = {}
        self._placements = {}  # legal_placements results; they only change when a building is placed
        self._adj_terrain = {}  # adjacent_terrain results; cleared whenever buildings/cell_owner change
        self._occ_mask = 0
        self._occ_adj_mask = 0
        self._kiosk_ban_mask = 0
        self._tunnel_water_mask = 0
        self._occ_len = 0
        self._map_ver = 0
        self._aquariums = 0

    def _sync_masks(self):
        """Rebuild bitmasks if cell_owner was mutated directly (e.g. in unit tests)."""
        cell_bit, _, nbr_mask, kiosk_excl, _, water_mask, _, _, _ = _map_bit_tables(self.mapdef)
        occ = adj = kban = tw = 0
        buildings = self.buildings
        for c, bid in self.cell_owner.items():
            bit = cell_bit[c]
            occ |= bit
            adj |= nbr_mask[c]
            if 0 <= bid < len(buildings):
                bkind = buildings[bid].kind
                if bkind == 'kiosk':
                    kban |= kiosk_excl[c]
                elif bkind == 'tunnel' and (bit & water_mask):
                    tw |= bit
        self._occ_mask = occ
        self._occ_adj_mask = adj
        self._kiosk_ban_mask = kban
        self._tunnel_water_mask = tw
        self._occ_len = len(self.cell_owner)
        self._aquariums = sum(1 for b in buildings if b.kind in ("small_aquarium", "large_aquarium"))
        self._map_ver += 1
        self._placements = {}
        self._adj_terrain = {}

    def __deepcopy__(self, memo):
        """Copy the buildings; share the map definition, which never changes."""
        import copy
        clone = Zoo(self.mapdef, marine=self.marine)
        clone.buildings = copy.deepcopy(self.buildings, memo)
        clone.cell_owner = dict(self.cell_owner)
        clone._placements = dict(self._placements)  # the cached lists are never mutated
        clone._adj_terrain = dict(self._adj_terrain)
        clone._occ_mask = self._occ_mask
        clone._occ_adj_mask = self._occ_adj_mask
        clone._kiosk_ban_mask = self._kiosk_ban_mask
        clone._tunnel_water_mask = self._tunnel_water_mask
        clone._occ_len = self._occ_len
        clone._map_ver = self._map_ver
        clone._aquariums = self._aquariums
        return clone

    def legal_placements(self, kind, size, build2=False, shape=None, need_rock=0, need_water=0,
                         min_border=0, adjacent=True, any_terrain=False, allow_terrain=False):
        """Legal positions. `any_terrain` (Diversity Researcher) lets buildings cover water and rock
        spaces and drops need_rock / need_water."""
        if self._occ_len != len(self.cell_owner):
            self._sync_masks()
        if any_terrain:
            need_rock = need_water = 0
        if kind in SPECIAL and self.count(kind):
            return []
        cache_key = (kind, size, build2, None if shape is None else tuple(sorted(shape)), need_rock, need_water,
                     min_border, adjacent, any_terrain, allow_terrain)
        cached = self._placements.get(cache_key)
        if cached is not None:
            return cached
        base = shape if shape is not None else (MARINE_SHAPES if self.marine else SHAPES)[kind, size]
        _, all_mask, _, _, _, _, _, _, _ = _map_bit_tables(self.mapdef)
        occ_mask = self._occ_mask
        blocked_mask = occ_mask | (self._kiosk_ban_mask if kind == 'kiosk' else 0)
        first = occ_mask == 0
        req_adj = (not first) and adjacent
        adj_mask = self._occ_adj_mask
        req_border = max(min_border, 1) if first else min_border
        allow_any_terrain = any_terrain or allow_terrain
        aquarium = kind in ("small_aquarium", "large_aquarium")
        exposed_mask = ((all_mask & ~occ_mask) | self._tunnel_water_mask) if self.marine else all_mask
        found = []
        for fs, mask, plain, has_build2, on_border, rock_out, water_out, water_all in _shape_positions(self.mapdef, base, self.marine):
            if mask & blocked_mask:
                continue
            if (not plain and not allow_any_terrain) or (has_build2 and not build2) or on_border < req_border:
                continue
            if req_adj and not (mask & adj_mask):
                continue
            if need_rock and (rock_out & exposed_mask).bit_count() < need_rock:
                continue
            # Aquariums check water before placement, including a water cell inside a Build 4 footprint.
            if need_water and ((water_all if aquarium else water_out) & exposed_mask).bit_count() < need_water:
                continue
            found.append(fs)
        self._placements[cache_key] = found
        return found

    def place(self, kind, size, cells, name=None):
        """Place a building; returns (building, bonuses on covered cells)."""
        cells = frozenset(cells)
        assert not any(c in self.cell_owner for c in cells), "cell already covered"
        b = Building(len(self.buildings), kind, size, cells, name=name)
        self.buildings.append(b)
        if kind in ("small_aquarium", "large_aquarium"):
            self._aquariums += 1
        self._map_ver += 1
        self._placements = {}
        self._adj_terrain = {}
        cell_bit, _, nbr_mask, kiosk_excl, _, water_mask, _, _, _ = _map_bit_tables(self.mapdef)
        occ = self._occ_mask
        adj = self._occ_adj_mask
        kban = self._kiosk_ban_mask
        tw = self._tunnel_water_mask
        is_kiosk = kind == 'kiosk'
        is_tunnel = kind == 'tunnel'
        bonuses = []
        for c in sorted(cells):
            self.cell_owner[c] = b.id
            bit = cell_bit[c]
            occ |= bit
            adj |= nbr_mask[c]
            if is_kiosk:
                kban |= kiosk_excl[c]
            if is_tunnel and (bit & water_mask):
                tw |= bit
            if self.mapdef.cells[c].bonus:
                bonuses.append(self.mapdef.cells[c].bonus)
        self._occ_mask = occ
        self._occ_adj_mask = adj
        self._kiosk_ban_mask = kban
        self._tunnel_water_mask = tw
        self._occ_len = len(self.cell_owner)
        return b, bonuses

    def adjacent_terrain(self, cells, terrain):
        if self._occ_len != len(self.cell_owner):
            self._sync_masks()
        key = (cells if isinstance(cells, frozenset) else frozenset(cells), terrain)
        cached = self._adj_terrain.get(key)
        if cached is not None:
            return cached
        cell_bit, all_mask, nbr_mask, _, rock_mask, water_mask, plain_mask, _, _ = _map_bit_tables(self.mapdef)
        if terrain == 'rock':
            t_mask = rock_mask
        elif terrain == 'water':
            t_mask = water_mask
        elif terrain == 'plain':
            t_mask = plain_mask
        else:
            t_mask = 0
        cells_mask = 0
        near_mask = 0
        for c in key[0]:
            b = cell_bit.get(c)
            if b is not None:
                cells_mask |= b
                near_mask |= nbr_mask[c]
        exposed_mask = ((all_mask & ~self._occ_mask) | self._tunnel_water_mask) if self.marine else all_mask
        val = (near_mask & ~cells_mask & t_mask & exposed_mask).bit_count()
        self._adj_terrain[key] = val
        return val

    def _terrain_exposed(self, cell):
        owner = self.cell_owner.get(cell)
        return (not self.marine or owner is None
                or self.buildings[owner].kind == "tunnel" and self.mapdef.cells[cell].terrain == "water")

    def remove_empty_enclosure(self, building):
        assert building.kind == "enclosure" and not building.occupied
        cell_bit, _, nbr_mask, _, _, _, _, _, _ = _map_bit_tables(self.mapdef)
        for cell in building.cells:
            del self.cell_owner[cell]
            self._occ_mask &= ~cell_bit[cell]
        # Recompute occupied adjacency mask from remaining occupied cells (rare operation).
        adj = 0
        for c in self.cell_owner:
            adj |= nbr_mask[c]
        self._occ_adj_mask = adj
        self._occ_len = len(self.cell_owner)
        # Preserve all other building IDs, including those referenced by pending choices.
        self.buildings[building.id] = Building(building.id, "removed", 0, frozenset())
        self._map_ver += 1
        self._placements = {}
        self._adj_terrain = {}

    def adjacent_buildings(self, b):
        ids = {self.cell_owner[n] for c in b.cells for n in neighbors(c)
               if n in self.cell_owner and self.cell_owner[n] != b.id}
        return [self.buildings[i] for i in sorted(ids)]

    def kiosk_income(self):
        total = 0
        for k in self.buildings:
            if k.kind != 'kiosk':
                continue
            for a in self.adjacent_buildings(k):
                if (a.kind in ('pavilion', 'unique', 'tunnel') or a.kind in SPECIAL
                        or (a.kind == 'enclosure' and a.occupied)):
                    total += 1
        return total

    def is_fully_covered(self):
        return all(c in self.cell_owner for c in self.mapdef.buildable_cells())

    def count(self, kind):
        return sum(1 for b in self.buildings if b.kind == kind)
