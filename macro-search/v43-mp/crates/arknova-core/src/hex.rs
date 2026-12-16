//! 58-hex `u64` bitmask geometry kernel for `map0` (Marine Worlds).
//! Matches `arknova/hexmap.py`, `arknova/actions/sponsors.py:building_spots`,
//! and `arknova/marine_scoring.py:_shape_key` bit-for-bit.

use crate::data::{GameData, Map0Cell, Map0Def, MarineBuildingSpec};
use crate::ids::{BldgId, BuildingKind, CardId, CellId, MapId, PlacementBonus, Terrain, N_CELLS};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};

pub const DIRS: [(i8, i8); 6] = [(0, -1), (1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0)];

#[inline]
pub fn hex_distance(a: (i8, i8), b: (i8, i8)) -> i32 {
    let dq = (a.0 - b.0) as i32;
    let dr = (a.1 - b.1) as i32;
    (dq.abs() + dr.abs() + (dq + dr).abs()) / 2
}

fn norm_shape(cells: &[(i8, i8)]) -> SmallVec<[(i8, i8); 5]> {
    let mut out: SmallVec<[(i8, i8); 5]> = SmallVec::from_slice(cells);
    out.sort_unstable();
    out.dedup();
    let (mq, mr) = out[0];
    for c in &mut out {
        c.0 -= mq;
        c.1 -= mr;
    }
    out
}

/// Distinct rotations and (when `reflect=true`) reflections of a shape, matching `hexmap.orientations`.
pub fn orientations(offsets: &[(i8, i8)], reflect: bool) -> Vec<SmallVec<[(i8, i8); 5]>> {
    let mut out: Vec<SmallVec<[(i8, i8); 5]>> = Vec::new();
    let mut bases: Vec<SmallVec<[(i8, i8); 5]>> = vec![SmallVec::from_slice(offsets)];
    if reflect {
        bases.push(offsets.iter().map(|&(q, r)| (r, q)).collect());
    }
    for mut cur in bases {
        for _ in 0..6 {
            let n = norm_shape(&cur);
            if !out.contains(&n) {
                out.push(n);
            }
            for c in &mut cur {
                let (q, r) = *c;
                *c = (-r, q + r);
            }
        }
    }
    out
}

/// Canonical shape key matching `marine_scoring._shape_key` (rotation + reflection invariant).
pub fn shape_key_coords(cells: &[(i8, i8)]) -> SmallVec<[(i8, i8); 5]> {
    if cells.len() <= 1 {
        let mut s = SmallVec::new();
        if cells.len() == 1 {
            s.push((0, 0));
        }
        return s;
    }
    let mut best: Option<SmallVec<[(i8, i8); 5]>> = None;
    for orient in orientations(cells, true) {
        if best.as_ref().is_none_or(|b| orient < *b) {
            best = Some(orient);
        }
    }
    best.unwrap()
}

/// Static bitmask lookup tables for the 58 hexes of `map0`.
#[derive(Clone, Debug)]
pub struct Map0BitTables {
    pub all_mask: u64,
    pub plain_mask: u64,
    pub rock_mask: u64,
    pub water_mask: u64,
    pub build2_mask: u64,
    pub border_mask: u64,
    pub nbr_mask: [u64; N_CELLS],
    pub kiosk_excl: [u64; N_CELLS],
    pub coords: [(i8, i8); N_CELLS],
    pub coord_to_cell: HashMap<(i8, i8), CellId>,
}

impl Map0BitTables {
    pub fn build(cells: &[Map0Cell; N_CELLS]) -> Self {
        let mut coord_to_cell = HashMap::with_capacity(N_CELLS);
        let mut coords = [(0i8, 0i8); N_CELLS];
        for (i, c) in cells.iter().enumerate() {
            coord_to_cell.insert((c.q, c.r), CellId(i as u8));
            coords[i] = (c.q, c.r);
        }

        let all_mask = (1u64 << N_CELLS) - 1;
        let mut plain_mask = 0u64;
        let mut rock_mask = 0u64;
        let mut water_mask = 0u64;
        let mut build2_mask = 0u64;
        let mut border_mask = 0u64;
        let mut nbr_mask = [0u64; N_CELLS];
        let mut kiosk_excl = [0u64; N_CELLS];

        for (i, c) in cells.iter().enumerate() {
            let bit = 1u64 << i;
            match c.terrain {
                Terrain::Plain => plain_mask |= bit,
                Terrain::Rock => rock_mask |= bit,
                Terrain::Water => water_mask |= bit,
            }
            if c.build2_only {
                build2_mask |= bit;
            }
            let mut nm = 0u64;
            let mut is_border = false;
            for &(dq, dr) in &DIRS {
                if let Some(&nb) = coord_to_cell.get(&(c.q + dq, c.r + dr)) {
                    nm |= nb.bit();
                } else {
                    is_border = true;
                }
            }
            nbr_mask[i] = nm;
            if is_border {
                border_mask |= bit;
            }
            let mut km = 0u64;
            for (j, x) in cells.iter().enumerate() {
                if hex_distance((c.q, c.r), (x.q, x.r)) < 3 {
                    km |= 1u64 << j;
                }
            }
            kiosk_excl[i] = km;
        }

        Self {
            all_mask,
            plain_mask,
            rock_mask,
            water_mask,
            build2_mask,
            border_mask,
            nbr_mask,
            kiosk_excl,
            coords,
            coord_to_cell,
        }
    }

    #[inline]
    pub fn cell_of(&self, q: i8, r: i8) -> Option<CellId> {
        self.coord_to_cell.get(&(q, r)).copied()
    }

    /// Extract sorted axial coords `(q, r)` from a cell bitmask (already sorted because CellIds are sorted!).
    pub fn mask_to_coords(&self, mut mask: u64) -> SmallVec<[(i8, i8); 5]> {
        let mut out = SmallVec::new();
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            out.push(self.coords[i]);
        }
        out
    }

    pub fn shape_key(&self, mask: u64) -> SmallVec<[(i8, i8); 5]> {
        let coords = self.mask_to_coords(mask);
        shape_key_coords(&coords)
    }

    /// Bitmask of all valid map hexes adjacent to at least one bit in `mask`.
    #[inline]
    pub fn neighbors_of_mask(&self, mut mask: u64) -> u64 {
        let mut adj = 0u64;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            adj |= self.nbr_mask[i];
        }
        adj
    }
}

/// One precomputed legal on-map footprint for a shape (sorted in canonical `(q, r)` order).
#[derive(Copy, Clone, Debug)]
pub struct PrecomputedPos {
    pub mask: u64,
    pub rock_out: u64,
    pub water_out: u64,
    pub water_all: u64,
    pub plain: bool,
    pub has_build2: bool,
    pub border_cnt: u8,
}

pub type ShapePositions = Vec<PrecomputedPos>;

pub fn precompute_shape_positions(
    bits: &Map0BitTables,
    base: &[(i8, i8)],
    reflect: bool,
) -> ShapePositions {
    let mut seen: HashSet<u64> = HashSet::new();
    let mut rows: Vec<(SmallVec<[u8; 5]>, PrecomputedPos)> = Vec::new();
    let non_plain = !bits.plain_mask;

    for orient in orientations(base, reflect) {
        for &(aq, ar) in &bits.coords {
            let mut mask = 0u64;
            let mut near_mask = 0u64;
            let mut placed: SmallVec<[u8; 5]> = SmallVec::new();
            let mut valid = true;
            for &(q, r) in &orient {
                if let Some(cid) = bits.cell_of(aq + q, ar + r) {
                    mask |= cid.bit();
                    near_mask |= bits.nbr_mask[cid.index()];
                    placed.push(cid.0);
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid || !seen.insert(mask) {
                continue;
            }
            placed.sort_unstable();
            let out_near = near_mask & !mask;
            rows.push((
                placed,
                PrecomputedPos {
                    mask,
                    rock_out: out_near & bits.rock_mask,
                    water_out: out_near & bits.water_mask,
                    water_all: near_mask & bits.water_mask,
                    plain: (mask & non_plain) == 0,
                    has_build2: (mask & bits.build2_mask) != 0,
                    border_cnt: (mask & bits.border_mask).count_ones() as u8,
                },
            ));
        }
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows.into_iter().map(|(_, p)| p).collect()
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Building {
    pub id: BldgId,
    pub kind: BuildingKind,
    pub size: u8,
    pub cells: u64,
    pub occupied: bool,
    pub used: u8,
    /// CardId for unique/tunnel sponsor buildings (`CardId::NONE` otherwise).
    pub name: CardId,
    pub extra_size: u8,
}

impl Building {
    #[inline]
    pub const fn capacity(&self) -> u8 {
        self.size + self.extra_size
    }
}

/// Compact value-semantic Zoo state for one player on `map0` (Marine Worlds).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Zoo {
    pub map_id: MapId,
    pub marine: bool,
    pub buildings: SmallVec<[Building; 24]>,
    pub cell_owner: [u8; N_CELLS],
    pub occ_mask: u64,
    pub occ_adj_mask: u64,
    pub kiosk_ban_mask: u64,
    pub tunnel_water_mask: u64,
    pub aquariums: u8,
    pub map_ver: u32,
}

impl Default for Zoo {
    fn default() -> Self {
        Self::new()
    }
}

impl Zoo {
    pub fn new() -> Self {
        Self::new_with_map(MapId::Map0)
    }

    pub fn new_with_map(map_id: MapId) -> Self {
        Self::new_with_map_and_ruleset(map_id, true)
    }

    pub fn new_with_map_and_ruleset(map_id: MapId, marine: bool) -> Self {
        Self {
            map_id,
            marine,
            buildings: SmallVec::new(),
            cell_owner: [CellId::INVALID; N_CELLS],
            occ_mask: 0,
            occ_adj_mask: 0,
            kiosk_ban_mask: 0,
            tunnel_water_mask: 0,
            aquariums: 0,
            map_ver: 0,
        }
    }

    #[inline]
    pub fn count(&self, kind: BuildingKind) -> usize {
        self.buildings.iter().filter(|b| b.kind == kind).count()
    }

    #[inline]
    pub fn occupied_cell_count(&self) -> usize {
        self.occ_mask.count_ones() as usize
    }

    #[inline]
    pub fn is_fully_covered(&self, bits: &Map0BitTables) -> bool {
        (self.occ_mask & bits.plain_mask) == bits.plain_mask
    }

    /// Recompute all incremental bitmasks from `buildings` & `cell_owner` (used after relocate/expand).
    pub fn sync_masks(&mut self, bits: &Map0BitTables) {
        let mut occ = 0u64;
        let mut adj = 0u64;
        let mut kban = 0u64;
        let mut tw = 0u64;
        for (i, &bid) in self.cell_owner.iter().enumerate() {
            if bid == CellId::INVALID {
                continue;
            }
            let bit = 1u64 << i;
            occ |= bit;
            adj |= bits.nbr_mask[i];
            if let Some(b) = self.buildings.get(bid as usize) {
                if b.kind == BuildingKind::Kiosk {
                    kban |= bits.kiosk_excl[i];
                } else if b.kind == BuildingKind::Tunnel && (bit & bits.water_mask) != 0 {
                    tw |= bit;
                }
            }
        }
        self.occ_mask = occ;
        self.occ_adj_mask = adj;
        self.kiosk_ban_mask = kban;
        self.tunnel_water_mask = tw;
        self.aquariums = self
            .buildings
            .iter()
            .filter(|b| b.kind.is_aquarium())
            .count() as u8;
        self.map_ver = self.map_ver.wrapping_add(1);
    }

    /// Legal placements for a precomputed shape table, matching `hexmap.py:279-320` bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    pub fn legal_placements_for_shape(
        &self,
        bits: &Map0BitTables,
        positions: &[PrecomputedPos],
        kind: BuildingKind,
        build2: bool,
        mut need_rock: u8,
        mut need_water: u8,
        min_border: u8,
        adjacent: bool,
        any_terrain: bool,
        allow_terrain: bool,
    ) -> Vec<u64> {
        if any_terrain {
            need_rock = 0;
            need_water = 0;
        }
        if kind.is_special() && self.count(kind) > 0 {
            return Vec::new();
        }
        let blocked_mask = self.occ_mask
            | if kind == BuildingKind::Kiosk {
                self.kiosk_ban_mask
            } else {
                0
            };
        let first = self.occ_mask == 0;
        let req_adj = !first && adjacent;
        let req_border = if first { min_border.max(1) } else { min_border };
        let allow_any_terrain = any_terrain || allow_terrain;
        let aquarium = kind.is_aquarium();
        // Exposed terrain mask (`hexmap.py:304`): Marine excludes covered non-tunnel cells; Base uses all_mask.
        let exposed_mask = if self.marine {
            (bits.all_mask & !self.occ_mask) | self.tunnel_water_mask
        } else {
            bits.all_mask
        };

        let mut found = Vec::new();
        for pos in positions {
            if (pos.mask & blocked_mask) != 0 {
                continue;
            }
            if (!pos.plain && !allow_any_terrain)
                || (pos.has_build2 && !build2)
                || pos.border_cnt < req_border
            {
                continue;
            }
            if req_adj && (pos.mask & self.occ_adj_mask) == 0 {
                continue;
            }
            if need_rock > 0 && (pos.rock_out & exposed_mask).count_ones() < need_rock as u32 {
                continue;
            }
            if need_water > 0 {
                let wmask = if aquarium {
                    pos.water_all
                } else {
                    pos.water_out
                };
                if (wmask & exposed_mask).count_ones() < need_water as u32 {
                    continue;
                }
            }
            found.push(pos.mask);
        }
        found
    }

    /// Legal placements for any standard/special building kind on `map0`.
    #[allow(clippy::too_many_arguments)]
    pub fn legal_placements(
        &self,
        map0: &Map0Def,
        kind: BuildingKind,
        size: u8,
        build2: bool,
        need_rock: u8,
        need_water: u8,
        min_border: u8,
        adjacent: bool,
        any_terrain: bool,
        allow_terrain: bool,
    ) -> Vec<u64> {
        let Some(idx) = GameData::std_shape_idx(kind, size) else {
            return Vec::new();
        };
        let shapes = if self.marine {
            &map0.std_shapes[idx]
        } else {
            &map0.base_std_shapes[idx]
        };
        self.legal_placements_for_shape(
            &map0.bits,
            shapes,
            kind,
            build2,
            need_rock,
            need_water,
            min_border,
            adjacent,
            any_terrain,
            allow_terrain,
        )
    }

    /// Legal placements for a sponsor's unique building (matches `actions/sponsors.py:15-41`).
    pub fn sponsor_building_spots(
        &self,
        map0: &Map0Def,
        spec: &MarineBuildingSpec,
        build2: bool,
        any_terrain: bool,
        ruleset_marine: bool,
    ) -> Vec<u64> {
        if spec.is_tunnel && self.occ_mask == 0 {
            return Vec::new();
        }
        let positions = if self.marine {
            &map0.sponsor_shapes[spec.shape_idx]
        } else {
            &map0.base_sponsor_shapes[spec.shape_idx]
        };
        let (need_water, adjacent) = if ruleset_marine {
            (spec.need_water, true)
        } else {
            (spec.base_need_water, spec.base_needs_adjacency)
        };
        let mut spots = self.legal_placements_for_shape(
            &map0.bits,
            positions,
            BuildingKind::Unique,
            build2,
            spec.need_rock,
            need_water,
            spec.min_border,
            adjacent,
            any_terrain,
            spec.is_tunnel,
        );
        if spec.is_tunnel {
            let wm = map0.bits.water_mask;
            spots.retain(|&m| (m & wm) == m);
        }
        spots
    }

    /// Place a building; returns `(building_id, placement_bonuses_in_sorted_cell_order)`.
    pub fn place(
        &mut self,
        map0: &Map0Def,
        kind: BuildingKind,
        size: u8,
        mask: u64,
        name: CardId,
    ) -> (BldgId, SmallVec<[PlacementBonus; 5]>) {
        debug_assert_eq!(self.occ_mask & mask, 0, "cell already covered");
        let id = self.buildings.len() as BldgId;
        self.buildings.push(Building {
            id,
            kind,
            size,
            cells: mask,
            occupied: false,
            used: 0,
            name,
            extra_size: 0,
        });
        if kind.is_aquarium() {
            self.aquariums += 1;
        }
        self.map_ver = self.map_ver.wrapping_add(1);

        let is_kiosk = kind == BuildingKind::Kiosk;
        let is_tunnel = kind == BuildingKind::Tunnel;
        let mut bonuses = SmallVec::new();
        let mut rem = mask;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let bit = 1u64 << i;
            self.cell_owner[i] = id;
            self.occ_mask |= bit;
            self.occ_adj_mask |= map0.bits.nbr_mask[i];
            if is_kiosk {
                self.kiosk_ban_mask |= map0.bits.kiosk_excl[i];
            }
            if is_tunnel && (bit & map0.bits.water_mask) != 0 {
                self.tunnel_water_mask |= bit;
            }
            if let Some(b) = map0.cells[i].bonus {
                bonuses.push(b);
            }
        }
        (id, bonuses)
    }

    /// Remove an empty standard enclosure (Marine Sawing), preserving all other building IDs.
    pub fn remove_empty_enclosure(&mut self, bits: &Map0BitTables, bldg_id: BldgId) {
        let b = self.buildings[bldg_id as usize];
        debug_assert!(b.kind == BuildingKind::Enclosure && !b.occupied);
        let mut rem = b.cells;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            self.cell_owner[i] = CellId::INVALID;
            self.occ_mask &= !(1u64 << i);
        }
        let mut adj = 0u64;
        let mut occ = self.occ_mask;
        while occ != 0 {
            let i = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            adj |= bits.nbr_mask[i];
        }
        self.occ_adj_mask = adj;
        self.buildings[bldg_id as usize] = Building {
            id: bldg_id,
            kind: BuildingKind::Removed,
            size: 0,
            cells: 0,
            occupied: false,
            used: 0,
            name: CardId::NONE,
            extra_size: 0,
        };
        self.map_ver = self.map_ver.wrapping_add(1);
    }

    /// Expand an existing standard enclosure by 1 adjacent cell (#269).
    pub fn expand_enclosure(&mut self, bits: &Map0BitTables, bldg_id: BldgId, added: CellId) {
        let b = &mut self.buildings[bldg_id as usize];
        b.cells |= added.bit();
        b.size += 1;
        self.cell_owner[added.index()] = bldg_id;
        self.sync_masks(bits);
    }

    /// Legal `(bldg_id, added_cell)` pairs for sponsor #269 enclosure expansion (`marine_sponsors.py:209-223`).
    pub fn expand_enclosure_options(
        &self,
        map0: &Map0Def,
        build2: bool,
        any_terrain: bool,
    ) -> Vec<(BldgId, CellId)> {
        let legal_1 = self.legal_placements(
            map0,
            BuildingKind::Enclosure,
            1,
            build2,
            0,
            0,
            0,
            true,
            any_terrain,
            false,
        );
        let mut legal_mask = 0u64;
        for m in legal_1 {
            legal_mask |= m;
        }
        let mut out = Vec::new();
        for b in &self.buildings {
            if b.kind != BuildingKind::Enclosure || b.size >= 5 || b.cells == 0 {
                continue;
            }
            let mut adj = 0u64;
            let mut rem = b.cells;
            while rem != 0 {
                let i = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                adj |= map0.bits.nbr_mask[i];
            }
            let mut cands = adj & legal_mask;
            let target_key = &map0.enclosure_shape_keys[(b.size - 1) as usize];
            while cands != 0 {
                let ci = cands.trailing_zeros() as u8;
                cands &= cands - 1;
                let expanded_mask = b.cells | (1u64 << ci);
                if map0.bits.shape_key(expanded_mask) == *target_key {
                    out.push((b.id, CellId(ci)));
                }
            }
        }
        out
    }

    /// Apply multi-building relocation (#280) and return bitmask of newly covered cells.
    pub fn relocate_buildings(
        &mut self,
        bits: &Map0BitTables,
        placements: &[(BldgId, u64)],
    ) -> u64 {
        let before = self.occ_mask;
        for &(bid, _) in placements {
            let mut rem = self.buildings[bid as usize].cells;
            while rem != 0 {
                let i = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                self.cell_owner[i] = CellId::INVALID;
            }
        }
        for &(bid, new_mask) in placements {
            self.buildings[bid as usize].cells = new_mask;
            let mut rem = new_mask;
            while rem != 0 {
                let i = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                self.cell_owner[i] = bid;
            }
        }
        self.sync_masks(bits);
        self.occ_mask & !before
    }

    /// Count exposed adjacent cells of `terrain` outside `cells_mask` (matches `hexmap.py:359-385`).
    pub fn adjacent_terrain(&self, bits: &Map0BitTables, cells_mask: u64, terrain: Terrain) -> u8 {
        let t_mask = match terrain {
            Terrain::Rock => bits.rock_mask,
            Terrain::Water => bits.water_mask,
            Terrain::Plain => bits.plain_mask,
        };
        let mut near_mask = 0u64;
        let mut rem = cells_mask;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            near_mask |= bits.nbr_mask[i];
        }
        let exposed_mask = if self.marine {
            (bits.all_mask & !self.occ_mask) | self.tunnel_water_mask
        } else {
            bits.all_mask
        };
        (near_mask & !cells_mask & t_mask & exposed_mask).count_ones() as u8
    }

    /// Sorted distinct building IDs adjacent to `bldg_id`.
    pub fn adjacent_building_ids(
        &self,
        bits: &Map0BitTables,
        bldg_id: BldgId,
    ) -> SmallVec<[BldgId; 8]> {
        let b = self.buildings[bldg_id as usize];
        let mut near_mask = 0u64;
        let mut rem = b.cells;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            near_mask |= bits.nbr_mask[i];
        }
        let mut occ_near = near_mask & self.occ_mask & !b.cells;
        let mut ids: SmallVec<[BldgId; 8]> = SmallVec::new();
        while occ_near != 0 {
            let i = occ_near.trailing_zeros() as usize;
            occ_near &= occ_near - 1;
            let oid = self.cell_owner[i];
            if oid != CellId::INVALID && oid != bldg_id && !ids.contains(&oid) {
                ids.push(oid);
            }
        }
        ids.sort_unstable();
        ids
    }

    /// Break income from kiosks (`hexmap.py:415-424`).
    pub fn kiosk_income(&self, bits: &Map0BitTables) -> i32 {
        let mut total = 0i32;
        for b in &self.buildings {
            if b.kind != BuildingKind::Kiosk {
                continue;
            }
            for oid in self.adjacent_building_ids(bits, b.id) {
                let adj = self.buildings[oid as usize];
                let counts = matches!(
                    adj.kind,
                    BuildingKind::Pavilion
                        | BuildingKind::Unique
                        | BuildingKind::Tunnel
                        | BuildingKind::PettingZoo
                        | BuildingKind::ReptileHouse
                        | BuildingKind::Aviary
                        | BuildingKind::SmallAquarium
                        | BuildingKind::LargeAquarium
                ) || (adj.kind == BuildingKind::Enclosure && adj.occupied);
                if counts {
                    total += 1;
                }
            }
        }
        total
    }
}
