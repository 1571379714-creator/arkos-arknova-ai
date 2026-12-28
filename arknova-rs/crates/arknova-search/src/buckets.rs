//! `act_build` 13-bucket stratification (exact mirror of `model.py::build_option_categories`)
//! and candidate selection helpers shared by `endgame` and `gumbel`.

use arknova_core::data::GameData;
use arknova_core::ids::{ActionKind, BuildingKind, CardId};
use arknova_core::state::{ActionKey, BuildVerb, Frame, GameState, ProjectTarget};
use smallvec::SmallVec;
use std::collections::HashSet;

pub const N_BUILD_BUCKETS: usize = 13;

/// Exact 13-bucket category mapping matching `arknova/rl/model.py:538-560`:
/// - `0`: Pavilion
/// - `1`: Kiosk
/// - `2..=6`: Standard Enclosure size 1..=5
/// - `7`: Petting Zoo
/// - `8`: Small Aquarium
/// - `9`: Large Aquarium
/// - `10`: Reptile House
/// - `11`: Aviary
/// - `12`: Other (`Done`, `Skip`, `UseTrackTile`, etc.)
#[inline]
pub fn act_build_bucket(opt: &ActionKey) -> usize {
    match *opt {
        ActionKey::Build {
            verb: BuildVerb::Build | BuildVerb::Engineer | BuildVerb::BuildExtra,
            kind,
            size,
            ..
        } => match kind {
            BuildingKind::Pavilion => 0,
            BuildingKind::Kiosk => 1,
            BuildingKind::Enclosure => 1 + (size.clamp(1, 5) as usize),
            BuildingKind::PettingZoo => 7,
            BuildingKind::SmallAquarium => 8,
            BuildingKind::LargeAquarium => 9,
            BuildingKind::ReptileHouse => 10,
            BuildingKind::Aviary => 11,
            _ => 12,
        },
        _ => 12,
    }
}

/// Category-stratified root candidate pool for `act_build` Gumbel MCTS:
/// Guarantees that the top-1 prior placement from EVERY legal building category enters the pool
/// first, then adds up to `per_bucket_k` (default 2) per bucket up to `max_total` (default 24).
pub fn stratified_build_candidates(
    options: &[ActionKey],
    priors: &[f32],
    per_bucket_k: usize,
    max_total: usize,
) -> Vec<usize> {
    debug_assert_eq!(options.len(), priors.len());
    let mut buckets: [Vec<usize>; N_BUILD_BUCKETS] = std::array::from_fn(|_| Vec::new());
    for (i, opt) in options.iter().enumerate() {
        buckets[act_build_bucket(opt)].push(i);
    }
    for b in &mut buckets {
        b.sort_by(|&a, &c| priors[c].total_cmp(&priors[a]).then_with(|| a.cmp(&c)));
    }

    let mut chosen: Vec<usize> = Vec::with_capacity(max_total.min(options.len()));
    // Pass 0..per_bucket_k: round-robin by rank across buckets (sorted by prior at that rank)
    // so every legal bucket's top-1 is ALWAYS guaranteed before any bucket gets its rank-2!
    for rank in 0..per_bucket_k {
        let mut tier: SmallVec<[usize; N_BUILD_BUCKETS]> = SmallVec::new();
        for b in &buckets {
            if rank < b.len() {
                tier.push(b[rank]);
            }
        }
        tier.sort_by(|&a, &c| priors[c].total_cmp(&priors[a]).then_with(|| a.cmp(&c)));
        for idx in tier {
            if chosen.len() >= max_total {
                return chosen;
            }
            chosen.push(idx);
        }
    }
    chosen
}

/// Prior-merged category-capped root candidate selector for `MacroSearch` (`RT-73`):
/// Takes up to `per_bucket_k` highest-prior placements from each of the 13 building categories,
/// then merges them in global descending prior order (deterministic index tie-break) up to `max_total`.
/// - When `per_bucket_k == 1`, this is 100% bit-identical to `stratified_build_candidates(..., 1, max_total)`.
/// - When `per_bucket_k >= 2` under narrow `MacroSearch` `max_cands` (e.g. `max_c = 4` in `v43_fast`),
///   high-prior secondary hex placements (`[0.45, 0.35]`) are NOT starved behind low-prior singletons
///   (`[0.06, 0.05, 0.04, 0.03]`).
pub fn stratified_build_candidates_prior_merged(
    options: &[ActionKey],
    priors: &[f32],
    per_bucket_k: usize,
    max_total: usize,
) -> Vec<usize> {
    debug_assert_eq!(options.len(), priors.len());
    if per_bucket_k == 0 || max_total == 0 || options.is_empty() {
        return Vec::new();
    }
    let mut buckets: [Vec<usize>; N_BUILD_BUCKETS] = std::array::from_fn(|_| Vec::new());
    for (i, opt) in options.iter().enumerate() {
        buckets[act_build_bucket(opt)].push(i);
    }
    let mut chosen: Vec<usize> = Vec::with_capacity(
        options
            .len()
            .min(N_BUILD_BUCKETS.saturating_mul(per_bucket_k)),
    );
    for b in &mut buckets {
        if b.is_empty() {
            continue;
        }
        b.sort_by(|&a, &c| priors[c].total_cmp(&priors[a]).then_with(|| a.cmp(&c)));
        chosen.extend(b.iter().copied().take(per_bucket_k));
    }
    chosen.sort_by(|&a, &c| priors[c].total_cmp(&priors[a]).then_with(|| a.cmp(&c)));
    chosen.truncate(max_total);
    chosen
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum CandSig {
    Build(BuildVerb, BuildingKind, Option<u8>),
    TurnAct(bool, ActionKind), // (is_xtoken, action)
    SubCard(u8, CardId),
    SubFolder(u8, u8),
    SubWord(u8, u8),
    Other(u8),
}

fn turn_sig(opt: &ActionKey) -> CandSig {
    match *opt {
        ActionKey::Act { action, .. } => CandSig::TurnAct(false, action),
        ActionKey::XToken(action) => CandSig::TurnAct(true, action),
        ActionKey::UseTrackTile(t) => CandSig::SubWord(1, t as u8),
        _ => CandSig::Other(0),
    }
}

fn sub_sig(opt: &ActionKey) -> CandSig {
    match *opt {
        ActionKey::AnimalPlay { verb, target, .. } => match target {
            ProjectTarget::Card(c) => CandSig::SubCard(verb as u8, c),
            ProjectTarget::Folder(f) => CandSig::SubFolder(verb as u8, f),
        },
        ActionKey::ProjectSupport { verb, target, .. } => match target {
            ProjectTarget::Card(c) => CandSig::SubCard(20 + (verb as u8), c),
            ProjectTarget::Folder(f) => CandSig::SubFolder(20 + (verb as u8), f),
        },
        ActionKey::SponsorPlay { card, .. } => CandSig::SubCard(40, card),
        ActionKey::SponsorPlayDisplay { folder, .. } => CandSig::SubFolder(41, folder),
        ActionKey::PartnerZoo { continent, .. } => CandSig::SubWord(50, continent as u8),
        ActionKey::University { uni, .. } => CandSig::SubWord(51, uni as u8),
        ActionKey::AssocReputation { .. } => CandSig::Other(52),
        ActionKey::HireWorker { .. } => CandSig::Other(53),
        ActionKey::Donate => CandSig::Other(54),
        ActionKey::Determination => CandSig::Other(55),
        ActionKey::TakeCardInstead => CandSig::Other(56),
        ActionKey::Deck => CandSig::Other(57),
        ActionKey::Display(f) => CandSig::SubFolder(58, f),
        ActionKey::Snap(f) => CandSig::SubFolder(59, f),
        ActionKey::SnapTwo(a, _) => CandSig::SubFolder(60, a),
        ActionKey::TakeSmall(f) => CandSig::SubFolder(61, f),
        ActionKey::Break => CandSig::Other(62),
        ActionKey::Done => CandSig::Other(63),
        ActionKey::Skip => CandSig::Other(64),
        ActionKey::UseTrackTile(t) => CandSig::SubWord(65, t as u8),
        _ => CandSig::Other(255),
    }
}

/// Exact match to `arknova/rl/play.py:_select_candidates`.
pub fn select_endgame_candidates(
    state: &GameState,
    options: &[ActionKey],
    probs: &[f32],
) -> (Vec<usize>, &'static str) {
    let n = options.len();
    let mut ranked: Vec<usize> = (0..n).collect();
    ranked.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));

    let frame = state.stack.last().expect("empty stack");
    match frame {
        Frame::SetupKeep { .. } | Frame::ActionDraft { .. } => {
            ranked.truncate(16.min(n));
            (ranked, "setup")
        }
        Frame::Upgrade { .. } | Frame::UpgradeOrWorker { .. } => {
            ranked.truncate(6.min(n));
            (ranked, "upgrade")
        }
        Frame::ActBuild { .. } => {
            let mut seen: SmallVec<[CandSig; 16]> = SmallVec::new();
            let mut cands = Vec::with_capacity(6);
            for &i in &ranked {
                let sig = match options[i] {
                    ActionKey::Build {
                        verb, kind, size, ..
                    } => CandSig::Build(
                        verb,
                        kind,
                        if verb == BuildVerb::Build && kind == BuildingKind::Enclosure {
                            Some(size)
                        } else {
                            None
                        },
                    ),
                    ActionKey::UseTrackTile(t) => CandSig::SubWord(1, t as u8),
                    ActionKey::Done => CandSig::Other(1),
                    _ => CandSig::Other(2),
                };
                if !seen.contains(&sig) {
                    seen.push(sig);
                    cands.push(i);
                    if cands.len() >= 6 {
                        break;
                    }
                }
            }
            let mode = if cands.len() <= 1 { "fast" } else { "build" };
            (cands, mode)
        }
        Frame::Turn { .. } => {
            let mut seen: SmallVec<[CandSig; 12]> = SmallVec::new();
            let mut cands = Vec::with_capacity(10);
            for &i in &ranked {
                let sig = turn_sig(&options[i]);
                if !seen.contains(&sig) {
                    seen.push(sig);
                    cands.push(i);
                }
            }
            for &i in &ranked {
                if cands.len() >= 10 {
                    break;
                }
                if !cands.contains(&i) {
                    cands.push(i);
                }
            }
            cands.truncate(10);
            let mode = if cands.len() <= 1 { "fast" } else { "turn" };
            (cands, mode)
        }
        Frame::ActAnimals { .. }
        | Frame::ActAssociation { .. }
        | Frame::ActSponsors { .. }
        | Frame::ActCards { .. } => {
            let mut seen: SmallVec<[CandSig; 12]> = SmallVec::new();
            let mut cands = Vec::with_capacity(8);
            for &i in &ranked {
                let sig = sub_sig(&options[i]);
                if !seen.contains(&sig) {
                    seen.push(sig);
                    cands.push(i);
                    if cands.len() >= 8 {
                        break;
                    }
                }
            }
            let mode = if cands.len() <= 1 { "fast" } else { "sub" };
            (cands, mode)
        }
        _ => {
            ranked.truncate(6.min(n));
            let mode = if ranked.len() <= 1 { "fast" } else { "sub" };
            (ranked, mode)
        }
    }
}


/// 100% Exact 25-Map Full-Mechanical Signature for `ActBuild` Root Candidate Deduplication (`E2b`).
///
/// Two placements of a building collide ONLY if EVERY single immediate reward, terrain/build2/border
/// attribute, water/rock/kiosk/pavilion/existing-building adjacency, ALL 9 map-specific special masks,
/// ALL 4 regional masks (`plan13`), ALL 5 continent masks (`plan9`), `plan14` lagoon water adjacency,
/// newly banned kiosk footprint, exact 58-bit local empty-neighbor frontier mask, AND remaining empty
/// connected-component size multiset are 100% identical. Any mechanical difference guarantees distinct keys!
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BuildExactSig {
    pub verb: BuildVerb,
    pub kind: BuildingKind,
    pub size: u8,
    /// Exact sorted multiset of covered `PlacementBonus` discriminants (`<= 5` cells).
    pub bonuses: SmallVec<[u8; 5]>,
    /// Exact terrain / `build2_only` (`plan3/3a`) / border (`plan4/4a`) coverage counts.
    pub cov_water: u8,
    pub cov_rock: u8,
    pub cov_build2: u8,
    pub cov_border: u8,
    /// Exact adjacency counts to water (incl. tunnel water), rock, and map border.
    pub adj_water: u8,
    pub adj_rock: u8,
    pub adj_border: u8,
    /// Exact count of covered cells already inside `zoo.kiosk_ban_mask` (distance-2 from existing
    /// kiosks — mechanically affects remaining future kiosk placements!).
    pub cov_kiosk_ban: u8,
    /// Exact bitmask of existing zoo buildings adjacent to `cells` (distinguishes every kiosk,
    /// pavilion, enclosure, and sponsor building, up to 64 buildings without truncation!).
    pub adj_existing_bldgs: u64,
    pub adj_kiosks: u8,
    pub adj_pavilions: u8,
    /// Exact 9 map-specific special cell masks: coverage counts & adjacency counts.
    pub special_cov: [u8; 9],
    pub special_adj: [u8; 9],
    /// Exact 4 map region masks (`plan13` N/E/S/W & expansion regions): coverage counts.
    pub region_cov: [u8; 4],
    /// Exact 5 continent area masks (`plan9` Geographical Zoo): coverage counts.
    pub continent_cov: [u8; 5],
    /// Exact adjacency count to `zoo.tunnel_water_mask` (`plan14` lagoon / tunnel water).
    pub adj_tunnel_water: u8,
    /// Exact bitmask of currently empty plain cells newly banned for future Kiosks (if `Kiosk`).
    pub new_kiosk_ban_empty: u64,
    /// Exact 58-bit local connected empty-neighbor frontier mask (`nbrs & empty_plain`).
    pub local_empty_nbr_mask: u64,
    /// Exact sorted connected-component sizes of remaining empty buildable plain cells (`empty_plain & !cells`).
    pub rem_empty_comp_sizes: SmallVec<[u8; 8]>,
}

#[inline]
fn connected_comp_sizes(mut rem: u64, nbr_mask: &[u64; arknova_core::ids::N_CELLS]) -> SmallVec<[u8; 8]> {
    let mut comps: SmallVec<[u8; 8]> = SmallVec::new();
    while rem != 0 {
        let seed_bit = 1u64 << rem.trailing_zeros();
        let mut comp = seed_bit;
        let mut frontier = seed_bit;
        rem &= !seed_bit;
        while frontier != 0 {
            let mut next_f = 0u64;
            let mut f = frontier;
            while f != 0 {
                let c = f.trailing_zeros() as usize;
                f &= f - 1;
                next_f |= nbr_mask[c] & rem;
            }
            comp |= next_f;
            rem &= !next_f;
            frontier = next_f;
        }
        comps.push(comp.count_ones() as u8);
    }
    comps.sort_unstable();
    comps
}

/// Compute the 100% exact 25-map full-mechanical signature of an `ActionKey::Build` option.
/// Returns `None` for non-`Build` options (`Done`, `Skip`, `UseTrackTile`, etc.), which are NEVER deduped.
pub fn build_exact_sig(
    state: &GameState,
    actor: u8,
    opt: &ActionKey,
    data: &GameData,
) -> Option<BuildExactSig> {
    let ActionKey::Build {
        verb,
        kind,
        size,
        cells,
    } = *opt
    else {
        return None;
    };
    let pl = &state.players[actor as usize];
    let zoo = &pl.zoo;
    let mdef = data.map(zoo.map_id);
    let bits = &mdef.bits;

    let mut bonuses: SmallVec<[u8; 5]> = SmallVec::new();
    let mut nbrs = 0u64;
    let mut kiosk_excl_union = 0u64;
    let mut tmp = cells;
    while tmp != 0 {
        let c = tmp.trailing_zeros() as usize;
        tmp &= tmp - 1;
        if let Some(b) = mdef.cells[c].bonus {
            bonuses.push(b as u8);
        }
        nbrs |= bits.nbr_mask[c];
        if kind == BuildingKind::Kiosk {
            kiosk_excl_union |= bits.kiosk_excl[c];
        }
    }
    bonuses.sort_unstable();
    nbrs &= !cells;

    let water_all = bits.water_mask | zoo.tunnel_water_mask;
    let cov_water = (cells & water_all).count_ones() as u8;
    let cov_rock = (cells & bits.rock_mask).count_ones() as u8;
    let cov_build2 = (cells & bits.build2_mask).count_ones() as u8;
    let cov_border = (cells & bits.border_mask).count_ones() as u8;
    let cov_kiosk_ban = (cells & zoo.kiosk_ban_mask).count_ones() as u8;

    let adj_water = (nbrs & water_all).count_ones() as u8;
    let adj_rock = (nbrs & bits.rock_mask).count_ones() as u8;
    let adj_border = (nbrs & bits.border_mask).count_ones() as u8;
    let adj_tunnel_water = (nbrs & zoo.tunnel_water_mask).count_ones() as u8;

    let mut adj_existing_bldgs = 0u64;
    let mut adj_kiosks = 0u8;
    let mut adj_pavilions = 0u8;
    for (bi, b) in zoo.buildings.iter().enumerate() {
        if (b.cells & nbrs) != 0 {
            if bi < 64 {
                adj_existing_bldgs |= 1u64 << bi;
            }
            match b.kind {
                BuildingKind::Kiosk => adj_kiosks = adj_kiosks.saturating_add(1),
                BuildingKind::Pavilion => adj_pavilions = adj_pavilions.saturating_add(1),
                _ => {}
            }
        }
    }

    let specials = [
        mdef.obs_tower_mask,
        mdef.outdoor_area_mask,
        mdef.harbor_act_mask,
        mdef.restaurant_mask,
        mdef.restaurant_adj_mask,
        mdef.institute_act_mask,
        mdef.ice_cream_mask,
        mdef.hollywood_mask,
        mdef.ai_markers_mask,
    ];
    let mut special_cov = [0u8; 9];
    let mut special_adj = [0u8; 9];
    for i in 0..9 {
        let sm = specials[i];
        if sm != 0 {
            special_cov[i] = (cells & sm).count_ones() as u8;
            special_adj[i] = (nbrs & sm).count_ones() as u8;
        }
    }

    let mut region_cov = [0u8; 4];
    for (ri, rdef) in mdef.regions.iter().take(4).enumerate() {
        region_cov[ri] = (cells & rdef.cells_mask).count_ones() as u8;
    }

    let mut continent_cov = [0u8; 5];
    if mdef.has_continent_areas {
        for ci in 0..5 {
            continent_cov[ci] = (cells & mdef.continent_areas[ci]).count_ones() as u8;
        }
    }

    let empty_plain = bits.plain_mask & !zoo.occ_mask;
    let rem_empty = empty_plain & !cells;
    let local_empty_nbr_mask = nbrs & rem_empty;
    let new_kiosk_ban_empty = if kind == BuildingKind::Kiosk {
        (kiosk_excl_union & !zoo.kiosk_ban_mask) & rem_empty
    } else {
        0u64
    };
    let rem_empty_comp_sizes = connected_comp_sizes(rem_empty, &bits.nbr_mask);

    Some(BuildExactSig {
        verb,
        kind,
        size,
        bonuses,
        cov_water,
        cov_rock,
        cov_build2,
        cov_border,
        adj_water,
        adj_rock,
        adj_border,
        cov_kiosk_ban,
        adj_existing_bldgs,
        adj_kiosks,
        adj_pavilions,
        special_cov,
        special_adj,
        region_cov,
        continent_cov,
        adj_tunnel_water,
        new_kiosk_ban_empty,
        local_empty_nbr_mask,
        rem_empty_comp_sizes,
    })
}

/// Deduplicate `ActBuild` root options by 100% exact 25-map full-mechanical signature,
/// keeping strictly the highest-prior representative per equivalence class.
/// Non-`Build` options are ALWAYS retained. Returns `(kept_indices_prior_desc, removed_count)`.
pub fn dedup_build_options_exact(
    state: &GameState,
    actor: u8,
    options: &[ActionKey],
    priors: &[f32],
    data: &GameData,
) -> (Vec<usize>, usize) {
    debug_assert_eq!(options.len(), priors.len());
    let mut ranked: Vec<usize> = (0..options.len()).collect();
    ranked.sort_by(|&a, &b| priors[b].total_cmp(&priors[a]).then_with(|| a.cmp(&b)));
    let mut seen: HashSet<BuildExactSig> = HashSet::with_capacity(ranked.len());
    let mut kept: Vec<usize> = Vec::with_capacity(ranked.len());
    let mut removed = 0usize;
    for idx in ranked {
        match build_exact_sig(state, actor, &options[idx], data) {
            Some(sig) => {
                if seen.insert(sig) {
                    kept.push(idx);
                } else {
                    removed += 1;
                }
            }
            None => kept.push(idx),
        }
    }
    (kept, removed)
}

/// `E2b` `ActBuild` Root Candidate Selector:
/// - Optional 100% exact 25-map full-mechanical signature deduplication (`use_exact_dedup`).
/// - Optional **Top-2 Global Prior + Cross-Bucket Stratified Fill** (`use_top2_strat`), ensuring
///   two strong placements of the SAME building kind always compete head-to-head while remaining
///   slots cover distinct `build_option_categories` buckets.
///
/// Returns `(selected_option_indices, dedup_removed_count)`.
#[allow(clippy::too_many_arguments)]
pub fn select_v5_build_candidates(
    state: &GameState,
    actor: u8,
    options: &[ActionKey],
    priors: &[f32],
    max_c: usize,
    min_cand_prob: f32,
    use_top2_strat: bool,
    use_exact_dedup: bool,
    data: &GameData,
) -> (Vec<usize>, usize) {
    select_v5_build_candidates_k(
        state,
        actor,
        options,
        priors,
        max_c,
        min_cand_prob,
        use_top2_strat,
        use_exact_dedup,
        1,
        data,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn select_v5_build_candidates_k(
    state: &GameState,
    actor: u8,
    options: &[ActionKey],
    priors: &[f32],
    max_c: usize,
    min_cand_prob: f32,
    use_top2_strat: bool,
    use_exact_dedup: bool,
    per_bucket_k: usize,
    data: &GameData,
) -> (Vec<usize>, usize) {
    let n_opts = options.len();
    let (pool_ranked, dedup_removed) = if use_exact_dedup {
        dedup_build_options_exact(state, actor, options, priors, data)
    } else {
        let mut all: Vec<usize> = (0..n_opts).collect();
        all.sort_by(|&a, &b| priors[b].total_cmp(&priors[a]).then_with(|| a.cmp(&b)));
        (all, 0)
    };

    if pool_ranked.is_empty() {
        return (Vec::new(), dedup_removed);
    }

    let prob_floor = min_cand_prob * 0.5;
    let mut selected: Vec<usize> = Vec::with_capacity(max_c.min(pool_ranked.len()));

    if use_top2_strat {
        // 1. Always take Top-2 global prior candidates (head-to-head even within the same bucket!)
        for &idx in pool_ranked.iter().take(2.min(max_c)) {
            if selected.is_empty() || priors[idx] >= prob_floor || selected.len() < 2 {
                selected.push(idx);
            }
        }
        // 2. Fill remaining slots up to `max_c` with highest-prior representative from distinct buckets
        let mut used_buckets = [false; N_BUILD_BUCKETS];
        for &idx in &selected {
            used_buckets[act_build_bucket(&options[idx])] = true;
        }
        for &idx in &pool_ranked {
            if selected.len() >= max_c {
                break;
            }
            if selected.contains(&idx) || priors[idx] < prob_floor {
                continue;
            }
            let bkt = act_build_bucket(&options[idx]);
            if !used_buckets[bkt] {
                used_buckets[bkt] = true;
                selected.push(idx);
            }
        }
        // 3. If slots remain and high-prior options exist above floor, top up in global prior order
        for &idx in &pool_ranked {
            if selected.len() >= max_c {
                break;
            }
            if !selected.contains(&idx) && priors[idx] >= prob_floor {
                selected.push(idx);
            }
        }
    } else {
        // Configurable per-bucket stratification (`per_bucket_k >= 1`) over `pool_ranked`
        let k_per = per_bucket_k.max(1);
        let mut buckets: [Vec<usize>; N_BUILD_BUCKETS] = std::array::from_fn(|_| Vec::new());
        for &idx in &pool_ranked {
            buckets[act_build_bucket(&options[idx])].push(idx);
        }
        'rank_loop: for rank in 0..k_per {
            let mut tier: SmallVec<[usize; N_BUILD_BUCKETS]> = SmallVec::new();
            for b in &buckets {
                if rank < b.len() {
                    tier.push(b[rank]);
                }
            }
            tier.sort_by(|&a, &b| priors[b].total_cmp(&priors[a]).then_with(|| a.cmp(&b)));
            for idx in tier {
                if selected.len() >= max_c {
                    break 'rank_loop;
                }
                if priors[idx] >= prob_floor {
                    selected.push(idx);
                }
            }
        }
        if selected.len() < 2 {
            selected = pool_ranked.iter().copied().take(2.min(pool_ranked.len())).collect();
        }
    }

    (selected, dedup_removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arknova_core::data::game_data;
    use arknova_core::engine;
    use arknova_core::ids::MapId;

    #[test]
    fn build_exact_sig_never_merges_mechanically_distinct_cells_across_25_maps() {
        let data = game_data();
        let all_maps = [
            MapId::Map0,
            MapId::PlanA,
            MapId::Plan1,
            MapId::Plan1a,
            MapId::Plan2,
            MapId::Plan2a,
            MapId::Plan3,
            MapId::Plan3a,
            MapId::Plan4,
            MapId::Plan4a,
            MapId::Plan5,
            MapId::Plan5a,
            MapId::Plan6,
            MapId::Plan6a,
            MapId::Plan7,
            MapId::Plan7a,
            MapId::Plan8,
            MapId::Plan8a,
            MapId::Plant1,
            MapId::Plan9,
            MapId::Plan10,
            MapId::Plan11,
            MapId::Plan12,
            MapId::Plan13,
            MapId::Plan14,
        ];
        for mid in all_maps {
            let st = engine::new_game_with_map(20269901, mid, data, false);
            let mdef = data.map(mid);
            let bits = &mdef.bits;
            let empty_plain = bits.plain_mask & !st.players[0].zoo.occ_mask;
            // Collect all single-hex Pavilion placements on empty plain cells
            let mut opts: Vec<ActionKey> = Vec::new();
            let mut tmp = empty_plain;
            while tmp != 0 {
                let c = tmp.trailing_zeros() as usize;
                tmp &= tmp - 1;
                opts.push(ActionKey::Build {
                    verb: BuildVerb::Build,
                    kind: BuildingKind::Pavilion,
                    size: 1,
                    cells: 1u64 << c,
                });
            }
            let sigs: Vec<BuildExactSig> = opts
                .iter()
                .map(|o| build_exact_sig(&st, 0, o, data).unwrap())
                .collect();
            // Pairwise check: ANY two cells that collide MUST have identical bonus, build2, border,
            // water_adj, rock_adj, all 9 special masks, all 4 regions, all 5 continents, AND identical
            // empty-neighbor mask (`local_empty_nbr_mask`)!
            for i in 0..opts.len() {
                for j in (i + 1)..opts.len() {
                    if sigs[i] == sigs[j] {
                        let ActionKey::Build { cells: ci, .. } = opts[i] else {
                            unreachable!()
                        };
                        let ActionKey::Build { cells: cj, .. } = opts[j] else {
                            unreachable!()
                        };
                        let idx_i = ci.trailing_zeros() as usize;
                        let idx_j = cj.trailing_zeros() as usize;
                        assert_eq!(mdef.cells[idx_i].bonus, mdef.cells[idx_j].bonus, "map={mid:?}");
                        assert_eq!(mdef.cells[idx_i].build2_only, mdef.cells[idx_j].build2_only, "map={mid:?}");
                        assert_eq!(
                            (ci & bits.border_mask) != 0,
                            (cj & bits.border_mask) != 0,
                            "map={mid:?}"
                        );
                        for rdef in &mdef.regions {
                            assert_eq!(
                                (ci & rdef.cells_mask) != 0,
                                (cj & rdef.cells_mask) != 0,
                                "region mismatch on map={mid:?}"
                            );
                        }
                        if mdef.has_continent_areas {
                            for &cm in &mdef.continent_areas {
                                assert_eq!(
                                    (ci & cm) != 0,
                                    (cj & cm) != 0,
                                    "continent mismatch on map={mid:?}"
                                );
                            }
                        }
                        for &sm in &[
                            mdef.obs_tower_mask,
                            mdef.outdoor_area_mask,
                            mdef.harbor_act_mask,
                            mdef.restaurant_mask,
                            mdef.restaurant_adj_mask,
                            mdef.institute_act_mask,
                            mdef.ice_cream_mask,
                            mdef.hollywood_mask,
                            mdef.ai_markers_mask,
                        ] {
                            assert_eq!((ci & sm) != 0, (cj & sm) != 0, "special mask mismatch on map={mid:?}");
                        }
                        assert_eq!(
                            (ci & st.players[0].zoo.kiosk_ban_mask) != 0,
                            (cj & st.players[0].zoo.kiosk_ban_mask) != 0,
                            "kiosk_ban_mask mismatch on map={mid:?}"
                        );
                        assert_eq!(
                            bits.nbr_mask[idx_i] & (empty_plain & !ci),
                            bits.nbr_mask[idx_j] & (empty_plain & !cj),
                            "local empty nbr mask mismatch on map={mid:?}"
                        );
                    }
                }
            }
        }
        // Explicit distance-2 kiosk_ban_mask check: placing a Kiosk distinguishes cov_kiosk_ban=1 vs 0!
        let mut st_k = engine::new_game_with_map(20269901, MapId::Map0, data, false);
        let mdef = data.map(MapId::Map0);
        let k_cell = mdef.bits.plain_mask.trailing_zeros() as usize;
        let _ = st_k.players[0]
            .zoo
            .place(mdef, BuildingKind::Kiosk, 1, 1u64 << k_cell, CardId::NONE);
        let ban_only = (st_k.players[0].zoo.kiosk_ban_mask & mdef.bits.plain_mask)
            & !st_k.players[0].zoo.occ_mask
            & !mdef.bits.nbr_mask[k_cell];
        let unbanned = (mdef.bits.plain_mask & !st_k.players[0].zoo.occ_mask)
            & !st_k.players[0].zoo.kiosk_ban_mask;
        assert!(ban_only != 0 && unbanned != 0);
        let c_ban = 1u64 << ban_only.trailing_zeros();
        let c_ok = 1u64 << unbanned.trailing_zeros();
        let s_ban = build_exact_sig(
            &st_k,
            0,
            &ActionKey::Build {
                verb: BuildVerb::Build,
                kind: BuildingKind::Pavilion,
                size: 1,
                cells: c_ban,
            },
            data,
        )
        .unwrap();
        let s_ok = build_exact_sig(
            &st_k,
            0,
            &ActionKey::Build {
                verb: BuildVerb::Build,
                kind: BuildingKind::Pavilion,
                size: 1,
                cells: c_ok,
            },
            data,
        )
        .unwrap();
        assert_eq!(s_ban.cov_kiosk_ban, 1);
        assert_eq!(s_ok.cov_kiosk_ban, 0);
        assert_ne!(s_ban, s_ok);
    }

    #[test]
    fn build_top2_strat_preserves_top2_same_bucket_plus_cross_bucket() {
        let data = game_data();
        let st = engine::new_game_with_map(20269901, MapId::Map0, data, false);
        let mdef = data.map(MapId::Map0);
        let empty = mdef.bits.plain_mask & !st.players[0].zoo.occ_mask;
        let mut cells: Vec<u64> = Vec::new();
        let mut tmp = empty;
        while tmp != 0 && cells.len() < 5 {
            let c = tmp.trailing_zeros() as usize;
            tmp &= tmp - 1;
            cells.push(1u64 << c);
        }
        // Options 0, 1: TWO high-prior Pavilions (bucket 0); Option 2: Kiosk (bucket 1); Option 3: Enc1 (bucket 2); Option 4: Done (bucket 12)
        let opts = vec![
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Pavilion, size: 1, cells: cells[0] },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Pavilion, size: 1, cells: cells[1] },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Kiosk, size: 1, cells: cells[2] },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Enclosure, size: 1, cells: cells[3] },
            ActionKey::Done,
        ];
        let priors = vec![0.42, 0.35, 0.12, 0.08, 0.03];
        // v4.3 per_bucket=1 with max_c=3 DROPS option 1 (2nd Pavilion, p=0.35)!
        let (v43_sel, _) = select_v5_build_candidates(&st, 0, &opts, &priors, 3, 0.008, false, false, data);
        assert!(!v43_sel.contains(&1), "v4.3 per_bucket=1 excludes 2nd same-bucket option");
        // v5 Top-2 + Strat with max_c=3 KEEPS BOTH top-2 Pavilions (0, 1) AND cross-bucket Kiosk (2)!
        let (v5_sel, _) = select_v5_build_candidates(&st, 0, &opts, &priors, 3, 0.008, true, true, data);
        assert_eq!(v5_sel, vec![0, 1, 2]);
    }

    #[test]
    fn rt73_build_per_bucket_ge2_does_not_starve_high_prior_second_site() {
        // Exact RT-73 reproduction:
        // Bucket 0 (Pavilion) has global #1 (0.45) and global #2 (0.35), plus #7 (0.02);
        // Buckets 1..4 have tiny priors [0.06, 0.05, 0.04, 0.03].
        // With `max_total = 4`:
        // - `per_bucket_k == 1` preserves exact legacy top-1-per-bucket order: [0, 2, 3, 4]
        // - `per_bucket_k == 2` MUST select 0.35 (idx 1) at #2: [0, 1, 2, 3], while still capping bucket 0 at 2.
        let opts = vec![
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Pavilion, size: 1, cells: 1 << 0 },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Pavilion, size: 1, cells: 1 << 1 },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Kiosk, size: 1, cells: 1 << 2 },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Enclosure, size: 1, cells: 1 << 3 },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Enclosure, size: 2, cells: 0b11 << 4 },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Enclosure, size: 3, cells: 0b111 << 6 },
            ActionKey::Build { verb: BuildVerb::Build, kind: BuildingKind::Pavilion, size: 1, cells: 1 << 9 },
        ];
        let priors = vec![0.45f32, 0.35, 0.06, 0.05, 0.04, 0.03, 0.02];

        let sel1 = stratified_build_candidates_prior_merged(&opts, &priors, 1, 4);
        let sel1_legacy = stratified_build_candidates(&opts, &priors, 1, 4);
        assert_eq!(sel1, vec![0, 2, 3, 4]);
        assert_eq!(sel1, sel1_legacy, "per_bucket_k==1 must match legacy order bit-identically");

        let sel2 = stratified_build_candidates_prior_merged(&opts, &priors, 2, 4);
        assert_eq!(sel2, vec![0, 1, 2, 3]);

        // Even if bucket 0 had a 3rd high-prior placement (0.30), per_bucket_k=2 caps bucket 0 at 2 sites!
        let priors_cap = vec![0.45f32, 0.35, 0.06, 0.05, 0.04, 0.03, 0.30];
        let sel2_cap = stratified_build_candidates_prior_merged(&opts, &priors_cap, 2, 4);
        assert_eq!(sel2_cap, vec![0, 1, 2, 3]);
    }
}
