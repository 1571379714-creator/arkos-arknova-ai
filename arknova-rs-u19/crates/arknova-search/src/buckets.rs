//! `act_build` 13-bucket stratification (exact mirror of `model.py::build_option_categories`)
//! and candidate selection helpers shared by `endgame` and `gumbel`.

use arknova_core::ids::{ActionKind, BuildingKind, CardId};
use arknova_core::state::{ActionKey, BuildVerb, Frame, GameState, ProjectTarget};
use smallvec::SmallVec;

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
