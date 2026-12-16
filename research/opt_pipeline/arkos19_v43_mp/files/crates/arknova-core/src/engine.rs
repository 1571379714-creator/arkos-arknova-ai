//! Core game setup, turn loop, extra actions, breaks, final scoring, and frame dispatch
//! (`arknova/engine.py` + choice/auto handlers from `effects.py`, `marine.py`, `abilities_basic.py`, `map_rules.py`).

use crate::abilities;
use crate::actions;
use crate::data::GameData;
use crate::draft;
use crate::effects as E;
use crate::ids::{
    ActionKind, AssocTask, BonusTile, BuildingKind, CardId, CardType, Continent, ContinentReward,
    Icon, LastAction, MapId, PlacementBonus, ResourceKind, Ruleset, TokenKind, University,
    WazaKind, MAX_PLAYERS, PROMO_ALL, PROMO_ARCADE, PROMO_DICE_TOWER_2024,
};
use crate::marine;
use crate::rng::GameRng;
use crate::scoring;
use crate::sponsors;
use crate::state::{
    ActionKey, BuildVerb, Frame, GameConfig, GameState, MarineEffectSource, Player,
    ProjectSlotOwner, TurnContext, TurnFlags,
};
use crate::tables as T;
use smallvec::{smallvec, SmallVec};
use std::collections::{HashMap, HashSet};

/// Start a new 2p Marine Worlds + Draft + Promo (`arcade`, `dice-tower-2024`) + `map0` game.
pub fn new_game(seed: u64, data: &GameData, use_py_rng: bool) -> GameState {
    new_game_with_map(seed, MapId::Map0, data, use_py_rng)
}

/// Start a new 2p Marine Worlds + Draft + Promo mirror same-map game on any of the 10 supported maps (`0/A/1a-8a`).
pub fn new_game_with_map(seed: u64, map_id: MapId, data: &GameData, use_py_rng: bool) -> GameState {
    new_game_with_seat_maps(seed, [map_id, map_id], data, use_py_rng)
}

/// Start a new 2p Marine Worlds + Draft + Promo game with independent per-seat maps (`seat_maps = [p0_map, p1_map]`).
pub fn new_game_with_seat_maps(
    seed: u64,
    seat_maps: [MapId; 2],
    data: &GameData,
    use_py_rng: bool,
) -> GameState {
    let cfg = GameConfig {
        n_players: 2,
        ruleset: Ruleset::Marine,
        marine_draft: true,
        peaceful: false,
        promo_packs: PROMO_ALL,
        seat_maps: smallvec![seat_maps[0], seat_maps[1]],
        merge_effect_choices: false,
    };
    new_game_with_config(seed, &cfg, data, use_py_rng)
}

/// Start a new 2–4p game with full ruleset, draft, peaceful, promo, and per-seat map configuration.
pub fn new_game_with_config(
    seed: u64,
    cfg: &GameConfig,
    data: &GameData,
    use_py_rng: bool,
) -> GameState {
    let n = cfg.n_players as usize;
    assert!((2..=MAX_PLAYERS).contains(&n), "n_players must be 2..=4, got {n}");
    assert_eq!(cfg.seat_maps.len(), n, "seat_maps len must equal n_players");
    let use_marine = cfg.ruleset == Ruleset::Marine;
    let use_draft = use_marine && cfg.marine_draft;

    let mut rng = if use_py_rng {
        GameRng::py_compat(seed)
    } else {
        GameRng::fast(seed)
    };

    // Exact RNG sequence matching `engine.py:45-62`
    let mut players: SmallVec<[Player; MAX_PLAYERS]> = SmallVec::new();
    for seat in 0..n {
        let slots = if use_draft {
            SmallVec::new()
        } else {
            let mut others = [
                ActionKind::Build,
                ActionKind::Cards,
                ActionKind::Association,
                ActionKind::Sponsors,
            ];
            rng.shuffle(&mut others);
            let mut s = SmallVec::new();
            s.push(ActionKind::Animals);
            s.extend_from_slice(&others);
            s
        };
        let mut pl = Player::new(seat as u8, slots);
        pl.is_marine = use_marine;
        let mid = cfg.seat_maps[seat];
        let map_def = data.map(mid);
        pl.zoo.map_id = mid;
        pl.zoo.marine = use_marine || !mid.has_base_board();
        let prebuilt_slice = if !use_marine && mid.has_base_board() {
            &map_def.base_prebuilt
        } else {
            &map_def.prebuilt
        };
        for &(kind, size, cells_mask) in prebuilt_slice {
            let _ = pl.zoo.place(map_def, kind, size, cells_mask, CardId::NONE);
        }
        players.push(pl);
    }

    let deck_base = if use_marine {
        &data.initial_marine_deck_base
    } else {
        &data.initial_base_deck
    };
    let mut deck = Vec::with_capacity(deck_base.len() + data.initial_promo_deck_cards.len());
    deck.extend_from_slice(deck_base);
    let mut promo_cards: SmallVec<[CardId; 4]> = SmallVec::new();
    if (cfg.promo_packs & PROMO_ARCADE) != 0 {
        promo_cards.extend_from_slice(&data.promo_arcade_cards);
    }
    if (cfg.promo_packs & PROMO_DICE_TOWER_2024) != 0 {
        promo_cards.extend_from_slice(&data.promo_dice_tower_cards);
    }
    promo_cards.sort_by_key(|&c| data.lex_rank(c));
    deck.extend_from_slice(&promo_cards);
    rng.shuffle(&mut deck);

    let mut final_deck = if use_marine {
        data.initial_final_deck.clone()
    } else {
        data.initial_base_final_deck.clone()
    };
    let mut base = if use_marine {
        data.initial_base_projects.clone()
    } else {
        data.initial_base_projects_base.clone()
    };

    let mut state = GameState {
        ruleset: cfg.ruleset,
        draft_enabled: use_draft,
        peaceful: cfg.peaceful,
        promo_packs: cfg.promo_packs,
        seat_maps: cfg.seat_maps.clone(),
        players,
        rng,
        current: 0,
        deck,
        discard: Vec::new(),
        display: [None; T::DISPLAY_SIZE],
        display_marks: SmallVec::new(),
        final_deck: Vec::new(),
        final_discard: Vec::new(),
        break_pos: 0,
        break_by: None,
        base_projects: SmallVec::new(),
        base_project_deck: SmallVec::new(),
        borrowed: None,
        projects: SmallVec::new(),
        project_tokens: SmallVec::new(),
        donations: 0,
        partner_zoos_available: 0b1_1111,
        universities_available: University::Hand.bit()
            | University::Science2.bit()
            | University::ScienceRep.bit(),
        animal_university_taken: false,
        bonus_tiles_5: SmallVec::new(),
        bonus_tiles_8: SmallVec::new(),
        bonus_tiles_15: SmallVec::new(),
        final_card_discarded: false,
        end_by: None,
        final_turns: None,
        over: false,
        scores: None,
        action_draft: None,
        merge_effect_choices: cfg.merge_effect_choices,
        turn: None,
        turn_flags: TurnFlags::default(),
        stack: Vec::with_capacity(16),
        marine_collector: None,
        probing_venom: false,
        probe_venom_unpaid: false,
    };

    // Exact RNG sequence matching `engine.py:84-106`
    E::refill_display(&mut state, true, data);
    state.rng.shuffle(&mut final_deck);
    state.final_deck = final_deck;

    state.rng.shuffle(&mut base);
    let n_bp = T::base_projects(n);
    state.base_projects.extend_from_slice(&base[..n_bp]);
    state.base_project_deck.extend_from_slice(&base[n_bp..]);
    for (idx, &pid) in state.base_projects.clone().iter().enumerate() {
        state.init_project_tokens(pid);
        if n == 2 {
            state.set_project_token(pid, (idx + 1) as u8, ProjectSlotOwner::Blocked);
        }
    }

    if use_marine {
        let mut tiles = BonusTile::ALL_MARINE_SORTED.to_vec();
        state.rng.shuffle(&mut tiles);
        state.bonus_tiles_5.extend_from_slice(&tiles[0..2]);
        state.bonus_tiles_8.extend_from_slice(&tiles[2..4]);
        state.bonus_tiles_15.push(tiles[4]);
    } else {
        let mut tiles = BonusTile::ALL_BASE_SORTED.to_vec();
        state.rng.shuffle(&mut tiles);
        state.bonus_tiles_5.extend_from_slice(&tiles[0..2]);
        state.bonus_tiles_8.extend_from_slice(&tiles[2..4]);
    }

    if use_draft {
        draft::begin(&mut state);
    } else {
        personal_setup(&mut state, data);
    }
    state
}

#[inline]
pub fn to_move(state: &GameState) -> u8 {
    state.stack.last().expect("empty stack in to_move").player()
}

pub fn offer_extra_action(
    state: &mut GameState,
    p: u8,
    actions_slice: &[ActionKind],
    owner: Option<u8>,
    optional: bool,
) {
    let mut acts = SmallVec::new();
    acts.extend_from_slice(actions_slice);
    let frame = Frame::ExtraAction {
        player: p,
        owner: owner.unwrap_or(p),
        actions: acts,
        optional,
        borrowed_take_x: false,
    };
    if let Some(ref mut turn) = state.turn {
        turn.after.push(frame);
    } else {
        state.push(frame);
    }
}

fn held_track_options(state: &GameState, frame: &Frame) -> SmallVec<[ActionKey; 2]> {
    let mut out = SmallVec::new();
    if !state.is_marine() || frame.player() != state.current {
        return out;
    }
    if state.stack.iter().any(|f| {
        matches!(
            f,
            Frame::Break { .. }
                | Frame::FinalScoring { .. }
                | Frame::SetupKeep { .. }
                | Frame::ActionDraft { .. }
                | Frame::SponsorBuilding { .. }
        )
    }) {
        return out;
    }
    let player = &state.players[frame.player() as usize];
    if player.has_track_tile(BonusTile::Sponsor) {
        out.push(ActionKey::UseTrackTile(BonusTile::Sponsor));
    }
    if player.has_track_tile(BonusTile::ExtraShift1) {
        out.push(ActionKey::UseTrackTile(BonusTile::ExtraShift1));
    }
    out
}

fn apply_held_track(state: &mut GameState, p: u8, tile: BonusTile) {
    state.players[p as usize].mark_track_tile_used(tile);
    if tile == BonusTile::Sponsor {
        state.push(Frame::PaidSponsor {
            player: p,
            token_card: None,
            free_people: false,
        });
    } else {
        E::offer_return_worker(state, p);
    }
}

pub fn legal_options(state: &GameState, data: &GameData) -> Vec<ActionKey> {
    legal_options_inner(state, true, data)
}

fn harbor_leaves_options(state: &GameState, frame: &Frame, cid: CardId, data: &GameData) -> bool {
    if matches!(frame, Frame::DiscardHand { .. }) {
        return true;
    }
    let base_opts = legal_options_inner(state, false, data);
    if !base_opts.iter().any(|o| o.mentions_card(cid)) {
        return true;
    }
    let p = frame.player() as usize;
    let mut tmp = state.clone();
    if let Some(pos) = tmp.players[p].hand.iter().position(|&c| c == cid) {
        tmp.players[p].hand.remove(pos);
    }
    let top = tmp.stack.last().unwrap().clone();
    let mut rem = choice_options(&tmp, &top, data);
    match top {
        Frame::ActAssociation { used: 0, .. } => {
            rem.retain(|o| !matches!(o, ActionKey::Done));
        }
        Frame::ActAnimals {
            played: 0,
            phase: crate::state::AnimalPhase::Play,
            ..
        } => {
            rem.retain(|o| !matches!(o, ActionKey::Done));
        }
        _ => {}
    }
    !rem.is_empty()
}

fn harbor_options(state: &GameState, frame: &Frame, data: &GameData) -> Vec<ActionKey> {
    let p = frame.player();
    if !E::harbor_active(state, p, data)
        || p != state.current
        || state.turn_flags.harbor_used
        || state.stack.iter().any(|f| {
            matches!(
                f,
                Frame::Break { .. }
                    | Frame::SetupKeep { .. }
                    | Frame::ActionDraft { .. }
                    | Frame::FinalScoring { .. }
                    | Frame::Sell { .. }
                    | Frame::TokenBreakOrder { .. }
            )
        })
    {
        return Vec::new();
    }
    let mut uniq: Vec<CardId> = state.players[p as usize].hand.clone();
    uniq.sort_by_key(|&c| data.lex_rank(c));
    uniq.dedup();
    uniq.into_iter()
        .filter(|&c| harbor_leaves_options(state, frame, c, data))
        .map(ActionKey::Harbor)
        .collect()
}

fn apply_harbor(state: &mut GameState, p: u8, cid: CardId, data: &GameData) {
    let player = &mut state.players[p as usize];
    if let Some(pos) = player.hand.iter().position(|&c| c == cid) {
        player.hand.remove(pos);
    }
    state.discard.push(cid);
    crate::public_events::emit_if(state.probing_venom, || {
        crate::public_events::PublicEvent::PublicLeaveHand {
            player: p,
            card: cid,
        }
    });
    state.turn_flags.harbor_used = true;
    E::gain(
        state,
        p,
        ResourceKind::Money,
        3,
        MarineEffectSource::Static("gain"),
        data,
    );
    if let Some(&Frame::DiscardHand {
        player: fp, limit, ..
    }) = state.stack.last()
    {
        if fp == p {
            let hlen = state.players[p as usize].hand.len();
            if hlen == 0 || limit.is_some_and(|l| hlen <= l) {
                state.stack.pop();
            }
        }
    }
}

fn return_stored_options(state: &GameState, frame: &Frame) -> SmallVec<[ActionKey; 3]> {
    let mut out = SmallVec::new();
    if state.stack.iter().any(|f| {
        matches!(
            f,
            Frame::SetupKeep { .. } | Frame::ActionDraft { .. } | Frame::FinalScoring { .. }
        )
    }) {
        return out;
    }
    for &cid in &state.players[frame.player() as usize].stored_cards {
        out.push(ActionKey::ReturnStored(cid));
    }
    out
}

fn apply_return_stored(state: &mut GameState, p: u8, cid: CardId) {
    let remaining_stored = {
        let pl = &mut state.players[p as usize];
        if let Some(pos) = pl.stored_cards.iter().position(|&c| c == cid) {
            pl.stored_cards.remove(pos);
        }
        pl.stored_cards.len() as u8
    };
    E::to_hand(state, p, cid, false);
    crate::public_events::emit_if(state.probing_venom, || {
        crate::public_events::PublicEvent::StoreCardReturn {
            player: p,
            remaining_stored,
        }
    });
}

pub fn legal_options_inner(state: &GameState, extras: bool, data: &GameData) -> Vec<ActionKey> {
    if state.over {
        return Vec::new();
    }
    let frame = state.stack.last().expect("empty stack in legal_options");
    let mut opts = choice_options(state, frame, data);
    if extras {
        opts.extend(held_track_options(state, frame));
        opts.extend(harbor_options(state, frame, data));
        opts.extend(return_stored_options(state, frame));
    }
    if state.is_marine() && !state.probing_venom {
        opts = filter_marine_venom(state, opts, data);
    }
    opts
}

// ---- Marine Venom lookahead filter (`engine.py:150-364`) --------------------

fn venom_probe_clone(state: &GameState, actor: u8, data: &GameData) -> GameState {
    let mut probe = state.clone();
    probe.probing_venom = true;
    probe.probe_venom_unpaid = false;
    let c401 = data.special.c401;
    let c001 = data.special.c001;
    probe.deck.fill(c401);
    probe.final_deck.fill(c001);
    for pl in &mut probe.players {
        if pl.idx != actor {
            for c in &mut pl.hand {
                if !pl.public_hand.contains(c) {
                    *c = c401;
                }
            }
            pl.final_cards.fill(c001);
        }
    }
    probe
}

fn venom_branch_rank(opt: &ActionKey) -> u32 {
    match opt {
        ActionKey::Done | ActionKey::Skip => 0,
        ActionKey::Build {
            verb: BuildVerb::Build,
            kind: BuildingKind::Kiosk | BuildingKind::Pavilion,
            ..
        } => 1,
        ActionKey::Build {
            verb: BuildVerb::Build,
            size,
            ..
        } => 2 + (*size as u32),
        _ => 10,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum VenomDedupKey {
    Build(
        BuildVerb,
        BuildingKind,
        u8,
        u8,
        SmallVec<[PlacementBonus; 5]>,
    ),
    Discard,
    DiscardFinal,
    DiscardDisplay,
    Display(bool),
    SnapTake,
}

fn venom_dedup_key(state: &GameState, opt: &ActionKey, data: &GameData) -> Option<VenomDedupKey> {
    match *opt {
        ActionKey::Build {
            verb: verb @ (BuildVerb::Build | BuildVerb::Engineer | BuildVerb::Place),
            kind,
            size,
            cells,
        } => {
            let act_p = state.stack.last().map(|f| f.player()).unwrap_or(state.current);
            let mdef = data.map(state.map_id_for(act_p));
            let mut bonuses: SmallVec<[PlacementBonus; 5]> = SmallVec::new();
            let mut m = cells;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                if let Some(b) = mdef.cells[i].bonus {
                    bonuses.push(b);
                }
            }
            bonuses.sort_by_key(|b| b.as_str());
            let terrain = if verb == BuildVerb::Place {
                0
            } else {
                (cells & (mdef.bits.water_mask | mdef.bits.rock_mask)).count_ones() as u8
            };
            Some(VenomDedupKey::Build(verb, kind, size, terrain, bonuses))
        }
        ActionKey::Discard(_) => Some(VenomDedupKey::Discard),
        ActionKey::DiscardFinal(_) => Some(VenomDedupKey::DiscardFinal),
        ActionKey::DiscardDisplay(_) => Some(VenomDedupKey::DiscardDisplay),
        ActionKey::Display(_)
            if matches!(
                state.stack.last(),
                Some(Frame::ActCards { .. } | Frame::TakeCard { .. })
            ) =>
        {
            Some(VenomDedupKey::Display(!state.display_marks.is_empty()))
        }
        ActionKey::TakeFolder(_) if matches!(state.stack.last(), Some(Frame::AbSnap { .. })) => {
            Some(VenomDedupKey::SnapTake)
        }
        _ => None,
    }
}

fn all_branches_venom_unpaid(
    st: &mut GameState,
    actor: u8,
    depth_left: u8,
    budget: &mut u32,
    data: &GameData,
) -> bool {
    if st.probe_venom_unpaid {
        return true;
    }
    if st.over
        || st.stack.is_empty()
        || st.stack.last().unwrap().player() != actor
        || matches!(st.stack.last(), Some(Frame::Turn { .. }))
    {
        return false;
    }
    if depth_left == 0 || *budget == 0 {
        return false;
    }
    *budget -= 1;
    st.probing_venom = true;
    let mut sub_opts = legal_options_inner(st, true, data);
    if sub_opts.is_empty() {
        return false;
    }
    sub_opts.sort_by_key(venom_branch_rank);
    let mut seen: HashSet<VenomDedupKey> = HashSet::new();
    for sub_opt in &sub_opts {
        if let Some(dk) = venom_dedup_key(st, sub_opt, data) {
            if !seen.insert(dk) {
                continue;
            }
        }
        let mut nxt = st.clone();
        nxt.probing_venom = true;
        step_trusted(&mut nxt, sub_opt, data);
        if !all_branches_venom_unpaid(&mut nxt, actor, depth_left - 1, budget, data) {
            return false;
        }
    }
    true
}

fn venom_option_unsafe(
    base: &GameState,
    opt: &ActionKey,
    actor: u8,
    at_root: bool,
    data: &GameData,
) -> bool {
    let mut sub = base.clone();
    sub.probing_venom = true;
    step_trusted(&mut sub, opt, data);
    if sub.probe_venom_unpaid {
        return true;
    }
    let root_ok = !at_root
        || matches!(opt, ActionKey::Act { action, .. } if !E::tokens_on(base, actor, *action).contains(&TokenKind::Venom));
    if !sub.over
        && !sub.stack.is_empty()
        && sub.stack.last().unwrap().player() == actor
        && !matches!(sub.stack.last(), Some(Frame::Turn { .. }))
        && !sub.turn_flags.venom_removed_own
        && root_ok
    {
        let mut budget = 64u32;
        return all_branches_venom_unpaid(&mut sub, actor, 10, &mut budget, data);
    }
    false
}

fn filter_marine_venom(
    state: &GameState,
    options: Vec<ActionKey>,
    data: &GameData,
) -> Vec<ActionKey> {
    if options.len() <= 1 || state.stack.is_empty() {
        return options;
    }
    let actor = state.current;
    if state.stack.last().unwrap().player() != actor || state.turn_flags.venom_removed_own {
        return options;
    }
    if !E::has_venom(state, actor) {
        return options;
    }
    if state.stack.iter().any(|f| {
        matches!(
            f,
            Frame::Break { .. }
                | Frame::FinalScoring { .. }
                | Frame::SetupKeep { .. }
                | Frame::ActionDraft { .. }
        )
    }) {
        return options;
    }
    let _pause = crate::public_events::pause_public_events();
    let at_root = matches!(state.stack.last(), Some(Frame::Turn { .. }));
    let player = &state.players[actor as usize];
    let can_pay = player.money >= T::VENOM_COST;

    if !at_root {
        let simple_turn = state.stack.len() == 2
            && matches!(state.stack[0], Frame::TurnEnd { .. })
            && state
                .turn
                .as_ref()
                .is_none_or(|t| t.multiplier_left == 0 && t.after.is_empty());
        if simple_turn
            && can_pay
            && matches!(
                state.stack.last(),
                Some(Frame::FreeBuild { .. } | Frame::ActCards { .. })
            )
        {
            return options;
        }
        if simple_turn && matches!(state.stack.last(), Some(Frame::ActBuild { .. })) {
            let mut base: Option<GameState> = None;
            let mut safe = Vec::with_capacity(options.len());
            for opt in &options {
                if matches!(opt, ActionKey::Done | ActionKey::Skip) && can_pay {
                    safe.push(opt.clone());
                    continue;
                }
                if let ActionKey::Build {
                    verb: BuildVerb::Build | BuildVerb::Engineer,
                    size,
                    ..
                } = *opt
                {
                    if player.money >= T::VENOM_COST + 4 * (size as i32) {
                        safe.push(opt.clone());
                        continue;
                    }
                }
                let b = base.get_or_insert_with(|| venom_probe_clone(state, actor, data));
                if !venom_option_unsafe(b, opt, actor, false, data) {
                    safe.push(opt.clone());
                }
            }
            return if safe.is_empty() { options } else { safe };
        }
        let mut base: Option<GameState> = None;
        let mut sub_cache: HashMap<VenomDedupKey, bool> = HashMap::new();
        let mut safe = Vec::with_capacity(options.len());
        for opt in &options {
            let dk = venom_dedup_key(state, opt, data);
            let is_unsafe = if let Some(ref k) = dk {
                if let Some(&cached) = sub_cache.get(k) {
                    cached
                } else {
                    let b = base.get_or_insert_with(|| venom_probe_clone(state, actor, data));
                    let u = venom_option_unsafe(b, opt, actor, false, data);
                    sub_cache.insert(k.clone(), u);
                    u
                }
            } else {
                let b = base.get_or_insert_with(|| venom_probe_clone(state, actor, data));
                venom_option_unsafe(b, opt, actor, false, data)
            };
            if !is_unsafe {
                safe.push(opt.clone());
            }
        }
        return if safe.is_empty() { options } else { safe };
    }

    let base = venom_probe_clone(state, actor, data);
    let deck_safe = state.deck.len() >= 8;
    let mut venom_mask = 0u8;
    let mut mult_mask = 0u8;
    let mut base_str = [1i32; 5];
    for &a in &player.slots {
        let toks = E::tokens_on(state, actor, a);
        if toks.contains(&TokenKind::Venom) {
            venom_mask |= a.bit();
        }
        if toks.contains(&TokenKind::Multiplier) {
            mult_mask |= a.bit();
        }
        base_str[a.idx()] = card_strength(state, actor, a, None, data);
    }

    let mut root_cache: HashMap<(i32, bool), bool> = HashMap::new();
    let mut safe = Vec::with_capacity(options.len());
    for opt in &options {
        match *opt {
            ActionKey::Act { action, .. } | ActionKey::XToken(action)
                if (venom_mask & action.bit()) != 0 =>
            {
                safe.push(opt.clone());
                continue;
            }
            ActionKey::XToken(_) if can_pay => {
                safe.push(opt.clone());
                continue;
            }
            ActionKey::Act { action, x, discard } => {
                let is_mult = (mult_mask & action.bit()) != 0;
                if can_pay && !is_mult && matches!(action, ActionKind::Cards | ActionKind::Sponsors)
                {
                    safe.push(opt.clone());
                    continue;
                }
                if action == ActionKind::Build && !is_mult && player.money >= T::VENOM_COST + 20 {
                    safe.push(opt.clone());
                    continue;
                }
                if deck_safe && action == ActionKind::Cards && !is_mult && discard.is_none() {
                    let ck = ((base_str[action.idx()] + x).min(5), false);
                    let u = if let Some(&cached) = root_cache.get(&ck) {
                        cached
                    } else {
                        let v = venom_option_unsafe(&base, opt, actor, true, data);
                        root_cache.insert(ck, v);
                        v
                    };
                    if !u {
                        safe.push(opt.clone());
                    }
                    continue;
                }
            }
            _ => {}
        }
        if !venom_option_unsafe(&base, opt, actor, true, data) {
            safe.push(opt.clone());
        }
    }
    if safe.is_empty() {
        options
    } else {
        safe
    }
}

pub fn step(state: &mut GameState, option: &ActionKey, data: &GameData) -> Result<(), String> {
    if state.over {
        return Err("the game is over".to_string());
    }
    let legal = legal_options(state, data);
    if !legal.contains(option) {
        let kind = state.stack.last().map(Frame::kind_str).unwrap_or("none");
        return Err(format!(
            "illegal option {} for frame {kind}",
            option.to_canonical_json(data)
        ));
    }
    step_trusted(state, option, data);
    Ok(())
}

pub fn step_by_key_json(
    state: &mut GameState,
    key_json: &str,
    data: &GameData,
) -> Result<(), String> {
    if state.over {
        return Err("the game is over".to_string());
    }
    let legal = legal_options(state, data);
    for opt in &legal {
        if opt.to_canonical_json(data) == key_json {
            step_trusted(state, opt, data);
            return Ok(());
        }
    }
    let kind = state.stack.last().map(Frame::kind_str).unwrap_or("none");
    Err(format!("illegal option JSON {key_json} for frame {kind}"))
}

pub fn step_trusted(state: &mut GameState, option: &ActionKey, data: &GameData) {
    debug_assert!(!state.over);
    if let ActionKey::UseTrackTile(tile) = *option {
        let p = state.stack.last().unwrap().player();
        apply_held_track(state, p, tile);
    } else if let ActionKey::Harbor(cid) = *option {
        let p = state.stack.last().unwrap().player();
        apply_harbor(state, p, cid, data);
    } else if let ActionKey::ReturnStored(cid) = *option {
        let p = state.stack.last().unwrap().player();
        apply_return_stored(state, p, cid);
    } else {
        choice_apply(state, option, data);
    }
    settle(state, data);
}

pub fn settle(state: &mut GameState, data: &GameData) {
    while !state.over {
        let top = state
            .stack
            .last()
            .expect("empty stack while the game is running");
        if top.is_auto() {
            auto_resolve(state, data);
        } else if let Frame::DiscardHand { player, limit, .. } = *top {
            let hlen = state.players[player as usize].hand.len();
            if hlen == 0 || limit.is_some_and(|l| hlen <= l) {
                state.stack.pop();
                continue;
            }
            return;
        } else {
            debug_assert!(
                !choice_options(state, state.stack.last().unwrap(), data).is_empty(),
                "choice frame {} has no options",
                state.stack.last().unwrap().kind_str()
            );
            return;
        }
    }
}

// ---- Turn & strength helpers ------------------------------------------------

fn card_strength(
    state: &GameState,
    owner: u8,
    action: ActionKind,
    actor: Option<u8>,
    data: &GameData,
) -> i32 {
    let penalty = if E::tokens_on(state, owner, action).contains(&TokenKind::Constriction) {
        T::CONSTRICTION_PENALTY
    } else {
        0
    };
    let row = &state.players[owner as usize];
    let power = if state.is_marine() && actor.is_some_and(|a| a != owner) {
        let act_p = actor.unwrap();
        let own = &state.players[act_p as usize];
        let slot_idx = row
            .slots
            .iter()
            .position(|&a| a == action)
            .expect("borrowed action not in owner slots");
        own.action_power(own.slots[slot_idx], data)
    } else {
        row.action_power(action, data)
    };
    power - penalty
}

fn action_feasible(
    state: &GameState,
    p: u8,
    action: ActionKind,
    strength: i32,
    data: &GameData,
) -> bool {
    if strength < 1 {
        return false;
    }
    match action {
        ActionKind::Cards | ActionKind::Sponsors => true,
        ActionKind::Build => actions::build::feasible(state, p, strength, data),
        ActionKind::Association => actions::association::feasible(state, p, strength, data),
        ActionKind::Animals => actions::animals::feasible(state, p, strength, data),
    }
}

fn action_start(state: &mut GameState, p: u8, action: ActionKind, strength: i32, data: &GameData) {
    match action {
        ActionKind::Build => actions::build::start(state, p, strength),
        ActionKind::Cards => actions::cards::start(state, p, strength, data),
        ActionKind::Association => actions::association::start(state, p, strength),
        ActionKind::Animals => actions::animals::start(state, p, strength, data),
        ActionKind::Sponsors => actions::sponsors::start(state, p, strength),
    }
}

fn action_strength_options(
    state: &GameState,
    p: u8,
    action: ActionKind,
    base: i32,
    data: &GameData,
) -> Vec<ActionKey> {
    let player = &state.players[p as usize];
    let max_x = player.xtokens;
    let can_discard = player.discard_boost_unlocked
        && !state.turn_flags.discard_boost
        && state.current == p
        && !player.hand.is_empty();
    let max_s = base + max_x + i32::from(can_discard);
    let mut out = Vec::new();
    match action {
        ActionKind::Cards | ActionKind::Sponsors => {
            for x in 0..=max_x {
                if base + x >= 1 {
                    out.push(ActionKey::Act {
                        action,
                        x,
                        discard: None,
                    });
                }
            }
            if can_discard {
                for &cid in &player.hand {
                    for x in 0..=max_x {
                        if base + x + 1 >= 1 {
                            out.push(ActionKey::Act {
                                action,
                                x,
                                discard: Some(cid),
                            });
                        }
                    }
                }
            }
        }
        ActionKind::Build => {
            let lo = base.max(1);
            let mut ok_from: Option<i32> = None;
            for s in lo..=max_s {
                if action_feasible(state, p, action, s, data) {
                    ok_from = Some(s);
                    break;
                }
            }
            if let Some(min_ok) = ok_from {
                for x in 0..=max_x {
                    if base + x >= min_ok {
                        out.push(ActionKey::Act {
                            action,
                            x,
                            discard: None,
                        });
                    }
                }
                if can_discard {
                    for &cid in &player.hand {
                        for x in 0..=max_x {
                            if base + x + 1 >= min_ok {
                                out.push(ActionKey::Act {
                                    action,
                                    x,
                                    discard: Some(cid),
                                });
                            }
                        }
                    }
                }
            }
        }
        ActionKind::Association => {
            let lo = base.max(1);
            let mut ok_from: Option<i32> = None;
            for s in lo..=max_s {
                if action_feasible(state, p, action, s, data) {
                    ok_from = Some(s);
                    break;
                }
            }
            let Some(min_ok) = ok_from else {
                return out;
            };
            for x in 0..=max_x {
                if base + x >= min_ok {
                    out.push(ActionKey::Act {
                        action,
                        x,
                        discard: None,
                    });
                }
            }
            if can_discard {
                for (index, &cid) in player.hand.iter().enumerate() {
                    if data.card(cid).card_type != CardType::Project {
                        for x in 0..=max_x {
                            if base + x + 1 >= min_ok {
                                out.push(ActionKey::Act {
                                    action,
                                    x,
                                    discard: Some(cid),
                                });
                            }
                        }
                    } else {
                        let mut tmp = state.clone();
                        tmp.players[p as usize].hand.remove(index);
                        tmp.discard.push(cid);
                        let mut card_true = false;
                        for x in 0..=max_x {
                            let s = base + x + 1;
                            if s < min_ok {
                                continue;
                            }
                            if card_true || action_feasible(&tmp, p, action, s, data) {
                                card_true = true;
                                out.push(ActionKey::Act {
                                    action,
                                    x,
                                    discard: Some(cid),
                                });
                            }
                        }
                    }
                }
            }
        }
        ActionKind::Animals => {
            for x in 0..=max_x {
                let s = base + x;
                if s >= 1 && action_feasible(state, p, action, s, data) {
                    out.push(ActionKey::Act {
                        action,
                        x,
                        discard: None,
                    });
                }
            }
            if can_discard {
                for (index, &cid) in player.hand.iter().enumerate() {
                    let mut tmp = state.clone();
                    tmp.players[p as usize].hand.remove(index);
                    tmp.discard.push(cid);
                    for x in 0..=max_x {
                        let s = base + x + 1;
                        if s >= 1 && action_feasible(&tmp, p, action, s, data) {
                            out.push(ActionKey::Act {
                                action,
                                x,
                                discard: Some(cid),
                            });
                        }
                    }
                }
            }
        }
    }
    out
}

fn use_card(
    state: &mut GameState,
    owner: u8,
    action: ActionKind,
    actor: Option<u8>,
    data: &GameData,
) -> i32 {
    let strength = card_strength(state, owner, action, actor, data);
    let had_venom = E::tokens_on(state, owner, action).contains(&TokenKind::Venom);
    E::remove_action_token(state, owner, action, TokenKind::Venom);
    if had_venom && state.is_marine() && actor.is_none_or(|a| a == owner) && owner == state.current {
        state.turn_flags.venom_removed_own = true;
    }
    E::remove_action_token(state, owner, action, TokenKind::Constriction);
    strength
}

fn pay_action_boost(state: &mut GameState, p: u8, x: i32, discard: Option<CardId>) -> i32 {
    let player = &mut state.players[p as usize];
    player.xtokens -= x;
    if let Some(cid) = discard {
        let pos = player.hand.iter().position(|&c| c == cid).unwrap();
        player.hand.remove(pos);
        state.discard.push(cid);
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::PublicLeaveHand {
                player: p,
                card: cid,
            }
        });
        state.turn_flags.discard_boost = true;
        x + 1
    } else {
        x
    }
}

fn check_end(state: &mut GameState, during_break: bool) {
    if state.end_by.is_some() {
        return;
    }
    let n = state.n_players();
    let triggered = if during_break {
        (0..n).find(|&i| state.players[i].victory_points() >= 0)
    } else {
        let c = state.current as usize;
        if state.players[c].victory_points() >= 0 {
            Some(c)
        } else {
            None
        }
    };
    if let Some(who) = triggered {
        state.end_by = Some(who as u8);
        state.final_turns = Some(if during_break {
            n as i32
        } else {
            (n as i32) - 1
        });
    }
}

// ---- Choice options dispatch ------------------------------------------------

fn choice_options(state: &GameState, frame: &Frame, data: &GameData) -> Vec<ActionKey> {
    match frame {
        Frame::ActionDraft { player } => draft::options(state, *player),
        Frame::SetupKeep { player } => {
            let mut hand = state.players[*player as usize].hand.clone();
            hand.sort_by_key(|&c| data.lex_rank(c));
            let k = hand.len() - (T::SETUP_DRAW - T::SETUP_KEEP);
            let mut out = Vec::new();
            let mut cur: SmallVec<[CardId; 4]> = SmallVec::new();
            fn gen_combos(
                hand: &[CardId],
                start: usize,
                k: usize,
                cur: &mut SmallVec<[CardId; 4]>,
                out: &mut Vec<ActionKey>,
            ) {
                if cur.len() == k {
                    out.push(ActionKey::Keep(cur.clone()));
                    return;
                }
                let rem = k - cur.len();
                for i in start..=(hand.len() - rem) {
                    cur.push(hand[i]);
                    gen_combos(hand, i + 1, k, cur, out);
                    cur.pop();
                }
            }
            if k <= hand.len() {
                gen_combos(&hand, 0, k, &mut cur, &mut out);
            }
            out
        }
        Frame::Turn { player } => {
            let p = *player;
            let poisoned = !state.is_marine() && E::has_venom(state, p);
            let build_turn_opts = |charge_venom: bool| -> Vec<ActionKey> {
                let pl = &state.players[p as usize];
                let mut out = Vec::with_capacity(24);
                for &action in &pl.slots {
                    let cost = if poisoned
                        && !E::tokens_on(state, p, action).contains(&TokenKind::Venom)
                    {
                        T::VENOM_COST
                    } else {
                        0
                    };
                    if charge_venom && pl.money < cost {
                        continue;
                    }
                    let base = card_strength(state, p, action, None, data);
                    if cost > 0 {
                        let paid = pl.money.min(cost);
                        let mut tmp = state.clone();
                        tmp.players[p as usize].money -= paid;
                        out.extend(action_strength_options(&tmp, p, action, base, data));
                    } else {
                        out.extend(action_strength_options(state, p, action, base, data));
                    }
                    if pl.xtokens < T::MAX_XTOKENS {
                        out.push(ActionKey::XToken(action));
                    }
                }
                out
            };
            let opts = build_turn_opts(true);
            if opts.is_empty() && poisoned {
                build_turn_opts(false)
            } else {
                opts
            }
        }
        Frame::MultiplierRepeat { player } => {
            let p = *player;
            let turn = state
                .turn
                .as_ref()
                .expect("turn missing in MultiplierRepeat");
            if state.is_marine() && !turn.xtoken {
                let mut opts =
                    action_strength_options(state, p, turn.action, turn.base_strength, data);
                opts.push(ActionKey::Skip);
                opts
            } else {
                let mut opts = Vec::with_capacity(2);
                let can_repeat = if turn.xtoken {
                    state.players[p as usize].xtokens < T::MAX_XTOKENS
                } else {
                    action_feasible(state, p, turn.action, turn.strength, data)
                };
                if can_repeat {
                    opts.push(ActionKey::Repeat);
                }
                opts.push(ActionKey::Skip);
                opts
            }
        }
        Frame::ExtraAction {
            player,
            owner,
            actions: acts,
            optional,
            borrowed_take_x,
        } => {
            let p = *player;
            let own = *owner;
            let mut out = Vec::new();
            // Need borrowed flag if owner != p
            for &action in acts {
                let base = card_strength(state, own, action, Some(p), data);
                if own != p {
                    let mut tmp = state.clone();
                    let co = &tmp.players[own as usize];
                    tmp.borrowed = Some((
                        action,
                        co.is_upgraded(action),
                        co.action_variants[action.idx()],
                    ));
                    out.extend(action_strength_options(&tmp, p, action, base, data));
                } else {
                    out.extend(action_strength_options(state, p, action, base, data));
                }
                if (state.is_marine() || *borrowed_take_x)
                    && state.players[p as usize].xtokens < T::MAX_XTOKENS
                {
                    out.push(ActionKey::XToken(action));
                }
            }
            if *optional || out.is_empty() {
                out.push(ActionKey::Skip);
            }
            out
        }
        Frame::TokenBreakOrder { player, items } => {
            E::break_order_options(state, *player, items, data)
        }
        Frame::Upgrade { player } => upgrade_options(state, *player),
        Frame::UpgradeOrWorker { player } => {
            let mut opts = upgrade_options(state, *player);
            if state.players[*player as usize].workers < T::MAX_WORKERS {
                opts.retain(|o| !matches!(o, ActionKey::Skip));
                opts.push(ActionKey::Worker);
            }
            opts
        }
        Frame::ConservationTile { space, .. } => {
            let fallback = if *space == 15 {
                ActionKey::Appeal
            } else {
                ActionKey::Money
            };
            let mut opts = vec![fallback];
            for &t in state.bonus_tiles_slice(*space) {
                opts.push(ActionKey::Tile(t));
            }
            opts
        }
        Frame::TakeCard { player } => {
            let mut opts = Vec::with_capacity(8);
            if !state.deck.is_empty() || !state.discard.is_empty() {
                opts.push(ActionKey::Deck);
            }
            for i in E::cards_in_range(state, *player) {
                opts.push(ActionKey::Display(i));
            }
            if opts.is_empty() {
                opts.push(ActionKey::Skip);
            }
            opts
        }
        Frame::Clever { player } => {
            let slots = &state.players[*player as usize].slots;
            let mut opts: Vec<ActionKey> =
                slots[1..].iter().copied().map(ActionKey::Clever).collect();
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::FreeBuild { player, kinds, .. } => {
            E::free_build_options(state, *player, kinds, data)
        }
        Frame::PlaceMultiplier { actions: acts, .. } => {
            acts.iter().copied().map(ActionKey::Multiplier).collect()
        }
        Frame::GainPartnerZoo { player } => {
            let opts: Vec<ActionKey> = Continent::ALL
                .iter()
                .copied()
                .filter(|&c| E::can_take_partner_zoo(state, *player, c, false, None))
                .map(|continent| ActionKey::PartnerZoo {
                    continent,
                    extra_workers: 0,
                })
                .collect();
            if opts.is_empty() {
                vec![ActionKey::Skip]
            } else {
                opts
            }
        }
        Frame::GainUniversity { player } => {
            let opts = E::university_options(state, *player, false);
            if opts.is_empty() {
                vec![ActionKey::Skip]
            } else {
                opts
            }
        }
        Frame::DiscardFinal { player } => state.players[*player as usize]
            .final_cards
            .iter()
            .copied()
            .map(ActionKey::DiscardFinal)
            .collect(),
        Frame::DiscardHand { player, .. } => state.players[*player as usize]
            .hand
            .iter()
            .copied()
            .map(ActionKey::Discard)
            .collect(),
        Frame::MarineReefOrder {
            player,
            items,
            is_collector_items,
        } => E::marine_reef_order_options(state, *player, items, *is_collector_items, data),
        Frame::ActBuild { .. } => actions::build::options(state, frame, data),
        Frame::ActCards { .. } => actions::cards::options(state, frame),
        Frame::CardsVariantClever { .. } => actions::cards::clever_options(state, frame),
        Frame::ActAssociation { .. } => actions::association::options(state, frame, data),
        Frame::MarineProjectRewardOrder {
            player,
            program,
            token,
            ..
        } => E::project_reward_options(state, *player, program, *token, data),
        Frame::AbSnap {
            can_replenish,
            mandatory,
            ..
        } => {
            let mut opts: Vec<ActionKey> = state
                .display
                .iter()
                .enumerate()
                .filter_map(|(i, c)| c.map(|_| ActionKey::TakeFolder(i as u8)))
                .collect();
            if *can_replenish {
                opts.push(ActionKey::Replenish);
            }
            if !*mandatory {
                opts.push(ActionKey::Skip);
            }
            opts
        }
        Frame::AbHunter { cards, .. } => {
            let mut opts: Vec<ActionKey> = cards
                .iter()
                .copied()
                .filter(|&c| data.card(c).card_type == CardType::Animal)
                .map(ActionKey::TakeCard)
                .collect();
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::AbSun { player, .. } => {
            let mut opts: Vec<ActionKey> = state.players[*player as usize]
                .hand
                .iter()
                .copied()
                .map(ActionKey::Sell)
                .collect();
            opts.push(ActionKey::Done);
            opts
        }
        Frame::MarineDigging { player, .. } => {
            let mut opts: Vec<ActionKey> = state
                .display
                .iter()
                .enumerate()
                .filter_map(|(i, c)| c.map(|_| ActionKey::DiscardDisplay(i as u8)))
                .collect();
            for &c in &state.players[*player as usize].hand {
                opts.push(ActionKey::DiscardHand(c));
            }
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::MarineTakeInRange { player } => {
            let mut opts: Vec<ActionKey> = E::cards_in_range(state, *player)
                .into_iter()
                .map(ActionKey::Display)
                .collect();
            if !state.deck.is_empty() || !state.discard.is_empty() {
                opts.push(ActionKey::Deck);
            }
            if opts.is_empty() {
                opts.push(ActionKey::Skip);
            }
            opts
        }
        Frame::MarineReturnWorker { player } => {
            let wo = &state.players[*player as usize].workers_out;
            let mut opts: Vec<ActionKey> = AssocTask::ALL
                .iter()
                .copied()
                .filter(|&t| wo[t.idx()] > 0)
                .map(ActionKey::ReturnWorker)
                .collect();
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::MarineAdapt { player, count } => {
            let mut fcs = state.players[*player as usize].final_cards.clone();
            fcs.sort_by_key(|&c| data.lex_rank(c));
            let k = *count;
            let mut out = Vec::new();
            let mut cur: SmallVec<[CardId; 4]> = SmallVec::new();
            fn gen_adapt(
                fcs: &[CardId],
                start: usize,
                k: usize,
                cur: &mut SmallVec<[CardId; 4]>,
                out: &mut Vec<ActionKey>,
            ) {
                if cur.len() == k {
                    out.push(ActionKey::Adapt(cur.clone()));
                    return;
                }
                let rem = k - cur.len();
                for i in start..=(fcs.len() - rem) {
                    cur.push(fcs[i]);
                    gen_adapt(fcs, i + 1, k, cur, out);
                    cur.pop();
                }
            }
            if k <= fcs.len() {
                gen_adapt(&fcs, 0, k, &mut cur, &mut out);
            }
            out
        }
        Frame::MarineUniversitySearch { icon, .. } => {
            vec![ActionKey::Search(*icon), ActionKey::Skip]
        }
        Frame::MarineMark { .. } => {
            let mut opts: Vec<ActionKey> = state
                .display
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    let cid = (*c)?;
                    if state.display_mark_of(cid).is_none()
                        && data.card(cid).card_type == CardType::Animal
                    {
                        Some(ActionKey::Mark(i as u8))
                    } else {
                        None
                    }
                })
                .collect();
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::ArchaeologistBonus { player } => {
            let occ = state.players[*player as usize].zoo.occ_mask;
            let mut opts = Vec::new();
            for cell in &data.map(state.map_id_for(*player)).cells {
                if cell.bonus.is_some() && (occ & cell.id.bit()) == 0 {
                    opts.push(ActionKey::CopyUncoveredBonus(cell.id));
                }
            }
            if opts.is_empty() {
                opts.push(ActionKey::Skip);
            }
            opts
        }
        Frame::PaidSponsor { player, free_people, .. } => actions::sponsors::paid_options(state, *player, *free_people, data),
        Frame::ActAnimals { .. } => actions::animals::options(state, frame, data),
        Frame::MarineAnimalsReputation { .. } => vec![ActionKey::Reputation, ActionKey::Skip],
        Frame::MoveAquarium {
            player,
            building,
            moved,
        } => actions::relocate::aquarium_options(state, *player, *building, moved, data),
        Frame::MoveAnimals { player, building } => {
            actions::relocate::base_move_options(state, *player, *building, data)
        }
        Frame::AbDig { player, .. } => abilities::ab_dig_options(state, *player),
        Frame::WazaKind { .. } => vec![
            ActionKey::WazaKindChoice(WazaKind::Small),
            ActionKey::WazaKindChoice(WazaKind::Large),
        ],
        Frame::OkapiStable { player } => sponsors::base_okapi_options(state, *player, data),
        Frame::MarineHunterProof { .. } => vec![ActionKey::Reveal, ActionKey::Skip],
        Frame::MarineTrade { player } => marine::trade_options(state, *player),
        Frame::MarineSharkAttack { player, count } => {
            marine::shark_options(state, *player, *count, data)
        }
        Frame::MarineSawing { player } => marine::sawing_options(state, *player),
        Frame::MarineGlide { player, count } => {
            marine::hand_subsets_glide(state, *player, *count, data)
        }
        Frame::MarineGlideReward { player } => marine::glide_reward_options(state, *player, data),
        Frame::MarinePouch { player, count, .. } => {
            marine::hand_subsets_pouch(state, *player, *count, data)
        }
        Frame::MarineScuba { cards, .. } => cards
            .iter()
            .copied()
            .filter(|&c| data.card(c).card_type == CardType::Sponsor)
            .map(ActionKey::TakeCard)
            .collect(),
        Frame::MarineSymbiosis { choices, .. } => choices
            .iter()
            .map(|&(cid, idx)| ActionKey::Copy(cid, idx))
            .collect(),
        Frame::AbPick { cards, .. } => cards.iter().copied().map(ActionKey::Pick).collect(),
        Frame::AbResist { cards, .. } => cards
            .iter()
            .copied()
            .map(|c| ActionKey::Keep(smallvec![c]))
            .collect(),
        Frame::AbProject { only, .. } => {
            let mut opts: Vec<ActionKey> = state
                .base_project_deck
                .iter()
                .copied()
                .filter(|&c| only.is_none_or(|o| o == c))
                .map(ActionKey::TakeCard)
                .collect();
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::AbBoost { .. } => vec![ActionKey::Boost(1), ActionKey::Boost(5), ActionKey::Skip],
        Frame::AbPilferPick { candidates, .. } => {
            candidates.iter().copied().map(ActionKey::Target).collect()
        }
        Frame::AbPilfer { player, .. } => {
            let mut opts = Vec::with_capacity(2);
            if !state.players[*player as usize].hand.is_empty() {
                opts.push(ActionKey::Card);
            }
            opts.push(ActionKey::Money);
            opts
        }
        Frame::AbHypnosisPick { candidates, .. } => {
            let mut opts: Vec<ActionKey> =
                candidates.iter().copied().map(ActionKey::Target).collect();
            if state.is_marine() {
                opts.push(ActionKey::Skip);
            }
            opts
        }
        Frame::ActSponsors { .. } => actions::sponsors::options(state, frame, data),
        Frame::SponsorsMode { .. } => actions::sponsors::mode_options(state, frame, data),
        Frame::SponsorsExtraBefore { .. } | Frame::SponsorsExtraAfter { .. } => {
            actions::sponsors::extra_options(state, frame, data)
        }
        Frame::SponsorBuilding { player, card, .. } => {
            actions::sponsors::building_options(state, *player, *card, data)
        }
        Frame::MarineSponsorWaza { .. } => vec![
            ActionKey::WazaKindChoice(WazaKind::Small),
            ActionKey::WazaKindChoice(WazaKind::Large),
        ],
        Frame::MarineSponsorDonate { .. } => vec![ActionKey::Donate, ActionKey::Skip],
        Frame::MarineSponsorExpedition { player } => {
            sponsors::expedition_options(state, *player, data)
        }
        Frame::MarineSponsorExpand { player } => sponsors::expand_options(state, *player, data),
        Frame::MarineReconstructLift { player, selected } => {
            sponsors::lift_options(state, *player, selected)
        }
        Frame::MarineReconstructPlace {
            player,
            selected,
            placements,
        } => sponsors::relocate_options(state, *player, selected, placements, data),
        Frame::MarineSponsorPets { cards, .. } => {
            cards.iter().copied().map(ActionKey::TakeCard).collect()
        }
        Frame::Sell { player } => {
            let mut uniq: Vec<CardId> = state.players[*player as usize].hand.clone();
            uniq.sort_by_key(|&c| data.lex_rank(c));
            uniq.dedup();
            let mut opts: Vec<ActionKey> = uniq.into_iter().map(ActionKey::Sell).collect();
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::AbPouch { player, .. } => {
            let mut opts: Vec<ActionKey> = state.players[*player as usize]
                .hand
                .iter()
                .copied()
                .map(ActionKey::TuckOne)
                .collect();
            opts.push(ActionKey::Done);
            opts
        }
        Frame::MapStoreCard { player } => {
            let mut opts: Vec<ActionKey> = state.players[*player as usize]
                .hand
                .iter()
                .copied()
                .map(ActionKey::StoreCard)
                .collect();
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::MapContinentReward { player, continents } => {
            let pl = &state.players[*player as usize];
            let mut opts = Vec::new();
            for &cont in continents {
                if !pl.has_claimed_continent(cont) {
                    for rew in ContinentReward::ALL {
                        opts.push(ActionKey::ClaimContinent(cont, rew));
                    }
                }
            }
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::MapRescueDigging { player, .. } => {
            let mut opts: Vec<ActionKey> = state
                .display
                .iter()
                .enumerate()
                .filter_map(|(i, c)| c.map(|_| ActionKey::DiscardDisplay(i as u8)))
                .collect();
            for &c in &state.players[*player as usize].hand {
                opts.push(ActionKey::DiscardHand(c));
            }
            opts.push(ActionKey::Skip);
            opts
        }
        Frame::MapRescueAnimal { card, .. } => vec![ActionKey::Rescue(*card), ActionKey::Skip],
        auto => panic!("choice_options called on auto frame {}", auto.kind_str()),
    }
}

fn upgrade_options(state: &GameState, p: u8) -> Vec<ActionKey> {
    let player = &state.players[p as usize];
    let max_upg = if E::uses_base_board(state, p) || state.map_id_for(p) == MapId::Plan11 { 5 } else { 4 };
    if player.upgrade_count() >= max_upg {
        return vec![ActionKey::Skip];
    }
    let opts: Vec<ActionKey> = ActionKind::ALL
        .iter()
        .copied()
        .filter(|&a| !player.is_upgraded(a))
        .map(ActionKey::Upgrade)
        .collect();
    if opts.is_empty() {
        vec![ActionKey::Skip]
    } else {
        opts
    }
}

// ---- Choice apply dispatch --------------------------------------------------

fn choice_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    match state.stack.last().expect("choice_apply empty stack") {
        Frame::ActionDraft { .. } => {
            let frame = state.stack.pop().unwrap();
            draft::apply(state, frame.player(), option);
        }
        Frame::SetupKeep { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player() as usize;
            let ActionKey::Keep(ref keep) = *option else {
                panic!("bad option {option:?} for SetupKeep");
            };
            let old_hand = std::mem::take(&mut state.players[p].hand);
            for cid in old_hand {
                if !keep.contains(&cid) {
                    state.discard.push(cid);
                    crate::public_events::emit_if(state.probing_venom, || {
                        crate::public_events::PublicEvent::PublicLeaveHand {
                            player: p as u8,
                            card: cid,
                        }
                    });
                }
            }
            state.players[p].hand = keep.to_vec();
        }
        Frame::Turn { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player();
            match *option {
                ActionKey::XToken(action) => {
                    state.players[p as usize].last_action = Some(LastAction::XToken);
                    if !state.is_marine()
                        && E::has_venom(state, p)
                        && !E::tokens_on(state, p, action).contains(&TokenKind::Venom)
                    {
                        let pay = state.players[p as usize].money.min(T::VENOM_COST);
                        state.players[p as usize].money -= pay;
                    }
                    let mult_left = if state.is_marine() {
                        E::tokens_on(state, p, action)
                            .iter()
                            .filter(|&&t| t == TokenKind::Multiplier)
                            .count() as u8
                    } else {
                        0
                    };
                    let strength = use_card(state, p, action, None, data);
                    state.turn = Some(TurnContext {
                        action,
                        after: Vec::new(),
                        xtoken: true,
                        base_strength: strength,
                        strength,
                        multiplier_left: mult_left,
                        pavilion_x_paid: 0,
                        sponsors_income_bonus: None,
                        outer: None,
                    });
                    state.push(Frame::TurnEnd {
                        player: p,
                        phase: 0,
                    });
                    E::gain(
                        state,
                        p,
                        ResourceKind::XToken,
                        1,
                        MarineEffectSource::Static("gain"),
                        data,
                    );
                }
                ActionKey::Act { action, x, discard } => {
                    state.players[p as usize].last_action = Some(LastAction::Action(action));
                    if !state.is_marine()
                        && E::has_venom(state, p)
                        && !E::tokens_on(state, p, action).contains(&TokenKind::Venom)
                    {
                        let pay = state.players[p as usize].money.min(T::VENOM_COST);
                        state.players[p as usize].money -= pay;
                    }
                    let mult_left = if state.is_marine() {
                        E::tokens_on(state, p, action)
                            .iter()
                            .filter(|&&t| t == TokenKind::Multiplier)
                            .count() as u8
                    } else {
                        0
                    };
                    let base = use_card(state, p, action, None, data);
                    state.turn = Some(TurnContext {
                        action,
                        after: Vec::new(),
                        xtoken: false,
                        base_strength: base,
                        strength: base,
                        multiplier_left: mult_left,
                        pavilion_x_paid: 0,
                        sponsors_income_bonus: None,
                        outer: None,
                    });
                    state.push(Frame::TurnEnd {
                        player: p,
                        phase: 0,
                    });
                    let boost = pay_action_boost(state, p, x, discard);
                    let strength = base + boost;
                    state.turn.as_mut().unwrap().strength = strength;
                    action_start(state, p, action, strength, data);
                }
                _ => panic!("illegal option {option:?} for Turn"),
            }
        }
        Frame::MultiplierRepeat { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player();
            if state.is_marine() {
                if matches!(option, ActionKey::Skip) {
                    state.turn.as_mut().unwrap().multiplier_left = 0;
                    return;
                }
                let (action, xtoken, base_strength) = {
                    let t = state.turn.as_mut().unwrap();
                    t.multiplier_left -= 1;
                    (t.action, t.xtoken, t.base_strength)
                };
                E::remove_action_token(state, p, action, TokenKind::Multiplier);
                if xtoken {
                    E::gain(
                        state,
                        p,
                        ResourceKind::XToken,
                        1,
                        MarineEffectSource::Static("gain"),
                        data,
                    );
                    return;
                }
                let ActionKey::Act { x, discard, .. } = *option else {
                    panic!("illegal option {option:?} for MultiplierRepeat");
                };
                let strength = base_strength + pay_action_boost(state, p, x, discard);
                {
                    let t = state.turn.as_mut().unwrap();
                    t.strength = strength;
                    t.pavilion_x_paid = 0;
                }
                action_start(state, p, action, strength, data);
                return;
            }
            if !matches!(option, ActionKey::Repeat) {
                return;
            }
            let (action, xtoken, strength) = {
                let t = state.turn.as_mut().unwrap();
                t.pavilion_x_paid = 0;
                (t.action, t.xtoken, t.strength)
            };
            if xtoken {
                E::gain(
                    state,
                    p,
                    ResourceKind::XToken,
                    1,
                    MarineEffectSource::Static("gain"),
                    data,
                );
            } else {
                action_start(state, p, action, strength, data);
            }
        }
        Frame::ExtraAction { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::ExtraAction {
                player: p, owner, ..
            } = frame
            else {
                unreachable!()
            };
            match *option {
                ActionKey::Skip => {}
                ActionKey::XToken(action) => {
                    let mult_left = if state.is_marine() && owner == p {
                        E::tokens_on(state, p, action)
                            .iter()
                            .filter(|&&t| t == TokenKind::Multiplier)
                            .count() as u8
                    } else {
                        0
                    };
                    let base_strength = use_card(state, owner, action, Some(p), data);
                    if mult_left > 0 {
                        let outer = state.turn.take().map(Box::new);
                        state.turn = Some(TurnContext {
                            action,
                            after: Vec::new(),
                            xtoken: true,
                            base_strength,
                            strength: base_strength,
                            multiplier_left: mult_left,
                            pavilion_x_paid: 0,
                            sponsors_income_bonus: None,
                            outer,
                        });
                        state.push(Frame::ExtraEnd {
                            player: p,
                            owner,
                            phase: 0,
                        });
                        E::gain(
                            state,
                            p,
                            ResourceKind::XToken,
                            1,
                            MarineEffectSource::Static("gain"),
                            data,
                        );
                        return;
                    }
                    E::move_action_to_front(state, owner, action);
                    E::gain(
                        state,
                        p,
                        ResourceKind::XToken,
                        1,
                        MarineEffectSource::Static("gain"),
                        data,
                    );
                }
                ActionKey::Act { action, x, discard } => {
                    state.players[p as usize].last_action = Some(LastAction::Action(action));
                    if !state.is_marine()
                        && owner == p
                        && E::has_venom(state, p)
                        && !E::tokens_on(state, p, action).contains(&TokenKind::Venom)
                    {
                        let pay = state.players[p as usize].money.min(T::VENOM_COST);
                        state.players[p as usize].money -= pay;
                    }
                    let mult_left = if state.is_marine() && owner == p {
                        E::tokens_on(state, p, action)
                            .iter()
                            .filter(|&&t| t == TokenKind::Multiplier)
                            .count() as u8
                    } else {
                        0
                    };
                    let base_strength = use_card(state, owner, action, Some(p), data);
                    let strength = base_strength + pay_action_boost(state, p, x, discard);
                    let outer = state.turn.take().map(Box::new);
                    state.turn = Some(TurnContext {
                        action,
                        after: Vec::new(),
                        xtoken: false,
                        base_strength,
                        strength,
                        multiplier_left: mult_left,
                        pavilion_x_paid: 0,
                        sponsors_income_bonus: None,
                        outer,
                    });
                    if owner != p {
                        let co = &state.players[owner as usize];
                        state.borrowed = Some((
                            action,
                            co.is_upgraded(action),
                            co.action_variants[action.idx()],
                        ));
                    }
                    state.push(Frame::ExtraEnd {
                        player: p,
                        owner,
                        phase: 0,
                    });
                    action_start(state, p, action, strength, data);
                }
                _ => panic!("illegal option {option:?} for ExtraAction"),
            }
        }
        Frame::TokenBreakOrder { .. } => E::break_order_apply(state, option, data),
        Frame::Upgrade { .. } => {
            let frame = state.stack.pop().unwrap();
            if let ActionKey::Upgrade(a) = *option {
                state.players[frame.player() as usize].set_upgraded(a);
            }
        }
        Frame::UpgradeOrWorker { .. } => {
            let frame = state.stack.pop().unwrap();
            match *option {
                ActionKey::Worker => {
                    E::gain(
                        state,
                        frame.player(),
                        ResourceKind::Worker,
                        1,
                        MarineEffectSource::Static("gain"),
                        data,
                    );
                }
                ActionKey::Upgrade(a) => {
                    state.players[frame.player() as usize].set_upgraded(a);
                }
                ActionKey::Skip => {}
                _ => panic!("illegal option {option:?} for UpgradeOrWorker"),
            }
        }
        Frame::ConservationTile { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::ConservationTile { player: p, space } = frame else {
                unreachable!()
            };
            match *option {
                ActionKey::Money => E::gain(
                    state,
                    p,
                    ResourceKind::Money,
                    T::CONSERVATION_TILE_MONEY,
                    MarineEffectSource::Static("gain"),
                    data,
                ),
                ActionKey::Appeal => E::gain(
                    state,
                    p,
                    ResourceKind::Appeal,
                    1,
                    MarineEffectSource::Static("gain"),
                    data,
                ),
                ActionKey::Tile(tile) => {
                    state.remove_bonus_tile(space, tile);
                    if state.is_marine() {
                        E::apply_marine_track_tile(state, p, tile, data);
                    } else {
                        let (kind, amt) = match tile {
                            BonusTile::Money10 => (ResourceKind::Money, 10),
                            BonusTile::Xtoken3 => (ResourceKind::XToken, 3),
                            BonusTile::Reputation2 => (ResourceKind::Reputation, 2),
                            BonusTile::University => (ResourceKind::University, 1),
                            BonusTile::PartnerZoo => (ResourceKind::PartnerZoo, 1),
                            BonusTile::Enclosure3 => (ResourceKind::Enclosure, 3),
                            BonusTile::Cards3 => (ResourceKind::Card, 3),
                            BonusTile::Multiplier => (ResourceKind::Multiplier, 1),
                            BonusTile::Sponsor => (ResourceKind::SponsorForMoney, 1),
                            _ => unreachable!("non-base tile {tile:?} in base mode"),
                        };
                        E::gain(state, p, kind, amt, MarineEffectSource::Static("gain"), data);
                    }
                }
                _ => panic!("illegal option {option:?} for ConservationTile"),
            }
        }
        Frame::TakeCard { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player();
            match *option {
                ActionKey::Deck => {
                    if let Some(c) = E::draw_from_deck(state) {
                        E::to_hand(state, p, c, false);
                    }
                }
                ActionKey::Display(idx) => {
                    let c = E::take_from_display(state, idx as usize, data);
                    E::to_hand(state, p, c, true);
                    if !state.is_marine() && state.turn.is_none() {
                        E::refill_display(state, false, data);
                    }
                }
                ActionKey::Skip => {}
                _ => panic!("illegal option {option:?} for TakeCard"),
            }
        }
        Frame::Clever { .. } => {
            let frame = state.stack.pop().unwrap();
            if let ActionKey::Clever(action) = *option {
                E::move_action_to_front(state, frame.player(), action);
            }
        }
        Frame::FreeBuild { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::FreeBuild {
                player: p,
                kinds,
                left,
            } = frame
            else {
                unreachable!()
            };
            if let ActionKey::Build {
                kind, size, cells, ..
            } = *option
            {
                if left > 1 {
                    state.push(Frame::FreeBuild {
                        player: p,
                        kinds,
                        left: left - 1,
                    });
                }
                E::with_marine_collector(state, p, false, data, |st| {
                    E::place_building(st, p, kind, size, cells, None, 1, data);
                });
            }
        }
        Frame::PlaceMultiplier { .. } => {
            let frame = state.stack.pop().unwrap();
            if let ActionKey::Multiplier(a) = *option {
                E::add_action_token(state, frame.player(), a, TokenKind::Multiplier);
            }
        }
        Frame::GainPartnerZoo { .. } => {
            let frame = state.stack.pop().unwrap();
            if let ActionKey::PartnerZoo { continent, .. } = *option {
                E::take_partner_zoo(state, frame.player(), continent, false, data);
            }
        }
        Frame::GainUniversity { .. } => {
            let frame = state.stack.pop().unwrap();
            if let ActionKey::University { uni, .. } = *option {
                E::take_university(state, frame.player(), uni, false, data);
            }
        }
        Frame::DiscardFinal { .. } => {
            let frame = state.stack.pop().unwrap();
            let ActionKey::DiscardFinal(cid) = *option else {
                panic!("illegal option {option:?} for DiscardFinal");
            };
            let p = frame.player();
            let fcs = &mut state.players[p as usize].final_cards;
            let pos = fcs.iter().position(|&c| c == cid).unwrap();
            fcs.remove(pos);
            state.final_deck.insert(0, cid);
            let fd_len = state.final_deck.len();
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::FinalDiscardToBottom {
                    player: p,
                    card: cid,
                    final_deck_len_after: fd_len,
                }
            });
        }
        Frame::DiscardHand { .. } => {
            let ActionKey::Discard(cid) = *option else {
                panic!("illegal option {option:?} for DiscardHand");
            };
            let (p, done) = {
                let Frame::DiscardHand {
                    player,
                    ref mut count,
                    limit,
                } = *state.stack.last_mut().unwrap()
                else {
                    unreachable!()
                };
                let hand = &mut state.players[player as usize].hand;
                let pos = hand.iter().position(|&c| c == cid).unwrap();
                hand.remove(pos);
                state.discard.push(cid);
                *count -= 1;
                let done = match limit {
                    Some(lim) => hand.len() <= lim || hand.is_empty(),
                    None => *count <= 0 || hand.is_empty(),
                };
                (player, done)
            };
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::PublicLeaveHand {
                    player: p,
                    card: cid,
                }
            });
            if done {
                state.stack.pop();
            }
        }
        Frame::MarineReefOrder { .. } => E::marine_reef_order_apply(state, option, data),
        Frame::ActBuild { .. } => actions::build::apply(state, option, data),
        Frame::ActCards { .. } => actions::cards::apply(state, option, data),
        Frame::CardsVariantClever { .. } => actions::cards::clever_apply(state, option),
        Frame::ActAssociation { .. } => actions::association::apply(state, option, data),
        Frame::MarineProjectRewardOrder { .. } => E::project_reward_apply(state, option, data),
        Frame::AbSnap { .. } => match *option {
            ActionKey::Skip => {
                state.stack.pop();
            }
            ActionKey::Replenish => {
                if let Some(Frame::AbSnap {
                    ref mut can_replenish,
                    ..
                }) = state.stack.last_mut()
                {
                    *can_replenish = false;
                }
                E::refill_display(state, false, data);
            }
            ActionKey::TakeFolder(folder) => {
                let p = state.stack.last().unwrap().player();
                let cid = E::take_from_display(state, folder as usize, data);
                E::to_hand(state, p, cid, true);
                let done = {
                    let Frame::AbSnap {
                        ref mut left,
                        ref mut can_replenish,
                        ref mut replenish_between,
                        ..
                    } = *state.stack.last_mut().unwrap()
                    else {
                        unreachable!()
                    };
                    *left -= 1;
                    *can_replenish = *replenish_between && *left > 0;
                    *replenish_between = false;
                    *left <= 0
                };
                if done {
                    state.stack.pop();
                }
            }
            _ => panic!("illegal option {option:?} for AbSnap"),
        },
        Frame::AbHunter { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::AbHunter {
                player: p,
                mut cards,
            } = frame
            else {
                unreachable!()
            };
            if let ActionKey::TakeCard(cid) = *option {
                let pos = cards.iter().position(|&c| c == cid).unwrap();
                cards.remove(pos);
                E::to_hand(state, p, cid, true);
            }
            state.discard.extend_from_slice(&cards);
        }
        Frame::AbSun { .. } => {
            let (p, pop_now) = {
                let Frame::AbSun {
                    player,
                    ref mut left,
                } = *state.stack.last_mut().unwrap()
                else {
                    unreachable!()
                };
                *left -= 1;
                let hand_len = state.players[player as usize].hand.len();
                let pop_now = matches!(option, ActionKey::Done)
                    || *left <= 0
                    || (matches!(option, ActionKey::Sell(_)) && hand_len <= 1);
                (player, pop_now)
            };
            if pop_now {
                state.stack.pop();
            }
            if let ActionKey::Sell(cid) = *option {
                let hand = &mut state.players[p as usize].hand;
                let pos = hand.iter().position(|&c| c == cid).unwrap();
                hand.remove(pos);
                state.discard.push(cid);
                crate::public_events::emit_if(state.probing_venom, || {
                    crate::public_events::PublicEvent::PublicLeaveHand {
                        player: p,
                        card: cid,
                    }
                });
                E::gain(
                    state,
                    p,
                    ResourceKind::Money,
                    T::SUN_BATHING_PRICE,
                    MarineEffectSource::Static("gain"),
                    data,
                );
            }
        }
        Frame::MarineDigging { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineDigging { player: p, left } = frame else {
                unreachable!()
            };
            if matches!(option, ActionKey::Skip) {
                return;
            }
            if left > 1 {
                state.push(Frame::MarineDigging {
                    player: p,
                    left: left - 1,
                });
            }
            match *option {
                ActionKey::DiscardDisplay(folder) => {
                    E::discard_from_display(state, folder as usize, false, data);
                    E::refill_display(state, false, data);
                }
                ActionKey::DiscardHand(cid) => {
                    let hand = &mut state.players[p as usize].hand;
                    let pos = hand.iter().position(|&c| c == cid).unwrap();
                    hand.remove(pos);
                    state.discard.push(cid);
                    crate::public_events::emit_if(state.probing_venom, || {
                        crate::public_events::PublicEvent::PublicLeaveHand {
                            player: p,
                            card: cid,
                        }
                    });
                    if let Some(drawn) = E::draw_from_deck(state) {
                        E::to_hand(state, p, drawn, false);
                    }
                }
                _ => panic!("illegal option {option:?} for MarineDigging"),
            }
        }
        Frame::MarineTakeInRange { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player();
            match *option {
                ActionKey::Display(idx) => {
                    let c = E::take_from_display(state, idx as usize, data);
                    E::to_hand(state, p, c, true);
                }
                ActionKey::Deck => {
                    if let Some(c) = E::draw_from_deck(state) {
                        E::to_hand(state, p, c, false);
                    }
                }
                ActionKey::Skip => {}
                _ => panic!("illegal option {option:?} for MarineTakeInRange"),
            }
        }
        Frame::MarineReturnWorker { .. } => {
            let frame = state.stack.pop().unwrap();
            if let ActionKey::ReturnWorker(task) = *option {
                state.players[frame.player() as usize].workers_out[task.idx()] -= 1;
            }
        }
        Frame::MarineAdapt { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player() as usize;
            let ActionKey::Adapt(ref chosen) = *option else {
                panic!("illegal option {option:?} for MarineAdapt");
            };
            for &cid in chosen {
                let fcs = &mut state.players[p].final_cards;
                let pos = fcs.iter().position(|&c| c == cid).unwrap();
                fcs.remove(pos);
                state.final_discard.push(cid);
            }
            if !chosen.is_empty() {
                crate::public_events::emit_if(state.probing_venom, || {
                    crate::public_events::PublicEvent::FinalDiscardToPile {
                        player: p as u8,
                        cards: chosen.to_vec(),
                    }
                });
            }
        }
        Frame::MarineUniversitySearch { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineUniversitySearch { player: p, icon } = frame else {
                unreachable!()
            };
            if matches!(option, ActionKey::Search(_)) {
                E::search_icon(state, p, icon, false, data);
            }
        }
        Frame::MarineMark { .. } => {
            let frame = state.stack.pop().unwrap();
            if let ActionKey::Mark(folder) = *option {
                if let Some(cid) = state.display[folder as usize] {
                    state.set_display_mark(cid, frame.player());
                }
            }
        }
        Frame::ArchaeologistBonus { .. } => {
            let frame = state.stack.pop().unwrap();
            if let ActionKey::CopyUncoveredBonus(cell) = *option {
                if let Some(bonus) = data.map(state.map_id_for(frame.player())).cells[cell.index()].bonus {
                    let reward = [crate::data::Map0Def::placement_reward(bonus)];
                    E::apply_map_rewards(state, frame.player(), &reward, data);
                }
            }
        }
        Frame::PaidSponsor { .. } => actions::sponsors::paid_apply(state, option, data),
        Frame::ActAnimals { .. } => actions::animals::apply(state, option, data),
        Frame::MarineAnimalsReputation { .. } => {
            let frame = state.stack.pop().unwrap();
            if matches!(option, ActionKey::Reputation) {
                E::gain(
                    state,
                    frame.player(),
                    ResourceKind::Reputation,
                    1,
                    MarineEffectSource::Static("gain"),
                    data,
                );
            }
        }
        Frame::MoveAquarium { .. } => actions::relocate::aquarium_apply(state, option, data),
        Frame::MoveAnimals { .. } => actions::relocate::base_move_apply(state, option, data),
        Frame::AbDig { .. } => abilities::ab_dig_apply(state, option, data),
        Frame::WazaKind { .. } => sponsors::base_waza_apply(state, option, data),
        Frame::OkapiStable { .. } => sponsors::base_okapi_apply(state, option, data),
        Frame::MarineHunterProof { .. } => marine::hunter_proof_apply(state, option, data),
        Frame::MarineTrade { .. } => marine::trade_apply(state, option),
        Frame::MarineSharkAttack { .. } => marine::shark_apply(state, option, data),
        Frame::MarineSawing { .. } => marine::sawing_apply(state, option, data),
        Frame::MarineGlide { .. } => marine::glide_apply(state, option, data),
        Frame::MarineGlideReward { .. } => marine::glide_reward_apply(state, option, data),
        Frame::MarinePouch { .. } => marine::pouch_apply(state, option, data),
        Frame::MarineScuba { .. } => marine::scuba_apply(state, option),
        Frame::MarineSymbiosis { .. } => marine::symbiosis_apply(state, option, data),
        Frame::AbPick { .. } => abilities::ab_pick_apply(state, option),
        Frame::AbResist { .. } => abilities::ab_resist_apply(state, option),
        Frame::AbProject { .. } => abilities::ab_project_apply(state, option),
        Frame::AbBoost { .. } => abilities::ab_boost_apply(state, option),
        Frame::AbPilferPick { .. } => {
            let frame = state.stack.pop().unwrap();
            if let ActionKey::Target(q) = *option {
                abilities::offer_pilfer(state, frame.player(), q, data);
            }
        }
        Frame::AbPilfer { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::AbPilfer {
                player: victim,
                thief,
            } = frame
            else {
                unreachable!()
            };
            abilities::pilfer_transfer(state, thief, victim, matches!(option, ActionKey::Card));
        }
        Frame::AbHypnosisPick { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::AbHypnosisPick { player, reach, .. } = frame else {
                unreachable!()
            };
            if let ActionKey::Target(q) = *option {
                abilities::offer_hypnosis(state, player, q, reach, data);
            }
        }
        Frame::ActSponsors { .. } => actions::sponsors::apply(state, option, data),
        Frame::SponsorsMode { .. } => actions::sponsors::mode_apply(state, option),
        Frame::SponsorsExtraBefore { .. } | Frame::SponsorsExtraAfter { .. } => {
            actions::sponsors::extra_apply(state, option, data)
        }
        Frame::SponsorBuilding { .. } => actions::sponsors::building_apply(state, option, data),
        Frame::MarineSponsorWaza { .. } => sponsors::waza_apply(state, option, data),
        Frame::MarineSponsorDonate { .. } => sponsors::donate_apply(state, option, data),
        Frame::MarineSponsorExpedition { .. } => sponsors::expedition_apply(state, option, data),
        Frame::MarineSponsorExpand { .. } => sponsors::expand_apply(state, option, data),
        Frame::MarineReconstructLift { .. } => sponsors::lift_apply(state, option),
        Frame::MarineReconstructPlace { .. } => sponsors::relocate_apply(state, option, data),
        Frame::MarineSponsorPets { .. } => sponsors::pets_apply(state, option),
        Frame::Sell { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player();
            if let ActionKey::Sell(cid) = *option {
                let player = &mut state.players[p as usize];
                if let Some(pos) = player.hand.iter().position(|&c| c == cid) {
                    player.hand.remove(pos);
                }
                state.discard.push(cid);
                crate::public_events::emit_if(state.probing_venom, || {
                    crate::public_events::PublicEvent::PublicLeaveHand {
                        player: p,
                        card: cid,
                    }
                });
                state.turn_flags.harbor_used = true;
                E::gain(
                    state,
                    p,
                    ResourceKind::Money,
                    3,
                    MarineEffectSource::Static("gain"),
                    data,
                );
            }
        }
        Frame::AbPouch { .. } => sponsors::ab_pouch_apply(state, option, data),
        Frame::MapStoreCard { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player();
            if let ActionKey::StoreCard(cid) = *option {
                let pl = &mut state.players[p as usize];
                if let Some(pos) = pl.hand.iter().position(|&c| c == cid) {
                    pl.hand.remove(pos);
                }
                pl.stored_cards.push(cid);
                crate::public_events::emit_if(state.probing_venom, || {
                    crate::public_events::PublicEvent::StoreCardTuck { player: p }
                });
            }
        }
        Frame::MapContinentReward { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player();
            if let ActionKey::ClaimContinent(cont, rew) = *option {
                state.players[p as usize].claim_continent(cont);
                let mut effects: SmallVec<[crate::data::MapReward; 2]> = SmallVec::new();
                effects.push(E::continent_reward_effect(rew));
                let total_areas = data
                    .map(state.map_id_for(p))
                    .continent_areas
                    .iter()
                    .filter(|&&m| m != 0)
                    .count();
                if state.players[p as usize].claimed_continents.count_ones() as usize == total_areas
                {
                    effects.push(crate::data::MapReward::Gain(ResourceKind::Conservation, 1));
                }
                E::apply_map_rewards(state, p, &effects, data);
            }
        }
        Frame::MapRescueDigging { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MapRescueDigging { player: p, left } = frame else {
                unreachable!()
            };
            let discarded_cid: Option<CardId> = match *option {
                ActionKey::Skip => None,
                ActionKey::DiscardDisplay(folder) => state.display[folder as usize],
                ActionKey::DiscardHand(cid) => Some(cid),
                _ => panic!("illegal option {option:?} for MapRescueDigging"),
            };
            if !matches!(option, ActionKey::Skip) {
                if left > 1 {
                    state.push(Frame::MapRescueDigging {
                        player: p,
                        left: left - 1,
                    });
                }
                match *option {
                    ActionKey::DiscardDisplay(folder) => {
                        E::discard_from_display(state, folder as usize, false, data);
                        E::refill_display(state, false, data);
                    }
                    ActionKey::DiscardHand(cid) => {
                        let hand = &mut state.players[p as usize].hand;
                        let pos = hand.iter().position(|&c| c == cid).unwrap();
                        hand.remove(pos);
                        state.discard.push(cid);
                        crate::public_events::emit_if(state.probing_venom, || {
                            crate::public_events::PublicEvent::PublicLeaveHand {
                                player: p,
                                card: cid,
                            }
                        });
                        if let Some(drawn) = E::draw_from_deck(state) {
                            E::to_hand(state, p, drawn, false);
                        }
                    }
                    _ => unreachable!(),
                }
                if let Some(cid) = discarded_cid {
                    if state.discard.contains(&cid)
                        && state.players[p as usize].rescued_animals.len() < 3
                    {
                        let card = data.card(cid);
                        if card.card_type == CardType::Animal && !card.tags.contains(&Icon::Pet) {
                            state.push(Frame::MapRescueAnimal {
                                player: p,
                                card: cid,
                            });
                        }
                    }
                }
            }
        }
        Frame::MapRescueAnimal { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MapRescueAnimal { player: p, card } = frame else {
                unreachable!()
            };
            if matches!(option, ActionKey::Rescue(_)) {
                let before = state.players[p as usize].icons(data);
                if let Some(pos) = state.discard.iter().position(|&c| c == card) {
                    state.discard.remove(pos);
                }
                state.players[p as usize].zoo_cards.push(card);
                if !state.players[p as usize].rescued_animals.contains(&card) {
                    state.players[p as usize].rescued_animals.push(card);
                }
                let cdef = data.card(card);
                let mut played_icons: SmallVec<[(Icon, u8); 6]> = SmallVec::new();
                for ic in Icon::ALL {
                    let n = cdef.printed_icons[ic.idx()];
                    if n > 0 {
                        played_icons.push((ic, n));
                    }
                }
                E::with_marine_collector(state, p, false, data, |st| {
                    E::icons_played(st, p, &played_icons, &before, data);
                    let c227 = data.special.c227;
                    match st.players[p as usize].waza_kind(c227) {
                        Some(WazaKind::Small) if cdef.is_small => {
                            E::gain(
                                st,
                                p,
                                ResourceKind::Appeal,
                                2,
                                MarineEffectSource::Card(c227),
                                data,
                            );
                        }
                        Some(WazaKind::Large) if cdef.is_large => {
                            E::gain(
                                st,
                                p,
                                ResourceKind::Appeal,
                                4,
                                MarineEffectSource::Card(c227),
                                data,
                            );
                        }
                        _ => {}
                    }
                });
            }
        }
        auto => panic!("choice_apply called on auto frame {}", auto.kind_str()),
    }
}

// ---- Auto frame resolution --------------------------------------------------

fn auto_resolve(state: &mut GameState, data: &GameData) {
    match state.stack.last().expect("auto_resolve empty stack") {
        Frame::DraftRound { .. } => {
            state.stack.pop();
            if let Some(selections) = draft::advance(state) {
                let n = state.n_players();
                for seat in 0..n {
                    let mut others = [
                        ActionKind::Build,
                        ActionKind::Cards,
                        ActionKind::Association,
                        ActionKind::Sponsors,
                    ];
                    state.rng.shuffle(&mut others);
                    let mut slots = SmallVec::new();
                    slots.push(ActionKind::Animals);
                    slots.extend_from_slice(&others);
                    state.players[seat].slots = slots;
                    for card in selections[seat] {
                        state.players[seat].action_variants[card.action.idx()] = card.variant;
                    }
                }
                personal_setup(state, data);
            }
        }
        Frame::TurnEnd { .. } => {
            let (p, phase) = match *state.stack.last().unwrap() {
                Frame::TurnEnd { player, phase } => (player, phase),
                _ => unreachable!(),
            };
            if phase == 0 {
                let action = state.turn.as_ref().unwrap().action;
                if state.is_marine() {
                    let mult_left = state.turn.as_ref().map_or(0, |t| t.multiplier_left);
                    if mult_left > 0 {
                        state.push(Frame::MultiplierRepeat { player: p });
                        return;
                    }
                } else if E::tokens_on(state, p, action).contains(&TokenKind::Multiplier) {
                    E::remove_action_token(state, p, action, TokenKind::Multiplier);
                    state.push(Frame::MultiplierRepeat { player: p });
                    return;
                }
                if let Some(Frame::TurnEnd { ref mut phase, .. }) = state.stack.last_mut() {
                    *phase = 1;
                }
                let action = state.turn.as_ref().unwrap().action;
                E::move_action_to_front(state, p, action);
                let after = std::mem::take(&mut state.turn.as_mut().unwrap().after);
                for f in after.into_iter().rev() {
                    if matches!(f, Frame::MarineMark { .. })
                        && !E::has_markable_display_animal(state, data)
                    {
                        continue;
                    }
                    state.push(f);
                }
                return;
            }
            if phase == 1 && state.is_marine() {
                if let Some(Frame::TurnEnd { ref mut phase, .. }) = state.stack.last_mut() {
                    *phase = 2;
                }
                if E::harbor_active(state, p, data)
                    && !state.turn_flags.harbor_used
                    && !state.players[p as usize].hand.is_empty()
                {
                    state.push(Frame::Sell { player: p });
                    return;
                }
            }
            state.stack.pop();
            state.players[p as usize].turns_taken += 1;
            state.players[p as usize].camouflages.clear();
            if state.is_marine() && !state.turn_flags.venom_settled {
                if E::has_venom(state, p) && !state.turn_flags.venom_removed_own {
                    if state.players[p as usize].money < T::VENOM_COST {
                        state.turn_flags.venom_unpaid = true;
                        if state.probing_venom {
                            state.probe_venom_unpaid = true;
                        }
                    }
                    let pay = state.players[p as usize].money.min(T::VENOM_COST);
                    state.players[p as usize].money -= pay;
                }
                state.turn_flags.venom_settled = true;
            }
            E::refill_display(state, false, data);
            state.turn = None;
            check_end(state, false);
            state.push(Frame::NextTurn { player: p });
            if let Some(bb) = state.break_by {
                state.push(Frame::Break {
                    player: bb,
                    phase: 0,
                    order: SmallVec::new(),
                });
            }
        }
        Frame::ExtraEnd { .. } => {
            let (p, owner, phase) = match *state.stack.last().unwrap() {
                Frame::ExtraEnd {
                    player,
                    owner,
                    phase,
                } => (player, owner, phase),
                _ => unreachable!(),
            };
            if phase == 0 {
                let mult_left = state.turn.as_ref().map_or(0, |t| t.multiplier_left);
                if state.is_marine() && owner == p && mult_left > 0 {
                    state.push(Frame::MultiplierRepeat { player: p });
                    return;
                }
                if let Some(Frame::ExtraEnd { ref mut phase, .. }) = state.stack.last_mut() {
                    *phase = 1;
                }
                let action = state.turn.as_ref().unwrap().action;
                E::move_action_to_front(state, owner, action);
                state.borrowed = None;
                let after = std::mem::take(&mut state.turn.as_mut().unwrap().after);
                for f in after.into_iter().rev() {
                    if matches!(f, Frame::MarineMark { .. })
                        && !E::has_markable_display_animal(state, data)
                    {
                        continue;
                    }
                    state.push(f);
                }
                return;
            }
            state.stack.pop();
            let outer = state.turn.take().and_then(|t| t.outer).map(|b| *b);
            state.turn = outer;
        }
        Frame::NextTurn { .. } => {
            state.stack.pop();
            if let Some(ft) = state.final_turns {
                if ft == 0 {
                    state.push(Frame::FinalScoring {
                        player: state.current,
                        phase: 0,
                    });
                    return;
                }
                state.final_turns = Some(ft - 1);
            }
            state.current = (state.current + 1) % (state.n_players() as u8);
            state.turn_flags = TurnFlags::default();
            for pl in &mut state.players {
                pl.camouflages.clear();
            }
            state.push(Frame::Turn {
                player: state.current,
            });
        }
        Frame::Break { .. } => {
            let (break_player, phase) = match *state.stack.last().unwrap() {
                Frame::Break { player, phase, .. } => (player, phase),
                _ => unreachable!(),
            };
            if phase == 0 {
                if let Some(Frame::Break { ref mut phase, .. }) = state.stack.last_mut() {
                    *phase = 1;
                }
                let n = state.n_players();
                for seat in (0..n).rev() {
                    let lim = state.players[seat].hand_limit();
                    if state.players[seat].hand.len() > lim {
                        state.push(Frame::DiscardHand {
                            player: seat as u8,
                            count: 1,
                            limit: Some(lim),
                        });
                    }
                }
            } else if phase == 1 {
                for pl in &mut state.players {
                    pl.workers_out = [0; 4];
                    for toks in &mut pl.action_tokens {
                        toks.clear();
                    }
                }
                state.partner_zoos_available = 0b1_1111;
                state.universities_available = University::Hand.bit()
                    | University::Science2.bit()
                    | University::ScienceRep.bit();
                if state.is_marine() {
                    state.turn_flags = TurnFlags::default();
                    if let Some(ref mut turn) = state.turn {
                        turn.pavilion_x_paid = 0;
                    }
                }
                state.animal_university_taken = false;
                for idx in 0..2 {
                    if state.display[idx].is_some() {
                        E::discard_from_display(state, idx, false, data);
                    }
                }
                E::refill_display(state, false, data);
                let n = state.n_players();
                if let Some(Frame::Break {
                    ref mut phase,
                    ref mut order,
                    ..
                }) = state.stack.last_mut()
                {
                    *phase = 2;
                    order.clear();
                    for i in 0..n {
                        order.push(((break_player as usize + i) % n) as u8);
                    }
                }
                crate::public_events::emit_if(state.probing_venom, || {
                    let mut money = [0i32; MAX_PLAYERS];
                    let mut appeal = [0i32; MAX_PLAYERS];
                    let mut conservation = [0i32; MAX_PLAYERS];
                    for (i, pl) in state.players.iter().enumerate() {
                        money[i] = pl.money;
                        appeal[i] = pl.appeal;
                        conservation[i] = pl.conservation;
                    }
                    crate::public_events::PublicEvent::BreakIncomeBegin {
                        money,
                        appeal,
                        conservation,
                    }
                });
            } else if phase == 2 {
                if state.is_marine() {
                    E::refill_display(state, false, data);
                }
                let next_seat = {
                    let Frame::Break {
                        ref mut phase,
                        ref mut order,
                        ..
                    } = *state.stack.last_mut().unwrap()
                    else {
                        unreachable!()
                    };
                    if order.is_empty() {
                        *phase = 3;
                        None
                    } else {
                        Some(order.remove(0))
                    }
                };
                if let Some(p) = next_seat {
                    if state.promo_packs != 0 && E::push_arcade_break_order(state, p, data) {
                        return;
                    }
                    if E::push_marine_break_order_if_needed(state, p, data) {
                        return;
                    }
                    let base_income = T::appeal_income(state.players[p as usize].appeal)
                        + state.players[p as usize]
                            .zoo
                            .kiosk_income(&data.map(state.map_id_for(p)).bits);
                    E::gain(
                        state,
                        p,
                        ResourceKind::Money,
                        base_income,
                        MarineEffectSource::Static("income"),
                        data,
                    );
                    if !state.is_marine() {
                        E::token_income(state, p, data);
                        let zc: Vec<CardId> = state.players[p as usize]
                            .zoo_cards
                            .iter()
                            .copied()
                            .rev()
                            .collect();
                        for cid in zc {
                            let num = data.card(cid).card_num;
                            if sponsors::has_break_income(num) && !matches!(num, 265 | 274) {
                                sponsors::run_income(state, p, cid, data);
                            }
                        }
                        // BREAK_INCOME_HOOKS: _restaurant_income, _ice_cream, _new_maps_income
                        let flat = E::flat_map_income_amount(state, p, data);
                        let mdef = data.map(state.map_id_for(p));
                        let occ = state.players[p as usize].zoo.occ_mask;
                        for reg in mdef.regions.iter().rev() {
                            if (occ & reg.cells_mask) == reg.cells_mask {
                                state.push(Frame::MapRegionIncome {
                                    player: p,
                                    region: reg.id,
                                });
                            }
                        }
                        if flat > 0 {
                            E::gain(
                                state,
                                p,
                                ResourceKind::Money,
                                flat,
                                MarineEffectSource::Static("income"),
                                data,
                            );
                        }
                    } else {
                        let flat = E::flat_map_income_amount(state, p, data);
                        if flat > 0 {
                            E::gain(
                                state,
                                p,
                                ResourceKind::Money,
                                flat,
                                MarineEffectSource::Static("income"),
                                data,
                            );
                        }
                    }
                }
            } else {
                crate::public_events::emit_if(state.probing_venom, || {
                    let mut money = [0i32; MAX_PLAYERS];
                    let mut appeal = [0i32; MAX_PLAYERS];
                    let mut conservation = [0i32; MAX_PLAYERS];
                    for (i, pl) in state.players.iter().enumerate() {
                        money[i] = pl.money;
                        appeal[i] = pl.appeal;
                        conservation[i] = pl.conservation;
                    }
                    crate::public_events::PublicEvent::BreakIncomeEnd {
                        money,
                        appeal,
                        conservation,
                    }
                });
                state.stack.pop();
                state.break_pos = 0;
                state.break_by = None;
                check_end(state, true);
            }
        }
        Frame::FinalScoring { .. } => {
            let phase = match *state.stack.last().unwrap() {
                Frame::FinalScoring { phase, .. } => phase,
                _ => unreachable!(),
            };
            if phase == 0 {
                if let Some(Frame::FinalScoring { ref mut phase, .. }) = state.stack.last_mut() {
                    *phase = 1;
                }
                if !state.final_card_discarded {
                    E::push_final_card_discards(state);
                }
                return;
            }
            state.stack.pop();
            scoring::apply_final_scoring(state, data, false);
            let scores: SmallVec<[i32; MAX_PLAYERS]> = state
                .players
                .iter()
                .map(|pl| pl.victory_points())
                .collect();
            state.scores = Some(scores);
            state.stack.clear();
            state.over = true;
        }
        Frame::BreakIncomeEntry { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::BreakIncomeEntry { player: p, item } = frame else {
                unreachable!()
            };
            E::run_break_income_entry(state, p, item, data);
        }
        Frame::ContinueReputation { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::ContinueReputation {
                player: p,
                remaining,
            } = frame
            else {
                unreachable!()
            };
            E::gain_reputation(state, p, remaining, data);
        }
        Frame::MarineDevRewards { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineDevRewards {
                player: p,
                kind,
                slot,
            } = frame
            else {
                unreachable!()
            };
            E::development_rewards(state, p, kind, slot, data);
        }
        Frame::MarineMapReward { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineMapReward { player: p, reward } = frame else {
                unreachable!()
            };
            E::execute_marine_map_reward(state, p, reward, data);
        }
        Frame::MarineEffectItem { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineEffectItem { player: p, item } = frame else {
                unreachable!()
            };
            E::run_marine_effect_item(state, p, item, data);
        }
        Frame::MarineReefGroup { .. } => {
            let frame = state.stack.pop().unwrap();
            marine::reef_group_resolve(state, frame.player(), data);
        }
        Frame::MarineAnimalContinue { .. } => actions::animals::marine_animal_continue(state, data),
        Frame::MarineHunterOffer { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineHunterOffer { player, count } = frame else {
                unreachable!()
            };
            marine::hunter_offer_resolve(state, player, count, data);
        }
        Frame::MarinePilferConservation { .. } => {
            let frame = state.stack.pop().unwrap();
            abilities::pilfer_stat(state, frame.player(), true, data);
        }
        Frame::MarineHypnosisExecute { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineHypnosisExecute { player, owner } = frame else {
                unreachable!()
            };
            let mut acts: SmallVec<[ActionKind; 5]> = SmallVec::new();
            acts.extend_from_slice(&state.players[owner as usize].slots[..3]);
            state.push(Frame::ExtraAction {
                player,
                owner,
                actions: acts,
                optional: true,
                borrowed_take_x: true,
            });
        }
        Frame::BuildContinue { .. } => actions::build::build_continue(state, data),
        Frame::MarineAssociationSurplus { .. } => {
            let frame = state.stack.pop().unwrap();
            E::gain(
                state,
                frame.player(),
                ResourceKind::XToken,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        Frame::MarineProjectCube { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineProjectCube { player: p, token } = frame else {
                unreachable!()
            };
            E::take_map_token(state, p, token, data);
        }
        Frame::MarineProjectRewards { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineProjectRewards {
                player: p,
                source,
                program,
            } = frame
            else {
                unreachable!()
            };
            for item in program.into_iter().rev() {
                state.push(Frame::MarineProjectEffect {
                    player: p,
                    source,
                    item,
                });
            }
        }
        Frame::MarineProjectEffect { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MarineProjectEffect {
                player: p,
                source,
                item,
            } = frame
            else {
                unreachable!()
            };
            E::run_project_effect(state, p, source, item, data);
        }
        Frame::Archaeologist { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player();
            let occ = state.players[p as usize].zoo.occ_mask;
            let any_uncovered = data
                .map(state.map_id_for(p))
                .cells
                .iter()
                .any(|c| c.bonus.is_some() && (occ & c.id.bit()) == 0);
            if any_uncovered {
                state.push(Frame::ArchaeologistBonus { player: p });
            }
        }
        Frame::SponsorsContinue { .. } => actions::sponsors::sponsors_continue(state, data),
        Frame::SponsorsMain { .. } => actions::sponsors::sponsors_main(state, data),
        Frame::SponsorsIncomeEnd { .. } => {
            state.stack.pop();
            if let Some(ref mut turn) = state.turn {
                turn.sponsors_income_bonus = None;
            }
        }
        Frame::MarineSponsorPavilions { .. } => {
            let frame = state.stack.pop().unwrap();
            let p = frame.player();
            let amt = state.players[p as usize].zoo.count(BuildingKind::Pavilion) as i32;
            E::gain(
                state,
                p,
                ResourceKind::Appeal,
                amt,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        Frame::MapContinentArrival { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MapContinentArrival { player, continent } = frame else {
                unreachable!()
            };
            E::offer_continent_reward(state, player, Some(continent), data);
        }
        Frame::MapRegionIncome { .. } => {
            let frame = state.stack.pop().unwrap();
            let Frame::MapRegionIncome { player: p, region } = frame else {
                unreachable!()
            };
            let mdef = data.map(state.map_id_for(p));
            if let Some(reg) = mdef.regions.iter().find(|r| r.id == region) {
                if (state.players[p as usize].zoo.occ_mask & reg.cells_mask) == reg.cells_mask {
                    E::apply_map_rewards(state, p, &reg.income, data);
                }
            }
        }
        other => panic!("auto_resolve called on choice frame {}", other.kind_str()),
    }
}

fn personal_setup(state: &mut GameState, data: &GameData) {
    let n = state.n_players();
    state.push(Frame::Turn { player: 0 });
    let deal_order: SmallVec<[usize; MAX_PLAYERS]> = if state.is_marine() {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    for seat in deal_order {
        let mut fcs = SmallVec::new();
        for _ in 0..2 {
            if let Some(c) = state.final_deck.pop() {
                crate::public_events::emit_if(state.probing_venom, || {
                    crate::public_events::PublicEvent::FinalDeckPopped
                });
                fcs.push(c);
            }
        }
        state.players[seat].final_cards = fcs;
        let mut hand = Vec::with_capacity(T::SETUP_DRAW);
        for _ in 0..T::SETUP_DRAW {
            if let Some(c) = state.deck.pop() {
                crate::public_events::emit_if(state.probing_venom, || {
                    crate::public_events::PublicEvent::DeckPopped
                });
                hand.push(c);
            }
        }
        state.players[seat].hand = hand;
        if data.map(state.map_id_for(seat as u8)).is_lagoon {
            E::search_deck(state, seat as u8, |cid| data.card(cid).is_person_sponsor, true);
        }
    }
    for seat in (0..n).rev() {
        state.push(Frame::SetupKeep { player: seat as u8 });
    }
}

pub fn winners(state: &GameState) -> SmallVec<[u8; MAX_PLAYERS]> {
    scoring::winners(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::game_data;

    #[test]
    fn opening_draft_and_setup_runs() {
        let data = game_data();
        let mut st = new_game(0, data, true);
        assert!(!st.over);
        assert_eq!(st.stack.last().unwrap().kind_str(), "action_draft");
        assert_eq!(to_move(&st), 0);
        // Complete 3 rounds of draft (6 picks) + 2 setup keeps = 8 choices
        for _ in 0..8 {
            let opts = legal_options(&st, data);
            assert!(!opts.is_empty());
            step_trusted(&mut st, &opts[0], data);
        }
        assert_eq!(st.stack.last().unwrap().kind_str(), "turn");
        assert_eq!(to_move(&st), 0);
        assert_eq!(st.players[0].hand.len(), 4);
        assert_eq!(st.players[1].hand.len(), 4);
        assert_eq!(st.players[0].slots.len(), 5);
        assert_eq!(st.players[1].slots.len(), 5);
    }

    #[test]
    fn full_unfiltered_games_and_clone_isolation() {
        let data = game_data();
        for seed in 0..5u64 {
            let mut st = new_game(seed, data, false);
            let mut r = 0x1234_5678_9ABC_DEF0u64 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut steps = 0usize;
            while !st.over && steps < 5000 {
                let opts = legal_options(&st, data);
                assert!(!opts.is_empty());
                if steps == 60 {
                    // Clone isolation check: stepping a clone must never mutate original
                    let snap_before = st.to_snapshot_json(data);
                    let mut clone_st = st.clone();
                    for _ in 0..25 {
                        if clone_st.over {
                            break;
                        }
                        let copts = legal_options(&clone_st, data);
                        step_trusted(&mut clone_st, &copts[0], data);
                    }
                    let snap_after = st.to_snapshot_json(data);
                    assert_eq!(snap_before, snap_after, "clone mutation leaked to parent!");
                    // Zero-mutation projected_final_vps check
                    let _vps = scoring::projected_final_vps(&st, data);
                    assert_eq!(snap_before, st.to_snapshot_json(data));
                }
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                step_trusted(&mut st, &opts[(r as usize) % opts.len()], data);
                steps += 1;
            }
            assert!(st.over, "game {seed} did not terminate within 5000 steps");
            assert!(st.scores.is_some());
            assert!(!winners(&st).is_empty());
        }
    }
}
