//! Sponsors action (`arknova/actions/sponsors.py`) with all 4 Marine Worlds action-card variants,
//! unique building placement, and paid_sponsor.

use crate::data::GameData;
use crate::effects as E;
use crate::hex::Zoo;
use crate::ids::{ActionKind, BuildingKind, CardId, CardType, Icon, ResourceKind};
use crate::sponsors;
use crate::state::{
    ActionKey, Frame, GameState, MarineEffectItem, MarineEffectOp, MarineEffectSource, Player,
    SponsorMode,
};
use smallvec::SmallVec;

pub fn building_spots_on_zoo(
    zoo: &Zoo,
    player: &Player,
    card_id: CardId,
    data: &GameData,
) -> Option<Vec<u64>> {
    let spec = data.card(card_id).marine_building.as_ref()?;
    let build2 = player.is_upgraded(ActionKind::Build);
    let any_terrain = player.has_card(data.special.c219);
    Some(zoo.sponsor_building_spots(data.map(zoo.map_id), spec, build2, any_terrain, player.is_marine))
}

pub fn building_spots(
    state: &GameState,
    p: u8,
    card_id: CardId,
    data: &GameData,
) -> Option<Vec<u64>> {
    let player = &state.players[p as usize];
    building_spots_on_zoo(&player.zoo, player, card_id, data)
}

pub fn can_play(state: &GameState, p: u8, card_id: CardId, data: &GameData) -> bool {
    let card = data.card(card_id);
    if card.card_type != CardType::Sponsor {
        return false;
    }
    if !sponsors::meets_requirements(state, p, card, data) {
        return false;
    }
    match building_spots(state, p, card_id, data) {
        None => true,
        Some(spots) => !spots.is_empty(),
    }
}

#[inline]
fn sponsor_level(state: &GameState, p: u8, card_id: CardId, data: &GameData) -> i32 {
    (data.card(card_id).level + E::hollywood_level_delta(state, p, data)).max(0)
}

fn finish_marine_sponsor(
    state: &mut GameState,
    p: u8,
    card_id: CardId,
    icons_before: [u8; Icon::COUNT],
    building_cells: Option<u64>,
    skip_printed: bool,
    data: &GameData,
) {
    let card = data.card(card_id);
    let src = MarineEffectSource::Card(card_id);
    E::with_marine_collector(state, p, false, data, |st| {
        if !skip_printed {
            if card.appeal != 0 {
                E::gain(st, p, ResourceKind::Appeal, card.appeal, src, data);
            }
            if card.conservation != 0 {
                E::gain(
                    st,
                    p,
                    ResourceKind::Conservation,
                    card.conservation,
                    src,
                    data,
                );
            }
            if card.reputation != 0 {
                E::gain(st, p, ResourceKind::Reputation, card.reputation, src, data);
            }
        }
        if sponsors::has_marine_immediate(card.card_num) {
            E::collect_marine_item(
                st,
                p,
                MarineEffectItem {
                    source: src,
                    op: MarineEffectOp::SponsorImmediate(card_id),
                },
            );
        }
        let mut played_icons: SmallVec<[(Icon, u8); 6]> = SmallVec::new();
        for ic in Icon::ALL {
            let n = card.printed_icons[ic.idx()];
            if n > 0 {
                played_icons.push((ic, n));
            }
        }
        E::icons_played(st, p, &played_icons, &icons_before, data);
        if let Some(cells) = building_cells {
            let mb = card.marine_building.as_ref().unwrap();
            let bkind = if card.card_num == 279 {
                BuildingKind::Tunnel
            } else {
                BuildingKind::Unique
            };
            let repeats = if card.card_num == 271 { 2 } else { 1 };
            E::place_building(st, p, bkind, mb.size, cells, Some(card_id), repeats, data);
        }
    });
}

pub fn play_sponsor(state: &mut GameState, p: u8, card_id: CardId, data: &GameData) {
    let icons_before = state.players[p as usize].icons(data);
    state.players[p as usize].zoo_cards.push(card_id);
    sponsors::promo_on_sponsor_played(state, p, card_id, data);
    let card = data.card(card_id);
    if !state.is_marine() {
        let mut played_icons: SmallVec<[(Icon, u8); 6]> = SmallVec::new();
        let picons = card.printed_icons_for(false);
        for ic in Icon::ALL {
            let n = picons[ic.idx()];
            if n > 0 {
                played_icons.push((ic, n));
            }
        }
        E::icons_played(state, p, &played_icons, &icons_before, data);
        sponsors::run_base_immediate(state, p, card_id, data);
        let src = MarineEffectSource::Card(card_id);
        if card.reputation != 0 {
            E::gain(state, p, ResourceKind::Reputation, card.reputation, src, data);
        }
        if card.conservation_for(false) != 0 {
            E::gain(
                state,
                p,
                ResourceKind::Conservation,
                card.conservation_for(false),
                src,
                data,
            );
        }
        if card.appeal_for(false) != 0 {
            E::gain(state, p, ResourceKind::Appeal, card.appeal_for(false), src, data);
        }
        if card.marine_building.is_some() {
            state.push(Frame::SponsorBuilding {
                player: p,
                card: card_id,
                icons_before,
                skip_printed: false,
                base_mode: true,
            });
        }
        return;
    }
    sponsors::init_card_tokens(state, p, card_id, data);
    if card.marine_building.is_some() {
        if card.card_num == 281 {
            let src = MarineEffectSource::Card(card_id);
            if card.appeal != 0 {
                E::gain(state, p, ResourceKind::Appeal, card.appeal, src, data);
            }
            if card.conservation != 0 {
                E::gain(
                    state,
                    p,
                    ResourceKind::Conservation,
                    card.conservation,
                    src,
                    data,
                );
            }
            if card.reputation != 0 {
                E::gain(
                    state,
                    p,
                    ResourceKind::Reputation,
                    card.reputation,
                    src,
                    data,
                );
            }
            state.push(Frame::SponsorBuilding {
                player: p,
                card: card_id,
                icons_before,
                skip_printed: true,
                base_mode: false,
            });
        } else {
            state.push(Frame::SponsorBuilding {
                player: p,
                card: card_id,
                icons_before,
                skip_printed: false,
                base_mode: false,
            });
        }
        return;
    }
    finish_marine_sponsor(state, p, card_id, icons_before, None, false, data);
}

#[derive(Copy, Clone, Debug)]
enum PlaySrc {
    Hand(CardId),
    Display(u8, CardId),
}

fn playable(
    state: &GameState,
    p: u8,
    budget: i32,
    upgraded: bool,
    discount: i32,
    data: &GameData,
) -> Vec<PlaySrc> {
    let player = &state.players[p as usize];
    let mut out = Vec::new();
    for &c in &player.hand {
        if can_play(state, p, c, data)
            && (sponsor_level(state, p, c, data) - discount).max(0) <= budget
        {
            out.push(PlaySrc::Hand(c));
        }
    }
    if upgraded {
        for i in E::cards_in_range(state, p) {
            if let Some(c) = state.display[i as usize] {
                let extra = (i as i32) + 1;
                if player.money >= extra
                    && can_play(state, p, c, data)
                    && (sponsor_level(state, p, c, data) - discount).max(0) <= budget
                {
                    out.push(PlaySrc::Display(i, c));
                }
            }
        }
    }
    out
}

pub fn start(state: &mut GameState, p: u8, strength: i32) {
    let variant = E::action_variant(state, p, ActionKind::Sponsors);
    let upgraded = E::is_upgraded(state, p, ActionKind::Sponsors);
    let budget = strength + i32::from(upgraded);
    if variant == 2 {
        if let Some(ref mut turn) = state.turn {
            turn.sponsors_income_bonus = Some((p, if upgraded { 5 } else { 3 }));
        }
        state.push(Frame::SponsorsIncomeEnd { player: p });
    }
    if (variant == 3 || variant == 4) && upgraded {
        state.push(Frame::SponsorsMode {
            player: p,
            strength,
            budget,
            played: 0,
            variant,
            upgraded,
            extra_used: false,
            coupon: false,
        });
    } else if variant == 1 || variant == 3 || variant == 4 {
        state.push(Frame::SponsorsExtraBefore {
            player: p,
            strength,
            budget,
            played: 0,
            variant,
            upgraded,
            extra_used: false,
            coupon: false,
            mode: None,
        });
    } else {
        state.push(Frame::ActSponsors {
            player: p,
            strength,
            budget,
            played: 0,
            variant,
            upgraded,
            extra_used: false,
            coupon: false,
            mode: None,
        });
    }
}

pub fn options(state: &GameState, frame: &Frame, data: &GameData) -> Vec<ActionKey> {
    let Frame::ActSponsors {
        player: p,
        strength: _,
        budget,
        played,
        upgraded,
        coupon,
        mode,
        ..
    } = *frame
    else {
        unreachable!()
    };
    let mut out = Vec::new();
    if played == 0 && mode != Some(SponsorMode::Cards) {
        out.push(ActionKey::Break);
    }
    let discounts: &[i32] = if coupon { &[0, 2] } else { &[0] };
    for &disc in discounts {
        for src in playable(state, p, budget, upgraded, disc, data) {
            let key = match src {
                PlaySrc::Hand(card) => ActionKey::SponsorPlay {
                    card,
                    discount: disc > 0,
                },
                PlaySrc::Display(folder, _) => ActionKey::SponsorPlayDisplay {
                    folder,
                    discount: disc > 0,
                },
            };
            out.push(key);
        }
    }
    if played > 0 || out.is_empty() {
        out.push(ActionKey::Done);
    }
    out
}

fn money_mode(state: &mut GameState, p: u8, strength: i32, upgraded: bool, data: &GameData) {
    let mult = if upgraded { 2 } else { 1 };
    E::gain(
        state,
        p,
        ResourceKind::Money,
        strength * mult,
        MarineEffectSource::Static("gain"),
        data,
    );
    E::advance_break(state, p, strength, data);
}

#[allow(clippy::too_many_arguments)]
fn after_extra(
    state: &mut GameState,
    p: u8,
    strength: i32,
    budget: i32,
    played: usize,
    variant: u8,
    upgraded: bool,
    extra_used: bool,
    coupon: bool,
    mode: Option<SponsorMode>,
) {
    if (variant == 1 || variant == 3 || variant == 4)
        && !extra_used
        && !(variant == 4 && upgraded && mode != Some(SponsorMode::Money))
    {
        state.push(Frame::SponsorsExtraAfter {
            player: p,
            strength,
            budget,
            played,
            variant,
            upgraded,
            extra_used,
            coupon,
            mode,
        });
    }
}

pub fn apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let (p, strength, budget, played, variant, upgraded, extra_used, coupon, mode) =
        match *state.stack.last().unwrap() {
            Frame::ActSponsors {
                player,
                strength,
                budget,
                played,
                variant,
                upgraded,
                extra_used,
                coupon,
                mode,
            } => (
                player, strength, budget, played, variant, upgraded, extra_used, coupon, mode,
            ),
            _ => unreachable!(),
        };

    match *option {
        ActionKey::Break | ActionKey::Done => {
            state.stack.pop();
            after_extra(
                state, p, strength, budget, played, variant, upgraded, extra_used, coupon, mode,
            );
            if matches!(option, ActionKey::Break) {
                money_mode(state, p, strength, upgraded, data);
            }
        }
        ActionKey::SponsorPlay { card, discount } => {
            let hand = &mut state.players[p as usize].hand;
            let pos = hand.iter().position(|&c| c == card).unwrap();
            hand.remove(pos);
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::PublicLeaveHand {
                    player: p,
                    card,
                }
            });
            finish_play_step(state, p, card, discount, data);
        }
        ActionKey::SponsorPlayDisplay { folder, discount } => {
            state.players[p as usize].money -= (folder as i32) + 1;
            let card = E::take_from_display(state, folder as usize, data);
            finish_play_step(state, p, card, discount, data);
        }
        _ => panic!("bad option {option:?} for ActSponsors"),
    }
}

fn finish_play_step(
    state: &mut GameState,
    p: u8,
    card_id: CardId,
    discount: bool,
    data: &GameData,
) {
    let disc_amt = if discount { 2 } else { 0 };
    let lvl_cost = (sponsor_level(state, p, card_id, data) - disc_amt).max(0);
    let (strength, budget, played, variant, upgraded, extra_used, coupon, mode) = {
        let Frame::ActSponsors {
            strength,
            ref mut budget,
            ref mut played,
            variant,
            upgraded,
            extra_used,
            ref mut coupon,
            mode,
            ..
        } = *state.stack.last_mut().unwrap()
        else {
            unreachable!()
        };
        *budget -= lvl_cost;
        if discount {
            *coupon = false;
        }
        *played += 1;
        (
            strength, *budget, *played, variant, upgraded, extra_used, *coupon, mode,
        )
    };
    if !upgraded {
        state.stack.pop();
        after_extra(
            state, p, strength, budget, played, variant, upgraded, extra_used, coupon, mode,
        );
    } else if state.is_marine() {
        state.push(Frame::SponsorsContinue { player: p });
    }
    play_sponsor(state, p, card_id, data);
}

pub fn sponsors_continue(state: &mut GameState, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let p = frame.player();
    if let Some(top) = state.stack.last() {
        if let Frame::ActSponsors {
            player,
            strength,
            budget,
            played,
            variant,
            upgraded,
            extra_used,
            coupon,
            mode,
        } = *top
        {
            if player == p {
                let opts = options(state, top, data);
                if opts.len() == 1 && matches!(opts[0], ActionKey::Done) {
                    state.stack.pop();
                    after_extra(
                        state, p, strength, budget, played, variant, upgraded, extra_used, coupon,
                        mode,
                    );
                }
            }
        }
    }
}

fn discardable(
    state: &GameState,
    p: u8,
    upgraded: bool,
    data: &GameData,
) -> SmallVec<[CardId; 12]> {
    state.players[p as usize]
        .hand
        .iter()
        .copied()
        .filter(|&cid| upgraded || data.card(cid).card_type == CardType::Sponsor)
        .collect()
}

pub fn mode_options(state: &GameState, frame: &Frame, data: &GameData) -> Vec<ActionKey> {
    let Frame::SponsorsMode {
        player: p,
        budget,
        variant,
        ..
    } = *frame
    else {
        unreachable!()
    };
    let mut out = vec![ActionKey::SponsorMoneyMode];
    let mut has_play = !playable(state, p, budget, true, 0, data).is_empty();
    if variant == 3 && !has_play {
        let disc_play = playable(state, p, budget, true, 2, data);
        for d_cid in discardable(state, p, true, data) {
            if disc_play.iter().any(|src| match *src {
                PlaySrc::Hand(c) | PlaySrc::Display(_, c) => c != d_cid,
            }) {
                has_play = true;
                break;
            }
        }
    }
    if has_play {
        out.push(ActionKey::SponsorPlayMode);
    }
    out
}

pub fn mode_apply(state: &mut GameState, option: &ActionKey) {
    let frame = state.stack.pop().unwrap();
    let Frame::SponsorsMode {
        player: p,
        strength,
        budget,
        played,
        variant,
        upgraded,
        extra_used,
        coupon,
    } = frame
    else {
        unreachable!()
    };
    let mode = if matches!(option, ActionKey::SponsorMoneyMode) {
        SponsorMode::Money
    } else {
        SponsorMode::Cards
    };
    if variant == 4 && mode == SponsorMode::Cards {
        state.push(Frame::ActSponsors {
            player: p,
            strength,
            budget,
            played,
            variant,
            upgraded,
            extra_used,
            coupon,
            mode: Some(mode),
        });
    } else {
        state.push(Frame::SponsorsExtraBefore {
            player: p,
            strength,
            budget,
            played,
            variant,
            upgraded,
            extra_used,
            coupon,
            mode: Some(mode),
        });
    }
}

pub fn extra_options(state: &GameState, frame: &Frame, data: &GameData) -> Vec<ActionKey> {
    let (is_before, p, budget, variant, upgraded, mode) = match *frame {
        Frame::SponsorsExtraBefore {
            player,
            budget,
            variant,
            upgraded,
            mode,
            ..
        } => (true, player, budget, variant, upgraded, mode),
        Frame::SponsorsExtraAfter {
            player,
            budget,
            variant,
            upgraded,
            mode,
            ..
        } => (false, player, budget, variant, upgraded, mode),
        _ => unreachable!(),
    };
    let player = &state.players[p as usize];
    let mut out = vec![ActionKey::Skip];
    if variant == 1 {
        if player.xtokens > 0 {
            out.push(ActionKey::XForMoney);
        }
        if player.money >= 5 {
            out.push(ActionKey::MoneyForX);
        }
        if upgraded {
            if player.xtokens > 0 {
                out.push(ActionKey::XForReputation);
            }
            if player.money >= 5 {
                out.push(ActionKey::MoneyForReputation);
            }
        }
        return out;
    }
    let discards = discardable(state, p, upgraded, data);
    if variant == 3 {
        for &cid in &discards {
            out.push(ActionKey::SponsorDiscardMoney(cid));
        }
        if is_before && upgraded && mode == Some(SponsorMode::Cards) {
            let disc_play = playable(state, p, budget, true, 2, data);
            for &cid in &discards {
                if disc_play.iter().any(|src| match *src {
                    PlaySrc::Hand(c) | PlaySrc::Display(_, c) => c != cid,
                }) {
                    out.push(ActionKey::SponsorDiscardCoupon(cid));
                }
            }
        }
    } else if upgraded {
        let paid: SmallVec<[CardId; 12]> = player
            .hand
            .iter()
            .copied()
            .filter(|&cid| {
                can_play(state, p, cid, data) && player.money >= sponsor_level(state, p, cid, data)
            })
            .collect();
        for &d_cid in &discards {
            for &p_cid in &paid {
                if d_cid != p_cid {
                    out.push(ActionKey::SponsorDiscardPlay(d_cid, p_cid));
                }
            }
        }
    } else {
        let folders: SmallVec<[u8; 6]> = state
            .display
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| {
                let cid = (*slot)?;
                if data.card(cid).card_type == CardType::Sponsor {
                    Some(i as u8)
                } else {
                    None
                }
            })
            .collect();
        if folders.is_empty() {
            for &d_cid in &discards {
                out.push(ActionKey::SponsorDiscardSnap(d_cid, None));
            }
        } else {
            for &d_cid in &discards {
                for &f in &folders {
                    out.push(ActionKey::SponsorDiscardSnap(d_cid, Some(f)));
                }
            }
        }
    }
    out
}

pub fn extra_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let (is_before, p, strength, budget, played, variant, upgraded, mut coupon, mode) = match frame
    {
        Frame::SponsorsExtraBefore {
            player,
            strength,
            budget,
            played,
            variant,
            upgraded,
            coupon,
            mode,
            ..
        } => (
            true, player, strength, budget, played, variant, upgraded, coupon, mode,
        ),
        Frame::SponsorsExtraAfter {
            player,
            strength,
            budget,
            played,
            variant,
            upgraded,
            coupon,
            mode,
            ..
        } => (
            false, player, strength, budget, played, variant, upgraded, coupon, mode,
        ),
        _ => unreachable!(),
    };

    let extra_used = !matches!(option, ActionKey::Skip);
    if matches!(option, ActionKey::SponsorDiscardCoupon(_)) {
        coupon = true;
    }
    if is_before {
        state.push(Frame::SponsorsMain {
            player: p,
            strength,
            budget,
            played,
            variant,
            upgraded,
            extra_used,
            coupon,
            mode,
        });
    }
    match *option {
        ActionKey::Skip => {}
        ActionKey::XForMoney => {
            state.players[p as usize].xtokens -= 1;
            E::gain(
                state,
                p,
                ResourceKind::Money,
                5,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        ActionKey::MoneyForX => {
            state.players[p as usize].money -= 5;
            E::gain(
                state,
                p,
                ResourceKind::XToken,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        ActionKey::XForReputation => {
            state.players[p as usize].xtokens -= 1;
            E::gain(
                state,
                p,
                ResourceKind::Reputation,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        ActionKey::MoneyForReputation => {
            state.players[p as usize].money -= 5;
            E::gain(
                state,
                p,
                ResourceKind::Reputation,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        ActionKey::SponsorDiscardMoney(d_cid) => {
            let hand = &mut state.players[p as usize].hand;
            let pos = hand.iter().position(|&c| c == d_cid).unwrap();
            hand.remove(pos);
            state.discard.push(d_cid);
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::PublicLeaveHand {
                    player: p,
                    card: d_cid,
                }
            });
            E::gain(
                state,
                p,
                ResourceKind::Money,
                4,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        ActionKey::SponsorDiscardCoupon(d_cid) => {
            let hand = &mut state.players[p as usize].hand;
            let pos = hand.iter().position(|&c| c == d_cid).unwrap();
            hand.remove(pos);
            state.discard.push(d_cid);
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::PublicLeaveHand {
                    player: p,
                    card: d_cid,
                }
            });
        }
        ActionKey::SponsorDiscardSnap(d_cid, folder) => {
            let hand = &mut state.players[p as usize].hand;
            let pos = hand.iter().position(|&c| c == d_cid).unwrap();
            hand.remove(pos);
            state.discard.push(d_cid);
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::PublicLeaveHand {
                    player: p,
                    card: d_cid,
                }
            });
            if let Some(f) = folder {
                let c = E::take_from_display(state, f as usize, data);
                E::to_hand(state, p, c, true);
            }
        }
        ActionKey::SponsorDiscardPlay(d_cid, play_cid) => {
            {
                let hand = &mut state.players[p as usize].hand;
                let pos = hand.iter().position(|&c| c == d_cid).unwrap();
                hand.remove(pos);
                state.discard.push(d_cid);
            }
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::PublicLeaveHand {
                    player: p,
                    card: d_cid,
                }
            });
            state.players[p as usize].money -= sponsor_level(state, p, play_cid, data);
            {
                let hand = &mut state.players[p as usize].hand;
                let pos = hand.iter().position(|&c| c == play_cid).unwrap();
                hand.remove(pos);
            }
            crate::public_events::emit_if(state.probing_venom, || {
                crate::public_events::PublicEvent::PublicLeaveHand {
                    player: p,
                    card: play_cid,
                }
            });
            play_sponsor(state, p, play_cid, data);
        }
        _ => panic!("bad option {option:?} for SponsorsExtra"),
    }
}

pub fn sponsors_main(state: &mut GameState, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let Frame::SponsorsMain {
        player: p,
        strength,
        budget,
        played,
        variant,
        upgraded,
        extra_used,
        coupon,
        mode,
    } = frame
    else {
        unreachable!()
    };
    if mode == Some(SponsorMode::Money) {
        after_extra(
            state, p, strength, budget, played, variant, upgraded, extra_used, coupon, mode,
        );
        money_mode(state, p, strength, upgraded, data);
    } else {
        state.push(Frame::ActSponsors {
            player: p,
            strength,
            budget,
            played,
            variant,
            upgraded,
            extra_used,
            coupon,
            mode,
        });
    }
}

pub fn building_options(
    state: &GameState,
    p: u8,
    card_id: CardId,
    data: &GameData,
) -> Vec<ActionKey> {
    let spots = building_spots(state, p, card_id, data).unwrap_or_default();
    if spots.is_empty() {
        assert!(
            !state.is_marine(),
            "mandatory sponsor building has no legal placement"
        );
        return vec![ActionKey::Skip];
    }
    spots.into_iter().map(ActionKey::PlaceSponsor).collect()
}

pub fn building_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let Frame::SponsorBuilding {
        player: p,
        card,
        icons_before,
        skip_printed,
        base_mode,
    } = frame
    else {
        unreachable!()
    };
    let cells = match *option {
        ActionKey::PlaceSponsor(mask) => Some(mask),
        _ => None,
    };
    if base_mode {
        if let Some(mask) = cells {
            let c = data.card(card);
            let mb = c.marine_building.as_ref().unwrap();
            let bkind = if c.card_num == 279 {
                BuildingKind::Tunnel
            } else {
                BuildingKind::Unique
            };
            let repeats = if c.card_num == 271 { 2 } else { 1 };
            E::place_building(state, p, bkind, mb.size, mask, Some(card), repeats, data);
        }
        return;
    }
    finish_marine_sponsor(state, p, card, icons_before, cells, skip_printed, data);
}

pub fn paid_options(
    state: &GameState,
    p: u8,
    free_people: bool,
    data: &GameData,
) -> Vec<ActionKey> {
    if state
        .stack
        .iter()
        .any(|f| matches!(f, Frame::SponsorBuilding { player, .. } if *player == p))
    {
        return vec![ActionKey::Skip];
    }
    let player = &state.players[p as usize];
    let mut out = Vec::new();
    if free_people {
        let mdef = data.map(state.map_id_for(p));
        if mdef.is_lagoon {
            for &c in &player.hand {
                // `board["people"]` in Lagoon excludes Promo #282 (`sponsors.py:371`)
                if c != data.special.c282
                    && data.card(c).is_person_sponsor
                    && can_play(state, p, c, data)
                {
                    out.push(ActionKey::SponsorPlay {
                        card: c,
                        discount: false,
                    });
                }
            }
        }
    } else {
        for &c in &player.hand {
            if can_play(state, p, c, data) && player.money >= sponsor_level(state, p, c, data) {
                out.push(ActionKey::SponsorPlay {
                    card: c,
                    discount: false,
                });
            }
        }
    }
    out.push(ActionKey::Skip);
    out
}

pub fn paid_apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame = state.stack.pop().unwrap();
    let Frame::PaidSponsor {
        player: p,
        token_card,
        free_people,
    } = frame
    else {
        unreachable!()
    };
    if let ActionKey::SponsorPlay { card, .. } = *option {
        if let Some(tc) = token_card {
            state.players[p as usize].dec_card_token(tc);
        }
        if !free_people {
            state.players[p as usize].money -= sponsor_level(state, p, card, data);
        }
        {
            let hand = &mut state.players[p as usize].hand;
            let pos = hand.iter().position(|&c| c == card).unwrap();
            hand.remove(pos);
        }
        crate::public_events::emit_if(state.probing_venom, || {
            crate::public_events::PublicEvent::PublicLeaveHand {
                player: p,
                card,
            }
        });
        play_sponsor(state, p, card, data);
    }
}
