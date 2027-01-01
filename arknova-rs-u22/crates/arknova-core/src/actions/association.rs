//! Association action (`arknova/actions/association.py`) with all 4 Marine Worlds action-card variants.

use crate::actions::animals as animals_act;
use crate::data::{GameData, MetricSpec};
use crate::effects as E;
use crate::ids::{
    ActionKind, AssocTask, BonusTile, CardId, CardType, Continent, Icon, ProjectCategory,
    ResourceKind, SupportRow,
};
use crate::marine;
use crate::scoring;
use crate::state::{
    ActionKey, Frame, GameState, MarineEffectSource, Player, ProjectPayment, ProjectProgramItem,
    ProjectSlotOwner, ProjectTarget, ProjectVerb, ReleaseChoice,
};
use crate::tables as T;
use smallvec::{smallvec, SmallVec};

fn workers_needed(player: &Player, task: AssocTask) -> Option<u8> {
    let out = player.workers_out[task.idx()];
    if out >= 2 {
        return None;
    }
    let need = if out == 0 { 1 } else { 2 };
    if player.active_workers() >= need {
        Some(need)
    } else {
        None
    }
}

fn task_value(player: &Player, task: AssocTask, data: &GameData) -> i32 {
    let v = task.value();
    if task == AssocTask::Project && player.has_card(data.special.c203) {
        v.min(T::VETERINARIAN_PROJECT_VALUE)
    } else {
        v
    }
}

fn breeding_cards(player: &Player, data: &GameData) -> SmallVec<[CardId; 2]> {
    let mut out = SmallVec::new();
    for cid in [data.special.c215, data.special.c218] {
        if player.has_card(cid) && player.card_token_int(cid) > 0 {
            out.push(cid);
        }
    }
    out
}

fn build_payment_combos(sources: &[ProjectPayment]) -> Vec<SmallVec<[ProjectPayment; 3]>> {
    let mut out = vec![SmallVec::new()];
    let n = sources.len();
    // Exact order matching Python `for count in range(1, n+1): combinations(sources, count)`
    for count in 1..=n {
        if count == 1 {
            for &s in sources {
                out.push(smallvec![s]);
            }
        } else if count == 2 {
            for i in 0..n {
                for j in (i + 1)..n {
                    out.push(smallvec![sources[i], sources[j]]);
                }
            }
        } else if count == 3 && n == 3 {
            out.push(smallvec![sources[0], sources[1], sources[2]]);
        }
    }
    out
}

type SupportChoice = (u8, i8, SmallVec<[ProjectPayment; 3]>, Option<ReleaseChoice>);

fn support_choices(
    state: &GameState,
    p: u8,
    project_id: CardId,
    data: &GameData,
) -> Vec<SupportChoice> {
    let player = &state.players[p as usize];
    let def = data.card(project_id);
    let Some(spec) = def.project.as_ref() else {
        return Vec::new();
    };
    if !state.is_marine() {
        let Some(cat) = def.project_category else {
            return Vec::new();
        };
        if !matches!(
            cat,
            ProjectCategory::Base
                | ProjectCategory::Normal
                | ProjectCategory::Release
                | ProjectCategory::Breed
        ) {
            return Vec::new();
        }
        let taken = state.project_tokens_of(project_id);
        let already = taken
            .iter()
            .any(|o| matches!(o, Some(ProjectSlotOwner::Player(q)) if *q == p));
        if already && !(cat == ProjectCategory::Release && player.has_card(data.special.c224)) {
            return Vec::new();
        }
        let tokens: SmallVec<[i8; 7]> = player
            .tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| on.then_some(i as i8))
            .collect();
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for slot in &spec.slots {
            let pos = slot.position;
            if taken[(pos - 1) as usize].is_some() {
                continue;
            }
            match cat {
                ProjectCategory::Release => {
                    let tag = def.project_icon.unwrap();
                    let mut rels: SmallVec<[CardId; 12]> = SmallVec::new();
                    for &cid in &player.zoo_cards {
                        if player.is_rescued(cid) {
                            continue;
                        }
                        let c = data.card(cid);
                        if c.card_type == CardType::Animal
                            && c.tags_for(false).contains(&tag)
                            && slot.release_sizes.contains(&c.size)
                        {
                            rels.push(cid);
                        }
                    }
                    for &anim in &rels {
                        for &tok in &tokens {
                            out.push((
                                pos,
                                tok,
                                SmallVec::new(),
                                Some(ReleaseChoice {
                                    animal: anim,
                                    ordinary: None,
                                    alloc: SmallVec::new(),
                                }),
                            ));
                        }
                    }
                }
                ProjectCategory::Breed => {
                    let ok = scoring::metric(state, p as usize, &spec.metric, data) > 0;
                    if ok {
                        for &tok in &tokens {
                            out.push((pos, tok, SmallVec::new(), None));
                        }
                    }
                }
                ProjectCategory::Base | ProjectCategory::Normal => {
                    let count = match &spec.metric {
                        MetricSpec::DistinctAnimalTags(_) => {
                            let icons = player.icons(data);
                            Icon::BASE_ANIMAL_CATEGORIES
                                .iter()
                                .filter(|&&t| icons[t.idx()] > 0)
                                .count() as i32
                        }
                        _ => scoring::metric(state, p as usize, &spec.metric, data),
                    };
                    let req = slot.base_min_required;
                    if count >= req {
                        for &tok in &tokens {
                            out.push((pos, tok, SmallVec::new(), None));
                        }
                    } else if cat == ProjectCategory::Base && count + 1 >= req {
                        for cid in breeding_cards(player, data) {
                            for &tok in &tokens {
                                out.push((pos, tok, smallvec![ProjectPayment::BreedingToken(cid)], None));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        return out;
    }
    if player
        .support_history
        .iter()
        .any(|(pid, _, _)| *pid == project_id)
        && !spec.repeat_with.iter().any(|&c| player.has_card(c))
    {
        return Vec::new();
    }
    let release_tag = match spec.metric {
        MetricSpec::ReleaseAnimal { tag } => Some(tag),
        _ => None,
    };
    let value = if release_tag.is_some() {
        0
    } else {
        let v = scoring::metric(state, p as usize, &spec.metric, data);
        if matches!(
            spec.metric,
            MetricSpec::ExistsAnimalWithMatchingPartner { .. }
        ) && v == 0
        {
            return Vec::new();
        }
        v
    };

    let base_row = state.base_projects.contains(&project_id);
    let payments = if base_row {
        let mut sources: SmallVec<[ProjectPayment; 3]> = SmallVec::new();
        for cid in breeding_cards(player, data) {
            sources.push(ProjectPayment::BreedingToken(cid));
        }
        if player.has_track_tile(BonusTile::BaseProjectRequirementIcon1) {
            sources.push(ProjectPayment::TrackTile);
        }
        build_payment_combos(&sources)
    } else {
        vec![SmallVec::new()]
    };

    let mut tokens: SmallVec<[i8; 7]> = SmallVec::new();
    for (i, &on_map) in player.tokens.iter().enumerate() {
        if on_map {
            tokens.push(i as i8);
        }
    }
    if tokens.is_empty() {
        tokens.push(-1);
    }

    let taken = state.project_tokens_of(project_id);
    let metric_min = match spec.metric {
        MetricSpec::CountIcons { minimum, .. } => minimum,
        _ => 0,
    };

    let mut out = Vec::new();
    for slot in &spec.slots {
        let pos = slot.position;
        if taken[(pos - 1) as usize].is_some() {
            continue;
        }
        if let Some(tag) = release_tag {
            let mut rels: Vec<ReleaseChoice> = Vec::new();
            for &cid in &player.zoo_cards {
                if player.is_rescued(cid) {
                    continue;
                }
                let c = data.card(cid);
                if c.card_type == CardType::Animal
                    && c.tags.contains(&tag)
                    && slot.release_sizes.contains(&c.size)
                {
                    for (ordinary, alloc) in marine::housing_sources(player, c, None, data) {
                        rels.push(ReleaseChoice {
                            animal: cid,
                            ordinary,
                            alloc,
                        });
                    }
                }
            }
            for &tok in &tokens {
                for rel in &rels {
                    out.push((pos, tok, SmallVec::new(), Some(rel.clone())));
                }
            }
        } else {
            let required = metric_min.max(slot.min_required);
            for &tok in &tokens {
                for pay in &payments {
                    if value + (pay.len() as i32) >= required {
                        out.push((pos, tok, pay.clone(), None));
                    }
                }
            }
        }
    }
    out
}

fn project_options(state: &GameState, p: u8, side2: bool, data: &GameData) -> Vec<ActionKey> {
    let player = &state.players[p as usize];
    let mut out = Vec::new();
    for &pid in state.base_projects.iter().chain(state.projects.iter()) {
        let verb = if data.card(pid).project_category == Some(ProjectCategory::Release) {
            ProjectVerb::Release
        } else {
            ProjectVerb::Support
        };
        for (pos, token, payments, release) in support_choices(state, p, pid, data) {
            out.push(ActionKey::ProjectSupport {
                verb,
                target: ProjectTarget::Card(pid),
                pos,
                token,
                payments,
                release,
                extra_workers: 0,
            });
        }
    }
    for &cid in &player.hand {
        let def = data.card(cid);
        if def.card_type != CardType::Project {
            continue;
        }
        let verb = if def.project_category == Some(ProjectCategory::Release) {
            ProjectVerb::PlayRelease
        } else {
            ProjectVerb::PlayProject
        };
        for (pos, token, payments, release) in support_choices(state, p, cid, data) {
            out.push(ActionKey::ProjectSupport {
                verb,
                target: ProjectTarget::Card(cid),
                pos,
                token,
                payments,
                release,
                extra_workers: 0,
            });
        }
    }
    if side2 {
        for index in E::cards_in_range(state, p) {
            let cid = state.display[index as usize].unwrap();
            let def = data.card(cid);
            if def.card_type != CardType::Project || player.money < (index as i32) + 1 {
                continue;
            }
            let verb = if def.project_category == Some(ProjectCategory::Release) {
                ProjectVerb::PlayReleaseDisplay
            } else {
                ProjectVerb::PlayProjectDisplay
            };
            for (pos, token, payments, release) in support_choices(state, p, cid, data) {
                out.push(ActionKey::ProjectSupport {
                    verb,
                    target: ProjectTarget::Folder(index),
                    pos,
                    token,
                    payments,
                    release,
                    extra_workers: 0,
                });
            }
        }
    }
    out
}

fn with_extra_workers(key: &ActionKey, extra: u8) -> ActionKey {
    if extra == 0 {
        return key.clone();
    }
    match key {
        ActionKey::AssocReputation { .. } => ActionKey::AssocReputation {
            extra_workers: extra,
        },
        ActionKey::PartnerZoo { continent, .. } => ActionKey::PartnerZoo {
            continent: *continent,
            extra_workers: extra,
        },
        ActionKey::University { uni, .. } => ActionKey::University {
            uni: *uni,
            extra_workers: extra,
        },
        ActionKey::HireWorker { .. } => ActionKey::HireWorker {
            extra_workers: extra,
        },
        ActionKey::ProjectSupport {
            verb,
            target,
            pos,
            token,
            payments,
            release,
            ..
        } => ActionKey::ProjectSupport {
            verb: *verb,
            target: *target,
            pos: *pos,
            token: *token,
            payments: payments.clone(),
            release: release.clone(),
            extra_workers: extra,
        },
        other => other.clone(),
    }
}

fn task_options(
    state: &GameState,
    p: u8,
    remaining: i32,
    used_mask: u8,
    side2: bool,
    variant: u8,
    data: &GameData,
) -> Vec<ActionKey> {
    let player = &state.players[p as usize];
    let mut out = Vec::new();
    for task in AssocTask::ALL {
        let Some(workers) = workers_needed(player, task) else {
            continue;
        };
        if (used_mask & task.bit()) != 0 {
            continue;
        }
        let price = task_value(player, task, data);
        let max_extra = if variant == 2 && side2 {
            player.active_workers() - workers
        } else {
            0
        };
        let mut extras: SmallVec<[u8; 4]> = SmallVec::new();
        for extra in 0..=max_extra {
            if (price - 2 * (extra as i32)).max(0) <= remaining {
                extras.push(extra);
            }
        }
        if extras.is_empty() {
            continue;
        }
        let mut choices: Vec<ActionKey> = Vec::new();
        match task {
            AssocTask::Reputation => {
                choices.push(ActionKey::AssocReputation { extra_workers: 0 });
            }
            AssocTask::PartnerZoo => {
                for cont in Continent::ALL {
                    if E::can_take_partner_zoo(state, p, cont, variant == 1, Some(side2)) {
                        choices.push(ActionKey::PartnerZoo {
                            continent: cont,
                            extra_workers: 0,
                        });
                    }
                }
            }
            AssocTask::University => {
                choices.extend(E::university_options(state, p, variant == 1 && side2));
            }
            AssocTask::Project => {
                choices.extend(project_options(state, p, side2, data));
                if variant == 2 && !side2 && player.workers < T::MAX_WORKERS {
                    choices.push(ActionKey::HireWorker { extra_workers: 0 });
                }
            }
        }
        for choice in choices {
            for &extra in &extras {
                out.push(with_extra_workers(&choice, extra));
            }
        }
    }
    out
}

pub fn donation_cost(state: &GameState, p: u8, variant: u8, side2: bool, data: &GameData) -> i32 {
    let costs = T::donation_costs(state.n_players());
    let mut price = if state.donations < costs.len() {
        costs[state.donations]
    } else {
        T::DONATION_FINAL_COST
    };
    let player = &state.players[p as usize];
    if state.is_marine() && player.has_card(data.special.c273) {
        price -= player.icons(data)[Icon::Science.idx()] as i32;
    }
    if variant == 3 && side2 {
        price = (price - player.xtokens).max(0);
    }
    price.max(0)
}

pub fn commit_donation(state: &mut GameState, p: u8, variant: u8, side2: bool, data: &GameData) {
    let cost = donation_cost(state, p, variant, side2, data);
    state.players[p as usize].money -= cost;
    state.donations += 1;
    state.players[p as usize].donations += 1;
    E::gain(
        state,
        p,
        ResourceKind::Conservation,
        1,
        MarineEffectSource::Static("gain"),
        data,
    );
}

fn can_donate(
    state: &GameState,
    p: u8,
    used_mask: u8,
    donated: bool,
    side2: bool,
    variant: u8,
    data: &GameData,
) -> bool {
    side2
        && used_mask != 0
        && !donated
        && state.players[p as usize].money >= donation_cost(state, p, variant, side2, data)
}

fn can_take_card(
    state: &GameState,
    p: u8,
    used_mask: u8,
    donated: bool,
    side2: bool,
    variant: u8,
) -> bool {
    variant == 4
        && side2
        && used_mask != 0
        && !donated
        && (!state.deck.is_empty()
            || !state.discard.is_empty()
            || !E::cards_in_range(state, p).is_empty())
}

fn anything_possible(state: &GameState, frame: &Frame, data: &GameData) -> bool {
    let Frame::ActAssociation {
        player: p,
        remaining,
        used,
        donated,
        side2,
        variant,
        ..
    } = *frame
    else {
        return false;
    };
    let player = &state.players[p as usize];
    let can_extra_shift = side2
        && state.is_marine()
        && player.has_track_tile(BonusTile::ExtraShift1)
        && player.workers_out.iter().any(|&w| w > 0)
        && (remaining >= 2 || variant == 2);
    !task_options(state, p, remaining, used, side2, variant, data).is_empty()
        || can_donate(state, p, used, donated, side2, variant, data)
        || can_take_card(state, p, used, donated, side2, variant)
        || can_extra_shift
}

pub fn feasible(state: &GameState, p: u8, strength: i32, data: &GameData) -> bool {
    let up = E::is_upgraded(state, p, ActionKind::Association);
    let variant = E::action_variant(state, p, ActionKind::Association);
    (variant == 4 && !up && strength >= 5)
        || !task_options(state, p, strength, 0, up, variant, data).is_empty()
}

pub fn start(state: &mut GameState, p: u8, strength: i32) {
    state.push(Frame::ActAssociation {
        player: p,
        strength,
        remaining: strength,
        used: 0,
        donated: false,
        side2: E::is_upgraded(state, p, ActionKind::Association),
        variant: E::action_variant(state, p, ActionKind::Association),
    });
}

pub fn options(state: &GameState, frame: &Frame, data: &GameData) -> Vec<ActionKey> {
    let Frame::ActAssociation {
        player: p,
        strength,
        remaining,
        used,
        donated,
        side2,
        variant,
    } = *frame
    else {
        unreachable!()
    };
    let mut out = task_options(state, p, remaining, used, side2, variant, data);
    if variant == 4 && !side2 && strength >= 5 && used == 0 {
        out.push(ActionKey::Determination);
    }
    if can_donate(state, p, used, donated, side2, variant, data) {
        out.push(ActionKey::Donate);
    }
    if can_take_card(state, p, used, donated, side2, variant) {
        out.push(ActionKey::TakeCardInstead);
    }
    if used != 0 || out.is_empty() {
        out.push(ActionKey::Done);
    }
    out
}

fn put_project_in_play(state: &mut GameState, project_id: CardId) {
    state.projects.insert(0, project_id);
    state.init_project_tokens(project_id);
    let max_above = T::projects_above_board(state.n_players());
    while state.projects.len() > max_above {
        let gone = state.projects.pop().unwrap();
        state.remove_project_tokens(gone);
        state.discard.push(gone);
    }
}

pub fn apply(state: &mut GameState, option: &ActionKey, data: &GameData) {
    let frame_idx = state.stack.len() - 1;
    let (p, strength, side2, variant) = match state.stack[frame_idx] {
        Frame::ActAssociation {
            player,
            strength,
            side2,
            variant,
            ..
        } => (player, strength, side2, variant),
        _ => unreachable!(),
    };

    match option {
        ActionKey::Done => {
            state.stack.pop();
            return;
        }
        ActionKey::Determination => {
            state.stack.pop();
            crate::engine::offer_extra_action(state, p, &ActionKind::ALL, None, false);
            return;
        }
        ActionKey::TakeCardInstead => {
            state.stack.pop();
            state.push(Frame::MarineTakeInRange { player: p });
            return;
        }
        ActionKey::Donate => {
            if state.is_marine() {
                state.stack.pop();
                commit_donation(state, p, variant, side2, data);
                return;
            }
            if let Frame::ActAssociation {
                ref mut donated, ..
            } = state.stack[frame_idx]
            {
                *donated = true;
            }
            if !side2 {
                state.stack.pop();
            }
            commit_donation(state, p, variant, side2, data);
            if side2
                && state.stack.len() == frame_idx + 1
                && !anything_possible(state, &state.stack[frame_idx], data)
            {
                state.stack.pop();
            }
            return;
        }
        _ => {}
    }

    let (task, extra_workers) = match *option {
        ActionKey::AssocReputation { extra_workers } => (AssocTask::Reputation, extra_workers),
        ActionKey::PartnerZoo { extra_workers, .. } => (AssocTask::PartnerZoo, extra_workers),
        ActionKey::University { extra_workers, .. } => (AssocTask::University, extra_workers),
        ActionKey::HireWorker { extra_workers } => (AssocTask::Project, extra_workers),
        ActionKey::ProjectSupport { extra_workers, .. } => (AssocTask::Project, extra_workers),
        _ => panic!("illegal option {option:?} for ActAssociation"),
    };

    let need = workers_needed(&state.players[p as usize], task).expect("workers_needed");
    state.players[p as usize].workers_out[task.idx()] += need + extra_workers;
    let cost =
        (task_value(&state.players[p as usize], task, data) - 2 * (extra_workers as i32)).max(0);
    if let Frame::ActAssociation {
        ref mut remaining,
        ref mut used,
        ..
    } = state.stack[frame_idx]
    {
        *remaining -= cost;
        *used |= task.bit();
    }

    // Immediate pre-pop mutations matching `_task_effects` before returning closure (`association.py:358-381`)
    let mut prepared_project: Option<(CardId, u8, i8, bool)> = None;
    if let ActionKey::ProjectSupport {
        verb,
        target,
        pos,
        token,
        ref payments,
        ..
    } = *option
    {
        let played = matches!(
            verb,
            ProjectVerb::PlayProject
                | ProjectVerb::PlayRelease
                | ProjectVerb::PlayProjectDisplay
                | ProjectVerb::PlayReleaseDisplay
        );
        let project_id = match (verb, target) {
            (ProjectVerb::Support | ProjectVerb::Release, ProjectTarget::Card(cid)) => cid,
            (ProjectVerb::PlayProject | ProjectVerb::PlayRelease, ProjectTarget::Card(cid)) => {
                let hand = &mut state.players[p as usize].hand;
                let idx = hand
                    .iter()
                    .position(|&c| c == cid)
                    .expect("project not in hand");
                hand.remove(idx);
                crate::public_events::emit_if(state.probing_venom, || {
                    crate::public_events::PublicEvent::PublicLeaveHand {
                        player: p,
                        card: cid,
                    }
                });
                put_project_in_play(state, cid);
                cid
            }
            (
                ProjectVerb::PlayProjectDisplay | ProjectVerb::PlayReleaseDisplay,
                ProjectTarget::Folder(folder),
            ) => {
                state.players[p as usize].money -= (folder as i32) + 1;
                let cid = E::take_from_display(state, folder as usize, data);
                put_project_in_play(state, cid);
                cid
            }
            _ => unreachable!(),
        };
        for &pay in payments {
            match pay {
                ProjectPayment::TrackTile => {
                    if state.is_marine() && state.base_projects.contains(&project_id) {
                        state.players[p as usize]
                            .mark_track_tile_used(BonusTile::BaseProjectRequirementIcon1);
                    }
                }
                ProjectPayment::BreedingToken(cid) => {
                    state.players[p as usize].dec_card_token(cid);
                }
            }
        }
        prepared_project = Some((project_id, pos, token, played));
    }

    if !side2 {
        state.stack.pop();
        if variant == 3 && strength > cost {
            state.push(Frame::MarineAssociationSurplus { player: p });
        }
    }

    // Execute task effects
    match *option {
        ActionKey::AssocReputation { .. } => {
            E::gain(
                state,
                p,
                ResourceKind::Reputation,
                T::TASK_REPUTATION_GAIN,
                MarineEffectSource::Static("gain"),
                data,
            );
        }
        ActionKey::PartnerZoo { continent, .. } => {
            E::take_partner_zoo(state, p, continent, variant == 1, data);
        }
        ActionKey::University { uni, .. } => {
            E::take_university(state, p, uni, variant == 1 && side2, data);
        }
        ActionKey::HireWorker { .. } => {
            E::gain(
                state,
                p,
                ResourceKind::Worker,
                1,
                MarineEffectSource::Static("gain"),
                data,
            );
            state.players[p as usize].workers_out[AssocTask::Project.idx()] += 1;
        }
        ActionKey::ProjectSupport { ref release, .. } => {
            let (project_id, pos, token, played) = prepared_project.unwrap();
            let def = data.card(project_id);
            let spec = def.project.as_ref().unwrap();
            let slot = spec.slots.iter().find(|s| s.position == pos).unwrap();
            if !state.is_marine() {
                if played {
                    for &(rk, amt) in &spec.base_play_bonus {
                        E::gain(state, p, rk, amt, MarineEffectSource::Static("gain"), data);
                    }
                }
                if let Some(rel) = release {
                    animals_act::release_animal(state, p, rel.animal, rel.ordinary, &rel.alloc, data);
                }
                state.set_project_token(project_id, pos, ProjectSlotOwner::Player(p));
                E::take_map_token(state, p, token as usize, data);
                for &(rk, amt) in &slot.rewards {
                    E::gain(state, p, rk, amt, MarineEffectSource::Static("gain"), data);
                }
                if def.project_category == Some(ProjectCategory::Release)
                    && state.players[p as usize].has_card(data.special.c224)
                {
                    E::gain(
                        state,
                        p,
                        ResourceKind::Conservation,
                        1,
                        MarineEffectSource::Static("gain"),
                        data,
                    );
                }
                if side2
                    && state.stack.len() == frame_idx + 1
                    && !anything_possible(state, &state.stack[frame_idx], data)
                {
                    state.stack.pop();
                }
                return;
            }
            let row = if state.base_projects.contains(&project_id) {
                SupportRow::Base
            } else {
                SupportRow::Published
            };
            state.players[p as usize].support_history.push((
                project_id,
                row,
                spec.metric_tag_str.clone(),
            ));
            if let Some(rel) = release {
                animals_act::release_animal(state, p, rel.animal, rel.ordinary, &rel.alloc, data);
            }
            state.set_project_token(project_id, pos, ProjectSlotOwner::Player(p));
            let mut program: Vec<ProjectProgramItem> = slot
                .rewards
                .iter()
                .map(|&(resource, amount)| ProjectProgramItem::Gain { resource, amount })
                .collect();
            for eff in &slot.effects {
                program.push(ProjectProgramItem::Effect(eff.clone()));
            }
            if played {
                for eff in &spec.on_publish {
                    program.push(ProjectProgramItem::Effect(eff.clone()));
                }
            }
            if def.project_category == Some(ProjectCategory::Release)
                && state.players[p as usize].has_card(data.special.c224)
            {
                program.push(ProjectProgramItem::Gain {
                    resource: ResourceKind::Conservation,
                    amount: 1,
                });
            }
            if token == -1 {
                if program.len() > 1 {
                    state.push(Frame::MarineProjectRewardOrder {
                        player: p,
                        source: project_id,
                        program,
                        token: None,
                    });
                } else {
                    state.push(Frame::MarineProjectRewards {
                        player: p,
                        source: project_id,
                        program,
                    });
                }
            } else {
                state.push(Frame::MarineProjectRewardOrder {
                    player: p,
                    source: project_id,
                    program,
                    token: Some(token as usize),
                });
            }
        }
        _ => unreachable!(),
    }

    if side2
        && state.stack.len() == frame_idx + 1
        && !anything_possible(state, &state.stack[frame_idx], data)
    {
        state.stack.pop();
    }
}
