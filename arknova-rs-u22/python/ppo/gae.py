"""Exact Sign-Aware Multi-Seat `turn_gae` & `VsOpponent` Delayed-Terminal Patching.

Pitfall guards verified against 2-month postmortem checklist (#11, #13, #14):
  1. `turn_gae=True`: applies `(gamma, lam)` strictly on `(player_changed | next_is_turn | crossed_opp_turn)`.
     Same-player chained sub-decisions (`turn -> act_build -> bonus`) keep `+1` sign and `g=1, l=1`.
  2. Sign flip: negates `next_v` and `next_gae` strictly when `next_actor != actor`.
  3. `truncated=1` (`MAX_DECISIONS=2500` auto-reset): NEVER bootstraps from the newly reset episode
     and NEVER treats truncation as `outcome=0`! Zeros continuation (`alive=False`), sets `adv=0`,
     and masks `td_valid=0` so critic never learns a false 0 target while the preceding decision
     cleanly bootstraps pre-reset `V(s_trunc)`.
  4. `VsOpponent` `delayed_terminals`: tagged with `episode_id` so cross-rollout opponent terminals
     (whose learner step already finalized in rollout `r-1`) are safely ignored and NEVER patch the
     wrong episode/step.
  5. Zero intermediate reward shaping (Iron Law #2): returns are 100% terminal (`outcome`, with
     optional pure-terminal smooth VP-margin tie-breaker `margin_reward_coef` bounded in `[-1, +1]`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class GaeResult:
    adv: np.ndarray        # float32 [N_tot]
    ret_win: np.ndarray    # float32 [N_tot] (target for HL-Gauss V_win head in [-1.2, +1.2])
    ret_mgn: np.ndarray    # float32 [N_tot] (target for HL-Gauss V_mgn head in [-75, +75])
    td_valid: np.ndarray   # float32 [N_tot] (1.0 normal, 0.0 truncated)
    aux_valid: np.ndarray | None = None    # float32 [N_tot]
    aux_scalars: np.ndarray | None = None  # float32 [N_tot, 5]
    aux_binary: np.ndarray | None = None   # float32 [N_tot, 16]
    inc_aux_targets: np.ndarray | None = None  # float32 [N_tot, 12] Canonical 12-Target Schema
    inc_aux_weights: np.ndarray | None = None  # float32 [N_tot, 12] per-target MC(1.0)/TD(w)/mask(0.0)


# Canonical 12-Target Schema divisors & seat-swap indices (locked verbatim with Track #3 & model_ppo.py!)
_INC_AUX_SWAP_IDX = np.array([1, 0, 3, 2, 4, 5, 7, 6, 9, 8, 11, 10], dtype=np.intp)


def apply_opp_break_events(
    opp_break_events: list[dict[str, Any]],
    last_learner_idx: np.ndarray,
    last_learner_ep: np.ndarray,
    *,
    step_break_occ: np.ndarray,
    step_first_break_inc: np.ndarray,
    step_total_break_inc: np.ndarray,
    slot_offset: int = 0,
) -> tuple[int, int]:
    """Patch breaks resolved during opponent steps in `VsOpponent` slots onto learner's open step
    (strictly guarded by `episode_id`, exact mirror of `apply_delayed_terminals`)."""
    patched = 0
    ignored = 0
    for ev in opp_break_events:
        slot = int(ev["slot_id"]) + slot_offset
        ep = int(ev["episode_id"])
        idx = int(last_learner_idx[slot])
        if idx < 0 or int(last_learner_ep[slot]) != ep:
            ignored += 1
            continue
        occ_add = int(ev.get("break_occ", 1))
        if occ_add <= 0:
            continue
        inc = np.asarray(ev["break_inc"], dtype=np.float32)
        if step_break_occ[idx] == 0:
            step_first_break_inc[idx, 0] = inc[0]
            step_first_break_inc[idx, 1] = inc[1]
        step_total_break_inc[idx, 0] += inc[0]
        step_total_break_inc[idx, 1] += inc[1]
        step_break_occ[idx] = np.uint8(min(255, int(step_break_occ[idx]) + occ_add))
        patched += 1
    return patched, ignored


def apply_delayed_terminals(
    delayed_terminals: list[dict[str, Any]],
    last_learner_idx: np.ndarray,
    last_learner_ep: np.ndarray,
    *,
    done: np.ndarray,
    truncated: np.ndarray,
    outcome: np.ndarray,
    vp_margin: np.ndarray,
    final_aux_by_idx: dict[int, dict[str, Any]] | None = None,
    slot_offset: int = 0,
) -> tuple[int, int]:
    """Patch learner's last open decision when an opponent move ends a `VsOpponent` game.

    Returns `(n_patched, n_ignored_cross_rollout)`.
    """
    patched = 0
    ignored = 0
    for dt in delayed_terminals:
        slot = int(dt["slot_id"]) + slot_offset
        ep = int(dt["episode_id"])
        idx = int(last_learner_idx[slot])
        if idx < 0 or int(last_learner_ep[slot]) != ep:
            # Learner's last step belonged to a previous rollout (already bootstrapped) -> ignore!
            ignored += 1
            continue
        if dt.get("truncated", False):
            truncated[idx] = 1
        else:
            done[idx] = 1
            outcome[idx] = float(dt["outcome_learner"])
            vp_margin[idx] = float(dt["vp_margin_learner"])
            if final_aux_by_idx is not None and dt.get("final_aux") is not None:
                final_aux_by_idx[idx] = dt["final_aux"]
        last_learner_idx[slot] = -1
        patched += 1
    return patched, ignored


def compute_turn_gae(
    *,
    n_envs: int,
    tick_starts: list[int],
    tick_ends: list[int],
    slot_id: np.ndarray,          # int32 [N_tot]
    episode_id: np.ndarray,       # uint64 [N_tot]
    actor: np.ndarray,            # uint8 [N_tot]
    is_turn: np.ndarray,          # uint8 [N_tot]
    crossed_opp_turn: np.ndarray, # uint8 [N_tot]
    done: np.ndarray,             # uint8 [N_tot] (true state.over ONLY)
    truncated: np.ndarray,        # uint8 [N_tot] (MAX_DECISIONS cap)
    outcome: np.ndarray,          # float32 [N_tot] (for actor[k] when done[k])
    vp_margin: np.ndarray,        # float32 [N_tot] (for actor[k] when done[k])
    v_win: np.ndarray,            # float32 [N_tot]
    v_mgn: np.ndarray,            # float32 [N_tot]
    boot_v_win: np.ndarray,       # float32 [n_envs]
    boot_v_mgn: np.ndarray,       # float32 [n_envs]
    boot_actor: np.ndarray,       # uint8 [n_envs]
    boot_is_turn: np.ndarray,     # uint8 [n_envs]
    boot_crossed_opp: np.ndarray, # uint8 [n_envs]
    boot_ep: np.ndarray,          # uint64 [n_envs]
    gamma: float = 0.999,
    lam: float = 0.97,
    turn_gae: bool = True,
    margin_reward_coef: float = 0.0,
    win_speed_coef: float = 0.0,
    win_speed_ref_turns: float = 33.0,
    win_speed_scale_turns: float = 10.0,
    win_speed_mode: str = "zero_sum",
    turn_number: np.ndarray | None = None,
    final_aux_by_idx: dict[int, dict[str, Any]] | None = None,
    boot_turn_number: np.ndarray | None = None,
    boot_aux_scalars: np.ndarray | None = None,
    boot_aux_binary: np.ndarray | None = None,
    aux_boot_weight: float = 0.0,
    # Track #4 Canonical 12-Target Realized Income & Potential Aux inputs (ZERO reward shaping!)
    step_break_occ: np.ndarray | None = None,         # uint8 [N_tot]
    step_first_break_inc: np.ndarray | None = None,   # float32 [N_tot, 2]
    step_total_break_inc: np.ndarray | None = None,   # float32 [N_tot, 2]
    step_cur_stats: np.ndarray | None = None,         # int16/float32 [N_tot, 6] = [ap0,ap1,co0,co1,vp0,vp1]
    boot_cur_stats: np.ndarray | None = None,         # int16/float32 [n_envs, 6]
    boot_in_break_phase2: np.ndarray | None = None,   # uint8 [n_envs] (1 => mid-Break Phase 2 at S_T!)
    boot_inc_aux: np.ndarray | None = None,           # float32 [n_envs, 12] from fast-warmed `ema.ema`
    inc_aux_boot_weight: float = 0.0,
) -> GaeResult:
    """Vectorized O(T) backward `turn_gae` over ragged ticks of learner decisions."""
    n_tot = int(v_win.shape[0])
    adv = np.zeros(n_tot, dtype=np.float32)
    ret_win = np.zeros(n_tot, dtype=np.float32)
    ret_mgn = np.zeros(n_tot, dtype=np.float32)
    td_valid = np.ones(n_tot, dtype=np.float32)

    compute_aux = final_aux_by_idx is not None and turn_number is not None
    use_aux_boot = (
        compute_aux
        and float(aux_boot_weight) > 0.0
        and boot_turn_number is not None
        and boot_aux_scalars is not None
        and boot_aux_binary is not None
    )
    aux_valid = np.zeros(n_tot, dtype=np.float32) if compute_aux else None
    aux_scalars = np.zeros((n_tot, 5), dtype=np.float32) if compute_aux else None
    aux_binary = np.zeros((n_tot, 16), dtype=np.float32) if compute_aux else None

    compute_inc_aux = (
        step_break_occ is not None
        and step_first_break_inc is not None
        and step_total_break_inc is not None
        and step_cur_stats is not None
        and turn_number is not None
        and final_aux_by_idx is not None
    )
    use_inc_boot = (
        compute_inc_aux
        and float(inc_aux_boot_weight) > 0.0
        and boot_inc_aux is not None
        and boot_cur_stats is not None
        and boot_turn_number is not None
    )
    inc_aux_targets = np.zeros((n_tot, 12), dtype=np.float32) if compute_inc_aux else None
    inc_aux_weights = np.zeros((n_tot, 12), dtype=np.float32) if compute_inc_aux else None

    # Per-slot backward carry initialized from rollout-end bootstrap state s_T
    next_v_win = boot_v_win.astype(np.float32, copy=True)
    next_v_mgn = boot_v_mgn.astype(np.float32, copy=True)
    next_gae_win = np.zeros(n_envs, dtype=np.float32)
    next_gae_mgn = np.zeros(n_envs, dtype=np.float32)
    next_actor = boot_actor.astype(np.uint8, copy=True)
    next_is_turn = boot_is_turn.astype(np.uint8, copy=True)
    next_crossed_opp = boot_crossed_opp.astype(np.uint8, copy=True)
    next_ep = boot_ep.astype(np.uint64, copy=True)

    # Optional per-slot terminal + TD-bootstrapped aux carry (100% vectorized NumPy — zero O(N_tot) Python loop!)
    # `slot_aux_src`: 0 = none, 1 = true terminal MC (weight 1.0), 2 = TD bootstrap from S_T (weight `aux_boot_weight`)
    if compute_aux:
        slot_aux_src = np.full(n_envs, 2 if use_aux_boot else 0, dtype=np.uint8)
        slot_fvp = np.zeros((n_envs, 2), dtype=np.float32)
        slot_fcs = np.zeros((n_envs, 2), dtype=np.float32)
        slot_tot_t = np.zeros(n_envs, dtype=np.float32)
        slot_upg = np.zeros((n_envs, 2), dtype=np.uint8)
        slot_proj = np.zeros((n_envs, 2), dtype=np.uint8)
        bit5 = np.arange(5, dtype=np.uint8)[None, :]
        bit3 = np.arange(3, dtype=np.uint8)[None, :]
        if use_aux_boot:
            assert boot_aux_scalars is not None and boot_aux_binary is not None and boot_turn_number is not None
            slot_boot_sc = boot_aux_scalars.astype(np.float32, copy=False)
            # #168 Guard #3: double-guard sigmoid targets strictly in [0, 1]
            slot_boot_bin = np.clip(boot_aux_binary.astype(np.float32, copy=False), np.float32(0.0), np.float32(1.0))
            slot_boot_actor = np.clip(boot_actor.astype(np.intp, copy=False), 0, 1)
            slot_boot_turn = boot_turn_number.astype(np.float32, copy=False)
            aux_boot_w = np.float32(aux_boot_weight)
            # Precompute exact 2-seat perspective lookup tables `[n_envs, 2, D]` ONCE before the
            # tick loop (#168 Guard #2 + #178 vectorization: replaces 64x per-tick `np.where` scatters!).
            env_idx = np.arange(n_envs, dtype=np.intp)
            opp_actor = 1 - slot_boot_actor
            sc_rem = np.maximum(np.float32(0.0), slot_boot_sc[:, 4])
            slot_boot_sc_seat = np.empty((n_envs, 2, 5), dtype=np.float32)
            slot_boot_sc_seat[env_idx, slot_boot_actor, 0:4] = slot_boot_sc[:, 0:4]
            slot_boot_sc_seat[env_idx, slot_boot_actor, 4] = sc_rem
            slot_boot_sc_seat[env_idx, opp_actor, 0] = slot_boot_sc[:, 1]
            slot_boot_sc_seat[env_idx, opp_actor, 1] = slot_boot_sc[:, 0]
            slot_boot_sc_seat[env_idx, opp_actor, 2] = slot_boot_sc[:, 3]
            slot_boot_sc_seat[env_idx, opp_actor, 3] = slot_boot_sc[:, 2]
            slot_boot_sc_seat[env_idx, opp_actor, 4] = sc_rem
            slot_boot_bin_seat = np.empty((n_envs, 2, 16), dtype=np.float32)
            slot_boot_bin_seat[env_idx, slot_boot_actor] = slot_boot_bin
            slot_boot_bin_seat[env_idx, opp_actor, 0:5] = slot_boot_bin[:, 5:10]
            slot_boot_bin_seat[env_idx, opp_actor, 5:10] = slot_boot_bin[:, 0:5]
            slot_boot_bin_seat[env_idx, opp_actor, 10:13] = slot_boot_bin[:, 13:16]
            slot_boot_bin_seat[env_idx, opp_actor, 13:16] = slot_boot_bin[:, 10:13]
            boot_mask_all = np.zeros(n_tot, dtype=bool)

    if compute_inc_aux:
        # Canonical 12-Target seat-0-anchored backward carries (projected to `(me, op)` per step!)
        slot_next_inc = np.zeros((n_envs, 2), dtype=np.float32)   # raw [seat0, seat1] money
        slot_next_inc_w = np.zeros(n_envs, dtype=np.float32)
        slot_rem_inc = np.zeros((n_envs, 2), dtype=np.float32)    # raw [seat0, seat1] total money
        slot_rem_brk = np.zeros(n_envs, dtype=np.float32)         # raw remaining break count
        slot_rem_inc_w = np.zeros(n_envs, dtype=np.float32)
        slot_end_ap = np.zeros((n_envs, 2), dtype=np.float32)     # raw [seat0, seat1] final appeal
        slot_end_co = np.zeros((n_envs, 2), dtype=np.float32)     # raw [seat0, seat1] final cons
        slot_end_vp = np.zeros((n_envs, 2), dtype=np.float32)     # raw [seat0, seat1] final VP
        slot_end_turn = np.zeros(n_envs, dtype=np.float32)        # raw combined final turns
        slot_delta_w = np.zeros(n_envs, dtype=np.float32)
        if use_inc_boot:
            assert boot_inc_aux is not None and boot_cur_stats is not None and boot_turn_number is not None
            b_inc = boot_inc_aux.astype(np.float32, copy=False)
            b_act = np.clip(boot_actor.astype(np.intp, copy=False), 0, 1)
            # Map boot actor perspective -> canonical seat-0 perspective using `_INC_AUX_SWAP_IDX`!
            b_inc_s0 = np.where((b_act == 0)[:, None], b_inc, b_inc[:, _INC_AUX_SWAP_IDX])
            b_stats = boot_cur_stats.astype(np.float32, copy=False)
            b_in_p2 = (
                (boot_in_break_phase2.astype(np.uint8, copy=False) != 0)
                if boot_in_break_phase2 is not None
                else np.zeros(n_envs, dtype=bool)
            )
            inc_bw = np.float32(inc_aux_boot_weight)
            # P0-T4.2 Mid-Break Guard: mask break-income bootstrap to 0.0 if S_T paused inside Break Phase 2!
            brk_ok = (~b_in_p2).astype(np.float32)
            slot_next_inc[:, 0] = np.maximum(np.float32(0.0), b_inc_s0[:, 0] * np.float32(25.0)) * brk_ok
            slot_next_inc[:, 1] = np.maximum(np.float32(0.0), b_inc_s0[:, 1] * np.float32(25.0)) * brk_ok
            slot_next_inc_w[:] = inc_bw * brk_ok
            slot_rem_inc[:, 0] = np.maximum(np.float32(0.0), b_inc_s0[:, 2] * np.float32(75.0)) * brk_ok
            slot_rem_inc[:, 1] = np.maximum(np.float32(0.0), b_inc_s0[:, 3] * np.float32(75.0)) * brk_ok
            slot_rem_brk[:] = np.maximum(np.float32(0.0), b_inc_s0[:, 4] * np.float32(4.0)) * brk_ok
            slot_rem_inc_w[:] = inc_bw * brk_ok
            # Telescoping endpoint estimates at S_T (`cur_at_S_T + predicted_future_delta`)
            slot_end_turn[:] = boot_turn_number.astype(np.float32) + np.maximum(
                np.float32(0.0), b_inc_s0[:, 5] * np.float32(40.0)
            )
            slot_end_ap[:, 0] = b_stats[:, 0] + b_inc_s0[:, 6] * np.float32(45.0)
            slot_end_ap[:, 1] = b_stats[:, 1] + b_inc_s0[:, 7] * np.float32(45.0)
            slot_end_co[:, 0] = b_stats[:, 2] + b_inc_s0[:, 8] * np.float32(18.0)
            slot_end_co[:, 1] = b_stats[:, 3] + b_inc_s0[:, 9] * np.float32(18.0)
            slot_end_vp[:, 0] = b_stats[:, 4] + b_inc_s0[:, 10] * np.float32(50.0)
            slot_end_vp[:, 1] = b_stats[:, 5] + b_inc_s0[:, 11] * np.float32(50.0)
            slot_delta_w[:] = inc_bw

    g_f = np.float32(gamma)
    l_f = np.float32(lam)
    m_coef = np.float32(margin_reward_coef)
    w_coef = np.float32(1.0 - margin_reward_coef)
    ws_coef = np.float32(max(0.0, float(win_speed_coef)))
    ws_ref = np.float32(win_speed_ref_turns)
    ws_scale = np.float32(max(1e-6, float(win_speed_scale_turns)))

    for t in range(len(tick_starts) - 1, -1, -1):
        st, en = tick_starts[t], tick_ends[t]
        if en <= st:
            continue
        s = slot_id[st:en]
        ep = episode_id[st:en]
        act = actor[st:en]
        is_d = done[st:en] != 0
        is_tr = truncated[st:en] != 0
        same_ep = next_ep[s] == ep

        # STRICT episode boundary guard: NEVER continue across done, truncated, or mismatched episode_id!
        alive = (~is_d) & (~is_tr) & same_ep

        player_changed = next_actor[s] != act
        sign = np.where(player_changed, np.float32(-1.0), np.float32(1.0))
        if turn_gae:
            boundary = player_changed | (next_is_turn[s] != 0) | (next_crossed_opp[s] != 0)
            g_step = np.where(boundary, g_f, np.float32(1.0))
            l_step = np.where(boundary, l_f, np.float32(1.0))
        else:
            g_step = np.full(en - st, g_f, dtype=np.float32)
            l_step = np.full(en - st, l_f, dtype=np.float32)

        # Pure terminal reward (ZERO intermediate reward shaping!)
        if m_coef > 0.0:
            r_tot = np.where(
                is_d,
                w_coef * outcome[st:en] + m_coef * np.tanh(vp_margin[st:en] / np.float32(20.0)),
                np.float32(0.0),
            )
        else:
            r_tot = np.where(is_d, outcome[st:en], np.float32(0.0))
        if ws_coef > 0.0 and is_d.any():
            # Zero-sum bounded terminal speed reward:
            #   r_speed = outcome * ws_coef * clip((T_ref - T_player) / T_scale, 0, 1)
            # Fast win: +(1+a), Slow win: +1, Draw: 0, Slow loss: -1, Fast loss: -(1+a).
            # Preserves exact zero-sum sign-flip in SelfPlay even when loser takes final move,
            # and strictly prevents "fast suicide" (fast loss < slow loss).
            # Prefer exact game-end `final_aux["total_turns"]` (accurate on VsOpponent delayed_terminals!).
            for off in np.nonzero(is_d)[0]:
                o_val = float(outcome[st + int(off)])
                if o_val == 0.0:
                    continue
                k_abs = st + int(off)
                fa = final_aux_by_idx.get(k_abs) if final_aux_by_idx is not None else None
                if fa is not None and "total_turns" in fa:
                    tot_t = float(fa["total_turns"])
                elif turn_number is not None:
                    tot_t = float(turn_number[k_abs])
                else:
                    tot_t = 2.0 * float(ws_ref)
                t_player = 0.5 * tot_t
                spd = min(1.0, max(0.0, (float(ws_ref) - t_player) / float(ws_scale)))
                if win_speed_mode == "win_only":
                    if o_val > 0.5:
                        r_tot[off] = np.float32(float(r_tot[off]) + float(ws_coef) * spd)
                else:
                    r_tot[off] = np.float32(float(r_tot[off]) + o_val * float(ws_coef) * spd)
        r_mgn = np.where(is_d, vp_margin[st:en], np.float32(0.0))

        vw = v_win[st:en]
        vm = v_mgn[st:en]
        boot_w = np.where(alive, g_step * sign * next_v_win[s], np.float32(0.0))
        boot_m = np.where(alive, g_step * sign * next_v_mgn[s], np.float32(0.0))
        cont_w = np.where(alive, g_step * l_step * sign * next_gae_win[s], np.float32(0.0))
        cont_m = np.where(alive, g_step * l_step * sign * next_gae_mgn[s], np.float32(0.0))

        dw = r_tot + boot_w - vw
        dm = r_mgn + boot_m - vm
        gw = np.where(is_tr, np.float32(0.0), dw + cont_w)
        gm = np.where(is_tr, np.float32(0.0), dm + cont_m)

        adv[st:en] = gw
        ret_win[st:en] = gw + vw
        ret_mgn[st:en] = gm + vm
        td_valid[st:en] = np.where(is_tr, np.float32(0.0), np.float32(1.0))

        if compute_aux:
            assert aux_valid is not None and aux_scalars is not None and aux_binary is not None
            assert final_aux_by_idx is not None and turn_number is not None
            # #168 Guard #5: Clear stale episode carry on any episode boundary (done / truncated / ep mismatch)
            dead_slots = s[~alive]
            if dead_slots.size > 0:
                slot_aux_src[dead_slots] = 0
            # Load only the tiny handful of terminal steps in this tick (O(n_done), not O(N_tot)!)
            if is_d.any():
                for off in np.nonzero(is_d)[0]:
                    fa = final_aux_by_idx.get(st + int(off))
                    if fa is not None:
                        si = int(s[off])
                        slot_aux_src[si] = 1
                        slot_fvp[si, 0] = float(fa["final_vp"][0]) / 30.0
                        slot_fvp[si, 1] = float(fa["final_vp"][1]) / 30.0
                        slot_fcs[si, 0] = float(fa["final_cons"][0]) / 20.0
                        slot_fcs[si, 1] = float(fa["final_cons"][1]) / 20.0
                        slot_tot_t[si] = float(fa["total_turns"])
                        slot_upg[si, 0] = int(fa["upgrades_mask"][0])
                        slot_upg[si, 1] = int(fa["upgrades_mask"][1])
                        slot_proj[si, 0] = int(fa["base_proj_mask"][0])
                        slot_proj[si, 1] = int(fa["base_proj_mask"][1])
            src_s = slot_aux_src[s]
            mc_m = (src_s == 1) & (~is_tr)
            if mc_m.any():
                idx_v = np.nonzero(mc_m)[0]
                s_v = s[idx_v]
                me_v = act[idx_v].astype(np.intp)
                op_v = 1 - me_v
                g_idx = st + idx_v
                aux_valid[g_idx] = 1.0
                aux_scalars[g_idx, 0] = slot_fvp[s_v, me_v]
                aux_scalars[g_idx, 1] = slot_fvp[s_v, op_v]
                aux_scalars[g_idx, 2] = slot_fcs[s_v, me_v]
                aux_scalars[g_idx, 3] = slot_fcs[s_v, op_v]
                aux_scalars[g_idx, 4] = np.maximum(
                    0.0, slot_tot_t[s_v] - turn_number[g_idx].astype(np.float32)
                ) / 30.0
                my_u = slot_upg[s_v, me_v][:, None]
                op_u = slot_upg[s_v, op_v][:, None]
                my_p = slot_proj[s_v, me_v][:, None]
                op_p = slot_proj[s_v, op_v][:, None]
                aux_binary[g_idx, 0:5] = ((my_u >> bit5) & 1).astype(np.float32)
                aux_binary[g_idx, 5:10] = ((op_u >> bit5) & 1).astype(np.float32)
                aux_binary[g_idx, 10:13] = ((my_p >> bit3) & 1).astype(np.float32)
                aux_binary[g_idx, 13:16] = ((op_p >> bit3) & 1).astype(np.float32)
            if use_aux_boot:
                boot_mask_all[st:en] = (src_s == 2) & (~is_tr)

        if compute_inc_aux:
            assert inc_aux_targets is not None and inc_aux_weights is not None
            assert step_break_occ is not None and step_first_break_inc is not None and step_total_break_inc is not None
            assert step_cur_stats is not None and turn_number is not None and final_aux_by_idx is not None
            occ_t = step_break_occ[st:en]
            has_brk = occ_t > 0
            f_inc_t = step_first_break_inc[st:en]
            t_inc_t = step_total_break_inc[st:en]
            cur_st_t = step_cur_stats[st:en].astype(np.float32, copy=False)
            cur_turn_t = turn_number[st:en].astype(np.float32, copy=False)

            # Clear carries on episode boundaries (`~alive`), then load exact terminal values for `is_d`!
            dead_slots = s[~alive]
            if dead_slots.size > 0:
                slot_next_inc[dead_slots] = 0.0
                slot_next_inc_w[dead_slots] = 0.0
                slot_rem_inc[dead_slots] = 0.0
                slot_rem_brk[dead_slots] = 0.0
                slot_rem_inc_w[dead_slots] = 0.0
                slot_end_ap[dead_slots] = 0.0
                slot_end_co[dead_slots] = 0.0
                slot_end_vp[dead_slots] = 0.0
                slot_end_turn[dead_slots] = 0.0
                slot_delta_w[dead_slots] = 0.0
            if is_d.any():
                for off in np.nonzero(is_d)[0]:
                    si = int(s[off])
                    # Episode ended after step `k` -> exact 0.0 break targets after final break (`weight=1.0`)!
                    slot_next_inc_w[si] = 1.0
                    slot_rem_inc_w[si] = 1.0
                    fa = final_aux_by_idx.get(st + int(off))
                    if fa is not None:
                        if "final_appeal" in fa:
                            slot_end_ap[si, 0] = float(fa["final_appeal"][0])
                            slot_end_ap[si, 1] = float(fa["final_appeal"][1])
                        else:
                            slot_end_ap[si, 0] = cur_st_t[off, 0]
                            slot_end_ap[si, 1] = cur_st_t[off, 1]
                        slot_end_co[si, 0] = float(fa["final_cons"][0])
                        slot_end_co[si, 1] = float(fa["final_cons"][1])
                        slot_end_vp[si, 0] = float(fa["final_vp"][0])
                        slot_end_vp[si, 1] = float(fa["final_vp"][1])
                        slot_end_turn[si] = float(fa["total_turns"])
                        slot_delta_w[si] = 1.0

            # Exact Bellman update for Break carries across this tick
            next_inc_k = np.where(has_brk[:, None], f_inc_t, slot_next_inc[s])
            next_inc_w_k = np.where(is_tr, np.float32(0.0), np.where(has_brk, np.float32(1.0), slot_next_inc_w[s]))
            rem_inc_k = slot_rem_inc[s] + t_inc_t
            rem_brk_k = slot_rem_brk[s] + occ_t.astype(np.float32)
            rem_inc_w_k = np.where(is_tr, np.float32(0.0), slot_rem_inc_w[s])

            # Advance slot carries backward for tick `t - 1`
            slot_next_inc[s] = next_inc_k
            slot_next_inc_w[s] = next_inc_w_k
            slot_rem_inc[s] = rem_inc_k
            slot_rem_brk[s] = rem_brk_k
            slot_rem_inc_w[s] = rem_inc_w_k

            # Project seat-0/1 carries onto acting player `(me, op)` and normalize by Canonical 12-Target divisors!
            me_t = np.clip(act.astype(np.intp), 0, 1)
            op_t = 1 - me_t
            row_i = np.arange(en - st, dtype=np.intp)
            delta_w_k = np.where(is_tr, np.float32(0.0), slot_delta_w[s])

            tgt = inc_aux_targets[st:en]
            wt = inc_aux_weights[st:en]
            tgt[:, 0] = next_inc_k[row_i, me_t] / np.float32(25.0)
            tgt[:, 1] = next_inc_k[row_i, op_t] / np.float32(25.0)
            tgt[:, 2] = rem_inc_k[row_i, me_t] / np.float32(75.0)
            tgt[:, 3] = rem_inc_k[row_i, op_t] / np.float32(75.0)
            tgt[:, 4] = rem_brk_k / np.float32(4.0)
            tgt[:, 5] = np.maximum(np.float32(0.0), slot_end_turn[s] - cur_turn_t) / np.float32(40.0)
            tgt[:, 6] = (slot_end_ap[s, me_t] - cur_st_t[row_i, me_t]) / np.float32(45.0)
            tgt[:, 7] = (slot_end_ap[s, op_t] - cur_st_t[row_i, op_t]) / np.float32(45.0)
            tgt[:, 8] = (slot_end_co[s, me_t] - cur_st_t[row_i, 2 + me_t]) / np.float32(18.0)
            tgt[:, 9] = (slot_end_co[s, op_t] - cur_st_t[row_i, 2 + op_t]) / np.float32(18.0)
            tgt[:, 10] = (slot_end_vp[s, me_t] - cur_st_t[row_i, 4 + me_t]) / np.float32(50.0)
            tgt[:, 11] = (slot_end_vp[s, op_t] - cur_st_t[row_i, 4 + op_t]) / np.float32(50.0)
            wt[:, 0:2] = next_inc_w_k[:, None]
            wt[:, 2:5] = rem_inc_w_k[:, None]
            wt[:, 5:12] = delta_w_k[:, None]

        # Advance backward carry
        next_v_win[s] = vw
        next_v_mgn[s] = vm
        next_gae_win[s] = gw
        next_gae_mgn[s] = gm
        next_actor[s] = act
        next_is_turn[s] = is_turn[st:en]
        next_crossed_opp[s] = crossed_opp_turn[st:en]
        next_ep[s] = ep

    if use_aux_boot and boot_mask_all.any():
        assert aux_valid is not None and aux_scalars is not None and aux_binary is not None and turn_number is not None
        idx_b = np.nonzero(boot_mask_all)[0]
        s_b = slot_id[idx_b]
        a_b = np.clip(actor[idx_b].astype(np.intp), 0, 1)
        aux_valid[idx_b] = aux_boot_w
        aux_scalars[idx_b] = slot_boot_sc_seat[s_b, a_b]
        # #168 Guard #1: shift turns_rem by (boot_turn - turn_number[k]) / 30.0!
        aux_scalars[idx_b, 4] += (
            np.maximum(np.float32(0.0), slot_boot_turn[s_b] - turn_number[idx_b].astype(np.float32))
            / np.float32(30.0)
        )
        aux_binary[idx_b] = slot_boot_bin_seat[s_b, a_b]

    return GaeResult(
        adv=adv,
        ret_win=ret_win,
        ret_mgn=ret_mgn,
        td_valid=td_valid,
        aux_valid=aux_valid,
        aux_scalars=aux_scalars,
        aux_binary=aux_binary,
        inc_aux_targets=inc_aux_targets,
        inc_aux_weights=inc_aux_weights,
    )


def _run_gae_unit_tests() -> None:
    """Comprehensive synthetic unit tests covering all #11/#13/#14 GAE boundary invariants."""
    gamma, lam = 0.99, 0.95

    # Test 1: Same-player multi-frame sub-decisions keep +1 sign & g=1, l=1; player change flips -1 & decays!
    # Single env (slot 0), episode 10:
    #   t=0: seat 0, is_turn=1, v=0.1
    #   t=1: seat 0, is_turn=0 (sub-frame build!), v=0.2  -> NO decay, +1 sign from t=0 -> t=1!
    #   t=2: seat 1, is_turn=1, v=0.3 -> player_changed! -1 sign & gamma,lam from t=1 -> t=2!
    #   t=3: seat 1, is_turn=0, done=1, outcome=+1.0, vp_margin=+10.0, v=0.4 (seat 1 wins!)
    res = compute_turn_gae(
        n_envs=1,
        tick_starts=[0, 1, 2, 3],
        tick_ends=[1, 2, 3, 4],
        slot_id=np.array([0, 0, 0, 0], dtype=np.int32),
        episode_id=np.array([10, 10, 10, 10], dtype=np.uint64),
        actor=np.array([0, 0, 1, 1], dtype=np.uint8),
        is_turn=np.array([1, 0, 1, 0], dtype=np.uint8),
        crossed_opp_turn=np.array([0, 0, 0, 0], dtype=np.uint8),
        done=np.array([0, 0, 0, 1], dtype=np.uint8),
        truncated=np.array([0, 0, 0, 0], dtype=np.uint8),
        outcome=np.array([0, 0, 0, 1.0], dtype=np.float32),
        vp_margin=np.array([0, 0, 0, 10.0], dtype=np.float32),
        v_win=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        v_mgn=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        boot_v_win=np.array([0.99], dtype=np.float32),  # Must be ignored because t=3 is done!
        boot_v_mgn=np.array([99.0], dtype=np.float32),
        boot_actor=np.array([0], dtype=np.uint8),
        boot_is_turn=np.array([1], dtype=np.uint8),
        boot_crossed_opp=np.array([0], dtype=np.uint8),
        boot_ep=np.array([11], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
    )
    # Manual exact math:
    # t=3 (done): g3 = 1.0 - 0.4 = 0.6; ret3 = 1.0
    # t=2 -> t=3 (same seat 1, next_is_turn=0 -> g=1, l=1, sign=+1):
    #   d2 = 0 + 1*0.4 - 0.3 = 0.1; g2 = 0.1 + 1*1*0.6 = 0.7; ret2 = 1.0
    # t=1 -> t=2 (seat 0 -> seat 1 -> g=gamma, l=lam, sign=-1):
    #   d1 = 0 + gamma*(-0.3) - 0.2; g1 = d1 + gamma*lam*(-g2)
    # t=0 -> t=1 (same seat 0, next_is_turn=0 -> g=1, l=1, sign=+1):
    #   d0 = 0 + 1*0.2 - 0.1 = 0.1; g0 = 0.1 + 1*1*g1
    g3 = 0.6
    g2 = 0.1 + g3
    d1 = -gamma * 0.3 - 0.2
    g1 = d1 - gamma * lam * g2
    g0 = 0.1 + g1
    np.testing.assert_allclose(res.adv, [g0, g1, g2, g3], atol=1e-5)
    np.testing.assert_allclose(res.ret_win[2:4], [1.0, 1.0], atol=1e-5)

    # Test 2: Truncated=1 auto-reset NEVER bootstraps new episode & masks td_valid=0, while t-1 bootstraps V(s_trunc)!
    res2 = compute_turn_gae(
        n_envs=1,
        tick_starts=[0, 1, 2],
        tick_ends=[1, 2, 3],
        slot_id=np.array([0, 0, 0], dtype=np.int32),
        episode_id=np.array([20, 20, 21], dtype=np.uint64),  # t=1 truncated -> t=2 is NEW ep 21!
        actor=np.array([0, 0, 0], dtype=np.uint8),
        is_turn=np.array([1, 1, 1], dtype=np.uint8),
        crossed_opp_turn=np.array([0, 0, 0], dtype=np.uint8),
        done=np.array([0, 0, 0], dtype=np.uint8),
        truncated=np.array([0, 1, 0], dtype=np.uint8),
        outcome=np.array([0, 0, 0], dtype=np.float32),
        vp_margin=np.array([0, 0, 0], dtype=np.float32),
        v_win=np.array([0.2, 0.5, -0.8], dtype=np.float32),
        v_mgn=np.zeros(3, dtype=np.float32),
        boot_v_win=np.array([-0.6], dtype=np.float32),  # ep 21 ongoing at rollout end!
        boot_v_mgn=np.zeros(1, dtype=np.float32),
        boot_actor=np.array([1], dtype=np.uint8),
        boot_is_turn=np.array([1], dtype=np.uint8),
        boot_crossed_opp=np.array([0], dtype=np.uint8),
        boot_ep=np.array([21], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
    )
    assert res2.adv[1] == 0.0 and res2.td_valid[1] == 0.0, "Truncated step must zero adv and td_valid!"
    # Step 0 bootstraps V(s_1) = 0.5 (with next_gae=0, turn boundary gamma), ZERO bleed from ep 21's -0.8!
    np.testing.assert_allclose(res2.adv[0], gamma * 0.5 - 0.2, atol=1e-5)
    # Step 2 (ep 21) bootstraps boot_v_win=-0.6 with sign=-1 (boot_actor=1 != actor=0)!
    np.testing.assert_allclose(res2.adv[2], gamma * (-(-0.6)) - (-0.8), atol=1e-5)

    # Test 3: `VsOpponent` `delayed_terminals` exact episode_id match + cross-rollout safety + crossed_opp_turn!
    done3 = np.array([0, 0], dtype=np.uint8)
    trunc3 = np.array([0, 0], dtype=np.uint8)
    out3 = np.array([0.0, 0.0], dtype=np.float32)
    mgn3 = np.array([0.0, 0.0], dtype=np.float32)
    last_idx = np.array([1, -1], dtype=np.int32)
    last_ep = np.array([30, 0], dtype=np.uint64)
    p, ig = apply_delayed_terminals(
        [
            {"slot_id": 0, "episode_id": 29, "outcome_learner": -1.0, "vp_margin_learner": -5.0},  # STALE cross-rollout!
            {"slot_id": 0, "episode_id": 30, "outcome_learner": 1.0, "vp_margin_learner": 14.0},   # EXACT match!
            {"slot_id": 1, "episode_id": 99, "outcome_learner": -1.0, "vp_margin_learner": -8.0},  # NO open step!
        ],
        last_idx,
        last_ep,
        done=done3,
        truncated=trunc3,
        outcome=out3,
        vp_margin=mgn3,
    )
    assert p == 1 and ig == 2, f"Expected patched=1, ignored=2, got {p}, {ig}"
    assert done3[1] == 1 and out3[1] == 1.0 and mgn3[1] == 14.0 and done3[0] == 0

    # Verify crossed_opp_turn triggers (gamma, lam) even when actor stays seat 0 and is_turn==0!
    res3 = compute_turn_gae(
        n_envs=1,
        tick_starts=[0, 1],
        tick_ends=[1, 2],
        slot_id=np.array([0, 0], dtype=np.int32),
        episode_id=np.array([30, 30], dtype=np.uint64),
        actor=np.array([0, 0], dtype=np.uint8),
        is_turn=np.array([0, 0], dtype=np.uint8),
        crossed_opp_turn=np.array([0, 1], dtype=np.uint8),
        done=done3,
        truncated=trunc3,
        outcome=out3,
        vp_margin=mgn3,
        v_win=np.array([0.2, 0.3], dtype=np.float32),
        v_mgn=np.array([2.0, 3.0], dtype=np.float32),
        boot_v_win=np.array([0.0], dtype=np.float32),
        boot_v_mgn=np.array([0.0], dtype=np.float32),
        boot_actor=np.array([0], dtype=np.uint8),
        boot_is_turn=np.array([1], dtype=np.uint8),
        boot_crossed_opp=np.array([0], dtype=np.uint8),
        boot_ep=np.array([31], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
    )
    g1_e = 1.0 - 0.3
    g0_e = (gamma * 0.3 - 0.2) + gamma * lam * g1_e
    np.testing.assert_allclose(res3.adv, [g0_e, g1_e], atol=1e-5)

    # Test 4: `compute_aux=True` MUST leave adv/ret_win/ret_mgn 100% bit-identical & match perspective!
    res3_aux = compute_turn_gae(
        n_envs=1,
        tick_starts=[0, 1],
        tick_ends=[1, 2],
        slot_id=np.array([0, 0], dtype=np.int32),
        episode_id=np.array([30, 30], dtype=np.uint64),
        actor=np.array([0, 0], dtype=np.uint8),
        is_turn=np.array([0, 0], dtype=np.uint8),
        crossed_opp_turn=np.array([0, 1], dtype=np.uint8),
        done=done3,
        truncated=trunc3,
        outcome=out3,
        vp_margin=mgn3,
        v_win=np.array([0.2, 0.3], dtype=np.float32),
        v_mgn=np.array([2.0, 3.0], dtype=np.float32),
        boot_v_win=np.array([0.0], dtype=np.float32),
        boot_v_mgn=np.array([0.0], dtype=np.float32),
        boot_actor=np.array([0], dtype=np.uint8),
        boot_is_turn=np.array([1], dtype=np.uint8),
        boot_crossed_opp=np.array([0], dtype=np.uint8),
        boot_ep=np.array([31], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
        turn_number=np.array([25, 30], dtype=np.int16),
        final_aux_by_idx={
            1: {"final_vp": [18, 4], "final_cons": [12, 6], "total_turns": 35, "upgrades_mask": [21, 3], "base_proj_mask": [5, 2]}
        },
    )
    np.testing.assert_array_equal(res3_aux.adv, res3.adv)
    np.testing.assert_array_equal(res3_aux.ret_win, res3.ret_win)
    np.testing.assert_array_equal(res3_aux.ret_mgn, res3.ret_mgn)
    assert res3_aux.aux_valid is not None and np.all(res3_aux.aux_valid == 1.0)
    assert res3_aux.aux_scalars is not None
    np.testing.assert_allclose(res3_aux.aux_scalars[0], [18/30, 4/30, 12/20, 6/20, 10/30], atol=1e-6)
    np.testing.assert_allclose(res3_aux.aux_scalars[1], [18/30, 4/30, 12/20, 6/20, 5/30], atol=1e-6)

    # Test 5: Step 2I TD-Bootstrapped KataGo Aux (#168 Guards #1-#5):
    #   n_envs=3, 2 ticks (t=0 indices 0..2, t=1 indices 3..5):
    #   - Slot 0: unfinished ep=100 (boot_ep=100, boot_actor=1, boot_turn=25).
    #     t=0: actor=0, turn=20 -> MUST swap (me,opp) & shift turns_rem by +5/30; weight=0.25!
    #     t=1: actor=1, turn=23 -> NO swap, shift turns_rem by +2/30; weight=0.25!
    #   - Slot 1: ep=200 ends normally at t=0 (done=1, final_aux), resets to ep=201 at t=1 (boot_ep=201).
    #     t=1: ep=201 gets TD-boot weight=0.25 (NO bleed to t=0)!
    #     t=0: ep=200 gets TRUE MC weight=1.0!
    #   - Slot 2: ep=300 truncated at t=1 (truncated=1), boot_ep=301 -> BOTH t=1 & t=0 MUST have aux_valid=0.0!
    b_sc = np.array(
        [
            [0.40, 0.80, 0.50, 0.20, 0.30],   # slot 0 (from boot_actor=1 perspective)
            [0.10, 0.20, 0.30, 0.40, 0.50],   # slot 1 (ep=201)
            [0.99, 0.99, 0.99, 0.99, 0.99],   # slot 2 (ep=301 — MUST NOT leak to truncated ep=300!)
        ],
        dtype=np.float32,
    )
    b_bn = np.zeros((3, 16), dtype=np.float32)
    b_bn[0, 0:5] = [0.1, 0.2, 0.3, 0.4, 0.5]
    b_bn[0, 5:10] = [0.6, 0.7, 0.8, 0.9, 1.0]
    b_bn[0, 10:13] = [0.15, 0.25, 0.35]
    b_bn[0, 13:16] = [0.65, 0.75, 0.85]
    b_bn[1, :] = 0.42
    b_bn[2, :] = 0.99

    common_t5 = dict(
        n_envs=3,
        tick_starts=[0, 3],
        tick_ends=[3, 6],
        slot_id=np.array([0, 1, 2, 0, 1, 2], dtype=np.int32),
        episode_id=np.array([100, 200, 300, 100, 201, 300], dtype=np.uint64),
        actor=np.array([0, 1, 0, 1, 0, 1], dtype=np.uint8),
        is_turn=np.array([1, 1, 1, 1, 1, 1], dtype=np.uint8),
        crossed_opp_turn=np.zeros(6, dtype=np.uint8),
        done=np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8),
        truncated=np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8),
        outcome=np.array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        vp_margin=np.array([0.0, -8.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        v_win=np.array([0.1, -0.2, 0.3, 0.4, 0.0, 0.5], dtype=np.float32),
        v_mgn=np.array([1.0, -2.0, 3.0, 4.0, 0.0, 5.0], dtype=np.float32),
        boot_v_win=np.array([0.2, 0.1, 0.9], dtype=np.float32),
        boot_v_mgn=np.array([2.0, 1.0, 9.0], dtype=np.float32),
        boot_actor=np.array([1, 0, 0], dtype=np.uint8),
        boot_is_turn=np.array([1, 1, 1], dtype=np.uint8),
        boot_crossed_opp=np.zeros(3, dtype=np.uint8),
        boot_ep=np.array([100, 201, 301], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
        turn_number=np.array([20, 40, 15, 23, 2, 18], dtype=np.int16),
        final_aux_by_idx={
            1: {"final_vp": [21, 9], "final_cons": [14, 8], "total_turns": 42, "upgrades_mask": [15, 5], "base_proj_mask": [7, 1]}
        },
    )
    res5_mc = compute_turn_gae(**common_t5)
    res5_td = compute_turn_gae(
        **common_t5,
        boot_turn_number=np.array([25, 5, 1], dtype=np.int16),
        boot_aux_scalars=b_sc,
        boot_aux_binary=b_bn,
        aux_boot_weight=0.25,
    )
    # GAE targets MUST remain 100% bit-identical!
    np.testing.assert_array_equal(res5_td.adv, res5_mc.adv)
    np.testing.assert_array_equal(res5_td.ret_win, res5_mc.ret_win)
    np.testing.assert_array_equal(res5_td.ret_mgn, res5_mc.ret_mgn)
    np.testing.assert_array_equal(res5_td.td_valid, res5_mc.td_valid)
    assert res5_td.aux_valid is not None and res5_td.aux_scalars is not None and res5_td.aux_binary is not None
    # Weights: [slot0_t0=0.25, slot1_t0=1.0 (MC!), slot2_t0=0.0 (trunc!), slot0_t1=0.25, slot1_t1=0.25, slot2_t1=0.0 (trunc!)]
    np.testing.assert_allclose(res5_td.aux_valid, [0.25, 1.0, 0.0, 0.25, 0.25, 0.0], atol=1e-6)
    # Slot 0 t=0 (actor=0 != boot_actor=1 -> SWAPPED, turn=20 vs boot_turn=25 -> +5/30):
    np.testing.assert_allclose(res5_td.aux_scalars[0], [0.80, 0.40, 0.20, 0.50, 0.30 + 5.0 / 30.0], atol=1e-6)
    np.testing.assert_allclose(res5_td.aux_binary[0, 0:5], b_bn[0, 5:10], atol=1e-6)
    np.testing.assert_allclose(res5_td.aux_binary[0, 5:10], b_bn[0, 0:5], atol=1e-6)
    np.testing.assert_allclose(res5_td.aux_binary[0, 10:13], b_bn[0, 13:16], atol=1e-6)
    np.testing.assert_allclose(res5_td.aux_binary[0, 13:16], b_bn[0, 10:13], atol=1e-6)
    # Slot 0 t=1 (actor=1 == boot_actor=1 -> NOT swapped, turn=23 vs boot_turn=25 -> +2/30):
    np.testing.assert_allclose(res5_td.aux_scalars[3], [0.40, 0.80, 0.50, 0.20, 0.30 + 2.0 / 30.0], atol=1e-6)
    np.testing.assert_allclose(res5_td.aux_binary[3], b_bn[0], atol=1e-6)
    # Slot 1 t=0 (actor=1, TRUE MC from final_aux_by_idx[1]: me=seat1(9,8), opp=seat0(21,14), rem=(42-40)/30):
    np.testing.assert_allclose(res5_td.aux_scalars[1], [9/30, 21/30, 8/20, 14/20, 2/30], atol=1e-6)
    # Slot 1 t=1 (ep=201, actor=0 == boot_actor=0 -> NOT swapped, turn=2 vs boot_turn=5 -> +3/30):
    np.testing.assert_allclose(res5_td.aux_scalars[4], [0.10, 0.20, 0.30, 0.40, 0.50 + 3.0 / 30.0], atol=1e-6)

    # Test 6: Zero-sum win_speed_coef in SelfPlay when LOSER makes final turn (exact sign-flip!)
    # Slot 0: fast game (total_turns=46 -> T_player=23 <= 33-10 -> speed=1.0), seat 0 wins (+1.12),
    #         seat 1 takes final move and loses (outcome=-1.0 -> r=-1.12 -> propagates +1.12 to seat 0!).
    # Slot 1: slow game (total_turns=70 -> T_player=35 >= 33 -> speed=0.0), seat 0 wins (+1.00).
    # Slot 2: fast draw (outcome=0.0 -> r=0.0).
    res6_base = compute_turn_gae(
        n_envs=3,
        tick_starts=[0, 3],
        tick_ends=[3, 6],
        slot_id=np.array([0, 1, 2, 0, 1, 2], dtype=np.int32),
        episode_id=np.array([10, 20, 30, 10, 20, 30], dtype=np.uint64),
        actor=np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8),
        is_turn=np.ones(6, dtype=np.uint8),
        crossed_opp_turn=np.zeros(6, dtype=np.uint8),
        done=np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8),
        truncated=np.zeros(6, dtype=np.uint8),
        outcome=np.array([0.0, 0.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32),
        vp_margin=np.zeros(6, dtype=np.float32),
        v_win=np.zeros(6, dtype=np.float32),
        v_mgn=np.zeros(6, dtype=np.float32),
        boot_v_win=np.zeros(3, dtype=np.float32),
        boot_v_mgn=np.zeros(3, dtype=np.float32),
        boot_actor=np.zeros(3, dtype=np.uint8),
        boot_is_turn=np.ones(3, dtype=np.uint8),
        boot_crossed_opp=np.zeros(3, dtype=np.uint8),
        boot_ep=np.array([11, 21, 31], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
        win_speed_coef=0.0,
        turn_number=np.array([44, 68, 44, 46, 70, 46], dtype=np.int16),
    )
    res6_spd = compute_turn_gae(
        n_envs=3,
        tick_starts=[0, 3],
        tick_ends=[3, 6],
        slot_id=np.array([0, 1, 2, 0, 1, 2], dtype=np.int32),
        episode_id=np.array([10, 20, 30, 10, 20, 30], dtype=np.uint64),
        actor=np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8),
        is_turn=np.ones(6, dtype=np.uint8),
        crossed_opp_turn=np.zeros(6, dtype=np.uint8),
        done=np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8),
        truncated=np.zeros(6, dtype=np.uint8),
        outcome=np.array([0.0, 0.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32),
        vp_margin=np.zeros(6, dtype=np.float32),
        v_win=np.zeros(6, dtype=np.float32),
        v_mgn=np.zeros(6, dtype=np.float32),
        boot_v_win=np.zeros(3, dtype=np.float32),
        boot_v_mgn=np.zeros(3, dtype=np.float32),
        boot_actor=np.zeros(3, dtype=np.uint8),
        boot_is_turn=np.ones(3, dtype=np.uint8),
        boot_crossed_opp=np.zeros(3, dtype=np.uint8),
        boot_ep=np.array([11, 21, 31], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
        win_speed_coef=0.12,
        win_speed_ref_turns=33.0,
        win_speed_scale_turns=10.0,
        turn_number=np.array([44, 68, 44, 46, 70, 46], dtype=np.int16),
    )
    assert np.isclose(res6_spd.ret_win[3], -1.12, atol=1e-5)  # fast loser: -1.12 < -1.00 (no fast suicide!)
    assert np.isclose(res6_spd.ret_win[0], gamma * lam * 1.12, atol=1e-5)  # fast winner gets +1.12 via sign=-1!
    assert np.isclose(res6_spd.ret_win[4], -1.00, atol=1e-5)  # slow loser: -1.00
    assert np.isclose(res6_spd.ret_win[1], gamma * lam * 1.00, atol=1e-5)  # slow winner: +1.00
    assert np.isclose(res6_spd.ret_win[5], 0.0, atol=1e-6) and np.isclose(res6_spd.ret_win[2], 0.0, atol=1e-6)
    assert res6_spd.ret_win[3] < res6_spd.ret_win[4]  # fast loss strictly worse than slow loss
    assert np.isclose(res6_base.ret_win[3], -1.0, atol=1e-6)

    # Test 7: VsOpponent delayed_terminals uses exact final_aux['total_turns'] (not stale learner turn_number)
    # Learner's last step was at turn_number=50 (T=25 -> bonus 0.8), opponent finished game at total_turns=56 (T=28 -> bonus 0.5 -> +1.06)!
    fa7 = {
        0: {"final_vp": [20, 10], "final_cons": [14, 10], "total_turns": 56, "upgrades_mask": [7, 7], "base_proj_mask": [3, 1]}
    }
    res7 = compute_turn_gae(
        n_envs=1,
        tick_starts=[0],
        tick_ends=[1],
        slot_id=np.array([0], dtype=np.int32),
        episode_id=np.array([99], dtype=np.uint64),
        actor=np.array([0], dtype=np.uint8),
        is_turn=np.array([1], dtype=np.uint8),
        crossed_opp_turn=np.array([0], dtype=np.uint8),
        done=np.array([1], dtype=np.uint8),
        truncated=np.array([0], dtype=np.uint8),
        outcome=np.array([1.0], dtype=np.float32),
        vp_margin=np.array([10.0], dtype=np.float32),
        v_win=np.array([0.0], dtype=np.float32),
        v_mgn=np.array([0.0], dtype=np.float32),
        boot_v_win=np.array([0.0], dtype=np.float32),
        boot_v_mgn=np.array([0.0], dtype=np.float32),
        boot_actor=np.array([0], dtype=np.uint8),
        boot_is_turn=np.array([1], dtype=np.uint8),
        boot_crossed_opp=np.array([0], dtype=np.uint8),
        boot_ep=np.array([100], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
        win_speed_coef=0.12,
        win_speed_ref_turns=33.0,
        win_speed_scale_turns=10.0,
        turn_number=np.array([50], dtype=np.int16),
        final_aux_by_idx=fa7,
    )
    assert np.isclose(res7.ret_win[0], 1.0 + 0.12 * 0.5, atol=1e-5), f"expected 1.06, got {res7.ret_win[0]}"

    # Test 8: win_speed_mode='win_only' (E1-v2 +3.0 at T<=24, constant -1.0 loss, 0.0 draw)
    res8 = compute_turn_gae(
        n_envs=5,
        tick_starts=[0],
        tick_ends=[5],
        slot_id=np.array([0, 1, 2, 3, 4], dtype=np.int32),
        episode_id=np.array([1, 2, 3, 4, 5], dtype=np.uint64),
        actor=np.zeros(5, dtype=np.uint8),
        is_turn=np.ones(5, dtype=np.uint8),
        crossed_opp_turn=np.zeros(5, dtype=np.uint8),
        done=np.ones(5, dtype=np.uint8),
        truncated=np.zeros(5, dtype=np.uint8),
        outcome=np.array([1.0, 1.0, 1.0, -1.0, 0.0], dtype=np.float32),
        vp_margin=np.zeros(5, dtype=np.float32),
        v_win=np.zeros(5, dtype=np.float32),
        v_mgn=np.zeros(5, dtype=np.float32),
        boot_v_win=np.zeros(5, dtype=np.float32),
        boot_v_mgn=np.zeros(5, dtype=np.float32),
        boot_actor=np.zeros(5, dtype=np.uint8),
        boot_is_turn=np.ones(5, dtype=np.uint8),
        boot_crossed_opp=np.zeros(5, dtype=np.uint8),
        boot_ep=np.array([11, 12, 13, 14, 15], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
        win_speed_coef=2.0,
        win_speed_ref_turns=36.0,
        win_speed_scale_turns=12.0,
        win_speed_mode="win_only",
        turn_number=np.array([48, 60, 72, 48, 48], dtype=np.int16),  # T=24, 30, 36, 24(loss), 24(draw)
    )
    np.testing.assert_allclose(res8.ret_win, [3.0, 2.0, 1.0, -1.0, 0.0], atol=1e-5)

    # Test 9: Track #4 Canonical 12-Target Bellman + post-final-break 0.0 + boot_in_break_phase2 guard + seat swap!
    # 2 envs x 3 ticks:
    #   Env 0 (done at t=2):
    #     t=0 (seat 0): before Break 1 (Break 1 happens on t=1 with inc=[20, 10])
    #     t=1 (seat 1): Break 1 resolves ([20, 10]) -> next_break_inc for seat 1 = (10, 20)/25, rem_brk = 1/4!
    #     t=2 (seat 0): after final break, done=1 (final ap=[60,40], co=[20,10], vp=[25,-5], turns=60) -> brk targets=0.0!
    #   Env 1 (unfinished at S_T with boot_in_break_phase2=1!):
    #     t=0 (seat 0): before Break on t=1 ([15, 25]) -> next_break_inc MUST get exact MC weight 1.0!
    #     t=1 (seat 1): Break resolves ([15, 25]) -> next_break_inc gets exact MC weight 1.0, rem_inc/brk masked 0.0!
    #     t=2 (seat 0): after break, S_T mid-break -> next_inc & rem_inc/brk masked 0.0, deltas still get boot 0.25!
    fa9 = {
        4: {
            "final_appeal": [60, 40],
            "final_cons": [20, 10],
            "final_vp": [25, -5],
            "total_turns": 60,
            "upgrades_mask": [15, 15],
            "base_proj_mask": [3, 1],
        }
    }
    boot_inc9 = np.zeros((2, 12), dtype=np.float32)
    # Env 1 boot_actor = 1, so boot_inc9[1] is from seat 1's perspective:
    # fut_appeal_delta: seat1=+9.0 (9/45=0.2), seat0=+18.0 (18/45=0.4); rem_turns=20 (20/40=0.5)
    boot_inc9[1, 0:5] = 0.99  # Must be masked out by boot_in_break_phase2[1]=1!
    boot_inc9[1, 5] = 0.50    # rem_turns = 20
    boot_inc9[1, 6] = 0.20    # me(seat1) +9 appeal
    boot_inc9[1, 7] = 0.40    # op(seat0) +18 appeal
    res9 = compute_turn_gae(
        n_envs=2,
        tick_starts=[0, 2, 4],
        tick_ends=[2, 4, 6],
        slot_id=np.array([0, 1, 0, 1, 0, 1], dtype=np.int32),
        episode_id=np.array([10, 20, 10, 20, 10, 20], dtype=np.uint64),
        actor=np.array([0, 0, 1, 1, 0, 0], dtype=np.uint8),
        is_turn=np.ones(6, dtype=np.uint8),
        crossed_opp_turn=np.zeros(6, dtype=np.uint8),
        done=np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8),
        truncated=np.zeros(6, dtype=np.uint8),
        outcome=np.array([0, 0, 0, 0, 1.0, 0], dtype=np.float32),
        vp_margin=np.array([0, 0, 0, 0, 30.0, 0], dtype=np.float32),
        v_win=np.zeros(6, dtype=np.float32),
        v_mgn=np.zeros(6, dtype=np.float32),
        boot_v_win=np.zeros(2, dtype=np.float32),
        boot_v_mgn=np.zeros(2, dtype=np.float32),
        boot_actor=np.array([0, 1], dtype=np.uint8),
        boot_is_turn=np.ones(2, dtype=np.uint8),
        boot_crossed_opp=np.zeros(2, dtype=np.uint8),
        boot_ep=np.array([11, 20], dtype=np.uint64),
        gamma=gamma,
        lam=lam,
        turn_gae=True,
        turn_number=np.array([20, 10, 40, 20, 58, 30], dtype=np.int16),
        final_aux_by_idx=fa9,
        boot_turn_number=np.array([0, 32], dtype=np.int16),
        step_break_occ=np.array([0, 0, 1, 1, 0, 0], dtype=np.uint8),
        step_first_break_inc=np.array([[0, 0], [0, 0], [20, 10], [15, 25], [0, 0], [0, 0]], dtype=np.float32),
        step_total_break_inc=np.array([[0, 0], [0, 0], [20, 10], [15, 25], [0, 0], [0, 0]], dtype=np.float32),
        step_cur_stats=np.array(
            [[15, 10, 2, 1, -20, -25], [10, 12, 0, 0, -10, -12], [30, 20, 10, 5, 0, -10], [20, 22, 4, 4, 0, 0], [55, 38, 19, 10, 20, -6], [30, 32, 8, 8, 10, 12]],
            dtype=np.int16,
        ),
        boot_cur_stats=np.array([[0, 0, 0, 0, 0, 0], [32, 33, 8, 8, 10, 12]], dtype=np.int16),
        boot_in_break_phase2=np.array([0, 1], dtype=np.uint8),
        boot_inc_aux=boot_inc9,
        inc_aux_boot_weight=0.25,
    )
    assert res9.inc_aux_targets is not None and res9.inc_aux_weights is not None
    # Env 0 t=2 (idx 4, after final break, done=1): all break targets exact 0.0 with weight 1.0!
    np.testing.assert_allclose(res9.inc_aux_targets[4, 0:5], 0.0, atol=1e-6)
    np.testing.assert_allclose(res9.inc_aux_weights[4], 1.0, atol=1e-6)
    # Env 0 t=1 (idx 2, seat 1): Break 1 [20,10] -> seat 1 sees (10/25, 20/25), rem=(10/75, 20/75, 1/4)
    np.testing.assert_allclose(res9.inc_aux_targets[2, 0:5], [10/25, 20/25, 10/75, 20/75, 1/4], atol=1e-5)
    # Env 0 t=0 (idx 0, seat 0): inherits Break 1 [20,10] -> seat 0 sees (20/25, 10/25), fut_ap=(45/45, 30/45)
    np.testing.assert_allclose(res9.inc_aux_targets[0, 0:2], [20/25, 10/25], atol=1e-5)
    np.testing.assert_allclose(res9.inc_aux_targets[0, 6:8], [(60-15)/45, (40-10)/45], atol=1e-5)
    # Env 1 t=2 (idx 5, boot_in_break_phase2=1): break weights 0:5 MUST be 0.0, delta weights 5:12 MUST be 0.25!
    np.testing.assert_allclose(res9.inc_aux_weights[5, 0:5], 0.0, atol=1e-6)
    np.testing.assert_allclose(res9.inc_aux_weights[5, 5:12], 0.25, atol=1e-6)
    # Env 1 t=1 (idx 3, seat 1, Break resolves): next_break_inc gets exact MC weight 1.0 = [25/25, 15/25]!
    np.testing.assert_allclose(res9.inc_aux_weights[3, 0:2], 1.0, atol=1e-6)
    np.testing.assert_allclose(res9.inc_aux_targets[3, 0:2], [25/25, 15/25], atol=1e-5)
    np.testing.assert_allclose(res9.inc_aux_weights[3, 2:5], 0.0, atol=1e-6)
    # Env 1 t=0 (idx 1, seat 0): seat-swapped boot endpoint appeal for seat0 = 32 + 18 = 50 -> delta = (50-10)/45!
    np.testing.assert_allclose(res9.inc_aux_targets[1, 6], (50.0 - 10.0) / 45.0, atol=1e-5)
    np.testing.assert_allclose(res9.inc_aux_targets[1, 5], (32.0 + 20.0 - 10.0) / 40.0, atol=1e-5)

    print("[gae UNIT TESTS PASS] turn_gae + sign_flip + truncated_reset + delayed_terminals + crossed_opp_turn + aux_parity + TD_boot_aux + zero_sum & win_only(+3.0) + Track#4_12target_Bellman = EXACT!")


if __name__ == "__main__":
    _run_gae_unit_tests()


def compute_turn_gae_multiseat(
    *,
    n_envs: int,
    tick_starts: list[int],
    tick_ends: list[int],
    slot_id: np.ndarray,            # int32 [N_tot]
    episode_id: np.ndarray,         # uint64 [N_tot]
    actor: np.ndarray,              # uint8 [N_tot] in 0..3
    n_players: np.ndarray,          # uint8 [N_tot] in 2..4
    is_turn: np.ndarray,            # uint8 [N_tot]
    crossed_opp_turn: np.ndarray,   # uint8 [N_tot]
    done: np.ndarray,               # uint8 [N_tot]
    truncated: np.ndarray,          # uint8 [N_tot]
    outcome: np.ndarray,            # float32 [N_tot]
    vp_margin: np.ndarray,          # float32 [N_tot]
    outcome_all: np.ndarray,        # float32 [N_tot, 4]
    vp_margin_all: np.ndarray,      # float32 [N_tot, 4]
    v_win: np.ndarray,              # float32 [N_tot]
    v_mgn: np.ndarray,              # float32 [N_tot]
    boot_v_win_seat: np.ndarray,    # float32 [n_envs, 4] or [n_envs] (real acting state at S_T)
    boot_v_mgn_seat: np.ndarray,    # float32 [n_envs, 4] or [n_envs] (real acting state at S_T)
    boot_actor: np.ndarray,         # uint8 [n_envs]
    boot_is_turn: np.ndarray,       # uint8 [n_envs]
    boot_crossed_opp: np.ndarray,   # uint8 [n_envs]
    boot_ep: np.ndarray,            # uint64 [n_envs]
    gamma: float = 0.999,
    lam: float = 0.97,
    turn_gae: bool = True,
    margin_reward_coef: float = 0.0,
    turn_number: np.ndarray | None = None,
    final_aux_by_idx: dict[int, dict[str, Any]] | None = None,
    use_2p_signflip: bool = True,
    no_synth_tail: bool = True,
    center_mp_end_vwin: bool = True,
    clamp_mp_end_vmgn: bool = True,
) -> GaeResult:
    """Exact bias-free `turn_gae` for mixed 2P/3P/4P SelfPlay + VsOpponent (P0 Bug #1 fix).

    1. 2P steps (`n_players == 2`, `use_2p_signflip=True`): Exact zero-sum sign-flip GAE
       (`-gamma * V(opp)`, eigenvalue `-gamma` annihilates common-mode drift) using ONLY the real
       acting bootstrap `V(S_T, boot_actor)` (ZERO `synth_turn` OOD calls!).
    2. 3P/4P steps (`n_players >= 3`): Per-seat backward trajectories linked strictly to REAL
       in-distribution acting states (`no_synth_tail=True`):
       - `boot_actor` at `S_T` is a real acting state and bootstraps normally;
       - non-acting seats `s != boot_actor` leave their single unfinished rollout-end decision
         `t_K(s)` masked (`td_valid=0, adv=0`) while `t_{K-1}(s)` bootstraps from the 100% real
         acting state `V(t_K(s), s)` (eliminating `synth_turn` tempo hallucination for BOTH `V_win`
         and `V_mgn`);
       - for ongoing 3P/4P SelfPlay episodes where all `n_players` seats have real acting states
         observed (`center_mp_end_vwin=True`), subtracts their Tower-Property unbiased zero-sum
         mean `mu = mean_s V_win(t_last(s), s)` from the rollout-end `V_win` boundary targets ONLY
         (killing the `+gamma` constant-bias eigenvalue while NEVER centering `V_mgn`, whose true
         3P/4P expectation `E[VP_i - max_{j!=i} VP_j]` is strictly negative!).
    """
    n_tot = int(v_win.shape[0])
    adv = np.zeros(n_tot, dtype=np.float32)
    ret_win = np.zeros(n_tot, dtype=np.float32)
    ret_mgn = np.zeros(n_tot, dtype=np.float32)
    td_valid = np.ones(n_tot, dtype=np.float32)

    compute_aux = final_aux_by_idx is not None and turn_number is not None
    aux_valid = np.zeros(n_tot, dtype=np.float32) if compute_aux else None
    aux_scalars = np.zeros((n_tot, 5), dtype=np.float32) if compute_aux else None
    aux_binary = np.zeros((n_tot, 16), dtype=np.float32) if compute_aux else None

    env_idx = np.arange(n_envs, dtype=np.intp)
    b_act = np.clip(boot_actor.astype(np.intp, copy=False), 0, 3)
    if boot_v_win_seat.ndim == 1:
        b_vw_real = boot_v_win_seat.astype(np.float32, copy=False)
        b_vm_real = boot_v_mgn_seat.astype(np.float32, copy=False)
        seat_v_win = np.zeros((n_envs, 4), dtype=np.float32)
        seat_v_mgn = np.zeros((n_envs, 4), dtype=np.float32)
        seat_v_win[env_idx, b_act] = b_vw_real
        seat_v_mgn[env_idx, b_act] = b_vm_real
    else:
        seat_v_win = boot_v_win_seat.astype(np.float32, copy=True)
        seat_v_mgn = boot_v_mgn_seat.astype(np.float32, copy=True)
        b_vw_real = seat_v_win[env_idx, b_act].copy()
        b_vm_real = seat_v_mgn[env_idx, b_act].copy()

    # 2P exact zero-sum sign-flip carries
    next2_v_win = b_vw_real.astype(np.float32, copy=True)
    next2_v_mgn = b_vm_real.astype(np.float32, copy=True)
    next2_gae_win = np.zeros(n_envs, dtype=np.float32)
    next2_gae_mgn = np.zeros(n_envs, dtype=np.float32)
    next2_actor = boot_actor.astype(np.uint8, copy=True)
    next2_is_turn = boot_is_turn.astype(np.uint8, copy=True)
    next2_crossed_opp = boot_crossed_opp.astype(np.uint8, copy=True)
    next2_ep = boot_ep.astype(np.uint64, copy=True)

    # 3P/4P per-seat carries
    seat_gae_win = np.zeros((n_envs, 4), dtype=np.float32)
    seat_gae_mgn = np.zeros((n_envs, 4), dtype=np.float32)
    if no_synth_tail:
        seat_ep = np.zeros((n_envs, 4), dtype=np.uint64)
        seat_ep[env_idx, b_act] = boot_ep.astype(np.uint64, copy=False)
    else:
        seat_ep = np.broadcast_to(boot_ep.astype(np.uint64, copy=False)[:, None], (n_envs, 4)).copy()
    seat_is_term = np.zeros((n_envs, 4), dtype=bool)
    seat_idx4 = np.arange(4, dtype=np.uint8)[None, :]
    seat_boundary = (
        (boot_actor[:, None] != seat_idx4)
        | (boot_is_turn[:, None] != 0)
        | (boot_crossed_opp[:, None] != 0)
    )

    # Tower-property zero-sum mean projection on ongoing 3P/4P SelfPlay V_win boundary targets
    # + exact Jensen convex upper-bound guard (`max + 2nd <= 0`) on ongoing 3P/4P SelfPlay V_mgn
    # (NEVER zero-mean V_mgn on 3P/4P, since sum_s (VP_s - max_{j!=s} VP_j) < 0!)
    seat_end_offset = np.zeros((n_envs, 4), dtype=np.float32)
    seat_end_mgn_offset = np.zeros((n_envs, 4), dtype=np.float32)
    seat_offset_applied = np.zeros((n_envs, 4), dtype=bool)
    if (center_mp_end_vwin or clamp_mp_end_vmgn) and n_tot > 0:
        last_seen_v = np.zeros((n_envs, 4), dtype=np.float32)
        last_seen_vm = np.zeros((n_envs, 4), dtype=np.float32)
        last_seen_mask = np.zeros((n_envs, 4), dtype=bool)
        slot_ep_np = np.zeros(n_envs, dtype=np.int32)
        last_seen_v[env_idx, b_act] = b_vw_real
        last_seen_vm[env_idx, b_act] = b_vm_real
        last_seen_mask[env_idx, b_act] = True
        need_more = np.ones(n_envs, dtype=bool)
        for t in range(len(tick_starts) - 1, -1, -1):
            st, en = tick_starts[t], tick_ends[t]
            if en <= st:
                continue
            s_t = slot_id[st:en]
            ep_t = episode_id[st:en]
            np_t = n_players[st:en]
            act_t = actor[st:en].astype(np.intp, copy=False)
            m_on = (
                need_more[s_t]
                & (ep_t == boot_ep[s_t])
                & (np_t >= 3)
                & (done[st:en] == 0)
                & (truncated[st:en] == 0)
                & (~last_seen_mask[s_t, act_t])
            )
            if m_on.any():
                loc = np.nonzero(m_on)[0]
                for li in loc[::-1]:
                    si = int(s_t[li])
                    ai = int(act_t[li])
                    k_i = int(np_t[li])
                    slot_ep_np[si] = k_i
                    if not last_seen_mask[si, ai]:
                        last_seen_v[si, ai] = float(v_win[st + int(li)])
                        last_seen_vm[si, ai] = float(v_mgn[st + int(li)])
                        last_seen_mask[si, ai] = True
                        if k_i >= 3 and bool(last_seen_mask[si, :k_i].all()):
                            need_more[si] = False
            if not need_more.any():
                break
        for si in range(n_envs):
            k_i = int(slot_ep_np[si])
            if k_i >= 3 and bool(last_seen_mask[si, :k_i].all()):
                if center_mp_end_vwin:
                    mu = float(last_seen_v[si, :k_i].mean())
                    if no_synth_tail:
                        seat_end_offset[si, :k_i] = np.float32(mu)
                        seat_v_win[si, b_act[si]] -= np.float32(mu)
                    else:
                        seat_v_win[si, :k_i] -= np.float32(mu)
                if clamp_mp_end_vmgn:
                    ms = np.sort(last_seen_vm[si, :k_i])
                    excess = 0.5 * float(ms[-1] + ms[-2])
                    if excess > 0.0:
                        if no_synth_tail:
                            seat_end_mgn_offset[si, :k_i] = np.float32(excess)
                            seat_v_mgn[si, b_act[si]] -= np.float32(excess)
                        else:
                            seat_v_mgn[si, :k_i] -= np.float32(excess)

    if compute_aux:
        slot_aux_ep = np.zeros(n_envs, dtype=np.uint64)
        slot_fvp = np.zeros((n_envs, 4), dtype=np.float32)
        slot_fcs = np.zeros((n_envs, 4), dtype=np.float32)
        slot_tot_t = np.zeros(n_envs, dtype=np.float32)
        slot_upg = np.zeros((n_envs, 4), dtype=np.uint8)
        slot_proj = np.zeros((n_envs, 4), dtype=np.uint8)
        slot_np = np.full(n_envs, 2, dtype=np.intp)
        bit5 = np.arange(5, dtype=np.uint8)[None, :]
        bit3 = np.arange(3, dtype=np.uint8)[None, :]

    g_f = np.float32(gamma)
    l_f = np.float32(lam)
    m_coef = np.float32(margin_reward_coef)
    w_coef = np.float32(1.0 - margin_reward_coef)

    for t in range(len(tick_starts) - 1, -1, -1):
        st, en = tick_starts[t], tick_ends[t]
        if en <= st:
            continue
        s = slot_id[st:en]
        ep = episode_id[st:en]
        act = actor[st:en].astype(np.intp, copy=False)
        act_u8 = actor[st:en]
        np_t = n_players[st:en]
        is_d = done[st:en] != 0
        is_tr = truncated[st:en] != 0
        vw = v_win[st:en]
        vm = v_mgn[st:en]

        # ---- Branch 1: Exact 2P zero-sum sign-flip GAE (matches `compute_turn_gae`!) ----
        m2 = (np_t == 2) if use_2p_signflip else np.zeros(en - st, dtype=bool)
        if m2.any():
            i2 = np.nonzero(m2)[0]
            s2 = s[i2]
            ep2 = ep[i2]
            a2 = act_u8[i2]
            d2 = is_d[i2]
            tr2 = is_tr[i2]
            same2 = next2_ep[s2] == ep2
            alive2 = (~d2) & (~tr2) & same2
            valid2 = d2 | alive2

            p_chg = next2_actor[s2] != a2
            sgn = np.where(p_chg, np.float32(-1.0), np.float32(1.0))
            if turn_gae:
                bnd2 = p_chg | (next2_is_turn[s2] != 0) | (next2_crossed_opp[s2] != 0)
                g2 = np.where(bnd2, g_f, np.float32(1.0))
                l2 = np.where(bnd2, l_f, np.float32(1.0))
            else:
                g2 = np.full(i2.shape[0], g_f, dtype=np.float32)
                l2 = np.full(i2.shape[0], l_f, dtype=np.float32)

            gidx2 = st + i2
            r_w2 = np.where(
                d2,
                (w_coef * outcome[gidx2] + m_coef * np.tanh(vp_margin[gidx2] / np.float32(20.0)))
                if m_coef > 0.0
                else outcome[gidx2],
                np.float32(0.0),
            )
            r_m2 = np.where(d2, vp_margin[gidx2], np.float32(0.0))
            vw2 = vw[i2]
            vm2 = vm[i2]
            bw2 = np.where(alive2, g2 * sgn * next2_v_win[s2], np.float32(0.0))
            bm2 = np.where(alive2, g2 * sgn * next2_v_mgn[s2], np.float32(0.0))
            cw2 = np.where(alive2, g2 * l2 * sgn * next2_gae_win[s2], np.float32(0.0))
            cm2 = np.where(alive2, g2 * l2 * sgn * next2_gae_mgn[s2], np.float32(0.0))
            dw2 = r_w2 + bw2 - vw2
            dm2 = r_m2 + bm2 - vm2
            gw2 = np.where(valid2, dw2 + cw2, np.float32(0.0))
            gm2 = np.where(valid2, dm2 + cm2, np.float32(0.0))

            adv[gidx2] = gw2
            ret_win[gidx2] = gw2 + vw2
            ret_mgn[gidx2] = gm2 + vm2
            td_valid[gidx2] = valid2.astype(np.float32)

            next2_v_win[s2] = vw2
            next2_v_mgn[s2] = vm2
            next2_gae_win[s2] = gw2
            next2_gae_mgn[s2] = gm2
            next2_actor[s2] = a2
            next2_is_turn[s2] = is_turn[gidx2]
            next2_crossed_opp[s2] = crossed_opp_turn[gidx2]
            next2_ep[s2] = ep2

        # ---- Branch 2: 3P/4P per-seat GAE (ZERO synth_turn + zero-sum V_win boundary anchor) ----
        m_mp = ~m2
        if m_mp.any():
            imp = np.nonzero(m_mp)[0]
            smp = s[imp]
            epmp = ep[imp]
            amp = act[imp]
            dmp = is_d[imp]
            trmp = is_tr[imp]
            vwmp = vw[imp]
            vmmp = vm[imp]
            gidxm = st + imp

            # 1. Propagate exact terminal outcomes (or truncation resets) to ALL other seats `o != act`!
            if dmp.any():
                d_loc = np.nonzero(dmp)[0]
                ds = smp[d_loc]
                dep = epmp[d_loc]
                dact = amp[d_loc]
                dout = outcome_all[gidxm[d_loc]]      # [K, 4]
                dmgn = vp_margin_all[gidxm[d_loc]]    # [K, 4]
                for o in range(4):
                    m_o = dact != o
                    if m_o.any():
                        so = ds[m_o]
                        seat_ep[so, o] = dep[m_o]
                        r_o = (
                            w_coef * dout[m_o, o] + m_coef * np.tanh(dmgn[m_o, o] / np.float32(20.0))
                            if m_coef > 0.0
                            else dout[m_o, o]
                        )
                        seat_v_win[so, o] = r_o
                        seat_v_mgn[so, o] = dmgn[m_o, o]
                        seat_gae_win[so, o] = np.float32(0.0)
                        seat_gae_mgn[so, o] = np.float32(0.0)
                        seat_is_term[so, o] = True
                        seat_boundary[so, o] = True

            if trmp.any():
                t_loc = np.nonzero(trmp)[0]
                ts = smp[t_loc]
                tact = amp[t_loc]
                for o in range(4):
                    m_o = tact != o
                    if m_o.any():
                        so = ts[m_o]
                        seat_ep[so, o] = np.uint64(0)
                        seat_is_term[so, o] = False
                        seat_gae_win[so, o] = np.float32(0.0)
                        seat_gae_mgn[so, o] = np.float32(0.0)

            # 2. Compute exact per-seat GAE for active step `(smp, amp)`
            same_ep = seat_ep[smp, amp] == epmp
            term_after = (~dmp) & (~trmp) & same_ep & seat_is_term[smp, amp]
            alive = (~dmp) & (~trmp) & same_ep & (~term_after)

            if turn_gae:
                b_flag = seat_boundary[smp, amp]
                g_step = np.where(b_flag, g_f, np.float32(1.0))
                l_step = np.where(b_flag, l_f, np.float32(1.0))
            else:
                g_step = np.full(imp.shape[0], g_f, dtype=np.float32)
                l_step = np.full(imp.shape[0], l_f, dtype=np.float32)

            r_act_win = (
                w_coef * outcome[gidxm] + m_coef * np.tanh(vp_margin[gidxm] / np.float32(20.0))
                if m_coef > 0.0
                else outcome[gidxm]
            )
            r_act_mgn = vp_margin[gidxm]

            nv_w = seat_v_win[smp, amp]
            nv_m = seat_v_mgn[smp, amp]
            ng_w = seat_gae_win[smp, amp]
            ng_m = seat_gae_mgn[smp, amp]

            # Terminal (direct done or ended by another seat after our last move) vs alive vs invalid
            direct_or_after = dmp | term_after
            term_target_w = np.where(dmp, r_act_win, nv_w)
            term_target_m = np.where(dmp, r_act_mgn, nv_m)

            delta_w_alive = g_step * nv_w - vwmp
            gae_w_alive = delta_w_alive + g_step * l_step * ng_w
            delta_m_alive = g_step * nv_m - vmmp
            gae_m_alive = delta_m_alive + g_step * l_step * ng_m

            gae_w = np.where(
                direct_or_after,
                term_target_w - vwmp,
                np.where(alive, gae_w_alive, np.float32(0.0)),
            )
            gae_m = np.where(
                direct_or_after,
                term_target_m - vmmp,
                np.where(alive, gae_m_alive, np.float32(0.0)),
            )
            valid = direct_or_after | alive

            adv[gidxm] = gae_w
            ret_win[gidxm] = np.where(direct_or_after, term_target_w, np.where(alive, gae_w + vwmp, vwmp))
            ret_mgn[gidxm] = np.where(direct_or_after, term_target_m, np.where(alive, gae_m + vmmp, vmmp))
            td_valid[gidxm] = valid.astype(np.float32)

            # 3. Update carries for `(smp, amp)` and mark boundary crossed for other seats `o != amp`
            carry_vw = vwmp.copy()
            carry_vm = vmmp.copy()
            if (center_mp_end_vwin or clamp_mp_end_vmgn) and no_synth_tail:
                is_tail_unfin = (~valid) & (~trmp) & (epmp == boot_ep[smp]) & (~seat_offset_applied[smp, amp])
                if is_tail_unfin.any():
                    ti = np.nonzero(is_tail_unfin)[0]
                    if center_mp_end_vwin:
                        carry_vw[ti] = vwmp[ti] - seat_end_offset[smp[ti], amp[ti]]
                    if clamp_mp_end_vmgn:
                        carry_vm[ti] = vmmp[ti] - seat_end_mgn_offset[smp[ti], amp[ti]]
                    seat_offset_applied[smp[ti], amp[ti]] = True

            seat_v_win[smp, amp] = carry_vw
            seat_v_mgn[smp, amp] = carry_vm
            seat_gae_win[smp, amp] = gae_w
            seat_gae_mgn[smp, amp] = gae_m
            seat_ep[smp, amp] = epmp
            seat_is_term[smp, amp] = False
            seat_boundary[smp, amp] = (is_turn[gidxm] != 0) | (crossed_opp_turn[gidxm] != 0)

            non_term = (~dmp) & (~trmp)
            if non_term.any():
                nt_loc = np.nonzero(non_term)[0]
                nts = smp[nt_loc]
                nta = amp[nt_loc]
                for o in range(4):
                    m_o = nta != o
                    if m_o.any():
                        seat_boundary[nts[m_o], o] = True

        # 4. Auxiliary terminal targets (aligned with `seats[1] = (me + 1) % n_players`)
        if compute_aux:
            assert aux_valid is not None and aux_scalars is not None and aux_binary is not None
            assert final_aux_by_idx is not None and turn_number is not None
            if is_d.any():
                for loc_i in np.nonzero(is_d)[0]:
                    fa = final_aux_by_idx.get(st + int(loc_i))
                    if fa is not None:
                        si = int(s[loc_i])
                        np_i = int(fa.get("n_players", len(fa["final_vp"])))
                        slot_aux_ep[si] = ep[loc_i]
                        slot_np[si] = np_i
                        slot_fvp[si, :np_i] = fa["final_vp"][:np_i]
                        slot_fcs[si, :np_i] = fa["final_cons"][:np_i]
                        slot_tot_t[si] = float(fa["total_turns"])
                        slot_upg[si, :np_i] = list(fa["upgrades_mask"][:np_i])
                        slot_proj[si, :np_i] = list(fa["base_proj_mask"][:np_i])
            has_aux = slot_aux_ep[s] == ep
            if has_aux.any():
                aloc = np.nonzero(has_aux)[0]
                aslot = s[aloc]
                me = act[aloc]
                op = (me + 1) % slot_np[aslot]
                gidx = st + aloc
                aux_valid[gidx] = np.float32(1.0)
                aux_scalars[gidx, 0] = slot_fvp[aslot, me] / np.float32(30.0)
                aux_scalars[gidx, 1] = slot_fvp[aslot, op] / np.float32(30.0)
                aux_scalars[gidx, 2] = slot_fcs[aslot, me] / np.float32(20.0)
                aux_scalars[gidx, 3] = slot_fcs[aslot, op] / np.float32(20.0)
                aux_scalars[gidx, 4] = np.maximum(
                    np.float32(0.0), slot_tot_t[aslot] - turn_number[gidx].astype(np.float32)
                ) / np.float32(30.0)
                me_u = slot_upg[aslot, me][:, None]
                op_u = slot_upg[aslot, op][:, None]
                me_p = slot_proj[aslot, me][:, None]
                op_p = slot_proj[aslot, op][:, None]
                aux_binary[gidx, 0:5] = ((me_u >> bit5) & 1).astype(np.float32)
                aux_binary[gidx, 5:10] = ((op_u >> bit5) & 1).astype(np.float32)
                aux_binary[gidx, 10:13] = ((me_p >> bit3) & 1).astype(np.float32)
                aux_binary[gidx, 13:16] = ((op_p >> bit3) & 1).astype(np.float32)

    return GaeResult(
        adv=adv,
        ret_win=ret_win,
        ret_mgn=ret_mgn,
        td_valid=td_valid,
        aux_valid=aux_valid,
        aux_scalars=aux_scalars,
        aux_binary=aux_binary,
        inc_aux_targets=None,
        inc_aux_weights=None,
    )
