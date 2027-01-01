//! Strictly public, symmetric `pub_history_v2` (`PUB_HISTORY_V2_DIM = 130`) encoder for Arkos 2.2 Universal.
//!
//! Zero-Leak Guarantees:
//! - Reads ONLY `arknova_core::public_history::PublicHistoryTracker::encode_seat(...)`,
//!   which is 0-bit invariant to all 6 hidden zones (`hand`, `final_cards`, `deck`,
//!   `final_deck`, `final_discard`, `tucked`, `marine_pouches`, `stored_cards`, `rng`,
//!   `action_draft`) and strictly zeroed on opening hidden frames (`ActionDraft / DraftRound /
//!   SetupKeep`).
//! - On 2P (`opp_idx = 1 - me_idx`), bit-for-bit identical to Arkos 2.2 2P `encode_pub_history_v2`.
//! - On 3P/4P, encodes `(opp_primary, me)` cleanly without wrapping to the wrong seat.

use arknova_core::ids::MAX_PLAYERS;
use arknova_core::public_history::{PublicHistoryTracker, PUB_HISTORY_DIM};
use arknova_core::state::GameState;

/// Fixed feature dimension of the symmetric `pub_history_v2` vector.
pub const PUB_HISTORY_V2_DIM: usize = 130;

/// Select the primary opponent seat for `me_idx`:
/// - On 2P: `(me_idx + 1) % 2` (exact 2P bijection).
/// - On 3P/4P: highest-VP opponent, tiebreak by smallest clockwise offset `(s + n_p - me_idx) % n_p`.
#[inline]
pub fn opp_primary_idx(state: &GameState, me_idx: usize) -> usize {
    let n_p = state.n_players().min(MAX_PLAYERS);
    if n_p <= 2 {
        return 1 - me_idx.min(1);
    }
    let mut best_seat = (me_idx + 1) % n_p;
    let mut best_vp = state.players[best_seat].victory_points();
    for off in 2..n_p {
        let s = (me_idx + off) % n_p;
        let vp = state.players[s].victory_points();
        if vp > best_vp {
            best_vp = vp;
            best_seat = s;
        }
    }
    best_seat
}

/// Encode the strictly public, symmetric `130d` history summary for explicit `(me_idx, opp_idx)`.
///
/// Layout (`130` floats):
/// - `[0..16]`   : Primary opponent cumulative public action profile (`opp_h128[0..16]`)
/// - `[16..32]`  : Actor cumulative public action profile (`me_h128[0..16]`)
/// - `[32..48]`  : Primary opponent revealed 16-tag preference (`opp_h128[16..32]`)
/// - `[48..64]`  : Actor revealed 16-tag preference (`me_h128[16..32]`)
/// - `[64..80]`  : Primary opponent signed last-step net tag signal (`played/taken - skipped/discarded`)
/// - `[80..112]` : Primary opponent `K=4` most recent `Frame::Turn` events (`4 x 8`)
/// - `[112..128]`: Actor `K=2` most recent `Frame::Turn` events (`2 x 8`)
/// - `[128..130]`: Symmetric tempo deltas `(opp_turns - me_turns)/35`, `(opp_break_push - me_break_push)`
#[inline]
pub fn encode_pub_history_v2_pair(
    tracker: &PublicHistoryTracker,
    me_idx: usize,
    opp_idx: usize,
    state: &GameState,
    out: &mut [f32; PUB_HISTORY_V2_DIM],
) {
    out.fill(0.0);
    let n_p = state.n_players().min(MAX_PLAYERS);
    if n_p < 2 || me_idx >= n_p || opp_idx >= n_p {
        return;
    }

    let mut opp_h = [0.0f32; PUB_HISTORY_DIM];
    let mut me_h = [0.0f32; PUB_HISTORY_DIM];
    tracker.encode_seat(opp_idx, state, &mut opp_h);
    tracker.encode_seat(me_idx, state, &mut me_h);

    out[0..16].copy_from_slice(&opp_h[0..16]);
    out[16..32].copy_from_slice(&me_h[0..16]);
    out[32..48].copy_from_slice(&opp_h[16..32]);
    out[48..64].copy_from_slice(&me_h[16..32]);
    for b in 0..16 {
        out[64 + b] = opp_h[32 + b] - opp_h[48 + b];
    }
    out[80..112].copy_from_slice(&opp_h[64..96]);
    out[112..128].copy_from_slice(&me_h[64..80]);
    out[128] = (opp_h[14] - me_h[14]).clamp(-1.0, 1.0);
    out[129] = (opp_h[6] - me_h[6]).clamp(-1.0, 1.0);
}

/// Encode the strictly public, symmetric `130d` history summary for `actor` (`0..n_players`),
/// pairing `actor` with `opp_primary_idx(state, actor)`.
#[inline]
pub fn encode_pub_history_v2(
    tracker: &PublicHistoryTracker,
    actor: u8,
    state: &GameState,
    out: &mut [f32; PUB_HISTORY_V2_DIM],
) {
    let me_idx = actor as usize;
    let opp_idx = opp_primary_idx(state, me_idx);
    encode_pub_history_v2_pair(tracker, me_idx, opp_idx, state, out);
}
