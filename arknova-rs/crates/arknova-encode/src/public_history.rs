//! Strictly public, symmetric `pub_history_v2` (`PUB_HISTORY_V2_DIM = 130`) encoder for Arkos 2.2.
//!
//! Zero-Leak & Zero-Core-Edit Guarantees:
//! - Reads ONLY `arknova_core::public_history::PublicHistoryTracker::encode_for_actor(...)`,
//!   which is already 0-bit invariant to all 6 hidden zones (`hand`, `final_cards`, `deck`,
//!   `final_deck`, `final_discard`, `tucked`, `marine_pouches`, `stored_cards`, `rng`,
//!   `action_draft`) and strictly zeroed on opening hidden frames (`ActionDraft / DraftRound /
//!   SetupKeep`).
//! - Encodes BOTH opponent (`seats[opp]`) and actor (`seats[actor]`) public action profiles and
//!   tag preferences symmetrically (fixing `v1`'s opp-only asymmetry for `V_obs` calibration) plus
//!   signed net last-step tag evidence (`played/taken - skipped/discarded`).

use arknova_core::ids::N_PLAYERS;
use arknova_core::public_history::{PublicHistoryTracker, PUB_HISTORY_DIM};
use arknova_core::state::GameState;

/// Fixed feature dimension of the symmetric `pub_history_v2` vector.
pub const PUB_HISTORY_V2_DIM: usize = 130;

/// Encode the strictly public, symmetric `130d` history summary for `actor` (`0` or `1`).
///
/// Layout (`130` floats):
/// - `[0..16]`   : Opponent cumulative public action profile (`opp_h128[0..16]`)
/// - `[16..32]`  : Actor cumulative public action profile (`me_h128[0..16]`)
/// - `[32..48]`  : Opponent revealed 16-tag preference (`opp_h128[16..32]`)
/// - `[48..64]`  : Actor revealed 16-tag preference (`me_h128[16..32]`)
/// - `[64..80]`  : Opponent signed last-step net tag signal (`played/taken - skipped/discarded`)
/// - `[80..112]` : Opponent `K=4` most recent `Frame::Turn` events (`4 x 8`)
/// - `[112..128]`: Actor `K=2` most recent `Frame::Turn` events (`2 x 8`)
/// - `[128..130]`: Symmetric tempo deltas `(opp_turns - me_turns)/35`, `(opp_break_push - me_break_push)`
#[inline]
pub fn encode_pub_history_v2(
    tracker: &PublicHistoryTracker,
    actor: u8,
    state: &GameState,
    out: &mut [f32; PUB_HISTORY_V2_DIM],
) {
    out.fill(0.0);
    let n_p = state.n_players().min(N_PLAYERS);
    if n_p < 2 {
        return;
    }
    let opp = (((actor as usize) + 1) % n_p) as u8;

    let mut opp_h = [0.0f32; PUB_HISTORY_DIM];
    let mut me_h = [0.0f32; PUB_HISTORY_DIM];
    // `encode_for_actor(actor)` reads `seats[(actor+1)%2] = seats[opp]`.
    tracker.encode_for_actor(actor, state, &mut opp_h);
    // `encode_for_actor(opp)` reads `seats[(opp+1)%2] = seats[actor]`.
    tracker.encode_for_actor(opp, state, &mut me_h);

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