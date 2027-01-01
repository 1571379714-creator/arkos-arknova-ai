//! Zero-copy PyO3 bindings for `arknova_search::PpoVecEnv`.
//!
//! Writes packed `v17`/`v18` observations directly into caller-owned pre-allocated C-contiguous
//! NumPy arrays (backed by pinned PyTorch tensors) via `PyReadwriteArrayDyn`, releasing the GIL
//! across the fused Rayon `step + encode` pass after validating non-overlapping byte ranges.

use crate::ParityEnv;
use arknova_core::data::game_data;
use arknova_core::ids::MapId;
use arknova_core::public_history::PUB_HISTORY_DIM;
use arknova_encode::{PackedOptionBuffers, PackedStateBuffers, V20_GLOBAL_DIM};
use arknova_search::ppo_env::{OppEncodedGroup, OppGroupBatch};
use arknova_search::{
    BootstrapMeta, DelayedTerminal, FinalAuxTargets, InitialEncodeMeta, OppBreakEvent,
    OppGroupSlice, OppTurnEvent, PpoAuditGame, PpoEnvConfig, PpoError, PpoVecEnv as RustPpoVecEnv,
    SlotMode, StepMeta,
};
use numpy::{Element, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyBufferError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList};

type StepTuple<'py> = (usize, usize, usize, usize, usize, usize, Bound<'py, PyDict>);
type BootstrapTuple<'py> = (usize, usize, Bound<'py, PyDict>);
type V21StepRet<'py> = (Bound<'py, PyDict>, Bound<'py, PyList>, Bound<'py, PyDict>);
type V21BootRet<'py> = (Bound<'py, PyDict>, Bound<'py, PyDict>);

pub(crate) fn map_ppo_err(e: PpoError) -> PyErr {
    match e {
        PpoError::InvalidAction(s) | PpoError::InvalidState(s) => PyValueError::new_err(s),
        PpoError::BufferTooSmall(s) => PyBufferError::new_err(s),
    }
}

pub(crate) struct SendSlice<T> {
    ptr: *mut T,
    len: usize,
}
unsafe impl<T> Send for SendSlice<T> {}
unsafe impl<T> Sync for SendSlice<T> {}

impl<T> SendSlice<T> {
    #[inline]
    pub(crate) unsafe fn as_mut_slice<'a>(&mut self) -> &'a mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    pub(crate) fn byte_range(&self) -> (usize, usize) {
        let start = self.ptr as usize;
        let bytes = self.len.saturating_mul(std::mem::size_of::<T>());
        (start, start.saturating_add(bytes))
    }
}

pub(crate) fn extract_opt_rw<'py, T: Element>(
    dict: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<(PyReadwriteArrayDyn<'py, T>, SendSlice<T>)>> {
    if dict.get_item(key)?.is_none() {
        return Ok(None);
    }
    extract_rw::<T>(dict, key).map(Some)
}

pub(crate) fn extract_rw<'py, T: Element>(
    dict: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<(PyReadwriteArrayDyn<'py, T>, SendSlice<T>)> {
    let item = dict
        .get_item(key)?
        .ok_or_else(|| PyKeyError::new_err(format!("missing buffer key '{key}'")))?;
    let mut arr: PyReadwriteArrayDyn<'py, T> = item.extract().map_err(|e| {
        PyTypeError::new_err(format!(
            "buffer key '{key}' must be a writable numpy ndarray with matching dtype: {e}"
        ))
    })?;
    let sl = arr.as_slice_mut().map_err(|e| {
        PyValueError::new_err(format!(
            "buffer key '{key}' must be C-contiguous and writable: {e}"
        ))
    })?;
    let ss = SendSlice {
        ptr: sl.as_mut_ptr(),
        len: sl.len(),
    };
    Ok((arr, ss))
}

#[allow(dead_code)]
pub(crate) struct StateBufGuards<'py> {
    scalars: PyReadwriteArrayDyn<'py, f32>,
    context: PyReadwriteArrayDyn<'py, i16>,
    packed_card_ids: PyReadwriteArrayDyn<'py, i16>,
    packed_set_extras: PyReadwriteArrayDyn<'py, f32>,
    packed_slot_kind: PyReadwriteArrayDyn<'py, u8>,
    maps_dyn: PyReadwriteArrayDyn<'py, u8>,
    maps_bid: PyReadwriteArrayDyn<'py, i16>,
    priv_sets: Option<PyReadwriteArrayDyn<'py, i16>>,
    priv_positions: Option<PyReadwriteArrayDyn<'py, f32>>,
    priv_scalars: Option<PyReadwriteArrayDyn<'py, f32>>,
}

pub(crate) struct RawStatePtrs {
    scalars: SendSlice<f32>,
    context: SendSlice<i16>,
    packed_card_ids: SendSlice<i16>,
    packed_set_extras: SendSlice<f32>,
    packed_slot_kind: SendSlice<u8>,
    maps_dyn: SendSlice<u8>,
    maps_bid: SendSlice<i16>,
    priv_sets: Option<SendSlice<i16>>,
    priv_positions: Option<SendSlice<f32>>,
    priv_scalars: Option<SendSlice<f32>>,
}

impl RawStatePtrs {
    pub(crate) fn push_ranges(&self, ranges: &mut Vec<(usize, usize)>) {
        ranges.push(self.scalars.byte_range());
        ranges.push(self.context.byte_range());
        ranges.push(self.packed_card_ids.byte_range());
        ranges.push(self.packed_set_extras.byte_range());
        ranges.push(self.packed_slot_kind.byte_range());
        ranges.push(self.maps_dyn.byte_range());
        ranges.push(self.maps_bid.byte_range());
        if let Some(ref s) = self.priv_sets {
            ranges.push(s.byte_range());
        }
        if let Some(ref s) = self.priv_positions {
            ranges.push(s.byte_range());
        }
        if let Some(ref s) = self.priv_scalars {
            ranges.push(s.byte_range());
        }
    }

    pub(crate) unsafe fn as_packed(&mut self) -> PackedStateBuffers<'_> {
        unsafe {
            PackedStateBuffers {
                scalars: self.scalars.as_mut_slice(),
                context: self.context.as_mut_slice(),
                packed_card_ids: self.packed_card_ids.as_mut_slice(),
                packed_set_extras: self.packed_set_extras.as_mut_slice(),
                packed_slot_kind: self.packed_slot_kind.as_mut_slice(),
                maps_dyn: self.maps_dyn.as_mut_slice(),
                maps_bid: self.maps_bid.as_mut_slice(),
                priv_sets: self.priv_sets.as_mut().map(|s| s.as_mut_slice()),
                priv_positions: self.priv_positions.as_mut().map(|s| s.as_mut_slice()),
                priv_scalars: self.priv_scalars.as_mut().map(|s| s.as_mut_slice()),
            }
        }
    }
}

#[allow(dead_code)]
pub(crate) struct OptBufGuards<'py> {
    option_words: PyReadwriteArrayDyn<'py, i16>,
    option_cards: PyReadwriteArrayDyn<'py, i16>,
    option_numbers: PyReadwriteArrayDyn<'py, f32>,
    option_cell_ids: PyReadwriteArrayDyn<'py, u8>,
    option_packed_slots: PyReadwriteArrayDyn<'py, i16>,
    option_build_cat: PyReadwriteArrayDyn<'py, u8>,
    counts: PyReadwriteArrayDyn<'py, i32>,
    owner: PyReadwriteArrayDyn<'py, i32>,
}

pub(crate) struct RawOptPtrs {
    option_words: SendSlice<i16>,
    option_cards: SendSlice<i16>,
    option_numbers: SendSlice<f32>,
    option_cell_ids: SendSlice<u8>,
    option_packed_slots: SendSlice<i16>,
    option_build_cat: SendSlice<u8>,
    counts: SendSlice<i32>,
    owner: SendSlice<i32>,
}

impl RawOptPtrs {
    pub(crate) fn push_ranges(&self, ranges: &mut Vec<(usize, usize)>) {
        ranges.push(self.option_words.byte_range());
        ranges.push(self.option_cards.byte_range());
        ranges.push(self.option_numbers.byte_range());
        ranges.push(self.option_cell_ids.byte_range());
        ranges.push(self.option_packed_slots.byte_range());
        ranges.push(self.option_build_cat.byte_range());
        ranges.push(self.counts.byte_range());
        ranges.push(self.owner.byte_range());
    }

    pub(crate) unsafe fn as_packed(&mut self) -> PackedOptionBuffers<'_> {
        unsafe {
            PackedOptionBuffers {
                option_words: self.option_words.as_mut_slice(),
                option_cards: self.option_cards.as_mut_slice(),
                option_numbers: self.option_numbers.as_mut_slice(),
                option_cell_ids: self.option_cell_ids.as_mut_slice(),
                option_packed_slots: self.option_packed_slots.as_mut_slice(),
                option_build_cat: self.option_build_cat.as_mut_slice(),
                counts: self.counts.as_mut_slice(),
                owner: self.owner.as_mut_slice(),
            }
        }
    }
}

pub(crate) fn extract_state_bufs<'py>(
    dict: &Bound<'py, PyDict>,
    require_priv: bool,
) -> PyResult<(StateBufGuards<'py>, RawStatePtrs)> {
    let (g_sc, p_sc) = extract_rw::<f32>(dict, "scalars")?;
    let (g_cx, p_cx) = extract_rw::<i16>(dict, "context")?;
    let (g_pcid, p_pcid) = extract_rw::<i16>(dict, "packed_card_ids")?;
    let (g_pse, p_pse) = extract_rw::<f32>(dict, "packed_set_extras")?;
    let (g_psk, p_psk) = extract_rw::<u8>(dict, "packed_slot_kind")?;
    let (g_md, p_md) = extract_rw::<u8>(dict, "maps_dyn")?;
    let (g_mb, p_mb) = extract_rw::<i16>(dict, "maps_bid")?;

    let (g_ps, p_ps, g_pp, p_pp, g_psc, p_psc) = if require_priv {
        let (a, b) = extract_rw::<i16>(dict, "priv_sets")?;
        let (c, d) = extract_rw::<f32>(dict, "priv_positions")?;
        let (e, f) = extract_rw::<f32>(dict, "priv_scalars")?;
        (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f))
    } else {
        (None, None, None, None, None, None)
    };

    Ok((
        StateBufGuards {
            scalars: g_sc,
            context: g_cx,
            packed_card_ids: g_pcid,
            packed_set_extras: g_pse,
            packed_slot_kind: g_psk,
            maps_dyn: g_md,
            maps_bid: g_mb,
            priv_sets: g_ps,
            priv_positions: g_pp,
            priv_scalars: g_psc,
        },
        RawStatePtrs {
            scalars: p_sc,
            context: p_cx,
            packed_card_ids: p_pcid,
            packed_set_extras: p_pse,
            packed_slot_kind: p_psk,
            maps_dyn: p_md,
            maps_bid: p_mb,
            priv_sets: p_ps,
            priv_positions: p_pp,
            priv_scalars: p_psc,
        },
    ))
}

pub(crate) fn extract_opt_bufs<'py>(dict: &Bound<'py, PyDict>) -> PyResult<(OptBufGuards<'py>, RawOptPtrs)> {
    let (g_ow, p_ow) = extract_rw::<i16>(dict, "option_words")?;
    let (g_oc, p_oc) = extract_rw::<i16>(dict, "option_cards")?;
    let (g_on, p_on) = extract_rw::<f32>(dict, "option_numbers")?;
    let (g_ol, p_ol) = extract_rw::<u8>(dict, "option_cell_ids")?;
    let (g_os, p_os) = extract_rw::<i16>(dict, "option_packed_slots")?;
    let (g_obc, p_obc) = extract_rw::<u8>(dict, "option_build_cat")?;
    let (g_cnt, p_cnt) = extract_rw::<i32>(dict, "counts")?;
    let (g_own, p_own) = extract_rw::<i32>(dict, "owner")?;
    Ok((
        OptBufGuards {
            option_words: g_ow,
            option_cards: g_oc,
            option_numbers: g_on,
            option_cell_ids: g_ol,
            option_packed_slots: g_os,
            option_build_cat: g_obc,
            counts: g_cnt,
            owner: g_own,
        },
        RawOptPtrs {
            option_words: p_ow,
            option_cards: p_oc,
            option_numbers: p_on,
            option_cell_ids: p_ol,
            option_packed_slots: p_os,
            option_build_cat: p_obc,
            counts: p_cnt,
            owner: p_own,
        },
    ))
}

pub(crate) fn verify_disjoint(ranges: &mut Vec<(usize, usize)>) -> PyResult<()> {
    ranges.retain(|&(s, e)| e > s);
    ranges.sort_unstable_by_key(|&(s, _)| s);
    for w in ranges.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(PyValueError::new_err(
                "output buffer dict contains aliased/overlapping numpy arrays",
            ));
        }
    }
    Ok(())
}

fn final_aux_to_pydict<'py>(py: Python<'py>, fa: FinalAuxTargets) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("final_vp", fa.final_vp.to_vec())?;
    d.set_item("final_appeal", fa.final_appeal.to_vec())?;
    d.set_item("final_cons", fa.final_cons.to_vec())?;
    d.set_item("total_turns", fa.total_turns)?;
    d.set_item("upgrades_mask", fa.upgrades_mask.to_vec())?;
    d.set_item("base_proj_mask", fa.base_proj_mask.to_vec())?;
    Ok(d)
}

fn opp_breaks_to_pylist<'py>(
    py: Python<'py>,
    obs: Vec<OppBreakEvent>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for ob in obs {
        let d = PyDict::new(py);
        d.set_item("slot_id", ob.slot_id)?;
        d.set_item("episode_id", ob.episode_id)?;
        d.set_item("break_occ", ob.break_occ)?;
        d.set_item("break_inc", ob.break_inc.to_vec())?;
        list.append(d)?;
    }
    Ok(list)
}

fn delayed_terminals_to_pylist<'py>(
    py: Python<'py>,
    dts: Vec<DelayedTerminal>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for dt in dts {
        let d = PyDict::new(py);
        d.set_item("slot_id", dt.slot_id)?;
        d.set_item("episode_id", dt.episode_id)?;
        d.set_item("learner_seat", dt.learner_seat)?;
        d.set_item("outcome_learner", dt.outcome_learner)?;
        d.set_item("vp_margin_learner", dt.vp_margin_learner)?;
        d.set_item("truncated", dt.truncated != 0)?;
        match dt.final_aux {
            Some(fa) => d.set_item("final_aux", final_aux_to_pydict(py, fa)?)?,
            None => d.set_item("final_aux", py.None())?,
        }
        list.append(d)?;
    }
    Ok(list)
}

fn opp_turns_to_pylist<'py>(
    py: Python<'py>,
    evs: Vec<OppTurnEvent>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for ev in evs {
        let d = PyDict::new(py);
        d.set_item("slot_id", ev.slot_id)?;
        d.set_item("episode_id", ev.episode_id)?;
        d.set_item("actor", ev.actor)?;
        d.set_item("action_kind", ev.action_kind)?;
        list.append(d)?;
    }
    Ok(list)
}

fn opp_groups_to_pylist<'py>(
    py: Python<'py>,
    groups: Vec<OppGroupSlice>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for g in groups {
        list.append((g.opp_id, g.n_start, g.n_end, g.m_start, g.m_end))?;
    }
    Ok(list)
}

fn opp_encoded_groups_to_pylist<'py>(
    py: Python<'py>,
    groups: Vec<OppEncodedGroup>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for g in groups {
        let d = PyDict::new(py);
        d.set_item("opp_id", g.opp_id)?;
        d.set_item("encoder_version", g.encoder_version)?;
        d.set_item("slot_indices", PyArray1::from_vec(py, g.slot_indices))?;
        d.set_item("n_states", g.n_states)?;
        d.set_item("n_options", g.n_options)?;
        let batch_dict = match g.batch {
            OppGroupBatch::V18(b18) => {
                let bd = crate::encoded_batch_to_pydict(py, b18)?;
                bd.set_item("encoder_version", 18u8)?;
                bd.set_item("enc_v20", false)?;
                bd.set_item("privileged", false)?;
                bd
            }
            OppGroupBatch::V20 { batch, pub_history } => {
                let bd =
                    crate::search_bindings::encoded_batch_v20_to_pydict(py, batch, Some(pub_history))?;
                // `FastArkNovaPPONet` with `enc_v20=True` keeps base `encoder_version == 18`.
                bd.set_item("encoder_version", 18u8)?;
                bd.set_item("enc_v20", true)?;
                bd.set_item("opp_gen", 20u8)?;
                bd.set_item("privileged", false)?;
                bd
            }
            OppGroupBatch::V21(b21) => crate::v21_bindings::v21_batch_to_pydict(py, b21, true)?,
        };
        d.set_item("batch", batch_dict)?;
        list.append(d)?;
    }
    Ok(list)
}

fn parse_map_id_any(obj: &Bound<'_, PyAny>) -> PyResult<MapId> {
    if let Ok(idx) = obj.extract::<usize>() {
        return MapId::ALL_25.get(idx).copied().ok_or_else(|| {
            PyValueError::new_err(format!("map_id index {idx} out of range [0, 25)"))
        });
    }
    if let Ok(name) = obj.extract::<String>() {
        return MapId::parse(&name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown map name '{name}'")));
    }
    Err(PyTypeError::new_err(
        "map_id must be an int in [0, 25) or a map name str",
    ))
}

fn initial_meta_to_tuple<'py>(py: Python<'py>, m: InitialEncodeMeta) -> PyResult<StepTuple<'py>> {
    let d = PyDict::new(py);
    let n_l = m.n_l;
    let n_o = m.n_o;
    d.set_item("learner_slots", PyArray1::from_vec(py, m.learner_slots))?;
    d.set_item("opp_slots", PyArray1::from_vec(py, m.opp_slots))?;
    d.set_item("opp_groups", opp_groups_to_pylist(py, m.opp_groups)?)?;
    d.set_item("actor", PyArray1::from_vec(py, m.actor))?;
    d.set_item("is_turn", PyArray1::from_vec(py, m.is_turn))?;
    d.set_item(
        "crossed_opp_turn",
        PyArray1::from_vec(py, m.crossed_opp_turn),
    )?;
    d.set_item("episode_id", PyArray1::from_vec(py, m.episode_id))?;
    d.set_item("turn_number", PyArray1::from_vec(py, m.turn_number))?;
    d.set_item(
        "is_rgsc_restart",
        PyArray1::from_vec(py, m.is_rgsc_restart),
    )?;
    if let Some(ph) = m.pub_history {
        d.set_item(
            "pub_history",
            PyArray1::from_vec(py, ph).reshape([n_l, PUB_HISTORY_DIM])?,
        )?;
    }
    if let Some(oph) = m.opp_pub_history {
        d.set_item(
            "opp_pub_history",
            PyArray1::from_vec(py, oph).reshape([n_o, PUB_HISTORY_DIM])?,
        )?;
    }
    if let Some(vg) = m.v20_global {
        d.set_item(
            "v20_global",
            PyArray1::from_vec(py, vg).reshape([n_l, V20_GLOBAL_DIM])?,
        )?;
    }
    if let Some(ovg) = m.opp_v20_global {
        d.set_item(
            "opp_v20_global",
            PyArray1::from_vec(py, ovg).reshape([n_o, V20_GLOBAL_DIM])?,
        )?;
    }
    if let Some(bcs) = m.boot_cur_stats {
        d.set_item("boot_cur_stats", PyArray1::from_vec(py, bcs).reshape([n_l, 6])?)?;
    }
    if let Some(bip) = m.boot_in_break_phase2 {
        d.set_item("boot_in_break_phase2", PyArray1::from_vec(py, bip))?;
    }
    Ok((m.n_l, m.m_l, m.pack_l, m.n_o, m.m_o, m.pack_o, d))
}

fn bootstrap_meta_to_tuple<'py>(
    py: Python<'py>,
    m: BootstrapMeta,
) -> PyResult<BootstrapTuple<'py>> {
    let d = PyDict::new(py);
    let n_envs = m.n_envs;
    d.set_item("actor", PyArray1::from_vec(py, m.actor))?;
    d.set_item("is_turn", PyArray1::from_vec(py, m.is_turn))?;
    d.set_item(
        "crossed_opp_turn",
        PyArray1::from_vec(py, m.crossed_opp_turn),
    )?;
    d.set_item("episode_id", PyArray1::from_vec(py, m.episode_id))?;
    d.set_item("turn_number", PyArray1::from_vec(py, m.turn_number))?;
    if let Some(ph) = m.pub_history {
        d.set_item(
            "pub_history",
            PyArray1::from_vec(py, ph).reshape([n_envs, PUB_HISTORY_DIM])?,
        )?;
    }
    if let Some(vg) = m.v20_global {
        d.set_item(
            "v20_global",
            PyArray1::from_vec(py, vg).reshape([n_envs, V20_GLOBAL_DIM])?,
        )?;
    }
    if let Some(bcs) = m.boot_cur_stats {
        d.set_item("boot_cur_stats", PyArray1::from_vec(py, bcs).reshape([n_envs, 6])?)?;
    }
    if let Some(bip) = m.boot_in_break_phase2 {
        d.set_item("boot_in_break_phase2", PyArray1::from_vec(py, bip))?;
    }
    Ok((m.n_envs, m.pack_len, d))
}

fn step_meta_to_tuple<'py>(py: Python<'py>, m: StepMeta) -> PyResult<StepTuple<'py>> {
    let d = PyDict::new(py);
    let prev_n_l = m.prev_slots.len();
    let n_l = m.n_l;
    let n_o = m.n_o;
    let has_inc_aux = m.step_break_occ.is_some();
    let has_hist = m.step_pub_history.is_some();
    d.set_item("prev_slots", PyArray1::from_vec(py, m.prev_slots))?;
    d.set_item("prev_actor", PyArray1::from_vec(py, m.prev_actor))?;
    d.set_item("prev_episode_id", PyArray1::from_vec(py, m.prev_episode_id))?;
    d.set_item("done", PyArray1::from_vec(py, m.done))?;
    d.set_item("truncated", PyArray1::from_vec(py, m.truncated))?;
    d.set_item("outcome_actor", PyArray1::from_vec(py, m.outcome_actor))?;
    d.set_item("vp_margin_actor", PyArray1::from_vec(py, m.vp_margin_actor))?;

    let fa_list = PyList::empty(py);
    for (local_i, fa) in m.final_aux {
        fa_list.append((local_i, final_aux_to_pydict(py, fa)?))?;
    }
    d.set_item("final_aux", fa_list)?;
    d.set_item(
        "delayed_terminals",
        delayed_terminals_to_pylist(py, m.delayed_terminals)?,
    )?;
    if let Some(sbo) = m.step_break_occ {
        d.set_item("step_break_occ", PyArray1::from_vec(py, sbo))?;
    }
    if let Some(sbi) = m.step_break_inc {
        d.set_item("step_break_inc", PyArray1::from_vec(py, sbi).reshape([prev_n_l, 2])?)?;
    }
    if let Some(scs) = m.step_cur_stats {
        d.set_item("step_cur_stats", PyArray1::from_vec(py, scs).reshape([prev_n_l, 6])?)?;
    }
    if has_inc_aux {
        d.set_item("opp_break_events", opp_breaks_to_pylist(py, m.opp_break_events)?)?;
    }
    if let Some(sph) = m.step_pub_history {
        d.set_item(
            "step_pub_history",
            PyArray1::from_vec(py, sph).reshape([prev_n_l, PUB_HISTORY_DIM])?,
        )?;
    }
    if let Some(sta) = m.step_turn_action {
        d.set_item("step_turn_action", PyArray1::from_vec(py, sta))?;
    }
    if let Some(sfot) = m.step_forced_opp_turn {
        d.set_item("step_forced_opp_turn", PyArray1::from_vec(py, sfot))?;
    }
    if has_hist {
        d.set_item("opp_turn_events", opp_turns_to_pylist(py, m.opp_turn_events)?)?;
    }

    let nxt = PyDict::new(py);
    nxt.set_item("learner_slots", PyArray1::from_vec(py, m.learner_slots))?;
    nxt.set_item("opp_slots", PyArray1::from_vec(py, m.opp_slots))?;
    nxt.set_item("opp_groups", opp_groups_to_pylist(py, m.opp_groups)?)?;
    nxt.set_item("actor", PyArray1::from_vec(py, m.next_actor))?;
    nxt.set_item("is_turn", PyArray1::from_vec(py, m.next_is_turn))?;
    nxt.set_item(
        "crossed_opp_turn",
        PyArray1::from_vec(py, m.next_crossed_opp_turn),
    )?;
    nxt.set_item("episode_id", PyArray1::from_vec(py, m.next_episode_id))?;
    nxt.set_item("turn_number", PyArray1::from_vec(py, m.next_turn_number))?;
    nxt.set_item(
        "is_rgsc_restart",
        PyArray1::from_vec(py, m.next_is_rgsc_restart),
    )?;
    if let Some(nph) = m.next_pub_history {
        nxt.set_item(
            "pub_history",
            PyArray1::from_vec(py, nph).reshape([n_l, PUB_HISTORY_DIM])?,
        )?;
    }
    if let Some(oph) = m.next_opp_pub_history {
        nxt.set_item(
            "opp_pub_history",
            PyArray1::from_vec(py, oph).reshape([n_o, PUB_HISTORY_DIM])?,
        )?;
    }
    if let Some(nvg) = m.next_v20_global {
        nxt.set_item(
            "v20_global",
            PyArray1::from_vec(py, nvg).reshape([n_l, V20_GLOBAL_DIM])?,
        )?;
    }
    if let Some(ovg) = m.next_opp_v20_global {
        nxt.set_item(
            "opp_v20_global",
            PyArray1::from_vec(py, ovg).reshape([n_o, V20_GLOBAL_DIM])?,
        )?;
    }
    if let Some(nbcs) = m.next_boot_cur_stats {
        nxt.set_item("boot_cur_stats", PyArray1::from_vec(py, nbcs).reshape([n_l, 6])?)?;
    }
    if let Some(nbip) = m.next_boot_in_break_phase2 {
        nxt.set_item("boot_in_break_phase2", PyArray1::from_vec(py, nbip))?;
    }
    d.set_item("next", nxt)?;

    Ok((m.n_l, m.m_l, m.pack_l, m.n_o, m.m_o, m.pack_o, d))
}

fn audit_to_pydict<'py>(py: Python<'py>, g: PpoAuditGame) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("seed", g.seed)?;
    d.set_item("episode_id", g.episode_id)?;
    d.set_item("map_name", g.map_id.as_str())?;
    d.set_item("opp_map_name", g.opp_map_id.as_str())?;
    d.set_item("is_selfplay", g.is_selfplay)?;
    d.set_item("learner_seat", g.learner_seat)?;
    d.set_item("opp_id", g.opp_id)?;
    d.set_item("opp_snap_id", g.opp_snap_id)?;
    d.set_item("scores", g.scores.to_vec())?;
    d.set_item("winners", g.winners)?;
    d.set_item("decisions", g.decisions)?;
    d.set_item("truncated", g.truncated)?;
    d.set_item("is_rgsc_restart", g.is_rgsc_restart)?;
    d.set_item("rgsc_start_turn", g.rgsc_start_turn)?;
    d.set_item("t10_appeal", g.t10_appeal.to_vec())?;
    d.set_item("t10_cons", g.t10_cons.to_vec())?;
    let mut seats = Vec::with_capacity(2);
    for s in &g.seats {
        let sd = PyDict::new(py);
        sd.set_item("score", s.score)?;
        sd.set_item("turns", s.turns)?;
        sd.set_item("final_appeal", s.final_appeal)?;
        sd.set_item("final_cons", s.final_cons)?;
        sd.set_item("upgrades_mask", s.upgrades_mask)?;
        sd.set_item("enclosure_sizes", s.enclosure_sizes.to_vec())?;
        sd.set_item("pavilion_cnt", s.pavilion_cnt)?;
        sd.set_item("kiosk_cnt", s.kiosk_cnt)?;
        sd.set_item("special_bldg_cnt", s.special_bldg_cnt)?;
        sd.set_item("animals_played", s.animals_played)?;
        sd.set_item("sponsors_played", s.sponsors_played)?;
        sd.set_item("projects_supported", s.projects_supported)?;
        seats.push(sd);
    }
    d.set_item("seats", seats)?;
    Ok(d)
}

/// High-throughput zero-copy vectorized PPO environment with fused Rayon `step + packed v18 encode`.
#[pyclass(name = "PpoVecEnv")]
pub struct PyPpoVecEnv {
    inner: RustPpoVecEnv,
}

#[pymethods]
impl PyPpoVecEnv {
    #[new]
    #[pyo3(signature = (
        n_envs=1024,
        base_seed=2026120900,
        num_threads=8,
        v18_housing=true,
        privileged=true,
        pool_fraction=0.0,
        max_decisions=2500,
        use_py_rng=false,
        map_pool=None,
        opp_map_pool=None,
        opp_map_weights=None,
        asym_selfplay_prob=0.0,
        map_weights=None,
        collect_inc_aux=false,
        asym_excluded_maps=None,
        rgsc_restart_prob=0.0,
        rgsc_min_turn=12,
        rgsc_max_turn=30,
        rgsc_max_buf=16384,
        collect_history=false,
        rgsc_selfplay_only=true,
        enc_v20=false,
        randomize_simultaneous_order=true,
        enc_v21=false,
        search_rgsc_prob=0.0,
        search_rgsc_min_turn=10,
        search_rgsc_max_turn=28,
        search_rgsc_max_buf=8192
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        n_envs: usize,
        base_seed: u64,
        num_threads: usize,
        v18_housing: bool,
        privileged: bool,
        pool_fraction: f32,
        max_decisions: u32,
        use_py_rng: bool,
        map_pool: Option<Vec<String>>,
        opp_map_pool: Option<Vec<String>>,
        opp_map_weights: Option<Vec<f32>>,
        asym_selfplay_prob: f32,
        map_weights: Option<Vec<f32>>,
        collect_inc_aux: bool,
        asym_excluded_maps: Option<Vec<String>>,
        rgsc_restart_prob: f32,
        rgsc_min_turn: u16,
        rgsc_max_turn: u16,
        rgsc_max_buf: usize,
        collect_history: bool,
        rgsc_selfplay_only: bool,
        enc_v20: bool,
        randomize_simultaneous_order: bool,
        enc_v21: bool,
        search_rgsc_prob: f32,
        search_rgsc_min_turn: u16,
        search_rgsc_max_turn: u16,
        search_rgsc_max_buf: usize,
    ) -> PyResult<Self> {
        if n_envs == 0 {
            return Err(PyValueError::new_err("n_envs must be > 0"));
        }
        if !rgsc_restart_prob.is_finite() || !(0.0..=1.0).contains(&rgsc_restart_prob) {
            return Err(PyValueError::new_err(format!(
                "rgsc_restart_prob must be in [0.0, 1.0], got {rgsc_restart_prob}"
            )));
        }
        if rgsc_max_buf == 0 {
            return Err(PyValueError::new_err("rgsc_max_buf must be > 0"));
        }
        if rgsc_min_turn > rgsc_max_turn {
            return Err(PyValueError::new_err(format!(
                "rgsc_min_turn ({rgsc_min_turn}) must be <= rgsc_max_turn ({rgsc_max_turn})"
            )));
        }
        if !search_rgsc_prob.is_finite() || !(0.0..=1.0).contains(&search_rgsc_prob) {
            return Err(PyValueError::new_err(format!(
                "search_rgsc_prob must be in [0.0, 1.0] (capped at 0.50), got {search_rgsc_prob}"
            )));
        }
        if search_rgsc_max_buf == 0 {
            return Err(PyValueError::new_err("search_rgsc_max_buf must be > 0"));
        }
        if search_rgsc_min_turn > search_rgsc_max_turn {
            return Err(PyValueError::new_err(format!(
                "search_rgsc_min_turn ({search_rgsc_min_turn}) must be <= search_rgsc_max_turn ({search_rgsc_max_turn})"
            )));
        }
        let parsed_maps = crate::parse_map_pool(map_pool)?;
        let parsed_opp_maps = if let Some(om) = opp_map_pool {
            if om.is_empty() {
                Vec::new()
            } else {
                crate::parse_map_pool(Some(om))?
            }
        } else {
            Vec::new()
        };
        let parsed_asym_excl = if let Some(ae) = asym_excluded_maps {
            if ae.is_empty() {
                Vec::new()
            } else {
                crate::parse_map_pool(Some(ae))?
            }
        } else {
            Vec::new()
        };
        let parsed_map_weights = map_weights.unwrap_or_default();
        let parsed_opp_weights = opp_map_weights.unwrap_or_default();
        let cfg = PpoEnvConfig {
            n_envs,
            base_seed,
            num_threads,
            v18_housing,
            privileged,
            pool_fraction,
            max_decisions,
            use_py_rng,
            map_pool: parsed_maps,
            map_weights: parsed_map_weights,
            opp_map_pool: parsed_opp_maps,
            opp_map_weights: parsed_opp_weights,
            asym_selfplay_prob,
            asym_excluded_maps: parsed_asym_excl,
            collect_inc_aux,
            rgsc_restart_prob,
            rgsc_min_turn,
            rgsc_max_turn,
            rgsc_max_buf,
            collect_history,
            rgsc_selfplay_only,
            enc_v20,
            randomize_simultaneous_order,
            enc_v21,
            search_rgsc_prob: search_rgsc_prob.clamp(0.0, 0.50),
            search_rgsc_min_turn,
            search_rgsc_max_turn,
            search_rgsc_max_buf,
        };
        let gd = game_data();
        let inner = py.detach(|| RustPpoVecEnv::new(cfg, gd));
        Ok(Self { inner })
    }

    #[getter]
    fn n_envs(&self) -> usize {
        self.inner.n_envs()
    }

    fn num_learner_slots(&self) -> usize {
        self.inner.num_learner_slots()
    }

    fn num_opp_slots(&self) -> usize {
        self.inner.num_opp_slots()
    }

    fn has_vs_opponent_slots(&self) -> bool {
        self.inner.has_vs_opponent_slots()
    }

    fn set_map_weights(&mut self, weights: Vec<f32>) {
        self.inner.set_map_weights(weights);
    }

    fn set_opp_map_weights(&mut self, weights: Vec<f32>) {
        self.inner.set_opp_map_weights(weights);
    }

    fn set_asym_selfplay_prob(&mut self, prob: f32) {
        self.inner.set_asym_selfplay_prob(prob);
    }

    fn set_asym_excluded_maps(&mut self, maps: Vec<String>) -> PyResult<()> {
        let parsed = if maps.is_empty() {
            Vec::new()
        } else {
            crate::parse_map_pool(Some(maps))?
        };
        self.inner.set_asym_excluded_maps(parsed);
        Ok(())
    }

    fn set_opp_snap_id(&mut self, opp_id: u8, snap_id: u32) {
        self.inner.set_opp_snap_id(opp_id, snap_id);
    }

    fn set_opp_encoder_version(&mut self, opp_id: u8, ver: u8) -> PyResult<()> {
        self.inner
            .set_opp_encoder_version(opp_id, ver)
            .map_err(map_ppo_err)
    }

    fn opp_encoder_version(&self, opp_id: u8) -> u8 {
        self.inner.opp_encoder_version(opp_id)
    }

    #[pyo3(signature = (pool_fraction, immediate=false))]
    fn set_pool_fraction(&mut self, pool_fraction: f32, immediate: bool) {
        self.inner.set_pool_fraction(pool_fraction, immediate);
    }

    /// Configure simultaneous multi-group `VsOpponent` fractions: `[(opp_id, frac), ...]`.
    #[pyo3(signature = (groups, immediate=false))]
    fn set_group_fractions(&mut self, groups: Vec<(u8, f32)>, immediate: bool) -> PyResult<()> {
        self.inner
            .set_group_fractions(&groups, immediate)
            .map_err(map_ppo_err)
    }

    /// Set per-slot modes: `(0, _)` = SelfPlay, `(opp_id >= 1, learner_seat in {0, 1})` = VsOpponent.
    #[pyo3(signature = (modes, immediate=false))]
    fn set_slot_modes(&mut self, modes: Vec<(u8, u8)>, immediate: bool) -> PyResult<()> {
        let mut parsed = Vec::with_capacity(modes.len());
        for (opp_id, learner_seat) in modes {
            if opp_id == 0 {
                parsed.push(SlotMode::SelfPlay);
            } else {
                if learner_seat > 1 {
                    return Err(PyValueError::new_err(format!(
                        "learner_seat must be 0 or 1, got {learner_seat}"
                    )));
                }
                parsed.push(SlotMode::VsOpponent {
                    learner_seat,
                    opp_id,
                    opp_snap_id: 0,
                });
            }
        }
        self.inner
            .set_slot_modes(&parsed, immediate)
            .map_err(map_ppo_err)
    }

    /// Reset a specific list of slot indices cleanly (for zero-bias env staggering).
    fn reset_slots(&mut self, py: Python<'_>, slot_indices: Vec<usize>) -> PyResult<()> {
        let gd = game_data();
        py.detach(|| self.inner.reset_slots(&slot_indices, gd))
            .map_err(map_ppo_err)
    }

    /// Zero all cumulative counters and drop all pending audits (call after warmup staggering).
    fn reset_stats(&mut self) {
        self.inner.reset_stats();
    }

    #[pyo3(signature = (learner_buf, opp_buf=None))]
    fn encode_initial_into<'py>(
        &self,
        py: Python<'py>,
        learner_buf: &Bound<'py, PyDict>,
        opp_buf: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<StepTuple<'py>> {
        let req_priv = self.inner.config().privileged;
        let (_lg_s, mut lp_s) = extract_state_bufs(learner_buf, req_priv)?;
        let (_lg_o, mut lp_o) = extract_opt_bufs(learner_buf)?;
        let mut ranges = Vec::with_capacity(36);
        lp_s.push_ranges(&mut ranges);
        lp_o.push_ranges(&mut ranges);

        let opp_extracted = match opp_buf {
            Some(od) => {
                let (og_s, op_s) = extract_state_bufs(od, false)?;
                let (og_o, op_o) = extract_opt_bufs(od)?;
                op_s.push_ranges(&mut ranges);
                op_o.push_ranges(&mut ranges);
                Some(((og_s, og_o), (op_s, op_o)))
            }
            None => None,
        };
        verify_disjoint(&mut ranges)?;

        let (_opp_guards, mut opp_raw) = match opp_extracted {
            Some((g, p)) => (Some(g), Some(p)),
            None => (None, None),
        };

        let gd = game_data();
        let meta = py
            .detach(|| unsafe {
                let mut lsb = lp_s.as_packed();
                let mut lob = lp_o.as_packed();
                match opp_raw.as_mut() {
                    Some((os, oo)) => {
                        let mut osb = os.as_packed();
                        let mut oob = oo.as_packed();
                        self.inner.encode_initial_into(
                            &mut lsb,
                            &mut lob,
                            Some((&mut osb, &mut oob)),
                            gd,
                        )
                    }
                    None => self.inner.encode_initial_into(&mut lsb, &mut lob, None, gd),
                }
            })
            .map_err(map_ppo_err)?;

        initial_meta_to_tuple(py, meta)
    }

    fn encode_all_for_bootstrap_into<'py>(
        &self,
        py: Python<'py>,
        buf: &Bound<'py, PyDict>,
    ) -> PyResult<BootstrapTuple<'py>> {
        let req_priv = self.inner.config().privileged;
        let (_g_s, mut p_s) = extract_state_bufs(buf, req_priv)?;
        let mut ranges = Vec::with_capacity(12);
        p_s.push_ranges(&mut ranges);
        verify_disjoint(&mut ranges)?;

        let gd = game_data();
        let meta = py
            .detach(|| unsafe {
                let mut sb = p_s.as_packed();
                self.inner.encode_all_for_bootstrap_into(&mut sb, gd)
            })
            .map_err(map_ppo_err)?;

        bootstrap_meta_to_tuple(py, meta)
    }

    fn step_and_encode_into<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i32>,
        learner_buf: &Bound<'py, PyDict>,
    ) -> PyResult<StepTuple<'py>> {
        let acts = actions.as_slice()?.to_vec();
        let req_priv = self.inner.config().privileged;
        let (_lg_s, mut lp_s) = extract_state_bufs(learner_buf, req_priv)?;
        let (_lg_o, mut lp_o) = extract_opt_bufs(learner_buf)?;
        let mut ranges = Vec::with_capacity(20);
        lp_s.push_ranges(&mut ranges);
        lp_o.push_ranges(&mut ranges);
        verify_disjoint(&mut ranges)?;

        let gd = game_data();
        let meta = py
            .detach(|| unsafe {
                let mut lsb = lp_s.as_packed();
                let mut lob = lp_o.as_packed();
                self.inner
                    .step_and_encode_into(&acts, &mut lsb, &mut lob, gd)
            })
            .map_err(map_ppo_err)?;

        step_meta_to_tuple(py, meta)
    }

    fn step_and_encode_dual_into<'py>(
        &mut self,
        py: Python<'py>,
        learner_actions: PyReadonlyArray1<'py, i32>,
        opp_actions: PyReadonlyArray1<'py, i32>,
        learner_buf: &Bound<'py, PyDict>,
        opp_buf: &Bound<'py, PyDict>,
    ) -> PyResult<StepTuple<'py>> {
        let l_acts = learner_actions.as_slice()?.to_vec();
        let o_acts = opp_actions.as_slice()?.to_vec();
        let req_priv = self.inner.config().privileged;
        let (_lg_s, mut lp_s) = extract_state_bufs(learner_buf, req_priv)?;
        let (_lg_o, mut lp_o) = extract_opt_bufs(learner_buf)?;
        let (_og_s, mut op_s) = extract_state_bufs(opp_buf, false)?;
        let (_og_o, mut op_o) = extract_opt_bufs(opp_buf)?;
        let mut ranges = Vec::with_capacity(36);
        lp_s.push_ranges(&mut ranges);
        lp_o.push_ranges(&mut ranges);
        op_s.push_ranges(&mut ranges);
        op_o.push_ranges(&mut ranges);
        verify_disjoint(&mut ranges)?;

        let gd = game_data();
        let meta = py
            .detach(|| unsafe {
                let mut lsb = lp_s.as_packed();
                let mut lob = lp_o.as_packed();
                let mut osb = op_s.as_packed();
                let mut oob = op_o.as_packed();
                self.inner.step_and_encode_dual_into(
                    &l_acts, &o_acts, &mut lsb, &mut lob, &mut osb, &mut oob, gd,
                )
            })
            .map_err(map_ppo_err)?;

        step_meta_to_tuple(py, meta)
    }

    fn take_pending_step_meta<'py>(&mut self, py: Python<'py>) -> PyResult<Option<StepTuple<'py>>> {
        match self.inner.take_pending_step_meta() {
            Some(m) => Ok(Some(step_meta_to_tuple(py, m)?)),
            None => Ok(None),
        }
    }

    fn drain_completed_audits<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let raw = self.inner.drain_completed_audits();
        let mut out = Vec::with_capacity(raw.len());
        for g in raw {
            out.push(audit_to_pydict(py, g)?);
        }
        Ok(out)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("total_decisions", s.total_decisions)?;
        d.set_item("total_learner_decisions", s.total_learner_decisions)?;
        d.set_item("total_opp_decisions", s.total_opp_decisions)?;
        d.set_item("total_games", s.total_games)?;
        d.set_item("truncated_games", s.truncated_games)?;
        d.set_item("pending_audits", s.pending_audits)?;
        Ok(d)
    }

    fn record_v_world(&mut self, v_world: PyReadonlyArray1<'_, f32>) -> PyResult<usize> {
        let v_owned: Vec<f32>;
        let v_slice: &[f32] = match v_world.as_slice() {
            Ok(s) => s,
            Err(_) => {
                v_owned = v_world.as_array().iter().copied().collect();
                v_owned.as_slice()
            }
        };
        self.inner.record_v_world(v_slice).map_err(map_ppo_err)
    }

    fn set_rgsc_restart_prob(&mut self, prob: f32) -> PyResult<()> {
        if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err(PyValueError::new_err(format!(
                "rgsc_restart_prob must be in [0.0, 1.0], got {prob}"
            )));
        }
        self.inner.set_rgsc_restart_prob(prob);
        Ok(())
    }

    fn rgsc_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.rgsc_stats();
        let ss = self.inner.search_rgsc_stats();
        let d = PyDict::new(py);
        d.set_item("enabled", s.enabled)?;
        d.set_item("restart_prob", s.restart_prob)?;
        d.set_item("min_turn", s.min_turn)?;
        d.set_item("max_turn", s.max_turn)?;
        d.set_item("max_buf", s.max_buf)?;
        d.set_item("prb_len", s.prb_len)?;
        d.set_item("pushed", s.pushed)?;
        d.set_item("popped", s.popped)?;
        d.set_item("det_skipped_rng", s.det_skipped_rng)?;
        d.set_item("restarts", s.restarts)?;
        d.set_item("turn0_resets", s.turn0_resets)?;
        d.set_item("mean_restart_turn", s.mean_restart_turn)?;
        d.set_item("mean_prb_priority", s.mean_prb_priority)?;
        d.set_item("turn0_t10_games", s.turn0_t10_games)?;
        d.set_item("turn0_t10_appeal_mean", s.turn0_t10_appeal_mean)?;
        d.set_item("turn0_t10_cons_mean", s.turn0_t10_cons_mean)?;
        // Arkos 2.2 Search-RGSC summary fields exposed directly inside `rgsc_stats()` too.
        d.set_item("search_rgsc_prob", ss.prob)?;
        d.set_item("search_rgsc_buf_len", ss.buf_len)?;
        d.set_item("search_rgsc_pushed", ss.pushed)?;
        d.set_item("search_rgsc_restarts", ss.restarts)?;
        d.set_item("search_rgsc_source_rejected", ss.source_rejected)?;
        Ok(d)
    }

    fn set_search_rgsc_prob(&mut self, prob: f32) -> PyResult<()> {
        if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
            return Err(PyValueError::new_err(format!(
                "search_rgsc_prob must be in [0.0, 1.0] (capped at 0.50), got {prob}"
            )));
        }
        self.inner.set_search_rgsc_prob(prob);
        Ok(())
    }

    #[pyo3(signature = (env, priority=1.0, source_tag="v8_macro_fast", target_turn=None))]
    fn push_search_rgsc_env(
        &mut self,
        env: &ParityEnv,
        priority: f32,
        source_tag: &str,
        target_turn: Option<u16>,
    ) -> PyResult<bool> {
        let gd = game_data();
        self.inner
            .push_search_rgsc_state(
                env.state.clone(),
                env.history.clone(),
                env.knowledge.clone(),
                priority,
                source_tag,
                target_turn,
                gd,
            )
            .map_err(map_ppo_err)
    }

    #[pyo3(signature = (seed, map_name, action_indices, priority=1.0, source_tag="v8_macro_fast", seat_maps=None, target_turn=None, use_py_rng=false, auto_advance_forced=false))]
    #[allow(clippy::too_many_arguments)]
    fn push_search_rgsc_replay(
        &mut self,
        seed: u64,
        map_name: &Bound<'_, PyAny>,
        action_indices: Vec<usize>,
        priority: f32,
        source_tag: &str,
        seat_maps: Option<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
        target_turn: Option<u16>,
        use_py_rng: bool,
        auto_advance_forced: bool,
    ) -> PyResult<bool> {
        let sm = if let Some((m0, m1)) = seat_maps {
            [parse_map_id_any(&m0)?, parse_map_id_any(&m1)?]
        } else {
            let m = parse_map_id_any(map_name)?;
            [m, m]
        };
        let gd = game_data();
        self.inner
            .push_search_rgsc_from_replay(
                seed,
                sm,
                &action_indices,
                priority,
                source_tag,
                target_turn,
                use_py_rng,
                auto_advance_forced,
                gd,
            )
            .map_err(map_ppo_err)
    }

    /// Batch-ingest Search-RGSC seed dicts (`deal_seed`, `map_id` [int|str], `actions`,
    /// optional `target_turn`, `priority`, `source_tag`, `seat_maps`, `use_py_rng`,
    /// `auto_advance_forced`). Fails closed immediately if any seed carries a `v7_turbo` tag!
    fn push_search_rgsc_seeds(&mut self, seeds: Vec<Bound<'_, PyDict>>) -> PyResult<usize> {
        let gd = game_data();
        let mut accepted = 0usize;
        for sd in seeds {
            let deal_seed: u64 = if let Some(v) = sd.get_item("deal_seed")? {
                v.extract()?
            } else if let Some(v) = sd.get_item("seed")? {
                v.extract()?
            } else {
                return Err(PyKeyError::new_err(
                    "search_rgsc seed dict requires 'deal_seed' (or 'seed')",
                ));
            };
            let sm = if let Some(sm_any) = sd.get_item("seat_maps")? {
                if !sm_any.is_none() {
                    let (m0, m1): (Bound<'_, PyAny>, Bound<'_, PyAny>) = sm_any.extract()?;
                    [parse_map_id_any(&m0)?, parse_map_id_any(&m1)?]
                } else {
                    let m_any = sd
                        .get_item("map_id")?
                        .or(sd.get_item("map_name")?)
                        .ok_or_else(|| PyKeyError::new_err("seed dict requires 'map_id'"))?;
                    let m = parse_map_id_any(&m_any)?;
                    [m, m]
                }
            } else {
                let m_any = sd
                    .get_item("map_id")?
                    .or(sd.get_item("map_name")?)
                    .ok_or_else(|| PyKeyError::new_err("seed dict requires 'map_id'"))?;
                let m = parse_map_id_any(&m_any)?;
                [m, m]
            };
            let actions: Vec<usize> = sd
                .get_item("actions")?
                .ok_or_else(|| PyKeyError::new_err("seed dict requires 'actions'"))?
                .extract()?;
            let priority: f32 = match sd.get_item("priority")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 1.0,
            };
            let source_tag: String = match sd.get_item("source_tag")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => "v8_macro_fast".to_string(),
            };
            let target_turn: Option<u16> = match sd.get_item("target_turn")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            };
            let use_py_rng: bool = match sd.get_item("use_py_rng")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => false,
            };
            let auto_advance_forced: bool = match sd.get_item("auto_advance_forced")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => false,
            };
            let ok = self
                .inner
                .push_search_rgsc_from_replay(
                    deal_seed,
                    sm,
                    &actions,
                    priority,
                    &source_tag,
                    target_turn,
                    use_py_rng,
                    auto_advance_forced,
                    gd,
                )
                .map_err(map_ppo_err)?;
            if ok {
                accepted += 1;
            }
        }
        Ok(accepted)
    }

    fn search_rgsc_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let ss = self.inner.search_rgsc_stats();
        let d = PyDict::new(py);
        d.set_item("prob", ss.prob)?;
        d.set_item("min_turn", ss.min_turn)?;
        d.set_item("max_turn", ss.max_turn)?;
        d.set_item("max_buf", ss.max_buf)?;
        d.set_item("buf_len", ss.buf_len)?;
        d.set_item("pushed", ss.pushed)?;
        d.set_item("popped", ss.popped)?;
        d.set_item("restarts", ss.restarts)?;
        d.set_item("turn0_resets", ss.turn0_resets)?;
        d.set_item("source_rejected", ss.source_rejected)?;
        d.set_item("map_counts", ss.map_counts.to_vec())?;
        Ok(d)
    }

    #[pyo3(signature = (pack_len=None))]
    fn encode_initial_v21<'py>(
        &self,
        py: Python<'py>,
        pack_len: Option<usize>,
    ) -> PyResult<V21StepRet<'py>> {
        let gd = game_data();
        let out = py
            .detach(|| self.inner.encode_initial_v21(pack_len, gd))
            .map_err(map_ppo_err)?;
        let l_dict = crate::v21_bindings::v21_batch_to_pydict(py, out.learner_batch, true)?;
        let opp_list = opp_encoded_groups_to_pylist(py, out.opp_groups)?;
        let (n_l, m_l, pack_l, n_o, m_o, pack_o, meta_dict) = initial_meta_to_tuple(py, out.meta)?;
        meta_dict.set_item("n_l", n_l)?;
        meta_dict.set_item("m_l", m_l)?;
        meta_dict.set_item("pack_l", pack_l)?;
        meta_dict.set_item("n_o", n_o)?;
        meta_dict.set_item("m_o", m_o)?;
        meta_dict.set_item("pack_o", pack_o)?;
        Ok((l_dict, opp_list, meta_dict))
    }

    #[pyo3(signature = (learner_actions, opp_actions=None, pack_len=None))]
    fn step_and_encode_v21<'py>(
        &mut self,
        py: Python<'py>,
        learner_actions: PyReadonlyArray1<'py, i32>,
        opp_actions: Option<PyReadonlyArray1<'py, i32>>,
        pack_len: Option<usize>,
    ) -> PyResult<V21StepRet<'py>> {
        let l_acts = learner_actions.as_slice()?.to_vec();
        let o_acts = match opp_actions {
            Some(a) => a.as_slice()?.to_vec(),
            None => Vec::new(),
        };
        let gd = game_data();
        let out = py
            .detach(|| self.inner.step_and_encode_v21(&l_acts, &o_acts, pack_len, gd))
            .map_err(map_ppo_err)?;
        let l_dict = crate::v21_bindings::v21_batch_to_pydict(py, out.learner_batch, true)?;
        let opp_list = opp_encoded_groups_to_pylist(py, out.opp_groups)?;
        let (n_l, m_l, pack_l, n_o, m_o, pack_o, meta_dict) = step_meta_to_tuple(py, out.meta)?;
        meta_dict.set_item("n_l", n_l)?;
        meta_dict.set_item("m_l", m_l)?;
        meta_dict.set_item("pack_l", pack_l)?;
        meta_dict.set_item("n_o", n_o)?;
        meta_dict.set_item("m_o", m_o)?;
        meta_dict.set_item("pack_o", pack_o)?;
        Ok((l_dict, opp_list, meta_dict))
    }

    #[pyo3(signature = (pack_len=None))]
    fn encode_all_for_bootstrap_v21<'py>(
        &self,
        py: Python<'py>,
        pack_len: Option<usize>,
    ) -> PyResult<V21BootRet<'py>> {
        let gd = game_data();
        let (batch, meta) = py
            .detach(|| self.inner.encode_all_for_bootstrap_v21(pack_len, gd))
            .map_err(map_ppo_err)?;
        let state_dict = crate::v21_bindings::v21_batch_to_pydict(py, batch, false)?;
        let (n_envs, pk, meta_dict) = bootstrap_meta_to_tuple(py, meta)?;
        meta_dict.set_item("n_envs", n_envs)?;
        meta_dict.set_item("pack_len", pk)?;
        Ok((state_dict, meta_dict))
    }

    fn slot_snapshot_json(&self, slot_idx: usize) -> PyResult<String> {
        let gd = game_data();
        self.inner
            .slot_snapshot_json(slot_idx, gd)
            .map_err(map_ppo_err)
    }

    fn slot_is_rgsc_restart(&self, slot_idx: usize) -> PyResult<bool> {
        self.inner
            .slot_is_rgsc_restart(slot_idx)
            .map_err(map_ppo_err)
    }
}
