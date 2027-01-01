//! PyO3 bindings for Arkos 2.2 Universal native `enc_v21` (`V21U`, `max_seats=4`) 3-slab +
//! segregated `priv_slab` export and `pub_history_v2` (`130d` symmetric public history).
//!
//! Strictly isolated in its own module so `v17`/`v18` paths stay 100% bit-identical.

use crate::ParityEnv;
use arknova_core::data::game_data;
use arknova_core::engine;
use arknova_encode::public_history::{encode_pub_history_v2 as encode_ph2_rs, PUB_HISTORY_V2_DIM};
use arknova_encode::v21::{
    encode_batch_v21_slabs, encode_batch_v21_slabs_as_seats, fp16_state_stride, int_i16_stride,
    int_u8_stride, EncodedBatchV21Slabs, ACTION_SLOTS_COUNT, ACTION_SLOTS_SEATS,
    ACTION_SLOTS_V21_DIM, ACTION_SLOT_FEAT_DIM, FP16_STATE_HEADER, INT_I16_HEADER,
    INT_MAP_DYN_BYTES, MAP_DYN_V21, OPT_I16_STRIDE, OPT_NUMBERS_V21, OPT_U8_STRIDE,
    PACKED_SLOT_KIND_PAD_4P, PRIV_FP16_STRIDE, SCALARS_V18_DIM, SCALARS_V21_DELTA_DIM,
    SCALARS_V21_DIM, SET_EXTRA_V21, U4P_EXTRA_DIM, V21U_MAX_SEATS, V21_VERSION,
};
use arknova_encode::vocab as EV;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Return exact dimension & slab-layout dictionary for Arkos 2.2 Universal `enc_v21` (`V21U`).
#[pyfunction]
fn v21_dims<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("encoder_version", V21_VERSION)?;
    d.set_item("scalars_v18", SCALARS_V18_DIM)?;
    d.set_item("scalars_v21_delta", SCALARS_V21_DELTA_DIM)?;
    d.set_item("scalars_v21", SCALARS_V21_DIM)?;
    d.set_item("action_slots_seats", ACTION_SLOTS_SEATS)?;
    d.set_item("action_slots_count", ACTION_SLOTS_COUNT)?;
    d.set_item("action_slot_feat", ACTION_SLOT_FEAT_DIM)?;
    d.set_item("action_slots_v21", ACTION_SLOTS_V21_DIM)?;
    d.set_item("pub_history_v2", PUB_HISTORY_V2_DIM)?;
    d.set_item("u4p_extra", U4P_EXTRA_DIM)?;
    d.set_item("fp16_state_header", FP16_STATE_HEADER)?;
    d.set_item("set_extra_v21", SET_EXTRA_V21)?;
    d.set_item("map_dyn_v21", MAP_DYN_V21)?;
    d.set_item("int_map_dyn_bytes", INT_MAP_DYN_BYTES)?;
    d.set_item("int_i16_header", INT_I16_HEADER)?;
    d.set_item("opt_numbers_v21", OPT_NUMBERS_V21)?;
    d.set_item("opt_i16_stride", OPT_I16_STRIDE)?;
    d.set_item("opt_u8_stride", OPT_U8_STRIDE)?;
    d.set_item("n_cells", EV::N_CELLS)?;
    d.set_item("n_set_slots_4p", EV::N_SET_SLOTS_4P)?;
    d.set_item("max_seats", V21U_MAX_SEATS)?;
    d.set_item("max_option_cells", EV::MAX_OPTION_CELLS)?;
    d.set_item("priv_slots", EV::PRIV_SLOTS)?;
    d.set_item("priv_scalars", EV::PRIV_SCALARS)?;
    d.set_item("priv_fp16_stride", PRIV_FP16_STRIDE)?;
    d.set_item("pad_slot_kind", PACKED_SLOT_KIND_PAD_4P)?;
    Ok(d)
}

#[pyfunction]
fn pub_history_v2_dim() -> usize {
    PUB_HISTORY_V2_DIM
}

/// Encode the strictly public `130d` symmetric `pub_history_v2` vector for a `ParityEnv`.
#[pyfunction]
#[pyo3(signature = (env, actor=None))]
fn encode_pub_history_v2<'py>(
    py: Python<'py>,
    env: PyRef<'py, ParityEnv>,
    actor: Option<u8>,
) -> Bound<'py, PyArray1<f32>> {
    let act = actor.unwrap_or_else(|| engine::to_move(&env.state));
    let mut out = [0.0f32; PUB_HISTORY_V2_DIM];
    encode_ph2_rs(&env.history, act, &env.state, &mut out);
    PyArray1::from_slice(py, &out)
}

/// Batched `enc_v21` (`V21U`, `max_seats=4`) 3-slab (+ segregated `priv_slab`) encoder for `ParityEnv` lists.
///
/// Returns a dict with:
/// - `"batch_size"`, `"pack_len"`, `"total_options"`, `"privileged"`, `"encoder_version": 21`
/// - `"fp16_slab"`: `float16[B, 1452 + 24 * pack_len]` (zero-copy IEEE-754 view)
/// - `"int_slab"`: `{"u8_slab": uint8[B, 5336 + pack_len], "i16_slab": int16[B, 6 + pack_len]}`
/// - `"opt_slab"`: `{"fp16": float16[M, 42], "i16_slab": int16[M, 13], "u8_slab": uint8[M, 6],
///                    "counts": int32[B], "owner": int32[M]}` (or `None` if `!include_options` or `as_seats` is set)
/// - `"priv_slab"`: `{"priv_sets": int16[B, 38], "priv_fp16_slab": float16[B, 59]}` (or `None` if `!privileged`;
///                    verbatim on 2P rows and deterministically zeroed on 3P/4P rows per RT-84!)
#[pyfunction]
#[pyo3(signature = (envs, privileged=true, pack_len=None, include_options=true, as_seats=None))]
fn encode_v21_batch_slabs<'py>(
    py: Python<'py>,
    envs: Vec<PyRef<'py, ParityEnv>>,
    privileged: bool,
    pack_len: Option<usize>,
    include_options: bool,
    as_seats: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let gd = game_data();
    if let Some(seats) = as_seats {
        if seats.len() != envs.len() {
            return Err(PyValueError::new_err(format!(
                "as_seats length {} != envs length {}",
                seats.len(),
                envs.len()
            )));
        }
        for (i, (e, &s)) in envs.iter().zip(seats.iter()).enumerate() {
            if s >= e.state.n_players() {
                return Err(PyValueError::new_err(format!(
                    "as_seats[{i}]={s} out of range for n_players={}",
                    e.state.n_players()
                )));
            }
        }
        let items: Vec<_> = envs
            .iter()
            .zip(seats.iter())
            .map(|(e, &s)| (&e.state, Some(&e.history), s))
            .collect();
        let batch = encode_batch_v21_slabs_as_seats(&items, privileged, pack_len, gd);
        return v21_batch_to_pydict(py, batch, false);
    }

    let opt_vecs: Vec<_> = if include_options {
        envs.iter()
            .map(|e| engine::legal_options(&e.state, gd))
            .collect()
    } else {
        vec![Vec::new(); envs.len()]
    };
    let items: Vec<_> = envs
        .iter()
        .zip(opt_vecs.iter())
        .map(|(e, o)| (&e.state, Some(&e.history), o.as_slice()))
        .collect();

    let batch = encode_batch_v21_slabs(&items, privileged, pack_len, gd);
    v21_batch_to_pydict(py, batch, include_options)
}

/// Convert a Rust `EncodedBatchV21Slabs` into a zero-copy native `float16` Python 3-slab + segregated `priv_slab` dict.
pub(crate) fn v21_batch_to_pydict<'py>(
    py: Python<'py>,
    batch: EncodedBatchV21Slabs,
    include_options: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let b = batch.batch_size;
    let pk = batch.pack_len;
    let m = batch.total_options;

    let d = PyDict::new(py);
    d.set_item("encoder_version", V21_VERSION)?;
    d.set_item("batch_size", b)?;
    d.set_item("pack_len", pk)?;
    d.set_item("total_options", m)?;
    d.set_item("privileged", batch.privileged)?;

    // Slab 1: Public fp16 (zero-copy NumPy float16 view of raw IEEE-754 u16 bits)
    let fp16_u16 = PyArray1::from_vec(py, batch.fp16_slab).reshape([b, fp16_state_stride(pk)])?;
    let fp16_arr = fp16_u16.as_any().call_method1("view", ("float16",))?;
    d.set_item("fp16_slab", fp16_arr)?;

    // Slab 2: Public int slabs
    let int_d = PyDict::new(py);
    int_d.set_item(
        "u8_slab",
        PyArray1::from_vec(py, batch.int_u8_slab).reshape([b, int_u8_stride(pk)])?,
    )?;
    int_d.set_item(
        "i16_slab",
        PyArray1::from_vec(py, batch.int_i16_slab).reshape([b, int_i16_stride(pk)])?,
    )?;
    d.set_item("int_slab", int_d)?;

    // Slab 3: Public option slabs
    if include_options {
        let opt_d = PyDict::new(py);
        let opt_fp16_u16 = PyArray1::from_vec(py, batch.opt_fp16).reshape([m, OPT_NUMBERS_V21])?;
        opt_d.set_item(
            "fp16",
            opt_fp16_u16.as_any().call_method1("view", ("float16",))?,
        )?;
        opt_d.set_item(
            "i16_slab",
            PyArray1::from_vec(py, batch.opt_i16_slab).reshape([m, OPT_I16_STRIDE])?,
        )?;
        opt_d.set_item(
            "u8_slab",
            PyArray1::from_vec(py, batch.opt_u8_slab).reshape([m, OPT_U8_STRIDE])?,
        )?;
        opt_d.set_item("counts", PyArray1::from_vec(py, batch.opt_counts))?;
        opt_d.set_item("owner", PyArray1::from_vec(py, batch.opt_owner))?;
        d.set_item("opt_slab", opt_d)?;
    } else {
        d.set_item("opt_slab", py.None())?;
    }

    // Segregated Slab 4: Privileged critic ONLY (strictly None when !privileged!)
    if batch.privileged {
        let priv_d = PyDict::new(py);
        priv_d.set_item(
            "priv_sets",
            PyArray1::from_vec(py, batch.priv_sets).reshape([b, EV::PRIV_SLOTS])?,
        )?;
        let priv_fp16_u16 =
            PyArray1::from_vec(py, batch.priv_fp16_slab).reshape([b, PRIV_FP16_STRIDE])?;
        priv_d.set_item(
            "priv_fp16_slab",
            priv_fp16_u16.as_any().call_method1("view", ("float16",))?,
        )?;
        d.set_item("priv_slab", priv_d)?;
    } else {
        d.set_item("priv_slab", py.None())?;
    }

    Ok(d)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(v21_dims, m)?)?;
    m.add_function(wrap_pyfunction!(pub_history_v2_dim, m)?)?;
    m.add_function(wrap_pyfunction!(encode_pub_history_v2, m)?)?;
    m.add_function(wrap_pyfunction!(encode_v21_batch_slabs, m)?)?;
    Ok(())
}
