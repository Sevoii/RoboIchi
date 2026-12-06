// SPDX-License-Identifier: Apache-2.0
//! Python bindings. Actions are duck-typed (any object with `action_type` (int-convertible), `tile`,
//! `consume_tiles`), so RiichiEnv's own `Action` objects are accepted without sharing pyclasses across modules.

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};
use riichienv_core::action::{Action, ActionType};
use serde_json::Value;

use crate::codec;
use crate::events::{self, EventEncoder, EventTable};

fn action_type_from_int(v: i32) -> PyResult<ActionType> {
    Ok(match v {
        0 => ActionType::Discard,
        1 => ActionType::Chi,
        2 => ActionType::Pon,
        3 => ActionType::Daiminkan,
        4 => ActionType::Ron,
        5 => ActionType::Riichi,
        6 => ActionType::Tsumo,
        7 => ActionType::Pass,
        8 => ActionType::Ankan,
        9 => ActionType::Kakan,
        10 => ActionType::KyushuKyuhai,
        11 => ActionType::Kita,
        _ => return Err(PyValueError::new_err(format!("unknown action type {v}"))),
    })
}

fn extract_action(o: &Bound<'_, PyAny>) -> PyResult<Action> {
    let ty: i32 = o.getattr("action_type")?.call_method0("__int__")?.extract()?;
    let tile: Option<u8> = o.getattr("tile")?.extract()?;
    let consume: Vec<u8> = o.getattr("consume_tiles")?.extract()?;
    Ok(Action::new(action_type_from_int(ty)?, tile, consume, None))
}

fn extract_actions(o: &Bound<'_, PyAny>) -> PyResult<Vec<Action>> {
    o.try_iter()?.map(|it| extract_action(&it?)).collect()
}

/// Python -> serde_json::Value (dict / list / str / int / float / bool / None).
fn py_to_value(o: &Bound<'_, PyAny>) -> PyResult<Value> {
    if o.is_none() {
        Ok(Value::Null)
    } else if o.is_instance_of::<PyBool>() {
        Ok(Value::Bool(o.extract()?))
    } else if o.is_instance_of::<PyInt>() {
        match o.extract::<i64>() {
            Ok(i) => Ok(Value::from(i)),
            Err(_) => Ok(Value::from(o.extract::<u64>()?)),
        }
    } else if o.is_instance_of::<PyFloat>() {
        Ok(serde_json::Number::from_f64(o.extract()?).map(Value::Number).unwrap_or(Value::Null))
    } else if o.is_instance_of::<PyString>() {
        Ok(Value::String(o.extract()?))
    } else if let Ok(d) = o.cast::<PyDict>() {
        let mut m = serde_json::Map::new();
        for (k, v) in d.iter() {
            m.insert(k.extract::<String>()?, py_to_value(&v)?);
        }
        Ok(Value::Object(m))
    } else if o.is_instance_of::<PyList>() || o.is_instance_of::<pyo3::types::PyTuple>() {
        Ok(Value::Array(o.try_iter()?.map(|x| py_to_value(&x?)).collect::<PyResult<_>>()?))
    } else {
        Err(PyTypeError::new_err(format!("cannot convert {} to JSON", o.get_type().name()?)))
    }
}

/// Tile136 -> Tile37 (red fives 16/52/88 -> 34/35/36).
#[pyfunction]
fn tile136_to_37(t: u8) -> PyResult<u8> {
    if t > 135 {
        return Err(PyValueError::new_err("tile136 out of range"));
    }
    Ok(codec::tile136_to_37(t))
}

/// Tile37 -> canonical Tile136 (None for 255 / out of range).
#[pyfunction]
fn tile37_to_136(t: u8) -> Option<u8> {
    codec::tile37_to_136(t)
}

/// `(idx, kan_tile | None)` of a RiichiEnv action, or None if it has no Mortal-46 index (kita).
#[pyfunction]
fn action_key(action: &Bound<'_, PyAny>) -> PyResult<Option<(u8, Option<u8>)>> {
    Ok(codec::action_key(&extract_action(action)?).map(|k| (k.idx, k.kan_tile)))
}

/// `[action_key(a) for a in legal_actions]`.
#[pyfunction]
fn legal_keys(actions: &Bound<'_, PyAny>) -> PyResult<Vec<Option<(u8, Option<u8>)>>> {
    Ok(extract_actions(actions)?.iter().map(|a| codec::action_key(a).map(|k| (k.idx, k.kan_tile))).collect())
}

/// u64 legal mask (bit i = Mortal-46 index i legal) of a list of RiichiEnv legal actions.
#[pyfunction]
fn legal_mask(actions: &Bound<'_, PyAny>) -> PyResult<u64> {
    Ok(codec::legal_mask(&extract_actions(actions)?))
}

/// u64 kan-select mask (bits 0-33 = kannable de-red tile types).
#[pyfunction]
fn kan_select_mask(actions: &Bound<'_, PyAny>) -> PyResult<u64> {
    Ok(codec::kan_select_mask(&extract_actions(actions)?))
}

/// Pick the legal action (an element of `actions`) for Mortal-46 `idx` (and `kan_tile` for idx 42).
/// Returns None if no legal action matches. See `codec::resolve` for the red-five tie-break.
#[pyfunction]
#[pyo3(signature = (actions, idx, kan_tile=None, drawn=None))]
fn resolve_action<'py>(
    actions: &Bound<'py, PyAny>,
    idx: u8,
    kan_tile: Option<u8>,
    drawn: Option<u8>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let items: Vec<Bound<'py, PyAny>> = actions.try_iter()?.collect::<PyResult<_>>()?;
    let acts: Vec<Action> = items.iter().map(extract_action).collect::<PyResult<_>>()?;
    Ok(codec::resolve(&acts, idx, kan_tile, drawn)
        .and_then(|a| acts.iter().position(|x| std::ptr::eq(x, a)))
        .map(|i| items[i].clone()))
}

fn table_to_dict<'py>(py: Python<'py>, t: &EventTable) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let ev = &t.events;
    let n = ev.len();
    d.set_item("ev_type", PyArray1::from_iter(py, ev.iter().map(|r| r.ty)))?;
    d.set_item("ev_actor", PyArray1::from_iter(py, ev.iter().map(|r| r.actor)))?;
    d.set_item("ev_target", PyArray1::from_iter(py, ev.iter().map(|r| r.target)))?;
    d.set_item("ev_pai", PyArray1::from_iter(py, ev.iter().map(|r| r.pai)))?;
    d.set_item("ev_flags", PyArray1::from_iter(py, ev.iter().map(|r| r.flags)))?;
    d.set_item(
        "ev_consumed",
        PyArray1::from_iter(py, ev.iter().flat_map(|r| r.consumed)).reshape([n, 4])?,
    )?;
    let k = &t.kyoku;
    let nk = k.len();
    d.set_item("ky_game", PyArray1::from_iter(py, k.iter().map(|_| 0u32)))?;
    d.set_item("ky_event_row", PyArray1::from_iter(py, k.iter().map(|r| r.event_row)))?;
    d.set_item("ky_bakaze", PyArray1::from_iter(py, k.iter().map(|r| r.bakaze)))?;
    d.set_item("ky_kyoku", PyArray1::from_iter(py, k.iter().map(|r| r.kyoku)))?;
    d.set_item("ky_honba", PyArray1::from_iter(py, k.iter().map(|r| r.honba)))?;
    d.set_item("ky_kyotaku", PyArray1::from_iter(py, k.iter().map(|r| r.kyotaku)))?;
    d.set_item("ky_oya", PyArray1::from_iter(py, k.iter().map(|r| r.oya)))?;
    d.set_item("ky_dora_marker", PyArray1::from_iter(py, k.iter().map(|r| r.dora_marker)))?;
    d.set_item("ky_scores", PyArray1::from_iter(py, k.iter().flat_map(|r| r.scores)).reshape([nk, 4])?)?;
    d.set_item(
        "ky_tehais",
        PyArray1::from_iter(py, k.iter().flat_map(|r| r.tehais.into_iter().flatten())).reshape([nk, 4, 13])?,
    )?;
    let o = &t.outcome;
    let no = o.len();
    d.set_item("oc_game", PyArray1::from_iter(py, o.iter().map(|_| 0u32)))?;
    d.set_item("oc_event_row", PyArray1::from_iter(py, o.iter().map(|r| r.event_row)))?;
    d.set_item("oc_kind", PyArray1::from_iter(py, o.iter().map(|r| r.kind)))?;
    d.set_item("oc_actor", PyArray1::from_iter(py, o.iter().map(|r| r.actor)))?;
    d.set_item("oc_target", PyArray1::from_iter(py, o.iter().map(|r| r.target)))?;
    d.set_item("oc_deltas", PyArray1::from_iter(py, o.iter().flat_map(|r| r.deltas)).reshape([no, 4])?)?;
    d.set_item("oc_ura_markers", PyArray1::from_iter(py, o.iter().flat_map(|r| r.ura)).reshape([no, 5])?)?;
    Ok(d)
}

/// Encode a list of mjai events (dicts or JSON strings) of one game (or of one seat's view of it) into the
/// shard row tables (`ev_*`, `ky_*`, `oc_*` arrays, same names/dtypes/shapes as the shards; game index 0,
/// event rows are positions in `events`). `perspective=None` is omniscient; `perspective=seat` masks
/// other seats' `tsumo` tiles and `start_kyoku` hands.
#[pyfunction]
#[pyo3(signature = (events, perspective=None))]
fn encode_events<'py>(
    py: Python<'py>,
    events: &Bound<'py, PyAny>,
    perspective: Option<u8>,
) -> PyResult<Bound<'py, PyDict>> {
    if perspective.is_some_and(|s| s > 3) {
        return Err(PyValueError::new_err("perspective must be 0-3 or None"));
    }
    let mut enc = EventEncoder::new(perspective);
    for (i, e) in events.try_iter()?.enumerate() {
        let e = e?;
        let res = if let Ok(s) = e.cast::<PyString>() {
            enc.push_str(&s.to_cow()?)
        } else {
            enc.push(&py_to_value(&e)?)
        };
        res.map_err(|err| PyValueError::new_err(format!("event {i}: {err}")))?;
    }
    table_to_dict(py, &enc.table)
}

#[pymodule]
fn riichienv_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tile136_to_37, m)?)?;
    m.add_function(wrap_pyfunction!(tile37_to_136, m)?)?;
    m.add_function(wrap_pyfunction!(action_key, m)?)?;
    m.add_function(wrap_pyfunction!(legal_keys, m)?)?;
    m.add_function(wrap_pyfunction!(legal_mask, m)?)?;
    m.add_function(wrap_pyfunction!(kan_select_mask, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_action, m)?)?;
    m.add_function(wrap_pyfunction!(encode_events, m)?)?;
    m.add("ACTION_COUNT", codec::ACTION_COUNT)?;
    m.add("TILE_NONE", codec::TILE_NONE)?;
    crate::pybind_vecenv::register(m)?;
    let _ = events::EV_START_GAME; // (module re-exports constants only in Rust)
    Ok(())
}
