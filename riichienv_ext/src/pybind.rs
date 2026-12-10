// SPDX-License-Identifier: Apache-2.0
//! Python bindings. Actions are duck-typed (any object with `action_type` (int-convertible), `tile`,
//! `consume_tiles`), so RiichiEnv's own `Action` objects are accepted without sharing pyclasses across modules.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};
use riichienv_core::action::{Action, ActionType};
use serde_json::Value;

use crate::codec;
use crate::events::{self, EventEncoder, EventRow, EventTable, KyokuRow, OutcomeRow};
use crate::shanten;
use crate::tokenizer::{self, ActionIn, Aux, Config, Format, Tokenizer as CoreTokenizer, View, NONE, NUM_F};
use crate::tokseq::{self, DecRow, GameTables, OutOpts, Output};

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


// ---------------------------------------------------------------------------------------------------------
// tokenizer bindings
// ---------------------------------------------------------------------------------------------------------

fn tok_err(e: tokenizer::TokError) -> PyErr {
    PyValueError::new_err(e.0)
}

/// `np.ascontiguousarray(obj, dtype).ravel()` as a readonly 1-D array.
fn flat<'py, T: numpy::Element>(py: Python<'py>, obj: &Bound<'py, PyAny>, dtype: &str) -> PyResult<PyReadonlyArray1<'py, T>> {
    let np = py.import("numpy")?;
    let a = np.call_method1("ascontiguousarray", (obj, dtype))?.call_method0("ravel")?;
    a.extract::<PyReadonlyArray1<'py, T>>().map_err(PyErr::from)
}

fn item<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(key)?.ok_or_else(|| PyValueError::new_err(format!("missing key {key:?}")))
}

struct Tables {
    events: Vec<EventRow>,
    kyoku: Vec<KyokuRow>,
    outcome: Vec<OutcomeRow>,
    decs: Vec<DecRow>,
}

/// Read a game from either `bot.shard_dataset.Shard.game()` (nested dict) or the flat `ev_*/ky_*/oc_*[/dec_*]`
/// layout of `encode_events` / a shard slice.
fn read_tables<'py>(py: Python<'py>, game: &Bound<'py, PyDict>) -> PyResult<Tables> {
    let nested = game.contains("events")?;
    let (ev, ky, oc, dc): (Bound<'py, PyDict>, Bound<'py, PyDict>, Bound<'py, PyDict>, Option<Bound<'py, PyDict>>) = if nested {
        (
            item(game, "events")?.cast_into::<PyDict>()?,
            item(game, "kyoku")?.cast_into::<PyDict>()?,
            item(game, "outcome")?.cast_into::<PyDict>()?,
            match game.get_item("decisions")? {
                Some(d) if !d.is_none() => Some(d.cast_into::<PyDict>()?),
                _ => None,
            },
        )
    } else {
        (game.clone(), game.clone(), game.clone(), if game.contains("dec_action")? { Some(game.clone()) } else { None })
    };
    let k = |nested_key: &'static str, flat_key: &'static str, nested: bool| if nested { nested_key } else { flat_key };
    let g = |d: &Bound<'py, PyDict>, n: &'static str, f: &'static str| -> PyResult<Bound<'py, PyAny>> { item(d, k(n, f, nested)) };
    let ty = flat::<u8>(py, &g(&ev, "type", "ev_type")?, "uint8")?;
    let actor = flat::<u8>(py, &g(&ev, "actor", "ev_actor")?, "uint8")?;
    let target = flat::<u8>(py, &g(&ev, "target", "ev_target")?, "uint8")?;
    let pai = flat::<u8>(py, &g(&ev, "pai", "ev_pai")?, "uint8")?;
    let flags = flat::<u8>(py, &g(&ev, "flags", "ev_flags")?, "uint8")?;
    let cons = flat::<u8>(py, &g(&ev, "consumed", "ev_consumed")?, "uint8")?;
    let (ty, actor, target, pai, flags, cons) =
        (ty.as_slice()?, actor.as_slice()?, target.as_slice()?, pai.as_slice()?, flags.as_slice()?, cons.as_slice()?);
    let n = ty.len();
    if [actor.len(), target.len(), pai.len(), flags.len()].iter().any(|&l| l != n) || cons.len() != 4 * n {
        return Err(PyValueError::new_err("inconsistent event array lengths"));
    }
    let events: Vec<EventRow> = (0..n)
        .map(|i| EventRow {
            ty: ty[i],
            actor: actor[i],
            target: target[i],
            pai: pai[i],
            flags: flags[i],
            consumed: [cons[4 * i], cons[4 * i + 1], cons[4 * i + 2], cons[4 * i + 3]],
        })
        .collect();
    // kyoku
    let krow = flat::<i64>(py, &g(&ky, "event_row", "ky_event_row")?, "int64")?;
    let kb = flat::<u8>(py, &g(&ky, "bakaze", "ky_bakaze")?, "uint8")?;
    let kk = flat::<u8>(py, &g(&ky, "kyoku", "ky_kyoku")?, "uint8")?;
    let kh = flat::<u8>(py, &g(&ky, "honba", "ky_honba")?, "uint8")?;
    let kt = flat::<u8>(py, &g(&ky, "kyotaku", "ky_kyotaku")?, "uint8")?;
    let ko = flat::<u8>(py, &g(&ky, "oya", "ky_oya")?, "uint8")?;
    let kd = flat::<u8>(py, &g(&ky, "dora_marker", "ky_dora_marker")?, "uint8")?;
    let ks = flat::<i32>(py, &g(&ky, "scores", "ky_scores")?, "int32")?;
    let kth = flat::<u8>(py, &g(&ky, "tehais", "ky_tehais")?, "uint8")?;
    let (krow, kb, kk, kh, kt, ko, kd, ks, kth) =
        (krow.as_slice()?, kb.as_slice()?, kk.as_slice()?, kh.as_slice()?, kt.as_slice()?, ko.as_slice()?, kd.as_slice()?, ks.as_slice()?, kth.as_slice()?);
    let nk = krow.len();
    if ks.len() != 4 * nk || kth.len() != 52 * nk {
        return Err(PyValueError::new_err("inconsistent kyoku array lengths"));
    }
    let kyoku: Vec<KyokuRow> = (0..nk)
        .map(|i| {
            let mut tehais = [[NONE; 13]; 4];
            for s in 0..4 {
                tehais[s].copy_from_slice(&kth[i * 52 + s * 13..i * 52 + (s + 1) * 13]);
            }
            KyokuRow {
                event_row: krow[i] as u32,
                bakaze: kb[i],
                kyoku: kk[i],
                honba: kh[i],
                kyotaku: kt[i],
                oya: ko[i],
                dora_marker: kd[i],
                scores: [ks[4 * i], ks[4 * i + 1], ks[4 * i + 2], ks[4 * i + 3]],
                tehais,
            }
        })
        .collect();
    // outcome
    let orow = flat::<i64>(py, &g(&oc, "event_row", "oc_event_row")?, "int64")?;
    let okind = flat::<u8>(py, &g(&oc, "kind", "oc_kind")?, "uint8")?;
    let oact = flat::<u8>(py, &g(&oc, "actor", "oc_actor")?, "uint8")?;
    let otgt = flat::<u8>(py, &g(&oc, "target", "oc_target")?, "uint8")?;
    let od = flat::<i32>(py, &g(&oc, "deltas", "oc_deltas")?, "int32")?;
    let ou = flat::<u8>(py, &g(&oc, "ura_markers", "oc_ura_markers")?, "uint8")?;
    let (orow, okind, oact, otgt, od, ou) =
        (orow.as_slice()?, okind.as_slice()?, oact.as_slice()?, otgt.as_slice()?, od.as_slice()?, ou.as_slice()?);
    let no = orow.len();
    if od.len() != 4 * no || ou.len() != 5 * no {
        return Err(PyValueError::new_err("inconsistent outcome array lengths"));
    }
    let outcome: Vec<OutcomeRow> = (0..no)
        .map(|i| OutcomeRow {
            event_row: orow[i] as u32,
            kind: okind[i],
            actor: oact[i],
            target: otgt[i],
            deltas: [od[4 * i], od[4 * i + 1], od[4 * i + 2], od[4 * i + 3]],
            ura: [ou[5 * i], ou[5 * i + 1], ou[5 * i + 2], ou[5 * i + 3], ou[5 * i + 4]],
        })
        .collect();
    // decisions (optional)
    let mut decs = vec![];
    if let Some(dc) = dc {
        let dg = |n: &'static str, f: &'static str| item(&dc, k(n, f, nested));
        let dr = flat::<i64>(py, &dg("event_row", "dec_event_row")?, "int64")?;
        let dp = flat::<u8>(py, &dg("player", "dec_player")?, "uint8")?;
        let da = flat::<u8>(py, &dg("action", "dec_action")?, "uint8")?;
        let dm = flat::<u64>(py, &dg("mask", "dec_mask")?, "uint64")?;
        let dk = flat::<u8>(py, &dg("kan_select", "dec_kan_select")?, "uint8")?;
        let (dr, dp, da, dm, dk) = (dr.as_slice()?, dp.as_slice()?, da.as_slice()?, dm.as_slice()?, dk.as_slice()?);
        for i in 0..dr.len() {
            decs.push(DecRow { event_row: dr[i] as u32, player: dp[i], action: da[i], mask: dm[i], kan_select: dk[i] != 0 });
        }
    }
    Ok(Tables { events, kyoku, outcome, decs })
}

fn f16_array<'py>(py: Python<'py>, bits: Vec<u16>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    let a = PyArray1::from_vec(py, bits).reshape(shape.to_vec())?;
    a.call_method1("view", ("float16",))
}

pub(crate) fn output_to_dict<'py>(py: Python<'py>, o: Output, aux: bool) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let l = o.len;
    d.set_item("kind", PyArray1::from_vec(py, o.kind))?;
    d.set_item("actor", PyArray1::from_vec(py, o.actor))?;
    d.set_item("target", PyArray1::from_vec(py, o.target))?;
    d.set_item("tile", PyArray1::from_vec(py, o.tile))?;
    d.set_item("tile2", PyArray1::from_vec(py, o.tile2))?;
    d.set_item("sub", PyArray1::from_vec(py, o.sub))?;
    d.set_item("round_idx", PyArray1::from_vec(py, o.round_idx))?;
    d.set_item("turn", PyArray1::from_vec(py, o.turn))?;
    d.set_item("flags", PyArray1::from_vec(py, o.flags))?;
    d.set_item("meld", PyArray1::from_vec(py, o.meld).reshape([l, 4])?)?;
    d.set_item("numeric", f16_array(py, o.numeric, &[l, NUM_F])?)?;
    d.set_item("hand", PyArray1::from_vec(py, o.hand).reshape([l, tokenizer::HAND_N])?)?;
    d.set_item("reveal", PyArray1::from_vec(py, o.reveal).reshape([l, tokenizer::HAND_N])?)?;
    if let Some(h4) = o.hands4 {
        d.set_item("hands4", PyArray1::from_vec(py, h4).reshape([l, 4, tokenizer::HAND_N])?)?;
    }
    let nd = o.dec_pos.len();
    d.set_item("dec_pos", PyArray1::from_vec(py, o.dec_pos))?;
    d.set_item("dec_target", PyArray1::from_vec(py, o.dec_target))?;
    d.set_item("dec_mask", PyArray1::from_vec(py, o.dec_mask))?;
    d.set_item("dec_kan_select", PyArray1::from_vec(py, o.dec_kan_select))?;
    d.set_item("dec_class", PyArray1::from_vec(py, o.dec_class))?;
    d.set_item("dec_weight", f16_array(py, o.dec_weight, &[nd])?)?;
    if aux {
        d.set_item("aux_opp_tenpai", PyArray1::from_vec(py, o.aux_opp_tenpai).reshape([nd, 3])?)?;
        d.set_item("aux_waits", PyArray1::from_vec(py, o.aux_waits).reshape([nd, 3, 34])?)?;
        d.set_item("aux_shanten", PyArray1::from_vec(py, o.aux_shanten))?;
        d.set_item("aux_outcome", PyArray1::from_vec(py, o.aux_outcome))?;
    }
    if o.round_format {
        d.set_item("cat", PyArray1::from_vec(py, o.cat).reshape([l, tokenizer::CAT_N])?)?;
        d.set_item("round_offsets", PyArray1::from_vec(py, o.round_offsets))?;
        d.set_item("dec_round", PyArray1::from_vec(py, o.dec_round))?;
        d.set_item("ryuuiisou", PyArray1::from_vec(py, o.ryuuiisou))?;
    }
    d.set_item("n_dropped_rounds", PyArray1::from_vec(py, vec![o.dropped_rounds as i64]))?;
    d.set_item("pos_shift", PyArray1::from_vec(py, vec![o.pos_shift as i64]))?;
    Ok(d)
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const PERMS: [[u8; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

pub(crate) fn parse_perm(p: Option<&Bound<'_, PyAny>>, rng: &mut u64) -> PyResult<Option<[u8; 3]>> {
    let Some(p) = p else { return Ok(None) };
    if p.is_none() {
        return Ok(None);
    }
    if let Ok(s) = p.extract::<String>() {
        if s == "random" {
            return Ok(Some(PERMS[(splitmix(rng) % 6) as usize]));
        }
        return Err(PyValueError::new_err("suit_perm must be None, 'random' or a permutation of (0, 1, 2)"));
    }
    let v: Vec<u8> = p.extract()?;
    if v.len() != 3 {
        return Err(PyValueError::new_err("suit_perm must have 3 entries"));
    }
    let mut sorted = v.clone();
    sorted.sort_unstable();
    if sorted != [0, 1, 2] {
        return Err(PyValueError::new_err("suit_perm must be a permutation of (0, 1, 2)"));
    }
    Ok(Some([v[0], v[1], v[2]]))
}

/// `dragon_rot`: None / 0 / 1 / 2 / "random" (white -> green -> red applied that many times).
pub(crate) fn parse_rot(p: Option<&Bound<'_, PyAny>>, rng: &mut u64) -> PyResult<u8> {
    let Some(p) = p else { return Ok(0) };
    if p.is_none() {
        return Ok(0);
    }
    if let Ok(s) = p.extract::<String>() {
        if s == "random" {
            return Ok((splitmix(rng) % 3) as u8);
        }
        return Err(PyValueError::new_err("dragon_rot must be None, 'random', 0, 1 or 2"));
    }
    let v: i64 = p.extract()?;
    if !(0..3).contains(&v) {
        return Err(PyValueError::new_err("dragon_rot must be None, 'random', 0, 1 or 2"));
    }
    Ok(v as u8)
}

pub(crate) fn parse_format(f: &str) -> PyResult<Format> {
    match f {
        "game" => Ok(Format::Game),
        "round" => Ok(Format::Round),
        _ => Err(PyValueError::new_err("format must be 'game' or 'round'")),
    }
}

fn make_cfg(seat: Option<u8>, omniscient: bool, aux: bool, rule_flags: u16, format: Format, tonpuusen: bool) -> PyResult<Config> {
    if omniscient && format == Format::Round {
        // TODO(critic): the omniscient round format (absolute seats, a value per seat) is later work
        return Err(PyValueError::new_err("format='round' has no omniscient view yet"));
    }
    let view = match (omniscient, seat) {
        (true, _) => View::Omni,
        (false, Some(s)) if s < 4 => View::Player(s),
        _ => return Err(PyValueError::new_err("give seat=0..3, or omniscient=True")),
    };
    Ok(Config { view, aux, rule_flags, format, tonpuusen })
}

/// Tokenize one game for one view.
///
/// `game`: the dict returned by `bot.shard_dataset.Shard.game(g)` (keys `events`, `kyoku`, `outcome`,
/// `decisions`), or flat `ev_*/ky_*/oc_*/dec_*` arrays (game-local event rows). Decisions are optional.
/// Returns a dict of numpy arrays (see README).
#[pyfunction]
#[pyo3(signature = (game, seat=None, omniscient=false, aux=false, suit_perm=None, drop_rounds=0,
                    history_dropout=0.0, max_len=2048, seed=None, extra_weights=None, rule_flags=0,
                    format="game", dragon_rot=None, tonpuusen=false))]
#[allow(clippy::too_many_arguments)]
fn tokenize_game<'py>(
    py: Python<'py>,
    game: &Bound<'py, PyDict>,
    seat: Option<u8>,
    omniscient: bool,
    aux: bool,
    suit_perm: Option<&Bound<'py, PyAny>>,
    drop_rounds: usize,
    history_dropout: f64,
    max_len: usize,
    seed: Option<u64>,
    extra_weights: Option<&Bound<'py, PyAny>>,
    rule_flags: u16,
    format: &str,
    dragon_rot: Option<&Bound<'py, PyAny>>,
    tonpuusen: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let format = parse_format(format)?;
    if format == Format::Round && (drop_rounds > 0 || history_dropout > 0.0) {
        return Err(PyValueError::new_err("format='round' has no history: drop_rounds / history_dropout must be 0"));
    }
    let cfg = make_cfg(seat, omniscient, aux && !omniscient, rule_flags, format, tonpuusen)?;
    let t = read_tables(py, game)?;
    let ew: Option<Vec<u8>> = match extra_weights {
        Some(w) if !w.is_none() => Some(flat::<u8>(py, w, "uint8")?.as_slice()?.to_vec()),
        _ => None,
    };
    if let Some(w) = &ew {
        if w.len() != t.decs.len() {
            return Err(PyValueError::new_err("extra_weights must have one entry per decision row"));
        }
    }
    let tg = GameTables { events: &t.events, kyoku: &t.kyoku, outcome: &t.outcome };
    let tk = py.detach(|| tokseq::tokenize_game(cfg.clone(), &tg, &t.decs, ew.as_deref())).map_err(tok_err)?;
    let mut rng = seed.unwrap_or(0x1234_5678_9ABC_DEF0);
    let perm = parse_perm(suit_perm, &mut rng)?;
    let rot = parse_rot(dragon_rot, &mut rng)?;
    let mut drop = drop_rounds;
    let nr = tk.round_starts.len();
    if history_dropout > 0.0 && nr > 1 && (splitmix(&mut rng) >> 11) as f64 / (1u64 << 53) as f64 <= history_dropout {
        drop = drop.max(1 + (splitmix(&mut rng) % (nr as u64 - 1)) as usize);
    }
    let opts = OutOpts { drop_rounds: drop, max_len, suit_perm: perm, dragon_rot: rot };
    let out = py.detach(|| tokseq::build_output(&tk, &opts));
    output_to_dict(py, out, cfg.aux)
}

/// Streaming tokenizer for one view (player seat or omniscient). Feed omniscient event rows with
/// `push_event` / `push_mjai`, our decisions with `push_action`, read the sequence with `tokens()`.
#[pyclass(name = "Tokenizer")]
struct PyTokenizer {
    tk: CoreTokenizer,
    enc: EventEncoder,
    aux: bool,
}

fn kyoku_from_dict(d: &Bound<'_, PyDict>) -> PyResult<KyokuRow> {
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> { item(d, k) };
    let scores: Vec<i32> = get("scores")?.extract()?;
    let tehais: Vec<Vec<u8>> = get("tehais")?.extract()?;
    if scores.len() != 4 || tehais.len() != 4 || tehais.iter().any(|h| h.len() != 13) {
        return Err(PyValueError::new_err("kyoku: scores must have 4 entries and tehais 4x13"));
    }
    let mut th = [[NONE; 13]; 4];
    for s in 0..4 {
        th[s].copy_from_slice(&tehais[s]);
    }
    Ok(KyokuRow {
        event_row: 0,
        bakaze: get("bakaze")?.extract()?,
        kyoku: get("kyoku")?.extract()?,
        honba: get("honba")?.extract()?,
        kyotaku: get("kyotaku")?.extract()?,
        oya: get("oya")?.extract()?,
        dora_marker: get("dora_marker")?.extract()?,
        scores: [scores[0], scores[1], scores[2], scores[3]],
        tehais: th,
    })
}

fn outcome_from_dict(d: &Bound<'_, PyDict>) -> PyResult<OutcomeRow> {
    let deltas: Vec<i32> = item(d, "deltas")?.extract()?;
    if deltas.len() != 4 {
        return Err(PyValueError::new_err("outcome: deltas must have 4 entries"));
    }
    let mut ura = [NONE; 5];
    if let Some(u) = d.get_item("ura_markers")? {
        if !u.is_none() {
            let v: Vec<u8> = u.extract()?;
            for (s, x) in ura.iter_mut().zip(v) {
                *s = x;
            }
        }
    }
    let opt = |k: &str| -> PyResult<u8> {
        Ok(match d.get_item(k)? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => NONE,
        })
    };
    Ok(OutcomeRow {
        event_row: 0,
        kind: opt("kind")?,
        actor: opt("actor")?,
        target: opt("target")?,
        deltas: [deltas[0], deltas[1], deltas[2], deltas[3]],
        ura,
    })
}

#[pymethods]
impl PyTokenizer {
    #[new]
    #[pyo3(signature = (seat=None, omniscient=false, aux=false, rule_flags=0, format="game", tonpuusen=false))]
    fn new(seat: Option<u8>, omniscient: bool, aux: bool, rule_flags: u16, format: &str, tonpuusen: bool) -> PyResult<Self> {
        let aux = aux && !omniscient;
        let cfg = make_cfg(seat, omniscient, aux, rule_flags, parse_format(format)?, tonpuusen)?;
        Ok(Self { tk: CoreTokenizer::new(cfg), enc: EventEncoder::new(None), aux })
    }

    /// Push one event row. `kyoku` (dict: bakaze, kyoku, honba, kyotaku, oya, dora_marker, scores, tehais) is
    /// required for `start_kyoku`; `outcome` (dict: deltas[4], ura_markers, ...) for `hora` / `ryukyoku`.
    #[pyo3(signature = (ev_type, actor=255, target=255, pai=255, flags=0, consumed=None, kyoku=None, outcome=None))]
    #[allow(clippy::too_many_arguments)]
    fn push_event(
        &mut self,
        ev_type: u8,
        actor: u8,
        target: u8,
        pai: u8,
        flags: u8,
        consumed: Option<Vec<u8>>,
        kyoku: Option<&Bound<'_, PyDict>>,
        outcome: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let mut c = [NONE; 4];
        for (s, x) in c.iter_mut().zip(consumed.unwrap_or_default()) {
            *s = x;
        }
        let ev = EventRow { ty: ev_type, actor, target, pai, flags, consumed: c };
        let k = kyoku.map(kyoku_from_dict).transpose()?;
        let o = outcome.map(outcome_from_dict).transpose()?;
        let aux = match (&k, &o) {
            (Some(k), _) => Aux::Kyoku(k),
            (_, Some(o)) => Aux::Outcome(o),
            _ => Aux::None,
        };
        self.tk.push_event(&ev, aux).map_err(tok_err)
    }

    /// Push one omniscient mjai event (dict or JSON string).
    fn push_mjai(&mut self, event: &Bound<'_, PyAny>) -> PyResult<()> {
        self.enc.clear();
        let res = if let Ok(s) = event.cast::<PyString>() { self.enc.push_str(&s.to_cow()?) } else { self.enc.push(&py_to_value(event)?) };
        res.map_err(|e| PyValueError::new_err(e.to_string()))?;
        let t = &self.enc.table;
        let ev = t.events[0];
        let aux = if let Some(k) = t.kyoku.first() {
            Aux::Kyoku(k)
        } else if let Some(o) = t.outcome.first() {
            Aux::Outcome(o)
        } else {
            Aux::None
        };
        self.tk.push_event(&ev, aux).map_err(tok_err)
    }

    /// Record a decision / action of `seat` (Mortal-46 index, or de-red tile type for `kan_select`).
    #[pyo3(signature = (seat, action, mask=None, kan_select=false, extra_weight=0, consumed=None))]
    fn push_action(
        &mut self,
        seat: u8,
        action: u8,
        mask: Option<u64>,
        kan_select: bool,
        extra_weight: u8,
        consumed: Option<Vec<u8>>,
    ) -> PyResult<()> {
        let mut a = ActionIn::new(seat, action);
        a.kan_select = kan_select;
        a.mask = mask;
        a.extra_weight = extra_weight;
        if let Some(c) = consumed {
            let mut x = [NONE; 4];
            for (s, v) in x.iter_mut().zip(c) {
                *s = v;
            }
            a.consumed = Some(x);
        }
        self.tk.push_action(&a).map_err(tok_err)
    }

    /// Current sequence as a dict of numpy arrays (same layout as `tokenize_game`).
    /// Round format has no history: `drop_rounds > 0` raises `ValueError` and `max_len` is ignored (cut rounds in the
    /// dataset instead).
    #[pyo3(signature = (drop_rounds=0, max_len=2048, suit_perm=None, seed=None, dragon_rot=None))]
    fn tokens<'py>(
        &self,
        py: Python<'py>,
        drop_rounds: usize,
        max_len: usize,
        suit_perm: Option<&Bound<'py, PyAny>>,
        seed: Option<u64>,
        dragon_rot: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.tk.config().format == Format::Round && drop_rounds > 0 {
            return Err(PyValueError::new_err("format='round' has no history: drop_rounds must be 0 (max_len is ignored)"));
        }
        let mut rng = seed.unwrap_or(1);
        let perm = parse_perm(suit_perm, &mut rng)?;
        let rot = parse_rot(dragon_rot, &mut rng)?;
        let out = tokseq::build_output(&self.tk, &OutOpts { drop_rounds, max_len, suit_perm: perm, dragon_rot: rot });
        output_to_dict(py, out, self.aux)
    }

    fn n_tokens(&self) -> usize {
        self.tk.n_tokens()
    }
    fn ended(&self) -> bool {
        self.tk.is_ended()
    }
    fn final_scores(&self) -> [i32; 4] {
        self.tk.final_scores()
    }
}

/// Shanten number of a 34-type count vector (`n_melds` called/kan melds outside the vector).
#[pyfunction]
#[pyo3(signature = (counts, n_melds=0))]
fn shanten_counts(counts: Vec<u8>, n_melds: usize) -> PyResult<i32> {
    let c: [u8; 34] = counts.try_into().map_err(|_| PyValueError::new_err("counts must have 34 entries"))?;
    Ok(shanten::shanten(&c, n_melds))
}

/// Bit mask (bit i = tile type i) of the waits of a tenpai 34-type count vector (0 if not tenpai).
#[pyfunction]
#[pyo3(signature = (counts, n_melds=0))]
fn waits_counts(counts: Vec<u8>, n_melds: usize) -> PyResult<u64> {
    let c: [u8; 34] = counts.try_into().map_err(|_| PyValueError::new_err("counts must have 34 entries"))?;
    Ok(shanten::waits(&c, n_melds))
}

/// Dora tile type (0-33) of an indicator tile id.
#[pyfunction]
fn dora_of(ind: u8) -> u8 {
    tokenizer::dora_of(ind)
}

/// Apply a suit permutation to a Tile37 id.
#[pyfunction]
fn perm_tile(t: u8, perm: [u8; 3]) -> u8 {
    tokseq::perm_tile(t, &perm)
}

/// Apply a suit permutation to the tile bits (0-26, 34-36) of a u64 mask.
#[pyfunction]
fn perm_mask(m: u64, perm: [u8; 3]) -> u64 {
    tokseq::perm_mask(m, &perm)
}

/// Rotate the dragons (white 31 -> green 32 -> red 33) of a Tile37 id `rot` times.
#[pyfunction]
fn rot_tile(t: u8, rot: u8) -> u8 {
    tokseq::rot_tile(t, rot)
}

/// Rotate the dragon bits (31-33) of a u64 mask `rot` times.
#[pyfunction]
fn rot_mask(m: u64, rot: u8) -> u64 {
    tokseq::rot_mask(m, rot)
}

/// What-it-takes ladder class (0-10, see `docs/plans/round_format_plan.md` 2.2) of `winner` passing `victim`.
/// `case`: 0 = ron off the victim, 1 = ron off another player, 2 = tsumo. Seats are absolute.
#[pyfunction]
#[pyo3(signature = (scores, dealer, first_dealer, honba, kyotaku, winner, victim, case))]
#[allow(clippy::too_many_arguments)]
fn ladder_class(scores: [i32; 4], dealer: u8, first_dealer: u8, honba: i32, kyotaku: i32, winner: u8, victim: u8, case: u8) -> PyResult<u8> {
    use crate::ladder::{self, WinCase};
    if winner > 3 || victim > 3 || winner == victim || dealer > 3 || first_dealer > 3 {
        return Err(PyValueError::new_err("bad seats"));
    }
    let case = match case {
        0 => WinCase::RonOffVictim,
        1 => WinCase::RonOffOther,
        2 => WinCase::Tsumo,
        _ => return Err(PyValueError::new_err("case must be 0, 1 or 2")),
    };
    let t = ladder::Table { scores, dealer, first_dealer, honba, kyotaku };
    Ok(ladder::ladder_class(&t, winner as usize, victim as usize, case))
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
    m.add_function(wrap_pyfunction!(tokenize_game, m)?)?;
    m.add_function(wrap_pyfunction!(shanten_counts, m)?)?;
    m.add_function(wrap_pyfunction!(waits_counts, m)?)?;
    m.add_function(wrap_pyfunction!(dora_of, m)?)?;
    m.add_function(wrap_pyfunction!(perm_tile, m)?)?;
    m.add_function(wrap_pyfunction!(perm_mask, m)?)?;
    m.add_function(wrap_pyfunction!(rot_tile, m)?)?;
    m.add_function(wrap_pyfunction!(rot_mask, m)?)?;
    m.add_function(wrap_pyfunction!(ladder_class, m)?)?;
    m.add_class::<PyTokenizer>()?;
    m.add("NUM_FEATURES", NUM_F)?;
    m.add("HAND_SIZE", tokenizer::HAND_N)?;
    m.add("CAT_SIZE", tokenizer::CAT_N)?;
    m.add("FLAG_UPDATE", tokenizer::flag::UPDATE)?;
    let kinds = PyDict::new(m.py());
    for (n, v) in [
        ("GAME_START", tokenizer::kind::GAME_START), ("ROUND_START", tokenizer::kind::ROUND_START),
        ("DORA", tokenizer::kind::DORA), ("ROUND_END", tokenizer::kind::ROUND_END),
        ("REVEAL", tokenizer::kind::REVEAL), ("URA", tokenizer::kind::URA), ("GAME_END", tokenizer::kind::GAME_END),
        ("SELF_DRAW", tokenizer::kind::SELF_DRAW), ("OPP_TURN", tokenizer::kind::OPP_TURN),
        ("OPP_DRAW", tokenizer::kind::OPP_DRAW), ("OPP_CALL", tokenizer::kind::OPP_CALL),
        ("RIICHI_ACCEPTED", tokenizer::kind::RIICHI_ACCEPTED), ("ACT_DISCARD", tokenizer::kind::ACT_DISCARD),
        ("ACT_RIICHI", tokenizer::kind::ACT_RIICHI), ("ACT_CHI", tokenizer::kind::ACT_CHI),
        ("ACT_PON", tokenizer::kind::ACT_PON), ("ACT_KAN", tokenizer::kind::ACT_KAN),
        ("ACT_KAN_SELECT", tokenizer::kind::ACT_KAN_SELECT), ("ACT_AGARI", tokenizer::kind::ACT_AGARI),
        ("ACT_RYUKYOKU", tokenizer::kind::ACT_RYUKYOKU), ("ACT_PASS", tokenizer::kind::ACT_PASS),
        ("SEAT", tokenizer::kind::SEAT),
    ] {
        kinds.set_item(n, v)?;
    }
    m.add("KINDS", kinds)?;
    m.add("ACTION_COUNT", codec::ACTION_COUNT)?;
    m.add("TILE_NONE", codec::TILE_NONE)?;
    crate::pybind_vecenv::register(m)?;
    crate::pybind_live::register(m)?;
    let _ = events::EV_START_GAME; // (module re-exports constants only in Rust)
    Ok(())
}
