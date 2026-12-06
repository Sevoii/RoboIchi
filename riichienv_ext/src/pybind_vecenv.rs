// SPDX-License-Identifier: Apache-2.0
//! Python class `riichienv_ext.VecEnv` (a thin wrapper over [`crate::vecenv::VecEnv`]). Every method that does
//! real work releases the GIL.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use riichienv_core::rule::GameRule;
use riichienv_core::state::wall::WallLayout;

use crate::events::{EventRow, KyokuRow, OutcomeRow};
use crate::vecenv::{Config, PollOut, Streams, VecEnv, VecEnvError};

fn to_py_err(e: VecEnvError) -> PyErr {
    PyRuntimeError::new_err(e.0)
}

fn game_mode_from(o: &Bound<'_, PyAny>) -> PyResult<u8> {
    if let Ok(s) = o.extract::<String>() {
        return match s.as_str() {
            "4p-red-single" | "single" => Ok(0),
            "4p-red-east" | "east" => Ok(1),
            "4p-red-half" | "half" | "hanchan" => Ok(2),
            _ => Err(PyValueError::new_err(format!("unknown game_mode {s:?}"))),
        };
    }
    o.extract::<u8>()
}

/// `None` (Tenhou default), `"tenhou"` / `"mjsoul"`, a dict of `GameRule` fields, or a `riichienv.GameRule`
/// (any object with those attributes). `seed_mode` is ignored: VecEnv always uses per-round walls.
fn extract_rule(o: Option<&Bound<'_, PyAny>>) -> PyResult<GameRule> {
    let Some(o) = o.filter(|o| !o.is_none()) else {
        return Ok(GameRule::default_tenhou());
    };
    if let Ok(s) = o.extract::<String>() {
        return match s.as_str() {
            "tenhou" => Ok(GameRule::default_tenhou()),
            "mjsoul" => Ok(GameRule::default_mjsoul()),
            _ => Err(PyValueError::new_err(format!("unknown rule preset {s:?}"))),
        };
    }
    let mut r = GameRule::default_tenhou();
    let get = |name: &str| -> PyResult<Option<bool>> {
        if let Ok(d) = o.cast::<PyDict>() {
            return d.get_item(name)?.map(|v| v.extract::<bool>()).transpose();
        }
        if o.hasattr(name)? { Ok(Some(o.getattr(name)?.extract::<bool>()?)) } else { Ok(None) }
    };
    macro_rules! field {
        ($f:ident) => {
            if let Some(v) = get(stringify!($f))? {
                r.$f = v;
            }
        };
    }
    field!(allows_ron_on_ankan_for_kokushi_musou);
    field!(is_kokushi_musou_13machi_double);
    field!(is_suuankou_tanki_double);
    field!(is_junsei_chuurenpoutou_double);
    field!(is_daisuushii_double);
    field!(yakuman_pao_is_liability_only);
    field!(sanchaho_is_draw);
    field!(kuikae_forbidden);
    field!(dealer_first_discard_is_tedashi);
    field!(heavenly_hand_picks_best_win_tile);
    Ok(r)
}

/// A 136-permutation (`load_wall` format), a `riichienv.WallLayout`, or a dict / object with
/// `haipai, live, rinshan, dora_ind, ura_ind`.
fn extract_layout(o: &Bound<'_, PyAny>) -> PyResult<WallLayout> {
    let bad = |e: String| PyValueError::new_err(e);
    if let Ok(perm) = o.extract::<Vec<u8>>() {
        return WallLayout::from_permutation(&perm).map_err(|e| bad(e.to_string()));
    }
    let get = |name: &str| -> PyResult<Bound<'_, PyAny>> {
        if let Ok(d) = o.cast::<PyDict>() {
            d.get_item(name)?.ok_or_else(|| PyValueError::new_err(format!("layout has no {name:?}")))
        } else {
            o.getattr(name)
        }
    };
    let hands: Vec<Vec<u8>> = get("haipai")?.extract()?;
    let hands: Vec<[u8; 13]> = hands
        .into_iter()
        .map(|h| <[u8; 13]>::try_from(h).map_err(|h| bad(format!("haipai hand needs 13 tiles, got {}", h.len()))))
        .collect::<PyResult<_>>()?;
    let layout = WallLayout {
        haipai: <[[u8; 13]; 4]>::try_from(hands).map_err(|h| bad(format!("haipai needs 4 hands, got {}", h.len())))?,
        live: get("live")?.extract()?,
        rinshan: <[u8; 4]>::try_from(get("rinshan")?.extract::<Vec<u8>>()?).map_err(|_| bad("rinshan needs 4 tiles".into()))?,
        dora_ind: <[u8; 5]>::try_from(get("dora_ind")?.extract::<Vec<u8>>()?).map_err(|_| bad("dora_ind needs 5 tiles".into()))?,
        ura_ind: <[u8; 5]>::try_from(get("ura_ind")?.extract::<Vec<u8>>()?).map_err(|_| bad("ura_ind needs 5 tiles".into()))?,
    };
    layout.validate().map_err(|e| bad(e.to_string()))?;
    Ok(layout)
}

fn arr<'py, T: numpy::Element>(py: Python<'py>, v: Vec<T>) -> Bound<'py, PyArray1<T>> {
    PyArray1::from_vec(py, v)
}

fn rows_into<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    p: &str,
    s: &Streams,
) -> PyResult<()> {
    let ev: &[EventRow] = &s.ev;
    let n = ev.len();
    d.set_item(format!("{p}ev_offsets"), arr(py, s.ev_offsets.clone()))?;
    d.set_item(format!("{p}ev_type"), PyArray1::from_iter(py, ev.iter().map(|r| r.ty)))?;
    d.set_item(format!("{p}ev_actor"), PyArray1::from_iter(py, ev.iter().map(|r| r.actor)))?;
    d.set_item(format!("{p}ev_target"), PyArray1::from_iter(py, ev.iter().map(|r| r.target)))?;
    d.set_item(format!("{p}ev_pai"), PyArray1::from_iter(py, ev.iter().map(|r| r.pai)))?;
    d.set_item(format!("{p}ev_flags"), PyArray1::from_iter(py, ev.iter().map(|r| r.flags)))?;
    d.set_item(
        format!("{p}ev_consumed"),
        PyArray1::from_iter(py, ev.iter().flat_map(|r| r.consumed)).reshape([n, 4])?,
    )?;
    let k: &[KyokuRow] = &s.ky;
    let nk = k.len();
    d.set_item(format!("{p}ky_offsets"), arr(py, s.ky_offsets.clone()))?;
    d.set_item(format!("{p}ky_event_row"), PyArray1::from_iter(py, k.iter().map(|r| r.event_row)))?;
    d.set_item(format!("{p}ky_bakaze"), PyArray1::from_iter(py, k.iter().map(|r| r.bakaze)))?;
    d.set_item(format!("{p}ky_kyoku"), PyArray1::from_iter(py, k.iter().map(|r| r.kyoku)))?;
    d.set_item(format!("{p}ky_honba"), PyArray1::from_iter(py, k.iter().map(|r| r.honba)))?;
    d.set_item(format!("{p}ky_kyotaku"), PyArray1::from_iter(py, k.iter().map(|r| r.kyotaku)))?;
    d.set_item(format!("{p}ky_oya"), PyArray1::from_iter(py, k.iter().map(|r| r.oya)))?;
    d.set_item(format!("{p}ky_dora_marker"), PyArray1::from_iter(py, k.iter().map(|r| r.dora_marker)))?;
    d.set_item(format!("{p}ky_scores"), PyArray1::from_iter(py, k.iter().flat_map(|r| r.scores)).reshape([nk, 4])?)?;
    d.set_item(
        format!("{p}ky_tehais"),
        PyArray1::from_iter(py, k.iter().flat_map(|r| r.tehais.into_iter().flatten())).reshape([nk, 4, 13])?,
    )?;
    let o: &[OutcomeRow] = &s.oc;
    let no = o.len();
    d.set_item(format!("{p}oc_offsets"), arr(py, s.oc_offsets.clone()))?;
    d.set_item(format!("{p}oc_event_row"), PyArray1::from_iter(py, o.iter().map(|r| r.event_row)))?;
    d.set_item(format!("{p}oc_kind"), PyArray1::from_iter(py, o.iter().map(|r| r.kind)))?;
    d.set_item(format!("{p}oc_actor"), PyArray1::from_iter(py, o.iter().map(|r| r.actor)))?;
    d.set_item(format!("{p}oc_target"), PyArray1::from_iter(py, o.iter().map(|r| r.target)))?;
    d.set_item(format!("{p}oc_deltas"), PyArray1::from_iter(py, o.iter().flat_map(|r| r.deltas)).reshape([no, 4])?)?;
    d.set_item(format!("{p}oc_ura_markers"), PyArray1::from_iter(py, o.iter().flat_map(|r| r.ura)).reshape([no, 5])?)?;
    Ok(())
}

fn poll_to_dict<'py>(py: Python<'py>, o: PollOut) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let n = o.n_games;
    d.set_item("n_decisions", o.dec_game.len())?;
    d.set_item("game_idx", arr(py, o.dec_game))?;
    d.set_item("seat", arr(py, o.dec_seat))?;
    d.set_item("mask", arr(py, o.dec_mask))?;
    d.set_item("kan_select", arr(py, o.dec_kan_select))?;
    rows_into(py, &d, "", &o.streams)?;
    if let Some(om) = &o.omni {
        rows_into(py, &d, "om_", om)?;
    }
    d.set_item("game_id", arr(py, o.game_id))?;
    d.set_item("active", arr(py, o.active))?;
    d.set_item("new_game", arr(py, o.new_game))?;
    d.set_item("done", arr(py, o.done))?;
    d.set_item("final_scores", PyArray1::from_iter(py, o.final_scores.iter().flatten().copied()).reshape([n, 4])?)?;
    d.set_item("final_ranks", PyArray1::from_iter(py, o.final_ranks.iter().flatten().copied()).reshape([n, 4])?)?;
    d.set_item("res_game", arr(py, o.res_game))?;
    d.set_item("res_seat", arr(py, o.res_seat))?;
    d.set_item("res_action", arr(py, o.res_action))?;
    d.set_item("res_kan_tile", arr(py, o.res_kan_tile))?;
    d.set_item("res_outcome", arr(py, o.res_outcome))?;
    d.set_item("triple_game", arr(py, o.triple_game))?;
    d.set_item("triple_aborted", arr(py, o.triple_aborted))?;
    d.set_item("all_done", o.all_done)?;
    Ok(d)
}

/// Batched self-play environment; see `riichienv_ext/README.md` ("VecEnv") for the protocol and array layouts.
#[pyclass(name = "VecEnv", module = "riichienv_ext")]
pub struct PyVecEnv {
    inner: VecEnv,
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (n_games, seed_schedule, rule=None, record_logs=false, threads=None, *, game_mode=None, log_dir=None, auto_reset=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_games: usize,
        seed_schedule: &Bound<'_, PyAny>,
        rule: Option<&Bound<'_, PyAny>>,
        record_logs: bool,
        threads: Option<usize>,
        game_mode: Option<&Bound<'_, PyAny>>,
        log_dir: Option<std::path::PathBuf>,
        auto_reset: bool,
    ) -> PyResult<Self> {
        let seeds: Vec<u64> = if let Ok(a) = seed_schedule.extract::<PyReadonlyArray1<u64>>() {
            a.as_slice()?.to_vec()
        } else {
            seed_schedule.extract::<Vec<u64>>().map_err(|_| PyTypeError::new_err("seed_schedule must be a list/array of non-negative ints"))?
        };
        let cfg = Config {
            rule: extract_rule(rule)?,
            game_mode: game_mode.map(game_mode_from).transpose()?.unwrap_or(2),
            record_logs: record_logs || log_dir.is_some(),
            log_dir,
            threads: threads.filter(|&t| t > 0),
            auto_reset,
        };
        Ok(Self { inner: VecEnv::new(n_games, seeds, cfg).map_err(to_py_err)? })
    }

    #[getter]
    fn n_games(&self) -> usize {
        self.inner.n_games()
    }

    #[getter]
    fn num_threads(&self) -> usize {
        self.inner.num_threads()
    }

    #[getter]
    fn seeds_remaining(&self) -> usize {
        self.inner.seeds_remaining()
    }

    /// Pending decisions, new event rows, finished games, resolutions of the last step. See the README.
    #[pyo3(signature = (omniscient=false))]
    fn poll<'py>(&mut self, py: Python<'py>, omniscient: bool) -> PyResult<Bound<'py, PyDict>> {
        let out = py.detach(|| self.inner.poll(omniscient)).map_err(to_py_err)?;
        poll_to_dict(py, out)
    }

    /// Answer the decisions of the last poll (int16, one per row, same order).
    fn step(&mut self, py: Python<'_>, actions: PyReadonlyArray1<'_, i16>) -> PyResult<()> {
        let a: Vec<i16> = actions.as_slice()?.to_vec();
        py.detach(|| self.inner.step(&a)).map_err(to_py_err)
    }

    /// Uniformly random legal answers for the last poll's decisions (int16 array).
    #[pyo3(signature = (seed=None))]
    fn random_actions<'py>(&mut self, py: Python<'py>, seed: Option<u64>) -> Bound<'py, PyArray1<i16>> {
        let a = py.detach(|| self.inner.random_actions(seed));
        PyArray1::from_vec(py, a)
    }

    /// Start slot `i` over with `seed` (does not consume the schedule). Call before `poll`.
    fn reset_game(&mut self, py: Python<'_>, i: usize, seed: u64) -> PyResult<()> {
        py.detach(|| self.inner.reset_game(i, seed)).map_err(to_py_err)
    }

    /// Start slot `i` at an arbitrary round dealt from `layout` (136-permutation, `WallLayout`, or dict).
    /// `oya` is the dealer's seat; `scores` has 4 entries. `seed` (default: the slot's seed) drives later rounds.
    #[pyo3(signature = (i, layout, scores, round_wind, oya, honba=0, kyotaku=0, seed=None))]
    #[allow(clippy::too_many_arguments)]
    fn start_game_from_round(
        &mut self,
        py: Python<'_>,
        i: usize,
        layout: &Bound<'_, PyAny>,
        scores: Vec<i32>,
        round_wind: u8,
        oya: u8,
        honba: u8,
        kyotaku: u32,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let layout = extract_layout(layout)?;
        let scores: [i32; 4] = scores.try_into().map_err(|v: Vec<i32>| PyValueError::new_err(format!("scores needs 4 values, got {}", v.len())))?;
        py.detach(|| self.inner.start_game_from_round(i, &layout, scores, round_wind, oya, honba, kyotaku, seed))
            .map_err(to_py_err)
    }

    /// `[(game_id, seed, gzip_bytes)]` of games finished since the last call (needs `record_logs`).
    fn pop_finished_logs<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let logs = self.inner.pop_finished_logs();
        let l = PyList::empty(py);
        for (id, seed, gz) in logs {
            l.append((id, seed, PyBytes::new(py, &gz)))?;
        }
        Ok(l)
    }

    /// The mjai lines of slot `i`'s running game so far (needs `record_logs`).
    fn current_log(&self, i: usize) -> PyResult<Vec<String>> {
        self.inner.current_log(i).map_err(|e| if i >= self.inner.n_games() { PyIndexError::new_err(e.0) } else { to_py_err(e) })
    }

    /// PRIVILEGED: seed of each slot's current game (uint64 array). Walls are a pure function of the seed, so this
    /// reveals all hidden information; use only for logging/bookkeeping, never as a policy input.
    fn privileged_game_seeds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        PyArray1::from_vec(py, self.inner.privileged_game_seeds())
    }

    /// Engine state of slot `i` (scores, riichi sticks, round, wall, phase) as a dict, for invariants / debugging.
    fn state_info<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.state(i).map_err(|e| PyIndexError::new_err(e.0))?;
        let d = PyDict::new(py);
        d.set_item("scores", s.players.iter().map(|p| p.score).collect::<Vec<i32>>())?;
        d.set_item("riichi_sticks", s.riichi_sticks)?;
        d.set_item("honba", s.honba)?;
        d.set_item("oya", s.oya)?;
        d.set_item("round_wind", s.round_wind)?;
        d.set_item("is_done", s.is_done)?;
        d.set_item("phase", s.phase as i32)?;
        d.set_item("current_player", s.current_player)?;
        d.set_item("drawable_count", s.wall.drawable_count)?;
        d.set_item("sanchaho_is_draw", s.rule.sanchaho_is_draw)?;
        Ok(d)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVecEnv>()?;
    m.add("OUT_EXECUTED", crate::vecenv::OUT_EXECUTED)?;
    m.add("OUT_PREEMPTED", crate::vecenv::OUT_PREEMPTED)?;
    m.add("OUT_ABORTED", crate::vecenv::OUT_ABORTED)?;
    Ok(())
}
