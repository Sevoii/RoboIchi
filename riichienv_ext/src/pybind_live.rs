// SPDX-License-Identifier: Apache-2.0
//! Python class `riichienv_ext.LiveTokenizer` (wrapper over [`crate::live::Live`]).

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::events::{EventRow, KyokuRow, OutcomeRow};
use crate::live::{Live, PollIn};
use crate::pybind::{output_to_dict, parse_format, parse_perm, parse_rot};
use crate::tokseq::{OutOpts, build_output};

fn err(e: crate::tokenizer::TokError) -> PyErr {
    PyValueError::new_err(e.0)
}

fn get<'py, T: numpy::Element>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<PyReadonlyArrayDyn<'py, T>> {
    d.get_item(k)?
        .ok_or_else(|| PyValueError::new_err(format!("poll has no {k:?} (poll(omniscient=True) required)")))?
        .extract()
        .map_err(PyErr::from)
}

fn flat<'py, T: numpy::Element + Copy>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Vec<T>> {
    Ok(get::<T>(d, k)?.as_array().iter().copied().collect())
}

/// Tokenizers for `n_games` VecEnv slots: one player view per seat + one omniscient view per game.
#[pyclass(name = "LiveTokenizer")]
struct PyLive {
    live: Live,
}

#[pymethods]
impl PyLive {
    #[new]
    #[pyo3(signature = (n_games, aux=false, rule_flags=0, format="game"))]
    fn new(n_games: usize, aux: bool, rule_flags: u16, format: &str) -> PyResult<Self> {
        Ok(PyLive { live: Live::with_format(n_games, aux, rule_flags, parse_format(format)?) })
    }

    /// Consume `VecEnv.poll(omniscient=True)`; returns `int32[n_decisions]`, the position (token index in the full
    /// sequence of that (game, seat)) the policy reads its logits at.
    fn observe<'py>(&mut self, py: Python<'py>, poll: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let new_game = flat::<bool>(poll, "new_game")?;
        let res_game = flat::<i32>(poll, "res_game")?;
        let res_seat = flat::<u8>(poll, "res_seat")?;
        let res_outcome = flat::<u8>(poll, "res_outcome")?;
        let ev_off = flat::<i64>(poll, "om_ev_offsets")?;
        let ky_off = flat::<i64>(poll, "om_ky_offsets")?;
        let oc_off = flat::<i64>(poll, "om_oc_offsets")?;
        let (ty, actor, target, pai, fl, cons) = (
            flat::<u8>(poll, "om_ev_type")?,
            flat::<u8>(poll, "om_ev_actor")?,
            flat::<u8>(poll, "om_ev_target")?,
            flat::<u8>(poll, "om_ev_pai")?,
            flat::<u8>(poll, "om_ev_flags")?,
            flat::<u8>(poll, "om_ev_consumed")?,
        );
        let events: Vec<EventRow> = (0..ty.len())
            .map(|i| EventRow {
                ty: ty[i],
                actor: actor[i],
                target: target[i],
                pai: pai[i],
                flags: fl[i],
                consumed: [cons[4 * i], cons[4 * i + 1], cons[4 * i + 2], cons[4 * i + 3]],
            })
            .collect();
        let kr = flat::<u32>(poll, "om_ky_event_row")?;
        let (kb, kk, kh, kt, ko, kd) = (
            flat::<u8>(poll, "om_ky_bakaze")?,
            flat::<u8>(poll, "om_ky_kyoku")?,
            flat::<u8>(poll, "om_ky_honba")?,
            flat::<u8>(poll, "om_ky_kyotaku")?,
            flat::<u8>(poll, "om_ky_oya")?,
            flat::<u8>(poll, "om_ky_dora_marker")?,
        );
        let ks = flat::<i32>(poll, "om_ky_scores")?;
        let kth = flat::<u8>(poll, "om_ky_tehais")?;
        let ky: Vec<KyokuRow> = (0..kr.len())
            .map(|i| {
                let mut tehais = [[255u8; 13]; 4];
                for s in 0..4 {
                    tehais[s].copy_from_slice(&kth[i * 52 + s * 13..i * 52 + (s + 1) * 13]);
                }
                KyokuRow {
                    event_row: kr[i],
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
        let orow = flat::<u32>(poll, "om_oc_event_row")?;
        let (okind, oact, otgt) =
            (flat::<u8>(poll, "om_oc_kind")?, flat::<u8>(poll, "om_oc_actor")?, flat::<u8>(poll, "om_oc_target")?);
        let od = flat::<i32>(poll, "om_oc_deltas")?;
        let ou = flat::<u8>(poll, "om_oc_ura_markers")?;
        let oc: Vec<OutcomeRow> = (0..orow.len())
            .map(|i| OutcomeRow {
                event_row: orow[i],
                kind: okind[i],
                actor: oact[i],
                target: otgt[i],
                deltas: [od[4 * i], od[4 * i + 1], od[4 * i + 2], od[4 * i + 3]],
                ura: [ou[5 * i], ou[5 * i + 1], ou[5 * i + 2], ou[5 * i + 3], ou[5 * i + 4]],
            })
            .collect();
        let (dg, dseat, dmask, dks) = (
            flat::<i32>(poll, "game_idx")?,
            flat::<u8>(poll, "seat")?,
            flat::<u64>(poll, "mask")?,
            flat::<bool>(poll, "kan_select")?,
        );
        let p = PollIn {
            new_game: &new_game,
            res_game: &res_game,
            res_seat: &res_seat,
            res_outcome: &res_outcome,
            events,
            ev_off: &ev_off,
            ky,
            ky_off: &ky_off,
            oc,
            oc_off: &oc_off,
            dec_game: &dg,
            dec_seat: &dseat,
            dec_mask: &dmask,
            dec_kan_select: &dks,
        };
        let pos = self.live.observe(&p).map_err(err)?;
        Ok(PyArray1::from_vec(py, pos))
    }

    /// Hold the answers (`int16[n_decisions]`, the array you pass to `VecEnv.step`) until their resolution arrives.
    fn set_actions(&mut self, actions: PyReadonlyArray1<'_, i16>) -> PyResult<()> {
        self.live.set_actions(actions.as_slice()?).map_err(err)
    }

    /// Current sequence of (game, seat) (`seat=None`: omniscient) as in `tokenize_game`, plus `pos_shift`
    /// (`position in the output = position from observe() - pos_shift`). While a kan-select decision of that seat
    /// is open the sequence ends with the tentative ACT_KAN. In round format `drop_rounds > 0` raises `ValueError`
    /// and `max_len` is ignored.
    #[pyo3(signature = (game, seat=None, drop_rounds=0, max_len=2048, suit_perm=None, seed=None, dragon_rot=None))]
    fn tokens<'py>(
        &self,
        py: Python<'py>,
        game: usize,
        seat: Option<u8>,
        drop_rounds: usize,
        max_len: usize,
        suit_perm: Option<&Bound<'py, PyAny>>,
        seed: Option<u64>,
        dragon_rot: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let tk = self.live.tokenizer(game, seat).map_err(err)?;
        if tk.config().format == crate::tokenizer::Format::Round && drop_rounds > 0 {
            return Err(PyValueError::new_err("format='round' has no history: drop_rounds must be 0 (max_len is ignored)"));
        }
        let mut rng = seed.unwrap_or(1);
        let perm = parse_perm(suit_perm, &mut rng)?;
        let rot = parse_rot(dragon_rot, &mut rng)?;
        let out = build_output(tk, &OutOpts { drop_rounds, max_len, suit_perm: perm, dragon_rot: rot });
        output_to_dict(py, out, tk.config().aux)
    }

    fn n_tokens(&self, game: usize, seat: Option<u8>) -> PyResult<usize> {
        Ok(self.live.tokenizer(game, seat).map_err(err)?.n_tokens())
    }

    fn ended(&self, game: usize) -> PyResult<bool> {
        Ok(self.live.tokenizer(game, None).map_err(err)?.is_ended())
    }

    fn final_scores(&self, game: usize) -> PyResult<[i32; 4]> {
        Ok(self.live.tokenizer(game, None).map_err(err)?.final_scores())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLive>()?;
    Ok(())
}
