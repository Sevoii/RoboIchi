// SPDX-License-Identifier: Apache-2.0
//! `riichienv_ext`: Mortal-46 action codec and event-row encoder on top of RiichiEnv.
//!
//! * [`codec`]: Tile136 <-> Tile37, RiichiEnv `Action` <-> Mortal-46 index/mask (incl. kan-select).
//! * [`events`]: mjai events -> event / kyoku / outcome rows (+ per-seat perspective masking).
//! * [`tokenizer`] / [`tokseq`] / [`shanten`]: the game tokenizer (spec `docs/plans/tokenizer_plan.md`).
//! * [`vecenv`]: batched, multi-threaded self-play environment (`VecEnv`).
//! * [`live`]: adapter driving per-(game, seat) tokenizers from `VecEnv.poll()` output.
//! * `pybind` (feature `python`): the Python module `riichienv_ext`.

pub mod codec;
pub mod events;
pub mod ladder;
pub mod live;
pub mod shanten;
pub mod tokenizer;
pub mod tokseq;
pub mod vecenv;

#[cfg(feature = "python")]
mod pybind;
#[cfg(feature = "python")]
mod pybind_live;
#[cfg(feature = "python")]
mod pybind_vecenv;
