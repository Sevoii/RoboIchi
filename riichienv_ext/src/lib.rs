// SPDX-License-Identifier: Apache-2.0
//! `riichienv_ext`: Mortal-46 action codec and event-row encoder on top of RiichiEnv.
//!
//! * [`codec`]: Tile136 <-> Tile37, RiichiEnv `Action` <-> Mortal-46 index/mask (incl. kan-select).
//! * [`events`]: mjai events -> event / kyoku / outcome rows (+ per-seat perspective masking).
//! * `pybind` (feature `python`): the Python module `riichienv_ext`.

pub mod codec;
pub mod events;

#[cfg(feature = "python")]
mod pybind;
