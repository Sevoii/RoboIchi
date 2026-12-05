//! Python access to the exact single-player EV tables used by obs v4, for
//! analysis and for benchmarking approximations against it.
use super::PlayerState;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[pymethods]
impl PlayerState {
    /// Exact single-player tables for the current decision, or `None` when
    /// they are not computed (agari hand, no tsumo left, etc.).
    ///
    /// Returns a dict with the calculation inputs (`tehai`, `akas_in_hand`,
    /// `tiles_seen`, `akas_seen`, `tsumos_left`, `cur_shanten`, `can_discard`,
    /// `calc_haitei`, `calc_double_riichi`, `num_doras_in_fuuro`,
    /// `prefer_riichi`, `is_menzen`, `tehai_len_div3`, `dora_indicators`,
    /// `bakaze`, `jikaze`) and `candidates`: a list of dicts with `tile`
    /// (tile id, 34-36 = aka), `tenpai_probs`, `win_probs`, `exp_values`
    /// (per-turn arrays exactly as produced by the calculator; see
    /// `algo::sp`), `required_tiles` [(tile, count)], `shanten_down`.
    #[pyo3(name = "sp_tables")]
    fn sp_tables_py<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Ok(t) = self.single_player_tables() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("tehai", self.tehai.to_vec())?;
        d.set_item("akas_in_hand", self.akas_in_hand.to_vec())?;
        d.set_item("tiles_seen", self.tiles_seen.to_vec())?;
        d.set_item("akas_seen", self.akas_seen.to_vec())?;
        d.set_item("tsumos_left", t.tsumos_left)?;
        d.set_item("cur_shanten", t.cur_shanten)?;
        d.set_item("can_discard", t.can_discard)?;
        d.set_item("calc_haitei", t.calc_haitei)?;
        d.set_item("calc_double_riichi", t.calc_double_riichi)?;
        d.set_item("num_doras_in_fuuro", t.num_doras_in_fuuro)?;
        d.set_item("prefer_riichi", t.prefer_riichi)?;
        d.set_item("is_menzen", self.is_menzen)?;
        d.set_item("tehai_len_div3", self.tehai_len_div3)?;
        d.set_item(
            "dora_indicators",
            self.dora_indicators.iter().map(|t| t.as_u8()).collect::<Vec<_>>(),
        )?;
        d.set_item("bakaze", self.bakaze.as_u8())?;
        d.set_item("jikaze", self.jikaze.as_u8())?;
        let cands = PyList::empty(py);
        for c in &t.max_ev_table {
            let cd = PyDict::new(py);
            cd.set_item("tile", c.tile.as_u8())?;
            cd.set_item("tenpai_probs", c.tenpai_probs.to_vec())?;
            cd.set_item("win_probs", c.win_probs.to_vec())?;
            cd.set_item("exp_values", c.exp_values.to_vec())?;
            cd.set_item(
                "required_tiles",
                c.required_tiles
                    .iter()
                    .map(|r| (r.tile.as_u8(), r.count))
                    .collect::<Vec<_>>(),
            )?;
            cd.set_item("shanten_down", c.shanten_down)?;
            cands.append(cd)?;
        }
        d.set_item("candidates", cands)?;
        Ok(Some(d))
    }
}
