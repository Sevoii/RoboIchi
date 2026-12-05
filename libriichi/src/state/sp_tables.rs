use crate::algo::sp::Candidate;

pub struct SinglePlayerTables {
    pub max_ev_table: Vec<Candidate>,
    // Inputs used for the calculation (exposed for analysis/benchmarking).
    pub tsumos_left: u8,
    pub cur_shanten: i8,
    pub can_discard: bool,
    pub calc_haitei: bool,
    pub calc_double_riichi: bool,
    pub num_doras_in_fuuro: u8,
    pub prefer_riichi: bool,
}
