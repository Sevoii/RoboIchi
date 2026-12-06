// SPDX-License-Identifier: Apache-2.0
//! Batched, vectorised self-play environment.
//!
//! [`VecEnv`] owns `n_games` independent RiichiEnv [`GameState`]s ("slots") and drives them in lock step:
//!
//! ```text
//! loop {
//!     let p = env.poll(false)?;          // pending decisions + new event rows + finished games
//!     if p.all_done { break }
//!     let a = policy(&p);                // one action per decision row (Mortal-46 index; tile type for kan-select)
//!     env.step(&a)?;                     // resolves all games in parallel (rayon), advances to the next decisions
//! }
//! ```
//!
//! ## Protocol
//!
//! * Every game is a seeded ([`SeedMode::PerRound`]) hanchan (configurable). The `seed_schedule` is consumed in
//!   order: slot `i` starts with `schedule[i]`; each finished game is *reported* by one poll (`done`), and the
//!   poll after that resets the slot with the next unused seed (in slot order, so the assignment is
//!   deterministic). When the schedule is exhausted (or `auto_reset` is off) the slot becomes idle
//!   (`active == false`) for good. [`PollOut::all_done`] says that nothing more will happen.
//! * A decision is a `(game, seat)` pair the engine is waiting for. In a response window (someone's discard or
//!   a kan that can be robbed) **every** seat that may call or ron is asked at once; the engine resolves
//!   priority (ron > pon/kan > chi) only after all answers are in.
//! * Choosing index 42 (kan) never reaches the engine immediately: the next poll lists that seat again with
//!   `kan_select = true` and `mask` = the kannable de-red tile types (bits 0-33); the answer to such a row is
//!   the tile type (0-33), not an action index. The other seats' answers of the same window are held until all
//!   kan-select answers are in.
//! * After the engine has resolved a window, the next poll reports a [`Resolution`] for each answered decision:
//!   [`OUT_EXECUTED`], [`OUT_PREEMPTED`] (a call or ron of another seat took precedence) or [`OUT_ABORTED`]
//!   (three rons under `sanchaho_is_draw`: the round was aborted, no ron happened). A response decision that
//!   was preempted leaves no trace in the event stream (no event of that seat), which is why consumers need it.
//!
//! ## Event streams
//!
//! Each game keeps an omniscient [`EventEncoder`]; every poll emits the rows added since the previous poll.
//! The perspective stream of seat `s` is the omniscient delta with other seats' `tsumo` tiles and other seats'
//! `start_kyoku` hands replaced by 255, i.e. exactly `encode_events(mjai_log, Some(s))`. All offsets are CSR
//! (`rows of stream k = [offsets[k], offsets[k+1])`); stream `k = game * 4 + seat` for perspective streams and
//! `k = game` for the omniscient one. Row indices stored in `ky_event_row` / `oc_event_row` are positions in
//! the *whole game's* stream, so they stay valid across polls.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;

use rand::prelude::*;
use rayon::prelude::*;
use riichienv_core::action::{Action, Phase};
use riichienv_core::rule::{GameRule, SeedMode};
use riichienv_core::state::GameState;
use riichienv_core::state::legal_actions::GameStateLegalActions;
use riichienv_core::state::wall::WallLayout;

use crate::codec::{self, IDX_AGARI, IDX_CHI_LOW, IDX_KAN, IDX_PASS, IDX_PON};
use crate::events::{EV_TSUMO, EventEncoder, EventRow, KyokuRow, OutcomeRow};

/// The decision's action took effect (passes count as executed).
pub const OUT_EXECUTED: u8 = 0;
/// A higher-priority call or ron of another seat took precedence.
pub const OUT_PREEMPTED: u8 = 1;
/// Three seats ronned and the rule makes that an abortive draw (`sanchaho_is_draw`): no ron happened.
pub const OUT_ABORTED: u8 = 2;

const NP: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VecEnvError(pub String);

impl std::fmt::Display for VecEnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for VecEnvError {}

fn verr<T>(m: impl Into<String>) -> Result<T, VecEnvError> {
    Err(VecEnvError(m.into()))
}

/// Construction parameters.
#[derive(Debug, Clone)]
pub struct Config {
    /// Rule set. `seed_mode` is forced to [`SeedMode::PerRound`].
    pub rule: GameRule,
    /// RiichiEnv game mode: 0 single round, 1 east game, 2 hanchan.
    pub game_mode: u8,
    /// Keep the mjai log of every game, gzip it when the game ends ([`VecEnv::pop_finished_logs`]).
    pub record_logs: bool,
    /// Also write `game_{id}_{seed}.mjai.gz` here (needs `record_logs`).
    pub log_dir: Option<PathBuf>,
    /// Worker threads (`None`: rayon default = number of CPUs).
    pub threads: Option<usize>,
    /// Reset finished slots with the next seed of the schedule.
    pub auto_reset: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            rule: GameRule::default(),
            game_mode: 2,
            record_logs: false,
            log_dir: None,
            threads: None,
            auto_reset: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    /// No game (never started, schedule exhausted, or auto-reset off).
    Idle,
    Running,
    /// Finished, not yet reported by a poll.
    DonePending,
    /// Finished and reported; the next poll resets or idles the slot.
    DoneReported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Main,
    KanSelect,
}

#[derive(Debug, Clone)]
struct Pending {
    seat: u8,
    legal: Vec<Action>,
    mask: u64,
    kan_mask: u64,
    /// Tile for the tsumogiri tie-break of [`codec::resolve`].
    drawn: Option<u8>,
    choice: Option<u8>,
    kan_tile: Option<u8>,
}

/// What happened to one answered decision (reported by the poll after its window was resolved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resolution {
    pub seat: u8,
    /// Mortal-46 index that was answered.
    pub action: u8,
    /// Kan-select answer (tile type 0-33) when `action == 42`.
    pub kan_tile: Option<u8>,
    pub outcome: u8,
}

struct FinishedLog {
    game_id: i64,
    seed: u64,
    gz: Vec<u8>,
}

struct Slot {
    state: GameState,
    status: Status,
    stage: Stage,
    seed: u64,
    /// Index into the seed schedule; -1 for games started by `reset_game` / `start_game_from_round`.
    game_id: i64,
    pending: Vec<Pending>,
    enc: EventEncoder,
    /// Rows of `enc` already delivered: events, kyoku, outcome.
    drained: [usize; 3],
    new_game: bool,
    game_log: Vec<String>,
    resolutions: Vec<Resolution>,
    /// Some(aborted) when the last resolution had three rons.
    triple_ron: Option<bool>,
    final_scores: [i32; 4],
    finished_log: Option<FinishedLog>,
    error: Option<String>,
    scheduled: Option<(u64, i64)>,
}

impl Slot {
    fn new(cfg: &Config) -> Self {
        Self {
            state: GameState::new(cfg.game_mode, false, Some(0), 0, cfg.rule),
            status: Status::Idle,
            stage: Stage::Main,
            seed: 0,
            game_id: -1,
            pending: Vec::new(),
            enc: EventEncoder::new(None),
            drained: [0; 3],
            new_game: false,
            game_log: Vec::new(),
            resolutions: Vec::new(),
            triple_ron: None,
            final_scores: [0; 4],
            finished_log: None,
            error: None,
            scheduled: None,
        }
    }

    /// Fresh bookkeeping for a game whose `state` was just (re)built.
    fn begin(&mut self, cfg: &Config, seed: u64, game_id: i64) {
        self.seed = seed;
        self.game_id = game_id;
        self.enc = EventEncoder::new(None);
        self.drained = [0; 3];
        self.game_log.clear();
        self.pending.clear();
        self.stage = Stage::Main;
        self.resolutions.clear();
        self.triple_ron = None;
        self.new_game = true;
        self.status = Status::Running;
        self.finished_log = None;
        self.error = None;
        self.scheduled = None;
        self.advance(cfg);
    }

    fn start(&mut self, cfg: &Config, seed: u64, game_id: i64) {
        self.state = GameState::new(cfg.game_mode, false, Some(seed), 0, cfg.rule);
        self.begin(cfg, seed, game_id);
    }

    /// Move the engine's new mjai lines into the encoder (and the game log).
    fn drain(&mut self, cfg: &Config) -> Result<(), String> {
        let lines = std::mem::take(&mut self.state.mjai_log);
        for line in lines {
            let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| format!("bad engine json: {e}"))?;
            self.enc.push(&v).map_err(|e| format!("event encoder: {e} (event {line})"))?;
            if cfg.record_logs {
                self.game_log.push(line);
            }
        }
        // The engine mirrors every event into four per-seat logs; nobody reads them here.
        for l in self.state.mjai_log_per_player.iter_mut() {
            l.clear();
        }
        Ok(())
    }

    /// Run the engine until some seat has a decision or the game is over.
    fn advance(&mut self, cfg: &Config) {
        let mut idle_steps = 0;
        loop {
            if let Err(e) = self.drain(cfg) {
                self.error = Some(e);
                return;
            }
            if self.state.is_done {
                self.finish(cfg);
                return;
            }
            self.pending.clear();
            self.stage = Stage::Main;
            let phase = self.state.phase;
            let cur = self.state.current_player;
            for pid in self.state.active_players.clone() {
                let legal = self.state._get_legal_actions_internal(pid);
                if legal.is_empty() {
                    continue;
                }
                let set = codec::legal_set(&legal);
                if set.mask == 0 || set.keys.iter().any(|k| k.is_none()) {
                    self.error = Some(format!("seat {pid}: actions outside the Mortal-46 space: {legal:?}"));
                    return;
                }
                let drawn = if phase == Phase::WaitAct && pid == cur { self.state.drawn_tile } else { None };
                self.pending.push(Pending {
                    seat: pid,
                    legal,
                    mask: set.mask,
                    kan_mask: set.kan_mask,
                    drawn,
                    choice: None,
                    kan_tile: None,
                });
            }
            if !self.pending.is_empty() {
                self.pending.sort_by_key(|p| p.seat);
                return;
            }
            idle_steps += 1;
            if idle_steps > 8 {
                self.error = Some("engine is not done but nobody has a decision".into());
                return;
            }
            self.state.step(&HashMap::new());
            if let Some(e) = self.state.last_error.clone() {
                self.error = Some(format!("engine error on idle step: {e}"));
                return;
            }
        }
    }

    fn finish(&mut self, cfg: &Config) {
        self.pending.clear();
        self.stage = Stage::Main;
        self.final_scores = std::array::from_fn(|i| self.state.players[i].score);
        self.status = Status::DonePending;
        if cfg.record_logs {
            let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            let ok = self.game_log.iter().try_for_each(|l| {
                gz.write_all(l.as_bytes())?;
                gz.write_all(b"\n")
            });
            let bytes = ok.and_then(|_| gz.finish());
            match bytes {
                Ok(gz) => {
                    if let Some(dir) = &cfg.log_dir {
                        let path = dir.join(format!("game_{:08}_{:016x}.mjai.gz", self.game_id, self.seed));
                        if let Err(e) = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&path, &gz)) {
                            self.error = Some(format!("writing {}: {e}", path.display()));
                        }
                    }
                    self.finished_log = Some(FinishedLog { game_id: self.game_id, seed: self.seed, gz });
                }
                Err(e) => self.error = Some(format!("gzip: {e}")),
            }
        }
        self.game_log.clear();
    }

    /// Decisions currently offered (indices into `pending`).
    fn offered(&self) -> impl Iterator<Item = usize> + '_ {
        let stage = self.stage;
        self.pending
            .iter()
            .enumerate()
            .filter(move |(_, p)| stage == Stage::Main || p.choice == Some(IDX_KAN))
            .map(|(i, _)| i)
    }

    /// Apply the answers stored in `pending` (called once per step on touched slots).
    fn apply(&mut self, cfg: &Config) {
        if self.stage == Stage::Main && self.pending.iter().any(|p| p.choice == Some(IDX_KAN)) {
            self.stage = Stage::KanSelect;
            return;
        }
        if let Err(e) = self.resolve_and_step() {
            self.error = Some(e);
            return;
        }
        self.advance(cfg);
    }

    fn resolve_and_step(&mut self) -> Result<(), String> {
        let is_resp = self.state.phase == Phase::WaitResponse;
        let mut acts: HashMap<u8, Action> = HashMap::new();
        for p in &self.pending {
            let idx = p.choice.ok_or("decision without an answer")?;
            let a = codec::resolve(&p.legal, idx, p.kan_tile, p.drawn)
                .ok_or_else(|| format!("seat {}: answer {idx}/{:?} does not resolve", p.seat, p.kan_tile))?;
            acts.insert(p.seat, a.clone());
        }
        let (outs, triple) = outcomes(&self.pending, is_resp, self.state.rule.sanchaho_is_draw);
        self.state.step(&acts);
        if let Some(e) = self.state.last_error.clone() {
            return Err(format!("engine rejected a legal action: {e}"));
        }
        for (p, outcome) in self.pending.iter().zip(outs) {
            self.resolutions.push(Resolution {
                seat: p.seat,
                action: p.choice.unwrap_or(0),
                kan_tile: p.kan_tile,
                outcome,
            });
        }
        if triple.is_some() {
            self.triple_ron = triple;
        }
        Ok(())
    }
}

/// Outcome of every answered decision of one window, plus `Some(aborted)` for a three-ron resolution.
/// Mirrors the engine: ron beats calls, pon/kan beats chi, all rons are executed together (double ron), three
/// rons abort the round when the rule says so.
fn outcomes(pending: &[Pending], is_resp: bool, sanchaho_draw: bool) -> (Vec<u8>, Option<bool>) {
    if !is_resp {
        return (vec![OUT_EXECUTED; pending.len()], None);
    }
    let idx = |p: &Pending| p.choice.unwrap_or(IDX_PASS);
    let is_call = |i: u8| (IDX_CHI_LOW..=IDX_KAN).contains(&i);
    let rons = pending.iter().filter(|p| idx(p) == IDX_AGARI).count();
    if rons > 0 {
        let aborted = rons >= NP - 1 && sanchaho_draw;
        let outs = pending
            .iter()
            .map(|p| match idx(p) {
                IDX_AGARI if aborted => OUT_ABORTED,
                i if is_call(i) => OUT_PREEMPTED,
                _ => OUT_EXECUTED,
            })
            .collect();
        return (outs, (rons >= NP - 1).then_some(aborted));
    }
    // Calls: pon / kan outrank chi.
    let winner = pending
        .iter()
        .filter(|p| matches!(idx(p), IDX_PON | IDX_KAN))
        .map(|p| p.seat)
        .next()
        .or_else(|| pending.iter().find(|p| is_call(idx(p))).map(|p| p.seat));
    let outs = pending
        .iter()
        .map(|p| if is_call(idx(p)) && Some(p.seat) != winner { OUT_PREEMPTED } else { OUT_EXECUTED })
        .collect();
    (outs, None)
}

/// One CSR family of event / kyoku / outcome rows (see the module docs).
#[derive(Debug, Clone, Default)]
pub struct Streams {
    pub ev_offsets: Vec<i64>,
    pub ev: Vec<EventRow>,
    pub ky_offsets: Vec<i64>,
    pub ky: Vec<KyokuRow>,
    pub oc_offsets: Vec<i64>,
    pub oc: Vec<OutcomeRow>,
}

impl Streams {
    fn new() -> Self {
        Self { ev_offsets: vec![0], ky_offsets: vec![0], oc_offsets: vec![0], ..Default::default() }
    }
    fn close_stream(&mut self) {
        self.ev_offsets.push(self.ev.len() as i64);
        self.ky_offsets.push(self.ky.len() as i64);
        self.oc_offsets.push(self.oc.len() as i64);
    }
}

/// Everything one [`VecEnv::poll`] returns. Per-game vectors have `n_games` entries.
#[derive(Debug, Clone, Default)]
pub struct PollOut {
    pub n_games: usize,
    // Decisions (one row each), ordered by game then seat.
    pub dec_game: Vec<i32>,
    pub dec_seat: Vec<u8>,
    pub dec_mask: Vec<u64>,
    pub dec_kan_select: Vec<bool>,
    /// Perspective streams, `4 * n_games` streams (`game * 4 + seat`).
    pub streams: Streams,
    /// Omniscient streams, `n_games` streams (only when requested).
    pub omni: Option<Streams>,
    // Per game.
    pub game_id: Vec<i64>,
    /// The slot has a running game with decisions.
    pub active: Vec<bool>,
    /// The streams of this poll start a new game (first row is `start_game`; drop earlier state of the slot).
    pub new_game: Vec<bool>,
    /// The game finished; its last rows are in this poll. `final_*` are valid only where this is set.
    pub done: Vec<bool>,
    pub final_scores: Vec<[i32; 4]>,
    /// Ranks 1-4 per seat (ties broken by seat order, like RiichiEnv.ranks()).
    pub final_ranks: Vec<[u8; 4]>,
    // Resolutions of the windows resolved since the previous poll.
    pub res_game: Vec<i32>,
    pub res_seat: Vec<u8>,
    pub res_action: Vec<i16>,
    pub res_kan_tile: Vec<i16>,
    pub res_outcome: Vec<u8>,
    /// Games where three rons were answered (`triple_aborted`: the round was aborted).
    pub triple_game: Vec<i32>,
    pub triple_aborted: Vec<bool>,
    /// Nothing more will happen without an explicit `reset_game` / `start_game_from_round`.
    pub all_done: bool,
}

impl PollOut {
    pub fn n_decisions(&self) -> usize {
        self.dec_game.len()
    }
}

fn mask_row(r: &EventRow, seat: u8) -> EventRow {
    let mut r = *r;
    if r.ty == EV_TSUMO && r.actor != seat {
        r.pai = codec::TILE_NONE;
    }
    r
}

fn mask_kyoku(k: &KyokuRow, seat: u8) -> KyokuRow {
    let mut k = *k;
    for (s, hand) in k.tehais.iter_mut().enumerate() {
        if s != seat as usize {
            *hand = [codec::TILE_NONE; 13];
        }
    }
    k
}

/// The batched environment. See the module docs for the protocol.
pub struct VecEnv {
    cfg: Config,
    slots: Vec<Slot>,
    schedule: Vec<u64>,
    next_seed: usize,
    pool: rayon::ThreadPool,
    /// (slot, index into its `pending`) of the rows of the last poll.
    last_dec: Vec<(u32, u8)>,
    polled: bool,
    rng: StdRng,
    finished_logs: Vec<FinishedLog>,
}

impl VecEnv {
    pub fn new(n_games: usize, seed_schedule: Vec<u64>, mut cfg: Config) -> Result<Self, VecEnvError> {
        if n_games == 0 {
            return verr("n_games must be positive");
        }
        if cfg.game_mode > 2 {
            return verr("game_mode must be 0 (single round), 1 (east) or 2 (hanchan)");
        }
        cfg.rule.seed_mode = SeedMode::PerRound;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads.unwrap_or(0))
            .build()
            .map_err(|e| VecEnvError(format!("thread pool: {e}")))?;
        let mut env = Self {
            slots: (0..n_games).map(|_| Slot::new(&cfg)).collect(),
            cfg,
            schedule: seed_schedule,
            next_seed: 0,
            pool,
            last_dec: Vec::new(),
            polled: false,
            rng: StdRng::seed_from_u64(0),
            finished_logs: Vec::new(),
        };
        for i in 0..n_games {
            env.schedule_next(i);
        }
        env.run_scheduled();
        Ok(env)
    }

    pub fn n_games(&self) -> usize {
        self.slots.len()
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn num_threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// Seeds of the schedule not handed out yet.
    pub fn seeds_remaining(&self) -> usize {
        self.schedule.len() - self.next_seed
    }

    /// Hand the next schedule seed to slot `i` (if any).
    fn schedule_next(&mut self, i: usize) -> bool {
        if self.next_seed < self.schedule.len() {
            self.slots[i].scheduled = Some((self.schedule[self.next_seed], self.next_seed as i64));
            self.next_seed += 1;
            true
        } else {
            false
        }
    }

    fn run_scheduled(&mut self) {
        let cfg = &self.cfg;
        let slots = &mut self.slots;
        self.pool.install(|| {
            slots.par_iter_mut().for_each(|s| {
                if let Some((seed, id)) = s.scheduled.take() {
                    s.start(cfg, seed, id);
                }
            })
        });
        self.polled = false;
    }

    fn check_slot(&self, i: usize) -> Result<(), VecEnvError> {
        if i >= self.slots.len() {
            return verr(format!("game index {i} out of range (n_games = {})", self.slots.len()));
        }
        Ok(())
    }

    fn first_error(&self) -> Result<(), VecEnvError> {
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(e) = &s.error {
                return verr(format!("game {i} (seed {:#x}): {e}", s.seed));
            }
        }
        Ok(())
    }

    /// Start slot `i` over with `seed` right now, dropping any undelivered rows and results of its old game.
    /// Does not consume the schedule. Invalidates the last poll.
    pub fn reset_game(&mut self, i: usize, seed: u64) -> Result<(), VecEnvError> {
        self.check_slot(i)?;
        let cfg = self.cfg.clone();
        self.slots[i].start(&cfg, seed, -1);
        self.polled = false;
        self.slots[i].error.clone().map_or(Ok(()), verr)
    }

    /// Start slot `i` in the middle of a game: round `round_wind`/`oya`/`honba` dealt from `layout`, with the
    /// given scores and riichi sticks (what-if evaluation). Later rounds of that game (if it goes on) use the
    /// per-round walls of `seed` (default: the slot's current seed). Invalidates the last poll.
    #[allow(clippy::too_many_arguments)]
    pub fn start_game_from_round(
        &mut self,
        i: usize,
        layout: &WallLayout,
        scores: [i32; 4],
        round_wind: u8,
        oya: u8,
        honba: u8,
        kyotaku: u32,
        seed: Option<u64>,
    ) -> Result<(), VecEnvError> {
        self.check_slot(i)?;
        let cfg = self.cfg.clone();
        let s = &mut self.slots[i];
        let seed = seed.unwrap_or(s.seed);
        let mut next = GameState::new(cfg.game_mode, false, Some(seed), 0, cfg.rule);
        next.start_round(layout, scores, round_wind, oya, honba, kyotaku).map_err(VecEnvError)?;
        s.state = next;
        s.begin(&cfg, seed, -1);
        self.polled = false;
        self.slots[i].error.clone().map_or(Ok(()), verr)
    }

    /// Reset every slot that was reported finished in an earlier poll, then collect everything that happened
    /// since the previous poll. `omniscient` additionally returns the unmasked streams.
    pub fn poll(&mut self, omniscient: bool) -> Result<PollOut, VecEnvError> {
        self.first_error()?;
        // 1. Slots reported finished before get their next game (or go idle).
        for i in 0..self.slots.len() {
            if self.slots[i].status == Status::DoneReported {
                self.slots[i].status = Status::Idle;
                if self.cfg.auto_reset {
                    self.schedule_next(i);
                }
            }
        }
        self.run_scheduled();
        self.first_error()?;

        // 2. Collect.
        let n = self.slots.len();
        let mut out = PollOut { n_games: n, streams: Streams::new(), ..Default::default() };
        let mut omni = omniscient.then(Streams::new);
        self.last_dec.clear();
        for (i, s) in self.slots.iter_mut().enumerate() {
            let offered: Vec<usize> = if s.status == Status::Running { s.offered().collect() } else { Vec::new() };
            for &pi in &offered {
                let p = &s.pending[pi];
                out.dec_game.push(i as i32);
                out.dec_seat.push(p.seat);
                let kan = s.stage == Stage::KanSelect;
                out.dec_mask.push(if kan { p.kan_mask } else { p.mask });
                out.dec_kan_select.push(kan);
                self.last_dec.push((i as u32, pi as u8));
            }
            let evs = &s.enc.table.events[s.drained[0]..];
            let kys = &s.enc.table.kyoku[s.drained[1]..];
            let ocs = &s.enc.table.outcome[s.drained[2]..];
            for seat in 0..NP as u8 {
                out.streams.ev.extend(evs.iter().map(|r| mask_row(r, seat)));
                out.streams.ky.extend(kys.iter().map(|k| mask_kyoku(k, seat)));
                out.streams.oc.extend_from_slice(ocs);
                out.streams.close_stream();
            }
            if let Some(o) = omni.as_mut() {
                o.ev.extend_from_slice(evs);
                o.ky.extend_from_slice(kys);
                o.oc.extend_from_slice(ocs);
                o.close_stream();
            }
            s.drained = [s.enc.table.events.len(), s.enc.table.kyoku.len(), s.enc.table.outcome.len()];

            out.game_id.push(if s.status == Status::Idle { -1 } else { s.game_id });
            out.active.push(s.status == Status::Running);
            out.new_game.push(std::mem::take(&mut s.new_game));
            let done = s.status == Status::DonePending;
            out.done.push(done);
            out.final_scores.push(if done { s.final_scores } else { [0; 4] });
            out.final_ranks.push(if done { ranks(&s.final_scores) } else { [0; 4] });
            if done {
                s.status = Status::DoneReported;
                if let Some(l) = s.finished_log.take() {
                    self.finished_logs.push(l);
                }
            }
            for r in s.resolutions.drain(..) {
                out.res_game.push(i as i32);
                out.res_seat.push(r.seat);
                out.res_action.push(r.action as i16);
                out.res_kan_tile.push(r.kan_tile.map_or(-1, i16::from));
                out.res_outcome.push(r.outcome);
            }
            if let Some(aborted) = s.triple_ron.take() {
                out.triple_game.push(i as i32);
                out.triple_aborted.push(aborted);
            }
        }
        out.omni = omni;
        let running = self.slots.iter().any(|s| s.status == Status::Running);
        let can_restart = self.cfg.auto_reset
            && self.seeds_remaining() > 0
            && self.slots.iter().any(|s| s.status == Status::DoneReported);
        out.all_done = !running && !can_restart;
        self.polled = true;
        Ok(out)
    }

    /// Answer the decisions of the last poll, in the same order. A main-stage answer is a Mortal-46 index
    /// (0-45, within the row's mask); a kan-select answer is a tile type 0-33 within the row's mask. Nothing is
    /// applied if any answer is invalid. All games advance in parallel.
    pub fn step(&mut self, actions: &[i16]) -> Result<(), VecEnvError> {
        if !self.polled {
            return verr("step() needs a poll() first (the decisions changed since the last poll)");
        }
        if actions.len() != self.last_dec.len() {
            return verr(format!("expected {} actions (one per decision of the last poll), got {}", self.last_dec.len(), actions.len()));
        }
        for (k, (&a, &(si, pi))) in actions.iter().zip(&self.last_dec).enumerate() {
            let s = &self.slots[si as usize];
            let p = &s.pending[pi as usize];
            let (mask, what) = if s.stage == Stage::KanSelect { (p.kan_mask, "kan-select tile type") } else { (p.mask, "action") };
            if !(0..64).contains(&a) || mask >> a & 1 == 0 {
                return verr(format!(
                    "decision {k} (game {si}, seat {}): {what} {a} is not legal (mask {mask:#x})",
                    p.seat
                ));
            }
        }
        let mut touched = vec![false; self.slots.len()];
        for (&a, &(si, pi)) in actions.iter().zip(&self.last_dec) {
            let s = &mut self.slots[si as usize];
            let kan = s.stage == Stage::KanSelect;
            let p = &mut s.pending[pi as usize];
            if kan {
                p.kan_tile = Some(a as u8);
            } else {
                p.choice = Some(a as u8);
            }
            touched[si as usize] = true;
        }
        self.polled = false;
        let cfg = &self.cfg;
        let slots = &mut self.slots;
        self.pool.install(|| {
            slots.par_iter_mut().zip(touched.par_iter()).for_each(|(s, &t)| {
                if t {
                    s.apply(cfg);
                }
            })
        });
        self.first_error()
    }

    /// A uniformly random legal answer for every decision of the last poll (bit of the mask), from the
    /// internal RNG (`seed` re-seeds it first). Handy for smoke tests and benchmarks.
    pub fn random_actions(&mut self, seed: Option<u64>) -> Vec<i16> {
        if let Some(s) = seed {
            self.rng = StdRng::seed_from_u64(s);
        }
        let mut out = Vec::with_capacity(self.last_dec.len());
        for &(si, pi) in &self.last_dec {
            let s = &self.slots[si as usize];
            let p = &s.pending[pi as usize];
            let mask = if s.stage == Stage::KanSelect { p.kan_mask } else { p.mask };
            let k = self.rng.random_range(0..mask.count_ones());
            let mut m = mask;
            for _ in 0..k {
                m &= m - 1;
            }
            out.push(m.trailing_zeros() as i16);
        }
        out
    }

    /// Gzipped mjai logs of games finished since the last call (needs `record_logs`): (game_id, seed, bytes).
    pub fn pop_finished_logs(&mut self) -> Vec<(i64, u64, Vec<u8>)> {
        self.finished_logs.drain(..).map(|l| (l.game_id, l.seed, l.gz)).collect()
    }

    /// mjai lines of the running game of slot `i` so far (needs `record_logs`; empty after it finished).
    pub fn current_log(&self, i: usize) -> Result<Vec<String>, VecEnvError> {
        self.check_slot(i)?;
        if !self.cfg.record_logs {
            return verr("current_log needs record_logs=True");
        }
        Ok(self.slots[i].game_log.clone())
    }

    /// **Privileged**: the current game seed of every slot. `round_wall(seed, ..)` is deterministic, so the seed
    /// reveals every hidden hand and future draw; never feed it (or anything derived from it) to a policy.
    pub fn privileged_game_seeds(&self) -> Vec<u64> {
        self.slots.iter().map(|s| s.seed).collect()
    }

    /// Read-only view of the engine state of slot `i`.
    pub fn state(&self, i: usize) -> Result<&GameState, VecEnvError> {
        self.check_slot(i)?;
        Ok(&self.slots[i].state)
    }
}

/// Ranks 1-4 per seat; equal scores rank by seat order.
pub fn ranks(scores: &[i32; 4]) -> [u8; 4] {
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then(a.cmp(&b)));
    let mut r = [0u8; 4];
    for (rank, &seat) in order.iter().enumerate() {
        r[seat] = rank as u8 + 1;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_break_ties_by_seat() {
        assert_eq!(ranks(&[25000, 25000, 30000, 20000]), [2, 3, 1, 4]);
    }

    fn pend(seat: u8, choice: u8) -> Pending {
        Pending { seat, legal: vec![], mask: 0, kan_mask: 0, drawn: None, choice: Some(choice), kan_tile: None }
    }

    #[test]
    fn outcome_priorities() {
        // chi (seat 1) vs pon (seat 2) vs pass (seat 3)
        let (o, t) = outcomes(&[pend(1, 38), pend(2, 41), pend(3, 45)], true, true);
        assert_eq!(o, vec![OUT_PREEMPTED, OUT_EXECUTED, OUT_EXECUTED]);
        assert_eq!(t, None);
        // pon vs ron
        let (o, _) = outcomes(&[pend(1, 43), pend(2, 41)], true, true);
        assert_eq!(o, vec![OUT_EXECUTED, OUT_PREEMPTED]);
        // double ron
        let (o, t) = outcomes(&[pend(1, 43), pend(2, 43), pend(3, 45)], true, true);
        assert_eq!(o, vec![OUT_EXECUTED, OUT_EXECUTED, OUT_EXECUTED]);
        assert_eq!(t, None);
        // triple ron
        assert_eq!(outcomes(&[pend(1, 43), pend(2, 43), pend(3, 43)], true, true), (vec![OUT_ABORTED; 3], Some(true)));
        assert_eq!(outcomes(&[pend(1, 43), pend(2, 43), pend(3, 43)], true, false), (vec![OUT_EXECUTED; 3], Some(false)));
        // own turn: everything executes
        assert_eq!(outcomes(&[pend(0, 43)], false, true).0, vec![OUT_EXECUTED]);
    }
}
