// SPDX-License-Identifier: Apache-2.0
//! Live adapter: drives one [`Tokenizer`] per (game, seat) plus one omniscient tokenizer per game from
//! `VecEnv.poll(omniscient=True)` output, so that the live token streams equal the shard tokenization of the
//! finished game.
//!
//! Ordering protocol (one cycle):
//! 1. `observe(poll)`: (a) slots with `new_game` are reset (held decisions dropped); (b) the *resolutions* of the
//!    previous `step` arrive: every held decision of an EXECUTED / ABORTED resolution is pushed to the tokenizers
//!    (`push_action`, ACT token right after the decision-position token), PREEMPTED ones are dropped (no ACT token,
//!    no decision); (c) the new omniscient event rows are pushed, in order. Then the decision rows of the poll are
//!    reported with their positions: the current end of the (game, seat) sequence. A kan-select row is positioned
//!    at a *tentative* ACT_KAN (a clone of the sequence with the held kan decision pushed), because the kan answer
//!    of a response window is only resolved after the select.
//! 2. `set_actions(actions)`: the answers to the poll's decision rows are *held* (not tokenized) until their
//!    resolution arrives.
//! 3. `VecEnv.step(actions)`.
//!
//! An ABORTED ron (three simultaneous rons, sanchahou) is pushed as the ron the seat really chose, which gives the
//! shard tokenization (ACT_AGARI, target 43, ROUND_END sanchahou).

use crate::events::{EventRow, KyokuRow, OutcomeRow};
use crate::tokenizer::{ActionIn, Aux, Config, Format, TokError, Tokenizer, View};

pub const OUT_EXECUTED: u8 = 0;
pub const OUT_PREEMPTED: u8 = 1;
pub const OUT_ABORTED: u8 = 2;

/// One `VecEnv.poll(omniscient=True)` result, as plain slices / vectors.
pub struct PollIn<'a> {
    pub new_game: &'a [bool],
    pub res_game: &'a [i32],
    pub res_seat: &'a [u8],
    pub res_outcome: &'a [u8],
    pub events: Vec<EventRow>,
    pub ev_off: &'a [i64],
    pub ky: Vec<KyokuRow>,
    pub ky_off: &'a [i64],
    pub oc: Vec<OutcomeRow>,
    pub oc_off: &'a [i64],
    pub dec_game: &'a [i32],
    pub dec_seat: &'a [u8],
    pub dec_mask: &'a [u64],
    pub dec_kan_select: &'a [bool],
}

#[derive(Clone, Copy, Debug)]
struct Held {
    action: u8,
    mask: u64,
    ks: bool,
}

struct Game {
    /// 0..4 player views, 4 omniscient
    tk: Vec<Tokenizer>,
    held: [Vec<Held>; 4],
    tent: [Option<Tokenizer>; 4],
}

pub struct Live {
    aux: bool,
    rule_flags: u16,
    format: Format,
    games: Vec<Game>,
    last: Vec<(usize, u8, u64, bool)>,
}

fn fresh(aux: bool, rule_flags: u16, format: Format) -> Game {
    let mut tk: Vec<Tokenizer> = (0..4u8)
        .map(|s| Tokenizer::new(Config { view: View::Player(s), aux, rule_flags, format, tonpuusen: false }))
        .collect();
    // the omniscient view has no round format yet: it stays a game-format sequence
    tk.push(Tokenizer::new(Config { view: View::Omni, aux: false, rule_flags, format: Format::Game, tonpuusen: false }));
    Game { tk, held: Default::default(), tent: Default::default() }
}

impl Live {
    pub fn new(n_games: usize, aux: bool, rule_flags: u16) -> Self {
        Self::with_format(n_games, aux, rule_flags, Format::Game)
    }

    /// `format` applies to the player views; the omniscient view is always game format.
    pub fn with_format(n_games: usize, aux: bool, rule_flags: u16, format: Format) -> Self {
        Live { aux, rule_flags, format, games: (0..n_games).map(|_| fresh(aux, rule_flags, format)).collect(), last: vec![] }
    }

    pub fn n_games(&self) -> usize {
        self.games.len()
    }

    /// The sequence of (game, seat) (`None` = omniscient). If the seat has a kan-select decision open, this is
    /// the tentative sequence that ends with the ACT_KAN token.
    pub fn tokenizer(&self, game: usize, seat: Option<u8>) -> Result<&Tokenizer, TokError> {
        let g = self.games.get(game).ok_or_else(|| TokError(format!("bad game {game}")))?;
        Ok(match seat {
            None => &g.tk[4],
            Some(s) if s < 4 => g.tent[s as usize].as_ref().unwrap_or(&g.tk[s as usize]),
            _ => return Err(TokError("bad seat".into())),
        })
    }

    fn push_all(g: &mut Game, h: &Held, seat: u8) -> Result<(), TokError> {
        let mut a = ActionIn::new(seat, h.action);
        a.kan_select = h.ks;
        a.mask = Some(h.mask);
        for tk in g.tk.iter_mut() {
            tk.push_action(&a)?;
        }
        Ok(())
    }

    /// Consume one poll; returns the position of every decision row of the poll (index of the token the model
    /// reads its logits at, in the full untruncated sequence of that (game, seat)).
    pub fn observe(&mut self, p: &PollIn) -> Result<Vec<i32>, TokError> {
        let n = self.games.len();
        if p.new_game.len() != n || p.ev_off.len() != n + 1 {
            return Err(TokError("poll does not match the number of games".into()));
        }
        for (g, &ng) in p.new_game.iter().enumerate() {
            if ng {
                self.games[g] = fresh(self.aux, self.rule_flags, self.format);
            } else {
                self.games[g].tent = Default::default();
            }
        }
        // resolutions of the previous step
        for i in 0..p.res_game.len() {
            let g = p.res_game[i] as usize;
            if g >= n || p.new_game[g] {
                continue;
            }
            let s = p.res_seat[i];
            let held = std::mem::take(&mut self.games[g].held[s as usize]);
            if p.res_outcome[i] == OUT_PREEMPTED {
                continue;
            }
            for h in &held {
                Self::push_all(&mut self.games[g], h, s).map_err(|e| TokError(format!("game {g} seat {s}: {e}")))?;
            }
        }
        // new event rows
        for g in 0..n {
            let (e0, e1) = (p.ev_off[g] as usize, p.ev_off[g + 1] as usize);
            if e0 == e1 {
                continue;
            }
            let (mut ki, ke) = (p.ky_off[g] as usize, p.ky_off[g + 1] as usize);
            let (mut oi, oe) = (p.oc_off[g] as usize, p.oc_off[g + 1] as usize);
            for ev in &p.events[e0..e1] {
                let aux = match ev.ty {
                    crate::events::EV_START_KYOKU if ki < ke => {
                        ki += 1;
                        Aux::Kyoku(&p.ky[ki - 1])
                    }
                    crate::events::EV_HORA | crate::events::EV_RYUKYOKU if oi < oe => {
                        oi += 1;
                        Aux::Outcome(&p.oc[oi - 1])
                    }
                    _ => Aux::None,
                };
                for tk in self.games[g].tk.iter_mut() {
                    tk.push_event(ev, aux).map_err(|e| TokError(format!("game {g}: {e}")))?;
                }
            }
        }
        // decision rows
        self.last.clear();
        let mut pos = Vec::with_capacity(p.dec_game.len());
        for i in 0..p.dec_game.len() {
            let g = p.dec_game[i] as usize;
            let s = p.dec_seat[i];
            if g >= n || s > 3 {
                return Err(TokError("bad decision row".into()));
            }
            self.last.push((g, s, p.dec_mask[i], p.dec_kan_select[i]));
            let game = &mut self.games[g];
            if p.dec_kan_select[i] {
                let kan = game.held[s as usize]
                    .iter()
                    .find(|h| !h.ks && h.action == 42)
                    .copied()
                    .ok_or_else(|| TokError(format!("kan-select row of game {g} seat {s} without a held kan")))?;
                let mut t = game.tk[s as usize].clone();
                let mut a = ActionIn::new(s, 42);
                a.mask = Some(kan.mask);
                t.push_action(&a)?;
                pos.push(t.n_tokens() as i32 - 1);
                game.tent[s as usize] = Some(t);
            } else {
                pos.push(game.tk[s as usize].n_tokens() as i32 - 1);
            }
        }
        Ok(pos)
    }

    /// Hold the answers to the decision rows of the last `observe`.
    pub fn set_actions(&mut self, actions: &[i16]) -> Result<(), TokError> {
        if actions.len() != self.last.len() {
            return Err(TokError(format!("{} actions for {} decision rows", actions.len(), self.last.len())));
        }
        for (&(g, s, mask, ks), &a) in self.last.iter().zip(actions) {
            if !(0..=45).contains(&a) {
                return Err(TokError(format!("bad action {a}")));
            }
            self.games[g].held[s as usize].push(Held { action: a as u8, mask, ks });
        }
        Ok(())
    }
}
