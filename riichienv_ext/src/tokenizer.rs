// SPDX-License-Identifier: Apache-2.0
//! Streaming game tokenizer (spec: `docs/plans/tokenizer_plan.md` v4).
//!
//! A [`Tokenizer`] consumes the **omniscient** event-row stream one row at a time ([`Tokenizer::push_event`]) plus
//! our actions / decisions ([`Tokenizer::push_action`]), keeps the full private state of the game, and builds one
//! token sequence for one *view*: a player view (relative seats, only public facts reach the tokens) or the
//! omniscient view (absolute seats, everything visible).
//!
//! See the README for the token layout; the constants in [`kind`], [`flag`], [`sub`] are the wire values.

#![allow(clippy::needless_range_loop, clippy::collapsible_if, clippy::collapsible_else_if)]

use crate::codec::tile37_type;
use crate::events::*;
use crate::ladder::{self, WinCase};
use crate::shanten;
use std::fmt;

pub const NONE: u8 = 255;
/// Number of numeric features per token.
pub const NUM_F: usize = 28;
/// Hand vector length: 34 type counts (red fives included) + 3 red-five flags.
pub const HAND_N: usize = 37;
/// Width of the per-token categorical array `cat` (round format).
pub const CAT_N: usize = 10;

/// Token kinds.
pub mod kind {
    pub const GAME_START: u8 = 0;
    pub const ROUND_START: u8 = 1;
    pub const DORA: u8 = 2;
    pub const ROUND_END: u8 = 3;
    pub const REVEAL: u8 = 4;
    pub const URA: u8 = 5;
    pub const GAME_END: u8 = 6;
    pub const SELF_DRAW: u8 = 7;
    pub const OPP_TURN: u8 = 8;
    pub const OPP_DRAW: u8 = 9;
    pub const OPP_CALL: u8 = 10;
    pub const RIICHI_ACCEPTED: u8 = 11;
    pub const ACT_DISCARD: u8 = 12;
    pub const ACT_RIICHI: u8 = 13;
    pub const ACT_CHI: u8 = 14;
    pub const ACT_PON: u8 = 15;
    pub const ACT_KAN: u8 = 16;
    pub const ACT_KAN_SELECT: u8 = 17;
    pub const ACT_AGARI: u8 = 18;
    pub const ACT_RYUKYOKU: u8 = 19;
    pub const ACT_PASS: u8 = 20;
    /// round format only: one of the 4 per-seat tokens after `ROUND_START` (and after each `RIICHI_ACCEPTED`)
    pub const SEAT: u8 = 21;
    pub const COUNT: u8 = 22;
}

/// Decision class bitfield.
pub mod dec_class {
    pub const FORCED: u8 = 1 << 0;
    pub const ALL_LAST: u8 = 1 << 1;
    pub const CALL: u8 = 1 << 2;
    pub const RIICHI: u8 = 1 << 3;
    pub const PUSH_FOLD: u8 = 1 << 4;
    pub const NEAR_TENPAI: u8 = 1 << 5;
    pub const EXTRA: u8 = 1 << 6;
}

/// `flags` bits.
pub mod flag {
    pub const TSUMOGIRI: u16 = 1 << 0;
    pub const RIICHI: u16 = 1 << 1;
    pub const RINSHAN: u16 = 1 << 2;
    /// haitei (draw of the last live tile) / houtei (discard after it)
    pub const LAST_TILE: u16 = 1 << 3;
    pub const CHANKAN: u16 = 1 << 4;
    pub const TRUNCATED: u16 = 1 << 5;
    pub const AFTER_CALL: u16 = 1 << 6;
    pub const OMNISCIENT: u16 = 1 << 7;
    /// ROUND_END(nagashi mangan): bit `8 + view-seat` set for every qualifying seat.
    pub const SEAT_SHIFT: u16 = 8;
    pub const SEAT_MASK: u16 = 0xF << 8;
    /// REVEAL of a winner's hand (otherwise a tenpai hand at an exhaustive draw)
    pub const WINNER: u16 = 1 << 12;
    /// bits 12..15 of GAME_START carry the caller's rule flags (`Config::rule_flags`, masked to 0xE000)
    pub const RULE_MASK: u16 = 0xE000;
    /// round format: SEAT token refreshed after a `RIICHI_ACCEPTED` (bit 13; the rule bits only live on
    /// `GAME_START`, which the round format does not have)
    pub const UPDATE: u16 = 1 << 13;
}

/// `sub` values: ROUND_END outcome kind, ACT_CHI chi type, OPP_CALL call type.
pub mod sub {
    pub const O_TSUMO: u8 = 0;
    pub const O_RON: u8 = 1;
    pub const O_EXHAUSTIVE: u8 = 2;
    pub const O_NAGASHI: u8 = 3;
    pub const O_KYUUSHU: u8 = 4;
    pub const O_SUUFON: u8 = 5;
    pub const O_SUUCHA: u8 = 6;
    pub const O_SUUKAIKAN: u8 = 7;
    pub const O_SANCHAHOU: u8 = 8;

    pub const C_CHI: u8 = 0;
    pub const C_PON: u8 = 1;
    pub const C_DAIMINKAN: u8 = 2;
    pub const C_KAKAN: u8 = 3;
    pub const C_ANKAN: u8 = 4;
}

/// Auxiliary round-outcome classes (relative to the view seat), see `Dec::outcome`.
pub mod oclass {
    pub const OWN_TSUMO: u8 = 0;
    pub const OWN_RON: u8 = 1;
    pub const DEAL_IN: u8 = 2;
    pub const OPP_TSUMO: u8 = 3;
    pub const OPP_RON: u8 = 4;
    pub const EXH_TENPAI: u8 = 5;
    pub const EXH_NOTEN: u8 = 6;
    pub const ABORTIVE: u8 = 7;
    pub const NAGASHI_OWN: u8 = 8;
    pub const NAGASHI_OTHER: u8 = 9;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokError(pub String);
impl fmt::Display for TokError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for TokError {}
impl From<EncodeError> for TokError {
    fn from(e: EncodeError) -> Self {
        TokError(e.0)
    }
}
type Res<T = ()> = Result<T, TokError>;
fn err<T>(m: impl Into<String>) -> Res<T> {
    Err(TokError(m.into()))
}

#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub kind: u8,
    pub actor: u8,
    pub target: u8,
    pub tile: u8,
    pub tile2: u8,
    pub sub: u8,
    pub meld: [u8; 4],
    pub flags: u16,
    pub round_idx: u8,
    pub turn: u8,
    pub numeric: [u16; NUM_F],
    pub hand: [u8; HAND_N],
    pub reveal: [u8; HAND_N],
    /// per-kind small categoricals (round format only, see [`cat`]); 255 = unused
    pub cat: [u8; CAT_N],
}

impl Token {
    pub fn new(kind: u8) -> Self {
        Token {
            kind,
            actor: NONE,
            target: NONE,
            tile: NONE,
            tile2: NONE,
            sub: NONE,
            meld: [NONE; 4],
            flags: 0,
            round_idx: 0,
            turn: 0,
            numeric: [0; NUM_F],
            hand: [0; HAND_N],
            reveal: [0; HAND_N],
            cat: [NONE; CAT_N],
        }
    }
}

/// Numeric feature indices.
pub mod nf {
    pub const SCORES: usize = 0; // 4
    pub const GAPS: usize = 4; // 3
    pub const PLACE: usize = 7; // 4 (one-hot of own placement)
    pub const HONBA: usize = 11;
    pub const KYOTAKU: usize = 12;
    pub const TILES_LEFT: usize = 13;
    pub const TURN: usize = 14;
    pub const DELTAS: usize = 15; // 4
    pub const DORA: usize = 19;
    pub const AKA: usize = 20;
    pub const RANKS: usize = 21; // 4
    /// SEAT token (round format): that seat's absolute score / 1e5
    pub const SEAT_SCORE: usize = 25;
    /// SEAT token (round format): (that seat's score - ours) / 1e5, signed; 0 on our own token
    pub const SEAT_GAP: usize = 26;
}

/// `cat` slot meanings (round format). Unused slots are 255.
pub mod cat {
    // ROUND_START
    pub const HONBA: usize = 0; // 0-8 (8 = 8+)
    pub const KYOTAKU: usize = 1; // 0-8 (8 = 8+); also slot 0 of RIICHI_ACCEPTED
    pub const END_COND: usize = 2; // 0 not last, 1 all-last, 2 extension (West), 3 final extension round
    pub const DEALER_LEADING: usize = 3; // all-last and the dealer is ranked first
    pub const TONPUUSEN: usize = 4; // 0 hanchan, 1 tonpuusen
    pub const AKA: usize = 5; // red fives on (always 1)
    // SEAT
    pub const WIND: usize = 0; // seat wind 0-3 (E S W N)
    pub const DEALER: usize = 1;
    pub const FIRST_DEALER: usize = 2;
    pub const RANK: usize = 3; // 0-3 (rank 1-4)
    pub const WE_PASS: usize = 4; // 3 slots: ron off them, ron off another player, tsumo (ladder classes 0-10)
    pub const THEY_PASS: usize = 7; // 3 slots: they ron off us, ron off another player, tsumo
    // RIICHI_ACCEPTED
    pub const KYOTAKU_AFTER: usize = 0;
}

/// f32 -> IEEE half bits (round to nearest even).
pub fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = ((e as u32) << 10 | (man >> 13)) as u16;
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h
}

/// IEEE half bits -> f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

// ---------------------------------------------------------------------------------------------------------
// tile helpers
// ---------------------------------------------------------------------------------------------------------

#[inline]
fn red_idx(ty: u8) -> Option<usize> {
    match ty {
        4 => Some(34),
        13 => Some(35),
        22 => Some(36),
        _ => None,
    }
}

fn add_tile(h: &mut [u8; HAND_N], t: u8) {
    if t == NONE {
        return;
    }
    h[tile37_type(t) as usize] += 1;
    if t >= 34 {
        h[t as usize] += 1;
    }
}

fn remove_tile(h: &mut [u8; HAND_N], t: u8) -> bool {
    if t == NONE {
        return false;
    }
    let ty = tile37_type(t) as usize;
    if t >= 34 {
        if h[t as usize] == 0 {
            return false;
        }
        h[t as usize] -= 1;
        h[ty] -= 1;
        true
    } else {
        let red = red_idx(t).map_or(0, |i| h[i]);
        if h[ty] <= red {
            return false;
        }
        h[ty] -= 1;
        true
    }
}

/// Sort key: ascending type, a red five sorts before the plain five.
#[inline]
fn sort_key(t: u8) -> u16 {
    if t >= 34 {
        (tile37_type(t) as u16) * 2
    } else {
        (t as u16) * 2 + 1
    }
}

fn sorted4(tiles: &[u8]) -> [u8; 4] {
    let mut v: Vec<u8> = tiles.iter().copied().filter(|&t| t != NONE).collect();
    v.sort_by_key(|&t| sort_key(t));
    let mut out = [NONE; 4];
    for (o, t) in out.iter_mut().zip(v) {
        *o = t;
    }
    out
}

#[inline]
fn is_yaochu(ty: u8) -> bool {
    ty >= 27 || ty.is_multiple_of(9) || ty % 9 == 8
}

/// Dora tile type of an indicator (Tile37 id, red fives allowed).
pub fn dora_of(ind: u8) -> u8 {
    let t = tile37_type(ind);
    match t {
        0..=26 => (t / 9) * 9 + (t % 9 + 1) % 9,
        27..=30 => 27 + (t - 27 + 1) % 4,
        _ => 31 + (t - 31 + 1) % 3,
    }
}

fn counts34(h: &[u8; HAND_N]) -> shanten::Counts {
    let mut c = [0u8; 34];
    c.copy_from_slice(&h[..34]);
    c
}

// ---------------------------------------------------------------------------------------------------------
// public configuration / records
// ---------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// Player view of seat `s` (relative seats, public facts only).
    Player(u8),
    Omni,
}

/// Output format of a [`Tokenizer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Format {
    /// whole-game sequence (`docs/plans/tokenizer_plan.md`), the format of all trained checkpoints
    #[default]
    Game,
    /// one `ROUND_START, SEAT x4, DORA, ...` block per round (`docs/plans/round_format_plan.md`); player views only
    Round,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub view: View,
    /// compute auxiliary targets at decision positions (costs a shanten / wait computation per decision)
    pub aux: bool,
    /// caller-defined rule flags, copied (masked with `flag::RULE_MASK`) into GAME_START.flags
    pub rule_flags: u16,
    pub format: Format,
    /// round format: the game is a tonpuusen (East-only) game (changes the game-end condition / constants)
    pub tonpuusen: bool,
}

impl Config {
    pub fn player(seat: u8) -> Self {
        Config { view: View::Player(seat), aux: false, rule_flags: 0, format: Format::Game, tonpuusen: false }
    }
    pub fn omni() -> Self {
        Config { view: View::Omni, aux: false, rule_flags: 0, format: Format::Game, tonpuusen: false }
    }
    pub fn round(seat: u8) -> Self {
        Config { format: Format::Round, ..Config::player(seat) }
    }
}

/// Extra table payload of an event row.
#[derive(Clone, Copy, Debug)]
pub enum Aux<'a> {
    None,
    Kyoku(&'a KyokuRow),
    Outcome(&'a OutcomeRow),
}

/// One of our decisions / actions (see [`Tokenizer::push_action`]).
#[derive(Clone, Copy, Debug)]
pub struct ActionIn {
    pub seat: u8,
    /// Mortal-46 index, or (kan_select) the de-red tile type 0..=33
    pub action: u8,
    pub kan_select: bool,
    /// Legal mask of the decision; `None` = emit the action token but record no decision
    pub mask: Option<u64>,
    /// optional weight hint (0 = none, 2 = hard): the recorded weight is the max of this and the computed one
    pub extra_weight: u8,
    /// optional concrete meld tiles (aka-exact) for chi / pon / kan-select; otherwise derived from the hand
    pub consumed: Option<[u8; 4]>,
}

impl ActionIn {
    pub fn new(seat: u8, action: u8) -> Self {
        ActionIn { seat, action, kan_select: false, mask: None, extra_weight: 0, consumed: None }
    }
}

/// One recorded decision (our view only).
#[derive(Clone, Copy, Debug)]
pub struct Dec {
    pub pos: u32,
    pub target: u8,
    pub mask: u64,
    pub kan_select: bool,
    pub weight: u8,
    pub class: u8,
    pub opp_tenpai: [u8; 3],
    /// wait sets of the three opponents (relative order), bit i = tile type i
    pub waits: [u64; 3],
    pub shanten: i8,
    pub outcome: u8,
}

// ---------------------------------------------------------------------------------------------------------
// private state
// ---------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Meld {
    kind: u8,
    tiles: [u8; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PKind {
    Discard,
    Riichi,
    Chi,
    Pon,
    KanSelect,
    Agari,
    Ryukyoku,
}

#[derive(Clone, Copy, Debug)]
struct Pending {
    kind: PKind,
    tok: usize,
    tile: u8,
}

#[derive(Clone, Copy, Debug)]
struct PendingDraw {
    tile: u8,
    rinshan: bool,
    last: bool,
}

#[derive(Clone, Debug)]
struct OutcomeRec {
    sub: u8,
    actor: u8,
    target: u8,
    tenpai: u8,
    nagashi: u8,
}

#[derive(Clone, Debug)]
struct RevealJob {
    seat: u8,
    hand: [u8; HAND_N],
    winner: bool,
    ura: [u8; 5],
}

#[derive(Clone, Debug, Default)]
struct Round {
    active: bool,
    bakaze: u8,
    kyoku: u8,
    honba: u8,
    oya: u8,
    /// seat that was East in the first round (derived from this round's dealer and number)
    first_dealer: u8,
    round_idx: u8,
    hands: Vec<[u8; HAND_N]>,
    melds: [Vec<Meld>; 4],
    draws: u32,
    own_draws: [u32; 4],
    nagashi_ok: [bool; 4],
    riichi_declared: [bool; 4],
    riichi_accepted: [bool; 4],
    n_riichi: u32,
    kans: [u8; 4],
    n_discards: u32,
    first_discards: [u8; 4],
    any_call: bool,
    last_discard: Option<(u8, u8)>,
    last_ty: u8,
    last_actor: u8,
    /// last non-`reach_accepted` event type
    last_core_ty: u8,
    last_core_actor: u8,
    rinshan_for: Option<u8>,
    kan_ctx: Option<u8>, // winning tile of a pending robbable kan
    dora: Vec<u8>,
    ron_choices: u8,
    ron_legal: u8,
    /// the last discard was a riichi declaration
    last_discard_riichi: bool,
    /// our own pass on a window where a ron was legal: (token index, decision index)
    win_pass: Option<(usize, usize)>,
    pending_draw: [Option<PendingDraw>; 4],
    outcomes: Vec<OutcomeRec>,
    dec_start: usize,
    round_start_tok: usize,
}

/// Streaming tokenizer for one view. See the module docs.
#[derive(Clone)]
pub struct Tokenizer {
    cfg: Config,
    pub toks: Vec<Token>,
    pub hands4: Vec<[u8; 4 * HAND_N]>,
    pub decs: Vec<Dec>,
    /// token index of every ROUND_START
    pub round_starts: Vec<usize>,
    /// per round: it was won (by anyone) with ryuuiisou, judged from the winning hand (round format filter)
    pub ryuuiisou: Vec<bool>,
    r: Round,
    scores: [i32; 4],
    kyotaku: i32,
    started: bool,
    ended: bool,
    pending: Option<Pending>,
    reveals: Vec<RevealJob>,
    n_events: usize,
    n_dec_seen: u32,
}

const ALL_FALSE: [bool; 4] = [false; 4];

impl Tokenizer {
    pub fn new(cfg: Config) -> Self {
        Tokenizer {
            cfg,
            toks: Vec::with_capacity(1024),
            hands4: Vec::new(),
            decs: Vec::new(),
            round_starts: Vec::new(),
            ryuuiisou: Vec::new(),
            r: Round::default(),
            scores: [0; 4],
            kyotaku: 0,
            started: false,
            ended: false,
            pending: None,
            reveals: Vec::new(),
            n_events: 0,
            n_dec_seen: 0,
        }
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }
    pub fn view(&self) -> View {
        self.cfg.view
    }
    pub fn n_tokens(&self) -> usize {
        self.toks.len()
    }
    pub fn is_ended(&self) -> bool {
        self.ended
    }

    fn me(&self) -> Option<u8> {
        match self.cfg.view {
            View::Player(s) => Some(s),
            View::Omni => None,
        }
    }
    fn omni(&self) -> bool {
        matches!(self.cfg.view, View::Omni)
    }
    #[inline]
    fn rel(&self, seat: u8) -> u8 {
        match self.cfg.view {
            View::Player(s) if seat != NONE => (seat + 4 - s) % 4,
            _ => seat,
        }
    }
    /// view order index -> absolute seat
    #[inline]
    fn abs_of(&self, i: usize) -> usize {
        match self.cfg.view {
            View::Player(s) => (s as usize + i) % 4,
            View::Omni => i,
        }
    }

    fn tiles_left(&self) -> i32 {
        70 - self.r.draws as i32
    }

    fn ranks(&self) -> [u8; 4] {
        let mut out = [0u8; 4];
        for i in 0..4 {
            let mut r = 0;
            for j in 0..4 {
                if self.scores[j] > self.scores[i] || (self.scores[j] == self.scores[i] && j < i) {
                    r += 1;
                }
            }
            out[i] = r;
        }
        out
    }

    /// ranks (0 = first) with ties broken by first-dealer seat order
    fn ranks_fd(&self, scores: &[i32; 4]) -> [u8; 4] {
        let fd = self.r.first_dealer as usize;
        let mut out = [0u8; 4];
        for i in 0..4 {
            for j in 0..4 {
                if scores[j] > scores[i] || (scores[j] == scores[i] && (j + 4 - fd) % 4 < (i + 4 - fd) % 4) {
                    out[i] += 1;
                }
            }
        }
        out
    }

    fn round_fmt(&self) -> bool {
        self.cfg.format == Format::Round
    }

    /// Round format: the 4 SEAT tokens (view order: self, right, across, left) from the current standings.
    fn emit_seats(&mut self, update: bool) {
        let me = self.me().unwrap_or(0) as usize;
        let ranks = self.ranks_fd(&self.scores);
        let table = ladder::Table {
            scores: self.scores,
            dealer: self.r.oya,
            first_dealer: self.r.first_dealer,
            honba: self.r.honba as i32,
            kyotaku: self.kyotaku,
        };
        for i in 0..4 {
            let o = self.abs_of(i);
            let mut t = Token::new(kind::SEAT);
            t.actor = i as u8;
            if update {
                t.flags |= flag::UPDATE;
            }
            t.cat[cat::WIND] = ((o + 4 - self.r.oya as usize) % 4) as u8;
            t.cat[cat::DEALER] = (o == self.r.oya as usize) as u8;
            t.cat[cat::FIRST_DEALER] = (o == self.r.first_dealer as usize) as u8;
            t.cat[cat::RANK] = ranks[o];
            if i > 0 {
                for (c, case) in [WinCase::RonOffVictim, WinCase::RonOffOther, WinCase::Tsumo].into_iter().enumerate() {
                    t.cat[cat::WE_PASS + c] = ladder::ladder_class(&table, me, o, case);
                    t.cat[cat::THEY_PASS + c] = ladder::ladder_class(&table, o, me, case);
                }
            }
            let mut n = [0f32; NUM_F];
            n[nf::SEAT_SCORE] = self.scores[o] as f32 / 1e5;
            n[nf::SEAT_GAP] = (self.scores[o] - self.scores[me]) as f32 / 1e5;
            self.push_tok(t, Some(n));
        }
    }

    fn dora_counts(&self, seat: u8) -> (u32, u32) {
        let h = &self.r.hands[seat as usize];
        let mut dora = 0u32;
        for &ind in &self.r.dora {
            let d = dora_of(ind) as usize;
            dora += h[d] as u32;
            for m in &self.r.melds[seat as usize] {
                for &t in m.tiles.iter().filter(|&&t| t != NONE) {
                    if tile37_type(t) as usize == d {
                        dora += 1;
                    }
                }
            }
        }
        let mut aka = (h[34] + h[35] + h[36]) as u32;
        for m in &self.r.melds[seat as usize] {
            aka += m.tiles.iter().filter(|&&t| t >= 34 && t != NONE).count() as u32;
        }
        (dora, aka)
    }

    /// Fill the in-round numeric features (tiles left, turn, dora counts).
    fn num_inround(&self, n: &mut [f32; NUM_F]) {
        n[nf::TILES_LEFT] = self.tiles_left() as f32 / 70.0;
        n[nf::TURN] = self.turn_value() as f32 / 18.0;
        if let Some(s) = self.me() {
            let (d, a) = self.dora_counts(s);
            n[nf::DORA] = d as f32;
            n[nf::AKA] = a as f32;
        }
    }

    fn turn_value(&self) -> u8 {
        let t = match self.cfg.view {
            View::Player(s) => self.r.own_draws[s as usize],
            View::Omni => self.r.draws / 4,
        };
        t.min(25) as u8
    }

    /// score block: scores (view order), gaps, own placement one-hot, ranks
    fn num_scores(&self, n: &mut [f32; NUM_F]) {
        for i in 0..4 {
            n[nf::SCORES + i] = self.scores[self.abs_of(i)] as f32 / 1e5;
        }
        let ranks = self.ranks();
        for i in 0..4 {
            n[nf::RANKS + i] = ranks[self.abs_of(i)] as f32 / 3.0;
        }
        if let Some(s) = self.me() {
            for i in 1..4 {
                n[nf::GAPS + i - 1] = (self.scores[s as usize] - self.scores[self.abs_of(i)]) as f32 / 1e5;
            }
            n[nf::PLACE + ranks[s as usize] as usize] = 1.0;
        }
    }

    fn push_tok(&mut self, mut t: Token, num: Option<[f32; NUM_F]>) -> usize {
        t.round_idx = self.r.round_idx;
        t.turn = if t.kind == kind::GAME_START || t.kind == kind::GAME_END { 0 } else { self.turn_value() };
        if let Some(n) = num {
            for i in 0..NUM_F {
                t.numeric[i] = f16_bits(n[i]);
            }
        }
        match self.cfg.view {
            View::Player(s) => {
                let no_hand = t.kind == kind::GAME_START
                    || (self.round_fmt() && (t.kind == kind::ROUND_START || t.kind == kind::SEAT));
                if !no_hand {
                    t.hand = self.r.hands[s as usize];
                }
            }
            View::Omni => {
                let mut h = [0u8; 4 * HAND_N];
                if t.kind != kind::GAME_START {
                    for s in 0..4 {
                        h[s * HAND_N..(s + 1) * HAND_N].copy_from_slice(&self.r.hands[s]);
                    }
                }
                self.hands4.push(h);
            }
        }
        self.toks.push(t);
        self.toks.len() - 1
    }

    fn emit_inround(&mut self, t: Token) -> usize {
        let mut n = [0f32; NUM_F];
        self.num_inround(&mut n);
        self.push_tok(t, Some(n))
    }

    // -----------------------------------------------------------------------------------------------------
    // events
    // -----------------------------------------------------------------------------------------------------

    /// Consume one omniscient event row (plus its kyoku / outcome table payload for `start_kyoku`, `hora`,
    /// `ryukyoku`).
    pub fn push_event(&mut self, ev: &EventRow, aux: Aux<'_>) -> Res {
        if self.ended {
            return err("event after end_game");
        }
        let idx = self.n_events;
        self.n_events += 1;
        let ty = ev.ty;
        let needs_actor = matches!(
            ty,
            EV_TSUMO | EV_DAHAI | EV_CHI | EV_PON | EV_DAIMINKAN | EV_KAKAN | EV_ANKAN | EV_REACH | EV_REACH_ACCEPTED | EV_HORA
        );
        if needs_actor && ev.actor > 3 {
            return err(format!("event {idx}: bad actor {}", ev.actor));
        }
        if matches!(ty, EV_CHI | EV_PON | EV_DAIMINKAN | EV_HORA) && ev.target > 3 {
            return err(format!("event {idx}: bad target {}", ev.target));
        }
        if ty != EV_START_GAME && !self.started {
            return err("first event must be start_game");
        }
        if ty != EV_START_GAME && ty != EV_START_KYOKU && ty != EV_END_GAME && !self.r.active {
            return err(format!("event {idx} (type {ty}) outside a round"));
        }
        // the robbable-kan context lives until the next non-hora event
        if ty != EV_HORA {
            self.r.kan_ctx = None;
        }
        // an unexecuted decision of ours (anything but a pass / agari) must not survive these events
        if matches!(ty, EV_TSUMO | EV_DAHAI | EV_START_KYOKU | EV_END_KYOKU | EV_END_GAME) {
            if let Some(p) = self.pending {
                let ok = p.kind == PKind::Agari
                    || (p.kind == PKind::Discard && ty == EV_DAHAI && Some(ev.actor) == self.me());
                if !ok {
                    return err(format!("event {idx}: action {:?} of ours was never executed", p.kind));
                }
            }
        }
        // buffered opponent draws: only a `reach` / `dahai` of the same actor keeps them pending
        let keeps = |ty: u8, a: u8, who: u8| (ty == EV_REACH || ty == EV_DAHAI) && a == who;
        for s in 0..4u8 {
            if self.r.pending_draw[s as usize].is_some() && !keeps(ty, ev.actor, s) {
                self.flush_draw(s);
            }
        }
        match ty {
            EV_START_GAME => self.on_start_game()?,
            EV_START_KYOKU => {
                let Aux::Kyoku(k) = aux else { return err("start_kyoku needs a kyoku row") };
                self.on_start_kyoku(k)?;
            }
            EV_TSUMO => self.on_tsumo(ev)?,
            EV_DAHAI => self.on_dahai(ev)?,
            EV_REACH => self.on_reach(ev)?,
            EV_REACH_ACCEPTED => self.on_reach_accepted(ev)?,
            EV_CHI | EV_PON | EV_DAIMINKAN | EV_KAKAN | EV_ANKAN => self.on_call(ev)?,
            EV_DORA => self.on_dora(ev),
            EV_HORA => {
                let Aux::Outcome(o) = aux else { return err("hora needs an outcome row") };
                self.on_hora(ev, o)?;
            }
            EV_RYUKYOKU => {
                let Aux::Outcome(o) = aux else { return err("ryukyoku needs an outcome row") };
                self.on_ryukyoku(o)?;
            }
            EV_END_KYOKU => self.on_end_kyoku()?,
            EV_END_GAME => self.on_end_game()?,
            _ => return err(format!("bad event type {ty}")),
        }
        if ty != EV_START_GAME && ty != EV_START_KYOKU && ty != EV_END_GAME {
            self.r.last_ty = ty;
            self.r.last_actor = ev.actor;
            if ty != EV_REACH_ACCEPTED {
                self.r.last_core_ty = ty;
                self.r.last_core_actor = ev.actor;
            }
        }
        Ok(())
    }

    fn flush_draw(&mut self, s: u8) {
        if let Some(d) = self.r.pending_draw[s as usize].take() {
            let mut t = Token::new(kind::OPP_DRAW);
            t.actor = self.rel(s);
            t.tile = if self.omni() { d.tile } else { NONE };
            if d.rinshan {
                t.flags |= flag::RINSHAN;
            }
            if d.last {
                t.flags |= flag::LAST_TILE;
            }
            self.emit_inround(t);
        }
    }

    fn on_start_game(&mut self) -> Res {
        self.started = true;
        if self.round_fmt() {
            if self.omni() {
                // TODO(critic): the omniscient round format (absolute seats, a value per seat) is later work
                return err("the round format has no omniscient view yet");
            }
            return Ok(()); // no GAME_START token
        }
        let mut t = Token::new(kind::GAME_START);
        match self.cfg.view {
            View::Player(s) => t.actor = s,
            View::Omni => t.flags |= flag::OMNISCIENT,
        }
        t.flags |= self.cfg.rule_flags & flag::RULE_MASK;
        self.push_tok(t, None);
        Ok(())
    }

    fn on_start_kyoku(&mut self, k: &KyokuRow) -> Res {
        if !self.reveals.is_empty() {
            self.flush_reveals();
        }
        let mut r = Round { active: true, hands: vec![[0u8; HAND_N]; 4], ..Default::default() };
        r.bakaze = k.bakaze;
        r.kyoku = k.kyoku;
        r.honba = k.honba;
        r.oya = k.oya;
        r.first_dealer = ((k.oya as i32 - (k.kyoku.max(1) as i32 - 1)).rem_euclid(4)) as u8;
        r.round_idx = (k.bakaze * 4 + k.kyoku.saturating_sub(1)).min(15);
        for s in 0..4 {
            for &t in &k.tehais[s] {
                add_tile(&mut r.hands[s], t);
            }
            r.nagashi_ok[s] = true;
        }
        r.first_discards = [NONE; 4];
        r.last_core_ty = EV_START_KYOKU;
        r.last_ty = EV_START_KYOKU;
        r.last_actor = NONE;
        r.last_core_actor = NONE;
        r.dora = vec![k.dora_marker];
        r.dec_start = self.decs.len();
        self.scores = k.scores;
        self.kyotaku = k.kyotaku as i32;
        self.r = r;
        self.pending = None;
        self.ryuuiisou.push(false);
        if self.round_fmt() {
            return self.start_round_format(k);
        }
        let mut t = Token::new(kind::ROUND_START);
        t.actor = self.rel(k.oya);
        if let Some(s) = self.me() {
            t.target = (s + 4 - k.oya) % 4; // own seat wind
        }
        t.tile = k.dora_marker;
        let mut n = [0f32; NUM_F];
        self.num_scores(&mut n);
        n[nf::HONBA] = k.honba as f32 / 10.0;
        n[nf::KYOTAKU] = k.kyotaku as f32 / 10.0;
        self.num_inround(&mut n);
        // flags: bakaze in bits 8..9 would clash; bakaze / kyoku are recovered from round_idx
        self.r.round_start_tok = self.toks.len();
        let i = self.push_tok(t, Some(n));
        self.round_starts.push(i);
        Ok(())
    }

    /// Round format: `ROUND_START, SEAT x4, DORA(first indicator)`.
    fn start_round_format(&mut self, k: &KyokuRow) -> Res {
        let ranks = self.ranks_fd(&self.scores);
        let base = if self.cfg.tonpuusen { 0 } else { 1 }; // wind of the last regular round
        let end_cond = if k.bakaze < base || (k.bakaze == base && k.kyoku < 4) {
            0
        } else if k.bakaze == base {
            1
        } else if k.bakaze == base + 1 && k.kyoku < 4 {
            2
        } else {
            3
        };
        let mut t = Token::new(kind::ROUND_START);
        t.cat[cat::HONBA] = k.honba.min(8);
        t.cat[cat::KYOTAKU] = (k.kyotaku as i32).clamp(0, 8) as u8;
        t.cat[cat::END_COND] = end_cond;
        t.cat[cat::DEALER_LEADING] = (end_cond == 1 && ranks[k.oya as usize] == 0) as u8;
        t.cat[cat::TONPUUSEN] = self.cfg.tonpuusen as u8;
        t.cat[cat::AKA] = 1;
        self.r.round_start_tok = self.toks.len();
        let i = self.push_tok(t, None);
        self.round_starts.push(i);
        self.emit_seats(false);
        let mut d = Token::new(kind::DORA);
        d.tile = k.dora_marker;
        self.emit_inround(d);
        Ok(())
    }

    fn on_tsumo(&mut self, ev: &EventRow) -> Res {
        let a = ev.actor;
        let au = a as usize;
        self.r.draws += 1;
        self.r.own_draws[au] += 1;
        add_tile(&mut self.r.hands[au], ev.pai);
        let rinshan = self.r.rinshan_for == Some(a);
        self.r.rinshan_for = None;
        let last = self.tiles_left() == 0;
        if self.me() == Some(a) {
            if ev.pai == NONE {
                return err("own tsumo without a tile");
            }
            let mut t = Token::new(kind::SELF_DRAW);
            t.tile = ev.pai;
            if rinshan {
                t.flags |= flag::RINSHAN;
            }
            if last {
                t.flags |= flag::LAST_TILE;
            }
            self.emit_inround(t);
        } else {
            self.r.pending_draw[au] = Some(PendingDraw { tile: ev.pai, rinshan, last });
        }
        Ok(())
    }

    fn strict_remove(&mut self, seat: u8, tile: u8, what: &str) -> Res {
        let ok = remove_tile(&mut self.r.hands[seat as usize], tile);
        if !ok && (self.omni() || self.me() == Some(seat)) {
            return err(format!("{what}: seat {seat} does not hold tile {tile}"));
        }
        Ok(())
    }

    fn on_dahai(&mut self, ev: &EventRow) -> Res {
        let a = ev.actor;
        let au = a as usize;
        self.strict_remove(a, ev.pai, "dahai")?;
        let ty = tile37_type(ev.pai);
        let riichi = std::mem::take(&mut self.r.riichi_declared[au]);
        if !is_yaochu(ty) {
            self.r.nagashi_ok[au] = false;
        }
        if self.r.n_discards < 4 {
            self.r.first_discards[self.r.n_discards as usize] = ty;
        }
        self.r.n_discards += 1;
        self.r.last_discard = Some((a, ev.pai));
        self.r.ron_choices = 0;
        self.r.ron_legal = 0;
        self.r.last_discard_riichi = riichi;
        self.r.win_pass = None;
        let last_tile = self.tiles_left() == 0;
        if self.me() == Some(a) {
            // our own discard: confirm / patch the ACT_DISCARD of the decision (or synthesize it)
            let hand = self.r.hands[au];
            let mut fl = 0u16;
            if ev.flags & 1 == 1 {
                fl |= flag::TSUMOGIRI;
            }
            if riichi {
                fl |= flag::RIICHI;
            }
            if last_tile {
                fl |= flag::LAST_TILE;
            }
            match self.pending.take() {
                Some(p) if p.kind == PKind::Discard => {
                    if p.tile != ev.pai {
                        return err(format!("decision discards {} but the log discards {}", p.tile, ev.pai));
                    }
                    let t = &mut self.toks[p.tok];
                    t.flags = fl;
                    t.hand = hand;
                }
                None => {
                    let mut t = Token::new(kind::ACT_DISCARD);
                    t.tile = ev.pai;
                    t.flags = fl;
                    self.emit_inround(t);
                }
                Some(p) => return err(format!("dahai while action {:?} is pending", p.kind)),
            }
        } else {
            let pd = self.r.pending_draw[au].take();
            let mut t = Token::new(kind::OPP_TURN);
            t.actor = self.rel(a);
            t.tile = ev.pai;
            if ev.flags & 1 == 1 {
                t.flags |= flag::TSUMOGIRI;
            }
            if riichi {
                t.flags |= flag::RIICHI;
            }
            match pd {
                Some(d) => {
                    if self.omni() {
                        t.tile2 = d.tile;
                    }
                    if d.rinshan {
                        t.flags |= flag::RINSHAN;
                    }
                    if d.last {
                        t.flags |= flag::LAST_TILE;
                    }
                }
                None => {
                    if matches!(self.r.last_ty, EV_CHI | EV_PON) && self.r.last_actor == a {
                        t.flags |= flag::AFTER_CALL;
                    }
                    if last_tile {
                        t.flags |= flag::LAST_TILE;
                    }
                }
            }
            self.emit_inround(t);
        }
        Ok(())
    }

    fn on_reach(&mut self, ev: &EventRow) -> Res {
        let a = ev.actor;
        self.r.riichi_declared[a as usize] = true;
        if self.me() == Some(a) {
            match self.pending.take() {
                Some(p) if p.kind == PKind::Riichi => {}
                None => {
                    self.emit_inround(Token::new(kind::ACT_RIICHI));
                }
                Some(p) => return err(format!("reach while action {:?} is pending", p.kind)),
            }
        }
        Ok(())
    }

    fn on_reach_accepted(&mut self, ev: &EventRow) -> Res {
        let a = ev.actor as usize;
        self.r.riichi_accepted[a] = true;
        self.r.n_riichi += 1;
        self.scores[a] -= 1000;
        self.kyotaku += 1;
        let mut t = Token::new(kind::RIICHI_ACCEPTED);
        t.actor = self.rel(ev.actor);
        if self.round_fmt() {
            t.cat[cat::KYOTAKU_AFTER] = self.kyotaku.clamp(0, 8) as u8;
            self.emit_inround(t);
            self.emit_seats(true);
            return Ok(());
        }
        let mut n = [0f32; NUM_F];
        self.num_scores(&mut n);
        self.num_inround(&mut n);
        n[nf::KYOTAKU] = self.kyotaku as f32 / 10.0;
        self.push_tok(t, Some(n));
        Ok(())
    }

    fn on_dora(&mut self, ev: &EventRow) {
        self.r.dora.push(ev.pai);
        let mut t = Token::new(kind::DORA);
        t.tile = ev.pai;
        self.emit_inround(t);
    }

    fn on_call(&mut self, ev: &EventRow) -> Res {
        let a = ev.actor;
        let au = a as usize;
        let cons: Vec<u8> = ev.consumed.iter().copied().filter(|&t| t != NONE).collect();
        let (call, tile, meld_tiles): (u8, u8, [u8; 4]);
        match ev.ty {
            EV_CHI | EV_PON | EV_DAIMINKAN => {
                let want = if ev.ty == EV_DAIMINKAN { 3 } else { 2 };
                if cons.len() != want {
                    return err(format!("call with {} consumed tiles", cons.len()));
                }
                for &c in &cons {
                    self.strict_remove(a, c, "call")?;
                }
                let t = ev.target as usize;
                if t < 4 {
                    self.r.nagashi_ok[t] = false;
                }
                self.r.any_call = true;
                self.r.last_discard = None;
                call = match ev.ty {
                    EV_CHI => sub::C_CHI,
                    EV_PON => sub::C_PON,
                    _ => sub::C_DAIMINKAN,
                };
                tile = ev.pai;
                meld_tiles = sorted4(&cons);
                let mut all = cons.clone();
                all.push(ev.pai);
                self.r.melds[au].push(Meld { kind: call, tiles: sorted4(&all) });
                if ev.ty == EV_DAIMINKAN {
                    self.r.kans[au] += 1;
                    self.r.rinshan_for = Some(a);
                }
            }
            EV_KAKAN => {
                if cons.len() != 3 {
                    return err("kakan needs the 3 tiles of the pon");
                }
                self.strict_remove(a, ev.pai, "kakan")?;
                call = sub::C_KAKAN;
                tile = ev.pai;
                meld_tiles = sorted4(&cons);
                let ty = tile37_type(ev.pai);
                let mut all = cons.clone();
                all.push(ev.pai);
                let slot = self.r.melds[au]
                    .iter()
                    .position(|m| m.kind == sub::C_PON && m.tiles[0] != NONE && tile37_type(m.tiles[0]) == ty);
                let nm = Meld { kind: sub::C_KAKAN, tiles: sorted4(&all) };
                match slot {
                    Some(i) => self.r.melds[au][i] = nm,
                    None => self.r.melds[au].push(nm),
                }
                self.r.kans[au] += 1;
                self.r.rinshan_for = Some(a);
                self.r.kan_ctx = Some(ev.pai);
            }
            _ => {
                if cons.len() != 4 {
                    return err("ankan needs 4 tiles");
                }
                for &c in &cons {
                    self.strict_remove(a, c, "ankan")?;
                }
                call = sub::C_ANKAN;
                tile = tile37_type(cons[0]);
                meld_tiles = sorted4(&cons);
                self.r.melds[au].push(Meld { kind: sub::C_ANKAN, tiles: sorted4(&cons) });
                self.r.kans[au] += 1;
                self.r.rinshan_for = Some(a);
                self.r.kan_ctx = Some(tile);
            }
        }
        if self.omni() || self.me() != Some(a) {
            let mut t = Token::new(kind::OPP_CALL);
            t.actor = self.rel(a);
            t.target = if matches!(ev.ty, EV_CHI | EV_PON | EV_DAIMINKAN) { self.rel(ev.target) } else { NONE };
            t.tile = tile;
            t.sub = call;
            t.meld = meld_tiles;
            self.emit_inround(t);
            return Ok(());
        }
        // our own call: confirm / patch the action tokens of the decision (or synthesize them)
        let hand = self.r.hands[au];
        let want = match ev.ty {
            EV_CHI => Some(PKind::Chi),
            EV_PON => Some(PKind::Pon),
            _ => Some(PKind::KanSelect),
        };
        match self.pending.take() {
            Some(p) if Some(p.kind) == want => {
                let t = &mut self.toks[p.tok];
                // ACT_KAN_SELECT carries the de-aka type (the policy target); the exact tiles are in `meld`
                t.tile = if p.kind == PKind::KanSelect { tile37_type(tile) } else { tile };
                t.meld = meld_tiles;
                t.hand = hand;
                if p.kind == PKind::KanSelect {
                    t.sub = call;
                } else if p.kind == PKind::Chi {
                    t.sub = chi_type(ev.pai, &cons);
                }
                if self.round_fmt() {
                    // round format: our call of a riichi discard is followed by the `RIICHI_ACCEPTED` event row
                    // *before* this call row, so that token was pushed with the pre-call hand; every token's hand is
                    // the hand after the events up to and including it, so refresh it (the game format keeps its
                    // historical bytes)
                    for j in p.tok + 1..self.toks.len() {
                        if self.toks[j].kind == kind::RIICHI_ACCEPTED {
                            self.toks[j].hand = hand;
                        }
                    }
                }
            }
            Some(p) => return err(format!("call row while action {:?} is pending", p.kind)),
            None => {
                let (k, s) = match ev.ty {
                    EV_CHI => (kind::ACT_CHI, chi_type(ev.pai, &cons)),
                    EV_PON => (kind::ACT_PON, NONE),
                    _ => (kind::ACT_KAN_SELECT, call),
                };
                if k == kind::ACT_KAN_SELECT {
                    self.emit_inround(Token::new(kind::ACT_KAN));
                }
                let mut t = Token::new(k);
                t.tile = if k == kind::ACT_KAN_SELECT { tile37_type(tile) } else { tile };
                t.meld = meld_tiles;
                t.sub = s;
                self.emit_inround(t);
            }
        }
        Ok(())
    }

    fn on_hora(&mut self, ev: &EventRow, o: &OutcomeRow) -> Res {
        let a = ev.actor;
        let tsumo = ev.target == a;
        let chankan = !tsumo && self.r.kan_ctx.is_some();
        // our own agari
        if self.me() == Some(a) {
            match self.pending.take() {
                Some(p) if p.kind == PKind::Agari => {}
                None => {
                    let mut t = Token::new(kind::ACT_AGARI);
                    if chankan {
                        t.flags |= flag::CHANKAN;
                    }
                    self.emit_inround(t);
                }
                Some(p) => return err(format!("hora while action {:?} is pending", p.kind)),
            }
        } else if let Some(p) = self.pending {
            if p.kind != PKind::Agari {
                return err("hora while an action is pending");
            }
        }
        // reveal job (winner's hand; the winning tile of a ron is added)
        let mut h = self.r.hands[a as usize];
        if !tsumo {
            let win = match self.r.kan_ctx {
                Some(t) => Some(t),
                None => self.r.last_discard.map(|d| d.1),
            };
            if let Some(w) = win {
                add_tile(&mut h, w);
            }
        }
        if self.all_green(&h, a as usize) {
            *self.ryuuiisou.last_mut().unwrap() = true;
        }
        if !self.round_fmt() {
            self.reveals.push(RevealJob { seat: a, hand: h, winner: true, ura: o.ura });
        }
        // outcome
        for i in 0..4 {
            self.scores[i] += o.deltas[i];
        }
        self.kyotaku = 0;
        self.r.outcomes.push(OutcomeRec {
            sub: if tsumo { sub::O_TSUMO } else { sub::O_RON },
            actor: a,
            target: ev.target,
            tenpai: 0,
            nagashi: 0,
        });
        if self.round_fmt() {
            return Ok(()); // no ROUND_END token
        }
        let mut t = Token::new(kind::ROUND_END);
        t.actor = self.rel(a);
        t.target = self.rel(ev.target);
        t.sub = if tsumo { sub::O_TSUMO } else { sub::O_RON };
        if chankan {
            t.flags |= flag::CHANKAN;
        }
        self.emit_round_end(t, &o.deltas);
        Ok(())
    }

    /// Every tile of the winning hand (concealed + melds) is one of 2s 3s 4s 6s 8s / green dragon.
    fn all_green(&self, hand: &[u8; HAND_N], seat: usize) -> bool {
        const GREEN: [u8; 6] = [19, 20, 21, 23, 25, 32];
        let ok = |ty: u8| GREEN.contains(&ty);
        (0..34u8).all(|ty| hand[ty as usize] == 0 || ok(ty))
            && self.r.melds[seat].iter().all(|m| m.tiles.iter().filter(|&&t| t != NONE).all(|&t| ok(tile37_type(t))))
    }

    fn emit_round_end(&mut self, t: Token, deltas: &[i32; 4]) {
        let mut n = [0f32; NUM_F];
        self.num_scores(&mut n);
        n[nf::HONBA] = self.r.honba as f32 / 10.0;
        n[nf::KYOTAKU] = self.kyotaku as f32 / 10.0;
        for i in 0..4 {
            n[nf::DELTAS + i] = deltas[self.abs_of(i)] as f32 / 1e5;
        }
        self.push_tok(t, Some(n));
    }

    fn tenpai_mask(&self, deltas: &[i32; 4]) -> u8 {
        // Public truth first: noten payments. Only an all-zero payment is ambiguous (nobody / everybody).
        if deltas.iter().any(|&d| d != 0) {
            let mut m = 0u8;
            for s in 0..4 {
                if deltas[s] > 0 {
                    m |= 1 << s;
                }
            }
            return m;
        }
        let mut m = 0u8;
        for s in 0..4 {
            if self.is_tenpai(s) {
                m |= 1 << s;
            }
        }
        if m == 0xF { 0xF } else { 0 }
    }

    fn is_tenpai(&self, s: usize) -> bool {
        let h = &self.r.hands[s];
        let n: u32 = h[..34].iter().map(|&x| x as u32).sum();
        n % 3 == 1 && shanten::shanten(&counts34(h), self.r.melds[s].len()) == 0
    }

    fn on_ryukyoku(&mut self, o: &OutcomeRow) -> Res {
        let r = &self.r;
        let (sub_k, actor) = if r.last_core_ty == EV_TSUMO {
            (sub::O_KYUUSHU, r.last_core_actor)
        } else if r.last_ty == EV_REACH_ACCEPTED && r.n_riichi == 4 {
            (sub::O_SUUCHA, NONE)
        } else if r.last_core_ty == EV_DAHAI {
            let kan_players = r.kans.iter().filter(|&&k| k > 0).count();
            let n_kans: u32 = r.kans.iter().map(|&k| k as u32).sum();
            // Precedence: three *chosen* rons (live) > reasons deterministic from public state (4th riichi,
            // suufon renda, suukaikan) > the shard inference "three legal rons + abort = sanchahou" (only when
            // nothing else explains the abort) > exhaustive. A last discard that three seats could ron and all
            // passed is exhaustive: that shows in the payments (sanchahou pays nothing; with 1-3 tenpai seats noten
            // payments flow; with 4 tenpai the payments are zero too, but then the discarder is tenpai as well).
            let suufon = r.n_discards == 4
                && !r.any_call
                && r.first_discards[0] >= 27
                && r.first_discards[0] <= 30
                && r.first_discards.iter().all(|&t| t == r.first_discards[0]);
            let legal3_is_exhaustive = self.tiles_left() == 0
                && (o.deltas.iter().any(|&d| d != 0) || (0..4).all(|s| self.is_tenpai(s)));
            if r.ron_choices.count_ones() == 3 {
                (sub::O_SANCHAHOU, NONE)
            } else if r.last_discard_riichi && r.n_riichi == 3 {
                // the 4th riichi declaration (no reach_accepted row is logged for it)
                (sub::O_SUUCHA, NONE)
            } else if suufon {
                (sub::O_SUUFON, NONE)
            } else if n_kans == 4 && kan_players >= 2 {
                (sub::O_SUUKAIKAN, NONE)
            } else if r.ron_legal.count_ones() == 3 && !legal3_is_exhaustive {
                (sub::O_SANCHAHOU, NONE)
            } else if self.tiles_left() == 0 {
                (sub::O_EXHAUSTIVE, NONE)
            } else {
                return err(format!(
                    "unclassifiable ryukyoku after dahai (draws {}, discards {}, kans {:?})",
                    r.draws, r.n_discards, r.kans
                ));
            }
        } else {
            return err(format!("unclassifiable ryukyoku after event type {}", r.last_ty));
        };
        let mut sub_k = sub_k;
        if sub_k == sub::O_SANCHAHOU {
            // The shard labels the three ron-capable seats' choice as `pass` (the log has no hora rows), but an
            // abort with three legal rons means all three declared ron: rewrite our own pass accordingly.
            if let Some((tok, dec)) = self.r.win_pass.take() {
                self.toks[tok].kind = kind::ACT_AGARI;
                if dec != usize::MAX {
                    self.decs[dec].target = 43;
                }
            }
        }
        let mut nagashi = 0u8;
        let mut tenpai = 0u8;
        if sub_k == sub::O_EXHAUSTIVE {
            for s in 0..4 {
                if self.r.nagashi_ok[s] && self.r.n_discards > 0 {
                    nagashi |= 1 << s;
                }
            }
            if nagashi != 0 {
                sub_k = sub::O_NAGASHI;
            } else {
                tenpai = self.tenpai_mask(&o.deltas);
            }
        }
        // our own kyuushu declaration
        if sub_k == sub::O_KYUUSHU && self.me() == Some(actor) {
            match self.pending.take() {
                Some(p) if p.kind == PKind::Ryukyoku => {}
                None => {
                    self.emit_inround(Token::new(kind::ACT_RYUKYOKU));
                }
                Some(p) => return err(format!("ryukyoku while action {:?} is pending", p.kind)),
            }
        }
        self.pending = None; // an agari chosen in a sanchahou stays unmatched by any hora row
        for i in 0..4 {
            self.scores[i] += o.deltas[i];
        }
        self.r.outcomes.push(OutcomeRec { sub: sub_k, actor, target: NONE, tenpai, nagashi });
        if self.round_fmt() {
            return Ok(()); // no ROUND_END / REVEAL tokens
        }
        let mut t = Token::new(kind::ROUND_END);
        t.actor = self.rel(actor);
        t.sub = sub_k;
        if nagashi != 0 {
            for s in 0..4u8 {
                if nagashi >> s & 1 == 1 {
                    t.flags |= 1 << (flag::SEAT_SHIFT + self.rel(s) as u16);
                }
            }
        }
        self.emit_round_end(t, &o.deltas);
        // the kyuushu declarer shows the hand (public in the real game)
        if sub_k == sub::O_KYUUSHU {
            let s = actor as usize;
            self.reveals.push(RevealJob { seat: actor, hand: self.r.hands[s], winner: false, ura: [NONE; 5] });
        }
        // tenpai reveals in view order (relative seats), so that a game tokenizes identically up to rotation
        for i in 0..4 {
            let s = self.abs_of(i);
            if tenpai >> s & 1 == 1 {
                self.reveals.push(RevealJob { seat: s as u8, hand: self.r.hands[s], winner: false, ura: [NONE; 5] });
            }
        }
        Ok(())
    }

    fn flush_reveals(&mut self) {
        let jobs = std::mem::take(&mut self.reveals);
        for j in jobs {
            let mut t = Token::new(kind::REVEAL);
            t.actor = self.rel(j.seat);
            t.reveal = j.hand;
            if j.winner {
                t.flags |= flag::WINNER;
            }
            self.push_tok(t, None);
            if j.winner && j.ura[0] != NONE {
                let mut u = Token::new(kind::URA);
                u.tile = j.ura[0];
                u.meld = [j.ura[1], j.ura[2], j.ura[3], j.ura[4]];
                self.push_tok(u, None);
            }
        }
    }

    fn on_end_kyoku(&mut self) -> Res {
        self.flush_reveals();
        self.pending = None;
        // round-outcome class of every decision of this round (auxiliary target)
        if let Some(s) = self.me() {
            let class = self.outcome_class(s);
            for d in &mut self.decs[self.r.dec_start..] {
                d.outcome = class;
            }
        }
        self.r.active = false;
        Ok(())
    }

    fn outcome_class(&self, s: u8) -> u8 {
        let os = &self.r.outcomes;
        for o in os {
            if o.sub == sub::O_TSUMO && o.actor == s {
                return oclass::OWN_TSUMO;
            }
            if o.sub == sub::O_RON && o.actor == s {
                return oclass::OWN_RON;
            }
        }
        for o in os {
            if o.sub == sub::O_RON && o.target == s {
                return oclass::DEAL_IN;
            }
        }
        for o in os {
            match o.sub {
                sub::O_TSUMO => return oclass::OPP_TSUMO,
                sub::O_RON => return oclass::OPP_RON,
                sub::O_EXHAUSTIVE => {
                    return if o.tenpai >> s & 1 == 1 { oclass::EXH_TENPAI } else { oclass::EXH_NOTEN };
                }
                sub::O_NAGASHI => {
                    return if o.nagashi >> s & 1 == 1 { oclass::NAGASHI_OWN } else { oclass::NAGASHI_OTHER };
                }
                _ => return oclass::ABORTIVE,
            }
        }
        oclass::ABORTIVE
    }

    fn on_end_game(&mut self) -> Res {
        self.flush_reveals();
        // leftover riichi sticks go to the top player (ties: earlier seat)
        if self.kyotaku > 0 {
            let ranks = self.ranks();
            let top = (0..4).find(|&i| ranks[i] == 0).unwrap_or(0);
            self.scores[top] += 1000 * self.kyotaku;
            self.kyotaku = 0;
        }
        if self.round_fmt() {
            self.ended = true;
            return Ok(()); // no GAME_END token
        }
        let mut n = [0f32; NUM_F];
        self.num_scores(&mut n);
        let t = Token::new(kind::GAME_END);
        self.push_tok(t, Some(n));
        self.ended = true;
        Ok(())
    }

    /// Final scores as computed by the tracker (valid after `end_game`).
    pub fn final_scores(&self) -> [i32; 4] {
        self.scores
    }

    // -----------------------------------------------------------------------------------------------------
    // actions / decisions
    // -----------------------------------------------------------------------------------------------------

    /// Record one decision / action of `a.seat`. For the view's own seat this emits the ACT token immediately
    /// after the decision-position token (the current end of the sequence) and records the decision row if
    /// `a.mask` is given. For every seat, a ron choice is remembered (sanchahou detection).
    pub fn push_action(&mut self, a: &ActionIn) -> Res {
        if !self.r.active {
            return err("action outside a round");
        }
        if a.seat > 3 {
            return err("bad seat");
        }
        if !a.kan_select && self.r.last_core_ty != EV_TSUMO {
            if a.action == 43 {
                self.r.ron_choices |= 1 << a.seat;
            }
            if a.mask.is_some_and(|m| m >> 43 & 1 == 1) {
                self.r.ron_legal |= 1 << a.seat;
            }
        }
        let Some(me) = self.me() else { return Ok(()) };
        if a.seat != me {
            return Ok(());
        }
        if self.toks.is_empty() {
            return err("action before any token");
        }
        // pending flush of buffered opponent draws never matters here (no decision falls in such a window)
        let pos = self.toks.len() - 1;
        let dec_idx = if let Some(mask) = a.mask {
            self.record_decision(a, mask, pos);
            self.decs.len() - 1
        } else {
            usize::MAX
        };
        self.n_dec_seen += 1;
        let chankan = self.r.kan_ctx.is_some();
        let hand_now = self.r.hands[me as usize];
        let act = a.action;
        let mut t;
        let mut pk: Option<PKind> = None;
        if a.kan_select {
            // kan-select: the concrete kan
            let (call, tile, meld) = self.derive_kan(me, act, a.consumed)?;
            t = Token::new(kind::ACT_KAN_SELECT);
            t.tile = tile37_type(tile);
            t.meld = meld;
            t.sub = call;
            pk = Some(PKind::KanSelect);
        } else if act <= 36 {
            t = Token::new(kind::ACT_DISCARD);
            t.tile = act;
            if self.r.riichi_declared[me as usize] {
                t.flags |= flag::RIICHI;
            }
            if self.tiles_left() == 0 {
                t.flags |= flag::LAST_TILE;
            }
            let mut h = hand_now;
            remove_tile(&mut h, act);
            t.hand = h;
            pk = Some(PKind::Discard);
        } else {
            match act {
                37 => {
                    t = Token::new(kind::ACT_RIICHI);
                    pk = Some(PKind::Riichi);
                }
                38..=40 => {
                    let (tile, meld) = self.derive_chi_pon(me, act, a.consumed)?;
                    t = Token::new(kind::ACT_CHI);
                    t.tile = tile;
                    t.meld = meld;
                    t.sub = act - 38;
                    pk = Some(PKind::Chi);
                }
                41 => {
                    let (tile, meld) = self.derive_chi_pon(me, act, a.consumed)?;
                    t = Token::new(kind::ACT_PON);
                    t.tile = tile;
                    t.meld = meld;
                    pk = Some(PKind::Pon);
                }
                42 => t = Token::new(kind::ACT_KAN),
                43 => {
                    t = Token::new(kind::ACT_AGARI);
                    if chankan {
                        t.flags |= flag::CHANKAN;
                    }
                    pk = Some(PKind::Agari);
                }
                44 => {
                    t = Token::new(kind::ACT_RYUKYOKU);
                    pk = Some(PKind::Ryukyoku);
                }
                45 => {
                    t = Token::new(kind::ACT_PASS);
                    if chankan {
                        t.flags |= flag::CHANKAN;
                    }
                }
                _ => return err(format!("bad action {act}")),
            }
        }
        if self.pending.is_some() {
            return err("a previous action is still waiting for its event row");
        }
        let hand_override = if t.kind == kind::ACT_DISCARD { Some(t.hand) } else { None };
        let ptile = t.tile;
        let tok = self.emit_inround(t);
        if act == 45 && !a.kan_select && a.mask.is_some_and(|m| m >> 43 & 1 == 1) && self.r.last_core_ty == EV_DAHAI {
            self.r.win_pass = Some((tok, dec_idx));
        }
        if let Some(h) = hand_override {
            self.toks[tok].hand = h;
        }
        if let Some(kind) = pk {
            self.pending = Some(Pending { kind, tok, tile: ptile });
        }
        Ok(())
    }

    fn derive_chi_pon(&self, seat: u8, act: u8, given: Option<[u8; 4]>) -> Res<(u8, [u8; 4])> {
        let Some((_, called)) = self.r.last_discard else { return err("chi/pon without a discard to call") };
        if let Some(g) = given {
            return Ok((called, sorted4(&g)));
        }
        let h = &self.r.hands[seat as usize];
        let cty = tile37_type(called);
        let pick = |ty: u8, avoid_red: bool| -> u8 {
            // red five preferred if held (the call consumes the red five when possible)
            if let Some(ri) = red_idx(ty) {
                if h[ri] > 0 && !avoid_red {
                    return ri as u8;
                }
            }
            ty
        };
        // neighbours in the same suit (guards against malformed input)
        let off = |d: i32| -> Res<u8> {
            let v = cty as i32 + d;
            if cty < 27 && v >= 0 && v < 27 && (v / 9) == (cty as i32 / 9) {
                Ok(v as u8)
            } else {
                err("chi neighbour outside the suit")
            }
        };
        let tiles: Vec<u8> = match act {
            38 => vec![pick(off(1)?, false), pick(off(2)?, false)],
            39 => vec![pick(off(-1)?, false), pick(off(1)?, false)],
            40 => vec![pick(off(-2)?, false), pick(off(-1)?, false)],
            _ => {
                let first = pick(cty, called >= 34);
                let second = cty;
                vec![first, second]
            }
        };
        Ok((called, sorted4(&tiles)))
    }

    fn derive_kan(&self, seat: u8, ty: u8, given: Option<[u8; 4]>) -> Res<(u8, u8, [u8; 4])> {
        if ty > 33 {
            return err("kan-select tile type out of range");
        }
        let h = &self.r.hands[seat as usize];
        let own_turn = self.r.last_core_ty == EV_TSUMO && self.r.last_core_actor == seat;
        let with_red = |n: usize| -> Vec<u8> {
            let mut v = vec![];
            let mut left = n;
            if let Some(ri) = red_idx(ty) {
                if h[ri] > 0 && left > 0 {
                    v.push(ri as u8);
                    left -= 1;
                }
            }
            for _ in 0..left {
                v.push(ty);
            }
            v
        };
        if own_turn {
            if h[ty as usize] == 4 {
                let tiles = given.map(|g| sorted4(&g)).unwrap_or_else(|| sorted4(&with_red(4)));
                return Ok((sub::C_ANKAN, ty, tiles));
            }
            // kakan: the pon of this type
            let pon = self.r.melds[seat as usize]
                .iter()
                .find(|m| m.kind == sub::C_PON && tile37_type(m.tiles[0]) == ty);
            let Some(p) = pon else { return err("kan-select: no pon / four of that type") };
            let added = with_red(1)[0];
            let three: Vec<u8> = p.tiles.iter().copied().filter(|&t| t != NONE).collect();
            return Ok((sub::C_KAKAN, added, sorted4(&three)));
        }
        let Some((_, called)) = self.r.last_discard else { return err("daiminkan without a discard") };
        let tiles = given.map(|g| sorted4(&g)).unwrap_or_else(|| sorted4(&with_red(3)));
        Ok((sub::C_DAIMINKAN, called, tiles))
    }

    fn record_decision(&mut self, a: &ActionIn, mask: u64, pos: usize) {
        use dec_class::*;

        let me = a.seat as usize;
        let in_riichi = |seat: usize| {
            self.r.riichi_accepted[seat] || self.r.riichi_declared[seat]
                || (self.r.last_discard_riichi
                    && self.r.last_discard.is_some_and(|(actor, _)| actor as usize == seat))
        };
        let discard = !a.kan_select && mask & ((1 << 37) - 1) != 0 && !in_riichi(me);
        let response = self.r.last_core_actor != a.seat && self.r.last_core_ty == EV_DAHAI;
        let shanten = if self.cfg.aux || discard {
            shanten::shanten(&counts34(&self.r.hands[me]), self.r.melds[me].len()) as i8
        } else {
            0
        };
        let mut class = 0;
        // all-last: the last regular round of the game type (S4 hanchan, E4 tonpuusen) and later
        let last_wind = if self.cfg.tonpuusen { 0 } else { 1 };
        for (applies, bit) in [
            (mask.count_ones() == 1, FORCED),
            (self.r.bakaze > last_wind || (self.r.bakaze == last_wind && self.r.kyoku >= 4), ALL_LAST),
            (!a.kan_select && response && mask & (0x1f << 38) != 0, CALL),
            (!a.kan_select && mask & (1 << 37) != 0, RIICHI),
            (discard && (0..4).any(|seat| seat != me && in_riichi(seat)), PUSH_FOLD),
            (discard && shanten <= 1, NEAR_TENPAI),
            (a.extra_weight > 0, EXTRA),
        ] {
            if applies {
                class |= bit;
            }
        }
        let weight = if class & FORCED != 0 {
            0
        } else {
            (if class != 0 { 2 } else { 1 }).max(a.extra_weight)
        };
        let mut d = Dec {
            pos: pos as u32,
            target: a.action,
            mask,
            kan_select: a.kan_select,
            weight,
            class,
            opp_tenpai: [0; 3],
            waits: [0; 3],
            shanten,
            outcome: 0,
        };
        if self.cfg.aux {
            for i in 1..4 {
                let o = (me + i) % 4;
                let h = &self.r.hands[o];
                let n: u32 = h[..34].iter().map(|&x| x as u32).sum();
                if n % 3 == 1 {
                    let w = shanten::waits(&counts34(h), self.r.melds[o].len());
                    if w != 0 {
                        d.opp_tenpai[i - 1] = 1;
                        d.waits[i - 1] = w;
                    }
                }
            }
        }
        self.decs.push(d);
    }
}

fn chi_type(called: u8, cons: &[u8]) -> u8 {
    let c = tile37_type(called);
    let mut lo = 0;
    let mut hi = 0;
    for &t in cons {
        if tile37_type(t) < c {
            lo += 1;
        } else {
            hi += 1;
        }
    }
    match (lo, hi) {
        (0, _) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

#[allow(dead_code)]
const _: [bool; 4] = ALL_FALSE;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::EventEncoder;
    use serde_json::{json, Value};

    #[test]
    fn decision_classes_use_pre_action_state() {
        use dec_class::*;
        let mut tk = Tokenizer::new(Config::player(0));
        let mut act = ActionIn::new(0, 0);
        act.extra_weight = 3;
        tk.r.bakaze = 1;
        tk.r.kyoku = 4;
        tk.r.riichi_declared[1] = true;
        tk.r.hands = vec![[0; HAND_N]; 4];
        for tile in [0, 1, 2, 9, 10, 11, 18, 19, 20, 24, 25, 26, 27, 27] {
            tk.r.hands[0][tile] += 1;
        }
        tk.record_decision(&act, 1 | (1 << 37), 0);
        let d = tk.decs.last().unwrap();
        assert_eq!(d.class, ALL_LAST | RIICHI | PUSH_FOLD | NEAR_TENPAI | EXTRA);
        assert_eq!(d.weight, 3);

        tk.r.last_core_ty = EV_DAHAI;
        tk.r.last_core_actor = 1;
        tk.record_decision(&act, 1 << 42, 0);
        let d = tk.decs.last().unwrap();
        assert_eq!(d.class, FORCED | ALL_LAST | CALL | EXTRA);
        assert_eq!(d.weight, 0);
    }

    #[test]
    fn f16_roundtrip_values() {
        for &x in &[0.0f32, 1.0, 0.25, 0.3, 1.5, -2.0, 0.123456, 65504.0, 1e-5, 0.7] {
            let h = f16_bits(x);
            let y = f16_to_f32(h);
            assert!((x - y).abs() <= x.abs() * 1e-3 + 1e-7, "{x} {y}");
        }
        assert_eq!(f16_bits(1.0), 0x3C00);
        assert_eq!(f16_bits(-2.0), 0xC000);
        assert_eq!(f16_bits(0.0), 0);
    }

    #[test]
    fn f16_all_bit_patterns_roundtrip() {
        for h in 0..=u16::MAX {
            let exp = (h >> 10) & 0x1F;
            if exp == 0x1F {
                continue; // inf / nan
            }
            assert_eq!(f16_bits(f16_to_f32(h)), h, "{h:#06x}");
        }
        // round to nearest even between two halves
        assert_eq!(f16_bits(f16_to_f32(0x3C00) + (f16_to_f32(0x3C01) - f16_to_f32(0x3C00)) / 2.0), 0x3C00);
        assert_eq!(f16_bits(f16_to_f32(0x3C01) + (f16_to_f32(0x3C02) - f16_to_f32(0x3C01)) / 2.0), 0x3C02);
    }

    #[test]
    fn dora_successors() {
        assert_eq!(dora_of(8), 0); // 9m -> 1m
        assert_eq!(dora_of(34), 5); // red 5m -> 6m
        assert_eq!(dora_of(30), 27); // N -> E
        assert_eq!(dora_of(33), 31); // C -> P
        assert_eq!(dora_of(31), 32);
        assert_eq!(dora_of(22), 23);
        assert_eq!(dora_of(36), 23);
    }

    fn hand13(t: &str) -> Vec<String> {
        vec![t.to_string(); 13]
    }

    fn run(events: &[Value], cfg: Config) -> Result<Tokenizer, TokError> {
        let mut enc = EventEncoder::new(None);
        let mut tk = Tokenizer::new(cfg);
        for e in events {
            enc.clear();
            enc.push(e).map_err(|e| TokError(e.0))?;
            let t = &enc.table;
            let aux = if let Some(k) = t.kyoku.first() {
                Aux::Kyoku(k)
            } else if let Some(o) = t.outcome.first() {
                Aux::Outcome(o)
            } else {
                Aux::None
            };
            tk.push_event(&t.events[0], aux)?;
        }
        Ok(tk)
    }

    fn start(tehais: [Vec<String>; 4]) -> Vec<Value> {
        vec![
            json!({"type":"start_game"}),
            json!({"type":"start_kyoku","bakaze":"E","dora_marker":"5m","kyoku":1,"honba":0,"kyotaku":0,"oya":0,
                   "scores":[25000,25000,25000,25000],"tehais":tehais}),
        ]
    }

    #[test]
    fn opponent_draw_discard_is_merged_and_riichi_flag_set() {
        let mut ev = start([hand13("1m"), hand13("2m"), hand13("3m"), hand13("4m")]);
        ev.push(json!({"type":"tsumo","actor":0,"pai":"1m"}));
        ev.push(json!({"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}));
        ev.push(json!({"type":"tsumo","actor":1,"pai":"9s"}));
        ev.push(json!({"type":"reach","actor":1}));
        ev.push(json!({"type":"dahai","actor":1,"pai":"2m","tsumogiri":false}));
        ev.push(json!({"type":"reach_accepted","actor":1}));
        let tk = run(&ev, Config::player(0)).unwrap();
        let kinds: Vec<u8> = tk.toks.iter().map(|t| t.kind).collect();
        use kind::*;
        assert_eq!(kinds, vec![GAME_START, ROUND_START, SELF_DRAW, ACT_DISCARD, OPP_TURN, RIICHI_ACCEPTED]);
        let t = &tk.toks[4];
        assert_eq!((t.actor, t.tile, t.tile2, t.flags), (1, 1, NONE, flag::RIICHI));
        // the omniscient view shows the drawn tile and merges all four seats
        let om = run(&ev, Config::omni()).unwrap();
        let om_turn = om.toks.iter().find(|t| t.kind == kind::OPP_TURN && t.actor == 1).unwrap();
        assert_eq!(om_turn.tile2, 26); // the drawn 9s
    }

    #[test]
    fn hand_inconsistency_is_an_error_for_visible_seats_only() {
        let mut ev = start([hand13("1m"), hand13("2m"), hand13("3m"), hand13("4m")]);
        ev.push(json!({"type":"tsumo","actor":0,"pai":"1m"}));
        ev.push(json!({"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}));
        ev.push(json!({"type":"tsumo","actor":1,"pai":"9s"}));
        ev.push(json!({"type":"dahai","actor":1,"pai":"7p","tsumogiri":false})); // seat 1 does not hold 7p
        assert!(run(&ev, Config::omni()).is_err());
        assert!(run(&ev, Config::player(0)).is_ok()); // seat 0 cannot see seat 1's hand
        assert!(run(&ev, Config::player(1)).is_err());
    }

    #[test]
    fn unclassifiable_ryukyoku_errors() {
        let mut ev = start([hand13("1m"), hand13("2m"), hand13("3m"), hand13("4m")]);
        ev.push(json!({"type":"tsumo","actor":0,"pai":"1m"}));
        ev.push(json!({"type":"dahai","actor":0,"pai":"1m","tsumogiri":true}));
        ev.push(json!({"type":"ryukyoku","deltas":[0,0,0,0]}));
        let e = run(&ev, Config::omni()).err().unwrap();
        assert!(e.0.contains("unclassifiable"), "{e}");
    }

    #[test]
    fn kyuushu_is_derived_from_the_preceding_tsumo() {
        let mut ev = start([hand13("1m"), hand13("2m"), hand13("3m"), hand13("4m")]);
        ev.push(json!({"type":"tsumo","actor":0,"pai":"1m"}));
        ev.push(json!({"type":"ryukyoku","deltas":[0,0,0,0]}));
        ev.push(json!({"type":"end_kyoku"}));
        let tk = run(&ev, Config::player(2)).unwrap();
        let re = tk.toks.iter().find(|t| t.kind == kind::ROUND_END).unwrap();
        assert_eq!((re.sub, re.actor), (sub::O_KYUUSHU, 2)); // seat 0 seen from seat 2 = relative 2
        assert_eq!(tk.toks[tk.toks.len() - 3].kind, kind::OPP_DRAW);
        assert_eq!(tk.toks[tk.toks.len() - 1].kind, kind::REVEAL);
    }
}
