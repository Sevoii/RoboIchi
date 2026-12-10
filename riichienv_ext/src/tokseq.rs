// SPDX-License-Identifier: Apache-2.0
//! Batch driver, output arrays, truncation framing and suit-swap augmentation for [`crate::tokenizer`].

#![allow(clippy::needless_range_loop, clippy::collapsible_if, clippy::collapsible_else_if)]

use crate::events::*;
use crate::tokenizer::*;

/// One shard decision row (game-local event row index).
#[derive(Clone, Copy, Debug)]
pub struct DecRow {
    pub event_row: u32,
    pub player: u8,
    pub action: u8,
    pub mask: u64,
    pub kan_select: bool,
}

/// Borrowed tables of one game (shard layout, game-local row indices).
pub struct GameTables<'a> {
    pub events: &'a [EventRow],
    pub kyoku: &'a [KyokuRow],
    pub outcome: &'a [OutcomeRow],
}

/// Tokenize a whole game from its tables and decision rows (rows must be sorted by `event_row`, then player,
/// then kan-select). `extra_weights[i]` (optional) is the weight hint of decision row `i` (see
/// [`ActionIn::extra_weight`]); hints are only recorded for the view's own seat.
pub fn tokenize_game(
    cfg: Config,
    g: &GameTables,
    decs: &[DecRow],
    extra_weights: Option<&[u8]>,
) -> Result<Tokenizer, TokError> {
    let mut tk = Tokenizer::new(cfg);
    let (mut ki, mut oi, mut di) = (0usize, 0usize, 0usize);
    for (i, ev) in g.events.iter().enumerate() {
        let aux = match ev.ty {
            EV_START_KYOKU => {
                let k = g.kyoku.get(ki).ok_or_else(|| TokError("missing kyoku row".into()))?;
                if k.event_row as usize != i {
                    return Err(TokError(format!("kyoku row {ki} is for event {} not {i}", k.event_row)));
                }
                ki += 1;
                Aux::Kyoku(k)
            }
            EV_HORA | EV_RYUKYOKU => {
                let o = g.outcome.get(oi).ok_or_else(|| TokError("missing outcome row".into()))?;
                if o.event_row as usize != i {
                    return Err(TokError(format!("outcome row {oi} is for event {} not {i}", o.event_row)));
                }
                oi += 1;
                Aux::Outcome(o)
            }
            _ => Aux::None,
        };
        tk.push_event(ev, aux).map_err(|e| TokError(format!("event {i}: {e}")))?;
        while di < decs.len() && decs[di].event_row as usize == i {
            let d = &decs[di];
            let mut a = ActionIn::new(d.player, d.action);
            a.kan_select = d.kan_select;
            a.mask = Some(d.mask);
            a.extra_weight = extra_weights.map_or(0, |w| w[di]);
            tk.push_action(&a).map_err(|e| TokError(format!("decision {di} (event {i}): {e}")))?;
            di += 1;
        }
    }
    if di != decs.len() {
        return Err(TokError(format!("{} decision rows are keyed beyond the last event", decs.len() - di)));
    }
    if !tk.is_ended() {
        return Err(TokError("event stream ended before end_game".into()));
    }
    Ok(tk)
}

/// Options of [`build_output`].
#[derive(Clone, Debug)]
pub struct OutOpts {
    /// drop this many earliest rounds (history dropout); 0 = keep everything
    pub drop_rounds: usize,
    /// length cap: earliest rounds are dropped until the sequence fits (a single round is never split)
    pub max_len: usize,
    /// suit permutation (`perm[old_suit] = new_suit`), `None` = identity
    pub suit_perm: Option<[u8; 3]>,
    /// dragon rotation: white -> green -> red applied `dragon_rot % 3` times (0 = identity)
    pub dragon_rot: u8,
}

impl Default for OutOpts {
    fn default() -> Self {
        OutOpts { drop_rounds: 0, max_len: 2048, suit_perm: None, dragon_rot: 0 }
    }
}

/// Flat output arrays of one sequence (row-major).
#[derive(Clone, Debug, Default)]
pub struct Output {
    pub len: usize,
    pub kind: Vec<u8>,
    pub actor: Vec<u8>,
    pub target: Vec<u8>,
    pub tile: Vec<u8>,
    pub tile2: Vec<u8>,
    pub sub: Vec<u8>,
    pub round_idx: Vec<u8>,
    pub turn: Vec<u8>,
    pub flags: Vec<u16>,
    pub meld: Vec<u8>,    // [L,4]
    pub numeric: Vec<u16>, // [L,NUM_F] f16 bits
    pub hand: Vec<u8>,    // [L,37]
    pub reveal: Vec<u8>,  // [L,37]
    /// round format only (otherwise empty): per-token categoricals `[L, CAT_N]`
    pub cat: Vec<u8>,
    /// round format only: token start of every round plus the final length (`R + 1` entries)
    pub round_offsets: Vec<u32>,
    /// round format only: round index of every decision
    pub dec_round: Vec<u32>,
    /// round format only: per round, won with ryuuiisou
    pub ryuuiisou: Vec<bool>,
    pub round_format: bool,
    pub hands4: Option<Vec<u8>>, // [L,4,37] omniscient only
    pub dec_pos: Vec<u16>,
    pub dec_target: Vec<u8>,
    pub dec_mask: Vec<u64>,
    pub dec_kan_select: Vec<bool>,
    pub dec_class: Vec<u8>,
    pub dec_weight: Vec<u16>, // f16 bits
    pub aux_opp_tenpai: Vec<u8>, // [D,3]
    pub aux_waits: Vec<u8>,      // [D,3,34]
    pub aux_shanten: Vec<i8>,
    pub aux_outcome: Vec<u8>,
    /// number of rounds dropped from the front
    pub dropped_rounds: usize,
    /// `position in this output = position in the full sequence - pos_shift` (decision positions of kept tokens)
    pub pos_shift: usize,
}

#[inline]
pub fn perm_tile(t: u8, p: &[u8; 3]) -> u8 {
    match t {
        0..=26 => p[(t / 9) as usize] * 9 + t % 9,
        34..=36 => 34 + p[(t - 34) as usize],
        _ => t,
    }
}

fn perm_hand(h: &[u8], p: &[u8; 3], out: &mut [u8]) {
    out.copy_from_slice(h);
    for s in 0..3 {
        let d = p[s] as usize;
        for r in 0..9 {
            out[d * 9 + r] = h[s * 9 + r];
        }
        out[34 + d] = h[34 + s];
    }
}

/// Permute the suit bits (0-26 and 34-36) of a u64 mask.
pub fn perm_mask(m: u64, p: &[u8; 3]) -> u64 {
    let mut out = m & !(((1u64 << 27) - 1) | (7u64 << 34));
    for s in 0..3 {
        let d = p[s] as u64;
        let blk = (m >> (s * 9)) & 0x1FF;
        out |= blk << (d * 9);
        out |= ((m >> (34 + s)) & 1) << (34 + d);
    }
    out
}

/// Rotate the dragons white (31) -> green (32) -> red (33) -> white, `rot` times.
#[inline]
pub fn rot_tile(t: u8, rot: u8) -> u8 {
    match t {
        31..=33 => 31 + (t - 31 + rot % 3) % 3,
        _ => t,
    }
}

fn rot_hand(h: &mut [u8], rot: u8) {
    let src = [h[31], h[32], h[33]];
    for i in 0..3 {
        h[31 + (i + rot as usize % 3) % 3] = src[i];
    }
}

/// Rotate the dragon bits (31-33) of a u64 mask.
pub fn rot_mask(m: u64, rot: u8) -> u64 {
    let mut out = m & !(7u64 << 31);
    for i in 0..3u64 {
        out |= ((m >> (31 + i)) & 1) << (31 + (i + rot as u64 % 3) % 3);
    }
    out
}

/// Suit permutation followed by dragon rotation.
#[inline]
pub fn aug_tile(t: u8, p: &[u8; 3], rot: u8) -> u8 {
    rot_tile(perm_tile(t, p), rot)
}

fn aug_hand(h: &[u8], p: &[u8; 3], rot: u8, out: &mut [u8]) {
    perm_hand(h, p, out);
    rot_hand(out, rot);
}

pub fn aug_mask(m: u64, p: &[u8; 3], rot: u8) -> u64 {
    rot_mask(perm_mask(m, p), rot)
}

pub fn build_output(tk: &Tokenizer, o: &OutOpts) -> Output {
    let toks = &tk.toks;
    let n_all = toks.len();
    let omni = tk.view() == View::Omni;
    // choose the first retained round
    let rs = &tk.round_starts;
    let mut r0 = 0usize;
    let round_fmt = tk.config().format == Format::Round;
    if !rs.is_empty() && !round_fmt {
        r0 = o.drop_rounds.min(rs.len() - 1);
        // earliest rounds are dropped until the framed sequence fits (the last round is always kept)
        while r0 + 1 < rs.len() && (if r0 == 0 { n_all } else { 1 + n_all - rs[r0] }) > o.max_len {
            r0 += 1;
        }
    }
    let (start, truncated) = if r0 == 0 { (0usize, false) } else { (rs[r0], true) };
    let mut idx: Vec<usize> = Vec::with_capacity(n_all - start + 1);
    if truncated {
        idx.push(0);
    }
    idx.extend(start..n_all);
    let l = idx.len();
    let mut out = Output { len: l, dropped_rounds: r0, pos_shift: if truncated { start - 1 } else { 0 }, ..Default::default() };
    out.kind.reserve(l);
    out.hand.resize(l * HAND_N, 0);
    out.reveal.resize(l * HAND_N, 0);
    out.numeric.reserve(l * NUM_F);
    let mut h4 = if omni { Some(vec![0u8; l * 4 * HAND_N]) } else { None };
    let id = [0u8, 1, 2];
    let p = o.suit_perm.unwrap_or(id);
    let rot = o.dragon_rot % 3;
    let ident = o.suit_perm.is_none() && rot == 0;
    for (j, &i) in idx.iter().enumerate() {
        let t = &toks[i];
        out.kind.push(t.kind);
        out.actor.push(t.actor);
        out.target.push(t.target);
        out.sub.push(t.sub);
        out.round_idx.push(t.round_idx);
        out.turn.push(t.turn);
        let mut fl = t.flags;
        if truncated && j == 0 {
            fl |= flag::TRUNCATED;
        }
        out.flags.push(fl);
        if round_fmt {
            out.cat.extend_from_slice(&t.cat);
        }
        out.numeric.extend_from_slice(&t.numeric);
        if ident {
            out.tile.push(t.tile);
            out.tile2.push(t.tile2);
            out.meld.extend_from_slice(&t.meld);
            out.hand[j * HAND_N..(j + 1) * HAND_N].copy_from_slice(&t.hand);
            out.reveal[j * HAND_N..(j + 1) * HAND_N].copy_from_slice(&t.reveal);
        } else {
            out.tile.push(aug_tile(t.tile, &p, rot));
            out.tile2.push(aug_tile(t.tile2, &p, rot));
            out.meld.extend(t.meld.iter().map(|&m| aug_tile(m, &p, rot)));
            aug_hand(&t.hand, &p, rot, &mut out.hand[j * HAND_N..(j + 1) * HAND_N]);
            aug_hand(&t.reveal, &p, rot, &mut out.reveal[j * HAND_N..(j + 1) * HAND_N]);
        }
        if let Some(h4) = h4.as_mut() {
            let src = &tk.hands4[i];
            for s in 0..4 {
                let a = (j * 4 + s) * HAND_N;
                if ident {
                    h4[a..a + HAND_N].copy_from_slice(&src[s * HAND_N..(s + 1) * HAND_N]);
                } else {
                    aug_hand(&src[s * HAND_N..(s + 1) * HAND_N], &p, rot, &mut h4[a..a + HAND_N]);
                }
            }
        }
    }
    out.hands4 = h4;
    // decisions
    let aux = tk.config().aux;
    for d in &tk.decs {
        let pos = d.pos as usize;
        if pos < start {
            continue;
        }
        let np = if truncated { pos - start + 1 } else { pos };
        out.dec_pos.push(np as u16);
        let tgt = if ident || d.target > 36 { d.target } else { aug_tile(d.target, &p, rot) };
        out.dec_target.push(tgt);
        out.dec_mask.push(if ident { d.mask } else { aug_mask(d.mask, &p, rot) });
        if round_fmt {
            out.dec_round.push((tk.round_starts.partition_point(|&s| s <= pos) - 1) as u32);
        }
        out.dec_kan_select.push(d.kan_select);
        out.dec_class.push(d.class);
        out.dec_weight.push(f16_bits(d.weight as f32));
        if aux {
            out.aux_opp_tenpai.extend_from_slice(&d.opp_tenpai);
            for k in 0..3 {
                let w = if ident { d.waits[k] } else { aug_mask(d.waits[k], &p, rot) };
                for t in 0..34 {
                    out.aux_waits.push((w >> t & 1) as u8);
                }
            }
            out.aux_shanten.push(d.shanten);
            out.aux_outcome.push(d.outcome);
        }
    }
    if round_fmt {
        out.round_format = true;
        out.round_offsets = tk.round_starts.iter().map(|&s| s as u32).collect();
        out.round_offsets.push(n_all as u32);
        out.ryuuiisou = tk.ryuuiisou.clone();
    }
    out
}
