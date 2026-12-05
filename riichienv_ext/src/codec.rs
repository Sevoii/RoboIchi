// SPDX-License-Identifier: Apache-2.0
//! Mortal-46 action codec.
//!
//! Two id spaces for tiles:
//! * **Tile136** (RiichiEnv internal): 0-135, `type = id / 4`, red fives are 16 (5m), 52 (5p), 88 (5s).
//! * **Tile37** (shards / Mortal): 0-8 = 1m-9m, 9-17 = 1p-9p, 18-26 = 1s-9s, 27-33 = E S W N P F C,
//!   34/35/36 = red 5m/5p/5s, 255 = none.
//!
//! Mortal-46 action space:
//!
//! | idx   | meaning |
//! |-------|---------|
//! | 0-33  | discard a non-red tile of that type (a red-only five is 34-36, never 4/13/22) |
//! | 34-36 | discard red 5m / 5p / 5s |
//! | 37    | declare riichi (the discard is a separate, following decision) |
//! | 38/39/40 | chi, called tile is the lowest / middle / highest of the run |
//! | 41    | pon |
//! | 42    | kan of any kind (daiminkan, ankan, kakan) -- followed by a kan-select decision |
//! | 43    | win (tsumo or ron) |
//! | 44    | abortive draw (kyuushu kyuuhai) |
//! | 45    | pass (RiichiEnv offers it whenever it asks a seat to respond to someone else's tile) |
//!
//! **Kan-select.** After choosing 42 a second decision always follows (even with one option). Its legal set is
//! the de-red tile types (bits 0-33) that can be kanned; for a daiminkan the only option is the called tile's
//! type. See [`kan_select_mask`] and [`resolve`].
//!
//! **Red-five tie-break.** Several RiichiEnv actions can map to the same index (chi/pon that consume a red
//! five or a plain five; discards of two identical plain tiles). [`resolve`] picks, among the candidates, the
//! one that **consumes the most red fives** (so a call keeps no red five in hand when it could use it), then
//! (for discards) the one equal to the `drawn` tile if given (a tsumogiri), then the first in list order.
//! Discards of a red five never tie with plain fives because they live in different indices (34-36 vs 4/13/22).

use riichienv_core::action::{Action, ActionType};

pub const ACTION_COUNT: usize = 46;
pub const IDX_RIICHI: u8 = 37;
pub const IDX_CHI_LOW: u8 = 38;
pub const IDX_CHI_MID: u8 = 39;
pub const IDX_CHI_HIGH: u8 = 40;
pub const IDX_PON: u8 = 41;
pub const IDX_KAN: u8 = 42;
pub const IDX_AGARI: u8 = 43;
pub const IDX_RYUKYOKU: u8 = 44;
pub const IDX_PASS: u8 = 45;
pub const TILE_NONE: u8 = 255;
/// Bits 0-33 (de-red tile types): the legal-set domain of a kan-select decision.
pub const KAN_SELECT_BITS: u64 = (1u64 << 34) - 1;

const RED_136: [u8; 3] = [16, 52, 88];

#[inline]
pub fn is_red136(t: u8) -> bool {
    t == 16 || t == 52 || t == 88
}

/// Tile136 -> Tile37.
#[inline]
pub fn tile136_to_37(t: u8) -> u8 {
    match t {
        16 => 34,
        52 => 35,
        88 => 36,
        _ => t / 4,
    }
}

/// Tile37 -> de-red type 0-33 (34/35/36 -> 4/13/22). 255 stays 255.
#[inline]
pub fn tile37_type(t: u8) -> u8 {
    match t {
        34 => 4,
        35 => 13,
        36 => 22,
        _ => t,
    }
}

/// Tile37 -> a canonical Tile136: red fives map to 16/52/88, a plain five to `type*4 + 1`
/// (the smallest non-red copy), every other tile to `type*4`. `None` for 255 / out of range.
pub fn tile37_to_136(t: u8) -> Option<u8> {
    match t {
        34..=36 => Some(RED_136[(t - 34) as usize]),
        0..=33 => Some(if matches!(t, 4 | 13 | 22) { t * 4 + 1 } else { t * 4 }),
        _ => None,
    }
}

/// The Mortal-46 view of one RiichiEnv action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActionKey {
    /// Index 0-45.
    pub idx: u8,
    /// For idx 42 only: the de-red tile type (0-33) that is kanned (the kan-select choice).
    pub kan_tile: Option<u8>,
}

/// Map a RiichiEnv action to its Mortal-46 index (+ kan tile). `None` for actions outside the 4-player
/// action space (kita) or malformed ones (chi without two consumed tiles, ankan without tiles, ...).
pub fn action_key(a: &Action) -> Option<ActionKey> {
    let plain = |idx| Some(ActionKey { idx, kan_tile: None });
    match a.action_type {
        ActionType::Discard => plain(tile136_to_37(a.tile?)),
        ActionType::Riichi => plain(IDX_RIICHI),
        ActionType::Chi => {
            let t = a.tile? / 4;
            if a.consume_tiles.len() != 2 {
                return None;
            }
            let mut c = [a.consume_tiles[0] / 4, a.consume_tiles[1] / 4];
            c.sort_unstable();
            if t < c[0] {
                plain(IDX_CHI_LOW)
            } else if t < c[1] {
                plain(IDX_CHI_MID)
            } else {
                plain(IDX_CHI_HIGH)
            }
        }
        ActionType::Pon => plain(IDX_PON),
        ActionType::Daiminkan => Some(ActionKey { idx: IDX_KAN, kan_tile: Some(a.tile? / 4) }),
        ActionType::Ankan | ActionType::Kakan => {
            // ankan: consume = the four tiles; kakan: consume = the three tiles of the pon.
            let first = *a.consume_tiles.first()?;
            Some(ActionKey { idx: IDX_KAN, kan_tile: Some(first / 4) })
        }
        ActionType::Tsumo | ActionType::Ron => plain(IDX_AGARI),
        ActionType::KyushuKyuhai => plain(IDX_RYUKYOKU),
        ActionType::Pass => plain(IDX_PASS),
        ActionType::Kita => None,
    }
}

/// Legal mask for the main decision stage: bit `i` set iff Mortal-46 index `i` is legal. Bit 42 (kan) is set
/// iff any kan is legal; the kan choice is made in the follow-up stage ([`kan_select_mask`]).
pub fn legal_mask(actions: &[Action]) -> u64 {
    let mut m = 0u64;
    for a in actions {
        if let Some(k) = action_key(a) {
            m |= 1u64 << k.idx;
        }
    }
    m
}

/// Legal mask of the kan-select stage: bits 0-33 = de-red tile types that can be kanned.
pub fn kan_select_mask(actions: &[Action]) -> u64 {
    let mut m = 0u64;
    for a in actions {
        if let Some(ActionKey { idx: IDX_KAN, kan_tile: Some(t) }) = action_key(a) {
            m |= 1u64 << t;
        }
    }
    m
}

fn red_count(a: &Action) -> usize {
    a.consume_tiles.iter().filter(|&&t| is_red136(t)).count()
}

/// Resolve a Mortal-46 index (and, for 42, the kan-select tile type 0-33) to one of the given legal RiichiEnv
/// actions. Returns `None` if no legal action has that key (e.g. idx not legal, idx 42 without `kan_tile`).
/// `drawn` (the tile just drawn, if any) breaks ties between identical discards in favour of tsumogiri.
/// Tie-breaks are documented in the module docs.
pub fn resolve<'a>(
    actions: &'a [Action],
    idx: u8,
    kan_tile: Option<u8>,
    drawn: Option<u8>,
) -> Option<&'a Action> {
    let want_kan = if idx == IDX_KAN { Some(kan_tile?) } else { None };
    let mut best: Option<(&Action, (usize, bool))> = None;
    for a in actions {
        let Some(k) = action_key(a) else { continue };
        if k.idx != idx || k.kan_tile != want_kan {
            continue;
        }
        let score = (red_count(a), a.action_type == ActionType::Discard && a.tile == drawn && drawn.is_some());
        match &best {
            Some((_, s)) if *s >= score => {}
            _ => best = Some((a, score)),
        }
    }
    best.map(|(a, _)| a)
}

/// All legal actions grouped by key, for a decision stage: `mask`, and for each action its key (same order as
/// the input slice; `None` for unmappable actions).
#[derive(Debug, Clone)]
pub struct LegalSet {
    pub mask: u64,
    pub kan_mask: u64,
    pub keys: Vec<Option<ActionKey>>,
}

pub fn legal_set(actions: &[Action]) -> LegalSet {
    let keys: Vec<Option<ActionKey>> = actions.iter().map(action_key).collect();
    let mut mask = 0u64;
    let mut kan_mask = 0u64;
    for k in keys.iter().flatten() {
        mask |= 1u64 << k.idx;
        if let Some(t) = k.kan_tile {
            kan_mask |= 1u64 << t;
        }
    }
    LegalSet { mask, kan_mask, keys }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn act(t: ActionType, tile: Option<u8>, c: Vec<u8>) -> Action {
        Action::new(t, tile, c, Some(0))
    }

    #[test]
    fn tile_maps() {
        assert_eq!(tile136_to_37(0), 0);
        assert_eq!(tile136_to_37(16), 34);
        assert_eq!(tile136_to_37(17), 4);
        assert_eq!(tile136_to_37(52), 35);
        assert_eq!(tile136_to_37(88), 36);
        assert_eq!(tile136_to_37(135), 33);
        for t in 0..136u8 {
            let t37 = tile136_to_37(t);
            let back = tile37_to_136(t37).unwrap();
            assert_eq!(tile136_to_37(back), t37);
            assert_eq!(is_red136(t), t37 >= 34);
        }
        assert_eq!(tile37_to_136(255), None);
        assert_eq!(tile37_type(36), 22);
    }

    #[test]
    fn chi_positions() {
        // call 3m (tile 8) with 4m,5m -> low
        assert_eq!(action_key(&act(ActionType::Chi, Some(8), vec![12, 16])).unwrap().idx, IDX_CHI_LOW);
        // call 4m with 3m,5m -> mid
        assert_eq!(action_key(&act(ActionType::Chi, Some(12), vec![8, 16])).unwrap().idx, IDX_CHI_MID);
        // call 5m with 3m,4m -> high
        assert_eq!(action_key(&act(ActionType::Chi, Some(17), vec![8, 12])).unwrap().idx, IDX_CHI_HIGH);
    }

    #[test]
    fn red_preference_and_kan_select() {
        let legal = vec![
            act(ActionType::Pon, Some(20), vec![17, 18]),
            act(ActionType::Pon, Some(20), vec![16, 17]),
            act(ActionType::Daiminkan, Some(20), vec![16, 17, 18]),
            act(ActionType::Pass, None, vec![]),
        ];
        assert_eq!(legal_mask(&legal), (1 << 41) | (1 << 42) | (1 << 45));
        assert_eq!(kan_select_mask(&legal), 1 << 5);
        assert_eq!(resolve(&legal, IDX_PON, None, None).unwrap().consume_tiles, vec![16, 17]);
        assert!(resolve(&legal, IDX_KAN, None, None).is_none());
        assert!(resolve(&legal, IDX_KAN, Some(5), None).is_some());
        assert!(resolve(&legal, IDX_KAN, Some(6), None).is_none());
    }

    #[test]
    fn red_only_five_discards_use_red_index() {
        let legal = vec![act(ActionType::Discard, Some(16), vec![]), act(ActionType::Discard, Some(20), vec![])];
        assert_eq!(legal_mask(&legal), (1 << 34) | (1 << 5));
        let legal = vec![act(ActionType::Discard, Some(16), vec![]), act(ActionType::Discard, Some(17), vec![])];
        assert_eq!(legal_mask(&legal), (1 << 34) | (1 << 4));
        assert_eq!(resolve(&legal, 4, None, None).unwrap().tile, Some(17));
    }
}
