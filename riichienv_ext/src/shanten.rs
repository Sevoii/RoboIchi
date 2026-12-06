// SPDX-License-Identifier: Apache-2.0
//! Clean-room shanten / wait calculator on 34-type count vectors.
//!
//! * `shanten(counts, n_melds)`: minimum over the regular (4 sets + pair), seven-pairs (only with no melds) and
//!   thirteen-orphans (only with no melds) forms. `-1` = complete hand, `0` = tenpai. Works for hands of
//!   `3n+1` and `3n+2` concealed tiles (`n = 4 - n_melds` at most).
//! * `waits(counts, n_melds)`: tile types whose addition completes a tenpai hand (types already held four times
//!   are excluded).
//!
//! Regular form: classic two-phase search (extract complete sets, then partial sets) maximising
//! `2*sets + min(partials, 4 - sets)`, with an optional pair taken as the head.

pub type Counts = [u8; 34];

#[inline]
fn is_suit(i: usize) -> bool {
    i < 27
}

struct Search<'a> {
    c: &'a mut Counts,
    /// best `2*sets + partials` value found for the current head choice
    best: i32,
    n_sets_fixed: i32,
}

impl Search<'_> {
    fn eval(&mut self, sets: i32, partial: i32) {
        let total_sets = sets + self.n_sets_fixed;
        let p = partial.min(4 - total_sets);
        let v = 2 * sets + p.max(0);
        if v > self.best {
            self.best = v;
        }
    }

    // phase 1: extract complete sets (triplets / runs), starting at position i
    fn sets(&mut self, mut i: usize, sets: i32) {
        while i < 34 && self.c[i] == 0 {
            i += 1;
        }
        if i >= 34 {
            self.partials(0, sets, 0);
            return;
        }
        if self.c[i] >= 3 {
            self.c[i] -= 3;
            self.sets(i, sets + 1);
            self.c[i] += 3;
        }
        if is_suit(i) && i % 9 < 7 && self.c[i + 1] > 0 && self.c[i + 2] > 0 {
            self.c[i] -= 1;
            self.c[i + 1] -= 1;
            self.c[i + 2] -= 1;
            self.sets(i, sets + 1);
            self.c[i] += 1;
            self.c[i + 1] += 1;
            self.c[i + 2] += 1;
        }
        // leave this tile for the partial phase
        self.sets(i + 1, sets);
    }

    // phase 2: extract partial sets (pairs, adjacent, gap) from the leftovers, starting at position i
    fn partials(&mut self, mut i: usize, sets: i32, partial: i32) {
        while i < 34 && self.c[i] == 0 {
            i += 1;
        }
        if i >= 34 {
            self.eval(sets, partial);
            return;
        }
        if self.c[i] >= 2 {
            self.c[i] -= 2;
            self.partials(i, sets, partial + 1);
            self.c[i] += 2;
        }
        if is_suit(i) && i % 9 < 8 && self.c[i + 1] > 0 {
            self.c[i] -= 1;
            self.c[i + 1] -= 1;
            self.partials(i, sets, partial + 1);
            self.c[i] += 1;
            self.c[i + 1] += 1;
        }
        if is_suit(i) && i % 9 < 7 && self.c[i + 2] > 0 {
            self.c[i] -= 1;
            self.c[i + 2] -= 1;
            self.partials(i, sets, partial + 1);
            self.c[i] += 1;
            self.c[i + 2] += 1;
        }
        // drop one copy of this tile (isolated)
        self.c[i] -= 1;
        self.partials(i, sets, partial);
        self.c[i] += 1;
    }
}

fn regular(counts: &Counts, n_melds: i32) -> i32 {
    let mut c = *counts;
    // value = 2*sets + partials (partials capped), +1 when a head (pair) is taken
    let mut best = {
        let mut s = Search { c: &mut c, best: 0, n_sets_fixed: n_melds };
        s.sets(0, 0);
        s.best
    };
    for i in 0..34 {
        if c[i] >= 2 {
            c[i] -= 2;
            let mut s = Search { c: &mut c, best: 0, n_sets_fixed: n_melds };
            s.sets(0, 0);
            let v = s.best + 1;
            c[i] += 2;
            best = best.max(v);
        }
    }
    8 - 2 * n_melds - best
}

fn chiitoi(counts: &Counts) -> i32 {
    let mut pairs = 0;
    let mut kinds = 0;
    for &x in counts.iter() {
        if x >= 1 {
            kinds += 1;
        }
        if x >= 2 {
            pairs += 1;
        }
    }
    6 - pairs + (7 - kinds).max(0)
}

const ORPHANS: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

fn kokushi(counts: &Counts) -> i32 {
    let mut kinds = 0;
    let mut pair = false;
    for &i in ORPHANS.iter() {
        if counts[i] >= 1 {
            kinds += 1;
        }
        if counts[i] >= 2 {
            pair = true;
        }
    }
    13 - kinds - pair as i32
}

/// Shanten number of a concealed-hand count vector (aka fives counted in their plain type).
pub fn shanten(counts: &Counts, n_melds: usize) -> i32 {
    let m = n_melds as i32;
    let mut s = regular(counts, m);
    if n_melds == 0 {
        s = s.min(chiitoi(counts)).min(kokushi(counts));
    }
    s
}

/// Tile types completing a tenpai hand of `3n+1` concealed tiles (bit i of the result = type i).
/// Returns 0 if the hand is not tenpai.
pub fn waits(counts: &Counts, n_melds: usize) -> u64 {
    let mut c = *counts;
    let mut out = 0u64;
    if shanten(&c, n_melds) != 0 {
        return 0;
    }
    for t in 0..34 {
        if c[t] >= 4 {
            continue;
        }
        c[t] += 1;
        if shanten(&c, n_melds) == -1 {
            out |= 1 << t;
        }
        c[t] -= 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hand(s: &str) -> Counts {
        // "123m456p789s11z"
        let mut c = [0u8; 34];
        let mut digits = vec![];
        for ch in s.chars() {
            match ch {
                '0'..='9' => digits.push(ch.to_digit(10).unwrap() as usize),
                'm' | 'p' | 's' | 'z' => {
                    let base = match ch {
                        'm' => 0,
                        'p' => 9,
                        's' => 18,
                        _ => 27,
                    };
                    for d in digits.drain(..) {
                        c[base + d - 1] += 1;
                    }
                }
                _ => {}
            }
        }
        c
    }

    #[test]
    fn known_values() {
        assert_eq!(shanten(&hand("123m456p789s11222z"), 0), -1);
        assert_eq!(shanten(&hand("123m456p789s1122z"), 0), 0);
        assert_eq!(shanten(&hand("1122m3344p5566s7z"), 0), 0); // seven pairs tenpai
        assert_eq!(shanten(&hand("19m19p19s1234567z"), 0), 0); // kokushi, 13 singles
        assert_eq!(shanten(&hand("19m19p19s12345677z"), 0), -1);
    }

    #[test]
    fn waits_basic() {
        let w = waits(&hand("23m456p789s11122z"), 0);
        assert_eq!(w & ((1 << 0) | (1 << 3)), (1 << 0) | (1 << 3));
        assert_eq!(waits(&hand("1122m3344p5566s7z"), 0), 1 << 33);
    }
}
