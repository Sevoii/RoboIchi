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
        let cap = (4 - sets - self.n_sets_fixed).max(0);
        if 2 * sets + cap <= self.best {
            return;
        }
        if partial >= cap {
            self.eval(sets, partial);
            return;
        }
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

fn sets_ok(c: &mut Counts, mut i: usize) -> bool {
    while i < 34 && c[i] == 0 {
        i += 1;
    }
    if i >= 34 {
        return true;
    }
    if c[i] >= 3 {
        c[i] -= 3;
        let ok = sets_ok(c, i);
        c[i] += 3;
        if ok {
            return true;
        }
    }
    if is_suit(i) && i % 9 < 7 && c[i + 1] > 0 && c[i + 2] > 0 {
        c[i] -= 1;
        c[i + 1] -= 1;
        c[i + 2] -= 1;
        let ok = sets_ok(c, i);
        c[i] += 1;
        c[i + 1] += 1;
        c[i + 2] += 1;
        return ok;
    }
    false
}

/// Is `counts` (3n+2 concealed tiles, `n_melds` melds outside) a complete hand?
pub fn is_complete(counts: &Counts, n_melds: usize) -> bool {
    let mut c = *counts;
    let total: u32 = c.iter().map(|&x| x as u32).sum();
    if total != 14 - 3 * n_melds as u32 {
        return false;
    }
    for i in 0..34 {
        if c[i] >= 2 {
            c[i] -= 2;
            let ok = sets_ok(&mut c, 0);
            c[i] += 2;
            if ok {
                return true;
            }
        }
    }
    if n_melds == 0 {
        if c.iter().filter(|&&x| x == 2).count() == 7 {
            return true;
        }
        if ORPHANS.iter().all(|&i| c[i] >= 1) && ORPHANS.iter().any(|&i| c[i] >= 2) {
            return true;
        }
    }
    false
}

/// Tile types completing a tenpai hand of `3n+1` concealed tiles (bit i of the result = type i); types already
/// held four times are excluded. Returns 0 if the hand is not tenpai.
pub fn waits(counts: &Counts, n_melds: usize) -> u64 {
    let mut c = *counts;
    let total: u32 = c.iter().map(|&x| x as u32).sum();
    if total != 13 - 3 * n_melds as u32 {
        return 0;
    }
    // A regular hand has one group containing a pair and all other groups
    // containing only sets. Each suit and the honors form a separate group.
    let mut residues = [0; 4];
    for (i, &count) in c.iter().enumerate() {
        residues[(i / 9).min(3)] += count;
    }
    residues.iter_mut().for_each(|n| *n %= 3);
    let ones = residues.iter().filter(|&&n| n == 1).count();
    let twos = residues.iter().filter(|&&n| n == 2).count();
    let want = match (ones, twos) {
        (1, 0) => 1,
        (0, 2) => 2,
        _ => 3,
    };
    let pairs = n_melds == 0 && c.iter().filter(|&&n| n == 2).count() == 6;
    let orphans = n_melds == 0 && ORPHANS.iter().filter(|&&i| c[i] >= 1).count() >= 12;
    let mut out = 0u64;
    for t in 0..34 {
        if c[t] >= 4 {
            continue;
        }
        // A regular completion must use a nearby tile in an eligible group.
        let regular = residues[(t / 9).min(3)] == want && if is_suit(t) {
            let lo = t - t % 9;
            let hi = lo + 8;
            (t.saturating_sub(2).max(lo)..=(t + 2).min(hi)).any(|u| c[u] > 0)
        } else {
            c[t] > 0
        };
        if !(regular || pairs && c[t] == 1 || orphans && ORPHANS.contains(&t)) {
            continue;
        }
        c[t] += 1;
        if is_complete(&c, n_melds) {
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

    #[test]
    fn wait_filter_matches_exhaustive_completions() {
        use rand::{RngExt, SeedableRng, rngs::StdRng};

        let mut rng = StdRng::seed_from_u64(325);
        for melds in 0..=4 {
            for _ in 0..500 {
                let mut counts = [0; 34];
                for _ in 0..13 - 3 * melds {
                    loop {
                        let tile = rng.random_range(0..34);
                        if counts[tile] < 4 {
                            counts[tile] += 1;
                            break;
                        }
                    }
                }
                let mut expected = 0;
                for tile in 0..34 {
                    if counts[tile] < 4 {
                        counts[tile] += 1;
                        if is_complete(&counts, melds) {
                            expected |= 1 << tile;
                        }
                        counts[tile] -= 1;
                    }
                }
                assert_eq!(waits(&counts, melds), expected, "{counts:?}, {melds} melds");
            }
        }
    }
}
