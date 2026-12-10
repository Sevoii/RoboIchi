// SPDX-License-Identifier: Apache-2.0
//! The "what it would take" ladder of the round format (`docs/plans/round_format_plan.md` §2.2): the smallest
//! hand that makes a seat pass another seat in the standings, computed from the Tenhou point table.
//!
//! Pure functions only; [`crate::tokenizer`] calls [`ladder_class`] for the `SEAT` tokens.
//!
//! Classes: 0 = already ahead (no win needed), 1 = 1 han 30 fu, 2 = 2 han 30 fu, 3 = 3 han 30 fu,
//! 4 = 4 han 30 fu, 5 = mangan, 6 = haneman, 7 = baiman, 8 = sanbaiman, 9 = yakuman, 10 = impossible.
//! Points: `base = fu * 2^(han+2)` capped at 2000 (mangan, no kiriage); haneman 3000, baiman 4000, sanbaiman 6000,
//! yakuman 8000. Non-dealer ron 4 base, dealer ron 6 base; non-dealer tsumo: dealer pays 2 base, the others base;
//! dealer tsumo: everyone pays 2 base; every payment is rounded up to 100. Honba: +300 per ron (from the loser),
//! +100 from each payer of a tsumo. All riichi sticks on the table go to the winner.

pub const ALREADY_AHEAD: u8 = 0;
pub const IMPOSSIBLE: u8 = 10;
/// Base points of classes 1..=9.
pub const BASE: [i32; 9] = [30 * 8, 30 * 16, 30 * 32, 30 * 64, 2000, 3000, 4000, 6000, 8000];

/// How the winner wins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinCase {
    /// ron off the other seat of the pair (the one being passed)
    RonOffVictim,
    /// ron off one of the two remaining seats
    RonOffOther,
    Tsumo,
}

/// Standings and round state the ladder is computed from. Seats are absolute (0-3).
#[derive(Clone, Copy, Debug)]
pub struct Table {
    pub scores: [i32; 4],
    pub dealer: u8,
    /// the seat that was East in the first round (breaks score ties: earlier in order from there = ranked higher)
    pub first_dealer: u8,
    pub honba: i32,
    /// riichi sticks currently on the table (including this round's accepted riichi)
    pub kyotaku: i32,
}

#[inline]
fn ceil100(x: i32) -> i32 {
    (x + 99) / 100 * 100
}

impl Table {
    #[inline]
    fn order(&self, seat: usize) -> usize {
        (seat + 4 - self.first_dealer as usize) % 4
    }

    /// `a` is ranked above `b` in `scores` (strictly more points, or equal and earlier in first-dealer order).
    pub fn ahead(&self, scores: &[i32; 4], a: usize, b: usize) -> bool {
        scores[a] > scores[b] || (scores[a] == scores[b] && self.order(a) < self.order(b))
    }

    /// Score changes of a win of `base` points by `winner`. `payer` is the loser of a ron (ignored for tsumo).
    pub fn win_deltas(&self, winner: usize, base: i32, case: WinCase, payer: usize) -> [i32; 4] {
        let mut d = [0i32; 4];
        let dealer_win = winner == self.dealer as usize;
        match case {
            WinCase::RonOffVictim | WinCase::RonOffOther => {
                let pay = ceil100(base * if dealer_win { 6 } else { 4 }) + 300 * self.honba;
                d[payer] -= pay;
                d[winner] += pay;
            }
            WinCase::Tsumo => {
                for s in 0..4 {
                    if s == winner {
                        continue;
                    }
                    let mult = if dealer_win || s == self.dealer as usize { 2 } else { 1 };
                    let pay = ceil100(base * mult) + 100 * self.honba;
                    d[s] -= pay;
                    d[winner] += pay;
                }
            }
        }
        d[winner] += 1000 * self.kyotaku;
        d
    }
}

/// Ladder class of `winner` passing `victim` (both absolute seats, different) by winning in the given way.
/// For [`WinCase::RonOffOther`] the loser is a third seat (the result does not depend on which one).
pub fn ladder_class(t: &Table, winner: usize, victim: usize, case: WinCase) -> u8 {
    debug_assert!(winner != victim && winner < 4 && victim < 4);
    if t.ahead(&t.scores, winner, victim) {
        return ALREADY_AHEAD;
    }
    let payer = match case {
        WinCase::RonOffVictim => victim,
        _ => (0..4).find(|&s| s != winner && s != victim).unwrap(),
    };
    for (i, &base) in BASE.iter().enumerate() {
        let d = t.win_deltas(winner, base, case, payer);
        let mut after = t.scores;
        for s in 0..4 {
            after[s] += d[s];
        }
        if t.ahead(&after, winner, victim) {
            return i as u8 + 1;
        }
    }
    IMPOSSIBLE
}

#[cfg(test)]
mod tests {
    use super::*;
    use WinCase::*;

    fn table(scores: [i32; 4], dealer: u8, honba: i32, kyotaku: i32) -> Table {
        Table { scores, dealer, first_dealer: 0, honba, kyotaku }
    }

    #[test]
    fn point_table_matches_tenhou() {
        let t = table([25000; 4], 0, 0, 0);
        // winner 1 (non-dealer), payer 2: ron
        let ron = |c: usize| t.win_deltas(1, BASE[c - 1], RonOffVictim, 2)[1];
        assert_eq!([ron(1), ron(2), ron(3), ron(4)], [1000, 2000, 3900, 7700]);
        assert_eq!([ron(5), ron(6), ron(7), ron(8), ron(9)], [8000, 12000, 16000, 24000, 32000]);
        // dealer ron
        let dron = |c: usize| t.win_deltas(0, BASE[c - 1], RonOffVictim, 2)[0];
        assert_eq!([dron(1), dron(2), dron(3), dron(4)], [1500, 2900, 5800, 11600]);
        assert_eq!([dron(5), dron(6), dron(7), dron(8), dron(9)], [12000, 18000, 24000, 36000, 48000]);
    }

    #[test]
    fn tsumo_payments() {
        let t = table([25000; 4], 0, 0, 0);
        // non-dealer mangan tsumo: dealer 4000, others 2000
        let d = t.win_deltas(2, 2000, Tsumo, 0);
        assert_eq!(d, [-4000, -2000, 8000, -2000]);
        // dealer mangan tsumo: 4000 all
        let d = t.win_deltas(0, 2000, Tsumo, 0);
        assert_eq!(d, [12000, -4000, -4000, -4000]);
        // 1 han 30 fu non-dealer tsumo: 500 from the dealer (480 up), 300 from the others
        let d = t.win_deltas(1, 240, Tsumo, 0);
        assert_eq!(d, [-500, 1100, -300, -300]);
        // dealer 3 han 30 fu tsumo: 2000 all (1920 up)
        let d = t.win_deltas(0, 960, Tsumo, 0);
        assert_eq!(d, [6000, -2000, -2000, -2000]);
    }

    #[test]
    fn honba_and_sticks() {
        let t = table([25000; 4], 0, 2, 3);
        // ron 1000 + 600 honba + 3000 sticks to the winner; the loser pays 1600
        let d = t.win_deltas(1, 240, RonOffVictim, 3);
        assert_eq!(d, [0, 4600, 0, -1600]);
        // tsumo 1 han 30 fu non-dealer: dealer 500+200, others 300+200 each; winner also gets the sticks
        let d = t.win_deltas(1, 240, Tsumo, 0);
        assert_eq!(d, [-700, 1700 + 3000, -500, -500]);
    }

    #[test]
    fn already_ahead_and_ties_follow_first_dealer_order() {
        // equal scores: the earlier seat in first-dealer order is ahead
        let t = table([25000; 4], 0, 0, 0);
        assert_eq!(ladder_class(&t, 1, 2, RonOffVictim), 0);
        assert_eq!(ladder_class(&t, 2, 1, RonOffVictim), 1); // 26000 vs 24000 passes
        assert_eq!(ladder_class(&t, 2, 1, Tsumo), 1);
        // with another first dealer the order rotates
        let t2 = Table { first_dealer: 2, ..t };
        assert_eq!(ladder_class(&t2, 2, 1, RonOffVictim), 0);
        assert_eq!(ladder_class(&t2, 1, 2, RonOffVictim), 1);
        // strictly more points is ahead whatever the order
        let t3 = table([25000, 24000, 26000, 25000], 0, 0, 0);
        assert_eq!(ladder_class(&t3, 2, 1, Tsumo), 0);
        assert_eq!(ladder_class(&t3, 1, 2, RonOffVictim), 1);
    }

    #[test]
    fn non_dealer_ladder_ron_other_and_tsumo() {
        // winner 2 trails seat 1 by 2000; dealer is seat 0
        let t = table([25000, 27000, 25000, 23000], 0, 0, 0);
        // ron off the victim: 1 han 26000/26000 tie (seat 2 is later in order: no), 2 han 2000: 27000 vs 25000
        assert_eq!(ladder_class(&t, 2, 1, RonOffVictim), 2);
        // ron off a third player: 2 han ties at 27000 (no), 3 han 3900 gives 28900
        assert_eq!(ladder_class(&t, 2, 1, RonOffOther), 3);
        // tsumo: 1 han 30 fu: +1100, victim pays 300 -> 26100 vs 26700; 2 han 30 fu: +2000, victim pays 500
        assert_eq!(ladder_class(&t, 2, 1, Tsumo), 2);
        // the dealer as the victim of a tsumo pays double: seat 2 behind the dealer by 1500
        let t = table([26500, 25000, 25000, 23500], 0, 0, 0);
        // tsumo 1 han: +1100, dealer pays 500 -> 26100 vs 26000: passes
        assert_eq!(ladder_class(&t, 2, 0, Tsumo), 1);
        // ron off the dealer 1 han: +1000 / -1000 -> 26000 vs 25500: passes
        assert_eq!(ladder_class(&t, 2, 0, RonOffVictim), 1);
        // ron off a third player 1 han: 26000 vs 26500: no; 2 han: 27000 vs 26500: yes
        assert_eq!(ladder_class(&t, 2, 0, RonOffOther), 2);
    }

    #[test]
    fn honba_and_sticks_lower_the_class() {
        let t = table([25000, 27000, 25000, 23000], 0, 1, 1);
        // ron off the victim 1 han: +1300 +1000 sticks = 27300 vs 25700
        assert_eq!(ladder_class(&t, 2, 1, RonOffVictim), 1);
        // ron off a third player 1 han: 27300 vs 27000 passes
        assert_eq!(ladder_class(&t, 2, 1, RonOffOther), 1);
        // tsumo 1 han: 500+100 from the dealer, 400 from each other: +1400 + 1000 -> 27400; victim pays 400
        assert_eq!(ladder_class(&t, 2, 1, Tsumo), 1);
        // without the sticks the third-player ron needs more
        let t = table([25000, 27000, 25000, 23000], 0, 1, 0);
        assert_eq!(ladder_class(&t, 2, 1, RonOffOther), 2); // 1 han: 26300 vs 27000; 2 han: 27300
    }

    #[test]
    fn dealer_winner() {
        // dealer 0 trails seat 1 by 5000
        let t = table([20000, 25000, 30000, 25000], 0, 0, 0);
        // dealer ron off the victim: 1 han 1500 (21500 vs 23500), 2 han 2900 (22900 vs 22100)
        assert_eq!(ladder_class(&t, 0, 1, RonOffVictim), 2);
        // dealer ron off a third player: 3 han 5800 -> 25800 vs 25000
        assert_eq!(ladder_class(&t, 0, 1, RonOffOther), 3);
        // dealer tsumo: 2 han 1000 each -> 23000 vs 24000 no; 3 han 2000 each -> 26000 vs 23000 yes
        assert_eq!(ladder_class(&t, 0, 1, Tsumo), 3);
    }

    #[test]
    fn large_gaps_and_impossible() {
        // winner 2 trails seat 1 by 50000: sanbaiman ron swings 48000 (not enough), yakuman 64000
        let t = table([10000, 60000, 10000, 20000], 0, 0, 0);
        assert_eq!(ladder_class(&t, 2, 1, RonOffVictim), 9);
        // a gap of exactly 48000 ties after a sanbaiman ron; the winner passes only when earlier in order
        let t = table([10000, 10000, 58000, 22000], 0, 0, 0);
        assert_eq!(ladder_class(&t, 1, 2, RonOffVictim), 8);
        let t = table([10000, 22000, 58000, 10000], 0, 0, 0);
        assert_eq!(ladder_class(&t, 3, 2, RonOffVictim), 9);
        // impossible
        let t = table([0, 100000, 0, 0], 0, 0, 0);
        assert_eq!(ladder_class(&t, 2, 1, RonOffVictim), IMPOSSIBLE);
        assert_eq!(ladder_class(&t, 2, 1, Tsumo), IMPOSSIBLE);
        // ... but a dealer yakuman tsumo off a 3-player pool can still do it from a smaller gap
        let t = table([0, 60000, 0, 0], 0, 0, 0);
        assert_eq!(ladder_class(&t, 0, 1, Tsumo), 9); // 16000 each: +48000, victim -16000: 48000 vs 44000
    }

    #[test]
    fn mangan_and_up_classes() {
        // gap 7800 between seat 2 and seat 1 (non-dealer pair)
        let t = table([25000, 29000, 21200, 24800], 0, 0, 0);
        // 3 han 3900 ron swings 7800: 25100 vs 25100 tie, winner later -> no; 4 han 7700 yes
        assert_eq!(ladder_class(&t, 2, 1, RonOffVictim), 4);
        // gap 16000 (seat 2 behind seat 1): mangan swings 16000 -> tie -> no; haneman
        let t = table([25000, 33000, 17000, 25000], 0, 0, 0);
        assert_eq!(ladder_class(&t, 2, 1, RonOffVictim), 6);
        // gap 15600: 4 han 30 fu swings 15400 (not enough), mangan 16000
        let t = table([25000, 32800, 17200, 25000], 0, 0, 0);
        assert_eq!(ladder_class(&t, 2, 1, RonOffVictim), 5);
        // baiman: gap 31000 > haneman swing 24000 (class 6), < baiman swing 32000
        let t = table([25000, 40500, 9500, 25000], 0, 0, 0);
        assert_eq!(ladder_class(&t, 2, 1, RonOffVictim), 7);
    }
}
