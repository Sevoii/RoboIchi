// SPDX-License-Identifier: Apache-2.0
//! VecEnv: constructed response windows, kan-select round trip, N=1 equivalence with a bare engine, random
//! games with invariants, stream == encode_events, determinism across thread counts.

use std::collections::HashMap;
use std::io::Read;

use riichienv_core::action::Action;
use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;
use riichienv_core::state::legal_actions::GameStateLegalActions;
use riichienv_core::state::wall::WallLayout;
use riichienv_ext::codec;
use riichienv_ext::events::{EventEncoder, EventTable, encode_events};
use riichienv_ext::vecenv::*;

// ---------------------------------------------------------------------------------------------------------
// layout builder
// ---------------------------------------------------------------------------------------------------------

/// Deal seat `j` (oya = seat 0) the given tile *types* (13 each) and `first_draw` as the oya's first draw;
/// every other tile goes to the rest of the wall in id order.
fn layout(hands: [&[u8]; 4], first_draw: u8) -> WallLayout {
    let mut used = [false; 136];
    let mut alloc = |t: u8| -> u8 {
        let id = (t * 4..t * 4 + 4).find(|&i| !used[i as usize]).unwrap_or_else(|| panic!("more than 4 copies of type {t}"));
        used[id as usize] = true;
        id
    };
    let mut haipai = [[0u8; 13]; 4];
    for (j, h) in hands.iter().enumerate() {
        assert_eq!(h.len(), 13, "hand {j}");
        for (k, &t) in h.iter().enumerate() {
            haipai[j][k] = alloc(t);
        }
    }
    let first = alloc(first_draw);
    let rest: Vec<u8> = (0..136u8).filter(|&i| !used[i as usize]).collect();
    let mut live = vec![first];
    live.extend_from_slice(&rest[..69]);
    let l = WallLayout {
        haipai,
        live,
        rinshan: rest[69..73].try_into().unwrap(),
        dora_ind: rest[73..78].try_into().unwrap(),
        ura_ind: rest[78..83].try_into().unwrap(),
    };
    l.validate().unwrap();
    l
}

const OYA: [u8; 13] = [0, 0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32];
const S1_CHI: [u8; 13] = [3, 4, 10, 13, 16, 19, 22, 25, 27, 28, 29, 30, 33];
const S2_PON: [u8; 13] = [2, 2, 11, 14, 17, 20, 23, 26, 27, 28, 29, 31, 32];
const S3_JUNK: [u8; 13] = [0, 6, 7, 12, 15, 18, 21, 24, 30, 31, 32, 33, 1];
/// 45m 678p 234s 567s 55p: ron on 3m (tanyao)
const R1: [u8; 13] = [3, 4, 14, 15, 16, 19, 20, 21, 22, 23, 24, 13, 13];
/// 45m 678s 234p 567p 55s
const R2: [u8; 13] = [3, 4, 23, 24, 25, 10, 11, 12, 13, 14, 15, 22, 22];
/// 45m 678p 234s 567s 33p
const R3: [u8; 13] = [3, 4, 14, 15, 16, 19, 20, 21, 22, 23, 24, 11, 11];

fn cfg(rule: GameRule, threads: usize) -> Config {
    Config { rule, threads: Some(threads), ..Default::default() }
}

fn bit_set(mask: u64, i: u8) -> bool {
    mask >> i & 1 == 1
}

/// Start a one-slot env in the constructed round and let the oya discard the 3m it drew.
fn env_after_3m_discard(hands: [&[u8]; 4], rule: GameRule) -> (VecEnv, PollOut) {
    let mut env = VecEnv::new(1, vec![], cfg(rule, 1)).unwrap();
    env.start_game_from_round(0, &layout(hands, 2), [25000; 4], 0, 0, 0, 0, Some(5)).unwrap();
    let p = env.poll(false).unwrap();
    assert_eq!(p.dec_seat, vec![0]);
    assert!(bit_set(p.dec_mask[0], 2), "oya can discard 3m");
    env.step(&[2]).unwrap();
    let p = env.poll(false).unwrap();
    (env, p)
}

fn resolution(p: &PollOut, seat: u8) -> (u8, u8) {
    let k = p.res_seat.iter().position(|&s| s == seat).unwrap_or_else(|| panic!("no resolution for seat {seat}"));
    (p.res_action[k] as u8, p.res_outcome[k])
}

#[test]
fn chi_preempted_by_pon() {
    let (mut env, p) = env_after_3m_discard([&OYA, &S1_CHI, &S2_PON, &S3_JUNK], GameRule::default());
    assert_eq!(p.dec_seat, vec![1, 2]);
    assert!(bit_set(p.dec_mask[0], 38) && bit_set(p.dec_mask[0], 45), "seat 1: chi(low) or pass");
    assert!(bit_set(p.dec_mask[1], 41) && bit_set(p.dec_mask[1], 45), "seat 2: pon or pass");
    env.step(&[38, 41]).unwrap();
    let p = env.poll(true).unwrap();
    assert_eq!(resolution(&p, 1), (38, OUT_PREEMPTED));
    assert_eq!(resolution(&p, 2), (41, OUT_EXECUTED));
    assert!(p.triple_game.is_empty());
    // pon by seat 2 from seat 0 is in the log; the preempted chi left no event
    let om = p.omni.unwrap();
    assert!(om.ev.iter().any(|r| r.ty == 5 && r.actor == 2 && r.target == 0));
    assert!(!om.ev.iter().any(|r| r.ty == 4));
    // seat 2 now discards
    assert_eq!(p.dec_seat, vec![2]);
}

#[test]
fn chi_executed_when_pon_passes() {
    let (mut env, _) = env_after_3m_discard([&OYA, &S1_CHI, &S2_PON, &S3_JUNK], GameRule::default());
    env.step(&[38, 45]).unwrap();
    let p = env.poll(false).unwrap();
    assert_eq!(resolution(&p, 1), (38, OUT_EXECUTED));
    assert_eq!(resolution(&p, 2), (45, OUT_EXECUTED));
}

#[test]
fn pon_preempted_by_ron() {
    let (mut env, p) = env_after_3m_discard([&OYA, &R1, &S2_PON, &S3_JUNK], GameRule::default());
    assert_eq!(p.dec_seat, vec![1, 2]);
    assert!(bit_set(p.dec_mask[0], 43));
    env.step(&[43, 41]).unwrap();
    let p = env.poll(true).unwrap();
    assert_eq!(resolution(&p, 1), (43, OUT_EXECUTED));
    assert_eq!(resolution(&p, 2), (41, OUT_PREEMPTED));
    let om = p.omni.unwrap();
    assert!(om.ev.iter().any(|r| r.ty == 12 && r.actor == 1 && r.target == 0), "hora");
    assert!(!om.ev.iter().any(|r| r.ty == 5), "no pon");
}

#[test]
fn double_ron_both_executed() {
    let (mut env, p) = env_after_3m_discard([&OYA, &R1, &R2, &S3_JUNK], GameRule::default());
    assert_eq!(p.dec_seat, vec![1, 2]);
    env.step(&[43, 43]).unwrap();
    let p = env.poll(true).unwrap();
    assert_eq!(resolution(&p, 1), (43, OUT_EXECUTED));
    assert_eq!(resolution(&p, 2), (43, OUT_EXECUTED));
    assert!(p.triple_game.is_empty());
    let om = p.omni.unwrap();
    assert_eq!(om.ev.iter().filter(|r| r.ty == 12).count(), 2);
}

#[test]
fn triple_ron_aborts_by_default_and_executes_when_allowed() {
    let (mut env, p) = env_after_3m_discard([&OYA, &R1, &R2, &R3], GameRule::default());
    assert_eq!(p.dec_seat, vec![1, 2, 3]);
    env.step(&[43, 43, 43]).unwrap();
    let p = env.poll(true).unwrap();
    for seat in 1..4 {
        assert_eq!(resolution(&p, seat), (43, OUT_ABORTED));
    }
    assert_eq!((p.triple_game.clone(), p.triple_aborted.clone()), (vec![0], vec![true]));
    let om = p.omni.unwrap();
    assert_eq!(om.ev.iter().filter(|r| r.ty == 12).count(), 0, "no hora under sanchaho");
    assert!(om.ev.iter().any(|r| r.ty == 13), "ryukyoku");

    let rule = GameRule { sanchaho_is_draw: false, ..GameRule::default() };
    let (mut env, _) = env_after_3m_discard([&OYA, &R1, &R2, &R3], rule);
    env.step(&[43, 43, 43]).unwrap();
    let p = env.poll(true).unwrap();
    for seat in 1..4 {
        assert_eq!(resolution(&p, seat), (43, OUT_EXECUTED));
    }
    assert_eq!((p.triple_game.clone(), p.triple_aborted.clone()), (vec![0], vec![false]));
    assert_eq!(p.omni.unwrap().ev.iter().filter(|r| r.ty == 12).count(), 3);
}

#[test]
fn kan_select_round_trip_and_atomic_step() {
    let hand: Vec<u8> = [0, 0, 8, 9, 17, 18, 26, 27, 28, 29, 24, 24, 24].to_vec();
    let s3 = S3_JUNK.map(|t| if t == 24 { 5 } else { t });
    let mut env = VecEnv::new(1, vec![], cfg(GameRule::default(), 1)).unwrap();
    env.start_game_from_round(0, &layout([&hand, &S1_CHI, &S2_PON, &s3], 24), [25000; 4], 0, 0, 0, 0, Some(5)).unwrap();
    let p = env.poll(false).unwrap();
    assert_eq!((p.dec_seat.clone(), p.dec_kan_select.clone()), (vec![0], vec![false]));
    assert!(bit_set(p.dec_mask[0], 42));
    // an illegal answer is rejected and nothing is applied
    assert!(env.step(&[43]).is_err());
    assert!(env.step(&[1, 2]).is_err());
    env.step(&[42]).unwrap();
    // no engine step yet: kan-select decision for the same seat, tile type 24 only
    let p = env.poll(true).unwrap();
    assert_eq!((p.dec_seat.clone(), p.dec_kan_select.clone(), p.dec_mask.clone()), (vec![0], vec![true], vec![1u64 << 24]));
    assert!(p.res_seat.is_empty(), "no resolution before the kan tile is chosen");
    assert!(env.step(&[23]).is_err());
    env.step(&[24]).unwrap();
    let p = env.poll(true).unwrap();
    assert_eq!(resolution(&p, 0), (42, OUT_EXECUTED));
    assert_eq!(p.res_kan_tile, vec![24]);
    let om = p.omni.unwrap();
    assert!(om.ev.iter().any(|r| r.ty == 8 && r.actor == 0 && r.consumed == [24; 4]), "ankan event");
    // the rinshan draw gives the seat a fresh main decision
    assert_eq!((p.dec_seat.clone(), p.dec_kan_select.clone()), (vec![0], vec![false]));
}

// ---------------------------------------------------------------------------------------------------------
// N = 1 against a bare engine
// ---------------------------------------------------------------------------------------------------------

/// A recorded window: answers of the seats, in seat order, with the optional kan tile.
type Window = Vec<(u8, u8, Option<u8>)>;

fn drive_vecenv_recording(seed: u64, rng_seed: u64) -> (Vec<Window>, Vec<String>, [i32; 4]) {
    let mut env = VecEnv::new(1, vec![seed], Config { record_logs: true, ..cfg(GameRule::default(), 1) }).unwrap();
    let mut windows: Vec<Window> = Vec::new();
    let mut cur: Window = Vec::new();
    let mut k = 0u64;
    let final_scores;
    loop {
        let p = env.poll(false).unwrap();
        if p.done[0] {
            final_scores = p.final_scores[0];
            break;
        }
        let a = env.random_actions(Some(rng_seed ^ k.wrapping_mul(0x9e3779b97f4a7c15)));
        k += 1;
        for (i, &x) in a.iter().enumerate() {
            let seat = p.dec_seat[i];
            if p.dec_kan_select[i] {
                let e = cur.iter_mut().find(|e| e.0 == seat).unwrap();
                e.2 = Some(x as u8);
            } else {
                cur.push((seat, x as u8, None));
            }
        }
        env.step(&a).unwrap();
        // a window is closed unless a 42 still waits for its kan tile
        if !cur.iter().any(|e| e.1 == 42 && e.2.is_none()) {
            windows.push(std::mem::take(&mut cur));
        }
    }
    let log = env.pop_finished_logs().pop().expect("a gz log");
    let mut s = String::new();
    flate2::read::GzDecoder::new(&log.2[..]).read_to_string(&mut s).unwrap();
    (windows, s.lines().map(String::from).collect(), final_scores)
}

fn replay_on_bare_engine(seed: u64, windows: &[Window]) -> (Vec<String>, [i32; 4]) {
    let mut rule = GameRule::default();
    rule.seed_mode = riichienv_core::rule::SeedMode::PerRound;
    let mut st = GameState::new(2, false, Some(seed), 0, rule);
    for w in windows {
        let mut acts: HashMap<u8, Action> = HashMap::new();
        let phase_wait_act = st.phase == riichienv_core::action::Phase::WaitAct;
        for &(seat, idx, kan) in w {
            let legal = st._get_legal_actions_internal(seat);
            let drawn = if phase_wait_act && seat == st.current_player { st.drawn_tile } else { None };
            acts.insert(seat, codec::resolve(&legal, idx, kan, drawn).expect("resolves").clone());
        }
        st.step(&acts);
        assert!(st.last_error.is_none());
        // skip engine-internal idle steps like VecEnv does
        while !st.is_done && st.active_players.iter().all(|&p| st._get_legal_actions_internal(p).is_empty()) {
            st.step(&HashMap::new());
        }
    }
    assert!(st.is_done);
    (st.mjai_log.clone(), std::array::from_fn(|i| st.players[i].score))
}

#[test]
fn n1_reproduces_bare_engine() {
    for seed in [1u64, 2, 3, 0xdead_beef] {
        let (windows, log, scores) = drive_vecenv_recording(seed, seed + 100);
        let (raw_log, raw_scores) = replay_on_bare_engine(seed, &windows);
        assert_eq!(log, raw_log, "seed {seed}");
        assert_eq!(scores, raw_scores);
        assert_eq!(scores.iter().sum::<i32>(), 100_000);
    }
}

// ---------------------------------------------------------------------------------------------------------
// random games: invariants, streams, determinism
// ---------------------------------------------------------------------------------------------------------

#[derive(Default)]
struct Collected {
    ev: [Vec<riichienv_ext::events::EventRow>; 4],
    ky: [Vec<riichienv_ext::events::KyokuRow>; 4],
    oc: [Vec<riichienv_ext::events::OutcomeRow>; 4],
    om: EventTable,
}

fn table(c: &Collected, seat: usize) -> EventTable {
    EventTable { events: c.ev[seat].clone(), kyoku: c.ky[seat].clone(), outcome: c.oc[seat].clone() }
}

struct RunStats {
    finished: Vec<(i64, [i32; 4])>,
    logs: HashMap<i64, Vec<String>>,
    preempted: usize,
    executed: usize,
    aborted: usize,
    triple: usize,
    decisions: usize,
}

#[allow(clippy::needless_range_loop)]
fn run_random(n: usize, games: usize, threads: usize, check_streams: bool) -> RunStats {
    let seeds: Vec<u64> = (0..games as u64).map(|i| 0x1000 + i).collect();
    let mut env = VecEnv::new(n, seeds, Config { record_logs: true, ..cfg(GameRule::default(), threads) }).unwrap();
    let mut coll: Vec<Collected> = (0..n).map(|_| Collected::default()).collect();
    let mut stats = RunStats { finished: vec![], logs: HashMap::new(), preempted: 0, executed: 0, aborted: 0, triple: 0, decisions: 0 };
    let mut k = 0u64;
    loop {
        let p = env.poll(check_streams).unwrap();
        assert_eq!(*p.streams.ev_offsets.last().unwrap() as usize, p.streams.ev.len());
        for g in 0..n {
            if p.new_game[g] {
                coll[g] = Collected::default();
            }
            for seat in 0..4 {
                let s = g * 4 + seat;
                let (a, b) = (p.streams.ev_offsets[s] as usize, p.streams.ev_offsets[s + 1] as usize);
                coll[g].ev[seat].extend_from_slice(&p.streams.ev[a..b]);
                let (a, b) = (p.streams.ky_offsets[s] as usize, p.streams.ky_offsets[s + 1] as usize);
                coll[g].ky[seat].extend_from_slice(&p.streams.ky[a..b]);
                let (a, b) = (p.streams.oc_offsets[s] as usize, p.streams.oc_offsets[s + 1] as usize);
                coll[g].oc[seat].extend_from_slice(&p.streams.oc[a..b]);
            }
            if let Some(om) = &p.omni {
                let (a, b) = (om.ev_offsets[g] as usize, om.ev_offsets[g + 1] as usize);
                coll[g].om.events.extend_from_slice(&om.ev[a..b]);
                let (a, b) = (om.ky_offsets[g] as usize, om.ky_offsets[g + 1] as usize);
                coll[g].om.kyoku.extend_from_slice(&om.ky[a..b]);
                let (a, b) = (om.oc_offsets[g] as usize, om.oc_offsets[g + 1] as usize);
                coll[g].om.outcome.extend_from_slice(&om.oc[a..b]);
            }
            if p.done[g] {
                let sc = p.final_scores[g];
                assert_eq!(sc.iter().sum::<i32>(), 100_000, "final scores conserve (sticks awarded)");
                let mut r = p.final_ranks[g];
                r.sort();
                assert_eq!(r, [1, 2, 3, 4]);
                stats.finished.push((p.game_id[g], sc));
                if check_streams {
                    let log_idx = p.game_id[g];
                    // compare against the game's own log (available after the poll via pop_finished_logs)
                    let _ = log_idx;
                }
            }
        }
        for r in 0..p.res_game.len() {
            match p.res_outcome[r] {
                OUT_EXECUTED => stats.executed += 1,
                OUT_PREEMPTED => stats.preempted += 1,
                OUT_ABORTED => stats.aborted += 1,
                x => panic!("outcome {x}"),
            }
        }
        stats.triple += p.triple_game.len();
        for (id, _seed, gz) in env.pop_finished_logs() {
            let mut s = String::new();
            flate2::read::GzDecoder::new(&gz[..]).read_to_string(&mut s).unwrap();
            let log: Vec<String> = s.lines().map(String::from).collect();
            if check_streams {
                // find the slot that finished this game: the one whose stream ended with end_game
                let g = (0..n).find(|&g| p.done[g] && p.game_id[g] == id).expect("slot of finished log");
                let evs: Vec<serde_json::Value> = log.iter().map(|l| serde_json::from_str(l).unwrap()).collect();
                let om = encode_events(&evs, None).unwrap();
                assert_eq!(coll[g].om, om, "omniscient stream of game {id}");
                for seat in 0..4u8 {
                    let pv = encode_events(&evs, Some(seat)).unwrap();
                    assert_eq!(table(&coll[g], seat as usize), pv, "perspective {seat} of game {id}");
                }
            }
            stats.logs.insert(id, log);
        }
        // invariants on running games: points + sticks are conserved
        for g in 0..n {
            if p.active[g] {
                let si = env.state(g).unwrap();
                let total: i32 = si.players.iter().map(|x| x.score).sum::<i32>() + 1000 * si.riichi_sticks as i32;
                assert_eq!(total, 100_000, "game {g}: points + sticks");
            }
        }
        if p.all_done {
            break;
        }
        stats.decisions += p.n_decisions();
        let a = env.random_actions(Some(7 + k));
        k += 1;
        env.step(&a).unwrap();
    }
    stats
}

#[test]
fn random_games_invariants_and_streams() {
    let st = run_random(8, 24, 2, true);
    assert_eq!(st.finished.len(), 24);
    assert!(st.decisions > 5_000);
    assert!(st.preempted > 0 && st.executed > 0, "{} {}", st.preempted, st.executed);
    let mut ids: Vec<i64> = st.finished.iter().map(|f| f.0).collect();
    ids.sort();
    assert_eq!(ids, (0..24).collect::<Vec<i64>>(), "every scheduled seed was played exactly once");
}

#[test]
fn deterministic_across_thread_counts() {
    let a = run_random(6, 12, 1, false);
    let b = run_random(6, 12, 4, false);
    assert_eq!(a.logs, b.logs);
    let mut fa = a.finished.clone();
    let mut fb = b.finished.clone();
    fa.sort();
    fb.sort();
    assert_eq!(fa, fb);
}

#[test]
fn schedule_exhaustion_and_reset_game() {
    // 3 slots, 2 seeds: slot 2 never starts; all_done after both games finish
    let mut env = VecEnv::new(3, vec![11, 12], cfg(GameRule::default(), 2)).unwrap();
    let p = env.poll(false).unwrap();
    assert_eq!(p.active, vec![true, true, false]);
    assert_eq!(p.game_id, vec![0, 1, -1]);
    assert_eq!(env.seeds_remaining(), 0);
    let mut k = 0;
    let mut p = p;
    while !p.all_done {
        let a = env.random_actions(Some(k));
        k += 1;
        env.step(&a).unwrap();
        p = env.poll(false).unwrap();
    }
    // a reset_game revives an idle slot; it does not touch the schedule
    env.reset_game(2, 99).unwrap();
    let p = env.poll(false).unwrap();
    assert!(p.active[2] && p.new_game[2] && !p.all_done);
    assert_eq!(p.game_id[2], -1);
    // an unpolled step is refused
    let a = env.random_actions(None);
    env.step(&a).unwrap();
    assert!(env.step(&[]).is_err());
}

#[test]
fn encoder_roundtrip_sanity() {
    // the VecEnv's incremental encoder equals the batch encoder on a whole log
    let st = run_random(1, 1, 1, false);
    let log = st.logs.values().next().unwrap();
    let evs: Vec<serde_json::Value> = log.iter().map(|l| serde_json::from_str(l).unwrap()).collect();
    let mut enc = EventEncoder::new(None);
    for e in &evs {
        enc.push(e).unwrap();
    }
    assert_eq!(enc.table, encode_events(&evs, None).unwrap());
}
