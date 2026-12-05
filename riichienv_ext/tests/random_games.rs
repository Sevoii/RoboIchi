// SPDX-License-Identifier: Apache-2.0
//! Random-policy games driven directly through riichienv-core: the codec must map every legal action to
//! exactly one Mortal-46 key, the mask must never be empty, and every set bit must resolve back to a legal
//! action that the engine accepts. Also checks the event encoder on the produced logs.

use std::collections::HashMap;

use rand::prelude::*;
use riichienv_core::action::{Action, ActionType};
use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;
use riichienv_ext::codec::{self, ActionKey, IDX_AGARI, IDX_KAN, IDX_PASS};
use riichienv_ext::events::{EventEncoder, encode_events};

#[derive(Default, Debug)]
struct Stats {
    decisions: usize,
    kan_decisions: usize,
    idx_seen: Vec<usize>,
    games: usize,
    tie_groups: usize,
}

impl Stats {
    fn new() -> Self {
        Self { idx_seen: vec![0; codec::ACTION_COUNT], ..Default::default() }
    }
}

fn check_decision(legal: &[Action], hand: &[u32], drawn: Option<u8>, rng: &mut StdRng, stats: &mut Stats) -> Action {
    assert!(!legal.is_empty());
    let set = codec::legal_set(legal);
    assert_ne!(set.mask, 0, "mask empty for {legal:?}");
    assert!(set.keys.iter().all(|k| k.is_some()), "unmapped action in {legal:?}");
    assert_eq!(set.mask, codec::legal_mask(legal));
    assert_eq!(set.kan_mask, codec::kan_select_mask(legal));
    assert_eq!(set.mask & (1 << IDX_KAN) != 0, set.kan_mask != 0);
    assert_eq!(set.kan_mask & !codec::KAN_SELECT_BITS, 0);
    assert_eq!(set.mask >> codec::ACTION_COUNT, 0);

    // every legal action -> exactly one key -> resolves back to an action with the same key;
    // when the key is unique the very same action comes back.
    let mut groups: HashMap<ActionKey, Vec<&Action>> = HashMap::new();
    for (a, k) in legal.iter().zip(&set.keys) {
        groups.entry(k.unwrap()).or_default().push(a);
    }
    for (k, members) in &groups {
        let r = codec::resolve(legal, k.idx, k.kan_tile, drawn).expect("resolves");
        assert_eq!(codec::action_key(r), Some(*k));
        if members.len() == 1 {
            assert_eq!(r, members[0]);
        } else {
            stats.tie_groups += 1;
        }
    }
    // every set bit resolves; every unset bit does not
    for idx in 0..codec::ACTION_COUNT as u8 {
        let legal_bit = set.mask & (1 << idx) != 0;
        if idx == IDX_KAN {
            assert_eq!(codec::resolve(legal, idx, None, drawn).is_none(), true);
            for t in 0..34u8 {
                assert_eq!(codec::resolve(legal, idx, Some(t), drawn).is_some(), set.kan_mask & (1 << t) != 0);
            }
        } else {
            assert_eq!(codec::resolve(legal, idx, None, drawn).is_some(), legal_bit, "idx {idx}");
        }
    }

    // Policy: a win 90%; riichi 60%; otherwise 75% greedy-by-shanten discard (to reach tenpai / wins),
    // else uniform over set bits (two-stage for kan), with passes favoured on calls.
    let bits: Vec<u8> = (0..codec::ACTION_COUNT as u8).filter(|i| set.mask & (1 << i) != 0).collect();
    let has = |i: u8| set.mask & (1 << i) != 0;
    let idx = if has(IDX_AGARI) && rng.random_range(0..10) < 9 {
        IDX_AGARI
    } else if has(codec::IDX_RIICHI) && rng.random_range(0..10) < 6 {
        codec::IDX_RIICHI
    } else if has(IDX_PASS) && rng.random_range(0..10) < 7 {
        IDX_PASS
    } else if bits.iter().any(|&b| b < 37) && rng.random_range(0..4) < 3 {
        let mut best: Vec<u8> = Vec::new();
        let mut best_sh = i32::MAX;
        for (a, k) in legal.iter().zip(&set.keys) {
            if a.action_type != ActionType::Discard {
                continue;
            }
            let t = a.tile.unwrap() as u32;
            let mut h: Vec<u32> = hand.to_vec();
            if let Some(p) = h.iter().position(|&x| x == t) {
                h.remove(p);
            }
            let sh = riichienv_core::shanten::calculate_shanten(&h);
            let idx = k.unwrap().idx;
            if sh < best_sh {
                best_sh = sh;
                best.clear();
            }
            if sh == best_sh {
                best.push(idx);
            }
        }
        *best.choose(rng).unwrap()
    } else {
        *bits.choose(rng).unwrap()
    };
    stats.decisions += 1;
    stats.idx_seen[idx as usize] += 1;
    let kan_tile = if idx == IDX_KAN {
        stats.kan_decisions += 1;
        let kbits: Vec<u8> = (0..34u8).filter(|t| set.kan_mask & (1 << t) != 0).collect();
        Some(*kbits.choose(rng).unwrap())
    } else {
        None
    };
    codec::resolve(legal, idx, kan_tile, drawn).unwrap().clone()
}

fn play(seed: u64, stats: &mut Stats) -> Vec<serde_json::Value> {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x5eed);
    let mut st = GameState::new(2, false, Some(seed), 0, GameRule::default());
    let mut steps = 0;
    while !st.is_done {
        let mut actions: HashMap<u8, Action> = HashMap::new();
        for pid in st.active_players.clone() {
            let obs = st.get_observation(pid);
            let legal = obs.legal_actions_method();
            if legal.is_empty() {
                continue;
            }
            let a = check_decision(&legal, &obs.hands[pid as usize], obs.drawn_tile, &mut rng, stats);
            actions.insert(pid, a);
        }
        st.step(&actions);
        assert!(st.last_error.is_none(), "engine rejected a codec-chosen action: {:?}", st.last_error);
        steps += 1;
        assert!(steps < 20000, "game does not terminate");
    }
    stats.games += 1;
    st.mjai_log.iter().map(|s| serde_json::from_str(s).unwrap()).collect()
}

#[test]
fn random_games_codec_roundtrip() {
    let mut stats = Stats::new();
    let mut logs = Vec::new();
    for seed in 0..12u64 {
        logs.push(play(seed, &mut stats));
        if stats.decisions >= 6000 && seed >= 5 {
            break;
        }
    }
    eprintln!("{stats:?}");
    assert!(stats.decisions >= 2000, "only {} decisions", stats.decisions);
    // the policy must have exercised the interesting parts of the space
    for idx in [0usize, 37, 38, 41, 42, 43, 45] {
        assert!(stats.idx_seen[idx] > 0, "index {idx} never chosen: {stats:?}");
    }

    // event encoder on the real logs: row counts, framing and masking invariants
    for log in &logs {
        let omni = encode_events(log, None).unwrap();
        assert_eq!(omni.events.len(), log.len());
        assert_eq!(omni.events.first().unwrap().ty, 0);
        assert_eq!(omni.events.last().unwrap().ty, 15);
        for seat in 0..4u8 {
            let p = encode_events(log, Some(seat)).unwrap();
            assert_eq!(p.events.len(), omni.events.len());
            for (a, b) in p.events.iter().zip(&omni.events) {
                if a != b {
                    // only other seats' tsumo rows differ
                    assert_eq!(b.ty, 2);
                    assert_ne!(b.actor, seat);
                    assert_eq!(a.pai, 255);
                }
            }
            for (k, ko) in p.kyoku.iter().zip(&omni.kyoku) {
                for s in 0..4 {
                    if s == seat as usize {
                        assert_eq!(k.tehais[s], ko.tehais[s]);
                    } else {
                        assert_eq!(k.tehais[s], [255; 13]);
                    }
                }
            }
        }
        // perspective logs produced by the engine itself ("?" tiles) encode identically
    }
    let _ = (ActionType::Pass, IDX_PASS, EventEncoder::new(None));
}

#[test]
fn engine_perspective_logs_match_masking() {
    let mut st = GameState::new(2, false, Some(7), 0, GameRule::default());
    let mut rng = StdRng::seed_from_u64(1);
    let mut stats = Stats::new();
    while !st.is_done {
        let mut actions = HashMap::new();
        for pid in st.active_players.clone() {
            let obs = st.get_observation(pid);
            let legal = obs.legal_actions_method();
            if !legal.is_empty() {
                actions.insert(pid, check_decision(&legal, &obs.hands[pid as usize], obs.drawn_tile, &mut rng, &mut stats));
            }
        }
        st.step(&actions);
    }
    let omni: Vec<serde_json::Value> = st.mjai_log.iter().map(|s| serde_json::from_str(s).unwrap()).collect();
    let omni_t = encode_events(&omni, None).unwrap();
    for seat in 0..4usize {
        let mut enc = EventEncoder::new(None);
        for line in &st.mjai_log_per_player[seat] {
            enc.push_str(line).unwrap();
        }
        let masked = encode_events(&omni, Some(seat as u8)).unwrap();
        assert_eq!(enc.table.events.len(), omni_t.events.len());
        assert_eq!(enc.table, masked, "engine's own per-seat log (\"?\" tiles) != perspective masking, seat {seat}");
    }
}
