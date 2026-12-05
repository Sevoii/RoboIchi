# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the riichienv_ext Python tests."""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]  # worktree / repo root
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import riichienv_ext as X  # noqa: E402
from riichienv import RiichiEnv, calculate_shanten  # noqa: E402

FIXTURE_SHARD = REPO / "tests" / "fixtures" / "shards" / "shard_01150001.npz"
BIG_SHARD = Path(os.environ.get(
    "RIICHIENV_EXT_BIG_SHARD", r"C:\Users\a\PycharmProjects\RoboIchi\data\shards\shard_01150001.npz"))

AT_DISCARD, AT_CHI, AT_PON, AT_DAIMINKAN, AT_RON, AT_RIICHI, AT_TSUMO, AT_PASS, AT_ANKAN, AT_KAKAN, AT_KYUSHU, AT_KITA = range(12)


def bits(mask: int):
    return [i for i in range(64) if mask >> i & 1]


def choose(rng: random.Random, obs, greedy: bool, stats=None):
    """Pick an action through the codec only (mask -> idx [-> kan tile] -> Action) and return
    (action, mask, kan_mask)."""
    la = obs.legal_actions()
    mask = X.legal_mask(la)
    assert mask, "empty mask for non-empty legal actions"
    idxs = bits(mask)
    if 43 in idxs and rng.random() < 0.9:
        idx = 43
    elif 37 in idxs and rng.random() < 0.6:
        idx = 37
    elif 45 in idxs and rng.random() < 0.7:
        idx = 45
    elif greedy and any(i < 37 for i in idxs) and rng.random() < 0.75:
        hand = list(obs.hand)
        best, best_sh = [], 99
        for a in la:
            if int(a.action_type) != AT_DISCARD:
                continue
            h = list(hand)
            h.remove(a.tile)
            sh = calculate_shanten(h)
            if sh < best_sh:
                best, best_sh = [], sh
            if sh == best_sh:
                best.append(X.action_key(a)[0])
        idx = rng.choice(best)
    else:
        idx = rng.choice(idxs)
    kan = None
    kmask = X.kan_select_mask(la)
    if idx == 42:
        kan = rng.choice(bits(kmask))
    act = X.resolve_action(la, idx, kan, getattr(obs, "drawn_tile", None))
    assert act is not None, (idx, kan, [a.to_mjai() for a in la])
    if stats is not None:
        stats["decisions"] += 1
        stats[idx] = stats.get(idx, 0) + 1
    return act, mask, kmask, la


def play_game(seed: int, greedy: bool = True, stats=None, rule_mode: str = "4p-red-half"):
    """Play one full game with the codec-driven policy. Returns (mjai_log, decisions) where decisions is a
    list of (seat, legal_actions, mask, kan_mask, chosen)."""
    rng = random.Random(seed)
    env = RiichiEnv(game_mode=rule_mode, seed=seed)
    obs = env.reset()
    decisions = []
    steps = 0
    while not env.done():
        acts = {}
        for pid, o in obs.items():
            act, mask, kmask, la = choose(rng, o, greedy, stats)
            decisions.append((pid, la, mask, kmask, act))
            acts[pid] = act
        obs = env.step(acts)
        steps += 1
        assert steps < 20000
    log = list(env.mjai_log)
    assert not any(str(e.get("reason", "")).startswith("Error") for e in log)
    return log, decisions
