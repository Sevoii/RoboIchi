# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny driver loop for VecEnv + batched agents (used by the tests and the benchmark)."""
from __future__ import annotations

import time

import numpy as np


def play(env, agent, controlled=None, seed: int = 0, on_poll=None):
    """Play the whole seed schedule of `env`.

    `agent.act(poll)` answers the decision rows it controls (others are -1 in its output); the remaining rows
    are answered uniformly at random (`env.random_actions`).  `controlled` (bool [n_games, 4]) is forwarded to
    `agent.controlled` when given.  Returns a dict with per-finished-game results (sorted by game_id) and
    counters.  `on_poll(poll, actions)` is called before every step (decision logging).
    """
    if controlled is not None:
        agent.controlled = controlled
    res = {"game_id": [], "ranks": [], "scores": [], "polls": 0, "decisions": 0, "seconds": 0.0}
    t0 = time.perf_counter()
    rnd = seed
    while True:
        p = env.poll()
        done = p["done"]
        for i in np.flatnonzero(done):
            res["game_id"].append(int(p["game_id"][i]))
            res["ranks"].append(p["final_ranks"][i].copy())
            res["scores"].append(p["final_scores"][i].copy())
        if p["all_done"]:
            break
        a = np.asarray(env.random_actions(seed=rnd), np.int16)
        rnd += 1
        m = agent.act(p)
        sel = m >= 0
        a[sel] = m[sel]
        if on_poll is not None:
            on_poll(p, a)
        env.step(a)
        res["polls"] += 1
        res["decisions"] += int(p["n_decisions"])
    res["seconds"] = time.perf_counter() - t0
    order = np.argsort(res["game_id"], kind="stable")  # results sorted by game_id (= index in the seed schedule)
    res["game_id"] = np.array(res["game_id"], np.int64)[order]
    res["ranks"] = np.array(res["ranks"]).reshape(-1, 4)[order]
    res["scores"] = np.array(res["scores"]).reshape(-1, 4)[order]
    return res
