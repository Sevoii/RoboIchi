# SPDX-License-Identifier: AGPL-3.0-or-later
"""WP-H: MortalAgent inside VecEnv.  Needs libriichi (`riichi`), torch, the Mortal weights, riichienv_ext."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import riichienv_ext as X  # noqa: E402
from roboichi.agents.mortal_agent import MortalAgent  # noqa: E402
from roboichi.agents.runner import play  # noqa: E402


def _report(ag, title):
    s = ag.stats
    print(f"\n[{title}] decisions={s['decisions']} encoded={s['encoded']} agree={s['mask_agree']} "
          f"disagree={s['mask_disagree']} kan_select={s['kan_select']} lib_cannot_act={s['lib_cannot_act']} "
          f"lib_actable_not_asked={s['lib_actable_not_asked']} streams={s['checked_streams']}")
    for e in s["examples"][:5] + s["unasked_examples"][:5]:
        print("   ", e)


def _assert_clean(ag):
    s = ag.stats
    assert s["mask_disagree"] == 0, ag.stats["examples"][:3]
    assert s["lib_cannot_act"] == 0 and s["no_intersection"] == 0
    assert s["lib_actable_not_asked"] == 0, s["unasked_examples"][:3]


@pytest.fixture(scope="module")
def agent():
    return MortalAgent(skip_forced=False, batch_size=256)


def test_selfplay_4_mortal_32_games_no_illegal_actions(agent):
    agent.reset_stats()
    env = X.VecEnv(32, list(range(1000, 1032)))
    logged = []

    def check(p, a):  # every answer is inside the engine mask (VecEnv.step would also raise)
        for m, x in zip(p["mask"].tolist(), a.tolist()):
            assert m >> x & 1
        logged.append(len(a))

    res = play(env, agent, on_poll=check)
    _report(agent, "4xMortal selfplay")
    assert len(res["ranks"]) == 32
    assert sum(logged) == res["decisions"] > 10000
    assert agent.stats["kan_select"] > 0, "no kan-select decision exercised"
    assert agent.stats["encoded"] == agent.stats["decisions"] == agent.stats["mask_agree"]
    _assert_clean(agent)
    # scores sum to 100000 (riichi sticks included) and ranks are a permutation
    assert (res["scores"].sum(1) == 100000).all()
    assert (np.sort(res["ranks"], 1) == np.arange(1, 5)).all()


def test_mortal_vs_random_64_games_wins_big(agent):
    agent.reset_stats()
    n = 64
    ctrl = np.zeros((n, 4), bool)
    ctrl[np.arange(n), np.arange(n) % 4] = True
    env = X.VecEnv(n, list(range(2000, 2000 + n)))
    res = play(env, agent, controlled=ctrl)
    _report(agent, "Mortal vs 3 random")
    assert len(res["ranks"]) == n and (res["game_id"] == np.arange(n)).all()
    mseat = np.arange(n) % 4
    mr = res["ranks"][np.arange(n), mseat]
    rr = (res["ranks"].sum(1) - mr) / 3.0
    print(f"mortal avg rank {mr.mean():.3f}  (random seats {rr.mean():.3f}); ranks hist {np.bincount(mr, minlength=5)[1:]}")
    assert mr.mean() < 1.5, mr.mean()
    assert (mr == 1).mean() > 0.6
    _assert_clean(agent)
    controlled_decisions = agent.stats["decisions"]
    assert 0 < controlled_decisions < res["decisions"] / 2


def test_greedy_is_deterministic():
    def run():
        ag = MortalAgent(skip_forced=True, batch_size=64)
        env = X.VecEnv(8, list(range(3000, 3008)))
        trace = []
        res = play(env, ag, on_poll=lambda p, a: trace.append(a.copy()))
        return res, np.concatenate(trace)

    r1, t1 = run()
    r2, t2 = run()
    assert (t1 == t2).all()
    assert (r1["scores"] == r2["scores"]).all()


def test_skip_forced_equals_full_eval():
    """Skipping single-action decisions gives the same play as evaluating them."""
    outs = []
    for skip in (True, False):
        ag = MortalAgent(skip_forced=skip, batch_size=64)
        env = X.VecEnv(4, list(range(3100, 3104)))
        outs.append(play(env, ag)["scores"])
    assert (outs[0] == outs[1]).all()


def test_sampling_is_legal_and_differs_from_greedy():
    ag = MortalAgent(greedy=False, temperature=1.0, seed=5, skip_forced=True)
    env = X.VecEnv(4, list(range(3200, 3204)))
    res = play(env, ag)  # env.step validates the masks
    assert len(res["ranks"]) == 4
    ag2 = MortalAgent(greedy=True, skip_forced=True)
    res2 = play(X.VecEnv(4, list(range(3200, 3204))), ag2)
    assert not (res["scores"] == res2["scores"]).all()


def test_batch_encoder_matches_single_encoder():
    a = MortalAgent(skip_forced=True, use_batch_encoder=True)
    b = MortalAgent(skip_forced=True, use_batch_encoder=False)
    e1 = X.VecEnv(4, list(range(3300, 3304)))
    e2 = X.VecEnv(4, list(range(3300, 3304)))
    assert (play(e1, a)["scores"] == play(e2, b)["scores"]).all()


def test_arena_protocol_1v3_vs_random():
    from roboichi.arena.core import run_arena
    ag = MortalAgent(skip_forced=False)
    res = run_arena(ag, "random", "0:3", mode="1v3", slots=12)
    _report(ag, "arena 1v3")
    _assert_clean(ag)
    assert ag.stats["encoded"] > 500
    text = str(res.__dict__ if hasattr(res, "__dict__") else res)
    assert text
