# SPDX-License-Identifier: Apache-2.0
"""Duplicate match runner, ModelAgent and the bootstrap statistics (CPU, tiny model)."""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("riichienv_ext")
torch = pytest.importorskip("torch")

from roboichi.arena import (PollRandomAgent, default_env_factory, make_seating, match_stats, play_match,  # noqa: E402
                            required_walls, stable_dan)
from roboichi.arena.model_agent import ModelAgent, model_config_from_json  # noqa: E402
from roboichi.arena.stats import group_features  # noqa: E402
from roboichi.model.config import preset  # noqa: E402
from roboichi.model.model import MahjongModel  # noqa: E402
from roboichi.train import ckpt as ckptio  # noqa: E402


@pytest.fixture(scope="module")
def export_dir(tmp_path_factory):
    torch.manual_seed(0)
    cfg = {"model": {"preset": "tiny", "n_prelude": 1, "n_core": 1, "n_coda": 1, "n_loops": 2},
           "moe": {"balance": "loss"}, "data": {"max_len": 2048}}
    mcfg = model_config_from_json(cfg)
    model = MahjongModel(mcfg)
    d = tmp_path_factory.mktemp("exp") / "best_1"
    ckptio.export_model(d, model.state_dict(), 1, cfg)
    return d


def env_factory():
    return default_env_factory(threads=2)


# ---------------------------------------------------------------------------------------------------- seating
def test_seating_1v3_and_2v2_cover_every_seat():
    s = make_seating("1v3", ["a", "b"])
    assert len(s) == 4 and sorted(r.index("a") for r in s) == [0, 1, 2, 3]
    assert all(r.count("a") == 1 and r.count("b") == 3 for r in s)
    s = make_seating("2v2", ["a", "b"])
    assert len(s) == 2 and all(r.count("a") == 2 for r in s)
    for seat in range(4):
        assert {r[seat] for r in s} == {"a", "b"}
    with pytest.raises(ValueError):
        make_seating("1v3", ["a", "b", "c"])


class OmniRandom(PollRandomAgent):
    needs_omniscient = True


def test_walls_shared_across_rotations_and_seats_rotate():
    """Every wall is played once per seating, all games of a wall start with the same deal, other walls differ."""
    first = {}  # game_id -> haipai of the first kyoku (all four hands)

    def spy(p, actions):
        off = p["om_ky_offsets"]
        for slot in np.flatnonzero(np.diff(off) > 0):
            g = int(p["game_id"][slot])
            if g >= 0 and g not in first:
                first[g] = p["om_ky_tehais"][off[slot]].copy()

    res = play_match(env_factory(), {"a": OmniRandom(1, name="a"), "b": PollRandomAgent(2)}, "1v3", n_walls=3, seed=40,
                     slots=12, on_poll=spy)
    assert res.ranks.shape == (3, 4, 4) and list(res.seeds) == [40, 41, 42]
    assert len(first) == 12
    for w in range(3):
        for r in range(1, 4):
            assert np.array_equal(first[4 * w], first[4 * w + r])
    assert not np.array_equal(first[0], first[4]) and not np.array_equal(first[4], first[8])
    # the challenger sits at seat r in rotation r, i.e. at every seat once per wall
    assert {tuple(x) for x in np.argwhere(res.seating == 0)} == {(r, r) for r in range(4)}
    assert (np.sort(res.ranks, -1) == np.arange(1, 5)).all()  # every game ranks 1..4


# ---------------------------------------------------------------------------------------------- exactly-once answers
class Wrapped(PollRandomAgent):
    def __init__(self, mode, **kw):
        super().__init__(**kw)
        self.mode = mode

    def act(self, poll):
        out = super().act(poll)
        if self.mode == "drop" and (out >= 0).any():
            out[np.flatnonzero(out >= 0)[0]] = -1
        if self.mode == "all":  # answers foreign rows as well
            self.controlled = None
            out = super().act(poll)
        return out


def test_every_row_answered_exactly_once_and_violations_raise():
    calls = {"rows": 0}

    def count(p, actions):
        calls["rows"] += len(actions)
        assert (actions >= 0).all()

    res = play_match(env_factory(), {"a": PollRandomAgent(1), "b": PollRandomAgent(2)}, "2v2", n_walls=2, seed=0,
                     on_poll=count)
    assert calls["rows"] == res.n_decisions > 0
    assert sum(res.agent_decisions.values()) == res.n_decisions
    with pytest.raises(RuntimeError, match="unanswered"):
        play_match(env_factory(), {"a": Wrapped("drop", seed=1), "b": PollRandomAgent(2)}, "2v2", 1)
    with pytest.raises(RuntimeError, match="foreign"):
        play_match(env_factory(), {"a": Wrapped("all", seed=1), "b": PollRandomAgent(2)}, "2v2", 1)


# --------------------------------------------------------------------------------------------------- ModelAgent
class Legal(ModelAgent):
    """Records that every answer is inside the engine mask (and kan-select rows inside bits 0-33)."""

    def act(self, poll):
        out = super().act(poll)
        sel = out >= 0
        m = poll["mask"][sel]
        assert (((m >> out[sel].astype(np.uint64)) & np.uint64(1)) == 1).all()
        ks = poll["kan_select"][sel]
        assert (out[sel][ks] < 34).all()
        self.n_checked = getattr(self, "n_checked", 0) + int(sel.sum())
        return out


@pytest.mark.parametrize("greedy", [True, False])
def test_model_agent_legal_actions_vs_random(export_dir, greedy):
    ours = Legal(export_dir, device="cpu", greedy=greedy, temperature=None if greedy else 1.0, amp=None, batch_size=8,
                 skip_forced=False)
    res = play_match(env_factory(), {"ours": ours, "random": PollRandomAgent(3)}, "1v3", n_walls=2, seed=7)
    assert res.n_games == 8 and ours.n_checked > 0
    assert ours.stats["model_rows"] == ours.stats["decisions"] == ours.n_checked
    assert ours.stats["kan_select"] >= 0
    st = res.stats(n_boot=50)
    assert set(st["agents"]) == {"ours", "random"}


def test_model_agent_greedy_deterministic_and_batch_invariant(export_dir):
    def run(batch_size):
        ours = ModelAgent(export_dir, device="cpu", amp=None, batch_size=batch_size)
        return play_match(env_factory(), {"ours": ours, "random": PollRandomAgent(3)}, "2v2", n_walls=1, seed=11)

    r1, r2 = run(64), run(2)
    assert np.array_equal(r1.scores, r2.scores) and r1.n_decisions == r2.n_decisions


def test_model_agent_vs_model_agent_and_config(export_dir):
    a = ModelAgent(export_dir, device="cpu", amp=None, name="a")
    b = ModelAgent(export_dir, device="cpu", amp=None, greedy=False, seed=1, name="b")
    assert a.mcfg.d_model == preset("tiny").d_model and a.max_len == 2048
    res = play_match(env_factory(), {"a": a, "b": b}, "2v2", n_walls=1, seed=5)
    assert res.n_games == 2


def test_model_agent_needs_commit(export_dir):
    import riichienv_ext as X
    env = X.VecEnv(2, np.arange(2, dtype=np.uint64))
    ag = ModelAgent(export_dir, device="cpu", amp=None)
    p = env.poll(omniscient=True)
    a = ag.act(p)
    env.step(a)
    with pytest.raises(RuntimeError, match="commit"):
        ag.act(env.poll(omniscient=True))
    with pytest.raises(ValueError, match="omniscient"):
        ModelAgent(export_dir, device="cpu", amp=None).act(X.VecEnv(1, [1]).poll())


# -------------------------------------------------------------------------------------------------------- stats
def test_group_features_and_bootstrap_ci_synthetic():
    rng = np.random.default_rng(0)
    G = 400
    # agent 0 is clearly better: sits in a [G, 4, 4] match with 1v3 seating
    seating = np.array([[0 if s == r else 1 for s in range(4)] for r in range(4)])
    ranks = np.zeros((G, 4, 4), np.int8)
    scores = np.zeros((G, 4, 4), np.int32)
    for g in range(G):
        for r in range(4):
            order = rng.permutation(4)  # random ranking, then promote agent 0 with prob .4 to first
            if rng.random() < 0.4:
                order = np.concatenate([[r], order[order != r]])
            ranks[g, r, order] = np.arange(1, 5)
            scores[g, r] = np.array([40000, 30000, 20000, 10000])[ranks[g, r] - 1]
    st = match_stats(ranks, scores, seating, ["us", "them"], n_boot=500, seed=1)
    us, them = st["agents"]["us"], st["agents"]["them"]
    assert us["instances"] == G * 4 and them["instances"] == G * 12
    assert abs(sum(us["rank_dist"]) - 1) < 1e-12
    assert us["avg_rank"]["mean"] == pytest.approx(ranks[:, np.arange(4), np.arange(4)].mean())
    for k in ("avg_rank", "avg_pts", "rank1", "rank4"):
        assert us[k]["ci_low"] <= us[k]["mean"] <= us[k]["ci_high"]
    d = st["diff"]["us - them"]
    assert d["avg_rank"]["mean"] < 0 and d["avg_rank"]["ci_high"] < 0  # significantly better
    assert d["avg_pts"]["ci_low"] > 0
    # CI width ~ 1.96 sd / sqrt(G) of the per-wall values
    F = group_features(ranks, scores, seating, 0)
    half = 1.96 * F[:, 0].std(ddof=1) / np.sqrt(G)
    assert (us["avg_rank"]["ci_high"] - us["avg_rank"]["ci_low"]) / 2 == pytest.approx(half, rel=0.2)


def test_bootstrap_coverage_is_nominal_on_null_data():
    rng = np.random.default_rng(3)
    seating = np.array([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
    hit, trials, G = 0, 60, 120
    for t in range(trials):
        ranks = np.stack([[rng.permutation(4) + 1 for _ in range(4)] for _ in range(G)]).astype(np.int8)
        scores = np.zeros_like(ranks, dtype=np.int32) + 25000
        d = match_stats(ranks, scores, seating, ["x", "y"], n_boot=300, seed=t)["diff"]["x - y"]["avg_rank"]
        hit += d["ci_low"] <= 0 <= d["ci_high"]
    assert hit / trials > 0.85  # nominal 95%; loose for 60 trials


def test_stable_dan_and_required_walls():
    # uniform distribution: (90 + 45) = 135 per 4th-place share 1 -> dan 7 exactly
    assert float(stable_dan(0.25, 0.25, 0.25)) == pytest.approx(7.0)
    assert stable_dan(0.3, 0.3, 0.1) > stable_dan(0.25, 0.25, 0.25) > stable_dan(0.2, 0.2, 0.35)
    assert required_walls(1.0, 0.1) == 385
