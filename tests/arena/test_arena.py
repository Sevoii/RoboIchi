# SPDX-License-Identifier: Apache-2.0
"""WP-E: duplicate arena tests (need the built riichienv_ext module)."""
from __future__ import annotations

import gzip
import json
from collections import defaultdict

import numpy as np
import pytest

pytest.importorskip("riichienv_ext")

from roboichi.arena import (BATCH_KEYS, AgentBatch, RandomAgent, SeatAgent, TsumogiriAgent, FirstLegalAgent,
                            compute_stats, paired_metric, parse_seeds, run_arena)


class Spy(SeatAgent):
    """Wraps a policy; records which seats it was asked about per (slot, game epoch) and validates the batches."""

    name = "spy"

    def __init__(self, inner, tag="spy"):
        super().__init__()
        self.inner = inner
        self.name = tag
        self.epoch = defaultdict(int)         # (slot, seat) -> number of new_game flags seen
        self.seats = defaultdict(set)         # (slot, epoch-per-seat-stream) -> seats
        self.games = []                       # list of seat sets, one per game
        self.n_batches = 0
        self.n_rows = 0
        self.slots_seen = set()
        self.first_events_ok = True

    def act(self, batch):
        self.n_batches += 1
        self.n_rows += len(batch)
        d = batch.as_dict()
        assert set(d) <= BATCH_KEYS, set(d) - BATCH_KEYS
        assert not any("seed" in k or k.startswith("om_") or k == "game_id" for k in d)
        for i in range(len(batch)):
            slot, seat = int(batch.game_idx[i]), int(batch.seat[i])
            self.slots_seen.add(slot)
            ev = batch.row_events(i)
            if batch.new_game[i]:
                self.epoch[(slot, seat)] += 1
                assert len(ev["ev_type"]) > 0 and ev["ev_type"][0] == 0, "new game must start with start_game"
            # perspective only: foreign draws and foreign initial hands are hidden
            t, a, p = ev["ev_type"], ev["ev_actor"], ev["ev_pai"]
            foreign_draw = (t == 2) & (a != seat)
            assert np.all(p[foreign_draw] == 255)
            for r in range(len(ev["ky_tehais"])):
                for s in range(4):
                    if s != seat:
                        assert np.all(ev["ky_tehais"][r, s] == 255)
            self.seats[(slot, self.epoch[(slot, seat)], seat)].add(seat)
        return self.inner.act(batch)


@pytest.mark.parametrize("via_factory", [False, True])
def test_callable_rule_hook_rejects_before_play(monkeypatch, via_factory):
    import sys

    import riichienv_ext

    rule = object()

    def policy(batch):
        pytest.fail("rejected agent reached play")

    def reject(received_rule):
        assert received_rule is rule
        raise ValueError("rule rejected by callable")

    def unexpected_env(*args, **kwargs):
        pytest.fail("arena constructed VecEnv after rule rejection")

    policy.check_rule = reject
    monkeypatch.setattr(riichienv_ext, "VecEnv", unexpected_env)
    if via_factory:
        monkeypatch.setattr(sys.modules[__name__], "rejecting_policy_factory", lambda: policy, raising=False)
    spec = f"{__name__}:rejecting_policy_factory" if via_factory else policy

    with pytest.raises(ValueError, match="rule rejected by callable"):
        run_arena(spec, "first", [0], rule=rule)


def test_parse_seeds():
    assert parse_seeds("0:3,10,12:14") == [0, 1, 2, 10, 12, 13]
    with pytest.raises(ValueError):
        parse_seeds("1,1")


def test_stats_hand_computed():
    # 2 seeds, 1v3 -> 4 variants; challenger always 1st
    S, V = 2, 4
    ranks = np.zeros((S, V, 4), dtype=np.uint8)
    scores = np.zeros((S, V, 4), dtype=np.int32)
    assign = [[0 if s == v else 1 for s in range(4)] for v in range(4)]
    for s in range(S):
        for v in range(V):
            order = [v] + [x for x in range(4) if x != v]
            for r, seat in enumerate(order):
                ranks[s, v, seat] = r + 1
                scores[s, v, seat] = [40000, 30000, 20000, 10000][r]
    ag, paired = compute_stats(ranks, scores, assign, ["c", "b"])
    assert ag[0].overall.rank_counts == [8, 0, 0, 0] and ag[0].overall.avg_pts == 90
    assert ag[1].overall.rank_counts == [0, 8, 8, 8] and ag[1].overall.avg_rank == 3.0
    assert ag[1].overall.avg_pts == (45 + 0 - 135) / 3
    assert paired["avg_pts"].mean == pytest.approx(90 - (-30))
    assert paired["avg_rank"].mean == pytest.approx(1 - 3)
    assert paired["score_delta"].mean == pytest.approx(15000 - (-5000))
    assert paired["avg_pts"].se == 0
    m = paired_metric(np.array([1.0, 2.0, 3.0, 4.0]))
    assert m.mean == 2.5 and m.se == pytest.approx(np.std([1, 2, 3, 4], ddof=1) / 2)
    assert m.ci_low == pytest.approx(m.mean - 1.959964 * m.se, abs=1e-4)


def test_random_vs_random_ci_covers_zero():
    res = run_arena(RandomAgent(1), RandomAgent(2), "0:150", mode="1v3", slots=128, threads=4)
    assert res.n_games == 600
    for k, m in res.paired.items():
        assert m.ci_low < 0 < m.ci_high, (k, m)
    json.loads(res.to_json())
    assert "Paired" in res.summary()


def test_random_beats_weak_1v3():
    res = run_arena("random", "weak", "0:100", mode="1v3", slots=128, threads=4)
    m = res.paired["avg_pts"]
    assert m.ci_low > 0, m
    assert res.paired["avg_rank"].ci_high < 0
    assert res.paired["score_delta"].ci_low > 0
    # weak agent never wins a hand: its score can only fall
    assert res.agents[1].overall.avg_score_delta < 0


def test_seat_rotation_1v3_and_no_leaks(tmp_path):
    chal = Spy(RandomAgent(3), "chal")
    base = Spy(RandomAgent(4), "base")
    seeds = list(range(100, 112))
    res = run_arena(chal, base, seeds, mode="1v3", slots=16, threads=2, log_dir=str(tmp_path))
    # per-seat bookkeeping from the stats: challenger sat once per seed at every seat, baseline thrice
    assert [s.instances for s in res.agents[0].per_seat] == [len(seeds)] * 4
    assert [s.instances for s in res.agents[1].per_seat] == [3 * len(seeds)] * 4
    assert res.agents[0].overall.instances == 4 * len(seeds)
    assert res.agents[1].overall.instances == 12 * len(seeds)
    assert res.ranks.shape == (len(seeds), 4, 4)
    # the spy saw exactly one seat per game and each (slot, seat) stream got its new_game flags
    assert sum(chal.epoch.values()) == 4 * len(seeds)
    assert sum(base.epoch.values()) == 12 * len(seeds)
    assert chal.slots_seen and max(chal.slots_seen) < 16
    # logs: one per (seed, variant); all variants of a seed deal the same first hand and dora indicator
    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 4 * len(seeds)
    for sd in seeds:
        firsts = []
        for v in range(4):
            lines = gzip.open(tmp_path / f"seed{sd:016x}_v{v}.mjai.gz", "rt").read().splitlines()
            sk = next(json.loads(l) for l in lines if '"start_kyoku"' in l)
            firsts.append((sk["dora_marker"], sk["tehais"]))
        assert all(f == firsts[0] for f in firsts)


def test_2v2_swap_bookkeeping(tmp_path):
    a, b = Spy(RandomAgent(5), "A"), Spy(RandomAgent(6), "B")
    seeds = list(range(8))
    res = run_arena(a, b, seeds, mode="2v2", slots=8, threads=2)
    assert res.assignment == [[0, 1, 0, 1], [1, 0, 1, 0]]
    assert res.ranks.shape == (8, 2, 4)
    for ag in res.agents:
        assert [s.instances for s in ag.per_seat] == [len(seeds)] * 4  # each agent sits at every seat once per seed
        assert ag.overall.instances == 4 * len(seeds)
    # A owns two seats per game: 2 streams per game, B likewise
    assert sum(a.epoch.values()) == 2 * res.n_games == sum(b.epoch.values())
    # even seats belong to A in variant 0, odd seats in variant 1: A's even-seat streams == odd-seat streams
    ev = sum(v for (slot, s), v in a.epoch.items() if s % 2 == 0)
    od = sum(v for (slot, s), v in a.epoch.items() if s % 2 == 1)
    assert ev == od == 2 * len(seeds)


def test_agents_get_events_consistent_with_game_flow():
    class Counter(SeatAgent):
        name = "counter"

        def new_state(self):
            return {"tsumo": 0, "events": 0}

        def observe(self, state, seat, ev):
            state["events"] += len(ev["ev_type"])
            state["tsumo"] += int(np.sum((ev["ev_type"] == 2) & (ev["ev_actor"] == seat)))

        def decide(self, state, seat, mask, kan_select):
            return (mask & -mask).bit_length() - 1

    c = Counter()
    res = run_arena(c, FirstLegalAgent(), "0:6", mode="1v3", slots=8, threads=1)
    assert res.n_games == 24 and res.n_decisions > 0
    assert all(st["events"] > 0 for st in c._states.values())


def test_determinism_across_thread_counts():
    outs = []
    for th in (1, 3, 8):
        r = run_arena(RandomAgent(7), TsumogiriAgent(), "0:24", mode="1v3", slots=24, threads=th)
        outs.append((r.ranks.copy(), r.scores.copy(), r.n_decisions))
    for o in outs[1:]:
        assert np.array_equal(o[0], outs[0][0]) and np.array_equal(o[1], outs[0][1]) and o[2] == outs[0][2]
    # and across repeated runs 2v2
    r1 = run_arena(RandomAgent(8), RandomAgent(9), "0:12", mode="2v2", slots=12, threads=2)
    r2 = run_arena(RandomAgent(8), RandomAgent(9), "0:12", mode="2v2", slots=12, threads=5)
    assert np.array_equal(r1.scores, r2.scores)
