# SPDX-License-Identifier: Apache-2.0
"""WP-C: VecEnv through the Python API."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

import riichienv
import riichienv_ext as X
from helpers import REPO  # noqa: F401  (puts the repo root on sys.path)

EV_KEYS = ["ev_type", "ev_actor", "ev_target", "ev_pai", "ev_flags", "ev_consumed"]
KY_KEYS = ["ky_event_row", "ky_bakaze", "ky_kyoku", "ky_honba", "ky_kyotaku", "ky_oya", "ky_dora_marker",
           "ky_scores", "ky_tehais"]
OC_KEYS = ["oc_event_row", "oc_kind", "oc_actor", "oc_target", "oc_deltas", "oc_ura_markers"]
ALL_KEYS = EV_KEYS + KY_KEYS + OC_KEYS


def tenhou_rule(**kw):
    r = riichienv.GameRule.default_tenhou()
    for k, v in kw.items():
        setattr(r, k, v)
    return r


# ---- constructed rounds ------------------------------------------------------------------------------------

def layout(hands, first_draw):
    """136-permutation (load_wall format) dealing seat j (oya = seat 0) the given tile types; the oya's first draw is
    `first_draw`; the remaining tiles follow in id order."""
    used = [False] * 136

    def alloc(t):
        for i in range(t * 4, t * 4 + 4):
            if not used[i]:
                used[i] = True
                return i
        raise AssertionError(f"more than 4 copies of type {t}")

    haipai = [[alloc(t) for t in h] for h in hands]
    first = alloc(first_draw)
    rest = [i for i in range(136) if not used[i]]
    live = [first] + rest[:69]
    rinshan, dora, ura = rest[69:73], rest[73:78], rest[78:83]
    return riichienv.WallLayout(haipai, live, rinshan, dora, ura)


OYA = [0, 0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32]
S1_CHI = [3, 4, 10, 13, 16, 19, 22, 25, 27, 28, 29, 30, 33]
S2_PON = [2, 2, 11, 14, 17, 20, 23, 26, 27, 28, 29, 31, 32]
S3_JUNK = [0, 6, 7, 12, 15, 18, 21, 24, 30, 31, 32, 33, 1]
R1 = [3, 4, 14, 15, 16, 19, 20, 21, 22, 23, 24, 13, 13]
R2 = [3, 4, 23, 24, 25, 10, 11, 12, 13, 14, 15, 22, 22]
R3 = [3, 4, 14, 15, 16, 19, 20, 21, 22, 23, 24, 11, 11]


def after_3m_discard(hands, rule=None):
    env = X.VecEnv(1, [], rule=rule, threads=1)
    env.start_game_from_round(0, layout(hands, 2), [25000] * 4, 0, 0, 0, 0, seed=5)
    p = env.poll()
    assert list(p["seat"]) == [0] and p["mask"][0] >> 2 & 1
    env.step(np.array([2], dtype=np.int16))
    return env, env.poll(omniscient=True)


def outcome(p, seat):
    k = list(p["res_seat"]).index(seat)
    return int(p["res_action"][k]), int(p["res_outcome"][k])


def acts(*a):
    return np.array(a, dtype=np.int16)


def test_chi_preempted_by_pon():
    env, p = after_3m_discard([OYA, S1_CHI, S2_PON, S3_JUNK])
    assert list(p["seat"]) == [1, 2]
    env.step(acts(38, 41))
    p = env.poll(omniscient=True)
    assert outcome(p, 1) == (38, X.OUT_PREEMPTED)
    assert outcome(p, 2) == (41, X.OUT_EXECUTED)
    assert 5 in p["om_ev_type"] and 4 not in p["om_ev_type"]


def test_pon_preempted_by_ron_and_double_triple_ron():
    env, p = after_3m_discard([OYA, R1, S2_PON, S3_JUNK])
    env.step(acts(43, 41))
    p = env.poll(omniscient=True)
    assert outcome(p, 1) == (43, X.OUT_EXECUTED) and outcome(p, 2) == (41, X.OUT_PREEMPTED)
    assert list(p["om_ev_type"]).count(12) == 1

    env, p = after_3m_discard([OYA, R1, R2, S3_JUNK])
    env.step(acts(43, 43))
    p = env.poll(omniscient=True)
    assert outcome(p, 1)[1] == outcome(p, 2)[1] == X.OUT_EXECUTED
    assert list(p["om_ev_type"]).count(12) == 2 and len(p["triple_game"]) == 0

    env, p = after_3m_discard([OYA, R1, R2, R3])
    assert list(p["seat"]) == [1, 2, 3]
    env.step(acts(43, 43, 43))
    p = env.poll(omniscient=True)
    assert [outcome(p, s)[1] for s in (1, 2, 3)] == [X.OUT_ABORTED] * 3
    assert list(p["triple_game"]) == [0] and list(p["triple_aborted"]) == [True]
    assert 12 not in p["om_ev_type"] and 13 in p["om_ev_type"]

    env, p = after_3m_discard([OYA, R1, R2, R3], rule={"sanchaho_is_draw": False})
    env.step(acts(43, 43, 43))
    p = env.poll(omniscient=True)
    assert [outcome(p, s)[1] for s in (1, 2, 3)] == [X.OUT_EXECUTED] * 3
    assert list(p["triple_aborted"]) == [False] and list(p["om_ev_type"]).count(12) == 3


def test_kan_select_round_trip():
    hand = [0, 0, 8, 9, 17, 18, 26, 27, 28, 29, 24, 24, 24]
    s3 = [5 if t == 24 else t for t in S3_JUNK]
    env = X.VecEnv(1, [], threads=1)
    env.start_game_from_round(0, layout([hand, S1_CHI, S2_PON, s3], 24), [25000] * 4, 0, 0, 0, 0, seed=5)
    p = env.poll()
    assert p["mask"][0] >> 42 & 1 and not p["kan_select"][0]
    with pytest.raises(RuntimeError):
        env.step(acts(43))  # not legal; nothing applied
    env.step(acts(42))
    p = env.poll(omniscient=True)
    assert list(p["kan_select"]) == [True] and int(p["mask"][0]) == 1 << 24 and len(p["res_seat"]) == 0
    with pytest.raises(RuntimeError):
        env.step(acts(23))
    env.step(acts(24))
    p = env.poll(omniscient=True)
    assert outcome(p, 0) == (42, X.OUT_EXECUTED) and list(p["res_kan_tile"]) == [24]
    k = list(p["om_ev_type"]).index(8)
    assert list(p["om_ev_consumed"][k]) == [24] * 4
    assert list(p["kan_select"]) == [False]


def test_step_requires_poll_and_matching_length():
    env = X.VecEnv(2, [1, 2], threads=1)
    with pytest.raises(RuntimeError):
        env.step(acts())
    p = env.poll()
    with pytest.raises(RuntimeError):
        env.step(acts(*([0] * (p["n_decisions"] + 1))))


# ---- random play ---------------------------------------------------------------------------------------------

def drive_random(env, on_poll=None, max_polls=200000):
    k = 0
    while True:
        p = env.poll(omniscient=True)
        if on_poll:
            on_poll(p)
        if p["all_done"]:
            return
        env.step(env.random_actions(1000 + k))
        k += 1
        assert k < max_polls


def stream(p, prefix, s):
    """Rows of stream s as a dict of arrays."""
    out = {}
    for fam in ("ev", "ky", "oc"):
        off = p[f"{prefix}{fam}_offsets"]
        a, b = int(off[s]), int(off[s + 1])
        for key in {"ev": EV_KEYS, "ky": KY_KEYS, "oc": OC_KEYS}[fam]:
            out[key] = p[prefix + key][a:b]
    return out


class Collector:
    def __init__(self, n):
        self.n = n
        self.reset_all()
        self.finished = []

    def reset_all(self):
        self.parts = [{k: [] for k in ["om"] + [f"s{i}" for i in range(4)]} for _ in range(self.n)]

    def __call__(self, p):
        for g in range(self.n):
            if p["new_game"][g]:
                self.parts[g] = {k: [] for k in ["om"] + [f"s{i}" for i in range(4)]}
            self.parts[g]["om"].append(stream(p, "om_", g))
            for s in range(4):
                self.parts[g][f"s{s}"].append(stream(p, "", g * 4 + s))
            if p["done"][g]:
                self.finished.append((int(p["game_id"][g]), g, {k: self.cat(v) for k, v in self.parts[g].items()},
                                      p["final_scores"][g].copy(), p["final_ranks"][g].copy()))

    @staticmethod
    def cat(chunks):
        return {k: np.concatenate([c[k] for c in chunks]) for k in ALL_KEYS}


def test_streams_equal_encode_events_and_logs():
    n, games = 6, 18
    env = X.VecEnv(n, list(range(500, 500 + games)), record_logs=True, threads=2)
    col = Collector(n)
    logs = {}

    def on_poll(p):
        col(p)
        for gid, seed, gz in env.pop_finished_logs():
            logs[gid] = [json.loads(l) for l in gzip.decompress(gz).decode().splitlines()]

    drive_random(env, on_poll)
    assert sorted(f[0] for f in col.finished) == list(range(games))
    for gid, g, parts, scores, ranks in col.finished:
        log = logs[gid]
        assert log[0]["type"] == "start_game" and log[-1]["type"] == "end_game"
        assert int(scores.sum()) == 100000
        assert sorted(ranks.tolist()) == [1, 2, 3, 4]
        ref = X.encode_events(log, None)
        for k in ALL_KEYS:
            np.testing.assert_array_equal(parts["om"][k], ref[k], err_msg=f"omniscient {k} game {gid}")
        for s in range(4):
            ref = X.encode_events(log, s)
            for k in ALL_KEYS:
                np.testing.assert_array_equal(parts[f"s{s}"][k], ref[k], err_msg=f"seat {s} {k} game {gid}")
        # hidden information is hidden: other seats' draws are 255 in a perspective stream
        pv = parts["s1"]
        other = (pv["ev_type"] == 2) & (pv["ev_actor"] != 1)
        assert other.any() and (pv["ev_pai"][other] == 255).all()


def test_one_game_reproduces_riichienv_single_env():
    for seed in (3, 4, 5):
        env = X.VecEnv(1, [seed], record_logs=True, threads=1, rule=tenhou_rule())
        windows, cur = [], {}
        k = 0
        while True:
            p = env.poll()
            if p["done"][0]:
                final = p["final_scores"][0]
                break
            a = env.random_actions(seed * 1000 + k)
            k += 1
            for i, x in enumerate(a):
                seat = int(p["seat"][i])
                if p["kan_select"][i]:
                    cur[seat] = (cur[seat][0], int(x))
                else:
                    cur[seat] = (int(x), None)
            env.step(a)
            if not any(v[0] == 42 and v[1] is None for v in cur.values()):
                windows.append(cur)
                cur = {}
        (gid, s, gz), = env.pop_finished_logs()
        vlog = [json.loads(l) for l in gzip.decompress(gz).decode().splitlines()]

        rule = tenhou_rule()
        rule.seed_mode = riichienv.SeedMode.PerRound
        ref = riichienv.RiichiEnv(game_mode="4p-red-half", seed=seed, rule=rule)
        obs = ref.reset(seed=seed)
        for w in windows:
            assert set(obs) == set(w), (sorted(obs), sorted(w))
            step = {}
            for pid, o in obs.items():
                idx, kan = w[pid]
                a = X.resolve_action(o.legal_actions(), idx, kan, o.drawn_tile)
                assert a is not None
                step[pid] = a
            obs = ref.step(step)
        assert ref.done()
        assert list(ref.mjai_log) == vlog
        assert list(ref.scores()) == [int(x) for x in final]


def test_random_256_games_2000():
    n, games = 256, 2000
    env = X.VecEnv(n, list(range(10_000, 10_000 + games)), threads=None)
    seen = set()
    stats = {"polls": 0, "decisions": 0, "preempted": 0, "aborted": 0, "triple": 0, "kan_rows": 0}

    def on_poll(p):
        stats["polls"] += 1
        stats["decisions"] += int(p["n_decisions"])
        stats["kan_rows"] += int(p["kan_select"].sum())
        stats["preempted"] += int((p["res_outcome"] == X.OUT_PREEMPTED).sum())
        stats["aborted"] += int((p["res_outcome"] == X.OUT_ABORTED).sum())
        stats["triple"] += len(p["triple_game"])
        assert (p["mask"] != 0).all()
        for g in np.flatnonzero(p["done"]):
            assert int(p["final_scores"][g].sum()) == 100000
            assert int(p["game_id"][g]) not in seen
            seen.add(int(p["game_id"][g]))
        if stats["polls"] % 20 == 0:
            for g in np.flatnonzero(p["active"]):
                si = env.state_info(int(g))
                assert sum(si["scores"]) + 1000 * si["riichi_sticks"] == 100000

    drive_random(env, on_poll)
    assert seen == set(range(games))
    assert stats["preempted"] > 0 and stats["kan_rows"] > 0, stats
    print(stats)


def test_deterministic_across_threads_and_schedule_exhaustion():
    def run(threads):
        env = X.VecEnv(5, [21, 22, 23, 24], record_logs=True, threads=threads)  # 5 slots, 4 seeds
        p = env.poll()
        assert list(p["active"]) == [True] * 4 + [False] and list(p["game_id"]) == [0, 1, 2, 3, -1]
        drive_random(env)
        return {gid: gz for gid, _, gz in env.pop_finished_logs()}, env

    a, env = run(1)
    b, _ = run(4)
    assert a.keys() == b.keys() == {0, 1, 2, 3}
    assert all(gzip.decompress(a[k]) == gzip.decompress(b[k]) for k in a)
    assert env.seeds_remaining == 0
    p = env.poll()
    assert p["all_done"] and not p["active"].any()


def test_reset_game_and_start_from_round_equals_fresh_start():
    seed = 77
    env = X.VecEnv(2, [], threads=1)
    env.reset_game(0, seed)
    p0 = env.poll(omniscient=True)
    # start_game_from_round with the E1 wall of that seed == a fresh game start (same rows after start_game)
    w = riichienv.round_wall(seed, 0, 1, 0)
    env.start_game_from_round(1, riichienv.WallLayout.from_permutation(w), [25000] * 4, 0, 0, 0, 0, seed=seed)
    p1 = env.poll(omniscient=True)
    assert p1["new_game"][1] and not p1["new_game"][0]
    a, b = stream(p0, "om_", 0), stream(p1, "om_", 1)
    for k in ALL_KEYS:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    # custom scores / honba / sticks land in the kyoku row
    env.start_game_from_round(0, w, [30000, 20000, 25000, 25000], 1, 2, 3, 2, seed=seed)
    p = env.poll(omniscient=True)
    s = stream(p, "om_", 0)
    assert list(s["ky_scores"][0]) == [30000, 20000, 25000, 25000]
    assert (int(s["ky_bakaze"][0]), int(s["ky_kyoku"][0]), int(s["ky_honba"][0]), int(s["ky_kyotaku"][0]), int(s["ky_oya"][0])) == (1, 3, 3, 2, 2)
    with pytest.raises(ValueError):
        env.start_game_from_round(0, w, [1, 2, 3], 1, 2, 3, 2)  # needs 4 scores
    # decision rows come back for the dealer
    assert list(p["seat"][p["game_idx"] == 0]) == [2]


def test_log_dir_and_bad_arguments(tmp_path):
    env = X.VecEnv(2, [1, 2], log_dir=str(tmp_path), threads=1)
    drive_random(env)
    files = sorted(f.name for f in tmp_path.iterdir())
    assert len(files) == 2 and all(f.endswith(".mjai.gz") for f in files)
    line = gzip.decompress((tmp_path / files[0]).read_bytes()).decode().splitlines()[0]
    assert json.loads(line)["type"] == "start_game"
    with pytest.raises(RuntimeError):
        X.VecEnv(0, [])
    with pytest.raises(ValueError):
        X.VecEnv(1, [1], game_mode="nope")
    with pytest.raises(IndexError):
        env.state_info(5)


def test_no_seed_in_poll_or_state_info():
    env = X.VecEnv(1, [42], threads=1)
    p = env.poll(omniscient=True)
    assert not any("seed" in k for k in p)
    assert "seed" not in env.state_info(0)
    assert list(env.privileged_game_seeds()) == [42]


def test_daiminkan_with_simultaneous_chi_and_pass():
    s2 = [2, 2, 2, 11, 14, 17, 20, 23, 26, 27, 28, 29, 31]  # three 3m
    for chi_answer, chi_outcome in ((38, X.OUT_PREEMPTED), (45, X.OUT_EXECUTED)):
        env, p = after_3m_discard([OYA, S1_CHI, s2, S3_JUNK])
        assert list(p["seat"]) == [1, 2]
        assert p["mask"][1] >> 42 & 1
        env.step(acts(chi_answer, 42))
        p = env.poll(omniscient=True)
        # staged: only the kan seat is asked again, nothing resolved yet
        assert list(p["seat"]) == [2] and list(p["kan_select"]) == [True]
        assert int(p["mask"][0]) == 1 << 2 and len(p["res_seat"]) == 0 and len(p["om_ev_type"]) == 0
        env.step(acts(2))
        p = env.poll(omniscient=True)
        assert outcome(p, 1) == (chi_answer, chi_outcome)
        assert outcome(p, 2) == (42, X.OUT_EXECUTED) and list(p["res_kan_tile"][p["res_seat"] == 2]) == [2]
        assert 6 in p["om_ev_type"] and 4 not in p["om_ev_type"]  # daiminkan, no chi


def test_hidden_tiles_do_not_leak_into_perspective_stream():
    seat2_a = [0, 6, 7, 12, 15, 18, 21, 24, 30, 31, 32, 33, 1]
    seat2_b = [0, 0, 5, 10, 11, 16, 19, 22, 26, 27, 28, 29, 32]
    seat3 = [6, 7, 12, 15, 18, 21, 24, 30, 31, 32, 33, 16, 25]

    def play(seat2):
        env = X.VecEnv(1, [], threads=1)
        env.start_game_from_round(0, layout([OYA, S1_CHI, seat2, seat3], 2), [25000] * 4, 0, 0, 0, 0, seed=9)
        parts, masks = [], []
        for i in range(3):
            p = env.poll(omniscient=True)
            parts.append((stream(p, "", 0), stream(p, "om_", 0)))
            masks.append((list(p["seat"]), [int(m) for m in p["mask"]]))
            if i == 2:
                break  # seat 1 now has to discard its (hidden, differing) draw
            env.step(acts(*[2 if i == 0 else 45 for _ in p["seat"]]))
        return parts, masks

    (pa, ma), (pb, mb) = play(seat2_a), play(seat2_b)
    assert ma[:2] == mb[:2]
    n = 3
    for k in ALL_KEYS:
        np.testing.assert_array_equal(Collector.cat([x[0] for x in pa[:n]])[k], Collector.cat([x[0] for x in pb[:n]])[k], err_msg=k)
    # the omniscient streams do differ (the test would be vacuous otherwise)
    oa, ob = Collector.cat([x[1] for x in pa[:n]]), Collector.cat([x[1] for x in pb[:n]])
    assert not np.array_equal(oa["ky_tehais"], ob["ky_tehais"])
    # seat 1 drew a different (hidden) tile in the two games, yet seat 0 sees 255 in both
    assert not np.array_equal(oa["ev_pai"], ob["ev_pai"])
