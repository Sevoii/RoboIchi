# SPDX-License-Identifier: Apache-2.0
"""Live adapter (`LiveTokenizer`) == shard-style batch tokenization of the finished game.

The harness drives a VecEnv with a policy, keeps its own bookkeeping of the *executed* decisions (shard-style
rows: event row = last row of the game stream when the decision was asked; preempted decisions have no row; the
three rons of an aborted sanchahou are labelled `pass` like the shards do), and after every finished game compares
the live tokens (4 player views + omniscient) and decision positions with `tokenize_game(encode_events(log))`.
"""
from __future__ import annotations

import gzip
import json
import random

import numpy as np
import pytest

import riichienv_ext as X
from helpers import REPO  # noqa: F401
from test_tokenizer import assert_same
from test_vecenv import OYA, R1, R2, R3, S1_CHI, S2_PON, S3_JUNK, layout, tenhou_rule
from tokview import KIND, kinds_of

SKIP = ("pos_shift", "n_dropped_rounds")


class Harness:
    def __init__(self, env, n_slots, aux=False, check_positions=True):
        self.env, self.n = env, n_slots
        self.live = X.LiveTokenizer(n_slots, aux=aux)
        self.aux = aux
        self.nrows = [0] * n_slots
        self.rows = [[] for _ in range(n_slots)]       # committed shard-style decision rows
        self.held = [dict() for _ in range(n_slots)]   # seat -> [row, ...] awaiting their resolution
        self.pos = [dict() for _ in range(n_slots)]    # seat -> [pos of every asked row] (parallel to held)
        self.committed_pos = [dict() for _ in range(n_slots)]
        self.last_rows = []
        self.finished = []     # (slot, n_checked)
        self.stats = {"preempted": 0, "aborted": 0, "executed": 0, "games": 0, "kan_select": 0}
        self.p = None
        self.logs = {}

    def reset_slot(self, g):
        self.nrows[g] = 0
        self.rows[g] = []
        self.held[g] = {}
        self.committed_pos[g] = {}

    def poll(self):
        env = self.env
        p = env.poll(omniscient=True)
        self.p = p
        pos = self.live.observe(p)
        n = self.n
        for g in range(n):
            if p["new_game"][g]:
                self.reset_slot(g)
        # resolutions -> commit / drop the held rows
        for k in range(len(p["res_game"])):
            g, s, out = int(p["res_game"][k]), int(p["res_seat"][k]), int(p["res_outcome"][k])
            if p["new_game"][g]:
                continue
            held = self.held[g].pop(s, [])
            if out == X.OUT_PREEMPTED:
                self.stats["preempted"] += 1
                continue
            self.stats["executed" if out == X.OUT_EXECUTED else "aborted"] += 1
            for (row, ps) in held:
                ev, player, act, mask, ks = row
                if out == X.OUT_ABORTED and act == 43:
                    act = 45  # shard labelling of a sanchahou window
                self.rows[g].append((ev, player, act, mask, ks))
                self.committed_pos[g].setdefault(player, []).append(ps)
        for g in range(n):
            self.nrows[g] += int(p["om_ev_offsets"][g + 1] - p["om_ev_offsets"][g])
        self.last_rows = []
        for i in range(int(p["n_decisions"])):
            g, s = int(p["game_idx"][i]), int(p["seat"][i])
            self.last_rows.append((g, s, int(p["mask"][i]), bool(p["kan_select"][i]), int(pos[i])))
        self.stats["kan_select"] += int(np.sum(p["kan_select"]))
        # finished games
        for gid, seed, gz in env.pop_finished_logs():
            self.logs[gid] = [json.loads(l) for l in gzip.decompress(gz).decode().splitlines()]
        for g in range(n):
            if p["done"][g]:
                self.check_game(g)
        return p

    def step(self, actions):
        actions = np.asarray(actions, np.int16)
        self.live.set_actions(actions)
        for (g, s, mask, ks, pos), a in zip(self.last_rows, actions):
            row = (self.nrows[g] - 1, s, int(a), mask, ks)
            self.held[g].setdefault(s, []).append((row, pos))
        self.env.step(actions)

    def check_game(self, g):
        log = self.logs.pop(int(self.p["game_id"][g]))
        tables = X.encode_events(log, None)
        rows = sorted(self.rows[g], key=lambda r: (r[0], r[1], r[4]))
        game = dict(tables)
        game["dec_event_row"] = np.array([r[0] for r in rows], np.int64)
        game["dec_player"] = np.array([r[1] for r in rows], np.uint8)
        game["dec_action"] = np.array([r[2] for r in rows], np.uint8)
        game["dec_mask"] = np.array([r[3] for r in rows], np.uint64)
        game["dec_kan_select"] = np.array([r[4] for r in rows], bool)
        assert self.nrows[g] == len(tables["ev_type"])
        for s in (None, 0, 1, 2, 3):
            live = self.live.tokens(g, s, max_len=10**6)
            batch = X.tokenize_game(game, seat=s, omniscient=s is None, aux=self.aux, max_len=10**6)
            assert_same(live, batch, (g, s), skip=SKIP)
            if s is not None:
                # the position the policy was given for every executed decision == the batch decision position
                got = [pp for pp in self.committed_pos[g].get(s, [])]
                assert got == [int(x) for x in batch["dec_pos"]], (g, s)
        assert self.live.final_scores(g) == [int(x) for x in self.p["final_scores"][g]]
        self.stats["games"] += 1


def random_policy(env, rng):
    return lambda p: env.random_actions(rng.randrange(1 << 30))


def greedy_policy(rng, p_greedy=0.85):
    """prefers ron > pon > kan > chi > riichi: forces preemption / double ron / kan windows"""
    order = [43, 41, 42, 38, 39, 40, 37]

    def pol(p):
        out = []
        for m, ks in zip(p["mask"], p["kan_select"]):
            m = int(m)
            legal = [i for i in range(46) if m >> i & 1]
            if ks:
                out.append(rng.choice(legal))
                continue
            pick = next((i for i in order if m >> i & 1), None)
            if pick is not None and rng.random() < p_greedy:
                out.append(pick)
            else:
                out.append(rng.choice(legal))
        return np.array(out, np.int16)

    return pol


def run(env, n_slots, policy, aux=False, max_polls=200000):
    h = Harness(env, n_slots, aux=aux)
    for _ in range(max_polls):
        p = h.poll()
        if p["all_done"]:
            break
        h.step(policy(p))
    else:
        raise AssertionError("did not finish")
    return h


@pytest.mark.parametrize("name", ["random", "greedy"])
def test_live_equals_batch_vecenv_games(name):
    n, games = 8, 24
    env = X.VecEnv(n, list(range(900, 900 + games)), record_logs=True, threads=2)
    rng = random.Random(5)
    pol = random_policy(env, rng) if name == "random" else greedy_policy(rng)
    h = run(env, n, pol)
    print(name, h.stats)
    assert h.stats["games"] == games
    assert h.stats["preempted"] > 0 or name == "random"
    if name == "greedy":
        assert h.stats["kan_select"] > 0


def test_live_equals_batch_with_aux():
    env = X.VecEnv(2, [31, 32], record_logs=True, threads=1)
    h = run(env, 2, greedy_policy(random.Random(1)), aux=True)
    assert h.stats["games"] == 2


# --------------------------------------------------------------------------------------------------------------
# constructed windows
# --------------------------------------------------------------------------------------------------------------
def constructed(hands, answers, rule=None, first_draw=2, tail_seed=3):
    """Start one game from a crafted round (oya discards 3m with decision `2`), answer the first response window with
    `answers` ({seat: idx}) and the rest of the game with random actions; compare everything live vs batch."""
    env = X.VecEnv(1, [], rule=rule, record_logs=True, threads=1)
    env.start_game_from_round(0, layout(hands, first_draw), [25000] * 4, 0, 0, 0, 0, seed=5)
    h = Harness(env, 1)
    rng = random.Random(tail_seed)
    state = {"window": 0}
    first = []

    def pol(p):
        if state["window"] == 0 and int(p["seat"][0]) == 0 and p["mask"][0] >> 2 & 1 and not p["kan_select"][0]:
            state["window"] = 1
            return np.array([2], np.int16)
        if state["window"] == 1:
            state["window"] = 2
            first.append(list(map(int, p["seat"])))
            return np.array([answers[int(s)] for s in p["seat"]], np.int16)
        if state["window"] == 2 and bool(p["kan_select"].any()):
            return np.array([int(np.log2(int(m) & -int(m))) for m in p["mask"]], np.int16)
        state["window"] = 3
        return env.random_actions(rng.randrange(1 << 30))

    for _ in range(100000):
        p = h.poll()
        if p["all_done"]:
            break
        h.step(pol(p))
    return h, first[0]


def tokens_of(h, seat):
    return h.live.tokens(0, seat, max_len=10**6)


def test_constructed_chi_preempted_by_pon():
    h, seats = constructed([OYA, S1_CHI, S2_PON, S3_JUNK], {1: 38, 2: 41})
    assert seats == [1, 2] and h.stats["preempted"] >= 1 and h.stats["games"] == 1
    o = tokens_of(h, 1)  # seat 1's chi was preempted: no ACT_CHI, no decision at that OPP_TURN
    ks = kinds_of(o)
    assert "ACT_CHI" not in ks[: ks.index("OPP_CALL") + 1]
    i = ks.index("OPP_CALL")
    assert ks[i - 1] == "OPP_TURN" and o["sub"][i] == 1  # the opponent's pon follows the discard directly
    assert (o["dec_pos"] != i - 1).all()
    o = tokens_of(h, 2)  # the pon is executed: ACT_PON follows the OPP_TURN
    ks = kinds_of(o)
    assert ks[ks.index("ACT_PON") - 1] == "OPP_TURN"


def test_constructed_pon_preempted_by_ron_double_and_triple():
    h, _ = constructed([OYA, R1, S2_PON, S3_JUNK], {1: 43, 2: 41})
    o = tokens_of(h, 2)
    ks = kinds_of(o)
    assert "ACT_PON" not in ks[:8] and ks[3:6].count("ROUND_END") >= 0
    i = ks.index("ROUND_END")
    assert ks[i - 1] == "OPP_TURN" and o["sub"][i] == 1  # ron right after the discard, nothing of ours in between
    o = tokens_of(h, 1)
    ks = kinds_of(o)
    i = ks.index("ROUND_END")
    assert ks[i - 2:i] == ["OPP_TURN", "ACT_AGARI"]

    h, _ = constructed([OYA, R1, R2, S3_JUNK], {1: 43, 2: 43})  # double ron
    ks = kinds_of(tokens_of(h, 2))
    i = ks.index("ROUND_END")
    assert ks[i - 2:i + 2] == ["OPP_TURN", "ACT_AGARI", "ROUND_END", "ROUND_END"]

    # sanchahou (Tenhou rule: three rons abort the round): all three ACT_AGARI, ROUND_END(sanchahou)
    h, _ = constructed([OYA, R1, R2, R3], {1: 43, 2: 43, 3: 43})
    assert h.stats["aborted"] == 3
    for s in (1, 2, 3):
        o = tokens_of(h, s)
        ks = kinds_of(o)
        i = ks.index("ROUND_END")
        assert ks[i - 2:i + 1] == ["OPP_TURN", "ACT_AGARI", "ROUND_END"] and o["sub"][i] == 8
        assert o["dec_target"][np.flatnonzero(o["dec_pos"] == i - 2)[0]] == 43
    o = tokens_of(h, 0)
    i = kinds_of(o).index("ROUND_END")
    assert o["sub"][i] == 8

    # triple ron allowed by the rule: three hora rows, three executed rons
    h, _ = constructed([OYA, R1, R2, R3], {1: 43, 2: 43, 3: 43}, rule=tenhou_rule(sanchaho_is_draw=False))
    ks = kinds_of(tokens_of(h, 3))
    i = ks.index("ROUND_END")
    assert ks[i - 2:i + 3] == ["OPP_TURN", "ACT_AGARI", "ROUND_END", "ROUND_END", "ROUND_END"]


def test_constructed_kan_window_vs_chi():
    s2 = [2, 2, 2, 11, 14, 17, 20, 23, 26, 27, 28, 29, 31]  # three 3m: daiminkan
    for chi_answer, executed in ((38, False), (45, True)):
        h, seats = constructed([OYA, S1_CHI, s2, S3_JUNK], {1: chi_answer, 2: 42})
        assert seats == [1, 2] and h.stats["kan_select"] >= 1
        o = tokens_of(h, 2)
        ks = kinds_of(o)
        i = ks.index("ACT_KAN")
        assert ks[i - 1] == "OPP_TURN" and ks[i + 1] == "ACT_KAN_SELECT" and o["sub"][i + 1] == 2
        o1 = tokens_of(h, 1)
        k1 = kinds_of(o1)
        j = k1.index("OPP_CALL")
        assert k1[j - 1] == ("ACT_PASS" if executed else "OPP_TURN")
        assert ("ACT_CHI" in k1[:j]) is False


def test_kan_select_position_is_the_tentative_act_kan():
    s2 = [2, 2, 2, 11, 14, 17, 20, 23, 26, 27, 28, 29, 31]
    env = X.VecEnv(1, [], record_logs=True, threads=1)
    env.start_game_from_round(0, layout([OYA, S1_CHI, s2, S3_JUNK], 2), [25000] * 4, 0, 0, 0, 0, seed=5)
    live = X.LiveTokenizer(1)
    p = env.poll(omniscient=True)
    live.observe(p)
    a = np.array([2], np.int16)
    live.set_actions(a)
    env.step(a)
    p = env.poll(omniscient=True)
    pos = live.observe(p)
    assert list(p["seat"]) == [1, 2]
    a = np.array([45, 42], np.int16)
    live.set_actions(a)
    env.step(a)
    p = env.poll(omniscient=True)
    pos = live.observe(p)
    assert list(p["kan_select"]) == [True]
    o = live.tokens(0, 2)
    assert kinds_of(o)[int(pos[0])] == "ACT_KAN" and int(pos[0]) == len(o["kind"]) - 1
    assert len(live.tokens(0, 1)["kind"]) == int(pos[0])  # seat 1 (held pass) has not emitted anything yet


# --------------------------------------------------------------------------------------------------------------
# new_game / auto reset
# --------------------------------------------------------------------------------------------------------------
def test_auto_reset_and_reset_game():
    env = X.VecEnv(2, [41, 42, 43, 44, 45], record_logs=True, threads=1)  # 2 slots, 5 games: slots restart
    rng = random.Random(9)
    h = run(env, 2, random_policy(env, rng))
    assert h.stats["games"] == 5

    # reset_game in the middle of a game: held decisions / tokens of the abandoned game are dropped
    env = X.VecEnv(2, [51, 52], record_logs=True, threads=1)
    h = Harness(env, 2)
    pol = random_policy(env, rng)
    for _ in range(40):
        p = h.poll()
        h.step(pol(p))
    assert h.live.n_tokens(0, 0) > 10
    env.reset_game(0, 777)
    p = h.poll()
    assert p["new_game"][0] and not p["new_game"][1]
    assert kinds_of(h.live.tokens(0, 0))[:2] == ["GAME_START", "ROUND_START"]
    assert not h.held[0]
    h.step(pol(p))
    for _ in range(200000):
        p = h.poll()
        if p["all_done"]:
            break
        h.step(pol(p))
    assert h.stats["games"] == 2
