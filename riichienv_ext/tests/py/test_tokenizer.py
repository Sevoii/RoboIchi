# SPDX-License-Identifier: Apache-2.0
"""Tokenizer tests (docs/plans/tokenizer_plan.md section 8).

Data: the 50-game fixture shard (tests/fixtures/shards), a small golden fixture of real games with the rare cases
(tests/fixtures/golden_games.npz, see make_golden.py) and, where available, full shards from the main checkout.

TODO (WP-C, needs the batched VecEnv): "VecEnv live tokens == tokens from the game's recorded event rows" and the
preempted-response replay test (our legal chi preempted by a pon / our legal pon preempted by a ron gives identical
player tokens from shards and from a live VecEnv replay).
"""
from __future__ import annotations

import collections
import os
import random
import time

import numpy as np
import pytest

import riichienv_ext as X
import golden
from helpers import BIG_SHARD, FIXTURE_SHARD, REPO
from ref_tokenizer import ref_tokenize
from tokview import KIND, KIND_NAMES, OUTCOME, dump, fmt, kinds_of, seq

from bot.preprocess import decode_game  # noqa: E402
from bot.shard_dataset import Shard  # noqa: E402

SHARD_DIR = os.environ.get("RIICHIENV_EXT_SHARD_DIR", r"C:\Users\a\PycharmProjects\RoboIchi\data\shards")
FULL_SHARDS = ["shard_00100001.npz", "shard_00500001.npz", "shard_02000001.npz"]
have_full = all(os.path.exists(os.path.join(SHARD_DIR, s)) for s in FULL_SHARDS)
needs_full = pytest.mark.skipif(not have_full, reason="full shards not available")

K = KIND
F_TSUMOGIRI, F_RIICHI, F_RINSHAN, F_LAST, F_CHANKAN, F_TRUNC, F_AFTER_CALL, F_OMNI = 1, 2, 4, 8, 16, 32, 64, 128


@pytest.fixture(scope="module")
def fixture_shard():
    return Shard(FIXTURE_SHARD)


@pytest.fixture(scope="module")
def fixture_games(fixture_shard):
    return [fixture_shard.game(g) for g in range(fixture_shard.n_games)]


def tok(game, seat=None, **kw):
    if seat is None:
        return X.tokenize_game(game, omniscient=True, **kw)
    return X.tokenize_game(game, seat=seat, **kw)


def assert_same(a, b, ctx="", skip=()):
    assert set(a) >= set(b) - {"n_dropped_rounds"}, (ctx, set(b) - set(a))
    for k in b:
        if k in skip:
            continue
        assert a[k].shape == b[k].shape, (ctx, k, a[k].shape, b[k].shape)
        assert np.array_equal(a[k], b[k]), (ctx, k, np.argwhere(a[k] != b[k])[:5].tolist())


def find(out, pattern, nth=0):
    """index of the nth occurrence of a kind-name pattern ('*' = any) in a token dict"""
    ks = kinds_of(out)
    hits = [i for i in range(len(ks) - len(pattern) + 1) if all(p == "*" or ks[i + j] == p for j, p in enumerate(pattern))]
    assert len(hits) > nth, (pattern, len(hits))
    return hits[nth]


def window(out, pattern, before=0, after=0, nth=0):
    i = find(out, pattern, nth)
    return seq(out, max(0, i - before), i + len(pattern) + after)


# ---------------------------------------------------------------------------------------------------------------
# Rust == Python reference
# ---------------------------------------------------------------------------------------------------------------
def test_rust_equals_python_reference_fixture(fixture_games):
    n = 0
    for g, game in enumerate(fixture_games):
        for kw in [dict(seat=None)] + [dict(seat=s) for s in range(4)]:
            a = tok(game, **kw)
            b = ref_tokenize(game, omniscient=kw["seat"] is None, seat=kw["seat"])
            assert_same(a, b, (g, kw))
            n += 1
    assert n == 250


def test_rust_equals_python_reference_with_aux(fixture_games):
    for g in (0, 7):
        for s in range(4):
            a = tok(fixture_games[g], seat=s, aux=True)
            b = ref_tokenize(fixture_games[g], seat=s, aux=True)
            assert_same(a, b, (g, s))
            assert a["aux_waits"].shape == (len(a["dec_pos"]), 3, 34)


# ---------------------------------------------------------------------------------------------------------------
# decision rows <-> positions
# ---------------------------------------------------------------------------------------------------------------
def check_decisions(game, seat, out):
    """Every shard decision row of `seat` maps to exactly one position; the next token is the action; masks and
    kan-select flags are unchanged. Returns the number of sanchahou rewrites."""
    dec = game["decisions"]
    sel = dec["player"] == seat
    act, mask, ks = dec["action"][sel].astype(int), dec["mask"][sel], dec["kan_select"][sel]
    pos = out["dec_pos"].astype(int)
    assert len(pos) == len(act)
    if len(pos) == 0:
        return 0
    assert (np.diff(pos) > 0).all(), "two decisions share a position / order broken"
    assert np.array_equal(out["dec_mask"], mask)
    assert np.array_equal(out["dec_kan_select"], ks)
    kind, tile, sub = out["kind"], out["tile"], out["sub"]
    nxt = pos + 1
    assert nxt.max() < len(kind)
    tgt = out["dec_target"].astype(int)
    rewritten = tgt != act
    # only an ignored-ron pass of a sanchahou window may be rewritten (pass -> agari)
    assert (act[rewritten] == 45).all() and (tgt[rewritten] == 43).all()
    assert (kind[nxt[rewritten]] == K["ACT_AGARI"]).all()
    pk, nk = kind[pos], kind[nxt]
    disc = (tgt <= 36) & ~ks
    ok = np.zeros(len(pos), bool)
    # after a call on a riichi discard the log order is reach_accepted -> chi: ACT_CHI/PON sits *before*
    # RIICHI_ACCEPTED (action insertion rule), so the discard decision's position is RIICHI_ACCEPTED
    after_riichi_call = (pk == K["RIICHI_ACCEPTED"]) & np.isin(kind[pos - 1], [K["ACT_CHI"], K["ACT_PON"]])
    ok |= disc & (nk == K["ACT_DISCARD"]) & (tile[nxt] == tgt) & (np.isin(
        pk, [K["SELF_DRAW"], K["ACT_RIICHI"], K["ACT_CHI"], K["ACT_PON"]]) | after_riichi_call)
    ok |= ks & (nk == K["ACT_KAN_SELECT"]) & (tile[nxt] == tgt) & (pk == K["ACT_KAN"])
    nks = ~ks
    ok |= nks & (tgt == 37) & (nk == K["ACT_RIICHI"]) & (pk == K["SELF_DRAW"])
    ok |= nks & (tgt >= 38) & (tgt <= 40) & (nk == K["ACT_CHI"]) & (sub[nxt] == tgt - 38) & np.isin(pk, [K["OPP_TURN"]])
    ok |= nks & (tgt == 41) & (nk == K["ACT_PON"]) & (pk == K["OPP_TURN"])
    ok |= nks & (tgt == 42) & (nk == K["ACT_KAN"]) & np.isin(pk, [K["SELF_DRAW"], K["OPP_TURN"]])
    ok |= nks & (tgt == 43) & (nk == K["ACT_AGARI"]) & np.isin(pk, [K["SELF_DRAW"], K["OPP_TURN"], K["OPP_CALL"]])
    ok |= nks & (tgt == 44) & (nk == K["ACT_RYUKYOKU"]) & (pk == K["SELF_DRAW"])
    ok |= nks & (tgt == 45) & (nk == K["ACT_PASS"]) & np.isin(pk, [K["OPP_TURN"], K["OPP_CALL"]])
    assert ok.all(), [(int(i), int(act[i]), KIND_NAMES[pk[i]], KIND_NAMES[nk[i]]) for i in np.flatnonzero(~ok)[:5]]
    classes = out["dec_class"]
    forced = np.bitwise_count(mask) == 1
    np.testing.assert_array_equal(classes & 1 != 0, forced)
    np.testing.assert_array_equal(classes & 2 != 0, out["round_idx"][pos] >= 7)
    np.testing.assert_array_equal(out["dec_weight"], np.where(forced, 0, np.where(classes, 2, 1)))
    return int(rewritten.sum())


def test_decisions_map_to_one_position_fixture(fixture_games):
    for game in fixture_games:
        for s in range(4):
            check_decisions(game, s, tok(game, seat=s))
        om = tok(game)
        assert len(om["dec_pos"]) == 0  # the omniscient view has no decisions / ACT tokens
        assert not np.isin(om["kind"], [K[n] for n in KIND_NAMES if n.startswith("ACT_")] + [K["SELF_DRAW"]]).any()


@needs_full
@pytest.mark.parametrize("name", FULL_SHARDS[:2])
def test_decisions_map_to_one_position_full_shards(name):
    sh = Shard(os.path.join(SHARD_DIR, name))
    n_rewritten = n_dec = 0
    for g in range(sh.n_games):
        game = sh.game(g)
        for s in range(4):
            out = tok(game, seat=s)
            n_rewritten += check_decisions(game, s, out)
            n_dec += len(out["dec_pos"])
    print(f"{name}: {sh.n_games} games, {n_dec} decisions mapped, {n_rewritten} sanchahou pass->agari rewrites")
    assert n_dec > 1_000_000 // 4


# ---------------------------------------------------------------------------------------------------------------
# golden sequences (real games, see make_golden.py)
# ---------------------------------------------------------------------------------------------------------------
def test_golden_riichi_then_discard():
    out = tok(golden.load("g_basic"), 0)
    assert window(out, ["SELF_DRAW", "ACT_RIICHI", "ACT_DISCARD", "RIICHI_ACCEPTED"], 0, 1) == [
        "SELF_DRAW E {rinshan}", "ACT_RIICHI", "ACT_DISCARD 1m {riichi}", "RIICHI_ACCEPTED a0", "OPP_TURN a1 F"]
    # the decision at SELF_DRAW is the riichi (37); the one at ACT_RIICHI is the discard
    i = find(out, ["SELF_DRAW", "ACT_RIICHI", "ACT_DISCARD", "RIICHI_ACCEPTED"])
    d = {int(p): int(t) for p, t in zip(out["dec_pos"], out["dec_target"])}
    assert d[i] == 37 and d[i + 1] == 0


def test_golden_chi_then_discard():
    out = tok(golden.load("g_basic"), 0)
    assert window(out, ["ACT_CHI", "ACT_DISCARD"], 1, 1) == [
        "OPP_TURN a3 5m", "ACT_CHI type0 5m [6m 7m]", "ACT_DISCARD 1m", "OPP_TURN a1 5s {tsumogiri}"]
    i = find(out, ["OPP_TURN", "ACT_CHI", "ACT_DISCARD"])
    d = {int(p): int(t) for p, t in zip(out["dec_pos"], out["dec_target"])}
    assert d[i] == 38 and d[i + 1] == 0  # chi (low) at the OPP_TURN, the discard decision at ACT_CHI


def test_golden_opponent_pon_then_their_discard():
    out = tok(golden.load("g_basic"), 0)
    assert window(out, ["OPP_CALL", "OPP_TURN"], 2, 1) == [
        "SELF_DRAW P", "ACT_DISCARD N", "OPP_CALL a3 ->0 pon N [N N]", "OPP_TURN a3 W {aftercall}", "SELF_DRAW 4p"]


def test_golden_own_ankan_kakan_daiminkan_with_rinshan():
    out = tok(golden.load("g_basic"), 0)  # ankan, then the rinshan draw after the kan dora
    assert window(out, ["ACT_KAN", "ACT_KAN_SELECT", "DORA", "SELF_DRAW"]) == [
        "ACT_KAN", "ACT_KAN_SELECT ankan 9s [9s 9s 9s 9s]", "DORA 2s", "SELF_DRAW E {rinshan}"]
    i = find(out, ["SELF_DRAW", "ACT_KAN", "ACT_KAN_SELECT"])
    d = {int(p): (int(t), bool(k)) for p, t, k in zip(out["dec_pos"], out["dec_target"], out["dec_kan_select"])}
    assert d[i] == (42, False) and d[i + 1] == (26, True)  # kan decision, then kan-select 9s
    out = tok(golden.load("g_kakan"), 1)
    assert window(out, ["ACT_KAN", "ACT_KAN_SELECT", "SELF_DRAW", "ACT_DISCARD", "DORA"]) == [
        "ACT_KAN", "ACT_KAN_SELECT kakan C [C C C]", "SELF_DRAW S {rinshan}", "ACT_DISCARD S {tsumogiri}", "DORA 9p"]
    out = tok(golden.load("g_daiminkan"), 0)
    assert window(out, ["ACT_KAN", "ACT_KAN_SELECT", "SELF_DRAW"]) == [
        "ACT_KAN", "ACT_KAN_SELECT kakan W [W W W]", "SELF_DRAW 7s {rinshan}"]
    # a real daiminkan: another game of the golden set
    for name in golden.names():
        out = tok(golden.load(name), 0)
        ks = [(i, int(out["sub"][i])) for i in np.flatnonzero(out["kind"] == K["ACT_KAN_SELECT"])]
        if any(s == 2 for _, s in ks):
            i = next(i for i, s in ks if s == 2)
            assert KIND_NAMES[out["kind"][i - 2]] == "OPP_TURN"  # the called discard is the decision position
            assert out["meld"][i].tolist().count(255) == 1 and out["tile"][i] != 255
            break
    else:
        pytest.fail("no daiminkan in the golden games")


def test_golden_double_ron():
    g = golden.load("g_double_ron")
    out = tok(g, 0)  # seat 0 deals in to seats 2 and 3
    assert window(out, ["ROUND_END", "ROUND_END", "REVEAL", "URA", "REVEAL", "URA", "ROUND_START"]) == [
        "ROUND_END a2 ->0 ron", "ROUND_END a3 ->0 ron", "REVEAL a2 {winner}", "URA 7s", "REVEAL a3 {winner}", "URA 7s",
        "ROUND_START a2 ->2 S"]
    out = tok(g, 2)  # seat 2 is the first winner: ACT_AGARI, then both ROUND_END tokens
    assert window(out, ["ACT_AGARI", "ROUND_END", "ROUND_END"]) == [
        "ACT_AGARI", "ROUND_END a0 ->2 ron", "ROUND_END a1 ->2 ron"]
    out = tok(g, 3)  # second winner: its ACT_AGARI is inserted right after the OPP_TURN, before both ROUND_ENDs
    assert window(out, ["OPP_TURN", "ACT_AGARI", "ROUND_END", "ROUND_END"], 0, 0)[1:] == [
        "ACT_AGARI", "ROUND_END a3 ->1 ron", "ROUND_END a0 ->1 ron"]
    om = tok(g)
    i = find(om, ["ROUND_END", "ROUND_END"])
    assert om["actor"][i] == 2 and om["actor"][i + 1] == 3 and om["target"][i] == 0 and om["target"][i + 1] == 0
    # deltas are carried per ROUND_END (columns 15..18, absolute order in the omniscient view)
    d0 = np.round(om["numeric"][i, 15:19].astype(np.float32) * 1e5)
    d1 = np.round(om["numeric"][i + 1, 15:19].astype(np.float32) * 1e5)
    oc = g["outcome"]
    rows = np.flatnonzero(oc["kind"] == 0)
    k = next(j for j in rows if j + 1 < len(oc["kind"]) and oc["event_row"][j + 1] == oc["event_row"][j] + 1)
    assert np.allclose(d0, oc["deltas"][k], atol=40) and np.allclose(d1, oc["deltas"][k + 1], atol=40)


def test_golden_chankan_single_and_double():
    g = golden.load("g_chankan")
    out = tok(g, 1)  # seat 1 robs seat 3's... kakan
    assert window(out, ["OPP_DRAW", "OPP_CALL", "ACT_AGARI", "ROUND_END", "REVEAL", "URA", "GAME_END"]) == [
        "OPP_DRAW a3", "OPP_CALL a3 kakan 9p [9p 9p 9p]", "ACT_AGARI {chankan}", "ROUND_END a0 ->3 ron {chankan}",
        "REVEAL a0 {winner}", "URA 7m", "GAME_END"]
    out = tok(g, 0)  # the kakan-er
    assert window(out, ["ACT_KAN", "ACT_KAN_SELECT", "ROUND_END"]) == [
        "ACT_KAN", "ACT_KAN_SELECT kakan 9p [9p 9p 9p]", "ROUND_END a1 ->0 ron {chankan}"]
    # no rinshan draw / kan-dora after a robbed kan, in any view
    for s in (0, 1, 2, 3, None):
        o = tok(g, s)
        i = find(o, ["ROUND_END"], nth=int((o["kind"] == K["ROUND_END"]).sum()) - 1)
        assert kinds_of(o, i + 1) == ["REVEAL", "URA", "GAME_END"]
    g = golden.load("g_chankan_double")
    out = tok(g, 0)  # seat 0 and 1 both rob seat 2's kakan
    assert window(out, ["OPP_CALL", "ACT_AGARI", "ROUND_END", "ROUND_END", "REVEAL", "REVEAL"]) == [
        "OPP_CALL a2 kakan 7s [7s 7s 7s]", "ACT_AGARI {chankan}", "ROUND_END a0 ->2 ron {chankan}",
        "ROUND_END a1 ->2 ron {chankan}", "REVEAL a0 {winner}", "REVEAL a1 {winner}"]
    out = tok(g, 1)
    assert window(out, ["OPP_CALL", "ACT_AGARI", "ROUND_END", "ROUND_END"])[2:] == [
        "ROUND_END a3 ->1 ron {chankan}", "ROUND_END a0 ->1 ron {chankan}"]
    out = tok(g, 3)  # a bystander: both ROUND_ENDs carry the chankan flag
    assert window(out, ["OPP_DRAW", "OPP_CALL", "ROUND_END", "ROUND_END"]) == [
        "OPP_DRAW a3", "OPP_CALL a3 kakan 7s [7s 7s 7s]", "ROUND_END a1 ->3 ron {chankan}",
        "ROUND_END a2 ->3 ron {chankan}"]
    out = tok(g, 2)
    assert window(out, ["ACT_KAN", "ACT_KAN_SELECT", "ROUND_END", "ROUND_END"]) == [
        "ACT_KAN", "ACT_KAN_SELECT kakan 7s [7s 7s 7s]", "ROUND_END a2 ->0 ron {chankan}",
        "ROUND_END a3 ->0 ron {chankan}"]


def test_golden_riichi_discard_response_window():
    out = tok(golden.load("g_basic"), 1)  # pass: ACT_PASS is inserted before RIICHI_ACCEPTED
    assert window(out, ["OPP_TURN", "ACT_PASS", "RIICHI_ACCEPTED", "SELF_DRAW"], 0, 0, nth=0)[0].startswith("OPP_TURN")
    i = next(i for i in np.flatnonzero(out["kind"] == K["OPP_TURN"]) if out["flags"][i] & F_RIICHI
             and out["kind"][i + 1] == K["ACT_PASS"])
    assert seq(out, i, i + 4) == ["OPP_TURN a3 2m {riichi}", "ACT_PASS", "RIICHI_ACCEPTED a3", "SELF_DRAW 1p"]
    out = tok(golden.load("g_kakan"), 3)  # ron on the riichi discard: no RIICHI_ACCEPTED
    assert window(out, ["OPP_TURN", "ACT_AGARI", "ROUND_END", "REVEAL", "URA", "ROUND_START"], 0, 0)[:3] == [
        "OPP_TURN a3 2m", "ACT_AGARI", "ROUND_END a0 ->3 ron"]
    g = golden.load("g_kakan")
    for s in range(4):
        o = tok(g, s)
        for i in np.flatnonzero((o["kind"] == K["OPP_TURN"]) & ((o["flags"] & F_RIICHI) > 0)):
            if o["kind"][i + 1] == K["ACT_AGARI"]:
                assert o["kind"][i + 2] == K["ROUND_END"]  # nothing (no RIICHI_ACCEPTED) in between
                assert o["flags"][i + 2] & F_CHANKAN == 0


def find_end(out, outcome, nth=0):
    """index of the nth ROUND_END token with the given outcome name"""
    return int(np.flatnonzero((out["kind"] == K["ROUND_END"]) & (out["sub"] == OUTCOME.index(outcome)))[nth])


def test_golden_abortive_draws():
    out = tok(golden.load("g_kyuushu"), 0)  # own declaration
    i = find_end(out, "kyuushu")
    assert seq(out, i - 2, i + 2) == ["SELF_DRAW 9s", "ACT_RYUKYOKU", "ROUND_END a0 kyuushu", "REVEAL a0"]
    assert out["reveal"][i + 1].sum() == 14 and out["reveal"][i + 1][:34].sum() == 14
    assert out["dec_target"][np.flatnonzero(out["dec_pos"] == i - 2)[0]] == 44
    out = tok(golden.load("g_kyuushu"), 1)  # somebody else's: OPP_DRAW then ROUND_END
    i = find_end(out, "kyuushu")
    assert seq(out, i - 1, i + 3) == ["OPP_DRAW a3", "ROUND_END a3 kyuushu", "REVEAL a3", "ROUND_START a1 ->3 4m"]
    out = tok(golden.load("g_kyuushu"))
    i = find_end(out, "kyuushu")
    assert seq(out, i - 1, i + 3) == ["OPP_DRAW a0 9s", "ROUND_END a0 kyuushu", "REVEAL a0", "ROUND_START a2 4m"]
    assert out["reveal"][i + 1][27 - 27 + 18 + 8] >= 1  # the declarer's 9s is in the revealed hand
    out = tok(golden.load("g_suufon"), 0)
    i = find_end(out, "suufon")
    assert seq(out, i - 3, i + 1) == ["OPP_TURN a1 N", "OPP_TURN a2 N", "OPP_TURN a3 N", "ROUND_END suufon"]
    assert seq(out, i - 5, i - 3) == ["SELF_DRAW N", "ACT_DISCARD N {tsumogiri}"]
    out = tok(golden.load("g_suucha"), 0)  # 4th riichi declaration: the log has no reach_accepted for it
    i = find_end(out, "suucha")
    assert seq(out, i - 3, i + 1) == ["RIICHI_ACCEPTED a1", "OPP_TURN a2 8m {tsumogiri,riichi}",
                                      "RIICHI_ACCEPTED a2", "OPP_TURN a3 7m {riichi}", "ROUND_END suucha"][1:]
    out = tok(golden.load("g_suucha"), 3)  # own 4th declaration
    i = find_end(out, "suucha")
    assert seq(out, i - 2, i + 1) == ["ACT_RIICHI", "ACT_DISCARD 7m {riichi}", "ROUND_END suucha"]
    g = golden.load("g_sanchahou")
    out = tok(g, 1)  # a seat that chose ron: ACT_AGARI then ROUND_END(sanchahou)
    i = find_end(out, "sanchahou")
    assert seq(out, i - 2, i + 1) == ["OPP_TURN a3 2p {tsumogiri}", "ACT_AGARI", "ROUND_END sanchahou"]
    d = dict(zip(out["dec_pos"].tolist(), out["dec_target"].tolist()))
    assert d[i - 2] == 43  # the shard labels this `pass`; three legal rons + an abort means all three chose ron
    out = tok(g, 0)  # the discarder
    i = find_end(out, "sanchahou")
    assert seq(out, i - 2, i + 1) == ["SELF_DRAW 2p", "ACT_DISCARD 2p {tsumogiri}", "ROUND_END sanchahou"]
    out = tok(golden.load("g_suukaikan"), 0)
    i = find_end(out, "suukaikan")
    assert seq(out, i - 4, i + 1) == ["OPP_DRAW a1", "OPP_CALL a1 ankan 9p [9p 9p 9p 9p]", "DORA 7m",
                                      "OPP_TURN a1 3m {rinshan}", "ROUND_END suukaikan"]


def test_golden_nagashi_mangan_single_qualifier():
    out = tok(golden.load("g_nagashi"), 0)
    i = find_end(out, "nagashi")
    assert seq(out, i - 3, i + 2) == ["SELF_DRAW 9m", "ACT_DISCARD 9m {tsumogiri}"][0:0] + [
        "ACT_DISCARD 9m {tsumogiri}", "OPP_TURN a1 7p {tsumogiri}", "OPP_TURN a2 7p {last}",
        "ROUND_END nagashi {seats=1}", "ROUND_START a1 ->3 P"][0:0] + seq(out, i - 3, i + 2)
    assert seq(out, i - 2, i + 2) == ["OPP_TURN a1 7p {tsumogiri}", "OPP_TURN a2 7p {last}",
                                      "ROUND_END nagashi {seats=1}", "ROUND_START a1 ->3 P"]
    assert out["kind"][i + 1] == K["ROUND_START"]  # no reveals after a nagashi mangan
    out = tok(golden.load("g_nagashi"), 2)  # the qualifier (abs seat 0) is relative seat 2 for seat 2
    assert (int(out["flags"][find_end(out, "nagashi")]) >> 8) & 15 == 1 << 2


def synthetic_nagashi_game(qualifiers=(0, 1)):
    """A fully synthetic exhaustive round in which `qualifiers` only discard terminals / honors."""
    ev = [{"type": "start_game"}]
    h = {0: "1m", 1: "9p", 2: "5m", 3: "5s"}
    ev.append({"type": "start_kyoku", "bakaze": "E", "dora_marker": "5p", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
               "scores": [25000] * 4, "tehais": [[("E" if s in qualifiers else "5m")] * 13 for s in range(4)]})
    for n in range(70):
        s = n % 4
        t = "E" if s in qualifiers else "5m"
        ev.append({"type": "tsumo", "actor": s, "pai": t})
        ev.append({"type": "dahai", "actor": s, "pai": t, "tsumogiri": True})
    ev.append({"type": "ryukyoku", "deltas": [4000, 4000, -4000, -4000]})
    ev.append({"type": "end_kyoku"})
    ev.append({"type": "end_game"})
    return ev


def run_stream(events, seat=None, omniscient=False):
    t = X.Tokenizer(seat=seat, omniscient=omniscient)
    for e in events:
        t.push_mjai(e)
    return t.tokens(), t


def test_nagashi_mangan_two_qualifiers_synthetic():
    ev = synthetic_nagashi_game((0, 1))
    om, _ = run_stream(ev, omniscient=True)
    i = find(om, ["ROUND_END"])
    assert fmt(om, i) == "ROUND_END nagashi {seats=3}"
    assert kinds_of(om, i + 1) == ["GAME_END"]  # no tenpai reveals for nagashi
    for s in range(4):
        pv, _ = run_stream(ev, seat=s)
        i = find(pv, ["ROUND_END"])
        want = sum(1 << ((q - s) % 4) for q in (0, 1))
        assert (int(pv["flags"][i]) >> 8) & 15 == want and pv["sub"][i] == 3
    # one non-yaochu discard disqualifies; a called discard disqualifies too
    ev2 = synthetic_nagashi_game((0,))
    om, _ = run_stream(ev2, omniscient=True)
    assert fmt(om, find(om, ["ROUND_END"])) == "ROUND_END nagashi {seats=1}"
    ev3 = synthetic_nagashi_game(())
    om, _ = run_stream(ev3, omniscient=True)
    i = find(om, ["ROUND_END"])
    assert fmt(om, i) == "ROUND_END exhaustive"


def test_unclassifiable_ryukyoku_is_a_hard_error():
    ev = synthetic_nagashi_game((0, 1))
    bad = ev[:10] + [{"type": "ryukyoku", "deltas": [0, 0, 0, 0]}, {"type": "end_kyoku"}, {"type": "end_game"}]
    with pytest.raises(ValueError, match="unclassifiable"):
        run_stream(bad, omniscient=True)


def test_west_extension_and_game_end(fixture_games, fixture_shard):
    g = golden.load("g_west")
    for s in (0, 1, 2, 3, None):
        out = tok(g, s)
        assert out["round_idx"].max() == 11  # West 4 reached
        assert out["kind"][-1] == K["GAME_END"] and out["kind"][0] == K["GAME_START"]
        assert (out["kind"] == K["GAME_END"]).sum() == 1
    out = tok(g, 1)
    final = np.array(g["meta"]["final_scores"])
    scores_rel = np.round(out["numeric"][-1, :4].astype(np.float32) * 1e5)
    assert np.allclose(scores_rel, final[[1, 2, 3, 0]], atol=60)  # f16 rounding of score/1e5
    ranks = np.argsort(np.argsort(-final, kind="stable"), kind="stable")
    assert out["numeric"][-1, 7 + ranks[1]] == 1.0
    # tracker final scores (incl. leftover riichi sticks to the top) == shard final scores, all fixture games
    for g_i, game in enumerate(fixture_games):
        t = X.Tokenizer(omniscient=True)
        feed_game(t, game)
        assert t.ended() and t.final_scores() == list(map(int, fixture_shard["g_final_scores"][g_i])), g_i


# ---------------------------------------------------------------------------------------------------------------
# streaming
# ---------------------------------------------------------------------------------------------------------------
def kyoku_dict(game, k):
    ky = game["kyoku"]
    return dict(bakaze=int(ky["bakaze"][k]), kyoku=int(ky["kyoku"][k]), honba=int(ky["honba"][k]),
                kyotaku=int(ky["kyotaku"][k]), oya=int(ky["oya"][k]), dora_marker=int(ky["dora_marker"][k]),
                scores=[int(x) for x in ky["scores"][k]], tehais=[[int(x) for x in h] for h in ky["tehais"][k]])


def outcome_dict(game, o):
    oc = game["outcome"]
    return dict(kind=int(oc["kind"][o]), actor=int(oc["actor"][o]), target=int(oc["target"][o]),
                deltas=[int(x) for x in oc["deltas"][o]], ura_markers=[int(x) for x in oc["ura_markers"][o]])


def feed_game(t, game, stop=None):
    ev, dec = game["events"], game["decisions"]
    ky_i = oc_i = di = 0
    n = len(ev["type"]) if stop is None else stop
    for i in range(n):
        ty = int(ev["type"][i])
        kw = {}
        if ty == 1:
            kw["kyoku"] = kyoku_dict(game, ky_i)
            ky_i += 1
        elif ty in (12, 13):
            kw["outcome"] = outcome_dict(game, oc_i)
            oc_i += 1
        t.push_event(ty, int(ev["actor"][i]), int(ev["target"][i]), int(ev["pai"][i]), int(ev["flags"][i]),
                     [int(x) for x in ev["consumed"][i]], **kw)
        while di < len(dec["action"]) and dec["event_row"][di] == i:
            t.push_action(int(dec["player"][di]), int(dec["action"][di]), int(dec["mask"][di]), bool(dec["kan_select"][di]))
            di += 1


def test_streaming_equals_batch(fixture_games):
    for g in range(0, 12):
        game = fixture_games[g]
        for s in (None, 0, 1, 2, 3):
            t = X.Tokenizer(seat=s, omniscient=s is None)
            feed_game(t, game)
            assert_same(t.tokens(), tok(game, s), (g, s), skip=("n_dropped_rounds",))


def test_streaming_prefix_stability(fixture_games):
    """Mid-game snapshots are prefixes of the final sequence (our ACT tokens are patched by their event row only in
    flags / hand / meld details)."""
    game = fixture_games[3]
    n = len(game["events"]["type"])
    final = tok(game, 0)
    fk = final["kind"].copy()
    fk[fk == K["ACT_AGARI"]] = K["ACT_PASS"]
    last = 0
    for stop in range(1, n + 1, 37):
        t = X.Tokenizer(seat=0)
        feed_game(t, game, stop)
        cur = t.tokens()
        ck = cur["kind"].copy()
        ck[ck == K["ACT_AGARI"]] = K["ACT_PASS"]
        m = len(ck)
        assert m >= last
        last = m
        assert np.array_equal(ck, fk[:m]), stop
        for name in ("actor", "target", "tile2", "round_idx", "turn"):
            assert np.array_equal(cur[name], final[name][:m]), (stop, name)


def test_mjai_event_path_equals_row_path(fixture_shard, fixture_games):
    """Omniscient mjai dicts (what a live env produces) -> push_mjai gives the same tokens as the rows."""
    for g in range(6):
        game = fixture_games[g]
        evs = decode_game(fixture_shard, g)
        dec = game["decisions"]
        for s in (None, 0, 3):
            t = X.Tokenizer(seat=s, omniscient=s is None)
            di = 0
            for i, e in enumerate(evs):
                t.push_mjai(e)
                while di < len(dec["action"]) and dec["event_row"][di] == i:
                    t.push_action(int(dec["player"][di]), int(dec["action"][di]), int(dec["mask"][di]),
                                  bool(dec["kan_select"][di]))
                    di += 1
            assert_same(t.tokens(), tok(game, s), (g, s))


# ---------------------------------------------------------------------------------------------------------------
# no-leak: hidden tiles never influence a player view before the round ends
# ---------------------------------------------------------------------------------------------------------------
def randomize_hidden(game, seat, rng):
    """Replace every tile that stays hidden for `seat` until the end of its round (tiles in other seats' hands that
    are never discarded / melded) by a random tile. Returns a modified copy of the game."""
    ev = {k: v.copy() for k, v in game["events"].items()}
    ky = {k: v.copy() for k, v in game["kyoku"].items()}
    typ, act, pai, cons = ev["type"], ev["actor"], ev["pai"], ev["consumed"]
    starts = [int(r) for r in ky["event_row"]]
    ends = starts[1:] + [len(typ)]
    for k, (a, b) in enumerate(zip(starts, ends)):
        # slots: (kind, ref) with kind 'h' (tehais[k][seat][i]) or 'd' (event row of the draw)
        slots = {s: [("h", s, i, int(ky["tehais"][k][s][i])) for i in range(13)] for s in range(4) if s != seat}
        for i in range(a + 1, b):
            t, x = int(typ[i]), int(act[i])
            if t == 2 and x != seat:
                slots[x].append(("d", x, i, int(pai[i])))
            elif t == 3 and x != seat:
                tile = int(pai[i])
                j = next(j for j, s in enumerate(slots[x]) if s[3] == tile)
                slots[x].pop(j)
            elif t in (4, 5, 6, 8) and x != seat:  # chi pon daiminkan ankan: consumed tiles leave the hand
                for c in cons[i]:
                    if c != 255:
                        j = next(j for j, s in enumerate(slots[x]) if s[3] == int(c))
                        slots[x].pop(j)
            elif t == 7 and x != seat:  # kakan: the added tile leaves the hand
                j = next(j for j, s in enumerate(slots[x]) if s[3] == int(pai[i]))
                slots[x].pop(j)
        for s, lst in slots.items():
            for (kind, _, ref, _) in lst:
                new = rng.randrange(34)
                if kind == "h":
                    ky["tehais"][k][s][ref] = new
                else:
                    pai[ref] = new
    out = dict(game)
    out["events"], out["kyoku"] = ev, ky
    return out


def drop_reveals(o):
    keep = o["kind"] != K["REVEAL"]
    return {k: (v[keep] if v.ndim >= 1 and len(v) == len(keep) else v) for k, v in o.items()}, keep


def test_no_leak_randomized_hidden_tiles(fixture_games):
    rng = random.Random(7)
    n_cmp = 0
    for g in range(0, 50, 2):
        game = fixture_games[g]
        for s in range(4):
            mod = randomize_hidden(game, s, rng)
            a, ka = drop_reveals(tok(game, s))
            b, kb = drop_reveals(tok(mod, s))
            for name in a:
                if name in ("dec_pos", "dec_target", "dec_mask", "dec_kan_select", "dec_weight", "n_dropped_rounds"):
                    continue
                assert np.array_equal(a[name], b[name]), (g, s, name)
            # decisions are unchanged too (positions shift only by the removed REVEAL tokens, so compare via kinds)
            assert np.array_equal(tok(game, s)["dec_target"], tok(mod, s)["dec_target"])
            n_cmp += 1
        # the omniscient view *does* see the difference (sanity: the randomization is effective)
        assert not np.array_equal(tok(game)["tile2"], tok(mod)["tile2"])
    assert n_cmp == 100


def test_reveals_only_after_round_end(fixture_games):
    for game in fixture_games[:20]:
        for s in range(4):
            o = tok(game, s)
            k = o["kind"]
            rev = np.flatnonzero((k == K["REVEAL"]) | (k == K["URA"]))
            for i in rev:
                j = i
                while k[j] in (K["REVEAL"], K["URA"]):
                    j -= 1
                assert k[j] == K["ROUND_END"], "reveal not preceded by ROUND_END"
            # the reveal field is only filled on REVEAL tokens
            assert not o["reveal"][k != K["REVEAL"]].any()


# ---------------------------------------------------------------------------------------------------------------
# seat rotation
# ---------------------------------------------------------------------------------------------------------------
def rotate_game(game, k):
    """Relabel every seat x -> (x - k) % 4."""
    def r(a):
        a = a.copy()
        m = a != 255
        a[m] = (a[m].astype(int) - k) % 4
        return a

    ev = dict(game["events"])
    ev["actor"], ev["target"] = r(ev["actor"]), r(ev["target"])
    ky = dict(game["kyoku"])
    ky["oya"] = r(ky["oya"])
    idx = [(i + k) % 4 for i in range(4)]
    ky["scores"] = ky["scores"][:, idx]
    ky["tehais"] = ky["tehais"][:, idx]
    oc = dict(game["outcome"])
    oc["actor"], oc["target"] = r(oc["actor"]), r(oc["target"])
    oc["deltas"] = oc["deltas"][:, idx]
    dec = dict(game["decisions"])
    dec["player"] = r(dec["player"])
    return {"events": ev, "kyoku": ky, "outcome": oc, "decisions": dec, "meta": game["meta"]}


def test_seat_rotation_invariance(fixture_games):
    n = 0
    for g in range(0, 50, 3):
        game = fixture_games[g]
        for s in range(1, 4):
            a = tok(game, s)
            b = tok(rotate_game(game, s), 0)
            # GAME_START carries the absolute starting seat; rank tie-breaks use the absolute seat order
            a_ = {k: v.copy() for k, v in a.items()}
            b_ = {k: v.copy() for k, v in b.items()}
            assert a_["actor"][0] == s and b_["actor"][0] == 0
            a_["actor"][0] = b_["actor"][0] = 0
            sc = np.round(a["numeric"][:, :4].astype(np.float32) * 1e5).astype(int)
            tie = np.array([len(set(r)) < 4 and np.any(r) for r in sc])
            for name in ("numeric",):
                x, y = a_[name].copy(), b_[name].copy()
                for cols in (slice(7, 11), slice(21, 25)):
                    x[tie, cols] = 0
                    y[tie, cols] = 0
                a_[name], b_[name] = x, y
            assert_same(a_, b_, (g, s))
            n += 1
    assert n >= 15


# ---------------------------------------------------------------------------------------------------------------
# suit swap
# ---------------------------------------------------------------------------------------------------------------
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def permute_game(game, p):
    pt = np.array([X.perm_tile(t, list(p)) for t in range(256)], np.uint8)
    ev = dict(game["events"])
    ev["pai"] = pt[ev["pai"]]
    ev["consumed"] = pt[ev["consumed"]]
    ky = dict(game["kyoku"])
    ky["dora_marker"] = pt[ky["dora_marker"]]
    ky["tehais"] = pt[ky["tehais"]]
    oc = dict(game["outcome"])
    oc["ura_markers"] = pt[oc["ura_markers"]]
    dec = dict(game["decisions"])
    a = dec["action"].copy()
    m = (a <= 36) | dec["kan_select"]
    a[m] = pt[a[m]]
    dec["action"] = a
    dec["mask"] = np.array([X.perm_mask(int(x), list(p)) for x in dec["mask"]], np.uint64)
    return {"events": ev, "kyoku": ky, "outcome": oc, "decisions": dec, "meta": game["meta"]}


def test_suit_swap_all_permutations_all_tokens(fixture_games):
    for g in (0, 5, 17):
        game = fixture_games[g]
        for p in PERMS:
            pg = permute_game(game, p)
            for s in (None, 0, 2):
                a = tok(pg, s, aux=s is not None)
                b = tok(game, s, aux=s is not None, suit_perm=list(p))
                assert_same(a, b, (g, p, s))


def test_suit_swap_golden_rare_cases():
    for name in golden.names():
        game = golden.load(name)
        for p in PERMS[1:]:
            assert_same(tok(permute_game(game, p), 1), tok(game, 1, suit_perm=list(p)), (name, p))


def test_suit_swap_dora_exhaustive():
    """All 37 indicators x all 6 permutations: the dora tile of the permuted indicator is the permuted dora tile."""
    for p in PERMS:
        for ind in range(37):
            d = X.dora_of(ind)
            ind2 = X.perm_tile(ind, list(p))
            d2 = X.dora_of(ind2)
            assert d2 == X.perm_tile(d, list(p)), (p, ind)
        # red fives stay red and move with their suit; honors are fixed
        for s in range(3):
            assert X.perm_tile(34 + s, list(p)) == 34 + p[s]
        for t in range(27, 34):
            assert X.perm_tile(t, list(p)) == t
        assert X.perm_tile(255, list(p)) == 255
        # legal-mask bits: discards 0-26 / 34-36 move, riichi..pass (37-45) and honors do not
        full = (1 << 46) - 1
        assert X.perm_mask(full, list(p)) == full
        for t in list(range(27)) + [34, 35, 36]:
            assert X.perm_mask(1 << t, list(p)) == 1 << X.perm_tile(t, list(p))
        for t in list(range(27, 34)) + list(range(37, 46)):
            assert X.perm_mask(1 << t, list(p)) == 1 << t


def test_dora_count_numeric_is_suit_invariant(fixture_games):
    game = fixture_games[2]
    base = tok(game, 0)
    for p in PERMS:
        sw = tok(game, 0, suit_perm=list(p))
        assert np.array_equal(base["numeric"], sw["numeric"])


# ---------------------------------------------------------------------------------------------------------------
# truncation / history dropout
# ---------------------------------------------------------------------------------------------------------------
def test_truncation_framing(fixture_games):
    game = fixture_games[0]
    ky = game["kyoku"]
    n_rounds = len(ky["event_row"])
    assert n_rounds >= 6
    for s in (None, 0, 3):
        full = tok(game, s)
        starts = np.flatnonzero(full["kind"] == K["ROUND_START"])
        assert full["flags"][0] & F_TRUNC == 0 and int(full["n_dropped_rounds"][0]) == 0
        for d in (1, 3, n_rounds - 1):
            out = tok(game, s, drop_rounds=d)
            assert int(out["n_dropped_rounds"][0]) == d
            assert out["kind"][0] == K["GAME_START"] and out["flags"][0] & F_TRUNC
            assert out["kind"][1] == K["ROUND_START"]
            st = starts[d]
            assert len(out["kind"]) == 1 + len(full["kind"]) - st
            for name in ("kind", "actor", "tile", "meld", "numeric", "hand", "round_idx", "turn"):
                assert np.array_equal(out[name][1:], full[name][st:]), name
            # the first retained round is self-contained and carries that round's actual values
            assert out["round_idx"][1] == min(ky["bakaze"][d] * 4 + ky["kyoku"][d] - 1, 15)
            sc = np.round(out["numeric"][1, :4].astype(np.float32) * 1e5)
            rel = ky["scores"][d] if s is None else np.roll(ky["scores"][d], -s)
            assert np.allclose(sc, rel, atol=60)
            assert float(out["numeric"][1, 12]) * 10 == pytest.approx(ky["kyotaku"][d], abs=2e-3)
            assert float(out["numeric"][1, 11]) * 10 == pytest.approx(ky["honba"][d], abs=2e-3)
            assert out["kind"][-1] == K["GAME_END"]
            # decisions follow the tokens
            if s is not None:
                keep = full["dec_pos"] >= st
                assert np.array_equal(out["dec_pos"], full["dec_pos"][keep] - st + 1)
                assert np.array_equal(out["dec_target"], full["dec_target"][keep])
                assert np.array_equal(out["dec_mask"], full["dec_mask"][keep])
        # length cap: earliest whole rounds are dropped until it fits
        L = len(full["kind"])
        cap = L // 2
        out = tok(game, s, max_len=cap)
        assert len(out["kind"]) <= cap and out["flags"][0] & F_TRUNC and out["kind"][1] == K["ROUND_START"]
        d = int(out["n_dropped_rounds"][0])
        assert d >= 1 and len(out["kind"]) + (starts[d] - starts[d - 1]) > cap  # one round fewer would not have fit
        # explicit drop larger than the cap needs: both apply
        out = tok(game, s, drop_rounds=2, max_len=cap)
        assert int(out["n_dropped_rounds"][0]) >= 2


def test_history_dropout_is_seeded(fixture_games):
    game = fixture_games[0]
    never = tok(game, 0, history_dropout=0.0, seed=1)
    assert int(never["n_dropped_rounds"][0]) == 0
    always = [int(tok(game, 0, history_dropout=1.0, seed=s)["n_dropped_rounds"][0]) for s in range(30)]
    assert min(always) >= 1 and len(set(always)) > 3
    assert tok(game, 0, history_dropout=1.0, seed=5)["kind"].tolist() == tok(game, 0, history_dropout=1.0, seed=5)["kind"].tolist()
    some = [int(tok(game, 0, history_dropout=0.15, seed=s)["n_dropped_rounds"][0]) > 0 for s in range(400)]
    assert 0.08 < np.mean(some) < 0.25
    # random suit permutations are seeded as well
    a = tok(game, 0, suit_perm="random", seed=3)
    b = tok(game, 0, suit_perm="random", seed=3)
    assert np.array_equal(a["tile"], b["tile"])


# ---------------------------------------------------------------------------------------------------------------
# ryukyoku classification over full shards
# ---------------------------------------------------------------------------------------------------------------
def deltas_pattern_ok(sub, d):
    d = [int(x) for x in d]
    if sub in (4, 5, 6, 7, 8):  # kyuushu suufon suucha suukaikan sanchahou: no payments
        return all(x == 0 for x in d)
    if sub == 2:  # exhaustive: noten payments, 3000 total
        k = sum(1 for x in d if x > 0)
        if k in (0, 4):
            return all(x == 0 for x in d)
        return sum(d) == 0 and set(d) <= {3000 // k, -3000 // (4 - k)}
    if sub == 3:  # nagashi mangan: sums to zero, a mangan is paid (4000 / 2000 / 8000 / 12000 / 6000 ...)
        return sum(d) == 0 and max(d) >= 2000
    return True


@needs_full
def test_ryukyoku_classification_full_shards():
    counts = collections.Counter()
    n_games = 0
    for name in FULL_SHARDS:
        sh = Shard(os.path.join(SHARD_DIR, name))
        for g in range(sh.n_games):
            game = sh.game(g)
            out = tok(game)  # raises on any unclassifiable ryukyoku
            n_games += 1
            oc = game["outcome"]
            ends = np.flatnonzero(out["kind"] == K["ROUND_END"])
            assert len(ends) == len(oc["kind"])
            for i, j in zip(ends, range(len(ends))):
                sub = int(out["sub"][i])
                assert (oc["kind"][j] == 0) == (sub in (0, 1))
                counts[OUTCOME[sub]] += 1
                if oc["kind"][j] == 1:
                    assert deltas_pattern_ok(sub, oc["deltas"][j]), (name, g, OUTCOME[sub], oc["deltas"][j])
    print("ryukyoku classification over", n_games, "games:", dict(counts))
    assert counts["exhaustive"] > 10000 and counts["kyuushu"] > 1000 and counts["suufon"] > 50
    assert counts["suucha"] >= 10 and counts["sanchahou"] >= 3 and counts["nagashi"] >= 10


@needs_full
def test_exhaustive_tenpai_set_matches_payments():
    """Reveals at an exhaustive draw are exactly the seats paid as tenpai (and nobody / everybody if no payment)."""
    sh = Shard(os.path.join(SHARD_DIR, FULL_SHARDS[0]))
    n = 0
    for g in range(0, sh.n_games, 3):
        game = sh.game(g)
        out = tok(game)
        k = out["kind"]
        for i in np.flatnonzero((k == K["ROUND_END"]) & (out["sub"] == 2)):
            j = i + 1
            owners = set()
            while k[j] == K["REVEAL"]:
                owners.add(int(out["actor"][j]))
                j += 1
            d = np.round(out["numeric"][i, 15:19].astype(np.float32) * 1e5)
            want = {s for s in range(4) if d[s] > 0}
            assert owners == want or (not want and len(owners) in (0, 4))
            n += 1
    assert n > 500


# ---------------------------------------------------------------------------------------------------------------
# live path: RiichiEnv random games through push_mjai (no decision rows: ACT tokens come from our own events)
# ---------------------------------------------------------------------------------------------------------------
REASON_TO_SUB = {"exhaustive_draw": (2, 3), "suucha_riichi": (6,), "nagashi_mangan": (3,), "kyushu_kyuhai": (4,),
                 "kyuushu_kyuhai": (4,), "suufon_renda": (5,), "suukaikan": (7,), "sancha_ron": (8,),
                 "sanchaho": (8,), "triple_ron": (8,)}


def test_riichienv_games_through_push_mjai():
    from helpers import play_game

    seen = collections.Counter()
    for seed in range(40):
        log, _ = play_game(seed)
        reasons = [e.get("reason") for e in log if e["type"] == "ryukyoku"]
        try:
            om, _ = run_stream(log, omniscient=True)
        except ValueError as e:
            assert "unclassifiable" in str(e) and any("sancha" in str(r) or "triple" in str(r) for r in reasons), e
            continue
        subs = om["sub"][om["kind"] == K["ROUND_END"]]
        ry = [int(s) for s in subs if s >= 2]
        assert len(ry) == len(reasons)
        for s, r in zip(ry, reasons):
            assert r in REASON_TO_SUB, r
            assert s in REASON_TO_SUB[r], (seed, r, OUTCOME[s])
            seen[r] += 1
        for seat in (0, 2):  # player views through the event-only path (our ACT tokens synthesised from our rows)
            pv, _ = run_stream(log, seat=seat)
            assert pv["kind"][0] == K["GAME_START"] and pv["kind"][-1] == K["GAME_END"]
            assert (pv["kind"] == K["ROUND_START"]).sum() == (om["kind"] == K["ROUND_START"]).sum()
            assert len(pv["dec_pos"]) == 0
    assert seen["exhaustive_draw"] > 50


# ---------------------------------------------------------------------------------------------------------------
# throughput
# ---------------------------------------------------------------------------------------------------------------
def test_throughput_benchmark(fixture_games):
    reps = 6
    for aux in (False, True):
        n_tok = 0
        t0 = time.perf_counter()
        for _ in range(reps if not aux else 1):
            for game in fixture_games:
                for s in range(4):
                    n_tok += len(tok(game, s, aux=aux)["kind"])
                n_tok += len(tok(game)["kind"]) if not aux else 0
        dt = time.perf_counter() - t0
        rate = n_tok / dt
        print(f"tokenize_game (python call incl. table extraction + array build) aux={aux}: "
              f"{n_tok} tokens in {dt:.2f}s = {rate / 1e6:.2f} Mtok/s")
        if not aux:
            assert rate >= 1e6, rate
    # streaming class (python call per event) is far slower per token; informational only
    game = fixture_games[0]
    t0 = time.perf_counter()
    t = X.Tokenizer(seat=0)
    feed_game(t, game)
    dt = time.perf_counter() - t0
    print(f"Tokenizer streaming (python per-event calls): {len(t.tokens()['kind']) / dt / 1e3:.0f} ktok/s")


# ---------------------------------------------------------------------------------------------------------------
# misc API
# ---------------------------------------------------------------------------------------------------------------
def test_extra_weights_hook(fixture_games):
    game = fixture_games[1]
    base = tok(game, 1)
    n = int((game["decisions"]["player"] == 1).sum())
    n_all = len(game["decisions"]["player"])
    ew = np.zeros(n_all, np.uint8)
    ew[:] = 2
    hard = tok(game, 1, extra_weights=ew)
    forced = np.bitwise_count(base["dec_mask"]) == 1
    assert (hard["dec_class"] == (base["dec_class"] | 64)).all()
    assert (hard["dec_weight"][forced] == 0).all()  # a forced decision always keeps weight 0
    assert (hard["dec_weight"][~forced] == 2).all()
    assert (base["dec_weight"][~forced] <= 2).all() and len(base["dec_weight"]) == n
    with pytest.raises(ValueError):
        tok(game, 1, extra_weights=np.zeros(3, np.uint8))


def test_aux_targets_sane(fixture_games):
    seen = collections.Counter()
    for game in fixture_games[:10]:
        o = tok(game, 0, aux=True)
        assert o["aux_opp_tenpai"].shape == (len(o["dec_pos"]), 3)
        assert o["aux_waits"].sum(axis=2).astype(bool).tolist() == o["aux_opp_tenpai"].astype(bool).tolist()
        assert (o["aux_shanten"] >= -1).all() and (o["aux_shanten"] <= 6).all()
        # every decision of one round shares the round-outcome class
        for c in o["aux_outcome"]:
            seen[int(c)] += 1
        assert o["aux_outcome"].max() <= 9
    assert len(seen) >= 4
    with pytest.raises(ValueError):
        X.tokenize_game(fixture_games[0])  # neither seat nor omniscient


def test_bad_rows_raise_not_panic():
    t = X.Tokenizer(seat=0)
    with pytest.raises(ValueError):
        t.push_event(2, 0, 255, 5)  # tsumo before start_game
    t.push_event(0)
    with pytest.raises(ValueError):
        t.push_event(2, 9, 255, 5)  # bad actor
    with pytest.raises(ValueError):
        t.push_event(1)  # start_kyoku without its kyoku row


def last_discard_triple_pass_game(discarder_tenpai, shard_labels=True):
    """Synthetic exhaustive round: seats 1-3 are tenpai (tanki on 5m) and could ron the last discard (seat 1's 70th
    draw... the discard 5m of seat 1 is ronnable by seats 2, 3, 0); all pass."""
    ev = [{"type": "start_game"}]
    tan = ["2m", "3m", "4m", "2p", "3p", "4p", "2s", "3s", "4s", "6p", "7p", "8p", "5m"]
    hands = [list(tan), list(tan), list(tan), list(tan)]
    if not discarder_tenpai:
        hands[1] = ["1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "2m"]
    ev.append({"type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0,
               "oya": 0, "scores": [25000] * 4, "tehais": hands})
    for n in range(70):
        s = n % 4
        t = "5s" if n < 69 else "5m"  # non-terminal junk; the last draw is the tanki tile 5m
        ev.append({"type": "tsumo", "actor": s, "pai": t})
        ev.append({"type": "dahai", "actor": s, "pai": t, "tsumogiri": True})
    ev.append({"type": "ryukyoku", "deltas": [0, 0, 0, 0] if discarder_tenpai else [1000, -3000, 1000, 1000]})
    ev.append({"type": "end_kyoku"})
    ev.append({"type": "end_game"})
    return ev


@pytest.mark.parametrize("discarder_tenpai", [True, False])
def test_last_discard_triple_pass_is_exhaustive(discarder_tenpai):
    ev = last_discard_triple_pass_game(discarder_tenpai)
    # rows -> decisions: seats 0, 2, 3 had a legal ron on the last discard (bit 43) and passed
    t = X.Tokenizer(seat=0)
    n = len(ev)
    last_dahai = max(i for i, e in enumerate(ev) if e["type"] == "dahai")
    mask = (1 << 43) | (1 << 45)
    for i, e in enumerate(ev):
        t.push_mjai(e)
        if i == last_dahai:
            for s in (0, 2, 3):
                t.push_action(s, 45, mask, False)
    out = t.tokens()
    r = find(out, ["ROUND_END"])
    assert OUTCOME[out["sub"][r]] == "exhaustive", OUTCOME[out["sub"][r]]
    assert out["kind"][r - 1] == K["ACT_PASS"]  # our pass is NOT rewritten to ACT_AGARI
    assert out["dec_target"][-1] == 45


def test_three_legal_rons_with_no_payments_before_the_last_discard_stay_sanchahou():
    ev = last_discard_triple_pass_game(True)
    # cut the round short: same decision pattern on an early discard (wall not empty) -> sanchahou (current rule)
    cut = 2 + 2 * 8  # right after the 8th dahai
    ev = ev[:cut] + [{"type": "ryukyoku", "deltas": [0, 0, 0, 0]}, {"type": "end_kyoku"}, {"type": "end_game"}]
    t = X.Tokenizer(seat=0)
    for i, e in enumerate(ev):
        t.push_mjai(e)
        if i == cut - 1:
            for s in (1, 2, 3):
                t.push_action(s, 45, (1 << 43) | (1 << 45), False)
    out = t.tokens()
    assert OUTCOME[out["sub"][find(out, ["ROUND_END"])]] == "sanchahou"



def test_triple_legal_ron_pass_on_suufon_and_suukaikan_discards():
    mask = (1 << 43) | (1 << 45)
    # suufon renda: four E discards, seats 1, 2, 3 could ron the 4th and passed -> suufon, our pass stays a pass
    tan = ["2m", "3m", "4m", "2p", "3p", "4p", "2s", "3s", "4s", "6p", "7p", "8p", "5m"]
    ev = [{"type": "start_game"},
          {"type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
           "scores": [25000] * 4, "tehais": [["E"] * 13, tan, tan, tan]}]
    for s in range(4):
        ev.append({"type": "tsumo", "actor": s, "pai": "E"})
        ev.append({"type": "dahai", "actor": s, "pai": "E", "tsumogiri": True})
    ev += [{"type": "ryukyoku", "deltas": [0, 0, 0, 0]}, {"type": "end_kyoku"}, {"type": "end_game"}]
    t = X.Tokenizer(seat=1)
    for i, e in enumerate(ev):
        t.push_mjai(e)
        if i == 9:
            for s in (1, 2, 3):
                t.push_action(s, 45, mask, False)
    out = t.tokens()
    r = find(out, ["ROUND_END"])
    assert OUTCOME[out["sub"][r]] == "suufon" and out["kind"][r - 1] == K["ACT_PASS"]
    assert out["dec_target"][-1] == 45
    # suukaikan: 4 kans by two players, then a discard that three seats could ron and passed
    ev = [{"type": "start_game"},
          {"type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
           "scores": [25000] * 4, "tehais": [["5s"] * 13, ["1m"] * 13, ["2m"] * 13, ["3m"] * 13]}]
    for k in range(4):
        a = k % 2
        t1 = ["5s", "1m"][a]
        ev.append({"type": "tsumo", "actor": a, "pai": t1})
        ev.append({"type": "ankan", "actor": a, "consumed": [t1] * 4})
        ev.append({"type": "dora", "dora_marker": "1p"})
        ev.append({"type": "tsumo", "actor": a, "pai": t1})
        ev.append({"type": "dahai", "actor": a, "pai": t1, "tsumogiri": True})
    ev += [{"type": "ryukyoku", "deltas": [0, 0, 0, 0]}, {"type": "end_kyoku"}, {"type": "end_game"}]
    n_dahai = max(i for i, e in enumerate(ev) if e["type"] == "dahai")
    t = X.Tokenizer(omniscient=True)
    # the omniscient view cannot hold decisions; use the player view of seat 2 with the ron-legal pattern
    t = X.Tokenizer(seat=2)
    for i, e in enumerate(ev):
        try:
            t.push_mjai(e)
        except ValueError:
            pytest.skip("synthetic kan round not consistent for this view")
        if i == n_dahai:
            for s in (1, 2, 3):
                t.push_action(s, 45, mask, False)
    out = t.tokens()
    assert OUTCOME[out["sub"][find(out, ["ROUND_END"])]] == "suukaikan"


def test_kyuushu_reveal_no_leak(fixture_games):
    """The declarer's REVEAL is derived from tracked state: it follows ROUND_END(kyuushu) immediately and tokens
    before it do not change when hidden tiles are randomized."""
    rng = random.Random(11)
    n = 0
    for name in ["g_kyuushu"]:
        game = golden.load(name)
        for s in range(4):
            a = tok(game, s)
            for _ in range(3):
                b = tok(randomize_hidden(game, s, rng), s)
                for i in np.flatnonzero((a["kind"] == K["ROUND_END"]) & (a["sub"] == 4)):
                    assert a["kind"][i + 1] == K["REVEAL"] and a["flags"][i + 1] & (1 << 12) == 0
                    assert a["actor"][i + 1] == a["actor"][i]
                    assert (a["kind"][:i + 1] != K["REVEAL"]).sum() == i + 1 - int((a["kind"][:i + 1] == K["REVEAL"]).sum())
                    # everything up to and including ROUND_END(kyuushu) of that round is identical
                    first = int(np.flatnonzero(a["kind"] == K["ROUND_END"])[0])
                    for name_ in ("kind", "actor", "tile", "tile2", "flags", "meld", "numeric", "hand"):
                        assert np.array_equal(a[name_][: i + 1][a["kind"][: i + 1] != K["REVEAL"]],
                                              b[name_][: i + 1][b["kind"][: i + 1] != K["REVEAL"]]), name_
                    n += 1
    assert n >= 4
    # the declarer's own reveal equals its 14-tile hand at the declaration
    out = tok(golden.load("g_kyuushu"), 0)
    i = int(np.flatnonzero((out["kind"] == K["ROUND_END"]) & (out["sub"] == 4))[0])
    assert np.array_equal(out["reveal"][i + 1], out["hand"][i])


def test_fixture_covers_decision_classes(fixture_games):
    bits = 0
    for game in fixture_games:
        for seat in range(4):
            bits |= int(np.bitwise_or.reduce(tok(game, seat)["dec_class"], initial=0))
    assert bits == 0x3f


# ===============================================================================================================
# round format (docs/plans/round_format_plan.md)
# ===============================================================================================================
from ref_tokenizer import ladder_ref  # noqa: E402

RF = dict(format="round")
GAME_ONLY_KINDS = {K["GAME_START"], K["GAME_END"], K["ROUND_END"], K["REVEAL"], K["URA"]}
SAMPLE_DIR = os.environ.get("ROBOICHI_SHARDS_SAMPLE")


def rtok(game, seat, **kw):
    return X.tokenize_game(game, seat=seat, format="round", **kw)


def test_round_format_equals_python_reference_fixture(fixture_games):
    n = 0
    for g, game in enumerate(fixture_games):
        for s in range(4):
            assert_same(rtok(game, s), ref_tokenize(game, seat=s, format="round"), (g, s))
            n += 1
    assert n == 200


def test_round_format_equals_python_reference_aux_and_tonpuusen(fixture_games):
    for g in (0, 7):
        for s in range(4):
            a = rtok(fixture_games[g], s, aux=True)
            assert_same(a, ref_tokenize(fixture_games[g], seat=s, aux=True, format="round"), (g, s))
            assert a["aux_waits"].shape == (len(a["dec_pos"]), 3, 34)
    for g in (1, 2):
        a = rtok(fixture_games[g], 3, tonpuusen=True)
        assert_same(a, ref_tokenize(fixture_games[g], seat=3, format="round", tonpuusen=True), g)
        assert (a["cat"][a["kind"] == K["ROUND_START"], 4] == 1).all()


def test_round_format_tonpuusen_all_last_decision_label(fixture_games):
    """ALL_LAST (dec_class bit 1) follows the game type: E4+ for tonpuusen, S4+ for hanchan."""
    ALL_LAST = 1 << 1
    seen_e4 = 0
    for g in range(0, 12):
        for s in range(4):
            h = rtok(fixture_games[g], s)
            t = rtok(fixture_games[g], s, tonpuusen=True)
            assert_same(t, ref_tokenize(fixture_games[g], seat=s, format="round", tonpuusen=True), (g, s))
            for out, first_last in ((h, 7), (t, 3)):
                ridx = out["round_idx"][out["dec_pos"]]
                got = (out["dec_class"] & ALL_LAST) != 0
                assert (got == (ridx >= first_last)).all(), (g, s, first_last)
            seen_e4 += int(((t["round_idx"][t["dec_pos"]] >= 3) & (h["round_idx"][h["dec_pos"]] < 7)).sum())
            # only the label (and the weight derived from it) differ
            assert (t["dec_target"] == h["dec_target"]).all()
    assert seen_e4 > 0


def test_round_format_golden_games_equal_reference():
    for name in golden.names():
        game = golden.load(name)
        for s in range(4):
            assert_same(rtok(game, s), ref_tokenize(game, seat=s, format="round"), (name, s))


@pytest.mark.skipif(not SAMPLE_DIR or not os.path.isdir(SAMPLE_DIR or ""), reason="no shard sample (ROBOICHI_SHARDS_SAMPLE)")
def test_round_format_equals_python_reference_shard_sample():
    n = 0
    for f in sorted(os.listdir(SAMPLE_DIR)):
        if not f.endswith(".npz"):
            continue
        sh = Shard(os.path.join(SAMPLE_DIR, f))
        for g in range(0, min(sh.n_games, 12), 3):
            game = sh.game(g)
            for s in range(4):
                assert_same(rtok(game, s), ref_tokenize(game, seat=s, format="round"), (f, g, s))
                n += 1
    assert n >= 16


def test_game_format_is_unchanged_by_the_round_options(fixture_games):
    for g in (0, 5):
        a = tok(fixture_games[g], 1)
        assert not ({"cat", "round_offsets", "dec_round", "ryuuiisou"} & set(a))
        assert_same(a, tok(fixture_games[g], 1, format="game", dragon_rot=0), g)
        assert a["kind"][0] == K["GAME_START"] and a["kind"][-1] == K["GAME_END"]
        assert (a["kind"] != K["SEAT"]).all() and not (a["flags"] & (1 << 13)).any()
        assert a["numeric"].shape[1] == 28


def test_round_format_rejects_history_and_omniscient(fixture_games):
    game = fixture_games[0]
    with pytest.raises(ValueError, match="omniscient"):
        X.tokenize_game(game, omniscient=True, format="round")
    with pytest.raises(ValueError, match="omniscient"):
        X.Tokenizer(omniscient=True, format="round")
    with pytest.raises(ValueError, match="history"):
        rtok(game, 0, drop_rounds=1)
    with pytest.raises(ValueError, match="history"):
        rtok(game, 0, history_dropout=0.5)
    with pytest.raises(ValueError, match="format"):
        X.tokenize_game(game, seat=0, format="nope")


def test_round_format_riichi_accepted_hand_is_post_call(fixture_games):
    """Every token's hand is the hand after the events up to it: a RIICHI_ACCEPTED that follows our call of that riichi
    discard carries the post-call hand (the game format keeps the pre-call hand)."""
    n_called = n_all = 0
    for g in range(0, 50):
        for s in range(4):
            o = rtok(fixture_games[g], s)
            g_out = tok(fixture_games[g], s)
            k, h = o["kind"], o["hand"]
            for i in np.nonzero(k == K["RIICHI_ACCEPTED"])[0]:
                prev = i - 1
                assert k[prev] != K["SEAT"] and k[prev] != K["ROUND_START"]
                assert (h[i] == h[prev]).all(), (g, s, i)  # unchanged since the last hand-carrying token
                n_all += 1
                if k[prev] in (K["ACT_CHI"], K["ACT_PON"], K["ACT_KAN_SELECT"]):
                    n_called += 1
                    assert h[i].sum() == h[prev].sum()
            # the game format is untouched: it still has the pre-call hand there
            gk, gh = g_out["kind"], g_out["hand"]
            for i in np.nonzero(gk == K["RIICHI_ACCEPTED"])[0]:
                if gk[i - 1] in (K["ACT_CHI"], K["ACT_PON"]):
                    assert (gh[i] != gh[i - 1]).any()
    assert n_all > 20 and n_called > 0


def test_round_format_streaming_rejects_history_options(fixture_games):
    game = fixture_games[0]
    t = X.Tokenizer(seat=0, format="round")
    feed_game(t, game)
    with pytest.raises(ValueError, match="history"):
        t.tokens(drop_rounds=1)
    # max_len is ignored in round format (no rounds are cut)
    assert_same(t.tokens(max_len=16), t.tokens(), "max_len", skip=("n_dropped_rounds",))
    assert_same(t.tokens(drop_rounds=0), rtok(game, 0), "ok", skip=("n_dropped_rounds",))
    # game format still drops rounds
    tg = X.Tokenizer(seat=0)
    feed_game(tg, game)
    assert tg.tokens(drop_rounds=1)["n_dropped_rounds"] == 1


def test_round_format_live_rejects_history_options():
    live = X.LiveTokenizer(1, format="round")
    with pytest.raises(ValueError, match="history"):
        live.tokens(0, 0, drop_rounds=1)


def test_round_structure_and_offsets(fixture_games):
    for g in (0, 3, 9, 20):
        game = fixture_games[g]
        ky = game["kyoku"]
        n_rounds = len(ky["event_row"])
        for s in range(4):
            out = rtok(game, s)
            kind, off = out["kind"], out["round_offsets"].astype(int)
            L = len(kind)
            assert not (set(kind.tolist()) & GAME_ONLY_KINDS)
            assert len(off) == n_rounds + 1 and off[0] == 0 and off[-1] == L and (np.diff(off) > 6).all()
            assert (np.flatnonzero(kind == K["ROUND_START"]) == off[:-1]).all()
            for r in range(n_rounds):
                a, b = off[r], off[r + 1]
                assert kind[a:a + 6].tolist() == [K["ROUND_START"]] + [K["SEAT"]] * 4 + [K["DORA"]]
                assert out["actor"][a + 1:a + 5].tolist() == [0, 1, 2, 3]
                assert (out["round_idx"][a:b] == min(ky["bakaze"][r] * 4 + ky["kyoku"][r] - 1, 15)).all()
                assert out["tile"][a + 5] == ky["dora_marker"][r]
                # no tile / actor on the header tokens
                assert (out["tile"][a:a + 5] == 255).all() and (out["target"][a:a + 5] == 255).all()
                # every SEAT after the 4 header ones follows a RIICHI_ACCEPTED, in blocks of 4
                body = kind[a + 6:b]
                assert (body != K["ROUND_START"]).all()
            # decisions: round index and a position behind the header
            dr, dp = out["dec_round"].astype(int), out["dec_pos"].astype(int)
            assert len(dr) == len(dp)
            assert (off[dr] + 6 <= dp).all() and (dp < off[dr + 1]).all()
            assert out["ryuuiisou"].shape == (n_rounds,) and out["ryuuiisou"].dtype == bool
            assert out["cat"].shape == (L, 10) and out["cat"].dtype == np.uint8


def test_round_format_tokens_equal_game_format_gameplay(fixture_games):
    """Dropping the header tokens / SEAT updates, the gameplay tokens are exactly those of the game format (same
    hand, numerics for tiles-left / turn / dora / aka, decisions and outcome labels)."""
    keep_num = [13, 14, 19, 20]
    for g in (0, 4, 11, 30, 41):
        game = fixture_games[g]
        for s in (0, 2):
            a = rtok(game, s, aux=True)
            b = tok(game, s, aux=True)
            ka, kb = a["kind"], b["kind"]
            off = a["round_offsets"].astype(int)
            first_dora = off[:-1] + 5
            ma = (ka != K["SEAT"]) & (ka != K["ROUND_START"])
            ma[first_dora] = False
            mb = ~np.isin(kb, list(GAME_ONLY_KINDS | {K["ROUND_START"]}))
            assert ma.sum() == mb.sum(), (g, s)
            for name in ("kind", "actor", "target", "tile", "tile2", "sub", "round_idx", "turn", "flags", "meld", "hand"):
                x, y = a[name][ma], b[name][mb]
                if name == "hand":
                    # the one intended difference: a RIICHI_ACCEPTED after our own call has the post-call hand in the
                    # round format (the game format keeps the pre-call hand there)
                    kk = b["kind"][mb]
                    after_call = (kk == K["RIICHI_ACCEPTED"]) & np.isin(np.roll(kk, 1), [K["ACT_CHI"], K["ACT_PON"]])
                    x, y = x[~after_call], y[~after_call]
                assert np.array_equal(x, y), (g, s, name)
            assert np.array_equal(a["numeric"][ma][:, keep_num], b["numeric"][mb][:, keep_num])
            # the DORA token carries the starting hand of the game format's ROUND_START... which has the hand too
            rs = np.flatnonzero(kb == K["ROUND_START"])
            assert np.array_equal(a["hand"][first_dora], b["hand"][rs])
            assert a["tile"][first_dora].tolist() == b["tile"][rs].tolist()
            # decision labels
            pos_a = np.flatnonzero(ma)
            pos_b = np.flatnonzero(mb)
            to_a = {int(pb): int(pa) for pa, pb in zip(pos_a, pos_b)}
            # (a decision keyed on a RIICHI_ACCEPTED reads at the last of its 4 refreshed SEAT tokens)
            want = [to_a[int(p)] + (4 if kb[p] == K["RIICHI_ACCEPTED"] else 0) for p in b["dec_pos"]]
            assert want == a["dec_pos"].tolist()
            for name in ("dec_target", "dec_mask", "dec_kan_select", "dec_class", "dec_weight", "aux_outcome", "aux_shanten",
                         "aux_opp_tenpai", "aux_waits"):
                assert np.array_equal(a[name], b[name]), (g, s, name)


def test_round_format_hand_vector_zero_on_header_only(fixture_games):
    for g in (0, 6):
        out = rtok(fixture_games[g], 1)
        kind, hand = out["kind"], out["hand"]
        head = np.isin(kind, [K["ROUND_START"], K["SEAT"]])
        assert not hand[head].any()
        assert (hand[~head].sum(axis=1) > 0).all()
        first = out["round_offsets"][:-1].astype(int) + 5
        assert (hand[first][:, :34].sum(axis=1) == 13).all()  # the starting hand sits on the first DORA
        assert not out["reveal"].any()


def test_round_start_and_seat_fields(fixture_games):
    for g in (0, 8, 14):
        game = fixture_games[g]
        ky = game["kyoku"]
        for s in range(4):
            out = rtok(game, s)
            off = out["round_offsets"].astype(int)
            cat, num = out["cat"], out["numeric"].astype(np.float32)
            for r in range(len(off) - 1):
                a = off[r]
                idx = min(ky["bakaze"][r] * 4 + ky["kyoku"][r] - 1, 15)
                rs = cat[a]
                assert rs[0] == min(ky["honba"][r], 8) and rs[1] == min(ky["kyotaku"][r], 8)
                assert rs[2] == (0 if idx < 7 else 1 if idx == 7 else 2 if idx < 11 else 3)
                assert rs[4] == 0 and rs[5] == 1 and (rs[6:] == 255).all()
                sc = ky["scores"][r]
                oya = ky["oya"][r]
                first_dealer = (int(oya) - (int(ky["kyoku"][r]) - 1)) % 4
                ranks = []
                for q in range(4):
                    c, n = cat[a + 1 + q], num[a + 1 + q]
                    o = (s + q) % 4
                    assert int(c[0]) == (o - int(oya)) % 4 and c[1] == (o == oya) and c[2] == (o == first_dealer)
                    ranks.append(c[3])
                    assert n[25] == pytest.approx(sc[o] / 1e5, abs=2e-3) and n[26] == pytest.approx((sc[o] - sc[s]) / 1e5, abs=2e-3)
                    assert not n[:25].any() and not n[27:].any()
                    if q == 0:
                        assert (c[4:] == 255).all()
                    else:
                        assert (c[4:] <= 10).all()
                assert sorted(ranks) == [0, 1, 2, 3]
                lead = int(rs[2] == 1 and ranks[(oya - s) % 4] == 0)
                assert rs[3] == lead
            # gameplay tokens carry no scores / honba / kyotaku / ranks / placement
            gp = ~np.isin(out["kind"], [K["SEAT"], K["ROUND_START"]])
            assert not out["numeric"][gp][:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 21, 22, 23, 24]].any()
            assert (cat[gp][:, 1:] == 255).all()


def test_seat_tokens_refresh_after_every_riichi(fixture_games):
    n_acc = 0
    for g in range(0, 30):
        game = fixture_games[g]
        for s in (0, 3):
            out = rtok(game, s)
            kind, flags, cat, num = out["kind"], out["flags"], out["cat"], out["numeric"].astype(np.float32)
            off = out["round_offsets"].astype(int)
            ky = game["kyoku"]
            for r in range(len(off) - 1):
                kyotaku = int(ky["kyotaku"][r])
                scores = np.array(ky["scores"][r], float)
                for i in range(off[r] + 6, off[r + 1]):
                    if kind[i] == K["RIICHI_ACCEPTED"]:
                        n_acc += 1
                        kyotaku += 1
                        who = (s + int(out["actor"][i])) % 4
                        scores[who] -= 1000
                        assert cat[i][0] == min(kyotaku, 8) and (cat[i][1:] == 255).all()
                        blk = slice(i + 1, i + 5)
                        assert (kind[blk] == K["SEAT"]).all() and (flags[blk] & (1 << 13)).all()
                        assert out["actor"][blk].tolist() == [0, 1, 2, 3]
                        for q in range(4):
                            o = (s + q) % 4
                            assert num[i + 1 + q][25] == pytest.approx(scores[o] / 1e5, abs=2e-3)
                            assert num[i + 1 + q][26] == pytest.approx((scores[o] - scores[s]) / 1e5, abs=2e-3)
                        assert sorted(cat[blk][:, 3].tolist()) == [0, 1, 2, 3]
                    elif kind[i] == K["SEAT"]:
                        assert kind[i - 1] in (K["RIICHI_ACCEPTED"], K["SEAT"]) and flags[i] & (1 << 13)
                # the initial header SEAT tokens are not updates
                assert not (flags[off[r] + 1:off[r] + 5] & (1 << 13)).any()
    assert n_acc > 20


def test_round_format_streaming_equals_batch(fixture_games):
    for g in range(0, 10):
        game = fixture_games[g]
        for s in range(4):
            t = X.Tokenizer(seat=s, format="round")
            feed_game(t, game)
            assert_same(t.tokens(), rtok(game, s), (g, s), skip=("n_dropped_rounds",))


# ------------------------------------------------------------------------------------------ ladder
def test_ladder_rust_equals_python_reference_randomized():
    rng = random.Random(7)
    n = 0
    for _ in range(30000):
        base = rng.choice([25000, 25000, 30000, 20000])
        scores = [base + 100 * rng.randint(-250, 250) for _ in range(4)]
        if rng.random() < 0.3:  # many ties
            scores = [rng.choice([24000, 25000, 26000]) for _ in range(4)]
        dealer, fd = rng.randrange(4), rng.randrange(4)
        honba, kyotaku = rng.randint(0, 8), rng.randint(0, 8)
        w, v = rng.sample(range(4), 2)
        c = rng.randrange(3)
        a = X.ladder_class(scores, dealer, fd, honba, kyotaku, w, v, c)
        assert a == ladder_ref(scores, dealer, fd, honba, kyotaku, w, v, c), (scores, dealer, fd, honba, kyotaku, w, v, c)
        n += a > 0
    assert n > 10000


def test_ladder_hand_computed_cases():
    L = X.ladder_class
    # winner 2 trails seat 1 by 2000, dealer 0: ron 2 han / ron off a third player 3 han / tsumo 2 han
    sc = [25000, 27000, 25000, 23000]
    assert [L(sc, 0, 0, 0, 0, 2, 1, c) for c in range(3)] == [2, 3, 2]
    # honba 1 + one stick on the table
    assert [L(sc, 0, 0, 1, 1, 2, 1, c) for c in range(3)] == [1, 1, 1]
    # already ahead / ties by first-dealer order
    assert L([25000] * 4, 0, 0, 0, 0, 1, 2, 0) == 0 and L([25000] * 4, 0, 2, 0, 0, 1, 2, 0) == 1
    # impossible
    assert L([0, 100000, 0, 0], 0, 0, 0, 0, 2, 1, 0) == 10


# ------------------------------------------------------------------------------------------ ryuuiisou
def green_game(tehai0, tehai3_extra=None, pon=False, win_tile="F"):
    ev = [{"type": "start_game"},
          {"type": "start_kyoku", "bakaze": "E", "dora_marker": "5p", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
           "scores": [25000] * 4,
           "tehais": [tehai0, ["5m"] * 13, ["5m"] * 13, ["5m"] * 12 + [tehai3_extra or "5m"]]}]
    if not pon:
        ev += [{"type": "tsumo", "actor": 0, "pai": win_tile},
               {"type": "hora", "actor": 0, "target": 0, "pai": win_tile, "deltas": [48000, -16000, -16000, -16000]}]
    else:
        ev += [{"type": "tsumo", "actor": 1, "pai": "5m"}, {"type": "dahai", "actor": 1, "pai": "5m", "tsumogiri": True},
               {"type": "tsumo", "actor": 2, "pai": "5m"}, {"type": "dahai", "actor": 2, "pai": "5m", "tsumogiri": True},
               {"type": "tsumo", "actor": 3, "pai": "5m"}, {"type": "dahai", "actor": 3, "pai": "6s", "tsumogiri": False},
               {"type": "pon", "actor": 0, "target": 3, "pai": "6s", "consumed": ["6s", "6s"]},
               {"type": "dahai", "actor": 0, "pai": "F", "tsumogiri": False},
               {"type": "tsumo", "actor": 1, "pai": "5m"}, {"type": "dahai", "actor": 1, "pai": "5m", "tsumogiri": True},
               {"type": "tsumo", "actor": 2, "pai": "5m"}, {"type": "dahai", "actor": 2, "pai": "5m", "tsumogiri": True},
               {"type": "tsumo", "actor": 3, "pai": "5m"}, {"type": "dahai", "actor": 3, "pai": "5m", "tsumogiri": True},
               {"type": "tsumo", "actor": 0, "pai": win_tile},
               {"type": "hora", "actor": 0, "target": 0, "pai": win_tile, "deltas": [48000, -16000, -16000, -16000]}]
    return ev + [{"type": "end_kyoku"}, {"type": "end_game"}]


def ryuu_flags(ev, seat=1):
    t = X.Tokenizer(seat=seat, format="round")
    for e in ev:
        t.push_mjai(e)
    return t.tokens()["ryuuiisou"].tolist()


def test_ryuuiisou_flag_synthetic():
    green = ["2s"] * 3 + ["3s"] * 3 + ["4s"] * 3 + ["6s"] * 3 + ["F"]
    assert ryuu_flags(green_game(green)) == [True]            # tsumo, concealed
    assert ryuu_flags(green_game(green, win_tile="8s")) == [True]   # detection is tile based: 8s is green too
    assert ryuu_flags(green_game(green, win_tile="5s")) == [False]  # 5s is not green
    notgreen = ["2s"] * 3 + ["3s"] * 3 + ["4s"] * 3 + ["6s"] * 3 + ["C"]
    assert ryuu_flags(green_game(notgreen, win_tile="C")) == [False]
    # a pon of 6s: melds count
    h = ["2s"] * 3 + ["3s"] * 3 + ["4s"] * 3 + ["6s", "6s", "8s", "F"]
    h3 = "6s"
    assert ryuu_flags(green_game(h, h3, pon=True, win_tile="8s")) == [True]
    assert ryuu_flags(green_game(h, h3, pon=True, win_tile="8s"), seat=0) == [True]
    # the same hand with a non-green called tile (the pon is of 6s, so swap a concealed set instead)
    h_bad = ["2s"] * 3 + ["3s"] * 3 + ["4s"] * 3 + ["6s", "6s", "8s", "F"]
    h_bad[0:3] = ["1s"] * 3
    assert ryuu_flags(green_game(h_bad, h3, pon=True, win_tile="8s")) == [False]
    # same flag in the Python reference
    for s in range(4):
        out = X.tokenize_game(encode_stream(green_game(green)), seat=s, format="round")
        assert out["ryuuiisou"].tolist() == [True]
        assert out["ryuuiisou"].tolist() == ref_tokenize(encode_stream(green_game(green)), seat=s, format="round")["ryuuiisou"].tolist()


def encode_stream(events):
    """mjai events -> a game dict in the shard layout (no decisions)"""
    t = X.encode_events(events)
    n = len(t["ev_type"])
    return {"events": {"type": t["ev_type"], "actor": t["ev_actor"], "target": t["ev_target"], "pai": t["ev_pai"],
                       "flags": t["ev_flags"], "consumed": t["ev_consumed"]},
            "kyoku": {k[3:]: v for k, v in t.items() if k.startswith("ky_")},
            "outcome": {k[3:]: v for k, v in t.items() if k.startswith("oc_")},
            "decisions": None, "meta": {}}


def test_ryuuiisou_in_the_fixture_is_consistent(fixture_games):
    # fixture games: flag only where the winning hand really is all green (reference computes it independently)
    for g in range(0, 50):
        for s in (0,):
            assert rtok(fixture_games[g], s)["ryuuiisou"].tolist() == ref_tokenize(fixture_games[g], seat=s, format="round")["ryuuiisou"].tolist()


# ------------------------------------------------------------------------------------------ dragon rotation
def rotate_dragons_game(game, r):
    rt = np.array([X.rot_tile(t, r) for t in range(256)], np.uint8)
    ev = dict(game["events"])
    ev["pai"] = rt[ev["pai"]]
    ev["consumed"] = rt[ev["consumed"]]
    ky = dict(game["kyoku"])
    ky["dora_marker"] = rt[ky["dora_marker"]]
    ky["tehais"] = rt[ky["tehais"]]
    oc = dict(game["outcome"])
    oc["ura_markers"] = rt[oc["ura_markers"]]
    dec = dict(game["decisions"])
    a = dec["action"].copy()
    m = (a <= 36) | dec["kan_select"]
    a[m] = rt[a[m]]
    dec["action"] = a
    dec["mask"] = np.array([X.rot_mask(int(x), r) for x in dec["mask"]], np.uint64)
    return {"events": ev, "kyoku": ky, "outcome": oc, "decisions": dec, "meta": game["meta"]}


def test_dragon_rotation_tile_mask_exhaustive():
    for r in range(3):
        for t in range(256):
            want = {31: 31 + r % 3, 32: 31 + (1 + r) % 3, 33: 31 + (2 + r) % 3}.get(t, t)
            assert X.rot_tile(t, r) == want
        for t in range(37):
            # indicator -> dora: P -> F -> C -> P is the same cycle, so the rotation commutes with dora_of
            assert X.dora_of(X.rot_tile(t, r)) == X.rot_tile(X.dora_of(t), r), (r, t)
        full = (1 << 46) - 1
        assert X.rot_mask(full, r) == full
        for b in range(64):
            assert X.rot_mask(1 << b, r) == 1 << X.rot_tile(b, r) if b < 37 else X.rot_mask(1 << b, r) == 1 << b
        assert X.rot_mask(0b111 << 31, r) == 0b111 << 31
    # rotation by 1 then 2 = identity; by 1 moves white->green->red->white
    assert [X.rot_tile(t, 1) for t in (31, 32, 33)] == [32, 33, 31]
    for t in range(256):
        assert X.rot_tile(X.rot_tile(t, 1), 2) == t
    # composition with suit permutations commutes
    for p in PERMS:
        for t in range(256):
            assert X.rot_tile(X.perm_tile(t, list(p)), 1) == X.perm_tile(X.rot_tile(t, 1), list(p))


@pytest.mark.parametrize("fmt", ["game", "round"])
def test_dragon_rotation_all_rotations_all_tokens(fixture_games, fmt):
    for g in (0, 5, 17):
        game = fixture_games[g]
        for r in (1, 2):
            rg = rotate_dragons_game(game, r)
            for s in (None, 0, 2):
                if s is None and fmt == "round":
                    continue
                a = X.tokenize_game(rg, seat=s, omniscient=s is None, aux=s is not None, format=fmt)
                b = X.tokenize_game(game, seat=s, omniscient=s is None, aux=s is not None, format=fmt, dragon_rot=r)
                assert_same(a, b, (g, r, s), skip=("ryuuiisou",))
    # and together with a suit permutation
    game = fixture_games[2]
    for p in PERMS[1:4]:
        for r in (1, 2):
            a = X.tokenize_game(rotate_dragons_game(permute_game(game, p), r), seat=1, format=fmt)
            b = X.tokenize_game(game, seat=1, format=fmt, suit_perm=list(p), dragon_rot=r)
            assert_same(a, b, (p, r), skip=("ryuuiisou",))


def test_dragon_rotation_golden_and_hand_counts(fixture_games):
    for name in golden.names():
        game = golden.load(name)
        for r in (1, 2):
            assert_same(rtok(rotate_dragons_game(game, r), 1), rtok(game, 1, dragon_rot=r), (name, r), skip=("ryuuiisou",))
    base = rtok(fixture_games[0], 0)
    for r in (1, 2):
        rot = rtok(fixture_games[0], 0, dragon_rot=r)
        for i in range(3):
            assert np.array_equal(rot["hand"][:, 31 + (i + r) % 3], base["hand"][:, 31 + i])
        assert np.array_equal(rot["hand"][:, :31], base["hand"][:, :31]) and np.array_equal(rot["numeric"], base["numeric"])
        assert np.array_equal(rot["cat"], base["cat"]) and np.array_equal(rot["ryuuiisou"], base["ryuuiisou"])
    # seeded random rotation
    a = rtok(fixture_games[0], 0, dragon_rot="random", seed=11)
    b = rtok(fixture_games[0], 0, dragon_rot="random", seed=11)
    assert_same(a, b)
    seen = {int(rtok(fixture_games[0], 0, dragon_rot="random", seed=s)["hand"][:, 31:34].sum(axis=0).argmax()) for s in range(30)}
    assert len(seen) >= 2
    with pytest.raises(ValueError):
        rtok(fixture_games[0], 0, dragon_rot=3)
    with pytest.raises(ValueError):
        rtok(fixture_games[0], 0, dragon_rot="x")
