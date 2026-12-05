# SPDX-License-Identifier: Apache-2.0
"""B2: Rust event encoder == the Python reference encoder (bot/preprocess.py ShardBuilder) on RiichiEnv logs."""
import copy

import numpy as np
import pytest

import riichienv_ext as X
from helpers import FIXTURE_SHARD, play_game  # noqa: F401  (also puts the repo root on sys.path)

from bot.preprocess import ShardBuilder, decode_game  # noqa: E402
from bot.shard_dataset import Shard  # noqa: E402

TABLE_KEYS = None


class _Grp:
    def take_final_scores(self):
        return [0, 0, 0, 0]

    def take_rank_by_player(self):
        return [0, 1, 2, 3]


class _GP:
    """libriichi Gameplay stand-in with no decisions (we only compare the event tables)."""

    def __init__(self, pid):
        self.pid = pid

    def take_player_id(self):
        return self.pid

    def take_actions(self):
        return []

    def take_event_idxs(self):
        return []

    def take_mask_bits(self):
        return []

    def take_kan_selects(self):
        return []

    def take_at_kyoku(self):
        return b""

    def take_at_turns(self):
        return b""

    def take_grp(self):
        return _Grp()


def reference_tables(events):
    sb = ShardBuilder()
    sb.add_game(1, "x", "", events, [_GP(i) for i in range(4)])
    arrs = sb.arrays()
    return {k: v for k, v in arrs.items() if k[:3] in ("ev_", "ky_", "oc_")}


def normalize_riichienv_log(log):
    """Known field differences RiichiEnv -> shard schema."""
    out = copy.deepcopy(log)
    for e in out:
        if e["type"] == "start_game":
            e.update(names=["a", "b", "c", "d"], kyoku_first=0, aka_flag=True)
        elif e["type"] == "ankan":
            e.pop("pai", None)  # extra field in RiichiEnv
        elif e["type"] == "hora":
            e.setdefault("ura_markers", [])
    return out


def assert_tables_equal(got, ref, ctx=""):
    assert set(got) == set(ref), (set(got) ^ set(ref))
    for k in ref:
        assert got[k].dtype == ref[k].dtype, (ctx, k, got[k].dtype, ref[k].dtype)
        assert got[k].shape == ref[k].shape, (ctx, k, got[k].shape, ref[k].shape)
        assert np.array_equal(got[k], ref[k]), (ctx, k)


def test_300_riichienv_logs_equal_reference():
    n_hora = n_kan = n_riichi = n_ryu = n_ankan = 0
    for seed in range(300):
        log, _ = play_game(2000 + seed, greedy=(seed % 3 != 0))
        norm = normalize_riichienv_log(log)
        ref = reference_tables(norm)
        # list of dicts and list of JSON strings both accepted
        import json
        got = X.encode_events(log)  # raw (un-normalised) log: encoder handles the differences itself
        assert_tables_equal(got, ref, f"seed {seed}")
        got_s = X.encode_events([json.dumps(e) for e in log])
        assert_tables_equal(got_s, ref, f"seed {seed} (str)")
        types = [e["type"] for e in log]
        n_hora += types.count("hora"); n_riichi += types.count("reach")
        n_kan += types.count("daiminkan") + types.count("kakan"); n_ankan += types.count("ankan")
        n_ryu += types.count("ryukyoku")
    # coverage of the interesting rows
    assert n_hora > 0 and n_riichi > 0 and n_kan > 0 and n_ankan > 0 and n_ryu > 0, (n_hora, n_riichi, n_kan, n_ankan, n_ryu)


def mask_view(table, seat):
    t = {k: v.copy() for k, v in table.items()}
    m = (t["ev_type"] == 2) & (t["ev_actor"] != seat)
    t["ev_pai"][m] = 255
    for s in range(4):
        if s != seat:
            t["ky_tehais"][:, s, :] = 255
    return t


@pytest.mark.parametrize("seat", range(4))
def test_perspective_view(seat):
    for seed in range(5):
        log, _ = play_game(500 + seed)
        omni = X.encode_events(log)
        view = X.encode_events(log, perspective=seat)
        assert_tables_equal(view, mask_view(omni, seat), f"seed {seed}")
        # and the unmasked parts are untouched
        for k in omni:
            if k not in ("ev_pai", "ky_tehais"):
                assert np.array_equal(view[k], omni[k])


def test_shard_games_roundtrip_through_encoder():
    """The encoder run on decode_game() output reproduces the shard's own event / kyoku / outcome rows."""
    sh = Shard(FIXTURE_SHARD)
    for g in range(10):
        events = decode_game(sh, g)
        got = X.encode_events(events)
        e0, e1 = int(sh["g_ev_off"][g]), int(sh["g_ev_off"][g + 1])
        k0, k1 = int(sh["g_ky_off"][g]), int(sh["g_ky_off"][g + 1])
        o0, o1 = int(sh["g_oc_off"][g]), int(sh["g_oc_off"][g + 1])
        for name in ("type", "actor", "target", "pai", "consumed", "flags"):
            assert np.array_equal(got["ev_" + name], sh["ev_" + name][e0:e1]), (g, name)
        for name in ("bakaze", "kyoku", "honba", "kyotaku", "oya", "dora_marker", "scores", "tehais"):
            assert np.array_equal(got["ky_" + name], sh["ky_" + name][k0:k1]), (g, name)
        assert np.array_equal(got["ky_event_row"], sh["ky_event_row"][k0:k1] - e0)
        for name in ("kind", "actor", "target", "deltas", "ura_markers"):
            assert np.array_equal(got["oc_" + name], sh["oc_" + name][o0:o1]), (g, name)
        assert np.array_equal(got["oc_event_row"], sh["oc_event_row"][o0:o1] - e0)


def test_bad_input():
    with pytest.raises(ValueError):
        X.encode_events([{"type": "nope"}])
    with pytest.raises(ValueError):
        X.encode_events([{"type": "dahai", "actor": 0, "pai": "1m"}])
    with pytest.raises(ValueError):
        X.encode_events([], perspective=4)


# ---------------------------------------------------------------------------------------------------------
# Deterministic hand-built mjai event lists (RiichiEnv's current API cannot cheaply force these rare
# situations, so they are raw event lists compared against the reference ShardBuilder).
# ---------------------------------------------------------------------------------------------------------
H = ["1m", "2m", "3m", "4m", "5mr", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"]


def _start(honba=0, kyotaku=0):
    return [
        {"type": "start_game", "names": list("abcd"), "kyoku_first": 0, "aka_flag": True},
        {"type": "start_kyoku", "bakaze": "E", "dora_marker": "5s", "kyoku": 1, "honba": honba,
         "kyotaku": kyotaku, "oya": 0, "scores": [25000] * 4, "tehais": [list(H) for _ in range(4)]},
    ]


def _end():
    return [{"type": "end_kyoku"}, {"type": "end_game"}]


def _check(events):
    ref = reference_tables(normalize_riichienv_log(events))  # drops the extra ankan.pai
    got = X.encode_events(events)
    assert_tables_equal(got, ref)
    return got


def test_double_ron():
    evs = _start() + [
        {"type": "tsumo", "actor": 0, "pai": "9s"},
        {"type": "dahai", "actor": 0, "pai": "9s", "tsumogiri": True},
        {"type": "hora", "actor": 1, "target": 0, "deltas": [-3900, 3900 + 1000, 0, 0], "ura_markers": ["3s"]},
        {"type": "hora", "actor": 2, "target": 0, "deltas": [-2000, 0, 2000, 0], "ura_markers": ["3s", "4p"]},
    ] + _end()
    got = _check(evs)
    assert got["oc_kind"].tolist() == [0, 0]
    assert got["oc_actor"].tolist() == [1, 2] and got["oc_target"].tolist() == [0, 0]
    assert got["oc_event_row"].tolist() == [4, 5]
    assert got["oc_deltas"].tolist() == [[-3900, 4900, 0, 0], [-2000, 0, 2000, 0]]
    assert got["oc_ura_markers"].tolist() == [[20, 255, 255, 255, 255],
                                              [20, 12, 255, 255, 255]]


def test_chankan_and_rinshan():
    evs = _start() + [
        {"type": "tsumo", "actor": 1, "pai": "5m"},
        {"type": "kakan", "actor": 1, "pai": "5m", "consumed": ["5mr", "5m", "5m"]},
        {"type": "hora", "actor": 2, "target": 1, "deltas": [0, -1300, 1300, 0], "ura_markers": []},
    ] + _end()
    got = _check(evs)
    assert got["ev_type"].tolist()[3:5] == [7, 12]
    assert got["ev_consumed"][3].tolist() == [34, 4, 4, 255] and got["ev_pai"][3] == 4
    assert got["oc_actor"].tolist() == [2] and got["oc_target"].tolist() == [1]
    assert got["oc_deltas"].tolist() == [[0, -1300, 1300, 0]]
    assert got["oc_ura_markers"].tolist() == [[255] * 5]

    # rinshan tsumo after an ankan / daiminkan (new dora revealed), then a tsumo win
    evs = _start() + [
        {"type": "tsumo", "actor": 0, "pai": "5m"},
        {"type": "ankan", "actor": 0, "pai": "5m", "consumed": ["5m", "5m", "5m", "5mr"]},
        {"type": "dora", "dora_marker": "2s"},
        {"type": "tsumo", "actor": 0, "pai": "1s"},          # rinshan draw
        {"type": "hora", "actor": 0, "target": 0, "tsumo": True, "deltas": [8000, -4000, -2000, -2000],
         "ura_markers": ["7p"]},
    ] + _end()
    got = _check(evs)
    assert got["ev_type"].tolist()[3:7] == [8, 9, 2, 12]
    assert got["ev_pai"][3] == 255  # ankan.pai ignored
    assert got["ev_consumed"][3].tolist() == [4, 4, 4, 34]
    assert got["ev_pai"][4] == 19 and got["ev_pai"][5] == 18  # dora marker 2s, rinshan 1s
    assert got["oc_actor"].tolist() == [0] and got["oc_target"].tolist() == [0]
    assert got["oc_ura_markers"].tolist() == [[15, 255, 255, 255, 255]]
    assert got["oc_deltas"].tolist() == [[8000, -4000, -2000, -2000]]


def test_four_kan_abort_and_kyuushu():
    evs = _start() + [
        {"type": "tsumo", "actor": 0, "pai": "1m"},
        {"type": "ankan", "actor": 0, "consumed": ["1m"] * 4},
        {"type": "dora", "dora_marker": "2s"},
        {"type": "tsumo", "actor": 0, "pai": "2m"},
        {"type": "dahai", "actor": 0, "pai": "2m", "tsumogiri": True},
        {"type": "daiminkan", "actor": 3, "target": 0, "pai": "2m", "consumed": ["2m"] * 3},
        {"type": "dora", "dora_marker": "3s"},
        {"type": "dahai", "actor": 3, "pai": "9p", "tsumogiri": False},
        {"type": "tsumo", "actor": 1, "pai": "3m"},
        {"type": "ankan", "actor": 1, "consumed": ["3m"] * 4},
        {"type": "dora", "dora_marker": "4s"},
        {"type": "tsumo", "actor": 1, "pai": "4m"},
        {"type": "kakan", "actor": 1, "pai": "4m", "consumed": ["4m"] * 3},
        {"type": "ryukyoku", "reason": "suukaikan", "deltas": [0, 0, 0, 0]},
    ] + _end()
    got = _check(evs)
    assert got["oc_kind"].tolist() == [1] and got["oc_actor"].tolist() == [255]
    assert got["oc_target"].tolist() == [255] and got["oc_deltas"].tolist() == [[0, 0, 0, 0]]
    assert got["oc_event_row"].tolist() == [15]
    assert got["ev_type"].tolist()[15] == 13
    assert got["ev_type"].tolist().count(8) + got["ev_type"].tolist().count(6) + got["ev_type"].tolist().count(7) == 4

    evs = _start(honba=1, kyotaku=2) + [
        {"type": "tsumo", "actor": 0, "pai": "9s"},
        {"type": "ryukyoku", "reason": "kyushukyuhai", "actor": 0, "deltas": [0, 0, 0, 0]},
    ] + _end()
    got = _check(evs)
    assert got["oc_kind"].tolist() == [1] and got["oc_event_row"].tolist() == [3]
    assert got["ky_honba"].tolist() == [1] and got["ky_kyotaku"].tolist() == [2]


def test_riichi_then_ron_without_acceptance():
    evs = _start() + [
        {"type": "tsumo", "actor": 0, "pai": "9s"},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "9s", "tsumogiri": True},
        {"type": "hora", "actor": 1, "target": 0, "deltas": [-8000, 8000, 0, 0], "ura_markers": ["4s"]},
    ] + _end()
    got = _check(evs)
    assert got["ev_type"].tolist()[2:6] == [2, 10, 3, 12]
    assert 11 not in got["ev_type"].tolist()  # no reach_accepted
    assert got["ev_actor"][3] == 0 and got["ev_flags"][4] == 1
    assert got["oc_actor"].tolist() == [1] and got["oc_target"].tolist() == [0]
    assert got["oc_ura_markers"].tolist() == [[21, 255, 255, 255, 255]]
    # perspective view of the same game keeps outcome rows and masks only hidden info
    p = X.encode_events(evs, perspective=2)
    assert p["ev_pai"][2] == 255 and np.array_equal(p["oc_deltas"], got["oc_deltas"])
