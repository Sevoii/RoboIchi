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
