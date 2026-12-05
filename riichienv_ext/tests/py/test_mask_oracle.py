# SPDX-License-Identifier: Apache-2.0
"""Mask oracle: replay human Houou games (shards produced by libriichi) through RiichiEnv in event mode and compare
the codec's legal mask with the shard's `dec_mask` at every decision row; `dec_action` must be legal.

Result categories (see `classify`): every shard decision row is matched exactly (mismatch count must be 0);
decisions RiichiEnv offers that the shard has no row for fall into two documented, benign categories:

* ``persist``: RiichiEnv keeps a claim decision open across ``reach_accepted`` / ``dora`` events (the shard
  records it once, right after the discard / kan).
* ``preempted_call`` / ``preempted_by_ron``: a seat is offered a lower-priority call (chi/pon, no ron) on a
  discard that a seat with a higher-priority claim (ron > pon/daiminkan > chi) takes; the shard has no label for
  that seat (labels come from the actual game record, where a preempted seat's answer is unobservable) and so no
  row.
* ``ron_capable_not_taken``: RiichiEnv offers a ron to a seat that did not take it while another seat won on the
  same discard (no row in the shard; extremely rare, possibly a furiten/yaku difference).
"""
import collections
import os

import numpy as np
import pytest

import riichienv_ext as X
from helpers import BIG_SHARD, FIXTURE_SHARD, bits

from bot.preprocess import decode_game  # noqa: E402
from bot.shard_dataset import Shard  # noqa: E402
from riichienv import RiichiEnv  # noqa: E402



def next_claim_event(events, i):
    """Type of the first event after row i that is not a bookkeeping event (reach_accepted / dora)."""
    for e in events[i + 1:]:
        if e["type"] not in ("reach_accepted", "dora"):
            return e["type"]
    return None


def replay_game(sh, g, stat, examples):
    events = decode_game(sh, g)
    d0, d1 = int(sh["g_dec_off"][g]), int(sh["g_dec_off"][g + 1])
    e0 = int(sh["g_ev_off"][g])
    dp = sh["dec_player"][d0:d1]
    der = sh["dec_event_row"][d0:d1].astype(np.int64) - e0
    dm = sh["dec_mask"][d0:d1]
    dks = sh["dec_kan_select"][d0:d1]
    da = sh["dec_action"][d0:d1]
    theirs = {(int(der[k]), int(dp[k]), bool(dks[k])): (int(dm[k]), int(da[k])) for k in range(d1 - d0)}
    ours_rows = set()
    prev = {}
    env = RiichiEnv(game_mode="4p-red-half")
    for i, e in enumerate(events):
        env.apply_event(e)
        for s in range(4):
            la = env.get_observation(s).legal_actions()
            if not la:
                prev.pop(s, None)
                continue
            om, km = X.legal_mask(la), X.kan_select_mask(la)
            t = theirs.get((i, s, False))
            if t is None:
                if e["type"] in ("reach_accepted", "dora") and prev.get(s) == om:
                    stat["extra:persist"] += 1
                else:
                    nxt = next_claim_event(events, i)
                    if e["type"] in ("dahai", "reach_accepted", "dora") and nxt in ("pon", "daiminkan", "kakan")                             and not om >> 43 & 1:
                        stat["extra:preempted_call"] += 1
                    elif e["type"] in ("dahai", "reach_accepted", "dora") and nxt == "hora" and not om >> 43 & 1:
                        stat["extra:preempted_by_ron"] += 1
                    elif nxt == "hora" and om >> 43 & 1:
                        # ron-capable per RiichiEnv, did not ron while another seat did (no label in the shard)
                        stat["extra:ron_capable_not_taken"] += 1
                    else:
                        stat["extra:UNEXPLAINED"] += 1
                        examples.append(("extra", g, i, s, bits(om), nxt))
                prev[s] = om
                continue
            prev[s] = om
            ours_rows.add((i, s, False))
            stat["rows"] += 1
            tm, ta = t
            if om == tm:
                stat["equal"] += 1
            else:
                stat["MISMATCH"] += 1
                examples.append(("mask", g, i, s, bits(om), bits(tm)))
            # the labelled action must be legal (resolvable to a RiichiEnv action)
            if ta == 42:
                ks = theirs.get((i, s, True))
                assert ks is not None, "kan decision without kan-select row"
                ours_rows.add((i, s, True))
                stat["kan_select_rows"] += 1
                if km == ks[0]:
                    stat["kan_select_equal"] += 1
                else:
                    stat["MISMATCH_KAN_SELECT"] += 1
                    examples.append(("kansel", g, i, s, bits(km), bits(ks[0])))
                ok = X.resolve_action(la, 42, ks[1]) is not None
            else:
                ok = X.resolve_action(la, ta) is not None and bool(om >> ta & 1)
            if ok:
                stat["label_legal"] += 1
            else:
                stat["LABEL_ILLEGAL"] += 1
                examples.append(("label", g, i, s, ta, bits(om)))
    missing = set(theirs) - ours_rows
    # kan-select rows are accounted through their main row
    missing = {m for m in missing if not m[2]}
    stat["MISSING_FROM_RIICHIENV"] += len(missing)
    examples.extend(("missing", g) + m for m in sorted(missing)[:3])


def run_oracle(path, n_games):
    sh = Shard(path)
    stat = collections.Counter()
    examples = []
    for g in range(min(n_games, sh.n_games)):
        replay_game(sh, g, stat, examples)
    return stat, examples


def check(stat, examples):
    print(dict(stat))
    assert stat["rows"] > 1000
    bad = {k: v for k, v in stat.items() if k.isupper() or "UNEXPLAINED" in k or "MISMATCH" in k or "ILLEGAL" in k or "MISSING" in k}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, (bad, examples[:10])
    assert stat["equal"] == stat["rows"] and stat["label_legal"] == stat["rows"]
    assert stat["kan_select_equal"] == stat["kan_select_rows"]


def test_mask_oracle_fixture_50_games():
    stat, examples = run_oracle(FIXTURE_SHARD, 50)
    check(stat, examples)


@pytest.mark.skipif(not os.path.exists(BIG_SHARD), reason="large shard not available")
def test_mask_oracle_200_games():
    stat, examples = run_oracle(BIG_SHARD, 200)
    check(stat, examples)
