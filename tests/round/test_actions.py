# SPDX-License-Identifier: Apache-2.0
"""roboichi.model.actions: legality, targets, head outputs -> environment action."""
import itertools

import numpy as np
import pytest

from riichienv_ext import KINDS
from roboichi.model import actions as A
from roboichi.model.actions import HEADS, derive_head_targets

K = KINDS


def mask_of(*bits):
    return sum(1 << b for b in bits)


def test_layout_constants():
    assert A.TYPE_OF.tolist() == [*range(34), 4, 13, 22]
    assert [A.RED_OF_TYPE[t] for t in A.RED_TYPE] == [34, 35, 36]
    assert A.FLAT_OF_RESPONSE == (45, 38, 39, 40, 41, 42, 43)
    assert A.TURN_OF_FLAT[:37].tolist() == [0] * 37
    assert [A.TURN_OF_FLAT[f] for f in (37, 43, 42, 44)] == [1, 2, 3, 4]
    assert [A.RESPONSE_OF_FLAT[f] for f in A.FLAT_OF_RESPONSE] == list(range(7))
    assert HEADS == ("turn_action", "discard", "response", "kan_select", "discard_copy", "call_red")


def test_head_legal_groups():
    draw = mask_of(0, 5, 34, 37, 42)              # discard 1m / 6m, red 5m, riichi, kan
    only = mask_of(3, 9, 12)                       # discards only
    resp = mask_of(38, 41, 43, 45)                 # chi low, pon, ron, pass
    kan = mask_of(2, 17)                           # kan-select rows carry tile-type bits
    leg = A.head_legal(np.array([draw, only, resp, kan], np.uint64), np.array([0, 0, 0, 1], bool))
    assert leg["is_turn"].tolist() == [True, True, False, False]
    assert leg["is_resp"].tolist() == [False, False, True, False]
    assert leg["is_kan"].tolist() == [False, False, False, True]
    assert leg["turn"].tolist() == [0b01011, 0b00001, 0, 0]
    assert leg["turn_applies"].tolist() == [True, False, False, False]
    assert leg["disc"][0] == mask_of(0, 5, 4)      # the red 5m legal bit counts for type 4
    assert leg["disc"][1] == only and leg["disc"][2] == 0
    assert leg["resp"][2] == mask_of(0, 1, 4, 6)
    assert leg["resp"][0] == 0 and leg["kan"][3] == kan and leg["kan"][0] == 0
    tsumo_kyuushu = A.head_legal(np.array([mask_of(1, 43, 44)]), np.array([False]))
    assert tsumo_kyuushu["turn"][0] == 0b10101 and tsumo_kyuushu["turn_applies"][0]
    daimin = A.head_legal(np.array([mask_of(42, 45)]), np.array([False]))
    assert daimin["resp"][0] == mask_of(0, 5)


def _hand(**kw):
    h = np.zeros(37, np.int64)
    for k, v in kw.items():
        h[{"m5": 4, "p5": 13, "s5": 22, "r5m": 34, "r5p": 35, "r5s": 36, "m3": 2, "m4": 3, "m6": 5, "m7": 6,
           "p6": 14, "p4": 12}[k]] = v
    return h


def test_copy_red_and_tsumogiri_legality_exhaustive():
    for suit, (ty, rd) in enumerate(zip(A.RED_TYPE, (34, 35, 36))):
        for red, norm in itertools.product((0, 1), (0, 1, 2, 3, 4)):
            h = np.zeros((1, 37), np.int64)
            h[0, ty], h[0, rd] = red + norm, red
            for legal_type in (0, 1):
                got = A.copy_red_legal(h, np.array([legal_type << ty]))[0, suit]
                assert got == (red == 1 and norm >= 1 and legal_type == 1), (suit, red, norm, legal_type)
            # tsumogiri: drawn normal 5 needs two normal copies, drawn red 5 can never be duplicated
            assert A.tsumogiri_legal(h, np.array([ty]))[0] == (norm >= 2)
            assert A.tsumogiri_legal(h, np.array([rd]))[0] == (red >= 2)
            assert not A.tsumogiri_legal(h, np.array([-1]))[0]
    h = _hand(m3=2)[None]
    assert A.tsumogiri_legal(h, np.array([2]))[0] and not A.tsumogiri_legal(h, np.array([3]))[0]


def _brute_call_red_legal(hand, claimed, variant):
    """Enumerate every way to take the needed tiles out of the hand; legal iff both red-5 and no-red-5 exist."""
    ct = int(A.TYPE_OF[claimed])
    need = {0: [ct + 1, ct + 2], 1: [ct - 1, ct + 1], 2: [ct - 2, ct - 1], 3: [ct, ct]}[variant]
    copies = []  # per needed slot: the exact-tile options
    pool = hand.copy()
    for t in need:
        red = A.RED_OF_TYPE[t] if 0 <= t < 34 else -1
        opts = []
        if red >= 0 and pool[red] > 0:
            opts.append(red)
        if pool[t] - (pool[red] if red >= 0 else 0) > 0:
            opts.append(t)
        copies.append(opts)
    outcomes = set()
    for combo in itertools.product(*copies):
        pool2 = hand.copy()
        ok = True
        for t in combo:
            ty = int(A.TYPE_OF[t])
            if pool2[ty] <= 0 or (t >= 34 and pool2[t] <= 0):
                ok = False
                break
            pool2[ty] -= 1
            if t >= 34:
                pool2[t] -= 1
            else:  # a normal tile must not be one that only exists as the red copy
                red = A.RED_OF_TYPE[ty]
                if red >= 0 and pool2[ty] < pool2[red]:
                    ok = False
                    break
        if ok:
            outcomes.add(any(t >= 34 for t in combo))
    return outcomes == {False, True}


def test_call_red_legal_matches_enumeration():
    cases = 0
    for suit, (ty, rd) in enumerate(zip(A.RED_TYPE, (34, 35, 36))):
        for red, norm in itertools.product((0, 1, 2), (0, 1, 2, 3, 4)):
            if red + norm > 4:
                continue
            for claimed in (ty, rd, ty - 1, ty + 1, ty - 2, ty + 2):  # the discard itself may be the red 5
                if claimed in (rd, ty) and False:
                    continue
                for variant in range(4):
                    h = np.zeros(37, np.int64)
                    h[ty], h[rd] = red + norm, red
                    # the needed neighbours are in the hand so the enumeration has something to take
                    for n in (ty - 2, ty - 1, ty + 1, ty + 2):
                        if n // 9 == ty // 9:
                            h[n] += 1
                    got = bool(A.call_red_legal(h[None], np.array([claimed]), np.array([variant]))[0])
                    ct = int(A.TYPE_OF[claimed])
                    need = {0: [ct + 1, ct + 2], 1: [ct - 1, ct + 1], 2: [ct - 2, ct - 1], 3: [ct, ct]}[variant]
                    if any(n // 9 != ty // 9 or not 0 <= n < 34 for n in need) or ct // 9 != ty // 9:
                        continue  # not a chi of that suit
                    cases += 1
                    want = _brute_call_red_legal(h, claimed, variant)
                    assert got == want, (suit, red, norm, claimed, variant)
    assert cases > 200


def test_call_red_never_in_honors_or_without_five():
    h = np.zeros((1, 37), np.int64)
    h[0, 27] = 3
    assert not A.call_red_legal(h, np.array([27]), np.array([3]))[0]
    h = _hand(m3=1, m4=1)[None]
    assert not A.call_red_legal(h, np.array([4]), np.array([0]))[0]


def test_head_to_flat_conversions():
    assert [A.turn_flat(i, 7) for i in range(5)] == [7, 37, 43, 42, 44]
    assert A.turn_flat(0, 4, red=True) == 34 and A.turn_flat(0, 22, red=True) == 36 and A.turn_flat(0, 5, red=True) == 5
    assert A.turn_flat(0, 13, red=False) == 13
    with pytest.raises(ValueError):
        A.turn_flat(0)
    assert [A.response_flat(i) for i in range(7)] == [45, 38, 39, 40, 41, 42, 43]


def test_choose_discard_respects_copies():
    logits = np.zeros(34)
    logits[4] = 5.0
    legal = np.ones(34, bool)
    both = _hand(m5=2, r5m=1)  # 5m: red + a normal
    assert A.choose_discard(logits, [1, 0, 0], 0, legal, both, -1) == (34, False)
    assert A.choose_discard(logits, [-1, 0, 0], 0, legal, both, -1) == (4, False)
    only_red = _hand(m5=1, r5m=1)
    assert A.choose_discard(logits, [-1, 0, 0], 0, legal, only_red, -1)[0] == 34  # the only copy is the red one
    only_norm = _hand(m5=2)
    assert A.choose_discard(logits, [9, 0, 0], 0, legal, only_norm, -1)[0] == 4
    # tsumogiri only when the exact drawn tile has a twin in the hand
    assert A.choose_discard(logits, [-1, 0, 0], 3.0, legal, only_norm, 4) == (4, True)
    assert A.choose_discard(logits, [-1, 0, 0], 3.0, legal, _hand(m5=1), 4) == (4, False)
    assert A.choose_discard(logits, [-1, 0, 0], -3.0, legal, only_norm, 4) == (4, False)
    legal2 = legal.copy()
    legal2[4] = False
    assert A.choose_discard(logits, [1, 0, 0], 0, legal2, both, -1)[0] != 34


# ---------------------------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def games(sample_index):
    from pathlib import Path
    from bot.shard_dataset import Shard
    from riichienv_ext import tokenize_game
    from roboichi.data.index import load_index
    index = load_index(sample_index)
    root, out = Path(str(index["shards_dir"])), []
    for sid, name in enumerate(index["shards"]):
        shard = Shard(root / name)
        rows = np.flatnonzero(index["keep"] & (index["shard"] == sid) & (index["split"] == 0))[:3]
        for r in rows:
            game = shard.game(int(index["local"][r]))
            for seat in range(4):
                out.append(tokenize_game(game, seat=seat, format="round", aux=True, suit_perm="random",
                                         dragon_rot="random", seed=1000 * sid + 10 * int(r) + seat))
        shard.close()
    return out


def test_targets_reconstruct_the_flat_action_and_are_legal(games):
    n = n_copy = n_call = n_tsumo = 0
    for o in games:
        t = derive_head_targets(o)
        kind, hand = o["kind"], o["hand"].astype(int)
        src = A.hand_source(kind)
        D = len(o["dec_pos"])
        for i in range(D):
            pos, flat = int(o["dec_pos"][i]), int(o["dec_target"][i])
            ks = bool(o["dec_kan_select"][i])
            h = hand[src[pos]]
            groups = [t["dec_turn_t"][i] >= 0 or t["dec_disc_t"][i] >= 0, t["dec_resp_t"][i] >= 0, ks]
            assert sum(map(bool, groups)) == 1, (i, groups)
            if ks:
                assert (int(o["dec_mask"][i]) >> flat) & 1 and t["dec_turn_t"][i] == t["dec_disc_t"][i] == t["dec_resp_t"][i] == -1
                continue
            if t["dec_resp_t"][i] >= 0:
                assert A.response_flat(t["dec_resp_t"][i]) == flat
                assert (int(t["dec_resp_m"][i]) >> int(t["dec_resp_t"][i])) & 1
                if 38 <= flat <= 41:  # call_red label vs the called meld
                    nxt = pos + 1
                    used = bool(((o["meld"][nxt] >= 34) & (o["meld"][nxt] <= 36)).any())
                    if t["dec_call_i"][i] >= 0:
                        n_call += 1
                        assert t["dec_call_i"][i] == flat - 38 and bool(t["dec_call_t"][i]) == used
                    else:
                        assert not (used and A.call_red_legal(h[None], np.array([o["tile"][nxt]]), np.array([flat - 38]))[0])
                continue
            # our turn
            if t["dec_turn_t"][i] >= 0:
                assert (int(t["dec_turn_m"][i]) >> int(t["dec_turn_t"][i])) & 1
            elif t["dec_disc_t"][i] < 0:
                raise AssertionError("turn row without target")
            if t["dec_turn_t"][i] > 0:
                assert A.turn_flat(t["dec_turn_t"][i]) == flat and t["dec_disc_t"][i] == -1
                continue
            ty = int(t["dec_disc_t"][i])
            assert (int(t["dec_disc_m"][i]) >> ty) & 1
            red_k = A.RED_TYPE.index(ty) if ty in A.RED_TYPE else None
            if red_k is not None and (t["dec_copy_a"][i] >> red_k) & 1:
                n_copy += 1
                exact = A.discard_flat(ty, bool((t["dec_copy_t"][i] >> red_k) & 1))
            elif red_k is not None and h[34 + red_k] > 0 and h[ty] - h[34 + red_k] == 0:
                exact = 34 + red_k  # only the red copy exists
            else:
                exact = ty
            assert exact == flat, (flat, exact, h[[ty, 34 + red_k] if red_k is not None else [ty]])
            nxt = pos + 1
            assert kind[nxt] == K["ACT_DISCARD"]
            if (t["dec_copy_a"][i] >> 3) & 1:
                n_tsumo += 1
                assert bool((t["dec_copy_t"][i] >> 3) & 1) == bool(o["flags"][nxt] & 1)
            # never offered for a tile that has no twin / is not the drawn one
            if o["flags"][nxt] & 1 and not (t["dec_copy_a"][i] >> 3) & 1:
                d = A.drawn_tile(kind, o["tile"], np.array([pos]))[0]
                assert d == flat and A.exact_count(h[None], np.array([d]))[0] == 1
        # weights: a head never outweighs the flat decision; forced decisions are weight 0 everywhere
        hw, w = t["dec_hw"], o["dec_weight"].astype(np.float32)
        assert hw.shape == (D, 6) and (hw <= w[:, None] + 1e-6).all() and (hw[w == 0] == 0).all()
        n += D
    assert n > 1000 and n_copy > 0 and n_tsumo > 100
    print('decisions', n, 'red-copy', n_copy, 'tsumogiri', n_tsumo, 'call_red', n_call)


def test_forced_heads_get_weight_zero(games):
    seen = set()
    for o in games:
        t = derive_head_targets(o)
        hw, w = t["dec_hw"], o["dec_weight"]
        leg = A.head_legal(o["dec_mask"], o["dec_kan_select"])
        n_types = A.popcount(leg["disc"], 34)
        # discard head: weight 0 exactly when the label type is the only legal one (or the decision is flat-forced)
        disc = t["dec_disc_t"] >= 0
        assert ((hw[:, 1] == 0) == ~(disc & (n_types >= 2) & (w > 0))).all()
        seen.add(bool(((hw[:, 1] == 0) & disc & (w > 0)).any()))
        resp = t["dec_resp_t"] >= 0
        assert (hw[resp & (A.popcount(leg["resp"], 7) < 2)][:, 2] == 0).all()
        # the turn head only exists where something besides a discard is legal
        assert ((hw[:, 0] > 0) <= leg["turn_applies"]).all()
        assert ((t["dec_turn_t"] >= 0) == leg["turn_applies"]).all()
    assert True in seen  # a red/normal 5 decision with one legal type but a copy choice occurs in the sample


def test_hand_source_skips_seat_and_riichi_accepted(games):
    for o in games:
        kind = o["kind"]
        src = A.hand_source(kind)
        for pos in o["dec_pos"].astype(int):
            if kind[pos] in (K["SEAT"], K["RIICHI_ACCEPTED"]):
                assert kind[src[pos]] not in (K["SEAT"], K["RIICHI_ACCEPTED"]) and src[pos] < pos
    kind = np.array([K["DORA"], K["RIICHI_ACCEPTED"], K["SEAT"], K["SEAT"], K["OPP_TURN"]])
    assert A.hand_source(kind).tolist() == [0, 0, 0, 0, 4]
