# SPDX-License-Identifier: Apache-2.0
"""B1: codec round trip on random-policy RiichiEnv games (through the Python bindings)."""
from collections import Counter, defaultdict

import riichienv_ext as X
from helpers import AT_DISCARD, AT_ANKAN, AT_KAKAN, AT_DAIMINKAN, bits, play_game


def test_tile_conversions():
    assert [X.tile136_to_37(t) for t in (0, 16, 17, 52, 88, 135)] == [0, 34, 4, 35, 36, 33]
    for t in range(136):
        t37 = X.tile136_to_37(t)
        assert X.tile136_to_37(X.tile37_to_136(t37)) == t37
    assert X.tile37_to_136(255) is None


def test_random_policy_roundtrip():
    stats = Counter()
    n_games = 0
    seed = 100
    while stats["decisions"] < 2500 or n_games < 4:
        log, decisions = play_game(seed, greedy=(seed % 2 == 0), stats=stats)
        seed += 1
        n_games += 1
        for seat, la, mask, kmask, chosen in decisions:
            keys = X.legal_keys(la)
            assert mask != 0 and all(k is not None for k in keys)
            groups = defaultdict(list)
            for a, k in zip(la, keys):
                assert X.action_key(a) == k
                groups[k].append(a)
            # every legal action -> exactly one key; key -> a legal action with that same key
            for k, members in groups.items():
                back = X.resolve_action(la, k[0], k[1])
                assert back is not None and X.action_key(back) == k
                if len(members) == 1:
                    assert back is members[0]
            # bits of the mask are exactly the key indices; resolving an unset bit fails
            assert set(bits(mask)) == {k[0] for k in keys}
            for i in range(46):
                if i == 42:
                    assert X.resolve_action(la, 42) is None  # needs a kan tile
                elif not mask >> i & 1:
                    assert X.resolve_action(la, i) is None
            # kan-select stage
            kan_types = {k[1] for k in keys if k[0] == 42}
            assert set(bits(kmask)) == kan_types
            assert (mask >> 42 & 1) == (1 if kan_types else 0)
            assert kmask >> 34 == 0
            for t in range(34):
                assert (X.resolve_action(la, 42, t) is not None) == (t in kan_types)
            # red-five rule: chosen discard of a red five has idx 34-36 and vice versa
            for a, k in zip(la, keys):
                if int(a.action_type) == AT_DISCARD:
                    assert k[0] == X.tile136_to_37(a.tile)
    assert stats["decisions"] >= 2500
    # the policy must have exercised the interesting indices
    for idx in (0, 34, 37, 38, 41, 42, 43, 45):
        assert stats.get(idx, 0) > 0, (idx, dict(stats))


def test_red_five_preference_in_calls():
    """Chi / pon prefer the option that consumes the red five when both are legal."""
    from riichienv import Action, ActionType
    # pon of 5m (tile 17) with {16(red),18} vs {18,19}: prefer the red-consuming one
    la = [Action(ActionType.PON, 17, [18, 19], 1), Action(ActionType.PON, 17, [16, 18], 1),
          Action(ActionType.PASS, None, [], 1)]
    assert X.legal_mask(la) == (1 << 41) | (1 << 45)
    assert list(X.resolve_action(la, 41).consume_tiles) == [16, 18]
    # chi: call 4m(12) with 5m (red 16 or plain 17) + 6m(20) -> low
    la = [Action(ActionType.CHI, 12, [17, 20], 1), Action(ActionType.CHI, 12, [16, 20], 1)]
    assert X.legal_mask(la) == 1 << 38
    assert list(X.resolve_action(la, 38).consume_tiles) == [16, 20]


def _kan_cases():
    from riichienv import Action, ActionType
    # (action, expected kan tile type)
    return [
        # ankan of 5m including the red five (tiles 16..19), identified by its lowest tile
        (Action(ActionType.ANKAN, 16, [16, 17, 18, 19], 0), 4),
        # kakan adding the RED 5p (52) to a plain pon
        (Action(ActionType.KAKAN, 52, [53, 54, 55], 0), 13),
        # kakan adding a plain 5s to a pon that contains the red five
        (Action(ActionType.KAKAN, 91, [88, 89, 90], 0), 22),
        # daiminkan calling the red 5m, consuming three plain fives
        (Action(ActionType.DAIMINKAN, 16, [17, 18, 19], 1), 4),
        # daiminkan calling a plain 5p, consuming the red five
        (Action(ActionType.DAIMINKAN, 53, [52, 54, 55], 1), 13),
    ]


def test_red_five_kans():
    from riichienv import Action, ActionType
    for act, kan in _kan_cases():
        assert X.action_key(act) == (42, kan), act
        assert X.legal_mask([act]) == 1 << 42
        assert X.kan_select_mask([act]) == 1 << kan
        got = X.resolve_action([act], 42, kan)
        assert got is act or (got.tile, list(got.consume_tiles), int(got.action_type)) == \
            (act.tile, list(act.consume_tiles), int(act.action_type))
        assert X.resolve_action([act], 42, (kan + 1) % 34) is None
    # all together plus a discard of the red five: masks and the right concrete action per kan tile
    acts = [a for a, _ in _kan_cases()[:3]] + [Action(ActionType.DISCARD, 16, [], 0)]
    assert X.legal_mask(acts) == (1 << 42) | (1 << 34)
    assert X.kan_select_mask(acts) == (1 << 4) | (1 << 13) | (1 << 22)
    for (a, kan) in _kan_cases()[:3]:
        r = X.resolve_action(acts, 42, kan)
        assert (r.tile, list(r.consume_tiles)) == (a.tile, list(a.consume_tiles))
