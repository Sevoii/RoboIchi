# SPDX-License-Identifier: Apache-2.0
from collections import Counter

import pytest

pytest.importorskip("riichienv_ext")

from roboichi.arena.gameplay_stats import game_counts, summarize


def test_double_ron_counts_one_dealt_in_hand_and_both_losses():
    hand = ["1m"] * 13
    events = [
        {"type": "start_kyoku", "tehais": [hand] * 4},
        {"type": "reach_accepted", "actor": 1},
        {"type": "hora", "actor": 1, "target": 0, "deltas": [-5200, 5200, 0, 0]},
        {"type": "hora", "actor": 2, "target": 0, "deltas": [-3900, 0, 3900, 0]},
        {"type": "end_kyoku"},
    ]
    counts = game_counts(events)
    assert counts[0] == Counter(hands=1, deal_in_hands=1, deal_in_points=9100)
    assert counts[1]["riichi_hands"] == 1
    assert summarize(counts[2])["average_win_points"] == 3900
    assert summarize(counts[2])["tsumo_share_of_wins"] == 0


def test_exhaustive_draw_tenpai_is_separate_from_abortive_draw():
    ready = "1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s E".split()
    not_ready = "1m 3m 5m 7m 9m 1p 4p 7p 9p 2s 5s E C".split()
    start = {"type": "start_kyoku", "tehais": [ready] + [not_ready] * 3}
    end = {"type": "end_kyoku"}
    counts = game_counts([
        start, {"type": "ryukyoku", "reason": "exhaustive_draw", "deltas": [3000, -1000, -1000, -1000]}, end,
        start, {"type": "ryukyoku", "reason": "sufuurenta", "deltas": [0] * 4}, end,
    ])
    assert summarize(counts[0])["exhaustive_draw_rate"] == 0.5
    assert summarize(counts[0])["tenpai_at_exhaustive_draw_rate"] == 1.0
    assert summarize(counts[1])["tenpai_at_exhaustive_draw_rate"] == 0.0

