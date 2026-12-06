# SPDX-License-Identifier: Apache-2.0
"""The tokenizer's shanten / wait calculator against RiichiEnv's calculate_shanten and brute force."""
import random

import riichienv_ext as X
from helpers import calculate_shanten
from ref_tokenizer import shanten_ref, waits_ref


def counts_of(h136):
    c = [0] * 34
    for t in h136:
        c[t // 4] += 1
    return c


def random_hand(rng, n, biased):
    wall = list(range(136))
    rng.shuffle(wall)
    if biased:
        # few suits -> more tenpai / low-shanten hands
        suits = rng.sample(range(3), rng.choice([1, 2]))
        pool = [t for t in wall if t // 36 in suits or t // 4 >= 27 and rng.random() < 0.3]
        return pool[:n] if len(pool) >= n else wall[:n]
    return wall[:n]


def test_shanten_matches_riichienv():
    rng = random.Random(1)
    n_checked = 0
    for it in range(4000):
        n = rng.choice([13, 14])
        h = random_hand(rng, n, it % 2 == 0)
        c = counts_of(h)
        assert X.shanten_counts(c, 0) == calculate_shanten(h), (h, c)
        n_checked += 1
    assert n_checked == 4000


def test_shanten_matches_python_reference_with_melds():
    rng = random.Random(2)
    for it in range(250):
        nm = rng.choice([0, 1, 2, 3])
        n = rng.choice([13, 14]) - 3 * nm
        h = random_hand(rng, n, it % 2 == 0)
        c = counts_of(h)
        assert X.shanten_counts(c, nm) == shanten_ref(c, nm), (c, nm)


def test_waits_match_bruteforce():
    rng = random.Random(3)
    n_tenpai = 0
    for it in range(3000):
        nm = rng.choice([0, 0, 1, 2])
        h = random_hand(rng, 13 - 3 * nm, True)
        c = counts_of(h)
        w = X.waits_counts(c, nm)
        brute = 0
        for t in range(34):
            if c[t] >= 4:
                continue
            c2 = list(c)
            c2[t] += 1
            if X.shanten_counts(c2, nm) == -1:
                brute |= 1 << t
        assert w == brute, (c, nm, bin(w), bin(brute))
        if it % 20 == 0:
            assert w == waits_ref(c, nm)
        n_tenpai += w != 0
    assert n_tenpai > 50  # the generator really produces tenpai hands


def test_known_hands():
    def hand(s):
        c = [0] * 34
        d = []
        for ch in s:
            if ch.isdigit():
                d.append(int(ch))
            else:
                base = {"m": 0, "p": 9, "s": 18, "z": 27}[ch]
                for x in d:
                    c[base + x - 1] += 1
                d = []
        return c

    assert X.shanten_counts(hand("123m456p789s11222z")) == -1
    assert X.shanten_counts(hand("1122m3344p5566s7z")) == 0  # seven pairs
    assert X.waits_counts(hand("1122m3344p5566s7z")) == 1 << 33
    assert X.shanten_counts(hand("19m19p19s1234567z")) == 0  # kokushi 13 singles
    assert X.waits_counts(hand("19m19p19s1234567z")) == (1 << 0 | 1 << 8 | 1 << 9 | 1 << 17 | 1 << 18 | 1 << 26 | 0x7F << 27)
    assert X.waits_counts(hand("23m456p789s11122z")) == (1 << 0 | 1 << 3)  # ryanmen
