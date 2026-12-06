# SPDX-License-Identifier: Apache-2.0
"""Loader for tests/fixtures/golden_games.npz (see make_golden.py)."""
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "fixtures" / "golden_games.npz"
_cache = {}


def load(name: str) -> dict:
    """Game dict in the layout of `bot.shard_dataset.Shard.game` (game-local event rows)."""
    if not _cache:
        z = np.load(PATH)
        for key in z.files:
            n, part, k = key.split("/")
            _cache.setdefault(n, {}).setdefault(part, {})[k] = z[key]
    return _cache[name]


def names():
    load("g_basic")
    return list(_cache)
