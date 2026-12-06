# SPDX-License-Identifier: Apache-2.0
"""Build tests/fixtures/golden_games.npz: a handful of real games (cut from the full shards) that exhibit the
tokenizer's special cases. Run once: `python make_golden.py` (needs the full shards, see helpers.SHARD_DIR)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from bot.shard_dataset import Shard  # noqa: E402

SHARD_DIR = Path(r"C:\Users\a\PycharmProjects\RoboIchi\data\shards")
GAMES = {
    # name: (shard, game index in shard)
    "g_basic": ("shard_00100001.npz", 0),        # riichi, chi, pon, ankan, riichi pass, riichi ron
    "g_a": ("shard_00100001.npz", 1),
    "g_kyuushu": ("shard_00100001.npz", 2),
    "g_west": ("shard_00100001.npz", 4),
    "g_kakan": ("shard_00100001.npz", 7),
    "g_daiminkan": ("shard_00100001.npz", 9),
    "g_suufon": ("shard_00100001.npz", 21),
    "g_double_ron": ("shard_00100001.npz", 41),
    "g_chankan": ("shard_00100001.npz", 183),
    "g_nagashi": ("shard_00100001.npz", 189),
    "g_suucha": ("shard_00100001.npz", 237),
    "g_sanchahou": ("shard_00100001.npz", 563),
    "g_suukaikan": ("shard_00120001.npz", 2540),
    "g_chankan_double": ("shard_01680001.npz", 5670),
}


def main():
    out = {}
    for name, (shard, g) in GAMES.items():
        game = Shard(SHARD_DIR / shard).game(g)
        for part in ("events", "kyoku", "outcome", "decisions"):
            for k, v in game[part].items():
                out[f"{name}/{part}/{k}"] = np.asarray(v)
        out[f"{name}/meta/final_scores"] = np.asarray(game["meta"]["final_scores"])
    dst = Path(__file__).resolve().parents[1] / "fixtures" / "golden_games.npz"
    np.savez_compressed(dst, **out)
    print("wrote", dst, dst.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
