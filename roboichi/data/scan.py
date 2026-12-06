# SPDX-License-Identifier: Apache-2.0
"""Validate tokenizer coverage and measure the kept corpus."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bot.shard_dataset import Shard
from .index import DATA_ROOT, SPLITS, load_index, shards_root, split_counts, write_atomic, write_json

CLASSES = ("FORCED", "ALL_LAST", "CALL", "RIICHI", "PUSH_FOLD", "NEAR_TENPAI", "EXTRA")
HISTOGRAMS = ("player_game", "player_round", "omniscient_game", "omniscient_round",
              "all_views_per_game", "decision_classes", "decision_weights")


def scan_shard(task):
    from riichienv_ext import KINDS, tokenize_game

    path, locals_, ids, splits = task
    shard = Shard(path)
    counts = Counter()
    hist = {key: Counter() for key in HISTOGRAMS}
    errors = []
    round_start = KINDS["ROUND_START"]
    try:
        for local, db_id, split in zip(locals_, ids, splits, strict=True):
            game = shard.game(int(local))
            try:
                outputs = [tokenize_game(game, seat=seat, aux=True, max_len=1_000_000)
                           for seat in range(4)]
                outputs.append(tokenize_game(game, omniscient=True, max_len=1_000_000))
            except (ValueError, RuntimeError) as error:
                errors.append(dict(shard=path.name, local=int(local), db_id=int(db_id),
                                   log_id=game["meta"]["log_id"], message=str(error)))
                continue
            counts[f"split_{split}"] += 1
            total = 0
            for seat, out in enumerate(outputs):
                player = seat < 4
                view = "player" if player else "omniscient"
                kind = out["kind"]
                length = len(kind)
                total += length
                starts = np.flatnonzero(kind == round_start)
                hist[f"{view}_game"][length] += 1
                hist[f"{view}_round"].update(np.diff(starts, append=length - 1).tolist())
                if player:
                    if length > 2048:
                        counts["over_cap"] += 1
                        counts["dropped_rounds"] += min(
                            int(np.searchsorted(starts, 1 + length - 2048)), len(starts) - 1
                        )
                    hist["decision_classes"].update(out["dec_class"].tolist())
                    hist["decision_weights"].update(out["dec_weight"].astype(np.uint8).tolist())
            counts["tokens"] += total
            hist["all_views_per_game"][total] += 1
    finally:
        shard.close()
    return counts, hist, errors


def scan_index(index_path, workers=1, limit_shards=None):
    if workers < 1 or (limit_shards is not None and limit_shards < 1):
        raise ValueError("workers and limit_shards must be positive")
    start = perf_counter()
    index_path = Path(index_path)
    index = load_index(index_path)
    selected = index["keep"] & (index["shard"] < (limit_shards or len(index["shards"])))
    root = shards_root(index, index_path)
    tasks = []
    for shard_id, name in enumerate(index["shards"][:limit_shards]):
        rows = selected & (index["shard"] == shard_id)
        tasks.append((root / name, index["local"][rows], index["db_id"][rows], index["split"][rows]))
    counts = Counter()
    hist = {key: Counter() for key in HISTOGRAMS}

    def collect(results, stream):
        for completed, (tallies, distributions, errors) in enumerate(results, 1):
            counts.update(tallies)
            counts["errors"] += len(errors)
            for key, histogram in distributions.items():
                hist[key].update(histogram)
            for error in errors:
                stream.write((json.dumps(error) + "\n").encode())
            if completed % 10 == 0 or completed == len(tasks):
                print(f"{completed}/{len(tasks)} shards, {counts['errors']} errors, "
                      f"{perf_counter() - start:.1f}s", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        write_atomic(index_path.parent / "errors.jsonl",
                     lambda stream: collect(pool.map(scan_shard, tasks), stream))
    elapsed = perf_counter() - start
    sequences = hist["player_game"].total()
    games = hist["all_views_per_game"].total()
    classes = hist.pop("decision_classes")
    stats = {
        "shards": len(tasks), "workers": workers, "games_attempted": int(selected.sum()),
        "games_tokenized": games, "errors": counts["errors"],
        "games_per_split": split_counts(index["split"][selected]),
        "tokenized_games_per_split": {name: counts[f"split_{code}"] for name, code in SPLITS.items()},
        "tokens": counts["tokens"], "seconds": elapsed, "tokens_per_second": counts["tokens"] / elapsed,
        "mean_tokens_per_game_all_views": counts["tokens"] / max(games, 1),
        "player_sequences": sequences, "player_sequences_over_2048": counts["over_cap"],
        "fraction_player_sequences_over_2048": counts["over_cap"] / max(sequences, 1),
        "mean_player_rounds_dropped_at_2048": counts["dropped_rounds"] / max(sequences, 1),
        "decision_counts_by_class": {
            name: sum(n for bits, n in classes.items() if bits & (1 << bit))
            for bit, name in enumerate(CLASSES)
        },
        "decision_counts_by_weight": {w: hist["decision_weights"][w] for w in range(3)},
        "histograms": {name: dict(sorted(h.items())) for name, h in hist.items() if name != "decision_weights"},
    }
    write_json(index_path.parent / "scan_stats.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-path", type=Path, default=DATA_ROOT / "index/games.npz")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-shards", type=int)
    args = parser.parse_args()
    stats = scan_index(args.index_path, args.workers, args.limit_shards)
    print(json.dumps({k: v for k, v in stats.items() if k != "histograms"}, indent=2))


if __name__ == "__main__":
    main()
