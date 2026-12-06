# SPDX-License-Identifier: Apache-2.0
"""Build the pretraining index without reading event arrays."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"  # <repo>/data; pass explicit paths elsewhere
SPLITS = {"train": 0, "val": 1, "test": 2}
DTYPES = {
    "shard": np.uint16, "local": np.uint32, "db_id": np.uint32,
    "n_events": np.uint32, "n_decisions": np.uint32, "go_type": np.int32,
    "keep": np.bool_, "split": np.uint8,
}


def write_atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temp.replace(path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


def write_json(path, data):
    write_atomic(path, lambda f: f.write((json.dumps(data, indent=2) + "\n").encode()))


def load_index(path):
    with np.load(path, allow_pickle=False) as index:
        return dict(index)


def split_counts(split):
    return {key: int((split == code).sum()) for key, code in SPLITS.items()}


def build_index(shards_dir, index_dir):
    start = perf_counter()
    shards_dir, index_dir = Path(shards_dir).resolve(), Path(index_dir)
    shards = sorted(shards_dir.glob("shard_*.npz"))
    if not shards or len(shards) > 65536:
        raise ValueError(f"Invalid shard count: {len(shards)}")
    columns = {name: [] for name in DTYPES}
    reasons = dict(go_type=0, dan_zero=0, dan_missing=0, tokenizer_error=0)
    for shard_id, path in enumerate(shards):
        with np.load(path, allow_pickle=False) as shard:
            db_id = shard["g_db_id"]
            n = len(db_id)
            mod = np.fromiter(
                (int.from_bytes(hashlib.md5(log_id, usedforsecurity=False).digest(), "big") % 100
                 for log_id in shard["g_log_id"]),
                dtype=np.uint8, count=n,
            )
            if not np.array_equal(mod == 0, shard["g_is_val"]):
                raise ValueError(f"Validation split disagrees with g_is_val in {path}")
            go = shard["g_go_type"]
            dan = shard["g_dan"]
            excluded = {"go_type": np.isin(go, [171, 175]), "dan_zero": (dan == 0).any(axis=1),
                        "dan_missing": (dan == 255).any(axis=1)}
            for reason, mask in excluded.items():
                reasons[reason] += int(mask.sum())
            values = {
                "shard": np.full(n, shard_id, np.uint16), "local": np.arange(n, dtype=np.uint32),
                "db_id": db_id, "n_events": np.diff(shard["g_ev_off"]),
                "n_decisions": np.diff(shard["g_dec_off"]), "go_type": go,
                "keep": ~np.logical_or.reduce(list(excluded.values())),
                "split": np.select([mod == 0, mod == 1], [1, 2], default=0),
            }
            for name, dtype in DTYPES.items():
                value = values[name]
                if dtype == np.uint32 and (np.any(value < 0) or np.any(value > np.iinfo(dtype).max)):
                    raise ValueError(f"{name} exceeds uint32 in {path}")
                columns[name].append(value.astype(dtype, copy=False))
    index = {name: np.concatenate(parts) for name, parts in columns.items()}
    index.update(shards=np.array([p.name for p in shards]), shards_dir=np.array(str(shards_dir)))
    stats = {"parsed_games": len(index["keep"]), "shards": len(shards),
             "exclusion_reasons": reasons, "seconds": perf_counter() - start}
    save_index(index_dir, index, stats)
    return stats


def shards_root(index, index_path):
    """Shard directory for an index: the recorded path if it exists, else `<index dir>/../shards`.

    The index stores the absolute path it was built from (e.g. a Windows path); the fallback lets the same index
    work after copying `data/` elsewhere (WSL, a rented box)."""
    recorded = Path(str(index["shards_dir"]))
    if recorded.is_dir():
        return recorded
    fallback = Path(index_path).resolve().parent.parent / "shards"
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(f"shards not found at {recorded} or {fallback}")


def save_index(index_dir, index, stats):
    keep = index["keep"]
    stats.update(kept_games=int(keep.sum()), games_per_split=split_counts(index["split"][keep]))
    write_atomic(index_dir / "games.npz", lambda f: np.savez_compressed(f, **index))
    write_json(index_dir / "index_stats.json", stats)


def apply_errors(index_dir):
    index_dir = Path(index_dir)
    index = load_index(index_dir / "games.npz")
    stats = json.loads((index_dir / "index_stats.json").read_text(encoding="utf-8"))
    names = {name: i for i, name in enumerate(index["shards"])}
    offsets = np.searchsorted(index["shard"], np.arange(len(names) + 1))
    removed = 0
    with (index_dir / "errors.jsonl").open(encoding="utf-8") as errors:
        for line in errors:
            error = json.loads(line)
            shard_id, local = names[error["shard"]], error["local"]
            if not 0 <= local < offsets[shard_id + 1] - offsets[shard_id]:
                raise ValueError(f"Invalid local index in {error}")
            row = offsets[shard_id] + local
            if "db_id" in error and index["db_id"][row] != error["db_id"]:
                raise ValueError(f"Scan error does not match the indexed game: {error}")
            removed += int(index["keep"][row])
            index["keep"][row] = False
    stats["exclusion_reasons"]["tokenizer_error"] += removed
    save_index(index_dir, index, stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-dir", type=Path, default=DATA_ROOT / "shards")
    parser.add_argument("--index-dir", type=Path, default=DATA_ROOT / "index")
    parser.add_argument("--apply-errors", action="store_true")
    args = parser.parse_args()
    stats = apply_errors(args.index_dir) if args.apply_errors else build_index(args.shards_dir, args.index_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
