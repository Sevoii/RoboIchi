# SPDX-License-Identifier: Apache-2.0
"""Measure CPU-side throughput through the pretraining DataLoader."""

import argparse
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import torch

from .index import DATA_ROOT, SPLITS
from .pretrain import PretrainDataset, make_loader


def benchmark(loader, batches, warmup):
    start = perf_counter()
    iterator = iter(loader)
    for _ in islice(iterator, warmup):
        pass
    ready = perf_counter()
    sequences = tokens = decisions = padded = measured = 0
    for batch in islice(iterator, batches):
        attention = batch["attention_mask"]
        sequences += attention.shape[0]
        tokens += int(torch.count_nonzero(attention))
        padded += attention.numel()
        decisions += batch["dec_pos"].numel()
        measured += 1
    elapsed = perf_counter() - ready
    if not measured:
        raise ValueError("No batches remained after warmup")
    return {
        "warmup_seconds": ready - start, "seconds": elapsed, "batches": measured,
        "sequences": sequences, "tokens": tokens, "decisions": decisions, "padded_tokens": padded,
        "sequences_per_second": sequences / elapsed, "tokens_per_second": tokens / elapsed,
        "decisions_per_second": decisions / elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-path", type=Path, default=DATA_ROOT / "index/games.npz")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batches", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--tokens-per-batch", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-aux", action="store_true")
    parser.add_argument("--no-pin-memory", action="store_true")
    args = parser.parse_args()
    if args.batches < 1 or args.warmup < 0:
        parser.error("batches must be positive and warmup must be nonnegative")
    torch.set_num_threads(1)
    dataset = PretrainDataset(args.index_path, args.split, seed=args.seed, aux=not args.no_aux)
    loader = make_loader(dataset, tokens_per_batch=args.tokens_per_batch, num_workers=args.workers,
                         pin_memory=not args.no_pin_memory)
    stats = benchmark(loader, args.batches, args.warmup)
    print(json.dumps({"workers": args.workers, "aux": not args.no_aux,
                      "pin_memory": not args.no_pin_memory, **stats}, indent=2))


if __name__ == "__main__":
    main()
