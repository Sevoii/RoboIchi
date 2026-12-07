# SPDX-License-Identifier: Apache-2.0
"""Speed benchmark: cached real batches (no data waits) through Trainer.train_step; optional profiler / fixed-batch loss.

    python scripts/bench_speed.py --preset proxy --tpb 32768 --steps 8 [--profile] [--losses]
"""
import argparse
import json
import os
import pickle
import time
from itertools import islice
from pathlib import Path

import torch

from safetensors.torch import load_file, save_file
from roboichi.train.pretrain import Trainer, load_config

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "runs/bench_cache"


def flatten(batches):
    out = {}
    for i, b in enumerate(batches):
        stack = [(f"{i}", b)]
        while stack:
            pre, d = stack.pop()
            for k, v in d.items():
                if isinstance(v, dict):
                    stack.append((f"{pre}/{k}", v))
                else:
                    out[f"{pre}/{k}"] = v.contiguous()
    return out


def unflatten(flat):
    batches = {}
    for key, v in flat.items():
        i, *path = key.split("/")
        d = batches.setdefault(int(i), {})
        for k in path[:-1]:
            d = d.setdefault(k, {})
        d[path[-1]] = v
    return [batches[i] for i in sorted(batches)]


def get_batches(tpb, n, cfg):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"b_{tpb}_{n}.safetensors"
    if p.exists():
        try:
            return unflatten(load_file(p))
        except Exception as e:  # partial / corrupt cache: rebuild
            print("bench cache unreadable, rebuilding:", e)
    from roboichi.data.pretrain import PretrainDataset, make_loader
    d = cfg["data"]
    ds = PretrainDataset(REPO / "data/index/games.npz", "train", seat="random",
                         suit_perm="random", history_dropout=0.15, max_len=2048, seed=0)
    ld = make_loader(ds, tpb, 6, 64, 128, pin_memory=False)
    ld.generator = torch.Generator().manual_seed(0)
    bs = list(islice(iter(ld), n))
    tmp = p.with_name(f"{p.name}.tmp-{os.getpid()}")
    save_file(flatten(bs), tmp)
    os.replace(tmp, p)
    return bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="proxy")
    ap.add_argument("--tpb", type=int, default=32768)
    ap.add_argument("--tps", type=int, default=0, help="tokens per step (default 4 microbatches)")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--nbatch", type=int, default=24)
    ap.add_argument("--warmup", type=int, default=2, help="untimed steps (use more with compile)")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--losses", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    tps = a.tps or a.tpb * 4
    cfg = load_config(None, [f"model.preset={json.dumps(a.preset)}", f"train.tokens_per_step={tps}",
                             f"data.tokens_per_batch={a.tpb}", f"runs_dir={(REPO / 'runs').as_posix()}",
                             f"name=bench_{a.preset}", *a.set])
    batches = get_batches(a.tpb, a.nbatch, cfg)
    pin = [{k: v.pin_memory() for k, v in b.items()} for b in batches]
    tr = Trainer(cfg, Path(cfg["runs_dir"]) / "bench_tmp", train_factory=lambda e: iter(pin))
    tr.tb = None
    if a.losses:
        tr.model.eval()
        from roboichi.model.loss import pretrain_loss
        from roboichi.train.pretrain import to_device
        b = to_device(batches[0], tr.device)
        torch.manual_seed(1)
        with torch.no_grad(), tr._autocast():
            out = tr.fwd(b)
            _, terms, _ = pretrain_loss(out, b, tr.lcfg, tr.model.heads.hl)
        print("LOSSES", json.dumps({k: float(v) for k, v in terms.items()}))
        tr.model.train()
        # one train fwd+bwd grad checksum
        tr.model.zero_grad()
        with tr._autocast():
            out = tr.fwd(b)
            loss, terms, _ = pretrain_loss(out, b, tr.lcfg, tr.model.heads.hl)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(tr.model.parameters(), 1e9)
        print("TRAIN_LOSS", float(loss), "GRADNORM", float(gn))
        tr.model.zero_grad()
    for _ in range(a.warmup):  # warmup (compile happens here)
        tr.train_step()
    torch.cuda.reset_peak_memory_stats()
    times = []
    toks = 0
    t0 = time.time()
    for _ in range(a.steps):
        r = tr.train_step()
        times.append(r["step_s"]); toks += r["tokens"]
    wall = time.time() - t0
    print(f"RESULT preset={a.preset} tpb={a.tpb} tps={tps} tok/s={toks/wall:.0f} step_s={wall/a.steps:.3f} "
          f"peak_gb={torch.cuda.max_memory_allocated()/2**30:.2f} last_loss={r['loss/total']:.4f}")
    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
            tr.train_step()
        tbl = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=35, max_name_column_width=70)
        print(tbl)
        if a.out:
            Path(a.out).write_text(tbl)


if __name__ == "__main__":
    main()
