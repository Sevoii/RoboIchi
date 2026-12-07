# SPDX-License-Identifier: Apache-2.0
"""Isolated MoEFFN fwd+bwd micro-benchmark: python scripts/bench_moe.py [--profile] [--compile] [--impls grouped,padded,looped]."""
import argparse
import ast
import time

import torch

from roboichi.model.config import preset
from roboichi.model.backbone import MoEFFN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="proxy")
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--set", action="append", default=[], help="ModelConfig overrides key=value (python literal)")
    ap.add_argument("--impls", default="grouped,padded")
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    def lit(v):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    kw = {k: lit(v) for k, v in (s.split("=", 1) for s in a.set)}
    cfg = preset(a.preset, **kw)
    dev = "cuda"
    torch.manual_seed(0)
    x0 = torch.randn(1, a.tokens, cfg.d_model, device=dev)
    for impl in a.impls.split(","):
        cfg.moe_impl = impl
        m = MoEFFN(cfg).to(dev)
        fn = torch.compile(m) if a.compile else m

        def step():
            m._cache = None
            x = x0.clone().requires_grad_()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, ids = x, None
                for _ in range(a.loops):  # fresh routing once, reused for the later loops
                    h, ids, _ = fn(h, ids)
            h.float().square().mean().backward()

        for _ in range(5):
            step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(a.iters):
            step()
        torch.cuda.synchronize()
        print(f"{impl}: {(time.time() - t0) / a.iters * 1e3:.2f} ms/iter (compile={a.compile})")
        if a.profile:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                step()
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=18, max_name_column_width=60))


if __name__ == "__main__":
    main()
