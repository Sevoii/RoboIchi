# SPDX-License-Identifier: AGPL-3.0-or-later
"""Benchmark: 4 x MortalAgent through VecEnv.

    python -m roboichi.agents.bench_mortal --slots 64 256 --games 64 256 [--no-batch-encoder] [--amp fp16]
    python -m roboichi.agents.bench_mortal --amp-check          # fp16/bf16 vs fp32 argmax agreement
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

import riichienv_ext as X
from roboichi.agents.mortal_agent import MortalAgent
from roboichi.agents.runner import play


def run(slots, games, batch_size, amp, batch_encoder, skip_forced=True, seed0=10_000):
    ag = MortalAgent(batch_size=batch_size, amp=amp, use_batch_encoder=batch_encoder, skip_forced=skip_forced,
                     strict=True)
    env = X.VecEnv(slots, list(range(seed0, seed0 + games)))
    # warm up cuDNN / allocator on one tiny game
    play(X.VecEnv(1, [1]), MortalAgent(batch_size=batch_size, amp=amp, use_batch_encoder=batch_encoder))
    t0 = time.perf_counter()
    res = play(env, ag)
    wall = time.perf_counter() - t0
    s = ag.stats
    nd = s["decisions"]
    ne = max(s["encoded"], 1)
    row = dict(slots=slots, games=games, fwd_batch=batch_size, amp=amp or "fp32", enc="batch" if batch_encoder else "single",
               decisions=nd, encoded=s["encoded"], polls=res["polls"], wall=wall,
               dec_s=nd / wall, games_s=games / wall,
               t_update=s["t_update"], t_encode=s["t_encode"], t_model=s["t_model"],
               t_env=wall - s["t_total"], enc_ms=1e3 * s["t_encode"] / ne, model_ms=1e3 * s["t_model"] / ne,
               avg_batch=ne / max(s["forward_batches"], 1), disagree=s["mask_disagree"],
               subst={k: s[k] for k in ("mask_disagree", "lib_cannot_act", "no_intersection", "nonfinite_q", "lib_actable_not_asked", "agari_vetoed")})
    return row


def amp_check(games=16):
    class Probe(MortalAgent):
        agree = {"fp16": [0, 0], "bf16": [0, 0]}
        maxdiff = {"fp16": 0.0, "bf16": 0.0}

        def _forward(self, obs, mask):
            q32 = super()._forward(obs, mask)
            for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
                self.amp = name
                q = super()._forward(obs, mask)
                self.amp = None
                self.agree[name][0] += int((q.argmax(1) == q32.argmax(1)).sum())
                self.agree[name][1] += len(q)
                fin = np.isfinite(q32)
                self.maxdiff[name] = max(self.maxdiff[name], float(np.abs(q[fin] - q32[fin]).max()))
            return q32

    ag = Probe(skip_forced=True, batch_size=256)
    play(X.VecEnv(games, list(range(50, 50 + games))), ag)
    for k, (a, n) in Probe.agree.items():
        print(f"{k}: argmax agreement with fp32 {a}/{n} = {a / n:.5f}, max |dQ| {Probe.maxdiff[k]:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, nargs="+", default=[64, 256])
    ap.add_argument("--games", type=int, nargs="+", default=None, help="games per config (default = slots)")
    ap.add_argument("--fwd-batch", type=int, default=256)
    ap.add_argument("--amp", default=None, choices=[None, "fp16", "bf16"])
    ap.add_argument("--no-batch-encoder", action="store_true")
    ap.add_argument("--amp-check", action="store_true")
    a = ap.parse_args()
    if a.amp_check:
        amp_check()
        return
    games = a.games or a.slots
    hdr = ("slots games enc amp decisions wall_s dec/s games/s enc_ms/dec model_ms/dec avg_fwd_batch "
           "t_update t_encode t_model t_env")
    print(hdr)
    for sl, g in zip(a.slots, games):
        r = run(sl, g, a.fwd_batch, a.amp, not a.no_batch_encoder)
        print(f"{r['slots']} {r['games']} {r['enc']} {r['amp']} {r['decisions']} {r['wall']:.1f} {r['dec_s']:.0f} "
              f"{r['games_s']:.2f} {r['enc_ms']:.3f} {r['model_ms']:.3f} {r['avg_batch']:.0f} "
              f"{r['t_update']:.1f} {r['t_encode']:.1f} {r['t_model']:.1f} {r['t_env']:.1f}", flush=True)
        print("  substitution counters:", r["subst"], flush=True)


if __name__ == "__main__":
    main()
