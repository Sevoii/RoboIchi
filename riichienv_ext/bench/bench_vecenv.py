# SPDX-License-Identifier: Apache-2.0
"""Random-policy throughput of VecEnv vs. thread count.

    python bench/bench_vecenv.py [--games 1000] [--n 256] [--threads 1 2 4 8 16]
"""
import argparse
import os
import time

import numpy as np

import riichienv_ext as X


def run(n, games, threads, seed0=1_000_000):
    env = X.VecEnv(n, list(range(seed0, seed0 + games)), threads=threads)
    t0 = time.perf_counter()
    decisions = polls = 0
    k = 0
    while True:
        p = env.poll()
        polls += 1
        if p["all_done"]:
            break
        decisions += int(p["n_decisions"])
        env.step(env.random_actions(k))
        k += 1
    dt = time.perf_counter() - t0
    return dt, decisions, polls


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    a = ap.parse_args()
    print(f"cpus={os.cpu_count()} n_slots={a.n} games={a.games}")
    print("threads  seconds  games/s  decisions/s  polls")
    for t in a.threads:
        dt, dec, polls = run(a.n, a.games, t)
        print(f"{t:7d} {dt:8.2f} {a.games / dt:8.1f} {dec / dt:11.0f} {polls:6d}")
