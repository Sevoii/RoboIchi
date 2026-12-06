# SPDX-License-Identifier: Apache-2.0
"""CLI: python -m roboichi.arena --challenger random --baseline weak --mode 1v3 --seeds 0:2000 --slots 256 --threads 16"""
from __future__ import annotations

import argparse

from . import HOUOU_WEIGHTS, run_arena


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m roboichi.arena", description=__doc__)
    ap.add_argument("--challenger", required=True, help="agent name (random, weak, first) or module:factory")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--mode", choices=("1v3", "2v2"), default="1v3")
    ap.add_argument("--seeds", default="0:100", help="e.g. 0:2000 (end exclusive), 5, 1,2,3")
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--weights", default=",".join(str(int(w)) for w in HOUOU_WEIGHTS),
                    help="placement points for ranks 1-4, comma separated")
    ap.add_argument("--json", default=None, help="write the result as JSON to this path")
    ap.add_argument("--raw", action="store_true", help="include per-game ranks/scores in the JSON")
    ap.add_argument("--log-dir", default=None, help="write gz mjai logs (one per game) here")
    ap.add_argument("--progress", action="store_true")
    a = ap.parse_args(argv)
    w = [float(x) for x in a.weights.split(",")]
    res = run_arena(a.challenger, a.baseline, a.seeds, mode=a.mode, slots=a.slots, threads=a.threads, weights=w,
                    log_dir=a.log_dir, progress=a.progress)
    print(res.summary())
    if a.json:
        res.to_json(a.json, include_raw=a.raw)


if __name__ == "__main__":
    main()
