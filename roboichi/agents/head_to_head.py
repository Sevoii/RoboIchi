# SPDX-License-Identifier: AGPL-3.0-or-later
"""Head-to-head evaluation of our model against Mortal (or random / another checkpoint) in duplicate format.

    python -m roboichi.agents.head_to_head --ours runs/x --games 2000 --format 1v3 --device cuda --out report.json \
        [--opponent mortal|random|ours:<ckpt2>]

Each wall (game seed) is played once per seat rotation (``roboichi.arena.match``): ``1v3`` = ours at seat 0..3 against
three copies of the opponent (4 games per wall), ``2v2`` = alternating seats, then swapped (2 games per wall).
``--games`` is the total number of games and is rounded up to a whole number of walls. Writes ``<out>`` (JSON: arguments,
per-agent statistics with bootstrap CIs over walls, paired differences, throughput) and ``<out stem>.md`` (summary).

This module lives in the AGPL package because it imports ``MortalAgent``; the runner, ``ModelAgent`` and the statistics it
uses (``roboichi.arena``) are Apache-2.0 and do not import this package.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from roboichi.arena.stats import json_safe
from roboichi.arena import HOUOU_WEIGHTS, default_env_factory, format_markdown, make_seating, play_match
from roboichi.arena.match import PollRandomAgent
from roboichi.arena.model_agent import ModelAgent


def build_agents(args, shared_device=None):
    """{name: agent} for `args.ours` vs `args.opponent`."""
    dev = args.device or shared_device
    kw = dict(device=dev, batch_size=args.batch_size, amp=None if args.amp == "none" else args.amp,
              greedy=not args.sample, temperature=args.temperature if args.sample else None, max_len=args.max_len,
              compile=args.compile, kv_cache=getattr(args, "kv_cache", False))
    ours = ModelAgent(args.ours, seed=args.seed, name="ours", **kw)
    opp = args.opponent
    if opp == "mortal":
        from roboichi.agents.mortal_agent import MortalAgent
        MortalAgent.check_rule(None)
        agent = MortalAgent(weights_dir=None, device=dev, batch_size=args.mortal_batch_size,
                            amp=None if args.mortal_amp == "none" else args.mortal_amp, seed=args.seed)
        name = "mortal"
    elif opp == "random":
        agent, name = PollRandomAgent(args.seed + 1), "random"
    elif opp.startswith("ours:"):
        agent, name = ModelAgent(opp[len("ours:"):], seed=args.seed + 1, name="ours2", **kw), "ours2"
    else:
        raise SystemExit(f"--opponent must be mortal, random or ours:<ckpt>, got {opp!r}")
    return {"ours": ours, name: agent}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m roboichi.agents.head_to_head", description=__doc__.split("\n\n")[0])
    ap.add_argument("--ours", required=True, help="checkpoint: run dir, export dir or model.safetensors")
    ap.add_argument("--opponent", default="mortal", help="mortal | random | ours:<ckpt2>")
    ap.add_argument("--games", type=int, default=400, help="total games (rounded up to whole walls)")
    ap.add_argument("--format", choices=("1v3", "2v2"), default="1v3")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--out", default="report.json")
    ap.add_argument("--seed", type=int, default=0, help="first wall seed (walls are seed, seed+1, ...)")
    ap.add_argument("--slots", type=int, default=256, help="games running concurrently")
    ap.add_argument("--threads", type=int, default=None, help="VecEnv threads")
    ap.add_argument("--batch-size", type=int, default=64, help="our model: sequences per forward pass")
    ap.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16", help="our model autocast")
    ap.add_argument("--max-len", type=int, default=None, help="token cap (default: data.max_len of the checkpoint config)")
    ap.add_argument("--kv-cache", action="store_true", help="cache attention for dense checkpoints (eager only)")
    ap.add_argument("--compile", action="store_true", help="torch.compile our model")
    ap.add_argument("--sample", action="store_true", help="sample our policy instead of argmax")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--mortal-batch-size", type=int, default=256)
    ap.add_argument("--mortal-amp", choices=("fp16", "bf16", "none"), default="none")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--weights", default=",".join(str(int(w)) for w in HOUOU_WEIGHTS), help="placement points rank 1-4")
    ap.add_argument("--log-dir", type=Path, help="directory for compressed MJAI game logs")
    ap.add_argument("--raw", action="store_true", help="store per-game ranks/scores in the JSON")
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if args.log_dir is not None and (
        out.exists() or out.with_suffix(".md").exists() or any(args.log_dir.glob("game_*.mjai.gz"))
    ):
        ap.error("choose a new report path and log directory for an archived run")
    agents = build_agents(args)
    names = list(agents)
    rot = len(make_seating(args.format, names))
    n_walls = math.ceil(args.games / rot)
    weights = [float(x) for x in args.weights.split(",")]
    print(f"{names[0]} vs {names[1]}: {n_walls} walls x {rot} seatings = {n_walls * rot} games ({args.format})", flush=True)
    t0 = time.time()
    res = play_match(default_env_factory(threads=args.threads, log_dir=args.log_dir), agents, args.format, n_walls, seed=args.seed,
                     slots=args.slots, progress=args.progress)
    report = res.to_dict(include_raw=args.raw, weights=weights, n_boot=args.boot)
    report["args"] = vars(args)
    report["model_stats"] = {n: dict(a.stats) for n, a in agents.items() if hasattr(a, "stats")
                             and isinstance(getattr(a, "stats"), dict)}
    report = json_safe(json.loads(json.dumps(report, default=str)))  # NaN / inf -> null
    out.write_text(json.dumps(report, indent=1, allow_nan=False))
    md = format_markdown(report["stats"], f"{names[0]} vs {names[1]} ({args.format}, seed {args.seed})")
    md += (f"\n\n{res.n_games} games in {res.seconds:.0f}s ({report['games_per_s']:.2f} games/s, "
           f"{report['decisions_per_s']:.0f} decisions/s); seconds in agents: "
           f"{ {k: round(v) for k, v in res.agent_seconds.items()} }\n")
    out.with_suffix(".md").write_text(md)
    print(md)
    print(f"wrote {out} and {out.with_suffix('.md')} ({time.time() - t0:.0f}s)")
    return report


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
