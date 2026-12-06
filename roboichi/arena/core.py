# SPDX-License-Identifier: Apache-2.0
"""Duplicate-match arena on top of ``riichienv_ext.VecEnv``.

Modes
-----
* ``1v3``: agent 0 (challenger) vs three copies of agent 1 (baseline). Every seed is played 4 times, the challenger at
  seat 0, 1, 2, 3 in turn (variant v = challenger seat). The three baseline seats share one agent object.
* ``2v2``: agent 0 (A) and agent 1 (B) two seats each. Every seed is played twice: variant 0 has A at seats 0 and 2
  (B at 1, 3), variant 1 swaps the pairs (A at 1 and 3).

All variants of a seed use the same ``game_seed``; the VecEnv derives each round's wall from it
(``PerRound`` seeding), so the walls match as long as the games reach the same (round, honba). Different play changes
which rounds/honba occur and, until a stable draw wall exists (WP-F), calls shift later draws, so the duplicates are
only partially identical.
"""
from __future__ import annotations

import gzip
import os
import time
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from .agents import FAMILIES, Agent, AgentBatch, make_agent
from .stats import HOUOU_WEIGHTS, ArenaResult, compute_stats

MODES = ("1v3", "2v2")


def assignments(mode: str) -> List[List[int]]:
    """assignment[variant][seat] = agent index (0 = challenger / A, 1 = baseline / B)."""
    if mode == "1v3":
        return [[0 if s == v else 1 for s in range(4)] for v in range(4)]
    if mode == "2v2":
        return [[0, 1, 0, 1], [1, 0, 1, 0]]
    raise ValueError(f"mode must be one of {MODES}")


def parse_seeds(spec: Union[str, Sequence[int]]) -> List[int]:
    """'0:2000' (end exclusive), '5', '1,2,3', '0:10,100:110' or an iterable of ints. Must be unique."""
    if isinstance(spec, str):
        out: List[int] = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                a, b = part.split(":")
                out.extend(range(int(a), int(b)))
            else:
                out.append(int(part))
    else:
        out = [int(s) for s in spec]
    if len(set(out)) != len(out):
        raise ValueError("seeds must be unique")
    if any(s < 0 for s in out):
        raise ValueError("seeds must be non-negative")
    return out


class _Pending:
    """Perspective event chunks of one (slot, seat) not yet delivered to its agent."""

    __slots__ = ("chunks", "fresh")

    def __init__(self):
        self.chunks: list = []
        self.fresh = True


def run_arena(
    challenger,
    baseline,
    seeds: Union[str, Sequence[int]],
    mode: str = "1v3",
    slots: int = 256,
    threads: Optional[int] = None,
    weights: Sequence[float] = HOUOU_WEIGHTS,
    record_logs: bool = False,
    log_dir: Optional[str] = None,
    rule=None,
    keep_raw: bool = True,
    progress: bool = False,
) -> ArenaResult:
    """Play the duplicate sets and return an ``ArenaResult``.

    `challenger` / `baseline`: Agent instances, ``name`` from ``agents.AGENTS``, ``'module:factory'`` or a callable
    ``act(AgentBatch) -> int16[n]``. `slots` games run concurrently in one VecEnv. `record_logs` + `log_dir` write one
    gz mjai log per game, ``seed{seed:016x}_v{variant}.mjai.gz``. Results do not depend on `threads`; with stateless
    deterministic agents they do not depend on `slots` either.
    """
    import riichienv_ext as X

    agents: List[Agent] = [make_agent(challenger), make_agent(baseline)]
    if agents[0] is agents[1]:
        raise ValueError("challenger and baseline must be distinct agent objects")
    for a in agents:
        a.check_rule(rule)  # agents may reject rule configurations they cannot play
    names = [a.name for a in agents]
    if names[0] == names[1]:
        names = [f"{names[0]}(A)", f"{names[1]}(B)"] if mode == "2v2" else [f"{names[0]}(chal)", f"{names[1]}(base)"]
    assign = assignments(mode)
    V = len(assign)
    seed_list = parse_seeds(seeds)
    S = len(seed_list)
    if S == 0:
        raise ValueError("no seeds")
    if record_logs and log_dir is None:
        raise ValueError("record_logs needs log_dir")
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        record_logs = True

    # job j = seed_idx * V + variant; the VecEnv's game_id indexes this schedule
    n_jobs = S * V
    schedule = np.repeat(np.asarray(seed_list, dtype=np.uint64), V)
    owner = np.tile(np.asarray(assign, dtype=np.int8), (S, 1))  # [n_jobs, 4]
    ranks = np.zeros((S, V, 4), dtype=np.uint8)
    scores = np.zeros((S, V, 4), dtype=np.int32)
    finished = np.zeros(n_jobs, dtype=bool)
    needs = [bool(a.needs_events) for a in agents]

    n_slots = min(slots, n_jobs)
    env = X.VecEnv(n_slots, schedule, rule=rule, record_logs=record_logs, threads=threads)
    pend: Dict[tuple, _Pending] = {}
    n_decisions = 0
    t0 = time.perf_counter()
    last_report = t0

    while True:
        p = env.poll()
        gid = p["game_id"]
        # games finished in this poll
        for slot in np.flatnonzero(p["done"]):
            j = int(gid[slot])
            ranks[j // V, j % V] = p["final_ranks"][slot]
            scores[j // V, j % V] = p["final_scores"][slot]
            finished[j] = True
            for s in range(4):
                pend.pop((int(slot), s), None)
        if record_logs:
            for j, seed, gz in env.pop_finished_logs():
                with open(os.path.join(log_dir, f"seed{seed:016x}_v{j % V}.mjai.gz"), "wb") as f:
                    f.write(gz)
        if p["all_done"]:
            break

        # new games: forget old per-seat state
        for slot in np.flatnonzero(p["new_game"]):
            for s in range(4):
                pend[(int(slot), s)] = _Pending()

        # buffer perspective rows for the seats whose agent consumes events
        if any(needs):
            off = p["ev_offsets"]
            ky_off, oc_off = p["ky_offsets"], p["oc_offsets"]
            nz = np.flatnonzero((np.diff(off) > 0) | (np.diff(ky_off) > 0) | (np.diff(oc_off) > 0))
            for k in nz:
                slot, s = divmod(int(k), 4)
                j = int(gid[slot])
                if j < 0 or not needs[owner[j, s]]:
                    continue
                pd = pend.get((slot, s))
                if pd is not None:  # None: the slot's game finished in this poll
                    pd.chunks.append((p, int(k)))

        n = p["n_decisions"]
        actions = np.zeros(n, dtype=np.int16)
        if n:
            n_decisions += n
            dgame, dseat = p["game_idx"], p["seat"]
            own = owner[gid[dgame], dseat]
            for ai, agent in enumerate(agents):
                rows = np.flatnonzero(own == ai)
                if len(rows) == 0:
                    continue
                batch = _assemble(p, rows, dgame, dseat, pend, needs[ai])
                a = np.asarray(agent(batch))
                if a.shape != (len(rows),):
                    raise RuntimeError(f"agent {agent.name!r} returned shape {a.shape}, expected ({len(rows)},)")
                actions[rows] = a
        env.step(actions)
        if progress and time.perf_counter() - last_report > 5:
            last_report = time.perf_counter()
            print(f"  {int(finished.sum())}/{n_jobs} games, {time.perf_counter() - t0:.0f}s", flush=True)

    elapsed = time.perf_counter() - t0
    if not finished.all():
        raise RuntimeError(f"{int((~finished).sum())} of {n_jobs} games did not finish")
    agent_res, paired = compute_stats(ranks, scores, assign, names, weights)
    return ArenaResult(
        mode=mode, agent_names=names, n_seeds=S, n_games=n_jobs, n_decisions=n_decisions,
        weights=[float(w) for w in weights], agents=agent_res, paired=paired, elapsed_s=elapsed,
        threads=env.num_threads, slots=n_slots, seeds=seed_list, ranks=ranks if keep_raw else None,
        scores=scores if keep_raw else None, assignment=assign,
    )


def _assemble(p, rows, dgame, dseat, pend, with_events: bool) -> AgentBatch:
    n = len(rows)
    game_idx = dgame[rows]
    seat = dseat[rows]
    new_game = np.zeros(n, dtype=bool)
    arrays: Dict[str, np.ndarray] = {}
    chunks_per_row = []
    for i in range(n):
        pd = pend.get((int(game_idx[i]), int(seat[i])))
        if pd is None:  # can only happen for agents without events (never buffered): treat as stream start once
            pd = pend[(int(game_idx[i]), int(seat[i]))] = _Pending()
        new_game[i] = pd.fresh
        pd.fresh = False
        chunks_per_row.append(pd.chunks)
        pd.chunks = []
    for fam, keys in FAMILIES:
        offs = np.zeros(n + 1, dtype=np.int64)
        pieces = {k: [] for k in keys}
        if with_events:
            for i, chunks in enumerate(chunks_per_row):
                tot = 0
                for (pp, k) in chunks:
                    o = pp[f"{fam}_offsets"]
                    a, b = int(o[k]), int(o[k + 1])
                    if b > a:
                        tot += b - a
                        for key in keys:
                            pieces[key].append(pp[key][a:b])
                offs[i + 1] = offs[i] + tot
        arrays[f"{fam}_offsets"] = offs
        for key in keys:
            if pieces[key]:
                arrays[key] = np.concatenate(pieces[key])
            else:
                arrays[key] = p[key][:0]
    return AgentBatch(game_idx=game_idx, seat=seat, mask=p["mask"][rows], kan_select=p["kan_select"][rows],
                      new_game=new_game, arrays=arrays)
