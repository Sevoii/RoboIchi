# SPDX-License-Identifier: Apache-2.0
"""Generic multi-agent duplicate match runner on ``riichienv_ext.VecEnv`` (raw ``poll()`` protocol).

Agents implement ``act(poll) -> int16[n_decisions]`` (``-1`` for rows they do not answer), expose a settable
``controlled`` attribute (``bool[n_games, 4]``: the (slot, seat) streams they own; the runner sets it before every call)
and optionally

* ``needs_omniscient = True``  -> the runner polls with ``omniscient=True``;
* ``commit(actions)``          -> called with the merged action array right before ``env.step`` (live tokenizers).

``roboichi.agents.MortalAgent`` and ``roboichi.arena.model_agent.ModelAgent`` follow this protocol; ``PollRandomAgent``
is a legal-uniform reference. (The older ``roboichi.arena.core.run_arena`` uses the perspective-only ``AgentBatch``
protocol instead; the two coexist.)

Duplicate format
----------------
A *wall* is one game seed. For every wall, every **seating** (a 4-tuple of agent names, index = seat) is played, so each
agent sits in each seat on the same walls. ``seating="1v3"`` (two agents, the first is the challenger): the challenger
at seat 0, 1, 2, 3 against three copies of the other (4 games per wall). ``"2v2"``: ``A B A B`` and ``B A B A`` (2 games
per wall; every agent sits at every seat in the pair, in 2 seats at a time). Custom seatings are lists of 4-tuples.

Walls: ``VecEnv`` seeds per round, the wall of a round being a pure function of ``(game_seed, round_wind, kyoku,
honba)``; all games of a wall share ``game_seed``, so they have identical deals (haipai, dora indicators, the whole
wall) for as long as they reach the same ``(wind, kyoku, honba)``. The dealer changes with who wins, so the games of a
wall start identical and diverge in the later rounds; draws within a round follow the same wall order but go to
different players once calls differ. Duplication therefore reduces, but does not remove, the luck of the deal; the
statistics treat the *wall* as the unit of independence (bootstrap over walls) so the remaining correlation is
accounted for. Games of different walls use seeds ``seed + i``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from . import stats as _stats

Seating = Union[str, Sequence[Sequence[str]]]


def make_seating(fmt: Seating, names: Sequence[str]) -> List[List[str]]:
    """Seatings of `fmt` ('1v3', '2v2' or an explicit list of 4-tuples of names). For '1v3' / '2v2' `names` are the two
    agents (challenger first)."""
    if not isinstance(fmt, str):
        out = [list(s) for s in fmt]
        if not out or any(len(s) != 4 or any(n not in names for n in s) for s in out):
            raise ValueError("seating needs 4-tuples of known agent names")
        return out
    if len(names) != 2:
        raise ValueError(f"format {fmt!r} needs exactly two agents, got {list(names)}")
    a, b = names
    if fmt == "1v3":
        return [[a if s == v else b for s in range(4)] for v in range(4)]
    if fmt == "2v2":
        return [[a, b, a, b], [b, a, b, a]]
    raise ValueError(f"unknown format {fmt!r} (1v3, 2v2 or a list of seatings)")


def default_env_factory(threads: Optional[int] = None, rule=None, **kw) -> Callable:
    """``env_factory(n_slots, seed_schedule) -> VecEnv`` with the given thread count / rule."""
    def make(n_slots, seeds):
        import riichienv_ext as X
        return X.VecEnv(n_slots, np.asarray(seeds, dtype=np.uint64), rule=rule, threads=threads, **kw)
    return make


class PollRandomAgent:
    """Uniform random legal action per controlled row (kan-select rows: uniform kannable tile)."""

    def __init__(self, seed: int = 0, controlled=None, name: str = "random"):
        self.rng = np.random.default_rng(seed)
        self.controlled = controlled
        self.name = name

    def act(self, poll) -> np.ndarray:
        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        if n == 0:
            return out
        ctrl = self.controlled(poll) if callable(self.controlled) else self.controlled
        sel = np.ones(n, bool) if ctrl is None else np.asarray(ctrl, bool)[poll["game_idx"], poll["seat"]]
        m = poll["mask"][sel].astype(np.uint64)
        bits = ((m[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
        out[sel] = (self.rng.random(bits.shape) * bits).argmax(1).astype(np.int16)
        return out


@dataclass
class MatchResult:
    names: List[str]
    seating: np.ndarray            # [R, 4] agent index per (rotation, seat)
    seeds: np.ndarray              # [G] wall seeds
    ranks: np.ndarray              # [G, R, 4] final rank (1-4) per seat
    scores: np.ndarray             # [G, R, 4] final score per seat
    n_decisions: int = 0
    n_polls: int = 0
    seconds: float = 0.0
    agent_seconds: Dict[str, float] = field(default_factory=dict)
    agent_decisions: Dict[str, int] = field(default_factory=dict)

    @property
    def n_games(self) -> int:
        return int(self.ranks.shape[0] * self.ranks.shape[1])

    def stats(self, weights=_stats.HOUOU_WEIGHTS, n_boot: int = 2000, seed: int = 0, ci: float = 0.95) -> dict:
        return _stats.match_stats(self.ranks, self.scores, self.seating, self.names, weights, n_boot, seed, ci)

    def to_dict(self, include_raw: bool = False, **stat_kw) -> dict:
        d = {"names": self.names, "seating": self.seating.tolist(), "n_walls": int(len(self.seeds)),
             "n_games": self.n_games, "n_decisions": self.n_decisions, "n_polls": self.n_polls,
             "seconds": self.seconds, "games_per_s": self.n_games / max(self.seconds, 1e-9),
             "decisions_per_s": self.n_decisions / max(self.seconds, 1e-9),
             "agent_seconds": self.agent_seconds, "agent_decisions": self.agent_decisions,
             "stats": self.stats(**stat_kw)}
        if include_raw:
            d.update(seeds=self.seeds.tolist(), ranks=self.ranks.tolist(), scores=self.scores.tolist())
        return d


def play_match(env_factory: Callable, agents: Dict[str, object], seating: Seating, n_walls: int, seed: int = 0,
               slots: Optional[int] = None, progress: bool = False, on_poll: Optional[Callable] = None,
               check_legal: bool = True) -> MatchResult:
    """Play `n_walls` walls x every seating and return the per-game ranks / scores.

    `env_factory(n_slots, seed_schedule)` builds the VecEnv (see ``default_env_factory``). `agents` maps names to
    agent objects (protocol in the module docstring); `seating` is '1v3' / '2v2' (needs two agents, challenger first) or a
    list of 4-tuples of names. Wall `i` has game seed ``seed + i``. Every decision row is answered by exactly one agent
    (the owner of that seat in that game): an agent answering a foreign row, not answering an owned one, or an answer
    outside the legal mask raises ``RuntimeError``. `slots`: games running concurrently (default: all, at most 512).
    """
    names = list(agents)
    seats = make_seating(seating, names)
    idx = {n: i for i, n in enumerate(names)}
    seat_idx = np.array([[idx[n] for n in s] for s in seats], dtype=np.int8)  # [R, 4]
    R, G = len(seats), int(n_walls)
    if G < 1:
        raise ValueError("n_walls must be >= 1")
    seeds = (np.arange(G, dtype=np.uint64) + np.uint64(seed))
    schedule = np.repeat(seeds, R)                      # job j = wall * R + rotation = game_id
    owner = np.tile(seat_idx, (G, 1))                   # [n_jobs, 4]
    n_jobs = G * R
    ranks = np.zeros((G, R, 4), np.int8)
    scores = np.zeros((G, R, 4), np.int32)
    finished = np.zeros(n_jobs, bool)
    objs = [agents[n] for n in names]
    omni = any(getattr(a, "needs_omniscient", False) for a in objs)
    env = env_factory(min(slots or 512, n_jobs), schedule)
    secs = {n: 0.0 for n in names}
    ndec = {n: 0 for n in names}
    n_decisions = n_polls = 0
    t0 = last = time.perf_counter()
    while True:
        p = env.poll(omniscient=omni) if omni else env.poll()
        gid = p["game_id"]
        for slot in np.flatnonzero(p["done"]):
            j = int(gid[slot])
            ranks[j // R, j % R] = p["final_ranks"][slot]
            scores[j // R, j % R] = p["final_scores"][slot]
            finished[j] = True
        if p["all_done"]:
            break
        n = int(p["n_decisions"])
        live = gid >= 0
        own = np.where(live[:, None], owner[np.where(live, gid, 0)], -1)  # [slots, 4] agent index of every stream
        dg, ds = p["game_idx"], p["seat"]
        row_owner = own[dg, ds]
        actions = np.full(n, -1, np.int16)
        for i, (name, a) in enumerate(zip(names, objs)):
            a.controlled = own == i
            ts = time.perf_counter()
            ans = np.asarray(a.act(p))
            secs[name] += time.perf_counter() - ts
            if ans.shape != (n,):
                raise RuntimeError(f"agent {name!r} returned shape {ans.shape}, expected ({n},)")
            # validate before narrowing: integer dtype only (no 1.9 -> 1, no bool), ids in [0, 63] or exactly -1
            if ans.dtype.kind not in "iu":
                raise RuntimeError(f"agent {name!r} returned dtype {ans.dtype}, expected integer action ids")
            if n and (ans.min() < -1 or ans.max() > 63):
                raise RuntimeError(f"agent {name!r}: action ids must be -1 (not mine) or in 0..63, got "
                                   f"min {int(ans.min())} max {int(ans.max())}")
            ans = ans.astype(np.int16)
            mine = row_owner == i
            answered = ans >= 0
            if not np.array_equal(answered, mine):
                bad = np.flatnonzero(answered != mine)
                raise RuntimeError(f"agent {name!r}: {int((answered & ~mine).sum())} foreign rows answered, "
                                   f"{int((~answered & mine).sum())} own rows unanswered (first rows {bad[:5].tolist()})")
            actions[mine] = ans[mine]
            ndec[name] += int(mine.sum())
        if n:
            if (actions < 0).any():
                raise RuntimeError("decision rows left unanswered")  # unreachable: rows partition by owner
            if check_legal:
                bit = (p["mask"] >> actions.astype(np.uint64)) & np.uint64(1)
                if not bit.all():
                    k = int(np.flatnonzero(bit == 0)[0])
                    raise RuntimeError(f"illegal action {int(actions[k])} of agent {names[int(row_owner[k])]!r} "
                                       f"(mask {int(p['mask'][k]):#x}, kan_select={bool(p['kan_select'][k])})")
        for a in objs:
            c = getattr(a, "commit", None)
            if c is not None:
                c(actions)
        if on_poll is not None:  # observational: a read-only copy, the engine gets `actions`
            view = actions.copy()
            view.flags.writeable = False
            on_poll(p, view)
        env.step(actions)
        n_decisions += n
        n_polls += 1
        if progress and time.perf_counter() - last > 10:
            last = time.perf_counter()
            print(f"  {int(finished.sum())}/{n_jobs} games, {last - t0:.0f}s", flush=True)
    if not finished.all():
        raise RuntimeError(f"{int((~finished).sum())} of {n_jobs} games did not finish")
    return MatchResult(names=names, seating=seat_idx, seeds=seeds.astype(np.int64), ranks=ranks, scores=scores,
                       n_decisions=n_decisions, n_polls=n_polls, seconds=time.perf_counter() - t0,
                       agent_seconds=secs, agent_decisions=ndec)
