# SPDX-License-Identifier: Apache-2.0
"""Statistics and result containers of the duplicate arena."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

HOUOU_WEIGHTS = (90.0, 45.0, 0.0, -135.0)
START_SCORE = 25000
Z95 = 1.959963984540054


@dataclass
class RankStats:
    """Outcomes of one agent over all (game, seat) instances it played (per game the agent's seats are one instance
    each; in 2v2 a game contributes two instances per agent)."""

    instances: int
    rank_counts: List[int]
    rank_dist: List[float]
    avg_rank: float
    avg_pts: float            # mean placement points (weights by rank)
    avg_score_delta: float    # mean (final score - 25000), no uma / oka


@dataclass
class AgentResult:
    name: str
    overall: RankStats
    per_seat: List[RankStats]  # index = seat at which the agent sat


@dataclass
class PairedMetric:
    """Paired difference, per seed: mean over the seed's duplicate games of (agent A value - agent B value), where
    a game's value of an agent is the mean over that agent's seats. `mean` is the mean of these per-seed
    differences; `se` = sample std (ddof=1) / sqrt(n_seeds); the 95% CI is mean +/- 1.96 se (normal approximation)."""

    mean: float
    se: float
    ci_low: float
    ci_high: float
    n_seeds: int

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


@dataclass
class ArenaResult:
    mode: str
    agent_names: List[str]
    n_seeds: int
    n_games: int
    n_decisions: int
    weights: List[float]
    agents: List[AgentResult]
    paired: Dict[str, PairedMetric]   # keys: avg_pts, avg_rank, score_delta; value = agent 0 minus agent 1
    elapsed_s: float = 0.0
    threads: int = 0
    slots: int = 0
    seeds: Optional[List[int]] = None
    ranks: Optional[np.ndarray] = field(default=None, repr=False)   # [n_seeds, variants, 4] 1..4
    scores: Optional[np.ndarray] = field(default=None, repr=False)  # [n_seeds, variants, 4]
    assignment: Optional[List[List[int]]] = None                    # [variants][seat] -> agent index

    def to_dict(self, include_raw: bool = False) -> dict:
        d = {
            "mode": self.mode, "agent_names": self.agent_names, "n_seeds": self.n_seeds, "n_games": self.n_games,
            "n_decisions": self.n_decisions, "weights": self.weights, "elapsed_s": self.elapsed_s,
            "threads": self.threads, "slots": self.slots, "assignment": self.assignment,
            "agents": [asdict(a) for a in self.agents],
            "paired": {k: {**asdict(v), "significant": v.significant} for k, v in self.paired.items()},
        }
        if include_raw:
            d["seeds"] = self.seeds
            d["ranks"] = self.ranks.tolist() if self.ranks is not None else None
            d["scores"] = self.scores.tolist() if self.scores is not None else None
        return d

    def to_json(self, path: Optional[str] = None, include_raw: bool = False, indent: int = 2) -> str:
        s = json.dumps(self.to_dict(include_raw), indent=indent, allow_nan=True)
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(s)
        return s

    def summary(self) -> str:
        a0, a1 = self.agent_names[0], self.agent_names[1]
        lines = [
            f"Duplicate arena: mode {self.mode}, {self.n_seeds} seeds, {self.n_games} games, "
            f"{self.n_decisions} decisions, {self.elapsed_s:.1f}s ({self.n_games / max(self.elapsed_s, 1e-9):.1f} games/s, "
            f"{self.slots} slots, {self.threads} threads)",
            f"Placement points per rank 1-4: {list(self.weights)}",
            "",
            f"{'agent':<14}{'inst':>8}{'1st':>8}{'2nd':>8}{'3rd':>8}{'4th':>8}{'avg rank':>10}{'avg pts':>10}{'score d':>10}",
        ]

        def row(label, r: RankStats):
            d = "".join(f"{x * 100:7.2f}%" for x in r.rank_dist)
            return f"{label:<14}{r.instances:>8}{d}{r.avg_rank:>10.3f}{r.avg_pts:>10.2f}{r.avg_score_delta:>10.0f}"

        for ag in self.agents:
            lines.append(row(ag.name, ag.overall))
        lines.append("")
        lines.append("Per seat (seat at which the agent sat):")
        for ag in self.agents:
            for s, r in enumerate(ag.per_seat):
                if r.instances:
                    lines.append(row(f"{ag.name}@{s}", r))
        lines.append("")
        lines.append(f"Paired per-seed difference ({a0} minus {a1}), mean +/- se [95% CI]:")
        for k, m in self.paired.items():
            flag = "  *significant*" if m.significant else ""
            lines.append(f"  {k:<12}{m.mean:>10.4f} +/- {m.se:.4f}  [{m.ci_low:.4f}, {m.ci_high:.4f}]  (n={m.n_seeds}){flag}")
        return "\n".join(lines)


def _rank_stats(ranks: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> RankStats:
    n = int(ranks.size)
    if n == 0:
        nan = float("nan")
        return RankStats(0, [0] * 4, [nan] * 4, nan, nan, nan)
    counts = np.bincount(ranks.ravel().astype(np.int64), minlength=5)[1:5]
    return RankStats(
        instances=n,
        rank_counts=[int(c) for c in counts],
        rank_dist=[float(c) / n for c in counts],
        avg_rank=float(ranks.mean()),
        avg_pts=float(weights[ranks.astype(np.int64) - 1].mean()),
        avg_score_delta=float((scores - START_SCORE).mean()),
    )


def paired_metric(d: np.ndarray) -> PairedMetric:
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    mean = float(d.mean()) if n else float("nan")
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return PairedMetric(mean, se, mean - Z95 * se, mean + Z95 * se, n)


def compute_stats(ranks: np.ndarray, scores: np.ndarray, assignment: Sequence[Sequence[int]],
                  agent_names: Sequence[str], weights: Sequence[float] = HOUOU_WEIGHTS):
    """ranks int[S, V, 4] (1-4 per seat), scores int[S, V, 4], assignment[v][seat] = agent index (0 = challenger / A,
    1 = baseline / B). Returns (agents, paired)."""
    w = np.asarray(weights, dtype=np.float64)
    assert len(w) == 4
    ranks = np.asarray(ranks)
    scores = np.asarray(scores)
    assign = np.asarray(assignment)  # [V, 4]
    pts = w[ranks.astype(np.int64) - 1]
    delta = (scores - START_SCORE).astype(np.float64)
    rk = ranks.astype(np.float64)
    agents = []
    for a, name in enumerate(agent_names):
        m = assign == a  # [V, 4]
        overall = _rank_stats(ranks[:, m], scores[:, m], w)
        per_seat = [_rank_stats(ranks[:, assign[:, s] == a, s], scores[:, assign[:, s] == a, s], w) for s in range(4)]
        agents.append(AgentResult(name, overall, per_seat))
    paired = {}
    if len(agent_names) >= 2:
        def per_seed(metric: np.ndarray, a: int) -> np.ndarray:
            m = (assign == a)  # [V, 4]
            game_val = (metric * m[None]).sum(-1) / m.sum(-1)[None]  # [S, V]
            return game_val.mean(axis=1)  # [S]

        for key, metric in (("avg_pts", pts), ("avg_rank", rk), ("score_delta", delta)):
            paired[key] = paired_metric(per_seed(metric, 0) - per_seed(metric, 1))
    return agents, paired
