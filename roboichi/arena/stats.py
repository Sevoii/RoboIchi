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


# ======================================================================================================================
# Duplicate-group statistics for ``roboichi.arena.match`` (bootstrap over walls)
# ======================================================================================================================
FEATURES = ("avg_rank", "avg_pts", "score_delta", "rank1", "rank2", "rank3", "rank4", "top2")


def stable_dan(rank1, rank2, rank4):
    """Approximate Tenhou *stable dan* (Houou room): the dan at which the expected point change per game is zero.

    Houou points: 1st +90, 2nd +45, 3rd 0, 4th -135 / -150 / -165 / -180 at 7 / 8 / 9 / 10 dan (Tenhou's four-player
    rank-point table), i.e. a 4th-place penalty of ``135 + 15 (dan - 7)``. Zero expectation: ``90 p1 + 45 p2 =
    pen(dan) p4``, hence ``dan = 7 + ((90 p1 + 45 p2) / p4 - 135) / 15``. The table only covers 7-10 dan; outside it
    (values below 7 or above 10, ``p4 = 0`` giving ``inf``) the linear extrapolation is only a monotone index. It also
    ignores promotion thresholds and assumes Houou-table opponents, so read it as a comparable strength index
    (relative to Mortal in the same match), not as a real Tenhou rating. Arrays are broadcast; ``p4 == 0`` gives
    ``+inf`` (or nan when ``p1 = p2 = 0`` too).
    """
    r1, r2, r4 = (np.asarray(x, dtype=np.float64) for x in (rank1, rank2, rank4))
    with np.errstate(divide="ignore", invalid="ignore"):
        return 7.0 + ((90.0 * r1 + 45.0 * r2) / r4 - 135.0) / 15.0


def json_safe(obj):
    """Recursively turn numpy values into plain Python and NaN / +-inf into ``None`` (strict JSON)."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def group_features(ranks, scores, seating, agent: int, weights: Sequence[float] = HOUOU_WEIGHTS) -> np.ndarray:
    """Per-wall (duplicate group) feature means of one agent.

    ranks / scores: [G, R, 4] (rank 1-4, final score) for G walls and R seat rotations; seating: [R, 4] agent index per
    (rotation, seat). The agent's instances are all (rotation, seat) with ``seating == agent``; each wall has the same
    number m of them, so the mean over walls of the returned rows equals the instance mean over all games.
    Returns float64 [G, len(FEATURES)]: avg rank, avg placement points (`weights`), avg score - 25000, P(1st), P(2nd),
    P(3rd), P(4th), P(top 2).
    """
    ranks, scores, seating = np.asarray(ranks), np.asarray(scores), np.asarray(seating)
    m = seating == agent
    if not m.any():
        raise ValueError(f"agent {agent} never sits")
    r = ranks[:, m].astype(np.int64)  # [G, m]
    s = scores[:, m].astype(np.float64)
    w = np.asarray(weights, dtype=np.float64)
    cols = [r.mean(1), w[r - 1].mean(1), (s - START_SCORE).mean(1)]
    cols += [(r == k).mean(1) for k in (1, 2, 3, 4)] + [(r <= 2).mean(1)]
    return np.stack(cols, axis=1)


def bootstrap_means(F: np.ndarray, n_boot: int = 2000, seed: int = 0, chunk: int = 256) -> np.ndarray:
    """Means of `n_boot` resamples (with replacement) of the *rows* (walls) of F [G, K] -> [n_boot, K]."""
    F = np.asarray(F, dtype=np.float64)
    G = len(F)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, F.shape[1]))
    for a in range(0, n_boot, chunk):
        b = min(a + chunk, n_boot)
        out[a:b] = F[rng.integers(0, G, size=(b - a, G))].mean(1)
    return out


def _summ(point, boots, ci):
    lo, hi = np.nanpercentile(boots, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2], axis=0)
    return {"mean": point, "ci_low": lo, "ci_high": hi, "se": np.nanstd(boots, axis=0, ddof=1)}


def summarize(F: np.ndarray, n_boot: int = 2000, seed: int = 0, ci: float = 0.95) -> Dict[str, dict]:
    """Point estimates and percentile-bootstrap CIs (over walls) of every feature of F plus ``stable_dan``.

    With a single wall there is one independent observation: intervals and standard errors are NaN (unavailable).
    ``stable_dan`` keeps every resample: a resample without 4th places gives ``+inf``, which stays in the percentile
    (nearest-rank, no interpolation), so an unbounded upper end is reported as ``inf`` with ``unbounded_high=True``;
    a resample with an undefined value (nan) makes the interval unavailable (nan)."""
    F = np.asarray(F, dtype=np.float64)
    point = F.mean(0)
    nan = float("nan")
    i1, i2, i4 = FEATURES.index("rank1"), FEATURES.index("rank2"), FEATURES.index("rank4")
    dp = float(stable_dan(point[i1], point[i2], point[i4]))
    if len(F) < 2:
        out = {k: {"mean": float(point[i]), "ci_low": nan, "ci_high": nan, "se": nan} for i, k in enumerate(FEATURES)}
        out["stable_dan"] = {"mean": dp, "ci_low": nan, "ci_high": nan, "se": nan, "unbounded_high": bool(np.isinf(dp))}
        return out
    boots = bootstrap_means(F, n_boot, seed)
    s = _summ(point, boots, ci)
    out = {k: {q: float(s[q][i]) for q in s} for i, k in enumerate(FEATURES)}
    db = stable_dan(boots[:, i1], boots[:, i2], boots[:, i4])
    q = [100 * (1 - ci) / 2, 100 * (1 + ci) / 2]
    if np.isnan(db).any():
        lo = hi = se = nan
    else:
        lo, hi = (float(x) for x in np.percentile(db, q, method="inverted_cdf"))
        se = float(np.std(db, ddof=1)) if np.isfinite(db).all() else float("inf")
    out["stable_dan"] = {"mean": dp, "ci_low": lo, "ci_high": hi, "se": se,
                         "unbounded_high": bool(np.isinf(dp) or np.isinf(hi))}
    return out


def match_stats(ranks, scores, seating, names: Sequence[str], weights: Sequence[float] = HOUOU_WEIGHTS,
                n_boot: int = 2000, seed: int = 0, ci: float = 0.95) -> dict:
    """Statistics of a duplicate match (ranks / scores [G, R, 4], seating [R, 4] agent indices into `names`).

    ``agents[name]``: per feature ``mean, ci_low, ci_high, se`` (bootstrap over the G walls, not over single games), plus
    ``instances``. ``diff[f"{a} - {b}"]``: paired per-wall differences of every pair of agents that both sit
    (bootstrap of the per-wall difference, same wall resamples). The mean of a feature is the plain mean over all
    instances of the agent.
    """
    ranks, scores, seating = np.asarray(ranks), np.asarray(scores), np.asarray(seating)
    G = ranks.shape[0]
    feats = {i: group_features(ranks, scores, seating, i, weights) for i in range(len(names)) if (seating == i).any()}
    res = {"n_walls": int(G), "n_games": int(G * ranks.shape[1]), "n_boot": n_boot, "ci": ci, "weights": [float(x) for x in weights],
           "agents": {}, "diff": {}}
    for i, F in feats.items():
        d = summarize(F, n_boot, seed, ci)
        d["instances"] = int(G * (seating == i).sum())
        d["rank_dist"] = [d[f"rank{k}"]["mean"] for k in (1, 2, 3, 4)]
        res["agents"][names[i]] = d
    ids = sorted(feats)
    for ai, a in enumerate(ids):
        for b in ids[ai + 1:]:
            D = feats[a] - feats[b]
            point = D.mean(0)
            if G > 1:
                s = _summ(point, bootstrap_means(D, n_boot, seed), ci)
            else:  # one wall = one observation: no interval, never "significant"
                s = {"mean": point, "ci_low": np.full_like(point, np.nan), "ci_high": np.full_like(point, np.nan),
                     "se": np.full_like(point, np.nan)}
            res["diff"][f"{names[a]} - {names[b]}"] = {
                k: {q: float(s[q][j]) for q in s} for j, k in enumerate(FEATURES)}
    return res


def required_walls(sigma: float, half_width: float, z: float = Z95) -> int:
    """Walls (duplicate groups) needed so that a normal-approximation CI of a mean with per-wall std `sigma` has
    half-width `half_width`: ``ceil((z sigma / half_width)^2)``."""
    return int(math.ceil((z * sigma / half_width) ** 2))


def _num(x, p):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.{p}f}"


def _signif(d) -> bool:
    lo, hi = d.get("ci_low"), d.get("ci_high")
    return lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and (lo > 0 or hi < 0)


def format_markdown(stats: dict, title: str = "Match") -> str:
    """Markdown tables of `match_stats` output (raw or ``json_safe``d: ``None`` / NaN = n/a)."""
    ag = stats["agents"]
    f = lambda d, p=3: f"{_num(d['mean'], p)} [{_num(d['ci_low'], p)}, {_num(d['ci_high'], p)}]"  # noqa: E731
    pc = lambda d: (f"{_num(None if d['mean'] is None else 100 * d['mean'], 1)}% "  # noqa: E731
                    f"[{_num(None if d['ci_low'] is None else 100 * d['ci_low'], 1)}, "
                    f"{_num(None if d['ci_high'] is None else 100 * d['ci_high'], 1)}]")
    one = stats["n_walls"] < 2
    L = [f"### {title}", "",
         f"{stats['n_walls']} walls, {stats['n_games']} games; {int(100 * stats['ci'])}% bootstrap CI over walls "
         f"({stats['n_boot']} resamples). Placement points {stats['weights']}."
         + (" Only one wall: intervals are not available." if one else ""), "",
         "| agent | instances | avg rank | avg pts | score d | 1st | 2nd | 3rd | 4th | top2 | stable dan (approx) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, d in ag.items():
        L.append(f"| {n} | {d['instances']} | {f(d['avg_rank'])} | {f(d['avg_pts'], 1)} | {f(d['score_delta'], 0)} | "
                 f"{pc(d['rank1'])} | {pc(d['rank2'])} | {pc(d['rank3'])} | {pc(d['rank4'])} | {pc(d['top2'])} | "
                 f"{f(d['stable_dan'], 2)}{' (unbounded)' if d['stable_dan'].get('unbounded_high') else ''} |")
    for k, d in stats["diff"].items():
        L += ["", f"Paired difference per wall, {k}:", "", "| metric | mean [CI] |", "|---|---|"]
        for m in ("avg_rank", "avg_pts", "score_delta", "rank1", "rank4"):
            L.append(f"| {m} | {f(d[m], 3 if m != 'score_delta' else 0)}{' *' if _signif(d[m]) else ''} |")
        L.append("\n(* = CI excludes 0)")
    return "\n".join(L)
