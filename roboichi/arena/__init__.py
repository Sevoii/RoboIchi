# SPDX-License-Identifier: Apache-2.0
"""Duplicate-match evaluation arena for riichi agents (see README.md in riichienv_ext for usage)."""
from .agents import (AGENTS, Agent, AgentBatch, BATCH_KEYS, FirstLegalAgent, RandomAgent, SeatAgent, TsumogiriAgent,
                     make_agent)
from .core import MODES, assignments, parse_seeds, run_arena
from .stats import HOUOU_WEIGHTS, ArenaResult, PairedMetric, RankStats, compute_stats, paired_metric

__all__ = [n for n in dir() if not n.startswith("_")]
