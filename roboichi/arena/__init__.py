# SPDX-License-Identifier: Apache-2.0
"""Duplicate-match evaluation arena for riichi agents (see README.md in riichienv_ext for usage)."""
from .agents import (AGENTS, Agent, AgentBatch, BATCH_KEYS, FirstLegalAgent, RandomAgent, SeatAgent, TsumogiriAgent,
                     make_agent)
from .core import MODES, assignments, parse_seeds, run_arena
from .match import MatchResult, PollRandomAgent, default_env_factory, make_seating, play_match
from .stats import (HOUOU_WEIGHTS, ArenaResult, PairedMetric, RankStats, compute_stats, format_markdown, match_stats,
                    paired_metric, required_walls, stable_dan)

__all__ = [n for n in dir() if not n.startswith("_")]
