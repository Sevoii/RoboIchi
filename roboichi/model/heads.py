# SPDX-License-Identifier: Apache-2.0
"""M3: policy / Q / aux heads read at decision positions; next-token head reads every position."""

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .embed import CATEGORICAL, N_TILES


def _mlp(d_in, d_hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_out))


class HLGauss(nn.Module):
    """HL-Gauss distributional head helper: scalar <-> histogram over fixed bins."""

    def __init__(self, n_bins, lo, hi):
        super().__init__()
        self.lo, self.hi = float(lo), float(hi)
        edges = torch.linspace(self.lo, self.hi, n_bins + 1)
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", (edges[1:] + edges[:-1]) / 2, persistent=False)
        self.sigma = 0.75 * (self.hi - self.lo) / n_bins

    def target_probs(self, y):
        y = y.float().clamp(self.lo, self.hi)
        cdf = torch.special.erf((self.edges - y[..., None]) / (2 ** 0.5 * self.sigma))
        p = cdf[..., 1:] - cdf[..., :-1]
        return p / p.sum(-1, keepdim=True).clamp(min=1e-12)

    def loss(self, logits, y):
        """Cross-entropy against the Gaussian-smoothed target; logits [..., n_bins], y [...]."""
        return -(self.target_probs(y) * F.log_softmax(logits.float(), -1)).sum(-1)

    def mean(self, logits):
        return (logits.float().softmax(-1) * self.centers).sum(-1)


class Heads(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.policy = _mlp(d, d, cfg.n_actions)
        self.kan_select = _mlp(d, d // 2, cfg.n_tiles)
        self.q = _mlp(d, d, cfg.n_actions * cfg.q_bins)
        self.hl = HLGauss(cfg.q_bins, *cfg.q_range)
        self.aux_tenpai = nn.Linear(d, 3)
        self.aux_waits = nn.Linear(d, 3 * cfg.n_tiles)
        self.aux_shanten = nn.Linear(d, cfg.n_shanten_classes)
        self.aux_outcome = nn.Linear(d, cfg.n_outcome_classes)
        self.next_kind = nn.Linear(d, CATEGORICAL["kind"])
        self.next_actor = nn.Linear(d, CATEGORICAL["actor"])
        self.next_tile = nn.Linear(d, N_TILES)
        # Hook: a separate omniscient critic will own the value head; none here.

    def decision(self, h, with_q=True):
        out = {"policy": self.policy(h), "kan_select": self.kan_select(h),
               "tenpai": self.aux_tenpai(h), "waits": self.aux_waits(h).view(-1, 3, self.cfg.n_tiles),
               "shanten": self.aux_shanten(h), "outcome": self.aux_outcome(h)}
        if with_q:
            out["q_logits"] = self.q(h).view(-1, self.cfg.n_actions, self.cfg.q_bins)
        return out

    def next_token(self, h):
        return {"kind": self.next_kind(h), "actor": self.next_actor(h), "tile": self.next_tile(h)}
