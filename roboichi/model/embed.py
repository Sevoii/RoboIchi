# SPDX-License-Identifier: Apache-2.0
"""M1: token record -> embedding (sum of field embeddings + MLPs), RMSNorm after the sum.

Sentinel / pad value 255 in any categorical field maps to a dedicated extra row of that field's table.
"""

import torch
from torch import nn

from .config import ModelConfig

NONE = 255
HAND_N = 37
FLAG_BITS = 16
# (field, number of real values); the table has one more row for the sentinel.
CATEGORICAL = {"kind": 24, "actor": 4, "target": 4, "sub": 16, "round_idx": 16, "turn": 32}
N_TILES = 37


def _ids(x, n_real):
    x = x.long()
    return torch.where(x >= n_real, n_real, x)  # 255 (and anything out of range) -> sentinel row


def _mlp(d_in, d):
    return nn.Sequential(nn.Linear(d_in, d), nn.SiLU(), nn.Linear(d, d))


class TokenEmbedding(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.cat = nn.ModuleDict({k: nn.Embedding(n + 1, d) for k, n in CATEGORICAL.items()})
        self.tile = nn.Embedding(N_TILES + 1, d)          # shared by tile, tile2, meld slots
        self.meld_slot = nn.Parameter(torch.zeros(4, d))
        self.flags = nn.Linear(FLAG_BITS, d, bias=False)
        self.numeric = _mlp(cfg.numeric_dim, d)
        self.hand = _mlp(HAND_N, d)
        self.reveal = _mlp(HAND_N, d)
        self.hands4 = _mlp(4 * HAND_N, d) if cfg.omniscient else None
        self.norm = nn.RMSNorm(d)
        for m in (self.tile, *self.cat.values()):
            nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.meld_slot, std=0.02)
        self.register_buffer("bit_idx", torch.arange(FLAG_BITS), persistent=False)

    def forward(self, batch):
        cat = self.cat
        x = cat["kind"](_ids(batch["kind"], CATEGORICAL["kind"]))
        for k in ("actor", "target", "sub", "round_idx", "turn"):
            x = x + cat[k](_ids(batch[k], CATEGORICAL[k]))
        x = x + self.tile(_ids(batch["tile"], N_TILES)) + self.tile(_ids(batch["tile2"], N_TILES))
        meld = batch["meld"]                                   # [B, L, 4]
        me = self.tile(_ids(meld, N_TILES)) + self.meld_slot   # [B, L, 4, d]
        present = (meld.long() < N_TILES).unsqueeze(-1)
        x = x + (me * present).sum(-2)
        bits = (batch["flags"].long().unsqueeze(-1) >> self.bit_idx) & 1
        x = x + self.flags(bits.to(x.dtype))
        x = x + self.numeric(batch["numeric"].to(x.dtype))
        x = x + self.hand(batch["hand"].to(x.dtype) * 0.25)
        x = x + self.reveal(batch["reveal"].to(x.dtype) * 0.25)
        if self.hands4 is not None and "hands4" in batch:
            h4 = batch["hands4"]
            x = x + self.hands4(h4.reshape(*h4.shape[:2], -1).to(x.dtype) * 0.25)
        return self.norm(x)
