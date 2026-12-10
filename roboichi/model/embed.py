# SPDX-License-Identifier: Apache-2.0
"""M1: token record -> embedding (sum of field embeddings + MLPs), RMSNorm after the sum.

Sentinel / pad value 255 in any categorical field maps to a dedicated extra row of that field's table.
"""

import torch
from torch import nn

from riichienv_ext import CAT_SIZE, KINDS

from .config import ModelConfig

NONE = 255
HAND_N = 37
FLAG_BITS = 16
# (field, number of real values); the table has one more row for the sentinel.
CATEGORICAL = {"kind": 24, "actor": 4, "target": 4, "sub": 16, "round_idx": 16, "turn": 32}
N_TILES = 37


# Round format `cat` field: the meaning of a slot depends on the token kind, so every (kind group, slot) has its own rows
# in one table (sizes = number of real values; 255 = unused). Slots not listed have size 0 (never looked up).
CAT_GROUPS = {
    "ROUND_START": (9, 9, 4, 2, 2, 2),                      # honba, kyotaku, game-end condition, dealer leads, tonpuusen, red fives
    "SEAT": (4, 2, 2, 4, 11, 11, 11, 11, 11, 11),           # wind, dealer, first dealer, rank, 3 we-pass-them, 3 they-pass-us ladders
    "RIICHI_ACCEPTED": (9,),                                # kyotaku after the stick
}


def _cat_layout():
    """(group id per kind [256], row base [G+1, CAT_SIZE], size [G+1, CAT_SIZE]); the last group is 'no cat field'."""
    names = list(CAT_GROUPS)
    group = torch.full((256,), len(names), dtype=torch.long)
    base = torch.zeros(len(names) + 1, CAT_SIZE, dtype=torch.long)
    size = torch.zeros(len(names) + 1, CAT_SIZE, dtype=torch.long)
    row = 0
    for g, name in enumerate(names):
        group[KINDS[name]] = g
        for s, n in enumerate(CAT_GROUPS[name]):
            base[g, s], size[g, s] = row, n
            row += n
    return group, base, size, row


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
        self.cat_table = None
        if cfg.format == "round":
            group, base, size, rows = _cat_layout()
            self.cat_table = nn.Embedding(rows, d)
            nn.init.normal_(self.cat_table.weight, std=0.02)
            for name, buf in (("cat_group", group), ("cat_base", base), ("cat_size", size)):
                self.register_buffer(name, buf, persistent=False)
        for m in (self.tile, *self.cat.values()):
            nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.meld_slot, std=0.02)
        self.register_buffer("bit_idx", torch.arange(FLAG_BITS), persistent=False)

    def _cat(self, batch):
        """Sum over the used slots of the per-(kind group, slot) embedding of the token's `cat` field."""
        g = self.cat_group[batch["kind"].long()]            # [B, L]
        values, out = batch["cat"].long(), 0                # [B, L, CAT_SIZE]
        for s in range(CAT_SIZE):
            size, v = self.cat_size[g, s], values[..., s]
            present = (v < size).unsqueeze(-1)              # 255 (unused) and padding fall out here
            idx = self.cat_base[g, s] + torch.minimum(v, (size - 1).clamp(min=0))
            out = out + self.cat_table(idx) * present
        return out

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
        if self.cat_table is not None:
            x = x + self._cat(batch)
        x = x + self.numeric(batch["numeric"].to(x.dtype))
        x = x + self.hand(batch["hand"].to(x.dtype) * 0.25)
        x = x + self.reveal(batch["reveal"].to(x.dtype) * 0.25)
        if self.hands4 is not None and "hands4" in batch:
            h4 = batch["hands4"]
            x = x + self.hands4(h4.reshape(*h4.shape[:2], -1).to(x.dtype) * 0.25)
        return self.norm(x)
