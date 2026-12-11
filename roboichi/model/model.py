# SPDX-License-Identifier: Apache-2.0
"""Embedding + backbone + heads."""

import torch
from torch import nn

from roboichi.data.pretrain import expand_dec_mask

from .backbone import Backbone, MoEFFN
from .config import ModelConfig
from .embed import TokenEmbedding
from .heads import Heads

NEG = float("-inf")


def action_mask(batch, n_actions=46, n_tiles=34):
    """bool [N, n_actions] legal mask for the 46-way head, bool [N, n_tiles] for kan-select rows."""
    bits = expand_dec_mask(batch["dec_mask"])
    return bits[:, :n_actions], bits[:, :n_tiles]


def expand_bits(x, n):
    """Signed int storage of n legal-option bits -> bool [..., n]."""
    bits = torch.arange(n, device=x.device, dtype=torch.int64)
    return ((x.long().unsqueeze(-1) >> bits) & 1).bool()


def _mask_logits(logits, legal):
    """-inf on illegal options; a row without any legal option (the head does not apply) stays untouched."""
    legal = legal | ~legal.any(-1, keepdim=True)
    return logits.float().masked_fill(~legal, NEG)


class MahjongModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = TokenEmbedding(cfg)
        self.backbone = Backbone(cfg)
        self.heads = Heads(cfg)
        self.apply(self._init)
        for blk in (*self.backbone.prelude, *self.backbone.core, *self.backbone.coda):
            nn.init.normal_(blk.attn.o.weight, std=0.02 / (2 * self._depth()) ** 0.5)

    def _depth(self):
        c = self.cfg
        return c.n_prelude + c.n_core * c.n_loops + c.n_coda

    @staticmethod
    def _init(m):
        if isinstance(m, MoEFFN):  # stacked routed experts: same normal(0, 0.02) the per-expert nn.Linear modules got
            nn.init.normal_(m.experts_up, std=0.02)
            nn.init.normal_(m.experts_down, std=0.02)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, batch, forced_experts=None, with_q=False, next_token=True):
        """Returns dict: policy / kan_select (masked logits) / aux decision logits / next-token logits /
        experts (ids [n_core, B, L], or [n_core, B, L, k] when moe_top_k > 1) / lb, z, usage."""
        valid = batch["attention_mask"]
        h, experts, aux = self.backbone(self.embed(batch), valid, forced_experts)
        dec = h[batch["dec_batch"], batch["dec_pos"]]
        out = self.heads.decision(dec, with_q=with_q)
        if self.cfg.format == "round":
            out["turn_action"] = _mask_logits(out["turn_action"], expand_bits(batch["dec_turn_m"], 5))
            out["discard"] = _mask_logits(out["discard"], expand_bits(batch["dec_disc_m"], self.cfg.n_tiles))
            out["response"] = _mask_logits(out["response"], expand_bits(batch["dec_resp_m"], 7))
            kan = expand_bits(batch["dec_mask"], self.cfg.n_tiles) & batch["dec_kan_select"][:, None]
            out["kan_select"] = _mask_logits(out["kan_select"], kan)
            out["discard_copy"], out["call_red"] = out["discard_copy"].float(), out["call_red"].float()
            if next_token:
                out["next"] = self.heads.next_token(h)
            if experts is not None:
                out.update(experts=experts, **aux)
            return out
        legal, legal_tiles = action_mask(batch, self.cfg.n_actions, self.cfg.n_tiles)
        out["policy"] = out["policy"].float().masked_fill(~legal, NEG)
        out["kan_select"] = out["kan_select"].float().masked_fill(~legal_tiles, NEG)
        if next_token:
            out["next"] = self.heads.next_token(h)
        if experts is not None:  # dense core: no routing outputs at all
            out.update(experts=experts, **aux)
        return out

    def policy_cached(self, batch, cache, retain, masks, kan_select):
        """Score the last token in an unpadded suffix and return the new attention cache."""
        h, saved = self.backbone.forward_cached(self.embed(batch), cache, retain)
        head = self.heads.kan_select if kan_select else self.heads.policy
        logits = head(h[:, -1]).float()
        actions = torch.arange(logits.size(-1), device=logits.device)
        legal = ((masks[:, None] >> actions) & 1).bool()
        return logits.masked_fill(~legal, NEG), saved

    def count_params(self):
        """(total, active per token): active = everything except the routed experts that a token skips."""
        c = self.cfg
        total = sum(p.numel() for p in self.parameters())
        if not c.moe:
            return total, total
        f = self.backbone.core[0].ffn
        per_expert = (f.experts_up.numel() + f.experts_down.numel()) // c.n_experts
        inactive = c.n_core * (c.n_experts - c.moe_top_k) * per_expert
        return total, total - inactive
