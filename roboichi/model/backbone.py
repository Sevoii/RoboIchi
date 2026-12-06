# SPDX-License-Identifier: Apache-2.0
"""M2: "Hybrid A" backbone: dense prelude -> looped MoE core (shared weights) -> dense coda.

Sequences are right-padded and attention is causal, so real tokens never see padding; SDPA runs with
``is_causal=True`` and no mask (pad positions produce finite, ignored outputs).
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


def rope_tables(length, head_dim, base, device):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    ang = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inv[None]
    return ang.cos(), ang.sin()  # [L, hd/2]


def apply_rope(x, cos, sin):  # x [B, H, L, hd]
    a, b = x.float().chunk(2, dim=-1)
    out = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    return out.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, (self.h + 2 * self.kv) * self.hd, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).split([self.h * self.hd, self.kv * self.hd, self.kv * self.hd], dim=-1)
        q = q.view(B, L, self.h, self.hd).transpose(1, 2)
        k = k.view(B, L, self.kv, self.hd).transpose(1, 2)
        v = v.view(B, L, self.kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.kv != self.h:  # expand KV groups explicitly: enable_gqa falls off the fused kernels on some builds
            rep = self.h // self.kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, L, -1))


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        g, u = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class MoEFFN(nn.Module):
    """Always-on shared expert + top-1 routed experts (dropless sort/gather dispatch).

    ``ids`` (optional) forces the routed expert per token; the gate value is always recomputed from the
    current router probabilities, so routing reuse keeps router gradients flowing.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.expert_hidden
        self.n = cfg.n_experts
        self.router = nn.Linear(d, self.n, bias=False)
        self.shared = SwiGLU(d, h)
        self.experts = nn.ModuleList(SwiGLU(d, h) for _ in range(self.n))
        self.balance = cfg.moe_balance
        # Non-learned selection bias (aux-loss-free balancing). Only a checkpointed buffer in "bias" mode so that
        # the default ("loss") state_dict is unchanged.
        self.register_buffer("route_bias", torch.zeros(self.n), persistent=self.balance == "bias")
        self.jitter = 0.0  # multiplicative router-input noise half-width; set by the trainer (training only)

    @staticmethod
    def _use_grouped(flat):
        """Grouped GEMM needs CUDA + bf16 operands (the autocast case); everything else uses the per-expert loop."""
        if not flat.is_cuda:
            return False
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else flat.dtype
        return dt == torch.bfloat16 and hasattr(torch, "_grouped_mm")

    def _looped(self, flat, ids):
        """Reference path: sort, one matmul per non-empty expert (host sync for the segment sizes)."""
        order = torch.argsort(ids, stable=True)
        counts = torch.bincount(ids, minlength=self.n).tolist()
        xs, parts, off = flat[order], [], 0
        for e, c in enumerate(counts):
            if c:
                parts.append(self.experts[e](xs[off:off + c]))
                off += c
        ys = torch.cat(parts)
        routed = torch.empty_like(ys)
        routed[order] = ys
        return routed

    def _grouped(self, flat, ids):
        """Same math as ``_looped`` with two grouped GEMMs over expert-sorted rows; segment offsets stay on the device
        (no host sync). Weights are cast to bf16 here exactly as autocast would cast them inside nn.Linear."""
        bf = torch.bfloat16
        order = torch.argsort(ids, stable=True)
        offs = torch.cumsum(torch.bincount(ids, minlength=self.n), 0, dtype=torch.int32)
        up = torch.stack([e.up.weight for e in self.experts]).to(bf)      # [E, 2h, d]
        down = torch.stack([e.down.weight for e in self.experts]).to(bf)  # [E, d, h]
        xs = flat.index_select(0, order).to(bf)
        g, u = torch._grouped_mm(xs, up.transpose(1, 2), offs=offs).chunk(2, dim=-1)
        ys = torch._grouped_mm(F.silu(g) * u, down.transpose(1, 2), offs=offs)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(len(order), device=order.device)
        return ys.index_select(0, inv)

    @torch.no_grad()
    def update_bias(self, load, u):
        """b_i += u * sign(mean_load - load_i); load [E] = this step's token fractions (sums to 1)."""
        self.route_bias += u * torch.sign(1.0 / self.n - load.to(self.route_bias))

    @torch.no_grad()
    def revive(self, e, src, noise):
        """Copy expert ``src`` (and its router row) into ``e`` plus gaussian noise of ``noise`` x weight std."""
        for pe, ps in zip(self.experts[e].parameters(), self.experts[src].parameters()):
            pe.copy_(ps + noise * ps.std() * torch.randn_like(ps))
        r = self.router.weight
        r[e].copy_(r[src] + noise * r[src].std() * torch.randn_like(r[src]))

    def forward(self, x, ids=None, valid=None):
        B, L, d = x.shape
        flat = x.reshape(-1, d)
        fresh = ids is None
        rin = flat
        if fresh and self.jitter > 0 and self.training:
            rin = flat * (1 + self.jitter * (2 * torch.rand_like(flat) - 1))
        logits = self.router(rin).float()
        probs = logits.softmax(-1)
        if not fresh:
            ids = ids.reshape(-1)  # forced routing: the selection bias is not applied
        elif self.balance == "bias":
            ids = (logits + self.route_bias).argmax(-1)  # bias steers selection only; gate stays unbiased
        else:
            ids = probs.argmax(-1)
        gate = probs.gather(1, ids[:, None])
        routed = self._grouped(flat, ids) if self._use_grouped(flat) else self._looped(flat, ids)
        out = self.shared(flat) + gate.to(routed.dtype) * routed
        stats = None
        if fresh:
            v = torch.ones_like(gate[:, 0]) if valid is None else valid.reshape(-1).float()
            n = v.sum().clamp(min=1)
            frac = (F.one_hot(ids, self.n).float() * v[:, None]).sum(0) / n
            mean_p = (probs * v[:, None]).sum(0) / n
            lb = self.n * (frac * mean_p).sum()
            z = (torch.logsumexp(logits, -1) ** 2 * v).sum() / n
            with torch.no_grad():  # router entropy: mean per-token, and of the mean distribution (valid tokens only)
                p = probs.detach()
                ent_tok = (-(p * logits.detach().log_softmax(-1)).sum(-1) * v).sum() / n
                mp = (p * v[:, None]).sum(0) / n
                ent_mean = -(mp * mp.clamp(min=1e-12).log()).sum()
            stats = (lb, z, frac.detach(), ent_tok, ent_mean)
        return out.view(B, L, d), ids.view(B, L), stats


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, moe: bool):
        super().__init__()
        self.moe = moe
        self.n1, self.n2 = nn.RMSNorm(cfg.d_model), nn.RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn = MoEFFN(cfg) if moe else SwiGLU(cfg.d_model, cfg.ffn_hidden)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, ids=None, valid=None):
        x = x + self.drop(self.attn(self.n1(x), cos, sin))
        if not self.moe:
            return x + self.drop(self.ffn(self.n2(x)))
        y, ids, stats = self.ffn(self.n2(x), ids, valid)
        x = x + self.drop(y)
        if stats is None:  # reused routing: no fresh statistics (keep tuple structure checkpoint-friendly)
            z = x.new_zeros((), dtype=torch.float32)
            stats = (z, z, torch.zeros(self.ffn.n, device=x.device), z, z)
        return x, ids, stats


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.prelude = nn.ModuleList(Block(cfg, False) for _ in range(cfg.n_prelude))
        self.core = nn.ModuleList(Block(cfg, True) for _ in range(cfg.n_core))
        self.coda = nn.ModuleList(Block(cfg, False) for _ in range(cfg.n_coda))
        self.loop_embed = nn.Embedding(cfg.n_loops, cfg.d_model)
        nn.init.normal_(self.loop_embed.weight, std=0.02)
        self.norm = nn.RMSNorm(cfg.d_model)

    def _run(self, block, *args):
        if self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, x, valid=None, forced_ids=None):
        """x [B, L, d]; valid bool [B, L] (for aux statistics); forced_ids long [n_core, B, L] or None.

        Returns hidden [B, L, d], expert ids [n_core, B, L], aux {"lb", "z", "usage" [n_core, E]}.
        """
        cfg = self.cfg
        cos, sin = rope_tables(x.shape[1], cfg.d_model // cfg.n_heads, cfg.rope_base, x.device)
        cos, sin = cos[None, None], sin[None, None]
        for blk in self.prelude:
            x = self._run(blk, x, cos, sin)
        ids = [None if forced_ids is None else forced_ids[j] for j in range(cfg.n_core)]
        lbs, zs, usage, ent_tok, ent_mean = [], [], [], [], []
        for loop in range(cfg.n_loops):
            x = x + self.loop_embed.weight[loop]
            for j, blk in enumerate(self.core):
                x, ids_j, (lb, z, frac, et, em) = self._run(blk, x, cos, sin, ids[j], valid)
                if ids[j] is None:  # first pass: routing decision (and its aux losses) happens here
                    ids[j] = ids_j
                    lbs.append(lb), zs.append(z), usage.append(frac), ent_tok.append(et), ent_mean.append(em)
                elif loop == 0:     # forced ids: report them, no balance statistics to optimise
                    usage.append(frac), ent_tok.append(et), ent_mean.append(em)
        for blk in self.coda:
            x = self._run(blk, x, cos, sin)
        zero = x.new_zeros((), dtype=torch.float32)
        aux = {"lb": torch.stack(lbs).mean() if lbs else zero,
               "z": torch.stack(zs).mean() if zs else zero,
               "usage": torch.stack(usage), "ent_tok": torch.stack(ent_tok), "ent_mean": torch.stack(ent_mean)}
        return self.norm(x), torch.stack(ids), aux
