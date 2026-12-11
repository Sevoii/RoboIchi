# SPDX-License-Identifier: Apache-2.0
"""M2: "Hybrid A" backbone: dense prelude -> looped MoE core (shared weights) -> dense coda.

Sequences are right-padded and attention is causal, so real tokens never see padding; SDPA runs with
``is_causal=True`` and no mask (pad positions produce finite, ignored outputs).
"""

import math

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

    def _project(self, x, cos, sin):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).split([self.h * self.hd, self.kv * self.hd, self.kv * self.hd], dim=-1)
        q = q.view(B, L, self.h, self.hd).transpose(1, 2)
        k = k.view(B, L, self.kv, self.hd).transpose(1, 2)
        v = v.view(B, L, self.kv, self.hd).transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def _attend(self, q, k, v, *, causal, mask=None):
        B, _, L, _ = q.shape
        if self.kv != self.h:  # expand KV groups explicitly: enable_gqa falls off the fused kernels on some builds
            rep = self.h // self.kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.o(y.transpose(1, 2).reshape(B, L, -1))

    def forward(self, x, cos, sin):
        return self._attend(*self._project(x, cos, sin), causal=True)

    def forward_cached(self, x, cos, sin, previous, retain, mask):
        q, k, v = self._project(x, cos, sin)
        if previous is not None:
            k = torch.cat((previous[0], k), dim=2)
            v = torch.cat((previous[1], v), dim=2)
        y = self._attend(q, k, v, causal=previous is None, mask=mask)
        # Own the first V projection rather than retaining the full packed QKV allocation.
        saved = (k[:, :, :retain].contiguous(), v[:, :, :retain].contiguous())
        return y, saved


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        g, u = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class _TokGather(torch.autograd.Function):
    """out = flat.to(bf16)[fidx]: gather token rows into dispatch slots. Every token owns exactly k slots, listed
    token-major in ``bidx`` [T*k], so the backward is a gather + sum over those k slots (accumulated in fp32), with no
    atomics (index_select's backward is an index_add_ with colliding indices)."""

    @staticmethod
    def forward(ctx, flat, fidx, bidx, k):
        ctx.save_for_backward(bidx)
        ctx.k, ctx.dt = k, flat.dtype
        return flat.to(torch.bfloat16).index_select(0, fidx)

    @staticmethod
    def backward(ctx, g):
        (bidx,) = ctx.saved_tensors
        r = g.index_select(0, bidx)
        return r.view(-1, ctx.k, r.shape[-1]).float().sum(1).to(ctx.dt), None, None, None


class _RowGather(torch.autograd.Function):
    """out = y[idx] with ``idx`` injective: the backward is the inverse gather ``g[inv]`` (rows of y that nobody read
    get zero; ``mask`` marks the rows that were read, None when idx is a permutation)."""

    @staticmethod
    def forward(ctx, y, idx, inv, mask):
        ctx.save_for_backward(inv, mask) if mask is not None else ctx.save_for_backward(inv)
        ctx.masked = mask is not None
        return y.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        inv = ctx.saved_tensors[0]
        r = g.index_select(0, inv)
        if ctx.masked:
            r = r * ctx.saved_tensors[1][:, None].to(r.dtype)
        return r, None, None, None


class MoEFFN(nn.Module):
    """Always-on shared expert + top-k routed experts (dropless sort/gather dispatch).

    ``ids`` (optional) forces the routed experts per token ([B, L] for k == 1, [B, L, k] otherwise); the gate values
    are always recomputed from the current router scores, so routing reuse keeps router gradients flowing.
    out = shared(x) + route_scale * sum_k gate_k * expert_k(x).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.expert_hidden
        self.n, self.k, self.gate_mode, self.route_scale = cfg.n_experts, cfg.moe_top_k, cfg.moe_gate, cfg.moe_route_scale
        self.router = nn.Linear(d, self.n, bias=False)
        self.shared = SwiGLU(d, h)
        rh = cfg.routed_hidden
        # Routed experts are stored stacked ([E, ...], one expert per leading index) so the grouped / batched GEMMs read
        # them directly; Muon orthogonalises each expert matrix separately. Init draws expert by expert in the order of
        # the old per-expert nn.Linear modules (up then down), but the seeded init does not reproduce the old layout bit-for-bit (verified 2026-12-07); loading old weights is exact.
        self.experts_up = nn.Parameter(torch.empty(self.n, 2 * rh, d))
        self.experts_down = nn.Parameter(torch.empty(self.n, d, rh))
        with torch.no_grad():
            for e in range(self.n):
                for w in (self.experts_up[e], self.experts_down[e]):
                    w.uniform_(-1.0 / math.sqrt(w.shape[1]), 1.0 / math.sqrt(w.shape[1]))
        self.rh, self.impl = rh, cfg.moe_impl
        self.balance = cfg.moe_balance
        self.bias_space = cfg.moe_bias_space
        # Non-learned selection bias (aux-loss-free balancing). Only a checkpointed buffer in "bias" mode so that
        # the default ("loss") state_dict is unchanged.
        self.register_buffer("route_bias", torch.zeros(self.n), persistent=self.balance == "bias")
        self.jitter = 0.0  # multiplicative router-input noise half-width; set by the trainer (training only)
        self._cache = None  # (ids tensor object, dispatch plan) for the reused loops of one backbone forward

    def _use_grouped(self, flat):
        """Grouped / batched GEMMs need CUDA, bf16 operands (the autocast case) and 16-byte aligned widths; everything
        else (CPU, fp32, odd widths) uses the per-expert loop."""
        if not flat.is_cuda or not hasattr(torch, "_grouped_mm"):
            return False
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else flat.dtype
        d, h = flat.shape[-1], self.rh
        return dt == torch.bfloat16 and d % 8 == 0 and h % 8 == 0

    def _route(self, ids):
        """Dispatch plan from the chosen expert ids (flat, T*k entries, token-major: row r belongs to token r // k),
        without host syncs: stable sort order, inverse permutation, end offsets of each expert's segment (int32),
        per-expert row counts, and a dict for lazily built per-impl extras. Cached per ids tensor for the loops."""
        order = torch.argsort(ids, stable=True)
        offs = torch.searchsorted(ids[order], torch.arange(self.n, device=ids.device), right=True)
        rows = offs - torch.cat([offs.new_zeros(1), offs[:-1]])
        inv = torch.empty_like(order)
        inv[order] = torch.arange(len(order), device=order.device)
        return order, inv, offs.to(torch.int32), rows, {}

    def expert(self, e, x):
        """Routed expert ``e`` applied to x [n, d] (SwiGLU)."""
        g, u = F.linear(x, self.experts_up[e]).chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, self.experts_down[e])

    def _looped(self, flat, route):
        """Reference path: sort, one matmul per non-empty expert (host sync for the segment sizes). Returns one output
        row per (token, slot) in token-major order [T*k, d]."""
        order, inv, _, rows = route[:4]
        xs, parts, off = flat.index_select(0, order // self.k), [], 0
        ups, downs = self.experts_up.unbind(0), self.experts_down.unbind(0)  # one unbind per dispatch, slice views reused
        for e, c in enumerate(rows.tolist()):
            if c:
                g, u = F.linear(xs[off:off + c], ups[e]).chunk(2, dim=-1)
                parts.append(F.linear(F.silu(g) * u, downs[e]))
                off += c
        return torch.cat(parts).index_select(0, inv)

    def _grouped(self, flat, route):
        """Same math as ``_looped`` with two grouped GEMMs over expert-sorted rows; segment offsets stay on the device
        (no host sync). Weights are cast to bf16 here exactly as autocast would cast them inside nn.Linear."""
        bf = torch.bfloat16
        order, inv, offs = route[:3]
        up, down = self.experts_up.to(bf), self.experts_down.to(bf)  # [E, 2h, d], [E, d, h]
        xs = _TokGather.apply(flat, order // self.k, inv, self.k)
        g, u = torch._grouped_mm(xs, up.transpose(1, 2), offs=offs).chunk(2, dim=-1)
        ys = torch._grouped_mm(F.silu(g) * u, down.transpose(1, 2), offs=offs)
        return _RowGather.apply(ys, inv, order, None)

    PAD_BUCKET = 256

    def _pad_plan(self, route):
        """Padded-slot layout for the bmm path: capacity C = largest segment rounded up to PAD_BUCKET (one host sync per
        fresh routing; the plan is cached with the route for the later loops). Returns (C, gather [E*C] token index for
        every slot (padding slots point at token 0 and are never read back), dest [T*k] slot of each token-major row)."""
        order, inv, offs, rows, cache = route
        if "pad" not in cache:
            bucket = self.PAD_BUCKET
            C = -(-int(rows.max()) // bucket) * bucket  # (a data-dependent int: needs capture_scalar_outputs under compile)
            N = order.numel()
            pos = torch.arange(N, device=order.device)
            se = torch.searchsorted(offs.long(), pos, right=True)  # expert of each sorted position
            dest_sorted = se * C + (pos - (offs.long() - rows)[se])
            gather = torch.zeros(self.n * C, dtype=order.dtype, device=order.device)
            gather[dest_sorted] = order // self.k
            dest = dest_sorted[inv]
            slot_row = torch.zeros(self.n * C, dtype=order.dtype, device=order.device)  # slot -> token-major row
            slot_row[dest] = torch.arange(N, device=order.device)
            used = torch.zeros(self.n * C, dtype=torch.bool, device=order.device)
            used[dest] = True
            cache["pad"] = (C, gather, dest, slot_row, used)
        return cache["pad"]

    def _padded(self, flat, route):
        """Same math with two batched matmuls over a [E, C, d] padded buffer (padding rows are computed
        and discarded; their gradients are zero)."""
        bf = torch.bfloat16
        C, gather, dest, slot_row, used = self._pad_plan(route)
        up, down = self.experts_up.to(bf), self.experts_down.to(bf)
        xs = _TokGather.apply(flat, gather, dest, self.k).view(self.n, C, -1)
        g, u = torch.bmm(xs, up.transpose(1, 2)).chunk(2, dim=-1)
        ys = torch.bmm(F.silu(g) * u, down.transpose(1, 2))
        return _RowGather.apply(ys.view(self.n * C, -1), dest, slot_row, used)

    def _compute(self, flat, route):
        if not self._use_grouped(flat) or self.impl == "looped":
            return self._looped(flat, route)
        return self._padded(flat, route) if self.impl == "padded" else self._grouped(flat, route)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Old checkpoints stored experts as a ModuleList (experts.{i}.up.weight / .down.weight): stack them."""
        k0 = f"{prefix}experts.0.up.weight"
        if k0 in state_dict:
            for name, new in (("up", "experts_up"), ("down", "experts_down")):
                state_dict[prefix + new] = torch.stack([state_dict.pop(f"{prefix}experts.{e}.{name}.weight") for e in range(self.n)])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def update_bias(self, load, u):
        """b_i += u * sign(mean_load - load_i); load [E] = this step's (token, slot) fractions (sums to 1). Differences
        within float roundoff of the uniform target (relative 1e-5) count as balanced."""
        d = 1.0 / self.n - load.to(self.route_bias)
        self.route_bias += u * torch.sign(torch.where(d.abs() <= 1e-5 / self.n, torch.zeros_like(d), d))

    @torch.no_grad()
    def revive(self, e, src, noise):
        """Copy expert ``src`` (and its router row) into ``e`` plus gaussian noise of ``noise`` x weight std."""
        for p in (self.experts_up, self.experts_down):
            ps = p[src]
            p[e].copy_(ps + noise * ps.std() * torch.randn_like(ps))
        r = self.router.weight
        r[e].copy_(r[src] + noise * r[src].std() * torch.randn_like(r[src]))

    def _dense(self, flat, B, L, fresh, valid):
        """Dense fast path (n_experts == 1, top-1, softmax gate): the gate is identically 1 and the router gets no
        gradient, so out = shared(x) + route_scale * expert_0(x) -- one dense SwiGLU of width ffn_hidden split in two
        halves. Skips routing, dispatch and the router (no z / balance loss); statistics report every valid token on
        expert 0 the first time (zeros on reuse), like the routed path."""
        routed = self.expert(0, flat)
        if self.route_scale != 1.0:
            routed = routed * self.route_scale
        out = self.shared(flat) + routed
        z0 = flat.new_zeros((), dtype=torch.float32)
        one = torch.ones(1, device=flat.device)
        vb = torch.ones(flat.shape[0], dtype=torch.bool, device=flat.device) if valid is None else valid.reshape(-1).bool()
        n = vb.sum().float()
        if fresh:
            stats = (z0, z0, n, n * one, n * one, z0, flat.shape[0] * one, n, n)
        else:
            stats = (z0, z0, z0, 0 * one, 0 * one, z0, 0 * one, z0, z0)
        ids = torch.zeros(B, L, dtype=torch.long, device=flat.device)
        return out.view(B, L, -1), ids, stats

    def forward(self, x, ids=None, valid=None):
        """Returns (out, ids, stats). ``stats`` = (lb, z, valid_n, assign[E], psum[E], ent_sum, rows[E], gate_sum, gate_max_sum) the first time
        a given ``ids`` tensor is seen (the routing decision, or the supplied forced ids); zeros when the routing is
        reused by a later loop. lb / z (aux losses) exist only for fresh routing. assign / psum / ent_sum are summed
        over valid tokens so that windows aggregate exactly; rows counts every dispatched row (padding included).
        With k > 1, assign counts each (token, chosen expert) pair 1/k so assign / valid_n sums to 1 over experts;
        gate_sum is the sum over tokens of the mean gate per chosen slot (always 1/k for sigmoid_norm); gate_max_sum the
        sum over tokens of the largest gate among the chosen slots (informative for sigmoid_norm); ids is [B, L, k].
        Sigmoid-family distributions are computed in log space (softmax of logsigmoid), so extreme logits stay finite.
        Inputs must be finite (the backbone's embeddings are): the ``valid`` mask only keeps statistics from non-finite
        values at padded rows (``torch.where``); it does not sanitize activations or make backward NaN-safe."""
        B, L, d = x.shape
        k, mode = self.k, self.gate_mode
        flat = x.reshape(-1, d)
        if self.n == 1 and k == 1 and mode == "softmax":
            return self._dense(flat, B, L, fresh=ids is None, valid=valid)
        vb = None if valid is None else valid.reshape(-1).bool()
        fresh = ids is None
        rin = flat
        if fresh and self.jitter > 0 and self.training:
            rin = flat * (1 + self.jitter * (2 * torch.rand_like(flat) - 1))
        logits = self.router(rin).float()
        if mode == "softmax":
            score = logits.softmax(-1)
            logs = None
        else:
            # Log space: raw sigmoid scores underflow to 0 for very negative logits, so every normalised quantity
            # (lb probabilities, entropy, sigmoid_norm gates) is derived from logsigmoid instead.
            logs = F.logsigmoid(logits)
            score = logits.sigmoid()
        if not fresh:
            key, ids = ids, ids.reshape(-1, k)  # forced / reused routing: the selection bias is not applied
        else:
            if self.balance == "bias":  # bias steers selection only; gates stay unbiased
                biased = logits if mode == "softmax" or self.bias_space == "logit" else score
                sel = biased + self.route_bias
            else:  # sigmoid is monotone: rank the logits (raw scores tie when saturated at 0 or 1)
                sel = score if mode == "softmax" else logits
            ids = sel.argmax(-1, keepdim=True) if k == 1 else sel.topk(k, dim=-1).indices  # [T, k]
        flat_ids = ids.reshape(-1)
        cached = None if fresh or self._cache is None or self._cache[0] is not key else self._cache[1]
        route = cached if cached is not None else self._route(flat_ids)
        if mode == "sigmoid_norm":  # softmax over the k selected log-scores == score_i / sum of selected scores
            gate = logs.gather(1, ids).softmax(-1)
        else:
            gate = score.gather(1, ids)  # [T, k]
        routed = self._compute(flat, route)
        routed = (gate.to(routed.dtype)[..., None] * routed.view(-1, k, d)).sum(1)
        if self.route_scale != 1.0:
            routed = routed * self.route_scale
        out = self.shared(flat) + routed
        z0 = flat.new_zeros((), dtype=torch.float32)
        stats = (z0, z0, z0, *(torch.zeros(self.n, device=x.device),) * 2, z0, torch.zeros(self.n, device=x.device), z0, z0)
        if cached is None:
            if vb is None:
                vb = torch.ones_like(gate[:, 0], dtype=torch.bool)
            n = vb.sum().float()  # statistics use where() (not multiplication) so non-finite padding cannot leak
            nn_ = n.clamp(min=1)
            # exact integer slot counts per expert (valid tokens only), divided once by k: sums to n, no [T, k, E] temporary
            icounts = torch.zeros(self.n, dtype=torch.long, device=x.device).scatter_add_(0, flat_ids, vb.repeat_interleave(k).long())
            counts = icounts.float() / k
            frac = counts / nn_
            if mode == "softmax":  # all-expert distribution: statistics branch only (not on reuse passes)
                probs, logp_all = score, logits.log_softmax(-1)
            else:
                logp_all = logs.log_softmax(-1)  # log of the normalised scores: "probability" for lb / monitoring
                probs = logp_all.exp()
            mean_p = torch.where(vb[:, None], probs, 0.0).sum(0) / nn_
            lb = self.n * (frac * mean_p).sum() if fresh else z0
            z = torch.where(vb, torch.logsumexp(logits, -1) ** 2, 0.0).sum() / nn_ if fresh else z0
            with torch.no_grad():
                p, g = probs.detach(), gate.detach()
                ent_sum = torch.where(vb, -(p * logp_all.detach()).sum(-1), 0.0).sum()
                stats = (lb, z, n.detach(), counts, torch.where(vb[:, None], p, 0.0).sum(0), ent_sum, route[3].float(),
                         torch.where(vb, g.mean(-1), 0.0).sum(), torch.where(vb, g.max(-1).values, 0.0).sum())
        out_ids = ids.view(B, L) if k == 1 else ids.view(B, L, k)
        if cached is None:  # later loops pass back this very tensor (fresh) or the forced one: same plan, no re-sort
            self._cache = (out_ids if fresh else key, route)
        return out.view(B, L, d), out_ids, stats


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
        return x + self.drop(y), ids, stats


    def forward_cached(self, x, cos, sin, previous, retain, mask):
        y, saved = self.attn.forward_cached(self.n1(x), cos, sin, previous, retain, mask)
        x = x + y
        return x + self.ffn(self.n2(x)), saved


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.prelude = nn.ModuleList(Block(cfg, False) for _ in range(cfg.n_prelude))
        self.core = nn.ModuleList(Block(cfg, cfg.core_ffn == "moe") for _ in range(cfg.n_core))
        self.coda = nn.ModuleList(Block(cfg, False) for _ in range(cfg.n_coda))
        self.loop_embed = nn.Embedding(cfg.n_loops, cfg.d_model)
        nn.init.normal_(self.loop_embed.weight, std=0.02)
        self.norm = nn.RMSNorm(cfg.d_model)

    def forward_cached(self, x, cache, retain):
        """Run a suffix for a dense model in eval mode, retaining the stable prefix of length retain."""
        cfg = self.cfg
        if self.training or cfg.moe:
            raise ValueError("cached forward requires a dense model in eval mode")
        start = 0 if cache is None else cache[0][0].size(2)
        stop = start + x.size(1)
        cos, sin = rope_tables(stop, cfg.d_model // cfg.n_heads, cfg.rope_base, x.device)
        cos, sin = cos[None, None, start:], sin[None, None, start:]
        mask = None
        if start and x.size(1) > 1:
            keys = torch.arange(stop, device=x.device)
            queries = torch.arange(start, stop, device=x.device)
            mask = keys[None, :] <= queries[:, None]

        saved = []

        def run(block, hidden):
            previous = None if cache is None else cache[len(saved)]
            hidden, kv = block.forward_cached(hidden, cos, sin, previous, retain, mask)
            saved.append(kv)
            return hidden

        for block in self.prelude:
            x = run(block, x)
        for loop in range(cfg.n_loops):
            x = x + self.loop_embed.weight[loop]
            for block in self.core:
                x = run(block, x)
        for block in self.coda:
            x = run(block, x)
        return self.norm(x), tuple(saved)

    def _run(self, block, *args):
        if self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, x, valid=None, forced_ids=None):
        """x [B, L, d]; valid bool [B, L] (for aux statistics); forced_ids long [n_core, B, L] ([n_core, B, L, k] for moe_top_k = k > 1) or None.

        Returns hidden [B, L, d], expert ids [n_core, B, L(, k)], aux {"lb", "z", "usage" [n_core, E]}.
        With ``core_ffn == "dense"``: (hidden, None, {}) and ``forced_ids`` must be None.
        """
        cfg = self.cfg
        if not cfg.moe and forced_ids is not None:
            raise ValueError("forced expert ids are not supported with core_ffn='dense'")
        cos, sin = rope_tables(x.shape[1], cfg.d_model // cfg.n_heads, cfg.rope_base, x.device)
        cos, sin = cos[None, None], sin[None, None]
        for blk in self.prelude:
            x = self._run(blk, x, cos, sin)
        if not cfg.moe:
            for loop in range(cfg.n_loops):
                x = x + self.loop_embed.weight[loop]
                for blk in self.core:
                    x = self._run(blk, x, cos, sin)
            for blk in self.coda:
                x = self._run(blk, x, cos, sin)
            return self.norm(x), None, {}
        ids = [None if forced_ids is None else forced_ids[j] for j in range(cfg.n_core)]
        for blk in self.core:
            blk.ffn._cache = None
        lbs, zs, st = [], [], []
        for loop in range(cfg.n_loops):
            x = x + self.loop_embed.weight[loop]
            for j, blk in enumerate(self.core):
                fresh = ids[j] is None
                x, ids_j, stats = self._run(blk, x, cos, sin, ids[j], valid)
                if fresh:  # first pass: routing decision (and its aux losses) happens here
                    ids[j] = ids_j
                    lbs.append(stats[0]), zs.append(stats[1])
                if loop == 0:  # statistics of the routing actually used (forced ids are reported, not optimised)
                    st.append(stats[2:])
        for blk in self.core:
            blk.ffn._cache = None
        for blk in self.coda:
            x = self._run(blk, x, cos, sin)
        zero = x.new_zeros((), dtype=torch.float32)
        valid_n, assign, psum, ent_sum, rows, gate_sum, gate_max_sum = (torch.stack(t) for t in zip(*st))
        aux = {"lb": torch.stack(lbs).mean() if lbs else zero,
               "z": torch.stack(zs).mean() if zs else zero,
               "usage": assign / valid_n.clamp(min=1)[:, None],
               # window-aggregable sums (see MoEFFN.forward): valid_n [n_core], assign / psum / rows [n_core, E]
               "valid_n": valid_n, "assign": assign, "psum": psum, "ent_sum": ent_sum, "rows": rows,
               "gate_sum": gate_sum, "gate_max_sum": gate_max_sum}
        return self.norm(x), torch.stack(ids), aux
