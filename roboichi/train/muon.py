# SPDX-License-Identifier: Apache-2.0
"""BatchedMuon: torch.optim.Muon (torch 2.10) with the Newton-Schulz step batched across same-shape matrices.

The math follows torch/optim/_muon.py (BSD-licensed, itself derived from Keller Jordan's Muon): momentum lerp,
optional Nesterov, quintic Newton-Schulz in bfloat16 (transposing tall matrices), decoupled weight decay and the
"original" / "match_rms_adamw" lr adjustment. The only change is that within each param group the updates of all
parameters sharing (shape, dtype, device) are stacked and orthogonalised with batched matmuls, instead of one
serial Newton-Schulz per matrix (MoE experts are many small same-shape matrices). State layout is identical to
torch's (state[p]["momentum_buffer"]), so state_dicts are interchangeable.
"""
import math

import torch
from torch.optim import Muon


def _batched_newton_schulz(x, ns_coefficients, ns_steps, eps):
    """x: [B, m, n] float tensor -> orthogonalised [B, m, n] (bfloat16), same as torch's per-matrix routine."""
    if ns_steps >= 100:
        raise ValueError("Number of steps must be less than 100 for computational efficiency")
    a, b, c = ns_coefficients
    y = x.bfloat16()
    tall = x.size(1) > x.size(2)
    if tall:
        y = y.transpose(1, 2)
    y = y / torch.linalg.vector_norm(y, dim=(1, 2), keepdim=True).clamp(min=eps)
    for _ in range(ns_steps):
        gram = torch.bmm(y, y.transpose(1, 2))
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        y = torch.baddbmm(y, gram_update, y, beta=a)
    return y.transpose(1, 2) if tall else y


def _adjusted_lr(lr, adjust_lr_fn, shape):
    A, B = shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        return lr * math.sqrt(max(1, A / B))
    if adjust_lr_fn == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(A, B))
    return lr


class BatchedMuon(Muon):
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params, grads, bufs = [], [], []
            for p in group["params"]:
                if p.grad is None:
                    continue
                if torch.is_complex(p):
                    raise RuntimeError("Muon does not support complex parameters")
                if p.grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                params.append(p)
                grads.append(p.grad)
                bufs.append(state["momentum_buffer"])
            if not params:
                continue
            lr, wd, mom = group["lr"], group["weight_decay"], group["momentum"]
            if isinstance(lr, torch.Tensor):
                lr = float(lr)
            torch._foreach_lerp_(bufs, grads, 1 - mom)
            updates = torch._foreach_lerp(grads, bufs, mom) if group["nesterov"] else bufs
            torch._foreach_mul_(params, 1 - lr * wd)

            buckets = {}
            for i, p in enumerate(params):
                buckets.setdefault((tuple(p.shape), p.dtype, p.device), []).append(i)
            for (shape, dtype, _), idx in buckets.items():
                x = torch.stack([updates[i] for i in idx]) if len(idx) > 1 else updates[idx[0]].unsqueeze(0)
                out = _batched_newton_schulz(x, group["ns_coefficients"], group["ns_steps"], group["eps"])
                torch._foreach_add_([params[i] for i in idx], list(out.to(dtype).unbind(0)),
                                    alpha=-_adjusted_lr(lr, group["adjust_lr_fn"], shape))
        return loss
