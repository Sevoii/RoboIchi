# SPDX-License-Identifier: Apache-2.0
"""BatchedMuon: torch.optim.Muon (torch 2.10) with the Newton-Schulz step batched across same-shape matrices.

The math follows torch/optim/_muon.py (BSD-licensed, itself derived from Keller Jordan's Muon): momentum lerp,
optional Nesterov, quintic Newton-Schulz in bfloat16 (transposing tall matrices), decoupled weight decay and the
"original" / "match_rms_adamw" lr adjustment. 3-D parameters (stacked MoE experts [E, m, n]) are treated as E independent m x n
matrices: identical math to E separate 2-D parameters (per-matrix transpose rule, lr adjustment and normalisation). The only change is that within each param group the updates of all
parameters sharing (shape, dtype, device) are stacked and orthogonalised with batched matmuls, instead of one
serial Newton-Schulz per matrix (MoE experts are many small same-shape matrices). State layout is identical to
torch's (state[p]["momentum_buffer"]), so state_dicts are interchangeable.
"""
import math

import torch
from torch.optim import Muon
from torch.optim._muon import muon as _torch_muon


def _batched_newton_schulz(x, ns_coefficients, ns_steps, eps):
    """x: [B, m, n] float tensor -> orthogonalised [B, m, n] (bfloat16), same as torch's per-matrix routine."""
    if ns_steps >= 100:
        raise ValueError("Number of steps must be less than 100 for computational efficiency")
    a, b, c = ns_coefficients
    y = x.bfloat16()
    tall = x.size(1) > x.size(2)
    if tall:
        y = y.transpose(1, 2)
    y.div_(torch.linalg.vector_norm(y, dim=(1, 2), keepdim=True).clamp(min=eps))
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
    """workspace_mib caps the stacked fp32 input of one batched chunk (NS intermediates are ~bf16 multiples of it).
    It is an attribute, not a param-group key, so state_dict()/param_groups stay identical to torch's."""

    def __init__(self, params, lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True,
                 ns_coefficients=(3.4445, -4.7750, 2.0315), eps=1e-7, ns_steps=5, adjust_lr_fn=None, *, workspace_mib=16):
        # Same constructor checks and defaults as torch's Muon, except that 3-D params (stacks of matrices) are allowed:
        # torch's __init__ would reject them, so it is bypassed and Optimizer.__init__ called directly.
        if isinstance(lr, torch.Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if not 0.0 <= lr:
            raise ValueError(f"Learning rate should be >= 0 but is: {lr}")
        if not 0.0 <= momentum:
            raise ValueError(f"momentum should be >= 0 but is: {momentum}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"weight decay should be >= 0 but is: {weight_decay}")
        if adjust_lr_fn is not None and adjust_lr_fn not in ("original", "match_rms_adamw"):
            raise ValueError(f"Adjust learning rate function {adjust_lr_fn} is not supported")
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_coefficients=ns_coefficients, eps=eps, ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn)
        torch.optim.Optimizer.__init__(self, params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim not in (2, 3):
                    raise ValueError(f"Muon only supports 2D (or stacked 3D) parameters whereas we found a parameter with size: {p.size()}")
        self.workspace_bytes = int(workspace_mib * 2**20)

    @staticmethod
    def _validate(group, params, grads):
        if len(group["ns_coefficients"]) != 3:
            raise ValueError("Coefficients must be a tuple of exactly 3 values")
        ns = group["ns_steps"]
        if isinstance(ns, bool) or not isinstance(ns, int):
            raise ValueError(f"ns_steps must be an integer, got {ns!r}")
        if ns >= 100:
            raise ValueError("Number of steps must be less than 100 for computational efficiency")
        for p, g in zip(params, grads):
            if torch.is_complex(p):
                raise RuntimeError("Muon does not support complex parameters")
            if g.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients")
            if p.ndim not in (2, 3) or g.ndim != p.ndim:
                raise ValueError(f"Muon only supports 2D parameters (or 3D: a batch of matrices along dim 0, "
                                 f"orthogonalised separately) whereas we found a parameter with size: {p.size()}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params, grads = [], []
            for p in group["params"]:
                if p.grad is not None:
                    params.append(p)
                    grads.append(p.grad)
            if not params:
                continue
            self._validate(group, params, grads)  # before any state creation or mutation
            lr, wd, mom, nesterov = group["lr"], group["weight_decay"], group["momentum"], group["nesterov"]
            if isinstance(lr, torch.Tensor):
                lr = float(lr)
            bufs = []
            for p in params:
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                bufs.append(state["momentum_buffer"])

            # Non-fp32 params without Nesterov: upstream's NS aliases the momentum buffer (bf16 cast is a no-op and
            # the in-place norm division rewrites the buffer), so reproduce it by delegating to torch's own step.
            # Zero-element matrices also take the serial path (nothing to batch; torch handles them).
            # 3-D params are handled as stacks of matrices: [E, m, n] -> (E, m, n) unit views; 2-D as (1, m, n).
            ok = [p.numel() > 0 and (p.dtype == torch.float32 or nesterov) for p in params]
            fast = [i for i in range(len(params)) if ok[i]]
            slow = [i for i in range(len(params)) if not ok[i]]
            if slow:
                sp, sg, sb = [], [], []
                for i in slow:
                    for t, view in ((sp, params[i]), (sg, grads[i]), (sb, bufs[i])):
                        t.extend(view.unbind(0) if params[i].ndim == 3 else [view])
                _torch_muon(sp, sg, sb,
                            lr=lr, weight_decay=wd, momentum=mom, nesterov=nesterov,
                            ns_coefficients=group["ns_coefficients"], ns_steps=group["ns_steps"], eps=group["eps"],
                            adjust_lr_fn=group["adjust_lr_fn"], has_complex=False)

            buckets = {}
            for i in fast:
                buckets.setdefault((tuple(params[i].shape[-2:]), params[i].dtype, params[i].device), []).append(i)
            for (shape, dtype, _), idx in buckets.items():
                # Budget is in bytes of the staged tensor (its real element size). A single matrix larger than the
                # budget still gets its own chunk (cap >= 1), i.e. its own workspace. Stacked params are split along
                # dim 0 into pieces of at most `cap` matrices.
                cap = max(1, self.workspace_bytes // (torch.empty((), dtype=dtype).element_size() * shape[0] * shape[1]))
                alpha = -_adjusted_lr(lr, group["adjust_lr_fn"], shape)
                units = []  # (param index, lo, hi): matrices [lo, hi) of that param
                for i in idx:
                    n = params[i].numel() // (shape[0] * shape[1])
                    units.extend((i, lo, min(lo + cap, n)) for lo in range(0, n, cap))
                chunks, cur, cnt = [], [], 0
                for u in units:
                    sz = u[2] - u[1]
                    if cur and cnt + sz > cap:
                        chunks.append(cur)
                        cur, cnt = [], 0
                    cur.append(u)
                    cnt += sz
                if cur:
                    chunks.append(cur)
                for ch in chunks:
                    def views(ts):
                        return [ts[i].view(-1, *shape)[lo:hi] for i, lo, hi in ch]
                    cp, cg, cb = views(params), views(grads), views(bufs)
                    total = sum(hi - lo for _, lo, hi in ch)
                    torch._foreach_lerp_(cb, cg, 1 - mom)
                    x = torch.empty((total, *shape), dtype=dtype, device=cp[0].device)  # staged in place: no extra update list
                    xs = list(x.split([hi - lo for _, lo, hi in ch]))
                    torch._foreach_copy_(xs, cg if nesterov else cb)
                    if nesterov:
                        torch._foreach_lerp_(xs, cb, mom)  # grad.lerp(buf, mom)
                    del xs
                    out = _batched_newton_schulz(x, group["ns_coefficients"], group["ns_steps"], group["eps"])
                    del x
                    torch._foreach_mul_(cp, 1 - lr * wd)
                    torch._foreach_add_(cp, list(out.split([hi - lo for _, lo, hi in ch])), alpha=alpha)
        return loss
