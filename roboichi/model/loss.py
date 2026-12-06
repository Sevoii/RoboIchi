# SPDX-License-Identifier: Apache-2.0
"""M4: pretraining loss.

L = sum(w * CE_policy)/sum(w) + sum_k w_k L_aux_k + w_lb L_balance + w_z L_z   (+ w_q * L_q, off by default)
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .embed import CATEGORICAL, NONE

IGNORE = -100


@dataclass
class LossConfig:
    w_next_kind: float = 0.05
    w_next_actor: float = 0.02
    w_next_tile: float = 0.02
    w_tenpai: float = 0.05
    w_waits: float = 0.05
    w_shanten: float = 0.05
    w_outcome: float = 0.05
    w_lb: float = 0.01
    w_z: float = 0.001
    w_q: float = 0.0
    q_target_key: str = "dec_q_target"  # absent in pretraining; only read when w_q > 0


def policy_terms(out, batch):
    """Per-decision CE (46-way or 34-way for kan-select rows) and argmax correctness. Returns (ce[N], correct[N])."""
    ks = batch["dec_kan_select"]
    target = batch["dec_target"]
    pol_t = torch.where(ks, 0, target)
    kan_t = torch.where(ks, target, 0)
    # Rows the other head does not own can be all -inf (NaN grads): neutralise them before log_softmax.
    pol = out["policy"].masked_fill(ks[:, None], 0.0)
    kan = out["kan_select"].masked_fill(~ks[:, None], 0.0)
    ce_pol = -F.log_softmax(pol, -1).gather(1, pol_t[:, None])[:, 0]
    ce_kan = -F.log_softmax(kan, -1).gather(1, kan_t[:, None])[:, 0]
    ce = torch.where(ks, ce_kan, ce_pol)
    pred = torch.where(ks, kan.argmax(-1), pol.argmax(-1))
    return ce, pred == target


def _next_targets(batch):
    """Next-token targets for positions t (target = token t+1); ignore at decision positions, pads, hidden fields."""
    kind, actor, tile = (batch[k].long() for k in ("kind", "actor", "tile"))
    valid = batch["attention_mask"]
    nxt_valid = torch.zeros_like(valid)
    nxt_valid[:, :-1] = valid[:, 1:]
    use = valid & nxt_valid
    use[batch["dec_batch"], batch["dec_pos"]] = False

    def shift(x):
        y = torch.full_like(x, NONE)
        y[:, :-1] = x[:, 1:]
        return y

    t_kind, t_actor, t_tile = shift(kind), shift(actor), shift(tile)
    t_kind = torch.where(use & (t_kind < CATEGORICAL["kind"]), t_kind, IGNORE)
    t_actor = torch.where(use & (t_actor < CATEGORICAL["actor"]), t_actor, IGNORE)
    t_tile = torch.where(use & (t_tile < 37), t_tile, IGNORE)
    return t_kind, t_actor, t_tile


def _mean_ce(logits, target):
    keep = target != IGNORE
    if not keep.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[keep].float(), target[keep])


def pretrain_loss(out, batch, cfg: LossConfig, hl=None):
    """Returns (total, terms dict of detached floats-as-tensors, extras dict with per-decision tensors)."""
    w = batch["dec_weight"].float()
    ce, correct = policy_terms(out, batch)
    wsum = w.sum().clamp(min=1e-6)
    policy = torch.where(w > 0, ce, 0.0).mul(w).sum() / wsum  # weight-0 rows never contribute (even if inf)
    terms = {"policy": policy}

    if any(getattr(cfg, k) for k in ("w_next_kind", "w_next_actor", "w_next_tile")) and "next" in out:
        tk, ta, tt = _next_targets(batch)
        terms["next_kind"] = _mean_ce(out["next"]["kind"], tk)
        terms["next_actor"] = _mean_ce(out["next"]["actor"], ta)
        terms["next_tile"] = _mean_ce(out["next"]["tile"], tt)
    tenpai = batch["aux_opp_tenpai"].float()
    terms["tenpai"] = F.binary_cross_entropy_with_logits(out["tenpai"].float(), tenpai)
    wb = F.binary_cross_entropy_with_logits(out["waits"].float(), batch["aux_waits"].float(), reduction="none").mean(-1)
    terms["waits"] = (wb * tenpai).sum() / tenpai.sum().clamp(min=1)
    sh = (batch["aux_shanten"].long() + 1).clamp(0, out["shanten"].shape[-1] - 1)
    terms["shanten"] = F.cross_entropy(out["shanten"].float(), sh)
    terms["outcome"] = F.cross_entropy(out["outcome"].float(), batch["aux_outcome"].long())
    terms["lb"], terms["z"] = out["lb"], out["z"]

    total = policy + sum(getattr(cfg, f"w_{k}") * terms[k] for k in
                         ("next_kind", "next_actor", "next_tile", "tenpai", "waits", "shanten", "outcome", "lb", "z")
                         if k in terms)
    if cfg.w_q > 0:
        qt = batch[cfg.q_target_key]  # [N] return of the taken action
        q = out["q_logits"].gather(1, batch["dec_target"][:, None, None].expand(-1, 1, out["q_logits"].shape[-1]))[:, 0]
        terms["q"] = (hl.loss(q, qt) * (w > 0)).sum() / (w > 0).sum().clamp(min=1)
        total = total + cfg.w_q * terms["q"]
    return total, {k: v.detach() for k, v in terms.items()}, {"ce": ce.detach(), "correct": correct}
