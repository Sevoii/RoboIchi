# SPDX-License-Identifier: Apache-2.0
"""M4: pretraining loss.

L = sum(w * CE_policy)/sum(w) + sum_k w_k L_aux_k + w_lb L_balance + w_z L_z   (+ w_q * L_q, off by default)

Accumulation: with ``denoms`` summed over a window, the policy / aux / z terms of a window equal those of one
combined batch. The Switch load-balance term is NOT additive (a product of per-batch routing fractions and mean
probabilities): over a window it is the token-weighted mean of per-micro-batch penalties, so combined-batch
equivalence holds only with w_lb = 0.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from riichienv_ext import KINDS

from roboichi.data.pretrain import expand_dec_mask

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
    label_smoothing: float = 0.0  # eps: policy / kan-select target = (1-eps) on the human action + eps/|legal| on every legal action


def policy_terms_ex(out, batch, eps=0.0):
    """One pass over both heads: (ce[N], correct[N], ce_smooth[N] or None).

    ce: per-decision CE (46-way policy, or 34-way for kan-select rows) against the human action. correct: argmax hit.
    ce_smooth (only when eps > 0) is the CE against the label-smoothed target, smoothing over LEGAL actions only:
    target = (1-eps) * onehot(action) + eps / |legal| * 1[legal], i.e. CE_s = (1-eps) * CE + eps * mean_{a legal}(-log p_a).
    Illegal actions get exactly 0 target mass. The log-softmaxes (and the argmax) are computed once and shared by
    the hard and the smoothed term.
    """
    ks = batch["dec_kan_select"]
    target = batch["dec_target"]
    pol_t = torch.where(ks, 0, target)
    kan_t = torch.where(ks, target, 0)
    # Rows the other head does not own can be all -inf (NaN grads): neutralise them before log_softmax.
    pol = out["policy"].masked_fill(ks[:, None], 0.0)
    kan = out["kan_select"].masked_fill(~ks[:, None], 0.0)
    lp_pol, lp_kan = F.log_softmax(pol, -1), F.log_softmax(kan, -1)
    ce = torch.where(ks, -lp_kan.gather(1, kan_t[:, None])[:, 0], -lp_pol.gather(1, pol_t[:, None])[:, 0])
    pred = torch.where(ks, kan.argmax(-1), pol.argmax(-1))
    ce_s = None
    if eps > 0:
        bits = expand_dec_mask(batch["dec_mask"])
        n_pol, n_kan = pol.shape[-1], kan.shape[-1]
        uni_pol = -lp_pol.masked_fill(~bits[:, :n_pol], 0.0).sum(-1) / bits[:, :n_pol].sum(-1).clamp(min=1)
        uni_kan = -lp_kan.masked_fill(~bits[:, :n_kan], 0.0).sum(-1) / bits[:, :n_kan].sum(-1).clamp(min=1)
        ce_s = (1.0 - eps) * ce + eps * torch.where(ks, uni_kan, uni_pol)
    return ce, pred == target, ce_s


def policy_terms(out, batch):
    """Per-decision CE (46-way or 34-way for kan-select rows) and argmax correctness. Returns (ce[N], correct[N])."""
    ce, correct, _ = policy_terms_ex(out, batch)
    return ce, correct


def smoothed_policy_ce(out, batch, eps):
    """Per-decision CE against the legal-only label-smoothed target (unweighted); see ``policy_terms_ex``."""
    return policy_terms_ex(out, batch, eps)[2] if eps > 0 else policy_terms_ex(out, batch)[0]


ACT_MIN, ACT_MAX = KINDS["ACT_DISCARD"], KINDS["ACT_PASS"]  # contiguous action-token kinds


def _next_targets(batch):
    """Next-token targets for source positions t (target = token t+1).

    Sources are non-action tokens only (kind outside the tokenizer's ACT_* range); padding and hidden (255)
    target fields are ignored.
    """
    kind, actor, tile = (batch[k].long() for k in ("kind", "actor", "tile"))
    valid = batch["attention_mask"]
    nxt_valid = torch.zeros_like(valid)
    nxt_valid[:, :-1] = valid[:, 1:]
    use = valid & nxt_valid & ~((kind >= ACT_MIN) & (kind <= ACT_MAX))

    def shift(x):
        y = torch.full_like(x, NONE)
        y[:, :-1] = x[:, 1:]
        return y

    t_kind, t_actor, t_tile = shift(kind), shift(actor), shift(tile)
    t_kind = torch.where(use & (t_kind < CATEGORICAL["kind"]), t_kind, IGNORE)
    t_actor = torch.where(use & (t_actor < CATEGORICAL["actor"]), t_actor, IGNORE)
    t_tile = torch.where(use & (t_tile < 37), t_tile, IGNORE)
    return t_kind, t_actor, t_tile


def _sum_ce(logits, target):
    # ignore_index keeps this free of host syncs (no boolean-mask indexing); all-ignored -> exact 0 with a graph
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=IGNORE, reduction="sum")


def denominators(batch):
    """Normalisers of every loss term for one batch (python floats). Sum them over an accumulation window and pass
    the result to ``pretrain_loss(..., denoms=...)`` so that the window's gradient equals that of one combined batch."""
    w = batch["dec_weight"].float()
    n = len(w)
    tk, ta, tt = _next_targets(batch)
    return {"policy": float(w.sum()), "next_kind": float((tk != IGNORE).sum()), "next_actor": float((ta != IGNORE).sum()),
            "next_tile": float((tt != IGNORE).sum()), "tenpai": 3.0 * n,
            "waits": float(batch["aux_opp_tenpai"].float().sum()), "shanten": float(n), "outcome": float(n),
            "tokens": float(batch["attention_mask"].sum()), "q": float((w > 0).sum())}


def add_denoms(a, b):
    return {k: a.get(k, 0.0) + b[k] for k in b}


def pretrain_loss(out, batch, cfg: LossConfig, hl=None, denoms=None):
    """Returns (total, terms dict of detached values, extras dict with per-decision tensors).

    Every term is (sum over this batch) / denominator, with denominators from ``denoms`` (accumulation window)
    or from this batch alone.
    """
    d = denoms or denominators(batch)
    cl = lambda k: max(d[k], 1e-6 if k == "policy" else 1.0)  # noqa: E731
    w = batch["dec_weight"].float()
    ce, correct, ce_s = policy_terms_ex(out, batch, cfg.label_smoothing if 0.0 <= cfg.label_smoothing < 1.0 else 0.0)
    terms = {"policy": torch.where(w > 0, ce, 0.0).mul(w).sum() / cl("policy")}  # weight-0 rows never contribute
    # "policy" is always the unsmoothed NLL (comparable across runs); with label smoothing the smoothed loss is
    # logged as "policy_smooth" and is what the total optimises.
    if not 0.0 <= cfg.label_smoothing < 1.0:
        raise ValueError(f"loss.label_smoothing must be in [0, 1), got {cfg.label_smoothing!r}")
    pol_train = terms["policy"]
    if cfg.label_smoothing > 0:
        pol_train = terms["policy_smooth"] = torch.where(w > 0, ce_s, 0.0).mul(w).sum() / cl("policy")

    if any(getattr(cfg, k) for k in ("w_next_kind", "w_next_actor", "w_next_tile")) and "next" in out:
        tk, ta, tt = _next_targets(batch)
        terms["next_kind"] = _sum_ce(out["next"]["kind"], tk) / cl("next_kind")
        terms["next_actor"] = _sum_ce(out["next"]["actor"], ta) / cl("next_actor")
        terms["next_tile"] = _sum_ce(out["next"]["tile"], tt) / cl("next_tile")
    tenpai = batch["aux_opp_tenpai"].float()
    terms["tenpai"] = F.binary_cross_entropy_with_logits(out["tenpai"].float(), tenpai, reduction="sum") / cl("tenpai")
    wb = F.binary_cross_entropy_with_logits(out["waits"].float(), batch["aux_waits"].float(), reduction="none").mean(-1)
    terms["waits"] = (wb * tenpai).sum() / cl("waits")
    sh = (batch["aux_shanten"].long() + 1).clamp(0, out["shanten"].shape[-1] - 1)
    terms["shanten"] = F.cross_entropy(out["shanten"].float(), sh, reduction="sum") / cl("shanten")
    terms["outcome"] = F.cross_entropy(out["outcome"].float(), batch["aux_outcome"].long(), reduction="sum") / cl("outcome")
    ntok = batch["attention_mask"].sum()  # device scalar: no host sync
    if "lb" in out:  # absent with a dense core
        terms["lb"], terms["z"] = out["lb"] * ntok / cl("tokens"), out["z"] * ntok / cl("tokens")

    total = pol_train + sum(getattr(cfg, f"w_{k}") * terms[k] for k in
                                  ("next_kind", "next_actor", "next_tile", "tenpai", "waits", "shanten", "outcome",
                                   "lb", "z") if k in terms)
    if cfg.w_q > 0:
        qt = batch[cfg.q_target_key]  # [N] return of the taken action
        q = out["q_logits"].gather(1, batch["dec_target"][:, None, None].expand(-1, 1, out["q_logits"].shape[-1]))[:, 0]
        terms["q"] = (hl.loss(q, qt) * (w > 0)).sum() / cl("q")
        total = total + cfg.w_q * terms["q"]
    return total, {k: v.detach() for k, v in terms.items()}, {"ce": ce.detach(), "correct": correct}
