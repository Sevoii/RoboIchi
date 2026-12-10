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

from roboichi.model.actions import HEADS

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
    # Round format only (docs/plans/round_format_plan.md section 4): weight of each policy head's mean loss
    w_turn_action: float = 1.0
    w_discard: float = 1.0
    w_response: float = 1.0
    w_kan_select: float = 0.5
    w_discard_copy: float = 0.2
    w_call_red: float = 0.2
    # Round format: how each head's summed loss is normalised in the training total. "head": by the head's own decision
    # weight (each head is one full term; rare heads are noisy because their batch counts are small); "decisions": by
    # the weight of all policy decisions in the batch (every decision counts equally, as in the flat 46-way policy).
    # Per-head metrics (loss/<head>, acc_<head>) are per-head means in both modes.
    head_norm: str = "head"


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


def is_round(batch_or_out):
    """Round-format batches carry per-head weights (``dec_hw``), round-format model outputs a ``turn_action`` head."""
    return "dec_hw" in batch_or_out or "turn_action" in batch_or_out


def denominators(batch):
    """Normalisers of every loss term for one batch (python floats). Sum them over an accumulation window and pass
    the result to ``pretrain_loss(..., denoms=...)`` so that the window's gradient equals that of one combined batch."""
    w = batch["dec_weight"].float()
    n = len(w)
    tk, ta, tt = _next_targets(batch)
    if "dec_hw" in batch:  # round format: one denominator per policy head (sum of its decision weights) + the joint NLL
        hw = batch["dec_hw"].float().sum(0).tolist()
        heads = dict(zip(HEADS, hw))
    else:
        heads = {}
    return {**heads, "joint": float(w.clamp(min=0).sum()), "policy": float(w.sum()), "next_kind": float((tk != IGNORE).sum()), "next_actor": float((ta != IGNORE).sum()),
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
    cl = lambda k: max(d[k], 1e-6 if k == "policy" or k in HEADS or k == "joint" else 1.0)  # noqa: E731
    w = batch["dec_weight"].float()
    if is_round(out):
        return _round_loss(out, batch, cfg, hl, d, cl)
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


# ------------------------------------------------------------------------------------------------ round format
def _ce_rows(logits, target, legal, eps):
    """Per-row CE of a categorical head (target -1 / unusable rows give 0), argmax hit, and the legal-only smoothed CE."""
    valid = target >= 0
    lp = F.log_softmax(logits.float(), -1)
    ce = -lp.gather(1, target.clamp(min=0)[:, None])[:, 0]
    ce = torch.where(valid & torch.isfinite(ce), ce, 0.0)
    correct = (logits.argmax(-1) == target) & valid
    if eps <= 0:
        return ce, correct, ce
    uniform = -lp.masked_fill(~legal, 0.0).sum(-1) / legal.sum(-1).clamp(min=1)
    return ce, correct, (1.0 - eps) * ce + eps * torch.where(valid, uniform, 0.0)


def _bce_rows(logits, label, applies):
    """Per-row sum of the BCE over the applicable bits and whether all of them are predicted right. logits/label/applies [N, n]."""
    bce = F.binary_cross_entropy_with_logits(logits.float(), label.float(), reduction="none")
    right = (logits > 0) == label.bool()
    return (bce * applies).sum(-1), (right | ~applies).all(-1) & applies.any(-1)


def round_head_terms(out, batch, eps=0.0):
    """Per-decision NLL / hit / training loss of every round-format head (all [N], 0 where the head does not apply).

    Returns {head: (nll, correct, train_loss)} plus ``red_nll`` / ``tsumogiri_nll`` / ``call_nll`` pieces of the copy heads
    under the ``parts`` key (used by the joint NLL)."""
    from roboichi.model.model import expand_bits
    n_t = batch["dec_turn_t"].long()
    d_t = batch["dec_disc_t"].long()
    r_t = batch["dec_resp_t"].long()
    ks = batch["dec_kan_select"]
    k_t = torch.where(ks, batch["dec_target"].long(), -1)
    res = {}
    res["turn_action"] = _ce_rows(out["turn_action"], n_t, expand_bits(batch["dec_turn_m"], 5), eps)
    res["discard"] = _ce_rows(out["discard"], d_t, expand_bits(batch["dec_disc_m"], out["discard"].shape[-1]), eps)
    res["response"] = _ce_rows(out["response"], r_t, expand_bits(batch["dec_resp_m"], 7), eps)
    res["kan_select"] = _ce_rows(out["kan_select"], k_t, expand_bits(batch["dec_mask"], out["kan_select"].shape[-1]) & ks[:, None], eps)
    a = expand_bits(batch["dec_copy_a"], 4)
    lab = expand_bits(batch["dec_copy_t"], 4)
    copy_nll, copy_ok = _bce_rows(out["discard_copy"], lab, a)
    red_nll, _ = _bce_rows(out["discard_copy"][:, :3], lab[:, :3], a[:, :3])
    tsu_nll, _ = _bce_rows(out["discard_copy"][:, 3:], lab[:, 3:], a[:, 3:])
    res["discard_copy"] = (copy_nll, copy_ok, copy_nll)
    ci = batch["dec_call_i"].long()
    has = ci >= 0
    logit = out["call_red"].gather(1, ci.clamp(min=0)[:, None])
    call_nll, call_ok = _bce_rows(logit, batch["dec_call_t"].float()[:, None], has[:, None])
    res["call_red"] = (call_nll, call_ok, call_nll)
    return res, {"red": red_nll, "tsumogiri": tsu_nll}


def _round_loss(out, batch, cfg, hl, d, cl):
    """Total = sum_h w_h * (weighted mean loss of head h over its own decisions) + aux terms (plan section 4)."""
    if cfg.w_q > 0:
        raise NotImplementedError("round format: Q targets are not defined yet (w_q must be 0 in pretraining)")
    if not 0.0 <= cfg.label_smoothing < 1.0:
        raise ValueError(f"loss.label_smoothing must be in [0, 1), got {cfg.label_smoothing!r}")
    if cfg.head_norm not in ("head", "decisions"):
        raise ValueError(f"loss.head_norm must be 'head' or 'decisions', got {cfg.head_norm!r}")
    hw = batch["dec_hw"].float()
    wf = batch["dec_weight"].float().clamp(min=0)
    heads, parts = round_head_terms(out, batch, cfg.label_smoothing)
    terms, total = {}, 0.0
    for i, name in enumerate(HEADS):
        nll, correct, train = heads[name]
        w = hw[:, i]
        pos = w > 0
        terms[name] = torch.where(pos, nll, 0.0).mul(w).sum() / cl(name)
        terms[f"acc_{name}"] = (w * (correct & pos)).sum() / cl(name)
        loss_h = torch.where(pos, train, 0.0).mul(w).sum() / cl(name if cfg.head_norm == "head" else "joint")
        if cfg.label_smoothing > 0:
            terms[f"{name}_smooth"] = loss_h
        total = total + getattr(cfg, f"w_{name}") * loss_h
    # joint NLL of the full action under the flat decision weights: sum of the factored log-likelihoods that the old
    # 46-way policy covers (turn_action + discard + red choice, response, kan select); copy / call_red extras separate
    flat_nll = sum(torch.where(wf > 0, heads[h][0], 0.0) for h in ("turn_action", "discard", "response", "kan_select"))
    red = torch.where(wf > 0, parts["red"], 0.0)
    extra = torch.where(wf > 0, parts["tsumogiri"] + heads["call_red"][0], 0.0)
    terms["joint_nll"] = ((flat_nll + red) * wf).sum() / cl("joint")
    terms["joint_nll_full"] = ((flat_nll + red + extra) * wf).sum() / cl("joint")
    terms["policy"] = total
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
    ntok = batch["attention_mask"].sum()
    if "lb" in out:
        terms["lb"], terms["z"] = out["lb"] * ntok / cl("tokens"), out["z"] * ntok / cl("tokens")
    for k in ("next_kind", "next_actor", "next_tile", "tenpai", "waits", "shanten", "outcome", "lb", "z"):
        if k in terms and getattr(cfg, f"w_{k}"):
            total = total + getattr(cfg, f"w_{k}") * terms[k]
    return total, {k: v.detach() for k, v in terms.items()}, {"heads": {k: (v[0].detach(), v[1]) for k, v in heads.items()}}


@torch.no_grad()
def round_rates(out, batch):
    """Counts for the riichi / call / pass rates (model vs human) over decisions that offer the choice."""
    from roboichi.model.model import expand_bits
    turn_m, resp_m = expand_bits(batch["dec_turn_m"], 5), expand_bits(batch["dec_resp_m"], 7)
    n_t, r_t = batch["dec_turn_t"].long(), batch["dec_resp_t"].long()
    tp, rp = out["turn_action"].argmax(-1), out["response"].argmax(-1)
    riichi = turn_m[:, 1] & (n_t >= 0)
    n_opts = resp_m.sum(-1)
    call_legal = resp_m[:, 1:6].any(-1) & (r_t >= 0)
    multi = (n_opts >= 2) & (r_t >= 0)
    is_call = lambda x: (x >= 1) & (x <= 5)  # noqa: E731
    c = lambda m: float(m.sum())  # noqa: E731
    return {"riichi_n": c(riichi), "riichi_pred": c(riichi & (tp == 1)), "riichi_human": c(riichi & (n_t == 1)),
            "call_n": c(call_legal), "call_pred": c(call_legal & is_call(rp)), "call_human": c(call_legal & is_call(r_t)),
            "pass_n": c(multi), "pass_pred": c(multi & (rp == 0)), "pass_human": c(multi & (r_t == 0))}
