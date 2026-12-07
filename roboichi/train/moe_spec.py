# SPDX-License-Identifier: Apache-2.0
"""Expert-specialization metrics: mutual information between the routed expert and token kind / decision class.

Counts are accumulated on the device (``SpecCounts.add``) and transferred once (``SpecCounts.result``).
"""

import torch

from riichienv_ext import KINDS

N_KINDS = max(KINDS.values()) + 1
KIND_NAMES = {v: k for k, v in KINDS.items()}
# dec_class bits: 0 FORCED, 1 ALL_LAST, 2 CALL, 3 RIICHI, 4 PUSH_FOLD, 5 NEAR_TENPAI, 6 EXTRA.
# Primary class priority: FORCED, CALL, RIICHI, PUSH_FOLD, NEAR_TENPAI, ALL_LAST, else EASY.
DEC_NAMES = ("FORCED", "CALL", "RIICHI", "PUSH_FOLD", "NEAR_TENPAI", "ALL_LAST", "EASY")
_PRIORITY_BITS = (0, 2, 3, 4, 5, 1)  # in DEC_NAMES order (EASY = index 6)


def primary_class(dec_class):
    """dec_class bitmask [N] -> index into DEC_NAMES [N]."""
    c = dec_class.long()
    out = torch.full_like(c, len(DEC_NAMES) - 1)
    for i in reversed(range(len(_PRIORITY_BITS))):  # earlier priority overrides later
        out = torch.where(((c >> _PRIORITY_BITS[i]) & 1).bool(), torch.full_like(c, i), out)
    return out


def joint_counts(ids, label, weight, n_experts, n_labels):
    """ids/label/weight same shape -> float counts [n_experts, n_labels] (weight 0 rows ignored)."""
    ids, label = ids.reshape(-1).long(), label.reshape(-1).long().clamp(0, n_labels - 1)
    w = weight.reshape(-1).float()
    flat = torch.zeros(n_experts * n_labels, device=ids.device)
    flat.index_add_(0, ids * n_labels + label, w)
    return flat.view(n_experts, n_labels)


def mutual_info(counts):
    """counts [E, K] -> (I(expert; label) in nats, H(expert)). Works on the last two dims ([C, E, K] too)."""
    c = counts.double()
    n = c.sum((-2, -1), keepdim=True).clamp(min=1e-12)
    p = c / n
    pe, pk = p.sum(-1, keepdim=True), p.sum(-2, keepdim=True)
    ratio = p / (pe * pk).clamp(min=1e-300)
    mi = (p * torch.where(p > 0, ratio.log(), torch.zeros_like(p))).sum((-2, -1))
    he = -(pe * torch.where(pe > 0, pe.log(), torch.zeros_like(pe))).sum((-2, -1)).reshape(mi.shape)
    return mi, he


def top_kinds(counts, k=3):
    """Per expert, top-k kinds by lift P(kind|expert)/P(kind): list over experts of [(kind_id, lift), ...]."""
    c = counts.double()
    pk = c.sum(0) / c.sum().clamp(min=1e-12)
    pk_e = c / c.sum(1, keepdim=True).clamp(min=1e-12)
    lift = torch.where(pk > 0, pk_e / pk.clamp(min=1e-12), torch.zeros_like(pk_e))
    vals, idx = lift.topk(min(k, c.shape[1]), dim=1)
    return [[(int(i), float(v)) for i, v in zip(ir, vr) if c[e].sum() > 0] for e, (ir, vr) in enumerate(zip(idx, vals))]


class SpecCounts:
    """Device accumulators over the validation set, per core block: kind [C, E, K], dec [C, E, D], gate sums."""

    def __init__(self, n_core, n_experts, device):
        self.E = n_experts
        self.kind = torch.zeros(n_core, n_experts, N_KINDS, device=device)
        self.dec = torch.zeros(n_core, n_experts, len(DEC_NAMES), device=device)
        self.gate = torch.zeros(n_core, device=device)
        self.gate_max = torch.zeros(n_core, device=device)
        self.n = torch.zeros(n_core, device=device)

    @torch.no_grad()
    def add(self, out, batch):
        ids = out["experts"]  # [C, B, L] (k = 1) or [C, B, L, k]: every chosen (token, expert) pair counts 1/k
        k = ids.shape[-1] if ids.dim() == 4 else 1
        valid = batch["attention_mask"].bool()
        cls = primary_class(batch["dec_class"])
        db, dp = batch["dec_batch"], batch["dec_pos"]
        kind, w_tok, w_dec = batch["kind"], valid.float() / k, torch.ones_like(cls, dtype=torch.float32) / k
        if k > 1:
            kind, w_tok, cls = (t[..., None].expand(*t.shape, k) for t in (kind, w_tok, cls))
            w_dec = w_dec[:, None].expand(-1, k)
        for c in range(ids.shape[0]):
            self.kind[c] += joint_counts(ids[c], kind, w_tok, self.E, N_KINDS)
            self.dec[c] += joint_counts(ids[c][db, dp], cls, w_dec, self.E, len(DEC_NAMES))
        self.gate += out["gate_sum"].float()
        if "gate_max_sum" in out:
            self.gate_max += out["gate_max_sum"].float()
        self.n += out["valid_n"].float()

    def result(self):
        """One device->host transfer; returns the val/ metric dict."""
        kind, dec, gate, n, gmax = (t.cpu() for t in (self.kind, self.dec, self.gate, self.n, self.gate_max))
        mi_k, h_k = mutual_info(kind)
        mi_d, _ = mutual_info(dec)
        rec = {"val/moe_mi_kind": [round(float(x), 5) for x in mi_k],
               "val/moe_mi_kind_norm": [round(float(a / b), 5) if b > 0 else 0.0 for a, b in zip(mi_k, h_k)],
               "val/moe_mi_dec": [round(float(x), 5) for x in mi_d],
               "val/moe_gate_mean": [round(float(x), 5) for x in gate / n.clamp(min=1)],
               # mean over tokens of the largest gate among the k selected (gate_mean is always 1/k for sigmoid_norm)
               "val/moe_gate_max_mean": [round(float(x), 5) for x in gmax / n.clamp(min=1)]}
        tk = []
        for c in range(kind.shape[0]):
            tk.append([",".join(f"{KIND_NAMES.get(i, i)}:{l:.1f}" for i, l in ex) for ex in top_kinds(kind[c])])
        rec["val/moe_top_kinds"] = tk  # [core block][expert] -> "KIND:lift,..."
        return rec
