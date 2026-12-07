# SPDX-License-Identifier: Apache-2.0
"""MoE routing variants: moe_gate (softmax / sigmoid / sigmoid_norm), moe_top_k, moe_route_scale, moe_expert_div."""
import copy

import numpy as np
import pytest
import torch

from roboichi.data.pretrain import collate_pretrain
from roboichi.model import MahjongModel, preset
from roboichi.model.backbone import MoEFFN
from roboichi.model.config import ModelConfig
from roboichi.train.moe_spec import SpecCounts, mutual_info

D = 128


def _ffn(**kw):
    torch.manual_seed(0)
    return MoEFFN(preset("tiny", **kw))


def _ref(m, x, ids=None):
    """Brute-force per-token reference (recomputes gates from the router, selection without bias if ids given)."""
    flat = x.reshape(-1, x.shape[-1])
    logits = m.router(flat).float()
    score = logits.softmax(-1) if m.gate_mode == "softmax" else logits.sigmoid()
    outs = []
    for t in range(flat.shape[0]):
        sel = (score[t] + (m.route_bias if m.balance == "bias" and m.gate_mode != "softmax" else 0)) if ids is None else None
        chosen = sel.topk(m.k).indices.tolist() if ids is None else ids.reshape(-1, m.k)[t].tolist()
        g = score[t, chosen]
        if m.gate_mode == "sigmoid_norm":
            g = g / g.sum()
        o = m.shared(flat[t:t + 1])[0]
        for gi, e in zip(g, chosen):
            o = o + m.route_scale * gi * m.experts[e](flat[t:t + 1])[0]
        outs.append(o)
    return torch.stack(outs).view_as(x)


def test_config_validation():
    with pytest.raises(ValueError, match="gradient"):
        preset("tiny", moe_gate="sigmoid_norm", moe_top_k=1)
    for bad in (dict(moe_gate="relu"), dict(moe_top_k=0), dict(moe_top_k=5), dict(moe_route_scale=0.0),
                dict(moe_expert_div=0), dict(moe_expert_div=1000)):
        with pytest.raises(ValueError):
            preset("tiny", **bad)
    c = preset("proxy", n_experts=32, moe_top_k=4, moe_expert_div=4, moe_gate="sigmoid_norm")
    assert c.routed_hidden == c.expert_hidden // 4
    assert ModelConfig(**c.to_dict()).to_dict() == c.to_dict()


@pytest.mark.parametrize("gate,k", [("softmax", 1), ("softmax", 2), ("sigmoid", 1), ("sigmoid", 2), ("sigmoid_norm", 2)])
def test_forward_backward(gate, k):
    m = _ffn(moe_gate=gate, moe_top_k=k)
    x = torch.randn(2, 16, D)
    out, ids, stats = m(x)
    assert ids.shape == ((2, 16) if k == 1 else (2, 16, k))
    assert torch.isfinite(out).all()
    (out.pow(2).mean() + stats[0] + stats[1]).backward()
    assert m.router.weight.grad is not None and m.router.weight.grad.abs().sum() > 0
    assert torch.isfinite(m.router.weight.grad).all()


def test_sigmoid_norm_one_expert_rejected_and_gates_sum_to_one():
    with pytest.raises(ValueError):
        _ffn(moe_gate="sigmoid_norm", moe_top_k=1)
    m = _ffn(moe_gate="sigmoid_norm", moe_top_k=3, moe_route_scale=2.0)
    x = torch.randn(2, 8, D)
    out, ids, _ = m(x)
    s = m.router(x.reshape(-1, D)).sigmoid().gather(1, ids.reshape(-1, 3))
    assert torch.allclose((s / s.sum(-1, keepdim=True)).sum(-1), torch.ones(16))
    torch.testing.assert_close(out, _ref(m, x), atol=1e-5, rtol=1e-5)  # also checks route_scale


@pytest.mark.parametrize("gate", ["softmax", "sigmoid", "sigmoid_norm"])
def test_topk_matches_bruteforce(gate):
    m = _ffn(moe_gate=gate, moe_top_k=2, n_experts=4)
    x = torch.randn(3, 10, D)
    out, ids, _ = m(x)
    assert (ids[..., 0] != ids[..., 1]).all()
    torch.testing.assert_close(out, _ref(m, x), atol=1e-5, rtol=1e-5)


def test_expert_div_widths():
    m = _ffn(moe_expert_div=4)
    assert m.experts[0].down.in_features * 4 == m.shared.down.in_features
    out, _, _ = m(torch.randn(1, 4, D))
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped GEMM needs CUDA")
@pytest.mark.parametrize("gate,k", [("softmax", 1), ("sigmoid", 2), ("sigmoid_norm", 4)])
def test_grouped_matches_looped_gpu(gate, k):
    m = _ffn(moe_gate=gate, moe_top_k=k).cuda()
    x = torch.randn(2, 64, D, device="cuda")
    flat = x.reshape(-1, D)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert m._use_grouped(flat)
        _, ids, _ = m(x)
        route = m._route(ids.reshape(-1))
        a, b = m._grouped(flat, route), m._looped(flat, route)
    torch.testing.assert_close(a.float(), b.float(), atol=3e-2, rtol=3e-2)


def test_routing_reuse_and_forced_ids_k2():
    m = _ffn(moe_gate="sigmoid_norm", moe_top_k=2)
    x = torch.randn(2, 12, D)
    out, ids, st = m(x)
    out2, ids2, st2 = m(x, ids)  # reuse through the cache keyed by the ids tensor object
    assert ids2.shape == ids.shape and torch.equal(ids2, ids)
    torch.testing.assert_close(out2, out)
    assert float(st2[2]) == 0.0  # stats only for the first sight
    m._cache = None
    out3, _, st3 = m(x, ids.clone())  # forced (no cache hit)
    torch.testing.assert_close(out3, out)
    assert float(st3[2]) == 24.0
    out4, _, _ = m(x, (ids + 1) % 4)
    assert not torch.allclose(out4, out)


def test_bias_selection_only_k2_and_balances():
    m = _ffn(moe_gate="sigmoid", moe_top_k=2, moe_balance="bias")
    x = torch.randn(2, 16, D)
    out, ids, _ = m(x)
    with torch.no_grad():
        m.route_bias[3] = 100.0
        m.route_bias[2] = 50.0
    out_b, ids_b, _ = m(x)
    assert (ids_b == 3).any(-1).all() and (ids_b == 2).any(-1).all()
    ref, _, _ = m(x, ids_b)  # forced ids ignore bias; gates are unbiased sigmoid scores
    torch.testing.assert_close(out_b, ref)
    torch.testing.assert_close(ref, _ref(m, x, ids_b), atol=1e-5, rtol=1e-5)
    # balancing a skewed router
    m = _ffn(moe_gate="sigmoid", moe_top_k=2, moe_balance="bias")
    with torch.no_grad():
        m.router.weight.copy_(0.05 * torch.randn(4, D))
        m.router.weight[0] += 0.05
    x = torch.randn(4, 256, D).abs()
    first = last = None
    for _ in range(300):
        _, ids, st = m(x)
        load = torch.bincount(ids.flatten(), minlength=4).float() / ids.numel()
        assert torch.allclose(st[3] / st[2], load, atol=1e-6) and abs(float(load.sum()) - 1) < 1e-6
        first = load if first is None else first
        last = load
        m.update_bias(load, 0.02)
    assert first[0] > 0.4 and (last - 0.25).abs().max() < 0.1
    assert m.route_bias[0] < m.route_bias[1:].min()


@pytest.mark.parametrize("gate,k", [("softmax", 2), ("sigmoid", 4), ("sigmoid_norm", 3)])
def test_load_fractions_sum_to_one(gate, k):
    m = _ffn(moe_gate=gate, moe_top_k=k, n_experts=8)
    x = torch.randn(2, 16, D)
    valid = torch.ones(2, 16, dtype=torch.bool)
    valid[1, 8:] = False
    _, _, (lb, z, n, assign, psum, ent, rows, gsum) = m(x, valid=valid)
    assert float(n) == 24
    assert float(assign.sum()) == pytest.approx(24.0, rel=1e-5)
    assert float(psum.sum()) == pytest.approx(24.0, rel=1e-4)
    assert float(rows.sum()) == 32 * k
    assert 0 < float(gsum) / 24 <= 1.0 + 1e-6 and float(lb) > 0 and float(ent) > 0


def test_spec_counts_32_experts_k4():
    E, k, C, B, L = 32, 4, 2, 3, 20
    g = torch.Generator().manual_seed(0)
    ids = torch.stack([torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(B * L)]).view(B, L, k) for _ in range(C)])
    valid = torch.ones(B, L, dtype=torch.bool)
    valid[2, 10:] = False
    batch = {"attention_mask": valid, "kind": torch.randint(0, 20, (B, L), generator=g),
             "dec_class": torch.randint(0, 64, (5,), generator=g), "dec_batch": torch.tensor([0, 0, 1, 1, 2]),
             "dec_pos": torch.tensor([1, 2, 3, 4, 5])}
    sc = SpecCounts(C, E, "cpu")
    sc.add({"experts": ids, "gate_sum": torch.ones(C), "valid_n": torch.full((C,), float(valid.sum()))}, batch)
    assert sc.kind.sum((1, 2)).tolist() == pytest.approx([float(valid.sum())] * C)  # each token counts once in total
    assert sc.dec.sum((1, 2)).tolist() == pytest.approx([5.0] * C)
    r = sc.result()
    assert len(r["val/moe_mi_kind"]) == C and len(r["val/moe_top_kinds"][0]) == E
    mi, h = mutual_info(sc.kind)
    assert (mi >= -1e-9).all() and (h <= np.log(E) + 1e-9).all()


@pytest.mark.parametrize("cfg_kw", [dict(moe_gate="sigmoid", moe_top_k=2), dict(moe_gate="sigmoid_norm", moe_top_k=2, moe_expert_div=2)])
def test_causality_and_padding_k2(cfg_kw, batch, samples):
    torch.manual_seed(0)
    model = MahjongModel(preset("tiny", **cfg_kw)).eval()
    hid = lambda b: model.backbone(model.embed(b), b["attention_mask"], None)  # noqa: E731
    h0, ids0, _ = hid(batch)
    assert ids0.shape[-1] == 2
    rng = np.random.default_rng(0)
    b = batch["kind"].shape[0] - 1
    length = int(batch["attention_mask"][b].sum())
    t = length // 2
    pert = {k: v.clone() for k, v in batch.items()}
    pert["kind"][b, t + 1:length] = torch.from_numpy(rng.integers(0, 21, length - t - 1)).to(torch.uint8)
    pert["tile"][b, t + 1:length] = torch.from_numpy(rng.integers(0, 34, length - t - 1)).to(torch.uint8)
    pert["numeric"][b, t + 1:length] += 1.0
    h1, _, _ = hid(pert)
    assert not torch.allclose(h0[b, t + 1:length], h1[b, t + 1:length])
    torch.testing.assert_close(h0[b, :t + 1], h1[b, :t + 1], atol=1e-5, rtol=1e-5)
    a, others = samples[0], samples[1:3]
    longest = max(others, key=lambda s: len(s["kind"]))
    alone, padded = collate_pretrain([a], pad_to_multiple=1), collate_pretrain([longest, a], pad_to_multiple=256)
    la = len(a["kind"])
    ha, _, _ = hid(alone)
    hb, _, _ = hid(padded)
    torch.testing.assert_close(ha[0, :la], hb[1, :la], atol=1e-5, rtol=1e-5)


def test_model_forced_experts_and_params_k2(batch):
    torch.manual_seed(0)
    model = MahjongModel(preset("tiny", moe_gate="sigmoid_norm", moe_top_k=2, moe_expert_div=2)).eval()
    out = model(batch)
    c = model.cfg
    B, L = batch["kind"].shape
    assert out["experts"].shape == (c.n_core, B, L, 2)
    forced = model(batch, forced_experts=out["experts"])
    torch.testing.assert_close(forced["policy"], out["policy"], atol=1e-6, rtol=0)
    total, active = model.count_params()
    assert active < total
    out["policy"].float().clamp(-50, 50).sum().backward()
    assert model.backbone.core[0].ffn.router.weight.grad.abs().sum() > 0


def test_checkpoint_config_roundtrip():
    c = preset("tiny", moe_gate="sigmoid_norm", moe_top_k=3, moe_route_scale=1.5, moe_expert_div=2)
    d = copy.deepcopy(c.to_dict())
    assert d["moe_gate"] == "sigmoid_norm" and d["moe_top_k"] == 3 and d["moe_expert_div"] == 2
    c2 = ModelConfig(**d)
    assert c2 == c
    m1, m2 = MoEFFN(c), MoEFFN(c2)
    m2.load_state_dict(m1.state_dict())
