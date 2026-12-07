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
        if ids is not None:
            sel = None
        elif m.balance == "bias":  # the selection bias goes on the logits (softmax / bias_space="logit") or the scores
            sel = (logits[t] if m.gate_mode == "softmax" or m.bias_space == "logit" else score[t]) + m.route_bias
        else:
            sel = score[t]
        chosen = sel.topk(m.k).indices.tolist() if ids is None else ids.reshape(-1, m.k)[t].tolist()
        g = score[t, chosen]
        if m.gate_mode == "sigmoid_norm":
            g = g / g.sum()
        o = m.shared(flat[t:t + 1])[0]
        for gi, e in zip(g, chosen):
            o = o + m.route_scale * gi * m.expert(e, flat[t:t + 1])[0]
        outs.append(o)
    return torch.stack(outs).view_as(x)


def test_legacy_small_width_allowed_unless_narrowed():
    c = ModelConfig(d_model=128, n_heads=4, n_kv_heads=2, ffn_hidden=8)  # routed width 4, legacy loop path
    assert c.routed_hidden == 4
    MoEFFN(c)(torch.randn(1, 4, 128))
    with pytest.raises(ValueError):
        ModelConfig(d_model=128, n_heads=4, n_kv_heads=2, ffn_hidden=32, moe_expert_div=4)  # explicit narrowing below 8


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
    assert m.experts_down.shape[-1] * 4 == m.shared.down.in_features
    out, _, _ = m(torch.randn(1, 4, D))
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped GEMM needs CUDA")
@pytest.mark.parametrize("impl", ["grouped", "padded"])
@pytest.mark.parametrize("gate,k", [("softmax", 1), ("sigmoid", 2), ("sigmoid_norm", 4)])
def test_grouped_matches_looped_gpu(gate, k, impl):
    m = _ffn(moe_gate=gate, moe_top_k=k).cuda()
    x = torch.randn(2, 64, D, device="cuda")
    flat = x.reshape(-1, D)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert m._use_grouped(flat)
        _, ids, _ = m(x)
        route = m._route(ids.reshape(-1))
        a, b = getattr(m, f"_{impl}")(flat, route), m._looped(flat, route)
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
    _, _, (lb, z, n, assign, psum, ent, rows, gsum, gmax) = m(x, valid=valid)
    assert float(n) == 24
    assert float(assign.sum()) == pytest.approx(24.0, rel=1e-5)
    assert float(psum.sum()) == pytest.approx(24.0, rel=1e-4)
    assert float(rows.sum()) == 32 * k
    assert 0 < float(gsum) / 24 <= 1.0 + 1e-6 and float(lb) > 0 and float(ent) > 0
    assert float(gsum) / 24 <= float(gmax) / 24 + 1e-6  # max gate >= mean gate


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


GATES = [("softmax", 1), ("softmax", 2), ("sigmoid", 1), ("sigmoid", 2), ("sigmoid_norm", 2)]


@pytest.mark.parametrize("gate,k", GATES)
@pytest.mark.parametrize("forced", [False, True])
def test_output_only_router_gradient(gate, k, forced):
    """Task gradient alone (no aux losses) must reach the router for fresh and forced routing."""
    m = _ffn(moe_gate=gate, moe_top_k=k)
    x = torch.randn(2, 16, D)
    ids = None
    if forced:
        _, ids, _ = m(x)
        ids = ids.clone()
        m._cache = None
    out, _, _ = m(x, ids)
    out.pow(2).mean().backward()
    g = m.router.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def _extreme(gate, k, val=-1000.0):
    m = _ffn(moe_gate=gate, moe_top_k=k)
    with torch.no_grad():
        m.router.weight.zero_()
        m.router.weight[:, 0] = torch.linspace(0.0, 1.0, m.n)  # logits = x0 * w_e
    x = torch.randn(2, 8, D)
    x[..., 0] = val  # logits in [-1000, 0]: all sigmoid scores underflow for experts with small w
    x.requires_grad_(True)
    return m, x


@pytest.mark.parametrize("gate,k", [("sigmoid", 1), ("sigmoid", 2), ("sigmoid_norm", 2), ("sigmoid_norm", 3)])
def test_extreme_negative_logits_finite(gate, k):
    m, x = _extreme(gate, k)
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[1, 4:] = False
    with torch.no_grad():
        x[1, 4:, 0] = float("nan")  # NaN at masked positions must not leak into the statistics
    out, ids, st = m(x, valid=valid)
    assert torch.isfinite(out[valid]).all()
    for t in (st[0], st[1], st[2], st[3], st[4], st[5], st[7], st[8]):
        assert torch.isfinite(t).all(), t
    assert float(st[2]) == 12 and float(st[3].sum()) == pytest.approx(12.0, rel=1e-5)
    # forced (selected experts all underflow: the two lowest logits) and reused routing
    forced = torch.zeros_like(ids) + torch.arange(k)  # experts 0..k-1 have the most negative logits
    for f in (forced, ids):
        m._cache = None
        out_f, _, st_f = m(x, f, valid)
        assert torch.isfinite(out_f[valid]).all() and all(torch.isfinite(t).all() for t in st_f)
    m._cache = None
    m(x, ids)  # first sight of this ids object
    o2, _, st2 = m(x, ids)  # reuse through the cache
    assert torch.isfinite(o2[valid]).all() and float(st2[2]) == 0.0


def test_config_rejects_bad_types_and_scale():
    for bad in (dict(moe_top_k=2.0), dict(moe_top_k=True), dict(moe_expert_div=2.0), dict(moe_expert_div=True),
                dict(moe_route_scale=float("inf")), dict(moe_route_scale=float("nan")), dict(moe_route_scale="2"),
                dict(moe_route_scale=True)):
        with pytest.raises(ValueError):
            preset("tiny", **bad)
    assert preset("tiny", moe_route_scale=2).moe_route_scale == 2


def test_sigmoid_norm_gate_matches_log_space_reference():
    m, x = _extreme("sigmoid_norm", 2)
    x = x.detach()
    x[..., 0] = -20.0  # moderately negative: float64 reference stays exact
    out, ids, _ = m(x)
    lg = m.router(x.reshape(-1, D)).double()
    g = torch.softmax(torch.nn.functional.logsigmoid(lg).gather(1, ids.reshape(-1, 2)), -1)
    s = lg.sigmoid().gather(1, ids.reshape(-1, 2))
    torch.testing.assert_close(g, s / s.sum(-1, keepdim=True))


@pytest.mark.parametrize("gate,k", [("softmax", 1), ("softmax", 2), ("sigmoid", 2), ("sigmoid_norm", 3)])
def test_stats_match_onehot_reference(gate, k):
    m = _ffn(moe_gate=gate, moe_top_k=k, n_experts=8)
    x = torch.randn(3, 10, D)
    valid = torch.rand(3, 10) > 0.3
    _, ids, st = m(x, valid=valid)
    oh = torch.nn.functional.one_hot(ids.reshape(-1, k), 8).float().sum(1) / k * valid.reshape(-1, 1).float()
    torch.testing.assert_close(st[3], oh.sum(0))
    assert float(st[2]) == float(valid.sum()) and float(st[3].sum()) == pytest.approx(float(valid.sum()), rel=1e-5)
    probs = m.router(x.reshape(-1, D)).float()
    probs = probs.softmax(-1) if gate == "softmax" else probs.sigmoid() / probs.sigmoid().sum(-1, keepdim=True)
    torch.testing.assert_close(st[4], (probs * valid.reshape(-1, 1)).sum(0), atol=1e-4, rtol=1e-4)
    lb = 8 * ((oh.sum(0) / valid.sum()) * (probs * valid.reshape(-1, 1)).sum(0) / valid.sum()).sum()
    torch.testing.assert_close(st[0], lb, atol=1e-5, rtol=1e-5)


def test_gate_max_stat_sigmoid_norm():
    m = _ffn(moe_gate="sigmoid_norm", moe_top_k=3)
    x = torch.randn(2, 8, D)
    _, ids, st = m(x)
    g = m.router(x.reshape(-1, D)).sigmoid().gather(1, ids.reshape(-1, 3))
    g = g / g.sum(-1, keepdim=True)
    assert float(st[7]) / 16 == pytest.approx(1 / 3, rel=1e-5)  # mean gate is always 1/k
    assert float(st[8]) == pytest.approx(float(g.max(-1).values.sum()), rel=1e-4)
    assert float(st[8]) / 16 > 1 / 3


@pytest.mark.parametrize("gate,k", [("softmax", 1), ("sigmoid", 2), ("sigmoid_norm", 2)])
def test_reuse_with_different_hidden_matches_forced_reference(gate, k):
    m = _ffn(moe_gate=gate, moe_top_k=k)
    x1, x2 = torch.randn(2, 12, D), torch.randn(2, 12, D)
    _, ids, _ = m(x1)
    out_reuse, _, st = m(x2, ids)  # cache hit: same ids object, different hidden state
    assert float(st[2]) == 0.0
    m._cache = None
    out_ref, _, _ = m(x2, ids.clone())  # forced reference, fresh plan
    torch.testing.assert_close(out_reuse, out_ref)
    assert not torch.allclose(out_reuse, m(x1, ids)[0])


@pytest.mark.parametrize("gate,k", [("softmax", 1), ("sigmoid", 2), ("sigmoid_norm", 3)])
def test_looped_output_and_grads_match_bruteforce(gate, k):
    """Full output and parameter gradients of the (looped) dispatch against the per-token reference."""
    m = _ffn(moe_gate=gate, moe_top_k=k)
    x = torch.randn(2, 10, D)
    out, ids, _ = m(x)
    w = torch.randn_like(out)
    (out * w).sum().backward()
    g1 = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad()
    ref = _ref(m, x, ids)
    (ref * w).sum().backward()
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    for n, p in m.named_parameters():
        torch.testing.assert_close(g1[n], p.grad, atol=1e-4, rtol=1e-4)


def _coef(m, coefs):
    with torch.no_grad():
        m.router.weight.zero_()
        m.router.weight[:, 0] = torch.tensor(coefs, dtype=torch.float32)
    x = torch.randn(2, 8, D)
    x[..., 0] = 1.0  # logits_e = coefs[e]
    return x


@pytest.mark.parametrize("coefs", [[-1000.0, -900.0, -800.0, -700.0], [20.0, 30.0, 40.0, 50.0], [-700.0, -1000.0, -800.0, -900.0]])
@pytest.mark.parametrize("gate", ["sigmoid", "sigmoid_norm"])
def test_saturated_selection_ranks_logits(gate, coefs):
    m = _ffn(moe_gate=gate, moe_top_k=2)
    x = _coef(m, coefs)
    _, ids, _ = m(x)
    top = sorted(range(4), key=lambda e: -coefs[e])[:2]
    assert (ids.reshape(-1, 2)[:, 0] == top[0]).all() and (ids.reshape(-1, 2)[:, 1] == top[1]).all()
    m1 = _ffn(moe_gate="sigmoid", moe_top_k=1)
    x = _coef(m1, coefs)
    assert (m1(x)[1] == top[0]).all()


def test_forced_underflow_healthy_unselected_matches_stable_reference():
    """All-negative router row; forced experts are the two saturated ones while expert 0 is healthy but unselected."""
    coefs = [-1.0, -1000.0, -1001.0, -1100.0]
    m = _ffn(moe_gate="sigmoid_norm", moe_top_k=2)
    x = _coef(m, coefs)
    forced = torch.tensor([1, 2]).expand(2, 8, 2).contiguous()
    out, _, st = m(x, forced)
    assert torch.isfinite(out).all() and all(torch.isfinite(t).all() for t in st)
    lg = torch.tensor(coefs, dtype=torch.float64)[[1, 2]]
    g = torch.softmax(torch.nn.functional.logsigmoid(lg), 0)  # [1 / (1 + e^-1), e^-1 / (1 + e^-1)]
    assert float(g.sum()) == pytest.approx(1.0)
    flat = x.reshape(-1, D)
    ref = m.shared(flat) + sum(float(g[i]) * m.expert(e, flat) for i, e in enumerate([1, 2]))
    torch.testing.assert_close(out.reshape(-1, D), ref, atol=1e-5, rtol=1e-5)
    assert float(st[7]) / 16 == pytest.approx(0.5) and float(st[8]) / 16 == pytest.approx(float(g.max()), rel=1e-5)
    # fresh routing with every logit saturated (healthy expert absent) stays finite as well
    x = _coef(m, [-1000.0, -1010.0, -1020.0, -1030.0])
    out, ids, st = m(x)
    assert torch.isfinite(out).all() and float(st[0]) == float(st[0]) and torch.isfinite(st[5])
    assert (ids.reshape(-1, 2)[:, 0] == 0).all()


def test_balanced_large_load_leaves_bias_unchanged():
    m = _ffn(moe_gate="sigmoid", moe_top_k=3, n_experts=3, moe_balance="bias")
    x = torch.randn(1, 32768, D)
    _, _, st = m(x)
    assert st[3].unique().numel() == 1 and float(st[3][0]) == pytest.approx(32768 / 3, rel=1e-6)
    m.update_bias(st[3] / st[2], 0.02)
    assert torch.equal(m.route_bias, torch.zeros(3))
    m.update_bias(torch.tensor([0.5, 0.3, 0.2]), 0.02)  # a real imbalance still moves it
    assert m.route_bias[0] < 0 < m.route_bias[2]


def test_default_softmax_top1_ids_unchanged_by_selection_rule():
    m = _ffn()
    x = torch.randn(2, 16, D)
    _, ids, _ = m(x)
    assert torch.equal(ids, m.router(x).float().softmax(-1).argmax(-1))


def _bf16_close(a, b):
    scale = float(b.float().abs().max()) + 1e-6
    torch.testing.assert_close(a.float(), b.float(), atol=0.05 * scale, rtol=0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped GEMM needs CUDA")
@pytest.mark.parametrize("impl", ["grouped", "padded"])
@pytest.mark.parametrize("gate,k", [("softmax", 1), ("sigmoid", 2), ("sigmoid_norm", 4)])
def test_grouped_full_forward_backward_matches_looped_gpu(gate, k, impl):
    """Fresh routing and forced routing (leaving most experts with empty segments): output and every parameter
    gradient, elementwise, grouped vs looped."""
    m = _ffn(moe_gate=gate, moe_top_k=k, n_experts=8).cuda()
    x = torch.randn(2, 32, D, device="cuda")
    w = torch.randn(2, 32, D, device="cuda")
    forced = (torch.arange(k, device="cuda") + 1).expand(2, 32, k).contiguous()
    forced = forced if k > 1 else forced.reshape(2, 32)

    def run(grouped, ids):
        m.zero_grad()
        m._cache = None
        m._use_grouped = lambda flat: grouped
        m.impl = impl
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, out_ids, _ = m(x, ids)
            out = m(out, out_ids if ids is None else ids)[0]  # second loop reuses the cached plan
        (out.float() * w).sum().backward()
        return out.float(), out_ids, {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p))
                                      for n, p in m.named_parameters()}

    try:
        for ids in (None, forced):
            oa, ia, ga = run(True, ids)  # fresh routing is decided inside each run
            ob, ib, gb = run(False, ids)
            assert torch.equal(ia, ib)
            _bf16_close(oa, ob)
            for n in ga:
                _bf16_close(ga[n], gb[n])
    finally:
        del m._use_grouped


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped GEMM needs CUDA")
@pytest.mark.parametrize("forced", [False, True])
def test_compiled_grouped_backbone_gpu(forced):
    """torch.compile'd backbone on the grouped path: top-k routing, 2 loops (reuse), forced ids with empty segments."""
    pytest.importorskip("triton")
    from roboichi.model.backbone import Backbone
    cfg = preset("tiny", moe_gate="sigmoid_norm", moe_top_k=2, n_experts=8)
    torch.manual_seed(0)
    bb = Backbone(cfg).cuda()
    x = torch.randn(2, 32, D, device="cuda")
    w = torch.randn(2, 32, D, device="cuda")
    valid = torch.ones(2, 32, dtype=torch.bool, device="cuda")
    fid = torch.zeros(cfg.n_core, 2, 32, 2, dtype=torch.long, device="cuda")
    fid[..., 1] = 1  # only experts 0 and 1 used: six empty segments
    fid = fid if forced else None

    def run(fn):
        bb.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, ids, aux = fn(x, valid, fid)
        (h.float() * w).sum().backward()
        return h.float(), ids, {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p))
                                for n, p in bb.named_parameters()}

    hc, ic, gc = run(torch.compile(bb))  # compiled, grouped (bf16 autocast, CUDA); fresh ids decided inside
    fid = ic  # eager reference is forced with the ids the compiled run chose (bf16 near-ties may differ otherwise)
    orig = MoEFFN._use_grouped
    MoEFFN._use_grouped = lambda self, flat: False
    try:
        ho, io, go = run(bb)  # eager looped reference
    finally:
        MoEFFN._use_grouped = orig
    assert torch.equal(ic, io)
    _bf16_close(hc, ho)
    for n in go:
        _bf16_close(gc[n], go[n])


def test_old_modulelist_checkpoint_loads_identically():
    """A state_dict in the old layout (experts.{i}.up.weight / .down.weight) loads into the stacked parameters."""
    m = _ffn(n_experts=4, moe_top_k=2, moe_gate="sigmoid_norm")
    old = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith("experts_")}
    for e in range(4):
        old[f"experts.{e}.up.weight"] = m.experts_up[e].detach().clone()
        old[f"experts.{e}.down.weight"] = m.experts_down[e].detach().clone()
    m2 = _ffn(n_experts=4, moe_top_k=2, moe_gate="sigmoid_norm")
    with torch.no_grad():
        for p_ in m2.parameters():
            p_.add_(1.0)
    assert not torch.equal(m2.experts_up, m.experts_up)
    res = m2.load_state_dict(old)
    assert not res.missing_keys and not res.unexpected_keys
    x = torch.randn(2, 8, D)
    torch.testing.assert_close(m2(x)[0], m(x)[0], atol=0, rtol=0)


def test_old_checkpoint_loads_into_full_model():
    from roboichi.model.model import MahjongModel as RoboIchi
    cfg = preset("tiny", n_experts=4)
    a, b = RoboIchi(cfg), RoboIchi(cfg)
    sd = {}
    for k, v in a.state_dict().items():
        for name in ("up", "down"):
            if k.endswith(f".ffn.experts_{name}"):
                for e in range(4):
                    sd[f"{k[:-len(f'experts_{name}')]}experts.{e}.{name}.weight"] = v[e].clone()
                break
        else:
            sd[k] = v
    assert any(".experts.0.up.weight" in k for k in sd)
    b.load_state_dict(sd)
    for (n1, p1), (n2, p2) in zip(a.named_parameters(), b.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)


# ---- direct backward checks of the atomics-free gathers (CPU) ----------------------------------------------------
def _gather_ref(flat, fidx):
    return flat.to(torch.bfloat16).index_select(0, fidx)


def test_tokgather_backward_matches_index_select_topk_and_repeats():
    from roboichi.model.backbone import _TokGather
    torch.manual_seed(0)
    T, k, d = 6, 3, 8
    ids = torch.stack([torch.randperm(5)[:k] for _ in range(T)]).reshape(-1)  # token-major, 5 experts
    ids[:3] = torch.tensor([1, 1, 1])  # not a valid top-k, but repeats everything onto one expert
    order = torch.argsort(ids, stable=True)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel())
    fidx = order // k  # token of each sorted slot; each token appears k times
    w = torch.randn(T * k, d)
    a = torch.randn(T, d, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    (_TokGather.apply(a, fidx, inv, k).float() * w).sum().backward()
    (_gather_ref(b, fidx).float() * w).sum().backward()
    torch.testing.assert_close(a.grad, b.grad, atol=1e-2, rtol=1e-2)  # k slots summed per token; bf16 rounding only
    a64 = torch.randn(T, d, dtype=torch.bfloat16, requires_grad=True)  # input dtype is returned
    _TokGather.apply(a64, fidx, inv, k).float().sum().backward()
    assert a64.grad.dtype == torch.bfloat16
    assert torch.equal(a64.grad.float(), torch.full_like(a64.grad.float(), float(k)))


def test_rowgather_backward_matches_index_select_unused_slots_and_empty_segment():
    from roboichi.model.backbone import _RowGather
    torch.manual_seed(1)
    n_slots, N, d = 12, 5, 4  # 7 padded slots never read (including a whole empty "expert" segment of 4)
    dest = torch.tensor([0, 1, 2, 8, 9])  # slots 3-7 (an empty expert's capacity) and 10-11 unused
    slot_row = torch.zeros(n_slots, dtype=torch.long)
    slot_row[dest] = torch.arange(N)
    used = torch.zeros(n_slots, dtype=torch.bool)
    used[dest] = True
    w = torch.randn(N, d)
    y1 = torch.randn(n_slots, d, requires_grad=True)
    y2 = y1.detach().clone().requires_grad_()
    out = _RowGather.apply(y1, dest, slot_row, used)
    (out * w).sum().backward()
    (y2.index_select(0, dest) * w).sum().backward()
    assert torch.equal(out, y2.index_select(0, dest))
    assert torch.equal(y1.grad, y2.grad)
    assert (y1.grad[~used] == 0).all()
    # permutation case (mask None): grouped path
    perm = torch.randperm(N)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(N)
    y3 = torch.randn(N, d, requires_grad=True)
    y4 = y3.detach().clone().requires_grad_()
    (_RowGather.apply(y3, perm, inv, None) * w).sum().backward()
    (y4.index_select(0, perm) * w).sum().backward()
    assert torch.equal(y3.grad, y4.grad)


def test_gather_composition_token_gradient_with_empty_expert_segment():
    """Both gathers chained (the grouped dispatch shape): token input gradient equals the ordinary index_select chain,
    with an expert that receives no rows."""
    from roboichi.model.backbone import _RowGather, _TokGather
    torch.manual_seed(2)
    T, k, d = 7, 2, 6
    ids = torch.randint(0, 3, (T * k,))  # experts 3.. empty
    order = torch.argsort(ids, stable=True)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel())
    w = torch.randn(T * k, d)
    x1 = torch.randn(T, d, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_()
    xs = _TokGather.apply(x1, order // k, inv, k)
    _RowGather.apply(xs.float() * 2, inv, order, None)  # warm: forward works on any dtype
    (_RowGather.apply(xs.float() * 2, inv, order, None) * w).sum().backward()
    (x2.to(torch.bfloat16).index_select(0, order // k).float().mul(2).index_select(0, inv) * w).sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-2, rtol=1e-2)


# ---- moe_bias_space: where the aux-loss-free selection bias is added (sigmoid gates) ---------------------------------
def test_bias_space_validation():
    with pytest.raises(ValueError, match="moe_bias_space"):
        ModelConfig(moe_bias_space="prob")
    assert ModelConfig().moe_bias_space == "score"  # default = original behaviour (old checkpoints)


@pytest.mark.parametrize("space", ["score", "logit"])
@pytest.mark.parametrize("gate", ["sigmoid", "sigmoid_norm"])
def test_bias_space_matches_bruteforce(space, gate):
    m = _ffn(moe_gate=gate, moe_top_k=2, n_experts=8, moe_balance="bias", moe_bias_space=space)
    m.route_bias.copy_(torch.linspace(-0.5, 0.5, 8))
    x = torch.randn(3, 10, D)
    out, ids, _ = m(x)
    logits = m.router(x.reshape(-1, D)).float()
    base = logits if space == "logit" else logits.sigmoid()
    want = (base + m.route_bias).topk(2, -1).indices
    assert torch.equal(ids.reshape(-1, 2), want)
    torch.testing.assert_close(out, _ref(m, x), atol=1e-5, rtol=1e-5)
    # gates are never biased: sigmoid_norm gates renormalise the chosen unbiased scores
    if gate == "sigmoid_norm":
        s_ = logits.sigmoid().gather(1, want)
        torch.testing.assert_close(s_ / s_.sum(-1, keepdim=True), torch.softmax(torch.nn.functional.logsigmoid(logits).gather(1, want), -1))


def test_bias_space_saturated_scores_do_not_herd():
    """Saturated (very negative) logits: a small bias on the sigmoid scores sends every token to the highest-bias
    expert (tuning_results §10.1); on the logits it only nudges the router's own ranking."""
    torch.manual_seed(1)
    x = torch.randn(4, 16, D)
    x[..., 0] = 50.0  # a constant input direction the router maps to logit ~ -50 for every expert
    picks = {}
    for space in ("score", "logit"):
        m = _ffn(moe_gate="sigmoid_norm", moe_top_k=2, n_experts=8, moe_balance="bias", moe_bias_space=space)
        with torch.no_grad():
            m.router.weight.copy_(torch.randn(8, D) * 0.1)
            m.router.weight[:, 0] = -1.0
            m.route_bias.zero_()
            m.route_bias[0] = 0.02
        _, ids, _ = m(x)
        picks[space] = ids.reshape(-1, 2)
        logits = m.router(x.reshape(-1, D)).float()
    assert (logits.sigmoid() < 1e-15).all()
    assert (picks["score"] == 0).any(-1).all()  # herding: expert 0 is in every token's top-2
    assert torch.equal(picks["logit"], (logits + m.route_bias).topk(2, -1).indices)
    assert (picks["logit"] == 0).any(-1).float().mean() < 0.6  # the router's ranking still decides


@pytest.mark.parametrize("space", ["score", "logit"])
def test_forced_and_reused_ids_ignore_selection_bias(space):
    """Forced / reused routing bypasses the selection bias: changing the bias between calls changes neither the routes
    nor the gates, which come from the current unbiased router outputs."""
    m = _ffn(moe_gate="sigmoid_norm", moe_top_k=2, n_experts=8, moe_balance="bias", moe_bias_space=space)
    x = torch.randn(2, 6, D)
    _, ids, _ = m(x)
    forced = ids.clone()
    out1, ids1, _ = m(x, ids=forced)
    with torch.no_grad():
        m.route_bias.copy_(torch.linspace(5.0, -5.0, 8))
    out2, ids2, _ = m(x, ids=forced)
    assert torch.equal(ids1, forced) and torch.equal(ids2, forced)
    torch.testing.assert_close(out1, out2)
    torch.testing.assert_close(out2, _ref(m, x, forced), atol=1e-5, rtol=1e-5)


# ---- dense fast path: n_experts=1, top-1, softmax == one dense SwiGLU (shared + expert 0) -------------------------------
def test_single_expert_dense_fast_path():
    m = _ffn(n_experts=1, moe_top_k=1, moe_gate="softmax")
    x = torch.randn(2, 7, D, requires_grad=True)
    valid = torch.ones(2, 7, dtype=torch.bool); valid[1, 5:] = False
    out, ids, st = m(x, valid=valid)
    flat = x.reshape(-1, D)
    want = (m.shared(flat) + m.expert(0, flat)).view_as(out)
    torch.testing.assert_close(out, want)
    # the general routed path computes the same thing (gate = softmax over one logit = 1)
    torch.testing.assert_close(out, _ref(m, x), atol=1e-5, rtol=1e-5)
    assert ids.shape == (2, 7) and (ids == 0).all()
    assert float(st[2]) == 12 and st[3].tolist() == [12.0] and float(st[0]) == 0 and float(st[1]) == 0
    _, _, st2 = m(x, ids=ids, valid=valid)  # reuse pass: zero statistics
    assert float(st2[2]) == 0
    out.sum().backward()
    assert m.router.weight.grad is None and m.experts_up.grad is not None and x.grad is not None



def test_single_expert_trainer_step(small_batches, tmp_path):
    from roboichi.train.pretrain import Trainer, load_config
    cfg = load_config(None, ["model.preset=\"tiny\"", "train.device=\"cpu\"", "train.amp=\"none\"", "model.n_experts=1",
                             "model.moe_top_k=1", "data.tokens_per_batch=1024", "train.tokens_per_step=1024",
                             "optim.warmup_steps=2", "train.max_steps=5"])
    t = Trainer(cfg, tmp_path / "d", train_factory=lambda e: iter(small_batches), val_batches=small_batches[:1])
    rec = t.train_step()
    assert rec["moe/share"] == [[1.0]] * len(t.model.backbone.core) and not rec["skipped"]
    assert torch.isfinite(torch.tensor(rec["loss/total"]))
    assert "val/policy_nll" in t.evaluate()
