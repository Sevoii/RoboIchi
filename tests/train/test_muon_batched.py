# SPDX-License-Identifier: Apache-2.0
import copy

import pytest
import torch

from roboichi.train.muon import BatchedMuon
from roboichi.train.pretrain import DEFAULTS, build_optimizers

SHAPES = [(16, 16)] * 5 + [(24, 12)] * 3 + [(12, 24)] * 3 + [(8, 40), (40, 8), (7, 7)]
DEV = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make(device, seed=0, dtype=torch.float32, shapes=SHAPES):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, generator=g).to(device=device, dtype=dtype)) for s in shapes]


def groups(ps):
    n = len(ps) * 2 // 3
    return [{"params": ps[:n]}, {"params": ps[n:], "lr": 3e-3, "weight_decay": 0.1}]


def kw(**o):
    return dict(lr=1e-2, weight_decay=0.02, momentum=0.9, adjust_lr_fn="match_rms_adamw") | o


def set_grads(ps, step, device, skip=(), scale=1.0):
    g = torch.Generator().manual_seed(100 + step)
    for i, p in enumerate(ps):
        gr = (torch.randn(p.shape, generator=g) * scale).to(device=device, dtype=p.dtype)
        p.grad = None if i in skip else gr


def bufs(o, ps):
    return [o.state[p]["momentum_buffer"] if p in o.state else None for p in ps]


def tols(device, dtype=torch.float32):
    if dtype != torch.float32:
        return dict(rtol=3e-2, atol=3e-2)
    return dict(rtol=1e-5, atol=1e-6) if device == "cpu" else dict(rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("device", DEV)
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("adjust", ["match_rms_adamw", "original", None])
def test_matches_torch(device, nesterov, adjust):
    a, b = make(device), make(device)
    oa = torch.optim.Muon(groups(a), nesterov=nesterov, **kw(adjust_lr_fn=adjust))
    ob = BatchedMuon(groups(b), nesterov=nesterov, **kw(adjust_lr_fn=adjust))
    t = tols(device)
    for s in range(5):
        skip = (2, 9) if s == 3 else ()
        set_grads(a, s, device, skip)
        set_grads(b, s, device, skip)
        before_a = [p.detach().clone() for p in a]
        before = [p.detach().clone() for p in b]
        oa.step()
        ob.step()
        for pa, pb, p0, p0a in zip(a, b, before, before_a):  # update deltas from each optimizer's own pre-step weights
            torch.testing.assert_close(pb - p0, pa - p0a, **dict(t, atol=t["atol"] if device == "cpu" else 5e-4))
            torch.testing.assert_close(pb, pa, **t)
        for ba, bb in zip(bufs(oa, a), bufs(ob, b)):
            assert (ba is None) == (bb is None)
            if ba is not None:
                torch.testing.assert_close(bb, ba, **t)


@pytest.mark.parametrize("nesterov", [True, False])
def test_tensor_lr_and_never_active_param(nesterov):
    a, b = make("cpu"), make("cpu")
    oa = torch.optim.Muon([{"params": a}], nesterov=nesterov, **kw(lr=torch.tensor(5e-3)))
    ob = BatchedMuon([{"params": b}], nesterov=nesterov, **kw(lr=torch.tensor(5e-3)))
    frozen = 4
    never = b[frozen].detach().clone()
    for s in range(3):
        set_grads(a, s, "cpu", skip=(frozen,))
        set_grads(b, s, "cpu", skip=(frozen,))
        oa.step()
        ob.step()
    for pa, pb in zip(a, b):
        torch.testing.assert_close(pb, pa, rtol=1e-5, atol=1e-6)
    assert b[frozen] not in ob.state and torch.equal(b[frozen], never)  # no state, no decay


@pytest.mark.parametrize("scale", [0.0, 1e-9, 1e-4, 1.0])
@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_custom_ns_settings_and_zero_grads(scale, momentum):
    # fresh state each case, so the eps clamp acts directly on the (zero / tiny) gradient-derived NS input
    cfg = dict(ns_coefficients=(3.0, -3.2, 1.2), ns_steps=3, eps=1e-3)
    a, b = make("cpu"), make("cpu")
    oa = torch.optim.Muon(groups(a), **kw(momentum=momentum), **cfg)
    ob = BatchedMuon(groups(b), **kw(momentum=momentum), **cfg)
    for s in range(2):
        set_grads(a, s, "cpu", scale=scale)
        set_grads(b, s, "cpu", scale=scale)
        oa.step()
        ob.step()
        for pa, pb in zip(a, b):
            assert torch.isfinite(pb).all()
            torch.testing.assert_close(pb, pa, rtol=1e-5, atol=1e-6)
        for ba, bb in zip(bufs(oa, a), bufs(ob, b)):
            torch.testing.assert_close(bb, ba, rtol=1e-5, atol=1e-6)


def test_empty_matrix_and_float64_chunking():
    shapes = [(0, 4), (6, 6), (6, 6)]
    a, b = make("cpu", shapes=shapes), make("cpu", shapes=shapes)
    oa = torch.optim.Muon(a, **kw())
    ob = BatchedMuon(b, **kw())
    for s in range(2):
        set_grads(a, s, "cpu")
        set_grads(b, s, "cpu")
        oa.step()
        ob.step()
    for pa, pb in zip(a, b):
        torch.testing.assert_close(pb, pa, rtol=1e-5, atol=1e-6)
    # float64 staging: budget counts 8 bytes/element -> 2 matrices of 6x6 per chunk at 600 bytes, not 4
    import roboichi.train.muon as M
    sizes = []
    orig = M._batched_newton_schulz
    M._batched_newton_schulz = lambda x, *r: (sizes.append(x.shape[0]), orig(x, *r))[1]
    try:
        d = make("cpu", dtype=torch.float64, shapes=[(6, 6)] * 5)
        set_grads(d, 0, "cpu")
        BatchedMuon(d, workspace_mib=600 / 2**20, **kw()).step()
    finally:
        M._batched_newton_schulz = orig
    assert sizes == [2, 2, 1]


@pytest.mark.parametrize("device", DEV)
@pytest.mark.parametrize("shapes", [[(8, 8)], [(8, 8)] * 3 + [(6, 10), (10, 6)]], ids=["singleton", "multi"])
def test_bf16_params_no_nesterov_buffer_parity(device, shapes):
    a, b = make(device, dtype=torch.bfloat16, shapes=shapes), make(device, dtype=torch.bfloat16, shapes=shapes)
    oa = torch.optim.Muon(a, nesterov=False, **kw())
    ob = BatchedMuon(b, nesterov=False, **kw())
    for s in range(4):
        set_grads(a, s, device)
        set_grads(b, s, device)
        oa.step()
        ob.step()
        for pa, pb, ba, bb in zip(a, b, bufs(oa, a), bufs(ob, b)):
            assert torch.equal(pa, pb) and torch.equal(ba, bb)  # delegated to torch's own path: bit-identical


@pytest.mark.parametrize("workspace_mib", [64, 0.001])
def test_chunking_matches(workspace_mib):
    a, b = make("cpu"), make("cpu")
    oa = BatchedMuon(groups(a), **kw())
    ob = BatchedMuon(groups(b), workspace_mib=workspace_mib, **kw())
    for s in range(3):
        set_grads(a, s, "cpu")
        set_grads(b, s, "cpu")
        oa.step()
        ob.step()
    for pa, pb in zip(a, b):
        torch.testing.assert_close(pb, pa, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("src,dst", [(torch.optim.Muon, BatchedMuon), (BatchedMuon, torch.optim.Muon),
                                     (BatchedMuon, BatchedMuon)])
def test_state_dict_roundtrip_and_post_load_step(src, dst):
    a, b = make("cpu"), make("cpu")
    o1 = src(groups(a), **kw())
    ref = torch.optim.Muon(groups(b), **kw())
    for s in range(2):
        set_grads(a, s, "cpu")
        set_grads(b, s, "cpu")
        o1.step()
        ref.step()
    sd = o1.state_dict()
    assert sd["param_groups"] == ref.state_dict()["param_groups"]
    assert all(set(v) == {"momentum_buffer"} for v in sd["state"].values())
    c = [torch.nn.Parameter(p.detach().clone()) for p in a]
    o2 = dst(groups(c), **kw())
    o2.load_state_dict(copy.deepcopy(sd))
    for ba, bb in zip(bufs(ref, b), bufs(o2, c)):
        torch.testing.assert_close(bb, ba, rtol=1e-6, atol=1e-7)
    set_grads(b, 7, "cpu")
    set_grads(c, 7, "cpu")
    ref.step()
    o2.step()
    for pc, pr in zip(c, b):
        torch.testing.assert_close(pc, pr, rtol=1e-5, atol=1e-6)
    for ba, bb in zip(bufs(ref, b), bufs(o2, c)):
        torch.testing.assert_close(bb, ba, rtol=1e-5, atol=1e-6)


def test_all_no_grad_noop():
    ps = make("cpu")
    before = [p.detach().clone() for p in ps]
    o = BatchedMuon(groups(ps), **kw())
    o.step()
    assert not o.state
    for p, q in zip(ps, before):
        assert torch.equal(p, q)


def test_late_group_validation_leaves_params_untouched():
    ps = make("cpu", shapes=[(8, 8)] * 2)
    o = BatchedMuon(ps, **kw())
    vec = torch.nn.Parameter(torch.randn(8))
    o.add_param_group({"params": [vec]})
    set_grads(ps, 0, "cpu")
    vec.grad = torch.randn(8)
    before = [p.detach().clone() for p in ps + [vec]]
    with pytest.raises(ValueError):
        o.step()
    assert vec not in o.state
    assert torch.equal(vec, before[-1])
    # invalid NS settings are rejected before decay too
    for bad in (dict(ns_steps=100), dict(ns_steps=1.5), dict(ns_coefficients=(1.0, 2.0))):
        q = make("cpu", shapes=[(8, 8)])
        ob = BatchedMuon(q, **kw())
        ob.param_groups[0].update(bad)
        set_grads(q, 0, "cpu")
        w = q[0].detach().clone()
        with pytest.raises(ValueError):
            ob.step()
        assert torch.equal(q[0], w) and not ob.state


def test_sparse_and_complex_rejected():
    p = torch.nn.Parameter(torch.randn(4, 4))
    p.grad = torch.randn(4, 4).to_sparse()
    with pytest.raises(RuntimeError):
        BatchedMuon([p], **kw()).step()
    c = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.complex64))
    c.grad = torch.randn(4, 4, dtype=torch.complex64)
    with pytest.raises(RuntimeError):
        BatchedMuon([c], **kw()).step()


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.ModuleDict({"core": torch.nn.Linear(8, 8, bias=False)})
        self.head = torch.nn.Linear(8, 4)


def test_trainer_impl_selection():
    o = copy.deepcopy(DEFAULTS["optim"])
    assert DEFAULTS["optim"]["muon_impl"] == "batched"
    assert isinstance(build_optimizers(_Tiny(), o)["muon"], BatchedMuon)
    o["muon_impl"] = "torch"
    opt = build_optimizers(_Tiny(), o)["muon"]
    assert type(opt) is torch.optim.Muon
    o["muon_impl"] = "batched"
    assert isinstance(build_optimizers(_Tiny(), o)["muon"], BatchedMuon)
    o["muon_impl"] = "bogus"
    with pytest.raises(ValueError):
        build_optimizers(_Tiny(), o)


@pytest.mark.parametrize("device", DEV)
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("workspace_mib", [16, 0.002])  # tiny workspace splits a stacked param across chunks
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stacked_3d_equals_torch_per_slice(device, nesterov, workspace_mib, dtype):
    if dtype == torch.bfloat16 and nesterov is False:
        pytest.skip("bf16 without nesterov delegates to torch (covered by the 2-D parity test)")
    shapes = [(5, 24, 12), (4, 12, 24), (3, 16, 16)]
    stacked = make(device, shapes=shapes, dtype=dtype)
    sliced = [[torch.nn.Parameter(p.detach()[i].clone()) for i in range(p.shape[0])] for p in stacked]
    flat = [q for g in sliced for q in g]
    oa = torch.optim.Muon(flat, nesterov=nesterov, **kw())
    ob = BatchedMuon(stacked, nesterov=nesterov, workspace_mib=workspace_mib, **kw())
    t = tols(device, dtype)
    for s in range(4):
        set_grads(stacked, s, device)
        for p, g in zip(stacked, sliced):
            for i, q in enumerate(g):
                q.grad = p.grad[i].clone()
        oa.step()
        ob.step()
        for p, g in zip(stacked, sliced):
            torch.testing.assert_close(p, torch.stack([q.detach() for q in g]), **t)
            torch.testing.assert_close(ob.state[p]["momentum_buffer"], torch.stack([oa.state[q]["momentum_buffer"] for q in g]), **t)


def test_3d_mixed_with_2d_and_torch_impl_rejects_3d():
    ps = make("cpu", shapes=[(4, 8, 8), (8, 8)])
    o = BatchedMuon(ps, **kw())
    set_grads(ps, 0, "cpu")
    o.step()
    assert o.state[ps[0]]["momentum_buffer"].shape == (4, 8, 8)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.ParameterDict({"core": torch.nn.Parameter(torch.randn(2, 8, 8))})

    opt = copy.deepcopy(DEFAULTS["optim"])
    assert isinstance(build_optimizers(M(), opt)["muon"], BatchedMuon)
    opt["muon_impl"] = "torch"
    with pytest.raises(ValueError, match="3-D"):
        build_optimizers(M(), opt)
