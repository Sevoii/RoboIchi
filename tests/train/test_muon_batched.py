# SPDX-License-Identifier: Apache-2.0
import copy

import pytest
import torch

from roboichi.train.muon import BatchedMuon

SHAPES = [(16, 16)] * 5 + [(24, 12)] * 3 + [(12, 24)] * 3 + [(8, 40), (40, 8), (7, 7)]
DEV = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make(device, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, generator=g).to(device)) for s in SHAPES]


def groups(ps):
    return [{"params": ps[:8]}, {"params": ps[8:], "lr": 3e-3, "weight_decay": 0.1}]


def kw():
    return dict(lr=1e-2, weight_decay=0.02, momentum=0.9, adjust_lr_fn="match_rms_adamw")


def set_grads(ps, step, device, skip=()):
    g = torch.Generator().manual_seed(100 + step)
    for i, p in enumerate(ps):
        gr = torch.randn(p.shape, generator=g).to(device)
        p.grad = None if i in skip else gr


@pytest.mark.parametrize("device", DEV)
@pytest.mark.parametrize("nesterov", [True, False])
def test_matches_torch(device, nesterov):
    a, b = make(device), make(device)
    oa = torch.optim.Muon(groups(a), nesterov=nesterov, **kw())
    ob = BatchedMuon(groups(b), nesterov=nesterov, **kw())
    tol = dict(rtol=1e-5, atol=1e-6) if device == "cpu" else dict(rtol=2e-2, atol=2e-3)
    for s in range(5):
        skip = (2, 9) if s == 3 else ()  # params without grad are skipped, state untouched
        set_grads(a, s, device, skip)
        set_grads(b, s, device, skip)
        oa.step()
        ob.step()
        for pa, pb in zip(a, b):
            torch.testing.assert_close(pb, pa, **tol)
    for pa, pb in zip(a, b):
        assert (pa in oa.state) == (pb in ob.state)


def test_state_dict_roundtrip():
    a, b = make("cpu"), make("cpu")
    oa = torch.optim.Muon(groups(a), **kw())
    ob = BatchedMuon(groups(b), **kw())
    for s in range(2):
        set_grads(a, s, "cpu")
        set_grads(b, s, "cpu")
        oa.step()
        ob.step()
    sd_t, sd_b = oa.state_dict(), ob.state_dict()
    assert sd_t["param_groups"] == sd_b["param_groups"]
    assert set(sd_b["state"][0]) == {"momentum_buffer"}
    # torch state_dict -> BatchedMuon, batched state_dict -> BatchedMuon (fresh params copied from current)
    for sd in (sd_t, sd_b):
        c = [torch.nn.Parameter(p.detach().clone()) for p in b]
        oc = BatchedMuon(groups(c), **kw())
        oc.load_state_dict(copy.deepcopy(sd))
        set_grads(a, 7, "cpu")
        set_grads(c, 7, "cpu")
        ref = [torch.nn.Parameter(p.detach().clone()) for p in a]
        orf = torch.optim.Muon(groups(ref), **kw())
        orf.load_state_dict(copy.deepcopy(sd_t))
        for p, q in zip(ref, a):
            p.grad = q.grad.clone()
        orf.step()
        oc.step()
        for pc, pr in zip(c, ref):
            torch.testing.assert_close(pc, pr, rtol=1e-5, atol=1e-6)
    # and torch Muon can load the batched state dict
    d = [torch.nn.Parameter(p.detach().clone()) for p in b]
    torch.optim.Muon(groups(d), **kw()).load_state_dict(copy.deepcopy(sd_b))


def test_all_no_grad_noop():
    ps = make("cpu")
    before = [p.detach().clone() for p in ps]
    BatchedMuon(groups(ps), **kw()).step()
    for p, q in zip(ps, before):
        assert torch.equal(p, q)
