# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn.functional as F

from roboichi.model.backbone import MoEFFN
from roboichi.model.config import preset
from roboichi.model.loss import IGNORE, _sum_ce

cuda = pytest.mark.skipif(not torch.cuda.is_available() or not hasattr(torch, "_grouped_mm"), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("skew", [False, True])
def test_grouped_dispatch_matches_loop(skew):
    torch.manual_seed(0)
    m = MoEFFN(preset("tiny")).cuda()
    x = torch.randn(3, 70, 128, device="cuda")
    ids = torch.randint(0, 4, (3, 70), device="cuda")
    if skew:
        ids[ids == 2] = 0  # empty expert + unaligned sizes
    outs, grads = [], []
    for grouped in (False, True):
        m.zero_grad()
        xx = x.clone().requires_grad_()
        flat = xx.reshape(-1, 128)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            route = m._route(ids.reshape(-1))
            r = m._grouped(flat, route) if grouped else m._looped(flat, route)
        r.float().square().sum().backward()
        outs.append(r.float()), grads.append((xx.grad, m.experts[0].up.weight.grad.clone(), m.experts[3].down.weight.grad.clone()))
    assert torch.allclose(outs[0], outs[1], atol=2e-2, rtol=2e-2)
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=5e-2, rtol=5e-2)


def test_sum_ce_ignore_index_equals_masked():
    logits = torch.randn(2, 5, 7, requires_grad=True)
    t = torch.randint(0, 7, (2, 5))
    t[0, :2] = IGNORE
    keep = t != IGNORE
    ref = F.cross_entropy(logits[keep], t[keep], reduction="sum")
    assert torch.allclose(_sum_ce(logits, t), ref)
    allign = torch.full((2, 5), IGNORE)
    z = _sum_ce(logits, allign)
    assert z.item() == 0.0
    z.backward()  # still attached to the graph
