# SPDX-License-Identifier: Apache-2.0
import copy

import torch

from roboichi.model.backbone import MoEFFN
from roboichi.model.config import preset
from roboichi.train.pretrain import Trainer, load_config


def _ffn(balance):
    torch.manual_seed(0)
    return MoEFFN(preset("tiny", moe_balance=balance))


def _cfg(*extra):
    return load_config(None, ["model.preset=\"tiny\"", "train.device=\"cpu\"", "train.amp=\"none\"",
                              "data.tokens_per_batch=1024", "train.tokens_per_step=1024", "optim.warmup_steps=2",
                              "train.max_steps=50", "train.keep_last=2", *extra])


def test_bias_balances_skewed_router():
    m = _ffn("bias")
    with torch.no_grad():
        m.router.weight.copy_(0.05 * torch.randn(4, 128))
        m.router.weight[0] += 0.02  # expert 0 dominates for positive-mean inputs
    x = torch.randn(4, 256, 128).abs()
    loads = []
    for _ in range(400):
        _, ids, _ = m(x)
        load = torch.bincount(ids.flatten(), minlength=4).float() / ids.numel()
        loads.append(load)
        m.update_bias(load, 0.02)
    assert loads[0][0] > 0.9                      # skewed to begin with
    assert (loads[-1] - 0.25).abs().max() < 0.1   # bias pulled it toward uniform
    assert m.route_bias[0] < m.route_bias[1:].min()  # direction: overloaded expert is penalised


def test_bias_steers_selection_but_not_gate():
    m = _ffn("bias")
    x = torch.randn(2, 16, 128)
    with torch.no_grad():
        m.route_bias[3] = 100.0
    out, ids, _ = m(x)
    assert (ids == 3).all()
    ref, _, _ = m(x, ids=ids)             # forced ids: no bias involved, gate = unbiased router probability
    assert torch.allclose(out, ref)
    with torch.no_grad():
        m.route_bias[3] = -100.0
    forced, _, _ = m(x, ids=torch.full_like(ids, 3))
    assert torch.allclose(forced, ref)    # bias value is irrelevant when ids are forced
    probs = m.router(x.reshape(-1, 128)).softmax(-1)
    assert torch.allclose(probs.sum(-1), torch.ones(32))  # gate comes from unbiased softmax (sanity)


def test_bias_checkpointed_loss_mode_unchanged():
    a, b = _ffn("bias"), _ffn("bias")
    a.update_bias(torch.tensor([0.7, 0.1, 0.1, 0.1]), 0.1)
    assert "route_bias" in a.state_dict()
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.route_bias, b.route_bias) and b.route_bias.abs().sum() > 0
    assert "route_bias" not in _ffn("loss").state_dict()  # default state_dict layout unchanged


def test_monitoring_and_bias_mode_train(tmp_path, small_batches):
    cfg = _cfg("moe.balance=\"bias\"", "moe.bias_update=0.05")
    t = Trainer(cfg, tmp_path / "m", train_factory=lambda e: iter(small_batches), val_batches=small_batches[:1])
    assert t.lcfg.w_lb == 0.0
    rec = t.train_step()
    for k in ("moe/share", "moe/ent_tok", "moe/ent_mean", "moe/min_share", "moe/max_share"):
        assert k in rec
    share = torch.tensor(rec["moe/share"])
    assert share.shape == (2, 4) and torch.allclose(share.sum(-1), torch.ones(2), atol=1e-3)
    assert all(b.ffn.route_bias.abs().sum() > 0 for b in t.model.backbone.core)
    ev = t.evaluate()
    assert "val/router_ent_tok" in ev and "val/router_ent_mean" in ev
    # default config keeps the Switch loss
    assert Trainer(_cfg(), tmp_path / "d", train_factory=lambda e: iter(small_batches), val_batches=[]).lcfg.w_lb > 0


def test_low_share_warning(tmp_path, capsys):
    t = Trainer(_cfg(), tmp_path / "w", train_factory=lambda e: iter([]), val_batches=[])
    t.warn_shares(torch.tensor([[0.5, 0.49, 0.01, 0.0], [0.25] * 4]), "unit")
    out = capsys.readouterr().out
    assert "WARNING unit: core block 0 experts [2, 3]" in out and "block 1" not in out


def test_revival_copies_busiest_and_logs(tmp_path, small_batches):
    cfg = _cfg("moe.revive_below=0.02", "moe.revive_noise=0.0")
    t = Trainer(cfg, tmp_path / "r", train_factory=lambda e: iter(small_batches), val_batches=[])
    t.train_step()  # populate optimizer state
    share = torch.tensor([[0.6, 0.3, 0.1, 0.0], [0.25, 0.25, 0.25, 0.25]])
    done = t.revive_dead(share)
    assert done == [(0, 3, 0)]
    f = t.model.backbone.core[0].ffn
    for a, b in zip(f.experts[3].parameters(), f.experts[0].parameters()):
        assert torch.equal(a, b)
    assert torch.equal(f.router.weight[3], f.router.weight[0])
    assert f.router.weight not in t.opts["muon"].state or not t.opts["muon"].state[f.router.weight]
    # noisy revival differs from the source
    t.cfg["moe"]["revive_noise"] = 0.05
    t.revive_dead(share)
    assert not torch.equal(f.experts[3].up.weight, f.experts[0].up.weight)


def test_jitter_only_early_and_training(tmp_path, small_batches):
    cfg = _cfg("moe.jitter_steps=1", "moe.jitter_eps=0.3")
    t = Trainer(cfg, tmp_path / "j", train_factory=lambda e: iter(small_batches), val_batches=[])
    f = t.model.backbone.core[0].ffn
    t.train_step()
    assert f.jitter == 0.3
    t.train_step()
    assert f.jitter == 0.0
    x = torch.randn(2, 8, 128)
    f.jitter = 0.5
    f.eval()
    a, _, _ = f(x)
    b, _, _ = f(x)
    assert torch.equal(a, b)  # no noise in eval
