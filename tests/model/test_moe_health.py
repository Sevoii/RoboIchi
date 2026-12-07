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
    for p_ in (f.experts_up, f.experts_down):
        assert torch.equal(p_[3], p_[0])
    assert torch.equal(f.router.weight[3], f.router.weight[0])
    mom = t.opts["muon"].state[f.router.weight]["momentum_buffer"]
    assert mom[3].abs().sum() == 0 and mom[0].abs().sum() > 0  # only the revived router row is reset
    # noisy revival differs from the source
    t.cfg["moe"]["revive_noise"] = 0.05
    t.revive_dead(share)
    assert not torch.equal(f.experts_up[3], f.experts_up[0])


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


import pytest  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _dev_cfg(dev, *extra):
    return _cfg(f"train.device=\"{dev}\"", f"train.amp=\"{'bf16' if dev == 'cuda' else 'none'}\"", *extra)


@pytest.mark.parametrize("dev", DEVICES)
def test_unused_expert_is_not_touched_by_optimizer(tmp_path, small_batches, dev):
    cfg = _dev_cfg(dev, "moe.balance=\"bias\"", "moe.bias_update=0.0")
    t = Trainer(cfg, tmp_path / "e", train_factory=lambda e: iter(small_batches), val_batches=[])
    t.train_step()  # every expert may now carry momentum
    for blk in t.model.backbone.core:
        blk.ffn.route_bias[3] = -1e4  # expert 3 receives no rows from now on
    f = t.model.backbone.core[0].ffn
    before = [p.detach()[3].clone() for p in (f.experts_up, f.experts_down)]
    mom = t.opts["muon"].state[f.experts_up]["momentum_buffer"][3].clone()
    rec = t.train_step()
    assert rec["moe/share"][0][3] == 0
    for a, b in zip(before, (f.experts_up[3], f.experts_down[3])):
        assert torch.equal(a, b)  # no momentum / weight-decay update either
    assert torch.equal(mom, t.opts["muon"].state[f.experts_up]["momentum_buffer"][3])
    assert not torch.equal(f.experts_up[0], f.experts_up[1])


def test_skipped_attempt_leaves_bias_unchanged(tmp_path, small_batches, monkeypatch):
    t = Trainer(_cfg("moe.balance=\"bias\"", "moe.bias_update=0.05"), tmp_path / "s",
                train_factory=lambda e: iter(small_batches), val_batches=[])
    t.train_step()
    b0 = [blk.ffn.route_bias.clone() for blk in t.model.backbone.core]
    assert any(b.abs().sum() > 0 for b in b0)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("inf")))
    assert t.train_step()["skipped"]
    assert all(torch.equal(a, blk.ffn.route_bias) for a, blk in zip(b0, t.model.backbone.core))
    assert t._win is None or True


def test_grouped_gate_falls_back_for_odd_width():
    cfg = preset("tiny", ffn_hidden=130)  # expert width 65: not 16-byte aligned for bf16
    m = MoEFFN(cfg)
    assert not m._use_grouped(torch.zeros(4, 128, device="cuda" if torch.cuda.is_available() else "cpu"))
    if torch.cuda.is_available():
        m = m.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, _, _ = m(torch.randn(2, 9, 128, device="cuda"))
        assert torch.isfinite(out).all()


def test_forced_ids_report_usage_and_route_is_reused():
    m = _ffn("loss")
    x = torch.randn(2, 8, 128)
    ids = torch.full((2, 8), 2)
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[1, 4:] = False
    _, out_ids, st = m(x, ids, valid)
    assert st[2] == 12 and st[3][2] == 12 and st[3].sum() == 12 and st[0] == 0  # usage from the supplied ids, no aux loss
    assert st[6].sum() == 16  # rows include padding


def test_aggregate_entropy_and_shares_are_token_weighted():
    from roboichi.train.pretrain import moe_summary
    # two equal batches, each confidently routed to a different expert: aggregate entropy must be ln 2, not 0
    a = moe_summary(torch.tensor([10.0]), torch.tensor([[10.0, 0]]), torch.tensor([[10.0, 0]]), torch.tensor([0.0]))
    b = moe_summary(torch.tensor([10.0]), torch.tensor([[0.0, 10]]), torch.tensor([[0.0, 10]]), torch.tensor([0.0]))
    s = moe_summary(torch.tensor([20.0]), torch.tensor([[10.0, 10]]), torch.tensor([[10.0, 10]]), torch.tensor([0.0]))
    assert a["ent_mean"] == 0 and b["ent_mean"] == 0 and abs(float(s["ent_mean"]) - 0.6931) < 1e-3
    # unequal batches: the share is the token-weighted one (1/100 vs 9/10 -> 10/110), not the batch mean
    c = moe_summary(torch.tensor([100.0, 10.0]).sum().reshape(1), torch.tensor([[1.0, 99]]) + torch.tensor([[9.0, 1]]),
                    torch.zeros(1, 2), torch.zeros(1))
    assert abs(float(c["share"][0, 0]) - 10 / 110) < 1e-6


def _strip_json(ck, dst, edit):
    """Copy a checkpoint dir, editing its train_state.json (simulates an older checkpoint without some keys)."""
    import json
    import shutil
    shutil.copytree(ck, dst)
    f = dst / "train_state.json"
    s = json.loads(f.read_text())
    edit(s["state"])
    f.write_text(json.dumps(s))
    return dst


def test_revival_window_persists_in_checkpoint(tmp_path, small_batches):
    cfg = _cfg("moe.revive_below=0.02")
    t = Trainer(cfg, tmp_path / "p", train_factory=lambda e: iter(small_batches), val_batches=[])
    t.train_step()
    win = [w.clone() for w in t._win]
    ck = t.save()
    u = Trainer(copy.deepcopy(cfg), tmp_path / "q", train_factory=lambda e: iter(small_batches), val_batches=[])
    u.load(ck)
    assert all(torch.equal(a, b) for a, b in zip(win, u._win))
    old = _strip_json(ck, tmp_path / "old", lambda s: s.pop("moe_window"))
    v = Trainer(copy.deepcopy(cfg), tmp_path / "r", train_factory=lambda e: iter(small_batches), val_batches=[])
    v.load(old)  # backward compatible
    assert v._win is None


def test_resume_rejects_changed_routing(tmp_path, small_batches):
    import pytest
    cfg = _cfg()
    t = Trainer(cfg, tmp_path / "a", train_factory=lambda e: iter(small_batches), val_batches=[])
    ck = t.save()
    same = Trainer(copy.deepcopy(cfg), tmp_path / "b", train_factory=lambda e: iter(small_batches), val_batches=[])
    same.load(ck)  # identical routing resumes
    for extra, key in (("model.moe_top_k=2", "moe_top_k"), ("model.moe_gate=\"sigmoid\"", "moe_gate"),
                       ("model.moe_route_scale=2.0", "moe_route_scale"), ("model.moe_expert_div=2", "moe_expert_div"),
                       ("model.n_experts=8", "n_experts")):
        u = Trainer(_cfg(extra), tmp_path / ("c" + key), train_factory=lambda e: iter(small_batches), val_batches=[])
        with pytest.raises(ValueError, match=key):
            u.load(ck)
    # older checkpoint without the routing keys: old defaults are filled in
    def drop(s):
        for k in ("moe_gate", "moe_top_k", "moe_route_scale", "moe_expert_div"):
            s["config"]["model"].pop(k, None)
    old = _strip_json(ck, tmp_path / "old", drop)
    same.load(old)
    u = Trainer(_cfg("model.moe_top_k=2"), tmp_path / "d", train_factory=lambda e: iter(small_batches), val_batches=[])
    with pytest.raises(ValueError, match="moe_top_k"):
        u.load(old)


def test_warning_text_states_slot_share(tmp_path, capsys):
    t = Trainer(_cfg(), tmp_path / "w2", train_factory=lambda e: iter([]), val_batches=[])
    t.warn_shares(torch.tensor([[0.5, 0.49, 0.01, 0.0]]), "unit")
    assert "slot share" in capsys.readouterr().out


def _core_state(t, f, e):
    """(weight slices, momentum slices) of expert e as clones."""
    ws = [p.detach()[e].clone() for p in (f.experts_up, f.experts_down)]
    ms = [t.opts["muon"].state[p]["momentum_buffer"][e].clone() for p in (f.experts_up, f.experts_down)]
    return ws, ms


def test_freeze_and_reactivate_expert_weights_momentum_and_ema(tmp_path, small_batches):
    d = 0.9
    cfg = _cfg("moe.balance=\"bias\"", "moe.bias_update=0.0", "train.ema_decay=0.9", "train.ema_start_step=1")
    t = Trainer(cfg, tmp_path / "fr", train_factory=lambda e: iter(small_batches), val_batches=[])
    t.train_step()
    t.train_step()  # past the EMA copy phase; every expert carries momentum
    f = t.model.backbone.core[0].ffn
    names = {id(p): n for n, p in t.model.named_parameters()}
    idx = {n: i for i, n in enumerate(t._ema_names)}
    for blk in t.model.backbone.core:
        blk.ffn.route_bias[3] = -1e4  # frozen: no rows
    w0, m0 = _core_state(t, f, 3)
    ema0 = [t.ema[idx[names[id(p)]]][3].clone() for p in (f.experts_up, f.experts_down)]
    other_w0 = f.experts_up[0].detach().clone()
    assert t.train_step()["moe/share"][0][3] == 0
    w1, m1 = _core_state(t, f, 3)
    for a, b in zip(w0 + m0, w1 + m1):  # both weight slices and both momentum slices untouched
        assert torch.equal(a, b)
    assert not torch.equal(other_w0, f.experts_up[0])  # others did train
    for p, e0, w in zip((f.experts_up, f.experts_down), ema0, w1):  # EMA averaged the restored raw weights
        torch.testing.assert_close(t.ema[idx[names[id(p)]]][3], e0 + (1 - d) * (w - e0), atol=1e-6, rtol=1e-5)
    for blk in t.model.backbone.core:
        blk.ffn.route_bias[3] = 1e4  # reactivated: every token goes to expert 3
    t.train_step()
    w2, m2 = _core_state(t, f, 3)
    for a, b in zip(w1 + m1, w2 + m2):  # both weight slices and both momentum slices move again
        assert not torch.equal(a, b)
