# SPDX-License-Identifier: Apache-2.0
import copy

import numpy as np
import pytest
import torch

from roboichi.data.pretrain import collate_pretrain
from roboichi.model import MahjongModel, preset
from roboichi.model.backbone import MoEFFN
from roboichi.model.loss import LossConfig, policy_terms, pretrain_loss
from roboichi.train.pretrain import DEFAULTS, Trainer, build_optimizers, load_config, lr_scale


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MahjongModel(preset("tiny")).eval()


def hidden(m, b, forced=None):
    return m.backbone(m.embed(b), b["attention_mask"], forced)


def test_shapes(model, batch):
    out = model(batch, with_q=True)
    n = len(batch["dec_pos"])
    B, L = batch["kind"].shape
    assert out["policy"].shape == (n, 46) and out["kan_select"].shape == (n, 34)
    assert out["q_logits"].shape == (n, 46, model.cfg.q_bins)
    assert out["waits"].shape == (n, 3, 34) and out["tenpai"].shape == (n, 3)
    assert out["next"]["kind"].shape[:2] == (B, L)
    assert out["experts"].shape == (model.cfg.n_core, B, L)
    loss, terms, _ = pretrain_loss(out, batch, LossConfig(), model.heads.hl)
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in terms.values())
    assert (batch["attention_mask"].sum(1) < L).any(), "fixture must contain padding"


def test_causality(model, batch):
    h0, _, _ = hidden(model, batch)
    rng = np.random.default_rng(0)
    b = batch["kind"].shape[0] - 1
    length = int(batch["attention_mask"][b].sum())
    t = length // 2
    pert = {k: v.clone() for k, v in batch.items()}
    pert["kind"][b, t + 1:length] = torch.from_numpy(rng.integers(0, 21, length - t - 1)).to(torch.uint8)
    pert["tile"][b, t + 1:length] = torch.from_numpy(rng.integers(0, 34, length - t - 1)).to(torch.uint8)
    pert["numeric"][b, t + 1:length] += 1.0
    pert["hand"][b, t + 1:length] = 2
    h1, _, _ = hidden(model, pert)
    assert not torch.allclose(h0[b, t + 1:length], h1[b, t + 1:length])
    torch.testing.assert_close(h0[b, :t + 1], h1[b, :t + 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h0[:b], h1[:b], atol=1e-5, rtol=1e-5)


def test_padding_invariance(model, samples):
    a, others = samples[0], samples[1:3]
    longest = max(others, key=lambda s: len(s["kind"]))
    alone = collate_pretrain([a], pad_to_multiple=1)
    padded = collate_pretrain([longest, a], pad_to_multiple=256)  # a is row 1, padded
    la = len(a["kind"])
    assert padded["kind"].shape[1] > la
    ha, _, _ = hidden(model, alone)
    hb, _, _ = hidden(model, padded)
    torch.testing.assert_close(ha[0, :la], hb[1, :la], atol=1e-5, rtol=1e-5)
    oa, ob = model(alone), model(padded)
    rows_b = padded["dec_batch"] == 1
    torch.testing.assert_close(oa["policy"], ob["policy"][rows_b], atol=1e-5, rtol=1e-5)


def test_routing_reuse_and_forcing(model, batch, monkeypatch):
    calls = []
    orig = MoEFFN.forward

    def spy(self, x, ids=None, valid=None):
        res = orig(self, x, ids, valid)
        calls.append((self, None if ids is None else ids.clone(), res[1].clone()))
        return res

    monkeypatch.setattr(MoEFFN, "forward", spy)
    out = model(batch)
    cfg = model.cfg
    assert len(calls) == cfg.n_core * cfg.n_loops
    for i, (mod, given, returned) in enumerate(calls):
        j = i % cfg.n_core
        first = calls[j][2]
        if i < cfg.n_core:
            assert given is None
        else:
            assert torch.equal(given, first) and torch.equal(returned, first)
        assert mod is model.backbone.core[j].ffn
    assert torch.equal(out["experts"][0], calls[0][2])
    calls.clear()
    forced = model(batch, forced_experts=out["experts"])
    assert all(c[1] is not None for c in calls)
    torch.testing.assert_close(forced["policy"], out["policy"], atol=1e-6, rtol=0)
    other = model(batch, forced_experts=(out["experts"] + 1) % cfg.n_experts)
    assert not torch.allclose(other["policy"], out["policy"])


def test_illegal_actions_and_forced_loss(model, batch):
    out = model(batch)
    ks = batch["dec_kan_select"]
    legal = ((batch["dec_mask"][:, None] >> torch.arange(46)) & 1).bool()
    probs = out["policy"].softmax(-1)[~ks]
    assert (probs[~legal[~ks]] == 0).all()
    assert torch.allclose(probs.sum(-1), torch.ones(len(probs)))
    kan_legal = legal[:, :34]
    kp = out["kan_select"][ks].softmax(-1)
    assert (kp[~kan_legal[ks]] == 0).all()
    # targets are legal
    assert legal[~ks].gather(1, batch["dec_target"][~ks][:, None]).all()
    # forced decisions (weight 0) contribute nothing, whatever their target
    w = batch["dec_weight"]
    assert (w == 0).any()
    cfg0 = LossConfig(w_next_kind=0, w_next_actor=0, w_next_tile=0, w_tenpai=0, w_waits=0, w_shanten=0,
                      w_outcome=0, w_lb=0, w_z=0)
    base, _, _ = pretrain_loss(out, batch, cfg0)
    b2 = dict(batch)
    b2["dec_target"] = torch.where(w == 0, (batch["dec_target"] + 1) % 34, batch["dec_target"])
    again, _, _ = pretrain_loss(out, b2, cfg0)
    assert torch.equal(base, again)
    b3 = dict(batch, dec_weight=torch.zeros_like(w))
    assert pretrain_loss(out, b3, cfg0)[0] == 0
    ce, _ = policy_terms(out, batch)
    assert torch.isfinite(ce[w > 0]).all()


def test_overfit_one_batch(small_batches):
    torch.manual_seed(0)
    b = small_batches[0]
    m = MahjongModel(preset("tiny"))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    cfg = LossConfig()
    first = None
    for i in range(300):
        loss, terms, _ = pretrain_loss(m(b), b, cfg)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else float(terms["policy"])
    assert float(terms["policy"]) < 0.05 < first


def test_gradients_flow_everywhere(small_batches):
    m = MahjongModel(preset("tiny"))
    b = small_batches[0]
    cfg = LossConfig(w_q=0.0)
    loss, _, _ = pretrain_loss(m(b), b, cfg)
    loss.backward()
    dead = [n for n, p in m.named_parameters()
            if p.grad is None and not n.startswith(("heads.q.", "embed.hands4", "embed.cat.target"))]
    assert not dead, dead


def test_grad_checkpoint_matches(small_batches):
    b = small_batches[0]
    torch.manual_seed(0)
    a = MahjongModel(preset("tiny"))
    c = MahjongModel(preset("tiny", grad_checkpoint=True))
    c.load_state_dict(a.state_dict())
    for m in (a, c):
        m.train()
        pretrain_loss(m(b), b, LossConfig())[0].backward()
    for (n, p), q in zip(a.named_parameters(), c.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4, msg=n)


def test_optimizer_groups_and_schedule():
    m = MahjongModel(preset("tiny"))
    opts = build_optimizers(m, DEFAULTS["optim"])
    muon = {id(p) for g in opts["muon"].param_groups for p in g["params"]}
    adam = {id(p) for g in opts["adamw"].param_groups for p in g["params"]}
    assert not muon & adam and len(muon) + len(adam) == len(list(m.parameters()))
    assert all(p.ndim == 2 for g in opts["muon"].param_groups for p in g["params"])
    o = dict(DEFAULTS["optim"], warmup_steps=10)
    assert lr_scale(0, o, 100) < lr_scale(9, o, 100) == 1.0
    assert lr_scale(100, o, 100) == pytest.approx(o["min_lr_ratio"])
    assert lr_scale(55, dict(o, schedule="wsd"), 100) == 1.0
    cfg = load_config(None, ["train.max_steps=7", "model.preset=\"tiny\"", "name=abc"])
    assert cfg["train"]["max_steps"] == 7 and cfg["model"]["preset"] == "tiny" and cfg["name"] == "abc"
    with pytest.raises(KeyError):
        load_config(None, ["train.nope=1"])


def _cfg(tmp_path):
    cfg = load_config(None, ["model.preset=\"tiny\"", "train.device=\"cpu\"", "train.amp=\"none\"",
                             "data.tokens_per_batch=1024", "train.tokens_per_step=1024",
                             "optim.warmup_steps=2", "train.max_steps=50", "train.keep_last=2"])
    return cfg


def test_checkpoint_roundtrip(tmp_path, small_batches):
    cfg = _cfg(tmp_path)
    factory = lambda epoch: iter(small_batches)  # noqa: E731
    val = small_batches[:1]

    def make(d):
        return Trainer(copy.deepcopy(cfg), tmp_path / d, train_factory=factory, val_batches=val)

    a = make("a")
    for _ in range(3):
        a.train_step()
    ck = a.save()
    ref = [a.train_step()["loss/total"] for _ in range(4)]  # crosses an epoch boundary (4 batches/epoch)
    ev_ref = a.evaluate()["val/policy_nll"]
    b = make("b")
    b.load(ck)
    got = [b.train_step()["loss/total"] for _ in range(4)]
    assert got == ref
    assert b.evaluate()["val/policy_nll"] == ev_ref
    assert b.step == a.step and b.epoch == a.epoch and b.batch_in_epoch == a.batch_in_epoch
    for k in range(5):  # keep_last pruning
        a.train_step()
        a.save()
    assert len(list((tmp_path / "a").glob("ckpt_*.pt"))) == 2
    assert not list((tmp_path / "a").glob("*.tmp"))
