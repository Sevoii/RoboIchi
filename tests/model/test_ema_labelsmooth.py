# SPDX-License-Identifier: Apache-2.0
"""EMA of weights (train.ema_*) and legal-only label smoothing (loss.label_smoothing)."""
import copy
import json

import pytest
import torch
import torch.nn.functional as F

from roboichi.model import MahjongModel, preset
from roboichi.model.loss import LossConfig, policy_terms, pretrain_loss, smoothed_policy_ce
from roboichi.data.pretrain import expand_dec_mask
from roboichi.train import ckpt
from roboichi.train.pretrain import Trainer, load_config


def _cfg(*extra):
    return load_config(None, ["model.preset=\"tiny\"", "train.device=\"cpu\"", "train.amp=\"none\"",
                              "data.tokens_per_batch=1024", "train.tokens_per_step=1024", "optim.warmup_steps=2",
                              "train.max_steps=50", "train.keep_last=3", *extra])


def _mk(cfg, d, tmp_path, batches):
    return Trainer(copy.deepcopy(cfg), tmp_path / d, train_factory=lambda e: iter(batches), val_batches=batches[:1])


def _raw(t):
    return {k: v.detach().clone() for k, v in t.model.state_dict().items()}


# ---- EMA ------------------------------------------------------------------------------------------------------------
def test_ema_matches_reference_recursion(tmp_path, small_batches):
    dec = 0.9
    t = _mk(_cfg(f"train.ema_decay={dec}", "train.ema_start_step=1"), "a", tmp_path, small_batches)
    ref = [p.detach().clone() for p in t.model.parameters()]
    for _ in range(5):
        t.train_step()
        cur = [p.detach() for p in t.model.parameters()]
        ref = [c.clone() for c in cur] if t.step <= 1 else [dec * r + (1 - dec) * c for r, c in zip(ref, cur)]
    for e, r in zip(t.ema, ref):
        assert torch.allclose(e, r, rtol=1e-5, atol=1e-7)
    assert t.step == 5


def test_ema_skipped_steps_do_not_update(tmp_path, small_batches, monkeypatch):
    t = _mk(_cfg("train.ema_decay=0.9"), "a", tmp_path, small_batches)
    t.train_step()
    before = [e.clone() for e in t.ema]
    monkeypatch.setattr("roboichi.train.pretrain.math.isfinite", lambda x: False)  # force a skipped attempt
    rec = t.train_step()
    assert rec["skipped"]
    assert all(torch.equal(a, b) for a, b in zip(before, t.ema))
    monkeypatch.undo()
    t.train_step()
    assert not all(torch.equal(a, b) for a, b in zip(before, t.ema))


def test_ema_off_by_default(tmp_path, small_batches):
    t = _mk(_cfg(), "a", tmp_path, small_batches)
    assert t.ema is None and "ema" not in t.state()
    assert set(t.evaluate_all()) == set(t.evaluate())


def test_ema_eval_swap_restores_raw_exactly(tmp_path, small_batches):
    t = _mk(_cfg("train.ema_decay=0.5"), "a", tmp_path, small_batches)
    for _ in range(3):
        t.train_step()
    raw, ema = _raw(t), [e.clone() for e in t.ema]
    with t.ema_weights():
        for p, e in zip(t.model.parameters(), ema):
            assert torch.equal(p, e)
    for k, v in t.model.state_dict().items():
        assert torch.equal(v, raw[k]), k
    assert all(torch.equal(a, b) for a, b in zip(ema, t.ema))
    rec = t.evaluate_all()
    assert "val/policy_nll" in rec and "val_ema/policy_nll" in rec
    assert all(torch.equal(v, raw[k]) for k, v in t.model.state_dict().items())
    assert rec["val/policy_nll"] != rec["val_ema/policy_nll"]
    t.cfg["train"]["ema_eval"] = "ema"
    assert not any(k.startswith("val/") for k in t.evaluate_all())


def test_ema_buffers_are_copied_not_averaged(tmp_path, small_batches):
    t = _mk(_cfg("train.ema_decay=0.5", "moe.balance=\"bias\""), "a", tmp_path, small_batches)
    for _ in range(3):
        t.train_step()
    buf = {k: v.clone() for k, v in t.model.named_buffers()}
    sd = t.ema_state_dict()
    assert set(sd) == set(t.model.state_dict())
    for k, v in t.model.named_buffers():
        if k in sd:
            assert torch.equal(sd[k], buf[k])
    assert any("bias" in k for k in buf)


def test_ema_checkpoint_roundtrip_exact_resume(tmp_path, small_batches):
    cfg = _cfg("train.ema_decay=0.9")
    a = _mk(cfg, "a", tmp_path, small_batches)
    for _ in range(3):
        a.train_step()
    ck = a.save()
    b = _mk(cfg, "b", tmp_path, small_batches)
    b.load(ck)
    assert all(torch.equal(x, y) for x, y in zip(a.ema, b.ema))
    ra = [a.train_step()["loss/total"] for _ in range(3)]
    rb = [b.train_step()["loss/total"] for _ in range(3)]
    assert ra == rb
    assert all(torch.equal(x, y) for x, y in zip(a.ema, b.ema))
    assert a.evaluate_all() == b.evaluate_all()


def test_ema_resume_settings_checked(tmp_path, small_batches):
    a = _mk(_cfg("train.ema_decay=0.9"), "a", tmp_path, small_batches)
    a.train_step()
    ck = a.save()
    for extra in (["train.ema_decay=0.99"], ["train.ema_decay=0.9", "train.ema_start_step=5"], []):
        b = _mk(_cfg(*extra), "b", tmp_path, small_batches)
        with pytest.raises(ValueError, match="ema_"):
            b.load(ck)
    # legacy-style checkpoint (no EMA) resumed with EMA on: needs the override, shadow restarts from the weights
    plain = _mk(_cfg(), "p", tmp_path, small_batches)
    plain.train_step()
    pck = plain.save()
    c = _mk(_cfg("train.ema_decay=0.9"), "c", tmp_path, small_batches)
    with pytest.raises(ValueError, match="ema_decay"):
        c.load(pck)
    with pytest.warns(UserWarning, match="EMA restarts"):
        c.load(pck, allow_config_change=True)
    assert all(torch.equal(e, p) for e, p in zip(c.ema, c.model.parameters()))
    # ema_eval / best_on are irrelevant while EMA is off on both sides
    d = _mk(_cfg("train.ema_eval=\"raw\""), "d", tmp_path, small_batches)
    d.load(pck)


def test_best_export_holds_ema_weights(tmp_path, small_batches):
    t = _mk(_cfg("train.ema_decay=0.5"), "a", tmp_path, small_batches)
    for _ in range(3):
        t.train_step()
    t.save(best=True)
    w = ckpt.load_model_weights(t.run_dir)
    sd = t.ema_state_dict()
    assert set(w) == set(sd)
    for k in sd:
        assert torch.equal(w[k], sd[k].cpu()), k
    assert any(not torch.equal(w[k], v) for k, v in t.model.state_dict().items())  # differs from raw
    best = ckpt.resolve_best(t.run_dir)
    assert json.loads((best / "config.json").read_text())["export"]["weights"] == "ema"
    assert json.loads((t.run_dir / "best.json").read_text())["export"]["weights"] == "ema"
    from safetensors import safe_open
    with safe_open(best / "model.safetensors", "pt") as f:
        assert f.metadata()["weights"] == "ema" and f.metadata()["ema_decay"] == "0.5"
    # the training checkpoint itself keeps the raw model weights
    msd, _ = ckpt.load_checkpoint(t.latest())
    assert all(torch.equal(msd[k], v.cpu()) for k, v in t.model.state_dict().items())


def test_best_export_raw_when_selected_raw(tmp_path, small_batches):
    t = _mk(_cfg("train.ema_decay=0.5", "train.best_on=\"raw\""), "a", tmp_path, small_batches)
    for _ in range(2):
        t.train_step()
    t.save(best=True)
    w = ckpt.load_model_weights(t.run_dir)
    assert all(torch.equal(w[k], v) for k, v in t.model.state_dict().items())
    assert json.loads((ckpt.resolve_best(t.run_dir) / "config.json").read_text())["export"]["weights"] == "raw"
    with pytest.raises(ValueError, match="best_on"):
        _mk(_cfg("train.ema_decay=0.5", "train.best_on=\"ema\"", "train.ema_eval=\"raw\""), "b", tmp_path, small_batches)


def test_run_loop_selects_best_on_ema(tmp_path, small_batches):
    t = _mk(_cfg("train.ema_decay=0.9", "train.max_steps=4", "train.eval_every=2", "train.ckpt_every=100", "train.log_every=100"),
            "a", tmp_path, small_batches)
    t.run()
    lines = [json.loads(x) for x in (t.run_dir / "metrics.jsonl").read_text().splitlines()]
    evs = [x for x in lines if "val_ema/policy_nll" in x]
    assert len(evs) == 2 and all("val/policy_nll" in x for x in evs)
    assert t.best_val == min(x["val_ema/policy_nll"] for x in evs)
    assert t.best_weights == "ema"


# ---- label smoothing -------------------------------------------------------------------------------------------------
NO_AUX = dict(w_next_kind=0, w_next_actor=0, w_next_tile=0, w_tenpai=0, w_waits=0, w_shanten=0, w_outcome=0, w_lb=0, w_z=0)


@pytest.fixture(scope="module")
def tiny_out(batch):
    torch.manual_seed(0)
    m = MahjongModel(preset("tiny"))
    with torch.no_grad():
        return m(batch)


def test_label_smoothing_zero_equals_current(batch, tiny_out):
    t0, terms0, _ = pretrain_loss(tiny_out, batch, LossConfig())
    t1, terms1, _ = pretrain_loss(tiny_out, batch, LossConfig(label_smoothing=0.0))
    assert torch.equal(t0, t1) and "policy_smooth" not in terms1
    assert set(terms0) == set(terms1)
    # the previous formula, spelled out
    ce, _ = policy_terms(tiny_out, batch)
    w = batch["dec_weight"].float()
    ref = torch.where(w > 0, ce, 0.0).mul(w).sum() / w.sum()
    assert torch.equal(terms1["policy"], ref)
    # eps = 0 through the smoothing function itself is the plain CE
    assert torch.equal(smoothed_policy_ce(tiny_out, batch, 0.0)[w > 0], ce[w > 0])


def test_label_smoothing_legal_only_and_brute_force(batch, tiny_out):
    eps = 0.1
    ks, w = batch["dec_kan_select"], batch["dec_weight"].float()
    bits = expand_dec_mask(batch["dec_mask"])
    ce_s = smoothed_policy_ce(tiny_out, batch, eps)
    assert torch.isfinite(ce_s[w > 0]).all()
    checked = 0
    for i in torch.nonzero(w > 0).flatten().tolist():
        n = 34 if ks[i] else 46
        logits = tiny_out["kan_select" if ks[i] else "policy"][i, :n].double()
        legal = bits[i, :n]
        tgt = torch.zeros(n, dtype=torch.double)
        tgt[int(batch["dec_target"][i])] += 1 - eps
        tgt[legal] += eps / int(legal.sum())
        assert (tgt[~legal] == 0).all() and abs(float(tgt.sum()) - 1) < 1e-12  # no mass on illegal actions
        lp = F.log_softmax(logits, -1)
        ref = -(tgt[legal] * lp[legal]).sum()
        assert abs(float(ref) - float(ce_s[i])) < 1e-4 * max(1.0, abs(float(ref))), i
        checked += 1
    assert checked > 3
    # total / terms: unsmoothed policy NLL is kept, smoothed logged separately and used in the total
    cfg = LossConfig(label_smoothing=eps, **NO_AUX)
    total, terms, _ = pretrain_loss(tiny_out, batch, cfg)
    base = pretrain_loss(tiny_out, batch, LossConfig(**NO_AUX))
    assert torch.equal(terms["policy"], base[1]["policy"])
    assert torch.allclose(total, terms["policy_smooth"]) and terms["policy_smooth"] != terms["policy"]
    exp = torch.where(w > 0, ce_s, 0.0).mul(w).sum() / w.sum()
    assert torch.allclose(terms["policy_smooth"], exp)


def test_label_smoothing_kan_select_rows_synthetic():
    """Hand-built rows: policy rows and kan-select rows, brute-force reference, illegal actions get exactly 0 mass."""
    torch.manual_seed(1)
    legal_sets = [[0, 3, 7, 45], [1, 2], [5, 6, 9], [10, 11, 12, 33], [4, 8]]
    ks = torch.tensor([False, False, True, True, True])
    tgt = torch.tensor([3, 2, 9, 12, 8])
    mask = torch.tensor([sum(1 << a for a in ls) for ls in legal_sets], dtype=torch.int64)
    batch = {"dec_kan_select": ks, "dec_target": tgt, "dec_mask": mask, "dec_weight": torch.ones(5)}
    bits = expand_dec_mask(mask)
    out = {"policy": torch.randn(5, 46, dtype=torch.double).masked_fill(~bits, float("-inf")),
           "kan_select": torch.randn(5, 34, dtype=torch.double).masked_fill(~bits[:, :34], float("-inf"))}
    eps = 0.25
    got = smoothed_policy_ce(out, batch, eps)
    for i, ls in enumerate(legal_sets):
        n = 34 if ks[i] else 46
        legal = [a for a in ls if a < n]
        lp = F.log_softmax(out["kan_select" if ks[i] else "policy"][i], -1)
        t = torch.zeros(n, dtype=torch.double)
        t[int(tgt[i])] += 1 - eps
        for a in legal:
            t[a] += eps / len(legal)
        assert t.sum().item() == pytest.approx(1.0) and (t[[a for a in range(n) if a not in legal]] == 0).all()
        assert float(got[i]) == pytest.approx(-sum(float(t[a] * lp[a]) for a in legal), abs=1e-9)


def test_label_smoothing_gradient_finite_and_validated(batch):
    torch.manual_seed(0)
    m = MahjongModel(preset("tiny"))
    out = m(batch)
    loss, _, _ = pretrain_loss(out, batch, LossConfig(label_smoothing=0.2))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError, match="label_smoothing"):
            pretrain_loss(out, batch, LossConfig(label_smoothing=bad))


def test_label_smoothing_val_nll_unsmoothed_and_resume_guard(tmp_path, small_batches):
    a = _mk(_cfg(), "a", tmp_path, small_batches)
    s = _mk(_cfg("loss.label_smoothing=0.1"), "s", tmp_path, small_batches)
    s.model.load_state_dict(a.model.state_dict())
    assert a.evaluate()["val/policy_nll"] == s.evaluate()["val/policy_nll"]  # comparable across runs
    rec = s.train_step()
    assert "loss/policy_smooth" in rec and "loss/policy" in rec
    ck = s.save()
    with pytest.raises(ValueError, match="loss"):
        _mk(_cfg(), "b", tmp_path, small_batches).load(ck)
    _mk(_cfg("loss.label_smoothing=0.1"), "c", tmp_path, small_batches).load(ck)


def test_options_off_loss_unchanged(batch, tiny_out):
    """Default config: terms and total are exactly the pre-change formula (no extra terms)."""
    total, terms, _ = pretrain_loss(tiny_out, batch, LossConfig())
    assert "policy_smooth" not in terms
    ce, _ = policy_terms(tiny_out, batch)
    w = batch["dec_weight"].float()
    assert torch.equal(terms["policy"], torch.where(w > 0, ce, 0.0).mul(w).sum() / w.sum())
