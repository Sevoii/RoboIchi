# SPDX-License-Identifier: Apache-2.0
import copy
import gc
import json

import pytest
import torch

from roboichi.train import ckpt
from roboichi.train.pretrain import Trainer, load_config


def _cfg(*extra):
    return load_config(None, ["model.preset=\"tiny\"", "train.device=\"cpu\"", "train.amp=\"none\"",
                              "data.tokens_per_batch=1024", "train.tokens_per_step=1024", "optim.warmup_steps=2",
                              "train.max_steps=50", "train.keep_last=2", *extra])


def _mk(cfg, d, tmp_path, batches):
    return Trainer(copy.deepcopy(cfg), tmp_path / d, train_factory=lambda e: iter(batches), val_batches=batches[:1])


def test_resume_state_exact_and_best_export(tmp_path, small_batches):
    cfg = _cfg()
    a = _mk(cfg, "a", tmp_path, small_batches)
    for _ in range(3):
        a.train_step()
    ck = a.save(best=True)
    assert {p.name for p in ck.iterdir()} == {"model.safetensors", "train_state.safetensors", "train_state.json"}
    b = _mk(cfg, "b", tmp_path, small_batches)
    b.load(ck)
    for k in a.opts:
        sa, sb = a.opts[k].state_dict(), b.opts[k].state_dict()
        assert sa["param_groups"] == sb["param_groups"]
        assert sa["state"].keys() == sb["state"].keys()
        for i, st in sa["state"].items():
            for n, v in st.items():
                assert torch.equal(v, sb["state"][i][n]), (k, i, n)
    assert [a.train_step()["loss/total"] for _ in range(3)] == [b.train_step()["loss/total"] for _ in range(3)]
    best = ckpt.resolve_best(a.run_dir)
    assert set(ckpt.load_model_weights(a.run_dir)) == set(a.model.state_dict())
    assert json.loads((best / "config.json").read_text())["model"] == cfg["model"]
    assert a.latest() == ck


def test_old_pt_resume_error(tmp_path, small_batches):
    t = _mk(_cfg(), "a", tmp_path, small_batches)
    torch.save({"model": {}}, tmp_path / "ckpt_00000001.pt")
    with pytest.raises(ValueError, match="convert_ckpt"):
        t.load(tmp_path / "ckpt_00000001.pt")


def test_best_export_via_trainer(tmp_path, small_batches):
    t = _mk(_cfg(), "a", tmp_path, small_batches)
    t.train_step()
    t.save(best=True)
    t.train_step()
    t.save(best=True)
    w = ckpt.load_model_weights(t.run_dir)
    assert set(w) == set(t.model.state_dict())
    assert sorted(p.name for p in t.run_dir.glob("best_*")) == ["best_00000001", "best_00000002"]
    assert json.loads((ckpt.resolve_best(t.run_dir) / "config.json").read_text())["model"] == t.cfg["model"]


def test_same_step_resave_and_prune_only_complete(tmp_path, small_batches):
    t = _mk(_cfg(), "a", tmp_path, small_batches)
    t.train_step()
    p1 = t.save()
    t.save()  # same step: existing immutable generation kept
    assert t.checkpoints() == [p1]
    bogus = t.run_dir / "ckpt_00000000"
    bogus.mkdir()
    (bogus / "train_state.json").write_text("{}")
    for _ in range(3):
        t.train_step()
        t.save()
    assert bogus.exists() and len(t.checkpoints()) == 2  # prunes only recognized complete checkpoints


def test_resume_exact_with_skips_revival_and_attempts(tmp_path, small_batches, monkeypatch):
    cfg = _cfg("moe.revive_below=0.02")
    a = _mk(cfg, "a", tmp_path, small_batches)
    a.train_step()
    real = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *x, **k: torch.tensor(float("inf")))
    a.train_step()  # skipped attempt
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", real)
    a.train_step()
    assert a.attempts == 3 and a.step == 2 and a._win is not None
    ck = a.save()

    def cont(t):
        torch.manual_seed(5)
        return [t.train_step()["loss/total"] for _ in range(2)], t.attempts, [w.clone() for w in t._win]

    ref = cont(a)
    b = _mk(cfg, "b", tmp_path, small_batches)
    b.load(ck)
    assert b.attempts == 3
    got = cont(b)
    assert got[0] == ref[0] and got[1] == ref[1] and all(torch.equal(x, y) for x, y in zip(got[2], ref[2]))


def test_resume_requires_matching_schedule(tmp_path, small_batches):
    cfg = _cfg()
    ck = _mk(cfg, "a", tmp_path, small_batches).save()
    # (optim.muon_impl="torch" can no longer be built for MoE models: stacked 3-D experts need BatchedMuon)
    for extra in ("train.max_steps=60", "optim.warmup_steps=5", "optim.schedule=\"wsd\""):
        with pytest.raises(ValueError, match="cannot resume exactly"):
            _mk(_cfg(extra), "b", tmp_path, small_batches).load(ck)
        _mk(_cfg(extra), "c", tmp_path, small_batches).load(ck, allow_config_change=True)


def _legacy_run(tmp_path):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    torch.save({"model": {}}, run / "ckpt_00000005.pt")
    return run


def test_cli_resume_legacy_only_fails_before_writing(tmp_path):
    from roboichi.train.pretrain import main
    run = _legacy_run(tmp_path)
    args = ["--name", "r", "--set", f"runs_dir=\"{(tmp_path / 'runs').as_posix()}\"", "--resume"]
    with pytest.raises(SystemExit, match="convert_ckpt"):
        main(args)
    assert sorted(p.name for p in run.iterdir()) == ["ckpt_00000005.pt"]  # nothing written, no training started
    with pytest.raises(SystemExit, match="no complete checkpoint"):
        main(["--name", "nothing", *args[2:]])
    assert not (tmp_path / "runs" / "nothing").exists()


def test_same_step_skipped_attempt_then_save_resumes_latest(tmp_path, small_batches, monkeypatch):
    cfg = _cfg()
    a = _mk(cfg, "a", tmp_path, small_batches)
    a.train_step()
    p1 = a.save()
    real = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *x, **k: torch.tensor(float("inf")))
    a.train_step()  # skipped: step unchanged, attempts/RNG/batch position advance
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", real)
    p2 = a.save()
    assert p1 != p2 and a.latest() == p2
    b = _mk(cfg, "b", tmp_path, small_batches)
    b.load(a.latest())
    assert (b.step, b.attempts, b._skip) == (a.step, a.attempts, a.batch_in_epoch) and b.attempts == 2


def test_failed_best_export_is_redone_on_resume(tmp_path, small_batches, monkeypatch):
    cfg = _cfg()
    a = _mk(cfg, "a", tmp_path, small_batches)
    a.train_step()
    a.save(best=True)
    a.train_step()
    real = ckpt._replace

    def flaky(src, dst):
        if str(dst).endswith(ckpt.BEST_POINTER):
            raise RuntimeError("crash at pointer swap")
        return real(src, dst)

    monkeypatch.setattr(ckpt, "_replace", flaky)
    with pytest.raises(RuntimeError):
        a.save(best=True)  # checkpoint (with best_step=2) is published, the export is not
    monkeypatch.setattr(ckpt, "_replace", real)
    assert ckpt.best_step(a.run_dir) == 1
    b = _mk(cfg, "a", tmp_path, small_batches)  # same run dir: resume
    b.load(b.latest())
    assert ckpt.best_step(b.run_dir) == 2
    w = ckpt.load_model_weights(b.run_dir)
    assert all(torch.equal(w[k], v) for k, v in b.model.state_dict().items())


@pytest.mark.parametrize("extra", ["train.amp=\"bf16\"", "optim.grad_clip=0.5", "moe.revive_below=0.05",
                                   "loss.w_z=0.5", "optim.lr_adamw=0.002"])
def test_resume_requires_update_affecting_settings(tmp_path, small_batches, extra):
    ck = _mk(_cfg(), "a", tmp_path, small_batches).save()
    with pytest.raises(ValueError, match="cannot resume exactly"):
        _mk(_cfg(extra), "b", tmp_path, small_batches).load(ck)
    _mk(_cfg(extra), "c", tmp_path, small_batches).load(ck, allow_config_change=True)


def test_legacy_checkpoint_without_muon_impl_means_torch(tmp_path, small_batches):
    import shutil
    ck = _mk(_cfg(), "a", tmp_path, small_batches).save()
    old = tmp_path / "old"
    shutil.copytree(ck, old)
    f = old / "train_state.json"
    s = json.loads(f.read_text())
    s["state"]["config"]["optim"].pop("muon_impl")
    f.write_text(json.dumps(s))
    with pytest.raises(ValueError, match="muon_impl"):  # current default is batched
        _mk(_cfg(), "b", tmp_path, small_batches).load(old)
    with pytest.raises(ValueError, match="stacked 3-D"):  # the serial torch Muon cannot take stacked experts
        _mk(_cfg("optim.muon_impl=\"torch\""), "c", tmp_path, small_batches)


def test_missing_or_incomplete_best_export_rebuilt_on_resume(tmp_path, small_batches):
    import shutil
    cfg = _cfg()
    a = _mk(cfg, "a", tmp_path, small_batches)
    a.train_step()
    a.save(best=True)
    target = ckpt.resolve_best(a.run_dir)
    for damage in ("delete", "incomplete"):
        if damage == "delete":
            shutil.rmtree(target)
        else:
            target.mkdir(exist_ok=True)
            (target / "config.json").write_text("{}")  # no model file
        b = _mk(cfg, "a", tmp_path, small_batches)
        b.load(b.latest())
        assert ckpt.export_complete(ckpt.resolve_best(b.run_dir))
        w = ckpt.load_model_weights(b.run_dir)
        assert all(torch.equal(w[k], v) for k, v in b.model.state_dict().items())
        if damage == "delete":
            shutil.rmtree(target)
            target.mkdir()
            (target / "config.json").write_text("{}")
            (target / "model.safetensors").write_bytes(b"junk")


def test_resume_requires_same_dropout(tmp_path, small_batches):
    ck = _mk(_cfg(), "a", tmp_path, small_batches).save()
    with pytest.raises(ValueError, match="dropout"):
        _mk(_cfg("model.dropout=0.1"), "b", tmp_path, small_batches).load(ck)


# ---- legacy per-expert layout (ModuleList keys): weights-only compatibility --------------------------------------------
def _legacy_sd(sd, n_experts):
    out = {}
    for k, v in sd.items():
        for name in ("up", "down"):
            if k.endswith(f".ffn.experts_{name}"):
                for e in range(n_experts):
                    out[f"{k[:-len(f'experts_{name}')]}experts.{e}.{name}.weight"] = v[e].clone()
                break
        else:
            out[k] = v
    return out


def test_legacy_export_safetensors_loads_via_load_model_weights(tmp_path, small_batches):
    t = _mk(_cfg(), "a", tmp_path, small_batches)
    t.train_step()
    sd = {k: v.detach().clone() for k, v in t.model.state_dict().items()}
    old = _legacy_sd(sd, t.mcfg.n_experts)
    assert any(".experts.0.up.weight" in k for k in old) and not any(k.endswith("experts_up") for k in old)
    out = ckpt.export_model(tmp_path / "old_export", old, 1, {"model": {"preset": "tiny"}})
    w = ckpt.load_model_weights(out)
    assert any(".experts.0.up.weight" in k for k in w)  # file really is the old layout
    fresh = _mk(_cfg(), "b", tmp_path, small_batches)
    res = fresh.model.load_state_dict(w)
    assert not res.missing_keys and not res.unexpected_keys
    for k, v in fresh.model.state_dict().items():
        assert torch.equal(v, sd[k]), k


def test_legacy_training_checkpoint_resume_fails_before_state_mutation(tmp_path, small_batches):
    from safetensors import safe_open
    from safetensors.torch import save_file
    a = _mk(_cfg("train.ema_decay=0.9"), "a", tmp_path, small_batches)
    a.train_step()
    ck = a.save()
    f = ck / "model.safetensors"
    with safe_open(f, "pt") as fh:
        meta = fh.metadata()
        sd = {k: fh.get_tensor(k).clone() for k in fh.keys()}
    del fh
    gc.collect()  # Windows: the file must not stay mapped while it is rewritten
    save_file(_legacy_sd(sd, a.mcfg.n_experts), f, metadata=meta)  # same generation header, old layout
    b = _mk(_cfg("train.ema_decay=0.9"), "b", tmp_path, small_batches)
    w0 = {k: v.clone() for k, v in b.model.state_dict().items()}
    ema0 = [e.clone() for e in b.ema]
    with pytest.raises(ValueError, match="legacy per-expert layout.*warm-start"):
        b.load(ck, allow_config_change=True)
    assert b.step == 0 and b.attempts == 0 and b._win is None
    assert all(torch.equal(w0[k], v) for k, v in b.model.state_dict().items())
    assert all(torch.equal(x, y) for x, y in zip(ema0, b.ema))
    assert not b.opts["muon"].state  # optimizers untouched
    # warm start from the same weights works
    res = b.model.load_state_dict(ckpt.load_model_weights(ck))
    assert not res.missing_keys and not res.unexpected_keys


def test_resume_requires_same_bias_space(tmp_path, small_batches):
    base = ("model.moe_gate=\"sigmoid_norm\"", "model.moe_top_k=2", "moe.balance=\"bias\"")
    ck = _mk(_cfg(*base), "a", tmp_path, small_batches).save()
    with pytest.raises(ValueError, match="moe_bias_space"):
        _mk(_cfg(*base, "model.moe_bias_space=\"logit\""), "b", tmp_path, small_batches).load(ck)


def test_bias_space_resume_effective_space(tmp_path, small_batches):
    """Old checkpoints (no key) resume as "score"; softmax bias routing biases logits either way; loss mode ignores it;
    a logit-space run resumes with its nonzero bias and the same routes."""
    sig = ("model.moe_gate=\"sigmoid_norm\"", "model.moe_top_k=2", "moe.balance=\"bias\"")
    a = _mk(_cfg(*sig), "a", tmp_path, small_batches)
    ck = a.save()
    _mk(_cfg(*sig, "model.moe_bias_space=\"score\""), "a2", tmp_path, small_batches).load(ck)  # explicit default
    ck = _mk(_cfg("moe.balance=\"bias\""), "s", tmp_path, small_batches).save()  # softmax gate
    _mk(_cfg("moe.balance=\"bias\"", "model.moe_bias_space=\"logit\""), "s2", tmp_path, small_batches).load(ck)
    ck = _mk(_cfg(), "l", tmp_path, small_batches).save()  # loss mode
    _mk(_cfg("model.moe_bias_space=\"logit\""), "l2", tmp_path, small_batches).load(ck)
    lg = (*sig, "model.moe_bias_space=\"logit\"")
    t = _mk(_cfg(*lg), "g", tmp_path, small_batches)
    t.train_step()
    for f in t.model.modules():
        if hasattr(f, "route_bias"):
            f.route_bias.copy_(torch.linspace(-1.0, 1.0, f.n))
    ck = t.save()
    u = _mk(_cfg(*lg), "g2", tmp_path, small_batches)
    u.load(ck)
    for fa, fb in zip([m for m in t.model.modules() if hasattr(m, "route_bias")],
                      [m for m in u.model.modules() if hasattr(m, "route_bias")]):
        assert fb.bias_space == "logit"
        assert torch.equal(fa.route_bias, fb.route_bias)
        x = torch.randn(2, 5, fa.router.in_features)
        with torch.no_grad():
            assert torch.equal(fa(x)[1], fb(x)[1])
