# SPDX-License-Identifier: Apache-2.0
import copy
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
    assert [p.name for p in t.run_dir.glob("best_*")] == ["best_00000002"]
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
    for extra in ("train.max_steps=60", "optim.warmup_steps=5", "optim.schedule=\"wsd\"", "optim.muon_impl=\"torch\""):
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
