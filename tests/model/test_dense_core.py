# SPDX-License-Identifier: Apache-2.0
import copy
import json
import shutil

import pytest
import torch

from roboichi.model.backbone import MoEFFN, SwiGLU
from roboichi.model.config import preset
from roboichi.model.model import MahjongModel
from roboichi.train import ckpt
from roboichi.train.pretrain import Trainer, load_config


def _cfg(*extra):
    return load_config(None, ["model.preset=\"tiny\"", "model.core_ffn=\"dense\"", "train.device=\"cpu\"", "train.amp=\"none\"",
                              "data.tokens_per_batch=1024", "train.tokens_per_step=1024", "optim.warmup_steps=2",
                              "train.max_steps=50", "train.keep_last=2", *extra])


def _mk(cfg, d, tmp_path, batches):
    return Trainer(copy.deepcopy(cfg), tmp_path / d, train_factory=lambda e: iter(batches), val_batches=batches[:1])


def test_config_validation():
    assert preset("tiny").core_ffn == "moe"
    assert preset("tiny", core_ffn="dense").core_ffn == "dense"
    with pytest.raises(ValueError, match="core_ffn"):
        preset("tiny", core_ffn="sparse")


def test_dense_core_structure_and_params():
    c = preset("tiny", core_ffn="dense")
    m = MahjongModel(c)
    assert not any(isinstance(x, MoEFFN) for x in m.modules())
    names = list(m.state_dict())
    assert not any(k for k in names if "router" in k or "experts" in k or "route_bias" in k)
    for blk in m.backbone.core:
        assert isinstance(blk.ffn, SwiGLU)
        assert sum(p.numel() for p in blk.ffn.parameters()) == sum(p.numel() for p in SwiGLU(c.d_model, c.ffn_hidden).parameters())
    total, active = m.count_params()
    assert total == active == sum(p.numel() for p in m.parameters())


def test_dense_forward_has_no_routing_outputs(small_batches):
    m = MahjongModel(preset("tiny", core_ffn="dense")).eval()
    out = m(small_batches[0])
    assert not {"experts", "lb", "z", "usage", "assign"} & set(out)
    assert torch.isfinite(out["policy"].masked_fill(out["policy"] < -1e9, 0)).all()
    with pytest.raises(ValueError, match="forced"):
        m(small_batches[0], forced_experts=torch.zeros(1, 1, 1, dtype=torch.long))


def test_dense_trainer_step_eval_ema_logs_no_moe(tmp_path, small_batches):
    t = _mk(_cfg("train.ema_decay=0.5", "train.ema_start_step=1"), "a", tmp_path, small_batches)
    assert not t.moe
    for _ in range(3):
        rec = t.train_step()
        assert not rec["skipped"]
        assert not [k for k in rec if k.startswith("moe/") or k in ("loss/lb", "loss/z")]
    assert t._win is None
    ev = t.evaluate_all()
    assert ev and not [k for k in ev if "expert" in k or "router" in k or "spec" in k.lower() or k.endswith(("/lb", "/z"))]
    assert all(".router." not in n and "experts" not in n for n, _ in t.model.named_parameters())


def test_dense_checkpoint_roundtrip_exact(tmp_path, small_batches):
    cfg = _cfg()
    a = _mk(cfg, "a", tmp_path, small_batches)
    for _ in range(2):
        a.train_step()
    ck = a.save(best=True)
    b = _mk(cfg, "b", tmp_path, small_batches)
    b.load(ck)
    assert [a.train_step()["loss/total"] for _ in range(2)] == [b.train_step()["loss/total"] for _ in range(2)]
    assert json.loads((ckpt.resolve_best(a.run_dir) / "config.json").read_text())["model"]["core_ffn"] == "dense"


def test_resume_refuses_moe_dense_mismatch(tmp_path, small_batches):
    dense_ck = _mk(_cfg(), "d", tmp_path, small_batches).save()
    moe_ck = _mk(_cfg("model.core_ffn=\"moe\""), "m", tmp_path, small_batches).save()
    with pytest.raises(ValueError, match="core_ffn"):
        _mk(_cfg("model.core_ffn=\"moe\""), "x", tmp_path, small_batches).load(dense_ck)
    with pytest.raises(ValueError, match="core_ffn"):
        _mk(_cfg(), "y", tmp_path, small_batches).load(moe_ck)


def test_old_checkpoint_without_key_is_moe(tmp_path, small_batches):
    moe_cfg = _cfg("model.core_ffn=\"moe\"")
    ck = _mk(moe_cfg, "a", tmp_path, small_batches).save()
    old = tmp_path / "old"
    shutil.copytree(ck, old)
    f = old / "train_state.json"
    s = json.loads(f.read_text())
    s["state"]["config"]["model"].pop("core_ffn")
    f.write_text(json.dumps(s))
    _mk(moe_cfg, "b", tmp_path, small_batches).load(old)  # old == moe: resumes
    with pytest.raises(ValueError, match="core_ffn"):
        _mk(_cfg(), "c", tmp_path, small_batches).load(old)


def test_dense_ignores_moe_settings_on_resume(tmp_path, small_batches):
    ck = _mk(_cfg(), "a", tmp_path, small_batches).save()
    _mk(_cfg("moe.bias_update=0.5", "model.moe_top_k=1", "model.n_experts=2"), "b", tmp_path, small_batches).load(ck)
