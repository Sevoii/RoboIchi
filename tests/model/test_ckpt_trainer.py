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
    best = a.run_dir / "best"
    w = ckpt.load_model_weights(best)
    assert set(w) == set(a.model.state_dict())
    assert json.loads((best / "config.json").read_text())["model"] == cfg["model"]
    assert a.latest() == ck


def test_old_pt_resume_error(tmp_path, small_batches):
    t = _mk(_cfg(), "a", tmp_path, small_batches)
    torch.save({"model": {}}, tmp_path / "ckpt_00000001.pt")
    with pytest.raises(ValueError, match="convert_ckpt"):
        t.load(tmp_path / "ckpt_00000001.pt")
