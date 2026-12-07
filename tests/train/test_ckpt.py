# SPDX-License-Identifier: Apache-2.0
import json
import random

import numpy as np
import pytest
import torch
from safetensors import safe_open

from roboichi.train import ckpt
from roboichi.train.muon import BatchedMuon
from roboichi.train.pretrain import rng_state, set_rng_state


def _params(seed=0):
    g = torch.Generator().manual_seed(seed)
    mats = [torch.nn.Parameter(torch.randn(12, 8, generator=g)) for _ in range(3)]
    stacked = torch.nn.Parameter(torch.randn(4, 8, 6, generator=g))  # 3-D param (stacked experts)
    vec = torch.nn.Parameter(torch.randn(8, generator=g))
    return mats, stacked, vec


def _opts(mats, stacked, vec, cls=BatchedMuon):
    muon = cls(mats, lr=1e-2, weight_decay=0.01, momentum=0.9, adjust_lr_fn="match_rms_adamw")
    adam = torch.optim.AdamW([stacked, vec], lr=1e-3, betas=(0.9, 0.95))
    return {"muon": muon, "adamw": adam}


def _step(opts, params, seed):
    g = torch.Generator().manual_seed(seed)
    for p in params:
        p.grad = torch.randn(p.shape, generator=g)
    for o in opts.values():
        o.step()


def _eq(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return a == b and type(a) is type(b)


@pytest.mark.parametrize("cls", [BatchedMuon, torch.optim.Muon])
def test_optimizer_state_exact(tmp_path, cls):
    mats, stacked, vec = _params()
    params = [*mats, stacked, vec]
    opts = _opts(mats, stacked, vec, cls)
    for i in range(3):
        _step(opts, params, i)
    sd = {"opt": {k: v.state_dict() for k, v in opts.items()}}
    ckpt.save_checkpoint(tmp_path / "c", {"w": torch.zeros(1)}, sd, 3, {"a": 1})
    _, back = ckpt.load_checkpoint(tmp_path / "c")
    assert _eq(sd, back)
    with safe_open(tmp_path / "c" / ckpt.STATE_FILE, "pt") as f:
        keys = set(f.keys())
    assert "s.opt.muon.state.0.momentum_buffer" in keys and "s.opt.adamw.state.1.exp_avg" in keys
    # a fresh optimizer restored from the file continues identically to the original
    m2, s2, v2 = _params()
    o2 = _opts(m2, s2, v2, cls)
    for k, o in o2.items():
        o.load_state_dict(back["opt"][k])
    with torch.no_grad():
        for p, q in zip([*m2, s2, v2], params):
            p.copy_(q)
    _step(opts, params, 9)
    _step(o2, [*m2, s2, v2], 9)
    for p, q in zip([*m2, s2, v2], params):
        assert torch.equal(p, q)


def test_rng_continues_identically(tmp_path):
    random.seed(1), np.random.seed(2), torch.manual_seed(3)
    random.random(), np.random.rand(), torch.rand(1)
    ckpt.save_checkpoint(tmp_path / "c", {"w": torch.zeros(1)}, {"rng": rng_state()}, 0, {})
    ref = (random.random(), np.random.rand(5), torch.rand(5))
    random.seed(9), np.random.seed(9), torch.manual_seed(9)
    set_rng_state(ckpt.load_checkpoint(tmp_path / "c")[1]["rng"])
    got = (random.random(), np.random.rand(5), torch.rand(5))
    assert got[0] == ref[0] and np.array_equal(got[1], ref[1]) and torch.equal(got[2], ref[2])


def test_arbitrary_keys_3d_shared_and_header(tmp_path):
    w = torch.randn(4, 3, 2)
    sd = {"blocks.0.experts.w1": w, "weird key/with.dots": torch.arange(3), "tied_a": w, "buf": torch.ones(2, dtype=torch.bfloat16)}
    ckpt.save_checkpoint(tmp_path / "c", sd, {"x": 1}, 7, {"k": "v"})
    got, _ = ckpt.load_checkpoint(tmp_path / "c")
    assert got.keys() == sd.keys() and all(_eq(got[k], sd[k]) for k in sd)
    with safe_open(tmp_path / "c" / ckpt.MODEL_FILE, "pt") as f:
        meta = f.metadata()
    assert meta["step"] == "7" and meta["version"] == ckpt.FORMAT_VERSION and meta["config_sha256"] == ckpt.config_hash({"k": "v"})


def test_atomic_write_keeps_previous(tmp_path, monkeypatch):
    sd = {"w": torch.ones(2)}
    ckpt.save_checkpoint(tmp_path / "c", sd, {"step": 1}, 1, {})
    real = ckpt.save_file
    calls = []

    def boom(*a, **k):
        calls.append(1)
        if len(calls) == 2:  # model file written, train state fails mid-way
            raise RuntimeError("crash")
        return real(*a, **k)

    monkeypatch.setattr(ckpt, "save_file", boom)
    with pytest.raises(RuntimeError):
        ckpt.save_checkpoint(tmp_path / "c", {"w": torch.zeros(2)}, {"step": 2}, 2, {})
    monkeypatch.setattr(ckpt, "save_file", real)
    got, st = ckpt.load_checkpoint(tmp_path / "c")
    assert st["step"] == 1 and torch.equal(got["w"], sd["w"])
    assert [p.name for p in tmp_path.iterdir()] == ["c"]


def test_export_model(tmp_path):
    ckpt.export_model(tmp_path / "best", {"w": torch.ones(2)}, 5, {"a": 1})
    assert torch.equal(ckpt.load_model_weights(tmp_path / "best")["w"], torch.ones(2))
    assert json.loads((tmp_path / "best" / "config.json").read_text()) == {"a": 1}


def test_legacy_pt_error_and_converter(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from convert_ckpt import convert
    mats, stacked, vec = _params()
    opts = _opts(mats, stacked, vec)
    _step(opts, [*mats, stacked, vec], 0)
    old = {"model": {"w": torch.randn(3)}, "opts": {k: v.state_dict() for k, v in opts.items()}, "step": 5, "config": {"a": 1},
           "rng": rng_state()}
    torch.save(old, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="convert_ckpt"):
        ckpt.load_checkpoint(tmp_path / "old.pt")
    convert(tmp_path / "old.pt", tmp_path / "new")
    msd, st = ckpt.load_checkpoint(tmp_path / "new")
    assert torch.equal(msd["w"], old["model"]["w"]) and st["step"] == 5
    assert _eq(st["opt"], old["opts"]) and _eq(st["rng"]["numpy"], old["rng"]["numpy"])
    convert(tmp_path / "old.pt", tmp_path / "exp", export_only=True)
    assert torch.equal(ckpt.load_model_weights(tmp_path / "exp")["w"], old["model"]["w"])
