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
    paths = json.loads((tmp_path / "c" / ckpt.JSON_FILE).read_text())["paths"]
    assert "state.opt.muon.state.0.momentum_buffer" in paths.values() and "state.opt.adamw.state.1.exp_avg" in paths.values()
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


def _fail_nth(monkeypatch, n):
    real, calls = ckpt._replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) == n:
            raise RuntimeError("crash")
        return real(a, b)

    monkeypatch.setattr(ckpt, "_replace", flaky)
    return lambda: monkeypatch.setattr(ckpt, "_replace", real)


def test_failure_during_checkpoint_publication_keeps_previous(tmp_path, monkeypatch):
    ckpt.save_checkpoint(tmp_path / "ckpt_00000001", {"w": torch.ones(2)}, {"step": 1}, 1, {})
    undo = _fail_nth(monkeypatch, 1)
    with pytest.raises(RuntimeError):
        ckpt.save_checkpoint(tmp_path / "ckpt_00000002", {"w": torch.zeros(2)}, {"step": 2}, 2, {})
    undo()
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt_00000001"]
    assert ckpt.load_checkpoint(ckpt.list_checkpoints(tmp_path)[-1])[1]["step"] == 1


@pytest.mark.parametrize("fail_at", [1, 2])  # 1 = best dir rename, 2 = pointer swap
def test_failure_during_best_publication_keeps_previous(tmp_path, monkeypatch, fail_at):
    ckpt.publish_best(tmp_path, {"w": torch.ones(2)}, 1, {})
    undo = _fail_nth(monkeypatch, fail_at)
    with pytest.raises(RuntimeError):
        ckpt.publish_best(tmp_path, {"w": torch.zeros(2)}, 2, {})
    undo()
    assert torch.equal(ckpt.load_model_weights(tmp_path)["w"], torch.ones(2))  # pointer still at the old generation
    ckpt.clean_tmp(tmp_path)
    assert not list(tmp_path.glob("*.tmp-*"))
    ckpt.publish_best(tmp_path, {"w": torch.zeros(2)}, 2, {})  # retry succeeds, old generation pruned afterwards
    assert torch.equal(ckpt.load_model_weights(tmp_path)["w"], torch.zeros(2))
    assert sorted(p.name for p in tmp_path.glob("best_*")) == ["best_00000001", "best_00000002"]  # previous kept one swap
    ckpt.publish_best(tmp_path, {"w": torch.zeros(2)}, 3, {})
    assert sorted(p.name for p in tmp_path.glob("best_*")) == ["best_00000002", "best_00000003"]


def test_discovery_missing_files_mixed_generations_and_order(tmp_path):
    run = tmp_path
    for s in (2, 10, 100):
        ckpt.save_checkpoint(run / f"ckpt_{s:08d}", {"w": torch.zeros(1)}, {"step": s}, s, {})
    ckpt.save_checkpoint(run / "ckpt_9", {"w": torch.zeros(1)}, {"step": 9}, 9, {})  # unpadded name
    assert [p.name for p in ckpt.list_checkpoints(run)] == ["ckpt_00000002", "ckpt_9", "ckpt_00000010", "ckpt_00000100"]
    (run / "ckpt_00000100" / ckpt.STATE_FILE).unlink()  # newer dir lost a file: not eligible
    (run / "ckpt_xyz").mkdir()
    (run / "ckpt_00000007.tmp-deadbeef").mkdir()
    assert ckpt.list_checkpoints(run)[-1].name == "ckpt_00000010"
    # mixed generations: swap in another generation's state file for the same step
    ckpt.save_checkpoint(run / "other", {"w": torch.zeros(1)}, {"step": 10}, 10, {})
    import shutil
    shutil.copy(run / "other" / ckpt.STATE_FILE, run / "ckpt_00000010" / ckpt.STATE_FILE)
    with pytest.raises(ValueError, match="mixed generations"):
        ckpt.load_checkpoint(run / "ckpt_00000010")
    assert ckpt.list_checkpoints(run)[-1].name == "ckpt_9"
    with pytest.raises(FileExistsError):
        ckpt.save_checkpoint(run / "ckpt_9", {"w": torch.zeros(1)}, {}, 9, {})


def test_codec_edge_cases(tmp_path):
    a = torch.arange(10.)
    sd = {"v1": a[:6], "v2": a[3:9], "full": a}  # overlapping views with different shapes
    state = {"best_val": float("inf"), "nan": float("nan"), "ninf": -float("inf"), "a.b": torch.ones(1), "a": {"b": torch.zeros(1)},
             1: torch.ones(2), "1": torch.zeros(2), "ov1": a[:4], "ov2": a[2:6], "np": np.float32(1.5), "i": np.int64(3),
             "arr": np.arange(5, dtype=np.uint32), "empty": torch.zeros(0, 3)}
    ckpt.save_checkpoint(tmp_path / "c", sd, state, 0, {})
    text = (tmp_path / "c" / ckpt.JSON_FILE).read_text()
    json.loads(text, parse_constant=lambda c: pytest.fail(c))  # strict JSON: no Infinity / NaN literals
    got_sd, got = ckpt.load_checkpoint(tmp_path / "c")
    assert all(torch.equal(got_sd[k], sd[k]) for k in sd)
    assert got["best_val"] == float("inf") and got["ninf"] == -float("inf") and got["nan"] != got["nan"]
    assert torch.equal(got["a.b"], torch.ones(1)) and torch.equal(got["a"]["b"], torch.zeros(1))
    assert torch.equal(got[1], torch.ones(2)) and torch.equal(got["1"], torch.zeros(2))
    assert torch.equal(got["ov1"], a[:4]) and torch.equal(got["ov2"], a[2:6]) and got["empty"].shape == (0, 3)
    assert type(got["np"]) is np.float32 and type(got["i"]) is np.int64 and got["arr"].dtype == np.uint32


def _tamper(tmp_path, fn):
    ckpt.save_checkpoint(tmp_path / "c", {"w": torch.zeros(1)}, {"x": np.arange(4, dtype=np.int64), "t": torch.ones(1)}, 0, {})
    f = tmp_path / "c" / ckpt.JSON_FILE
    s = json.loads(f.read_text())
    fn(s)
    f.write_text(json.dumps(s))
    return tmp_path / "c"


@pytest.mark.parametrize("edit", [
    lambda s: s["state"]["x"].update(__nd__="object"),
    lambda s: s["state"]["x"].update(shape=[10 ** 12]),
    lambda s: s["state"]["x"].update(shape=[3]),
    lambda s: s["state"]["x"].update(shape=[-1]),
    lambda s: s["state"]["x"].update(b64="!!notbase64"),
    lambda s: s["state"].update(bad={"__evil__": 1}),
    lambda s: s["state"].update(bad={"__t__": "t99"}),
    lambda s: s["state"].update(bad={"__tuple__": 5}),
    lambda s: s["state"].update(bad={"__np__": "float32", "v": 1, "extra": 2}),
    lambda s: s["state"].update(deep=__import__("functools").reduce(lambda a, _: [a], range(200), 1)),
    lambda s: s["paths"].update(extra="p"),
    lambda s: s["meta"].update(version="1"),
])
def test_malformed_sidecar_rejected(tmp_path, edit):
    d = _tamper(tmp_path, edit)
    with pytest.raises(ValueError):
        ckpt.load_checkpoint(d)


def test_oversized_array_declaration_does_not_allocate(tmp_path):
    d = _tamper(tmp_path, lambda s: s["state"]["x"].update(shape=[1 << 20, 1 << 20, 1 << 20], b64=""))
    with pytest.raises(ValueError, match="too large"):
        ckpt.load_checkpoint(d)


def test_export_model(tmp_path):
    ckpt.publish_best(tmp_path, {"w": torch.ones(2)}, 5, {"a": 1})
    ckpt.publish_best(tmp_path, {"w": torch.zeros(2)}, 8, {"a": 1})
    assert sorted(p.name for p in tmp_path.glob("best_*")) == ["best_00000005", "best_00000008"]
    assert torch.equal(ckpt.load_model_weights(tmp_path)["w"], torch.zeros(2))
    assert json.loads((ckpt.resolve_best(tmp_path) / "config.json").read_text()) == {"a": 1}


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
    with pytest.raises(FileExistsError):
        convert(tmp_path / "old.pt", tmp_path)  # existing dir (with unrelated files) is refused
    assert (tmp_path / "old.pt").exists()
    convert(tmp_path / "old.pt", tmp_path / "exp", export_only=True)
    assert torch.equal(ckpt.load_model_weights(tmp_path / "exp")["w"], old["model"]["w"])


def test_reader_survives_pointer_swap_race(tmp_path, monkeypatch):
    ckpt.publish_best(tmp_path, {"w": torch.ones(2)}, 1, {})
    stale = ckpt.resolve_best(tmp_path)
    ckpt.publish_best(tmp_path, {"w": torch.zeros(2)}, 2, {})
    ckpt.publish_best(tmp_path, {"w": torch.zeros(2)}, 3, {})
    assert not stale.exists()  # pruned after two swaps
    real, calls = ckpt.resolve_best, []

    def resolve(p):
        calls.append(1)
        return stale if len(calls) == 1 else real(p)  # first resolution is from before the swaps

    monkeypatch.setattr(ckpt, "resolve_best", resolve)
    assert torch.equal(ckpt.load_model_weights(tmp_path)["w"], torch.zeros(2)) and len(calls) == 2


def test_corrupt_newest_falls_back_to_older(tmp_path):
    for s in (1, 2, 3, 4):
        ckpt.save_checkpoint(tmp_path / f"ckpt_{s:08d}", {"w": torch.zeros(1)}, {"step": s, "t": torch.ones(1)}, s, {})
    (tmp_path / "ckpt_00000004" / ckpt.MODEL_FILE).write_bytes(b"\x00\x01truncated")  # bad safetensors header
    side = json.loads((tmp_path / "ckpt_00000003" / ckpt.JSON_FILE).read_text())
    del side["meta"]["gen"]  # sidecar missing a required field
    (tmp_path / "ckpt_00000003" / ckpt.JSON_FILE).write_text(json.dumps(side))
    side = json.loads((tmp_path / "ckpt_00000002" / ckpt.JSON_FILE).read_text())
    side["paths"] = {}  # tensor index mismatch
    (tmp_path / "ckpt_00000002" / ckpt.JSON_FILE).write_text(json.dumps(side))
    with pytest.warns(UserWarning, match="unusable"):
        got = ckpt.list_checkpoints(tmp_path)
    assert [p.name for p in got] == ["ckpt_00000001"]
    (tmp_path / "ckpt_00000001" / ckpt.JSON_FILE).write_text(json.dumps({"meta": {"format": ckpt.FORMAT, "version": "2"}}))
    with pytest.warns(UserWarning):
        assert ckpt.list_checkpoints(tmp_path) == []


def test_attempts_order_and_limits(tmp_path):
    for s, a in ((5, 5), (5, 7), (5, 6), (6, 6)):
        ckpt.save_checkpoint(tmp_path / f"ckpt_{s:08d}_{a:08d}", {"w": torch.zeros(1)}, {}, s, {}, attempts=a)
    assert [p.name for p in ckpt.list_checkpoints(tmp_path)][-2:] == ["ckpt_00000005_00000007", "ckpt_00000006_00000006"]
    nested = 1
    for _ in range(ckpt.MAX_DEPTH):
        nested = [nested]
    with pytest.raises(ValueError, match="nested"):
        ckpt.save_checkpoint(tmp_path / "x", {"w": torch.zeros(1)}, {"n": nested}, 0, {})
    assert not (tmp_path / "x").exists() and not list(tmp_path.glob("x.tmp*"))
    big = np.lib.stride_tricks.as_strided(np.zeros(1, np.uint8), shape=(ckpt.MAX_ARRAY_BYTES + 1,), strides=(0,))
    with pytest.raises(ValueError, match="limits"):
        ckpt.save_checkpoint(tmp_path / "y", {"w": torch.zeros(1)}, {"a": big}, 0, {})


def test_byte_order_normalised_and_scalar_payload_typed(tmp_path):
    be = np.arange(4, dtype=">i4")
    ckpt.save_checkpoint(tmp_path / "c", {"w": torch.zeros(1)}, {"be": be}, 0, {})
    got = ckpt.load_checkpoint(tmp_path / "c")[1]["be"]
    assert np.array_equal(got, be) and got.dtype == np.dtype("int32")  # restored in native order
    for i, bad in enumerate(({"__np__": "float32", "v": [1.0]}, {"__np__": "int32", "v": 1.5}, {"__np__": "uint8", "v": 300},
                             {"__np__": "bool", "v": 1})):
        sub = tmp_path / f"s{i}"
        sub.mkdir()
        d = _tamper(sub, lambda s, bad=bad: s["state"].update(bad=bad))
        with pytest.raises(ValueError):
            ckpt.load_checkpoint(d)


@pytest.mark.parametrize("edit", [lambda s: s.update(state=None), lambda s: s["state"].update(bad={"__t__": "t99"}),
                                  lambda s: s.update(state=[1, 2])])
def test_broken_state_payload_in_valid_envelope_falls_back(tmp_path, edit):
    ckpt.save_checkpoint(tmp_path / "ckpt_00000001", {"w": torch.zeros(1)}, {"t": torch.ones(1)}, 1, {})
    d = _tamper(tmp_path, edit)
    d.rename(tmp_path / "ckpt_00000002")
    with pytest.warns(UserWarning, match="unusable"):
        assert [p.name for p in ckpt.list_checkpoints(tmp_path)] == ["ckpt_00000001"]
