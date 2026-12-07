# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import bench_speed  # noqa: E402


def test_nested_batches_roundtrip(tmp_path):
    bs = [{"a": torch.arange(3), "n": {"x": torch.ones(2, 2), "m": {"y": torch.zeros(1)}}} for _ in range(11)]
    save_file(bench_speed.flatten(bs), tmp_path / "c.safetensors")
    back = bench_speed.unflatten(load_file(tmp_path / "c.safetensors"))
    assert len(back) == 11 and torch.equal(back[10]["n"]["m"]["y"], bs[10]["n"]["m"]["y"]) and torch.equal(back[3]["a"], bs[3]["a"])


def test_partial_cache_falls_through_to_rebuild(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench_speed, "CACHE", tmp_path)
    (tmp_path / "b_1_1.safetensors").write_bytes(b"partial")
    monkeypatch.setattr("roboichi.data.pretrain.PretrainDataset", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("rebuild")))
    with pytest.raises(RuntimeError, match="rebuild"):  # reached the rebuild path instead of failing on the bad file
        bench_speed.get_batches(1, 1, {"data": {}})
    assert "rebuilding" in capsys.readouterr().out
