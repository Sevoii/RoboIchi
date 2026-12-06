# SPDX-License-Identifier: Apache-2.0
import os
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from roboichi.data.index import build_index, load_index
from roboichi.data.pretrain import PretrainDataset, collate_pretrain, make_loader
from roboichi.train.pretrain import default_data_root


@pytest.fixture(scope="session")
def sample_index(tmp_path_factory):
    shards = Path(os.environ.get("ROBOICHI_SHARDS_SAMPLE", default_data_root() / "shards_sample"))
    if not list(shards.glob("shard_*.npz")):
        pytest.skip(f"Sample shards unavailable at {shards}")
    index_dir = tmp_path_factory.mktemp("model_index")
    build_index(shards, index_dir)
    path = index_dir / "games.npz"
    index = load_index(path)
    selected = np.zeros_like(index["keep"])
    for shard_id in range(len(index["shards"])):
        rows = np.flatnonzero(index["keep"] & (index["shard"] == shard_id) & (index["split"] == 0))
        selected[rows[:6]] = True
    index["keep"] = selected
    np.savez(path, **index)
    return path


@pytest.fixture(scope="session")
def samples(sample_index):
    ds = PretrainDataset(sample_index, "train", seat="random", suit_perm=None, history_dropout=0.0,
                         max_len=512, seed=1)
    out = list(islice(iter(ds), 8))
    assert len(out) >= 4
    return out


@pytest.fixture(scope="session")
def batch(samples):
    """Real batch with padding (sequences of different length)."""
    return collate_pretrain(sorted(samples[:4], key=lambda s: len(s["kind"])), pad_to_multiple=64)


@pytest.fixture(scope="session")
def small_batches(sample_index):
    ds = PretrainDataset(sample_index, "train", seat="random", suit_perm=None, history_dropout=0.0,
                         max_len=256, seed=2)
    return list(islice(iter(make_loader(ds, tokens_per_batch=1024, pin_memory=False, bucket_size=16)), 4))
