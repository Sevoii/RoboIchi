# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path

import numpy as np
import pytest

from roboichi.data.index import build_index, load_index
from roboichi.train.pretrain import default_data_root


@pytest.fixture(scope="session")
def sample_index(tmp_path_factory):
    """A few games per shard and split of the shard sample (4 per split and shard)."""
    shards = Path(os.environ.get("ROBOICHI_SHARDS_SAMPLE", default_data_root() / "shards_sample"))
    if not list(shards.glob("shard_*.npz")):
        pytest.skip(f"Sample shards unavailable at {shards}")
    index_dir = tmp_path_factory.mktemp("round_index")
    build_index(shards, index_dir)
    path = index_dir / "games.npz"
    index = load_index(path)
    selected = np.zeros_like(index["keep"])
    for shard_id in range(len(index["shards"])):
        for split in (0, 1):
            rows = np.flatnonzero(index["keep"] & (index["shard"] == shard_id) & (index["split"] == split))
            selected[rows[:4]] = True
    index["keep"] = selected
    np.savez(path, **index)
    return path
