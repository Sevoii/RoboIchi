# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import numpy as np
import pytest

from roboichi.data.index import apply_errors, build_index, load_index


def log_id(remainder):
    for i in range(10000):
        value = str(i).encode()
        if int(hashlib.md5(value).hexdigest(), 16) % 100 == remainder:
            return value
    raise AssertionError("Could not construct a split fixture")


def test_index_metadata_filter_split_and_errors(tmp_path):
    shards = tmp_path / "shards"
    shards.mkdir()
    path = shards / "shard_00000001.npz"
    index_dir = tmp_path / "index"
    arrays = dict(
        g_db_id=np.arange(12, 18), g_log_id=[log_id(i) for i in (0, 1, 2, 3, 4, 5)],
        g_is_val=[True, False, False, False, False, False],
        g_ev_off=[0, 10, 24, 30, 40, 55, 70], g_dec_off=[0, 2, 5, 6, 8, 10, 13],
        g_go_type=[233, 169, 171, 175, 233, 233],
        g_dan=[[1] * 4] * 4 + [[0, 1, 1, 1], [1, 255, 1, 1]],
        ev_type=np.array([None], dtype=object),  # Reading this with allow_pickle=False would fail.
    )
    np.savez(path, **arrays)
    stats = build_index(shards, index_dir)
    assert stats["kept_games"] == 2
    assert stats["exclusion_reasons"] == dict(go_type=2, dan_zero=1, dan_missing=1, tokenizer_error=0)
    index = load_index(index_dir / "games.npz")
    assert index["shard"].dtype == np.uint16 and index["local"].dtype == np.uint32
    np.testing.assert_array_equal(index["split"], [1, 2, 0, 0, 0, 0])
    np.testing.assert_array_equal(index["keep"], [True, True, False, False, False, False])
    np.testing.assert_array_equal(index["n_events"], [10, 14, 6, 10, 15, 15])
    np.testing.assert_array_equal(index["n_decisions"], [2, 3, 1, 2, 2, 3])

    error = dict(shard=path.name, local=1, db_id=13, log_id="test", message="example")
    (index_dir / "errors.jsonl").write_text((json.dumps(error) + "\n") * 2, encoding="utf-8")
    for _ in range(2):
        stats = apply_errors(index_dir)
        assert stats["kept_games"] == 1 and stats["exclusion_reasons"]["tokenizer_error"] == 1

    arrays["g_is_val"][0] = False
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="g_is_val"):
        build_index(shards, index_dir)
