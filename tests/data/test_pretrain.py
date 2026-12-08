# SPDX-License-Identifier: Apache-2.0
import hashlib
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from bot.shard_dataset import Shard
from riichienv_ext import KINDS, tokenize_game
from roboichi.data.index import DATA_ROOT, build_index, load_index
from roboichi.data.pretrain import PAD_KIND, PretrainDataset, collate_pretrain, expand_dec_mask, make_loader


@pytest.fixture(scope="module")
def sample_index(tmp_path_factory):
    shards = Path(os.environ.get("ROBOICHI_SHARDS_SAMPLE", DATA_ROOT / "shards_sample"))
    if not list(shards.glob("shard_*.npz")):
        pytest.skip(f"Sample shards unavailable at {shards}")
    index_dir = tmp_path_factory.mktemp("dataset_index")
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


def signature(out):
    return hashlib.sha256(out["kind"].tobytes() + out["hand"].tobytes() + out["tile"].tobytes()).digest()


def test_determinism_and_augmentation(sample_index):
    options = dict(split="train", seat=0, shuffle_buffer=3, seed=8, history_dropout=0, max_len=10000)
    reference = PretrainDataset(sample_index, suit_perm=None, **options)
    dataset = PretrainDataset(sample_index, **options)
    plain = list(map(signature, reference))
    trained = list(map(signature, dataset))
    assert trained == list(map(signature, dataset))
    assert len(trained) == len(plain)
    assert trained != plain

    reference.set_epoch(1)
    assert list(map(signature, reference)) != plain
    dataset.set_epoch(1)
    assert list(map(signature, dataset)) != trained

    val = PretrainDataset(sample_index, "val", seat="random", history_dropout=1, max_len=10000)
    plain_val = PretrainDataset(sample_index, "val", seat="random", history_dropout=0,
                                suit_perm=None, max_len=10000)
    outputs = list(val)
    assert outputs and all(out["n_dropped_rounds"].item() == 0 for out in outputs)
    val.set_epoch(8)
    assert list(map(signature, outputs)) == list(map(signature, val)) == list(map(signature, plain_val))

    dropped = PretrainDataset(sample_index, "train", history_dropout=1, max_len=10000)
    assert any(out["n_dropped_rounds"].item() > 0 for out in dropped)


def test_worker_sharding_covers_each_seat(sample_index):
    dataset = PretrainDataset(sample_index, "train", seat="all", suit_perm=None, history_dropout=0)
    index = load_index(sample_index)
    expected = Counter()
    for shard_id, name in enumerate(index["shards"]):
        shard = Shard(Path(str(index["shards_dir"])) / name)
        try:
            selected = index["keep"] & (index["split"] == 0) & (index["shard"] == shard_id)
            for local in index["local"][selected]:
                game = shard.game(int(local))
                expected.update(signature(tokenize_game(game, seat=s)) for s in range(4))
        finally:
            shard.close()
    loader = make_loader(dataset, num_workers=2, bucket_size=8, pin_memory=False)

    def read_epoch():
        signatures = []
        for batch in loader:
            for row, length in enumerate(batch["attention_mask"].sum(dim=1).tolist()):
                signatures.append(signature({key: batch[key][row, :length].numpy()
                                             for key in ("kind", "hand", "tile")}))
        return signatures

    actual = read_epoch()
    assert Counter(actual) == expected
    assert len(actual) == 4 * int((index["keep"] & (index["split"] == 0)).sum())
    dataset.set_epoch(1)
    second = read_epoch()
    assert Counter(second) == expected and second != actual


def test_collate_decisions_padding_critic_and_budget(sample_index):
    dataset = PretrainDataset(sample_index, "train", views=("player", "omniscient"), seat="all")
    source = iter(dataset)
    samples = [next(source) for _ in range(5)]
    source.close()
    batch = collate_pretrain(samples)
    b, width = batch["kind"].shape
    assert b == 5 and width % 64 == 0
    assert batch["hand"].shape == (b, width, 37)
    assert batch["omniscient"]["hands4"].shape[2:] == (4, 37)
    assert batch["attention_mask"].dtype == torch.bool
    assert torch.all(batch["kind"][~batch["attention_mask"]] == PAD_KIND)
    count = sum(len(s["dec_pos"]) for s in samples)
    assert batch["dec_pos"].shape == (count,)
    assert batch["aux_waits"].shape == (count, 3, 34)
    assert batch["dec_weight"].dtype == torch.float32
    assert batch["dec_mask"].dtype == torch.int64
    legal = expand_dec_mask(batch["dec_mask"])
    actions = batch["dec_target"]
    rows = torch.arange(count)
    assert legal.shape == (count, 46) and legal[rows, actions].all()

    # Compare all actions against the next token, including the chi subtype.
    expected_kind = torch.tensor(
        [KINDS["ACT_DISCARD"]] * 37 + [KINDS["ACT_RIICHI"]] + [KINDS["ACT_CHI"]] * 3
        + [KINDS[f"ACT_{name}"] for name in ("PON", "KAN", "AGARI", "RYUKYOKU", "PASS")]
    )[actions]
    select = batch["dec_kan_select"]
    expected_kind[select] = KINDS["ACT_KAN_SELECT"]
    nxt = batch["dec_batch"], batch["dec_pos"] + 1
    assert torch.equal(batch["kind"][nxt].long(), expected_kind)
    tile = (actions < 37) | select
    assert torch.equal(batch["tile"][nxt][tile].long(), actions[tile])
    chi = (actions >= 38) & (actions <= 40) & ~select
    assert torch.equal(batch["sub"][nxt][chi].long(), actions[chi] - 38)

    count_sequences = 0
    for bucket in make_loader(dataset, tokens_per_batch=4096, bucket_size=13, pin_memory=False):
        count_sequences += len(bucket["kind"])
        cost = bucket["kind"].numel() + bucket["omniscient"]["kind"].numel()
        assert cost <= 4096 or len(bucket["kind"]) == 1
    assert count_sequences == 4 * len(list(PretrainDataset(sample_index, "train", seat=0)))


def _keys(batch):
    return {k: v.clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}


@pytest.mark.parametrize("workers", [0, 2])
def test_skip_placeholders_keep_the_stream(sample_index, workers):
    """Resume fast-forward: the first `skip` items are placeholders and everything after is the unskipped stream."""
    from roboichi.data.pretrain import is_skipped

    def loader(skip):
        ds = PretrainDataset(sample_index, "train", seed=3)
        return make_loader(ds, tokens_per_batch=2048, num_workers=workers, bucket_size=8, pin_memory=False, skip=skip)

    full = [_keys(b) for b in loader(0)]
    assert len(full) > 6
    for skip in (1, 3, 5):
        items = list(loader(skip))
        assert all(is_skipped(b) for b in items[:skip]) and not any(is_skipped(b) for b in items[skip:])
        rest = [_keys(b) for b in items[skip:]]
        assert len(rest) == len(full) - skip
        for a, b in zip(rest, full[skip:]):
            assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_skip_past_round_robin_is_detectable(sample_index):
    """With a worker running dry, placeholders can land after `skip`: the trainer checks for exactly this."""
    from roboichi.data.pretrain import is_skipped
    ds = PretrainDataset(sample_index, "train", seed=3)
    n = len(list(make_loader(ds, tokens_per_batch=2048, num_workers=2, bucket_size=8, pin_memory=False)))
    items = list(make_loader(ds, tokens_per_batch=2048, num_workers=2, bucket_size=8, pin_memory=False, skip=n))
    assert len(items) == n and all(is_skipped(b) for b in items)


def test_trainer_fast_forward_uses_placeholders_and_falls_back():
    from roboichi.data.pretrain import SKIPPED
    from roboichi.train.pretrain import Trainer
    stream = [{"i": i} for i in range(10)]
    calls = []

    def factory(epoch, skip=0, misalign=False):
        calls.append(skip)
        if skip and not misalign:
            return [{SKIPPED: True}] * skip + stream[skip:]
        if skip:  # a placeholder after the skipped range: round-robin broke
            return [{SKIPPED: True}] * (skip - 1) + [stream[skip - 1], {SKIPPED: True}] + stream[skip + 1:]
        return list(stream)

    tr = object.__new__(Trainer)
    tr.train_factory, tr.epoch, tr._cursors_saved = None, 0, None
    tr.cfg = {"data": {"num_workers": 2}}
    tr._default_train_factory = factory
    assert list(tr._fast_forward(4)) == stream[4:] and calls == [4]
    calls.clear()
    tr._default_train_factory = lambda epoch, skip=0: factory(epoch, skip, misalign=True)
    assert list(tr._fast_forward(4)) == stream[4:] and calls == [4, 0]
    calls.clear()
    tr._default_train_factory = factory
    assert list(tr._fast_forward(10)) == [] and calls == [10]


@pytest.mark.parametrize("workers,ds_kw,bucket", [
    (0, {}, 8), (2, {}, 8), (3, {}, 8),
    (2, {"seat": "all"}, 13),  # windows start inside a game
    (2, {"seat": "all", "views": ("omniscient",)}, 8),  # one sample per game
])
def test_cursor_resume_matches_the_stream(sample_index, workers, ds_kw, bucket):
    """Resume from per-worker cursors (no skipped game is read) and get exactly the rest of the stream."""
    from roboichi.data.pretrain import CURSOR, is_skipped

    def loader(**kw):
        ds = PretrainDataset(sample_index, "train", seed=5, **ds_kw)
        return make_loader(ds, tokens_per_batch=1024, num_workers=workers, bucket_size=bucket, pin_memory=False, **kw)

    full = list(loader(track=True))
    w = max(1, workers)
    assert len(full) > 2 * w + 3
    for skip in (1, w, w + 1, 2 * w + 1):  # before any worker runs dry (the trainer checks that case)
        cursors = [None] * w
        for b in full[:skip]:
            cursors[b[CURSOR]["w"]] = b[CURSOR]
        items = list(loader(skip=skip % w, cursors=cursors, track=True))
        lead = skip % w
        assert all(is_skipped(b) for b in items[:lead]) and not any(is_skipped(b) for b in items[lead:])
        rest = items[lead:]
        assert len(rest) == len(full) - skip
        for a, b in zip(rest, full[skip:]):
            assert a[CURSOR] == b[CURSOR]
            assert all(torch.equal(a[k], b[k]) for k in a if isinstance(a[k], torch.Tensor))


def test_iter_from_skips_whole_games(sample_index):
    ds = PretrainDataset(sample_index, "train", seed=5, seat="all")
    full = [s["kind"] for s in ds]
    for start in (8, 3, 13):  # game boundary, and inside a game (that game is regenerated, its first seats dropped)
        rest = [s["kind"] for s in ds.iter_from(start)]
        assert len(rest) == len(full) - start and all(np.array_equal(a, b) for a, b in zip(rest, full[start:]))
    omni = PretrainDataset(sample_index, "train", seed=5, seat="all", views=("omniscient",))
    assert omni.samples_per_game == 1
    full = [s["kind"] for s in omni]
    assert all(np.array_equal(a["kind"], b) for a, b in zip(omni.iter_from(5), full[5:]))


def test_usable_cursors_validates_fields():
    from roboichi.train.pretrain import Trainer

    tr = object.__new__(Trainer)
    tr.cfg, tr.train_factory = {"data": {"num_workers": 2}}, None
    good = [{"w": 0, "n": 2, "offset": 8, "idx": 1, "rng": {"bit_generator": "PCG64"}},
            {"w": 1, "n": 1, "offset": 0, "idx": 0, "rng": {"bit_generator": "PCG64"}}]
    tr._cursors_saved = good
    assert tr._usable_cursors(3) is good and tr._usable_cursors(4) is None
    for bad in ({"offset": -1}, {"idx": "1"}, {"rng": None}, {"w": 1}):
        tr._cursors_saved = [{**good[0], **bad}, good[1]]
        assert tr._usable_cursors(3) is None
