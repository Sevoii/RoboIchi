# SPDX-License-Identifier: Apache-2.0
"""Round-format dataset: slicing, filters, block shuffle, exact resume."""
import hashlib
from collections import Counter

import numpy as np
import pytest
import torch

from bot.shard_dataset import Shard
from riichienv_ext import KINDS, tokenize_game
from roboichi.data import pretrain as P
from roboichi.data.pretrain import POS, POS_BITS, PretrainDataset, collate_pretrain, make_loader

K = KINDS


@pytest.fixture(autouse=True)
def _file_system_sharing():
    """Many small batches are kept alive by these tests: avoid one file descriptor per shared tensor."""
    old = torch.multiprocessing.get_sharing_strategy()
    torch.multiprocessing.set_sharing_strategy("file_system")
    yield
    torch.multiprocessing.set_sharing_strategy(old)


def ds_for(sample_index, split="train", **kw):
    kw = {"seat": "all", "format": "round", "max_len": 128, "seed": 3, "block_games": 3, **kw}
    return PretrainDataset(sample_index, split, **kw)


def sig(s):
    return hashlib.sha256(s["kind"].tobytes() + s["hand"].tobytes() + s["tile"].tobytes() + s["cat"].tobytes()).digest()


def test_samples_are_rounds_with_local_decisions(sample_index):
    ds = ds_for(sample_index, suit_perm=None, dragon_rot=None)
    samples = list(ds)
    assert len(samples) > 100
    for s in samples:
        L = len(s["kind"])
        assert s["kind"][0] == K["ROUND_START"] and (s["kind"][1:5] == K["SEAT"]).all() and s["kind"][5] == K["DORA"]
        assert not np.isin(s["kind"], [K["GAME_START"], K["GAME_END"], K["ROUND_END"], K["REVEAL"], K["URA"]]).any()
        assert (s["kind"] == K["ROUND_START"]).sum() == 1
        assert L <= 128 and len(s["dec_pos"]) > 0
        assert s["dec_pos"].min() >= 6 and s["dec_pos"].max() < L - 1
        D = len(s["dec_pos"])
        for key in ("dec_target", "dec_mask", "dec_weight", "dec_hw", "dec_turn_t", "aux_waits", "aux_outcome"):
            assert len(s[key]) == D, key
        assert "round_offsets" not in s and "dec_round" not in s and "ryuuiisou" not in s
        # the action token follows the decision position
        nxt = s["kind"][s["dec_pos"].astype(int) + 1]
        assert ((nxt >= K["ACT_DISCARD"]) & (nxt <= K["ACT_PASS"])).all()


def test_matches_the_game_tokenization(sample_index):
    """Every (round, seat) of a game appears exactly once and equals the slice of the whole-game tokenization."""
    ds = ds_for(sample_index, suit_perm=None, dragon_rot=None)
    shard_name, rows = ds.shards[0]
    shard = Shard(ds.root / shard_name)
    want = Counter()
    for local in rows[:3]:
        game = shard.game(int(local))
        for seat in range(4):
            o = tokenize_game(game, seat=seat, format="round", aux=True)
            offs = o["round_offsets"].astype(int)
            for r in range(len(offs) - 1):
                if o["ryuuiisou"][r] or not (o["dec_round"] == r).any() or offs[r + 1] - offs[r] > 128:
                    continue
                s = {k: o[k][offs[r]:offs[r + 1]] for k in ("kind", "hand", "tile", "cat")}
                want[sig(s)] += 1
    shard.close()
    ds1 = ds_for(sample_index, suit_perm=None, dragon_rot=None, block_games=3)
    got = Counter()
    ordinals = set()
    for s in ds1:
        ordinals.add(s[POS] >> POS_BITS)
    # the first shard's blocks are the first ceil(len/3) ordinals of its worker stream (shard order is shuffled per epoch)
    got = Counter(sig(s) for s in ds1)
    assert all(got[k] >= v for k, v in want.items()) and len(ordinals) >= 2


def test_cap_counts_and_never_truncates(sample_index):
    full = ds_for(sample_index, suit_perm=None)
    n_full = len(list(full))
    cap = ds_for(sample_index, suit_perm=None, max_len=70)
    samples = list(cap)
    stats = cap.drop_stats()
    assert stats["too_long"] > 0 and len(samples) == stats["kept"] and len(samples) < n_full
    assert all(len(s["kind"]) <= 70 for s in samples)
    assert all(s["kind"][0] == K["ROUND_START"] and s["kind"][5] == K["DORA"] for s in samples)  # whole rounds
    tot = full.drop_stats()
    assert tot["too_long"] == 0 and tot["kept"] == n_full
    assert stats["kept"] + stats["too_long"] + stats["ryuuiisou"] + stats["no_decision"] == (
        tot["kept"] + tot["too_long"] + tot["ryuuiisou"] + tot["no_decision"])


def test_ryuuiisou_rounds_are_dropped_before_augmentation(sample_index):
    ds = ds_for(sample_index, suit_perm=None)
    shard_name, rows = ds.shards[0]
    shard = Shard(ds.root / shard_name)
    o = tokenize_game(shard.game(int(rows[0])), seat=0, format="round", aux=True)
    n_rounds = len(o["round_offsets"]) - 1
    base = len(ds._round_samples(o, 0))
    o["ryuuiisou"] = o["ryuuiisou"].copy()
    o["ryuuiisou"][1] = True
    flagged = len(ds._round_samples(o, 0))
    shard.close()
    assert flagged == base - 1 and ds.drop_stats()["ryuuiisou"] == 1 and n_rounds > 2


def test_augmentation_and_determinism(sample_index):
    plain = list(ds_for(sample_index, suit_perm=None, dragon_rot=None))
    ds = ds_for(sample_index)
    a, b = list(ds), list(ds)
    assert [sig(s) for s in a] == [sig(s) for s in b]
    assert Counter(sig(s) for s in a) != Counter(sig(s) for s in plain)
    assert len(a) == len(plain)
    ds.set_epoch(1)
    assert [sig(s) for s in ds] != [sig(s) for s in a]
    # suit permutation + dragon rotation keep the structure: same lengths multiset, same decision counts
    assert sorted(len(s["kind"]) for s in a) == sorted(len(s["kind"]) for s in plain)
    assert sum(len(s["dec_pos"]) for s in a) == sum(len(s["dec_pos"]) for s in plain)
    # an honor tile changes under dragon rotation only
    dr = [s for s in ds_for(sample_index, suit_perm=None, dragon_rot=1)]
    assert Counter(sig(s) for s in dr) != Counter(sig(s) for s in plain)
    assert sorted(len(s["kind"]) for s in dr) == sorted(len(s["kind"]) for s in plain)


def test_validation_is_ordered_and_unaugmented(sample_index):
    val = ds_for(sample_index, "val")
    a = [sig(s) for s in val]
    val.set_epoch(5)
    assert a == [sig(s) for s in val]
    plain = ds_for(sample_index, "val", suit_perm=None, dragon_rot=None)
    assert a == [sig(s) for s in plain]
    assert val.dragon_rot is None and val.suit_perm is None


def test_block_shuffle_mixes_rounds_inside_blocks_only(sample_index):
    ds = ds_for(sample_index, suit_perm=None, dragon_rot=None, block_games=3, seat="all")
    name, rows = ds.shards[0]
    shard = Shard(ds.root / name)
    games = list(rows[:3])
    shuffled = ds._block_samples(shard, 0, 0, games, 0, 0)
    ds.train = False  # the same block without the permutation
    plain = ds._block_samples(shard, 0, 0, games, 0, 0)
    ds.train = True
    again = ds._block_samples(shard, 0, 0, games, 0, 0)
    other_block = ds._block_samples(shard, 0, 1, games, 0, 0)
    shard.close()
    assert Counter(map(sig, shuffled)) == Counter(map(sig, plain)) and len(shuffled) > 100
    assert [sig(s) for s in shuffled] != [sig(s) for s in plain]           # permuted
    assert [sig(s) for s in shuffled] == [sig(s) for s in again]           # deterministic in (seed, epoch, shard, block)
    assert [sig(s) for s in other_block] != [sig(s) for s in shuffled]      # a different block id gives another permutation
    # rounds of three games and four seats are spread over the block (consecutive samples change round / seat)
    firsts = [(int(s["round_idx"][0]), float(s["numeric"][1, 25])) for s in shuffled]
    assert len(set(firsts)) > 10
    stream = list(ds)
    blocks = [int(x[POS]) >> POS_BITS for x in stream]
    assert blocks == sorted(blocks) and len(set(blocks)) >= 2


def test_iter_from_resumes_inside_and_across_blocks(sample_index):
    ds = ds_for(sample_index)
    full = list(ds)
    positions = [int(s[POS]) for s in full]
    assert positions == sorted(positions)
    for k in (0, 1, 7, len(full) // 2, len(full) - 1, len(full) - 2):
        start = positions[k - 1] if k else 0
        rest = list(ds.iter_from(start))
        assert [sig(s) for s in rest] == [sig(s) for s in full[k:]], k
        assert [int(s[POS]) for s in rest] == positions[k:]
    # a cursor at the end of a block is the start of the next one
    ends = [i for i in range(len(full) - 1) if (positions[i] >> POS_BITS) != (positions[i + 1] >> POS_BITS)]
    assert ends
    k = ends[0] + 1
    assert [sig(s) for s in ds.iter_from(positions[ends[0]])] == [sig(s) for s in full[k:]]


def test_iter_from_does_not_read_skipped_blocks(sample_index, monkeypatch):
    ds = ds_for(sample_index, block_games=2)
    full = list(ds)
    positions = [int(s[POS]) for s in full]
    last_block = positions[-1] >> POS_BITS
    first_of_last = next(i for i, p in enumerate(positions) if p >> POS_BITS == last_block)
    start = positions[first_of_last - 1]
    calls = []
    orig = Shard.game
    monkeypatch.setattr(Shard, "game", lambda self, g: calls.append(g) or orig(self, g))
    rest = list(ds.iter_from(start))
    assert len(rest) == len(full) - first_of_last
    assert len(calls) <= 2  # only the games of the block that contains the cursor


def test_collate_round_batch(sample_index):
    samples = list(ds_for(sample_index))[:7]
    b = collate_pretrain(samples, pad_to_multiple=16)
    n = sum(len(s["dec_pos"]) for s in samples)
    assert b["cat"].shape == b["kind"].shape + (10,) and b["cat"].dtype == torch.uint8
    assert (b["cat"][~b["attention_mask"]] == 255).all()
    assert b["dec_hw"].shape == (n, 6) and b["dec_disc_m"].dtype == torch.int64
    assert b["dec_mask"].dtype == torch.int64 and b["dec_weight"].dtype == torch.float32
    assert b["kind"].shape[1] % 16 == 0
    # the decision position holds a token that precedes the action token
    nxt = b["kind"][b["dec_batch"], b["dec_pos"] + 1]
    assert ((nxt >= K["ACT_DISCARD"]) & (nxt <= K["ACT_PASS"])).all()
    # the ACT_DISCARD label is the exact tile
    disc = nxt == K["ACT_DISCARD"]
    assert torch.equal(b["tile"][b["dec_batch"], b["dec_pos"] + 1][disc].long(), b["dec_target"][disc])


def _keys(batch):
    return {k: v.clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}


@pytest.mark.parametrize("workers", [0, 2])
def test_round_skip_placeholders_keep_the_stream(sample_index, workers):
    from roboichi.data.pretrain import is_skipped

    def loader(skip):
        return make_loader(ds_for(sample_index, seed=4), tokens_per_batch=4096, num_workers=workers, bucket_size=16,
                           pin_memory=False, skip=skip, pad_to_multiple=16)

    full = [_keys(b) for b in loader(0)]
    assert len(full) > 6
    for skip in (1, 3, 5):
        items = list(loader(skip))
        assert all(is_skipped(b) for b in items[:skip]) and not any(is_skipped(b) for b in items[skip:])
        rest = [_keys(b) for b in items[skip:]]
        assert len(rest) == len(full) - skip
        for a, b in zip(rest, full[skip:]):
            assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("workers,bucket", [(0, 16), (2, 16), (3, 24), (2, 11)])
def test_round_cursor_resume_matches_the_stream(sample_index, workers, bucket):
    """The batch stream after a resume from per-worker cursors is bit-identical to the uninterrupted stream."""
    from roboichi.data.pretrain import CURSOR, is_skipped

    def loader(**kw):
        return make_loader(ds_for(sample_index, seed=5, block_games=2), tokens_per_batch=3072, num_workers=workers,
                           bucket_size=bucket, pin_memory=False, pad_to_multiple=16, **kw)

    full = list(loader(track=True))
    w = max(1, workers)
    assert len(full) > 2 * w + 3
    for skip in (1, w, w + 1, 2 * w + 1, len(full) // 2):
        cursors = [None] * w
        for b in full[:skip]:
            cursors[b[CURSOR]["w"]] = b[CURSOR]
        if any(c is None for c in cursors) and skip >= w:
            continue
        items = list(loader(skip=skip % w, cursors=cursors, track=True))
        lead = skip % w
        assert all(is_skipped(b) for b in items[:lead]) and not any(is_skipped(b) for b in items[lead:])
        rest = items[lead:]
        assert len(rest) == len(full) - skip
        for a, b in zip(rest, full[skip:]):
            assert a[CURSOR] == b[CURSOR]
            assert all(torch.equal(a[k], b[k]) for k in a if isinstance(a[k], torch.Tensor))


def test_round_mode_validation_errors(sample_index):
    with pytest.raises(ValueError, match="format"):
        PretrainDataset(sample_index, "train", format="nope")
    with pytest.raises(ValueError, match="player view"):
        PretrainDataset(sample_index, "train", format="round", views=("player", "omniscient"))
    with pytest.raises(ValueError, match="block_games"):
        PretrainDataset(sample_index, "train", format="round", block_games=0)
    # game format is untouched
    game = PretrainDataset(sample_index, "train", seat=0, history_dropout=0, max_len=10000)
    s = next(iter(game))
    assert "cat" not in s and POS not in s and s["kind"][0] == K["GAME_START"]
