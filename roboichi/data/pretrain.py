# SPDX-License-Identifier: Apache-2.0
"""Stream token sequences and build length-bucketed PyTorch batches.

Each worker caches one decompressed shard (budget up to 0.5 GB per worker)
plus a bounded window of tokenized sequences and prefetched batches.
"""

from dataclasses import dataclass
from functools import partial
from itertools import islice
from numbers import Integral

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from bot.shard_dataset import Shard
from riichienv_ext import ACTION_COUNT, tokenize_game
from .index import SPLITS, load_index, shards_root

PAD_KIND = 255
TOKEN_FIELDS = ("kind", "actor", "target", "tile", "tile2", "sub", "round_idx", "turn",
                "flags", "meld", "numeric", "hand", "reveal", "hands4", "cat")
SENTINEL_FIELDS = {"kind", "actor", "target", "tile", "tile2", "sub", "meld", "cat"}
FORMATS = ("game", "round")
POS_BITS = 20  # round mode cursor: (block ordinal << POS_BITS) | sample index inside the block
POS = "_pos"  # round mode: every sample carries the cursor offset that follows it


def _shuffled_games(rows, rng, buffer_size):
    if buffer_size == 0 or buffer_size >= len(rows):
        yield from rng.permutation(rows)
        return
    pending = rows[:buffer_size].copy()
    for row in rows[buffer_size:]:
        position = rng.integers(buffer_size)
        yield pending[position]
        pending[position] = row
    yield from rng.permutation(pending)


class PretrainDataset(IterableDataset):
    """Yield one tokenizer dict per seat, with an optional nested omniscient dict.

    Train uses bounded within-shard game shuffling (zero means a full
    permutation). Evaluation has a fixed order and a fixed random seat per
    game. Capture distributed rank in the parent before workers are spawned.
    Call set_epoch before starting a new loader iterator.

    The stream is deterministic per (seed, epoch) for a fixed num_workers and
    world_size; changing either reassigns shards. ``max_len`` truncation drops
    whole earliest rounds but always keeps the last round, so a sequence may
    slightly exceed ``max_len`` (never observed in the corpus: max 2140 tokens).
    ``shuffle_buffer=0`` (default) fully permutes each shard's games; shards are
    contiguous time slices, so a small buffer would correlate batches.
    """

    def __init__(self, index_path, split, views=("player",), seat="random", suit_perm="random",
                 history_dropout=0.15, max_len=2048, aux=True, shuffle_buffer=0,
                 seed=0, epoch=0, extra_weights_fn=None, format="game", block_games=64, dragon_rot="random",
                 tonpuusen=False):
        super().__init__()
        if format not in FORMATS:
            raise ValueError(f"format must be one of {FORMATS}, got {format!r}")
        if format == "round" and (views != "player" and tuple(views) != ("player",)):
            raise ValueError("round format supports only the player view")
        if isinstance(block_games, bool) or not isinstance(block_games, Integral) or not 1 <= block_games <= 4096:
            raise ValueError("block_games must be an integer from 1 to 4096")
        views = (views,) if isinstance(views, str) else tuple(views)
        if views not in (("player",), ("player", "omniscient"), ("omniscient", "player"),
                         ("omniscient",)):
            raise ValueError("views must contain player, omniscient, or both")
        if seat not in ("random", "all") and (
            isinstance(seat, bool) or not isinstance(seat, Integral) or not 0 <= seat < 4
        ):
            raise ValueError("seat must be random, all, or an integer from 0 to 3")
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        if shuffle_buffer < 0 or seed < 0 or epoch < 0 or max_len < 1 or not 0 <= history_dropout <= 1:
            raise ValueError("Invalid seed, epoch, shuffle buffer, max length, or dropout")
        index = load_index(index_path)
        self.root = shards_root(index, index_path)
        selected = index["keep"] & (index["split"] == SPLITS[split])
        shard_ids = index["shard"][selected]
        locals_ = index["local"][selected]
        ends = np.searchsorted(shard_ids, np.arange(len(index["shards"]) + 1))
        self.shards = [(str(name), locals_[a:b]) for name, a, b in
                       zip(index["shards"], ends[:-1], ends[1:], strict=True) if a != b]
        self.train = split == "train"
        self.views = views
        self.seat = int(seat) if isinstance(seat, Integral) else seat
        self.suit_perm = suit_perm if self.train else None
        self.history_dropout = history_dropout if self.train else 0.0
        self.max_len = max_len
        self.aux = aux
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self._epoch = torch.tensor(epoch, dtype=torch.int64).share_memory_()
        self.extra_weights_fn = extra_weights_fn
        self.format = format
        self.block_games = int(block_games)
        self.dragon_rot = dragon_rot if self.train else None
        self.tonpuusen = bool(tonpuusen)
        if format == "round":
            self.history_dropout = 0.0
        # round mode drop counters per loader slot: [too long, ryuuiisou, no decision, kept] (shared with workers)
        self._drops = torch.zeros(256, 4, dtype=torch.int64).share_memory_()
        distributed = torch.distributed.is_initialized()
        self.rank = torch.distributed.get_rank() if distributed else 0
        self.world_size = torch.distributed.get_world_size() if distributed else 1

    @property
    def epoch(self):
        return int(self._epoch.item())

    def set_epoch(self, epoch):
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self._epoch.fill_(epoch)

    @property
    def samples_per_game(self):
        """Samples yielded per game: one omniscient sample alone, else one per seat (both views share a sample)."""
        return 4 if self.seat == "all" and self.views != ("omniscient",) else 1

    def __iter__(self):
        return self.iter_from(0)

    def next_offset(self, offset, window):
        """Cursor offset after ``window`` (the samples yielded from ``offset`` on)."""
        return int(window[-1][POS]) if self.format == "round" else offset + len(window)

    def drop_stats(self):
        """Round mode: rounds dropped so far by all workers (``too_long``, ``ryuuiisou``, ``no_decision``) and kept."""
        t = self._drops.sum(0).tolist()
        return {"too_long": t[0], "ryuuiisou": t[1], "no_decision": t[2], "kept": t[3]}

    def iter_from(self, start):
        """This worker's sample stream from sample ``start`` on. Skipped games are never read or tokenized (the
        per-game RNG is derived from ids, so nothing depends on them); a ``start`` inside a game regenerates that
        game and drops its first samples.

        Round mode: ``start`` is a cursor offset ``(block ordinal << POS_BITS) | index in the block`` (every sample
        carries the offset that follows it under ``POS``). Whole blocks before it are skipped by counting
        (a shard has ceil(games / block_games) blocks), only the block containing ``start`` is regenerated."""
        if start < 0:
            raise ValueError("start must be nonnegative")
        if self.format == "round":
            yield from self._iter_rounds(start)
            return
        per = self.samples_per_game
        games, drop = self._from_game(start // per), start % per
        try:  # a generator itself, so close() still closes the open shard
            for sample in games:
                if drop:
                    drop -= 1
                    continue
                yield sample
        finally:
            games.close()

    def _from_game(self, skip_games):
        worker = get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        slot = self.rank + self.world_size * worker_id
        slots = self.world_size * workers
        epoch = self.epoch if self.train else 0
        order = np.arange(len(self.shards))
        if self.train:
            np.random.default_rng([self.seed, epoch]).shuffle(order)
        for i in order[slot::slots]:
            name, rows = self.shards[i]
            rng = np.random.default_rng([self.seed, epoch, int(i), 1])
            games = _shuffled_games(rows, rng, self.shuffle_buffer) if self.train else iter(rows)
            if skip_games:
                if skip_games >= len(rows):  # the whole shard (its permutation RNG is per shard: nothing to advance)
                    skip_games -= len(rows)
                    continue
                games = islice(games, skip_games, None)
                skip_games = 0
            shard = Shard(self.root / name)
            try:
                for local in games:
                    game = shard.game(int(local))
                    game_rng = np.random.default_rng([self.seed, epoch, int(i), int(local), 2])
                    opts = dict(seed=int(game_rng.bit_generator.random_raw()), suit_perm=self.suit_perm,
                                history_dropout=self.history_dropout, max_len=self.max_len)
                    both = len(self.views) == 2
                    if "omniscient" in self.views:
                        omni = tokenize_game(game, omniscient=True, **opts)
                        if not both:
                            yield omni
                            continue
                    if self.seat == "all":
                        seats = range(4)
                    elif self.seat == "random":
                        seats = (int(game_rng.integers(4)),)
                    else:
                        seats = (self.seat,)
                    weights = self.extra_weights_fn(game) if self.extra_weights_fn else None
                    for seat in seats:
                        out = tokenize_game(game, seat=seat, aux=self.aux, extra_weights=weights, **opts)
                        if both:
                            out["omniscient"] = omni
                        yield out
            finally:
                shard.close()
                # Game arrays are zero-copy slices of the cached shard.
                game = None


    # ---- round format ------------------------------------------------------------------------------------------
    def _round_samples(self, o, slot):
        """Slice one whole-game round-format tokenization into one sample per (round, seat); drops (and counts) rounds
        won with ryuuiisou, longer than max_len (never truncated) and without decisions."""
        from roboichi.model.actions import derive_head_targets  # lazy: roboichi.model imports this module
        offs = o["round_offsets"].astype(np.int64)
        n_rounds = len(offs) - 1
        bounds = np.searchsorted(o["dec_round"].astype(np.int64), np.arange(n_rounds + 1))
        dec = {k: v for k, v in o.items() if k.startswith(("dec_", "aux_")) and k != "dec_round"}
        dec.update(derive_head_targets(o))
        drops, out = self._drops[slot % len(self._drops)], []
        for r in range(n_rounds):
            a, b, da, db = int(offs[r]), int(offs[r + 1]), int(bounds[r]), int(bounds[r + 1])
            if o["ryuuiisou"][r]:
                drops[1] += 1
            elif b - a > self.max_len:
                drops[0] += 1
            elif db == da:
                drops[2] += 1
            else:
                drops[3] += 1
                sample = {k: o[k][a:b] for k in TOKEN_FIELDS if k in o}
                sample.update({k: v[da:db] for k, v in dec.items()})
                sample["dec_pos"] = (o["dec_pos"][da:db].astype(np.int64) - a).astype(np.int32)
                out.append(sample)
        return out

    def _block_samples(self, shard, shard_id, block, locals_, epoch, slot):
        samples = []
        for local in locals_:
            game = shard.game(int(local))
            game_rng = np.random.default_rng([self.seed, epoch, shard_id, int(local), 2])
            seats = (range(4) if self.seat == "all" else (int(game_rng.integers(4)),) if self.seat == "random"
                     else (self.seat,))
            weights = self.extra_weights_fn(game) if self.extra_weights_fn else None
            for seat in seats:
                seed = int(np.random.default_rng([self.seed, epoch, shard_id, int(local), 4, seat]).bit_generator.random_raw())
                o = tokenize_game(game, seat=seat, aux=self.aux, extra_weights=weights, format="round",
                                  suit_perm=self.suit_perm, dragon_rot=self.dragon_rot, seed=seed,
                                  tonpuusen=self.tonpuusen)
                samples += self._round_samples(o, slot)
        if self.train:  # the block permutation depends on (seed, epoch, shard, block) only: seekable and exact
            order = np.random.default_rng([self.seed, epoch, shard_id, block, 3]).permutation(len(samples))
            samples = [samples[j] for j in order]
        return samples

    def _iter_rounds(self, start):
        worker = get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        slot = self.rank + self.world_size * worker_id
        slots = self.world_size * workers
        epoch = self.epoch if self.train else 0
        order = np.arange(len(self.shards))
        if self.train:
            np.random.default_rng([self.seed, epoch]).shuffle(order)
        want, first = start >> POS_BITS, start & ((1 << POS_BITS) - 1)
        K, ordinal = self.block_games, 0
        for i in order[slot::slots]:
            name, rows = self.shards[i]
            n_blocks = -(-len(rows) // K)
            if want >= ordinal + n_blocks:  # the whole shard precedes the cursor
                ordinal += n_blocks
                continue
            rng = np.random.default_rng([self.seed, epoch, int(i), 1])
            games = list(_shuffled_games(rows, rng, self.shuffle_buffer)) if self.train else list(rows)
            shard = Shard(self.root / name)
            try:
                for b in range(max(0, want - ordinal), n_blocks):
                    samples = self._block_samples(shard, int(i), b, games[b * K:(b + 1) * K], epoch, slot)
                    for j in range(first if ordinal + b == want else 0, len(samples)):
                        sample = samples[j]
                        # the offset after this sample; the last one of a block points at the start of the next block
                        sample[POS] = (ordinal + b + 1) << POS_BITS if j + 1 == len(samples) else (ordinal + b) << POS_BITS | (j + 1)
                        yield sample
                        samples[j] = None
                    samples = None
            finally:
                shard.close()
            ordinal += n_blocks


def _padded(length, multiple):
    return (length + multiple - 1) // multiple * multiple


def collate_pretrain(batch, pad_to_multiple=64):
    """Pad tokens and flatten decision arrays in batch order."""
    if not batch or pad_to_multiple < 1:
        raise ValueError("A nonempty batch and positive padding multiple are required")
    lengths = np.array([len(sample["kind"]) for sample in batch])
    width = _padded(int(lengths.max()), pad_to_multiple)
    result = {"attention_mask": torch.from_numpy(np.arange(width)[None, :] < lengths[:, None])}
    for key in TOKEN_FIELDS:
        if key not in batch[0]:
            continue
        first = batch[0][key]
        fill = PAD_KIND if key in SENTINEL_FIELDS else 0
        padded = np.full((len(batch), width, *first.shape[1:]), fill, dtype=first.dtype)
        for row, sample in enumerate(batch):
            padded[row, :lengths[row]] = sample[key]
        result[key] = torch.from_numpy(padded)

    counts = [len(sample["dec_pos"]) for sample in batch]
    result["dec_batch"] = torch.from_numpy(np.repeat(np.arange(len(batch), dtype=np.int64), counts))
    for key in batch[0]:
        if key.startswith(("dec_", "aux_")):
            values = np.concatenate([sample[key] for sample in batch])
            if key == "dec_mask":
                values = values.view(np.int64)
            elif key == "dec_weight":
                values = values.astype(np.float32)
            elif key in ("dec_pos", "dec_target"):
                values = values.astype(np.int64)
            result[key] = torch.from_numpy(values)
    for key in ("n_dropped_rounds", "pos_shift"):
        if key in batch[0]:
            result[key] = torch.from_numpy(np.concatenate([sample[key] for sample in batch]))
    if "omniscient" in batch[0]:
        result["omniscient"] = collate_pretrain([sample["omniscient"] for sample in batch], pad_to_multiple)
    return result


def expand_dec_mask(mask):
    """Expand signed int64 storage of legal-action bits to a bool[..., 46] tensor."""
    bits = torch.arange(ACTION_COUNT, device=mask.device, dtype=torch.int64)
    return ((mask.unsqueeze(-1) >> bits) & 1).bool()


def _batch_lengths(sample, multiple):
    primary = _padded(len(sample["kind"]), multiple)
    critic = _padded(len(sample["omniscient"]["kind"]), multiple) if "omniscient" in sample else 0
    return primary, critic


SKIPPED = "_skipped_batch"


def is_skipped(batch):
    """True for the placeholder a resumed loader yields in place of a batch it skips (see make_loader ``skip``)."""
    return isinstance(batch, dict) and batch.get(SKIPPED, False)


CURSOR = "_cursor"


def _collate_or_skip(item, pad_to_multiple):
    if is_skipped(item):
        return item
    samples, cursor = item
    out = collate_pretrain(samples, pad_to_multiple)
    if cursor is not None:
        out[CURSOR] = cursor
    return out


@dataclass
class _BucketedBatches(IterableDataset):
    dataset: PretrainDataset
    budget: int
    multiple: int
    window: int
    skip: int = 0  # global batch count to skip: this worker replaces its share of them with a placeholder
    cursors: tuple = None  # per worker: where to resume (the ``_cursor`` of its last consumed batch), or None
    track: bool = False  # attach a ``_cursor`` to every batch

    def __iter__(self):
        worker = get_worker_info()
        ds = self.dataset
        rng = np.random.default_rng([ds.seed, ds.epoch if ds.train else 0, ds.rank,
                                     worker.id if worker else 0, 2])
        # Every batch carries a cursor: (worker, batches yielded so far, sample offset of its window, the shuffle
        # RNG state before that window, batches of the window yielded so far). Resuming from a cursor rebuilds only
        # that one window; everything before it is skipped without reading a game.
        cur = self.cursors[worker.id if worker else 0] if self.cursors else None
        offset = cur["offset"] if cur else 0
        count = cur["n"] if cur else 0
        drop = cur["idx"] if cur else 0
        if cur:
            rng.bit_generator.state = cur["rng"]
        source = ds.iter_from(offset)
        # The DataLoader takes batches round-robin from its workers, so global batch k comes from worker
        # k % workers while all of them are live. The skipped batches are still formed (their sizes drive the
        # bucketing and the RNG), only collation and the transfer to the main process are saved. The consumer
        # checks the alignment (Trainer._micro_batches), since a worker running dry inside the skipped range
        # would break the round-robin assumption.
        wid, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        pending = (self.skip - wid + workers - 1) // workers if self.skip > wid else 0
        if self.cursors is not None:  # extra leading placeholders (round-robin turn), not stand-ins for batches
            for _ in range(pending):
                yield {SKIPPED: True}
            pending = 0
        while window := list(islice(source, self.window)):
            state = rng.bit_generator.state
            batches = []
            order = sorted((_batch_lengths(sample, self.multiple), i) for i, sample in enumerate(window))
            batch = []
            primary = critic = 0
            for (length, omni_length), i in order:
                needed = (max(primary, length) + max(critic, omni_length)) * (len(batch) + 1)
                if batch and needed > self.budget:
                    batches.append(batch)
                    batch = []
                    primary = critic = 0
                batch.append(window[i])
                primary, critic = max(primary, length), max(critic, omni_length)
            if batch:
                batches.append(batch)
            if ds.train:  # length-sorted within the window; do not yield them length-monotone
                rng.shuffle(batches)
            for j, b in enumerate(batches):
                if j < drop:
                    continue
                count += 1
                if pending:
                    pending -= 1
                    yield {SKIPPED: True}
                else:
                    yield b, ({"w": wid, "n": count, "offset": offset, "rng": state, "idx": j + 1} if self.track else None)
            offset = ds.next_offset(offset, window)
            drop = 0


def make_loader(dataset, tokens_per_batch=32768, num_workers=0, pad_to_multiple=64,
                bucket_size=128, pin_memory=True, worker_init_fn=None, skip=0, cursors=None, track=False):
    """Batch by padded token count, including the critic if present.

    A single sequence larger than the budget is emitted alone. The bucket
    window bounds sequence buffering independently of the game shuffle.
    ``skip`` (resume): the first ``skip`` items are cheap placeholders (``is_skipped``) instead of
    collated batches; every later item is identical to the unskipped stream. ``cursors`` (resume): per worker,
    the ``_cursor`` of the last batch consumed from it; each worker then restarts right after it (``skip`` is
    then only the leading placeholders that restore the round-robin turn, see Trainer._fast_forward).
    ``track``: every real batch carries its ``_cursor`` (a small dict; pop it before using the batch).
    """
    if min(tokens_per_batch, pad_to_multiple, bucket_size) < 1 or num_workers < 0:
        raise ValueError("Invalid batch budget, padding, bucket size, or worker count")
    if skip < 0:
        raise ValueError("skip must be nonnegative")
    buckets = _BucketedBatches(dataset, tokens_per_batch, pad_to_multiple, bucket_size, skip,
                               tuple(cursors) if cursors else None, track)
    return DataLoader(buckets, batch_size=None, num_workers=num_workers,
                      collate_fn=partial(_collate_or_skip, pad_to_multiple=pad_to_multiple),
                      pin_memory=pin_memory, persistent_workers=num_workers > 0,
                      prefetch_factor=1 if num_workers else None, worker_init_fn=worker_init_fn)
