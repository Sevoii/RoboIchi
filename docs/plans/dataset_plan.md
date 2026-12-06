# Pretraining dataset plan (v1, 2026-12-06)

Goal: turn the 2.3M Houou games already in `data/shards/` (event-row shards from `bot/preprocess.py`, read by
`bot/shard_dataset.py`) into batches for transformer pretraining on the local RTX 3060, using the Rust tokenizer
(`riichienv_ext.tokenize_game`, spec `docs/plans/tokenizer_plan.md`).

**Tokenize on the fly, do not materialize token arrays.** Each token carries ~130 bytes (hand[37], reveal[37],
numeric f16[24], meld[4], ...); 2.3M games x 4 seats x ~1k tokens would be ~1 TB. The tokenizer runs at ~4 Mtok/s per
core, far above what a 3060 can train on, so the loader tokenizes from the event shards in DataLoader workers.
What we *do* build offline is a small game index and corpus statistics.

Roles: coder = Codex GPT-6.2-Sol (low); reviewer = Claude Haiku; coordinator = Claude (merges, runs the full build).
Branch `wp/dataset`, worktree `../RoboIchi-wt/dataset`.

## Licensing / clean room
New Python code goes in `roboichi/data/` with `SPDX-License-Identifier: Apache-2.0` headers. Tokenizer changes are in
`riichienv_ext/` (Apache-2.0). Do **not** open, import or copy anything from `libriichi/` or `mortal/` (AGPL).
Reading `bot/preprocess.py` / `bot/shard_dataset.py` (schema) is fine.

## D1. Decision classes in the tokenizer (`riichienv_ext`)
Add an output array `dec_class u8[D]` (bitfield, one per decision, same order as `dec_pos`), computed from the
tokenizer's full state at the decision, for the view's own seat:
| bit | name | rule |
|---|---|---|
| 0 | `FORCED` | popcount(legal mask) == 1 |
| 1 | `ALL_LAST` | existing rule (south 4 or any west round) |
| 2 | `CALL` | mask contains chi/pon/daiminkan (a call option in a response window) |
| 3 | `RIICHI` | mask contains riichi |
| 4 | `PUSH_FOLD` | at least one opponent has declared riichi (accepted or pending) and we are not in riichi, discard-type decision |
| 5 | `NEAR_TENPAI` | own-turn discard decision with own shanten (14-tile hand, before discarding) <= 1, not in riichi |
| 6 | `EXTRA` | `extra_weights[i] > 0` was passed (reserved for Mortal-hard labels later) |
- `dec_weight` becomes: 0 if FORCED, else 2 if any of ALL_LAST/CALL/RIICHI/PUSH_FOLD/NEAR_TENPAI/EXTRA, else 1, and
  still `max(.., extra_weight)`. Keep it computed in Rust so live and offline agree. Apply the same to the streaming
  `Tokenizer` (`push_action` path) so `tokens()` output also has `dec_class`.
- Suit swap does not change classes. Truncation keeps the classes of retained decisions.
- Tests (Rust + Python): a constructed or fixture case for every bit; FORCED never co-weighted (weight 0 even if
  other bits are set); streaming == batch equality covers `dec_class`.

## D2. Game index (`roboichi/data/index.py`, CLI `python -m roboichi.data.index`)
One pass over shard **metadata only** (`g_*` arrays; do not load events) -> `data/index/games.npz`:
`shard u16, local u32, db_id u32, n_events u32, n_decisions u32, go_type i32, keep bool, split u8` (+ `shards` name list).
- Filter (`keep`): game parsed (present in shard), `go_type` not in {171, 175}, all 4 `dan` != 0 and != 255.
  Keep 233 (fast). Record each exclusion reason count in `data/index/index_stats.json`.
- Split from md5(log_id) % 100: existing `is_val` (==0) -> val (1); ==1 -> test (2); else train (0). Must agree with
  `g_is_val` (assert).
- Runtime target: < 5 min.

## D3. Corpus scan (`roboichi/data/scan.py`, CLI `python -m roboichi.data.scan --workers N`)
Multiprocessing over shards (one shard per task). For every kept game: tokenize the 4 player views and the omniscient
view with `max_len=1_000_000` (no truncation), no augmentation, `aux=True` for player views. Collect:
- token-length histograms per view type (player / omniscient), per game and per round; fraction of player sequences
  over 2048 and the mean number of dropped rounds at 2048.
- decision counts by class bit and by weight; tokens per game; games per split.
- any tokenizer error -> record (shard, local, log_id, message); do not crash. Expected: zero errors
  (the ryukyoku classification is a hard error by design; the full-corpus check is part of this scan).
- wall time and tokens/s.
Output: `data/index/scan_stats.json` + `data/index/errors.jsonl`; `--limit-shards K` for quick runs.
Errors become an extra index exclusion (`keep=False`, reason `tokenizer_error`) via `index.py --apply-errors`.

## D4. Pretraining dataset (`roboichi/data/pretrain.py`)
`PretrainDataset(torch.utils.data.IterableDataset)`:
- Args: `index_path`, `split`, `views=("player",)` (optionally `"omniscient"` -> returns the omniscient sequence of the
  same game alongside, for a critic), `seat="random"|"all"|int`, `suit_perm="random"|None`, `history_dropout=0.15`,
  `max_len=2048`, `aux=True`, `shuffle_buffer` (games), `seed`, `epoch`, `extra_weights_fn=None`.
- Sharding: shards are split across (distributed rank x DataLoader worker); shard order and within-shard game order
  shuffled per (seed, epoch); `torch.utils.data.get_worker_info()`; a fixed (seed, epoch) gives a deterministic stream.
- Each worker loads one shard at a time (decompressed shard ~0.5 GB: keep at most 1-2 shards resident per worker,
  document the RAM budget), yields per-sequence dicts of numpy arrays as output by `tokenize_game`.
- `seat="random"` picks one seat per game per epoch; `"all"` yields 4 sequences per game.
- Val/test: no augmentation, `history_dropout=0`, deterministic.

`collate_pretrain(batch, pad_to_multiple=64)` -> dict of torch tensors: token fields padded to `[B, L]`
(pad `kind` = a dedicated PAD id documented in the tokenizer, attention mask `bool[B, L]`), decisions flattened to
`[N]` with `dec_batch` (sequence index), `dec_pos`, `dec_target`, `dec_mask` (as int64 bit pattern; also a helper to
expand to bool[N, 46]), `dec_kan_select`, `dec_weight` (float32), `dec_class`, aux targets flattened the same way.
`make_loader(...)` helper with length-bucketed batching by token budget (`tokens_per_batch`, e.g. 32k), pinned memory,
persistent workers.

## D5. Benchmark + tests
- `python -m roboichi.data.bench --workers N`: sequences/s, tokens/s, decisions/s through `make_loader` on the real
  shards (CPU only, no model). Target >= 150k tokens/s with 8 workers on this 16-thread machine; report what it gets.
- `tests/data/`: index filter/split on a synthetic shard; determinism (same seed+epoch -> same stream, different
  epoch -> different order); worker sharding covers every kept game exactly once with `seat="all"`; collate shapes and
  padding; decision gather sanity (token at `dec_pos+1` is an ACT kind whose action matches `dec_target`, except kan
  select); augmentation is applied in train and absent in val. Use `data/shards_sample/` for fixture data.

## Out of scope (later)
Mortal-hard labels (Mortal Q on a sample of decisions -> `extra_weights`), Q-head targets, the model and training loop.

## Progress
- 2026-12-06: plan v1 written. Coder: Codex Sol (herdr), reviewer: Haiku subagent.
- 2026-12-06: D1-D5 done (Codex Sol). Full scan: 2,310,820 games kept, 0 tokenizer errors, 4/9.2M player seqs > 2048.
  Loader 3.45M tokens/s (8 workers). Haiku review: approve with fixes (shanten pruning verified exact on 23k cases);
  fixes applied by coordinator (full shard shuffle, batch shuffle, relative DATA_ROOT, docs). Merged to master.
  Open: weight-2 covers 60% of decisions (NEAR_TENPAI/CALL broad) — revisit after first pretraining evals.
