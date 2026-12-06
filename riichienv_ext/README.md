<!-- SPDX-License-Identifier: Apache-2.0 -->
# riichienv_ext

Apache-2.0 Rust crate + pyo3 module extending [RiichiEnv](https://github.com/smly/RiichiEnv) with:

* `codec` -- Tile136 <-> Tile37 and RiichiEnv `Action` <-> Mortal-46 action index / u64 legal mask
  (including the two-stage kan-select and red-five rules).
* `events` -- mjai events -> event / kyoku / outcome rows identical to the shard format of
  `bot/preprocess.py`, plus per-seat perspective masking.
* `vecenv` -- `VecEnv`: many games stepped in parallel (rayon, GIL released), per-seat event streams,
  preempted/executed bookkeeping, per-round deterministic seeding (see "VecEnv" below).

Clean-room: written from the behavioural specs in `docs/plans/riichienv_ext_plan.md` (section 3); no libriichi /
Mortal source was used.

## Mortal-46 action space

| idx | meaning |
|---|---|
| 0-33 | discard a non-red tile of that type (a red-only five is 34-36, never 4/13/22) |
| 34/35/36 | discard red 5m / 5p / 5s |
| 37 | declare riichi (the discard is a separate decision) |
| 38/39/40 | chi, called tile lowest / middle / highest of the run |
| 41 | pon |
| 42 | kan (daiminkan / ankan / kakan); **always followed by a kan-select decision** |
| 43 | win (tsumo or ron) |
| 44 | kyuushu kyuuhai |
| 45 | pass (RiichiEnv offers it whenever a seat answers someone else's tile) |

Kan-select: legal set = de-red tile types 0-33 that can be kanned (mask bits 0-33). Tie-breaks when several
RiichiEnv actions share an index: the option that **consumes the most red fives** wins, then (discards) the drawn
tile (tsumogiri), then list order.

## Python API

```python
import riichienv_ext as X
obs = env.get_observation(seat); la = obs.legal_actions()
mask = X.legal_mask(la)                       # int, bit i = Mortal-46 index i legal
kmask = X.kan_select_mask(la)                 # int, bits 0-33 = kannable tile types
keys = X.legal_keys(la)                       # [(idx, kan_tile|None) | None] per action
act = X.resolve_action(la, idx, kan_tile=None, drawn=obs.drawn_tile)   # element of `la`, or None
X.action_key(act); X.tile136_to_37(t); X.tile37_to_136(t)
tables = X.encode_events(events, perspective=None)  # events: list[dict | str]; perspective: seat 0-3 or None
```

`encode_events` returns numpy arrays named and typed exactly like the shard arrays (`ev_*`, `ky_*`, `oc_*`;
game index 0, event rows = position in `events`). Perspective view for seat `s`: other seats' `tsumo` tiles and
`start_kyoku` hands become 255.

Actions are duck-typed (`action_type`, `tile`, `consume_tiles`), so RiichiEnv's own `Action` objects are used
directly; this crate does not register any RiichiEnv pyclass.

## VecEnv

```python
env = X.VecEnv(n_games, seed_schedule, rule=None, record_logs=False, threads=None,
               *, game_mode="4p-red-half", log_dir=None, auto_reset=True)
while True:
    p = env.poll(omniscient=False)         # dict of numpy arrays (layout below)
    if p["all_done"]: break
    actions = policy(p)                    # int16[p["n_decisions"]]
    env.step(actions)
```

Rust owns one RiichiEnv `GameState` per slot. Games use `SeedMode::PerRound` (forced; the wall of a round is a
pure function of `(game_seed, round_wind, kyoku, honba)`) and the fork's default Tenhou rule unless `rule` is given
(`"tenhou"`, `"mjsoul"`, a dict of `GameRule` fields, or a `riichienv.GameRule`). `game_mode`: `"4p-red-half"`
(hanchan, default), `"4p-red-east"`, `"4p-red-single"`. `threads=None` = number of CPUs.

**Seed schedule.** Slot `i` starts with `seed_schedule[i]`; the rest are consumed in order as games finish
(slots are served in index order, so the assignment is deterministic and independent of the thread count).
A finished game is *reported* by one poll (`done`), and the next poll resets that slot with the next seed. When the
schedule is exhausted (or `auto_reset=False`) the slot goes idle (`active=False`, `game_id=-1`) for good;
`all_done` is true once no slot can produce a decision any more. Seeds that do not fit in `n_games` slots at
construction leave the extra slots idle.

**Decisions.** A decision is a (game, seat) the engine waits for. In a response window (a discard, or a kan that
can be robbed) *every* seat that may call or ron is asked at once; priority (ron > pon/kan > chi; double ron
allowed) is resolved by the engine after all answers are in. `step` answers the rows of the last poll, in order:
`int16` Mortal-46 indices (0-45, within `mask`). Answer 42 (kan) is not applied immediately: the next poll lists
that seat again with `kan_select=True`, `mask` = kannable tile types (bits 0-33), and the answer is the tile
type 0-33 (the other seats' answers of that window are held meanwhile). Invalid answers (not in the mask, wrong
length, or no poll since the last step) raise `RuntimeError` and apply nothing.

### `poll()` arrays

Decisions (length `n_decisions`, ordered by game then seat): `game_idx` int32, `seat` uint8, `mask` uint64 (bit i =
Mortal-46 index i legal; kan-select rows: bits 0-33), `kan_select` bool.

Event streams, **flat CSR**. A stream is the new rows since the previous poll; perspective stream
`k = game*4 + seat` (`k` in `0..4*n_games`), omniscient stream `k = game` (only with `omniscient=True`, keys
prefixed `om_`). Rows of stream `k` are `[ev_offsets[k], ev_offsets[k+1])` of the flat arrays
(`ev_offsets` int64, length `#streams+1`):

| family | flat arrays (axis 0 = row) | offsets |
|---|---|---|
| events | `ev_type ev_actor ev_target ev_pai ev_flags` uint8; `ev_consumed` uint8 `[R,4]` | `ev_offsets` |
| kyoku | `ky_event_row` uint32, `ky_bakaze ky_kyoku ky_honba ky_kyotaku ky_oya ky_dora_marker` uint8, `ky_scores` int32 `[K,4]`, `ky_tehais` uint8 `[K,4,13]` | `ky_offsets` |
| outcome | `oc_event_row` uint32, `oc_kind oc_actor oc_target` uint8, `oc_deltas` int32 `[O,4]`, `oc_ura_markers` uint8 `[O,5]` | `oc_offsets` |

Same columns and encoding as `encode_events` / the shards (no `*_game` columns). `ky_event_row` / `oc_event_row`
are positions in the *whole game's* stream (not in this poll's slice), so concatenating a game's slices gives
exactly `encode_events(mjai_log, perspective)`. Perspective view of seat `s`: other seats' `tsumo` tiles and
`start_kyoku` hands are 255; omniscient = unmasked. Rows stay in the poll of the step that produced them; polling
twice without a step gives empty deltas the second time.

Per game (length `n_games`): `game_id` int64 (index into the schedule; -1 for idle slots and for games started
with `reset_game` / `start_game_from_round`), `active` bool (a running game with decisions),
`new_game` bool (this poll's streams begin a new game: the first row is `start_game`; discard what you held for
the slot, also after `reset_game`), `done` bool (game finished; its last rows, `end_kyoku`/`end_game`, are in this
poll), `final_scores` int32 `[n,4]` and `final_ranks` uint8 `[n,4]` (1-4, ties by seat; valid where `done`;
`final_scores` include the unclaimed riichi sticks awarded to the winner, so they sum to 100000).

Resolutions of the response windows resolved by the last step (one row per answered decision, in
`res_game, res_seat, res_action (int16, the Mortal-46 index), res_kan_tile (int16, -1 if none), res_outcome`):

| `res_outcome` | meaning |
|---|---|
| `X.OUT_EXECUTED` = 0 | the action took effect (passes and own-turn actions too; every ron of a double ron) |
| `X.OUT_PREEMPTED` = 1 | a chi/pon/kan/ron lost to a higher-priority call or ron of another seat (no event of that seat exists in the log) |
| `X.OUT_ABORTED` = 2 | one of three simultaneous rons while `sanchaho_is_draw`: no ron happened, the round ended in an abortive draw |

`triple_game` int32 / `triple_aborted` bool list the games where three rons were answered (so a sanchahou is
visible even though `ryukyoku.reason` is not part of the event rows); `aborted == False` means all three were
executed (`rule={"sanchaho_is_draw": False}`). `all_done` bool.

### Other methods

**Privileged:** `env.privileged_game_seeds()` returns each slot's current game seed. The per-round walls are a pure
function of the seed, so it reveals every hidden hand and future draw: `poll()` and `state_info()` deliberately do
not contain it, and it must never feed a policy input (seeds of finished games are also in `pop_finished_logs()`).

`env.random_actions(seed=None)` uniformly random legal answers for the last poll (int16; GIL released) -- for smoke
tests and benchmarks. `env.reset_game(i, seed)` restarts slot `i` now (drops undelivered rows; does not consume the
schedule). `env.start_game_from_round(i, layout, scores, round_wind, oya, honba=0, kyotaku=0, seed=None)` starts
slot `i` in an arbitrary round dealt from `layout` (a `riichienv.WallLayout`, a 136-permutation, or a dict with
`haipai, live, rinshan, dora_ind, ura_ind`) via the fork's `start_round`; later rounds of that game use the
per-round walls of `seed` (default: the slot's last seed). Call both *before* `poll` (they invalidate the previous
poll). `record_logs=True` keeps each game's mjai log: `env.pop_finished_logs() -> [(game_id, seed, gzip_bytes)]`
(one JSON event per line), `env.current_log(i)`; `log_dir=` additionally writes
`game_{id:08}_{seed:016x}.mjai.gz`. `env.state_info(i)` (scores, sticks, honba, ...) for invariant checks;
`env.n_games`, `env.num_threads`, `env.seeds_remaining`.

### Benchmark

`python bench/bench_vecenv.py` -- random policy, 256 slots, 1000 hanchan games (16 logical CPUs, Windows,
release build): 1 thread 41 games/s (44k decisions/s), 2: 65, 4: 126, 8: 212, 16: 274 games/s.
Scaling 1 -> 16 threads is ~6.6x (poll assembly and gzip/JSON bookkeeping are serial).

## Rust API

`riichienv_ext::codec::{tile136_to_37, tile37_to_136, action_key, legal_mask, kan_select_mask, legal_set, resolve}`,
`riichienv_ext::events::{EventEncoder (incremental), encode_events, EventTable}`,
`riichienv_ext::vecenv::{VecEnv, Config, PollOut, Streams, OUT_*}` (same protocol as the Python class).

## Build / test

```
python -m venv .venv && pip install maturin numpy pytest
maturin develop --release        # builds the python module (feature `python`)
cargo test --release             # Rust unit + random-game tests (no Python needed)
pytest tests/py                  # codec round trip, encoder == bot/preprocess.py, mask oracle vs shards, VecEnv
```

The path dependency on `riichienv-core` is in `Cargo.toml`; the core is used *without* its `python` feature.
The Python tests import `riichienv` (the fork, branch `roboichi/base`, built with `maturin build` from
`third_party/RiichiEnv`) for `WallLayout`, `round_wall` and the single-env reference.
