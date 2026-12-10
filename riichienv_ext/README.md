<!-- SPDX-License-Identifier: Apache-2.0 -->
# riichienv_ext

Apache-2.0 Rust crate + pyo3 module extending [RiichiEnv](https://github.com/smly/RiichiEnv) with:

* `codec` -- Tile136 <-> Tile37 and RiichiEnv `Action` <-> Mortal-46 action index / u64 legal mask
  (including the two-stage kan-select and red-five rules).
* `events` -- mjai events -> event / kyoku / outcome rows identical to the shard format of
  `bot/preprocess.py`, plus per-seat perspective masking.
* `tokenizer` / `tokseq` / `shanten` -- the game **tokenizer** (spec `docs/plans/tokenizer_plan.md` v4): turns the
  omniscient event-row stream into player-view / omniscient token sequences + decision targets. See
  [Tokenizer](#tokenizer) below.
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

## Duplicate arena (`roboichi/arena/`)

`riichienv_ext` is a pure Rust extension, so the arena lives in the top-level Python package `roboichi.arena`
(repo root; run from the repo root or put it on `PYTHONPATH`; tests: `pytest tests/arena`). It only needs the built
`riichienv_ext` module.

```
python -m roboichi.arena --challenger random --baseline weak --mode 1v3 --seeds 0:2000 --slots 256 --threads 16 [--json out.json] [--log-dir logs/]
```

```python
from roboichi.arena import run_arena, RandomAgent
res = run_arena("random", "weak", "0:2000", mode="1v3", slots=256, threads=16)   # ArenaResult
print(res.summary()); res.to_json("out.json"); res.paired["avg_pts"]              # mean, se, ci_low, ci_high
```

**Modes.** `1v3`: challenger (agent 0) vs three seats of the baseline (agent 1); every seed is played 4x with the
challenger at seat 0, 1, 2, 3 (variant v = challenger seat). `2v2`: every seed is played 2x, A at seats 0 and 2 then
the pairs swapped (A at seats 1 and 3). All variants share the seed. The VecEnv uses per-round walls (a pure function
of seed, wind, kyoku, honba), so the deals match while the games reach the same round/honba; since calls still shift
later draws in the engine (until the stable-wall rule, WP-F, exists) the duplicates are only partially identical. The
dealer rotates, so a fixed seat only decides who starts as East. Seeds: `0:2000` (end exclusive), `5`, `1,2,3`, mixes.
Many seeds run concurrently: `slots` games live in one VecEnv, each decision row is routed to the agent owning that
seat in that game.

**Agent protocol.** An agent is a callable `act(batch: AgentBatch) -> int16[n]` (Mortal-46 index per row; kan-select
rows: tile type 0-33). `AgentBatch` holds, for the decisions of that agent's seats only: `game_idx` (VecEnv slot,
recycled), `seat`, `mask`, `kan_select`, `new_game`, plus CSR perspective event rows (`ev_*`, `ky_*`, `oc_*` and
`*_offsets`, same encoding as `VecEnv.poll`) accumulated since the agent last saw that (slot, seat); `new_game`
means the stream restarted (first row `start_game`). Agents never get game seeds, game ids or omniscient streams
(`BATCH_KEYS` is the full key set; the arena itself uses only `game_id`, never `privileged_game_seeds`). Subclass
`Agent` (set `needs_events = False` to skip event bookkeeping) or `SeatAgent` (per-(slot, seat) state with
`new_state / observe / decide`, reset on `new_game`). Built-ins: `random` (uniform legal), `weak` (`TsumogiriAgent`:
always tsumogiri, passes every call and ron, never riichi or win), `first` (lowest legal index). Agents may also be
`module:factory` strings or plain callables.

**Statistics.** Placement points use `weights` for ranks 1-4 (default Houou 90/45/0/-135); ranks come from the
engine (ties broken by seat). Per agent: rank counts/distribution, average rank, average placement points, average
raw score delta (final score - 25000; no uma/oka; final scores include unclaimed riichi sticks), over all (game, seat)
instances of the agent, and the same per seat. **Paired** statistics: for each seed take the mean over its duplicate
games of (value of agent 0 - value of agent 1), where an agent's value in one game is the mean over the seats it
plays (1v3: the baseline value is the mean of its 3 seats); the reported mean is the average over seeds, `se` =
sample std (ddof 1) / sqrt(n_seeds), 95% CI = mean +/- 1.96 se. Metrics: `avg_pts`, `avg_rank`, `score_delta`.
Seeds, not games, are the units of independence. Results: `ArenaResult` dataclass, `.summary()` text, `.to_json(path,
include_raw=False)` (raw per-game ranks/scores optional). `log_dir=` writes `seed{seed:016x}_v{variant}.mjai.gz`.
Random agents are seeded per instance; results are independent of `threads`, and (for stateless deterministic agents)
of `slots`.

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

## Tokenizer

Spec: `docs/plans/tokenizer_plan.md` (v4). One implementation for training and self-play: a streaming Rust state
machine (`src/tokenizer.rs`), batch driver / output / augmentation (`src/tokseq.rs`), a clean-room shanten and wait
calculator (`src/shanten.rs`), pyo3 bindings (`src/pybind.rs`) and a slow independent Python reference
(`tests/py/ref_tokenizer.py`, tests only).

### Python API

```python
import riichienv_ext as X

# batch: one game, one view
out = X.tokenize_game(game, seat=0)                  # player view of seat 0 (relative seats)
out = X.tokenize_game(game, omniscient=True)         # omniscient view (absolute seats)
out = X.tokenize_game(game, seat=1, aux=True, suit_perm="random", seed=3, history_dropout=0.15, max_len=2048)
```

`game` is `bot.shard_dataset.Shard.game(g)` (nested dict `events` / `kyoku` / `outcome` / `decisions`, game-local event
rows) or the flat `ev_*/ky_*/oc_*[/dec_*]` arrays of `encode_events`. `decisions` is optional (without it no decision
rows / pass tokens are produced and our other ACT tokens are synthesised from our own event rows).

| argument | meaning |
|---|---|
| `seat` / `omniscient` | one view per call (`seat=0..3`, or `omniscient=True`); loop over seats for all four |
| `aux` | also emit the auxiliary targets (costs one shanten + three wait computations per decision) |
| `suit_perm` | `None`, a permutation `(0,1,2)` (`perm[old_suit] = new_suit`, suits m,p,s) or `"random"` (needs `seed` for reproducibility) |
| `drop_rounds` | drop that many earliest rounds (clamped so one round remains) |
| `history_dropout`, `seed` | with probability p drop a random number (1..n-1) of earliest rounds; deterministic given `seed` |
| `max_len` | length cap (default 2048): earliest whole rounds are dropped until the framed sequence fits (the last round is never split). Round format: ignored; `drop_rounds` / `history_dropout` > 0 raise `ValueError` in `tokenize_game`, `Tokenizer.tokens` and `Live.tokens` |
| `extra_weights` | optional `uint8[n_decision_rows]` (all seats, shard order) weight hints, e.g. 2 for curated-hard / Mortal-hard; the recorded weight is `max(hint, computed)` and a forced decision always stays 0 |
| `rule_flags` | caller bits (0xE000) copied into `GAME_START.flags` |

Streaming (live play): `t = X.Tokenizer(seat=0 | omniscient=True, aux=False)`, then

```python
t.push_event(ev_type, actor, target, pai, flags, consumed, kyoku=None, outcome=None)  # one shard-schema event row
t.push_mjai(event_dict_or_json)       # same, from an omniscient mjai event (what RiichiEnv / VecEnv log)
t.push_action(seat, action, mask=None, kan_select=False, extra_weight=0, consumed=None)
out = t.tokens(drop_rounds=0, max_len=2048, suit_perm=None, seed=None)   # same dict as tokenize_game
t.n_tokens(); t.ended(); t.final_scores()
```

`kyoku` (for `start_kyoku`) is a dict `bakaze, kyoku, honba, kyotaku, oya, dora_marker, scores[4], tehais[4][13]`;
`outcome` (for `hora` / `ryukyoku`) a dict `deltas[4], ura_markers, (kind, actor, target)`. Feed **omniscient** rows.
Call `push_action` for **every** decision of every seat right after the event row it belongs to (in live play: right
after the event row that opened the decision window, before the next row): only the view seat's actions become
tokens, but every seat's ron choice is needed for the sanchahou rule. `action` is the Mortal-46 index (or the de-red
tile type for `kan_select=True`); `mask=None` emits the token without recording a decision. The token of an action is
emitted *immediately* (action insertion rule); the later event row of our own action only confirms it and patches
what the decision does not know (`tsumogiri`, aka-exact meld tiles, `hand`). Chosen-but-preempted actions are simply
never pushed. Helpers: `X.shanten_counts(counts34, n_melds)`, `X.waits_counts(...)`, `X.dora_of(tile37)`,
`X.perm_tile(t, perm)`, `X.perm_mask(mask, perm)`, `X.KINDS`, `X.NUM_FEATURES`, `X.HAND_SIZE`.

### Output arrays (length `L` = tokens, `D` = decisions, view = player or omniscient)

The Python pretraining collator reserves kind ID `255` for PAD and returns a boolean
attention mask. The tokenizer itself never emits PAD.

`dec_class` is a `u8[D]` bitfield. Bits 0 through 6 are FORCED, ALL_LAST, CALL, RIICHI,
PUSH_FOLD, NEAR_TENPAI, and EXTRA. Forced decisions have weight zero. Other decisions
have base weight one or two, with two assigned when any class bit is set, and an extra
weight can raise that value.

| key | dtype / shape | meaning |
|---|---|---|
| `kind` | u8 `[L]` | token kind, see below |
| `actor`, `target` | u8 `[L]` | seats: relative to the view seat (0 self, 1 shimocha, 2 toimen, 3 kamicha) in player view, absolute in omniscient; 255 none |
| `tile`, `tile2` | u8 `[L]` | Tile37 (0-33, 34-36 aka, 255 none); `tile2` = drawn tile of an omniscient OPP_TURN |
| `sub` | u8 `[L]` | ROUND_END outcome (0 tsumo, 1 ron, 2 exhaustive, 3 nagashi mangan, 4 kyuushu, 5 suufon renda, 6 suucha riichi, 7 suukaikan, 8 sanchahou); OPP_CALL / ACT_KAN_SELECT call type (0 chi, 1 pon, 2 daiminkan, 3 kakan, 4 ankan); ACT_CHI type (0 low, 1 mid, 2 high); else 255 |
| `flags` | u16 `[L]` | bit0 tsumogiri, 1 riichi declare, 2 rinshan, 3 last tile (haitei/houtei), 4 chankan, 5 truncated, 6 after-call discard, 7 omniscient view (GAME_START), 8-11 nagashi qualifiers (ROUND_END, bit `8 + relative seat`), 12 winner (REVEAL), 13-15 `rule_flags` (GAME_START) |
| `meld` | u8 `[L,4]` | aka-exact meld tiles, sorted, 255-padded (chi/pon: the 2 hand tiles; daiminkan: 3 hand tiles; kakan: the 3 tiles of the pon; ankan: 4 tiles). URA: the 4 extra ura indicators |
| `round_idx`, `turn` | u8 `[L]` | `bakaze*4 + kyoku-1` (0-15); own draw count in the round (omniscient: total draws // 4), capped 25 |
| `numeric` | f16 `[L,28]` | see below |
| `hand` | u8 `[L,37]` | own concealed hand *after* the token: 34 type counts (red fives included in 4/13/22) + 3 red-five flags; player view only (zeros in omniscient) |
| `reveal` | u8 `[L,37]` | revealed hand (REVEAL tokens), same layout |
| `hands4` | u8 `[L,4,37]` | omniscient view only: all four concealed hands (absolute seats) after the token |
| `dec_pos` | u16 `[D]` | position of the decision (the token the model sees last) |
| `dec_target` | u8 `[D]` | Mortal-46 action (0-45) or, for `dec_kan_select`, the de-red tile type 0-33 |
| `dec_mask` | u64 `[D]` | the shard legal mask (kan-select: bits 0-33) |
| `dec_kan_select` | bool `[D]` | |
| `dec_weight` | f16 `[D]` | policy weight derived from the decision classes |
| `aux_opp_tenpai` u8 `[D,3]`, `aux_waits` u8 `[D,3,34]`, `aux_shanten` i8 `[D]`, `aux_outcome` u8 `[D]` | | with `aux=True`: opponents (relative 1,2,3) tenpai flag and wait types, own shanten (hand incl. melds), round-outcome class (0 own tsumo, 1 own ron, 2 deal-in, 3 opp tsumo, 4 opp ron, 5 exhaustive tenpai, 6 exhaustive noten, 7 abortive, 8 nagashi (own), 9 nagashi (other)) |
| `n_dropped_rounds` | i64 `[1]` | rounds cut off by dropout / cap |

Token kinds: `0 GAME_START, 1 ROUND_START, 2 DORA, 3 ROUND_END, 4 REVEAL, 5 URA, 6 GAME_END, 7 SELF_DRAW, 8 OPP_TURN,
9 OPP_DRAW, 10 OPP_CALL, 11 RIICHI_ACCEPTED, 12 ACT_DISCARD, 13 ACT_RIICHI, 14 ACT_CHI, 15 ACT_PON, 16 ACT_KAN,
17 ACT_KAN_SELECT, 18 ACT_AGARI, 19 ACT_RYUKYOKU, 20 ACT_PASS` (`X.KINDS`). ROUND_START: `actor` oya, `target` own seat
wind, `tile` first dora indicator. URA: `tile` + `meld` = up to 5 ura indicators. The omniscient view has no ACT tokens,
no SELF_DRAW and no decisions: every seat is an OPP_TURN / OPP_DRAW / OPP_CALL with visible draws.

`numeric` (f16, 28 features; all scores in view order, `/1e5`): `0-3` scores, `4-6` self minus each opponent, `7-10`
one-hot of own placement (ties: earlier seat), `11` honba/10, `12` kyotaku/10, `13` tiles left/70, `14` turn/18,
`15-18` ROUND_END deltas, `19` dora count in hand+melds, `20` red fives in hand+melds, `21-24` rank/3 of every seat
(view order; this is what the omniscient view has instead of 7-10). Which features a kind fills: ROUND_START
0-14,19-24; RIICHI_ACCEPTED 0-10,12-14,19-24; ROUND_END 0-12,15-18,21-24 (values after that outcome); GAME_END
0-10,21-24 (final scores incl. leftover riichi sticks to the top); every in-round token 13,14,19,20; GAME_START /
REVEAL / URA none. Player-view dora/aka features are zero in the omniscient view.

### Decisions where the spec was ambiguous or the data disagrees

1. **ACT tokens are emitted at decision time**, not when our own event row arrives (the row then patches
   `tsumogiri`, the aka-exact meld tiles, `hand`). A double ron needs this (the second winner's ACT_AGARI must sit
   right after the discard, before the first ROUND_END) and sanchahou has no hora rows at all. Without decisions
   (event-only input) the ACT tokens are synthesised from our own event rows instead.
2. **Sanchahou in the shards**: the three ron-capable seats' rows are labelled `pass` (45), not `ron` (43) - the log has
   no hora rows. Rule used: three seats with bit 43 in their mask on the discard right before an abort, or three
   executed ron actions (live). Our own pass in such a window is **rewritten** to ACT_AGARI / `dec_target` 43 (it must
   have been a ron). 15 + 9 rows in the two full test shards.
3. **Suucha riichi**: the 4th riichi declaration has *no* `reach_accepted` row in the shards (`reach, dahai, ryukyoku`);
   it is detected after the riichi discard when three riichi are already accepted. The spec's "after the 4th
   reach_accepted" form (RiichiEnv logs) is handled too.
4. **Call on a riichi discard**: the log order is `dahai, reach_accepted, chi/pon`. Our ACT_CHI/ACT_PON is inserted
   right after the OPP_TURN (before RIICHI_ACCEPTED), so the *discard-after-call decision position is RIICHI_ACCEPTED*
   (not ACT_CHI/ACT_PON as in the spec's decision table); its next token is still ACT_DISCARD.
5. `ACT_KAN_SELECT.tile` is the **de-aka type** (spec 3.5, = the policy target); the concrete tiles are in `meld`. For
   `OPP_CALL` the spec 2.1 layout is used (kakan: added tile, daiminkan: called tile, ankan: de-aka type).
6. Extra array `sub` for outcome kind / call type / chi type (the spec has no field for them); extra array `hands4`
   (omniscient hands; the spec's single `hand` cannot express four hands).
7. `numeric` has 28 features (spec "about 24"): per-seat ranks were added so the omniscient view carries final
   ranks; bakaze / kyoku are recovered from `round_idx = bakaze*4 + kyoku-1`.
8. REVEAL / URA tokens are flushed at `end_kyoku`, after *all* ROUND_END tokens (so a double ron is two consecutive
   ROUND_ENDs, then REVEAL a, [URA a], REVEAL b, [URA b]). A ron winner's revealed hand includes the winning tile.
   Tenpai reveals (exhaustive draw only) are in view order. A kyuushu declarer's hand (14 tiles incl. the draw) is revealed after ROUND_END(kyuushu), as `REVEAL` without the winner flag; the event stream does not carry that hand, it is derived from the tracked private state (so it appears only after the round-end token, never earlier, and is covered by the no-leak test). No REVEAL for nagashi mangan.
9. **Tenpai set at an exhaustive draw** comes from the public noten payments (deltas) and only falls back to the tracked
   hands when nothing was paid (all or nobody tenpai). The tracked hands (shanten 0) agree with the payments on
   31702 of 31704 draws in two shards; both exceptions are 1-seat differences.
10. `tsumogiri` is taken from the row, never recomputed (the flag differs from "tile == drawn tile" in 102 of 24619
    discards of the fixture). Live play without it assumes `tile == drawn tile`.
11. `AFTER_CALL` marks only the discard right after a chi/pon (no draw). A rinshan draw with an intervening `dora` row
    is not merged: OPP_DRAW, DORA, OPP_TURN.
12. All-last = `round_idx >= 7` (South 4 or later, hanchan assumption). Dora count feature = hand + melds.
13. Rank ties (placement, final ranks) are broken by absolute seat index (Tenhou rule), so the placement features are
    not rotation-invariant at exactly tied scores (the rotation test ignores those entries).
14. Red/plain five ordering in `meld`: the red five sorts *before* the plain five.
15. Nagashi mangan: every discard of the seat is a terminal/honor and none was called; at least one qualifier turns the
    exhaustive draw into ROUND_END(nagashi), `flags` bits 8-11 mark each qualifier (relative seats).
16. GAME_START carries the absolute starting seat in `actor` (player view); `GAME_END` has the leftover-stick-adjusted
    final scores (matches `g_final_scores` on every fixture game).

### Live play: `LiveTokenizer` (VecEnv adapter)

`X.LiveTokenizer(n_games, aux=False)` drives one player tokenizer per (game, seat) plus one omniscient tokenizer per
game from `VecEnv.poll(omniscient=True)` (the omniscient stream feeds all five tokenizers; `poll()` without
`omniscient=True` is rejected). Protocol, one cycle:

```python
p = env.poll(omniscient=True)
pos = live.observe(p)          # int32[n_decisions]: token index the policy reads its logits at
#   (g, s, ...) = p["game_idx"][i], p["seat"][i];  tok = live.tokens(g, s, max_len=2048)
#   logits position in `tok` = pos[i] - tok["pos_shift"][0]   (shift != 0 only after truncation)
actions = policy(...)
live.set_actions(actions)      # same int16 array as for env.step; held, NOT tokenized yet
env.step(actions)
```

What `observe` does, in this order: (1) slots with `new_game` are reset (tokenizers, held answers); (2) the
resolutions of the previous step arrive (`res_*`): the held answers of EXECUTED and ABORTED resolutions are pushed
(`push_action` -> ACT token right after the decision-position token, decision row recorded), PREEMPTED ones are
dropped (**no ACT token, no decision**, as in the shards); (3) the new omniscient event rows are pushed. Holding
is necessary because a response window is only resolved by the engine after all answers are in, and the action
insertion rule needs the ACT token *before* the next event-derived token. An ABORTED ron (three rons while
`sanchaho_is_draw`) is pushed as the ron the seat chose, which yields ACT_AGARI / target 43 / ROUND_END(sanchahou) --
the shard tokenization after the sanchahou relabel. A kan answer is two-staged by the engine: the kan-select row's
position is a *tentative* ACT_KAN (`tokens(g, s)` returns the sequence ending with it while that row is open); it
becomes real when the resolution of the pair arrives. Other seats' answers of that window stay held meanwhile.
`tokens(game, seat=None|0..3, drop_rounds, max_len, suit_perm, seed)`, `n_tokens`, `ended`, `final_scores` as for the
streaming `Tokenizer`.

Parity: `tests/py/test_live.py` plays VecEnv games (random and call-greedy policies, auto-reset slots, `reset_game`),
records the finished logs, and compares live tokens (4 seats + omniscient) and the positions the policy was given with
`tokenize_game(encode_events(log), shard-style decision rows)`; constructed windows (chi preempted by pon, pon
preempted by ron, double ron, daiminkan vs chi, sanchahou aborted and allowed) are checked structurally as well.
Classification precedence for a ryukyoku after a discard: three chosen rons (live) > 4th riichi declaration > suufon
renda > suukaikan > the shard inference "three legal rons + an abort = sanchahou" > exhaustive. The inference is
skipped for the last live discard when payments flow or all four seats are tenpai (three legal rons all passed =
exhaustive draw). Only when the final class is sanchahou is our `pass` rewritten to ACT_AGARI. Remaining ambiguity
(inherent to the data): an abort on a non-last discard that three seats could have ronned and that has no other
public reason is read as sanchahou.

### Tests, build

```
maturin develop --release            # build the module
cargo test --release && cargo clippy --release
pytest tests/py                      # codec / events / mask oracle / tokenizer (full-shard tests need the main checkout's data/shards)
python tests/py/make_golden.py       # regenerate tests/fixtures/golden_games.npz from the full shards
```

`tests/py/test_tokenizer.py` covers: Rust == Python reference on the 50-game fixture (all views), every shard decision
row -> exactly one position / matching next token / unchanged mask (fixture + 2 full shards), golden sequences
(riichi, chi, pon, ankan/kakan/daiminkan + rinshan, double ron, chankan single / double, riichi-discard response
window with pass and ron, kyuushu (+ declarer REVEAL), suufon, suucha, sanchahou, suukaikan, nagashi incl. a synthetic two-qualifier
round, West extension, GAME_END), streaming == batch (rows and mjai dicts, prefix stability), no-leak (randomised
hidden tiles), seat rotation, suit swap (all 6 permutations, all token fields, dora/mask exhaustive), truncation
framing and cap, ryukyoku classification over 3 full shards with deltas cross-check, RiichiEnv random games through
`push_mjai` (ryukyoku reasons), throughput.
The Python tests import `riichienv` (the fork, branch `roboichi/base`, built with `maturin build` from
`third_party/RiichiEnv`) for `WallLayout`, `round_wall` and the single-env reference.
