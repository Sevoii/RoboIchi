# Round format plan (2026-12-09, branch `wp/rounds`)

This plan replaces whole-game sequences with one sequence per round and replaces the flat 46-action policy with heads
per decision type. It was worked out with the user on 2026-12-09 after `base_dense_1ep` finished. The old game format
stays available unchanged, so existing checkpoints keep working in the arena.

## 1. Why

- The trained model barely uses earlier rounds, and opponent reading across rounds never mattered. The user does not
  want to keep it.
- **Gains:**
  - shorter sequences: mean 66.7 tokens per round, max 118 (§6);
  - far more sequences per batch and less padding;
  - all 4 seats of every round as samples;
  - cheap round-sized contexts for self-play;
  - per-round rewards line up with per-round sequences.
- **Training cost:** the same tokens are processed per pass. The saving is in attention, which is quadratic in
  sequence length, and in memory per sequence.

## 2. Token stream per round

```
ROUND_START  SEAT(self) SEAT(right) SEAT(across) SEAT(left)  DORA  <gameplay tokens>
```

**Removed:** `GAME_START`, `GAME_END`, `ROUND_END`, `REVEAL`, `URA`. Nothing can be decided after the round ends.
Round outcomes stay available as labels (the outcome auxiliary head, critic targets) but are not tokens.

**Append-only.** No token is ever edited after it is emitted, so live play and self-play can use a KV cache:
- seat tokens are written once;
- score changes arrive on new tokens (§2.3);
- the hand vector on a token is the hand *after* that token;
- the opponent draw+discard merge holds the draw until the discard, and we never decide in between.

### 2.1 `ROUND_START`

| Field | Encoding |
|---|---|
| round wind, round number (`round_idx`: E1..W4) | categorical |
| honba | categorical 0–8 (8 = 8+) |
| riichi sticks on the table | categorical 0–8 (8 = 8+) |
| game-end condition | categorical: not last / all-last / West extension (ends when anyone reaches 30,000) / final extension round |
| dealer leading in all-last | flag (a leading dealer can end the game by winning) |
| game constants | hanchan vs tonpuusen, red fives on (all Houou training data is hanchan with red fives) |

- **Not on this token:** no hand vector, and no per-seat facts (those are on `SEAT`).
- **Bust rule:** a game constant. Below 0 ends the game.

### 2.2 `SEAT` (4 tokens, fixed order: self, right, across, left)

| Field | Encoding |
|---|---|
| `actor` | relative seat 0–3 |
| seat wind | categorical |
| dealer | flag |
| first dealer | flag (East in the first round; breaks score ties in rank) |
| score | numeric, absolute points |
| gap to us | numeric, signed (0 on our own token) |
| rank | categorical 1–4, ties broken by first-dealer seat order |
| we-pass-them ×3 | ladder categorical: ron off them / ron off another player / tsumo (unused on our own token) |
| they-pass-us ×3 | ladder categorical: same three cases with roles swapped |

- **Why separate tokens:** each opponent gets a fixed slot in the sequence. Their later events carry `actor = seat`, so
  attention can look up that seat's score, rank and dealer status.
- **No hand vector** on seat tokens.

**What-it-takes ladder.** Each case is the smallest hand that changes the order between us and that player, computed
exactly from the point table for the winner's dealer status, plus honba (+300 per ron; +100 per payer on tsumo) and the
riichi sticks on the table (all go to the winner).

| Case | We gain | They lose | We pass them when |
|---|---|---|---|
| ron off them | V + 300h + 1000k | V + 300h | the gap closes, including the tie-break |
| ron off a third player | V + 300h + 1000k | nothing | same |
| tsumo | full tsumo payment + honba + sticks | their share (the dealer pays double) | same |

- **Passing** means our score after the win is higher than theirs, or equal with us earlier in first-dealer order.
- **Ladder classes:**
  - 0 = already ahead (no win needed)
  - 1 = 1 han 30 fu
  - 2 = 2 han 30 fu
  - 3 = 3 han 30 fu
  - 4 = 4 han 30 fu
  - 5 = mangan
  - 6 = haneman
  - 7 = baiman
  - 8 = sanbaiman
  - 9 = yakuman
  - 10 = impossible
- **Point table** (Tenhou, no kiriage mangan): base = fu · 2^(han+2), capped at 2000 for mangan; haneman 3000, baiman
  4000, sanbaiman 6000, yakuman 8000.
  - Non-dealer ron = 4·base; dealer ron = 6·base.
  - Tsumo payments: non-dealer winner gets 2·base from the dealer and base from each other player; a dealer winner gets
    2·base from each.
  - Every payment rounds up to the next 100.

### 2.3 Gameplay tokens

These are unchanged from `tokenizer_plan.md` §3.2–3.5:
- `SELF_DRAW`;
- `OPP_TURN` (merged opponent draw+discard, kept), with the `OPP_DRAW` fallback;
- `OPP_CALL`, `RIICHI_ACCEPTED`, `DORA`;
- our action tokens.

Changes:
- **The first dora indicator** is a normal `DORA` token right after the seat tokens, the same kind as kan doras.
- **After `RIICHI_ACCEPTED`**, 4 refreshed `SEAT` tokens follow (flag `UPDATE`), carrying the new scores, ranks,
  gaps and ladders. The stick count is on the `RIICHI_ACCEPTED` token. This keeps the stream append-only. It costs up
  to 4 tokens per riichi, so the cap scan (§6) must include it.
- **Our discard token** already carries the exact tile (red fives are tile ids 34–36) and the tsumogiri flag.
- **Our chi/pon tokens** already carry the exact tiles used (`meld`), so whether a red 5 went into the call is already
  there.

### 2.4 Per-token fields

- **Hand vector (37):** on every token except `ROUND_START` and `SEAT`. The starting hand first appears on the round's
  first `DORA` token. Our first decision always comes later.
- **Numeric per token:** tiles left, our turn number, dora count in hand, red-five count in hand.
- **Removed from the per-token numerics:** scores, gaps, placement, honba, sticks and deltas. They now live on the
  tokens that own them.
- **New `cat` field:** small per-kind categoricals (round-start and seat fields), each slot with its own embedding
  table.
- **`reveal` field:** removed (no `REVEAL` tokens).

## 3. Heads (one shared trunk)

| Head | Used at | Options (masked to the legal ones) |
|---|---|---|
| `turn_action` | after our draw | discard / riichi / tsumo / kan / kyuushu |
| `discard` | after a draw (when the action is discard), after declaring riichi, after a call | 34 tile types (kuikae masked) |
| `discard_copy` | only when the chosen type has two distinguishable copies | `red` (red vs normal, when both are in hand); `tsumogiri` (drawn tile vs an identical copy from hand) |
| `response` | an opponent's discard, or a chankan chance | pass / chi-low / chi-mid / chi-high / pon / daiminkan / ron |
| `call_red` | only when a chi/pon could use a red or a normal 5 | use red / don't |
| `kan_select` | when more than one kan is possible | 34 tile types |
| Q heads | one per policy head | value per option (RL; weight 0 in pretraining) |
| auxiliary | as now | tenpai, waits, shanten, outcome, next-token (kind / actor / tile) |

- **Mapping from Mortal-46:**
  - discards 0–36 become a type plus a red bit;
  - 37 riichi, 42 kan and 43 agari map into `turn_action` on our own turn;
  - 38–40 chi, 41 pon, 42 daiminkan, 43 ron and 45 pass map into `response`;
  - 44 is kyuushu.
- **Riichi** stays two steps: riichi in `turn_action`, then `discard` at the next position.
- **Copy choices:** the labels come from the shards. A discard has the exact tile and the tsumogiri bit; 37.7% of 8.9M
  discards are tsumogiri. A call has the exact tiles used; a red 5 appears in 11.5% of chi and 2.2% of pon. Play does
  not act on these heads yet, because the simulator picks the copy. Converting the heads back to an environment action
  lives in one shared Python module, used by the dataset and the arena agent.
- **Forced decisions** (one legal option) keep weight 0. This covers every automatic tsumogiri after riichi.
- **The value estimate** comes from a separate omniscient critic, built later (§7).

## 4. Loss and metrics

- **Normalization:** each head's loss is the mean over its own decisions (decision weights applied: forced 0, all-last
  2×, curated-hard 2×, Mortal-hard 2×, max across classes). The total is a weighted sum of head means.
- **Starting weights:**
  - `turn_action`, `discard`, `response`: 1
  - `kan_select`: 0.5
  - `discard_copy`, `call_red`: 0.2
  - auxiliary heads: as in `configs/base.toml`
- **Headline metrics:**
  - per-head accuracy;
  - joint NLL of the full action (the sum of the factored head log-likelihoods), comparable to `base_dense_1ep`;
  - riichi, call and pass rates.
- **All-last:** stays 2× in the loss. No duplicate sampling.

## 5. Data

- **Samples:**
  - one sample per (round, seat), all 4 seats;
  - shuffle at the round level, so rounds of one game spread across batches;
  - validation split by game (the existing index split);
  - drop history dropout (no history).
- **Augmentation (18 variants):**
  - suit permutation (6, exact, existing);
  - dragon rotation white→green→red (3, cyclic only, exact because the dragon dora order is the same cycle).
  - Not used: number reversal (it breaks the dora indicator); non-cyclic dragon swaps.
- **Filter:** drop rounds won with ryuuiisou (detected from the winning hand: all tiles 2/3/4/6/8 sou or green dragon).
  No permutation preserves it.
- **Shards:** no rebuild needed. Rounds are cut from the existing per-game event streams.

## 6. Sequence cap

A scan of the current tokenizer on 1,000 games × 4 seats (42,504 rounds), after removing the end tokens:

| Mean | Median | p90 | p99 | p99.9 | Max |
|---|---|---|---|---|---|
| 66.7 | 66 | 96 | 104 | 109 | 118 |

The new format adds 6 (`ROUND_START`, 4 × `SEAT`, `DORA`) plus 4 per riichi. **Cap: 128.** Re-scan with the new
tokenizer; anything over is reported and dropped, never truncated.

## 7. Later (not in this implementation)

- **GRP:** the per-round reward predictor (90/45/0/−135 placement points).
- **Omniscient critic:**
  - the same round format with everything visible and absolute seats;
  - a value per seat;
  - training only, never at play time, so pool opponents never need it.
- **Self-play:** the simulator emits one round per sequence, and the model's cache resets each round.

## 8. Experiments once implemented (proxy model)

1. From scratch: the baseline.
2. Warm start: transformer layers copied from `base_dense_1ep`, new embeddings and heads. The user leans toward a fresh
   model.
3. No next-token head (its weight set to 0). The user is not convinced it helps.
4. Optional: keep the scores in the per-token numerics as well.

Compare per-head accuracy and joint NLL on the same validation set.

## 9. Implementation map

- **`riichienv_ext/src/tokenizer.rs`:**
  - a `format` option on `Config` (`Game` = current, `Round` = this plan);
  - the round format emits the whole game as rounds, plus `round_offsets`, a round index per decision, and a ryuuiisou
    flag per round;
  - the ladder calculator, as a pure, unit-tested function;
  - new `SEAT` kind and `UPDATE` flag;
  - the `cat` field.
- **`riichienv_ext/src/tokseq.rs`, `pybind.rs`:** `format=` and `dragon_rot=` arguments, and the output arrays.
- **`riichienv_ext/tests/py/ref_tokenizer.py`, `test_tokenizer.py`:** the Python reference and parity tests for the
  round format.
- **`roboichi/data/pretrain.py`:** round samples (slice per round, remap decision indices), round-level shuffle, the
  ryuuiisou filter, the cap.
- **`roboichi/model/`:** the embedding of `cat`; the new heads; loss and metrics; config.
- **`roboichi/train/pretrain.py`:** the new metrics.
- **`roboichi/arena/model_agent.py`:** round contexts and head→action conversion, so a round-format model can play.
- **Constraint:** clean room. Never open `libriichi/` or `mortal/`.

## 10. As built (tokenizer side, 2026-12-09)

Implemented in `riichienv_ext` (Rust + Python reference + parity tests). The game format is unchanged: its output
has the same keys and values as before (no `cat` / `round_offsets` / ... keys), and the old tests pass untouched.

### 10.1 API

- `tokenize_game(game, seat=s, format="round", dragon_rot=None|0|1|2|"random", suit_perm=..., aux=..., tonpuusen=False)`.
  Also `Tokenizer(seat=s, format="round", tonpuusen=False)` (streaming) and `LiveTokenizer(n_games, aux, rule_flags,
  format="round")` (player views only; its omniscient view stays game format). `tokens(..., dragon_rot=...)` on both.
- Errors (`ValueError`): `omniscient=True` with `format="round"` (TODO: critic view, absolute seats, later work);
  `drop_rounds > 0` or `history_dropout > 0` in round format (`tokenize_game`; also `drop_rounds > 0` in
  `Tokenizer.tokens` / `LiveTokenizer.tokens`); `max_len` is ignored (cut rounds in the dataset).
- Helpers exposed: `rot_tile(t, r)`, `rot_mask(m, r)`, `ladder_class(scores, dealer, first_dealer, honba, kyotaku,
  winner, victim, case)` (case 0 ron off victim, 1 ron off a third player, 2 tsumo; absolute seats), constants
  `CAT_SIZE` (10), `FLAG_UPDATE` (8192), `KINDS["SEAT"]` (21).

### 10.2 Output arrays (round format; everything else as in the game format)

Whole game in one call; token order per round `ROUND_START, SEAT x4, DORA, gameplay...`. No `GAME_START`, `GAME_END`,
`ROUND_END`, `REVEAL`, `URA` (so `reveal` is all zero). Extra arrays:

| key | dtype / shape | meaning |
|---|---|---|
| `cat` | u8 `[L, 10]` | per-kind categoricals, 255 = unused (below) |
| `round_offsets` | u32 `[R+1]` | token start of every round, last entry = L |
| `dec_round` | u32 `[D]` | round index of every decision |
| `ryuuiisou` | bool `[R]` | the round was won (by anyone) with an all-green winning hand |

`dec_pos` stays a position in the whole-game arrays; the round-local position is `dec_pos - round_offsets[dec_round]`.
Round outcome labels (`aux_outcome`, with `aux=True`) are as in the game format. A decision keyed on a
`RIICHI_ACCEPTED` (our call on a riichi discard) reads at the last of the 4 refreshed `SEAT` tokens.

### 10.3 Token ids, flags, numerics

- Kind `SEAT = 21` (appended; old ids unchanged, `COUNT = 22`, the model's kind vocabulary of 24 still fits).
- Flag `UPDATE = 1 << 13` on the 4 `SEAT` tokens that follow a `RIICHI_ACCEPTED` (header `SEAT` tokens have it clear).
- `SEAT.actor` = view-relative seat 0..3 (self, right, across, left); every other field of header tokens
  (`tile`, `target`, `sub`, `meld`) is 255. `ROUND_START` has no `actor`/`tile`: the dora indicator is the next
  `DORA` token. `round_idx` (E1..W4 as before) is set on every token.
- Numerics (NUM_F stays 28): new `nf::SEAT_SCORE = 25` (that seat's absolute score / 1e5) and `nf::SEAT_GAP = 26`
  ((that seat's score - ours) / 1e5, i.e. signed the other way round from the game format's gaps; 0 on our own
  `SEAT`). Both only on `SEAT` tokens. `ROUND_START` numerics are all zero. Gameplay tokens (including
  `RIICHI_ACCEPTED`) only carry tiles left (13), turn (14), dora count (19), aka count (20).
- Hand vector: zero on `ROUND_START` and `SEAT`; on every other token it is the hand after that token, so the first
  `DORA` carries the starting hand. This includes a `RIICHI_ACCEPTED` that follows our own chi / pon of that riichi
  discard (post-call hand, see 11.6).
- `dec_class` `ALL_LAST` follows `tonpuusen` (E4+ for tonpuusen, S4+ for hanchan).

### 10.4 `cat` slots

| kind | slot: meaning |
|---|---|
| `ROUND_START` | 0 honba (0-8, 8 = 8+); 1 kyotaku on the table (0-8); 2 game-end condition (0 not last, 1 all-last, 2 extension round W1-W3, 3 final extension round W4); 3 dealer-leading flag (all-last and the dealer is ranked first); 4 game type (0 hanchan, 1 tonpuusen); 5 red fives on (always 1); 6-9 unused |
| `SEAT` | 0 seat wind relative to the dealer (0 E, 1 S, 2 W, 3 N); 1 dealer flag; 2 first-dealer flag; 3 rank (0-3 = 1st-4th, ties by first-dealer seat order); 4-6 we-pass-them ladder (ron off them, ron off a third player, tsumo; classes 0-10); 7-9 they-pass-us ladder (they ron off us, ron off a third player, tsumo). Slots 4-9 are 255 on our own `SEAT` |
| `RIICHI_ACCEPTED` | 0 kyotaku on the table after the stick (0-8); the rest 255 |
| all other kinds | all 255 |

Ladder class 0 means the passer is already ahead (for "they-pass-us": they are already ahead of us); see §2.2 for the
rest. The ladder uses the round's dealer, honba and the riichi sticks currently on the table (including every stick
accepted so far this round), the first dealer for ties.

### 10.5 Assumptions

- **Game-end condition.** Hanchan: S4 = all-last (1), W1-W3 = 2, W4 and anything later = 3. The shards do not say
  whether a game is tonpuusen, so that is the caller's `tonpuusen=` option (default false = hanchan; with it,
  E4 = all-last, S1-S3 = 2, S4+ = 3). All Houou training data is hanchan.
- **First dealer** is derived from each round's dealer and number (`oya - (kyoku - 1) mod 4`), i.e. the East seat of the
  first round; this is what breaks score ties everywhere (ranks, ladder).
- **Dealer-leading flag** is set only in the all-last round (condition 1).
- **Bust rule** is not encoded (constant).
- **ryuuiisou** is detected from tiles only: every tile of the winning hand (concealed + melds + the winning tile) is
  2s/3s/4s/6s/8s or the green dragon. Any win of the round counts (double ron). It is computed on the original tiles,
  so dragon rotation does not change it (filter on it before augmenting).
- **Dragon rotation** `dragon_rot = r` maps white -> green -> red `r` times everywhere tiles appear (`tile`, `tile2`,
  `meld`, `hand`, `reveal`, dora indicators, decision targets, legal / wait mask bits 31-33). It commutes with the
  suit permutation and with `dora_of`.

### 10.6 Length scan

1,260 games x 4 seats = 53,908 rounds-by-seat (random games from 14 of the 467 train shards): mean 74.6 tokens per
round, p50 74, p90 105, p99 112, p99.9 117, max 123; **0 rounds exceed the cap of 128**, 6 exceed 120, 530 exceed 112.
No sampled round was won with ryuuiisou (13,477 rounds).

### 10.7 Tests

`riichienv_ext/tests/py/test_tokenizer.py` (round format section): Rust == Python reference on the 50 fixture games x
4 seats, the golden games and the shard sample; gameplay tokens identical to the game format once the header and
refresh tokens are dropped (hand, flags, decisions, outcome labels); structure / offsets; hand vectors; `cat` and
`SEAT` numerics against the shard rows; `SEAT` refresh after every riichi; streaming == batch; ladder (Rust vs an
independent Python version on 30,000 random tables, plus hand-computed cases in `src/ladder.rs`); ryuuiisou
(synthetic games incl. a pon); dragon rotation (exhaustive tile / mask maps, whole-game equality with a rotated
input, composition with suit swaps, both formats).

## 11. As built: Python side (2026-12-10)

Select the new path with config: `model.format = "round"` and `data.format = "round"` (must match; stored in the saved
config / `config.json`, a missing key means `"game"`). The game format is untouched: same parameters, same stream
(checks for `block_games` / `dragon_rot` are ignored for it), `base_dense_1ep` loads as before. The arena agent
rejects round-format checkpoints for now (see 11.7).

### 11.1 Files

| file | what |
|---|---|
| `roboichi/model/actions.py` | the one shared module: legality per head, targets from decision rows, head outputs -> Mortal-46 / environment action |
| `roboichi/data/pretrain.py` | `PretrainDataset(format="round", block_games=, dragon_rot=)`, block shuffle, `POS` cursor, drop counters |
| `roboichi/model/{config,embed,heads,model,loss}.py` | `format`, `cat` embedding, round heads, masked logits, per-head loss, joint NLL, rates |
| `roboichi/train/pretrain.py` | config keys, eval, best selection on joint NLL, `init_from`, stream-identity guard |
| `configs/round_proxy.toml`, `configs/round_base.toml` | copies of proxy / base with the round keys |
| `tests/round/` | actions, dataset, model / loss / trainer (CPU smoke, resume, warm start) |

### 11.2 Config keys

- `model.format = "round"`.
- `data.format = "round"`, `data.seat` (`"all"` = every (round, seat); default of the round configs), `data.max_len = 128`
  (rounds longer than this are dropped and counted, never truncated), `data.block_games = 64`, `data.dragon_rot = "random"`
  (`0|1|2|null`; train only), `data.suit_perm`, `data.tokens_per_batch`, `data.bucket_size`, `data.pad_to_multiple = 16`
  (64 would pad a 75-token round to 128). `history_dropout` is ignored.
- `loss.w_turn_action = 1`, `w_discard = 1`, `w_response = 1`, `w_kan_select = 0.5`, `w_discard_copy = 0.2`,
  `w_call_red = 0.2`; aux weights as in `base.toml`; `w_next_kind / actor / tile = 0` switches the next-token head off
  (the trainer then does not even compute it); `w_q > 0` raises `NotImplementedError` (no Q targets yet).
- `train.init_from = "<checkpoint>"` (run dir, export dir, checkpoint dir or `model.safetensors`): copies only the trunk
  (`backbone.prelude / core / coda / norm / loop_embed`) through `load_state_dict`; embeddings (incl. `cat_table`) and
  heads stay fresh; shape mismatches raise. Ignored on `--resume`.
- `data.format`, `block_games`, `dragon_rot` are part of the data-stream identity (resume guard); checkpoints written before
  them count as `game / 64 / "random"`.

### 11.3 Samples and the resumable block shuffle

- One sample per (round, seat): the whole-game tokenization (`format="round"`, per (game, seat) seed -> suit permutation
  and dragon rotation) is cut with `round_offsets`; `dec_pos` becomes round-local; arrays `dec_round`, `round_offsets`,
  `ryuuiisou` are consumed. Dropped (counted in `PretrainDataset.drop_stats()`, logged as `data/rounds_*`): ryuuiisou
  rounds (flag computed before augmentation), rounds longer than `max_len`, rounds without a decision.
- Block shuffle: the shard's game order is the existing per-(seed, epoch, shard) permutation; block `b` = games
  `[b*K, (b+1)*K)` of it, its samples (all seats, all rounds) are permuted with an RNG seeded from
  `(seed, epoch, shard, block)`. A cursor offset is `(block ordinal << 20) | index in the block`; the block ordinal counts
  `ceil(games / K)` blocks per shard along the worker's shard list, so `iter_from` skips whole blocks by arithmetic and
  regenerates only the block it lands in. Every sample carries the offset that follows it (`_pos`; the last sample of a
  block points at the start of the next one) and `_BucketedBatches` uses it instead of `offset += len(window)`. The
  cursor / placeholder / replay fallback chain of the trainer is unchanged; the batch stream after a resume is
  bit-identical (tests: `iter_from`, placeholders, cursors with 0 / 2 / 3 workers, and a trainer resume with workers).
- Validation: split by game as before; fixed order (no shuffle), no augmentation, seats from `data.seat`.

### 11.4 Heads, targets and legality (`roboichi/model/actions.py`)

Mortal-46 (verified against the data): 0-33 discard type, 34-36 red 5m/5p/5s, 37 riichi, 38/39/40 chi low/mid/high (low =
the called tile is the lowest; the consumed tiles are `+1,+2`, `-1,+1`, `-2,-1`), 41 pon, 42 kan / daiminkan, 43 agari,
44 kyuushu, 45 pass. A non-`kan_select` row is a response iff mask bit 45 is set, else a turn row; the called tile is
not part of the ACT_CHI / ACT_PON `meld` (it is `tile`).

| head | applies to | options / label |
|---|---|---|
| `turn_action` | turn rows whose mask offers something besides discards | discard, riichi, tsumo, kan, kyuushu (5 legal bits) |
| `discard` | turn rows whose label is a discard (also after riichi / after a call) | 34 types; a red-5 mask bit counts for its type |
| `discard_copy` | same rows | 4 bit logits: red 5m, 5p, 5s, tsumogiri. `red_k` applies when the discard is the 5 of suit k, the type is legal and the hand holds both a red and a normal copy; label = red discarded. `tsumogiri` applies when the discarded exact tile is the drawn tile (SELF_DRAW, or the one before ACT_RIICHI) and a second identical (type and redness) copy is in the hand; label = ACT_DISCARD tsumogiri flag |
| `response` | rows with bit 45 | pass, chi low, chi mid, chi high, pon, daiminkan, ron (7 legal bits) |
| `call_red` | response rows labelled chi / pon when the call could be made with or without a red 5 from the hand (chi: the needed 5 has a red and a normal copy; pon: two normals and a red+normal combination exist) | 4 logits, one per call variant; the labelled variant's logit is trained; label = the meld holds a red 5 |
| `kan_select` | rows with `dec_kan_select` | 34 types (unchanged) |

- Hand at a decision = hand of the last token before the position that is not `SEAT` / `RIICHI_ACCEPTED` (`hand_source`).
- Weights: `dec_hw[:, head]` = the flat `dec_weight` (all-last / curated-hard / Mortal-hard 2x, forced 0, max across
  classes) where the head applies and has at least 2 legal options (discard: 2 legal types), else 0. A flat-forced decision
  is forced in every head. `discard_copy` / `call_red` apply wherever a bit applies.
- Head output -> action (arena side): `turn_flat`, `response_flat`, `discard_flat`, `choose_discard` (greedy discard + red /
  tsumogiri preference from the copy logits, only effective where the copy exists), `head_legal`, `copy_red_legal`,
  `tsumogiri_legal`, `call_red_legal`.
- Deviations from the plan text: `discard_copy` has one red logit per suit (4 logits, not 2) and `call_red` one logit per
  call variant (4 logits), so the logit does not have to guess which 5 / which chi is meant.

### 11.5 Model, loss and metrics

- `cat` embedding: one table with a row range per (kind group, slot) (`CAT_GROUPS` in `embed.py`: ROUND_START 6 slots,
  SEAT 10 slots, RIICHI_ACCEPTED 1 slot); 255 / out-of-range values contribute nothing; the `SEAT` kind and the `UPDATE` flag
  (bit 13, already inside the 16 flag bits) need no new tables. `reveal` stays (all zero in the round format).
- Heads on the shared trunk (round mode only; the game model keeps `policy` / `q`): `turn_action 5`, `discard 34`,
  `discard_copy 4`, `response 7`, `call_red 4`, `kan_select 34`, one Q head per policy head (`heads.q.<name>`, unused
  with `w_q = 0`), aux heads unchanged. Logits are masked with the legal sets; a row where a head does not apply is left
  untouched and ignored by the loss.
- Loss: `total = sum_h w_h * mean_h + aux`, `mean_h` = weighted mean over the head's own decisions (window denominators for
  gradient accumulation, like the game format). `loss/policy` = the head part of the total, `loss/<head>`, `loss/acc_<head>`,
  `loss/joint_nll`, `loss/joint_nll_full`.
- Joint NLL (`joint_nll`) = per decision the sum of the factored NLLs `turn_action + discard + red bit + response +
  kan_select` under the flat weights, i.e. what the old 46-way policy NLL measures (the flat action already separates red
  discards, not tsumogiri or call reds). `joint_nll_full` adds the tsumogiri bit and `call_red`.
- Eval (`val/...`): `joint_nll` (also written as `policy_nll`, which the best-checkpoint selection reads), `joint_nll_full`,
  per head `<head>_nll`, `<head>_acc`, `<head>_n` (decisions with weight > 0), `riichi / call / pass _rate_pred / _rate_human /
  _n` (over decisions that offer the choice; call = chi / pon / daiminkan, pass over responses with >= 2 options), aux terms,
  MoE statistics as before.

### 11.6 Tokenizer notes found while building this

- On `RIICHI_ACCEPTED` the hand used to be stale: when the riichi discard was called (chi / pon) by us, the stream is
  `... ACT_CHI, RIICHI_ACCEPTED, SEAT x4, ACT_DISCARD`; the `RIICHI_ACCEPTED` event row arrives before the call row, so
  the token had the pre-call hand (13 tiles instead of 11). **Fixed (round format only):** when the call row arrives the
  `RIICHI_ACCEPTED` token(s) after the pending `ACT_CHI` / `ACT_PON` get the post-call hand, so every token's hand is
  the hand after all events up to and including it. The game format keeps the old (pre-call) hand on that token because
  changing it would change the game format's bytes. `roboichi/model/actions.py` is unaffected: `hand_source` skips
  `SEAT` / `RIICHI_ACCEPTED` and reads the `ACT_CHI` / `ACT_PON` hand, which is the same post-call hand (and it still
  has to skip `RIICHI_ACCEPTED` for the game format).
- The `ALL_LAST` decision class now follows `tonpuusen` (E4 and later) like the `ROUND_START` end-condition category
  (was hanchan-only, S4 and later); Rust and the Python reference.
- Streaming `Tokenizer.tokens()` and `LiveTokenizer.tokens()` raise `ValueError` for `drop_rounds > 0` in round format
  (they have no `history_dropout` argument); `max_len` is ignored in round format on every entry point.
- `dec_pos` is `uint16` and `n_dropped_rounds` / `pos_shift` are still emitted in round mode (zeros); the dataset ignores them.

### 11.7 What the arena agent will need

- Round contexts: reset the token stream at every round (`ROUND_START`, 4 x `SEAT`, `DORA`, ...), keep a KV cache inside a
  round only; `LiveTokenizer(format="round")` gives the player-view tokens.
- Run the round model, take head outputs at the decision position, and convert with `roboichi.model.actions`: build the head
  legal sets with `head_legal` from the environment's Mortal-46 mask, pick `turn_action` (when applicable) -> `discard` ->
  `choose_discard` for the exact tile, `response`, `kan_select`; `call_red` / tsumogiri are preferences the simulator may
  ignore for now. `load_model` raises `NotImplementedError` for `format="round"` checkpoints until this exists.

### 11.8 CPU smoke (2026-12-10, `configs/round_proxy.toml`, proxy preset, dense core, shard sample, 2 workers)

4 steps of 8,192 tokens, eval every 2, then `--resume --allow-config-change` to step 6 ("resume: loader cursors, 12 batches
skipped without reading them"): joint NLL 1.893 -> 1.673 (train), val joint NLL 1.704 (step 2), 1.619 (step 4), 1.610
(step 6); val head accuracies at step 4 turn_action / discard / response / discard_copy / call_red = 0.664 / 0.302 / 0.769 /
0.929 / 0.5 (untrained model: it predicts pass for every response). 1,179 rounds kept, 5 without a decision, none too long.
Test suite: 376 passed, 19 skipped (the skips are pre-existing and need data / tools that are absent).

### 11.9 GPU smoke (2026-12-10, e536c98, `configs/round_proxy.toml`, compiled, RTX 3060, 400 steps)

Compile took about 4 min at low GPU use, after which the GPU sat at about 97%. Throughput was 120-160k padded tokens/s at
32,768 tokens per step, about 0.3 s per step. The step-200 and step-400 checkpoints and best exports were written to
`runs/round_smoke_gpu`.

| step | val joint NLL | turn_action | discard | response | discard_copy | call_red |
|---|---|---|---|---|---|---|
| 200 | 1.147 | 0.732 | 0.536 | 0.860 | 0.862 | - |
| 400 | 0.955 | 0.768 | 0.610 | 0.878 | 0.861 | 0.943 |

The turn_action through call_red columns are val accuracies. At step 400 the predicted rates versus the human rates were:
riichi 0.41 / 0.37, call 0.11 / 0.18, pass 0.85 / 0.78. `kan_select` had 0 weighted decisions in val: a choice between
two or more kans is rare, and a single-kan decision is forced.

## 12. Experiments (2026-12-10)

All runs use `configs/round_proxy.toml` (proxy width, dense looped core, 3,051 steps × 32,768 tokens = 100M tokens, LR 4e-3)
unless noted. The values are val joint NLL; for the definition see §11.5. Run directories are under `~/RoboIchi/runs/`.

| run | change | val joint NLL | turn_action / discard / response acc | riichi pred / human | call pred / human |
|---|---|---|---|---|---|
| `round_proxy_scratch` | none (all 4 seats per round) | **0.6000** | 0.837 / 0.729 / 0.916 | 0.374 / 0.372 | 0.148 / 0.178 |
| `round_proxy_nonext` | next-token head off (`w_next_* = 0`) | 0.6174 | 0.837 / 0.724 / 0.911 | 0.383 / 0.372 | 0.145 / 0.178 |

- **The next-token head helps.** Without it, val NLL is 0.017 worse at the end, and the gap holds along the whole
  curve (step 305: 1.094 vs 1.112; step 1,525: 0.711 vs 0.732). Keep it.
- **Gap to the game format.** The game-format dense proxy at the same 100M tokens reached val policy NLL 0.5432
  (`docs/plans/tuning_results.md` §10.4), 0.057 below `round_proxy_scratch`. The validation sets differ (game: one
  random seat over 16 fixed batches; round: all 4 seats), so the comparison is approximate, but the gap is too large to be
  noise.
  - **Leading suspect: data coverage.** With all 4 seats per round, 100M tokens cover about 33k games. The game format
    with one random seat covers about 146k games. The 4 views of a round share every public event, so they are largely
    redundant. Control run queued: `round_proxy_seat1` (`data.seat = random`, one seat per game).
  - **Other candidates:** the cross-round context that the game format has and the round format drops (scores
    history, opponents' earlier play); the factored heads versus one flat softmax.
- **Crashes.** `round_proxy_nonext` crashed twice with `Aborted (core dumped)` (rc 134), the known CUDA fault, and
  resumed both times. The supervisor's first `.log` write fails before the run directory exists; this is harmless.

### 12.1 Warm start vs scratch at base size (2026-12-10)

`configs/round_base.toml` (base width, dense looped core, 65,536 tokens/step, LR as base), 3,000 steps (197M tokens), eval
every 500. The warm run copies the 38 trunk tensors of `base_dense_1ep/ckpt_00043150_00043150` (prelude, core, coda, final
norm); its embeddings and heads start fresh.

| step | warm (raw / EMA) | scratch (raw / EMA) |
|---|---|---|
| 500 | 1.032 / 1.562 | 0.811 / - |
| 1,000 | 0.879 / 1.246 | 0.687 / - |
| 2,000 | 0.725 / 0.930 | 0.588 / - |
| 3,000 | 0.673 / 0.747 | **0.549 / 0.560** |

- **The warm start hurts, at every eval.** At step 3,000 it is 0.124 behind (raw), and the gap only narrows from 0.22 to
  0.12 over the run. A plausible reason is that the copied trunk expects the old embedding statistics, while the fresh
  embeddings and heads, trained at full LR, first push the trunk away from what it had learned. Final accuracies, warm vs
  scratch: turn_action 0.820 vs 0.858, discard 0.705 vs 0.750, response 0.907 vs 0.926.
- **Decision: train round models from scratch**, which is what the user leaned toward. A gentler warm start (frozen trunk
  for a few hundred steps, or a lower LR for the trunk) is possible but not worth the time given this gap.
- **Crashes:** the CUDA fault (`Aborted`, rc 134) hit the warm run 7 times (about every 30-40 minutes) and the scratch
  run once. The supervisor resumed each time, so the results are not affected, but at base size the crash rate is high
  enough to cost about 10-15% of the wall-clock (each crash loses up to 500 steps plus a recompile).

### 12.2 Coverage control and LR sweep at proxy size (2026-12-10)

| run | change | val joint NLL |
|---|---|---|
| `round_proxy_scratch` | none (all 4 seats, LR 4e-3) | 0.6000 |
| `round_proxy_seat1` | one random seat per game (`data.seat = random`) | 0.6040 |
| `round_proxy_lr2e-3` | LR 2e-3 (AdamW and Muon) | **0.5901** |
| `round_proxy_lr8e-3` | LR 8e-3 | 0.6632 |

- **Coverage is not the cause of the gap to the game format.** One seat per game (about 4× more distinct games) lands
  at 0.604, the same as all four seats (0.600; its val set also uses one seat, so the two differ slightly). The 0.05 gap to
  the game-format proxy (0.543) remains unexplained. The remaining candidates are the cross-round context, the factored
  heads, or a difference in what the two NLLs measure.
- **LR:** 2e-3 beats 4e-3 by 0.010, and 8e-3 is clearly worse (0.663). The optimum is at or below 2e-3; 1e-3 has not been
  tried.

### 12.3 Four-block looped core (2026-12-10)

`round_proxy_core4` (`model.n_core = 4`, otherwise `round_proxy` at LR 4e-3) reached val joint NLL **0.5997**, against
0.6000 for `round_proxy_scratch`. The curves match within 0.004 at every eval. At proxy size, 4 core blocks bring
nothing for their ~1.3× compute, so the core stays at 2 blocks.

The queue was stopped here so the CUDA crashes could be investigated first. The unfinished runs are the two WhiteMatter
runs, LR 1e-3, and a 2× token batch. The crash evidence so far: every one of about 40 crashes came under sustained full
load (98-100% use, 74-77 °C, 150-168 W against the 170 W limit, ~1,930 MHz), in both compiled and eager modes, at both
sizes. Windows logged no `nvlddmkm`, TDR or WHEA event. The driver is 610.88; torch is 2.10 with CUDA 13.0.

### 12.4 LR 1e-3, per-decision head normalisation, crash diagnosis (2026-12-10)

- **`round_proxy_lr1e-3`: 0.6121.** That is worse than 2e-3 (0.5901) and 4e-3 (0.6000), so the proxy LR optimum is near
  2e-3: 1e-3 0.612, 2e-3 0.590, 4e-3 0.600, 8e-3 0.663.
- **Rare heads are noisy.** Over steps 1,500-3,000 the training losses of `call_red` and `kan_select` jump by about their
  own mean from one step to the next (`call_red` 0.29 ± 0.41, `kan_select` 0.05-0.08 ± 0.5-1.0), at every LR. A batch
  holds only a handful of those decisions, and each head is divided by its own count. Discard (0.78 ± 0.024) is the
  head that moves with LR.
- **New option `loss.head_norm = "decisions"`** (commit 5b770fd): each head's weighted sum is divided by the weight of
  all policy decisions in the batch (and window), so every decision counts equally, as in the flat 46-way policy.
  Per-head metrics stay per-head means. The default `"head"` keeps the old behaviour. Runs queued: `round_proxy_hn_lr4e-3`
  and `round_proxy_hn_lr8e-3`.
- **Crash diagnosis with `CUDA_LAUNCH_BLOCKING=1`.**
  - **The mechanism works here.** In a deliberate out-of-range gather, async mode blamed a later, harmless matmul
    (`CUBLAS_STATUS_ALLOC_FAILED`); blocking mode raised at the gather itself (`device-side assert triggered`).
  - **Cost:** about 0.56 s per proxy step, against about 0.4.
  - **First run:** `round_proxy_lr1e-3` ran 28 minutes under blocking without a crash, which is too short to conclude
    anything. All queued runs use blocking too.
  - **Reading the next trace:** the same kernel every time means a software bug in that kernel; a different kernel
    each time means the GPU or the driver/WSL layer.

### 12.5 Per-decision normalisation results; the crashes are the WSL CUDA layer (2026-12-10)

**Per-decision normalisation (`loss.head_norm = "decisions"`) wins at proxy and base size**; the configs still default to
`"head"` until it is switched on for the full run. Val joint NLL (the metric
does not depend on `head_norm`, `loss.py` line 280):

| run | tokens | val joint NLL | old normalisation |
|---|---|---|---|
| proxy, LR 2e-3 | 100M | 0.5397 (WSL compiled), 0.5394 (Windows eager) | 0.5901 |
| **proxy, LR 4e-3** | 100M | **0.5361** | 0.6000 |
| proxy, LR 8e-3 | 100M | 0.5460 | 0.6632 |
| proxy, LR 4e-3, 65,536 tokens/step (1,526 steps, warmup 152) | 100M | 0.5578 | — |
| **base, 3,000 steps, LR 2e-3** (`round_base3k_hn_win`, Windows eager) | 197M | **0.5084 (EMA 0.5141)** | 0.5493 (EMA 0.5604) |

- **The gain holds at base size**: 0.041 better at the end and ahead at every eval (500: 0.700 vs 0.811; 1,000: 0.609 vs
  0.687; 1,500: 0.566 vs 0.630; 2,000: 0.535 vs 0.588; 2,500: 0.517 vs 0.561).
- **LR is no longer sensitive**: 2e-3 to 8e-3 span 0.011 (old normalisation: 0.073). The old per-head means gave rare,
  noisy heads (`call_red`, `kan_select`) as much weight as discard.
- **A 2x token batch loses on a fixed 100M budget** (0.558 vs 0.536): half the optimizer steps. Keep 32,768 per step for
  the proxy; the base run keeps 65,536.
- **Round vs game format**: at about 41M decisions the round base run is at 0.508, against 0.544 for the game-format main
  run at 43.7M (§12.2). The round run's LR has fully decayed by then and the main run's had not, which favours round, but
  not by 0.036. The user's condition (round must train the same or better) is met.
- **WhiteMatter** (branch `wp/whitematter`, old normalisation, LR 4e-3): 0.6238, against 0.6359 for a plain 10-layer
  transformer and 0.6000 for the looped model. It runs at ~10k tokens/s on the GPU in blocking mode, against ~150k for the
  looped model. Not pursued (`docs/plans/whitematter_plan.md` on that branch).

**The CUDA crashes come from the CUDA-on-WSL layer, not the GPU or our code.**

| setting | training time | crashes |
|---|---|---|
| WSL, default (170 W, ~1,930 MHz) | many hours | about 1 per hour, more right after a (re)start |
| WSL, `CUDA_LAUNCH_BLOCKING=1` | ~5 h (WhiteMatter, ~35% GPU, ~50 W) | 0 (GPU barely loaded: inconclusive) |
| WSL, 140 W power cap | ~45 min | 5 (three within 2 min of a restart) |
| WSL, core clock locked to 1,600 MHz | ~1 h | 3 (two within 2 min of a start) |
| **Windows native, eager, same code and data** | **~3.7 h (two proxies + base 3k)** | **0** |

- At WSL's rate, 3.7 h without a crash has a chance of about 2-3%. WSL eager runs crashed too (12-09), so it is not
  compile.
- Power and clock limits did not help; crashes cluster right after a start, when the most kernels load.
- The WSL kernel log shows each crash only as a python SIGABRT capture (WSL's `dmesg -T` times run about 18 min fast),
  with no dxg or GPU fault at those times. The WSLg compositor (weston, the other GPU client in the VM) segfaulted once
  in the middle of the 17:09-17:14 burst.
- Windows-native setup: the main Windows venv (torch 2.10.0+cu130, Python 3.13) with the `wp/rounds` code on
  `PYTHONPATH`, the round extension built with maturin into a scratch target dir (the worktree's `third_party/RiichiEnv`
  submodule is empty; the build points at the main repo's copy, same commit f5ac4a7), and the Windows data copy.
  Speed: proxy ~105-110k tokens/s (WSL compiled ~150k), base ~27k (WSL compiled ~33k).
- Options for the full run: train on Windows eager (works now, ~20% slower at base size); try torch.compile on Windows
  via `triton-windows`; or update the NVIDIA driver / WSL and retest WSL.
