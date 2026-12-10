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
