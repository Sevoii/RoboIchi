# Tokenizer plan (v4, 2026-12-06 — Codex reviews v1–v3 folded in)

Turns one game (shard tables, or live VecEnv event rows) into model inputs + training targets.
**One implementation, used by both training and self-play** — Rust (`riichienv_ext/src/tokenizer.rs`, Apache-2.0) with
Python bindings, plus a slow pure-Python reference used only in tests.

## 0. Input contract and the privileged-state boundary
- Input = the **omniscient** event-row stream in the shard schema (`bot/preprocess.py` docstring), fed **one event at a
  time** (streaming). Training reads it from shards; self-play gets it from VecEnv's omniscient stream (WP-C). The
  tokenizer never needs look-ahead beyond the buffering rule in §3.3.
- The tokenizer keeps a **full private state** (all hands, melds, wall position, scores, riichi status, furiten-free
  facts like who is tenpai) internally. From it, it derives everything the raw rows don't carry (§3.4).
- **Player-view tokens are built only from an allowlist of public facts** (own hand/draws, all discards, calls, dora,
  riichi, scores, and round-end information at the moment it becomes public). Full-state values are used only for the
  omniscient view and for auxiliary *targets*, never for player-view inputs.

## 1. Views
| View | Sequence | Hidden info | Used by |
|---|---|---|---|
| Player(s) | one per seat s per game | other seats' draws / hands hidden | actor (policy, Q, aux heads) |
| Omniscient | one per game, absolute seats | everything visible | critic: 4 value outputs per position (one per seat) |

Player view seats are **relative to s** (0 self, 1 right/shimocha, 2 across, 3 left/kamicha), plus seat wind and dealer
flag. **Every seat-valued field** (actor, target, winner, ron target, reveal owner, kyuushu declarer, oya, score/delta
order) goes through the same relative transform in player view, so a game tokenizes identically up to rotation for every
observer. Omniscient uses absolute seats 0–3 plus winds.

## 2. Token = a small record, not a vocab id
Embedding = Σ field embeddings + MLP(numeric) + MLP(hand) + MLP(reveal) + round/turn embeddings.

| Field | Type | Notes |
|---|---|---|
| `kind` | u8 | token kind (§3) |
| `actor` | u8 | relative (player) / absolute (omniscient); 255 none |
| `target` | u8 | called-from / ron target; 255 none |
| `tile` | u8 | Tile37 (0–33, 34–36 aka); 255 none |
| `tile2` | u8 | second tile: drawn tile in omniscient OPP_TURN; 255 none |
| `meld` | u8[4] | aka-exact meld tiles, layout §2.1; 255-padded |
| `flags` | u16 bits | tsumogiri, riichi-declare, rinshan, haitei/houtei, chankan, truncated, … |
| `numeric` | f16[F] | continuous values (§4); 0 when unused |
| `hand` | u8[37] | our concealed hand after this token (34 counts + 3 aka); player view only |
| `reveal` | u8[37] | a revealed hand (REVEAL tokens only) |
| `round_idx`, `turn` | u8 | learned embeddings (turn = our draw count in the round, capped 25) |

### 2.1 Meld layout (identical in training and live)
| Call | `tile` | `meld[0..4]` |
|---|---|---|
| chi / pon | called tile (aka-exact) | the 2 tiles from hand, then 255, 255 |
| daiminkan | called tile | the 3 tiles from hand, then 255 |
| kakan | added tile | the 3 tiles of the existing pon (called tile included) |
| ankan | de-aka type | all 4 tiles (aka-exact) |
Within `meld`, tiles sorted ascending by Tile37 with aka ids placed where their plain five would sort.

## 3. Token kinds
### 3.1 Structure
- `GAME_START` — always the first token, even for truncated sequences. Payload = game-constant facts only (our
  starting seat, rules flags) + flag `truncated`. Never carries pre-truncation state.
- `ROUND_START` — bakaze, kyoku, honba, kyotaku, oya (rel), our seat wind, first dora indicator; numeric: scores (rel
  order), gaps to each opponent, placement, tiles left. Self-contained (any round can begin a sequence).
- `DORA` — new dora indicator, emitted at the position it appears in the event stream (Tenhou timing).
- `ROUND_END` — **one per outcome row**: per `hora` (so double ron = two consecutive ROUND_END tokens, each with its own
  winner/target/deltas) or one for a `ryukyoku`. Fields: outcome kind (tsumo / ron / exhaustive / nagashi mangan /
  kyuushu / suufon renda / suucha riichi / suukaikan / sanchahou), winner, target, chankan flag; numeric: deltas, scores
  after this outcome, placements. The last ROUND_END of a round carries the final scores.
- `REVEAL` — a hand that becomes public at round end: each winner's hand (after hora) and each tenpai hand at an
  exhaustive draw (who is tenpai is public via noten payments). `reveal` = count vector, `actor` = owner.
- `URA` — ura indicators (after a riichi win), one token per hora that shows them.
- `GAME_END` — last token in every view; numeric: final scores (incl. leftover riichi sticks to the top), final ranks.
  Also serves as the live terminal marker (distinguishes west-extension continuation from game end).

### 3.2 Events
- `SELF_DRAW` — our tsumo (tile, rinshan flag, haitei flag).
- `OPP_TURN` — merged opponent draw+discard: actor, discarded tile, tsumogiri, riichi-declare. Omniscient: `tile2` =
  drawn tile. Also used for an opponent's post-call discard (no draw; `tile2` = 255, flag `after_call`).
- `OPP_DRAW` — un-merged opponent draw: emitted when the opponent's next event after its draw is not `reach`/`dahai`
  (kan, tsumo hora, kyuushu). Player view: `tile` = 255.
- `OPP_CALL` — chi/pon/daiminkan/kakan/ankan by an opponent (§2.1 layout).
- `RIICHI_ACCEPTED` — actor; numeric: scores after the stick.

### 3.3 Streaming/buffering rule (the only look-ahead)
Verified event order in the shards (fixture) and mjai: `tsumo → reach → dahai → [responses] → reach_accepted`. A riichi
that is ronned on its declaration tile gets no `reach_accepted` (stick not paid).
An opponent `tsumo` is held as *pending* until that opponent's next event:
`reach` → keep pending, set riichi-declare; `dahai` → emit one `OPP_TURN` (riichi flag if a `reach` preceded);
anything else → emit `OPP_DRAW` then process the event. **No decision of ours ever falls inside a pending window** (we
never act between an opponent's draw and that opponent's next action), so by the time a response window opens the
`OPP_TURN` is already emitted. Our own events are never buffered.

**Action insertion rule:** our action token is always emitted *immediately* after its decision-position token, before any
later event-derived token. Example (opponent riichi discard, we pass, nobody calls):
`OPP_TURN(riichi) [decision] → ACT_PASS → RIICHI_ACCEPTED → SELF_DRAW...`. If we ron it:
`OPP_TURN(riichi) [decision] → ACT_AGARI → ROUND_END(ron) → REVEAL → URA? → ...` (no RIICHI_ACCEPTED). Our own riichi:
`SELF_DRAW [decision] → ACT_RIICHI [decision] → ACT_DISCARD(riichi) → (opponents respond) → RIICHI_ACCEPTED`.
Our own call: `OPP_TURN [decision] → ACT_PON → [decision] → ACT_DISCARD`; the shard's own `pon` event row is consumed by
ACT_PON (no duplicate OPP_CALL).
**Preempted responses** (another seat's higher-priority call or ron wins the discard): *no* ACT token and *no* decision
in either pipeline. The shards have no row for these (our choice is unobservable in logs), so live mode drops our
chosen-but-preempted action from the token stream too. Sequence: `OPP_TURN → OPP_CALL(other seat)` /
`OPP_TURN → ROUND_END(their ron)`. (RL may still log the preempted choice off-stream for analysis; it is not a token.)
Rule of thumb: an ACT token exists iff our action was *executed* (or was a pass that nothing overrode).
**Tracker inputs:** the full-state tracker consumes the event rows; our own action tokens come from (a) the shard decision
rows in training, (b) the chosen action in live play. Synchronisation: each decision row is keyed by its event index
(`dec_event_row`), and the action token is emitted after the token produced by that event.

### 3.4 Derived round-end facts (from full private state; tests cross-check against RiichiEnv's `ryukyoku.reason`)
- exhaustive vs abortive type, by the event immediately before `ryukyoku` plus tracked state:
  - after `tsumo` → **kyuushu**; declarer = that tsumo's actor (the only ryukyoku that can directly follow a draw; 7/89
    fixture cases). Cross-checked against the kyuushu decision row when the declarer is a shard seat.
  - after `reach_accepted` that is the 4th accepted riichi → suucha riichi.
  - after `dahai` (checked in this order) → **sanchahou** if three seats *chose* ron on it: training = three decision
    rows on that event with action 43, live = three executed ron actions from the env step; else suufon renda if it
    is the 4th discard of the round, no calls yet, all four the same wind; else suukaikan if 4 kans by ≥2 players;
    else exhaustive (live wall empty).
  - Note: a sanchahou decision row choosing 43 is *not preempted* (everyone's ron was "executed" into the draw), so our
    ACT_AGARI token is emitted, then ROUND_END(sanchahou).
  - anything else → assertion error (test on all 2.3M games once).
- nagashi mangan (Tenhou rule): exhaustive draw, and for that player: every own discard is a terminal/honor, and none of
  their discards were called by others (own calls do not disqualify). Multiple players can qualify; each gets its own
  flag. Cross-check: deltas match mangan-tsumo payments (+ no noten payments).
- tenpai set at exhaustive draw from tracked hands; revealed hands = tracked hands of those seats.
- chankan: a `kakan` (or `ankan`, kokushi only) opens a *pending robbable-kan context* that lasts until the next
  non-`hora` event. **Every** `hora` inside it (multi-ron chankan included) gets the chankan flag, as do our ACT_AGARI /
  ACT_PASS tokens in that window. The kan is void only if robbed: then no DORA, no rinshan SELF_DRAW/OPP_DRAW follow;
  otherwise the context closes at the next `dora`/`tsumo` and play continues normally.

### 3.5 Our actions (Mortal-46 + kan-select)
`ACT_DISCARD(tile, tsumogiri)`, `ACT_RIICHI`, `ACT_CHI(type, meld)`, `ACT_PON(meld)`, `ACT_KAN` →
`ACT_KAN_SELECT(tile = de-aka type, meld = concrete §2.1)`, `ACT_AGARI`, `ACT_RYUKYOKU`, `ACT_PASS`.

## 4. Numeric features (F ≈ 24)
scores/1e5 ×4, gap to each opp/1e5 ×3, placement one-hot ×4, honba/10, kyotaku/10, tiles_left/70, turn/18,
deltas/1e5 ×4 (ROUND_END), dora count in hand (indicator→dora successor: 1-9 cycle per suit, winds E→S→W→N→E, dragons
P→F→C→P; aka counted separately as its own feature). Later option: tier-2 SP approximation outputs at decision positions.

## 5. Decisions and targets
Decision → position mapping (each shard decision row maps to exactly one position; mask = shard mask at that state):
| Situation | Decision position | Next token |
|---|---|---|
| our turn after draw | `SELF_DRAW` | `ACT_DISCARD` / `ACT_RIICHI` / `ACT_KAN` / `ACT_AGARI` / `ACT_RYUKYOKU` |
| after declaring riichi | `ACT_RIICHI` | `ACT_DISCARD` (riichi flag) |
| after our chi/pon | `ACT_CHI` / `ACT_PON` | `ACT_DISCARD` |
| response to a discard | that `OPP_TURN` | `ACT_CHI/PON/KAN/AGARI` or inserted `ACT_PASS` |
| chankan opportunity | the `OPP_CALL(kakan/ankan)` | `ACT_AGARI` or inserted `ACT_PASS` |
| kan tile choice | `ACT_KAN` | `ACT_KAN_SELECT` |
| after rinshan draw | `SELF_DRAW` (rinshan flag) | as "our turn" |
- Policy target = shard action (0–45, or tile 0–33 for kan-select) with the stored mask. Q target filled later.
- Weights: forced (popcount(mask)==1) 0; easy 1; all-last non-forced / curated-hard / Mortal-hard 2 (max).
- Aux targets (low weight): next-token prediction on all non-action positions, factorized (kind, actor, tile) — in
  player view the hidden fields are 255 and not predicted; at decision positions: opponent tenpai (3), waits (3×34),
  own shanten, round-outcome class (from full state).

## 6. Augmentation, truncation
- **Suit swap** (6 permutations of m/p/s): remap tile ids 0–26 by suit block and aka 34/35/36 with their suit (aka stays
  aka); honors 27–33 fixed; apply to tile, tile2, meld, hand, reveal, dora/ura indicators (successor map is suit-local so
  dora semantics are preserved), legal-mask bits 0–26 and 34–36, kan-select bits 0–26, discard targets. Chi type
  (low/mid/high) and actions 37–45 unchanged. Exhaustive tests: all indicators, red fives, all 6 permutations.
- **History dropout** (p = 0.15) and **length cap 2048** use the same framing: `GAME_START(truncated)` + the first
  retained round's self-contained `ROUND_START` (its scores/kyotaku/honba are that round's actual values). Only whole
  rounds are dropped, earliest first.

## 7. Output arrays (per sequence)
`kind,actor,target,tile,tile2,round_idx,turn: u8[L]`, `flags u16[L]`, `meld u8[L,4]`, `numeric f16[L,F]`,
`hand u8[L,37]`, `reveal u8[L,37]`; decisions: `dec_pos u16[D]`, `dec_target u8[D]`, `dec_mask u64[D]`,
`dec_kan_select bool[D]`, `dec_weight f16[D]`; aux targets at decision positions; next-token targets by shifting.

## 8. Tests
- Every shard decision row maps to exactly one position per §5; following token matches the action; masks unchanged.
- Golden token sequences for: riichi→discard, chi→discard, pon by opponent then their discard, our kan + kan-select +
  rinshan, double ron, chankan (single winner and double-ron chankan), riichi discard with a response window (pass,
  and ron with no RIICHI_ACCEPTED), each abortive draw, nagashi mangan (incl. two qualifiers), west extension, GAME_END.
- Seat rotation: player-view tokens of seat s equal seat 0's tokens under rotation of every seat-valued field.
- Ryukyoku classification asserts on the full 2.3M-game corpus (no unclassified rows; the outcome-kind vocabulary has
  no catch-all, an unclassifiable row is a hard error).
- Preempted responses: a game where our legal chi is preempted by a pon, and our legal pon preempted by a ron, yields
  identical player tokens from shards and from live VecEnv replay (no ACT token, no decision).
- **Streaming equivalence**: feeding events one at a time yields the same tokens as batch tokenization; VecEnv live
  tokens == tokens from the game's recorded event rows.
- **No-leak**: randomizing all hidden tiles (other hands, draws, wall) leaves player-view tokens unchanged up to each
  round end; reveals appear only after ROUND_END.
- Suit-swap exhaustive tests; truncation framing tests (multi-round game, first retained round's scores/kyotaku).
- Rust == Python reference on the 50-game fixture; throughput ≥ 1M tokens/s per core.

## 9. Decisions (resolved 2026-12-06)
1. No opponent dan/rating inputs. 2. No starting-hand tokens (per-token `hand` covers it). 3. Critic = one omniscient
sequence per game with 4 value outputs. 4. History dropout p = 0.15; mid-round what-if starts come from WP-A board
injection, not training-time cutting.

## 10. Review history
- v3 → v4: Codex v3 review (request changes; it retracted the v2 ordering claim). Adopted: preempted responses produce
  no ACT token/decision in both pipelines; sanchahou derived from three chosen rons (decision rows / env actions), no
  "other abortive" fallback.
- v2 → v3: Codex v2 re-review (request changes). Its reach/dahai ordering claim was wrong (fixture shows
  `reach → dahai → reach_accepted`), but valid points adopted: explicit action-insertion rule + examples, tracker input
  sync via decision event index, kyuushu = ryukyoku right after tsumo, full nagashi rule, pending robbable-kan context
  for multi-ron chankan, relative transform on every seat-valued field.
- v1 → v2: Codex spec review (request changes): 4-slot aka-exact melds; streaming buffering rule + explicit decision
  table; privileged-state boundary and derived outcome facts; one ROUND_END per hora, chankan handling; dora successor
  map and exhaustive suit-swap rules; truncation framing; GAME_END in all views.
