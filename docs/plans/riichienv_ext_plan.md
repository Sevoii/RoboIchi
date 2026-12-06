# RiichiEnv extensions — implementation plan

Status: v1.1 (2026-12-06). Coordinator: main Claude session. Coders: Sonnet subagents. Reviewer: Codex (`gpt-6-luna`) launched via herdr in workspace `RoboIchi`.

Goal: make RiichiEnv (Apache-2.0) our self-play + evaluation simulator, adding the capabilities we used
from libriichi — **reimplemented from the behavioural specs in this document, never copied**.

## 0. Ground rules (every agent must follow)

1. **Clean room.** Coding agents must NOT open anything under `C:\Users\a\PycharmProjects\RoboIchi\libriichi\`,
   `mortal/`, or any Mortal/libriichi source online. Specs below describe behaviour only. Exception: WP-H
   (Mortal adapter), which *uses* libriichi as a library and lives outside the Apache code.
2. Test data derived from libriichi outputs (our shards in `data/shards*`) MAY be used as test oracles.
3. All new code is Apache-2.0. Each new file gets an SPDX header `// SPDX-License-Identifier: Apache-2.0`.
4. Each WP works in its **own git worktree + branch** (see §2). Never edit another WP's files.
5. Done = tests pass (`cargo test`, `pytest` for the touched area) + acceptance criteria met + short report.
6. Do not commit to `main`/`master` of either repo; commit only on the WP branch. Do not push anywhere.

## 1. Code locations

| Repo | Path | Role |
|---|---|---|
| Fork of RiichiEnv | `third_party/RiichiEnv` (git clone, gitignored in RoboIchi) | core engine changes (seeding, wall layout, board injection, mjai output, results/oracle, stable wall). Base branch `roboichi/base` = upstream `main` @ `aabb6c8`. Upstreamable pieces kept as small separate commits. |
| RoboIchi | `riichienv_ext/` (new) | Apache-2.0 Rust crate + pyo3 module `riichienv_ext`: Mortal-46 action codec, event-row encoder, batched VecEnv, duplicate arena. Depends on the fork's `riichienv-core` by path. |
| RoboIchi | `roboichi/agents/mortal_agent.py` (new) | Mortal-as-opponent adapter (uses libriichi; NOT part of the Apache crate). |

Python env: `C:\Users\a\PycharmProjects\RoboIchi\.venv\Scripts\python.exe` (3.13). Rust 1.92 (fork pins it).
Build python modules with `maturin develop --release` using `VIRTUAL_ENV` pointed at the venv.

## 2. Worktrees and branches

Fork (`third_party/RiichiEnv`): `git worktree add ../RiichiEnv-wt/<wp> -b wp/<wp> roboichi/base`
RoboIchi: `git worktree add ../RoboIchi-wt/<wp> -b wp/<wp> ext/integration` (integration branch, contains the shard pipeline + `tests/fixtures/shards/shard_01150001.npz`, a 50-game fixture).
Each agent uses its **own Python venv inside its worktree** (`py -3.13 -m venv .venv-wp`; pip install maturin numpy pytest) so builds don't clobber each other or the main `.venv`.
Untracked inputs (shards, `bot/preprocess.py`, the fork checkout) are referenced by **absolute path** into the
main checkout `C:\Users\a\PycharmProjects\RoboIchi\…`, not copied.
The coordinator merges reviewed WP branches into `roboichi/base` (fork) or a RoboIchi integration branch
`ext/integration`, rebuilds, and reruns all tests before the next phase.

## 3. Shared specs

### 3.1 Tile ids
Two spaces. **Tile136** (RiichiEnv internal): 0–135, type = id/4; red fives are 16 (5m), 52 (5p), 88 (5s).
**Tile37** (our shards / Mortal): 0–8 1m–9m, 9–17 1p–9p, 18–26 1s–9s, 27–33 E S W N P F C,
34/35/36 = red 5m/5p/5s, 255 = none. Converter: type = t136/4; if t136 ∈ {16,52,88} → 34/35/36.

### 3.2 Mortal-46 action space (public interface)
| idx | meaning |
|---|---|
| 0–33 | discard a non-red tile of that type (if only a red copy of a five is held, discarding it is 34–36, not 4/13/22) |
| 34/35/36 | discard red 5m/5p/5s |
| 37 | declare riichi (the discard is a separate following decision) |
| 38 | chi where the called tile is the LOWEST of the run (e.g. call 3 with 45) |
| 39 | chi, called tile is the MIDDLE |
| 40 | chi, called tile is the HIGHEST |
| 41 | pon |
| 42 | kan of any kind (daiminkan, ankan, kakan) |
| 43 | win (tsumo or ron) |
| 44 | abortive draw (kyuushu kyuuhai) |
| 45 | pass / skip (only offered when a call or ron is possible on someone else's discard) |
Two-stage kan: after choosing 42, a **kan-select** decision always follows (even with one option), whose legal
set is the de-red tile types (0–33) that can be kanned; daiminkan's only option is the called tile's type.
Red-five tie-breaks when one index maps to several concrete RiichiEnv actions (e.g. chi/pon consuming a red vs
plain five): prefer the option that **consumes the red five**; document this in code.
Legal mask = u64, bit i set iff index i legal (kan-select masks use bits 0–33).

### 3.3 Event rows (must equal `bot/preprocess.py` encoding)
Read the module docstring of `C:\Users\a\PycharmProjects\RoboIchi\bot\preprocess.py` (schema is the spec):
event-type enum 0–15, columns type/actor/target/pai/consumed[4]/flags(bit0 tsumogiri), kyoku table, outcome
table. Perspective view for seat s: identical except `tsumo` rows of other seats have pai = 255 and
`start_kyoku` tehais of other seats are all 255. Omniscient view = unmasked.

### 3.4 Deterministic seeding (behaviour)
- A game is defined by a 64-bit `game_seed`. The wall for a round is a pure function
  `round_wall(game_seed, round_wind, kyoku, honba) -> Tile136[136]`; it must NOT depend on how many hands were
  played before or on agent actions. (So duplicate games with different players reaching the same
  round/honba see the same wall.)
- Use `rand_chacha::ChaCha20Rng` (pinned version) seeded from SHA-256 of
  `b"riichienv-wall-v1" || game_seed || round_wind || kyoku || honba` (little-endian), Fisher–Yates shuffle.
- `env.reset(seed=s)` fully re-seeds (no leftover counters). Old behaviour stays available behind
  `rule/seed_mode = "legacy"` so upstream defaults don't change unless they accept it.

### 3.5 Wall layout (behaviour)
`WallLayout { haipai: [[Tile136;13];4] (seat order from oya), live: Vec<Tile136> (draw order, first = oya's 1st
draw), rinshan: [Tile136;4] (draw order), dora_ind: [Tile136;5], ura_ind: [Tile136;5] }`, 136 distinct tiles total
(live = 136-52-4-10 = 70). Bijective conversion to/from RiichiEnv's 136-permutation (`load_wall` format).

## 4. Work packages

### Phase 1 (parallel)

**WP-A  Fork: seeding + wall layout + board injection**   (fork worktree `wp/wall`)
Files: `riichienv-core/src/state/wall.rs`, `state/mod.rs` (_initialize_round, _deal_next, _resolve_kan,
_reveal_kan_dora only as needed), `state/event_handler.rs`, `riichienv-python/src/env.rs`, `Cargo.toml`.
Tasks:
- A1 `round_wall` + seed modes (§3.4); wire into round initialisation; fix `reset(seed)`.
- A2 `WallLayout` ↔ permutation (§3.5) in core + Python (`env.get_wall_layout()`, `WallLayout` pyclass or dict).
- A3 `env.start_round(layout, scores, round_wind, kyoku, honba, kyotaku, oya)` — start any round.
- A4 Mid-round resume: `env.start_from_events(mjai_events_of_current_round, remaining_layout)` where unknown
  future tiles come from the layout instead of zero placeholders; validate tile multiset (each Tile136 once).
Tests: same seed ⇒ identical mjai log across two `reset`s and two processes; round wall invariant to prior
actions; golden vector for 3 seeds; layout round-trip on 1000 random walls; start_round(layout) ≡ load_wall
of equivalent permutation (identical logs under a scripted policy); prefix-resume ≡ full replay for 50
random mid-round cut points; all upstream tests still pass.

**WP-B  Ext crate: skeleton + action codec + event encoder**   (RoboIchi worktree `wp/codec`)
Files: `riichienv_ext/**` only.
- B0 Crate skeleton: `Cargo.toml` (path dep on `C:/Users/a/PycharmProjects/RoboIchi/third_party/RiichiEnv/riichienv-core`, pyo3 0.29 matching core), `pyproject.toml` (maturin, module `riichienv_ext`), `src/lib.rs`, `tests/`, `README.md`, Apache-2.0 LICENSE copy.
- B1 `codec.rs`: Tile136↔Tile37 (§3.1); RiichiEnv `Action` + observation legal actions → (mask u64, map idx→Action) incl. kan-select stage and red-five rules (§3.2); idx (+kan tile) → `Action`.
- B2 `events.rs`: RiichiEnv mjai events (serde_json Value) → event/kyoku/outcome rows per §3.3, plus perspective masking. Python: `encode_events(list[str|dict]) -> dict[str, np.ndarray]`.
Tests: random-policy games (≥2000 decisions): every legal Action maps to exactly one (idx[, kan tile]) and back;
masks never empty; Python `encode_events` output equals `bot/preprocess.py` encoder on 300 RiichiEnv-generated
logs (normalize the known field differences: missing start_game names/kyoku_first/aka_flag, extra
ryukyoku.reason / hora.tsumo / ankan.pai); **mask oracle**: replay 200 shard games from
`data/shards/shard_01150001.npz` through RiichiEnv (`apply_mjai_event`/observations) and check the codec mask
equals `dec_mask` at every decision row.

### Phase 2 (after A and B merged)

**WP-C  Ext crate: batched VecEnv**   (RoboIchi worktree `wp/vecenv`)  — biggest item
- `VecEnv(n_games, seed_schedule, rule, record_logs=False, threads=None)`; Rust owns `Vec<GameState>`.
- `poll() -> Decisions`: numpy arrays for every pending (game, seat) decision: `game_idx, seat, mask u64,
  kan_select bool`, plus for every seat the **new event rows since its last poll** in its perspective view
  (§3.3) and an omniscient stream (flag). Includes per-game done flags, final scores/ranks on completion.
- `step(actions: np.ndarray[int16])` aligned with the last poll (kan-select handled as a second poll round).
- Releases the GIL (`py.detach`) and steps games in parallel (rayon); auto-reset finished games with the next
  seed; optional gz mjai log per game.
- Tests: VecEnv with N=1 reproduces single-env logs for the same seed+actions; N=256 random policy for 2000
  games without errors; event rows from VecEnv equal `encode_events` of the game's mjai log; benchmark
  games/s vs threads (report).

**WP-D  Fork: mjai output options + round results + oracle snapshot**   (fork worktree `wp/results`)
- start_game `names`, `kyoku_first`, `aka_flag`; `strict_mjai` flag dropping ryukyoku.reason / hora.tsumo / ankan.pai.
- Persistent per-round result records: per winner yaku list, han, fu, points; at ryukyoku: reason, tenpai
  flags, revealed tenpai hands; deltas. Not cleared before the caller can read them.
- `oracle_snapshot(seat?)`: all hands, melds, remaining live wall in order, rinshan, dora + ura indicators.
- Tests on random games; upstream tests pass. (Upstreamable.)

### Phase 3

**WP-E  Duplicate arena** (RoboIchi worktree `wp/arena`; Python on top of VecEnv)
- 1v3: each seed played 4× rotating the challenger through seats 0–3; 2v2: each seed 2× with pairs swapped.
- Agents = Python callables `act(batch) -> actions` (batched). Stats: rank distribution, avg placement points
  (configurable weights, default Houou 90/45/0/-135), **paired** per-seed differences with standard error and
  95% CI; optional gz logs. Tests with random vs random (CI covers 0) and a deliberately weak agent.

**WP-F  Stable draw wall** (fork worktree `wp/stablewall`), `GameRule` flag, off by default:
each seat draws from its own pre-assigned sequence so calls don't shift other seats' future draws. Tests:
with the flag, a seat's draw sequence is identical across rotations/calls in duplicate games.

**WP-G  Upstream-friendly extras** (fork worktree `wp/extras`): lazy observations (no wait computation unless
requested), rule toggles for red-five count and kuitan.

**WP-H  Mortal adapter** (RoboIchi worktree `wp/mortal`, may use libriichi): batched agent that feeds
perspective events to libriichi `PlayerState`, encodes obs, runs Mortal weights from `mortal/mortal/`, returns
Mortal-46 actions. Measure decisions/s.

### Phase 4  Integration
Merge all, build on Windows and Linux (WSL2), full test run, throughput benchmark (random agent and a small
torch model through VecEnv), docs in `riichienv_ext/README.md`, decide what to upstream.

## 5. Dependencies
A ∥ B → (merge) → C ∥ D → (merge) → E ∥ F ∥ G ∥ H → integration.
C uses A's seeding API; E uses C (+F optionally); H uses C's poll/step format.

## 6. Review loop (per WP)
1. Coder agent reports: branch, files changed, tests run + results, open questions.
2. Reviewer agent (read-only on the worktree) checks: spec conformance (§3), correctness/edge cases (double
   ron, chankan, rinshan, 4-kan abort, riichi stick accounting), tests meaningful, clean-room rule respected,
   no unrelated changes. Returns findings ranked by severity.
3. Coordinator triages; coder fixes; repeat until no important findings. Coordinator merges.

## 7. Open items
- (none)

## 8. Progress log
- 2026-12-06: plan v1 written; fork cloned at upstream main `aabb6c8`.
- 2026-12-06: RoboIchi commit 3a6bd9a on `ext/integration` (pipeline + fixture + plan). Fork branch `roboichi/base` @ aabb6c8.
  Worktrees: fork `third_party/RiichiEnv-wt/wall` (wp/wall), RoboIchi `../RoboIchi-wt/codec` (wp/codec). Phase 1 coders launched (WP-A, WP-B).
- 2026-12-06: WP-B done (wp/codec 743e88c, 91154d9): codec + encoder, 10 Rust + 12 Python tests pass; mask oracle 136,113/136,113
  main rows + 203/203 kan-select rows equal on 200 shard games. Extra RiichiEnv-offered decisions (no shard row) categorized:
  persist across reach_accepted/dora 702, preempted call 229, preempted by ron 307, ron-capable-not-taken 1. Codex review
  started (herdr workspace RoboIchi, agent wpb-review).
- 2026-12-06: libriichi `PlayerState.sp_tables()` binding (aa7656f) for exact SP oracle; sp-approx subagent on wp/spapprox.
- Tokenizer plan drafted: docs/plans/tokenizer_plan.md (will be WP-T in riichienv_ext after WP-B merges).
- 2026-12-06: WP-B Codex review: approve with fixes (1 important: no deterministic tests for double ron / chankan / rinshan /
  4-kan abort; 1 minor: red-five kan tie-break tests). Sent back to WP-B coder. Review file: RoboIchi-wt/codec/.review/WPB_REVIEW.md
- 2026-12-06: WP-B fixes (6b614a2, e57dcbd: deterministic double ron/chankan/rinshan/suukaikan/kyuushu/riichi-ron encoder
  tests; red-five kan codec tests). 17 py + 10 Rust tests pass (rerun by coordinator). MERGED wp/codec into ext/integration (b0f8fec).
- 2026-12-06: Codex reviewing tokenizer spec (agent wpb-review) -> RoboIchi-wt/codec/.review/TOKENIZER_SPEC_REVIEW.md.
- 2026-12-06: Tokenizer spec review = request changes (4 important: 3-slot consumed can't hold ankan; streaming/decision
  alignment; privileged-state boundary + derived outcome types; multi-winner/chankan). Folded into tokenizer_plan.md v2
  (4-slot aka-exact meld, opp-tsumo buffering rule, decision table, one ROUND_END per hora, derived round-end facts,
  suit-swap + dora successor rules, truncation framing, GAME_END in all views). Codex re-review -> TOKENIZER_SPEC_REVIEW_V2.md.
- 2026-12-06: WP-A done (fork wp/wall: 4028f01 per-round ChaCha20 seeding + reset(seed) fix [upstreamable], 71e5095 WallLayout,
  9690b8b start_round + start_from_events(events, RemainingWall)). pytest 672 pass (+26), cargo test/clippy clean. Decisions:
  default SeedMode::PerRound; seed hash = SHA-256("riichienv-wall-v1"||seed u64 LE||wind,kyoku,honba u32 LE); explicit
  Fisher-Yates; resume replays events through step() (event mode has placeholder walls); 3p only gets the set_seed fix.
  Upstream bugs: reset(seed) ignored, legacy hand_index not reset, event-mode rinshan pops from wall end. Codex review: agent
  wpa-review -> third_party/RiichiEnv-wt/wall/.review/WPA_REVIEW.md.
- 2026-12-06: Tokenizer v3 (Codex v2 claim "dahai before reach" was wrong; fixture shows reach -> dahai -> reach_accepted;
  Codex retracted). v3 review: 2 new issues (preempted responses; sanchahou fallback) -> v4: preempted responses get no
  ACT token/decision in either pipeline; sanchahou = three chosen rons. Final check -> TOKENIZER_SPEC_REVIEW_V4.md.
- 2026-12-06: WP-A Codex review (agent wpa-review; saved at RoboIchi-wt/codec/.review/WPA_REVIEW.md): request changes —
  default SeedMode back to Legacy (PerRound opt-in; VecEnv will opt in), atomic start_from_events, score/kyotaku range
  validation, RNG stream contract docs, tests for multi-kan/haitei/chankan/riichi/double-ron resume. Sent back to WP-A coder.
- 2026-12-06: sp-approx subagent hit the API rate limit mid-run; resumed after reset.
