# Head-to-head arena (our model vs Mortal / random / another checkpoint)

Code: `roboichi/arena/{model_agent,match,stats}.py` (Apache-2.0), `roboichi/agents/head_to_head.py` (AGPL, imports
`MortalAgent`). Tests: `tests/arena/test_match.py`, `tests/mortal/test_head_to_head.py` (Mortal part skips without
`riichi`). The older `roboichi.arena.core.run_arena` (perspective-only `AgentBatch` protocol, random/weak/Mortal) still
works; the new runner uses the raw `poll()` protocol because our model needs the token streams.

## Usage

```
python -m roboichi.agents.head_to_head --ours runs/<name> --games 4000 --format 1v3 --device cuda --out report.json \
       [--kv-cache] [--opponent mortal|random|ours:<ckpt2>] [--seed 0] [--slots 256] [--batch-size 64] [--amp bf16] [--sample]
```
`--ours` = run dir (best export), export dir, `ckpt_*` dir or `model.safetensors`; the `ModelConfig` is rebuilt from
the checkpoint's own config: a run dir resolves `best.json` once and uses that export dir's `model.safetensors` +
`config.json`; a training `ckpt_*` dir uses the config saved in its own `train_state.json` (read without the optimizer
tensors), never the run-level `config.json`, which may have changed since. Output: `report.json` (arguments, per-agent stats with CIs, paired differences, throughput,
agent counters) and `report.md`. Mortal is built with its defaults (`weights_dir=None`, fp32, greedy, agari guard).

```python
from roboichi.arena import play_match, default_env_factory
from roboichi.arena.model_agent import ModelAgent
res = play_match(default_env_factory(threads=8), {"ours": ModelAgent(ckpt, device="cuda"), "mortal": mortal_agent},
                 "1v3", n_walls=1000, seed=0, slots=256)
res.stats(n_boot=2000)   # or res.to_dict()
```

## Archive gameplay statistics

For a new run, use `--raw --out <series>/<run>/match.json --log-dir <series>/<run>/mjai`
after creating the run directory. Each leaf directory holds one completed run. Use fresh wall seeds
and the same checkpoint, opponent and playing settings for every run in a series.

Run `python -m roboichi.arena.gameplay_stats <series>` after adding a completed run. The command saves
`game_stats.jsonl` in each run and regenerates `gameplay_summary.json` and `gameplay_summary.md` at the
series root. Cumulative rates are computed from summed counts. The summarizer rejects overlapping wall
seeds and leaves the original compressed MJAI logs and match reports available for reanalysis.

## ModelAgent

`ModelAgent(checkpoint, device, greedy=True, temperature=None, batch_size=64, amp="bf16", controlled=None, ...)`,
`act(poll) -> int16[n_rows]` (-1 = not ours). Findings about `poll()`:

* `poll()` carries **no token fields**. The tokens come from `riichienv_ext.LiveTokenizer` fed with
  `poll(omniscient=True)`: `observe(poll)` returns each pending decision's position, `tokens(game, seat, max_len)`
  returns the **full prefix** of that (game, seat) stream (no incremental export), `set_actions(actions)` must receive
  the final merged answers before `env.step`. `ModelAgent` therefore has `needs_omniscient = True`, owns a `LiveFeed`
  (the tokenizer), and exposes `commit(actions)`; `play_match` calls it. Missing a commit raises on the next poll.
* Action ids = `step()` ids (Mortal-46: 0-33 discard, 34-36 red-five discard, 37 riichi, 38-40 chi, 41 pon, 42 kan,
  43 win, 44 kyuushu, 45 pass). Our policy head is 46-way and uses the same ids. A kan-select row (`kan_select`, mask bits
  0-33) is answered with the tile type (0-33) argmax of the 34-way kan-select head.
* Illegal actions are masked with the engine's mask by the model forward (`-inf`); single-legal-action rows are answered
  directly without the model (`skip_forced`).
* Inputs match training: player view, `rule_flags=0`, `max_len` from the checkpoint's `data.max_len` (earliest rounds are
  dropped, `pos_shift` handled), no suit permutation / history dropout. Batches go through `collate_pretrain` (pad to 64),
  rows sorted by length, `batch_size` sequences per forward under `torch.inference_mode` + autocast. `torch.compile`
  is optional (`compile=True`, dynamic shapes), not used by default.
* `--kv-cache` enables attention caching for dense eager inference. Each seat processes new tokens against its
  cached history. Rows with the same cache and suffix lengths batch together. The arena discards cache state on
  slot reuse, rebuilds it when the tokenizer drops old rounds, and excludes tentative kan tokens from the
  saved state. The tokenizer still exports the full prefix. Use the same checkpoint and omit `--kv-cache` to
  compare the full-prefix inference path.

## Duplicate format

A *wall* = one game seed (`seed + i` for wall `i`). Each wall is played once per **seating**:

* `1v3`: ours at seat 0, 1, 2, 3 against three copies of the opponent (4 games per wall).
* `2v2`: `A B A B` and `B A B A` (2 games per wall).
* custom: a list of 4-tuples of agent names.

`VecEnv` seeds **per round**: the wall of a round is a pure function of `(game_seed, round_wind, kyoku, honba)`
(`README` of `riichienv_ext`), so all games of a wall have the same deal while they reach the same `(wind, kyoku, honba)`;
the test `test_walls_shared_across_rotations_and_seats_rotate` checks identical first-round hands across rotations and
different ones across walls. Within a round draws follow the same wall order but go to other players once calls
differ, and later rounds diverge (dealer repeats / rotation depend on results), so duplication reduces but does not
remove deal luck. Hence the unit of independence is the **wall**, and all CIs resample walls.

`play_match` asserts that every decision row is answered by exactly one agent (the owner of that seat in that game):
an agent that answers a foreign row or misses an own row, or an answer outside the engine mask, raises `RuntimeError`.
Agents protocol: `act(poll)`, settable `controlled` (bool[n_games,4], set by the runner every poll), optional
`needs_omniscient`, `commit(actions)`.

## Statistics (`roboichi/arena/stats.py`)

Per agent over all its (game, seat) instances: average rank (1-4), rank distribution (1st/2nd/3rd/4th rate, top-2
rate), average placement points (default Houou +90/+45/0/-135), average score minus 25000 (engine final scores, riichi
sticks included, no uma/oka), and an approximate **stable dan**.

* Stable dan (approximation): `dan = 7 + ((90 p1 + 45 p2) / p4 - 135) / 15`, the dan where the expected Houou point
  change is zero, with Tenhou's 4th-place penalty 135 / 150 / 165 / 180 for 7 / 8 / 9 / 10 dan (slope 15 per dan). The
  table only covers 7-10 dan: values outside (below 7, above 10, or `inf` when there is no 4th place) are linear
  extrapolation and only a monotone index. It ignores promotion thresholds and assumes Houou-table opponents, so use it
  as a comparable strength index (relative to Mortal in the same match), not as a real Tenhou rating.
* Bootstrap: each wall gives one vector of per-instance means (equal number of instances per wall, so the mean of the
  walls = the mean over games). 2000 resamples of the walls, percentile 95% CI (nearest-rank for stable dan, keeping resamples without 4th places: an unbounded upper end is
  reported as unbounded, a resample with an undefined value makes the interval unavailable). With **one wall** there
  is no interval and nothing is marked significant. `report.json` is strict JSON (`NaN` / `inf` -> `null`,
  `allow_nan=False`). `diff["a - b"]` = bootstrap of the
  per-wall difference (paired). Significance = CI excludes 0.
* `required_walls(sigma, half_width)` = `ceil((1.96 sigma / half_width)^2)`.

## How many games for a CI width

Per-wall standard deviation measured with two **random** agents (600 walls; real, stronger players have a similar order
of magnitude, re-measure from your own report: `sigma = CI half-width * sqrt(walls) / 1.96`):

| format | metric | sd of per-wall difference (a - b) |
|---|---|---|
| 1v3 | avg rank | 0.61 |
| 1v3 | avg pts (Houou) | 44 |
| 1v3 | 1st rate / 4th rate | 0.27 / 0.21 |
| 2v2 | avg rank | 0.69 |
| 2v2 | avg pts | 54 |

Games = walls x seatings (4 for 1v3, 2 for 2v2). For a 95% CI half-width `h` on the 1v3 avg-rank difference:

| h (avg rank) | walls | games (1v3) |
|---|---|---|
| 0.10 | 144 | 576 |
| 0.05 | 576 | 2300 |
| 0.03 | 1600 | 6400 |
| 0.02 | 3600 | 14400 |

Rule of thumb: half-width ~ `1.2 / sqrt(walls)` in avg rank, ~`86 / sqrt(walls)` Houou points (1v3). With 2v2 every
agent gets two seats per game, but there are only 2 seatings per wall, so the same number of walls is about as good per
wall and half as many games.

## Throughput

Measured on CPU (Windows, 16-core box, torch 4 threads, VecEnv 4 threads, random-init `tiny` preset, 1v3 vs random,
48 games = 12 walls, no GPU): 132 decisions/s overall (all four seats), 33 model decisions/s for ModelAgent (12k model
rows, 1204 forward batches of ~10 sequences of ~1000 tokens; 99.9% of the agent time is the forward pass, the token
export is 0.5 s), 0.13 games/s. Random-vs-random on the same machine (2 VecEnv threads) runs ~52 games/s, so the env
is not the limit. The GPU should be far faster; increase `--slots` so each poll carries large batches (the number
of model rows per poll is ~ slots x seats of ours). Mortal on CPU is slower still.

## Reproducibility of sampled play

Greedy play is deterministic. With `--sample`, each agent draws from one CPU generator in poll / batch order, so a
sampled run reproduces only for the same schedule (slot count, wall list, agents, device); changing `--slots` or the
schedule changes which rows share a poll and therefore the draws. Sampled ids are kept on the CPU.

## Runner checks

`play_match` rejects non-integer (float, bool) answers and ids outside `-1, 0..63` before narrowing to int16, then
checks ownership (exactly one agent per row) and the engine mask. `on_poll(poll, actions)` receives a read-only copy.
