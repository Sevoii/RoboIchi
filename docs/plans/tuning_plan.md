# Speed + proxy sweep plan (v1, 2026-12-06)

Goal before any long or rented pretraining run: (S) make training use the 3060 better, (T) tune the main
hyperparameters on the `proxy` preset. Roles: coder/runner = Sonnet subagent, reviewer = Codex (herdr), coordinator =
Claude. Branch `wp/tuning`, worktree `../RoboIchi-wt/tuning`. Same clean-room and PyTorch-built-ins rules as
`model_plan.md`. One GPU: never run two GPU jobs at once.

Baseline (from M7): base ~21k tok/s (~5 TFLOPS achieved, ~20% of the card), proxy ~75k tok/s, both bf16, no compile.

## S. Speed (target: base >= 1.5x without changing the math)
1. Profile one base and one proxy step (`torch.profiler`, CUDA time by op, CPU gaps): report where time goes
   (attention, MoE dispatch/gather, FFN matmuls, embedding MLPs, loss/aux heads, optimizer, host syncs, data waits).
2. Fix what the profile shows. Candidates, in rough order of expected value:
   - remove host syncs in the step (`.item()`, `.tolist()`, boolean-mask indexing that forces sync, Python loops over
     experts with data-dependent sizes); keep logging scalars on-device and fetch once per log interval;
   - fused/foreach optimizers (AdamW `fused=True`), `non_blocking` H2D copies from pinned memory;
   - MoE dispatch: sort-based dispatch with a single gather/scatter per block, capacity-free; avoid recomputing
     routing work on loops beyond what the design requires;
   - shapes friendly to tensor cores (multiples of 64), `torch.backends.cuda.matmul.allow_tf32`, SDPA kernel check;
   - `torch.compile`: **Triton is not installed on this Windows venv**, so inductor GPU codegen is unavailable. Try
     only backends that work without Triton (e.g. CUDA graphs on a static-shape path if feasible); do NOT pip install
     anything — report the expected gain from Triton (`triton-windows`) as an option for the user to decide.
3. Every change must keep the 25 tests passing and give identical (or within bf16 noise) losses on a fixed batch;
   add a regression test where the change is non-trivial. Report before/after tokens/s and peak memory for proxy and
   base (base at ~16k tok/batch and the best batch size found).

## M. MoE health (same branch, after S)
- Monitoring: per core block, per-expert token fraction (train, every log interval; val at eval), router entropy
  (mean per-token and of the mean distribution), max/min share; warning in the log when any expert < 2% share.
- Option `moe.balance = "loss" | "bias"` (default "loss" = current Switch loss + z-loss). "bias" = auxiliary-loss-free
  balancing: a non-learned per-expert bias added to router logits for top-1 *selection only* (not to the gate
  weight), updated after each optimizer step by `b_i += u * sign(mean_load - load_i)` (u ~ 1e-3, config); z-loss kept;
  Switch loss weight 0 in this mode. Bias is part of the checkpoint and of forced-id/routing-replay semantics
  (selection with forced ids ignores the bias).
- Router jitter: optional multiplicative noise on router input during the first `moe.jitter_steps` (default 0 = off).
- Dead-expert revival: optional; after warmup, an expert with < `moe.revive_below` share (default 0 = off) over the
  last log window gets its weights copied from the busiest expert of the same block plus small noise; logged.
- Tests: bias update direction and balance on a skewed synthetic router; bias not applied to gates; checkpoint
  round-trip of bias; revival copies weights and is logged; monitoring keys present.

## T. Proxy sweeps (after S is merged)
- Each run: `proxy` preset, fixed **100M training tokens** (~20-25 min), same seed, same fixed val subset, eval every
  ~10M tokens. Selection metric: weighted policy NLL on val at the end (tie-break: weighted accuracy, hard-class
  accuracy). Also record tokens/s, expert balance, any instability (loss spikes, skipped steps).
- Coordinate descent, one axis at a time, carrying the best value forward:
  1. LR: scale Muon LR and AdamW LR together by {0.5, 1, 2, 4} x current (4 runs).
  2. tokens per optimizer step: {65k, 131k, 262k} (2 new runs).
  3. Aux loss weight multiplier (all aux heads together): {0, 0.5, 1, 2} x current (3 new runs).
  3b. MoE specialization arm (replaces the plain balancing arm; run after `wp/moespec` merges), at the chosen LR,
      ~5 runs: baseline; router on AdamW without weight decay; w_lb 0.001; `moe.balance="bias"` (u=0.02); best
      combination. Select on val NLL, then per-token router entropy, MI(expert; token kind / decision class).
      Motivation: at LR 4x per-token router entropy ~1.9-1.97 of max 2.08 (near-uniform) vs 1.6 at 1x.
  4. Warmup length and final LR fraction only if 1-3 show instability (optional, <= 2 runs).
- Then a short **base transfer check**: 2 runs of ~30 min at the chosen LR and 0.5x of it, to confirm the proxy LR
  transfers (Muon LR is roughly width-independent, but verify).
- Deliverable: `docs/plans/tuning_results.md` (table per run: config delta, final val NLL/acc, tokens/s, notes; one
  plot-free summary), recommended `configs/base.toml` values, committed config update.
Estimated GPU time: ~9-11 proxy runs x ~22 min + 2 x 30 min base ~= 4.5-5 h.

## Progress
- 2026-12-06: plan v1.
- 2026-12-06: S+M done (Sonnet). GPU already ~96% busy on base (~12-13 TFLOPS, ~50% of matmul peak); grouped-GEMM
  MoE + sync-free logging: proxy 74.7k -> 81.3k tok/s, base 23.1k -> 24.2k (16k tok/batch, 6.9 GB). Triton/inductor
  est. +25-35% base (user decision). Day limits (below-normal priority, 4 threads, 4 workers) cost ~0. Bias balancing
  needs u ~0.01-0.02 (1e-3 too slow from the skewed init). Codex review: 2 high (empty-expert Muon updates, bias on
  skipped steps) + mediums fixed; 45 tests pass on GPU. Merged to master. Next: T sweeps (daytime limits).
- 2026-12-06: T sweeps done (Sonnet runner on Windows, then coordinator in WSL). Full tables: `tuning_results.md`.
  - **Proxy:**
    - LR 4e-3 (4x; bracketed by 8x).
    - 32k tokens/step best at the 100M-token budget (65k within 0.02).
    - aux x2 (within noise of x1; x0 is clearly worse).
  - **Base transfer:** LR 2e-3 best (1e-3 0.675, 2e-3 0.625, 4e-3 0.637 NLL at 42.6M tokens), so the proxy LR does not fully transfer.
  - **MoE arm** (router on AdamW, w_lb 0.001, bias balancing, b+d): all tie on NLL (within 0.002).
    - Specialization moves only modestly.
    - Root cause: the softmax top-1 gate (~0.16) scales the routed expert down next to an equal-size shared expert.
  - **Platform:** moved to WSL Ubuntu for torch.compile (+35% proxy, +23% base; losses identical), see `docs/wsl_setup.md`.
- 2026-12-06: plan step 3c (gate / fine-grained experts).
  - Branch `wp/moegate` (Sonnet; Codex review): `moe_gate` sigmoid / sigmoid_norm, `moe_top_k`, `moe_route_scale`, `moe_expert_div`. The shared expert is kept at full size (user: it holds general knowledge).
  - Runs: `gate_a` = 8 experts, top-1, sigmoid; `gate_b` = 32 experts, top-4, sigmoid_norm, div 4. Both with bias balancing, router on AdamW with wd 0, w_z 1e-4.
  - Then: update configs, then the Mortal-vs-ours human-agreement benchmark.
- 2026-12-06 (night): gate results (`tuning_results.md` §6).
  - `gate_b` is the best run so far: NLL 0.5424 vs 0.5494, well balanced, highest MI with decision class. It costs 37% throughput (72k vs 114k tok/s).
  - `gate_a` collapsed to about 4 of 8 experts per block, with NLL unchanged.
  - The Codex review requested changes (sigmoid underflow, resume config check, plus low items). The fixes are with the Sonnet coder.
  - Open: whether gate_b's quality is worth the speed cost, given the dispatch is not yet optimised for 32 narrow experts.
- 2026-12-07: `wp/moegate` merged (`baf0023`, Codex approved after 4 rounds).
  - User asked to speed gate_b up.
  - The profile showed serial per-expert Muon taking about 54% of GPU time.
  - `BatchedMuon` (`wp/muonbatch`, Codex approved after 2 rounds) merged as `9afb96b` and is the default. Compiled proxy: moe_d +8–20%, gate_b +24%.
  - gate_b is still about 25% slower than moe_d with the same optimizer. The remaining cost is the grouped expert compute (many small matmuls).
- 2026-12-07: user: "speed up everything as much as you can", and all checkpoints in safetensors.
  - **Speed pass.** It is split into stages, one GPU benchmarker at a time.
    1. `wp/expertfast`: stacked expert params with no per-call weight stack, 3-D params in BatchedMuon, and a padded-bmm vs `_grouped_mm` comparison. On sm86, `_grouped_mm` likely falls back to per-group mm.
    2. Then profile base end to end: attention, embedding MLPs, heads, eval overhead, compile warmup, data loading.
  - **Checkpoints, done.** Merged as `acc2125` after 4 Codex rounds; the format is in `docs/checkpoints.md`. In WSL on CPU: 189 passed, 11 skipped.
    - Saves are immutable `ckpt_<step>_<attempts>/` generations.
    - Each holds `model.safetensors`, `train_state.safetensors` and a strict-JSON sidecar.
    - The best model is a `best_<step>/` export behind a `best.json` pointer.
    - Resume checks config compatibility, and skips corrupt checkpoints.
    - `requirements.txt` (an old UTF-16 pip freeze) is not updated. The WSL package list in `docs/wsl_setup.md` is the maintained one.
  - **Checkpoints, original plan.** `wp/ckpt` moves checkpoints to safetensors. Weights and training-state tensors go in safetensors files, with non-tensor state in a JSON sidecar. There is a one-off converter for old `.pt` files.
- 2026-12-07: **decision (user): gate_b is the main architecture going forward.**
  - It has 32 experts at width/4, top-4, a `sigmoid_norm` gate and bias balancing (u 0.02), with the router on AdamW at wd 0 and w_z 1e-4. The shared expert stays full size.
  - Speed work and benchmarks now target gate_b only. moe_d and moe_e are dropped from comparisons.
- 2026-12-07: user decisions.
  - The run size is decided after the gate_b speed benchmarks.
  - A short gate_b check on the base preset is approved.
  - master was pushed.
  - **The Mortal comparison is head-to-head play**, our model vs Mortal in our `riichienv_ext` VecEnv (RiichiEnv core), in duplicate format.
    - This replaces the human-agreement replay as the primary benchmark.
    - Branch `wp/arena`: an Apache `roboichi/arena/` (ModelAgent, multi-agent duplicate runner, stats) plus an AGPL `roboichi/agents/head_to_head.py` glue.
    - libriichi gets built in WSL.
  - **EMA of weights and label smoothing (over legal actions)** get one proxy test each on gate_b (branch `wp/emals`).
  - Dropout and narrowing the decision weights are skipped for now.
- 2026-12-07 (night): `wp/emals`, `wp/arena` and `wp/expertfast` are merged, all Codex approved. libriichi is built in WSL.
  - gate_b results, all in `tuning_results.md`:
    - label smoothing gives no gain (§8);
    - EMA is neutral at the end of a run and helps mid-run (§8);
    - base gate_b is 0.0027 NLL better at equal cost (§9);
    - expertfast speed (§7).
  - The configs now hold gate_b and the tuned settings.
  - Next: the user decides the pretraining run size; then the first head-to-head vs Mortal once a trained checkpoint exists.
- 2026-12-07: user: a partial pretraining run first, 5 h at full resources; daytime limits again afterwards.
  - Run `base_gb_5h` in WSL: `configs/base.toml` (gate_b, LR 2e-3, 65,536 tokens/step, EMA 0.999).
  - Overrides: `max_steps=6500` (about 426M tokens, cosine to the end), eval and checkpoint every 500, `max_minutes=300` as a safety stop, `low_priority=false`, `torch_threads=8`.
  - Afterwards the default `[system]` limits apply again (below-normal priority, 4 threads).
  - Dan weighting: per-seat dan is in the shards (`g_dan`), and the dataset has an unused `extra_weights_fn` hook. Nothing weights by dan yet; it is an option for the full run.
- 2026-12-07: `base_gb_5h` done (4 h 38 min, 426M tokens). Val NLL 0.4822 raw, 0.4803 with EMA; acc_w 0.814. Details in `tuning_results.md` §10.
  - The best export is ready for the head-to-head against Mortal.
  - **Open:** gate_b expert balance at base size is weak (block 0 has an always-on expert and about 14 of 32 effective experts, and all biases drift up in lockstep). To investigate before the long run.
  - Daytime limits are back to the config defaults; nothing is running.
- 2026-12-08: user: build a proper dense core and train it for one epoch (the length planned for the main pretraining run).
  - Branch `wp/dense`: `model.core_ffn = "moe" | "dense"`. Dense core blocks are plain full-width SwiGLU blocks (same as prelude/coda), with no router, no routing stats and no lb/z losses. `configs/base.toml` and `configs/proxy.toml` default to dense; the sweep queue pins `core_ffn="moe"` for its MoE cases. A resume refuses moe↔dense; an old checkpoint without the key counts as moe. Codex review: dense core approved (`docs/reviews/DENSE_REVIEW.md`, gitignored).
  - `scripts/train_supervisor.sh` runs long jobs. Daytime (08:00–17:30) uses low priority and 4 threads; the rest uses full resources. Each window is one trainer launch with `max_minutes` up to the boundary, and the trainer checkpoints on timeout. After a crash (the torch.compile CUDA bug, §10.5) it resumes eager until a checkpoint passes the crashed step, then compiles again. Run dir, checkpoint and target come from `pretrain --probe`. Tested in WSL: window handoff, a kill before the first checkpoint, and a kill mid-run.
  - Smoke test on base dense: 43.2M params, about 33k tok/s compiled.
  - Run `base_dense_1ep`: `configs/base.toml` (dense core, LR 2e-3, 65,536 tokens/step, EMA 0.999), `max_steps=61035` (about 4.0B tokens, one epoch), eval every 1000, checkpoint every 500. Expected about 35–40 h.
  - Resume fix (user: "fix the resume"). Each crash restart replayed every batch of the epoch to reach the checkpoint's position: about 30 min at step 17.5k, growing linearly with the step. There are now three resume paths, tried in this order:
    1. **Per-worker loader cursors**, saved in the checkpoint as `loader_cursors`. Each worker restarts from its window's sample offset (`PretrainDataset.iter_from` skips whole games without reading them) with the bucket-shuffle RNG state restored. This takes seconds.
    2. **Placeholders**, for checkpoints without cursors. Workers still form the skipped batches but yield a tiny placeholder instead of collating and transferring them, about 1.7× faster than a full replay.
    3. **Full replay**, as before.

    Each path checks alignment and falls back to the next. Tests check that the stream after resume is identical to the uninterrupted one. Results are in `tuning_results.md` §10.6.
  - Also fixed: the supervisor crashed at launch under `set -u` when `NO_DAY` was unset. The live run had started before that commit, so it was not affected until the relaunch.
  - **Correction (2026-12-09): one epoch is about 21.6k steps, not 61,035.**
    - The 61,035-step plan came from 2.26M train games × about 1.8k tokens per game (the figure in `model_plan.md`), which is about 4.0B tokens, divided by 65,536 tokens per step.
    - Measured on the live config (`seat="random"`, `history_dropout=0.15`, 3,000 samples), a sample has 684 real tokens on average (median 702, none truncated at 2048). That makes an epoch 1.55B tokens, or 23.6k steps at exactly 65,536.
    - A step actually takes slightly more than its budget, because the micro-batch that crosses 65,536 tokens is kept whole. That gives about 21.6k steps per epoch.
    - The run finished its first data epoch at about step 21.6k. `max_steps=61035` is about 2.8 epochs.
- 2026-12-09: user: shorten pretraining to 2 data passes. At 02:45 the run was restarted from its step-25,000 checkpoint with `max_steps=43150` (2 × about 21,575 steps; it may end a few dozen steps either side of the exact epoch boundary). The restart needs `--allow-config-change`, because the trainer refuses to resume when `max_steps` differs from the checkpoint. The cosine schedule is computed from `max_steps`, so the LR multiplier dropped in one step from about 0.68 to 0.44 of peak, an effective step decay. The run keeps its name `base_dense_1ep`.
  - Since 20:52 on 12-08, 4 of the 6 crashes happened in eager mode (steps 19,130 and 24,280, and twice around step 19,000), so eager does not avoid the CUDA fault. It only runs slower for the hour after each crash.
  - User: use compiled, not eager. `scripts/train_supervisor.sh` now restarts a crashed launch from the latest checkpoint in the same mode; `EAGER_FALLBACK=1` restores the old eager fallback. Tested with a stub trainer that crashes three times: all three restarts were compiled, and the run finished. The live run moved onto it at the first checkpoint after 03:10 on 12-09; one more crash at 03:00 had put it in eager mode until then.
  - Neither the Q head nor the value heads train during pretraining (`w_q = 0`, and the data has no return targets). Their first training is the offline-RL stage (regimen report, Stage 2), which reuses the same 2.26M human games and needs no new data.
- 2026-12-09: `base_dense_1ep` finished at 2 passes (`tuning_results.md` §10.6). User: back to the drawing board. Sequences become one round each, with heads per decision type and a reworked round start. The design was workshopped with the user and written up in `round_format_plan.md`. It is implemented on branch `wp/rounds` (Sonnet subagents code, Luna reviews).
