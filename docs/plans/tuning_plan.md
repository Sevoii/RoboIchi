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

## T. Proxy sweeps (after S is merged)
- Each run: `proxy` preset, fixed **100M training tokens** (~20-25 min), same seed, same fixed val subset, eval every
  ~10M tokens. Selection metric: weighted policy NLL on val at the end (tie-break: weighted accuracy, hard-class
  accuracy). Also record tokens/s, expert balance, any instability (loss spikes, skipped steps).
- Coordinate descent, one axis at a time, carrying the best value forward:
  1. LR: scale Muon LR and AdamW LR together by {0.5, 1, 2, 4} x current (4 runs).
  2. tokens per optimizer step: {65k, 131k, 262k} (2 new runs).
  3. Aux loss weight multiplier (all aux heads together): {0, 0.5, 1, 2} x current (3 new runs).
  4. Warmup length and final LR fraction only if 1-3 show instability (optional, <= 2 runs).
- Then a short **base transfer check**: 2 runs of ~30 min at the chosen LR and 0.5x of it, to confirm the proxy LR
  transfers (Muon LR is roughly width-independent, but verify).
- Deliverable: `docs/plans/tuning_results.md` (table per run: config delta, final val NLL/acc, tokens/s, notes; one
  plot-free summary), recommended `configs/base.toml` values, committed config update.
Estimated GPU time: ~9-11 proxy runs x ~22 min + 2 x 30 min base ~= 4.5-5 h.

## Progress
- 2026-12-06: plan v1.
