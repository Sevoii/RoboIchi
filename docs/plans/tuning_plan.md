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
