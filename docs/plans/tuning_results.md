# Tuning results (2026-12-06)

Results of the T sweeps in `tuning_plan.md`, plus the base-model LR transfer check and the MoE specialization arm.

Per-run data:
- Windows runs: `runs/sweep_<name>/metrics.jsonl` and `runs/sweep_<name>.log` in the Windows repo.
- WSL runs: `~/RoboIchi/runs/...` inside WSL Ubuntu.

## Setup common to all runs

- **Fixed token budgets.** Proxy runs train on 100M tokens. Base runs train on about 42.6M tokens (650 steps of 65,536 tokens).
- **Fixed seed (0).** The val subset is fixed too: 16 eval batches of the val split, 83,967 decisions for the proxy and 48,292 for base.
- **Schedule.** Warmup is 10% of steps, then cosine decay to a final LR ratio of 0.1.
- **Day-time limits.** Below-normal priority (`nice` 10 on Linux), 4 torch threads and 4 loader workers.
- **Metrics.** "NLL" is the weighted policy NLL on val. "acc_w" is the weighted accuracy.
- **Platforms.**
  - Windows runs: eager mode, bf16, RTX 3060.
  - WSL runs: Ubuntu, `torch.compile` on. On a fixed batch the losses match eager to bf16 noise (see below).
- **Muon LR and AdamW LR are always scaled together.** "LR 4e-3" means `optim.lr_muon = optim.lr_adamw = 4e-3`. The old default was 1e-3.
- **Aux ×2.** It means all seven aux weights doubled (next_kind 0.1, next_actor 0.04, next_tile 0.04, tenpai 0.1, waits 0.1, shanten 0.1, outcome 0.1); `w_lb` and `w_z` are unchanged.

Column legend for the tables below:
- **w1 / w2**: accuracy on weight-1 and weight-2 decisions.
- **riichi / push / call / near**: accuracy within those decision classes.
- **ent**: per-token router entropy for the two core MoE blocks. The maximum for 8 experts is ln 8 = 2.08.

## 1. Proxy: learning rate

Tokens per step 131,072, aux ×1, Windows.

| Run | LR | NLL | acc_w | w1 | w2 | riichi | push | call | near | ent |
|---|---|---|---|---|---|---|---|---|---|---|
| lr0.5 | 5e-4 | 0.9768 | 0.668 | 0.621 | 0.682 | 0.586 | 0.457 | 0.874 | 0.639 | 1.82/1.82 |
| lr1 | 1e-3 | 0.7601 | 0.730 | 0.667 | 0.748 | 0.612 | 0.626 | 0.891 | 0.703 | 1.62/1.60 |
| lr2 | 2e-3 | 0.6503 | 0.762 | 0.689 | 0.782 | 0.644 | 0.697 | 0.902 | 0.744 | 1.66/1.70 |
| **lr4** | **4e-3** | **0.6130** | **0.771** | 0.697 | 0.792 | 0.658 | 0.710 | 0.906 | 0.757 | 1.97/1.90 |
| lr8 | 8e-3 | 0.6319 | 0.766 | 0.693 | 0.787 | 0.646 | 0.703 | 0.904 | 0.751 | 1.95/1.90 |

- The optimum is bracketed at 4e-3 (lr8 is worse).
- The higher the LR, the closer the router gets to uniform: entropy 1.6 at 1e-3, about 1.95 at 4e-3 and above.

## 2. Proxy: tokens per optimizer step

LR 4e-3, Windows.

| Run | Tokens/step | Steps | NLL | acc_w | Notes |
|---|---|---|---|---|---|
| tps262 | 262,144 | 381 | 0.7056 | 0.746 | |
| lr4 | 131,072 | 762 | 0.6130 | 0.771 | |
| tps65 | 65,536 | 1525 | 0.5729 | 0.783 | aux ×1 |
| **tps32** | **32,768** | **3051** | **0.5517** | **0.791** | aux ×2 (runner added this point after 65k won) |

- Smaller steps win at a fixed 100M-token budget. A fixed budget rewards more optimizer updates, so this likely does not transfer to long runs. Base was kept at 65k tokens/step (see §4).
- 32k sits at the edge of the swept range.

## 3. Proxy: aux-loss weight multiplier

LR 4e-3, 65,536 tokens/step, Windows.

| Run | Aux × | NLL | acc_w | riichi | push |
|---|---|---|---|---|---|
| aux0 | 0 | 0.5923 | 0.778 | 0.674 | 0.714 |
| aux0.5 | 0.5 | 0.5779 | 0.782 | 0.693 | 0.720 |
| tps65 | 1 | 0.5729 | 0.783 | 0.690 | 0.724 |
| **aux2** | **2** | **0.5703** | **0.784** | 0.710 | 0.725 |

- The aux heads help: dropping them costs about 0.02 NLL.
- ×2 beats ×1 by only 0.0026, which is likely within noise.
- ×2 was carried forward.

## 4. Base transfer check

Base preset (76M total / 43M active params), 65,536 tokens/step, 650 steps (about 42.6M tokens), aux ×2.

| Run | LR | Platform | NLL | acc_w | riichi | push | ent | gate mean | MI(kind) norm | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| base_lr1 | 1e-3 | WSL + compile | 0.6751 | 0.754 | 0.622 | 0.681 | 1.88/1.77 | 0.27/0.34 | 0.22/0.25 | 29.6k |
| **base_lr2** | **2e-3** | WSL + compile | **0.6248** | **0.768** | 0.668 | 0.707 | 2.04/2.03 | 0.17/0.19 | 0.12/0.16 | 29.7k |
| base_lr4 | 4e-3 | Windows eager | 0.6366 | 0.764 | 0.658 | 0.697 | 2.02/2.04 | – | – | 22.7k |

- **The proxy LR does not fully transfer.** Base is best at 2e-3, half the proxy optimum, and that optimum is bracketed by 1e-3 and 4e-3.
- **Recommended base LR is 2e-3** for both Muon and AdamW. Recheck it if the run length or tokens/step change a lot.
- **The 4e-3 run was stable:** max grad norm 3.9, no skipped steps.
- **base_lr4 val NLL every ~4.3M tokens:** 1.198, 1.087, 0.953, 0.848, 0.778, 0.730, 0.695, 0.670, 0.649, 0.637.
- **Lower LR gives a less uniform router:** higher gate mean and higher MI. This supports the view that a high LR flattens the router (§5).

## 5. MoE specialization arm

Proxy, LR 4e-3, 32,768 tokens/step, aux ×2, WSL + compile.

Metrics, per core block:
- `ent`: per-token router entropy (max 2.08).
- `MI(kind)`: MI(expert; token kind) / H(kind).
- `MI(dec)`: MI(expert; decision class) in nats.
- `gate`: mean gate value of the chosen expert.

| Run | Change vs baseline | NLL | acc_w | ent | MI(kind) | MI(dec) | gate |
|---|---|---|---|---|---|---|---|
| tps32 (Windows) | same config as moe_a, pre-merge code, eager | 0.5517 | 0.791 | 2.04/2.03 | – | – | – |
| moe_a | baseline (router on Muon, Switch balance loss w_lb 0.01, w_z 0.001) | 0.5504 | 0.791 | 2.04/2.04 | 0.15/0.15 | 0.08/0.11 | 0.16/0.16 |
| moe_b | router on AdamW, router wd 0 | 0.5507 | 0.792 | 2.02/1.98 | **0.25/0.21** | 0.04/0.32 | 0.18/0.20 |
| moe_c | w_lb 0.001 | 0.5508 | 0.791 | 2.05/1.98 | 0.17/0.20 | 0.17/0.10 | 0.16/0.19 |
| moe_d | bias balancing (u 0.02), no Switch loss | **0.5494** | **0.792** | 1.89/1.77 | 0.13/0.18 | 0.11/0.18 | 0.16/0.16 |
| moe_e | b + d | 0.5513 | 0.792 | **1.49/1.72** | 0.17/0.24 | 0.09/0.15 | 0.13/0.21 |

Findings:
- **The tps32 and moe_a runs agree to 0.0013 NLL** despite different platforms, code versions and compile. This is a rough measure of run-to-run noise.
- **NLL does not move.** All variants are within 0.002 NLL, which is noise.
- **Specialization moves only modestly.**
  - moe_b (router on AdamW) gives the highest MI with token kind.
  - Bias balancing (d, e) gives the sharpest routing.
- **Root cause: the gate.** The block computes `out = shared(x) + gate * routed(x)`, with gate = the chosen expert's softmax probability. The probability is about 1/8, and the measured gate mean is 0.13–0.21.
  - The routed expert enters at about 1/6 strength next to an equal-size, always-on shared expert.
  - The router learns only through that small gate value.
  - The Switch balance loss, z-loss and Muon's orthogonalized updates all push the router towards uniform.
- **This motivates the gate experiments (§6).**
  - The user wants the large shared expert kept, since it carries general mahjong knowledge.
  - Sigmoid gates and finer-grained experts are the levers to try.

## 6. Gate / fine-grained experts

Code is on branch `wp/moegate` (commit 9205e93) and is under Codex review.

New `ModelConfig` options, all defaults equal to the old behaviour:
- `moe_gate`: `softmax` | `sigmoid` | `sigmoid_norm`. `sigmoid_norm` normalizes over the chosen top-k and needs k ≥ 2, because with k = 1 the gate is identically 1 and the router gets no gradient.
- `moe_top_k`.
- `moe_route_scale`.
- `moe_expert_div`: routed expert width = shared width / div.

The selection bias is never applied to gate values. With k > 1, loads are normalized so fractions sum to 1.

Runs, using the same proxy settings as §5 plus bias balancing (u 0.02), router on AdamW with wd 0, and w_z 1e-4:
- `gate_a`: 8 experts, top-1, `sigmoid` gate.
- `gate_b`: 32 experts, top-4, `sigmoid_norm`, `moe_expert_div=4`. Active compute and total params equal 8 × top-1. The shared expert is unchanged.

Results (proxy, 100M tokens, WSL + compile):

| Run | NLL | acc_w | riichi | push | call | near | ent (tok) | ent (mean dist) | MI(kind) norm | MI(dec) | gate | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| moe_d (best §5) | 0.5494 | 0.792 | 0.717 | 0.736 | 0.918 | 0.786 | 1.89/1.77 | 1.92/1.85 | 0.13/0.18 | 0.11/0.18 | 0.16/0.16 | 112.8k |
| gate_a | 0.5515 | 0.790 | 0.715 | 0.730 | 0.918 | 0.783 | 0.16/0.38 | 0.40/0.60 | 0.32/0.34 | 0.06/0.11 | 0.09/0.22 | 114.7k |
| **gate_b** | **0.5424** | **0.795** | 0.725 | 0.735 | 0.922 | 0.789 | 2.32/2.52 | 3.21/3.31 | 0.13/0.14 | **0.29/0.37** | 1/k | 72.1k |

Notes on the columns:
- **Entropy maxima.** The maximum is ln 8 = 2.08 for gate_a and moe_d, and ln 32 = 3.47 for gate_b.
- **ent (mean dist).** This is the entropy of the average routing distribution, a load-balance measure.
- **MI(kind) norm.** It is divided by H(kind). The absolute MI(kind) is 0.39/0.44 for gate_b, against 0.26/0.35 for moe_d.
- **gate.** For gate_b it is always 1/k by construction (see the review note below).

Val NLL per eval (about every 10M tokens):

| Run | Val NLL per eval |
|---|---|
| gate_a | 1.018, 0.798, 0.711, 0.658, 0.627, 0.604, 0.583, 0.569, 0.557, 0.552, 0.552 |
| gate_b | 1.035, 0.785, 0.700, 0.651, 0.620, 0.595, 0.575, 0.560, 0.549, 0.542, 0.542 |
| moe_d | 1.031, 0.796, 0.706, 0.652, 0.626, 0.604, 0.581, 0.567, 0.556, 0.550, 0.549 |

Findings:
- **gate_b (32 fine-grained experts, top-4, sigmoid_norm) is the first MoE change that moves NLL.**
  - It is 0.007 better than the best §5 run. The run-to-run noise measured in §5 is about 0.0013.
  - Accuracy improves in every class.
  - It leads from about 20M tokens onward.
  - It is well balanced: the mean-distribution entropy is 3.2–3.3 of 3.47. Only a few experts fall below 0.5% slot share at times.
  - MI with decision class is the highest of any run, at 0.29/0.37 nats versus at most 0.18 before.
- **gate_b costs 37% of training throughput: 72k vs 114k tok/s.**
  - The cause is the grouped GEMM over 32 narrow experts and four times the slots.
  - At equal wall time it would see about 63% of the tokens, so the quality win must be weighed against speed.
  - The dispatch has not been optimised for this shape yet.
  - **Profile (2026-12-06, WSL, proxy, 32k tokens per step, bench_speed):**
    - tok/s by config:

      | Config | Eager | Compile |
      |---|---|---|
      | moe_d | 75.6k | – |
      | gate_b | 60.6k | 69.0k |

    - `Muon.step` takes about 54% of GPU time per step: about 3,400 small `mm` calls.
    - Cause: experts are separate `nn.Linear` modules, so torch's Muon runs Newton–Schulz serially for each of the 32×3×2 = 192 expert matrices.
    - Fix: `BatchedMuon` (`wp/muonbatch`, c80bb92) stacks same-shape matrices into one batched Newton–Schulz. Parameters match torch's Muon in tests, and the fixed-batch losses are identical.
      - Optimizer step alone (synthetic, 200 matrices): 122.7 ms → 12.0 ms.
      - End to end (WSL, proxy, compile, 32k tokens per step, 20 steps, two repeats each, tok/s):

        | Config | torch Muon | BatchedMuon | Gain |
        |---|---|---|---|
        | moe_d (8 experts) | 103–104k | 124–125k | +20% |
        | gate_b (32 experts, top-4) | 76–77k | 92–96k | +24% |

      - gate_b is now 25% slower than moe_d on the same optimizer. Against the old moe_d speed it is only 10% slower.
      - In the profile, `BatchedMuon.step` is now 13 ms (1.7% of GPU time).
      - The remaining gap is the expert compute: about 2,600 small `mm` calls plus `index_add_` / `gather` in the grouped dispatch.
    - Base (8 experts) gains only about 1% eager, since its 3.3 s step dwarfs the about 35 ms saved.
    - **Codex review (2 rounds) and merge.** Merged to master as `9afb96b`; it is now the default (`optim.muon_impl="batched"`; `"torch"` keeps the serial path). After the review fixes:
      - Non-fp32 params with Nesterov off use torch's own step, for exact bf16 buffer parity.
      - Workspace is chunked at `optim.muon_workspace_mib` = 16. On base, the optimizer step peaks at +50 MiB, against +28 MiB for torch and +174 MiB unchunked. End-to-end peak is unchanged at 7.1 GB.
      - Validation runs before any state mutation.
      - There are 36 optimizer tests. In WSL: 158 passed, 1 skipped.
      - A post-fix re-run measured +8–10% on 8-expert proxy compile. The pre-fix pair above showed +20%. Session-to-session variance is about 10%.
    - Absolute tok/s varies by about 10% between sessions on this card, so compare only within a table.
- **gate_a (8 experts, top-1, plain sigmoid) collapsed.**
  - Per-token entropy is 0.16/0.38 and mean-distribution entropy is 0.40/0.60.
  - Four of eight experts in each block are nearly unused. The log warned 34 times.
  - Bias balancing (u 0.02) could not hold the load, because sigmoid logits are unnormalised and can outrun the bias.
  - NLL was unhurt (0.5515), which again suggests the shared expert carries most of the work at this size.
  - Plain sigmoid top-1 is not recommended.
- **Codex review of `wp/moegate`** requested changes:
  - sigmoid underflow to NaN at extreme logits;
  - resume with a different routing config;
  - legacy width floor;
  - slot-share vs token-share threshold units;
  - one-hot memory;
  - test gaps.

  The first two did not affect these runs: no NaNs or resumes occurred.
  - All findings were fixed over four review rounds. Codex approved `8cf1c8d`, and it was merged to master as `baf0023`.
  - Later rounds added: ranking by logits for saturated sigmoid selection, integer load counts, config type validation, and skipping entropy work on reuse passes.
  - With default settings, fixed-batch losses match pre-merge master to about 1e-6.
  - In WSL with the GPU: 122 tests pass, 1 skipped.

## Recommended settings so far

| Setting | Proxy (100M-token regime) | Base |
|---|---|---|
| lr_muon = lr_adamw | 4e-3 | **2e-3** |
| tokens per step | 32,768 | 65,536 (larger is likely better for long runs; not swept on base) |
| aux weights | ×2 | ×2 |
| warmup | 10% of steps | 10% of steps |
| MoE | **gate_b** (decided 2026-12-07: main architecture going forward) | gate_b (base check §9) |
| torch.compile | on (WSL) | on (WSL) |

- No instability appeared on any axis, so the optional warmup / final-LR axis (plan step 4) was skipped.
- `configs/proxy.toml` and `configs/base.toml` hold these settings plus the gate_b MoE settings, as of commit 3c05724.
- Base also turns on EMA (0.999).
- Label smoothing stays off (§8).

## Speed (RTX 3060)

Same code and settings in each comparison:

| Setting | Windows eager | WSL eager | WSL + `torch.compile` |
|---|---|---|---|
| proxy, 32k tok/batch, train tok/s | 80.8k | – | 108.8k (bench), about 113k in runs |
| base, 16k tok/batch, train tok/s | 23.0–24.2k | 23.0k | 28.3k (bench), about 29.7k in runs |
| base peak memory | 7.1 GB | 7.1 GB | 6.2 GB |

- The fixed-batch loss check was eager vs compile in WSL with `scripts/bench_speed.py --losses`. Every loss term and the grad norm agree to about 1e-6 relative.
- No recompiles appeared in the logs.
- A 100M-token proxy run still takes 22–25 min wall time, because of 10 eval passes and compile warmup.

GPU time used so far:
- About 4.5 h on Windows: 11 proxy runs plus base_lr4.
- About 3 h in WSL: 2 base runs plus 5 MoE runs.
- About 1.3 h in WSL: gate_a and gate_b (gate_b took 42 min wall time).

## 7. gate_b speed: stacked experts (`wp/expertfast`)

Setup: WSL, `torch.compile` on, BatchedMuon, gate_b flags, `scripts/bench_speed.py`. Runs are paired in the same session, run twice each, master vs branch.

| Preset | master tok/s | branch tok/s | Mean gain | Peak memory |
|---|---|---|---|---|
| proxy, 32k tokens/batch | 86.1k / 91.6k | 99.5k / 93.6k | +9% | 4.22 GB, both |
| base, 16k tokens/batch, 65k tokens/step | 24.8k / 25.8k | 27.4k / 26.6k | +7% | 7.0 GB, both |

What the branch changes:
- Routed experts are stored as stacked `[E, ·, ·]` parameters, so there is no per-call `torch.stack`.
- Dispatch and gather use custom autograd functions with no atomic `index_add_`.
- BatchedMuon orthogonalises 3-D params per expert slice.

Profile findings:
- On sm86, `torch._grouped_mm` falls back to one `mm` per expert.
- In the MoE-block microbench, gate_b drops from 59.5 ms to 45.6 ms (grouped path) and 37.5 ms (padded path).

Correctness:
- With master's weights loaded (old keys through the load hook), all paths give master's losses to within 1e-5.
- The seeded init is not bit-identical to the old layout.

Padded `bmm` path (`model.moe_impl="padded"`):
- Its capacity is data-dependent. Under compile this caused a graph break that left it at 79–82k tok/s, slower than grouped.
- With `TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1` it is pathological: 1.6k tok/s, 28 s per step, 7 GB.
- It is kept as an opt-in, and `auto` = grouped.

## 8. gate_b: label smoothing and EMA (proxy, 100M tokens)

Same settings as `gate_b` in §6: `scripts/sweep_queue.sh gate_b_ls gate_b_ema`, run at night (`NIGHT=1`), on master at 982110a. That is pre-expertfast code, with BatchedMuon.

| Run | Change | NLL | acc_w | riichi | push | call | near | tok/s |
|---|---|---|---|---|---|---|---|---|
| gate_b (§6) | – | **0.5424** | 0.7946 | 0.725 | 0.735 | 0.922 | 0.789 | 72.1k (torch Muon) |
| gate_b_ls | `loss.label_smoothing=0.1` (legal actions) | 0.5961 | 0.7949 | 0.728 | 0.736 | 0.921 | 0.790 | 98.1k |
| gate_b_ema | `train.ema_decay=0.998` | 0.5432 (raw) / **0.5428 (EMA)** | 0.7939 / 0.7935 | | | | | |

Val NLL per eval, raw vs EMA:

| Step | Raw | EMA |
|---|---|---|
| 1220 | 0.650 | 0.692 |
| 1525 | 0.620 | 0.629 |
| 1830 | 0.599 | 0.595 |
| 2135 | 0.575 | 0.573 |
| 2440 | 0.562 | 0.559 |
| 2745 | 0.550 | 0.549 |
| 3051 | 0.543 | 0.543 |

Findings:
- **Label smoothing: no accuracy gain.** All differences are 0.003 or less, within noise. Smoothing makes the model deliberately less confident, so the human-action NLL is 0.054 worse. That hurts a KL-to-human RL anchor. **Not recommended; keep `label_smoothing = 0`.**
- **EMA: neutral at the end of a cosine run, better mid-run.**
  - It is 0.002–0.003 better from about 60% of the run onward. The two converge as the LR decays to 0.1×, because the decay already averages.
  - The gate_b_ema raw run matches gate_b to 0.0008, which is within noise.
  - **Recommended for the long run.** It is cheap (one fp32 weight copy). It gives better intermediate checkpoints, and it matters more with a WSD or long-plateau schedule. Use a decay of about 0.999 for a run with many more steps.
- Label smoothing and EMA are not combined.

## 9. Base check: gate_b vs 8-expert softmax top-1

Same setup as §4: base preset, LR 2e-3, 65,536 tokens/step, 650 steps (about 42.6M tokens), aux ×2. Run at night on pre-expertfast code.

| Run | MoE | NLL | acc_w | riichi | push | call | near | ent | tok/s |
|---|---|---|---|---|---|---|---|---|---|
| base_lr2 (§4) | 8 experts, softmax top-1, Switch loss | 0.6248 | 0.768 | 0.668 | 0.707 | 0.914 | 0.753 | 2.04/2.03 (max 2.08) | 29.7k |
| base_gate_b | gate_b | **0.6221** | 0.768 | 0.667 | 0.706 | 0.913 | 0.753 | 2.22/2.09 (max 3.47) | 27.3k |

Findings:
- **gate_b is 0.0027 NLL better on base, against 0.007 on proxy.**
  - That is about twice the measured noise (0.0013), so it is a small, plausible gain; accuracy is equal.
  - On proxy the gap grew with training: it led from about 20M tokens and widened afterwards. This base run is only 42.6M tokens, so the long-run gap is still unknown.
- **Speed at base cost:**
  - gate_b on pre-expertfast code is 8% slower than the old MoE (27.3k vs 29.7k tok/s).
  - expertfast adds about 7% on base, which roughly cancels that.
  - So at base size gate_b costs about the same as the old MoE.
- **End-to-end smoke test after all merges** (master 3c05724, `configs/proxy.toml`, 60 steps, WSL): 118–134k tok/s on proxy. The original gate_b run did 72k.
- **Tests:** in WSL with the GPU, 293 passed and 5 skipped across `tests/model`, `tests/data`, `tests/train` and `tests/arena`.

## 10. First partial pretraining run: `base_gb_5h` (2026-12-07)

Setup: `configs/base.toml` (gate_b; LR 2e-3; 65,536 tokens/step; EMA 0.999 from step 0; aux ×2), 6,500 steps (426M tokens, cosine to the end), full resources (`low_priority=false`, 8 threads), WSL, code 3c05724. Wall time 4 h 38 min (05:05–09:42), including compile and 13 evals. Median 29.9k tok/s, peak memory 7.3 GB.

| step | tokens | val NLL (raw) | acc_w | val NLL (EMA) | acc_w (EMA) |
|---|---|---|---|---|---|
| 1000 | 66M | 0.6204 | 0.769 | 0.9100 | 0.694 |
| 2000 | 131M | 0.5581 | 0.789 | 0.5761 | 0.790 |
| 3000 | 197M | 0.5305 | 0.799 | 0.5169 | 0.805 |
| 4000 | 262M | 0.5097 | 0.805 | 0.4976 | 0.810 |
| 5000 | 328M | 0.4968 | 0.809 | 0.4888 | 0.812 |
| 6000 | 393M | 0.4840 | 0.813 | 0.4825 | 0.813 |
| 6500 | 426M | **0.4822** | 0.813 | **0.4803** | **0.814** |

At step 6500, raw weights: riichi 0.783, push/fold 0.757, call 0.935. EMA weights: riichi 0.777, push/fold 0.758, call 0.935.

- **Best export:** `best_00006500` holds the EMA weights. In WSL it is at `~/RoboIchi/runs/base_gb_5h/`, and it is the first checkpoint ready for the head-to-head against Mortal.
- **Still improving at the end:** NLL kept falling through the cosine decay.
- **EMA:**
  - With decay 0.999 started at step 0, the EMA model lags badly early on: 0.91 vs 0.62 at step 1000.
  - It overtakes the raw weights from step 2500 and ends 0.002 better.
  - For runs this short, `ema_start_step` of about 1000 would make the early evals useful.

**Open issue: expert balance at base size.** Bias balancing does not keep the routed experts even here:

| run | block 0 effective experts (of 32) | block 1 effective experts (of 32) |
|---|---|---|
| proxy gate_b at the end | 29.8 | 19.9 |
| this run at step 1000 | 12.5 | 19.5 |
| this run at step 3000 | 8.9 | 20.9 |
| this run at step 6500 | 14.3 | 19.2 |

Effective experts = exp(entropy of the train slot shares).

- **What the shares show:**
  - In block 0, one expert takes a 0.25 slot share, which means every token picks it.
  - In block 1, two experts take about 0.19 each, which also happened on proxy.
  - Several experts are near zero: 5 in block 0 and 3 in block 1 on val at the end.
- **What the biases show:**
  - In all three kept checkpoints (5500–6500), all route biases rise together, about +0.019 per step. Their spread stays at exactly 0.520.
  - So nearly every expert reads as below target on nearly every step, yet the hot experts stay hot.
- **Status:** the cause is not found yet. Candidates:
  - the sign rule against saturated sigmoid scores;
  - which load the update sees (per-core shares with `n_loops=3`, gradient accumulation);
  - a balance definition that differs between logging and update.
- **Impact:** NLL still improves well, but part of the routed capacity is unused. This should be fixed before the long run.

### 10.1 Diagnosis: the balancing bias drowns out saturated sigmoid scores (2026-12-07)

**Cause.** In "bias" mode, selection is `sigmoid(logit) + route_bias`, so the bias is added in probability space. On the base model, most router logits are strongly negative:

| core block | logit mean ± std | scores < 0.001 | median gap, 4th vs 5th score of a token |
|---|---|---|---|
| 0 | −8.4 ± 4.2 | 75% | 0.0010 |
| 1 | −5.7 ± 2.6 | 25% | 0.0086 |

Measured on `ckpt_00006500`, one val batch.

How this produces the imbalance:
- **The bias decides the last slots.** Each token has a few experts with real scores. Its remaining top-4 slots are filled from experts whose scores are all about 0, so there only the bias decides.
- **The bias step is too large.** Each step moves the bias by u = 0.02, which is 20× the typical score gap in block 0.
- **Herding.** The expert with the highest bias takes the filler slot of almost every token, which is a 0.25 slot share. Its bias then drops and the next expert takes over.
- **The logs match.** The hot expert changes every few steps, and all biases drift up together (most experts are below target on any given step).
- **Averaged over many steps, load looks balanced.** Per step it is not, and filler slots get gates of about 0, so those experts receive almost no gradient.
- **Proxy was mostly spared.** Its logits are less saturated, so the effect is milder there: block 1 still had two hot experts.

**Offline check.** The router logits of one val batch were frozen, and the sign-rule update was simulated for 3000 steps, each step on 8192 random tokens from half the batch. The final bias was then tested on the other half.

| block | selection | u | per-step max share | per-step effective experts | held-out effective experts |
|---|---|---|---|---|---|
| 0 | score + bias (current) | 0.02 | 0.201 | 12.7 | 18.1 |
| 0 | score + bias | 0.001 | 0.153 | 19.6 | 20.5 |
| 0 | **logit + bias** | 0.02 | **0.041** | **31.8** | **30.1** |
| 0 | logit + bias | 0.1 | 0.061 | 30.0 | 29.4 |
| 1 | score + bias (current) | 0.02 | 0.164 | 20.9 | 24.5 |
| 1 | score + bias | 0.001 | 0.081 | 28.2 | 28.9 |
| 1 | **logit + bias** | 0.02 | **0.038** | **31.9** | **30.5** |
| 1 | logit + bias | 0.1 | 0.059 | 30.4 | 30.3 |

What the check shows:
- The current rule reproduces the training logs: per-step max share 0.20, about 13 effective experts in block 0.
- A smaller u in score space does not fix it, because the saturated scores still tie.
- Adding the bias to the logits balances every step at the same u. Sigmoid is monotone, so logit + bias ranks the same way as multiplying the sigmoid odds. The gates stay unbiased.
- Caveat: the router is frozen in this check. In training it adapts, so a real run must confirm the result.

**Proposed fix.**
- A `model.moe_bias_space = "score" | "logit"` option.
  - `moe.bias_update` (u) is in the units of the chosen selection space. In logit space, 0.02 scales the ranking odds by about 1.02 per step.
  - Resuming is blocked only when the effective space changes: sigmoid gates with bias balancing.
  - "score" keeps today's behaviour for old checkpoints.
  - The gate_b configs switch to "logit".
  - Resuming with a different value is a config change.
- Validate with one proxy run (against gate_b's 0.5424) and one base check of 650 steps (against base gate_b's 0.6221), watching per-step effective experts.

### 10.2 Validation of `model.moe_bias_space = "logit"` (2026-12-07, branch `wp/biasspace`)

Setup:
- Daytime limits, WSL, compile on.
- Proxy runs (`gb_score`, `gb_logit`): the gate_b sweep settings, 100M tokens, same seed. The only difference is the bias space.
- Base run (`base_gb_logit`): 650 steps, LR 2e-3, 65,536 tokens/step, no EMA. It is compared with `base_gate_b` (§9), which ran on pre-expertfast code; the init is the same after the fix in 93014ea.
- Balance columns are measured over the last 20% of training steps; val columns at the last eval.

| run | val NLL | acc_w | tok/s | per-step effective experts, block 0 / 1 (worst) | per-step max share | dead experts per step | val effective experts | val experts < 0.5% |
|---|---|---|---|---|---|---|---|---|
| proxy, score (control) | **0.5442** | 0.7932 | 109.0k | 25.4 (18.5) / 25.5 (18.7) | 0.12 | 0.3 / 0.4 | 19.8 / 29.0 | 3 / 0 |
| proxy, **logit** | 0.5446 | 0.7940 | 109.2k | **31.9 (31.8) / 32.0 (31.9)** | **0.037** | **0 / 0** | **32.0 / 32.0** | **0 / 0** |
| base, score (`base_gate_b`, §9) | **0.6221** | 0.7682 | 27.3k | 24.0 (17.3) / 23.7 (16.4) | 0.12–0.13 | 0.5 / 1.5 | 29.2 / 22.0 | 0 / 2 |
| base, **logit** | 0.6242 | 0.7688 | 29.5k | **30.0 (28.3) / 31.9 (31.7)** | 0.07 / 0.04 | 0.5 / 0 | **31.9 / 32.0** | **0 / 0** |
| base 5 h, score (§10, steps 5200–6500) | — | — | 29.9k | 15.2 (7.2) / 23.6 (17.4) | 0.19 / 0.14 | 7.5 / 1.2 | 22.4 / 26.9 | 5 / 2 |

Findings:
- **The fix works mechanically.** Per-step balance is near perfect, herding is gone, and no expert dies, on both proxy and base.
- **NLL is unchanged at these budgets.**
  - Proxy: +0.0004, within the 0.0013 noise.
  - Base: +0.0021 against a run on older code, about 1.6× noise; accuracy is equal.
  - So the imbalance was not costing quality at 42–100M tokens.
- **Speed is unchanged.** The base tok/s difference comes from the code version (expertfast), not the routing.
- **The bias now does real work.**
  - At the end, logit-space biases span 4–12 logits (std 0.8–2.5). Score-space biases spanned 0.12–0.16.
  - In other words, the router's own preferences are concentrated, and the bias overrides them to spread the load.
  - The gates stay unbiased, so the preferred experts still carry most of the output. On base block 0, the mean top gate is 0.73 and the router entropy of the mean distribution is 2.04 of 3.47.
  - Every expert now gets tokens and gradients each step. That may matter more for long runs and for RL fine-tuning than these short runs can show.
- **Tests:** in WSL with the GPU, 304 passed and 5 skipped. Codex approved, with three low notes, all fixed in 30c85fa.
- **Recommendation:** use `"logit"` for new gate_b runs. It is free, removes a pathology and keeps every expert trained. The quality case beyond that is unproven.
  - It cannot be switched on mid-run: resuming the 5 h checkpoint needs `"score"`.

### 10.3 Step back: is per-step expert balance the right target? (2026-12-07)

**Routing ablations (eval only).** Each checkpoint was evaluated on 24 val batches in four modes:
- *normal*;
- *no bias*: the selection bias zeroed, so the pure router decides;
- *random*: 4 random distinct experts per token, with gates from the router;
- *routed off*: `route_scale = 0`, so only the shared expert runs.

| checkpoint | normal | no bias | random experts | routed off |
|---|---|---|---|---|
| proxy, score (`gb_score`) | 0.5416 | +0.0002 | +0.0754 | +0.0798 |
| proxy, logit (`gb_logit`) | 0.5416 | +0.0003 | +0.0554 | +0.0545 |
| base 5 h, score (`base_gb_5h`, step 6500) | 0.4832 | +0.0012 | +0.0255 | +0.0294 |
| base 650 steps, logit (`base_gb_logit`) | 0.6237 | −0.0001 | +0.0261 | +0.0125 |

What the ablations show:
- **The routed experts matter, and so does the router's choice.**
  - Turning them off costs 0.013–0.080 NLL.
  - Random experts are about as bad as none.
  - So the experts are specialised and the router picks them meaningfully.
- **The balancing bias contributes nothing at inference.**
  - In the logit runs the bias spans 4–12 logits and changes many routes, yet zeroing it changes NLL by at most 0.0003.
  - The experts the bias forces in get small gates and add almost nothing. Most of the routed value comes from the router's own top choices.
  - In the logit runs, a large share of routed compute goes to slots the router did not want.
- **Every balancing variant tried so far ties on NLL:**
  - score vs logit bias space;
  - Switch loss vs bias, and w_lb 0.01 vs 0.001 (§3b);
  - gate_a collapsing to about 4 of 8 experts with NLL unchanged (§6).

**What balance is for:**
- **Systems.** In expert-parallel training across many GPUs, an overloaded expert stalls its device or drops tokens past capacity. That is why large MoEs enforce balance at the micro-batch level.
  - Here there is one GPU and dropless dispatch, so this reason mostly does not apply. Imbalance only makes the grouped GEMMs a little less even.
- **Capacity.** A dead expert is wasted parameters, and an expert that never gets gradients never improves. This reason does apply, but it needs only *long-run* coverage, not per-step uniformity.
- **Literature agrees.**
  - The Qwen team's "Demons in the Detail" (ACL 2025, used for Qwen3-MoE) finds that balancing over each micro-batch hurts quality and expert specialisation. Balancing over the global batch is better: about 0.1 pretraining PPL.
  - DeepSeek's loss-free balancing uses a small update speed, and notes that a large one makes loads oscillate. That is the herding seen in §10.1.

**Conclusion.** Uniform expert use per step is the wrong target for this setup. The better targets:
1. Every expert alive and trained over a long window, measured by gate mass as well as slot count.
2. The router's choice decides the routes. The bias should only correct persistent starvation, not override per-token preference.
3. Little compute spent on slots with negligible gates.

**Proposed proxy experiments** (100M tokens, about 25 min each at daytime limits):
- (a) logit space with gentle u = 0.002;
- (b) no balancing (u = 0);
- (c) top-2 instead of top-4 with gentle balancing. The router mostly relies on about 2 experts, so this could make the routed path cheaper.
- Each is judged on NLL, the routed-off and random ablation deltas, long-window gate mass per expert, and tok/s.

### 10.4 Balance experiments and a dense looped core vs MoE (2026-12-07)

**Dense core.** `n_experts=1`, top-1, softmax gate, `moe_expert_div=1`. The gate is identically 1, so the shared half plus expert 0 form one dense SwiGLU of width `ffn_hidden`. That is the same active FFN compute per token as gate_b (shared + 4 × width/4).
- A fast path in `MoEFFN._dense` skips the router and dispatch, so the speed comparison is fair. It still runs two half-width matmuls instead of one.
- No balance loss and no z-loss.
- Total parameters are much smaller than gate_b.

All runs used daytime limits, WSL and compile.

**Proxy** (100M tokens, same seed and data, LR 4e-3, 32k tokens/step):

| run | val NLL | acc_w | riichi | push/fold | call | tok/s | per-step effective experts, block 0 / 1 |
|---|---|---|---|---|---|---|---|
| gate_b, score bias u 0.02 | 0.5442 | 0.7932 | 0.726 | 0.734 | 0.921 | 109.0k | 25.4 / 25.5 |
| gate_b, logit bias u 0.02 | 0.5446 | 0.7940 | 0.723 | 0.735 | 0.919 | 109.2k | 31.9 / 32.0 |
| gate_b, logit bias u 0.002 | 0.5478 | 0.7924 | 0.718 | 0.731 | 0.919 | 113.6k | 12.9 / 9.7 |
| gate_b, no balancing | **0.5425** | 0.7930 | 0.723 | 0.740 | 0.919 | 114.7k | 6.1 / 8.4 (19–23 dead) |
| gate_b top-2, logit u 0.002 | 0.5510 | 0.7910 | 0.715 | 0.735 | 0.918 | 119.0k | — |
| **dense core** | **0.5432** | 0.7931 | 0.723 | 0.737 | 0.921 | **145.7k** | — |

**Base** (650 steps, 42.6M tokens, LR 2e-3, 65k tokens/step, no EMA):

| run | val NLL | acc_w | riichi | push/fold | call | tok/s | peak memory |
|---|---|---|---|---|---|---|---|
| gate_b, score bias (§9) | 0.6221 | 0.768 | 0.667 | 0.706 | 0.913 | 27.3k | 7.0 GB |
| gate_b, logit bias | 0.6242 | 0.769 | 0.666 | 0.701 | 0.915 | 29.5k | 7.0 GB |
| **dense core** | **0.6216** | 0.769 | 0.672 | 0.699 | 0.916 | **33.1k** | **5.4 GB** |

Findings:
- **Dense ties the best MoE at equal tokens** on both sizes: proxy 0.5432 vs 0.5425–0.5446, base 0.6216 vs 0.6221–0.6242, all within noise.
  - It is 34% faster on proxy and 12–21% faster on base, and uses 1.6 GB less memory at base.
  - So at equal wall-clock time dense trains more, and it wins on NLL per hour.
- **MoE balancing variants:** none beats no balancing. When the router collapses to about 6–8 experts, NLL is unchanged. Gentle balancing (u 0.002) is slightly worse, and top-2 is worse (0.5510).
  - Together with §10.3, this means the routed capacity beyond one dense FFN's worth of compute is not used at these budgets.
- **The first dense proxy attempt died** at step 430 with a generic `CUDA error: unknown error`, probably a WSL/driver fault. The same code ran cleanly on base and on the rerun. The log is kept as `runs/sweep_dense_crashed.log` in WSL.
- **Open question:** does MoE pull ahead with far more tokens (a full epoch is about 4B)? These runs reach 100M on proxy and 43M on base.
  - The clean test is a dense run matched to `base_gb_5h`: 6,500 steps, 426M tokens, EMA 0.999, against 0.4822 raw and 0.4803 EMA.

### 10.5 Matched long run: dense core vs gate_b at 426M tokens (2026-12-07)

`base_dense_5h` uses the same settings as `base_gb_5h` (§10) except for the dense core from §10.4:
- base config, 6,500 steps (426M tokens), LR 2e-3, 65,536 tokens/step, EMA 0.999 from step 0;
- same seed and data stream; evaluated every 500 steps.

Execution:
- Daytime limits until step 839, then a resume at full resources.
- torch.compile crashed twice at the same point, steps 5220 and 5240 (see below). The run resumed from step 5000 in eager mode and finished there.
- Eager and compiled give identical losses: the step-5240 loss was 0.8048 in both.

| step | tokens | gate_b raw | gate_b EMA | dense raw | dense EMA | dense − gate_b (EMA) |
|---|---|---|---|---|---|---|
| 1000 | 66M | 0.6204 | 0.9100 | 0.6192 | 0.8919 | −0.0181 |
| 2000 | 131M | 0.5581 | 0.5761 | 0.5558 | 0.5728 | −0.0033 |
| 3000 | 197M | 0.5305 | 0.5169 | 0.5306 | 0.5155 | −0.0013 |
| 4000 | 262M | 0.5097 | 0.4976 | 0.5069 | 0.4962 | −0.0015 |
| 5000 | 328M | 0.4968 | 0.4888 | 0.4960 | 0.4877 | −0.0011 |
| 6000 | 393M | 0.4840 | 0.4825 | 0.4828 | 0.4813 | −0.0012 |
| 6500 | 426M | 0.4822 | 0.4803 | **0.4814** | **0.4792** | −0.0011 |

Final accuracy with EMA weights:

| | weighted | riichi | push/fold | call | near tenpai |
|---|---|---|---|---|---|
| gate_b | 0.8138 | 0.780 | 0.758 | 0.935 | 0.815 |
| dense | **0.8142** | **0.787** | **0.762** | 0.936 | 0.815 |

| | params | tok/s at full resources, compiled | peak memory |
|---|---|---|---|
| gate_b | 76.3M total, 43.3M active | 29.9k | 7.3 GB |
| dense | 43.2M | **34.1k** (eager 28.5k) | 5.6 GB compiled, 6.4 GB eager |

Findings:
- **Dense matches or beats gate_b at every eval point**, by a steady 0.001–0.002 EMA NLL from 200M tokens to the end. That margin is about noise-sized, but it is consistent.
  - There is no sign of MoE pulling ahead as tokens grow, at least up to 426M, about 10% of one epoch.
  - Accuracy is equal or slightly better.
- **Dense is 14% faster when compiled,** with 43% fewer parameters and 1.7 GB less memory.
- **Recommendation: a dense core for the main pretraining run and for RL.**
  - It is simpler: no routing, no balancing and no routing replay.
  - It is faster for self-play.
  - The `best_00006500` export of `base_dense_5h` (EMA) is the best checkpoint so far.

**torch.compile crash on the dense path.**
- `CUDA driver error: unknown error` occurred inside an inductor-generated backward kernel (`triton_poi_fused_new_zeros_*`). It is reproducible: two runs from the step-5000 checkpoint both died near step 5220–5240. The first dense proxy attempt died at step 430 the same way.
- Eager mode passes the same batches, and Windows logged no driver reset. So this is a compile bug triggered by a specific batch shape, not hardware and not model code.
- The gate_b model compiles to different kernels and has not hit it.
- **Open:** find the triggering shape, by replaying the data stream from step 5000 and logging batch shapes. Then work around it, for example by padding to a multiple or marking dynamic dims, or try a newer PyTorch, before the long dense run.

### 10.6 Real dense core (`model.core_ffn = "dense"`, 2026-12-08)

The dense runs in §10.4–10.5 used a degenerate MoE (one expert, top-1 softmax). Branch `wp/dense` adds a real dense core. The looped core blocks are the same SwiGLU blocks as the prelude and coda, so there is no router, no routing statistics and no balance or z losses. At base size it has 43.2M parameters (total = active), and a smoke run reaches about 33k tok/s compiled on the 3060. This is now the default architecture in `configs/base.toml` and `configs/proxy.toml`. The main pretraining run `base_dense_1ep` (one epoch, 61,035 steps) uses it under `scripts/train_supervisor.sh`.

#### Compile crash: not a batch shape (2026-12-08)

`base_dense_1ep` hit the CUDA "unknown error" twice overnight: in the first launch, after step 4,280, and in the launch from step 5,201, after step 7,270. Both times the supervisor recovered by itself. To look for a trigger batch, the training data stream was replayed on CPU for steps 1–7,300 and every micro-batch shape was logged. The replay matches the run's logged micro-batch counts and token totals exactly. `base_dense_5h` used the same data settings, so its crash windows map onto the same stream.

- **Shapes:** across 41,855 micro-batches there are 165 distinct (batch, length) shapes. B ranges 1–35 and L 448–2048, padded to multiples of 64. Every shape in the four crash windows (1ep 4,281–4,290 and 7,271–7,280; 5h 5,221–5,230 and 5,241–5,250) also occurs at least 5 times elsewhere, mostly hundreds to thousands of times. No new B or L, and so no recompile, appears after step 3,528.
- **Not reproducible per batch:** in `base_dense_5h`, the retry from step 5,000 passed the first crash window and failed 20 steps later. `base_dense_1ep` ran compiled through steps 5,221–5,250 without a crash.
- **Different kernels:** the failing kernel differs between crashes (`new_zeros` in backward, rotary cos/sin in backward, or the loss sum). With asynchronous CUDA errors that is where the fault was noticed, not necessarily where it happened.
- **No warning in telemetry:** the GPU was at 76 °C and 154–166 W, with memory at 9.5–10.9 GB of 12 GB, in the samples before each crash. Windows logged no display-driver, dxgkrnl or WHEA events.
- **Update (2026-12-09):** eager launches crash too (4 of 6 crashes between 20:52 on 12-08 and 02:00 on 12-09), so the eager fallback was dropped. The supervisor now restarts compiled.
- **Conclusion:** the crash is a nondeterministic GPU or driver fault under sustained compiled load. It happens about once every 3,000 compiled steps (about 1.5 h). It is not a codegen bug tied to one input shape, so padding or bucketing shapes would not fix it. Eager mode has not crashed yet, but it has only run for a few hours. The supervisor's eager fallback handles it, at a cost of about 45 min per crash.
- **Possible next steps:** run a repro with `CUDA_LAUNCH_BLOCKING=1` and `compute-sanitizer` to find the faulting kernel; test a newer Windows or WSL NVIDIA driver; check whether a modest power or clock cap stops it.

#### Fast resume (2026-12-08)

The data stream is deterministic per (seed, epoch, workers). The DataLoader takes batches round-robin from the workers, so global batch k comes from worker k mod W. Each worker reads its game shard slice, forms windows of 128 samples, splits each window into token-budget batches and shuffles them with its own RNG. Resuming used to re-tokenize and collate every batch up to the checkpoint's `batch_in_epoch`. That took about 30 min at step 17.5k and grows linearly.

- **Loader cursors (normal path).** Each train batch carries its worker's cursor: the window's sample offset, the RNG state before the window's shuffle, the batch index within the window, and the number of batches yielded. The trainer keeps the cursor of the last batch it consumed from each worker, so prefetched batches do not count, and saves them as `loader_cursors`. On resume, each worker restarts with `PretrainDataset.iter_from(offset)`. This skips whole shards and games without reading them, restores the RNG and rebuilds only the current window. `skip mod W` leading placeholders restore the round-robin turn. The trainer checks each cursor's count against `batch_in_epoch` and the worker count before using it.
- **Placeholders (checkpoints without cursors).** Workers form the skipped batches but yield `{"_skipped_batch": True}` instead of collated tensors. This is 97 batches/s on the real stream versus about 57 for a full replay, and the 40 batches after a 20,000-batch skip match the replay exactly. The trainer verifies the count and falls back to a full replay if anything is off.
- **Checks:**
  - unit tests compare the resumed stream with the uninterrupted one for 0, 2 and 3 workers and several skip offsets;
  - a CPU end-to-end run (proxy model, real data, 4 workers) checkpointed at batch 131 with cursors [33, 33, 33, 32], resumed with "131 batches skipped without reading them", and the next 14 windows were identical;
  - the full test suite passes: 321 passed, 25 skipped.
- **Codex review** (`docs/reviews/RESUME_REVIEW.md`, gitignored). It approved the placeholder path for the live run and found two cursor bugs, neither of which applies to the live configuration (player view, bucket 128). Both are fixed:
  - with `seat="all"` and a bucket size that is not a multiple of 4, a window can start inside a game. `iter_from` now regenerates that game and drops its first seats, which is valid because each game's RNG is derived from its id;
  - with the omniscient-only view, `samples_per_game` assumed 4 seats, so a cursor resume could seek to the wrong game. It is now 1 for that view.

  Also from the review:
  - cursor fields are validated before use;
  - tracking keeps saved cursors only when the resume actually used them;
  - loading restores `batch_in_epoch` and the cursors, so a save made before the next batch keeps the position.

  New tests cover the mid-game, omniscient and field-validation cases. Full suite after the fixes: 334 passed, 19 skipped (more tests run with the shard sample present). The CPU end-to-end check still gives an identical stream.
- **Live run.** `base_dense_1ep` was moved onto this code at its step-18,000 restart. Its checkpoint had no cursors, so that resume used placeholders: 103,233 batches in about 18 min, after which it trained compiled at 34.4k tok/s. The step-18,500 checkpoint has cursors for all 4 workers: 26,525 batches each, summing to `batch_in_epoch` 106,100, with offsets on 128-sample windows. The next crash restart should therefore resume in seconds. The review fixes went into the run's checkout at step 18,500, so they take effect at its next restart.

#### `base_dense_1ep` finished (2026-12-09)

The run ended at step 43,150 (2 data passes) at 16:12 on 12-09. From the 03:34 switch to compiled-only restarts until the end, the supervisor recovered from 18 CUDA crashes, each resuming from loader cursors in seconds.

| Step | Val NLL | acc_w | EMA val NLL |
|---|---|---|---|
| 4,000 | 0.5256 | 0.799 | 0.5006 |
| 12,000 | 0.4824 | 0.813 | 0.4655 |
| 24,000 | 0.4623 | 0.821 | 0.4532 |
| 36,000 | 0.4484 | 0.825 | 0.4470 |
| 43,150 | 0.4477 | 0.826 | 0.4452 |

Validation gains flatten over the second pass (EMA 0.4532 → 0.4452 across the last 19k steps). Exports: `best_00038000`, `best_00039000`, and the final checkpoint `ckpt_00043150_00043150` (with EMA).
