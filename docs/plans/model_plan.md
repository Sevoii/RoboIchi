# Model + pretraining plan (v1, 2026-12-06)

Step 2 of the agent: the transformer and the supervised pretraining loop on the Houou corpus, run locally on the
RTX 3060 (12 GB). Input = batches from `roboichi.data.pretrain.make_loader` (`docs/plans/dataset_plan.md`); token
fields per `docs/plans/tokenizer_plan.md` §2/§7. Design decisions: memory `mahjong-agent-design-decisions`.

Roles: coder = Sonnet subagent; reviewer = Codex (herdr); coordinator = Claude. Branch `wp/model`, worktree
`../RoboIchi-wt/model`. New code in `roboichi/model/` and `roboichi/train/`, Apache-2.0 SPDX headers. Clean room:
never open/import/copy `libriichi/` or `mortal/`. PyTorch built-ins only (vendor-neutral: must run on AMD ROCm or
NVIDIA; no flash-attn / triton kernels / apex / xformers; `torch.nn.functional.scaled_dot_product_attention` is fine).

## M1. Token embedding (`roboichi/model/embed.py`)
Embedding = sum of: learned embeddings for `kind, actor, target, tile, tile2, sub, round_idx, turn` (each with its
own sentinel/pad row), `flags` (u16 -> 16 binary features -> linear), `meld` (4 tile embeddings, shared tile table,
summed, + slot position), `MLP(numeric)`, `MLP(hand)` (37 counts -> normalized), `MLP(reveal)`; omniscient view also
`hands4` if present. Tile embedding table shared between `tile`, `tile2`, `meld`. LayerNorm/RMSNorm after the sum.
Positions: RoPE in attention (no learned absolute positions).

## M2. Backbone: "Hybrid A" (`roboichi/model/backbone.py`)
- Pre-norm (RMSNorm) causal transformer blocks, GQA attention via SDPA (`is_causal` + key padding mask), RoPE,
  SwiGLU FFN.
- Layout: `prelude` = 2 unique dense blocks; `core` = 2 MoE blocks applied `n_loops` times (default 3, same weights);
  `coda` = 2 unique dense blocks; final RMSNorm.
- MoE FFN: an always-on shared expert + `n_experts` routed experts (default 8), top-1 routing, expert width so that
  active params/token ~ a dense FFN of 4d. Routing is computed **once on the first loop pass** per (token, core
  block) and reused on later loops; expose the chosen expert ids (for RL routing replay) and accept forced ids as
  input. Load-balance aux loss (Switch-style) + router z-loss, small weights, logged. Implement dispatch with
  sort/gather (no per-expert Python loop over tokens > n_experts iterations is fine).
- Loop-index embedding added to the residual at each core loop entry.
- Config dataclass `ModelConfig` (d_model 768, n_heads 12, n_kv_heads 4, n_loops 3, n_experts 8, dropout 0, ...)
  with named presets: `tiny` (d=128, quick tests), `proxy` (d=256, sweeps), `base` (d=768).

## M3. Heads (`roboichi/model/heads.py`), read at decision positions `dec_pos`
- Policy: logits over the 46 actions; masked with `dec_mask` (illegal -> -inf). Kan-select decisions
  (`dec_kan_select`) use a separate 34-way head masked with the kan-select bits.
- Q head over 46 actions, HL-Gauss distributional (bins over a configurable return range). **No targets yet**
  (Mortal labels / RL later): built and tested, loss weight 0 in pretraining.
- Aux heads (low weight, all configurable): next-token factorized (kind, actor, tile) on non-action positions where
  the field is not hidden (255 = not predicted); at decisions, whatever aux targets the tokenizer emits with
  `aux=True` (opponent tenpai, waits, own shanten, round-outcome class) — read the exact `aux_*` arrays from the
  loader output, do not invent targets.
- Value: not in pretraining (separate omniscient critic later). Leave a hook.

## M4. Loss
`L = sum(dec_weight * CE_policy) / sum(dec_weight) + sum_k w_k * L_aux_k + w_lb * L_balance + w_z * L_z`.
Decisions with weight 0 (forced) contribute no policy loss. Log each term separately.

**Label smoothing** (`loss.label_smoothing = eps`, default 0 = unchanged): the policy target (46-way head, and the
34-way kan-select head for kan-select rows) is `(1-eps)` on the human action plus `eps/|legal|` on every legal action
(the target included); illegal actions get exactly 0 mass. Implemented as `(1-eps)*CE + eps*mean_legal(-log p)`
(`smoothed_policy_ce`). `loss/policy` and `val/policy_nll` stay the unsmoothed NLL so runs remain comparable; the
smoothed training loss (what the total optimises) is logged as `loss/policy_smooth`. Same normaliser and decision
weights as the plain term, so accumulation equivalence is unchanged.

## M5. Training loop (`roboichi/train/pretrain.py`, CLI `python -m roboichi.train.pretrain --config ...`)

Checkpoints are safetensors directories, see `docs/checkpoints.md`.
- Config file (YAML or TOML) + CLI overrides; run dir `runs/<name>/` with config copy, `metrics.jsonl`, checkpoints.
- Optimizers: `torch.optim.Muon` for 2-D hidden weight matrices (attention/FFN/expert/router weights);
  AdamW for embeddings, norms, biases, heads. Warmup + cosine (or WSD) schedule; grad clipping; bf16 autocast if
  supported else fp16 with GradScaler; `torch.compile` optional flag (off by default; must work without it).
- Batches by token budget (from `make_loader`), gradient accumulation to a target tokens/step.
- **Resumable**: checkpoint = model, optimizers, scheduler, scaler, step, dataset (seed, epoch, position as far as
  the loader supports: at minimum restart at the next epoch boundary or skip-ahead by count), RNG states; atomic
  write (tmp + rename), keep last K + best-val. `--resume` picks the latest.
- Eval every N steps on a fixed val subset: weighted policy NLL and accuracy, accuracy per `dec_class` bit, per
  weight (0/1/2), kan-select accuracy, aux losses, MoE expert utilization; tokens/s and GPU memory.
- **EMA of weights** (opt-in, `train.ema_decay`, default 0 = off; typical 0.999 to 0.9999; `train.ema_start_step`):
  one fp32 shadow copy of all parameters, updated with `torch._foreach_lerp_` after each successful optimizer step
  (skipped steps do not update it; up to `ema_start_step` the shadow just tracks the raw weights). Buffers (the MoE
  route-bias) are **copied, not averaged**: eval and export use the live buffer values, since the bias is a selection
  offset adapted to the current raw routing statistics, not a learned weight. `train.ema_eval` = `both` (default when
  on) | `ema` | `raw`: EMA metrics are logged as `val_ema/...` next to the raw `val/...` (weights are swapped in place
  per tensor, so no second copy, and swapped back bit-exactly). Best selection uses `val_ema/policy_nll` when EMA is
  evaluated (`train.best_on` = `auto` | `ema` | `raw`), and then `best_<step>/model.safetensors` holds the EMA weights;
  `export.weights` ("ema"|"raw", plus decay/start step) is recorded in the export's `config.json`, the safetensors
  header and `best.json`. Training checkpoints keep the raw weights in `model.safetensors` and the shadow in the train
  state (exact resume).
  Revival resets the revived expert's and router row's shadow slices to the revived raw values. See `docs/checkpoints.md` for the resume rules.
- Logging: JSONL always; TensorBoard only if installed (optional import).

## M6. Tests (`tests/model/`, CPU, `tiny` preset)
- Shapes end-to-end on a real loader batch from `data/shards_sample`.
- Causality: perturbing tokens after position t leaves outputs at <= t unchanged (with padding present).
- Padding invariance: same sequence alone vs. padded in a batch gives the same outputs.
- Routing reuse: core loops 2..n use loop-1 expert ids; forced ids reproduce outputs.
- Illegal actions get zero probability; forced decisions give zero policy loss.
- Overfit: a few hundred steps on one batch drives policy loss near zero.
- Checkpoint round-trip: save, resume, next-step losses identical (CPU, deterministic).

## M7. Smoke + sizing on the 3060
- `proxy` run for ~15 min on real data: report tokens/s, memory, loss curve sanity.
- `base` preset: max tokens/batch that fits in 12 GB (with/without activation checkpointing flag), tokens/s.
  Report estimated time per epoch (2.26M train games, ~1.8k player tokens/game with seat="random").

Out of scope: arena wrapper for the model, Mortal-hard labels, Q targets, RL.

## Progress
- 2026-12-06: plan v1 drafted (waiting for wp/dataset review + merge).
- 2026-12-06: M1-M7 done (Sonnet). Params: proxy 9.3M total/5.5M active, base 76M/43M. 3060: proxy ~75k tok/s
  (4 GB), base ~21k tok/s at ~16k tok/batch without checkpointing; base epoch ~54 h, proxy ~15 h. Proxy smoke (59M
  tok): val acc 0.565 -> 0.649. SDPA enable_gqa slow path avoided by manual KV expansion. Codex review: 6 findings
  (resume RNG, window-normalised accumulation, next-token sources, kan-select metric, LR on skips, NaN val) fixed;
  re-review: index identity on resume, max_minutes on skips + 3 low fixed. 25 tests pass. Merged to master.
  Open: run-size choice (base sub-epoch vs mid-size), LR/aux-weight sweeps on proxy, torch.compile untested.
- 2026-12-06: the sweeps are done (`tuning_results.md`).
  - `torch.compile` works under WSL/Linux (+23% base, about 30k tok/s), so a base epoch is now about 42 h.
  - MoE gate options are being added on `wp/moegate`.
  - Still open: the run-size choice for the real pretraining run.
