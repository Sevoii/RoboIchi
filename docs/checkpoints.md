# Checkpoints (safetensors, no pickle)

Implemented in `roboichi/train/ckpt.py`; the trainer writes only this format. Scope: all checkpoints and the bench cache (a separate `pickle.load` for a lookup table in `shanten_calcs/` is unrelated).

## Layout
- **Training checkpoint** `runs/<name>/ckpt_<step>_<attempts>/`, an immutable generation (a skipped attempt at the same step gets its own generation; the dir name `ckpt_<step>` is also accepted):
  - `model.safetensors`: model state_dict (any keys, 3-D params, persistent buffers such as `route_bias`).
  - `train_state.safetensors`: every other tensor under opaque ids `t0, t1, ...`.
  - `train_state.json`: `{"meta": {format, version, step, gen}, "paths": {id: readable path}, "state": ...}`. Strict JSON (`allow_nan=False`): non-finite floats, tuples, ndarrays (base64, dtype whitelist), numpy scalars (dtype kept) and non-string dict keys are tagged. Tensors are referenced by id, so keys cannot collide.
  - Both safetensors headers carry the same `format`, `version`, `step`, `gen` (random id), plus `config_sha256`; loading verifies all three files agree. The sidecar is schema-validated (tags, dtype whitelist, size/nesting bounds, shape vs data length) before any array is built.
  - Tensors sharing storage (including overlapping views) are cloned in both safetensors files; `load_state_dict` restores model-level tying.
- **Inference export**: `runs/<name>/best_<step>/` (`model.safetensors` + `config.json`) selected by the pointer `runs/<name>/best.json`. `ckpt.load_model_weights(path)` accepts the run dir, an export dir, a checkpoint dir or a file.

## Publication and discovery
- Nothing is replaced in place. A new generation is written to `<name>.tmp-<id>`, files fsynced, the dir renamed, the parent fsynced (best-effort; directory fsync is skipped on Windows). `best.json` is swapped via tmp + `os.replace`. Old generations are pruned only after the new one is published (`train.keep_last` checkpoints; for best exports the current and the previous generation are kept, and `load_model_weights` retries pointer resolution if a reader races a swap). Saving twice at the same (step, attempts) keeps the first generation.
- Discovery requires the exact name `ckpt_<int>`, all three files and a consistent generation; sorted by (step, attempts); only such checkpoints are pruned. A damaged candidate (including a broken state payload inside a valid envelope, found by a dry-run decode; truncated safetensors, malformed sidecar, tensor index mismatch) is skipped with a warning and the next older valid checkpoint is used. Leftover `.tmp-*` dirs are removed at the next save.
- `--resume` fails (before writing any run metadata) if the run has only legacy `ckpt_*.pt` files, or no complete checkpoint.

## Exact-resume contract
Saved: model, EMA shadow parameters (`ema`, only when `train.ema_decay > 0`), `best_weights`, optimizers, schedulers, scaler, step/epoch/batch offset, attempts (legacy: = step), best_val and `best_step`, RNG (python/numpy/torch/cuda), revival window, config.
- The loader requires matching data-stream settings and routing config, plus these update-affecting settings: `train.max_steps`, `train.amp`, `train.ema_decay` (and, while EMA is on, `ema_start_step`, `ema_eval`, `best_on`), `model.dropout`, `optim.{schedule, warmup_steps, min_lr_ratio, decay_frac, muon_impl, grad_clip, lr_adamw, lr_muon, wd_adamw, wd_muon, betas, muon_momentum}`, `moe.{revive_below, revive_noise, bias_update, jitter_steps, jitter_eps}` and the whole `loss` section. A legacy checkpoint without `optim.muon_impl` counts as `"torch"`. Mismatch raises; `--allow-config-change` (`Trainer.load(..., allow_config_change=True)`) overrides and prints what changed.
- The guard covers only the settings listed here; exact continuation also needs every other update-affecting model/training setting unchanged (shape-relevant model settings fail in `load_state_dict`, routing keys are checked separately).
- Not checked: logging/eval/checkpoint cadence, `keep_last`, `system.*`, `compile`, `device`.
- EMA: the shadow lives in the train state (one tensor per unique parameter, keyed by parameter name), so resume is exact; `model.safetensors` of a training checkpoint is always the raw model. Legacy checkpoints count as `ema_decay = 0`; resuming one with EMA on needs `--allow-config-change` and restarts the shadow from the loaded weights (with a warning). `loss.label_smoothing` is covered by the whole-`loss`-section check.
- EMA vs revival: revival replaces an expert (and its router row) in the raw weights; the corresponding shadow slices are reset to the revived raw values (in the copy phase this keeps shadow == raw, afterwards the old average would describe a different expert). The reset happens inside `revive_dead`, before the eval/export of that step.
- Best source on resume: the checkpoint records `best_src` (what the best metric was computed on) and `best_weights` (what the export holds). An interrupted best export is re-published from the saved shadow whenever `best_weights` is `ema`, even if EMA is now off. If the effective source differs on resume (needs the override), `best_val`/`best_step` are reset (the old export stays until a new best is saved) and a `best_baseline_reset` event is logged.
- Resume checks: the `loss` section is compared with defaults filled in (explicit `label_smoothing=0` matches an old checkpoint). With EMA on and matching config, a missing/invalid shadow (names compared as a set, shape and fp32 dtype checked) raises; only `allow_config_change` restarts it from the loaded weights.
- Best export with EMA: when EMA drives best selection (`train.best_on`) the export holds the EMA parameters plus the live buffers; `config.json` gets `"export": {"weights": "ema", "ema_decay", "ema_start_step"}`, and the same keys go into the `model.safetensors` header and `best.json` (`"raw"` otherwise). Old exports have no such record (raw).
- Best export: a best save records `best_step` in the checkpoint before the export is published. If the process dies in between, `load` re-publishes the export from the restored model (also when the pointed export dir is missing or incomplete; when `best_step` equals the checkpoint step), otherwise warns that the export is stale.
- CUDA RNG and an enabled fp16 scaler are saved but not exercised by CPU tests.
- Codec limits are enforced on save as well as load (nesting depth, array bytes, sidecar size). ndarrays are stored little-endian and restored in native byte order (dtype/values preserved, byte order normalised). NumPy scalar payloads must match their dtype.

## Legacy and tools
- `python scripts/convert_ckpt.py old.pt out_dir [--export-only]`: the only unpickling code (trusted local files). `out_dir` must not exist; to resume use `<run_dir>/ckpt_<step:08d>`.
- Bench cache (`scripts/bench_speed.py`): `runs/bench_cache/*.safetensors`, `<batch>/<key>` flattened, written tmp then `os.replace`, rebuilt if unreadable.
