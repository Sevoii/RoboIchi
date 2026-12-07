# Checkpoints (safetensors, no pickle)

Implemented in `roboichi/train/ckpt.py`; the trainer writes only this format. Scope: all checkpoints and the bench cache (a separate `pickle.load` for a lookup table in `shanten_calcs/` is unrelated).

## Layout
- **Training checkpoint** `runs/<name>/ckpt_<step>/`, an immutable generation:
  - `model.safetensors`: model state_dict (any keys, 3-D params, persistent buffers such as `route_bias`).
  - `train_state.safetensors`: every other tensor under opaque ids `t0, t1, ...`.
  - `train_state.json`: `{"meta": {format, version, step, gen}, "paths": {id: readable path}, "state": ...}`. Strict JSON (`allow_nan=False`): non-finite floats, tuples, ndarrays (base64, dtype whitelist), numpy scalars (dtype kept) and non-string dict keys are tagged. Tensors are referenced by id, so keys cannot collide.
  - Both safetensors headers carry the same `format`, `version`, `step`, `gen` (random id), plus `config_sha256`; loading verifies all three files agree. The sidecar is schema-validated (tags, dtype whitelist, size/nesting bounds, shape vs data length) before any array is built.
  - Tensors sharing storage (including overlapping views) are cloned in both safetensors files; `load_state_dict` restores model-level tying.
- **Inference export**: `runs/<name>/best_<step>/` (`model.safetensors` + `config.json`) selected by the pointer `runs/<name>/best.json`. `ckpt.load_model_weights(path)` accepts the run dir, an export dir, a checkpoint dir or a file.

## Publication and discovery
- Nothing is replaced in place. A new generation is written to `<name>.tmp-<id>`, files fsynced, the dir renamed, the parent fsynced (best-effort; directory fsync is skipped on Windows). `best.json` is swapped via tmp + `os.replace`. Old generations are pruned only after the new one is published (`train.keep_last` checkpoints; only the pointed best). Saving twice at one step keeps the first generation.
- Discovery requires the exact name `ckpt_<int>`, all three files and a consistent generation; sorted by numeric step; only such checkpoints are pruned. Leftover `.tmp-*` dirs are removed at the next save.
- `--resume` fails (before writing any run metadata) if the run has only legacy `ckpt_*.pt` files, or no complete checkpoint.

## Exact-resume contract
Saved: model, optimizers, schedulers, scaler, step/epoch/batch offset, attempts (legacy: = step), best_val, RNG (python/numpy/torch/cuda), revival window, config. The loader requires matching data-stream settings, routing config and `train.max_steps`, `optim.{schedule,warmup_steps,min_lr_ratio,decay_frac,muon_impl}`; otherwise it raises. `--allow-config-change` (`Trainer.load(..., allow_config_change=True)`) overrides and prints what changed. CUDA RNG and an enabled fp16 scaler are saved but not exercised by CPU tests.

## Legacy and tools
- `python scripts/convert_ckpt.py old.pt out_dir [--export-only]`: the only unpickling code (trusted local files). `out_dir` must not exist; to resume use `<run_dir>/ckpt_<step:08d>`.
- Bench cache (`scripts/bench_speed.py`): `runs/bench_cache/*.safetensors`, `<batch>/<key>` flattened, written tmp then `os.replace`, rebuilt if unreadable.
