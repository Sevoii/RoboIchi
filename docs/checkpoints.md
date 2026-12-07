# Checkpoints (safetensors, no pickle)

Implemented in `roboichi/train/ckpt.py`; the trainer writes only this format.

- **Training checkpoint** `runs/<name>/ckpt_<step>/` (atomic: written to `ckpt_<step>.tmp/`, then renamed; the last `train.keep_last` are kept; `--resume` picks the highest step):
  - `model.safetensors`: model state_dict (any keys, 3-D params, persistent buffers such as `route_bias`). Header metadata: `format`, `version`, `step`, `config_sha256`. Tensors that alias another tensor's storage are cloned before saving; `load_state_dict` restores the tying.
  - `train_state.safetensors`: all other tensors, keyed by path, e.g. `s.opt.muon.state.0.momentum_buffer`, `s.opt.adamw.state.3.exp_avg`, `s.rng.torch`, `s.moe_window.0`.
  - `train_state.json`: everything else (param_groups, scheduler and scaler state, step/epoch/dataset position, python/numpy RNG, config, dataset index identity). Tuples, ndarrays and non-string dict keys are tagged so decode(encode(x)) is exact.
- **Inference export** `runs/<name>/best/`: `model.safetensors` + `config.json`, rewritten whenever validation improves. Load with `roboichi.train.ckpt.load_model_weights(path)` (accepts a dir or a file).
- **Legacy `.pt` files**: `python scripts/convert_ckpt.py old.pt out_dir [--export-only]` (the only place that unpickles; trusted local files only). `--resume`/`Trainer.load` on a `.pt` raises an error pointing here.
- **Bench cache** (`scripts/bench_speed.py`) is `runs/bench_cache/*.safetensors` with `<batch>/<key>` flattened keys.
