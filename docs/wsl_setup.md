# WSL (Linux) dev environment

Training and development run in WSL2 Ubuntu on the same PC (RTX 3060) as of 2026-12-06.

Linux PyTorch ships Triton, so `torch.compile` (inductor) works. That gives +35% throughput on the proxy and +23% on base over eager. Eager speed is the same as on Windows. Rented GPU boxes for RL will be Linux too.

## Layout

- **Distro.** It is `Ubuntu` (WSL2). The default WSL distro is `docker-desktop`, which has no bash, so always pass `-d Ubuntu`: `wsl -d Ubuntu`.
- **Repo.** A clone of the Windows repo is at `~/RoboIchi`, with origin = `/mnt/c/Users/a/PycharmProjects/RoboIchi`. Commit on either side and `git pull` / `git fetch` to sync.
- **RiichiEnv fork.** `third_party/RiichiEnv` is a local clone of the Windows checkout, at the submodule commit (`f5ac4a7`).
- **Data.** `~/RoboIchi/data/{shards,index,shards_sample}` is copied onto ext4, 12 GB. Reading through `/mnt/c` is much slower.
  - The index records the Windows shard path.
  - The loader falls back to `<index dir>/../shards` when the recorded path does not exist (`roboichi.data.index.shards_root`).
- **Runs.** `~/RoboIchi/runs/` (the default `runs_dir`).

## Toolchain

- **Python.** Python 3.12 venv at `~/RoboIchi/.venv`:
  - torch 2.10.0+cu130 (Triton 3.6), installed from the PyTorch cu130 index;
  - numpy 2.2.5, maturin, pytest, safetensors (checkpoint format, see `docs/checkpoints.md`).
- **Rust.** Installed user-level with rustup (minimal profile). Load it with `. ~/.cargo/env`. `sudo` needs a password, so nothing is installed system-wide.
- **Tokenizer.**
  - Build it with `CARGO_BUILD_JOBS=4 nice -n 10 maturin develop --release -m riichienv_ext/Cargo.toml`.
  - `riichienv_ext/Cargo.toml` uses a relative path to `third_party/RiichiEnv/riichienv-core`.
- **libriichi (Mortal, AGPL; python module `riichi`).** Built into the venv on 2026-12-07 for the head-to-head arena:
  - `. ~/.cargo/env && CARGO_BUILD_JOBS=4 nice -n 15 maturin develop --release -m libriichi/Cargo.toml --features pymod` (about 30 s).
  - `tests/mortal/test_head_to_head.py` passes (3 tests, CPU).
  - Only AGPL code in `roboichi/agents/` imports it.
- **Not set up in WSL.** The upstream `riichienv` Python package is not installed. It is only needed for the riichienv_ext Python tests, which still run on Windows.

## Running

```bash
cd ~/RoboIchi && . .venv/bin/activate
python -m pytest -q tests/model tests/data          # GPU tests included when the GPU is free
python -u -m roboichi.train.pretrain --config configs/proxy.toml --name X \
    --set train.compile=true --set system.low_priority=true --set system.torch_threads=4 ...
```

- **Day/night.** During the day keep `system.low_priority=true` and `torch_threads=4` with 4 loader workers. Full resources are fine overnight.
- **Sweeps.** `scripts/sweep_queue.sh <run names...>` is the queue used for the WSL sweeps; it holds the exact flags of every WSL run.
- **Hiding the GPU.** On Windows, `CUDA_VISIBLE_DEVICES=` (empty) does **not** hide the GPU; use `CUDA_VISIBLE_DEVICES=-1`.
- **Line endings.** Shell scripts edited on Windows must have LF line endings, or bash in WSL fails with `$'\r'` errors.
- **Fork warning.** DataLoader workers use `fork` on Linux. pytest prints a "multi-threaded fork" DeprecationWarning, but there have been no hangs. If one appears, switch the loader to `multiprocessing_context="forkserver"`.

## Speed check

`PYTHONPATH=. python scripts/bench_speed.py --preset base --tpb 16384 --tps 65536 --nbatch 32 --steps 10 [--warmup 8 --set train.compile=true] [--losses]`

It uses cached real batches (`runs/bench_cache/`), so there are no data waits. `--losses` prints the fixed-batch loss terms for an eager-vs-compile comparison.
