# SPDX-License-Identifier: Apache-2.0
"""M5: supervised pretraining loop.

    python -m roboichi.train.pretrain --config configs/proxy.toml [--set train.max_steps=100] [--resume]

Config = TOML file merged over DEFAULTS, then ``--set a.b=value`` overrides (values parsed as JSON, else string).
Run directory ``<runs_dir>/<name>/``: config.json, metrics.jsonl, ckpt_<step>/ (safetensors checkpoint dirs, see roboichi/train/ckpt.py), best_<step>/ + best.json (model-only export).
"""

import argparse
import copy
import json
import math
import os
import random
import re
import shutil
import time
import tomllib
import warnings
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from itertools import chain, islice
from pathlib import Path

import numpy as np
import torch

from roboichi.data.index import DATA_ROOT
from roboichi.train import ckpt as ckptio
from roboichi.data.pretrain import CURSOR, PretrainDataset, is_skipped, make_loader
from roboichi.model import MahjongModel, preset
from roboichi.data.pretrain import expand_dec_mask
from roboichi.train.moe_spec import SpecCounts
from roboichi.train.muon import BatchedMuon
from roboichi.model.loss import LossConfig, add_denoms, denominators, pretrain_loss, round_rates
from roboichi.model.actions import HEADS as ROUND_HEADS


def _kernel32():
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE  # 64-bit pseudo-handle: default int restype would truncate it
    k.GetCurrentProcess.argtypes = []
    k.SetPriorityClass.argtypes, k.SetPriorityClass.restype = [wintypes.HANDLE, wintypes.DWORD], wintypes.BOOL
    k.GetPriorityClass.argtypes, k.GetPriorityClass.restype = [wintypes.HANDLE], wintypes.DWORD
    return k, k.GetCurrentProcess()


def _set_low_priority(nice=10):
    """Below-normal priority for this process (children inherit it on Windows; set again in workers anyway).
    Linux: raise niceness to at least ``nice`` (idempotent for workers that already inherited it)."""
    if os.name == "nt":
        import ctypes
        k, h = _kernel32()
        if not k.SetPriorityClass(h, 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
            warnings.warn(f"SetPriorityClass failed (error {ctypes.get_last_error()})")
    else:
        cur = os.nice(0)
        if cur < nice:
            os.nice(nice - cur)


def _get_priority_class():
    if os.name != "nt":
        return os.nice(0)
    k, h = _kernel32()
    return k.GetPriorityClass(h)


def worker_init(worker_id, low_priority=True):
    """DataLoader worker: 1 torch thread, optional low priority (module-level so it pickles under spawn)."""
    torch.set_num_threads(1)
    if low_priority:
        _set_low_priority()


def apply_system_limits(sys_cfg):
    """Apply ``system.*`` (low_priority, torch_threads) to the main process; returns the worker_init_fn to use.
    torch_threads = 0 leaves torch and the OMP/MKL environment untouched."""
    n = int(sys_cfg["torch_threads"])
    if n > 0:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(k, str(n))
        torch.set_num_threads(n)
    if sys_cfg["low_priority"]:
        _set_low_priority()
    return partial(worker_init, low_priority=bool(sys_cfg["low_priority"]))


def repo_root():
    """Main checkout root even from a git worktree (where `.git` is a file pointing into the main repo)."""
    here = Path(__file__).resolve().parents[2]
    git = here / ".git"
    if git.is_file():
        target = Path(git.read_text().split("gitdir:", 1)[1].strip())
        return target.parents[2]
    return here


def default_data_root():
    env = os.environ.get("ROBOICHI_DATA_ROOT")
    if env:
        return Path(env)
    return DATA_ROOT if (DATA_ROOT / "index").exists() else repo_root() / "data"


DEFAULTS = {
    "name": "run",
    "runs_dir": "",  # "" -> <main repo>/runs
    "model": {"preset": "proxy"},  # + any ModelConfig field overrides
    "loss": {},                    # LossConfig overrides
    "data": {"index_path": "", "tokens_per_batch": 32768, "num_workers": 4, "seat": "random", "max_len": 2048,
             "history_dropout": 0.15, "suit_perm": "random", "pad_to_multiple": 64, "bucket_size": 128,
             "eval_batches": 16, "eval_workers": 0, "train_split": "train", "val_split": "val",
             # format "round": one sample per (round, seat) (needs model.format = "round"); rounds are shuffled inside blocks of
             # block_games consecutive games (seekable, so resume stays exact); dragon_rot "random" | 0 | 1 | 2 | null (train only)
             "format": "game", "block_games": 64, "dragon_rot": "random"},
    "optim": {"lr_adamw": 1e-3, "lr_muon": 1e-3, "wd_adamw": 0.01, "wd_muon": 0.01, "betas": [0.9, 0.95],
              "muon_momentum": 0.95, "muon_impl": "batched", "muon_workspace_mib": 16, "grad_clip": 1.0, "warmup_steps": 200, "schedule": "cosine",
              "min_lr_ratio": 0.1, "decay_frac": 0.2},
    # optim.muon_impl "batched" (default; roboichi.train.muon.BatchedMuon, NS batched over same-shape matrices, same math and
    # state layout as torch's; muon_workspace_mib caps the stacked fp32 input per chunk) | "torch" (torch.optim.Muon, serial per-matrix NS).
    # system: low_priority -> BELOW_NORMAL (Windows) / nice 10 (Linux) for trainer + loader workers;
    # torch_threads -> torch.set_num_threads in the trainer (loader workers always use 1; 0 = leave torch default).
    # moe: balance "loss" (Switch loss, default) | "bias" (aux-loss-free selection bias, Switch weight forced to 0);
    # bias_update = u in b_i += u*sign(mean_load - load_i); jitter_steps/jitter_eps = router-input noise early on;
    # revive_below > 0 = copy the busiest expert into any expert whose share over the last log window is below it
    # (after optim.warmup_steps); warn_below = log warning threshold on per-expert SLOT share (fraction of top-k
    # assignments; shares sum to 1 over experts), stated for 8 experts (scaled by 8 / n_experts). revive_below is a slot
    # share too and is used as given. At moe_top_k = k > 1 the token-coverage equivalent is k times the slot share.
    # router_optimizer "muon" | "adamw" (which optimizer owns the router weights); router_lr_mult scales the router
    # group's LR; router_wd (null = the owning optimizer's normal wd). Specialization levers: these + loss.w_lb / loss.w_z.
    "moe": {"router_optimizer": "muon", "router_lr_mult": 1.0, "router_wd": None, "balance": "loss", "bias_update": 1e-3, "jitter_steps": 0, "jitter_eps": 0.01,
            "revive_below": 0.0, "revive_noise": 0.01, "warn_below": 0.02},
    "system": {"low_priority": True, "torch_threads": 4},
    "train": {"max_steps": 1000, "tokens_per_step": 131072, "eval_every": 500, "ckpt_every": 500, "keep_last": 3,
              "log_every": 10, "amp": "auto", "compile": False, "device": "auto", "seed": 0, "max_minutes": 0.0,
              # EMA of the weights (opt-in; 0 = off). One extra fp32 copy of the parameters, updated after every successful
              # optimizer step (shadow = raw until ema_start_step). Buffers (MoE route bias) are never averaged: eval/export
              # use the live buffers. ema_eval "both"|"ema"|"raw" (val_ema/... = EMA weights); best_on "auto"|"ema"|"raw"
              # picks the metric for the best export (auto: EMA when it is evaluated).
              "ema_decay": 0.0, "ema_start_step": 0, "ema_eval": "both", "best_on": "auto",
              # init_from: a checkpoint (run / export / checkpoint dir or model.safetensors) whose transformer trunk (prelude,
              # core, coda blocks, loop embedding, final norm) initialises a NEW run; embeddings and heads stay fresh (ignored
              # on --resume, the checkpoint wins). "" = off.
              "init_from": ""},
    # loss.label_smoothing (LossConfig, default 0): eps mass spread over the LEGAL actions only (policy and kan-select);
    # val/policy_nll and loss/policy stay the unsmoothed NLL, the smoothed training loss is loss/policy_smooth.
}


def parse_overrides(pairs):
    d = {}
    for p in pairs:
        key, _, val = p.partition("=")
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        node = d
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = val
    return d


def load_config(path=None, overrides=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "rb") as f:
            cfg = merge_loose(cfg, tomllib.load(f))
    return merge_loose(cfg, parse_overrides(overrides))


def merge_loose(base, over):
    """Like merge, but `model` / `loss` sections accept any key (validated when the dataclasses are built)."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in out:
            raise KeyError(f"unknown config key {k}")
        if isinstance(v, dict) and isinstance(out[k], dict):
            if k in ("model", "loss"):
                out[k].update(v)
            else:
                for kk, vv in v.items():
                    if kk not in out[k]:
                        raise KeyError(f"unknown config key {k}.{kk}")
                    out[k][kk] = vv
        else:
            out[k] = v
    return out


def lr_scale(step, o, total):
    """Warmup then cosine (or WSD: stable, then linear decay over the last decay_frac) to min_lr_ratio."""
    if step < o["warmup_steps"]:
        return (step + 1) / max(1, o["warmup_steps"])
    t = min(1.0, (step - o["warmup_steps"]) / max(1, total - o["warmup_steps"]))
    lo = o["min_lr_ratio"]
    if o["schedule"] == "cosine":
        return lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * t))
    if o["schedule"] == "wsd":
        d = 1 - o["decay_frac"]
        return 1.0 if t < d else lo + (1 - lo) * (1 - (t - d) / max(1e-9, o["decay_frac"]))
    raise ValueError(f"unknown schedule {o['schedule']}")


def build_optimizers(model, o, moe=None):
    moe = moe or {}
    r_opt, r_mult, r_wd = moe.get("router_optimizer", "muon"), moe.get("router_lr_mult", 1.0), moe.get("router_wd")
    if r_opt not in ("muon", "adamw"):
        raise ValueError(f"moe.router_optimizer must be 'muon' or 'adamw', got {r_opt!r}")
    split = r_opt == "adamw" or r_mult != 1.0 or r_wd is not None  # default: router stays in the plain Muon group
    muon, adam_decay, adam_nodecay, router = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if split and name.startswith("backbone.core") and name.endswith("ffn.router.weight"):
            router.append(p)
            continue
        in_block = name.startswith(("backbone.prelude", "backbone.core", "backbone.coda"))
        if in_block and p.ndim in (2, 3):
            muon.append(p)            # attention / FFN / router matrices; stacked [E, m, n] expert params (one matrix per expert)
        elif p.ndim >= 2 and not name.startswith(("embed.cat", "embed.tile")):
            adam_decay.append(p)      # heads, embedding-side MLPs
        else:
            adam_nodecay.append(p)    # embeddings, norms, biases, loop/meld-slot params
    opts = {}
    groups = [{"params": adam_decay, "weight_decay": o["wd_adamw"]}, {"params": adam_nodecay, "weight_decay": 0.0}]
    if router and r_opt == "adamw":
        groups.append({"params": router, "lr": o["lr_adamw"] * r_mult,
                       "weight_decay": o["wd_adamw"] if r_wd is None else r_wd})
    elif router:
        muon_groups = [{"params": muon}] if muon else []
        muon_groups.append({"params": router, "lr": o["lr_muon"] * r_mult,
                            "weight_decay": o["wd_muon"] if r_wd is None else r_wd})
        muon = muon_groups
    if muon:
        impl = o.get("muon_impl", "batched")
        if impl not in ("batched", "torch"):
            raise ValueError(f"optim.muon_impl must be 'batched' or 'torch', got {impl!r}")
        if impl == "torch" and any(p.ndim == 3 for g_ in muon for p in (g_["params"] if isinstance(g_, dict) else [g_])):
            raise ValueError("optim.muon_impl='torch' cannot take the stacked 3-D expert parameters; use 'batched'")
        muon_cls = BatchedMuon if impl == "batched" else torch.optim.Muon
        extra = {"workspace_mib": o.get("muon_workspace_mib", 16)} if impl == "batched" else {}
        opts["muon"] = muon_cls(muon, **extra, lr=o["lr_muon"], weight_decay=o["wd_muon"],
                                momentum=o["muon_momentum"], adjust_lr_fn="match_rms_adamw")
    opts["adamw"] = torch.optim.AdamW(groups, lr=o["lr_adamw"], betas=tuple(o["betas"]))
    return opts


def to_device(batch, device):
    return {k: to_device(v, device) if isinstance(v, dict) else v.to(device, non_blocking=True)
            for k, v in batch.items()}


MOE_KEYS = ("valid_n", "assign", "psum", "ent_sum", "rows")


def moe_summary(valid_n, assign, psum, ent_sum):
    """Shares and router entropies from window/eval sums (token-weighted): valid_n [C], assign / psum [C, E],
    ent_sum [C]. Entropy of the aggregate mean probability is computed once, from the summed probabilities."""
    n = valid_n.clamp(min=1)
    mp = psum / n[:, None]
    return {"share": assign / n[:, None], "ent_tok": ent_sum / n,
            "ent_mean": -(mp * mp.clamp(min=1e-12).log()).sum(-1)}


def rng_state():
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "python": random.getstate()}


def set_rng_state(s):
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def _nonneg_int(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


class Trainer:
    def __init__(self, cfg, run_dir, train_factory=None, val_batches=None, device=None):
        """train_factory(epoch) -> iterator of CPU micro-batches; val_batches: list of CPU batches.
        Both default to the real loaders (built lazily from cfg)."""
        self.cfg, self.run_dir = cfg, Path(run_dir)
        t, o = cfg["train"], cfg["optim"]
        self.device = torch.device(device or (("cuda" if torch.cuda.is_available() else "cpu")
                                              if t["device"] == "auto" else t["device"]))
        self.worker_init_fn = apply_system_limits(cfg["system"])
        torch.manual_seed(t["seed"])
        np.random.seed(t["seed"])
        random.seed(t["seed"])
        mcfg = dict(cfg["model"])
        mcfg["moe_balance"] = cfg["moe"]["balance"]
        self.mcfg = preset(mcfg.pop("preset"), **mcfg)
        self.round = self.mcfg.format == "round"
        if self.round != (cfg["data"]["format"] == "round"):
            raise ValueError(f"model.format ({self.mcfg.format!r}) and data.format ({cfg['data']['format']!r}) must match")
        self.model = MahjongModel(self.mcfg)
        if t["init_from"]:
            self.warm_start(t["init_from"])
        self.model = self.model.to(self.device)
        self.fwd = torch.compile(self.model) if t["compile"] else self.model
        self.lcfg = LossConfig(**cfg["loss"])
        if cfg["moe"]["balance"] == "bias":
            self.lcfg.w_lb = 0.0  # the bias replaces the Switch loss; z-loss stays
        self.moe = self.mcfg.moe  # False: dense core (core_ffn="dense") -> no routing, balance, revival or MoE statistics
        self._win = None  # pending revival/warning window: [valid tokens [n_core], assignments [n_core, E]]
        self.opts = build_optimizers(self.model, o, cfg["moe"])
        self._init_ema()
        sched = lambda s: lr_scale(s, o, t["max_steps"])  # noqa: E731
        self.scheds = {k: torch.optim.lr_scheduler.LambdaLR(v, sched) for k, v in self.opts.items()}
        amp = t["amp"]
        cuda = self.device.type == "cuda"
        if amp == "auto":
            amp = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if cuda else "none"
        self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[amp]
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16" and cuda)
        d = cfg["data"]
        self.step = self.epoch = self.batch_in_epoch = self.attempts = 0
        self.best_val = float("inf")
        self.best_step = None  # step of the model in the best export
        self.best_weights = "raw"  # which weights the best export holds: "raw" | "ema"
        self._skip = 0
        self._cursors = self._cursors_saved = None  # per-worker loader positions (see _fast_forward)
        self._index_id = None
        self.train_factory = train_factory
        self._val = val_batches
        self.stream = None
        self._train_ds = None
        for key in ("tokens_per_step",):
            v = cfg["train"][key]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"train.{key} must be a positive integer, got {v!r}")
        v = cfg["data"]["tokens_per_batch"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"data.tokens_per_batch must be a positive integer, got {v!r}")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(str(self.run_dir / "tb"))
        except Exception:
            pass

    TRUNK_PREFIXES = ("backbone.prelude.", "backbone.core.", "backbone.coda.", "backbone.norm.", "backbone.loop_embed.")

    def warm_start(self, path):
        """Copy only the transformer trunk of a checkpoint (any format) into the fresh model; embeddings and heads stay
        random. Goes through ``load_state_dict`` so old-layout MoE weights are stacked as usual."""
        sd = {k: v for k, v in ckptio.load_model_weights(path).items() if k.startswith(self.TRUNK_PREFIXES)}
        res = self.model.load_state_dict(sd, strict=False)
        missing = [k for k in res.missing_keys if k.startswith(self.TRUNK_PREFIXES)]
        if res.unexpected_keys or missing:
            raise ValueError(f"init_from {path}: trunk does not match this model (unexpected {res.unexpected_keys}, missing {missing})")
        print(f"init_from {path}: copied {len(sd)} trunk tensors (embeddings and heads fresh)", flush=True)

    # ---- data -----------------------------------------------------------------------------------------------
    def _index_path(self):
        p = self.cfg["data"]["index_path"]
        return Path(p) if p else default_data_root() / "index" / "games.npz"

    def index_identity(self):
        """Resolved training index path + sha256 of the arrays that define the stream (not file mtime/bytes)."""
        if self.train_factory is not None:
            return None  # injected batches (tests): no dataset
        if self._index_id is None:
            import hashlib
            from roboichi.data.index import load_index
            path = self._index_path().resolve()
            idx = load_index(path)
            h = hashlib.sha256()
            for k in ("shard", "local", "keep", "split"):
                h.update(np.ascontiguousarray(idx[k]).tobytes())
            h.update("\0".join(map(str, idx["shards"])).encode())
            h.update(str(idx["shards_dir"]).encode())
            self._index_id = {"path": str(path), "sha256": h.hexdigest()}
        return self._index_id

    def _default_train_factory(self, epoch, skip=0, cursors=None):
        d = self.cfg["data"]
        ds = PretrainDataset(self._index_path(), d["train_split"], seat=d["seat"], suit_perm=d["suit_perm"],
                             history_dropout=d["history_dropout"], max_len=d["max_len"], seed=self.cfg["train"]["seed"],
                             epoch=epoch, **self._round_kwargs())
        self._train_ds = ds
        loader = make_loader(ds, d["tokens_per_batch"], d["num_workers"], d["pad_to_multiple"], d["bucket_size"],
                             pin_memory=self.device.type == "cuda", worker_init_fn=self.worker_init_fn, skip=skip,
                             cursors=cursors, track=True)
        # Dedicated generator: creating the iterator must not consume (or depend on) the global torch RNG.
        loader.generator = torch.Generator().manual_seed(self.cfg["train"]["seed"] * 1_000_003 + epoch)
        return iter(loader)

    def _round_kwargs(self):
        d = self.cfg["data"]
        return {"format": "round", "block_games": d["block_games"], "dragon_rot": d["dragon_rot"]} if self.round else {}

    def val_batches(self):
        if self._val is None:
            d = self.cfg["data"]
            ds = PretrainDataset(self._index_path(), d["val_split"], seat=d["seat"] if self.round else "random",
                                 max_len=d["max_len"], seed=0, **self._round_kwargs())
            loader = make_loader(ds, d["tokens_per_batch"], d["eval_workers"], d["pad_to_multiple"],
                                 d["bucket_size"], pin_memory=False, worker_init_fn=self.worker_init_fn)
            loader.generator = torch.Generator().manual_seed(12345)
            self._val = list(islice(iter(loader), d["eval_batches"]))
        return self._val

    def _n_workers(self):
        return max(1, int(self.cfg["data"]["num_workers"]))

    def _placeholders(self, it, n):
        """Consume ``n`` leading placeholders; the iterator back (with the first real batch put back), or None if
        the stream does not line up (a worker ran dry inside the skipped range)."""
        got = [is_skipped(next(it, None)) for _ in range(n)]
        first = next(it, None)
        if all(got) and (first is None or not is_skipped(first)):
            return it if first is None else chain([first], it)
        return None

    def _usable_cursors(self, skip):
        """Saved loader cursors that exactly describe ``skip`` consumed batches of this epoch, else None."""
        c, w = self._cursors_saved, self._n_workers()
        if not c or len(c) != w or self.train_factory is not None:
            return None
        for k, cur in enumerate(c):
            expect = (skip - k + w - 1) // w if skip > k else 0
            if (cur["n"] if cur else 0) != expect:
                return None
            if cur is not None and not (
                cur.get("w") == k and _nonneg_int(cur.get("offset")) and _nonneg_int(cur.get("idx"))
                and isinstance(cur.get("rng"), dict) and "bit_generator" in cur["rng"]
            ):
                return None
        return c

    def _fast_forward(self, skip):
        """Iterator positioned after ``skip`` batches of the current epoch (resume), fastest path first:
        1. saved per-worker cursors: each worker restarts after its last consumed batch, reading only that window
           (seconds); ``skip % workers`` leading placeholders restore whose turn it is;
        2. placeholders: the skipped batches are still formed but not collated or sent (checkpoints without cursors);
        3. full replay (a misaligned stream, or an injected train_factory)."""
        w = self._n_workers()
        cursors = self._usable_cursors(skip)
        if cursors is not None:
            it = self._placeholders(iter(self._default_train_factory(self.epoch, skip=skip % w, cursors=cursors)), skip % w)
            if it is not None:
                print(f"resume: loader cursors, {skip} batches skipped without reading them", flush=True)
                self._cursors = list(cursors)
                return it
            print("resume: loader cursors misaligned; skipping with placeholders", flush=True)
        if self.train_factory is None:
            it = self._placeholders(iter(self._default_train_factory(self.epoch, skip=skip)), skip)
            if it is not None:
                return it
            print(f"resume: placeholder fast-forward misaligned; replaying {skip} full batches", flush=True)
        it = iter((self.train_factory or self._default_train_factory)(self.epoch))
        for _ in range(skip):  # deterministic stream: replay
            next(it)
        return it

    def _micro_batches(self):
        factory = self.train_factory or self._default_train_factory
        while True:
            self._cursors = [None] * self._n_workers()  # _fast_forward keeps the saved ones if it resumes from them
            it = self._fast_forward(self._skip) if self._skip else iter(factory(self.epoch))
            self.batch_in_epoch, self._skip = self._skip, 0
            for b in it:
                self.batch_in_epoch += 1
                cur = b.pop(CURSOR, None) if isinstance(b, dict) else None
                if cur is not None:
                    self._cursors[cur["w"]] = cur
                yield b
            self.epoch += 1
            self.batch_in_epoch = 0
            self._cursors_saved = None

    # ---- EMA ------------------------------------------------------------------------------------------------
    def _init_ema(self):
        t = self.cfg["train"]
        d = t["ema_decay"]
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not 0.0 <= d < 1.0:
            raise ValueError(f"train.ema_decay must be in [0, 1), got {d!r}")
        s0 = t["ema_start_step"]
        if isinstance(s0, bool) or not isinstance(s0, int) or s0 < 0:
            raise ValueError(f"train.ema_start_step must be a non-negative integer, got {s0!r}")
        if t["ema_eval"] not in ("both", "ema", "raw") or t["best_on"] not in ("auto", "ema", "raw"):
            raise ValueError(f"train.ema_eval must be both|ema|raw and train.best_on auto|ema|raw, got {t['ema_eval']!r} / {t['best_on']!r}")
        self.ema = None
        if d == 0:
            return
        if (t["best_on"] == "ema" and t["ema_eval"] == "raw") or (t["best_on"] == "raw" and t["ema_eval"] == "ema"):
            raise ValueError(f"train.best_on={t['best_on']!r} needs weights that train.ema_eval={t['ema_eval']!r} does not evaluate")
        params = list(self.model.parameters())  # unique parameters (tied weights once)
        if any(p.dtype != torch.float32 for p in params):
            raise ValueError("train.ema_decay > 0 needs float32 parameters (exact swap and fp32 shadow)")
        self.ema = [p.detach().clone() for p in params]  # the single extra copy of the weights
        self._ema_params = params
        self._ema_names = [n for n, _ in self.model.named_parameters()]

    def best_on_ema(self):
        """Whether best-checkpoint selection (and the best export) uses the EMA weights."""
        t = self.cfg["train"]
        return self.ema is not None and (t["best_on"] == "ema" or (t["best_on"] == "auto" and t["ema_eval"] != "raw"))

    @torch.no_grad()
    def ema_update(self):
        """Call after each successful optimizer step (self.step already incremented): shadow = raw up to
        ``ema_start_step``, then shadow <- shadow + (1 - decay) * (param - shadow)."""
        if self.ema is None:
            return
        ps = [p.detach() for p in self._ema_params]
        if self.step <= self.cfg["train"]["ema_start_step"]:
            torch._foreach_copy_(self.ema, ps)
        else:
            torch._foreach_lerp_(self.ema, ps, 1.0 - self.cfg["train"]["ema_decay"])

    @torch.no_grad()
    def _ema_swap(self):
        for p, e in zip(self._ema_params, self.ema):  # per-tensor temp only: no second full copy
            tmp = p.detach().clone()
            p.copy_(e)
            e.copy_(tmp)

    @contextmanager
    def ema_weights(self):
        """Parameters temporarily hold the EMA weights (buffers stay live); the raw weights come back bit-exact."""
        self._ema_swap()
        try:
            yield
        finally:
            self._ema_swap()

    def _with_params(self, named):
        """Model state dict with parameters taken from ``named`` (unique parameter name -> tensor); buffers are live."""
        first, alias = {}, {}
        for n, p in self.model.named_parameters(remove_duplicate=False):
            alias[n] = first.setdefault(id(p), n)  # tied parameters share one entry
        return {k: (named[alias[k]] if k in alias else v) for k, v in self.model.state_dict().items()}

    def ema_state_dict(self):
        """Full model state dict with the EMA parameters; buffers (route bias, ...) are the live values."""
        return self._with_params(dict(zip(self._ema_names, self.ema)))

    def _export_weights(self, weights, saved_ema=None):
        """(state dict, header/config metadata) of the best export for ``weights`` in {"raw", "ema"}. ``saved_ema``
        (name -> tensor, from a checkpoint) supplies the shadow when EMA is not enabled in this process."""
        if weights == "ema" and (self.ema is not None or saved_ema is not None):
            t = self.cfg["train"]
            sd = self.ema_state_dict() if self.ema is not None else self._with_params(saved_ema)
            return sd, {"weights": "ema", "ema_decay": t["ema_decay"], "ema_start_step": t["ema_start_step"]}
        return self.model.state_dict(), {"weights": "raw"}

    def best_source(self):
        """Weights the best-checkpoint metric is computed on right now: "ema" | "raw"."""
        return "ema" if self.best_on_ema() else "raw"

    # ---- steps ----------------------------------------------------------------------------------------------
    def _autocast(self):
        return torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None)

    def _window(self):
        """Pull micro-batches until the real-token budget of one optimizer step is reached."""
        budget, window, tokens = self.cfg["train"]["tokens_per_step"], [], 0
        while tokens < budget:
            b = next(self.stream)
            window.append(b)
            tokens += int(b["attention_mask"].sum())
        return window, tokens

    def train_step(self):
        self.model.train()
        if self.stream is None:
            self.stream = self._micro_batches()
        for opt in self.opts.values():
            opt.zero_grad(set_to_none=True)
        t0 = time.time()  # end-to-end: includes window collection and denominators
        window, tokens = self._window()
        denoms = {}
        for b in window:
            denoms = add_denoms(denoms, denominators(b))
        acc, padded = {}, sum(b["attention_mask"].numel() for b in window)
        mo = self.cfg["moe"]
        jit = mo["jitter_eps"] if self.step < mo["jitter_steps"] else 0.0
        cores = [blk.ffn for blk in self.model.backbone.core] if self.moe else []
        for f in cores:
            f.jitter = jit
        mc = None  # window sums of the routing statistics: valid_n, assign, psum, ent_sum, rows
        fwd_kw = {"next_token": self._next_token()} if self.round else {}
        for b in window:
            b = to_device(b, self.device)
            with self._autocast():
                out = self.fwd(b, **fwd_kw)
                loss, terms, _ = pretrain_loss(out, b, self.lcfg, self.model.heads.hl, denoms)
            self.scaler.scale(loss).backward()
            if self.moe:
                part = [out[k].detach().float() for k in MOE_KEYS]
                mc = part if mc is None else [m + p for m, p in zip(mc, part)]
            terms["total"] = loss.detach()
            for k, v in terms.items():  # stays on device; fetched once per optimizer step
                acc[k] = acc[k] + v if k in acc else v
        for opt in self.opts.values():
            self.scaler.unscale_(opt)
        gn_t = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["optim"]["grad_clip"])
        keys = list(acc)  # one host transfer: loss terms, grad norm and the routing statistics
        flat = torch.cat([torch.stack([acc[k].float() for k in keys]), torch.as_tensor(gn_t, device=self.device).float().reshape(1),
                          *[m.reshape(-1) for m in (mc or [])]]).tolist()
        acc = dict(zip(keys, flat[:len(keys)]))
        gn = flat[len(keys)]
        shapes, off, mcpu = [m.shape for m in (mc or [])], len(keys) + 1, []
        for sh_ in shapes:
            n_ = int(np.prod(sh_))
            mcpu.append(torch.tensor(flat[off:off + n_]).reshape(sh_))
            off += n_
        sm = None
        if self.moe:
            valid_n, assign, psum, ent_sum, rows = mcpu
            sm = moe_summary(valid_n, assign, psum, ent_sum)
        frozen = []  # an expert that got no rows all window must not be touched by the optimizers: snapshot its slice
        for f, row in zip(cores, rows if self.moe else []):  # (stacked expert params carry it as an all-zero gradient slice)
            for e in torch.nonzero(row == 0).flatten().tolist():
                for p in (f.experts_up, f.experts_down):
                    sts = [st for opt in self.opts.values() if (st := opt.state.get(p)) is not None and "momentum_buffer" in st]
                    frozen.append((p, e, p[e].detach().clone(), [(st, st["momentum_buffer"][e].clone()) for st in sts]))
        scale_before = self.scaler.get_scale() if self.scaler.is_enabled() else None
        ok = math.isfinite(gn)
        if ok:
            for opt in self.opts.values():
                self.scaler.step(opt)
        self.scaler.update()
        with torch.no_grad():
            for p, e, w0, sts in frozen:
                p[e].copy_(w0)
                for st, m0 in sts:
                    st["momentum_buffer"][e].copy_(m0)
                for opt in self.opts.values():  # a buffer first created by this very step starts at zero
                    if not sts and (st := opt.state.get(p)) is not None and "momentum_buffer" in st:
                        st["momentum_buffer"][e].zero_()
        if scale_before is not None and self.scaler.get_scale() < scale_before:
            ok = False  # fp16 overflow: GradScaler skipped the update
        self.attempts += 1
        if ok:  # skipped updates consume neither the LR schedule nor the step budget (nor the routing bias)
            for s_ in self.scheds.values():
                s_.step()
            self.step += 1
            self.ema_update()
            if self.moe and mo["balance"] == "bias":  # selection-bias update from this window's loads
                for f, load in zip(cores, sm["share"]):
                    f.update_bias(load, mo["bias_update"])
            if self.moe:
                w = self._win
                self._win = [m.clone() for m in (valid_n, assign)] if w is None else [a_ + b_ for a_, b_ in zip(w, (valid_n, assign))]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        rec = {"step": self.step, "attempt": self.attempts, "skipped": not ok, "epoch": self.epoch,
               **{f"loss/{k}": v for k, v in acc.items()},
               "grad_norm": gn, "lr_adamw": self.opts["adamw"].param_groups[0]["lr"],
               "tokens": tokens, "tokens_per_s": tokens / dt, "padded_tokens_per_s": padded / dt, "step_s": dt,
               "microbatches": len(window)}
        if self.moe:
            rec["moe/share"] = sm["share"].round(decimals=4).tolist()
            rec["moe/ent_tok"] = sm["ent_tok"].round(decimals=4).tolist()
            rec["moe/ent_mean"] = sm["ent_mean"].round(decimals=4).tolist()
            rec["moe/min_share"], rec["moe/max_share"] = float(sm["share"].min()), float(sm["share"].max())
        if self.round and self._train_ds is not None:  # rounds dropped by the loader workers so far (this epoch)
            rec.update({f"data/rounds_{k}": v for k, v in self._train_ds.drop_stats().items()})
        if self.device.type == "cuda":
            rec["mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        return rec

    def revive_dead(self, share):
        """share [n_core, E] = slot share (fraction of top-k assignments) over the last log window. Returns list of (block, expert, source) revived."""
        mo, done = self.cfg["moe"], []
        for j, blk in enumerate(self.model.backbone.core):
            for e in torch.nonzero(share[j] < mo["revive_below"]).flatten().tolist():
                src = int(share[j].argmax())
                if src == e:
                    continue
                blk.ffn.revive(e, src, mo["revive_noise"])
                self._ema_reset_revived(blk.ffn, e)
                for opt in self.opts.values():  # stale optimizer state belongs to the old weights
                    for p in (blk.ffn.experts_up, blk.ffn.experts_down):  # stacked: reset only expert e's slice
                        for v in opt.state.get(p, {}).values():
                            if torch.is_tensor(v) and v.shape == p.shape:
                                v[e].zero_()
                    for v in opt.state.get(blk.ffn.router.weight, {}).values():  # only the revived router row
                        if torch.is_tensor(v) and v.shape == blk.ffn.router.weight.shape:
                            v[e].zero_()
                done.append((j, e, src))
        return done

    @torch.no_grad()
    def _ema_reset_revived(self, ffn, e):
        """Revival replaces expert e and its router row in the raw weights: the shadow slices are reset to those
        revived raw values (the pre-revival average describes a different expert), whatever the EMA phase."""
        if self.ema is None:
            return
        idx = {id(p): i for i, p in enumerate(self._ema_params)}
        for p in (ffn.experts_up, ffn.experts_down):  # stacked: only expert e's slice
            self.ema[idx[id(p)]][e].copy_(p.detach()[e])
        r = ffn.router.weight
        self.ema[idx[id(r)]][e].copy_(r.detach()[e])

    def warn_shares(self, share, where):
        lo = self.cfg["moe"]["warn_below"] * 8 / self.mcfg.n_experts  # slot share: 2% at 8 experts; scales with the uniform share
        for j, row in enumerate(torch.as_tensor(share).reshape(-1, torch.as_tensor(share).shape[-1])):
            bad = torch.nonzero(row < lo).flatten().tolist()
            if bad:
                print(f"WARNING {where}: core block {j} experts {bad} below {lo:.2%} slot share (fraction of top-k assignments; token coverage = k x slot share) "
                      f"({[round(float(row[e]), 4) for e in bad]})", flush=True)

    def _next_token(self):
        """The next-token head is only computed when some next-token loss weight is non-zero."""
        return any(getattr(self.lcfg, k) for k in ("w_next_kind", "w_next_actor", "w_next_tile"))

    @torch.no_grad()
    def _evaluate_round(self):
        """Round-format validation: per-head NLL / accuracy, joint NLL, riichi / call / pass rates, aux terms."""
        self.model.eval()
        heads_n = {"turn_action": "turn_action", "discard": "discard", "response": "response", "kan_select": "kan_select",
                   "discard_copy": "discard_copy", "call_red": "call_red"}
        sums, den, other, rates, n_dec, nb, mc = {}, {}, {}, {}, 0, 0, None
        n_nonforced = dict.fromkeys(ROUND_HEADS, 0)
        spec = SpecCounts(self.mcfg.n_core, self.mcfg.n_experts, self.device) if self.moe else None
        for cpu in self.val_batches():
            b = to_device(cpu, self.device)
            d = denominators(b)
            with self._autocast():
                out = self.fwd(b, next_token=self._next_token())
                _, terms, _ = pretrain_loss(out, b, self.lcfg, self.model.heads.hl)
            for h in ROUND_HEADS:
                for key in (h, f"acc_{h}"):
                    sums[key] = sums.get(key, 0.0) + float(terms[key]) * max(d[h], 1e-6)
                den[h] = den.get(h, 0.0) + d[h]
            for key in ("joint_nll", "joint_nll_full"):
                sums[key] = sums.get(key, 0.0) + float(terms[key]) * max(d["joint"], 1e-6)
            den["joint"] = den.get("joint", 0.0) + d["joint"]
            for k, v in terms.items():
                if k not in sums and k not in ("total", "policy") and not k.startswith(("acc_", "joint_")) and k not in heads_n:
                    other[k] = other.get(k, 0.0) + float(v)
            for h_i, h in enumerate(ROUND_HEADS):
                n_nonforced[h] += int((b["dec_hw"][:, h_i] > 0).sum())
            for k, v in round_rates(out, b).items():
                rates[k] = rates.get(k, 0.0) + v
            n_dec += len(b["dec_weight"])
            if self.moe:
                part = [out[k].float().cpu() for k in MOE_KEYS[:4]]
                spec.add(out, b)
                mc = part if mc is None else [m + p for m, p in zip(mc, part)]
            nb += 1
        div = lambda a, b: float(a / b) if b else None  # noqa: E731
        rec = {"val/joint_nll": div(sums.get("joint_nll", 0.0), den.get("joint", 0.0)),
               "val/joint_nll_full": div(sums.get("joint_nll_full", 0.0), den.get("joint", 0.0)), "val/n_decisions": n_dec}
        rec["val/policy_nll"] = rec["val/joint_nll"]  # the key older tooling reads
        for h in ROUND_HEADS:
            rec[f"val/{h}_nll"] = div(sums.get(h, 0.0), den.get(h, 0.0))
            rec[f"val/{h}_acc"] = div(sums.get(f"acc_{h}", 0.0), den.get(h, 0.0))
            rec[f"val/{h}_n"] = n_nonforced[h]
        for name in ("riichi", "call", "pass"):
            n = rates.get(f"{name}_n", 0.0)
            rec[f"val/{name}_n"] = int(n)
            rec[f"val/{name}_rate_pred"] = div(rates.get(f"{name}_pred", 0.0), n)
            rec[f"val/{name}_rate_human"] = div(rates.get(f"{name}_human", 0.0), n)
        for k, v in other.items():
            rec[f"val/{k}"] = v / max(nb, 1)
        if mc is not None:
            sm = moe_summary(*mc)
            rec["val/expert_usage"] = sm["share"].round(decimals=4).tolist()
            rec["val/router_ent_tok"] = sm["ent_tok"].round(decimals=4).tolist()
            rec["val/router_ent_mean"] = sm["ent_mean"].round(decimals=4).tolist()
            self.warn_shares(sm["share"], "val")
            rec.update(spec.result())
        self.model.train()
        return rec

    @torch.no_grad()
    def evaluate(self):
        """Validation metrics of the live (raw) weights, keys ``val/...``."""
        if self.round:
            return self._evaluate_round()
        self.model.eval()
        n_cls = 7
        S = {"nll": 0.0, "w": 0.0, "acc_w": 0.0, "n": 0, "correct": 0, "kan_n": 0, "kan_c": 0, "kan_forced": 0,
             "wt_n": np.zeros(3), "wt_c": np.zeros(3), "bit_n": np.zeros(n_cls), "bit_c": np.zeros(n_cls)}
        terms_sum, nb, mc = {}, 0, None
        spec = SpecCounts(self.mcfg.n_core, self.mcfg.n_experts, self.device) if self.moe else None
        for cpu in self.val_batches():
            b = to_device(cpu, self.device)
            with self._autocast():
                out = self.fwd(b)
                _, terms, ex = pretrain_loss(out, b, self.lcfg, self.model.heads.hl)
            w, ce, ok = b["dec_weight"].float(), ex["ce"].float(), ex["correct"].float()
            pos = w > 0  # forced rows (weight 0) may carry masked-out targets (inf CE): never multiply them
            S["nll"] += float(torch.where(pos, ce, 0.0).mul(w).sum()); S["w"] += float(w.sum())
            S["acc_w"] += float((w * ok).sum())
            S["n"] += len(w); S["correct"] += float(ok.sum())
            ks = b["dec_kan_select"]
            legal_tiles = expand_dec_mask(b["dec_mask"])[:, :34].sum(-1)
            comp = ks & (legal_tiles >= 2)
            S["kan_n"] += int(comp.sum()); S["kan_c"] += float(ok[comp].sum())
            S["kan_forced"] += int((ks & ~comp).sum())
            wi = (w.round().long()).clamp(0, 2)
            for i in range(3):
                S["wt_n"][i] += int((wi == i).sum()); S["wt_c"][i] += float(ok[wi == i].sum())
            cls = b["dec_class"].long()
            for i in range(n_cls):
                m = ((cls >> i) & 1).bool()
                S["bit_n"][i] += int(m.sum()); S["bit_c"][i] += float(ok[m].sum())
            for k, v in terms.items():
                terms_sum[k] = terms_sum.get(k, 0.0) + float(v)
            if self.moe:
                part = [out[k].float().cpu() for k in MOE_KEYS[:4]]
                spec.add(out, b)
                mc = part if mc is None else [m + p for m, p in zip(mc, part)]
            nb += 1
        div = lambda a, b: float(a / b) if b else None  # noqa: E731
        names = ["forced", "all_last", "call", "riichi", "push_fold", "near_tenpai", "extra"]
        rec = {"val/policy_nll": div(S["nll"], S["w"]), "val/acc_weighted": div(S["acc_w"], S["w"]),
               "val/acc": div(S["correct"], S["n"]), "val/kan_select_acc": div(S["kan_c"], S["kan_n"]), "val/kan_select_n": S["kan_n"],
               "val/kan_select_forced": S["kan_forced"],
               "val/n_decisions": S["n"]}
        for i in range(3):
            rec[f"val/acc_w{i}"] = div(S["wt_c"][i], S["wt_n"][i])
        for i, nme in enumerate(names):
            rec[f"val/acc_{nme}"] = div(S["bit_c"][i], S["bit_n"][i])
        for k, v in terms_sum.items():
            rec[f"val/{k}"] = v / max(nb, 1)
        if mc is not None:  # token-weighted over the whole validation set
            sm = moe_summary(*mc)
            rec["val/expert_usage"] = sm["share"].round(decimals=4).tolist()
            rec["val/router_ent_tok"] = sm["ent_tok"].round(decimals=4).tolist()
            rec["val/router_ent_mean"] = sm["ent_mean"].round(decimals=4).tolist()
            self.warn_shares(sm["share"], "val")
            rec.update(spec.result())
        self.model.train()
        return rec

    def evaluate_all(self):
        """Raw metrics (``val/...``) and/or EMA metrics (``val_ema/...``) according to train.ema_eval."""
        mode = self.cfg["train"]["ema_eval"] if self.ema is not None else "raw"
        rec = {}
        if mode in ("raw", "both"):
            rec.update(self.evaluate())
        if mode in ("ema", "both"):
            with self.ema_weights():
                rec.update({"val_ema/" + k[4:]: v for k, v in self.evaluate().items()})
        return rec

    # ---- checkpointing --------------------------------------------------------------------------------------
    def state(self):
        """Everything except the model weights (those go to model.safetensors)."""
        return {"opt": {k: v.state_dict() for k, v in self.opts.items()},
                "scheds": {k: v.state_dict() for k, v in self.scheds.items()}, "scaler": self.scaler.state_dict(),
                "step": self.step, "epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch,
                "loader_cursors": self._cursors,
                "best_val": self.best_val, "best_step": self.best_step, "best_weights": self.best_weights, "best_src": self.best_source(), "attempts": self.attempts, "rng": rng_state(), "config": self.cfg,
                "index": self.index_identity(),
                **({"ema": dict(zip(self._ema_names, self.ema))} if self.ema is not None else {}),
                # pending revival/warning window (only needed for resume equivalence when revival is on)
                "moe_window": ([w.cpu() for w in self._win] if self._win is not None and self.cfg["moe"]["revive_below"] > 0
                               else None)}

    def save(self, best=False):
        path = self.run_dir / f"ckpt_{self.step:08d}_{self.attempts:08d}"  # (step, attempts) identifies the state
        ckptio.clean_tmp(self.run_dir)
        if best:
            self.best_step = self.step  # recorded in the checkpoint so a failed export is redone on resume
            self.best_weights = "ema" if self.best_on_ema() else "raw"
        if path not in self.checkpoints():  # same step already saved: keep that immutable generation
            if path.exists():
                shutil.rmtree(path)  # incomplete / unrecognised leftover with this name
            ckptio.save_checkpoint(path, self.model.state_dict(), self.state(), self.step, self.cfg, attempts=self.attempts)
        if best:
            sd, extra = self._export_weights(self.best_weights)
            ckptio.publish_best(self.run_dir, sd, self.step, self.cfg, extra=extra)
        for old in self.checkpoints()[:-self.cfg["train"]["keep_last"]]:  # only after the new one is published
            shutil.rmtree(old, ignore_errors=True)
        return path

    def checkpoints(self):
        return ckptio.list_checkpoints(self.run_dir)

    def latest(self):
        ckpts = self.checkpoints()
        return ckpts[-1] if ckpts else None

    STREAM_KEYS = {"data": ("tokens_per_batch", "num_workers", "seat", "max_len", "history_dropout", "suit_perm",
                            "pad_to_multiple", "bucket_size", "train_split", "format", "block_games", "dragon_rot"),
                   "train": ("seed", "tokens_per_step")}
    # keys added after older checkpoints were written: the value those checkpoints implicitly had
    STREAM_LEGACY = {("data", "format"): "game", ("data", "block_games"): 64, ("data", "dragon_rot"): "random"}

    def check_stream_config(self, saved, saved_index=None):
        """The saved (epoch, batch offset) only identifies the same batches under the same stream settings."""
        have = lambda sec, k: saved[sec][k] if k in saved[sec] else self.STREAM_LEGACY[(sec, k)]  # noqa: E731
        ignore = lambda sec, k: not self.round and k in ("block_games", "dragon_rot")  # noqa: E731  game format: unused
        bad = [f"{sec}.{k}: saved {have(sec, k)!r} != current {self.cfg[sec][k]!r}"
               for sec, keys in self.STREAM_KEYS.items() for k in keys
               if have(sec, k) != self.cfg[sec][k] and not ignore(sec, k)]
        if bad:
            raise ValueError("cannot resume: data-stream settings changed: " + "; ".join(bad))
        mine = self.index_identity()
        if mine is not None and saved_index != mine:
            raise ValueError(f"cannot resume: dataset index changed: saved {saved_index!r} != current {mine!r}")

    ROUTING_KEYS = ("moe_gate", "moe_top_k", "moe_route_scale", "moe_expert_div", "n_experts")

    @staticmethod
    def effective_bias_space(m):
        """Where the selection bias actually goes: None without bias balancing, "logit" for softmax gates (always biased
        logits), else moe_bias_space. Only a change of this (the stored offsets' units) blocks a resume."""
        if m.moe_balance != "bias":
            return None
        return "logit" if m.moe_gate == "softmax" else m.moe_bias_space

    def check_routing_config(self, saved):
        """Routing options change behaviour without changing weight shapes; resuming across a change would silently mix
        regimes (and restore revival / bias state calibrated for the old one). Keys missing in older checkpoints take the
        old defaults (via the dataclass defaults)."""
        m = dict(saved["model"])
        m["moe_balance"] = saved.get("moe", {}).get("balance", "loss")
        old = preset(m.pop("preset"), **m)
        if old.core_ffn != self.mcfg.core_ffn:  # absent in older checkpoints -> "moe" (dataclass default)
            raise ValueError(f"cannot resume: core_ffn changed: saved {old.core_ffn!r} != current {self.mcfg.core_ffn!r} "
                             "(different parameters and optimizer state)")
        if not self.mcfg.moe:
            return  # dense core: every routing option is irrelevant
        bad = [f"{k}: saved {getattr(old, k)!r} != current {getattr(self.mcfg, k)!r}"
               for k in self.ROUTING_KEYS if getattr(old, k) != getattr(self.mcfg, k)]
        if self.effective_bias_space(old) != self.effective_bias_space(self.mcfg):
            bad.append(f"moe_bias_space: saved {old.moe_bias_space!r} != current {self.mcfg.moe_bias_space!r} "
                       "(selection-bias units differ)")
        if bad:
            raise ValueError("cannot resume: routing config changed: " + "; ".join(bad))

    # Settings that must match for an exact continuation (the LR lambda is rebuilt from the *current* config).
    # Settings that must match for an exact continuation: the LR lambda is rebuilt from the *current* config, and the
    # rest change the next update (precision/scaler, loss, clipping, bias/revival handling, optimizer implementation).
    # Out of scope (free to change): logging/eval/ckpt cadence, keep_last, system limits, compile, device.
    EXACT_KEYS = {"train": ("max_steps", "amp", "ema_decay", "ema_start_step", "ema_eval", "best_on"),
                  "optim": ("schedule", "warmup_steps", "min_lr_ratio", "decay_frac", "muon_impl", "grad_clip",
                            "lr_adamw", "lr_muon", "wd_adamw", "wd_muon", "betas", "muon_momentum"),
                  "moe": ("revive_below", "revive_noise", "bias_update", "jitter_steps", "jitter_eps"),
                  "loss": None}  # None = whole section
    LEGACY_DEFAULTS = {("optim", "muon_impl"): "torch",  # checkpoints from before the batched implementation
                       ("train", "ema_decay"): 0.0, ("train", "ema_start_step"): 0, ("train", "ema_eval"): "both",
                       ("train", "best_on"): "auto"}  # checkpoints from before EMA
    EMA_ONLY_KEYS = ("ema_start_step", "ema_eval", "best_on")  # irrelevant (not compared) while EMA is off on both sides

    def check_exact_config(self, saved, allow):
        diff = []
        for sec, keys in self.EXACT_KEYS.items():
            if keys is None:
                old, new = saved.get(sec, {}), self.cfg[sec]
                if sec == "loss":  # effective settings: defaults filled in (an explicit default equals an absent key)
                    try:
                        old, new = asdict(LossConfig(**old)), asdict(LossConfig(**new))
                    except TypeError:
                        pass
                if old != new:
                    diff.append(f"{sec}: saved {saved.get(sec, {})!r} != current {self.cfg[sec]!r}")
                continue
            if sec == "moe" and not self.moe:
                continue  # dense core: balance / revival / jitter settings do nothing
            for k in keys:
                if sec == "train" and k in self.EMA_ONLY_KEYS and not (
                        saved.get("train", {}).get("ema_decay", 0) or self.cfg["train"]["ema_decay"]):
                    continue
                have = saved.get(sec, {}).get(k, self.LEGACY_DEFAULTS.get((sec, k), None))
                if have is not None and have != self.cfg[sec][k]:
                    diff.append(f"{sec}.{k}: saved {have!r} != current {self.cfg[sec][k]!r}")
        m = dict(saved["model"])  # effective model settings (preset defaults filled in)
        m["moe_balance"] = saved.get("moe", {}).get("balance", "loss")
        old = preset(m.pop("preset"), **m)
        if old.dropout != self.mcfg.dropout:
            diff.append(f"model.dropout: saved {old.dropout!r} != current {self.mcfg.dropout!r}")
        if diff and not allow:
            raise ValueError("cannot resume exactly: " + "; ".join(diff) + " (pass allow_config_change / "
                             "--allow-config-change to continue anyway)")
        if diff:
            print("resuming with changed settings: " + "; ".join(diff), flush=True)

    def load(self, path, allow_config_change=False):
        msd, s = ckptio.load_checkpoint(path)
        if any(".experts." in k and k.endswith(".up.weight") for k in msd):  # before any trainer-state mutation
            raise ValueError("cannot resume: this training checkpoint uses the legacy per-expert layout (experts.N.up/down.weight); "
                             "its optimizer and EMA state do not map onto the stacked expert parameters. Resume is not supported "
                             "for it: warm-start a new run from its model weights instead (weights-only load via "
                             "roboichi.train.ckpt.load_model_weights; see docs/checkpoints.md)")
        self.check_stream_config(s["config"], s.get("index"))
        self.check_routing_config(s["config"])
        self.check_exact_config(s["config"], allow_config_change)
        saved_ema = s.get("ema")
        ema_ok = self._ema_valid(saved_ema)
        if self.ema is not None and not ema_ok and not allow_config_change:
            raise ValueError("cannot resume exactly: train.ema_decay > 0 but the checkpoint's EMA state is missing or invalid "
                             "(names/shapes/dtype do not match the model); pass allow_config_change / --allow-config-change "
                             "to restart the EMA from the loaded weights")
        self.model.load_state_dict(msd)
        self._loaded_ema = saved_ema if ema_ok else None  # kept so an interrupted EMA best export can be recovered
        if self.ema is not None:
            with torch.no_grad():
                if ema_ok:
                    for e, n in zip(self.ema, self._ema_names):
                        e.copy_(saved_ema[n])
                else:  # explicitly authorised restart
                    warnings.warn("checkpoint has no matching EMA state: EMA restarts from the loaded weights")
                    torch._foreach_copy_(self.ema, [p.detach() for p in self._ema_params])
        self.best_weights = s.get("best_weights", "raw")
        for k, v in self.opts.items():
            v.load_state_dict(s["opt"][k])
        for k, v in self.scheds.items():
            v.load_state_dict(s["scheds"][k])
        self.scaler.load_state_dict(s["scaler"])
        self.step, self.epoch, self.best_val = s["step"], s["epoch"], s["best_val"]
        self._skip = self.batch_in_epoch = s["batch_in_epoch"]  # also right if saved again before the next batch
        self._cursors = self._cursors_saved = s.get("loader_cursors")  # absent in older checkpoints: placeholder fast-forward
        self.best_step = s.get("best_step")
        self.attempts = s.get("attempts", s["step"])  # legacy checkpoints: assume no skipped attempts
        w = s.get("moe_window")  # absent in older checkpoints
        self._win = list(w) if w is not None else None
        self.stream = None
        set_rng_state(s["rng"])
        self.reconcile_best()  # repairs an interrupted export from the source it was selected on (saved shadow if EMA)
        old_src = s.get("best_src", "raw")
        if old_src != self.best_source() and self.best_val != float("inf"):
            msg = (f"best-selection source changed {old_src} -> {self.best_source()}: best baseline reset "
                   f"(was {self.best_val} at step {self.best_step}); the previous best export is kept until a new best is saved")
            print(msg, flush=True)
            self.best_val, self.best_step = float("inf"), None
            self.log({"step": self.step, "event": "best_baseline_reset", "from": old_src, "to": self.best_source()})
        self._loaded_ema = None

    def _ema_valid(self, saved):
        """Saved shadow = dict name -> fp32 tensor with exactly the model's parameter names, shapes and dtype."""
        if not isinstance(saved, dict):
            return False
        params = dict(self.model.named_parameters())
        return set(saved) == set(params) and all(
            torch.is_tensor(saved[n]) and saved[n].shape == p.shape and saved[n].dtype == torch.float32 for n, p in params.items())

    def reconcile_best(self):
        """A crash between the checkpoint and the best-export publication leaves best_val ahead of the export:
        the checkpoint's model *is* that best model, so re-export it."""
        have = ckptio.best_step(self.run_dir)
        if self.best_step is None or (have == self.best_step and ckptio.export_complete(ckptio.resolve_best(self.run_dir))):
            return
        if self.best_step == self.step:
            print(f"re-publishing best export for step {self.step}", flush=True)
            sd, extra = self._export_weights(self.best_weights, getattr(self, "_loaded_ema", None))
            ckptio.publish_best(self.run_dir, sd, self.step, self.cfg, extra=extra)
        elif have != self.best_step:
            warnings.warn(f"best export is stale/missing (have {have}, expected step "
                          f"{self.best_step}) and its model is not recoverable from this checkpoint")

    # ---- loop -----------------------------------------------------------------------------------------------
    def log(self, rec):
        def clean(x):
            if isinstance(x, float) and not math.isfinite(x):
                return None
            if isinstance(x, list):
                return [clean(i) for i in x]
            return x
        rec = {k: clean(v) for k, v in rec.items()}
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.tb is not None:
            for k, v in rec.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "step":
                    self.tb.add_scalar(k, v, rec["step"])

    def run(self):
        t, start = self.cfg["train"], time.time()
        total, active = self.model.count_params()
        print(f"model {self.mcfg}\nparams total={total/1e6:.1f}M active/token={active/1e6:.1f}M "
              f"tokens/step={t['tokens_per_step']} device={self.device} amp={self.amp_dtype}", flush=True)
        while self.step < t["max_steps"]:
            rec = self.train_step()
            timed_out = bool(t["max_minutes"]) and time.time() - start > 60 * t["max_minutes"]
            if rec["skipped"]:
                self.log(rec)
                if timed_out:  # skipped attempts must still honour the wall-clock limit
                    self.save()
                    break
                continue
            if self.step % t["log_every"] == 0 or self.step == 1:
                win, self._win = self._win, None
                if win is not None and self.moe:  # share over the whole window = total assignments / total valid tokens
                    win = win[1] / win[0].clamp(min=1)[:, None]
                    self.warn_shares(win, f"train step {self.step}")
                    if self.cfg["moe"]["revive_below"] > 0 and self.step > self.cfg["optim"]["warmup_steps"]:
                        revived = self.revive_dead(win)
                        if revived:
                            rec["moe/revived"] = revived
                            print(f"  revived (block, expert, source): {revived}", flush=True)
                self.log(rec)
                joint = f" joint {rec['loss/joint_nll']:.4f}" if self.round else ""
                print(f"step {self.step} loss {rec['loss/total']:.4f} pol {rec['loss/policy']:.4f}{joint} "
                      f"gn {rec['grad_norm']:.2f} {rec['tokens_per_s']/1e3:.1f}k tok/s", flush=True)
            last = self.step >= t["max_steps"] or timed_out
            best = False
            if self.step % t["eval_every"] == 0 or last:
                ev = {"step": self.step, **self.evaluate_all()}
                self.log(ev)
                if self.round:
                    print(f"  eval step {self.step} " + " ".join(
                        f"{p} joint_nll {ev[p + '/joint_nll']} acc " + "/".join(
                            f"{ev[f'{p}/{h}_acc']:.3f}" if ev[f"{p}/{h}_acc"] is not None else "-" for h in ROUND_HEADS)
                        for p in ("val", "val_ema") if f"{p}/joint_nll" in ev), flush=True)
                else:
                    print(f"  eval step {self.step} " + " ".join(f"{p} nll {ev[p + '/policy_nll']} acc_w {ev[p + '/acc_weighted']}"
                                                                for p in ("val", "val_ema") if f"{p}/policy_nll" in ev), flush=True)
                nll = ev["val_ema/policy_nll" if self.best_on_ema() else "val/policy_nll"]
                if nll is not None and nll < self.best_val:
                    self.best_val, best = nll, True
            if self.step % t["ckpt_every"] == 0 or last or best:
                self.save(best=best)
            if last:
                break


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-config-change", action="store_true",
                    help="on --resume, continue even if schedule/max_steps/muon_impl differ from the checkpoint")
    ap.add_argument("--probe", action="store_true",
                    help="print the run dir, latest valid checkpoint step and max_steps as JSON, then exit")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if a.name:
        cfg["name"] = a.name
    runs = Path(cfg["runs_dir"]) if cfg["runs_dir"] else repo_root() / "runs"
    run_dir = runs / re.sub(r"[^\w.-]", "_", cfg["name"])
    if a.probe:  # for scripts/train_supervisor.sh: same run dir / checkpoint discovery / target as a real launch
        cks = ckptio.list_checkpoints(run_dir) if run_dir.is_dir() else []
        step = int(ckptio.read_meta(cks[-1])["step"]) if cks else -1
        print(json.dumps({"run_dir": str(run_dir), "step": step, "ckpt": str(cks[-1]) if cks else "",
                          "max_steps": int(cfg["train"]["max_steps"]), "compile": bool(cfg["train"]["compile"])}))
        return
    ck = None
    if a.resume:  # decide before touching the run directory
        ck = (ckptio.list_checkpoints(run_dir) or [None])[-1] if run_dir.is_dir() else None
        if ck is None:
            old = ckptio.legacy_checkpoints(run_dir) if run_dir.is_dir() else []
            if old:
                raise SystemExit(f"--resume: {run_dir} only has legacy pickle checkpoints ({old[-1].name}); convert with "
                                 f"`python scripts/convert_ckpt.py {old[-1]} <run_dir>/ckpt_<step:08d>` and resume again")
            raise SystemExit(f"--resume: no complete checkpoint found in {run_dir}")
    tr = Trainer(cfg, run_dir)
    if ck is not None:
        print("resuming from", ck, flush=True)
        tr.load(ck, allow_config_change=a.allow_config_change)  # validates before run metadata is rewritten
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    if a.config:
        (run_dir / "config.toml").write_bytes(Path(a.config).read_bytes())
    tr.run()


if __name__ == "__main__":
    main()
