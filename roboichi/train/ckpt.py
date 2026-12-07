# SPDX-License-Identifier: Apache-2.0
"""Safetensors checkpoints (no pickle).

A checkpoint is a directory written atomically (tmp dir, then rename):

    model.safetensors          model weights (+ persistent buffers); header metadata: format, step, config_sha256
    train_state.safetensors    every other tensor (optimizer state, RNG tensors, ...), keyed by its path
    train_state.json           everything else (param_groups, scheduler, step, dataset position, config, ...)

Nested objects are split generically: tensors go to the safetensors file under their dotted path, the rest to JSON with
tags for tuples, ndarrays, non-string dict keys and tensor references, so ``decode(encode(x)) == x`` exactly.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

FORMAT_VERSION = "1"
MODEL_FILE, STATE_FILE, JSON_FILE = "model.safetensors", "train_state.safetensors", "train_state.json"


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def _plain(t):
    return t.detach().to("cpu").contiguous()


def split(obj, path, tensors):
    """JSON-able copy of obj; tensors are moved into ``tensors`` under their dotted path."""
    if isinstance(obj, torch.Tensor):
        if path in tensors:
            raise ValueError(f"duplicate checkpoint key {path!r}")
        tensors[path] = _plain(obj)
        return {"__t__": path}
    if isinstance(obj, np.ndarray):
        return {"__nd__": obj.dtype.str, "shape": list(obj.shape), "data": obj.ravel().tolist()}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, tuple):
        return {"__tuple__": [split(v, f"{path}.{i}", tensors) for i, v in enumerate(obj)]}
    if isinstance(obj, list):
        return [split(v, f"{path}.{i}", tensors) for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj) and not any(k.startswith("__") for k in obj):
            return {k: split(v, f"{path}.{k}", tensors) for k, v in obj.items()}
        return {"__dict__": [[split(k, f"{path}.k{i}", tensors), split(v, f"{path}.{k}", tensors)]
                             for i, (k, v) in enumerate(obj.items())]}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise TypeError(f"cannot checkpoint {type(obj).__name__} at {path!r}")


def join(obj, tensors):
    if isinstance(obj, list):
        return [join(v, tensors) for v in obj]
    if isinstance(obj, dict):
        if "__t__" in obj:
            return tensors[obj["__t__"]]
        if "__nd__" in obj:
            return np.array(obj["data"], dtype=np.dtype(obj["__nd__"])).reshape(obj["shape"])
        if "__tuple__" in obj:
            return tuple(join(v, tensors) for v in obj["__tuple__"])
        if "__dict__" in obj:
            return {join(k, tensors): join(v, tensors) for k, v in obj["__dict__"]}
        return {k: join(v, tensors) for k, v in obj.items()}
    return obj


def _unshared(sd):
    """Tensors for safetensors: contiguous CPU copies; tensors aliasing an earlier one's storage are cloned (the
    model's own tying is restored by load_state_dict copying into the shared parameter)."""
    out, seen = {}, set()
    for k, v in sd.items():
        t = _plain(v)
        key = (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape))
        if key in seen:
            t = t.clone()
        seen.add(key)
        out[k] = t
    return out


def _write_dir(tmp, model_sd, state, meta):
    tmp.mkdir()
    save_file(_unshared(model_sd), tmp / MODEL_FILE, metadata=meta)
    if state is not None:
        tensors = {}
        js = split(state, "s", tensors)
        save_file(tensors, tmp / STATE_FILE, metadata=meta)
        (tmp / JSON_FILE).write_text(json.dumps(js))


def _commit(tmp, final):
    old = None
    if final.exists():
        old = final.with_name(final.name + ".old")
        shutil.rmtree(old, ignore_errors=True)
        os.replace(final, old)
    os.replace(tmp, final)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def save_checkpoint(final, model_sd, state, step, cfg):
    """Atomically write a full checkpoint directory. ``state``: nested dict of tensors and plain python values."""
    final = Path(final)
    meta = {"format": "roboichi-ckpt", "version": FORMAT_VERSION, "step": str(step), "config_sha256": config_hash(cfg)}
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        _write_dir(tmp, model_sd, state, meta)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _commit(tmp, final)


def export_model(final, model_sd, step, cfg):
    """Model-only export for inference / RL: ``model.safetensors`` + ``config.json``."""
    final = Path(final)
    meta = {"format": "roboichi-model", "version": FORMAT_VERSION, "step": str(step), "config_sha256": config_hash(cfg)}
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        _write_dir(tmp, model_sd, None, meta)
        (tmp / "config.json").write_text(json.dumps(cfg, indent=1))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _commit(tmp, final)


def load_model_weights(path):
    """state_dict from a checkpoint dir, an export dir, or a model.safetensors file."""
    p = Path(path)
    return load_file(p / MODEL_FILE if p.is_dir() else p)


def load_checkpoint(path):
    """(model_state_dict, state) from a checkpoint directory."""
    p = Path(path)
    if p.is_file() or p.suffix in (".pt", ".pth"):
        raise ValueError(f"{p} is a legacy pickle checkpoint; convert it first with "
                         f"`python scripts/convert_ckpt.py {p} <out_dir>`")
    if not (p / JSON_FILE).exists():
        raise FileNotFoundError(f"{p} is not a complete checkpoint directory (missing {JSON_FILE})")
    return load_file(p / MODEL_FILE), join(json.loads((p / JSON_FILE).read_text()), load_file(p / STATE_FILE))
