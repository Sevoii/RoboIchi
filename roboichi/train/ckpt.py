# SPDX-License-Identifier: Apache-2.0
"""Safetensors checkpoints (no pickle). See docs/checkpoints.md.

A checkpoint is an immutable directory ``ckpt_<step>/`` (never replaced in place):

    model.safetensors          model weights; header metadata: format, version, step, gen, config_sha256
    train_state.safetensors    every other tensor, under opaque ids t0, t1, ...; same header metadata
    train_state.json           {"meta": {format, version, step, gen}, "paths": {id: path}, "state": <tagged JSON>}

``gen`` is a random id shared by the three files; loading verifies they agree. Model exports for inference are
``best_<step>/`` (model.safetensors + config.json) selected by the pointer file ``best.json``, swapped atomically.
"""

import base64
import hashlib
import json
import math
import os
import re
import shutil
import uuid
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

FORMAT = "roboichi-ckpt"
FORMAT_VERSION = "2"
MODEL_FILE, STATE_FILE, JSON_FILE = "model.safetensors", "train_state.safetensors", "train_state.json"
CKPT_RE, BEST_RE = re.compile(r"^ckpt_(\d+)$"), re.compile(r"^best_(\d+)$")
BEST_POINTER = "best.json"
MAX_JSON_BYTES, MAX_DEPTH, MAX_ARRAY_BYTES = 256 << 20, 64, 64 << 20
NP_DTYPES = {"bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float32", "float64"}


# ---- durability / publication primitives (module level so tests can inject failures) ----------------------------
def _replace(src, dst):
    os.replace(src, dst)


def _fsync_file(path):
    fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path):
    if os.name == "nt":
        return  # directories cannot be opened on Windows
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


# ---- codec ------------------------------------------------------------------------------------------------------
def _plain(t):
    return t.detach().to("cpu").contiguous()


def unshare(tensors):
    """Contiguous CPU tensors; anything touching storage already used by another tensor (or a view of a larger
    storage) is cloned, since safetensors rejects shared storage. load_state_dict restores model-level tying."""
    out, seen = {}, set()
    for k, v in tensors.items():
        t = _plain(v)
        if t.numel() == 0:
            out[k] = t.clone()
            continue
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen or t.untyped_storage().nbytes() != t.numel() * t.element_size():
            t = t.clone()
            ptr = t.untyped_storage().data_ptr()
        seen.add(ptr)
        out[k] = t
    return out


def _float(x):
    return {"__f__": "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")} if not math.isfinite(x) else x


def split(obj, path, tensors, paths):
    """JSON-able copy of obj; tensors move into ``tensors`` under opaque ids (``paths`` maps id -> readable path)."""
    if isinstance(obj, torch.Tensor):
        tid = f"t{len(tensors)}"
        tensors[tid], paths[tid] = obj, path
        return {"__t__": tid}
    if isinstance(obj, np.ndarray):
        if obj.dtype.name not in NP_DTYPES:
            raise TypeError(f"unsupported ndarray dtype {obj.dtype} at {path!r}")
        a = np.ascontiguousarray(obj).astype(obj.dtype.newbyteorder("<"), copy=False)
        return {"__nd__": obj.dtype.name, "shape": list(obj.shape), "b64": base64.b64encode(a.tobytes()).decode()}
    if isinstance(obj, np.generic):
        if obj.dtype.name not in NP_DTYPES:
            raise TypeError(f"unsupported numpy scalar dtype {obj.dtype} at {path!r}")
        v = obj.item()
        return {"__np__": obj.dtype.name, "v": _float(v) if isinstance(v, float) else v}
    if isinstance(obj, tuple):
        return {"__tuple__": [split(v, f"{path}.{i}", tensors, paths) for i, v in enumerate(obj)]}
    if isinstance(obj, list):
        return [split(v, f"{path}.{i}", tensors, paths) for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        if all(isinstance(k, str) and not k.startswith("__") for k in obj):
            return {k: split(v, f"{path}.{k}", tensors, paths) for k, v in obj.items()}
        return {"__dict__": [[split(k, f"{path}.<key{i}>", tensors, paths), split(v, f"{path}.{k}", tensors, paths)]
                             for i, (k, v) in enumerate(obj.items())]}
    if isinstance(obj, float):
        return _float(obj)
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    raise TypeError(f"cannot checkpoint {type(obj).__name__} at {path!r}")


def _bad(msg):
    raise ValueError(f"corrupt checkpoint sidecar: {msg}")


def join(obj, tensors, depth=0):
    """Inverse of split, validating the sidecar (tags, dtypes, sizes, nesting) before building anything."""
    if depth > MAX_DEPTH:
        _bad("nesting too deep")
    d = depth + 1
    if isinstance(obj, list):
        return [join(v, tensors, d) for v in obj]
    if not isinstance(obj, dict):
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        _bad(f"unexpected value {type(obj).__name__}")
    tags = [k for k in obj if k.startswith("__")]
    if not tags:
        return {k: join(v, tensors, d) for k, v in obj.items()}
    tag = tags[0]
    if tag == "__t__" and set(obj) == {"__t__"}:
        if obj["__t__"] not in tensors:
            _bad(f"missing tensor {obj['__t__']!r}")
        return tensors[obj["__t__"]]
    if tag == "__f__" and set(obj) == {"__f__"} and obj["__f__"] in ("nan", "inf", "-inf"):
        return float(obj["__f__"])
    if tag == "__tuple__" and set(obj) == {"__tuple__"} and isinstance(obj["__tuple__"], list):
        return tuple(join(v, tensors, d) for v in obj["__tuple__"])
    if tag == "__dict__" and set(obj) == {"__dict__"} and isinstance(obj["__dict__"], list):
        out = {}
        for kv in obj["__dict__"]:
            if not (isinstance(kv, list) and len(kv) == 2):
                _bad("bad dict entry")
            k = join(kv[0], tensors, d)
            try:
                out[k] = join(kv[1], tensors, d)
            except TypeError:
                _bad("unhashable dict key")
        return out
    if tag == "__nd__" and set(obj) == {"__nd__", "shape", "b64"}:
        dt, shape, b64 = obj["__nd__"], obj["shape"], obj["b64"]
        if dt not in NP_DTYPES or not isinstance(b64, str):
            _bad(f"bad array dtype {dt!r}")
        if not (isinstance(shape, list) and len(shape) <= 8 and all(type(s) is int and s >= 0 for s in shape)):
            _bad("bad array shape")
        n = math.prod(shape)
        dtype = np.dtype(dt).newbyteorder("<")
        if n * dtype.itemsize > MAX_ARRAY_BYTES or len(b64) > MAX_ARRAY_BYTES * 2:
            _bad("array too large")
        raw = base64.b64decode(b64, validate=True)
        if len(raw) != n * dtype.itemsize:
            _bad("array data does not match shape")
        return np.frombuffer(raw, dtype=dtype).astype(np.dtype(dt)).reshape(shape)
    if tag == "__np__" and set(obj) == {"__np__", "v"} and obj["__np__"] in NP_DTYPES:
        return np.dtype(obj["__np__"]).type(join(obj["v"], tensors, d))
    _bad(f"unknown tag {tag!r}")


# ---- writing ----------------------------------------------------------------------------------------------------
def _meta(kind, step, gen, cfg):
    return {"format": kind, "version": FORMAT_VERSION, "step": str(step), "gen": gen, "config_sha256": config_hash(cfg)}


def _tmp_name(final):
    return final.with_name(f"{final.name}.tmp-{uuid.uuid4().hex[:8]}")


def _publish(tmp, final):
    for f in tmp.iterdir():
        _fsync_file(f)
    _fsync_dir(tmp)
    _replace(tmp, final)
    _fsync_dir(final.parent)


def _atomic_write_text(path, text):
    tmp = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(text)
        _fsync_file(tmp)
        _replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def clean_tmp(run_dir):
    for p in Path(run_dir).glob("*.tmp-*"):
        if re.match(r"^(ckpt_\d+|best_\d+|best\.json)\.tmp-[0-9a-f]{8}$", p.name):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)


def save_checkpoint(final, model_sd, state, step, cfg):
    """Publish a new immutable checkpoint dir ``final`` (must not be an existing complete checkpoint)."""
    final = Path(final)
    if final.exists():
        raise FileExistsError(f"{final} already exists; checkpoints are never replaced in place")
    gen = uuid.uuid4().hex
    meta = _meta(FORMAT, step, gen, cfg)
    tmp = _tmp_name(final)
    tmp.mkdir(parents=True)
    try:
        save_file(unshare(model_sd), tmp / MODEL_FILE, metadata=meta)
        tensors, paths = {}, {}
        js = split(state, "state", tensors, paths)
        save_file(unshare(tensors), tmp / STATE_FILE, metadata=meta)
        side = {"meta": {k: meta[k] for k in ("format", "version", "step", "gen")}, "paths": paths, "state": js}
        (tmp / JSON_FILE).write_text(json.dumps(side, allow_nan=False))
        _publish(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def export_model(final, model_sd, step, cfg):
    """Publish a new model-only export dir ``final`` (model.safetensors + config.json)."""
    final = Path(final)
    if final.exists():
        raise FileExistsError(f"{final} already exists")
    meta = _meta("roboichi-model", step, uuid.uuid4().hex, cfg)
    tmp = _tmp_name(final)
    tmp.mkdir(parents=True)
    try:
        save_file(unshare(model_sd), tmp / MODEL_FILE, metadata=meta)
        (tmp / "config.json").write_text(json.dumps(cfg, indent=1))
        _publish(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def publish_best(run_dir, model_sd, step, cfg):
    """New ``best_<step>/`` generation, then atomically repoint ``best.json``; older generations are pruned after."""
    run_dir = Path(run_dir)
    name = f"best_{step:08d}"
    if not (run_dir / name).exists():
        export_model(run_dir / name, model_sd, step, cfg)
    _atomic_write_text(run_dir / BEST_POINTER, json.dumps({"dir": name, "step": step}))
    for p in run_dir.iterdir():
        if p.is_dir() and BEST_RE.match(p.name) and p.name != name:
            shutil.rmtree(p, ignore_errors=True)
    return run_dir / name


def resolve_best(run_dir):
    run_dir = Path(run_dir)
    ptr = json.loads((run_dir / BEST_POINTER).read_text())
    name = ptr["dir"]
    if not BEST_RE.match(name):
        raise ValueError(f"bad best pointer {name!r}")
    return run_dir / name


# ---- discovery / reading ----------------------------------------------------------------------------------------
def _header(path):
    with safe_open(path, "pt") as f:
        return f.metadata() or {}


def read_meta(p):
    """Meta of a complete, consistent checkpoint dir (all three files, one generation); ValueError otherwise."""
    p = Path(p)
    for f in (MODEL_FILE, STATE_FILE, JSON_FILE):
        if not (p / f).is_file():
            raise ValueError(f"{p}: missing {f}")
    if (p / JSON_FILE).stat().st_size > MAX_JSON_BYTES:
        raise ValueError(f"{p}: sidecar too large")
    try:
        side = json.loads((p / JSON_FILE).read_text(), parse_constant=lambda c: _bad(f"non-JSON constant {c}"))
        meta = side["meta"]
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{p}: unreadable sidecar ({e})") from e
    if not isinstance(meta, dict) or meta.get("format") != FORMAT or meta.get("version") != FORMAT_VERSION:
        raise ValueError(f"{p}: unsupported checkpoint format/version {meta!r}")
    for f in (MODEL_FILE, STATE_FILE):
        h = _header(p / f)
        for k in ("format", "version", "step", "gen"):
            if h.get(k) != str(meta[k]):
                raise ValueError(f"{p}: {f} {k}={h.get(k)!r} does not match sidecar {meta[k]!r} (mixed generations)")
    m = CKPT_RE.match(p.name)
    if m and int(m.group(1)) != int(meta["step"]):
        raise ValueError(f"{p}: directory step does not match saved step {meta['step']}")
    return meta


def list_checkpoints(run_dir):
    """Complete, consistent ``ckpt_<int>`` dirs sorted by numeric step."""
    out = []
    for p in Path(run_dir).glob("ckpt_*"):
        m = CKPT_RE.match(p.name)
        if m and p.is_dir():
            try:
                read_meta(p)
            except (ValueError, OSError):
                continue
            out.append((int(m.group(1)), p))
    return [p for _, p in sorted(out)]


def legacy_checkpoints(run_dir):
    return sorted(Path(run_dir).glob("ckpt_*.pt")) + sorted(Path(run_dir).glob("best.pt"))


def legacy_error(p):
    return ValueError(f"{p} is a legacy pickle checkpoint; convert it first with "
                      f"`python scripts/convert_ckpt.py {p} <new_out_dir>`")


def load_model_weights(path):
    """state_dict from a checkpoint dir, an export dir, a run dir with best.json, or a model.safetensors file."""
    p = Path(path)
    if p.is_dir() and (p / BEST_POINTER).exists():
        p = resolve_best(p)
    return load_file(p / MODEL_FILE if p.is_dir() else p)


def load_checkpoint(path):
    """(model_state_dict, state) from a checkpoint directory, verified complete and of one generation."""
    p = Path(path)
    if p.is_file() or p.suffix in (".pt", ".pth"):
        raise legacy_error(p)
    read_meta(p)
    side = json.loads((p / JSON_FILE).read_text())
    tensors = load_file(p / STATE_FILE)
    paths = side.get("paths")
    if not isinstance(paths, dict) or set(paths) != set(tensors):
        _bad("tensor index does not match train_state.safetensors")
    return load_file(p / MODEL_FILE), join(side["state"], tensors)
