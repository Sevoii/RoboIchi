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
import warnings
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

FORMAT = "roboichi-ckpt"
FORMAT_VERSION = "2"
MODEL_FILE, STATE_FILE, JSON_FILE = "model.safetensors", "train_state.safetensors", "train_state.json"
CKPT_RE, BEST_RE = re.compile(r"^ckpt_(\d+)(?:_(\d+))?$"), re.compile(r"^best_(\d+)$")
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


def split(obj, path, tensors, paths, depth=0):
    """JSON-able copy of obj; tensors move into ``tensors`` under opaque ids (``paths`` maps id -> readable path).
    Enforces the reader's limits (nesting depth, array size) so nothing is written that cannot be read back."""
    if depth > MAX_DEPTH - 8:
        raise ValueError(f"checkpoint state nested too deeply at {path!r}")
    depth += 1
    if isinstance(obj, torch.Tensor):
        tid = f"t{len(tensors)}"
        tensors[tid], paths[tid] = obj, path
        return {"__t__": tid}
    if isinstance(obj, np.ndarray):
        if obj.dtype.name not in NP_DTYPES:
            raise TypeError(f"unsupported ndarray dtype {obj.dtype} at {path!r}")
        if obj.nbytes > MAX_ARRAY_BYTES or obj.ndim > 8:
            raise ValueError(f"ndarray at {path!r} exceeds the checkpoint limits ({obj.nbytes} bytes, ndim {obj.ndim})")
        # byte order is normalised: stored little-endian, restored in native order
        a = np.ascontiguousarray(obj).astype(obj.dtype.newbyteorder("<"), copy=False)
        return {"__nd__": obj.dtype.name, "shape": list(obj.shape), "b64": base64.b64encode(a.tobytes()).decode()}
    if isinstance(obj, np.generic):
        if obj.dtype.name not in NP_DTYPES:
            raise TypeError(f"unsupported numpy scalar dtype {obj.dtype} at {path!r}")
        v = obj.item()
        return {"__np__": obj.dtype.name, "v": _float(v) if isinstance(v, float) else v}
    if isinstance(obj, tuple):
        return {"__tuple__": [split(v, f"{path}.{i}", tensors, paths, depth) for i, v in enumerate(obj)]}
    if isinstance(obj, list):
        return [split(v, f"{path}.{i}", tensors, paths, depth) for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        if all(isinstance(k, str) and not k.startswith("__") for k in obj):
            return {k: split(v, f"{path}.{k}", tensors, paths, depth) for k, v in obj.items()}
        return {"__dict__": [[split(k, f"{path}.<key{i}>", tensors, paths, depth), split(v, f"{path}.{k}", tensors, paths, depth)]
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
        dt, v = np.dtype(obj["__np__"]), join(obj["v"], tensors, d)
        ok = {"b": bool, "i": int, "u": int, "f": float}[dt.kind]
        if type(v) is not ok and not (dt.kind == "f" and type(v) is int):
            _bad(f"numpy scalar payload {type(v).__name__} does not fit {dt}")
        if dt.kind in "iu" and not (np.iinfo(dt).min <= v <= np.iinfo(dt).max):
            _bad("numpy integer out of range")
        return dt.type(v)
    _bad(f"unknown tag {tag!r}")


# ---- writing ----------------------------------------------------------------------------------------------------
def _meta(kind, step, gen, cfg, attempts=0, extra=None):
    m = {"format": kind, "version": FORMAT_VERSION, "step": str(step), "attempts": str(attempts), "gen": gen, "config_sha256": config_hash(cfg)}
    m.update({str(k): str(v) for k, v in (extra or {}).items()})  # e.g. weights=ema (header metadata values are strings)
    return m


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


def save_checkpoint(final, model_sd, state, step, cfg, attempts=0):
    """Publish a new immutable checkpoint dir ``final`` (must not be an existing complete checkpoint)."""
    final = Path(final)
    if final.exists():
        raise FileExistsError(f"{final} already exists; checkpoints are never replaced in place")
    gen = uuid.uuid4().hex
    meta = _meta(FORMAT, step, gen, cfg, attempts)
    tmp = _tmp_name(final)
    tmp.mkdir(parents=True)
    try:
        save_file(unshare(model_sd), tmp / MODEL_FILE, metadata=meta)
        tensors, paths = {}, {}
        js = split(state, "state", tensors, paths)
        save_file(unshare(tensors), tmp / STATE_FILE, metadata=meta)
        side = {"meta": {k: meta[k] for k in ("format", "version", "step", "attempts", "gen")}, "paths": paths, "state": js}
        text = json.dumps(side, allow_nan=False)
        if len(text) > MAX_JSON_BYTES:
            raise ValueError("checkpoint sidecar exceeds the size limit")
        (tmp / JSON_FILE).write_text(text)
        _publish(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def export_model(final, model_sd, step, cfg, extra=None):
    """Publish a new model-only export dir ``final`` (model.safetensors + config.json).
    ``extra`` (str -> str-able) goes into the safetensors header and, as ``"export"``, into config.json
    (used to record weights=ema|raw)."""
    final = Path(final)
    if final.exists():
        raise FileExistsError(f"{final} already exists")
    meta = _meta("roboichi-model", step, uuid.uuid4().hex, cfg, extra=extra)
    tmp = _tmp_name(final)
    tmp.mkdir(parents=True)
    try:
        save_file(unshare(model_sd), tmp / MODEL_FILE, metadata=meta)
        (tmp / "config.json").write_text(json.dumps({**cfg, "export": {str(k): str(v) for k, v in extra.items()}} if extra else cfg, indent=1))
        _publish(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def publish_best(run_dir, model_sd, step, cfg, extra=None):
    """New ``best_<step>/`` generation, then atomically repoint ``best.json``. The previous generation is kept for one
    more swap (readers that already resolved it can still open it); older ones are pruned after publication."""
    run_dir = Path(run_dir)
    name = f"best_{step:08d}"
    prev = best_name(run_dir)
    if not export_complete(run_dir / name):
        shutil.rmtree(run_dir / name, ignore_errors=True)  # incomplete leftover
        export_model(run_dir / name, model_sd, step, cfg, extra=extra)
    _atomic_write_text(run_dir / BEST_POINTER, json.dumps({"dir": name, "step": step, **({"export": extra} if extra else {})}))
    keep = {name, prev}
    for p in run_dir.iterdir():
        if p.is_dir() and BEST_RE.match(p.name) and p.name not in keep:
            shutil.rmtree(p, ignore_errors=True)
    return run_dir / name


def best_name(run_dir):
    """Directory name the pointer selects, or None if absent/unreadable."""
    try:
        name = json.loads((Path(run_dir) / BEST_POINTER).read_text())["dir"]
        return name if isinstance(name, str) and BEST_RE.match(name) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def export_complete(d):
    d = Path(d)
    try:
        if not (d / "config.json").is_file():
            return False
        with safe_open(d / MODEL_FILE, "pt") as f:
            return (f.metadata() or {}).get("format") == "roboichi-model"
    except Exception:
        return False


def best_step(run_dir):
    n = best_name(run_dir)
    return int(BEST_RE.match(n).group(1)) if n else None


def resolve_best(run_dir):
    run_dir = Path(run_dir)
    ptr = json.loads((run_dir / BEST_POINTER).read_text())
    name = ptr["dir"]
    if not BEST_RE.match(name):
        raise ValueError(f"bad best pointer {name!r}")
    return run_dir / name


# ---- discovery / reading ----------------------------------------------------------------------------------------
def _read_sidecar(p):
    """Parsed, schema-checked sidecar of a checkpoint dir (the same object is later used for restoring)."""
    p = Path(p)
    for f in (MODEL_FILE, STATE_FILE, JSON_FILE):
        if not (p / f).is_file():
            raise ValueError(f"{p}: missing {f}")
    if (p / JSON_FILE).stat().st_size > MAX_JSON_BYTES:
        raise ValueError(f"{p}: sidecar too large")
    try:
        side = json.loads((p / JSON_FILE).read_text(), parse_constant=lambda c: _bad(f"non-JSON constant {c}"))
    except ValueError as e:
        raise ValueError(f"{p}: unreadable sidecar ({e})") from e
    if not isinstance(side, dict) or not isinstance(side.get("meta"), dict) or "state" not in side \
            or not isinstance(side.get("paths"), dict):
        raise ValueError(f"{p}: malformed sidecar (needs meta, paths, state)")
    meta = side["meta"]
    if meta.get("format") != FORMAT or meta.get("version") != FORMAT_VERSION:
        raise ValueError(f"{p}: unsupported checkpoint format/version {meta!r}")
    for k in ("step", "attempts", "gen"):
        if not isinstance(meta.get(k), str) or (k != "gen" and not meta[k].isdigit()):
            raise ValueError(f"{p}: sidecar meta.{k} missing or malformed")
    m = CKPT_RE.match(p.name)
    if m and int(m.group(1)) != int(meta["step"]):
        raise ValueError(f"{p}: directory step does not match saved step {meta['step']}")
    return side


def _check_headers(p, meta, state_header_meta, model_header_meta, state_keys):
    for f, h in ((MODEL_FILE, model_header_meta), (STATE_FILE, state_header_meta)):
        for k in ("format", "version", "step", "attempts", "gen"):
            if (h or {}).get(k) != str(meta[k]):
                raise ValueError(f"{p}: {f} {k}={(h or {}).get(k)!r} does not match sidecar {meta[k]!r} (mixed generations)")


def read_meta(p):
    """Meta of a complete, consistent checkpoint dir (all three files, one generation, tensor index matches).
    Raises ValueError for any form of corruption (truncated files, bad headers, malformed sidecar)."""
    p = Path(p)
    try:
        side = _read_sidecar(p)
        meta = side["meta"]
        with safe_open(p / MODEL_FILE, "pt") as fm, safe_open(p / STATE_FILE, "pt") as fs:
            _check_headers(p, meta, fs.metadata(), fm.metadata(), None)
            if set(fs.keys()) != set(side["paths"]):
                raise ValueError(f"{p}: tensor index does not match {STATE_FILE}")
        if not isinstance(side["state"], dict):
            raise ValueError(f"{p}: trainer state payload is not an object")
        join(side["state"], dict.fromkeys(side["paths"]))  # structure/reference/limits check; tensors stubbed
    except ValueError:
        raise
    except Exception as e:  # SafetensorError, OSError, KeyError, ...
        raise ValueError(f"{p}: unreadable checkpoint ({type(e).__name__}: {e})") from e
    return meta


def ckpt_order(p):
    m = CKPT_RE.match(Path(p).name)
    return (int(m.group(1)), int(m.group(2) or 0))


def list_checkpoints(run_dir):
    """Complete, consistent ``ckpt_<step>[_<attempts>]`` dirs sorted by (step, attempts); damaged ones are skipped
    with a warning, so a bad newest checkpoint falls back to the next older valid one."""
    out = []
    for p in Path(run_dir).glob("ckpt_*"):
        if CKPT_RE.match(p.name) and p.is_dir():
            try:
                meta = read_meta(p)
            except (ValueError, OSError) as e:
                warnings.warn(f"skipping unusable checkpoint: {e}")
                continue
            out.append(((int(meta["step"]), int(meta["attempts"])), p))
    return [p for _, p in sorted(out)]


def legacy_checkpoints(run_dir):
    return sorted(Path(run_dir).glob("ckpt_*.pt")) + sorted(Path(run_dir).glob("best.pt"))


def legacy_error(p):
    return ValueError(f"{p} is a legacy pickle checkpoint; convert it first with "
                      f"`python scripts/convert_ckpt.py {p} <new_out_dir>`")


def load_model_weights(path):
    """state_dict from a checkpoint dir, an export dir, a run dir with best.json, or a model.safetensors file.
    If the best pointer moves and its old target disappears mid-read, resolution is retried."""
    p = Path(path)
    for attempt in range(3):
        q = resolve_best(p) if p.is_dir() and (p / BEST_POINTER).exists() else p
        try:
            return load_file(q / MODEL_FILE if q.is_dir() else q)
        except FileNotFoundError:
            if q is p or attempt == 2:
                raise


def read_saved_config(path):
    """The trainer config stored in a training checkpoint dir's ``train_state.json`` (``state["config"]``), read without
    materialising any tensor (optimizer state stays on disk). The config holds no tensors."""
    side = _read_sidecar(Path(path))
    state = side["state"]
    if not isinstance(state, dict) or "config" not in state:
        raise ValueError(f"{path}: checkpoint state has no saved config")
    return join(state["config"], {})


def load_checkpoint(path):
    """(model_state_dict, state) from a checkpoint directory, verified complete and of one generation."""
    p = Path(path)
    if p.is_file() or p.suffix in (".pt", ".pth"):
        raise legacy_error(p)
    try:
        side = _read_sidecar(p)
        meta = side["meta"]
        with safe_open(p / MODEL_FILE, "pt") as fm, safe_open(p / STATE_FILE, "pt") as fs:
            _check_headers(p, meta, fs.metadata(), fm.metadata(), None)  # headers of the very files being read
            if set(fs.keys()) != set(side["paths"]):
                raise ValueError(f"{p}: tensor index does not match {STATE_FILE}")
            tensors = {k: fs.get_tensor(k) for k in fs.keys()}
            model = {k: fm.get_tensor(k) for k in fm.keys()}
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"{p}: unreadable checkpoint ({type(e).__name__}: {e})") from e
    return model, join(side["state"], tensors)
