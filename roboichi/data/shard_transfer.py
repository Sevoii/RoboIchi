"""Shared file-map and filename handling for data transfers (shards and the game index)."""

from __future__ import annotations

import fnmatch
import json
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit


DEFAULT_MAP = Path("shard-map.json")
DEFAULT_DIRECTORY = Path("data")  # the data root: shards/ and index/ below it
# Map keys are paths relative to the data root. Training needs both the shards and index/games.npz
# (roboichi/data/index.py finds the shards next to a relocated index).
FILE_NAME = re.compile(
    r"shards/(?:shard_[0-9]+\.(?:json|npz)|manifest\.json)"
    r"|index/(?:games\.npz|index_stats\.json|scan_stats\.json)"
)
SUBDIRECTORIES = ("shards", "index")


class TransferError(Exception):
    pass


def normalize(name: str) -> str:
    """Map key for a file. Maps written before the index was added hold bare shard names."""
    return name if "/" in name else f"shards/{name}"


def matches(name: str, patterns: list[str]) -> bool:
    """True for a transferable file whose key or file name matches one of the globs (all files if none)."""
    return bool(FILE_NAME.fullmatch(name)) and (
        not patterns
        or any(fnmatch.fnmatchcase(name, p) or fnmatch.fnmatchcase(name.rsplit("/", 1)[-1], p) for p in patterns)
    )


def transfer_order(name: str) -> tuple[bool, str]:
    """Shards first; the shard manifest and the index last, so a partial transfer is not mistaken for a complete one."""
    return name == "shards/manifest.json" or name.startswith("index/"), name


def local_files(root: Path, patterns: list[str]) -> list[tuple[str, Path]]:
    """(map key, path) for every transferable file under the data root, in transfer order."""
    found = []
    for sub in SUBDIRECTORIES:
        directory = root / sub
        if directory.is_dir():
            found += [(f"{sub}/{p.name}", p) for p in directory.iterdir()
                      if p.is_file() and matches(f"{sub}/{p.name}", patterns)]
    return sorted(found, key=lambda item: transfer_order(item[0]))


def is_download_url(url: object) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parts = urlsplit(url)
        return parts.scheme == "https" and bool(parts.hostname) and parts.username is None
    except ValueError:
        return False


def load_map(path: Path) -> dict:
    try:
        mapping = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        raise TransferError(f"Invalid JSON in {path}.") from None
    if not isinstance(mapping, dict) or mapping.get("version") != 1:
        raise TransferError(f"Unsupported shard map format in {path}.")
    raw = mapping.get("files")
    if not isinstance(raw, dict):
        raise TransferError(f"Missing files in {path}.")
    files = {}
    for name, entry in raw.items():
        key = normalize(name)
        if not matches(key, []) or not isinstance(entry, dict) or key in files:
            raise TransferError(f"Invalid or duplicate file name or record in {path}: {name}.")
        size, checksum = entry.get("size"), entry.get("sha256")
        if (
            not is_download_url(entry.get("url"))
            or type(size) is not int
            or size < 0
            or not isinstance(checksum, str)
            or not re.fullmatch(r"[0-9a-f]{64}", checksum)
        ):
            raise TransferError(f"Invalid map entry for {name}.")
        files[key] = entry
    return files


def save_map(path: Path, files: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".part", delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump({"version": 1, "files": files}, output, indent=2, sort_keys=True)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
