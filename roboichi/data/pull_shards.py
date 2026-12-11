"""Download and verify the shards and the game index from a JSON map using multiple threads."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .shard_transfer import DEFAULT_DIRECTORY, DEFAULT_MAP, TransferError, load_map, matches, transfer_order


TIMEOUT = (30, 300)  # connect, read between chunks (seconds)
_local = threading.local()


def _session() -> requests.Session:
    """One session per download thread (requests sessions are not documented as thread-safe)."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def pull_file(get, target: Path, entry: dict, overwrite: bool) -> str:
    """Download one file to `target` and verify size and SHA-256 before installing it. `get(url)` returns a
    streaming response (requests.Session.get with stream=True)."""
    size, checksum = entry["size"], entry["sha256"]
    if target.exists() and not overwrite:
        if target.is_file() and target.stat().st_size == size:
            with target.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() == checksum:
                    return f"Verified existing {target.name}"
        raise TransferError(f"{target} differs from the map. Use --overwrite to replace it.")

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with get(entry["url"]) as response:
            if not response.ok:
                raise TransferError(f"Download of {target.name} failed (HTTP {response.status_code}).")
            digest = hashlib.sha256()
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as output:
                temporary = Path(output.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if output.tell() + len(chunk) > size:
                        raise TransferError(f"Download of {target.name} exceeded the mapped size.")
                    output.write(chunk)
                    digest.update(chunk)
                if output.tell() != size or digest.hexdigest() != checksum:
                    raise TransferError(f"Download of {target.name} failed verification.")
        if overwrite:
            temporary.replace(target)
        elif os.name == "nt":
            temporary.rename(target)
        else:
            # Publish atomically and preserve any target another process just created.
            os.link(temporary, target)
    except requests.RequestException as error:
        raise TransferError(f"Download of {target.name} failed ({type(error).__name__}).") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return f"Downloaded {target.name}"


def _get(url):
    return _session().get(url, stream=True, timeout=TIMEOUT, allow_redirects=True)


def pull(root: Path, map_path: Path, patterns: list[str], workers: int, overwrite: bool, get=_get) -> None:
    files = {name: entry for name, entry in load_map(map_path).items() if matches(name, patterns)}
    if not files:
        raise TransferError("No matching files in the shard map.")
    names = sorted(files, key=transfer_order)
    last = [n for n in names if transfer_order(n)[0]]  # manifest and index: only after every shard is in place
    first = [n for n in names if not transfer_order(n)[0]]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for result in executor.map(lambda n: pull_file(get, root / n, files[n], overwrite), first):
            print(result, flush=True)
    for name in last:
        print(pull_file(get, root / name, files[name], overwrite), flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT_DIRECTORY,
                        help="data root to fill (shards/ and index/ are created below it; default: data)")
    parser.add_argument("--map", dest="map_path", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--workers", type=int, default=4, help="Parallel downloads (default: 4)")
    parser.add_argument("--match", action="append", default=[], metavar="GLOB",
                        help="Match map keys (shards/..., index/...) or file names (repeatable)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing local files")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    try:
        pull(args.directory, args.map_path, args.match, args.workers, args.overwrite)
    except (TransferError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
