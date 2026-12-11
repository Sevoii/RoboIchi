"""Upload the preprocessed shards and the game index and record their download URLs in a JSON map."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import requests

from .shard_transfer import (
    DEFAULT_DIRECTORY, DEFAULT_MAP, TransferError, is_download_url, load_map, local_files, save_map,
)


UPLOAD_URL = "https://catgirlsare.sexy/api/upload"
KEY_NAME = "CGAS_KEY"
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
TIMEOUT = (30, 600)  # connect, read (seconds); a shard upload can take minutes


def read_key(path: Path) -> str:
    key = os.environ.get(KEY_NAME, "").strip()
    if key:
        return key
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() != KEY_NAME:
                continue
            key = value.strip()
            if len(key) >= 2 and key[0] == key[-1] and key[0] in "\"'":
                key = key[1:-1]
            if key:
                return key
    raise TransferError(f"Set {KEY_NAME} in {path} or in the environment.")


def upload(session: requests.Session, key: str, root: Path, map_path: Path, patterns: list[str]) -> None:
    paths = local_files(root, patterns)
    if not paths:
        raise TransferError(f"No matching files in {root}/shards or {root}/index.")
    files = load_map(map_path) if map_path.exists() else {}
    for name, path in paths:
        with path.open("rb") as source:
            size = os.fstat(source.fileno()).st_size
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
            existing = files.get(name)
            if existing and existing["sha256"] == checksum and existing["size"] == size:
                print(f"Already mapped {name}", flush=True)
                continue
            print(f"Uploading {name}", flush=True)
            source.seek(0)
            # The host takes the key as a query parameter; it is never printed (see main()).
            response = session.post(UPLOAD_URL, params={"key": key}, files={"file": (path.name, source)},
                                    timeout=TIMEOUT)
        if not response.ok:
            raise TransferError(f"Upload of {name} failed (HTTP {response.status_code}).")
        try:
            payload = response.json()
        except ValueError:
            raise TransferError(f"Upload of {name} returned invalid JSON.") from None
        url = payload.get("url") if isinstance(payload, dict) else None
        if not is_download_url(url):
            raise TransferError(f"Upload of {name} returned no HTTPS download URL.")
        files[name] = {"size": size, "sha256": checksum, "url": url}
        save_map(map_path, files)
    print(f"Shard map saved at {map_path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT_DIRECTORY,
                        help="data root holding shards/ and index/ (default: data)")
    parser.add_argument("--map", dest="map_path", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE,
                        help="File containing CGAS_KEY (default: worktree .env)")
    parser.add_argument("--match", action="append", default=[], metavar="GLOB",
                        help="Match map keys (shards/..., index/...) or file names (repeatable)")
    args = parser.parse_args(argv)
    try:
        key = read_key(args.env_file)
        with requests.Session() as session:
            upload(session, key, args.directory, args.map_path, args.match)
    except requests.RequestException as error:
        # Request exception messages can contain the API key in the request URL.
        print(f"Upload request failed ({type(error).__name__}).", file=sys.stderr)
        return 1
    except (TransferError, OSError, UnicodeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
