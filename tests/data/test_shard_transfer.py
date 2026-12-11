"""Shard/index transfer: upload builds the map, pull installs and verifies, legacy maps load, bad data is refused.
No network: a fake session stands in for the file host."""

import hashlib
import json

import pytest

from roboichi.data import pull_shards, upload_shards
from roboichi.data.shard_transfer import TransferError, load_map, matches, transfer_order


class FakeResponse:
    def __init__(self, status=200, payload=None, body=b""):
        self.status_code, self.ok, self._payload, self._body = status, 200 <= status < 300, payload, body

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._body), 3):  # small chunks exercise the size check
            yield self._body[i:i + 3]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeHost:
    """Stores uploads and serves them back by URL."""

    def __init__(self):
        self.blobs, self.keys = {}, []

    def post(self, url, params, files, timeout):
        self.keys.append(params["key"])
        name, source = files["file"]
        url = f"https://files.example/{len(self.blobs)}/{name}"
        self.blobs[url] = source.read()
        return FakeResponse(payload={"url": url})

    def get(self, url):
        return FakeResponse(body=self.blobs[url]) if url in self.blobs else FakeResponse(status=404)


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "src"
    (root / "shards").mkdir(parents=True)
    (root / "index").mkdir()
    for name, body in [("shards/shard_00000001.npz", b"npz-one"), ("shards/shard_00000001.json", b"{}"),
                       ("shards/manifest.json", b"[1]"), ("index/games.npz", b"the-index"),
                       ("index/index_stats.json", b"{}"), ("index/errors.jsonl", b"not transferred"),
                       ("shards/notes.txt", b"not transferred")]:
        (root / name).write_bytes(body)
    return root


def test_upload_then_pull_round_trip(tmp_path, data_root):
    host, map_path = FakeHost(), tmp_path / "map.json"
    upload_shards.upload(host, "secret", data_root, map_path, [])
    files = load_map(map_path)
    assert sorted(files) == ["index/games.npz", "index/index_stats.json", "shards/manifest.json",
                             "shards/shard_00000001.json", "shards/shard_00000001.npz"]
    assert files["index/games.npz"]["sha256"] == hashlib.sha256(b"the-index").hexdigest()
    upload_shards.upload(host, "secret", data_root, map_path, [])  # rerun: everything already mapped
    assert len(host.keys) == 5

    dest = tmp_path / "dest"
    pull_shards.pull(dest, map_path, [], workers=2, overwrite=False, get=host.get)
    for key in files:
        assert (dest / key).read_bytes() == (data_root / key).read_bytes()
    assert not (dest / "index" / "errors.jsonl").exists()
    pull_shards.pull(dest, map_path, [], workers=2, overwrite=False, get=host.get)  # rerun: verified in place


def test_legacy_bare_names_load_as_shards(tmp_path):
    entry = {"size": 1, "sha256": "0" * 64, "url": "https://files.example/x"}
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"version": 1, "files": {"shard_00000001.npz": entry, "manifest.json": entry}}))
    assert sorted(load_map(path)) == ["shards/manifest.json", "shards/shard_00000001.npz"]
    path.write_text(json.dumps({"version": 1, "files": {"shard_00000001.npz": entry,
                                                        "shards/shard_00000001.npz": entry}}))
    with pytest.raises(TransferError):
        load_map(path)  # the same file twice


def test_pull_refuses_corrupt_or_oversized_downloads(tmp_path):
    body = b"abcdef"
    good = {"size": len(body), "sha256": hashlib.sha256(body).hexdigest(), "url": "https://files.example/a"}
    get = lambda url: FakeResponse(body=b"abcdeX")  # noqa: E731
    with pytest.raises(TransferError, match="verification"):
        pull_shards.pull_file(get, tmp_path / "shards" / "shard_1.npz", good, overwrite=False)
    get = lambda url: FakeResponse(body=body + b"more")  # noqa: E731
    with pytest.raises(TransferError, match="exceeded"):
        pull_shards.pull_file(get, tmp_path / "shards" / "shard_1.npz", good, overwrite=False)
    assert not any((tmp_path / "shards").iterdir()), "no partial or temporary file is left behind"


def test_existing_mismatch_needs_overwrite(tmp_path):
    body = b"abcdef"
    entry = {"size": len(body), "sha256": hashlib.sha256(body).hexdigest(), "url": "https://files.example/a"}
    target = tmp_path / "index" / "games.npz"
    target.parent.mkdir()
    target.write_bytes(b"stale!")
    get = lambda url: FakeResponse(body=body)  # noqa: E731
    with pytest.raises(TransferError, match="overwrite"):
        pull_shards.pull_file(get, target, entry, overwrite=False)
    pull_shards.pull_file(get, target, entry, overwrite=True)
    assert target.read_bytes() == body


def test_names_and_order():
    assert matches("index/games.npz", []) and matches("shards/shard_00000001.npz", ["shard_0000000*"])
    assert not matches("index/errors.jsonl", []) and not matches("shard_00000001.npz", [])
    names = ["index/games.npz", "shards/manifest.json", "shards/shard_2.npz", "shards/shard_1.json"]
    assert sorted(names, key=transfer_order)[:2] == ["shards/shard_1.json", "shards/shard_2.npz"]


def test_upload_failure_does_not_print_key(tmp_path, data_root, capsys, monkeypatch):
    import requests

    class Boom:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *e): return False
        def post(self, *a, **k): raise requests.ConnectionError("https://host/api/upload?key=secret")

    monkeypatch.setattr(upload_shards.requests, "Session", Boom)
    monkeypatch.setenv("CGAS_KEY", "secret")
    assert upload_shards.main([str(data_root), "--map", str(tmp_path / "m.json")]) == 1
    assert "secret" not in capsys.readouterr().err
