# Transfer preprocessed data (shards and index)

Training needs two things from `data/`: the shards (`data/shards/`) and the game index (`data/index/games.npz`).
These scripts move both. Run them from the RoboIchi checkout with the project's Python environment active. They use
`requests`, which is in `requirements.txt`.

Upload reads `CGAS_KEY` from the checkout's ignored `.env` or from the environment. If your key is in another checkout,
point to it with `--env-file`.

```sh
python -m roboichi.data.upload_shards data --env-file /path/to/.env
```

Upload writes `shard-map.json` by default. Its keys are paths under the data root (`shards/shard_00000001.npz`,
`index/games.npz`, ...); each entry records the byte count, SHA-256 and download URL. The map is saved after every
successful upload, so rerunning the command skips files already mapped with the same checksum. Maps written before the
index was added hold bare shard names (`shard_00000001.npz`); they still load (read as `shards/...`), and rerunning
upload on such a map uploads only the index.

Copy the map to the destination machine and run:

```sh
python -m roboichi.data.pull_shards data --workers 8
```

Pull needs only the map. It verifies the byte count and SHA-256 before installing each file and skips local files that
already match (`--overwrite` replaces existing files). The shard manifest and the index are installed last, after every
shard, so an interrupted pull never looks complete. The index records the absolute shard path it was built from;
`roboichi/data/index.py` falls back to `<index dir>/../shards`, so the pulled `data/` works anywhere.

Both scripts default to the data root `data`, accept `--map PATH`, and transfer the shard NPZ files and JSON sidecars,
`shards/manifest.json`, `index/games.npz`, `index/index_stats.json` and `index/scan_stats.json`. Add a repeatable
`--match` glob to select files by key or file name, for example `--match "shard_01150001.*"` or `--match "index/*"`.

**The map contains direct download links: anyone holding it can download the data.** Share it only with the intended
recipients. The upload key is sent as a query parameter (the host's API requires it), so it can appear in the host's
logs; the scripts never print it.
