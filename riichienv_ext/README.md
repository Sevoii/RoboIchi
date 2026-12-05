<!-- SPDX-License-Identifier: Apache-2.0 -->
# riichienv_ext

Apache-2.0 Rust crate + pyo3 module extending [RiichiEnv](https://github.com/smly/RiichiEnv) with:

* `codec` -- Tile136 <-> Tile37 and RiichiEnv `Action` <-> Mortal-46 action index / u64 legal mask
  (including the two-stage kan-select and red-five rules).
* `events` -- mjai events -> event / kyoku / outcome rows identical to the shard format of
  `bot/preprocess.py`, plus per-seat perspective masking.

Clean-room: written from the behavioural specs in `docs/plans/riichienv_ext_plan.md` (section 3); no libriichi /
Mortal source was used.

## Mortal-46 action space

| idx | meaning |
|---|---|
| 0-33 | discard a non-red tile of that type (a red-only five is 34-36, never 4/13/22) |
| 34/35/36 | discard red 5m / 5p / 5s |
| 37 | declare riichi (the discard is a separate decision) |
| 38/39/40 | chi, called tile lowest / middle / highest of the run |
| 41 | pon |
| 42 | kan (daiminkan / ankan / kakan); **always followed by a kan-select decision** |
| 43 | win (tsumo or ron) |
| 44 | kyuushu kyuuhai |
| 45 | pass (RiichiEnv offers it whenever a seat answers someone else's tile) |

Kan-select: legal set = de-red tile types 0-33 that can be kanned (mask bits 0-33). Tie-breaks when several
RiichiEnv actions share an index: the option that **consumes the most red fives** wins, then (discards) the drawn
tile (tsumogiri), then list order.

## Python API

```python
import riichienv_ext as X
obs = env.get_observation(seat); la = obs.legal_actions()
mask = X.legal_mask(la)                       # int, bit i = Mortal-46 index i legal
kmask = X.kan_select_mask(la)                 # int, bits 0-33 = kannable tile types
keys = X.legal_keys(la)                       # [(idx, kan_tile|None) | None] per action
act = X.resolve_action(la, idx, kan_tile=None, drawn=obs.drawn_tile)   # element of `la`, or None
X.action_key(act); X.tile136_to_37(t); X.tile37_to_136(t)
tables = X.encode_events(events, perspective=None)  # events: list[dict | str]; perspective: seat 0-3 or None
```

`encode_events` returns numpy arrays named and typed exactly like the shard arrays (`ev_*`, `ky_*`, `oc_*`;
game index 0, event rows = position in `events`). Perspective view for seat `s`: other seats' `tsumo` tiles and
`start_kyoku` hands become 255.

Actions are duck-typed (`action_type`, `tile`, `consume_tiles`), so RiichiEnv's own `Action` objects are used
directly; this crate does not register any RiichiEnv pyclass.

## Rust API

`riichienv_ext::codec::{tile136_to_37, tile37_to_136, action_key, legal_mask, kan_select_mask, legal_set, resolve}`,
`riichienv_ext::events::{EventEncoder (incremental), encode_events, EventTable}`.

## Build / test

```
python -m venv .venv && pip install maturin numpy pytest
maturin develop --release        # builds the python module (feature `python`)
cargo test --release             # Rust unit + random-game tests (no Python needed)
pytest tests/py                  # codec round trip, encoder == bot/preprocess.py, mask oracle vs shards
```

The path dependency on `riichienv-core` is in `Cargo.toml`; the core is used *without* its `python` feature.
