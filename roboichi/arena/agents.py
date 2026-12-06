# SPDX-License-Identifier: Apache-2.0
"""Agent protocol and reference agents for the duplicate arena.

An agent is a callable ``act(batch: AgentBatch) -> np.ndarray[int16]`` returning one Mortal-46 action index
(or, for ``kan_select`` rows, one tile type 0-33) per row of the batch, each inside that row's ``mask``.

What an agent sees (``AgentBatch``): only the decisions of the seats it owns plus those seats' *perspective*
event rows. There are no game seeds, no omniscient streams, no game ids and no information about which
other agents exist. ``game_idx`` is the VecEnv slot, which is recycled between games; ``new_game`` marks rows whose
(slot, seat) stream began a new game since the agent last saw that seat.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np

EV_KEYS = ("ev_type", "ev_actor", "ev_target", "ev_pai", "ev_flags", "ev_consumed")
KY_KEYS = ("ky_event_row", "ky_bakaze", "ky_kyoku", "ky_honba", "ky_kyotaku", "ky_oya", "ky_dora_marker",
           "ky_scores", "ky_tehais")
OC_KEYS = ("oc_event_row", "oc_kind", "oc_actor", "oc_target", "oc_deltas", "oc_ura_markers")
FAMILIES = (("ev", EV_KEYS), ("ky", KY_KEYS), ("oc", OC_KEYS))

# event type enum (bot/preprocess.py)
EV_START_GAME, EV_START_KYOKU, EV_TSUMO, EV_DAHAI = 0, 1, 2, 3

# the complete set of keys an AgentBatch exposes (tests assert nothing else, e.g. seeds / omniscient data, leaks)
BATCH_KEYS = frozenset(
    {"game_idx", "seat", "mask", "kan_select", "new_game"}
    | {f"{fam}_offsets" for fam, _ in FAMILIES}
    | {k for _, keys in FAMILIES for k in keys}
)


@dataclass
class AgentBatch:
    """Decisions of one agent's seats for one poll, with the perspective events accumulated since that agent last
    saw each (slot, seat).

    Per-row arrays (length n): ``game_idx`` int32 (VecEnv slot), ``seat`` uint8, ``mask`` uint64 (bit i = action i
    legal; kan-select rows: bits 0-33), ``kan_select`` bool, ``new_game`` bool (reset your state for this
    (game_idx, seat) *before* consuming the row's events; the first event row is then ``start_game``).

    Events are flat CSR in the same layout and encoding as ``VecEnv.poll()``: row i owns
    ``[ev_offsets[i], ev_offsets[i+1])`` of ``ev_*``, ``[ky_offsets[i], ky_offsets[i+1])`` of ``ky_*`` and
    ``[oc_offsets[i], oc_offsets[i+1])`` of ``oc_*``. They are the seat's perspective view (other seats' draws and
    initial hands are 255). ``ky_event_row`` / ``oc_event_row`` are positions in the whole game's stream. Event arrays
    are empty if the agent has ``needs_events = False``.
    """

    game_idx: np.ndarray
    seat: np.ndarray
    mask: np.ndarray
    kan_select: np.ndarray
    new_game: np.ndarray
    arrays: Dict[str, np.ndarray] = field(repr=False, default_factory=dict)

    def __len__(self) -> int:
        return len(self.game_idx)

    def keys(self):
        return list(self.as_dict())

    def as_dict(self) -> Dict[str, np.ndarray]:
        d = {"game_idx": self.game_idx, "seat": self.seat, "mask": self.mask, "kan_select": self.kan_select,
             "new_game": self.new_game}
        d.update(self.arrays)
        return d

    def __getitem__(self, key: str) -> np.ndarray:
        return self.as_dict()[key]

    def row_events(self, i: int) -> Dict[str, np.ndarray]:
        """Event slices of row `i`: keys of the ev/ky/oc families (no offsets)."""
        out = {}
        for fam, keys in FAMILIES:
            off = self.arrays[f"{fam}_offsets"]
            a, b = int(off[i]), int(off[i + 1])
            for k in keys:
                out[k] = self.arrays[k][a:b]
        return out


class Agent:
    """Base class of batched agents. Subclasses implement ``act``; ``needs_events=False`` lets the arena skip event
    bookkeeping (faster) for agents that only look at masks."""

    name: str = "agent"
    needs_events: bool = False

    def check_rule(self, rule) -> None:
        """Optional preflight: raise (ValueError) if this agent cannot play under `rule` (the value given to
        ``run_arena(rule=...)``; None = default Tenhou). Called once before the VecEnv is built."""

    def __call__(self, batch: AgentBatch) -> np.ndarray:
        return self.act(batch)

    def act(self, batch: AgentBatch) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


def mask_bits(mask: np.ndarray) -> np.ndarray:
    """uint64[n] -> bool[n, 64]."""
    m = np.asarray(mask, dtype=np.uint64)
    return ((m[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)


class RandomAgent(Agent):
    """Uniformly random legal action (kan-select rows: uniform over kannable tile types)."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, batch: AgentBatch) -> np.ndarray:
        n = len(batch)
        if n == 0:
            return np.zeros(0, dtype=np.int16)
        bits = mask_bits(batch.mask)
        r = self.rng.random((n, 64)) * bits
        return r.argmax(axis=1).astype(np.int16)


class FirstLegalAgent(Agent):
    """Always the lowest legal index: discards the lowest tile, calls chi/pon whenever possible and never riichi/wins."""

    name = "first"

    def act(self, batch: AgentBatch) -> np.ndarray:
        n = len(batch)
        if n == 0:
            return np.zeros(0, dtype=np.int16)
        return mask_bits(batch.mask).argmax(axis=1).astype(np.int16)


class SeatAgent(Agent):
    """Adapter base class for stateful agents: one state object per (game_idx, seat), created by ``new_state`` and
    replaced whenever the batch says ``new_game``. Implement:

    * ``new_state() -> object``
    * ``observe(state, seat, events: dict)`` -- consume the perspective events accumulated since the last decision
      of this seat (keys as in ``AgentBatch.row_events``); called before ``decide`` (also with empty events).
    * ``decide(state, seat, mask: int, kan_select: bool) -> int``
    """

    needs_events = True

    def __init__(self):
        self._states: Dict[Tuple[int, int], object] = {}

    def new_state(self):
        return None

    def observe(self, state, seat: int, events: Dict[str, np.ndarray]) -> None:
        pass

    def decide(self, state, seat: int, mask: int, kan_select: bool) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def act(self, batch: AgentBatch) -> np.ndarray:
        out = np.empty(len(batch), dtype=np.int16)
        for i in range(len(batch)):
            key = (int(batch.game_idx[i]), int(batch.seat[i]))
            st = self._states.get(key)
            if st is None or batch.new_game[i]:
                st = self._states[key] = self.new_state()
            seat = key[1]
            self.observe(st, seat, batch.row_events(i))
            out[i] = self.decide(st, seat, int(batch.mask[i]), bool(batch.kan_select[i]))
        return out


class _TsumogiriState:
    __slots__ = ("drawn",)

    def __init__(self):
        self.drawn = -1


class TsumogiriAgent(SeatAgent):
    """Deliberately weak: always discards the tile it just drew (tsumogiri), passes on every call / ron and never
    declares riichi or a win. Uses the perspective event rows to remember its last draw."""

    name = "weak"

    def new_state(self):
        return _TsumogiriState()

    def observe(self, state, seat, events):
        t, a, p = events["ev_type"], events["ev_actor"], events["ev_pai"]
        for j in range(len(t)):
            if t[j] == EV_TSUMO and a[j] == seat:
                state.drawn = int(p[j])
            elif t[j] == EV_DAHAI and a[j] == seat:
                state.drawn = -1

    def decide(self, state, seat, mask, kan_select):
        if kan_select:
            return (mask & -mask).bit_length() - 1
        if mask >> 45 & 1:
            return 45
        if 0 <= state.drawn < 37 and mask >> state.drawn & 1:
            return state.drawn
        low = mask & 0x1FFFFFFFFF  # discards 0-36
        if low:
            return (low & -low).bit_length() - 1
        return (mask & -mask).bit_length() - 1


AGENTS: Dict[str, Callable[[], Agent]] = {
    "random": RandomAgent,
    "weak": TsumogiriAgent,
    "tsumogiri": TsumogiriAgent,
    "first": FirstLegalAgent,
}


def make_agent(spec) -> Agent:
    """`spec` is an Agent instance, a callable batch -> actions (wrapped), a name from ``AGENTS`` or
    ``'module:callable'`` (a factory returning an agent). Wrapped callables may provide ``check_rule(rule)``."""
    if isinstance(spec, Agent):
        return spec
    if callable(spec):
        w = Agent()
        w.name = getattr(spec, "__name__", "callable")
        w.needs_events = bool(getattr(spec, "needs_events", True))
        w.act = spec  # type: ignore[method-assign]
        check_rule = getattr(spec, "check_rule", None)
        if callable(check_rule):
            w.check_rule = check_rule  # type: ignore[method-assign]
        return w
    if spec in AGENTS:
        return AGENTS[spec]()
    if ":" in spec:
        import importlib

        mod, _, attr = spec.partition(":")
        return make_agent(getattr(importlib.import_module(mod), attr)())
    raise ValueError(f"unknown agent {spec!r}; known: {sorted(AGENTS)} or 'module:factory'")
