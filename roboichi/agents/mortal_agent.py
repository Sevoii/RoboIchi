# SPDX-License-Identifier: AGPL-3.0-or-later
"""Batched Mortal agent for the RoboIchi VecEnv.

LICENSING NOTE: this module links AGPL-3.0 code at run time -- `libriichi` (python module `riichi`, Mortal's
Rust library: PlayerState, observation encoder) and Mortal's model definition (`mortal/mortal/model.py`) plus
weights.  It is therefore AGPL-3.0-or-later and must stay OUTSIDE the Apache-2.0 crate `riichienv_ext`.  No
libriichi / Mortal code is copied into `riichienv_ext`; the two only meet through the numpy arrays of
`VecEnv.poll()`.

Design (see roboichi/agents/README.md):

* One libriichi ``PlayerState`` per (game, seat).  The perspective event-row streams of ``poll()`` are
  converted back to mjai JSON *in this module* (the row schema is lossless; `bot/preprocess.py::decode_game`
  is the reference) and fed to ``PlayerState.update``.  Hidden tiles (255) become ``"?"``.
* For every pending decision the observation is encoded with ``PlayerState.encode_obs(version, kan_select)``,
  all observations of one ``act`` call go through Mortal's Brain + DQN in batched forward passes.
* libriichi's legal mask is compared with the engine's mask (`mask` column of the poll); disagreements are
  counted and sampled in ``MortalAgent.stats`` (never silently hidden).  The action that is played is always
  inside the *engine's* mask.
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

try:  # libriichi's python module is called `riichi`
    import riichi
except ImportError as e:  # pragma: no cover
    raise ImportError("roboichi.agents.mortal_agent needs libriichi (python module `riichi`)") from e

import torch

try:  # arena protocol (Apache-2.0 package roboichi.arena)
    from roboichi.arena.agents import Agent as _Base
except ImportError:  # pragma: no cover
    _Base = object

PS_CLS = riichi.state.PlayerState
REPO = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_DIR = REPO / "mortal" / "mortal"

# ---- row schema (bot/preprocess.py) ----------------------------------------------------------------------
TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["5mr", "5pr", "5sr"]
_T = TILES + ["?"] * (256 - len(TILES))  # 255 (and any other unknown id) -> "?"
_TQ = [f'"{t}"' for t in _T]
BAKAZE = ["E", "S", "W", "N"]
(T_START_GAME, T_START_KYOKU, T_TSUMO, T_DAHAI, T_CHI, T_PON, T_DAIMINKAN, T_KAKAN, T_ANKAN, T_DORA, T_REACH,
 T_REACH_ACC, T_HORA, T_RYUKYOKU, T_END_KYOKU, T_END_GAME) = range(16)
NONE = 255
ACTION_SPACE = 46


def _tile_list(ids) -> str:
    return "[" + ",".join(_TQ[x] for x in ids if x != NONE) + "]"


def _mask_to_u64(mask_bool: np.ndarray) -> int:
    return int(sum(1 << i for i in np.flatnonzero(mask_bool)))


def _bits(m: int) -> list:
    return [i for i in range(64) if m >> i & 1]


def _load_model_module(path: Path):
    spec = importlib.util.spec_from_file_location("roboichi_mortal_model", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MortalParityError(RuntimeError):
    """strict mode: libriichi and the engine disagree (or inference is unusable)."""


def check_rule(rule) -> None:
    """Reject rule configurations the adapter cannot play faithfully.  `rule` is anything accepted by
    ``VecEnv(rule=...)`` (dict / ``riichienv.GameRule`` / preset name)."""
    if isinstance(rule, str):
        bad = rule.lower() == "mjsoul"  # the Mjsoul preset enables kokushi-on-ankan
    elif isinstance(rule, dict):
        bad = bool(rule.get("allows_ron_on_ankan_for_kokushi_musou", False))
    else:
        bad = bool(getattr(rule, "allows_ron_on_ankan_for_kokushi_musou", False))
    if bad:
        raise ValueError("MortalAgent does not support allows_ron_on_ankan_for_kokushi_musou (Mjsoul preset): "
                         "libriichi never offers a ron on an ankan, so the engine's win window cannot be played")


class MortalAgent(_Base):
    """Batched Mortal opponent / baseline.

    ``act(batch)`` takes the dict returned by ``VecEnv.poll()`` and returns ``int16[n_decisions]`` Mortal-46
    answers (kan-select rows: tile type 0-33), ready for ``VecEnv.step``.

    Parameters
    ----------
    weights_dir : directory with ``mortal_brain.safetensors`` / ``mortal_dqn.safetensors`` (and optionally
        ``model.py`` / ``config.json``); default ``<repo>/mortal/mortal``.
    device : torch device; default cuda if available.
    version : observation / model version (the shipped weights are v4).
    batch_size : max rows per forward pass (the encoded observations of one ``act`` call are chunked).
    greedy : argmax of the masked Q values; otherwise sample ``softmax(q / temperature)`` over legal actions.
    temperature : sampling temperature (``greedy=False``; default 1.0).  ``greedy=True`` ignores it.
    seed : numpy generator seed for sampling.
    amp : ``None`` / ``"fp16"`` / ``"bf16"`` autocast on cuda.  Default ``None`` (fp32; exact reference).
    skip_forced : do not encode / evaluate decisions with a single legal action (Mortal's own "quick eval").
        Disables the mask-agreement check for those rows; tests turn it off.
    strict : raise ``MortalParityError`` instead of substituting a fallback action on any libriichi/engine mask
        disagreement, libriichi "cannot act", disjoint masks or non-finite Q values.  The ``mortal`` /
        ``mortal_fp16`` factories (arena / evaluation) turn it on.
    agari_guard : Mortal's ``enable_rule_based_agari_guard`` (stock behaviour, default on): if the chosen action is
        43 (win) and libriichi's ``PlayerState.rule_based_agari()`` vetoes it (all-last, last place, the win
        cannot leave last place), take the best other Q action, exactly like native Mortal.
    use_batch_encoder : use ``riichi.state.encode_obs_batch`` (parallel, GIL-free; added to our libriichi copy
        in this worktree) when available.
    controlled : optional ``bool[n_games, 4]`` (or callable ``batch -> that``) selecting the (game, seat)
        pairs this agent plays.  Only these streams get a ``PlayerState`` and only their decision rows are
        answered (the other rows of the returned array are -1).  Must not change during a game.  Default: all.
    """

    name = "mortal"
    needs_events = True

    def __init__(self, weights_dir=None, device=None, version: int = 4, batch_size: int = 256, greedy: bool = True,
                 temperature: Optional[float] = None, *, seed: int = 0, amp: Optional[str] = None,
                 skip_forced: bool = True, controlled=None, log_examples: int = 20,
                 use_batch_encoder: bool = True, strict: bool = False, agari_guard: bool = True):
        self.weights_dir = Path(weights_dir) if weights_dir is not None else DEFAULT_WEIGHTS_DIR
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.version = version
        self.batch_size = int(batch_size)
        self.greedy = bool(greedy)
        self.temperature = 1.0 if temperature is None else float(temperature)
        self.amp = amp
        self.skip_forced = skip_forced
        self.controlled = controlled
        self.log_examples = log_examples
        self.use_batch_encoder = use_batch_encoder
        self.strict = strict
        self.agari_guard = agari_guard
        if agari_guard and not hasattr(PS_CLS, "rule_based_agari"):
            raise RuntimeError("this libriichi build lacks PlayerState.rule_based_agari (needed for agari_guard=True);"
                               " rebuild libriichi from this worktree (see roboichi/agents/README.md)")
        if strict and not hasattr(PS_CLS, "legal_mask"):
            raise RuntimeError("strict mode needs PlayerState.legal_mask; rebuild libriichi from this worktree")
        self._pending: dict = {}  # (game, seat) -> [json] dora events held back after a kakan (see _feed)
        self._rng = np.random.default_rng(seed)
        self._load()
        self._states: dict = {}  # (game, seat) -> riichi.state.PlayerState
        self.reset_stats()

    # ------------------------------------------------------------------------------------------------ setup
    def _load(self):
        from safetensors.torch import load_file
        wd = self.weights_dir
        model_py = wd / "model.py"
        if not model_py.exists():
            model_py = DEFAULT_WEIGHTS_DIR / "model.py"
        mod = _load_model_module(model_py)
        cfg = {"conv_channels": 192, "num_blocks": 40}
        if (wd / "config.json").exists():
            cfg.update(json.loads((wd / "config.json").read_text()).get("resnet", {}))
        dev = str(self.device)
        self.brain = mod.Brain(version=self.version, conv_channels=cfg["conv_channels"],
                               num_blocks=cfg["num_blocks"]).eval()
        self.dqn = mod.DQN(version=self.version).eval()
        self.brain.load_state_dict(load_file(wd / "mortal_brain.safetensors", device="cpu"))
        self.dqn.load_state_dict(load_file(wd / "mortal_dqn.safetensors", device="cpu"))
        self.brain.to(self.device)
        self.dqn.to(self.device)

    @staticmethod
    def check_rule(rule) -> None:
        """Arena preflight hook (`roboichi.arena.agents.Agent.check_rule`)."""
        check_rule(rule)

    def _check_unasked(self, touched, asked, poll_mode):
        """Raw polls only (arena rows exist only for decisions): a controlled stream libriichi thinks can act while
        the engine asked nothing is a parity violation (counted; strict mode raises)."""
        for (g, s) in (touched if poll_mode else ()):
            if (g, s) not in asked:
                cans = self._states[(g, s)].last_cans
                if cans.can_act:
                    self.stats["lib_actable_not_asked"] += 1
                    ex = self.stats["unasked_examples"]
                    if len(ex) < self.log_examples:
                        ex.append(self._example(g, s, None, 0, cans))
                    if self.strict:
                        raise MortalParityError("libriichi can act but the engine did not ask (game %d seat %d): %s"
                                                % (g, s, ex[-1:]))
        self.stats["checked_streams"] += len(touched)

    def _forced_ok(self, g, s, kan_select, m_ours) -> bool:
        """May the single-action shortcut be taken?  In strict mode the engine's mask must first equal libriichi's
        (`PlayerState.legal_mask`, no observation encoding); otherwise (non-strict) it always may."""
        if not self.strict:
            return True
        st = self._states.get((g, s))
        if st is None:
            raise RuntimeError(f"decision for game {g} seat {s} without a PlayerState")
        cans = st.last_cans
        if not cans.can_act:
            self.stats["lib_cannot_act"] += 1
            self._count_mismatch("lib_cannot_act", g, s, kan_select, m_ours, 0, cans)
            raise MortalParityError(f"libriichi cannot act but the engine asked (singleton {_bits(m_ours)}, game {g} "
                                    f"seat {s}); unsupported rule? see check_rule(). {self.stats['examples'][-1:]}")
        m_lib = st.legal_mask(bool(kan_select))
        if m_lib != m_ours:
            self.stats["mask_disagree"] += 1
            self._count_mismatch("forced", g, s, kan_select, m_ours, m_lib, cans)
            raise MortalParityError("mask disagreement on a forced decision: %s" % self.stats["examples"][-1:])
        self.stats["mask_agree"] += 1
        return True

    def reset_stats(self):
        self.stats = {
            "decisions": 0, "forced_skipped": 0, "encoded": 0, "kan_select": 0,
            "mask_agree": 0, "mask_disagree": 0, "lib_cannot_act": 0, "no_intersection": 0, "nonfinite_q": 0, "agari_vetoed": 0,
            "lib_actable_not_asked": 0, "checked_streams": 0, "events_fed": 0, "new_games": 0,
            "t_update": 0.0, "t_encode": 0.0, "t_model": 0.0, "t_total": 0.0, "forward_batches": 0,
            "examples": [], "unasked_examples": [],
            "disagree_by_kind": {},
        }

    @property
    def n_checked(self) -> int:
        return self.stats["mask_agree"] + self.stats["mask_disagree"]

    # --------------------------------------------------------------------------------------- event feeding
    def _feed(self, batch, streams):
        """Update PlayerStates from the CSR event rows of `batch`.  `streams`: list of (game, seat, k, new_game)
        where `k` is the CSR stream index of the rows (poll(): game*4+seat; AgentBatch: the row number)."""
        evo = batch["ev_offsets"]
        kyo = batch["ky_offsets"]
        oco = batch["oc_offsets"]
        # flat python lists (one conversion per call)
        et = batch["ev_type"].tolist(); ea = batch["ev_actor"].tolist(); eg = batch["ev_target"].tolist()
        ep = batch["ev_pai"].tolist(); ef = batch["ev_flags"].tolist(); ec = batch["ev_consumed"].tolist()
        kb = batch["ky_bakaze"].tolist(); kk = batch["ky_kyoku"].tolist(); kh = batch["ky_honba"].tolist()
        kt = batch["ky_kyotaku"].tolist(); ko = batch["ky_oya"].tolist(); kd = batch["ky_dora_marker"].tolist()
        ks = batch["ky_scores"].tolist(); kth = batch["ky_tehais"].tolist()
        ocd = batch["oc_deltas"].tolist(); ocu = batch["oc_ura_markers"].tolist()
        evo_l = evo.tolist(); kyo_l = kyo.tolist(); oco_l = oco.tolist()
        PS = riichi.state.PlayerState
        fed = 0
        touched = []
        for (g, s, k, newg) in streams:
            if newg:
                self.stats["new_games"] += 1
                self._states[(g, s)] = PS(s)
                self._pending.pop((g, s), None)
            if True:
                r0, r1 = evo_l[k], evo_l[k + 1]
                if r0 == r1:
                    continue
                st = self._states.get((g, s))
                if st is None:
                    raise RuntimeError(f"events for game {g} seat {s} without start_game (controlled set changed "
                                       "mid-game?)")
                pend = self._pending.pop((g, s), None)
                if pend:  # dora deferred from the previous call, applied before anything newer
                    for js in pend:
                        st.update(js)
                # A slice that ends in `kakan, dora...` is a chankan response window.  Native Mortal answers it
                # before the pending indicator is revealed (and `update(dora)` would erase the ron candidate), so
                # hold the trailing dora back until this stream is fed again.
                r_stop = r1
                while r_stop > r0 and et[r_stop - 1] == T_DORA:
                    r_stop -= 1
                if r_stop < r1 and r_stop > r0 and et[r_stop - 1] == T_KAKAN:
                    self._pending[(g, s)] = [f'{{"type":"dora","dora_marker":{_TQ[ep[r]]}}}'
                                             for r in range(r_stop, r1)]
                else:
                    r_stop = r1
                ki = kyo_l[k]
                oi = oco_l[k]
                for r in range(r0, r_stop):
                    t = et[r]
                    if t == T_TSUMO:
                        js = f'{{"type":"tsumo","actor":{ea[r]},"pai":{_TQ[ep[r]]}}}'
                    elif t == T_DAHAI:
                        js = (f'{{"type":"dahai","actor":{ea[r]},"pai":{_TQ[ep[r]]},'
                              f'"tsumogiri":{"true" if ef[r] & 1 else "false"}}}')
                    elif t == T_START_KYOKU:
                        th = ",".join("[" + ",".join(_TQ[x] for x in h) + "]"
                                      for h in kth[ki])
                        js = (f'{{"type":"start_kyoku","bakaze":"{BAKAZE[kb[ki]]}","dora_marker":{_TQ[kd[ki]]},'
                              f'"kyoku":{kk[ki]},"honba":{kh[ki]},"kyotaku":{kt[ki]},"oya":{ko[ki]},'
                              f'"scores":{ks[ki]},"tehais":[{th}]}}')
                        ki += 1
                    elif t in (T_CHI, T_PON, T_DAIMINKAN):
                        nm = ("chi", "pon", "daiminkan")[t - T_CHI]
                        js = (f'{{"type":"{nm}","actor":{ea[r]},"target":{eg[r]},"pai":{_TQ[ep[r]]},'
                              f'"consumed":{_tile_list(ec[r])}}}')
                    elif t == T_KAKAN:
                        js = (f'{{"type":"kakan","actor":{ea[r]},"pai":{_TQ[ep[r]]},'
                              f'"consumed":{_tile_list(ec[r])}}}')
                    elif t == T_ANKAN:
                        js = f'{{"type":"ankan","actor":{ea[r]},"consumed":{_tile_list(ec[r])}}}'
                    elif t == T_DORA:
                        js = f'{{"type":"dora","dora_marker":{_TQ[ep[r]]}}}'
                    elif t == T_REACH:
                        js = f'{{"type":"reach","actor":{ea[r]}}}'
                    elif t == T_REACH_ACC:
                        js = f'{{"type":"reach_accepted","actor":{ea[r]}}}'
                    elif t == T_HORA:
                        js = (f'{{"type":"hora","actor":{ea[r]},"target":{eg[r]},"deltas":{ocd[oi]},'
                              f'"ura_markers":{_tile_list(ocu[oi])}}}')
                        oi += 1
                    elif t == T_RYUKYOKU:
                        js = f'{{"type":"ryukyoku","deltas":{ocd[oi]}}}'
                        oi += 1
                    elif t == T_START_GAME:
                        js = '{"type":"start_game","names":["a","b","c","d"]}'
                    elif t == T_END_KYOKU:
                        js = '{"type":"end_kyoku"}'
                    elif t == T_END_GAME:
                        js = '{"type":"end_game"}'
                    else:
                        raise ValueError(f"unknown event type {t}")
                    st.update(js)
                fed += r1 - r0
                touched.append((g, s))
        self.stats["events_fed"] += fed
        return touched

    # ---------------------------------------------------------------------------------------------- act
    def act(self, batch) -> np.ndarray:
        """`batch`: an arena ``AgentBatch`` (rows = decisions of this agent's seats, per-row perspective events)
        or the raw dict of ``VecEnv.poll()`` (all seats; see ``controlled``)."""
        t_all = time.perf_counter()
        poll_mode = isinstance(batch, dict) and "n_decisions" in batch
        if poll_mode:
            n_games = len(batch["new_game"])
            ctrl = self.controlled(batch) if callable(self.controlled) else self.controlled
            ctrl = np.ones((n_games, 4), bool) if ctrl is None else np.asarray(ctrl, bool)
            ng = batch["new_game"].tolist()
            streams = [(g, s, g * 4 + s, ng[g]) for g in range(n_games) for s in range(4) if ctrl[g, s]]
            n = int(batch["n_decisions"])
        else:
            n = len(batch)
            ctrl = None
            ngl = batch["new_game"].tolist()
            streams = [(g, s, i, ngl[i]) for i, (g, s) in enumerate(zip(batch["game_idx"].tolist(),
                                                                         batch["seat"].tolist()))]
        t0 = time.perf_counter()
        touched = self._feed(batch, streams)
        self.stats["t_update"] += time.perf_counter() - t0

        out = np.full(n, -1, np.int16)
        if n == 0:
            self._check_unasked(touched, set(), poll_mode)
            self.stats["t_total"] += time.perf_counter() - t_all
            return out
        gi = batch["game_idx"].tolist(); se = batch["seat"].tolist()
        masks = batch["mask"].tolist(); ksel = batch["kan_select"].tolist()

        self._check_unasked(touched, {(gi[i], se[i]) for i in range(n)}, poll_mode)

        rows, sts = [], []
        t0 = time.perf_counter()
        for i in range(n):
            g, s = gi[i], se[i]
            if ctrl is not None and not ctrl[g, s]:
                continue
            self.stats["decisions"] += 1
            m_ours = masks[i]
            if ksel[i]:
                self.stats["kan_select"] += 1
            if self.skip_forced and m_ours & (m_ours - 1) == 0 and self._forced_ok(g, s, ksel[i], m_ours):
                out[i] = m_ours.bit_length() - 1
                self.stats["forced_skipped"] += 1
                continue
            st = self._states.get((g, s))
            if st is None:
                raise RuntimeError(f"decision for game {g} seat {s} without a PlayerState")
            cans = st.last_cans
            if not cans.can_act:
                # libriichi believes there is nothing to do: cannot encode (it would panic)
                self.stats["lib_cannot_act"] += 1
                self._count_mismatch("lib_cannot_act", g, s, ksel[i], m_ours, 0, cans)
                if self.strict:
                    raise MortalParityError(
                        "libriichi cannot act but the engine asked (game %d seat %d, ours=%s). If the rule has "
                        "allows_ron_on_ankan_for_kokushi_musou (Mjsoul preset) this is the unsupported "
                        "kokushi-on-ankan window; see check_rule(). %s" % (g, s, _bits(m_ours), self.stats["examples"][-1:]))
                out[i] = self._fallback(m_ours)
                continue
            rows.append(i)
            sts.append(st)
        t_gather = time.perf_counter() - t0
        t0 = time.perf_counter()
        if rows:
            kflags = [bool(ksel[i]) for i in rows]
            obs_arr, mask_arr = self._encode(sts, kflags)
            self.stats["encoded"] += len(rows)
            for j, i in enumerate(rows):
                m_lib = _mask_to_u64(mask_arr[j])
                if m_lib == masks[i]:
                    self.stats["mask_agree"] += 1
                else:
                    self.stats["mask_disagree"] += 1
                    cans = sts[j].last_cans
                    kind = ("kan_select" if ksel[i] else "own_turn" if cans.can_discard else "response")
                    self._count_mismatch(kind, gi[i], se[i], ksel[i], masks[i], m_lib, cans)
                    if self.strict:
                        raise MortalParityError("mask disagreement: %s" % self.stats["examples"][-1:])
        self.stats["t_encode"] += t_gather + time.perf_counter() - t0

        if rows:
            t0 = time.perf_counter()
            q = self._forward(obs_arr, mask_arr)  # float32 [B, 46] cpu, -inf outside lib mask
            for j, i in enumerate(rows):
                m_ours = masks[i]
                allowed = np.zeros(ACTION_SPACE, bool)
                for b in _bits(m_ours):
                    allowed[b] = True
                qi = np.where(allowed, q[j], -np.inf)
                m_lib = _mask_to_u64(mask_arr[j])
                inter = np.zeros(ACTION_SPACE, bool)
                for bit in _bits(m_ours & m_lib):
                    inter[bit] = True
                if not inter.any():
                    self.stats["no_intersection"] += 1
                    if self.strict:
                        raise MortalParityError(f"disjoint legal masks (game {gi[i]} seat {se[i]} "
                                                f"ours={_bits(m_ours)} lib={_bits(m_lib)})")
                    out[i] = self._fallback(m_ours)
                elif not np.isfinite(q[j][inter]).all():
                    self.stats["nonfinite_q"] += 1
                    if self.strict:
                        raise MortalParityError(f"non-finite Q on legal actions (game {gi[i]} seat {se[i]} "
                                                f"legal={_bits(m_ours & m_lib)} q={q[j][inter].tolist()})")
                    out[i] = self._fallback(m_ours)
                else:
                    out[i] = self._choose(qi, sts[j], bool(ksel[i]))
                assert masks[i] >> int(out[i]) & 1, "Mortal produced an action outside the engine mask"
            self.stats["t_model"] += time.perf_counter() - t0
        sel = np.ones(n, bool) if ctrl is None else np.array([bool(ctrl[gi[i], se[i]]) for i in range(n)])
        assert (out[sel] >= 0).all()
        self.stats["t_total"] += time.perf_counter() - t_all
        return out

    # ------------------------------------------------------------------------------------------- helpers
    def _choose(self, qi: np.ndarray, st, kan_select: bool) -> int:
        """Greedy / sampled action from masked Q values `qi` (-inf = illegal), with Mortal's agari guard."""
        if self.greedy:
            a = int(np.argmax(qi))
        else:
            z = qi / self.temperature
            z = z - z.max()
            p = np.exp(z)
            p /= p.sum()
            a = int(self._rng.choice(ACTION_SPACE, p=p))
        if a == 43 and self.agari_guard and not kan_select and not st.rule_based_agari():
            # native: q[43] = f32::MIN, then argmax over everything (illegal actions are -inf)
            self.stats["agari_vetoed"] += 1
            q2 = qi.copy()
            q2[43] = np.finfo(np.float32).min
            m = q2.max()
            best = np.flatnonzero(q2 == m)
            # Scores are finite or -inf. Rust total_cmp also distinguishes signed zeros.
            if m == 0:
                positive_zeros = best[~np.signbit(q2[best])]
                if positive_zeros.size:
                    best = positive_zeros
            a = int(best[-1])  # Rust max_by takes the last equal maximum.
        return a

    @staticmethod
    def _fallback(m: int) -> int:
        for pref in (43, 45):
            if m >> pref & 1:
                return pref
        return (m & -m).bit_length() - 1

    def _example(self, g, s, ksel, m_ours, cans, m_lib=0):
        st = self._states.get((g, s))
        try:  # brief_info can panic inside libriichi on some states (debug helper only)
            info = st.brief_info().replace(chr(10), " | ")[:300] if st is not None else ""
        except BaseException:  # noqa: BLE001 - pyo3 PanicException
            info = "<brief_info failed>"
        return {"game": g, "seat": s, "kan_select": ksel, "ours": _bits(m_ours), "lib": _bits(m_lib),
                "cans": {k: getattr(cans, k) for k in dir(cans) if k.startswith("can_") and getattr(cans, k) is True},
                "info": info}

    def _count_mismatch(self, kind, g, s, ksel, m_ours, m_lib, cans):
        d = self.stats["disagree_by_kind"]
        d[kind] = d.get(kind, 0) + 1
        if len(self.stats["examples"]) < self.log_examples:
            ex = self._example(g, s, bool(ksel), m_ours, cans, m_lib)
            ex["kind"] = kind
            ex["only_ours"] = _bits(m_ours & ~m_lib)
            ex["only_lib"] = _bits(m_lib & ~m_ours)
            self.stats["examples"].append(ex)

    def _encode(self, states, kan_flags):
        """-> (obs float32 [B, C, 34], mask bool [B, 46]); libriichi's batch encoder (rayon, GIL released) when
        this libriichi build has it, else one python call per state."""
        if self.use_batch_encoder and hasattr(riichi.state, "encode_obs_batch"):
            return riichi.state.encode_obs_batch(states, self.version, kan_flags)
        enc = [st.encode_obs(self.version, k) for st, k in zip(states, kan_flags)]
        return np.stack([e[0] for e in enc]), np.stack([e[1] for e in enc])

    @torch.no_grad()
    def _forward(self, obs, mask) -> np.ndarray:
        outs = []
        for a in range(0, len(obs), self.batch_size):
            ob = torch.from_numpy(obs[a:a + self.batch_size]).to(self.device)
            mk = torch.from_numpy(mask[a:a + self.batch_size]).to(self.device)
            if self.amp and self.device.type == "cuda":
                dt = torch.float16 if self.amp == "fp16" else torch.bfloat16
                with torch.autocast("cuda", dtype=dt):
                    q = self.dqn(self.brain(ob), mk)
            else:
                q = self.dqn(self.brain(ob), mk)
            outs.append(q.float().cpu().numpy())
            self.stats["forward_batches"] += 1
        return np.concatenate(outs, 0)

    # convenience: arena protocol alias
    __call__ = act


def _report_at_exit(agent: MortalAgent) -> None:
    import atexit
    import sys

    def rep():
        st = agent.stats
        if st["decisions"]:
            print("[mortal_agent] decisions=%d encoded=%d forced_skipped=%d | substitutions: mask_disagree=%d "
                  "lib_cannot_act=%d no_intersection=%d nonfinite_q=%d lib_actable_not_asked=%d | agari_vetoed=%d"
                  % (st["decisions"], st["encoded"], st["forced_skipped"], st["mask_disagree"], st["lib_cannot_act"],
                     st["no_intersection"], st["nonfinite_q"], st["lib_actable_not_asked"], st["agari_vetoed"]),
                  file=sys.stderr)
    atexit.register(rep)


def mortal(**kw) -> MortalAgent:
    """Factory for ``python -m roboichi.arena ... --baseline roboichi.agents.mortal_agent:mortal``: stock Mortal
    (fp32 greedy, shipped v4 weights, agari guard on, forced decisions skipped) in strict mode: any libriichi /
    engine disagreement raises instead of being papered over.  Substitution counters are printed at exit."""
    kw.setdefault("strict", True)
    ag = MortalAgent(**kw)
    _report_at_exit(ag)
    return ag


def mortal_fp16(**kw) -> MortalAgent:
    kw.setdefault("amp", "fp16")
    return mortal(**kw)


def mortal_unguarded(**kw) -> MortalAgent:
    """Like ``mortal`` without Mortal's rule-based agari guard."""
    kw.setdefault("agari_guard", False)
    return mortal(**kw)
