# SPDX-License-Identifier: Apache-2.0
"""Batched policy agent for our transformer (`roboichi.model.MahjongModel`) inside `riichienv_ext.VecEnv`.

Protocol (shared with ``roboichi.agents.MortalAgent``): ``act(poll) -> int16[n_decisions]``, ``-1`` for rows the agent
does not control. ``controlled`` is ``None`` (all seats), a ``bool[n_games, 4]`` mask or ``callable(poll) -> mask``.

How the token stream reaches the model
--------------------------------------
``poll()`` does not carry token fields. They come from ``riichienv_ext.LiveTokenizer`` (one tokenizer per
(game, seat), driven by ``VecEnv.poll(omniscient=True)``): ``observe(poll)`` returns the position of every pending
decision and ``tokens(game, seat, max_len)`` rebuilds the *full prefix* of a seat's stream (there is no incremental
export). With KV caching enabled, the model processes only the unprocessed suffix. The live tokenizer must see every poll and the final
merged answers, so the agent needs two calls per step::

    p = env.poll(omniscient=True)        # ModelAgent.needs_omniscient = True
    a = agent.act(p)                     # observe + answer own rows (others -1)
    ... merge with the other agents' answers ...
    agent.commit(actions)                # the array given to env.step (LiveTokenizer.set_actions)
    env.step(actions)

``roboichi.arena.match.play_match`` does exactly that. Stand-alone use: ``play_poll_loop`` in ``match.py``.

Action mapping: the policy head has the 46 Mortal actions (0-33 discard, 34-36 red-five discard, 37 riichi, 38-40 chi,
41 pon, 42 kan, 43 win, 44 kyuushu, 45 pass), identical to the ``VecEnv.step`` action ids. A kan-select decision
(``poll["kan_select"]`` row, mask bits 0-33) is answered with the tile type 0-33 from the 34-way kan-select head.
Illegal actions are masked with the engine's ``poll["mask"]`` (``-inf``), forced decisions (one legal action) are
answered without the model.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from roboichi.data.pretrain import TOKEN_FIELDS, collate_pretrain
from roboichi.model.config import ModelConfig, preset
from roboichi.model.model import MahjongModel
from roboichi.train import ckpt as ckptio

DEFAULT_MAX_LEN = 2048


def resolve_checkpoint(path):
    """(weights path, trainer-config dict) of one checkpoint, resolved once so both belong together.

    * run dir with ``best.json``: the pointer is resolved a single time and the export dir gives weights and config.json;
    * export dir / ``model.safetensors`` in it: its own ``config.json``;
    * training checkpoint dir (``ckpt_*``, has ``train_state.json``): the config saved in that checkpoint (never the
      run-level ``config.json``, which may have changed since), read without loading the optimizer tensors.
    """
    p = Path(path)
    if p.is_dir() and (p / ckptio.BEST_POINTER).exists():
        p = ckptio.resolve_best(p)
    d = p if p.is_dir() else p.parent
    if (d / ckptio.JSON_FILE).is_file():
        return p, ckptio.read_saved_config(d)
    if (d / "config.json").is_file():
        return p, json.loads((d / "config.json").read_text())
    raise FileNotFoundError(f"no config.json or {ckptio.JSON_FILE} next to {path}")


def model_config_from_json(cfg: dict) -> ModelConfig:
    """`config.json` is either the trainer's full config (``model`` section = preset + overrides, ``moe.balance``) or a
    flat ``ModelConfig`` dict."""
    if "model" in cfg:
        m = dict(cfg["model"])
        m.setdefault("moe_balance", cfg.get("moe", {}).get("balance", "loss"))
        return preset(m.pop("preset"), **m) if "preset" in m else ModelConfig(**m)
    if "d_model" in cfg:
        return ModelConfig(**cfg)
    raise ValueError("config.json has neither a 'model' section nor ModelConfig fields")


def load_model(checkpoint, device="cpu"):
    """(model in eval mode, ModelConfig, trainer config dict) from a safetensors checkpoint (see docs/checkpoints.md)."""
    resolved, raw = resolve_checkpoint(checkpoint)
    mcfg = model_config_from_json(raw)
    if mcfg.format != "game":
        raise NotImplementedError(f"{checkpoint}: model.format={mcfg.format!r}; the arena agent only plays game-format models "
                                  "so far (round contexts + head -> action conversion via roboichi.model.actions are TODO)")
    sd = ckptio.load_model_weights(resolved)
    sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    model = MahjongModel(mcfg)
    model.load_state_dict(sd)
    return model.to(device).eval(), mcfg, raw


class LiveFeed:
    """`riichienv_ext.LiveTokenizer` plus the ordering contract: ``observe(poll)`` once per poll (idempotent for the same
    poll object), ``commit(actions)`` once per poll before the next ``observe``."""

    def __init__(self, aux=False, rule_flags=0):
        self.aux, self.rule_flags = aux, rule_flags
        self.live = None
        self.pos = np.zeros(0, np.int32)
        self._poll_id = None
        self._open = False

    def observe(self, poll):
        if self._poll_id is poll:
            return self.pos
        if "om_ev_offsets" not in poll:
            raise ValueError("ModelAgent needs VecEnv.poll(omniscient=True)")
        if self._open:
            raise RuntimeError("previous poll's actions were never committed (call agent.commit(actions) with the "
                               "array passed to VecEnv.step before the next poll)")
        if self.live is None:
            import riichienv_ext as X
            self.live = X.LiveTokenizer(len(poll["new_game"]), aux=self.aux, rule_flags=self.rule_flags)
        self.pos = self.live.observe(poll)
        self._poll_id, self._open = poll, True
        return self.pos

    def commit(self, actions):
        if self._open:
            self.live.set_actions(np.ascontiguousarray(actions, dtype=np.int16))
            self._open = False


class ModelAgent:
    """Our policy head as an arena agent. See the module docstring for the protocol.

    checkpoint   run dir (best export), export dir, checkpoint dir or model.safetensors; ModelConfig is read from the
                 neighbouring config.json.
    greedy       argmax of the masked logits; otherwise sample from softmax(logits / (temperature or 1)).
                 A ``temperature`` given with ``greedy=True`` is ignored (greedy wins).
    batch_size   max sequences per forward pass (rows are length-sorted, so padding stays small).
    amp          "bf16" | "fp16" | None (fp32) autocast for the forward pass.
    controlled   None | bool[n_games, 4] | callable(poll) -> bool[n_games, 4].
    max_len      token cap of the exported prefix (earliest rounds are dropped); default: the training ``data.max_len``.
    kv_cache     reuse attention for dense eager inference.
    compile      wrap the model in ``torch.compile`` (dynamic shapes; off by default, mainly useful on CUDA).
    """

    needs_omniscient = True

    def __init__(self, checkpoint, device: Optional[str] = None, greedy: bool = True, temperature: Optional[float] = None,
                 batch_size: int = 64, amp: Optional[str] = "bf16", controlled=None, seed: int = 0,
                 max_len: Optional[int] = None, compile: bool = False, skip_forced: bool = True, name: str = "ours",
                 kv_cache: bool = False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.mcfg, self.raw_config = load_model(checkpoint, self.device)
        self.checkpoint = str(checkpoint)
        self.name = name
        self.greedy, self.temperature = greedy, temperature
        if temperature is not None and temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.batch_size = int(batch_size)
        if amp in (None, "none", "fp32"):
            self.amp_dtype = None
        elif amp in ("bf16", "fp16"):
            self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[amp]
        else:
            raise ValueError(f"amp must be None, 'bf16' or 'fp16', got {amp!r}")
        self.controlled = controlled
        self.skip_forced = skip_forced
        self.max_len = int(max_len or self.raw_config.get("data", {}).get("max_len", DEFAULT_MAX_LEN))
        if kv_cache and (compile or self.mcfg.moe):
            raise ValueError("KV caching requires a dense checkpoint and eager inference")
        self._kv_cache = {} if kv_cache else None
        self._fwd = torch.compile(self.model, dynamic=True) if compile else self.model
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.feed = LiveFeed()
        self.stats = {"decisions": 0, "forced": 0, "model_rows": 0, "forward_batches": 0, "kan_select": 0,
                      "t_tokens": 0.0, "t_model": 0.0, "t_total": 0.0}

    # -- protocol ----------------------------------------------------------------------------------------------
    def commit(self, actions) -> None:
        """Tell the live tokenizer the merged answers of this poll (the array passed to ``VecEnv.step``)."""
        self.feed.commit(actions)

    def act(self, poll) -> np.ndarray:
        t_all = time.perf_counter()
        new_poll = self.feed._poll_id is not poll
        pos = self.feed.observe(poll)
        if new_poll and self._kv_cache is not None:
            for game in np.flatnonzero(poll["new_game"]):
                for seat in range(4):
                    self._kv_cache.pop((int(game), seat), None)
        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        if n == 0:
            return out
        gi, se = poll["game_idx"], poll["seat"]
        ctrl = self.controlled(poll) if callable(self.controlled) else self.controlled
        sel = np.ones(n, bool) if ctrl is None else np.asarray(ctrl, bool)[gi, se]
        masks, ksel = poll["mask"], poll["kan_select"]
        todo = []
        for i in np.flatnonzero(sel).tolist():
            m = int(masks[i])
            if m == 0:
                raise RuntimeError(f"decision row {i} has an empty legal mask")
            self.stats["decisions"] += 1
            if self.skip_forced and m & (m - 1) == 0:  # exactly one legal action (or one kannable tile)
                out[i] = m.bit_length() - 1
                self.stats["forced"] += 1
            else:
                todo.append(i)
        if todo:
            t0 = time.perf_counter()
            samples = []
            for i in todo:
                tok = self.feed.live.tokens(int(gi[i]), int(se[i]), max_len=self.max_len)
                s = {k: tok[k] for k in TOKEN_FIELDS if k in tok}
                s["pos_shift"] = tok["pos_shift"]
                s["dec_pos"] = np.array([int(pos[i]) - int(tok["pos_shift"][0])], np.int64)
                s["dec_mask"] = np.array([masks[i]], np.uint64)
                s["dec_kan_select"] = np.array([bool(ksel[i])])
                samples.append(s)
            self.stats["t_tokens"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            if self._kv_cache is None:
                out[todo] = self._decide(samples)
            else:
                streams = [(int(gi[i]), int(se[i])) for i in todo]
                out[todo] = self._decide_cached(samples, streams)
            self.stats["t_model"] += time.perf_counter() - t0
            self.stats["model_rows"] += len(todo)
            self.stats["kan_select"] += int(ksel[todo].sum())
        self.stats["t_total"] += time.perf_counter() - t_all
        return out

    # -- model -------------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def _decide_cached(self, samples, streams):
        order = sorted(range(len(samples)), key=lambda j: len(samples[j]["kind"]))
        groups = {}
        for j in order:
            sample, stream = samples[j], streams[j]
            shift = int(sample["pos_shift"][0])
            stop = int(sample["dec_pos"][0]) + 1
            tentative = bool(sample["dec_kan_select"][0])
            old_shift, previous = self._kv_cache.get(stream, (shift, None))
            start = 0 if previous is None else previous[0][0].size(2)
            if old_shift != shift or start >= stop or not start:
                start, previous = 0, None
            groups.setdefault((start, stop, tentative), []).append((j, shift, previous))

        logits = torch.full((len(samples), self.mcfg.n_actions), float("-inf"), device=self.device)
        for (start, stop, tentative), rows in groups.items():
            retain = stop - int(tentative)
            for offset in range(0, len(rows), self.batch_size):
                indices, shifts, histories = zip(*rows[offset:offset + self.batch_size], strict=True)
                batch = {
                    key: torch.from_numpy(np.stack([samples[j][key][start:stop] for j in indices])).to(self.device)
                    for key in TOKEN_FIELDS if key in samples[indices[0]]
                }
                masks = torch.from_numpy(np.concatenate([samples[j]["dec_mask"] for j in indices]).view(np.int64))
                previous = None
                if start:
                    previous = tuple(
                        (torch.cat(keys), torch.cat(values))
                        for keys, values in (zip(*layer, strict=True) for layer in zip(*histories, strict=True))
                    ) if len(indices) > 1 else histories[0]
                with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
                    scores, saved = self.model.policy_cached(batch, previous, retain, masks.to(self.device), tentative)
                for i, (j, shift) in enumerate(zip(indices, shifts, strict=True)):
                    # A seat may keep its cache long after the other rows in the batch move on.
                    cache = saved if len(indices) == 1 else tuple(
                        (key[i:i + 1].clone(), value[i:i + 1].clone()) for key, value in saved
                    )
                    self._kv_cache[streams[j]] = (shift, cache)
                logits[list(indices), :scores.size(-1)] = scores
                self.stats["forward_batches"] += 1

        result = np.empty(len(samples), np.int16)
        for offset in range(0, len(order), self.batch_size):
            indices = order[offset:offset + self.batch_size]
            result[indices] = self._pick(logits[indices]).numpy()
        return result

    @torch.inference_mode()
    def _decide(self, samples) -> np.ndarray:
        order = sorted(range(len(samples)), key=lambda j: len(samples[j]["kind"]))
        res = np.empty(len(samples), np.int16)
        for a in range(0, len(order), self.batch_size):
            idx = order[a:a + self.batch_size]
            batch = collate_pretrain([samples[j] for j in idx], pad_to_multiple=64)
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
                o = self._fwd(batch, next_token=False, with_q=False)
            pol, kan = o["policy"].float(), o["kan_select"].float()
            ks_logits = torch.full_like(pol, float("-inf"))
            ks_logits[:, :kan.shape[1]] = kan
            logits = torch.where(batch["dec_kan_select"][:, None], ks_logits, pol)
            res[idx] = self._pick(logits).numpy()
            self.stats["forward_batches"] += 1
        return res

    def _pick(self, logits: torch.Tensor) -> torch.Tensor:
        """logits [N, 46] with -inf on illegal entries -> CPU int64 [N] (sampled ids never travel back to the device).

        Sampling draws from one CPU generator in poll / batch order, so a sampled run is reproducible for a fixed
        schedule (same slots, same wall list, same agents) but NOT across changes of the slot count or the schedule,
        which change which rows share a poll and in which order they are drawn."""
        if self.greedy:
            return logits.argmax(-1).cpu()
        t = self.temperature or 1.0
        return torch.multinomial(torch.softmax(logits / t, -1).cpu(), 1, generator=self.gen)[:, 0]
