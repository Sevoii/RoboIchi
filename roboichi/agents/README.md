<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# roboichi.agents

**License: AGPL-3.0-or-later.** Everything in this package links Mortal's AGPL code (`libriichi`, python module
`riichi`, and `mortal/mortal/model.py` + weights). It must stay out of the Apache-2.0 crate `riichienv_ext`;
the two meet only through the numpy arrays of `VecEnv.poll()` / `VecEnv.step()`.

## MortalAgent (`mortal_agent.py`)

```python
import riichienv_ext as X
from roboichi.agents.mortal_agent import MortalAgent
from roboichi.agents.runner import play

agent = MortalAgent(weights_dir=None,        # default <repo>/mortal/mortal (mortal_brain/dqn.safetensors)
                    device=None,             # cuda if available
                    version=4, batch_size=256,   # batch_size = max rows per forward pass
                    greedy=True, temperature=None, seed=0,
                    amp=None,                # None (fp32) | "fp16" | "bf16"
                    skip_forced=True,        # single-legal-action decisions are not evaluated
                    controlled=None)         # bool[n_games, 4] (or callable(poll)) of the seats this agent plays
env = X.VecEnv(64, range(64))
res = play(env, agent)                        # or: p = env.poll(); a = agent.act(p); env.step(a)
```

`act(poll) -> int16[n_decisions]` (arena protocol: batched, takes the `poll()` dict). With `controlled` the agent
answers only its (game, seat) rows; every other row of the returned array is `-1` (the caller merges answers of
several agents, `roboichi.agents.runner.play` fills the rest with random actions). `controlled` must stay constant
during a game (only controlled streams get a `PlayerState`; rotating the challenger between games works because
a new game rebuilds the states).

### How it works

1. **Events.** One `riichi.state.PlayerState(seat)` per controlled (game, seat). The perspective event-row
   streams of `poll()` are converted back into mjai JSON *inside this module* (the row schema of
   `bot/preprocess.py` is lossless, `decode_game` is the reference; 255 -> `"?"`) and fed with
   `PlayerState.update`. We did **not** use `VecEnv.current_log`: it is the unmasked omniscient log, would need
   `record_logs=True` (gzip/JSON bookkeeping per event) and the whole log is re-parsed per call, while the CSR
   deltas are exactly the new events per seat in the perspective view. `new_game` rebuilds the 4 states of the slot;
   events of non-controlled seats are skipped entirely.
2. **Obs.** For each pending decision `encode_obs(version, at_kan_select=kan_select_row)`; kan-select rows use
   the kan-select encoding of the *same* state (no events arrive between the "kan" answer and the kan-select
   poll). All observations of one `act` call are encoded in one call of `riichi.state.encode_obs_batch`
   (see "libriichi change"), then run through Brain + DQN in chunks of `batch_size`, `torch.no_grad`.
3. **Action.** Greedy = argmax of the masked Q values (`temperature`: softmax sampling). Mortal's own action ids are
   the Mortal-46 ids of `riichienv_ext` (0-33 discard, 34-36 red-five discard, 37 riichi, 38-40 chi, 41 pon, 42 kan,
   43 win, 44 kyuushu, 45 pass; kan-select answer = tile type 0-33) -- verified, see "Findings".
4. **Mask check.** libriichi's legal mask (returned by `encode_obs`) is compared bit-for-bit with the engine's
   `mask`; also, after every poll, every touched controlled stream for which libriichi says "can act" but the
   engine asked nothing is counted (`lib_actable_not_asked`), and decisions where libriichi says "cannot act" are
   counted (`lib_cannot_act`; these cannot be encoded and fall back to pass/win/lowest bit). Counters and the first
   `log_examples` disagreements (with `brief_info`) are in `agent.stats`. The played action is asserted to be in the
   **engine** mask; the Q values are computed with libriichi's mask.

`enable_quick_eval` is replicated by `skip_forced` (and also skips single-option kan selects).

### libriichi change

`libriichi/src/state/obs_repr.rs` gained `riichi.state.encode_obs_batch(states, version, kan_flags) ->
(obs[B,C,34] f32, mask[B,46] bool)`: rayon-parallel, GIL released. Purely additive (commit "libriichi: add
state.encode_obs_batch"). Rebuild into your own venv (never the shared one):

```
VIRTUAL_ENV=<venv> maturin develop --release -m libriichi/Cargo.toml     # CARGO_TARGET_DIR=<scratch>
```

Without it the agent falls back to one `encode_obs` call per state (same results, single threaded, holds the GIL).

### Tests / benchmark

```
pytest tests/mortal -s            # 4xMortal x 32 games, Mortal vs random x 64, determinism, sampling, ...
python -m roboichi.agents.bench_mortal --slots 64 256 [--no-batch-encoder] [--amp fp16]
python -m roboichi.agents.bench_mortal --amp-check
```
Results and findings are in the WP-H report / progress log of `docs/plans/riichienv_ext_plan.md`.

### Arena (`python -m roboichi.arena`)

`MortalAgent` subclasses `roboichi.arena.agents.Agent` (`needs_events = True`) and accepts an `AgentBatch`: row i
is a decision, its per-row CSR events are the perspective rows accumulated since this (slot, seat) was last seen,
`new_game` resets the `PlayerState`. Factories: `roboichi.agents.mortal_agent:mortal` (fp32 greedy) and
`:mortal_fp16`.

```
python -m roboichi.arena --challenger roboichi.agents.mortal_agent:mortal --baseline random --mode 1v3 --seeds 0:50 --slots 200
```
(the arena imports run in-process; the `--slots` value is also the max batch the model sees). The agent still
accepts a raw `poll()` dict (all seats, optional `controlled` mask) for use outside the arena.

### Review fixes (WP-H round 2)

* **Chained kakan / chankan.** A response window after a kakan can arrive as `... kakan, dora` (a kan's pending
  indicator is revealed by the engine before the chankan check). Native Mortal answers chankan *before* the
  indicator and `PlayerState.update(dora)` erases the ron candidate, so `_feed` holds back trailing `dora` events
  of a slice that ends in a kakan and applies them first thing when the stream is fed again (raw-poll and arena
  mode share this path; the held events live in `agent._pending`).
* **Kokushi robbing an ankan** (`allows_ron_on_ankan_for_kokushi_musou`, Mjsoul preset) is unsupported: libriichi
  never offers that ron. `MortalAgent.check_rule(rule)` / `mortal_agent.check_rule` raises `ValueError` for such
  rules (dict, `GameRule`, or `"mjsoul"`), and strict mode raises `MortalParityError` when the window appears.
  Before loading model weights, pass the rule you give to `VecEnv` or the arena to `MortalAgent.check_rule(rule)`.
* **Agari guard.** `agari_guard=True` (default, stock behaviour) uses the new `PlayerState.rule_based_agari()`
  python method: if the chosen action is 43 and the guard vetoes it, take the best other Q action (like native).
  `roboichi.agents.mortal_agent:mortal_unguarded` / `agari_guard=False` disable it.
* **Strict mode.** `strict=True` raises `MortalParityError` on any mask disagreement, libriichi "cannot act",
  disjoint masks or non-finite Q instead of substituting an action. The factories `mortal`, `mortal_fp16`,
  `mortal_unguarded` are strict and print the substitution counters (`mask_disagree`, `lib_cannot_act`,
  `no_intersection`, `nonfinite_q`, `agari_vetoed`) to stderr at exit; `bench_mortal` prints them per run.
  Forced decisions skipped by `skip_forced` are not mask-checked (only `can_act` is).
* Tests: `tests/mortal/test_mortal_parity.py` (scripted chained kakan with a real chankan choice compared to
  native `PlayerState`, agari-guard veto/allowed, strict, scalar-vs-batch encoder elementwise incl. multi-option
  kan-select, native `riichi.mjai.Bot` replay parity, arena with fewer slots than jobs).

### Review fixes (WP-H round 3)

* **Strict + forced decisions.** In strict mode a singleton (or one-option kan-select) mask is compared with
  libriichi's `PlayerState.legal_mask(kan_select)` (new pymethod, no observation encoding) *before* the shortcut
  is taken; a mismatch or "cannot act" raises. Raw polls also raise (strict) / count and print
  (`lib_actable_not_asked`) when libriichi can act in a stream the engine did not ask. In arena mode the agent only
  sees decision rows, so this check cannot run there (documented limitation; masks of decisions are still checked).
* **Non-finite Q** is checked on every action of the intersection of the engine and libriichi masks (illegal
  `-inf` outside it is expected); an empty intersection (`no_intersection`) and bad inference (`nonfinite_q`) are
  separate counters / errors.
* **Agari-guard tie-break** takes the LAST equal maximum after a veto (Rust `max_by(total_cmp)`).
  The constructor fails early if the libriichi build lacks `rule_based_agari` (rebuild from this worktree).
* **Arena rule hook.** `roboichi.arena.agents.Agent.check_rule(rule)` (default no-op, generic) is called by
  `run_arena` for both agents before the VecEnv is built; `MortalAgent` implements it with `check_rule`
  (kokushi-on-ankan rejected). `run_arena(..., rule={"allows_ron_on_ankan_for_kokushi_musou": True})` now fails up front.
  Raw-poll users must call `mortal_agent.check_rule(rule)` themselves.
* **Event order.** Since the fork update (`chankan_precedes_pending_kan_dora`, Tenhou default true) the engine answers
  chankan before revealing the pending dora, so slices end in `kakan` and nothing is deferred. VecEnv does not
  expose that rule field, so the old `kakan, dora` slice cannot be produced by the engine any more; the deferral
  stays for such streams and is tested on synthetic poll slices built from the real omniscient log
  (`tests/mortal/test_mortal_parity.py::test_legacy_order_slice_defers_dora`, raw and arena delivery).
