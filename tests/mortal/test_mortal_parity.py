# SPDX-License-Identifier: AGPL-3.0-or-later
"""WP-H review fixes: chained kakan/chankan boundary, agari guard, strict mode, encoder and native-replay parity."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import riichi  # noqa: E402
import riichienv_ext as X  # noqa: E402
from roboichi.agents import mortal_agent as MA  # noqa: E402
from roboichi.agents.mortal_agent import MortalAgent, MortalParityError, TILES  # noqa: E402
from roboichi.agents.runner import play  # noqa: E402

PS = riichi.state.PlayerState


def ev(**kw):
    return json.dumps(kw)


# ------------------------------------------------------------------------------------------ constructed rounds
T1, T2 = 32, 16  # F (daiminkan target), 8p (pon, then kakan'd; seat 3 waits on it)


def scripted_layout(hands, live, rinshan):
    """136-permutation: haipai, scripted draws first, then the rest in id order; rinshan as given."""
    used = [False] * 136

    def alloc(t):
        for i in range(t * 4, t * 4 + 4):
            if not used[i]:
                used[i] = True
                return i
        raise AssertionError(f"too many copies of {t}")

    haipai = [[alloc(t) for t in h] for h in hands]
    live_ids = [alloc(t) for t in live]
    rin = [alloc(t) for t in rinshan]
    rest = [i for i in range(136) if not used[i]]
    n_fill = 70 - len(live_ids)
    live_ids += rest[:n_fill]
    rest = rest[n_fill:]
    return dict(haipai=haipai, live=live_ids, rinshan=rin, dora_ind=rest[:5], ura_ind=rest[5:10])


def chained_kakan_env(rule=None):
    """seat0 discards T2 -> seat1 pon; seat0 later discards T1 -> seat1 daiminkan (dora pending), rinshan = 4th T2
    -> kakan with a real chankan ron for seat3 (ryanmen 5p/8p, holding no 8p)."""
    hands = [[1, 2, 5, 7, 9, 11, 12, 18, 21, 24, 25, 26, 28],
             [T1, T1, T1, T2, T2, 0, 3, 6, 10, 19, 23, 25, 27],
             [3, 5, 8, 9, 12, 17, 20, 21, 24, 27, 28, 29, 30],
             [0, 1, 2, 6, 7, 8, 18, 19, 20, 14, 15, 26, 26]]
    live = [T2, 29, 30, T1, 30, 29, 31, 31]
    rinshan = [T2, 31, 29, 30]
    env = X.VecEnv(1, [], rule=rule, threads=1, record_logs=True)
    env.start_game_from_round(0, scripted_layout(hands, live, rinshan), [25000] * 4, 0, 0, 0, 0, seed=5)
    return env


class ArenaFeed:
    """Mimics roboichi.arena's delivery: per (slot, seat) the perspective events accumulated since the agent last
    saw it, handed over at its decision rows (fresh = first delivery of a new game)."""

    FAM = (("ev", ("ev_type", "ev_actor", "ev_target", "ev_pai", "ev_flags", "ev_consumed")),
           ("ky", ("ky_event_row", "ky_bakaze", "ky_kyoku", "ky_honba", "ky_kyotaku", "ky_oya", "ky_dora_marker",
                   "ky_scores", "ky_tehais")),
           ("oc", ("oc_event_row", "oc_kind", "oc_actor", "oc_target", "oc_deltas", "oc_ura_markers")))

    def __init__(self):
        self.chunks = {}
        self.fresh = set()

    def batch(self, p):
        from roboichi.arena.agents import AgentBatch
        for g in range(len(p["new_game"])):
            if p["new_game"][g]:
                for s in range(4):
                    self.chunks[(g, s)] = []
                    self.fresh.add((g, s))
            for s in range(4):
                k = g * 4 + s
                sl = {}
                for fam, keys in self.FAM:
                    o = p[f"{fam}_offsets"]
                    for key in keys:
                        sl[key] = p[key][int(o[k]):int(o[k + 1])]
                self.chunks.setdefault((g, s), []).append(sl)
        n = int(p["n_decisions"])
        arrays = {}
        per_row = []
        newg = np.zeros(n, bool)
        for i in range(n):
            key = (int(p["game_idx"][i]), int(p["seat"][i]))
            per_row.append(self.chunks.get(key, []))
            self.chunks[key] = []
            newg[i] = key in self.fresh
            self.fresh.discard(key)
        for fam, keys in self.FAM:
            offs = [0]
            for ch in per_row:
                offs.append(offs[-1] + sum(len(c[keys[0]]) for c in ch))
            arrays[f"{fam}_offsets"] = np.array(offs, np.int64)
            for key in keys:
                parts = [c[key] for ch in per_row for c in ch]
                arrays[key] = np.concatenate(parts) if parts else p[key][:0]
        return AgentBatch(game_idx=p["game_idx"].copy(), seat=p["seat"].copy(), mask=p["mask"].copy(),
                          kan_select=p["kan_select"].copy(), new_game=newg, arrays=arrays)


def test_player_state_json_hides_opponent_tiles(monkeypatch):
    env = chained_kakan_env()
    poll = env.poll()
    monkeypatch.setattr(MortalAgent, "_load", lambda self: None)
    agent = MortalAgent(agari_guard=False)
    events_by_seat = {}

    class RecordingPlayerState:
        def __init__(self, seat):
            self.events = events_by_seat[seat] = []

        def update(self, payload):
            self.events.append(json.loads(payload))

    monkeypatch.setattr(riichi.state, "PlayerState", RecordingPlayerState)
    agent._feed(poll, [(0, seat, seat, True) for seat in range(4)])

    for seat, events in events_by_seat.items():
        [start] = [event for event in events if event["type"] == "start_kyoku"]
        assert len(start["tehais"]) == 4
        for owner, hand in enumerate(start["tehais"]):
            if owner == seat:
                assert len(hand) == 13 and "?" not in hand
            else:
                assert hand == ["?"] * 13
        [draw] = [event for event in events if event["type"] == "tsumo"]
        assert draw["actor"] == 0
        assert draw["pai"] == (TILES[T2] if seat == 0 else "?")
    assert set(events_by_seat) == {0, 1, 2, 3}


def native_obs(env, slot, seat, kan_select, legacy):
    """Observation of a fresh libriichi PlayerState fed the omniscient log (what native Mortal sees).  In the legacy
    event order the trailing dora of a `kakan, dora` slice comes after the chankan answer."""
    lines = env.current_log(slot)
    evs = [json.loads(l) if isinstance(l, str) else l for l in lines]
    if legacy:
        n = len(evs)
        while n and evs[n - 1]["type"] == "dora":
            n -= 1
        if n and evs[n - 1]["type"] == "kakan":
            evs = evs[:n]
    st = PS(seat)
    for e in evs:
        st.update(json.dumps(e))
    return st.encode_obs(4, kan_select)


def drive_chained(env, agent, tag, legacy, arena=False, log=None):
    """Scripted round; the chankan answer of seat 3 is FORCED to `tag` ("ron" -> 43, "pass" -> 45).  Every decision
    row's agent state is compared with native.  Returns a dict describing the chankan decision."""
    feed = ArenaFeed() if arena else None
    drawn = {}
    info = {"chankan": None}
    for _ in range(80):
        p = env.poll()
        if p["all_done"]:
            break
        for k in range(4):
            a, b = int(p["ev_offsets"][k]), int(p["ev_offsets"][k + 1])
            for r in range(a, b):
                if p["ev_type"][r] == 2 and p["ev_actor"][r] == k and p["ev_pai"][r] != 255:
                    drawn[k] = int(p["ev_pai"][r])
        n = int(p["n_decisions"])
        mine = agent.act(feed.batch(p) if arena else p)
        for i in range(n):
            seat, ks = int(p["seat"][i]), bool(p["kan_select"][i])
            st = agent._states[(0, seat)]
            o, m = st.encode_obs(4, ks)
            ro, rm = native_obs(env, 0, seat, ks, legacy)
            assert np.array_equal(m, rm) and np.array_equal(o, ro), f"obs mismatch seat {seat}"
            if log is not None:
                log.setdefault(seat, []).append(("K", int(mine[i])) if ks else int(mine[i]))
        acts = np.zeros(n, np.int16)
        for i in range(n):
            seat, m, ks = int(p["seat"][i]), int(p["mask"][i]), bool(p["kan_select"][i])
            bits = [b for b in range(46) if m >> b & 1]
            lo, hi = int(p["ev_offsets"][3]), int(p["ev_offsets"][4])
            if ks:
                acts[i] = bits[0] if len(bits) == 1 else (T1 if T1 in bits else T2)
            elif seat == 3 and 43 in bits and 45 in bits and 7 in p["ev_type"][lo:hi]:
                acts[i] = 43 if tag == "ron" else 45
                info["chankan"] = dict(events=[int(x) for x in p["ev_type"][lo:hi]], answer=int(acts[i]),
                                       pending=list(agent._pending.get((0, 3), [])), mine=int(mine[i]))
            elif seat == 1 and 41 in bits:
                acts[i] = 41
            elif seat == 1 and 42 in bits:
                acts[i] = 42
            elif 45 in bits:
                acts[i] = 45
            elif seat in drawn and drawn[seat] in bits and seat != 1:
                acts[i] = drawn[seat]
            else:
                acts[i] = [b for b in bits if b < 34][0]
        env.step(acts)
    return info


@pytest.mark.parametrize("arena", [False, True])
@pytest.mark.parametrize("tag", ["ron", "pass"])
def test_chained_kakan_default_event_order(tag, arena):
    """Current engine default (Tenhou `chankan_precedes_pending_kan_dora`): the slice ends in `kakan`; nothing is
    deferred and the parity with native holds at every decision."""
    env = chained_kakan_env()
    agent = MortalAgent(skip_forced=False, strict=True, agari_guard=False)
    info = drive_chained(env, agent, tag, legacy=False, arena=arena)
    c = info["chankan"]
    assert c is not None
    assert c["events"][-1] == 7 and 9 not in c["events"][-2:], c["events"]
    assert c["answer"] == (43 if tag == "ron" else 45) and c["pending"] == []
    assert not agent._pending


# ---- legacy event order, synthesised: the engine (default Tenhou) now answers chankan before revealing the pending
# dora; older engines emitted `kakan, dora` in one slice.  The omniscient log is identical in both orders, only the
# poll boundary differs, so build poll-shaped slices from the real log with the boundary after the dora.
_FAM_KEYS = ("ev_type", "ev_actor", "ev_target", "ev_pai", "ev_flags", "ev_consumed", "ky_event_row", "ky_bakaze",
             "ky_kyoku", "ky_honba", "ky_kyotaku", "ky_oya", "ky_dora_marker", "ky_scores", "ky_tehais",
             "oc_event_row", "oc_kind", "oc_actor", "oc_target", "oc_deltas", "oc_ura_markers")


def synth_poll(events, a, b, new_game, decisions):
    """Poll-shaped dict (1 game) with the perspective rows [a, b) of `events` for seats 0..3 and `decisions` =
    [(seat, mask, kan_select)]."""
    tabs = [X.encode_events(events, perspective=s) for s in range(4)]
    flat = {k: [] for k in _FAM_KEYS}
    offs = {"ev": [0], "ky": [0], "oc": [0]}
    for s in range(4):
        t = tabs[s]
        sel = {"ev": np.arange(a, b)}
        sel["ky"] = np.flatnonzero((t["ky_event_row"] >= a) & (t["ky_event_row"] < b))
        sel["oc"] = np.flatnonzero((t["oc_event_row"] >= a) & (t["oc_event_row"] < b))
        for k in _FAM_KEYS:
            flat[k].append(t[k][sel[k[:2]]])
        for fam in offs:
            offs[fam].append(offs[fam][-1] + len(sel[fam]))
    p = {k: np.concatenate(v) for k, v in flat.items()}
    for fam in offs:
        p[f"{fam}_offsets"] = np.array(offs[fam], np.int64)
    n = len(decisions)
    p.update(n_decisions=n, game_idx=np.zeros(n, np.int32), seat=np.array([d[0] for d in decisions], np.uint8),
             mask=np.array([d[1] for d in decisions], np.uint64), kan_select=np.array([d[2] for d in decisions], bool),
             new_game=np.array([new_game]))
    return p


@pytest.fixture(scope="module")
def chained_log():
    env = chained_kakan_env()
    agent = MortalAgent(skip_forced=False, strict=True, agari_guard=False)
    drive_chained(env, agent, "pass", legacy=False)
    evs = [json.loads(l) if isinstance(l, str) else l for l in env.current_log(0)]
    k = max(i for i, e in enumerate(evs) if e["type"] == "kakan")
    assert evs[k + 1]["type"] == "dora" and len(evs) > k + 4
    return evs, k


def _native_state(events, seat):
    st = PS(seat)
    for e in events:
        st.update(json.dumps(e))
    return st


@pytest.mark.parametrize("arena", [False, True])
@pytest.mark.parametrize("tag", ["ron", "pass"])
def test_legacy_order_slice_defers_dora(chained_log, tag, arena):
    evs, k = chained_log
    feed = ArenaFeed() if arena else None
    agent = MortalAgent(skip_forced=False, strict=True, agari_guard=False)
    mask = (1 << 43) | (1 << 45)
    p1 = synth_poll(evs, 0, k + 2, True, [(3, mask, False)])          # slice ends `kakan, dora`
    assert list(p1["ev_type"][int(p1["ev_offsets"][3]):int(p1["ev_offsets"][4])][-2:]) == [7, 9]
    answer = np.array([43 if tag == "ron" else 45], np.int16)
    out = agent.act(feed.batch(p1) if arena else p1)
    # state at the response == native state before the dora; the dora is held in the queue
    ref = _native_state(evs[:k + 1], 3)
    o, m = agent._states[(0, 3)].encode_obs(4, False)
    ro, rm = ref.encode_obs(4, False)
    assert np.array_equal(o, ro) and np.array_equal(m, rm) and m[43] and m[45]
    assert len(agent._pending[(0, 3)]) == 1 and '"dora"' in agent._pending[(0, 3)][0]
    assert int(out[0]) in (43, 45)                                      # evaluated, not the fallback
    assert agent.stats["encoded"] == 1 and agent.stats["lib_cannot_act"] == 0
    # next delivery: pass -> game goes on (dora first, then the rest); ron -> hora
    if tag == "pass":
        j = next(i for i in range(k + 2, len(evs))
                 if evs[i]["type"] == "tsumo" and _native_state(evs[:i + 1], 3).last_cans.can_act)
        ref = _native_state(evs[:j + 1], 3)
        dec = [(3, ref.legal_mask(False), False)]
        p2 = synth_poll(evs, k + 2, j + 1, False, dec)
        out = agent.act(feed.batch(p2) if arena else p2)
        o, m = agent._states[(0, 3)].encode_obs(4, False)
        ro, rm = ref.encode_obs(4, False)
        assert np.array_equal(o, ro) and np.array_equal(m, rm)
    else:
        tail = evs[:k + 2] + [{"type": "hora", "actor": 3, "target": 1, "deltas": [0, 0, 0, 0], "ura_markers": []},
                              {"type": "end_kyoku"}]
        p2 = synth_poll(tail, k + 2, k + 4, False, [])
        agent.act(feed.batch(p2) if arena else p2)
    if arena and tag == "ron":     # arena delivers events only with a decision row: still queued, harmless
        assert (0, 3) in agent._pending
    else:
        assert (0, 3) not in agent._pending
    assert agent.stats["mask_disagree"] == 0


@pytest.mark.parametrize("arena", [False, True])
def test_pending_dora_dropped_when_slot_is_recycled(chained_log, arena):
    evs, k = chained_log
    feed = ArenaFeed() if arena else None
    agent = MortalAgent(skip_forced=False, strict=True, agari_guard=False)
    p1 = synth_poll(evs, 0, k + 2, True, [(3, (1 << 43) | (1 << 45), False)])
    agent.act(feed.batch(p1) if arena else p1)
    assert (0, 3) in agent._pending
    env2 = X.VecEnv(1, [91])                            # a different game in the same slot
    seat3_seen = False
    for _ in range(300):
        p = env2.poll()
        if p["all_done"]:
            break
        if arena and not seat3_seen:
            assert (0, 3) in agent._pending             # arena: the stale entry waits for seat 3's fresh delivery
        out = agent.act(feed.batch(p) if arena else p)
        if 3 in [int(x) for x in p["seat"]]:
            seat3_seen = True
        if seat3_seen or not arena:
            assert (0, 3) not in agent._pending         # never leaks into the new game
        env2.step(out)
        if seat3_seen and _ > 20:
            break
    assert seat3_seen and (0, 3) not in agent._pending
    assert agent.stats["mask_disagree"] == agent.stats["lib_cannot_act"] == 0


# ------------------------------------------------------------------------------------------- agari guard
def _lastplace_state(scores):
    """Seat 0 (non-dealer, S4 all-last) draws a closed tsumo (ittsu, ~4000 points) with the given scores."""
    st = PS(0)
    st.update(ev(type="start_game", names=["a", "b", "c", "d"]))
    hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"]
    st.update(ev(type="start_kyoku", bakaze="S", dora_marker="2s", kyoku=4, honba=0, kyotaku=0, oya=3,
                 scores=scores, tehais=[hand, ["?"] * 13, ["?"] * 13, ["?"] * 13]))
    for a in (3,):  # a full turn first: a first-turn tsumo would be chiihou (yakuman)
        st.update(ev(type="tsumo", actor=a, pai="?"))
        st.update(ev(type="dahai", actor=a, pai="N", tsumogiri=True))
    st.update(ev(type="tsumo", actor=0, pai="C"))
    st.update(ev(type="dahai", actor=0, pai="C", tsumogiri=True))
    for a in (1, 2, 3):
        st.update(ev(type="tsumo", actor=a, pai="?"))
        st.update(ev(type="dahai", actor=a, pai="N", tsumogiri=True))
    st.update(ev(type="tsumo", actor=0, pai="4p"))
    assert st.last_cans.can_tsumo_agari
    return st


def test_agari_guard_veto_and_allowed_win():
    veto = _lastplace_state([14500, 30500, 20500, 34500])     # +~4000 cannot lift seat 0 out of last place
    ok = _lastplace_state([17000, 30500, 17500, 35000])        # +~4000 passes seat 2
    assert veto.rule_based_agari() is False
    assert ok.rule_based_agari() is True

    q = np.full(46, -np.inf, np.float32)
    q[43], q[0], q[1] = 5.0, 1.0, 2.0     # win has the best Q, 1m (idx 0) / 2m (idx 1) are the alternatives
    guarded = MortalAgent(agari_guard=True)
    unguarded = MortalAgent(agari_guard=False)
    assert guarded._choose(q, veto, False) == 1 and guarded.stats["agari_vetoed"] == 1
    assert guarded._choose(q, ok, False) == 43 and guarded.stats["agari_vetoed"] == 1
    assert unguarded._choose(q, veto, False) == 43
    # tie among the alternatives: native Rust max_by(total_cmp) takes the LAST maximum
    qt = np.full(46, -np.inf, np.float32)
    qt[43], qt[0], qt[1], qt[5] = 5.0, 1.0, 1.0, 0.5
    assert MortalAgent(agari_guard=True)._choose(qt, veto, False) == 1
    assert MortalAgent(agari_guard=True)._choose(qt, ok, False) == 43


# ------------------------------------------------------------------------------------------- strict / rules
@pytest.mark.parametrize(("alternatives", "expected"), [
    ([+0.0, -0.0], 0),
    ([+0.0, +0.0, -0.0], 1),
    ([-0.0, -0.0], 1),
])
def test_agari_guard_orders_signed_zeros(monkeypatch, alternatives, expected):
    monkeypatch.setattr(MortalAgent, "_load", lambda self: None)
    agent = MortalAgent(agari_guard=True)
    veto = _lastplace_state([14500, 30500, 20500, 34500])
    q = np.full(46, -np.inf, dtype=np.float32)
    q[:len(alternatives)] = alternatives
    q[43] = 5.0
    assert agent._choose(q, veto, False) == expected
    assert agent.stats["agari_vetoed"] == 1


def test_check_rule_rejects_kokushi_on_ankan():
    MortalAgent.check_rule("tenhou")
    with pytest.raises(ValueError):
        MortalAgent.check_rule("mjsoul")
    with pytest.raises(ValueError, match="kokushi"):
        MA.check_rule({"allows_ron_on_ankan_for_kokushi_musou": True})
    with pytest.raises(ValueError):
        MA.check_rule("mjsoul")
    MA.check_rule(None)
    MA.check_rule("tenhou")
    MA.check_rule({"sanchaho_is_draw": False})


def test_strict_raises_on_mask_disagreement_and_nonstrict_counts():
    class Flip(MortalAgent):
        def _encode(self, states, kan_flags):
            obs, mask = super()._encode(states, kan_flags)
            mask = mask.copy()
            mask[:, 45] = ~mask[:, 45]
            mask[:, 0] = ~mask[:, 0]
            return obs, mask

    for strict in (True, False):
        ag = Flip(skip_forced=False, strict=strict)
        env = X.VecEnv(1, [77])
        if strict:
            with pytest.raises(MortalParityError):
                play(env, ag)
        else:
            p = env.poll()
            ag.act(p)
            assert ag.stats["mask_disagree"] > 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_mixed_nonfinite_legal_q_rejected(bad):
    """One finite legal Q must not hide a NaN / +-inf on another legal action."""
    class Mixed(MortalAgent):
        def _forward(self, obs, mask):
            q = super()._forward(obs, mask)
            for r in range(len(q)):
                legal = np.flatnonzero(np.isfinite(q[r]))
                q[r, legal[-1]] = bad
            return q

    p = X.VecEnv(1, [78]).poll()
    assert bin(int(p["mask"][0])).count("1") >= 2
    ag = Mixed(skip_forced=False, strict=False)
    out = ag.act(p)
    assert ag.stats["nonfinite_q"] == 1 and ag.stats["no_intersection"] == 0
    assert p["mask"][0] >> int(out[0]) & 1
    with pytest.raises(MortalParityError, match="non-finite"):
        Mixed(skip_forced=False, strict=True).act(X.VecEnv(1, [78]).poll())


def test_disjoint_masks_counted_separately():
    class Disjoint(MortalAgent):
        def _encode(self, states, kan_flags):
            obs, mask = super()._encode(states, kan_flags)
            return obs, ~mask

    ag = Disjoint(skip_forced=False, strict=False)
    p = X.VecEnv(1, [79]).poll()
    out = ag.act(p)
    assert ag.stats["no_intersection"] == 1 and ag.stats["nonfinite_q"] == 0
    assert p["mask"][0] >> int(out[0]) & 1


def test_strict_checks_forced_decisions_with_default_shortcut():
    ag = MortalAgent(strict=True)                       # skip_forced=True (default)
    assert ag.skip_forced
    p = X.VecEnv(1, [80]).poll()
    bad = dict(p)
    bad["mask"] = np.array([1 << 45], np.uint64)          # engine claims a lone pass; libriichi says discards
    with pytest.raises(MortalParityError, match="forced"):
        ag.act(bad)
    # a genuinely forced decision passes the check and is skipped
    ag2 = MortalAgent(strict=True)
    st = _ankan_state(False)
    ag2._states[(0, 0)] = st
    assert st.legal_mask(False) & (1 << 42)
    only = st.legal_mask(True)
    assert ag2._forced_ok(0, 0, True, only) is True
    with pytest.raises(MortalParityError):
        ag2._forced_ok(0, 0, True, only | (1 << 5))


def test_strict_flags_lib_actable_not_asked():
    ag = MortalAgent(strict=True)
    p = X.VecEnv(1, [81]).poll()
    silent = dict(p)
    silent["n_decisions"] = 0
    with pytest.raises(MortalParityError, match="did not ask"):
        ag.act(silent)
    assert ag.stats["lib_actable_not_asked"] == 1


def test_arena_rule_hook_rejects_unsupported_rule_before_play():
    from roboichi.arena.agents import Agent
    from roboichi.arena.core import run_arena

    seen = []

    class Probe(Agent):
        name = "probe"

        def check_rule(self, rule):
            seen.append(rule)

        def act(self, batch):  # never reached for the rejected rule
            raise AssertionError("play started")

    with pytest.raises(ValueError, match="kokushi"):
        run_arena(MortalAgent(strict=True), "random", "0:1", rule={"allows_ron_on_ankan_for_kokushi_musou": True})
    with pytest.raises(ValueError, match="kokushi"):
        run_arena(MortalAgent(strict=True), "random", "0:1", rule="mjsoul")
    with pytest.raises(ValueError):
        run_arena(Probe(), MortalAgent(strict=True), "0:1", rule={"allows_ron_on_ankan_for_kokushi_musou": True})
    assert seen == [{"allows_ron_on_ankan_for_kokushi_musou": True}] or seen == []


def test_guard_requires_binding_method(monkeypatch):
    import types
    fake = types.SimpleNamespace()
    monkeypatch.setattr(MA, "PS_CLS", fake)
    with pytest.raises(RuntimeError, match="rule_based_agari"):
        MortalAgent(agari_guard=True)


# --------------------------------------------------------------------------------------- encoder parity
def _ankan_state(two_options=True):
    st = PS(0)
    st.update(ev(type="start_game", names=["a", "b", "c", "d"]))
    hand = ["1m"] * 4 + (["2p"] * 4 if two_options else ["2p", "2p", "3p", "4p"]) + ["3s", "3s", "P", "F", "C"]
    st.update(ev(type="start_kyoku", bakaze="E", dora_marker="9s", kyoku=1, honba=0, kyotaku=0, oya=0,
                 scores=[25000] * 4, tehais=[hand, ["?"] * 13, ["?"] * 13, ["?"] * 13]))
    st.update(ev(type="tsumo", actor=0, pai="9s"))
    return st


def test_batch_encoder_elementwise_equals_scalar_and_requires_batch_api():
    assert hasattr(riichi.state, "encode_obs_batch"), "libriichi build lacks encode_obs_batch (see README)"
    multi = _ankan_state(True)
    assert len(multi.ankan_candidates()) == 2
    single = _ankan_state(False)
    plain = PS(1)
    plain.update(ev(type="start_game", names=["a", "b", "c", "d"]))
    plain.update(ev(type="start_kyoku", bakaze="E", dora_marker="9s", kyoku=1, honba=0, kyotaku=0, oya=0,
                    scores=[25000] * 4, tehais=[["?"] * 13, [t for t in ["1m", "2m", "3m", "4m", "5mr", "6m", "7m",
                    "8m", "9m", "1p", "2p", "3p", "4p"]], ["?"] * 13, ["?"] * 13]))
    plain.update(ev(type="tsumo", actor=0, pai="?"))
    plain.update(ev(type="dahai", actor=0, pai="3p", tsumogiri=True))
    states = [multi, multi, single, _lastplace_state([14500, 30500, 20500, 34500]), plain, multi]
    flags = [True, False, True, False, False, False]
    obs, mask = riichi.state.encode_obs_batch(states, 4, flags)
    assert obs.shape == (6, riichi.consts.obs_shape(4)[0], 34) and mask.shape == (6, 46)
    for j, (st, f) in enumerate(zip(states, flags)):
        o, m = st.encode_obs(4, f)
        assert np.array_equal(o, obs[j]) and np.array_equal(m, mask[j])
    assert [i for i in range(46) if mask[0][i]] == [0, 10]            # multi-option kan-select: 1m, 2p
    assert [i for i in range(46) if mask[2][i]] == [0]
    assert mask[1][42]

    # exact traces through the agent: the encoder spy fails if the batch API is not what ran
    seen = {"n": 0}

    class Spy(MortalAgent):
        def _encode(self, states, kan_flags):
            seen["n"] += 1
            o1, m1 = riichi.state.encode_obs_batch(states, self.version, kan_flags)
            for st, k, o, m in zip(states, kan_flags, o1, m1):
                o0, m0 = st.encode_obs(self.version, k)
                assert np.array_equal(o0, o) and np.array_equal(m0, m)
            return o1, m1

    ag = Spy(skip_forced=False, strict=True)
    res = play(X.VecEnv(8, list(range(900, 908))), ag)
    assert len(res["ranks"]) == 8 and seen["n"] > 100


# ------------------------------------------------------------------------------------ native replay parity
def _native_engine(agent):
    mod = MA._load_model_module(MA.DEFAULT_WEIGHTS_DIR / "model.py")
    return mod.MortalEngine(agent.brain, agent.dqn, is_oracle=False, version=4, device=agent.device,
                            enable_amp=False, enable_quick_eval=False, enable_rule_based_agari_guard=True,
                            name="native")


_DEAKA = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}
_TI = {n: i for i, n in enumerate(TILES)}


def _tile_type(name):
    return _TI[_DEAKA.get(name, name)]


def _native_seq(r):
    """libriichi Bot reaction (json) -> list of our decision answers (kan: [42, ("K", tile type)])."""
    j = json.loads(r)
    t = j["type"]
    if t == "dahai":
        return [_TI[j["pai"]]]
    if t == "chi":
        pai = _tile_type(j["pai"])
        c = sorted(_tile_type(x) for x in j["consumed"])
        return [38 if pai < c[0] else 40 if pai > c[-1] else 39]
    if t == "daiminkan" or t == "kakan":
        return [42, ("K", _tile_type(j["pai"]))]
    if t == "ankan":
        return [42, ("K", _tile_type(j["consumed"][0]))]
    return [{"reach": 37, "pon": 41, "hora": 43, "ryukyoku": 44, "none": 45}[t]]


def _native_actions(eng, seat, lines):
    bot = riichi.mjai.Bot(eng, seat)
    out = []
    for l in lines:
        r = bot.react(l if isinstance(l, str) else json.dumps(l))
        if r is not None:
            out += _native_seq(r)
    return out


def _coverage(lines):
    c = dict(reach=0, reach_accepted=0, red_call=0, kan=0)
    for l in lines:
        e = json.loads(l) if isinstance(l, str) else l
        c["reach"] += e["type"] == "reach"
        c["reach_accepted"] += e["type"] == "reach_accepted"
        c["kan"] += e["type"] in ("daiminkan", "ankan", "kakan")
        c["red_call"] += e["type"] in ("chi", "pon") and any(x in _DEAKA for x in e["consumed"])
    return c


def test_native_mjai_bot_replay_parity_selfplay():
    """Every decision of 4 Mortal seats (incl. the chosen kan TILE) equals the reaction of libriichi's own mjai Bot
    (same weights, agari guard on) replaying the recorded omniscient log.  Plays batches of games until reach, red-five
    calls and kan-selects were all covered."""
    ag = MortalAgent(skip_forced=False, strict=True, agari_guard=True)
    eng = _native_engine(ag)
    total = dict(reach=0, reach_accepted=0, red_call=0, kan=0)
    n_games = 0
    for batch_no in range(4):
        seeds = list(range(600 + 8 * batch_no, 608 + 8 * batch_no))
        env = X.VecEnv(len(seeds), seeds, record_logs=True)
        rec = {}

        def on(p, a):
            for i in range(p["n_decisions"]):
                key = (int(p["game_idx"][i]), int(p["seat"][i]))
                rec.setdefault(key, []).append(("K", int(a[i])) if p["kan_select"][i] else int(a[i]))

        play(env, ag, on_poll=on)
        for gid, seed, blob in env.pop_finished_logs():
            lines = gzip.decompress(blob).decode().strip().split(chr(10))
            for k, v in _coverage(lines).items():
                total[k] += v
            slot = seeds.index(seed)
            n_games += 1
            for s in range(4):
                assert _native_actions(eng, s, lines) == rec[(slot, s)], (seed, s)
        if total["reach"] and total["reach_accepted"] and total["red_call"] and total["kan"]:
            break
    print("replay coverage over", n_games, "games:", total)
    assert total["reach"] > 0 and total["reach_accepted"] > 0, total
    assert total["red_call"] > 0, total
    assert total["kan"] > 0, total
    assert ag.stats["kan_select"] > 0 and ag.stats["mask_disagree"] == 0


def test_scripted_kans_kan_select_inputs_equal_native():
    """Deterministic fixture: pon, daiminkan (F) and kakan (8p).  The script overrides Mortal's own answers, so the
    Bot-replay comparison does not apply; instead every decision row, including both kan-select rows (multi-stage
    kan chronology), is checked against a fresh native PlayerState inside drive_chained (obs + mask equal), and the
    kan-select answers are the two tiles."""
    env = chained_kakan_env()
    ag = MortalAgent(skip_forced=False, strict=True, agari_guard=True)
    log = {}
    drive_chained(env, ag, "pass", legacy=False, log=log)
    assert _coverage(env.current_log(0))["kan"] == 2
    kan_rows = [x for seat in log.values() for x in seat if isinstance(x, tuple)]
    assert sorted(x[1] for x in kan_rows) == sorted([T1, T2]), kan_rows
    assert ag.stats["kan_select"] >= 2 and ag.stats["mask_disagree"] == 0


# ------------------------------------------------------------------------------------------------ arena
def test_arena_fewer_slots_than_jobs_lifecycle():
    from roboichi.arena.core import run_arena
    ag = MortalAgent(skip_forced=False, strict=True)
    res = run_arena(ag, "random", "0:3", mode="1v3", slots=4)   # 12 games through 4 recycled slots
    st = ag.stats
    assert st["new_games"] == 12, st["new_games"]               # one fresh PlayerState per game, slots recycled
    assert st["mask_disagree"] == st["lib_cannot_act"] == 0 and st["encoded"] > 500
    assert not ag._pending or len(ag._pending) <= 4
    assert len({k[0] for k in ag._states}) <= 4                  # states keyed by recycled slot
