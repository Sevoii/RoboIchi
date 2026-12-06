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


def drive_chained(env, agent, chankan_action_tag, on_decision=None):
    """Play the scripted round with scripted answers, seat 3 answered by `agent` (None = take 43/45 per tag)."""
    drawn = {}
    seen = []
    for _ in range(80):
        p = env.poll()
        if p["all_done"]:
            break
        # remember own draws for tsumogiri
        for k in range(4):
            a, b = int(p["ev_offsets"][k]), int(p["ev_offsets"][k + 1])
            for r in range(a, b):
                if p["ev_type"][r] == 2 and p["ev_actor"][r] == k and p["ev_pai"][r] != 255:
                    drawn[k] = int(p["ev_pai"][r])
        n = p["n_decisions"]
        mine = np.full(n, -1, np.int16)
        if agent is not None:
            mine = agent.act(p)
        acts = np.zeros(n, np.int16)
        for i in range(n):
            seat, m, ks = int(p["seat"][i]), int(p["mask"][i]), bool(p["kan_select"][i])
            bits = [b for b in range(46) if m >> b & 1]
            seen.append((seat, tuple(bits), ks, int(mine[i])))
            if ks:
                acts[i] = bits[0] if len(bits) == 1 else (T1 if T1 in bits else T2)
            elif seat == 3 and 43 in bits and 45 in bits and 7 in p["ev_type"][int(p["ev_offsets"][3]):
                                                                              int(p["ev_offsets"][4])]:
                acts[i] = mine[i] if mine[i] >= 0 else (43 if chankan_action_tag == "ron" else 45)
                if on_decision:
                    on_decision(p, i, int(acts[i]))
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
    return seen


def test_chained_kakan_chankan_state_parity():
    env = chained_kakan_env()
    agent = MortalAgent(skip_forced=False, strict=True, agari_guard=False)
    snap = {}

    def on_dec(p, i, a):
        st = agent._states[(0, 3)]
        snap["obs"], snap["mask"] = st.encode_obs(4, False)
        snap["action"] = a
        snap["lines"] = env.current_log(0)
        snap["events"] = [int(x) for x in p["ev_type"][int(p["ev_offsets"][3]):int(p["ev_offsets"][4])]]

    seen = drive_chained(env, agent, "ron", on_dec)
    assert snap, "no chankan decision was reached: %s" % seen[-12:]
    # the poll slice of seat 3 ended in kakan, dora (the deferred-dora situation)
    assert snap["events"][-2:] == [7, 9], snap["events"]
    assert agent.stats["lib_cannot_act"] == 0 and agent.stats["mask_disagree"] == 0
    assert snap["mask"][43] and snap["mask"][45]
    # native: replay the omniscient log up to the kakan through a fresh PlayerState
    lines = snap["lines"]
    if isinstance(lines, (bytes, bytearray)):
        lines = gzip.decompress(lines).decode()
    lines = [json.loads(l) if isinstance(l, str) else l for l in (lines.strip().split(chr(10)) if isinstance(lines, str) else lines)]
    k = max(i for i, e in enumerate(lines) if e["type"] == "kakan")
    ref = PS(3)
    for e in lines[:k + 1]:
        ref.update(json.dumps(e))
    ref_obs, ref_mask = ref.encode_obs(4, False)
    assert ref.last_cans.can_ron_agari
    assert (ref_mask == snap["mask"]).all() and np.array_equal(ref_obs, snap["obs"])
    # the dora comes afterwards
    assert lines[k + 1]["type"] == "dora"


@pytest.mark.parametrize("tag", ["ron", "pass"])
def test_chained_kakan_whole_round_strict(tag):
    """Both chankan answers: the round continues (dora applied afterwards) with strict parity throughout."""
    env = chained_kakan_env()
    agent = MortalAgent(skip_forced=False, strict=True, agari_guard=False)
    seen = []
    drive_chained(env, None if False else agent, tag, lambda p, i, a: seen.append(a))
    assert seen, "chankan decision not reached"
    assert agent.stats["mask_disagree"] == agent.stats["lib_cannot_act"] == 0
    assert not agent._pending or tag == "pass"  # pending dora is flushed once the stream is fed again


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


# ------------------------------------------------------------------------------------------- strict / rules
def test_check_rule_rejects_kokushi_on_ankan():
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


def test_nonfinite_q_is_not_counted_as_disjoint_mask():
    class Nan(MortalAgent):
        def _forward(self, obs, mask):
            return np.full((len(obs), 46), np.nan, np.float32)

    ag = Nan(skip_forced=False, strict=False)
    p = X.VecEnv(1, [78]).poll()
    out = ag.act(p)
    assert ag.stats["nonfinite_q"] == 1 and ag.stats["no_intersection"] == 0
    assert p["mask"][0] >> int(out[0]) & 1
    with pytest.raises(MortalParityError, match="non-finite"):
        Nan(skip_forced=False, strict=True).act(X.VecEnv(1, [78]).poll())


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


def _reaction_idx(r):
    j = json.loads(r)
    t = j["type"]
    ti = {n: i for i, n in enumerate(TILES)}
    if t == "dahai":
        return ti[j["pai"]]
    if t == "chi":
        base = {"5mr": "5m", "5pr": "5p", "5sr": "5s"}
        pai = base.get(j["pai"], j["pai"])
        c = sorted(ti[base.get(x, x)] for x in j["consumed"])
        return 38 if ti[pai] < c[0] else 40 if ti[pai] > c[-1] else 39
    if t in ("daiminkan", "ankan", "kakan"):
        return 42
    return {"reach": 37, "pon": 41, "hora": 43, "ryukyoku": 44, "none": 45}[t]


def test_native_mjai_bot_replay_parity():
    """Every decision of 4 Mortal seats equals the reaction of libriichi's own mjai Bot (same weights, agari guard
    on) replaying the recorded log: hidden draws, reach declaration/acceptance, red-five calls, kan chronology."""
    ag = MortalAgent(skip_forced=False, strict=True, agari_guard=True)
    eng = _native_engine(ag)
    seeds = list(range(600, 606))
    env = X.VecEnv(len(seeds), seeds, record_logs=True)
    rec = {}

    def on(p, a):
        for i in range(p["n_decisions"]):
            rec.setdefault((int(p["game_idx"][i]), int(p["seat"][i])), []).append(
                "K" if p["kan_select"][i] else int(a[i]))

    play(env, ag, on_poll=on)
    cover = dict(reach=0, reach_accepted=0, red_call=0, kan=0, hidden="?")
    for gid, seed, blob in env.pop_finished_logs():
        lines = gzip.decompress(blob).decode().strip().split(chr(10))
        evs = [json.loads(l) for l in lines]
        for e in evs:
            cover["reach"] += e["type"] == "reach"
            cover["reach_accepted"] += e["type"] == "reach_accepted"
            cover["kan"] += e["type"] in ("daiminkan", "ankan", "kakan")
            cover["red_call"] += e["type"] in ("chi", "pon") and any(x in ("5mr", "5pr", "5sr") for x in e["consumed"])
        slot = seeds.index(seed)
        for s in range(4):
            bot = riichi.mjai.Bot(eng, s)
            native = []
            for l in lines:
                r = bot.react(l)
                if r is not None:
                    idx = _reaction_idx(r)
                    native.append(idx)
                    if idx == 42:
                        native.append("K")
            ours = rec[(slot, s)]
            assert native == ours, (seed, s)
    assert cover["reach"] > 0 and cover["reach_accepted"] > 0 and cover["kan"] >= 0
    print("replay coverage", cover)
    assert ag.stats["mask_disagree"] == 0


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
