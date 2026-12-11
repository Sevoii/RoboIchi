# SPDX-License-Identifier: Apache-2.0
"""Duplicate match runner, ModelAgent and the bootstrap statistics (CPU, tiny model)."""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("riichienv_ext")
torch = pytest.importorskip("torch")

from roboichi.arena import (PollRandomAgent, default_env_factory, make_seating, match_stats, play_match,  # noqa: E402
                            format_markdown, required_walls, stable_dan)
from roboichi.arena.stats import json_safe
from roboichi.arena.model_agent import ModelAgent, model_config_from_json  # noqa: E402
from roboichi.arena.stats import group_features  # noqa: E402
from roboichi.model.config import preset  # noqa: E402
from roboichi.model.model import MahjongModel  # noqa: E402
from roboichi.train import ckpt as ckptio  # noqa: E402


@pytest.fixture(scope="module")
def export_dir(tmp_path_factory):
    torch.manual_seed(0)
    cfg = {"model": {"preset": "tiny", "n_prelude": 1, "n_core": 1, "n_coda": 1, "n_loops": 2},
           "moe": {"balance": "loss"}, "data": {"max_len": 2048}}
    mcfg = model_config_from_json(cfg)
    model = MahjongModel(mcfg)
    d = tmp_path_factory.mktemp("exp") / "best_1"
    ckptio.export_model(d, model.state_dict(), 1, cfg)
    return d


def env_factory():
    return default_env_factory(threads=2)


# ---------------------------------------------------------------------------------------------------- seating
def test_seating_1v3_and_2v2_cover_every_seat():
    s = make_seating("1v3", ["a", "b"])
    assert len(s) == 4 and sorted(r.index("a") for r in s) == [0, 1, 2, 3]
    assert all(r.count("a") == 1 and r.count("b") == 3 for r in s)
    s = make_seating("2v2", ["a", "b"])
    assert len(s) == 2 and all(r.count("a") == 2 for r in s)
    for seat in range(4):
        assert {r[seat] for r in s} == {"a", "b"}
    with pytest.raises(ValueError):
        make_seating("1v3", ["a", "b", "c"])


class OmniRandom(PollRandomAgent):
    needs_omniscient = True


def test_walls_shared_across_rotations_and_seats_rotate():
    """Every wall is played once per seating, all games of a wall start with the same deal, other walls differ."""
    first = {}  # game_id -> haipai of the first kyoku (all four hands)

    def spy(p, actions):
        off = p["om_ky_offsets"]
        for slot in np.flatnonzero(np.diff(off) > 0):
            g = int(p["game_id"][slot])
            if g >= 0 and g not in first:
                first[g] = p["om_ky_tehais"][off[slot]].copy()

    res = play_match(env_factory(), {"a": OmniRandom(1, name="a"), "b": PollRandomAgent(2)}, "1v3", n_walls=3, seed=40,
                     slots=12, on_poll=spy)
    assert res.ranks.shape == (3, 4, 4) and list(res.seeds) == [40, 41, 42]
    assert len(first) == 12
    for w in range(3):
        for r in range(1, 4):
            assert np.array_equal(first[4 * w], first[4 * w + r])
    assert not np.array_equal(first[0], first[4]) and not np.array_equal(first[4], first[8])
    # the challenger sits at seat r in rotation r, i.e. at every seat once per wall
    assert {tuple(x) for x in np.argwhere(res.seating == 0)} == {(r, r) for r in range(4)}
    assert (np.sort(res.ranks, -1) == np.arange(1, 5)).all()  # every game ranks 1..4


# ---------------------------------------------------------------------------------------------- exactly-once answers
class Wrapped(PollRandomAgent):
    def __init__(self, mode, **kw):
        super().__init__(**kw)
        self.mode = mode

    def act(self, poll):
        out = super().act(poll)
        if self.mode == "drop" and (out >= 0).any():
            out[np.flatnonzero(out >= 0)[0]] = -1
        if self.mode == "all":  # answers foreign rows as well
            self.controlled = None
            out = super().act(poll)
        return out


def test_every_row_answered_exactly_once_and_violations_raise():
    calls = {"rows": 0}

    def count(p, actions):
        calls["rows"] += len(actions)
        assert (actions >= 0).all()

    res = play_match(env_factory(), {"a": PollRandomAgent(1), "b": PollRandomAgent(2)}, "2v2", n_walls=2, seed=0,
                     on_poll=count)
    assert calls["rows"] == res.n_decisions > 0
    assert sum(res.agent_decisions.values()) == res.n_decisions
    with pytest.raises(RuntimeError, match="unanswered"):
        play_match(env_factory(), {"a": Wrapped("drop", seed=1), "b": PollRandomAgent(2)}, "2v2", 1)
    with pytest.raises(RuntimeError, match="foreign"):
        play_match(env_factory(), {"a": Wrapped("all", seed=1), "b": PollRandomAgent(2)}, "2v2", 1)


# --------------------------------------------------------------------------------------------------- ModelAgent
class Legal(ModelAgent):
    """Records that every answer is inside the engine mask (and kan-select rows inside bits 0-33)."""

    def act(self, poll):
        out = super().act(poll)
        sel = out >= 0
        m = poll["mask"][sel]
        assert (((m >> out[sel].astype(np.uint64)) & np.uint64(1)) == 1).all()
        ks = poll["kan_select"][sel]
        assert (out[sel][ks] < 34).all()
        self.n_checked = getattr(self, "n_checked", 0) + int(sel.sum())
        return out


@pytest.mark.parametrize("greedy", [True, False])
def test_model_agent_legal_actions_vs_random(export_dir, greedy):
    ours = Legal(export_dir, device="cpu", greedy=greedy, temperature=None if greedy else 1.0, amp=None, batch_size=8,
                 skip_forced=False)
    res = play_match(env_factory(), {"ours": ours, "random": PollRandomAgent(3)}, "1v3", n_walls=2, seed=7)
    assert res.n_games == 8 and ours.n_checked > 0
    assert ours.stats["model_rows"] == ours.stats["decisions"] == ours.n_checked
    assert ours.stats["kan_select"] >= 0
    st = res.stats(n_boot=50)
    assert set(st["agents"]) == {"ours", "random"}


def test_model_agent_greedy_deterministic_and_batch_invariant(export_dir):
    def run(batch_size):
        ours = ModelAgent(export_dir, device="cpu", amp=None, batch_size=batch_size)
        return play_match(env_factory(), {"ours": ours, "random": PollRandomAgent(3)}, "2v2", n_walls=1, seed=11)

    r1, r2 = run(64), run(2)
    assert np.array_equal(r1.scores, r2.scores) and r1.n_decisions == r2.n_decisions


def test_model_agent_vs_model_agent_and_config(export_dir):
    a = ModelAgent(export_dir, device="cpu", amp=None, name="a")
    b = ModelAgent(export_dir, device="cpu", amp=None, greedy=False, seed=1, name="b")
    assert a.mcfg.d_model == preset("tiny").d_model and a.max_len == 2048
    res = play_match(env_factory(), {"a": a, "b": b}, "2v2", n_walls=1, seed=5)
    assert res.n_games == 2


def test_model_agent_needs_commit(export_dir):
    import riichienv_ext as X
    env = X.VecEnv(2, np.arange(2, dtype=np.uint64))
    ag = ModelAgent(export_dir, device="cpu", amp=None)
    p = env.poll(omniscient=True)
    a = ag.act(p)
    env.step(a)
    with pytest.raises(RuntimeError, match="commit"):
        ag.act(env.poll(omniscient=True))
    with pytest.raises(ValueError, match="omniscient"):
        ModelAgent(export_dir, device="cpu", amp=None).act(X.VecEnv(1, [1]).poll())


# -------------------------------------------------------------------------------------------------------- stats
def test_group_features_and_bootstrap_ci_synthetic():
    rng = np.random.default_rng(0)
    G = 400
    # agent 0 is clearly better: sits in a [G, 4, 4] match with 1v3 seating
    seating = np.array([[0 if s == r else 1 for s in range(4)] for r in range(4)])
    ranks = np.zeros((G, 4, 4), np.int8)
    scores = np.zeros((G, 4, 4), np.int32)
    for g in range(G):
        for r in range(4):
            order = rng.permutation(4)  # random ranking, then promote agent 0 with prob .4 to first
            if rng.random() < 0.4:
                order = np.concatenate([[r], order[order != r]])
            ranks[g, r, order] = np.arange(1, 5)
            scores[g, r] = np.array([40000, 30000, 20000, 10000])[ranks[g, r] - 1]
    st = match_stats(ranks, scores, seating, ["us", "them"], n_boot=500, seed=1)
    us, them = st["agents"]["us"], st["agents"]["them"]
    assert us["instances"] == G * 4 and them["instances"] == G * 12
    assert abs(sum(us["rank_dist"]) - 1) < 1e-12
    assert us["avg_rank"]["mean"] == pytest.approx(ranks[:, np.arange(4), np.arange(4)].mean())
    for k in ("avg_rank", "avg_pts", "rank1", "rank4"):
        assert us[k]["ci_low"] <= us[k]["mean"] <= us[k]["ci_high"]
    d = st["diff"]["us - them"]
    assert d["avg_rank"]["mean"] < 0 and d["avg_rank"]["ci_high"] < 0  # significantly better
    assert d["avg_pts"]["ci_low"] > 0
    # CI width ~ 1.96 sd / sqrt(G) of the per-wall values
    F = group_features(ranks, scores, seating, 0)
    half = 1.96 * F[:, 0].std(ddof=1) / np.sqrt(G)
    assert (us["avg_rank"]["ci_high"] - us["avg_rank"]["ci_low"]) / 2 == pytest.approx(half, rel=0.2)


def test_bootstrap_coverage_is_nominal_on_null_data():
    rng = np.random.default_rng(3)
    seating = np.array([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]])
    hit, trials, G = 0, 60, 120
    for t in range(trials):
        ranks = np.stack([[rng.permutation(4) + 1 for _ in range(4)] for _ in range(G)]).astype(np.int8)
        scores = np.zeros_like(ranks, dtype=np.int32) + 25000
        d = match_stats(ranks, scores, seating, ["x", "y"], n_boot=300, seed=t)["diff"]["x - y"]["avg_rank"]
        hit += d["ci_low"] <= 0 <= d["ci_high"]
    assert hit / trials > 0.85  # nominal 95%; loose for 60 trials


def test_stable_dan_and_required_walls():
    # uniform distribution: (90 + 45) = 135 per 4th-place share 1 -> dan 7 exactly
    assert float(stable_dan(0.25, 0.25, 0.25)) == pytest.approx(7.0)
    assert stable_dan(0.3, 0.3, 0.1) > stable_dan(0.25, 0.25, 0.25) > stable_dan(0.2, 0.2, 0.35)
    assert required_walls(1.0, 0.1) == 385
    # Tenhou table: 4th-place penalty 135/150/165/180 for 7/8/9/10 dan (slope 15)
    for dan, pen in ((7, 135), (8, 150), (9, 165), (10, 180)):
        assert float(stable_dan(0.2, 0.2, (90 * 0.2 + 45 * 0.2) / pen)) == pytest.approx(dan)
    assert np.isinf(stable_dan(0.5, 0.5, 0.0)) and np.isnan(stable_dan(0.0, 0.0, 0.0))


def _syn(G, rng, p4_zero=False):
    seating = np.array([[0 if s == r else 1 for s in range(4)] for r in range(4)])
    ranks = np.stack([[rng.permutation(4) + 1 for _ in range(4)] for _ in range(G)]).astype(np.int8)
    if p4_zero:  # agent 0 never 4th (swap with the 3rd)
        for g in range(G):
            for r in range(4):
                if ranks[g, r, r] == 4:
                    j = int(np.flatnonzero(ranks[g, r] == 3)[0])
                    ranks[g, r, r], ranks[g, r, j] = 3, 4
    return seating, ranks, np.full(ranks.shape, 25000, np.int32)


def test_single_wall_has_no_intervals_or_significance():
    seating, ranks, scores = _syn(1, np.random.default_rng(0))
    st = match_stats(ranks, scores, seating, ["x", "y"], n_boot=50)
    for d in (st["agents"]["x"]["avg_rank"], st["agents"]["x"]["stable_dan"], st["diff"]["x - y"]["avg_pts"]):
        assert np.isnan(d["ci_low"]) and np.isnan(d["ci_high"]) and np.isnan(d["se"])
    md = format_markdown(st)
    assert "n/a" in md and " *" not in md.replace("(* = CI excludes 0)", "")


def test_stable_dan_interval_keeps_zero_fourth_draws_and_json_is_strict():
    seating, ranks, scores = _syn(40, np.random.default_rng(1), p4_zero=True)
    st = match_stats(ranks, scores, seating, ["x", "y"], n_boot=200)
    sd = st["agents"]["x"]["stable_dan"]
    assert np.isinf(sd["mean"]) and np.isinf(sd["ci_high"]) and sd["unbounded_high"]  # not silently finite
    txt = json.dumps(json_safe(st), allow_nan=False)  # strict JSON, no NaN/Infinity
    assert json.loads(txt)["agents"]["x"]["stable_dan"]["ci_high"] is None
    assert "unbounded" in format_markdown(json_safe(st))


# ------------------------------------------------------------------------------------------ checkpoint config
CFG = {"model": {"preset": "tiny", "n_prelude": 1, "n_core": 1, "n_coda": 1, "n_loops": 2},
       "moe": {"balance": "loss"}, "data": {"max_len": 2048}}


def test_training_checkpoint_uses_its_own_saved_config(tmp_path):
    torch.manual_seed(1)
    old = json.loads(json.dumps(CFG))
    old["model"]["moe_route_scale"] = 1.5
    model = MahjongModel(model_config_from_json(old))
    run = tmp_path / "run"
    run.mkdir()
    ckptio.save_checkpoint(run / "ckpt_00000010", model.state_dict(), {"config": old, "opt": {"x": torch.zeros(3)}}, 10, old)
    new = json.loads(json.dumps(CFG))
    new["model"]["moe_route_scale"] = 3.0  # the run config changed after the checkpoint was written
    (run / "config.json").write_text(json.dumps(new))
    ag = ModelAgent(run / "ckpt_00000010", device="cpu", amp=None)
    assert ag.mcfg.moe_route_scale == 1.5
    assert ag.mcfg == model_config_from_json(old)
    assert ckptio.read_saved_config(run / "ckpt_00000010") == old


def test_run_dir_resolves_best_once_for_weights_and_config(tmp_path):
    torch.manual_seed(2)
    run = tmp_path / "run"
    run.mkdir()
    a = json.loads(json.dumps(CFG)); a["model"]["moe_route_scale"] = 2.0
    b = json.loads(json.dumps(CFG)); b["model"]["moe_route_scale"] = 4.0
    ma, mb = MahjongModel(model_config_from_json(a)), MahjongModel(model_config_from_json(b))
    ckptio.publish_best(run, ma.state_dict(), 1, a)
    (run / "config.json").write_text(json.dumps(b))  # run config differs from the best export
    ag = ModelAgent(run, device="cpu", amp=None)
    assert ag.mcfg.moe_route_scale == 2.0
    k = next(iter(ma.state_dict()))
    assert torch.equal(ag.model.state_dict()[k].cpu(), ma.state_dict()[k])


# ------------------------------------------------------------------------------------------ answer validation
class Bad(PollRandomAgent):
    def __init__(self, kind, **kw):
        super().__init__(**kw)
        self.kind = kind

    def act(self, poll):
        out = super().act(poll)
        sel = out >= 0
        if not sel.any():
            return out
        if self.kind == "float":
            return out.astype(np.float64) + 0.9 * sel  # 1.9 would narrow to a legal 1
        if self.kind == "bool":
            return sel
        if self.kind == "wrap":
            o = out.astype(np.int64)
            o[sel] += 65536
            return o
        if self.kind == "neg":
            o = out.copy()
            o[sel] = -2
            return o
        return out


@pytest.mark.parametrize("kind,msg", [("float", "dtype"), ("bool", "dtype"), ("wrap", "0..63"), ("neg", "0..63")])
def test_malformed_answers_rejected(kind, msg):
    with pytest.raises(RuntimeError, match=msg):
        play_match(env_factory(), {"a": Bad(kind, seed=1), "b": PollRandomAgent(2)}, "2v2", 1)


def test_on_poll_gets_a_read_only_copy():
    seen = []

    def cb(p, actions):
        seen.append(len(actions))
        with pytest.raises(ValueError):
            actions[:] = 0  # read-only
        if len(actions):
            assert not actions.flags.writeable

    res = play_match(env_factory(), {"a": PollRandomAgent(1), "b": PollRandomAgent(2)}, "2v2", 1, on_poll=cb)
    assert sum(seen) == res.n_decisions


# ------------------------------------------------------------------------------------------------ kan-select
def _layout(hands, first_draw):
    used = [False] * 136

    def alloc(t):
        for i in range(t * 4, t * 4 + 4):
            if not used[i]:
                used[i] = True
                return i
        raise AssertionError(t)

    haipai = [[alloc(t) for t in h] for h in hands]
    first = alloc(first_draw)
    rest = [i for i in range(136) if not used[i]]
    return {"haipai": haipai, "live": [first] + rest[:69], "rinshan": rest[69:73], "dora_ind": rest[73:78],
            "ura_ind": rest[78:83]}


KIND_ACT_KAN, KIND_ACT_KAN_SELECT = 16, 17


def test_two_stage_kan_select_fixture(dense_export):
    import riichienv_ext as X
    hands = [[24] * 4 + [25] * 4 + [0, 0, 8, 9, 17],
             [0, 0, 3, 4, 10, 13, 16, 19, 22, 27, 28, 29, 30],
             [1, 2, 5, 6, 7, 11, 12, 14, 15, 20, 21, 31, 32],
             [33, 33, 26, 26, 23, 23, 30, 31, 32, 3, 4, 5, 6]]
    env = X.VecEnv(1, [], threads=1)
    env.start_game_from_round(0, _layout(hands, 18), [25000] * 4, 0, 0, 0, 0, seed=5)
    ag = ModelAgent(dense_export, device="cpu", amp=None)
    cached = ModelAgent(dense_export, device="cpu", amp=None, kv_cache=True)
    ag.controlled = np.array([[True, False, False, False]])
    cached.controlled = ag.controlled
    cap = []
    orig = ag._fwd

    def spy(batch, **kw):
        o = orig(batch, **kw)
        cap.append((batch, o))
        return o

    ag._fwd = spy
    live = lambda: ag.feed.live  # noqa: E731

    def step(p, actions):
        actions = np.asarray(actions, np.int16)
        ag.commit(actions)
        cached.commit(actions)
        env.step(actions)

    def compare(p):
        expected = ag.act(p)
        np.testing.assert_array_equal(cached.act(p), expected)
        return expected

    # stage 1: the ordinary kan action (42) is available; commit it
    p = env.poll(omniscient=True)
    out = compare(p)
    assert list(p["seat"]) == [0] and p["mask"][0] >> 42 & 1 and not p["kan_select"][0] and out[0] >= 0
    step(p, [42])
    # stage 2: kan-select row, two kannable tiles, tentative ACT_KAN is the last token
    p = env.poll(omniscient=True)
    n_before = len(cap)
    out = compare(p)
    assert list(p["kan_select"]) == [True] and int(p["mask"][0]) == (1 << 24 | 1 << 25)
    assert len(cap) == n_before + 1, "the kan-select row must go through the model"
    batch, o = cap[-1]
    pos = int(batch["dec_pos"][0])
    assert bool(batch["dec_kan_select"][0]) and int(batch["kind"][0, pos]) == KIND_ACT_KAN
    assert pos == int(batch["attention_mask"][0].sum()) - 1 == len(live().tokens(0, 0)["kind"]) - 1
    logits = o["kan_select"][0].float()
    assert int(out[0]) == int(logits.argmax()) and int(out[0]) in (24, 25) and torch.isinf(logits[:24]).all()
    assert cached._kv_cache[(0, 0)][1][0][0].shape[2] == pos
    tile = int(out[0])
    step(p, out)
    # next poll: the answered tile is part of the observed stream; the seat discards, an opponent (pon) answers
    p = env.poll(omniscient=True)
    compare(p)
    tok = live().tokens(0, 0)
    ks = np.flatnonzero(tok["kind"] == KIND_ACT_KAN_SELECT)
    assert len(ks) == 1 and int(tok["tile"][ks[0]]) == tile and tok["kind"][ks[0] - 1] == KIND_ACT_KAN
    assert list(p["seat"]) == [0]
    low = int(p["mask"][0]) & -int(p["mask"][0])
    step(p, [low.bit_length() - 1])
    p = env.poll(omniscient=True)
    out = compare(p)
    assert list(p["seat"]) == [1] and list(out) == [-1]  # opponent-owned row, not answered by the agent
    step(p, [45])  # merged array holds an action of another agent
    p = env.poll(omniscient=True)
    compare(p)
    assert len(live().tokens(0, 0)["kind"]) > pos


def test_truncated_prefix_position_shift(export_dir):
    ag = ModelAgent(export_dir, device="cpu", amp=None, max_len=200)
    shifts = []
    orig = ag._fwd

    def spy(batch, **kw):
        for i in range(len(batch["dec_pos"])):
            assert int(batch["dec_pos"][i]) == int(batch["attention_mask"][i].sum()) - 1  # decision = last token
        shifts.extend(batch["pos_shift"].tolist())
        return orig(batch, **kw)

    ag._fwd = spy
    play_match(env_factory(), {"ours": ag, "random": PollRandomAgent(3)}, "2v2", 1, seed=3)
    assert max(shifts) > 0


def test_sampling_stays_on_cpu(export_dir):
    ag = ModelAgent(export_dir, device="cpu", amp=None, greedy=False, seed=4)
    logits = torch.tensor([[0.0, -float("inf"), 1.0] + [-float("inf")] * 43] * 5)
    pick = ag._pick(logits)
    assert pick.device.type == "cpu" and set(pick.tolist()) <= {0, 2}


def test_logit_bias_space_export_loads_in_arena(tmp_path):
    cfg = {"model": {"preset": "tiny", "n_prelude": 1, "n_core": 1, "n_coda": 1, "n_loops": 2, "moe_gate": "sigmoid_norm",
                     "moe_top_k": 2, "moe_bias_space": "logit"}, "moe": {"balance": "bias"}, "data": {"max_len": 2048}}
    model = MahjongModel(model_config_from_json(cfg))
    for f in model.modules():
        if hasattr(f, "route_bias"):
            f.route_bias.copy_(torch.linspace(-1.0, 1.0, f.n))
    ckptio.export_model(tmp_path / "best_1", model.state_dict(), 1, cfg)
    ag = ModelAgent(tmp_path / "best_1", device="cpu", amp=None)
    assert ag.mcfg.moe_bias_space == "logit"
    fa = [f for f in ag.model.modules() if hasattr(f, "route_bias")]
    assert fa and all(f.bias_space == "logit" and f.route_bias.abs().sum() > 0 for f in fa)
    old = json.loads(json.dumps(cfg)); del old["model"]["moe_bias_space"]  # artifacts from before the option
    assert model_config_from_json(old).moe_bias_space == "score"


@pytest.fixture
def dense_export(tmp_path):
    cfg = {"model": {"preset": "tiny", "n_prelude": 1, "n_core": 1, "n_coda": 1, "n_loops": 2, "core_ffn": "dense"},
           "data": {"max_len": 2048}}
    model = MahjongModel(model_config_from_json(cfg))
    ckptio.export_model(tmp_path / "best_1", model.state_dict(), 1, cfg)
    return tmp_path / "best_1"


def test_dense_core_export_loads_in_arena(dense_export):
    ag = ModelAgent(dense_export, device="cpu", amp=None)
    cfg = ag.raw_config
    assert ag.mcfg.core_ffn == "dense" and not ag.mcfg.moe
    assert not any(hasattr(f, "route_bias") for f in ag.model.modules())
    old = json.loads(json.dumps(cfg)); del old["model"]["core_ffn"]  # artifacts from before the option
    assert model_config_from_json(old).core_ffn == "moe"


def test_cached_logits_match_after_window_shift_and_slot_reuse(dense_export):
    plain = ModelAgent(dense_export, device="cpu", amp=None, max_len=200)
    cached = ModelAgent(dense_export, device="cpu", amp=None, max_len=200, kv_cache=True)
    original_act = cached.act
    plain_pick = plain._pick
    expected = []
    shifts = []

    def record(logits):
        expected.extend(logits)
        return plain_pick(logits)

    def check(logits):
        torch.testing.assert_close(logits, torch.stack(expected), rtol=1e-4, atol=2e-5)
        return plain_pick(logits)

    plain._pick, cached._pick = record, check

    def act(poll):
        expected.clear()
        plain.controlled = cached.controlled
        reference = plain.act(poll)
        actual = original_act(poll)
        np.testing.assert_array_equal(actual, reference)
        shifts.extend(shift for shift, _ in cached._kv_cache.values())
        return actual

    cached.act = act
    original_commit = cached.commit

    def commit(actions):
        plain.commit(actions)
        original_commit(actions)

    cached.commit = commit
    play_match(env_factory(), {"ours": cached, "random": PollRandomAgent(3)}, "2v2", 1, seed=3, slots=1)
    assert max(shifts) > 0
