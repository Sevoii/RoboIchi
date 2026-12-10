# SPDX-License-Identifier: Apache-2.0
"""Round-format model: cat embedding, heads, loss normalisation, metrics, trainer (CPU)."""
import copy
from itertools import islice

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from riichienv_ext import KINDS
from roboichi.data.pretrain import PretrainDataset, collate_pretrain, make_loader
from roboichi.model import MahjongModel, preset
from roboichi.model import actions as A
from roboichi.model.embed import CAT_GROUPS
from roboichi.model.loss import LossConfig, add_denoms, denominators, pretrain_loss, round_rates
from roboichi.model.model import expand_bits
from roboichi.train.pretrain import Trainer, load_config

K = KINDS
TINY = dict(core_ffn="dense", format="round")


@pytest.fixture(scope="module")
def batches(sample_index):
    ds = PretrainDataset(sample_index, "train", seat="all", format="round", max_len=128, block_games=2, seed=1)
    return list(islice(iter(make_loader(ds, tokens_per_batch=2048, pad_to_multiple=16, bucket_size=64,
                                        pin_memory=False)), 6))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MahjongModel(preset("tiny", **TINY)).eval()


def test_game_model_is_unchanged():
    m = MahjongModel(preset("tiny", core_ffn="dense"))
    keys = set(m.state_dict())
    assert "embed.cat_table.weight" not in keys and "heads.policy.0.weight" in keys and "heads.q.0.weight" in keys
    assert not any(k.startswith(("heads.turn_action", "heads.discard", "heads.response", "heads.call_red")) for k in keys)
    assert m.cfg.format == "game"
    r = MahjongModel(preset("tiny", **TINY))
    rk = set(r.state_dict())
    assert "embed.cat_table.weight" in rk and "heads.policy.0.weight" not in rk
    assert {"heads.turn_action.0.weight", "heads.discard.0.weight", "heads.response.0.weight",
            "heads.discard_copy.0.weight", "heads.call_red.0.weight", "heads.kan_select.0.weight",
            "heads.q.turn_action.0.weight", "heads.q.call_red.0.weight", "heads.aux_tenpai.weight"} <= rk
    with pytest.raises(ValueError, match="format"):
        preset("tiny", format="x")


def test_cat_embedding_uses_per_slot_tables(model, batches):
    b = {k: v.clone() for k, v in batches[0].items()}
    emb = model.embed
    base = emb(b)
    # SEAT slot 3 (rank) changes only SEAT tokens, and not when the slot is unused (255)
    seat = b["kind"] == K["SEAT"]
    assert seat.any()
    changed = {k: v.clone() for k, v in b.items()}
    changed["cat"][..., 3] = torch.where(seat, (b["cat"][..., 3] + 1) % 4, b["cat"][..., 3])
    diff = (emb(changed) - base).abs().sum(-1)
    assert (diff[seat] > 0).all() and (diff[~seat] == 0).all()
    # the same value in the same slot number means something else for ROUND_START (slot 3 = dealer leads)
    rs = b["kind"] == K["ROUND_START"]
    c2 = {k: v.clone() for k, v in b.items()}
    c2["cat"][..., 3] = torch.where(rs, 1 - b["cat"][..., 3].clamp(max=1), b["cat"][..., 3])
    assert ((emb(c2) - base).abs().sum(-1)[rs] > 0).all()
    # unused slots (255) contribute nothing: wiping the cat of a gameplay token changes nothing
    c3 = {k: v.clone() for k, v in b.items()}
    c3["cat"][~(seat | rs | (b["kind"] == K["RIICHI_ACCEPTED"]))] = 255
    assert torch.equal(emb(c3), base)
    # table layout: one row group per (kind group, slot)
    assert emb.cat_table.num_embeddings == sum(sum(v) for v in CAT_GROUPS.values())
    # a ROUND_START slot value outside its table (here 200) is ignored like 255
    c4 = {k: v.clone() for k, v in b.items()}
    c4["cat"][..., 7] = torch.where(rs, 200, b["cat"][..., 7])  # slot 7 does not exist for ROUND_START
    assert torch.equal(emb(c4), base)


def test_forward_heads_and_masks(model, batches):
    b = batches[0]
    out = model(b, with_q=True)
    n = len(b["dec_pos"])
    assert out["turn_action"].shape == (n, 5) and out["discard"].shape == (n, 34) and out["response"].shape == (n, 7)
    assert out["discard_copy"].shape == (n, 4) and out["call_red"].shape == (n, 4) and out["kan_select"].shape == (n, 34)
    assert out["q_logits"]["discard_copy"].shape == (n, 8, model.cfg.q_bins) and out["q_logits"]["turn_action"].shape[1] == 5
    for head, mask, width in (("turn_action", "dec_turn_m", 5), ("discard", "dec_disc_m", 34), ("response", "dec_resp_m", 7)):
        legal = expand_bits(b[mask], width)
        rows = legal.any(-1)
        assert torch.isinf(out[head][rows][~legal[rows]]).all()                    # illegal options are -inf
        assert torch.isfinite(out[head][rows][legal[rows]]).all()
        assert torch.isfinite(out[head][~rows]).all()                              # head does not apply: untouched
    ks = b["dec_kan_select"]
    assert torch.isfinite(out["kan_select"][~ks]).all()
    assert "next" in out and out["next"]["kind"].shape == b["kind"].shape + (24,)
    assert "next" not in model(b, next_token=False)


def _manual_head(out, b, head, i):
    """Independent recomputation of one head's weighted mean NLL."""
    w = b["dec_hw"][:, i]
    tgt = {"turn_action": b["dec_turn_t"], "discard": b["dec_disc_t"], "response": b["dec_resp_t"]}.get(head)
    if head == "kan_select":
        tgt = torch.where(b["dec_kan_select"], b["dec_target"], -1)
    tot = den = 0.0
    for r in range(len(w)):
        if w[r] > 0:
            assert tgt[r] >= 0
            lp = torch.log_softmax(out[head][r].float(), -1)[int(tgt[r])]
            tot += float(w[r]) * -float(lp)
            den += float(w[r])
    return tot / max(den, 1e-6)


def test_loss_is_a_weighted_mean_over_each_heads_own_decisions(model, batches):
    cfg = LossConfig(w_next_kind=0, w_next_actor=0, w_next_tile=0)
    b = batches[0]
    out = model(b, next_token=False)
    total, terms, _ = pretrain_loss(out, b, cfg, model.heads.hl)
    for i, head in enumerate(("turn_action", "discard", "response", "kan_select")):
        assert abs(float(terms[head]) - _manual_head(out, b, head, i)) < 1e-4, head
    # copy heads: summed BCE over the applicable bits, weighted mean over decisions
    hw = b["dec_hw"][:, 4]
    a, lab = expand_bits(b["dec_copy_a"], 4), expand_bits(b["dec_copy_t"], 4)
    want = (F.binary_cross_entropy_with_logits(out["discard_copy"], lab.float(), reduction="none") * a).sum(-1)
    assert abs(float(terms["discard_copy"]) - float((want * hw).sum() / hw.sum())) < 1e-5
    ci = b["dec_call_i"].long()
    has = ci >= 0
    if has.any():
        lg = out["call_red"][has].gather(1, ci[has][:, None])[:, 0]
        want = F.binary_cross_entropy_with_logits(lg, b["dec_call_t"][has].float(), reduction="none")
        w = b["dec_hw"][has, 5]
        assert abs(float(terms["call_red"]) - float((want * w).sum() / w.sum())) < 1e-5
    # total = sum of weighted head means + aux terms
    heads = sum(getattr(cfg, f"w_{h}") * float(terms[h]) for h in A.HEADS)
    aux = sum(getattr(cfg, f"w_{k}") * float(terms[k]) for k in ("tenpai", "waits", "shanten", "outcome") if k in terms)
    assert abs(float(total) - (heads + aux)) < 1e-4 and abs(float(terms["policy"]) - heads) < 1e-4
    assert all(f"acc_{h}" in terms and 0 <= float(terms[f"acc_{h}"]) <= 1 for h in A.HEADS)


def test_joint_nll_is_the_sum_of_factored_log_likelihoods(model, batches):
    b = batches[1]
    out = model(b, next_token=False)
    _, terms, _ = pretrain_loss(out, b, LossConfig(), model.heads.hl)
    wf = b["dec_weight"].float()
    lp = lambda head, tgt, r: float(torch.log_softmax(out[head][r].float(), -1)[int(tgt)])  # noqa: E731
    tot = tot_full = 0.0
    for r in range(len(wf)):
        if wf[r] <= 0:
            continue
        nll = 0.0
        if b["dec_turn_t"][r] >= 0:
            nll -= lp("turn_action", b["dec_turn_t"][r], r)
        if b["dec_disc_t"][r] >= 0:
            nll -= lp("discard", b["dec_disc_t"][r], r)
        if b["dec_resp_t"][r] >= 0:
            nll -= lp("response", b["dec_resp_t"][r], r)
        if b["dec_kan_select"][r]:
            nll -= lp("kan_select", b["dec_target"][r], r)
        extra = 0.0
        for k in range(4):
            if (int(b["dec_copy_a"][r]) >> k) & 1:
                y = (int(b["dec_copy_t"][r]) >> k) & 1
                p = float(torch.sigmoid(out["discard_copy"][r, k]))
                if k < 3:
                    nll -= np.log(p if y else 1 - p)
                else:
                    extra -= np.log(p if y else 1 - p)
        if b["dec_call_i"][r] >= 0:
            p = float(torch.sigmoid(out["call_red"][r, int(b["dec_call_i"][r])]))
            extra -= np.log(p if b["dec_call_t"][r] else 1 - p)
        tot += float(wf[r]) * nll
        tot_full += float(wf[r]) * (nll + extra)
    den = float(wf.clamp(min=0).sum())
    assert abs(float(terms["joint_nll"]) - tot / den) < 2e-4
    assert abs(float(terms["joint_nll_full"]) - tot_full / den) < 2e-4
    assert float(terms["joint_nll_full"]) >= float(terms["joint_nll"])


def test_accumulation_window_equals_one_combined_batch(batches):
    torch.manual_seed(1)
    m = MahjongModel(preset("tiny", **TINY)).eval()
    cfg = LossConfig(w_next_kind=0.1, w_next_actor=0.04, w_next_tile=0.04, w_tenpai=0.1, w_waits=0.1)
    pair = batches[:2]
    denoms = {}
    for b in pair:
        denoms = add_denoms(denoms, denominators(b))
    parts = {}
    for b in pair:
        _, terms, _ = pretrain_loss(m(b), b, cfg, m.heads.hl, denoms)
        for k, v in terms.items():
            parts[k] = parts.get(k, 0.0) + float(v)
    # combined batch: concatenate the micro-batches' samples (re-padded)
    ds_samples = []
    for b in pair:
        for i in range(b["kind"].shape[0]):
            n = int(b["attention_mask"][i].sum())
            sel = b["dec_batch"] == i
            s = {k: b[k][i, :n].numpy() for k in ("kind", "actor", "target", "tile", "tile2", "sub", "round_idx", "turn", "flags",
                                                  "meld", "numeric", "hand", "reveal", "cat")}
            for k in b:
                if k.startswith(("dec_", "aux_")) and k not in ("dec_batch",):
                    v = b[k][sel].numpy()
                    s[k] = v.view(np.uint64) if k == "dec_mask" else v
            ds_samples.append(s)
    one = collate_pretrain(ds_samples, 16)
    _, terms, _ = pretrain_loss(m(one), one, cfg, m.heads.hl)
    for k in ("turn_action", "discard", "response", "discard_copy", "joint_nll", "tenpai", "next_kind", "acc_discard"):
        assert abs(parts[k] - float(terms[k])) < 2e-4 * max(1.0, abs(parts[k])), (k, parts[k], float(terms[k]))


def test_next_token_weight_zero_disables_it_cleanly(batches):
    torch.manual_seed(2)
    m = MahjongModel(preset("tiny", **TINY)).train()
    b = batches[0]
    zero = LossConfig(w_next_kind=0, w_next_actor=0, w_next_tile=0)
    out = m(b, next_token=False)
    total, terms, _ = pretrain_loss(out, b, zero, m.heads.hl)
    assert not any(k.startswith("next_") for k in terms)
    total.backward()
    assert all(p.grad is None for n, p in m.named_parameters() if n.startswith("heads.next_"))
    out2 = m(b, next_token=True)  # computing it anyway does not change a zero-weight loss
    total2, terms2, _ = pretrain_loss(out2, b, zero, m.heads.hl)
    assert torch.allclose(total, total2) and "next_kind" not in terms2
    on, t_on, _ = pretrain_loss(out2, b, LossConfig(), m.heads.hl)
    assert "next_kind" in t_on and float(on) > float(total2)


def test_head_norm_decisions_divides_every_head_by_all_decisions(model, batches):
    """head_norm="decisions": each head's weighted sum is divided by the batch's total decision weight, so the policy
    term is sum_h w_h * head_mean_h * (head weight / all decisions); per-head metrics stay per-head means."""
    b = batches[0]
    out = model(b, next_token=False)
    base = dict(w_next_kind=0, w_next_actor=0, w_next_tile=0)
    _, th, _ = pretrain_loss(out, b, LossConfig(**base), model.heads.hl)
    total, td, _ = pretrain_loss(out, b, LossConfig(head_norm="decisions", **base), model.heads.hl)
    d = denominators(b)
    want = sum(getattr(LossConfig(), f"w_{h}") * float(th[h]) * d[h] / d["joint"] for h in A.HEADS)
    assert abs(float(td["policy"]) - want) < 1e-4
    assert float(td["policy"]) < float(th["policy"])
    for h in A.HEADS:
        assert float(td[h]) == float(th[h]) and float(td[f"acc_{h}"]) == float(th[f"acc_{h}"])
    with pytest.raises(ValueError, match="head_norm"):
        pretrain_loss(out, b, LossConfig(head_norm="nope", **base), model.heads.hl)


def test_label_smoothing_and_q_guard(model, batches):
    b = batches[0]
    out = model(b, next_token=False)
    base, terms, _ = pretrain_loss(out, b, LossConfig(), model.heads.hl)
    sm, tsm, _ = pretrain_loss(out, b, LossConfig(label_smoothing=0.1), model.heads.hl)
    assert float(sm) != float(base) and "discard_smooth" in tsm and float(tsm["discard"]) == float(terms["discard"])
    with pytest.raises(NotImplementedError):
        pretrain_loss(out, b, LossConfig(w_q=0.1), model.heads.hl)


def test_rates_and_forced_decisions(model, batches):
    b = batches[0]
    out = model(b, next_token=False)
    r = round_rates(out, b)
    assert r["riichi_n"] >= r["riichi_human"] and r["call_n"] >= r["call_human"] and r["pass_n"] >= r["pass_human"]
    # forced rows (weight 0) contribute nothing, even with an impossible label
    b2 = dict(b)
    b2["dec_disc_t"] = torch.where(b["dec_hw"][:, 1] == 0, 7, b["dec_disc_t"]).to(torch.int8)
    _, t1, _ = pretrain_loss(out, b, LossConfig(), model.heads.hl)
    _, t2, _ = pretrain_loss(out, b2, LossConfig(), model.heads.hl)
    assert float(t1["discard"]) == float(t2["discard"])


# ------------------------------------------------------------------------------------------------- trainer
def _cfg(sample_index, tmp_path, *extra):
    cfg = load_config("configs/round_proxy.toml", [
        'model.preset="tiny"', 'model.core_ffn="dense"', 'moe.balance="loss"', 'train.device="cpu"', 'train.amp="none"',
        "train.compile=false", "data.num_workers=0", "data.tokens_per_batch=2048", "data.bucket_size=64",
        "data.block_games=2", "train.tokens_per_step=2048", "optim.warmup_steps=2", "train.max_steps=6", "train.keep_last=2",
        "train.eval_every=3", "train.ckpt_every=3", "train.log_every=1", "data.eval_batches=3", "train.ema_decay=0.0",
        f'data.index_path="{sample_index}"', f'runs_dir="{tmp_path}"', *extra])
    return cfg


@pytest.fixture(autouse=True)
def _file_system_sharing():
    old = torch.multiprocessing.get_sharing_strategy()
    torch.multiprocessing.set_sharing_strategy("file_system")
    yield
    torch.multiprocessing.set_sharing_strategy(old)


def test_trainer_requires_matching_formats(sample_index, tmp_path):
    cfg = _cfg(sample_index, tmp_path, 'data.format="game"')
    with pytest.raises(ValueError, match="must match"):
        Trainer(cfg, tmp_path / "x", val_batches=[])


def test_cpu_smoke_train_save_resume_eval(sample_index, tmp_path, capsys):
    cfg = _cfg(sample_index, tmp_path)
    a = Trainer(copy.deepcopy(cfg), tmp_path / "a")
    a.model.train()
    recs = [a.train_step() for _ in range(3)]
    assert all(np.isfinite(r["loss/total"]) and np.isfinite(r["loss/joint_nll"]) for r in recs)
    assert recs[0]["data/rounds_kept"] > 0 and "data/rounds_too_long" in recs[0]
    ev = a.evaluate_all()
    for key in ("val/joint_nll", "val/joint_nll_full", "val/policy_nll", "val/discard_nll", "val/turn_action_acc",
                "val/response_acc", "val/riichi_rate_pred", "val/riichi_rate_human", "val/call_rate_pred",
                "val/pass_rate_human", "val/n_decisions", "val/tenpai"):
        assert key in ev, key
    assert np.isfinite(ev["val/joint_nll"]) and ev["val/joint_nll"] == ev["val/policy_nll"]
    assert 0 <= ev["val/discard_acc"] <= 1 and ev["val/n_decisions"] > 0
    assert 0 <= ev["val/pass_rate_human"] <= 1
    ck = a.save()
    ref = [a.train_step()["loss/total"] for _ in range(3)]
    # resume: the batch stream and the weights continue bit-identically
    b = Trainer(copy.deepcopy(cfg), tmp_path / "b")
    b.load(ck)
    assert b._skip > 0 or b.epoch > 0
    assert [b.train_step()["loss/total"] for _ in range(3)] == ref
    # the format is part of the stream identity
    bad = copy.deepcopy(cfg)
    bad["data"]["block_games"] = 3
    with pytest.raises(ValueError, match="block_games"):
        Trainer(bad, tmp_path / "c").load(ck)
    # a checkpoint config without the new data keys is read as game format / old defaults
    legacy = {"data": {k: v for k, v in cfg["data"].items() if k not in ("format", "block_games", "dragon_rot")}, "train": cfg["train"]}
    game = load_config(None, ['model.preset="tiny"', 'train.device="cpu"', "data.num_workers=0"])
    t = object.__new__(Trainer)
    t.cfg, t.train_factory, t.round = game, lambda e: iter([]), False
    t.check_stream_config({"data": {k: v for k, v in game["data"].items() if k not in ("format", "block_games", "dragon_rot")},
                           "train": game["train"]})
    t.round, t.cfg = True, cfg
    with pytest.raises(ValueError, match="format"):
        t.check_stream_config(legacy)


def test_cpu_smoke_with_workers_resumes_from_cursors(sample_index, tmp_path, capsys):
    cfg = _cfg(sample_index, tmp_path, "data.num_workers=2", "train.max_steps=8")
    a = Trainer(copy.deepcopy(cfg), tmp_path / "a", val_batches=[])
    for _ in range(3):
        a.train_step()
    ck = a.save()
    ref = [a.train_step()["loss/total"] for _ in range(3)]
    b = Trainer(copy.deepcopy(cfg), tmp_path / "b", val_batches=[])
    b.load(ck)
    assert [b.train_step()["loss/total"] for _ in range(3)] == ref
    assert "loader cursors" in capsys.readouterr().out


def test_best_checkpoint_uses_joint_nll(sample_index, tmp_path):
    cfg = _cfg(sample_index, tmp_path, "train.max_steps=3", "train.eval_every=3")
    t = Trainer(cfg, tmp_path / "r")
    t.run()
    import json
    lines = [json.loads(x) for x in (t.run_dir / "metrics.jsonl").read_text().splitlines()]
    ev = [x for x in lines if "val/joint_nll" in x][-1]
    assert t.best_val == ev["val/joint_nll"] and t.best_step == 3
    from roboichi.train import ckpt
    assert set(ckpt.load_model_weights(t.run_dir)) == set(t.model.state_dict())
    assert json.loads((ckpt.resolve_best(t.run_dir) / "config.json").read_text())["model"]["format"] == "round"


def test_next_token_off_run(sample_index, tmp_path):
    cfg = _cfg(sample_index, tmp_path, "loss.w_next_kind=0", "loss.w_next_actor=0", "loss.w_next_tile=0")
    t = Trainer(cfg, tmp_path / "n", val_batches=[])
    assert not t._next_token()
    rec = t.train_step()
    assert "loss/next_kind" not in rec and np.isfinite(rec["loss/total"])


def test_warm_start_copies_only_the_trunk(sample_index, tmp_path):
    from safetensors.torch import save_file
    torch.manual_seed(5)
    game = MahjongModel(preset("tiny", core_ffn="dense"))
    for p in game.parameters():  # distinguishable from any fresh init
        p.data.add_(1.0)
    src = tmp_path / "src"
    src.mkdir()
    save_file({k: v.contiguous() for k, v in game.state_dict().items()}, str(src / "model.safetensors"))
    cfg = _cfg(sample_index, tmp_path, f'train.init_from="{src / "model.safetensors"}"')
    t = Trainer(cfg, tmp_path / "w", val_batches=[])
    sd, old = t.model.state_dict(), game.state_dict()
    trunk = [k for k in sd if k.startswith(Trainer.TRUNK_PREFIXES)]
    assert trunk and all(torch.equal(sd[k], old[k]) for k in trunk)
    assert any(k.startswith("backbone.norm") for k in trunk) and any(k.startswith("backbone.core") for k in trunk)
    fresh = [k for k in sd if not k.startswith(Trainer.TRUNK_PREFIXES)]
    assert all(not torch.equal(sd[k], old[k]) for k in fresh if k in old and sd[k].numel() > 1000 and sd[k].shape == old[k].shape)
    assert not any(torch.equal(sd[k], old[k]) for k in ("embed.tile.weight", "heads.kan_select.0.weight"))
    t.train_step()  # trains
    bad = _cfg(sample_index, tmp_path, f'train.init_from="{src / "model.safetensors"}"', 'model.preset="proxy"')
    with pytest.raises((ValueError, RuntimeError)):
        Trainer(bad, tmp_path / "w2", val_batches=[])
