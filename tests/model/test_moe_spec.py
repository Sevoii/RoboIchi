# SPDX-License-Identifier: Apache-2.0
import copy
import math

import pytest
import torch

from roboichi.train.moe_spec import DEC_NAMES, joint_counts, mutual_info, primary_class, top_kinds
from roboichi.train.pretrain import Trainer, load_config


def _cfg(*extra):
    return load_config(None, ["model.preset=\"tiny\"", "train.device=\"cpu\"", "train.amp=\"none\"",
                              "data.tokens_per_batch=1024", "train.tokens_per_step=1024", "optim.warmup_steps=2",
                              "train.max_steps=50", "train.keep_last=2", *extra])


def _trainer(tmp_path, small_batches, *extra, name="t"):
    return Trainer(_cfg(*extra), tmp_path / name, train_factory=lambda e: iter(small_batches), val_batches=small_batches[:2])


def _where(t, p):
    return [(k, i) for k, o in t.opts.items() for i, g in enumerate(o.param_groups) if any(q is p for q in g["params"])]


def test_defaults_unchanged(tmp_path, small_batches):
    t = _trainer(tmp_path, small_batches)
    assert len(t.opts["muon"].param_groups) == 1 and len(t.opts["adamw"].param_groups) == 2
    for b in t.model.backbone.core:
        assert _where(t, b.ffn.router.weight) == [("muon", 0)]
    # explicit defaults give bit-identical training
    u = _trainer(tmp_path, small_batches, "moe.router_optimizer=\"muon\"", "moe.router_lr_mult=1.0", name="u")
    a, b = t.train_step(), u.train_step()
    assert a["loss/total"] == b["loss/total"]


@pytest.mark.parametrize("opt,mult,wd,exp_opt,exp_lr,exp_wd", [
    ("adamw", 1.0, None, "adamw", 1e-3, 0.01),
    ("adamw", 0.5, 0.0, "adamw", 0.5e-3, 0.0),
    ("muon", 2.0, 0.1, "muon", 2e-3, 0.1),
    ("muon", 1.0, 0.0, "muon", 1e-3, 0.0)])
def test_router_group(tmp_path, small_batches, opt, mult, wd, exp_opt, exp_lr, exp_wd):
    extra = [f"moe.router_optimizer=\"{opt}\"", f"moe.router_lr_mult={mult}"]
    if wd is not None:
        extra.append(f"moe.router_wd={wd}")
    t = _trainer(tmp_path, small_batches, *extra)
    for b in t.model.backbone.core:
        (k, i), = _where(t, b.ffn.router.weight)
        g = t.opts[k].param_groups[i]
        assert k == exp_opt and g["initial_lr"] == pytest.approx(exp_lr) and g["weight_decay"] == pytest.approx(exp_wd)
    other = "muon" if exp_opt == "adamw" else "adamw"
    assert all(len(_where(t, b.ffn.router.weight)) == 1 for b in t.model.backbone.core)
    t.train_step()
    for s in t.scheds.values():  # scheduler scales the group LR (warmup step 1 of 2)
        assert all(g["lr"] <= g["initial_lr"] for g in s.optimizer.param_groups)
    assert other in t.opts


def test_router_adamw_checkpoint_roundtrip(tmp_path, small_batches):
    extra = ["moe.router_optimizer=\"adamw\"", "moe.router_lr_mult=0.5", "moe.router_wd=0.0"]
    t = _trainer(tmp_path, small_batches, *extra)
    t.train_step()
    ck = t.save()
    u = Trainer(copy.deepcopy(t.cfg), tmp_path / "u", train_factory=lambda e: iter(small_batches), val_batches=[])
    u.load(ck)
    for a, b in zip(t.model.state_dict().values(), u.model.state_dict().values()):
        assert torch.equal(a, b)
    r = u.model.backbone.core[0].ffn.router.weight
    st = u.opts["adamw"].state[r]
    assert "exp_avg" in st and torch.equal(st["exp_avg"], t.opts["adamw"].state[t.model.backbone.core[0].ffn.router.weight]["exp_avg"])
    assert t.train_step()["loss/total"] == u.train_step()["loss/total"]


def test_mi_independent_and_deterministic():
    g = torch.Generator().manual_seed(0)
    n, E, K = 200000, 4, 6
    ids = torch.randint(0, E, (n,), generator=g)
    kind = torch.randint(0, K, (n,), generator=g)
    mi, h = mutual_info(joint_counts(ids, kind, torch.ones(n), E, K))
    assert float(mi) < 1e-3 and float(h) == pytest.approx(math.log(E), abs=1e-3)
    kind2 = ids % K  # kind determined by expert
    mi, h = mutual_info(joint_counts(ids, kind2, torch.ones(n), E, K))
    assert float(mi) == pytest.approx(float(h), rel=1e-6)
    kind3 = torch.arange(n) % K  # expert determined by kind (K=6 -> E=3 groups): MI = H(expert)
    ids3 = kind3 % 3
    mi, h = mutual_info(joint_counts(ids3, kind3, torch.ones(n), 3, K))
    assert float(mi) == pytest.approx(float(h), rel=1e-6) and float(h) == pytest.approx(math.log(3), abs=1e-4)
    # weights (valid mask) exclude tokens
    w = torch.zeros(n)
    c = joint_counts(ids, kind2, w, E, K)
    assert float(c.sum()) == 0


def test_top_kinds_lift():
    c = torch.tensor([[90., 10., 0.], [10., 90., 100.]])
    tk = top_kinds(c, 2)
    assert tk[0][0][0] == 0 and tk[1][0][0] == 2
    assert tk[0][0][1] == pytest.approx((90 / 100) / (100 / 300))


def test_primary_class_priority():
    bit = lambda *b: sum(1 << i for i in b)  # noqa: E731
    cls = torch.tensor([bit(0, 2), bit(2, 3), bit(3, 4), bit(4, 5), bit(5, 1), bit(1), 0, bit(6)])
    names = [DEC_NAMES[i] for i in primary_class(cls)]
    assert names == ["FORCED", "CALL", "RIICHI", "PUSH_FOLD", "NEAR_TENPAI", "ALL_LAST", "EASY", "EASY"]


def test_eval_reports_specialization(tmp_path, small_batches):
    t = _trainer(tmp_path, small_batches)
    ev = t.evaluate()
    for k in ("val/moe_mi_kind", "val/moe_mi_kind_norm", "val/moe_mi_dec", "val/moe_gate_mean", "val/moe_top_kinds"):
        assert k in ev and len(ev[k]) == 2
    assert all(0.25 <= g <= 1.0 for g in ev["val/moe_gate_mean"])  # top-1 prob >= 1/E
    assert all(0 <= m <= 1.0001 for m in ev["val/moe_mi_kind_norm"])
