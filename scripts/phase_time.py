# SPDX-License-Identifier: Apache-2.0
"""Per-phase wall time (forward pieces / loss / backward / optimizer) on one cached micro-batch."""
import sys, time, json
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from bench_speed import get_batches
from roboichi.train.pretrain import Trainer, load_config, to_device
from roboichi.model.loss import pretrain_loss
from roboichi.model.backbone import rope_tables

preset, tpb = sys.argv[1], int(sys.argv[2])
cfg = load_config(None, [f"model.preset={json.dumps(preset)}", f"data.tokens_per_batch={tpb}"])
tr = Trainer(cfg, Path("C:/Users/a/PycharmProjects/RoboIchi/runs/bench_tmp"), train_factory=lambda e: iter([]))
m = tr.model; m.train()
b = to_device(get_batches(tpb, 24 if preset == "proxy" else 40, cfg)[0], tr.device)
def T(f, n=5):
    for _ in range(2): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1000
bb = m.backbone
with tr._autocast():
    x = m.embed(b)
    r = {}
    r["embed fwd"] = T(lambda: m.embed(b))
    def pre():
        cos, sin = rope_tables(x.shape[1], bb.cfg.d_model // bb.cfg.n_heads, bb.cfg.rope_base, x.device)
        h = x
        for blk in bb.prelude: h = blk(h, cos[None, None], sin[None, None])
        return h
    r["prelude fwd"] = T(pre)
    r["backbone fwd (all)"] = T(lambda: bb(x, b["attention_mask"]))
    r["full model fwd"] = T(lambda: m(b))
    out = m(b)
    r["loss fwd"] = T(lambda: pretrain_loss(out, b, tr.lcfg, m.heads.hl))
def fb():
    with tr._autocast():
        out = m(b); l, _, _ = pretrain_loss(out, b, tr.lcfg, m.heads.hl)
    l.backward()
r["fwd+loss+bwd"] = T(fb, 3)
tr.model.zero_grad()
fb()
def st():
    for o in tr.opts.values(): o.step()
r["optimizer step"] = T(st, 3)
for k, v in r.items(): print(f"{k:24s} {v:8.1f} ms")
print("tokens", int(b["attention_mask"].sum()), "padded", b["attention_mask"].numel())
