# SPDX-License-Identifier: Apache-2.0
"""One-off converter: legacy pickle checkpoint (.pt) -> safetensors checkpoint directory.

    python scripts/convert_ckpt.py old.pt out_dir [--export-only]

Uses ``torch.load(weights_only=False)``, i.e. unpickling: only run it on files you trust (your own training runs).
The output dir must not exist (e.g. <run_dir>/ckpt_00001234 to resume from it). It is a normal checkpoint (resumable); with --export-only just model.safetensors + config.json.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roboichi.train import ckpt as ckptio  # noqa: E402


def convert(src, out, export_only=False):
    if Path(out).exists():
        raise FileExistsError(f"{out} already exists; give a new, nonexistent output directory")
    old = torch.load(src, map_location="cpu", weights_only=False)  # trusted local file only
    model = old.pop("model")
    old["opt"] = old.pop("opts")
    if export_only:
        ckptio.export_model(out, model, old["step"], old["config"])
    else:
        ckptio.save_checkpoint(out, model, old, old["step"], old["config"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--export-only", action="store_true")
    a = ap.parse_args(argv)
    convert(a.src, a.out, a.export_only)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
