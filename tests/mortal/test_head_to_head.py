# SPDX-License-Identifier: AGPL-3.0-or-later
"""head_to_head CLI: our (random-init, tiny) model vs random / Mortal. Mortal tests need libriichi (`riichi`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

pytest.importorskip("riichienv_ext")
torch = pytest.importorskip("torch")

from roboichi.model.model import MahjongModel  # noqa: E402
from roboichi.arena.model_agent import model_config_from_json  # noqa: E402
from roboichi.train import ckpt as ckptio  # noqa: E402


@pytest.fixture(scope="module")
def export_dir(tmp_path_factory):
    cfg = {"model": {"preset": "tiny", "n_prelude": 1, "n_core": 1, "n_coda": 1, "n_loops": 2},
           "moe": {"balance": "loss"}, "data": {"max_len": 2048}}
    d = tmp_path_factory.mktemp("h2h") / "best_1"
    ckptio.export_model(d, MahjongModel(model_config_from_json(cfg)).state_dict(), 1, cfg)
    return d


def _run(export_dir, tmp_path, opponent, fmt, games):
    from roboichi.agents.head_to_head import main
    out = tmp_path / "r.json"
    rep = main(["--ours", str(export_dir), "--opponent", opponent, "--games", str(games), "--format", fmt,
                "--device", "cpu", "--amp", "none", "--out", str(out), "--boot", "50", "--threads", "2"])
    assert json.loads(out.read_text())["n_games"] == rep["n_games"]
    assert out.with_suffix(".md").read_text().startswith("### ")
    return rep


def test_head_to_head_vs_random(export_dir, tmp_path):
    rep = _run(export_dir, tmp_path, "random", "2v2", 2)
    assert rep["n_games"] == 2 and set(rep["stats"]["agents"]) == {"ours", "random"}


def test_head_to_head_vs_other_checkpoint(export_dir, tmp_path):
    rep = _run(export_dir, tmp_path, f"ours:{export_dir}", "2v2", 2)
    assert set(rep["stats"]["agents"]) == {"ours", "ours2"}


def test_head_to_head_vs_mortal(export_dir, tmp_path):
    pytest.importorskip("riichi")
    rep = _run(export_dir, tmp_path, "mortal", "2v2", 2)
    assert set(rep["stats"]["agents"]) == {"ours", "mortal"}
    assert rep["n_decisions"] > 0
