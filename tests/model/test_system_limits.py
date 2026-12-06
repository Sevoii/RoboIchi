# SPDX-License-Identifier: Apache-2.0
import os

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from roboichi.train import pretrain as P


def test_system_keys_parse_and_apply(monkeypatch):
    calls = []
    monkeypatch.setattr(P, "_set_low_priority", lambda: calls.append("prio"))
    cfg = P.load_config(None, ["system.torch_threads=3"])
    assert cfg["system"] == {"low_priority": True, "torch_threads": 3}
    old = torch.get_num_threads()
    try:
        fn = P.apply_system_limits(cfg["system"])
        assert torch.get_num_threads() == 3 and calls == ["prio"]
        assert fn.keywords["low_priority"] is True
        cfg = P.load_config(None, ["system.low_priority=false"])
        calls.clear()
        fn = P.apply_system_limits(cfg["system"])
        assert calls == [] and fn.keywords["low_priority"] is False
    finally:
        torch.set_num_threads(old)


def test_config_files_use_four_workers():
    for n in ("proxy", "base"):
        assert P.load_config(f"configs/{n}.toml")["data"]["num_workers"] == 4


class _Probe(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, i):
        return torch.tensor([P._get_priority_class(), torch.get_num_threads()])


@pytest.mark.skipif(os.name != "nt", reason="Windows priority classes")
def test_workers_run_below_normal_with_one_thread():
    from functools import partial
    dl = DataLoader(_Probe(), batch_size=None, num_workers=1,
                    worker_init_fn=partial(P.worker_init, low_priority=True))
    for prio, threads in dl:
        assert int(prio) == 0x4000 and int(threads) == 1
