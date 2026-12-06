# SPDX-License-Identifier: Apache-2.0
"""Model configuration and named presets."""

from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    n_prelude: int = 2          # unique dense blocks before the looped core
    n_core: int = 2             # MoE blocks, applied n_loops times with shared weights
    n_coda: int = 2             # unique dense blocks after the core
    n_loops: int = 3
    n_experts: int = 8
    ffn_hidden: int = 0         # dense SwiGLU hidden size; 0 -> ~8/3 * d_model rounded to 64
    dropout: float = 0.0
    rope_base: float = 10000.0
    numeric_dim: int = 28       # riichienv_ext.NUM_FEATURES
    n_actions: int = 46
    n_tiles: int = 34           # kan-select head width
    # Q head (HL-Gauss distributional); no targets in pretraining
    q_bins: int = 51
    q_range: tuple = (-2.0, 2.0)
    # classification sizes of the aux heads
    n_shanten_classes: int = 10  # shanten -1..8 (clamped), shifted by +1
    n_outcome_classes: int = 10
    grad_checkpoint: bool = False
    moe_balance: str = "loss"   # "loss": Switch balance loss; "bias": aux-loss-free per-expert selection bias
    omniscient: bool = False    # model consumes `hands4` (critic-side input); player view ignores it

    def __post_init__(self):
        if self.moe_balance not in ("loss", "bias"):
            raise ValueError(f"moe_balance must be 'loss' or 'bias', got {self.moe_balance!r}")
        self.q_range = tuple(self.q_range)
        if self.ffn_hidden == 0:
            self.ffn_hidden = max(64, round(8 * self.d_model / 3 / 64) * 64)
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("d_model % n_heads and n_heads % n_kv_heads must be 0")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dim must be even for RoPE")

    @property
    def expert_hidden(self):
        """Shared expert and every routed expert use half the dense width: active = shared + 1 routed."""
        return self.ffn_hidden // 2

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "tiny": dict(d_model=128, n_heads=4, n_kv_heads=2, n_loops=2, n_experts=4),
    "proxy": dict(d_model=256, n_heads=8, n_kv_heads=4, n_loops=3, n_experts=8),
    "base": dict(d_model=768, n_heads=12, n_kv_heads=4, n_loops=3, n_experts=8),
}


def preset(name, **overrides):
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return ModelConfig(**{**PRESETS[name], **overrides})
