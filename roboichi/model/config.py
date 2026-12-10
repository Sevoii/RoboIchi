# SPDX-License-Identifier: Apache-2.0
"""Model configuration and named presets."""

import math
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
    core_ffn: str = "moe"       # looped-core FFN: "moe" (shared + routed experts) | "dense" (plain full-width SwiGLU like the prelude/coda;
    #                             every moe_* / n_experts option is then unused)
    moe_balance: str = "loss"   # "loss": Switch balance loss; "bias": aux-loss-free per-expert selection bias
    moe_gate: str = "softmax"   # "softmax": prob of chosen expert(s); "sigmoid": s_i = sigmoid(logit_i);
    #                             "sigmoid_norm": sigmoid scores renormalised over the chosen top-k (needs moe_top_k >= 2)
    moe_top_k: int = 1          # routed experts per token
    moe_bias_space: str = "score"  # moe_balance="bias" with a sigmoid gate: add the selection bias to the sigmoid
    #                                "score" (original; the bias dominates saturated scores and herds tokens, see
    #                                docs/plans/tuning_results.md §10.1) or to the "logit" (same ranking as scaling the
    #                                odds; gates stay unbiased). Softmax gates always bias the logits.
    moe_route_scale: float = 1.0  # multiplies the summed routed output
    moe_expert_div: int = 1     # routed expert hidden = expert_hidden // moe_expert_div (shared expert unchanged)
    moe_impl: str = "auto"      # routed-expert compute: "auto" | "grouped" (torch._grouped_mm) | "padded" (bmm) | "looped" (reference)
    omniscient: bool = False    # model consumes `hands4` (critic-side input); player view ignores it
    format: str = "game"        # "game": whole-game sequences, flat 46-action policy | "round": one sequence per round,
    #                             `cat` embeddings and per-decision heads (docs/plans/round_format_plan.md); stored in checkpoints

    def __post_init__(self):
        if self.format not in ("game", "round"):
            raise ValueError(f"format must be 'game' or 'round', got {self.format!r}")
        if self.core_ffn not in ("moe", "dense"):
            raise ValueError(f"core_ffn must be 'moe' or 'dense', got {self.core_ffn!r}")
        if self.moe_balance not in ("loss", "bias"):
            raise ValueError(f"moe_balance must be 'loss' or 'bias', got {self.moe_balance!r}")
        if self.moe_bias_space not in ("score", "logit"):
            raise ValueError(f"moe_bias_space must be 'score' or 'logit', got {self.moe_bias_space!r}")
        if self.moe_impl not in ("auto", "grouped", "padded", "looped"):
            raise ValueError(f"moe_impl must be 'auto', 'grouped', 'padded' or 'looped', got {self.moe_impl!r}")
        self.q_range = tuple(self.q_range)
        if self.ffn_hidden == 0:
            self.ffn_hidden = max(64, round(8 * self.d_model / 3 / 64) * 64)
        if self.moe_gate not in ("softmax", "sigmoid", "sigmoid_norm"):
            raise ValueError(f"moe_gate must be 'softmax', 'sigmoid' or 'sigmoid_norm', got {self.moe_gate!r}")
        for name in ("moe_top_k", "moe_expert_div"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{name} must be an int, got {val!r}")
        if not 1 <= self.moe_top_k <= self.n_experts:
            raise ValueError(f"moe_top_k must be in [1, n_experts={self.n_experts}], got {self.moe_top_k}")
        if self.moe_gate == "sigmoid_norm" and self.moe_top_k < 2:
            raise ValueError("moe_gate='sigmoid_norm' requires moe_top_k >= 2: with k=1 the normalised gate is "
                             "identically 1, so the router would receive no gradient")
        if not (isinstance(self.moe_route_scale, (int, float)) and not isinstance(self.moe_route_scale, bool)
                and math.isfinite(self.moe_route_scale) and self.moe_route_scale > 0):
            raise ValueError(f"moe_route_scale must be > 0, got {self.moe_route_scale}")
        if self.moe_expert_div < 1:
            raise ValueError(f"moe_expert_div must be >= 1, got {self.moe_expert_div}")
        if self.routed_hidden < 1:
            raise ValueError(f"routed expert width expert_hidden // moe_expert_div = {self.routed_hidden} must be >= 1")
        if self.moe_expert_div > 1 and self.routed_hidden < 8:  # floor only for explicit narrowing; legacy widths stay valid
            raise ValueError(f"routed expert width expert_hidden // moe_expert_div = {self.routed_hidden} must be >= 8")
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("d_model % n_heads and n_heads % n_kv_heads must be 0")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dim must be even for RoPE")

    @property
    def moe(self):
        return self.core_ffn == "moe"

    @property
    def expert_hidden(self):
        """Shared expert and every routed expert use half the dense width: active = shared + 1 routed."""
        return self.ffn_hidden // 2

    @property
    def routed_hidden(self):
        """Routed expert width. The grouped-GEMM path needs it % 8 == 0 (otherwise the per-expert loop is used)."""
        return self.expert_hidden // self.moe_expert_div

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
