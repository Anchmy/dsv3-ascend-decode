"""Model configuration and the weight table of one DeepSeek-style layer."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "models.json"


@dataclass(frozen=True)
class ModelConfig:
    name: str
    layers: int
    dense_layers: int
    d_model: int
    n_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    moe_intermediate: int
    n_routed_experts: int
    n_shared_experts: int
    topk: int
    n_dense_experts: int = 1
    vocab: int = 1024
    rope_theta: float = 10000.0
    logit_scale: float = 8.0

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def q_proj_in(self) -> int:
        return self.q_lora_rank or self.d_model

    @property
    def q_rank(self) -> int:
        return self.q_lora_rank if self.q_lora_rank else self.d_model

    @property
    def shared_intermediate(self) -> int:
        return self.moe_intermediate * self.n_shared_experts

    def as_dict(self) -> dict:
        return asdict(self)


def load_configs(path: str | Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_config(key: str = "surrogate", path: str | Path = CONFIG_PATH) -> ModelConfig:
    table = load_configs(path)
    raw = table.get(key)
    if raw is None:  # the file groups models as {"real": {...}, "surrogate": {...}}
        for group in table.values():
            if isinstance(group, dict) and key in group:
                raw = group[key]
                break
    if raw is None:
        raise KeyError(f"{key} not in {path}")
    raw = {k: v for k, v in raw.items() if k in ModelConfig.__dataclass_fields__}
    return ModelConfig(**raw)


def is_moe(cfg: ModelConfig, layer: int) -> bool:
    return layer >= cfg.dense_layers


def weight_shapes(cfg: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Every tensor of the surrogate, with its shape. Used for the byte model."""
    d, nh = cfg.d_model, cfg.n_heads
    shapes: dict[str, tuple[int, ...]] = {
        "embed": (cfg.vocab, d),
        "final_norm": (d,),
        "lm_head": (d, cfg.vocab),
    }
    for i in range(cfg.layers):
        p = f"L{i}."
        shapes[p + "attn_norm"] = (d,)
        shapes[p + "w_dq"] = (d, cfg.q_proj_in)
        if cfg.q_lora_rank:
            shapes[p + "q_norm"] = (cfg.q_lora_rank,)
        shapes[p + "w_uq"] = (cfg.q_rank, nh * cfg.qk_head_dim)
        shapes[p + "w_dkv"] = (d, cfg.kv_lora_rank + cfg.qk_rope_head_dim)
        shapes[p + "kv_norm"] = (cfg.kv_lora_rank,)
        shapes[p + "w_uk"] = (cfg.qk_nope_head_dim, cfg.kv_lora_rank, nh)
        shapes[p + "w_uv"] = (cfg.kv_lora_rank, cfg.v_head_dim, nh)
        shapes[p + "w_o"] = (nh * cfg.v_head_dim, d)
        shapes[p + "ffn_norm"] = (d,)
        if is_moe(cfg, i):
            inter = cfg.moe_intermediate
            shapes[p + "w_router"] = (d, cfg.n_routed_experts)
            shapes[p + "w_sgate"] = (d, cfg.shared_intermediate)
            shapes[p + "w_sup"] = (d, cfg.shared_intermediate)
            shapes[p + "w_sdown"] = (cfg.shared_intermediate, d)
            shapes[p + "exp_gate"] = (cfg.n_routed_experts, d, inter)
            shapes[p + "exp_up"] = (cfg.n_routed_experts, d, inter)
            shapes[p + "exp_down"] = (cfg.n_routed_experts, inter, d)
        else:
            inter = cfg.moe_intermediate * cfg.n_dense_experts
            shapes[p + "w_gate"] = (d, inter)
            shapes[p + "w_up"] = (d, inter)
            shapes[p + "w_down"] = (inter, d)
    return shapes


def init_weights(cfg: ModelConfig, seed: int = 0) -> dict[str, np.ndarray]:
    """Deterministic init with the fan-in scaling of the real checkpoints."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape in weight_shapes(cfg).items():
        if name.endswith("_norm"):
            out[name] = np.ones(shape, np.float32)
            continue
        fan_in = shape[0] if len(shape) < 3 else shape[1]
        std = 1.0 / np.sqrt(fan_in)
        out[name] = (rng.standard_normal(shape) * std).astype(np.float32)
    # A tied, deliberately sharper head so that argmax is a meaningful probe of
    # numerical error rather than a coin flip between near-equal logits.
    out["lm_head"] = out["lm_head"] * cfg.logit_scale
    return out


def param_count(cfg: ModelConfig) -> int:
    return int(sum(int(np.prod(s)) for s in weight_shapes(cfg).values()))


def active_param_count(cfg: ModelConfig) -> int:
    """Parameters a single token touches (MoE reads only the selected experts)."""
    d, nh = cfg.d_model, cfg.n_heads
    per_layer = (
        d
        + d * cfg.q_proj_in
        + (cfg.q_lora_rank if cfg.q_lora_rank else 0)
        + cfg.q_rank * nh * cfg.qk_head_dim
        + d * (cfg.kv_lora_rank + cfg.qk_rope_head_dim)
        + cfg.kv_lora_rank
        + nh * cfg.qk_nope_head_dim * cfg.kv_lora_rank
        + nh * cfg.kv_lora_rank * cfg.v_head_dim
        + nh * cfg.v_head_dim * d
        + d
    )
    moe_layer = d * cfg.n_routed_experts + cfg.topk * 3 * d * cfg.moe_intermediate + 3 * d * cfg.shared_intermediate
    dense_layer = 3 * d * cfg.moe_intermediate * cfg.n_dense_experts
    total = per_layer * cfg.layers
    total += moe_layer * (cfg.layers - cfg.dense_layers)
    total += dense_layer * cfg.dense_layers
    total += 2 * d + d * cfg.vocab
    return int(total)
