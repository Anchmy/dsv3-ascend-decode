"""Closed-form decode cost: what the hardware would do with an ideal kernel.

The emulator in ``kernels/emulated`` walks tiles; this module only multiplies.
It is used for the regimes the emulator cannot reach -- a batched decode, a
multi-card deployment -- and as the yardstick the emulator is checked against.
"""

from __future__ import annotations

from dataclasses import dataclass

from models.arch import ModelConfig, is_moe

from .dtypes import BITS


@dataclass
class Cost:
    weight_bytes: float = 0.0
    kv_bytes: float = 0.0
    act_bytes: float = 0.0
    flops: float = 0.0
    time_us: float = 0.0

    @property
    def bytes(self) -> float:
        return self.weight_bytes + self.kv_bytes + self.act_bytes


def layer_weight_params(cfg: ModelConfig, layer: int, topk: int | None = None) -> int:
    """Parameters that a single token actually touches in one layer."""
    d, nh = cfg.d_model, cfg.n_heads
    nope, rd, vd, dc = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim, cfg.kv_lora_rank
    p = 0
    if cfg.q_lora_rank:
        p += d * cfg.q_lora_rank + cfg.q_lora_rank * nh * (nope + rd)
    else:
        p += d * nh * (nope + rd)
    p += d * (dc + rd) + (nope + rd) * dc * nh  # down-projection + W_UK
    p += dc * vd * nh + nh * vd * d  # W_UV + o_proj
    if is_moe(cfg, layer):
        k = cfg.topk if topk is None else topk
        p += d * cfg.n_routed_experts  # router
        p += k * 3 * d * cfg.moe_intermediate
        p += cfg.n_shared_experts * 3 * d * cfg.moe_intermediate
    else:
        p += 3 * d * cfg.moe_intermediate
    return p


def dense_weight_params(cfg: ModelConfig, topk: int | None = None) -> int:
    """Everything a token reads once, summed over layers (norm weights ignored)."""
    return sum(layer_weight_params(cfg, l, topk) for l in range(cfg.layers))


def kv_params_per_token(cfg: ModelConfig, mode: str = "latent") -> int:
    """Elements written to the KV cache per layer and token."""
    if mode == "materialized":
        return cfg.n_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim)
    return cfg.kv_lora_rank + cfg.qk_rope_head_dim


def step_cost(cfg: ModelConfig, batch: int = 1, ctx: int = 0, *, weight_bits: int = 16,
              cache_bits: int = 16, act_bits: int = 16, mode: str = "latent",
              hbm_bytes_per_s: float = 1.6e12, eff: float = 0.82, peak_flops: float = 2.80e14,
              mfu: float = 0.55, tp: int = 1, ep: int = 1, launch_us: float = 3.0,
              n_kernels: int = 5) -> Cost:
    """One decode step for ``batch`` tokens sitting at context length ``ctx``.

    ``tp``/``ep`` shard the attention weights and the expert weights
    respectively; both are per-card numbers, which is what a deployment reports.
    """
    w_params = dense_weight_params(cfg) / tp
    if ep > 1:
        # the routed experts are split across ep ranks, one token still reads
        # topk of the ones it is routed to on its own card
        routed = cfg.topk * 3 * cfg.d_model * cfg.moe_intermediate * (cfg.layers - cfg.dense_layers)
        w_params -= routed / tp
        w_params += routed / (tp * ep)
    kv_elems = cfg.layers * kv_params_per_token(cfg, mode)
    attn_flops = 2 * cfg.layers * cfg.n_heads * ctx * (
        2 * cfg.qk_nope_head_dim + cfg.qk_rope_head_dim + 2 * cfg.v_head_dim) / tp

    c = Cost()
    c.weight_bytes = w_params * weight_bits / 8
    c.kv_bytes = batch * ctx * kv_elems * cache_bits / 8
    c.act_bytes = batch * cfg.d_model * act_bits / 8 * 4 * cfg.layers
    c.flops = batch * (2 * w_params + attn_flops)
    t_mem = c.bytes / (hbm_bytes_per_s * eff)
    t_flop = c.flops / (peak_flops * mfu)
    c.time_us = (max(t_mem, t_flop) + n_kernels * launch_us * 1e-6) * 1e6
    return c


def tokens_per_second(cfg: ModelConfig, batch: int = 1, **kw) -> float:
    return batch / (step_cost(cfg, batch, **kw).time_us * 1e-6)


def critical_batch(cfg: ModelConfig, ctx: int = 0, **kw) -> float:
    """Batch at which the decode stops being weight-bound and becomes compute-bound."""
    kw.setdefault("weight_bits", 16)
    one = step_cost(cfg, 1, ctx, **kw)
    # weight bytes are amortised over the batch, flops are not
    slope_flop = step_cost(cfg, 2, ctx, **kw).flops - one.flops
    per_token_bytes = step_cost(cfg, 2, ctx, **kw).bytes - one.bytes
    t_flop_per_token = slope_flop / (kw.get("peak_flops", 2.8e14) * kw.get("mfu", 0.55))
    t_mem_per_token = per_token_bytes / (kw.get("hbm_bytes_per_s", 1.6e12) * kw.get("eff", 0.82))
    return one.weight_bytes / (kw.get("hbm_bytes_per_s", 1.6e12) * kw.get("eff", 0.82)) / max(
        t_flop_per_token - t_mem_per_token, 1e-12) if t_flop_per_token > t_mem_per_token else float("inf")
