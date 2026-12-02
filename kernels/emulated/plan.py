"""The knobs a kernel engineer sets before a decode step runs."""

from __future__ import annotations

from dataclasses import dataclass, replace, asdict


@dataclass(frozen=True)
class Plan:
    """One point of the kernel design space.

    mode
        ``absorbed``      latent KV cache, ``W_UK`` folded into the query and
                          ``W_UV`` applied after the softmax (the fast path);
        ``latent``        latent KV cache, K/V recomputed from ``c`` each step;
        ``materialized``  K and V written to the cache once per token.
    fused
        Fuse residual-add + RMSNorm + QKV projection + RoPE + cache append
        into a single kernel.
    weight_dtype / act_dtype / cache_dtype / partial_dtype
        Storage dtypes. ``int8``/``int4`` are traffic-only.
    baseM / baseN / baseK
        Matmul tile shape handed to the cube unit.
    split_kv
        Number of KV chunks the attention kernel is split over; the partial
        ``(m, l, acc)`` triples are combined with a log-sum-exp merge.
    chunk
        Streaming granularity of the KV scan inside one split.
    cores
        AI cores the plan is allowed to occupy.
    nz_online
        Convert weights ND -> NZ at every call instead of once at load time.
    """

    mode: str = "absorbed"
    fused: bool = True
    weight_dtype: str = "bf16"
    act_dtype: str = "bf16"
    cache_dtype: str = "bf16"
    partial_dtype: str = "fp32"
    baseM: int = 16
    baseN: int = 128
    baseK: int = 256
    split_kv: int = 1
    chunk: int = 512
    cores: int = 20
    nz_online: bool = False
    fast: bool = False
    tile_order: str = "mnk"

    def with_(self, **kw) -> "Plan":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def tag(self) -> str:
        return f"{self.mode}-{'fused' if self.fused else 'split'}-{self.weight_dtype}-s{self.split_kv}"
