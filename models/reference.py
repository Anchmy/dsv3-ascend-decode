"""A numpy reference implementation of one DeepSeek-V2/V3 decode step.

This is the numerical ground truth the emulated kernels are checked against.
It is deliberately written in the most obvious way: no tiling, no fusion, fp32
throughout unless a storage dtype is requested.
"""

from __future__ import annotations

import numpy as np

from .arch import ModelConfig, is_moe

EPS = 1e-6


# ---------------------------------------------------------------- primitives
def rmsnorm(x: np.ndarray, g: np.ndarray, eps: float = EPS) -> np.ndarray:
    x = np.asarray(x, np.float32)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * g


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, np.float64)
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=axis, keepdims=True)).astype(np.float32)


def rope_tables(dim: int, pos: int, theta: float = 10000.0):
    inv = theta ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)
    ang = pos * inv
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(x: np.ndarray, pos: int, theta: float = 10000.0) -> np.ndarray:
    """GPT-NeoX style rotate-half, the variant DeepSeek uses."""
    dim = x.shape[-1]
    cos, sin = rope_tables(dim, pos, theta)
    half = dim // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


# ---------------------------------------------------------------- KV cache
class KVCache:
    """Latent cache (MLA) plus an optional materialised K/V cache."""

    def __init__(self, cfg: ModelConfig, capacity: int, materialize: bool = False):
        self.cfg = cfg
        self.capacity = capacity
        self.layers = cfg.layers
        self.c = np.zeros((cfg.layers, capacity, cfg.kv_lora_rank), np.float32)
        self.kr = np.zeros((cfg.layers, capacity, cfg.qk_rope_head_dim), np.float32)
        self.materialize = materialize
        if materialize:
            self.k = np.zeros((cfg.layers, capacity, cfg.n_heads, cfg.qk_nope_head_dim), np.float32)
            self.v = np.zeros((cfg.layers, capacity, cfg.n_heads, cfg.v_head_dim), np.float32)
        self.len = 0

    def append(self, l: int, pos: int, c: np.ndarray, kr: np.ndarray) -> None:
        """Write layer ``l``'s latent entry for position ``pos`` (idempotent)."""
        self.c[l, pos] = c
        self.kr[l, pos] = kr
        self.len = max(self.len, pos + 1)

    def fork(self) -> "KVCache":
        new = KVCache(self.cfg, self.capacity, self.materialize)
        new.c[:, : self.len] = self.c[:, : self.len]
        new.kr[:, : self.len] = self.kr[:, : self.len]
        if self.materialize:
            new.k[:, : self.len] = self.k[:, : self.len]
            new.v[:, : self.len] = self.v[:, : self.len]
        new.len = self.len
        return new


# ---------------------------------------------------------------- layer
def attn_forward(
    cfg: ModelConfig,
    W: dict,
    l: int,
    h: np.ndarray,
    cache: KVCache,
    pos: int,
    mode: str = "absorbed",
    split: int = 1,
    partial_dtype: str = "fp32",
    round_fn=None,
):
    """One MLA decode step. ``mode`` selects the kernel dataflow, not the math."""
    p = f"L{l}."
    rnd = round_fn or (lambda x, dt=None: x)
    nh, nope, rope_d, vd, dc = (
        cfg.n_heads,
        cfg.qk_nope_head_dim,
        cfg.qk_rope_head_dim,
        cfg.v_head_dim,
        cfg.kv_lora_rank,
    )

    hn = rmsnorm(h, W[p + "attn_norm"])
    qa = hn @ W[p + "w_dq"]
    if cfg.q_lora_rank:
        qa = rmsnorm(qa, W[p + "q_norm"])
    q = (qa @ W[p + "w_uq"]).reshape(nh, cfg.qk_head_dim)
    # MLA rotates the rope slice of Q as well as of K; without this the score
    # is K_rot . q_rope instead of K_rot . rope(q_rope).
    q_nope, q_rope = q[:, :nope], apply_rope(q[:, nope:], pos, cfg.rope_theta)

    kv_a = hn @ W[p + "w_dkv"]
    c_new = rmsnorm(kv_a[:dc], W[p + "kv_norm"])
    kr_new = apply_rope(kv_a[dc:], pos, cfg.rope_theta)

    cache.append(l, pos, c_new, kr_new)
    if mode == "materialized":
        # materialising k_nope / v costs a projection of the new token per head
        cache.k[l, pos] = np.einsum("d,kdh->hk", c_new, W[p + "w_uk"])
        cache.v[l, pos] = np.einsum("d,dvh->hv", c_new, W[p + "w_uv"])

    # keys and values seen by the query: history 0..pos plus this token
    s = pos + 1
    C = cache.c[l, :s]
    KR = cache.kr[l, :s]
    out = np.zeros((nh, vd), np.float32)
    scale = 1.0 / np.sqrt(nope + rope_d)
    w_uk = W[p + "w_uk"]  # (nope, dc, nh)
    w_uv = W[p + "w_uv"]  # (dc, v, nh)

    for head in range(nh):
        if mode == "absorbed":
            qt = q_nope[head] @ w_uk[:, :, head]  # (dc,)
            logits = (C @ qt + KR @ q_rope[head]) * scale
        else:
            if mode == "materialized":
                K = np.concatenate([cache.k[l, :s, head], KR], axis=1)
            else:  # latent, recomputed every step
                K = np.concatenate([C @ w_uk[:, :, head].T, KR], axis=1)
            logits = (K @ np.concatenate([q_nope[head], q_rope[head]])) * scale

        probs = _chunked_softmax(logits, split, partial_dtype, rnd)
        if mode == "materialized":
            out[head] = probs @ cache.v[l, :s, head]
        else:
            o_lat = probs @ C  # (dc,)
            out[head] = o_lat @ w_uv[:, :, head]
    return out.reshape(-1) @ W[p + "w_o"]


def _chunked_softmax(logits: np.ndarray, split: int, partial_dtype: str, rnd) -> np.ndarray:
    """Softmax assembled from ``split`` partial (m, l, acc) triples."""
    if split <= 1:
        return softmax(logits)
    n = logits.size
    bounds = np.linspace(0, n, split + 1).astype(int)
    parts = []
    for i in range(split):
        seg = logits[bounds[i]: bounds[i + 1]]
        m = float(seg.max()) if seg.size else -np.inf
        e = np.exp(seg - m)
        parts.append((m, float(e.sum()), e))
    m = max(p[0] for p in parts)
    total = 0.0
    acc = np.zeros(n, np.float64)
    for i, (mi, li, e) in enumerate(parts):
        w = np.exp(mi - m)
        total += li * w
        seg = rnd(e.astype(np.float32) * w, partial_dtype)
        acc[bounds[i]: bounds[i + 1]] = seg
    return (acc / total).astype(np.float32)


def ffn_forward(cfg: ModelConfig, W: dict, l: int, h: np.ndarray, topk_idx=None):
    p = f"L{l}."
    if not is_moe(cfg, l):
        return _swiglu(h, W[p + "w_gate"], W[p + "w_up"], W[p + "w_down"])
    logits = h @ W[p + "w_router"]
    probs = softmax(logits)
    idx = np.argsort(-probs)[: cfg.topk] if topk_idx is None else np.asarray(topk_idx)
    w = probs[idx]
    w = w / w.sum()
    y = np.zeros(cfg.d_model, np.float32)
    for j, widx in enumerate(idx):
        y += w[j] * _swiglu(
            h, W[p + "exp_gate"][widx], W[p + "exp_up"][widx], W[p + "exp_down"][widx]
        )
    y += _swiglu(h, W[p + "w_sgate"], W[p + "w_sup"], W[p + "w_sdown"])
    return y, idx.tolist()


def _swiglu(x, wg, wu, wd):
    return (silu(x @ wg) * (x @ wu)) @ wd


def layer_forward(cfg, W, l, h, cache, pos, mode="absorbed", split=1, partial_dtype="fp32"):
    attn = attn_forward(cfg, W, l, h, cache, pos, mode=mode, split=split, partial_dtype=partial_dtype)
    h = h + attn
    hn = rmsnorm(h, W[f"L{l}.ffn_norm"])
    res = ffn_forward(cfg, W, l, hn)
    if isinstance(res, tuple):
        y, idx = res
    else:
        y, idx = res, None
    return h + y, idx


# ---------------------------------------------------------------- model
def logits(cfg: ModelConfig, W: dict, h: np.ndarray) -> np.ndarray:
    return rmsnorm(h, W["final_norm"]) @ W["lm_head"]


def prefill_and_decode(
    cfg: ModelConfig,
    W: dict,
    tokens,
    steps: int,
    mode: str = "absorbed",
    split: int = 1,
    partial_dtype: str = "fp32",
    return_logits: bool = True,
):
    """Teacher-forced greedy rollout: returns per-step logits and chosen tokens."""
    tokens = list(tokens)
    cache = KVCache(cfg, capacity=len(tokens) + steps + 1, materialize=(mode == "materialized"))
    h = None
    outs, picks = [], []
    for pos, tok in enumerate(tokens):
        h = W["embed"][tok].copy()
        for l in range(cfg.layers):
            h, _ = layer_forward(cfg, W, l, h, cache, pos, mode, split, partial_dtype)
        if pos == len(tokens) - 1:
            z = logits(cfg, W, h)
    for step in range(steps):
        pos = len(tokens) + step
        tok = int(np.argmax(z))
        picks.append(tok)
        if step == steps - 1:
            outs.append(z)
            break
        h = W["embed"][tok].copy()
        for l in range(cfg.layers):
            h, _ = layer_forward(cfg, W, l, h, cache, pos, mode, split, partial_dtype)
        z = logits(cfg, W, h)
        outs.append(z)
        tokens.append(tok)
    return np.stack(outs), picks


def teacher_forced_logits(cfg, W, tokens, mode="absorbed", split=1, partial_dtype="fp32"):
    """Logits at every position of a fixed token stream (no sampling drift)."""
    cache = KVCache(cfg, capacity=len(tokens), materialize=(mode == "materialized"))
    out = []
    for pos, tok in enumerate(tokens):
        h = W["embed"][tok].copy()
        for l in range(cfg.layers):
            h, _ = layer_forward(cfg, W, l, h, cache, pos, mode, split, partial_dtype)
        out.append(logits(cfg, W, h))
    return np.stack(out)
