"""DeepSeek-style decode written as Ascend-C-shaped kernels.

Every function below is the sequence of tile moves and cube/vector calls that
the corresponding Ascend C kernel issues: `read` is a DataCopy GM->L1 or
GM->UB, `gemm` is `AscendC::Matmul`, `write` is a DataCopy UB->GM. Nothing is
computed twice: the numpbm y array that flows through a kernel is the tile that
would sit in the Unified Buffer.
"""

from __future__ import annotations

import numpy as np

from seasim.dtypes import BITS, bf16_round
from seasim.ops import Ctx
from models.arch import ModelConfig, is_moe
from models.reference import apply_rope, rmsnorm, silu, softmax

from .plan import Plan


def _round(x: np.ndarray, dtype: str) -> np.ndarray:
    """Round a per-core partial the way the merge would see it."""
    if dtype == "fp16":
        return x.astype(np.float16).astype(np.float32)
    if dtype == "bf16":
        return bf16_round(x).astype(np.float32)
    return x


def _zero(shape, lazy: bool) -> np.ndarray:
    """Cache storage: real zeros, or a zero-stride view when only the schedule matters."""
    return np.broadcast_to(np.zeros(1, np.float32), shape) if lazy else np.zeros(shape, np.float32)


# ------------------------------------------------------------------ setup
def alloc_model(ctx: Ctx, cfg: ModelConfig, W: dict, plan: Plan, capacity: int) -> None:
    for name, arr in W.items():
        dt = "fp32" if name.endswith("_norm") else plan.weight_dtype
        ctx.alloc(name, arr, dt)
    d = cfg.d_model
    ctx.fast = plan.fast
    ctx.tile_order = plan.tile_order
    ctx.alloc("h", np.zeros((1, d), np.float32), "fp32")
    ctx.alloc("hn", np.zeros((1, d), np.float32), plan.act_dtype)
    ctx.alloc("qpre", np.zeros((1, cfg.n_heads * cfg.qk_head_dim), np.float32), plan.act_dtype)
    ctx.alloc("kvpre", np.zeros((1, cfg.kv_lora_rank + cfg.qk_rope_head_dim), np.float32), plan.act_dtype)
    ctx.alloc("q", np.zeros((1, cfg.n_heads * cfg.qk_head_dim), np.float32), plan.act_dtype)
    slots = cfg.layers * capacity  # MLA caches are per layer, so rows are (layer, position)
    ctx.slots = capacity
    ctx.alloc("cache_c", _zero((slots, cfg.kv_lora_rank), plan.fast), plan.cache_dtype)
    ctx.alloc("cache_kr", _zero((slots, cfg.qk_rope_head_dim), plan.fast), plan.cache_dtype)
    if plan.mode == "materialized":
        ctx.alloc("cache_k", _zero((slots, cfg.n_heads * cfg.qk_nope_head_dim), plan.fast), plan.cache_dtype)
        ctx.alloc("cache_v", _zero((slots, cfg.n_heads * cfg.v_head_dim), plan.fast), plan.cache_dtype)


def reset_cache(ctx: Ctx, cfg: ModelConfig) -> None:
    for name in ("cache_c", "cache_kr", "cache_k", "cache_v"):
        if name in ctx.gm.bufs:
            ctx.gm.bufs[name].arr[...] = 0.0


def _w(ctx: Ctx, name: str, plan: Plan) -> str:
    if plan.nz_online:
        ctx.convert_nz(name)
    return name


# ------------------------------------------------------------------ attention
def attn_pre(ctx: Ctx, cfg: ModelConfig, W: dict, l: int, pos: int, plan: Plan):
    """Residual-read, RMSNorm, QKV projection, RoPE, latent-cache append."""
    p = f"L{l}."
    d, nh = cfg.d_model, cfg.n_heads

    if plan.fused:
        with ctx.kernel("attn_pre", cores=plan.cores):
            h_in = ctx.read_vec("h").copy()
            hn = rmsnorm(h_in, ctx.read_vec(p + "attn_norm"))
            ctx.note_vec(d, 6)
            qpre, kvpre = _qkv(ctx, cfg, W, l, hn, plan)
            q = _rope_append(ctx, cfg, W, l, qpre, kvpre, pos, plan)
            ctx.write_vec("q", q.reshape(1, -1))
        return h_in

    with ctx.kernel("rmsnorm", cores=plan.cores):
        h_in = ctx.read_vec("h").copy()
        hn = rmsnorm(h_in, ctx.read_vec(p + "attn_norm"))
        ctx.note_vec(d, 6)
        ctx.write_vec("hn", hn)
    with ctx.kernel("qkv_proj", cores=plan.cores):
        qpre, kvpre = _qkv(ctx, cfg, W, l, ctx.read_vec("hn"), plan)
        ctx.write_vec("qpre", qpre.reshape(1, -1))
        ctx.write_vec("kvpre", kvpre.reshape(1, -1))
    with ctx.kernel("rope_append", cores=plan.cores):
        qpre = ctx.read_vec("qpre").reshape(nh, cfg.qk_head_dim)
        kvpre = ctx.read_vec("kvpre").reshape(-1)
        q = _rope_append(ctx, cfg, W, l, qpre, kvpre, pos, plan)
        ctx.write_vec("q", q.reshape(1, -1))
    return h_in


def _qkv(ctx: Ctx, cfg: ModelConfig, W: dict, l: int, hn: np.ndarray, plan: Plan):
    p = f"L{l}."
    kw = dict(baseM=plan.baseM, baseN=plan.baseN, baseK=plan.baseK)
    qa = ctx.gemm(hn, _w(ctx, p + "w_dq", plan), **kw)
    if cfg.q_lora_rank:
        qa = rmsnorm(qa, ctx.read_vec(p + "q_norm"))
        ctx.note_vec(cfg.q_lora_rank, 6)
    q = ctx.gemm(qa, _w(ctx, p + "w_uq", plan), **kw)
    kv = ctx.gemm(hn, _w(ctx, p + "w_dkv", plan), **kw)
    return q.reshape(cfg.n_heads, cfg.qk_head_dim), kv.reshape(-1)


def _rope_append(ctx: Ctx, cfg: ModelConfig, W: dict, l: int, qpre, kvpre, pos: int, plan: Plan):
    """RoPE on the shared key and on every query head, then append to the cache."""
    p = f"L{l}."
    nope, rd, dc, nh = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.kv_lora_rank, cfg.n_heads
    q = np.array(qpre, np.float32).reshape(nh, cfg.qk_head_dim)
    q[:, nope:] = apply_rope(q[:, nope:], pos, cfg.rope_theta)
    kv = np.asarray(kvpre, np.float32).reshape(-1)
    c = rmsnorm(kv[:dc], ctx.read_vec(p + "kv_norm"))
    kr = apply_rope(kv[dc:], pos, cfg.rope_theta)
    ctx.note_vec(nh * rd + dc + rd, 4)
    row = l * ctx.slots + pos
    ctx.write_rows("cache_c", row, c.reshape(1, -1))
    ctx.write_rows("cache_kr", row, kr.reshape(1, -1))
    if plan.mode == "materialized":
        _proj_cache_row(ctx, cfg, l, pos, c, kr)
    return q


def attention(ctx: Ctx, cfg: ModelConfig, W: dict, l: int, pos: int, plan: Plan):
    """Latent (MLA) attention with streaming or materialised KV.

    The scan is written as a flash-style partial ``(m, l, acc)`` so that a KV
    split is a partition of ``[0, s)`` over cores plus a log-sum-exp merge,
    which is what the Ascend kernel does when one core cannot hold the context.
    """
    s = pos + 1
    nh, nope, rd, vd, dc = (
        cfg.n_heads,
        cfg.qk_nope_head_dim,
        cfg.qk_rope_head_dim,
        cfg.v_head_dim,
        cfg.kv_lora_rank,
    )
    p = f"L{l}."
    scale = 1.0 / np.sqrt(nope + rd)
    # heads and KV splits are both parallel axes: 128 heads already saturate
    # the 20 AI cores, a split only helps once heads are exhausted.
    cores = min(plan.cores, max(1, nh * max(1, plan.split_kv)))
    pdt = plan.partial_dtype
    npart = max(1, int(plan.split_kv))
    width = vd if plan.mode == "materialized" else dc

    with ctx.kernel("mla_attn", cores=cores):
        q = ctx.read_vec("q").reshape(nh, cfg.qk_head_dim)
        qn, qr = q[:, :nope], q[:, nope:]
        # absorbed and latent both stream W_UK/W_UV once per token; only the
        # point at which they are applied differs.
        w_uk = ctx.read_tensor(p + "w_uk")
        w_uv = ctx.read_tensor(p + "w_uv")
        base = l * ctx.slots

        if plan.mode == "absorbed":
            QT = ctx.mm("hk,kdh->hd", (nh, dc), qn, w_uk)
            ctx.note_cube(nh, dc, nope)
        else:
            QT = None

        def scan(c0: int, c1: int):
            """(m, l, acc) over rows [c0, c1) -- one core's share of the scan."""
            best = np.full(nh, -np.inf)
            den = np.zeros(nh)
            acc = np.zeros((nh, width), np.float32)
            for a0 in range(c0, c1, plan.chunk):
                a1 = min(a0 + plan.chunk, c1)
                n = a1 - a0
                C = ctx.read_rows("cache_c", base + a0, base + a1)
                KR = ctx.read_rows("cache_kr", base + a0, base + a1)
                if plan.mode == "absorbed":
                    logits = ctx.matmul(C, QT.T, (n, nh)).T + ctx.matmul(qr, KR.T, (nh, n))
                    ctx.note_cube(nh, n, dc)
                    ctx.note_cube(nh, n, rd)
                elif plan.mode == "latent":
                    Kn = ctx.mm("nd,kdh->hnk", (nh, n, nope), C, w_uk)
                    for _ in range(nh):
                        ctx.note_cube(n, nope, dc)
                    logits = ctx.mm("hk,hnk->hn", (nh, n), qn, Kn)
                    ctx.note_cube(nh, n, nope)
                    logits = logits + ctx.matmul(qr, KR.T, (nh, n))
                    ctx.note_cube(nh, n, rd)
                else:  # materialized
                    Kf = ctx.read_rows("cache_k", base + a0, base + a1).reshape(n, nh, nope)
                    logits = ctx.mm("hk,hnk->hn", (nh, n), qn, Kf.transpose(1, 0, 2))
                    logits = logits + ctx.matmul(qr, KR.T, (nh, n))
                    ctx.note_cube(nh, n, nope)
                    ctx.note_cube(nh, n, rd)

                logits = logits.astype(np.float32) * scale
                ctx.note_vec(nh * n, 2)
                m_new = np.maximum(best, logits.max(axis=1))
                p_tile = np.exp(logits - m_new[:, None])
                alpha = np.exp(best - m_new)
                ctx.note_vec(nh * n, 3)
                den = den * alpha + p_tile.sum(axis=1)
                ctx.note_vec(nh * n, 2)
                acc = acc * alpha[:, None]
                if plan.mode == "materialized":
                    Vf = ctx.read_rows("cache_v", base + a0, base + a1).reshape(n, nh, vd)
                    acc += ctx.mm("hn,hnd->hd", (nh, vd), p_tile, Vf.transpose(1, 0, 2))
                    ctx.note_cube(nh, vd, n)
                else:
                    acc += ctx.matmul(p_tile, C, (nh, dc))
                    ctx.note_cube(nh, dc, n)
                best = m_new
            return best, den, acc

        if npart == 1:
            best, denom, acc = scan(0, s)
        else:
            parts = []
            for i in range(npart):
                c0, c1 = i * s // npart, (i + 1) * s // npart
                if c1 <= c0:
                    continue
                m_, l_, a_ = scan(c0, c1)
                # each partial leaves the core as a (m, l, acc) triple
                parts.append((_round(m_, pdt), _round(l_, pdt), _round(a_, pdt), i))
            with ctx.kernel("lse_merge", cores=cores, overlap=False):
                nbytes = nh * width * len(parts) * BITS.get(pdt, 32) / 8
                ctx.tot["gm_write"] += nbytes
                ctx.tot["gm_read"] += nbytes
                ctx.note_vec(nh * width * len(parts), 6)
            m_all = np.max(np.stack([x[0] for x in parts]), axis=0)
            denom = np.zeros(nh)
            acc = np.zeros((nh, width), np.float32)
            for m_, l_, a_, _i in parts:
                w_ = np.exp(m_ - m_all)
                denom += l_ * w_
                acc += a_ * w_[:, None]
            best = m_all

        acc = acc / denom[:, None]
        ctx.note_vec(nh * width, 1)
        if plan.mode == "materialized":
            o = acc
        else:
            o = ctx.mm("hd,dvh->hv", (nh, vd), acc, w_uv)
            ctx.note_cube(nh, vd, dc)

        out = ctx.gemm(o.reshape(1, -1), _w(ctx, p + "w_o", plan), baseM=plan.baseM,
                       baseN=plan.baseN, baseK=plan.baseK)
        h_in = ctx.read_vec("h")
        ctx.note_vec(cfg.d_model, 1)
        ctx.write_vec("h", h_in + out)


def _proj_cache_row(ctx: Ctx, cfg: ModelConfig, l: int, pos: int, c: np.ndarray, kr: np.ndarray):
    """Materialised mode: project the new latent into per-head K and V."""
    p = f"L{l}."
    nh, nope, vd = cfg.n_heads, cfg.qk_nope_head_dim, cfg.v_head_dim
    K = ctx.mm("d,kdh->hk", (nh, nope), c, ctx.read_tensor(p + "w_uk"))
    V = ctx.mm("d,dvh->hv", (nh, vd), c, ctx.read_tensor(p + "w_uv"))
    ctx.note_cube(nh, nope, cfg.kv_lora_rank)
    ctx.note_cube(nh, vd, cfg.kv_lora_rank)
    row = l * ctx.slots + pos
    ctx.write_rows("cache_k", row, K.reshape(1, -1))
    ctx.write_rows("cache_v", row, V.reshape(1, -1))


# ------------------------------------------------------------------ feed-forward
def ffn(ctx: Ctx, cfg: ModelConfig, W: dict, l: int, plan: Plan):
    p = f"L{l}."
    d = cfg.d_model
    kw = dict(baseM=plan.baseM, baseN=min(plan.baseN, cfg.moe_intermediate), baseK=plan.baseK)
    with ctx.kernel("ffn_router", cores=plan.cores):
        h_in = ctx.read_vec("h").copy()
        hn = rmsnorm(h_in, ctx.read_vec(p + "ffn_norm"))
        ctx.note_vec(d, 6)
        if is_moe(cfg, l):
            router = ctx.gemm(hn, _w(ctx, p + "w_router", plan), **kw)
            probs = softmax(router[0])
            ctx.note_vec(cfg.n_routed_experts, 5)
            idx = np.argsort(-probs)[: cfg.topk]
            wts = probs[idx] / probs[idx].sum()
            ctx.note_vec(cfg.topk, 4)
        else:
            idx, wts = None, None

    if is_moe(cfg, l):
        with ctx.kernel("moe_experts", cores=plan.cores):
            y = np.zeros((1, d), np.float32)
            for j, widx in enumerate(idx):
                g = ctx.gemm(hn, _w(ctx, p + "exp_gate", plan), b_idx=int(widx), **kw)
                u = ctx.gemm(hn, _w(ctx, p + "exp_up", plan), b_idx=int(widx), **kw)
                act = silu(g) * u
                ctx.note_vec(2 * cfg.moe_intermediate, 4)
                y += wts[j] * ctx.gemm(act, _w(ctx, p + "exp_down", plan), b_idx=int(widx),
                                       baseM=plan.baseM, baseN=min(plan.baseN, d), baseK=plan.baseK)
            g = ctx.gemm(hn, _w(ctx, p + "w_sgate", plan), **kw)
            u = ctx.gemm(hn, _w(ctx, p + "w_sup", plan), **kw)
            act = silu(g) * u
            ctx.note_vec(2 * cfg.shared_intermediate, 4)
            y += ctx.gemm(act, _w(ctx, p + "w_sdown", plan), baseM=plan.baseM,
                          baseN=min(plan.baseN, d), baseK=plan.baseK)
            ctx.note_vec(d, 2)
            ctx.write_vec("h", h_in + y)
    else:
        with ctx.kernel("dense_ffn", cores=plan.cores):
            g = ctx.gemm(hn, _w(ctx, p + "w_gate", plan), **kw)
            u = ctx.gemm(hn, _w(ctx, p + "w_up", plan), **kw)
            act = silu(g) * u
            ctx.note_vec(2 * cfg.moe_intermediate * cfg.n_dense_experts, 4)
            y = ctx.gemm(act, _w(ctx, p + "w_down", plan), baseM=plan.baseM,
                         baseN=min(plan.baseN, d), baseK=plan.baseK)
            ctx.note_vec(d, 2)
            ctx.write_vec("h", h_in + y)
    return idx


# ------------------------------------------------------------------ step
def step(ctx: Ctx, cfg: ModelConfig, W: dict, token: int, pos: int, plan: Plan) -> np.ndarray:
    with ctx.kernel("embed", cores=1):
        row = ctx.read_row("embed", token)
        ctx.write_vec("h", row.reshape(1, -1))
    for l in range(cfg.layers):
        attn_pre(ctx, cfg, W, l, pos, plan)
        # the latent cache is appended inside attn_pre for the latent modes
        attention(ctx, cfg, W, l, pos, plan)
        ffn(ctx, cfg, W, l, plan)
    with ctx.kernel("head", cores=plan.cores):
        h = ctx.read_vec("h")
        hn = rmsnorm(h, ctx.read_vec("final_norm"))
        ctx.note_vec(cfg.d_model, 6)
        z = ctx.gemm(hn, "lm_head", baseM=plan.baseM, baseN=min(plan.baseN, cfg.vocab), baseK=plan.baseK)
    return z
