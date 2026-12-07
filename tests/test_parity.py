"""Functional parity: the emulated kernels against the numpy reference.

The emulator must reproduce the reference in fp32 to floating-point noise; if
it does not, every byte count below it is suspect.
"""

from __future__ import annotations

import numpy as np

from kernels.emulated.decode import alloc_model, step
from kernels.emulated.plan import Plan
from models.arch import get_config, init_weights
from models.reference import teacher_forced_logits
from seasim import Ctx, Hardware



def _run(cfg, W, tokens, plan, capacity=None):
    hw = Hardware()
    ctx = Ctx(hw)
    alloc_model(ctx, cfg, W, plan, capacity or len(tokens) + 2)
    zs = []
    for pos, tok in enumerate(tokens):
        zs.append(step(ctx, cfg, W, tok, pos, plan))
    return np.stack([z.reshape(-1) for z in zs]), ctx


def test_parity_fp32():
    cfg = get_config("surrogate")
    W = init_weights(cfg, seed=1)
    tokens = [3, 17, 9, 42, 7, 11]
    plan = Plan(weight_dtype="fp32", act_dtype="fp32", cache_dtype="fp32", fused=True)
    got, ctx = _run(cfg, W, tokens, plan)
    ref = teacher_forced_logits(cfg, W, tokens, mode="absorbed")
    err = np.abs(got - ref).max() / (np.abs(ref).max() + 1e-30)
    print(f"fp32 fused     max rel err {err:.3e}  kernels {len(ctx.kernels)}")
    assert err < 1e-4, err


def test_parity_unfused():
    cfg = get_config("surrogate")
    W = init_weights(cfg, seed=1)
    tokens = [5, 8, 13, 21]
    plan = Plan(weight_dtype="fp32", act_dtype="fp32", cache_dtype="fp32", fused=False)
    got, _ = _run(cfg, W, tokens, plan)
    ref = teacher_forced_logits(cfg, W, tokens, mode="absorbed")
    err = np.abs(got - ref).max() / (np.abs(ref).max() + 1e-30)
    print(f"fp32 unfused   max rel err {err:.3e}")
    assert err < 1e-4, err


def test_parity_modes():
    cfg = get_config("surrogate")
    W = init_weights(cfg, seed=2)
    tokens = [2, 4, 6, 8, 10]
    ref = teacher_forced_logits(cfg, W, tokens, mode="absorbed")
    for mode in ("absorbed", "latent", "materialized"):
        plan = Plan(mode=mode, weight_dtype="fp32", act_dtype="fp32", cache_dtype="fp32")
        got, _ = _run(cfg, W, tokens, plan)
        err = np.abs(got - ref).max() / (np.abs(ref).max() + 1e-30)
        print(f"fp32 {mode:13s} max rel err {err:.3e}")
        assert err < 1e-3, (mode, err)


def test_fast_accounting():
    """Dropping arithmetic must not change the byte/cycle schedule ledger."""
    cfg = get_config("surrogate")
    W = init_weights(cfg, seed=3)
    tokens = [3, 17, 9, 42]
    _, slow = _run(cfg, W, tokens, Plan(weight_dtype="fp32", act_dtype="fp32",
                                       cache_dtype="fp32", fast=False))
    _, fast = _run(cfg, W, tokens, Plan(weight_dtype="fp32", act_dtype="fp32",
                                       cache_dtype="fp32", fast=True))
    assert len(slow.kernels) == len(fast.kernels)
    for a, b in zip(slow.kernels, fast.kernels):
        assert a.name == b.name
        assert a.gm_read == b.gm_read and a.gm_write == b.gm_write
        assert a.cube_cycles == b.cube_cycles and a.vec_cycles == b.vec_cycles
        assert a.time_us == b.time_us
    print(f"fast ledger   exact match over {len(slow.kernels)} kernels")


if __name__ == "__main__":
    test_parity_fp32()
    test_parity_unfused()
    test_parity_modes()
    test_fast_accounting()
