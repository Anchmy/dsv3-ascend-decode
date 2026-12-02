"""Storage-precision emulation for the dtypes an Ascend AI core can hold.

``fp32`` is numpy float32. ``bf16`` is round-to-nearest-even truncation of the
float32 mantissa to 8 bits, which is exactly what the hardware does on a store
to a bf16 buffer. ``fp16`` is IEEE binary16. ``int8``/``int4`` are *traffic
only*: the kernels in this repository never execute them, they only count the
bytes a weight-only quantised operator would read.
"""

from __future__ import annotations

import numpy as np

BITS = {"fp32": 32, "bf16": 16, "fp16": 16, "int8": 8, "int4": 4}
FLOAT_DTYPES = ("fp32", "bf16", "fp16")


def bf16_round(x) -> np.ndarray:
    """Round a float32 array to bf16 and return it as float32."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    lsb = (u >> np.uint64(16)) & np.uint64(1)
    u = (u + np.uint64(0x7FFF) + lsb) & np.uint64(0xFFFF0000)
    out = u.astype(np.uint32).view(np.float32)
    return np.where(np.isnan(x), np.float32(np.nan), out)


def cast(x, dtype: str) -> np.ndarray:
    if dtype == "fp32":
        return np.asarray(x, dtype=np.float32)
    if dtype == "bf16":
        return bf16_round(x)
    if dtype == "fp16":
        return np.asarray(np.asarray(x, dtype=np.float16), dtype=np.float32)
    raise ValueError(f"{dtype} is a traffic-only dtype; it cannot carry numerics")


def nbytes(n_elements: int, dtype: str) -> float:
    return n_elements * BITS[dtype] / 8.0


def rounding_error(x, dtype: str) -> float:
    """Relative L2 error introduced by storing ``x`` in ``dtype``."""
    x = np.asarray(x, dtype=np.float32)
    if dtype == "fp32":
        return 0.0
    return float(np.linalg.norm(cast(x, dtype) - x) / (np.linalg.norm(x) + 1e-30))
