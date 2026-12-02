"""Global memory (HBM), the L1 tile cache, and traffic accounting."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .dtypes import cast, nbytes


class Buffer:
    """A named tensor resident in global memory.

    ``arr`` always holds float32 values, already rounded to ``dtype``; the
    dtype is carried separately because it determines the bytes a read moves.
    Traffic-only dtypes (int8/int4) are never executed, only counted.
    """

    __slots__ = ("name", "arr", "dtype", "lazy")

    def __init__(self, name: str, arr: np.ndarray, dtype: str = "bf16",
                 lazy: bool = False):
        self.name = name
        # ``lazy`` keeps the zero-stride broadcast view exactly as given: the
        # 671 B-parameter tensors are never materialised, only counted.
        self.arr = arr if lazy else np.ascontiguousarray(arr, dtype=np.float32)
        self.dtype = dtype
        self.lazy = lazy

    @property
    def shape(self):
        return self.arr.shape

    def __repr__(self) -> str:
        return f"Buffer({self.name}, {self.shape}, {self.dtype})"


class L1Cache:
    """Set of tiles resident in one AI core's L1 buffer.

    A tile that survives between two uses is a hit and costs no HBM traffic.
    When the capacity is exceeded the least recently used tile is dropped,
    which is what makes an over-large baseK/baseN slower rather than faster:
    the tile is then re-read from HBM.
    """

    def __init__(self, capacity_bytes: int):
        self.capacity = capacity_bytes
        self.store: OrderedDict = OrderedDict()
        self.used = 0
        self.hits = 0
        self.misses = 0

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0

    def get(self, key):
        arr = self.store.get(key)
        if arr is None:
            self.misses += 1
            return None
        self.store.move_to_end(key)
        self.hits += 1
        return arr

    def put(self, key, arr: np.ndarray, size: int) -> None:
        if size > self.capacity:  # a tile larger than L1 can never be resident
            self.misses += 1
            return
        while self.used + size > self.capacity and self.store:
            _, old = self.store.popitem(last=False)
            self.used -= old.nbytes
        self.store[key] = _Entry(arr, size)
        self.used += size

    def clear(self) -> None:
        self.store.clear()
        self.used = 0


class _Entry:
    __slots__ = ("arr", "nbytes")

    def __init__(self, arr, nbytes_):
        self.arr = arr
        self.nbytes = nbytes_


def fractal_pad(x: np.ndarray, block: int = 16) -> np.ndarray:
    """Zero-pad the last two dimensions up to a multiple of ``block``."""
    m, n = x.shape[-2:]
    pm = -(-m // block) * block
    pn = -(-n // block) * block
    if (pm, pn) == (m, n):
        return x
    pad = [(0, 0)] * (x.ndim - 2) + [(0, pm - m), (0, pn - n)]
    return np.pad(x, pad)


def to_nz(x: np.ndarray, block: int = 16) -> np.ndarray:
    """ND -> NZ (fractal) layout: [.., M, N] -> [.., N/16, M/16, 16, 16].

    On device this is a vector-side copy through the Unified Buffer; the
    element count is unchanged but the access pattern is not, which is why a
    per-call conversion is charged to the vector unit in addition to its bytes.
    """
    m, n = x.shape[-2:]
    xp = fractal_pad(x, block)
    pm, pn = xp.shape[-2:]
    y = xp.reshape(*xp.shape[:-2], pm // block, block, pn // block, block)
    y = y.transpose(*range(xp.ndim - 2), -2, -4, -3, -1)
    return np.ascontiguousarray(y)


def from_nz(y: np.ndarray, m: int, n: int, block: int = 16) -> np.ndarray:
    pm, pn = -(-m // block) * block, -(-n // block) * block
    x = y.reshape(*y.shape[:-4], pn // block, pm // block, block, block)
    x = x.transpose(*range(y.ndim - 4), -3, -1, -4, -2)
    return x.reshape(*y.shape[:-4], pm, pn)[..., :m, :n]


class GlobalMemory:
    """Dict of named buffers plus the byte counters shared by all kernels."""

    def __init__(self):
        self.bufs: dict[str, Buffer] = {}
        self.read_bytes = 0
        self.write_bytes = 0

    def alloc(self, name: str, arr: np.ndarray, dtype: str = "bf16") -> Buffer:
        lazy = arr.size and all(s == 0 for s in arr.strides)  # broadcast view
        if lazy:
            # A zero-stride view stands in for a tensor we never materialise
            # (the 671 B-parameter configurations). Shape and .size -- all the
            # byte model reads -- are exact; the payload is one scalar.
            buf = Buffer(name, arr, dtype, lazy=True)
            self.bufs[name] = buf
            return buf
        buf = Buffer(name, cast(arr, dtype) if dtype in ("fp32", "bf16", "fp16") else arr, dtype)
        self.bufs[name] = buf
        return buf

    def __getitem__(self, name: str) -> Buffer:
        return self.bufs[name]

    def __contains__(self, name: str) -> bool:
        return name in self.bufs

    def read(self, name: str, rows=None, cols=None) -> np.ndarray:
        buf = self.bufs[name]
        arr = buf.arr
        if rows is None:
            view = arr
        elif cols is None:
            view = arr[rows]
        else:
            view = arr[rows, cols]
        self.read_bytes += nbytes(view.size, buf.dtype)
        return view

    def write(self, name: str, arr: np.ndarray, dtype: str | None = None) -> None:
        buf = self.bufs[name]
        dt = dtype or buf.dtype
        buf.arr[...] = cast(arr, dt) if dt in ("fp32", "bf16", "fp16") else arr
        self.write_bytes += nbytes(buf.arr.size, dt)

    def reset_counters(self) -> None:
        self.read_bytes = 0
        self.write_bytes = 0
