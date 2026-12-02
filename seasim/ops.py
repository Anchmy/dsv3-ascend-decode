"""Schedule-level execution and cost accounting for one Ascend AI core.

A kernel here is written as the sequence of `DataCopy`-like tile moves and
`Matmul`/vector calls an Ascend C kernel would issue, so the byte counts are a
consequence of the schedule rather than of a formula written down twice.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field
from collections import Counter

import numpy as np

from .dtypes import BITS
from .hw import Hardware
from .mem import GlobalMemory, L1Cache, to_nz


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


@dataclass
class KernelStat:
    name: str
    cores: int
    gm_read: float
    gm_write: float
    cube_cycles: float
    vec_cycles: float
    l1_hits: int
    l1_misses: int
    nz_bytes: float
    launches: int
    time_us: float
    t_dma_us: float
    t_cube_us: float
    t_vec_us: float
    overlap: bool

    @property
    def gm_bytes(self) -> float:
        return self.gm_read + self.gm_write

    def as_dict(self) -> dict:
        d = asdict(self)
        d["gm_bytes"] = self.gm_bytes
        d["flops"] = self.cube_cycles * 2 * 16 ** 3
        return d


class Ctx:
    """Execution context: one AI core's L1/UB plus the chip-wide byte counters."""

    def __init__(self, hw: Hardware, l1_bytes: int | None = None):
        self.tile_order = "mnk"
        self.hw = hw
        self.gm = GlobalMemory()
        self.l1 = L1Cache(l1_bytes if l1_bytes is not None else hw.l1_bytes)
        self.tot: Counter = Counter()
        self.kernels: list[KernelStat] = []
        # fast=True keeps every tile move and cycle count but skips the tensor
        # arithmetic, so real model shapes can be swept without numpy compute.
        self.fast = False
        self.slots = 0

    # -- memory ------------------------------------------------------------
    def alloc(self, name: str, arr: np.ndarray, dtype: str = "bf16") -> None:
        self.gm.alloc(name, arr, dtype)

    def read_vec(self, name: str) -> np.ndarray:
        buf = self.gm.bufs[name]
        self.tot["gm_read"] += buf.arr.size * BITS[buf.dtype] / 8
        return buf.arr

    def read_rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        """Read a row range of a 2-D global buffer (a KV-cache slice)."""
        buf = self.gm.bufs[name]
        view = buf.arr[r0:r1]
        self.tot["gm_read"] += view.size * BITS[buf.dtype] / 8
        return view

    def write_rows(self, name: str, r0: int, arr: np.ndarray) -> None:
        from .dtypes import cast

        buf = self.gm.bufs[name]
        n = arr.size
        if not buf.lazy:  # a lazy buffer has no storage to write into
            buf.arr[r0: r0 + arr.shape[0]] = cast(arr, buf.dtype) if buf.dtype in ("fp32", "bf16", "fp16") else arr
        self.tot["gm_write"] += n * BITS[buf.dtype] / 8

    def write_vec(self, name: str, arr: np.ndarray) -> None:
        buf = self.gm.bufs[name]
        from .dtypes import cast

        buf.arr[...] = cast(arr, buf.dtype) if buf.dtype in ("fp32", "bf16", "fp16") else arr
        self.tot["gm_write"] += buf.arr.size * BITS[buf.dtype] / 8

    def tile(self, name: str, rows, cols, idx: int | None = None) -> np.ndarray:
        """Bring a tile of ``name`` into L1; returns a float32 view."""
        key = (name, idx, rows[0], rows[1], cols[0], cols[1])
        hit = self.l1.get(key)
        if hit is not None:
            self.tot["l1_hits"] += 1
            return hit.arr
        buf = self.gm.bufs[name]
        src = buf.arr if idx is None else buf.arr[idx]
        view = src[rows[0]:rows[1], cols[0]:cols[1]]
        size = int(view.size * BITS[buf.dtype] / 8)
        self.tot["gm_read"] += size
        self.l1.put(key, view, size)
        self.tot["l1_misses"] += 1
        return view

    # -- compute -----------------------------------------------------------
    def read_tensor(self, name: str) -> np.ndarray:
        """Stream a whole weight tensor once (charged at the buffer dtype)."""
        buf = self.gm.bufs[name]
        self.tot["gm_read"] += buf.arr.size * BITS[buf.dtype] / 8
        return buf.arr.astype(np.float32)

    def note_vec(self, n_elements: float, ops_per_element: float = 1.0) -> None:
        self.tot["vec_cycles"] += n_elements * ops_per_element / self.hw.vector_lanes_fp32

    def read_tensor(self, name: str) -> np.ndarray:
        """Stream a whole weight tensor once (charged at the buffer dtype)."""
        buf = self.gm.bufs[name]
        self.tot["gm_read"] += buf.arr.size * BITS[buf.dtype] / 8
        return buf.arr.astype(np.float32)

    def read_row(self, name: str, idx: int) -> np.ndarray:
        buf = self.gm.bufs[name]
        row = buf.arr[idx]
        self.tot["gm_read"] += row.size * BITS[buf.dtype] / 8
        return row

    def note_cube(self, m: int, n: int, k: int) -> None:
        self.tot["cube_cycles"] += _ceil_div(m, 16) * _ceil_div(n, 16) * _ceil_div(k, 16)

    def check_tile(self, baseM: int, baseN: int, dtype: str = "bf16") -> None:
        """Raise when a tile plan cannot be resident in L1 / L0C."""
        a = baseM * baseN * BITS[dtype] / 8
        if baseM * baseN * 4 > self.hw.l0c_bytes:
            raise ValueError(f"L0C overflow: {baseM}x{baseN} fp32 accumulator")
        need = 2 * a
        if need > self.hw.l1_bytes:
            raise ValueError(f"L1 overflow: tiles need {need:.0f} B, have {self.hw.l1_bytes} B")

    def gemm(self, a, b, baseM=16, baseN=128, baseK=256, out: str | None = None,
             a_idx: int | None = None, b_idx: int | None = None):
        """C[m,n] = A[m,k] @ B[k,n] with the davinci triple tile loop.

        ``a`` and ``b`` are either a global buffer name (bytes are charged) or a
        numpy array already resident in L1/UB (bytes are not charged). That
        distinction is what makes kernel fusion visible in the traffic counts:
        a fused kernel hands the normalised activation over in a register tile,
        an unfused one has to write it to global memory first.
        ``a_idx`` / ``b_idx`` select a leading batch index (per-head and
        per-expert weight tensors).
        """
        Aarr, a_name = self._resolve(a, a_idx)
        Barr, b_name = self._resolve(b, b_idx)
        M, K = Aarr.shape
        K2, N = Barr.shape
        assert K == K2, (a, b, Aarr.shape, Barr.shape)
        C = np.zeros((M, N), np.float32)
        mtiles = range(0, M, baseM)
        ntiles = range(0, N, baseN)
        ktiles = range(0, K, baseK)

        def _one(m0, n0, k0):
            m1, n1, k1 = min(m0 + baseM, M), min(n0 + baseN, N), min(k0 + baseK, K)
            if a_name is None:
                At = Aarr[m0:m1, k0:k1]
            else:
                At = self.tile(a_name, (m0, m1), (k0, k1), idx=a_idx)
            if b_name is None:
                Bt = Barr[k0:k1, n0:n1]
            else:
                Bt = self.tile(b_name, (k0, k1), (n0, n1), idx=b_idx)
            if self.fast:
                C[m0:m1, n0:n1] += 0.0
            else:
                C[m0:m1, n0:n1] += At @ Bt
            self.note_cube(m1 - m0, n1 - n0, k1 - k0)

        if self.tile_order == "nmk":
            # weight-stationary: one weight tile serves every M tile before it
            # is evicted, which is what keeps a batched decode from re-reading
            # the whole matrix once per activation tile.
            for n0 in ntiles:
                for k0 in ktiles:
                    for m0 in mtiles:
                        _one(m0, n0, k0)
        else:
            for m0 in mtiles:
                for k0 in ktiles:
                    for n0 in ntiles:
                        _one(m0, n0, k0)
        if out:
            self.write_vec(out, C)
        return C

    def _resolve(self, x, idx):
        if isinstance(x, str):
            return (self.gm.bufs[x].arr if idx is None else self.gm.bufs[x].arr[idx]), x
        return np.asarray(x, np.float32), None

    def gemm3(self, a: str, b: str, baseM=16, baseN=64, baseK=256):
        """Batched C[h] = A[h] @ B[h] for A[d,k,H] and B[k,n,H]."""
        A, B = self.gm.bufs[a], self.gm.bufs[b]
        D, K, H = A.shape
        _, N, H2 = B.shape
        assert K == _ and H == H2
        C = np.zeros((D, N, H), np.float32)
        for h in range(H):
            for m0 in range(0, D, baseM):
                m1 = min(m0 + baseM, D)
                for k0 in range(0, K, baseK):
                    k1 = min(k0 + baseK, K)
                    At = self.tile(a, (m0, m1), (k0, k1), idx=h)
                    for n0 in range(0, N, baseN):
                        n1 = min(n0 + baseN, N)
                        Bt = self.tile(b, (k0, k1), (n0, n1), idx=h)
                        C[m0:m1, n0:n1, h] += At @ Bt
                        self.note_cube(m1 - m0, n1 - n0, k1 - k0)
        return C

    def matmul_vec(self, a: str, b: str, baseM=16, baseN=128, baseK=256):
        """GEMV-shaped product of a [M,K] activation with a [K,N] weight."""
        return self.gemm(a, b, baseM=baseM, baseN=baseN, baseK=baseK)

    # -- arithmetic that the schedule does not depend on ------------------
    def mm(self, spec: str, shape, *ops):
        """einsum, or right-shaped zeros when only the schedule matters.

        ``fast`` runs keep every tile move, cache read and cycle count and drop
        only the multiply-adds, which is what lets the 671 B-parameter
        configurations be swept on a laptop.
        """
        if self.fast:
            return np.zeros(shape, np.float32)
        return np.einsum(spec, *ops)

    def matmul(self, a, b, shape):
        if self.fast:
            return np.zeros(shape, np.float32)
        return a @ b

    def convert_nz(self, name: str, n_elements: int | None = None) -> None:
        """Charge the ND -> NZ rewrite of a weight (bytes + vector cycles)."""
        buf = self.gm.bufs[name]
        n = buf.arr.size if n_elements is None else n_elements
        self.tot["nz_bytes"] += n * BITS[buf.dtype] / 8
        self.tot["gm_read"] += n * BITS[buf.dtype] / 8
        self.tot["gm_write"] += n * BITS[buf.dtype] / 8
        self.note_vec(n, ops_per_element=2.0)

    def nz_bytes(self, x: np.ndarray) -> np.ndarray:
        return to_nz(x)

    # -- kernel boundary ---------------------------------------------------
    @contextmanager
    def kernel(self, name: str, cores: int = 1, overlap: bool = True):
        snap = Counter(self.tot)
        self.l1.reset_stats()
        self.tot["launches"] += 1
        yield self
        d = self.tot - snap
        hw = self.hw
        gm_bytes = d["gm_read"] + d["gm_write"]
        t_dma = gm_bytes / hw.hbm_bytes_per_s
        t_cube = d["cube_cycles"] / (hw.clock_ghz * 1e9 * cores)
        t_vec = d["vec_cycles"] / (hw.clock_ghz * 1e9 * cores)
        body = max(t_dma, t_cube + t_vec) if overlap else (t_dma + t_cube + t_vec)
        stat = KernelStat(
            name=name,
            cores=cores,
            gm_read=d["gm_read"],
            gm_write=d["gm_write"],
            cube_cycles=d["cube_cycles"],
            vec_cycles=d["vec_cycles"],
            l1_hits=d["l1_hits"],
            l1_misses=d["l1_misses"],
            nz_bytes=d["nz_bytes"],
            launches=d["launches"],
            time_us=(body * 1e6) + hw.launch_overhead_us,
            t_dma_us=t_dma * 1e6,
            t_cube_us=t_cube * 1e6,
            t_vec_us=t_vec * 1e6,
            overlap=overlap,
        )
        self.kernels.append(stat)

    # -- reporting ---------------------------------------------------------
    def total_time_us(self, skip_launch: bool = False) -> float:
        if skip_launch:
            return sum(k.time_us - self.hw.launch_overhead_us for k in self.kernels)
        return sum(k.time_us for k in self.kernels)

    def breakdown(self) -> list[dict]:
        return [k.as_dict() for k in self.kernels]

    def reset(self, keep_buffers: bool = False) -> None:
        self.kernels.clear()
        self.tot = Counter()
        self.l1.clear()
        if not keep_buffers:
            self.gm.bufs.clear()

    def summary(self) -> dict:
        return {
            "hw": self.hw.summary(),
            "n_kernels": len(self.kernels),
            "total_us": self.total_time_us(),
            "gm_bytes": sum(k.gm_bytes for k in self.kernels),
            "cube_cycles": sum(k.cube_cycles for k in self.kernels),
            "vec_cycles": sum(k.vec_cycles for k in self.kernels),
        }
