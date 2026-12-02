"""seasim: a schedule-level emulator for Ascend-style decode kernels.

The package does three things that a GPU-style simulator would not:

* every tensor sits in global memory at a declared storage dtype, so a bf16
  store really rounds and a bf16 read really moves two bytes per element;
* every tile move goes through an L1 model with an explicit capacity, so a
  tiling that does not fit is *observed* to re-read from HBM;
* every kernel is timed by a roofline over the bytes and cycles it issued.
"""

from .dtypes import BITS, bf16_round, cast, nbytes
from .hw import Hardware
from .mem import Buffer, GlobalMemory, L1Cache, to_nz, from_nz
from .ops import Ctx, KernelStat

__all__ = [
    "BITS",
    "bf16_round",
    "cast",
    "nbytes",
    "Hardware",
    "Buffer",
    "GlobalMemory",
    "L1Cache",
    "to_nz",
    "from_nz",
    "Ctx",
    "KernelStat",
]
