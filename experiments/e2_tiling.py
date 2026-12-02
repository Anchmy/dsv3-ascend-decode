"""E2: the tile loop. How many times a weight tile is re-read from HBM.

Isolated from the model on purpose: one 7168x2048 bf16 matrix, one activation
block of M rows, and the question of whether the M tiles reuse the weight tile
that is already in L1.
"""

from __future__ import annotations

import csv
import pathlib

import numpy as np

from seasim.hw import Hardware
from seasim.ops import Ctx

OUT = pathlib.Path("results")
OUT.mkdir(exist_ok=True)

K_DIM, N_DIM = 7168, 2048
IDEAL = K_DIM * N_DIM * 2


def one(hw, M, baseN, baseK, order, baseM=16, cores=20):
    c = Ctx(hw)
    c.tile_order = order
    c.fast = True
    c.alloc("w", np.broadcast_to(np.zeros(1, np.float32), (K_DIM, N_DIM)), "bf16")
    a = np.zeros((M, K_DIM), np.float32)
    with c.kernel("gemm", cores=cores):
        c.gemm(a, "w", baseM=baseM, baseN=baseN, baseK=baseK)
    return c.total_time_us(), c.tot["gm_read"]


def main():
    hw = Hardware.load("configs/ascend910b4.json")
    rows = []
    for M in (1, 8, 16, 32, 64, 128, 256):
        for baseN, baseK in ((128, 256), (256, 256), (256, 512), (512, 512), (128, 1024)):
            for order in ("mnk", "nmk"):
                us, rd = one(hw, M, baseN, baseK, order)
                rows.append(dict(M=M, baseN=baseN, baseK=baseK, order=order,
                                 ms=round(us / 1000, 4), weight_gb=round(rd / 1e9, 4),
                                 amplification=round(rd / IDEAL, 3),
                                 l1_kb=round((baseK * (16 + baseN) * 2) / 1024, 1)))
    with open(OUT / "e2_tiling.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["baseN"] == 256 and r["baseK"] == 512:
            print(f"M={r['M']:4d} {r['order']} amp {r['amplification']:.2f}x "
                  f"{r['ms']:.3f} ms")
    worst = max(rows, key=lambda r: r["amplification"])
    print(f"worst {worst}")


if __name__ == "__main__":
    main()
