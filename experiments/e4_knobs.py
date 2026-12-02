"""E4: how much does each design knob move a V3 decode step?

One knob at a time, against a reference plan (absorbed, fused, bf16, one
KV split, 128x256 tile, mnk order).  At batch 1 only the dataflow and the
weight dtype change the number; the tile knobs are repeated from E2 at M=256
so that the table shows where they do pay.
"""

from __future__ import annotations

import csv
import pathlib

from kernels.emulated import decode as K
from kernels.emulated.plan import Plan
from models.arch import get_config
from models.weights import build_weights
from seasim.hw import Hardware
from seasim.ops import Ctx

OUT = pathlib.Path("results")
OUT.mkdir(exist_ok=True)
REF = dict(mode="absorbed", fused=True, weight_dtype="bf16", split_kv=1,
           baseM=16, baseN=128, baseK=256, tile_order="mnk", fast=True)


def run(cfg, hw, ctx_len, **over):
    plan = Plan(**{**REF, **over})
    W = build_weights(cfg, plan.weight_dtype, fast=True)
    c = Ctx(hw)
    K.alloc_model(c, cfg, W, plan, capacity=ctx_len + 1)
    c.reset(keep_buffers=True)
    K.step(c, cfg, W, 7, ctx_len, plan)
    return c.total_time_us() / 1000


def main():
    hw = Hardware.load("configs/ascend910b4.json")
    cfg = get_config("dsv3")
    rows = []
    for s in (0, 4096, 32768):
        base = run(cfg, hw, s)
        rows.append(dict(ctx=s, knob="reference", setting="absorbed/fused/bf16",
                         ms=round(base, 2), delta=0.0))
        for knob, setting, over in (
            ("dataflow", "latent", dict(mode="latent")),
            ("dataflow", "materialised", dict(mode="materialized")),
            ("fusion", "unfused", dict(fused=False)),
            ("weight dtype", "int8", dict(weight_dtype="int8")),
            ("weight dtype", "int4", dict(weight_dtype="int4")),
            ("kv split", "4", dict(split_kv=4)),
            ("kv split", "8", dict(split_kv=8)),
            ("tile", "256x512", dict(baseN=256, baseK=512)),
            ("tile order", "nmk", dict(tile_order="nmk")),
        ):
            ms = run(cfg, hw, s, **over)
            rows.append(dict(ctx=s, knob=knob, setting=setting,
                             ms=round(ms, 2),
                             delta=round(100 * (ms - base) / base, 1)))
            print(f"s={s:6d} {knob:14s} {setting:12s} {ms:7.2f} ms "
                  f"{100*(ms-base)/base:+6.1f}%", flush=True)
    with open(OUT / "e4_knobs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
