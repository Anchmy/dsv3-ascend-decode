"""E6: the per-kernel ledger of one V3 decode step, as JSON, for the figure."""

from __future__ import annotations

import json
import pathlib

from kernels.emulated import decode as K
from kernels.emulated.plan import Plan
from models.arch import get_config
from models.weights import build_weights
from seasim.hw import Hardware
from seasim.ops import Ctx

OUT = pathlib.Path("results")
OUT.mkdir(exist_ok=True)


def main():
    hw = Hardware.load("configs/ascend910b4.json")
    cfg = get_config("dsv3")
    out = {}
    for s in (0, 4096, 32768):
        for mode in ("absorbed", "materialized"):
            plan = Plan(mode=mode, fast=True, cores=20)
            W = build_weights(cfg, "bf16", fast=True)
            c = Ctx(hw)
            K.alloc_model(c, cfg, W, plan, capacity=s + 1)
            c.reset(keep_buffers=True)
            K.step(c, cfg, W, 7, s, plan)
            rows = c.breakdown()
            merged = {}
            for r in rows:
                key = r["name"]
                e = merged.setdefault(key, dict(name=key, gm=0, time_us=0.0))
                e["gm"] += r["gm_read"] + r["gm_write"]
                e["time_us"] += r["time_us"]
            out[f"{mode}@{s}"] = sorted(merged.values(),
                                        key=lambda e: -e["gm"])
    (OUT / "e6_breakdown.json").write_text(json.dumps(out, indent=1),
                                           encoding="utf-8")
    for key in ("absorbed@4096", "materialized@4096"):
        print(key)
        for e in out[key][:8]:
            print(f"   {e['name']:14s} {e['gm']/1e9:7.2f} GB "
                  f"{e['time_us']/1000:7.2f} ms")


if __name__ == "__main__":
    main()
