"""E1: the plan matrix. Mode x dtype x context, kernel-level, no arithmetic."""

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

MODELS = ["dsv3", "dsv2", "dsv2_lite"]
CTX = [0, 1024, 4096, 16384, 65536, 131072]
MODES = ["absorbed", "latent", "materialized"]
DTYPES = ["bf16", "int8", "int4"]


def run(cfg, hw, plan, ctx_len):
    W = build_weights(cfg, plan.weight_dtype, fast=plan.fast)
    c = Ctx(hw)
    K.alloc_model(c, cfg, W, plan, capacity=ctx_len + 1)
    c.reset(keep_buffers=True)
    K.step(c, cfg, W, 7, ctx_len, plan)
    rows = c.breakdown()
    return c.total_time_us(), c.tot["gm_read"] + c.tot["gm_write"], rows


def main():
    hw = Hardware.load("configs/ascend910b4.json")
    out = []
    for key in MODELS:
        cfg = get_config(key)
        for wdt in DTYPES:
            for mode in MODES:
                if wdt != "bf16" and mode != "absorbed":
                    continue
                for s in CTX:
                    plan = Plan(mode=mode, weight_dtype=wdt, fast=True, cores=20)
                    us, gm, rows = run(cfg, hw, plan, s)
                    kv = sum(r["time_us"] for r in rows if r["name"] == "mla_attn")
                    out.append(dict(model=key, mode=mode, wdtype=wdt, ctx=s,
                                    ms=round(us / 1000, 3), gm_gb=round(gm / 1e9, 2),
                                    attn_ms=round(kv / 1000, 3)))
                    print(f"{key:9s} {mode:12s} {wdt:5s} s={s:6d} "
                          f"{us/1000:7.2f} ms  {gm/1e9:6.1f} GB", flush=True)
    with open(OUT / "e1_plans.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
