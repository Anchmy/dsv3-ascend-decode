"""E7: does the verdict transfer to the 950 generation?

Re-runs the DeepSeek-V3 step on two hardware descriptions that differ only in
transcribed parameters (core count, clock, HBM rate, L0C and UB sizes), and
compares the dataflow ranking, the weight-width saving and the fusion share.

The 950 numbers in configs/ascend950.json come from the vendor heuristic in
deepseek-ai/DeepGEMM-Ascend; nothing here is measured on hardware.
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

HWS = ["configs/ascend910b4.json", "configs/ascend950.json"]
MODE = ["absorbed", "latent", "materialized"]
CTX = [0, 4096, 32768]


def run(cfg, hw, plan, ctx_len):
    W = build_weights(cfg, plan.weight_dtype, fast=plan.fast)
    c = Ctx(hw)
    K.alloc_model(c, cfg, W, plan, capacity=ctx_len + 1)
    c.reset(keep_buffers=True)
    K.step(c, cfg, W, 7, ctx_len, plan)
    return c.total_time_us(), c.tot["gm_read"] + c.tot["gm_write"]


def main():
    cfg = get_config("dsv3")
    out = []
    for path in HWS:
        hw = Hardware.load(path)
        for mode in MODE:
            for wdt in ("bf16", "int8"):
                if wdt == "int8" and mode != "absorbed":
                    continue
                for s in CTX:
                    plan = Plan(mode=mode, weight_dtype=wdt, fast=True,
                                cores=hw.ai_cores)
                    us, gm = run(cfg, hw, plan, s)
                    out.append(dict(hw=hw.name, mode=mode, wdtype=wdt, ctx=s,
                                    ms=round(us / 1000, 3),
                                    gm_gb=round(gm / 1e9, 2)))
                    print(f"{hw.name:12s} {mode:12s} {wdt:5s} s={s:5d} "
                          f"{us/1000:7.2f} ms  {gm/1e9:6.1f} GB", flush=True)
        # fusion, at 4K, bf16 absorbed
        for fused in (True, False):
            plan = Plan(mode="absorbed", fused=fused, fast=True, cores=hw.ai_cores)
            us, gm = run(cfg, hw, plan, 4096)
            out.append(dict(hw=hw.name, mode="fused" if fused else "unfused",
                            wdtype="bf16", ctx=4096, ms=round(us / 1000, 3),
                            gm_gb=round(gm / 1e9, 2)))
            print(f"{hw.name:12s} {'fused' if fused else 'unfused':12s} bf16  "
                  f"s= 4096 {us/1000:7.2f} ms  {gm/1e9:6.1f} GB", flush=True)

    with open(OUT / "e7_transfer.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
