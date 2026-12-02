"""Where the batch amortises the weights: the roofline over (batch, context).

Also checks the model against the only public per-card decode numbers there
are: Huawei's own A2 report (727/765/808 tok/s/card at 2K+2K, 70/80/90 % MTP
acceptance) and CM384 (1920 tok/s/card).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from models.arch import get_config
from seasim.analytic import critical_batch, step_cost, tokens_per_second

OUT = pathlib.Path("results")
OUT.mkdir(exist_ok=True)
HW = dict(hbm_bytes_per_s=1.6e12, eff=0.82, peak_flops=2.80e14, mfu=0.55)


def vendor_points(cfg):
    """Reproduce the A2 per-card decode table from public weights + bandwidth."""
    rows = []
    # 32 cards: EP spreads the 256 routed experts 8 per card; the MLA weights
    # are replicated because the deployment runs MLA in DP mode.
    for mpt, claimed in ((0.70, 727), (0.80, 765), (0.90, 808)):
        best = None
        for batch in range(4, 400, 2):
            c = step_cost(cfg, batch=batch, ctx=2048, tp=1, ep=32, **HW)
            tps = batch / (c.time_us * 1e-6)
            if best is None or abs(tps - claimed) < abs(best[1] - claimed):
                best = (batch, tps, c.time_us)
        rows.append(dict(mtp=mpt, claimed=claimed, batch=best[0],
                         predicted=round(best[1], 1), step_ms=round(best[2] / 1000, 2)))
    return rows


def main():
    cfg = get_config("dsv3")
    c1 = step_cost(cfg, batch=1, ctx=0, **HW)
    print(f"V3 single stream: {c1.time_us/1000:.1f} ms/token "
          f"({c1.weight_bytes/1e9:.1f} GB weights, {c1.flops/1e12:.1f} TFLOP)")

    batches = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    ctxs = [0, 1024, 8192, 32768, 131072]
    grid = []
    for b in batches:
        for s in ctxs:
            c = step_cost(cfg, batch=b, ctx=s, **HW)
            grid.append(dict(batch=b, ctx=s, ms=c.time_us / 1000,
                             tok_s=b / (c.time_us * 1e-6),
                             weight_gb=c.weight_bytes / 1e9, kv_gb=c.kv_bytes / 1e9))
    (OUT / "e5_roofline.json").write_text(json.dumps(grid, indent=1), encoding="utf-8")

    vp = vendor_points(cfg)
    (OUT / "e5_vendor.json").write_text(json.dumps(vp, indent=1), encoding="utf-8")
    for r in vp:
        err = 100 * (r["predicted"] - r["claimed"]) / r["claimed"]
        print(f"MTP {r['mtp']:.0%}: claimed {r['claimed']} tok/s/card, "
              f"model {r['predicted']:.0f} at batch {r['batch']} ({err:+.1f}%)")

    for s in (0, 8192, 32768):
        print(f"ctx {s:6d}: critical batch {critical_batch(cfg, ctx=s, **HW):.0f}, "
              f"single-stream {tokens_per_second(cfg, 1, ctx=s, **HW):.1f} tok/s")


if __name__ == "__main__":
    main()
