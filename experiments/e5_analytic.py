"""Roofline over batch/context and an inverse public-throughput check.

The public A2 report gives 727/765/808 tok/s/card at 70/80/90 % MTP acceptance.
This model has no MTP draft/acceptance kernel, so those values are NOT predicted.
For each reported throughput we solve for the per-card batch that would make the
byte model agree. The batches are a deployment-shape consistency check, not
independent hardware validation or a fitted error metric.
"""

from __future__ import annotations

import json
import pathlib

from models.arch import get_config
from seasim.analytic import critical_batch, step_cost, tokens_per_second

OUT = pathlib.Path("results")
OUT.mkdir(exist_ok=True)
# Fixed modeling assumptions, not measurements from the emulator or NPU.
HW = dict(hbm_bytes_per_s=1.6e12, eff=0.82, peak_flops=2.80e14, mfu=0.55)


def vendor_points(cfg):
    """Invert public throughput to an implied batch; do not claim prediction."""
    rows = []
    # Assumed deployment shape: EP=32 (8 routed experts per card), MLA weights
    # replicated (TP=1). MTP acceptance is deliberately not a model input.
    for mpt, claimed in ((0.70, 727), (0.80, 765), (0.90, 808)):
        best = None
        for batch in range(4, 400, 2):
            c = step_cost(cfg, batch=batch, ctx=2048, tp=1, ep=32, **HW)
            tps = batch / (c.time_us * 1e-6)
            if best is None or abs(tps - claimed) < abs(best[1] - claimed):
                best = (batch, tps, c.time_us)
        rows.append(dict(mtp=mpt, claimed=claimed, batch=best[0],
                         implied_batch=best[0], predicted=round(best[1], 1),
                         step_ms=round(best[2] / 1000, 2),
                         interpretation="inverse batch solve; not an independent prediction"))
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
    (OUT / "e5_roofline.json").write_text(json.dumps(grid, indent=1), encoding="utf-8", newline="\n")

    vp = vendor_points(cfg)
    (OUT / "e5_vendor.json").write_text(json.dumps(vp, indent=1), encoding="utf-8", newline="\n")
    for r in vp:
        print(f"MTP {r['mtp']:.0%} (not modeled): reported {r['claimed']} tok/s/card; "
              f"implied batch {r['implied_batch']}; model at that point "
              f"{r['predicted']:.0f} tok/s/card, {r['step_ms']:.1f} ms/step")

    for s in (0, 8192, 32768):
        print(f"ctx {s:6d}: critical batch {critical_batch(cfg, ctx=s, **HW):.0f}, "
              f"single-stream {tokens_per_second(cfg, 1, ctx=s, **HW):.1f} tok/s")


if __name__ == "__main__":
    main()
