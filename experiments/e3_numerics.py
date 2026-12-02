"""E3: what the three MLA dataflows and the split-KV merge cost in accuracy.

Everything here is real arithmetic against the fp32 reference on the small
configuration, where the whole vocabulary is small enough to compare logits
element by element.
"""

from __future__ import annotations

import csv
import json
import pathlib

import numpy as np

from kernels.emulated import decode as K
from kernels.emulated.plan import Plan
from models.arch import get_config
from models.reference import teacher_forced_logits
from models.weights import build_weights
from seasim.hw import Hardware
from seasim.ops import Ctx

OUT = pathlib.Path("results")
OUT.mkdir(exist_ok=True)
TOKENS = [7, 19, 3, 41, 11, 29, 5, 37, 13, 2, 23, 31, 17, 43, 7, 19,
          3, 41, 11, 29, 5, 37, 13, 2, 23, 31, 17, 43, 7, 19, 3, 41]


def main():
    cfg = get_config("surrogate")
    hw = Hardware.load("configs/ascend910b4.json")
    W = build_weights(cfg, "fp32", seed=3)
    ref = teacher_forced_logits(cfg, W, TOKENS)
    ref_std = float(ref.std())
    ref_top = ref.argmax(axis=1)
    print(f"reference logits {ref.shape}, std {ref_std:.3f}")

    rows = []
    for mode in ("absorbed", "latent", "materialized"):
        for split in (1, 2, 4, 8):
            for pdt in ("fp32", "fp16"):
                if pdt == "fp16" and split == 1:
                    continue  # no merge, nothing to round
                for cdt in ("bf16", "fp16"):
                    plan = Plan(mode=mode, split_kv=split, partial_dtype=pdt,
                                cache_dtype=cdt, cores=20)
                    ctx = Ctx(hw)
                    K.alloc_model(ctx, cfg, W, plan, capacity=len(TOKENS))
                    out = []
                    for pos, tok in enumerate(TOKENS):
                        out.append(np.asarray(K.step(ctx, cfg, W, tok, pos, plan)).ravel())
                    logits = np.stack(out)
                    err = np.abs(logits - ref).max() / ref_std
                    top1 = float((logits.argmax(axis=1) == ref_top).mean())
                    rows.append(dict(mode=mode, split=split, partial=pdt, cache=cdt,
                                     rel_err=round(float(err), 5), top1=round(top1, 4),
                                     ms=round(ctx.total_time_us() / 1000 / len(TOKENS), 3)))
                    print(f"{mode:12s} split{split} {pdt:4s} {cdt:4s} "
                          f"err {err:.4f}  top1 {top1:.3f}", flush=True)
    with open(OUT / "e3_numerics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(OUT / "e3_numerics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
