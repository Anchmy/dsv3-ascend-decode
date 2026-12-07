"""
Reproduction driver for the DASE7506 project.

    python reproduce.py            # everything the paper reports (~10 min)
    python reproduce.py --quick    # skip the 126-run plan sweep (~1 min)

Every number in `paper/main.tex` comes from a file this script writes into
`results/`; `paper/tables/*.tex` and `paper/figs/*.pdf` are generated from
those files by `experiments/make_tables.py` and `experiments/make_figures.py`.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent

STEPS = [
    ("tests/test_parity.py", "fp32 parity of the emulator against the reference", True),
    ("experiments/e5_analytic.py", "vendor table + roofline (Table I, Fig. 1)", True),
    ("experiments/e6_breakdown.py", "per-kernel traffic of one V3 step (Fig. 2)", True),
    ("experiments/e4_knobs.py", "one knob at a time (Table III)", True),
    ("experiments/e2_tiling.py", "loop order vs batch (Fig. 4)", True),
    ("experiments/e3_numerics.py", "split-KV numerics (Table IV)", True),
    ("experiments/e1_plans.py", "dataflow x dtype x context sweep (Table II, Fig. 3)", False),
    ("experiments/e7_transfer.py", "the same knobs on the 950 description (Table V)", True),
    ("experiments/make_tables.py", "LaTeX tables", True),
    ("experiments/make_figures.py", "PDF figures", True),
]


def main() -> int:
    quick = "--quick" in sys.argv
    t0 = time.time()
    for script, what, in_quick in STEPS:
        if quick and not in_quick:
            print(f"skip   {script:32s} {what}")
            continue
        start = time.time()
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, script], cwd=ROOT, env=env)
        if r.returncode != 0:
            print(f"FAILED {script}")
            return r.returncode
        print(f"ok     {script:32s} {time.time() - start:6.1f}s  {what}")
    print(f"done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
