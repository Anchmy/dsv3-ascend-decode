# Which Knobs Pay? A Schedule-Level Study of DeepSeek MLA and MoE Decode on Ascend 910B

Code and data for the DASE7506 final project (Liu Yihang, 3036801864).
Paper: [`paper/main.pdf`](paper/main.pdf). All emulator tables and figures run
on a CPU; the optional Ascend numerical checks are documented separately.

The project asks which design choices of a DeepSeek-V3 decode step actually
change its cost on a 910B-class NPU. It answers with a schedule-faithful
emulator (`seasim`) that issues the same tile moves, L1 evictions and
cube/vector cycles as the Ascend C kernel it mirrors, plus an analytic roofline
used for an inverse deployment-shape consistency check against public throughput.

## Headline results

| claim | number | where |
| --- | --- | --- |
| emulator vs NumPy reference, fp32 | max rel. error `5.4e-7`, all three dataflows | `tests/test_parity.py` |
| fast vs arithmetic accounting | identical byte/cycle/time ledgers over 72 kernels | `tests/test_parity.py::test_fast_accounting` |
| inverse public-throughput check (727/765/808 tok/s/card) | implied batches **18/20/20**; MTP is not modeled, so this is not independent hardware validation | `experiments/e5_analytic.py` |
| DeepSeek-V3, one emulated step at batch 1 | **55.0 ms** and **69.8 GB** of weights (71.4 GB traffic at 4K) | `experiments/e1_plans.py`, `e6_breakdown.py` |
| traffic split at 4K | MoE experts 46.0 GB (65 %), MLA scan 16.7 GB, projections 6.5 GB | `experiments/e6_breakdown.py` |
| knobs that pay, at 4K | latent dataflow +4.6 %, int8 **-49 %**, int4 **-74 %** | `experiments/e4_knobs.py` |
| knobs that do not | fusion +0.7 %, tile pair 0.0 %, loop order 0.0 %, KV split +0.7..1.1 % | `experiments/e4_knobs.py` |
| loop order at batch 256 | **12.4x** (16.0x weight re-reads vs 1.00x) | `experiments/e2_tiling.py` |
| split-KV with fp16 partials | logit error unchanged (0.0361 vs 0.0365), top-1 96.9 % | `experiments/e3_numerics.py` |
| the same study on a transcribed 950 | 2.15x faster, byte ratios stable, latent recompute +4.6 % to +17.9 % | `experiments/e7_transfer.py` |

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python reproduce.py            # full pipeline, including the 126-run sweep
python reproduce.py --quick    # measured 475 s on the test laptop; skips that sweep
```

`reproduce.py` runs the parity test, all enabled experiments, and the table and
figure builders in order, and fails loudly if any of them does not exit zero. It needs
no network access and no data download: model configurations are in
`configs/models.json` and all weights are randomly initialised from a fixed
seed, because the paper measures bytes and cycles, not accuracy of a trained
model.

Single pieces:

```bash
PYTHONPATH=. python tests/test_parity.py        # 1.0 s in the clean-clone run
PYTHONPATH=. python experiments/e5_analytic.py  # 0.3 s  -> results/e5_vendor.json
PYTHONPATH=. python experiments/e6_breakdown.py # 41 s   -> results/e6_breakdown.json
PYTHONPATH=. python experiments/e4_knobs.py     # 216 s  -> results/e4_knobs.csv
PYTHONPATH=. python experiments/e1_plans.py     # full 126-run sweep -> results/e1_plans.csv
```

`PYTHONPATH=.` is needed because every script imports `seasim`, `models` and
`kernels` from the repository root. On Windows use `set PYTHONPATH=.` in cmd.

## What each script writes

| script | output | used for |
| --- | --- | --- |
| `tests/test_parity.py` | stdout | §III-C, the 5e-7 parity claim |
| `experiments/e5_analytic.py` | `results/e5_vendor.json`, `results/e5_roofline.json` | Table I, Fig. 1, §IV-A |
| `experiments/e6_breakdown.py` | `results/e6_breakdown.json` | Fig. 2, §IV-B, §V |
| `experiments/e1_plans.py` | `results/e1_plans.csv` | Table II, Fig. 3, §IV-B |
| `experiments/e4_knobs.py` | `results/e4_knobs.csv` | Table III, §IV-C |
| `experiments/e2_tiling.py` | `results/e2_tiling.csv` | Fig. 4, §IV-D |
| `experiments/e3_numerics.py` | `results/e3_numerics.csv`, `.json` | Table IV, §IV-E |
| `experiments/e7_transfer.py` | `results/e7_transfer.csv` | Table V, §IV-F |
| `experiments/make_tables.py` | `paper/tables/*.tex` | every table |
| `experiments/make_figures.py` | `paper/figs/*.pdf` | every figure |

To rebuild the PDF (needs a TeX distribution with IEEEtran):

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Layout

```
configs/        models.json (V2-Lite, V2, V3, 4-layer surrogate), ascend910b4.json,
                ascend950.json (transcribed from DeepGEMM-Ascend's heuristic)
models/         arch.py (configs, weight shapes), reference.py (NumPy ground truth),
                weights.py (lazy weight allocator for the 671 B configuration)
seasim/         hw.py, mem.py (L1 + NZ layouts), ops.py (kernel ledger, gemm), analytic.py
kernels/emulated/  plan.py (the design space), decode.py (the decode kernels)
tests/          test_parity.py
experiments/    e1..e7, make_tables.py, make_figures.py
ascend_c/       Ascend C kernels and optional 910B2C numerical checks
paper/          main.tex, refs.bib, figs/, tables/
results/        generated CSVs and JSON; results/pages/ are PDF page renders
```

## Requirements

Python 3.12, `numpy 2.5.3`, `matplotlib 3.11.2` (`pymupdf 1.28.2` only to render
page previews). No GPU, no NPU, no PyTorch. Peak RAM about 1 GB: the
671 B-parameter configuration is never materialised, its weights are zero-stride
broadcast views whose shapes and dtypes drive the byte and cycle accounting
(`models/weights.py`).

## Running it on real hardware

`docs/ascend_bringup.md` is a checklist for renting a single 910B and verifying CANN;
`docs/ascendc_compile_report.md` records the initial CANN 9.2.1 layout and API
failures. `docs/ascendc_hardware_report.md` records the subsequent successful
910B2C numerical runs. The hardware path is optional: no NPU is needed to
reproduce the paper's emulator tables and figures.

## The Ascend C sources

`ascend_c/` holds `fused_mla_decode.cpp`, `mla_scan_absorbed.cpp` and
`moe_ffn_fused.cpp`, mirroring the emulator schedules. On 2026-12-08 the fused
MoE kernel was compiled with CANN 9.2.1 and executed on an Ascend 910B2C. Its
small deterministic test (`D=64`, eight experts, top-2, intermediate 64) passed
three times with `sync=0` and `maxerr=0` against the BF16 CPU reference; the
full V3-shaped device library also compiled. The two MLA kernels remain
compile-only. See `docs/ascendc_hardware_report.md` and `results/hardware/`
for exact commands and logs. Every timing in the paper still comes from
`seasim` and the analytic model, not from a hardware benchmark.

## Licence and attribution

Course project code, written for DASE7506. The DeepSeek configurations follow
the published model cards; the Ascend numbers are the published 300I A2
specification and the May 2025 deployment report, both cited in the paper.
The BF16 micro-sample adapts the Ascend samples project and retains its Huawei
CANN licence headers; see `ascend_c/examples/bf16_matmul/README.md`.
