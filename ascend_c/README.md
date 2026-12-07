# Ascend C kernels and hardware checks

This directory mirrors the schedules in `kernels/emulated/` with Ascend C source.
The emulator remains the source of every timing and bandwidth number in the paper.
The hardware checks below validate compilation and numerical behaviour; they are
not a latency benchmark of a full DeepSeek-V3 model.

## Verification status (2026-12-08)

| Source | CANN 9.2.1 / Ascend 910B2C status |
| --- | --- |
| `moe_ffn_fused.cpp` + `host/moe_ffn_check.cpp` | Small configuration executed on an NPU three times: `sync=0`, selected experts `4,3`, `maxerr=0.00000000` against the BF16 CPU reference |
| `moe_ffn_fused.cpp` at V3 shapes | Device-library build passed with `D=7168`, 256 experts, top-8, intermediate 2048; the full-size host test was not executed |
| `fused_mla_decode.cpp`, `mla_scan_absorbed.cpp` | Earlier device-object compilation only; no generated host launcher or numerical hardware run |
| `examples/bf16_matmul/` | Official-style generated launcher executed on the NPU: M=1, N=K=16, `maxerr=1.1920928955078125e-07` |

Raw logs are in `../results/hardware/`. The MoE smoke configuration is
`D=64`, eight routed experts, top-2, intermediate 64, and one shared expert.
It includes RMSNorm, router, scalar top-k, routed and shared SwiGLU experts,
atomic FP32 reduction and the residual BF16 store. `maxerr=0` means that the
final BF16 tensor equals the reference for this deterministic input; it is not
a claim of exact real arithmetic or full-model accuracy.

## Build and run the MoE smoke test

Tested with `/usr/local/Ascend/cann-9.2.1`, `bisheng`/clang 15.0.5 and an
Ascend 910B2C. Run on a machine with an NPU attached:

```bash
cd ascend_c
export CANN=/usr/local/Ascend/cann-9.2.1
cmake -S . -B build-smoke \
  -DRUN_MODE=npu -DSOC_VERSION=Ascend910B2 \
  -DASCEND_CANN_PACKAGE_PATH="$CANN" \
  -DMOE_SMOKE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-smoke -j2
cd build-smoke
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
./moe_ffn_check
```

Expected final line:

```text
MOE_FFN sync=0 selected=4,3, maxerr=0.00000000 got0=-0.01519775 want0=-0.01519775 got1=0.10400391 want1=0.10400391
```

The host generates tiling with `MultiCoreMatmulTiling`, allocates the workspace
reported by `PlatformAscendC::GetLibApiWorkSpaceSize()`, and launches through
CANN's generated `ACLRT_LAUNCH_KERNEL` stub.

## Compile the full DeepSeek-V3 shapes

This builds the device library only. It deliberately omits the smoke host,
whose small CPU reference and allocations are not a full-model runner.

```bash
cd ascend_c
cmake -S . -B build-v3 \
  -DRUN_MODE=npu -DSOC_VERSION=Ascend910B2 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DMOE_SMOKE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-v3 -j2
```

Use a fresh build directory after changing device source. The tested CANN
object-merge step can otherwise try to link an already processed `.o` and fail
with `ld.lld: error: ... unknown file type`.

## Independent BF16 Matmul check

`examples/bf16_matmul/` is a minimal adaptation of the official Ascend Matmul
sample (see the [Ascend samples repository](https://gitee.com/ascend/samples)).
It isolates the generated host launcher, host tiling and BF16 cube operation
from the MoE kernel.

```bash
cd ascend_c/examples/bf16_matmul
cmake -S . -B build \
  -DRUN_MODE=npu -DSOC_VERSION=Ascend910B2 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1
cmake --build build -j2
export LD_LIBRARY_PATH="$PWD/build/lib:${LD_LIBRARY_PATH:-}"
./build/ascendc_kernels_bbit
python3 check.py verify
```

Expected check:

```text
BF16_MATMUL shape (1, 16) maxerr 1.1920928955078125e-07
```

## Hardware findings that the implementation preserves

1. **Use the generated launcher.** Direct `kernel<<<...>>>` launches did not
   establish the Matmul/KFC context reliably on this CANN installation.
2. **Register all Matmul objects in one variadic call.** `REGIST_MATMUL_OBJ`
   owns the AIC server and declares identifiers in the caller's scope.
3. **Every registered object reaches `End()`.** The AIC server waits for its
   clients; returning early from a diagnostic path looks like a launch hang.
4. **Synchronise intermediate GEMM output.** GM results consumed by another
   operation use `IterateAll(..., waitIterateAll=true)` followed by the required
   pipeline and cache maintenance.
5. **Do not assume a vector result is visible to `DataCopy`.** Explicit
   `PipeBarrier<PIPE_ALL>` calls separate Cast/SwiGLU from UB-to-GM staging.
   Without them, the routed GEMMs consumed the original h rather than RMSNorm(h).
6. **Maintain GM cache visibility before the residual.** Atomic expert output is
   followed by `DataCacheCleanAndInvalid<..., DcciDst::CACHELINE_OUT>` before
   core zero reloads y. Otherwise the residual can add stale zeros.

The current kernel is correctness-first: one AIV issues the routed/shared work
while both AIVs participate in the Matmul lifecycle. It does not yet exploit
parallel expert scheduling, and no hardware latency is reported.

## Relationship to the emulator

`moe_ffn_fused.cpp` corresponds to `decode.py::ffn`; the two MLA files correspond
to `attn_pre` and the absorbed attention scan. Their tile shapes, operand
residency and fusion boundaries document the emulated schedule. The emulator's
launch-overhead arithmetic is not a measurement of these source files.
