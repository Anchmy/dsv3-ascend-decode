# Ascend 910B2C execution report

Date: 2026-12-08 (Asia/Shanghai)
Hardware: one Ascend 910B2C, exposed as NPU device 10
Software: CANN 9.2.1, `bisheng` / clang 15.0.5, generated Ascend C CMake launcher
Scope: numerical bring-up of the fused MoE decode kernel; not a throughput benchmark

## Evidence files

- [`environment_910b2.txt`](../results/hardware/environment_910b2.txt): hostname, OS, `npu-smi`, and compiler version.
- [`moe_ffn_910b2.log`](../results/hardware/moe_ffn_910b2.log): three consecutive runs of the final cleaned host/kernel.
- [`bf16_matmul_910b2.log`](../results/hardware/bf16_matmul_910b2.log): independent BF16 Matmul launch and NumPy check.

## Final result

The smoke shape is `D=64`, eight routed experts, top-2, intermediate 64, plus a
shared expert. The host constructs BF16 tensors from fixed random seeds and
computes a CPU reference with FP32 accumulation and BF16 rounding at the GEMM
input boundaries and final residual store.

Three fresh-process executions produced:

```text
MOE_CONFIG D=64 E=8 I=64 topk=2 routerCores=1 gateCores=1
MOE_FFN sync=0 selected=4,3, maxerr=0.00000000 got0=-0.01519775 want0=-0.01519775 got1=0.10400391 want1=0.10400391
RUN1=0
MOE_CONFIG D=64 E=8 I=64 topk=2 routerCores=1 gateCores=1
MOE_FFN sync=0 selected=4,3, maxerr=0.00000000 got0=-0.01519775 want0=-0.01519775 got1=0.10400391 want1=0.10400391
RUN2=0
MOE_CONFIG D=64 E=8 I=64 topk=2 routerCores=1 gateCores=1
MOE_FFN sync=0 selected=4,3, maxerr=0.00000000 got0=-0.01519775 want0=-0.01519775 got1=0.10400391 want1=0.10400391
RUN3=0
```

The same kernel also compiled with the DeepSeek-V3 dimensions (`D=7168`, 256
experts, top-8, intermediate 2048). That build establishes device-code and
memory-budget compilation only; no full-size numerical or timing run is claimed.
The two MLA sources remain compile-only.

## Numerical localisation sequence

The hardware work was driven by observable intermediate tensors rather than by
comparing only the final output:

1. An official FP16 Matmul sample first passed (`512 x 1024 x 512`, maximum
   error `5.96e-7`), establishing CANN's generated launcher as the reference.
2. A BF16 M=1, N=K=16 adaptation passed with maximum error
   `1.1920928955078125e-07`.
3. Apparent MoE registration hangs were traced to missing `Matmul.End()` calls:
   the KFC AIC server waits for all registered clients. Adding the complete
   lifecycle made the kernel synchronize.
4. Router output initially read as zeros. The GM `IterateAll` call needed its
   `waitIterateAll=true` path before the result was consumed.
5. Scalar UB top-k replaced a vector mask/select sequence and then selected the
   same experts as the CPU (`4,3`).
6. Gate/up values were alive but the staged A operand contained original h
   instead of RMSNorm(h). Reading the staged BF16 buffer directly exposed this;
   explicit pipeline barriers around Cast and UB-to-GM copies fixed it.
7. The residual remained unchanged even in a y=1 unit test. An independent
   `h+1` test passed only after `CACHELINE_OUT` maintenance made the atomically
   written y visible to the core performing the residual load.
8. After the dependency fixes, staged A, gate, up and SwiGLU tensors matched the
   CPU printouts; the final BF16 output then matched exactly in three runs.

These observations explain the barriers and cache operations in the delivered
source. They are functional dependencies, not performance tuning knobs.

## Reproduction

Use the commands in [`ascend_c/README.md`](../ascend_c/README.md). A fresh CMake
build directory is recommended after every device-source change because the
tested CANN object-merge step can otherwise process an old object twice.

The paper's tables and plots remain CPU-reproducible emulator results. This NPU
report adds implementation validation and does not replace those measurements
with unmeasured hardware throughput.
