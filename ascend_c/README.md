# Ascend C reference sources for the emulated DeepSeek-V3 decode kernels

These three kernels are the Ascend C counterpart of the schedule-level emulator in
`kernels/emulated/` and `seasim/`. They exist so that a reader with an Atlas box can see
exactly which tiles, which operand residency and which fusion boundaries the emulated
kernel issues; they are not part of the study's measurement path.

Tensor shapes are the DeepSeek-V3 ones from `configs/models.json` (`real.dsv3`):
d_model 7168, q_lora_rank 1536, 128 heads, qk_nope 128, qk_rope 64, kv_lora 512,
v_head 128, 256 routed experts, top-8, moe_intermediate 2048.

## Kernel map

| File | Emulator function | Fusion | Launches before → after |
| --- | --- | --- | --- |
| `fused_mla_decode.cpp` | `decode.py::attn_pre` (and the `_qkv` / `_rope_append` halves of the unfused path) | residual add, RMSNorm, Q down+up projection, KV down projection, both RoPE rotations and the latent-cache append in one launch | 3 (`rmsnorm` + `qkv_proj` + `rope_append`) → 1 |
| `mla_scan_absorbed.cpp` | `decode.py::attention` (kernel `mla_attn`), mode `absorbed`, split_kv = P | absorbed QK over the latent cache, online softmax, split-KV partials, then the `lse_merge` combine and the `W_UV` up-projection | 1 (`attention`) → 1, plus 1 (`mla_scan_merge`) where the emulator also issues `lse_merge` |
| `moe_ffn_fused.cpp` | `decode.py::ffn` (`ffn_router` + `moe_experts`) | RMSNorm, router, top-8, SwiGLU experts, down projections, weighted sum, shared expert and residual in one launch | 2 (`ffn_router` + `moe_experts`) → 1 |

Per token over the 61-layer configuration: the attention kernel removes 2 launches on
every layer (122), and the MoE kernel removes 1 on each of the 58 MoE layers (58), so 180
launches per token disappear from the emulator's launch counter. Multiplying that by
`launch_overhead_us` (3.0 in `configs/ascend910b4.json`) is arithmetic on that config
value; nothing in this directory measured it.

The scan kernel keeps two accumulation strategies because the emulator distinguishes
them: `atomicMode = 0` writes `(m, l, acc)` to the workspace and runs `mla_scan_merge`,
which is the path `decode.py::attention` models when `split_kv > 1` (`lse_merge`,
`overlap=False`); `atomicMode = 1` accumulates the pv GEMM into an fp32 GM buffer under
`SetAtomicAdd<float>()` and skips the merge launch, which is only exact while the running
max cannot change inside a part.

## Build (Atlas 800I A2, CANN 8.0.RC1)

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest
cmake -S . -B build -DASCEND_HOME="${ASCEND_HOME}" -DSOC_ARCH=dav-c220 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ascendc -j
ls build/ascendc            # fused_mla_decode.o mla_scan_absorbed.o moe_ffn_fused.o
```

The target only produces device objects; the host side still has to register the three
`extern "C" __global__ __aicore__` entry points and generate the tiling structs, which is
what the CANN samples do in their `op_host` directory. No host tiling generator is
included here: every `TCubeTiling` field is declared and consumed, but its values are
assumed to arrive from a host implementation that does not exist in this directory.

## What was never done

Nothing in this directory has been compiled or executed. The author's machine has neither
a CANN toolchain nor an Ascend NPU, so no file here has passed through `bisheng`/`ccec`,
no kernel was launched on hardware, and no timing, bandwidth or correctness number in or
about these files comes from a run. The sources are a structural transcription of what
the emulator issues — tile shapes, operand residency (L1 vs L0A/L0B/L0C, `PIPE_MTE1` vs
`PIPE_V` vs `PIPE_FIX`), fusion boundaries and launch counts — written to be as close to
compilable as the public Ascend C API allows from documentation alone. Treat them as
documentation of the intended kernel structure, not as a verified implementation, and
expect the first real build to need small signature fixes.

## API details that were guessed

Checked against documentation rather than headers, so a real build may disagree:

- `TPosition::TSCM` as the position of an L1-resident A operand. Samples usually type A
  as `TPosition::GM`; using L1 directly is the whole point of the staging in these
  kernels, so the type may need to be `TPosition::A2` or the copy may have to go through
  GM on a stock toolkit.
- `MatmulType<..., true>` — the fourth template argument read as the B-transpose flag
  (`ISTRANS`), used wherever a `(rows, K)` tile is consumed as B.
- `DataCopy` between a UB tensor and an L1 tensor (UB → L1 before a GEMM, and back),
  including which queue the transfer is charged to.
- `REGISTER_TILING_DATA_CLASS` / `TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, ...)` field
  macro names and their pairing with `GET_TILING_DATA`.
- `CreateVecIndex(dst, start, count)`, and `Cos` / `Sin` on a fp32 tensor.
- `ReduceSum` / `ReduceMax` with an external work buffer sized at least `count/8` floats.
- `CompareScalar(dstMask, src, scalar, CMPMODE::EQ, count)` together with
  `Select(dst, mask, src, scalar, SELMODE::VSEL_TENSOR_SCALAR_MODE, count)`, used for the
  masked argmax in the router. `AscendC::TopK` is deliberately not used: 256 logits are
  small enough that eight masked argmax rounds avoid depending on a release-specific
  TopK signature and its tiling.
- `SyncAll()` as the cross-core barrier after the atomic adds in `moe_ffn_fused`.
- `Axpy(dst, src, scalar, count)` and scalar `expf` in device code (the merge kernel).
- `SetAtomicAdd<float>()` / `SetAtomicNone()` accepted on the fixpipe write of a matmul
  result into GM.
- `--cce-aicore-arch=dav-c220` and `${ASCEND_HOME}/bin/bisheng` for CANN 8.0.RC1; older
  trees call the compiler `compiler/bin/ccec`. The `CMakeLists.txt` falls back between
  the two paths.
