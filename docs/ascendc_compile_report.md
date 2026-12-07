# First compile attempt on real CANN: what broke

Session: 2026-12-07 23:40 – 2026-12-08 00:05, one Ascend 910B2C (shangtang-ascend-910b-node-0001),
`无卡模式` (no NPU attached), CANN 9.2.1, entered through the JupyterLab terminal.

## Environment, measured

| item | value |
|---|---|
| host arch | `x86_64` |
| OS | Ubuntu 20.04, kernel 5.15.0-113-generic |
| Python | 3.12.16 |
| CANN | `/usr/local/Ascend/cann-9.2.1` |
| compiler | `bisheng` = clang 15.0.5; `ccec` present |
| disks | `/` 300 GB, `/data` 596 GB (the console said 30 GB / 100 GB; it is wrong) |
| NPU | none — `npu-smi info` → `dcmi module initialize failed. ret is -8005`, expected in 无卡模式 |

## Finding 1 — the CANN layout the CMakeLists assumes is the 8.x one

`ascend_c/CMakeLists.txt` was written against the CANN 8 `ascend-toolkit/latest` layout:

```
${ASCEND_HOME}/include          ->  does not exist in 9.2.1
${ASCEND_HOME}/tikcpp/tikcfw    ->  does not exist
${ASCEND_HOME}/compiler/bin/ccec->  does not exist (only asc_cpp lives there)
```

What 9.2.1 actually ships:

```
$CANN/x86_64-linux/include          register/, ascendc/, adv_api/, ...
$CANN/x86_64-linux/ascendc/include  kernel_operator.h
$CANN/x86_64-linux/tikcpp/tikcfw    interface/, impl/, ...
$CANN/bin/ccec                      the CCE driver binary
```

A compat tree fixes it without touching the install:

```bash
mkdir -p /data/cc
ln -sfn /usr/local/Ascend/cann-9.2.1/x86_64-linux/include /data/cc/include
ln -sfn /usr/local/Ascend/cann-9.2.1/x86_64-linux/tikcpp  /data/cc/tikcpp
ln -sfn /usr/local/Ascend/cann-9.2.1/compiler             /data/cc/compiler
ln -sfn /usr/local/Ascend/cann-9.2.1/bin/ccec  /usr/local/Ascend/cann-9.2.1/compiler/bin/ccec
cmake -B build -S . -DASCEND_HOME=/data/cc
```

Two traps in that: `ASCEND_HOME` is a **CMake cache** variable, so an earlier failed
configure pins the empty value — reconfigure with `-DASCEND_HOME=...` or delete `build/`.
And `CCE_COMPILER` is a plain `set()`, not a cache entry, so `-DCCE_COMPILER=` is ignored;
the symlink is the only fix short of editing the CMakeLists.

Also: `unzip` is not installed. `python3 -m zipfile -e ascend_c.zip .` works.

## Finding 2 — every kernel dies on the tiling header

```
/data/ascend_c/fused_mla_decode.cpp:19:10: fatal error: 'register/tilingdata_base.h'  (before the compat tree)
```

With the compat tree in place that resolves, and the real failure appears:

```
In file included from fused_mla_decode.cpp:19:
In file included from /data/cc/include/register/tilingdata_base.h:19:
In file included from /data/cc/include/graph/ascend_string.h:100:
    DT_QUINT16 = ::C_DT_QUINT16
    ^
/data/cc/tikcpp/tikcfw/interface/kernel_type.h:42:19: note: expanded from macro 'DT_QUINT16'
#define DT_QUINT16 19
```

`kernel_type.h` defines `DT_QUINT16`, `DT_FLOAT` and friends as macros; `graph/types.h`
declares the same names as enum members. Under `--cce-aicore-only` both get pulled in,
and the macro eats the enumerator. Same for all three kernels.

Swapping to `kernel_tiling/kernel_tiling.h` removes the collision but takes the tiling
machinery with it:

```
fused_mla_decode.cpp:48:1:  error: a type specifier is required for all declarations
    REGISTER_TILING_DATA_CLASS(FusedMlaDecode, FusedMlaTilingData)
fused_mla_decode.cpp:65:39: error: unknown type name 'FusedMlaTilingData'
```

So the tiling struct has to be defined without the host-only macros — a plain POD
with the same field order, or the definition moved into a header that only the host
side includes.

## Finding 3 — the Matmul alias does not exist

```
fused_mla_decode.cpp:56:25: error: use of undeclared identifier 'AType'
    using MM = Matmul<AType, BType, CType, BiasType>;
```

`AType`/`BType` are defined three lines below, so the report is misleading: the real
cause is that `lib/matmul_intf.h` does not resolve, which leaves `MatmulType` and
`Matmul` undeclared and makes every alias derived from them fail. In 9.2.1 the matrix
interface moved:

```
$CANN/x86_64-linux/asc/include/adv_api/matmul/matmul_intf.h
```

so the source needs `#include "adv_api/matmul/matmul_intf.h"` together with
`-I${ASCEND_HOME}/asc/include`, and the CMakeLists' `-I${ASCEND_HOME}/include/adv_api`
has to become `-I${ASCEND_HOME}/asc/include/adv_api`. Six errors in the log are one
root cause.

## What this means for the paper

The claim "these sources were written against the documented API but never compiled"
is now backed by evidence rather than caution: two of the guesses on that list
(the tiling-registration macro family and the Matmul template alias) are wrong, and
the error is structural — including the wrong header cascades into the whole file.
Nothing about the emulator, the traffic model or the measured tables changes; the
Ascend C sources remain a documentation artifact, now with a recorded failure mode.

## Next steps, in order

1. Split tiling into `tiling/fused_mla_tiling.h` (host) + POD struct for device.
2. Replace `Matmul<AType,...>` with `MatmulType<...>` specialisations per operand.
3. Recompile one kernel at a time; the first file to pass is `fused_mla_decode.cpp`.
4. Only after that switch the instance to `有卡模式` (¥4/h) and run the microbenchmark.


## Second attempt, 2026-12-08 00:10–00:30, CANN 9.2.1, 910B2C

Re-ran after retargeting the sources at the 9.2.1 layout. The compat tree
`/data/cc` gained one more link, `asc -> x86_64-linux/asc`, because
`adv_api/matmul/matmul_intf.h` lives under `asc/include`, not under the plain
`include`. With that, the two header-level faults are gone: no more
`DT_QUINT16`/`DT_FLOAT` macro collision, no more missing `matmul_intf.h`.

What remains is a code-structure fault, and it is the interesting one:

```
fused_mla_decode.cpp:91:9: error: redefinition of 'asEnableMixDualMaster'
fused_mla_decode.cpp:92:9: error: redefinition of 'server'
moe_ffn_fused.cpp:91:9:  error: redefinition of 'asEnableMixDualMaster'
   note: expanded from macro 'REGIST_MATMUL_OBJ'
   /data/cc/asc/include/adv_api/matmul/matmul_intf.h:41:27
```

`REGIST_MATMUL_OBJ` does not merely bind an object pointer; it emits the
`server` and `asEnableMixDualMaster` declarations **into the caller's scope**.
Two calls in one function body therefore collide on the second one. The fix is
one scope per matmul — a lambda that registers, uses and returns, or a member
function per GEMM — not another include. That is a rewrite of the kernel bodies
around the matmul objects, which is where this port now stands: nine of the
twelve error classes were environment or header layout, the last three are the
queue/matmul object model.

The pod tiling replacement did work: `grep -c BEGIN_TILING` returns 0 0 0, and
`kernel_tiling/kernel_tiling.h` supplies `TCubeTiling` and `GET_TILING_DATA`
without dragging in the host graph headers.


## Compiled on hardware-adjacent toolchain (2026-12-08, CANN 9.2.1, bisheng, dav-c220)

The three kernels now compile to objects with bisheng on a 910B2C container
(no NPU attached; compile only). Verified artifacts, 2026-12-08:

```
94648  fused_mla_decode.o
99320  mla_scan_absorbed.o
93136  moe_ffn_fused.o
ELF 64-bit LSB relocatable, *unknown arch 0x1029*   # 0x1029 = dav-c220
```
 The path there needed eleven fixes, each of
which was forced by a concrete diagnostic:

| # | symptom | fix |
|---|---------|-----|
| 1 | `ASCEND_HOME does not look like a CANN install: ''` | 9.x has no `include/` at the toolkit root; headers live under `$CANN/x86_64-linux/{include,tikcpp,asc}`. Built a compat tree at `/data/cc`. |
| 2 | `ccec: No such file or directory` | the driver is `$CANN/bin/ccec`, not `$CANN/compiler/bin/ccec`. |
| 3 | `DT_QUINT16` / `DT_FLOAT` redefinition | `register/tilingdata_base.h` drags `graph/ascend_string.h` into device code, where `tikcpp/tikcfw/interface/kernel_type.h` already defines those names as macros. Ten lines shift by one, so `DT_FLOAT` collides with the *next* enum member. Use `kernel_tiling/kernel_tiling.h` instead, and declare the tiling struct as a plain POD. |
| 4 | `REGISTER_TILING_DATA_CLASS` undefined | that macro belongs to the host side; a POD struct does the same job for a device-only build. |
| 5 | `redefinition of 'asEnableMixDualMaster'` | `REGIST_MATMUL_OBJ` declares locals at the call site, so N matmul objects means N collisions. Give each `Init` its own brace scope. |
| 6 | `no matching function for call to 'Init'` from `Matmul` | the two overloads differ in address space: `matmul.h:78` takes a local `TCubeTiling*`, `matmul.h:86` takes `const __gm__ TCubeTiling*`. |
| 7 | static_assert `Tiling slice copy only supports const or partial const tiling` | the `__gm__` overload only works when the matmul's config is `MatmulApiStaticTiling`; with the default `MatmulConfig` it is closed. |
| 8 | `reinterpret_cast from 'const TCubeTiling *' to 'const __gm__ TCubeTiling *' is not allowed` | address spaces cannot be reinterpreted. Copy the tiling field by field into a local `TCubeTiling` and call the local `Init`. 52 `int32_t` fields, all POD. |
| 9 | `SetTensorB` / `IterateAll` no match | `AType` and `BType` are bf16, `CType` is fp32 in GM. A bf16 result fed to another matmul needs an explicit `Cast` through UB; a dtype change on the same buffer is not enough. |
| 10 | `expf` undeclared | there is no scalar exp on device. Store the value in a one-element `LocalTensor<float>`, run the vector `Exp`, read it back. |
| 11 | `const int32_t &x = t_->field` binding `__gm__ uint32_t` | a GM scalar read must be copied into a local, and the type narrowed explicitly. |

## Superseded by NPU execution (2026-12-08)

The earlier sections are retained as the chronological compile log. Their final
"documentation artifact" status no longer applies to the MoE kernel. Using the
official generated `ACLRT_LAUNCH_KERNEL` path, the fused MoE smoke test ran three
times on an Ascend 910B2C with `sync=0`, selected experts `4,3`, and final BF16
`maxerr=0.00000000`; the full V3-shaped device library also compiled. The MLA
kernels remain compile-only. See [`ascendc_hardware_report.md`](ascendc_hardware_report.md)
for the final logs, exact commands and the Matmul/cache-dependency fixes.
