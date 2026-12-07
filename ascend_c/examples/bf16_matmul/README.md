# Minimal BF16 Matmul hardware check

This is a reduced adaptation of the official Ascend Matmul sample from the
[Ascend samples project](https://gitee.com/ascend/samples). It preserves the
host-generated tiling, system workspace and generated `ACLRT_LAUNCH_KERNEL`
launcher, and changes the tested operation to BF16 M=1, N=16, K=16 with FP32
output. The local `data_utils.h` and `check.py` provide file I/O and an
independent NumPy reference.

From this directory on an Ascend 910B2C with CANN 9.2.1:

```bash
cmake -S . -B build \
  -DRUN_MODE=npu -DSOC_VERSION=Ascend910B2 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1
cmake --build build -j2
export LD_LIBRARY_PATH="$PWD/build/lib:${LD_LIBRARY_PATH:-}"
./build/ascendc_kernels_bbit
python3 check.py verify
```

Expected check output:

```text
BF16_MATMUL shape (1, 16) maxerr 1.1920928955078125e-07
```

The captured run is `results/hardware/bf16_matmul_910b2.log` at the repository
root. This micro-test establishes the launch and numeric path only; it is not a
Matmul performance benchmark.
