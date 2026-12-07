#!/usr/bin/env bash
# Bring the three Ascend C kernels up on a fresh 910B2C container (CANN 9.2.1).
# Usage:  bash bootstrap.sh
set -u
CANN=$(ls -d /usr/local/Ascend/cann-* 2>/dev/null | head -1)
CC=/data/cc
mkdir -p "$CC"
ln -sfn "$CANN/x86_64-linux/include" "$CC/include"
ln -sfn "$CANN/x86_64-linux/tikcpp"  "$CC/tikcpp"
ln -sfn "$CANN/x86_64-linux/asc"     "$CC/asc"
ln -sfn "$CANN/compiler"             "$CC/compiler"
[ -e "$CANN/compiler/bin/ccec" ] || ln -sfn "$CANN/bin/ccec" "$CANN/compiler/bin/ccec"
RAW=https://raw.githubusercontent.com/Anchmy/dsv3-ascend-decode/main/ascend_c
mkdir -p /data/ascend_c
for f in CMakeLists.txt fused_mla_decode.cpp mla_scan_absorbed.cpp moe_ffn_fused.cpp; do
  curl -sL --max-time 30 -o /data/ascend_c/$f "$RAW/$f?v=$(date +%s)"
done
cd /data/ascend_c || exit 1
sed -i 's@include/kernel_operator.h@include@' CMakeLists.txt
rm -rf build
cmake -B build -S . -DASCEND_HOME=$CC > /tmp/cmake.log 2>&1
cmake --build build -j4 > /tmp/build.log 2>&1
echo "build exit=$?"
echo "--- objects ---"
ls -l build/ascendc/ 2>/dev/null | tail -5
echo "--- first errors ---"
grep -E 'error:' /tmp/build.log | head -20
