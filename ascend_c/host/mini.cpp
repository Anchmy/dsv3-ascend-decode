// Minimal device round-trip: GM -> UB -> scale by 2 -> GM.
#include <acl/acl.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void mini_kernel(GM_ADDR in, GM_ADDR out, uint32_t n)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 256 * sizeof(float));
    LocalTensor<float> t = buf.Get<float>();
    GlobalTensor<float> gi, go;
    gi.SetGlobalBuffer((__gm__ float *)in, n);
    go.SetGlobalBuffer((__gm__ float *)out, n);
    DataCopy(t, gi, n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Muls(t, t, 2.0f, n);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(go, t, n);
}

int main()
{
    const uint32_t n = 64;
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream st;
    aclrtCreateStream(&st);
    float *hin = nullptr, *hout = nullptr;
    aclrtMallocHost((void **)&hin, n * 4);
    aclrtMallocHost((void **)&hout, n * 4);
    for (uint32_t i = 0; i < n; ++i) { hin[i] = sinf(i * 0.1f); hout[i] = -1.0f; }
    void *din = nullptr, *dout = nullptr;
    aclrtMalloc(&din, n * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dout, n * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(din, n * 4, hin, n * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    mini_kernel<<<1, nullptr, st>>>((GM_ADDR)din, (GM_ADDR)dout, n);
    aclError rc = aclrtSynchronizeStream(st);
    printf("sync=%d\n", (int)rc);
    aclrtMemcpy(hout, n * 4, dout, n * 4, ACL_MEMCPY_DEVICE_TO_HOST);
    printf("out0=%.6f out1=%.6f want0=%.6f want1=%.6f\n",
           hout[0], hout[1], 2.0f * hin[0], 2.0f * hin[1]);
    return 0;
}
