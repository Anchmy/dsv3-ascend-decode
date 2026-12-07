// Host launcher for moe_ffn_fused: one token, one core, deterministic input.
// Built by bisheng -xcce so the kernel body and main() share one TU.
#include <acl/acl.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include "../moe_ffn_fused.cpp"
using namespace std;

static float pat(int i) { return sinf(i * 0.017f) * 0.5f; }

int main()
{
    const int D = 64, I = 64, S = 64, E = 4, TOP = 2;
    aclInit(nullptr); aclrtSetDevice(0);
    aclrtStream st; aclrtCreateStream(&st);

    int n[11] = {D, D, D * E, E * D * I, E * D * I, E * I * D, D * S, D * S, S * D, D, 1 << 16};
    void *p[11];
    for (int k = 0; k < 11; ++k) aclrtMalloc(&p[k], n[k] * 4, ACL_MEM_MALLOC_HUGE_FIRST);

    vector<float> h(D), nm(D, 1.f), y(D, 0.f);
    for (int i = 0; i < D; ++i) h[i] = pat(i);
    aclrtMemcpy(p[0], D * 4, h.data(), D * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(p[1], D * 4, nm.data(), D * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    for (int k = 2; k <= 8; ++k) {
        vector<float> w(n[k]);
        for (int j = 0; j < n[k]; ++j) w[j] = pat(j) * 0.1f;
        aclrtMemcpy(p[k], n[k] * 4, w.data(), n[k] * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    aclrtMemcpy(p[9], D * 4, y.data(), D * 4, ACL_MEMCPY_HOST_TO_DEVICE);

    MoeFfnTilingData t{};
    t.nExperts = E; t.topk = TOP; t.inter = I; t.sharedInter = S;
    TCubeTiling *c[5] = {&t.routerCube, &t.gateCube, &t.downCube, &t.sGateCube, &t.sDownCube};
    int nn[5] = {E, I, D, S, D}, kk[5] = {D, D, I, D, S};
    for (int k = 0; k < 5; ++k) {
        c[k]->usedCoreNum = 1; c[k]->M = 1; c[k]->N = nn[k];
        c[k]->Ka = kk[k]; c[k]->Kb = kk[k];
        c[k]->singleCoreM = 1; c[k]->singleCoreN = nn[k]; c[k]->singleCoreK = kk[k];
        c[k]->baseM = 16; c[k]->baseN = 16; c[k]->baseK = 64;
        c[k]->depthA1 = 1; c[k]->depthB1 = 1; c[k]->stepM = 1; c[k]->stepN = 1;
    }
    void *dT; aclrtMalloc(&dT, sizeof(t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dT, sizeof(t), &t, sizeof(t), ACL_MEMCPY_HOST_TO_DEVICE);

    moe_ffn_fused<<<1, nullptr, st>>>(
        (GM_ADDR)p[0], (GM_ADDR)p[1], (GM_ADDR)p[2], (GM_ADDR)p[3], (GM_ADDR)p[4], (GM_ADDR)p[5],
        (GM_ADDR)p[6], (GM_ADDR)p[7], (GM_ADDR)p[8], (GM_ADDR)p[9], (GM_ADDR)p[10], (GM_ADDR)dT);
    aclError r = aclrtSynchronizeStream(st);
    printf("sync=%d\n", (int)r);

    aclrtMemcpy(y.data(), D * 4, p[9], D * 4, ACL_MEMCPY_DEVICE_TO_HOST);
    FILE *f = fopen("y_acc.txt", "w");
    for (int i = 0; i < D; ++i) fprintf(f, "%.9g\n", y[i]);
    fclose(f);
    printf("ok\n");
    return 0;
}
