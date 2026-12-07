// Host-side launcher for moe_ffn_fused, the smallest of the three kernels:
// no KV cache, no attention, so a mismatch can only come from the GEMM stack.
//
// Built by bisheng with -xcce so the kernel body and this main() live in one
// translation unit; the <<<>>> launch is the standard Ascend idiom.
#include <acl/acl.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#include "../moe_ffn_fused.cpp"

using namespace std;

static void chk(aclError r, const char *what)
{
    if (r != ACL_SUCCESS) {
        printf("FAIL %s rc=%d\n", what, (int)r);
        exit(1);
    }
}

// deterministic filler shared with compare.py
static float pat(int i) { return sinf((float)i * 0.017f) * 0.5f; }

int main()
{
    const int D = 64, INTER = 64, SHARED = 64, EXPERTS = 4, TOPK = 2;
    const int W_ROUTER = D * EXPERTS;
    const int W_EXP_GATE = EXPERTS * D * INTER;
    const int W_EXP_UP = EXPERTS * D * INTER;
    const int W_EXP_DOWN = EXPERTS * INTER * D;
    const int W_S_GATE = D * SHARED, W_S_UP = D * SHARED, W_S_DOWN = SHARED * D;

    chk(aclInit(nullptr), "aclInit");
    chk(aclrtSetDevice(0), "setDevice");
    aclrtStream stream = nullptr;
    chk(aclrtCreateStream(&stream), "createStream");

    auto alloc = [](size_t n) {
        void *p = nullptr;
        aclrtMalloc(&p, n, ACL_MEM_MALLOC_HUGE_FIRST);
        return p;
    };
    auto upload = [&](void *dev, const vector<float> &v) {
        aclrtMemcpy(dev, v.size() * 4, v.data(), v.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    };

    vector<float> h(D), norm(D, 1.0f), router(W_ROUTER), eg(W_EXP_GATE), eu(W_EXP_UP),
        ed(W_EXP_DOWN), sg(W_S_GATE), su(W_S_UP), sd(W_S_DOWN), yacc(D, 0.0f), scr(1 << 16);
    for (int i = 0; i < D; ++i) h[i] = pat(i);
    for (auto *v : {&router, &eg, &eu, &ed, &sg, &su, &sd})
        for (size_t i = 0; i < v->size(); ++i) (*v)[i] = pat((int)i) * 0.1f;

    void *dH = alloc(D * 4), *dN = alloc(D * 4), *dR = alloc(W_ROUTER * 4);
    void *dEG = alloc(W_EXP_GATE * 4), *dEU = alloc(W_EXP_UP * 4), *dED = alloc(W_EXP_DOWN * 4);
    void *dSG = alloc(W_S_GATE * 4), *dSU = alloc(W_S_UP * 4), *dSD = alloc(W_S_DOWN * 4);
    void *dY = alloc(D * 4), *dScr = alloc(scr.size() * 4);

    upload(dH, h); upload(dN, norm); upload(dR, router);
    upload(dEG, eg); upload(dEU, eu); upload(dED, ed);
    upload(dSG, sg); upload(dSU, su); upload(dSD, sd); upload(dY, yacc);

    // tiling: one core, one token, K split into a single step
    MoeFfnTilingData t{};
    t.nExperts = EXPERTS; t.topk = TOPK; t.inter = INTER; t.sharedInter = SHARED;
    auto cube = [](TCubeTiling &c, int M, int N, int K) {
        c.usedCoreNum = 1; c.M = M; c.N = N; c.Ka = K; c.Kb = K;
        c.singleCoreM = M; c.singleCoreN = N; c.singleCoreK = K;
        c.baseM = M < 16 ? M : 16; c.baseN = N < 16 ? N : 16; c.baseK = K < 64 ? K : 64;
        c.depthA1 = 1; c.depthB1 = 1; c.stepM = 1; c.stepN = 1;
        c.isBias = 0; c.iterateOrder = 0;
    };
    cube(t.routerCube, 1, EXPERTS, D);
    cube(t.gateCube, 1, INTER, D);
    cube(t.downCube, 1, D, INTER);
    cube(t.sGateCube, 1, SHARED, D);
    cube(t.sDownCube, 1, D, SHARED);

    void *dT = alloc(sizeof(t));
    aclrtMemcpy(dT, sizeof(t), &t, sizeof(t), ACL_MEMCPY_HOST_TO_DEVICE);

    moe_ffn_fused<<<1, nullptr, stream>>>(
        (GM_ADDR)dH, (GM_ADDR)dN, (GM_ADDR)dR, (GM_ADDR)dEG, (GM_ADDR)dEU, (GM_ADDR)dED,
        (GM_ADDR)dSG, (GM_ADDR)dSU, (GM_ADDR)dSD, (GM_ADDR)dY, (GM_ADDR)dScr, (GM_ADDR)dT);
    chk(aclrtSynchronizeStream(stream), "sync");

    vector<float> out(D);
    aclrtMemcpy(out.data(), D * 4, dY, D * 4, ACL_MEMCPY_DEVICE_TO_HOST);

    // plain text so compare.py needs no decoder
    FILE *f = fopen("y_acc.txt", "w");
    for (int i = 0; i < D; ++i) fprintf(f, "%.9g\n", out[i]);
    fclose(f);
    printf("ok %d values\n", D);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
