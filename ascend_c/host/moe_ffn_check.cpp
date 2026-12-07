// Single-core numerical smoke test for moe_ffn_fused.cpp on Ascend 910B2.
// The default build is D=64, E=8, I=64, top-2 so the test moves only a few KiB
// of expert weights. The same source also accepts the full DeepSeek-V3 macros.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "aclrtlaunch_moe_ffn_fused.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#ifndef DSV3_D_MODEL
#define DSV3_D_MODEL 64
#endif
#ifndef DSV3_N_EXPERTS
#define DSV3_N_EXPERTS 8
#endif
#ifndef DSV3_TOPK
#define DSV3_TOPK 2
#endif
#ifndef DSV3_INTER
#define DSV3_INTER 64
#endif

constexpr int D = DSV3_D_MODEL;
constexpr int E = DSV3_N_EXPERTS;
constexpr int K = DSV3_TOPK;
constexpr int I = DSV3_INTER;

#define CHECK_ACL(x)                                                                  \
    do {                                                                              \
        const aclError check_rc__ = (x);                                               \
        if (check_rc__ != ACL_SUCCESS) {                                               \
            std::fprintf(stderr, "ACL error %d at %s:%d\n", (int)check_rc__,          \
                         __FILE__, __LINE__);                                          \
            std::exit(2);                                                             \
        }                                                                             \
    } while (0)

struct MoeFfnTilingData {
    uint32_t nExperts;
    uint32_t topk;
    uint32_t inter;
    uint32_t sharedInter;
    TCubeTiling routerCube;
    TCubeTiling gateCube;
    TCubeTiling downCube;
    TCubeTiling sGateCube;
    TCubeTiling sDownCube;
};

static uint16_t ToBf16(float x)
{
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u += 0x7fffu + ((v.u >> 16) & 1u);
    return static_cast<uint16_t>(v.u >> 16);
}

static float FromBf16(uint16_t x)
{
    union { uint32_t u; float f; } v;
    v.u = static_cast<uint32_t>(x) << 16;
    return v.f;
}

static void GenerateCube(platform_ascendc::PlatformAscendC *platform,
                         int m, int n, int k, TCubeTiling *out)
{
    using namespace matmul_tiling;
    optiling::TCubeTiling generated;
    MultiCoreMatmulTiling api(*platform);
    api.SetDim(platform->GetCoreNumAiv());
    api.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_BF16, false);
    api.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_BF16, false);
    api.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
    api.SetOrgShape(m, n, k);
    api.SetShape(m, n, k);
    api.SetBias(false);
    api.SetBufferSpace(-1, -1, -1);
    if (api.GetTiling(generated) == -1) {
        std::fprintf(stderr, "GetTiling failed for %d x %d x %d\n", m, n, k);
        std::exit(2);
    }
    const uint32_t bytes = generated.GetDataSize();
    if (bytes > sizeof(*out)) {
        std::fprintf(stderr, "tiling bytes %u exceed host struct %zu\n", bytes, sizeof(*out));
        std::exit(2);
    }
    std::memset(out, 0, sizeof(*out));
    generated.SaveToBuffer(reinterpret_cast<uint8_t *>(out), bytes);
}

static MoeFfnTilingData GenerateTiling(platform_ascendc::PlatformAscendC *platform)
{
    MoeFfnTilingData t{};
    t.nExperts = E;
    t.topk = K;
    t.inter = I;
    t.sharedInter = I;
    GenerateCube(platform, 1, E, D, &t.routerCube);
    GenerateCube(platform, 1, I, D, &t.gateCube);
    GenerateCube(platform, 1, D, I, &t.downCube);
    GenerateCube(platform, 1, I, D, &t.sGateCube);
    GenerateCube(platform, 1, D, I, &t.sDownCube);
    return t;
}

static void *AllocBytes(size_t bytes)
{
    void *p = nullptr;
    CHECK_ACL(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    return p;
}

template <typename T>
static void *Upload(const std::vector<T> &host)
{
    void *p = AllocBytes(host.size() * sizeof(T));
    CHECK_ACL(aclrtMemcpy(p, host.size() * sizeof(T), host.data(),
                          host.size() * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE));
    return p;
}

static std::vector<uint16_t> RandomBf16(int n, float scale, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<uint16_t> out(n);
    for (auto &x : out) { x = ToBf16(normal(rng)); }
    return out;
}

static float Matvec(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b,
                    int bBase, int rows, int cols, int col)
{
    float sum = 0.0f;
    for (int k = 0; k < rows; ++k) {
        sum += FromBf16(a[k]) * FromBf16(b[bBase + k * cols + col]);
    }
    return sum;
}

static std::vector<float> Expert(const std::vector<uint16_t> &hn,
                                 const std::vector<uint16_t> &gate,
                                 const std::vector<uint16_t> &up,
                                 const std::vector<uint16_t> &down, int expert)
{
    std::vector<float> g(I), u(I), y(D);
    for (int j = 0; j < I; ++j) {
        g[j] = Matvec(hn, gate, expert * D * I, D, I, j);
        u[j] = Matvec(hn, up, expert * D * I, D, I, j);
    }
    for (int d = 0; d < D; ++d) {
        float sum = 0.0f;
        for (int j = 0; j < I; ++j) {
            const float act = g[j] / (1.0f + std::exp(-g[j])) * u[j];
            const uint16_t actBf = ToBf16(act);
            sum += FromBf16(actBf) * FromBf16(down[(expert * I + j) * D + d]);
        }
        y[d] = sum;
    }
    return y;
}

int main()
{
    static_assert(D % 16 == 0 && I % 16 == 0, "GM staging must be 32-byte aligned");
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance(SOC_VERSION);
    MoeFfnTilingData tiling = GenerateTiling(platform);
    std::printf("MOE_CONFIG D=%d E=%d I=%d topk=%d routerCores=%u gateCores=%u\n",
                D, E, I, K, tiling.routerCube.usedCoreNum, tiling.gateCube.usedCoreNum);

    std::vector<uint16_t> h = RandomBf16(D, 0.25f, 1);
    std::vector<float> norm(D);
    for (int i = 0; i < D; ++i) { norm[i] = 1.0f + 0.01f * std::sin((float)i); }
    std::vector<uint16_t> router = RandomBf16(D * E, 0.08f, 2);
    std::vector<uint16_t> gate = RandomBf16(E * D * I, 0.08f, 3);
    std::vector<uint16_t> up = RandomBf16(E * D * I, 0.08f, 4);
    std::vector<uint16_t> down = RandomBf16(E * I * D, 0.08f, 5);
    std::vector<uint16_t> sGate = RandomBf16(D * I, 0.08f, 6);
    std::vector<uint16_t> sUp = RandomBf16(D * I, 0.08f, 7);
    std::vector<uint16_t> sDown = RandomBf16(I * D, 0.08f, 8);

    // CPU reference with BF16 rounding at the same two GEMM input boundaries.
    float meanSq = 0.0f;
    for (auto x : h) { const float f = FromBf16(x); meanSq += f * f; }
    const float rstd = 1.0f / std::sqrt(meanSq / D + 1e-6f);
    std::vector<uint16_t> hn(D);
    for (int i = 0; i < D; ++i) { hn[i] = ToBf16(FromBf16(h[i]) * rstd * norm[i]); }
    std::vector<float> logits(E);
    for (int e = 0; e < E; ++e) { logits[e] = Matvec(hn, router, 0, D, E, e); }
    const float maxLogit = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(E);
    float denom = 0.0f;
    for (int e = 0; e < E; ++e) { probs[e] = std::exp(logits[e] - maxLogit); denom += probs[e]; }
    for (auto &p : probs) { p /= denom; }
    std::vector<int> selected;
    std::vector<float> weights;
    std::vector<float> mask = probs;
    for (int j = 0; j < K; ++j) {
        const int e = (int)std::distance(mask.begin(), std::max_element(mask.begin(), mask.end()));
        selected.push_back(e);
        weights.push_back(probs[e]);
        mask[e] = -3.0e38f;
    }
    const float weightSum = std::accumulate(weights.begin(), weights.end(), 0.0f);
    for (auto &w : weights) { w /= weightSum; }

    std::vector<float> y(D, 0.0f);
    for (int j = 0; j < K; ++j) {
        const auto ey = Expert(hn, gate, up, down, selected[j]);
        for (int d = 0; d < D; ++d) { y[d] += weights[j] * ey[d]; }
    }
    // Shared expert uses expert slot zero of temporary shared-shaped buffers.
    std::vector<uint16_t> sg1(E * D * I, 0), su1(E * D * I, 0), sd1(E * I * D, 0);
    std::copy(sGate.begin(), sGate.end(), sg1.begin());
    std::copy(sUp.begin(), sUp.end(), su1.begin());
    std::copy(sDown.begin(), sDown.end(), sd1.begin());
    const auto shared = Expert(hn, sg1, su1, sd1, 0);
    std::vector<uint16_t> want(D);
    for (int d = 0; d < D; ++d) { want[d] = ToBf16(FromBf16(h[d]) + y[d] + shared[d]); }

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));
    void *hDev = Upload(h), *normDev = Upload(norm), *routerDev = Upload(router);
    void *gateDev = Upload(gate), *upDev = Upload(up), *downDev = Upload(down);
    void *sGateDev = Upload(sGate), *sUpDev = Upload(sUp), *sDownDev = Upload(sDown);
    void *yDev = AllocBytes(D * sizeof(float));
    CHECK_ACL(aclrtMemset(yDev, D * sizeof(float), 0, D * sizeof(float)));
    const size_t scratchBytes = 2 * I * sizeof(float) + (D + I) * sizeof(uint16_t);
    void *scratchDev = AllocBytes(scratchBytes);
    CHECK_ACL(aclrtMemset(scratchDev, scratchBytes, 0, scratchBytes));
    const size_t workspaceBytes = (size_t)platform->GetLibApiWorkSpaceSize();
    void *workspaceDev = AllocBytes(workspaceBytes);
    CHECK_ACL(aclrtMemset(workspaceDev, workspaceBytes, 0, workspaceBytes));
    std::vector<MoeFfnTilingData> tilingHost(1, tiling);
    void *tilingDev = Upload(tilingHost);

    ACLRT_LAUNCH_KERNEL(moe_ffn_fused)
        (1, stream, (uint8_t *)hDev, (uint8_t *)normDev, (uint8_t *)routerDev,
         (uint8_t *)gateDev, (uint8_t *)upDev, (uint8_t *)downDev,
         (uint8_t *)sGateDev, (uint8_t *)sUpDev, (uint8_t *)sDownDev,
         (uint8_t *)yDev, (uint8_t *)scratchDev, (uint8_t *)workspaceDev,
         (uint8_t *)tilingDev);
    const aclError sync = aclrtSynchronizeStream(stream);
    if (sync != ACL_SUCCESS) {
        std::fprintf(stderr, "MOE_FFN sync failure: %d\n", (int)sync);
        return 3;
    }
    std::vector<uint16_t> got(D);
    CHECK_ACL(aclrtMemcpy(got.data(), got.size() * sizeof(uint16_t), hDev,
                          got.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST));
    float maxerr = 0.0f;
    for (int d = 0; d < D; ++d) {
        maxerr = std::max(maxerr, std::fabs(FromBf16(got[d]) - FromBf16(want[d])));
    }
    std::printf("MOE_FFN sync=0 selected=");
    for (int e : selected) { std::printf("%d,", e); }
    std::printf(" maxerr=%.8f got0=%.8f want0=%.8f got1=%.8f want1=%.8f\n",
                maxerr, FromBf16(got[0]), FromBf16(want[0]),
                FromBf16(got[1]), FromBf16(want[1]));
    return maxerr < 0.05f ? 0 : 1;
}
