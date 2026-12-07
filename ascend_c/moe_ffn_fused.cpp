// moe_ffn_fused.cpp -- router, top-8 selection, the eight routed experts and the
// shared expert of one DeepSeek-V3 MoE layer, in a single launch.
//
// Mirrors kernels/emulated/decode.py::ffn, which issues kernel("ffn_router")
// followed by kernel("moe_experts"). Every weight here is streamed from HBM for
// this one token: there is no weight cache, so an expert slab (7168 x 2048 bf16,
// 28 MB) is read whole to contribute one row of output. That is the bandwidth
// argument the emulator's byte accounting is built on.
//
// Structure:
//   VEC  hn = rmsnorm(h_in, ffn_norm)                          [replicated]
//   CUBE logits = hn @ W_router           1 x 7168 x 256       [replicated]
//   VEC  softmax(256), 8 masked argmax rounds -> idx[8], wts[8]
//   CUBE g = hn @ EXP_GATE[e], u = hn @ EXP_UP[e]              one expert per core
//   VEC  act = silu(g) * u
//   CUBE y_j = act @ EXP_DOWN[e] -> atomic add into yGm (fp32)
//   CUBE shared expert on core 0, same shape, atomic add as well
//   SyncAll, then core 0 adds the residual: h = h_in + y, cast to bf16
//
// The gather is a plain per-expert loop, not a data-movement step: one Matmul
// object per shape is kept and re-pointed with SetTensorB at expert `e`, so the
// cube re-reads a 28 MB slab from GM for each of the 8 slots. With 20 cores and
// 8 experts, 12 cores idle in the expert phase; splitting the 2048 intermediate
// rows of every expert across cores is the schedule the emulator charges
// (cores=plan.cores) and it needs the same atomic reduction.
#include <cstdint>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

// Registration is deliberately done once in Run(), with every Matmul object in
// one variadic REGIST_MATMUL_OBJ call. On this CANN release the macro owns the
// AIC KFC server and returns when that server finishes; calling it separately
// from five helpers deadlocks the AIC/AIV pair.
__aicore__ inline void LoadTiling(TCubeTiling &lc, const __gm__ TCubeTiling *t)
{
    const __gm__ uint32_t *src = reinterpret_cast<const __gm__ uint32_t *>(t);
    uint32_t *dst = reinterpret_cast<uint32_t *>(&lc);
    for (uint32_t i = 0; i < sizeof(TCubeTiling) / sizeof(uint32_t); ++i) {
        dst[i] = src[i];
    }
}

using namespace AscendC;

#ifndef DSV3_D_MODEL
#define DSV3_D_MODEL 7168
#endif
#ifndef DSV3_N_EXPERTS
#define DSV3_N_EXPERTS 256
#endif
#ifndef DSV3_TOPK
#define DSV3_TOPK 8
#endif
#ifndef DSV3_INTER
#define DSV3_INTER 2048
#endif

namespace {
constexpr int32_t D_MODEL = DSV3_D_MODEL;
constexpr int32_t N_EXPERTS = DSV3_N_EXPERTS;
constexpr int32_t TOPK = DSV3_TOPK;
constexpr int32_t INTER = DSV3_INTER;
constexpr float   EPS     = 1e-6f;
constexpr float   NEG_INF = -3.0e38f;
}  // namespace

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
using AType    = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using BType    = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using CType    = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using MM       = Matmul<AType, BType, CType, BiasType>;

class MoeFfnFused {
public:
    __aicore__ inline MoeFfnFused() {}

    __aicore__ inline void Init(GM_ADDR hInOut, GM_ADDR ffnNorm, GM_ADDR wRouter,
                                GM_ADDR expGate, GM_ADDR expUp, GM_ADDR expDown,
                                GM_ADDR wSGate, GM_ADDR wSup, GM_ADDR wSDown, GM_ADDR yAcc,
                                GM_ADDR scratch, const __gm__ MoeFfnTilingData *t)
    {
        t_ = t;
        hGm_.SetGlobalBuffer((__gm__ bfloat16_t *)hInOut, D_MODEL);
        normGm_.SetGlobalBuffer((__gm__ float *)ffnNorm, D_MODEL);
        routerGm_.SetGlobalBuffer((__gm__ bfloat16_t *)wRouter, (uint64_t)D_MODEL * N_EXPERTS);
        gateGm_.SetGlobalBuffer((__gm__ bfloat16_t *)expGate, (uint64_t)N_EXPERTS * D_MODEL * INTER);
        upGm_.SetGlobalBuffer((__gm__ bfloat16_t *)expUp, (uint64_t)N_EXPERTS * D_MODEL * INTER);
        downGm_.SetGlobalBuffer((__gm__ bfloat16_t *)expDown, (uint64_t)N_EXPERTS * INTER * D_MODEL);
        sGateGm_.SetGlobalBuffer((__gm__ bfloat16_t *)wSGate, (uint64_t)D_MODEL * INTER);
        sUpGm_.SetGlobalBuffer((__gm__ bfloat16_t *)wSup, (uint64_t)D_MODEL * INTER);
        sDownGm_.SetGlobalBuffer((__gm__ bfloat16_t *)wSDown, (uint64_t)INTER * D_MODEL);
        yGm_.SetGlobalBuffer((__gm__ float *)yAcc, D_MODEL);          // zeroed by the host
        __gm__ uint8_t *scratchBytes = reinterpret_cast<__gm__ uint8_t *>(scratch);
        scGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratchBytes), 2 * INTER);
        aHnGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            scratchBytes + 2 * INTER * sizeof(float)), D_MODEL);
        aActGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            scratchBytes + 2 * INTER * sizeof(float) + D_MODEL * sizeof(bfloat16_t)), INTER);

        LoadTiling(cubeRouter_, &t_->routerCube);
        LoadTiling(cubeGate_, &t_->gateCube);
        LoadTiling(cubeDown_, &t_->downCube);
        LoadTiling(cubeSGate_, &t_->sGateCube);
        LoadTiling(cubeSDown_, &t_->sDownCube);
    }

    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(uHn_, D_MODEL * sizeof(bfloat16_t));       // normalized A in UB
        pipe_.InitBuffer(uActBf16_, INTER * sizeof(bfloat16_t));    // down-projection A in UB
        pipe_.InitBuffer(uVec_, D_MODEL * sizeof(float));           // h_in / hn / y
        pipe_.InitBuffer(uGam_, D_MODEL * sizeof(float));           // ffn_norm, later h_in
        pipe_.InitBuffer(uSq_, D_MODEL * sizeof(float));            // squares for the RMS
        pipe_.InitBuffer(uAct_, INTER * sizeof(float));             // gate, then act
        pipe_.InitBuffer(uUp_, INTER * sizeof(float));              // u
        pipe_.InitBuffer(uSil_, INTER * sizeof(float));             // silu(g) * u
        pipe_.InitBuffer(uPr_, N_EXPERTS * sizeof(float));          // logits, then probs
        pipe_.InitBuffer(uSel_, 3 * N_EXPERTS * sizeof(float) + 256);
        pipe_.InitBuffer(uRed_, 1024 * sizeof(float));              // scalars, reduce work
    }

    __aicore__ inline void Run()
    {
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(),
                          mmRouter_, &cubeRouter_, mmGate_, &cubeGate_,
                          mmDown_, &cubeDown_, mmSGate_, &cubeSGate_,
                          mmSDown_, &cubeSDown_);
        // The registration macro returns on AIC after its KFC server exits.
        if ASCEND_IS_AIV {
            InitBuffers();
            Process();
        }
    }

    __aicore__ inline void Process()
    {
        const bool active = (GetSubBlockIdx() == 0);
        if (active) {
            Router();
            for (uint32_t j = 0; j < t_->topk; ++j) { Expert(j); }
            SharedExpert();
        }
        // Every AIV participates in the KFC lifecycle; only sub-block zero
        // issues work in this correctness-first configuration.
        mmRouter_.End();
        mmGate_.End();
        mmDown_.End();
        mmSGate_.End();
        mmSDown_.End();
        SyncAll();
        DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_ATOMIC>(yGm_);
        DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(yGm_);
        PipeBarrier<PIPE_ALL>();
        if (active) { Finish(); }
    }

private:
    template <typename T>
    __aicore__ inline void FlushOut(const GlobalTensor<T> &tensor)
    {
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(tensor);
        PipeBarrier<PIPE_ALL>();
    }

    // RMSNorm + router + softmax + 8 masked argmax rounds, replicated on every
    // core: 1.8M MACs (~470 cube cycles) is cheaper than handing 256 logits and
    // 8 indices across cores before the expert phase can start.
    __aicore__ inline void Router()
    {
        LocalTensor<bfloat16_t> hb = uHn_.Get<bfloat16_t>();
        LocalTensor<float> h = uVec_.Get<float>();
        LocalTensor<float> gam = uGam_.Get<float>();
        LocalTensor<float> red = uRed_.Get<float>();
        DataCopy(hb, hGm_, D_MODEL);                     // MTE2: GM bf16 -> UB
        DataCopy(gam, normGm_, D_MODEL);
        PipeBarrier<PIPE_ALL>();
        Cast(h, hb, RoundMode::CAST_NONE, D_MODEL);
        LocalTensor<float> sq = uSq_.Get<float>();
        Mul(sq, h, h, D_MODEL);
        ReduceSum<float>(red, sq, red[8], D_MODEL);      // 896 floats of work at red[8]
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float rstd = 1.0f / sqrt(red.GetValue(0) / (float)D_MODEL + EPS);
        Muls(h, h, rstd, D_MODEL);
        Mul(h, h, gam, D_MODEL);
        Cast(hb, h, RoundMode::CAST_RINT, D_MODEL);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aHnGm_, hb, D_MODEL);                   // tiny GM staging for Matmul
        FlushOut(aHnGm_);
        mmRouter_.SetOrgShape(1, N_EXPERTS, D_MODEL);
        mmRouter_.SetTail(1, N_EXPERTS);
        mmRouter_.SetTensorA(aHnGm_);
        mmRouter_.SetTensorB(routerGm_);
        mmRouter_.IterateAll(scGm_, 0, false, true);
        FlushOut(scGm_);
        LocalTensor<float> pr = uPr_.Get<float>();
        DataCopy(pr, scGm_, N_EXPERTS);                  // 256 f32
        PipeBarrier<PIPE_ALL>();
        // softmax, then 8 argmax rounds; the winner is pushed to -inf each round.
        LocalTensor<float> one = uRed_.Get<float>();
        LocalTensor<float> work = uRed_.Get<float>()[64];
        ReduceMax<float>(one, pr, work, N_EXPERTS);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        Adds(pr, pr, -one.GetValue(0), N_EXPERTS);
        Exp(pr, pr, N_EXPERTS);
        ReduceSum<float>(one, pr, work, N_EXPERTS);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        Muls(pr, pr, 1.0f / one.GetValue(0), N_EXPERTS);

        // Scalar top-k is deterministic for ties and avoids reducing a vector of
        // integer-valued float indices through an fp32 reduction tree.
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float sum = 0.0f;
        for (uint32_t j = 0; j < t_->topk; ++j) {
            float best = NEG_INF;
            int32_t bestIndex = 0;
            for (int32_t e = 0; e < N_EXPERTS; ++e) {
                const float value = pr.GetValue(e);
                if (value > best) {
                    best = value;
                    bestIndex = e;
                }
            }
            sel_[j] = bestIndex;
            wts_[j] = best;
            sum += best;
            pr.SetValue(bestIndex, NEG_INF);
        }
        for (uint32_t j = 0; j < t_->topk; ++j) { wts_[j] /= sum; }  // decode.py renormalises
    }

    // One routed expert: gate/up from GM, SwiGLU in UB, down-projection, weighted
    // by wts[j], then an fp32 atomic add so the cores need no reduction tree.
    __aicore__ inline void Expert(uint32_t j)
    {
        const int32_t e = sel_[j];
        SwiGLU(mmGate_, gateGm_[e * D_MODEL * INTER], upGm_[e * D_MODEL * INTER]);
        Cast(uActBf16_.Get<bfloat16_t>(), uSil_.Get<float>(), RoundMode::CAST_RINT, t_->inter);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aActGm_, uActBf16_.Get<bfloat16_t>(), t_->inter);
        FlushOut(aActGm_);
        mmDown_.SetOrgShape(1, D_MODEL, t_->inter);
        mmDown_.SetTail(1, D_MODEL);
        mmDown_.SetTensorA(aActGm_);
        mmDown_.SetTensorB(downGm_[e * INTER * D_MODEL]);     // 28 MB slab
        mmDown_.IterateAll(scGm_[INTER], 0, false, true);
        FlushOut(scGm_);
        LocalTensor<float> y = uVec_.Get<float>();
        DataCopy(y, scGm_[INTER], D_MODEL);
        PipeBarrier<PIPE_ALL>();
        Muls(y, y, wts_[j], D_MODEL);
        PipeBarrier<PIPE_ALL>();
        SetAtomicAdd<float>();
        DataCopy(yGm_, y, D_MODEL);
        SetAtomicNone();
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void SharedExpert()
    {
        SwiGLU(mmSGate_, sGateGm_, sUpGm_);
        Cast(uActBf16_.Get<bfloat16_t>(), uSil_.Get<float>(), RoundMode::CAST_RINT, t_->sharedInter);
        PipeBarrier<PIPE_ALL>();
        DataCopy(aActGm_, uActBf16_.Get<bfloat16_t>(), t_->sharedInter);
        FlushOut(aActGm_);
        mmSDown_.SetOrgShape(1, D_MODEL, t_->sharedInter);
        mmSDown_.SetTail(1, D_MODEL);
        mmSDown_.SetTensorA(aActGm_);
        mmSDown_.SetTensorB(sDownGm_);
        mmSDown_.IterateAll(scGm_[INTER], 0, false, true);
        FlushOut(scGm_);
        LocalTensor<float> y = uVec_.Get<float>();
        DataCopy(y, scGm_[INTER], D_MODEL);
        PipeBarrier<PIPE_ALL>();
        SetAtomicAdd<float>();
        DataCopy(yGm_, y, D_MODEL);                 // the shared expert is not scaled
        SetAtomicNone();
        PipeBarrier<PIPE_ALL>();
    }

    // act = silu(g) * u with g = hn @ Wg, u = hn @ Wu, left in uSil_. The same
    // Matmul object serves both products: the shape is identical, only B moves.
    __aicore__ inline void SwiGLU(MM &mm, const GlobalTensor<bfloat16_t> &wg,
                                  const GlobalTensor<bfloat16_t> &wu)
    {
        LocalTensor<float> g = uAct_.Get<float>();
        LocalTensor<float> u = uUp_.Get<float>();
        LocalTensor<float> act = uSil_.Get<float>();
        mm.SetOrgShape(1, t_->inter, D_MODEL);
        mm.SetTail(1, t_->inter);
        mm.SetTensorA(aHnGm_);
        mm.SetTensorB(wg);
        mm.IterateAll(scGm_, 0, false, true);  // synchronous FIXPIPE: L0C -> GM
        FlushOut(scGm_);
        DataCopy(g, scGm_, t_->inter);
        PipeBarrier<PIPE_ALL>();
        mm.SetTensorB(wu);
        mm.IterateAll(scGm_, 0, false, true);
        FlushOut(scGm_);
        DataCopy(u, scGm_, t_->inter);
        PipeBarrier<PIPE_ALL>();
        // g / (1 + exp(-g)) * u, the same three steps as reference.py::silu
        const int32_t inter = (int32_t)t_->inter;
        Muls(act, g, -1.0f, inter);
        Exp(act, act, inter);
        Adds(act, act, 1.0f, inter);
        Div(act, g, act, inter);
        Mul(act, act, u, inter);
    }

    // h = h_in + y, in fp32, then cast; runs after the barrier.
    __aicore__ inline void Finish()
    {
        LocalTensor<float> y = uVec_.Get<float>();
        LocalTensor<float> hi = uGam_.Get<float>();
        LocalTensor<bfloat16_t> hb = uHn_.Get<bfloat16_t>();
        DataCopy(y, yGm_, D_MODEL);
        DataCopy(hb, hGm_, D_MODEL);
        PipeBarrier<PIPE_ALL>();
        Cast(hi, hb, RoundMode::CAST_NONE, D_MODEL);
        PipeBarrier<PIPE_ALL>();
        Add(y, y, hi, D_MODEL);
        PipeBarrier<PIPE_ALL>();
        Cast(hb, y, RoundMode::CAST_RINT, D_MODEL);
        PipeBarrier<PIPE_ALL>();
        DataCopy(hGm_, hb, D_MODEL);
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> uHn_, uActBf16_;
    TBuf<TPosition::VECCALC> uVec_, uGam_, uSq_, uAct_, uUp_, uSil_, uPr_, uSel_, uRed_;
    MM mmRouter_, mmGate_, mmDown_, mmSGate_, mmSDown_;
    // REGIST_MATMUL_OBJ retains this pointer; a helper-local tiling would die
    // when GemmInit returns and the device faults inside Matmul setup.
    TCubeTiling cubeRouter_, cubeGate_, cubeDown_, cubeSGate_, cubeSDown_;
    GlobalTensor<bfloat16_t> hGm_, routerGm_, gateGm_, upGm_, downGm_, sGateGm_, sUpGm_, sDownGm_;
    GlobalTensor<bfloat16_t> aHnGm_, aActGm_;
    GlobalTensor<float> normGm_, yGm_, scGm_;
    int32_t sel_[TOPK];
    float wts_[TOPK];
    const __gm__ MoeFfnTilingData *t_;
};

extern "C" __global__ __aicore__ void moe_ffn_fused(
    GM_ADDR hInOut, GM_ADDR ffnNorm, GM_ADDR wRouter, GM_ADDR expGate, GM_ADDR expUp,
    GM_ADDR expDown, GM_ADDR wSGate, GM_ADDR wSup, GM_ADDR wSDown, GM_ADDR yAcc,
    GM_ADDR scratch, GM_ADDR workspace, GM_ADDR tiling)
{
    const __gm__ MoeFfnTilingData *tilingData = reinterpret_cast<const __gm__ MoeFfnTilingData *>(tiling);
    MoeFfnFused op;
    op.Init(hInOut, ffnNorm, wRouter, expGate, expUp, expDown, wSGate, wSup, wSDown, yAcc,
            scratch, tilingData);
    op.Run();
}
