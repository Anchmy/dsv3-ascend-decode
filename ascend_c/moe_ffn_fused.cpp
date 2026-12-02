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
#include "kernel_operator.h"
#include "register/tilingdata_base.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

namespace {
constexpr int32_t D_MODEL = 7168, N_EXPERTS = 256, TOPK = 8;
constexpr int32_t INTER   = 2048;   // moe_intermediate, buffer bound
constexpr float   EPS     = 1e-6f;
constexpr float   NEG_INF = -3.0e38f;
}  // namespace

BEGIN_TILING_DATA_DEF(MoeFfnTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, nExperts)
    TILING_DATA_FIELD_DEF(uint32_t, topk)
    TILING_DATA_FIELD_DEF(uint32_t, inter)
    TILING_DATA_FIELD_DEF(uint32_t, sharedInter)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, routerCube)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, gateCube)    // gate and up share it
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, downCube)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, sGateCube)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, sDownCube)
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MoeFfnFused, MoeFfnTilingData)

using AType    = MatmulType<TPosition::TSCM, CubeFormat::ND, bfloat16_t>;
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
                                GM_ADDR scratch, const MoeFfnTilingData &t)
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
        scGm_.SetGlobalBuffer((__gm__ float *)scratch, INTER + D_MODEL);

        pipe_.InitBuffer(aHn_, D_MODEL * sizeof(bfloat16_t));     // A of every GEMM here
        pipe_.InitBuffer(aAct_, INTER * sizeof(bfloat16_t));      // A of the down GEMMs
        pipe_.InitBuffer(uVec_, D_MODEL * sizeof(float));         // h_in / hn / y
        pipe_.InitBuffer(uGam_, D_MODEL * sizeof(float));         // ffn_norm, later h_in
        pipe_.InitBuffer(uSq_, D_MODEL * sizeof(float));          // squares for the RMS
        pipe_.InitBuffer(uAct_, INTER * sizeof(float));           // gate, then act
        pipe_.InitBuffer(uUp_, INTER * sizeof(float));            // u
        pipe_.InitBuffer(uSil_, INTER * sizeof(float));           // silu(g) * u
        pipe_.InitBuffer(uPr_, N_EXPERTS * sizeof(float));        // logits, then probs
        pipe_.InitBuffer(uSel_, 3 * N_EXPERTS * sizeof(float) + 256);   // mask|idxv|pos|cmp
        pipe_.InitBuffer(uRed_, 1024 * sizeof(float));            // scalars, reduce work

        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmRouter_, &t_.routerCube);
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmGate_, &t_.gateCube);
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmDown_, &t_.downCube);
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmSGate_, &t_.sGateCube);
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmSDown_, &t_.sDownCube);
    }

    __aicore__ inline void Process()
    {
        const uint32_t core = GetBlockIdx();
        const uint32_t coreNum = GetBlockNum();
        Router();                        // hn into L1, idx/wts into scalar registers

        for (uint32_t j = core; j < t_.topk; j += coreNum) { Expert(j); }
        if (core == 0) { SharedExpert(); }

        SyncAll();                       // every atomic add into yGm_ has landed
        if (core == 0) { Finish(); }
    }

private:
    // RMSNorm + router + softmax + 8 masked argmax rounds, replicated on every
    // core: 1.8M MACs (~470 cube cycles) is cheaper than handing 256 logits and
    // 8 indices across cores before the expert phase can start.
    __aicore__ inline void Router()
    {
        LocalTensor<bfloat16_t> hb = aHn_.Get<bfloat16_t>();
        LocalTensor<float> h = uVec_.Get<float>();
        LocalTensor<float> gam = uGam_.Get<float>();
        LocalTensor<float> red = uRed_.Get<float>();
        DataCopy(hb, hGm_, D_MODEL);                     // MTE2: GM bf16 -> L1
        DataCopy(gam, normGm_, D_MODEL);
        Cast(h, hb, RoundMode::CAST_NONE, D_MODEL);      // L1 -> UB, fp32
        LocalTensor<float> sq = uSq_.Get<float>();
        Mul(sq, h, h, D_MODEL);
        ReduceSum<float>(red, sq, red[8], D_MODEL);      // 896 floats of work at red[8]
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float rstd = 1.0f / sqrtf(red.GetValue(0) / (float)D_MODEL + EPS);
        Muls(h, h, rstd, D_MODEL);
        Mul(h, h, gam, D_MODEL);
        Cast(hb, h, RoundMode::CAST_RINT, D_MODEL);      // UB -> L1

        mmRouter_.SetOrgShape(1, N_EXPERTS, D_MODEL);
        mmRouter_.SetTail(1, N_EXPERTS, D_MODEL);
        mmRouter_.SetTensorA(hb);
        mmRouter_.SetTensorB(routerGm_);
        mmRouter_.IterateAll(scGm_);
        LocalTensor<float> pr = uPr_.Get<float>();
        DataCopy(pr, scGm_, N_EXPERTS);                  // 256 f32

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

        LocalTensor<float> mask = uSel_.Get<float>();
        LocalTensor<float> idxv = uSel_.Get<float>()[N_EXPERTS];
        LocalTensor<float> pos = uSel_.Get<float>()[2 * N_EXPERTS];
        LocalTensor<uint8_t> cmp = uSel_.Get<uint8_t>()[3 * N_EXPERTS * sizeof(float)];
        DataCopy(mask, pr, N_EXPERTS);
        CreateVecIndex(idxv, 0, N_EXPERTS);              // 0..255, read-only
        float sum = 0.0f;
        for (uint32_t j = 0; j < t_.topk; ++j) {
            ReduceMax<float>(one, mask, work, N_EXPERTS);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            CompareScalar(cmp, mask, one.GetValue(0), CMPMODE::EQ, N_EXPERTS);
            Select(pos, cmp, idxv, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, N_EXPERTS);
            ReduceSum<float>(one, pos, work, N_EXPERTS); // lane number of the winner
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            sel_[j] = (int32_t)(one.GetValue(0) + 0.5f); // unique max assumed
            wts_[j] = pr.GetValue(sel_[j]);
            sum += wts_[j];
            mask.SetValue(sel_[j], NEG_INF);
        }
        for (uint32_t j = 0; j < t_.topk; ++j) { wts_[j] /= sum; }  // decode.py renormalises
    }

    // One routed expert: gate/up from GM, SwiGLU in UB, down-projection, weighted
    // by wts[j], then an fp32 atomic add so the cores need no reduction tree.
    __aicore__ inline void Expert(uint32_t j)
    {
        const int32_t e = sel_[j];
        SwiGLU(gateGm_[e * D_MODEL * INTER], upGm_[e * D_MODEL * INTER]);
        Cast(aAct_.Get<bfloat16_t>(), uSil_.Get<float>(), RoundMode::CAST_RINT, t_.inter);
        mmDown_.SetOrgShape(1, D_MODEL, t_.inter);
        mmDown_.SetTail(1, D_MODEL, t_.inter);
        mmDown_.SetTensorA(aAct_.Get<bfloat16_t>());
        mmDown_.SetTensorB(downGm_[e * INTER * D_MODEL]);     // 28 MB slab
        mmDown_.IterateAll(scGm_[INTER]);
        LocalTensor<float> y = uVec_.Get<float>();
        DataCopy(y, scGm_[INTER], D_MODEL);
        Muls(y, y, wts_[j], D_MODEL);
        SetAtomicAdd<float>();
        DataCopy(yGm_, y, D_MODEL);
        SetAtomicNone();
    }

    __aicore__ inline void SharedExpert()
    {
        SwiGLU(sGateGm_, sUpGm_);
        Cast(aAct_.Get<bfloat16_t>(), uSil_.Get<float>(), RoundMode::CAST_RINT, t_.sharedInter);
        mmSDown_.SetOrgShape(1, D_MODEL, t_.sharedInter);
        mmSDown_.SetTail(1, D_MODEL, t_.sharedInter);
        mmSDown_.SetTensorA(aAct_.Get<bfloat16_t>());
        mmSDown_.SetTensorB(sDownGm_);
        mmSDown_.IterateAll(scGm_[INTER]);
        LocalTensor<float> y = uVec_.Get<float>();
        DataCopy(y, scGm_[INTER], D_MODEL);
        SetAtomicAdd<float>();
        DataCopy(yGm_, y, D_MODEL);                 // the shared expert is not scaled
        SetAtomicNone();
    }

    // act = silu(g) * u with g = hn @ Wg, u = hn @ Wu, left in uSil_. The same
    // Matmul object serves both products: the shape is identical, only B moves.
    __aicore__ inline void SwiGLU(const GlobalTensor<bfloat16_t> &wg,
                                  const GlobalTensor<bfloat16_t> &wu)
    {
        LocalTensor<float> g = uAct_.Get<float>();
        LocalTensor<float> u = uUp_.Get<float>();
        LocalTensor<float> act = uSil_.Get<float>();
        mmGate_.SetOrgShape(1, t_.inter, D_MODEL);
        mmGate_.SetTail(1, t_.inter, D_MODEL);
        mmGate_.SetTensorA(aHn_.Get<bfloat16_t>());
        mmGate_.SetTensorB(wg);
        mmGate_.IterateAll(scGm_);                  // FIXPIPE: L0C -> GM
        DataCopy(g, scGm_, t_.inter);
        mmGate_.SetTensorB(wu);
        mmGate_.IterateAll(scGm_);
        DataCopy(u, scGm_, t_.inter);
        // g / (1 + exp(-g)) * u, the same three steps as reference.py::silu
        Muls(act, g, -1.0f, t_.inter);
        Exp(act, act, t_.inter);
        Adds(act, act, 1.0f, t_.inter);
        Div(act, g, act, t_.inter);
        Mul(act, act, u, t_.inter);
    }

    // h = h_in + y, in fp32, then cast; runs after the barrier.
    __aicore__ inline void Finish()
    {
        LocalTensor<float> y = uVec_.Get<float>();
        LocalTensor<float> hi = uGam_.Get<float>();
        LocalTensor<bfloat16_t> hb = aHn_.Get<bfloat16_t>();
        DataCopy(y, yGm_, D_MODEL);
        DataCopy(hb, hGm_, D_MODEL);
        Cast(hi, hb, RoundMode::CAST_NONE, D_MODEL);
        Add(y, y, hi, D_MODEL);
        Cast(hb, y, RoundMode::CAST_RINT, D_MODEL);
        DataCopy(hGm_, hb, D_MODEL);
    }

    TPipe pipe_;
    TBuf<TPosition::A1> aHn_, aAct_;
    TBuf<TPosition::VECCALC> uVec_, uGam_, uSq_, uAct_, uUp_, uSil_, uPr_, uSel_, uRed_;
    MM mmRouter_, mmGate_, mmDown_, mmSGate_, mmSDown_;
    GlobalTensor<bfloat16_t> hGm_, routerGm_, gateGm_, upGm_, downGm_, sGateGm_, sUpGm_, sDownGm_;
    GlobalTensor<float> normGm_, yGm_, scGm_;
    int32_t sel_[TOPK];
    float wts_[TOPK];
    MoeFfnTilingData t_;
};

extern "C" __global__ __aicore__ void moe_ffn_fused(
    GM_ADDR hInOut, GM_ADDR ffnNorm, GM_ADDR wRouter, GM_ADDR expGate, GM_ADDR expUp,
    GM_ADDR expDown, GM_ADDR wSGate, GM_ADDR wSup, GM_ADDR wSDown, GM_ADDR yAcc,
    GM_ADDR scratch, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    MoeFfnFused op;
    op.Init(hInOut, ffnNorm, wRouter, expGate, expUp, expDown, wSGate, wSup, wSDown, yAcc,
            scratch, tilingData);
    op.Process();
}
