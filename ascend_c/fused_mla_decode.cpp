// fused_mla_decode.cpp -- residual add, RMSNorm, QKV projection, RoPE and the
// latent-cache append for one MLA layer, in a single launch.
//
// Mirrors kernels/emulated/decode.py::attn_pre (plan.fused == true): the
// emulator's rmsnorm / qkv_proj / rope_append kernels are one launch here, so
// hn and qa never reach GM -- only q and the two cache rows do.
//
// Pipeline: MTE2 h, gamma -> VEC (square, ReduceSum, *rsqrt(mean+eps), *gamma)
// -> MTE3 hn to L1 -> CUBE qa = hn @ W_DQ (K=7168) -> FIXPIPE L0C->GM -> MTE2
// back -> VEC q_norm -> MTE3 to L1 -> CUBE q_tile = qa @ W_UQ[:, n0:n1] -> VEC
// rotate-half on the 64 rope lanes of each head -> MTE3 q to GM.
//
// GEMM epilogues pass through GM because the public Matmul API writes L0C to GM
// before MTE2 can bring a tile back to UB. decode.py::gemm returns the
// accumulator as an array, i.e. it assumes an L0C->UB path the public API does
// not expose; the traffic here is one tile larger, and no number in the project
// is derived from this file.
#include <cstdint>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/matmul/matmul_intf.h"

// The KFC registration inside Matmul::Init declares server/asEnableMixDualMaster
// in the calling scope, so each GEMM needs its own function body to live in.
template <typename M>
__aicore__ inline void GemmInit(M &m, const __gm__ TCubeTiling *t, AscendC::TPipe *p)
{
    m.Init(t, p);
}

using namespace AscendC;

namespace {
constexpr int32_t D_MODEL = 7168, Q_LORA = 1536, N_HEADS = 128, NOPE = 128, ROPE = 64;
constexpr int32_t HEAD_DIM  = NOPE + ROPE;             // 192
constexpr int32_t Q_OUT     = N_HEADS * HEAD_DIM;      // 24576
constexpr int32_t KV_LORA   = 512;
constexpr int32_t KV_OUT    = KV_LORA + ROPE;          // 576
constexpr int32_t ROPE_HALF = ROPE / 2;                // 32 rotate-half pairs
constexpr int32_t MAX_TILE  = 1536;                    // headsPerTile * 192
constexpr float   EPS       = 1e-6f;
constexpr float   LN_THETA  = 9.2103404f;              // ln(10000)
constexpr float   ROPE_STEP = -2.0f * LN_THETA / ROPE; // exponent step per lane
}  // namespace

// Filled by the host tiling function; GET_TILING_DATA copies it back in.
struct FusedMlaTilingData {
    uint32_t layer;
    uint32_t pos;
    uint32_t slots;
    uint32_t headsPerTile;
    uint32_t qTiles;
    TCubeTiling dqCube;
    TCubeTiling uqCube;
    TCubeTiling kvCube;
};
// A is resident in L1 (TSCM) because this kernel produces it; B is the weight
// slab in GM; C is fp32 in GM so the vector stage can pick it up.
using AType    = MatmulType<TPosition::TSCM, CubeFormat::ND, bfloat16_t>;
using BType    = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using CType    = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using MM       = Matmul<AType, BType, CType, BiasType>;

class FusedMlaDecode {
public:
    __aicore__ inline FusedMlaDecode() {}

    __aicore__ inline void Init(GM_ADDR h, GM_ADDR attnNorm, GM_ADDR wDq, GM_ADDR qNorm,
                                GM_ADDR wUq, GM_ADDR wDkv, GM_ADDR kvNorm, GM_ADDR cacheC,
                                GM_ADDR cacheKr, GM_ADDR qOut, GM_ADDR scratch,
                                const __gm__ FusedMlaTilingData *t)
    {
        t_ = t;
        hGm_.SetGlobalBuffer((__gm__ float *)h, D_MODEL);
        normGm_.SetGlobalBuffer((__gm__ float *)attnNorm, D_MODEL);
        qnGm_.SetGlobalBuffer((__gm__ float *)qNorm, Q_LORA);
        kvnGm_.SetGlobalBuffer((__gm__ float *)kvNorm, KV_LORA);
        dqGm_.SetGlobalBuffer((__gm__ bfloat16_t *)wDq, (uint64_t)D_MODEL * Q_LORA);
        uqGm_.SetGlobalBuffer((__gm__ bfloat16_t *)wUq, (uint64_t)Q_LORA * Q_OUT);
        dkvGm_.SetGlobalBuffer((__gm__ bfloat16_t *)wDkv, (uint64_t)D_MODEL * KV_OUT);
        cGm_.SetGlobalBuffer((__gm__ bfloat16_t *)cacheC, (uint64_t)t_->slots * KV_LORA);
        krGm_.SetGlobalBuffer((__gm__ bfloat16_t *)cacheKr, (uint64_t)t_->slots * ROPE);
        qGm_.SetGlobalBuffer((__gm__ bfloat16_t *)qOut, Q_OUT);
        scratchGm_.SetGlobalBuffer((__gm__ float *)scratch, (uint64_t)t_->qTiles * MAX_TILE);

        pipe_.InitBuffer(inQ_, 2, D_MODEL * sizeof(float));     // h, attn_norm
        pipe_.InitBuffer(cq_, 2, MAX_TILE * sizeof(float));     // GEMM epilogue tiles
        pipe_.InitBuffer(yBuf_, D_MODEL * sizeof(float));       // norm dest / squares
        pipe_.InitBuffer(bBuf_, D_MODEL * sizeof(bfloat16_t));
        pipe_.InitBuffer(qgBuf_, Q_LORA * sizeof(float));
        pipe_.InitBuffer(kvgBuf_, KV_LORA * sizeof(float));
        pipe_.InitBuffer(redBuf_, 1088 * sizeof(float));        // scalar + reduce work
        pipe_.InitBuffer(csBuf_, ROPE * sizeof(float));         // cos[32] | sin[32]
        pipe_.InitBuffer(rBuf_, 2 * ROPE_HALF * sizeof(float));
        pipe_.InitBuffer(oBuf_, ROPE * sizeof(float));          // one roped head
        pipe_.InitBuffer(aBuf_, D_MODEL * sizeof(bfloat16_t));  // L1: hn
        pipe_.InitBuffer(qaBuf_, Q_LORA * sizeof(bfloat16_t));  // L1: qa

        GemmInit(mmDq_, &t_->dqCube, &pipe_);
        GemmInit(mmUq_, &t_->uqCube, &pipe_);
        GemmInit(mmKv_, &t_->kvCube, &pipe_);
    }

    __aicore__ inline void Process()
    {
        const uint32_t coreIdx = GetBlockIdx();
        const uint32_t coreNum = GetBlockNum();
        NormAndStage();                     // replicated per core: cheaper than a sync
        StageQa();
        if (coreIdx == 0) { KvRow(); }      // 7168x576: one core, ~1k cube cycles

        uint32_t tile = coreIdx;
        if (tile < t_->qTiles) { Issue(tile); }
        for (; tile < t_->qTiles; tile += coreNum) {
            LocalTensor<float> x = cq_.DeQue<float>();
            const uint32_t next = tile + coreNum;
            if (next < t_->qTiles) { Issue(next); }   // MTE2 of `next` overlaps this VEC stage
            Epilogue(tile, x);
            cq_.FreeTensor(x);
        }
    }

private:
    // hn: residual read, RMSNorm, bf16 hand-off into L1 (A of every GEMM below).
    __aicore__ inline void NormAndStage()
    {
        LocalTensor<float> hUb = inQ_.AllocTensor<float>();
        DataCopy(hUb, hGm_, D_MODEL);
        inQ_.EnQue(hUb);
        LocalTensor<float> gUb = inQ_.AllocTensor<float>();
        DataCopy(gUb, normGm_, D_MODEL);
        inQ_.EnQue(gUb);
        hUb = inQ_.DeQue<float>();
        gUb = inQ_.DeQue<float>();
        RmsNormRow(yBuf_.Get<float>(), hUb, gUb, D_MODEL);
        LocalTensor<bfloat16_t> hb = bBuf_.Get<bfloat16_t>();
        Cast(hb, yBuf_.Get<float>(), RoundMode::CAST_RINT, D_MODEL);
        DataCopy(aBuf_.Get<bfloat16_t>(), hb, D_MODEL);   // UB -> L1
        inQ_.FreeTensor(hUb);
        inQ_.FreeTensor(gUb);
        DataCopy(qgBuf_.Get<float>(), qnGm_, Q_LORA);
        DataCopy(kvgBuf_.Get<float>(), kvnGm_, KV_LORA);
        BuildRopeTable();
    }

    // qa = RMSNorm(hn @ W_DQ), left in L1 as the A of the up-projection.
    __aicore__ inline void StageQa()
    {
        LocalTensor<float> o = cq_.AllocTensor<float>();
        mmDq_.SetOrgShape(1, Q_LORA, D_MODEL);
        mmDq_.SetTail(1, Q_LORA, D_MODEL);
        mmDq_.SetTensorA(aBuf_.Get<bfloat16_t>());
        mmDq_.SetTensorB(dqGm_);
        mmDq_.IterateAll(scratchGm_);              // FIXPIPE: L0C -> GM
        DataCopy(o, scratchGm_, Q_LORA);           // MTE2: GM -> UB
        cq_.EnQue(o);
        LocalTensor<float> x = cq_.DeQue<float>();
        RmsNormRow(yBuf_.Get<float>(), x, qgBuf_.Get<float>(), Q_LORA);
        LocalTensor<bfloat16_t> nb = bBuf_.Get<bfloat16_t>();
        Cast(nb, yBuf_.Get<float>(), RoundMode::CAST_RINT, Q_LORA);
        DataCopy(qaBuf_.Get<bfloat16_t>(), nb, Q_LORA);
        cq_.FreeTensor(x);
    }

    // The latent row of this position: c = RMSNorm(kv[:512]), kr = RoPE(kv[512:]).
    __aicore__ inline void KvRow()
    {
        LocalTensor<float> o = cq_.AllocTensor<float>();
        mmKv_.SetOrgShape(1, KV_OUT, D_MODEL);
        mmKv_.SetTail(1, KV_OUT, D_MODEL);
        mmKv_.SetTensorA(aBuf_.Get<bfloat16_t>());   // hn, not qa
        mmKv_.SetTensorB(dkvGm_);
        mmKv_.IterateAll(scratchGm_);
        DataCopy(o, scratchGm_, KV_OUT);
        cq_.EnQue(o);
        LocalTensor<float> x = cq_.DeQue<float>();
        LocalTensor<bfloat16_t> yb = bBuf_.Get<bfloat16_t>();
        RmsNormRow(yBuf_.Get<float>(), x, kvgBuf_.Get<float>(), KV_LORA);
        RopeHead(x[KV_LORA]);
        Cast(yb, yBuf_.Get<float>(), RoundMode::CAST_RINT, KV_LORA);
        Cast(yb[KV_LORA], oBuf_.Get<float>(), RoundMode::CAST_RINT, ROPE);
        const uint64_t row = (uint64_t)t_->layer * t_->slots + t_->pos;
        DataCopy(cGm_[row * KV_LORA], yb, KV_LORA);
        DataCopy(krGm_[row * ROPE], yb[KV_LORA], ROPE);
        cq_.FreeTensor(x);
    }

    // One output tile: a column slab of W_UQ. Organ shape stays 1 x 24576 x 1536
    // so the cube strides B correctly; SetTail narrows it to this tile.
    __aicore__ inline void Issue(uint32_t tile)
    {
        const int32_t n = (int32_t)t_->headsPerTile * HEAD_DIM;
        LocalTensor<float> o = cq_.AllocTensor<float>();
        mmUq_.SetOrgShape(1, Q_OUT, Q_LORA);
        mmUq_.SetTail(1, n, Q_LORA);
        mmUq_.SetTensorA(qaBuf_.Get<bfloat16_t>());
        mmUq_.SetTensorB(uqGm_[tile * n]);         // B[:, n0:n1] via pointer offset
        mmUq_.IterateAll(scratchGm_[tile * MAX_TILE]);
        DataCopy(o, scratchGm_[tile * MAX_TILE], n);
        cq_.EnQue(o);
    }

    __aicore__ inline void Epilogue(uint32_t tile, const LocalTensor<float> &x)
    {
        const int32_t n = (int32_t)t_->headsPerTile * HEAD_DIM;
        LocalTensor<bfloat16_t> yb = bBuf_.Get<bfloat16_t>();
        Cast(yb, x, RoundMode::CAST_RINT, n);
        for (int32_t h = 0; h < (int32_t)t_->headsPerTile; ++h) {
            const int32_t o = h * HEAD_DIM + NOPE;
            RopeHead(x[o]);                                    // 64 lanes
            Cast(yb[o], oBuf_.Get<float>(), RoundMode::CAST_RINT, ROPE);
        }
        DataCopy(qGm_[tile * n], yb, n);
    }

    // x * rsqrt(mean(x^2) + eps) * gamma: the four steps of reference.py::rmsnorm.
    __aicore__ inline void RmsNormRow(const LocalTensor<float> &dst, const LocalTensor<float> &src,
                                      const LocalTensor<float> &gamma, int32_t n)
    {
        LocalTensor<float> sq = yBuf_.Get<float>();  // shared with dst; dst is written last
        LocalTensor<float> red = redBuf_.Get<float>();
        Mul(sq, src, src, n);
        ReduceSum<float>(red, sq, red[64], n);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float rstd = 1.0f / sqrt(red.GetValue(0) / (float)n + EPS);
        Muls(dst, src, rstd, n);
        Mul(dst, dst, gamma, n);
    }

    // cos/sin of pos*theta^(-2i/64) for i < 32, shared by the q and kv rope slices.
    __aicore__ inline void BuildRopeTable()
    {
        LocalTensor<float> idx = redBuf_.Get<float>();
        LocalTensor<float> cs = csBuf_.Get<float>();
        CreateVecIndex(idx, 0.0f, ROPE_HALF);
        Muls(idx, idx, ROPE_STEP, ROPE_HALF);
        Exp(idx, idx, ROPE_HALF);
        Muls(idx, idx, (float)(int32_t)t_->pos, ROPE_HALF);
        Cos(cs, idx, ROPE_HALF);
        Sin(cs[ROPE_HALF], idx, ROPE_HALF);
    }

    // GPT-NeoX rotate-half on one head: out[i] = x[i]*c - x[i+32]*s,
    // out[i+32] = x[i+32]*c + x[i]*s.
    __aicore__ inline void RopeHead(const LocalTensor<float> &src)
    {
        LocalTensor<float> t = rBuf_.Get<float>();
        LocalTensor<float> out = oBuf_.Get<float>();
        LocalTensor<float> cs = csBuf_.Get<float>();
        Mul(t, src, cs, ROPE_HALF);
        Mul(t[ROPE_HALF], src[ROPE_HALF], cs[ROPE_HALF], ROPE_HALF);
        Sub(out, t, t[ROPE_HALF], ROPE_HALF);
        Mul(t, src[ROPE_HALF], cs, ROPE_HALF);
        Mul(t[ROPE_HALF], src, cs[ROPE_HALF], ROPE_HALF);
        Add(out[ROPE_HALF], t, t[ROPE_HALF], ROPE_HALF);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> inQ_, cq_;
    TBuf<TPosition::VECCALC> yBuf_, bBuf_, qgBuf_, kvgBuf_, redBuf_, csBuf_, rBuf_, oBuf_;
    TBuf<TPosition::A1> aBuf_, qaBuf_;
    MM mmDq_, mmUq_, mmKv_;
    GlobalTensor<float> hGm_, normGm_, qnGm_, kvnGm_, scratchGm_;
    GlobalTensor<bfloat16_t> dqGm_, uqGm_, dkvGm_, cGm_, krGm_, qGm_;
    const __gm__ FusedMlaTilingData *t_;
};

extern "C" __global__ __aicore__ void fused_mla_decode(
    GM_ADDR h, GM_ADDR attnNorm, GM_ADDR wDq, GM_ADDR qNorm, GM_ADDR wUq, GM_ADDR wDkv,
    GM_ADDR kvNorm, GM_ADDR cacheC, GM_ADDR cacheKr, GM_ADDR qOut, GM_ADDR scratch,
    GM_ADDR tiling)
{
    const __gm__ FusedMlaTilingData *tilingData = reinterpret_cast<const __gm__ FusedMlaTilingData *>(tiling);
    FusedMlaDecode op;
    op.Init(h, attnNorm, wDq, qNorm, wUq, wDkv, kvNorm, cacheC, cacheKr, qOut, scratch,
            tilingData);
    op.Process();
}
