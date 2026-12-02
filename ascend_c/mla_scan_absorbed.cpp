// mla_scan_absorbed.cpp -- absorbed MLA decode scan with a split-KV over the
// latent cache, plus the log-sum-exp merge that finishes the attention output.
//
// Mirrors kernels/emulated/decode.py::attention with plan.mode == "absorbed".
// A work item is (part, head group): the part owns rows [p0, p1) of [0, s) of
// the cache, the head group owns 32 of the 128 heads.
//   CUBE QT  = q_nope @ W_UK[hg]      1 x 128 x (32*512), replicated per core
//   MTE2 C   chunk rows -> L1         A of the score GEMM
//   CUBE s1  = C_chunk @ QT^T         (32, chunk)
//   CUBE s2  = q_rope @ KR_chunk^T    same tile, added in
//   VEC  online softmax over the chunk: m_new, alpha, p, l
//   CUBE pv  = p @ C_chunk            acc += pv
//   MTE3 (m, l, acc) -> fp32 workspace, one slot per part
// then mla_scan_merge() combines exactly:
//   m_all = max_p m_p; denom = sum_p l_p*exp(m_p-m_all)
//   acc = sum_p acc_p*exp(m_p-m_all); o = (acc/denom) @ W_UV -> (128,128)
//
// Two accumulation strategies, selected by tiling.atomicMode:
//   0 (default, what the emulator models) -- acc stays in UB, is rescaled by
//     alpha and written to the workspace; decode.py::attention issues
//     kernel("lse_merge", overlap=False) for split_kv > 1, which is this path
//     plus mla_scan_merge.
//   1 -- the pv GEMM accumulates into an fp32 GM buffer under
//     SetAtomicAdd<float>(): no UB round trip, no merge launch. Exact only when
//     the running max cannot change inside a part (chunk == part, or after a max
//     pre-pass), because an fp32 GM accumulator cannot be rescaled by alpha.
//
// W_UK is stored (nope, kv_lora, n_heads) and W_UV (kv_lora, v_head, n_heads);
// both need their two inner axes swapped to head-major before use as a B
// operand. That is a weight-layout pass, assumed already done, not done here.
#include "kernel_operator.h"
#include "register/tilingdata_base.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

namespace {
constexpr int32_t NH = 128, NOPE = 128, ROPE = 64, KV = 512, V = 128;
constexpr int32_t H_TILE  = 32;    // heads per scan work item
constexpr int32_t MERGE_H = 8;     // heads per core in the merge
constexpr int32_t CHUNK   = 128;   // rows per flash step: 128*512 bf16 = 128 KB of L1
constexpr float   NEG_INF = -3.0e38f;
}  // namespace

BEGIN_TILING_DATA_DEF(MlaScanTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, splitKv)
    TILING_DATA_FIELD_DEF(uint32_t, chunk)       // <= CHUNK
    TILING_DATA_FIELD_DEF(uint32_t, kvLen)       // s: valid cache rows
    TILING_DATA_FIELD_DEF(uint32_t, atomicMode)  // 1: SetAtomicAdd, no merge launch
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, qtCube)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, s1Cube)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, s2Cube)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, pvCube)
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MlaScanAbsorbed, MlaScanTilingData)

BEGIN_TILING_DATA_DEF(MlaMergeTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, splitKv)
    TILING_DATA_FIELD_DEF(uint32_t, headsPerCore)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, uvCube)
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MlaScanMerge, MlaMergeTilingData)

// A is always produced on chip (cache rows, p, q, acc), so it is L1-resident.
// The score and pv B operands are stored (rows, K) row-major and read
// transposed, hence ISTRANS on the B type.
using AType    = MatmulType<TPosition::TSCM, CubeFormat::ND, bfloat16_t>;
using BType    = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using BTypeT   = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using CType    = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using MM       = Matmul<AType, BType, CType, BiasType>;
using MMT      = Matmul<AType, BTypeT, CType, BiasType>;

class MlaScanAbsorbed {
public:
    __aicore__ inline MlaScanAbsorbed() {}

    __aicore__ inline void Init(GM_ADDR qNope, GM_ADDR qRope, GM_ADDR wUk, GM_ADDR cacheC,
                                GM_ADDR cacheKr, GM_ADDR ws, GM_ADDR scratch,
                                const MlaScanTilingData &t)
    {
        t_ = t;
        qnGm_.SetGlobalBuffer((__gm__ bfloat16_t *)qNope, NOPE);
        qrGm_.SetGlobalBuffer((__gm__ bfloat16_t *)qRope, ROPE);
        ukGm_.SetGlobalBuffer((__gm__ bfloat16_t *)wUk, (uint64_t)NOPE * NH * KV);
        cGm_.SetGlobalBuffer((__gm__ bfloat16_t *)cacheC, (uint64_t)t_.kvLen * KV);
        krGm_.SetGlobalBuffer((__gm__ bfloat16_t *)cacheKr, (uint64_t)t_.kvLen * ROPE);
        // per part: m[NH] | l[NH] | acc[NH*KV], fp32
        wsGm_.SetGlobalBuffer((__gm__ float *)ws, (uint64_t)t_.splitKv * NH * (2 + KV));
        // scratch: pv[H_TILE*KV] | s1[H_TILE*CHUNK] | s2[H_TILE*CHUNK] | qt[H_TILE*KV]
        gmGm_.SetGlobalBuffer((__gm__ float *)scratch,
                              (uint64_t)(2 * H_TILE * KV + 2 * H_TILE * CHUNK));
        pvGm_ = gmGm_;
        s1Gm_ = gmGm_[H_TILE * KV];
        s2Gm_ = gmGm_[H_TILE * KV + H_TILE * CHUNK];
        qtGm_ = gmGm_[H_TILE * KV + 2 * H_TILE * CHUNK];

        pipe_.InitBuffer(aC_, t_.chunk * KV * sizeof(bfloat16_t));    // A of s1
        pipe_.InitBuffer(aQ_, (NOPE + ROPE) * sizeof(bfloat16_t));    // q_nope | q_rope
        pipe_.InitBuffer(aP_, H_TILE * CHUNK * sizeof(float));        // A of pv
        pipe_.InitBuffer(uS_, H_TILE * CHUNK * sizeof(float));        // scores
        pipe_.InitBuffer(uP_, H_TILE * CHUNK * sizeof(float));        // p
        pipe_.InitBuffer(uA_, H_TILE * KV * sizeof(float));           // acc
        pipe_.InitBuffer(uMl_, 2 * H_TILE * sizeof(float));           // m | l
        pipe_.InitBuffer(uSc_, 192 * sizeof(float));                  // one, rmax, rsum, work

        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmQt_, &t_.qtCube);
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmS1_, &t_.s1Cube);
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmS2_, &t_.s2Cube);
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmPv_, &t_.pvCube);
    }

    __aicore__ inline void Process()
    {
        const uint32_t workId = GetBlockIdx();
        const uint32_t part = workId % t_.splitKv;
        const uint32_t hg = workId / t_.splitKv;              // NH/H_TILE groups
        if (hg >= (uint32_t)(NH / H_TILE)) { return; }

        const uint32_t s = t_.kvLen;
        const uint32_t per = (s + t_.splitKv - 1) / t_.splitKv;
        const uint32_t p0 = part * per;
        const uint32_t p1 = (p0 + per < s) ? p0 + per : s;
        if (p0 >= p1) { return; }

        Qt(hg);
        LocalTensor<float> m = uMl_.Get<float>();
        LocalTensor<float> l = uMl_.Get<float>()[H_TILE];
        LocalTensor<float> acc = uA_.Get<float>();
        Duplicate(m, NEG_INF, H_TILE);
        Duplicate(l, 0.0f, H_TILE);
        Duplicate(acc, 0.0f, H_TILE * KV);
        if (t_.atomicMode == 1) { SetAtomicAdd<float>(); }

        for (uint32_t r = p0; r < p1; r += t_.chunk) {
            const uint32_t n = (r + t_.chunk < p1) ? t_.chunk : (p1 - r);
            LocalTensor<float> sc = uS_.Get<float>();
            Scores(r, n, sc);                                  // s1 + rope term
            OnlineStep(sc, m, l, n);                           // m, l, p
            Acc(r, n, acc);                                    // acc += p @ C_chunk
        }

        const uint64_t base = (uint64_t)part * NH * (2 + KV);
        if (t_.atomicMode == 1) { SetAtomicNone(); }            // pv already in wsGm_
        DataCopy(wsGm_[base + hg * H_TILE], m, H_TILE);
        DataCopy(wsGm_[base + NH + hg * H_TILE], l, H_TILE);
        if (t_.atomicMode != 1) {
            DataCopy(wsGm_[base + 2 * NH + (uint64_t)hg * H_TILE * KV], acc, H_TILE * KV);
        }
    }

private:
    // QT = q_nope @ W_UK[:, hg]: 1 x 128 x 16384 = 2.1M MACs, ~520 cube cycles.
    // Every work item needs all of QT, so it is recomputed per core rather than
    // synchronised through GM by one of them.
    __aicore__ inline void Qt(uint32_t hg)
    {
        LocalTensor<bfloat16_t> q = aQ_.Get<bfloat16_t>();
        DataCopy(q, qnGm_, NOPE);
        DataCopy(q[NOPE], qrGm_, ROPE);
        mmQt_.SetOrgShape(1, NH * KV, NOPE);
        mmQt_.SetTail(1, H_TILE * KV, NOPE);
        mmQt_.SetTensorA(q);
        mmQt_.SetTensorB(ukGm_[hg * H_TILE * KV]);   // W_UK[:, hg*32:(hg+1)*32, :]
        mmQt_.IterateAll(qtGm_);                     // FIXPIPE: L0C -> GM, (32,512)
    }

    // s = C_chunk @ QT^T + q_rope @ KR_chunk^T, written (H_TILE, n) with the tile
    // width of this step. The tail step is simply narrower; the host tiling keeps
    // every step width a multiple of 8 so each head's block stays 32 B aligned.
    __aicore__ inline void Scores(uint32_t r, uint32_t n,
                                  const LocalTensor<float> &sc)
    {
        DataCopy(aC_.Get<bfloat16_t>(), cGm_[r * KV], n * KV);   // MTE2 -> L1
        mmS1_.SetOrgShape(n, H_TILE, KV);
        mmS1_.SetTail(n, H_TILE, KV);
        mmS1_.SetTensorA(aC_.Get<bfloat16_t>());
        mmS1_.SetTensorB(qtGm_);                     // (32,512), read transposed
        mmS1_.IterateAll(s1Gm_);
        DataCopy(sc, s1Gm_, H_TILE * n);             // (32,n) fp32 in UB

        mmS2_.SetOrgShape(H_TILE, n, ROPE);
        mmS2_.SetTail(H_TILE, n, ROPE);
        mmS2_.SetTensorA(aQ_.Get<bfloat16_t>()[NOPE]);   // q_rope, broadcast over heads
        mmS2_.SetTensorB(krGm_[r * ROPE]);               // (n,64), read transposed
        mmS2_.IterateAll(s2Gm_);
        LocalTensor<float> s2 = uP_.Get<float>();
        DataCopy(s2, s2Gm_, H_TILE * n);
        Add(sc, sc, s2, H_TILE * n);
    }

    // Per head: m_new = max(m, rowmax); alpha = exp(m - m_new); p = exp(s - m_new);
    // l = l*alpha + rowsum(p); acc *= alpha. Scalars move through one-element
    // tensor ops because only the vector unit may read UB, and the V_S flag
    // orders each GetValue after the vector op that produced it.
    __aicore__ inline void OnlineStep(const LocalTensor<float> &sc, const LocalTensor<float> &m,
                                      const LocalTensor<float> &l, uint32_t n)
    {
        LocalTensor<float> p = uP_.Get<float>();
        LocalTensor<float> acc = uA_.Get<float>();
        LocalTensor<float> one = uSc_.Get<float>();
        LocalTensor<float> rmax = uSc_.Get<float>()[8];
        LocalTensor<float> rsum = uSc_.Get<float>()[16];
        LocalTensor<float> work = uSc_.Get<float>()[32];
        for (int32_t h = 0; h < H_TILE; ++h) {
            const int32_t o = h * (int32_t)n;
            ReduceMax<float>(one, sc[o], work, n);           // rowmax over the chunk
            Max(one, one, m[h], 1);                          // m_new
            Sub(rmax, m[h], one, 1);
            Exp(rmax, rmax, 1);                              // alpha
            Adds(p[o], sc[o], 0.0f, n);
            Sub(p[o], p[o], one, n);                         // s - m_new (broadcast)
            Exp(p[o], p[o], n);
            ReduceSum<float>(rsum, p[o], work, n);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            const float alpha = rmax.GetValue(0);
            Muls(l[h], l[h], alpha, 1);
            Add(l[h], l[h], rsum, 1);
            Muls(acc[h * KV], acc[h * KV], alpha, KV);       // rescale the partial sum
            Adds(m[h], one, 0.0f, 1);                        // commit m_new
        }
        DataCopy(aP_.Get<float>(), p, H_TILE * n);           // UB -> L1, A of pv
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);            // uP_ is reused by Acc
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    // pv = p @ C_chunk. A = p (L1); B = the same cache rows straight from GM,
    // because a Matmul B operand must be a GM tensor -- the chunk is read twice
    // per pass and decode.py::gemm charges both reads.
    __aicore__ inline void Acc(uint32_t r, uint32_t n, const LocalTensor<float> &acc)
    {
        mmPv_.SetOrgShape(H_TILE, KV, n);
        mmPv_.SetTail(H_TILE, KV, n);
        mmPv_.SetTensorA(aP_.Get<float>());
        mmPv_.SetTensorB(cGm_[r * KV]);                  // (n,512), read transposed
        if (t_.atomicMode == 1) {
            const uint64_t base = (uint64_t)(GetBlockIdx() % t_.splitKv) * NH * (2 + KV);
            const uint64_t hOff = (uint64_t)(GetBlockIdx() / t_.splitKv) * H_TILE * KV;
            mmPv_.IterateAll(wsGm_[base + 2 * NH + hOff]);   // fp32 accumulate in GM
        } else {
            mmPv_.IterateAll(pvGm_);
            LocalTensor<float> d = uP_.Get<float>();
            DataCopy(d, pvGm_, H_TILE * KV);
            Add(acc, acc, d, H_TILE * KV);
        }
    }

    TPipe pipe_;
    TBuf<TPosition::A1> aC_, aQ_, aP_;
    TBuf<TPosition::VECCALC> uS_, uP_, uA_, uMl_, uSc_;
    MM mmQt_, mmPv_;
    MMT mmS1_, mmS2_;
    GlobalTensor<bfloat16_t> qnGm_, qrGm_, ukGm_, cGm_, krGm_;
    GlobalTensor<float> wsGm_, gmGm_, pvGm_, s1Gm_, s2Gm_, qtGm_;
    MlaScanTilingData t_;
};

// Second launch: log-sum-exp combine over the parts, then W_UV. One core per
// MERGE_H heads (128/8 = 16 cores). W_UV is per head, so this is 128 separate
// 1x512x128 products: absorption makes the QK side cheap and leaves this GEMM
// at 1/16 of the cube's M granularity.
class MlaScanMerge {
public:
    __aicore__ inline MlaScanMerge() {}

    __aicore__ inline void Init(GM_ADDR ws, GM_ADDR wUv, GM_ADDR oOut, GM_ADDR scratch,
                                const MlaMergeTilingData &t)
    {
        t_ = t;
        wsGm_.SetGlobalBuffer((__gm__ float *)ws, (uint64_t)t_.splitKv * NH * (2 + KV));
        uvGm_.SetGlobalBuffer((__gm__ bfloat16_t *)wUv, (uint64_t)KV * V * NH);
        oGm_.SetGlobalBuffer((__gm__ bfloat16_t *)oOut, (uint64_t)NH * V);
        gmGm_.SetGlobalBuffer((__gm__ float *)scratch, V);      // W_UV epilogue, 128 fp32
        pipe_.InitBuffer(uM_, NH * sizeof(float));              // m_p of one part
        pipe_.InitBuffer(uL_, NH * sizeof(float));              // l_p of one part
        pipe_.InitBuffer(uRow_, KV * sizeof(float));            // one acc row
        pipe_.InitBuffer(uAcc_, MERGE_H * KV * sizeof(float));  // acc of this core
        pipe_.InitBuffer(uSc_, 2 * MERGE_H * sizeof(float));    // mAll | denom
        pipe_.InitBuffer(aA_, KV * sizeof(bfloat16_t));         // A of the W_UV GEMM
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), mmUv_, &t_.uvCube);
    }

    __aicore__ inline void Process()
    {
        const uint32_t h0 = GetBlockIdx() * t_.headsPerCore;
        if (h0 >= (uint32_t)NH) { return; }
        LocalTensor<float> mx = uSc_.Get<float>();
        LocalTensor<float> den = uSc_.Get<float>()[MERGE_H];
        LocalTensor<float> acc = uAcc_.Get<float>();
        LocalTensor<float> um = uM_.Get<float>();
        LocalTensor<float> ul = uL_.Get<float>();
        LocalTensor<float> row = uRow_.Get<float>();
        Duplicate(mx, NEG_INF, MERGE_H);
        Duplicate(den, 0.0f, MERGE_H);
        Duplicate(acc, 0.0f, MERGE_H * KV);

        for (uint32_t p = 0; p < t_.splitKv; ++p) {             // pass 1: global max
            DataCopy(um, wsGm_[(uint64_t)p * NH * (2 + KV)], NH);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t i = 0; i < t_.headsPerCore; ++i) {
                const float v = um.GetValue(h0 + i);
                if (v > mx.GetValue(i)) { mx.SetValue(i, v); }
            }
        }
        for (uint32_t p = 0; p < t_.splitKv; ++p) {             // pass 2: combine
            const uint64_t base = (uint64_t)p * NH * (2 + KV);
            DataCopy(um, wsGm_[base], NH);
            DataCopy(ul, wsGm_[base + NH], NH);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t i = 0; i < t_.headsPerCore; ++i) {
                const uint32_t h = h0 + i;
                const float scale = expf(um.GetValue(h) - mx.GetValue(i));
                DataCopy(row, wsGm_[base + 2 * NH + (uint64_t)h * KV], KV);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                Axpy(acc[i * KV], row, scale, KV);              // acc_i += scale * acc_p
                den.SetValue(i, den.GetValue(i) + ul.GetValue(h) * scale);
            }
        }
        for (uint32_t i = 0; i < t_.headsPerCore; ++i) {         // normalise + W_UV
            const uint32_t h = h0 + i;
            Muls(acc[i * KV], acc[i * KV], 1.0f / den.GetValue(i), KV);
            Cast(aA_.Get<bfloat16_t>(), acc[i * KV], RoundMode::CAST_RINT, KV);
            mmUv_.SetOrgShape(1, V, KV);
            mmUv_.SetTail(1, V, KV);
            mmUv_.SetTensorA(aA_.Get<bfloat16_t>());
            mmUv_.SetTensorB(uvGm_[h * KV * V]);                // W_UV[:, :, h]
            mmUv_.IterateAll(gmGm_);
            DataCopy(row, gmGm_, V);
            Cast(aA_.Get<bfloat16_t>(), row, RoundMode::CAST_RINT, V);
            DataCopy(oGm_[h * V], aA_.Get<bfloat16_t>(), V);
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> uM_, uL_, uRow_, uAcc_, uSc_;
    TBuf<TPosition::A1> aA_;
    MM mmUv_;
    GlobalTensor<float> wsGm_, gmGm_;
    GlobalTensor<bfloat16_t> uvGm_, oGm_;
    MlaMergeTilingData t_;
};

extern "C" __global__ __aicore__ void mla_scan_absorbed(
    GM_ADDR qNope, GM_ADDR qRope, GM_ADDR wUk, GM_ADDR cacheC, GM_ADDR cacheKr,
    GM_ADDR ws, GM_ADDR scratch, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    MlaScanAbsorbed op;
    op.Init(qNope, qRope, wUk, cacheC, cacheKr, ws, scratch, tilingData);
    op.Process();
}

extern "C" __global__ __aicore__ void mla_scan_merge(
    GM_ADDR ws, GM_ADDR wUv, GM_ADDR oOut, GM_ADDR scratch, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    MlaScanMerge op;
    op.Init(ws, wUv, oOut, scratch, tilingData);
    op.Process();
}
