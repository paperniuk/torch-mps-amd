// AMD RDNA1 (gfx1012) opt-in FAST fp16 GEMM kernels (half accumulation).
// Uses packed half4 FMA (v_pk_fma_f16) with partial sums flushed into fp32
// every 8 K-products via fma(float4(p), 1.0f, acc) (v_fma_mix_f32), and a
// single fp32 epilogue (alpha, beta*Cin, bias) with ONE final rounding to half.
// Pure Metal 3.1 compatible (no lambdas or if-constexpr).

#include <metal_stdlib>
using namespace metal;

struct GemmFastArgs {
    long M;
    long N;
    long K;
    long sa0;
    long sa1;
    long sb0;
    long sb1;
    long sc0;
    long sc1;
    long sbias;
    long flags;      // bit 0: has_bias, bit 1: has_beta
    long sk_splits;
};

namespace amd_gemm_fast {

inline uint2 swizzle_tg(uint2 tgid, uint2 ntg, uint group_m) {
    uint linear = tgid.y * ntg.x + tgid.x;
    uint group_size = group_m * ntg.x;
    uint group_id = linear / group_size;
    uint first_m = group_id * group_m;
    uint cur_group_m = min(group_m, ntg.y - first_m);
    uint in_group = linear - group_id * group_size;
    return uint2(in_group / cur_group_m, first_m + (in_group % cur_group_m));
}

inline void store_t_u4(uint4 raw, threadgroup half* dst, uint stride, uint col) {
    half4 lo = as_type<half4>(raw.xy);
    half4 hi = as_type<half4>(raw.zw);
    dst[0u * stride + col] = lo.x;
    dst[1u * stride + col] = lo.y;
    dst[2u * stride + col] = lo.z;
    dst[3u * stride + col] = lo.w;
    dst[4u * stride + col] = hi.x;
    dst[5u * stride + col] = hi.y;
    dst[6u * stride + col] = hi.z;
    dst[7u * stride + col] = hi.w;
}

template <uint SA, uint SB, bool INIT>
inline void step1_h4(
    thread half4 (&p)[8][2],
    threadgroup const half* As,
    threadgroup const half* Bs,
    uint m0, uint m1, uint n0, uint n1, uint k)
{
    half4 a0 = *(threadgroup const half4*)(As + k * SA + m0);
    half4 b0 = *(threadgroup const half4*)(Bs + k * SB + n0);
    half4 b1 = *(threadgroup const half4*)(Bs + k * SB + n1);
    if (INIT) {
        p[0][0] = a0.xxxx * b0; p[0][1] = a0.xxxx * b1;
        p[1][0] = a0.yyyy * b0; p[1][1] = a0.yyyy * b1;
        p[2][0] = a0.zzzz * b0; p[2][1] = a0.zzzz * b1;
        p[3][0] = a0.wwww * b0; p[3][1] = a0.wwww * b1;
    } else {
        p[0][0] = fma(a0.xxxx, b0, p[0][0]); p[0][1] = fma(a0.xxxx, b1, p[0][1]);
        p[1][0] = fma(a0.yyyy, b0, p[1][0]); p[1][1] = fma(a0.yyyy, b1, p[1][1]);
        p[2][0] = fma(a0.zzzz, b0, p[2][0]); p[2][1] = fma(a0.zzzz, b1, p[2][1]);
        p[3][0] = fma(a0.wwww, b0, p[3][0]); p[3][1] = fma(a0.wwww, b1, p[3][1]);
    }
    half4 a1 = *(threadgroup const half4*)(As + k * SA + m1);
    if (INIT) {
        p[4][0] = a1.xxxx * b0; p[4][1] = a1.xxxx * b1;
        p[5][0] = a1.yyyy * b0; p[5][1] = a1.yyyy * b1;
        p[6][0] = a1.zzzz * b0; p[6][1] = a1.zzzz * b1;
        p[7][0] = a1.wwww * b0; p[7][1] = a1.wwww * b1;
    } else {
        p[4][0] = fma(a1.xxxx, b0, p[4][0]); p[4][1] = fma(a1.xxxx, b1, p[4][1]);
        p[5][0] = fma(a1.yyyy, b0, p[5][0]); p[5][1] = fma(a1.yyyy, b1, p[5][1]);
        p[6][0] = fma(a1.zzzz, b0, p[6][0]); p[6][1] = fma(a1.zzzz, b1, p[6][1]);
        p[7][0] = fma(a1.wwww, b0, p[7][0]); p[7][1] = fma(a1.wwww, b1, p[7][1]);
    }
}

template <uint SA, uint SB>
inline void compute_f8_h4(
    thread float4 (&acc)[8][2],
    threadgroup const half* As,
    threadgroup const half* Bs,
    uint m0, uint m1, uint n0, uint n1)
{
    for (uint ko = 0u; ko < 32u; ko += 8u) {
        half4 p[8][2];
        step1_h4<SA, SB, true>(p, As, Bs, m0, m1, n0, n1, ko);
        #pragma clang loop unroll(disable)
        for (uint ki = 1u; ki < 8u; ++ki) {
            step1_h4<SA, SB, false>(p, As, Bs, m0, m1, n0, n1, ko + ki);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i][0] = fma(float4(p[i][0]), float4(1.0f), acc[i][0]);
            acc[i][1] = fma(float4(p[i][1]), float4(1.0f), acc[i][1]);
        }
    }
}

template <int NTH, int A_IT, bool CLAMP_M>
inline void load_a_regs(
    device const half* A, uint m_base, uint M, uint sa0, uint kb, uint tid, thread uint4 (&ar)[A_IT])
{
    #pragma unroll
    for (int l = 0; l < A_IT; ++l) {
        uint idx = tid + uint(l) * uint(NTH);
        uint lm = idx >> 2;
        uint lk8 = (idx & 3u) << 3;
        uint gm = CLAMP_M ? min(m_base + lm, M - 1u) : (m_base + lm);
        ar[l] = *(device const uint4*)(A + ulong(gm) * ulong(sa0) + ulong(kb + lk8));
    }
}

template <int NTH, int A_IT, uint SA>
inline void store_a_regs(thread const uint4 (&ar)[A_IT], threadgroup half* As, uint tid) {
    #pragma unroll
    for (int l = 0; l < A_IT; ++l) {
        uint idx = tid + uint(l) * uint(NTH);
        uint lm = idx >> 2;
        uint lk8 = (idx & 3u) << 3;
        store_t_u4(ar[l], As + lk8 * SA, SA, lm);
    }
}

template <int BN, int NTH, int B_IT, uint SB, bool B_TRANS>
struct FastBTileIO;

template <int BN, int NTH, int B_IT, uint SB>
struct FastBTileIO<BN, NTH, B_IT, SB, true> {
    static inline void load_regs(
        device const half* B, uint n_base, uint sb_row, uint kb, uint tid, thread uint4 (&br)[B_IT])
    {
        #pragma unroll
        for (int l = 0; l < B_IT; ++l) {
            uint idx = tid + uint(l) * uint(NTH);
            uint ln = idx >> 2;
            uint lk8 = (idx & 3u) << 3;
            br[l] = *(device const uint4*)(B + ulong(n_base + ln) * ulong(sb_row) + ulong(kb + lk8));
        }
    }
    static inline void store_lds(thread const uint4 (&br)[B_IT], threadgroup half* Bs, uint tid) {
        #pragma unroll
        for (int l = 0; l < B_IT; ++l) {
            uint idx = tid + uint(l) * uint(NTH);
            uint ln = idx >> 2;
            uint lk8 = (idx & 3u) << 3;
            store_t_u4(br[l], Bs + lk8 * SB, SB, ln);
        }
    }
    static inline void direct_to_lds(
        device const half* B, uint n_base, uint sb_row, uint kb, uint tid, threadgroup half* Bs)
    {
        #pragma unroll
        for (int l = 0; l < B_IT; ++l) {
            uint idx = tid + uint(l) * uint(NTH);
            uint ln = idx >> 2;
            uint lk8 = (idx & 3u) << 3;
            uint4 raw = *(device const uint4*)(B + ulong(n_base + ln) * ulong(sb_row) + ulong(kb + lk8));
            store_t_u4(raw, Bs + lk8 * SB, SB, ln);
        }
    }
};

template <int BN, int NTH, int B_IT, uint SB>
struct FastBTileIO<BN, NTH, B_IT, SB, false> {
    static inline void load_regs(
        device const half* B, uint n_base, uint sb_row, uint kb, uint tid, thread uint4 (&br)[B_IT])
    {
        constexpr uint BN8 = uint(BN / 8);
        #pragma unroll
        for (int l = 0; l < B_IT; ++l) {
            uint idx = tid + uint(l) * uint(NTH);
            uint lk = idx / BN8;
            uint ln8 = (idx % BN8) << 3;
            br[l] = *(device const uint4*)(B + ulong(kb + lk) * ulong(sb_row) + ulong(n_base + ln8));
        }
    }
    static inline void store_lds(thread const uint4 (&br)[B_IT], threadgroup half* Bs, uint tid) {
        constexpr uint BN8 = uint(BN / 8);
        #pragma unroll
        for (int l = 0; l < B_IT; ++l) {
            uint idx = tid + uint(l) * uint(NTH);
            uint lk = idx / BN8;
            uint ln8 = (idx % BN8) << 3;
            *(threadgroup uint4*)(Bs + lk * SB + ln8) = br[l];
        }
    }
    static inline void direct_to_lds(
        device const half* B, uint n_base, uint sb_row, uint kb, uint tid, threadgroup half* Bs)
    {
        constexpr uint BN8 = uint(BN / 8);
        #pragma unroll
        for (int l = 0; l < B_IT; ++l) {
            uint idx = tid + uint(l) * uint(NTH);
            uint lk = idx / BN8;
            uint ln8 = (idx % BN8) << 3;
            *(threadgroup uint4*)(Bs + lk * SB + ln8) =
                *(device const uint4*)(B + ulong(kb + lk) * ulong(sb_row) + ulong(n_base + ln8));
        }
    }
};

template <int BN, bool B_TRANS, bool CLAMP_M, bool GPF>
struct FastKLoop;

template <int BN, bool B_TRANS, bool CLAMP_M>
struct FastKLoop<BN, B_TRANS, CLAMP_M, false> {
    static inline void run(
        device const half* A, device const half* B,
        uint M, uint sa0, uint sb_row,
        uint m_base, uint n_base, uint kt_count, uint tg_shift,
        uint tid, uint m0, uint m1, uint n0, uint n1,
        threadgroup half* As, threadgroup half* Bs,
        thread float4 (&acc)[8][2])
    {
        constexpr int NTH = (BN / 8) * 8;
        constexpr int A_IT = (64 * 4) / NTH;
        constexpr int B_IT = (BN * 4) / NTH;
        constexpr uint SA = 68u;
        constexpr uint SB = uint(BN + 4);

        for (uint it = 0u; it < kt_count; ++it) {
            uint kt = it + tg_shift;
            if (kt >= kt_count) {
                kt -= kt_count;
            }
            uint kb = kt << 5;
            #pragma unroll
            for (int l = 0; l < A_IT; ++l) {
                uint idx = tid + uint(l) * uint(NTH);
                uint lm = idx >> 2;
                uint lk8 = (idx & 3u) << 3;
                uint gm = CLAMP_M ? min(m_base + lm, M - 1u) : (m_base + lm);
                uint4 raw = *(device const uint4*)(A + ulong(gm) * ulong(sa0) + ulong(kb + lk8));
                store_t_u4(raw, As + lk8 * SA, SA, lm);
            }
            FastBTileIO<BN, NTH, B_IT, SB, B_TRANS>::direct_to_lds(B, n_base, sb_row, kb, tid, Bs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            compute_f8_h4<SA, SB>(acc, As, Bs, m0, m1, n0, n1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
};

template <int BN, bool B_TRANS, bool CLAMP_M>
struct FastKLoop<BN, B_TRANS, CLAMP_M, true> {
    static inline void run(
        device const half* A, device const half* B,
        uint M, uint sa0, uint sb_row,
        uint m_base, uint n_base, uint kt_count, uint tg_shift,
        uint tid, uint m0, uint m1, uint n0, uint n1,
        threadgroup half* As, threadgroup half* Bs,
        thread float4 (&acc)[8][2])
    {
        constexpr int NTH = (BN / 8) * 8;
        constexpr int A_IT = (64 * 4) / NTH;
        constexpr int B_IT = (BN * 4) / NTH;
        constexpr uint SA = 68u;
        constexpr uint SB = uint(BN + 4);

        uint4 ar[A_IT];
        uint4 br[B_IT];
        uint kb0 = tg_shift << 5;
        load_a_regs<NTH, A_IT, CLAMP_M>(A, m_base, M, sa0, kb0, tid, ar);
        FastBTileIO<BN, NTH, B_IT, SB, B_TRANS>::load_regs(B, n_base, sb_row, kb0, tid, br);
        store_a_regs<NTH, A_IT, SA>(ar, As, tid);
        FastBTileIO<BN, NTH, B_IT, SB, B_TRANS>::store_lds(br, Bs, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint it = 1u; it < kt_count; ++it) {
            uint kt = it + tg_shift;
            if (kt >= kt_count) {
                kt -= kt_count;
            }
            uint kb = kt << 5;
            load_a_regs<NTH, A_IT, CLAMP_M>(A, m_base, M, sa0, kb, tid, ar);
            FastBTileIO<BN, NTH, B_IT, SB, B_TRANS>::load_regs(B, n_base, sb_row, kb, tid, br);
            compute_f8_h4<SA, SB>(acc, As, Bs, m0, m1, n0, n1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_a_regs<NTH, A_IT, SA>(ar, As, tid);
            FastBTileIO<BN, NTH, B_IT, SB, B_TRANS>::store_lds(br, Bs, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        compute_f8_h4<SA, SB>(acc, As, Bs, m0, m1, n0, n1);
    }
};

template <int BN, bool B_TRANS, bool CLAMP_M, bool GST, uint SWIZ, bool GPF>
inline void gemm_fast_f16_impl(
    device const half* A,
    device const half* B,
    device const half* Cin,
    device const half* bias,
    device half* C,
    constant GemmFastArgs& args,
    constant float2& ab,
    threadgroup half* As,
    threadgroup half* Bs,
    uint2 tgid_raw,
    uint2 ntg,
    uint tid)
{
    constexpr int TX = BN / 8;
    const uint2 tgid = (SWIZ > 1u) ? swizzle_tg(tgid_raw, ntg, SWIZ) : tgid_raw;
    const uint M = uint(args.M);
    const uint N = uint(args.N);
    const uint K = uint(args.K);
    const uint sa0 = uint(args.sa0);
    const uint sb_row = B_TRANS ? uint(args.sb1) : uint(args.sb0);

    const uint m_base = tgid.y * 64u;
    const uint n_base = tgid.x * uint(BN);

    uint tx, ty;
    if (TX == 16) {
        // 2D 4x8 Wave32 layout reduces per-wave LDS read traffic by 33% on BN=128.
        uint wid = tid >> 5;
        uint sl = tid & 31u;
        tx = (wid & 1u) * 8u + (sl & 7u);
        ty = (wid >> 1) * 4u + (sl >> 3);
    } else {
        tx = tid & 7u;
        ty = tid >> 3;
    }
    const uint m0 = ty * 4u;
    const uint m1 = m0 + 32u;
    const uint n0 = tx * 4u;
    const uint n1 = n0 + uint(BN / 2);

    const uint kt_count = K >> 5;
    // Group-level K-stagger (same shift across M-strip sharing B) breaks power-of-2
    // GDDR6 channel conflicts in NT while keeping L2 B reuse intact.
    const uint tg_shift = (GST && kt_count > 1u) ? ((tgid.x * 5u) % kt_count) : 0u;

    float4 acc[8][2];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i][0] = float4(0.0f);
        acc[i][1] = float4(0.0f);
    }

    FastKLoop<BN, B_TRANS, CLAMP_M, GPF>::run(
        A, B, M, sa0, sb_row, m_base, n_base, kt_count, tg_shift,
        tid, m0, m1, n0, n1, As, Bs, acc);

    // Epilogue in fp32 with ONE final rounding to half.
    const bool has_bias = (args.flags & 1L) != 0;
    const bool has_beta = (args.flags & 2L) != 0;
    const float alpha = ab.x;
    const float beta = ab.y;

    float4 bv0 = float4(0.0f);
    float4 bv1 = float4(0.0f);
    if (has_bias) {
        const long sb = args.sbias;
        bv0 = float4(
            float(bias[(long(n_base + n0) + 0L) * sb]),
            float(bias[(long(n_base + n0) + 1L) * sb]),
            float(bias[(long(n_base + n0) + 2L) * sb]),
            float(bias[(long(n_base + n0) + 3L) * sb]));
        bv1 = float4(
            float(bias[(long(n_base + n1) + 0L) * sb]),
            float(bias[(long(n_base + n1) + 1L) * sb]),
            float(bias[(long(n_base + n1) + 2L) * sb]),
            float(bias[(long(n_base + n1) + 3L) * sb]));
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint gm0 = m_base + m0 + uint(i);
        if (!CLAMP_M || gm0 < M) {
            float4 v0 = fma(float4(alpha), acc[i][0], bv0);
            float4 v1 = fma(float4(alpha), acc[i][1], bv1);
            if (has_beta) {
                long sc1 = args.sc1;
                long bc0 = long(gm0) * args.sc0 + long(n_base + n0) * sc1;
                long bc1 = long(gm0) * args.sc0 + long(n_base + n1) * sc1;
                v0 = fma(float4(beta), float4(
                    float(Cin[bc0 + 0L * sc1]), float(Cin[bc0 + 1L * sc1]),
                    float(Cin[bc0 + 2L * sc1]), float(Cin[bc0 + 3L * sc1])), v0);
                v1 = fma(float4(beta), float4(
                    float(Cin[bc1 + 0L * sc1]), float(Cin[bc1 + 1L * sc1]),
                    float(Cin[bc1 + 2L * sc1]), float(Cin[bc1 + 3L * sc1])), v1);
            }
            ulong r0 = ulong(gm0) * ulong(N);
            *(device half4*)(C + r0 + ulong(n_base + n0)) = half4(v0);
            *(device half4*)(C + r0 + ulong(n_base + n1)) = half4(v1);
        }

        uint gm1 = m_base + m1 + uint(i);
        if (!CLAMP_M || gm1 < M) {
            float4 v0 = fma(float4(alpha), acc[i + 4][0], bv0);
            float4 v1 = fma(float4(alpha), acc[i + 4][1], bv1);
            if (has_beta) {
                long sc1 = args.sc1;
                long bc0 = long(gm1) * args.sc0 + long(n_base + n0) * sc1;
                long bc1 = long(gm1) * args.sc0 + long(n_base + n1) * sc1;
                v0 = fma(float4(beta), float4(
                    float(Cin[bc0 + 0L * sc1]), float(Cin[bc0 + 1L * sc1]),
                    float(Cin[bc0 + 2L * sc1]), float(Cin[bc0 + 3L * sc1])), v0);
                v1 = fma(float4(beta), float4(
                    float(Cin[bc1 + 0L * sc1]), float(Cin[bc1 + 1L * sc1]),
                    float(Cin[bc1 + 2L * sc1]), float(Cin[bc1 + 3L * sc1])), v1);
            }
            ulong r1 = ulong(gm1) * ulong(N);
            *(device half4*)(C + r1 + ulong(n_base + n0)) = half4(v0);
            *(device half4*)(C + r1 + ulong(n_base + n1)) = half4(v1);
        }
    }
}

} // namespace amd_gemm_fast

#define DEFINE_GEMM_FAST_F16(NAME, BN, BT, CM, GST, SW, PF)                     \
kernel void NAME(                                                                \
    device const half* A [[buffer(0)]],                                          \
    device const half* B [[buffer(1)]],                                          \
    device const half* Cin [[buffer(2)]],                                        \
    device const half* bias [[buffer(3)]],                                       \
    device half* C [[buffer(4)]],                                                \
    constant GemmFastArgs& args [[buffer(5)]],                                   \
    constant float2& ab [[buffer(6)]],                                           \
    uint2 tgid [[threadgroup_position_in_grid]],                                 \
    uint2 ntg [[threadgroups_per_grid]],                                         \
    uint tid [[thread_index_in_threadgroup]])                                    \
{                                                                                \
    threadgroup half As[32 * 68];                                                \
    threadgroup half Bs[32 * ((BN) + 4)];                                        \
    amd_gemm_fast::gemm_fast_f16_impl<BN, BT, CM, GST, SW, PF>(                  \
        A, B, Cin, bias, C, args, ab, As, Bs, tgid, ntg, tid);                   \
}

DEFINE_GEMM_FAST_F16(gemm_fast_f16_64x128_nn, 128, false, false, false, 4u, true)
DEFINE_GEMM_FAST_F16(gemm_fast_f16_64x128_nt, 128, true,  false, true,  4u, true)
DEFINE_GEMM_FAST_F16(gemm_fast_f16_64x64_nn,   64, false, true,  false, 4u, false)
DEFINE_GEMM_FAST_F16(gemm_fast_f16_64x64_nt,   64, true,  true,  true,  4u, true)
