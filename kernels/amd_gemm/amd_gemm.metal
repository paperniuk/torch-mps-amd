#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Common argument structures and conversion helpers
// ============================================================================

struct GemmArgs {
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
    long flags;
    long sk_splits;
    // flags bits:
    //   bit 0 (1):   has_bias
    //   bit 1 (2):   has_beta (beta != 0, read Cin)
    //   bit 2 (4):   B transposed & 16-byte aligned along K (sb0==1, (N<=1 || sb1%8==0), B_off%8==0)
    //   bit 3 (8):   A row-major & 16-byte aligned along K  (sa1==1, (M<=1 || sa0%8==0), A_off%8==0)
    //   bit 4 (16):  A is transposed (sa0==1 && M>1 && sa1!=1)
    //   bit 5 (32):  B is transposed (sb0==1 && (N==1 || sb1!=1))
    //   bit 6 (64):  B row-major & 16-byte aligned along N  (sb1==1, (K<=1 || sb0%8==0), B_off%8==0)
    //   bit 7 (128): A transposed & 16-byte aligned along M (sa0==1, (K<=1 || sa1%8==0), A_off%8==0)
};

// Exact IEEE-754 RNE bfloat16 conversion (handles NaN, Inf, ties-to-even)
inline float bf16_to_float(ushort x) {
    return as_type<float>(uint(x) << 16);
}

// Fast 1-instruction-per-lane packed bf16 -> float conversions (little-endian RDNA1)
inline float2 bf16_u1_to_f2(uint raw) {
    return float2(
        as_type<float>(raw << 16),
        as_type<float>(raw & 0xFFFF0000u)
    );
}

inline float4 bf16_u2_to_f4(uint2 raw) {
    return float4(
        as_type<float>(raw.x << 16),
        as_type<float>(raw.x & 0xFFFF0000u),
        as_type<float>(raw.y << 16),
        as_type<float>(raw.y & 0xFFFF0000u)
    );
}

inline ushort float_to_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    uint rb = 0x7FFFu + ((u >> 16) & 1u);
    return ushort((u + rb) >> 16);
}

// Unified element traits for half and bfloat16 (ushort storage)
template <typename T>
struct ElemTraits;

template <>
struct ElemTraits<half> {
    static inline float load_f32(device const half* p, long idx) {
        return float(p[idx]);
    }
    static inline void unpack_u4(uint4 raw, thread float4& lo, thread float4& hi) {
        lo = float4(as_type<half4>(raw.xy));
        hi = float4(as_type<half4>(raw.zw));
    }
    static inline float4 lds_load4_f32(threadgroup const ushort* p) {
        return float4(*(threadgroup const half4*)(p));
    }
    static inline float2 lds_load2_f32(threadgroup const ushort* p) {
        return float2(*(threadgroup const half2*)(p));
    }
    static inline void store_f32(device half* p, long idx, float v) {
        p[idx] = half(v);
    }
    static inline void store4_f32(device half* p, ulong idx, float v0, float v1, float v2, float v3) {
        *(device half4*)(p + idx) = half4(half(v0), half(v1), half(v2), half(v3));
    }
};

template <>
struct ElemTraits<ushort> {
    static inline float load_f32(device const ushort* p, long idx) {
        return bf16_to_float(p[idx]);
    }
    static inline void unpack_u4(uint4 raw, thread float4& lo, thread float4& hi) {
        lo = bf16_u2_to_f4(raw.xy);
        hi = bf16_u2_to_f4(raw.zw);
    }
    static inline float4 lds_load4_f32(threadgroup const ushort* p) {
        return bf16_u2_to_f4(*(threadgroup const uint2*)(p));
    }
    static inline float2 lds_load2_f32(threadgroup const ushort* p) {
        return bf16_u1_to_f2(*(threadgroup const uint*)(p));
    }
    static inline void store_f32(device ushort* p, long idx, float v) {
        p[idx] = float_to_bf16(v);
    }
    static inline void store4_f32(device ushort* p, ulong idx, float v0, float v1, float v2, float v3) {
        *(device ushort4*)(p + idx) = ushort4(
            float_to_bf16(v0), float_to_bf16(v1), float_to_bf16(v2), float_to_bf16(v3));
    }
};

// Swizzle 2D threadgroup coordinates in M-strips for L2 cache locality
inline uint2 swizzle_tg(uint2 tgid, uint2 ntg, uint group_m) {
    uint linear = tgid.y * ntg.x + tgid.x;
    uint group_size = group_m * ntg.x;
    uint group_id = linear / group_size;
    uint first_m = group_id * group_m;
    uint cur_group_m = min(group_m, ntg.y - first_m);
    uint in_group = linear - group_id * group_size;
    uint my = first_m + (in_group % cur_group_m);
    uint mx = in_group / cur_group_m;
    return uint2(mx, my);
}

inline void store_t_u4_lds(uint4 raw, threadgroup ushort* dst, uint stride, uint col) {
    ushort4 lo = as_type<ushort4>(raw.xy);
    ushort4 hi = as_type<ushort4>(raw.zw);
    dst[0u * stride + col] = lo.x; dst[1u * stride + col] = lo.y;
    dst[2u * stride + col] = lo.z; dst[3u * stride + col] = lo.w;
    dst[4u * stride + col] = hi.x; dst[5u * stride + col] = hi.y;
    dst[6u * stride + col] = hi.z; dst[7u * stride + col] = hi.w;
}

// ============================================================================
// GEMV Design 1 (FAST PATH): gemv_simd_fast
// 1 Wave32 per row, 2x K-unrolled 16-byte uint4 loads with pre-issued MLP +
// 512B per-row K-stagger to break power-of-2 GDDR6 channel/L2 conflicts.
// Zero barriers, pure simd_sum, pure 32-bit inner loop, no fallback branches.
// Precondition: B K-contiguous & 16B aligned, A K-contiguous & 16B aligned,
//               K % 8 == 0, K >= 8, beta == 0.
// ============================================================================

template <typename T, int MC>
inline void gemv_simd_fast_impl(
    device const uint4* A_u4,
    device const uint4* B_u4,
    device const T* bias,
    device T* C,
    constant GemmArgs& args,
    constant float2& ab,
    uint tgid_x, uint sl, uint sid, uint spt)
{
    const uint N = uint(args.N);
    const uint nr = tgid_x * spt + sid;
    if (nr >= N) return;

    const uint K_vec = uint(args.K >> 3);
    const uint sa0_u4 = uint(args.sa0 >> 3);
    const uint sb1_u4 = uint(args.sb1 >> 3);
    const bool has_bias = (args.flags & 1L) != 0;
    const float alpha = ab.x;

    device const uint4* w = B_u4 + ulong(nr) * ulong(sb1_u4);
    const uint shift = (K_vec >= 512u) ? ((nr & 15u) * 32u) : 0u;

    float4 acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = float4(0.0f);

    uint kv = sl;
    for (; kv + 32u < K_vec; kv += 64u) {
        uint k0 = kv + shift; if (k0 >= K_vec) k0 -= K_vec;
        uint k1 = kv + 32u + shift; if (k1 >= K_vec) k1 -= K_vec;
        uint4 w0 = w[k0];
        uint4 w1 = w[k1];
        uint4 x0[MC], x1[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            x0[m] = A_u4[uint(m) * sa0_u4 + k0];
            x1[m] = A_u4[uint(m) * sa0_u4 + k1];
        }
        float4 w0lo, w0hi, w1lo, w1hi;
        ElemTraits<T>::unpack_u4(w0, w0lo, w0hi);
        ElemTraits<T>::unpack_u4(w1, w1lo, w1hi);
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float4 xlo, xhi;
            ElemTraits<T>::unpack_u4(x0[m], xlo, xhi);
            acc[m] = fma(xlo, w0lo, acc[m]);
            acc[m] = fma(xhi, w0hi, acc[m]);
            ElemTraits<T>::unpack_u4(x1[m], xlo, xhi);
            acc[m] = fma(xlo, w1lo, acc[m]);
            acc[m] = fma(xhi, w1hi, acc[m]);
        }
    }
    for (; kv < K_vec; kv += 32u) {
        uint k0 = kv + shift; if (k0 >= K_vec) k0 -= K_vec;
        float4 wlo, whi;
        ElemTraits<T>::unpack_u4(w[k0], wlo, whi);
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float4 xlo, xhi;
            ElemTraits<T>::unpack_u4(A_u4[uint(m) * sa0_u4 + k0], xlo, xhi);
            acc[m] = fma(xlo, wlo, acc[m]);
            acc[m] = fma(xhi, whi, acc[m]);
        }
    }

    const float bval = (has_bias && sl == 0u) ? ElemTraits<T>::load_f32(bias, long(nr) * args.sbias) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = simd_sum((acc[m].x + acc[m].y) + (acc[m].z + acc[m].w));
        if (sl == 0u) {
            float val = alpha * s + bval;
            ElemTraits<T>::store_f32(C, long(m) * long(N) + long(nr), val);
        }
    }
}

#define DEFINE_GEMV_SIMD_FAST(SUFFIX, TYPE, MC) \
kernel void gemv_simd_fast_##SUFFIX( \
    device const uint4* A [[buffer(0)]], \
    device const uint4* B [[buffer(1)]], \
    device const TYPE* bias [[buffer(2)]], \
    device TYPE* C [[buffer(3)]], \
    constant GemmArgs& args [[buffer(4)]], \
    constant float2& ab [[buffer(5)]], \
    uint tgid_x [[threadgroup_position_in_grid]], \
    uint sl [[thread_index_in_simdgroup]], \
    uint sid [[simdgroup_index_in_threadgroup]], \
    uint spt [[simdgroups_per_threadgroup]]) \
{ \
    gemv_simd_fast_impl<TYPE, MC>(A, B, bias, C, args, ab, tgid_x, sl, sid, spt); \
}

DEFINE_GEMV_SIMD_FAST(f16_m1,  half,   1)
DEFINE_GEMV_SIMD_FAST(f16_m2,  half,   2)
DEFINE_GEMV_SIMD_FAST(f16_m3,  half,   3)
DEFINE_GEMV_SIMD_FAST(f16_m4,  half,   4)
DEFINE_GEMV_SIMD_FAST(bf16_m1, ushort, 1)
DEFINE_GEMV_SIMD_FAST(bf16_m2, ushort, 2)
DEFINE_GEMV_SIMD_FAST(bf16_m3, ushort, 3)
DEFINE_GEMV_SIMD_FAST(bf16_m4, ushort, 4)

// ============================================================================
// GEMV Design 1 (GENERAL PATH): handles unaligned K, odd K, transposed A, beta!=0
// ============================================================================

template <typename T, int MC>
inline void gemv_simd_gen_impl(
    device const T* A,
    device const T* B,
    device const T* Cin,
    device const T* bias,
    device T* C,
    constant GemmArgs& args,
    constant float2& ab,
    uint tgid_x, uint sl, uint sid, uint spt)
{
    const long N = args.N;
    const long K = args.K;
    const long nr = long(tgid_x * spt + sid);
    if (nr >= N) return;

    const long sa0 = args.sa0, sa1 = args.sa1, sb1 = args.sb1;
    const bool has_bias = (args.flags & 1L) != 0;
    const bool has_beta = (args.flags & 2L) != 0;
    const float alpha = ab.x, beta = ab.y;

    float acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    for (long k = long(sl); k < K; k += 32L) {
        float wv = ElemTraits<T>::load_f32(B, nr * sb1 + k);
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float xv = ElemTraits<T>::load_f32(A, long(m) * sa0 + k * sa1);
            acc[m] = fma(xv, wv, acc[m]);
        }
    }

    const float bval = (has_bias && sl == 0u) ? ElemTraits<T>::load_f32(bias, nr * args.sbias) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = simd_sum(acc[m]);
        if (sl == 0u) {
            float val = alpha * s;
            if (has_beta) val += beta * ElemTraits<T>::load_f32(Cin, long(m) * args.sc0 + nr * args.sc1);
            if (has_bias) val += bval;
            ElemTraits<T>::store_f32(C, long(m) * N + nr, val);
        }
    }
}

#define DEFINE_GEMV_SIMD_GEN(SUFFIX, TYPE, MC) \
kernel void gemv_simd_gen_##SUFFIX( \
    device const TYPE* A [[buffer(0)]], \
    device const TYPE* B [[buffer(1)]], \
    device const TYPE* Cin [[buffer(2)]], \
    device const TYPE* bias [[buffer(3)]], \
    device TYPE* C [[buffer(4)]], \
    constant GemmArgs& args [[buffer(5)]], \
    constant float2& ab [[buffer(6)]], \
    uint tgid_x [[threadgroup_position_in_grid]], \
    uint sl [[thread_index_in_simdgroup]], \
    uint sid [[simdgroup_index_in_threadgroup]], \
    uint spt [[simdgroups_per_threadgroup]]) \
{ \
    gemv_simd_gen_impl<TYPE, MC>(A, B, Cin, bias, C, args, ab, tgid_x, sl, sid, spt); \
}

DEFINE_GEMV_SIMD_GEN(f16_m1,  half,   1)
DEFINE_GEMV_SIMD_GEN(f16_m2,  half,   2)
DEFINE_GEMV_SIMD_GEN(f16_m3,  half,   3)
DEFINE_GEMV_SIMD_GEN(f16_m4,  half,   4)
DEFINE_GEMV_SIMD_GEN(bf16_m1, ushort, 1)
DEFINE_GEMV_SIMD_GEN(bf16_m2, ushort, 2)
DEFINE_GEMV_SIMD_GEN(bf16_m3, ushort, 3)
DEFINE_GEMV_SIMD_GEN(bf16_m4, ushort, 4)

// ============================================================================
// GEMV Design 2 (FAST PATH): gemv_sub16_fast
// Half-wave (16 lanes/row, 2 rows per Wave32), 256B coalesced uint4 loads,
// 2x K-unroll, per-row stagger, simd_shuffle_xor reduction. Peak on K >= 8192!
// ============================================================================

template <typename T, int MC>
inline void gemv_sub16_fast_impl(
    device const uint4* A_u4,
    device const uint4* B_u4,
    device const T* bias,
    device T* C,
    constant GemmArgs& args,
    constant float2& ab,
    uint tgid_x, uint sl, uint sid, uint spt)
{
    const uint N = uint(args.N);
    const uint sub_id = sl >> 4;
    const uint lane16 = sl & 15u;
    const uint nr = (tgid_x * spt + sid) * 2u + sub_id;
    if (nr >= N) return;

    const uint K_vec = uint(args.K >> 3);
    const uint sa0_u4 = uint(args.sa0 >> 3);
    const uint sb1_u4 = uint(args.sb1 >> 3);
    const bool has_bias = (args.flags & 1L) != 0;
    const float alpha = ab.x;

    device const uint4* w = B_u4 + ulong(nr) * ulong(sb1_u4);
    const uint shift = (K_vec >= 512u) ? ((nr & 31u) * 16u) : 0u;

    float4 acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = float4(0.0f);

    uint kv = lane16;
    for (; kv + 16u < K_vec; kv += 32u) {
        uint k0 = kv + shift; if (k0 >= K_vec) k0 -= K_vec;
        uint k1 = kv + 16u + shift; if (k1 >= K_vec) k1 -= K_vec;
        uint4 w0 = w[k0];
        uint4 w1 = w[k1];
        uint4 x0[MC], x1[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            x0[m] = A_u4[uint(m) * sa0_u4 + k0];
            x1[m] = A_u4[uint(m) * sa0_u4 + k1];
        }
        float4 w0lo, w0hi, w1lo, w1hi;
        ElemTraits<T>::unpack_u4(w0, w0lo, w0hi);
        ElemTraits<T>::unpack_u4(w1, w1lo, w1hi);
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float4 xlo, xhi;
            ElemTraits<T>::unpack_u4(x0[m], xlo, xhi);
            acc[m] = fma(xlo, w0lo, acc[m]);
            acc[m] = fma(xhi, w0hi, acc[m]);
            ElemTraits<T>::unpack_u4(x1[m], xlo, xhi);
            acc[m] = fma(xlo, w1lo, acc[m]);
            acc[m] = fma(xhi, w1hi, acc[m]);
        }
    }
    for (; kv < K_vec; kv += 16u) {
        uint k0 = kv + shift; if (k0 >= K_vec) k0 -= K_vec;
        float4 wlo, whi;
        ElemTraits<T>::unpack_u4(w[k0], wlo, whi);
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float4 xlo, xhi;
            ElemTraits<T>::unpack_u4(A_u4[uint(m) * sa0_u4 + k0], xlo, xhi);
            acc[m] = fma(xlo, wlo, acc[m]);
            acc[m] = fma(xhi, whi, acc[m]);
        }
    }

    const float bval = (has_bias && lane16 == 0u) ? ElemTraits<T>::load_f32(bias, long(nr) * args.sbias) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = (acc[m].x + acc[m].y) + (acc[m].z + acc[m].w);
        s += simd_shuffle_xor(s, 8);
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 1);
        if (lane16 == 0u) {
            float val = alpha * s + bval;
            ElemTraits<T>::store_f32(C, long(m) * long(N) + long(nr), val);
        }
    }
}

#define DEFINE_GEMV_SUB16_FAST(SUFFIX, TYPE, MC) \
kernel void gemv_sub16_fast_##SUFFIX( \
    device const uint4* A [[buffer(0)]], \
    device const uint4* B [[buffer(1)]], \
    device const TYPE* bias [[buffer(2)]], \
    device TYPE* C [[buffer(3)]], \
    constant GemmArgs& args [[buffer(4)]], \
    constant float2& ab [[buffer(5)]], \
    uint tgid_x [[threadgroup_position_in_grid]], \
    uint sl [[thread_index_in_simdgroup]], \
    uint sid [[simdgroup_index_in_threadgroup]], \
    uint spt [[simdgroups_per_threadgroup]]) \
{ \
    gemv_sub16_fast_impl<TYPE, MC>(A, B, bias, C, args, ab, tgid_x, sl, sid, spt); \
}

DEFINE_GEMV_SUB16_FAST(f16_m1,  half,   1)
DEFINE_GEMV_SUB16_FAST(f16_m2,  half,   2)
DEFINE_GEMV_SUB16_FAST(f16_m3,  half,   3)
DEFINE_GEMV_SUB16_FAST(f16_m4,  half,   4)
DEFINE_GEMV_SUB16_FAST(bf16_m1, ushort, 1)
DEFINE_GEMV_SUB16_FAST(bf16_m2, ushort, 2)
DEFINE_GEMV_SUB16_FAST(bf16_m3, ushort, 3)
DEFINE_GEMV_SUB16_FAST(bf16_m4, ushort, 4)

// ============================================================================
// GEMV Design 3: gemv_coop — Multi-wave (4 waves = 128 threads) cooperative
// K-reduction per 4 rows (kept for design comparison).
// ============================================================================

template <typename T, int MC>
inline void gemv_coop_impl(
    device const T* A, device const T* B, device const T* Cin, device const T* bias, device T* C,
    constant GemmArgs& args, constant float2& ab, threadgroup float* red,
    uint tgid_x, uint tid, uint sl, uint sid)
{
    constexpr int R = 4, K_WAVES = 4;
    const uint N = uint(args.N), K = uint(args.K);
    const long sa0 = args.sa0, sa1 = args.sa1, sb1 = args.sb1;
    const bool has_bias = (args.flags & 1L) != 0;
    const bool has_beta = (args.flags & 2L) != 0;
    const bool b_vec8   = (args.flags & 4L) != 0;
    const bool a_vec8   = (args.flags & 8L) != 0;
    const float alpha = ab.x, beta = ab.y;

    const uint n_base = tgid_x * uint(R);
    if (n_base >= N) return;

    float4 acc[MC][R];
    #pragma unroll
    for (int m = 0; m < MC; ++m)
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[m][r] = float4(0.0f);

    if (b_vec8 && a_vec8 && K >= 8u) {
        const uint K_vec = K >> 3;
        const uint sa0_u4 = uint(sa0 >> 3), sb1_u4 = uint(sb1 >> 3);
        device const uint4* A_u4 = reinterpret_cast<device const uint4*>(A);
        device const uint4* B_u4 = reinterpret_cast<device const uint4*>(B);
        device const uint4* w0 = B_u4 + ulong(min(n_base + 0u, N - 1u)) * ulong(sb1_u4);
        device const uint4* w1 = B_u4 + ulong(min(n_base + 1u, N - 1u)) * ulong(sb1_u4);
        device const uint4* w2 = B_u4 + ulong(min(n_base + 2u, N - 1u)) * ulong(sb1_u4);
        device const uint4* w3 = B_u4 + ulong(min(n_base + 3u, N - 1u)) * ulong(sb1_u4);

        for (uint kv = tid; kv < K_vec; kv += 128u) {
            float4 xlo[MC], xhi[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) ElemTraits<T>::unpack_u4(A_u4[uint(m) * sa0_u4 + kv], xlo[m], xhi[m]);
            uint4 rw0 = w0[kv], rw1 = w1[kv], rw2 = w2[kv], rw3 = w3[kv];
            float4 wlo, whi;
            ElemTraits<T>::unpack_u4(rw0, wlo, whi);
            #pragma unroll
            for (int m = 0; m < MC; ++m) { acc[m][0] = fma(xlo[m], wlo, acc[m][0]); acc[m][0] = fma(xhi[m], whi, acc[m][0]); }
            ElemTraits<T>::unpack_u4(rw1, wlo, whi);
            #pragma unroll
            for (int m = 0; m < MC; ++m) { acc[m][1] = fma(xlo[m], wlo, acc[m][1]); acc[m][1] = fma(xhi[m], whi, acc[m][1]); }
            ElemTraits<T>::unpack_u4(rw2, wlo, whi);
            #pragma unroll
            for (int m = 0; m < MC; ++m) { acc[m][2] = fma(xlo[m], wlo, acc[m][2]); acc[m][2] = fma(xhi[m], whi, acc[m][2]); }
            ElemTraits<T>::unpack_u4(rw3, wlo, whi);
            #pragma unroll
            for (int m = 0; m < MC; ++m) { acc[m][3] = fma(xlo[m], wlo, acc[m][3]); acc[m][3] = fma(xhi[m], whi, acc[m][3]); }
        }
        const uint k_tail = K_vec << 3;
        for (uint k = k_tail + tid; k < K; k += 128u) {
            float xv[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) xv[m] = ElemTraits<T>::load_f32(A, long(m) * sa0 + long(k) * sa1);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                uint nr = n_base + uint(r);
                if (nr < N) {
                    float wv = ElemTraits<T>::load_f32(B, long(nr) * sb1 + long(k));
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) acc[m][r].x = fma(xv[m], wv, acc[m][r].x);
                }
            }
        }
    } else {
        for (uint k = tid; k < K; k += 128u) {
            float xv[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) xv[m] = ElemTraits<T>::load_f32(A, long(m) * sa0 + long(k) * sa1);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                uint nr = n_base + uint(r);
                if (nr < N) {
                    float wv = ElemTraits<T>::load_f32(B, long(nr) * sb1 + long(k));
                    #pragma unroll
                    for (int m = 0; m < MC; ++m) acc[m][r].x = fma(xv[m], wv, acc[m][r].x);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            float s = simd_sum((acc[m][r].x + acc[m][r].y) + (acc[m][r].z + acc[m][r].w));
            if (sl == 0u) red[(m * R + r) * K_WAVES + sid] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(R)) {
        uint nr = n_base + tid;
        if (nr < N) {
            float bval = has_bias ? ElemTraits<T>::load_f32(bias, long(nr) * args.sbias) : 0.0f;
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                float tot = red[(m * R + int(tid)) * K_WAVES + 0]
                          + red[(m * R + int(tid)) * K_WAVES + 1]
                          + red[(m * R + int(tid)) * K_WAVES + 2]
                          + red[(m * R + int(tid)) * K_WAVES + 3];
                float val = alpha * tot;
                if (has_beta) val += beta * ElemTraits<T>::load_f32(Cin, long(m) * args.sc0 + long(nr) * args.sc1);
                if (has_bias) val += bval;
                ElemTraits<T>::store_f32(C, long(m) * long(N) + long(nr), val);
            }
        }
    }
}

#define DEFINE_GEMV_COOP(SUFFIX, TYPE, MC) \
kernel void gemv_coop_##SUFFIX( \
    device const TYPE* A [[buffer(0)]], device const TYPE* B [[buffer(1)]], \
    device const TYPE* Cin [[buffer(2)]], device const TYPE* bias [[buffer(3)]], device TYPE* C [[buffer(4)]], \
    constant GemmArgs& args [[buffer(5)]], constant float2& ab [[buffer(6)]], \
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup float red[(MC) * 4 * 4]; \
    gemv_coop_impl<TYPE, MC>(A, B, Cin, bias, C, args, ab, red, tgid_x, tid, sl, sid); \
}

DEFINE_GEMV_COOP(f16_m1,  half,   1)
DEFINE_GEMV_COOP(f16_m4,  half,   4)
DEFINE_GEMV_COOP(bf16_m1, ushort, 1)
DEFINE_GEMV_COOP(bf16_m4, ushort, 4)

// ============================================================================
// GEMM Variant (a) — FAST INTERIOR PATH (zero fallback branches, minimal VGPRs!)
// Precondition: M % BM == 0, N % BN == 0, K % BK == 0, A row-major 16B aligned,
//               B (transposed if B_TRANS else row-major) 16B aligned, beta == 0.
// Supports optional bias + alpha in fp32 with ONE final rounding.
// ============================================================================

template <typename T, int BM, int BN, int BK, int TM, int TN, bool B_TRANS, bool USE_PF, uint GSWIZ>
inline void gemm_a_fast_impl(
    device const T* A,
    device const T* B,
    device const T* bias,
    device T* C,
    constant GemmArgs& args,
    constant float2& ab,
    threadgroup ushort* As,
    threadgroup ushort* Bs,
    uint2 tgid_raw, uint2 ntg, uint tid)
{
    constexpr int TX = BN / TN;
    constexpr int TY = BM / TM;
    constexpr int NTH = TX * TY;
    constexpr int PAD = 8;
    constexpr int SA = BM + PAD;
    constexpr int SB = BN + PAD;

    const uint2 tgid = (GSWIZ > 1u) ? swizzle_tg(tgid_raw, ntg, GSWIZ) : tgid_raw;
    const uint N = uint(args.N);
    const uint K = uint(args.K);
    const uint sa0 = uint(args.sa0);
    const uint sb_row = B_TRANS ? uint(args.sb1) : uint(args.sb0);
    const bool has_bias = (args.flags & 1L) != 0;
    const float alpha = ab.x;

    const uint m_base = tgid.y * uint(BM);
    const uint n_base = tgid.x * uint(BN);
    const uint tx = tid % uint(TX);
    const uint ty = tid / uint(TX);

    constexpr uint M_STEP = (TM >= 4) ? 4u : uint(TM);
    const uint m0 = ty * M_STEP;
    const uint m1 = m0 + uint(BM / 2);
    const uint n0 = tx * 4u;
    const uint n1 = n0 + uint(BN / 2);

    constexpr int BK8 = BK / 8;
    constexpr int BN8 = BN / 8;
    constexpr int A_U4 = BM * BK8;
    constexpr int A_IT = (A_U4 + NTH - 1) / NTH;
    constexpr int B_U4 = BN * BK8;
    constexpr int B_IT = (B_U4 + NTH - 1) / NTH;

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    auto compute_tile = [&]() {
        if constexpr (USE_PF && TM >= 4) {
            float4 a0_c = ElemTraits<T>::lds_load4_f32(As + m0);
            float4 a1_c = (TM >= 8) ? ElemTraits<T>::lds_load4_f32(As + m1) : float4(0.0f);
            float4 b0_c = ElemTraits<T>::lds_load4_f32(Bs + n0);
            float4 b1_c = (TN >= 8) ? ElemTraits<T>::lds_load4_f32(Bs + n1) : float4(0.0f);
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                float4 a0_n, a1_n, b0_n, b1_n;
                if (k + 1 < BK) {
                    a0_n = ElemTraits<T>::lds_load4_f32(As + uint(k + 1) * uint(SA) + m0);
                    if constexpr (TM >= 8) a1_n = ElemTraits<T>::lds_load4_f32(As + uint(k + 1) * uint(SA) + m1);
                    b0_n = ElemTraits<T>::lds_load4_f32(Bs + uint(k + 1) * uint(SB) + n0);
                    if constexpr (TN >= 8) b1_n = ElemTraits<T>::lds_load4_f32(Bs + uint(k + 1) * uint(SB) + n1);
                }
                float av[TM];
                av[0]=a0_c.x; av[1]=a0_c.y; av[2]=a0_c.z; av[3]=a0_c.w;
                if constexpr (TM >= 8) { av[4]=a1_c.x; av[5]=a1_c.y; av[6]=a1_c.z; av[7]=a1_c.w; }
                float bv[TN];
                bv[0]=b0_c.x; bv[1]=b0_c.y; bv[2]=b0_c.z; bv[3]=b0_c.w;
                if constexpr (TN >= 8) { bv[4]=b1_c.x; bv[5]=b1_c.y; bv[6]=b1_c.z; bv[7]=b1_c.w; }
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        acc[i][j] = fma(av[i], bv[j], acc[i][j]);
                if (k + 1 < BK) { a0_c = a0_n; a1_c = a1_n; b0_c = b0_n; b1_c = b1_n; }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                float av[TM];
                if constexpr (TM == 2) {
                    float2 a0 = ElemTraits<T>::lds_load2_f32(As + uint(k) * uint(SA) + m0);
                    av[0] = a0.x; av[1] = a0.y;
                } else {
                    float4 a0 = ElemTraits<T>::lds_load4_f32(As + uint(k) * uint(SA) + m0);
                    av[0]=a0.x; av[1]=a0.y; av[2]=a0.z; av[3]=a0.w;
                    if constexpr (TM >= 8) {
                        float4 a1 = ElemTraits<T>::lds_load4_f32(As + uint(k) * uint(SA) + m1);
                        av[4]=a1.x; av[5]=a1.y; av[6]=a1.z; av[7]=a1.w;
                    }
                }
                float4 b0 = ElemTraits<T>::lds_load4_f32(Bs + uint(k) * uint(SB) + n0);
                float bv[TN];
                bv[0]=b0.x; bv[1]=b0.y; bv[2]=b0.z; bv[3]=b0.w;
                if constexpr (TN >= 8) {
                    float4 b1 = ElemTraits<T>::lds_load4_f32(Bs + uint(k) * uint(SB) + n1);
                    bv[4]=b1.x; bv[5]=b1.y; bv[6]=b1.z; bv[7]=b1.w;
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        acc[i][j] = fma(av[i], bv[j], acc[i][j]);
            }
        }
    };

    if constexpr (!USE_PF) {
        // Direct global->LDS load (minimal VGPRs -> maximal wave occupancy!)
        for (uint k_base = 0u; k_base < K; k_base += uint(BK)) {
            #pragma unroll
            for (int l = 0; l < A_IT; ++l) {
                uint idx = tid + uint(l) * uint(NTH);
                if (A_U4 % NTH == 0 || idx < uint(A_U4)) {
                    uint lm = idx / uint(BK8);
                    uint lk8 = (idx % uint(BK8)) * 8u;
                    uint4 raw = *(device const uint4*)(A + ulong(m_base + lm) * ulong(sa0) + ulong(k_base + lk8));
                    store_t_u4_lds(raw, As + lk8 * uint(SA), uint(SA), lm);
                }
            }
            if constexpr (B_TRANS) {
                #pragma unroll
                for (int l = 0; l < B_IT; ++l) {
                    uint idx = tid + uint(l) * uint(NTH);
                    if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                        uint ln = idx / uint(BK8);
                        uint lk8 = (idx % uint(BK8)) * 8u;
                        uint4 raw = *(device const uint4*)(B + ulong(n_base + ln) * ulong(sb_row) + ulong(k_base + lk8));
                        store_t_u4_lds(raw, Bs + lk8 * uint(SB), uint(SB), ln);
                    }
                }
            } else {
                #pragma unroll
                for (int l = 0; l < B_IT; ++l) {
                    uint idx = tid + uint(l) * uint(NTH);
                    if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                        uint lk = idx / uint(BN8);
                        uint ln8 = (idx % uint(BN8)) * 8u;
                        *(threadgroup uint4*)(Bs + lk * uint(SB) + ln8) =
                            *(device const uint4*)(B + ulong(k_base + lk) * ulong(sb_row) + ulong(n_base + ln8));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            compute_tile();
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // Software-pipelined register prefetch across K tiles
        uint4 ar[A_IT], br[B_IT];
        auto pf = [&](uint kb) {
            #pragma unroll
            for (int l = 0; l < A_IT; ++l) {
                uint idx = tid + uint(l) * uint(NTH);
                if (A_U4 % NTH == 0 || idx < uint(A_U4)) {
                    uint lm = idx / uint(BK8);
                    uint lk8 = (idx % uint(BK8)) * 8u;
                    ar[l] = *(device const uint4*)(A + ulong(m_base + lm) * ulong(sa0) + ulong(kb + lk8));
                }
            }
            if constexpr (B_TRANS) {
                #pragma unroll
                for (int l = 0; l < B_IT; ++l) {
                    uint idx = tid + uint(l) * uint(NTH);
                    if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                        uint ln = idx / uint(BK8);
                        uint lk8 = (idx % uint(BK8)) * 8u;
                        br[l] = *(device const uint4*)(B + ulong(n_base + ln) * ulong(sb_row) + ulong(kb + lk8));
                    }
                }
            } else {
                #pragma unroll
                for (int l = 0; l < B_IT; ++l) {
                    uint idx = tid + uint(l) * uint(NTH);
                    if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                        uint lk = idx / uint(BN8);
                        uint ln8 = (idx % uint(BN8)) * 8u;
                        br[l] = *(device const uint4*)(B + ulong(kb + lk) * ulong(sb_row) + ulong(n_base + ln8));
                    }
                }
            }
        };
        auto commit = [&]() {
            #pragma unroll
            for (int l = 0; l < A_IT; ++l) {
                uint idx = tid + uint(l) * uint(NTH);
                if (A_U4 % NTH == 0 || idx < uint(A_U4)) {
                    uint lm = idx / uint(BK8);
                    uint lk8 = (idx % uint(BK8)) * 8u;
                    store_t_u4_lds(ar[l], As + lk8 * uint(SA), uint(SA), lm);
                }
            }
            if constexpr (B_TRANS) {
                #pragma unroll
                for (int l = 0; l < B_IT; ++l) {
                    uint idx = tid + uint(l) * uint(NTH);
                    if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                        uint ln = idx / uint(BK8);
                        uint lk8 = (idx % uint(BK8)) * 8u;
                        store_t_u4_lds(br[l], Bs + lk8 * uint(SB), uint(SB), ln);
                    }
                }
            } else {
                #pragma unroll
                for (int l = 0; l < B_IT; ++l) {
                    uint idx = tid + uint(l) * uint(NTH);
                    if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                        uint lk = idx / uint(BN8);
                        uint ln8 = (idx % uint(BN8)) * 8u;
                        *(threadgroup uint4*)(Bs + lk * uint(SB) + ln8) = br[l];
                    }
                }
            }
        };

        pf(0u);
        commit();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k_base = uint(BK); k_base < K; k_base += uint(BK)) {
            pf(k_base);
            compute_tile();
            threadgroup_barrier(mem_flags::mem_threadgroup);
            commit();
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        compute_tile();
    }

    // Epilogue (alpha * acc + optional bias in fp32, ONE final rounding, vectorized store4)
    float bvals[TN];
    if (has_bias) {
        const long sbias = args.sbias;
        #pragma unroll
        for (int j = 0; j < 4; ++j) bvals[j] = ElemTraits<T>::load_f32(bias, long(n_base + n0 + uint(j)) * sbias);
        if constexpr (TN >= 8) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) bvals[j + 4] = ElemTraits<T>::load_f32(bias, long(n_base + n1 + uint(j)) * sbias);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < TN; ++j) bvals[j] = 0.0f;
    }

    constexpr int MF = (TM < 4) ? TM : 4;
    #pragma unroll
    for (int i = 0; i < MF; ++i) {
        ulong row_off = ulong(m_base + m0 + uint(i)) * ulong(N);
        ElemTraits<T>::store4_f32(C, row_off + ulong(n_base + n0),
            fma(alpha, acc[i][0], bvals[0]), fma(alpha, acc[i][1], bvals[1]),
            fma(alpha, acc[i][2], bvals[2]), fma(alpha, acc[i][3], bvals[3]));
        if constexpr (TN >= 8) {
            ElemTraits<T>::store4_f32(C, row_off + ulong(n_base + n1),
                fma(alpha, acc[i][4], bvals[4]), fma(alpha, acc[i][5], bvals[5]),
                fma(alpha, acc[i][6], bvals[6]), fma(alpha, acc[i][7], bvals[7]));
        }
    }
    if constexpr (TM >= 8) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ulong row_off = ulong(m_base + m1 + uint(i)) * ulong(N);
            ElemTraits<T>::store4_f32(C, row_off + ulong(n_base + n0),
                fma(alpha, acc[i+4][0], bvals[0]), fma(alpha, acc[i+4][1], bvals[1]),
                fma(alpha, acc[i+4][2], bvals[2]), fma(alpha, acc[i+4][3], bvals[3]));
            if constexpr (TN >= 8) {
                ElemTraits<T>::store4_f32(C, row_off + ulong(n_base + n1),
                    fma(alpha, acc[i+4][4], bvals[4]), fma(alpha, acc[i+4][5], bvals[5]),
                    fma(alpha, acc[i+4][6], bvals[6]), fma(alpha, acc[i+4][7], bvals[7]));
            }
        }
    }
}

#define DEFINE_GEMM_A_FAST(SUFFIX, TYPE, BM, BN, BK, TM, TN, BT, PF, SW) \
kernel void gemm_af_##SUFFIX( \
    device const TYPE* A [[buffer(0)]], \
    device const TYPE* B [[buffer(1)]], \
    device const TYPE* bias [[buffer(2)]], \
    device TYPE* C [[buffer(3)]], \
    constant GemmArgs& args [[buffer(4)]], \
    constant float2& ab [[buffer(5)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 ntg [[threadgroups_per_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup ushort As[(BK) * ((BM) + 8)]; \
    threadgroup ushort Bs[(BK) * ((BN) + 8)]; \
    gemm_a_fast_impl<TYPE, BM, BN, BK, TM, TN, BT, PF, SW>(A, B, bias, C, args, ab, As, Bs, tgid, ntg, tid); \
}

// Fast-interior NT (B transposed = nn.Linear hot path) & NN (torch.mm)
// Large 64x64x32 (64 threads, 8x8 strided): direct-load (peak >=512, 2.76 TF) & prefetch (peak M=64..256)
DEFINE_GEMM_A_FAST(f16_64_nt_m0,   half,   64, 64, 32, 8, 8, true,  false, 8u)
DEFINE_GEMM_A_FAST(f16_64_nt_pf,   half,   64, 64, 32, 8, 8, true,  true,  8u)
DEFINE_GEMM_A_FAST(f16_64_nn_m0,   half,   64, 64, 32, 8, 8, false, false, 8u)
DEFINE_GEMM_A_FAST(bf16_64_nt_pf,  ushort, 64, 64, 32, 8, 8, true,  true,  8u)
DEFINE_GEMM_A_FAST(bf16_64_nn_pf,  ushort, 64, 64, 32, 8, 8, false, true,  8u)

// Small-M fast-interior tiles (NT + NN)
DEFINE_GEMM_A_FAST(f16_32_nt,      half,   32, 64, 32, 4, 4, true,  true,  1u)
DEFINE_GEMM_A_FAST(f16_32_nn,      half,   32, 64, 32, 4, 4, false, true,  1u)
DEFINE_GEMM_A_FAST(bf16_32_nt,     ushort, 32, 64, 32, 4, 4, true,  true,  1u)
DEFINE_GEMM_A_FAST(bf16_32_nn,     ushort, 32, 64, 32, 4, 4, false, true,  1u)

DEFINE_GEMM_A_FAST(f16_16_nt,      half,   16, 64, 32, 4, 4, true,  false, 1u)
DEFINE_GEMM_A_FAST(f16_16_nn,      half,   16, 64, 32, 4, 4, false, false, 1u)
DEFINE_GEMM_A_FAST(bf16_16_nt,     ushort, 16, 64, 32, 4, 4, true,  false, 1u)
DEFINE_GEMM_A_FAST(bf16_16_nn,     ushort, 16, 64, 32, 4, 4, false, false, 1u)

DEFINE_GEMM_A_FAST(f16_8_nt,       half,    8, 64, 64, 2, 4, true,  false, 1u)
DEFINE_GEMM_A_FAST(f16_8_nn,       half,    8, 64, 64, 2, 4, false, false, 1u)
DEFINE_GEMM_A_FAST(bf16_8_nt,      ushort,  8, 64, 64, 2, 4, true,  false, 1u)
DEFINE_GEMM_A_FAST(bf16_8_nn,      ushort,  8, 64, 64, 2, 4, false, false, 1u)

// BF16 float-LDS 64x64x16 NN fast path (8.7KB LDS, zero inner-loop bf16 unpack -> 2.17+ TF on 2048^3!)
kernel void gemm_af_bf16_64_nn_flds(
    device const ushort* A [[buffer(0)]],
    device const ushort* B [[buffer(1)]],
    device const ushort* bias [[buffer(2)]],
    device ushort* C [[buffer(3)]],
    constant GemmArgs& args [[buffer(4)]],
    constant float2& ab [[buffer(5)]],
    uint2 tgid_raw [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 16, SA = BM + 4, SB = BN + 4;
    threadgroup float As[BK * SA];
    threadgroup float Bs[BK * SB];

    const uint2 tgid = swizzle_tg(tgid_raw, ntg, 8u);
    const uint N = uint(args.N), K = uint(args.K);
    const uint sa0 = uint(args.sa0), sb0 = uint(args.sb0);
    const bool has_bias = (args.flags & 1L) != 0;
    const float alpha = ab.x;

    const uint m_base = tgid.y * 64u;
    const uint n_base = tgid.x * 64u;
    const uint tx = tid & 7u, ty = tid >> 3;
    const uint m0 = ty * 4u, m1 = m0 + 32u;
    const uint n0 = tx * 4u, n1 = n0 + 32u;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    for (uint k_base = 0u; k_base < K; k_base += 16u) {
        // 64*16/8 = 128 uint4s -> 2 loads/thread for A, 2 loads/thread for B
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            uint idx = tid + uint(l) * 64u;
            uint lm = idx >> 1;
            uint lk8 = (idx & 1u) << 3;
            uint4 raw = *(device const uint4*)(A + ulong(m_base + lm) * ulong(sa0) + ulong(k_base + lk8));
            float4 lo = bf16_u2_to_f4(raw.xy);
            float4 hi = bf16_u2_to_f4(raw.zw);
            As[(lk8 + 0u) * SA + lm] = lo.x; As[(lk8 + 1u) * SA + lm] = lo.y;
            As[(lk8 + 2u) * SA + lm] = lo.z; As[(lk8 + 3u) * SA + lm] = lo.w;
            As[(lk8 + 4u) * SA + lm] = hi.x; As[(lk8 + 5u) * SA + lm] = hi.y;
            As[(lk8 + 6u) * SA + lm] = hi.z; As[(lk8 + 7u) * SA + lm] = hi.w;
        }
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            uint idx = tid + uint(l) * 64u;
            uint lk = idx >> 3;
            uint ln8 = (idx & 7u) << 3;
            uint4 raw = *(device const uint4*)(B + ulong(k_base + lk) * ulong(sb0) + ulong(n_base + ln8));
            *(threadgroup float4*)(Bs + lk * SB + ln8 + 0u) = bf16_u2_to_f4(raw.xy);
            *(threadgroup float4*)(Bs + lk * SB + ln8 + 4u) = bf16_u2_to_f4(raw.zw);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float4 a0 = *(threadgroup float4*)(As + k * SA + m0);
            float4 a1 = *(threadgroup float4*)(As + k * SA + m1);
            float4 b0 = *(threadgroup float4*)(Bs + k * SB + n0);
            float4 b1 = *(threadgroup float4*)(Bs + k * SB + n1);
            float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            float bv[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float bvals[8];
    if (has_bias) {
        const long sbias = args.sbias;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bvals[j]     = bf16_to_float(bias[long(n_base + n0 + uint(j)) * sbias]);
            bvals[j + 4] = bf16_to_float(bias[long(n_base + n1 + uint(j)) * sbias]);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) bvals[j] = 0.0f;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ulong r0 = ulong(m_base + m0 + uint(i)) * ulong(N);
        ulong r1 = ulong(m_base + m1 + uint(i)) * ulong(N);
        ElemTraits<ushort>::store4_f32(C, r0 + ulong(n_base + n0),
            fma(alpha, acc[i][0], bvals[0]), fma(alpha, acc[i][1], bvals[1]),
            fma(alpha, acc[i][2], bvals[2]), fma(alpha, acc[i][3], bvals[3]));
        ElemTraits<ushort>::store4_f32(C, r0 + ulong(n_base + n1),
            fma(alpha, acc[i][4], bvals[4]), fma(alpha, acc[i][5], bvals[5]),
            fma(alpha, acc[i][6], bvals[6]), fma(alpha, acc[i][7], bvals[7]));
        ElemTraits<ushort>::store4_f32(C, r1 + ulong(n_base + n0),
            fma(alpha, acc[i+4][0], bvals[0]), fma(alpha, acc[i+4][1], bvals[1]),
            fma(alpha, acc[i+4][2], bvals[2]), fma(alpha, acc[i+4][3], bvals[3]));
        ElemTraits<ushort>::store4_f32(C, r1 + ulong(n_base + n1),
            fma(alpha, acc[i+4][4], bvals[4]), fma(alpha, acc[i+4][5], bvals[5]),
            fma(alpha, acc[i+4][6], bvals[6]), fma(alpha, acc[i+4][7], bvals[7]));
    }
}

// ============================================================================
// GEMM Variant (a) — GENERAL PATH (any M, N, K; NN/NT/TN/TT; beta!=0; zero OOB)
// ============================================================================

template <typename T, int BM, int BN, int BK, int TM, int TN, uint GSWIZ>
inline void gemm_a_gen_impl(
    device const T* A, device const T* B,
    device const T* Cin, device const T* bias, device T* C,
    constant GemmArgs& args, constant float2& ab,
    threadgroup ushort* As, threadgroup ushort* Bs,
    uint2 tgid_raw, uint2 ntg, uint tid)
{
    constexpr int TX = BN / TN;
    constexpr int TY = BM / TM;
    constexpr int NTH = TX * TY;
    constexpr int SA = BM + 8;
    constexpr int SB = BN + 8;

    const uint2 tgid = (GSWIZ > 1u) ? swizzle_tg(tgid_raw, ntg, GSWIZ) : tgid_raw;
    const long M = args.M, N = args.N, K = args.K;
    const long sa0 = args.sa0, sa1 = args.sa1, sb0 = args.sb0, sb1 = args.sb1;
    const bool has_bias = (args.flags & 1L) != 0;
    const bool has_beta = (args.flags & 2L) != 0;
    const bool a_trans  = (args.flags & 16L) != 0;
    const bool b_trans  = (args.flags & 32L) != 0;
    const float alpha = ab.x, beta = ab.y;

    const long m_base = long(tgid.y) * long(BM);
    const long n_base = long(tgid.x) * long(BN);
    if (m_base >= M || n_base >= N) return;

    const uint tx = tid % uint(TX);
    const uint ty = tid / uint(TX);
    constexpr uint M_STEP = (TM >= 4) ? 4u : uint(TM);
    const uint m0 = ty * M_STEP;
    const uint m1 = m0 + uint(BM / 2);
    const uint n0 = tx * 4u;
    const uint n1 = n0 + uint(BN / 2);

    constexpr int A_ELEMS = BM * BK;
    constexpr int B_ELEMS = BN * BK;
    constexpr int A_SC = (A_ELEMS + NTH - 1) / NTH;
    constexpr int B_SC = (B_ELEMS + NTH - 1) / NTH;

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    for (long k_base = 0; k_base < K; k_base += long(BK)) {
        for (int l = 0; l < A_SC; ++l) {
            uint idx = tid + uint(l) * uint(NTH);
            if (A_ELEMS % NTH == 0 || idx < uint(A_ELEMS)) {
                uint lm = (!a_trans) ? (idx / uint(BK)) : (idx % uint(BM));
                uint lk = (!a_trans) ? (idx % uint(BK)) : (idx / uint(BM));
                long gm = m_base + long(lm);
                long gk = k_base + long(lk);
                As[lk * uint(SA) + lm] = (gm < M && gk < K) ? as_type<ushort>(A[gm * sa0 + gk * sa1]) : 0u;
            }
        }
        for (int l = 0; l < B_SC; ++l) {
            uint idx = tid + uint(l) * uint(NTH);
            if (B_ELEMS % NTH == 0 || idx < uint(B_ELEMS)) {
                uint ln = b_trans ? (idx / uint(BK)) : (idx % uint(BN));
                uint lk = b_trans ? (idx % uint(BK)) : (idx / uint(BN));
                long gn = n_base + long(ln);
                long gk = k_base + long(lk);
                Bs[lk * uint(SB) + ln] = (gn < N && gk < K) ? as_type<ushort>(B[gk * sb0 + gn * sb1]) : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float av[TM];
            if constexpr (TM == 2) {
                float2 a0 = ElemTraits<T>::lds_load2_f32(As + uint(k) * uint(SA) + m0);
                av[0] = a0.x; av[1] = a0.y;
            } else {
                float4 a0 = ElemTraits<T>::lds_load4_f32(As + uint(k) * uint(SA) + m0);
                av[0]=a0.x; av[1]=a0.y; av[2]=a0.z; av[3]=a0.w;
                if constexpr (TM >= 8) {
                    float4 a1 = ElemTraits<T>::lds_load4_f32(As + uint(k) * uint(SA) + m1);
                    av[4]=a1.x; av[5]=a1.y; av[6]=a1.z; av[7]=a1.w;
                }
            }
            float4 b0 = ElemTraits<T>::lds_load4_f32(Bs + uint(k) * uint(SB) + n0);
            float bv[TN];
            bv[0]=b0.x; bv[1]=b0.y; bv[2]=b0.z; bv[3]=b0.w;
            if constexpr (TN >= 8) {
                float4 b1 = ElemTraits<T>::lds_load4_f32(Bs + uint(k) * uint(SB) + n1);
                bv[4]=b1.x; bv[5]=b1.y; bv[6]=b1.z; bv[7]=b1.w;
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float bvals[TN];
    if (has_bias) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            long gn = n_base + long(n0 + uint(j));
            bvals[j] = (gn < N) ? ElemTraits<T>::load_f32(bias, gn * args.sbias) : 0.0f;
        }
        if constexpr (TN >= 8) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                long gn = n_base + long(n1 + uint(j));
                bvals[j + 4] = (gn < N) ? ElemTraits<T>::load_f32(bias, gn * args.sbias) : 0.0f;
            }
        }
    }

    auto write_row = [&](long gm, int ii) {
        if (gm >= M) return;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            long gn = n_base + long(n0 + uint(j));
            if (gn < N) {
                float val = alpha * acc[ii][j];
                if (has_beta) val += beta * ElemTraits<T>::load_f32(Cin, gm * args.sc0 + gn * args.sc1);
                if (has_bias) val += bvals[j];
                ElemTraits<T>::store_f32(C, gm * N + gn, val);
            }
        }
        if constexpr (TN >= 8) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                long gn = n_base + long(n1 + uint(j));
                if (gn < N) {
                    float val = alpha * acc[ii][j + 4];
                    if (has_beta) val += beta * ElemTraits<T>::load_f32(Cin, gm * args.sc0 + gn * args.sc1);
                    if (has_bias) val += bvals[j + 4];
                    ElemTraits<T>::store_f32(C, gm * N + gn, val);
                }
            }
        }
    };

    constexpr int MF = (TM < 4) ? TM : 4;
    #pragma unroll
    for (int i = 0; i < MF; ++i) write_row(m_base + long(m0 + uint(i)), i);
    if constexpr (TM >= 8) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) write_row(m_base + long(m1 + uint(i)), i + 4);
    }
}

#define DEFINE_GEMM_A_GEN(SUFFIX, TYPE, BM, BN, BK, TM, TN, SW) \
kernel void gemm_ag_##SUFFIX( \
    device const TYPE* A [[buffer(0)]], device const TYPE* B [[buffer(1)]], \
    device const TYPE* Cin [[buffer(2)]], device const TYPE* bias [[buffer(3)]], device TYPE* C [[buffer(4)]], \
    constant GemmArgs& args [[buffer(5)]], constant float2& ab [[buffer(6)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup ushort As[(BK) * ((BM) + 8)]; \
    threadgroup ushort Bs[(BK) * ((BN) + 8)]; \
    gemm_a_gen_impl<TYPE, BM, BN, BK, TM, TN, SW>(A, B, Cin, bias, C, args, ab, As, Bs, tgid, ntg, tid); \
}

DEFINE_GEMM_A_GEN(f16_64,   half,   64, 64, 32, 8, 8, 8u)
DEFINE_GEMM_A_GEN(bf16_64,  ushort, 64, 64, 32, 8, 8, 8u)
DEFINE_GEMM_A_GEN(f16_16,   half,   16, 64, 32, 4, 4, 1u)
DEFINE_GEMM_A_GEN(bf16_16,  ushort, 16, 64, 32, 4, 4, 1u)

// ============================================================================
// GEMM Variant (b): float(dot(half2, half2)) — kept for reproducible evaluation
// ============================================================================

kernel void gemm_b_f16_64x64(
    device const half* A [[buffer(0)]], device const half* B [[buffer(1)]],
    device const half* Cin [[buffer(2)]], device const half* bias [[buffer(3)]], device half* C [[buffer(4)]],
    constant GemmArgs& args [[buffer(5)]], constant float2& ab [[buffer(6)]],
    uint2 tgid_raw [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32, TM = 8, TN = 8, SK = BK + 8;
    threadgroup half As[BM * SK];
    threadgroup half Bs[BN * SK];

    const uint2 tgid = swizzle_tg(tgid_raw, ntg, 8u);
    const long M = args.M, N = args.N, K = args.K;
    const long sa0 = args.sa0, sa1 = args.sa1, sb0 = args.sb0, sb1 = args.sb1;
    const bool has_bias = (args.flags & 1L) != 0;
    const bool has_beta = (args.flags & 2L) != 0;
    const float alpha = ab.x, beta = ab.y;

    const long m_base = long(tgid.y) * BM;
    const long n_base = long(tgid.x) * BN;
    if (m_base >= M || n_base >= N) return;

    const uint tx = tid & 7u, ty = tid >> 3;
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    for (long k_base = 0; k_base < K; k_base += BK) {
        for (uint idx = tid; idx < uint(BM * BK); idx += 64u) {
            uint lm = idx / uint(BK), lk = idx % uint(BK);
            long gm = m_base + long(lm), gk = k_base + long(lk);
            As[lm * SK + lk] = (gm < M && gk < K) ? A[gm * sa0 + gk * sa1] : half(0.0h);
        }
        for (uint idx = tid; idx < uint(BN * BK); idx += 64u) {
            uint ln = idx / uint(BK), lk = idx % uint(BK);
            long gn = n_base + long(ln), gk = k_base + long(lk);
            Bs[ln * SK + lk] = (gn < N && gk < K) ? B[gk * sb0 + gn * sb1] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int k2 = 0; k2 < BK; k2 += 2) {
            half2 ar[TM], br[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = *(threadgroup half2*)(As + (ty + uint(i) * 8u) * SK + k2);
            #pragma unroll
            for (int j = 0; j < TN; ++j) br[j] = *(threadgroup half2*)(Bs + (tx + uint(j) * 8u) * SK + k2);
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += float(dot(ar[i], br[j]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        long gm = m_base + long(ty + uint(i) * 8u);
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            long gn = n_base + long(tx + uint(j) * 8u);
            if (gn >= N) continue;
            float val = alpha * acc[i][j];
            if (has_beta) val += beta * float(Cin[gm * args.sc0 + gn * args.sc1]);
            if (has_bias) val += float(bias[gn * args.sbias]);
            C[gm * N + gn] = half(val);
        }
    }
}

// ============================================================================
// GEMM Variant (c): half2 partial sums flushed to float2 every 4 or 8 products
// ============================================================================

template <int FLUSH_K>
inline void gemm_c_f16_impl(
    device const half* A, device const half* B,
    device const half* Cin, device const half* bias, device half* C,
    constant GemmArgs& args, constant float2& ab,
    threadgroup half* As, threadgroup half* Bs,
    uint2 tgid_raw, uint2 ntg, uint tid)
{
    constexpr int BM = 64, BN = 128, BK = 16, TM = 4, TN = 8, TN2 = 4;
    constexpr int TX = 16, NTH = 256, SA = BM + 8, SB = BN + 8;

    const uint2 tgid = swizzle_tg(tgid_raw, ntg, 8u);
    const long M = args.M, N = args.N, K = args.K;
    const long sa0 = args.sa0, sa1 = args.sa1, sb0 = args.sb0, sb1 = args.sb1;
    const bool has_bias = (args.flags & 1L) != 0;
    const bool has_beta = (args.flags & 2L) != 0;
    const float alpha = ab.x, beta = ab.y;

    const long m_base = long(tgid.y) * BM;
    const long n_base = long(tgid.x) * BN;
    if (m_base >= M || n_base >= N) return;

    const uint tx = tid % TX, ty = tid / TX;
    const uint m0 = ty * 4u, n0 = tx * 4u, n1 = n0 + 64u;

    float2 acc[TM][TN2];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN2; ++j) acc[i][j] = float2(0.0f);

    for (long k_base = 0; k_base < K; k_base += BK) {
        for (uint idx = tid; idx < uint(BM * BK); idx += NTH) {
            uint lm = idx / uint(BK), lk = idx % uint(BK);
            long gm = m_base + long(lm), gk = k_base + long(lk);
            As[lk * SA + lm] = (gm < M && gk < K) ? A[gm * sa0 + gk * sa1] : half(0.0h);
        }
        for (uint idx = tid; idx < uint(BN * BK); idx += NTH) {
            uint ln = idx / uint(BK), lk = idx % uint(BK);
            long gn = n_base + long(ln), gk = k_base + long(lk);
            Bs[lk * SB + ln] = (gn < N && gk < K) ? B[gk * sb0 + gn * sb1] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ko = 0; ko < BK; ko += FLUSH_K) {
            half2 part[TM][TN2];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN2; ++j) part[i][j] = half2(0.0h);

            #pragma unroll
            for (int ki = 0; ki < FLUSH_K; ++ki) {
                int k = ko + ki;
                half4 a0 = *(threadgroup half4*)(As + k * SA + m0);
                half4 b0 = *(threadgroup half4*)(Bs + k * SB + n0);
                half4 b1 = *(threadgroup half4*)(Bs + k * SB + n1);
                half2 av[4] = { half2(a0.x), half2(a0.y), half2(a0.z), half2(a0.w) };
                half2 bv[4] = { b0.xy, b0.zw, b1.xy, b1.zw };
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        part[i][j] = fma(av[i], bv[j], part[i][j]);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += float2(part[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        long gm = m_base + long(m0 + uint(i));
        if (gm >= M) continue;
        float vals[8] = {
            acc[i][0].x, acc[i][0].y, acc[i][1].x, acc[i][1].y,
            acc[i][2].x, acc[i][2].y, acc[i][3].x, acc[i][3].y
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            long gn = n_base + long(n0 + uint(j));
            if (gn < N) {
                float v = alpha * vals[j];
                if (has_beta) v += beta * float(Cin[gm * args.sc0 + gn * args.sc1]);
                if (has_bias) v += float(bias[gn * args.sbias]);
                C[gm * N + gn] = half(v);
            }
            long gn2 = n_base + long(n1 + uint(j));
            if (gn2 < N) {
                float v = alpha * vals[j + 4];
                if (has_beta) v += beta * float(Cin[gm * args.sc0 + gn2 * args.sc1]);
                if (has_bias) v += float(bias[gn2 * args.sbias]);
                C[gm * N + gn2] = half(v);
            }
        }
    }
}

kernel void gemm_c_f16_f4(
    device const half* A [[buffer(0)]], device const half* B [[buffer(1)]],
    device const half* Cin [[buffer(2)]], device const half* bias [[buffer(3)]], device half* C [[buffer(4)]],
    constant GemmArgs& args [[buffer(5)]], constant float2& ab [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half As[16 * (64 + 8)];
    threadgroup half Bs[16 * (128 + 8)];
    gemm_c_f16_impl<4>(A, B, Cin, bias, C, args, ab, As, Bs, tg, ntg, tid);
}

kernel void gemm_c_f16_f8(
    device const half* A [[buffer(0)]], device const half* B [[buffer(1)]],
    device const half* Cin [[buffer(2)]], device const half* bias [[buffer(3)]], device half* C [[buffer(4)]],
    constant GemmArgs& args [[buffer(5)]], constant float2& ab [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup half As[16 * (64 + 8)];
    threadgroup half Bs[16 * (128 + 8)];
    gemm_c_f16_impl<8>(A, B, Cin, bias, C, args, ab, As, Bs, tg, ntg, tid);
}

// ============================================================================
// Phase 1b: Skinny Small-M Kernels (M = 5..64+, fp16 + bf16)
// ============================================================================
// 1. skinny_wave_8x4: 4 Wave32s/TG, 4 N-rows/wave (16 N-rows/TG), 8 M-rows
//    (clamped, arbitrary M & N), per-wave K-stagger, zero LDS, zero barriers.
//    Best for M = 5..8 (B K-contiguous, 16B aligned, K % 8 == 0).
// 2. skinny_wshare_8x4: spt=ceil(M/8) Wave32s/TG share the SAME 4 N-rows via
//    L0/L1 cache (single pass over W from GDDR6!), each wave handles 8 M-rows,
//    per-TG K-stagger, zero LDS, zero barriers. Best for M = 9..24 (and odd-N
//    fallback up to M = 64).
// 3. gemm_sk_{32,64}_{nt,nn} + splitk_reduce: K-staggered Split-K tiled GEMM
//    (clamped M -> arbitrary M, N % 64 == 0, K % 32 == 0). Breaks power-of-2
//    K=4096 channel/L2 conflicts and saturates all 20 CUs (~256-320 TGs).
//    Best for M = 25..32 (32x64x32 direct-load) and M = 33..128 (64x64x32 pf).
// All kernels accumulate in fp32, apply alpha/beta/bias in fp32, ONE rounding.
// ============================================================================

template <typename T, bool WSHARE>
inline void skinny_8x4_impl(
    device const uint4* A_u4,
    device const uint4* B_u4,
    device const T* Cin,
    device const T* bias,
    device T* C,
    constant GemmArgs& args,
    constant float2& ab,
    uint2 tgid, uint sl, uint sid, uint spt)
{
    const uint M = uint(args.M);
    const uint N = uint(args.N);
    const uint K_vec = uint(args.K >> 3);
    const ulong sa0_u4 = ulong(args.sa0 >> 3);
    const ulong sb1_u4 = ulong(args.sb1 >> 3);

    const uint wid = tgid.x * spt + sid;
    const uint n_base = WSHARE ? (tgid.x * 4u) : (wid * 4u);
    if (n_base >= N) return;
    const uint m_base = WSHARE ? ((tgid.y * spt + sid) * 8u) : (tgid.y * 8u);
    if (m_base >= M) return;

    device const uint4* wp0 = B_u4 + ulong(min(n_base + 0u, N - 1u)) * sb1_u4;
    device const uint4* wp1 = B_u4 + ulong(min(n_base + 1u, N - 1u)) * sb1_u4;
    device const uint4* wp2 = B_u4 + ulong(min(n_base + 2u, N - 1u)) * sb1_u4;
    device const uint4* wp3 = B_u4 + ulong(min(n_base + 3u, N - 1u)) * sb1_u4;

    ulong x_off[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        x_off[m] = ulong(min(m_base + uint(m), M - 1u)) * sa0_u4;
    }

    const uint stag_id = WSHARE ? tgid.x : wid;
    const uint shift = (K_vec >= 512u) ? ((stag_id & 15u) * 32u) : 0u;

    float acc[8][4];
    #pragma unroll
    for (int m = 0; m < 8; ++m)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[m][r] = 0.0f;

    for (uint kv = sl; kv < K_vec; kv += 32u) {
        uint k0 = kv + shift;
        if (k0 >= K_vec) k0 -= K_vec;

        uint4 wr0 = wp0[k0];
        uint4 wr1 = wp1[k0];
        uint4 wr2 = wp2[k0];
        uint4 wr3 = wp3[k0];

        float4 wlo[4], whi[4];
        ElemTraits<T>::unpack_u4(wr0, wlo[0], whi[0]);
        ElemTraits<T>::unpack_u4(wr1, wlo[1], whi[1]);
        ElemTraits<T>::unpack_u4(wr2, wlo[2], whi[2]);
        ElemTraits<T>::unpack_u4(wr3, wlo[3], whi[3]);

        #pragma unroll
        for (int m = 0; m < 8; m += 2) {
            uint4 xr0 = A_u4[x_off[m] + ulong(k0)];
            uint4 xr1 = A_u4[x_off[m + 1] + ulong(k0)];
            float4 x0lo, x0hi, x1lo, x1hi;
            ElemTraits<T>::unpack_u4(xr0, x0lo, x0hi);
            ElemTraits<T>::unpack_u4(xr1, x1lo, x1hi);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s0 = acc[m][r], s1 = acc[m + 1][r];
                s0 = fma(x0lo.x, wlo[r].x, s0); s1 = fma(x1lo.x, wlo[r].x, s1);
                s0 = fma(x0lo.y, wlo[r].y, s0); s1 = fma(x1lo.y, wlo[r].y, s1);
                s0 = fma(x0lo.z, wlo[r].z, s0); s1 = fma(x1lo.z, wlo[r].z, s1);
                s0 = fma(x0lo.w, wlo[r].w, s0); s1 = fma(x1lo.w, wlo[r].w, s1);
                s0 = fma(x0hi.x, whi[r].x, s0); s1 = fma(x1hi.x, whi[r].x, s1);
                s0 = fma(x0hi.y, whi[r].y, s0); s1 = fma(x1hi.y, whi[r].y, s1);
                s0 = fma(x0hi.z, whi[r].z, s0); s1 = fma(x1hi.z, whi[r].z, s1);
                acc[m][r]     = fma(x0hi.w, whi[r].w, s0);
                acc[m + 1][r] = fma(x1hi.w, whi[r].w, s1);
            }
        }
    }

    const bool has_bias = (args.flags & 1L) != 0;
    const bool has_beta = (args.flags & 2L) != 0;
    const float alpha = ab.x;
    const float beta = ab.y;

    float bvals[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (has_bias && sl == 0u) {
        const long sbias = args.sbias;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint gn = n_base + uint(r);
            if (gn < N) bvals[r] = ElemTraits<T>::load_f32(bias, long(gn) * sbias);
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        uint gm = m_base + uint(m);
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s = simd_sum(acc[m][r]);
                uint gn = n_base + uint(r);
                if (sl == 0u && gn < N) {
                    float val = alpha * s;
                    if (has_beta) val += beta * ElemTraits<T>::load_f32(Cin, long(gm) * args.sc0 + long(gn) * args.sc1);
                    if (has_bias) val += bvals[r];
                    ElemTraits<T>::store_f32(C, long(gm) * long(N) + long(gn), val);
                }
            }
        }
    }
}

#define DEFINE_SKINNY_8X4(NAME, TYPE, WSHARE) \
kernel void NAME( \
    device const uint4* A [[buffer(0)]], \
    device const uint4* B [[buffer(1)]], \
    device const TYPE* Cin [[buffer(2)]], \
    device const TYPE* bias [[buffer(3)]], \
    device TYPE* C [[buffer(4)]], \
    constant GemmArgs& args [[buffer(5)]], \
    constant float2& ab [[buffer(6)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint sl [[thread_index_in_simdgroup]], \
    uint sid [[simdgroup_index_in_threadgroup]], \
    uint spt [[simdgroups_per_threadgroup]]) \
{ \
    skinny_8x4_impl<TYPE, WSHARE>(A, B, Cin, bias, C, args, ab, tgid, sl, sid, spt); \
}

DEFINE_SKINNY_8X4(skinny_wave_8x4_f16,    half,   false)
DEFINE_SKINNY_8X4(skinny_wave_8x4_bf16,   ushort, false)
DEFINE_SKINNY_8X4(skinny_wshare_8x4_f16,  half,   true)
DEFINE_SKINNY_8X4(skinny_wshare_8x4_bf16, ushort, true)

// ----------------------------------------------------------------------------
// Split-K Staggered Tiled GEMM (Pass 1: fp32 partials to Scratch[sk, M, N])
// Preconditions: a_vec8_n, b_vec8_{t,n}, N % 64 == 0, K % 32 == 0, K >= 32.
// Works for ANY M >= 1 (row-clamped A load + guarded Scratch store), NT & NN.
// ----------------------------------------------------------------------------
template <typename T, int BM, int BN, int BK, int TM, int TN, bool B_TRANS, bool USE_PF>
inline void gemm_sk_impl(
    device const T* A,
    device const T* B,
    device float* Scratch,
    constant GemmArgs& args,
    threadgroup ushort* As,
    threadgroup ushort* Bs,
    uint3 tgid, uint tid)
{
    constexpr int TX = BN / TN;
    constexpr int TY = BM / TM;
    constexpr int NTH = TX * TY;
    constexpr int SA = BM + 8;
    constexpr int SB = BN + 8;

    const uint M = uint(args.M);
    const uint N = uint(args.N);
    const uint K = uint(args.K);
    const uint sa0 = uint(args.sa0);
    const uint sb_row = B_TRANS ? uint(args.sb1) : uint(args.sb0);

    const uint m_base = tgid.y * uint(BM);
    const uint n_base = tgid.x * uint(BN);
    if (m_base >= M || n_base >= N) return;

    const uint total_ktiles = K / uint(BK);
    const uint sk = uint(args.sk_splits);
    const uint t_per_s = (total_ktiles + sk - 1u) / sk;
    const uint kt_start = min(tgid.z * t_per_s, total_ktiles);
    const uint kt_end   = min((tgid.z + 1u) * t_per_s, total_ktiles);
    const uint kt_count = kt_end - kt_start;
    // Per-TG K-tile stagger breaks power-of-2 K=4096 GDDR6/L2 channel conflicts
    const uint tg_shift = (kt_count > 1u) ? ((tgid.x * 7u + tgid.y * 13u + tgid.z * 5u) % kt_count) : 0u;

    const uint tx = tid % uint(TX);
    const uint ty = tid / uint(TX);
    const uint m0 = ty * 4u;
    const uint m1 = m0 + uint(BM / 2);
    const uint n0 = tx * 4u;
    const uint n1 = n0 + uint(BN / 2);

    constexpr int BK8 = BK / 8;
    constexpr int BN8 = BN / 8;
    constexpr int A_U4 = BM * BK8;
    constexpr int A_IT = (A_U4 + NTH - 1) / NTH;
    constexpr int B_U4 = BN * BK8;
    constexpr int B_IT = (B_U4 + NTH - 1) / NTH;

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    auto compute_tile = [&]() {
        if constexpr (USE_PF) {
            float4 a0_c = ElemTraits<T>::lds_load4_f32(As + m0);
            float4 a1_c = (TM >= 8) ? ElemTraits<T>::lds_load4_f32(As + m1) : float4(0.0f);
            float4 b0_c = ElemTraits<T>::lds_load4_f32(Bs + n0);
            float4 b1_c = (TN >= 8) ? ElemTraits<T>::lds_load4_f32(Bs + n1) : float4(0.0f);
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                float4 a0_n, a1_n, b0_n, b1_n;
                if (k + 1 < BK) {
                    a0_n = ElemTraits<T>::lds_load4_f32(As + uint(k + 1) * uint(SA) + m0);
                    if constexpr (TM >= 8) a1_n = ElemTraits<T>::lds_load4_f32(As + uint(k + 1) * uint(SA) + m1);
                    b0_n = ElemTraits<T>::lds_load4_f32(Bs + uint(k + 1) * uint(SB) + n0);
                    if constexpr (TN >= 8) b1_n = ElemTraits<T>::lds_load4_f32(Bs + uint(k + 1) * uint(SB) + n1);
                }
                float av[TM];
                av[0]=a0_c.x; av[1]=a0_c.y; av[2]=a0_c.z; av[3]=a0_c.w;
                if constexpr (TM >= 8) { av[4]=a1_c.x; av[5]=a1_c.y; av[6]=a1_c.z; av[7]=a1_c.w; }
                float bv[TN];
                bv[0]=b0_c.x; bv[1]=b0_c.y; bv[2]=b0_c.z; bv[3]=b0_c.w;
                if constexpr (TN >= 8) { bv[4]=b1_c.x; bv[5]=b1_c.y; bv[6]=b1_c.z; bv[7]=b1_c.w; }
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        acc[i][j] = fma(av[i], bv[j], acc[i][j]);
                if (k + 1 < BK) { a0_c = a0_n; a1_c = a1_n; b0_c = b0_n; b1_c = b1_n; }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                float4 a0 = ElemTraits<T>::lds_load4_f32(As + uint(k) * uint(SA) + m0);
                float av[TM];
                av[0]=a0.x; av[1]=a0.y; av[2]=a0.z; av[3]=a0.w;
                if constexpr (TM >= 8) {
                    float4 a1 = ElemTraits<T>::lds_load4_f32(As + uint(k) * uint(SA) + m1);
                    av[4]=a1.x; av[5]=a1.y; av[6]=a1.z; av[7]=a1.w;
                }
                float4 b0 = ElemTraits<T>::lds_load4_f32(Bs + uint(k) * uint(SB) + n0);
                float bv[TN];
                bv[0]=b0.x; bv[1]=b0.y; bv[2]=b0.z; bv[3]=b0.w;
                if constexpr (TN >= 8) {
                    float4 b1 = ElemTraits<T>::lds_load4_f32(Bs + uint(k) * uint(SB) + n1);
                    bv[4]=b1.x; bv[5]=b1.y; bv[6]=b1.z; bv[7]=b1.w;
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        acc[i][j] = fma(av[i], bv[j], acc[i][j]);
            }
        }
    };

    if (kt_count > 0u) {
        if constexpr (!USE_PF) {
            for (uint it = 0u; it < kt_count; ++it) {
                uint kt = it + tg_shift;
                if (kt >= kt_count) kt -= kt_count;
                uint kb = (kt_start + kt) * uint(BK);
                #pragma unroll
                for (int l = 0; l < A_IT; ++l) {
                    uint idx = tid + uint(l) * uint(NTH);
                    if (A_U4 % NTH == 0 || idx < uint(A_U4)) {
                        uint lm = idx / uint(BK8);
                        uint lk8 = (idx % uint(BK8)) * 8u;
                        uint gm = min(m_base + lm, M - 1u);
                        uint4 raw = *(device const uint4*)(A + ulong(gm) * ulong(sa0) + ulong(kb + lk8));
                        store_t_u4_lds(raw, As + lk8 * uint(SA), uint(SA), lm);
                    }
                }
                if constexpr (B_TRANS) {
                    #pragma unroll
                    for (int l = 0; l < B_IT; ++l) {
                        uint idx = tid + uint(l) * uint(NTH);
                        if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                            uint ln = idx / uint(BK8);
                            uint lk8 = (idx % uint(BK8)) * 8u;
                            uint4 raw = *(device const uint4*)(B + ulong(n_base + ln) * ulong(sb_row) + ulong(kb + lk8));
                            store_t_u4_lds(raw, Bs + lk8 * uint(SB), uint(SB), ln);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int l = 0; l < B_IT; ++l) {
                        uint idx = tid + uint(l) * uint(NTH);
                        if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                            uint lk = idx / uint(BN8);
                            uint ln8 = (idx % uint(BN8)) * 8u;
                            *(threadgroup uint4*)(Bs + lk * uint(SB) + ln8) =
                                *(device const uint4*)(B + ulong(kb + lk) * ulong(sb_row) + ulong(n_base + ln8));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                compute_tile();
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            uint4 ar[A_IT], br[B_IT];
            auto pf = [&](uint kb) {
                #pragma unroll
                for (int l = 0; l < A_IT; ++l) {
                    uint idx = tid + uint(l) * uint(NTH);
                    if (A_U4 % NTH == 0 || idx < uint(A_U4)) {
                        uint lm = idx / uint(BK8);
                        uint lk8 = (idx % uint(BK8)) * 8u;
                        uint gm = min(m_base + lm, M - 1u);
                        ar[l] = *(device const uint4*)(A + ulong(gm) * ulong(sa0) + ulong(kb + lk8));
                    }
                }
                if constexpr (B_TRANS) {
                    #pragma unroll
                    for (int l = 0; l < B_IT; ++l) {
                        uint idx = tid + uint(l) * uint(NTH);
                        if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                            uint ln = idx / uint(BK8);
                            uint lk8 = (idx % uint(BK8)) * 8u;
                            br[l] = *(device const uint4*)(B + ulong(n_base + ln) * ulong(sb_row) + ulong(kb + lk8));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int l = 0; l < B_IT; ++l) {
                        uint idx = tid + uint(l) * uint(NTH);
                        if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                            uint lk = idx / uint(BN8);
                            uint ln8 = (idx % uint(BN8)) * 8u;
                            br[l] = *(device const uint4*)(B + ulong(kb + lk) * ulong(sb_row) + ulong(n_base + ln8));
                        }
                    }
                }
            };
            auto commit = [&]() {
                #pragma unroll
                for (int l = 0; l < A_IT; ++l) {
                    uint idx = tid + uint(l) * uint(NTH);
                    if (A_U4 % NTH == 0 || idx < uint(A_U4)) {
                        uint lm = idx / uint(BK8);
                        uint lk8 = (idx % uint(BK8)) * 8u;
                        store_t_u4_lds(ar[l], As + lk8 * uint(SA), uint(SA), lm);
                    }
                }
                if constexpr (B_TRANS) {
                    #pragma unroll
                    for (int l = 0; l < B_IT; ++l) {
                        uint idx = tid + uint(l) * uint(NTH);
                        if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                            uint ln = idx / uint(BK8);
                            uint lk8 = (idx % uint(BK8)) * 8u;
                            store_t_u4_lds(br[l], Bs + lk8 * uint(SB), uint(SB), ln);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int l = 0; l < B_IT; ++l) {
                        uint idx = tid + uint(l) * uint(NTH);
                        if (B_U4 % NTH == 0 || idx < uint(B_U4)) {
                            uint lk = idx / uint(BN8);
                            uint ln8 = (idx % uint(BN8)) * 8u;
                            *(threadgroup uint4*)(Bs + lk * uint(SB) + ln8) = br[l];
                        }
                    }
                }
            };
            pf((kt_start + tg_shift) * uint(BK));
            commit();
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint it = 1u; it < kt_count; ++it) {
                uint kt = it + tg_shift;
                if (kt >= kt_count) kt -= kt_count;
                pf((kt_start + kt) * uint(BK));
                compute_tile();
                threadgroup_barrier(mem_flags::mem_threadgroup);
                commit();
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            compute_tile();
        }
    }

    const ulong slice_off = ulong(tgid.z) * ulong(M) * ulong(N);
    auto write4 = [&](uint gm, int ii) {
        if (gm >= M) return;
        ulong row_off = slice_off + ulong(gm) * ulong(N);
        *(device float4*)(Scratch + row_off + ulong(n_base + n0)) =
            float4(acc[ii][0], acc[ii][1], acc[ii][2], acc[ii][3]);
        if constexpr (TN >= 8) {
            *(device float4*)(Scratch + row_off + ulong(n_base + n1)) =
                float4(acc[ii][4], acc[ii][5], acc[ii][6], acc[ii][7]);
        }
    };
    #pragma unroll
    for (int i = 0; i < 4; ++i) write4(m_base + m0 + uint(i), i);
    if constexpr (TM >= 8) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) write4(m_base + m1 + uint(i), i + 4);
    }
}

#define DEFINE_GEMM_SK(SUFFIX, TYPE, BM, BN, BK, TM, TN, BT, PF) \
kernel void gemm_sk_##SUFFIX( \
    device const TYPE* A [[buffer(0)]], \
    device const TYPE* B [[buffer(1)]], \
    device float* Scratch [[buffer(2)]], \
    constant GemmArgs& args [[buffer(3)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup ushort As[(BK) * ((BM) + 8)]; \
    threadgroup ushort Bs[(BK) * ((BN) + 8)]; \
    gemm_sk_impl<TYPE, BM, BN, BK, TM, TN, BT, PF>(A, B, Scratch, args, As, Bs, tgid, tid); \
}

DEFINE_GEMM_SK(f16_32_nt,  half,   32, 64, 32, 4, 8, true,  false)
DEFINE_GEMM_SK(f16_32_nn,  half,   32, 64, 32, 4, 8, false, false)
DEFINE_GEMM_SK(bf16_32_nt, ushort, 32, 64, 32, 4, 8, true,  false)
DEFINE_GEMM_SK(bf16_32_nn, ushort, 32, 64, 32, 4, 8, false, false)

DEFINE_GEMM_SK(f16_64_nt,  half,   64, 64, 32, 8, 8, true,  true)
DEFINE_GEMM_SK(f16_64_nn,  half,   64, 64, 32, 8, 8, false, true)
DEFINE_GEMM_SK(bf16_64_nt, ushort, 64, 64, 32, 8, 8, true,  true)
DEFINE_GEMM_SK(bf16_64_nn, ushort, 64, 64, 32, 8, 8, false, true)

// ----------------------------------------------------------------------------
// Split-K Pass 2: fp32 reduction + alpha/beta/bias in fp32, ONE final rounding
// Precondition: N % 4 == 0 (guaranteed since Split-K requires N % 64 == 0).
// ----------------------------------------------------------------------------
template <typename T>
inline void splitk_reduce_impl(
    device const float4* Scratch,
    device const T* Cin,
    device const T* bias,
    device T* C_out,
    constant GemmArgs& args,
    constant float2& ab,
    uint gid)
{
    const ulong total4 = (ulong(args.M) * ulong(args.N)) >> 2;
    if (ulong(gid) >= total4) return;

    const uint sk = uint(args.sk_splits);
    float4 sum = float4(0.0f);
    for (uint s = 0u; s < sk; ++s) {
        sum += Scratch[ulong(s) * total4 + ulong(gid)];
    }

    const bool has_bias = (args.flags & 1L) != 0;
    const bool has_beta = (args.flags & 2L) != 0;
    float4 val = ab.x * sum;

    if (has_beta || has_bias) {
        const ulong n4_per_row = ulong(args.N) >> 2;
        const long gm = long(ulong(gid) / n4_per_row);
        const long gn0 = long((ulong(gid) % n4_per_row) << 2);
        if (has_beta) {
            const float beta = ab.y;
            const long base_c = gm * args.sc0 + gn0 * args.sc1;
            const long sc1 = args.sc1;
            val.x += beta * ElemTraits<T>::load_f32(Cin, base_c + 0L * sc1);
            val.y += beta * ElemTraits<T>::load_f32(Cin, base_c + 1L * sc1);
            val.z += beta * ElemTraits<T>::load_f32(Cin, base_c + 2L * sc1);
            val.w += beta * ElemTraits<T>::load_f32(Cin, base_c + 3L * sc1);
        }
        if (has_bias) {
            const long sbias = args.sbias;
            val.x += ElemTraits<T>::load_f32(bias, (gn0 + 0L) * sbias);
            val.y += ElemTraits<T>::load_f32(bias, (gn0 + 1L) * sbias);
            val.z += ElemTraits<T>::load_f32(bias, (gn0 + 2L) * sbias);
            val.w += ElemTraits<T>::load_f32(bias, (gn0 + 3L) * sbias);
        }
    }
    ElemTraits<T>::store4_f32(C_out, ulong(gid) * 4ul, val.x, val.y, val.z, val.w);
}

kernel void splitk_reduce_f16(
    device const float4* Scratch [[buffer(0)]],
    device const half* Cin [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device half* C [[buffer(3)]],
    constant GemmArgs& args [[buffer(4)]],
    constant float2& ab [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    splitk_reduce_impl<half>(Scratch, Cin, bias, C, args, ab, gid);
}

kernel void splitk_reduce_bf16(
    device const float4* Scratch [[buffer(0)]],
    device const ushort* Cin [[buffer(1)]],
    device const ushort* bias [[buffer(2)]],
    device ushort* C [[buffer(3)]],
    constant GemmArgs& args [[buffer(4)]],
    constant float2& ab [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    splitk_reduce_impl<ushort>(Scratch, Cin, bias, C, args, ab, gid);
}
