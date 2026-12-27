#pragma once
// Auto-generated embedded Metal 4 shader source from q4_dense_kernels.metal
static const char kQ4DenseMetalSource[] = R"Q4DENSE(
// Standalone Self-Contained Metal 4 Dense + Attention + GDN + ShExp + mHC + PLE + LM Head Kernels for Qwen4-35B-A3B
// V6 Apple-GPU Hardware simdgroup MMA + Function-Constant Unroll + half8x8 IQ4_XS/F16 + GPU PLE Edition:
//   - Compile-time [[function_constant]] FC_NSG & FC_K -> full K-loop unrolling & zero-branch scale decode!
//   - Dedicated software-pipelined simdgroup_half8x8 x simdgroup_float8x8 MMA for Q5_K, Q4_K, IQ4_XS, Q8_0, F16!
//   - Universal simdgroup_float8x8 MMA for Q6_K, BF16!
//   - Zero-staging direct simdgroup_half8x8 MMA for mHC down (260x8192) & up+mix (8192x256)!
//   - GPU-resident PLE blk.1 (norm+gate+dilated conv1d+rollback) -> ZERO Layer-0 blocking wait!
//   - Dedicated 2-row/SG yl/yh-reuse T=1 mul_mv_q5_K & mul_mv_q4_K (NO select()!)
// Quant block formats & MMA patterns adapted from ggml, MIT License.
#include <metal_stdlib>
#ifdef Q4_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

#define QK_K 256
#define K_SCALE_SIZE 12

constant short FC_NSG [[function_constant(0)]];
constant int   FC_K   [[function_constant(1)]];

// ---------------- Quant Block Structs ----------------

typedef struct {
    half    d;
    half    m;
    uint8_t qs[16]; // interleaved pairs: lo=elem 2i, hi=elem 2i+1
} block_q4_1;

typedef struct {
    half   d;
    int8_t qs[32];
} block_q8_0;

typedef struct {
    half    d;
    half    dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
} block_q4_K;

typedef struct {
    half    d;
    half    dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
} block_q5_K;

typedef struct {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t  scales[QK_K / 16];
    half    d;
} block_q6_K;

typedef struct {
    half     d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
} block_iq4_xs;

constant float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f,
     -49.f,  -35.f, -22.f, -10.f,
       1.f,   13.f,  25.f,  38.f,
      53.f,   69.f,  89.f, 113.f
};

constant half kvalues_iq4nl_h[16] = {
    -127.h, -104.h, -83.h, -65.h,
     -49.h,  -35.h, -22.h, -10.h,
       1.h,   13.h,  25.h,  38.h,
      53.h,   69.h,  89.h, 113.h
};

static inline float4 bf16_to_f32_4(ushort4 b) {
    return as_type<float4>(uint4(b) << 16);
}

static inline float reduce16(float v) {
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

// ============================================================================
// 1. Apple GPU Hardware simdgroup MMA Kernels (Function-Constant Specialized!)
// ============================================================================

struct DenseMMArgs {
    uint64_t w_off;
    uint32_t K;
    uint32_t N;
    uint32_t T;
    float    alpha;
    uint32_t nsg;
    uint32_t row_bytes;
};

constexpr constant static ushort mma_f16_1024_bits = 0x6400;
constexpr constant static half   mma_f16_1024      = 1024.0h;

static inline half2 mma_1024_plus(ushort2 q) {
    return as_type<half2>(q | mma_f16_1024_bits);
}

static inline short mma_lane_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
static inline short mma_lane_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }

#ifdef Q4_MMA_HALF_B
using mma_b_t = simdgroup_half8x8;
using mma_b_elem = half;
#else
using mma_b_t = simdgroup_float8x8;
using mma_b_elem = float;
#endif

static inline float2 mma_k4_scale_min(thread const uint *w, short j) {
    if (j < 4) {
        return float2((w[0] >> (8 * j)) & 63u, (w[1] >> (8 * j)) & 63u);
    }
    const short k = 8 * (j - 4);
    return float2(((w[2] >> k) & 0xFu) | (((w[0] >> (k + 6)) & 3u) << 4),
                  ((w[2] >> (k + 4)) & 0xFu) | (((w[1] >> (k + 6)) & 3u) << 4));
}

template <short NT, short RT>
static inline void q4_mma_store(
        thread float (&acc)[RT][NT][2],
        constant DenseMMArgs &a,
        device float *Y,
        threadgroup float *red,
        int i01, int i11, ushort tiisg, ushort sgitg) {
    const short NSG = FC_NSG;
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            red[((sgitg * RT + rt) * NT + t) * 64 + 2 * tiisg + 0] = acc[rt][t][0];
            red[((sgitg * RT + rt) * NT + t) * 64 + 2 * tiisg + 1] = acc[rt][t][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg * 32 + tiisg; idx < RT * NT * 64; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg * (RT * NT * 64) + idx];
        }
        const short rt = idx / (NT * 64);
        const short t  = (idx / 64) % NT;
        const short l  = (idx % 64) / 2;
        const short e  = idx % 2;

        const int r0 = i01 + 8 * t  + mma_lane_fm(l);
        const int r1 = i11 + 8 * rt + mma_lane_fn(l) + e;
        if (r0 < (int)a.N && r1 < (int)a.T) {
            Y[(size_t)r1 * a.N + r0] = sum * a.alpha;
        }
    }
}

// 1a. Dedicated software-pipelined Q5_K simdgroup_half8x8 x simdgroup_float8x8 MMA
struct mma_q5_K_a {
    uint2 q;
    uint2 h;
    uint  sc[3];
    uint  dm;
};

static inline void mma_q5_K_frags(uint q, uint hs, thread half2 *lo, thread half2 *hi) {
    const ushort2 qw = as_type<ushort2>(q);
    const ushort2 hw = as_type<ushort2>(hs);
    lo[0] = mma_1024_plus((qw        & 0x000Fu) | ((hw << 4) & 0x0010u)) - mma_f16_1024;
    lo[1] = mma_1024_plus(((qw >> 8) & 0x000Fu) | ((hw >> 4) & 0x0010u)) - mma_f16_1024;
    hi[0] = mma_1024_plus((qw        & 0x00F0u) | ((hw << 7) & 0x0100u)) - mma_f16_1024;
    hi[1] = mma_1024_plus(((qw >> 8) & 0x00F0u) | ((hw >> 1) & 0x0100u)) - mma_f16_1024;
}

template <short NT>
static inline void load_mma_q5_K_a(device const block_q5_K * const x[NT], int ip, short fn, thread mma_q5_K_a *out) {
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        device const block_q5_K *xb = x[t] + (ip >> 2);
        device const uint *sp = (device const uint *)xb->scales;
        out[t].q     = *((device const uint2 *)(xb->qs + 32 * (ip & 3)) + (fn >> 1));
        out[t].h     = *((device const uint2 *)xb->qh + (fn >> 1));
        out[t].sc[0] = sp[0];
        out[t].sc[1] = sp[1];
        out[t].sc[2] = sp[2];
        out[t].dm    = *((device const uint *)xb);
    }
}

template <short RT>
static inline void load_mma_k64_b(device const float2 * const y[RT][2], int ip, thread float2 (*xs)[2][2][2]) {
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            #pragma unroll
            for (short h = 0; h < 2; ++h) {
                xs[rt][e][h][0] = y[rt][e][ip * 32 + h * 16 + 0];
                xs[rt][e][h][1] = y[rt][e][ip * 32 + h * 16 + 2];
            }
        }
    }
}

template <short NT, short RT>
kernel void q4_mma_q5_K(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_NSG;
    constexpr float hi_scale = 1.0f / 16.0f;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int i11 = (int)tgpig.y * (8 * RT);
    const int nb  = FC_K >> 8;

    device const block_q5_K *W0 = (device const block_q5_K *)(w_base + a.w_off);
    device const block_q5_K *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = W0 + (size_t)r * nb;
    }

    device const float2 *y[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int r = min(i11 + 8 * rt + (int)fn + e, (int)a.T - 1);
            y[rt][e] = (device const float2 *)(X + (size_t)r * FC_K + 8 * (fm >> 1) + 2 * (fm & 1));
        }
    }

    float acc[RT][NT][2] = {};
    const int np = FC_K >> 6;

    mma_q5_K_a an[NT];
    float2 xn[RT][2][2][2];
    const int ip0 = min((int)sgitg, np - 1);
    load_mma_q5_K_a<NT>(x, ip0, fn, an);
    load_mma_k64_b<RT>(y, ip0, xn);

    for (int ip = (int)sgitg; ip < np; ip += NSG) {
        const short p = (short)(ip & 3);
        mma_q5_K_a ac[NT];
        float2 xs[RT][2][2][2];
        #pragma unroll
        for (short t = 0; t < NT; ++t) ac[t] = an[t];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt)
            for (short e = 0; e < 2; ++e)
                for (short h = 0; h < 2; ++h) {
                    xs[rt][e][h][0] = xn[rt][e][h][0];
                    xs[rt][e][h][1] = xn[rt][e][h][1];
                }

        const int ipn = min(ip + NSG, np - 1);
        load_mma_q5_K_a<NT>(x, ipn, fn, an);
        load_mma_k64_b<RT>(y, ipn, xn);

        float c[RT][2][2];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                #pragma unroll
                for (short h = 0; h < 2; ++h) {
                    float u = xs[rt][e][h][0].x + xs[rt][e][h][0].y + xs[rt][e][h][1].x + xs[rt][e][h][1].y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e][h] = u;
                }
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = mma_k4_scale_min(ac[t].sc, 2 * p + 0);
            const float2 sm1 = mma_k4_scale_min(ac[t].sc, 2 * p + 1);

            half2 fa[2][2][2];
            mma_q5_K_frags(ac[t].q.x, ac[t].h.x >> (2 * p), fa[0][0], fa[1][0]);
            mma_q5_K_frags(ac[t].q.y, ac[t].h.y >> (2 * p), fa[0][1], fa[1][1]);

            #pragma unroll
            for (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp[RT];
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);

                #pragma unroll
                for (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = fa[hh][s >> 1][s & 1].x;
                    ma.thread_elements()[1] = fa[hh][s >> 1][s & 1].y;
                    #pragma unroll
                    for (short rt = 0; rt < RT; ++rt) {
                        mma_b_t mb;
                        mb.thread_elements()[0] = mma_b_elem((s & 1) == 0 ? xs[rt][0][hh][s >> 1].x : xs[rt][0][hh][s >> 1].y);
                        mb.thread_elements()[1] = mma_b_elem((s & 1) == 0 ? xs[rt][1][hh][s >> 1].x : xs[rt][1][hh][s >> 1].y);
                        simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                    }
                }

                const float2 smh = (hh == 0) ? sm0 : sm1;
                const float  dsc = dm.x * smh.x * ((hh == 0) ? 1.0f : hi_scale);
                const float  dmn = dm.y * smh.y;
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                }
            }
        }
    }

    q4_mma_store<NT, RT>(acc, a, Y, shmem, i01, i11, tiisg, sgitg);
}

// 1b. Dedicated software-pipelined Q4_K simdgroup_half8x8 x simdgroup_float8x8 MMA
struct mma_q4_K_a {
    uint2 q;
    uint  sc[3];
    uint  dm;
};

static inline void mma_q4_K_frags(uint q, thread half2 *lo, thread half2 *hi) {
    const ushort2 qw = as_type<ushort2>(q);
    lo[0] = mma_1024_plus(qw        & 0x000Fu) - mma_f16_1024;
    lo[1] = mma_1024_plus((qw >> 8) & 0x000Fu) - mma_f16_1024;
    hi[0] = mma_1024_plus(qw        & 0x00F0u) - mma_f16_1024;
    hi[1] = mma_1024_plus((qw >> 8) & 0x00F0u) - mma_f16_1024;
}

template <short NT>
static inline void load_mma_q4_K_a(device const block_q4_K * const x[NT], int ip, short fn, thread mma_q4_K_a *out) {
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        device const block_q4_K *xb = x[t] + (ip >> 2);
        device const uint *sp = (device const uint *)xb->scales;
        out[t].q     = *((device const uint2 *)(xb->qs + 32 * (ip & 3)) + (fn >> 1));
        out[t].sc[0] = sp[0];
        out[t].sc[1] = sp[1];
        out[t].sc[2] = sp[2];
        out[t].dm    = *((device const uint *)xb);
    }
}

template <short NT, short RT>
kernel void q4_mma_q4_K(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_NSG;
    constexpr float hi_scale = 1.0f / 16.0f;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int i11 = (int)tgpig.y * (8 * RT);
    const int nb  = FC_K >> 8;

    device const block_q4_K *W0 = (device const block_q4_K *)(w_base + a.w_off);
    device const block_q4_K *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = W0 + (size_t)r * nb;
    }

    device const float2 *y[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int r = min(i11 + 8 * rt + (int)fn + e, (int)a.T - 1);
            y[rt][e] = (device const float2 *)(X + (size_t)r * FC_K + 8 * (fm >> 1) + 2 * (fm & 1));
        }
    }

    float acc[RT][NT][2] = {};
    const int np = FC_K >> 6;

    mma_q4_K_a an[NT];
    float2 xn[RT][2][2][2];
    const int ip0 = min((int)sgitg, np - 1);
    load_mma_q4_K_a<NT>(x, ip0, fn, an);
    load_mma_k64_b<RT>(y, ip0, xn);

    for (int ip = (int)sgitg; ip < np; ip += NSG) {
        const short p = (short)(ip & 3);
        mma_q4_K_a ac[NT];
        float2 xs[RT][2][2][2];
        #pragma unroll
        for (short t = 0; t < NT; ++t) ac[t] = an[t];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt)
            for (short e = 0; e < 2; ++e)
                for (short h = 0; h < 2; ++h) {
                    xs[rt][e][h][0] = xn[rt][e][h][0];
                    xs[rt][e][h][1] = xn[rt][e][h][1];
                }

        const int ipn = min(ip + NSG, np - 1);
        load_mma_q4_K_a<NT>(x, ipn, fn, an);
        load_mma_k64_b<RT>(y, ipn, xn);

        float c[RT][2][2];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                #pragma unroll
                for (short h = 0; h < 2; ++h) {
                    float u = xs[rt][e][h][0].x + xs[rt][e][h][0].y + xs[rt][e][h][1].x + xs[rt][e][h][1].y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e][h] = u;
                }
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = mma_k4_scale_min(ac[t].sc, 2 * p + 0);
            const float2 sm1 = mma_k4_scale_min(ac[t].sc, 2 * p + 1);

            half2 fa[2][2][2];
            mma_q4_K_frags(ac[t].q.x, fa[0][0], fa[1][0]);
            mma_q4_K_frags(ac[t].q.y, fa[0][1], fa[1][1]);

            #pragma unroll
            for (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp[RT];
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);

                #pragma unroll
                for (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = fa[hh][s >> 1][s & 1].x;
                    ma.thread_elements()[1] = fa[hh][s >> 1][s & 1].y;
                    #pragma unroll
                    for (short rt = 0; rt < RT; ++rt) {
                        mma_b_t mb;
                        mb.thread_elements()[0] = mma_b_elem((s & 1) == 0 ? xs[rt][0][hh][s >> 1].x : xs[rt][0][hh][s >> 1].y);
                        mb.thread_elements()[1] = mma_b_elem((s & 1) == 0 ? xs[rt][1][hh][s >> 1].x : xs[rt][1][hh][s >> 1].y);
                        simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                    }
                }

                const float2 smh = (hh == 0) ? sm0 : sm1;
                const float  dsc = dm.x * smh.x * ((hh == 0) ? 1.0f : hi_scale);
                const float  dmn = dm.y * smh.y;
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                }
            }
        }
    }

    q4_mma_store<NT, RT>(acc, a, Y, shmem, i01, i11, tiisg, sgitg);
}

// 1c. Dedicated software-pipelined IQ4_XS simdgroup_half8x8 x simdgroup_float8x8 MMA!
//     (36x huge attention matrices: 43% of all trunk attention bytes -> 2x faster half8x8 HW MMA!)
//     Exact q4_0 nibble layout per 32-weight sub-block: low nibble = 0..15, high nibble = 16..31!
template <short NT>
static inline void load_mma_iq4_xs_a(device const block_iq4_xs * const x[NT], int ib, short fn, thread ushort2 *q, thread float *dl) {
    const int blk = ib >> 3;
    const short ib32 = (short)(ib & 7);
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        device const block_iq4_xs *xb = x[t] + blk;
        device const ushort *qs = (device const ushort *)(xb->qs + 16 * ib32) + fn;
        q[t] = ushort2(qs[0], qs[1]);
        const int ls = ((xb->scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xf) | (((xb->scales_h >> (2 * ib32)) & 3) << 4);
        dl[t] = float(xb->d) * float(ls - 32);
    }
}

template <short NT, short RT>
kernel void q4_mma_iq4_xs(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_NSG;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int i11 = (int)tgpig.y * (8 * RT);
    const int nb256 = FC_K >> 8;
    const int nb32  = FC_K >> 5;

    device const block_iq4_xs *W0 = (device const block_iq4_xs *)(w_base + a.w_off);
    device const block_iq4_xs *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = W0 + (size_t)r * nb256;
    }

    // b_off(fm) = 2 * fm: b0 = X[2*fm, 2*fm+1] (low nibbles 0..15), b1 = X[16+2*fm, 16+2*fm+1] (high nibbles 16..31)
    device const float2 *y[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int r = min(i11 + 8 * rt + (int)fn + e, (int)a.T - 1);
            y[rt][e] = (device const float2 *)(X + (size_t)r * FC_K + 2 * fm);
        }
    }

    float acc[RT][NT][2] = {};
    ushort2 q[NT];
    float   dl[NT];
    float2  b0[RT][2], b1[RT][2];

    const int ib0 = min((int)sgitg, nb32 - 1);
    load_mma_iq4_xs_a<NT>(x, ib0, fn, q, dl);
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0[rt][e] = y[rt][e][ib0 * 16 + 0];
            b1[rt][e] = y[rt][e][ib0 * 16 + 8];
        }
    }

    for (int ib = (int)sgitg; ib < nb32; ib += NSG) {
        ushort2 qc[NT];
        float   dc[NT];
        float2  b0c[RT][2], b1c[RT][2];
        #pragma unroll
        for (short t = 0; t < NT; ++t) { qc[t] = q[t]; dc[t] = dl[t]; }
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt)
            for (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = b1[rt][e];
            }

        const int ibn = min(ib + NSG, nb32 - 1);
        load_mma_iq4_xs_a<NT>(x, ibn, fn, q, dl);
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0[rt][e] = y[rt][e][ibn * 16 + 0];
                b1[rt][e] = y[rt][e][ibn * 16 + 8];
            }
        }

        simdgroup_float8x8 mp[RT][NT];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt)
            for (short t = 0; t < NT; ++t)
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            mma_b_t mb[RT];
            #pragma unroll
            for (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = (s & 1) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = (s & 1) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = mma_b_elem((s >= 2) ? v0.y : v0.x);
                mb[rt].thread_elements()[1] = mma_b_elem((s >= 2) ? v1.y : v1.x);
            }
            const ushort sh = ushort(s * 4);
            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                const ushort2 qq = (qc[t] >> sh) & 0x000Fu;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x];
                ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y];
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t)
            for (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(dc[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(dc[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
    }

    q4_mma_store<NT, RT>(acc, a, Y, shmem, i01, i11, tiisg, sgitg);
}

// 1d. Dedicated software-pipelined Q8_0 simdgroup_half8x8 x simdgroup_float8x8 MMA
template <short NT, short RT>
kernel void q4_mma_q8_0(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_NSG;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int i11 = (int)tgpig.y * (8 * RT);
    const int nb  = FC_K >> 5;
    const short a_off = 1 + 2 * fn;
    constexpr short us_blk = 17;
    constexpr half q_bias = mma_f16_1024 + 128.0h;

    device const uint8_t *W0 = w_base + a.w_off;
    device const ushort *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = (device const ushort *)(W0 + (size_t)r * a.row_bytes) + a_off;
    }

    device const float2 *y[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int r = min(i11 + 8 * rt + (int)fn + e, (int)a.T - 1);
            y[rt][e] = (device const float2 *)(X + (size_t)r * FC_K + 8 * (fm >> 1) + 2 * (fm & 1));
        }
    }

    float acc[RT][NT][2] = {};
    ushort4 q[NT];
    float   d[NT];
    float2  b0[RT][2], b1[RT][2];

    const int ib0 = min((int)sgitg, nb - 1);
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        device const ushort *qs = x[t] + ib0 * us_blk;
        q[t] = ushort4(qs[0], qs[1], qs[2], qs[3]);
        d[t] = float(as_type<half>(*(qs - a_off)));
    }
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0[rt][e] = y[rt][e][ib0 * 16 + 0];
            b1[rt][e] = y[rt][e][ib0 * 16 + 2];
        }
    }

    for (int ib = (int)sgitg; ib < nb; ib += NSG) {
        ushort4 qc[NT];
        float   dc[NT];
        float2  b0c[RT][2], b1c[RT][2];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            qc[t] = q[t] ^ ushort4(0x8080u);
            dc[t] = d[t];
        }
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = b1[rt][e];
            }
        }

        const int ibn = min(ib + NSG, nb - 1);
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const ushort *qs = x[t] + ibn * us_blk;
            q[t] = ushort4(qs[0], qs[1], qs[2], qs[3]);
            d[t] = float(as_type<half>(*(qs - a_off)));
        }
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0[rt][e] = y[rt][e][ibn * 16 + 0];
                b1[rt][e] = y[rt][e][ibn * 16 + 2];
            }
        }

        simdgroup_float8x8 mp[RT][NT];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt)
            for (short t = 0; t < NT; ++t)
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            mma_b_t mb[RT];
            #pragma unroll
            for (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = (s >= 2) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = (s >= 2) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                mb[rt].thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
            }
            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                const ushort2 w  = (s < 2) ? qc[t].xy : qc[t].zw;
                const ushort2 qq = (s & 1) ? (w >> 8) : w;
                const half2 h = mma_1024_plus(qq & 0x00FFu) - q_bias;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t)
            for (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(dc[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(dc[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
    }

    q4_mma_store<NT, RT>(acc, a, Y, shmem, i01, i11, tiisg, sgitg);
}

// 1e. Dedicated F16 simdgroup_half8x8 x simdgroup_float8x8 MMA (for mtp_eh_proj & ple_kv!)
template <short NT, short RT>
kernel void q4_mma_f16(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_NSG;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int i11 = (int)tgpig.y * (8 * RT);
    const int nb  = FC_K >> 5; // 32 halves per step

    device const half *W0 = (device const half *)(w_base + a.w_off);
    device const half2 *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = (device const half2 *)(W0 + (size_t)r * FC_K + 4 * fn);
    }

    device const float2 *y[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int r = min(i11 + 8 * rt + (int)fn + e, (int)a.T - 1);
            y[rt][e] = (device const float2 *)(X + (size_t)r * FC_K + 8 * (fm >> 1) + 2 * (fm & 1));
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt)
        for (short t = 0; t < NT; ++t)
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    // Software-pipelined F16 MMA (hides DRAM latency on 16 MiB eh_proj!)
    const int ib0 = min((int)sgitg, nb - 1);
    float2 b0[RT][2], b1[RT][2];
    half2  h0[NT], h1[NT], h2[NT], h3[NT];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0[rt][e] = y[rt][e][ib0 * 16 + 0];
            b1[rt][e] = y[rt][e][ib0 * 16 + 2];
        }
    }
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        device const half2 *hp = x[t] + ib0 * 16;
        h0[t] = hp[0]; h1[t] = hp[1]; h2[t] = hp[2]; h3[t] = hp[3];
    }

    for (int ib = (int)sgitg; ib < nb; ib += NSG) {
        float2 b0c[RT][2], b1c[RT][2];
        half2  h0c[NT], h1c[NT], h2c[NT], h3c[NT];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt)
            for (short e = 0; e < 2; ++e) { b0c[rt][e] = b0[rt][e]; b1c[rt][e] = b1[rt][e]; }
        #pragma unroll
        for (short t = 0; t < NT; ++t) { h0c[t] = h0[t]; h1c[t] = h1[t]; h2c[t] = h2[t]; h3c[t] = h3[t]; }

        const int ibn = min(ib + NSG, nb - 1);
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0[rt][e] = y[rt][e][ibn * 16 + 0];
                b1[rt][e] = y[rt][e][ibn * 16 + 2];
            }
        }
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const half2 *hp = x[t] + ibn * 16;
            h0[t] = hp[0]; h1[t] = hp[1]; h2[t] = hp[2]; h3[t] = hp[3];
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            half2 fr[4] = {
                half2(h0c[t].x, h1c[t].x),
                half2(h0c[t].y, h1c[t].y),
                half2(h2c[t].x, h3c[t].x),
                half2(h2c[t].y, h3c[t].y)
            };
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = fr[s].x;
                ma.thread_elements()[1] = fr[s].y;
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = (s >= 2) ? b1c[rt][0] : b0c[rt][0];
                    const float2 v1 = (s >= 2) ? b1c[rt][1] : b0c[rt][1];
                    mma_b_t mb;
                    mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                    mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb, mc[rt][t]);
                }
            }
        }
    }

    float acc[RT][NT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt)
        for (short t = 0; t < NT; ++t) {
            acc[rt][t][0] = mc[rt][t].thread_elements()[0];
            acc[rt][t][1] = mc[rt][t].thread_elements()[1];
        }

    q4_mma_store<NT, RT>(acc, a, Y, shmem, i01, i11, tiisg, sgitg);
}

// 1f. Universal simdgroup_float8x8 MMA for Q6_K, BF16
static inline void deq_iq4_xs_f4x4(device const block_iq4_xs *xb, short il, thread float4x4 &reg) {
    const int ib32 = il >> 1;
    const short sub = il & 1;
    device const uint32_t *q4 = (device const uint32_t *)xb->qs + 4 * ib32;
    const int ls = ((xb->scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xf) | (((xb->scales_h >> (2 * ib32)) & 3) << 4);
    const float d = float(xb->d) * float(ls - 32);
    const uint shift = sub ? 4u : 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t v = (q4[i] >> shift) & 0x0f0f0f0fu;
        reg[i] = float4(kvalues_iq4nl_f[v & 0xfu],
                        kvalues_iq4nl_f[(v >> 8) & 0xfu],
                        kvalues_iq4nl_f[(v >> 16) & 0xfu],
                        kvalues_iq4nl_f[(v >> 24) & 0xfu]) * d;
    }
}

static inline void deq_q6_K_f4x4(device const block_q6_K *xb, short il, thread float4x4 &reg) {
    const float d_all = float(xb->d);
    device const uchar *ql = xb->ql + 64 * (il >> 3) + 32 * ((il >> 1) & 1) + 16 * (il & 1);
    device const uchar *qh = xb->qh + 32 * (il >> 3) + 16 * (il & 1);
    const float dl = d_all * float(xb->scales[(il & 1) + 2 * (il >> 1)]);
    const short qsub = (il >> 1) & 3;
    const uchar ql_shift = (qsub >= 2) ? 4 : 0;
    const uchar qh_shift = uchar(2 * qsub);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uchar4 lo = (uchar4(ql[4*i+0], ql[4*i+1], ql[4*i+2], ql[4*i+3]) >> ql_shift) & uchar4(0x0Fu);
        uchar4 hi = ((uchar4(qh[4*i+0], qh[4*i+1], qh[4*i+2], qh[4*i+3]) >> qh_shift) & uchar4(0x03u)) << 4;
        reg[i] = float4(short4(lo | hi) - short4(32)) * dl;
    }
}

struct block_bf16_16 { ushort4 v[4]; };

static inline void deq_bf16_f4x4(device const block_bf16_16 *xb, short il, thread float4x4 &reg) {
    (void)il;
    reg[0] = bf16_to_f32_4(xb->v[0]);
    reg[1] = bf16_to_f32_4(xb->v[1]);
    reg[2] = bf16_to_f32_4(xb->v[2]);
    reg[3] = bf16_to_f32_4(xb->v[3]);
}

struct DeqIq4Xs {
    typedef block_iq4_xs block_t;
    enum { NL = 16 };
    static inline void deq(device const block_iq4_xs *xb, short il, thread float4x4 &reg) {
        deq_iq4_xs_f4x4(xb, il, reg);
    }
};

struct DeqQ6K {
    typedef block_q6_K block_t;
    enum { NL = 16 };
    static inline void deq(device const block_q6_K *xb, short il, thread float4x4 &reg) {
        deq_q6_K_f4x4(xb, il, reg);
    }
};

struct DeqBf16 {
    typedef block_bf16_16 block_t;
    enum { NL = 1 };
    static inline void deq(device const block_bf16_16 *xb, short il, thread float4x4 &reg) {
        deq_bf16_f4x4(xb, il, reg);
    }
};

template <short NT, short RT, typename DEQ>
kernel void q4_mma_gen(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using block_q = typename DEQ::block_t;
    constexpr short NL = DEQ::NL;
    const short NSG = FC_NSG;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int i11 = (int)tgpig.y * (8 * RT);

    device const uint8_t *W0 = w_base + a.w_off;
    device const block_q *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = (device const block_q *)(W0 + (size_t)r * a.row_bytes);
    }

    device const float4 *y[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int r = min(i11 + 8 * rt + (int)fn + e, (int)a.T - 1);
            y[rt][e] = (device const float4 *)(X + (size_t)r * FC_K) + 4 * (fm >> 1) + 2 * (fm & 1);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt)
        for (short t = 0; t < NT; ++t)
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const int nch = FC_K >> 6;
    for (int g = (int)sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[RT][8];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = y[rt][0][16 * g + 0];
            const float4 a1 = y[rt][0][16 * g + 1];
            const float4 b0 = y[rt][1][16 * g + 0];
            const float4 b1 = y[rt][1][16 * g + 1];
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }
        const int ci = 4 * g + (fn >> 1);
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            float4x4 w;
            DEQ::deq(x[t] + ci / NL, (short)(ci % NL), w);
            #pragma unroll
            for (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s >> 2      ][s & 3];
                ma.thread_elements()[1] = w[(s >> 2) + 2][s & 3];
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    float acc[RT][NT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt)
        for (short t = 0; t < NT; ++t) {
            acc[rt][t][0] = mc[rt][t].thread_elements()[0];
            acc[rt][t][1] = mc[rt][t].thread_elements()[1];
        }

    q4_mma_store<NT, RT>(acc, a, Y, shmem, i01, i11, tiisg, sgitg);
}

#define INST_MMA_SPEC(NAME, FN) \
template [[host_name(#NAME "_nt1_rt1")]] kernel void FN<1, 1>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name(#NAME "_nt2_rt1")]] kernel void FN<2, 1>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name(#NAME "_nt4_rt1")]] kernel void FN<4, 1>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name(#NAME "_nt1_rt2")]] kernel void FN<1, 2>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name(#NAME "_nt2_rt2")]] kernel void FN<2, 2>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name(#NAME "_nt4_rt2")]] kernel void FN<4, 2>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name(#NAME "_nt1_rt4")]] kernel void FN<1, 4>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name(#NAME "_nt2_rt4")]] kernel void FN<2, 4>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort);

INST_MMA_SPEC(q4_mma_q5_K,   q4_mma_q5_K)
INST_MMA_SPEC(q4_mma_q4_K,   q4_mma_q4_K)
INST_MMA_SPEC(q4_mma_iq4_xs, q4_mma_iq4_xs)
INST_MMA_SPEC(q4_mma_q8_0,   q4_mma_q8_0)
INST_MMA_SPEC(q4_mma_f16,    q4_mma_f16)

#define INST_MMA_GEN(TAG, DEQ) \
template [[host_name("q4_mma_" #TAG "_nt1_rt1")]] kernel void q4_mma_gen<1, 1, DEQ>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name("q4_mma_" #TAG "_nt2_rt1")]] kernel void q4_mma_gen<2, 1, DEQ>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name("q4_mma_" #TAG "_nt4_rt1")]] kernel void q4_mma_gen<4, 1, DEQ>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name("q4_mma_" #TAG "_nt1_rt2")]] kernel void q4_mma_gen<1, 2, DEQ>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name("q4_mma_" #TAG "_nt2_rt2")]] kernel void q4_mma_gen<2, 2, DEQ>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name("q4_mma_" #TAG "_nt4_rt2")]] kernel void q4_mma_gen<4, 2, DEQ>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name("q4_mma_" #TAG "_nt1_rt4")]] kernel void q4_mma_gen<1, 4, DEQ>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort); \
template [[host_name("q4_mma_" #TAG "_nt2_rt4")]] kernel void q4_mma_gen<2, 4, DEQ>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort);

INST_MMA_GEN(q6_K, DeqQ6K)
INST_MMA_GEN(bf16, DeqBf16)

// ============================================================================
// 1f-2. Shared-SRAM 64x32 simdgroup_half8x8 MMA Kernels for Large Prefill (T >= 24)
//       Reads dense weights 4x fewer times than RT=2 (1 read per 32 tokens!),
//       uses only 8 KB threadgroup memory (4 SGs = 128 threads, 0 register spill!).
// ============================================================================

static inline uchar2 mm_scale_min_k4(int j, int k, device const uchar *q) {
    return j < 4 ? uchar2{ uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63) }
                 : uchar2{ uchar((q[j + 4 + k] & 0xF) | ((q[j - 4 + k] & 0xc0) >> 2)),
                           uchar((q[j + 4 + k] >> 4)  | ((q[j - 0 + k] & 0xc0) >> 2)) };
}

struct DeqMmQ5K {
    typedef block_q5_K block_t;
    enum { NL = 16 };
    static inline void deq(device const block_q5_K *xb, short il, thread half4x4 &reg) {
        const short is = (il >> 2) * 2;
        device const uint8_t *q  = xb->qs + 32 * (il >> 2) + 16 * (il & 1);
        device const uint8_t *qh = xb->qh + 16 * (il & 1);
        const uint8_t ul = (uint8_t)(1u << (il >> 1));
        const short sub = il & 3;
        const uchar2 sc = mm_scale_min_k4(is, sub >> 1, xb->scales);
        const float d  = (sub < 2) ? float(xb->d) : (float(xb->d) * (1.0f / 16.0f));
        const float dl = d * float(sc[0]);
        const float ml = float(xb->dmin) * float(sc[1]);
        const uint8_t mask = (sub < 2) ? 0x0Fu : 0xF0u;
        const float qh_val = (sub < 2) ? 16.0f : 256.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 v = float4(
                float(q[4*i+0] & mask) + ((qh[4*i+0] & ul) ? qh_val : 0.0f),
                float(q[4*i+1] & mask) + ((qh[4*i+1] & ul) ? qh_val : 0.0f),
                float(q[4*i+2] & mask) + ((qh[4*i+2] & ul) ? qh_val : 0.0f),
                float(q[4*i+3] & mask) + ((qh[4*i+3] & ul) ? qh_val : 0.0f));
            reg[i] = half4(fma(v, dl, -ml));
        }
    }
};

struct DeqMmQ4K {
    typedef block_q4_K block_t;
    enum { NL = 16 };
    static inline void deq(device const block_q4_K *xb, short il, thread half4x4 &reg) {
        device const uint8_t *q = xb->qs + 32 * (il >> 2) + 16 * (il & 1);
        const short is  = (il >> 2) * 2;
        const short sub = il & 3;
        const uchar2 sc = mm_scale_min_k4(is, sub >> 1, xb->scales);
        const half dl  = half(float(xb->d) * float(sc[0]));
        const half nml = half(-float(xb->dmin) * float(sc[1]));
        const uchar shift = (sub >= 2) ? 4 : 0;
        device const uchar4 *q4 = (device const uchar4 *)q;
        reg[0] = fma(dl, half4((q4[0] >> shift) & uchar4(0x0Fu)), nml);
        reg[1] = fma(dl, half4((q4[1] >> shift) & uchar4(0x0Fu)), nml);
        reg[2] = fma(dl, half4((q4[2] >> shift) & uchar4(0x0Fu)), nml);
        reg[3] = fma(dl, half4((q4[3] >> shift) & uchar4(0x0Fu)), nml);
    }
};

struct DeqMmIq4Xs {
    typedef block_iq4_xs block_t;
    enum { NL = 16 };
    static inline void deq(device const block_iq4_xs *xb, short il, thread half4x4 &reg) {
        const int ib32 = il >> 1;
        const short sub = il & 1;
        device const uint32_t *q4 = (device const uint32_t *)xb->qs + 4 * ib32;
        const int ls = ((xb->scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xf)
                     | (((xb->scales_h >> (2 * ib32)) & 3) << 4);
        const half d = half(float(xb->d) * float(ls - 32));
        const uint shift = sub ? 4u : 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t v = (q4[i] >> shift) & 0x0f0f0f0fu;
            reg[i] = half4(kvalues_iq4nl_h[v & 0xfu],
                           kvalues_iq4nl_h[(v >> 8) & 0xfu],
                           kvalues_iq4nl_h[(v >> 16) & 0xfu],
                           kvalues_iq4nl_h[(v >> 24) & 0xfu]) * d;
        }
    }
};

struct DeqMmQ6K {
    typedef block_q6_K block_t;
    enum { NL = 16 };
    static inline void deq(device const block_q6_K *xb, short il, thread half4x4 &reg) {
        const float d_all = float(xb->d);
        device const uchar *ql = xb->ql + 64 * (il >> 3) + 32 * ((il >> 1) & 1) + 16 * (il & 1);
        device const uchar *qh = xb->qh + 32 * (il >> 3) + 16 * (il & 1);
        const float dl = d_all * float(xb->scales[(il & 1) + 2 * (il >> 1)]);
        const short qsub = (il >> 1) & 3;
        const uchar ql_shift = (qsub >= 2) ? 4 : 0;
        const uchar qh_shift = uchar(2 * qsub);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uchar4 lo = (uchar4(ql[4*i+0], ql[4*i+1], ql[4*i+2], ql[4*i+3]) >> ql_shift) & uchar4(0x0Fu);
            uchar4 hi = ((uchar4(qh[4*i+0], qh[4*i+1], qh[4*i+2], qh[4*i+3]) >> qh_shift) & uchar4(0x03u)) << 4;
            reg[i] = half4(float4(short4(lo | hi) - short4(32)) * dl);
        }
    }
};

struct DeqMmQ80 {
    typedef block_q8_0 block_t;
    enum { NL = 2 };
    static inline void deq(device const block_q8_0 *xb, short il, thread half4x4 &reg) {
        const half d = xb->d;
        device const packed_char4 *q4 = (device const packed_char4 *)(xb->qs + 16 * il);
        reg[0] = half4(char4(q4[0])) * d;
        reg[1] = half4(char4(q4[1])) * d;
        reg[2] = half4(char4(q4[2])) * d;
        reg[3] = half4(char4(q4[3])) * d;
    }
};

struct block_f16_16 { half4 v[4]; };

struct DeqMmBf16 {
    typedef block_bf16_16 block_t;
    enum { NL = 1 };
    static inline void deq(device const block_bf16_16 *xb, short il, thread half4x4 &reg) {
        (void)il;
        reg[0] = half4(bf16_to_f32_4(xb->v[0]));
        reg[1] = half4(bf16_to_f32_4(xb->v[1]));
        reg[2] = half4(bf16_to_f32_4(xb->v[2]));
        reg[3] = half4(bf16_to_f32_4(xb->v[3]));
    }
};

struct DeqMmF16 {
    typedef block_f16_16 block_t;
    enum { NL = 1 };
    static inline void deq(device const block_f16_16 *xb, short il, thread half4x4 &reg) {
        (void)il;
        reg[0] = xb->v[0];
        reg[1] = xb->v[1];
        reg[2] = xb->v[2];
        reg[3] = xb->v[3];
    }
};

template <typename DEQ>
kernel void q4_mm64x32_t(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  char    *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using block_q = typename DEQ::block_t;
    constexpr short NL = DEQ::NL;

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK  = 32;
    constexpr int NL0 = NK / 16; // 2
    constexpr int NL1 = NK / 8;  // 4

    threadgroup half *sa = (threadgroup half *)(shmem);
    threadgroup half *sb = (threadgroup half *)(shmem + NR0 * NK * sizeof(half));

    const int r0 = (int)tgpig.y * NR0;
    const int r1 = (int)tgpig.x * NR1;
    const short nr0 = ((int)a.N - r0 < NR0) ? (short)((int)a.N - r0) : (short)NR0;
    const short nr1 = ((int)a.T - r1 < NR1) ? (short)((int)a.T - r1) : (short)NR1;

    const short lr0 = ((short)(tiitg / NL0) < nr0) ? (short)(tiitg / NL0) : (short)(nr0 - 1);
    const short lr1 = ((short)(tiitg / NL1) < nr1) ? (short)(tiitg / NL1) : (short)(nr1 - 1);

    const short il0 = (short)(tiitg % NL0);
    short il = il0;

    device const block_q *x = (device const block_q *)(w_base + a.w_off + (size_t)(r0 + lr0) * a.row_bytes) + (il0 / NL);

    const short iy = 8 * (short)(tiitg % NL1);
    device const float *y = X + (size_t)(r1 + lr1) * a.K + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const short sx_a_base = 2 * il0;
    const short sy_a      = (short)(tiitg / NL0) / 8;
    const short lx_a      = (short)(tiitg / NL0) % 8;

    const short sx_b = (short)(tiitg % NL1);
    const short sy_b = (short)(tiitg / NL1) / 8;
    const short ly_b = (short)(tiitg / NL1) % 8;
    const short ib_b = 4 * sx_b + sy_b;

    const int K = (int)a.K;
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        half4x4 temp_a;
        DEQ::deq(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (short i = 0; i < 16; i++) {
            const short sx = sx_a_base + (i >> 3);
            const short ly = i & 7;
            const short ib = 8 * sx + sy_a;
            *(sa + 64 * ib + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
        }

        device const float4 *y4 = (device const float4 *)y;
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = half4(y4[0]);
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = half4(y4[1]);

        il = (il + 2 < NL) ? (il + 2) : (il & 1);
        x  = (il < 2) ? (x + (2 + NL - 1) / NL) : x;
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + 4 * 64 * (sgitg & 1);
        threadgroup const half *lsmb = sb + 2 * 64 * (sgitg >> 1);

        #pragma unroll
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    if (a.alpha != 1.0f) {
        #pragma unroll
        for (short i = 0; i < 8; i++) {
            mc[i].thread_elements()[0] *= a.alpha;
            mc[i].thread_elements()[1] *= a.alpha;
        }
    }

    if (r0 + NR0 <= (int)a.N && r1 + NR1 <= (int)a.T) {
        device float *C = Y + (size_t)(r1 + 16 * (sgitg >> 1)) * a.N + (r0 + 32 * (sgitg & 1));
        #pragma unroll
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8 * (i & 3) + (size_t)8 * a.N * (i >> 2), a.N, 0, false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *temp_str = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + 16 * (sgitg >> 1) * NR0;
        #pragma unroll
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8 * (i & 3) + 8 * NR0 * (i >> 2), NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float *base_str = (threadgroup float *)shmem;
        for (int idx = (int)tiitg; idx < (int)nr1 * (int)nr0; idx += 128) {
            int j = idx / nr0;
            int col = idx % nr0;
            Y[(size_t)(r1 + j) * a.N + (r0 + col)] = base_str[j * NR0 + col];
        }
    }
}

#define INST_MM64X32(TAG, DEQ) \
template [[host_name("q4_mm64x32_" #TAG)]] kernel void q4_mm64x32_t<DEQ>( \
    device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup char *, uint2, ushort, ushort);

INST_MM64X32(q5_K,   DeqMmQ5K)
INST_MM64X32(q4_K,   DeqMmQ4K)
INST_MM64X32(iq4_xs, DeqMmIq4Xs)
INST_MM64X32(q6_K,   DeqMmQ6K)
INST_MM64X32(q8_0,   DeqMmQ80)
INST_MM64X32(bf16,   DeqMmBf16)
INST_MM64X32(f16,    DeqMmF16)

// High-throughput Apple9 64x64x32 simdgroup_half8x8 GEMM for M3/M4 prefill:
// - 8 SGs (256 threads), 2x4 SG tiling -> 32(N) x 16(T) per SG (8 float8x8 accs, zero spill)
// - Row-major padded sa[64][40] + sb[64][40] (contiguous half4 stores, ZERO bank conflicts!)
// - N-major grid keeps 512 KiB X-strip & W hot in M3 Ultra's L2/SLC, 2x fewer W dequants vs 64x32!
template <typename DEQ>
kernel void q4_mm64x64_a9_t(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  char    *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using block_q = typename DEQ::block_t;
    constexpr short NL = DEQ::NL;
    constexpr int NR0 = 64;
    constexpr int NR1 = 64;
    constexpr int NK  = 32;
    constexpr int STR = 40; // 32 + 8 half padding -> zero shmem bank conflicts

    threadgroup half *sa = (threadgroup half *)(shmem);
    threadgroup half *sb = sa + NR0 * STR;

    const int r0 = (int)tgpig.x * NR0;
    const int r1 = (int)tgpig.y * NR1;
    const int nr0 = min((int)a.N - r0, NR0);
    const int nr1 = min((int)a.T - r1, NR1);
    if (nr0 <= 0 || nr1 <= 0) return;

    // W loader (threads 0..127 -> 64 rows x 2 half-tiles of 16)
    const int w_row = (int)(tiitg >> 1);
    const short w_hk = (short)(tiitg & 1);
    const int lr0 = min(w_row, nr0 - 1);
    device const block_q *x = (tiitg < 128)
        ? ((device const block_q *)(w_base + a.w_off + (size_t)(r0 + lr0) * a.row_bytes) + (w_hk / NL))
        : nullptr;
    short il = w_hk % NL;

    // X loader (all 256 threads -> 64 toks x 4 chunks of 8 floats)
    const int x_tok = (int)(tiitg >> 2);
    const int x_k8  = (int)(tiitg & 3) * 8;
    const int lr1   = min(x_tok, nr1 - 1);
    device const float *y = X + (size_t)(r1 + lr1) * a.K + x_k8;

    const uint sg_n = sgitg & 1u;  // 0..1 -> 32 cols
    const uint sg_t = sgitg >> 1;  // 0..3 -> 16 rows

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (short i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const int K = (int)a.K;
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        if (tiitg < 128) {
            half4x4 ta;
            DEQ::deq(x, il, ta);
            threadgroup half4 *dst_a = (threadgroup half4 *)(sa + w_row * STR + w_hk * 16);
            dst_a[0] = ta[0];
            dst_a[1] = ta[1];
            dst_a[2] = ta[2];
            dst_a[3] = ta[3];
            if (NL == 1) {
                x += 2;
            } else if (NL == 2) {
                x += 1;
            } else {
                il += 2;
                if (il >= NL) { il -= NL; x += 1; }
            }
        }
        device const float4 *y4 = (device const float4 *)y;
        threadgroup half4 *dst_b = (threadgroup half4 *)(sb + x_tok * STR + x_k8);
        dst_b[0] = half4(y4[0]);
        dst_b[1] = half4(y4[1]);
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (short kk = 0; kk < NK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[2];
            #pragma unroll
            for (short i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], sa + (sg_n * 32 + i * 8) * STR + kk, STR, 0, true);
            }
            #pragma unroll
            for (short j = 0; j < 2; ++j) {
                simdgroup_load(mb[j], sb + (sg_t * 16 + j * 8) * STR + kk, STR, 0, false);
            }
            #pragma unroll
            for (short j = 0; j < 2; ++j) {
                #pragma unroll
                for (short i = 0; i < 4; ++i) {
                    simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.alpha != 1.0f) {
        #pragma unroll
        for (short i = 0; i < 8; ++i) {
            mc[i].thread_elements()[0] *= a.alpha;
            mc[i].thread_elements()[1] *= a.alpha;
        }
    }

    if (nr0 == NR0 && nr1 == NR1) {
        device float *C = Y + (size_t)(r1 + sg_t * 16) * a.N + (r0 + sg_n * 32);
        #pragma unroll
        for (short j = 0; j < 2; ++j) {
            #pragma unroll
            for (short i = 0; i < 4; ++i) {
                simdgroup_store(mc[j * 4 + i], C + (size_t)(j * 8) * a.N + i * 8, a.N, 0, false);
            }
        }
    } else {
        threadgroup float *tmp = (threadgroup float *)shmem;
        #pragma unroll
        for (short j = 0; j < 2; ++j) {
            #pragma unroll
            for (short i = 0; i < 4; ++i) {
                simdgroup_store(mc[j * 4 + i], tmp + (sg_t * 16 + j * 8) * NR0 + (sg_n * 32 + i * 8), NR0, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = (int)tiitg; idx < nr1 * nr0; idx += 256) {
            int j = idx / nr0;
            int col = idx % nr0;
            Y[(size_t)(r1 + j) * a.N + (r0 + col)] = tmp[j * NR0 + col];
        }
    }
}

#define INST_MM64X64_A9(TAG, DEQ) \
template [[host_name("q4_mm64x64_a9_" #TAG)]] kernel void q4_mm64x64_a9_t<DEQ>( \
    device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup char *, uint2, ushort, ushort);

INST_MM64X64_A9(q5_K,   DeqMmQ5K)
INST_MM64X64_A9(q4_K,   DeqMmQ4K)
INST_MM64X64_A9(iq4_xs, DeqMmIq4Xs)
INST_MM64X64_A9(q6_K,   DeqMmQ6K)
INST_MM64X64_A9(q8_0,   DeqMmQ80)
INST_MM64X64_A9(bf16,   DeqMmBf16)
INST_MM64X64_A9(f16,    DeqMmF16)

// (also built for NAX: the M5 Max runs long prefill projections through MPS FP16 GEMM, Q4H_NAX_MPS)
// M3 Ultra (Apple9, no NAX): Dequantize-once dense weights to FP16 + convert activations to FP16
// so large prefill GEMMs (T >= 64) run through Apple9 MPSMatrixMultiplication at ~18.8 TFLOPS
// instead of re-dequantizing weights per 64-token tile (~10.5 TFLOPS).
kernel void q4_f32_to_f16_m3u(
        device const float4 *src [[buffer(0)]],
        device       half4  *dst [[buffer(1)]],
        constant     uint   &n4  [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < n4) dst[gid] = half4(src[gid]);
}

template <typename DEQ>
kernel void q4_deq_w_f16_m3u_t(
        device const uint8_t *w_base [[buffer(0)]],
        device       half4   *dst    [[buffer(1)]],
        constant     DenseMMArgs &a  [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint k16_n = a.K >> 4;
    const uint k16 = gid.x;
    const uint row = gid.y;
    if (k16 >= k16_n || row >= a.N) return;
    using block_q = typename DEQ::block_t;
    constexpr uint NL = (uint)DEQ::NL;
    device const block_q *xb =
        (device const block_q *)(w_base + a.w_off + (size_t)row * a.row_bytes) + (k16 / NL);
    half4x4 ta;
    DEQ::deq(xb, (short)(k16 % NL), ta);
    device half4 *out = dst + ((size_t)row * k16_n + k16) * 4;
    out[0] = ta[0];
    out[1] = ta[1];
    out[2] = ta[2];
    out[3] = ta[3];
}

// Draft step k decides on the GPU whether step k+1 runs: its dispatch sizes are copied from `full` or stay zero.
struct MtpGateArgs { uint k, n, vocab_rows; float need; };
kernel void q4_mtp_gate(device const float *margins [[buffer(0)]], device const int *toks [[buffer(1)]], device const uint *full [[buffer(2)]], device uint *cond [[buffer(3)]],
                        constant MtpGateArgs &a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n && margins[a.k] >= a.need && (uint)toks[a.k] < a.vocab_rows) cond[i] = full[i];
}

// Verifier products for exactly T rows (2..4) without 8x8 matrices, which always compute 8 rows: a SIMD group owns NR output
// rows, every lane decodes 16 weights and takes T dot products (m6_opt/bench_verify_vec.mm).
template <typename DEQ, int T, int NR>
kernel void q4_vrow(device const uint8_t *wb [[buffer(0)]], device const float4 *X [[buffer(1)]], device float *Y [[buffer(2)]], constant DenseMMArgs &a [[buffer(3)]],
                    uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    using B = typename DEQ::block_t; constexpr short NL = DEQ::NL; const int K = a.K, M = a.N, r0 = (int)tg * NR;
    device const uint8_t *w0 = wb + a.w_off + (size_t)r0 * a.row_bytes; float acc[NR][T];
    #pragma unroll
    for (int r = 0; r < NR; ++r) for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    for (int q = lane; q < K / 16; q += 32) {
        float4x4 x[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) { device const float4 *p = X + t * (K / 4) + q * 4; x[t] = float4x4(p[0], p[1], p[2], p[3]); }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            half4x4 w; DEQ::deq((device const B *)(w0 + r * a.row_bytes) + q / NL, (short)(q % NL), w);
            #pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] += (dot(x[t][0], float4(w[0])) + dot(x[t][1], float4(w[1]))) + (dot(x[t][2], float4(w[2])) + dot(x[t][3], float4(w[3])));
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) for (int t = 0; t < T; ++t) { float v = simd_sum(acc[r][t]); if (lane == 0) Y[(size_t)t * M + r0 + r] = v; }
}
#define INST_VROW(TAG, DEQ, T, NR) template [[host_name("q4_vrow_" #TAG "_" #T)]] kernel void q4_vrow<DEQ, T, NR>(device const uint8_t *, device const float4 *, device float *, constant DenseMMArgs &, uint, ushort);
INST_VROW(iq4_xs, DeqMmIq4Xs, 2, 4) INST_VROW(q4_K, DeqMmQ4K, 2, 2) INST_VROW(q5_K, DeqMmQ5K, 2, 2) INST_VROW(q5_K, DeqMmQ5K, 3, 2)
INST_VROW(q8_0, DeqMmQ80, 2, 2) INST_VROW(q8_0, DeqMmQ80, 3, 2) INST_VROW(q8_0, DeqMmQ80, 4, 2)

// Hyper-connection down product for exactly T rows (2..4), INT8 weights (m6_opt/bench_hc_vrow.mm). Down: a SIMD group owns NR of the 260 output rows, every lane takes 16 weights per step.
template <int T, int NR>
kernel void hc_down_vrow(device const float4 *xn [[buffer(0)]], device const char4 *W [[buffer(1)]], device const float *sc [[buffer(2)]], device float *lo [[buffer(3)]], device float *inj [[buffer(4)]],
                         uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int r0 = (int)tg * NR; float acc[NR][T];
    #pragma unroll
    for (int r = 0; r < NR; ++r) for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    for (int q = lane; q < 512; q += 32) {
        float4x4 x[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) { device const float4 *p = xn + t * 2048 + q * 4; x[t] = float4x4(p[0], p[1], p[2], p[3]); }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            device const char4 *p = W + (size_t)(r0 + r) * 2048 + q * 4; const float4 a = float4(p[0]), b = float4(p[1]), c = float4(p[2]), d = float4(p[3]);
            #pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] += (dot(x[t][0], a) + dot(x[t][1], b)) + (dot(x[t][2], c) + dot(x[t][3], d));
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) for (int t = 0; t < T; ++t) { const float v = simd_sum(acc[r][t]) * sc[r0 + r] * 0.25f;
        if (lane == 0) { if (r0 + r < 256) lo[t * 256 + r0 + r] = v / (1.0f + exp(-v)); else inj[t * 4 + (r0 + r - 256)] = v; } }
}
#define INST_HC_DOWN(T, NR) template [[host_name("hc_down_vrow_" #T "_" #NR)]] kernel void hc_down_vrow<T, NR>(device const float4 *, device const char4 *, device const float *, device float *, device float *, uint, ushort);
INST_HC_DOWN(2, 2) INST_HC_DOWN(3, 2) INST_HC_DOWN(4, 2)

// Register-lean exact-row hyper-connection down projection for T=5..8 (130 TGs vs 33 TGs in mhc_down_mma):
// streams X one token at a time while keeping NR=2 weight rows live -> zero register spill, 4x wider grid on 40-80c GPUs.
template <int T, int NR>
kernel void hc_down_vrow_wide(device const float4 *xn [[buffer(0)]], device const char4 *W [[buffer(1)]],
                              device const float *sc [[buffer(2)]], device float *lo [[buffer(3)]],
                              device float *inj [[buffer(4)]],
                              uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int r0 = (int)tg * NR;
    float acc[NR][T];
    #pragma unroll
    for (int r = 0; r < NR; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    for (int q = lane; q < 512; q += 32) {
        float4 w0[NR], w1[NR], w2[NR], w3[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            device const char4 *p = W + (size_t)(r0 + r) * 2048 + q * 4;
            w0[r] = float4(p[0]); w1[r] = float4(p[1]); w2[r] = float4(p[2]); w3[r] = float4(p[3]);
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            device const float4 *p = xn + (size_t)t * 2048 + q * 4;
            const float4 x0 = p[0], x1 = p[1], x2 = p[2], x3 = p[3];
            #pragma unroll
            for (int r = 0; r < NR; ++r)
                acc[r][t] += (dot(x0, w0[r]) + dot(x1, w1[r])) + (dot(x2, w2[r]) + dot(x3, w3[r]));
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r)
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = simd_sum(acc[r][t]) * sc[r0 + r] * 0.25f;
            if (lane == 0) {
                if (r0 + r < 256) lo[t * 256 + r0 + r] = v / (1.0f + exp(-v));
                else              inj[t * 4 + (r0 + r - 256)] = v;
            }
        }
}
#define INST_HC_DOWN_WIDE(T, NR) template [[host_name("hc_down_vrow_wide_" #T "_" #NR)]] kernel void hc_down_vrow_wide<T, NR>(device const float4 *, device const char4 *, device const float *, device float *, device float *, uint, ushort);
INST_HC_DOWN_WIDE(5, 2) INST_HC_DOWN_WIDE(6, 2) INST_HC_DOWN_WIDE(7, 2) INST_HC_DOWN_WIDE(8, 2)

#define INST_DEQ_W_F16_M3U(TAG, DEQ) \
template [[host_name("q4_deq_w_f16_m3u_" #TAG)]] kernel void q4_deq_w_f16_m3u_t<DEQ>( \
    device const uint8_t *, device half4 *, constant DenseMMArgs &, uint2);

INST_DEQ_W_F16_M3U(q5_K,   DeqMmQ5K)
INST_DEQ_W_F16_M3U(q4_K,   DeqMmQ4K)
INST_DEQ_W_F16_M3U(iq4_xs, DeqMmIq4Xs)
INST_DEQ_W_F16_M3U(q6_K,   DeqMmQ6K)
INST_DEQ_W_F16_M3U(q8_0,   DeqMmQ80)
INST_DEQ_W_F16_M3U(bf16,   DeqMmBf16)

#ifdef Q4_HAS_TENSOR
// ============================================================================
// 1f-3. Metal 4 NAX dense projections. Keep the 4 KiB weight tile and
//       128 lanes fixed. Verification can trade output columns for K depth
//       to expose more independent groups and reduce barriers per output.
// ============================================================================

template <typename DEQ, int NRB, int NRA = 64>
kernel void q4_mm_nax_t(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  char    *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    using block_q = typename DEQ::block_t;
    constexpr short NL  = DEQ::NL;
    constexpr int lanes = 128 / NRA;
    constexpr int NK = lanes * 16;

    const int K = (int)a.K;
    const int M = (int)a.N;
    const int N = (int)a.T;

    const int ra = (int)tgpig.y * NRA;
    const int rb = (int)tgpig.x * NRB;

    threadgroup half *sa = (threadgroup half *)(shmem);

    const int row     = tiitg / lanes;
    const int k_chunk = tiitg % lanes;
    const short k_base = (short)(k_chunk * 16);
    const bool row_ok = (ra + row < M);

    device const block_q *row_ptr = (device const block_q *)(w_base + a.w_off + (size_t)min(ra + row, M - 1) * a.row_bytes);
    device float *ptrB = const_cast<device float *>(X);

    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const int tileN = min(NRB, N - rb);

    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        if (row_ok) {
            const int k_pos = loop_k + k_base;
            const int block_idx = k_pos / (16 * NL);
            const short il = (short)((k_pos / 16) % NL);
            half4x4 temp_a;
            DEQ::deq(row_ptr + block_idx, il, temp_a);
            threadgroup half4 *sa4 = (threadgroup half4 *)(sa + row * NK + k_base);
            sa4[0] = temp_a[0];
            sa4[1] = temp_a[1];
            sa4[2] = temp_a[2];
            sa4[3] = temp_a[3];
        } else {
            threadgroup half4 *sa4 = (threadgroup half4 *)(sa + row * NK + k_base);
            sa4[0] = half4(0.0h);
            sa4[1] = half4(0.0h);
            sa4[2] = half4(0.0h);
            sa4[3] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tBv = tensor(ptrB + (size_t)rb * K + loop_k, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, K}));
        mm.run(tBv, tA, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tileM = min(NRA, M - ra);
    device float *dstTile = Y + (size_t)rb * M + ra;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

#define INST_MM_NAX(TAG, DEQ) \
template [[host_name("q4_mm_nax_" #TAG)]] kernel void q4_mm_nax_t<DEQ,128>( \
    device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup char *, uint2, ushort); \
template [[host_name("q4_verify_nax_" #TAG)]] kernel void q4_mm_nax_t<DEQ,16>( \
    device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup char *, uint2, ushort); \
template [[host_name("q4_verify_nax16_" #TAG)]] kernel void q4_mm_nax_t<DEQ,16,16>( \
    device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup char *, uint2, ushort);

INST_MM_NAX(q5_K,   DeqMmQ5K)
INST_MM_NAX(q4_K,   DeqMmQ4K)
INST_MM_NAX(iq4_xs, DeqMmIq4Xs)
INST_MM_NAX(q6_K,   DeqMmQ6K)
INST_MM_NAX(q8_0,   DeqMmQ80)
INST_MM_NAX(bf16,   DeqMmBf16)
INST_MM_NAX(f16,    DeqMmF16)
#endif // Q4_HAS_TENSOR

// ============================================================================
// 1g. Blazing-Fast T=1 MatVec Kernels (for 5x MTP draft steps & T=1 decode!)
// ============================================================================

kernel void dense_mv_q5_K_t1(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int first_row = ((int)tgpig.x * 2 + (int)sgitg) * 2;
    if (first_row >= (int)a.N) return;
    const int nb = (int)(a.K >> 8);
    device const block_q5_K *W0 = (device const block_q5_K *)(w_base + a.w_off);

    const short tid = tiisg >> 2;
    const short ix  = tiisg & 3;
    const short iq  = tid >> 2;
    const short ir  = tid & 3;
    const short l0  = 8 * ir;
    const short q_offset = 32 * iq + l0;
    const short y_offset = 64 * iq + l0;

    const uint8_t hm1 = uint8_t(1u << (2 * iq));
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    uint16_t sc16[4];
    thread const uint8_t *sc8 = (thread const uint8_t *)sc16;

    float yl[16], yh[16];
    float sumf[2] = { 0.0f, 0.0f };
    device const float *y1 = X + ix * QK_K + y_offset;
    const bool has_r1 = (first_row + 1 < (int)a.N);

    for (int i = ix; i < nb; i += 4) {
        device const float *y2 = y1 + 128;
        float4 sumy = float4(0.0f);
        #pragma unroll
        for (short l = 0; l < 8; ++l) {
            yl[l + 0] = y1[l +  0]; sumy[0] += yl[l + 0];
            yl[l + 8] = y1[l + 32]; sumy[1] += yl[l + 8];
            yh[l + 0] = y2[l +  0]; sumy[2] += yh[l + 0];
            yh[l + 8] = y2[l + 32]; sumy[3] += yh[l + 8];
        }

        #pragma unroll
        for (short row = 0; row < 2; ++row) {
            if (row == 1 && !has_r1) break;
            device const block_q5_K *xb = W0 + (size_t)(first_row + row) * nb + i;
            device const uint8_t *q1 = xb->qs + q_offset;
            device const uint8_t *q2 = q1 + 64;
            device const uint8_t *qh = xb->qh + l0;
            device const uint16_t *sc = (device const uint16_t *)xb->scales + iq;

            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = (sc[4] & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);
            #pragma unroll
            for (short l = 0; l < 8; ++l) {
                uint8_t h = qh[l];
                uint8_t b1 = q1[l];
                uint8_t b2 = q2[l];
                acc1[0] += yl[l + 0] * float(b1 & 0x0Fu);
                acc1[1] += yl[l + 8] * float(b1 & 0xF0u);
                acc1[2] += yh[l + 0] * float(b2 & 0x0Fu);
                acc1[3] += yh[l + 8] * float(b2 & 0xF0u);
                acc2[0] += (h & hm1) ? yl[l + 0] : 0.0f;
                acc2[1] += (h & hm2) ? yl[l + 8] : 0.0f;
                acc2[2] += (h & hm3) ? yh[l + 0] : 0.0f;
                acc2[3] += (h & hm4) ? yh[l + 8] : 0.0f;
            }
            sumf[row] += float(xb->d) * (float(sc8[0]) * (acc1[0] + 16.0f * acc2[0]) +
                                         float(sc8[1]) * (acc1[1] * (1.0f / 16.0f) + 16.0f * acc2[1]) +
                                         float(sc8[4]) * (acc1[2] + 16.0f * acc2[2]) +
                                         float(sc8[5]) * (acc1[3] * (1.0f / 16.0f) + 16.0f * acc2[3])) -
                         float(xb->dmin) * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3]) +
                                            sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));
        }
        y1 += 4 * QK_K;
    }

    #pragma unroll
    for (short row = 0; row < 2; ++row) {
        float v = simd_sum(sumf[row]) * a.alpha;
        if (tiisg == 0 && (first_row + row < (int)a.N)) Y[first_row + row] = v;
    }
}

// Fast single-pass batched Q5_K matmul for T=1..8 (float4 vectorized, reads 333 MiB output.weight ONCE!)
// Grid: ((N + 3) / 4, 1, 1), TG: (32, 4, 1) -> 4 simdgroups, 1 row per simdgroup
kernel void dense_mv_q5_K_tN(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int row = (int)tgpig.x * 4 + (int)sgitg;
    if (row >= (int)a.N) return;
    const int nb = (int)(a.K >> 8);
    const int T  = min((int)a.T, 8);
    device const block_q5_K *Wrow = (device const block_q5_K *)(w_base + a.w_off) + (size_t)row * nb;

    const short tid = tiisg >> 2;
    const short ix  = tiisg & 3;
    const short iq  = tid >> 2;
    const short ir  = tid & 3;
    const short l0  = 8 * ir;
    const short q_offset = 32 * iq + l0;
    const short y_offset = 64 * iq + l0;

    const uint8_t hm1 = uint8_t(1u << (2 * iq));
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    uint16_t sc16[4];
    thread const uint8_t *sc8 = (thread const uint8_t *)sc16;

    float sumf[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int i = ix; i < nb; i += 4) {
        device const block_q5_K *xb = Wrow + i;
        device const uint8_t *q1 = xb->qs + q_offset;
        device const uint8_t *q2 = q1 + 64;
        device const uint8_t *qh = xb->qh + l0;
        device const uint16_t *sc = (device const uint16_t *)xb->scales + iq;

        sc16[0] = sc[0] & kmask1;
        sc16[1] = sc[2] & kmask1;
        sc16[2] = (sc[4] & kmask2) | ((sc[0] & kmask3) >> 2);
        sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

        const float d    = float(xb->d);
        const float dmin = float(xb->dmin);
        const float s0 = d * float(sc8[0]);
        const float s1 = d * float(sc8[1]);
        const float s2 = d * float(sc8[4]);
        const float s3 = d * float(sc8[5]);
        const float m0 = dmin * float(sc8[2]);
        const float m1 = dmin * float(sc8[3]);
        const float m2 = dmin * float(sc8[6]);
        const float m3 = dmin * float(sc8[7]);

        half4 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
        {
            uint8_t h0=qh[0], h1=qh[1], h2=qh[2], h3=qh[3];
            uint8_t b10=q1[0], b11=q1[1], b12=q1[2], b13=q1[3];
            uint8_t b20=q2[0], b21=q2[1], b22=q2[2], b23=q2[3];
            w0a = half4(float(b10&15u)+((h0&hm1)?16.f:0.f), float(b11&15u)+((h1&hm1)?16.f:0.f), float(b12&15u)+((h2&hm1)?16.f:0.f), float(b13&15u)+((h3&hm1)?16.f:0.f));
            w1a = half4(float(b10>>4)+((h0&hm2)?16.f:0.f),  float(b11>>4)+((h1&hm2)?16.f:0.f),  float(b12>>4)+((h2&hm2)?16.f:0.f),  float(b13>>4)+((h3&hm2)?16.f:0.f));
            w2a = half4(float(b20&15u)+((h0&hm3)?16.f:0.f), float(b21&15u)+((h1&hm3)?16.f:0.f), float(b22&15u)+((h2&hm3)?16.f:0.f), float(b23&15u)+((h3&hm3)?16.f:0.f));
            w3a = half4(float(b20>>4)+((h0&hm4)?16.f:0.f),  float(b21>>4)+((h1&hm4)?16.f:0.f),  float(b22>>4)+((h2&hm4)?16.f:0.f),  float(b23>>4)+((h3&hm4)?16.f:0.f));

            uint8_t h4=qh[4], h5=qh[5], h6=qh[6], h7=qh[7];
            uint8_t b14=q1[4], b15=q1[5], b16=q1[6], b17=q1[7];
            uint8_t b24=q2[4], b25=q2[5], b26=q2[6], b27=q2[7];
            w0b = half4(float(b14&15u)+((h4&hm1)?16.f:0.f), float(b15&15u)+((h5&hm1)?16.f:0.f), float(b16&15u)+((h6&hm1)?16.f:0.f), float(b17&15u)+((h7&hm1)?16.f:0.f));
            w1b = half4(float(b14>>4)+((h4&hm2)?16.f:0.f),  float(b15>>4)+((h5&hm2)?16.f:0.f),  float(b16>>4)+((h6&hm2)?16.f:0.f),  float(b17>>4)+((h7&hm2)?16.f:0.f));
            w2b = half4(float(b24&15u)+((h4&hm3)?16.f:0.f), float(b25&15u)+((h5&hm3)?16.f:0.f), float(b26&15u)+((h6&hm3)?16.f:0.f), float(b27&15u)+((h7&hm3)?16.f:0.f));
            w3b = half4(float(b24>>4)+((h4&hm4)?16.f:0.f),  float(b25>>4)+((h5&hm4)?16.f:0.f),  float(b26>>4)+((h6&hm4)?16.f:0.f),  float(b27>>4)+((h7&hm4)?16.f:0.f));
        }

        const size_t x_off = (size_t)i * QK_K + y_offset;
        for (int t = 0; t < T; ++t) {
            device const float4 *y1 = (device const float4 *)(X + (size_t)t * a.K + x_off);
            device const float4 *y2 = y1 + 32;
            float4 v0a = y1[0],  v0b = y1[1];
            float4 v1a = y1[8],  v1b = y1[9];
            float4 v2a = y2[0],  v2b = y2[1];
            float4 v3a = y2[8],  v3b = y2[9];
            float a0 = dot(v0a, float4(w0a)) + dot(v0b, float4(w0b));
            float a1 = dot(v1a, float4(w1a)) + dot(v1b, float4(w1b));
            float a2 = dot(v2a, float4(w2a)) + dot(v2b, float4(w2b));
            float a3 = dot(v3a, float4(w3a)) + dot(v3b, float4(w3b));
            float4 s04 = v0a + v0b, s14 = v1a + v1b, s24 = v2a + v2b, s34 = v3a + v3b;
            float sy0 = (s04.x + s04.y) + (s04.z + s04.w);
            float sy1 = (s14.x + s14.y) + (s14.z + s14.w);
            float sy2 = (s24.x + s24.y) + (s24.z + s24.w);
            float sy3 = (s34.x + s34.y) + (s34.z + s34.w);
            sumf[t] += (s0 * a0 + s1 * a1 + s2 * a2 + s3 * a3) -
                       (m0 * sy0 + m1 * sy1 + m2 * sy2 + m3 * sy3);
        }
    }

    for (int t = 0; t < T; ++t) {
        float v = simd_sum(sumf[t]) * a.alpha;
        if (tiisg == 0) Y[(size_t)t * a.N + row] = v;
    }
}

kernel void dense_mv_q4_K_t1(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int first_row = ((int)tgpig.x * 2 + (int)sgitg) * 2;
    if (first_row >= (int)a.N) return;
    const int nb = (int)(a.K >> 8);
    device const block_q4_K *W0 = (device const block_q4_K *)(w_base + a.w_off);

    const short ix = tiisg >> 3;
    const short it = tiisg & 7;
    const short iq = it >> 2;
    const short ir = it & 3;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    uint16_t sc16[4];
    thread const uint8_t *sc8 = (thread const uint8_t *)sc16;

    float yl[16], yh[16];
    float sumf[2] = { 0.0f, 0.0f };
    device const float *y4 = X + ix * QK_K + 64 * iq + 8 * ir;
    const bool has_r1 = (first_row + 1 < (int)a.N);

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = float4(0.0f);
        #pragma unroll
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }

        #pragma unroll
        for (short row = 0; row < 2; ++row) {
            if (row == 1 && !has_r1) break;
            device const block_q4_K *xb = W0 + (size_t)(first_row + row) * nb + ib;
            device const uint16_t *sc = (device const uint16_t *)xb->scales + iq;
            device const uint16_t *q1 = (device const uint16_t *)xb->qs + 16 * iq + 4 * ir;
            device const uint16_t *q2 = q1 + 32;

            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = (sc[4] & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);
            #pragma unroll
            for (short i = 0; i < 4; ++i) {
                uint16_t w1 = q1[i];
                uint16_t w2 = q2[i];
                acc1[0] += yl[2 * i + 0] * float(w1 & 0x000Fu);
                acc1[1] += yl[2 * i + 1] * float(w1 & 0x0F00u);
                acc1[2] += yl[2 * i + 8] * float(w1 & 0x00F0u);
                acc1[3] += yl[2 * i + 9] * float(w1 & 0xF000u);
                acc2[0] += yh[2 * i + 0] * float(w2 & 0x000Fu);
                acc2[1] += yh[2 * i + 1] * float(w2 & 0x0F00u);
                acc2[2] += yh[2 * i + 8] * float(w2 & 0x00F0u);
                acc2[3] += yh[2 * i + 9] * float(w2 & 0xF000u);
            }
            sumf[row] += float(xb->d) * ((acc1[0] + (1.0f / 256.0f) * acc1[1]) * float(sc8[0]) +
                                         (acc1[2] + (1.0f / 256.0f) * acc1[3]) * float(sc8[1]) * (1.0f / 16.0f) +
                                         (acc2[0] + (1.0f / 256.0f) * acc2[1]) * float(sc8[4]) +
                                         (acc2[2] + (1.0f / 256.0f) * acc2[3]) * float(sc8[5]) * (1.0f / 16.0f)) -
                         float(xb->dmin) * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3]) +
                                            sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));
        }
        y4 += 4 * QK_K;
    }

    #pragma unroll
    for (short row = 0; row < 2; ++row) {
        float v = simd_sum(sumf[row]) * a.alpha;
        if (tiisg == 0 && (first_row + row < (int)a.N)) Y[first_row + row] = v;
    }
}

template <typename DEQ>
kernel void dense_mv_k256_t1(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid                    [[thread_position_in_threadgroup]]) {
    using block_t = typename DEQ::block_t;
    const uint tx  = lid.x & 15u;
    const uint ty  = lid.x >> 4;
    const uint row = tgid.x * 8 + lid.y * 2 + ty;
    const bool valid = (row < a.N);
    const uint nb  = a.K >> 8;
    const uint nch = a.K >> 4;
    device const block_t *W = (device const block_t *)(w_base + a.w_off) + (valid ? (size_t)row * nb : 0);
    device const float4 *x4 = (device const float4 *)X;

    float acc = 0.0f;
    if (valid) {
        for (uint ich = tx; ich < nch; ich += 16) {
            float4x4 w;
            DEQ::deq(W + (ich >> 4), (short)(ich & 15u), w);
            uint b4 = ich << 2;
            acc += dot(w[0], x4[b4 + 0]) + dot(w[1], x4[b4 + 1]) + dot(w[2], x4[b4 + 2]) + dot(w[3], x4[b4 + 3]);
        }
    }
    float v = reduce16(acc) * a.alpha;
    if (tx == 0 && valid) Y[row] = v;
}

template [[host_name("dense_mv_iq4_xs_t1")]] kernel void dense_mv_k256_t1<DeqIq4Xs>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, uint2, uint2);
template [[host_name("dense_mv_q6_K_t1")]]   kernel void dense_mv_k256_t1<DeqQ6K>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, uint2, uint2);

kernel void dense_mv_q8_0_t1(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid                    [[thread_position_in_threadgroup]]) {
    const uint tx  = lid.x & 15u;
    const uint ty  = lid.x >> 4;
    const uint row = tgid.x * 8 + lid.y * 2 + ty;
    const bool valid = (row < a.N);
    const uint nb  = a.K >> 5;
    device const uint8_t *W = w_base + a.w_off + (valid ? (size_t)row * nb * 34 : 0);
    device const float4 *x4 = (device const float4 *)X;

    float acc = 0.0f;
    if (valid) {
        for (uint ib = tx; ib < nb; ib += 16) {
            device const block_q8_0 *b = (device const block_q8_0 *)(W + (size_t)ib * 34);
            device const packed_char4 *q = (device const packed_char4 *)(b->qs);
            uint b4 = ib << 3;
            float s = dot(float4(q[0]), x4[b4 + 0]) + dot(float4(q[1]), x4[b4 + 1]) +
                      dot(float4(q[2]), x4[b4 + 2]) + dot(float4(q[3]), x4[b4 + 3]) +
                      dot(float4(q[4]), x4[b4 + 4]) + dot(float4(q[5]), x4[b4 + 5]) +
                      dot(float4(q[6]), x4[b4 + 6]) + dot(float4(q[7]), x4[b4 + 7]);
            acc = fma(float(b->d), s, acc);
        }
    }
    float v = reduce16(acc) * a.alpha;
    if (tx == 0 && valid) Y[row] = v;
}

// Fast single-pass batched Q8_0 matmul for T=1..8 (ShExp gate/up/down on iPhone GGUF -> reads Q8_0 ONCE!)
kernel void dense_mv_q8_0_tN(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid                    [[thread_position_in_threadgroup]]) {
    const uint tx  = lid.x & 15u;
    const uint ty  = lid.x >> 4;
    const uint row = tgid.x * 8 + lid.y * 2 + ty;
    const bool valid = (row < a.N);
    const uint nb  = a.K >> 5;
    const uint T   = min(a.T, 8u);
    device const uint8_t *W = w_base + a.w_off + (valid ? (size_t)row * nb * 34 : 0);

    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    if (valid) {
        for (uint ib = tx; ib < nb; ib += 16) {
            device const block_q8_0 *b = (device const block_q8_0 *)(W + (size_t)ib * 34);
            device const packed_char4 *q = (device const packed_char4 *)(b->qs);
            float d = float(b->d);
            float4 q0 = float4(q[0]), q1 = float4(q[1]), q2 = float4(q[2]), q3 = float4(q[3]);
            float4 q4 = float4(q[4]), q5 = float4(q[5]), q6 = float4(q[6]), q7 = float4(q[7]);
            uint b4 = ib << 3;
            for (uint t = 0; t < T; ++t) {
                device const float4 *x4 = (device const float4 *)(X + (size_t)t * a.K);
                float s = dot(q0, x4[b4 + 0]) + dot(q1, x4[b4 + 1]) +
                          dot(q2, x4[b4 + 2]) + dot(q3, x4[b4 + 3]) +
                          dot(q4, x4[b4 + 4]) + dot(q5, x4[b4 + 5]) +
                          dot(q6, x4[b4 + 6]) + dot(q7, x4[b4 + 7]);
                acc[t] = fma(d, s, acc[t]);
            }
        }
    }
    for (uint t = 0; t < T; ++t) {
        float v = reduce16(acc[t]) * a.alpha;
        if (tx == 0 && valid) Y[(size_t)t * a.N + row] = v;
    }
}

// Ultra-fast 128B-aligned SoA Q4_0 T=1 MatVec for 0-MB mmap 73K MTP Draft Head!
// ZERO threadgroup memory, ZERO barriers: each lane holds ONLY its own 2 blocks (b0=tiisg, b1=tiisg+32) in registers!
// Grid: ((N + 15) / 16, 1, 1), TG: (32, 4, 1) -> 4 rows/SG = 16 rows/TG!
kernel void dense_mv_q4_0_soa_t1(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    device const float4 *x4 = (device const float4 *)X;
    const uint b0 = (uint)tiisg;
    const uint b1 = b0 + 32u;
    const uint o0 = b0 * 8u;
    const uint o1 = b1 * 8u;
    half4 x0[8], x1[8];
    half4 s0 = half4(0.0h), s1 = half4(0.0h);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        x0[i] = half4(x4[o0 + i]); s0 += x0[i];
        x1[i] = half4(x4[o1 + i]); s1 += x1[i];
    }
    const float xsum0 = -8.0f * (float(s0.x + s0.y) + float(s0.z + s0.w));
    const float xsum1 = -8.0f * (float(s1.x + s1.y) + float(s1.z + s1.w));

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row0 = tgpig.x * 16u + sgitg * 4u + r;
        if (row0 >= a.N) return;
        device const uint8_t *rptr  = w_base + a.w_off + (size_t)row0 * 1152u;
        device const half    *row_d = (device const half  *)rptr;
        device const uint4   *row_q = (device const uint4 *)(rptr + 128u);

        const float d0 = float(row_d[b0]);
        const uint4 q0 = row_q[b0];
        const float d1 = float(row_d[b1]);
        const uint4 q1 = row_q[b1];

        float p0 = xsum0;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uchar4 c = as_type<uchar4>(q0[k]);
            p0 += float(dot(half4(c & uchar4(0x0Fu)), x0[k]) + dot(half4(c >> 4), x0[4u + k]));
        }
        float p1 = xsum1;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uchar4 c = as_type<uchar4>(q1[k]);
            p1 += float(dot(half4(c & uchar4(0x0Fu)), x1[k]) + dot(half4(c >> 4), x1[4u + k]));
        }
        float total = simd_sum(fma(d1, p1, d0 * p0)) * a.alpha;
        if (tiisg == 0) Y[row0] = total;
    }
}

// Persistent 2048-TG fused Q4_0 SoA T=1 MatVec + 8x256-subblock exact (top1, top2) argmax!
// ZERO shX staging, ZERO load barrier, ZERO Y[] DRAM writes, 2-row software prefetch!
kernel void dense_mv_q4_0_soa_t1_am(
        device const uint8_t *w_base   [[buffer(0)]],
        device const float   *X        [[buffer(1)]],
        device       float   *Y        [[buffer(2)]],
        device       float   *part_val [[buffer(3)]],
        device       int     *part_idx [[buffer(4)]],
        constant     DenseMMArgs &a    [[buffer(5)]],
        uint   blk   [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void)Y;
    const uint tid = (uint)sgitg * 32u + (uint)tiisg;
    device const float4 *x4 = (device const float4 *)X;
    const uint b0 = (uint)tiisg;
    const uint b1 = b0 + 32u;
    const uint o0 = b0 * 8u;
    const uint o1 = b1 * 8u;
    half4 x0[8], x1[8];
    half4 s0 = half4(0.0h), s1 = half4(0.0h);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        x0[i] = half4(x4[o0 + i]); s0 += x0[i];
        x1[i] = half4(x4[o1 + i]); s1 += x1[i];
    }
    const float xsum0 = -8.0f * (float(s0.x + s0.y) + float(s0.z + s0.w));
    const float xsum1 = -8.0f * (float(s1.x + s1.y) + float(s1.z + s1.w));

    const uint grp = blk & 255u;
    const uint sub = blk >> 8; // 0..7 -> 32 rows per sub-block of 256
    float best_v   = -1e30f;
    float second_v = -1e30f;
    int   best_i   = 0;
    for (uint base = grp * 256u + sub * 32u; base < a.N; base += 65536u) {
        const uint end = min(base + 32u, a.N);
        uint row0 = base + (uint)sgitg;
        if (row0 >= end) continue;

        device const uint8_t *rptr = w_base + a.w_off + (size_t)row0 * 1152u;
        float d0 = float(((device const half  *)rptr)[b0]);
        uint4 q0 = ((device const uint4 *)(rptr + 128u))[b0];
        float d1 = float(((device const half  *)rptr)[b1]);
        uint4 q1 = ((device const uint4 *)(rptr + 128u))[b1];

        for (; row0 < end; row0 += 4u) {
            const float cd0 = d0, cd1 = d1;
            const uint4 cq0 = q0, cq1 = q1;
            const uint next_row = row0 + 4u;
            if (next_row < end) {
                device const uint8_t *nptr = w_base + a.w_off + (size_t)next_row * 1152u;
                d0 = float(((device const half  *)nptr)[b0]);
                q0 = ((device const uint4 *)(nptr + 128u))[b0];
                d1 = float(((device const half  *)nptr)[b1]);
                q1 = ((device const uint4 *)(nptr + 128u))[b1];
            }

            float p0 = xsum0;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uchar4 c = as_type<uchar4>(cq0[k]);
                p0 += float(dot(half4(c & uchar4(0x0Fu)), x0[k]) + dot(half4(c >> 4), x0[4u + k]));
            }
            float p1 = xsum1;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uchar4 c = as_type<uchar4>(cq1[k]);
                p1 += float(dot(half4(c & uchar4(0x0Fu)), x1[k]) + dot(half4(c >> 4), x1[4u + k]));
            }
            float total = simd_sum(fma(cd1, p1, cd0 * p0)) * a.alpha;
            if (tiisg == 0) {
                if (total > best_v || (total == best_v && (int)row0 < best_i)) {
                    second_v = best_v;
                    best_v   = total;
                    best_i   = (int)row0;
                } else if (total > second_v) {
                    second_v = total;
                }
            }
        }
    }
    threadgroup float sg_v[4];
    threadgroup float sg_s[4];
    threadgroup int   sg_i[4];
    if (tiisg == 0) {
        sg_v[sgitg] = best_v;
        sg_s[sgitg] = second_v;
        sg_i[sgitg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = sg_v[0], sv = sg_s[0];
        int   bi = sg_i[0];
        for (uint s = 1; s < 4; ++s) {
            float v = sg_v[s], v2 = sg_s[s];
            int   i = sg_i[s];
            if (v > bv || (v == bv && i < bi)) {
                sv = max(bv, v2);
                bv = v;
                bi = i;
            } else {
                sv = max(sv, v);
            }
        }
        part_val[blk]         = bv;
        part_val[2048u + blk] = sv;
        part_idx[blk]         = bi;
    }
}

// Dedicated zero-TG-mem, zero-barrier, 2-stage software-pipelined FP16 T=4 MatMul (for MTP eh_proj [2048,4096] @ [4,4096]!).
// Grid: ((N + 3) / 4, 1, 1), TG: (32, 4, 1) -> 1 output row per SG, coalesced 16B (2x half4) W loads!
kernel void dense_mv_f16_t4(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint   tgid  [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * 4u + (uint)sgitg;
    if (row >= a.N) return;
    const uint k8 = a.K >> 3; // number of 8-half chunks (512 for K=4096)
    device const half4  *W  = (device const half4  *)(w_base + a.w_off + (size_t)row * a.row_bytes);
    device const float4 *X0 = (device const float4 *)(X + (size_t)0 * a.K);
    device const float4 *X1 = (device const float4 *)(X + (size_t)1 * a.K);
    device const float4 *X2 = (device const float4 *)(X + (size_t)2 * a.K);
    device const float4 *X3 = (device const float4 *)(X + (size_t)3 * a.K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint i = (uint)tiisg;
    half4 w0 = W[2u * i + 0u];
    half4 w1 = W[2u * i + 1u];
    for (; i < k8; i += 32u) {
        const half4 cw0 = w0, cw1 = w1;
        const uint ni = i + 32u;
        if (ni < k8) {
            w0 = W[2u * ni + 0u];
            w1 = W[2u * ni + 1u];
        }
        const uint o0 = 2u * i;
        const uint o1 = o0 + 1u;
        const float4 fw0 = float4(cw0);
        const float4 fw1 = float4(cw1);
        a0 += dot(fw0, X0[o0]) + dot(fw1, X0[o1]);
        a1 += dot(fw0, X1[o0]) + dot(fw1, X1[o1]);
        a2 += dot(fw0, X2[o0]) + dot(fw1, X2[o1]);
        a3 += dot(fw0, X3[o0]) + dot(fw1, X3[o1]);
    }
    const float s0 = simd_sum(a0) * a.alpha;
    const float s1 = simd_sum(a1) * a.alpha;
    const float s2 = simd_sum(a2) * a.alpha;
    const float s3 = simd_sum(a3) * a.alpha;
    if (tiisg == 0) {
        Y[(size_t)0 * a.N + row] = s0;
        Y[(size_t)1 * a.N + row] = s1;
        Y[(size_t)2 * a.N + row] = s2;
        Y[(size_t)3 * a.N + row] = s3;
    }
}

kernel void dense_mv_bf16_t1(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid                    [[thread_position_in_threadgroup]]) {
    const uint tx  = lid.x & 15u;
    const uint ty  = lid.x >> 4;
    const uint row = tgid.x * 8 + lid.y * 2 + ty;
    const bool valid = (row < a.N);
    const uint k4  = a.K >> 2;
    device const ushort4 *W = (device const ushort4 *)(w_base + a.w_off) + (valid ? (size_t)row * k4 : 0);
    device const float4 *x4 = (device const float4 *)X;

    float acc = 0.0f;
    if (valid) {
        for (uint i = tx; i < k4; i += 16) acc += dot(bf16_to_f32_4(W[i]), x4[i]);
    }
    float v = reduce16(acc) * a.alpha;
    if (tx == 0 && valid) Y[row] = v;
}

// Fast single-pass batched BF16 matmul for T=1..8 (ShExp gate/up/down -> reads BF16 weight ONCE!)
// Grid: ((N + 7) / 8, 1, 1), TG: (32, 4, 1) -> 8 rows/TG (16 threads/row)
kernel void dense_mv_bf16_tN(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid                    [[thread_position_in_threadgroup]]) {
    const uint tx  = lid.x & 15u;
    const uint ty  = lid.x >> 4;
    const uint row = tgid.x * 8 + lid.y * 2 + ty;
    const bool valid = (row < a.N);
    const uint k4  = a.K >> 2;
    const uint T   = min(a.T, 8u);
    device const ushort4 *W = (device const ushort4 *)(w_base + a.w_off) + (valid ? (size_t)row * k4 : 0);

    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    if (valid) {
        for (uint i = tx; i < k4; i += 16) {
            float4 wv = bf16_to_f32_4(W[i]);
            for (uint t = 0; t < T; ++t) {
                device const float4 *x4 = (device const float4 *)(X + (size_t)t * a.K);
                acc[t] += dot(wv, x4[i]);
            }
        }
    }
    for (uint t = 0; t < T; ++t) {
        float v = reduce16(acc[t]) * a.alpha;
        if (tx == 0 && valid) Y[(size_t)t * a.N + row] = v;
    }
}

struct GdnCommitArgs {
    uint n_steps;
    uint rec_s0;
    uint rec_s1;
    uint kh_s0;
    uint kh_s1;
    uint vh_s0;
    uint vh_s1;
    uint bg_s0;
    uint bg_s1;
};

// Zero-RAM GPU GDN prefix commit (eliminates 180 MB recAll6!): Grid (32, 1, 1), TG (256, 1, 1)
kernel void gdn_commit_prefix_kernel(
        device const half *rec_in  [[buffer(0)]],
        device       half *rec_out [[buffer(1)]],
        device const half *kh_out  [[buffer(2)]],
        device const half *vh_out  [[buffer(3)]],
        device const half *bg_out  [[buffer(4)]],
        constant GdnCommitArgs &a  [[buffer(5)]],
        uint  tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    const uint h    = tgid;
    const uint c    = tid & 127u;
    const uint hr   = tid >> 7;
    const uint r0   = hr * 64u;
    const uint kh_h = h & 15u;

    device const half *rin  = rec_in  + (size_t)h * a.rec_s0 + c;
    device       half *rout = rec_out + (size_t)h * a.rec_s0 + c;

    half col[64];
    #pragma unroll
    for (uint i = 0; i < 64; ++i) {
        col[i] = rin[(size_t)(r0 + i) * a.rec_s1];
    }

    threadgroup float shK[128];
    threadgroup float shDot[128];

    for (uint t = 0; t < a.n_steps; ++t) {
        if (hr == 0) {
            shK[c] = float(kh_out[(size_t)kh_h * a.kh_s0 + (size_t)t * a.kh_s1 + c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const size_t bg_idx = (size_t)h * a.bg_s0 + (size_t)t * a.bg_s1;
        const float beta  = float(bg_out[bg_idx + 0]);
        const float g_exp = float(bg_out[bg_idx + 1]);

        float part = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 64; ++i) {
            float sd = float(col[i]) * g_exp;
            col[i] = half(sd);
            part += shK[r0 + i] * sd;
        }
        if (hr == 1) shDot[c] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hr == 0) {
            float ks = part + shDot[c];
            float v  = float(vh_out[(size_t)h * a.vh_s0 + (size_t)t * a.vh_s1 + c]);
            shDot[c] = (v - ks) * beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float vn = shDot[c];
        #pragma unroll
        for (uint i = 0; i < 64; ++i) {
            col[i] = half(float(col[i]) + shK[r0 + i] * vn);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < 64; ++i) {
        rout[(size_t)(r0 + i) * a.rec_s1] = col[i];
    }
}

kernel void dense_mv_f16_t1(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid                    [[thread_position_in_threadgroup]]) {
    const uint tx  = lid.x & 15u;
    const uint ty  = lid.x >> 4;
    const uint row = tgid.x * 8 + lid.y * 2 + ty;
    const bool valid = (row < a.N);
    const uint k4  = a.K >> 2;
    device const half4 *W = (device const half4 *)(w_base + a.w_off) + (valid ? (size_t)row * k4 : 0);
    device const float4 *x4 = (device const float4 *)X;

    float acc = 0.0f;
    if (valid) {
        for (uint i = tx; i < k4; i += 16) acc += dot(float4(W[i]), x4[i]);
    }
    float v = reduce16(acc) * a.alpha;
    if (tx == 0 && valid) Y[row] = v;
}

kernel void dense_mm_f32(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid                    [[thread_position_in_threadgroup]]) {
    const uint tx  = lid.x & 15u;
    const uint ty  = lid.x >> 4;
    const uint row = tgid.x * 8 + lid.y * 2 + ty;
    const uint t0  = tgid.y;
    if (t0 >= a.T) return;
    const bool valid = (row < a.N);
    const uint k4 = a.K >> 2;
    device const float4 *W  = (device const float4 *)(w_base + a.w_off) + (valid ? (size_t)row * k4 : 0);
    device const float4 *x4 = (device const float4 *)(X + (size_t)t0 * a.K);
    float acc = 0.0f;
    if (valid) {
        for (uint i = tx; i < k4; i += 16) acc += dot(W[i], x4[i]);
    }
    float v = reduce16(acc) * a.alpha;
    if (tx == 0 && valid) Y[(size_t)t0 * a.N + row] = v;
}

// ============================================================================
// 1h. Zero-Staging Direct simdgroup_half8x8 MMA for mHC Down (260x8192) & Up+Mix (8192x256)!
// ============================================================================

template <short RT>
kernel void m4_hc_down_q8_mma(
        device const float *xn      [[buffer(0)]],
        device const char  *w_di_q8 [[buffer(1)]],
        device const float *w_di_sc [[buffer(2)]],
        device       float *lo_out  [[buffer(3)]],
        device       float *inj_out [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 16;
    constexpr half q_bias = mma_f16_1024 + 128.0h;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * 8;
    const int i11 = (int)tgpig.y * (8 * RT);
    const int r0_in = min(i01 + (int)fm, 259);

    device const ushort *x = (device const ushort *)(w_di_q8 + (size_t)r0_in * 8192) + 2 * fn;
    device const float2 *y[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int rt_in = min(i11 + 8 * rt + (int)fn + e, (int)T - 1);
            y[rt][e] = (device const float2 *)(xn + (size_t)rt_in * 8192 + 8 * (fm >> 1) + 2 * (fm & 1));
        }
    }

    simdgroup_float8x8 mp[RT];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const int ib0 = (int)sgitg;
    device const ushort *qs0 = x + ib0 * 16;
    ushort4 qn = ushort4(qs0[0], qs0[1], qs0[2], qs0[3]);
    float2 b0n[RT][2], b1n[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0n[rt][e] = y[rt][e][ib0 * 16 + 0];
            b1n[rt][e] = y[rt][e][ib0 * 16 + 2];
        }
    }

    for (int ib = (int)sgitg; ib < 256; ib += NSG) {
        const ushort4 qc = qn ^ ushort4(0x8080u);
        float2 b0[RT][2], b1[RT][2];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0[rt][e] = b0n[rt][e];
                b1[rt][e] = b1n[rt][e];
            }
        }
        const int ibn = min(ib + NSG, 255);
        device const ushort *qsn = x + ibn * 16;
        qn = ushort4(qsn[0], qsn[1], qsn[2], qsn[3]);
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0n[rt][e] = y[rt][e][ibn * 16 + 0];
                b1n[rt][e] = y[rt][e][ibn * 16 + 2];
            }
        }
        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            const ushort2 w  = (s < 2) ? qc.xy : qc.zw;
            const ushort2 qq = (s & 1) ? (w >> 8) : w;
            const half2 h = mma_1024_plus(qq & 0x00FFu) - q_bias;
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;
            #pragma unroll
            for (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = (s >= 2) ? b1[rt][0] : b0[rt][0];
                const float2 v1 = (s >= 2) ? b1[rt][1] : b0[rt][1];
                mma_b_t mb;
                mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
                simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
            }
        }
    }

    threadgroup float red[NSG * RT * 64];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        red[(sgitg * RT + rt) * 64 + 2 * tiisg + 0] = mp[rt].thread_elements()[0];
        red[(sgitg * RT + rt) * 64 + 2 * tiisg + 1] = mp[rt].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short tid = sgitg * 32 + tiisg;
    if (tid < RT * 64) {
        float sum = 0.0f;
        #pragma unroll
        for (short sg = 0; sg < NSG; ++sg) sum += red[sg * (RT * 64) + tid];
        const short rt = tid / 64;
        const short l  = (tid % 64) / 2;
        const short e  = tid % 2;
        const int r0 = i01 + mma_lane_fm(l);
        const int r1 = i11 + 8 * rt + mma_lane_fn(l) + e;
        if (r0 < 260 && r1 < (int)T) {
            float v = sum * (w_di_sc[r0] * 0.25f);
            if (r0 < 256) lo_out[(size_t)r1 * 256 + r0] = v / (1.0f + exp(-v));
            else          inj_out[(size_t)r1 * 4 + (r0 - 256)] = v;
        }
    }
}

template <short RT>
kernel void m4_hc_up_mix_q8_mma(
        device const float *xn      [[buffer(0)]],
        device const float *lo      [[buffer(1)]],
        device const char  *w_up_q8 [[buffer(2)]],
        device const float *w_up_sc [[buffer(3)]],
        device       float *cur_f32 [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr half q_bias = mma_f16_1024 + 128.0h;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int d0  = (int)tgpig.x * 8;
    const int i11 = (int)tgpig.y * (8 * RT);
    const int d_in = min(d0 + (int)fm, 2047);

    float2 b0_a[RT][2], b1_a[RT][2], b0_b[RT][2], b1_b[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int rt_in = min(i11 + 8 * rt + (int)fn + e, (int)T - 1);
            device const float2 *yp = (device const float2 *)(lo + (size_t)rt_in * 256 + 8 * (fm >> 1) + 2 * (fm & 1));
            b0_a[rt][e] = yp[sgitg * 16 + 0];
            b1_a[rt][e] = yp[sgitg * 16 + 2];
            b0_b[rt][e] = yp[(sgitg + 4) * 16 + 0];
            b1_b[rt][e] = yp[(sgitg + 4) * 16 + 2];
        }
    }

    threadgroup float red[4 * NSG * RT * 64];
    const short tid = sgitg * 32 + tiisg;
    const bool is_out = (tid < RT * 64);
    const short out_rt = is_out ? (tid / 64) : 0;
    const short out_l  = is_out ? ((tid % 64) / 2) : 0;
    const short out_e  = is_out ? (tid % 2) : 0;
    const int out_d = d0 + mma_lane_fm(out_l);
    const int out_t = i11 + 8 * out_rt + mma_lane_fn(out_l) + out_e;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        device const ushort *x = (device const ushort *)(w_up_q8 + (size_t)(h * 2048 + d_in) * 256) + 2 * fn;
        simdgroup_float8x8 mp[RT];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);

        #pragma unroll
        for (short b = 0; b < 2; ++b) {
            device const ushort *qs = x + (sgitg + b * 4) * 16;
            ushort4 qc = ushort4(qs[0], qs[1], qs[2], qs[3]) ^ ushort4(0x8080u);
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                const ushort2 w  = (s < 2) ? qc.xy : qc.zw;
                const ushort2 qq = (s & 1) ? (w >> 8) : w;
                const half2 hf = mma_1024_plus(qq & 0x00FFu) - q_bias;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = hf.x;
                ma.thread_elements()[1] = hf.y;
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = (b == 0) ? ((s >= 2) ? b1_a[rt][0] : b0_a[rt][0])
                                               : ((s >= 2) ? b1_b[rt][0] : b0_b[rt][0]);
                    const float2 v1 = (b == 0) ? ((s >= 2) ? b1_a[rt][1] : b0_a[rt][1])
                                               : ((s >= 2) ? b1_b[rt][1] : b0_b[rt][1]);
                    mma_b_t mb;
                    mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                    mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
                    simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                }
            }
        }

        const int hbase = h * (NSG * RT * 64);
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            red[hbase + (sgitg * RT + rt) * 64 + 2 * tiisg + 0] = mp[rt].thread_elements()[0];
            red[hbase + (sgitg * RT + rt) * 64 + 2 * tiisg + 1] = mp[rt].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_out && out_d < 2048 && out_t < (int)T) {
        float mix = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int hbase = h * (NSG * RT * 64);
            float sum = red[hbase + 0 * (RT * 64) + tid] + red[hbase + 1 * (RT * 64) + tid]
                      + red[hbase + 2 * (RT * 64) + tid] + red[hbase + 3 * (RT * 64) + tid];
            float g = sum * w_up_sc[h * 2048 + out_d];
            mix += xn[((size_t)out_t * 4 + h) * 2048 + out_d] / (1.0f + exp(-g));
        }
        cur_f32[(size_t)out_t * 2048 + out_d] = mix * 0.25f;
    }
}

template [[host_name("m4_hc_down_q8_mma_rt1")]]   kernel void m4_hc_down_q8_mma<1>(device const float *, device const char *, device const float *, device float *, device float *, constant uint &, uint2, ushort, ushort);
template [[host_name("m4_hc_down_q8_mma_rt2")]]   kernel void m4_hc_down_q8_mma<2>(device const float *, device const char *, device const float *, device float *, device float *, constant uint &, uint2, ushort, ushort);
template [[host_name("m4_hc_up_mix_q8_mma_rt1")]] kernel void m4_hc_up_mix_q8_mma<1>(device const float *, device const float *, device const char *, device const float *, device float *, constant uint &, uint2, ushort, ushort);
template [[host_name("m4_hc_up_mix_q8_mma_rt2")]] kernel void m4_hc_up_mix_q8_mma<2>(device const float *, device const float *, device const char *, device const float *, device float *, constant uint &, uint2, ushort, ushort);

// Split-K=2 m4_hc_down_q8_mma_sk2 (65 active TGs x 8 SGs -> 100% utilization on 60-core M3U!) + fused m4_hc_up_mix_q8_mma_sk2!
kernel void m4_hc_down_q8_mma_sk2(
        device const float *xn      [[buffer(0)]],
        device const char  *w_di_q8 [[buffer(1)]],
        device const float *w_di_sc [[buffer(2)]],
        device       float *lo_part [[buffer(3)]], // [2, 8, 256] f32
        device       float *inj_out [[buffer(4)]], // [T, 4] f32
        constant     uint  &T       [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 8;
    constexpr half q_bias = mma_f16_1024 + 128.0h;
    const bool is_inj = (tgpig.x == 32u);
    const uint ks = tgpig.z;
    if (is_inj && ks != 0u) return;

    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * 8;
    const int r0_in = min(i01 + (int)fm, 259);

    device const ushort *x = (device const ushort *)(w_di_q8 + (size_t)r0_in * 8192) + 2 * fn;
    device const float2 *y0 = (device const float2 *)(xn + (size_t)min((int)fn + 0, (int)T - 1) * 8192 + 8 * (fm >> 1) + 2 * (fm & 1));
    device const float2 *y1 = (device const float2 *)(xn + (size_t)min((int)fn + 1, (int)T - 1) * 8192 + 8 * (fm >> 1) + 2 * (fm & 1));

    simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const int ib_start = is_inj ? 0 : (int)(ks * 128u);
    const int ib_end   = is_inj ? 256 : (int)((ks + 1u) * 128u);

    for (int ib = ib_start + (int)sgitg; ib < ib_end; ib += NSG) {
        device const ushort *qs = x + ib * 16;
        ushort4 qc = ushort4(qs[0], qs[1], qs[2], qs[3]) ^ ushort4(0x8080u);
        float2 b0_0 = y0[ib * 16 + 0], b1_0 = y0[ib * 16 + 2];
        float2 b0_1 = y1[ib * 16 + 0], b1_1 = y1[ib * 16 + 2];
        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            const ushort2 w  = (s < 2) ? qc.xy : qc.zw;
            const ushort2 qq = (s & 1) ? (w >> 8) : w;
            const half2 h = mma_1024_plus(qq & 0x00FFu) - q_bias;
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;
            const float2 v0 = (s >= 2) ? b1_0 : b0_0;
            const float2 v1 = (s >= 2) ? b1_1 : b0_1;
            mma_b_t mb;
            mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
            mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
            simdgroup_multiply_accumulate(mp, ma, mb, mp);
        }
    }

    threadgroup float red[NSG * 64];
    red[sgitg * 64 + 2 * tiisg + 0] = mp.thread_elements()[0];
    red[sgitg * 64 + 2 * tiisg + 1] = mp.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short tid = sgitg * 32 + tiisg;
    if (tid < 64) {
        float sum = 0.0f;
        #pragma unroll
        for (short sg = 0; sg < NSG; ++sg) sum += red[sg * 64 + tid];
        const short l = tid / 2;
        const short e = tid % 2;
        const int r0 = i01 + mma_lane_fm(l);
        const int r1 = mma_lane_fn(l) + e;
        if (r0 < 260 && r1 < (int)T) {
            if (is_inj) inj_out[(size_t)r1 * 4 + (r0 - 256)] = sum * (w_di_sc[r0] * 0.25f);
            else        lo_part[(size_t)(ks * 8u + (uint)r1) * 256 + r0] = sum;
        }
    }
}

kernel void m4_hc_up_mix_q8_mma_sk2(
        device const float *xn      [[buffer(0)]],
        device const float *lo_part [[buffer(1)]], // [2, 8, 256] f32
        device const char  *w_up_q8 [[buffer(2)]],
        device const float *w_up_sc [[buffer(3)]],
        device const float *w_di_sc [[buffer(4)]],
        device       float *cur_f32 [[buffer(5)]],
        constant     uint  &T       [[buffer(6)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr half q_bias = mma_f16_1024 + 128.0h;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int d0   = (int)tgpig.x * 8;
    const int d_in = min(d0 + (int)fm, 2047);
    const int col_off = 8 * (fm >> 1) + 2 * (fm & 1);
    device const float2 *scp = (device const float2 *)(w_di_sc + col_off);
    const float2 sc_a0 = scp[sgitg * 16 + 0] * 0.25f;
    const float2 sc_a1 = scp[sgitg * 16 + 2] * 0.25f;
    const float2 sc_b0 = scp[(sgitg + 4) * 16 + 0] * 0.25f;
    const float2 sc_b1 = scp[(sgitg + 4) * 16 + 2] * 0.25f;

    float2 b0_a[2], b1_a[2], b0_b[2], b1_b[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        int rt_in = min((int)fn + e, (int)T - 1);
        device const float2 *yp0 = (device const float2 *)(lo_part + (size_t)rt_in * 256 + col_off);
        device const float2 *yp1 = (device const float2 *)(lo_part + (size_t)(8 + rt_in) * 256 + col_off);
        float2 v;
        v = (yp0[sgitg * 16 + 0] + yp1[sgitg * 16 + 0]) * sc_a0;         b0_a[e] = v / (1.0f + exp(-v));
        v = (yp0[sgitg * 16 + 2] + yp1[sgitg * 16 + 2]) * sc_a1;         b1_a[e] = v / (1.0f + exp(-v));
        v = (yp0[(sgitg + 4) * 16 + 0] + yp1[(sgitg + 4) * 16 + 0]) * sc_b0; b0_b[e] = v / (1.0f + exp(-v));
        v = (yp0[(sgitg + 4) * 16 + 2] + yp1[(sgitg + 4) * 16 + 2]) * sc_b1; b1_b[e] = v / (1.0f + exp(-v));
    }

    threadgroup float red[4 * NSG * 64];
    const short tid = sgitg * 32 + tiisg;
    const bool is_out = (tid < 64);
    const short out_l = is_out ? (tid / 2) : 0;
    const short out_e = is_out ? (tid % 2) : 0;
    const int out_d = d0 + mma_lane_fm(out_l);
    const int out_t = mma_lane_fn(out_l) + out_e;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        device const ushort *x = (device const ushort *)(w_up_q8 + (size_t)(h * 2048 + d_in) * 256) + 2 * fn;
        simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
        #pragma unroll
        for (short b = 0; b < 2; ++b) {
            device const ushort *qs = x + (sgitg + b * 4) * 16;
            ushort4 qc = ushort4(qs[0], qs[1], qs[2], qs[3]) ^ ushort4(0x8080u);
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                const ushort2 w  = (s < 2) ? qc.xy : qc.zw;
                const ushort2 qq = (s & 1) ? (w >> 8) : w;
                const half2 hf = mma_1024_plus(qq & 0x00FFu) - q_bias;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = hf.x;
                ma.thread_elements()[1] = hf.y;
                const float2 v0 = (b == 0) ? ((s >= 2) ? b1_a[0] : b0_a[0]) : ((s >= 2) ? b1_b[0] : b0_b[0]);
                const float2 v1 = (b == 0) ? ((s >= 2) ? b1_a[1] : b0_a[1]) : ((s >= 2) ? b1_b[1] : b0_b[1]);
                mma_b_t mb;
                mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
                simdgroup_multiply_accumulate(mp, ma, mb, mp);
            }
        }
        const int hbase = h * (NSG * 64);
        red[hbase + sgitg * 64 + 2 * tiisg + 0] = mp.thread_elements()[0];
        red[hbase + sgitg * 64 + 2 * tiisg + 1] = mp.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_out && out_d < 2048 && out_t < (int)T) {
        float mix = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int hbase = h * (NSG * 64);
            float sum = red[hbase + 0 * 64 + tid] + red[hbase + 1 * 64 + tid]
                      + red[hbase + 2 * 64 + tid] + red[hbase + 3 * 64 + tid];
            float g = sum * w_up_sc[h * 2048 + out_d];
            mix += xn[((size_t)out_t * 4 + h) * 2048 + out_d] / (1.0f + exp(-g));
        }
        cur_f32[(size_t)out_t * 2048 + out_d] = mix * 0.25f;
    }
}

// Shared-SRAM 64x32 simdgroup_half8x8 MMA for mHC Down (260x8192) & Up+Mix (4x2048x256) at T >= 24!
kernel void m4_hc_down_q8_mm64x32(
        device const float *xn      [[buffer(0)]],
        device const char  *w_di_q8 [[buffer(1)]],
        device const float *w_di_sc [[buffer(2)]],
        device       float *lo_out  [[buffer(3)]],
        device       float *inj_out [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        threadgroup  char  *shmem   [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NR1 = 32, NK = 32, NL0 = 2, NL1 = 4;
    threadgroup half *sa = (threadgroup half *)(shmem);
    threadgroup half *sb = (threadgroup half *)(shmem + NR0 * NK * sizeof(half));

    const int r0 = (int)tgpig.y * NR0;
    const int r1 = (int)tgpig.x * NR1;
    const short nr0 = (260 - r0 < NR0) ? (short)(260 - r0) : (short)NR0;
    const short nr1 = ((int)T - r1 < NR1) ? (short)((int)T - r1) : (short)NR1;
    const short lr0 = ((short)(tiitg / NL0) < nr0) ? (short)(tiitg / NL0) : (short)(nr0 - 1);
    const short lr1 = ((short)(tiitg / NL1) < nr1) ? (short)(tiitg / NL1) : (short)(nr1 - 1);
    const short il0 = (short)(tiitg % NL0);

    device const char  *x = w_di_q8 + (size_t)(r0 + lr0) * 8192 + 16 * il0;
    device const float *y = xn + (size_t)(r1 + lr1) * 8192 + 8 * (short)(tiitg % NL1);

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const short sx_a_base = 2 * il0;
    const short sy_a      = (short)(tiitg / NL0) / 8;
    const short lx_a      = (short)(tiitg / NL0) % 8;
    const short ib_b      = 4 * (short)(tiitg % NL1) + (short)(tiitg / NL1) / 8;
    const short ly_b      = (short)(tiitg / NL1) % 8;

    for (int loop_k = 0; loop_k < 8192; loop_k += NK) {
        device const char4 *q4 = (device const char4 *)x;
        half4x4 temp_a = half4x4(half4(q4[0]), half4(q4[1]), half4(q4[2]), half4(q4[3]));

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (short i = 0; i < 16; i++) {
            const short sx = sx_a_base + (i >> 3);
            const short ly = i & 7;
            const short ib = 8 * sx + sy_a;
            *(sa + 64 * ib + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
        }
        device const float4 *y4 = (device const float4 *)y;
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = half4(y4[0]);
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = half4(y4[1]);

        x += NK;
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + 4 * 64 * (sgitg & 1);
        threadgroup const half *lsmb = sb + 2 * 64 * (sgitg >> 1);
        #pragma unroll
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *temp_str = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + 16 * (sgitg >> 1) * NR0;
    #pragma unroll
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], temp_str + 8 * (i & 3) + 8 * NR0 * (i >> 2), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float *base_str = (threadgroup float *)shmem;
    for (int idx = (int)tiitg; idx < (int)nr1 * (int)nr0; idx += 128) {
        int j   = idx / nr0;
        int col = idx % nr0;
        int row = r0 + col;
        int tok = r1 + j;
        float v = base_str[j * NR0 + col] * (w_di_sc[row] * 0.25f);
        if (row < 256) lo_out[(size_t)tok * 256 + row] = v / (1.0f + exp(-v));
        else           inj_out[(size_t)tok * 4 + (row - 256)] = v;
    }
}

kernel void m4_hc_up_mix_q8_mm64x32(
        device const float *xn      [[buffer(0)]],
        device const float *lo      [[buffer(1)]],
        device const char  *w_up_q8 [[buffer(2)]],
        device const float *w_up_sc [[buffer(3)]],
        device       float *cur_f32 [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        threadgroup  char  *shmem   [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NR1 = 32, NK = 32, NL0 = 2, NL1 = 4;
    threadgroup half *sa = (threadgroup half *)(shmem);
    threadgroup half *sb = (threadgroup half *)(shmem + NR0 * NK * sizeof(half));

    const int r0 = (int)tgpig.y * NR0;
    const int r1 = (int)tgpig.x * NR1;
    const short nr1 = ((int)T - r1 < NR1) ? (short)((int)T - r1) : (short)NR1;
    const short lr0 = (short)(tiitg / NL0);
    const short lr1 = ((short)(tiitg / NL1) < nr1) ? (short)(tiitg / NL1) : (short)(nr1 - 1);
    const short il0 = (short)(tiitg % NL0);

    const short sx_a_base = 2 * il0;
    const short sy_a      = lr0 / 8;
    const short lx_a      = lr0 % 8;
    const short ib_b      = 4 * (short)(tiitg % NL1) + (short)(tiitg / NL1) / 8;
    const short ly_b      = (short)(tiitg / NL1) % 8;
    const short iy        = 8 * (short)(tiitg % NL1);

    float mix_reg[16];
    #pragma unroll
    for (int m = 0; m < 16; m++) mix_reg[m] = 0.0f;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];

    for (int h = 0; h < 4; h++) {
        simdgroup_float8x8 mc[8];
        #pragma unroll
        for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

        device const char  *x = w_up_q8 + (size_t)(h * 2048 + r0 + lr0) * 256 + 16 * il0;
        device const float *y = lo + (size_t)(r1 + lr1) * 256 + iy;

        for (int loop_k = 0; loop_k < 256; loop_k += NK) {
            device const char4 *q4 = (device const char4 *)x;
            half4x4 temp_a = half4x4(half4(q4[0]), half4(q4[1]), half4(q4[2]), half4(q4[3]));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (short i = 0; i < 16; i++) {
                const short sx = sx_a_base + (i >> 3);
                const short ly = i & 7;
                const short ib = 8 * sx + sy_a;
                *(sa + 64 * ib + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
            }
            device const float4 *y4 = (device const float4 *)y;
            *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = half4(y4[0]);
            *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = half4(y4[1]);

            x += NK;
            y += NK;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *lsma = sa + 4 * 64 * (sgitg & 1);
            threadgroup const half *lsmb = sb + 2 * 64 * (sgitg >> 1);
            #pragma unroll
            for (short ik = 0; ik < NK / 8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
                lsma += 8 * 64;
                lsmb += 4 * 64;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *temp_str = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + 16 * (sgitg >> 1) * NR0;
        #pragma unroll
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8 * (i & 3) + 8 * NR0 * (i >> 2), NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float *base_str = (threadgroup float *)shmem;
        #pragma unroll
        for (int m = 0; m < 16; m++) {
            int idx = (int)tiitg + m * 128;
            int j   = idx >> 6;
            int col = idx & 63;
            if (j < (int)nr1) {
                float g = base_str[idx] * w_up_sc[h * 2048 + r0 + col];
                mix_reg[m] += xn[((size_t)(r1 + j) * 4 + h) * 2048 + (r0 + col)] / (1.0f + exp(-g));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int m = 0; m < 16; m++) {
        int idx = (int)tiitg + m * 128;
        int j   = idx >> 6;
        int col = idx & 63;
        if (j < (int)nr1) {
            cur_f32[(size_t)(r1 + j) * 2048 + (r0 + col)] = mix_reg[m] * 0.25f;
        }
    }
}

#ifdef Q4_HAS_TENSOR
// Metal 4 NAX mHC Down (260x8192) & Up+Mix (4x2048x256)
template<int NRA, typename XT>
kernel void m4_hc_down_q8_tile(
        device const XT    *xn      [[buffer(0)]],
        device const char  *w_di_q8 [[buffer(1)]],
        device const float *w_di_sc [[buffer(2)]],
        device       float *lo_out  [[buffer(3)]],
        device       float *inj_out [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        threadgroup  char  *shmem   [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    // The 96-row tile covers all 260 outputs, including the four
    // injection values, in three groups. Preserve the accumulation order.
    constexpr int NRB = 64, NK = 32;
    const int ra = (int)tgpig.y * NRA;
    const int rb = (int)tgpig.x * NRB;
    const int tileM = min(NRA, 260 - ra);
    const int tileN = min(NRB, (int)T - rb);

    threadgroup half *sa = (threadgroup half *)(shmem);
    const int row    = (int)(tiitg >> 1);
    const int k_base = (int)(tiitg & 1) * 16;
    device XT *ptrB = const_cast<device XT *>(xn);

    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(8192, (int)T), array<int, 2>({1, 8192}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (int loop_k = 0; loop_k < 8192; loop_k += NK) {
        #pragma unroll
        for (int r = row; r < NRA; r += 64) {
            // Reuse the last valid row for padding. tileM excludes it from writes.
            const size_t off = (size_t)min(ra + r, 259) * 8192 + loop_k + k_base;
            device const char4 *q4 = (device const char4 *)(w_di_q8 + off);
            threadgroup half4 *sa4 = (threadgroup half4 *)(sa + r * NK + k_base);
            sa4[0] = half4(q4[0]); sa4[1] = half4(q4[1]); sa4[2] = half4(q4[2]); sa4[3] = half4(q4[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor(ptrB + (size_t)rb * 8192 + loop_k, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, 8192}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sc = (threadgroup float *)(shmem);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NRA, NRB));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = (int)tiitg; idx < tileN * tileM; idx += 128) {
        int j   = idx / tileM;
        int col = idx % tileM;
        int r   = ra + col;
        int tok = rb + j;
        float v = sc[j * NRA + col] * (w_di_sc[r] * 0.25f);
        if (r < 256) lo_out[(size_t)tok * 256 + r] = v / (1.0f + exp(-v));
        else         inj_out[(size_t)tok * 4 + (r - 256)] = v;
    }
}

template [[host_name("m4_hc_down_q8_nax")]]
kernel void m4_hc_down_q8_tile<64, float>(device const float *, device const char *, device const float *,
                                device float *, device float *, constant uint &, threadgroup char *, uint2, ushort);
template [[host_name("m4_hc_down_q8_wide")]]
kernel void m4_hc_down_q8_tile<96, float>(device const float *, device const char *, device const float *,
                                device float *, device float *, constant uint &, threadgroup char *, uint2, ushort);
// FP16 normalized streams (the M3U layout): half the xn traffic of the mix, read here and by the up + mix tile.
template [[host_name("m4_hc_down_q8_nax_xh")]]
kernel void m4_hc_down_q8_tile<64, half>(device const half *, device const char *, device const float *,
                                device float *, device float *, constant uint &, threadgroup char *, uint2, ushort);

template<bool Direct, typename XT>
kernel void m4_hc_up_mix_q8_tile(
        device const XT    *xn      [[buffer(0)]],
        device const float *lo      [[buffer(1)]],
        device const char  *w_up_q8 [[buffer(2)]],
        device const float *w_up_sc [[buffer(3)]],
        device       float *cur_f32 [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        threadgroup  char  *shmem   [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int NRA = 64, NRB = 64, NK = 32;
    const int ra = (int)tgpig.y * NRA;
    const int rb = (int)tgpig.x * NRB;
    const int tileN = min(NRB, (int)T - rb);

    threadgroup half *sa = (threadgroup half *)(shmem);
    const int row    = (int)(tiitg >> 1);
    const int k_base = (int)(tiitg & 1) * 16;
    device float *ptrB = const_cast<device float *>(lo);

    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(256, (int)T), array<int, 2>({1, 256}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto mix_tensor = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (uint i = 0; i < mix_tensor.get_capacity(); ++i)
        if (mix_tensor.is_valid_element(i)) mix_tensor[i] = 0.0f;
    float mix_reg[32];
    #pragma unroll
    for (int m = 0; m < 32; m++) mix_reg[m] = 0.0f;

    for (int h = 0; h < 4; h++) {
        auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
        #pragma unroll
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        device const char *wrow = w_up_q8 + (size_t)(h * 2048 + ra + row) * 256;
        for (int loop_k = 0; loop_k < 256; loop_k += NK) {
            device const char4 *q4 = (device const char4 *)(wrow + loop_k + k_base);
            threadgroup half4 *sa4 = (threadgroup half4 *)(sa + row * NK + k_base);
            sa4[0] = half4(q4[0]); sa4[1] = half4(q4[1]); sa4[2] = half4(q4[2]); sa4[3] = half4(q4[3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tBv = tensor(ptrB + (size_t)rb * 256 + loop_k, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, 256}));
            mm.run(tBv, tA, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (Direct) {
            // Each group uses the same coordinate layout for all four streams.
            // Accumulate the gated result without staging each product in SRAM.
            #pragma unroll
            for (uint i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto idx = cT.get_multidimensional_index(i);
                int j = idx[1], col = ra + idx[0];
                if (j >= tileN) continue;
                float g = cT[i] * w_up_sc[h * 2048 + col];
                mix_tensor[i] += float(xn[((size_t)(rb + j) * 4 + h) * 2048 + col]) / (1.0f + exp(-g));
                if (h == 3) cur_f32[(size_t)(rb + j) * 2048 + col] = mix_tensor[i] * 0.25f;
            }
        } else {
            threadgroup float *sc = (threadgroup float *)(shmem);
            auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NRA, NRB));
            cT.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int m = 0; m < 32; m++) {
                int idx = (int)tiitg + m * 128;
                int j   = idx >> 6;
                int col = idx & 63;
                if (j < tileN) {
                    float g = sc[idx] * w_up_sc[h * 2048 + ra + col];
                    mix_reg[m] += float(xn[((size_t)(rb + j) * 4 + h) * 2048 + (ra + col)]) / (1.0f + exp(-g));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (Direct) return;
    #pragma unroll
    for (int m = 0; m < 32; m++) {
        int idx = (int)tiitg + m * 128;
        int j   = idx >> 6;
        int col = idx & 63;
        if (j < tileN) {
            cur_f32[(size_t)(rb + j) * 2048 + (ra + col)] = mix_reg[m] * 0.25f;
        }
    }
}
template [[host_name("m4_hc_up_mix_q8_nax")]]
kernel void m4_hc_up_mix_q8_tile<false, float>(device const float *, device const float *, device const char *,
                                      device const float *, device float *, constant uint &, threadgroup char *, uint2, ushort);
template [[host_name("m4_hc_up_mix_q8_wide")]]
kernel void m4_hc_up_mix_q8_tile<true, float>(device const float *, device const float *, device const char *,
                                      device const float *, device float *, constant uint &, threadgroup char *, uint2, ushort);
template [[host_name("m4_hc_up_mix_q8_nax_xh")]]
kernel void m4_hc_up_mix_q8_tile<false, half>(device const half *, device const float *, device const char *,
                                      device const float *, device float *, constant uint &, threadgroup char *, uint2, ushort);
#endif // Q4_HAS_TENSOR

// 260-TG wide T=1 Q8 mHC down (1 SG = 32 lanes per row -> saturates all 60 M3U cores!)
kernel void m4_hc_down_q8_t1(
        device const float *xn      [[buffer(0)]],
        device const char  *w_di_q8 [[buffer(1)]],
        device const float *w_di_sc [[buffer(2)]],
        device       float *lo_out  [[buffer(3)]],
        device       float *inj_out [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        uint2 tgid                  [[threadgroup_position_in_grid]],
        uint2 lid                   [[thread_position_in_threadgroup]]) {
    (void)T;
    const uint row = tgid.x;
    if (row >= 260u) return;
    const uint lane = lid.x;
    device const char4  *W  = (device const char4 *)(w_di_q8 + (size_t)row * 8192);
    device const float4 *X4 = (device const float4 *)xn;

    float acc = 0.0f;
    for (uint k = lane; k < 2048u; k += 32u) acc += dot(float4(W[k]), X4[k]);
    float v = simd_sum(acc) * (w_di_sc[row] * 0.25f);
    if (lane == 0u) {
        if (row < 256u) lo_out[row] = v / (1.0f + exp(-v));
        else            inj_out[row - 256u] = v;
    }
}

// 260-TG wide T=2..8 Q8 mHC down (0 TG-mem, 0 barrier, reads w_di_q8 ONCE across all T tokens!)
kernel void m4_hc_down_q8_t8_vec(
        device const float *xn      [[buffer(0)]],
        device const char  *w_di_q8 [[buffer(1)]],
        device const float *w_di_sc [[buffer(2)]],
        device       float *lo_out  [[buffer(3)]],
        device       float *inj_out [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        uint2 tgid                  [[threadgroup_position_in_grid]],
        uint2 lid                   [[thread_position_in_threadgroup]]) {
    const uint row = tgid.x;
    if (row >= 260u) return;
    const uint lane = lid.x;
    device const char4 *W = (device const char4 *)(w_di_q8 + (size_t)row * 8192);
    device const float4 *x0 = (device const float4 *)(xn + 0 * 8192);
    device const float4 *x1 = (device const float4 *)(xn + min(1u, T - 1u) * 8192);
    device const float4 *x2 = (device const float4 *)(xn + min(2u, T - 1u) * 8192);
    device const float4 *x3 = (device const float4 *)(xn + min(3u, T - 1u) * 8192);
    device const float4 *x4 = (device const float4 *)(xn + min(4u, T - 1u) * 8192);
    device const float4 *x5 = (device const float4 *)(xn + min(5u, T - 1u) * 8192);
    device const float4 *x6 = (device const float4 *)(xn + min(6u, T - 1u) * 8192);
    device const float4 *x7 = (device const float4 *)(xn + min(7u, T - 1u) * 8192);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (uint k = lane; k < 2048u; k += 32u) {
        float4 wv = float4(W[k]);
        a0 += dot(wv, x0[k]); a1 += dot(wv, x1[k]); a2 += dot(wv, x2[k]); a3 += dot(wv, x3[k]);
        a4 += dot(wv, x4[k]); a5 += dot(wv, x5[k]); a6 += dot(wv, x6[k]); a7 += dot(wv, x7[k]);
    }
    const float sc = w_di_sc[row] * 0.25f;
    float v[8] = {
        simd_sum(a0) * sc, simd_sum(a1) * sc, simd_sum(a2) * sc, simd_sum(a3) * sc,
        simd_sum(a4) * sc, simd_sum(a5) * sc, simd_sum(a6) * sc, simd_sum(a7) * sc
    };
    if (lane == 0u) {
        for (uint t = 0; t < T; ++t) {
            if (row < 256u) lo_out[(size_t)t * 256u + row] = v[t] / (1.0f + exp(-v[t]));
            else            inj_out[(size_t)t * 4u + (row - 256u)] = v[t];
        }
    }
}

kernel void m4_hc_up_mix_q8_t1(
        device const float *xn      [[buffer(0)]],
        device const float *lo      [[buffer(1)]],
        device const char  *w_up_q8 [[buffer(2)]],
        device const float *w_up_sc [[buffer(3)]],
        device       float *cur_f32 [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        uint2 tgid                  [[threadgroup_position_in_grid]],
        uint2 lid                   [[thread_position_in_threadgroup]]) {
    (void)T;
    const uint tx = lid.x & 15u;
    const uint ty = lid.x >> 4;
    const uint d  = tgid.x * 8 + lid.y * 2 + ty;
    if (d >= 2048) return;
    device const float4 *L4 = (device const float4 *)lo;

    float mix = 0.0f;
    #pragma unroll
    for (uint h = 0; h < 4; h++) {
        uint row = h * 2048 + d;
        device const char4 *W = (device const char4 *)(w_up_q8 + (size_t)row * 256);
        float acc = 0.0f;
        for (uint k = tx; k < 64; k += 16) acc += dot(float4(W[k]), L4[k]);
        float g = reduce16(acc) * w_up_sc[row];
        if (tx == 0) mix += xn[h * 2048 + d] / (1.0f + exp(-g));
    }
    if (tx == 0) cur_f32[d] = mix * 0.25f;
}

// ============================================================================
// 1h-Q4_1. Compact Q4_1 (20B/32, interleaved pairs) mHC Down & Up+Mix Kernels!
//   Saves -124 MiB clean UBC & cuts mHC DRAM bandwidth by 37.5%!
// ============================================================================

template <short RT>
kernel void m4_hc_down_q41_mma(
        device const float      *xn       [[buffer(0)]],
        device const block_q4_1 *w_di_q41 [[buffer(1)]],
        device       float      *lo_out   [[buffer(2)]],
        device       float      *inj_out  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 16;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg); // {0, 2, 4, 6}
    const int i01 = (int)tgpig.x * 8;
    const int i11 = (int)tgpig.y * (8 * RT);
    const int r0_in = min(i01 + (int)fm, 259);

    device const block_q4_1 *row_blks = w_di_q41 + (size_t)r0_in * 256;
    device const float2 *y[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int rt_in = min(i11 + 8 * rt + (int)fn + e, (int)T - 1);
            y[rt][e] = (device const float2 *)(xn + (size_t)rt_in * 8192 + 8 * (fm >> 1) + 2 * (fm & 1));
        }
    }

    simdgroup_float8x8 mp[RT];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const int ib0 = (int)sgitg;
    half   dn = row_blks[ib0].d;
    half   mn = row_blks[ib0].m;
    uchar4 qn = *(device const uchar4 *)(row_blks[ib0].qs + 2 * fn);
    float2 b0n[RT][2], b1n[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0n[rt][e] = y[rt][e][ib0 * 16 + 0];
            b1n[rt][e] = y[rt][e][ib0 * 16 + 2];
        }
    }

    for (int ib = (int)sgitg; ib < 256; ib += NSG) {
        const half d = dn, m = mn;
        const uchar4 q4 = qn;
        float2 b0[RT][2], b1[RT][2];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0[rt][e] = b0n[rt][e];
                b1[rt][e] = b1n[rt][e];
            }
        }
        const int ibn = min(ib + NSG, 255);
        dn = row_blks[ibn].d;
        mn = row_blks[ibn].m;
        qn = *(device const uchar4 *)(row_blks[ibn].qs + 2 * fn);
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0n[rt][e] = y[rt][e][ibn * 16 + 0];
                b1n[rt][e] = y[rt][e][ibn * 16 + 2];
            }
        }
        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            const uchar2 qp = (s < 2) ? q4.xy : q4.zw;
            const uchar2 nib = (s & 1) ? (qp >> 4) : (qp & 0x0Fu);
            const half2 h = fma(half2(nib), d, m);
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;
            #pragma unroll
            for (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = (s >= 2) ? b1[rt][0] : b0[rt][0];
                const float2 v1 = (s >= 2) ? b1[rt][1] : b0[rt][1];
                mma_b_t mb;
                mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
                simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
            }
        }
    }

    threadgroup float red[NSG * RT * 64];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        red[(sgitg * RT + rt) * 64 + 2 * tiisg + 0] = mp[rt].thread_elements()[0];
        red[(sgitg * RT + rt) * 64 + 2 * tiisg + 1] = mp[rt].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short tid = sgitg * 32 + tiisg;
    if (tid < RT * 64) {
        float sum = 0.0f;
        #pragma unroll
        for (short sg = 0; sg < NSG; ++sg) sum += red[sg * (RT * 64) + tid];
        const short rt = tid / 64;
        const short l  = (tid % 64) / 2;
        const short e  = tid % 2;
        const int r0 = i01 + mma_lane_fm(l);
        const int r1 = i11 + 8 * rt + mma_lane_fn(l) + e;
        if (r0 < 260 && r1 < (int)T) {
            float v = sum * 0.25f;
            if (r0 < 256) lo_out[(size_t)r1 * 256 + r0] = v / (1.0f + exp(-v));
            else          inj_out[(size_t)r1 * 4 + (r0 - 256)] = v;
        }
    }
}

template <short RT>
kernel void m4_hc_up_mix_q41_mma(
        device const float      *xn       [[buffer(0)]],
        device const float      *lo       [[buffer(1)]],
        device const block_q4_1 *w_up_q41 [[buffer(2)]],
        device       float      *cur_f32  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int d0  = (int)tgpig.x * 8;
    const int i11 = (int)tgpig.y * (8 * RT);
    const int d_in = min(d0 + (int)fm, 2047);

    float2 b0_a[RT][2], b1_a[RT][2], b0_b[RT][2], b1_b[RT][2];
    #pragma unroll
    for (short rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            int rt_in = min(i11 + 8 * rt + (int)fn + e, (int)T - 1);
            device const float2 *yp = (device const float2 *)(lo + (size_t)rt_in * 256 + 8 * (fm >> 1) + 2 * (fm & 1));
            b0_a[rt][e] = yp[sgitg * 16 + 0];
            b1_a[rt][e] = yp[sgitg * 16 + 2];
            b0_b[rt][e] = yp[(sgitg + 4) * 16 + 0];
            b1_b[rt][e] = yp[(sgitg + 4) * 16 + 2];
        }
    }

    threadgroup float red[4 * NSG * RT * 64];
    const short tid = sgitg * 32 + tiisg;
    const bool is_out = (tid < RT * 64);
    const short out_rt = is_out ? (tid / 64) : 0;
    const short out_l  = is_out ? ((tid % 64) / 2) : 0;
    const short out_e  = is_out ? (tid % 2) : 0;
    const int out_d = d0 + mma_lane_fm(out_l);
    const int out_t = i11 + 8 * out_rt + mma_lane_fn(out_l) + out_e;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        device const block_q4_1 *row_blks = w_up_q41 + (size_t)(h * 2048 + d_in) * 8;
        simdgroup_float8x8 mp[RT];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);

        #pragma unroll
        for (short b = 0; b < 2; ++b) {
            device const block_q4_1 &blk = row_blks[sgitg + b * 4];
            const half d = blk.d;
            const half m = blk.m;
            const uchar4 q4 = *(device const uchar4 *)(blk.qs + 2 * fn);
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                const uchar2 qp = (s < 2) ? q4.xy : q4.zw;
                const uchar2 nib = (s & 1) ? (qp >> 4) : (qp & 0x0Fu);
                const half2 hf = fma(half2(nib), d, m);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = hf.x;
                ma.thread_elements()[1] = hf.y;
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = (b == 0) ? ((s >= 2) ? b1_a[rt][0] : b0_a[rt][0])
                                               : ((s >= 2) ? b1_b[rt][0] : b0_b[rt][0]);
                    const float2 v1 = (b == 0) ? ((s >= 2) ? b1_a[rt][1] : b0_a[rt][1])
                                               : ((s >= 2) ? b1_b[rt][1] : b0_b[rt][1]);
                    mma_b_t mb;
                    mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                    mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
                    simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                }
            }
        }

        const int hbase = h * (NSG * RT * 64);
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            red[hbase + (sgitg * RT + rt) * 64 + 2 * tiisg + 0] = mp[rt].thread_elements()[0];
            red[hbase + (sgitg * RT + rt) * 64 + 2 * tiisg + 1] = mp[rt].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_out && out_d < 2048 && out_t < (int)T) {
        float mix = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int hbase = h * (NSG * RT * 64);
            float g = red[hbase + 0 * (RT * 64) + tid] + red[hbase + 1 * (RT * 64) + tid]
                    + red[hbase + 2 * (RT * 64) + tid] + red[hbase + 3 * (RT * 64) + tid];
            mix += xn[((size_t)out_t * 4 + h) * 2048 + out_d] / (1.0f + exp(-g));
        }
        cur_f32[(size_t)out_t * 2048 + out_d] = mix * 0.25f;
    }
}

template [[host_name("m4_hc_down_q41_mma_rt1")]]   kernel void m4_hc_down_q41_mma<1>(device const float *, device const block_q4_1 *, device float *, device float *, constant uint &, uint2, ushort, ushort);
template [[host_name("m4_hc_down_q41_mma_rt2")]]   kernel void m4_hc_down_q41_mma<2>(device const float *, device const block_q4_1 *, device float *, device float *, constant uint &, uint2, ushort, ushort);
template [[host_name("m4_hc_up_mix_q41_mma_rt1")]] kernel void m4_hc_up_mix_q41_mma<1>(device const float *, device const float *, device const block_q4_1 *, device float *, constant uint &, uint2, ushort, ushort);
template [[host_name("m4_hc_up_mix_q41_mma_rt2")]] kernel void m4_hc_up_mix_q41_mma<2>(device const float *, device const float *, device const block_q4_1 *, device float *, constant uint &, uint2, ushort, ushort);

// Split-K=2 Q4_1 m4_hc_down_q41_mma_sk2 (65 active TGs x 8 SGs!) + fused m4_hc_up_mix_q41_mma_sk2!
kernel void m4_hc_down_q41_mma_sk2(
        device const float      *xn       [[buffer(0)]],
        device const block_q4_1 *w_di_q41 [[buffer(1)]],
        device       float      *lo_part  [[buffer(2)]], // [2, 8, 256] f32
        device       float      *inj_out  [[buffer(3)]], // [T, 4] f32
        constant     uint       &T        [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 8;
    const bool is_inj = (tgpig.x == 32u);
    const uint ks = tgpig.z;
    if (is_inj && ks != 0u) return;

    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * 8;
    const int r0_in = min(i01 + (int)fm, 259);

    device const block_q4_1 *row_blks = w_di_q41 + (size_t)r0_in * 256;
    device const float2 *y0 = (device const float2 *)(xn + (size_t)min((int)fn + 0, (int)T - 1) * 8192 + 8 * (fm >> 1) + 2 * (fm & 1));
    device const float2 *y1 = (device const float2 *)(xn + (size_t)min((int)fn + 1, (int)T - 1) * 8192 + 8 * (fm >> 1) + 2 * (fm & 1));

    simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const int ib_start = is_inj ? 0 : (int)(ks * 128u);
    const int ib_end   = is_inj ? 256 : (int)((ks + 1u) * 128u);

    for (int ib = ib_start + (int)sgitg; ib < ib_end; ib += NSG) {
        device const block_q4_1 &blk = row_blks[ib];
        const half d = blk.d;
        const half m = blk.m;
        const uchar4 q4 = *(device const uchar4 *)(blk.qs + 2 * fn);
        float2 b0_0 = y0[ib * 16 + 0], b1_0 = y0[ib * 16 + 2];
        float2 b0_1 = y1[ib * 16 + 0], b1_1 = y1[ib * 16 + 2];
        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            const uchar2 qp = (s < 2) ? q4.xy : q4.zw;
            const uchar2 nib = (s & 1) ? (qp >> 4) : (qp & 0x0Fu);
            const half2 h = fma(half2(nib), d, m);
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;
            const float2 v0 = (s >= 2) ? b1_0 : b0_0;
            const float2 v1 = (s >= 2) ? b1_1 : b0_1;
            mma_b_t mb;
            mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
            mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
            simdgroup_multiply_accumulate(mp, ma, mb, mp);
        }
    }

    threadgroup float red[NSG * 64];
    red[sgitg * 64 + 2 * tiisg + 0] = mp.thread_elements()[0];
    red[sgitg * 64 + 2 * tiisg + 1] = mp.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short tid = sgitg * 32 + tiisg;
    if (tid < 64) {
        float sum = 0.0f;
        #pragma unroll
        for (short sg = 0; sg < NSG; ++sg) sum += red[sg * 64 + tid];
        const short l = tid / 2;
        const short e = tid % 2;
        const int r0 = i01 + mma_lane_fm(l);
        const int r1 = mma_lane_fn(l) + e;
        if (r0 < 260 && r1 < (int)T) {
            if (is_inj) inj_out[(size_t)r1 * 4 + (r0 - 256)] = sum * 0.25f;
            else        lo_part[(size_t)(ks * 8u + (uint)r1) * 256 + r0] = sum;
        }
    }
}

kernel void m4_hc_up_mix_q41_mma_sk2(
        device const float      *xn       [[buffer(0)]],
        device const float      *lo_part  [[buffer(1)]], // [2, 8, 256] f32
        device const block_q4_1 *w_up_q41 [[buffer(2)]],
        device       float      *cur_f32  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int d0   = (int)tgpig.x * 8;
    const int d_in = min(d0 + (int)fm, 2047);
    const int col_off = 8 * (fm >> 1) + 2 * (fm & 1);

    float2 b0_a[2], b1_a[2], b0_b[2], b1_b[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        int rt_in = min((int)fn + e, (int)T - 1);
        device const float2 *yp0 = (device const float2 *)(lo_part + (size_t)rt_in * 256 + col_off);
        device const float2 *yp1 = (device const float2 *)(lo_part + (size_t)(8 + rt_in) * 256 + col_off);
        float2 v;
        v = (yp0[sgitg * 16 + 0] + yp1[sgitg * 16 + 0]) * 0.25f;         b0_a[e] = v / (1.0f + exp(-v));
        v = (yp0[sgitg * 16 + 2] + yp1[sgitg * 16 + 2]) * 0.25f;         b1_a[e] = v / (1.0f + exp(-v));
        v = (yp0[(sgitg + 4) * 16 + 0] + yp1[(sgitg + 4) * 16 + 0]) * 0.25f; b0_b[e] = v / (1.0f + exp(-v));
        v = (yp0[(sgitg + 4) * 16 + 2] + yp1[(sgitg + 4) * 16 + 2]) * 0.25f; b1_b[e] = v / (1.0f + exp(-v));
    }

    threadgroup float red[4 * NSG * 64];
    const short tid = sgitg * 32 + tiisg;
    const bool is_out = (tid < 64);
    const short out_l = is_out ? (tid / 2) : 0;
    const short out_e = is_out ? (tid % 2) : 0;
    const int out_d = d0 + mma_lane_fm(out_l);
    const int out_t = mma_lane_fn(out_l) + out_e;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        device const block_q4_1 *row_blks = w_up_q41 + (size_t)(h * 2048 + d_in) * 8;
        simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
        #pragma unroll
        for (short b = 0; b < 2; ++b) {
            device const block_q4_1 &blk = row_blks[sgitg + b * 4];
            const half d = blk.d;
            const half m = blk.m;
            const uchar4 q4 = *(device const uchar4 *)(blk.qs + 2 * fn);
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                const uchar2 qp = (s < 2) ? q4.xy : q4.zw;
                const uchar2 nib = (s & 1) ? (qp >> 4) : (qp & 0x0Fu);
                const half2 hf = fma(half2(nib), d, m);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = hf.x;
                ma.thread_elements()[1] = hf.y;
                const float2 v0 = (b == 0) ? ((s >= 2) ? b1_a[0] : b0_a[0]) : ((s >= 2) ? b1_b[0] : b0_b[0]);
                const float2 v1 = (b == 0) ? ((s >= 2) ? b1_a[1] : b0_a[1]) : ((s >= 2) ? b1_b[1] : b0_b[1]);
                mma_b_t mb;
                mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
                simdgroup_multiply_accumulate(mp, ma, mb, mp);
            }
        }
        const int hbase = h * (NSG * 64);
        red[hbase + sgitg * 64 + 2 * tiisg + 0] = mp.thread_elements()[0];
        red[hbase + sgitg * 64 + 2 * tiisg + 1] = mp.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_out && out_d < 2048 && out_t < (int)T) {
        float mix = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int hbase = h * (NSG * 64);
            float g = red[hbase + 0 * 64 + tid] + red[hbase + 1 * 64 + tid]
                    + red[hbase + 2 * 64 + tid] + red[hbase + 3 * 64 + tid];
            mix += xn[((size_t)out_t * 4 + h) * 2048 + out_d] / (1.0f + exp(-g));
        }
        cur_f32[(size_t)out_t * 2048 + out_d] = mix * 0.25f;
    }
}

kernel void m4_hc_down_q41_mm64x32(
        device const float      *xn       [[buffer(0)]],
        device const block_q4_1 *w_di_q41 [[buffer(1)]],
        device       float      *lo_out   [[buffer(2)]],
        device       float      *inj_out  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        threadgroup  char       *shmem    [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NR1 = 32, NK = 32, NL0 = 2, NL1 = 4;
    threadgroup half *sa = (threadgroup half *)(shmem);
    threadgroup half *sb = (threadgroup half *)(shmem + NR0 * NK * sizeof(half));

    const int r0 = (int)tgpig.y * NR0;
    const int r1 = (int)tgpig.x * NR1;
    const short nr0 = (260 - r0 < NR0) ? (short)(260 - r0) : (short)NR0;
    const short nr1 = ((int)T - r1 < NR1) ? (short)((int)T - r1) : (short)NR1;
    const short lr0 = ((short)(tiitg / NL0) < nr0) ? (short)(tiitg / NL0) : (short)(nr0 - 1);
    const short lr1 = ((short)(tiitg / NL1) < nr1) ? (short)(tiitg / NL1) : (short)(nr1 - 1);
    const short il0 = (short)(tiitg % NL0);

    device const block_q4_1 *x_blks = w_di_q41 + (size_t)(r0 + lr0) * 256;
    device const float *y = xn + (size_t)(r1 + lr1) * 8192 + 8 * (short)(tiitg % NL1);

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const short sx_a_base = 2 * il0;
    const short sy_a      = (short)(tiitg / NL0) / 8;
    const short lx_a      = (short)(tiitg / NL0) % 8;
    const short ib_b      = 4 * (short)(tiitg % NL1) + (short)(tiitg / NL1) / 8;
    const short ly_b      = (short)(tiitg / NL1) % 8;

    for (int ib = 0; ib < 256; ib++) {
        device const block_q4_1 &blk = x_blks[ib];
        const half d = blk.d, m = blk.m;
        device const uchar4 *qs4 = (device const uchar4 *)(blk.qs + 8 * il0);
        const uchar4 b0 = qs4[0], b1 = qs4[1];
        half4x4 temp_a = half4x4(
            fma(half4(b0.x & 0xFu, b0.x >> 4, b0.y & 0xFu, b0.y >> 4), d, m),
            fma(half4(b0.z & 0xFu, b0.z >> 4, b0.w & 0xFu, b0.w >> 4), d, m),
            fma(half4(b1.x & 0xFu, b1.x >> 4, b1.y & 0xFu, b1.y >> 4), d, m),
            fma(half4(b1.z & 0xFu, b1.z >> 4, b1.w & 0xFu, b1.w >> 4), d, m)
        );

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (short i = 0; i < 16; i++) {
            const short sx = sx_a_base + (i >> 3);
            const short ly = i & 7;
            const short ib_s = 8 * sx + sy_a;
            *(sa + 64 * ib_s + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
        }
        device const float4 *y4 = (device const float4 *)y;
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = half4(y4[0]);
        *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = half4(y4[1]);
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + 4 * 64 * (sgitg & 1);
        threadgroup const half *lsmb = sb + 2 * 64 * (sgitg >> 1);
        #pragma unroll
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *temp_str = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + 16 * (sgitg >> 1) * NR0;
    #pragma unroll
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], temp_str + 8 * (i & 3) + 8 * NR0 * (i >> 2), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float *base_str = (threadgroup float *)shmem;
    for (int idx = (int)tiitg; idx < (int)nr1 * (int)nr0; idx += 128) {
        int j   = idx / nr0;
        int col = idx % nr0;
        int row = r0 + col;
        int tok = r1 + j;
        float v = base_str[j * NR0 + col] * 0.25f;
        if (row < 256) lo_out[(size_t)tok * 256 + row] = v / (1.0f + exp(-v));
        else           inj_out[(size_t)tok * 4 + (row - 256)] = v;
    }
}

kernel void m4_hc_up_mix_q41_mm64x32(
        device const float      *xn       [[buffer(0)]],
        device const float      *lo       [[buffer(1)]],
        device const block_q4_1 *w_up_q41 [[buffer(2)]],
        device       float      *cur_f32  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        threadgroup  char       *shmem    [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NR1 = 32, NK = 32, NL0 = 2, NL1 = 4;
    threadgroup half *sa = (threadgroup half *)(shmem);
    threadgroup half *sb = (threadgroup half *)(shmem + NR0 * NK * sizeof(half));

    const int r0 = (int)tgpig.y * NR0;
    const int r1 = (int)tgpig.x * NR1;
    const short nr1 = ((int)T - r1 < NR1) ? (short)((int)T - r1) : (short)NR1;
    const short lr0 = (short)(tiitg / NL0);
    const short lr1 = ((short)(tiitg / NL1) < nr1) ? (short)(tiitg / NL1) : (short)(nr1 - 1);
    const short il0 = (short)(tiitg % NL0);

    const short sx_a_base = 2 * il0;
    const short sy_a      = lr0 / 8;
    const short lx_a      = lr0 % 8;
    const short ib_b      = 4 * (short)(tiitg % NL1) + (short)(tiitg / NL1) / 8;
    const short ly_b      = (short)(tiitg / NL1) % 8;
    const short iy        = 8 * (short)(tiitg % NL1);

    float mix_reg[16];
    #pragma unroll
    for (int m = 0; m < 16; m++) mix_reg[m] = 0.0f;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];

    for (int h = 0; h < 4; h++) {
        simdgroup_float8x8 mc[8];
        #pragma unroll
        for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

        device const block_q4_1 *x_blks = w_up_q41 + (size_t)(h * 2048 + r0 + lr0) * 8;
        device const float *y = lo + (size_t)(r1 + lr1) * 256 + iy;

        for (int ib = 0; ib < 8; ib++) {
            device const block_q4_1 &blk = x_blks[ib];
            const half d = blk.d, m = blk.m;
            device const uchar4 *qs4 = (device const uchar4 *)(blk.qs + 8 * il0);
            const uchar4 b0 = qs4[0], b1 = qs4[1];
            half4x4 temp_a = half4x4(
                fma(half4(b0.x & 0xFu, b0.x >> 4, b0.y & 0xFu, b0.y >> 4), d, m),
                fma(half4(b0.z & 0xFu, b0.z >> 4, b0.w & 0xFu, b0.w >> 4), d, m),
                fma(half4(b1.x & 0xFu, b1.x >> 4, b1.y & 0xFu, b1.y >> 4), d, m),
                fma(half4(b1.z & 0xFu, b1.z >> 4, b1.w & 0xFu, b1.w >> 4), d, m)
            );

            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (short i = 0; i < 16; i++) {
                const short sx = sx_a_base + (i >> 3);
                const short ly = i & 7;
                const short ib_s = 8 * sx + sy_a;
                *(sa + 64 * ib_s + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
            }
            device const float4 *y4 = (device const float4 *)y;
            *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = half4(y4[0]);
            *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = half4(y4[1]);
            y += NK;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *lsma = sa + 4 * 64 * (sgitg & 1);
            threadgroup const half *lsmb = sb + 2 * 64 * (sgitg >> 1);
            #pragma unroll
            for (short ik = 0; ik < NK / 8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
                lsma += 8 * 64;
                lsmb += 4 * 64;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *temp_str = ((threadgroup float *)shmem) + 32 * (sgitg & 1) + 16 * (sgitg >> 1) * NR0;
        #pragma unroll
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8 * (i & 3) + 8 * NR0 * (i >> 2), NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float *base_str = (threadgroup float *)shmem;
        #pragma unroll
        for (int m = 0; m < 16; m++) {
            int idx = (int)tiitg + m * 128;
            int j   = idx >> 6;
            int col = idx & 63;
            if (j < (int)nr1) {
                float g = base_str[idx];
                mix_reg[m] += xn[((size_t)(r1 + j) * 4 + h) * 2048 + (r0 + col)] / (1.0f + exp(-g));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int m = 0; m < 16; m++) {
        int idx = (int)tiitg + m * 128;
        int j   = idx >> 6;
        int col = idx & 63;
        if (j < (int)nr1) {
            cur_f32[(size_t)(r1 + j) * 2048 + (r0 + col)] = mix_reg[m] * 0.25f;
        }
    }
}

#ifdef Q4_HAS_TENSOR
kernel void m4_hc_down_q41_nax(
        device const float      *xn       [[buffer(0)]],
        device const block_q4_1 *w_di_q41 [[buffer(1)]],
        device       float      *lo_out   [[buffer(2)]],
        device       float      *inj_out  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        threadgroup  char       *shmem    [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int NRA = 64, NRB = 64, NK = 32;
    const int ra = (int)tgpig.y * NRA;
    const int rb = (int)tgpig.x * NRB;
    const int tileM = min(NRA, 260 - ra);
    const int tileN = min(NRB, (int)T - rb);

    threadgroup half *sa = (threadgroup half *)(shmem);
    const int row    = (int)(tiitg >> 1);
    const int half_b = (int)(tiitg & 1);
    const int k_base = half_b * 16;
    const bool row_ok = (ra + row < 260);
    device const block_q4_1 *wrow = w_di_q41 + (size_t)min(ra + row, 259) * 256;
    device float *ptrB = const_cast<device float *>(xn);

    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(8192, (int)T), array<int, 2>({1, 8192}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (int ib = 0; ib < 256; ib++) {
        threadgroup half4 *sa4 = (threadgroup half4 *)(sa + row * NK + k_base);
        if (row_ok) {
            device const block_q4_1 &blk = wrow[ib];
            const half d = blk.d, m = blk.m;
            device const uchar4 *qs4 = (device const uchar4 *)(blk.qs + half_b * 8);
            const uchar4 b0 = qs4[0], b1 = qs4[1];
            sa4[0] = fma(half4(b0.x & 0xFu, b0.x >> 4, b0.y & 0xFu, b0.y >> 4), d, m);
            sa4[1] = fma(half4(b0.z & 0xFu, b0.z >> 4, b0.w & 0xFu, b0.w >> 4), d, m);
            sa4[2] = fma(half4(b1.x & 0xFu, b1.x >> 4, b1.y & 0xFu, b1.y >> 4), d, m);
            sa4[3] = fma(half4(b1.z & 0xFu, b1.z >> 4, b1.w & 0xFu, b1.w >> 4), d, m);
        } else {
            sa4[0] = half4(0.0h); sa4[1] = half4(0.0h); sa4[2] = half4(0.0h); sa4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor(ptrB + (size_t)rb * 8192 + ib * NK, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, 8192}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sc = (threadgroup float *)(shmem);
    auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NRA, NRB));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = (int)tiitg; idx < tileN * tileM; idx += 128) {
        int j   = idx / tileM;
        int col = idx % tileM;
        int r   = ra + col;
        int tok = rb + j;
        float v = sc[j * NRA + col] * 0.25f;
        if (r < 256) lo_out[(size_t)tok * 256 + r] = v / (1.0f + exp(-v));
        else         inj_out[(size_t)tok * 4 + (r - 256)] = v;
    }
}

kernel void m4_hc_up_mix_q41_nax(
        device const float      *xn       [[buffer(0)]],
        device const float      *lo       [[buffer(1)]],
        device const block_q4_1 *w_up_q41 [[buffer(2)]],
        device       float      *cur_f32  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        threadgroup  char       *shmem    [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int NRA = 64, NRB = 64, NK = 32;
    const int ra = (int)tgpig.y * NRA;
    const int rb = (int)tgpig.x * NRB;
    const int tileN = min(NRB, (int)T - rb);

    threadgroup half *sa = (threadgroup half *)(shmem);
    const int row    = (int)(tiitg >> 1);
    const int half_b = (int)(tiitg & 1);
    const int k_base = half_b * 16;
    device float *ptrB = const_cast<device float *>(lo);

    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(256, (int)T), array<int, 2>({1, 256}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    float mix_reg[32];
    #pragma unroll
    for (int m = 0; m < 32; m++) mix_reg[m] = 0.0f;

    for (int h = 0; h < 4; h++) {
        auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
        #pragma unroll
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        device const block_q4_1 *wrow = w_up_q41 + (size_t)(h * 2048 + ra + row) * 8;
        for (int ib = 0; ib < 8; ib++) {
            device const block_q4_1 &blk = wrow[ib];
            const half d = blk.d, m = blk.m;
            device const uchar4 *qs4 = (device const uchar4 *)(blk.qs + half_b * 8);
            const uchar4 b0 = qs4[0], b1 = qs4[1];
            threadgroup half4 *sa4 = (threadgroup half4 *)(sa + row * NK + k_base);
            sa4[0] = fma(half4(b0.x & 0xFu, b0.x >> 4, b0.y & 0xFu, b0.y >> 4), d, m);
            sa4[1] = fma(half4(b0.z & 0xFu, b0.z >> 4, b0.w & 0xFu, b0.w >> 4), d, m);
            sa4[2] = fma(half4(b1.x & 0xFu, b1.x >> 4, b1.y & 0xFu, b1.y >> 4), d, m);
            sa4[3] = fma(half4(b1.z & 0xFu, b1.z >> 4, b1.w & 0xFu, b1.w >> 4), d, m);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tBv = tensor(ptrB + (size_t)rb * 256 + ib * NK, dextents<int32_t, 2>(NK, tileN), array<int, 2>({1, 256}));
            mm.run(tBv, tA, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float *sc = (threadgroup float *)(shmem);
        auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc, dextents<int32_t, 2>(NRA, NRB));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int m = 0; m < 32; m++) {
            int idx = (int)tiitg + m * 128;
            int j   = idx >> 6;
            int col = idx & 63;
            if (j < tileN) {
                float g = sc[idx];
                mix_reg[m] += xn[((size_t)(rb + j) * 4 + h) * 2048 + (ra + col)] / (1.0f + exp(-g));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int m = 0; m < 32; m++) {
        int idx = (int)tiitg + m * 128;
        int j   = idx >> 6;
        int col = idx & 63;
        if (j < tileN) {
            cur_f32[(size_t)(rb + j) * 2048 + (ra + col)] = mix_reg[m] * 0.25f;
        }
    }
}
#endif // Q4_HAS_TENSOR

// 260-TG wide T=1 Q4_1 mHC down (1 SG = 32 lanes per row -> saturates all 60 M3U cores!)
kernel void m4_hc_down_q41_t1(
        device const float      *xn       [[buffer(0)]],
        device const block_q4_1 *w_di_q41 [[buffer(1)]],
        device       float      *lo_out   [[buffer(2)]],
        device       float      *inj_out  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        uint2 tgid                        [[threadgroup_position_in_grid]],
        uint2 lid                         [[thread_position_in_threadgroup]]) {
    (void)T;
    const uint row = tgid.x;
    if (row >= 260u) return;
    const uint lane = lid.x;
    device const block_q4_1 *W = w_di_q41 + (size_t)row * 256;
    device const float4 *X4 = (device const float4 *)xn;

    float acc = 0.0f;
    for (uint ib = lane; ib < 256u; ib += 32u) {
        device const block_q4_1 &blk = W[ib];
        const float d = float(blk.d);
        const float m = float(blk.m);
        device const uchar4 *qs4 = (device const uchar4 *)blk.qs;
        float aq = 0.0f, ax = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 4; j++) {
            uchar4 b = qs4[j];
            float4 x0 = X4[ib * 8 + j * 2 + 0];
            float4 x1 = X4[ib * 8 + j * 2 + 1];
            float4 q0 = float4(b.x & 0xFu, b.x >> 4, b.y & 0xFu, b.y >> 4);
            float4 q1 = float4(b.z & 0xFu, b.z >> 4, b.w & 0xFu, b.w >> 4);
            aq += dot(q0, x0) + dot(q1, x1);
            ax += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        }
        acc += fma(d, aq, m * ax);
    }
    float v = simd_sum(acc) * 0.25f;
    if (lane == 0u) {
        if (row < 256u) lo_out[row] = v / (1.0f + exp(-v));
        else            inj_out[row - 256u] = v;
    }
}

// 260-TG wide T=2..8 Q4_1 mHC down (0 TG-mem, 0 barrier, reads w_di_q41 ONCE across all T tokens!)
kernel void m4_hc_down_q41_t8_vec(
        device const float      *xn       [[buffer(0)]],
        device const block_q4_1 *w_di_q41 [[buffer(1)]],
        device       float      *lo_out   [[buffer(2)]],
        device       float      *inj_out  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        uint2 tgid                        [[threadgroup_position_in_grid]],
        uint2 lid                         [[thread_position_in_threadgroup]]) {
    const uint row = tgid.x;
    if (row >= 260u) return;
    const uint lane = lid.x;
    device const block_q4_1 *W = w_di_q41 + (size_t)row * 256;
    device const float4 *X[8] = {
        (device const float4 *)(xn + 0 * 8192),
        (device const float4 *)(xn + min(1u, T - 1u) * 8192),
        (device const float4 *)(xn + min(2u, T - 1u) * 8192),
        (device const float4 *)(xn + min(3u, T - 1u) * 8192),
        (device const float4 *)(xn + min(4u, T - 1u) * 8192),
        (device const float4 *)(xn + min(5u, T - 1u) * 8192),
        (device const float4 *)(xn + min(6u, T - 1u) * 8192),
        (device const float4 *)(xn + min(7u, T - 1u) * 8192),
    };
    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    for (uint ib = lane; ib < 256u; ib += 32u) {
        device const block_q4_1 &blk = W[ib];
        const float d = float(blk.d);
        const float m = float(blk.m);
        device const uchar4 *qs4 = (device const uchar4 *)blk.qs;
        float4 q0[4], q1[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uchar4 b = qs4[j];
            q0[j] = float4(b.x & 0xFu, b.x >> 4, b.y & 0xFu, b.y >> 4);
            q1[j] = float4(b.z & 0xFu, b.z >> 4, b.w & 0xFu, b.w >> 4);
        }
        #pragma unroll
        for (uint t = 0; t < 8; ++t) {
            float aq = 0.0f, ax = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                float4 x0 = X[t][ib * 8 + j * 2 + 0];
                float4 x1 = X[t][ib * 8 + j * 2 + 1];
                aq += dot(q0[j], x0) + dot(q1[j], x1);
                ax += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            }
            acc[t] += fma(d, aq, m * ax);
        }
    }
    float v[8];
    #pragma unroll
    for (uint t = 0; t < 8; ++t) v[t] = simd_sum(acc[t]) * 0.25f;
    if (lane == 0u) {
        for (uint t = 0; t < T; ++t) {
            if (row < 256u) lo_out[(size_t)t * 256u + row] = v[t] / (1.0f + exp(-v[t]));
            else            inj_out[(size_t)t * 4u + (row - 256u)] = v[t];
        }
    }
}

kernel void m4_hc_up_mix_q41_t1(
        device const float      *xn       [[buffer(0)]],
        device const float      *lo       [[buffer(1)]],
        device const block_q4_1 *w_up_q41 [[buffer(2)]],
        device       float      *cur_f32  [[buffer(3)]],
        constant     uint       &T        [[buffer(4)]],
        uint2 tgid                        [[threadgroup_position_in_grid]],
        uint2 lid                         [[thread_position_in_threadgroup]]) {
    (void)T;
    const uint tx = lid.x & 15u;
    const uint ty = lid.x >> 4;
    const uint d_idx = tgid.x * 8 + lid.y * 2 + ty;
    if (d_idx >= 2048) return;
    const uint ib = tx >> 1;      // 0..7
    const uint hb = tx & 1u;      // 0..1 (16 elements per thread)
    device const float4 *L4 = (device const float4 *)(lo + ib * 32 + hb * 16);
    float4 x0 = L4[0], x1 = L4[1], x2 = L4[2], x3 = L4[3];
    float ax = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
             + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);

    float mix = 0.0f;
    #pragma unroll
    for (uint h = 0; h < 4; h++) {
        uint row = h * 2048 + d_idx;
        device const block_q4_1 &blk = w_up_q41[(size_t)row * 8 + ib];
        const float d = float(blk.d);
        const float m = float(blk.m);
        device const uchar4 *qs4 = (device const uchar4 *)(blk.qs + hb * 8);
        uchar4 b0 = qs4[0], b1 = qs4[1];
        float aq = dot(float4(b0.x & 0xFu, b0.x >> 4, b0.y & 0xFu, b0.y >> 4), x0)
                 + dot(float4(b0.z & 0xFu, b0.z >> 4, b0.w & 0xFu, b0.w >> 4), x1)
                 + dot(float4(b1.x & 0xFu, b1.x >> 4, b1.y & 0xFu, b1.y >> 4), x2)
                 + dot(float4(b1.z & 0xFu, b1.z >> 4, b1.w & 0xFu, b1.w >> 4), x3);
        float g = reduce16(fma(d, aq, m * ax));
        if (tx == 0) mix += xn[h * 2048 + d_idx] / (1.0f + exp(-g));
    }
    if (tx == 0) cur_f32[d_idx] = mix * 0.25f;
}

// ============================================================================
// 1i. GPU-Resident PLE blk.1 (Norm + Gate + Dilated Causal Conv1D + Rollback!)
//     Eliminates Layer-0 blocking wait & CPU std::vector allocs (-2.3 ms/cyc!)
// ============================================================================

struct PleArgs {
    uint32_t T;
    uint32_t save_snap;
    uint32_t n_keep;
};

// Grid: (4, T, 1), TG: (256, 1, 1) -> each thread processes 8 floats of D=2048!
kernel void ple_norm_gate_kernel(
        device const float *res_hc [[buffer(0)]], // [T, 8192]
        device const float *val_in [[buffer(1)]], // [T, 2048]
        device const float *key_in [[buffer(2)]], // [T, 8192]
        device const float *w_nk   [[buffer(3)]], // [8192]
        device const float *w_nq   [[buffer(4)]], // [8192]
        device const float *w_nc   [[buffer(5)]], // [8192]
        device       float *gated  [[buffer(6)]], // [T, 8192]
        device       float *normed [[buffer(7)]], // [T, 8192]
        constant     uint  &T      [[buffer(8)]],
        uint2 tgid                 [[threadgroup_position_in_grid]],
        uint2 lid2                 [[thread_position_in_threadgroup]]) {
    const uint h = tgid.x; // 0..3
    const uint t = tgid.y; // 0..T-1
    const uint lid = lid2.x; // 0..255
    if (h >= 4 || t >= T) return;

    const uint off = h * 2048;
    device const float4 *k4 = (device const float4 *)(key_in + (size_t)t * 8192 + off);
    device const float4 *q4 = (device const float4 *)(res_hc + (size_t)t * 8192 + off);
    device const float4 *wnk4 = (device const float4 *)(w_nk + off);
    device const float4 *wnq4 = (device const float4 *)(w_nq + off);

    float4 kv0 = k4[lid * 2 + 0], kv1 = k4[lid * 2 + 1];
    float4 qv0 = q4[lid * 2 + 0], qv1 = q4[lid * 2 + 1];

    float ssk = simd_sum(dot(kv0, kv0) + dot(kv1, kv1));
    float ssq = simd_sum(dot(qv0, qv0) + dot(qv1, qv1));
    threadgroup float sh_k[8], sh_q[8], sh_d[8];
    if ((lid & 31u) == 0) { sh_k[lid >> 5] = ssk; sh_q[lid >> 5] = ssq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ik = rsqrt((sh_k[0]+sh_k[1]+sh_k[2]+sh_k[3]+sh_k[4]+sh_k[5]+sh_k[6]+sh_k[7]) * (1.0f / 2048.0f) + 1e-6f);
    float iq = rsqrt((sh_q[0]+sh_q[1]+sh_q[2]+sh_q[3]+sh_q[4]+sh_q[5]+sh_q[6]+sh_q[7]) * (1.0f / 2048.0f) + 1e-6f);

    float4 kn0 = kv0 * ik * wnk4[lid * 2 + 0];
    float4 kn1 = kv1 * ik * wnk4[lid * 2 + 1];
    float4 qn0 = qv0 * iq * wnq4[lid * 2 + 0];
    float4 qn1 = qv1 * iq * wnq4[lid * 2 + 1];

    float dp = simd_sum(dot(kn0, qn0) + dot(kn1, qn1));
    if ((lid & 31u) == 0) sh_d[lid >> 5] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = (sh_d[0]+sh_d[1]+sh_d[2]+sh_d[3]+sh_d[4]+sh_d[5]+sh_d[6]+sh_d[7]) * rsqrt(2048.0f);
    float mag = sqrt(max(fabs(s), 1e-6f));
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float g = 1.0f / (1.0f + exp(-(sgn * mag)));

    device const float4 *v4 = (device const float4 *)(val_in + (size_t)t * 2048);
    float4 gv0 = v4[lid * 2 + 0] * g;
    float4 gv1 = v4[lid * 2 + 1] * g;
    device float4 *g_dst = (device float4 *)(gated + (size_t)t * 8192 + off);
    g_dst[lid * 2 + 0] = gv0;
    g_dst[lid * 2 + 1] = gv1;

    float ssg = simd_sum(dot(gv0, gv0) + dot(gv1, gv1));
    if ((lid & 31u) == 0) sh_k[lid >> 5] = ssg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ig = rsqrt((sh_k[0]+sh_k[1]+sh_k[2]+sh_k[3]+sh_k[4]+sh_k[5]+sh_k[6]+sh_k[7]) * (1.0f / 2048.0f) + 1e-6f);

    device const float4 *wnc4 = (device const float4 *)(w_nc + off);
    device float4 *n_dst = (device float4 *)(normed + (size_t)t * 8192 + off);
    n_dst[lid * 2 + 0] = gv0 * ig * wnc4[lid * 2 + 0];
    n_dst[lid * 2 + 1] = gv1 * ig * wnc4[lid * 2 + 1];
}

// Grid: (8192 / 64, 1, 1), TG: (64, 1, 1)
// Dilated causal conv1d (kern=4, dil=3 -> hist=9) + residual add + history update + optional snap!
kernel void ple_conv_add_kernel(
        device       float *res_hc   [[buffer(0)]], // [T, 8192]
        device const float *gated    [[buffer(1)]], // [T, 8192]
        device const float *normed   [[buffer(2)]], // [T, 8192]
        device const half  *w_conv   [[buffer(3)]], // [8192, 4] f16
        device       float *hist     [[buffer(4)]], // [9, 8192]
        device       float *snap     [[buffer(5)]], // [9 + verification capacity, 8192]
        constant     PleArgs &a      [[buffer(6)]],
        uint gid                     [[thread_position_in_grid]]) {
    const uint c = gid;
    if (c >= 8192) return;

    float h[9];
    #pragma unroll
    for (uint i = 0; i < 9; i++) {
        h[i] = hist[(size_t)i * 8192 + c];
        if (a.save_snap) snap[(size_t)i * 8192 + c] = h[i];
    }

    device const half *wc = w_conv + (size_t)c * 4;
    const float w0 = float(wc[0]), w1 = float(wc[1]), w2 = float(wc[2]), w3 = float(wc[3]);

    for (uint t = 0; t < a.T; t++) {
        float x = normed[(size_t)t * 8192 + c];
        if (a.save_snap) snap[(size_t)(9 + t) * 8192 + c] = x;
        float acc = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x;
        float co  = acc / (1.0f + exp(-acc));
        res_hc[(size_t)t * 8192 + c] += gated[(size_t)t * 8192 + c] + co;
        h[0] = h[1]; h[1] = h[2]; h[2] = h[3];
        h[3] = h[4]; h[4] = h[5]; h[5] = h[6];
        h[6] = h[7]; h[7] = h[8]; h[8] = x;
    }

    #pragma unroll
    for (uint i = 0; i < 9; i++) hist[(size_t)i * 8192 + c] = h[i];
}

// Grid: (8192 / 64, 1, 1), TG: (64, 1, 1)
kernel void ple_hist_rollback_kernel(
        device const float *snap [[buffer(0)]], // [9 + verification capacity, 8192]
        device       float *hist [[buffer(1)]], // [9, 8192]
        constant     PleArgs &a  [[buffer(2)]],
        uint gid                 [[thread_position_in_grid]]) {
    const uint c = gid;
    if (c >= 8192) return;
    #pragma unroll
    for (uint i = 0; i < 9; i++) {
        hist[(size_t)i * 8192 + c] = snap[(size_t)(a.n_keep + i) * 8192 + c];
    }
}

// ============================================================================
// 2. Fused Shared Expert (ShExp): SwiGLU + Sigmoid Gate Multiply & mHC Combine
// ============================================================================

kernel void shexp_swiglu_kernel(
        device const float *gate_in [[buffer(0)]],
        device const float *up_in   [[buffer(1)]],
        device       float *act_out [[buffer(2)]],
        constant     uint  &N       [[buffer(3)]],
        uint gid                    [[thread_position_in_grid]]) {
    if (gid >= N) return;
    float g = gate_in[gid];
    act_out[gid] = (g / (1.0f + exp(-g))) * up_in[gid];
}

kernel void shexp_gate_scale_kernel(
        device const float *cur      [[buffer(0)]],
        device const float *w_gate   [[buffer(1)]],
        device       float *sh_out   [[buffer(2)]],
        constant     uint  &T        [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid2                   [[thread_position_in_threadgroup]]) {
    const uint lid = lid2.x;
    const uint t = tgid.y;
    if (t >= T) return;
    device const float4 *c4 = (device const float4 *)(cur + (size_t)t * 2048);
    device const float4 *w4 = (device const float4 *)w_gate;
    float s = dot(c4[lid], w4[lid]) + dot(c4[lid + 256], w4[lid + 256]);
    s = simd_sum(s);
    threadgroup float sh_sg[8];
    if ((lid & 31u) == 0) sh_sg[lid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = sh_sg[0]+sh_sg[1]+sh_sg[2]+sh_sg[3]+sh_sg[4]+sh_sg[5]+sh_sg[6]+sh_sg[7];
        sh_sg[0] = 1.0f / (1.0f + exp(-tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sh_sg[0];
    device float4 *o4 = (device float4 *)(sh_out + (size_t)t * 2048);
    o4[lid]       *= g;
    o4[lid + 256] *= g;
}

// Keep all four streams in registers between the expert residual update
// and the next attention RMSNorm. One group handles one prefill token.
kernel void mhc_combine_moe_sh_norm_f32(
        device       float  *res_hc  [[buffer(0)]],
        device const float  *moe_out [[buffer(1)]],
        device const float  *sh_out  [[buffer(2)]],
        device const float4 *inj     [[buffer(3)]],
        device const float  *weight  [[buffer(4)]],
        device       float  *xn      [[buffer(5)]],
        uint t                       [[threadgroup_position_in_grid]],
        uint tid                     [[thread_index_in_threadgroup]]) {
    device float *res = res_hc + t * 8192;
    device float *out = xn + t * 8192;
    const float4 gate = 2.0f / (1.0f + exp(-inj[t]));
    float4 row[8];
    float4 sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        const uint i = t * 2048 + d;
        const float v = moe_out[i] + sh_out[i];
        float4 a = {res[d], res[d + 2048], res[d + 4096], res[d + 6144]};
        // Round before the residual addition, as in the standalone kernel.
        volatile float4 delta = gate * v;
        a += delta;
        res[d]        = a.x;
        res[d + 2048] = a.y;
        res[d + 4096] = a.z;
        res[d + 6144] = a.w;
        row[k] = a;
        sum += a * a;
    }

    // Preserve the reduction order of hc_norm_and_down_q8 for each stream.
    threadgroup float4 partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float4 inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        const float4 a = row[k] * inv;
        out[d]        = a.x * weight[d];
        out[d + 2048] = a.y * weight[d + 2048];
        out[d + 4096] = a.z * weight[d + 4096];
        out[d + 6144] = a.w * weight[d + 6144];
    }
}

kernel void mhc_combine_moe_sh_f32_kernel(
        device       float *res_hc  [[buffer(0)]],
        device const float *moe_out [[buffer(1)]],
        device const float *sh_out  [[buffer(2)]],
        device const float *inj     [[buffer(3)]],
        constant     uint  &T       [[buffer(4)]],
        uint2 gid                   [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= 2048 || t >= T) return;
    float v = moe_out[(size_t)t * 2048 + d] + sh_out[(size_t)t * 2048 + d];
    device const float *ij = inj + (size_t)t * 4;
    device float *rh = res_hc + (size_t)t * 8192 + d;
    rh[0 * 2048] += v * (2.0f / (1.0f + exp(-ij[0])));
    rh[1 * 2048] += v * (2.0f / (1.0f + exp(-ij[1])));
    rh[2 * 2048] += v * (2.0f / (1.0f + exp(-ij[2])));
    rh[3 * 2048] += v * (2.0f / (1.0f + exp(-ij[3])));
}

// Zero-copy fused MoE (f32 [T, 2048]) + ANE ShExp (fp16 [2048, stride]) mHC combine
kernel void mhc_combine_moe_sh_ane_f16_kernel(
        device       float *res_hc  [[buffer(0)]],
        device const float *moe_out [[buffer(1)]],
        device const half  *sh_ane  [[buffer(2)]],
        device const float *inj     [[buffer(3)]],
        constant     uint  &T       [[buffer(4)]],
        constant     uint  &stride  [[buffer(5)]],
        uint2 gid                   [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= 2048 || t >= T) return;
    float v = moe_out[(size_t)t * 2048 + d] + float(sh_ane[(size_t)d * stride + t]);
    device const float *ij = inj + (size_t)t * 4;
    device float *rh = res_hc + (size_t)t * 8192 + d;
    rh[0 * 2048] += v * (2.0f / (1.0f + exp(-ij[0])));
    rh[1 * 2048] += v * (2.0f / (1.0f + exp(-ij[1])));
    rh[2 * 2048] += v * (2.0f / (1.0f + exp(-ij[2])));
    rh[3 * 2048] += v * (2.0f / (1.0f + exp(-ij[3])));
}

kernel void mhc_combine_single_f32_kernel(
        device       float *res_hc   [[buffer(0)]],
        device const float *attn_out [[buffer(1)]],
        device const float *inj      [[buffer(2)]],
        constant     uint  &T        [[buffer(3)]],
        uint2 gid                    [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= 2048 || t >= T) return;
    float v = attn_out[(size_t)t * 2048 + d];
    device const float *ij = inj + (size_t)t * 4;
    device float *rh = res_hc + (size_t)t * 8192 + d;
    rh[0 * 2048] += v * (2.0f / (1.0f + exp(-ij[0])));
    rh[1 * 2048] += v * (2.0f / (1.0f + exp(-ij[1])));
    rh[2 * 2048] += v * (2.0f / (1.0f + exp(-ij[2])));
    rh[3 * 2048] += v * (2.0f / (1.0f + exp(-ij[3])));
}

// 4-stream-parallel fused MoE+ShExp residual update + RMSNorm (grid=(4, T, 1), tg=(256, 1, 1)).
kernel void mhc_combine_moe_sh_norm4_f32(
        device       float *res_hc  [[buffer(0)]],
        device const float *moe_out [[buffer(1)]],
        device const float *sh_out  [[buffer(2)]],
        device const float *inj     [[buffer(3)]],
        device const float *weight  [[buffer(4)]],
        device       float *xn      [[buffer(5)]],
        uint2 tgid                  [[threadgroup_position_in_grid]],
        uint  tid                   [[thread_index_in_threadgroup]]) {
    const uint c = tgid.x;
    const uint t = tgid.y;
    const float gate = 2.0f / (1.0f + exp(-inj[t * 4 + c]));
    device float *res = res_hc + (size_t)t * 8192 + c * 2048;
    device float *out = xn     + (size_t)t * 8192 + c * 2048;
    device const float *wt = weight + c * 2048;
    device const float *mo = moe_out + (size_t)t * 2048;
    device const float *sh = sh_out  + (size_t)t * 2048;
    float row[8];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        const float v = mo[d] + sh[d];
        volatile float delta = v * gate;
        float a = res[d] + delta;
        res[d] = a;
        row[k] = a;
        sum += a * a;
    }
    threadgroup float partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        out[d] = (row[k] * inv) * wt[d];
    }
}

// 4-stream-parallel fused Attention residual update + RMSNorm (grid=(4, T, 1), tg=(256, 1, 1)).
kernel void mhc_combine_single_norm4_f32(
        device       float *res_hc   [[buffer(0)]],
        device const float *attn_out [[buffer(1)]],
        device const float *inj      [[buffer(2)]],
        device const float *weight   [[buffer(3)]],
        device       float *xn       [[buffer(4)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint c = tgid.x;
    const uint t = tgid.y;
    const float gate = 2.0f / (1.0f + exp(-inj[t * 4 + c]));
    device float *res = res_hc + (size_t)t * 8192 + c * 2048;
    device float *out = xn     + (size_t)t * 8192 + c * 2048;
    device const float *wt = weight + c * 2048;
    device const float *ao = attn_out + (size_t)t * 2048;
    float row[8];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        volatile float delta = ao[d] * gate;
        float a = res[d] + delta;
        res[d] = a;
        row[k] = a;
        sum += a * a;
    }
    threadgroup float partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        out[d] = (row[k] * inv) * wt[d];
    }
}

// 4-stream-parallel fused 8-expert MoE reduction + ShExp + residual update + RMSNorm
// Reads buf_moe_down_tmp [T, 8, 2048] directly, eliminating the separate moe_reduce8 pass & barrier!
kernel void mhc_combine_moe8_sh_norm4_f32(
        device       float *res_hc   [[buffer(0)]],
        device const float *down_tmp [[buffer(1)]],
        device const float *sh_out   [[buffer(2)]],
        device const float *inj      [[buffer(3)]],
        device const float *weight   [[buffer(4)]],
        device       float *xn       [[buffer(5)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint c = tgid.x;
    const uint t = tgid.y;
    const float gate = 2.0f / (1.0f + exp(-inj[t * 4 + c]));
    device float *res = res_hc + (size_t)t * 8192 + c * 2048;
    device float *out = xn     + (size_t)t * 8192 + c * 2048;
    device const float *wt = weight + c * 2048;
    device const float *dt = down_tmp + (size_t)t * 8 * 2048;
    device const float *sh = sh_out   + (size_t)t * 2048;
    float row[8];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        const float mo = ((dt[0 * 2048 + d] + dt[1 * 2048 + d]) + (dt[2 * 2048 + d] + dt[3 * 2048 + d]))
                       + ((dt[4 * 2048 + d] + dt[5 * 2048 + d]) + (dt[6 * 2048 + d] + dt[7 * 2048 + d]));
        const float v = mo + sh[d];
        volatile float delta = v * gate;
        float a = res[d] + delta;
        res[d] = a;
        row[k] = a;
        sum += a * a;
    }
    threadgroup float partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        out[d] = (row[k] * inv) * wt[d];
    }
}

// Direct head hc_up_and_mix writing row-major float [T_out, 2048] (eliminates fp16_to_f32 pass!)
kernel void hc_up_and_mix_f16_to_f32_kernel(
        device const float *xn       [[buffer(0)]],
        device const float *lo       [[buffer(1)]],
        device const half  *w_up     [[buffer(2)]],
        device       float *head_f32 [[buffer(3)]],
        constant     uint  &T        [[buffer(4)]],
        constant     uint  &t_off    [[buffer(5)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  lane                   [[thread_index_in_simdgroup]]) {
    const uint d = tgid.x;
    const uint t_out = tgid.y;
    const uint t = t_off + t_out;
    if (d >= 2048u || t >= T) return;
    device const float *l = lo + (size_t)t * 256;
    float mixed = 0.0f;
    for (uint h = 0; h < 4; h++) {
        uint row = h * 2048 + d;
        device const half *w = w_up + (size_t)row * 256;
        float g = 0.0f;
        for (uint k = lane * 2; k < 256; k += 64) {
            g += float(w[k + 0]) * l[k + 0] + float(w[k + 1]) * l[k + 1];
        }
        g = simd_sum(g);
        if (lane == 0) mixed += xn[(t * 4 + h) * 2048 + d] / (1.0f + exp(-g));
    }
    if (lane == 0) head_f32[(size_t)t_out * 2048 + d] = float(half(mixed * 0.25f));
}

struct MtpStepPrepArgs {
    uint step;
    uint do_eh;
    uint vocab_rows;
    uint total_vocab;
};

// 1-TG GPU MTP step bridge: fuses argmax_s2 + exact top-1/top-2 margin + next step's [4, 4096] eh_in!
kernel void mtp_step_prep_gpu_kernel(
        device const int32_t  *am_idx     [[buffer(0)]],
        device const float    *logits     [[buffer(1)]],
        device const float    *maxima     [[buffer(2)]],
        device const uint16_t *tok_embd   [[buffer(3)]],
        device const float    *res_hc     [[buffer(4)]],
        device const float    *w_enorm    [[buffer(5)]],
        device const float    *w_hnorm    [[buffer(6)]],
        device       float    *eh_in      [[buffer(7)]],
        device       int32_t  *out_toks   [[buffer(8)]],
        device       float    *out_margs  [[buffer(9)]],
        constant MtpStepPrepArgs &a       [[buffer(10)]],
        uint tid                          [[thread_index_in_threadgroup]]) {
    // 0. Fused argmax_s2 + exact top1/top2 across 8x256 (2048-TG fused) OR 256 (classic) partial maxima!
    threadgroup float   sh[256];
    threadgroup float   sh2[256];
    threadgroup int32_t shi[256];
    const bool fused_2048 = (a.total_vocab & 0x80000000u) != 0u;
    uint winner = 0u;
    if (fused_2048) {
        float   g_v  = maxima[tid];
        float   g_v2 = maxima[2048u + tid];
        int32_t g_i  = am_idx[tid];
        #pragma unroll
        for (uint sub = 1u; sub < 8u; ++sub) {
            float   sv  = maxima[sub * 256u + tid];
            float   sv2 = maxima[2048u + sub * 256u + tid];
            int32_t si  = am_idx[sub * 256u + tid];
            if (sv > g_v || (sv == g_v && si < g_i)) {
                g_v2 = max(g_v, sv2);
                g_v  = sv;
                g_i  = si;
            } else {
                g_v2 = max(g_v2, sv);
            }
        }
        sh[tid]  = g_v;
        sh2[tid] = g_v2;
        shi[tid] = g_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                float   rv  = sh[tid + s];
                float   rv2 = sh2[tid + s];
                int32_t ri  = shi[tid + s];
                if (rv > sh[tid] || (rv == sh[tid] && ri < shi[tid])) {
                    sh2[tid] = max(sh[tid], rv2);
                    sh[tid]  = rv;
                    shi[tid] = ri;
                } else {
                    sh2[tid] = max(sh2[tid], rv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        winner = (uint)shi[0];
        if (tid == 0) {
            out_toks[a.step]  = (int32_t)winner;
            out_margs[a.step] = (winner < a.vocab_rows) ? (sh[0] - sh2[0]) : 0.0f;
        }
    } else {
        float   g_v = maxima[tid];
        int32_t g_i = am_idx[tid];
        const float group_max = g_v;
        sh[tid]  = g_v;
        shi[tid] = g_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (sh[tid + s] > sh[tid] || (sh[tid + s] == sh[tid] && shi[tid + s] < shi[tid])) {
                    sh[tid]  = sh[tid + s];
                    shi[tid] = shi[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        winner = (uint)shi[0];
        const uint group  = (winner >> 8) & 255u;

        // 1. Exact top-1 minus runner-up margin matching M4DraftVocabulary::margin()
        float r_up = (tid != group) ? group_max : -1e30f;
        for (uint base = group * 256u; base < a.vocab_rows; base += 65536u) {
            uint j = base + tid;
            if (j < a.vocab_rows && j != winner) {
                r_up = max(r_up, logits[j]);
            }
        }
        sh[tid] = r_up;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) sh[tid] = max(sh[tid], sh[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            out_toks[a.step]  = (int32_t)winner;
            out_margs[a.step] = (winner < a.vocab_rows) ? (logits[winner] - sh[0]) : 0.0f;
        }
    }

    const uint real_vocab = a.total_vocab & 0x7FFFFFFFu;
    if (a.do_eh == 0 || winner >= real_vocab) return;

    // 2. RMSNorm BF16 token embedding [2048]
    device const uint16_t *eb = tok_embd + (size_t)winner * 2048;
    float ev[8];
    float sse = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        uint d = tid + k * 256;
        float v = as_type<float>(uint(eb[d]) << 16);
        ev[k] = v;
        sse += v * v;
    }
    sh[tid] = sse;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float ie = rsqrt(sh[0] / 2048.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. RMSNorm res_hc [8192]
    float ssh = 0.0f;
    for (uint i = tid; i < 8192; i += 256) {
        float h = res_hc[i];
        ssh += h * h;
    }
    sh[tid] = ssh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float ih = rsqrt(sh[0] / 8192.0f + 1e-6f);

    // 4. Write [4, 4096] eh_in: [e_norm(2048) | h_norm_c(2048)]
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        uint d = tid + k * 256;
        float e_out = ev[k] * ie * w_enorm[d];
        for (uint c = 0; c < 4; ++c) {
            uint idx = c * 2048 + d;
            eh_in[c * 4096 + d]        = e_out;
            eh_in[c * 4096 + 2048 + d] = res_hc[idx] * ih * w_hnorm[idx];
        }
    }
}

kernel void fp16_col_to_f32_row_kernel(
        device const half  *src    [[buffer(0)]],
        device       float *dst    [[buffer(1)]],
        constant     uint  &T      [[buffer(2)]],
        constant     uint  &stride [[buffer(3)]],
        uint2 gid                  [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= 2048 || t >= T) return;
    dst[(size_t)t * 2048 + d] = float(src[(size_t)d * stride + t]);
}

// Zero-copy GPU pack: f32 row-major [T_blk, 2048] -> ANE IOSurface fp16 [2048, stride] (with zero-pad up to pad_end)
kernel void f32_row_to_fp16_col_kernel(
        device const float *src     [[buffer(0)]],
        device       half  *dst     [[buffer(1)]],
        constant     uint  &T_blk   [[buffer(2)]],
        constant     uint  &pad_end [[buffer(3)]],
        constant     uint  &stride  [[buffer(4)]],
        uint2 gid                   [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= 2048 || t >= pad_end) return;
    dst[(size_t)d * stride + t] = (t < T_blk) ? half(src[(size_t)t * 2048 + d]) : half(0.0h);
}

inline void q4_add_ane_row(device float *res_hc, device const half *ane_out,
                            device const float *inj, uint stride, uint d, uint t) {
    float v = float(ane_out[(size_t)d * stride + t]);
    device const float *ij = inj + (size_t)t * 4;
    device float *rh = res_hc + (size_t)t * 8192 + d;
    rh[0 * 2048] += v * (2.0f / (1.0f + exp(-ij[0])));
    rh[1 * 2048] += v * (2.0f / (1.0f + exp(-ij[1])));
    rh[2 * 2048] += v * (2.0f / (1.0f + exp(-ij[2])));
    rh[3 * 2048] += v * (2.0f / (1.0f + exp(-ij[3])));
}

#ifdef Q4_HAS_TENSOR
// Independent registered ANE buffers. The encoder declares each resource
// and passes its GPU address. The grid's z dimension selects the block.
struct Q4PrefillSurface { device half4 *data; };

kernel void q4_pack_ane_blocks(
        device const float4 *rows [[buffer(0)]],
        constant Q4PrefillSurface *blocks [[buffer(1)]],
        constant uint2 &layout [[buffer(2)]],
        uint3 gid [[thread_position_in_grid]]) {
    const uint stride = layout.y / 4;
    device half4 *dst = blocks[gid.z].data;
    const uint t0 = gid.z * layout.x + gid.y * 4;
    half4 a[4];
    #pragma unroll
    for (uint r = 0; r < 4; ++r)
        a[r] = half4(rows[(t0 + r) * 512 + gid.x]);
    #pragma unroll
    for (uint d = 0; d < 4; ++d)
        dst[(gid.x * 4 + d) * stride + gid.y] = half4(a[0][d], a[1][d], a[2][d], a[3][d]);
}

kernel void q4_combine_ane_blocks(
        device float *residual [[buffer(0)]],
        constant Q4PrefillSurface *blocks [[buffer(1)]],
        constant uint2 &layout [[buffer(2)]],
        device const float *inject [[buffer(3)]],
        uint3 gid [[thread_position_in_grid]]) {
    const uint offset = gid.z * layout.x;
    q4_add_ane_row(residual + offset * 8192, (device const half *)blocks[gid.z].data,
                   inject + offset * 4, layout.y, gid.x, gid.y);
}
#endif

// Zero-copy fused GPU unpack + mHC single combine directly from ANE IOSurface fp16 [2048, stride] into res_hc [T_blk, 8192]
kernel void mhc_combine_single_ane_f16_kernel(
        device       float *res_hc  [[buffer(0)]],
        device const half  *ane_out [[buffer(1)]],
        device const float *inj     [[buffer(2)]],
        constant     uint  &T_blk   [[buffer(3)]],
        constant     uint  &stride  [[buffer(4)]],
        uint2 gid                   [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= 2048 || t >= T_blk) return;
    q4_add_ane_row(res_hc, ane_out, inj, stride, d, t);
}

// ============================================================================
// 3. Race-Free Register-Resident Fused Gated DeltaNet (GDN, 30 layers) + 0.4ms Rollback!
// ============================================================================

struct GdnArgs {
    uint32_t T;
    uint32_t layer_gdn_idx;
    uint32_t save_rollback;
    uint32_t n_keep;
};

kernel void gdn_conv1d_silu_kernel(
        device const float *qkvz_in    [[buffer(0)]],
        device const float *conv_w     [[buffer(1)]],
        device       float *conv_state [[buffer(2)]],
        device       float *conv_bak   [[buffer(3)]],
        device       float *conv_out   [[buffer(4)]],
        constant     GdnArgs &a        [[buffer(5)]],
        uint gid                       [[thread_position_in_grid]]) {
    const uint c = gid;
    if (c >= 8192) return;
    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];
    if (a.save_rollback) {
        conv_bak[c * 3 + 0] = s0;
        conv_bak[c * 3 + 1] = s1;
        conv_bak[c * 3 + 2] = s2;
    }
    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];
    for (uint t = 0; t < a.T; t++) {
        float x = qkvz_in[(size_t)t * 12288 + c];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        conv_out[(size_t)t * 8192 + c] = y / (1.0f + exp(-y));
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

// Parallel 2D (c, t) GDN Conv1d + SiLU for Large Prefill (T >= 32, !save_rollback)!
// Grid: (8192 / 64 = 128, T, 1), TG: (64, 1, 1) -> 100% coalesced across channels, zero serial loop!
kernel void gdn_conv1d_silu_parallel_kernel(
        device const float *qkvz_in    [[buffer(0)]],
        device const float *conv_w     [[buffer(1)]],
        device       float *conv_state [[buffer(2)]],
        device       float *conv_out   [[buffer(3)]],
        constant     GdnArgs &a        [[buffer(4)]],
        uint2 gid                      [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= 8192 || t >= a.T) return;

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    float x3 = qkvz_in[(size_t)t * 12288 + c];
    float x2 = (t >= 1) ? qkvz_in[(size_t)(t - 1) * 12288 + c] : conv_state[c * 3 + 2];
    float x1 = (t >= 2) ? qkvz_in[(size_t)(t - 2) * 12288 + c] : conv_state[c * 3 + (1 + t)];
    float x0 = (t >= 3) ? qkvz_in[(size_t)(t - 3) * 12288 + c] : conv_state[c * 3 + t];

    float y = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    conv_out[(size_t)t * 8192 + c] = y / (1.0f + exp(-y));
}

// Companion 1D state-update after gdn_conv1d_silu_parallel_kernel (T >= 3):
// Grid: (8192 / 64, 1, 1), TG: (64, 1, 1)
kernel void gdn_conv_update_state_kernel(
        device const float *qkvz_in    [[buffer(0)]],
        device       float *conv_state [[buffer(1)]],
        constant     GdnArgs &a        [[buffer(2)]],
        uint gid                       [[thread_position_in_grid]]) {
    const uint c = gid;
    if (c >= 8192 || a.T < 3) return;
    conv_state[c * 3 + 0] = qkvz_in[(size_t)(a.T - 3) * 12288 + c];
    conv_state[c * 3 + 1] = qkvz_in[(size_t)(a.T - 2) * 12288 + c];
    conv_state[c * 3 + 2] = qkvz_in[(size_t)(a.T - 1) * 12288 + c];
}

// Companion 1D conv1d state update + optional rollback backup for fused gdn_conv_recur_fused_kernel (T >= 1).
// Runs concurrently with gdn_norm_gate_inplace_kernel (0 extra barriers, 100% race-free).
kernel void gdn_conv_update_bak_kernel(
        device const float *qkvz_in    [[buffer(0)]],
        device       float *conv_state [[buffer(1)]],
        device       float *conv_bak   [[buffer(2)]],
        constant     GdnArgs &a        [[buffer(3)]],
        uint gid                       [[thread_position_in_grid]]) {
    const uint c = gid;
    if (c >= 8192) return;
    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];
    if (a.save_rollback) {
        conv_bak[c * 3 + 0] = s0;
        conv_bak[c * 3 + 1] = s1;
        conv_bak[c * 3 + 2] = s2;
    }
    if (a.T >= 3) {
        s0 = qkvz_in[(size_t)(a.T - 3) * 12288 + c];
        s1 = qkvz_in[(size_t)(a.T - 2) * 12288 + c];
        s2 = qkvz_in[(size_t)(a.T - 1) * 12288 + c];
    } else if (a.T == 2) {
        s0 = s2;
        s1 = qkvz_in[c];
        s2 = qkvz_in[(size_t)12288 + c];
    } else if (a.T == 1) {
        s0 = s1;
        s1 = s2;
        s2 = qkvz_in[c];
    }
    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

kernel void gdn_conv_rollback_kernel(
        device const float *conv_bak   [[buffer(0)]],
        device const float *qkv_saved  [[buffer(1)]],
        device       float *conv_state [[buffer(2)]],
        constant     GdnArgs &a        [[buffer(3)]],
        uint gid                       [[thread_position_in_grid]]) {
    const uint c = gid;
    if (c >= 8192) return;
    float s0 = conv_bak[c * 3 + 0];
    float s1 = conv_bak[c * 3 + 1];
    float s2 = conv_bak[c * 3 + 2];
    for (uint t = 0; t < a.n_keep; t++) {
        float x = qkv_saved[(size_t)t * 8192 + c];
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

kernel void gdn_save_qkv_kernel(
        device const float *qkvz_in   [[buffer(0)]],
        device       float *qkv_saved [[buffer(1)]],
        constant     uint  &T         [[buffer(2)]],
        uint2 gid                     [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= 8192 || t >= T) return;
    qkv_saved[(size_t)t * 8192 + c] = qkvz_in[(size_t)t * 12288 + c];
}

kernel void gdn_recur_norm_gate_kernel(
        device const float *conv_out   [[buffer(0)]],
        device const float *qkvz_in    [[buffer(1)]],
        device const float *ba_in      [[buffer(2)]],
        device const float *ssm_a      [[buffer(3)]],
        device const float *ssm_dt     [[buffer(4)]],
        device const float *ssm_norm   [[buffer(5)]],
        device const half  *rec_in     [[buffer(6)]],
        device       half  *rec_out    [[buffer(7)]],
        device       float *gdn_out    [[buffer(8)]],
        device       float *step_kvbg  [[buffer(9)]],
        constant     GdnArgs &a        [[buffer(10)]],
        uint2 tgid2                    [[threadgroup_position_in_grid]],
        uint2 lid                      [[thread_position_in_threadgroup]]) {
    const uint h       = tgid2.x;
    const uint dv_tile = tgid2.y;
    const uint kh_idx  = h & 15u;
    const uint lane    = lid.x;
    const uint ck      = lid.y;
    const uint tid     = ck * 32 + lane;
    const uint dv      = dv_tile * 32 + lane;
    const uint dk0     = ck * 32;

    const float neg_a   = ssm_a[h];
    const float dt_b    = ssm_dt[h];
    const float q_scale = rsqrt(128.0f);

    device const half  *S_src = rec_in  + (size_t)h * 16384;
    device       half  *S_dst = rec_out + (size_t)h * 16384;

    float s_reg[32];
    for (uint i = 0; i < 32; i++) s_reg[i] = float(S_src[(dk0 + i) * 128 + dv]);

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_v[32];
    threadgroup float sh_tmp[4][32];
    threadgroup float sh_out[4][32];
    threadgroup float sh_q2[4];
    threadgroup float sh_k2[4];
    threadgroup float sh_bg[2];

    for (uint t = 0; t < a.T; t++) {
        float qv = conv_out[(size_t)t * 8192 + kh_idx * 128 + tid];
        float kv = conv_out[(size_t)t * 8192 + 2048 + kh_idx * 128 + tid];
        float q2 = simd_sum(qv * qv);
        float k2 = simd_sum(kv * kv);
        if (lane == 0) { sh_q2[ck] = q2; sh_k2[ck] = k2; }
        if (tid == 0) {
            float b_raw = ba_in[(size_t)t * 64 + h];
            float a_raw = ba_in[(size_t)t * 64 + 32 + h];
            float beta  = 1.0f / (1.0f + exp(-b_raw));
            float x_sp  = a_raw + dt_b;
            float sp    = (x_sp > 20.0f) ? x_sp : log(1.0f + exp(x_sp));
            float g_exp = exp(clamp(sp * neg_a, -20.0f, 0.0f));
            sh_bg[0] = beta;
            sh_bg[1] = g_exp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_norm = rsqrt(sh_q2[0] + sh_q2[1] + sh_q2[2] + sh_q2[3] + 1e-6f) * q_scale;
        float k_norm = rsqrt(sh_k2[0] + sh_k2[1] + sh_k2[2] + sh_k2[3] + 1e-6f);
        float kh = kv * k_norm;
        sh_q[tid] = qv * q_norm;
        sh_k[tid] = kh;
        if (ck == 0) sh_v[lane] = conv_out[(size_t)t * 8192 + 4096 + h * 128 + dv];
        if (a.save_rollback && dv_tile == 0) {
            device float *sc = step_kvbg + ((size_t)t * 32 + h) * 258;
            sc[tid]       = kh;
            sc[128 + tid] = conv_out[(size_t)t * 8192 + 4096 + h * 128 + tid];
            if (tid == 0) { sc[256] = sh_bg[0]; sc[257] = sh_bg[1]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta  = sh_bg[0];
        const float g_exp = sh_bg[1];

        float p_kv = 0.0f;
        for (uint i = 0; i < 32; i += 4) {
            p_kv = fma(sh_k[dk0 + i + 0], s_reg[i + 0], p_kv);
            p_kv = fma(sh_k[dk0 + i + 1], s_reg[i + 1], p_kv);
            p_kv = fma(sh_k[dk0 + i + 2], s_reg[i + 2], p_kv);
            p_kv = fma(sh_k[dk0 + i + 3], s_reg[i + 3], p_kv);
        }
        sh_tmp[ck][lane] = p_kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = (sh_tmp[0][lane] + sh_tmp[1][lane] + sh_tmp[2][lane] + sh_tmp[3][lane]) * g_exp;
        float delta  = (sh_v[lane] - kv_mem) * beta;

        float p_o = 0.0f;
        for (uint i = 0; i < 32; i += 4) {
            float s0 = fma(s_reg[i + 0], g_exp, sh_k[dk0 + i + 0] * delta);
            float s1 = fma(s_reg[i + 1], g_exp, sh_k[dk0 + i + 1] * delta);
            float s2 = fma(s_reg[i + 2], g_exp, sh_k[dk0 + i + 2] * delta);
            float s3 = fma(s_reg[i + 3], g_exp, sh_k[dk0 + i + 3] * delta);
            s_reg[i + 0] = s0; s_reg[i + 1] = s1; s_reg[i + 2] = s2; s_reg[i + 3] = s3;
            p_o = fma(sh_q[dk0 + i + 0], s0, p_o);
            p_o = fma(sh_q[dk0 + i + 1], s1, p_o);
            p_o = fma(sh_q[dk0 + i + 2], s2, p_o);
            p_o = fma(sh_q[dk0 + i + 3], s3, p_o);
        }
        sh_out[ck][lane] = p_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ck == 0) {
            gdn_out[(size_t)t * 4096 + h * 128 + dv] = sh_out[0][lane] + sh_out[1][lane] + sh_out[2][lane] + sh_out[3][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 32; i++) S_dst[(dk0 + i) * 128 + dv] = half(s_reg[i]);
}

// Fused GDN Conv1d+SiLU + Decode Recurrence (bit-exact with gdn_conv1d_silu_kernel + gdn_recur_norm_gate_kernel):
// eliminates 30 full-GPU barriers and 30 buf_conv_out round-trips per verify cycle.
// conv_state is read-only here; gdn_conv_update_bak_kernel updates conv_state/conv_bak concurrently with gdn_norm_gate.
kernel void gdn_conv_recur_fused_kernel(
        device const float *qkvz_in    [[buffer(0)]],
        device const float *conv_w     [[buffer(1)]],
        device const float *conv_state [[buffer(2)]],
        device const float *ba_in      [[buffer(3)]],
        device const float *ssm_a      [[buffer(4)]],
        device const float *ssm_dt     [[buffer(5)]],
        device const half  *rec_in     [[buffer(6)]],
        device       half  *rec_out    [[buffer(7)]],
        device       float *gdn_out    [[buffer(8)]],
        device       float *step_kvbg  [[buffer(9)]],
        constant     GdnArgs &a        [[buffer(10)]],
        uint2 tgid2                    [[threadgroup_position_in_grid]],
        uint2 lid                      [[thread_position_in_threadgroup]]) {
    const uint h       = tgid2.x;
    const uint dv_tile = tgid2.y;
    const uint kh_idx  = h & 15u;
    const uint lane    = lid.x;
    const uint ck      = lid.y;
    const uint tid     = ck * 32 + lane;
    const uint dv      = dv_tile * 32 + lane;
    const uint dk0     = ck * 32;

    const float neg_a   = ssm_a[h];
    const float dt_b    = ssm_dt[h];
    const float q_scale = rsqrt(128.0f);

    const uint cq    = kh_idx * 128 + tid;
    const uint ck_ch = 2048 + kh_idx * 128 + tid;
    const uint cv    = 4096 + h * 128 + dv;

    float qs0 = conv_state[cq * 3 + 0], qs1 = conv_state[cq * 3 + 1], qs2 = conv_state[cq * 3 + 2];
    const float qw0 = conv_w[cq * 4 + 0], qw1 = conv_w[cq * 4 + 1], qw2 = conv_w[cq * 4 + 2], qw3 = conv_w[cq * 4 + 3];

    float ks0 = conv_state[ck_ch * 3 + 0], ks1 = conv_state[ck_ch * 3 + 1], ks2 = conv_state[ck_ch * 3 + 2];
    const float kw0 = conv_w[ck_ch * 4 + 0], kw1 = conv_w[ck_ch * 4 + 1], kw2 = conv_w[ck_ch * 4 + 2], kw3 = conv_w[ck_ch * 4 + 3];

    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    if (ck == 0) {
        vs0 = conv_state[cv * 3 + 0]; vs1 = conv_state[cv * 3 + 1]; vs2 = conv_state[cv * 3 + 2];
        vw0 = conv_w[cv * 4 + 0]; vw1 = conv_w[cv * 4 + 1]; vw2 = conv_w[cv * 4 + 2]; vw3 = conv_w[cv * 4 + 3];
    }

    device const half  *S_src = rec_in  + (size_t)h * 16384;
    device       half  *S_dst = rec_out + (size_t)h * 16384;

    float s_reg[32];
    for (uint i = 0; i < 32; i++) s_reg[i] = float(S_src[(dk0 + i) * 128 + dv]);

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_v[32];
    threadgroup float sh_tmp[4][32];
    threadgroup float sh_out[4][32];
    threadgroup float sh_q2[4];
    threadgroup float sh_k2[4];
    threadgroup float sh_bg[2];

    for (uint t = 0; t < a.T; t++) {
        const size_t qkv_base = (size_t)t * 12288;
        const float qx = qkvz_in[qkv_base + cq];
        const float qy = qw0 * qs0 + qw1 * qs1 + qw2 * qs2 + qw3 * qx;
        const float qv = qy / (1.0f + exp(-qy));
        qs0 = qs1; qs1 = qs2; qs2 = qx;

        const float kx = qkvz_in[qkv_base + ck_ch];
        const float ky = kw0 * ks0 + kw1 * ks1 + kw2 * ks2 + kw3 * kx;
        const float kv = ky / (1.0f + exp(-ky));
        ks0 = ks1; ks1 = ks2; ks2 = kx;

        if (ck == 0) {
            const float vx = qkvz_in[qkv_base + cv];
            const float vy = vw0 * vs0 + vw1 * vs1 + vw2 * vs2 + vw3 * vx;
            const float vv = vy / (1.0f + exp(-vy));
            vs0 = vs1; vs1 = vs2; vs2 = vx;
            sh_v[lane] = vv;
            if (a.save_rollback) {
                step_kvbg[((size_t)t * 32 + h) * 258 + 128 + dv] = vv;
            }
        }

        float q2 = simd_sum(qv * qv);
        float k2 = simd_sum(kv * kv);
        if (lane == 0) { sh_q2[ck] = q2; sh_k2[ck] = k2; }
        if (tid == 0) {
            float b_raw = ba_in[(size_t)t * 64 + h];
            float a_raw = ba_in[(size_t)t * 64 + 32 + h];
            float beta  = 1.0f / (1.0f + exp(-b_raw));
            float x_sp  = a_raw + dt_b;
            float sp    = (x_sp > 20.0f) ? x_sp : log(1.0f + exp(x_sp));
            float g_exp = exp(clamp(sp * neg_a, -20.0f, 0.0f));
            sh_bg[0] = beta;
            sh_bg[1] = g_exp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_norm = rsqrt(sh_q2[0] + sh_q2[1] + sh_q2[2] + sh_q2[3] + 1e-6f) * q_scale;
        float k_norm = rsqrt(sh_k2[0] + sh_k2[1] + sh_k2[2] + sh_k2[3] + 1e-6f);
        float kh = kv * k_norm;
        sh_q[tid] = qv * q_norm;
        sh_k[tid] = kh;
        if (a.save_rollback && dv_tile == 0) {
            device float *sc = step_kvbg + ((size_t)t * 32 + h) * 258;
            sc[tid] = kh;
            if (tid == 0) { sc[256] = sh_bg[0]; sc[257] = sh_bg[1]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta  = sh_bg[0];
        const float g_exp = sh_bg[1];

        float p_kv = 0.0f;
        for (uint i = 0; i < 32; i += 4) {
            p_kv = fma(sh_k[dk0 + i + 0], s_reg[i + 0], p_kv);
            p_kv = fma(sh_k[dk0 + i + 1], s_reg[i + 1], p_kv);
            p_kv = fma(sh_k[dk0 + i + 2], s_reg[i + 2], p_kv);
            p_kv = fma(sh_k[dk0 + i + 3], s_reg[i + 3], p_kv);
        }
        sh_tmp[ck][lane] = p_kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = (sh_tmp[0][lane] + sh_tmp[1][lane] + sh_tmp[2][lane] + sh_tmp[3][lane]) * g_exp;
        float delta  = (sh_v[lane] - kv_mem) * beta;

        float p_o = 0.0f;
        for (uint i = 0; i < 32; i += 4) {
            float s0 = fma(s_reg[i + 0], g_exp, sh_k[dk0 + i + 0] * delta);
            float s1 = fma(s_reg[i + 1], g_exp, sh_k[dk0 + i + 1] * delta);
            float s2 = fma(s_reg[i + 2], g_exp, sh_k[dk0 + i + 2] * delta);
            float s3 = fma(s_reg[i + 3], g_exp, sh_k[dk0 + i + 3] * delta);
            s_reg[i + 0] = s0; s_reg[i + 1] = s1; s_reg[i + 2] = s2; s_reg[i + 3] = s3;
            p_o = fma(sh_q[dk0 + i + 0], s0, p_o);
            p_o = fma(sh_q[dk0 + i + 1], s1, p_o);
            p_o = fma(sh_q[dk0 + i + 2], s2, p_o);
            p_o = fma(sh_q[dk0 + i + 3], s3, p_o);
        }
        sh_out[ck][lane] = p_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ck == 0) {
            gdn_out[(size_t)t * 4096 + h * 128 + dv] = sh_out[0][lane] + sh_out[1][lane] + sh_out[2][lane] + sh_out[3][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 32; i++) S_dst[(dk0 + i) * 128 + dv] = half(s_reg[i]);
}

// 256-TG (32 heads x 8 dv_tiles) decode GDN recurrence for 60-80 core Ultra GPUs:
// doubles TG count (128 -> 256 TGs = 3.2 waves on 80c M5 Ultra) and halves s_reg[32 -> 16] per thread.
kernel void gdn_recur_norm_gate_w8_kernel(
        device const float *conv_out   [[buffer(0)]],
        device const float *qkvz_in    [[buffer(1)]],
        device const float *ba_in      [[buffer(2)]],
        device const float *ssm_a      [[buffer(3)]],
        device const float *ssm_dt     [[buffer(4)]],
        device const float *ssm_norm   [[buffer(5)]],
        device const half  *rec_in     [[buffer(6)]],
        device       half  *rec_out    [[buffer(7)]],
        device       float *gdn_out    [[buffer(8)]],
        device       float *step_kvbg  [[buffer(9)]],
        constant     GdnArgs &a        [[buffer(10)]],
        uint2 tgid2                    [[threadgroup_position_in_grid]],
        uint2 lid                      [[thread_position_in_threadgroup]],
        uint  tid                      [[thread_index_in_threadgroup]],
        uint  sg                       [[simdgroup_index_in_threadgroup]],
        uint  sl                       [[thread_index_in_simdgroup]]) {
    const uint h       = tgid2.x;
    const uint dv_tile = tgid2.y;
    const uint kh_idx  = h & 15u;
    const uint lane    = lid.x;   // 0..15 (dv lane)
    const uint ck      = lid.y;   // 0..7  (dk chunk of 16)
    const uint dv      = dv_tile * 16u + lane;
    const uint dk0     = ck * 16u;

    const float neg_a   = ssm_a[h];
    const float dt_b    = ssm_dt[h];
    const float q_scale = rsqrt(128.0f);

    device const half  *S_src = rec_in  + (size_t)h * 16384u;
    device       half  *S_dst = rec_out + (size_t)h * 16384u;

    float s_reg[16];
    for (uint i = 0; i < 16; i++) s_reg[i] = float(S_src[(dk0 + i) * 128u + dv]);

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_v[16];
    threadgroup float sh_tmp[8][16];
    threadgroup float sh_out[8][16];
    threadgroup float sh_q2[4];
    threadgroup float sh_k2[4];
    threadgroup float sh_bg[2];

    for (uint t = 0; t < a.T; t++) {
        float qv = conv_out[(size_t)t * 8192u + kh_idx * 128u + tid];
        float kv = conv_out[(size_t)t * 8192u + 2048u + kh_idx * 128u + tid];
        float q2 = simd_sum(qv * qv);
        float k2 = simd_sum(kv * kv);
        if (sl == 0) { sh_q2[sg] = q2; sh_k2[sg] = k2; }
        if (tid == 0) {
            float b_raw = ba_in[(size_t)t * 64u + h];
            float a_raw = ba_in[(size_t)t * 64u + 32u + h];
            float beta  = 1.0f / (1.0f + exp(-b_raw));
            float x_sp  = a_raw + dt_b;
            float sp    = (x_sp > 20.0f) ? x_sp : log(1.0f + exp(x_sp));
            float g_exp = exp(clamp(sp * neg_a, -20.0f, 0.0f));
            sh_bg[0] = beta;
            sh_bg[1] = g_exp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_norm = rsqrt(sh_q2[0] + sh_q2[1] + sh_q2[2] + sh_q2[3] + 1e-6f) * q_scale;
        float k_norm = rsqrt(sh_k2[0] + sh_k2[1] + sh_k2[2] + sh_k2[3] + 1e-6f);
        float kh = kv * k_norm;
        sh_q[tid] = qv * q_norm;
        sh_k[tid] = kh;
        if (ck == 0) sh_v[lane] = conv_out[(size_t)t * 8192u + 4096u + h * 128u + dv];
        if (a.save_rollback && dv_tile == 0) {
            device float *sc = step_kvbg + ((size_t)t * 32u + h) * 258u;
            sc[tid]       = kh;
            sc[128u + tid] = conv_out[(size_t)t * 8192u + 4096u + h * 128u + tid];
            if (tid == 0) { sc[256] = sh_bg[0]; sc[257] = sh_bg[1]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta  = sh_bg[0];
        const float g_exp = sh_bg[1];

        float p_kv = 0.0f;
        for (uint i = 0; i < 16; i += 4) {
            p_kv = fma(sh_k[dk0 + i + 0], s_reg[i + 0], p_kv);
            p_kv = fma(sh_k[dk0 + i + 1], s_reg[i + 1], p_kv);
            p_kv = fma(sh_k[dk0 + i + 2], s_reg[i + 2], p_kv);
            p_kv = fma(sh_k[dk0 + i + 3], s_reg[i + 3], p_kv);
        }
        sh_tmp[ck][lane] = p_kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = ((sh_tmp[0][lane] + sh_tmp[1][lane]) + (sh_tmp[2][lane] + sh_tmp[3][lane])
                      + (sh_tmp[4][lane] + sh_tmp[5][lane]) + (sh_tmp[6][lane] + sh_tmp[7][lane])) * g_exp;
        float delta  = (sh_v[lane] - kv_mem) * beta;

        float p_o = 0.0f;
        for (uint i = 0; i < 16; i += 4) {
            float s0 = fma(s_reg[i + 0], g_exp, sh_k[dk0 + i + 0] * delta);
            float s1 = fma(s_reg[i + 1], g_exp, sh_k[dk0 + i + 1] * delta);
            float s2 = fma(s_reg[i + 2], g_exp, sh_k[dk0 + i + 2] * delta);
            float s3 = fma(s_reg[i + 3], g_exp, sh_k[dk0 + i + 3] * delta);
            s_reg[i + 0] = s0; s_reg[i + 1] = s1; s_reg[i + 2] = s2; s_reg[i + 3] = s3;
            p_o = fma(sh_q[dk0 + i + 0], s0, p_o);
            p_o = fma(sh_q[dk0 + i + 1], s1, p_o);
            p_o = fma(sh_q[dk0 + i + 2], s2, p_o);
            p_o = fma(sh_q[dk0 + i + 3], s3, p_o);
        }
        sh_out[ck][lane] = p_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ck == 0) {
            gdn_out[(size_t)t * 4096u + h * 128u + dv] =
                (sh_out[0][lane] + sh_out[1][lane]) + (sh_out[2][lane] + sh_out[3][lane])
              + (sh_out[4][lane] + sh_out[5][lane]) + (sh_out[6][lane] + sh_out[7][lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 16; i++) S_dst[(dk0 + i) * 128u + dv] = half(s_reg[i]);
}

// Chunk-16 WY-Form Parallel simdgroup_float8x8 MMA GDN Recurrence for Large Prefill (T >= 32, !save_rollback)!
// Grid: (32 heads, 4 dv_tiles, 1), TG: (32, 4, 1) = 4 SGs (128 threads), shmem = 23296 bytes (~22.75 KB)
kernel void gdn_recur_chunk16_kernel(
        device const float *conv_out   [[buffer(0)]],
        device const float *ba_in      [[buffer(1)]],
        device const float *ssm_a      [[buffer(2)]],
        device const float *ssm_dt     [[buffer(3)]],
        device const half  *rec_in     [[buffer(4)]],
        device       half  *rec_out    [[buffer(5)]],
        device       float *gdn_out    [[buffer(6)]],
        constant     GdnArgs &a        [[buffer(7)]],
        threadgroup  float *shmem      [[threadgroup(0)]],
        uint2  tgid2 [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int C   = 16;
    constexpr int S_v = 128;

    const uint h      = tgid2.x; // 0..31
    const uint dv0    = tgid2.y * 32;
    const uint kh_idx = h & 15u;
    const uint tid    = (uint)sgitg * 32u + (uint)tiisg;

    const float neg_a   = ssm_a[h];
    const float dt_b    = ssm_dt[h];
    const float q_scale = rsqrt(128.0f);

    // shmem layout: 5824 floats = 23,296 bytes (fits easily in 32 KB)
    threadgroup float *tk    = shmem;               // 16 * 128 = 2048
    threadgroup float *tw    = tk    + 2048;        // 16 * 128 = 2048 (also used for Q)
    threadgroup float *tu    = tw    + 2048;        // 16 * 32  = 512
    threadgroup float *to    = tu    + 512;         // 16 * 32  = 512
    threadgroup float *tA    = to    + 512;         // 16 * 16  = 256
    threadgroup float *tQK   = tA    + 256;         // 16 * 16  = 256
    threadgroup float *tdiag = tQK   + 256;         // 8 * 8    = 64
    threadgroup float *tg    = tdiag + 64;          // 16
    threadgroup float *tgc   = tg    + 16;          // 16
    threadgroup float *tb    = tgc   + 16;          // 16
    threadgroup float *tmem  = shmem;               // [32, 128] = 4096 for scalar tail handoff

    device const half  *S_src = rec_in  + (size_t)h * 16384;
    device       half  *S_dst = rec_out + (size_t)h * 16384;

    // Stage FP16 S_src [128 dk, 32 dv] -> FP32 tmem -> simdgroup_float8x8 S_sg_T[16]
    #pragma unroll
    for (int m = 0; m < 32; ++m) {
        const int idx = m * 128 + (int)tid;
        const int dk  = idx >> 5;
        const int col = idx & 31;
        tmem[idx] = float(S_src[dk * S_v + dv0 + col]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 S_sg_T[16];
    #pragma unroll
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_load(S_sg_T[dt], tmem + (dt * 8) * 32 + sgitg * 8, 32, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) tdiag[tid] = 0.0f;

    const int n_tok = (int)a.T;
    int t0 = 0;
    for (; t0 + C <= n_tok; t0 += C) {
        // 1. Load beta, g (log-decay), L2-normalized K[16, 128], and V[16, 32]
        if (tid < (uint)C) {
            int t = t0 + (int)tid;
            float b_raw = ba_in[(size_t)t * 64 + h];
            float a_raw = ba_in[(size_t)t * 64 + 32 + h];
            float x_sp  = a_raw + dt_b;
            float sp    = (x_sp > 20.0f) ? x_sp : log(1.0f + exp(x_sp));
            tg[tid] = clamp(sp * neg_a, -20.0f, 0.0f);
            tb[tid] = 1.0f / (1.0f + exp(-b_raw));
        }
        #pragma unroll
        for (short m = 0; m < 4; ++m) {
            const int row = m * 4 + (int)sgitg;
            const int t   = t0 + row;
            float4 kv = *(device const float4 *)(conv_out + (size_t)t * 8192 + 2048 + kh_idx * 128 + tiisg * 4);
            float k2 = simd_sum(dot(kv, kv));
            kv *= rsqrt(k2 + 1e-6f);
            *(threadgroup float4 *)(tk + row * S_v + tiisg * 4) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float acc = 0.0f;
            #pragma unroll
            for (short i = 0; i < C; ++i) {
                acc += tg[i];
                tgc[i] = acc;
            }
        }
        #pragma unroll
        for (short m = 0; m < 4; ++m) {
            const int idx = m * 128 + (int)tid;
            const int row = idx >> 5;
            const int col = idx & 31;
            tu[idx] = conv_out[(size_t)(t0 + row) * 8192 + 4096 + h * 128 + dv0 + col] * tb[row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. tA[16, 16] = tril_strict(K @ K^T) * tb[i] * exp(tgc[i] - tgc[j])
        {
            const short ti = sgitg >> 1;
            const short tj = sgitg & 1;
            simdgroup_float8x8 accA = make_filled_simdgroup_matrix<float, 8>(0.0f);
            #pragma unroll
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, tk + (ti * 8) * S_v + dt * 8, S_v, 0, false);
                simdgroup_load(mb, tk + (tj * 8) * S_v + dt * 8, S_v, 0, true);
                simdgroup_multiply_accumulate(accA, ma, mb, accA);
            }
            simdgroup_store(accA, tA + (ti * 8) * C + tj * 8, C, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (short m = 0; m < 2; ++m) {
            const int idx = m * 128 + (int)tid;
            const int i = idx >> 4;
            const int j = idx & 15;
            tA[idx] = (i > j) ? (tA[idx] * tb[i] * exp(tgc[i] - tgc[j])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Invert (I + A) -> tQK = T = (I + A)^-1
        if (tid < (uint)C) {
            const int j = (int)tid;
            for (int i = 0; i < j; ++i) tQK[i * C + j] = 0.0f;
            tQK[j * C + j] = 1.0f;
            for (int i = j + 1; i < C; ++i) {
                float acc = 0.0f;
                for (int m = j; m < i; ++m) acc = fma(tA[i * C + m], tQK[m * C + j], acc);
                tQK[i * C + j] = -acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. tA[i, m] = -T[i, m] * tb[m] * exp(tgc[m]), tw = tA @ tk, accU = T @ tu
        #pragma unroll
        for (short m = 0; m < 2; ++m) {
            const int idx = m * 128 + (int)tid;
            const int col = idx & 15;
            tA[idx] = -tQK[idx] * (tb[col] * exp(tgc[col]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (short dl = 0; dl < 4; ++dl) {
            const short dt = sgitg * 4 + dl;
            #pragma unroll
            for (short ct = 0; ct < 2; ++ct) {
                simdgroup_float8x8 accW = make_filled_simdgroup_matrix<float, 8>(0.0f);
                #pragma unroll
                for (short kt = 0; kt < 2; ++kt) {
                    simdgroup_float8x8 ma, mb;
                    simdgroup_load(ma, tA + (ct * 8) * C + kt * 8, C, 0, false);
                    simdgroup_load(mb, tk + (kt * 8) * S_v + dt * 8, S_v, 0, false);
                    simdgroup_multiply_accumulate(accW, ma, mb, accW);
                }
                simdgroup_store(accW, tw + (ct * 8) * S_v + dt * 8, S_v, 0, false);
            }
        }

        simdgroup_float8x8 accU[2];
        #pragma unroll
        for (short ct = 0; ct < 2; ++ct) {
            accU[ct] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            #pragma unroll
            for (short kt = 0; kt < 2; ++kt) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, tQK + (ct * 8) * C + kt * 8, C, 0, false);
                simdgroup_load(mb, tu  + (kt * 8) * 32 + sgitg * 8, 32, 0, false);
                simdgroup_multiply_accumulate(accU[ct], ma, mb, accU[ct]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. V_new = U + (-W) @ S_sg_T -> tu[16, 32]
        #pragma unroll
        for (short ct = 0; ct < 2; ++ct) {
            #pragma unroll
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mw;
                simdgroup_load(mw, tw + (ct * 8) * S_v + dt * 8, S_v, 0, false);
                simdgroup_multiply_accumulate(accU[ct], mw, S_sg_T[dt], accU[ct]);
            }
            simdgroup_store(accU[ct], tu + (ct * 8) * 32 + sgitg * 8, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Load L2-normalized Q[16, 128] (with q_scale) into tw, compute tQK = tril_incl(Q @ K^T) * exp(tgc[i] - tgc[j])
        #pragma unroll
        for (short m = 0; m < 4; ++m) {
            const int row = m * 4 + (int)sgitg;
            const int t   = t0 + row;
            float4 qv = *(device const float4 *)(conv_out + (size_t)t * 8192 + kh_idx * 128 + tiisg * 4);
            float q2 = simd_sum(dot(qv, qv));
            qv *= rsqrt(q2 + 1e-6f) * q_scale;
            *(threadgroup float4 *)(tw + row * S_v + tiisg * 4) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const short ti = sgitg >> 1;
            const short tj = sgitg & 1;
            simdgroup_float8x8 accQK = make_filled_simdgroup_matrix<float, 8>(0.0f);
            #pragma unroll
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mq, mk;
                simdgroup_load(mq, tw + (ti * 8) * S_v + dt * 8, S_v, 0, false);
                simdgroup_load(mk, tk + (tj * 8) * S_v + dt * 8, S_v, 0, true);
                simdgroup_multiply_accumulate(accQK, mq, mk, accQK);
            }
            simdgroup_store(accQK, tQK + (ti * 8) * C + tj * 8, C, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (short m = 0; m < 2; ++m) {
            const int idx = m * 128 + (int)tid;
            const int i = idx >> 4;
            const int j = idx & 15;
            tQK[idx] = (i >= j) ? (tQK[idx] * exp(tgc[i] - tgc[j])) : 0.0f;
        }
        const float g_last = tgc[C - 1];
        #pragma unroll
        for (short m = 0; m < 4; ++m) {
            const int row = m * 4 + (int)sgitg;
            *(threadgroup float4 *)(tw + row * S_v + tiisg * 4) *= exp(tgc[row]);
            *(threadgroup float4 *)(tk + row * S_v + tiisg * 4) *= exp(g_last - tgc[row]);
        }
        if (tid < 8) tdiag[tid * 8 + tid] = exp(g_last);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = Q_g @ S_sg_T + tQK @ V_new -> to[16, 32]
        #pragma unroll
        for (short ct = 0; ct < 2; ++ct) {
            simdgroup_float8x8 accO = make_filled_simdgroup_matrix<float, 8>(0.0f);
            #pragma unroll
            for (short dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 mq;
                simdgroup_load(mq, tw + (ct * 8) * S_v + dt * 8, S_v, 0, false);
                simdgroup_multiply_accumulate(accO, mq, S_sg_T[dt], accO);
            }
            #pragma unroll
            for (short kt = 0; kt < 2; ++kt) {
                simdgroup_float8x8 m_qk, m_v;
                simdgroup_load(m_qk, tQK + (ct * 8) * C + kt * 8, C, 0, false);
                simdgroup_load(m_v,  tu  + (kt * 8) * 32 + sgitg * 8, 32, 0, false);
                simdgroup_multiply_accumulate(accO, m_qk, m_v, accO);
            }
            simdgroup_store(accO, to + (ct * 8) * 32 + sgitg * 8, 32, 0, false);
        }

        // 7. Update S_sg_T = exp(g_last) * S_sg_T + K_g^T @ V_new
        simdgroup_float8x8 m_diag;
        simdgroup_load(m_diag, tdiag, 8, 0, false);
        #pragma unroll
        for (short dt = 0; dt < 16; ++dt) {
            simdgroup_multiply(S_sg_T[dt], m_diag, S_sg_T[dt]);
            #pragma unroll
            for (short ct = 0; ct < 2; ++ct) {
                simdgroup_float8x8 mkT, mv;
                simdgroup_load(mkT, tk + (ct * 8) * S_v + dt * 8, S_v, 0, true);
                simdgroup_load(mv,  tu + (ct * 8) * 32 + sgitg * 8, 32, 0, false);
                simdgroup_multiply_accumulate(S_sg_T[dt], mkT, mv, S_sg_T[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (short m = 0; m < 4; ++m) {
            const int idx = m * 128 + (int)tid;
            const int row = idx >> 5;
            const int col = idx & 31;
            gdn_out[(size_t)(t0 + row) * 4096 + h * 128 + dv0 + col] = to[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fast path if n_tok is an exact multiple of 16: store S_sg_T via FP32 tmem -> FP16 S_dst!
    if (t0 == n_tok) {
        #pragma unroll
        for (short dt = 0; dt < 16; ++dt) {
            simdgroup_store(S_sg_T[dt], tmem + (dt * 8) * 32 + sgitg * 8, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int m = 0; m < 32; ++m) {
            const int idx = m * 128 + (int)tid;
            const int dk  = idx >> 5;
            const int col = idx & 31;
            S_dst[dk * S_v + dv0 + col] = half(tmem[idx]);
        }
        return;
    }

    // Exact float4 scalar tail for remaining (< 16) tokens!
    #pragma unroll
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_store(S_sg_T[dt], tmem + (sgitg * 8) * S_v + dt * 8, S_v, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_off = (uint)tiisg * 4u;
    for (short rl = 0; rl < 8; ++rl) {
        const uint r_loc = (uint)sgitg * 8u + (uint)rl;
        const uint dv    = dv0 + r_loc;
        float4 ls4 = *(threadgroup float4 *)(tmem + r_loc * S_v + k_off);
        for (int t = t0; t < n_tok; ++t) {
            float b_raw = ba_in[(size_t)t * 64 + h];
            float a_raw = ba_in[(size_t)t * 64 + 32 + h];
            float beta  = 1.0f / (1.0f + exp(-b_raw));
            float x_sp  = a_raw + dt_b;
            float sp    = (x_sp > 20.0f) ? x_sp : log(1.0f + exp(x_sp));
            float g_exp = exp(clamp(sp * neg_a, -20.0f, 0.0f));

            float4 qv = *(device const float4 *)(conv_out + (size_t)t * 8192 + kh_idx * 128 + k_off);
            float4 kv = *(device const float4 *)(conv_out + (size_t)t * 8192 + 2048 + kh_idx * 128 + k_off);
            qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * q_scale;
            kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);

            ls4 *= g_exp;
            float s_k = simd_sum(dot(ls4, kv));
            float d   = (conv_out[(size_t)t * 8192 + 4096 + h * 128 + dv] - s_k) * beta;
            ls4 = fma(kv, d, ls4);
            float y = simd_sum(dot(ls4, qv));
            if (tiisg == 0) gdn_out[(size_t)t * 4096 + h * 128 + dv] = y;
        }
        // Write final state [128 dk, 128 dv] in FP16
        S_dst[(k_off + 0) * S_v + dv] = half(ls4.x);
        S_dst[(k_off + 1) * S_v + dv] = half(ls4.y);
        S_dst[(k_off + 2) * S_v + dv] = half(ls4.z);
        S_dst[(k_off + 3) * S_v + dv] = half(ls4.w);
    }
}

kernel void gdn_norm_gate_inplace_kernel(
        device       float *gdn_out  [[buffer(0)]],
        device const float *qkvz_in  [[buffer(1)]],
        device const float *ssm_norm [[buffer(2)]],
        constant     uint  &T        [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid2                   [[thread_position_in_threadgroup]]) {
    const uint h  = tgid.x;
    const uint t  = tgid.y;
    const uint dv = lid2.x;
    if (h >= 32 || t >= T) return;
    size_t o_idx = (size_t)t * 4096 + h * 128 + dv;
    float o_val = gdn_out[o_idx];
    float o2 = simd_sum(o_val * o_val);
    threadgroup float sh_red[4];
    if ((dv & 31u) == 0) sh_red[dv >> 5] = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) * (1.0f / 128.0f) + 1e-6f);
    float z_val = qkvz_in[(size_t)t * 12288 + 8192 + h * 128 + dv];
    gdn_out[o_idx] = o_val * inv_rms * ssm_norm[dv] / (1.0f + exp(-z_val));
}

kernel void gdn_rec_rollback_kernel(
        device const half  *rec_in    [[buffer(0)]],
        device       half  *rec_out   [[buffer(1)]],
        device const float *step_kvbg [[buffer(2)]],
        constant     GdnArgs &a       [[buffer(3)]],
        uint2 tgid2                   [[threadgroup_position_in_grid]],
        uint2 lid                     [[thread_position_in_threadgroup]]) {
    const uint h       = tgid2.x;
    const uint dv_tile = tgid2.y;
    const uint lane    = lid.x;
    const uint ck      = lid.y;
    const uint tid     = ck * 32 + lane;
    const uint dv      = dv_tile * 32 + lane;
    const uint dk0     = ck * 32;

    device const half  *S_src = rec_in  + (size_t)h * 16384;
    device       half  *S_dst = rec_out + (size_t)h * 16384;

    float s_reg[32];
    for (uint i = 0; i < 32; i++) s_reg[i] = float(S_src[(dk0 + i) * 128 + dv]);

    threadgroup float sh_k[128];
    threadgroup float sh_v[32];
    threadgroup float sh_tmp[4][32];
    threadgroup float sh_bg[2];

    for (uint t = 0; t < a.n_keep; t++) {
        device const float *sc = step_kvbg + ((size_t)t * 32 + h) * 258;
        sh_k[tid] = sc[tid];
        if (ck == 0) sh_v[lane] = sc[128 + dv];
        if (tid == 0) { sh_bg[0] = sc[256]; sh_bg[1] = sc[257]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta  = sh_bg[0];
        const float g_exp = sh_bg[1];
        float p_kv = 0.0f;
        for (uint i = 0; i < 32; i += 4) {
            p_kv = fma(sh_k[dk0 + i + 0], s_reg[i + 0], p_kv);
            p_kv = fma(sh_k[dk0 + i + 1], s_reg[i + 1], p_kv);
            p_kv = fma(sh_k[dk0 + i + 2], s_reg[i + 2], p_kv);
            p_kv = fma(sh_k[dk0 + i + 3], s_reg[i + 3], p_kv);
        }
        sh_tmp[ck][lane] = p_kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = (sh_tmp[0][lane] + sh_tmp[1][lane] + sh_tmp[2][lane] + sh_tmp[3][lane]) * g_exp;
        float delta  = (sh_v[lane] - kv_mem) * beta;
        for (uint i = 0; i < 32; i += 4) {
            s_reg[i + 0] = fma(s_reg[i + 0], g_exp, sh_k[dk0 + i + 0] * delta);
            s_reg[i + 1] = fma(s_reg[i + 1], g_exp, sh_k[dk0 + i + 1] * delta);
            s_reg[i + 2] = fma(s_reg[i + 2], g_exp, sh_k[dk0 + i + 2] * delta);
            s_reg[i + 3] = fma(s_reg[i + 3], g_exp, sh_k[dk0 + i + 3] * delta);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 32; i++) S_dst[(dk0 + i) * 128 + dv] = half(s_reg[i]);
}

// ============================================================================
// 4. Fused QSA Prep + 8Q-per-1KV Shared-SRAM FlashAttention + Sigmoid Gate!
// ============================================================================

struct QsaFullArgs {
    uint32_t pos_start;
    uint32_t T;
    uint32_t max_ctx;
};

// Interleaved Qwen4 MRoPE ([11, 11, 10] across 32 rotary pairs):
// pair % 3 == 0 -> t (p3.x), 1 -> h (p3.y), 2 -> w (p3.z).
// For text-only tokens p3.x == p3.y == p3.z == pos + mrope_delta (bit-identical to 1D RoPE when delta == 0).
inline float qsa_mrope_pos(uint pos, uint pair, device const uint4 *pos3) {
    uint4 p3 = pos3[pos];
    uint m = pair % 3u;
    return float(m == 0u ? p3.x : (m == 1u ? p3.y : p3.z));
}

kernel void qsa_prep_q_kernel(
        device const float *q_full [[buffer(0)]],
        device const float *qn_w   [[buffer(1)]],
        device       half  *q_out  [[buffer(2)]],
        device       float *g_out  [[buffer(3)]],
        constant     QsaFullArgs &a [[buffer(4)]],
        device const uint4 *pos3   [[buffer(5)]],
        uint2 tgid                 [[threadgroup_position_in_grid]],
        uint2 lid2                 [[thread_position_in_threadgroup]]) {
    const uint lid = lid2.x;
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= 16) return;
#ifdef Q4_HAS_TENSOR
    const bool pack_nax = (a.T >= 16u);
    const uint T_pad8   = (a.T + 7u) & ~7u;
    if (t >= (pack_nax ? T_pad8 : a.T)) return;
    if (pack_nax && t >= a.T) {
        const uint kvh = h >> 3;
        const uint qh  = h & 7u;
        q_out[(((size_t)kvh * T_pad8 + t) * 8 + qh) * 256 + lid] = half(0.0h);
        return;
    }
#else
    if (t >= a.T) return;
#endif

    device const float *q_ptr = q_full + ((size_t)t * 16 + h) * 512;
    float qv = q_ptr[lid];
    g_out[((size_t)t * 16 + h) * 256 + lid] = q_ptr[256 + lid];

    float s2 = simd_sum(qv * qv);
    threadgroup float sh_sg[8];
    if ((lid & 31u) == 0) sh_sg[lid >> 5] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sh_sg[0]+sh_sg[1]+sh_sg[2]+sh_sg[3]+sh_sg[4]+sh_sg[5]+sh_sg[6]+sh_sg[7]) * (1.0f / 256.0f) + 1e-6f);
    float qn = qv * inv_rms * qn_w[lid];

    threadgroup float sh_rot[64];
    if (lid < 64) sh_rot[lid] = qn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = qn;
    if (lid < 64) {
        uint pair = lid & 31u;
        float inv_f = pow(10000000.0f, -float(2 * pair) / 64.0f);
        float ang   = qsa_mrope_pos(a.pos_start + t, pair, pos3) * inv_f;
        float c = cos(ang), s = sin(ang);
        float a0 = sh_rot[pair], a1 = sh_rot[pair + 32];
        out_v = (lid < 32) ? (a0 * c - a1 * s) : (a1 * c + a0 * s);
    }
#ifdef Q4_HAS_TENSOR
    if (pack_nax) {
        const uint kvh = h >> 3;
        const uint qh  = h & 7u;
        q_out[(((size_t)kvh * T_pad8 + t) * 8 + qh) * 256 + lid] = half(out_v);
    } else {
        q_out[((size_t)t * 16 + h) * 256 + lid] = half(out_v);
    }
#else
    q_out[((size_t)t * 16 + h) * 256 + lid] = half(out_v);
#endif
}

kernel void qsa_prep_kv_kernel(
        device const float *k_in   [[buffer(0)]],
        device const float *v_in   [[buffer(1)]],
        device const float *kn_w   [[buffer(2)]],
        device       half  *k_cache[[buffer(3)]],
        device       half  *v_cache[[buffer(4)]],
        constant     QsaFullArgs &a [[buffer(5)]],
        device const uint4 *pos3   [[buffer(8)]],
        uint2 tgid                 [[threadgroup_position_in_grid]],
        uint2 lid2                 [[thread_position_in_threadgroup]]) {
    const uint lid = lid2.x;
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint pos = a.pos_start + t;
    if (h >= 2 || t >= a.T || pos >= a.max_ctx) return;

    float kv = k_in[((size_t)t * 2 + h) * 256 + lid];
    v_cache[((size_t)pos * 2 + h) * 256 + lid] = half(v_in[((size_t)t * 2 + h) * 256 + lid]);

    float s2 = simd_sum(kv * kv);
    threadgroup float sh_sg[8];
    if ((lid & 31u) == 0) sh_sg[lid >> 5] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sh_sg[0]+sh_sg[1]+sh_sg[2]+sh_sg[3]+sh_sg[4]+sh_sg[5]+sh_sg[6]+sh_sg[7]) * (1.0f / 256.0f) + 1e-6f);
    float kn = kv * inv_rms * kn_w[lid];

    threadgroup float sh_rot[64];
    if (lid < 64) sh_rot[lid] = kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = kn;
    if (lid < 64) {
        uint pair = lid & 31u;
        float inv_f = pow(10000000.0f, -float(2 * pair) / 64.0f);
        float ang   = qsa_mrope_pos(pos, pair, pos3) * inv_f;
        float c = cos(ang), s = sin(ang);
        float a0 = sh_rot[pair], a1 = sh_rot[pair + 32];
        out_v = (lid < 32) ? (a0 * c - a1 * s) : (a1 * c + a0 * s);
    }
    k_cache[((size_t)pos * 2 + h) * 256 + lid] = half(out_v);
}

kernel void qsa_attend_gate_kernel(
        device const half  *q_in    [[buffer(0)]],
        device const half  *k_cache [[buffer(1)]],
        device const half  *v_cache [[buffer(2)]],
        device const float *g_in    [[buffer(3)]],
        device       float *o_out   [[buffer(4)]],
        constant     QsaFullArgs &a [[buffer(5)]],
        uint2 tgid                  [[threadgroup_position_in_grid]],
        uint2 lid2                  [[thread_position_in_threadgroup]]) {
    const uint kvh  = tgid.x;
    const uint t    = tgid.y;
    if (kvh >= 2 || t >= a.T) return;
    const uint tid  = lid2.x;
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    const uint qh   = kvh * 8 + sg;
    const uint seq_len = a.pos_start + t + 1;

    device const half4 *q4 = (device const half4 *)(q_in + ((size_t)t * 16 + qh) * 256);
    half4 qr0 = q4[lane * 2 + 0];
    half4 qr1 = q4[lane * 2 + 1];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    const float scale = 1.0f / 16.0f;

    threadgroup half ks[4][256];
    threadgroup half vs[4][256];

    for (uint j0 = 0; j0 < seq_len; j0 += 4) {
        uint cnt = min(4u, seq_len - j0);
        for (uint b = 0; b < cnt; b++) {
            size_t kv_off = ((size_t)(j0 + b) * 2 + kvh) * 256 + tid;
            ks[b][tid] = k_cache[kv_off];
            vs[b][tid] = v_cache[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0; b < cnt; b++) {
            threadgroup const half4 *k4 = (threadgroup const half4 *)(&ks[b][0]);
            threadgroup const half4 *v4 = (threadgroup const half4 *)(&vs[b][0]);
            float dot_qk = float(dot(qr0, k4[lane * 2 + 0])) + float(dot(qr1, k4[lane * 2 + 1]));
            float sc = simd_sum(dot_qk) * scale;
            float m_new = max(m_max, sc);
            float exp_old = exp(m_max - m_new);
            float w = exp(sc - m_new);
            l_sum = l_sum * exp_old + w;
            acc0 = acc0 * exp_old + float4(v4[lane * 2 + 0]) * w;
            acc1 = acc1 * exp_old + float4(v4[lane * 2 + 1]) * w;
            m_max = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device const float4 *g4 = (device const float4 *)(g_in + ((size_t)t * 16 + qh) * 256);
    float4 gv0 = g4[lane * 2 + 0];
    float4 gv1 = g4[lane * 2 + 1];
    device float4 *dst = (device float4 *)(o_out + ((size_t)t * 16 + qh) * 256);
    dst[lane * 2 + 0] = (acc0 * inv_l) / (1.0f + exp(-gv0));
    dst[lane * 2 + 1] = (acc1 * inv_l) / (1.0f + exp(-gv1));
}

struct QsaPartial {
    float4 acc0, acc1;
    float m, l;
};

// Block-4 indexer for the draft model. Keep the unpooled keys so a
// speculative suffix can be overwritten at any position, including in
// the middle of a block. Only complete blocks participate in scoring.
inline half qsa_index_norm(float x, device const float *w, uint pos, uint d,
                           device const uint4 *pos3, threadgroup float *scratch) {
    float sum = simd_sum(x * x);
    if ((d & 31) == 0) scratch[d >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z = x * rsqrt((scratch[0] + scratch[1] + scratch[2] + scratch[3]) / 128.0f + 1e-6f) * w[d];
    if (d < 64) scratch[4 + d] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 64) {
        uint pair = d & 31;
        float angle = qsa_mrope_pos(pos, pair, pos3) * pow(10000000.0f, -float(pair) / 32.0f);
        float lo = scratch[4 + pair], hi = scratch[36 + pair];
        z = d < 32 ? lo * cos(angle) - hi * sin(angle) : hi * cos(angle) + lo * sin(angle);
    }
    return half(z);
}

kernel void qsa_index_pool(
        device const float *raw [[buffer(0)]], device const float *norm [[buffer(1)]],
        device half *pool [[buffer(2)]], constant QsaFullArgs &a [[buffer(3)]],
        device const uint4 *pos3 [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    uint block = a.pos_start / 4 + group;
    threadgroup float scratch[68];
    float x = 0;
    for (uint t = 0; t < 4; ++t) x += float(half(raw[(block * 4 + t) * 128 + d]));
    pool[block * 128 + d] = qsa_index_norm(x * 0.25f, norm, block * 4, d, pos3, scratch);
}

kernel void qsa_index_query(
        device const float *raw [[buffer(0)]], device const float *norm [[buffer(1)]],
        device half *query [[buffer(2)]], constant QsaFullArgs &a [[buffer(3)]],
        device const uint4 *pos3 [[buffer(4)]],
        uint h [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[68];
    uint i = h * 128 + d;
    query[i] = qsa_index_norm(raw[i], norm, a.pos_start, d, pos3, scratch);
}

// One SIMD group scores a block across all four index heads.
kernel void qsa_index_scores(
        device const half4 *query [[buffer(0)]], device const half4 *pool [[buffer(1)]],
        device uint *scores [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
        uint d [[thread_index_in_threadgroup]]) {
    float4 k = float4(pool[b * 32 + d]);
    float total = 0;
    for (uint h = 0; h < 4; ++h)
        total += max(0.0f, simd_sum(dot(float4(query[h * 32 + d]), k)));
    // Positive float bit patterns sort as unsigned integers. The common
    // scale 1/sqrt(128) does not change the ranking.
    if (d == 0) scores[b] = total > 0 ? as_type<uint>(total) : 0;
}

// Select the 512 largest scores in four radix passes. Threads own
// consecutive ranges so ties favor older blocks, and the compact list
// stays chronological. Append the incomplete block without scoring it.
kernel void qsa_index_select(
        device const uint *scores [[buffer(0)]], device uint *blocks [[buffer(1)]],
        constant uint &n [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint bins[256];
    threadgroup uint threshold, remaining;
    threadgroup uint2 counts[256];
    if (tid == 0) { threshold = 0; remaining = 512; }
    uint mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&bins[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix = threshold;
        for (uint i = tid; i < n; i += 256) {
            uint v = scores[i];
            if ((v & mask) == prefix)
                atomic_fetch_add_explicit(&bins[(v >> shift) & 255], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint rank = remaining;
            for (int k = 255; k >= 0; --k) {
                uint count = atomic_load_explicit(&bins[k], memory_order_relaxed);
                if (rank <= count) {
                    threshold = prefix | (uint(k) << shift);
                    remaining = rank;
                    break;
                }
                rank -= count;
            }
        }
        mask |= 255u << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint start = n * tid / 256, end = n * (tid + 1) / 256;
    uint2 localCount = 0;
    for (uint i = start; i < end; ++i) {
        localCount.x += uint(scores[i] > threshold);
        localCount.y += uint(scores[i] == threshold);
    }
    counts[tid] = localCount;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint2 prior = 0;
        for (uint i = 0; i < 256; ++i) {
            uint2 cur = counts[i];
            counts[i] = prior;
            prior += cur;
        }
        blocks[512] = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = counts[tid].x + min(remaining, counts[tid].y);
    uint tied = counts[tid].y;
    for (uint i = start; i < end; ++i) {
        if (scores[i] > threshold || (scores[i] == threshold && tied++ < remaining))
            blocks[offset++] = i;
    }
}

// Grid (2, ceil(T/2), splits). Pair adjacent queries to reuse the same
// K/V loads. Split the common prefix on four-key boundaries. Only the
// last partition may have a partial vector or different causal limits.
// Single-token draft steps have no adjacent query. Specialize them
// separately so each key/value block produces just one softmax update.
template <uint R, bool Sparse>
kernel void qsa_gate_split_tile(
        device const half *q        [[buffer(0)]],
        device const half *k        [[buffer(1)]],
        device const half *v        [[buffer(2)]],
        device float4 *partial      [[buffer(3)]],
        device float2 *ml           [[buffer(4)]],
        constant QsaFullArgs &a     [[buffer(5)]],
        device const uint *blocks   [[buffer(6)]],
        uint3 group                 [[threadgroup_position_in_grid]],
        uint3 grid                  [[threadgroups_per_grid]],
        uint tid                    [[thread_index_in_threadgroup]]) {
    const uint first = group.y * R;
    const uint total = a.pos_start + first + 1;
    const uint begin = (total / 4) * group.z / grid.z * 4;
    const uint end = group.z + 1 < grid.z ? (total / 4) * (group.z + 1) / grid.z * 4
                                           : a.pos_start + min(first + R, a.T);
    const uint head = first * 16 + group.x * 8 + (tid >> 5);
    const uint lane = tid & 31u;
    half4 q0[R], q1[R];
    QsaPartial parts[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        // Reuse the last valid row for an odd tail. It is never stored twice.
        const uint srcHead = head + min(r, a.T - first - 1) * 16;
        device const half4 *query = (device const half4 *)q + srcHead * 64 + lane * 2;
        q0[r] = query[0]; q1[r] = query[1];
        parts[r] = QsaPartial{float4(0), float4(0), -1e30f, 0.0f};
    }
    for (uint j = begin; j < end; j += 4) {
        float4 logits[R];
        half4 v0[4], v1[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint pos = min(j + i, end - 1);
            if (Sparse) pos = 4 * blocks[pos / 4] + (pos & 3);
            uint off = (pos * 2 + group.x) * 64 + lane * 2;
            device const half4 *key = (device const half4 *)k + off;
            device const half4 *value = (device const half4 *)v + off;
            #pragma unroll
            for (uint r = 0; r < R; ++r)
                logits[r][i] = float(dot(q0[r], key[0])) + float(dot(q1[r], key[1]));
            v0[i] = value[0];
            v1[i] = value[1];
        }
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            float4 scores = simd_sum(logits[r]) * (1.0f / 16.0f);
            // A later query can see one more key. Mask before taking the
            // maximum so that key cannot affect the earlier normalization.
            scores = select(float4(-1e30f), scores, j + uint4(0, 1, 2, 3) < min(total + r, end));
            QsaPartial part = parts[r];
            float m = max(part.m, max(max(scores.x, scores.y), max(scores.z, scores.w)));
            float scale = exp(part.m - m);
            float4 w = exp(scores - m);
            part.l = part.l * scale + dot(w, float4(1));
            part.m = m;
            part.acc0 *= scale;
            part.acc1 *= scale;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                part.acc0 += w[i] * float4(v0[i]);
                part.acc1 += w[i] * float4(v1[i]);
            }
            parts[r] = part;
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        if (first + r >= a.T) break;
        uint idx = (head + 16 * r) * grid.z + group.z;
        partial[idx * 64 + lane * 2] = parts[r].acc0;
        partial[idx * 64 + lane * 2 + 1] = parts[r].acc1;
        if (lane == 0) ml[idx] = float2(parts[r].m, parts[r].l);
    }
}

template [[host_name("qsa_gate_split_part")]] kernel void qsa_gate_split_tile<2, false>(
    device const half *, device const half *, device const half *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, uint3, uint3, uint);
template [[host_name("qsa_gate_split_one")]] kernel void qsa_gate_split_tile<1, false>(
    device const half *, device const half *, device const half *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, uint3, uint3, uint);
template [[host_name("qsa_gate_split_indexed")]] kernel void qsa_gate_split_tile<1, true>(
    device const half *, device const half *, device const half *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, uint3, uint3, uint);

// Grid (16, T). Apply the original sigmoid gate once, after merging all ranges.
kernel void qsa_gate_split_reduce(
        device const float4 *partial [[buffer(0)]],
        device const float2 *ml      [[buffer(1)]],
        device const float4 *gate    [[buffer(2)]],
        device float4 *out           [[buffer(3)]],
        constant uint &splits        [[buffer(4)]],
        uint2 group                  [[threadgroup_position_in_grid]],
        uint lane                    [[thread_index_in_threadgroup]]) {
    const uint head = group.y * 16 + group.x;
    const uint base = head * splits;
    float m = -1e30f;
    for (uint i = 0; i < splits; ++i) m = max(m, ml[base + i].x);
    float l = 0.0f;
    float4 acc = 0.0f;
    for (uint i = 0; i < splits; ++i) {
        float2 stats = ml[base + i];
        float scale = exp(stats.x - m);
        l += scale * stats.y;
        acc += scale * partial[(base + i) * 64 + lane];
    }
    const uint dst = head * 64 + lane;
    out[dst] = (acc / l) / (1.0f + exp(-gate[dst]));
}

#ifdef Q4_HAS_TENSOR
// GQA for 16 heads sharing two KV heads. The prefill grid covers entire
// prefixes. Decode partitions each prefix on whole key tiles so the final
// partition alone contains the different causal limits of a query pair.
template <int keys, int pairs, int groups, int depth, bool split, class Query>
inline void qsa_nax_tile(Query tQ_base, device half *k_cache, device half *v_cache,
                         device const float *g_in, device float *o_out, device float2 *ml,
                         constant QsaFullArgs &a, threadgroup char *shmem,
                         uint3 tgpig, int splits, ushort tiisg, ushort sgitg) {
    // Each lane handles either one key or two keys. With two, QK and
    // causal limits are unchanged. Normalize both halves together and
    // rescale the accumulated numerator once for the entire tile.
#ifdef Q4_QSA_NORM64
    constexpr bool dual = keys == 64 && (Q4_QSA_NORM64 & (split ? 2 : 1));
#else
    constexpr bool dual = false;
#endif
    constexpr int stride = dual ? 64 : 32;
    constexpr int blocks = keys / stride, rows = 16 / groups;
    const int kvh = int(tgpig.x);
    const float scale = 1.0f / 16.0f;
    const int t0 = int(tgpig.y) * (pairs * 2);
    const int t_pair = sgitg / groups;
    const int part = sgitg % groups;
    const int tok0 = t0 + t_pair * 2;
    const int token = tok0 + part * rows / 8;
    const int seq_len = token < int(a.T) ? int(a.pos_start) + token + 1 : 0;
    const int tiles = (int(a.pos_start) + t0 + 1) / keys;
    const int begin = split ? tiles * int(tgpig.z) / splits * keys : 0;
    const int max_seq_len = split && int(tgpig.z) + 1 < splits
        ? tiles * (int(tgpig.z) + 1) / splits * keys
        : int(a.pos_start) + min(t0 + pairs * 2, int(a.T));
    const int d_off = part * (256 / groups);

    // Scores, probabilities, then one rescale factor per row and block.
    threadgroup float *sh_s = (threadgroup float *)shmem;
    threadgroup half *sh_p = (threadgroup half *)(sh_s + pairs * 16 * keys);
    threadgroup float *sh_s_p = sh_s + t_pair * 16 * keys;
    threadgroup half *sh_p_p = sh_p + t_pair * 16 * keys;
    threadgroup float *rescale = (threadgroup float *)(sh_p + pairs * 16 * keys) + t_pair * 16 * blocks;

    float m_row[rows], l_row[rows];
    #pragma unroll
    for (int r = 0; r < rows; r++) { m_row[r] = -1e30f; l_row[r] = 0.0f; }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, keys / groups, depth, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<1>> mm_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, stride, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<1>> mm_pv;

    auto tK_base = tensor<device half, dextents<int32_t, 2>, tensor_inline>(k_cache, dextents<int32_t, 2>(512, max_seq_len));
    auto tP_base = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(sh_p_p, dextents<int32_t, 2>(keys, 16));
    auto tV_base = tensor<device half, dextents<int32_t, 2>, tensor_inline>(v_cache, dextents<int32_t, 2>(512, max_seq_len));
    auto tS_full = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sh_s_p, dextents<int32_t, 2>(keys, 16));

    auto cO0 = mm_pv.template get_destination_cooperative_tensor<decltype(tP_base), decltype(tV_base), float>();
    auto cO1 = mm_pv.template get_destination_cooperative_tensor<decltype(tP_base), decltype(tV_base), float>();
    #pragma unroll
    for (uint i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    for (int j0 = begin; j0 < max_seq_len; j0 += keys) {
        if (tok0 < (int)a.T) {
            auto cQK = mm_qk.template get_destination_cooperative_tensor<decltype(tQ_base), decltype(tK_base), float>();
            #pragma unroll
            for (uint i = 0; i < cQK.get_capacity(); ++i) {
                if (cQK.is_valid_element(i)) cQK[i] = 0.0f;
            }
            #pragma unroll
            for (int kd = 0; kd < 256; kd += depth) {
                auto sQ = tQ_base.slice(kd, 0);
                auto sK = tK_base.slice(kvh * 256 + kd, j0 + part * (keys / groups));
                mm_qk.run(sQ, sK, cQK);
            }
            auto sS = tS_full.slice(part * (keys / groups), 0);
            cQK.store(sS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tok0 < (int)a.T) {
            // Prefill reuses a score column. Split decode sends the
            // unnormalized numerator and (max,sum) to the existing reducer.
            #pragma unroll
            for (int h = 0; h < blocks; ++h) {
                const int j = j0 + h * stride + (int)tiisg;
                const bool kv = j < seq_len;
                const bool kv2 = dual && j + 32 < seq_len;
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    int row = part * rows + i;
                    int off = row * keys + h * stride + tiisg;
                    float sc = kv ? sh_s_p[off] * scale : -1e30f;
                    float sc2 = kv2 ? sh_s_p[off + 32] * scale : -1e30f;
                    float m_new = max(m_row[i], simd_max(dual ? max(sc, sc2) : sc));
                    float eo = (m_new > -1e29f) ? exp(m_row[i] - m_new) : 0.0f;
                    float w = kv ? exp(sc - m_new) : 0.0f;
                    if constexpr (dual) {
                        float w2 = kv2 ? exp(sc2 - m_new) : 0.0f;
                        sh_p_p[off + 32] = half(w2);
                        l_row[i] = l_row[i] * eo + simd_sum(w + w2);
                    } else {
                        l_row[i] = l_row[i] * eo + simd_sum(w);
                    }
                    m_row[i] = m_new;
                    sh_p_p[off] = half(w);
                    if (tiisg == 0) rescale[h * 16 + row] = eo;
                    if (h == blocks - 1 && j0 + keys >= max_seq_len) {
                        if constexpr (split) {
                            if (tiisg == 0 && token < int(a.T)) {
                                uint head = token * 16 + kvh * 8 + row % 8;
                                ml[head * splits + tgpig.z] = float2(m_row[i], l_row[i]);
                            }
                        } else if (tiisg == 1) {
                            sh_s_p[off] = l_row[i];
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tok0 < (int)a.T) {
            #pragma unroll
            for (int h = 0; h < blocks; ++h) {
                if (simd_any(rescale[h * 16 + (tiisg & 15)] != 1.0f)) {
                    #pragma unroll
                    for (uint i = 0; i < cO0.get_capacity(); ++i) {
                        if (cO0.is_valid_element(i)) {
                            auto idx = cO0.get_multidimensional_index(i);
                            float eo = rescale[h * 16 + idx[1]];
                            cO0[i] *= eo;
                            if (groups == 2) cO1[i] *= eo;
                        }
                    }
                }
                auto pHalf = tP_base.slice(h * stride, 0);
                auto sV0 = tV_base.slice(kvh * 256 + d_off, j0 + h * stride);
                mm_pv.run(pHalf, sV0, cO0);
                if (groups == 2) {
                    auto sV1 = tV_base.slice(kvh * 256 + d_off + 64, j0 + h * stride);
                    mm_pv.run(pHalf, sV1, cO1);
                }
            }
        }
    }

    if (tok0 < (int)a.T) {
        float inv_l[16];
        if constexpr (!split) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float denom = sh_s_p[r * keys + (blocks - 1) * stride + 1];
                inv_l[r] = denom > 0.0f ? 1.0f / denom : 0.0f;
            }
        }
        #pragma unroll
        for (uint i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                int r    = (int)idx[1];
                int my_t = tok0 + (r >> 3);
                if (my_t < (int)a.T) {
                    int qh   = kvh * 8 + (r & 7);
                    int col0 = d_off + (int)idx[0];
                    const size_t head = (size_t)my_t * 16 + qh;
                    if constexpr (split) {
                        size_t base = (head * splits + tgpig.z) * 256;
                        o_out[base + col0] = cO0[i];
                        if (groups == 2) o_out[base + col0 + 64] = cO1[i];
                    } else {
                        size_t base = head * 256;
                        float g0 = g_in[base + col0];
                        o_out[base + col0] = (cO0[i] * inv_l[r]) / (1.0f + exp(-g0));
                        if (groups == 2) {
                            int col1 = col0 + 64;
                            float g1 = g_in[base + col1];
                            o_out[base + col1] = (cO1[i] * inv_l[r]) / (1.0f + exp(-g1));
                        }
                    }
                }
            }
        }
    }
}

// Pack just this pair out of the standard [T,16,256] decode tensor. An odd
// last row is duplicated for the matrix multiply but does not write output.
kernel void qsa_gate_split_nax(
        device const half4 *q      [[buffer(0)]],
        device half *k             [[buffer(1)]],
        device half *v             [[buffer(2)]],
        device float *partial      [[buffer(3)]],
        device float2 *ml          [[buffer(4)]],
        constant QsaFullArgs &a    [[buffer(5)]],
        threadgroup char *scratch  [[threadgroup(0)]],
        uint3 group                [[threadgroup_position_in_grid]],
        uint3 grid                 [[threadgroups_per_grid]],
        ushort lane                [[thread_index_in_simdgroup]],
        ushort sg                  [[simdgroup_index_in_threadgroup]]) {
    constexpr int keys = 64, groups = 2;
    const uint first = group.y * 2;
    if (first >= a.T || group.x >= 2) return;
    threadgroup half4 *packed = (threadgroup half4 *)(scratch + keys * 98);
    for (uint i = 32u * sg + lane; i < 1024u; i += groups * 32u) {
        const uint row = min(first + i / 512, a.T - 1);
        packed[i] = q[(row * 2 + group.x) * 512 + i % 512];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto query = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        (threadgroup half *)packed, dextents<int32_t, 2>(256, 16));
    qsa_nax_tile<keys, 1, groups, 256, true>(query, k, v, nullptr, partial, ml, a,
                                             scratch, group, int(grid.z), lane, sg);
}
#endif

// The 32/64-key NAX paths use two SIMD groups per query pair and
// four pairs per threadgroup. The 128-key path uses four SIMD groups
// for a single pair. All paths update online softmax every 32 keys.
// Fallback: two tokens per threadgroup, four SIMD groups, 27648 bytes.
kernel void qsa_attend_prefill_kernel(
        device       half  *q_in    [[buffer(0)]], // NAX: [2, T_pad8, 8, 256] | Fallback: [T, 16, 256]
        device       half  *k_cache [[buffer(1)]], // [max_ctx, 2, 256]
        device       half  *v_cache [[buffer(2)]], // [max_ctx, 2, 256]
        device const float *g_in    [[buffer(3)]], // [T, 16, 256]
        device       float *o_out   [[buffer(4)]], // [T, 16, 256]
        constant     QsaFullArgs &a [[buffer(5)]],
        threadgroup  char  *shmem   [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
#if defined(Q4_HAS_TENSOR) && defined(Q4_QSA_DEEP) && defined(Q4_QSA_HEAD_ORDER)
    // Each head shares its K/V rows across every eight-query tile.
    // Assign neighboring groups to the same head, longest causal window
    // first. Both the query load and output store use the remapped tile.
    const uint tiles = (a.T + 7u) / 8u;
    const uint linear = 2u * tgpig.y + tgpig.x;
    tgpig.x = linear / tiles;
    tgpig.y = tiles - 1u - (linear % tiles);
#endif
    const int kvh   = (int)tgpig.x;

#ifdef Q4_HAS_TENSOR
#if defined(Q4_QSA_128)
    constexpr int keys = 128, pairs = 1, groups = 4, depth = 256;
#elif defined(Q4_QSA_DEEP)
    constexpr int keys = 64, pairs = 4, groups = 2, depth = 256;
#elif defined(Q4_QSA_WIDE)
    constexpr int keys = 64, pairs = 4, groups = 2, depth = 64;
#else
    constexpr int keys = 32, pairs = 4, groups = 2, depth = 64;
#endif
    const int t0 = int(tgpig.y) * (pairs * 2);
    if (kvh >= 2 || t0 >= int(a.T)) return;
    const int tok0 = t0 + (sgitg / groups) * 2;
    const uint T_pad8 = (a.T + 7u) & ~7u;
    device half *src = q_in + ((size_t)kvh * T_pad8 + (size_t)tok0) * 8 * 256;
    auto query = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        src, dextents<int32_t, 2>(256, 16));
    qsa_nax_tile<keys, pairs, groups, depth, false>(query, k_cache, v_cache, g_in, o_out,
                                                   nullptr, a, shmem, tgpig, 1, tiisg, sgitg);
#else
    const float scale = 1.0f / 16.0f;
    const int t0 = (int)tgpig.y * 2;
    if (kvh >= 2 || t0 >= (int)a.T) return;

    const int  t_local     = (int)(sgitg >> 1);
    const int  half_id     = (int)(sgitg & 1);
    const uint tid         = (uint)sgitg * 32u + (uint)tiisg;
    const int  my_t        = min(t0 + t_local, (int)a.T - 1);
    const int  my_seq_len  = (int)a.pos_start + my_t + 1;
    const int  max_seq_len = (int)a.pos_start + min(t0 + 1, (int)a.T - 1) + 1;
    const int  d_off       = half_id * 128;

    threadgroup half  *sh_q    = (threadgroup half  *)(shmem);
    threadgroup half  *sh_kv   = (threadgroup half  *)(shmem + 8192);
    threadgroup float *sh_s    = (threadgroup float *)(shmem + 24576);
    threadgroup half  *sh_p    = (threadgroup half  *)(shmem + 26624);
    threadgroup half  *sh_q_t  = sh_q + t_local * 2048;
    threadgroup float *sh_s_t  = sh_s + t_local * 256;
    threadgroup half  *sh_p_t  = sh_p + t_local * 256;

    #pragma unroll
    for (int m = 0; m < 8; m++) {
        int idx4 = (int)tid + m * 128;
        int tl   = idx4 >> 9;
        int rem  = idx4 & 511;
        int qh   = rem >> 6;
        int c4   = rem & 63;
        int tok  = min(t0 + tl, (int)a.T - 1);
        ((threadgroup half4 *)sh_q)[idx4] =
            ((device const half4 *)(q_in + ((size_t)tok * 16 + (size_t)kvh * 8 + (size_t)qh) * 256))[c4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_row[8], l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_row[r] = -1e30f; l_row[r] = 0.0f; }
    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (int d = 0; d < 16; d++) mo[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);

    for (int j0 = 0; j0 < max_seq_len; j0 += 32) {
        #pragma unroll
        for (int m = 0; m < 16; m++) {
            int idx4 = (int)tid + m * 128;
            int kr   = idx4 >> 6;
            int kc4  = idx4 & 63;
            int j    = j0 + kr;
            ((threadgroup half4 *)sh_kv)[idx4] = (j < max_seq_len)
                ? ((device const half4 *)(k_cache + ((size_t)j * 2 + (size_t)kvh) * 256))[kc4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int bk = 0; bk < 2; bk++) {
            simdgroup_float8x8 ms = make_filled_simdgroup_matrix<float, 8>(0.0f);
            const int k_row = half_id * 16 + bk * 8;
            #pragma unroll
            for (int d = 0; d < 32; d++) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sh_q_t + d * 8, 256, 0, false);
                simdgroup_load(mk, sh_kv + k_row * 256 + d * 8, 256, 0, true);
                simdgroup_multiply_accumulate(ms, mq, mk, ms);
            }
            simdgroup_store(ms, sh_s_t + k_row, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool key_valid = (j0 + (int)tiisg < my_seq_len);
        float exp_row[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            float sc = key_valid ? (sh_s_t[r * 32 + tiisg] * scale) : -1e30f;
            float rmax = simd_max(sc);
            float m_new = max(m_row[r], rmax);
            float eo = (m_new > -1e29f) ? exp(m_row[r] - m_new) : 0.0f;
            float w  = key_valid ? exp(sc - m_new) : 0.0f;
            l_row[r] = l_row[r] * eo + simd_sum(w);
            m_row[r] = m_new;
            exp_row[r] = eo;
            if (half_id == 0) sh_p_t[r * 32 + tiisg] = half(w);
        }
        const float eo_my = exp_row[fm];
        if (eo_my != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 16; d++) {
                mo[d].thread_elements()[0] *= eo_my;
                mo[d].thread_elements()[1] *= eo_my;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int m = 0; m < 16; m++) {
            int idx4 = (int)tid + m * 128;
            int vr   = idx4 >> 6;
            int vc4  = idx4 & 63;
            int j    = j0 + vr;
            ((threadgroup half4 *)sh_kv)[idx4] = (j < max_seq_len)
                ? ((device const half4 *)(v_cache + ((size_t)j * 2 + (size_t)kvh) * 256))[vc4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mp[4];
        #pragma unroll
        for (int bk = 0; bk < 4; bk++) {
            simdgroup_load(mp[bk], sh_p_t + bk * 8, 32, 0, false);
        }
        #pragma unroll
        for (int d = 0; d < 16; d++) {
            #pragma unroll
            for (int bk = 0; bk < 4; bk++) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sh_kv + (bk * 8) * 256 + d_off + d * 8, 256, 0, false);
                simdgroup_multiply_accumulate(mo[d], mp[bk], mv, mo[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t0 + t_local < (int)a.T) {
        const float inv_l = (l_row[fm] > 0.0f) ? (1.0f / l_row[fm]) : 0.0f;
        const int qh = kvh * 8 + (int)fm;
        device const float *g_row = g_in  + ((size_t)my_t * 16 + (size_t)qh) * 256 + d_off;
        device       float *o_row = o_out + ((size_t)my_t * 16 + (size_t)qh) * 256 + d_off;
        #pragma unroll
        for (int d = 0; d < 16; d++) {
            int c0 = d * 8 + (int)fn;
            float2 g2 = *(device const float2 *)(g_row + c0);
            float2 o2 = float2(mo[d].thread_elements()[0], mo[d].thread_elements()[1]) * inv_l;
            *(device float2 *)(o_row + c0) = o2 / (1.0f + exp(-g2));
        }
    }
#endif
}

#ifndef Q4_HAS_TENSOR
// ============================================================================
// M3 Ultra (Apple9, no NAX) FP16-KV QSA prefill attention, selected by the host only on
// M3 Ultra (Q4H_M3U_OPT). Same per-row arithmetic as the Apple9 branch of
// qsa_attend_prefill_kernel: 32-key blocks in order, the score sum over d = 0..31 in order,
// the same online softmax and P.V order. Only staging changes:
//   TOK     tokens per threadgroup (2 SIMD groups each); key blocks past a row's own length
//           add exact zeros, as the shared kernel's second token already relies on.
//   QDEV    read Q from device memory instead of staging it in threadgroup memory.
//   KVSPLIT stage K and V as two 128-column halves (8 KiB instead of 16 KiB).
// Less threadgroup memory per thread lets M3's Dynamic Caching keep more threadgroups resident.
// ============================================================================
template <int TOK, bool QDEV, bool KVSPLIT>
kernel void qsa_attend_prefill_m3u_t(
        device       half  *q_in    [[buffer(0)]], // [T, 16, 256]
        device       half  *k_cache [[buffer(1)]], // [max_ctx, 2, 256]
        device       half  *v_cache [[buffer(2)]], // [max_ctx, 2, 256]
        device const float *g_in    [[buffer(3)]], // [T, 16, 256]
        device       float *o_out   [[buffer(4)]], // [T, 16, 256]
        constant     QsaFullArgs &a [[buffer(5)]],
        threadgroup  char  *shmem   [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpg   [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NT   = 64 * TOK;            // threads per threadgroup
    constexpr int KW   = KVSPLIT ? 128 : 256; // staged K/V columns
    constexpr int KW4  = KW / 4;
    const float scale_log2e = (1.0f / 16.0f) * 1.4426950408889634f;
    const int kvh = (int)tgpig.x;
    const int yb  = (int)(tpg.y - 1u - tgpig.y);
    const int t0  = yb * TOK;
    if (kvh >= 2 || t0 >= (int)a.T) return;

    const int  t_local     = (int)(sgitg >> 1);
    const int  half_id     = (int)(sgitg & 1);
    const uint tid         = (uint)sgitg * 32u + (uint)tiisg;
    const int  my_t        = min(t0 + t_local, (int)a.T - 1);
    const int  my_seq_len  = (int)a.pos_start + my_t + 1;
    const int  max_seq_len = (int)a.pos_start + min(t0 + TOK - 1, (int)a.T - 1) + 1;
    const int  d_off       = half_id * 128;

    constexpr int Q_BYTES  = QDEV ? 0 : TOK * 2048 * 2;
    constexpr int KV_BYTES = 32 * KW * 2;
    threadgroup half  *sh_q   = (threadgroup half  *)(shmem);
    threadgroup half  *sh_kv  = (threadgroup half  *)(shmem + Q_BYTES);
    threadgroup float *sh_s   = (threadgroup float *)(shmem + Q_BYTES + KV_BYTES);
    threadgroup half  *sh_p   = (threadgroup half  *)(shmem + Q_BYTES + KV_BYTES + TOK * 256 * 4);
    threadgroup float *sh_s_t = sh_s + t_local * 256;
    threadgroup half  *sh_p_t = sh_p + t_local * 256;
    device const half *q_dev_t = q_in + ((size_t)my_t * 16 + (size_t)kvh * 8) * 256;
    threadgroup half  *sh_q_t = sh_q + t_local * 2048;

    if (!QDEV) {
        for (int idx4 = (int)tid; idx4 < TOK * 512; idx4 += NT) {
            int tl  = idx4 >> 9;
            int rem = idx4 & 511;
            int qh  = rem >> 6;
            int c4  = rem & 63;
            int tok = min(t0 + tl, (int)a.T - 1);
            ((threadgroup half4 *)sh_q)[idx4] =
                ((device const half4 *)(q_in + ((size_t)tok * 16 + (size_t)kvh * 8 + (size_t)qh) * 256))[c4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float m_row[8], l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_row[r] = -1e30f; l_row[r] = 0.0f; }
    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (int d = 0; d < 16; d++) mo[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);

    for (int j0 = 0; j0 < max_seq_len; j0 += 32) {
        simdgroup_float8x8 ms[2];
        ms[0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        ms[1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        #pragma unroll
        for (int ph = 0; ph < (KVSPLIT ? 2 : 1); ph++) {
            const int col0 = ph * KW;
            for (int idx4 = (int)tid; idx4 < 32 * KW4; idx4 += NT) {
                int kr  = idx4 / KW4;
                int kc4 = idx4 % KW4;
                int j   = j0 + kr;
                ((threadgroup half4 *)sh_kv)[idx4] = (j < max_seq_len)
                    ? ((device const half4 *)(k_cache + ((size_t)j * 2 + (size_t)kvh) * 256 + col0))[kc4]
                    : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int dd = 0; dd < KW / 8; dd++) {
                const int d = ph * (KW / 8) + dd;
                simdgroup_half8x8 mq, mk0, mk1;
                if (QDEV) simdgroup_load(mq, q_dev_t + d * 8, 256, 0, false);
                else      simdgroup_load(mq, sh_q_t + d * 8, 256, 0, false);
                simdgroup_load(mk0, sh_kv + (half_id * 16 + 0) * KW + dd * 8, KW, 0, true);
                simdgroup_load(mk1, sh_kv + (half_id * 16 + 8) * KW + dd * 8, KW, 0, true);
                simdgroup_multiply_accumulate(ms[0], mq, mk0, ms[0]);
                simdgroup_multiply_accumulate(ms[1], mq, mk1, ms[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (int bk = 0; bk < 2; bk++) simdgroup_store(ms[bk], sh_s_t + half_id * 16 + bk * 8, 32, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool key_valid = (j0 + (int)tiisg < my_seq_len);
        float exp_row[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            float sc = key_valid ? (sh_s_t[r * 32 + tiisg] * scale_log2e) : -1e30f;
            float rmax = simd_max(sc);
            float m_new = max(m_row[r], rmax);
            float eo = (m_new > -1e29f) ? fast::exp2(m_row[r] - m_new) : 0.0f;
            float w  = key_valid ? fast::exp2(sc - m_new) : 0.0f;
            l_row[r] = l_row[r] * eo + simd_sum(w);
            m_row[r] = m_new;
            exp_row[r] = eo;
            if (half_id == 0) sh_p_t[r * 32 + tiisg] = half(w);
        }
        const float eo_my = exp_row[fm];
        if (eo_my != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 16; d++) {
                mo[d].thread_elements()[0] *= eo_my;
                mo[d].thread_elements()[1] *= eo_my;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int ph = 0; ph < (KVSPLIT ? 2 : 1); ph++) {
            const int col0 = ph * KW;
            for (int idx4 = (int)tid; idx4 < 32 * KW4; idx4 += NT) {
                int vr  = idx4 / KW4;
                int vc4 = idx4 % KW4;
                int j   = j0 + vr;
                ((threadgroup half4 *)sh_kv)[idx4] = (j < max_seq_len)
                    ? ((device const half4 *)(v_cache + ((size_t)j * 2 + (size_t)kvh) * 256 + col0))[vc4]
                    : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!KVSPLIT || half_id == ph) {
                simdgroup_half8x8 mp[4];
                #pragma unroll
                for (int bk = 0; bk < 4; bk++) simdgroup_load(mp[bk], sh_p_t + bk * 8, 32, 0, false);
                const int v_off = KVSPLIT ? 0 : d_off;
                #pragma unroll
                for (int d = 0; d < 16; d++) {
                    #pragma unroll
                    for (int bk = 0; bk < 4; bk++) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, sh_kv + (bk * 8) * KW + v_off + d * 8, KW, 0, false);
                        simdgroup_multiply_accumulate(mo[d], mp[bk], mv, mo[d]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (t0 + t_local < (int)a.T) {
        const float inv_l = (l_row[fm] > 0.0f) ? (1.0f / l_row[fm]) : 0.0f;
        const int qh = kvh * 8 + (int)fm;
        device const float *g_row = g_in  + ((size_t)my_t * 16 + (size_t)qh) * 256 + d_off;
        device       float *o_row = o_out + ((size_t)my_t * 16 + (size_t)qh) * 256 + d_off;
        #pragma unroll
        for (int d = 0; d < 16; d++) {
            int c0 = d * 8 + (int)fn;
            float2 g2 = *(device const float2 *)(g_row + c0);
            float2 o2 = float2(mo[d].thread_elements()[0], mo[d].thread_elements()[1]) * inv_l;
            *(device float2 *)(o_row + c0) = o2 / (1.0f + exp(-g2));
        }
    }
}

#define INSTANTIATE_QSA_M3U(TOK, QDEV, KVSPLIT) \
template [[host_name("qsa_attend_prefill_m3u_t" #TOK "_q" #QDEV "_s" #KVSPLIT)]] \
kernel void qsa_attend_prefill_m3u_t<TOK, (QDEV != 0), (KVSPLIT != 0)>( \
    device half *, device half *, device half *, device const float *, device float *, \
    constant QsaFullArgs &, threadgroup char *, uint3, uint3, ushort, ushort);
INSTANTIATE_QSA_M3U(2, 0, 0)
INSTANTIATE_QSA_M3U(2, 1, 0)
INSTANTIATE_QSA_M3U(2, 1, 1)
INSTANTIATE_QSA_M3U(4, 0, 1)
INSTANTIATE_QSA_M3U(4, 1, 0)
INSTANTIATE_QSA_M3U(4, 1, 1)
INSTANTIATE_QSA_M3U(8, 1, 1)
INSTANTIATE_QSA_M3U(3, 1, 0)
INSTANTIATE_QSA_M3U(6, 1, 0)
INSTANTIATE_QSA_M3U(8, 1, 0)
#endif // !Q4_HAS_TENSOR

// ============================================================================
// 4b. Compressed QSA KV Cache Kernels: BF16, K8 (INT8 K + FP16 V), KV8 (INT8 K + INT8 V)
// ============================================================================

inline ushort qsa_f32_to_bf16(float x) {
    uint bits = as_type<uint>(x);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

inline float4 qsa_bf16x4_to_f32(ushort4 u) {
    return float4(as_type<float>(uint(u.x) << 16),
                  as_type<float>(uint(u.y) << 16),
                  as_type<float>(uint(u.z) << 16),
                  as_type<float>(uint(u.w) << 16));
}

inline float qsa_tg_maxabs_256(float v, uint lid, threadgroup float *sh_sg) {
    float m = simd_max(abs(v));
    if ((lid & 31u) == 0) sh_sg[lid >> 5] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m0 = max(max(sh_sg[0], sh_sg[1]), max(sh_sg[2], sh_sg[3]));
    float m1 = max(max(sh_sg[4], sh_sg[5]), max(sh_sg[6], sh_sg[7]));
    return max(m0, m1);
}

// Shared K RMSNorm + RoPE helper for compressed KV prep kernels.
inline float qsa_norm_rope_k(
        float kv, device const float *kn_w, uint pos, uint lid,
        device const uint4 *pos3,
        threadgroup float *sh_sg, threadgroup float *sh_rot) {
    float s2 = simd_sum(kv * kv);
    if ((lid & 31u) == 0) sh_sg[lid >> 5] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sh_sg[0]+sh_sg[1]+sh_sg[2]+sh_sg[3]+sh_sg[4]+sh_sg[5]+sh_sg[6]+sh_sg[7]) * (1.0f / 256.0f) + 1e-6f);
    float kn = kv * inv_rms * kn_w[lid];
    if (lid < 64) sh_rot[lid] = kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = kn;
    if (lid < 64) {
        uint pair = lid & 31u;
        float inv_f = pow(10000000.0f, -float(2 * pair) / 64.0f);
        float ang   = qsa_mrope_pos(pos, pair, pos3) * inv_f;
        float c = cos(ang), s = sin(ang);
        float a0 = sh_rot[pair], a1 = sh_rot[pair + 32];
        out_v = (lid < 32) ? (a0 * c - a1 * s) : (a1 * c + a0 * s);
    }
    return out_v;
}

kernel void qsa_prep_kv_bf16_kernel(
        device const float *k_in   [[buffer(0)]],
        device const float *v_in   [[buffer(1)]],
        device const float *kn_w   [[buffer(2)]],
        device       ushort *k_cache [[buffer(3)]],
        device       ushort *v_cache [[buffer(4)]],
        constant     QsaFullArgs &a [[buffer(5)]],
        device const uint4 *pos3   [[buffer(8)]],
        uint2 tgid                 [[threadgroup_position_in_grid]],
        uint2 lid2                 [[thread_position_in_threadgroup]]) {
    const uint lid = lid2.x, h = tgid.x, t = tgid.y, pos = a.pos_start + t;
    if (h >= 2 || t >= a.T || pos >= a.max_ctx) return;
    const size_t in_off  = ((size_t)t * 2 + h) * 256 + lid;
    const size_t dst_off = ((size_t)pos * 2 + h) * 256 + lid;
    threadgroup float sh_sg[8];
    threadgroup float sh_rot[64];
    v_cache[dst_off] = qsa_f32_to_bf16(v_in[in_off]);
    float out_k = qsa_norm_rope_k(k_in[in_off], kn_w, pos, lid, pos3, sh_sg, sh_rot);
    k_cache[dst_off] = qsa_f32_to_bf16(out_k);
}

kernel void qsa_prep_kv_k8_kernel(
        device const float *k_in     [[buffer(0)]],
        device const float *v_in     [[buffer(1)]],
        device const float *kn_w     [[buffer(2)]],
        device       char  *k_cache  [[buffer(3)]],
        device       half  *v_cache  [[buffer(4)]],
        constant     QsaFullArgs &a  [[buffer(5)]],
        device       float *k_scales [[buffer(6)]],
        device const uint4 *pos3     [[buffer(8)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid2                   [[thread_position_in_threadgroup]]) {
    const uint lid = lid2.x, h = tgid.x, t = tgid.y, pos = a.pos_start + t;
    if (h >= 2 || t >= a.T || pos >= a.max_ctx) return;
    const size_t in_off  = ((size_t)t * 2 + h) * 256 + lid;
    const size_t dst_off = ((size_t)pos * 2 + h) * 256 + lid;
    threadgroup float sh_sg[8];
    threadgroup float sh_rot[64];
    v_cache[dst_off] = half(v_in[in_off]);
    float out_k = qsa_norm_rope_k(k_in[in_off], kn_w, pos, lid, pos3, sh_sg, sh_rot);
    float max_k = qsa_tg_maxabs_256(out_k, lid, sh_sg);
    float sc_k  = (max_k > 0.0f) ? (max_k * (1.0f / 127.0f)) : 1.0f;
    float inv_k = (max_k > 0.0f) ? (127.0f / max_k) : 0.0f;
    if (lid == 0) k_scales[(size_t)pos * 2 + h] = sc_k;
    k_cache[dst_off] = char(clamp(rint(out_k * inv_k), -127.0f, 127.0f));
}

kernel void qsa_prep_kv_kv8_kernel(
        device const float *k_in     [[buffer(0)]],
        device const float *v_in     [[buffer(1)]],
        device const float *kn_w     [[buffer(2)]],
        device       char  *k_cache  [[buffer(3)]],
        device       char  *v_cache  [[buffer(4)]],
        constant     QsaFullArgs &a  [[buffer(5)]],
        device       float *k_scales [[buffer(6)]],
        device       float *v_scales [[buffer(7)]],
        device const uint4 *pos3     [[buffer(8)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid2                   [[thread_position_in_threadgroup]]) {
    const uint lid = lid2.x, h = tgid.x, t = tgid.y, pos = a.pos_start + t;
    if (h >= 2 || t >= a.T || pos >= a.max_ctx) return;
    const size_t in_off  = ((size_t)t * 2 + h) * 256 + lid;
    const size_t dst_off = ((size_t)pos * 2 + h) * 256 + lid;
    threadgroup float sh_sg[8];
    threadgroup float sh_rot[64];
    float vv = v_in[in_off];
    float max_v = qsa_tg_maxabs_256(vv, lid, sh_sg);
    float sc_v  = (max_v > 0.0f) ? (max_v * (1.0f / 127.0f)) : 1.0f;
    float inv_v = (max_v > 0.0f) ? (127.0f / max_v) : 0.0f;
    if (lid == 0) v_scales[(size_t)pos * 2 + h] = sc_v;
    v_cache[dst_off] = char(clamp(rint(vv * inv_v), -127.0f, 127.0f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_k = qsa_norm_rope_k(k_in[in_off], kn_w, pos, lid, pos3, sh_sg, sh_rot);
    float max_k = qsa_tg_maxabs_256(out_k, lid, sh_sg);
    float sc_k  = (max_k > 0.0f) ? (max_k * (1.0f / 127.0f)) : 1.0f;
    float inv_k = (max_k > 0.0f) ? (127.0f / max_k) : 0.0f;
    if (lid == 0) k_scales[(size_t)pos * 2 + h] = sc_k;
    k_cache[dst_off] = char(clamp(rint(out_k * inv_k), -127.0f, 127.0f));
}

// Helper to load 4 elements from BF16 (ushort4), FP16 (half4), or INT8 (char4) as float4.
template <int Fmt>
inline float4 qsa_load_kv4_f32(device const void *base, size_t off4) {
    if constexpr (Fmt == 1) {
        return qsa_bf16x4_to_f32(((device const ushort4 *)base)[off4]);
    } else if constexpr (Fmt == 2) {
        return float4(((device const char4 *)base)[off4]);
    } else {
        return float4(((device const half4 *)base)[off4]);
    }
}

// Non-split decode attention (pos < 512) for compressed KV formats.
// KFmt/VFmt: 0=fp16, 1=bf16, 2=int8.
template <int KFmt, int VFmt>
kernel void qsa_attend_gate_fmt(
        device const half  *q_in     [[buffer(0)]],
        device const void  *k_cache  [[buffer(1)]],
        device const void  *v_cache  [[buffer(2)]],
        device const float *g_in     [[buffer(3)]],
        device       float *o_out    [[buffer(4)]],
        constant     QsaFullArgs &a  [[buffer(5)]],
        device const float *k_scales [[buffer(6)]],
        device const float *v_scales [[buffer(7)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid2                   [[thread_position_in_threadgroup]]) {
    const uint kvh = tgid.x, t = tgid.y;
    if (kvh >= 2 || t >= a.T) return;
    const uint tid = lid2.x, sg = tid >> 5, lane = tid & 31u;
    const uint qh = kvh * 8 + sg;
    const uint seq_len = a.pos_start + t + 1;

    device const half4 *q4 = (device const half4 *)(q_in + ((size_t)t * 16 + qh) * 256);
    float4 qr0 = float4(q4[lane * 2 + 0]);
    float4 qr1 = float4(q4[lane * 2 + 1]);

    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    const float scale = 1.0f / 16.0f;

    for (uint j = 0; j < seq_len; ++j) {
        const size_t row = (size_t)j * 2 + kvh;
        const size_t off4 = row * 64 + lane * 2;
        float4 k0 = qsa_load_kv4_f32<KFmt>(k_cache, off4);
        float4 k1 = qsa_load_kv4_f32<KFmt>(k_cache, off4 + 1);
        float ks = (KFmt == 2) ? k_scales[row] : 1.0f;
        float sc = simd_sum(dot(qr0, k0) + dot(qr1, k1)) * (scale * ks);
        float m_new = max(m_max, sc);
        float exp_old = exp(m_max - m_new);
        float w = exp(sc - m_new);
        l_sum = l_sum * exp_old + w;
        float vw = (VFmt == 2) ? (w * v_scales[row]) : w;
        float4 v0 = qsa_load_kv4_f32<VFmt>(v_cache, off4);
        float4 v1 = qsa_load_kv4_f32<VFmt>(v_cache, off4 + 1);
        acc0 = acc0 * exp_old + v0 * vw;
        acc1 = acc1 * exp_old + v1 * vw;
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device const float4 *g4 = (device const float4 *)(g_in + ((size_t)t * 16 + qh) * 256);
    device float4 *dst = (device float4 *)(o_out + ((size_t)t * 16 + qh) * 256);
    dst[lane * 2 + 0] = (acc0 * inv_l) / (1.0f + exp(-g4[lane * 2 + 0]));
    dst[lane * 2 + 1] = (acc1 * inv_l) / (1.0f + exp(-g4[lane * 2 + 1]));
}

template [[host_name("qsa_attend_gate_bf16")]] kernel void qsa_attend_gate_fmt<1, 1>(
    device const half *, device const void *, device const void *, device const float *,
    device float *, constant QsaFullArgs &, device const float *, device const float *, uint2, uint2);
template [[host_name("qsa_attend_gate_k8")]] kernel void qsa_attend_gate_fmt<2, 0>(
    device const half *, device const void *, device const void *, device const float *,
    device float *, constant QsaFullArgs &, device const float *, device const float *, uint2, uint2);
template [[host_name("qsa_attend_gate_kv8")]] kernel void qsa_attend_gate_fmt<2, 2>(
    device const half *, device const void *, device const void *, device const float *,
    device float *, constant QsaFullArgs &, device const float *, device const float *, uint2, uint2);

// Split-K decode attention (pos >= 512) for compressed KV formats (2x less DRAM traffic for K8/KV8!).
template <uint R, bool Sparse, int KFmt, int VFmt>
kernel void qsa_gate_split_tile_fmt(
        device const half  *q        [[buffer(0)]],
        device const void  *k        [[buffer(1)]],
        device const void  *v        [[buffer(2)]],
        device       float4 *partial [[buffer(3)]],
        device       float2 *ml      [[buffer(4)]],
        constant     QsaFullArgs &a  [[buffer(5)]],
        device const uint  *blocks   [[buffer(6)]],
        device const float *k_scales [[buffer(7)]],
        device const float *v_scales [[buffer(8)]],
        uint3 group                  [[threadgroup_position_in_grid]],
        uint3 grid                   [[threadgroups_per_grid]],
        uint tid                     [[thread_index_in_threadgroup]]) {
    const uint first = group.y * R;
    const uint total = a.pos_start + first + 1;
    const uint begin = (total / 4) * group.z / grid.z * 4;
    const uint end = group.z + 1 < grid.z ? (total / 4) * (group.z + 1) / grid.z * 4
                                          : a.pos_start + min(first + R, a.T);
    const uint head = first * 16 + group.x * 8 + (tid >> 5);
    const uint lane = tid & 31u;
    float4 q0[R], q1[R];
    QsaPartial parts[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        const uint srcHead = head + min(r, a.T - first - 1) * 16;
        device const half4 *query = (device const half4 *)q + srcHead * 64 + lane * 2;
        q0[r] = float4(query[0]); q1[r] = float4(query[1]);
        parts[r] = QsaPartial{float4(0), float4(0), -1e30f, 0.0f};
    }
    for (uint j = begin; j < end; j += 4) {
        float4 logits[R];
        float4 ks4 = float4(1.0f);
        float4 vs4 = float4(1.0f);
        float4 v0[4], v1[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint pos = min(j + i, end - 1);
            if (Sparse) pos = 4 * blocks[pos / 4] + (pos & 3);
            size_t row = (size_t)pos * 2 + group.x;
            size_t off4 = row * 64 + lane * 2;
            float4 k0 = qsa_load_kv4_f32<KFmt>(k, off4);
            float4 k1 = qsa_load_kv4_f32<KFmt>(k, off4 + 1);
            if constexpr (KFmt == 2) ks4[i] = k_scales[row];
            if constexpr (VFmt == 2) vs4[i] = v_scales[row];
            #pragma unroll
            for (uint r = 0; r < R; ++r)
                logits[r][i] = dot(q0[r], k0) + dot(q1[r], k1);
            v0[i] = qsa_load_kv4_f32<VFmt>(v, off4);
            v1[i] = qsa_load_kv4_f32<VFmt>(v, off4 + 1);
        }
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            float4 scores = simd_sum(logits[r]) * (1.0f / 16.0f);
            if constexpr (KFmt == 2) scores *= ks4;
            scores = select(float4(-1e30f), scores, j + uint4(0, 1, 2, 3) < min(total + r, end));
            QsaPartial part = parts[r];
            float m = max(part.m, max(max(scores.x, scores.y), max(scores.z, scores.w)));
            float scale = exp(part.m - m);
            float4 w = exp(scores - m);
            part.l = part.l * scale + dot(w, float4(1));
            part.m = m;
            part.acc0 *= scale;
            part.acc1 *= scale;
            float4 vw = (VFmt == 2) ? (w * vs4) : w;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                part.acc0 += vw[i] * v0[i];
                part.acc1 += vw[i] * v1[i];
            }
            parts[r] = part;
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        if (first + r >= a.T) break;
        uint idx = (head + 16 * r) * grid.z + group.z;
        partial[idx * 64 + lane * 2] = parts[r].acc0;
        partial[idx * 64 + lane * 2 + 1] = parts[r].acc1;
        if (lane == 0) ml[idx] = float2(parts[r].m, parts[r].l);
    }
}

template [[host_name("qsa_gate_split_part_bf16")]] kernel void qsa_gate_split_tile_fmt<2, false, 1, 1>(
    device const half *, device const void *, device const void *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);
template [[host_name("qsa_gate_split_one_bf16")]] kernel void qsa_gate_split_tile_fmt<1, false, 1, 1>(
    device const half *, device const void *, device const void *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);
template [[host_name("qsa_gate_split_indexed_bf16")]] kernel void qsa_gate_split_tile_fmt<1, true, 1, 1>(
    device const half *, device const void *, device const void *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);

template [[host_name("qsa_gate_split_part_k8")]] kernel void qsa_gate_split_tile_fmt<2, false, 2, 0>(
    device const half *, device const void *, device const void *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);
template [[host_name("qsa_gate_split_one_k8")]] kernel void qsa_gate_split_tile_fmt<1, false, 2, 0>(
    device const half *, device const void *, device const void *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);
template [[host_name("qsa_gate_split_indexed_k8")]] kernel void qsa_gate_split_tile_fmt<1, true, 2, 0>(
    device const half *, device const void *, device const void *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);

template [[host_name("qsa_gate_split_part_kv8")]] kernel void qsa_gate_split_tile_fmt<2, false, 2, 2>(
    device const half *, device const void *, device const void *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);
template [[host_name("qsa_gate_split_one_kv8")]] kernel void qsa_gate_split_tile_fmt<1, false, 2, 2>(
    device const half *, device const void *, device const void *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);
template [[host_name("qsa_gate_split_indexed_kv8")]] kernel void qsa_gate_split_tile_fmt<1, true, 2, 2>(
    device const half *, device const void *, device const void *, device float4 *,
    device float2 *, constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);

// Prefill attention for BF16, K8, and KV8:
// - Apple10 NAX (Q4_HAS_TENSOR): 4 query pairs (8 tokens), 8 SGs (256 threads), 32x256 TG-staged half tile (28928 B)
//   running full hardware mpp::tensor_ops::matmul2d (~700 t/s on Duo!).
// - Apple9 fallback: 2 tokens/TG, 4 SGs, simdgroup_half8x8 MMA (27648 B).
template <int KFmt, int VFmt>
kernel void qsa_attend_prefill_fmt(
        device const half  *q_in     [[buffer(0)]],
        device const void  *k_cache  [[buffer(1)]],
        device const void  *v_cache  [[buffer(2)]],
        device const float *g_in     [[buffer(3)]],
        device       float *o_out    [[buffer(4)]],
        constant     QsaFullArgs &a  [[buffer(5)]],
        device const float *k_scales [[buffer(6)]],
        device const float *v_scales [[buffer(7)]],
        threadgroup  char  *shmem    [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const float scale = 1.0f / 16.0f;
    const int kvh = (int)tgpig.x;
#ifdef Q4_HAS_TENSOR
    constexpr int keys = 32, pairs = 4, groups = 2, depth = 64, rows = 8;
    const int t0 = (int)tgpig.y * (pairs * 2);
    if (kvh >= 2 || t0 >= (int)a.T) return;
    const int t_pair = (int)(sgitg / groups);
    const int part   = (int)(sgitg % groups);
    const int tok0   = t0 + t_pair * 2;
    const int token  = tok0 + part;
    const int seq_len = (token < (int)a.T) ? ((int)a.pos_start + token + 1) : 0;
    const int max_seq_len = (int)a.pos_start + min(t0 + pairs * 2, (int)a.T);
    const int d_off  = part * 128;
    const uint tid   = (uint)sgitg * 32u + (uint)tiisg;
    const uint T_pad8 = (a.T + 7u) & ~7u;

    threadgroup float *sh_s    = (threadgroup float *)(shmem);                          // 4*16*32*4 = 8192 B
    threadgroup half  *sh_p    = (threadgroup half  *)(shmem + 8192);                   // 4*16*32*2 = 4096 B
    threadgroup float *rescale = (threadgroup float *)(shmem + 12288) + t_pair * 16;    // 4*16*4    =  256 B
    threadgroup half  *sh_kv   = (threadgroup half  *)(shmem + 12544);                  // 32*256*2  = 16384 B (total 28928 B)
    threadgroup float *sh_s_p  = sh_s + t_pair * (16 * keys);
    threadgroup half  *sh_p_p  = sh_p + t_pair * (16 * keys);

    float m_row[rows], l_row[rows];
    #pragma unroll
    for (int r = 0; r < rows; ++r) { m_row[r] = -1e30f; l_row[r] = 0.0f; }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, keys / groups, depth, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<1>> mm_qk;
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, keys, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<1>> mm_pv;

    device half *q_src = (device half *)q_in + ((size_t)kvh * T_pad8 + (size_t)min(tok0, max(0, (int)a.T - 1))) * 8 * 256;
    auto tQ_base = tensor<device half, dextents<int32_t, 2>, tensor_inline>(q_src, dextents<int32_t, 2>(256, 16));
    auto tKV     = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sh_kv, dextents<int32_t, 2>(256, keys));
    auto tP_base = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sh_p_p, dextents<int32_t, 2>(keys, 16));
    auto tS_full = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sh_s_p, dextents<int32_t, 2>(keys, 16));

    auto cO0 = mm_pv.template get_destination_cooperative_tensor<decltype(tP_base), decltype(tKV), float>();
    auto cO1 = mm_pv.template get_destination_cooperative_tensor<decltype(tP_base), decltype(tKV), float>();
    #pragma unroll
    for (uint i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    for (int j0 = 0; j0 < max_seq_len; j0 += keys) {
        // Cooperatively stage 32x256 K tile into threadgroup half (all 256 threads: 8 loads/thread).
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx4 = (int)tid + m * 256;
            int kr   = idx4 >> 6;
            int kc4  = idx4 & 63;
            int j    = j0 + kr;
            if (j < max_seq_len) {
                size_t off4 = ((size_t)j * 2 + (size_t)kvh) * 64 + (size_t)kc4;
                ((threadgroup half4 *)sh_kv)[idx4] = half4(qsa_load_kv4_f32<KFmt>(k_cache, off4));
            } else {
                ((threadgroup half4 *)sh_kv)[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tok0 < (int)a.T) {
            auto cQK = mm_qk.template get_destination_cooperative_tensor<decltype(tQ_base), decltype(tKV), float>();
            #pragma unroll
            for (uint i = 0; i < cQK.get_capacity(); ++i) {
                if (cQK.is_valid_element(i)) cQK[i] = 0.0f;
            }
            #pragma unroll
            for (int kd = 0; kd < 256; kd += depth) {
                auto sQ = tQ_base.slice(kd, 0);
                auto sK = tKV.slice(kd, part * (keys / groups));
                mm_qk.run(sQ, sK, cQK);
            }
            auto sS = tS_full.slice(part * (keys / groups), 0);
            cQK.store(sS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tok0 < (int)a.T) {
            const int j_key = j0 + (int)tiisg;
            const bool kv = (j_key < seq_len);
            const float k_sc = (KFmt == 2 && kv) ? k_scales[(size_t)j_key * 2 + (size_t)kvh] : 1.0f;
            #pragma unroll
            for (int i = 0; i < rows; ++i) {
                int row = part * rows + i;
                int off = row * keys + (int)tiisg;
                float sc = kv ? (sh_s_p[off] * (scale * k_sc)) : -1e30f;
                float m_new = max(m_row[i], simd_max(sc));
                float eo = (m_new > -1e29f) ? exp(m_row[i] - m_new) : 0.0f;
                float w  = kv ? exp(sc - m_new) : 0.0f;
                l_row[i] = l_row[i] * eo + simd_sum(w);
                m_row[i] = m_new;
                sh_p_p[off] = half(w);
                if (tiisg == 0) rescale[row] = eo;
                if (j0 + keys >= max_seq_len && tiisg == 1) sh_s_p[off] = l_row[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperatively stage 32x256 V tile into threadgroup half (pre-scaled by v_scale when VFmt==2).
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            int idx4 = (int)tid + m * 256;
            int vr   = idx4 >> 6;
            int vc4  = idx4 & 63;
            int j    = j0 + vr;
            if (j < max_seq_len) {
                size_t row  = (size_t)j * 2 + (size_t)kvh;
                size_t off4 = row * 64 + (size_t)vc4;
                float4 vf = qsa_load_kv4_f32<VFmt>(v_cache, off4);
                if constexpr (VFmt == 2) vf *= v_scales[row];
                ((threadgroup half4 *)sh_kv)[idx4] = half4(vf);
            } else {
                ((threadgroup half4 *)sh_kv)[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tok0 < (int)a.T) {
            if (simd_any(rescale[tiisg & 15] != 1.0f)) {
                #pragma unroll
                for (uint i = 0; i < cO0.get_capacity(); ++i) {
                    if (cO0.is_valid_element(i)) {
                        auto idx = cO0.get_multidimensional_index(i);
                        float eo = rescale[idx[1]];
                        cO0[i] *= eo;
                        cO1[i] *= eo;
                    }
                }
            }
            auto sV0 = tKV.slice(d_off, 0);
            auto sV1 = tKV.slice(d_off + 64, 0);
            mm_pv.run(tP_base, sV0, cO0);
            mm_pv.run(tP_base, sV1, cO1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tok0 < (int)a.T) {
        float inv_l[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float denom = sh_s_p[r * keys + 1];
            inv_l[r] = denom > 0.0f ? (1.0f / denom) : 0.0f;
        }
        #pragma unroll
        for (uint i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                int r    = (int)idx[1];
                int my_t = tok0 + (r >> 3);
                if (my_t < (int)a.T) {
                    int qh   = kvh * 8 + (r & 7);
                    int col0 = d_off + (int)idx[0];
                    size_t base = ((size_t)my_t * 16 + (size_t)qh) * 256;
                    float g0 = g_in[base + col0];
                    o_out[base + col0] = (cO0[i] * inv_l[r]) / (1.0f + exp(-g0));
                    int col1 = col0 + 64;
                    float g1 = g_in[base + col1];
                    o_out[base + col1] = (cO1[i] * inv_l[r]) / (1.0f + exp(-g1));
                }
            }
        }
    }
#else
    const int t0  = (int)tgpig.y * 2;
    if (kvh >= 2 || t0 >= (int)a.T) return;

    const int  t_local     = (int)(sgitg >> 1);
    const int  half_id     = (int)(sgitg & 1);
    const uint tid         = (uint)sgitg * 32u + (uint)tiisg;
    const int  my_t        = min(t0 + t_local, (int)a.T - 1);
    const int  my_seq_len  = (int)a.pos_start + my_t + 1;
    const int  max_seq_len = (int)a.pos_start + min(t0 + 1, (int)a.T - 1) + 1;
    const int  d_off       = half_id * 128;

    threadgroup half  *sh_q   = (threadgroup half  *)(shmem);
    threadgroup half  *sh_kv  = (threadgroup half  *)(shmem + 8192);
    threadgroup float *sh_s   = (threadgroup float *)(shmem + 24576);
    threadgroup half  *sh_p   = (threadgroup half  *)(shmem + 26624);
    threadgroup half  *sh_q_t = sh_q + t_local * 2048;
    threadgroup float *sh_s_t = sh_s + t_local * 256;
    threadgroup half  *sh_p_t = sh_p + t_local * 256;

    #pragma unroll
    for (int m = 0; m < 8; m++) {
        int idx4 = (int)tid + m * 128;
        int tl   = idx4 >> 9;
        int rem  = idx4 & 511;
        int qh   = rem >> 6;
        int c4   = rem & 63;
        int tok  = min(t0 + tl, (int)a.T - 1);
        size_t q_base = ((size_t)tok * 16 + (size_t)kvh * 8 + (size_t)qh) * 256;
        ((threadgroup half4 *)sh_q)[idx4] = ((device const half4 *)(q_in + q_base))[c4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_row[8], l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_row[r] = -1e30f; l_row[r] = 0.0f; }
    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (int d = 0; d < 16; d++) mo[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);

    for (int j0 = 0; j0 < max_seq_len; j0 += 32) {
        #pragma unroll
        for (int m = 0; m < 16; m++) {
            int idx4 = (int)tid + m * 128;
            int kr   = idx4 >> 6;
            int kc4  = idx4 & 63;
            int j    = j0 + kr;
            if (j < max_seq_len) {
                size_t off4 = ((size_t)j * 2 + (size_t)kvh) * 64 + (size_t)kc4;
                ((threadgroup half4 *)sh_kv)[idx4] = half4(qsa_load_kv4_f32<KFmt>(k_cache, off4));
            } else {
                ((threadgroup half4 *)sh_kv)[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int bk = 0; bk < 2; bk++) {
            simdgroup_float8x8 ms = make_filled_simdgroup_matrix<float, 8>(0.0f);
            const int k_row = half_id * 16 + bk * 8;
            #pragma unroll
            for (int d = 0; d < 32; d++) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sh_q_t + d * 8, 256, 0, false);
                simdgroup_load(mk, sh_kv + k_row * 256 + d * 8, 256, 0, true);
                simdgroup_multiply_accumulate(ms, mq, mk, ms);
            }
            simdgroup_store(ms, sh_s_t + k_row, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int j_key = j0 + (int)tiisg;
        const bool key_valid = (j_key < my_seq_len);
        const float k_sc = (KFmt == 2 && key_valid) ? k_scales[(size_t)j_key * 2 + (size_t)kvh] : 1.0f;
        float exp_row[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            float sc = key_valid ? (sh_s_t[r * 32 + tiisg] * (scale * k_sc)) : -1e30f;
            float rmax = simd_max(sc);
            float m_new = max(m_row[r], rmax);
            float eo = (m_new > -1e29f) ? exp(m_row[r] - m_new) : 0.0f;
            float w  = key_valid ? exp(sc - m_new) : 0.0f;
            l_row[r] = l_row[r] * eo + simd_sum(w);
            m_row[r] = m_new;
            exp_row[r] = eo;
            if (half_id == 0) sh_p_t[r * 32 + tiisg] = half(w);
        }
        const float eo_my = exp_row[fm];
        if (eo_my != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 16; d++) {
                mo[d].thread_elements()[0] *= eo_my;
                mo[d].thread_elements()[1] *= eo_my;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int m = 0; m < 16; m++) {
            int idx4 = (int)tid + m * 128;
            int vr   = idx4 >> 6;
            int vc4  = idx4 & 63;
            int j    = j0 + vr;
            if (j < max_seq_len) {
                size_t row  = (size_t)j * 2 + (size_t)kvh;
                size_t off4 = row * 64 + (size_t)vc4;
                float4 vf = qsa_load_kv4_f32<VFmt>(v_cache, off4);
                if constexpr (VFmt == 2) vf *= v_scales[row];
                ((threadgroup half4 *)sh_kv)[idx4] = half4(vf);
            } else {
                ((threadgroup half4 *)sh_kv)[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mp[4];
        #pragma unroll
        for (int bk = 0; bk < 4; bk++) {
            simdgroup_load(mp[bk], sh_p_t + bk * 8, 32, 0, false);
        }
        #pragma unroll
        for (int d = 0; d < 16; d++) {
            #pragma unroll
            for (int bk = 0; bk < 4; bk++) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sh_kv + (bk * 8) * 256 + d_off + d * 8, 256, 0, false);
                simdgroup_multiply_accumulate(mo[d], mp[bk], mv, mo[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t0 + t_local < (int)a.T) {
        const float inv_l = (l_row[fm] > 0.0f) ? (1.0f / l_row[fm]) : 0.0f;
        const int qh = kvh * 8 + (int)fm;
        device const float *g_row = g_in  + ((size_t)my_t * 16 + (size_t)qh) * 256 + d_off;
        device       float *o_row = o_out + ((size_t)my_t * 16 + (size_t)qh) * 256 + d_off;
        #pragma unroll
        for (int d = 0; d < 16; d++) {
            int c0 = d * 8 + (int)fn;
            float2 g2 = *(device const float2 *)(g_row + c0);
            float2 o2 = float2(mo[d].thread_elements()[0], mo[d].thread_elements()[1]) * inv_l;
            *(device float2 *)(o_row + c0) = o2 / (1.0f + exp(-g2));
        }
    }
#endif
}

template [[host_name("qsa_attend_prefill_bf16")]] kernel void qsa_attend_prefill_fmt<1, 1>(
    device const half *, device const void *, device const void *, device const float *,
    device float *, constant QsaFullArgs &, device const float *, device const float *,
    threadgroup char *, uint3, ushort, ushort);
template [[host_name("qsa_attend_prefill_k8")]] kernel void qsa_attend_prefill_fmt<2, 0>(
    device const half *, device const void *, device const void *, device const float *,
    device float *, constant QsaFullArgs &, device const float *, device const float *,
    threadgroup char *, uint3, ushort, ushort);
template [[host_name("qsa_attend_prefill_kv8")]] kernel void qsa_attend_prefill_fmt<2, 2>(
    device const half *, device const void *, device const void *, device const float *,
    device float *, constant QsaFullArgs &, device const float *, device const float *,
    threadgroup char *, uint3, ushort, ushort);
#ifndef Q4_HAS_TENSOR

// Apple9 (M3U / A18 Pro) 4-token/TG, Q-from-device QSA prefill for K8 (KFmt=2,VFmt=0) & KV8 (KFmt=2,VFmt=2).
// Exact same 22.5 KiB threadgroup footprint as qsa_attend_prefill_m3u_t<4, true, false>, dequanting INT8 K/V on load.
template <int KFmt, int VFmt>
kernel void qsa_attend_prefill_m3u_fmt(
        device const half  *q_in     [[buffer(0)]], // [T, 16, 256]
        device const void  *k_cache  [[buffer(1)]], // [max_ctx, 2, 256]
        device const void  *v_cache  [[buffer(2)]], // [max_ctx, 2, 256]
        device const float *g_in     [[buffer(3)]], // [T, 16, 256]
        device       float *o_out    [[buffer(4)]], // [T, 16, 256]
        constant     QsaFullArgs &a  [[buffer(5)]],
        device const float *k_scales [[buffer(6)]],
        device const float *v_scales [[buffer(7)]],
        threadgroup  char  *shmem    [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpg   [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int TOK = 4;
    constexpr int NT  = 64 * TOK; // 256 threads
    constexpr int KW  = 256;
    constexpr int KW4 = 64;
    const float scale_log2e = (1.0f / 16.0f) * 1.4426950408889634f;
    const int kvh = (int)tgpig.x;
    const int yb  = (int)(tpg.y - 1u - tgpig.y);
    const int t0  = yb * TOK;
    if (kvh >= 2 || t0 >= (int)a.T) return;

    const int  t_local     = (int)(sgitg >> 1);
    const int  half_id     = (int)(sgitg & 1);
    const uint tid         = (uint)sgitg * 32u + (uint)tiisg;
    const int  my_t        = min(t0 + t_local, (int)a.T - 1);
    const int  my_seq_len  = (int)a.pos_start + my_t + 1;
    const int  max_seq_len = (int)a.pos_start + min(t0 + TOK - 1, (int)a.T - 1) + 1;
    const int  d_off       = half_id * 128;

    constexpr int KV_BYTES = 32 * KW * 2;
    threadgroup half  *sh_kv  = (threadgroup half  *)(shmem);
    threadgroup float *sh_s   = (threadgroup float *)(shmem + KV_BYTES);
    threadgroup half  *sh_p   = (threadgroup half  *)(shmem + KV_BYTES + TOK * 256 * 4);
    threadgroup float *sh_s_t = sh_s + t_local * 256;
    threadgroup half  *sh_p_t = sh_p + t_local * 256;
    device const half *q_dev_t = q_in + ((size_t)my_t * 16 + (size_t)kvh * 8) * 256;

    float m_row[8], l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_row[r] = -1e30f; l_row[r] = 0.0f; }
    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (int d = 0; d < 16; d++) mo[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);

    for (int j0 = 0; j0 < max_seq_len; j0 += 32) {
        for (int idx4 = (int)tid; idx4 < 32 * KW4; idx4 += NT) {
            int kr  = idx4 >> 6;
            int kc4 = idx4 & 63;
            int j   = j0 + kr;
            if (j < max_seq_len) {
                size_t off4 = ((size_t)j * 2 + (size_t)kvh) * 64 + (size_t)kc4;
                ((threadgroup half4 *)sh_kv)[idx4] = half4(qsa_load_kv4_f32<KFmt>(k_cache, off4));
            } else {
                ((threadgroup half4 *)sh_kv)[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms[2];
        ms[0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        ms[1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        #pragma unroll
        for (int d = 0; d < 32; d++) {
            simdgroup_half8x8 mq, mk0, mk1;
            simdgroup_load(mq, q_dev_t + d * 8, 256, 0, false);
            simdgroup_load(mk0, sh_kv + (half_id * 16 + 0) * KW + d * 8, KW, 0, true);
            simdgroup_load(mk1, sh_kv + (half_id * 16 + 8) * KW + d * 8, KW, 0, true);
            simdgroup_multiply_accumulate(ms[0], mq, mk0, ms[0]);
            simdgroup_multiply_accumulate(ms[1], mq, mk1, ms[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int bk = 0; bk < 2; bk++) simdgroup_store(ms[bk], sh_s_t + half_id * 16 + bk * 8, 32, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int j_key = j0 + (int)tiisg;
        const bool key_valid = (j_key < my_seq_len);
        const float k_sc = (KFmt == 2 && key_valid) ? k_scales[(size_t)j_key * 2 + (size_t)kvh] : 1.0f;
        const float sc_mul = scale_log2e * k_sc;
        float exp_row[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            float sc = key_valid ? (sh_s_t[r * 32 + tiisg] * sc_mul) : -1e30f;
            float rmax = simd_max(sc);
            float m_new = max(m_row[r], rmax);
            float eo = (m_new > -1e29f) ? fast::exp2(m_row[r] - m_new) : 0.0f;
            float w  = key_valid ? fast::exp2(sc - m_new) : 0.0f;
            l_row[r] = l_row[r] * eo + simd_sum(w);
            m_row[r] = m_new;
            exp_row[r] = eo;
            if (half_id == 0) sh_p_t[r * 32 + tiisg] = half(w);
        }
        const float eo_my = exp_row[fm];
        if (eo_my != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 16; d++) {
                mo[d].thread_elements()[0] *= eo_my;
                mo[d].thread_elements()[1] *= eo_my;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx4 = (int)tid; idx4 < 32 * KW4; idx4 += NT) {
            int vr  = idx4 >> 6;
            int vc4 = idx4 & 63;
            int j   = j0 + vr;
            if (j < max_seq_len) {
                size_t row  = (size_t)j * 2 + (size_t)kvh;
                size_t off4 = row * 64 + (size_t)vc4;
                float4 vf = qsa_load_kv4_f32<VFmt>(v_cache, off4);
                if constexpr (VFmt == 2) vf *= v_scales[row];
                ((threadgroup half4 *)sh_kv)[idx4] = half4(vf);
            } else {
                ((threadgroup half4 *)sh_kv)[idx4] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mp[4];
        #pragma unroll
        for (int bk = 0; bk < 4; bk++) simdgroup_load(mp[bk], sh_p_t + bk * 8, 32, 0, false);
        #pragma unroll
        for (int d = 0; d < 16; d++) {
            #pragma unroll
            for (int bk = 0; bk < 4; bk++) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sh_kv + (bk * 8) * KW + d_off + d * 8, KW, 0, false);
                simdgroup_multiply_accumulate(mo[d], mp[bk], mv, mo[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t0 + t_local < (int)a.T) {
        const float inv_l = (l_row[fm] > 0.0f) ? (1.0f / l_row[fm]) : 0.0f;
        const int qh = kvh * 8 + (int)fm;
        device const float *g_row = g_in  + ((size_t)my_t * 16 + (size_t)qh) * 256 + d_off;
        device       float *o_row = o_out + ((size_t)my_t * 16 + (size_t)qh) * 256 + d_off;
        #pragma unroll
        for (int d = 0; d < 16; d++) {
            int c0 = d * 8 + (int)fn;
            float2 g2 = *(device const float2 *)(g_row + c0);
            float2 o2 = float2(mo[d].thread_elements()[0], mo[d].thread_elements()[1]) * inv_l;
            *(device float2 *)(o_row + c0) = o2 / (1.0f + exp(-g2));
        }
    }
}

template [[host_name("qsa_attend_prefill_m3u_k8")]]
kernel void qsa_attend_prefill_m3u_fmt<2, 0>(
    device const half *, device const void *, device const void *, device const float *, device float *,
    constant QsaFullArgs &, device const float *, device const float *, threadgroup char *, uint3, uint3, ushort, ushort);
template [[host_name("qsa_attend_prefill_m3u_kv8")]]
kernel void qsa_attend_prefill_m3u_fmt<2, 2>(
    device const half *, device const void *, device const void *, device const float *, device float *,
    constant QsaFullArgs &, device const float *, device const float *, threadgroup char *, uint3, uint3, ushort, ushort);

#endif


// ============================================================================
// 5. Parallel 2-Stage GPU Argmax (248K or 98K in ~0.05 ms!)
// ============================================================================

kernel void argmax_f32_s1(
        device const float *logits   [[buffer(0)]],
        device       float *part_val [[buffer(1)]],
        device       int   *part_idx [[buffer(2)]],
        constant     uint  &V        [[buffer(3)]],
        constant     uint  &T        [[buffer(4)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint2 lid2                   [[thread_position_in_threadgroup]]) {
    const uint lid = lid2.x;
    const uint blk = tgid.x;
    const uint t   = tgid.y;
    if (t >= T) return;
    device const float *row = logits + (size_t)t * V;
    float best_v = -1e30f;
    int   best_i = 0;
    const uint stride = 256u * 256u;
    for (uint i = blk * 256u + lid; i < V; i += stride) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = (int)i; }
    }
    threadgroup float sh_v[256];
    threadgroup int   sh_i[256];
    sh_v[lid] = best_v;
    sh_i[lid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128; off > 0; off >>= 1) {
        if (lid < off && sh_v[lid + off] > sh_v[lid]) {
            sh_v[lid] = sh_v[lid + off];
            sh_i[lid] = sh_i[lid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) {
        part_val[(size_t)t * 256 + blk] = sh_v[0];
        part_idx[(size_t)t * 256 + blk] = sh_i[0];
    }
}

kernel void argmax_f32_s2(
        device const float *part_val [[buffer(0)]],
        device const int   *part_idx [[buffer(1)]],
        device       int   *out_idx  [[buffer(2)]],
        constant     uint  &T        [[buffer(3)]],
        uint tgid                    [[threadgroup_position_in_grid]],
        uint lid                     [[thread_position_in_threadgroup]]) {
    const uint t = tgid;
    if (t >= T) return;
    threadgroup float sh_v[256];
    threadgroup int   sh_i[256];
    sh_v[lid] = part_val[(size_t)t * 256 + lid];
    sh_i[lid] = part_idx[(size_t)t * 256 + lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128; off > 0; off >>= 1) {
        if (lid < off && sh_v[lid + off] > sh_v[lid]) {
            sh_v[lid] = sh_v[lid + off];
            sh_i[lid] = sh_i[lid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) out_idx[t] = sh_i[0];
}

// (GDN recurrence kernels below compile for NAX builds too: M5 Max port, Q4H_NAX_GDN)
// ============================================================================
// M3 Ultra (Apple9, no NAX) Register-Resident C=8 GDN Recurrence (zero shmem, zero TG barriers)
//   Stage 1 (gdn_prep_qk_m3u): in-place L2-norm Q (with 1/sqrt(128)) & K in conv_out,
//                              and compute beta & log_g in ba_in once across all 16 dv_tiles.
//   Stage 2 (gdn_recur_c8_m3u): 1 simdgroup per (head, dv_tile=8) = 512 SGs, S_tile[16]
//                              kept 100% in registers, Neumann (I+M)(I+M^2)(I+M^4) inverse.
// ============================================================================
kernel void gdn_prep_qk_m3u(
        device       float *conv_out [[buffer(0)]], // [T, 8192]: Q[0..2047], K[2048..4095], V[4096..8191]
        device       float *ba_in    [[buffer(1)]], // [T, 64]: beta[0..31], log_g[32..63]
        device const float *ssm_a    [[buffer(2)]], // [32]
        device const float *ssm_dt   [[buffer(3)]], // [32]
        constant     uint  &T        [[buffer(4)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x; // 0..31: 0..15 -> Q, 16..31 -> K
    const uint t = tgpig.y;
    if (t >= T) return;

    if (h < 16u) {
        device float4 *qp = (device float4 *)(conv_out + (size_t)t * 8192 + h * 128 + tiisg * 4);
        float4 qv = *qp;
        float q2 = simd_sum(dot(qv, qv));
        *qp = qv * (rsqrt(q2 + 1e-6f) * rsqrt(128.0f));
        if (h == 0u) {
            float b_raw = ba_in[(size_t)t * 64 + tiisg];
            float a_raw = ba_in[(size_t)t * 64 + 32 + tiisg];
            float x_sp  = a_raw + ssm_dt[tiisg];
            float sp    = (x_sp > 20.0f) ? x_sp : log(1.0f + exp(x_sp));
            ba_in[(size_t)t * 64 + tiisg]      = 1.0f / (1.0f + exp(-b_raw));
            ba_in[(size_t)t * 64 + 32 + tiisg] = clamp(sp * ssm_a[tiisg], -20.0f, 0.0f);
        }
    } else {
        const uint kh = h - 16u;
        device float4 *kp = (device float4 *)(conv_out + (size_t)t * 8192 + 2048 + kh * 128 + tiisg * 4);
        float4 kv = *kp;
        float k2 = simd_sum(dot(kv, kv));
        *kp = kv * rsqrt(k2 + 1e-6f);
    }
}

static inline simdgroup_half8x8 f32_to_f16_sg(simdgroup_float8x8 m) {
    simdgroup_half8x8 h;
    h.thread_elements()[0] = half(m.thread_elements()[0]);
    h.thread_elements()[1] = half(m.thread_elements()[1]);
    return h;
}

template <bool CHECK_BOUNDS>
static inline void gdn_c8_step_m3u(
        device const float *conv_out,
        device const float *ba_in,
        device       float *gdn_out,
        threadgroup  half  *sh_k,
        threadgroup  half  *sh_q,
        thread simdgroup_float8x8 *S_tile,
        uint h, uint kh_idx, uint dv_idx,
        int t0, short valid_rows,
        ushort tid, ushort tiisg, short fm, short fn) {
    // Coalesced load of K[8, 128] and Q[8, 128] -> half in 4 KB shmem (64 threads, 4 float4 loads each!)
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int idx4 = m * 64 + (int)tid; // 0..255
        const int row  = idx4 >> 5;         // 0..7
        const int col4 = idx4 & 31;         // 0..31
        if (!CHECK_BOUNDS || row < valid_rows) {
            const size_t base = (size_t)(t0 + row) * 8192 + kh_idx * 128 + col4 * 4;
            ((threadgroup half4 *)sh_q)[idx4] = half4(*(device const float4 *)(conv_out + base));
            ((threadgroup half4 *)sh_k)[idx4] = half4(*(device const float4 *)(conv_out + base + 2048));
        } else {
            ((threadgroup half4 *)sh_q)[idx4] = half4(0.0h);
            ((threadgroup half4 *)sh_k)[idx4] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_val = (tiisg < (ushort)valid_rows) ? ba_in[(size_t)(t0 + (int)tiisg) * 64 + 32 + h] : 0.0f;
    float gamma_val = simd_prefix_inclusive_sum(g_val);
    float gamma_fm   = simd_shuffle(gamma_val, (ushort)fm);
    float gamma_fn   = simd_shuffle(gamma_val, (ushort)fn);
    float gamma_fn1  = simd_shuffle(gamma_val, (ushort)(fn + 1));
    float gamma_last = simd_shuffle(gamma_val, (ushort)(valid_rows - 1));

    float beta_val = (tiisg < (ushort)valid_rows) ? ba_in[(size_t)(t0 + (int)tiisg) * 64 + h] : 0.0f;
    float beta_fm  = simd_shuffle(beta_val, (ushort)fm);

    const float exp_fm           = fast::exp(gamma_fm);
    const float exp_last         = fast::exp(gamma_last);
    const float exp_fmdfn_str    = (fm >  fn)     ? fast::exp(gamma_fm - gamma_fn)  : 0.0f;
    const float exp_fmdfn1_str   = (fm >  fn + 1) ? fast::exp(gamma_fm - gamma_fn1) : 0.0f;
    const float exp_fmdfn_inc    = (fm >= fn)     ? fast::exp(gamma_fm - gamma_fn)  : 0.0f;
    const float exp_fmdfn1_inc   = (fm >= fn + 1) ? fast::exp(gamma_fm - gamma_fn1) : 0.0f;
    const half  exp_ldfn_h       = half((fn     < valid_rows) ? fast::exp(gamma_last - gamma_fn)  : 0.0f);
    const half  exp_ldfn1_h      = half((fn + 1 < valid_rows) ? fast::exp(gamma_last - gamma_fn1) : 0.0f);

    device const float *v_base = conv_out + (size_t)t0 * 8192 + 4096 + h * 128 + dv_idx;

    // 1. K @ K^T using 2x-rate simdgroup_half8x8 -> float8x8 directly from sh_k!
    simdgroup_float8x8 KKt = make_filled_simdgroup_matrix<float, 8>(0.0f);
    #pragma unroll
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_half8x8 kh, kth;
        simdgroup_load(kh,  sh_k + dt * 8, 128, 0, false);
        simdgroup_load(kth, sh_k + dt * 8, 128, 0, true);
        simdgroup_multiply_accumulate(KKt, kh, kth, KKt);
    }

    // 2. Invert (I + A) = (I - M)^-1 = (I + M)(I + M^2)(I + M^4) in FP32
    simdgroup_float8x8 M_t;
    M_t.thread_elements()[0] = -KKt.thread_elements()[0] * beta_fm * exp_fmdfn_str;
    M_t.thread_elements()[1] = -KKt.thread_elements()[1] * beta_fm * exp_fmdfn1_str;
    simdgroup_float8x8 M1 = M_t;
    M1.thread_elements()[0] += (fm == fn)     ? 1.0f : 0.0f;
    M1.thread_elements()[1] += (fm == fn + 1) ? 1.0f : 0.0f;
    simdgroup_float8x8 M2;
    simdgroup_multiply(M2, M_t, M_t);
    simdgroup_float8x8 M2pI = M2;
    M2pI.thread_elements()[0] += (fm == fn)     ? 1.0f : 0.0f;
    M2pI.thread_elements()[1] += (fm == fn + 1) ? 1.0f : 0.0f;
    simdgroup_float8x8 T2;
    simdgroup_multiply(T2, M1, M2pI);
    simdgroup_float8x8 M4;
    simdgroup_multiply(M4, M2, M2);
    M4.thread_elements()[0] += (fm == fn)     ? 1.0f : 0.0f;
    M4.thread_elements()[1] += (fm == fn + 1) ? 1.0f : 0.0f;
    simdgroup_float8x8 Tinv;
    simdgroup_multiply(Tinv, T2, M4);
    const simdgroup_half8x8 Tinv_h = f32_to_f16_sg(Tinv);

    // 3. WS = (Tinv @ diag(beta * exp(gamma)) @ K) @ S using half8x8 MMA!
    const half be_fm_h = half(beta_fm * exp_fm);
    simdgroup_float8x8 WS = make_filled_simdgroup_matrix<float, 8>(0.0f);
    #pragma unroll
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_half8x8 kh, wh;
        simdgroup_load(kh, sh_k + dt * 8, 128, 0, false);
        kh.thread_elements()[0] *= be_fm_h;
        kh.thread_elements()[1] *= be_fm_h;
        simdgroup_multiply(wh, Tinv_h, kh);
        simdgroup_multiply_accumulate(WS, wh, f32_to_f16_sg(S_tile[dt]), WS);
    }

    // 4. delta = Tinv @ (beta * V) - WS
    simdgroup_half8x8 V_h;
    if (CHECK_BOUNDS) {
        if (fm < valid_rows) {
            float2 vv = *(device const float2 *)(v_base + (size_t)fm * 8192 + fn) * beta_fm;
            V_h.thread_elements()[0] = half(vv.x);
            V_h.thread_elements()[1] = half(vv.y);
        } else {
            V_h.thread_elements()[0] = 0.0h;
            V_h.thread_elements()[1] = 0.0h;
        }
    } else {
        float2 vv = *(device const float2 *)(v_base + (size_t)fm * 8192 + fn) * beta_fm;
        V_h.thread_elements()[0] = half(vv.x);
        V_h.thread_elements()[1] = half(vv.y);
    }
    simdgroup_float8x8 U_t = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_multiply_accumulate(U_t, Tinv_h, V_h, U_t);
    simdgroup_float8x8 delta;
    delta.thread_elements()[0] = U_t.thread_elements()[0] - WS.thread_elements()[0];
    delta.thread_elements()[1] = U_t.thread_elements()[1] - WS.thread_elements()[1];
    const simdgroup_half8x8 delta_h = f32_to_f16_sg(delta);

    // 5. O = (exp(gamma) * Q) @ S + tril_incl(Q @ K^T * exp(gamma_i - gamma_j)) @ delta
    const half exp_fm_h = half(exp_fm);
    simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 QKt = make_filled_simdgroup_matrix<float, 8>(0.0f);
    #pragma unroll
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_half8x8 qh, kth;
        simdgroup_load(qh,  sh_q + dt * 8, 128, 0, false);
        simdgroup_load(kth, sh_k + dt * 8, 128, 0, true);
        simdgroup_multiply_accumulate(QKt, qh, kth, QKt);
        qh.thread_elements()[0] *= exp_fm_h;
        qh.thread_elements()[1] *= exp_fm_h;
        simdgroup_multiply_accumulate(tmp, qh, f32_to_f16_sg(S_tile[dt]), tmp);
    }
    simdgroup_half8x8 QKt_h;
    QKt_h.thread_elements()[0] = half(QKt.thread_elements()[0] * exp_fmdfn_inc);
    QKt_h.thread_elements()[1] = half(QKt.thread_elements()[1] * exp_fmdfn1_inc);
    simdgroup_multiply_accumulate(tmp, QKt_h, delta_h, tmp);
    if (!CHECK_BOUNDS || fm < valid_rows) {
        *(device float2 *)(gdn_out + (size_t)(t0 + (int)fm) * 4096 + h * 128 + dv_idx + fn) =
            float2(tmp.thread_elements()[0], tmp.thread_elements()[1]);
    }

    // 6. S = exp(gamma_last) * S + (exp(gamma_last - gamma_j) * K^T) @ delta (FP32 state accumulation!)
    #pragma unroll
    for (short dt = 0; dt < 16; ++dt) {
        simdgroup_half8x8 kth;
        simdgroup_load(kth, sh_k + dt * 8, 128, 0, true);
        kth.thread_elements()[0] *= exp_ldfn_h;
        kth.thread_elements()[1] *= exp_ldfn1_h;
        S_tile[dt].thread_elements()[0] *= exp_last;
        S_tile[dt].thread_elements()[1] *= exp_last;
        simdgroup_multiply_accumulate(S_tile[dt], kth, delta_h, S_tile[dt]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void gdn_recur_c8_m3u(
        device const float *conv_out [[buffer(0)]],
        device const float *ba_in    [[buffer(1)]],
        device const half  *rec_in   [[buffer(2)]],
        device       half  *rec_out  [[buffer(3)]],
        device       float *gdn_out  [[buffer(4)]],
        constant     GdnArgs &a      [[buffer(5)]],
        threadgroup  half  *shmem    [[threadgroup(0)]], // 2 * 8 * 128 = 2048 halfs = 4096 bytes
        uint2  tgid2 [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint h      = tgid2.x; // 0..31
    const uint dv_idx = (tgid2.y * 2u + (uint)sgitg) * 8u; // 0..120 step 8 (2 SGs/TG -> 256 TGs!)
    const uint kh_idx = h & 15u;
    const ushort tid  = (ushort)sgitg * 32u + tiisg;
    const short fm    = mma_lane_fm(tiisg);
    const short fn    = mma_lane_fn(tiisg);

    threadgroup half *sh_k = shmem;
    threadgroup half *sh_q = shmem + 1024;

    device const half *S_src = rec_in  + (size_t)h * 16384;
    device       half *S_dst = rec_out + (size_t)h * 16384;

    simdgroup_float8x8 S_tile[16];
    #pragma unroll
    for (short dt = 0; dt < 16; ++dt) {
        half2 s2 = *(device const half2 *)(S_src + (size_t)(dt * 8 + fm) * 128 + dv_idx + fn);
        S_tile[dt].thread_elements()[0] = float(s2.x);
        S_tile[dt].thread_elements()[1] = float(s2.y);
    }

    const int n_tok = (int)a.T;
    int t0 = 0;
    for (; t0 + 8 <= n_tok; t0 += 8) {
        gdn_c8_step_m3u<false>(conv_out, ba_in, gdn_out, sh_k, sh_q, S_tile, h, kh_idx, dv_idx, t0, 8, tid, tiisg, fm, fn);
    }
    if (t0 < n_tok) {
        gdn_c8_step_m3u<true>(conv_out, ba_in, gdn_out, sh_k, sh_q, S_tile, h, kh_idx, dv_idx, t0, (short)(n_tok - t0), tid, tiisg, fm, fn);
    }

    #pragma unroll
    for (short dt = 0; dt < 16; ++dt) {
        *(device half2 *)(S_dst + (size_t)(dt * 8 + fm) * 128 + dv_idx + fn) =
            half2(S_tile[dt].thread_elements()[0], S_tile[dt].thread_elements()[1]);
    }
}

// ============================================================================
// M3 Ultra Software-Pipelined 12-Token Register-Resident FP32-State GDN Recurrence:
//   - Grid: (8, 32, 1) -> 256 TGs (DB=16 value rows/TG x 32 heads), NT=128 (4 SGs)
//   - Exact FP32 state in registers (float4 st[4], 8 lanes x 16 = 128 K-dims/row)
//   - 7.7 KB threadgroup memory (half k_s/q_s[12][128] + float v_s/y_s[12][16])
//   - Software-pipelined 12-token block prefetch + batched 4-step simd_shuffle_xor!
// ============================================================================
#define GDN_PIPE12_LOAD_VEC(ARR, DST, ROW) \
    DST[0] = float4(*(threadgroup const half4 *)(&(ARR)[(ROW)][4 * (seg + 0)])); \
    DST[1] = float4(*(threadgroup const half4 *)(&(ARR)[(ROW)][4 * (seg + 8)])); \
    DST[2] = float4(*(threadgroup const half4 *)(&(ARR)[(ROW)][4 * (seg + 16)])); \
    DST[3] = float4(*(threadgroup const half4 *)(&(ARR)[(ROW)][4 * (seg + 24)]));

#define GDN_PIPE12_REDUCE4(BASE) { \
    float4 pqv = float4(pq4[0], pq4[1], pq4[2], pq4[3]); \
    pqv += simd_shuffle_xor(pqv, 4); \
    pqv += simd_shuffle_xor(pqv, 2); \
    pqv += simd_shuffle_xor(pqv, 1); \
    if (seg == 0) { \
        y_s[(BASE) + 0][rg] = pqv.x; \
        y_s[(BASE) + 1][rg] = pqv.y; \
        y_s[(BASE) + 2][rg] = pqv.z; \
        y_s[(BASE) + 3][rg] = pqv.w; \
    } \
}

#define GDN_PIPE12_STEP(T_IDX, HAS_NEXT) { \
    const float4 kc0 = k_next[0], kc1 = k_next[1], kc2 = k_next[2], kc3 = k_next[3]; \
    const float gc = g_next, bc = b_next, vc = v_next; \
    float2 a2 = float2(0.0f); \
    st[0] *= gc; a2 = fma(st[0].xy, kc0.xy, a2); a2 = fma(st[0].zw, kc0.zw, a2); \
    st[1] *= gc; a2 = fma(st[1].xy, kc1.xy, a2); a2 = fma(st[1].zw, kc1.zw, a2); \
    st[2] *= gc; a2 = fma(st[2].xy, kc2.xy, a2); a2 = fma(st[2].zw, kc2.zw, a2); \
    st[3] *= gc; a2 = fma(st[3].xy, kc3.xy, a2); a2 = fma(st[3].zw, kc3.zw, a2); \
    if (HAS_NEXT) { \
        const int nxt = ((T_IDX) + 1 < 12) ? ((T_IDX) + 1) : 11; \
        GDN_PIPE12_LOAD_VEC(k_s, k_next, nxt); \
        g_next = g_s[nxt]; \
        b_next = b_s[nxt]; \
        v_next = v_s[nxt][rg]; \
    } \
    float p = a2.x + a2.y; \
    p += simd_shuffle_xor(p, 4); \
    p += simd_shuffle_xor(p, 2); \
    p += simd_shuffle_xor(p, 1); \
    float4 qc[4]; \
    GDN_PIPE12_LOAD_VEC(q_s, qc, (T_IDX)); \
    const float delta = (vc - p) * bc; \
    float2 o2 = float2(0.0f); \
    st[0] = fma(kc0, float4(delta), st[0]); o2 = fma(st[0].xy, qc[0].xy, o2); o2 = fma(st[0].zw, qc[0].zw, o2); \
    st[1] = fma(kc1, float4(delta), st[1]); o2 = fma(st[1].xy, qc[1].xy, o2); o2 = fma(st[1].zw, qc[1].zw, o2); \
    st[2] = fma(kc2, float4(delta), st[2]); o2 = fma(st[2].xy, qc[2].xy, o2); o2 = fma(st[2].zw, qc[2].zw, o2); \
    st[3] = fma(kc3, float4(delta), st[3]); o2 = fma(st[3].xy, qc[3].xy, o2); o2 = fma(st[3].zw, qc[3].zw, o2); \
    pq4[(T_IDX) & 3] = o2.x + o2.y; \
}

#define GDN_PIPE12_STEP_RED(T_IDX, RED_BASE) { \
    const float4 kc0 = k_next[0], kc1 = k_next[1], kc2 = k_next[2], kc3 = k_next[3]; \
    const float gc = g_next, bc = b_next, vc = v_next; \
    float2 a2 = float2(0.0f); \
    st[0] *= gc; a2 = fma(st[0].xy, kc0.xy, a2); a2 = fma(st[0].zw, kc0.zw, a2); \
    st[1] *= gc; a2 = fma(st[1].xy, kc1.xy, a2); a2 = fma(st[1].zw, kc1.zw, a2); \
    st[2] *= gc; a2 = fma(st[2].xy, kc2.xy, a2); a2 = fma(st[2].zw, kc2.zw, a2); \
    st[3] *= gc; a2 = fma(st[3].xy, kc3.xy, a2); a2 = fma(st[3].zw, kc3.zw, a2); \
    GDN_PIPE12_LOAD_VEC(k_s, k_next, (T_IDX) + 1); \
    g_next = g_s[(T_IDX) + 1]; \
    b_next = b_s[(T_IDX) + 1]; \
    v_next = v_s[(T_IDX) + 1][rg]; \
    GDN_PIPE12_REDUCE4((RED_BASE)); \
    float p = a2.x + a2.y; \
    p += simd_shuffle_xor(p, 4); \
    p += simd_shuffle_xor(p, 2); \
    p += simd_shuffle_xor(p, 1); \
    float4 qc[4]; \
    GDN_PIPE12_LOAD_VEC(q_s, qc, (T_IDX)); \
    const float delta = (vc - p) * bc; \
    float2 o2 = float2(0.0f); \
    st[0] = fma(kc0, float4(delta), st[0]); o2 = fma(st[0].xy, qc[0].xy, o2); o2 = fma(st[0].zw, qc[0].zw, o2); \
    st[1] = fma(kc1, float4(delta), st[1]); o2 = fma(st[1].xy, qc[1].xy, o2); o2 = fma(st[1].zw, qc[1].zw, o2); \
    st[2] = fma(kc2, float4(delta), st[2]); o2 = fma(st[2].xy, qc[2].xy, o2); o2 = fma(st[2].zw, qc[2].zw, o2); \
    st[3] = fma(kc3, float4(delta), st[3]); o2 = fma(st[3].xy, qc[3].xy, o2); o2 = fma(st[3].zw, qc[3].zw, o2); \
    pq4[(T_IDX) & 3] = o2.x + o2.y; \
}

kernel void gdn_recur_pipe12_m3u(
        device const float *conv_out [[buffer(0)]],
        device const float *ba_in    [[buffer(1)]],
        device const half  *rec_in   [[buffer(2)]],
        device       half  *rec_out  [[buffer(3)]],
        device       float *gdn_out  [[buffer(4)]],
        constant     GdnArgs &a      [[buffer(5)]],
        uint2  tgid2 [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    constexpr int TB = 12, DB = 16, NT = 128;
    const uint dv0    = tgid2.x * 16u;
    const uint h      = tgid2.y;
    const uint kh_idx = h & 15u;
    const uint rg     = tid >> 3;
    const uint seg    = tid & 7u;
    const int  T      = (int)a.T;

    threadgroup half  k_s[TB][128];
    threadgroup half  q_s[TB][128];
    threadgroup float v_s[TB][DB];
    threadgroup float y_s[TB][DB];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];

    // Coalesced load of S[h][k=0..127][v=dv0..dv0+15] via k_s (first 2048 halfs = 128x16)!
    device const half *S_src = rec_in  + (size_t)h * 16384u;
    device       half *S_dst = rec_out + (size_t)h * 16384u;
    threadgroup half  *s_tmp = &k_s[0][0];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint idx4 = (uint)(m * NT) + (uint)tid;
        const uint kr   = idx4 >> 2;
        const uint vc4  = idx4 & 3u;
        ((threadgroup half4 *)s_tmp)[idx4] = ((device const half4 *)(S_src + (size_t)kr * 128u + dv0))[vc4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 st[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint k0 = 4u * (seg + (uint)(8 * i));
        st[i] = float4(float(s_tmp[(k0 + 0u) * 16u + rg]),
                       float(s_tmp[(k0 + 1u) * 16u + rg]),
                       float(s_tmp[(k0 + 2u) * 16u + rg]),
                       float(s_tmp[(k0 + 3u) * 16u + rg]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *q_base = conv_out + (size_t)kh_idx * 128u;
    device const float *k_base = conv_out + 2048u + (size_t)kh_idx * 128u;
    device const float *v_base = conv_out + 4096u + (size_t)h * 128u + dv0;
    device       float *y_base = gdn_out  + (size_t)h * 128u + dv0;

    half4  pk[3], pq[3];
    float4 pv = float4(0.0f);
    float  pg = 1.0f, pb = 0.0f;

#define GDN_PIPE12_FETCH(T0N) { \
    const int ttn = min(TB, T - (T0N)); \
    const int lim_kq = ttn * 32; \
    for (int j = 0; j < 3; ++j) { \
        const int p = (int)tid + j * NT; \
        if (p < lim_kq) { \
            const int r = p >> 5, c4 = p & 31; \
            const size_t off = (size_t)((T0N) + r) * 8192u + (size_t)(4 * c4); \
            pk[j] = half4(*(device const float4 *)(k_base + off)); \
            pq[j] = half4(*(device const float4 *)(q_base + off)); \
        } \
    } \
    if ((int)tid < ttn * 4) { \
        const int r = (int)tid >> 2, c4 = (int)tid & 3; \
        pv = *(device const float4 *)(v_base + (size_t)((T0N) + r) * 8192u + (size_t)(4 * c4)); \
    } \
    if ((int)tid < ttn) { \
        const size_t boff = (size_t)((T0N) + (int)tid) * 64u + h; \
        pb = ba_in[boff]; \
        pg = fast::exp(ba_in[boff + 32u]); \
    } \
}

    if (T > 0) GDN_PIPE12_FETCH(0)

    float4 k_next[4];
    float  g_next = 1.0f, b_next = 0.0f, v_next = 0.0f;
    float  pq4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t0 = 0; t0 < T; t0 += TB) {
        const int tt = min(TB, T - t0);
        const int lim_kq = tt * 32;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int p = (int)tid + j * NT;
            if (p < lim_kq) {
                const int r = p >> 5, c4 = p & 31;
                *(threadgroup half4 *)(&k_s[r][4 * c4]) = pk[j];
                *(threadgroup half4 *)(&q_s[r][4 * c4]) = pq[j];
            }
        }
        if ((int)tid < tt * 4) {
            const int r = (int)tid >> 2, c4 = (int)tid & 3;
            *(threadgroup float4 *)(&v_s[r][4 * c4]) = pv;
        }
        if ((int)tid < tt) {
            g_s[tid] = pg;
            b_s[tid] = pb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 + TB < T) GDN_PIPE12_FETCH(t0 + TB)

        GDN_PIPE12_LOAD_VEC(k_s, k_next, 0);
        g_next = g_s[0];
        b_next = b_s[0];
        v_next = v_s[0][rg];

        if (tt == TB) {
            GDN_PIPE12_STEP(0,  true)
            GDN_PIPE12_STEP(1,  true)
            GDN_PIPE12_STEP(2,  true)
            GDN_PIPE12_STEP(3,  true)
            GDN_PIPE12_STEP_RED(4, 0)
            GDN_PIPE12_STEP(5,  true)
            GDN_PIPE12_STEP(6,  true)
            GDN_PIPE12_STEP(7,  true)
            GDN_PIPE12_STEP_RED(8, 4)
            GDN_PIPE12_STEP(9,  true)
            GDN_PIPE12_STEP(10, true)
            GDN_PIPE12_STEP(11, false)
            GDN_PIPE12_REDUCE4(8)
        } else {
            for (int t = 0; t < tt; ++t) {
                const float4 kc0 = k_next[0], kc1 = k_next[1], kc2 = k_next[2], kc3 = k_next[3];
                const float gc = g_next, bc = b_next, vc = v_next;
                float2 a2 = float2(0.0f);
                st[0] *= gc; a2 = fma(st[0].xy, kc0.xy, a2); a2 = fma(st[0].zw, kc0.zw, a2);
                st[1] *= gc; a2 = fma(st[1].xy, kc1.xy, a2); a2 = fma(st[1].zw, kc1.zw, a2);
                st[2] *= gc; a2 = fma(st[2].xy, kc2.xy, a2); a2 = fma(st[2].zw, kc2.zw, a2);
                st[3] *= gc; a2 = fma(st[3].xy, kc3.xy, a2); a2 = fma(st[3].zw, kc3.zw, a2);
                if (t + 1 < tt) {
                    GDN_PIPE12_LOAD_VEC(k_s, k_next, t + 1);
                    g_next = g_s[t + 1];
                    b_next = b_s[t + 1];
                    v_next = v_s[t + 1][rg];
                }
                float p = a2.x + a2.y;
                p += simd_shuffle_xor(p, 4);
                p += simd_shuffle_xor(p, 2);
                p += simd_shuffle_xor(p, 1);
                float4 qc[4];
                GDN_PIPE12_LOAD_VEC(q_s, qc, t);
                const float delta = (vc - p) * bc;
                float2 o2 = float2(0.0f);
                st[0] = fma(kc0, float4(delta), st[0]); o2 = fma(st[0].xy, qc[0].xy, o2); o2 = fma(st[0].zw, qc[0].zw, o2);
                st[1] = fma(kc1, float4(delta), st[1]); o2 = fma(st[1].xy, qc[1].xy, o2); o2 = fma(st[1].zw, qc[1].zw, o2);
                st[2] = fma(kc2, float4(delta), st[2]); o2 = fma(st[2].xy, qc[2].xy, o2); o2 = fma(st[2].zw, qc[2].zw, o2);
                st[3] = fma(kc3, float4(delta), st[3]); o2 = fma(st[3].xy, qc[3].xy, o2); o2 = fma(st[3].zw, qc[3].zw, o2);
                float o = o2.x + o2.y;
                o += simd_shuffle_xor(o, 4);
                o += simd_shuffle_xor(o, 2);
                o += simd_shuffle_xor(o, 1);
                if (seg == 0) y_s[t][rg] = o;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((int)tid < tt * 4) {
            const int r = (int)tid >> 2, c4 = (int)tid & 3;
            *(device float4 *)(y_base + (size_t)(t0 + r) * 4096u + (size_t)(4 * c4)) =
                *(threadgroup float4 *)(&y_s[r][4 * c4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef GDN_PIPE12_FETCH

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint k0 = 4u * (seg + (uint)(8 * i));
        s_tmp[(k0 + 0u) * 16u + rg] = half(st[i].x);
        s_tmp[(k0 + 1u) * 16u + rg] = half(st[i].y);
        s_tmp[(k0 + 2u) * 16u + rg] = half(st[i].z);
        s_tmp[(k0 + 3u) * 16u + rg] = half(st[i].w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint idx4 = (uint)(m * NT) + (uint)tid;
        const uint kr   = idx4 >> 2;
        const uint vc4  = idx4 & 3u;
        ((device half4 *)(S_dst + (size_t)kr * 128u + dv0))[vc4] = ((threadgroup half4 *)s_tmp)[idx4];
    }
}

// 512-TG (16 dv_tiles x 32 heads, DB=8, NT=64) pipelined-12 GDN prefill recurrence for 60-80 core Ultra GPUs:
// eliminates the 3.2-wave tail stall (64/80 cores idle on wave 4) of the 256-TG m3u kernel -> 6.4 waves on M5 Ultra.
kernel void gdn_recur_pipe12_w16(
        device const float *conv_out [[buffer(0)]],
        device const float *ba_in    [[buffer(1)]],
        device const half  *rec_in   [[buffer(2)]],
        device       half  *rec_out  [[buffer(3)]],
        device       float *gdn_out  [[buffer(4)]],
        constant     GdnArgs &a      [[buffer(5)]],
        uint2  tgid2 [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    constexpr int TB = 12, DB = 8, NT = 64;
    const uint dv0    = tgid2.x * 8u;
    const uint h      = tgid2.y;
    const uint kh_idx = h & 15u;
    const uint rg     = tid >> 3;
    const uint seg    = tid & 7u;
    const int  T      = (int)a.T;

    threadgroup half  k_s[TB][128];
    threadgroup half  q_s[TB][128];
    threadgroup float v_s[TB][DB];
    threadgroup float y_s[TB][DB];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];

    // Coalesced load of S[h][k=0..127][v=dv0..dv0+7] via k_s (first 1024 halfs = 256 half4s).
    device const half *S_src = rec_in  + (size_t)h * 16384u;
    device       half *S_dst = rec_out + (size_t)h * 16384u;
    threadgroup half  *s_tmp = &k_s[0][0];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint idx4 = (uint)(m * NT) + (uint)tid;
        const uint kr   = idx4 >> 1;
        const uint vc4  = idx4 & 1u;
        ((threadgroup half4 *)s_tmp)[idx4] = ((device const half4 *)(S_src + (size_t)kr * 128u + dv0))[vc4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 st[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint k0 = 4u * (seg + (uint)(8 * i));
        st[i] = float4(float(s_tmp[(k0 + 0u) * 8u + rg]),
                       float(s_tmp[(k0 + 1u) * 8u + rg]),
                       float(s_tmp[(k0 + 2u) * 8u + rg]),
                       float(s_tmp[(k0 + 3u) * 8u + rg]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *q_base = conv_out + (size_t)kh_idx * 128u;
    device const float *k_base = conv_out + 2048u + (size_t)kh_idx * 128u;
    device const float *v_base = conv_out + 4096u + (size_t)h * 128u + dv0;
    device       float *y_base = gdn_out  + (size_t)h * 128u + dv0;

    half4  pk[6], pq[6];
    float4 pv = float4(0.0f);
    float  pg = 1.0f, pb = 0.0f;

#define GDN_PIPE12_W16_FETCH(T0N) { \
    const int ttn = min(TB, T - (T0N)); \
    const int lim_kq = ttn * 32; \
    for (int j = 0; j < 6; ++j) { \
        const int p = (int)tid + j * NT; \
        if (p < lim_kq) { \
            const int r = p >> 5, c4 = p & 31; \
            const size_t off = (size_t)((T0N) + r) * 8192u + (size_t)(4 * c4); \
            pk[j] = half4(*(device const float4 *)(k_base + off)); \
            pq[j] = half4(*(device const float4 *)(q_base + off)); \
        } \
    } \
    if ((int)tid < ttn * 2) { \
        const int r = (int)tid >> 1, c4 = (int)tid & 1; \
        pv = *(device const float4 *)(v_base + (size_t)((T0N) + r) * 8192u + (size_t)(4 * c4)); \
    } \
    if ((int)tid < ttn) { \
        const size_t boff = (size_t)((T0N) + (int)tid) * 64u + h; \
        pb = ba_in[boff]; \
        pg = fast::exp(ba_in[boff + 32u]); \
    } \
}

    if (T > 0) GDN_PIPE12_W16_FETCH(0)

    float4 k_next[4];
    float  g_next = 1.0f, b_next = 0.0f, v_next = 0.0f;
    float  pq4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t0 = 0; t0 < T; t0 += TB) {
        const int tt = min(TB, T - t0);
        const int lim_kq = tt * 32;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            const int p = (int)tid + j * NT;
            if (p < lim_kq) {
                const int r = p >> 5, c4 = p & 31;
                *(threadgroup half4 *)(&k_s[r][4 * c4]) = pk[j];
                *(threadgroup half4 *)(&q_s[r][4 * c4]) = pq[j];
            }
        }
        if ((int)tid < tt * 2) {
            const int r = (int)tid >> 1, c4 = (int)tid & 1;
            *(threadgroup float4 *)(&v_s[r][4 * c4]) = pv;
        }
        if ((int)tid < tt) {
            g_s[tid] = pg;
            b_s[tid] = pb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 + TB < T) GDN_PIPE12_W16_FETCH(t0 + TB)

        GDN_PIPE12_LOAD_VEC(k_s, k_next, 0);
        g_next = g_s[0];
        b_next = b_s[0];
        v_next = v_s[0][rg];

        if (tt == TB) {
            GDN_PIPE12_STEP(0,  true)
            GDN_PIPE12_STEP(1,  true)
            GDN_PIPE12_STEP(2,  true)
            GDN_PIPE12_STEP(3,  true)
            GDN_PIPE12_STEP_RED(4, 0)
            GDN_PIPE12_STEP(5,  true)
            GDN_PIPE12_STEP(6,  true)
            GDN_PIPE12_STEP(7,  true)
            GDN_PIPE12_STEP_RED(8, 4)
            GDN_PIPE12_STEP(9,  true)
            GDN_PIPE12_STEP(10, true)
            GDN_PIPE12_STEP(11, false)
            GDN_PIPE12_REDUCE4(8)
        } else {
            for (int t = 0; t < tt; ++t) {
                const float4 kc0 = k_next[0], kc1 = k_next[1], kc2 = k_next[2], kc3 = k_next[3];
                const float gc = g_next, bc = b_next, vc = v_next;
                float2 a2 = float2(0.0f);
                st[0] *= gc; a2 = fma(st[0].xy, kc0.xy, a2); a2 = fma(st[0].zw, kc0.zw, a2);
                st[1] *= gc; a2 = fma(st[1].xy, kc1.xy, a2); a2 = fma(st[1].zw, kc1.zw, a2);
                st[2] *= gc; a2 = fma(st[2].xy, kc2.xy, a2); a2 = fma(st[2].zw, kc2.zw, a2);
                st[3] *= gc; a2 = fma(st[3].xy, kc3.xy, a2); a2 = fma(st[3].zw, kc3.zw, a2);
                if (t + 1 < tt) {
                    GDN_PIPE12_LOAD_VEC(k_s, k_next, t + 1);
                    g_next = g_s[t + 1];
                    b_next = b_s[t + 1];
                    v_next = v_s[t + 1][rg];
                }
                float p = a2.x + a2.y;
                p += simd_shuffle_xor(p, 4);
                p += simd_shuffle_xor(p, 2);
                p += simd_shuffle_xor(p, 1);
                float4 qc[4];
                GDN_PIPE12_LOAD_VEC(q_s, qc, t);
                const float delta = (vc - p) * bc;
                float2 o2 = float2(0.0f);
                st[0] = fma(kc0, float4(delta), st[0]); o2 = fma(st[0].xy, qc[0].xy, o2); o2 = fma(st[0].zw, qc[0].zw, o2);
                st[1] = fma(kc1, float4(delta), st[1]); o2 = fma(st[1].xy, qc[1].xy, o2); o2 = fma(st[1].zw, qc[1].zw, o2);
                st[2] = fma(kc2, float4(delta), st[2]); o2 = fma(st[2].xy, qc[2].xy, o2); o2 = fma(st[2].zw, qc[2].zw, o2);
                st[3] = fma(kc3, float4(delta), st[3]); o2 = fma(st[3].xy, qc[3].xy, o2); o2 = fma(st[3].zw, qc[3].zw, o2);
                float o = o2.x + o2.y;
                o += simd_shuffle_xor(o, 4);
                o += simd_shuffle_xor(o, 2);
                o += simd_shuffle_xor(o, 1);
                if (seg == 0) y_s[t][rg] = o;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((int)tid < tt * 2) {
            const int r = (int)tid >> 1, c4 = (int)tid & 1;
            *(device float4 *)(y_base + (size_t)(t0 + r) * 4096u + (size_t)(4 * c4)) =
                *(threadgroup float4 *)(&y_s[r][4 * c4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef GDN_PIPE12_W16_FETCH
#undef GDN_PIPE12_STEP
#undef GDN_PIPE12_STEP_RED
#undef GDN_PIPE12_REDUCE4
#undef GDN_PIPE12_LOAD_VEC

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint k0 = 4u * (seg + (uint)(8 * i));
        s_tmp[(k0 + 0u) * 8u + rg] = half(st[i].x);
        s_tmp[(k0 + 1u) * 8u + rg] = half(st[i].y);
        s_tmp[(k0 + 2u) * 8u + rg] = half(st[i].z);
        s_tmp[(k0 + 3u) * 8u + rg] = half(st[i].w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint idx4 = (uint)(m * NT) + (uint)tid;
        const uint kr   = idx4 >> 1;
        const uint vc4  = idx4 & 1u;
        ((device half4 *)(S_dst + (size_t)kr * 128u + dv0))[vc4] = ((threadgroup half4 *)s_tmp)[idx4];
    }
}

// ============================================================================
// M3 Ultra Fast mHC Mix (FP16 xn_h + MPS mhc_down + vectorized row-major mhc_up_f16)
//   Halves xn DRAM traffic (66 MB vs 133 MB @ 4K), runs mhc_down on MPS FP16,
//   and eliminates 16-iter scalar shmem scatter in mhc_up.
// ============================================================================
kernel void mhc_combine_moe_sh_norm_f16_m3u(
        device       float  *res_hc  [[buffer(0)]],
        device const float  *moe_out [[buffer(1)]],
        device const float  *sh_out  [[buffer(2)]],
        device const float4 *inj     [[buffer(3)]],
        device const float  *weight  [[buffer(4)]],
        device       half   *xn_h    [[buffer(5)]],
        uint t                       [[threadgroup_position_in_grid]],
        uint tid                     [[thread_index_in_threadgroup]]) {
    device float *res = res_hc + (size_t)t * 8192;
    device half  *out = xn_h   + (size_t)t * 8192;
    const float4 gate = 2.0f / (1.0f + exp(-inj[t]));
    float4 row[8];
    float4 sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        const size_t i = (size_t)t * 2048 + d;
        const float v = moe_out[i] + sh_out[i];
        float4 a = {res[d], res[d + 2048], res[d + 4096], res[d + 6144]};
#ifdef Q4_HAS_TENSOR
        volatile float4 delta = gate * v;   // NAX: round before the add, as the standalone combine kernel does
        a += delta;
#else
        a += gate * v;
#endif
        res[d]        = a.x;
        res[d + 2048] = a.y;
        res[d + 4096] = a.z;
        res[d + 6144] = a.w;
        row[k] = a;
        sum += a * a;
    }
    threadgroup float4 partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float4 inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        const float4 a = row[k] * inv;
        out[d]        = half(a.x * weight[d]);
        out[d + 2048] = half(a.y * weight[d + 2048]);
        out[d + 4096] = half(a.z * weight[d + 4096]);
        out[d + 6144] = half(a.w * weight[d + 6144]);
    }
}

kernel void mhc_combine_single_norm_f16_m3u(
        device       float  *res_hc   [[buffer(0)]],
        device const float  *attn_out [[buffer(1)]],
        device const float4 *inj      [[buffer(2)]],
        device const float  *weight   [[buffer(3)]],
        device       half   *xn_h     [[buffer(4)]],
        uint t                        [[threadgroup_position_in_grid]],
        uint tid                      [[thread_index_in_threadgroup]]) {
    device float *res = res_hc + (size_t)t * 8192;
    device half  *out = xn_h   + (size_t)t * 8192;
    const float4 gate = 2.0f / (1.0f + exp(-inj[t]));
    float4 row[8];
    float4 sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        const float v = attn_out[(size_t)t * 2048 + d];
        float4 a = {res[d], res[d + 2048], res[d + 4096], res[d + 6144]};
#ifdef Q4_HAS_TENSOR
        volatile float4 delta = gate * v;   // NAX: round before the add, as the standalone combine kernel does
        a += delta;
#else
        a += gate * v;
#endif
        res[d]        = a.x;
        res[d + 2048] = a.y;
        res[d + 4096] = a.z;
        res[d + 6144] = a.w;
        row[k] = a;
        sum += a * a;
    }
    threadgroup float4 partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float4 inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        const float4 a = row[k] * inv;
        out[d]        = half(a.x * weight[d]);
        out[d + 2048] = half(a.y * weight[d + 2048]);
        out[d + 4096] = half(a.z * weight[d + 4096]);
        out[d + 6144] = half(a.w * weight[d + 6144]);
    }
}

kernel void mhc_norm_f16_m3u(
        device const float *res_hc [[buffer(0)]],
        device const float *weight [[buffer(1)]],
        device       half  *xn_h   [[buffer(2)]],
        uint t                     [[threadgroup_position_in_grid]],
        uint tid                   [[thread_index_in_threadgroup]]) {
    device const float *res = res_hc + (size_t)t * 8192;
    device       half  *out = xn_h   + (size_t)t * 8192;
    float4 row[8];
    float4 sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        float4 a = {res[d], res[d + 2048], res[d + 4096], res[d + 6144]};
        row[k] = a;
        sum += a * a;
    }
    threadgroup float4 partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float4 inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = tid + k * 256;
        const float4 a = row[k] * inv;
        out[d]        = half(a.x * weight[d]);
        out[d + 2048] = half(a.y * weight[d + 2048]);
        out[d + 4096] = half(a.z * weight[d + 4096]);
        out[d + 6144] = half(a.w * weight[d + 6144]);
    }
}

// The M5 Max (NAX) mix through MPS FP16 GEMM reuses the dequant and activation kernels below and adds the final
// gate + mix: cur = 0.25 * sum_h xn[h] * sigmoid(gate[h] * scale[h]), gate = MPS(lo_f16, up weights) in FP32.
kernel void mhc_mix_f16_nax(
        device const half4  *xn      [[buffer(0)]], // [T, 4, 2048] fp16
        device const float4 *gate    [[buffer(1)]], // [T, 4 * 2048] raw up projection
        device const float4 *w_up_sc [[buffer(2)]], // [4 * 2048]
        device       float4 *cur     [[buffer(3)]], // [T, 2048]
        constant     uint   &T       [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint d4 = gid.x, tok = gid.y;
    if (d4 >= 512u || tok >= T) return;
    const size_t base = (size_t)tok * 2048u + d4;
    float4 acc = 0.0f;
    #pragma unroll
    for (uint h = 0; h < 4u; ++h) {
        const float4 g = gate[base + h * 512u] * w_up_sc[h * 512u + d4];
        acc += float4(xn[base + h * 512u]) / (1.0f + exp(-g));
    }
    cur[(size_t)tok * 512u + d4] = acc * 0.25f;
}

// Up weights with their row scale folded in, so the MPS up projection can return FP16 gate logits directly.
kernel void mhc_deq_up_q8_sc_f16_nax(
        device const char4 *w_q8  [[buffer(0)]], // [8192, 256]
        device const float *w_sc  [[buffer(1)]], // [8192]
        device       half4 *w_f16 [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) { // (k4 0..63, row 0..8191)
    if (gid.x >= 64u || gid.y >= 8192u) return;
    const uint i = gid.y * 64u + gid.x;
    w_f16[i] = half4(float4(w_q8[i]) * w_sc[gid.y]);
}

kernel void mhc_mix_f16g_nax(
        device const half4  *xn   [[buffer(0)]], // [T, 4, 2048] fp16
        device const half4  *gate [[buffer(1)]], // [T, 4 * 2048] fp16 gate logits (scale applied)
        device       float4 *cur  [[buffer(2)]], // [T, 2048]
        constant     uint   &T    [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint d4 = gid.x, tok = gid.y;
    if (d4 >= 512u || tok >= T) return;
    const size_t base = (size_t)tok * 2048u + d4;
    float4 acc = 0.0f;
    #pragma unroll
    for (uint h = 0; h < 4u; ++h)
        acc += float4(xn[base + h * 512u]) / (1.0f + exp(-float4(gate[base + h * 512u])));
    cur[(size_t)tok * 512u + d4] = acc * 0.25f;
}

kernel void mhc_deq_q8_f16_m3u(
        device const char4 *w_q8  [[buffer(0)]],
        device       half4 *w_f16 [[buffer(1)]],
        constant     uint  &n4    [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
    if (i < n4) w_f16[i] = half4(w_q8[i]);
}

kernel void mhc_down_act_f16_m3u(
        device const float *lo_raw  [[buffer(0)]], // [T, 260]
        device const float *w_di_sc [[buffer(1)]], // [260]
        device       half  *lo_f16  [[buffer(2)]], // [T, 256]
        device       float *inj_out [[buffer(3)]], // [T, 4]
        constant     uint  &T       [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x; // 0..259
    const uint tok = gid.y; // 0..T-1
    if (col >= 260u || tok >= T) return;
    const float v = lo_raw[(size_t)tok * 260 + col] * (w_di_sc[col] * 0.25f);
    if (col < 256u) lo_f16[(size_t)tok * 256 + col] = half(v / (1.0f + fast::exp(-v)));
    else            inj_out[(size_t)tok * 4 + (col - 256u)] = v;
}

// Fused ShExp SwiGLU from MPS FP16 [T, 1024] -> FP16 [T, 512] (directly feeds sh_down reuse_x_f16=true!)
kernel void shexp_swiglu_f16_m3u(
        device const half4 *gu_f16  [[buffer(0)]], // [T, 256] half4 (0..127 gate, 128..255 up)
        device       half4 *act_f16 [[buffer(1)]], // [T, 128] half4
        constant     uint  &T       [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint d4  = gid.x; // 0..127
    const uint tok = gid.y; // 0..T-1
    if (d4 >= 128u || tok >= T) return;
    const float4 g = float4(gu_f16[(size_t)tok * 256u + d4]);
    const float4 u = float4(gu_f16[(size_t)tok * 256u + 128u + d4]);
    act_f16[(size_t)tok * 128u + d4] = half4((g / (1.0f + fast::exp(-g))) * u);
}

#ifndef Q4_HAS_TENSOR   // M3U only from here
// GPU-side MTP eh_in prep directly to FP16 [T, 4, 4096] (eliminates CPU loop + 16 sync bubbles in MtpCu!)
struct MtpEhArgsM3u {
    uint T;
    uint saved_off;
    uint use_pending_t0;
    uint _pad;
};

kernel void mtp_fill_eh_in_f16_m3u(
        device const int    *tok_ids   [[buffer(0)]], // [T]
        device const ushort *tok_embd  [[buffer(1)]], // [vocab, 2048] bf16
        device const float  *saved_h   [[buffer(2)]], // [N, 8192]
        device const float  *pend_h    [[buffer(3)]], // [8192]
        device const float  *w_enorm   [[buffer(4)]], // [2048]
        device const float  *w_hnorm   [[buffer(5)]], // [8192]
        device       half   *eh_in_f16 [[buffer(6)]], // [T, 4, 4096] half
        constant MtpEhArgsM3u &a       [[buffer(7)]],
        uint  t   [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    if (t >= a.T) return;
    const uint tok = (uint)tok_ids[t];
    device const ushort *bf16 = tok_embd + (size_t)tok * 2048u;

    // 1. Load & RMSNorm token embedding -> sh_e[2048] half (8 elems/thread)
    float ev[8];
    float sse = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = tid + k * 256u;
        float v = as_type<float>(uint(bf16[d]) << 16);
        ev[k] = v;
        sse += v * v;
    }
    threadgroup float red[8];
    const uint sg = tid >> 5, lane = tid & 31u;
    float s_sg = simd_sum(sse);
    if (lane == 0u) red[sg] = s_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_e = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot_e += red[i];
    const float ie = rsqrt(tot_e / 2048.0f + 1e-6f);

    threadgroup half sh_e[2048];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = tid + k * 256u;
        sh_e[d] = half(ev[k] * ie * w_enorm[d]);
    }

    // 2. Load & RMSNorm hidden state h[8192] (32 elems/thread = 8 float4s)
    const uint g_t = a.saved_off + t;
    device const float *h_ptr = (a.use_pending_t0 != 0u && g_t == 0u)
        ? pend_h
        : (saved_h + (size_t)(a.use_pending_t0 != 0u ? (g_t - 1u) : g_t) * 8192u);

    float4 hv[8];
    float ssh = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint idx4 = tid + k * 256u; // 0..2047 float4s
        float4 v = ((device const float4 *)h_ptr)[idx4];
        hv[k] = v;
        ssh += dot(v, v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float h_sg = simd_sum(ssh);
    if (lane == 0u) red[sg] = h_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_h = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot_h += red[i];
    const float ih = rsqrt(tot_h / 8192.0f + 1e-6f);

    // 3. Write eh_in_f16[t, c=0..3, 0..4095] (first 2048 = sh_e, second 2048 = h_norm)
    device half4 *dst4 = (device half4 *)(eh_in_f16 + (size_t)t * 16384u);
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        // 512 half4s of e + 512 half4s of h per stream c
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint d4 = tid + p * 256u; // 0..511
            dst4[c * 1024u + d4] = ((threadgroup half4 *)sh_e)[d4];
            const uint h_idx4 = c * 512u + d4;
            const float4 wn = ((device const float4 *)w_hnorm)[h_idx4];
            dst4[c * 1024u + 512u + d4] = half4(hv[c * 2u + p] * ih * wn);
        }
    }
}

kernel void m4_hc_up_mix_q8_f16_m3u(
        device const half  *xn_h    [[buffer(0)]], // [T, 4, 2048] half
        device const half  *lo_f16  [[buffer(1)]], // [T, 256] half
        device const char  *w_up_q8 [[buffer(2)]], // [4, 2048, 256] int8
        device const float *w_up_sc [[buffer(3)]], // [4, 2048] float
        device       float *cur_f32 [[buffer(4)]], // [T, 2048] float
        constant     uint  &T       [[buffer(5)]],
        threadgroup  char  *shmem   [[threadgroup(0)]], // 8192 bytes (4 TGs/core high occupancy!)
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NR1 = 32, NK = 32, NL0 = 2, NL1 = 4;
    threadgroup half *sa = (threadgroup half *)(shmem);
    threadgroup half *sb = (threadgroup half *)(shmem + NR0 * NK * sizeof(half));

    const int r0 = (int)tgpig.y * NR0;
    const int r1 = (int)tgpig.x * NR1;
    const short nr1 = ((int)T - r1 < NR1) ? (short)((int)T - r1) : (short)NR1;
    const short lr0 = (short)(tiitg / NL0);
    const short lr1 = ((short)(tiitg / NL1) < nr1) ? (short)(tiitg / NL1) : (short)(nr1 - 1);
    const short il0 = (short)(tiitg % NL0);

    const short sx_a_base = 2 * il0;
    const short sy_a      = lr0 / 8;
    const short lx_a      = lr0 % 8;
    const short ib_b      = 4 * (short)(tiitg % NL1) + (short)(tiitg / NL1) / 8;
    const short ly_b      = (short)(tiitg / NL1) % 8;
    const short iy        = 8 * (short)(tiitg % NL1);

    const int row_base = (int)(sgitg >> 1) * 16 + (int)mma_lane_fm(tiisg);
    const int col_base = (int)(sgitg & 1)  * 32 + (int)mma_lane_fn(tiisg);

    float2 mix_reg[8];
    #pragma unroll
    for (short i = 0; i < 8; i++) mix_reg[i] = float2(0.0f);

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];

    for (int h = 0; h < 4; h++) {
        simdgroup_float8x8 mc[8];
        #pragma unroll
        for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

        device const char *x = w_up_q8 + (size_t)(h * 2048 + r0 + lr0) * 256 + 16 * il0;
        device const half *y = lo_f16  + (size_t)(r1 + lr1) * 256 + iy;

        for (int loop_k = 0; loop_k < 256; loop_k += NK) {
            device const char4 *q4 = (device const char4 *)x;
            half4x4 temp_a = half4x4(half4(q4[0]), half4(q4[1]), half4(q4[2]), half4(q4[3]));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (short i = 0; i < 16; i++) {
                const short sx = sx_a_base + (i >> 3);
                const short ly = i & 7;
                const short ib = 8 * sx + sy_a;
                *(sa + 64 * ib + 8 * ly + lx_a) = temp_a[i >> 2][i & 3];
            }
            device const half4 *y4 = (device const half4 *)y;
            *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 0) = y4[0];
            *(threadgroup half4 *)(sb + 64 * ib_b + 8 * ly_b + 4) = y4[1];

            x += NK;
            y += NK;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *lsma = sa + 4 * 64 * (sgitg & 1);
            threadgroup const half *lsmb = sb + 2 * 64 * (sgitg >> 1);
            #pragma unroll
            for (short ik = 0; ik < NK / 8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3], mc[i]);
                lsma += 8 * 64;
                lsmb += 4 * 64;
            }
        }

        // Direct register epilogue: ZERO simdgroup_store, ZERO epilogue barriers, 8 KB shmem!
        #pragma unroll
        for (short i = 0; i < 8; i++) {
            const int j = row_base + (int)(i >> 2) * 8;
            const int c = col_base + (int)(i & 3)  * 8;
            if (j < (int)nr1) {
                const float2 sc2 = *(device const float2 *)(w_up_sc + h * 2048 + r0 + c);
                const float2 g2  = float2(mc[i].thread_elements()[0], mc[i].thread_elements()[1]) * sc2;
                const float2 x2  = float2(*(device const half2 *)(xn_h + ((size_t)(r1 + j) * 4 + h) * 2048 + r0 + c));
                mix_reg[i] += x2 / (1.0f + fast::exp(-g2));
            }
        }
    }

    #pragma unroll
    for (short i = 0; i < 8; i++) {
        const int j = row_base + (int)(i >> 2) * 8;
        const int c = col_base + (int)(i & 3)  * 8;
        if (j < (int)nr1) {
            *(device float2 *)(cur_f32 + (size_t)(r1 + j) * 2048 + r0 + c) = mix_reg[i] * 0.25f;
        }
    }
}

#endif // !Q4_HAS_TENSOR (M3U-only dense kernels end here)

// ============================================================================
// M3 Ultra Native Qwen4 QSA Top-512 Block-4 Sparse Attention (Prefill + Decode)
//   Keeps QSA O(N) past 2K context (top-512 blocks of 4 = 2048 keys + local causal block).
// ============================================================================
struct QsaIdxBatchArgs {
    uint pos_start;
    uint T;
    uint n_qblk;
    uint n_kblk;
};

kernel void qsa_index_query_batch_m3u(
        device const float *raw   [[buffer(0)]], // [T, 4, 128]
        device const float *norm  [[buffer(1)]], // [128]
        device       half  *query [[buffer(2)]], // [T, 4, 128]
        constant     QsaFullArgs &a [[buffer(3)]],
        device const uint4 *pos3  [[buffer(4)]],
        uint2 group [[threadgroup_position_in_grid]], // (h=0..3, t=0..T-1)
        uint  d     [[thread_index_in_threadgroup]]) {
    const uint h = group.x;
    const uint t = group.y;
    if (h >= 4u || t >= a.T) return;
    threadgroup float scratch[68];
    const size_t i = ((size_t)t * 4u + h) * 128u + d;
    query[i] = qsa_index_norm(raw[i], norm, a.pos_start + t, d, pos3, scratch);
}

// 4-SG simdgroup_half8x8 block-4 query x block-4 key indexer scoring:
// Grid: (ceil(n_kblk / 64), n_qblk, 1), TG: (32, 4, 1), shmem = 8192 B.
kernel void qsa_index_scores_blk4_m3u(
        device const half *query  [[buffer(0)]], // [T, 4, 128] = [n_qblk, 16, 128]
        device const half *pool   [[buffer(1)]], // [n_kblk, 128]
        device       uint *scores [[buffer(2)]], // [n_qblk, n_kblk]
        constant QsaIdxBatchArgs &a [[buffer(3)]],
        threadgroup  char *shmem  [[threadgroup(0)]], // 8192 B
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint kb0 = tgpig.x * 64u;
    const uint qb  = tgpig.y;
    if (qb >= a.n_qblk) return;
    const uint t0 = qb * 4u;
    const uint n_vis = (a.pos_start + t0) / 4u;
    if (n_vis <= 512u || kb0 >= n_vis) return;

    const uint valid_qrows = min(16u, (a.T - t0) * 4u);
    threadgroup half *sh_q = (threadgroup half *)(shmem);         // 16 * 128 * 2 = 4096 B
    threadgroup half *sh_k = (threadgroup half *)(shmem + 4096);  // 64 * 32  * 2 = 4096 B

    // Load Q[16, 128] once (512 half4s / 128 threads = 4 half4 loads/thread)
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint idx4 = (uint)(m * 128) + (uint)tiitg;
        const uint qr   = idx4 >> 5;
        const uint c4   = idx4 & 31u;
        ((threadgroup half4 *)sh_q)[idx4] = (qr < valid_qrows)
            ? ((device const half4 *)(query + ((size_t)t0 * 4u + qr) * 128u))[c4]
            : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short sg_row = (short)(sgitg >> 1); // 0..1 (8 query rows)
    const short sg_col = (short)(sgitg & 1);  // 0..1 (32 key blocks)
    simdgroup_float8x8 mc[4];
    #pragma unroll
    for (short c = 0; c < 4; ++c) mc[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    #pragma unroll
    for (short d0 = 0; d0 < 128; d0 += 32) {
        // Load K_pool[kb0..kb0+63, d0..d0+31] (512 half4s / 128 threads = 4 half4s/thread)
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint idx4 = (uint)(m * 128) + (uint)tiitg;
            const uint kr   = idx4 >> 3; // 0..63
            const uint kc4  = idx4 & 7u; // 0..7
            const uint kb   = kb0 + kr;
            ((threadgroup half4 *)sh_k)[idx4] = (kb < n_vis)
                ? ((device const half4 *)(pool + (size_t)kb * 128u + d0))[kc4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (short dk = 0; dk < 4; ++dk) {
            simdgroup_half8x8 mq;
            simdgroup_load(mq, sh_q + (sg_row * 8) * 128 + d0 + dk * 8, 128, 0, false);
            #pragma unroll
            for (short c = 0; c < 4; ++c) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sh_k + (sg_col * 32 + c * 8) * 32 + dk * 8, 32, 0, true);
                simdgroup_multiply_accumulate(mc[c], mq, mk, mc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ReLU in registers and store to sh_s[16, 64] (4096 B float, reuses sh_q!)
    threadgroup float *sh_s = (threadgroup float *)(shmem);
    #pragma unroll
    for (short c = 0; c < 4; ++c) {
        mc[c].thread_elements()[0] = max(0.0f, mc[c].thread_elements()[0]);
        mc[c].thread_elements()[1] = max(0.0f, mc[c].thread_elements()[1]);
        simdgroup_store(mc[c], sh_s + (sg_row * 8) * 64 + sg_col * 32 + c * 8, 64, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiitg < 64u) {
        const uint kb = kb0 + (uint)tiitg;
        if (kb < n_vis) {
            float total = 0.0f;
            for (uint r = 0; r < valid_qrows; ++r) total += sh_s[r * 64u + tiitg];
            scores[(size_t)qb * a.n_kblk + kb] = (total > 0.0f) ? as_type<uint>(total) : 0u;
        }
    }
}

// Fast 2-read 11-bit + shmem-compact top-512 block selector for prefill (1 TG/qblk) or decode (1 TG/token).
// When IS_DEC == 0: stride=512, n_vis = (pos_start + idx*4)/4.
// When IS_DEC == 1: stride=513, n_vis = (pos_start + idx)/4, writes blocks[512] = n_vis.
// Note: scores_all rows are 16-byte aligned (a.n_kblk is rounded up to a multiple of 4).
// SORTED: the 512 blocks in ascending order, ties to the lowest index, through a bitmap. Otherwise the order is whatever the threads' atomic
// appends give, the attention sums round differently and the output changes from run to run (up to 32,768 blocks).
template <bool IS_DEC, bool SORTED = false>
kernel void qsa_index_select_batch_m3u_t(
        device const uint *scores_all [[buffer(0)]],
        device       uint *blocks_all [[buffer(1)]],
        constant QsaIdxBatchArgs &a   [[buffer(2)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]]) {
    const uint n = IS_DEC ? ((a.pos_start + tgid) / 4u) : ((a.pos_start + tgid * 4u) / 4u);
    if (n <= 512u) return;

    device const uint *scores = scores_all + (size_t)tgid * a.n_kblk;
    device       uint *blocks = blocks_all + (size_t)tgid * (IS_DEC ? 513u : 512u);

    constexpr uint MAX_CAND = 768u;
    threadgroup atomic_uint bins[2048];
    threadgroup uint sh_cand_v[MAX_CAND];
    threadgroup uint sh_cand_idx[MAX_CAND];
    threadgroup uint s8[256];
    threadgroup atomic_uint nz_cnt, out_pos, cand_cnt, zero_taken, tie_taken;
    threadgroup uint win_b11, eq_cnt, rem_in_b11, use_zero_fill, threshold, remaining;
    if (tid == 0u) use_zero_fill = 0u;

    for (uint k = tid; k < 2048u; k += 256u) {
        atomic_store_explicit(&bins[k], 0u, memory_order_relaxed);
    }
    threadgroup atomic_uint sel[SORTED ? 1024 : 1], tie[SORTED ? 1024 : 1];
    threadgroup uint sg_sum[8];
    const uint n_words = (n + 31u) >> 5;
    if (SORTED) for (uint w = tid; w < n_words; w += 256u) { atomic_store_explicit(&sel[w], 0u, memory_order_relaxed); atomic_store_explicit(&tie[w], 0u, memory_order_relaxed); }
    const auto mark = [&](threadgroup atomic_uint *map, uint idx) { atomic_fetch_or_explicit(&map[idx >> 5], 1u << (idx & 31u), memory_order_relaxed); };
    const auto finish = [&](uint rem) {   // every block in sel, then the first `rem` blocks in tie, ascending
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = (n_words + 255u) >> 8, w0 = tid * c, w1 = min(w0 + c, n_words), lane = tid & 31u, sg = tid >> 5;
        uint cnt = 0u, m = 0u, bits[4] = {0u, 0u, 0u, 0u};
        for (uint w = w0; w < w1; ++w) cnt += popcount(atomic_load_explicit(&tie[w], memory_order_relaxed));
        uint pre = simd_prefix_exclusive_sum(cnt);
        if (lane == 31u) sg_sum[sg] = pre + cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0u; g < sg; ++g) pre += sg_sum[g];
        for (uint w = w0; w < w1; ++w) {
            uint t = atomic_load_explicit(&tie[w], memory_order_relaxed), room = rem > pre ? rem - pre : 0u; const uint pc = popcount(t);
            if (room < pc) { uint keep = 0u; for (; room; --room) { const uint low = t & (~t + 1u); keep |= low; t ^= low; } t = keep; }
            pre += pc; t |= atomic_load_explicit(&sel[w], memory_order_relaxed); bits[w - w0] = t; m += popcount(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint at = simd_prefix_exclusive_sum(m);
        if (lane == 31u) sg_sum[sg] = at + m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0u; g < sg; ++g) at += sg_sum[g];
        for (uint w = w0; w < w1; ++w) for (uint t = bits[w - w0]; t; t &= t - 1u, ++at) if (at < 512u) blocks[at] = w * 32u + ctz(t);
    };
    if (tid == 0u) {
        atomic_store_explicit(&nz_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&out_pos, 0u, memory_order_relaxed);
        atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&zero_taken, 0u, memory_order_relaxed);
        atomic_store_explicit(&tie_taken, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: 11-bit top histogram (bits 30..20, skipping v==0 to avoid bins[0] atomic storm!)
    uint local_nz = 0u;
    const uint n4 = n >> 2;
    device const uint4 *scores4 = (device const uint4 *)scores;
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        uint4 v4 = scores4[i4];
        if (v4.x != 0u) { atomic_fetch_add_explicit(&bins[(v4.x >> 20) & 2047u], 1u, memory_order_relaxed); ++local_nz; }
        if (v4.y != 0u) { atomic_fetch_add_explicit(&bins[(v4.y >> 20) & 2047u], 1u, memory_order_relaxed); ++local_nz; }
        if (v4.z != 0u) { atomic_fetch_add_explicit(&bins[(v4.z >> 20) & 2047u], 1u, memory_order_relaxed); ++local_nz; }
        if (v4.w != 0u) { atomic_fetch_add_explicit(&bins[(v4.w >> 20) & 2047u], 1u, memory_order_relaxed); ++local_nz; }
    }
    const uint tail_i = (n4 << 2) + tid;
    if (tail_i < n) {
        uint v = scores[tail_i];
        if (v != 0u) { atomic_fetch_add_explicit(&bins[(v >> 20) & 2047u], 1u, memory_order_relaxed); ++local_nz; }
    }
    uint sg_nz = simd_sum(local_nz);
    if ((tid & 31u) == 0u && sg_nz > 0u) {
        atomic_fetch_add_explicit(&nz_cnt, sg_nz, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sum8 = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        sum8 += atomic_load_explicit(&bins[tid * 8u + j], memory_order_relaxed);
    }
    s8[tid] = sum8;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        if (IS_DEC) blocks[512] = n;
        const uint total_nz = atomic_load_explicit(&nz_cnt, memory_order_relaxed);
        if (total_nz < 512u) {
            use_zero_fill = 1u;
            win_b11 = 0u;
            eq_cnt = 0u;
            rem_in_b11 = 512u - total_nz;
        } else {
            use_zero_fill = 0u;
            uint rank = 512u;
            uint found_b11 = 0u, found_eq = 0u;
            for (int g = 255; g >= 0; --g) {
                uint c8 = s8[g];
                if (rank <= c8) {
                    for (int k = g * 8 + 7; k >= g * 8; --k) {
                        uint ck = atomic_load_explicit(&bins[k], memory_order_relaxed);
                        if (rank <= ck) {
                            found_b11 = (uint)k;
                            found_eq  = ck;
                            break;
                        }
                        rank -= ck;
                    }
                    break;
                }
                rank -= c8;
            }
            win_b11 = found_b11;
            eq_cnt = found_eq;
            rem_in_b11 = rank;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (use_zero_fill != 0u) {
        // Case 1: fewer than 512 nonzero scores -> take all nonzeros + rem_in_b11 zeros in 1 pass!
        const uint nz_lim = 512u - rem_in_b11;
        const uint rem_z  = rem_in_b11;
        auto emit_z = [&](uint v, uint idx) {
            if (SORTED) { mark(v != 0u ? sel : tie, idx); return; }
            if (v != 0u) {
                uint p = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
                if (p < nz_lim) blocks[p] = idx;
            } else {
                uint z = atomic_fetch_add_explicit(&zero_taken, 1u, memory_order_relaxed);
                if (z < rem_z) blocks[nz_lim + z] = idx;
            }
        };
        for (uint i4 = tid; i4 < n4; i4 += 256u) {
            uint4 v4 = scores4[i4];
            uint b = i4 << 2;
            emit_z(v4.x, b); emit_z(v4.y, b + 1u); emit_z(v4.z, b + 2u); emit_z(v4.w, b + 3u);
        }
        if (tail_i < n) emit_z(scores[tail_i], tail_i);
        if (SORTED) finish(rem_z);
        return;
    }

    if (eq_cnt <= MAX_CAND) {
        // Case 2 (99.9% fast path): Pass 2 collects > win_b11 directly to blocks[] and == win_b11 to shmem!
        const uint wb = win_b11;
        auto proc2 = [&](uint v, uint idx) {
            if (v == 0u) return;
            uint b11 = (v >> 20) & 2047u;
            if (SORTED && b11 > wb) {
                mark(sel, idx);
            } else if (b11 > wb) {
                uint p = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
                if (p < 512u) blocks[p] = idx;
            } else if (b11 == wb) {
                uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (cp < MAX_CAND) {
                    sh_cand_v[cp] = v;
                    sh_cand_idx[cp] = idx;
                }
            }
        };
        for (uint i4 = tid; i4 < n4; i4 += 256u) {
            uint4 v4 = scores4[i4];
            uint b = i4 << 2;
            proc2(v4.x, b); proc2(v4.y, b + 1u); proc2(v4.z, b + 2u); proc2(v4.w, b + 3u);
        }
        if (tail_i < n) proc2(scores[tail_i], tail_i);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cc = min(atomic_load_explicit(&cand_cnt, memory_order_relaxed), MAX_CAND);
        if (tid == 0u) {
            threshold = wb << 20;
            remaining = rem_in_b11;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Refine lower 20 bits (8 + 8 + 4 bits) ENTIRELY in shmem (ZERO DRAM reads!)
        uint mask = 0xfff00000u;
        const int shifts[3] = { 12, 4, 0 };
        const uint masks[3] = { 255u, 255u, 15u };
        for (int pass = 0; pass < 3; ++pass) {
            const int sh = shifts[pass];
            const uint bm = masks[pass];
            atomic_store_explicit(&bins[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pref = threshold;
            for (uint p = tid; p < cc; p += 256u) {
                uint v = sh_cand_v[p];
                if ((v & mask) == pref) {
                    atomic_fetch_add_explicit(&bins[(v >> sh) & bm], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint rank = remaining;
                for (int k = (int)bm; k >= 0; --k) {
                    uint ck = atomic_load_explicit(&bins[k], memory_order_relaxed);
                    if (rank <= ck) {
                        threshold = pref | (uint(k) << sh);
                        remaining = rank;
                        break;
                    }
                    rank -= ck;
                }
            }
            mask |= (bm << sh);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint thr = threshold;
        const uint rem_t = remaining;
        if (SORTED) {
            for (uint p = tid; p < cc; p += 256u) { const uint v = sh_cand_v[p]; if (v >= thr) mark(v > thr ? sel : tie, sh_cand_idx[p]); }
            finish(rem_t);
            return;
        }
        for (uint p = tid; p < cc; p += 256u) {
            uint v = sh_cand_v[p];
            if (v > thr) {
                uint op = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
                if (op < 512u) blocks[op] = sh_cand_idx[p];
            } else if (v == thr) {
                uint t = atomic_fetch_add_explicit(&tie_taken, 1u, memory_order_relaxed);
                if (t < rem_t) {
                    uint op = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
                    if (op < 512u) blocks[op] = sh_cand_idx[p];
                }
            }
        }
        return;
    }

    // Case 3 (Rare fallback when > MAX_CAND elements fall in the exact same 11-bit bucket):
    if (tid == 0u) {
        threshold = win_b11 << 20;
        remaining = rem_in_b11;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask = 0xfff00000u;
    const int shifts[3] = { 12, 4, 0 };
    const uint masks[3] = { 255u, 255u, 15u };
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass];
        const uint bm = masks[pass];
        atomic_store_explicit(&bins[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pref = threshold;
        for (uint i = tid; i < n; i += 256u) {
            uint v = scores[i];
            if ((v & mask) == pref) {
                atomic_fetch_add_explicit(&bins[(v >> sh) & bm], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint rank = remaining;
            for (int k = (int)bm; k >= 0; --k) {
                uint ck = atomic_load_explicit(&bins[k], memory_order_relaxed);
                if (rank <= ck) {
                    threshold = pref | (uint(k) << sh);
                    remaining = rank;
                    break;
                }
                rank -= ck;
            }
        }
        mask |= (bm << sh);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thr = threshold;
    const uint rem_t = remaining;
    if (SORTED) {
        for (uint i = tid; i < n; i += 256u) { const uint v = scores[i]; if (v >= thr) mark(v > thr ? sel : tie, i); }
        finish(rem_t);
        return;
    }
    for (uint i = tid; i < n; i += 256u) {
        uint v = scores[i];
        if (v > thr) {
            uint op = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
            if (op < 512u) blocks[op] = i;
        } else if (v == thr) {
            uint t = atomic_fetch_add_explicit(&tie_taken, 1u, memory_order_relaxed);
            if (t < rem_t) {
                uint op = atomic_fetch_add_explicit(&out_pos, 1u, memory_order_relaxed);
                if (op < 512u) blocks[op] = i;
            }
        }
    }
}

template [[host_name("qsa_index_select_pf_sorted")]]
kernel void qsa_index_select_batch_m3u_t<false, true>(device const uint *, device uint *, constant QsaIdxBatchArgs &, uint, uint);
template [[host_name("qsa_index_select_dec_sorted")]]
kernel void qsa_index_select_batch_m3u_t<true, true>(device const uint *, device uint *, constant QsaIdxBatchArgs &, uint, uint);
template [[host_name("qsa_index_select_pf_m3u")]]
kernel void qsa_index_select_batch_m3u_t<false>(device const uint *, device uint *, constant QsaIdxBatchArgs &, uint, uint);
template [[host_name("qsa_index_select_dec_m3u")]]
kernel void qsa_index_select_batch_m3u_t<true>(device const uint *, device uint *, constant QsaIdxBatchArgs &, uint, uint);

// Multi-token block-batched decode indexer scoring (T = 1..8):
// Grid ((n_kblk + 7)/8, 1, 1), TG (32, 8, 1). Reads pool[b] ONCE for ALL T tokens (48x fewer TGs, 6-8x less DRAM BW)!
kernel void qsa_index_scores_dec_m3u(
        device const half4 *query  [[buffer(0)]], // [T, 4, 32] half4
        device const half4 *pool   [[buffer(1)]], // [n_kblk, 32] half4
        device       uint  *scores [[buffer(2)]], // [T, a.n_kblk] (a.n_kblk aligned to 4)
        constant QsaIdxBatchArgs &a [[buffer(3)]],
        uint  tgpig [[threadgroup_position_in_grid]],
        ushort d    [[thread_index_in_simdgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]]) {
    const uint tid = (uint)sg * 32u + (uint)d;
    const uint T = a.T;
    threadgroup half4 sh_q[8 * 4 * 32]; // 8192 B (4 TGs/core!)
    const uint q_n4 = T * 128u;
    for (uint i = tid; i < q_n4; i += 256u) {
        sh_q[i] = query[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = tgpig * 8u + (uint)sg;
    const uint max_vis = (a.pos_start + T - 1u) / 4u;
    if (b >= max_vis) return;

    const float4 k = float4(pool[(size_t)b * 32u + (uint)d]);
    for (uint t = 0u; t < T; ++t) {
        const uint n_vis = (a.pos_start + t) / 4u;
        if (b < n_vis) {
            float total = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 4u; ++h) {
                total += max(0.0f, simd_sum(dot(float4(sh_q[(t * 4u + h) * 32u + (uint)d]), k)));
            }
            if (d == 0u) scores[(size_t)t * a.n_kblk + b] = (total > 0.0f) ? as_type<uint>(total) : 0u;
        }
    }
}

// Sparse+Dense Zero-Spill M3U Prefill QSA Attention v6 (TOK=2, 8 SGs, mo[2][4]=8, 2x4 QK + 2x4 PV):
//   - mo[2][4] = 8 FP32 matrices (half the reg pressure of mo[16] -> high occupancy, zero spill!)
//   - 2x4 MMA tiling in Q@K^T (8 D-eighths x 32 keys, 1.33 MMA/load) & 2x4 in P@V (2x less V loads)
//   - KW=264 bank-conflict-free tiles, uint4 16B K/V loads, 8-SG parallel softmax (2 rows/SG), 4 barriers/tile
//   - Dense for n_vis_blk <= 512 (<= 2K); top-512 block-4 sparse (64 tiles + 1 local tile) past 2K!
//   - Templated on KFmt/VFmt: 0=FP16 (exact uint4 path), 2=INT8 (K8/KV8 with per-token per-head scales)
template <int KFmt, int VFmt>
kernel void qsa_attend_sparse_prefill_m3u_fmt(
        device       half  *q_in     [[buffer(0)]], // [T, 16, 256]
        device const void  *k_cache  [[buffer(1)]], // [max_ctx, 2, 256]
        device const void  *v_cache  [[buffer(2)]], // [max_ctx, 2, 256]
        device const float *g_in     [[buffer(3)]], // [T, 16, 256]
        device       float *o_out    [[buffer(4)]], // [T, 16, 256]
        constant     QsaFullArgs &a  [[buffer(5)]],
        device const uint  *blocks   [[buffer(6)]], // [n_qblk, 512]
        device const float *k_scales [[buffer(7)]], // [max_ctx, 2] (KFmt == 2)
        device const float *v_scales [[buffer(8)]], // [max_ctx, 2] (VFmt == 2)
        threadgroup  char  *shmem    [[threadgroup(0)]], // 26368 B
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpg   [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int KW = 264;
    const float scale_log2e = (1.0f / 16.0f) * 1.4426950408889634f;
    const int kvh = (int)tgpig.x;
    const int y2  = (int)(tpg.y - 1u - tgpig.y);
    const int yb  = y2 >> 1;
    const int t0  = y2 * 2;
    if (kvh >= 2 || t0 >= (int)a.T) return;

    const int  d_off2      = (int)sgitg * 32;
    const int  sm_t        = (int)(sgitg >> 2);
    const int  sm_r0       = (int)(sgitg & 3) * 2;
    const uint tid         = (uint)sgitg * 32u + (uint)tiisg;
    const int  kr_base     = (int)(tid >> 5);
    const int  kc8         = (int)(tid & 31u);
    const int  tA          = min(t0 + 0, (int)a.T - 1);
    const int  tB          = min(t0 + 1, (int)a.T - 1);
    const int  max_seq_len = (int)a.pos_start + tB + 1;
    const int  sm_seq_len  = (int)a.pos_start + ((sm_t == 0) ? tA : tB) + 1;

    const int  n_vis_blk = ((int)a.pos_start + yb * 4) / 4;
    const bool is_sparse = (n_vis_blk > 512);
    const int  n_tiles   = is_sparse ? 65 : ((max_seq_len + 31) / 32);

    threadgroup half  *sh_kv = (threadgroup half  *)(shmem);           // 32 * 264 * 2 = 16896 B
    threadgroup half  *sh_s  = (threadgroup half  *)(shmem + 16896);   // 8 * 2 * 256 * 2 = 8192 B
    threadgroup half  *sh_p  = (threadgroup half  *)(shmem + 25088);   // 2 * 256 * 2  =  1024 B
    threadgroup float *sh_eo = (threadgroup float *)(shmem + 26112);   // 2 * 8 * 4    =    64 B
#ifdef Q4_HAS_TENSOR
    // NAX builds: qsa_prep_q_kernel packs prefill queries (T >= 16) as [kvh, T_pad8, 8, 256].
    const size_t q_tpad8 = ((size_t)a.T + 7u) & ~(size_t)7u;
    device const half *q_dev_A = q_in + (((size_t)kvh * q_tpad8 + (size_t)tA) * 8) * 256 + d_off2;
    device const half *q_dev_B = q_in + (((size_t)kvh * q_tpad8 + (size_t)tB) * 8) * 256 + d_off2;
#else
    device const half *q_dev_A = q_in + ((size_t)tA * 16 + (size_t)kvh * 8) * 256 + d_off2;
    device const half *q_dev_B = q_in + ((size_t)tB * 16 + (size_t)kvh * 8) * 256 + d_off2;
#endif
    device const uint *blk_row = blocks + (size_t)yb * 512u;

    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f,   l_row1 = 0.0f;
    simdgroup_float8x8 mo[2][4];
    #pragma unroll
    for (int t = 0; t < 2; t++) {
        #pragma unroll
        for (int d = 0; d < 4; d++) mo[t][d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const bool sparse_main  = is_sparse && (tile < 64);
        const bool sparse_local = is_sparse && (tile == 64);
        const int  j_base       = sparse_local ? (n_vis_blk * 4) : (tile * 32);

        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int kr = kr_base + r * 8;
            const int j  = sparse_main ? (int)(blk_row[tile * 8 + (kr >> 2)] * 4u + (uint)(kr & 3)) : (j_base + kr);
            if constexpr (KFmt == 0) {
                *(threadgroup uint4 *)(sh_kv + kr * KW + kc8 * 8) = (sparse_main || j < max_seq_len)
                    ? ((device const uint4 *)((device const half *)k_cache + ((size_t)j * 2 + (size_t)kvh) * 256))[kc8]
                    : uint4(0u);
            } else {
                threadgroup half4 *dst4 = (threadgroup half4 *)(sh_kv + kr * KW + kc8 * 8);
                if (sparse_main || j < max_seq_len) {
                    const size_t row  = (size_t)j * 2 + (size_t)kvh;
                    const size_t off4 = row * 64 + (size_t)kc8 * 2;
                    const float ks = (KFmt == 2) ? k_scales[row] : 1.0f;
                    dst4[0] = half4(qsa_load_kv4_f32<KFmt>(k_cache, off4) * ks);
                    dst4[1] = half4(qsa_load_kv4_f32<KFmt>(k_cache, off4 + 1) * ks);
                } else {
                    dst4[0] = half4(0.0h);
                    dst4[1] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms[2][4];
        #pragma unroll
        for (int t = 0; t < 2; t++) {
            #pragma unroll
            for (int b = 0; b < 4; b++) ms[t][b] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        #pragma unroll
        for (int dd = 0; dd < 4; dd++) {
            const int dc = d_off2 + dd * 8;
            simdgroup_half8x8 mq0, mq1, mk0, mk1, mk2, mk3;
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(mq0, q_dev_A + dd * 8, 256, 0, false);
            simdgroup_load(mq1, q_dev_B + dd * 8, 256, 0, false);
            simdgroup_load(mk0, sh_kv + 0  * KW + dc, KW, 0, true);
            simdgroup_load(mk1, sh_kv + 8  * KW + dc, KW, 0, true);
            simdgroup_load(mk2, sh_kv + 16 * KW + dc, KW, 0, true);
            simdgroup_load(mk3, sh_kv + 24 * KW + dc, KW, 0, true);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(ms[0][0], mq0, mk0, ms[0][0]);
            simdgroup_multiply_accumulate(ms[0][1], mq0, mk1, ms[0][1]);
            simdgroup_multiply_accumulate(ms[0][2], mq0, mk2, ms[0][2]);
            simdgroup_multiply_accumulate(ms[0][3], mq0, mk3, ms[0][3]);
            simdgroup_multiply_accumulate(ms[1][0], mq1, mk0, ms[1][0]);
            simdgroup_multiply_accumulate(ms[1][1], mq1, mk1, ms[1][1]);
            simdgroup_multiply_accumulate(ms[1][2], mq1, mk2, ms[1][2]);
            simdgroup_multiply_accumulate(ms[1][3], mq1, mk3, ms[1][3]);
        }
        #pragma unroll
        for (int t = 0; t < 2; t++) {
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                simdgroup_half8x8 hs;
                hs.thread_elements()[0] = half(ms[t][b].thread_elements()[0]);
                hs.thread_elements()[1] = half(ms[t][b].thread_elements()[1]);
                simdgroup_store(hs, sh_s + ((int)sgitg * 2 + t) * 256 + b * 8, 32, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int vr = kr_base + r * 8;
            const int j  = sparse_main ? (int)(blk_row[tile * 8 + (vr >> 2)] * 4u + (uint)(vr & 3)) : (j_base + vr);
            if constexpr (VFmt == 0) {
                *(threadgroup uint4 *)(sh_kv + vr * KW + kc8 * 8) = (sparse_main || j < max_seq_len)
                    ? ((device const uint4 *)((device const half *)v_cache + ((size_t)j * 2 + (size_t)kvh) * 256))[kc8]
                    : uint4(0u);
            } else {
                threadgroup half4 *dst4 = (threadgroup half4 *)(sh_kv + vr * KW + kc8 * 8);
                if (sparse_main || j < max_seq_len) {
                    const size_t row  = (size_t)j * 2 + (size_t)kvh;
                    const size_t off4 = row * 64 + (size_t)kc8 * 2;
                    const float vs = (VFmt == 2) ? v_scales[row] : 1.0f;
                    dst4[0] = half4(qsa_load_kv4_f32<VFmt>(v_cache, off4) * vs);
                    dst4[1] = half4(qsa_load_kv4_f32<VFmt>(v_cache, off4 + 1) * vs);
                } else {
                    dst4[0] = half4(0.0h);
                    dst4[1] = half4(0.0h);
                }
            }
        }
        {
            const bool key_valid = sparse_main || (j_base + (int)tiisg < sm_seq_len);
            const float k_sc = scale_log2e;
            threadgroup half *sh_p_t = sh_p + sm_t * 256;
            const int o0 = (sm_r0 + 0) * 32 + (int)tiisg;
            float raw0 = 0.0f;
            #pragma unroll
            for (int d8 = 0; d8 < 8; d8++) raw0 += float(sh_s[(d8 * 2 + sm_t) * 256 + o0]);
            float sc0    = key_valid ? (raw0 * k_sc) : -1e30f;
            float m_new0 = max(m_row0, simd_max(sc0));
            float eo0    = (m_new0 > -1e29f) ? fast::exp2(m_row0 - m_new0) : 0.0f;
            float w0     = key_valid ? fast::exp2(sc0 - m_new0) : 0.0f;
            l_row0 = l_row0 * eo0 + simd_sum(w0);
            m_row0 = m_new0;
            sh_p_t[o0] = half(w0);
            if (tiisg == 0) sh_eo[sm_t * 8 + sm_r0 + 0] = eo0;

            const int o1 = (sm_r0 + 1) * 32 + (int)tiisg;
            float raw1 = 0.0f;
            #pragma unroll
            for (int d8 = 0; d8 < 8; d8++) raw1 += float(sh_s[(d8 * 2 + sm_t) * 256 + o1]);
            float sc1    = key_valid ? (raw1 * k_sc) : -1e30f;
            float m_new1 = max(m_row1, simd_max(sc1));
            float eo1    = (m_new1 > -1e29f) ? fast::exp2(m_row1 - m_new1) : 0.0f;
            float w1     = key_valid ? fast::exp2(sc1 - m_new1) : 0.0f;
            l_row1 = l_row1 * eo1 + simd_sum(w1);
            m_row1 = m_new1;
            sh_p_t[o1] = half(w1);
            if (tiisg == 0) sh_eo[sm_t * 8 + sm_r0 + 1] = eo1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int t = 0; t < 2; t++) {
            const float eo = sh_eo[t * 8 + fm];
            if (eo != 1.0f) {
                #pragma unroll
                for (int d = 0; d < 4; d++) {
                    mo[t][d].thread_elements()[0] *= eo;
                    mo[t][d].thread_elements()[1] *= eo;
                }
            }
        }
        #pragma unroll
        for (int bk = 0; bk < 4; bk++) {
            simdgroup_half8x8 mp0, mp1, mv[4];
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_load(mp0, sh_p + 0 * 256 + bk * 8, 32, 0, false);
            simdgroup_load(mp1, sh_p + 1 * 256 + bk * 8, 32, 0, false);
            simdgroup_load(mv[0], sh_kv + (bk * 8) * KW + d_off2 + 0,  KW, 0, false);
            simdgroup_load(mv[1], sh_kv + (bk * 8) * KW + d_off2 + 8,  KW, 0, false);
            simdgroup_load(mv[2], sh_kv + (bk * 8) * KW + d_off2 + 16, KW, 0, false);
            simdgroup_load(mv[3], sh_kv + (bk * 8) * KW + d_off2 + 24, KW, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(mo[0][0], mp0, mv[0], mo[0][0]);
            simdgroup_multiply_accumulate(mo[0][1], mp0, mv[1], mo[0][1]);
            simdgroup_multiply_accumulate(mo[0][2], mp0, mv[2], mo[0][2]);
            simdgroup_multiply_accumulate(mo[0][3], mp0, mv[3], mo[0][3]);
            simdgroup_multiply_accumulate(mo[1][0], mp1, mv[0], mo[1][0]);
            simdgroup_multiply_accumulate(mo[1][1], mp1, mv[1], mo[1][1]);
            simdgroup_multiply_accumulate(mo[1][2], mp1, mv[2], mo[1][2]);
            simdgroup_multiply_accumulate(mo[1][3], mp1, mv[3], mo[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tiisg == 0) {
        sh_eo[sm_t * 8 + sm_r0 + 0] = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
        sh_eo[sm_t * 8 + sm_r0 + 1] = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int qh = kvh * 8 + (int)fm;
    #pragma unroll
    for (int t = 0; t < 2; t++) {
        if (t0 + t < (int)a.T) {
            const float inv_l = sh_eo[t * 8 + fm];
            device const float *g_row = g_in  + ((size_t)(t0 + t) * 16 + (size_t)qh) * 256 + d_off2;
            device       float *o_row = o_out + ((size_t)(t0 + t) * 16 + (size_t)qh) * 256 + d_off2;
            #pragma unroll
            for (int d = 0; d < 4; d++) {
                int c0 = d * 8 + (int)fn;
                float2 g2 = *(device const float2 *)(g_row + c0);
                float2 o2 = float2(mo[t][d].thread_elements()[0], mo[t][d].thread_elements()[1]) * inv_l;
                *(device float2 *)(o_row + c0) = o2 / (1.0f + fast::exp(-g2));
            }
        }
    }
}

template [[host_name("qsa_attend_sparse_prefill_m3u")]]
kernel void qsa_attend_sparse_prefill_m3u_fmt<0, 0>(
    device half *, device const void *, device const void *, device const float *, device float *,
    constant QsaFullArgs &, device const uint *, device const float *, device const float *, threadgroup char *, uint3, uint3, ushort, ushort);
template [[host_name("qsa_attend_sparse_prefill_m3u_k8")]]
kernel void qsa_attend_sparse_prefill_m3u_fmt<2, 0>(
    device half *, device const void *, device const void *, device const float *, device float *,
    constant QsaFullArgs &, device const uint *, device const float *, device const float *, threadgroup char *, uint3, uint3, ushort, ushort);
template [[host_name("qsa_attend_sparse_prefill_m3u_kv8")]]
kernel void qsa_attend_sparse_prefill_m3u_fmt<2, 2>(
    device half *, device const void *, device const void *, device const float *, device float *,
    constant QsaFullArgs &, device const uint *, device const float *, device const float *, threadgroup char *, uint3, uint3, ushort, ushort);

#ifdef Q4_HAS_TENSOR
// M5 Max (NAX) sparse prefill attention: one threadgroup per query block (4 tokens x 8 query heads = 32 fused
// rows) and KV head. Each step stages 32 keys (8 selected blocks), runs QK on the tensor matmul straight from the
// packed queries, does a streaming softmax, stages the same tokens' values and accumulates PV in a cooperative
// tensor. Same block list and tile order as qsa_attend_sparse_prefill_m3u (64 selected-block tiles + the local
// block), which staged keys and values once per 2 tokens with 8x8 simdgroup matrices.
// KFmt / VFmt: 0 = fp16, 2 = int8 with a scale per token and KV head (K8: 2, 0; KV8: 2, 2). The key scale
// multiplies the score and the value scale the probability before PV, as the dense compressed-KV kernels do.
template <int KFmt, int VFmt>
kernel void qsa_attend_sparse_prefill_nax_fmt(
        device       half  *q_in    [[buffer(0)]], // [kvh, T_pad8, 8, 256]
        device const void  *k_cache [[buffer(1)]], // [max_ctx, 2, 256]
        device const void  *v_cache [[buffer(2)]], // [max_ctx, 2, 256]
        device const float *g_in    [[buffer(3)]], // [T, 16, 256]
        device       float *o_out   [[buffer(4)]], // [T, 16, 256]
        constant     QsaFullArgs &a [[buffer(5)]],
        device const uint  *blocks  [[buffer(6)]], // [n_qblk, 512]
        device const float *k_scales [[buffer(7)]], // [max_ctx, 2] (int8 keys)
        device const float *v_scales [[buffer(8)]], // [max_ctx, 2] (int8 values)
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpg   [[threadgroups_per_grid]],
        uint   tid   [[thread_index_in_threadgroup]]) {
    // INT8 keys are staged as INT8, so a step holds 64 keys in the 16 KiB an FP16 step needs for 32: half the QK
    // and softmax steps per query block. KV8 stages its 64 INT8 values the same way (one PV per step). K8 keeps
    // FP16 values: they go through the same 16 KiB in two halves of 32 tokens (two PV per step).
    constexpr bool KI8 = (KFmt == 2);
    constexpr bool I8  = (KFmt == 2 && VFmt == 2);
    constexpr bool HYB = (KFmt == 2 && VFmt != 2);
    constexpr ushort M = 32, N = KI8 ? 64 : 32, D = 256, NH = 32;
    constexpr uint PER = N / 8u;                 // softmax columns per thread
    constexpr uint SPARSE_TILES = 2048u / N;     // tiles covering the 512 selected blocks
    threadgroup half  stage_h[KI8 ? 1 : N * D];
    threadgroup int8_t stage_c[KI8 ? N * D : 1];
    threadgroup float scores[M * N];
    threadgroup half  probs[M * N];
    threadgroup float row_max[M];
    threadgroup float row_sum[M];
    threadgroup float prev_scale[M];
    threadgroup atomic_uint rescale;
    threadgroup float ksc[N];
    threadgroup float vsc[N];

    const int kvh = (int)tgpig.x;
    const int yb  = (int)(tpg.y - 1u - tgpig.y);      // longest histories first
    const int t0  = yb * 4;
    if (kvh >= 2 || t0 >= (int)a.T) return;
    const int active      = min(4, (int)a.T - t0);
    const int max_seq_len = (int)a.pos_start + t0 + active;
    const int n_vis_blk   = ((int)a.pos_start + t0) / 4;
    const bool is_sparse  = n_vis_blk > 512;
    const int n_tiles     = is_sparse ? (int)SPARSE_TILES + 1 : ((max_seq_len + (int)N - 1) / (int)N);
    const float scale     = 1.0f / 16.0f;

    const size_t q_tpad8 = ((size_t)a.T + 7u) & ~(size_t)7u;
    device half *q_ptr = q_in + (((size_t)kvh * q_tpad8 + (size_t)t0) * 8) * 256;
    device const uint *blk_row = blocks + (size_t)yb * 512u;

    if (tid < M) { row_max[tid] = -INFINITY; row_sum[tid] = 0.0f; }

    auto qt = tensor(q_ptr, dextents<int32_t, 2>(D, M), array<int, 2>({1, D}));
    auto st = tensor(scores, dextents<int32_t, 2>(N, M), array<int, 2>({1, N}));
    auto pt = tensor(probs, dextents<int32_t, 2>(N, M), array<int, 2>({1, N}));
    auto kt_h = tensor(stage_h, dextents<int32_t, 2>(D, N), array<int, 2>({1, D}));
    auto kt_c = tensor(stage_c, dextents<int32_t, 2>(D, N), array<int, 2>({1, D}));
    auto vt_y = tensor((threadgroup half *)stage_c, dextents<int32_t, 2>(D, NH), array<int, 2>({1, D}));
    auto pt0  = tensor(probs, dextents<int32_t, 2>(NH, M), array<int, 2>({1, N}));
    auto pt1  = tensor(probs + (N - NH), dextents<int32_t, 2>(NH, M), array<int, 2>({1, N}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, N, D, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<8>> qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, D, N, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> pv;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, D, NH, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> pvh;
    auto running_h = pv.template get_destination_cooperative_tensor<decltype(pt), decltype(kt_h), float>();
    auto running_c = pv.template get_destination_cooperative_tensor<decltype(pt), decltype(kt_c), float>();
    auto running_y = pvh.template get_destination_cooperative_tensor<decltype(pt0), decltype(vt_y), float>();
    const auto zero_acc = [&](thread auto &r) {
        #pragma unroll
        for (ushort i = 0; i < r.get_capacity(); ++i) if (r.is_valid_element(i)) r[i] = 0.0f;
    };
    const auto rescale_acc = [&](thread auto &r) {
        #pragma unroll
        for (ushort i = 0; i < r.get_capacity(); ++i) {
            if (!r.is_valid_element(i)) continue;
            auto c = r.get_multidimensional_index(i);
            r[i] *= prev_scale[c[1]];
        }
    };
    if constexpr (I8) zero_acc(running_c); else if constexpr (HYB) zero_acc(running_y); else zero_acc(running_h);

    // Stages 16 KiB of cache rows: 64 INT8 tokens (as_i8) or 32 FP16 tokens starting at step token tok_off.
    const auto stage_rows = [&](device const void *cache, int tile, bool sparse_main, int j_base, bool as_i8, uint tok_off) {
        const uint ce = as_i8 ? 16u : 8u, cpr = (uint)D / ce;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            const uint chunk = tid + r * 256u, tl = chunk / cpr, part = chunk % cpr, token = tl + tok_off;
            const int j = sparse_main ? (int)(blk_row[tile * (int)(N / 4) + (int)(token >> 2)] * 4u + (token & 3u)) : (j_base + (int)token);
            const bool ok = sparse_main || j < max_seq_len;
            const size_t elem = ((size_t)j * 2 + (size_t)kvh) * 256 + part * ce;
            if (as_i8) {
                *(threadgroup uint4 *)(stage_c + tl * D + part * ce) = ok ? *(device const uint4 *)((device const char *)cache + elem) : uint4(0u);
            } else {
                threadgroup half *dst = (KI8 ? (threadgroup half *)stage_c : stage_h) + tl * D + part * ce;
                *(threadgroup uint4 *)dst = ok ? *(device const uint4 *)((device const half *)cache + elem) : uint4(0u);
            }
        }
    };

    for (int tile = 0; tile < n_tiles; ++tile) {
        const bool sparse_main = is_sparse && tile < (int)SPARSE_TILES;
        const int  j_base      = (is_sparse && tile == (int)SPARSE_TILES) ? (n_vis_blk * 4) : (tile * (int)N);
        if (tid == 0) atomic_store_explicit(&rescale, 0u, memory_order_relaxed);

        stage_rows(k_cache, tile, sparse_main, j_base, KI8, 0u);
        if (KFmt == 2 || VFmt == 2) {
            if (tid < (uint)N) {
                const int j = sparse_main ? (int)(blk_row[tile * (int)(N / 4) + (int)(tid >> 2)] * 4u + (tid & 3u)) : (j_base + (int)tid);
                const bool ok = sparse_main || j < max_seq_len;
                if constexpr (KFmt == 2) ksc[tid] = ok ? k_scales[(size_t)j * 2 + (size_t)kvh] : 0.0f;
                if constexpr (VFmt == 2) vsc[tid] = ok ? v_scales[(size_t)j * 2 + (size_t)kvh] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (KI8) {
            auto step_scores = qk.template get_destination_cooperative_tensor<decltype(qt), decltype(kt_c), float>();
            qk.run(qt, kt_c, step_scores);
            step_scores.store(st);
        } else {
            auto step_scores = qk.template get_destination_cooperative_tensor<decltype(qt), decltype(kt_h), float>();
            qk.run(qt, kt_h, step_scores);
            step_scores.store(st);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Values replace the keys while the softmax reads only the scores.
        stage_rows(v_cache, tile, sparse_main, j_base, I8, 0u);
        {   // Streaming softmax: thread -> fused row tid / 8, PER columns from (tid % 8) * PER; a row is 8 adjacent lanes.
            const uint row = tid >> 3, col0 = (tid & 7u) * PER;
            const int  tok = min((int)(row >> 3), active - 1);
            const int  seq_len = (int)a.pos_start + t0 + tok + 1;
            float sc[PER];
            bool  ok[PER];
            float lmax = -INFINITY;
            #pragma unroll
            for (uint c = 0; c < PER; ++c) {
                ok[c] = sparse_main || (j_base + (int)(col0 + c) < seq_len);
                float raw = scores[row * N + col0 + c];
                if constexpr (KFmt == 2) raw *= ksc[col0 + c];
                sc[c] = ok[c] ? raw * scale : -INFINITY;
                lmax = max(lmax, sc[c]);
            }
            lmax = max(lmax, simd_shuffle_xor(lmax, 1));
            lmax = max(lmax, simd_shuffle_xor(lmax, 2));
            lmax = max(lmax, simd_shuffle_xor(lmax, 4));
            const float prev = row_max[row];
            const float next = max(prev, lmax);
            float pr[PER];
            float lsum = 0.0f;
            #pragma unroll
            for (uint c = 0; c < PER; ++c) {
                pr[c] = ok[c] ? fast::exp(sc[c] - next) : 0.0f;
                lsum += pr[c];
            }
            lsum += simd_shuffle_xor(lsum, 1);
            lsum += simd_shuffle_xor(lsum, 2);
            lsum += simd_shuffle_xor(lsum, 4);
            if ((tid & 7u) == 0u) {
                const float sc_prev = (next == -INFINITY || next == prev) ? 1.0f : fast::exp(prev - next);
                prev_scale[row] = sc_prev;
                row_sum[row] = row_sum[row] * sc_prev + lsum;
                row_max[row] = next;
                if (sc_prev != 1.0f) atomic_store_explicit(&rescale, 1u, memory_order_relaxed);
            }
            #pragma unroll
            for (uint c = 0; c < PER; ++c) {
                float w = pr[c];
                if constexpr (VFmt == 2) w *= vsc[col0 + c];
                probs[row * N + col0 + c] = half(w);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool resc = atomic_load_explicit(&rescale, memory_order_relaxed) != 0u;
        if constexpr (I8) {
            if (resc) rescale_acc(running_c);
            pv.run(pt, kt_c, running_c);
        } else if constexpr (HYB) {
            if (resc) rescale_acc(running_y);
            pvh.run(pt0, vt_y, running_y);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            stage_rows(v_cache, tile, sparse_main, j_base, false, (uint)NH);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pvh.run(pt1, vt_y, running_y);
        } else {
            if (resc) rescale_acc(running_h);
            pv.run(pt, kt_h, running_h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize, gate and write: o = (PV / sum) * sigmoid(gate).
    const auto write_acc = [&](thread auto &r) {
        #pragma unroll
        for (ushort i = 0; i < r.get_capacity(); ++i) {
            if (!r.is_valid_element(i)) continue;
            auto c = r.get_multidimensional_index(i);
            const int d = c[0], m = c[1], tok = m >> 3;
            if (tok >= active) continue;
            const float l = row_sum[m];
            const size_t at = ((size_t)(t0 + tok) * 16 + (size_t)(kvh * 8 + (m & 7))) * 256 + (size_t)d;
            o_out[at] = (l > 0.0f ? r[i] / l : 0.0f) / (1.0f + fast::exp(-g_in[at]));
        }
    };
    if constexpr (I8) write_acc(running_c); else if constexpr (HYB) write_acc(running_y); else write_acc(running_h);
}
#define INST_QSA_SPARSE_PF_NAX(NAME, KF, VF) \
template [[host_name(NAME)]] kernel void qsa_attend_sparse_prefill_nax_fmt<KF, VF>( \
    device half *, device const void *, device const void *, device const float *, device float *, \
    constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);
INST_QSA_SPARSE_PF_NAX("qsa_attend_sparse_prefill_nax", 0, 0)
INST_QSA_SPARSE_PF_NAX("qsa_attend_sparse_prefill_nax_k8", 2, 0)
INST_QSA_SPARSE_PF_NAX("qsa_attend_sparse_prefill_nax_kv8", 2, 2)
#endif // Q4_HAS_TENSOR

// Batched Sparse Decode QSA Split-K (T = 1..8, Grid (2, T, splits), TG (256, 1, 1)):
// Each token t uses its own top-512 block list blocks[t * 513 + 0..512]!
// The same top-512 indexed batch attend for compressed KV (K8: 2, 0; KV8: 2, 2) on NAX builds; key and value
// scales at buffers 7 and 8.
template <int KFmt, int VFmt>
kernel void qsa_gate_split_indexed_batch_fmt(
        device const half   *q        [[buffer(0)]],
        device const void   *k        [[buffer(1)]],
        device const void   *v        [[buffer(2)]],
        device       float4 *partial  [[buffer(3)]],
        device       float2 *ml       [[buffer(4)]],
        constant     QsaFullArgs &a   [[buffer(5)]],
        device const uint   *blocks   [[buffer(6)]], // [T, 513]
        device const float  *k_scales [[buffer(7)]],
        device const float  *v_scales [[buffer(8)]],
        uint3 group [[threadgroup_position_in_grid]],
        uint3 grid  [[threadgroups_per_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint t = group.y;
    if (t >= a.T) return;
    const uint my_pos = a.pos_start + t;
    const uint total  = 2048u + (my_pos & 3u) + 1u;
    const uint begin  = (total / 4u) * group.z / grid.z * 4u;
    const uint end    = (group.z + 1u < grid.z) ? ((total / 4u) * (group.z + 1u) / grid.z * 4u) : total;
    const uint head   = t * 16u + group.x * 8u + (tid >> 5);
    const uint lane   = tid & 31u;
    device const uint *blks = blocks + (size_t)t * 513u;

    device const half4 *query = (device const half4 *)q + (size_t)head * 64u + lane * 2u;
    const float4 q0 = float4(query[0]), q1 = float4(query[1]);
    QsaPartial part = QsaPartial{float4(0), float4(0), -1e30f, 0.0f};

    for (uint j = begin; j < end; j += 4u) {
        float4 logits, ks = float4(1.0f);
        float4 v0[4], v1[4];
        const uint blk = blks[j >> 2];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            const uint pos = min(blk * 4u + i, my_pos);
            const size_t row = (size_t)pos * 2u + group.x;
            const size_t off = row * 64u + lane * 2u;
            logits[i] = dot(q0, qsa_load_kv4_f32<KFmt>(k, off)) + dot(q1, qsa_load_kv4_f32<KFmt>(k, off + 1u));
            if constexpr (KFmt == 2) ks[i] = k_scales[row];
            float vs = 1.0f;
            if constexpr (VFmt == 2) vs = v_scales[row];
            v0[i] = qsa_load_kv4_f32<VFmt>(v, off) * vs;
            v1[i] = qsa_load_kv4_f32<VFmt>(v, off + 1u) * vs;
        }
        float4 scores = simd_sum(logits) * ks * (1.0f / 16.0f);
        scores = select(float4(-1e30f), scores, j + uint4(0, 1, 2, 3) < end);
        float m = max(part.m, max(max(scores.x, scores.y), max(scores.z, scores.w)));
        float sc = exp(part.m - m);
        float4 w = exp(scores - m);
        part.l = part.l * sc + dot(w, float4(1));
        part.m = m;
        part.acc0 *= sc;
        part.acc1 *= sc;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            part.acc0 += w[i] * v0[i];
            part.acc1 += w[i] * v1[i];
        }
    }
    uint idx = head * grid.z + group.z;
    partial[(size_t)idx * 64u + lane * 2u]      = part.acc0;
    partial[(size_t)idx * 64u + lane * 2u + 1u] = part.acc1;
    if (lane == 0) ml[idx] = float2(part.m, part.l);
}
template [[host_name("qsa_gate_split_indexed_batch_k8")]] kernel void qsa_gate_split_indexed_batch_fmt<2, 0>(
    device const half *, device const void *, device const void *, device float4 *, device float2 *,
    constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);
template [[host_name("qsa_gate_split_indexed_batch_kv8")]] kernel void qsa_gate_split_indexed_batch_fmt<2, 2>(
    device const half *, device const void *, device const void *, device float4 *, device float2 *,
    constant QsaFullArgs &, device const uint *, device const float *, device const float *, uint3, uint3, uint);

kernel void qsa_gate_split_indexed_batch_m3u(
        device const half   *q       [[buffer(0)]],
        device const half   *k       [[buffer(1)]],
        device const half   *v       [[buffer(2)]],
        device       float4 *partial [[buffer(3)]],
        device       float2 *ml      [[buffer(4)]],
        constant     QsaFullArgs &a  [[buffer(5)]],
        device const uint   *blocks  [[buffer(6)]], // [T, 513]
        uint3 group [[threadgroup_position_in_grid]],
        uint3 grid  [[threadgroups_per_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    const uint t = group.y;
    if (t >= a.T) return;
    const uint my_pos = a.pos_start + t;
    const uint total  = 2048u + (my_pos & 3u) + 1u;
    const uint begin  = (total / 4u) * group.z / grid.z * 4u;
    const uint end    = (group.z + 1u < grid.z) ? ((total / 4u) * (group.z + 1u) / grid.z * 4u) : total;
    const uint head   = t * 16u + group.x * 8u + (tid >> 5);
    const uint lane   = tid & 31u;
    device const uint *blks = blocks + (size_t)t * 513u;

    device const half4 *query = (device const half4 *)q + (size_t)head * 64u + lane * 2u;
    half4 q0 = query[0], q1 = query[1];
    QsaPartial part = QsaPartial{float4(0), float4(0), -1e30f, 0.0f};

    for (uint j = begin; j < end; j += 4u) {
        float4 logits;
        half4 v0[4], v1[4];
        const uint blk = blks[j >> 2];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            uint pos = min(blk * 4u + i, my_pos);
            size_t off = ((size_t)pos * 2u + group.x) * 64u + lane * 2u;
            device const half4 *key   = (device const half4 *)k + off;
            device const half4 *value = (device const half4 *)v + off;
            logits[i] = float(dot(q0, key[0])) + float(dot(q1, key[1]));
            v0[i] = value[0];
            v1[i] = value[1];
        }
        float4 scores = simd_sum(logits) * (1.0f / 16.0f);
        scores = select(float4(-1e30f), scores, j + uint4(0, 1, 2, 3) < end);
        float m = max(part.m, max(max(scores.x, scores.y), max(scores.z, scores.w)));
        float sc = exp(part.m - m);
        float4 w = exp(scores - m);
        part.l = part.l * sc + dot(w, float4(1));
        part.m = m;
        part.acc0 *= sc;
        part.acc1 *= sc;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            part.acc0 += w[i] * float4(v0[i]);
            part.acc1 += w[i] * float4(v1[i]);
        }
    }
    uint idx = head * grid.z + group.z;
    partial[(size_t)idx * 64u + lane * 2u]      = part.acc0;
    partial[(size_t)idx * 64u + lane * 2u + 1u] = part.acc1;
    if (lane == 0) ml[idx] = float2(part.m, part.l);
}
// (sparse QSA kernels above compile for both Apple9 and NAX: M5 Max port, Dec 2026)

#ifndef Q4_HAS_TENSOR
// ============================================================================
// Apple7 (M1 family) Superblock-Loop Low-Register Decode MMA Kernels (T=2..8)
// - Loops over 256-weight superblocks instead of 32/64-weight sub-blocks:
//   loads superblock headers (dm, scales, qh) ONCE per superblock (4-8x fewer loads)
// - Eliminates X/header double-buffering to prevent Apple7 register spilling
// - Uses half8x8 B fragments for full-rate Apple7 hardware simdgroup MMA
// ============================================================================
template <short NT, short NSG_C>
kernel void q4_mma_q5_K_m1_sb(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr float hi_scale = 1.0f / 16.0f;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int nb  = (int)(a.K >> 8);

    device const block_q5_K *W0 = (device const block_q5_K *)(w_base + a.w_off);
    device const block_q5_K *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = W0 + (size_t)r * nb;
    }

    device const float2 *y0 = (device const float2 *)(X + (size_t)min((int)fn + 0, (int)a.T - 1) * a.K + 8 * (fm >> 1) + 2 * (fm & 1));
    device const float2 *y1 = (device const float2 *)(X + (size_t)min((int)fn + 1, (int)a.T - 1) * a.K + 8 * (fm >> 1) + 2 * (fm & 1));

    float acc[NT][2] = {};

    for (int b = (int)sgitg; b < nb; b += NSG_C) {
        uint  dm_arr[NT];
        uint  sc_arr[NT][3];
        uint2 qh_arr[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const block_q5_K *xb = x[t] + b;
            device const uint *sp = (device const uint *)xb->scales;
            dm_arr[t]    = *((device const uint *)xb);
            sc_arr[t][0] = sp[0];
            sc_arr[t][1] = sp[1];
            sc_arr[t][2] = sp[2];
            qh_arr[t]    = *((device const uint2 *)xb->qh + (fn >> 1));
        }

        #pragma unroll
        for (short p = 0; p < 4; ++p) {
            const int base = (b * 4 + p) * 32;
            const float2 x00 = y0[base + 0],  x01 = y0[base + 2];
            const float2 x02 = y0[base + 16], x03 = y0[base + 18];
            const float2 x10 = y1[base + 0],  x11 = y1[base + 2];
            const float2 x12 = y1[base + 16], x13 = y1[base + 18];

            float c00 = x00.x + x00.y + x01.x + x01.y;
            c00 += simd_shuffle_xor(c00, 2); c00 += simd_shuffle_xor(c00, 4); c00 += simd_shuffle_xor(c00, 16);
            float c01 = x02.x + x02.y + x03.x + x03.y;
            c01 += simd_shuffle_xor(c01, 2); c01 += simd_shuffle_xor(c01, 4); c01 += simd_shuffle_xor(c01, 16);
            float c10 = x10.x + x10.y + x11.x + x11.y;
            c10 += simd_shuffle_xor(c10, 2); c10 += simd_shuffle_xor(c10, 4); c10 += simd_shuffle_xor(c10, 16);
            float c11 = x12.x + x12.y + x13.x + x13.y;
            c11 += simd_shuffle_xor(c11, 2); c11 += simd_shuffle_xor(c11, 4); c11 += simd_shuffle_xor(c11, 16);

            simdgroup_half8x8 mb0, mb1, mb2, mb3, mb4, mb5, mb6, mb7;
            mb0.thread_elements()[0] = half(x00.x); mb0.thread_elements()[1] = half(x10.x);
            mb1.thread_elements()[0] = half(x00.y); mb1.thread_elements()[1] = half(x10.y);
            mb2.thread_elements()[0] = half(x01.x); mb2.thread_elements()[1] = half(x11.x);
            mb3.thread_elements()[0] = half(x01.y); mb3.thread_elements()[1] = half(x11.y);
            mb4.thread_elements()[0] = half(x02.x); mb4.thread_elements()[1] = half(x12.x);
            mb5.thread_elements()[0] = half(x02.y); mb5.thread_elements()[1] = half(x12.y);
            mb6.thread_elements()[0] = half(x03.x); mb6.thread_elements()[1] = half(x13.x);
            mb7.thread_elements()[0] = half(x03.y); mb7.thread_elements()[1] = half(x13.y);

            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                device const block_q5_K *xb = x[t] + b;
                const uint2 q = *((device const uint2 *)(xb->qs + 32 * p) + (fn >> 1));
                const float2 dm  = float2(as_type<half2>(dm_arr[t]));
                const float2 sm0 = mma_k4_scale_min(sc_arr[t], 2 * p + 0);
                const float2 sm1 = mma_k4_scale_min(sc_arr[t], 2 * p + 1);

                half2 fa0[2], fa1[2], fb0[2], fb1[2];
                mma_q5_K_frags(q.x, qh_arr[t].x >> (2 * p), fa0, fb0);
                mma_q5_K_frags(q.y, qh_arr[t].y >> (2 * p), fa1, fb1);

                simdgroup_float8x8 mp0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = fa0[0].x; ma.thread_elements()[1] = fa0[0].y; simdgroup_multiply_accumulate(mp0, ma, mb0, mp0);
                ma.thread_elements()[0] = fa0[1].x; ma.thread_elements()[1] = fa0[1].y; simdgroup_multiply_accumulate(mp0, ma, mb1, mp0);
                ma.thread_elements()[0] = fa1[0].x; ma.thread_elements()[1] = fa1[0].y; simdgroup_multiply_accumulate(mp0, ma, mb2, mp0);
                ma.thread_elements()[0] = fa1[1].x; ma.thread_elements()[1] = fa1[1].y; simdgroup_multiply_accumulate(mp0, ma, mb3, mp0);

                const float dsc0 = dm.x * sm0.x;
                const float dmn0 = dm.y * sm0.y;
                acc[t][0] = fma(dsc0, mp0.thread_elements()[0], fma(-dmn0, c00, acc[t][0]));
                acc[t][1] = fma(dsc0, mp0.thread_elements()[1], fma(-dmn0, c10, acc[t][1]));

                simdgroup_float8x8 mp1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
                ma.thread_elements()[0] = fb0[0].x; ma.thread_elements()[1] = fb0[0].y; simdgroup_multiply_accumulate(mp1, ma, mb4, mp1);
                ma.thread_elements()[0] = fb0[1].x; ma.thread_elements()[1] = fb0[1].y; simdgroup_multiply_accumulate(mp1, ma, mb5, mp1);
                ma.thread_elements()[0] = fb1[0].x; ma.thread_elements()[1] = fb1[0].y; simdgroup_multiply_accumulate(mp1, ma, mb6, mp1);
                ma.thread_elements()[0] = fb1[1].x; ma.thread_elements()[1] = fb1[1].y; simdgroup_multiply_accumulate(mp1, ma, mb7, mp1);

                const float dsc1 = dm.x * sm1.x * hi_scale;
                const float dmn1 = dm.y * sm1.y;
                acc[t][0] = fma(dsc1, mp1.thread_elements()[0], fma(-dmn1, c01, acc[t][0]));
                acc[t][1] = fma(dsc1, mp1.thread_elements()[1], fma(-dmn1, c11, acc[t][1]));
            }
        }
    }

    if (NSG_C == 1) {
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const int row = i01 + 8 * t + (int)fm;
            if (row < (int)a.N) {
                if ((int)fn + 0 < (int)a.T) Y[(size_t)(fn + 0) * a.N + row] = acc[t][0] * a.alpha;
                if ((int)fn + 1 < (int)a.T) Y[(size_t)(fn + 1) * a.N + row] = acc[t][1] * a.alpha;
            }
        }
        return;
    }

    const int sg_stride = NT * 64;
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        threadgroup float *dst = shmem + (int)sgitg * sg_stride + t * 64 + (int)fm * 8 + (int)fn;
        dst[0] = acc[t][0];
        dst[1] = acc[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const int row = i01 + 8 * t + (int)fm;
            if (row < (int)a.N) {
                float v0 = 0.0f, v1 = 0.0f;
                #pragma unroll
                for (short sg = 0; sg < NSG_C; ++sg) {
                    threadgroup const float *src = shmem + sg * sg_stride + t * 64 + (int)fm * 8 + (int)fn;
                    v0 += src[0]; v1 += src[1];
                }
                if ((int)fn + 0 < (int)a.T) Y[(size_t)(fn + 0) * a.N + row] = v0 * a.alpha;
                if ((int)fn + 1 < (int)a.T) Y[(size_t)(fn + 1) * a.N + row] = v1 * a.alpha;
            }
        }
    }
}

template <short NT, short NSG_C>
kernel void q4_mma_q4_K_m1_sb(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr float hi_scale = 1.0f / 16.0f;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int nb  = (int)(a.K >> 8);

    device const block_q4_K *W0 = (device const block_q4_K *)(w_base + a.w_off);
    device const block_q4_K *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = W0 + (size_t)r * nb;
    }

    device const float2 *y0 = (device const float2 *)(X + (size_t)min((int)fn + 0, (int)a.T - 1) * a.K + 8 * (fm >> 1) + 2 * (fm & 1));
    device const float2 *y1 = (device const float2 *)(X + (size_t)min((int)fn + 1, (int)a.T - 1) * a.K + 8 * (fm >> 1) + 2 * (fm & 1));

    float acc[NT][2] = {};

    for (int b = (int)sgitg; b < nb; b += NSG_C) {
        uint dm_arr[NT];
        uint sc_arr[NT][3];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const block_q4_K *xb = x[t] + b;
            device const uint *sp = (device const uint *)xb->scales;
            dm_arr[t]    = *((device const uint *)xb);
            sc_arr[t][0] = sp[0];
            sc_arr[t][1] = sp[1];
            sc_arr[t][2] = sp[2];
        }

        #pragma unroll
        for (short p = 0; p < 4; ++p) {
            const int base = (b * 4 + p) * 32;
            const float2 x00 = y0[base + 0],  x01 = y0[base + 2];
            const float2 x02 = y0[base + 16], x03 = y0[base + 18];
            const float2 x10 = y1[base + 0],  x11 = y1[base + 2];
            const float2 x12 = y1[base + 16], x13 = y1[base + 18];

            float c00 = x00.x + x00.y + x01.x + x01.y;
            c00 += simd_shuffle_xor(c00, 2); c00 += simd_shuffle_xor(c00, 4); c00 += simd_shuffle_xor(c00, 16);
            float c01 = x02.x + x02.y + x03.x + x03.y;
            c01 += simd_shuffle_xor(c01, 2); c01 += simd_shuffle_xor(c01, 4); c01 += simd_shuffle_xor(c01, 16);
            float c10 = x10.x + x10.y + x11.x + x11.y;
            c10 += simd_shuffle_xor(c10, 2); c10 += simd_shuffle_xor(c10, 4); c10 += simd_shuffle_xor(c10, 16);
            float c11 = x12.x + x12.y + x13.x + x13.y;
            c11 += simd_shuffle_xor(c11, 2); c11 += simd_shuffle_xor(c11, 4); c11 += simd_shuffle_xor(c11, 16);

            simdgroup_half8x8 mb0, mb1, mb2, mb3, mb4, mb5, mb6, mb7;
            mb0.thread_elements()[0] = half(x00.x); mb0.thread_elements()[1] = half(x10.x);
            mb1.thread_elements()[0] = half(x00.y); mb1.thread_elements()[1] = half(x10.y);
            mb2.thread_elements()[0] = half(x01.x); mb2.thread_elements()[1] = half(x11.x);
            mb3.thread_elements()[0] = half(x01.y); mb3.thread_elements()[1] = half(x11.y);
            mb4.thread_elements()[0] = half(x02.x); mb4.thread_elements()[1] = half(x12.x);
            mb5.thread_elements()[0] = half(x02.y); mb5.thread_elements()[1] = half(x12.y);
            mb6.thread_elements()[0] = half(x03.x); mb6.thread_elements()[1] = half(x13.x);
            mb7.thread_elements()[0] = half(x03.y); mb7.thread_elements()[1] = half(x13.y);

            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                device const block_q4_K *xb = x[t] + b;
                const uint2 q = *((device const uint2 *)(xb->qs + 32 * p) + (fn >> 1));
                const float2 dm  = float2(as_type<half2>(dm_arr[t]));
                const float2 sm0 = mma_k4_scale_min(sc_arr[t], 2 * p + 0);
                const float2 sm1 = mma_k4_scale_min(sc_arr[t], 2 * p + 1);

                half2 fa0[2], fa1[2], fb0[2], fb1[2];
                mma_q4_K_frags(q.x, fa0, fb0);
                mma_q4_K_frags(q.y, fa1, fb1);

                simdgroup_float8x8 mp0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = fa0[0].x; ma.thread_elements()[1] = fa0[0].y; simdgroup_multiply_accumulate(mp0, ma, mb0, mp0);
                ma.thread_elements()[0] = fa0[1].x; ma.thread_elements()[1] = fa0[1].y; simdgroup_multiply_accumulate(mp0, ma, mb1, mp0);
                ma.thread_elements()[0] = fa1[0].x; ma.thread_elements()[1] = fa1[0].y; simdgroup_multiply_accumulate(mp0, ma, mb2, mp0);
                ma.thread_elements()[0] = fa1[1].x; ma.thread_elements()[1] = fa1[1].y; simdgroup_multiply_accumulate(mp0, ma, mb3, mp0);

                const float dsc0 = dm.x * sm0.x;
                const float dmn0 = dm.y * sm0.y;
                acc[t][0] = fma(dsc0, mp0.thread_elements()[0], fma(-dmn0, c00, acc[t][0]));
                acc[t][1] = fma(dsc0, mp0.thread_elements()[1], fma(-dmn0, c10, acc[t][1]));

                simdgroup_float8x8 mp1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
                ma.thread_elements()[0] = fb0[0].x; ma.thread_elements()[1] = fb0[0].y; simdgroup_multiply_accumulate(mp1, ma, mb4, mp1);
                ma.thread_elements()[0] = fb0[1].x; ma.thread_elements()[1] = fb0[1].y; simdgroup_multiply_accumulate(mp1, ma, mb5, mp1);
                ma.thread_elements()[0] = fb1[0].x; ma.thread_elements()[1] = fb1[0].y; simdgroup_multiply_accumulate(mp1, ma, mb6, mp1);
                ma.thread_elements()[0] = fb1[1].x; ma.thread_elements()[1] = fb1[1].y; simdgroup_multiply_accumulate(mp1, ma, mb7, mp1);

                const float dsc1 = dm.x * sm1.x * hi_scale;
                const float dmn1 = dm.y * sm1.y;
                acc[t][0] = fma(dsc1, mp1.thread_elements()[0], fma(-dmn1, c01, acc[t][0]));
                acc[t][1] = fma(dsc1, mp1.thread_elements()[1], fma(-dmn1, c11, acc[t][1]));
            }
        }
    }

    const int sg_stride = NT * 64;
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        threadgroup float *dst = shmem + (int)sgitg * sg_stride + t * 64 + (int)fm * 8 + (int)fn;
        dst[0] = acc[t][0];
        dst[1] = acc[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const int row = i01 + 8 * t + (int)fm;
            if (row < (int)a.N) {
                float v0 = 0.0f, v1 = 0.0f;
                #pragma unroll
                for (short sg = 0; sg < NSG_C; ++sg) {
                    threadgroup const float *src = shmem + sg * sg_stride + t * 64 + (int)fm * 8 + (int)fn;
                    v0 += src[0]; v1 += src[1];
                }
                if ((int)fn + 0 < (int)a.T) Y[(size_t)(fn + 0) * a.N + row] = v0 * a.alpha;
                if ((int)fn + 1 < (int)a.T) Y[(size_t)(fn + 1) * a.N + row] = v1 * a.alpha;
            }
        }
    }
}

template <short NT, short NSG_TG>
kernel void q4_mma_iq4_xs_m1_rows(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = ((int)tgpig.x * NSG_TG + (int)sgitg) * (8 * NT);
    if (i01 >= (int)a.N) return;
    const int nb256 = (int)(a.K >> 8);

    device const block_iq4_xs *W0 = (device const block_iq4_xs *)(w_base + a.w_off);
    device const block_iq4_xs *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = W0 + (size_t)r * nb256;
    }

    device const float2 *y0 = (device const float2 *)(X + (size_t)min((int)fn + 0, (int)a.T - 1) * a.K + 2 * fm);
    device const float2 *y1 = (device const float2 *)(X + (size_t)min((int)fn + 1, (int)a.T - 1) * a.K + 2 * fm);

    float acc[NT][2] = {};

    for (int b = 0; b < nb256; ++b) {
        float d_arr[NT];
        uint  sh_arr[NT], sl_arr[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const block_iq4_xs *xb = x[t] + b;
            d_arr[t]  = float(xb->d);
            sh_arr[t] = uint(xb->scales_h);
            sl_arr[t] = *(device const uint *)xb->scales_l;
        }
        #pragma unroll
        for (short ib32 = 0; ib32 < 8; ++ib32) {
            const int base = (b * 8 + ib32) * 16;
            const float2 b00 = y0[base + 0], b01 = y0[base + 8];
            const float2 b10 = y1[base + 0], b11 = y1[base + 8];

            simdgroup_half8x8 mb0, mb1, mb2, mb3;
            mb0.thread_elements()[0] = half(b00.x); mb0.thread_elements()[1] = half(b10.x);
            mb1.thread_elements()[0] = half(b01.x); mb1.thread_elements()[1] = half(b11.x);
            mb2.thread_elements()[0] = half(b00.y); mb2.thread_elements()[1] = half(b10.y);
            mb3.thread_elements()[0] = half(b01.y); mb3.thread_elements()[1] = half(b11.y);

            const uint sl_sh = (uint)(ib32 * 4);
            const uint sh_sh = (uint)(ib32 * 2);

            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                device const block_iq4_xs *xb = x[t] + b;
                device const ushort *qs = (device const ushort *)(xb->qs + 16 * ib32) + fn;
                const ushort2 qc = ushort2(qs[0], qs[1]);
                const int ls = (int)((sl_arr[t] >> sl_sh) & 0xfu) | (int)(((sh_arr[t] >> sh_sh) & 3u) << 4);
                const float dc = d_arr[t] * float(ls - 32);

                simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
                simdgroup_half8x8 ma;
                ushort2 qq;
                qq = qc & 0x000Fu;
                ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x]; ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y];
                simdgroup_multiply_accumulate(mp, ma, mb0, mp);
                qq = (qc >> 4) & 0x000Fu;
                ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x]; ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y];
                simdgroup_multiply_accumulate(mp, ma, mb1, mp);
                qq = (qc >> 8) & 0x000Fu;
                ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x]; ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y];
                simdgroup_multiply_accumulate(mp, ma, mb2, mp);
                qq = (qc >> 12) & 0x000Fu;
                ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x]; ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y];
                simdgroup_multiply_accumulate(mp, ma, mb3, mp);

                acc[t][0] = fma(dc, mp.thread_elements()[0], acc[t][0]);
                acc[t][1] = fma(dc, mp.thread_elements()[1], acc[t][1]);
            }
        }
    }
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        const int row = i01 + 8 * t + (int)fm;
        if (row < (int)a.N) {
            if ((int)fn + 0 < (int)a.T) Y[(size_t)(fn + 0) * a.N + row] = acc[t][0] * a.alpha;
            if ((int)fn + 1 < (int)a.T) Y[(size_t)(fn + 1) * a.N + row] = acc[t][1] * a.alpha;
        }
    }
}

template [[host_name("q4_mma_q5_K_m1_nt2_sg2")]]   kernel void q4_mma_q5_K_m1_sb<2, 2>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort);
template [[host_name("q4_mma_q5_K_m1_nt2_sg4")]]   kernel void q4_mma_q5_K_m1_sb<2, 4>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort);
template [[host_name("q4_mma_q5_K_m1_nt2_sg8")]]   kernel void q4_mma_q5_K_m1_sb<2, 8>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort);
template [[host_name("q4_mma_q4_K_m1_nt2_sg8")]]   kernel void q4_mma_q4_K_m1_sb<2, 8>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort);
template [[host_name("q4_mma_iq4_xs_m1_nt2_sg8")]] kernel void q4_mma_iq4_xs_m1_rows<2, 8>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, uint2, ushort, ushort);

// K-split superblock-loop IQ4_XS for N < 4096 (e.g. ssm_out/attn_o N=2048 -> 128 TGs instead of 16 TGs!)
template <short NT, short NSG_C>
kernel void q4_mma_iq4_xs_m1_ksplit(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int nb256 = (int)(a.K >> 8);
    device const block_iq4_xs *W0 = (device const block_iq4_xs *)(w_base + a.w_off);
    device const block_iq4_xs *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) x[t] = W0 + (size_t)min(i01 + 8 * t + (int)fm, (int)a.N - 1) * nb256;
    device const float2 *y0 = (device const float2 *)(X + (size_t)min((int)fn + 0, (int)a.T - 1) * a.K + 2 * fm);
    device const float2 *y1 = (device const float2 *)(X + (size_t)min((int)fn + 1, (int)a.T - 1) * a.K + 2 * fm);
    float acc[NT][2] = {};
    for (int b = (int)sgitg; b < nb256; b += NSG_C) {
        float d_arr[NT]; uint sh_arr[NT], sl_arr[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const block_iq4_xs *xb = x[t] + b;
            d_arr[t] = float(xb->d); sh_arr[t] = uint(xb->scales_h); sl_arr[t] = *(device const uint *)xb->scales_l;
        }
        #pragma unroll
        for (short ib32 = 0; ib32 < 8; ++ib32) {
            const int base = (b * 8 + ib32) * 16;
            const float2 b00 = y0[base + 0], b01 = y0[base + 8];
            const float2 b10 = y1[base + 0], b11 = y1[base + 8];
            simdgroup_half8x8 mb0, mb1, mb2, mb3;
            mb0.thread_elements()[0] = half(b00.x); mb0.thread_elements()[1] = half(b10.x);
            mb1.thread_elements()[0] = half(b01.x); mb1.thread_elements()[1] = half(b11.x);
            mb2.thread_elements()[0] = half(b00.y); mb2.thread_elements()[1] = half(b10.y);
            mb3.thread_elements()[0] = half(b01.y); mb3.thread_elements()[1] = half(b11.y);
            const uint sl_sh = (uint)(ib32 * 4), sh_sh = (uint)(ib32 * 2);
            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                device const ushort *qs = (device const ushort *)((x[t] + b)->qs + 16 * ib32) + fn;
                const ushort2 qc = ushort2(qs[0], qs[1]);
                const int ls = (int)((sl_arr[t] >> sl_sh) & 0xfu) | (int)(((sh_arr[t] >> sh_sh) & 3u) << 4);
                const float dc = d_arr[t] * float(ls - 32);
                simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
                simdgroup_half8x8 ma; ushort2 qq;
                qq = qc & 0x000Fu;        ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x]; ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y]; simdgroup_multiply_accumulate(mp, ma, mb0, mp);
                qq = (qc >> 4) & 0x000Fu; ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x]; ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y]; simdgroup_multiply_accumulate(mp, ma, mb1, mp);
                qq = (qc >> 8) & 0x000Fu; ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x]; ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y]; simdgroup_multiply_accumulate(mp, ma, mb2, mp);
                qq = (qc >> 12) & 0x000Fu;ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x]; ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y]; simdgroup_multiply_accumulate(mp, ma, mb3, mp);
                acc[t][0] = fma(dc, mp.thread_elements()[0], acc[t][0]);
                acc[t][1] = fma(dc, mp.thread_elements()[1], acc[t][1]);
            }
        }
    }
    const int sg_stride = NT * 64;
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        threadgroup float *dst = shmem + (int)sgitg * sg_stride + t * 64 + (int)fm * 8 + (int)fn;
        dst[0] = acc[t][0]; dst[1] = acc[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const int row = i01 + 8 * t + (int)fm;
            if (row < (int)a.N) {
                float v0 = 0.0f, v1 = 0.0f;
                #pragma unroll
                for (short sg = 0; sg < NSG_C; ++sg) {
                    threadgroup const float *src = shmem + sg * sg_stride + t * 64 + (int)fm * 8 + (int)fn;
                    v0 += src[0]; v1 += src[1];
                }
                if ((int)fn + 0 < (int)a.T) Y[(size_t)(fn + 0) * a.N + row] = v0 * a.alpha;
                if ((int)fn + 1 < (int)a.T) Y[(size_t)(fn + 1) * a.N + row] = v1 * a.alpha;
            }
        }
    }
}

// Fast BF16 half8x8 MMA for Apple7 (5.3-5.6x faster than float8x8 DeqBf16 on ssm_beta_alpha, attn_k/v, indexer q/k!)
template <short NT, short NSG_C>
kernel void q4_mma_bf16_m1(
        device const uint8_t *w_base [[buffer(0)]],
        device const float   *X      [[buffer(1)]],
        device       float   *Y      [[buffer(2)]],
        constant     DenseMMArgs &a  [[buffer(3)]],
        threadgroup  float   *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * (8 * NT);
    const int nb  = (int)(a.K >> 5);

    device const uint16_t *W0 = (device const uint16_t *)(w_base + a.w_off);
    device const ushort2 *x[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        int r = min(i01 + 8 * t + (int)fm, (int)a.N - 1);
        x[t] = (device const ushort2 *)(W0 + (size_t)r * a.K + 4 * fn);
    }
    device const float2 *y0 = (device const float2 *)(X + (size_t)min((int)fn + 0, (int)a.T - 1) * a.K + 8 * (fm >> 1) + 2 * (fm & 1));
    device const float2 *y1 = (device const float2 *)(X + (size_t)min((int)fn + 1, (int)a.T - 1) * a.K + 8 * (fm >> 1) + 2 * (fm & 1));

    simdgroup_float8x8 mc[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) mc[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int ib = (int)sgitg; ib < nb; ib += NSG_C) {
        const float2 b00 = y0[ib * 16 + 0], b01 = y0[ib * 16 + 2];
        const float2 b10 = y1[ib * 16 + 0], b11 = y1[ib * 16 + 2];
        simdgroup_half8x8 mb0, mb1, mb2, mb3;
        mb0.thread_elements()[0] = half(b00.x); mb0.thread_elements()[1] = half(b10.x);
        mb1.thread_elements()[0] = half(b00.y); mb1.thread_elements()[1] = half(b10.y);
        mb2.thread_elements()[0] = half(b01.x); mb2.thread_elements()[1] = half(b11.x);
        mb3.thread_elements()[0] = half(b01.y); mb3.thread_elements()[1] = half(b11.y);

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const ushort2 *hp = x[t] + ib * 16;
            const ushort2 u0 = hp[0], u1 = hp[1], u2 = hp[2], u3 = hp[3];
            half2 h0 = half2(as_type<float>(uint(u0.x) << 16), as_type<float>(uint(u0.y) << 16));
            half2 h1 = half2(as_type<float>(uint(u1.x) << 16), as_type<float>(uint(u1.y) << 16));
            half2 h2 = half2(as_type<float>(uint(u2.x) << 16), as_type<float>(uint(u2.y) << 16));
            half2 h3 = half2(as_type<float>(uint(u3.x) << 16), as_type<float>(uint(u3.y) << 16));
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h0.x; ma.thread_elements()[1] = h1.x; simdgroup_multiply_accumulate(mc[t], ma, mb0, mc[t]);
            ma.thread_elements()[0] = h0.y; ma.thread_elements()[1] = h1.y; simdgroup_multiply_accumulate(mc[t], ma, mb1, mc[t]);
            ma.thread_elements()[0] = h2.x; ma.thread_elements()[1] = h3.x; simdgroup_multiply_accumulate(mc[t], ma, mb2, mc[t]);
            ma.thread_elements()[0] = h2.y; ma.thread_elements()[1] = h3.y; simdgroup_multiply_accumulate(mc[t], ma, mb3, mc[t]);
        }
    }

    const int sg_stride = NT * 64;
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        threadgroup float *dst = shmem + (int)sgitg * sg_stride + t * 64 + (int)fm * 8 + (int)fn;
        dst[0] = mc[t].thread_elements()[0];
        dst[1] = mc[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const int row = i01 + 8 * t + (int)fm;
            if (row < (int)a.N) {
                float v0 = 0.0f, v1 = 0.0f;
                #pragma unroll
                for (short sg = 0; sg < NSG_C; ++sg) {
                    threadgroup const float *src = shmem + sg * sg_stride + t * 64 + (int)fm * 8 + (int)fn;
                    v0 += src[0]; v1 += src[1];
                }
                if ((int)fn + 0 < (int)a.T) Y[(size_t)(fn + 0) * a.N + row] = v0 * a.alpha;
                if ((int)fn + 1 < (int)a.T) Y[(size_t)(fn + 1) * a.N + row] = v1 * a.alpha;
            }
        }
    }
}

template [[host_name("q4_mma_iq4_xs_m1_ks_nt2_sg8")]] kernel void q4_mma_iq4_xs_m1_ksplit<2, 8>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort);
template [[host_name("q4_mma_bf16_m1_nt1_sg8")]]      kernel void q4_mma_bf16_m1<1, 8>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort);
template [[host_name("q4_mma_bf16_m1_nt1_sg16")]]     kernel void q4_mma_bf16_m1<1, 16>(device const uint8_t *, device const float *, device float *, constant DenseMMArgs &, threadgroup float *, uint2, ushort, ushort);
#endif // !Q4_HAS_TENSOR

// ============================================================================
// Two-stage output head (Q4H_HEAD1B): 1-bit rotated copy picks 1,024 rows, the Q5_K rows decide. See m6_opt/README.md.
// ============================================================================
#define H1_BLOCKS 512u
struct H1Args { uint rows, T, w_off_lo, w_off_hi; };

kernel void h1_rotate(device const float *x [[buffer(0)]], device const uchar *sgn [[buffer(1)]], device uint *planes [[buffer(2)]],
                      device float2 *meta [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float v[2048]; threadgroup float acc[256];
    for (uint k = i; k < 2048; k += 256) { float a = x[t * 2048 + k]; v[k] = ((sgn[k >> 3] >> (k & 7)) & 1) ? -a : a; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < 2048; h <<= 1) {
        for (uint k = i; k < 1024; k += 256) { uint lo = (k & (h - 1)) | ((k & ~(h - 1)) << 1), hi = lo + h; float a = v[lo], b = v[hi]; v[lo] = a + b; v[hi] = a - b; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s = 0; for (uint k = i; k < 2048; k += 256) s += v[k] * v[k];
    acc[i] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128; h; h >>= 1) { if (i < h) acc[i] += acc[i + h]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    const float inv = 8.0f / (2.9f * sqrt(acc[0] / 2048.0f) + 1e-20f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // each thread packs 8 values; four threads share one word
    uchar p[4] = {0, 0, 0, 0}; uint sq = 0;
    for (uint k = 0; k < 8; ++k) { uint q = uint(clamp(floor(v[i * 8 + k] * inv), -8.0f, 7.0f) + 8.0f); sq += q; for (uint b = 0; b < 4; ++b) p[b] |= uchar(((q >> b) & 1) << k); }
    for (uint b = 0; b < 4; ++b) ((device uchar *)(planes + (t * 4 + b) * 64))[i] = p[b];
    acc[i] = float(sq); threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128; h; h >>= 1) { if (i < h) acc[i] += acc[i + h]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    if (!i) meta[t] = float2(acc[0], 0);
}

template <int T>
inline void h1_scan(device const uint2 *bits, device const half2 *rs, device const uint *planes, device const float2 *meta,
                    device uint *cand, uint rows, uint blk, uint lane) {
    const uint per = rows / H1_BLOCKS, r0 = blk * per; uint2 xp[T][4]; float sq[T]; float v1[T], v2[T]; uint i1[T], i2[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) { for (int b = 0; b < 4; ++b) xp[t][b] = ((device const uint2 *)(planes + (t * 4 + b) * 64))[lane]; sq[t] = meta[t].x; v1[t] = v2[t] = -1e30f; i1[t] = i2[t] = r0; }
    device const uint2 *w = bits + (size_t)r0 * 32 + lane; uint2 nx = w[0];
    for (uint r = 0; r < per; ++r) {
        const uint2 c = nx; if (r + 1 < per) nx = w[(r + 1) * 32];
        const float2 m = float2(rs[r0 + r]);   // (row scale, 7.5 * (2 * ones - 2048))
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            ushort2 a = ushort2(popcount(c & xp[t][0])) + (ushort2(popcount(c & xp[t][1])) << 1) + (ushort2(popcount(c & xp[t][2])) << 2) + (ushort2(popcount(c & xp[t][3])) << 3);
            const float s = m.x * (2.0f * float(simd_sum(ushort(a.x + a.y))) - sq[t] - m.y);
            if (s > v1[t]) { v2[t] = v1[t]; i2[t] = i1[t]; v1[t] = s; i1[t] = r0 + r; } else if (s > v2[t]) { v2[t] = s; i2[t] = r0 + r; }
        }
    }
    if (!lane) for (int t = 0; t < T; ++t) { cand[(t * H1_BLOCKS + blk) * 2] = i1[t]; cand[(t * H1_BLOCKS + blk) * 2 + 1] = i2[t]; }
}
#define SCAN(N) kernel void h1_scan_##N(device const uint2 *bits [[buffer(0)]], device const half2 *rs [[buffer(1)]], device const uint *planes [[buffer(2)]], \
    device const float2 *meta [[buffer(3)]], device uint *cand [[buffer(4)]], constant H1Args &a [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { h1_scan<N>(bits, rs, planes, meta, cand, a.rows, tg * 4 + sg, lane); }
SCAN(1) SCAN(2) SCAN(3) SCAN(4) SCAN(5) SCAN(6) SCAN(7) SCAN(8)

#define Q4_CAND_PTR device const Q4Cand *
// Q4_SAMPLE_BEGIN  (compiled for the GPU here and for the CPU by the distribution test)
#define Q4_SAMPLE_MAX_K 256u
#define Q4_SAMPLE_CANDS 1024u          // two-stage head: 2 candidates x 512 blocks
#define Q4_SAMPLE_FULL_CANDS 4096u     // full head: 4 candidates x 1024 strided blocks
struct Q4Cand { float v; uint id; };
struct Q4Sample { float inv_temp; float top_p; uint top_k; uint seed_lo; uint seed_hi; uint pos; uint n; };

static inline uint q4_mix(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
// Counter-based Gumbel(0,1) keyed by (seed, absolute position, token id): no state, no batch dependence.
static inline float q4_gumbel(uint seed_lo, uint seed_hi, uint pos, uint id) {
    const uint h = q4_mix(q4_mix(q4_mix(q4_mix(seed_lo) ^ seed_hi) ^ pos) ^ id);
    const float u = (float(h >> 9) + 0.5f) * (1.0f / 8388608.0f);
    return -log(-log(u));
}
// temperature -> top_k -> top_p (the Hugging Face order), then argmax(logit/T + Gumbel) over the survivors.
static inline uint q4_sample_pick(Q4_CAND_PTR c, const Q4Sample s, uint pos) {
    float tv[Q4_SAMPLE_MAX_K]; uint ti[Q4_SAMPLE_MAX_K];
    const uint K = s.top_k == 0u || s.top_k > Q4_SAMPLE_MAX_K ? Q4_SAMPLE_MAX_K : s.top_k;
    uint n = 0;
    for (uint r = 0; r < s.n; ++r) {
        const float v = c[r].v; const uint id = c[r].id;
        if (n == K && !(v > tv[K - 1u])) continue;
        bool dup = false;
        for (uint j = 0; j < n; ++j) if (ti[j] == id) { dup = true; break; }
        if (dup) continue;
        uint j = n < K ? n++ : K - 1u;
        for (; j > 0u && v > tv[j - 1u]; --j) { tv[j] = tv[j - 1u]; ti[j] = ti[j - 1u]; }
        tv[j] = v; ti[j] = id;
    }
    float z = 0.0f;
    for (uint j = 0; j < n; ++j) z += exp((tv[j] - tv[0]) * s.inv_temp);
    float cum = 0.0f, best = -1e30f; uint out = ti[0];
    for (uint j = 0; j < n; ++j) {
        const float lp = (tv[j] - tv[0]) * s.inv_temp;
        const float g = lp + q4_gumbel(s.seed_lo, s.seed_hi, pos, ti[j]);
        if (g > best) { best = g; out = ti[j]; }
        cum += exp(lp) / z;
        if (cum >= s.top_p) break;   // smallest prefix whose mass reaches top_p
    }
    return out;
}
// Q4_SAMPLE_END
kernel void h1_exact_all(device const uchar *w0 [[buffer(0)]], device const uint *ids [[buffer(1)]], device const uint *cand [[buffer(2)]], device const float *x [[buffer(3)]],
                     device Q4Cand *all [[buffer(4)]], constant H1Args &a [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *w = w0 + (((size_t)a.w_off_hi << 32) | a.w_off_lo); device const float4 *x4 = (device const float4 *)(x + tg.y * 2048 + lane * 64);
    half4 xl[8], xh[8]; for (int k = 0; k < 8; ++k) { xl[k] = half4(x4[k]); xh[k] = half4(x4[8 + k]); }
    const uint blk = lane >> 2, j = lane & 3;
    for (uint c = 0; c < 4; ++c) {
        const uint id = ids[cand[tg.y * 1024 + tg.x * 16 + sg * 4 + c]]; device const uchar *p = w + (size_t)id * 1408 + blk * 176;
        const half2 d = *(device const half2 *)p; device const uchar *sc = p + 4; const uint k0 = 2 * j, k1 = k0 + 1;   // two 32-weight sub-blocks; 6-bit scales and minimums, packed in 12 bytes
        const uchar s0 = k0 < 4 ? sc[k0] & 63 : (sc[4 + k0] & 15) | ((sc[k0 - 4] >> 2) & 48), m0 = k0 < 4 ? sc[4 + k0] & 63 : (sc[4 + k0] >> 4) | ((sc[k0] >> 2) & 48);
        const uchar s1 = k1 < 4 ? sc[k1] & 63 : (sc[4 + k1] & 15) | ((sc[k1 - 4] >> 2) & 48), m1 = k1 < 4 ? sc[4 + k1] & 63 : (sc[4 + k1] >> 4) | ((sc[k1] >> 2) & 48);
        device const uchar4 *qh = (device const uchar4 *)(p + 16), *qs = (device const uchar4 *)(p + 48 + j * 32); const uchar b0 = uchar(1u << (2 * j)), bb1 = uchar(2u << (2 * j));
        float d0 = 0, d1 = 0; half t0 = 0, t1 = 0;
        for (int k = 0; k < 8; ++k) { const uchar4 q = qs[k], h = qh[k]; d0 += float(dot(half4(q & 15) + select(half4(0), half4(16), (h & b0) != 0), xl[k])); d1 += float(dot(half4(q >> 4) + select(half4(0), half4(16), (h & bb1) != 0), xh[k]));
            t0 += dot(xl[k], half4(1)); t1 += dot(xh[k], half4(1)); }
        const float v = simd_sum(float(d.x) * (float(s0) * d0 + float(s1) * d1) - float(d.y) * (float(m0) * float(t0) + float(m1) * float(t1)));
        if (!lane) all[tg.y * 1024 + tg.x * 16 + sg * 4 + c] = Q4Cand{v, id};
    }
}

kernel void q4_sample_kernel(device const Q4Cand *c [[buffer(0)]], device int *out [[buffer(1)]], constant Q4Sample &s [[buffer(2)]],
                             uint t [[thread_position_in_grid]]) {
    out[t] = int(q4_sample_pick(c + (size_t)t * s.n, s, s.pos + t));
}
// Full head: the best 4 of each of 1024 strided blocks of one row of logits
kernel void q4_sample_cands(device const float *logits [[buffer(0)]], device Q4Cand *c [[buffer(1)]], constant uint &V [[buffer(2)]],
                            uint2 g [[thread_position_in_grid]]) {
    device const float *row = logits + (size_t)g.y * V;
    float v[4] = {-1e30f, -1e30f, -1e30f, -1e30f}; uint id[4] = {g.x, g.x, g.x, g.x};
    for (uint i = g.x; i < V; i += 1024u) {
        const float x = row[i];
        if (!(x > v[3])) continue;
        uint j = 3u;
        for (; j > 0u && x > v[j - 1u]; --j) { v[j] = v[j - 1u]; id[j] = id[j - 1u]; }
        v[j] = x; id[j] = i;
    }
    for (uint j = 0; j < 4u; ++j) c[(size_t)g.y * 4096u + g.x * 4u + j] = Q4Cand{v[j], id[j]};
}

// 16 candidates per threadgroup (4 simdgroups x 4), 64 threadgroups per position; the best two of each go to stage 3
kernel void h1_exact(device const uchar *w0 [[buffer(0)]], device const uint *ids [[buffer(1)]], device const uint *cand [[buffer(2)]], device const float *x [[buffer(3)]],
                     device float2 *pv [[buffer(4)]], device uint *pi [[buffer(5)]], constant H1Args &a [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *w = w0 + (((size_t)a.w_off_hi << 32) | a.w_off_lo); device const float4 *x4 = (device const float4 *)(x + tg.y * 2048 + lane * 64);
    half4 xl[8], xh[8]; for (int k = 0; k < 8; ++k) { xl[k] = half4(x4[k]); xh[k] = half4(x4[8 + k]); }
    const uint blk = lane >> 2, j = lane & 3; float b1 = -1e30f, b2 = -1e30f; uint bi = 0; threadgroup float2 sv[4]; threadgroup uint si[4];
    for (uint c = 0; c < 4; ++c) {
        const uint id = ids[cand[tg.y * 1024 + tg.x * 16 + sg * 4 + c]]; device const uchar *p = w + (size_t)id * 1408 + blk * 176;
        const half2 d = *(device const half2 *)p; device const uchar *sc = p + 4; const uint k0 = 2 * j, k1 = k0 + 1;   // two 32-weight sub-blocks; 6-bit scales and minimums, packed in 12 bytes
        const uchar s0 = k0 < 4 ? sc[k0] & 63 : (sc[4 + k0] & 15) | ((sc[k0 - 4] >> 2) & 48), m0 = k0 < 4 ? sc[4 + k0] & 63 : (sc[4 + k0] >> 4) | ((sc[k0] >> 2) & 48);
        const uchar s1 = k1 < 4 ? sc[k1] & 63 : (sc[4 + k1] & 15) | ((sc[k1 - 4] >> 2) & 48), m1 = k1 < 4 ? sc[4 + k1] & 63 : (sc[4 + k1] >> 4) | ((sc[k1] >> 2) & 48);
        device const uchar4 *qh = (device const uchar4 *)(p + 16), *qs = (device const uchar4 *)(p + 48 + j * 32); const uchar b0 = uchar(1u << (2 * j)), bb1 = uchar(2u << (2 * j));
        float d0 = 0, d1 = 0; half t0 = 0, t1 = 0;
        for (int k = 0; k < 8; ++k) { const uchar4 q = qs[k], h = qh[k]; d0 += float(dot(half4(q & 15) + select(half4(0), half4(16), (h & b0) != 0), xl[k])); d1 += float(dot(half4(q >> 4) + select(half4(0), half4(16), (h & bb1) != 0), xh[k]));
            t0 += dot(xl[k], half4(1)); t1 += dot(xh[k], half4(1)); }
        const float v = simd_sum(float(d.x) * (float(s0) * d0 + float(s1) * d1) - float(d.y) * (float(m0) * float(t0) + float(m1) * float(t1)));
        if (v > b1) { b2 = b1; b1 = v; bi = id; } else if (v > b2 && id != bi) b2 = v;
    }
    if (!lane) { sv[sg] = float2(b1, b2); si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) { float2 b = sv[0]; uint i = si[0]; for (int k = 1; k < 4; ++k) { if (sv[k].x > b.x) { b.y = max(b.x, sv[k].y); b.x = sv[k].x; i = si[k]; } else b.y = max(b.y, sv[k].x); } pv[tg.y * 64 + tg.x] = b; pi[tg.y * 64 + tg.x] = i; }
}

static inline float h1_dot_q6k_lane(
        device const uchar *w, uint id, uint blk, uint j,
        thread const half4 xl[8], thread const half4 xh[8]) {
    device const uchar *p = w + (size_t)id * 1680u + blk * 210u;
    const uint half_idx = j >> 1;
    const uint qhalf = j & 1u;
    device const uchar *ql0 = p + half_idx * 64u;
    device const uchar *ql1 = ql0 + 32u;
    device const uchar *qh  = p + 128u + half_idx * 32u;
    device const char  *sc  = (device const char *)(p + 192u + j * 4u);
    const float d = float(*(device const half *)(p + 208u));
    const uchar ql_sh  = qhalf ? 4u : 0u;
    const uchar qh_sh0 = qhalf ? 4u : 0u;
    const uchar qh_sh1 = qhalf ? 6u : 2u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int o = k * 4;
        const uchar4 l0 = (uchar4(ql0[o], ql0[o+1], ql0[o+2], ql0[o+3]) >> ql_sh) & uchar4(0x0Fu);
        const uchar4 l1 = (uchar4(ql1[o], ql1[o+1], ql1[o+2], ql1[o+3]) >> ql_sh) & uchar4(0x0Fu);
        const uchar4 h  = uchar4(qh[o], qh[o+1], qh[o+2], qh[o+3]);
        const half4 q0 = half4(short4(l0 | (((h >> qh_sh0) & uchar4(3u)) << 4)) - short4(32));
        const half4 q1 = half4(short4(l1 | (((h >> qh_sh1) & uchar4(3u)) << 4)) - short4(32));
        s0 += float(dot(q0, xl[k]));
        s2 += float(dot(q1, xh[k]));
    }
    #pragma unroll
    for (int k = 4; k < 8; ++k) {
        const int o = k * 4;
        const uchar4 l0 = (uchar4(ql0[o], ql0[o+1], ql0[o+2], ql0[o+3]) >> ql_sh) & uchar4(0x0Fu);
        const uchar4 l1 = (uchar4(ql1[o], ql1[o+1], ql1[o+2], ql1[o+3]) >> ql_sh) & uchar4(0x0Fu);
        const uchar4 h  = uchar4(qh[o], qh[o+1], qh[o+2], qh[o+3]);
        const half4 q0 = half4(short4(l0 | (((h >> qh_sh0) & uchar4(3u)) << 4)) - short4(32));
        const half4 q1 = half4(short4(l1 | (((h >> qh_sh1) & uchar4(3u)) << 4)) - short4(32));
        s1 += float(dot(q0, xl[k]));
        s3 += float(dot(q1, xh[k]));
    }
    return simd_sum(d * (float(sc[0]) * s0 + float(sc[1]) * s1 + float(sc[2]) * s2 + float(sc[3]) * s3));
}

kernel void h1_exact_all_q6k(device const uchar *w0 [[buffer(0)]], device const uint *ids [[buffer(1)]], device const uint *cand [[buffer(2)]], device const float *x [[buffer(3)]],
                     device Q4Cand *all [[buffer(4)]], constant H1Args &a [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *w = w0 + (((size_t)a.w_off_hi << 32) | a.w_off_lo); device const float4 *x4 = (device const float4 *)(x + tg.y * 2048 + lane * 64);
    half4 xl[8], xh[8]; for (int k = 0; k < 8; ++k) { xl[k] = half4(x4[k]); xh[k] = half4(x4[8 + k]); }
    const uint blk = lane >> 2, j = lane & 3;
    for (uint c = 0; c < 4; ++c) {
        const uint id = ids[cand[tg.y * 1024 + tg.x * 16 + sg * 4 + c]];
        const float v = h1_dot_q6k_lane(w, id, blk, j, xl, xh);
        if (!lane) all[tg.y * 1024 + tg.x * 16 + sg * 4 + c] = Q4Cand{v, id};
    }
}

kernel void h1_exact_q6k(device const uchar *w0 [[buffer(0)]], device const uint *ids [[buffer(1)]], device const uint *cand [[buffer(2)]], device const float *x [[buffer(3)]],
                     device float2 *pv [[buffer(4)]], device uint *pi [[buffer(5)]], constant H1Args &a [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *w = w0 + (((size_t)a.w_off_hi << 32) | a.w_off_lo); device const float4 *x4 = (device const float4 *)(x + tg.y * 2048 + lane * 64);
    half4 xl[8], xh[8]; for (int k = 0; k < 8; ++k) { xl[k] = half4(x4[k]); xh[k] = half4(x4[8 + k]); }
    const uint blk = lane >> 2, j = lane & 3; float b1 = -1e30f, b2 = -1e30f; uint bi = 0; threadgroup float2 sv[4]; threadgroup uint si[4];
    for (uint c = 0; c < 4; ++c) {
        const uint id = ids[cand[tg.y * 1024 + tg.x * 16 + sg * 4 + c]];
        const float v = h1_dot_q6k_lane(w, id, blk, j, xl, xh);
        if (v > b1) { b2 = b1; b1 = v; bi = id; } else if (v > b2 && id != bi) b2 = v;
    }
    if (!lane) { sv[sg] = float2(b1, b2); si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) { float2 b = sv[0]; uint i = si[0]; for (int k = 1; k < 4; ++k) { if (sv[k].x > b.x) { b.y = max(b.x, sv[k].y); b.x = sv[k].x; i = si[k]; } else b.y = max(b.y, sv[k].x); } pv[tg.y * 64 + tg.x] = b; pi[tg.y * 64 + tg.x] = i; }
}
kernel void h1_best(device const float2 *pv [[buffer(0)]], device const uint *pi [[buffer(1)]], device int *out [[buffer(2)]], device float2 *val [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    float2 b = pv[t * 64]; uint i = pi[t * 64]; for (uint k = 1; k < 64; ++k) { float2 v = pv[t * 64 + k]; if (v.x > b.x) { b.y = max(b.x, v.y); b.x = v.x; i = pi[t * 64 + k]; } else b.y = max(b.y, v.x); }
    out[t] = int(i); val[t] = b; }
// Draft step: same result in the partial-maximum layout mtp_step_prep_gpu_kernel reads (the other partials stay at -1e30)
kernel void h1_best_draft(device const float2 *pv [[buffer(0)]], device const uint *pi [[buffer(1)]], device int *idx [[buffer(2)]], device float *val [[buffer(3)]], uint t [[thread_position_in_grid]]) {
    float2 b = pv[0]; uint i = pi[0]; for (uint k = 1; k < 64; ++k) { float2 v = pv[k]; if (v.x > b.x) { b.y = max(b.x, v.y); b.x = v.x; i = pi[k]; } else b.y = max(b.y, v.x); }
    idx[0] = int(i); val[0] = b.x; val[2048] = b.y; }

// ============================================================================
// GPU-Chained Verify -> Accept/Reject -> Rollback || Catchup -> Draft (Zero Handoff #1!)
// ============================================================================
struct VerifyChainArgs {
    int32_t  verify_toks[12];
    int32_t  eog_ids[8];
    uint32_t T;
    uint32_t pos0;
    uint32_t max_keep;
    uint32_t max_ctx;
    uint32_t max_drafts;
    uint32_t total_vocab;
    uint32_t n_eog;
    uint32_t rb_u32_count;
    uint32_t cu_u32_count;
    uint32_t d0_u32_count;
};

struct VerifyChainOut {
    uint32_t n_acc;
    uint32_t n_keep;
    int32_t  bonus_tok;
    uint32_t stop_draft;
};

// Wave 0 of cb_post (1 TG x 256 threads):
//   1. Exact speculative accept/reject: verify_toks[1..T-1] vs am_out[0..T-2].
//   2. Populates dynamic PleArgs, 30x GdnArgs, catchup + draft QsaFullArgs, and indirect dispatch gates
//      for rollback (skipped on full accept), catchup (skipped on n_acc == 0), and draft step 0.
//   3. Builds draft step 0's eh_in [4, 4096] directly from (bonus_tok, res_hc[n_acc]) before catchup touches res_hc.
kernel void q4_verify_accept_chain_kernel(
        device const int32_t   *am_out    [[buffer(0)]],
        device const float     *res_hc    [[buffer(1)]],
        device const uint16_t  *tok_embd  [[buffer(2)]],
        device const float     *w_enorm   [[buffer(3)]],
        device const float     *w_hnorm   [[buffer(4)]],
        device       float     *eh_in     [[buffer(5)]],
        device VerifyChainOut  *chain_out [[buffer(6)]],
        device PleArgs         *ple_args  [[buffer(7)]],
        device GdnArgs         *gdn_args  [[buffer(8)]],
        device QsaFullArgs     *qa_args   [[buffer(9)]],
        device const uint      *rb_full   [[buffer(10)]],
        device       uint      *rb_cond   [[buffer(11)]],
        device const uint      *cu_full   [[buffer(12)]],
        device       uint      *cu_cond   [[buffer(13)]],
        device const uint      *d0_full   [[buffer(14)]],
        device       uint      *d0_cond   [[buffer(15)]],
        constant VerifyChainArgs &a       [[buffer(16)]],
        device       float     *pend_h    [[buffer(17)]],
        uint tid                          [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t sh_meta[4]; // n_acc, n_keep, bonus_tok, stop_draft
    threadgroup float    sh[256];

    if (tid == 0) {
        uint32_t n_acc = 0u;
        while (n_acc + 1u < a.T && a.verify_toks[n_acc + 1u] == am_out[n_acc]) {
            ++n_acc;
        }
        const uint32_t n_keep = n_acc + 1u;
        const int32_t  bonus_tok = am_out[n_acc];
        bool is_eog = false;
        for (uint32_t e = 0u; e < a.n_eog; ++e) {
            if (bonus_tok == a.eog_ids[e]) { is_eog = true; break; }
        }
        const uint32_t stop_draft = (n_keep >= a.max_keep || is_eog ||
                                     a.pos0 + n_keep >= a.max_ctx ||
                                     (uint32_t)bonus_tok >= a.total_vocab) ? 1u : 0u;
        sh_meta[0] = n_acc;
        sh_meta[1] = n_keep;
        sh_meta[2] = (uint32_t)bonus_tok;
        sh_meta[3] = stop_draft;

        chain_out[0] = VerifyChainOut{ n_acc, n_keep, bonus_tok, stop_draft };
        ple_args[0]  = PleArgs{ 0u, 0u, n_keep };
        qa_args[0]   = QsaFullArgs{ a.pos0 + 1u, n_acc, a.max_ctx };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_acc      = sh_meta[0];
    const uint32_t n_keep     = sh_meta[1];
    const uint32_t bonus_tok  = sh_meta[2];
    const uint32_t stop_draft = sh_meta[3];

    if (tid < 30u) {
        gdn_args[tid] = GdnArgs{ 0u, tid, 0u, n_keep };
    }
    if (tid < a.max_drafts) {
        qa_args[1u + tid] = QsaFullArgs{ a.pos0 + n_keep + tid, 1u, a.max_ctx };
    }

    const bool do_rb = (n_keep < a.T);
    for (uint32_t i = tid; i < a.rb_u32_count; i += 256u) {
        rb_cond[i] = do_rb ? rb_full[i] : 0u;
    }
    // Catchup has 3 mutually exclusive 16-slot buckets (48 u32s each) inside cu_full/cu_cond:
    //   bucket 0 [0..47]:   n_acc == 1 (exact 1-row catchup, fast T=1 matvec!)
    //   bucket 1 [48..95]:  n_acc == 2 (exact 2-row catchup, single NAX tile!)
    //   bucket 2 [96..143]: n_acc >= 3 (T-1 row catchup)
    const bool do_cu = (n_acc > 0u); // also at end of a reply so multi-turn chat keeps blk.40 KV & draft_index complete
    const uint32_t cu_bucket = (n_acc == 1u) ? 0u : (n_acc == 2u) ? 1u : 2u;
    for (uint32_t i = tid; i < a.cu_u32_count; i += 256u) {
        const bool active = do_cu && ((i / 48u) == cu_bucket);
        cu_cond[i] = active ? cu_full[i] : 0u;
    }
    const bool do_d0 = (stop_draft == 0u);
    for (uint32_t i = tid; i < a.d0_u32_count; i += 256u) {
        d0_cond[i] = do_d0 ? d0_full[i] : 0u;
    }

    device const float *h_row = res_hc + (size_t)n_acc * 8192u;
    // Always preserve trunk res_hc[n_acc] into pend_h before catchup eh_proj overwrites res_hc,
    // so eng->pending_h stays exact even if the turn stops on a non-EOG cutoff or hits remaining==1.
    for (uint i = tid; i < 8192u; i += 256u) pend_h[i] = h_row[i];
    if (!do_d0) return;

    // Build draft step 0 eh_in [4, 4096] from (bonus_tok, res_hc[n_acc]) matching mtp_step_prep_gpu_kernel.
    device const uint16_t *eb = tok_embd + (size_t)bonus_tok * 2048u;
    float ev[8];
    float sse = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        uint d = tid + k * 256u;
        float v = as_type<float>(uint(eb[d]) << 16);
        ev[k] = v;
        sse += v * v;
    }
    sh[tid] = sse;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float ie = rsqrt(sh[0] / 2048.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ssh = 0.0f;
    for (uint i = tid; i < 8192u; i += 256u) {
        float h = h_row[i];
        ssh += h * h;
    }
    sh[tid] = ssh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float ih = rsqrt(sh[0] / 8192.0f + 1e-6f);

    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        uint d = tid + k * 256u;
        float e_out = ev[k] * ie * w_enorm[d];
        for (uint c = 0; c < 4; ++c) {
            uint idx = c * 2048u + d;
            eh_in[c * 4096u + d]         = e_out;
            eh_in[c * 4096u + 2048u + d] = h_row[idx] * ih * w_hnorm[idx];
        }
    }
}

// Wave 1a of cb_post (T-1 TGs x 256 threads, gated by cu_cond):
// Builds catchup eh_in rows [0 .. n_acc-1] in buf_conv_out from (verify_toks[t+1], res_hc[t])
// BEFORE catchup eh_proj overwrites res_hc.
kernel void q4_mtp_catchup_eh_kernel(
        device const VerifyChainOut *chain_out [[buffer(0)]],
        device const float          *res_hc    [[buffer(1)]],
        device const uint16_t       *tok_embd  [[buffer(2)]],
        device const float          *w_enorm   [[buffer(3)]],
        device const float          *w_hnorm   [[buffer(4)]],
        device       float          *dst_eh    [[buffer(5)]],
        constant VerifyChainArgs    &a         [[buffer(6)]],
        uint tgid                              [[threadgroup_position_in_grid]],
        uint tid                               [[thread_index_in_threadgroup]]) {
    const uint32_t n_acc = chain_out[0].n_acc;
    if (tgid >= n_acc) return;
    const uint32_t tok = (uint32_t)a.verify_toks[tgid + 1u];
    if (tok >= a.total_vocab) return;

    threadgroup float sh[256];
    device const uint16_t *eb = tok_embd + (size_t)tok * 2048u;
    float ev[8];
    float sse = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        uint d = tid + k * 256u;
        float v = as_type<float>(uint(eb[d]) << 16);
        ev[k] = v;
        sse += v * v;
    }
    sh[tid] = sse;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float ie = rsqrt(sh[0] / 2048.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *h_row = res_hc + (size_t)tgid * 8192u;
    float ssh = 0.0f;
    for (uint i = tid; i < 8192u; i += 256u) {
        float h = h_row[i];
        ssh += h * h;
    }
    sh[tid] = ssh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float ih = rsqrt(sh[0] / 8192.0f + 1e-6f);

    device float *out_row = dst_eh + (size_t)tgid * (4u * 4096u);
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        uint d = tid + k * 256u;
        float e_out = ev[k] * ie * w_enorm[d];
        for (uint c = 0; c < 4; ++c) {
            uint idx = c * 2048u + d;
            out_row[c * 4096u + d]         = e_out;
            out_row[c * 4096u + 2048u + d] = h_row[idx] * ih * w_hnorm[idx];
        }
    }
}

// ============================================================================
// v0.2.6 benchmark candidates (off by default; see research/qwen4/v026_ab/README.md)
// ============================================================================

// Q4H_PF_GDN_FAST=1: same arithmetic and summation order as gdn_norm_gate_inplace_kernel,
// with four heads x four tokens per threadgroup (16x fewer threadgroups, no barriers).
kernel void gdn_norm_gate_fast_kernel(
        device       float *gdn_out  [[buffer(0)]],
        device const float *qkvz_in  [[buffer(1)]],
        device const float *ssm_norm [[buffer(2)]],
        constant     uint  &T        [[buffer(3)]],
        uint2  tgid  [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint h   = tgid.x * 4u + (uint)sgitg;
    const uint t0  = tgid.y * 4u;
    if (h >= 32u || t0 >= T) return;

    const uint l = (uint)tiisg;
    const float w0 = ssm_norm[l +  0u];
    const float w1 = ssm_norm[l + 32u];
    const float w2 = ssm_norm[l + 64u];
    const float w3 = ssm_norm[l + 96u];
    const uint t_end = min(t0 + 4u, T);
    for (uint t = t0; t < t_end; ++t) {
        device       float *o_row = gdn_out + (size_t)t * 4096u + (size_t)h * 128u;
        device const float *z_row = qkvz_in + (size_t)t * 12288u + 8192u + (size_t)h * 128u;
        const float o0 = o_row[l +  0u];
        const float o1 = o_row[l + 32u];
        const float o2 = o_row[l + 64u];
        const float o3 = o_row[l + 96u];
        const float r0 = simd_sum(o0 * o0);
        const float r1 = simd_sum(o1 * o1);
        const float r2 = simd_sum(o2 * o2);
        const float r3 = simd_sum(o3 * o3);
        const float inv_rms = rsqrt((r0 + r1 + r2 + r3) * (1.0f / 128.0f) + 1e-6f);
        o_row[l +  0u] = (o0 * w0) * inv_rms / (1.0f + exp(-z_row[l +  0u]));
        o_row[l + 32u] = (o1 * w1) * inv_rms / (1.0f + exp(-z_row[l + 32u]));
        o_row[l + 64u] = (o2 * w2) * inv_rms / (1.0f + exp(-z_row[l + 64u]));
        o_row[l + 96u] = (o3 * w3) * inv_rms / (1.0f + exp(-z_row[l + 96u]));
    }
}

#ifdef Q4_HAS_TENSOR
// Q4H_PF_ROUTER_FAST=2: expert router with unrounded FP32 inputs, softmax and top-8 in one dispatch.
// Shared exact deterministic 32-lane SIMD softmax + top-8 selection over 16 tokens in shO[16][256].
// Matches `router_topk_kernel` tie-breaking (`simd_min` on expert index) and renormalization.
static inline void q4_pf_router_topk_pass16(
    threadgroup const float *shO,
    device int              *out_ids,
    device float            *out_wts,
    uint                     t0,
    uint                     base_r,
    uint                     T,
    uint                     sg,
    uint                     lane)
{
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const uint lr  = sg * 4u + u;
        const uint tok = t0 + base_r + lr;
        if (tok >= T) continue;

        threadgroup const float *lg = shO + lr * 256u;
        float vals[8];
        float lmax = -1e30f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float v = lg[j * 32u + lane];
            vals[j] = v;
            lmax = max(lmax, v);
        }
        const float mx = simd_max(lmax);

        float lsum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float p = exp(vals[j] - mx);
            vals[j] = p;
            lsum += p;
        }
        const float inv_s = 1.0f / simd_sum(lsum);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) vals[j] *= inv_s;

        int   best_i[8];
        float best_v[8];
        float top_sum = 0.0f;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            float lv = -1.0f;
            uint  li = 999u;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (vals[j] > lv) {
                    lv = vals[j];
                    li = j * 32u + lane;
                }
            }
            const float gv = simd_max(lv);
            const uint  gi = simd_min((lv == gv) ? li : 999u);
            if ((gi & 31u) == lane) {
                vals[gi >> 5] = -2.0f;
            }
            best_i[r] = (int)gi;
            best_v[r] = gv;
            top_sum += gv;
        }
        if (lane < 8u) {
            const float inv_top = 1.0f / max(top_sum, 1e-12f);
            out_ids[(size_t)tok * 8u + lane] = best_i[lane];
            out_wts[(size_t)tok * 8u + lane] = best_v[lane] * inv_top;
        }
    }
}

#define Q4_SCATTER_CT_PASS16(CT, COL_OFF, BASE_R, SHO) \
    do { \
        _Pragma("unroll") \
        for (uint _i = 0u; _i < (CT).get_capacity(); ++_i) { \
            if (!(CT).is_valid_element(_i)) continue; \
            auto _idx = (CT).get_multidimensional_index(_i); \
            const uint _r = (uint)_idx[1]; \
            if (_r >= (BASE_R) && _r < (BASE_R) + 16u) { \
                (SHO)[(_r - (BASE_R)) * 256u + (COL_OFF) + (uint)_idx[0]] = (CT)[_i]; \
            } \
        } \
    } while (0)

template <typename WT>
kernel void router_pf_nax_fused_exact_t(
    device float       *cur_f32  [[buffer(0)]],
    device WT          *w_router [[buffer(1)]],
    device int         *out_ids  [[buffer(2)]],
    device float       *out_wts  [[buffer(3)]],
    constant uint      &T        [[buffer(4)]],
    threadgroup char   *shmem    [[threadgroup(0)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]])
{
    const uint t0 = tgid.y * 32u;
    if (t0 >= T) return;
    const int cnt = (int)min(32u, T - t0);

    constexpr int BM = 32, BN = 64, BK = 128;
    using TX = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    using TW = tensor<device WT,    dextents<int32_t, 2>, tensor_inline>;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(BM, BN, BK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> op;

    auto c0 = op.get_destination_cooperative_tensor<TX, TW, float>();
    auto c1 = op.get_destination_cooperative_tensor<TX, TW, float>();
    auto c2 = op.get_destination_cooperative_tensor<TX, TW, float>();
    auto c3 = op.get_destination_cooperative_tensor<TX, TW, float>();
    #pragma unroll
    for (uint i = 0u; i < c0.get_capacity(); ++i) {
        if (c0.is_valid_element(i)) { c0[i] = 0.0f; c1[i] = 0.0f; c2[i] = 0.0f; c3[i] = 0.0f; }
    }

    for (int k = 0; k < 2048; k += BK) {
        TX tX(cur_f32 + (size_t)t0 * 2048u + k, dextents<int32_t, 2>(BK, cnt), array<int32_t, 2>{1, 2048});
        TW tW0(w_router + (size_t)  0u * 2048u + k, dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, 2048});
        TW tW1(w_router + (size_t) 64u * 2048u + k, dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, 2048});
        TW tW2(w_router + (size_t)128u * 2048u + k, dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, 2048});
        TW tW3(w_router + (size_t)192u * 2048u + k, dextents<int32_t, 2>(BK, BN), array<int32_t, 2>{1, 2048});
        op.run(tX, tW0, c0);
        op.run(tX, tW1, c1);
        op.run(tX, tW2, c2);
        op.run(tX, tW3, c3);
    }

    threadgroup float *shO = (threadgroup float *)shmem;
    const uint sg   = (uint)tid >> 5;
    const uint lane = (uint)tid & 31u;

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint base_r = pass * 16u;
        if (t0 + base_r >= T) break;
        Q4_SCATTER_CT_PASS16(c0,   0u, base_r, shO);
        Q4_SCATTER_CT_PASS16(c1,  64u, base_r, shO);
        Q4_SCATTER_CT_PASS16(c2, 128u, base_r, shO);
        Q4_SCATTER_CT_PASS16(c3, 192u, base_r, shO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q4_pf_router_topk_pass16(shO, out_ids, out_wts, t0, base_r, T, sg, lane);
        if (pass == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("router_pf_nax_fused_exact_f16")]]
kernel void router_pf_nax_fused_exact_t<half>(device float *, device half *, device int *, device float *, constant uint &, threadgroup char *, uint2, ushort);
template [[host_name("router_pf_nax_fused_exact_f32")]]
kernel void router_pf_nax_fused_exact_t<float>(device float *, device float *, device int *, device float *, constant uint &, threadgroup char *, uint2, ushort);
#undef Q4_SCATTER_CT_PASS16
#endif // Q4_HAS_TENSOR

// v0.2.6 Bit-Exact Prefill Kernels (exact4: Fused ShExp + Lossless mHC)
//
// Included kernels (bit-exact vs baseline INT8/FP32 prefill):
//   1. Q4H_PF_SHEXP_GATE_FAST=1|2:
//      - `shexp_gate_scale_tiled_f32` (mode >= 1, Metal 3 & 4):
//          16-token/TG tiled drop-in for `shexp_gate_scale_kernel` (loads w_gate once in registers
//          across 16 tokens, 8x fewer barriers, identical reduction order).
//      - `i8_quant_f32_shexp_gate` (mode >= 2, Q4_I8_DENSE):
//          Fuses `sh_gate_inp` dot + sigmoid into `cur_f32` per-128 INT8 quantization (eliminates
//          redundant cur_f32 read; bit-identical to `i8_quant_f32` + `shexp_gate_scale_kernel` gate).
//      - `shexp_swiglu_i8_quant_f32` (mode >= 2, Q4_I8_DENSE):
//          Fuses SwiGLU(sh_g, sh_u) + per-128 INT8 quant directly into `buf_i8_x` (eliminates
//          `buf_sh_act` FP32 R+W and `i8_quant_f32` launch).
//      - `i8_dense_db_rowscale_128_0` (mode >= 2, Q4_I8_DENSE):
//          Double-buffered NAX INT8 `sh_down` GEMM with fused per-token `row_scale` epilogue
//          (eliminates `shexp_gate_scale_kernel` and `sh_out` R+W).
//   2. Q4H_PF_MHC_FAST=1 (+ Q4H_MHC1_MASK, default 6 = bits 2|4):
//      - `hc_i8_down_fused_q` (mask bit 2, Q4_I8_DENSE):
//          Single-launch double-buffered mHC down projection (2x128 col tiles + inline 4-row
//          injection gates with exact int32 pair merge before FMA + fused SiLU with FP16 rounding +
//          per-128 INT8 quant into lq/ls; eliminates 5th padded NAX tile, `lo` buffer, and `i8_quant_f16`).
//      - `hc_i8_up_mix_fast` (mask bit 4, Q4_I8_DENSE):
//          Software-pipelined mHC up + mix reading FP16 `xn` (100% lossless vs `hc_i8_up_mix`,
//          overlaps all 4 weight bank loads with NAX MMA and drops the trailing barrier).
//
// Note: `Q4H_PF_ROUTER_FAST=2` (`router_pf_nax_fused_exact_f16/f32`) already resides in
// `q4_dense_kernels.metal` and is intentionally not duplicated here. Lossy BF16/xq mHC
// modes (mhc2/mhc3) are intentionally excluded.
//
// Split layout for build.sh:
//   - Section 1 (above the Q4_I8_DENSE guard): appended to `q4_dense_kernels.metal`
//   - Section 2 (from  the Q4_I8_DENSE guard): appended to `q4_i8_prefill.metal`

// ============================================================================
// Section 1: Standalone Dense Kernel (Metal 3 & 4, no Q4_I8_DENSE dependency)
// ============================================================================
#ifndef Q4_V026_EXACT4_PREFILL_DENSE_DEFINED
#define Q4_V026_EXACT4_PREFILL_DENSE_DEFINED

#include <metal_stdlib>
using namespace metal;

// ----------------------------------------------------------------------------
// Q4H_PF_SHEXP_GATE_FAST=1|2: 16-token/TG Tiled Shared-Expert Gate + Scale
// Drop-in replacement for `shexp_gate_scale_kernel`:
//   Grid:        (1, ceil(T / 16), 1)
//   Threadgroup: (256, 1, 1)  (8 simdgroups)
// Loads `w_gate` (8 KiB) ONCE into registers across 16 tokens, pipelines 8 tokens
// per reduction barrier (8x fewer barriers, 8-way memory-level parallelism).
// ----------------------------------------------------------------------------
kernel void shexp_gate_scale_tiled_f32(
    device const float *cur     [[buffer(0)]],
    device const float *w_gate  [[buffer(1)]],
    device       float *sh_out  [[buffer(2)]],
    constant     uint  &T       [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lid                   [[thread_index_in_threadgroup]])
{
    const uint t_tile = tgid.y * 16u;
    if (t_tile >= T) return;

    const uint sg   = lid >> 5;
    const uint lane = lid & 31u;

    device const float4 *w4 = (device const float4 *)w_gate;
    const float4 w0 = w4[lid];
    const float4 w1 = w4[lid + 256u];

    threadgroup float sh_sg[8][8];
    threadgroup float sh_g[8];

    #pragma unroll
    for (uint half_blk = 0u; half_blk < 2u; ++half_blk) {
        const uint base_t = t_tile + half_blk * 8u;
        if (base_t >= T) break;

        float p[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint t = base_t + k;
            if (t < T) {
                device const float4 *c4 = (device const float4 *)(cur + (size_t)t * 2048u);
                p[k] = dot(c4[lid], w0) + dot(c4[lid + 256u], w1);
            } else {
                p[k] = 0.0f;
            }
        }

        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float s = simd_sum(p[k]);
            if (lane == 0u) sh_sg[sg][k] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < 8u) {
            float tot = sh_sg[0][lid] + sh_sg[1][lid] + sh_sg[2][lid] + sh_sg[3][lid]
                      + sh_sg[4][lid] + sh_sg[5][lid] + sh_sg[6][lid] + sh_sg[7][lid];
            sh_g[lid] = 1.0f / (1.0f + exp(-tot));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint t = base_t + k;
            if (t < T) {
                const float g = sh_g[k];
                device float4 *o4 = (device float4 *)(sh_out + (size_t)t * 2048u);
                o4[lid]        *= g;
                o4[lid + 256u] *= g;
            }
        }
        if (half_blk == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#endif // Q4_V026_EXACT4_PREFILL_DENSE_DEFINED

// ============================================================================
// Section 2: INT8 Prefill Fused ShExp + Lossless Fast mHC Kernels (Q4_I8_DENSE)
//            Requires `q4_i8_prefill.metal` (`I8Acc`, `I8Args`).
// ============================================================================

// ============================================================================
// v0.2.6 Decode Optimization Kernels — Dense / Head / HC / EH / ShExp / Wide
//
// Designed to be appended/included at the end of q4_dense_kernels.metal
// (and expanded into q4_dense_kernels_src.h by build.sh).
// NO #pragma once. Zero duplicate symbols with q4_dense_kernels.metal.
// Compatible with Metal 3.2 & Metal 4.0 (Q4_HAS_TENSOR & Q4_MMA_HALF_B).
//
// Provenance: Extracted and audited from v0.2.6 H17C decode track vs 2cddd10.
// Excludes: lossy multiproj modes 2 & 4, Q4H_WIDE_SPREAD >= 2 (ws16,
// wide_ba_vrow, wide_r1), Q4H_HC_LOWTG, Q4H_SLC_WARM, Q4H_LANE_SUMS,
// and speculative MTP next-mode drift.
// ============================================================================

// ============================================================================
// 1. MTP eh_proj Q8_0 T=4 Deduplicated Half-K Kernel (Q4H_DEC_EH_FAST=1)
//    eh_in[c * 4096 + 0..2047] is identical (e_out) across all 4 HC streams.
//    Computes K = 0..2047 ONCE instead of 4x (-37.5% dot products & X loads).
//    100% bit-exact with q4_vrow_q8_0_4 (exact same q-loop and accumulation).
//    Grid: (N / 2, 1, 1) [= 1024], TG: (32, 1, 1)
// ============================================================================
kernel void eh_proj_q8_t4_kernel(
        device const uint8_t *wb [[buffer(0)]],
        device const float4  *X  [[buffer(1)]],
        device       float   *Y  [[buffer(2)]],
        constant DenseMMArgs &a  [[buffer(3)]],
        uint tg                  [[threadgroup_position_in_grid]],
        ushort lane              [[thread_index_in_simdgroup]]) {
    using B = DeqMmQ80::block_t;
    constexpr short NL = DeqMmQ80::NL;
    constexpr int NR = 2;
    const int K = (int)a.K, M = (int)a.N, r0 = (int)tg * NR;
    const int q_half = (K / 16) >> 1; // 128
    const int q_tot  = K / 16;        // 256
    device const uint8_t *w0 = wb + a.w_off + (size_t)r0 * a.row_bytes;

    float base[NR] = { 0.0f, 0.0f };
    for (int q = (int)lane; q < q_half; q += 32) {
        device const float4 *p = X + q * 4;
        float4x4 x0 = float4x4(p[0], p[1], p[2], p[3]);
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            half4x4 w;
            DeqMmQ80::deq((device const B *)(w0 + r * a.row_bytes) + q / NL, (short)(q % NL), w);
            base[r] += (dot(x0[0], float4(w[0])) + dot(x0[1], float4(w[1])))
                     + (dot(x0[2], float4(w[2])) + dot(x0[3], float4(w[3])));
        }
    }

    float acc[NR][4];
    #pragma unroll
    for (int r = 0; r < NR; ++r)
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc[r][t] = base[r];

    for (int q = q_half + (int)lane; q < q_tot; q += 32) {
        float4x4 x[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            device const float4 *p = X + t * (K / 4) + q * 4;
            x[t] = float4x4(p[0], p[1], p[2], p[3]);
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            half4x4 w;
            DeqMmQ80::deq((device const B *)(w0 + r * a.row_bytes) + q / NL, (short)(q % NL), w);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                acc[r][t] += (dot(x[t][0], float4(w[0])) + dot(x[t][1], float4(w[1])))
                           + (dot(x[t][2], float4(w[2])) + dot(x[t][3], float4(w[3])));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r)
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float v = simd_sum(acc[r][t]);
            if (lane == 0) Y[(size_t)t * M + r0 + r] = v;
        }
}

// ============================================================================
// 2. Hyper-Connection Decode & Head Kernels
//    - m4_hc_up_mix_q8_mma_f16_rt1 (Q4H_DEC_RTG_FAST=1): dual cur_f32 + cur_f16
//    - m4_hc_down_q8_t1_sg4 (Q4H_DEC_HC_HEAD_FAST=1): 65 TGs x 4 SGs
//    - hc_down_f16_vec_kernel (Q4H_DEC_HC_HEAD_FAST=1): float4/half4 loads
//    - hc_up_and_mix_f16_to_f32_vec_kernel (Q4H_DEC_HC_HEAD_FAST=1): 8 SGs/TG
//    All 4 kernels are 100% bit-exact with their v0.2.5 baselines.
// ============================================================================

// Bit-exact m4_hc_up_mix_q8_mma_rt1 + dual-write cur_f16 across 256 TGs
// (eliminates 64 KiB f32->f16 copy in 1-TG router_topk_group_gpu4!).
// Grid: (Q4_D / 8, 1, 1) [= 256], TG: (32, 4, 1)
kernel void m4_hc_up_mix_q8_mma_f16_rt1(
        device const float *xn      [[buffer(0)]],
        device const float *lo      [[buffer(1)]],
        device const char  *w_up_q8 [[buffer(2)]],
        device const float *w_up_sc [[buffer(3)]],
        device       float *cur_f32 [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        device       half  *cur_f16 [[buffer(6)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr short RT = 1;
    constexpr half q_bias = mma_f16_1024 + 128.0h;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int d0  = (int)tgpig.x * 8;
    const int i11 = (int)tgpig.y * 8;
    const int d_in = min(d0 + (int)fm, 2047);

    float2 b0_a[2], b1_a[2], b0_b[2], b1_b[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        int rt_in = min(i11 + (int)fn + e, (int)T - 1);
        device const float2 *yp = (device const float2 *)(lo + (size_t)rt_in * 256 + 8 * (fm >> 1) + 2 * (fm & 1));
        b0_a[e] = yp[sgitg * 16 + 0];
        b1_a[e] = yp[sgitg * 16 + 2];
        b0_b[e] = yp[(sgitg + 4) * 16 + 0];
        b1_b[e] = yp[(sgitg + 4) * 16 + 2];
    }

    threadgroup float red[4 * NSG * RT * 64];
    const short tid = sgitg * 32 + tiisg;
    const bool is_out = (tid < 64);
    const short out_l = is_out ? (tid >> 1) : 0;
    const short out_e = is_out ? (tid & 1) : 0;
    const int out_d = d0 + mma_lane_fm(out_l);
    const int out_t = i11 + mma_lane_fn(out_l) + out_e;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        device const ushort *x = (device const ushort *)(w_up_q8 + (size_t)(h * 2048 + d_in) * 256) + 2 * fn;
        simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);

        #pragma unroll
        for (short b = 0; b < 2; ++b) {
            device const ushort *qs = x + (sgitg + b * 4) * 16;
            ushort4 qc = ushort4(qs[0], qs[1], qs[2], qs[3]) ^ ushort4(0x8080u);
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                const ushort2 w  = (s < 2) ? qc.xy : qc.zw;
                const ushort2 qq = (s & 1) ? (w >> 8) : w;
                const half2 hf = mma_1024_plus(qq & 0x00FFu) - q_bias;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = hf.x;
                ma.thread_elements()[1] = hf.y;
                const float2 v0 = (b == 0) ? ((s >= 2) ? b1_a[0] : b0_a[0])
                                           : ((s >= 2) ? b1_b[0] : b0_b[0]);
                const float2 v1 = (b == 0) ? ((s >= 2) ? b1_a[1] : b0_a[1])
                                           : ((s >= 2) ? b1_b[1] : b0_b[1]);
                mma_b_t mb;
                mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
                simdgroup_multiply_accumulate(mp, ma, mb, mp);
            }
        }

        const int hbase = h * (NSG * 64);
        red[hbase + sgitg * 64 + 2 * tiisg + 0] = mp.thread_elements()[0];
        red[hbase + sgitg * 64 + 2 * tiisg + 1] = mp.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_out && out_d < 2048 && out_t < (int)T) {
        float mix = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int hbase = h * (NSG * 64);
            float sum = red[hbase + 0 * 64 + tid] + red[hbase + 1 * 64 + tid]
                      + red[hbase + 2 * 64 + tid] + red[hbase + 3 * 64 + tid];
            float g = sum * w_up_sc[h * 2048 + out_d];
            mix += xn[((size_t)out_t * 4 + h) * 2048 + out_d] / (1.0f + exp(-g));
        }
        const float out_v = mix * 0.25f;
        const size_t out_idx = (size_t)out_t * 2048 + out_d;
        cur_f32[out_idx] = out_v;
        cur_f16[out_idx] = half(out_v);
    }
}

// 4-SG/TG variant of m4_hc_down_q8_t1 (65 TGs x 128 thr = exact 260 rows,
// 4x fewer TGs & shared L1 xn; 100% bit-exact!).
// Grid: (65, 1, 1), TG: (32, 4, 1)
kernel void m4_hc_down_q8_t1_sg4(
        device const float *xn      [[buffer(0)]],
        device const char  *w_di_q8 [[buffer(1)]],
        device const float *w_di_sc [[buffer(2)]],
        device       float *lo_out  [[buffer(3)]],
        device       float *inj_out [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        uint2 tgid                  [[threadgroup_position_in_grid]],
        uint2 lid                   [[thread_position_in_threadgroup]]) {
    (void)T;
    const uint row = tgid.x * 4u + lid.y;
    if (row >= 260u) return;
    const uint lane = lid.x;
    device const char4  *W  = (device const char4 *)(w_di_q8 + (size_t)row * 8192);
    device const float4 *X4 = (device const float4 *)xn;

    float acc = 0.0f;
    for (uint k = lane; k < 2048u; k += 32u) acc += dot(float4(W[k]), X4[k]);
    float v = simd_sum(acc) * (w_di_sc[row] * 0.25f);
    if (lane == 0u) {
        if (row < 256u) lo_out[row] = v / (1.0f + exp(-v));
        else            inj_out[row - 256u] = v;
    }
}

// Vectorized bit-exact head hc_down_f16 (half4/float4 loads, left-to-right
// IEEE-754 accumulation identical to hc_down_f16_kernel).
// Grid: (256, T, 1), TG: (32, 1, 1)
kernel void hc_down_f16_vec_kernel(
        device const float *xn      [[buffer(0)]], // [T, 8192]
        device const half  *w_down  [[buffer(1)]], // [256, 8192]
        device float       *lo_out  [[buffer(2)]], // [T, 256]
        constant uint      &T       [[buffer(3)]],
        uint2 tgid                  [[threadgroup_position_in_grid]],
        uint  lane                  [[thread_index_in_simdgroup]]) {
    const uint row = tgid.x;
    const uint t   = tgid.y;
    if (row >= 256u || t >= T) return;
    device const float4 *x4 = (device const float4 *)(xn + (size_t)t * 8192u);
    device const half4  *w4 = (device const half4  *)(w_down + (size_t)row * 8192u);
    float acc = 0.0f;
    for (uint k4 = lane; k4 < 2048u; k4 += 32u) {
        const float4 xv = x4[k4];
        const half4  wv = w4[k4];
        acc += (((float(wv.x) * xv.x + float(wv.y) * xv.y) + float(wv.z) * xv.z) + float(wv.w) * xv.w);
    }
    acc = simd_sum(acc) * 0.25f;
    if (lane == 0) lo_out[(size_t)t * 256u + row] = acc / (1.0f + exp(-acc));
}

// Vectorized bit-exact head hc_up_and_mix_f16_to_f32: 256 TGs x 8 SGs
// (8x fewer TGs than 2048 1-SG TGs; identical arithmetic to hc_up_and_mix_f16_to_f32_kernel).
// Grid: (Q4_D / 8, T_out, 1) [= (256, T_out, 1)], TG: (32, 8, 1)
kernel void hc_up_and_mix_f16_to_f32_vec_kernel(
        device const float *xn       [[buffer(0)]],
        device const float *lo       [[buffer(1)]],
        device const half  *w_up     [[buffer(2)]],
        device       float *head_f32 [[buffer(3)]],
        constant     uint  &T        [[buffer(4)]],
        constant     uint  &t_off    [[buffer(5)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  sg                     [[simdgroup_index_in_threadgroup]],
        uint  lane                   [[thread_index_in_simdgroup]]) {
    const uint d = tgid.x * 8u + sg;
    const uint t_out = tgid.y;
    const uint t = t_off + t_out;
    if (d >= 2048u || t >= T) return;
    device const float2 *l2 = (device const float2 *)(lo + (size_t)t * 256u);
    float mixed = 0.0f;
    for (uint h = 0; h < 4u; ++h) {
        const uint row = h * 2048u + d;
        device const half2 *w2 = (device const half2 *)(w_up + (size_t)row * 256u);
        float g = 0.0f;
        for (uint k2 = lane; k2 < 128u; k2 += 32u) {
            const half2  wv = w2[k2];
            const float2 lv = l2[k2];
            g += float(wv.x) * lv.x + float(wv.y) * lv.y;
        }
        g = simd_sum(g);
        if (lane == 0) mixed += xn[(t * 4u + h) * 2048u + d] / (1.0f + exp(-g));
    }
    if (lane == 0) head_f32[(size_t)t_out * 2048u + d] = float(half(mixed * 0.25f));
}

// ============================================================================
// 3. Two-Stage Output Head (head1b) Fast Decode Kernels
//    - h1_rotate_fast (Q4H_DEC_H1_FAST=1): 3-barrier register+shuffle FWHT
//      NOTE: FWHT butterfly order is 100% bit-exact with h1_rotate; tot_s uses
//      stride-8 simd_sum + 8-SG tree vs baseline's 256-entry halving tree
//      (possible 1-ULP diff on shortlist quantization scale inv; stage-2 exact
//      Q5_K scoring is unaffected).
//    - h1_scan_1_tg256 (Q4H_DEC_H1_SCAN256=1): 256-TG x 2-SG, 100% bit-exact
//    - h1_exact_t1_256 + mtp_step_prep_gpu_h1_256_kernel (Q4H_DEC_H1_FAST=1):
//      256-TG x 4-SG x 1-cand/SG + direct 256-entry tree reduction eliminating
//      h1_best_draft + 1 barrier; strict `rv > sh[tid]` preserves exact
//      shortlist-index tie-breaking (100% bit-exact with h1_exact+h1_best_draft).
//    - h1_best_fast (Q4H_DEC_H1_FAST=1): 64-thread parallel tree, 100% bit-exact
// ============================================================================

// 3-barrier register+shuffle FWHT replacement for 29-barrier h1_rotate.
// Grid: (T, 1, 1), TG: (256, 1, 1)
kernel void h1_rotate_fast(device const float *x [[buffer(0)]], device const uchar *sgn [[buffer(1)]], device uint *planes [[buffer(2)]],
                           device float2 *meta [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float v[2048];
    threadgroup float acc_s[8];
    threadgroup uint  acc_q[8];
    const uint sg   = i >> 5;
    const uint lane = i & 31u;

    // 1. Load 8 contiguous floats & sign-flip
    const uchar sb = sgn[i];
    device const float *xp = x + (size_t)t * 2048u + i * 8u;
    float r[8];
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        float a = xp[k];
        r[k] = ((sb >> k) & 1u) ? -a : a;
    }

    // 2. Stages h=1, 2, 4 in registers (exact IEEE-754 butterfly order)
    { float a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4], a5 = r[5], a6 = r[6], a7 = r[7];
      r[0]=a0+a1; r[1]=a0-a1; r[2]=a2+a3; r[3]=a2-a3; r[4]=a4+a5; r[5]=a4-a5; r[6]=a6+a7; r[7]=a6-a7; }
    { float a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4], a5 = r[5], a6 = r[6], a7 = r[7];
      r[0]=a0+a2; r[2]=a0-a2; r[1]=a1+a3; r[3]=a1-a3; r[4]=a4+a6; r[6]=a4-a6; r[5]=a5+a7; r[7]=a5-a7; }
    { float a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3], a4 = r[4], a5 = r[5], a6 = r[6], a7 = r[7];
      r[0]=a0+a4; r[4]=a0-a4; r[1]=a1+a5; r[5]=a1-a5; r[2]=a2+a6; r[6]=a2-a6; r[3]=a3+a7; r[7]=a3-a7; }

    // 3. Stages h=8, 16, 32, 64, 128 via simd_shuffle_xor (0 barriers!)
    #pragma unroll
    for (uint mask = 1u; mask < 32u; mask <<= 1) {
        const bool hi = (lane & mask) != 0u;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {
            float peer = simd_shuffle_xor(r[k], ushort(mask));
            r[k] = hi ? (peer - r[k]) : (r[k] + peer);
        }
    }

    // Store to TG memory -> Barrier #1
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) v[i * 8u + k] = r[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Stages h=256, 512, 1024 across the 8 simdgroups (thread (sg,lane) owns element k=sg across s=0..7)
    float w[8];
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) w[s] = v[s * 256u + lane * 8u + sg];
    { float a0 = w[0], a1 = w[1], a2 = w[2], a3 = w[3], a4 = w[4], a5 = w[5], a6 = w[6], a7 = w[7];
      w[0]=a0+a1; w[1]=a0-a1; w[2]=a2+a3; w[3]=a2-a3; w[4]=a4+a5; w[5]=a4-a5; w[6]=a6+a7; w[7]=a6-a7; }
    { float a0 = w[0], a1 = w[1], a2 = w[2], a3 = w[3], a4 = w[4], a5 = w[5], a6 = w[6], a7 = w[7];
      w[0]=a0+a2; w[2]=a0-a2; w[1]=a1+a3; w[3]=a1-a3; w[4]=a4+a6; w[6]=a4-a6; w[5]=a5+a7; w[7]=a5-a7; }
    { float a0 = w[0], a1 = w[1], a2 = w[2], a3 = w[3], a4 = w[4], a5 = w[5], a6 = w[6], a7 = w[7];
      w[0]=a0+a4; w[4]=a0-a4; w[1]=a1+a5; w[5]=a1-a5; w[2]=a2+a6; w[6]=a2-a6; w[3]=a3+a7; w[7]=a3-a7; }

    float ssum = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {
        v[s * 256u + lane * 8u + sg] = w[s];
        ssum += w[s] * w[s];
    }
    float sg_ss = simd_sum(ssum);
    if (lane == 0u) acc_s[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2 (publishes both v[] and acc_s[])

    const float tot_s = ((acc_s[0] + acc_s[1]) + (acc_s[2] + acc_s[3]))
                      + ((acc_s[4] + acc_s[5]) + (acc_s[6] + acc_s[7]));
    const float inv = 8.0f / (2.9f * sqrt(tot_s / 2048.0f) + 1e-20f);

    // 5. Quantize & pack 8 values into 4 bitplanes
    uchar p[4] = {0, 0, 0, 0};
    uint sq = 0u;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint q = uint(clamp(floor(v[i * 8u + k] * inv), -8.0f, 7.0f) + 8.0f);
        sq += q;
        #pragma unroll
        for (uint b = 0; b < 4u; ++b) p[b] |= uchar(((q >> b) & 1u) << k);
    }
    #pragma unroll
    for (uint b = 0; b < 4u; ++b) ((device uchar *)(planes + (t * 4u + b) * 64u))[i] = p[b];

    uint sg_q = simd_sum(sq);
    if (lane == 0u) acc_q[sg] = sg_q;
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3
    if (i == 0u) {
        uint tot_q = acc_q[0] + acc_q[1] + acc_q[2] + acc_q[3] + acc_q[4] + acc_q[5] + acc_q[6] + acc_q[7];
        meta[t] = float2(float(tot_q), 0.0f);
    }
}

// 256-TG x 2-SG variant of h1_scan_1 (512 SGs total, 6.4 TGs/core on 40c; 100% bit-exact!).
// Grid: (256, 1, 1), TG: (64, 1, 1)
kernel void h1_scan_1_tg256(device const uint2 *bits [[buffer(0)]], device const half2 *rs [[buffer(1)]], device const uint *planes [[buffer(2)]],
    device const float2 *meta [[buffer(3)]], device uint *cand [[buffer(4)]], constant H1Args &a [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    h1_scan<1>(bits, rs, planes, meta, cand, a.rows, tg * 2u + sg, lane);
}

// 40-core-friendly T=1 exact head shortlist evaluator: 256 TGs x 4 SGs x 1 cand/SG = 1,024 exact candidates.
// Writes pv[0..255], pi[0..255] directly consumed by mtp_step_prep_gpu_h1_256_kernel
// (eliminates h1_best_draft dispatch + 1 barrier!).
// Grid: (256, 1, 1), TG: (128, 1, 1)
kernel void h1_exact_t1_256(
        device const uchar  *w0   [[buffer(0)]],
        device const uint   *ids  [[buffer(1)]],
        device const uint   *cand [[buffer(2)]],
        device const float  *x    [[buffer(3)]],
        device       float2 *pv   [[buffer(4)]],
        device       uint   *pi   [[buffer(5)]],
        constant     H1Args &a    [[buffer(6)]],
        uint tg                   [[threadgroup_position_in_grid]],
        uint sg                   [[simdgroup_index_in_threadgroup]],
        uint lane                 [[thread_index_in_simdgroup]]) {
    device const uchar *w = w0 + (((size_t)a.w_off_hi << 32) | a.w_off_lo);
    device const float4 *x4 = (device const float4 *)(x + lane * 64u);
    half4 xl[8], xh[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { xl[k] = half4(x4[k]); xh[k] = half4(x4[8 + k]); }
    const uint blk = lane >> 2, j = lane & 3u;
    const uint id = ids[cand[tg * 4u + sg]];
    device const uchar *p = w + (size_t)id * 1408u + blk * 176u;
    const half2 d = *(device const half2 *)p;
    device const uchar *sc = p + 4;
    const uint k0 = 2u * j, k1 = k0 + 1u;
    const uchar s0 = k0 < 4u ? sc[k0] & 63 : (sc[4 + k0] & 15) | ((sc[k0 - 4] >> 2) & 48);
    const uchar m0 = k0 < 4u ? sc[4 + k0] & 63 : (sc[4 + k0] >> 4) | ((sc[k0] >> 2) & 48);
    const uchar s1 = k1 < 4u ? sc[k1] & 63 : (sc[4 + k1] & 15) | ((sc[k1 - 4] >> 2) & 48);
    const uchar m1 = k1 < 4u ? sc[4 + k1] & 63 : (sc[4 + k1] >> 4) | ((sc[k1] >> 2) & 48);
    device const uchar4 *qh = (device const uchar4 *)(p + 16), *qs = (device const uchar4 *)(p + 48 + j * 32);
    const uchar b0 = uchar(1u << (2u * j)), bb1 = uchar(2u << (2u * j));
    float d0 = 0.0f, d1 = 0.0f;
    half  t0 = 0.0h, t1 = 0.0h;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uchar4 q = qs[k], h = qh[k];
        d0 += float(dot(half4(q & 15) + select(half4(0), half4(16), (h & b0) != 0), xl[k]));
        d1 += float(dot(half4(q >> 4) + select(half4(0), half4(16), (h & bb1) != 0), xh[k]));
        t0 += dot(xl[k], half4(1));
        t1 += dot(xh[k], half4(1));
    }
    const float v = simd_sum(float(d.x) * (float(s0) * d0 + float(s1) * d1) - float(d.y) * (float(m0) * float(t0) + float(m1) * float(t1)));
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (!lane) { sv[sg] = v; si[sg] = id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float b1 = sv[0], b2 = -1e30f;
        uint  bi = si[0];
        for (int k = 1; k < 4; ++k) {
            if (sv[k] > b1) { b2 = b1; b1 = sv[k]; bi = si[k]; }
            else if (sv[k] > b2 && si[k] != bi) b2 = sv[k];
        }
        pv[tg] = float2(b1, b2);
        pi[tg] = bi;
    }
}

kernel void h1_exact_t1_256_q6k(
        device const uchar  *w0   [[buffer(0)]],
        device const uint   *ids  [[buffer(1)]],
        device const uint   *cand [[buffer(2)]],
        device const float  *x    [[buffer(3)]],
        device       float2 *pv   [[buffer(4)]],
        device       uint   *pi   [[buffer(5)]],
        constant     H1Args &a    [[buffer(6)]],
        uint tg                   [[threadgroup_position_in_grid]],
        uint sg                   [[simdgroup_index_in_threadgroup]],
        uint lane                 [[thread_index_in_simdgroup]]) {
    device const uchar *w = w0 + (((size_t)a.w_off_hi << 32) | a.w_off_lo);
    device const float4 *x4 = (device const float4 *)(x + lane * 64u);
    half4 xl[8], xh[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { xl[k] = half4(x4[k]); xh[k] = half4(x4[8 + k]); }
    const uint blk = lane >> 2, j = lane & 3u;
    const uint id = ids[cand[tg * 4u + sg]];
    const float v = h1_dot_q6k_lane(w, id, blk, j, xl, xh);
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (!lane) { sv[sg] = v; si[sg] = id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float b1 = sv[0], b2 = -1e30f;
        uint  bi = si[0];
        for (int k = 1; k < 4; ++k) {
            if (sv[k] > b1) { b2 = b1; b1 = sv[k]; bi = si[k]; }
            else if (sv[k] > b2 && si[k] != bi) b2 = sv[k];
        }
        pv[tg] = float2(b1, b2);
        pi[tg] = bi;
    }
}

// Standalone companion to h1_exact_t1_256 (leaves baseline mtp_step_prep_gpu_kernel untouched!).
// Same 11-buffer signature & 4-uint MtpStepPrepArgs as mtp_step_prep_gpu_kernel.
// Uses strict `rv > sh[tid]` in the 256-entry halving tree so exact float ties preserve
// smaller shortlist-block index — 100% mathematically identical to h1_exact + h1_best_draft!
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void mtp_step_prep_gpu_h1_256_kernel(
        device const int32_t  *am_idx     [[buffer(0)]], // h1_pi [256]
        device const float    *logits     [[buffer(1)]], // unused (kept for ABI parity)
        device const float    *maxima     [[buffer(2)]], // h1_pv [256] as float2
        device const uint16_t *tok_embd   [[buffer(3)]],
        device const float    *res_hc     [[buffer(4)]],
        device const float    *w_enorm    [[buffer(5)]],
        device const float    *w_hnorm    [[buffer(6)]],
        device       float    *eh_in      [[buffer(7)]],
        device       int32_t  *out_toks   [[buffer(8)]],
        device       float    *out_margs  [[buffer(9)]],
        constant MtpStepPrepArgs &a       [[buffer(10)]],
        uint tid                          [[thread_index_in_threadgroup]]) {
    (void)logits;
    threadgroup float   sh[256];
    threadgroup float   sh2[256];
    threadgroup int32_t shi[256];

    device const float2 *pv = (device const float2 *)maxima;
    sh[tid]  = pv[tid].x;
    sh2[tid] = pv[tid].y;
    shi[tid] = am_idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float   rv  = sh[tid + s];
            const float   rv2 = sh2[tid + s];
            const int32_t ri  = shi[tid + s];
            if (rv > sh[tid]) {
                sh2[tid] = max(sh[tid], rv2);
                sh[tid]  = rv;
                shi[tid] = ri;
            } else {
                sh2[tid] = max(sh2[tid], rv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint winner = (uint)shi[0];
    if (tid == 0u) {
        out_toks[a.step]  = (int32_t)winner;
        out_margs[a.step] = (winner < a.vocab_rows) ? (sh[0] - sh2[0]) : 0.0f;
    }

    const uint real_vocab = a.total_vocab & 0x3FFFFFFFu;
    if (a.do_eh == 0u || winner >= real_vocab) return;

    // RMSNorm BF16 token embedding [2048] (bit-exact with mtp_step_prep_gpu_kernel)
    device const uint16_t *eb = tok_embd + (size_t)winner * 2048u;
    float ev[8];
    float sse = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = tid + k * 256u;
        const float v = as_type<float>(uint(eb[d]) << 16);
        ev[k] = v;
        sse += v * v;
    }
    sh[tid] = sse;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float ie = rsqrt(sh[0] / 2048.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // RMSNorm res_hc [8192] (bit-exact with mtp_step_prep_gpu_kernel)
    float ssh = 0.0f;
    for (uint i = tid; i < 8192u; i += 256u) {
        const float h = res_hc[i];
        ssh += h * h;
    }
    sh[tid] = ssh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float ih = rsqrt(sh[0] / 8192.0f + 1e-6f);

    // Write [4, 4096] eh_in: [e_norm(2048) | h_norm_c(2048)]
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = tid + k * 256u;
        const float e_out = ev[k] * ie * w_enorm[d];
        for (uint c = 0u; c < 4u; ++c) {
            const uint idx = c * 2048u + d;
            eh_in[c * 4096u + d]         = e_out;
            eh_in[c * 4096u + 2048u + d] = res_hc[idx] * ih * w_hnorm[idx];
        }
    }
}

// Parallel 64-thread tree reduction replacing serial 1-thread h1_best for verify T=2..8 (100% bit-exact!).
// Grid: (T, 1, 1), TG: (64, 1, 1)
kernel void h1_best_fast(device const float2 *pv [[buffer(0)]], device const uint *pi [[buffer(1)]],
                         device int *out [[buffer(2)]], device float2 *val [[buffer(3)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 sv[64];
    threadgroup uint   si[64];
    sv[tid] = pv[t * 64u + tid];
    si[tid] = pi[t * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (tid < s) {
            float2 a = sv[tid], b = sv[tid + s];
            uint  ia = si[tid], ib = si[tid + s];
            if (b.x > a.x) {
                sv[tid] = float2(b.x, max(a.x, b.y));
                si[tid] = ib;
            } else {
                sv[tid] = float2(a.x, max(a.y, b.x));
                si[tid] = ia;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { out[t] = int(si[0]); val[t] = sv[0]; }
}

// ============================================================================
// 4. Opt-In Fused QSA Q+KV 32-Lane Prep (Q4H_QSA_QK_LANES=2, DEFAULT OFF!)
//    WARNING — NOT 0-ULP BIT-EXACT WITH BASELINE qsa_prep_q_kernel/qsa_prep_kv_kernel:
//    qsa_norm_rope_32lane computes `simd_sum(dot(x0, x0) + dot(x1, x1))` across
//    strided float4 pairs [0..127] + [128..255], whereas baseline reduces eight
//    contiguous 32-element SIMD groups (`sh_sg[0] + ... + sh_sg[7]`). This
//    changes FP32 summation order for inv_rms (up to 1-2 ULP). Must stay
//    strictly opt-in (default 0 on ALL chips, including s->is_nax_max).
//    Grid: (18, T, 1), TG: (32, 1, 1) — FP16 KV decode (T < 16) only.
// ============================================================================
__attribute__((always_inline)) static inline void qsa_norm_rope_32lane(
        float4 x0, float4 x1,
        float4 w0, float4 w1,
        float cs, float sn,
        uint lane,
        thread float4 &nv0, thread float4 &nv1,
        thread float  &rx0, thread float  &rx1) {
    const float ss = dot(x0, x0) + dot(x1, x1);
    const float inv_rms = rsqrt(simd_sum(ss) * (1.0f / 256.0f) + 1e-6f);
    nv0 = (x0 * inv_rms) * w0;
    nv1 = (x1 * inv_rms) * w1;
    const uint el = lane & 3u;
    const float4 p0 = simd_shuffle(nv0, ushort(lane >> 2));
    const float4 p1 = simd_shuffle(nv0, ushort(8u + (lane >> 2)));
    const float a0 = p0[el];
    const float a1 = p1[el];
    rx0 = a0 * cs - a1 * sn;
    rx1 = a1 * cs + a0 * sn;
}

kernel void qsa_prep_qkv_lanes_kernel(
        device const float *q_full  [[buffer(0)]],
        device const float *qn_w    [[buffer(1)]],
        device       half  *q_out   [[buffer(2)]],
        device       float *g_out   [[buffer(3)]],
        device const float *k_in    [[buffer(4)]],
        device const float *v_in    [[buffer(5)]],
        device const float *kn_w    [[buffer(6)]],
        device       half  *k_cache [[buffer(7)]],
        device       half  *v_cache [[buffer(8)]],
        constant     QsaFullArgs &a [[buffer(9)]],
        device const uint4 *pos3    [[buffer(10)]],
        uint2  tgid [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tgid.y;
    if (tgid.x >= 18u || t >= a.T) return;
    const uint pos = a.pos_start + t;

    const float inv_f = pow(10000000.0f, -float(2u * (uint)lane) / 64.0f);
    const float ang   = qsa_mrope_pos(pos, (uint)lane, pos3) * inv_f;
    const float cs = cos(ang), sn = sin(ang);

    if (tgid.x < 16u) {
        const uint h = tgid.x;
        device const float4 *q4 = (device const float4 *)(q_full + ((size_t)t * 16u + h) * 512u);
        device const float4 *w4 = (device const float4 *)qn_w;
        device       float4 *g4 = (device float4 *)(g_out + ((size_t)t * 16u + h) * 256u);
        const float4 x0 = q4[lane];
        const float4 x1 = q4[32u + lane];
        const float4 w0 = w4[lane];
        const float4 w1 = w4[32u + lane];
        g4[lane]       = q4[64u + lane];
        g4[32u + lane] = q4[96u + lane];

        float4 nv0, nv1;
        float rx0, rx1;
        qsa_norm_rope_32lane(x0, x1, w0, w1, cs, sn, (uint)lane, nv0, nv1, rx0, rx1);

        device half  *dst  = q_out + ((size_t)t * 16u + h) * 256u;
        device half4 *dst4 = (device half4 *)dst;
        dst4[32u + lane] = half4(nv1);
        if (lane >= 16u) dst4[lane] = half4(nv0);
        dst[lane]       = half(rx0);
        dst[32u + lane] = half(rx1);
    } else {
        if (pos >= a.max_ctx) return;
        const uint h = tgid.x - 16u;
        const size_t in_base  = ((size_t)t * 2u + h) * 256u;
        const size_t dst_base = ((size_t)pos * 2u + h) * 256u;
        device const float4 *k4 = (device const float4 *)(k_in + in_base);
        device const float4 *v4 = (device const float4 *)(v_in + in_base);
        device const float4 *w4 = (device const float4 *)kn_w;
        device       half4 *vc4 = (device half4 *)(v_cache + dst_base);
        const float4 x0 = k4[lane];
        const float4 x1 = k4[32u + lane];
        const float4 w0 = w4[lane];
        const float4 w1 = w4[32u + lane];
        vc4[lane]       = half4(v4[lane]);
        vc4[32u + lane] = half4(v4[32u + lane]);

        float4 nv0, nv1;
        float rx0, rx1;
        qsa_norm_rope_32lane(x0, x1, w0, w1, cs, sn, (uint)lane, nv0, nv1, rx0, rx1);

        device half  *dst  = k_cache + dst_base;
        device half4 *dst4 = (device half4 *)dst;
        dst4[32u + lane] = half4(nv1);
        if (lane >= 16u) dst4[lane] = half4(nv0);
        dst[lane]       = half(rx0);
        dst[32u + lane] = half(rx1);
    }
}

// ============================================================================
// 5. Fused ShExp Gate + Up + SwiGLU (Q4H_DEC_SHEXP_FOLD=1, Mode 1 ONLY)
//    Reads cur_f32 ONCE, writes buf_sh_act directly, eliminates buf_sh_g/u
//    round-trip and shexp_swiglu launch, and allows sh_down to overlap with
//    Wave 2 router_topk! (Lossy modes 2 & 4 are excluded.)
//    - T = 5..8 (MMA): 0-ULP bit-exact with separate MMA + shexp_swiglu when
//      FC_NSG matches baseline (on M5 Max m6_dense_layout: nsg=4 for q4_K,
//      nsg=8 for q5_K/q8_0/iq4_xs/f16/q6_K/bf16).
//    - T = 1..4 (vrow): scalar DeqMm* + shared-butterfly exp_mp_lane_sum
//      (greedy-verified on M5 Max; note FP reduction order differs from
//      dense_mv_*_t1 at T=1, q4_vrow simd_sum at T=2..3, and MMA at T=4).
// ============================================================================

template <int M, int STRIDE>
struct ExpMpLaneHalve {
    __attribute__((always_inline)) static inline float run(const thread float *v, uint lane) {
        const bool upper = (lane & uint(STRIDE)) != 0u;
        float next[M / 2];
        #pragma unroll
        for (int i = 0; i < M / 2; ++i) {
            const float va = v[2 * i];
            const float vb = v[2 * i + 1];
            const float keep = select(va, vb, upper);
            const float send = select(vb, va, upper);
            next[i] = keep + simd_shuffle_xor(send, ushort(STRIDE));
        }
        return ExpMpLaneHalve<M / 2, 2 * STRIDE>::run(next, lane);
    }
};

template <int STRIDE>
struct ExpMpLaneHalve<1, STRIDE> {
    __attribute__((always_inline)) static inline float run(const thread float *v, uint) {
        float x = v[0];
        #pragma unroll
        for (int s = STRIDE; s < 32; s *= 2) {
            x += simd_shuffle_xor(x, ushort(s));
        }
        return x;
    }
};

template <int N>
__attribute__((always_inline)) static inline float exp_mp_lane_sum(const thread float *v, uint lane) {
    static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32,
                  "exp_mp_lane_sum: N must be a power of two <= 32");
    return ExpMpLaneHalve<N, 1>::run(v, lane);
}

struct ExpMpPairArgs {
    uint64_t wq_off;     // unused in mode 1 (0)
    uint64_t wk_off;     // gate weight byte offset in w_gate
    uint64_t wv_off;     // up   weight byte offset in w_up
    uint32_t K;
    uint32_t N_q;        // unused in mode 1 (0)
    uint32_t N_k;        // rows of gate
    uint32_t N_v;        // rows of up
    uint32_t stride_k;   // output row stride of Y_act (N_k)
    uint32_t stride_v;   // N_v
    uint32_t tiles_q;    // unused in mode 1 (0)
    uint32_t T;
    uint32_t nsg;
    uint32_t row_bytes;
    float    alpha;
    uint32_t _pad;
};

template <short NT>
static inline void exp_mp_run_mma_q5_K(
        device const block_q5_K * const x[NT],
        device const float *X,
        uint32_t T,
        ushort tiisg,
        ushort sgitg,
        thread float (&acc)[NT][2]) {
    const short NSG = FC_NSG;
    constexpr float hi_scale = 1.0f / 16.0f;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);

    device const float2 *y[1][2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        int r = min((int)fn + e, (int)T - 1);
        y[0][e] = (device const float2 *)(X + (size_t)r * FC_K + 8 * (fm >> 1) + 2 * (fm & 1));
    }

    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }
    const int np = FC_K >> 6;

    mma_q5_K_a an[NT];
    float2 xn[1][2][2][2];
    const int ip0 = min((int)sgitg, np - 1);
    load_mma_q5_K_a<NT>(x, ip0, fn, an);
    load_mma_k64_b<1>(y, ip0, xn);

    for (int ip = (int)sgitg; ip < np; ip += NSG) {
        const short p = (short)(ip & 3);
        mma_q5_K_a ac[NT];
        float2 xs[2][2][2];
        #pragma unroll
        for (short t = 0; t < NT; ++t) ac[t] = an[t];
        #pragma unroll
        for (short e = 0; e < 2; ++e)
            for (short h = 0; h < 2; ++h) {
                xs[e][h][0] = xn[0][e][h][0];
                xs[e][h][1] = xn[0][e][h][1];
            }

        const int ipn = min(ip + NSG, np - 1);
        load_mma_q5_K_a<NT>(x, ipn, fn, an);
        load_mma_k64_b<1>(y, ipn, xn);

        float c[2][2];
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            #pragma unroll
            for (short h = 0; h < 2; ++h) {
                float u = xs[e][h][0].x + xs[e][h][0].y + xs[e][h][1].x + xs[e][h][1].y;
                u += simd_shuffle_xor(u, 2);
                u += simd_shuffle_xor(u, 4);
                u += simd_shuffle_xor(u, 16);
                c[e][h] = u;
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = mma_k4_scale_min(ac[t].sc, 2 * p + 0);
            const float2 sm1 = mma_k4_scale_min(ac[t].sc, 2 * p + 1);

            half2 fa[2][2][2];
            mma_q5_K_frags(ac[t].q.x, ac[t].h.x >> (2 * p), fa[0][0], fa[1][0]);
            mma_q5_K_frags(ac[t].q.y, ac[t].h.y >> (2 * p), fa[0][1], fa[1][1]);

            #pragma unroll
            for (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
                #pragma unroll
                for (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = fa[hh][s >> 1][s & 1].x;
                    ma.thread_elements()[1] = fa[hh][s >> 1][s & 1].y;
                    mma_b_t mb;
                    mb.thread_elements()[0] = mma_b_elem((s & 1) == 0 ? xs[0][hh][s >> 1].x : xs[0][hh][s >> 1].y);
                    mb.thread_elements()[1] = mma_b_elem((s & 1) == 0 ? xs[1][hh][s >> 1].x : xs[1][hh][s >> 1].y);
                    simdgroup_multiply_accumulate(mp, ma, mb, mp);
                }
                const float2 smh = (hh == 0) ? sm0 : sm1;
                const float  dsc = dm.x * smh.x * ((hh == 0) ? 1.0f : hi_scale);
                const float  dmn = dm.y * smh.y;
                acc[t][0] = fma(dsc, mp.thread_elements()[0], fma(-dmn, c[0][hh], acc[t][0]));
                acc[t][1] = fma(dsc, mp.thread_elements()[1], fma(-dmn, c[1][hh], acc[t][1]));
            }
        }
    }
}

template <short NT>
static inline void exp_mp_run_mma_q4_K(
        device const block_q4_K * const x[NT],
        device const float *X,
        uint32_t T,
        ushort tiisg,
        ushort sgitg,
        thread float (&acc)[NT][2]) {
    const short NSG = FC_NSG;
    constexpr float hi_scale = 1.0f / 16.0f;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);

    device const float2 *y[1][2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        int r = min((int)fn + e, (int)T - 1);
        y[0][e] = (device const float2 *)(X + (size_t)r * FC_K + 8 * (fm >> 1) + 2 * (fm & 1));
    }

    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }
    const int np = FC_K >> 6;

    mma_q4_K_a an[NT];
    float2 xn[1][2][2][2];
    const int ip0 = min((int)sgitg, np - 1);
    load_mma_q4_K_a<NT>(x, ip0, fn, an);
    load_mma_k64_b<1>(y, ip0, xn);

    for (int ip = (int)sgitg; ip < np; ip += NSG) {
        const short p = (short)(ip & 3);
        mma_q4_K_a ac[NT];
        float2 xs[2][2][2];
        #pragma unroll
        for (short t = 0; t < NT; ++t) ac[t] = an[t];
        #pragma unroll
        for (short e = 0; e < 2; ++e)
            for (short h = 0; h < 2; ++h) {
                xs[e][h][0] = xn[0][e][h][0];
                xs[e][h][1] = xn[0][e][h][1];
            }

        const int ipn = min(ip + NSG, np - 1);
        load_mma_q4_K_a<NT>(x, ipn, fn, an);
        load_mma_k64_b<1>(y, ipn, xn);

        float c[2][2];
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            #pragma unroll
            for (short h = 0; h < 2; ++h) {
                float u = xs[e][h][0].x + xs[e][h][0].y + xs[e][h][1].x + xs[e][h][1].y;
                u += simd_shuffle_xor(u, 2);
                u += simd_shuffle_xor(u, 4);
                u += simd_shuffle_xor(u, 16);
                c[e][h] = u;
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = mma_k4_scale_min(ac[t].sc, 2 * p + 0);
            const float2 sm1 = mma_k4_scale_min(ac[t].sc, 2 * p + 1);

            half2 fa[2][2][2];
            mma_q4_K_frags(ac[t].q.x, fa[0][0], fa[1][0]);
            mma_q4_K_frags(ac[t].q.y, fa[0][1], fa[1][1]);

            #pragma unroll
            for (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
                #pragma unroll
                for (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = fa[hh][s >> 1][s & 1].x;
                    ma.thread_elements()[1] = fa[hh][s >> 1][s & 1].y;
                    mma_b_t mb;
                    mb.thread_elements()[0] = mma_b_elem((s & 1) == 0 ? xs[0][hh][s >> 1].x : xs[0][hh][s >> 1].y);
                    mb.thread_elements()[1] = mma_b_elem((s & 1) == 0 ? xs[1][hh][s >> 1].x : xs[1][hh][s >> 1].y);
                    simdgroup_multiply_accumulate(mp, ma, mb, mp);
                }
                const float2 smh = (hh == 0) ? sm0 : sm1;
                const float  dsc = dm.x * smh.x * ((hh == 0) ? 1.0f : hi_scale);
                const float  dmn = dm.y * smh.y;
                acc[t][0] = fma(dsc, mp.thread_elements()[0], fma(-dmn, c[0][hh], acc[t][0]));
                acc[t][1] = fma(dsc, mp.thread_elements()[1], fma(-dmn, c[1][hh], acc[t][1]));
            }
        }
    }
}

template <short NT>
static inline void exp_mp_run_mma_iq4_xs(
        device const block_iq4_xs * const x[NT],
        device const float *X,
        uint32_t T,
        ushort tiisg,
        ushort sgitg,
        thread float (&acc)[NT][2]) {
    const short NSG = FC_NSG;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int nb32 = FC_K >> 5;

    device const float2 *y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        int r = min((int)fn + e, (int)T - 1);
        y[e] = (device const float2 *)(X + (size_t)r * FC_K + 2 * fm);
    }

    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    ushort2 q[NT];
    float   dl[NT];
    float2  b0[2], b1[2];

    const int ib0 = min((int)sgitg, nb32 - 1);
    load_mma_iq4_xs_a<NT>(x, ib0, fn, q, dl);
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        b0[e] = y[e][ib0 * 16 + 0];
        b1[e] = y[e][ib0 * 16 + 8];
    }

    for (int ib = (int)sgitg; ib < nb32; ib += NSG) {
        ushort2 qc[NT];
        float   dc[NT];
        float2  b0c[2], b1c[2];
        #pragma unroll
        for (short t = 0; t < NT; ++t) { qc[t] = q[t]; dc[t] = dl[t]; }
        #pragma unroll
        for (short e = 0; e < 2; ++e) { b0c[e] = b0[e]; b1c[e] = b1[e]; }

        const int ibn = min(ib + NSG, nb32 - 1);
        load_mma_iq4_xs_a<NT>(x, ibn, fn, q, dl);
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0[e] = y[e][ibn * 16 + 0];
            b1[e] = y[e][ibn * 16 + 8];
        }

        simdgroup_float8x8 mp[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) mp[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            const float2 v0 = (s & 1) ? b1c[0] : b0c[0];
            const float2 v1 = (s & 1) ? b1c[1] : b0c[1];
            mma_b_t mb;
            mb.thread_elements()[0] = mma_b_elem((s >= 2) ? v0.y : v0.x);
            mb.thread_elements()[1] = mma_b_elem((s >= 2) ? v1.y : v1.x);
            const ushort sh = ushort(s * 4);
            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                const ushort2 qq = (qc[t] >> sh) & 0x000Fu;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = kvalues_iq4nl_h[qq.x];
                ma.thread_elements()[1] = kvalues_iq4nl_h[qq.y];
                simdgroup_multiply_accumulate(mp[t], ma, mb, mp[t]);
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            acc[t][0] = fma(dc[t], mp[t].thread_elements()[0], acc[t][0]);
            acc[t][1] = fma(dc[t], mp[t].thread_elements()[1], acc[t][1]);
        }
    }
}

template <short NT>
static inline void exp_mp_run_mma_q8_0(
        device const ushort * const x[NT],
        device const float *X,
        uint32_t T,
        ushort tiisg,
        ushort sgitg,
        thread float (&acc)[NT][2]) {
    const short NSG = FC_NSG;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int nb = FC_K >> 5;
    const short a_off = 1 + 2 * fn;
    constexpr short us_blk = 17;
    constexpr half q_bias = mma_f16_1024 + 128.0h;

    device const float2 *y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        int r = min((int)fn + e, (int)T - 1);
        y[e] = (device const float2 *)(X + (size_t)r * FC_K + 8 * (fm >> 1) + 2 * (fm & 1));
    }

    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    ushort4 q[NT];
    float   d[NT];
    float2  b0[2], b1[2];

    const int ib0 = min((int)sgitg, nb - 1);
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        device const ushort *qs = x[t] + ib0 * us_blk;
        q[t] = ushort4(qs[0], qs[1], qs[2], qs[3]);
        d[t] = float(as_type<half>(*(qs - a_off)));
    }
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        b0[e] = y[e][ib0 * 16 + 0];
        b1[e] = y[e][ib0 * 16 + 2];
    }

    for (int ib = (int)sgitg; ib < nb; ib += NSG) {
        ushort4 qc[NT];
        float   dc[NT];
        float2  b0c[2], b1c[2];
        #pragma unroll
        for (short t = 0; t < NT; ++t) { qc[t] = q[t] ^ ushort4(0x8080u); dc[t] = d[t]; }
        #pragma unroll
        for (short e = 0; e < 2; ++e) { b0c[e] = b0[e]; b1c[e] = b1[e]; }

        const int ibn = min(ib + NSG, nb - 1);
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const ushort *qs = x[t] + ibn * us_blk;
            q[t] = ushort4(qs[0], qs[1], qs[2], qs[3]);
            d[t] = float(as_type<half>(*(qs - a_off)));
        }
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0[e] = y[e][ibn * 16 + 0];
            b1[e] = y[e][ibn * 16 + 2];
        }

        simdgroup_float8x8 mp[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) mp[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            const float2 v0 = (s >= 2) ? b1c[0] : b0c[0];
            const float2 v1 = (s >= 2) ? b1c[1] : b0c[1];
            mma_b_t mb;
            mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
            mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                const ushort2 w  = (s < 2) ? qc[t].xy : qc[t].zw;
                const ushort2 qq = (s & 1) ? (w >> 8) : w;
                const half2 h = mma_1024_plus(qq & 0x00FFu) - q_bias;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;
                simdgroup_multiply_accumulate(mp[t], ma, mb, mp[t]);
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            acc[t][0] = fma(dc[t], mp[t].thread_elements()[0], acc[t][0]);
            acc[t][1] = fma(dc[t], mp[t].thread_elements()[1], acc[t][1]);
        }
    }
}

template <short NT>
static inline void exp_mp_run_mma_f16(
        device const half2 * const x[NT],
        device const float *X,
        uint32_t T,
        ushort tiisg,
        ushort sgitg,
        thread float (&acc)[NT][2]) {
    const short NSG = FC_NSG;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);
    const int nb = FC_K >> 5;

    device const float2 *y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        int r = min((int)fn + e, (int)T - 1);
        y[e] = (device const float2 *)(X + (size_t)r * FC_K + 8 * (fm >> 1) + 2 * (fm & 1));
    }

    simdgroup_float8x8 mc[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) mc[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const int ib0 = min((int)sgitg, nb - 1);
    float2 b0[2], b1[2];
    half2  h0[NT], h1[NT], h2[NT], h3[NT];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        b0[e] = y[e][ib0 * 16 + 0];
        b1[e] = y[e][ib0 * 16 + 2];
    }
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        device const half2 *hp = x[t] + ib0 * 16;
        h0[t] = hp[0]; h1[t] = hp[1]; h2[t] = hp[2]; h3[t] = hp[3];
    }

    for (int ib = (int)sgitg; ib < nb; ib += NSG) {
        float2 b0c[2], b1c[2];
        half2  h0c[NT], h1c[NT], h2c[NT], h3c[NT];
        #pragma unroll
        for (short e = 0; e < 2; ++e) { b0c[e] = b0[e]; b1c[e] = b1[e]; }
        #pragma unroll
        for (short t = 0; t < NT; ++t) { h0c[t] = h0[t]; h1c[t] = h1[t]; h2c[t] = h2[t]; h3c[t] = h3[t]; }

        const int ibn = min(ib + NSG, nb - 1);
        #pragma unroll
        for (short e = 0; e < 2; ++e) {
            b0[e] = y[e][ibn * 16 + 0];
            b1[e] = y[e][ibn * 16 + 2];
        }
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const half2 *hp = x[t] + ibn * 16;
            h0[t] = hp[0]; h1[t] = hp[1]; h2[t] = hp[2]; h3[t] = hp[3];
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            half2 fr[4] = {
                half2(h0c[t].x, h1c[t].x),
                half2(h0c[t].y, h1c[t].y),
                half2(h2c[t].x, h3c[t].x),
                half2(h2c[t].y, h3c[t].y)
            };
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = fr[s].x;
                ma.thread_elements()[1] = fr[s].y;
                const float2 v0 = (s >= 2) ? b1c[0] : b0c[0];
                const float2 v1 = (s >= 2) ? b1c[1] : b0c[1];
                mma_b_t mb;
                mb.thread_elements()[0] = mma_b_elem((s & 1) ? v0.y : v0.x);
                mb.thread_elements()[1] = mma_b_elem((s & 1) ? v1.y : v1.x);
                simdgroup_multiply_accumulate(mc[t], ma, mb, mc[t]);
            }
        }
    }

    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        acc[t][0] = mc[t].thread_elements()[0];
        acc[t][1] = mc[t].thread_elements()[1];
    }
}

template <short NT, typename DEQ>
static inline void exp_mp_run_mma_gen(
        device const typename DEQ::block_t * const x[NT],
        device const float *X,
        uint32_t T,
        ushort tiisg,
        ushort sgitg,
        thread float (&acc)[NT][2]) {
    constexpr short NL = DEQ::NL;
    const short NSG = FC_NSG;
    const short fm = mma_lane_fm(tiisg);
    const short fn = mma_lane_fn(tiisg);

    device const float4 *y[2];
    #pragma unroll
    for (short e = 0; e < 2; ++e) {
        int r = min((int)fn + e, (int)T - 1);
        y[e] = (device const float4 *)(X + (size_t)r * FC_K) + 4 * (fm >> 1) + 2 * (fm & 1);
    }

    simdgroup_float8x8 mc[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) mc[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const int nch = FC_K >> 6;
    for (int g = (int)sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[8];
        const float4 a0 = y[0][16 * g + 0];
        const float4 a1 = y[0][16 * g + 1];
        const float4 b0 = y[1][16 * g + 0];
        const float4 b1 = y[1][16 * g + 1];
        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            mb[s    ].thread_elements()[0] = a0[s];
            mb[s    ].thread_elements()[1] = b0[s];
            mb[s + 4].thread_elements()[0] = a1[s];
            mb[s + 4].thread_elements()[1] = b1[s];
        }
        const int ci = 4 * g + (fn >> 1);
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            float4x4 w;
            DEQ::deq(x[t] + ci / NL, (short)(ci % NL), w);
            #pragma unroll
            for (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s >> 2      ][s & 3];
                ma.thread_elements()[1] = w[(s >> 2) + 2][s & 3];
                simdgroup_multiply_accumulate(mc[t], ma, mb[s], mc[t]);
            }
        }
    }

    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        acc[t][0] = mc[t].thread_elements()[0];
        acc[t][1] = mc[t].thread_elements()[1];
    }
}

static inline void exp_mp_swiglu_store(
        thread float (&acc)[2][2],
        constant ExpMpPairArgs &a,
        device float *Y_act,
        threadgroup float *red,
        int i01,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_NSG;
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 0] = acc[0][0];
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 1] = acc[0][1];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 0] = acc[1][0];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 1] = acc[1][1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg * 32 + tiisg; idx < 64; idx += NSG * 32) {
        float sum_g = 0.0f;
        float sum_u = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum_g += red[sg * 128 + idx];
            sum_u += red[sg * 128 + 64 + idx];
        }
        const short l  = idx >> 1;
        const short e  = idx & 1;
        const int   r0 = i01 + mma_lane_fm(l);
        const int   r1 = mma_lane_fn(l) + e;
        if (r0 < (int)a.N_k && r1 < (int)a.T) {
            const float g = sum_g * a.alpha;
            const float u = sum_u * a.alpha;
            Y_act[(size_t)r1 * a.stride_k + r0] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

#define DEF_EXP_MP_SWIGLU_MMA_BLK(TAG, BLK_T, SHIFT_BLK, RUN_FN) \
kernel void exp_mp_shexp_gu_swiglu_mma_##TAG##_rt1( \
        device const uint8_t       *w_gate [[buffer(0)]], \
        device const uint8_t       *w_up   [[buffer(1)]], \
        device const float         *X      [[buffer(2)]], \
        device       float         *Y_act  [[buffer(3)]], \
        constant     ExpMpPairArgs &a      [[buffer(4)]], \
        threadgroup  float         *shmem  [[threadgroup(0)]], \
        uint2  tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], \
        ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    const short fm = mma_lane_fm(tiisg); \
    const int i01  = (int)tgpig.x * 8; \
    const int nb   = FC_K >> SHIFT_BLK; \
    const int rg   = min(i01 + (int)fm, (int)a.N_k - 1); \
    const int ru   = min(i01 + (int)fm, (int)a.N_v - 1); \
    device const BLK_T *x[2]; \
    x[0] = (device const BLK_T *)(w_gate + a.wk_off) + (size_t)rg * nb; \
    x[1] = (device const BLK_T *)(w_up   + a.wv_off) + (size_t)ru * nb; \
    float acc[2][2]; \
    RUN_FN<2>(x, X, a.T, tiisg, sgitg, acc); \
    exp_mp_swiglu_store(acc, a, Y_act, shmem, i01, tiisg, sgitg); \
}

DEF_EXP_MP_SWIGLU_MMA_BLK(q5_K,   block_q5_K,   8, exp_mp_run_mma_q5_K)
DEF_EXP_MP_SWIGLU_MMA_BLK(q4_K,   block_q4_K,   8, exp_mp_run_mma_q4_K)
DEF_EXP_MP_SWIGLU_MMA_BLK(iq4_xs, block_iq4_xs, 8, exp_mp_run_mma_iq4_xs)

kernel void exp_mp_shexp_gu_swiglu_mma_q8_0_rt1(
        device const uint8_t       *w_gate [[buffer(0)]],
        device const uint8_t       *w_up   [[buffer(1)]],
        device const float         *X      [[buffer(2)]],
        device       float         *Y_act  [[buffer(3)]],
        constant     ExpMpPairArgs &a      [[buffer(4)]],
        threadgroup  float         *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short fm    = mma_lane_fm(tiisg);
    const short fn    = mma_lane_fn(tiisg);
    const short a_off = 1 + 2 * fn;
    const int   i01   = (int)tgpig.x * 8;
    const int   rg    = min(i01 + (int)fm, (int)a.N_k - 1);
    const int   ru    = min(i01 + (int)fm, (int)a.N_v - 1);
    device const ushort *x[2];
    x[0] = (device const ushort *)(w_gate + a.wk_off + (size_t)rg * a.row_bytes) + a_off;
    x[1] = (device const ushort *)(w_up   + a.wv_off + (size_t)ru * a.row_bytes) + a_off;
    float acc[2][2];
    exp_mp_run_mma_q8_0<2>(x, X, a.T, tiisg, sgitg, acc);
    exp_mp_swiglu_store(acc, a, Y_act, shmem, i01, tiisg, sgitg);
}

kernel void exp_mp_shexp_gu_swiglu_mma_f16_rt1(
        device const uint8_t       *w_gate [[buffer(0)]],
        device const uint8_t       *w_up   [[buffer(1)]],
        device const float         *X      [[buffer(2)]],
        device       float         *Y_act  [[buffer(3)]],
        constant     ExpMpPairArgs &a      [[buffer(4)]],
        threadgroup  float         *shmem  [[threadgroup(0)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short fm  = mma_lane_fm(tiisg);
    const short fn  = mma_lane_fn(tiisg);
    const int   i01 = (int)tgpig.x * 8;
    const int   rg  = min(i01 + (int)fm, (int)a.N_k - 1);
    const int   ru  = min(i01 + (int)fm, (int)a.N_v - 1);
    device const half *Wg = (device const half *)(w_gate + a.wk_off);
    device const half *Wu = (device const half *)(w_up   + a.wv_off);
    device const half2 *x[2];
    x[0] = (device const half2 *)(Wg + (size_t)rg * FC_K + 4 * fn);
    x[1] = (device const half2 *)(Wu + (size_t)ru * FC_K + 4 * fn);
    float acc[2][2];
    exp_mp_run_mma_f16<2>(x, X, a.T, tiisg, sgitg, acc);
    exp_mp_swiglu_store(acc, a, Y_act, shmem, i01, tiisg, sgitg);
}

#define DEF_EXP_MP_SWIGLU_MMA_GEN(TAG, DEQ) \
kernel void exp_mp_shexp_gu_swiglu_mma_##TAG##_rt1( \
        device const uint8_t       *w_gate [[buffer(0)]], \
        device const uint8_t       *w_up   [[buffer(1)]], \
        device const float         *X      [[buffer(2)]], \
        device       float         *Y_act  [[buffer(3)]], \
        constant     ExpMpPairArgs &a      [[buffer(4)]], \
        threadgroup  float         *shmem  [[threadgroup(0)]], \
        uint2  tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], \
        ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    using block_q = typename DEQ::block_t; \
    const short fm  = mma_lane_fm(tiisg); \
    const int   i01 = (int)tgpig.x * 8; \
    const int   rg  = min(i01 + (int)fm, (int)a.N_k - 1); \
    const int   ru  = min(i01 + (int)fm, (int)a.N_v - 1); \
    device const block_q *x[2]; \
    x[0] = (device const block_q *)(w_gate + a.wk_off + (size_t)rg * a.row_bytes); \
    x[1] = (device const block_q *)(w_up   + a.wv_off + (size_t)ru * a.row_bytes); \
    float acc[2][2]; \
    exp_mp_run_mma_gen<2, DEQ>(x, X, a.T, tiisg, sgitg, acc); \
    exp_mp_swiglu_store(acc, a, Y_act, shmem, i01, tiisg, sgitg); \
}

DEF_EXP_MP_SWIGLU_MMA_GEN(q6_K, DeqQ6K)
DEF_EXP_MP_SWIGLU_MMA_GEN(bf16, DeqBf16)

// Zero-TGP, zero-barrier 1-SG/row VRow fused ShExp Gate+Up+SwiGLU for T = 1..4.
// Grid: (N, 1, 1) [= 512], TG: (32, 1, 1)
template <typename DEQ, int T>
kernel void exp_mp_shexp_gu_swiglu_vrow_t(
        device const uint8_t       *wb0 [[buffer(0)]],
        device const uint8_t       *wb1 [[buffer(1)]],
        device const float4        *X   [[buffer(2)]],
        device       float         *Y0  [[buffer(3)]],
        device       float         *Y1  [[buffer(4)]], // unused (kept for ABI parity)
        constant     ExpMpPairArgs &a   [[buffer(5)]],
        uint   tg   [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    (void)Y1;
    using B = typename DEQ::block_t;
    constexpr short NL    = DEQ::NL;
    constexpr int   N_PAD = (T == 1) ? 2 : ((T == 2) ? 4 : 8);
    constexpr int   HALF  = N_PAD / 2;
    const int r = (int)tg;
    if (r >= (int)a.N_k) return;

    device const B *w0 = (device const B *)(wb0 + a.wk_off + (size_t)r * a.row_bytes);
    device const B *w1 = (device const B *)(wb1 + a.wv_off + (size_t)min(r, (int)a.N_v - 1) * a.row_bytes);

    float ag[T], au[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    const int nq = (int)(a.K >> 4);
    const int k4 = (int)(a.K >> 2);
    for (int q = (int)lane; q < nq; q += 32) {
        half4x4 wg, wu;
        DEQ::deq(w0 + q / NL, (short)(q % NL), wg);
        DEQ::deq(w1 + q / NL, (short)(q % NL), wu);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            device const float4 *p = X + (size_t)t * k4 + q * 4;
            const float4 x0 = p[0], x1 = p[1], x2 = p[2], x3 = p[3];
            ag[t] += (dot(x0, float4(wg[0])) + dot(x1, float4(wg[1])))
                   + (dot(x2, float4(wg[2])) + dot(x3, float4(wg[3])));
            au[t] += (dot(x0, float4(wu[0])) + dot(x1, float4(wu[1])))
                   + (dot(x2, float4(wu[2])) + dot(x3, float4(wu[3])));
        }
    }

    float v[N_PAD];
    #pragma unroll
    for (int i = 0; i < N_PAD; ++i) v[i] = 0.0f;
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        v[t]        = ag[t];
        v[HALF + t] = au[t];
    }
    const float s_val = exp_mp_lane_sum<N_PAD>(v, (uint)lane);
    const float u_val = simd_shuffle_down(s_val, ushort(HALF));
    if ((int)lane < T) {
        const float g = s_val * a.alpha;
        const float u = u_val * a.alpha;
        Y0[(size_t)lane * a.stride_k + r] = (g / (1.0f + exp(-g))) * u;
    }
}

#define INST_EXP_MP_SHEXP_GU_VROW(TAG, DEQ) \
template [[host_name("exp_mp_shexp_gu_swiglu_vrow_" #TAG "_t1")]] kernel void exp_mp_shexp_gu_swiglu_vrow_t<DEQ, 1>(device const uint8_t *, device const uint8_t *, device const float4 *, device float *, device float *, constant ExpMpPairArgs &, uint, ushort); \
template [[host_name("exp_mp_shexp_gu_swiglu_vrow_" #TAG "_t2")]] kernel void exp_mp_shexp_gu_swiglu_vrow_t<DEQ, 2>(device const uint8_t *, device const uint8_t *, device const float4 *, device float *, device float *, constant ExpMpPairArgs &, uint, ushort); \
template [[host_name("exp_mp_shexp_gu_swiglu_vrow_" #TAG "_t3")]] kernel void exp_mp_shexp_gu_swiglu_vrow_t<DEQ, 3>(device const uint8_t *, device const uint8_t *, device const float4 *, device float *, device float *, constant ExpMpPairArgs &, uint, ushort); \
template [[host_name("exp_mp_shexp_gu_swiglu_vrow_" #TAG "_t4")]] kernel void exp_mp_shexp_gu_swiglu_vrow_t<DEQ, 4>(device const uint8_t *, device const uint8_t *, device const float4 *, device float *, device float *, constant ExpMpPairArgs &, uint, ushort);

INST_EXP_MP_SHEXP_GU_VROW(q5_K,   DeqMmQ5K)
INST_EXP_MP_SHEXP_GU_VROW(q4_K,   DeqMmQ4K)
INST_EXP_MP_SHEXP_GU_VROW(iq4_xs, DeqMmIq4Xs)
INST_EXP_MP_SHEXP_GU_VROW(q8_0,   DeqMmQ80)
INST_EXP_MP_SHEXP_GU_VROW(q6_K,   DeqMmQ6K)
INST_EXP_MP_SHEXP_GU_VROW(f16,    DeqMmF16)
INST_EXP_MP_SHEXP_GU_VROW(bf16,   DeqMmBf16)

// ============================================================================
// 6. Fixed Bit-Exact Wide-GPU Spread Kernels (Q4H_WIDE_SPREAD=1 ONLY)
//    Includes ONLY the 6 verified bit-exact kernels:
//      1. exp_wide_shexp_gate_scale_kernel (fixed S=8 tiles; ws16 excluded)
//      2. exp_wide_gdn_norm_gate_kernel
//      3. exp_wide_qsa_split_reduce_kernel
//      4. exp_wide_shexp_swiglu_kernel
//      5. exp_wide_comb_single_norm4_f32
//      6. exp_wide_comb_moe8_sh_norm4_f32
//    Excludes ws>=2, ws16, exp_wide_ba_vrow_*, wide_r1, and wide_comb_single.
// ============================================================================

// 6a. Wide-spread ShExp gate scale (100% bit-exact with shexp_gate_scale_kernel).
//     Grid: (8, T, 1), TG: (32, 1, 1) — 0 B TGP, 0 barriers, exact 8-SG order.
kernel void exp_wide_shexp_gate_scale_kernel(
        device const float *cur    [[buffer(0)]],
        device const float *w_gate [[buffer(1)]],
        device       float *sh_out [[buffer(2)]],
        constant     uint  &T      [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint2 tpg  [[threadgroups_per_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint tile = tgid.x;
    const uint t    = tgid.y;
    if (t >= T) return;

    device const float4 *c4 = (device const float4 *)(cur + (size_t)t * 2048);
    device const float4 *w4 = (device const float4 *)w_gate;
    float sh_sg[8];
    #pragma unroll
    for (uint sg = 0u; sg < 8u; ++sg) {
        const uint idx = sg * 32u + (uint)lane;
        sh_sg[sg] = simd_sum(dot(c4[idx], w4[idx]) + dot(c4[idx + 256u], w4[idx + 256u]));
    }
    const float tot = sh_sg[0] + sh_sg[1] + sh_sg[2] + sh_sg[3] + sh_sg[4] + sh_sg[5] + sh_sg[6] + sh_sg[7];
    const float g   = 1.0f / (1.0f + exp(-tot));

    const uint n_tiles = tpg.x;
    const uint per_tg  = (512u + n_tiles - 1u) / n_tiles;
    const uint begin   = tile * per_tg;
    const uint end     = min(begin + per_tg, 512u);
    device float4 *o4  = (device float4 *)(sh_out + (size_t)t * 2048);
    for (uint i = begin + lane; i < end; i += 32u) {
        o4[i] *= g;
    }
}

// 6b. Wide-spread GDN norm+gate inplace (100% bit-exact with gdn_norm_gate_inplace_kernel;
//     0/262144 bit diffs verified on M5 Max).
//     Grid: (32, T, 1), TG: (32, 1, 1) — 0 B TGP, 0 barriers, exact 4-quarter simd_sum.
kernel void exp_wide_gdn_norm_gate_kernel(
        device       float *gdn_out  [[buffer(0)]],
        device const float *qkvz_in  [[buffer(1)]],
        device const float *ssm_norm [[buffer(2)]],
        constant     uint  &T        [[buffer(3)]],
        uint2  tgid [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= 32u || t >= T) return;

    device       float *o_row = gdn_out + (size_t)t * 4096u + (size_t)h * 128u;
    device const float *z_row = qkvz_in + (size_t)t * 12288u + 8192u + (size_t)h * 128u;
    const uint l = (uint)lane;

    const float w0 = ssm_norm[l +  0u];
    const float w1 = ssm_norm[l + 32u];
    const float w2 = ssm_norm[l + 64u];
    const float w3 = ssm_norm[l + 96u];
    const float o0 = o_row[l +  0u];
    const float o1 = o_row[l + 32u];
    const float o2 = o_row[l + 64u];
    const float o3 = o_row[l + 96u];
    const float r0 = simd_sum(o0 * o0);
    const float r1 = simd_sum(o1 * o1);
    const float r2 = simd_sum(o2 * o2);
    const float r3 = simd_sum(o3 * o3);
    const float inv = rsqrt((r0 + r1 + r2 + r3) * (1.0f / 128.0f) + 1e-6f);

    o_row[l +  0u] = (o0 * w0) * inv / (1.0f + exp(-z_row[l +  0u]));
    o_row[l + 32u] = (o1 * w1) * inv / (1.0f + exp(-z_row[l + 32u]));
    o_row[l + 64u] = (o2 * w2) * inv / (1.0f + exp(-z_row[l + 64u]));
    o_row[l + 96u] = (o3 * w3) * inv / (1.0f + exp(-z_row[l + 96u]));
}

// 6c. Wide-spread QSA split-K reduce (2x TGs vs qsa_gate_split_reduce; 100% bit-exact!).
//     Grid: (32, T, 1), TG: (32, 1, 1) — each 1-SG TG reduces 32 float4s (half a head).
kernel void exp_wide_qsa_split_reduce_kernel(
        device const float4 *partial [[buffer(0)]],
        device const float2 *ml      [[buffer(1)]],
        device const float4 *gate    [[buffer(2)]],
        device       float4 *out     [[buffer(3)]],
        constant     uint   &splits  [[buffer(4)]],
        uint2  group [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_threadgroup]]) {
    const uint head = group.y * 16u + (group.x >> 1);
    const uint d4   = (group.x & 1u) * 32u + (uint)lane;
    const uint base = head * splits;
    float m = -1e30f;
    for (uint i = 0u; i < splits; ++i) m = max(m, ml[base + i].x);
    float  l   = 0.0f;
    float4 acc = 0.0f;
    for (uint i = 0u; i < splits; ++i) {
        const float2 stats = ml[base + i];
        const float  scale = exp(stats.x - m);
        l   += scale * stats.y;
        acc += scale * partial[(base + i) * 64u + d4];
    }
    const uint dst = head * 64u + d4;
    out[dst] = (acc / l) / (1.0f + exp(-gate[dst]));
}

// 6d. Wide-spread ShExp SwiGLU (1-SG TGs -> 16*T TGs = 64..128 TGs @ T=4..8; 100% bit-exact!).
//     Grid: ((N + 31) / 32, 1, 1), TG: (32, 1, 1)
kernel void exp_wide_shexp_swiglu_kernel(
        device const float *gate_in [[buffer(0)]],
        device const float *up_in   [[buffer(1)]],
        device       float *act_out [[buffer(2)]],
        constant     uint  &N       [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= N) return;
    const float g = gate_in[gid];
    act_out[gid] = (g / (1.0f + exp(-g))) * up_in[gid];
}

// 6e. 2-barrier bit-exact mHC combine_single + RMSNorm (replaces 8-barrier norm4).
//     Exact IEEE-754 parenthesization of baseline's s=128..1 halving tree.
//     Grid: (4, T, 1), TG: (256, 1, 1)
kernel void exp_wide_comb_single_norm4_f32(
        device       float *res_hc   [[buffer(0)]],
        device const float *attn_out [[buffer(1)]],
        device const float *inj      [[buffer(2)]],
        device const float *weight   [[buffer(3)]],
        device       float *xn       [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    const uint c = tgid.x;
    const uint t = tgid.y;
    const float gate = 2.0f / (1.0f + exp(-inj[t * 4u + c]));
    device       float *res = res_hc   + (size_t)t * 8192u + c * 2048u;
    device       float *out = xn       + (size_t)t * 8192u + c * 2048u;
    device const float *wt  = weight   + c * 2048u;
    device const float *ao  = attn_out + (size_t)t * 2048u;

    float row[8];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = tid + k * 256u;
        volatile float delta = ao[d] * gate;
        const float a = res[d] + delta;
        res[d] = a;
        row[k] = a;
        sum   += a * a;
    }
    threadgroup float partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        volatile float p0 = partial[tid +  0u] + partial[tid + 128u];
        volatile float p1 = partial[tid + 64u] + partial[tid + 192u];
        volatile float p2 = partial[tid + 32u] + partial[tid + 160u];
        volatile float p3 = partial[tid + 96u] + partial[tid + 224u];
        volatile float q0 = p0 + p1;
        volatile float q1 = p2 + p3;
        float v = q0 + q1;
        v += simd_shuffle_down(v, 16);
        v += simd_shuffle_down(v, 8);
        v += simd_shuffle_down(v, 4);
        v += simd_shuffle_down(v, 2);
        v += simd_shuffle_down(v, 1);
        if (tid == 0u) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = tid + k * 256u;
        out[d] = (row[k] * inv) * wt[d];
    }
}

// 6f. 2-barrier bit-exact mHC combine_moe8_sh + RMSNorm (replaces 8-barrier norm4).
//     Exact IEEE-754 parenthesization of baseline's s=128..1 halving tree.
//     Grid: (4, T, 1), TG: (256, 1, 1)
kernel void exp_wide_comb_moe8_sh_norm4_f32(
        device       float *res_hc   [[buffer(0)]],
        device const float *down_tmp [[buffer(1)]],
        device const float *sh_out   [[buffer(2)]],
        device const float *inj      [[buffer(3)]],
        device const float *weight   [[buffer(4)]],
        device       float *xn       [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    const uint c = tgid.x;
    const uint t = tgid.y;
    const float gate = 2.0f / (1.0f + exp(-inj[t * 4u + c]));
    device       float *res = res_hc   + (size_t)t * 8192u + c * 2048u;
    device       float *out = xn       + (size_t)t * 8192u + c * 2048u;
    device const float *wt  = weight   + c * 2048u;
    device const float *dt  = down_tmp + (size_t)t * 8u * 2048u;
    device const float *sh  = sh_out   + (size_t)t * 2048u;

    float row[8];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = tid + k * 256u;
        const float mo = ((dt[0 * 2048u + d] + dt[1 * 2048u + d]) + (dt[2 * 2048u + d] + dt[3 * 2048u + d]))
                       + ((dt[4 * 2048u + d] + dt[5 * 2048u + d]) + (dt[6 * 2048u + d] + dt[7 * 2048u + d]));
        const float v = mo + sh[d];
        volatile float delta = v * gate;
        const float a = res[d] + delta;
        res[d] = a;
        row[k] = a;
        sum   += a * a;
    }
    threadgroup float partial[256];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        volatile float p0 = partial[tid +  0u] + partial[tid + 128u];
        volatile float p1 = partial[tid + 64u] + partial[tid + 192u];
        volatile float p2 = partial[tid + 32u] + partial[tid + 160u];
        volatile float p3 = partial[tid + 96u] + partial[tid + 224u];
        volatile float q0 = p0 + p1;
        volatile float q1 = p2 + p3;
        float v = q0 + q1;
        v += simd_shuffle_down(v, 16);
        v += simd_shuffle_down(v, 8);
        v += simd_shuffle_down(v, 4);
        v += simd_shuffle_down(v, 2);
        v += simd_shuffle_down(v, 1);
        if (tid == 0u) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(partial[0] / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = tid + k * 256u;
        out[d] = (row[k] * inv) * wt[d];
    }
}

)Q4DENSE";
