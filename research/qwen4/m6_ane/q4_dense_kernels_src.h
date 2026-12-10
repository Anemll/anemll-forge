// Auto-generated from q4_dense_kernels.metal (V8 RT=4 32-tok MMA + Zero-Thrash Prefill)
#pragma once
static const char *kQ4DenseMetalSource = R"METAL(
// Standalone Self-Contained Metal 4 Dense + Attention + GDN + ShExp + mHC + PLE + LM Head Kernels for Qwen4-35B-A3B
// V6 Apple-GPU Hardware simdgroup MMA + Function-Constant Unroll + half8x8 IQ4_XS/F16 + GPU PLE Edition:
//   - Compile-time [[function_constant]] FC_NSG & FC_K -> full K-loop unrolling & zero-branch scale decode!
//   - Dedicated software-pipelined simdgroup_half8x8 x simdgroup_float8x8 MMA for Q5_K, Q4_K, IQ4_XS, Q8_0, F16!
//   - Universal simdgroup_float8x8 MMA for Q6_K, BF16!
//   - Zero-staging direct simdgroup_half8x8 MMA for mHC down (260x8192) & up+mix (8192x256)!
//   - GPU-resident PLE blk.1 (norm+gate+dilated conv1d+rollback) -> ZERO Layer-0 blocking wait!
//   - Dedicated 2-row/SG yl/yh-reuse T=1 mul_mv_q5_K & mul_mv_q4_K (NO select()!)
// ZERO llama.cpp / ggml runtime dependency! (Quant block formats & MMA patterns adapted from ggml, MIT License.)
#include <metal_stdlib>
using namespace metal;

#define QK_K 256
#define K_SCALE_SIZE 12

constant short FC_NSG [[function_constant(0)]];
constant int   FC_K   [[function_constant(1)]];

// ---------------- Quant Block Structs ----------------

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
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = (s & 1) == 0 ? xs[rt][0][hh][s >> 1].x : xs[rt][0][hh][s >> 1].y;
                        mb.thread_elements()[1] = (s & 1) == 0 ? xs[rt][1][hh][s >> 1].x : xs[rt][1][hh][s >> 1].y;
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
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = (s & 1) == 0 ? xs[rt][0][hh][s >> 1].x : xs[rt][0][hh][s >> 1].y;
                        mb.thread_elements()[1] = (s & 1) == 0 ? xs[rt][1][hh][s >> 1].x : xs[rt][1][hh][s >> 1].y;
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
            simdgroup_float8x8 mb[RT];
            #pragma unroll
            for (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = (s & 1) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = (s & 1) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = (s >= 2) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = (s >= 2) ? v1.y : v1.x;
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
            simdgroup_float8x8 mb[RT];
            #pragma unroll
            for (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = (s >= 2) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = (s >= 2) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = (s & 1) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = (s & 1) ? v1.y : v1.x;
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

    for (int ib = (int)sgitg; ib < nb; ib += NSG) {
        float2 b0[RT][2], b1[RT][2];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0[rt][e] = y[rt][e][ib * 16 + 0];
                b1[rt][e] = y[rt][e][ib * 16 + 2];
            }
        }
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const half2 *hp = x[t] + ib * 16;
            half2 h0 = hp[0]; // (4*fn + 0, 4*fn + 1)
            half2 h1 = hp[1]; // (4*fn + 2, 4*fn + 3)
            half2 h2 = hp[2]; // (4*fn + 4, 4*fn + 5)
            half2 h3 = hp[3]; // (4*fn + 6, 4*fn + 7)
            half2 fr[4] = {
                half2(h0.x, h1.x), // s=0: +0, +2
                half2(h0.y, h1.y), // s=1: +1, +3
                half2(h2.x, h3.x), // s=2: +4, +6
                half2(h2.y, h3.y)  // s=3: +5, +7
            };
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = fr[s].x;
                ma.thread_elements()[1] = fr[s].y;
                #pragma unroll
                for (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = (s >= 2) ? b1[rt][0] : b0[rt][0];
                    const float2 v1 = (s >= 2) ? b1[rt][1] : b0[rt][1];
                    simdgroup_float8x8 mb;
                    mb.thread_elements()[0] = (s & 1) ? v0.y : v0.x;
                    mb.thread_elements()[1] = (s & 1) ? v1.y : v1.x;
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

    for (int ib = (int)sgitg; ib < 256; ib += NSG) {
        device const ushort *qs = x + ib * 16;
        ushort4 qc = ushort4(qs[0], qs[1], qs[2], qs[3]) ^ ushort4(0x8080u);
        float2 b0[RT][2], b1[RT][2];
        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (short e = 0; e < 2; ++e) {
                b0[rt][e] = y[rt][e][ib * 16 + 0];
                b1[rt][e] = y[rt][e][ib * 16 + 2];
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
                simdgroup_float8x8 mb;
                mb.thread_elements()[0] = (s & 1) ? v0.y : v0.x;
                mb.thread_elements()[1] = (s & 1) ? v1.y : v1.x;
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

    threadgroup float red[NSG * RT * 64];
    const short tid = sgitg * 32 + tiisg;
    const bool is_out = (tid < RT * 64);
    const short out_rt = is_out ? (tid / 64) : 0;
    const short out_l  = is_out ? ((tid % 64) / 2) : 0;
    const short out_e  = is_out ? (tid % 2) : 0;
    const int out_d = d0 + mma_lane_fm(out_l);
    const int out_t = i11 + 8 * out_rt + mma_lane_fn(out_l) + out_e;
    float mix = 0.0f;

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
                    simdgroup_float8x8 mb;
                    mb.thread_elements()[0] = (s & 1) ? v0.y : v0.x;
                    mb.thread_elements()[1] = (s & 1) ? v1.y : v1.x;
                    simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                }
            }
        }

        #pragma unroll
        for (short rt = 0; rt < RT; ++rt) {
            red[(sgitg * RT + rt) * 64 + 2 * tiisg + 0] = mp[rt].thread_elements()[0];
            red[(sgitg * RT + rt) * 64 + 2 * tiisg + 1] = mp[rt].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_out && out_d < 2048 && out_t < (int)T) {
            float sum = red[0 * (RT * 64) + tid] + red[1 * (RT * 64) + tid]
                      + red[2 * (RT * 64) + tid] + red[3 * (RT * 64) + tid];
            float g = sum * w_up_sc[h * 2048 + out_d];
            mix += xn[((size_t)out_t * 4 + h) * 2048 + out_d] / (1.0f + exp(-g));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_out && out_d < 2048 && out_t < (int)T) {
        cur_f32[(size_t)out_t * 2048 + out_d] = mix * 0.25f;
    }
}

template [[host_name("m4_hc_down_q8_mma_rt1")]]   kernel void m4_hc_down_q8_mma<1>(device const float *, device const char *, device const float *, device float *, device float *, constant uint &, uint2, ushort, ushort);
template [[host_name("m4_hc_down_q8_mma_rt2")]]   kernel void m4_hc_down_q8_mma<2>(device const float *, device const char *, device const float *, device float *, device float *, constant uint &, uint2, ushort, ushort);
template [[host_name("m4_hc_up_mix_q8_mma_rt1")]] kernel void m4_hc_up_mix_q8_mma<1>(device const float *, device const float *, device const char *, device const float *, device float *, constant uint &, uint2, ushort, ushort);
template [[host_name("m4_hc_up_mix_q8_mma_rt2")]] kernel void m4_hc_up_mix_q8_mma<2>(device const float *, device const float *, device const char *, device const float *, device float *, constant uint &, uint2, ushort, ushort);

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
    const uint tx  = lid.x & 15u;
    const uint ty  = lid.x >> 4;
    const uint row = tgid.x * 8 + lid.y * 2 + ty;
    const bool valid = (row < 260);
    device const char4 *W = (device const char4 *)(w_di_q8 + (valid ? (size_t)row * 8192 : 0));
    device const float4 *X4 = (device const float4 *)xn;

    float acc = 0.0f;
    if (valid) {
        for (uint k = tx; k < 2048; k += 16) acc += dot(float4(W[k]), X4[k]);
    }
    float v = reduce16(acc) * (valid ? (w_di_sc[row] * 0.25f) : 0.0f);
    if (tx == 0 && valid) {
        if (row < 256) lo_out[row] = v / (1.0f + exp(-v));
        else           inj_out[row - 256] = v;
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
        device       float *snap     [[buffer(5)]], // [17, 8192] (for T<=8 rollback!)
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
        device const float *snap [[buffer(0)]], // [17, 8192]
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
        device const float *rec_in     [[buffer(6)]],
        device       float *rec_out    [[buffer(7)]],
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

    device const float *S_src = rec_in  + (size_t)h * 16384;
    device       float *S_dst = rec_out + (size_t)h * 16384;

    float s_reg[32];
    for (uint i = 0; i < 32; i++) s_reg[i] = S_src[(dk0 + i) * 128 + dv];

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_v[32];
    threadgroup float sh_tmp[4][32];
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
        sh_tmp[ck][lane] = p_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ck == 0) {
            gdn_out[(size_t)t * 4096 + h * 128 + dv] = sh_tmp[0][lane] + sh_tmp[1][lane] + sh_tmp[2][lane] + sh_tmp[3][lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 32; i++) S_dst[(dk0 + i) * 128 + dv] = s_reg[i];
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
        device const float *rec_in    [[buffer(0)]],
        device       float *rec_out   [[buffer(1)]],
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

    device const float *S_src = rec_in  + (size_t)h * 16384;
    device       float *S_dst = rec_out + (size_t)h * 16384;

    float s_reg[32];
    for (uint i = 0; i < 32; i++) s_reg[i] = S_src[(dk0 + i) * 128 + dv];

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

    for (uint i = 0; i < 32; i++) S_dst[(dk0 + i) * 128 + dv] = s_reg[i];
}

// ============================================================================
// 4. Fused QSA Prep + 8Q-per-1KV Shared-SRAM FlashAttention + Sigmoid Gate!
// ============================================================================

struct QsaFullArgs {
    uint32_t pos_start;
    uint32_t T;
    uint32_t max_ctx;
};

kernel void qsa_prep_q_kernel(
        device const float *q_full [[buffer(0)]],
        device const float *qn_w   [[buffer(1)]],
        device       half  *q_out  [[buffer(2)]],
        device       float *g_out  [[buffer(3)]],
        constant     QsaFullArgs &a [[buffer(4)]],
        uint2 tgid                 [[threadgroup_position_in_grid]],
        uint2 lid2                 [[thread_position_in_threadgroup]]) {
    const uint lid = lid2.x;
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= 16 || t >= a.T) return;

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
        float ang   = float(a.pos_start + t) * inv_f;
        float c = cos(ang), s = sin(ang);
        float a0 = sh_rot[pair], a1 = sh_rot[pair + 32];
        out_v = (lid < 32) ? (a0 * c - a1 * s) : (a1 * c + a0 * s);
    }
    q_out[((size_t)t * 16 + h) * 256 + lid] = half(out_v);
}

kernel void qsa_prep_kv_kernel(
        device const float *k_in   [[buffer(0)]],
        device const float *v_in   [[buffer(1)]],
        device const float *kn_w   [[buffer(2)]],
        device       half  *k_cache[[buffer(3)]],
        device       half  *v_cache[[buffer(4)]],
        constant     QsaFullArgs &a [[buffer(5)]],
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
        float ang   = float(pos) * inv_f;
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

)METAL";
