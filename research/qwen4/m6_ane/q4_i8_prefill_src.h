#pragma once
// Auto-generated embedded Metal 4 shader source from q4_i8_prefill.metal
static const char kQ4I8PrefillSource[] = R"Q4I8(
// INT8 prefill for the M6's matrix units: activations and weights quantized per row and 128 inputs, INT32 sums folded into float per
// 128 inputs. Appended to the dense (Q4_I8_DENSE) or expert (Q4_I8_MOE) library source; see research/qwen4/m6_opt/README.md.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// One accumulator of NT routes. For 64 columns and 4 simdgroups a thread holds quads of 4 neighbouring columns: quad q has columns
// base + 32 * ((q >> 1) & 1) and row (q & 1) + 2 * (q >> 2) of its rows (checked by bench_moe_i8 / the engine's probe).
template <int NT, int NK> struct I8Acc {
    using TX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>; using TW = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
    using OP = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(NT, 64, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>>;
    static constexpr constant int Q = NT / 8; float4 f[Q]; uint row[Q / 2]; uint col;
    void init() thread { OP op; auto c = op.template get_destination_cooperative_tensor<TX, TW, int32_t>(); col = c.get_multidimensional_index(ushort(0))[0];
        #pragma unroll
        for (ushort q = 0; q < Q; ++q) { f[q] = 0; if (!(q & 2)) row[(q & 1) + 2 * (q >> 2)] = c.get_multidimensional_index(ushort(q * 4))[1]; } }
    void step(device int8_t *x, threadgroup int8_t *w, int K, int cnt, thread const float *sx, float4 s0, float4 s1) thread { OP op; auto c = op.template get_destination_cooperative_tensor<TX, TW, int32_t>();
        TX tX(x, dextents<int32_t, 2>(NK, cnt), array<int32_t, 2>{1, K}); TW tW(w, dextents<int32_t, 2>(NK, 64)); 
        op.run(tX, tW, c);
        #pragma unroll
        for (ushort q = 0; q < Q; ++q) f[q] = fma(float4(c[q * 4], c[q * 4 + 1], c[q * 4 + 2], c[q * 4 + 3]), sx[(q & 1) + 2 * (q >> 2)] * ((q & 2) ? s1 : s0), f[q]); }
};
template <int NK> struct I8Acc<0, NK> { static constexpr constant int Q = 0; float4 f[1]; uint row[1]; uint col; void init() thread {} void step(device int8_t *, threadgroup int8_t *, int, int, thread const float *, float4, float4) thread {} };
// Two accumulators over the same weights: both products start before either is folded.
template <int N0, int N1, int NK>
inline void i8_step2(thread I8Acc<N0, NK> &a, thread I8Acc<N1, NK> &b, device int8_t *x, threadgroup int8_t *w, int K, int cnt1, thread const float *sa, thread const float *sb, float4 s0, float4 s1) {
    using A = I8Acc<N0, NK>; using B = I8Acc<N1, NK>; typename A::OP oa; typename B::OP ob; auto ca = oa.template get_destination_cooperative_tensor<typename A::TX, typename A::TW, int32_t>(); auto cb = ob.template get_destination_cooperative_tensor<typename A::TX, typename A::TW, int32_t>();
    typename A::TX ta(x, dextents<int32_t, 2>(NK, N0), array<int32_t, 2>{1, K}), tb(x + N0 * K, dextents<int32_t, 2>(NK, cnt1), array<int32_t, 2>{1, K}); typename A::TW tw(w, dextents<int32_t, 2>(NK, 64)); oa.run(ta, tw, ca); ob.run(tb, tw, cb);
    #pragma unroll
    for (ushort q = 0; q < A::Q; ++q) a.f[q] = fma(float4(ca[q * 4], ca[q * 4 + 1], ca[q * 4 + 2], ca[q * 4 + 3]), sa[(q & 1) + 2 * (q >> 2)] * ((q & 2) ? s1 : s0), a.f[q]);
    #pragma unroll
    for (ushort q = 0; q < B::Q; ++q) b.f[q] = fma(float4(cb[q * 4], cb[q * 4 + 1], cb[q * 4 + 2], cb[q * 4 + 3]), sb[(q & 1) + 2 * (q >> 2)] * ((q & 2) ? s1 : s0), b.f[q]);
}
template <int N0, int NK> inline void i8_step2(thread I8Acc<N0, NK> &a, thread I8Acc<0, NK> &, device int8_t *x, threadgroup int8_t *w, int K, int cnt, thread const float *sa, thread const float *, float4 s0, float4 s1) { a.step(x, w, K, cnt, sa, s0, s1); }

// quantize rows of NK groups: half or float in, one simdgroup per group
struct I8QArgs { uint K, rows, G; };
template <typename V> kernel void i8_quant(device const V *x [[buffer(0)]], device char4 *q [[buffer(1)]], device float *sc [[buffer(2)]], constant I8QArgs &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    const uint ng = a.K / a.G, g = tg.x * 4 + sg, n = a.G / 128; if (g >= ng) return; const size_t o = ((size_t)tg.y * a.K + g * a.G) / 4 + l * n; float4 v[2]; float m = 0;
    for (uint i = 0; i < n; ++i) { v[i] = float4(x[o + i]); const float4 t = abs(v[i]); m = max(m, max(max(t.x, t.y), max(t.z, t.w))); }
    m = simd_max(m); const float inv = m > 1e-20f ? 127.0f / m : 0.0f; for (uint i = 0; i < n; ++i) q[o + i] = char4(rint(v[i] * inv)); if (!l) sc[(size_t)tg.y * ng + g] = m / 127.0f; }
template [[host_name("i8_quant_f32")]] kernel void i8_quant<float4>(device const float4 *, device char4 *, device float *, constant I8QArgs &, uint2, uint, uint);
template [[host_name("i8_quant_f16")]] kernel void i8_quant<half4>(device const half4 *, device char4 *, device float *, constant I8QArgs &, uint2, uint, uint);

#ifdef Q4_I8_MOE
// INT8 experts for prefill (M6). Activations: one scale per row and NK inputs. Weights: decoded to INT8 with one scale per
// output row and 256-weight block, from the block's largest scale code. INT32 sums fold into float every NK inputs.
inline float moe_peak(device const block_iq2_xxs *b) { uint m = 0; for (int i = 0; i < 8; ++i) m = max(m, uint(b->qs[4 * i + 3]) >> 12); return float(b->d) * (0.5f + float(m)) * 0.25f * 43.0f; }
template <typename B> inline float moe_peak_nib8(device const B *b) { uint m = 0; for (int i = 0; i < 8; ++i) { uint s = b->scales[i]; m = max(m, max(s & 15u, s >> 4)); } return float(b->d) * (0.5f + float(m)) * 0.25f * 43.0f; }
inline float moe_peak(device const block_iq2_xs *b) { return moe_peak_nib8(b); }
inline float moe_peak(device const block_iq2_s *b) { return moe_peak_nib8(b); }
inline float moe_peak(device const block_iq3_xxs *b) { uint m = 0; for (int i = 0; i < 8; ++i) m = max(m, uint(b->qs[QK_K / 4 + 4 * i + 3]) >> 4); return float(b->d) * (0.5f + float(m)) * 0.5f * 62.0f; }
inline float moe_peak(device const block_iq3_s *b) { uint m = 0; for (int i = 0; i < 4; ++i) { uint s = b->scales[i]; m = max(m, max(s & 15u, s >> 4)); } return float(b->d) * float(1 + 2 * m) * 15.0f; }
inline float moe_peak(device const block_iq1_s *b) { uint m = 0; for (int i = 0; i < 8; ++i) m = max(m, (uint(b->qh[i]) >> 12) & 7u); return float(b->d) * float(2 * m + 1) * 1.125f; }
inline float moe_peak(device const block_iq1_m *b) {
    device const uint16_t *sc = (device const uint16_t *)b->scales; iq1m_scale_t s; s.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    uint m = 0; for (int i = 0; i < 4; ++i) for (int j = 0; j < 12; j += 3) m = max(m, (uint(sc[i]) >> j) & 7u); return float(s.f16) * float(2 * m + 1) * 1.125f; }
inline float moe_peak(device const block_q4_K *b) {
    const float d = float(b->d), dm = float(b->dmin); float pk = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const uchar2 sc = get_scale_min_k4_just2((j >> 1) * 2, j & 1, b->scales);
        const float hi = d * float(sc[0]) * 15.0f - dm * float(sc[1]);
        const float lo = -dm * float(sc[1]);
        pk = max(pk, max(fabs(hi), fabs(lo)));
    }
    return pk;
}
inline float moe_peak(device const block_iq4_xs *b) {
    int m = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((b->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xf) | (((b->scales_h >> (2 * ib)) & 3) << 4);
        m = max(m, abs(ls - 32));
    }
    return fabs(float(b->d)) * float(m) * 127.0f;
}
inline float moe_peak(device const block_q3_K *b) {
    int m = 0;
    for (int is = 0; is < 16; ++is) {
        const uchar lo4 = (is < 8) ? (b->scales[is] & 0x0Fu) : (b->scales[is - 8] >> 4);
        const uchar hi2 = (b->scales[8 + (is & 3)] >> (2 * (is >> 2))) & 0x03u;
        m = max(m, abs(int(lo4 | (hi2 << 4)) - 32));
    }
    return fabs(float(b->d)) * float(m) * 4.0f;
}
inline float moe_peak(device const block_q2_K *b) {
    const float d = float(b->d), dm = float(b->dmin); float pk = 0.0f;
    for (int is = 0; is < 16; ++is) {
        const uchar sc = b->scales[is];
        const float hi = d * float(sc & 0x0Fu) * 3.0f - dm * float(sc >> 4);
        const float lo = -dm * float(sc >> 4);
        pk = max(pk, max(fabs(hi), fabs(lo)));
    }
    return pk;
}

kernel void moe_i8_pack(device const char4 *x [[buffer(0)]], device const uint *pairs [[buffer(1)]], device char4 *out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    out[gid.y * 512 + gid.x] = x[(pairs[gid.y] >> 3) * 512 + gid.x]; }

// rows 0..31 of the weight tile come from `w0`, rows 32..63 from `w1`: gate / up, or both halves of a down tile
template <typename block_t, float (*deq_fn)(device const block_t *, short, thread half4x4 &), int K, int NK, int N0, int N1>
inline void moe_i8_product(device const block_t *w0, device const block_t *w1, device int8_t *in, device const float *sx, device const uint *tk, uint p0, uint cnt, ushort tid, threadgroup char *shmem, thread I8Acc<N0, NK> &a0, thread I8Acc<N1, NK> &a1) {
    constexpr int PER = NK / 32, NG = K / NK;   // 16-weight pieces per thread: 128 threads, 64 rows
    const int row = tid >> 1, part = (tid & 1) * PER; device const block_t *w = (row < 32 ? w0 + row * (K / 256) : w1 + (row - 32) * (K / 256));
    threadgroup int8_t *sa = (threadgroup int8_t *)shmem; threadgroup float *sw = (threadgroup float *)(shmem + 64 * NK); threadgroup char4 *dst = (threadgroup char4 *)(sa + row * NK + part * 16);
    a0.init(); a1.init(); constexpr int R0 = N0 / 16, R1 = N1 / 16; uint r0[R0], r1[R1 + 1];   // gate/up rows look their scale up by token, down rows by route
    #pragma unroll
    for (int i = 0; i < R0; ++i) { const uint p = p0 + min(a0.row[i], cnt - 1); r0[i] = (K == 2048 ? tk[p] >> 3 : p) * NG; }
    #pragma unroll
    for (int i = 0; i < R1; ++i) { const uint p = p0 + min(a1.row[i] + N0, cnt - 1); r1[i] = (K == 2048 ? tk[p] >> 3 : p) * NG; }
    for (int g = 0; g < NG; ++g) {
        device const block_t *b = w + g * NK / 256; const short il0 = part + (g * NK / 16) % 16; 
        const float pk = moe_peak(b), inv
         = pk > 0 ? 127.0f / pk : 0.0f;
        #pragma unroll
        for (short i = 0; i < PER; ++i) { half4x4 t;
            const half s = half(deq_fn(b, il0 + i, t) * inv);
            #pragma unroll
            for (short j = 0; j < 4; ++j) dst[i * 4 + j] = char4(rint(t[j] * s)); }
        if (!(tid & 1)) sw[row] = pk / 127.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 s0 = *(threadgroup float4 *)(sw + a0.col), s1 = *(threadgroup float4 *)(sw + a0.col + 32); float x0[R0], x1[R1 + 1];
        #pragma unroll
        for (int i = 0; i < R0; ++i) x0[i] = sx[r0[i] + g];
        #pragma unroll
        for (int i = 0; i < R1; ++i) x1[i] = sx[r1[i] + g];
        i8_step2(a0, a1, in + g * NK, sa, K, int(cnt) - (N1 ? N0 : 0), x0, x1, s0, s1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template <int NT, int NK> inline void moe_i8_swiglu(thread const I8Acc<NT, NK> &a, device half *out, uint cnt) {   // out: [route][512] at this tile's column 0
    #pragma unroll
    for (ushort q = 0; q < NT / 8; ++q) if (!(q & 2)) { const uint r = a.row[(q & 1) + 2 * (q >> 2)]; if (r < cnt) { const float4 g = a.f[q], u = a.f[q + 2]; *(device half4 *)(out + (size_t)r * 512 + a.col) = half4((g / (1.0f + exp(-g))) * u); } } }
template <int NT, int NK> inline void moe_i8_scatter(thread const I8Acc<NT, NK> &a, device half *out, device const float *wts, device const uint *tk, uint cnt) {
    #pragma unroll
    for (ushort r = 0; r < NT / 16; ++r) if (a.row[r] < cnt) { const uint t = tk[a.row[r]]; const float w = wts[t]; const ushort q = (r & 1) + 4 * (r >> 1); device half *o = out + (size_t)t * 2048 + a.col; *(device half4 *)o = half4(a.f[q] * w); *(device half4 *)(o + 32) = half4(a.f[q + 2] * w); } }

template <typename block_t, float (*deq_fn)(device const block_t *, short, thread half4x4 &), int NK>
kernel void moe_gu_i8_t(device const uint8_t *slab [[buffer(0)]], device int8_t *X [[buffer(1)]], device const int32_t *act_slots [[buffer(2)]], device const uint32_t *pair_offs [[buffer(3)]],
                        device const uint32_t *pair_tk [[buffer(4)]], device half *act_out [[buffer(5)]], constant MoeMmArgs &a [[buffer(6)]], device const float *sx [[buffer(7)]],
                        threadgroup char *shmem [[threadgroup(0)]], uint2 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint ai = tgpig.x; const int r0 = int(tgpig.y) * 32; if (ai >= a.n_active || r0 >= 512) return;
    const uint p0 = pair_offs[ai], cnt = pair_offs[ai + 1] - p0; if (!cnt || cnt > 128) return; const size_t slot = act_slots[ai];
    const auto gate = (device const block_t *)(slab + a.off_gate + slot * a.stride_gate) + r0 * 8, up = (device const block_t *)(slab + a.off_up + slot * a.stride_up) + r0 * 8; device int8_t *in = X + (size_t)p0 * 2048; device half *out = act_out + (size_t)p0 * 512 + r0;
#define RUN(N0, N1) { I8Acc<N0, NK> a0; I8Acc<N1, NK> a1; moe_i8_product<block_t, deq_fn, 2048, NK, N0, N1>(gate, up, in, sx, pair_tk, p0, cnt, tid, shmem, a0, a1); moe_i8_swiglu<N0, NK>(a0, out, cnt); if (N1) moe_i8_swiglu<N1, NK>(a1, out + N0 * 512, cnt - N0); }
    if (cnt <= 32) RUN(32, 0) else if (cnt <= 64) RUN(64, 0) else if (cnt <= 96) RUN(64, 32) else RUN(64, 64)
#undef RUN
}
template <typename block_t, float (*deq_fn)(device const block_t *, short, thread half4x4 &), int NK>
kernel void moe_down_i8_t(device const uint8_t *slab [[buffer(0)]], device int8_t *act [[buffer(1)]], device const float *wts [[buffer(2)]], device const int32_t *act_slots [[buffer(3)]],
                          device const uint32_t *pair_offs [[buffer(4)]], device const uint32_t *pair_tk [[buffer(5)]], device half *down_tmp [[buffer(6)]], constant MoeMmArgs &a [[buffer(7)]], device const float *sx [[buffer(8)]],
                          threadgroup char *shmem [[threadgroup(0)]], uint2 tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint ai = tgpig.x; const int r0 = int(tgpig.y) * 64; if (ai >= a.n_active || r0 >= 2048) return;
    const uint p0 = pair_offs[ai], cnt = pair_offs[ai + 1] - p0; if (!cnt || cnt > 128) return; const size_t slot = act_slots[ai];
    const auto down = (device const block_t *)(slab + a.off_down + slot * a.stride_down) + r0 * 2; device int8_t *in = act + (size_t)p0 * 512; device half *out = down_tmp + r0; device const uint *tk = pair_tk + p0;
#define RUN(N0, N1) { I8Acc<N0, NK> a0; I8Acc<N1, NK> a1; moe_i8_product<block_t, deq_fn, 512, NK, N0, N1>(down, down + 64, in, sx, pair_tk, p0, cnt, tid, shmem, a0, a1); moe_i8_scatter<N0, NK>(a0, out, wts, tk, cnt); if (N1) moe_i8_scatter<N1, NK>(a1, out, wts, tk + N0, cnt - N0); }
    if (cnt <= 32) RUN(32, 0) else if (cnt <= 64) RUN(64, 0) else if (cnt <= 96) RUN(64, 32) else RUN(64, 64)
#undef RUN
}
#define INST_MOE_I8(TAG, B, F, NK) template [[host_name("moe_gu_i8_" #NK "_" #TAG)]] kernel void moe_gu_i8_t<B, F, NK>(device const uint8_t *, device int8_t *, device const int32_t *, device const uint32_t *, device const uint32_t *, device half *, constant MoeMmArgs &, device const float *, threadgroup char *, uint2, ushort); \
  template [[host_name("moe_down_i8_" #NK "_" #TAG)]] kernel void moe_down_i8_t<B, F, NK>(device const uint8_t *, device int8_t *, device const float *, device const int32_t *, device const uint32_t *, device const uint32_t *, device half *, constant MoeMmArgs &, device const float *, threadgroup char *, uint2, ushort);
#define INST_MOE_I8S(NK) INST_MOE_I8(iq2_xxs, block_iq2_xxs, dequantize_iq2_xxs, NK) INST_MOE_I8(iq2_xs, block_iq2_xs, dequantize_iq2_xs, NK) INST_MOE_I8(iq2_s, block_iq2_s, dequantize_iq2_s, NK) INST_MOE_I8(iq3_xxs, block_iq3_xxs, dequantize_iq3_xxs, NK) \
  INST_MOE_I8(iq3_s, block_iq3_s, dequantize_iq3_s, NK) INST_MOE_I8(iq1_s, block_iq1_s, dequantize_iq1_s, NK) INST_MOE_I8(iq1_m, block_iq1_m, dequantize_iq1_m, NK) \
  INST_MOE_I8(q4_K, block_q4_K, dequantize_q4_K, NK) INST_MOE_I8(iq4_xs, block_iq4_xs, dequantize_iq4_xs, NK) INST_MOE_I8(q3_K, block_q3_K, dequantize_q3_K, NK) INST_MOE_I8(q2_K, block_q2_K, dequantize_q2_K, NK)
INST_MOE_I8S(128)

#endif
#ifdef Q4_I8_DENSE
// Dense prefill product in INT8: Y[T x N] = X[T x K] W[N x K]^T. X and W are INT8 with one scale per row and NK inputs. Each threadgroup copies a
// 64-row weight tile to threadgroup memory and runs it against up to 128 tokens. Threadgroups go token tile first inside a block of `walk` tiles.
struct I8Args { uint K, N, T, walk; };
template <int NK, int N1>
kernel void i8_dense(device int8_t *X [[buffer(0)]], device const uint4 *W [[buffer(1)]], device const float *sx [[buffer(2)]], device const float *sw [[buffer(3)]], device float *Y [[buffer(4)]], constant I8Args &a [[buffer(5)]],
                     threadgroup char *shmem [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NT = 64 + N1; const int K = a.K, ng = K / NK; const uint cols = a.N / 64; const int t0 = int(tg.y / cols * a.walk + tg.x) * NT, n0 = int(tg.y % cols) * 64; if (t0 >= int(a.T)) return;
    const int cnt = min(NT, int(a.T) - t0); threadgroup int8_t *sa = (threadgroup int8_t *)shmem; threadgroup uint4 *dst = (threadgroup uint4 *)shmem; device int8_t *in = X + (size_t)t0 * K;
    I8Acc<64, NK> a0; I8Acc<N1, NK> a1; a0.init(); a1.init(); constexpr int R1 = N1 / 16; device const float *px = sx + (size_t)t0 * ng; const uint col = a0.col; device const float *pw = sw + (size_t)(n0 + col) * ng, *pw2 = pw + 32 * ng;
    for (int g = 0; g < ng; ++g) {
        #pragma unroll
        for (ushort i = tid; i < 64 * NK / 16; i += 128) dst[i] = W[((size_t)(n0 + i / (NK / 16)) * K + g * NK) / 16 + i % (NK / 16)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 s0 = float4(pw[g], pw[ng + g], pw[2 * ng + g], pw[3 * ng + g]), s1 = float4(pw2[g], pw2[ng + g], pw2[2 * ng + g], pw2[3 * ng + g]); float x0[4], x1[R1 + 1];
        #pragma unroll
        for (int i = 0; i < 4; ++i) x0[i] = px[min(a0.row[i], uint(cnt - 1)) * ng + g];
        #pragma unroll
        for (int i = 0; i < R1; ++i) x1[i] = px[min(a1.row[i] + 64, uint(cnt - 1)) * ng + g];
        i8_step2(a0, a1, in + g * NK, sa, K, N1 ? max(cnt - 64, 0) : cnt, x0, x1, s0, s1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (ushort r = 0; r < 4; ++r) if (int(a0.row[r]) < cnt) { const ushort q = (r & 1) + 4 * (r >> 1); device float *o = Y + (size_t)(t0 + a0.row[r]) * a.N + n0 + col; *(device float4 *)o = a0.f[q]; *(device float4 *)(o + 32) = a0.f[q + 2]; }
    #pragma unroll
    for (ushort r = 0; r < R1; ++r) if (int(a1.row[r]) + 64 < cnt) { const ushort q = (r & 1) + 4 * (r >> 1); device float *o = Y + (size_t)(t0 + 64 + a1.row[r]) * a.N + n0 + col; *(device float4 *)o = a1.f[q]; *(device float4 *)(o + 32) = a1.f[q + 2]; }
}
#define D(NK, N1) template [[host_name("i8_dense_" #NK "_" #N1)]] kernel void i8_dense<NK, N1>(device int8_t *, device const uint4 *, device const float *, device const float *, device float *, constant I8Args &, threadgroup char *, uint2, ushort);
D(128, 0)
#undef D
// Dense weights to INT8, one scale (times alpha) per row and 128 weights. One lane per 16 weights, 4 rows per threadgroup; K is a multiple of 512.
template <typename DEQ>
kernel void i8_deq_w(device const uint8_t *w_base [[buffer(0)]], device char4 *dst [[buffer(1)]], constant DenseMMArgs &a [[buffer(2)]], device float *sw [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    const uint row = tg.y * 4 + sg, k16 = tg.x * 32 + l; if (row >= a.N) return; constexpr uint NL = (uint)DEQ::NL;
    device const typename DEQ::block_t *xb = (device const typename DEQ::block_t *)(w_base + a.w_off + (size_t)row * a.row_bytes) + k16 / NL; half4x4 t; DEQ::deq(xb, (short)(k16 % NL), t);
    const half4 p = max(max(abs(t[0]), abs(t[1])), max(abs(t[2]), abs(t[3]))); half m = max(max(p.x, p.y), max(p.z, p.w)); m = max(m, simd_shuffle_xor(m, 1)); m = max(m, simd_shuffle_xor(m, 2)); m = max(m, simd_shuffle_xor(m, 4));
    const float inv = m > 0 ? 127.0f / float(m) : 0.0f; device char4 *o = dst + ((size_t)row * a.K + k16 * 16) / 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = char4(rint(float4(t[i]) * inv));
    if (!(l & 7)) sw[(size_t)row * (a.K / 128) + k16 / 8] = float(m) * a.alpha / 127.0f;
}
#define D(TAG, DEQ) template [[host_name("i8_deq_w_" #TAG)]] kernel void i8_deq_w<DEQ>(device const uint8_t *, device char4 *, constant DenseMMArgs &, device float *, uint2, uint, uint);
D(q5_K, DeqMmQ5K) D(q4_K, DeqMmQ4K) D(iq4_xs, DeqMmIq4Xs) D(q8_0, DeqMmQ80)
#undef D
// ---- hyper-connection mix (the 4 x 2,048 streams; the stored low-rank weights are already INT8 with one scale per row) ----
// 1. Residual update + RMSNorm -> FP16 streams for the mix and INT8 streams (scale per 128 values) for the down product. One threadgroup per token.
template <int MODE>   // 0 norm only, 1 residual += gate * a, 2 residual += gate * (a + b)
kernel void hc_i8_comb(device float4 *res_hc [[buffer(0)]], device const float4 *a [[buffer(1)]], device const float4 *b [[buffer(2)]], device const float4 *inj [[buffer(3)]], device const float4 *weight [[buffer(4)]],
                       device half4 *xn [[buffer(5)]], device char4 *xq [[buffer(6)]], device float *sc [[buffer(7)]],
                       uint t [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    const size_t o = (size_t)t * 2048; device float4 *res = res_hc + o; const float4 gate = MODE ? 2.0f / (1.0f + exp(-inj[t])) : 0.0f; float4 r[2][4], sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 2; ++k) { const uint d = sg * 32 + l + k * 256; const float4 v = MODE == 2 ? a[(size_t)t * 512 + d] + b[(size_t)t * 512 + d] : MODE ? a[(size_t)t * 512 + d] : 0.0f;
        #pragma unroll
        for (uint h = 0; h < 4; ++h) { float4 x = res[h * 512 + d]; if (MODE) { x += gate[h] * v; res[h * 512 + d] = x; } r[k][h] = x; sum[h] += dot(x, x); } }
    threadgroup float4 part[8]; sum = simd_sum(sum); if (!l) part[sg] = sum; threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 tot = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) tot += part[i];
    const float4 inv = rsqrt(tot / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 2; ++k) { const uint d = sg * 32 + l + k * 256; float4 m;
        #pragma unroll
        for (uint h = 0; h < 4; ++h) { r[k][h] *= inv[h] * weight[h * 512 + d]; const float4 z = abs(r[k][h]); m[h] = max(max(z.x, z.y), max(z.z, z.w)); xn[o + h * 512 + d] = half4(r[k][h]); }
        m = simd_max(m); const float4 q = select(127.0f / m, float4(0.0f), m < 1e-20f);
        #pragma unroll
        for (uint h = 0; h < 4; ++h) { xq[o + h * 512 + d] = char4(rint(r[k][h] * q[h])); if (!l) sc[(size_t)t * 64 + h * 16 + sg + k * 8] = m[h] / 127.0f; } }
}
#define D(MODE) template [[host_name("hc_i8_comb_" #MODE)]] kernel void hc_i8_comb<MODE>(device float4 *, device const float4 *, device const float4 *, device const float4 *, device const float4 *, device half4 *, device char4 *, device float *, uint, uint, uint);
D(0) D(1) D(2)
#undef D
// 2. Down: [T, 8192] x [260, 8192]^T, then SiLU on 256 columns (FP16) and the 4 injection gates. Grid: (5 column tiles, token tiles of 64).
kernel void hc_i8_down(device int8_t *X [[buffer(0)]], device const uint4 *W [[buffer(1)]], device const float *sx [[buffer(2)]], device const float *sw [[buffer(3)]], device half *lo [[buffer(4)]], device float4 *inj [[buffer(5)]], constant uint &T [[buffer(6)]],
                       threadgroup char *shmem [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NK = 128, K = 8192, NG = K / NK; const uint t0 = tg.y * 64, n0 = tg.x * 64; if (t0 >= T) return; const uint cnt = min(64u, T - t0); threadgroup uint4 *dst = (threadgroup uint4 *)shmem;
    device int8_t *in = X + (size_t)t0 * K; device const float *px = sx + (size_t)t0 * NG; I8Acc<64, NK> a; a.init(); uint rr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rr[i] = min(a.row[i], cnt - 1) * NG;
    for (int g = 0; g < NG; ++g) {
        #pragma unroll
        for (ushort i = tid; i < 512; i += 128) { const uint r = n0 + i / 8; dst[i] = r < 260 ? W[r * 512 + g * 8 + i % 8] : uint4(0); }
        threadgroup_barrier(mem_flags::mem_threadgroup); float x[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = px[rr[i] + g];
        a.step(in + g * NK, (threadgroup int8_t *)shmem, K, cnt, x, float4(1.0f), float4(1.0f)); threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (ushort r = 0; r < 4; ++r) if (a.row[r] < cnt) { const size_t t = t0 + a.row[r]; const ushort q = (r & 1) + 4 * (r >> 1);
        #pragma unroll
        for (ushort j = 0; j < 2; ++j) { const uint c = n0 + a.col + 32 * j; if (c >= 260) continue; const float4 v = a.f[q + 2 * j] * (*(device const packed_float4 *)(sw + c) * 0.25f); if (c < 256) *(device half4 *)(lo + t * 256 + c) = half4(v / (1.0f + exp(-v))); else inj[t] = v; } }
}
// 3. Up + mix: gates [T, 4 x 2048] = lo x W^T stay in registers; out = mean over streams of sigmoid(gate) * stream. Two weight tiles of 2 streams x 32
// columns give each thread all 4 streams for its 4 tokens and 4 columns. Grid: (64 column tiles, token tiles of 64).
kernel void hc_i8_up_mix(device int8_t *X [[buffer(0)]], device const uint4 *W [[buffer(1)]], device const float *sx [[buffer(2)]], device const float *sw [[buffer(3)]], device const half *xn [[buffer(4)]], device float *cur [[buffer(5)]], constant uint &T [[buffer(6)]],
                         threadgroup char *shmem [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NK = 128, K = 256; const uint t0 = tg.y * 64, d0 = tg.x * 32; if (t0 >= T) return; const uint cnt = min(64u, T - t0); threadgroup uint4 *dst = (threadgroup uint4 *)shmem; threadgroup int8_t *sa = (threadgroup int8_t *)shmem;
    device int8_t *in = X + (size_t)t0 * K; I8Acc<64, NK> a, b; a.init(); b.init(); const float4 one = 1.0f;
    for (int g = 0; g < 2; ++g) {
        #pragma unroll
        for (ushort i = tid; i < 1024; i += 128) { const uint r = i / 8; dst[i] = W[((r >> 5) * 2048 + d0 + (r & 31)) * 16 + g * 8 + i % 8]; }
        threadgroup_barrier(mem_flags::mem_threadgroup); float x[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = sx[(t0 + min(a.row[i], cnt - 1)) * 2 + g];
        a.step(in + g * NK, sa, K, cnt, x, one, one); b.step(in + g * NK, sa + 64 * NK, K, cnt, x, one, one); threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 s[4]; const uint d = d0 + a.col;
    #pragma unroll
    for (uint h = 0; h < 4; ++h) s[h] = *(device const packed_float4 *)(sw + h * 2048 + d);
    #pragma unroll
    for (ushort r = 0; r < 4; ++r) if (a.row[r] < cnt) { const size_t t = t0 + a.row[r]; const ushort q = (r & 1) + 4 * (r >> 1); device const half *x = xn + t * 8192 + d; const float4 g[4] = {a.f[q] * s[0], a.f[q + 2] * s[1], b.f[q] * s[2], b.f[q + 2] * s[3]}; float4 acc = 0.0f;
        #pragma unroll
        for (uint h = 0; h < 4; ++h) acc += float4(*(device const half4 *)(x + h * 2048)) / (1.0f + exp(-g[h]));
        *(device float4 *)(cur + t * 2048 + d) = acc * 0.25f; }
}
// Router logits [T, 256] = X [T, 2048] (float) x W [256, 2048]^T (half), FP32 sums. Grid: (4 expert tiles, token tiles of 64).
kernel void router_pf_nax(device float *X [[buffer(0)]], device half *W [[buffer(1)]], device float *Y [[buffer(2)]], constant uint &T [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    const uint t0 = tg.y * 64, e0 = tg.x * 64; if (t0 >= T) return; const int cnt = min(64u, T - t0);
    using TX = tensor<device float, dextents<int32_t, 2>, tensor_inline>; using TW = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    matmul2d<matmul2d_descriptor(64, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> op; auto c = op.get_destination_cooperative_tensor<TX, TW, float>();
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
    for (int k = 0; k < 2048; k += 256) { TX tX(X + (size_t)t0 * 2048 + k, dextents<int32_t, 2>(256, cnt), array<int32_t, 2>{1, 2048}); TW tW(W + (size_t)e0 * 2048 + k, dextents<int32_t, 2>(256, 64), array<int32_t, 2>{1, 2048}); op.run(tX, tW, c); }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y + (size_t)t0 * 256 + e0, dextents<int32_t, 2>(64, cnt), array<int32_t, 2>{1, 256}); c.store(tY);
}
#endif

#if defined(Q4_I8_DENSE) && !defined(Q4_V026_EXACT4_PREFILL_I8_DEFINED)
#define Q4_V026_EXACT4_PREFILL_I8_DEFINED

// ----------------------------------------------------------------------------
// Q4H_PF_SHEXP_GATE_FAST=2: Fused cur_f32 INT8 Quant + sh_gate_inp
//   Reads cur_f32 [T, 2048] ONCE (4 tokens/TG, w_gate held in registers across all 4 tokens).
//   Produces bit-identical (q, sc) to `i8_quant_f32` AND `sh_scale[t] = sigmoid(dot(cur[t], w_gate))`.
//   Grid:        (1, ceil(T / 4), 1)
//   Threadgroup: (256, 1, 1)  (8 simdgroups -> 2 x 128-elem groups per SG = 2048 cols)
// ----------------------------------------------------------------------------
kernel void i8_quant_f32_shexp_gate(
    device const float4 *x        [[buffer(0)]], // [T, 512] float4
    device const float4 *w_gate   [[buffer(1)]], // [512] float4
    device char4        *q_out    [[buffer(2)]], // [T, 512] char4
    device float        *sc_out   [[buffer(3)]], // [T, 16] float
    device float        *sh_scale [[buffer(4)]], // [T] float (aliases unused buf_sh_act)
    constant uint       &T        [[buffer(5)]],
    uint2 tg                      [[threadgroup_position_in_grid]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  l                       [[thread_index_in_simdgroup]],
    uint  tid                     [[thread_index_in_threadgroup]])
{
    const uint t0 = tg.y * 4u;
    if (t0 >= T) return;

    const uint idx0 = sg * 32u + l;
    const uint idx1 = (sg + 8u) * 32u + l;
    const float4 w0 = w_gate[idx0];
    const float4 w1 = w_gate[idx1];

    threadgroup float sh_sg[8][4];

    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint t = t0 + k;
        if (t < T) {
            const size_t base = (size_t)t * 512u;
            const float4 v0 = x[base + idx0];
            const float4 v1 = x[base + idx1];

            const float4 a0 = abs(v0);
            const float m0 = simd_max(max(max(a0.x, a0.y), max(a0.z, a0.w)));
            const float inv0 = m0 > 1e-20f ? 127.0f / m0 : 0.0f;
            q_out[base + idx0] = char4(rint(v0 * inv0));
            if (l == 0u) sc_out[(size_t)t * 16u + sg] = m0 / 127.0f;

            const float4 a1 = abs(v1);
            const float m1 = simd_max(max(max(a1.x, a1.y), max(a1.z, a1.w)));
            const float inv1 = m1 > 1e-20f ? 127.0f / m1 : 0.0f;
            q_out[base + idx1] = char4(rint(v1 * inv1));
            if (l == 0u) sc_out[(size_t)t * 16u + sg + 8u] = m1 / 127.0f;

            const float dp = simd_sum(dot(v0, w0) + dot(v1, w1));
            if (l == 0u) sh_sg[sg][k] = dp;
        } else {
            if (l == 0u) sh_sg[sg][k] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 4u) {
        const uint t = t0 + tid;
        if (t < T) {
            const float tot = sh_sg[0][tid] + sh_sg[1][tid] + sh_sg[2][tid] + sh_sg[3][tid]
                            + sh_sg[4][tid] + sh_sg[5][tid] + sh_sg[6][tid] + sh_sg[7][tid];
            sh_scale[t] = 1.0f / (1.0f + exp(-tot));
        }
    }
}

// ----------------------------------------------------------------------------
// Q4H_PF_SHEXP_GATE_FAST=2: Fused SwiGLU(sh_g, sh_u) -> INT8 (q, sc)
//   Eliminates buf_sh_act FP32 write + read and i8_quant_f32 launch.
//   Grid:        (1, T, 1)
//   Threadgroup: (128, 1, 1)  (4 simdgroups -> 4 x 128 = 512 cols = Q4_FF)
// ----------------------------------------------------------------------------
kernel void shexp_swiglu_i8_quant_f32(
    device const float4 *gate_in [[buffer(0)]], // [T, 128] float4 (Q4_FF = 512)
    device const float4 *up_in   [[buffer(1)]], // [T, 128] float4
    device char4        *q_out   [[buffer(2)]], // [T, 128] char4
    device float        *sc_out  [[buffer(3)]], // [T, 4]   float
    constant uint       &T       [[buffer(4)]],
    uint2 tg                     [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  l                      [[thread_index_in_simdgroup]])
{
    const uint t = tg.y;
    if (t >= T) return;
    const size_t o = (size_t)t * 128u + sg * 32u + l;
    const float4 g = gate_in[o];
    const float4 u = up_in[o];
    const float4 act = (g / (1.0f + exp(-g))) * u;
    const float4 a = abs(act);
    const float m = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
    const float inv = m > 1e-20f ? 127.0f / m : 0.0f;
    q_out[o] = char4(rint(act * inv));
    if (l == 0u) sc_out[(size_t)t * 4u + sg] = m / 127.0f;
}

// ----------------------------------------------------------------------------
// Q4H_PF_SHEXP_GATE_FAST=2: Double-Buffered INT8 Dense GEMM + Fused Row Scale
//   Used for `sh_down` (`[T, 512] x [2048, 512]^T`), fusing `* sh_scale[t]` in the epilogue.
//   Eliminates `shexp_gate_scale_kernel` entirely.
//   Grid:        (walk, ceil(ceil(T / 64) / walk) * (N / 64), 1)
//   Threadgroup: (128, 1, 1)
//   TGP memory:  16,384 B (exact 16 KiB ping-pong)
// ----------------------------------------------------------------------------
kernel void i8_dense_db_rowscale_128_0(
    device int8_t        *X         [[buffer(0)]],
    device const uint4   *W         [[buffer(1)]],
    device const float   *sx        [[buffer(2)]],
    device const float   *sw        [[buffer(3)]],
    device float         *Y         [[buffer(4)]],
    constant I8Args      &a         [[buffer(5)]],
    device const float   *row_scale [[buffer(6)]],
    threadgroup char     *shmem     [[threadgroup(0)]],
    uint2                 tg        [[threadgroup_position_in_grid]],
    ushort                tid       [[thread_index_in_threadgroup]])
{
    constexpr int NK       = 128;
    constexpr int NT       = 64;
    constexpr int W_VEC    = NK / 16;        // 8 uint4s per row
    constexpr int TILE_VEC = 64 * W_VEC;     // 512 uint4s = 8,192 B per bank
    constexpr int ITERS    = TILE_VEC / 128; // 4 uint4s per thread
    constexpr int BANK_B   = 64 * NK;        // 8,192 B

    const int K = (int)a.K, ng = K / NK;
    const uint cols = a.N / 64u;
    const int t0 = int(tg.y / cols * a.walk + tg.x) * NT;
    const int n0 = int(tg.y % cols) * 64;
    if (t0 >= int(a.T) || ng <= 0) return;

    const int cnt = min(NT, int(a.T) - t0);
    const size_t k_vec = (size_t)K >> 4;
    device int8_t *in = X + (size_t)t0 * (size_t)K;

    device const uint4 *wp[ITERS];
    #pragma unroll
    for (ushort k = 0; k < ITERS; ++k) {
        const ushort i = tid + k * 128;
        wp[k] = W + (size_t)(n0 + (int)(i / W_VEC)) * k_vec + (size_t)(i % W_VEC);
    }

    threadgroup int8_t *sa0  = (threadgroup int8_t *)shmem;
    threadgroup uint4  *dst0 = (threadgroup uint4  *)shmem + tid;
    threadgroup uint4  *dst1 = (threadgroup uint4  *)(shmem + BANK_B) + tid;

    I8Acc<64, NK> a0;
    a0.init();

    device const float *px  = sx + (size_t)t0 * (size_t)ng;
    const uint col = a0.col;
    device const float *pw  = sw + (size_t)(n0 + col) * (size_t)ng;
    device const float *pw2 = pw + (size_t)(32 * ng);
    uint xr0[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) xr0[i] = min(a0.row[i], uint(cnt - 1)) * (uint)ng;

    #pragma unroll
    for (ushort k = 0; k < ITERS; ++k) dst0[k * 128] = wp[k][0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = 0; g < ng; ++g) {
        const int next = g + 1;
        const bool more = (next < ng);

        uint4 nw[ITERS];
        if (more) {
            const size_t go = (size_t)next * (size_t)W_VEC;
            #pragma unroll
            for (ushort k = 0; k < ITERS; ++k) nw[k] = wp[k][go];
        }

        const float4 s0 = float4(pw[g],  pw[ng + g],  pw[2 * ng + g],  pw[3 * ng + g]);
        const float4 s1 = float4(pw2[g], pw2[ng + g], pw2[2 * ng + g], pw2[3 * ng + g]);
        float x0[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) x0[i] = px[xr0[i] + (uint)g];

        a0.step(in + (size_t)g * NK, sa0 + (g & 1) * BANK_B, K, cnt, x0, s0, s1);

        if (more) {
            threadgroup uint4 *dst_n = (next & 1) ? dst1 : dst0;
            #pragma unroll
            for (ushort k = 0; k < ITERS; ++k) dst_n[k * 128] = nw[k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (ushort r = 0; r < 4; ++r) {
        if (int(a0.row[r]) < cnt) {
            const int tok = t0 + (int)a0.row[r];
            const float rs = row_scale[tok];
            const ushort q = (r & 1) + 4 * (r >> 1);
            device float *o = Y + (size_t)tok * (size_t)a.N + n0 + col;
            *(device float4 *)o        = a0.f[q]     * rs;
            *(device float4 *)(o + 32) = a0.f[q + 2] * rs;
        }
    }
}

// ----------------------------------------------------------------------------
// Q4H_PF_MHC_FAST=1 (Q4H_MHC1_MASK bit 2):
// Single-Launch Fused mHC Down + Inject + SiLU + INT8 Quant
//   - Grid:        (2, ceil(T / 64), 1)
//   - Threadgroup: (128, 1, 1)
//   - TGP memory:  16,384 B (exact 16 KiB ping-pong, reused for 2-pass 32x128 quant epilogue)
//   - Each TG computes 128 cols of `lo` (`tg.x=0`: cols 0..127, `tg.x=1`: cols 128..255)
//     using two overlapped I8Acc<64, 128> tiles, PLUS 2 of the 4 injection gates
//     (`256 + tg.x*2 + {0,1}`) directly on L1-hot `xq`.
//   - Eliminates: 5th padded NAX tile, 5x->1x SLC xq reads, `lo` FP16 buffer, and `i8_quant_f16`.
// ----------------------------------------------------------------------------
static inline int q4_dot_i8_u4(uint4 a, uint4 b) {
    char4 a0 = as_type<char4>(a.x), b0 = as_type<char4>(b.x);
    char4 a1 = as_type<char4>(a.y), b1 = as_type<char4>(b.y);
    char4 a2 = as_type<char4>(a.z), b2 = as_type<char4>(b.z);
    char4 a3 = as_type<char4>(a.w), b3 = as_type<char4>(b.w);
    return (int(a0.x) * int(b0.x) + int(a0.y) * int(b0.y) + int(a0.z) * int(b0.z) + int(a0.w) * int(b0.w))
         + (int(a1.x) * int(b1.x) + int(a1.y) * int(b1.y) + int(a1.z) * int(b1.z) + int(a1.w) * int(b1.w))
         + (int(a2.x) * int(b2.x) + int(a2.y) * int(b2.y) + int(a2.z) * int(b2.z) + int(a2.w) * int(b2.w))
         + (int(a3.x) * int(b3.x) + int(a3.y) * int(b3.y) + int(a3.z) * int(b3.z) + int(a3.w) * int(b3.w));
}

kernel void hc_i8_down_fused_q(
    device int8_t       *X      [[buffer(0)]], // [T, 8192] int8
    device const uint4  *W      [[buffer(1)]], // [260, 512] uint4 (rows 0..255 down, 256..259 inj)
    device const float  *sx     [[buffer(2)]], // [T, 64] float
    device const float  *sw     [[buffer(3)]], // [260] float
    device char4        *lq     [[buffer(4)]], // [T, 64] char4 (= [T, 256] int8)
    device float        *ls     [[buffer(5)]], // [T, 2] float
    device float        *inj    [[buffer(6)]], // [T, 4] float
    constant uint       &T      [[buffer(7)]],
    threadgroup char    *shmem  [[threadgroup(0)]],
    uint2                tg     [[threadgroup_position_in_grid]],
    ushort               tid    [[thread_index_in_threadgroup]])
{
    constexpr int NK     = 128;
    constexpr int K      = 8192;
    constexpr int NG     = K / NK;   // 64
    constexpr int BANK_B = 64 * NK;  // 8,192 B

    const uint t0 = tg.y * 64u;
    const uint n0 = tg.x * 128u;     // 0 or 128
    if (t0 >= T) return;
    const uint cnt = min(64u, T - t0);

    device int8_t      *in = X  + (size_t)t0 * (size_t)K;
    device const float *px = sx + (size_t)t0 * (size_t)NG;
    device const uint4 *in_u4 = (device const uint4 *)in;

    // Precompute W pointers for rows [n0..n0+63] and [n0+64..n0+127].
    device const uint4 *wp0[4];
    device const uint4 *wp1[4];
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) {
        const ushort i = tid + k * 128;
        const uint r0 = n0 + (uint)(i >> 3);
        const uint c8 = (uint)(i & 7);
        wp0[k] = W + (size_t)r0 * 512u + c8;
        wp1[k] = W + (size_t)(r0 + 64u) * 512u + c8;
    }

    // Inline injection gates: 2 threads per token (hk=0 covers bytes 0..63, hk=1 covers bytes 64..127).
    const uint tok_i = (uint)tid >> 1;
    const uint hk    = (uint)tid & 1u;
    const bool tok_v = (tok_i < cnt);
    const uint r_inj0 = 256u + tg.x * 2u;
    const uint r_inj1 = 257u + tg.x * 2u;
    device const uint4 *wi0 = W + (size_t)r_inj0 * 512u + hk * 4u;
    device const uint4 *wi1 = W + (size_t)r_inj1 * 512u + hk * 4u;
    device const uint4 *xi  = tok_v ? (in_u4 + (size_t)tok_i * 512u + hk * 4u) : in_u4;
    float inj_f0 = 0.0f, inj_f1 = 0.0f;

    threadgroup int8_t *sa0  = (threadgroup int8_t *)shmem;
    threadgroup int8_t *sa1  = (threadgroup int8_t *)(shmem + BANK_B);
    threadgroup uint4  *dst0 = (threadgroup uint4  *)shmem + tid;
    threadgroup uint4  *dst1 = (threadgroup uint4  *)(shmem + BANK_B) + tid;

    I8Acc<64, NK> a0, a1;
    a0.init();
    a1.init();
    uint rr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rr[i] = min(a0.row[i], cnt - 1u) * (uint)NG;
    const float4 one = 1.0f;

    // Prologue: load g = 0, half 0 (rows n0..n0+63) into bank 0.
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) dst0[k * 128] = wp0[k][0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = 0; g < NG; ++g) {
        const size_t go = (size_t)g * 8u;
        const int next  = g + 1;
        const bool more = (next < NG);

        // 1. Prefetch W(g, half 1) into registers BEFORE a0.step.
        uint4 nw1[4];
        #pragma unroll
        for (ushort k = 0; k < 4; ++k) nw1[k] = wp1[k][go];

        float x[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = px[rr[i] + (uint)g];

        // 2. Run NAX MMA on half 0 (bank 0).
        a0.step(in + (size_t)g * NK, sa0, K, (int)cnt, x, one, one);

        // 3. Accumulate 2 inline injection rows while `in + g * NK` is L1-hot.
        //    Sum int32 across both halves (hk=0,1) BEFORE float FMA so result is bit-identical to I8Acc.
        if (tok_v) {
            int acc0 = 0, acc1 = 0;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint4 xv = xi[go + q];
                acc0 += q4_dot_i8_u4(xv, wi0[go + q]);
                acc1 += q4_dot_i8_u4(xv, wi1[go + q]);
            }
            acc0 += simd_shuffle_xor(acc0, 1);
            acc1 += simd_shuffle_xor(acc1, 1);
            if (hk == 0u) {
                const float xsc = px[tok_i * (uint)NG + (uint)g];
                inj_f0 = fma(float(acc0), xsc, inj_f0);
                inj_f1 = fma(float(acc1), xsc, inj_f1);
            }
        }

        // 4. Commit W(g, half 1) into bank 1 and sync ONCE.
        #pragma unroll
        for (ushort k = 0; k < 4; ++k) dst1[k * 128] = nw1[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Prefetch W(g + 1, half 0) into registers BEFORE a1.step.
        uint4 nw0[4];
        if (more) {
            const size_t go_n = (size_t)next * 8u;
            #pragma unroll
            for (ushort k = 0; k < 4; ++k) nw0[k] = wp0[k][go_n];
        }

        // 6. Run NAX MMA on half 1 (bank 1).
        a1.step(in + (size_t)g * NK, sa1, K, (int)cnt, x, one, one);

        // 7. Commit W(g + 1, half 0) into bank 0 and sync ONCE.
        if (more) {
            #pragma unroll
            for (ushort k = 0; k < 4; ++k) dst0[k * 128] = nw0[k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Write 2 injection gates (already exact int32-merged per g on hk==0).
    if (hk == 0u && tok_v) {
        const size_t t = (size_t)(t0 + tok_i);
        inj[t * 4u + tg.x * 2u + 0u] = inj_f0 * (sw[r_inj0] * 0.25f);
        inj[t * 4u + tg.x * 2u + 1u] = inj_f1 * (sw[r_inj1] * 0.25f);
    }

    // Fused SiLU + per-128 INT8 Quant epilogue reusing 16 KiB shmem as shLo[32][128].
    const uint col = a0.col;
    const float4 sw00 = *(device const packed_float4 *)(sw + n0 + col)       * 0.25f;
    const float4 sw01 = *(device const packed_float4 *)(sw + n0 + col + 32u) * 0.25f;
    const float4 sw10 = *(device const packed_float4 *)(sw + n0 + col + 64u) * 0.25f;
    const float4 sw11 = *(device const packed_float4 *)(sw + n0 + col + 96u) * 0.25f;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *shLo = (threadgroup float *)shmem;
    const uint sg   = (uint)tid >> 5;
    const uint lane = (uint)tid & 31u;

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint base_r = pass * 32u;
        if (base_r >= cnt) break;

        #pragma unroll
        for (ushort r = 0; r < 4; ++r) {
            const uint row = a0.row[r];
            if (row >= base_r && row < base_r + 32u && row < cnt) {
                const ushort q = (r & 1) + 4 * (r >> 1);
                threadgroup float *dst_r = shLo + (row - base_r) * 128u + col;
                const float4 v00 = a0.f[q]     * sw00;
                const float4 v01 = a0.f[q + 2] * sw01;
                const float4 v10 = a1.f[q]     * sw10;
                const float4 v11 = a1.f[q + 2] * sw11;
                *(threadgroup float4 *)(dst_r +  0u) = float4(half4(v00 / (1.0f + exp(-v00))));
                *(threadgroup float4 *)(dst_r + 32u) = float4(half4(v01 / (1.0f + exp(-v01))));
                *(threadgroup float4 *)(dst_r + 64u) = float4(half4(v10 / (1.0f + exp(-v10))));
                *(threadgroup float4 *)(dst_r + 96u) = float4(half4(v11 / (1.0f + exp(-v11))));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            const uint lr = sg * 8u + u;
            if (base_r + lr < cnt) {
                const size_t t = (size_t)(t0 + base_r + lr);
                const float4 v = *(threadgroup const float4 *)(shLo + lr * 128u + lane * 4u);
                const float4 av = abs(v);
                const float m = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
                const float inv = m > 1e-20f ? 127.0f / m : 0.0f;
                lq[t * 64u + tg.x * 32u + lane] = char4(rint(v * inv));
                if (lane == 0u) ls[t * 2u + tg.x] = m / 127.0f;
            }
        }
        if (pass == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// Q4H_PF_MHC_FAST=1 (Q4H_MHC1_MASK bit 4):
// Software-Pipelined Lossless mHC Up + Mix (reads FP16 `xn`)
//   - Overlaps all 4 weight bank loads (2 K-groups x 2 stream pairs) with NAX MMA
//     and eliminates the trailing barrier after the last MMA.
//   - Grid:        (64, ceil(T / 64), 1)
//   - Threadgroup: (128, 1, 1)
//   - TGP memory:  16,384 B
// ----------------------------------------------------------------------------
static inline void q4_hc_up_pipelined_mma(
    device int8_t       *in,
    device const uint4  *W,
    device const float  *sx,
    uint                 t0,
    uint                 d0,
    uint                 cnt,
    ushort               tid,
    threadgroup char    *shmem,
    thread I8Acc<64, 128> &a,
    thread I8Acc<64, 128> &b)
{
    constexpr int NK     = 128;
    constexpr int K      = 256;
    constexpr int BANK_B = 64 * NK; // 8,192 B

    threadgroup int8_t *sa0  = (threadgroup int8_t *)shmem;
    threadgroup int8_t *sa1  = (threadgroup int8_t *)(shmem + BANK_B);
    threadgroup uint4  *dst0 = (threadgroup uint4  *)shmem + tid;
    threadgroup uint4  *dst1 = (threadgroup uint4  *)(shmem + BANK_B) + tid;

    // Precompute W pointers for streams {0,1} (rows 0..63); streams {2,3} are at constant +65536 uint4s.
    device const uint4 *wp[4];
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) {
        const ushort i = tid + k * 128;
        const uint r   = (uint)(i >> 3);
        const uint c8  = (uint)(i & 7);
        wp[k] = W + (size_t)((r >> 5) * 2048u + d0 + (r & 31u)) * 16u + c8;
    }

    a.init();
    b.init();
    const float4 one = 1.0f;

    float sx0[4], sx1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t base = (size_t)(t0 + min(a.row[i], cnt - 1u)) * 2u;
        sx0[i] = sx[base + 0u];
        sx1[i] = sx[base + 1u];
    }

    // Phase 0: load (g=0, streams 0..1) -> bank0
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) dst0[k * 128] = wp[k][0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: prefetch (g=0, streams 2..3), run a(g=0), commit -> bank1
    uint4 nw[4];
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) nw[k] = wp[k][65536u];
    a.step(in, sa0, K, (int)cnt, sx0, one, one);
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) dst1[k * 128] = nw[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: prefetch (g=1, streams 0..1), run b(g=0), commit -> bank0
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) nw[k] = wp[k][8u];
    b.step(in, sa1, K, (int)cnt, sx0, one, one);
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) dst0[k * 128] = nw[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: prefetch (g=1, streams 2..3), run a(g=1), commit -> bank1
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) nw[k] = wp[k][65536u + 8u];
    a.step(in + NK, sa0, K, (int)cnt, sx1, one, one);
    #pragma unroll
    for (ushort k = 0; k < 4; ++k) dst1[k * 128] = nw[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4: run b(g=1) — no trailing barrier needed.
    b.step(in + NK, sa1, K, (int)cnt, sx1, one, one);
}

kernel void hc_i8_up_mix_fast(
    device int8_t       *X      [[buffer(0)]], // lq [T, 256]
    device const uint4  *W      [[buffer(1)]], // w_up_q8 [8192, 16] uint4
    device const float  *sx     [[buffer(2)]], // ls [T, 2]
    device const float  *sw     [[buffer(3)]], // w_up_sc [8192]
    device const half   *xn     [[buffer(4)]], // [T, 8192] half
    device float        *cur    [[buffer(5)]], // [T, 2048] float
    constant uint       &T      [[buffer(6)]],
    threadgroup char    *shmem  [[threadgroup(0)]],
    uint2                tg     [[threadgroup_position_in_grid]],
    ushort               tid    [[thread_index_in_threadgroup]])
{
    const uint t0 = tg.y * 64u, d0 = tg.x * 32u;
    if (t0 >= T) return;
    const uint cnt = min(64u, T - t0);

    I8Acc<64, 128> a, b;
    q4_hc_up_pipelined_mma(X + (size_t)t0 * 256u, W, sx, t0, d0, cnt, tid, shmem, a, b);

    const uint d = d0 + a.col;
    float4 s[4];
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) s[h] = *(device const packed_float4 *)(sw + h * 2048u + d);

    #pragma unroll
    for (ushort r = 0; r < 4; ++r) {
        if (a.row[r] < cnt) {
            const size_t t = (size_t)(t0 + a.row[r]);
            const ushort q = (r & 1) + 4 * (r >> 1);
            device const half *x = xn + t * 8192u + d;
            const float4 g0 = a.f[q]     * s[0];
            const float4 g1 = a.f[q + 2] * s[1];
            const float4 g2 = b.f[q]     * s[2];
            const float4 g3 = b.f[q + 2] * s[3];
            float4 acc = float4(*(device const half4 *)(x +    0u)) / (1.0f + exp(-g0));
            acc       += float4(*(device const half4 *)(x + 2048u)) / (1.0f + exp(-g1));
            acc       += float4(*(device const half4 *)(x + 4096u)) / (1.0f + exp(-g2));
            acc       += float4(*(device const half4 *)(x + 6144u)) / (1.0f + exp(-g3));
            *(device float4 *)(cur + t * 2048u + d) = acc * 0.25f;
        }
    }
}

#endif // Q4_I8_DENSE && !Q4_V026_EXACT4_PREFILL_I8_DEFINED

)Q4I8";
