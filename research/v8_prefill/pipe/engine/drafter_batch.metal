// Batched GPU DFlash2 Drafter kernels (A3: 5-layer drafter + batched LM head + GPU top-16 across B = 1..8 slots).
// Specialized at compile time via `#define T 16` / `32` / `64` (T = 16 for B<=2, T = 32 for B<=4, T = 64 for B<=8).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define T 64

inline float silu_f(float x) { return x / (1.0f + exp(-x)); }

// 1a. Universal 4-bit global-LUT tile-major [M/32][K/64][64][16] x [K][T] fp16 -> [M][T] fp32 (channel-major).
// Grid: (M / 32) threadgroups x 128 threads.
kernel void df_lut4_f16_cm(
    device const uchar *w4 [[buffer(0)]],
    device const half *x16 [[buffer(1)]],
    device const float *scale [[buffer(2)]],
    device const float *lut [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant uint &M [[buffer(5)]],
    constant uint &K [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TM = 32, KS = 64;
    threadgroup half W[2 * KS * TM] __attribute__((aligned(16)));
    threadgroup half PAL[16];
    threadgroup half2 PAL2[256];

    if (tid < 16) PAL[tid] = half(lut[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256; i += 128) {
        PAL2[i] = half2(PAL[i & 15u], PAL[i >> 4u]);
    }

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA0(W, dextents<int32_t, 2>(TM, KS));
    constexpr auto d = matmul2d_descriptor(TM, T, KS, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cF = op.template get_destination_cooperative_tensor<decltype(tA0), tensor<device half, dextents<int32_t, 2>, tensor_inline>, float>();
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) if (cF.is_valid_element(i)) cF[i] = 0.0f;

    uint kt_n = K / KS;
    device const uchar *row_base = w4 + size_t(tg) * size_t(kt_n) * 1024ul;
    uint c_loc = tid >> 1u, hr = tid & 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint2 pk = *(device const uint2 *)(row_base + tid * 8u);
        threadgroup half2 *dst = (threadgroup half2 *)(W + c_loc * TM + hr * 16u);
        dst[0] = PAL2[pk.x & 0xffu];
        dst[1] = PAL2[(pk.x >> 8u) & 0xffu];
        dst[2] = PAL2[(pk.x >> 16u) & 0xffu];
        dst[3] = PAL2[(pk.x >> 24u) & 0xffu];
        dst[4] = PAL2[pk.y & 0xffu];
        dst[5] = PAL2[(pk.y >> 8u) & 0xffu];
        dst[6] = PAL2[(pk.y >> 16u) & 0xffu];
        dst[7] = PAL2[(pk.y >> 24u) & 0xffu];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0; kt < kt_n; kt++) {
        uint k0 = kt * KS;
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tAc(W + (kt & 1u) * (KS * TM), dextents<int32_t, 2>(TM, KS));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half *)x16 + k0 * T, dextents<int32_t, 2>(T, KS));
        op.run(tAc, tB, cF);
        if (kt + 1u < kt_n) {
            uint2 pk = *(device const uint2 *)(row_base + size_t(kt + 1u) * 1024ul + tid * 8u);
            threadgroup half2 *dst = (threadgroup half2 *)(W + ((kt + 1u) & 1u) * (KS * TM) + c_loc * TM + hr * 16u);
            dst[0] = PAL2[pk.x & 0xffu];
            dst[1] = PAL2[(pk.x >> 8u) & 0xffu];
            dst[2] = PAL2[(pk.x >> 16u) & 0xffu];
            dst[3] = PAL2[(pk.x >> 24u) & 0xffu];
            dst[4] = PAL2[pk.y & 0xffu];
            dst[5] = PAL2[(pk.y >> 8u) & 0xffu];
            dst[6] = PAL2[(pk.y >> 16u) & 0xffu];
            dst[7] = PAL2[(pk.y >> 24u) & 0xffu];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (!cF.is_valid_element(i)) continue;
        auto ix = cF.get_multidimensional_index(i);
        uint t = ix[0], r = tg * TM + ix[1];
        out[size_t(r) * T + t] = cF[i] * scale[r];
    }
}

// 1b. Row-major fp16 variant for batched LM head ([V][K] x [K][T] -> [T][V] fp16).
// Grid: (V / 32) threadgroups x 128 threads.
kernel void df_lut4_f16_rm(
    device const uchar *w4 [[buffer(0)]],
    device const half *x16 [[buffer(1)]],
    device const float *scale [[buffer(2)]],
    device const float *lut [[buffer(3)]],
    device half *out [[buffer(4)]],
    constant uint &V [[buffer(5)]],
    constant uint &K [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TM = 32, KS = 64;
    threadgroup half W[2 * KS * TM] __attribute__((aligned(16)));
    threadgroup half PAL[16];
    threadgroup half2 PAL2[256];

    if (tid < 16) PAL[tid] = half(lut[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256; i += 128) {
        PAL2[i] = half2(PAL[i & 15u], PAL[i >> 4u]);
    }

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA0(W, dextents<int32_t, 2>(TM, KS));
    constexpr auto d = matmul2d_descriptor(TM, T, KS, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cF = op.template get_destination_cooperative_tensor<decltype(tA0), tensor<device half, dextents<int32_t, 2>, tensor_inline>, float>();
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) if (cF.is_valid_element(i)) cF[i] = 0.0f;

    uint kt_n = K / KS;
    device const uchar *row_base = w4 + size_t(tg) * size_t(kt_n) * 1024ul;
    uint c_loc = tid >> 1u, hr = tid & 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint2 pk = *(device const uint2 *)(row_base + tid * 8u);
        threadgroup half2 *dst = (threadgroup half2 *)(W + c_loc * TM + hr * 16u);
        dst[0] = PAL2[pk.x & 0xffu];
        dst[1] = PAL2[(pk.x >> 8u) & 0xffu];
        dst[2] = PAL2[(pk.x >> 16u) & 0xffu];
        dst[3] = PAL2[(pk.x >> 24u) & 0xffu];
        dst[4] = PAL2[pk.y & 0xffu];
        dst[5] = PAL2[(pk.y >> 8u) & 0xffu];
        dst[6] = PAL2[(pk.y >> 16u) & 0xffu];
        dst[7] = PAL2[(pk.y >> 24u) & 0xffu];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0; kt < kt_n; kt++) {
        uint k0 = kt * KS;
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tAc(W + (kt & 1u) * (KS * TM), dextents<int32_t, 2>(TM, KS));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half *)x16 + k0 * T, dextents<int32_t, 2>(T, KS));
        op.run(tAc, tB, cF);
        if (kt + 1u < kt_n) {
            uint2 pk = *(device const uint2 *)(row_base + size_t(kt + 1u) * 1024ul + tid * 8u);
            threadgroup half2 *dst = (threadgroup half2 *)(W + ((kt + 1u) & 1u) * (KS * TM) + c_loc * TM + hr * 16u);
            dst[0] = PAL2[pk.x & 0xffu];
            dst[1] = PAL2[(pk.x >> 8u) & 0xffu];
            dst[2] = PAL2[(pk.x >> 16u) & 0xffu];
            dst[3] = PAL2[(pk.x >> 24u) & 0xffu];
            dst[4] = PAL2[pk.y & 0xffu];
            dst[5] = PAL2[(pk.y >> 8u) & 0xffu];
            dst[6] = PAL2[(pk.y >> 16u) & 0xffu];
            dst[7] = PAL2[(pk.y >> 24u) & 0xffu];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (!cF.is_valid_element(i)) continue;
        auto ix = cF.get_multidimensional_index(i);
        uint t = ix[0], v = tg * TM + ix[1];
        out[size_t(t) * size_t(V) + size_t(v)] = half(cF[i] * scale[v]);
    }
}

// 2. INT8 row-major dense GEMM for conv kernel_projection ([1280][5120] int8 x [5120][T] fp16 -> [1280][T] fp32).
// Grid: (M / 32) threadgroups x 128 threads.
kernel void df_dense_i8_f16(
    device const int8_t *w8 [[buffer(0)]],
    device const half *x16 [[buffer(1)]],
    device const float *scale [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &M [[buffer(4)]],
    constant uint &K [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TM = 32, KS = 64;
    threadgroup half W[2 * TM * KS] __attribute__((aligned(16)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA0(W, dextents<int32_t, 2>(KS, TM));
    constexpr auto d = matmul2d_descriptor(TM, T, KS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cF = op.template get_destination_cooperative_tensor<decltype(tA0), tensor<device half, dextents<int32_t, 2>, tensor_inline>, float>();
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) if (cF.is_valid_element(i)) cF[i] = 0.0f;

    uint kt_n = K / KS;
    uint r0 = tg * TM;
    // 128 threads load 32x64 = 2048 int8s -> 16 int8s per thread (4 threads per row, 16 cols each)
    uint rl = tid >> 2u, cg = (tid & 3u) * 16u;

    {
        device const int8_t *src = w8 + size_t(r0 + rl) * size_t(K) + cg;
        threadgroup half *dst = W + rl * KS + cg;
        for (uint j = 0; j < 16; j++) dst[j] = half(src[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0; kt < kt_n; kt++) {
        uint k0 = kt * KS;
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tAc(W + (kt & 1u) * (TM * KS), dextents<int32_t, 2>(KS, TM));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half *)x16 + k0 * T, dextents<int32_t, 2>(T, KS));
        op.run(tAc, tB, cF);
        if (kt + 1u < kt_n) {
            uint k1 = (kt + 1u) * KS;
            device const int8_t *src = w8 + size_t(r0 + rl) * size_t(K) + k1 + cg;
            threadgroup half *dst = W + ((kt + 1u) & 1u) * (TM * KS) + rl * KS + cg;
            for (uint j = 0; j < 16; j++) dst[j] = half(src[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (!cF.is_valid_element(i)) continue;
        auto ix = cF.get_multidimensional_index(i);
        uint t = ix[0], r = r0 + ix[1];
        out[size_t(r) * T + t] = cF[i] * scale[r];
    }
}

// 3. Small FP16 dense GEMM for selector hidden_projection ([256][5120] fp16 x [5120][T] fp16 -> [T][256] fp32).
// Grid: (M / 32) threadgroups x 128 threads.
kernel void df_dense_f16_rm(
    device const half *w16 [[buffer(0)]],
    device const half *x16 [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &M [[buffer(3)]],
    constant uint &K [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]]
) {
    constexpr uint TM = 32;
    uint r0 = tg * TM;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half *)w16 + size_t(r0) * size_t(K), dextents<int32_t, 2>(int(K), TM));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half *)x16, dextents<int32_t, 2>(T, int(K)));
    constexpr auto d = matmul2d_descriptor(TM, T, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cF = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cF);
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (!cF.is_valid_element(i)) continue;
        auto ix = cF.get_multidimensional_index(i);
        uint t = ix[0], r = r0 + ix[1];
        out[size_t(t) * size_t(M) + r] = cF[i];
    }
}

// 4. RMSNorm over C channels for each token t in 0..T-1, with optional mask_scale on (t % 8) != 0.
// Grid: (T) threadgroups x 256 threads.
kernel void df_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *o32 [[buffer(2)]],
    device half *o16 [[buffer(3)]],
    constant uint &C [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    constant float &mask_scale [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float part[8];
    float s = 0.0f;
    for (uint c = tid; c < C; c += 256) {
        float v = x[c * T + t];
        s += v * v;
    }
    s = simd_sum(s);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8; i++) tot += part[i];
    float mul = rsqrt(tot / float(C) + eps) * (((t & 7u) != 0u) ? mask_scale : 1.0f);
    for (uint c = tid; c < C; c += 256) {
        float v = x[c * T + t] * mul * w[c];
        o32[c * T + t] = v;
        o16[c * T + t] = half(v);
    }
}

// 5. Dynamic 2-tap grouped conv inside each slot's 8-row block (zero cross-slot leak).
// side=0 writes o16[C][T]; side=1 adds into residual h[C][T].
// Grid: (C / 256, B) threadgroups x 256 threads.
kernel void df_grouped_conv(
    device const float *x [[buffer(0)]],
    device const float *dyn [[buffer(1)]],
    device const float *base [[buffer(2)]],
    device float *resid [[buffer(3)]],
    device half *o16 [[buffer(4)]],
    constant uint &C [[buffer(5)]],
    constant uint &side [[buffer(6)]],
    constant uint &add_resid [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tg.x * 256u + tid;
    if (c >= C) return;
    uint b = tg.y;
    uint row0 = b * 8u;
    uint g = c >> 4u; // conv_group_size = 16
    uint groups = C >> 4u;
    uint d0_ch = (side * 2u + 0u) * groups + g;
    uint d1_ch = (side * 2u + 1u) * groups + g;
    float b0 = base[(side * 2u + 0u) * C + c];
    float b1 = base[(side * 2u + 1u) * C + c];

    float prev = 0.0f;
    for (uint t = 0; t < 8u; t++) {
        uint row = row0 + t;
        float cur = x[c * T + row];
        float c0 = b0 + dyn[d0_ch * T + row];
        float c1 = b1 + dyn[d1_ch * T + row];
        float y = c0 * cur + c1 * prev;
        prev = cur;
        if (add_resid != 0u) {
            resid[c * T + row] += y;
        } else {
            o16[c * T + row] = half(y);
        }
    }
}

// 6. Write newly computed context K/V rows into per-slot GPU ring buffers (W = 2048).
// Applies k_norm + NeoX half-split RoPE (head_dim = 128) at each row's absolute position.
// Grid: (8 KV heads, n_rows) threadgroups x 128 threads.
kernel void df_ctx_kv_write(
    device const float *k_raw [[buffer(0)]],
    device const float *v_raw [[buffer(1)]],
    device const float *k_norm [[buffer(2)]],
    device const float *rope_cs [[buffer(3)]], // [Lmax][64][2] (cos, sin) for head_dim=128 (64 pairs)
    device const int *row_sids [[buffer(4)]],
    device const int *row_pos [[buffer(5)]],
    device half *k_ring [[buffer(6)]],         // [maxSlots][5][2048][8][128]
    device half *v_ring [[buffer(7)]],         // [maxSlots][5][2048][8][128]
    device int *slot_pos [[buffer(8)]],        // [maxSlots][2048]
    constant uint &layer [[buffer(9)]],
    constant float &eps [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float part[4], kb[128];
    uint kh = tg.x, r = tg.y;
    int sid = row_sids[r];
    int pos = row_pos[r];
    if (sid < 0 || pos < 0) return;

    float kv = k_raw[(kh * 128u + d) * T + r];
    float vv = v_raw[(kh * 128u + d) * T + r];

    float s = simd_sum(kv * kv);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((part[0] + part[1] + part[2] + part[3]) / 128.0f + eps);
    kb[d] = kv * inv_rms * k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pd = d & 63u;
    float cs_c = rope_cs[(size_t(pos) * 64ul + pd) * 2ul];
    float cs_s = rope_cs[(size_t(pos) * 64ul + pd) * 2ul + 1ul];
    float rot = (d < 64u) ? -kb[d + 64u] : kb[d - 64u];
    float k_rot = kb[d] * cs_c + rot * cs_s;

    uint ring_s = uint(pos) & 2047u;
    size_t dst = (((size_t(sid) * 5ul + size_t(layer)) * 2048ul + ring_s) * 8ul + kh) * 128ul + d;
    k_ring[dst] = half(k_rot);
    v_ring[dst] = half(vv);
    if (layer == 0u && kh == 0u && d == 0u) {
        slot_pos[size_t(sid) * 2048ul + ring_s] = pos;
    }
}

// 7. Query-block Q/K RMSNorm + NeoX RoPE (head_dim=128) and V pack for B * 8 query rows.
// Grid: (48 = 32 Q + 8 K + 8 V heads, B * 8 rows) threadgroups x 128 threads.
kernel void df_qkv_rope(
    device const float *q_raw [[buffer(0)]],
    device const float *k_raw [[buffer(1)]],
    device const float *v_raw [[buffer(2)]],
    device const float *q_norm [[buffer(3)]],
    device const float *k_norm [[buffer(4)]],
    device const float *rope_cs [[buffer(5)]],
    device const int *p0s [[buffer(6)]],
    device float *q_blk [[buffer(7)]],  // [B][8][32][128] fp32
    device half *k_blk [[buffer(8)]],   // [B][8][8][128] fp16
    device half *v_blk [[buffer(9)]],   // [B][8][8][128] fp16
    constant float &eps [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float part[4], buf[128];
    uint h = tg.x, row = tg.y;
    uint b = row >> 3u, t = row & 7u;
    if (h >= 40u) {
        uint vh = h - 40u;
        v_blk[((b * 8u + t) * 8u + vh) * 128u + d] = half(v_raw[(vh * 128u + d) * T + row]);
        return;
    }
    bool is_q = (h < 32u);
    uint lh = is_q ? h : (h - 32u);
    float val = is_q ? q_raw[(lh * 128u + d) * T + row] : k_raw[(lh * 128u + d) * T + row];

    float s = simd_sum(val * val);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((part[0] + part[1] + part[2] + part[3]) / 128.0f + eps);
    buf[d] = val * inv_rms * (is_q ? q_norm[d] : k_norm[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = uint(p0s[b]) + t;
    uint pd = d & 63u;
    float cs_c = rope_cs[(size_t(pos) * 64ul + pd) * 2ul];
    float cs_s = rope_cs[(size_t(pos) * 64ul + pd) * 2ul + 1ul];
    float rot = (d < 64u) ? -buf[d + 64u] : buf[d - 64u];
    float out = buf[d] * cs_c + rot * cs_s;

    if (is_q) {
        q_blk[((b * 8u + t) * 32u + lh) * 128u + d] = out;
    } else {
        k_blk[((b * 8u + t) * 8u + lh) * 128u + d] = half(out);
    }
}

// 8. Batched 3D-grid non-causal sliding-window attention (W=2048, 32Q/8KV, head_dim=128) across ALL B slots.
// Grid: (32 Q heads, 8 block rows, B slots) threadgroups x 128 threads.
kernel void df_flash_attn_batch(
    device const float *q_blk [[buffer(0)]],
    device const half *k_blk [[buffer(1)]],
    device const half *v_blk [[buffer(2)]],
    device const half *k_ring [[buffer(3)]],
    device const half *v_ring [[buffer(4)]],
    device const int *slot_pos [[buffer(5)]],
    device const int *slot_ids [[buffer(6)]],
    device const int *p0s [[buffer(7)]],
    device const int *ring_lens [[buffer(8)]], // active scan length per slot (<= 2048)
    device half *out16 [[buffer(9)]],          // [4096][T] fp16
    constant uint &layer [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float part[4];
    uint qh = tg.x, qt = tg.y, b = tg.z;
    uint kh = qh >> 2u; // 32 / 8 = 4 GQA
    int sid = slot_ids[b];
    int qpos = p0s[b] + int(qt);
    int rlen = ring_lens[b];
    float qv = q_blk[((b * 8u + qt) * 32u + qh) * 128u + d] * rsqrt(128.0f);

    float mx = -INFINITY, den = 0.0f, acc = 0.0f;
    device const int *sp = slot_pos + size_t(sid) * 2048ul;
    size_t rbase = (size_t(sid) * 5ul + size_t(layer)) * 2048ul;

    // 1. Scan active ring entries (|qpos - kp| < 2048)
    for (int s = 0; s < rlen; s++) {
        int kp = sp[s];
        if (kp < 0 || abs(qpos - kp) >= 2048) continue;
        size_t off = ((rbase + size_t(s)) * 8ul + kh) * 128ul + d;
        float kv = float(k_ring[off]);
        float vv = float(v_ring[off]);
        float dot = simd_sum(qv * kv);
        if (sl == 0) part[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = part[0] + part[1] + part[2] + part[3];
        float nmx = max(mx, sc);
        float a = (mx == -INFINITY) ? 0.0f : exp(mx - nmx);
        float p = exp(sc - nmx);
        acc = acc * a + p * vv;
        den = den * a + p;
        mx = nmx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Scan the 8 block keys/values (always visible, non-causal)
    for (uint kt = 0; kt < 8u; kt++) {
        size_t off = ((size_t(b) * 8ul + kt) * 8ul + kh) * 128ul + d;
        float kv = float(k_blk[off]);
        float vv = float(v_blk[off]);
        float dot = simd_sum(qv * kv);
        if (sl == 0) part[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = part[0] + part[1] + part[2] + part[3];
        float nmx = max(mx, sc);
        float a = (mx == -INFINITY) ? 0.0f : exp(mx - nmx);
        float p = exp(sc - nmx);
        acc = acc * a + p * vv;
        den = den * a + p;
        mx = nmx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint row = b * 8u + qt;
    out16[(qh * 128u + d) * T + row] = half(acc / den);
}

// 9. SwiGLU: o16 = half(silu(gate) * up)
kernel void df_swiglu(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device half *o16 [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    o16[i] = half(silu_f(gate[i]) * up[i]);
}

// 10. Exact GPU Top-16 over [B*7][V] fp16 logits (rows b*8 + 1..7) -> vals[B*7][16] fp32, ids[B*7][16] int32.
// Grid: (B * 7) threadgroups x 256 threads.
kernel void df_topk16(
    device const half *logits [[buffer(0)]],
    device float *out_vals [[buffer(1)]],
    device int *out_ids [[buffer(2)]],
    constant uint &V [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint b = tg / 7u;
    uint t_in = (tg % 7u) + 1u;
    uint row = b * 8u + t_in;
    device const half *lg = logits + size_t(row) * size_t(V);

    // Local sorted top-16 per thread (single coalesced scan over V)
    float lv[16];
    int li[16];
    for (int i = 0; i < 16; i++) { lv[i] = -INFINITY; li[i] = -1; }
    float lmin = -INFINITY;

    for (uint v = tid; v < V; v += 256u) {
        float x = float(lg[v]);
        if (x > lmin) {
            int pos = 15;
            while (pos > 0 && x > lv[pos - 1]) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                pos--;
            }
            lv[pos] = x;
            li[pos] = int(v);
            lmin = lv[15];
        }
    }

    // Merge 256 threads' sorted lists to extract exact global top-16 in 16 quick reductions
    threadgroup float sg_val[8];
    threadgroup int sg_id[8];
    threadgroup int sg_tid[8];
    threadgroup int win_tid_tg;
    int ptr = 0;

    for (int k = 0; k < 16; k++) {
        float cv = (ptr < 16) ? lv[ptr] : -INFINITY;
        int ci = (ptr < 16) ? li[ptr] : -1;
        int ct = int(tid);

        // Simdgroup argmax (value desc, id asc tiebreak)
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(cv, off);
            int oi = simd_shuffle_xor(ci, off);
            int ot = simd_shuffle_xor(ct, off);
            if (ov > cv || (ov == cv && oi >= 0 && (ci < 0 || oi < ci))) {
                cv = ov; ci = oi; ct = ot;
            }
        }
        if (sl == 0) { sg_val[sg] = cv; sg_id[sg] = ci; sg_tid[sg] = ct; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = sg_val[0]; int bi = sg_id[0]; int bt = sg_tid[0];
            for (int s = 1; s < 8; s++) {
                if (sg_val[s] > bv || (sg_val[s] == bv && sg_id[s] >= 0 && (bi < 0 || sg_id[s] < bi))) {
                    bv = sg_val[s]; bi = sg_id[s]; bt = sg_tid[s];
                }
            }
            out_vals[tg * 16u + uint(k)] = bv;
            out_ids[tg * 16u + uint(k)] = bi;
            win_tid_tg = bt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == win_tid_tg) ptr++;
    }
}
