// Arch 3A TP2 v2 Metal 4.1 kernels:
//   - Parameterized T_VAL = 8 or 16
//   - Variable low-rank R_LR (0, 64, 96, 192) for both base and super-adapter (sa_p64)
//   - Full tree verify: anc[16] bitmask in dec_attn_r4_tp2_T, tap_idx in gdn_convT_tree,
//     exact single-pass tree GDN recurrence gdn_recT_tree + gdn_commit_path + attn_compact_kv
//   - Real Metal 4.1 VQ3 2x64+pcs 6-bit packed GPU FFN slice (vq2x64_mmT) for simultaneous ANE_6K || GPU_2K/3K
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef T_VAL
#define T_VAL 8
#endif
constant uint T = T_VAL;
constant uint HID = 5120;

inline float silu_f(float x) { return 0.5f * x * (1.0f + tanh(0.5f * x)); }

// ---- 1. Optional 3-way residual add + RMSNorm (C=5120, T) ----------------------------------------------------------
kernel void rmsnormT(device half *x [[buffer(0)]],
                     device const half *r0 [[buffer(1)]],
                     device const half *r1 [[buffer(2)]],
                     device const float *w [[buffer(3)]],
                     device float *h32 [[buffer(4)]],
                     device half *h16 [[buffer(5)]],
                     constant uint &add_res [[buffer(6)]],
                     constant float &eps [[buffer(7)]],
                     uint t [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sl [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    float s = 0.0f;
    for (uint c = tid; c < HID; c += 256) {
        uint idx = c * T + t;
        float v = float(x[idx]);
        if (add_res) {
            v += float(r0[idx]) + float(r1[idx]);
            x[idx] = half(v);
        }
        s += v * v;
    }
    s = simd_sum(s);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8; i++) tot += part[i];
    float inv = rsqrt(tot / float(HID) + eps);
    for (uint c = tid; c < HID; c += 256) {
        uint idx = c * T + t;
        float v = float(x[idx]) * inv * w[c];
        h32[idx] = v;
        h16[idx] = half(v);
    }
}

// ---- 2. Block-Hadamard 1024 rotation: [C][T] -----------------------------------------------------------------------
kernel void fwht1024_T(device const float *x [[buffer(0)]],
                       device const float *signs [[buffer(1)]],
                       device half *y [[buffer(2)]],
                       uint2 g [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[1024];
    uint b = g.x, t = g.y;
    uint c0 = b * 1024;
    for (uint i = tid; i < 1024; i += 512) v[i] = x[(c0 + i) * T + t] * signs[c0 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < 1024; h <<= 1) {
        uint i = (tid / h) * 2 * h + (tid % h), j = i + h;
        float a = v[i], c = v[j];
        v[i] = a + c;
        v[j] = a - c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < 1024; i += 512) y[(c0 + i) * T + t] = half(v[i] * 0.03125f);
}

#if T_VAL < 64
// ---- 2b. Fast 1-barrier coalesced half4/float4 Kronecker H32xH32 decode kernels (T=8: 10 TGs, T=16: 20 TGs) --------
kernel void rms_fwht_dec4(device const half *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device const float *signs [[buffer(2)]],
                          constant float *inv [[buffer(3)]],
                          device half *hrot [[buffer(4)]],
                          device half *h16 [[buffer(5)]],
                          constant uint &wh16 [[buffer(6)]],
                          uint2 g [[threadgroup_position_in_grid]],
                          uint sl [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 v[32 * 32];
    uint b = g.x, t0 = g.y * 4u;
    float4 r = float4(inv[t0], inv[t0 + 1u], inv[t0 + 2u], inv[t0 + 3u]);
    for (uint k = 0; k < 4u; k++) {
        uint row_blk = sg + k * 8u, idx = row_blk * 32u + sl;
        uint c = b * 1024u + idx, off = c * T + t0;
        float4 val = float4(*(device const half4 *)(x + off)) * r * w[c];
        if (wh16) *(device half4 *)(h16 + off) = half4(val);
        val *= signs[c];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 o = simd_shuffle_xor(val, m);
            val = (sl & m) ? (o - val) : (val + o);
        }
        v[row_blk * 32u + sl] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 4u; k++) {
        uint col = sg + k * 8u;
        float4 val = v[sl * 32u + col];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 o = simd_shuffle_xor(val, m);
            val = (sl & m) ? (o - val) : (val + o);
        }
        *(device half4 *)(hrot + (b * 1024u + sl * 32u + col) * T + t0) = half4(val * 0.03125f);
    }
}

kernel void fwht_kron_dec4(device const float *x [[buffer(0)]],
                           device const float *signs [[buffer(1)]],
                           device half *y [[buffer(2)]],
                           uint2 g [[threadgroup_position_in_grid]],
                           uint sl [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 v[32 * 32];
    uint b = g.x, t0 = g.y * 4u;
    for (uint k = 0; k < 4u; k++) {
        uint row_blk = sg + k * 8u, idx = row_blk * 32u + sl;
        uint c = b * 1024u + idx;
        float4 val = *(device const float4 *)(x + c * T + t0) * signs[c];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 o = simd_shuffle_xor(val, m);
            val = (sl & m) ? (o - val) : (val + o);
        }
        v[row_blk * 32u + sl] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 4u; k++) {
        uint col = sg + k * 8u;
        float4 val = v[sl * 32u + col];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 o = simd_shuffle_xor(val, m);
            val = (sl & m) ? (o - val) : (val + o);
        }
        *(device half4 *)(y + (b * 1024u + sl * 32u + col) * T + t0) = half4(val * 0.03125f);
    }
}

// Fused gdn_normT + 1-barrier Kronecker H32xH32 FWHT: grid (3, T_VAL, 1) x 256 threads (each sg owns one 128-dim head!)
kernel void gdn_norm_fwht_dec(device const float *O [[buffer(0)]],
                              device const float *z [[buffer(1)]],
                              device const float *nw [[buffer(2)]],
                              device const float *signs [[buffer(3)]],
                              device half *orot [[buffer(4)]],
                              constant float &eps [[buffer(5)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              uint sl [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float v[32 * 32];
    uint b = g.x, t = g.y;
    uint h = b * 8u + sg;
    float ov[4], ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 4u; k++) {
        float x = O[(h * T + t) * 128u + k * 32u + sl];
        ov[k] = x;
        ss += x * x;
    }
    float r = rsqrt(simd_sum(ss) / 128.0f + eps);
    #pragma unroll
    for (uint k = 0; k < 4u; k++) {
        uint d = k * 32u + sl, c = h * 128u + d;
        float val = ov[k] * r * nw[d] * silu_f(z[c * T + t]) * signs[c];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float o = simd_shuffle_xor(val, m);
            val = (sl & m) ? (o - val) : (val + o);
        }
        v[(sg * 4u + k) * 32u + sl] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint k = 0; k < 4u; k++) {
        uint col = sg + k * 8u;
        float val = v[sl * 32u + col];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float o = simd_shuffle_xor(val, m);
            val = (sl & m) ? (o - val) : (val + o);
        }
        orot[(b * 1024u + sl * 32u + col) * T + t] = half(val * 0.03125f);
    }
}

// Fused ffn_silu_mulT + 1-barrier coalesced float4/half4 Kronecker H32xH32 FWHT: grid (F_gpu/1024, T/4, 1) x 256 threads
inline float4 silu4_dec(float4 x) { return 0.5f * x * (1.0f + tanh(0.5f * x)); }
kernel void swiglu_fwht_dec4(device const float *gg [[buffer(0)]],
                             device const float *uu [[buffer(1)]],
                             device const float *signs [[buffer(2)]],
                             device half *orot [[buffer(3)]],
                             uint2 g [[threadgroup_position_in_grid]],
                             uint sl [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 v[32 * 32];
    uint b = g.x, t0 = g.y * 4u;
    for (uint k = 0; k < 4u; k++) {
        uint row_blk = sg + k * 8u, idx = row_blk * 32u + sl;
        uint c = b * 1024u + idx, off = c * T + t0;
        float4 val = silu4_dec(*(device const float4 *)(gg + off)) * (*(device const float4 *)(uu + off)) * signs[c];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 o = simd_shuffle_xor(val, m);
            val = (sl & m) ? (o - val) : (val + o);
        }
        v[row_blk * 32u + sl] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 4u; k++) {
        uint col = sg + k * 8u;
        float4 val = v[sl * 32u + col];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 o = simd_shuffle_xor(val, m);
            val = (sl & m) ? (o - val) : (val + o);
        }
        *(device half4 *)(orot + (b * 1024u + sl * 32u + col) * T + t0) = half4(val * 0.03125f);
    }
}
#endif // T_VAL < 64

// ---- 3. Metal 4.1 matmul2d Vector 2x16+pcs + FUSED variable-rank low-rank A (R_LR = 0, 64, 192) --------------------
// Uses constant half2 *lut (0 extra TG mem -> exact 16,384 B ws = 2 TGs/core on M6!).
kernel void vq2x16_mmT_lr(device const uint2 *idx_tiled [[buffer(0)]],
                          constant half2 *lut [[buffer(1)]],
                          device const half *scale [[buffer(2)]],
                          device const half *x [[buffer(3)]],
                          device const half *lra [[buffer(4)]],
                          device const half *tr16 [[buffer(5)]],
                          device float *y32 [[buffer(6)]],
                          device half *y16 [[buffer(7)]],
                          constant uint &O [[buffer(8)]],
                          constant uint &K [[buffer(9)]],
                          constant uint &R_LR [[buffer(10)]],
                          constant uint &write_f16 [[buffer(11)]],
                          uint2 tg2 [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
#if T_VAL != 64
    threadgroup half ws[64 * 64];
#else
    threadgroup half ws[2 * 64 * 64];
#endif
#if T_VAL >= 256
    const uint tg = tg2.y, t0 = tg2.x * 128u;
    constexpr uint TM = 128;
#else
    const uint tg = tg2.x, t0 = 0u;
    constexpr uint TM = T_VAL;
#endif

    const uint lr = tid & 31u;
    const uint lq = tid >> 5;
    const uint k_off = lq * 16u;
    const uint nK = K >> 6;
    const ulong base_tg = (ulong)tg * nK * 128ul + tid;

    constexpr auto dm = matmul2d_descriptor(64, TM, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<4>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint ks = 0; ks < nK; ks++) {
        uint2 bv = idx_tiled[base_tg + (ulong)ks * 128ul];
#if T_VAL != 64
        threadgroup half2 *dst = (threadgroup half2 *)ws + k_off * 32u + lr;
#else
        threadgroup half2 *dst = (threadgroup half2 *)(ws + (ks & 1u) * 4096u) + k_off * 32u + lr;
#endif
        uint v0 = bv.x, v1 = bv.y;
        dst[0 * 32]  = lut[v0 & 15u];         dst[1 * 32]  = lut[(v0 >> 4) & 15u];
        dst[2 * 32]  = lut[(v0 >> 8) & 15u];  dst[3 * 32]  = lut[(v0 >> 12) & 15u];
        dst[4 * 32]  = lut[(v0 >> 16) & 15u]; dst[5 * 32]  = lut[(v0 >> 20) & 15u];
        dst[6 * 32]  = lut[(v0 >> 24) & 15u]; dst[7 * 32]  = lut[v0 >> 28];
        dst[8 * 32]  = lut[v1 & 15u];         dst[9 * 32]  = lut[(v1 >> 4) & 15u];
        dst[10 * 32] = lut[(v1 >> 8) & 15u];  dst[11 * 32] = lut[(v1 >> 12) & 15u];
        dst[12 * 32] = lut[(v1 >> 16) & 15u]; dst[13 * 32] = lut[(v1 >> 20) & 15u];
        dst[14 * 32] = lut[(v1 >> 24) & 15u]; dst[15 * 32] = lut[v1 >> 28];
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if T_VAL != 64
        TA tA(ws, dextents<int32_t, 2>(64, 64));
        TB tB((device half *)x + (ulong)ks * 64ul * T_VAL + t0, dextents<int32_t, 2>(TM, 64), array<int32_t, 2>{1, T_VAL});
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        TA tA(ws + (ks & 1u) * 4096u, dextents<int32_t, 2>(64, 64));
        TB tB((device half *)x + (ulong)ks * 64ul * T_VAL + t0, dextents<int32_t, 2>(TM, 64), array<int32_t, 2>{1, T_VAL});
        op.run(tA, tB, cT);
#endif
    }

#if T_VAL == 64
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *ytg = (threadgroup float *)ws;
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        uint col = ix[0], o = tg * 64 + ix[1];
        ytg[ix[1] * 64u + col] = cT[i] * float(scale[o]);
    }
    if (R_LR > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr auto dlr = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<4>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 64) * R_LR, dextents<int32_t, 2>(int(R_LR), 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(64, int(R_LR)));
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tY(ytg, dextents<int32_t, 2>(64, 64));
        opl.run(tLra, tTr, tY);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (write_f16) {
        for (uint i = tid; i < 1024u; i += 128u) {
            uint row = i >> 4, c = (i & 15u) * 4u;
            *(device half4 *)(y16 + (tg * 64u + row) * 64u + c) = half4(*(threadgroup float4 *)(ytg + row * 64u + c));
        }
    } else {
        for (uint i = tid; i < 1024u; i += 128u) {
            uint row = i >> 4, c = (i & 15u) * 4u;
            *(device float4 *)(y32 + (tg * 64u + row) * 64u + c) = *(threadgroup float4 *)(ytg + row * 64u + c);
        }
    }
#else
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 64 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(64, TM, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<4>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 64) * R_LR, dextents<int32_t, 2>(int(R_LR), 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16 + t0, dextents<int32_t, 2>(TM, int(R_LR)), array<int32_t, 2>{1, T_VAL});
        opl.run(tLra, tTr, cT);
    }
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 64 + ix[1]) * T_VAL + t0 + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 64 + ix[1]) * T_VAL + t0 + ix[0]] = cT[i];
        }
    }
#endif
}

// ---- 3a2. Metal 4.1 matmul2d Scalar LUT4 (1x16+pcs, L24..L63 mixers) + FUSED variable-rank low-rank A ---------------
// Single-buf 8,192 B ws + constant half *lut + fused cT LR -> 4 TGs/core on M6 (-17.5% at T=8, -4.2% at T=128!).
kernel void lut4_mmT_lr(device const uint4 *idx_tiled [[buffer(0)]],
                        constant half *lut [[buffer(1)]],
                        device const half *scale [[buffer(2)]],
                        device const half *x [[buffer(3)]],
                        device const half *lra [[buffer(4)]],
                        device const half *tr16 [[buffer(5)]],
                        device float *y32 [[buffer(6)]],
                        device half *y16 [[buffer(7)]],
                        constant uint &O [[buffer(8)]],
                        constant uint &K [[buffer(9)]],
                        constant uint &R_LR [[buffer(10)]],
                        constant uint &write_f16 [[buffer(11)]],
                        uint2 tg2 [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
#if T_VAL != 64
    threadgroup half ws[64 * 64];
#else
    threadgroup half ws[2 * 64 * 64];
#endif
#if T_VAL >= 256
    const uint tg = tg2.y, t0 = tg2.x * 128u;
    constexpr uint TM = 128;
#else
    const uint tg = tg2.x, t0 = 0u;
    constexpr uint TM = T_VAL;
#endif

    const uint lr = tid & 31u;
    const uint lq = tid >> 5;
    const uint k_off = lq * 16u;
    const uint nK = K >> 6;
    const ulong base_tg = (ulong)tg * nK * 128ul + tid;

    constexpr auto dm = matmul2d_descriptor(64, TM, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<4>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint ks = 0; ks < nK; ks++) {
        uint4 bv = idx_tiled[base_tg + (ulong)ks * 128ul];
#if T_VAL != 64
        threadgroup half2 *dst = (threadgroup half2 *)ws + k_off * 32u + lr;
#else
        threadgroup half2 *dst = (threadgroup half2 *)(ws + (ks & 1u) * 4096u) + k_off * 32u + lr;
#endif
        uint w0 = bv.x, w1 = bv.y, w2 = bv.z, w3 = bv.w;
        dst[0 * 32]  = half2(lut[w0 & 15u],         lut[(w0 >> 4) & 15u]);
        dst[1 * 32]  = half2(lut[(w0 >> 8) & 15u],  lut[(w0 >> 12) & 15u]);
        dst[2 * 32]  = half2(lut[(w0 >> 16) & 15u], lut[(w0 >> 20) & 15u]);
        dst[3 * 32]  = half2(lut[(w0 >> 24) & 15u], lut[w0 >> 28]);
        dst[4 * 32]  = half2(lut[w1 & 15u],         lut[(w1 >> 4) & 15u]);
        dst[5 * 32]  = half2(lut[(w1 >> 8) & 15u],  lut[(w1 >> 12) & 15u]);
        dst[6 * 32]  = half2(lut[(w1 >> 16) & 15u], lut[(w1 >> 20) & 15u]);
        dst[7 * 32]  = half2(lut[(w1 >> 24) & 15u], lut[w1 >> 28]);
        dst[8 * 32]  = half2(lut[w2 & 15u],         lut[(w2 >> 4) & 15u]);
        dst[9 * 32]  = half2(lut[(w2 >> 8) & 15u],  lut[(w2 >> 12) & 15u]);
        dst[10 * 32] = half2(lut[(w2 >> 16) & 15u], lut[(w2 >> 20) & 15u]);
        dst[11 * 32] = half2(lut[(w2 >> 24) & 15u], lut[w2 >> 28]);
        dst[12 * 32] = half2(lut[w3 & 15u],         lut[(w3 >> 4) & 15u]);
        dst[13 * 32] = half2(lut[(w3 >> 8) & 15u],  lut[(w3 >> 12) & 15u]);
        dst[14 * 32] = half2(lut[(w3 >> 16) & 15u], lut[(w3 >> 20) & 15u]);
        dst[15 * 32] = half2(lut[(w3 >> 24) & 15u], lut[w3 >> 28]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if T_VAL != 64
        TA tA(ws, dextents<int32_t, 2>(64, 64));
        TB tB((device half *)x + (ulong)ks * 64ul * T_VAL + t0, dextents<int32_t, 2>(TM, 64), array<int32_t, 2>{1, T_VAL});
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        TA tA(ws + (ks & 1u) * 4096u, dextents<int32_t, 2>(64, 64));
        TB tB((device half *)x + (ulong)ks * 64ul * T_VAL, dextents<int32_t, 2>(T_VAL, 64));
        op.run(tA, tB, cT);
#endif
    }

#if T_VAL == 64
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *ytg = (threadgroup float *)ws;
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        uint col = ix[0], o = tg * 64 + ix[1];
        ytg[ix[1] * 64u + col] = cT[i] * float(scale[o]);
    }
    if (R_LR > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr auto dlr = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<4>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 64) * R_LR, dextents<int32_t, 2>(int(R_LR), 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(64, int(R_LR)));
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tY(ytg, dextents<int32_t, 2>(64, 64));
        opl.run(tLra, tTr, tY);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (write_f16) {
        for (uint i = tid; i < 1024u; i += 128u) {
            uint row = i >> 4, c = (i & 15u) * 4u;
            *(device half4 *)(y16 + (tg * 64u + row) * 64u + c) = half4(*(threadgroup float4 *)(ytg + row * 64u + c));
        }
    } else {
        for (uint i = tid; i < 1024u; i += 128u) {
            uint row = i >> 4, c = (i & 15u) * 4u;
            *(device float4 *)(y32 + (tg * 64u + row) * 64u + c) = *(threadgroup float4 *)(ytg + row * 64u + c);
        }
    }
#else
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 64 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(64, TM, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<4>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 64) * R_LR, dextents<int32_t, 2>(int(R_LR), 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16 + t0, dextents<int32_t, 2>(TM, int(R_LR)), array<int32_t, 2>{1, T_VAL});
        opl.run(tLra, tTr, cT);
    }
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 64 + ix[1]) * T_VAL + t0 + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 64 + ix[1]) * T_VAL + t0 + ix[0]] = cT[i];
        }
    }
#endif
}

// ---- 3b. Metal 4.1 matmul2d Vector 2x64+pcs (3-bit VQ3 packed 16x6-bit -> 12B) + optional LR (0 or 96) -------------
struct Pack16x6 { uint a, b, c; };

kernel void vq2x64_mmT_lr(device const Pack16x6 *idx_tiled [[buffer(0)]],
                          constant half2 *lut [[buffer(1)]],
                          device const half *scale [[buffer(2)]],
                          device const half *x [[buffer(3)]],
                          device const half *lra [[buffer(4)]],
                          device const half *tr16 [[buffer(5)]],
                          device float *y32 [[buffer(6)]],
                          device half *y16 [[buffer(7)]],
                          constant uint &O [[buffer(8)]],
                          constant uint &K [[buffer(9)]],
                          constant uint &R_LR [[buffer(10)]],
                          constant uint &write_f16 [[buffer(11)]],
                          constant uint &K_full [[buffer(12)]],
                          constant uint &K_off [[buffer(13)]],
                          uint2 tg2 [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 64 * 64];
#if T_VAL >= 256
    const uint tg = tg2.y, t0 = tg2.x * 128u;
    constexpr uint TM = 128;
#else
    const uint tg = tg2.x, t0 = 0u;
    constexpr uint TM = T_VAL;
#endif

    const uint lr = tid & 31u;
    const uint lq = tid >> 5;
    const uint k_off = lq * 16u;
    const uint nK = K >> 6;
    const uint nK_full = K_full >> 6;
    const uint ks0 = K_off >> 6;
    const ulong base_tg = (ulong)tg * nK_full * 128ul + (ulong)ks0 * 128ul + tid;

    constexpr auto dm = matmul2d_descriptor(64, TM, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<4>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint ks = 0; ks < nK; ks++) {
        Pack16x6 pk = idx_tiled[base_tg + (ulong)ks * 128ul];
        uint a = pk.a, b = pk.b, cw = pk.c;
        threadgroup half2 *dst = (threadgroup half2 *)(ws + (ks & 1u) * 4096u) + k_off * 32u + lr;
        dst[0 * 32]  = lut[a & 63u];
        dst[1 * 32]  = lut[(a >> 6) & 63u];
        dst[2 * 32]  = lut[(a >> 12) & 63u];
        dst[3 * 32]  = lut[(a >> 18) & 63u];
        dst[4 * 32]  = lut[(a >> 24) & 63u];
        dst[5 * 32]  = lut[(a >> 30) | ((b & 15u) << 2)];
        dst[6 * 32]  = lut[(b >> 4) & 63u];
        dst[7 * 32]  = lut[(b >> 10) & 63u];
        dst[8 * 32]  = lut[(b >> 16) & 63u];
        dst[9 * 32]  = lut[(b >> 22) & 63u];
        dst[10 * 32] = lut[(b >> 28) | ((cw & 3u) << 4)];
        dst[11 * 32] = lut[(cw >> 2) & 63u];
        dst[12 * 32] = lut[(cw >> 8) & 63u];
        dst[13 * 32] = lut[(cw >> 14) & 63u];
        dst[14 * 32] = lut[(cw >> 20) & 63u];
        dst[15 * 32] = lut[(cw >> 26) & 63u];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TA tA(ws + (ks & 1u) * 4096u, dextents<int32_t, 2>(64, 64));
        TB tB((device half *)x + (ulong)ks * 64ul * T_VAL + t0, dextents<int32_t, 2>(TM, 64), array<int32_t, 2>{1, T_VAL});
        op.run(tA, tB, cT);
    }

#if T_VAL == 64
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *ytg = (threadgroup float *)ws;
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        uint col = ix[0], o = tg * 64 + ix[1];
        ytg[ix[1] * 64u + col] = cT[i] * float(scale[o]);
    }
    if (R_LR > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr auto dlr = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<4>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 64) * R_LR, dextents<int32_t, 2>(int(R_LR), 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(64, int(R_LR)));
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tY(ytg, dextents<int32_t, 2>(64, 64));
        opl.run(tLra, tTr, tY);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (write_f16) {
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            uint e = (tg * 64u + (idx >> 6)) * 64u + (idx & 63u);
            y16[e] = half(ytg[idx]);
        }
    } else {
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            uint e = (tg * 64u + (idx >> 6)) * 64u + (idx & 63u);
            y32[e] = ytg[idx];
        }
    }
#else
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 64 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(64, TM, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<4>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 64) * R_LR, dextents<int32_t, 2>(int(R_LR), 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16 + t0, dextents<int32_t, 2>(TM, int(R_LR)), array<int32_t, 2>{1, T_VAL});
        opl.run(tLra, tTr, cT);
    }
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 64 + ix[1]) * T_VAL + t0 + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 64 + ix[1]) * T_VAL + t0 + ix[0]] = cT[i];
        }
    }
#endif
}

kernel void ffn_silu_mulT(device const float *g [[buffer(0)]],
                          device const float *u [[buffer(1)]],
                          device float *a [[buffer(2)]],
                          constant uint &n [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    a[i] = silu_f(g[i]) * u[i];
}

// ---- 4. Metal 4.1 matmul2d INT8 GEMM + FUSED variable-rank low-rank A ----------------------------------------------
kernel void i8_mmT_lr(device const int8_t *w8 [[buffer(0)]],
                      device const half *scale [[buffer(1)]],
                      device const half *x [[buffer(2)]],
                      device const half *lra [[buffer(3)]],
                      device const half *tr16 [[buffer(4)]],
                      device float *y [[buffer(5)]],
                      constant uint &O [[buffer(6)]],
                      constant uint &K [[buffer(7)]],
                      constant uint &R_LR [[buffer(8)]],
                      uint2 tg2 [[threadgroup_position_in_grid]]) {
#if T_VAL >= 256
    const uint o0 = tg2.y * 32u, t0 = tg2.x * 128u;
    constexpr uint TM = 128;
#else
    const uint o0 = tg2.x * 32u, t0 = 0u;
    constexpr uint TM = T_VAL;
#endif
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW((device int8_t *)w8 + (ulong)o0 * K, dextents<int32_t, 2>(int(K), 32));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half *)x + t0, dextents<int32_t, 2>(TM, int(K)), array<int32_t, 2>{1, T_VAL});
    constexpr auto dm = matmul2d_descriptor(32, TM, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dm, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tW), decltype(tX), float>();
    op.run(tW, tX, cT);

#if T_VAL >= 64
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        uint col = ix[0], o = o0 + ix[1];
        y[(ulong)o * T_VAL + t0 + col] = cT[i] * float(scale[o]);
    }
    if (R_LR > 0) {
        threadgroup_barrier(mem_flags::mem_device);
        constexpr auto dlr = matmul2d_descriptor(32, TM, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<4>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)o0 * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16 + t0, dextents<int32_t, 2>(TM, int(R_LR)), array<int32_t, 2>{1, T_VAL});
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(y + (ulong)o0 * T_VAL + t0, dextents<int32_t, 2>(TM, 32), array<int32_t, 2>{1, T_VAL});
        opl.run(tLra, tTr, tY);
    }
#else
    constexpr auto dlr = matmul2d_descriptor(32, T_VAL, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dlr, execution_simdgroups<4>> opl;
    using TL = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cL = opl.template get_destination_cooperative_tensor<TL, TL, float>();
    for (uint16_t i = 0; i < cL.get_capacity(); ++i) if (cL.is_valid_element(i)) cL[i] = 0.0f;
    for (uint rs = 0; rs < R_LR; rs += 32) {
        TL tLra((device half *)lra + (ulong)o0 * R_LR + rs, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, int(R_LR)});
        TL tTr((device half *)tr16 + (ulong)rs * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        opl.run(tLra, tTr, cL);
    }

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        uint col = ix[0], o = o0 + ix[1];
        y[o * T + col] = cT[i] * float(scale[o]) + cL[i];
    }
#endif
}

// ---- 5. Metal 4.1 matmul2d Dense fp16 split-K GEMM -----------------------------------------------------------------
kernel void dense_splitkT(device const half *W [[buffer(0)]],
                          device const half *x [[buffer(1)]],
                          device float *part [[buffer(2)]],
                          constant uint &O [[buffer(3)]],
                          constant uint &K [[buffer(4)]],
                          constant uint &KS [[buffer(5)]],
                          constant uint &K_stride [[buffer(6)]],
                          constant uint &K_off [[buffer(7)]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
#if T_VAL >= 256
    uint o0 = tg.x * 32, k0 = tg.y * KS, t0 = tg.z * 128u;
    constexpr uint TM = 128;
#else
    uint o0 = tg.x * 32, k0 = tg.y * KS, t0 = 0u;
    constexpr uint TM = T_VAL;
#endif
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half *)W + (ulong)o0 * K_stride + K_off + k0, dextents<int32_t, 2>(int(KS), 32), array<int32_t, 2>{1, int(K_stride)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half *)x + (ulong)k0 * T_VAL + t0, dextents<int32_t, 2>(TM, int(KS)), array<int32_t, 2>{1, T_VAL});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(part + (ulong)(tg.y * O + o0) * T_VAL + t0, dextents<int32_t, 2>(TM, 32), array<int32_t, 2>{1, T_VAL});
    constexpr auto dm = matmul2d_descriptor(32, TM, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dm, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

kernel void splitk_reduceT(device const float *part [[buffer(0)]],
                           device float *y32 [[buffer(1)]],
                           device half *y16 [[buffer(2)]],
                           constant uint &n [[buffer(3)]],
                           constant uint &splits [[buffer(4)]],
                           constant uint &write_f16 [[buffer(5)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float s = 0.0f;
    for (uint j = 0; j < splits; j++) s += part[j * n + i];
    y32[i] = s;
    if (write_f16) y16[i] = half(s);
}

// ---- 6. Tree-Aware GDN Half-Mixer Core (chain OR arbitrary tree, T=8 or T=16) --------------------------------------
struct TreeGDNPrm {
    int parent[16];      // topological parent[t] < t, parent[0] = -1
    uint tap[16 * 4];    // 4 conv tap indices in [0 .. T+2] per row t
    uint commit_len;     // accepted path length k1 (1..T)
    uint commit_path[16];
};

kernel void gdn_convT_tree(device const float *qkv [[buffer(0)]],
                           device const float *CS [[buffer(1)]],
                           device const float *cw [[buffer(2)]],
                           device float *conv [[buffer(3)]],
                           constant TreeGDNPrm &tp [[buffer(4)]],
                           uint c [[thread_position_in_grid]]) {
    if (c >= 5120) return;
    float w0 = cw[0 * 5120 + c], w1 = cw[1 * 5120 + c], w2 = cw[2 * 5120 + c], w3 = cw[3 * 5120 + c];
    float r[3 + T_VAL];
    r[0] = CS[0 * 5120 + c]; r[1] = CS[1 * 5120 + c]; r[2] = CS[2 * 5120 + c];
    for (uint t = 0; t < T; t++) r[3 + t] = qkv[c * T + t];
    for (uint t = 0; t < T; t++) {
        uint b = t * 4;
        float v = r[tp.tap[b]] * w0 + r[tp.tap[b + 1]] * w1 + r[tp.tap[b + 2]] * w2 + r[tp.tap[b + 3]] * w3;
        conv[c * T + t] = silu_f(v);
    }
}

kernel void gdn_conv_commit(device const float *qkv [[buffer(0)]],
                            device float *CS [[buffer(1)]],
                            constant TreeGDNPrm &tp [[buffer(2)]],
                            uint c [[thread_position_in_grid]]) {
    if (c >= 5120) return;
    float r[3 + T_VAL];
    r[0] = CS[0 * 5120 + c]; r[1] = CS[1 * 5120 + c]; r[2] = CS[2 * 5120 + c];
    uint k1 = tp.commit_len;
    for (uint m = 0; m < k1; m++) r[3 + m] = qkv[c * T + tp.commit_path[m]];
    CS[0 * 5120 + c] = r[k1];
    CS[1 * 5120 + c] = r[k1 + 1];
    CS[2 * 5120 + c] = r[k1 + 2];
}

kernel void gdn_qkvT(device const float *conv [[buffer(0)]],
                     device float *qh [[buffer(1)]],
                     device float *kh [[buffer(2)]],
                     device float *vh [[buffer(3)]],
                     uint2 g [[threadgroup_position_in_grid]],
                     uint d [[thread_index_in_threadgroup]],
                     uint sl [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4];
    uint h = g.x, t = g.y;
    if (h >= 16) {
        uint v_idx = h - 16;
        vh[(v_idx * T + t) * 128 + d] = conv[(2048 + v_idx * 128 + d) * T + t];
        return;
    }
    float v = conv[(h * 128 + d) * T + t];
    float s = simd_sum(v * v);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(part[0] + part[1] + part[2] + part[3] + 1e-6f);
    if (h < 8) qh[(h * T + t) * 128 + d] = v * inv * 0.08838834764831845f;
    else kh[((h - 8) * T + t) * 128 + d] = v * inv;
}

// Fused decode tree Conv1D + SiLU + Q/K L2-norm + V transpose: eliminates conv[5120,T] DRAM & 48 barriers!
// Grid: (40, 1, 1) x (128, 1, 1) -> 40 heads (0..7 Q, 8..15 K, 16..39 V), 128 threads = head_dim.
kernel void gdn_conv_qkv_dec(device const float *qkv [[buffer(0)]],
                             device const float *CS [[buffer(1)]],
                             device const float *cw [[buffer(2)]],
                             device float *qh [[buffer(3)]],
                             device float *kh [[buffer(4)]],
                             device float *vh [[buffer(5)]],
                             constant TreeGDNPrm &tp [[buffer(6)]],
                             uint h [[threadgroup_position_in_grid]],
                             uint d [[thread_index_in_threadgroup]],
                             uint sl [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4];
    uint c = h * 128u + d;
    float w0 = cw[0 * 5120 + c], w1 = cw[1 * 5120 + c], w2 = cw[2 * 5120 + c], w3 = cw[3 * 5120 + c];
    float r[3 + T_VAL];
    r[0] = CS[0 * 5120 + c]; r[1] = CS[1 * 5120 + c]; r[2] = CS[2 * 5120 + c];
    for (uint t = 0; t < T; t++) r[3 + t] = qkv[c * T + t];
    if (h >= 16u) {
        uint v_idx = h - 16u;
        for (uint t = 0; t < T; t++) {
            uint b = t * 4u;
            float v = silu_f(r[tp.tap[b]] * w0 + r[tp.tap[b + 1]] * w1 + r[tp.tap[b + 2]] * w2 + r[tp.tap[b + 3]] * w3);
            vh[(v_idx * T + t) * 128u + d] = v;
        }
        return;
    }
    for (uint t = 0; t < T; t++) {
        uint b = t * 4u;
        float v = silu_f(r[tp.tap[b]] * w0 + r[tp.tap[b + 1]] * w1 + r[tp.tap[b + 2]] * w2 + r[tp.tap[b + 3]] * w3);
        float s = simd_sum(v * v);
        if (sl == 0u) part[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(part[0] + part[1] + part[2] + part[3] + 1e-6f);
        if (h < 8u) qh[(h * T + t) * 128u + d] = v * inv * 0.08838834764831845f;
        else        kh[((h - 8u) * T + t) * 128u + d] = v * inv;
    }
}

kernel void gdn_gatesT(device const float *ab [[buffer(0)]],
                       device const float *dt [[buffer(1)]],
                       device const float *neg_a [[buffer(2)]],
                       device float *beta [[buffer(3)]],
                       device float *dec [[buffer(4)]],
                       uint2 p [[thread_position_in_grid]]) {
    uint h = p.x, t = p.y;
    if (h >= 24 || t >= T) return;
    float b = ab[h * T + t];
    float a = ab[(32 + h) * T + t] + dt[h];
    float sp = a > 20.0f ? a : log(1.0f + exp(a));
    beta[h * T + t] = 1.0f / (1.0f + exp(-b));
    dec[h * T + t] = exp(sp * neg_a[h]);
}

// Exact single-pass tree GDN recurrence: reads S_init once, solves exact ancestor-masked triangular system,
// saves U_pend[h, t, i] for post-accept state commit (gdn_state_commit).
kernel void gdn_recT_tree(device const float *q [[buffer(0)]],
                          device const float *k [[buffer(1)]],
                          device const float *v [[buffer(2)]],
                          device const float *dec [[buffer(3)]],
                          device const float *beta [[buffer(4)]],
                          device const float *S [[buffer(5)]],
                          device float *o [[buffer(6)]],
                          device float *U_pend [[buffer(7)]],
                          constant TreeGDNPrm &tp [[buffer(8)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sl [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float kt[T_VAL][128], qt[T_VAL][128], gs[T_VAL], bs[T_VAL];
    threadgroup float cum[T_VAL][T_VAL], cum_root[T_VAL];
    threadgroup float KK[T_VAL][T_VAL], QK[T_VAL][T_VAL];

    uint h = tg.x, i = tg.y * 32 + (tid >> 2), l = tid & 3u, kh = h / 3;
    for (uint t = 0; t < T; t++) {
        kt[t][tid] = k[(kh * T + t) * 128 + tid];
        qt[t][tid] = q[(kh * T + t) * 128 + tid];
    }
    if (tid < T) {
        gs[tid] = dec[h * T + tid];
        bs[tid] = beta[h * T + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Exact cumulative decays along tree path (no divisions, always in (0, 1])
    if (tid < T) {
        for (uint a = 0; a < T; a++) cum[tid][a] = 0.0f;
        float d = 1.0f;
        int cur = int(tid);
        while (cur >= 0) {
            cum[tid][cur] = d;
            d *= gs[cur];
            cur = tp.parent[cur];
        }
        cum_root[tid] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Tiny T x T Gram matrices KK[t][a] and QK[t][a] weighted by cum[t][a]
    uint n_pairs = T * T;
    for (uint idx = sg; idx < n_pairs; idx += 4) {
        uint t = idx / T, a = idx % T;
        float c_ta = cum[t][a];
        if (c_ta == 0.0f) {
            if (sl == 0) { KK[t][a] = 0.0f; QK[t][a] = 0.0f; }
            continue;
        }
        float dkk = 0.0f, dqk = 0.0f;
        #pragma unroll
        for (uint u = 0; u < 4; u++) {
            uint d = sl + u * 32;
            float ka = kt[a][d];
            dkk += kt[t][d] * ka;
            dqk += qt[t][d] * ka;
        }
        dkk = simd_sum(dkk);
        dqk = simd_sum(dqk);
        if (sl == 0) {
            KK[t][a] = (a < t) ? (c_ta * dkk) : 0.0f;
            QK[t][a] = c_ta * dqk;
        }
    }

    // 3. Single pass over S_init: compute kdot0[t] = k_t^T S_init and qdot0[t] = q_t^T S_init
    float s[32];
    for (uint j = 0; j < 32; j++) s[j] = S[(h * 128 + i) * 128 + l * 32 + j];
    float kdot[T_VAL], qdot[T_VAL], vv[T_VAL];
    for (uint t = 0; t < T; t++) {
        float dk = 0.0f, dq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 32; j++) {
            float sj = s[j];
            dk += sj * kt[t][l * 32 + j];
            dq += sj * qt[t][l * 32 + j];
        }
        kdot[t] = quad_sum(dk);
        qdot[t] = quad_sum(dq);
        vv[t] = v[(h * T + t) * 128 + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Exact triangular forward solve per row i (lane l == 0)
    if (l == 0) {
        float u[T_VAL];
        for (uint t = 0; t < T; t++) {
            float pred = cum_root[t] * kdot[t];
            for (uint a = 0; a < t; a++) {
                float w = KK[t][a];
                if (w != 0.0f) pred += w * u[a];
            }
            float ut = bs[t] * (vv[t] - pred);
            u[t] = ut;
            U_pend[(h * T + t) * 128 + i] = ut;
            float out = cum_root[t] * qdot[t];
            for (uint a = 0; a <= t; a++) {
                float w = QK[t][a];
                if (w != 0.0f) out += w * u[a];
            }
            o[(h * T + t) * 128 + i] = out;
        }
    }
}

// Single-pass accepted-path GDN state commit: S = G_end * S + sum_{m=0..k1-1} cum[end][p_m] * k[p_m] * U_pend[p_m]^T
kernel void gdn_state_commit(device const float *k [[buffer(0)]],
                             device const float *dec [[buffer(1)]],
                             device const float *U_pend [[buffer(2)]],
                             device float *S [[buffer(3)]],
                             constant TreeGDNPrm &tp [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float kt[T_VAL][128], wt[T_VAL];
    uint h = tg.x, i = tg.y * 32 + (tid >> 2), l = tid & 3u, kh = h / 3;
    uint k1 = tp.commit_len;
    for (uint m = 0; m < k1; m++) {
        uint row = tp.commit_path[m];
        kt[m][tid] = k[(kh * T + row) * 128 + tid];
    }
    threadgroup float g_end;
    if (tid == 0) {
        float d = 1.0f;
        for (int m = int(k1) - 1; m >= 0; m--) {
            wt[m] = d;
            d *= dec[h * T + tp.commit_path[m]];
        }
        g_end = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float uw[T_VAL];
    for (uint m = 0; m < k1; m++) uw[m] = wt[m] * U_pend[(h * T + tp.commit_path[m]) * 128 + i];
    float ge = g_end;
    device float *Sp = S + (h * 128 + i) * 128 + l * 32;
    #pragma unroll
    for (uint j = 0; j < 32; j++) {
        float sv = Sp[j] * ge;
        for (uint m = 0; m < k1; m++) sv += uw[m] * kt[m][l * 32 + j];
        Sp[j] = sv;
    }
}

kernel void gdn_normT(device const float *o [[buffer(0)]],
                      device const float *z [[buffer(1)]],
                      device const float *nw [[buffer(2)]],
                      device float *on [[buffer(3)]],
                      constant float &eps [[buffer(4)]],
                      uint2 g [[threadgroup_position_in_grid]],
                      uint d [[thread_index_in_threadgroup]],
                      uint sl [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4];
    uint h = g.x, t = g.y;
    float v = o[(h * T + t) * 128 + d];
    float s = simd_sum(v * v);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = rsqrt((part[0] + part[1] + part[2] + part[3]) / 128.0f + eps);
    on[(h * 128 + d) * T + t] = v * r * nw[d] * silu_f(z[(h * 128 + d) * T + t]);
}

// ---- 7. Tree-Aware Full Attention Half-Mixer Core (Metal 4.1 INT8 dec_attn_r4, T=8 or T=16, 2 KV heads) ------------
inline uchar f2e4m3(float x) {
    uint s = (as_type<uint>(x) >> 24) & 0x80u;
    float a = min(fabs(x), 448.0f);
    if (a < 0.015625f) return uchar(s | uint(rint(a * 512.0f)));
    uint b = as_type<uint>(a);
    b += 0x7FFFFu + ((b >> 20) & 1u);
    uint r = ((((b >> 23) - 120u) << 3) | ((b >> 20) & 7u));
    return uchar(s | min(r, 0x7Eu));
}
inline uint e4m3_h(half hx) {   // hx in [0, 448]
    ushort h = as_type<ushort>(hx);
    if (h < 0x2400) return uint(rint(float(hx) * 512.0f));
    uint r = (uint(h) + 0x3Fu + ((uint(h) >> 7) & 1u)) >> 7;
    return min(r - 64u, 0x7Eu);
}
inline uint f8idx(uint h, uint d, uint Lmax, uint row) {
    return ((h * 4u + (d >> 6)) * Lmax + row) * 64u + (d & 63u);
}

kernel void attn_prepT_i8(device const float *qg [[buffer(0)]],
                          device const float *kp [[buffer(1)]],
                          device const float *vp [[buffer(2)]],
                          device const float *qn [[buffer(3)]],
                          device const float *kn [[buffer(4)]],
                          device const float *cs [[buffer(5)]],
                          device int8_t *Q8 [[buffer(6)]],
                          device float *QS [[buffer(7)]],
                          device int8_t *K8 [[buffer(8)]],
                          device half *KS [[buffer(9)]],
                          device int8_t *V8 [[buffer(10)]],
                          device half *VS [[buffer(11)]],
                          constant uint &p0 [[buffer(12)]],
                          constant uint &Lmax [[buffer(13)]],
                          constant float &eps [[buffer(14)]],
                          device uchar *Vf [[buffer(15)]],
                          uint2 g [[threadgroup_position_in_grid]],
                          uint d [[thread_index_in_threadgroup]],
                          uint sl [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8], buf[256], mx[8];
    uint h = g.x, t = g.y;
    if (h >= 14) {
        uint vh = h - 14;
        float v = vp[(vh * 256 + d) * T + t];
        float am = simd_max(fabs(v));
        if (sl == 0) mx[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m = 0.0f;
        for (uint i = 0; i < 8; i++) m = max(m, mx[i]);
        half sc = half(max(m / 127.0f, 1e-6f));
        int8_t code = int8_t(clamp(rint(v / float(sc)), -127.0f, 127.0f));
        V8[(vh * Lmax + p0 + t) * 256 + d] = code;
        Vf[f8idx(vh, d, Lmax, p0 + t)] = f2e4m3(float(half(v)));
        if (d == 0) VS[vh * Lmax + p0 + t] = sc;
        return;
    }
    float v = (h < 12) ? qg[(h * 512 + d) * T + t] : kp[((h - 12) * 256 + d) * T + t];
    float s = simd_sum(v * v);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8; i++) tot += part[i];
    v = v * rsqrt(tot / 256.0f + eps) * (h < 12 ? qn[d] : kn[d]);
    buf[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 64) {
        float c = cs[(t * 64 + d) * 2], sn = cs[(t * 64 + d) * 2 + 1];
        float rot = (d < 32) ? -buf[d + 32] : buf[d - 32];
        v = buf[d] * c + rot * sn;
    }
    float am = simd_max(fabs(v));
    if (sl == 0) mx[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = 0.0f;
    for (uint i = 0; i < 8; i++) m = max(m, mx[i]);
    if (h < 12) {
        float sq = m > 0.0f ? m / 127.0f : 1.0f;
#if T_VAL >= 256
        uint hf = t >> 7, tl = t & 127u;
        uint qrow = hf * (12u * 128u) + h * 128u + tl;
        Q8[(ulong)qrow * 256u + d] = int8_t(clamp(rint(v / sq), -127.0f, 127.0f));
        if (d == 0) QS[qrow] = sq * 0.0625f;
#else
        Q8[(h * T + t) * 256 + d] = int8_t(clamp(rint(v / sq), -127.0f, 127.0f));
        if (d == 0) QS[h * T + t] = sq * 0.0625f;
#endif
    } else {
        uint kh = h - 12;
        half sc = half(max(m / 127.0f, 1e-6f));
        int8_t code = int8_t(clamp(rint(v / float(sc)), -127.0f, 127.0f));
        K8[(kh * 256 + d) * Lmax + (p0 + t)] = code;
        if (d == 0) KS[kh * Lmax + (p0 + t)] = sc;
    }
}

struct AttnPrm {
    uint n, p0, ck, nc, Lmax, tree_mode;
    uint anc[16];
};

inline bool tree_vis(constant AttnPrm &p, uint key, uint tok) {
    if (key < p.p0) return true;
    uint j = key - p.p0;
    if (!p.tree_mode) return j <= tok;
    return j < T && ((p.anc[tok] >> j) & 1u);
}

kernel void dec_attn_r4_tp2_T(device const int8_t *Q8 [[buffer(0)]],
                              device const float *QS [[buffer(1)]],
                              device const int8_t *K8 [[buffer(2)]],
                              device const half *KS [[buffer(3)]],
                              device const int8_t *V8 [[buffer(4)]],
                              device const half *VS [[buffer(5)]],
                              device float *OP [[buffer(6)]],
                              device float *MP [[buffer(7)]],
                              device float *LP [[buffer(8)]],
                              constant AttnPrm &p [[buffer(9)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]]) {
    constexpr int NSG = 4, SUB = 256, M = 16, QROWS = 6 * T_VAL, QSP = QROWS / M, NT = 128;
    threadgroup half S[M * SUB];
    threadgroup float qs[M], ks[SUB], vs[SUB], red[NSG][M], red2[NSG][M], alpha_tg[M];

    uint c = tg.x, qi = tg.y, gh = tg.z, r0 = qi * M, lane = t & 31u, sgi = t >> 5;
    uint k0 = c * p.ck, k1 = min(k0 + p.ck, p.n);
    uint R = p.Lmax;
    if (t < M) qs[t] = QS[gh * QROWS + r0 + t];
    uint slot = (gh * p.nc + c) * QSP + qi;
    uint rA = ((lane >> 1) & 3u) | ((lane >> 2) & 4u), rB = rA + 8;
    bool wr = (lane & 9u) == 0;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tQ((device int8_t *)Q8 + (gh * QROWS + r0) * 256, dextents<int32_t, 2>(256, M));
    constexpr auto dqk = matmul2d_descriptor(M, SUB, 256, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dqk, execution_simdgroups<NSG>> qk;
    constexpr auto dpv = matmul2d_descriptor(M, 256, SUB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dpv, execution_simdgroups<NSG>> pv;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tV0((device int8_t *)V8 + (ulong)gh * R * 256, dextents<int32_t, 2>(256, SUB),
                                                                   array<int32_t, 2>{1, 256});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(S, dextents<int32_t, 2>(SUB, M), array<int32_t, 2>{1, SUB});
    auto cO = pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;
    for (uint kb = k0; kb < k1; kb += SUB) {
        for (uint j = t; j < SUB; j += NT) {
            bool in = (kb + j) < p.n;
            ks[j] = in ? float(KS[gh * R + kb + j]) : 0.0f;
            vs[j] = in ? float(VS[gh * R + kb + j]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK((device int8_t *)K8 + (ulong)gh * 256 * R + kb, dextents<int32_t, 2>(SUB, 256),
                                                                      array<int32_t, 2>{1, int(R)});
        auto cI = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), int32_t>();
        qk.run(tQ, tK, cI);

        float sc[32];
        float xA = -INFINITY, xB = -INFINITY;
        #pragma unroll
        for (uint16_t i = 0; i < 32; ++i) {
            sc[i] = -INFINITY;
            if (!cI.is_valid_element(i)) continue;
            auto ix = cI.get_multidimensional_index(i);
            uint key = kb + ix[0], tok = (r0 + ix[1]) & (T_VAL - 1u);
            bool vis = (key < p.n) && tree_vis(p, key, tok);
            float s = vis ? float(cI[i]) * qs[ix[1]] * ks[ix[0]] : -INFINITY;
            sc[i] = s;
            if (uint(ix[1]) < 8) xA = max(xA, s); else xB = max(xB, s);
        }
        xA = max(xA, simd_shuffle_xor(xA, 1)); xA = max(xA, simd_shuffle_xor(xA, 8));
        xB = max(xB, simd_shuffle_xor(xB, 1)); xB = max(xB, simd_shuffle_xor(xB, 8));
        if (wr) { red[sgi][rA] = xA; red[sgi][rB] = xB; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tA = red[0][rA], tB = red[0][rB];
        for (int s_ = 1; s_ < NSG; ++s_) { tA = max(tA, red[s_][rA]); tB = max(tB, red[s_][rB]); }
        float nA = max(mA, tA), nB = max(mB, tB);
        float aA = (nA == -INFINITY) ? 1.0f : exp(mA - nA), aB = (nB == -INFINITY) ? 1.0f : exp(mB - nB);
        mA = nA; mB = nB;

        float sA = 0.0f, sB = 0.0f;
        #pragma unroll
        for (uint16_t i = 0; i < 32; ++i) {
            if (!cI.is_valid_element(i)) continue;
            auto ix = cI.get_multidimensional_index(i);
            bool isA = uint(ix[1]) < 8;
            float sv = sc[i], mn = isA ? mA : mB;
            float e = (sv == -INFINITY) ? 0.0f : exp(sv - mn);
            if (isA) sA += e; else sB += e;
            S[ix[1] * SUB + ix[0]] = half(e * vs[ix[0]]);
        }
        sA += simd_shuffle_xor(sA, 1); sA += simd_shuffle_xor(sA, 8);
        sB += simd_shuffle_xor(sB, 1); sB += simd_shuffle_xor(sB, 8);
        if (wr) { red2[sgi][rA] = sA; red2[sgi][rB] = sB; if (sgi == 0) { alpha_tg[rA] = aA; alpha_tg[rB] = aB; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float uA = 0.0f, uB = 0.0f;
        for (int s_ = 0; s_ < NSG; ++s_) { uA += red2[s_][rA]; uB += red2[s_][rB]; }
        lA = lA * aA + uA; lB = lB * aB + uB;
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (!cO.is_valid_element(i)) continue;
            auto ix = cO.get_multidimensional_index(i);
            cO[i] *= alpha_tg[ix[1]];
        }
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tV((device int8_t *)V8 + ((ulong)gh * R + kb) * 256, dextents<int32_t, 2>(256, SUB),
                                                                      array<int32_t, 2>{1, 256});
        pv.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto ix = cO.get_multidimensional_index(i);
        OP[(slot * M + ix[1]) * 256 + ix[0]] = cO[i];
    }
    if (wr && sgi == 0) { MP[slot * M + rA] = mA; MP[slot * M + rB] = mB; LP[slot * M + rA] = lA; LP[slot * M + rB] = lB; }
}

kernel void attn_combine_gateT(device const float *OP [[buffer(0)]],
                               device const float *MP [[buffer(1)]],
                               device const float *LP [[buffer(2)]],
                               device const float *qg [[buffer(3)]],
                               device float *on [[buffer(4)]],
                               constant AttnPrm &p [[buffer(5)]],
                               uint3 gid [[thread_position_in_grid]]) {
    constexpr uint QROWS = 6 * T_VAL, QSP = QROWS / 16;
    uint d = gid.x, j = gid.y, gh = gid.z;
    if (d >= 256 || j >= QROWS || gh >= 2) return;
    uint qi = j >> 4, r = j & 15u;
    uint h = gh * 6 + (j / T), t = j & (T_VAL - 1u);
    float Mx = -INFINITY;
    for (uint c = 0; c < p.nc; c++) Mx = max(Mx, MP[((gh * p.nc + c) * QSP + qi) * 16 + r]);
    float num = 0.0f, den = 0.0f;
    for (uint c = 0; c < p.nc; c++) {
        uint s = (gh * p.nc + c) * QSP + qi;
        float mc = MP[s * 16 + r];
        if (mc == -INFINITY) continue;
        float w = exp(mc - Mx);
        num += w * OP[(s * 16 + r) * 256 + d];
        den += w * LP[s * 16 + r];
    }
    float gv = qg[(h * 512 + 256 + d) * T + t];
    on[(h * 256 + d) * T + t] = (num / den) / (1.0f + exp(-gv));
}

// Compact accepted KV rows p0 + commit_path[m] -> p0 + m in place (sequential m = 0..k1-1 since path[m] >= m)
kernel void attn_compact_kv(device int8_t *K8 [[buffer(0)]],
                            device half *KS [[buffer(1)]],
                            device int8_t *V8 [[buffer(2)]],
                            device half *VS [[buffer(3)]],
                            constant TreeGDNPrm &tp [[buffer(4)]],
                            constant uint &p0 [[buffer(5)]],
                            constant uint &Lmax [[buffer(6)]],
                            device uchar *Vf [[buffer(7)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, kh = gid.y;
    if (d >= 256 || kh >= 2) return;
    uint k1 = tp.commit_len;
    for (uint m = 0; m < k1; m++) {
        uint src = tp.commit_path[m];
        if (src == m) continue;
        K8[(kh * 256 + d) * Lmax + (p0 + m)] = K8[(kh * 256 + d) * Lmax + (p0 + src)];
        V8[(kh * Lmax + (p0 + m)) * 256 + d] = V8[(kh * Lmax + (p0 + src)) * 256 + d];
        Vf[f8idx(kh, d, Lmax, p0 + m)] = Vf[f8idx(kh, d, Lmax, p0 + src)];
        if (d == 0) {
            KS[kh * Lmax + (p0 + m)] = KS[kh * Lmax + (p0 + src)];
            VS[kh * Lmax + (p0 + m)] = VS[kh * Lmax + (p0 + src)];
        }
    }
}

// Convert INT8 V8/VS rows [r0..r0+nr-1] -> FP8 Vf layout (used on PUSH_KV so Vf stays in sync!).
kernel void kv8_v_to_f8v(device const int8_t *V8 [[buffer(0)]],
                         device const half *VS [[buffer(1)]],
                         device uchar *Vf [[buffer(2)]],
                         constant uint &r0 [[buffer(3)]],
                         constant uint &Lmax [[buffer(4)]],
                         uint3 p [[thread_position_in_grid]]) {
    uint d = p.x, r = p.y, h = p.z;
    uint row = r0 + r;
    Vf[f8idx(h, d, Lmax, row)] = f2e4m3(float(V8[(h * Lmax + row) * 256 + d]) * float(VS[h * Lmax + row]));
}

// ---- 8. 1-SIMD GPU clock keep-alive --------------------------------------------------------------------------------
kernel void ka_spin(device float *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float a = float(i) * 1e-6f, b = 1.0001f, c = 0.9999f;
    for (uint j = 0; j < n; j++) { a = fma(a, b, c); b = fma(b, c, a); }
    if (a == 1234.5f) o[i & 1023u] = b;
}

// ---- 9. Option B: Unified TP2 T=64/128 Prefill Half-Mixer + Fused Glue Kernels (in-place CS/S and K8/KS/V8/VS) -----
#if T_VAL >= 64

// Coalesced RMSNorm partial sums (optional 3-way residual add) + 2-barrier simd_shuffle_xor Kronecker H32xH32 FWHT.
// rms_part3_pf64 grid: (16, T_VAL/32, 1) x 256 threads; rms_fwht4_pf64 grid: (5, T_VAL/4, 1) x 256 threads.
kernel void rms_part3_pf64(device half *x [[buffer(0)]],
                           device const half *r0 [[buffer(1)]],
                           device const half *r1 [[buffer(2)]],
                           device float *part [[buffer(3)]],
                           constant uint &add_res [[buffer(4)]],
                           uint2 gr [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
#if T_VAL >= 128
    threadgroup float4 p[8 * 32];
    uint ch = gr.x, tb = gr.y;
    uint tl = tid & 31u, g = tid >> 5;
    uint t0 = tb * 128u + tl * 4u;
    float4 s = float4(0.0f);
    uint c0 = ch * 320u + g * 40u;
    for (uint c = c0; c < c0 + 40u; c++) {
        ulong e = (ulong)c * T_VAL + t0;
        float4 v = float4(*(device const half4 *)(x + e));
        if (add_res) {
            v += float4(*(device const half4 *)(r0 + e)) + float4(*(device const half4 *)(r1 + e));
            *(device half4 *)(x + e) = half4(v);
        }
        s += v * v;
    }
    p[g * 32u + tl] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float4 tot = float4(0.0f);
        for (uint k = 0; k < 8; k++) tot += p[k * 32u + tl];
        *(device float4 *)(part + ch * T_VAL + t0) = tot;
    }
#else
    threadgroup float p[8 * 32];
    uint ch = gr.x, tb = gr.y;
    uint tl = tid & 31u, g = tid >> 5;
    uint t = tb * 32u + tl;
    float s = 0.0f;
    uint c0 = ch * 320u + g * 40u;
    for (uint c = c0; c < c0 + 40u; c++) {
        uint e = c * T_VAL + t;
        float v = float(x[e]);
        if (add_res) { v += float(r0[e]) + float(r1[e]); x[e] = half(v); }
        s += v * v;
    }
    p[g * 32u + tl] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
        float tot = 0.0f;
        for (uint k = 0; k < 8; k++) tot += p[k * 32u + tl];
        part[ch * T_VAL + t] = tot;
    }
#endif
}

#if T_VAL >= 128
// Coalesced 8-token Kronecker H32xH32 RMS+FWHT (16 KB TG = 2 TGs/core, symmetric 1/sqrt(32) scale for full fp16 precision!)
// Grid: (5, T_VAL/8, 1) x 256 threads
kernel void rms_fwht8_pf64(device const half *x [[buffer(0)]],
                           device const float *w [[buffer(1)]],
                           device const float *signs [[buffer(2)]],
                           device half *hrot [[buffer(3)]],
                           device half *h16 [[buffer(4)]],
                           device const float *part [[buffer(5)]],
                           constant float &eps [[buffer(6)]],
                           constant uint &write_h16 [[buffer(7)]],
                           uint2 g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sl [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half v[1024 * 8];
    uint b = g.x, t0 = g.y * 8u;
    uint grp = tid >> 1, sub = tid & 1u;
    float4 s4 = float4(0.0f);
    for (uint j = 0; j < 16u; j++) s4 += *(device const float4 *)(part + j * T_VAL + t0 + sub * 4u);
    float4 r4 = rsqrt(s4 / 5120.0f + eps);
    for (uint k = 0; k < 8u; k++) {
        uint idx = k * 128u + grp;
        uint c = b * 1024u + idx;
        ulong off = (ulong)c * T_VAL + t0 + sub * 4u;
        float4 val = float4(*(device const half4 *)(x + off)) * r4 * w[c];
        if (write_h16) *(device half4 *)(h16 + off) = half4(val);
        *(threadgroup half4 *)(v + idx * 8u + sub * 4u) = half4(val * signs[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr float INV_SQRT32 = 0.17677669529663687f;
    for (uint k = 0; k < 4u; k++) {
        uint row_blk = sg + k * 8u, idx = row_blk * 32u + sl;
        float4 v0 = float4(*(threadgroup half4 *)(v + idx * 8u));
        float4 v1 = float4(*(threadgroup half4 *)(v + idx * 8u + 4));
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 o0 = simd_shuffle_xor(v0, m), o1 = simd_shuffle_xor(v1, m);
            if (sl & m) { v0 = o0 - v0; v1 = o1 - v1; } else { v0 = v0 + o0; v1 = v1 + o1; }
        }
        *(threadgroup half4 *)(v + idx * 8u)     = half4(v0 * INV_SQRT32);
        *(threadgroup half4 *)(v + idx * 8u + 4) = half4(v1 * INV_SQRT32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 4u; k++) {
        uint col = sg + k * 8u, idx = sl * 32u + col;
        float4 v0 = float4(*(threadgroup half4 *)(v + idx * 8u));
        float4 v1 = float4(*(threadgroup half4 *)(v + idx * 8u + 4));
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 o0 = simd_shuffle_xor(v0, m), o1 = simd_shuffle_xor(v1, m);
            if (sl & m) { v0 = o0 - v0; v1 = o1 - v1; } else { v0 = v0 + o0; v1 = v1 + o1; }
        }
        *(threadgroup half4 *)(v + idx * 8u)     = half4(v0 * INV_SQRT32);
        *(threadgroup half4 *)(v + idx * 8u + 4) = half4(v1 * INV_SQRT32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 8u; k++) {
        uint idx = k * 128u + grp;
        ulong off = (ulong)(b * 1024u + idx) * T_VAL + t0 + sub * 4u;
        *(device half4 *)(hrot + off) = *(threadgroup half4 *)(v + idx * 8u + sub * 4u);
    }
}
#endif

kernel void rms_fwht4_pf64(device const half *x [[buffer(0)]],
                           device const float *w [[buffer(1)]],
                           device const float *signs [[buffer(2)]],
                           device half *hrot [[buffer(3)]],
                           device half *h16 [[buffer(4)]],
                           device const float *part [[buffer(5)]],
                           constant float &eps [[buffer(6)]],
                           constant uint &write_h16 [[buffer(7)]],
                           uint2 g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sl [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 v[32 * 32];
    threadgroup float rr[4];
    uint b = g.x, t0 = g.y * 4u;
    if (tid < 4u) {
        float s = 0.0f;
        for (uint j = 0; j < 16u; j++) s += part[j * T_VAL + t0 + tid];
        rr[tid] = rsqrt(s / 5120.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 r = float4(rr[0], rr[1], rr[2], rr[3]);
    for (uint k = 0; k < 4u; k++) {
        uint row_blk = sg + k * 8u;
        uint idx = row_blk * 32u + sl;
        uint c = b * 1024u + idx;
        ulong off = (ulong)c * T_VAL + t0;
        float4 val = float4(*(device const half4 *)(x + off)) * r * w[c];
        if (write_h16) *(device half4 *)(h16 + off) = half4(val);
        val *= signs[c];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 other = simd_shuffle_xor(val, m);
            val = (sl & m) ? (other - val) : (val + other);
        }
        v[row_blk * 32u + sl] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 4u; k++) {
        uint col = sg + k * 8u;
        float4 val = v[sl * 32u + col];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 other = simd_shuffle_xor(val, m);
            val = (sl & m) ? (other - val) : (val + other);
        }
        uint idx = sl * 32u + col;
        ulong off = (ulong)(b * 1024u + idx) * T_VAL + t0;
        *(device half4 *)(hrot + off) = half4(val * 0.03125f);
    }
}

// Fused gdn_norm + 1-barrier Kronecker H32xH32 FWHT (24 heads = 3072 ch, 16KB TG = 2 TG/core!):
// Each simdgroup sg=0..7 owns one 128-dim head -> zero barrier for RMSNorm! Grid: (3, T_VAL/4, 1) x 256 threads.
kernel void gdn_norm_fwht4_pf64(device const float *O [[buffer(0)]],
                                device const float *z [[buffer(1)]],
                                device const float *nw [[buffer(2)]],
                                device const float *signs [[buffer(3)]],
                                device half *orot [[buffer(4)]],
                                constant float &eps [[buffer(5)]],
                                uint2 g [[threadgroup_position_in_grid]],
                                uint sl [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 v[32 * 32];
    uint b = g.x, t0 = g.y * 4u;
    uint h = b * 8u + sg;
    float4 ov[4];
    float4 ss = float4(0.0f);
    #pragma unroll
    for (uint k = 0; k < 4u; k++) {
        uint d = k * 32u + sl;
        ulong o0 = (ulong)(h * T_VAL + t0) * 128ul + d;
        float4 x = float4(O[o0], O[o0 + 128ul], O[o0 + 256ul], O[o0 + 384ul]);
        ov[k] = x;
        ss += x * x;
    }
    float4 tot = float4(simd_sum(ss.x), simd_sum(ss.y), simd_sum(ss.z), simd_sum(ss.w));
    float4 r = rsqrt(tot / 128.0f + eps);
    #pragma unroll
    for (uint k = 0; k < 4u; k++) {
        uint d = k * 32u + sl;
        uint c = h * 128u + d;
        float4 zv = *(device const float4 *)(z + (ulong)c * T_VAL + t0);
        float4 sg4 = float4(silu_f(zv.x), silu_f(zv.y), silu_f(zv.z), silu_f(zv.w));
        float4 val = ov[k] * r * nw[d] * sg4 * signs[c];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 other = simd_shuffle_xor(val, m);
            val = (sl & m) ? (other - val) : (val + other);
        }
        v[(sg * 4u + k) * 32u + sl] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint k = 0; k < 4u; k++) {
        uint col = sg + k * 8u;
        float4 val = v[sl * 32u + col];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 other = simd_shuffle_xor(val, m);
            val = (sl & m) ? (other - val) : (val + other);
        }
        uint idx = sl * 32u + col;
        *(device half4 *)(orot + (ulong)(b * 1024u + idx) * T_VAL + t0) = half4(val * 0.03125f);
    }
}

// Fused SwiGLU + block-Hadamard fwht4 for GPU FFN slice: grid (F_gpu/1024, T_VAL/4, 1) x 512 threads.
kernel void swiglu_fwht4_pf64(device const float *g [[buffer(0)]],
                              device const float *u [[buffer(1)]],
                              device const float *signs [[buffer(2)]],
                              device half *orot [[buffer(3)]],
                              uint2 gr [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[4 * 1024];
    uint b = gr.x, t0 = gr.y * 4;
    for (uint idx = tid; idx < 4096; idx += 512) {
        uint i = idx >> 2, tt = idx & 3u, e = (b * 1024 + i) * T_VAL + t0 + tt;
        v[tt * 1024 + i] = silu_f(g[e]) * u[e] * signs[b * 1024 + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < 1024; h <<= 1) {
        uint i = (tid / h) * 2 * h + (tid % h), j = i + h;
        for (uint tt = 0; tt < 4; tt++) {
            float a = v[tt * 1024 + i], c = v[tt * 1024 + j];
            v[tt * 1024 + i] = a + c; v[tt * 1024 + j] = a - c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint idx = tid; idx < 4096; idx += 512) {
        uint i = idx >> 2, tt = idx & 3u;
        orot[(b * 1024 + i) * T_VAL + t0 + tt] = half(v[tt * 1024 + i] * 0.03125f);
    }
}

// Fast 4-token-per-TG Kronecker H32xH32 FWHT (for Attn out 3072 ch): grid (3, T_VAL/4, 1) x 256 threads.
kernel void fwht4_pf64(device const float *x [[buffer(0)]],
                       device const float *signs [[buffer(1)]],
                       device half *y [[buffer(2)]],
                       uint2 g [[threadgroup_position_in_grid]],
                       uint sl [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 v[32 * 32];
    uint b = g.x, t0 = g.y * 4u;
    for (uint k = 0; k < 4u; k++) {
        uint row_blk = sg + k * 8u;
        uint idx = row_blk * 32u + sl;
        uint c = b * 1024u + idx;
        float4 val = *(device const float4 *)(x + (ulong)c * T_VAL + t0) * signs[c];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 other = simd_shuffle_xor(val, m);
            val = (sl & m) ? (other - val) : (val + other);
        }
        v[row_blk * 32u + sl] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < 4u; k++) {
        uint col = sg + k * 8u;
        float4 val = v[sl * 32u + col];
        #pragma unroll
        for (uint m = 1u; m < 32u; m <<= 1) {
            float4 other = simd_shuffle_xor(val, m);
            val = (sl & m) ? (other - val) : (val + other);
        }
        uint idx = sl * 32u + col;
        *(device half4 *)(y + (ulong)(b * 1024u + idx) * T_VAL + t0) = half4(val * 0.03125f);
    }
}

// GDN gates with valid-row mask nv (1..T_VAL): padded rows t >= nv get beta=0, dec=1 so S stays unchanged.
kernel void gdn_gates_pf64(device const float *ab [[buffer(0)]],
                           device const float *dt [[buffer(1)]],
                           device const float *neg_a [[buffer(2)]],
                           device float *beta [[buffer(3)]],
                           device float *dec [[buffer(4)]],
                           constant uint &nv [[buffer(5)]],
                           uint2 p [[thread_position_in_grid]]) {
    uint h = p.x, t = p.y;
    if (h >= 24 || t >= T_VAL) return;
    if (t >= nv) { beta[h * T_VAL + t] = 0.0f; dec[h * T_VAL + t] = 1.0f; return; }
    float b = ab[h * T_VAL + t];
    float a = ab[(32 + h) * T_VAL + t] + dt[h];
    float sp = a > 20.0f ? a : log(1.0f + exp(a));
    beta[h * T_VAL + t] = 1.0f / (1.0f + exp(-b));
    dec[h * T_VAL + t] = exp(sp * neg_a[h]);
}

// Half-width (CDIM=5120: 8Q + 8K + 24V) fused causal depthwise conv1d + SiLU + Q/K L2-norm + exact nv CS update.
// Grid: (40, T_VAL/16, 1) x 128 threads (TB = 16 time steps per threadgroup in y).
kernel void gdn_conv_qkv_pf64(device const float *qkv [[buffer(0)]],
                              device float *CS [[buffer(1)]],
                              device const float *cw [[buffer(2)]],
                              device float *qh [[buffer(3)]],
                              device float *kh [[buffer(4)]],
                              device float *vh [[buffer(5)]],
                              constant uint &nv [[buffer(6)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              uint d [[thread_index_in_threadgroup]],
                              uint sl [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint CDIM = 5120, TB = 16;
    threadgroup float part[TB][4];
    uint h = g.x, t0 = g.y * TB, c = h * 128 + d;
    float r[TB + 3], cv[TB];
    for (uint j = 0; j < 3; j++) r[j] = (t0 == 0) ? CS[j * CDIM + c] : qkv[c * T_VAL + t0 - 3 + j];
    for (uint t = 0; t < TB; t++) r[t + 3] = qkv[c * T_VAL + t0 + t];
    float w0 = cw[c], w1 = cw[CDIM + c], w2 = cw[2 * CDIM + c], w3 = cw[3 * CDIM + c];
    for (uint t = 0; t < TB; t++) cv[t] = silu_f(r[t] * w0 + r[t + 1] * w1 + r[t + 2] * w2 + r[t + 3] * w3);
    if (t0 == 0) {
        float nc[3];
        for (uint j = 0; j < 3; j++) {
            int ix = int(nv) - 3 + int(j);
            nc[j] = (ix >= 0) ? qkv[c * T_VAL + uint(ix)] : r[3 + ix];
        }
        for (uint j = 0; j < 3; j++) CS[j * CDIM + c] = nc[j];
    }
    if (h < 16) {
        for (uint t = 0; t < TB; t++) {
            float s = simd_sum(cv[t] * cv[t]);
            if (sl == 0) part[t][sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < TB; t++) {
            float rn = rsqrt(part[t][0] + part[t][1] + part[t][2] + part[t][3] + 1e-6f);
            if (h < 8) qh[(h * T_VAL + t0 + t) * 128 + d] = cv[t] * rn * 0.08838834764831845f;
            else kh[((h - 8) * T_VAL + t0 + t) * 128 + d] = cv[t] * rn;
        }
    } else {
        uint vi = h - 16;
        for (uint t = 0; t < TB; t++) vh[(vi * T_VAL + t0 + t) * 128 + d] = cv[t];
    }
}

// Half-width (24 V-heads) double-buffered float4 pipelined GDN recurrence (reads/writes S ONCE per T_VAL tokens!).
// Grid: (24, 4, 1) x 128 threads.
kernel void gdn_rec_pf64(device const float *q [[buffer(0)]],
                         device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]],
                         device const float *dec [[buffer(3)]],
                         device const float *beta [[buffer(4)]],
                         device float *S [[buffer(5)]],
                         device float *o [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 kt[2][32], qt[2][32];
    uint h = tg.x, i = tg.y * 32 + (tid >> 2), l = tid & 3u, kh = h / 3;
    float s[32];
    for (uint j = 0; j < 32; j++) s[j] = S[(h * 128 + i) * 128 + l * 32 + j];
    ((threadgroup float *)kt[0])[tid] = k[(kh * T_VAL) * 128 + tid];
    ((threadgroup float *)qt[0])[tid] = q[(kh * T_VAL) * 128 + tid];
    float gt = dec[h * T_VAL], bt = beta[h * T_VAL], vt = v[(h * T_VAL) * 128 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < T_VAL; t++) {
        uint b = t & 1u, tn = min(t + 1u, uint(T_VAL - 1));
        float kn = k[(kh * T_VAL + tn) * 128 + tid], qn = q[(kh * T_VAL + tn) * 128 + tid];
        float gn = dec[h * T_VAL + tn], bn = beta[h * T_VAL + tn], vn = v[(h * T_VAL + tn) * 128 + i];
        threadgroup const float4 *kb = kt[b] + l * 8, *qb = qt[b] + l * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; j++) {
            float4 kk = kb[j];
            uint jj = 4 * j;
            s[jj] *= gt; s[jj + 1] *= gt; s[jj + 2] *= gt; s[jj + 3] *= gt;
            d0 += s[jj] * kk.x; d1 += s[jj + 1] * kk.y; d2 += s[jj + 2] * kk.z; d3 += s[jj + 3] * kk.w;
        }
        float dot = quad_sum((d0 + d1) + (d2 + d3));
        float u = bt * (vt - dot);
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; j++) {
            float4 kk = kb[j], qq = qb[j];
            uint jj = 4 * j;
            s[jj] += u * kk.x; s[jj + 1] += u * kk.y; s[jj + 2] += u * kk.z; s[jj + 3] += u * kk.w;
            r0 += s[jj] * qq.x; r1 += s[jj + 1] * qq.y; r2 += s[jj + 2] * qq.z; r3 += s[jj + 3] * qq.w;
        }
        float out = quad_sum((r0 + r1) + (r2 + r3));
        if (l == 0) o[(h * T_VAL + t) * 128 + i] = out;
        ((threadgroup float *)kt[b ^ 1u])[tid] = kn;
        ((threadgroup float *)qt[b ^ 1u])[tid] = qn;
        gt = gn; bt = bn; vt = vn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 32; j++) S[(h * 128 + i) * 128 + l * 32 + j] = s[j];
}

// Block-64x128 INT8 FlashAttention QK over contiguous TP2 K8/KS (0 KB tile TG -> 3.35x faster than 64x64+16KB TG!).
// Grid for attn_qk8_pf64: (6*(T_sub/64), (n + 127) / 128, 2) x 128 threads (or swapped for T_VAL < 256).
kernel void attn_qk8_pf64(device int8_t *Q8 [[buffer(0)]],
                          device int8_t *K8 [[buffer(1)]],
                          device half *S [[buffer(2)]],
                          device const float *QS [[buffer(3)]],
                          device const half *KS [[buffer(4)]],
                          constant uint &Lmax [[buffer(5)]],
                          constant uint &a [[buffer(6)]],
                          constant uint &TK [[buffer(7)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float qs_s[64], ks_s[128];
#if T_VAL >= 256
    uint rt = tg.x, kt = tg.y, gh = tg.z;
    uint r0 = gh * (6u * 128u) + rt * 64u;
#else
    uint kt = tg.x, rt = tg.y, gh = tg.z;
    uint r0 = gh * (6u * T_VAL) + rt * 64u;
#endif
    uint k_col = a + kt * 128u;
    if (tid < 64u) qs_s[tid] = QS[r0 + tid];
    ks_s[tid] = ((k_col + tid) < Lmax) ? float(KS[(ulong)gh * Lmax + k_col + tid]) : 0.0f;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tQ(Q8 + (ulong)r0 * 256u, dextents<int32_t, 2>(256, 64));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK(K8 + (ulong)gh * 256u * Lmax + k_col,
                                                                  dextents<int32_t, 2>(128, 256),
                                                                  array<int32_t, 2>{1, int(Lmax)});
    constexpr auto d = matmul2d_descriptor(64, 128, 256, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cI = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), int32_t>();
    op.run(tQ, tK, cI);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < cI.get_capacity(); ++i) {
        if (!cI.is_valid_element(i)) continue;
        auto ix = cI.get_multidimensional_index(i);
        S[(ulong)(r0 + uint(ix[1])) * TK + kt * 128u + uint(ix[0])] = half(float(cI[i]) * qs_s[ix[1]] * ks_s[ix[0]]);
    }
}

// Single-read register-cached softmax over already-KS-scaled scores (TK <= 2048), folding VS into P.
// Grid: (12 * T_VAL, 1, 1) x 256 threads.
kernel void attn_softmax8_pf64(device half *S [[buffer(0)]],
                               device float *st [[buffer(1)]],
                               device const half *VS [[buffer(2)]],
                               constant uint &Lmax [[buffer(3)]],
                               constant uint &a [[buffer(4)]],
                               constant uint &n [[buffer(5)]],
                               constant uint &p0 [[buffer(6)]],
                               constant uint &TK [[buffer(7)]],
                               uint r [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sl [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    uint gh = r / (6u * T_VAL);
    device half *row = S + r * TK;
    device const half *vs = VS + (ulong)gh * Lmax + a;
    int lim = int(p0 + (r & (T_VAL - 1u)) + 1) - int(a);
    uint nv = uint(clamp(lim, 0, int(n)));
    float sv[8];
    float m = -INFINITY;
    #pragma unroll
    for (uint k = 0; k < 8; k++) {
        uint j = tid + 256u * k;
        float x = (j < nv) ? float(row[j]) : -INFINITY;
        sv[k] = x;
        m = max(m, x);
    }
    m = simd_max(m);
    if (sl == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = part[0];
    for (uint i = 1; i < 8; i++) m = max(m, part[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; k++) {
        uint j = tid + 256u * k;
        if (j >= n) break;
        float e = (j < nv && m > -INFINITY) ? exp(sv[k] - m) : 0.0f;
        row[j] = half(e * float(vs[j]) * 4096.0f);
        s += e;
    }
    s = simd_sum(s);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += part[i];
        st[2 * r] = m;
        st[2 * r + 1] = tot * 4096.0f;
    }
}

// 48/96-TG native Metal 4.1 matmul2d(half P*VS*4096, int8_t V8): Grid: (4, 6*(T_VAL/64), 2) x 128 threads.
kernel void attn_pv8_pf64(device half *P [[buffer(0)]],
                          device int8_t *V8 [[buffer(1)]],
                          device float *O [[buffer(2)]],
                          constant uint &Lmax [[buffer(3)]],
                          constant uint &a [[buffer(4)]],
                          constant uint &n [[buffer(5)]],
                          constant uint &TK [[buffer(6)]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
    uint dt = tg.x, rt = tg.y, gh = tg.z;
    uint r0 = gh * (6u * T_VAL) + rt * 64u;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tP(P + r0 * TK, dextents<int32_t, 2>(int(n), 64),
                                                                array<int32_t, 2>{1, int(TK)});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tV(V8 + ((ulong)gh * Lmax + a) * 256 + dt * 64,
                                                                  dextents<int32_t, 2>(64, int(n)),
                                                                  array<int32_t, 2>{1, 256});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(O + r0 * 256 + dt * 64, dextents<int32_t, 2>(64, 64),
                                                                 array<int32_t, 2>{1, 256});
    constexpr auto d = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroups<4>> op;
    op.run(tP, tV, tO);
}

// Online softmax tile merge + final gate into on[(h*256+d)*T_VAL + t].
// Grid: (12 * T_VAL, 1, 1) x 256 threads (1 thread per head-dim d=0..255).
kernel void attn_merge_pf64(device const float *O_tile [[buffer(0)]],
                            device const float *st_tile [[buffer(1)]],
                            device float *O_acc [[buffer(2)]],
                            device float *st_acc [[buffer(3)]],
                            device const float *qg [[buffer(4)]],
                            device float *on [[buffer(5)]],
                            constant uint &is_first [[buffer(6)]],
                            constant uint &is_last [[buffer(7)]],
                            uint r [[threadgroup_position_in_grid]],
                            uint d [[thread_index_in_threadgroup]]) {
    float mt = st_tile[2 * r], lt = st_tile[2 * r + 1];
    float ot = O_tile[r * 256 + d];
    float oa, ma, la;
    if (is_first) {
        oa = ot; ma = mt; la = lt;
    } else {
        float mp = st_acc[2 * r], lp = st_acc[2 * r + 1];
        float op = O_acc[r * 256 + d];
        ma = max(mp, mt);
        float wp = (mp > -INFINITY && ma > -INFINITY) ? exp(mp - ma) : 0.0f;
        float wt = (mt > -INFINITY && ma > -INFINITY) ? exp(mt - ma) : 0.0f;
        oa = op * wp + ot * wt;
        la = lp * wp + lt * wt;
    }
    if (!is_last) {
        O_acc[r * 256 + d] = oa;
        if (d == 0) { st_acc[2 * r] = ma; st_acc[2 * r + 1] = la; }
    } else {
#if T_VAL >= 256
        uint h = r / 128u, t = (is_last - 1u) * 128u + (r & 127u);
        float gv = qg[(h * 512 + 256 + d) * T_VAL + t];
        on[(h * 256 + d) * T_VAL + t] = (la > 0.0f ? (oa / la) : 0.0f) / (1.0f + exp(-gv));
#else
        uint h = r / T_VAL, t = r & (T_VAL - 1u);
        float gv = qg[(h * 512 + 256 + d) * T_VAL + t];
        on[(h * 256 + d) * T_VAL + t] = (la > 0.0f ? (oa / la) : 0.0f) / (1.0f + exp(-gv));
#endif
    }
}

// ---- 9b. Fast 48-TG FP8 (e4m3) x FP8 (e4m3) Prefill Attention (vectorized half4/uchar4 softmax, TK <= 2048) ---------
// Grid: (12 * T_VAL, 1, 1) x 256 threads.
kernel void attn_softmax8_f8_pf64(device const half *S [[buffer(0)]],
                                  device uchar *P8 [[buffer(1)]],
                                  device float *st [[buffer(2)]],
                                  constant uint &a [[buffer(3)]],
                                  constant uint &n [[buffer(4)]],
                                  constant uint &p0 [[buffer(5)]],
                                  constant uint &TK [[buffer(6)]],
                                  uint r [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sl [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    device const half *row = S + r * TK;
    device uchar *prow = P8 + r * n;
#if T_VAL >= 256
    int lim = int(p0 + (r & 127u) + 1) - int(a);
#else
    int lim = int(p0 + (r & (T_VAL - 1u)) + 1) - int(a);
#endif
    uint nv = uint(clamp(lim, 0, int(n)));
    if ((n & 3u) == 0u) {
        device const half4 *row4 = (device const half4 *)row;
        device uchar4 *prow4 = (device uchar4 *)prow;
        uint nv4 = nv >> 2, n4 = n >> 2;
        half4 sv[2];
        half4 mh4 = half4(-INFINITY);
        #pragma unroll
        for (uint k = 0; k < 2; k++) {
            uint j4 = tid + 256u * k;
            half4 x = half4(-INFINITY);
            if (j4 < nv4) {
                x = row4[j4];
            } else if (j4 * 4u < nv) {
                uint j0 = j4 * 4u;
                x = half4((j0 < nv) ? row[j0] : half(-INFINITY),
                          (j0 + 1 < nv) ? row[j0 + 1] : half(-INFINITY),
                          (j0 + 2 < nv) ? row[j0 + 2] : half(-INFINITY),
                          (j0 + 3 < nv) ? row[j0 + 3] : half(-INFINITY));
            }
            sv[k] = x;
            mh4 = max(mh4, x);
        }
        float m = simd_max(float(max(max(mh4.x, mh4.y), max(mh4.z, mh4.w))));
        if (sl == 0) part[sg] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m = part[0];
        for (uint i = 1; i < 8; i++) m = max(m, part[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half4 m16 = half4(half(m));
        float s = 0.0f;
        bool valid_m = (m > -INFINITY);
        #pragma unroll
        for (uint k = 0; k < 2; k++) {
            uint j4 = tid + 256u * k;
            if (j4 >= n4) break;
            half4 e = valid_m ? exp(sv[k] - m16) : half4(0.0h);
            if (j4 >= nv4) {
                uint j0 = j4 * 4u;
                e = half4((j0 < nv) ? e.x : 0.0h, (j0 + 1 < nv) ? e.y : 0.0h,
                          (j0 + 2 < nv) ? e.z : 0.0h, (j0 + 3 < nv) ? e.w : 0.0h);
            }
            half4 es = e * 256.0h;
            prow4[j4] = uchar4(uchar(e4m3_h(es.x)), uchar(e4m3_h(es.y)), uchar(e4m3_h(es.z)), uchar(e4m3_h(es.w)));
            s += float(e.x) + float(e.y) + float(e.z) + float(e.w);
        }
        s = simd_sum(s);
        if (sl == 0) part[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (uint i = 0; i < 8; i++) tot += part[i];
            st[2 * r] = m;
            st[2 * r + 1] = tot * 256.0f;
        }
        return;
    }
    half sv[8];
    half mh = -INFINITY;
    #pragma unroll
    for (uint k = 0; k < 8; k++) {
        uint j = tid + 256u * k;
        half x = (j < nv) ? row[j] : half(-INFINITY);
        sv[k] = x;
        mh = max(mh, x);
    }
    float m = simd_max(float(mh));
    if (sl == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = part[0];
    for (uint i = 1; i < 8; i++) m = max(m, part[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    half m16 = half(m);
    float s = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; k++) {
        uint j = tid + 256u * k;
        if (j >= n) break;
        half e = (j < nv && m > -INFINITY) ? exp(sv[k] - m16) : 0.0h;
        prow[j] = uchar(e4m3_h(e * 256.0h));
        s += float(e);
    }
    s = simd_sum(s);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += part[i];
        st[2 * r] = m;
        st[2 * r + 1] = tot * 256.0f;
    }
}

// 48-TG native Metal 4.1 FP8 x FP8 matmul2d(128x64 for T=128, 64x64 for T=64): Grid: (4, 6, 2) x 128 threads.
kernel void attn_pv_f8_pf64(device uchar *P8 [[buffer(0)]],
                            device uchar *Vf [[buffer(1)]],
                            device float *O [[buffer(2)]],
                            constant uint &Lmax [[buffer(3)]],
                            constant uint &a [[buffer(4)]],
                            constant uint &n [[buffer(5)]],
                            uint3 tg [[threadgroup_position_in_grid]]) {
    uint dt = tg.x, rt = tg.y, gh = tg.z;
    using TF = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
#if T_VAL >= 128
    uint r0 = gh * (6u * 128u) + rt * 128u;
    TF tP((typename TF::data_handle_type)(P8 + (ulong)r0 * n), dextents<int32_t, 2>(int(n), 128));
    TF tV((typename TF::data_handle_type)(Vf + ((ulong)(gh * 4u + dt) * Lmax + a) * 64u), dextents<int32_t, 2>(64, int(n)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(O + (ulong)r0 * 256ul + dt * 64, dextents<int32_t, 2>(64, 128),
                                                                 array<int32_t, 2>{1, 256});
    constexpr auto d = matmul2d_descriptor(128, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroups<4>> op;
    op.run(tP, tV, tO);
#else
    uint r0 = gh * (6u * T_VAL) + rt * 64u;
    TF tP((typename TF::data_handle_type)(P8 + r0 * n), dextents<int32_t, 2>(int(n), 64));
    TF tV((typename TF::data_handle_type)(Vf + ((ulong)(gh * 4u + dt) * Lmax + a) * 64u), dextents<int32_t, 2>(64, int(n)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(O + r0 * 256 + dt * 64, dextents<int32_t, 2>(64, 64),
                                                                 array<int32_t, 2>{1, 256});
    constexpr auto d = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroups<4>> op;
    op.run(tP, tV, tO);
#endif
}

#if T_VAL >= 128
// Fused FP8xFP8 PV + online softmax tile merge + final gate (race-free ping-pong st_in/st_out, eliminates O_tile & attn_merge!)
kernel void attn_pv_f8_fused_pf64(device uchar *P8 [[buffer(0)]],
                                  device uchar *Vf [[buffer(1)]],
                                  device float *O_acc [[buffer(2)]],
                                  device const float *st_tile [[buffer(3)]],
                                  device const float *st_in [[buffer(4)]],
                                  device float *st_out [[buffer(5)]],
                                  device const float *qg [[buffer(6)]],
                                  device float *on [[buffer(7)]],
                                  constant uint &Lmax [[buffer(8)]],
                                  constant uint &a [[buffer(9)]],
                                  constant uint &n [[buffer(10)]],
                                  constant uint &is_first [[buffer(11)]],
                                  constant uint &is_last [[buffer(12)]],
                                  uint3 tg [[threadgroup_position_in_grid]]) {
    uint dt = tg.x, rt = tg.y, gh = tg.z;
    uint r0 = gh * (6u * 128u) + rt * 128u;
    using TF = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
    TF tP((typename TF::data_handle_type)(P8 + (ulong)r0 * n), dextents<int32_t, 2>(int(n), 128));
    TF tV((typename TF::data_handle_type)(Vf + ((ulong)(gh * 4u + dt) * Lmax + a) * 64u), dextents<int32_t, 2>(64, int(n)));
    constexpr auto d = matmul2d_descriptor(128, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cO = op.template get_destination_cooperative_tensor<TF, TF, float>();
    op.run(tP, tV, cO);
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto ix = cO.get_multidimensional_index(i);
        uint r = r0 + uint(ix[1]), col = dt * 64u + uint(ix[0]);
        float mt = st_tile[2u * r], lt = st_tile[2u * r + 1u];
        float ot = cO[i];
        float oa, ma, la;
        if (is_first) {
            oa = ot; ma = mt; la = lt;
        } else {
            float mp = st_in[2u * r], lp = st_in[2u * r + 1u];
            float o_prev = O_acc[(ulong)r * 256u + col];
            ma = max(mp, mt);
            float wp = (mp > -INFINITY && ma > -INFINITY) ? exp(mp - ma) : 0.0f;
            float wt = (mt > -INFINITY && ma > -INFINITY) ? exp(mt - ma) : 0.0f;
            oa = o_prev * wp + ot * wt;
            la = lp * wp + lt * wt;
        }
        if (!is_last) {
            O_acc[(ulong)r * 256u + col] = oa;
            if (col == 0u) { st_out[2u * r] = ma; st_out[2u * r + 1u] = la; }
        } else {
#if T_VAL >= 256
            uint h = r / 128u, t = (is_last - 1u) * 128u + (r & 127u);
#else
            uint h = r / T_VAL, t = r & (T_VAL - 1u);
#endif
            float gv = qg[(h * 512u + 256u + col) * T_VAL + t];
            on[(h * 256u + col) * T_VAL + t] = (la > 0.0f ? (oa / la) : 0.0f) / (1.0f + exp(-gv));
        }
    }
}
#endif

#endif // T_VAL >= 64
