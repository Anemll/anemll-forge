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

// Half-precision input variant: halves ffn_g/u DRAM writes & reads (ffn_g/u written as fp16)!
kernel void swiglu_fwht_dec4_h16(device const half *gg [[buffer(0)]],
                                 device const half *uu [[buffer(1)]],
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
        float4 val = silu4_dec(float4(*(device const half4 *)(gg + off))) * float4(*(device const half4 *)(uu + off)) * signs[c];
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
#if T_VAL <= 32
    threadgroup half2 tl[16];
    if (tid < 16u) tl[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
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

#if T_VAL <= 32
    uint2 bv = idx_tiled[base_tg];
    threadgroup half2 *dst = (threadgroup half2 *)ws + k_off * 32u + lr;
    for (uint ks = 0; ks < nK; ks++) {
        uint v0 = bv.x, v1 = bv.y;
        if (ks + 1u < nK) bv = idx_tiled[base_tg + (ulong)(ks + 1u) * 128ul];
        dst[0 * 32]  = tl[v0 & 15u];         dst[1 * 32]  = tl[(v0 >> 4) & 15u];
        dst[2 * 32]  = tl[(v0 >> 8) & 15u];  dst[3 * 32]  = tl[(v0 >> 12) & 15u];
        dst[4 * 32]  = tl[(v0 >> 16) & 15u]; dst[5 * 32]  = tl[(v0 >> 20) & 15u];
        dst[6 * 32]  = tl[(v0 >> 24) & 15u]; dst[7 * 32]  = tl[v0 >> 28];
        dst[8 * 32]  = tl[v1 & 15u];         dst[9 * 32]  = tl[(v1 >> 4) & 15u];
        dst[10 * 32] = tl[(v1 >> 8) & 15u];  dst[11 * 32] = tl[(v1 >> 12) & 15u];
        dst[12 * 32] = tl[(v1 >> 16) & 15u]; dst[13 * 32] = tl[(v1 >> 20) & 15u];
        dst[14 * 32] = tl[(v1 >> 24) & 15u]; dst[15 * 32] = tl[v1 >> 28];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TA tA(ws, dextents<int32_t, 2>(64, 64));
        TB tB((device half *)x + (ulong)ks * 64ul * T_VAL + t0, dextents<int32_t, 2>(TM, 64), array<int32_t, 2>{1, T_VAL});
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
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
#endif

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

#if T_VAL <= 32
// Single-SIMDgroup (32-thread) 2-buf 4 KB ws VQ2x16 + fused R_LR on existing 64x64 idx4t layout (0 threadgroup_barriers!)
kernel void vq2x16_mmT_lr_sg1_32(device const uint2 *idx_tiled [[buffer(0)]],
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
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 32 * 32]; // 4 KB double-buffered!
    threadgroup half2 tl[16];
    if (lane < 16u) tl[lane] = lut[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint tg64 = tg >> 1, sub = tg & 1u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nQ = K >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg64 * nQ * 32ul + (ulong)hk * 32ul + sub * 16u + lr16;

    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint2 bv = idx_tiled[base_tg];
    for (uint ks = 0; ks < nK32; ks++) {
        uint v0 = bv.x, v1 = bv.y;
        if (ks + 1u < nK32) bv = idx_tiled[base_tg + (ulong)(ks + 1u) * 64ul];
        threadgroup half2 *dst = (threadgroup half2 *)(ws + (ks & 1u) * 1024u) + (hk * 16u) * 16u + lr16;
        dst[0 * 16]  = tl[v0 & 15u];         dst[1 * 16]  = tl[(v0 >> 4) & 15u];
        dst[2 * 16]  = tl[(v0 >> 8) & 15u];  dst[3 * 16]  = tl[(v0 >> 12) & 15u];
        dst[4 * 16]  = tl[(v0 >> 16) & 15u]; dst[5 * 16]  = tl[(v0 >> 20) & 15u];
        dst[6 * 16]  = tl[(v0 >> 24) & 15u]; dst[7 * 16]  = tl[v0 >> 28];
        dst[8 * 16]  = tl[v1 & 15u];         dst[9 * 16]  = tl[(v1 >> 4) & 15u];
        dst[10 * 16] = tl[(v1 >> 8) & 15u];  dst[11 * 16] = tl[(v1 >> 12) & 15u];
        dst[12 * 16] = tl[(v1 >> 16) & 15u]; dst[13 * 16] = tl[(v1 >> 20) & 15u];
        dst[14 * 16] = tl[(v1 >> 24) & 15u]; dst[15 * 16] = tl[v1 >> 28];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        TA tA(ws + (ks & 1u) * 1024u, dextents<int32_t, 2>(32, 32));
        TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        op.run(tA, tB, cT);
    }

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 32 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<1>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
        opl.run(tLra, tTr, cT);
    }
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
}

// Round 20: VQ2x16 1-SG + fused split-K part reduction inside ws (eliminates splitk_reduceT + barrier on L0..23!)
kernel void vq2x16_mmT_lr_sg1_fr(device const uint2 *idx_tiled [[buffer(0)]],
                                 constant half2 *lut [[buffer(1)]],
                                 device const half *scale [[buffer(2)]],
                                 device const half *x [[buffer(3)]],
                                 device const half *lra [[buffer(4)]],
                                 device const float *part [[buffer(5)]],
                                 device float *y32 [[buffer(6)]],
                                 device half *y16 [[buffer(7)]],
                                 constant uint &O [[buffer(8)]],
                                 constant uint &K [[buffer(9)]],
                                 constant uint &R_LR [[buffer(10)]],
                                 constant uint &write_f16 [[buffer(11)]],
                                 constant uint &splits [[buffer(12)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 32 * 32];
    threadgroup half2 tl[16];
    if (lane < 16u) tl[lane] = lut[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint tg64 = tg >> 1, sub = tg & 1u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nQ = K >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg64 * nQ * 32ul + (ulong)hk * 32ul + sub * 16u + lr16;

    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint2 bv = idx_tiled[base_tg];
    for (uint ks = 0; ks < nK32; ks++) {
        uint v0 = bv.x, v1 = bv.y;
        if (ks + 1u < nK32) bv = idx_tiled[base_tg + (ulong)(ks + 1u) * 64ul];
        threadgroup half2 *dst = (threadgroup half2 *)(ws + (ks & 1u) * 1024u) + (hk * 16u) * 16u + lr16;
        dst[0 * 16]  = tl[v0 & 15u];         dst[1 * 16]  = tl[(v0 >> 4) & 15u];
        dst[2 * 16]  = tl[(v0 >> 8) & 15u];  dst[3 * 16]  = tl[(v0 >> 12) & 15u];
        dst[4 * 16]  = tl[(v0 >> 16) & 15u]; dst[5 * 16]  = tl[(v0 >> 20) & 15u];
        dst[6 * 16]  = tl[(v0 >> 24) & 15u]; dst[7 * 16]  = tl[v0 >> 28];
        dst[8 * 16]  = tl[v1 & 15u];         dst[9 * 16]  = tl[(v1 >> 4) & 15u];
        dst[10 * 16] = tl[(v1 >> 8) & 15u];  dst[11 * 16] = tl[(v1 >> 12) & 15u];
        dst[12 * 16] = tl[(v1 >> 16) & 15u]; dst[13 * 16] = tl[(v1 >> 20) & 15u];
        dst[14 * 16] = tl[(v1 >> 24) & 15u]; dst[15 * 16] = tl[v1 >> 28];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        TA tA(ws + (ks & 1u) * 1024u, dextents<int32_t, 2>(32, 32));
        TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        op.run(tA, tB, cT);
    }

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 32 + ix[1]]);
    }
    if (R_LR > 0) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint n = R_LR * T_VAL;
        for (uint idx = lane; idx < n; idx += 32u) {
            float s = 0.0f;
            for (uint sp = 0; sp < splits; sp++) s += part[sp * n + idx];
            ws[idx] = half(s);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<1>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tTr(ws, dextents<int32_t, 2>(T_VAL, int(R_LR)));
        opl.run(tLra, tTr, cT);
    }
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
}

#endif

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

#if T_VAL <= 32
// Single-SIMDgroup (32-thread) 2-buf 4 KB ws + 1 KB half2 pair-LUT on contiguous 32x32 .lut4t32 (L24..L63 mixers!)
// 1.61x faster at T=8 (-5.5 ms/verify) and 1.95x faster at T=16 (-9.3 ms/verify), bit-exact 0.0e+00!
kernel void lut4_mmT_lr_sg1_32(device const uint4 *idx32 [[buffer(0)]],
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
                               uint tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 32 * 32]; // 4 KB double-buffered!
    threadgroup half2 tl2[256];       // 1 KB pair-LUT (1 lookup per byte)
    for (uint i = lane; i < 256u; i += 32u) tl2[i] = half2(lut[i & 15u], lut[i >> 4]);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;

    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint4 bv = idx32[base_tg];
    for (uint ks = 0; ks < nK32; ks++) {
        uint w0 = bv.x, w1 = bv.y, w2 = bv.z, w3 = bv.w;
        if (ks + 1u < nK32) bv = idx32[base_tg + (ulong)(ks + 1u) * 32ul];
        threadgroup half2 *dst = (threadgroup half2 *)(ws + (ks & 1u) * 1024u) + (hk * 16u) * 16u + lr16;
        dst[0 * 16]  = tl2[w0 & 255u];         dst[1 * 16]  = tl2[(w0 >> 8) & 255u];
        dst[2 * 16]  = tl2[(w0 >> 16) & 255u]; dst[3 * 16]  = tl2[w0 >> 24];
        dst[4 * 16]  = tl2[w1 & 255u];         dst[5 * 16]  = tl2[(w1 >> 8) & 255u];
        dst[6 * 16]  = tl2[(w1 >> 16) & 255u]; dst[7 * 16]  = tl2[w1 >> 24];
        dst[8 * 16]  = tl2[w2 & 255u];         dst[9 * 16]  = tl2[(w2 >> 8) & 255u];
        dst[10 * 16] = tl2[(w2 >> 16) & 255u]; dst[11 * 16] = tl2[w2 >> 24];
        dst[12 * 16] = tl2[w3 & 255u];         dst[13 * 16] = tl2[(w3 >> 8) & 255u];
        dst[14 * 16] = tl2[(w3 >> 16) & 255u]; dst[15 * 16] = tl2[w3 >> 24];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        TA tA(ws + (ks & 1u) * 1024u, dextents<int32_t, 2>(32, 32));
        TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        op.run(tA, tB, cT);
    }

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 32 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<1>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
        opl.run(tLra, tTr, cT);
    }
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
}

#endif

// 4-SG Scalar LUT4 reading contiguous 32x32 .lut4t32 (T=16 decode + T>=64 prefill; zero extra RAM on m6/m6b!)
kernel void lut4_mmT_lr_t32(device const uint4 *idx32 [[buffer(0)]],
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
    const uint lr = tid & 31u, lq = tid >> 5, k_off = lq * 16u, nK = K >> 6, nK32 = K >> 5;
    const uint sub = lr >> 4, lr16 = lr & 15u, ks_hi = lq >> 1, hk = lq & 1u;
    const ulong base_tg = (ulong)(tg * 2u + sub) * nK32 * 32ul + (ulong)ks_hi * 32ul + (ulong)hk * 16u + lr16;

    constexpr auto dm = matmul2d_descriptor(64, TM, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<4>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

#if T_VAL <= 32
    uint4 bv = idx32[base_tg];
    threadgroup half2 *dst = (threadgroup half2 *)ws + k_off * 32u + lr;
    for (uint ks = 0; ks < nK; ks++) {
        uint w0 = bv.x, w1 = bv.y, w2 = bv.z, w3 = bv.w;
        if (ks + 1u < nK) bv = idx32[base_tg + (ulong)(ks + 1u) * 64ul];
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
        TA tA(ws, dextents<int32_t, 2>(64, 64));
        TB tB((device half *)x + (ulong)ks * 64ul * T_VAL + t0, dextents<int32_t, 2>(TM, 64), array<int32_t, 2>{1, T_VAL});
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    for (uint ks = 0; ks < nK; ks++) {
        uint4 bv = idx32[base_tg + (ulong)ks * 64ul];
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
#endif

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
#if T_VAL <= 32
    threadgroup half ws[64 * 64]; // 8 KB single-buf -> 4 TGs/core on M6 + TG LUT + SW-pipelined Pack16x6 (-25% at T=16!)
    threadgroup half2 tl[64];
    if (tid < 64u) tl[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    const uint nK_full = K_full >> 6;
    const uint ks0 = K_off >> 6;
    const ulong base_tg = (ulong)tg * nK_full * 128ul + (ulong)ks0 * 128ul + tid;

    constexpr auto dm = matmul2d_descriptor(64, TM, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<4>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

#if T_VAL <= 32
    Pack16x6 pk = idx_tiled[base_tg];
    threadgroup half2 *dst = (threadgroup half2 *)ws + k_off * 32u + lr;
    for (uint ks = 0; ks < nK; ks++) {
        uint a = pk.a, b = pk.b, cw = pk.c;
        if (ks + 1u < nK) pk = idx_tiled[base_tg + (ulong)(ks + 1u) * 128ul];
        dst[0 * 32]  = tl[a & 63u];
        dst[1 * 32]  = tl[(a >> 6) & 63u];
        dst[2 * 32]  = tl[(a >> 12) & 63u];
        dst[3 * 32]  = tl[(a >> 18) & 63u];
        dst[4 * 32]  = tl[(a >> 24) & 63u];
        dst[5 * 32]  = tl[(a >> 30) | ((b & 15u) << 2)];
        dst[6 * 32]  = tl[(b >> 4) & 63u];
        dst[7 * 32]  = tl[(b >> 10) & 63u];
        dst[8 * 32]  = tl[(b >> 16) & 63u];
        dst[9 * 32]  = tl[(b >> 22) & 63u];
        dst[10 * 32] = tl[(b >> 28) | ((cw & 3u) << 4)];
        dst[11 * 32] = tl[(cw >> 2) & 63u];
        dst[12 * 32] = tl[(cw >> 8) & 63u];
        dst[13 * 32] = tl[(cw >> 14) & 63u];
        dst[14 * 32] = tl[(cw >> 20) & 63u];
        dst[15 * 32] = tl[(cw >> 26) & 63u];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TA tA(ws, dextents<int32_t, 2>(64, 64));
        TB tB((device half *)x + (ulong)ks * 64ul * T_VAL + t0, dextents<int32_t, 2>(TM, 64), array<int32_t, 2>{1, T_VAL});
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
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
#endif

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

#if T_VAL <= 32
// Single-SIMDgroup (32-thread) 2-buf 4 KB ws VQ2x64 + fused R_LR on contiguous 32x32 idx6t32 layout (-22% on 64L FFN!)
kernel void vq2x64_mmT_lr_sg1_32(device const Pack16x6 *idx32 [[buffer(0)]],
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
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 32 * 32]; // 4 KB double-buffered!
    threadgroup half2 tl[64];
    tl[lane] = lut[lane];
    tl[lane + 32u] = lut[lane + 32u];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;

    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    Pack16x6 pk = idx32[base_tg];
    for (uint ks = 0; ks < nK32; ks++) {
        uint a = pk.a, b = pk.b, cw = pk.c;
        if (ks + 1u < nK32) pk = idx32[base_tg + (ulong)(ks + 1u) * 32ul];
        threadgroup half2 *dst = (threadgroup half2 *)(ws + (ks & 1u) * 1024u) + (hk * 16u) * 16u + lr16;
        dst[0 * 16]  = tl[a & 63u];
        dst[1 * 16]  = tl[(a >> 6) & 63u];
        dst[2 * 16]  = tl[(a >> 12) & 63u];
        dst[3 * 16]  = tl[(a >> 18) & 63u];
        dst[4 * 16]  = tl[(a >> 24) & 63u];
        dst[5 * 16]  = tl[(a >> 30) | ((b & 15u) << 2)];
        dst[6 * 16]  = tl[(b >> 4) & 63u];
        dst[7 * 16]  = tl[(b >> 10) & 63u];
        dst[8 * 16]  = tl[(b >> 16) & 63u];
        dst[9 * 16]  = tl[(b >> 22) & 63u];
        dst[10 * 16] = tl[(b >> 28) | ((cw & 3u) << 4)];
        dst[11 * 16] = tl[(cw >> 2) & 63u];
        dst[12 * 16] = tl[(cw >> 8) & 63u];
        dst[13 * 16] = tl[(cw >> 14) & 63u];
        dst[14 * 16] = tl[(cw >> 20) & 63u];
        dst[15 * 16] = tl[(cw >> 26) & 63u];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        TA tA(ws + (ks & 1u) * 1024u, dextents<int32_t, 2>(32, 32));
        TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        op.run(tA, tB, cT);
    }

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 32 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<1>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
        opl.run(tLra, tTr, cT);
    }
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
}

// ---- Multi-SG Interleaved Split-K 32x32 Kernels (T_VAL <= 16, eliminates tail-wave stall on O <= 5120!) ------------
// 1. VQ2x64 2-SG interleaved (64 threads) — fastest for T=16 DOWN (5120x8192/9216, -2.8..-3.2 ms!)
kernel void vq2x64_mmT_lr_2sg_32(device const Pack16x6 *idx32 [[buffer(0)]], constant half2 *lut [[buffer(1)]],
                                 device const half *scale [[buffer(2)]], device const half *x [[buffer(3)]],
                                 device const half *lra [[buffer(4)]], device const half *tr16 [[buffer(5)]],
                                 device float *y32 [[buffer(6)]], device half *y16 [[buffer(7)]],
                                 constant uint &O [[buffer(8)]], constant uint &K [[buffer(9)]],
                                 constant uint &R_LR [[buffer(10)]], constant uint &write_f16 [[buffer(11)]],
                                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 32 * 32];
    threadgroup half2 tl[64];
    threadgroup float red[32 * T_VAL];
    tl[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    if (sgi < nK32) {
        Pack16x6 pk = idx32[base_tg + (ulong)sgi * 32ul];
        for (uint ks = sgi; ks < nK32; ks += 2u) {
            uint a = pk.a, b = pk.b, cw = pk.c;
            if (ks + 2u < nK32) pk = idx32[base_tg + (ulong)(ks + 2u) * 32ul];
            dst[0*16]=tl[a&63u]; dst[1*16]=tl[(a>>6)&63u]; dst[2*16]=tl[(a>>12)&63u]; dst[3*16]=tl[(a>>18)&63u];
            dst[4*16]=tl[(a>>24)&63u]; dst[5*16]=tl[(a>>30)|((b&15u)<<2)]; dst[6*16]=tl[(b>>4)&63u]; dst[7*16]=tl[(b>>10)&63u];
            dst[8*16]=tl[(b>>16)&63u]; dst[9*16]=tl[(b>>22)&63u]; dst[10*16]=tl[(b>>28)|((cw&3u)<<4)]; dst[11*16]=tl[(cw>>2)&63u];
            dst[12*16]=tl[(cw>>8)&63u]; dst[13*16]=tl[(cw>>14)&63u]; dst[14*16]=tl[(cw>>20)&63u]; dst[15*16]=tl[(cw>>26)&63u];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (sgi == 1u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[ix[1] * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            cT[i] = (cT[i] + red[ix[1] * T_VAL + ix[0]]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}

// 2. VQ2x64 4-SG interleaved (128 threads) — fastest for T=8 DOWN (5120x8192/9216, -3.0..-3.5 ms!)
kernel void vq2x64_mmT_lr_4sg_32(device const Pack16x6 *idx32 [[buffer(0)]], constant half2 *lut [[buffer(1)]],
                                 device const half *scale [[buffer(2)]], device const half *x [[buffer(3)]],
                                 device const half *lra [[buffer(4)]], device const half *tr16 [[buffer(5)]],
                                 device float *y32 [[buffer(6)]], device half *y16 [[buffer(7)]],
                                 constant uint &O [[buffer(8)]], constant uint &K [[buffer(9)]],
                                 constant uint &R_LR [[buffer(10)]], constant uint &write_f16 [[buffer(11)]],
                                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[4 * 32 * 32];
    threadgroup half2 tl[64];
    threadgroup float red[3 * 32 * T_VAL];
    if (tid < 64u) tl[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    if (sgi < nK32) {
        Pack16x6 pk = idx32[base_tg + (ulong)sgi * 32ul];
        for (uint ks = sgi; ks < nK32; ks += 4u) {
            uint a = pk.a, b = pk.b, cw = pk.c;
            if (ks + 4u < nK32) pk = idx32[base_tg + (ulong)(ks + 4u) * 32ul];
            dst[0*16]=tl[a&63u]; dst[1*16]=tl[(a>>6)&63u]; dst[2*16]=tl[(a>>12)&63u]; dst[3*16]=tl[(a>>18)&63u];
            dst[4*16]=tl[(a>>24)&63u]; dst[5*16]=tl[(a>>30)|((b&15u)<<2)]; dst[6*16]=tl[(b>>4)&63u]; dst[7*16]=tl[(b>>10)&63u];
            dst[8*16]=tl[(b>>16)&63u]; dst[9*16]=tl[(b>>22)&63u]; dst[10*16]=tl[(b>>28)|((cw&3u)<<4)]; dst[11*16]=tl[(cw>>2)&63u];
            dst[12*16]=tl[(cw>>8)&63u]; dst[13*16]=tl[(cw>>14)&63u]; dst[14*16]=tl[(cw>>20)&63u]; dst[15*16]=tl[(cw>>26)&63u];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (sgi > 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[((sgi - 1u) * 32u + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            uint o = ix[1] * T_VAL + ix[0];
            cT[i] = (cT[i] + red[o] + red[32u * T_VAL + o] + red[64u * T_VAL + o]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}

// 3. LUT4 2-SG interleaved (64 threads) — fastest for out/o and T=16 mixer!
kernel void lut4_mmT_lr_2sg_32(device const uint4 *idx32 [[buffer(0)]], constant half *lut [[buffer(1)]],
                               device const half *scale [[buffer(2)]], device const half *x [[buffer(3)]],
                               device const half *lra [[buffer(4)]], device const half *tr16 [[buffer(5)]],
                               device float *y32 [[buffer(6)]], device half *y16 [[buffer(7)]],
                               constant uint &O [[buffer(8)]], constant uint &K [[buffer(9)]],
                               constant uint &R_LR [[buffer(10)]], constant uint &write_f16 [[buffer(11)]],
                               uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 32 * 32];
    threadgroup half2 tl2[256];
    threadgroup float red[32 * T_VAL];
    for (uint k = tid; k < 256u; k += 64u) tl2[k] = half2(lut[k & 15u], lut[k >> 4]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    if (sgi < nK32) {
        uint4 pk = idx32[base_tg + (ulong)sgi * 32ul];
        for (uint ks = sgi; ks < nK32; ks += 2u) {
            uint w0 = pk.x, w1 = pk.y, w2 = pk.z, w3 = pk.w;
            if (ks + 2u < nK32) pk = idx32[base_tg + (ulong)(ks + 2u) * 32ul];
            dst[0*16]=tl2[w0&255u]; dst[1*16]=tl2[(w0>>8)&255u]; dst[2*16]=tl2[(w0>>16)&255u]; dst[3*16]=tl2[w0>>24];
            dst[4*16]=tl2[w1&255u]; dst[5*16]=tl2[(w1>>8)&255u]; dst[6*16]=tl2[(w1>>16)&255u]; dst[7*16]=tl2[w1>>24];
            dst[8*16]=tl2[w2&255u]; dst[9*16]=tl2[(w2>>8)&255u]; dst[10*16]=tl2[(w2>>16)&255u]; dst[11*16]=tl2[w2>>24];
            dst[12*16]=tl2[w3&255u]; dst[13*16]=tl2[(w3>>8)&255u]; dst[14*16]=tl2[(w3>>16)&255u]; dst[15*16]=tl2[w3>>24];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (sgi == 1u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[ix[1] * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            cT[i] = (cT[i] + red[ix[1] * T_VAL + ix[0]]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}

// 4. LUT4 4-SG interleaved (128 threads) — fastest for T=8 qkv, z, and GPU drafter q/k/v/down!
kernel void lut4_mmT_lr_4sg_32(device const uint4 *idx32 [[buffer(0)]], constant half *lut [[buffer(1)]],
                               device const half *scale [[buffer(2)]], device const half *x [[buffer(3)]],
                               device const half *lra [[buffer(4)]], device const half *tr16 [[buffer(5)]],
                               device float *y32 [[buffer(6)]], device half *y16 [[buffer(7)]],
                               constant uint &O [[buffer(8)]], constant uint &K [[buffer(9)]],
                               constant uint &R_LR [[buffer(10)]], constant uint &write_f16 [[buffer(11)]],
                               uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[4 * 32 * 32];
    threadgroup half2 tl2[256];
    threadgroup float red[3 * 32 * T_VAL];
    tl2[tid] = half2(lut[tid & 15u], lut[tid >> 4]);
    tl2[tid + 128u] = half2(lut[(tid + 128u) & 15u], lut[(tid + 128u) >> 4]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    if (sgi < nK32) {
        uint4 pk = idx32[base_tg + (ulong)sgi * 32ul];
        for (uint ks = sgi; ks < nK32; ks += 4u) {
            uint w0 = pk.x, w1 = pk.y, w2 = pk.z, w3 = pk.w;
            if (ks + 4u < nK32) pk = idx32[base_tg + (ulong)(ks + 4u) * 32ul];
            dst[0*16]=tl2[w0&255u]; dst[1*16]=tl2[(w0>>8)&255u]; dst[2*16]=tl2[(w0>>16)&255u]; dst[3*16]=tl2[w0>>24];
            dst[4*16]=tl2[w1&255u]; dst[5*16]=tl2[(w1>>8)&255u]; dst[6*16]=tl2[(w1>>16)&255u]; dst[7*16]=tl2[w1>>24];
            dst[8*16]=tl2[w2&255u]; dst[9*16]=tl2[(w2>>8)&255u]; dst[10*16]=tl2[(w2>>16)&255u]; dst[11*16]=tl2[w2>>24];
            dst[12*16]=tl2[w3&255u]; dst[13*16]=tl2[(w3>>8)&255u]; dst[14*16]=tl2[(w3>>16)&255u]; dst[15*16]=tl2[w3>>24];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (sgi > 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[((sgi - 1u) * 32u + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            uint o = ix[1] * T_VAL + ix[0];
            cT[i] = (cT[i] + red[o] + red[32u * T_VAL + o] + red[64u * T_VAL + o]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}

// 5. VQ2x16 2-SG interleaved (64 threads) — L00..23 mixer out/o & T=16!
kernel void vq2x16_mmT_lr_2sg_32(device const uint2 *idx_tiled [[buffer(0)]], constant half2 *lut [[buffer(1)]],
                                 device const half *scale [[buffer(2)]], device const half *x [[buffer(3)]],
                                 device const half *lra [[buffer(4)]], device const half *tr16 [[buffer(5)]],
                                 device float *y32 [[buffer(6)]], device half *y16 [[buffer(7)]],
                                 constant uint &O [[buffer(8)]], constant uint &K [[buffer(9)]],
                                 constant uint &R_LR [[buffer(10)]], constant uint &write_f16 [[buffer(11)]],
                                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 32 * 32];
    threadgroup half2 tl[16];
    threadgroup float red[32 * T_VAL];
    if (tid < 16u) tl[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint tg64 = tg >> 1, sub = tg & 1u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nQ = K >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg64 * nQ * 32ul + (ulong)hk * 32ul + sub * 16u + lr16;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    if (sgi < nK32) {
        uint2 bv = idx_tiled[base_tg + (ulong)sgi * 64ul];
        for (uint ks = sgi; ks < nK32; ks += 2u) {
            uint v0 = bv.x, v1 = bv.y;
            if (ks + 2u < nK32) bv = idx_tiled[base_tg + (ulong)(ks + 2u) * 64ul];
            dst[0*16]=tl[v0&15u]; dst[1*16]=tl[(v0>>4)&15u]; dst[2*16]=tl[(v0>>8)&15u]; dst[3*16]=tl[(v0>>12)&15u];
            dst[4*16]=tl[(v0>>16)&15u]; dst[5*16]=tl[(v0>>20)&15u]; dst[6*16]=tl[(v0>>24)&15u]; dst[7*16]=tl[v0>>28];
            dst[8*16]=tl[v1&15u]; dst[9*16]=tl[(v1>>4)&15u]; dst[10*16]=tl[(v1>>8)&15u]; dst[11*16]=tl[(v1>>12)&15u];
            dst[12*16]=tl[(v1>>16)&15u]; dst[13*16]=tl[(v1>>20)&15u]; dst[14*16]=tl[(v1>>24)&15u]; dst[15*16]=tl[v1>>28];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (sgi == 1u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[ix[1] * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            cT[i] = (cT[i] + red[ix[1] * T_VAL + ix[0]]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}

// 6. VQ2x16 4-SG interleaved (128 threads) — L00..23 T=8 qkv & z!
kernel void vq2x16_mmT_lr_4sg_32(device const uint2 *idx_tiled [[buffer(0)]], constant half2 *lut [[buffer(1)]],
                                 device const half *scale [[buffer(2)]], device const half *x [[buffer(3)]],
                                 device const half *lra [[buffer(4)]], device const half *tr16 [[buffer(5)]],
                                 device float *y32 [[buffer(6)]], device half *y16 [[buffer(7)]],
                                 constant uint &O [[buffer(8)]], constant uint &K [[buffer(9)]],
                                 constant uint &R_LR [[buffer(10)]], constant uint &write_f16 [[buffer(11)]],
                                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[4 * 32 * 32];
    threadgroup half2 tl[16];
    threadgroup float red[3 * 32 * T_VAL];
    if (tid < 16u) tl[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint tg64 = tg >> 1, sub = tg & 1u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nQ = K >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg64 * nQ * 32ul + (ulong)hk * 32ul + sub * 16u + lr16;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    if (sgi < nK32) {
        uint2 bv = idx_tiled[base_tg + (ulong)sgi * 64ul];
        for (uint ks = sgi; ks < nK32; ks += 4u) {
            uint v0 = bv.x, v1 = bv.y;
            if (ks + 4u < nK32) bv = idx_tiled[base_tg + (ulong)(ks + 4u) * 64ul];
            dst[0*16]=tl[v0&15u]; dst[1*16]=tl[(v0>>4)&15u]; dst[2*16]=tl[(v0>>8)&15u]; dst[3*16]=tl[(v0>>12)&15u];
            dst[4*16]=tl[(v0>>16)&15u]; dst[5*16]=tl[(v0>>20)&15u]; dst[6*16]=tl[(v0>>24)&15u]; dst[7*16]=tl[v0>>28];
            dst[8*16]=tl[v1&15u]; dst[9*16]=tl[(v1>>4)&15u]; dst[10*16]=tl[(v1>>8)&15u]; dst[11*16]=tl[(v1>>12)&15u];
            dst[12*16]=tl[(v1>>16)&15u]; dst[13*16]=tl[(v1>>20)&15u]; dst[14*16]=tl[(v1>>24)&15u]; dst[15*16]=tl[v1>>28];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (sgi > 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[((sgi - 1u) * 32u + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            uint o = ix[1] * T_VAL + ix[0];
            cT[i] = (cT[i] + red[o] + red[32u * T_VAL + o] + red[64u * T_VAL + o]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}

// ====================================================================================================================
// Round 20: Clean Zero-Branch High-Occupancy 1-buf Constant-LUT & Contiguous 2-SG/4-SG Kernels (reads tr16 directly!)
// ====================================================================================================================
// R20-1: VQ2x64 1-SG single-buffered 2 KB ws + constant lut (FFN gate+up: 132 GB/s, 16 TGs/core!)
kernel void vq2x64_mmT_lr_sg1_c(device const Pack16x6 *idx32 [[buffer(0)]],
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
                                uint tg [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
    threadgroup half ws[32 * 32]; // exact 2 KB -> 16 TGs/core on M6!
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;

    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    threadgroup half2 *dst = (threadgroup half2 *)ws + (hk * 16u) * 16u + lr16;
    TA tA(ws, dextents<int32_t, 2>(32, 32));
    Pack16x6 pk = idx32[base_tg];
    for (uint ks = 0; ks < nK32; ks++) {
        uint a = pk.a, b = pk.b, cw = pk.c;
        if (ks + 1u < nK32) pk = idx32[base_tg + (ulong)(ks + 1u) * 32ul];
        dst[0 * 16]  = lut[a & 63u];
        dst[1 * 16]  = lut[(a >> 6) & 63u];
        dst[2 * 16]  = lut[(a >> 12) & 63u];
        dst[3 * 16]  = lut[(a >> 18) & 63u];
        dst[4 * 16]  = lut[(a >> 24) & 63u];
        dst[5 * 16]  = lut[(a >> 30) | ((b & 15u) << 2)];
        dst[6 * 16]  = lut[(b >> 4) & 63u];
        dst[7 * 16]  = lut[(b >> 10) & 63u];
        dst[8 * 16]  = lut[(b >> 16) & 63u];
        dst[9 * 16]  = lut[(b >> 22) & 63u];
        dst[10 * 16] = lut[(b >> 28) | ((cw & 3u) << 4)];
        dst[11 * 16] = lut[(cw >> 2) & 63u];
        dst[12 * 16] = lut[(cw >> 8) & 63u];
        dst[13 * 16] = lut[(cw >> 14) & 63u];
        dst[14 * 16] = lut[(cw >> 20) & 63u];
        dst[15 * 16] = lut[(cw >> 26) & 63u];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        op.run(tA, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 32 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<1>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
        opl.run(tLra, tTr, cT);
    }
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
}

// R20-2: VQ2x64 4-SG contiguous quarter-K, exact 8 KB ws reused as red[], constant lut!
// (-3.28 ms T=8, -3.99 ms T=16 on 64L FFN down!)
kernel void vq2x64_mmT_lr_4sg_c(device const Pack16x6 *idx32 [[buffer(0)]],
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
                                uint tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[(3 * 32 * T_VAL * 2 > 4 * 32 * 32) ? (3 * 32 * T_VAL * 2) : (4 * 32 * 32)]; // 8 KB at T<=16, 12 KB at T=32 (reused as red[3*32*T]!)
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    uint qk = nK32 >> 2;
    uint ks0 = sgi * qk, ks1 = (sgi == 3u) ? nK32 : (ks0 + qk);
    if (ks0 < ks1) {
        Pack16x6 pk = idx32[base_tg + (ulong)ks0 * 32ul];
        for (uint ks = ks0; ks < ks1; ks++) {
            uint a = pk.a, b = pk.b, cw = pk.c;
            if (ks + 1u < ks1) pk = idx32[base_tg + (ulong)(ks + 1u) * 32ul];
            dst[0*16]=lut[a&63u]; dst[1*16]=lut[(a>>6)&63u]; dst[2*16]=lut[(a>>12)&63u]; dst[3*16]=lut[(a>>18)&63u];
            dst[4*16]=lut[(a>>24)&63u]; dst[5*16]=lut[(a>>30)|((b&15u)<<2)]; dst[6*16]=lut[(b>>4)&63u]; dst[7*16]=lut[(b>>10)&63u];
            dst[8*16]=lut[(b>>16)&63u]; dst[9*16]=lut[(b>>22)&63u]; dst[10*16]=lut[(b>>28)|((cw&3u)<<4)]; dst[11*16]=lut[(cw>>2)&63u];
            dst[12*16]=lut[(cw>>8)&63u]; dst[13*16]=lut[(cw>>14)&63u]; dst[14*16]=lut[(cw>>20)&63u]; dst[15*16]=lut[(cw>>26)&63u];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *red = (threadgroup float *)ws;
    if (sgi > 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[((sgi - 1u) * 32u + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            uint o = ix[1] * T_VAL + ix[0];
            cT[i] = (cT[i] + red[o] + red[32u * T_VAL + o] + red[64u * T_VAL + o]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}

// R20-3: LUT4 1-SG single-buffered 2 KB ws + constant lut (NO tl2!) -> 140.4 GB/s T=8, 134.8 GB/s T=16 (-1.84 ms T=16!)
kernel void lut4_mmT_lr_sg1_c(device const uint4 *idx32 [[buffer(0)]],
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
                              uint tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    threadgroup half ws[32 * 32]; // exact 2 KB -> 16 TGs/core!
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half2 *dst = (threadgroup half2 *)ws + (hk * 16u) * 16u + lr16;
    TA tA(ws, dextents<int32_t, 2>(32, 32));
    uint4 bv = idx32[base_tg];
    for (uint ks = 0; ks < nK32; ks++) {
        uint w0 = bv.x, w1 = bv.y, w2 = bv.z, w3 = bv.w;
        if (ks + 1u < nK32) bv = idx32[base_tg + (ulong)(ks + 1u) * 32ul];
        dst[0*16]=half2(lut[w0&15u],lut[(w0>>4)&15u]); dst[1*16]=half2(lut[(w0>>8)&15u],lut[(w0>>12)&15u]);
        dst[2*16]=half2(lut[(w0>>16)&15u],lut[(w0>>20)&15u]); dst[3*16]=half2(lut[(w0>>24)&15u],lut[w0>>28]);
        dst[4*16]=half2(lut[w1&15u],lut[(w1>>4)&15u]); dst[5*16]=half2(lut[(w1>>8)&15u],lut[(w1>>12)&15u]);
        dst[6*16]=half2(lut[(w1>>16)&15u],lut[(w1>>20)&15u]); dst[7*16]=half2(lut[(w1>>24)&15u],lut[w1>>28]);
        dst[8*16]=half2(lut[w2&15u],lut[(w2>>4)&15u]); dst[9*16]=half2(lut[(w2>>8)&15u],lut[(w2>>12)&15u]);
        dst[10*16]=half2(lut[(w2>>16)&15u],lut[(w2>>20)&15u]); dst[11*16]=half2(lut[(w2>>24)&15u],lut[w2>>28]);
        dst[12*16]=half2(lut[w3&15u],lut[(w3>>4)&15u]); dst[13*16]=half2(lut[(w3>>8)&15u],lut[(w3>>12)&15u]);
        dst[14*16]=half2(lut[(w3>>16)&15u],lut[(w3>>20)&15u]); dst[15*16]=half2(lut[(w3>>24)&15u],lut[w3>>28]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        op.run(tA, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 32 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<1>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
        opl.run(tLra, tTr, cT);
    }
#if T_VAL == 32
    if (write_f16 >= 2u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            ws[ix[1] * 32u + ix[0]] = half(cT[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        half mx_h = half(0.0f);
        for (uint r = 0u; r < 32u; r++) mx_h = max(mx_h, abs(ws[r * 32u + lane]));
        if (write_f16 == 2u) {
            half sc_h = half(float(mx_h) * (1.0f / 127.0f));
            float sc_f = float(sc_h);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            y16[tg * 32u + lane] = sc_h;
            device int8_t *q8 = (device int8_t *)(y16 + 5120u);
            for (uint r = 0u; r < 32u; r++) {
                int qi = int(rint(float(ws[r * 32u + lane]) * inv));
                q8[(ulong)(tg * 32u + r) * 32ul + lane] = int8_t(clamp(qi, -127, 127));
            }
        } else if (write_f16 == 3u) {
            half sc_h = half(float(mx_h) * (1.0f / 31.0f));
            float sc_f = float(sc_h);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            y16[tg * 32u + lane] = sc_h;
            device uchar *lo4 = (device uchar *)(y16 + 5120u);
            device uchar *hi2 = lo4 + 81920u;
            for (uint q = 0u; q < 8u; q++) {
                uint r0 = q * 4u;
                uint u0 = uint(clamp(int(rint(float(ws[(r0 + 0u) * 32u + lane]) * inv)), -31, 31) + 32);
                uint u1 = uint(clamp(int(rint(float(ws[(r0 + 1u) * 32u + lane]) * inv)), -31, 31) + 32);
                uint u2 = uint(clamp(int(rint(float(ws[(r0 + 2u) * 32u + lane]) * inv)), -31, 31) + 32);
                uint u3 = uint(clamp(int(rint(float(ws[(r0 + 3u) * 32u + lane]) * inv)), -31, 31) + 32);
                lo4[(ulong)(tg * 16u + q * 2u + 0u) * 32ul + lane] = uchar((u0 & 15u) | ((u1 & 15u) << 4));
                lo4[(ulong)(tg * 16u + q * 2u + 1u) * 32ul + lane] = uchar((u2 & 15u) | ((u3 & 15u) << 4));
                hi2[(ulong)(tg * 8u  + q)           * 32ul + lane] = uchar((u0 >> 4) | ((u1 >> 4) << 2) | ((u2 >> 4) << 4) | ((u3 >> 4) << 6));
            }
        } else {
            half sc_h = half(float(mx_h) * (1.0f / 7.0f));
            float sc_f = float(sc_h);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            y16[tg * 32u + lane] = sc_h;
            device uchar *lo4 = (device uchar *)(y16 + 5120u);
            for (uint p = 0u; p < 16u; p++) {
                uint r0 = p * 2u;
                uint u0 = uint(clamp(int(rint(float(ws[(r0 + 0u) * 32u + lane]) * inv)), -7, 7) + 8);
                uint u1 = uint(clamp(int(rint(float(ws[(r0 + 1u) * 32u + lane]) * inv)), -7, 7) + 8);
                lo4[(ulong)(tg * 16u + p) * 32ul + lane] = uchar((u0 & 15u) | ((u1 & 15u) << 4));
            }
        }
        return;
    }
#endif
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
}

// R20-4: LUT4 2-SG contiguous half-K, exact 4 KB ws reused as red[], constant lut!
// (Fastest for L24..63 mixer out/o AND Drafter down/o/fc!)
kernel void lut4_mmT_lr_2sg_c(device const uint4 *idx32 [[buffer(0)]],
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
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 32 * 32]; // exact 4096 B (reused as red[32*T] <= 2048 B!)
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    uint half_k = nK32 >> 1;
    uint ks0 = sgi * half_k, ks1 = (sgi == 0u) ? half_k : nK32;
    if (ks0 < ks1) {
        uint4 bv = idx32[base_tg + (ulong)ks0 * 32ul];
        for (uint ks = ks0; ks < ks1; ks++) {
            uint w0 = bv.x, w1 = bv.y, w2 = bv.z, w3 = bv.w;
            if (ks + 1u < ks1) bv = idx32[base_tg + (ulong)(ks + 1u) * 32ul];
            dst[0*16]=half2(lut[w0&15u],lut[(w0>>4)&15u]); dst[1*16]=half2(lut[(w0>>8)&15u],lut[(w0>>12)&15u]);
            dst[2*16]=half2(lut[(w0>>16)&15u],lut[(w0>>20)&15u]); dst[3*16]=half2(lut[(w0>>24)&15u],lut[w0>>28]);
            dst[4*16]=half2(lut[w1&15u],lut[(w1>>4)&15u]); dst[5*16]=half2(lut[(w1>>8)&15u],lut[(w1>>12)&15u]);
            dst[6*16]=half2(lut[(w1>>16)&15u],lut[(w1>>20)&15u]); dst[7*16]=half2(lut[(w1>>24)&15u],lut[w1>>28]);
            dst[8*16]=half2(lut[w2&15u],lut[(w2>>4)&15u]); dst[9*16]=half2(lut[(w2>>8)&15u],lut[(w2>>12)&15u]);
            dst[10*16]=half2(lut[(w2>>16)&15u],lut[(w2>>20)&15u]); dst[11*16]=half2(lut[(w2>>24)&15u],lut[w2>>28]);
            dst[12*16]=half2(lut[w3&15u],lut[(w3>>4)&15u]); dst[13*16]=half2(lut[(w3>>8)&15u],lut[(w3>>12)&15u]);
            dst[14*16]=half2(lut[(w3>>16)&15u],lut[(w3>>20)&15u]); dst[15*16]=half2(lut[(w3>>24)&15u],lut[w3>>28]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *red = (threadgroup float *)ws;
    if (sgi == 1u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[ix[1] * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            cT[i] = (cT[i] + red[ix[1] * T_VAL + ix[0]]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}

// R20c-1: VQ2x64 1-SG single-buffered 2 KB ws + tl[64] (2.25 KB -> 14 TGs/core, fastest 64L MTL4 gate+up!)
kernel void vq2x64_mmT_lr_sg1_tl1(device const Pack16x6 *idx32 [[buffer(0)]],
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
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    threadgroup half ws[32 * 32];
    threadgroup half2 tl[64];
    tl[lane] = lut[lane];
    tl[lane + 32u] = lut[lane + 32u];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half2 *dst = (threadgroup half2 *)ws + (hk * 16u) * 16u + lr16;
    TA tA(ws, dextents<int32_t, 2>(32, 32));
    Pack16x6 pk = idx32[base_tg];
    for (uint ks = 0; ks < nK32; ks++) {
        uint a = pk.a, b = pk.b, cw = pk.c;
        if (ks + 1u < nK32) pk = idx32[base_tg + (ulong)(ks + 1u) * 32ul];
        dst[0*16]=tl[a&63u]; dst[1*16]=tl[(a>>6)&63u]; dst[2*16]=tl[(a>>12)&63u]; dst[3*16]=tl[(a>>18)&63u];
        dst[4*16]=tl[(a>>24)&63u]; dst[5*16]=tl[(a>>30)|((b&15u)<<2)]; dst[6*16]=tl[(b>>4)&63u]; dst[7*16]=tl[(b>>10)&63u];
        dst[8*16]=tl[(b>>16)&63u]; dst[9*16]=tl[(b>>22)&63u]; dst[10*16]=tl[(b>>28)|((cw&3u)<<4)]; dst[11*16]=tl[(cw>>2)&63u];
        dst[12*16]=tl[(cw>>8)&63u]; dst[13*16]=tl[(cw>>14)&63u]; dst[14*16]=tl[(cw>>20)&63u]; dst[15*16]=tl[(cw>>26)&63u];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        op.run(tA, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 32 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<1>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
        opl.run(tLra, tTr, cT);
    }
#if T_VAL == 32
    if (write_f16 >= 2u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            ws[ix[1] * 32u + ix[0]] = half(cT[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        half mx_h = half(0.0f);
        for (uint r = 0u; r < 32u; r++) mx_h = max(mx_h, abs(ws[r * 32u + lane]));
        if (write_f16 == 2u) {
            half sc_h = half(float(mx_h) * (1.0f / 127.0f));
            float sc_f = float(sc_h);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            y16[tg * 32u + lane] = sc_h;
            device int8_t *q8 = (device int8_t *)(y16 + 5120u);
            for (uint r = 0u; r < 32u; r++) {
                int qi = int(rint(float(ws[r * 32u + lane]) * inv));
                q8[(ulong)(tg * 32u + r) * 32ul + lane] = int8_t(clamp(qi, -127, 127));
            }
        } else if (write_f16 == 3u) {
            half sc_h = half(float(mx_h) * (1.0f / 31.0f));
            float sc_f = float(sc_h);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            y16[tg * 32u + lane] = sc_h;
            device uchar *lo4 = (device uchar *)(y16 + 5120u);
            device uchar *hi2 = lo4 + 81920u;
            for (uint q = 0u; q < 8u; q++) {
                uint r0 = q * 4u;
                uint u0 = uint(clamp(int(rint(float(ws[(r0 + 0u) * 32u + lane]) * inv)), -31, 31) + 32);
                uint u1 = uint(clamp(int(rint(float(ws[(r0 + 1u) * 32u + lane]) * inv)), -31, 31) + 32);
                uint u2 = uint(clamp(int(rint(float(ws[(r0 + 2u) * 32u + lane]) * inv)), -31, 31) + 32);
                uint u3 = uint(clamp(int(rint(float(ws[(r0 + 3u) * 32u + lane]) * inv)), -31, 31) + 32);
                lo4[(ulong)(tg * 16u + q * 2u + 0u) * 32ul + lane] = uchar((u0 & 15u) | ((u1 & 15u) << 4));
                lo4[(ulong)(tg * 16u + q * 2u + 1u) * 32ul + lane] = uchar((u2 & 15u) | ((u3 & 15u) << 4));
                hi2[(ulong)(tg * 8u  + q)           * 32ul + lane] = uchar((u0 >> 4) | ((u1 >> 4) << 2) | ((u2 >> 4) << 4) | ((u3 >> 4) << 6));
            }
        } else {
            half sc_h = half(float(mx_h) * (1.0f / 7.0f));
            float sc_f = float(sc_h);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            y16[tg * 32u + lane] = sc_h;
            device uchar *lo4 = (device uchar *)(y16 + 5120u);
            for (uint p = 0u; p < 16u; p++) {
                uint r0 = p * 2u;
                uint u0 = uint(clamp(int(rint(float(ws[(r0 + 0u) * 32u + lane]) * inv)), -7, 7) + 8);
                uint u1 = uint(clamp(int(rint(float(ws[(r0 + 1u) * 32u + lane]) * inv)), -7, 7) + 8);
                lo4[(ulong)(tg * 16u + p) * 32ul + lane] = uchar((u0 & 15u) | ((u1 & 15u) << 4));
            }
        }
        return;
    }
#endif
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
}

// R20c-2: VQ2x64 2-SG contiguous half-K + tl[64] + reuse ws as red[] (4.25 KB -> 7 TGs/core, fastest 64L MTL4 down!)
kernel void vq2x64_mmT_lr_2sg_tl(device const Pack16x6 *idx32 [[buffer(0)]],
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
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 32 * 32];
    threadgroup half2 tl[64];
    tl[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    uint half_k = nK32 >> 1;
    uint ks0 = sgi * half_k, ks1 = (sgi == 0u) ? half_k : nK32;
    if (ks0 < ks1) {
        Pack16x6 pk = idx32[base_tg + (ulong)ks0 * 32ul];
        for (uint ks = ks0; ks < ks1; ks++) {
            uint a = pk.a, b = pk.b, cw = pk.c;
            if (ks + 1u < ks1) pk = idx32[base_tg + (ulong)(ks + 1u) * 32ul];
            dst[0*16]=tl[a&63u]; dst[1*16]=tl[(a>>6)&63u]; dst[2*16]=tl[(a>>12)&63u]; dst[3*16]=tl[(a>>18)&63u];
            dst[4*16]=tl[(a>>24)&63u]; dst[5*16]=tl[(a>>30)|((b&15u)<<2)]; dst[6*16]=tl[(b>>4)&63u]; dst[7*16]=tl[(b>>10)&63u];
            dst[8*16]=tl[(b>>16)&63u]; dst[9*16]=tl[(b>>22)&63u]; dst[10*16]=tl[(b>>28)|((cw&3u)<<4)]; dst[11*16]=tl[(cw>>2)&63u];
            dst[12*16]=tl[(cw>>8)&63u]; dst[13*16]=tl[(cw>>14)&63u]; dst[14*16]=tl[(cw>>20)&63u]; dst[15*16]=tl[(cw>>26)&63u];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *red = (threadgroup float *)ws;
    if (sgi == 1u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[ix[1] * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            cT[i] = (cT[i] + red[ix[1] * T_VAL + ix[0]]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}

// R20c-3: VQ2x16 1-SG single-buffered 2 KB ws + tl[16] (2.06 KB -> 15 TGs/core, fastest L00..23 VQ2x16 mixer!)
kernel void vq2x16_mmT_lr_sg1_tl1(device const uint2 *idx_tiled [[buffer(0)]],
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
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    threadgroup half ws[32 * 32];
    threadgroup half2 tl[16];
    if (lane < 16u) tl[lane] = lut[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint tg64 = tg >> 1, sub = tg & 1u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nQ = K >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg64 * nQ * 32ul + (ulong)hk * 32ul + sub * 16u + lr16;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half2 *dst = (threadgroup half2 *)ws + (hk * 16u) * 16u + lr16;
    TA tA(ws, dextents<int32_t, 2>(32, 32));
    uint2 bv = idx_tiled[base_tg];
    for (uint ks = 0; ks < nK32; ks++) {
        uint v0 = bv.x, v1 = bv.y;
        if (ks + 1u < nK32) bv = idx_tiled[base_tg + (ulong)(ks + 1u) * 64ul];
        dst[0*16]=tl[v0&15u]; dst[1*16]=tl[(v0>>4)&15u]; dst[2*16]=tl[(v0>>8)&15u]; dst[3*16]=tl[(v0>>12)&15u];
        dst[4*16]=tl[(v0>>16)&15u]; dst[5*16]=tl[(v0>>20)&15u]; dst[6*16]=tl[(v0>>24)&15u]; dst[7*16]=tl[v0>>28];
        dst[8*16]=tl[v1&15u]; dst[9*16]=tl[(v1>>4)&15u]; dst[10*16]=tl[(v1>>8)&15u]; dst[11*16]=tl[(v1>>12)&15u];
        dst[12*16]=tl[(v1>>16)&15u]; dst[13*16]=tl[(v1>>20)&15u]; dst[14*16]=tl[(v1>>24)&15u]; dst[15*16]=tl[v1>>28];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        op.run(tA, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        cT[i] *= float(scale[tg * 32 + ix[1]]);
    }
    if (R_LR > 0) {
        constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dlr, execution_simdgroups<1>> opl;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
        opl.run(tLra, tTr, cT);
    }
#if T_VAL == 32
    if (write_f16 >= 2u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            ws[ix[1] * 32u + ix[0]] = half(cT[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        half mx_h = half(0.0f);
        for (uint r = 0u; r < 32u; r++) mx_h = max(mx_h, abs(ws[r * 32u + lane]));
        if (write_f16 == 2u) {
            half sc_h = half(float(mx_h) * (1.0f / 127.0f));
            float sc_f = float(sc_h);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            y16[tg * 32u + lane] = sc_h;
            device int8_t *q8 = (device int8_t *)(y16 + 5120u);
            for (uint r = 0u; r < 32u; r++) {
                int qi = int(rint(float(ws[r * 32u + lane]) * inv));
                q8[(ulong)(tg * 32u + r) * 32ul + lane] = int8_t(clamp(qi, -127, 127));
            }
        } else if (write_f16 == 3u) {
            half sc_h = half(float(mx_h) * (1.0f / 31.0f));
            float sc_f = float(sc_h);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            y16[tg * 32u + lane] = sc_h;
            device uchar *lo4 = (device uchar *)(y16 + 5120u);
            device uchar *hi2 = lo4 + 81920u;
            for (uint q = 0u; q < 8u; q++) {
                uint r0 = q * 4u;
                uint u0 = uint(clamp(int(rint(float(ws[(r0 + 0u) * 32u + lane]) * inv)), -31, 31) + 32);
                uint u1 = uint(clamp(int(rint(float(ws[(r0 + 1u) * 32u + lane]) * inv)), -31, 31) + 32);
                uint u2 = uint(clamp(int(rint(float(ws[(r0 + 2u) * 32u + lane]) * inv)), -31, 31) + 32);
                uint u3 = uint(clamp(int(rint(float(ws[(r0 + 3u) * 32u + lane]) * inv)), -31, 31) + 32);
                lo4[(ulong)(tg * 16u + q * 2u + 0u) * 32ul + lane] = uchar((u0 & 15u) | ((u1 & 15u) << 4));
                lo4[(ulong)(tg * 16u + q * 2u + 1u) * 32ul + lane] = uchar((u2 & 15u) | ((u3 & 15u) << 4));
                hi2[(ulong)(tg * 8u  + q)           * 32ul + lane] = uchar((u0 >> 4) | ((u1 >> 4) << 2) | ((u2 >> 4) << 4) | ((u3 >> 4) << 6));
            }
        } else {
            half sc_h = half(float(mx_h) * (1.0f / 7.0f));
            float sc_f = float(sc_h);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            y16[tg * 32u + lane] = sc_h;
            device uchar *lo4 = (device uchar *)(y16 + 5120u);
            for (uint p = 0u; p < 16u; p++) {
                uint r0 = p * 2u;
                uint u0 = uint(clamp(int(rint(float(ws[(r0 + 0u) * 32u + lane]) * inv)), -7, 7) + 8);
                uint u1 = uint(clamp(int(rint(float(ws[(r0 + 1u) * 32u + lane]) * inv)), -7, 7) + 8);
                lo4[(ulong)(tg * 16u + p) * 32ul + lane] = uchar((u0 & 15u) | ((u1 & 15u) << 4));
            }
        }
        return;
    }
#endif
    if (write_f16) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
        }
    } else {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
}

// R20c-4: LUT4 4-SG contiguous quarter-K, exact 8 KB ws reused as red[], constant lut (Drafter q/k/v!)
kernel void lut4_mmT_lr_4sg_c(device const uint4 *idx32 [[buffer(0)]],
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
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[(3 * 32 * T_VAL * 2 > 4 * 32 * 32) ? (3 * 32 * T_VAL * 2) : (4 * 32 * 32)];
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<1>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TB = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, TB, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup half *my_ws = ws + sgi * 1024u;
    threadgroup half2 *dst = (threadgroup half2 *)my_ws + (hk * 16u) * 16u + lr16;
    TA tA(my_ws, dextents<int32_t, 2>(32, 32));
    uint qk = nK32 >> 2;
    uint ks0 = sgi * qk, ks1 = (sgi == 3u) ? nK32 : (ks0 + qk);
    if (ks0 < ks1) {
        uint4 bv = idx32[base_tg + (ulong)ks0 * 32ul];
        for (uint ks = ks0; ks < ks1; ks++) {
            uint w0 = bv.x, w1 = bv.y, w2 = bv.z, w3 = bv.w;
            if (ks + 1u < ks1) bv = idx32[base_tg + (ulong)(ks + 1u) * 32ul];
            dst[0*16]=half2(lut[w0&15u],lut[(w0>>4)&15u]); dst[1*16]=half2(lut[(w0>>8)&15u],lut[(w0>>12)&15u]);
            dst[2*16]=half2(lut[(w0>>16)&15u],lut[(w0>>20)&15u]); dst[3*16]=half2(lut[(w0>>24)&15u],lut[w0>>28]);
            dst[4*16]=half2(lut[w1&15u],lut[(w1>>4)&15u]); dst[5*16]=half2(lut[(w1>>8)&15u],lut[(w1>>12)&15u]);
            dst[6*16]=half2(lut[(w1>>16)&15u],lut[(w1>>20)&15u]); dst[7*16]=half2(lut[(w1>>24)&15u],lut[w1>>28]);
            dst[8*16]=half2(lut[w2&15u],lut[(w2>>4)&15u]); dst[9*16]=half2(lut[(w2>>8)&15u],lut[(w2>>12)&15u]);
            dst[10*16]=half2(lut[(w2>>16)&15u],lut[(w2>>20)&15u]); dst[11*16]=half2(lut[(w2>>24)&15u],lut[w2>>28]);
            dst[12*16]=half2(lut[w3&15u],lut[(w3>>4)&15u]); dst[13*16]=half2(lut[(w3>>8)&15u],lut[(w3>>12)&15u]);
            dst[14*16]=half2(lut[(w3>>16)&15u],lut[(w3>>20)&15u]); dst[15*16]=half2(lut[(w3>>24)&15u],lut[w3>>28]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TB tB((device half *)x + (ulong)ks * 32ul * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
            op.run(tA, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *red = (threadgroup float *)ws;
    if (sgi > 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            red[((sgi - 1u) * 32u + ix[1]) * T_VAL + ix[0]] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto ix = cT.get_multidimensional_index(i);
            uint o = ix[1] * T_VAL + ix[0];
            cT[i] = (cT[i] + red[o] + red[32u * T_VAL + o] + red[64u * T_VAL + o]) * float(scale[tg * 32 + ix[1]]);
        }
        if (R_LR > 0) {
            constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<dlr, execution_simdgroups<1>> opl;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tLra((device half *)lra + (ulong)(tg * 32) * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
            opl.run(tLra, tTr, cT);
        }
        if (write_f16) {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y16[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = half(cT[i]);
            }
        } else {
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto ix = cT.get_multidimensional_index(i);
                y32[(ulong)(tg * 32 + ix[1]) * T_VAL + ix[0]] = cT[i];
            }
        }
    }
}
#endif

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

#if T_VAL <= 32
// Single-SIMDgroup (32-thread) INT8 GEMM + fused variable-rank low-rank A (-0.52ms T=8 / -1.37ms T=16!)
kernel void i8_mmT_lr_sg1(device const int8_t *w8 [[buffer(0)]],
                          device const half *scale [[buffer(1)]],
                          device const half *x [[buffer(2)]],
                          device const half *lra [[buffer(3)]],
                          device const half *tr16 [[buffer(4)]],
                          device float *y [[buffer(5)]],
                          constant uint &O [[buffer(6)]],
                          constant uint &K [[buffer(7)]],
                          constant uint &R_LR [[buffer(8)]],
                          uint tg [[threadgroup_position_in_grid]]) {
    const uint o0 = tg * 32u;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW((device int8_t *)w8 + (ulong)o0 * K, dextents<int32_t, 2>(int(K), 32));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half *)x, dextents<int32_t, 2>(T_VAL, int(K)));
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dm, execution_simdgroups<1>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tW), decltype(tX), float>();
    op.run(tW, tX, cT);

    constexpr auto dlr = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dlr, execution_simdgroups<1>> opl;
    using TL = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    TL tLra((device half *)lra + (ulong)o0 * R_LR, dextents<int32_t, 2>(int(R_LR), 32));
    TL tTr((device half *)tr16, dextents<int32_t, 2>(T_VAL, int(R_LR)));
    auto cL = opl.template get_destination_cooperative_tensor<TL, TL, float>();
    opl.run(tLra, tTr, cL);

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        uint col = ix[0], o = o0 + ix[1];
        y[o * T + col] = cT[i] * float(scale[o]) + cL[i];
    }
}

// Round 20: 4-SG INT8 GEMM + fused split-K part reduction inside threadgroup tr_tg (eliminates m4Dense2 for Attn k/v!)
kernel void i8_mmT_lr_fr(device const int8_t *w8 [[buffer(0)]],
                         device const half *scale [[buffer(1)]],
                         device const half *x [[buffer(2)]],
                         device const half *lra [[buffer(3)]],
                         device const float *part [[buffer(4)]],
                         device float *y [[buffer(5)]],
                         constant uint &O [[buffer(6)]],
                         constant uint &K [[buffer(7)]],
                         constant uint &R_LR [[buffer(8)]],
                         constant uint &splits [[buffer(9)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half tr_tg[64 * T_VAL];
    const uint o0 = tg * 32u;
    if (R_LR > 0 && splits > 0u) {
        uint n = R_LR * T_VAL;
        for (uint idx = tid; idx < n; idx += 128u) {
            float s = 0.0f;
            for (uint sp = 0; sp < splits; sp++) s += part[sp * n + idx];
            tr_tg[idx] = half(s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW((device int8_t *)w8 + (ulong)o0 * K, dextents<int32_t, 2>(int(K), 32));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half *)x, dextents<int32_t, 2>(T_VAL, int(K)));
    constexpr auto dm = matmul2d_descriptor(32, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dm, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tW), decltype(tX), float>();
    op.run(tW, tX, cT);

    constexpr auto dlr = matmul2d_descriptor(32, T_VAL, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dlr, execution_simdgroups<4>> opl;
    using TL = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using TTR = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    auto cL = opl.template get_destination_cooperative_tensor<TL, TTR, float>();
    for (uint16_t i = 0; i < cL.get_capacity(); ++i) if (cL.is_valid_element(i)) cL[i] = 0.0f;
    for (uint rs = 0; rs < R_LR; rs += 32) {
        TL tLra((device half *)lra + (ulong)o0 * R_LR + rs, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, int(R_LR)});
        TTR tTr(tr_tg + rs * T_VAL, dextents<int32_t, 2>(T_VAL, 32));
        opl.run(tLra, tTr, cL);
    }

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        uint col = ix[0], o = o0 + ix[1];
        y[o * T + col] = cT[i] * float(scale[o]) + cL[i];
    }
}

// Single-SIMDgroup (16xT) split-K dense fp16 GEMM (-1.8ms at T=8 with sp=16 on O=32 FFN!)
kernel void dense_splitk_sg1(device const half *W [[buffer(0)]],
                             device const half *x [[buffer(1)]],
                             device float *part [[buffer(2)]],
                             constant uint &O [[buffer(3)]],
                             constant uint &K [[buffer(4)]],
                             constant uint &KS [[buffer(5)]],
                             constant uint &K_stride [[buffer(6)]],
                             constant uint &K_off [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]]) {
    uint o0 = tg.x * 16u, k0 = tg.y * KS;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half *)W + (ulong)o0 * K_stride + K_off + k0, dextents<int32_t, 2>(int(KS), 16), array<int32_t, 2>{1, int(K_stride)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half *)x + (ulong)k0 * T_VAL, dextents<int32_t, 2>(T_VAL, int(KS)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(part + (ulong)(tg.y * O + o0) * T_VAL, dextents<int32_t, 2>(T_VAL, 16));
    constexpr auto dm = matmul2d_descriptor(16, T_VAL, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dm, execution_simdgroups<1>> op;
    op.run(tA, tB, tC);
}
#endif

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

#if T_VAL <= 32
// Single-pass FP32-accumulated dense LR projection for T=8/T=16/T=32 (eliminates split-K writes, reduce dispatch, and barrier).
// Grid: (O, 1, 1), TG: (128, 1, 1) -> 32..64 TGs saturating M6, 256 B TG mem, coalesced half4 loads on W and x.
kernel void dense_lr_dec(device const half *W [[buffer(0)]],
                         device const half *x [[buffer(1)]],
                         device float *y32 [[buffer(2)]],
                         device half *y16 [[buffer(3)]],
                         constant uint &O [[buffer(4)]],
                         constant uint &K [[buffer(5)]],
                         constant uint &write_f16 [[buffer(6)]],
                         uint o [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sl [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (o >= O) return;
    threadgroup float sm[4][T_VAL];
    device const half *wrow = W + (ulong)o * K;
    float acc[T_VAL];
    #pragma unroll
    for (uint t = 0; t < T_VAL; t++) acc[t] = 0.0f;

    for (uint k = tid * 4u; k < K; k += 512u) {
        half4 w4 = *(device const half4 *)(wrow + k);
        float w0 = float(w4.x), w1 = float(w4.y), w2 = float(w4.z), w3 = float(w4.w);
        device const half *x0 = x + (ulong)(k + 0u) * T_VAL;
        device const half *x1 = x + (ulong)(k + 1u) * T_VAL;
        device const half *x2 = x + (ulong)(k + 2u) * T_VAL;
        device const half *x3 = x + (ulong)(k + 3u) * T_VAL;
        #pragma unroll
        for (uint t = 0; t < T_VAL; t += 4u) {
            float4 a0 = float4(*(device const half4 *)(x0 + t));
            float4 a1 = float4(*(device const half4 *)(x1 + t));
            float4 a2 = float4(*(device const half4 *)(x2 + t));
            float4 a3 = float4(*(device const half4 *)(x3 + t));
            float4 r = fma(w0, a0, fma(w1, a1, fma(w2, a2, w3 * a3)));
            acc[t + 0u] += r.x;
            acc[t + 1u] += r.y;
            acc[t + 2u] += r.z;
            acc[t + 3u] += r.w;
        }
    }
    #pragma unroll
    for (uint t = 0; t < T_VAL; t++) {
        float s = simd_sum(acc[t]);
        if (sl == 0u) sm[sg][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T_VAL) {
        float tot = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
        y32[(ulong)o * T_VAL + tid] = tot;
        if (write_f16) y16[(ulong)o * T_VAL + tid] = half(tot);
    }
}
#endif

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

// Fused decode tree Conv1D + SiLU + Q/K L2-norm + V transpose: also writes packed qkh[8, 2*T, 128] (K then Q)!
// Grid: (40, 1, 1) x (128, 1, 1) -> 40 heads (0..7 Q, 8..15 K, 16..39 V), 128 threads = head_dim.
kernel void gdn_conv_qkv_dec(device const float *qkv [[buffer(0)]],
                             device const float *CS [[buffer(1)]],
                             device const float *cw [[buffer(2)]],
                             device float *qh [[buffer(3)]],
                             device float *kh [[buffer(4)]],
                             device float *vh [[buffer(5)]],
                             device float *qkh [[buffer(6)]],
                             constant TreeGDNPrm &tp [[buffer(7)]],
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
        if (h < 8u) {
            float qv = v * inv * 0.08838834764831845f;
            qh[(h * T + t) * 128u + d] = qv;
            qkh[(h * 2u * T + T + t) * 128u + d] = qv;
        } else {
            float kv = v * inv;
            uint kh_i = h - 8u;
            kh[(kh_i * T + t) * 128u + d] = kv;
            qkh[(kh_i * 2u * T + t) * 128u + d] = kv;
        }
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

// Round 20: GDN gates reading split-K part[2] directly (eliminates m4Dense2(ab) + barrier!)
kernel void gdn_gatesT_fr(device const float *part [[buffer(0)]],
                          device const float *dt [[buffer(1)]],
                          device const float *neg_a [[buffer(2)]],
                          device float *beta [[buffer(3)]],
                          device float *dec [[buffer(4)]],
                          constant uint &splits [[buffer(5)]],
                          uint2 p [[thread_position_in_grid]]) {
    uint h = p.x, t = p.y;
    if (h >= 24 || t >= T) return;
    uint n = 64u * T;
    float b = 0.0f, a = dt[h];
    for (uint sp = 0; sp < splits; sp++) {
        b += part[sp * n + h * T + t];
        a += part[sp * n + (32u + h) * T + t];
    }
    float sv = a > 20.0f ? a : log(1.0f + exp(a));
    beta[h * T + t] = 1.0f / (1.0f + exp(-b));
    dec[h * T + t] = exp(sv * neg_a[h]);
}

// Exact single-pass tree GDN recurrence: reads S_init once, solves exact ancestor-masked triangular system,
// saves U_pend[h, t, i] for post-accept state commit (gdn_state_commit).
kernel void gdn_recT_tree(device const float *q [[buffer(0)]],
                          device const float *k [[buffer(1)]],
                          device const float *v [[buffer(2)]],
                          device const float *dec [[buffer(3)]],
                          device const float *beta [[buffer(4)]],
                          device const half *S [[buffer(5)]],
                          device float *o [[buffer(6)]],
                          device float *U_pend [[buffer(7)]],
                          constant TreeGDNPrm &tp [[buffer(8)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sl [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    // Keep TG mem < 16 KB even at T=16 (11.3 KB vs 19.5 KB -> 2x occupancy on M6!) by reading L1-cached q directly.
    threadgroup float kt[T_VAL][128], gs[T_VAL], bs[T_VAL];
    threadgroup float cum[T_VAL][T_VAL], cum_root[T_VAL];
    threadgroup float KK[T_VAL][T_VAL], QK[T_VAL][T_VAL];

    uint h = tg.x, i = tg.y * 32 + (tid >> 2), l = tid & 3u, kh = h / 3;
    for (uint t = 0; t < T; t++) {
        kt[t][tid] = k[(kh * T + t) * 128 + tid];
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
        device const float *qt_row = q + (kh * T + t) * 128;
        #pragma unroll
        for (uint u = 0; u < 4; u++) {
            uint d = sl + u * 32;
            float ka = kt[a][d];
            dkk += kt[t][d] * ka;
            dqk += qt_row[d] * ka;
        }
        dkk = simd_sum(dkk);
        dqk = simd_sum(dqk);
        if (sl == 0) {
            KK[t][a] = (a < t) ? (c_ta * dkk) : 0.0f;
            QK[t][a] = c_ta * dqk;
        }
    }

    // 3. Single pass over S_init (FP16 S_x64 -> 2x less DRAM, matching single-Mac sa!)
    float4 s4[8];
    device const half4 *Srow = (device const half4 *)(S + (h * 128 + i) * 128);
    #pragma unroll
    for (uint j = 0; j < 8; j++) s4[j] = float4(Srow[j * 4u + l]) * (1.0f / 64.0f);
    float kdot[T_VAL], qdot[T_VAL];
    for (uint t = 0; t < T; t++) {
        float dk = 0.0f, dq = 0.0f;
        threadgroup const float4 *kt4 = (threadgroup const float4 *)kt[t];
        device const float4 *qt4 = (device const float4 *)(q + (kh * T + t) * 128);
        #pragma unroll
        for (uint j = 0; j < 8; j++) {
            float4 sv = s4[j];
            uint idx4 = j * 4u + l;
            dk += dot(sv, kt4[idx4]);
            dq += dot(sv, qt4[idx4]);
        }
        kdot[t] = quad_sum(dk);
        qdot[t] = quad_sum(dq);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Exact triangular forward solve per row i (lane l == 0, branchless fma, direct v load saves 16 regs!)
    if (l == 0) {
        float u[T_VAL];
        for (uint t = 0; t < T; t++) {
            float pred = cum_root[t] * kdot[t];
            for (uint a = 0; a < t; a++) pred = fma(KK[t][a], u[a], pred);
            float ut = bs[t] * (v[(h * T + t) * 128 + i] - pred);
            u[t] = ut;
            U_pend[(h * T + t) * 128 + i] = ut;
            float out = cum_root[t] * qdot[t];
            for (uint a = 0; a <= t; a++) out = fma(QK[t][a], u[a], out);
            o[(h * T + t) * 128 + i] = out;
        }
    }
}

#if T_VAL <= 16
// Hardware matmul2d 2-SG GDN recurrence with FP16 S_x64 (2x less DRAM + 2x faster FP16 matmul2d!)
// Grid: (24, 2, 1), TG: (64, 1, 1) -> 48 TGs, 64 rows/TG!
kernel void gdn_recT_qkh_2sg(device const float *qkh [[buffer(0)]],
                             device const float *v [[buffer(1)]],
                             device const float *dec [[buffer(2)]],
                             device const float *beta [[buffer(3)]],
                             device const half *S [[buffer(4)]],
                             device float *o [[buffer(5)]],
                             device float *U_pend [[buffer(6)]],
                             constant TreeGDNPrm &tp [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ds[T_VAL], bs[T_VAL], cum_root[T_VAL];
    threadgroup float kq_raw[2 * T_VAL * T_VAL];
    threadgroup float dot_out[64 * 2 * T_VAL];
    threadgroup half qkh16[2 * T_VAL * 128];
    uint h = tg.x, row0 = tg.y * 64u, kh = h / 3u;
    if (tid < T) { ds[tid] = dec[h * T + tid]; bs[tid] = beta[h * T + tid]; }

    device float *qkh_h = (device float *)qkh + (ulong)(kh * 2u * T) * 128u;
    for (uint k = tid; k < 2u * T * 128u; k += 64u) qkh16[k] = half(qkh_h[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto dmS = matmul2d_descriptor(64, 2 * T_VAL, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dmS, execution_simdgroups<2>> opS;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tS((device half *)S + (ulong)(h * 128u + row0) * 128u, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQKH16(qkh16, dextents<int32_t, 2>(128, 2 * T_VAL));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tDot(dot_out, dextents<int32_t, 2>(2 * T_VAL, 64));
    opS.run(tS, tQKH16, tDot);

    constexpr auto dmG = matmul2d_descriptor(2 * T_VAL, T_VAL, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dmG, execution_simdgroups<2>> opG;
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tQKH(qkh_h, dextents<int32_t, 2>(128, 2 * T_VAL));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tK(qkh_h, dextents<int32_t, 2>(128, T_VAL));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tG(kq_raw, dextents<int32_t, 2>(T_VAL, 2 * T_VAL));
    opG.run(tQKH, tK, tG);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < T) {
        uint t = tid;
        float c_row[T_VAL];
        for (uint a = 0; a < T; a++) c_row[a] = 0.0f;
        float prod = 1.0f; int cur = int(t);
        while (cur >= 0) { c_row[cur] = prod; prod *= ds[cur]; cur = tp.parent[cur]; }
        cum_root[t] = prod * (1.0f / 64.0f);
        for (uint a = 0; a < T; a++) {
            float c_ta = c_row[a];
            kq_raw[t * T + a] = (a < t) ? (c_ta * kq_raw[t * T + a]) : 0.0f;
            kq_raw[(T + t) * T + a] = (a <= t) ? (c_ta * kq_raw[(T + t) * T + a]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i = row0 + tid;
    float u[T_VAL];
    threadgroup const float *kd = dot_out + tid * (2u * T);
    threadgroup const float *qd = kd + T;
    for (uint t = 0; t < T; t++) {
        float pred = cum_root[t] * kd[t];
        threadgroup const float *kk_row = kq_raw + t * T;
        for (uint a = 0; a < t; a++) pred = fma(kk_row[a], u[a], pred);
        float ut = bs[t] * (v[(h * T + t) * 128u + i] - pred);
        u[t] = ut; U_pend[(h * T + t) * 128u + i] = ut;
        float out = cum_root[t] * qd[t];
        threadgroup const float *qk_row = kq_raw + (T + t) * T;
        for (uint a = 0; a <= t; a++) out = fma(qk_row[a], u[a], out);
        o[(h * T + t) * 128u + i] = out;
    }
}

// Batched multi-slot variant of gdn_recT_qkh_2sg (compiled at T_VAL==8):
// Reads betaT/decT directly from [24, T_out] at t_off, writes dec_pend[24, 8] and oT[24, T_out, 128] directly!
// Eliminates ALL g_split_gates_b2 + g_pack_o_b2 dispatches and 48 GPU barriers per verify!
kernel void gdn_recT_qkh_2sg_b2(device const float *qkh [[buffer(0)]],
                                device const float *v [[buffer(1)]],
                                device const float *decT [[buffer(2)]],
                                device const float *betaT [[buffer(3)]],
                                device const half *S [[buffer(4)]],
                                device float *oT [[buffer(5)]],
                                device float *U_pend [[buffer(6)]],
                                constant TreeGDNPrm &tp [[buffer(7)]],
                                device float *dec_pend [[buffer(8)]],
                                constant uint2 &t_info [[buffer(9)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float ds[T_VAL], bs[T_VAL], cum_root[T_VAL];
    threadgroup float kq_raw[2 * T_VAL * T_VAL];
    threadgroup float dot_out[64 * 2 * T_VAL];
    threadgroup half qkh16[2 * T_VAL * 128];
    uint h = tg.x, row0 = tg.y * 64u, kh = h / 3u;
    uint T_out = t_info.x, t_off = t_info.y;
    if (tid < T) {
        float dv = decT[h * T_out + t_off + tid];
        ds[tid] = dv;
        bs[tid] = betaT[h * T_out + t_off + tid];
        if (tg.y == 0u) dec_pend[h * T + tid] = dv;
    }

    device float *qkh_h = (device float *)qkh + (ulong)(kh * 2u * T) * 128u;
    for (uint k = tid; k < 2u * T * 128u; k += 64u) qkh16[k] = half(qkh_h[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto dmS = matmul2d_descriptor(64, 2 * T_VAL, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dmS, execution_simdgroups<2>> opS;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tS((device half *)S + (ulong)(h * 128u + row0) * 128u, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQKH16(qkh16, dextents<int32_t, 2>(128, 2 * T_VAL));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tDot(dot_out, dextents<int32_t, 2>(2 * T_VAL, 64));
    opS.run(tS, tQKH16, tDot);

    constexpr auto dmG = matmul2d_descriptor(2 * T_VAL, T_VAL, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dmG, execution_simdgroups<2>> opG;
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tQKH(qkh_h, dextents<int32_t, 2>(128, 2 * T_VAL));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tK(qkh_h, dextents<int32_t, 2>(128, T_VAL));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tG(kq_raw, dextents<int32_t, 2>(T_VAL, 2 * T_VAL));
    opG.run(tQKH, tK, tG);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < T) {
        uint t = tid;
        float c_row[T_VAL];
        for (uint a = 0; a < T; a++) c_row[a] = 0.0f;
        float prod = 1.0f; int cur = int(t);
        while (cur >= 0) { c_row[cur] = prod; prod *= ds[cur]; cur = tp.parent[cur]; }
        cum_root[t] = prod * (1.0f / 64.0f);
        for (uint a = 0; a < T; a++) {
            float c_ta = c_row[a];
            kq_raw[t * T + a] = (a < t) ? (c_ta * kq_raw[t * T + a]) : 0.0f;
            kq_raw[(T + t) * T + a] = (a <= t) ? (c_ta * kq_raw[(T + t) * T + a]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i = row0 + tid;
    float u[T_VAL];
    threadgroup const float *kd = dot_out + tid * (2u * T);
    threadgroup const float *qd = kd + T;
    for (uint t = 0; t < T; t++) {
        float pred = cum_root[t] * kd[t];
        threadgroup const float *kk_row = kq_raw + t * T;
        for (uint a = 0; a < t; a++) pred = fma(kk_row[a], u[a], pred);
        float ut = bs[t] * (v[(h * T + t) * 128u + i] - pred);
        u[t] = ut; U_pend[(h * T + t) * 128u + i] = ut;
        float out = cum_root[t] * qd[t];
        threadgroup const float *qk_row = kq_raw + (T + t) * T;
        for (uint a = 0; a <= t; a++) out = fma(qk_row[a], u[a], out);
        oT[(h * T_out + t_off + t) * 128u + i] = out;
    }
}

#if T_VAL == 8
// Fused GDN state commit + direct multi-slot recurrence:
// Reads S_old ONCE (eliminating 151 MB/cycle redundant DRAM read + 192 g_rec_c dispatches + 48 barriers!),
// updates S_new in coalesced 8-lane bursts to DRAM + on-chip S_tg[64*128], then runs opS directly from S_tg!
kernel void gdn_commit_and_recT_qkh_2sg_b2(device const float *qkh [[buffer(0)]],
                                           device const float *v [[buffer(1)]],
                                           device const float *decT [[buffer(2)]],
                                           device const float *betaT [[buffer(3)]],
                                           device half *S [[buffer(4)]],
                                           device float *oT [[buffer(5)]],
                                           device float *U_pend [[buffer(6)]],
                                           constant TreeGDNPrm &tp [[buffer(7)]],
                                           device float *dec_pend [[buffer(8)]],
                                           constant uint2 &t_info [[buffer(9)]],
                                           device const float *cm_k [[buffer(10)]],
                                           device const float *cm_dec [[buffer(11)]],
                                           constant TreeGDNPrm &cm_tp [[buffer(12)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[64 * 2 * T_VAL];    //  4,096 B (kt[T_VAL][128] before opS; dot_out after!)
    threadgroup half qkh16[2 * T_VAL * 128];      //  4,096 B
    threadgroup float kq_raw[2 * T_VAL * T_VAL];  //    512 B
    threadgroup float ds[T_VAL], bs[T_VAL], cum_root[T_VAL], wt[T_VAL];
    threadgroup float g_end;

    uint h = tg.x, row0 = tg.y * 64u, kh = h / 3u;
    uint T_out = t_info.x, t_off = t_info.y;
    uint k1 = cm_tp.commit_len;

    for (uint m = 0u; m < k1; m++) {
        uint row = cm_tp.commit_path[m];
        ulong base = (ulong)(kh * T + row) * 128ul;
        scratch[m * 128u + tid]       = cm_k[base + tid];
        scratch[m * 128u + tid + 64u] = cm_k[base + tid + 64u];
    }
    if (tid == 0u) {
        float d = 1.0f;
        for (int m = int(k1) - 1; m >= 0; m--) {
            wt[m] = d;
            d *= cm_dec[h * T + cm_tp.commit_path[m]];
        }
        g_end = d;
    }
    if (tid < T) {
        float dv = decT[h * T_out + t_off + tid];
        ds[tid] = dv;
        bs[tid] = betaT[h * T_out + t_off + tid];
        if (tg.y == 0u) dec_pend[h * T + tid] = dv;
    }
    device float *qkh_h = (device float *)qkh + (ulong)(kh * 2u * T) * 128u;
    for (uint k = tid; k < 2u * T * 128u; k += 64u) qkh16[k] = half(qkh_h[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced 8-threads-per-row in-place update of S (16 KB/TG stays L1-hot for opS; only 8.8 KB TG mem -> 3 TGs/core!)
    float ge = g_end * (1.0f / 64.0f);
    uint rb = tid >> 3, l = tid & 7u, sg_rb = (tid & 31u) >> 3;
    for (uint pass = 0u; pass < 8u; pass++) {
        uint r = pass * 8u + rb;
        uint i_row = row0 + r;
        float uw_l = (l < k1) ? (wt[l] * U_pend[(h * T + cm_tp.commit_path[l]) * 128u + i_row]) : 0.0f;
        device half4 *Srow = (device half4 *)(S + (ulong)(h * 128u + i_row) * 128u);
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            uint idx4 = j * 8u + l;
            float4 sv = float4(Srow[idx4]) * ge;
            for (uint m = 0u; m < k1; m++) {
                float uwm = simd_shuffle(uw_l, (sg_rb << 3) | m);
                float4 kv = *(threadgroup const float4 *)(scratch + m * 128u + idx4 * 4u);
                sv += uwm * kv;
            }
            Srow[idx4] = half4(sv * 64.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    constexpr auto dmS = matmul2d_descriptor(64, 2 * T_VAL, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dmS, execution_simdgroups<2>> opS;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tS(S + (ulong)(h * 128u + row0) * 128u, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQKH16(qkh16, dextents<int32_t, 2>(128, 2 * T_VAL));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tDot(scratch, dextents<int32_t, 2>(2 * T_VAL, 64));
    opS.run(tS, tQKH16, tDot);

    constexpr auto dmG = matmul2d_descriptor(2 * T_VAL, T_VAL, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dmG, execution_simdgroups<2>> opG;
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tQKH(qkh_h, dextents<int32_t, 2>(128, 2 * T_VAL));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tK(qkh_h, dextents<int32_t, 2>(128, T_VAL));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tG(kq_raw, dextents<int32_t, 2>(T_VAL, 2 * T_VAL));
    opG.run(tQKH, tK, tG);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < T) {
        uint t = tid;
        float c_row[T_VAL];
        for (uint a = 0; a < T; a++) c_row[a] = 0.0f;
        float prod = 1.0f; int cur = int(t);
        while (cur >= 0) { c_row[cur] = prod; prod *= ds[cur]; cur = tp.parent[cur]; }
        cum_root[t] = prod * (1.0f / 64.0f);
        for (uint a = 0; a < T; a++) {
            float c_ta = c_row[a];
            kq_raw[t * T + a] = (a < t) ? (c_ta * kq_raw[t * T + a]) : 0.0f;
            kq_raw[(T + t) * T + a] = (a <= t) ? (c_ta * kq_raw[(T + t) * T + a]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i = row0 + tid;
    float u[T_VAL];
    threadgroup const float *kd = scratch + tid * (2u * T);
    threadgroup const float *qd = kd + T;
    for (uint t = 0; t < T; t++) {
        float pred = cum_root[t] * kd[t];
        threadgroup const float *kk_row = kq_raw + t * T;
        for (uint a = 0; a < t; a++) pred = fma(kk_row[a], u[a], pred);
        float ut = bs[t] * (v[(h * T + t) * 128u + i] - pred);
        u[t] = ut; U_pend[(h * T + t) * 128u + i] = ut;
        float out = cum_root[t] * qd[t];
        threadgroup const float *qk_row = kq_raw + (T + t) * T;
        for (uint a = 0; a <= t; a++) out = fma(qk_row[a], u[a], out);
        oT[(h * T_out + t_off + t) * 128u + i] = out;
    }
}
#endif
#endif

// Single-pass accepted-path GDN state commit on FP16 S_x64 (halves DRAM traffic: 151 -> 75.5 MB/cycle!)
kernel void gdn_state_commit(device const float *k [[buffer(0)]],
                             device const float *dec [[buffer(1)]],
                             device const float *U_pend [[buffer(2)]],
                             device half *S [[buffer(3)]],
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
    float ge = g_end * (1.0f / 64.0f);
    device half4 *Srow = (device half4 *)(S + (h * 128 + i) * 128);
    #pragma unroll
    for (uint j = 0; j < 8; j++) {
        uint idx4 = j * 4u + l;
        float4 sv = float4(Srow[idx4]) * ge;
        for (uint m = 0; m < k1; m++) {
            float4 kv = *(threadgroup const float4 *)(kt[m] + idx4 * 4u);
            sv += uw[m] * kv;
        }
        Srow[idx4] = half4(sv * 64.0f);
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
        bool full = (kb + SUB <= p.p0);
        if (full) {
            for (uint j = t; j < SUB; j += NT) {
                ks[j] = float(KS[gh * R + kb + j]);
                vs[j] = float(VS[gh * R + kb + j]);
            }
        } else {
            for (uint j = t; j < SUB; j += NT) {
                bool in = (kb + j) < p.n;
                ks[j] = in ? float(KS[gh * R + kb + j]) : 0.0f;
                vs[j] = in ? float(VS[gh * R + kb + j]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK((device int8_t *)K8 + (ulong)gh * 256 * R + kb, dextents<int32_t, 2>(SUB, 256),
                                                                      array<int32_t, 2>{1, int(R)});
        auto cI = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), int32_t>();
        qk.run(tQ, tK, cI);

        float sc[32];
        float xA = -INFINITY, xB = -INFINITY;
        if (full) {
            #pragma unroll
            for (uint16_t i = 0; i < 32; ++i) {
                auto ix = cI.get_multidimensional_index(i);
                float s = float(cI[i]) * qs[ix[1]] * ks[ix[0]];
                sc[i] = s;
                if (uint(ix[1]) < 8) xA = max(xA, s); else xB = max(xB, s);
            }
        } else {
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
        if (full) {
            #pragma unroll
            for (uint16_t i = 0; i < 32; ++i) {
                auto ix = cI.get_multidimensional_index(i);
                bool isA = uint(ix[1]) < 8;
                float e = exp(sc[i] - (isA ? mA : mB));
                if (isA) sA += e; else sB += e;
                S[ix[1] * SUB + ix[0]] = half(e * vs[ix[0]]);
            }
        } else {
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
        }
        sA += simd_shuffle_xor(sA, 1); sA += simd_shuffle_xor(sA, 8);
        sB += simd_shuffle_xor(sB, 1); sB += simd_shuffle_xor(sB, 8);
        if (wr) { red2[sgi][rA] = sA; red2[sgi][rB] = sB; if (sgi == 0) { alpha_tg[rA] = aA; alpha_tg[rB] = aB; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float uA = 0.0f, uB = 0.0f;
        for (int s_ = 0; s_ < NSG; ++s_) { uA += red2[s_][rA]; uB += red2[s_][rB]; }
        lA = lA * aA + uA; lB = lB * aB + uB;
        if (kb > k0) {
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (!cO.is_valid_element(i)) continue;
                auto ix = cO.get_multidimensional_index(i);
                cO[i] *= alpha_tg[ix[1]];
            }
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
                         device half *S [[buffer(5)]],
                         device float *o [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 kt[2][32], qt[2][32];
    uint h = tg.x, i = tg.y * 32 + (tid >> 2), l = tid & 3u, kh = h / 3;
    float s[32];
    for (uint j = 0; j < 32; j++) s[j] = float(S[(h * 128 + i) * 128 + l * 32 + j]) * (1.0f / 64.0f);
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
    for (uint j = 0; j < 32; j++) S[(h * 128 + i) * 128 + l * 32 + j] = half(s[j] * 64.0f);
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
    device half *row = S + (ulong)r * TK;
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
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tP(P + (ulong)r0 * TK, dextents<int32_t, 2>(int(n), 64),
                                                                array<int32_t, 2>{1, int(TK)});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tV(V8 + ((ulong)gh * Lmax + a) * 256 + dt * 64,
                                                                  dextents<int32_t, 2>(64, int(n)),
                                                                  array<int32_t, 2>{1, 256});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(O + (ulong)r0 * 256ul + dt * 64, dextents<int32_t, 2>(64, 64),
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
        O_acc[(ulong)r * 256ul + d] = oa;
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

// Fast 128-thread FP8 softmax for TK <= 512 (n <= 512, n % 4 == 0): 1 half4/thread, 0 loop, 2x occupancy!
// Grid: (12 * T_VAL, 1, 1) x 128 threads.
kernel void attn_softmax8_f8_tk512(device const half *S [[buffer(0)]],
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
    threadgroup float part[4];
    device const half *row = S + (ulong)r * TK;
    device uchar *prow = P8 + (ulong)r * n;
#if T_VAL >= 256
    int lim = int(p0 + (r & 127u) + 1) - int(a);
#else
    int lim = int(p0 + (r & (T_VAL - 1u)) + 1) - int(a);
#endif
    uint nv = uint(clamp(lim, 0, int(n)));
    uint nv4 = nv >> 2, n4 = n >> 2;
    half4 x = half4(-INFINITY);
    if (tid < nv4) {
        x = ((device const half4 *)row)[tid];
    } else if (tid * 4u < nv) {
        uint j0 = tid * 4u;
        x = half4((j0 < nv) ? row[j0] : half(-INFINITY),
                  (j0 + 1 < nv) ? row[j0 + 1] : half(-INFINITY),
                  (j0 + 2 < nv) ? row[j0 + 2] : half(-INFINITY),
                  (j0 + 3 < nv) ? row[j0 + 3] : half(-INFINITY));
    }
    float m = simd_max(float(max(max(x.x, x.y), max(x.z, x.w))));
    if (sl == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = max(max(part[0], part[1]), max(part[2], part[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    if (tid < n4) {
        half4 e = (m > -INFINITY) ? exp(x - half4(half(m))) : half4(0.0h);
        if (tid >= nv4) {
            uint j0 = tid * 4u;
            e = half4((j0 < nv) ? e.x : 0.0h, (j0 + 1 < nv) ? e.y : 0.0h,
                      (j0 + 2 < nv) ? e.z : 0.0h, (j0 + 3 < nv) ? e.w : 0.0h);
        }
        half4 es = e * 256.0h;
        ((device uchar4 *)prow)[tid] = uchar4(uchar(e4m3_h(es.x)), uchar(e4m3_h(es.y)), uchar(e4m3_h(es.z)), uchar(e4m3_h(es.w)));
        s = float(e.x) + float(e.y) + float(e.z) + float(e.w);
    }
    s = simd_sum(s);
    if (sl == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        st[2 * r] = m;
        st[2 * r + 1] = (part[0] + part[1] + part[2] + part[3]) * 256.0f;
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
    device const half *row = S + (ulong)r * TK;
    device uchar *prow = P8 + (ulong)r * n;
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

// ====================================================================================================================
// ---- TP2 Metal 4.1 GPU DFlash2 Drafter Kernels (T_VAL == 8, 5 layers, 460/498 MB per Mac -> ~3.8 ms GPU!) ----------
// ====================================================================================================================
#if T_VAL == 8

// 1. FP32 RMSNorm + optional layer-0 mask_scale (0.7 for t>=1, 1.0 otherwise) -> half [5120, 8]
kernel void draft_rms_mask(device const float *x [[buffer(0)]],
                           device const float *ln [[buffer(1)]],
                           device half *out [[buffer(2)]],
                           constant float &mask_scale [[buffer(3)]],
                           uint t [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint c = tid; c < 5120u; c += 256u) {
        float v = x[c * 8u + t];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? red[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) red[0] = rsqrt(tot / 5120.0f + 1e-6f) * (t > 0u ? mask_scale : 1.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = red[0];
    for (uint c = tid; c < 5120u; c += 256u) {
        out[c * 8u + t] = half(x[c * 8u + t] * sc * ln[c]);
    }
}

// 2. Dynamic 2-tap grouped conv (side 0): vectorized half4x2!
kernel void draft_gconv0(device const half *n [[buffer(0)]],
                         device const float *dyn [[buffer(1)]],
                         device const float *base [[buffer(2)]],
                         device half *out [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= 5120u) return;
    uint c = gid, g = c >> 4;
    float b0 = base[c], b1 = base[5120u + c];
    float4 n0 = float4(*(device const half4 *)(n + c * 8u));
    float4 n1 = float4(*(device const half4 *)(n + c * 8u + 4u));
    float4 d00 = *(device const float4 *)(dyn + g * 8u) + b0;
    float4 d01 = *(device const float4 *)(dyn + g * 8u + 4u) + b0;
    float4 d10 = *(device const float4 *)(dyn + (320u + g) * 8u) + b1;
    float4 d11 = *(device const float4 *)(dyn + (320u + g) * 8u + 4u) + b1;
    float4 p0 = float4(0.0f, n0.x, n0.y, n0.z);
    float4 p1 = float4(n0.w, n1.x, n1.y, n1.z);
    *(device half4 *)(out + c * 8u)      = half4(d00 * n0 + d10 * p0);
    *(device half4 *)(out + c * 8u + 4u) = half4(d01 * n1 + d11 * p1);
}

// 3. Dynamic 2-tap grouped conv (side 1) + residual add into x_f32 [5120, 8] in-place (vectorized float4x2!)
kernel void draft_gconv1_add(device float *x [[buffer(0)]],
                             device const half *y [[buffer(1)]],
                             device const float *dyn [[buffer(2)]],
                             device const float *base [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= 5120u) return;
    uint c = gid, g = c >> 4;
    float b0 = base[10240u + c], b1 = base[15360u + c];
    float4 x0 = *(device const float4 *)(x + c * 8u);
    float4 x1 = *(device const float4 *)(x + c * 8u + 4u);
    float4 y0 = float4(*(device const half4 *)(y + c * 8u)) * 256.0f;
    float4 y1 = float4(*(device const half4 *)(y + c * 8u + 4u)) * 256.0f;
    float4 d00 = *(device const float4 *)(dyn + (640u + g) * 8u) + b0;
    float4 d01 = *(device const float4 *)(dyn + (640u + g) * 8u + 4u) + b0;
    float4 d10 = *(device const float4 *)(dyn + (960u + g) * 8u) + b1;
    float4 d11 = *(device const float4 *)(dyn + (960u + g) * 8u + 4u) + b1;
    float4 p0 = float4(0.0f, y0.x, y0.y, y0.z);
    float4 p1 = float4(y0.w, y1.x, y1.y, y1.z);
    *(device float4 *)(x + c * 8u)      = x0 + d00 * y0 + d10 * p0;
    *(device float4 *)(x + c * 8u + 4u) = x1 + d01 * y1 + d11 * p1;
}

// 3b. Fused gconv1_add + partial sum-of-squares (20 TGs x 256, coalesced float4x2 -> replaces strided 8-TG d_rms!)
kernel void draft_gconv1_ss(device float *x [[buffer(0)]],
                            device const half *y [[buffer(1)]],
                            device const float *dyn [[buffer(2)]],
                            device const float *base [[buffer(3)]],
                            device float *part_ss [[buffer(4)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8][8];
    uint c = tg * 256u + tid, g = c >> 4;
    float b0 = base[10240u + c], b1 = base[15360u + c];
    float4 x0 = *(device const float4 *)(x + c * 8u);
    float4 x1 = *(device const float4 *)(x + c * 8u + 4u);
    float4 y0 = float4(*(device const half4 *)(y + c * 8u)) * 256.0f;
    float4 y1 = float4(*(device const half4 *)(y + c * 8u + 4u)) * 256.0f;
    float4 d00 = *(device const float4 *)(dyn + (640u + g) * 8u) + b0;
    float4 d01 = *(device const float4 *)(dyn + (640u + g) * 8u + 4u) + b0;
    float4 d10 = *(device const float4 *)(dyn + (960u + g) * 8u) + b1;
    float4 d11 = *(device const float4 *)(dyn + (960u + g) * 8u + 4u) + b1;
    float4 p0 = float4(0.0f, y0.x, y0.y, y0.z);
    float4 p1 = float4(y0.w, y1.x, y1.y, y1.z);
    x0 += d00 * y0 + d10 * p0;
    x1 += d01 * y1 + d11 * p1;
    *(device float4 *)(x + c * 8u) = x0;
    *(device float4 *)(x + c * 8u + 4u) = x1;
    float4 s0 = x0 * x0, s1 = x1 * x1;
    uint sg = tid >> 5, sl = tid & 31u;
    float a0 = simd_sum(s0.x), a1 = simd_sum(s0.y), a2 = simd_sum(s0.z), a3 = simd_sum(s0.w);
    float a4 = simd_sum(s1.x), a5 = simd_sum(s1.y), a6 = simd_sum(s1.z), a7 = simd_sum(s1.w);
    if (sl == 0u) {
        red[sg][0]=a0; red[sg][1]=a1; red[sg][2]=a2; red[sg][3]=a3;
        red[sg][4]=a4; red[sg][5]=a5; red[sg][6]=a6; red[sg][7]=a7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        float tot = red[0][tid]+red[1][tid]+red[2][tid]+red[3][tid]+red[4][tid]+red[5][tid]+red[6][tid]+red[7][tid];
        part_ss[tg * 8u + tid] = tot;
    }
}

// 3c. Coalesced 20-TG RMS apply using part_ss[20][8] (float4x2 -> half4x2!)
kernel void draft_rms_apply(device const float *x [[buffer(0)]],
                            device const float *ln [[buffer(1)]],
                            device const float *part_ss [[buffer(2)]],
                            device half *out [[buffer(3)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sc[8];
    if (tid < 8u) {
        float tot = 0.0f;
        for (uint k = 0; k < 20u; k++) tot += part_ss[k * 8u + tid];
        sc[tid] = rsqrt(tot / 5120.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = tg * 256u + tid;
    float w = ln[c];
    float4 sc0 = float4(sc[0], sc[1], sc[2], sc[3]) * w;
    float4 sc1 = float4(sc[4], sc[5], sc[6], sc[7]) * w;
    *(device half4 *)(out + c * 8u)      = half4(*(device const float4 *)(x + c * 8u) * sc0);
    *(device half4 *)(out + c * 8u + 4u) = half4(*(device const float4 *)(x + c * 8u + 4u) * sc1);
}

// 4. Q/K RMSNorm + NeoX half-split RoPE + write block Q[4_kv, 4_grp*8, 128] f16 and KB/VB into ring[4, 2056, 128] at slots 2048..2055!
//    Grid: (24, 8, 1) x 128 threads: tg.x in [0..15] -> Q head, [16..19] -> K head, [20..23] -> V head; tg.y = t in [0..7]
kernel void draft_qkv_rope(device const float *q_in [[buffer(0)]],
                           device const float *k_in [[buffer(1)]],
                           device const float *v_in [[buffer(2)]],
                           device const float *qn [[buffer(3)]],
                           device const float *kn [[buffer(4)]],
                           device const float *qcs [[buffer(5)]], // [8, 64, 2] (cos, sin) for half-dim 0..63
                           device half *Q_out [[buffer(6)]],      // [4_kv, 32_rows(4_grp*8_t), 128]
                           device half *ring_K [[buffer(7)]],     // [4_kv, 2056, 128] (block goes to 2048+t)
                           device half *ring_V [[buffer(8)]],     // [4_kv, 2056, 128] (block goes to 2048+t)
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint d [[thread_index_in_threadgroup]]) {
    uint hid = tg.x, t = tg.y;
    if (hid >= 20u) {
        uint kh = hid - 20u;
        float v = v_in[(kh * 128u + d) * 8u + t];
        ring_V[((ulong)kh * 2056u + 2048u + t) * 128u + d] = half(v);
        return;
    }
    threadgroup float tmp[128];
    threadgroup float red[4];
    bool is_q = (hid < 16u);
    float val = is_q ? q_in[(hid * 128u + d) * 8u + t] : k_in[((hid - 16u) * 128u + d) * 8u + t];
    float ss = simd_sum(val * val);
    if ((d & 31u) == 0u) red[d >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (d < 4u) ? red[d] : 0.0f;
    tot = simd_sum(tot);
    if (d == 0u) red[0] = rsqrt(tot / 128.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float nv = val * red[0] * (is_q ? qn[d] : kn[d]);
    tmp[d] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint hd = d & 63u;
    float co = qcs[(t * 64u + hd) * 2u], si = qcs[(t * 64u + hd) * 2u + 1u];
    float rot = (d < 64u) ? (nv * co - tmp[d + 64u] * si) : (nv * co + tmp[d - 64u] * si);
    if (is_q) {
        uint kh = hid >> 2, g = hid & 3u;
        Q_out[((ulong)kh * 32u + g * 8u + t) * 128u + d] = half(rot);
    } else {
        uint kh = hid - 16u;
        ring_K[((ulong)kh * 2056u + 2048u + t) * 128u + d] = half(rot);
    }
}

// 5. Write n_rows (<=8) context K/V rows into ring_K/ring_V [4, 2056, 128] at slots[j] = pos[j] % 2048!
//    Grid: (4_kv, n_rows, 1) x 128 threads
kernel void draft_ctx_kv_write(device const float *k_in [[buffer(0)]],
                               device const float *v_in [[buffer(1)]],
                               device const float *kn [[buffer(2)]],
                               device const float *ccs [[buffer(3)]], // [8, 64, 2]
                               constant uint *slots [[buffer(4)]],    // 8 slots
                               device half *ring_K [[buffer(5)]],
                               device half *ring_V [[buffer(6)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint d [[thread_index_in_threadgroup]]) {
    uint kh = tg.x, j = tg.y;
    uint sl = slots[j];
    ring_V[((ulong)kh * 2056u + sl) * 128u + d] = half(v_in[(kh * 128u + d) * 8u + j]);
    threadgroup float tmp[128];
    threadgroup float red[4];
    float val = k_in[(kh * 128u + d) * 8u + j];
    float ss = simd_sum(val * val);
    if ((d & 31u) == 0u) red[d >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (d < 4u) ? red[d] : 0.0f;
    tot = simd_sum(tot);
    if (d == 0u) red[0] = rsqrt(tot / 128.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float nv = val * red[0] * kn[d];
    tmp[d] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint hd = d & 63u;
    float co = ccs[(j * 64u + hd) * 2u], si = ccs[(j * 64u + hd) * 2u + 1u];
    float rot = (d < 64u) ? (nv * co - tmp[d + 64u] * si) : (nv * co + tmp[d - 64u] * si);
    ring_K[((ulong)kh * 2056u + sl) * 128u + d] = half(rot);
}

// 5b. Indexed variant for head_T8/T16-overlapped precomputed K/V (k_in/v_in: [2, 5, 512, 8] -> offset to layer l; handles n_rows=1..16!)
kernel void draft_ctx_kv_write_idx(device const float *k_in [[buffer(0)]],
                                   device const float *v_in [[buffer(1)]],
                                   device const float *kn [[buffer(2)]],
                                   device const float *ccs [[buffer(3)]],     // [16, 64, 2]
                                   constant uint *slots [[buffer(4)]],        // 16 slots
                                   device half *ring_K [[buffer(5)]],
                                   device half *ring_V [[buffer(6)]],
                                   constant uint *src_idx [[buffer(7)]],      // 16 source indices (0..15)
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint d [[thread_index_in_threadgroup]]) {
    uint kh = tg.x, j = tg.y;
    uint sl = slots[j];
    uint si = src_idx[j];
    uint ch = si >> 3u;
    uint col = si & 7u;
    ulong base = (ulong)ch * (5ul * 512ul * 8ul) + (ulong)(kh * 128u + d) * 8ul + (ulong)col;
    ring_V[((ulong)kh * 2056u + sl) * 128u + d] = half(v_in[base]);
    threadgroup float tmp[128];
    threadgroup float red[4];
    float val = k_in[base];
    float ss = simd_sum(val * val);
    if ((d & 31u) == 0u) red[d >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (d < 4u) ? red[d] : 0.0f;
    tot = simd_sum(tot);
    if (d == 0u) red[0] = rsqrt(tot / 128.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float nv = val * red[0] * kn[d];
    tmp[d] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint hd = d & 63u;
    float co = ccs[(j * 64u + hd) * 2u], si_r = ccs[(j * 64u + hd) * 2u + 1u];
    float rot = (d < 64u) ? (nv * co - tmp[d + 64u] * si_r) : (nv * co + tmp[d - 64u] * si_r);
    ring_K[((ulong)kh * 2056u + sl) * 128u + d] = half(rot);
}

// 6. Fast FP16 matmul2d Sliding-Window Attention over ring_K/V[4, 2056, 128] (W=2048 + 8 block slots!)
//    Grid: (nc, 2_qhalf, 4_kv) x 128 threads; each TG handles 16 Q rows x ck=512 keys (+ block 8 keys in last chunk!).
//    Then draft_attn_merge combines nc partial outputs into out_f16 [2048, 8]!
struct DraftAttnPrm { uint max_slot; uint ck; uint nc; uint pad; };

kernel void draft_attn_ring(device const half *Q [[buffer(0)]],       // [4, 32, 128]
                            device const half *ring_K [[buffer(1)]],  // [4, 2056, 128]
                            device const half *ring_V [[buffer(2)]],  // [4, 2056, 128]
                            device const uint8_t *vis [[buffer(3)]],  // [8, 2048] (1=vis, 0=masked)
                            device float *OP [[buffer(4)]],           // [4, nc, 32, 128]
                            device float *MP [[buffer(5)]],           // [4, nc, 32]
                            device float *LP [[buffer(6)]],           // [4, nc, 32]
                            constant DraftAttnPrm &p [[buffer(7)]],
                            device half *direct_out [[buffer(8)]],    // [2048, 8] written directly when p.nc == 1!
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
    constexpr int NSG = 4, SUB = 128, M = 16;
    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    threadgroup half S[M * SUB];
    threadgroup float red[NSG][M], red2[NSG][M], alpha_tg[M];

    uint c = tg.x, qi = tg.y, kh = tg.z, r0 = qi * M, lane = t & 31u, sgi = t >> 5;
    uint k0 = c * p.ck, k1 = min(k0 + p.ck, p.max_slot);
    uint slot_base = (kh * p.nc + c) * 32u + r0;
    uint rA = ((lane >> 1) & 3u) | ((lane >> 2) & 4u), rB = rA + 8u;
    bool wr = (lane & 9u) == 0u;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half *)Q + ((ulong)kh * 32u + r0) * 128u, dextents<int32_t, 2>(128, M));
    constexpr auto dqk = matmul2d_descriptor(M, SUB, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dqk, execution_simdgroups<NSG>> qk;
    constexpr auto dpv = matmul2d_descriptor(M, 128, SUB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dpv, execution_simdgroups<NSG>> pv;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(S, dextents<int32_t, 2>(SUB, M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV0((device half *)ring_V + (ulong)kh * 2056u * 128u, dextents<int32_t, 2>(128, SUB));
    auto cO = pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;
    bool first_blk = true;

    // 1. Ring slots [k0, k1) in steps of SUB=128
    for (uint kb = k0; kb < k1; kb += SUB) {
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK((device half *)ring_K + ((ulong)kh * 2056u + kb) * 128u, dextents<int32_t, 2>(128, SUB));
        auto cS = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        qk.run(tQ, tK, cS);

        float sc[16];
        float xA = -INFINITY, xB = -INFINITY;
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            sc[i] = -INFINITY;
            if (!cS.is_valid_element(i)) continue;
            auto ix = cS.get_multidimensional_index(i);
            uint key = kb + uint(ix[0]), tok = (r0 + uint(ix[1])) & 7u;
            bool ok = (key < p.max_slot) && (vis[tok * 2048u + key] != 0u);
            float s = ok ? (cS[i] * SCALE) : -INFINITY;
            sc[i] = s;
            if (uint(ix[1]) < 8u) xA = max(xA, s); else xB = max(xB, s);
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
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (!cS.is_valid_element(i)) continue;
            auto ix = cS.get_multidimensional_index(i);
            bool isA = uint(ix[1]) < 8u;
            float sv = sc[i], mn = isA ? mA : mB;
            float e = (sv == -INFINITY) ? 0.0f : exp(sv - mn);
            if (isA) sA += e; else sB += e;
            S[uint(ix[1]) * SUB + uint(ix[0])] = half(e);
        }
        sA += simd_shuffle_xor(sA, 1); sA += simd_shuffle_xor(sA, 8);
        sB += simd_shuffle_xor(sB, 1); sB += simd_shuffle_xor(sB, 8);
        if (wr) { red2[sgi][rA] = sA; red2[sgi][rB] = sB; if (sgi == 0u) { alpha_tg[rA] = aA; alpha_tg[rB] = aB; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float uA = 0.0f, uB = 0.0f;
        for (int s_ = 0; s_ < NSG; ++s_) { uA += red2[s_][rA]; uB += red2[s_][rB]; }
        lA = lA * aA + uA; lB = lB * aB + uB;
        if (!first_blk) {
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (!cO.is_valid_element(i)) continue;
                auto ix = cO.get_multidimensional_index(i);
                cO[i] *= alpha_tg[uint(ix[1])];
            }
        }
        first_blk = false;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tV((device half *)ring_V + ((ulong)kh * 2056u + kb) * 128u, dextents<int32_t, 2>(128, SUB));
        pv.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Last chunk (c == p.nc - 1) also attends to the 8 current block keys at slots 2048..2055 (always visible!)
    if (c + 1u == p.nc) {
        threadgroup float bk_sc[M * 8];
        // Simple 128-thread dot for 16 Q rows x 8 block keys (tiny: 128 pairs, 1 thread per pair!)
        uint row = t >> 3, bk = t & 7u;
        const device half *qp = Q + ((ulong)kh * 32u + r0 + row) * 128u;
        const device half *kp = ring_K + ((ulong)kh * 2056u + 2048u + bk) * 128u;
        float dot = 0.0f;
        for (uint d = 0u; d < 128u; d++) dot += float(qp[d]) * float(kp[d]);
        bk_sc[row * 8u + bk] = dot * SCALE;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Merge 8 block keys into (mA, mB, lA, lB, cO) via threadgroup O_tmp [16, 128]!
        threadgroup float otmp[M * 128];
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (!cO.is_valid_element(i)) continue;
            auto ix = cO.get_multidimensional_index(i);
            otmp[uint(ix[1]) * 128u + uint(ix[0])] = cO[i];
        }
        if (wr && sgi == 0u) { red[0][rA] = mA; red[0][rB] = mB; red2[0][rA] = lA; red2[0][rB] = lB; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each thread handles 1 dimension d = t across all 16 rows!
        for (uint r = 0u; r < M; r++) {
            float mx = red[0][r];
            for (uint j = 0u; j < 8u; j++) mx = max(mx, bk_sc[r * 8u + j]);
            float a = (red[0][r] == -INFINITY) ? 0.0f : exp(red[0][r] - mx);
            float ov = first_blk ? 0.0f : (otmp[r * 128u + t] * a);
            float lv = first_blk ? 0.0f : (red2[0][r] * a);
            for (uint j = 0u; j < 8u; j++) {
                float e = exp(bk_sc[r * 8u + j] - mx);
                lv += e;
                ov += e * float(ring_V[((ulong)kh * 2056u + 2048u + j) * 128u + t]);
            }
            if (p.nc == 1u) {
                uint h = kh * 4u + ((r0 + r) >> 3), tok = (r0 + r) & 7u;
                direct_out[(h * 128u + t) * 8u + tok] = half(lv > 0.0f ? (ov / lv) : 0.0f);
            } else {
                OP[(slot_base + r) * 128u + t] = ov;
                if (t == 0u) { MP[slot_base + r] = mx; LP[slot_base + r] = lv; }
            }
        }
        return;
    }

    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto ix = cO.get_multidimensional_index(i);
        OP[(slot_base + uint(ix[1])) * 128u + uint(ix[0])] = cO[i];
    }
    if (wr && sgi == 0u) { MP[slot_base + rA] = mA; MP[slot_base + rB] = mB; LP[slot_base + rA] = lA; LP[slot_base + rB] = lB; }
}

// 7. Merge nc chunks of draft_attn_ring -> out_f16 [2048, 8] (16 Q heads * 128 = 2048)
//    Grid: (16_qheads, 8_tok, 1) x 128 threads
kernel void draft_attn_merge(device const float *OP [[buffer(0)]],
                             device const float *MP [[buffer(1)]],
                             device const float *LP [[buffer(2)]],
                             device half *out [[buffer(3)]],
                             constant uint &nc [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint d [[thread_index_in_threadgroup]]) {
    uint h = tg.x, t = tg.y;
    uint kh = h >> 2, g = h & 3u, row = g * 8u + t;
    float mx = -INFINITY;
    for (uint c = 0u; c < nc; c++) mx = max(mx, MP[(kh * nc + c) * 32u + row]);
    float num = 0.0f, den = 0.0f;
    for (uint c = 0u; c < nc; c++) {
        uint s = (kh * nc + c) * 32u + row;
        float mc = MP[s];
        if (mc == -INFINITY) continue;
        float w = exp(mc - mx);
        num += w * OP[(ulong)s * 128u + d];
        den += w * LP[s];
    }
    out[(h * 128u + d) * 8u + t] = half(den > 0.0f ? (num / den) : 0.0f);
}

// 8. Drafter SwiGLU (tanh SiLU) -> half4 [F*2] (vectorized float4 -> half4!)
kernel void draft_swiglu_f16(device const float4 *g [[buffer(0)]],
                             device const float4 *u [[buffer(1)]],
                             device half4 *out [[buffer(2)]],
                             constant uint &n4 [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= n4) return;
    float4 gv = g[gid];
    float4 sg = 0.5f * gv * (1.0f + tanh(0.5f * gv));
    out[gid] = half4(sg * u[gid]);
}

// 9. Final RMSNorm -> x_norm [5120, 8] f16, hx_out [5120, 8] f16 (rows 1..7 / head_nw), r_out [8] f32
kernel void draft_final_rms_hx(device const float *x [[buffer(0)]],
                               device const float *final_ln [[buffer(1)]],
                               device const float *head_nw [[buffer(2)]],
                               device half *x_norm [[buffer(3)]],
                               device half *hx_out [[buffer(4)]],
                               device float *r_out [[buffer(5)]],
                               uint t [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    float ss = 0.0f;
    for (uint c = tid; c < 5120u; c += 256u) {
        float v = x[c * 8u + t];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? red[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) red[0] = rsqrt(tot / 5120.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = red[0];
    float hss = 0.0f;
    for (uint c = tid; c < 5120u; c += 256u) {
        float xn = x[c * 8u + t] * sc * final_ln[c];
        x_norm[c * 8u + t] = half(xn);
        if (t > 0u) {
            half vh = half(xn / head_nw[c]);
            hx_out[c * 8u + (t - 1u)] = vh;
            float vf = float(vh);
            hss += vf * vf;
        } else {
            hx_out[c * 8u + 7u] = half(0.0f);
        }
    }
    if (t > 0u) {
        hss = simd_sum(hss);
        if ((tid & 31u) == 0u) red[tid >> 5] = hss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float htot = (tid < 8u) ? red[tid] : 0.0f;
        htot = simd_sum(htot);
        if (tid == 0u) r_out[t - 1u] = sqrt(htot / 5120.0f + 1e-6f);
    }
}

// 10. Selector hidden projection: hp_out [7, 256] f16 = x_norm[:, 1..7]^T @ sel_hp^T ([256, 5120] f16)
//     Grid: (256, 1, 1) x 128 threads (1 TG per output dim r in 0..255!)
kernel void draft_sel_hp(device const half *sel_hp [[buffer(0)]],
                         device const half *x_norm [[buffer(1)]],
                         device half *hp_out [[buffer(2)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[4][7];
    float acc[7] = {0, 0, 0, 0, 0, 0, 0};
    const device half *wr = sel_hp + (ulong)r * 5120u;
    for (uint c = tid; c < 5120u; c += 128u) {
        float w = float(wr[c]);
        const device half *xp = x_norm + (ulong)c * 8u;
        for (uint j = 0u; j < 7u; j++) acc[j] += w * float(xp[j + 1u]);
    }
    for (uint j = 0u; j < 7u; j++) {
        float s = simd_sum(acc[j]);
        if ((tid & 31u) == 0u) red[tid >> 5][j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 7u) {
        float tot = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        hp_out[tid * 256u + r] = half(tot);
    }
}

// 11. High-occupancy vectorized INT8 GEMM for drafter akp/mkp (O=1280, K=5120, T=8, R_LR=0):
//     2 output rows per SG (8 rows/TG -> 160 TGs vs 40 TGs for i8_mmT_lr), uint4 coalesced loads, FP32 accum (-0.27 ms/draft!)
kernel void draft_i8_vec16_2r(device const int8_t *w8 [[buffer(0)]],
                              device const half *scale [[buffer(1)]],
                              device const half *x [[buffer(2)]],
                              device float *y [[buffer(3)]],
                              constant uint &O [[buffer(4)]],
                              constant uint &K [[buffer(5)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint o0 = tg * 8u + sgi * 2u;
    if (o0 >= O) return;
    const device uint4 *wr0 = (const device uint4 *)(w8 + (ulong)o0 * K);
    const device uint4 *wr1 = (const device uint4 *)(w8 + (ulong)(o0 + 1u) * K);
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    float4 b0 = float4(0.0f), b1 = float4(0.0f);
    const uint n16 = K >> 4;
    for (uint k16 = lane; k16 < n16; k16 += 32u) {
        uint4 p0 = wr0[k16], p1 = wr1[k16];
        const device half4 *xp = (const device half4 *)(x + (ulong)(k16 * 16u) * 8u);
        uint w0a[4] = { p0.x, p0.y, p0.z, p0.w };
        uint w1a[4] = { p1.x, p1.y, p1.z, p1.w };
        for (uint j = 0u; j < 4u; j++) {
            float4 u = float4(as_type<char4>(w0a[j]));
            float4 v = float4(as_type<char4>(w1a[j]));
            const device half4 *x4 = xp + j * 8u;
            float4 x00 = float4(x4[0]), x01 = float4(x4[1]);
            a0 = fma(u.x, x00, a0); a1 = fma(u.x, x01, a1); b0 = fma(v.x, x00, b0); b1 = fma(v.x, x01, b1);
            float4 x10 = float4(x4[2]), x11 = float4(x4[3]);
            a0 = fma(u.y, x10, a0); a1 = fma(u.y, x11, a1); b0 = fma(v.y, x10, b0); b1 = fma(v.y, x11, b1);
            float4 x20 = float4(x4[4]), x21 = float4(x4[5]);
            a0 = fma(u.z, x20, a0); a1 = fma(u.z, x21, a1); b0 = fma(v.z, x20, b0); b1 = fma(v.z, x21, b1);
            float4 x30 = float4(x4[6]), x31 = float4(x4[7]);
            a0 = fma(u.w, x30, a0); a1 = fma(u.w, x31, a1); b0 = fma(v.w, x30, b0); b1 = fma(v.w, x31, b1);
        }
    }
    a0.x = simd_sum(a0.x); a0.y = simd_sum(a0.y); a0.z = simd_sum(a0.z); a0.w = simd_sum(a0.w);
    a1.x = simd_sum(a1.x); a1.y = simd_sum(a1.y); a1.z = simd_sum(a1.z); a1.w = simd_sum(a1.w);
    b0.x = simd_sum(b0.x); b0.y = simd_sum(b0.y); b0.z = simd_sum(b0.z); b0.w = simd_sum(b0.w);
    b1.x = simd_sum(b1.x); b1.y = simd_sum(b1.y); b1.z = simd_sum(b1.z); b1.w = simd_sum(b1.w);
    if (lane == 0u) {
        float s0 = float(scale[o0]), s1 = float(scale[o0 + 1u]);
        device float4 *yo0 = (device float4 *)(y + (ulong)o0 * 8u);
        device float4 *yo1 = (device float4 *)(y + (ulong)(o0 + 1u) * 8u);
        yo0[0] = a0 * s0; yo0[1] = a1 * s0;
        yo1[0] = b0 * s1; yo1[1] = b1 * s1;
    }
}

#endif // T_VAL == 8

#if T_VAL == 16 || T_VAL == 32
// ---- Continuous Batching B=2 (T=16) & B=4 (T=32) Metal 4 wrapper kernels ----
// Runs weight-bound projections ONCE at T=16/T=32, while keeping per-slot GDN & KV8 state in native T=8 layout!

kernel void gdn_conv_qkv_dec_b2(device const float *qkvT [[buffer(0)]],
                                device const float *CS [[buffer(1)]],
                                device const float *cw [[buffer(2)]],
                                device float *qh8 [[buffer(3)]],
                                device float *kh8 [[buffer(4)]],
                                device float *vh8 [[buffer(5)]],
                                device float *qkh8 [[buffer(6)]],
                                device float *pend_qkv8 [[buffer(7)]],
                                constant TreeGDNPrm &tp [[buffer(8)]],
                                constant uint &t_off [[buffer(9)]],
                                uint h [[threadgroup_position_in_grid]],
                                uint d [[thread_index_in_threadgroup]],
                                uint sl [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4];
    uint c = h * 128u + d;
    float w0 = cw[0 * 5120 + c], w1 = cw[1 * 5120 + c], w2 = cw[2 * 5120 + c], w3 = cw[3 * 5120 + c];
    float r[11];
    r[0] = CS[0 * 5120 + c]; r[1] = CS[1 * 5120 + c]; r[2] = CS[2 * 5120 + c];
    for (uint t = 0; t < 8u; t++) {
        float vq = qkvT[c * T + t_off + t];
        r[3u + t] = vq;
        pend_qkv8[c * 8u + t] = vq;
    }
    if (h >= 16u) {
        uint v_idx = h - 16u;
        for (uint t = 0; t < 8u; t++) {
            uint b = t * 4u;
            float v = silu_f(r[tp.tap[b]] * w0 + r[tp.tap[b + 1]] * w1 + r[tp.tap[b + 2]] * w2 + r[tp.tap[b + 3]] * w3);
            vh8[(v_idx * 8u + t) * 128u + d] = v;
        }
        return;
    }
    for (uint t = 0; t < 8u; t++) {
        uint b = t * 4u;
        float v = silu_f(r[tp.tap[b]] * w0 + r[tp.tap[b + 1]] * w1 + r[tp.tap[b + 2]] * w2 + r[tp.tap[b + 3]] * w3);
        float s = simd_sum(v * v);
        if (sl == 0u) part[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(part[0] + part[1] + part[2] + part[3] + 1e-6f);
        if (h < 8u) {
            float qv = v * inv * 0.08838834764831845f;
            qh8[(h * 8u + t) * 128u + d] = qv;
            qkh8[(h * 16u + 8u + t) * 128u + d] = qv;
        } else {
            float kv = v * inv;
            uint kh_i = h - 8u;
            kh8[(kh_i * 8u + t) * 128u + d] = kv;
            qkh8[(kh_i * 16u + t) * 128u + d] = kv;
        }
    }
}

kernel void gdn_split_gates_b2(device const float *betaT [[buffer(0)]],
                               device const float *decT [[buffer(1)]],
                               device float *beta8 [[buffer(2)]],
                               device float *dec8 [[buffer(3)]],
                               constant uint &t_off [[buffer(4)]],
                               uint2 p [[thread_position_in_grid]]) {
    uint h = p.x, t = p.y;
    if (h >= 24u || t >= 8u) return;
    beta8[h * 8u + t] = betaT[h * T + t_off + t];
    dec8[h * 8u + t]  = decT[h * T + t_off + t];
}

kernel void gdn_pack_o_b2(device const float *o8 [[buffer(0)]],
                          device float *oT [[buffer(1)]],
                          constant uint &t_off [[buffer(2)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint d [[thread_index_in_threadgroup]]) {
    uint h = tg.x, t = tg.y;
    if (h >= 24u || t >= 8u || d >= 128u) return;
    oT[(h * T + t_off + t) * 128u + d] = o8[(h * 8u + t) * 128u + d];
}

struct AttnPrepB2Prm {
    uint p0, Lmax, t_off;
    float eps;
};

kernel void attn_prepT_i8_b2(device const float *qgT [[buffer(0)]],
                             device const float *kpT [[buffer(1)]],
                             device const float *vpT [[buffer(2)]],
                             device const float *qn [[buffer(3)]],
                             device const float *kn [[buffer(4)]],
                             device const float *csT [[buffer(5)]],
                             device int8_t *Q8 [[buffer(6)]],
                             device float *QS [[buffer(7)]],
                             device int8_t *K8 [[buffer(8)]],
                             device half *KS [[buffer(9)]],
                             device int8_t *V8 [[buffer(10)]],
                             device half *VS [[buffer(11)]],
                             constant AttnPrepB2Prm &prm [[buffer(12)]],
                             device uchar *Vf [[buffer(13)]],
                             uint2 g [[threadgroup_position_in_grid]],
                             uint d [[thread_index_in_threadgroup]],
                             uint sl [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8], buf[256], mx[8];
    uint h = g.x, t = g.y;
    uint tT = prm.t_off + t;
    uint p0 = prm.p0, Lmax = prm.Lmax;
    if (h >= 14u) {
        uint vh = h - 14u;
        float v = vpT[(vh * 256u + d) * T + tT];
        float am = simd_max(fabs(v));
        if (sl == 0u) mx[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m = 0.0f;
        for (uint i = 0u; i < 8u; i++) m = max(m, mx[i]);
        half sc = half(max(m / 127.0f, 1e-6f));
        int8_t code = int8_t(clamp(rint(v / float(sc)), -127.0f, 127.0f));
        V8[(vh * Lmax + p0 + t) * 256u + d] = code;
        Vf[f8idx(vh, d, Lmax, p0 + t)] = f2e4m3(float(half(v)));
        if (d == 0u) VS[vh * Lmax + p0 + t] = sc;
        return;
    }
    float v = (h < 12u) ? qgT[(h * 512u + d) * T + tT] : kpT[((h - 12u) * 256u + d) * T + tT];
    float s = simd_sum(v * v);
    if (sl == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0u; i < 8u; i++) tot += part[i];
    v = v * rsqrt(tot / 256.0f + prm.eps) * (h < 12u ? qn[d] : kn[d]);
    buf[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 64u) {
        float c = csT[(tT * 64u + d) * 2u], sn = csT[(tT * 64u + d) * 2u + 1u];
        float rot = (d < 32u) ? -buf[d + 32u] : buf[d - 32u];
        v = buf[d] * c + rot * sn;
    }
    float am = simd_max(fabs(v));
    if (sl == 0u) mx[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = 0.0f;
    for (uint i = 0u; i < 8u; i++) m = max(m, mx[i]);
    if (h < 12u) {
        float sq = m > 0.0f ? m / 127.0f : 1.0f;
        Q8[(h * 8u + t) * 256u + d] = int8_t(clamp(rint(v / sq), -127.0f, 127.0f));
        if (d == 0u) QS[h * 8u + t] = sq * 0.0625f;
    } else {
        uint kh = h - 12u;
        half sc = half(max(m / 127.0f, 1e-6f));
        int8_t code = int8_t(clamp(rint(v / float(sc)), -127.0f, 127.0f));
        K8[(kh * 256u + d) * Lmax + (p0 + t)] = code;
        if (d == 0u) KS[kh * Lmax + (p0 + t)] = sc;
    }
}

kernel void attn_combine_gateT_b2(device const float *OP8 [[buffer(0)]],
                                  device const float *MP8 [[buffer(1)]],
                                  device const float *LP8 [[buffer(2)]],
                                  device const float *qgT [[buffer(3)]],
                                  device float *onT [[buffer(4)]],
                                  constant AttnPrm &p [[buffer(5)]],
                                  constant uint &t_off [[buffer(6)]],
                                  uint3 gid [[thread_position_in_grid]]) {
    constexpr uint QROWS = 48u, QSP = 3u;
    uint d = gid.x, j = gid.y, gh = gid.z;
    if (d >= 256u || j >= QROWS || gh >= 2u) return;
    uint qi = j >> 4, r = j & 15u;
    uint h = gh * 6u + (j >> 3), t = j & 7u;
    float Mx = -INFINITY;
    for (uint c = 0u; c < p.nc; c++) Mx = max(Mx, MP8[((gh * p.nc + c) * QSP + qi) * 16u + r]);
    float num = 0.0f, den = 0.0f;
    for (uint c = 0u; c < p.nc; c++) {
        uint s = (gh * p.nc + c) * QSP + qi;
        float mc = MP8[s * 16u + r];
        if (mc == -INFINITY) continue;
        float w = exp(mc - Mx);
        num += w * OP8[(s * 16u + r) * 256u + d];
        den += w * LP8[s * 16u + r];
    }
    float gv = qgT[(h * 512u + 256u + d) * T + t_off + t];
    onT[(h * 256u + d) * T + t_off + t] = (num / den) / (1.0f + exp(-gv));
}

// ---- Batched DFlash2 Drafter Kernels (B=2 at T_VAL=16, B=3..4 at T_VAL=32) ----
// Each slot b in [0..B-1] occupies columns [b*8 .. b*8+7] in [C, T_VAL].
kernel void draft_rms_mask_b(device const float *x [[buffer(0)]],
                             device const float *ln [[buffer(1)]],
                             device half *out [[buffer(2)]],
                             constant float &mask_scale [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    uint t = tg.x, b = tg.y, col = b * 8u + t;
    float ss = 0.0f;
    for (uint c = tid; c < 5120u; c += 256u) {
        float v = x[c * T + col];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? red[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) red[0] = rsqrt(tot / 5120.0f + 1e-6f) * (t > 0u ? mask_scale : 1.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = red[0];
    for (uint c = tid; c < 5120u; c += 256u) {
        out[c * T + col] = half(x[c * T + col] * sc * ln[c]);
    }
}

kernel void draft_gconv0_b(device const half *n [[buffer(0)]],
                           device const float *dyn [[buffer(1)]],
                           device const float *base [[buffer(2)]],
                           device half *out [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint c = tg.x * 256u + tid, b = tg.y, t0 = b * 8u, g = c >> 4;
    if (c >= 5120u) return;
    float b0 = base[c], b1 = base[5120u + c];
    float4 n0 = float4(*(device const half4 *)(n + c * T + t0));
    float4 n1 = float4(*(device const half4 *)(n + c * T + t0 + 4u));
    float4 d00 = *(device const float4 *)(dyn + g * T + t0) + b0;
    float4 d01 = *(device const float4 *)(dyn + g * T + t0 + 4u) + b0;
    float4 d10 = *(device const float4 *)(dyn + (320u + g) * T + t0) + b1;
    float4 d11 = *(device const float4 *)(dyn + (320u + g) * T + t0 + 4u) + b1;
    float4 p0 = float4(0.0f, n0.x, n0.y, n0.z);
    float4 p1 = float4(n0.w, n1.x, n1.y, n1.z);
    *(device half4 *)(out + c * T + t0)      = half4(d00 * n0 + d10 * p0);
    *(device half4 *)(out + c * T + t0 + 4u) = half4(d01 * n1 + d11 * p1);
}

kernel void draft_gconv1_add_b(device float *x [[buffer(0)]],
                               device const half *y [[buffer(1)]],
                               device const float *dyn [[buffer(2)]],
                               device const float *base [[buffer(3)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint c = tg.x * 256u + tid, b = tg.y, t0 = b * 8u, g = c >> 4;
    if (c >= 5120u) return;
    float b0 = base[10240u + c], b1 = base[15360u + c];
    float4 x0 = *(device const float4 *)(x + c * T + t0);
    float4 x1 = *(device const float4 *)(x + c * T + t0 + 4u);
    float4 y0 = float4(*(device const half4 *)(y + c * T + t0)) * 256.0f;
    float4 y1 = float4(*(device const half4 *)(y + c * T + t0 + 4u)) * 256.0f;
    float4 d00 = *(device const float4 *)(dyn + (640u + g) * T + t0) + b0;
    float4 d01 = *(device const float4 *)(dyn + (640u + g) * T + t0 + 4u) + b0;
    float4 d10 = *(device const float4 *)(dyn + (960u + g) * T + t0) + b1;
    float4 d11 = *(device const float4 *)(dyn + (960u + g) * T + t0 + 4u) + b1;
    float4 p0 = float4(0.0f, y0.x, y0.y, y0.z);
    float4 p1 = float4(y0.w, y1.x, y1.y, y1.z);
    *(device float4 *)(x + c * T + t0)      = x0 + d00 * y0 + d10 * p0;
    *(device float4 *)(x + c * T + t0 + 4u) = x1 + d01 * y1 + d11 * p1;
}

kernel void draft_gconv1_ss_b(device float *x [[buffer(0)]],
                              device const half *y [[buffer(1)]],
                              device const float *dyn [[buffer(2)]],
                              device const float *base [[buffer(3)]],
                              device float *part_ss [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8][8];
    uint c = tg.x * 256u + tid, b = tg.y, t0 = b * 8u, g = c >> 4;
    float b0 = base[10240u + c], b1 = base[15360u + c];
    float4 x0 = *(device const float4 *)(x + c * T + t0);
    float4 x1 = *(device const float4 *)(x + c * T + t0 + 4u);
    float4 y0 = float4(*(device const half4 *)(y + c * T + t0)) * 256.0f;
    float4 y1 = float4(*(device const half4 *)(y + c * T + t0 + 4u)) * 256.0f;
    float4 d00 = *(device const float4 *)(dyn + (640u + g) * T + t0) + b0;
    float4 d01 = *(device const float4 *)(dyn + (640u + g) * T + t0 + 4u) + b0;
    float4 d10 = *(device const float4 *)(dyn + (960u + g) * T + t0) + b1;
    float4 d11 = *(device const float4 *)(dyn + (960u + g) * T + t0 + 4u) + b1;
    float4 p0 = float4(0.0f, y0.x, y0.y, y0.z);
    float4 p1 = float4(y0.w, y1.x, y1.y, y1.z);
    x0 += d00 * y0 + d10 * p0;
    x1 += d01 * y1 + d11 * p1;
    *(device float4 *)(x + c * T + t0) = x0;
    *(device float4 *)(x + c * T + t0 + 4u) = x1;
    float4 s0 = x0 * x0, s1 = x1 * x1;
    uint sg = tid >> 5, sl = tid & 31u;
    float a0 = simd_sum(s0.x), a1 = simd_sum(s0.y), a2 = simd_sum(s0.z), a3 = simd_sum(s0.w);
    float a4 = simd_sum(s1.x), a5 = simd_sum(s1.y), a6 = simd_sum(s1.z), a7 = simd_sum(s1.w);
    if (sl == 0u) {
        red[sg][0]=a0; red[sg][1]=a1; red[sg][2]=a2; red[sg][3]=a3;
        red[sg][4]=a4; red[sg][5]=a5; red[sg][6]=a6; red[sg][7]=a7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) {
        float tot = red[0][tid]+red[1][tid]+red[2][tid]+red[3][tid]+red[4][tid]+red[5][tid]+red[6][tid]+red[7][tid];
        part_ss[tg.x * T + t0 + tid] = tot;
    }
}

kernel void draft_rms_apply_b(device const float *x [[buffer(0)]],
                              device const float *ln [[buffer(1)]],
                              device const float *part_ss [[buffer(2)]],
                              device half *out [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sc[8];
    uint b = tg.y, t0 = b * 8u;
    if (tid < 8u) {
        float tot = 0.0f;
        for (uint k = 0; k < 20u; k++) tot += part_ss[k * T + t0 + tid];
        sc[tid] = rsqrt(tot / 5120.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c = tg.x * 256u + tid;
    float w = ln[c];
    float4 sc0 = float4(sc[0], sc[1], sc[2], sc[3]) * w;
    float4 sc1 = float4(sc[4], sc[5], sc[6], sc[7]) * w;
    *(device half4 *)(out + c * T + t0)      = half4(*(device const float4 *)(x + c * T + t0) * sc0);
    *(device half4 *)(out + c * T + t0 + 4u) = half4(*(device const float4 *)(x + c * T + t0 + 4u) * sc1);
}

kernel void draft_qkv_rope_b(device const float *q_in [[buffer(0)]],
                             device const float *k_in [[buffer(1)]],
                             device const float *v_in [[buffer(2)]],
                             device const float *qn [[buffer(3)]],
                             device const float *kn [[buffer(4)]],
                             device const float *qcs [[buffer(5)]],
                             device half *Q_out [[buffer(6)]],
                             device half *ring_K [[buffer(7)]],
                             device half *ring_V [[buffer(8)]],
                             constant uint &t_off [[buffer(9)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint d [[thread_index_in_threadgroup]]) {
    uint hid = tg.x, t = tg.y, col = t_off + t;
    if (hid >= 20u) {
        uint kh = hid - 20u;
        float v = v_in[(kh * 128u + d) * T + col];
        ring_V[((ulong)kh * 2056u + 2048u + t) * 128u + d] = half(v);
        return;
    }
    threadgroup float tmp[128];
    threadgroup float red[4];
    bool is_q = (hid < 16u);
    float val = is_q ? q_in[(hid * 128u + d) * T + col] : k_in[((hid - 16u) * 128u + d) * T + col];
    float ss = simd_sum(val * val);
    if ((d & 31u) == 0u) red[d >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (d < 4u) ? red[d] : 0.0f;
    tot = simd_sum(tot);
    if (d == 0u) red[0] = rsqrt(tot / 128.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float nv = val * red[0] * (is_q ? qn[d] : kn[d]);
    tmp[d] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint hd = d & 63u;
    float co = qcs[(t * 64u + hd) * 2u], si = qcs[(t * 64u + hd) * 2u + 1u];
    float rot = (d < 64u) ? (nv * co - tmp[d + 64u] * si) : (nv * co + tmp[d - 64u] * si);
    if (is_q) {
        uint kh = hid >> 2, g = hid & 3u;
        Q_out[((ulong)kh * 32u + g * 8u + t) * 128u + d] = half(rot);
    } else {
        uint kh = hid - 16u;
        ring_K[((ulong)kh * 2056u + 2048u + t) * 128u + d] = half(rot);
    }
}

struct DraftAttnPrm { uint max_slot; uint ck; uint nc; uint t_off; };

kernel void draft_attn_ring_b(device const half *Q [[buffer(0)]],
                              device const half *ring_K [[buffer(1)]],
                              device const half *ring_V [[buffer(2)]],
                              device const uint8_t *vis [[buffer(3)]],
                              device float *OP [[buffer(4)]],
                              device float *MP [[buffer(5)]],
                              device float *LP [[buffer(6)]],
                              constant DraftAttnPrm &p [[buffer(7)]],
                              device half *direct_out [[buffer(8)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]]) {
    constexpr int NSG = 4, SUB = 128, M = 16;
    constexpr float SCALE = 0.08838834764831845f;
    threadgroup half S[M * SUB];
    threadgroup float red[NSG][M], red2[NSG][M], alpha_tg[M];

    uint c = tg.x, qi = tg.y, kh = tg.z, r0 = qi * M, lane = t & 31u, sgi = t >> 5;
    uint k0 = c * p.ck, k1 = min(k0 + p.ck, p.max_slot);
    uint slot_base = (kh * p.nc + c) * 32u + r0;
    uint rA = ((lane >> 1) & 3u) | ((lane >> 2) & 4u), rB = rA + 8u;
    bool wr = (lane & 9u) == 0u;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half *)Q + ((ulong)kh * 32u + r0) * 128u, dextents<int32_t, 2>(128, M));
    constexpr auto dqk = matmul2d_descriptor(M, SUB, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dqk, execution_simdgroups<NSG>> qk;
    constexpr auto dpv = matmul2d_descriptor(M, 128, SUB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dpv, execution_simdgroups<NSG>> pv;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(S, dextents<int32_t, 2>(SUB, M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV0((device half *)ring_V + (ulong)kh * 2056u * 128u, dextents<int32_t, 2>(128, SUB));
    auto cO = pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;
    bool first_blk = true;

    for (uint kb = k0; kb < k1; kb += SUB) {
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK((device half *)ring_K + ((ulong)kh * 2056u + kb) * 128u, dextents<int32_t, 2>(128, SUB));
        auto cS = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        qk.run(tQ, tK, cS);
        float sc[16];
        float xA = -INFINITY, xB = -INFINITY;
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            sc[i] = -INFINITY;
            if (!cS.is_valid_element(i)) continue;
            auto ix = cS.get_multidimensional_index(i);
            uint key = kb + uint(ix[0]), tok = (r0 + uint(ix[1])) & 7u;
            bool ok = (key < p.max_slot) && (vis[tok * 2048u + key] != 0u);
            float s = ok ? (cS[i] * SCALE) : -INFINITY;
            sc[i] = s;
            if (uint(ix[1]) < 8u) xA = max(xA, s); else xB = max(xB, s);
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
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (!cS.is_valid_element(i)) continue;
            auto ix = cS.get_multidimensional_index(i);
            bool isA = uint(ix[1]) < 8u;
            float sv = sc[i], mn = isA ? mA : mB;
            float e = (sv == -INFINITY) ? 0.0f : exp(sv - mn);
            if (isA) sA += e; else sB += e;
            S[uint(ix[1]) * SUB + uint(ix[0])] = half(e);
        }
        sA += simd_shuffle_xor(sA, 1); sA += simd_shuffle_xor(sA, 8);
        sB += simd_shuffle_xor(sB, 1); sB += simd_shuffle_xor(sB, 8);
        if (wr) { red2[sgi][rA] = sA; red2[sgi][rB] = sB; if (sgi == 0u) { alpha_tg[rA] = aA; alpha_tg[rB] = aB; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float uA = 0.0f, uB = 0.0f;
        for (int s_ = 0; s_ < NSG; ++s_) { uA += red2[s_][rA]; uB += red2[s_][rB]; }
        lA = lA * aA + uA; lB = lB * aB + uB;
        if (!first_blk) {
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (!cO.is_valid_element(i)) continue;
                auto ix = cO.get_multidimensional_index(i);
                cO[i] *= alpha_tg[uint(ix[1])];
            }
        }
        first_blk = false;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tV((device half *)ring_V + ((ulong)kh * 2056u + kb) * 128u, dextents<int32_t, 2>(128, SUB));
        pv.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c + 1u == p.nc) {
        threadgroup float bk_sc[M * 8];
        uint row = t >> 3, bk = t & 7u;
        const device half *qp = Q + ((ulong)kh * 32u + r0 + row) * 128u;
        const device half *kp = ring_K + ((ulong)kh * 2056u + 2048u + bk) * 128u;
        float dot = 0.0f;
        for (uint d = 0u; d < 128u; d++) dot += float(qp[d]) * float(kp[d]);
        bk_sc[row * 8u + bk] = dot * SCALE;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float otmp[M * 128];
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (!cO.is_valid_element(i)) continue;
            auto ix = cO.get_multidimensional_index(i);
            otmp[uint(ix[1]) * 128u + uint(ix[0])] = cO[i];
        }
        if (wr && sgi == 0u) { red[0][rA] = mA; red[0][rB] = mB; red2[0][rA] = lA; red2[0][rB] = lB; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < M; r++) {
            float mx = red[0][r];
            for (uint j = 0u; j < 8u; j++) mx = max(mx, bk_sc[r * 8u + j]);
            float a = (red[0][r] == -INFINITY) ? 0.0f : exp(red[0][r] - mx);
            float ov = first_blk ? 0.0f : (otmp[r * 128u + t] * a);
            float lv = first_blk ? 0.0f : (red2[0][r] * a);
            for (uint j = 0u; j < 8u; j++) {
                float e = exp(bk_sc[r * 8u + j] - mx);
                lv += e;
                ov += e * float(ring_V[((ulong)kh * 2056u + 2048u + j) * 128u + t]);
            }
            if (p.nc == 1u) {
                uint h = kh * 4u + ((r0 + r) >> 3), tok = (r0 + r) & 7u;
                direct_out[(h * 128u + t) * T + p.t_off + tok] = half(lv > 0.0f ? (ov / lv) : 0.0f);
            } else {
                OP[(slot_base + r) * 128u + t] = ov;
                if (t == 0u) { MP[slot_base + r] = mx; LP[slot_base + r] = lv; }
            }
        }
        return;
    }
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (!cO.is_valid_element(i)) continue;
        auto ix = cO.get_multidimensional_index(i);
        OP[(slot_base + uint(ix[1])) * 128u + uint(ix[0])] = cO[i];
    }
    if (wr && sgi == 0u) { MP[slot_base + rA] = mA; MP[slot_base + rB] = mB; LP[slot_base + rA] = lA; LP[slot_base + rB] = lB; }
}

kernel void draft_attn_merge_b(device const float *OP [[buffer(0)]],
                               device const float *MP [[buffer(1)]],
                               device const float *LP [[buffer(2)]],
                               device half *out [[buffer(3)]],
                               constant uint &nc [[buffer(4)]],
                               constant uint &t_off [[buffer(5)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint d [[thread_index_in_threadgroup]]) {
    uint h = tg.x, t = tg.y;
    uint kh = h >> 2, g = h & 3u, row = g * 8u + t;
    float mx = -INFINITY;
    for (uint c = 0u; c < nc; c++) mx = max(mx, MP[(kh * nc + c) * 32u + row]);
    float num = 0.0f, den = 0.0f;
    for (uint c = 0u; c < nc; c++) {
        uint s = (kh * nc + c) * 32u + row;
        float mc = MP[s];
        if (mc == -INFINITY) continue;
        float w = exp(mc - mx);
        num += w * OP[(ulong)s * 128u + d];
        den += w * LP[s];
    }
    out[(h * 128u + d) * T + t_off + t] = half(den > 0.0f ? (num / den) : 0.0f);
}

kernel void draft_swiglu_f16(device const float4 *g [[buffer(0)]],
                             device const float4 *u [[buffer(1)]],
                             device half4 *out [[buffer(2)]],
                             constant uint &n4 [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= n4) return;
    float4 gv = g[gid];
    float4 sg = 0.5f * gv * (1.0f + tanh(0.5f * gv));
    out[gid] = half4(sg * u[gid]);
}

// Writes x_norm [5120, T], per-slot hx_out [B][5120][8] (rows 1..7 at 0..6), and r_out [B][8]
kernel void draft_final_rms_hx_b(device const float *x [[buffer(0)]],
                                 device const float *final_ln [[buffer(1)]],
                                 device const float *head_nw [[buffer(2)]],
                                 device half *x_norm [[buffer(3)]],
                                 device half *hx_out [[buffer(4)]],
                                 device float *r_out [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    uint t = tg.x, b = tg.y, col = b * 8u + t;
    float ss = 0.0f;
    for (uint c = tid; c < 5120u; c += 256u) {
        float v = x[c * T + col];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? red[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) red[0] = rsqrt(tot / 5120.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = red[0];
    float hss = 0.0f;
    ulong hx_base = (ulong)b * (5120ul * 8ul);
    for (uint c = tid; c < 5120u; c += 256u) {
        float xn = x[c * T + col] * sc * final_ln[c];
        x_norm[c * T + col] = half(xn);
        if (t > 0u) {
            half vh = half(xn / head_nw[c]);
            hx_out[hx_base + (ulong)c * 8ul + (t - 1u)] = vh;
            float vf = float(vh);
            hss += vf * vf;
        } else {
            hx_out[hx_base + (ulong)c * 8ul + 7u] = half(0.0f);
        }
    }
    if (t > 0u) {
        hss = simd_sum(hss);
        if ((tid & 31u) == 0u) red[tid >> 5] = hss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float htot = (tid < 8u) ? red[tid] : 0.0f;
        htot = simd_sum(htot);
        if (tid == 0u) r_out[b * 8u + (t - 1u)] = sqrt(htot / 5120.0f + 1e-6f);
    }
}

kernel void draft_sel_hp_b(device const half *sel_hp [[buffer(0)]],
                           device const half *x_norm [[buffer(1)]],
                           device half *hp_out [[buffer(2)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[4][7];
    uint r = tg.x, b = tg.y, t0 = b * 8u;
    float acc[7] = {0, 0, 0, 0, 0, 0, 0};
    const device half *wr = sel_hp + (ulong)r * 5120u;
    for (uint c = tid; c < 5120u; c += 128u) {
        float w = float(wr[c]);
        const device half *xp = x_norm + (ulong)c * T + t0;
        for (uint j = 0u; j < 7u; j++) acc[j] += w * float(xp[j + 1u]);
    }
    for (uint j = 0u; j < 7u; j++) {
        float s = simd_sum(acc[j]);
        if ((tid & 31u) == 0u) red[tid >> 5][j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 7u) {
        float tot = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        hp_out[(b * 7u + tid) * 256u + r] = half(tot);
    }
}
#endif // T_VAL == 16 || T_VAL == 32
