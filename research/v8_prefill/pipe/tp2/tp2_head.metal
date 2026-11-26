// Metal 4.1 Scalar LUT4 Vocab-Split LM Head (T=8 or T=16) + Final RMSNorm + Fused Per-TG Argmax.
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

// Final RMSNorm: x [HID, T] fp16 -> h [HID, T] fp16
kernel void head_rmsnormT(device const half *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device half *h16 [[buffer(2)]],
                          constant float &eps [[buffer(3)]],
                          uint t [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sl [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    float s = 0.0f;
    for (uint c = tid; c < HID; c += 256) {
        float v = float(x[c * T + t]);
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
        h16[idx] = half(float(x[idx]) * inv * w[c]);
    }
}

// Metal 4.1 Scalar LUT4 matmul2d: W [V, 5120] (tiled uint4 per thread per 64x64 tile) @ h [5120, T] -> logits [T, V] fp16
// Also optionally writes per-TG (max_val, argmax_id) for zero-copy greedy/top-k!
kernel void lm_head_lut4_mmT(device const uint4 *idx_tiled [[buffer(0)]],
                             device const half *lut [[buffer(1)]],
                             device const half *scale [[buffer(2)]],
                             device const half *h16 [[buffer(3)]],
                             device half *logits [[buffer(4)]],
                             device float *tg_maxv [[buffer(5)]],
                             device uint *tg_maxi [[buffer(6)]],
                             constant uint &V_off [[buffer(7)]],      // starting vocab row offset (0 or 64000)
                             constant uint &V_tot [[buffer(8)]],      // stride of logits row (e.g. 124160)
                             constant uint &write_logits [[buffer(9)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half ws[2 * 64 * 64];
    threadgroup half2 pair_lut[256];
    // Load 256-entry pair LUT once (each of 128 threads populates 2 entries)
    {
        uint b0 = tid * 2u, b1 = b0 + 1u;
        pair_lut[b0] = half2(lut[b0 & 15u], lut[b0 >> 4]);
        pair_lut[b1] = half2(lut[b1 & 15u], lut[b1 >> 4]);
    }

    const uint lr = tid & 31u;
    const uint lq = tid >> 5;
    const uint k_off = lq * 16u;
    const uint nK = HID >> 6; // 80
    const ulong tg_global = (ulong)(V_off >> 6) + (ulong)tg;
    const ulong base_tg = tg_global * nK * 128ul + tid;

    constexpr auto dm = matmul2d_descriptor(64, T_VAL, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dm, execution_simdgroups<4>> op;
    using TA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<TA, tensor<device half, dextents<int32_t, 2>, tensor_inline>, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0; ks < nK; ks++) {
        uint4 bv = idx_tiled[base_tg + (ulong)ks * 128ul];
        threadgroup half2 *dst = (threadgroup half2 *)(ws + (ks & 1u) * 4096u) + k_off * 32u + lr;
        uint w0 = bv.x, w1 = bv.y, w2 = bv.z, w3 = bv.w;
        dst[0 * 32]  = pair_lut[w0 & 255u];         dst[1 * 32]  = pair_lut[(w0 >> 8) & 255u];
        dst[2 * 32]  = pair_lut[(w0 >> 16) & 255u]; dst[3 * 32]  = pair_lut[w0 >> 24];
        dst[4 * 32]  = pair_lut[w1 & 255u];         dst[5 * 32]  = pair_lut[(w1 >> 8) & 255u];
        dst[6 * 32]  = pair_lut[(w1 >> 16) & 255u]; dst[7 * 32]  = pair_lut[w1 >> 24];
        dst[8 * 32]  = pair_lut[w2 & 255u];         dst[9 * 32]  = pair_lut[(w2 >> 8) & 255u];
        dst[10 * 32] = pair_lut[(w2 >> 16) & 255u]; dst[11 * 32] = pair_lut[w2 >> 24];
        dst[12 * 32] = pair_lut[w3 & 255u];         dst[13 * 32] = pair_lut[(w3 >> 8) & 255u];
        dst[14 * 32] = pair_lut[(w3 >> 16) & 255u]; dst[15 * 32] = pair_lut[w3 >> 24];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        TA tA(ws + (ks & 1u) * 4096u, dextents<int32_t, 2>(64, 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half *)h16 + (ulong)ks * 64ul * T_VAL, dextents<int32_t, 2>(T_VAL, 64));
        op.run(tA, tB, cT);
    }

    // Write scaled logits to [T, V_tot] fp16 (and also reduce per-TG argmax via ws scratch!)
    threadgroup float *sc_out = (threadgroup float *)ws; // 64 * T_VAL floats (2KB-4KB)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto ix = cT.get_multidimensional_index(i);
        uint col = ix[0], r = ix[1];
        uint v_idx = V_off + tg * 64u + r;
        float val = cT[i] * float(scale[v_idx]);
        if (write_logits) logits[(ulong)col * V_tot + v_idx] = half(val);
        sc_out[col * 64u + r] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Reduce 64 rows per token t in parallel (1 thread per token t = 0..T-1)
    if (tid < T_VAL) {
        float best = -INFINITY;
        uint bi = 0;
        for (uint r = 0; r < 64u; r++) {
            float v = sc_out[tid * 64u + r];
            if (v > best) { best = v; bi = V_off + tg * 64u + r; }
        }
        uint nTG_grid = (V_tot - V_off) >> 6;
        tg_maxv[tid * nTG_grid + tg] = best;
        tg_maxi[tid * nTG_grid + tg] = bi;
    }
}

kernel void ka_spin(device float *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float a = float(i) * 1e-6f, b = 1.0001f, c = 0.9999f;
    for (uint j = 0; j < n; j++) { a = fma(a, b, c); b = fma(b, c, a); }
    if (a == 1234.5f) o[i & 1023u] = b;
}
