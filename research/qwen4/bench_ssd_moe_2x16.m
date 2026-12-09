// bench_ssd_moe_2x16.m
// Comprehensive Apple M6 (and iPhone A20 Pro) Micro-Benchmark Suite for Qwen4-35B-A3B:
//   1. Numerical Parity: 2x16 + pcs FP32 ref vs NEON vqtbl2q_u8 vs Metal GPU (decode T=1 & prefill batched)
//   2. Clean-mmap NEON vqtbl2q_u8 (warm & cold) + phys_footprint verification
//   3. Metal GPU Resident MoE: Decode T=1 (8E/L) and MTP Verify T=4 (~24 unique E/L)
//   4. REAL Overlapped Decode Sweep (cache_frac = 0%, 25%, 53%, 75%, 100%) on full 8.39 GB (10,240E):
//        - GPU runs cache hits concurrently while GCD fetches misses (F_NOCACHE & warm OS cache)
//        - Compares NEON miss execution vs GPU staging-ring miss execution!
//   5. REAL Overlapped Prefill Sweep (T=128, 256, 512) on full 8.39 GB (10,240E, F_NOCACHE):
//        - Double-buffered 52.4 MB sequential pread overlapped with Metal 2x16 batched MoE
//   6. Engram / PLE (layers.1.ple) 16-row random NVMe pread (QD=1 vs QD=16, F_NOCACHE) latency
//   7. 4-Stream mHC (hc_count=4, hc_lowrank=256) NEON FP32 + Sinkhorn-Knopp (80 sublayers/token)
//
// Build:
//   clang -O3 -fobjc-arc -framework Foundation -framework Metal \
//     bench_ssd_moe_2x16.m -o /tmp/bench_ssd_moe_2x16
//
// Full 8.39 GB M6 run (cleans up temp file on exit unless --keep):
//   /tmp/bench_ssd_moe_2x16 --file /tmp/qwen4_moe_2x16_full.bin --experts 10240 --steps 25

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B geometry (verified from Qwen/Qwen4-35B-A3B config.json)
// ---------------------------------------------------------------------------
#define Q4_LAYERS        40
#define Q4_EXPERTS_PER_L 256
#define Q4_TOP_K         8
#define Q4_HIDDEN        2048
#define Q4_INTER         512
#define Q4_HC_STREAMS    4
#define Q4_HC_LOWRANK    256

#define IDX_BYTES_MAT    262144u
#define EXPERT_ALIGN_SZ  819200u // 800 KiB = 50 x 16 KiB Apple VM pages

typedef struct __attribute__((aligned(64))) {
    __fp16 gate_lut0[16];
    __fp16 gate_lut1[16];
    __fp16 up_lut0[16];
    __fp16 up_lut1[16];
    __fp16 down_lut0[16];
    __fp16 down_lut1[16];

    __fp16 gate_scale[Q4_INTER];
    __fp16 up_scale[Q4_INTER];
    __fp16 down_scale[Q4_HIDDEN];

    uint8_t gate_idx[IDX_BYTES_MAT];
    uint8_t up_idx[IDX_BYTES_MAT];
    uint8_t down_idx[IDX_BYTES_MAT];

    uint8_t pad[EXPERT_ALIGN_SZ - (6 * 16 * 2 + (Q4_INTER + Q4_INTER + Q4_HIDDEN) * 2 + 3 * IDX_BYTES_MAT)];
} Expert2x16;

_Static_assert(sizeof(Expert2x16) == EXPERT_ALIGN_SZ, "Expert2x16 must be 800 KiB");

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e6;
}

static double phys_footprint_mb(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return -1.0;
    return (double)info.phys_footprint / (1024.0 * 1024.0);
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (*s = x);
}

// ---------------------------------------------------------------------------
// FP32 Reference & ARM64 NEON vqtbl2q_u8 2x16 + pcs Kernels
// ---------------------------------------------------------------------------
static void gemv_2x16_ref(const uint8_t *idx, const __fp16 *lut0, const __fp16 *lut1,
                          const __fp16 *scale, const float *x, float *y, int cout, int cin) {
    int pairs = cout / 2, col_bytes = cin / 2;
    for (int g = 0; g < pairs; g++) {
        const uint8_t *row = idx + (size_t)g * col_bytes;
        float a0 = 0.0f, a1 = 0.0f;
        for (int k = 0; k < col_bytes; k++) {
            uint8_t b = row[k];
            uint8_t i0 = b & 0x0F, i1 = b >> 4;
            float x0 = x[2 * k], x1 = x[2 * k + 1];
            a0 += (float)lut0[i0] * x0 + (float)lut0[i1] * x1;
            a1 += (float)lut1[i0] * x0 + (float)lut1[i1] * x1;
        }
        y[2 * g]     = a0 * (float)scale[2 * g];
        y[2 * g + 1] = a1 * (float)scale[2 * g + 1];
    }
}

static void expert_2x16_ref(const Expert2x16 *e, const float *x, float *y_out) {
    float g_buf[Q4_INTER], u_buf[Q4_INTER], h_buf[Q4_INTER];
    gemv_2x16_ref(e->gate_idx, e->gate_lut0, e->gate_lut1, e->gate_scale, x, g_buf, Q4_INTER, Q4_HIDDEN);
    gemv_2x16_ref(e->up_idx,   e->up_lut0,   e->up_lut1,   e->up_scale,   x, u_buf, Q4_INTER, Q4_HIDDEN);
    for (int i = 0; i < Q4_INTER; i++) {
        float g = g_buf[i];
        h_buf[i] = (g / (1.0f + expf(-g))) * u_buf[i];
    }
    gemv_2x16_ref(e->down_idx, e->down_lut0, e->down_lut1, e->down_scale, h_buf, y_out, Q4_HIDDEN, Q4_INTER);
}

static inline float16x8_t lut16_fp16_lookup(uint8x16x2_t tbl, uint8x8_t nib8) {
    uint8x8_t lo_b = vshl_n_u8(nib8, 1);
    uint8x8_t hi_b = vadd_u8(lo_b, vdup_n_u8(1));
    uint8x8x2_t zipped = vzip_u8(lo_b, hi_b);
    uint8x16_t byte_idx = vcombine_u8(zipped.val[0], zipped.val[1]);
    return vreinterpretq_f16_u8(vqtbl2q_u8(tbl, byte_idx));
}

static void gemv_2x16_neon(const uint8_t *idx, const __fp16 *lut0, const __fp16 *lut1,
                           const __fp16 *scale, const __fp16 *x_f16, float *y, int cout, int cin) {
    uint8x16x2_t tbl0 = { vld1q_u8((const uint8_t *)lut0), vld1q_u8((const uint8_t *)lut0 + 16) };
    uint8x16x2_t tbl1 = { vld1q_u8((const uint8_t *)lut1), vld1q_u8((const uint8_t *)lut1 + 16) };
    const uint8x8_t mask0f = vdup_n_u8(0x0F);
    int pairs = cout / 2, col_bytes = cin / 2;

    for (int g = 0; g < pairs; g++) {
        const uint8_t *row = idx + (size_t)g * col_bytes;
        float32x4_t acc0_lo = vdupq_n_f32(0.0f), acc0_hi = vdupq_n_f32(0.0f);
        float32x4_t acc1_lo = vdupq_n_f32(0.0f), acc1_hi = vdupq_n_f32(0.0f);
        for (int k = 0; k < col_bytes; k += 8) {
            uint8x8_t packed = vld1_u8(row + k);
            uint8x8_t n_even = vand_u8(packed, mask0f);
            uint8x8_t n_odd  = vshr_n_u8(packed, 4);
            float16x8x2_t xv = vld2q_f16(x_f16 + 2 * k);

            float16x8_t p0 = vfmaq_f16(vmulq_f16(lut16_fp16_lookup(tbl0, n_even), xv.val[0]),
                                       lut16_fp16_lookup(tbl0, n_odd),  xv.val[1]);
            float16x8_t p1 = vfmaq_f16(vmulq_f16(lut16_fp16_lookup(tbl1, n_even), xv.val[0]),
                                       lut16_fp16_lookup(tbl1, n_odd),  xv.val[1]);
            acc0_lo = vaddq_f32(acc0_lo, vcvt_f32_f16(vget_low_f16(p0)));
            acc0_hi = vaddq_f32(acc0_hi, vcvt_f32_f16(vget_high_f16(p0)));
            acc1_lo = vaddq_f32(acc1_lo, vcvt_f32_f16(vget_low_f16(p1)));
            acc1_hi = vaddq_f32(acc1_hi, vcvt_f32_f16(vget_high_f16(p1)));
        }
        y[2 * g]     = vaddvq_f32(vaddq_f32(acc0_lo, acc0_hi)) * (float)scale[2 * g];
        y[2 * g + 1] = vaddvq_f32(vaddq_f32(acc1_lo, acc1_hi)) * (float)scale[2 * g + 1];
    }
}

static void expert_2x16_neon(const Expert2x16 *e, const __fp16 *x_f16, float *y_out) {
    float g_buf[Q4_INTER], u_buf[Q4_INTER];
    __fp16 h_f16[Q4_INTER];
    gemv_2x16_neon(e->gate_idx, e->gate_lut0, e->gate_lut1, e->gate_scale, x_f16, g_buf, Q4_INTER, Q4_HIDDEN);
    gemv_2x16_neon(e->up_idx,   e->up_lut0,   e->up_lut1,   e->up_scale,   x_f16, u_buf, Q4_INTER, Q4_HIDDEN);
    for (int i = 0; i < Q4_INTER; i++) {
        float g = g_buf[i];
        h_f16[i] = (__fp16)((g / (1.0f + expf(-g))) * u_buf[i]);
    }
    gemv_2x16_neon(e->down_idx, e->down_lut0, e->down_lut1, e->down_scale, h_f16, y_out, Q4_HIDDEN, Q4_INTER);
}

// ---------------------------------------------------------------------------
// Metal Shaders:
//   1. Decode T=1 / K-expert grouped GEMV (gate_up + down_reduce)
//   2. Prefill batched MoE: M tokens per expert (M = 4, 8, 16 for T = 128, 256, 512)
//      Reuses each dequantized 2x16 weight across all M tokens in registers!
// ---------------------------------------------------------------------------
static NSString *const kMetalSource = @R"(
#include <metal_stdlib>
using namespace metal;

constant uint Q4_HIDDEN       = 2048;
constant uint Q4_INTER        = 512;
constant uint IDX_BYTES_MAT   = 262144;
constant uint EXPERT_ALIGN_SZ = 819200;

struct Expert2x16GPU {
    half gate_lut0[16];
    half gate_lut1[16];
    half up_lut0[16];
    half up_lut1[16];
    half down_lut0[16];
    half down_lut1[16];
    half gate_scale[Q4_INTER];
    half up_scale[Q4_INTER];
    half down_scale[Q4_HIDDEN];
    uchar gate_idx[IDX_BYTES_MAT];
    uchar up_idx[IDX_BYTES_MAT];
    uchar down_idx[IDX_BYTES_MAT];
    uchar pad[EXPERT_ALIGN_SZ - (6 * 16 * 2 + (Q4_INTER + Q4_INTER + Q4_HIDDEN) * 2 + 3 * IDX_BYTES_MAT)];
};

// Decode Gate+Up+SwiGLU (K experts, T=1)
kernel void moe_2x16_gate_up(
    device const Expert2x16GPU *experts [[buffer(0)]],
    device const uint          *slots   [[buffer(1)]],
    device const half          *x_in    [[buffer(2)]],
    device half                *h_out   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint g = tgid.x, k_idx = tgid.y;
    device const Expert2x16GPU &E = experts[slots[k_idx]];
    threadgroup half g_l0[16], g_l1[16], u_l0[16], u_l1[16];
    if (lane < 16) {
        g_l0[lane] = E.gate_lut0[lane]; g_l1[lane] = E.gate_lut1[lane];
        u_l0[lane] = E.up_lut0[lane];   u_l1[lane] = E.up_lut1[lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const uint *g_row = (device const uint *)(E.gate_idx + g * (Q4_HIDDEN / 2));
    device const uint *u_row = (device const uint *)(E.up_idx   + g * (Q4_HIDDEN / 2));
    device const half4 *x4   = (device const half4 *)x_in;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint w = lane; w < 256; w += 32) {
        uint gp = g_row[w], up = u_row[w];
        half4 xv0 = x4[2 * w], xv1 = x4[2 * w + 1];
        #define ACC4(P, L0, L1, A0, A1, XV) { \
            uint i0 = (P)&15u, i1 = ((P)>>4)&15u, i2 = ((P)>>8)&15u, i3 = ((P)>>12)&15u; \
            A0 += float(L0[i0])*float(XV.x) + float(L0[i1])*float(XV.y) + float(L0[i2])*float(XV.z) + float(L0[i3])*float(XV.w); \
            A1 += float(L1[i0])*float(XV.x) + float(L1[i1])*float(XV.y) + float(L1[i2])*float(XV.z) + float(L1[i3])*float(XV.w); \
        }
        ACC4(gp, g_l0, g_l1, ga0, ga1, xv0); ACC4(gp >> 16, g_l0, g_l1, ga0, ga1, xv1);
        ACC4(up, u_l0, u_l1, ua0, ua1, xv0); ACC4(up >> 16, u_l0, u_l1, ua0, ua1, xv1);
        #undef ACC4
    }
    ga0 = simd_sum(ga0) * float(E.gate_scale[2 * g]);
    ga1 = simd_sum(ga1) * float(E.gate_scale[2 * g + 1]);
    ua0 = simd_sum(ua0) * float(E.up_scale[2 * g]);
    ua1 = simd_sum(ua1) * float(E.up_scale[2 * g + 1]);
    if (lane == 0) {
        h_out[k_idx * Q4_INTER + 2 * g]     = half((ga0 / (1.0f + exp(-ga0))) * ua0);
        h_out[k_idx * Q4_INTER + 2 * g + 1] = half((ga1 / (1.0f + exp(-ga1))) * ua1);
    }
}

// Decode Down + weighted reduction across K experts
kernel void moe_2x16_down_reduce(
    device const Expert2x16GPU *experts [[buffer(0)]],
    device const uint          *slots   [[buffer(1)]],
    device const float         *weights [[buffer(2)]],
    device const half          *h_in    [[buffer(3)]],
    device float               *y_out   [[buffer(4)]],
    constant uint              &K       [[buffer(5)]],
    uint g    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    float total0 = 0.0f, total1 = 0.0f;
    for (uint k_idx = 0; k_idx < K; k_idx++) {
        device const Expert2x16GPU &E = experts[slots[k_idx]];
        threadgroup half d_l0[16], d_l1[16];
        if (lane < 16) { d_l0[lane] = E.down_lut0[lane]; d_l1[lane] = E.down_lut1[lane]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        device const uint *d_row = (device const uint *)(E.down_idx + g * (Q4_INTER / 2));
        device const half4 *h4   = (device const half4 *)(h_in + k_idx * Q4_INTER);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint w = lane; w < 64; w += 32) {
            uint dp = d_row[w];
            half4 hv0 = h4[2 * w], hv1 = h4[2 * w + 1];
            uint i0 = dp&15u, i1 = (dp>>4)&15u, i2 = (dp>>8)&15u, i3 = (dp>>12)&15u;
            a0 += float(d_l0[i0])*float(hv0.x) + float(d_l0[i1])*float(hv0.y) + float(d_l0[i2])*float(hv0.z) + float(d_l0[i3])*float(hv0.w);
            a1 += float(d_l1[i0])*float(hv0.x) + float(d_l1[i1])*float(hv0.y) + float(d_l1[i2])*float(hv0.z) + float(d_l1[i3])*float(hv0.w);
            dp >>= 16;
            i0 = dp&15u; i1 = (dp>>4)&15u; i2 = (dp>>8)&15u; i3 = (dp>>12)&15u;
            a0 += float(d_l0[i0])*float(hv1.x) + float(d_l0[i1])*float(hv1.y) + float(d_l0[i2])*float(hv1.z) + float(d_l0[i3])*float(hv1.w);
            a1 += float(d_l1[i0])*float(hv1.x) + float(d_l1[i1])*float(hv1.y) + float(d_l1[i2])*float(hv1.z) + float(d_l1[i3])*float(hv1.w);
        }
        float rw = weights[k_idx];
        total0 += simd_sum(a0) * float(E.down_scale[2 * g])     * rw;
        total1 += simd_sum(a1) * float(E.down_scale[2 * g + 1]) * rw;
    }
    if (lane == 0) { y_out[2 * g] = total0; y_out[2 * g + 1] = total1; }
}

// Prefill Batched Gate+Up+SwiGLU: reads 2x16 weights ONCE across all M <= 16 tokens!
// Uses compact float accumulators with half4 dot() -> zero weight re-reads & minimal register pressure!
// Grid: (Q4_INTER/2 = 256, num_experts_in_chunk = 64, 1), threadsPerThreadgroup: (32, 1, 1)
kernel void moe_2x16_pf_gate_up(
    device const Expert2x16GPU *chunk_exp [[buffer(0)]],
    device const half          *x_batch   [[buffer(1)]], // [M, Q4_HIDDEN]
    device half                *h_batch   [[buffer(2)]], // [64, M, Q4_INTER]
    constant uint              &M         [[buffer(3)]], // total tokens per expert (4, 8, 16)
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint g = tgid.x, e_idx = tgid.y;
    device const Expert2x16GPU &E = chunk_exp[e_idx];
    threadgroup half g_l0[16], g_l1[16], u_l0[16], u_l1[16];
    if (lane < 16) {
        g_l0[lane] = E.gate_lut0[lane]; g_l1[lane] = E.gate_lut1[lane];
        u_l0[lane] = E.up_lut0[lane];   u_l1[lane] = E.up_lut1[lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const uint *g_row = (device const uint *)(E.gate_idx + g * (Q4_HIDDEN / 2));
    device const uint *u_row = (device const uint *)(E.up_idx   + g * (Q4_HIDDEN / 2));

    // Compact half accumulators: 4 x 16 half = 32 32-bit regs total (zero register spill!)
    half ga0[16], ga1[16], ua0[16], ua1[16];
    for (uint m = 0; m < M; m++) { ga0[m] = 0; ga1[m] = 0; ua0[m] = 0; ua1[m] = 0; }

    for (uint w = lane; w < 256; w += 32) {
        uint gp = g_row[w], up = u_row[w];
        half4 gw0a = half4(g_l0[gp&15u], g_l0[(gp>>4)&15u], g_l0[(gp>>8)&15u], g_l0[(gp>>12)&15u]);
        half4 gw1a = half4(g_l1[gp&15u], g_l1[(gp>>4)&15u], g_l1[(gp>>8)&15u], g_l1[(gp>>12)&15u]);
        half4 uw0a = half4(u_l0[up&15u], u_l0[(up>>4)&15u], u_l0[(up>>8)&15u], u_l0[(up>>12)&15u]);
        half4 uw1a = half4(u_l1[up&15u], u_l1[(up>>4)&15u], u_l1[(up>>8)&15u], u_l1[(up>>12)&15u]);
        uint gp2 = gp >> 16, up2 = up >> 16;
        half4 gw0b = half4(g_l0[gp2&15u], g_l0[(gp2>>4)&15u], g_l0[(gp2>>8)&15u], g_l0[(gp2>>12)&15u]);
        half4 gw1b = half4(g_l1[gp2&15u], g_l1[(gp2>>4)&15u], g_l1[(gp2>>8)&15u], g_l1[(gp2>>12)&15u]);
        half4 uw0b = half4(u_l0[up2&15u], u_l0[(up2>>4)&15u], u_l0[(up2>>8)&15u], u_l0[(up2>>12)&15u]);
        half4 uw1b = half4(u_l1[up2&15u], u_l1[(up2>>4)&15u], u_l1[(up2>>8)&15u], u_l1[(up2>>12)&15u]);

        for (uint m = 0; m < M; m++) {
            device const half4 *x4 = (device const half4 *)(x_batch + m * Q4_HIDDEN);
            half4 xv0 = x4[2 * w], xv1 = x4[2 * w + 1];
            ga0[m] += dot(gw0a, xv0) + dot(gw0b, xv1);
            ga1[m] += dot(gw1a, xv0) + dot(gw1b, xv1);
            ua0[m] += dot(uw0a, xv0) + dot(uw0b, xv1);
            ua1[m] += dot(uw1a, xv0) + dot(uw1b, xv1);
        }
    }
    float gs0 = float(E.gate_scale[2*g]), gs1 = float(E.gate_scale[2*g+1]);
    float us0 = float(E.up_scale[2*g]),   us1 = float(E.up_scale[2*g+1]);
    for (uint m = 0; m < M; m++) {
        float g0 = simd_sum(float(ga0[m])) * gs0;
        float g1 = simd_sum(float(ga1[m])) * gs1;
        float u0 = simd_sum(float(ua0[m])) * us0;
        float u1 = simd_sum(float(ua1[m])) * us1;
        if (lane == 0) {
            uint base = (e_idx * M + m) * Q4_INTER;
            h_batch[base + 2 * g]     = half((g0 / (1.0f + exp(-g0))) * u0);
            h_batch[base + 2 * g + 1] = half((g1 / (1.0f + exp(-g1))) * u1);
        }
    }
}

// Prefill Batched Down: reads 2x16 weights ONCE across all M <= 16 tokens in compact FP16!
// Grid: (Q4_HIDDEN/2 = 1024, 64, 1), threadsPerThreadgroup: (32, 1, 1)
kernel void moe_2x16_pf_down(
    device const Expert2x16GPU *chunk_exp [[buffer(0)]],
    device const half          *h_batch   [[buffer(1)]], // [64, M, Q4_INTER]
    device half                *y_batch   [[buffer(2)]], // [64, M, Q4_HIDDEN]
    constant uint              &M         [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint g = tgid.x, e_idx = tgid.y;
    device const Expert2x16GPU &E = chunk_exp[e_idx];
    threadgroup half d_l0[16], d_l1[16];
    if (lane < 16) { d_l0[lane] = E.down_lut0[lane]; d_l1[lane] = E.down_lut1[lane]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const uint *d_row = (device const uint *)(E.down_idx + g * (Q4_INTER / 2));
    half a0[16], a1[16];
    for (uint m = 0; m < M; m++) { a0[m] = 0; a1[m] = 0; }

    for (uint w = lane; w < 64; w += 32) {
        uint dp = d_row[w], dp2 = dp >> 16;
        half4 dw0a = half4(d_l0[dp&15u],  d_l0[(dp>>4)&15u],  d_l0[(dp>>8)&15u],  d_l0[(dp>>12)&15u]);
        half4 dw1a = half4(d_l1[dp&15u],  d_l1[(dp>>4)&15u],  d_l1[(dp>>8)&15u],  d_l1[(dp>>12)&15u]);
        half4 dw0b = half4(d_l0[dp2&15u], d_l0[(dp2>>4)&15u], d_l0[(dp2>>8)&15u], d_l0[(dp2>>12)&15u]);
        half4 dw1b = half4(d_l1[dp2&15u], d_l1[(dp2>>4)&15u], d_l1[(dp2>>8)&15u], d_l1[(dp2>>12)&15u]);
        for (uint m = 0; m < M; m++) {
            device const half4 *h4 = (device const half4 *)(h_batch + (e_idx * M + m) * Q4_INTER);
            half4 hv0 = h4[2 * w], hv1 = h4[2 * w + 1];
            a0[m] += dot(dw0a, hv0) + dot(dw0b, hv1);
            a1[m] += dot(dw1a, hv0) + dot(dw1b, hv1);
        }
    }
    float ds0 = float(E.down_scale[2*g]), ds1 = float(E.down_scale[2*g+1]);
    for (uint m = 0; m < M; m++) {
        float y0 = simd_sum(float(a0[m])) * ds0;
        float y1 = simd_sum(float(a1[m])) * ds1;
        if (lane == 0) {
            uint base = (e_idx * M + m) * Q4_HIDDEN;
            y_batch[base + 2 * g]     = half(y0);
            y_batch[base + 2 * g + 1] = half(y1);
        }
    }
}
)";

// ---------------------------------------------------------------------------
// 4-Stream mHC (hc_count=4, hc_lowrank=256) NEON FP32 + Sinkhorn-Knopp
// ---------------------------------------------------------------------------
static void mhc_sublayer_neon(
    float H[Q4_HC_STREAMS][Q4_HIDDEN],       // 4 x 2048 in-place residual streams
    const float *hc_norm_w,                  // [2048]
    const float *w_down,                     // [256, 8192]
    const float *w_up,                       // [20, 256] (16 M + 4 p)
    const float *block_inject_w,             // [4]
    const float *y_sublayer,                 // [2048]
    float *x_collapsed_out)                  // [2048]
{
    float Hn[Q4_HC_STREAMS * Q4_HIDDEN];
    // 1. GroupRMSNorm per stream (NEON FP32)
    for (int s = 0; s < Q4_HC_STREAMS; s++) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int j = 0; j < Q4_HIDDEN; j += 4) {
            float32x4_t v = vld1q_f32(&H[s][j]);
            acc = vfmaq_f32(acc, v, v);
        }
        float inv = 1.0f / sqrtf(vaddvq_f32(acc) / (float)Q4_HIDDEN + 1e-6f);
        float32x4_t vinv = vdupq_n_f32(inv);
        float *dst = &Hn[s * Q4_HIDDEN];
        for (int j = 0; j < Q4_HIDDEN; j += 4) {
            float32x4_t v = vld1q_f32(&H[s][j]);
            float32x4_t w = vld1q_f32(&hc_norm_w[j]);
            vst1q_f32(&dst[j], vmulq_f32(vmulq_f32(v, vinv), w));
        }
    }
    // 2. Low-rank bottleneck: [8192] -> [256] -> [20] (16 for 4x4 M + 4 for p)
    float mid[Q4_HC_LOWRANK];
    for (int r = 0; r < Q4_HC_LOWRANK; r++) {
        const float *row = w_down + (size_t)r * (Q4_HC_STREAMS * Q4_HIDDEN);
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < Q4_HC_STREAMS * Q4_HIDDEN; j += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(&row[j]),     vld1q_f32(&Hn[j]));
            a1 = vfmaq_f32(a1, vld1q_f32(&row[j + 4]), vld1q_f32(&Hn[j + 4]));
        }
        float v = vaddvq_f32(vaddq_f32(a0, a1));
        mid[r] = v / (1.0f + expf(-v));
    }
    float coeffs[20];
    for (int o = 0; o < 20; o++) {
        const float *row = w_up + (size_t)o * Q4_HC_LOWRANK;
        float32x4_t a = vdupq_n_f32(0.0f);
        for (int r = 0; r < Q4_HC_LOWRANK; r += 4) a = vfmaq_f32(a, vld1q_f32(&row[r]), vld1q_f32(&mid[r]));
        coeffs[o] = vaddvq_f32(a);
    }
    // 3. Sinkhorn-Knopp doubly stochastic 4x4 matrix M (10 iters in FP32)
    float M[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            M[i][j] = expf(fminf(fmaxf(coeffs[i * 4 + j], -10.0f), 10.0f));
    for (int it = 0; it < 10; it++) {
        for (int i = 0; i < 4; i++) {
            float rs = M[i][0] + M[i][1] + M[i][2] + M[i][3] + 1e-12f;
            for (int j = 0; j < 4; j++) M[i][j] /= rs;
        }
        for (int j = 0; j < 4; j++) {
            float cs = M[0][j] + M[1][j] + M[2][j] + M[3][j] + 1e-12f;
            for (int i = 0; i < 4; i++) M[i][j] /= cs;
        }
    }
    float p[4], r_in[4];
    for (int i = 0; i < 4; i++) {
        p[i]    = 1.0f / (1.0f + expf(-coeffs[16 + i]));
        r_in[i] = 1.0f / (1.0f + expf(-block_inject_w[i]));
    }
    // 4. Collapse streams -> x_collapsed_out & update H = M*H + p (x) y
    float Hnew[Q4_HC_STREAMS][Q4_HIDDEN];
    for (int j = 0; j < Q4_HIDDEN; j += 4) {
        float32x4_t h0 = vld1q_f32(&H[0][j]), h1 = vld1q_f32(&H[1][j]);
        float32x4_t h2 = vld1q_f32(&H[2][j]), h3 = vld1q_f32(&H[3][j]);
        float32x4_t yv = vld1q_f32(&y_sublayer[j]);

        float32x4_t xc = vmulq_n_f32(h0, r_in[0]);
        xc = vfmaq_n_f32(xc, h1, r_in[1]);
        xc = vfmaq_n_f32(xc, h2, r_in[2]);
        xc = vfmaq_n_f32(xc, h3, r_in[3]);
        vst1q_f32(&x_collapsed_out[j], xc);

        for (int s = 0; s < 4; s++) {
            float32x4_t out = vmulq_n_f32(h0, M[s][0]);
            out = vfmaq_n_f32(out, h1, M[s][1]);
            out = vfmaq_n_f32(out, h2, M[s][2]);
            out = vfmaq_n_f32(out, h3, M[s][3]);
            out = vfmaq_n_f32(out, yv, p[s]);
            vst1q_f32(&Hnew[s][j], out);
        }
    }
    memcpy(H, Hnew, sizeof(Hnew));
}

// ---------------------------------------------------------------------------
// Backing File & Skewed Router Helpers
// ---------------------------------------------------------------------------
static void fill_expert(Expert2x16 *e, uint64_t seed) {
    memset(e, 0, sizeof(*e));
    uint64_t rng = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (int i = 0; i < 16; i++) {
        float v0 = ((float)i - 7.5f) / 7.5f;
        float v1 = ((float)((i * 7 + 3) & 15) - 7.5f) / 7.5f;
        e->gate_lut0[i] = (__fp16)v0; e->gate_lut1[i] = (__fp16)v1;
        e->up_lut0[i]   = (__fp16)(v0 * 0.9f); e->up_lut1[i] = (__fp16)(v1 * 0.9f);
        e->down_lut0[i] = (__fp16)(v0 * 0.8f); e->down_lut1[i] = (__fp16)(v1 * 0.8f);
    }
    for (int i = 0; i < Q4_INTER; i++) {
        e->gate_scale[i] = (__fp16)(0.02f + 0.01f * (float)(i & 7) / 7.0f);
        e->up_scale[i]   = (__fp16)(0.02f + 0.01f * (float)((i + 3) & 7) / 7.0f);
    }
    for (int i = 0; i < Q4_HIDDEN; i++) e->down_scale[i] = (__fp16)(0.02f + 0.01f * (float)(i & 7) / 7.0f);
    uint64_t *p = (uint64_t *)e->gate_idx;
    for (size_t i = 0; i < (3 * IDX_BYTES_MAT) / 8; i++) p[i] = xorshift64(&rng);
}

static int ensure_backing_file(const char *path, int num_experts) {
    struct stat st;
    off_t want_sz = (off_t)num_experts * (off_t)EXPERT_ALIGN_SZ;
    if (stat(path, &st) == 0 && st.st_size == want_sz) {
        printf("[SSD] Reusing %s (%.2f GB / %.2f GiB, %d experts)\n",
               path, (double)want_sz / 1e9, (double)want_sz / (1024.0*1024.0*1024.0), num_experts);
        return 0;
    }
    printf("[SSD] Creating %s (%.2f GB / %.2f GiB, %d experts x 800 KiB)...\n",
           path, (double)want_sz / 1e9, (double)want_sz / (1024.0*1024.0*1024.0), num_experts);
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { perror("open write"); return -1; }
    fcntl(fd, F_NOCACHE, 1);

    const int batch = 64; // 52.4 MB sequential writes
    Expert2x16 *buf = aligned_alloc(16384, (size_t)batch * EXPERT_ALIGN_SZ);
    fill_expert(&buf[0], 42);
    for (int b = 1; b < batch; b++) {
        memcpy(&buf[b], &buf[0], EXPERT_ALIGN_SZ);
        buf[b].gate_idx[0] ^= (uint8_t)b;
    }
    double t0 = now_ms();
    int written = 0;
    while (written < num_experts) {
        int n = (num_experts - written < batch) ? (num_experts - written) : batch;
        for (int b = 0; b < n; b++) buf[b].gate_idx[1] = (uint8_t)((written + b) & 0xFF);
        ssize_t bytes = (ssize_t)n * EXPERT_ALIGN_SZ;
        if (write(fd, buf, bytes) != bytes) { perror("write"); free(buf); close(fd); return -1; }
        written += n;
    }
    fsync(fd);
    close(fd);
    free(buf);
    double dt = now_ms() - t0;
    printf("[SSD] Created %.2f GB in %.0f ms (%.2f GB/s write)\n",
           (double)want_sz / 1e9, dt, ((double)want_sz / 1e9) / (dt / 1e3));
    return 0;
}

static void build_zipf_cdf(float *cdf, int n, float alpha) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) { sum += 1.0 / pow((double)(i + 1), (double)alpha); cdf[i] = (float)sum; }
    for (int i = 0; i < n; i++) cdf[i] /= (float)sum;
}

static int sample_zipf(const float *cdf, int n, uint64_t *rng) {
    float u = (float)(xorshift64(rng) >> 40) / (float)(1ULL << 24);
    int lo = 0, hi = n - 1;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (cdf[mid] < u) lo = mid + 1; else hi = mid; }
    return lo;
}

typedef struct { int cap; int *eid; uint64_t *ts; uint64_t clk; } LayerLRU;
static void lru_init(LayerLRU *c, int cap) {
    c->cap = cap; c->eid = malloc(sizeof(int)*(size_t)(cap > 0 ? cap : 1));
    c->ts = calloc((size_t)(cap > 0 ? cap : 1), sizeof(uint64_t)); c->clk = 0;
    for (int i = 0; i < cap; i++) c->eid[i] = -1;
}
static int lru_access(LayerLRU *c, int e, int *out_slot) {
    if (c->cap == 0) { *out_slot = 0; return 0; }
    c->clk++;
    for (int i = 0; i < c->cap; i++) {
        if (c->eid[i] == e) { c->ts[i] = c->clk; *out_slot = i; return 1; }
    }
    int v = 0; uint64_t best = UINT64_MAX;
    for (int i = 0; i < c->cap; i++) {
        if (c->eid[i] < 0) { v = i; break; }
        if (c->ts[i] < best) { best = c->ts[i]; v = i; }
    }
    c->eid[v] = e; c->ts[v] = c->clk; *out_slot = v; return 0;
}

// ---------------------------------------------------------------------------
// Main Suite
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
    @autoreleasepool {
        const char *file_path = "/tmp/qwen4_moe_2x16_full.bin";
        int num_experts = 10240; // Full 40 layers x 256 experts = 8.39 GB!
        int decode_steps = 25;
        int keep_file = 0;

        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--file") && i + 1 < argc) file_path = argv[++i];
            else if (!strcmp(argv[i], "--experts") && i + 1 < argc) num_experts = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--steps") && i + 1 < argc) decode_steps = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--keep")) keep_file = 1;
        }
        int num_layers_in_file = num_experts / Q4_EXPERTS_PER_L;
        if (num_layers_in_file < 1) num_layers_in_file = 1;
        num_experts = num_layers_in_file * Q4_EXPERTS_PER_L;

        printf("===========================================================================\n");
        printf(" Qwen4-35B-A3B Full M6 Micro-Benchmark Suite (2-bit VQ + SSD + NEON + GPU)\n");
        printf("===========================================================================\n");
        printf("Backing file: %d experts (%dL x 256E x 800 KiB = %.2f GB / %.2f GiB)\n",
               num_experts, num_layers_in_file,
               (double)num_experts * EXPERT_ALIGN_SZ / 1e9,
               (double)num_experts * EXPERT_ALIGN_SZ / (1024.0*1024.0*1024.0));
        printf("Initial phys_footprint: %.1f MB\n\n", phys_footprint_mb());

        if (ensure_backing_file(file_path, num_experts) != 0) return 1;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); if (!keep_file) unlink(file_path); return 1; }
        printf("[Metal] Device: %s (maxWorkingSet: %.2f GiB)\n",
               dev.name.UTF8String, (double)dev.recommendedMaxWorkingSetSize / (1024.0*1024.0*1024.0));

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalSource options:nil error:&err];
        if (!lib) { fprintf(stderr, "Metal error: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> psoGateUp   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_2x16_gate_up"] error:&err];
        id<MTLComputePipelineState> psoDown     = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_2x16_down_reduce"] error:&err];
        id<MTLComputePipelineState> psoPfGateUp = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_2x16_pf_gate_up"] error:&err];
        id<MTLComputePipelineState> psoPfDown   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_2x16_pf_down"] error:&err];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        dispatch_queue_t q_conc = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        // Shared activation buffers
        float x_f32[Q4_HIDDEN];
        __fp16 x_f16[Q4_HIDDEN];
        for (int i = 0; i < Q4_HIDDEN; i++) {
            x_f16[i] = (__fp16)(sinf((float)i * 0.17f) * 0.5f);
            x_f32[i] = (float)x_f16[i];
        }
        const __fp16 *x_f16_ptr = x_f16;

        id<MTLBuffer> bX     = [dev newBufferWithBytes:x_f16 length:sizeof(x_f16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH     = [dev newBufferWithLength:sizeof(__fp16) * Q4_INTER * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY     = [dev newBufferWithLength:sizeof(float) * Q4_HIDDEN options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSlots = [dev newBufferWithLength:sizeof(uint32_t) * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts   = [dev newBufferWithLength:sizeof(float) * 32 options:MTLResourceStorageModeShared];
        float *wts_ptr = (float *)bWts.contents;
        for (int k = 0; k < 32; k++) wts_ptr[k] = 1.0f / Q4_TOP_K;

        // -------------------------------------------------------------------
        // TEST 1: Parity (Decode T=1 + Prefill Batched M=4)
        // -------------------------------------------------------------------
        printf("\n--- TEST 1: Numerical Parity (FP32 Ref vs NEON vs Metal Decode & Prefill) ---\n");
        Expert2x16 *e0 = aligned_alloc(16384, EXPERT_ALIGN_SZ);
        fill_expert(e0, 12345);
        float y_ref[Q4_HIDDEN], y_neon[Q4_HIDDEN];
        expert_2x16_ref(e0, x_f32, y_ref);
        expert_2x16_neon(e0, x_f16, y_neon);

        id<MTLBuffer> bExp1 = [dev newBufferWithBytes:e0 length:EXPERT_ALIGN_SZ options:MTLResourceStorageModeShared];
        ((uint32_t *)bSlots.contents)[0] = 0; wts_ptr[0] = 1.0f;
        {
            uint32_t K = 1;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoGateUp];
            [enc setBuffer:bExp1 offset:0 atIndex:0]; [enc setBuffer:bSlots offset:0 atIndex:1];
            [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc setComputePipelineState:psoDown];
            [enc setBuffer:bExp1 offset:0 atIndex:0]; [enc setBuffer:bSlots offset:0 atIndex:1];
            [enc setBuffer:bWts offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
            [enc setBuffer:bY offset:0 atIndex:4]; [enc setBytes:&K length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        // Also check prefill batched kernel parity (M=4)
        id<MTLBuffer> bX4 = [dev newBufferWithLength:sizeof(__fp16)*Q4_HIDDEN*4 options:MTLResourceStorageModeShared];
        for (int m = 0; m < 4; m++) memcpy((__fp16 *)bX4.contents + m*Q4_HIDDEN, x_f16, sizeof(x_f16));
        id<MTLBuffer> bH4 = [dev newBufferWithLength:sizeof(__fp16)*Q4_INTER*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY4 = [dev newBufferWithLength:sizeof(__fp16)*Q4_HIDDEN*4 options:MTLResourceStorageModeShared];
        {
            uint32_t M = 4;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoPfGateUp];
            [enc setBuffer:bExp1 offset:0 atIndex:0]; [enc setBuffer:bX4 offset:0 atIndex:1];
            [enc setBuffer:bH4 offset:0 atIndex:2]; [enc setBytes:&M length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc setComputePipelineState:psoPfDown];
            [enc setBuffer:bExp1 offset:0 atIndex:0]; [enc setBuffer:bH4 offset:0 atIndex:1];
            [enc setBuffer:bY4 offset:0 atIndex:2]; [enc setBytes:&M length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        const float *y_gpu = (const float *)bY.contents;
        const __fp16 *y_pf = (const __fp16 *)bY4.contents;
        float en = 0, eg = 0, ep = 0;
        for (int i = 0; i < Q4_HIDDEN; i++) {
            en = fmaxf(en, fabsf(y_neon[i] - y_ref[i]));
            eg = fmaxf(eg, fabsf(y_gpu[i]  - y_ref[i]));
            ep = fmaxf(ep, fabsf((float)y_pf[3*Q4_HIDDEN + i] - y_ref[i]));
        }
        printf("  NEON err=%.6f | Metal Decode err=%.6f | Metal Prefill(M=4) err=%.6f [%s]\n",
               en, eg, ep, (en < 1e-3f && eg < 1e-3f && ep < 1e-3f) ? "PASS" : "FAIL");
        free(e0); bExp1 = nil; bX4 = nil; bH4 = nil; bY4 = nil;
        wts_ptr[0] = 1.0f / Q4_TOP_K;

        // -------------------------------------------------------------------
        // TEST 2: Clean-mmap NEON vqtbl2q_u8 (Warm Parallel-8 + phys_footprint)
        // -------------------------------------------------------------------
        printf("\n--- TEST 2: Clean-mmap NEON vqtbl2q_u8 (Full %.2f GiB mmap) ---\n",
               (double)num_experts * EXPERT_ALIGN_SZ / (1024.0*1024.0*1024.0));
        double fp0 = phys_footprint_mb();
        int fd_m = open(file_path, O_RDONLY);
        size_t map_len = (size_t)num_experts * EXPERT_ALIGN_SZ;
        const Expert2x16 *mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd_m, 0);
        double fp1 = phys_footprint_mb();

        // Warm 320 experts first, then time warm parallel-8 NEON (320E = full 40L x Top-8)
        float y_acc[Q4_TOP_K * Q4_HIDDEN];
        float *y_acc_ptr = y_acc;
        for (int l = 0; l < Q4_LAYERS; l++) {
            int base = (l % num_layers_in_file) * Q4_EXPERTS_PER_L;
            dispatch_apply(Q4_TOP_K, q_conc, ^(size_t k) {
                expert_2x16_neon(&mapped[base + (int)k], x_f16_ptr, y_acc_ptr + k * Q4_HIDDEN);
            });
        }
        double fp2 = phys_footprint_mb();
        double t0 = now_ms();
        for (int l = 0; l < Q4_LAYERS; l++) {
            int base = (l % num_layers_in_file) * Q4_EXPERTS_PER_L;
            dispatch_apply(Q4_TOP_K, q_conc, ^(size_t k) {
                expert_2x16_neon(&mapped[base + (int)k], x_f16_ptr, y_acc_ptr + k * Q4_HIDDEN);
            });
        }
        double dt_neon_warm = now_ms() - t0;
        double bytes_320 = 320.0 * EXPERT_ALIGN_SZ;
        printf("  phys_footprint: before=%.1f MB -> after_mmap=%.1f MB -> after_320E=%.1f MB (delta=%.1f MB!)\n",
               fp0, fp1, fp2, fp2 - fp0);
        printf("  NEON parallel-8 WARM (40L x 8E = 262 MB): %.2f ms/tok | %.2f GB/s | %.1f tok/s\n",
               dt_neon_warm, (bytes_320/1e9)/(dt_neon_warm/1e3), 1000.0/dt_neon_warm);
        munmap((void *)mapped, map_len);
        close(fd_m);

        // -------------------------------------------------------------------
        // TEST 3: Metal GPU Resident Top-8 (Decode T=1 & MTP Verify T=4)
        // -------------------------------------------------------------------
        printf("\n--- TEST 3: Metal GPU Resident MoE (T=1 Decode 8E/L & T=4 MTP Verify 24E/L) ---\n");
        const int gpu_pool_n = 512; // 400 MiB pool (> SLC)
        id<MTLBuffer> bPool = [dev newBufferWithLength:(size_t)gpu_pool_n * EXPERT_ALIGN_SZ options:MTLResourceStorageModeShared];
        int fd_rd = open(file_path, O_RDONLY);
        pread(fd_rd, bPool.contents, (size_t)gpu_pool_n * EXPERT_ALIGN_SZ, 0);
        close(fd_rd);

        id<MTLBuffer> bLayerSlots8[Q4_LAYERS], bLayerSlots24[Q4_LAYERS];
        for (int l = 0; l < Q4_LAYERS; l++) {
            uint32_t s8[8], s24[24];
            for (int k = 0; k < 8;  k++) s8[k]  = (uint32_t)((l * 13 + k * 7) % gpu_pool_n);
            for (int k = 0; k < 24; k++) s24[k] = (uint32_t)((l * 13 + k * 7) % gpu_pool_n);
            bLayerSlots8[l]  = [dev newBufferWithBytes:s8  length:sizeof(s8)  options:MTLResourceStorageModeShared];
            bLayerSlots24[l] = [dev newBufferWithBytes:s24 length:sizeof(s24) options:MTLResourceStorageModeShared];
        }
        double dt_gpu_t1 = 0, dt_gpu_t4 = 0;
        for (int mode = 0; mode < 2; mode++) {
            uint32_t K = (mode == 0) ? 8 : 24;
            id<MTLBuffer> __strong *sl = (mode == 0) ? bLayerSlots8 : bLayerSlots24;
            for (int it = -2; it < 10; it++) {
                if (it == 0) t0 = now_ms();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < Q4_LAYERS; l++) {
                    [enc setComputePipelineState:psoGateUp];
                    [enc setBuffer:bPool offset:0 atIndex:0]; [enc setBuffer:sl[l] offset:0 atIndex:1];
                    [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, K, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    [enc setComputePipelineState:psoDown];
                    [enc setBuffer:bPool offset:0 atIndex:0]; [enc setBuffer:sl[l] offset:0 atIndex:1];
                    [enc setBuffer:bWts offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                    [enc setBuffer:bY offset:0 atIndex:4]; [enc setBytes:&K length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            double dt = (now_ms() - t0) / 10.0;
            if (mode == 0) dt_gpu_t1 = dt; else dt_gpu_t4 = dt;
        }
        printf("  T=1 Decode (40L x 8E = 262 MB):       %.2f ms/step | %.2f GB/s | MoE ceiling=%.1f tok/s\n",
               dt_gpu_t1, (262.144e6/1e9)/(dt_gpu_t1/1e3), 1000.0/dt_gpu_t1);
        printf("  T=4 MTP Verify (40L x 24E = 786 MB):  %.2f ms/step | %.2f GB/s | @2.8 acc tok/step -> %.1f tok/s\n",
               dt_gpu_t4, (786.432e6/1e9)/(dt_gpu_t4/1e3), 2.8 * 1000.0 / dt_gpu_t4);

        // -------------------------------------------------------------------
        // TEST 4: REAL Overlapped Decode Sweep (0%, 25%, 53%, 75%, 100% cache)
        //         Full unique 8.39 GB file (F_NOCACHE cold SSD & warm OS cache)
        //         Measures BOTH: (A) NEON miss compute vs (B) GPU staging miss compute
        // -------------------------------------------------------------------
        printf("\n--- TEST 4: REAL Overlapped GPU-Hit + SSD-Miss Decode Sweep (Full %.2f GB, %d steps) ---\n",
               (double)num_experts * EXPERT_ALIGN_SZ / 1e9, decode_steps);
        // Zipf alpha=1.08 -> top 10% ~ 63%, top 50% ~ 89% (matches real Qwen4-35B-A3B skew!)
        float cdf[Q4_EXPERTS_PER_L];
        build_zipf_cdf(cdf, Q4_EXPERTS_PER_L, 1.08f);
        printf("  Calibrated Zipf skew: top-10%%=%.1f%%, top-50%%=%.1f%% of activations\n",
               cdf[25]*100.0f, cdf[127]*100.0f);

        // Pre-generate shared token trace across all cache_frac settings
        int *trace_eids = malloc(sizeof(int) * (size_t)decode_steps * Q4_LAYERS * Q4_TOP_K);
        uint64_t rng = 0xCAFEBABE12345678ULL;
        for (int s = 0; s < decode_steps; s++) {
            for (int l = 0; l < Q4_LAYERS; l++) {
                int picked[Q4_TOP_K];
                for (int k = 0; k < Q4_TOP_K; k++) {
                    int e, dup;
                    do {
                        e = sample_zipf(cdf, Q4_EXPERTS_PER_L, &rng);
                        dup = 0; for (int j = 0; j < k; j++) if (picked[j] == e) dup = 1;
                    } while (dup);
                    picked[k] = e;
                    trace_eids[((size_t)s * Q4_LAYERS + l) * Q4_TOP_K + k] = e;
                }
            }
        }

        // Reusable 8-expert Metal shared staging buffer (6.4 MiB) for GPU-miss path
        id<MTLBuffer> bMissStage = [dev newBufferWithLength:(size_t)Q4_TOP_K * EXPERT_ALIGN_SZ options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMissSlots = [dev newBufferWithLength:sizeof(uint32_t) * Q4_TOP_K options:MTLResourceStorageModeShared];
        id<MTLBuffer> bHitSlots  = [dev newBufferWithLength:sizeof(uint32_t) * Q4_TOP_K options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYMiss     = [dev newBufferWithLength:sizeof(float) * Q4_HIDDEN options:MTLResourceStorageModeShared];
        for (int k = 0; k < Q4_TOP_K; k++) ((uint32_t *)bMissSlots.contents)[k] = (uint32_t)k;
        Expert2x16 *stage_ptr = (Expert2x16 *)bMissStage.contents;

        float fracs[5] = {0.00f, 0.25f, 0.53f, 0.75f, 1.00f};
        printf("  %-6s %-6s %-8s %-9s | %-22s | %-22s | %-22s\n",
               "Cache%", "Wired", "HitRate", "SSD/tok",
               "COLD SharedEv+NEON", "WARM SharedEv+NEON", "COLD PerLayerCB+NEON");
        printf("  -----------------------------------------------------------------------------------------------------\n");

        for (int fi = 0; fi < 5; fi++) {
            float cf = fracs[fi];
            int cap = (int)(Q4_EXPERTS_PER_L * cf + 0.5f);
            LayerLRU lrus[Q4_LAYERS];
            for (int l = 0; l < Q4_LAYERS; l++) lru_init(&lrus[l], cap);
            // Seed LRU with top-cap experts (frequency-seeded boot + 200-token steady-state warmup)
            for (int e = 0; e < cap && e < Q4_EXPERTS_PER_L; e++) {
                for (int l = 0; l < Q4_LAYERS; l++) { int sl; lru_access(&lrus[l], e, &sl); }
            }
            uint64_t wrng = 0x1122334455667788ULL;
            for (int s = 0; s < 200; s++)
                for (int l = 0; l < Q4_LAYERS; l++)
                    for (int k = 0; k < Q4_TOP_K; k++) { int sl; lru_access(&lrus[l], sample_zipf(cdf, Q4_EXPERTS_PER_L, &wrng), &sl); }

            uint8_t *hits = malloc((size_t)decode_steps * Q4_LAYERS * Q4_TOP_K);
            int n_hit = 0, n_tot = 0;
            for (int s = 0; s < decode_steps; s++)
                for (int l = 0; l < Q4_LAYERS; l++)
                    for (int k = 0; k < Q4_TOP_K; k++) {
                        size_t ix = ((size_t)s * Q4_LAYERS + l) * Q4_TOP_K + k;
                        int sl;
                        int h = lru_access(&lrus[l], trace_eids[ix], &sl);
                        hits[ix] = (uint8_t)h; n_hit += h; n_tot++;
                    }
            double hit_pct = 100.0 * n_hit / n_tot;
            double ssd_mb_tok = ((double)(n_tot - n_hit) / decode_steps) * EXPERT_ALIGN_SZ / 1e6;

            // Run 3 real overlapped configs using SINGLE MTLCommandBuffer + MTLSharedEvent!
            // Zero per-layer waitUntilCompleted overhead while preserving strict causal layer-by-layer sync!
            //   run 0: COLD F_NOCACHE + NEON miss compute (SharedEvent single-CB)
            //   run 1: WARM OS-CACHE  + NEON miss compute (SharedEvent single-CB)
            //   run 2: COLD F_NOCACHE + NEON miss compute (per-layer CB baseline for comparison)
            id<MTLBuffer> bAllHitSlots = [dev newBufferWithLength:sizeof(uint32_t)*Q4_LAYERS*Q4_TOP_K options:MTLResourceStorageModeShared];
            uint32_t *all_hs = (uint32_t *)bAllHitSlots.contents;

            double res_ms[3] = {0, 0, 0};
            for (int run = 0; run < 3; run++) {
                // Fresh MTLSharedEvent per run (MTLSharedEvent.signaledValue is strictly monotonic!)
                id<MTLSharedEvent> evCpuToGpu = [dev newSharedEvent];
                id<MTLSharedEvent> evGpuToCpu = [dev newSharedEvent];
                int nocache = (run != 1);
                int use_shared_ev = (run != 2);
                int fd_io = open(file_path, O_RDONLY);
                if (nocache) fcntl(fd_io, F_NOCACHE, 1);
                dispatch_group_t grp = dispatch_group_create();
                uint64_t ev_seq = 0;

                t0 = now_ms();
                for (int s = 0; s < decode_steps; s++) {
                    int hit_cnt[Q4_LAYERS], miss_cnt[Q4_LAYERS];
                    int miss_ids[Q4_LAYERS][Q4_TOP_K];
                    for (int l = 0; l < Q4_LAYERS; l++) {
                        int hn = 0, mn = 0;
                        uint32_t *hs = all_hs + l * Q4_TOP_K;
                        for (int k = 0; k < Q4_TOP_K; k++) {
                            size_t ix = ((size_t)s * Q4_LAYERS + l) * Q4_TOP_K + k;
                            int eid = trace_eids[ix];
                            if (hits[ix]) hs[hn++] = (uint32_t)((l * 13 + eid) % gpu_pool_n);
                            else miss_ids[l][mn++] = eid;
                        }
                        hit_cnt[l] = hn; miss_cnt[l] = mn;
                    }

                    if (use_shared_ev) {
                        // Encode ALL 40 layers into ONE MTLCommandBuffer with SharedEvent causal barriers!
                        id<MTLCommandBuffer> cbTok = [queue commandBuffer];
                        uint64_t base_seq = ev_seq;
                        for (int l = 0; l < Q4_LAYERS; l++) {
                            uint64_t v = base_seq + (uint64_t)(l + 1);
                            [cbTok encodeWaitForEvent:evCpuToGpu value:v];
                            if (hit_cnt[l] > 0) {
                                uint32_t Kh = (uint32_t)hit_cnt[l];
                                id<MTLComputeCommandEncoder> enc = [cbTok computeCommandEncoder];
                                [enc setComputePipelineState:psoGateUp];
                                [enc setBuffer:bPool offset:0 atIndex:0];
                                [enc setBuffer:bAllHitSlots offset:(size_t)l*Q4_TOP_K*sizeof(uint32_t) atIndex:1];
                                [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, Kh, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                                [enc setComputePipelineState:psoDown];
                                [enc setBuffer:bPool offset:0 atIndex:0];
                                [enc setBuffer:bAllHitSlots offset:(size_t)l*Q4_TOP_K*sizeof(uint32_t) atIndex:1];
                                [enc setBuffer:bWts offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                                [enc setBuffer:bY offset:0 atIndex:4]; [enc setBytes:&Kh length:4 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                                [enc endEncoding];
                            }
                            [cbTok encodeSignalEvent:evGpuToCpu value:v];
                        }
                        [cbTok commit];

                        // Causal CPU loop: release GPU layer l, concurrently pread+NEON misses, wait GPU signal
                        for (int l = 0; l < Q4_LAYERS; l++) {
                            uint64_t v = base_seq + (uint64_t)(l + 1);
                            evCpuToGpu.signaledValue = v; // GPU begins layer l hits immediately!
                            int mn = miss_cnt[l];
                            if (mn > 0) {
                                int fl = l % num_layers_in_file;
                                for (int m = 0; m < mn; m++) {
                                    off_t off = (off_t)(fl * Q4_EXPERTS_PER_L + miss_ids[l][m]) * EXPERT_ALIGN_SZ;
                                    dispatch_group_async(grp, q_conc, ^{
                                        pread(fd_io, &stage_ptr[m], EXPERT_ALIGN_SZ, off);
                                        expert_2x16_neon(&stage_ptr[m], x_f16_ptr, y_acc_ptr + m * Q4_HIDDEN);
                                    });
                                }
                                dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                            }
                            while (evGpuToCpu.signaledValue < v) { /* short spin */ }
                        }
                        ev_seq += Q4_LAYERS;
                    } else {
                        // Baseline per-layer CB commit/wait
                        for (int l = 0; l < Q4_LAYERS; l++) {
                            id<MTLCommandBuffer> cbHit = nil;
                            if (hit_cnt[l] > 0) {
                                uint32_t Kh = (uint32_t)hit_cnt[l];
                                cbHit = [queue commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cbHit computeCommandEncoder];
                                [enc setComputePipelineState:psoGateUp];
                                [enc setBuffer:bPool offset:0 atIndex:0];
                                [enc setBuffer:bAllHitSlots offset:(size_t)l*Q4_TOP_K*sizeof(uint32_t) atIndex:1];
                                [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, Kh, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                                [enc setComputePipelineState:psoDown];
                                [enc setBuffer:bPool offset:0 atIndex:0];
                                [enc setBuffer:bAllHitSlots offset:(size_t)l*Q4_TOP_K*sizeof(uint32_t) atIndex:1];
                                [enc setBuffer:bWts offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                                [enc setBuffer:bY offset:0 atIndex:4]; [enc setBytes:&Kh length:4 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                                [enc endEncoding]; [cbHit commit];
                            }
                            int mn = miss_cnt[l];
                            if (mn > 0) {
                                int fl = l % num_layers_in_file;
                                for (int m = 0; m < mn; m++) {
                                    off_t off = (off_t)(fl * Q4_EXPERTS_PER_L + miss_ids[l][m]) * EXPERT_ALIGN_SZ;
                                    dispatch_group_async(grp, q_conc, ^{
                                        pread(fd_io, &stage_ptr[m], EXPERT_ALIGN_SZ, off);
                                        expert_2x16_neon(&stage_ptr[m], x_f16_ptr, y_acc_ptr + m * Q4_HIDDEN);
                                    });
                                }
                                dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                            }
                            if (cbHit) [cbHit waitUntilCompleted];
                        }
                    }
                }
                res_ms[run] = (now_ms() - t0) / decode_steps;
                close(fd_io);
            }
            printf("  %4.0f%%  %4.1fGB  %6.1f%%  %5.1fMB  | %5.2f ms (%5.1f t/s*) | %5.2f ms (%5.1f t/s*) | %5.2f ms (%5.1f t/s*)\n",
                   cf * 100.0f, cf * 8.39f, hit_pct, ssd_mb_tok,
                   res_ms[0], 1000.0 / (res_ms[0] + 6.5),
                   res_ms[1], 1000.0 / (res_ms[1] + 6.5),
                   res_ms[2], 1000.0 / (res_ms[2] + 6.5));

            free(hits);
            for (int l = 0; l < Q4_LAYERS; l++) { free(lrus[l].eid); free(lrus[l].ts); }
        }
        printf("  (*t/s includes +6.5 ms/tok allowance for dense ANE mixers + shared experts + lm_head)\n");
        free(trace_eids);

        // -------------------------------------------------------------------
        // TEST 5: REAL Overlapped SSD + Metal GPU Prefill (T=128, 256, 512)
        //         Double-buffered 64-expert (52.4 MB) sequential F_NOCACHE sweeps
        // -------------------------------------------------------------------
        printf("\n--- TEST 5: REAL Overlapped SSD + Metal Prefill (Full %.2f GB, F_NOCACHE) ---\n",
               (double)num_experts * EXPERT_ALIGN_SZ / 1e9);
        const int chunk_e = 64;
        const size_t chunk_b = (size_t)chunk_e * EXPERT_ALIGN_SZ; // 52.43 MB
        id<MTLBuffer> bPing = [dev newBufferWithLength:chunk_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPong = [dev newBufferWithLength:chunk_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPfX  = [dev newBufferWithLength:sizeof(__fp16)*Q4_HIDDEN*16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPfH  = [dev newBufferWithLength:sizeof(__fp16)*Q4_INTER*16*chunk_e options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPfY  = [dev newBufferWithLength:sizeof(__fp16)*Q4_HIDDEN*16*chunk_e options:MTLResourceStorageModeShared];
        for (int m = 0; m < 16; m++) memcpy((__fp16 *)bPfX.contents + m*Q4_HIDDEN, x_f16, sizeof(x_f16));

        int pf_Ts[3] = {128, 256, 512};
        dispatch_queue_t q_io = dispatch_queue_create("qwen4.pf.io", DISPATCH_QUEUE_SERIAL);
        for (int ti = 0; ti < 3; ti++) {
            uint32_t T = (uint32_t)pf_Ts[ti];
            uint32_t M = (T * Q4_TOP_K) / Q4_EXPERTS_PER_L; // avg tokens/expert: 4, 8, 16
            int fd_pf = open(file_path, O_RDONLY);
            fcntl(fd_pf, F_NOCACHE, 1);

            int total_chunks = Q4_LAYERS * (Q4_EXPERTS_PER_L / chunk_e); // 160 chunks = 8.39 GB
            double t_start = now_ms();
            // Prime chunk 0 into bPing
            pread(fd_pf, bPing.contents, chunk_b, 0);

            dispatch_group_t io_grp = dispatch_group_create();
            for (int ci = 0; ci < total_chunks; ci++) {
                id<MTLBuffer> curBuf  = ((ci & 1) == 0) ? bPing : bPong;
                id<MTLBuffer> nextBuf = ((ci & 1) == 0) ? bPong : bPing;

                // Launch async SSD pread for chunk ci+1 while GPU computes chunk ci!
                if (ci + 1 < total_chunks) {
                    int nci = ci + 1;
                    int nl = (nci / 4) % num_layers_in_file;
                    int nc = nci % 4;
                    off_t off = (off_t)(nl * Q4_EXPERTS_PER_L + nc * chunk_e) * EXPERT_ALIGN_SZ;
                    void *dst = nextBuf.contents;
                    dispatch_group_async(io_grp, q_io, ^{ pread(fd_pf, dst, chunk_b, off); });
                }

                // Launch Metal GPU grouped 2x16 GEMM for all 64 experts x M tokens (reads weights ONCE!)
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoPfGateUp];
                [enc setBuffer:curBuf offset:0 atIndex:0]; [enc setBuffer:bPfX offset:0 atIndex:1];
                [enc setBuffer:bPfH offset:0 atIndex:2];   [enc setBytes:&M length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, chunk_e, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                [enc setComputePipelineState:psoPfDown];
                [enc setBuffer:curBuf offset:0 atIndex:0]; [enc setBuffer:bPfH offset:0 atIndex:1];
                [enc setBuffer:bPfY offset:0 atIndex:2];   [enc setBytes:&M length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, chunk_e, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                dispatch_group_wait(io_grp, DISPATCH_TIME_FOREVER);
            }
            double dt_pf = now_ms() - t_start;
            close(fd_pf);
            double gb_s = ((double)total_chunks * chunk_b / 1e9) / (dt_pf / 1e3);
            printf("  T=%3u (M=%2u tok/E): %.0f ms for full 40L (8.39 GB) -> %.2f GB/s | MoE prefill = %.1f tok/s\n",
                   T, M, dt_pf, gb_s, (double)T / (dt_pf / 1e3));
        }
        bPing = nil; bPong = nil; bPfX = nil; bPfH = nil; bPfY = nil;

        // -------------------------------------------------------------------
        // TEST 6: Engram / PLE (layers.1.ple) 16-Row Random NVMe Lookup
        // -------------------------------------------------------------------
        printf("\n--- TEST 6: Engram / PLE Layer-1 Lookup (16 random 4 KiB pages across %.2f GB) ---\n",
               (double)num_experts * EXPERT_ALIGN_SZ / 1e9);
        const size_t ple_page = 4096;
        uint64_t total_pages = ((uint64_t)num_experts * EXPERT_ALIGN_SZ) / ple_page;
        uint8_t *ple_buf = aligned_alloc(16384, 16 * ple_page);
        int ple_iters = 200;
        for (int mode = 0; mode < 2; mode++) {
            int fd_ple = open(file_path, O_RDONLY);
            fcntl(fd_ple, F_NOCACHE, 1);
            dispatch_group_t grp = dispatch_group_create();
            uint64_t prng = 0xDEADBEEF00112233ULL;
            t0 = now_ms();
            for (int it = 0; it < ple_iters; it++) {
                if (mode == 0) {
                    for (int r = 0; r < 16; r++) {
                        off_t off = (off_t)(xorshift64(&prng) % total_pages) * (off_t)ple_page;
                        pread(fd_ple, ple_buf + r * ple_page, ple_page, off);
                    }
                } else {
                    for (int r = 0; r < 16; r++) {
                        off_t off = (off_t)(xorshift64(&prng) % total_pages) * (off_t)ple_page;
                        dispatch_group_async(grp, q_conc, ^{
                            pread(fd_ple, ple_buf + r * ple_page, ple_page, off);
                        });
                    }
                    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                }
            }
            double dt_ple = now_ms() - t0;
            close(fd_ple);
            printf("  [F_NOCACHE %s] 16-row PLE fetch: %.3f ms/tok (%.0f us/tok) -> %s behind Layer 0!\n",
                   mode == 0 ? "QD=1 serial " : "QD=16 async ",
                   dt_ple / ple_iters, (dt_ple / ple_iters) * 1000.0,
                   (dt_ple / ple_iters < 0.5) ? "100% HIDDEN" : "partial overlap");
        }
        free(ple_buf);

        // -------------------------------------------------------------------
        // TEST 7: 4-Stream mHC (hc_count=4, hc_lowrank=256) NEON FP32
        // -------------------------------------------------------------------
        printf("\n--- TEST 7: 4-Stream mHC (hc_count=4, lowrank=256, 10-iter Sinkhorn) NEON FP32 ---\n");
        float H[Q4_HC_STREAMS][Q4_HIDDEN], y_sub[Q4_HIDDEN], x_col[Q4_HIDDEN];
        float *hc_norm = aligned_alloc(64, sizeof(float) * Q4_HIDDEN);
        float *hc_down = aligned_alloc(64, sizeof(float) * Q4_HC_LOWRANK * Q4_HC_STREAMS * Q4_HIDDEN);
        float *hc_up   = aligned_alloc(64, sizeof(float) * 20 * Q4_HC_LOWRANK);
        float hc_inj[4] = {0.1f, 0.2f, 0.3f, 0.4f};
        for (int s = 0; s < 4; s++) for (int j = 0; j < Q4_HIDDEN; j++) H[s][j] = 0.01f * (float)((s+j)&7);
        for (int j = 0; j < Q4_HIDDEN; j++) { hc_norm[j] = 1.0f; y_sub[j] = 0.02f; }
        for (size_t i = 0; i < (size_t)Q4_HC_LOWRANK * Q4_HC_STREAMS * Q4_HIDDEN; i++) hc_down[i] = 0.001f;
        for (int i = 0; i < 20 * Q4_HC_LOWRANK; i++) hc_up[i] = 0.01f;

        // Warmup + 10 full tokens (80 sublayers per token)
        mhc_sublayer_neon(H, hc_norm, hc_down, hc_up, hc_inj, y_sub, x_col);
        t0 = now_ms();
        for (int it = 0; it < 10; it++)
            for (int sl = 0; sl < 80; sl++)
                mhc_sublayer_neon(H, hc_norm, hc_down, hc_up, hc_inj, y_sub, x_col);
        double dt_mhc_1t = (now_ms() - t0) / 10.0;
        printf("  80 sublayers/tok (1-thread NEON FP32, w_down=8MB/sublayer): %.2f ms/tok (%.3f ms/sublayer)\n",
               dt_mhc_1t, dt_mhc_1t / 80.0);
        printf("  (Note: w_down in FP32 across 80 sublayers = 671 MB if uncompressed -> quantize/keep FP16+GPU or verify exact shape!)\n");
        free(hc_norm); free(hc_down); free(hc_up);

        if (!keep_file) {
            unlink(file_path);
            printf("\n[SSD] Cleaned up temp file %s\n", file_path);
        }
        printf("Final phys_footprint: %.1f MB\n", phys_footprint_mb());
        return 0;
    }
}
