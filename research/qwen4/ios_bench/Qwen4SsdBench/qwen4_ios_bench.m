// qwen4_ios_bench.m
// Zero-CoreAI Apple A20 Pro (iPhone Duo / iPhone 18 Pro) Qwen4-35B-A3B Micro-Benchmark Suite:
//   - Measures real iOS os_proc_available_memory() + phys_footprint + clean-mmap zero-footprint
//   - Tests 2-bit VQ (2x16 + pcs) NEON vqtbl2q_u8 + Metal GPU (T=1 & T=4 MTP)
//   - Tests REAL 3.0 GB wired Metal GPU Hot-Expert Bank + Cold F_NOCACHE NAND & Warm OS-Cache Decode
//   - Tests REAL Overlapped Sequential NAND + Metal Prefill (T=128/256/512, 100 MiB staging)
//   - Tests PLE Layer-1 16-row random 4 KiB NAND fetch (QD=1 vs QD=16)
//   - Tests QSA Block-4 Indexer + Top-512 kv8 Sparse Attention (8K/24K/64K), 30L GDN, & 2.284B Dense Backbone
//   - Always unlinks its temp SSD file before exiting; touches ZERO CoreAI / aned cache!

#import "qwen4_ios_bench.h"
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <math.h>
#include <os/proc.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#define Q4_LAYERS        40
#define Q4_EXPERTS_PER_L 256
#define Q4_TOP_K         8
#define Q4_HIDDEN        2048
#define Q4_INTER         512
#define IDX_BYTES_MAT    262144u
#define EXPERT_ALIGN_SZ  819200u // 800 KiB (50 x 16 KiB pages)

#define QSA_LAYERS       10
#define QSA_Q_HEADS      16
#define QSA_KV_HEADS     2
#define QSA_HEAD_DIM     256
#define QSA_BLOCK_SZ     4
#define QSA_TOP_BLOCKS   512
#define QSA_IDX_Q_H      4
#define QSA_IDX_D        128

#define GDN_LAYERS       30
#define GDN_K_HEADS      16
#define GDN_V_HEADS      32
#define GDN_D            128

typedef struct __attribute__((aligned(64))) {
    __fp16 gate_lut0[16], gate_lut1[16];
    __fp16 up_lut0[16],   up_lut1[16];
    __fp16 down_lut0[16], down_lut1[16];
    __fp16 gate_scale[Q4_INTER];
    __fp16 up_scale[Q4_INTER];
    __fp16 down_scale[Q4_HIDDEN];
    uint8_t gate_idx[IDX_BYTES_MAT];
    uint8_t up_idx[IDX_BYTES_MAT];
    uint8_t down_idx[IDX_BYTES_MAT];
    uint8_t pad[EXPERT_ALIGN_SZ - (6 * 16 * 2 + (Q4_INTER + Q4_INTER + Q4_HIDDEN) * 2 + 3 * IDX_BYTES_MAT)];
} Expert2x16;

_Static_assert(sizeof(Expert2x16) == EXPERT_ALIGN_SZ, "Expert2x16 must be 800 KiB");

static NSMutableString *g_full_log = nil;
static Qwen4LogCallback g_log_cb = nil;

static void blog(const char *fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    printf("%s\n", buf);
    fflush(stdout);
    NSString *s = [NSString stringWithUTF8String:buf];
    if (s) {
        [g_full_log appendFormat:@"%@\n", s];
        if (g_log_cb) {
            Qwen4LogCallback cb = g_log_cb;
            dispatch_async(dispatch_get_main_queue(), ^{ cb(s); });
        }
    }
}

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e6;
}

typedef struct { double fp_mb; double peak_mb; double avail_mb; } MemStat;
static MemStat get_mem(void) {
    MemStat m = {-1, -1, -1};
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        m.fp_mb   = (double)info.phys_footprint / (1024.0 * 1024.0);
        m.peak_mb = (double)info.ledger_phys_footprint_peak / (1024.0 * 1024.0);
    }
    m.avail_mb = (double)os_proc_available_memory() / (1024.0 * 1024.0);
    return m;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (*s = x);
}

// ---------------------------------------------------------------------------
// FP32 Ref + ARM64 NEON vqtbl2q_u8 2x16 + pcs
// ---------------------------------------------------------------------------
static void gemv_2x16_ref(const uint8_t *idx, const __fp16 *l0, const __fp16 *l1,
                          const __fp16 *sc, const float *x, float *y, int cout, int cin) {
    int pairs = cout / 2, cb = cin / 2;
    for (int g = 0; g < pairs; g++) {
        const uint8_t *r = idx + (size_t)g * cb;
        float a0 = 0, a1 = 0;
        for (int k = 0; k < cb; k++) {
            uint8_t b = r[k], i0 = b & 15, i1 = b >> 4;
            float x0 = x[2*k], x1 = x[2*k+1];
            a0 += (float)l0[i0]*x0 + (float)l0[i1]*x1;
            a1 += (float)l1[i0]*x0 + (float)l1[i1]*x1;
        }
        y[2*g] = a0 * (float)sc[2*g]; y[2*g+1] = a1 * (float)sc[2*g+1];
    }
}

static void expert_2x16_ref(const Expert2x16 *e, const float *x, float *y) {
    float g[Q4_INTER], u[Q4_INTER], h[Q4_INTER];
    gemv_2x16_ref(e->gate_idx, e->gate_lut0, e->gate_lut1, e->gate_scale, x, g, Q4_INTER, Q4_HIDDEN);
    gemv_2x16_ref(e->up_idx,   e->up_lut0,   e->up_lut1,   e->up_scale,   x, u, Q4_INTER, Q4_HIDDEN);
    for (int i = 0; i < Q4_INTER; i++) h[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
    gemv_2x16_ref(e->down_idx, e->down_lut0, e->down_lut1, e->down_scale, h, y, Q4_HIDDEN, Q4_INTER);
}

static inline float16x8_t lut16_fp16(uint8x16x2_t tbl, uint8x8_t nib8) {
    uint8x8_t lo = vshl_n_u8(nib8, 1);
    uint8x8_t hi = vadd_u8(lo, vdup_n_u8(1));
    uint8x8x2_t z = vzip_u8(lo, hi);
    return vreinterpretq_f16_u8(vqtbl2q_u8(tbl, vcombine_u8(z.val[0], z.val[1])));
}

static void gemv_2x16_neon(const uint8_t *idx, const __fp16 *l0, const __fp16 *l1,
                           const __fp16 *sc, const __fp16 *xf, float *y, int cout, int cin) {
    uint8x16x2_t t0 = { vld1q_u8((const uint8_t *)l0), vld1q_u8((const uint8_t *)l0 + 16) };
    uint8x16x2_t t1 = { vld1q_u8((const uint8_t *)l1), vld1q_u8((const uint8_t *)l1 + 16) };
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    int pairs = cout / 2, cb = cin / 2;
    for (int g = 0; g < pairs; g++) {
        const uint8_t *r = idx + (size_t)g * cb;
        float32x4_t a0l = vdupq_n_f32(0), a0h = vdupq_n_f32(0), a1l = vdupq_n_f32(0), a1h = vdupq_n_f32(0);
        for (int k = 0; k < cb; k += 8) {
            uint8x8_t pk = vld1_u8(r + k);
            uint8x8_t ne = vand_u8(pk, m0f), no = vshr_n_u8(pk, 4);
            float16x8x2_t xv = vld2q_f16(xf + 2*k);
            float16x8_t p0 = vfmaq_f16(vmulq_f16(lut16_fp16(t0, ne), xv.val[0]), lut16_fp16(t0, no), xv.val[1]);
            float16x8_t p1 = vfmaq_f16(vmulq_f16(lut16_fp16(t1, ne), xv.val[0]), lut16_fp16(t1, no), xv.val[1]);
            a0l = vaddq_f32(a0l, vcvt_f32_f16(vget_low_f16(p0)));
            a0h = vaddq_f32(a0h, vcvt_f32_f16(vget_high_f16(p0)));
            a1l = vaddq_f32(a1l, vcvt_f32_f16(vget_low_f16(p1)));
            a1h = vaddq_f32(a1h, vcvt_f32_f16(vget_high_f16(p1)));
        }
        y[2*g]   = vaddvq_f32(vaddq_f32(a0l, a0h)) * (float)sc[2*g];
        y[2*g+1] = vaddvq_f32(vaddq_f32(a1l, a1h)) * (float)sc[2*g+1];
    }
}

static void expert_2x16_neon(const Expert2x16 *e, const __fp16 *xf, float *y) {
    float g[Q4_INTER], u[Q4_INTER]; __fp16 h[Q4_INTER];
    gemv_2x16_neon(e->gate_idx, e->gate_lut0, e->gate_lut1, e->gate_scale, xf, g, Q4_INTER, Q4_HIDDEN);
    gemv_2x16_neon(e->up_idx,   e->up_lut0,   e->up_lut1,   e->up_scale,   xf, u, Q4_INTER, Q4_HIDDEN);
    for (int i = 0; i < Q4_INTER; i++) h[i] = (__fp16)((g[i] / (1.0f + expf(-g[i]))) * u[i]);
    gemv_2x16_neon(e->down_idx, e->down_lut0, e->down_lut1, e->down_scale, h, y, Q4_HIDDEN, Q4_INTER);
}

// ---------------------------------------------------------------------------
// Unified Metal Shader Library (MoE 2x16 Decode+Prefill, QSA, GDN, Dense LUT4)
// ---------------------------------------------------------------------------
static NSString *const kAllMetal = @R"(
#include <metal_stdlib>
using namespace metal;

constant uint Q4_HIDDEN       = 2048;
constant uint Q4_INTER        = 512;
constant uint IDX_BYTES_MAT   = 262144;
constant uint EXPERT_ALIGN_SZ = 819200;
constant uint QSA_KV_HEADS    = 2;
constant uint QSA_HEAD_DIM    = 256;
constant uint QSA_BLOCK_SZ    = 4;
constant uint QSA_TOP_BLOCKS  = 512;
constant uint QSA_IDX_Q_H     = 4;
constant uint QSA_IDX_D       = 128;

struct Expert2x16GPU {
    half gate_lut0[16], gate_lut1[16];
    half up_lut0[16],   up_lut1[16];
    half down_lut0[16], down_lut1[16];
    half gate_scale[Q4_INTER], up_scale[Q4_INTER], down_scale[Q4_HIDDEN];
    uchar gate_idx[IDX_BYTES_MAT], up_idx[IDX_BYTES_MAT], down_idx[IDX_BYTES_MAT];
    uchar pad[EXPERT_ALIGN_SZ - (6 * 16 * 2 + (Q4_INTER + Q4_INTER + Q4_HIDDEN) * 2 + 3 * IDX_BYTES_MAT)];
};

kernel void moe_2x16_gate_up(
    device const Expert2x16GPU *experts [[buffer(0)]],
    device const uint *slots [[buffer(1)]],
    device const half *x_in  [[buffer(2)]],
    device half       *h_out [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint g = tgid.x, ki = tgid.y;
    device const Expert2x16GPU &E = experts[slots[ki]];
    threadgroup half gl0[16], gl1[16], ul0[16], ul1[16];
    if (lane < 16) { gl0[lane]=E.gate_lut0[lane]; gl1[lane]=E.gate_lut1[lane]; ul0[lane]=E.up_lut0[lane]; ul1[lane]=E.up_lut1[lane]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const uint *gr = (device const uint *)(E.gate_idx + g * 1024u);
    device const uint *ur = (device const uint *)(E.up_idx   + g * 1024u);
    device const half4 *x4 = (device const half4 *)x_in;
    float ga0=0, ga1=0, ua0=0, ua1=0;
    for (uint w = lane; w < 256; w += 32) {
        uint gp = gr[w], up = ur[w];
        half4 x0 = x4[2*w], x1 = x4[2*w+1];
        #define A4(P,L0,L1,O0,O1,X) { uint i0=(P)&15u,i1=((P)>>4)&15u,i2=((P)>>8)&15u,i3=((P)>>12)&15u; \
            O0 += float(L0[i0])*float(X.x)+float(L0[i1])*float(X.y)+float(L0[i2])*float(X.z)+float(L0[i3])*float(X.w); \
            O1 += float(L1[i0])*float(X.x)+float(L1[i1])*float(X.y)+float(L1[i2])*float(X.z)+float(L1[i3])*float(X.w); }
        A4(gp,gl0,gl1,ga0,ga1,x0); A4(gp>>16,gl0,gl1,ga0,ga1,x1);
        A4(up,ul0,ul1,ua0,ua1,x0); A4(up>>16,ul0,ul1,ua0,ua1,x1);
        #undef A4
    }
    ga0 = simd_sum(ga0)*float(E.gate_scale[2*g]); ga1 = simd_sum(ga1)*float(E.gate_scale[2*g+1]);
    ua0 = simd_sum(ua0)*float(E.up_scale[2*g]);   ua1 = simd_sum(ua1)*float(E.up_scale[2*g+1]);
    if (lane == 0) {
        h_out[ki*Q4_INTER + 2*g]   = half((ga0/(1.0f+exp(-ga0)))*ua0);
        h_out[ki*Q4_INTER + 2*g+1] = half((ga1/(1.0f+exp(-ga1)))*ua1);
    }
}

kernel void moe_2x16_down_reduce(
    device const Expert2x16GPU *experts [[buffer(0)]],
    device const uint  *slots [[buffer(1)]],
    device const float *wts   [[buffer(2)]],
    device const half  *h_in  [[buffer(3)]],
    device float       *y_out [[buffer(4)]],
    constant uint      &K     [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    float t0=0, t1=0;
    for (uint ki = 0; ki < K; ki++) {
        device const Expert2x16GPU &E = experts[slots[ki]];
        threadgroup half dl0[16], dl1[16];
        if (lane < 16) { dl0[lane]=E.down_lut0[lane]; dl1[lane]=E.down_lut1[lane]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device const uint *dr = (device const uint *)(E.down_idx + g * 256u);
        device const half4 *h4 = (device const half4 *)(h_in + ki * Q4_INTER);
        float a0=0, a1=0;
        for (uint w = lane; w < 64; w += 32) {
            uint dp = dr[w]; half4 v0 = h4[2*w], v1 = h4[2*w+1];
            uint i0=dp&15u,i1=(dp>>4)&15u,i2=(dp>>8)&15u,i3=(dp>>12)&15u;
            a0 += float(dl0[i0])*float(v0.x)+float(dl0[i1])*float(v0.y)+float(dl0[i2])*float(v0.z)+float(dl0[i3])*float(v0.w);
            a1 += float(dl1[i0])*float(v0.x)+float(dl1[i1])*float(v0.y)+float(dl1[i2])*float(v0.z)+float(dl1[i3])*float(v0.w);
            dp >>= 16; i0=dp&15u; i1=(dp>>4)&15u; i2=(dp>>8)&15u; i3=(dp>>12)&15u;
            a0 += float(dl0[i0])*float(v1.x)+float(dl0[i1])*float(v1.y)+float(dl0[i2])*float(v1.z)+float(dl0[i3])*float(v1.w);
            a1 += float(dl1[i0])*float(v1.x)+float(dl1[i1])*float(v1.y)+float(dl1[i2])*float(v1.z)+float(dl1[i3])*float(v1.w);
        }
        float rw = wts[ki];
        t0 += simd_sum(a0)*float(E.down_scale[2*g])*rw;
        t1 += simd_sum(a1)*float(E.down_scale[2*g+1])*rw;
    }
    if (lane == 0) { y_out[2*g] = t0; y_out[2*g+1] = t1; }
}

kernel void moe_2x16_pf_gate_up(
    device const Expert2x16GPU *chunk_exp [[buffer(0)]],
    device const half *x_batch [[buffer(1)]],
    device half       *h_batch [[buffer(2)]],
    constant uint     &M       [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint g = tgid.x, ei = tgid.y;
    device const Expert2x16GPU &E = chunk_exp[ei];
    threadgroup half gl0[16], gl1[16], ul0[16], ul1[16];
    if (lane < 16) { gl0[lane]=E.gate_lut0[lane]; gl1[lane]=E.gate_lut1[lane]; ul0[lane]=E.up_lut0[lane]; ul1[lane]=E.up_lut1[lane]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const uint *gr = (device const uint *)(E.gate_idx + g * 1024u);
    device const uint *ur = (device const uint *)(E.up_idx   + g * 1024u);
    half ga0[16], ga1[16], ua0[16], ua1[16];
    for (uint m = 0; m < M; m++) { ga0[m]=0; ga1[m]=0; ua0[m]=0; ua1[m]=0; }
    for (uint w = lane; w < 256; w += 32) {
        uint gp = gr[w], up = ur[w], gp2 = gp>>16, up2 = up>>16;
        half4 g0a(gl0[gp&15u],gl0[(gp>>4)&15u],gl0[(gp>>8)&15u],gl0[(gp>>12)&15u]);
        half4 g1a(gl1[gp&15u],gl1[(gp>>4)&15u],gl1[(gp>>8)&15u],gl1[(gp>>12)&15u]);
        half4 u0a(ul0[up&15u],ul0[(up>>4)&15u],ul0[(up>>8)&15u],ul0[(up>>12)&15u]);
        half4 u1a(ul1[up&15u],ul1[(up>>4)&15u],ul1[(up>>8)&15u],ul1[(up>>12)&15u]);
        half4 g0b(gl0[gp2&15u],gl0[(gp2>>4)&15u],gl0[(gp2>>8)&15u],gl0[(gp2>>12)&15u]);
        half4 g1b(gl1[gp2&15u],gl1[(gp2>>4)&15u],gl1[(gp2>>8)&15u],gl1[(gp2>>12)&15u]);
        half4 u0b(ul0[up2&15u],ul0[(up2>>4)&15u],ul0[(up2>>8)&15u],ul0[(up2>>12)&15u]);
        half4 u1b(ul1[up2&15u],ul1[(up2>>4)&15u],ul1[(up2>>8)&15u],ul1[(up2>>12)&15u]);
        for (uint m = 0; m < M; m++) {
            device const half4 *x4 = (device const half4 *)(x_batch + m * Q4_HIDDEN);
            half4 x0 = x4[2*w], x1 = x4[2*w+1];
            ga0[m] += dot(g0a,x0)+dot(g0b,x1); ga1[m] += dot(g1a,x0)+dot(g1b,x1);
            ua0[m] += dot(u0a,x0)+dot(u0b,x1); ua1[m] += dot(u1a,x0)+dot(u1b,x1);
        }
    }
    float gs0=float(E.gate_scale[2*g]), gs1=float(E.gate_scale[2*g+1]), us0=float(E.up_scale[2*g]), us1=float(E.up_scale[2*g+1]);
    for (uint m = 0; m < M; m++) {
        float g0=simd_sum(float(ga0[m]))*gs0, g1=simd_sum(float(ga1[m]))*gs1;
        float u0=simd_sum(float(ua0[m]))*us0, u1=simd_sum(float(ua1[m]))*us1;
        if (lane == 0) {
            uint b = (ei*M + m)*Q4_INTER;
            h_batch[b + 2*g]   = half((g0/(1.0f+exp(-g0)))*u0);
            h_batch[b + 2*g+1] = half((g1/(1.0f+exp(-g1)))*u1);
        }
    }
}

kernel void moe_2x16_pf_down(
    device const Expert2x16GPU *chunk_exp [[buffer(0)]],
    device const half *h_batch [[buffer(1)]],
    device half       *y_batch [[buffer(2)]],
    constant uint     &M       [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint g = tgid.x, ei = tgid.y;
    device const Expert2x16GPU &E = chunk_exp[ei];
    threadgroup half dl0[16], dl1[16];
    if (lane < 16) { dl0[lane]=E.down_lut0[lane]; dl1[lane]=E.down_lut1[lane]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const uint *dr = (device const uint *)(E.down_idx + g * 256u);
    half a0[16], a1[16];
    for (uint m = 0; m < M; m++) { a0[m]=0; a1[m]=0; }
    for (uint w = lane; w < 64; w += 32) {
        uint dp = dr[w], dp2 = dp>>16;
        half4 d0a(dl0[dp&15u],dl0[(dp>>4)&15u],dl0[(dp>>8)&15u],dl0[(dp>>12)&15u]);
        half4 d1a(dl1[dp&15u],dl1[(dp>>4)&15u],dl1[(dp>>8)&15u],dl1[(dp>>12)&15u]);
        half4 d0b(dl0[dp2&15u],dl0[(dp2>>4)&15u],dl0[(dp2>>8)&15u],dl0[(dp2>>12)&15u]);
        half4 d1b(dl1[dp2&15u],dl1[(dp2>>4)&15u],dl1[(dp2>>8)&15u],dl1[(dp2>>12)&15u]);
        for (uint m = 0; m < M; m++) {
            device const half4 *h4 = (device const half4 *)(h_batch + (ei*M + m)*Q4_INTER);
            half4 v0 = h4[2*w], v1 = h4[2*w+1];
            a0[m] += dot(d0a,v0)+dot(d0b,v1); a1[m] += dot(d1a,v0)+dot(d1b,v1);
        }
    }
    float ds0=float(E.down_scale[2*g]), ds1=float(E.down_scale[2*g+1]);
    for (uint m = 0; m < M; m++) {
        float y0=simd_sum(float(a0[m]))*ds0, y1=simd_sum(float(a1[m]))*ds1;
        if (lane == 0) { uint b=(ei*M+m)*Q4_HIDDEN; y_batch[b+2*g]=half(y0); y_batch[b+2*g+1]=half(y1); }
    }
}

kernel void qsa_indexer_score(
    device const half *q_idx [[buffer(0)]], device const half *k_blk [[buffer(1)]],
    device float *scores [[buffer(2)]], constant uint &n_blocks [[buffer(3)]],
    uint blk [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    if (blk >= n_blocks) return;
    half4 kv = ((device const half4 *)(k_blk + blk * QSA_IDX_D))[lane];
    float sum_h = 0.0f;
    for (uint h = 0; h < QSA_IDX_Q_H; h++) {
        half4 qv = ((device const half4 *)(q_idx + h * QSA_IDX_D))[lane];
        sum_h += max(simd_sum(dot(float4(qv), float4(kv))), 0.0f);
    }
    if (lane == 0) scores[blk] = sum_h * (1.0f / sqrt(float(QSA_IDX_D)));
}

kernel void qsa_topk_select(
    device const float *scores [[buffer(0)]], device uint *top_blks [[buffer(1)]],
    constant uint &n_blocks [[buffer(2)]], uint tid [[thread_position_in_grid]])
{
    if (tid >= QSA_TOP_BLOCKS) return;
    float bv = -1e30f; uint bi = tid;
    for (uint i = tid; i < n_blocks; i += QSA_TOP_BLOCKS) { if (scores[i] > bv) { bv = scores[i]; bi = i; } }
    top_blks[tid] = bi;
}

kernel void qsa_sparse_attn_kv8(
    device const half *q_in [[buffer(0)]],
    device const char *kc [[buffer(1)]], device const half *ks_b [[buffer(2)]],
    device const char *vc [[buffer(3)]], device const half *vs_b [[buffer(4)]],
    device const uint *top_blks [[buffer(5)]], device half *o_out [[buffer(6)]],
    uint qh [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint kvh = qh / 8u;
    device const half4 *q4 = (device const half4 *)(q_in + qh * QSA_HEAD_DIM);
    float4 q0 = float4(q4[lane*2]), q1 = float4(q4[lane*2+1]);
    float m_i = -1e30f, l_i = 0.0f; float4 acc0(0), acc1(0);
    for (uint bi = sg * 64u; bi < (sg + 1u) * 64u; bi++) {
        uint tb = top_blks[bi] * QSA_BLOCK_SZ;
        for (uint dt = 0; dt < QSA_BLOCK_SZ; dt++) {
            uint pos = tb + dt;
            size_t off = ((size_t)pos * QSA_KV_HEADS + kvh) * QSA_HEAD_DIM;
            float ks = float(ks_b[(size_t)pos * QSA_KV_HEADS + kvh]);
            float vs = float(vs_b[(size_t)pos * QSA_KV_HEADS + kvh]);
            device const char4 *k4 = (device const char4 *)(kc + off);
            float s = simd_sum(dot(q0, float4(k4[lane*2])*ks) + dot(q1, float4(k4[lane*2+1])*ks)) * (1.0f/16.0f);
            float mn = max(m_i, s), al = exp(m_i - mn), p = exp(s - mn);
            device const char4 *v4 = (device const char4 *)(vc + off);
            acc0 = acc0*al + (float4(v4[lane*2])*vs)*p;
            acc1 = acc1*al + (float4(v4[lane*2+1])*vs)*p;
            l_i = l_i*al + p; m_i = mn;
        }
    }
    threadgroup float tg_m[8], tg_l[8], tg_o[8 * QSA_HEAD_DIM];
    if (lane == 0) { tg_m[sg] = m_i; tg_l[sg] = l_i; }
    uint bo = sg * QSA_HEAD_DIM + lane * 8u;
    tg_o[bo+0]=acc0.x; tg_o[bo+1]=acc0.y; tg_o[bo+2]=acc0.z; tg_o[bo+3]=acc0.w;
    tg_o[bo+4]=acc1.x; tg_o[bo+5]=acc1.y; tg_o[bo+6]=acc1.z; tg_o[bo+7]=acc1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gm = tg_m[0]; for (uint s=1;s<8;s++) gm = max(gm, tg_m[s]);
        float gl = 0; float4 o0(0), o1(0);
        for (uint s=0;s<8;s++) {
            float w = exp(tg_m[s]-gm); gl += tg_l[s]*w;
            uint b = s*QSA_HEAD_DIM + lane*8u;
            o0 += float4(tg_o[b],tg_o[b+1],tg_o[b+2],tg_o[b+3])*w;
            o1 += float4(tg_o[b+4],tg_o[b+5],tg_o[b+6],tg_o[b+7])*w;
        }
        float inv = 1.0f/(gl+1e-12f);
        device half4 *out4 = (device half4 *)(o_out + qh * QSA_HEAD_DIM);
        out4[lane*2] = half4(o0*inv); out4[lane*2+1] = half4(o1*inv);
    }
}

kernel void gdn_decode_step(
    device float *state [[buffer(0)]], device const half *qi [[buffer(1)]],
    device const half *ki [[buffer(2)]], device const half *vi [[buffer(3)]],
    device const float *dec [[buffer(4)]], device const float *bet [[buffer(5)]],
    device half *yo [[buffer(6)]],
    uint vh [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint kh = vh / 2u;
    device float *S = state + (size_t)vh * 128u * 128u;
    float4 kv = float4(((device const half4 *)(ki + kh*128u))[lane]);
    float4 qv = float4(((device const half4 *)(qi + kh*128u))[lane]);
    float gd = dec[vh], bv = bet[vh];
    for (uint dr = 0; dr < 32; dr++) {
        uint r = sg*32u + dr;
        device float4 *sr = (device float4 *)(S + r*128u);
        float4 sv = sr[lane] * gd;
        float delta = bv * (float(vi[vh*128u + r]) - simd_sum(dot(sv, kv)));
        sv = fma(kv, float4(delta), sv);
        sr[lane] = sv;
        float yr = simd_sum(dot(sv, qv));
        if (lane == 0) yo[vh*128u + r] = half(yr);
    }
}

kernel void dense_lut4_gemv(
    device const uchar *w_idx [[buffer(0)]], device const half *lut [[buffer(1)]],
    device const half *sc_b [[buffer(2)]], device const half *x_in [[buffer(3)]],
    device half *y_out [[buffer(4)]], constant uint &Cin [[buffer(5)]], constant uint &T [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half L[16];
    if (lane < 16) L[lane] = lut[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint nu = Cin / 8u;
    device const uint *wr = (device const uint *)(w_idx + (size_t)row * (Cin/2u));
    float acc[4] = {0,0,0,0};
    for (uint w = lane; w < nu; w += 32) {
        uint p = wr[w], p2 = p>>16;
        half4 w0(L[p&15u],L[(p>>4)&15u],L[(p>>8)&15u],L[(p>>12)&15u]);
        half4 w1(L[p2&15u],L[(p2>>4)&15u],L[(p2>>8)&15u],L[(p2>>12)&15u]);
        for (uint t = 0; t < T; t++) {
            device const half4 *x4 = (device const half4 *)(x_in + t*Cin);
            acc[t] += dot(float4(w0), float4(x4[2*w])) + dot(float4(w1), float4(x4[2*w+1]));
        }
    }
    float sc = float(sc_b[row]);
    for (uint t = 0; t < T; t++) {
        float v = simd_sum(acc[t]) * sc;
        if (lane == 0) y_out[t*2048u + (row & 2047u)] = half(v);
    }
}
)";

static void fill_expert(Expert2x16 *e, uint64_t seed) {
    memset(e, 0, sizeof(*e));
    uint64_t rng = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (int i = 0; i < 16; i++) {
        float v0 = ((float)i - 7.5f) / 7.5f, v1 = ((float)((i*7+3)&15) - 7.5f) / 7.5f;
        e->gate_lut0[i]=(__fp16)v0; e->gate_lut1[i]=(__fp16)v1;
        e->up_lut0[i]=(__fp16)(v0*0.9f); e->up_lut1[i]=(__fp16)(v1*0.9f);
        e->down_lut0[i]=(__fp16)(v0*0.8f); e->down_lut1[i]=(__fp16)(v1*0.8f);
    }
    for (int i = 0; i < Q4_INTER; i++) { e->gate_scale[i]=(__fp16)0.025f; e->up_scale[i]=(__fp16)0.025f; }
    for (int i = 0; i < Q4_HIDDEN; i++) e->down_scale[i]=(__fp16)0.025f;
    uint64_t *p = (uint64_t *)e->gate_idx;
    for (size_t i = 0; i < (3 * IDX_BYTES_MAT) / 8; i++) p[i] = xorshift64(&rng);
}

static void build_zipf_cdf(float *cdf, int n, float alpha) {
    double s = 0; for (int i=0;i<n;i++) { s += 1.0/pow((double)(i+1), alpha); cdf[i]=(float)s; }
    for (int i=0;i<n;i++) cdf[i] /= (float)s;
}
static int sample_zipf(const float *cdf, int n, uint64_t *rng) {
    float u = (float)(xorshift64(rng) >> 40) / (float)(1ULL << 24);
    int lo=0, hi=n-1; while (lo<hi) { int m=(lo+hi)>>1; if (cdf[m]<u) lo=m+1; else hi=m; } return lo;
}
typedef struct { int cap; int *eid; uint64_t *ts; uint64_t clk; } LayerLRU;
static void lru_init(LayerLRU *c, int cap) {
    c->cap=cap; c->eid=malloc(sizeof(int)*(size_t)(cap>0?cap:1)); c->ts=calloc((size_t)(cap>0?cap:1),8); c->clk=0;
    for (int i=0;i<cap;i++) c->eid[i]=-1;
}
static int lru_access(LayerLRU *c, int e, int *sl) {
    if (c->cap==0) { *sl=0; return 0; }
    c->clk++;
    for (int i=0;i<c->cap;i++) if (c->eid[i]==e) { c->ts[i]=c->clk; *sl=i; return 1; }
    int v=0; uint64_t best=UINT64_MAX;
    for (int i=0;i<c->cap;i++) { if (c->eid[i]<0) { v=i; break; } if (c->ts[i]<best) { best=c->ts[i]; v=i; } }
    c->eid[v]=e; c->ts[v]=c->clk; *sl=v; return 0;
}

void qwen4_run_ios_benchmark(Qwen4LogCallback log_cb) {
    @autoreleasepool {
        g_log_cb = log_cb;
        g_full_log = [NSMutableString new];

        char hw_model[64] = {0}; size_t hw_sz = sizeof(hw_model);
        sysctlbyname("hw.machine", hw_model, &hw_sz, NULL, 0);
        uint64_t mem_bytes = 0; size_t msz = sizeof(mem_bytes);
        sysctlbyname("hw.memsize", &mem_bytes, &msz, NULL, 0);
        int ncpu = 0; size_t csz = sizeof(ncpu);
        sysctlbyname("hw.ncpu", &ncpu, &csz, NULL, 0);

        MemStat m0 = get_mem();
        blog("=====================================================================");
        blog(" Qwen4-35B-A3B iOS A20 Pro Micro-Benchmark (Zero CoreAI / Zero aned)");
        blog("=====================================================================");
        blog("Device: %s | RAM: %.2f GiB | CPUs: %d", hw_model, (double)mem_bytes/(1024.0*1024.0*1024.0), ncpu);
        blog("App Mem Budget: phys_footprint=%.1f MB | available=%.1f MB | limit=%.2f GiB",
             m0.fp_mb, m0.avail_mb, (m0.fp_mb + m0.avail_mb) / 1024.0);

        // Check free disk space before creating temp MoE file
        NSString *tmpDir = NSTemporaryDirectory();
        NSDictionary *fsAttr = [[NSFileManager defaultManager] attributesOfFileSystemForPath:tmpDir error:nil];
        double free_gb = [fsAttr[NSFileSystemFreeSize] doubleValue] / 1e9;
        blog("Storage free: %.1f GB", free_gb);

        int num_experts = (free_gb >= 25.0) ? 10240 : 2560; // Full 8.39 GB if >=25 GB free!
        int num_layers_in_file = num_experts / Q4_EXPERTS_PER_L;
        NSString *nsPath = [tmpDir stringByAppendingPathComponent:@"qwen4_moe_2x16_ios.bin"];
        const char *file_path = nsPath.UTF8String;
        unlink(file_path);

        // Create backing file with F_NOCACHE so it starts 100% cold on NAND
        {
            blog("\n[NAND] Creating %d experts (%dL, %.2f GB) with F_NOCACHE...",
                 num_experts, num_layers_in_file, (double)num_experts * EXPERT_ALIGN_SZ / 1e9);
            int fd = open(file_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
            if (fd < 0) { blog("ERROR: open write failed"); return; }
            fcntl(fd, F_NOCACHE, 1);
            const int batch = 32; // 26.2 MB sequential writes
            Expert2x16 *buf = aligned_alloc(16384, (size_t)batch * EXPERT_ALIGN_SZ);
            fill_expert(&buf[0], 42);
            for (int b = 1; b < batch; b++) { memcpy(&buf[b], &buf[0], EXPERT_ALIGN_SZ); buf[b].gate_idx[0] ^= (uint8_t)b; }
            double t0 = now_ms();
            int written = 0;
            while (written < num_experts) {
                int n = (num_experts - written < batch) ? (num_experts - written) : batch;
                for (int b = 0; b < n; b++) buf[b].gate_idx[1] = (uint8_t)((written + b) & 0xFF);
                ssize_t bytes = (ssize_t)n * EXPERT_ALIGN_SZ;
                if (write(fd, buf, bytes) != bytes) { blog("ERROR: write failed"); free(buf); close(fd); unlink(file_path); return; }
                written += n;
            }
            fsync(fd); close(fd); free(buf);
            double dt = now_ms() - t0;
            blog("[NAND] Wrote %.2f GB in %.0f ms (%.2f GB/s)",
                 (double)num_experts * EXPERT_ALIGN_SZ / 1e9, dt, ((double)num_experts * EXPERT_ALIGN_SZ / 1e9)/(dt/1e3));
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        blog("[Metal] %s | maxWorkingSet=%.2f GiB", dev.name.UTF8String, (double)dev.recommendedMaxWorkingSetSize/(1024.0*1024.0*1024.0));
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kAllMetal options:nil error:&err];
        if (!lib) { blog("Metal err: %s", err.localizedDescription.UTF8String); unlink(file_path); return; }
        id<MTLComputePipelineState> psoGU   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_2x16_gate_up"] error:&err];
        id<MTLComputePipelineState> psoDn   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_2x16_down_reduce"] error:&err];
        id<MTLComputePipelineState> psoPfGU = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_2x16_pf_gate_up"] error:&err];
        id<MTLComputePipelineState> psoPfDn = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_2x16_pf_down"] error:&err];
        id<MTLComputePipelineState> psoIdx  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_indexer_score"] error:&err];
        id<MTLComputePipelineState> psoTopK = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_topk_select"] error:&err];
        id<MTLComputePipelineState> psoQsa  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_sparse_attn_kv8"] error:&err];
        id<MTLComputePipelineState> psoGdn  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_decode_step"] error:&err];
        id<MTLComputePipelineState> psoDns  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"dense_lut4_gemv"] error:&err];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        dispatch_queue_t q_conc = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        float x_f32[Q4_HIDDEN]; __fp16 x_f16[Q4_HIDDEN];
        for (int i = 0; i < Q4_HIDDEN; i++) { x_f16[i] = (__fp16)(sinf((float)i * 0.17f) * 0.5f); x_f32[i] = (float)x_f16[i]; }
        const __fp16 *x_f16_ptr = x_f16;

        id<MTLBuffer> bX   = [dev newBufferWithBytes:x_f16 length:sizeof(x_f16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH   = [dev newBufferWithLength:sizeof(__fp16)*Q4_INTER*32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY   = [dev newBufferWithLength:sizeof(float)*Q4_HIDDEN options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts = [dev newBufferWithLength:sizeof(float)*32 options:MTLResourceStorageModeShared];
        for (int k = 0; k < 32; k++) ((float *)bWts.contents)[k] = 1.0f / Q4_TOP_K;

        // -------------------------------------------------------------------
        // TEST 1: Parity (FP32 Ref vs A20 NEON vqtbl2q_u8 vs A20 Metal)
        // -------------------------------------------------------------------
        blog("\n--- TEST 1: Parity (2x16 + pcs: FP32 vs A20 NEON vs A20 Metal) ---");
        {
            Expert2x16 *e0 = aligned_alloc(16384, EXPERT_ALIGN_SZ); fill_expert(e0, 12345);
            float yr[Q4_HIDDEN], yn[Q4_HIDDEN];
            expert_2x16_ref(e0, x_f32, yr); expert_2x16_neon(e0, x_f16, yn);
            id<MTLBuffer> bE1 = [dev newBufferWithBytes:e0 length:EXPERT_ALIGN_SZ options:MTLResourceStorageModeShared];
            uint32_t s0[1] = {0}; float w0[1] = {1.0f};
            id<MTLBuffer> bS0 = [dev newBufferWithBytes:s0 length:4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW0 = [dev newBufferWithBytes:w0 length:4 options:MTLResourceStorageModeShared];
            uint32_t K = 1;
            id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoGU]; [enc setBuffer:bE1 offset:0 atIndex:0]; [enc setBuffer:bS0 offset:0 atIndex:1];
            [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc setComputePipelineState:psoDn]; [enc setBuffer:bE1 offset:0 atIndex:0]; [enc setBuffer:bS0 offset:0 atIndex:1];
            [enc setBuffer:bW0 offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3]; [enc setBuffer:bY offset:0 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const float *yg = (const float *)bY.contents;
            float en=0, eg=0;
            for (int i=0;i<Q4_HIDDEN;i++) { en=fmaxf(en,fabsf(yn[i]-yr[i])); eg=fmaxf(eg,fabsf(yg[i]-yr[i])); }
            blog("  NEON err=%.6f | Metal err=%.6f [%s]", en, eg, (en<1e-3f && eg<1e-3f) ? "PASS" : "FAIL");
            free(e0);
        }

        // -------------------------------------------------------------------
        // TEST 2: Clean-mmap NEON vqtbl2q_u8 + Real iOS phys_footprint Check!
        // -------------------------------------------------------------------
        blog("\n--- TEST 2: Clean-mmap NEON vqtbl2q_u8 + Real iOS phys_footprint ---");
        {
            MemStat mb = get_mem();
            int fd_m = open(file_path, O_RDONLY);
            size_t mlen = (size_t)num_experts * EXPERT_ALIGN_SZ;
            const Expert2x16 *mapped = mmap(NULL, mlen, PROT_READ, MAP_PRIVATE, fd_m, 0);
            MemStat ma = get_mem();
            float y_acc[Q4_TOP_K * Q4_HIDDEN]; float *yp = y_acc;
            // Cold first-touch pass (320 experts across all 40 layers)
            double t_cold = now_ms();
            for (int l = 0; l < Q4_LAYERS; l++) {
                int base = (l % num_layers_in_file) * Q4_EXPERTS_PER_L;
                dispatch_apply(Q4_TOP_K, q_conc, ^(size_t k) { expert_2x16_neon(&mapped[base+(int)k], x_f16_ptr, yp + k*Q4_HIDDEN); });
            }
            double dt_cold = now_ms() - t_cold;
            MemStat mt = get_mem();
            // Warm second pass (same 320 experts now in iOS clean page cache!)
            double t_warm = now_ms();
            for (int l = 0; l < Q4_LAYERS; l++) {
                int base = (l % num_layers_in_file) * Q4_EXPERTS_PER_L;
                dispatch_apply(Q4_TOP_K, q_conc, ^(size_t k) { expert_2x16_neon(&mapped[base+(int)k], x_f16_ptr, yp + k*Q4_HIDDEN); });
            }
            double dt_warm = now_ms() - t_warm;
            blog("  phys_footprint: before=%.1f -> after_mmap=%.1f -> after_320E=%.1f MB (delta=%.1f MB for %.2f GiB mmap!)",
                 mb.fp_mb, ma.fp_mb, mt.fp_mb, mt.fp_mb - mb.fp_mb, (double)mlen/(1024.0*1024.0*1024.0));
            blog("  os_proc_available_memory: before=%.1f -> after_320E=%.1f MB", mb.avail_mb, mt.avail_mb);
            blog("  NEON par-8 COLD-mmap (262 MB): %.2f ms/tok (%.2f GB/s)", dt_cold, (262.144e6/1e9)/(dt_cold/1e3));
            blog("  NEON par-8 WARM-mmap (262 MB): %.2f ms/tok (%.2f GB/s, %.1f tok/s)", dt_warm, (262.144e6/1e9)/(dt_warm/1e3), 1000.0/dt_warm);
            munmap((void *)mapped, mlen); close(fd_m);
        }

        // -------------------------------------------------------------------
        // TEST 3 & 4: Real 3.0 GB Wired Metal GPU Slot Bank + Overlapped Decode Sweep
        //             (Checks real iOS wired footprint + 0%/25%/38% NAND decode!)
        // -------------------------------------------------------------------
        blog("\n--- TEST 3: Real 3.0 GB Wired Metal GPU Hot-Expert Bank (A20 Pro) ---");
        // 3,750 experts x 800 KiB = 3,072 MB (2.86 GiB) wired Metal buffer!
        // Respects safe ~5.0 GB total app budget (leaves >2 GB free headroom!).
        const int gpu_pool_n = (num_experts >= 3750) ? 3750 : 1024;
        MemStat mg0 = get_mem();
        id<MTLBuffer> bPool = [dev newBufferWithLength:(size_t)gpu_pool_n * EXPERT_ALIGN_SZ options:MTLResourceStorageModeShared];
        if (!bPool) { blog("ERROR: failed to alloc %d-expert Metal pool", gpu_pool_n); unlink(file_path); return; }
        {
            int fd_r = open(file_path, O_RDONLY);
            fcntl(fd_r, F_NOCACHE, 1);
            // Populate in 32-expert chunks
            size_t total_b = (size_t)gpu_pool_n * EXPERT_ALIGN_SZ;
            size_t done = 0;
            while (done < total_b) {
                size_t step = (total_b - done > 32u * EXPERT_ALIGN_SZ) ? (32u * EXPERT_ALIGN_SZ) : (total_b - done);
                pread(fd_r, (uint8_t *)bPool.contents + done, step, (off_t)done);
                done += step;
            }
            close(fd_r);
        }
        MemStat mg1 = get_mem();
        blog("  Wired GPU Bank (%dE = %.2f GB): phys_footprint %.1f -> %.1f MB | avail %.1f -> %.1f MB",
             gpu_pool_n, (double)gpu_pool_n * EXPERT_ALIGN_SZ / 1e9, mg0.fp_mb, mg1.fp_mb, mg0.avail_mb, mg1.avail_mb);

        // Resident T=1 (8E/L) and T=4 MTP (24E/L) Metal GPU benchmark
        {
            id<MTLBuffer> bS8[Q4_LAYERS], bS24[Q4_LAYERS];
            for (int l=0; l<Q4_LAYERS; l++) {
                uint32_t s8[8], s24[24];
                for (int k=0;k<8;k++)  s8[k]  = (uint32_t)((l*93 + k*17) % gpu_pool_n);
                for (int k=0;k<24;k++) s24[k] = (uint32_t)((l*93 + k*17) % gpu_pool_n);
                bS8[l]  = [dev newBufferWithBytes:s8  length:sizeof(s8)  options:MTLResourceStorageModeShared];
                bS24[l] = [dev newBufferWithBytes:s24 length:sizeof(s24) options:MTLResourceStorageModeShared];
            }
            for (int mode = 0; mode < 2; mode++) {
                uint32_t K = (mode == 0) ? 8 : 24;
                id<MTLBuffer> __strong *sl = (mode == 0) ? bS8 : bS24;
                double t0 = 0;
                for (int it = -2; it < 10; it++) {
                    if (it == 0) t0 = now_ms();
                    id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < Q4_LAYERS; l++) {
                        [enc setComputePipelineState:psoGU];
                        [enc setBuffer:bPool offset:0 atIndex:0]; [enc setBuffer:sl[l] offset:0 atIndex:1];
                        [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, K, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                        [enc setComputePipelineState:psoDn];
                        [enc setBuffer:bPool offset:0 atIndex:0]; [enc setBuffer:sl[l] offset:0 atIndex:1];
                        [enc setBuffer:bWts offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                        [enc setBuffer:bY offset:0 atIndex:4]; [enc setBytes:&K length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                double dt = (now_ms() - t0) / 10.0;
                double mb = (mode == 0) ? 262.144 : 786.432;
                blog("  Metal Resident %s (%.0f MB): %.2f ms/step | %.2f GB/s",
                     mode == 0 ? "T=1 (8E/L) " : "T=4 (24E/L)", mb, dt, (mb/1e3)/(dt/1e3));
            }
        }

        // TEST 4: REAL Overlapped Decode Sweep on iPhone NAND (0%, 25%, 38% = 3.2 GB, 100%)
        blog("\n--- TEST 4: REAL Overlapped GPU-Hit + NAND-Miss Decode Sweep (iPhone Duo) ---");
        {
            const int decode_steps = 20;
            float cdf[Q4_EXPERTS_PER_L]; build_zipf_cdf(cdf, Q4_EXPERTS_PER_L, 1.08f);
            int *trace_eids = malloc(sizeof(int) * (size_t)decode_steps * Q4_LAYERS * Q4_TOP_K);
            uint64_t rng = 0xCAFEBABE12345678ULL;
            for (int s=0;s<decode_steps;s++) for (int l=0;l<Q4_LAYERS;l++) {
                int pk[Q4_TOP_K];
                for (int k=0;k<Q4_TOP_K;k++) {
                    int e, d; do { e=sample_zipf(cdf,Q4_EXPERTS_PER_L,&rng); d=0; for(int j=0;j<k;j++) if(pk[j]==e) d=1; } while(d);
                    pk[k]=e; trace_eids[((size_t)s*Q4_LAYERS+l)*Q4_TOP_K+k]=e;
                }
            }
            Expert2x16 *stage_buf = aligned_alloc(16384, (size_t)Q4_TOP_K * EXPERT_ALIGN_SZ);
            float y_acc[Q4_TOP_K * Q4_HIDDEN]; float *yp = y_acc;
            id<MTLBuffer> bAllHS = [dev newBufferWithLength:sizeof(uint32_t)*Q4_LAYERS*Q4_TOP_K options:MTLResourceStorageModeShared];
            uint32_t *all_hs = (uint32_t *)bAllHS.contents;

            float fracs[4] = {0.00f, 0.25f, 0.38f, 1.00f};
            blog("  Cache%%  Wired   HitRate  NAND/tok | COLD NAND+NEON     | WARM OS+NEON");
            blog("  ------------------------------------------------------------------------");
            for (int fi = 0; fi < 4; fi++) {
                float cf = fracs[fi];
                int cap = (int)(Q4_EXPERTS_PER_L * cf + 0.5f);
                LayerLRU lrus[Q4_LAYERS];
                for (int l=0;l<Q4_LAYERS;l++) lru_init(&lrus[l], cap);
                for (int e=0;e<cap && e<Q4_EXPERTS_PER_L;e++) for (int l=0;l<Q4_LAYERS;l++) { int sl; lru_access(&lrus[l], e, &sl); }
                uint64_t wrng = 0x1122334455667788ULL;
                for (int s=0;s<150;s++) for (int l=0;l<Q4_LAYERS;l++) for (int k=0;k<Q4_TOP_K;k++) { int sl; lru_access(&lrus[l], sample_zipf(cdf,Q4_EXPERTS_PER_L,&wrng), &sl); }

                uint8_t *hits = malloc((size_t)decode_steps * Q4_LAYERS * Q4_TOP_K);
                int nh=0, nt=0;
                for (int s=0;s<decode_steps;s++) for (int l=0;l<Q4_LAYERS;l++) for (int k=0;k<Q4_TOP_K;k++) {
                    size_t ix = ((size_t)s*Q4_LAYERS+l)*Q4_TOP_K+k; int sl;
                    int h = lru_access(&lrus[l], trace_eids[ix], &sl);
                    hits[ix]=(uint8_t)h; nh+=h; nt++;
                }
                double hit_pct = 100.0 * nh / nt;
                double nand_mb = ((double)(nt - nh) / decode_steps) * EXPERT_ALIGN_SZ / 1e6;

                double res_ms[2] = {0, 0};
                for (int run = 0; run < 2; run++) {
                    int nocache = (run == 0);
                    int fd_io = open(file_path, O_RDONLY);
                    if (nocache) fcntl(fd_io, F_NOCACHE, 1);
                    id<MTLSharedEvent> evC2G = [dev newSharedEvent];
                    id<MTLSharedEvent> evG2C = [dev newSharedEvent];
                    dispatch_group_t grp = dispatch_group_create();
                    uint64_t ev_seq = 0;

                    double t0 = now_ms();
                    for (int s = 0; s < decode_steps; s++) {
                        int hit_cnt[Q4_LAYERS], miss_cnt[Q4_LAYERS], miss_ids[Q4_LAYERS][Q4_TOP_K];
                        int any_gpu = 0;
                        for (int l=0;l<Q4_LAYERS;l++) {
                            int hn=0, mn=0; uint32_t *hs = all_hs + l*Q4_TOP_K;
                            for (int k=0;k<Q4_TOP_K;k++) {
                                size_t ix=((size_t)s*Q4_LAYERS+l)*Q4_TOP_K+k; int e=trace_eids[ix];
                                if (hits[ix]) hs[hn++] = (uint32_t)((l*93 + e) % gpu_pool_n);
                                else miss_ids[l][mn++] = e;
                            }
                            hit_cnt[l]=hn; miss_cnt[l]=mn; if (hn>0) any_gpu=1;
                        }
                        if (any_gpu) {
                            id<MTLCommandBuffer> cbTok = [queue commandBuffer];
                            uint64_t bseq = ev_seq;
                            for (int l=0;l<Q4_LAYERS;l++) {
                                if (hit_cnt[l] == 0) continue;
                                uint64_t v = bseq + (uint64_t)(l + 1);
                                [cbTok encodeWaitForEvent:evC2G value:v];
                                uint32_t Kh = (uint32_t)hit_cnt[l];
                                id<MTLComputeCommandEncoder> enc = [cbTok computeCommandEncoder];
                                [enc setComputePipelineState:psoGU];
                                [enc setBuffer:bPool offset:0 atIndex:0];
                                [enc setBuffer:bAllHS offset:(size_t)l*Q4_TOP_K*4 atIndex:1];
                                [enc setBuffer:bX offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, Kh, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                                [enc setComputePipelineState:psoDn];
                                [enc setBuffer:bPool offset:0 atIndex:0];
                                [enc setBuffer:bAllHS offset:(size_t)l*Q4_TOP_K*4 atIndex:1];
                                [enc setBuffer:bWts offset:0 atIndex:2]; [enc setBuffer:bH offset:0 atIndex:3];
                                [enc setBuffer:bY offset:0 atIndex:4]; [enc setBytes:&Kh length:4 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                                [enc endEncoding];
                                [cbTok encodeSignalEvent:evG2C value:v];
                            }
                            [cbTok commit];
                            for (int l=0;l<Q4_LAYERS;l++) {
                                uint64_t v = bseq + (uint64_t)(l + 1);
                                if (hit_cnt[l] > 0) evC2G.signaledValue = v;
                                int mn = miss_cnt[l];
                                if (mn > 0) {
                                    int fl = l % num_layers_in_file;
                                    for (int m=0;m<mn;m++) {
                                        off_t off = (off_t)(fl*Q4_EXPERTS_PER_L + miss_ids[l][m]) * EXPERT_ALIGN_SZ;
                                        dispatch_group_async(grp, q_conc, ^{
                                            pread(fd_io, &stage_buf[m], EXPERT_ALIGN_SZ, off);
                                            expert_2x16_neon(&stage_buf[m], x_f16_ptr, yp + m*Q4_HIDDEN);
                                        });
                                    }
                                    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                                }
                                if (hit_cnt[l] > 0) { while (evG2C.signaledValue < v) {} }
                            }
                            ev_seq += Q4_LAYERS;
                        } else {
                            // 0% GPU cache: pure parallel pread + NEON (zero GPU event overhead!)
                            for (int l=0;l<Q4_LAYERS;l++) {
                                int fl = l % num_layers_in_file;
                                for (int m=0;m<miss_cnt[l];m++) {
                                    off_t off = (off_t)(fl*Q4_EXPERTS_PER_L + miss_ids[l][m]) * EXPERT_ALIGN_SZ;
                                    dispatch_group_async(grp, q_conc, ^{
                                        pread(fd_io, &stage_buf[m], EXPERT_ALIGN_SZ, off);
                                        expert_2x16_neon(&stage_buf[m], x_f16_ptr, yp + m*Q4_HIDDEN);
                                    });
                                }
                                dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                            }
                        }
                    }
                    res_ms[run] = (now_ms() - t0) / decode_steps;
                    close(fd_io);
                }
                blog("  %4.0f%%   %4.1fGB  %6.1f%%  %5.1fMB | %6.2f ms (%.1f GB/s) | %6.2f ms",
                     cf*100.0f, cf*8.39f, hit_pct, nand_mb,
                     res_ms[0], (nand_mb > 0.1) ? (nand_mb/1e3)/(res_ms[0]/1e3) : 0.0, res_ms[1]);
                free(hits);
                for (int l=0;l<Q4_LAYERS;l++) { free(lrus[l].eid); free(lrus[l].ts); }
            }
            free(trace_eids); free(stage_buf);
        }

        // Release 3.0 GB GPU pool before Prefill / QSA / Dense tests so peak stays < 4 GB!
        bPool = nil;

        // -------------------------------------------------------------------
        // TEST 5: REAL Overlapped Sequential NAND + Metal Prefill (T=128/256/512)
        // -------------------------------------------------------------------
        blog("\n--- TEST 5: REAL Overlapped Sequential NAND + Metal Prefill (F_NOCACHE) ---");
        {
            const int chunk_e = 64;
            const size_t chunk_b = (size_t)chunk_e * EXPERT_ALIGN_SZ; // 52.43 MB
            id<MTLBuffer> bPing = [dev newBufferWithLength:chunk_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPong = [dev newBufferWithLength:chunk_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPfX  = [dev newBufferWithLength:sizeof(__fp16)*Q4_HIDDEN*16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPfH  = [dev newBufferWithLength:sizeof(__fp16)*Q4_INTER*16*chunk_e options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPfY  = [dev newBufferWithLength:sizeof(__fp16)*Q4_HIDDEN*16*chunk_e options:MTLResourceStorageModeShared];
            for (int m=0;m<16;m++) memcpy((__fp16 *)bPfX.contents + m*Q4_HIDDEN, x_f16, sizeof(x_f16));
            dispatch_queue_t q_io = dispatch_queue_create("qwen4.ios.pfio", DISPATCH_QUEUE_SERIAL);

            int pf_Ts[3] = {128, 256, 512};
            for (int ti = 0; ti < 3; ti++) {
                uint32_t T = (uint32_t)pf_Ts[ti];
                uint32_t M = (T * Q4_TOP_K) / Q4_EXPERTS_PER_L;
                int fd_pf = open(file_path, O_RDONLY); fcntl(fd_pf, F_NOCACHE, 1);
                int total_chunks = Q4_LAYERS * (Q4_EXPERTS_PER_L / chunk_e);
                double t0 = now_ms();
                pread(fd_pf, bPing.contents, chunk_b, 0);
                dispatch_group_t ig = dispatch_group_create();
                for (int ci = 0; ci < total_chunks; ci++) {
                    id<MTLBuffer> cur = ((ci&1)==0) ? bPing : bPong;
                    id<MTLBuffer> nxt = ((ci&1)==0) ? bPong : bPing;
                    if (ci + 1 < total_chunks) {
                        int nci = ci + 1;
                        int nl = (nci / 4) % num_layers_in_file, nc = nci % 4;
                        off_t off = (off_t)(nl*Q4_EXPERTS_PER_L + nc*chunk_e) * EXPERT_ALIGN_SZ;
                        void *dst = nxt.contents;
                        dispatch_group_async(ig, q_io, ^{ pread(fd_pf, dst, chunk_b, off); });
                    }
                    id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoPfGU];
                    [enc setBuffer:cur offset:0 atIndex:0]; [enc setBuffer:bPfX offset:0 atIndex:1];
                    [enc setBuffer:bPfH offset:0 atIndex:2]; [enc setBytes:&M length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_INTER/2, chunk_e, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    [enc setComputePipelineState:psoPfDn];
                    [enc setBuffer:cur offset:0 atIndex:0]; [enc setBuffer:bPfH offset:0 atIndex:1];
                    [enc setBuffer:bPfY offset:0 atIndex:2]; [enc setBytes:&M length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN/2, chunk_e, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    dispatch_group_wait(ig, DISPATCH_TIME_FOREVER);
                }
                double dt = now_ms() - t0;
                close(fd_pf);
                blog("  T=%3u (M=%2u): %.0f ms (8.39 GB) -> %.2f GB/s | MoE prefill = %.1f tok/s",
                     T, M, dt, (8.388608)/(dt/1e3), (double)T/(dt/1e3));
            }
        }

        // -------------------------------------------------------------------
        // TEST 6: Engram / PLE Layer-1 Random 16 x 4 KiB NAND Fetch
        // -------------------------------------------------------------------
        blog("\n--- TEST 6: Engram / PLE Layer-1 Lookup (16 x 4 KiB random NAND, F_NOCACHE) ---");
        {
            const size_t pg = 4096;
            uint64_t total_pgs = ((uint64_t)num_experts * EXPERT_ALIGN_SZ) / pg;
            uint8_t *pbuf = aligned_alloc(16384, 16 * pg);
            int iters = 150;
            for (int mode = 0; mode < 2; mode++) {
                int fd_p = open(file_path, O_RDONLY); fcntl(fd_p, F_NOCACHE, 1);
                dispatch_group_t grp = dispatch_group_create();
                uint64_t prng = 0xDEADBEEF00112233ULL;
                double t0 = now_ms();
                for (int it = 0; it < iters; it++) {
                    if (mode == 0) {
                        for (int r=0;r<16;r++) pread(fd_p, pbuf+r*pg, pg, (off_t)(xorshift64(&prng)%total_pgs)*pg);
                    } else {
                        for (int r=0;r<16;r++) {
                            off_t off = (off_t)(xorshift64(&prng)%total_pgs)*pg;
                            dispatch_group_async(grp, q_conc, ^{ pread(fd_p, pbuf+r*pg, pg, off); });
                        }
                        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                    }
                }
                double dt = (now_ms() - t0) / iters;
                close(fd_p);
                blog("  [F_NOCACHE %s] 16-row PLE: %.3f ms/tok (%.0f us/tok)",
                     mode == 0 ? "QD=1 serial " : "QD=16 async ", dt, dt * 1000.0);
            }
            free(pbuf);
        }

        // Clean up temp NAND file immediately!
        unlink(file_path);
        blog("\n[NAND] Unlinked temp file %s", file_path);

        // -------------------------------------------------------------------
        // TEST 7: QSA Sparse Attn (8K/24K/64K), 30L GDN FP32, & 2.284B Dense (A20 Pro GPU)
        // -------------------------------------------------------------------
        blog("\n--- TEST 7: QSA (10L kv8), GDN (30L FP32), & Full 2.284B Dense (A20 Pro GPU) ---");
        {
            // QSA up to 64K (single-layer cache = 67 MB kv8 + 4 MB idx keys -> cycled 10x)
            const uint32_t max_ctx = 65536, max_blks = max_ctx / QSA_BLOCK_SZ;
            id<MTLBuffer> bQI = [dev newBufferWithLength:sizeof(__fp16)*QSA_IDX_Q_H*QSA_IDX_D options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKB = [dev newBufferWithLength:(size_t)max_blks*QSA_IDX_D*sizeof(__fp16) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSc = [dev newBufferWithLength:(size_t)max_blks*sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bTB = [dev newBufferWithLength:(size_t)QSA_TOP_BLOCKS*sizeof(uint32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQ  = [dev newBufferWithLength:sizeof(__fp16)*QSA_Q_HEADS*QSA_HEAD_DIM options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKC = [dev newBufferWithLength:(size_t)max_ctx*QSA_KV_HEADS*QSA_HEAD_DIM options:MTLResourceStorageModeShared];
            id<MTLBuffer> bKS = [dev newBufferWithLength:(size_t)max_ctx*QSA_KV_HEADS*sizeof(__fp16) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bVC = [dev newBufferWithLength:(size_t)max_ctx*QSA_KV_HEADS*QSA_HEAD_DIM options:MTLResourceStorageModeShared];
            id<MTLBuffer> bVS = [dev newBufferWithLength:(size_t)max_ctx*QSA_KV_HEADS*sizeof(__fp16) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO  = [dev newBufferWithLength:sizeof(__fp16)*QSA_Q_HEADS*QSA_HEAD_DIM options:MTLResourceStorageModeShared];
            memset(bKC.contents, 17, bKC.length); memset(bVC.contents, 23, bVC.length);

            uint32_t ctxs[3] = {8192, 24576, 65536};
            for (int ci = 0; ci < 3; ci++) {
                uint32_t ctx = ctxs[ci], nb = ctx / QSA_BLOCK_SZ;
                double t0 = 0;
                for (int it = -3; it < 15; it++) {
                    if (it == 0) t0 = now_ms();
                    id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < QSA_LAYERS; l++) {
                        [enc setComputePipelineState:psoIdx];
                        [enc setBuffer:bQI offset:0 atIndex:0]; [enc setBuffer:bKB offset:0 atIndex:1];
                        [enc setBuffer:bSc offset:0 atIndex:2]; [enc setBytes:&nb length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                        [enc setComputePipelineState:psoTopK];
                        [enc setBuffer:bSc offset:0 atIndex:0]; [enc setBuffer:bTB offset:0 atIndex:1];
                        [enc setBytes:&nb length:4 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                        [enc setComputePipelineState:psoQsa];
                        [enc setBuffer:bQ offset:0 atIndex:0];
                        [enc setBuffer:bKC offset:0 atIndex:1]; [enc setBuffer:bKS offset:0 atIndex:2];
                        [enc setBuffer:bVC offset:0 atIndex:3]; [enc setBuffer:bVS offset:0 atIndex:4];
                        [enc setBuffer:bTB offset:0 atIndex:5]; [enc setBuffer:bO offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(QSA_Q_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                blog("  QSA 10L @ %2uK ctx (kv8=%.2f GB): %.3f ms/tok",
                     ctx/1024, (double)QSA_LAYERS*ctx*QSA_KV_HEADS*(2.0*QSA_HEAD_DIM+4.0)/1e9, (now_ms()-t0)/15.0);
            }
        }
        {
            size_t glb = (size_t)GDN_V_HEADS * GDN_D * GDN_D * sizeof(float);
            id<MTLBuffer> bS = [dev newBufferWithLength:glb * GDN_LAYERS options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQ = [dev newBufferWithLength:sizeof(__fp16)*GDN_K_HEADS*GDN_D options:MTLResourceStorageModeShared];
            id<MTLBuffer> bK = [dev newBufferWithLength:sizeof(__fp16)*GDN_K_HEADS*GDN_D options:MTLResourceStorageModeShared];
            id<MTLBuffer> bV = [dev newBufferWithLength:sizeof(__fp16)*GDN_V_HEADS*GDN_D options:MTLResourceStorageModeShared];
            id<MTLBuffer> bD = [dev newBufferWithLength:sizeof(float)*GDN_V_HEADS options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [dev newBufferWithLength:sizeof(float)*GDN_V_HEADS options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY0 = [dev newBufferWithLength:sizeof(__fp16)*GDN_V_HEADS*GDN_D options:MTLResourceStorageModeShared];
            memset(bS.contents, 0, bS.length);
            double t0 = 0;
            for (int it = -3; it < 20; it++) {
                if (it == 0) t0 = now_ms();
                id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoGdn];
                for (int l=0;l<GDN_LAYERS;l++) {
                    [enc setBuffer:bS offset:(size_t)l*glb atIndex:0];
                    [enc setBuffer:bQ offset:0 atIndex:1]; [enc setBuffer:bK offset:0 atIndex:2]; [enc setBuffer:bV offset:0 atIndex:3];
                    [enc setBuffer:bD offset:0 atIndex:4]; [enc setBuffer:bB offset:0 atIndex:5]; [enc setBuffer:bY0 offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(GDN_V_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            double dt = (now_ms() - t0) / 20.0;
            blog("  GDN 30L FP32 state (62.9 MB, 125.8 MB R+W): %.3f ms/tok (%.1f GB/s)", dt, 0.1258 / (dt/1e3));
        }
        {
            const uint32_t cin = 2048, cr = 32768;
            const int n_chunks = 34, pool_c = 8; // 268 MB rolling pool (> 36 MB A20 SLC!)
            id<MTLBuffer> bW = [dev newBufferWithLength:(size_t)pool_c * cr * (cin/2) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bL = [dev newBufferWithLength:sizeof(__fp16)*16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS = [dev newBufferWithLength:sizeof(__fp16)*cr options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX0 = [dev newBufferWithLength:sizeof(__fp16)*cin*4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY0 = [dev newBufferWithLength:sizeof(__fp16)*2048*4 options:MTLResourceStorageModeShared];
            memset(bW.contents, 0x5A, bW.length);
            uint32_t Ts[2] = {1, 4};
            for (int ti = 0; ti < 2; ti++) {
                uint32_t T = Ts[ti]; double t0 = 0;
                for (int it = -2; it < 10; it++) {
                    if (it == 0) t0 = now_ms();
                    id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoDns];
                    for (int c=0;c<n_chunks;c++) {
                        [enc setBuffer:bW offset:(size_t)(c%pool_c)*cr*(cin/2) atIndex:0];
                        [enc setBuffer:bL offset:0 atIndex:1]; [enc setBuffer:bS offset:0 atIndex:2];
                        [enc setBuffer:bX0 offset:0 atIndex:3]; [enc setBuffer:bY0 offset:0 atIndex:4];
                        [enc setBytes:&cin length:4 atIndex:5]; [enc setBytes:&T length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(cr, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                double dt = (now_ms() - t0) / 10.0;
                double gb = (double)n_chunks * cr * (cin/2) / 1e9;
                blog("  Dense 2.284B @ 4-bit (%.2f GB) T=%u: %.2f ms/step | %.2f GB/s (est 3-bit: %.2f ms)",
                     gb, T, dt, gb/(dt/1e3), dt*0.75);
            }
        }

        MemStat mf = get_mem();
        blog("\nFinal mem: phys_footprint=%.1f MB | peak=%.1f MB | avail=%.1f MB", mf.fp_mb, mf.peak_mb, mf.avail_mb);
        blog("=== QWEN4_IOS_BENCH_DONE ===");

        // Save full report to Documents for easy retrieval
        NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
        NSString *outFile = [docs stringByAppendingPathComponent:@"qwen4_ios_bench.txt"];
        [g_full_log writeToFile:outFile atomically:YES encoding:NSUTF8StringEncoding error:nil];
    }
}
