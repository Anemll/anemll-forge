// Test ultra-fast vectorized INT8 (akp+mkp) and vectorized LUT4 (q/k/v/o/fc/down/gate+up) kernels on Apple M6 (153 GB/s)!
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_us(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e3;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static id<MTLBuffer> allocBuf(id<MTLDevice> dev, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:(n < 64 ? 64 : n) options:MTLResourceStorageModeShared];
    memset(b.contents, 0, n);
    return b;
}
static id<MTLBuffer> loadBuf(id<MTLDevice> dev, NSString *path) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    if (!d) { fprintf(stderr, "missing %s\n", path.UTF8String); exit(1); }
    return [dev newBufferWithBytes:d.bytes length:d.length options:MTLResourceStorageModeShared];
}
typedef struct { id<MTLBuffer> idx, lut, sc; uint32_t O, K; } DLut4;
typedef struct { id<MTLBuffer> w8, sc; uint32_t O, K; } DI8;
typedef struct { __unsafe_unretained id<MTL4ComputeCommandEncoder> e; __unsafe_unretained id<MTL4ArgumentTable> at; uint8_t *cp; uint64_t cgpu; uint32_t coff; } M4Enc;
static inline void m4Buf(M4Enc *m, id<MTLBuffer> b, NSUInteger idx) { [m->at setAddress:b.gpuAddress atIndex:idx]; }
static inline void m4Bytes(M4Enc *m, const void *src, size_t len, NSUInteger idx) {
    uint32_t o = (m->coff + 15u) & ~15u; memcpy(m->cp + o, src, len);
    [m->at setAddress:(m->cgpu + (uint64_t)o) atIndex:idx]; m->coff = o + (uint32_t)len;
}
static inline void m4Bar(M4Enc *m) {
    [m->e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
}

static NSString *kFastKernels = @R"(
// 1. Ultra-fast INT8 GEMM: char4 vectorized + half4 FMA (4 rows/TG, 1 SG/row -> 320 TGs for O=1280!)
//    Each lane reads 16 bytes (4 x char4 = uint4) coalesced per iter -> 512 bytes/SG/iter (10 iters for K=5120)!
kernel void draft_i8_vec16_f32(device const int8_t *w8 [[buffer(0)]],
                               device const half *scale [[buffer(1)]],
                               device const half *x [[buffer(2)]],
                               device float *y [[buffer(3)]],
                               constant uint &O [[buffer(4)]],
                               constant uint &K [[buffer(5)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint o = tg * 4u + sgi;
    if (o >= O) return;
    const device uint4 *wr = (const device uint4 *)(w8 + (ulong)o * K);
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    const uint n16 = K >> 4;
    for (uint k16 = lane; k16 < n16; k16 += 32u) {
        uint4 pk = wr[k16];
        const device half4 *xp = (const device half4 *)(x + (ulong)(k16 * 16u) * 8u);
        uint words[4] = { pk.x, pk.y, pk.z, pk.w };
        for (uint j = 0u; j < 4u; j++) {
            char4 c = as_type<char4>(words[j]);
            float4 w = float4(c);
            const device half4 *x4 = xp + j * 8u;
            a0 = fma(float4(w.x), float4(x4[0]), a0); a1 = fma(float4(w.x), float4(x4[1]), a1);
            a0 = fma(float4(w.y), float4(x4[2]), a0); a1 = fma(float4(w.y), float4(x4[3]), a1);
            a0 = fma(float4(w.z), float4(x4[4]), a0); a1 = fma(float4(w.z), float4(x4[5]), a1);
            a0 = fma(float4(w.w), float4(x4[6]), a0); a1 = fma(float4(w.w), float4(x4[7]), a1);
        }
    }
    a0.x = simd_sum(a0.x); a0.y = simd_sum(a0.y); a0.z = simd_sum(a0.z); a0.w = simd_sum(a0.w);
    a1.x = simd_sum(a1.x); a1.y = simd_sum(a1.y); a1.z = simd_sum(a1.z); a1.w = simd_sum(a1.w);
    if (lane == 0u) {
        float sc = float(scale[o]);
        device float4 *yo = (device float4 *)(y + (ulong)o * 8u);
        yo[0] = a0 * sc; yo[1] = a1 * sc;
    }
}

// 2. Ultra-fast INT8 GEMM: 8 rows/TG (2 rows/SG!) sharing x loads in registers -> HALVES x L1 traffic!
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
    a0.x=simd_sum(a0.x); a0.y=simd_sum(a0.y); a0.z=simd_sum(a0.z); a0.w=simd_sum(a0.w);
    a1.x=simd_sum(a1.x); a1.y=simd_sum(a1.y); a1.z=simd_sum(a1.z); a1.w=simd_sum(a1.w);
    b0.x=simd_sum(b0.x); b0.y=simd_sum(b0.y); b0.z=simd_sum(b0.z); b0.w=simd_sum(b0.w);
    b1.x=simd_sum(b1.x); b1.y=simd_sum(b1.y); b1.z=simd_sum(b1.z); b1.w=simd_sum(b1.w);
    if (lane == 0u) {
        float s0 = float(scale[o0]), s1 = float(scale[o0 + 1u]);
        device float4 *yo0 = (device float4 *)(y + (ulong)o0 * 8u);
        device float4 *yo1 = (device float4 *)(y + (ulong)(o0 + 1u) * 8u);
        yo0[0] = a0 * s0; yo0[1] = a1 * s0;
        yo1[0] = b0 * s1; yo1[1] = b1 * s1;
    }
}

// 3. Ultra-fast Direct LUT4_t32 (NO matmul2d, NO threadgroup ws[4KB], ZERO barriers in K-loop!)
//    Reads the EXACT existing .lut4t32 layout!
//    Layout of idx32: [tg][ks][lane] where lane = hk*16 + lr16 -> handles 2 rows (2*lr16, 2*lr16+1) x 16 K-vals (ks*32 + hk*16 + 0..15)!
//    Wait: in lut4t32, each lane's uint4 holds 16 bytes: byte j (0..15) has low nibble = row (2*lr16), high nibble = row (2*lr16+1) for k = ks*32 + hk*16 + j!
//    THAT MEANS EACH LANE ALREADY OWNS 2 OUTPUT ROWS FOR 16 CONSECUTIVE K-VALS!!
//    And hk=0 and hk=1 (lanes 0..15 and 16..31) reduce across just 1 simd_shuffle_xor(16)!!
//    Wait: ZERO threadgroup ws!! ZERO barriers in K-loop!! 1 SG = 32 rows, OR 4 SGs split K with 1 final reduction!!
kernel void draft_lut4_direct_1sg(device const uint4 *idx32 [[buffer(0)]],
                                  constant half *lut [[buffer(1)]],
                                  device const half *scale [[buffer(2)]],
                                  device const half *x [[buffer(3)]],
                                  device float *y32 [[buffer(4)]],
                                  device half *y16 [[buffer(5)]],
                                  constant uint &O [[buffer(6)]],
                                  constant uint &K [[buffer(7)]],
                                  constant uint &write_f16 [[buffer(8)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    // Load 16-entry LUT into registers / TG (256-entry pair LUT = 1 KB!)
    threadgroup half2 tl2[256];
    for (uint i = lane; i < 256u; i += 32u) tl2[i] = half2(lut[i & 15u], lut[i >> 4]);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    float4 a0 = float4(0.0f), a1 = float4(0.0f); // row 2*lr16
    float4 b0 = float4(0.0f), b1 = float4(0.0f); // row 2*lr16 + 1

    for (uint ks = 0u; ks < nK32; ks++) {
        uint4 pk = idx32[base_tg + (ulong)ks * 32ul];
        const device half4 *xp = (const device half4 *)(x + (ulong)(ks * 32u + hk * 16u) * 8u);
        uint words[4] = { pk.x, pk.y, pk.z, pk.w };
        for (uint j = 0u; j < 4u; j++) {
            uint w = words[j];
            const device half4 *x4 = xp + j * 8u;
            half2 p0 = tl2[w & 255u];
            float4 x00 = float4(x4[0]), x01 = float4(x4[1]);
            a0 = fma(float(p0.x), x00, a0); a1 = fma(float(p0.x), x01, a1);
            b0 = fma(float(p0.y), x00, b0); b1 = fma(float(p0.y), x01, b1);

            half2 p1 = tl2[(w >> 8) & 255u];
            float4 x10 = float4(x4[2]), x11 = float4(x4[3]);
            a0 = fma(float(p1.x), x10, a0); a1 = fma(float(p1.x), x11, a1);
            b0 = fma(float(p1.y), x10, b0); b1 = fma(float(p1.y), x11, b1);

            half2 p2 = tl2[(w >> 16) & 255u];
            float4 x20 = float4(x4[4]), x21 = float4(x4[5]);
            a0 = fma(float(p2.x), x20, a0); a1 = fma(float(p2.x), x21, a1);
            b0 = fma(float(p2.y), x20, b0); b1 = fma(float(p2.y), x21, b1);

            half2 p3 = tl2[w >> 24];
            float4 x30 = float4(x4[6]), x31 = float4(x4[7]);
            a0 = fma(float(p3.x), x30, a0); a1 = fma(float(p3.x), x31, a1);
            b0 = fma(float(p3.y), x30, b0); b1 = fma(float(p3.y), x31, b1);
        }
    }
    // Combine hk=0 and hk=1 via single simd_shuffle_xor(16)!
    a0 += simd_shuffle_xor(a0, 16); a1 += simd_shuffle_xor(a1, 16);
    b0 += simd_shuffle_xor(b0, 16); b1 += simd_shuffle_xor(b1, 16);
    if (hk == 0u) {
        uint r0 = tg * 32u + lr16 * 2u, r1 = r0 + 1u;
        float s0 = float(scale[r0]), s1 = float(scale[r1]);
        a0 *= s0; a1 *= s0; b0 *= s1; b1 *= s1;
        if (write_f16) {
            device half4 *o0 = (device half4 *)(y16 + (ulong)r0 * 8u);
            device half4 *o1 = (device half4 *)(y16 + (ulong)r1 * 8u);
            o0[0] = half4(a0); o0[1] = half4(a1); o1[0] = half4(b0); o1[1] = half4(b1);
        } else {
            device float4 *o0 = (device float4 *)(y32 + (ulong)r0 * 8u);
            device float4 *o1 = (device float4 *)(y32 + (ulong)r1 * 8u);
            o0[0] = a0; o0[1] = a1; o1[0] = b0; o1[1] = b1;
        }
    }
}

// 4. Direct LUT4_t32 4-SG K-split (ZERO threadgroup ws, only 1 KB tl2 + 3 KB red -> ultra-high occupancy!)
kernel void draft_lut4_direct_4sg(device const uint4 *idx32 [[buffer(0)]],
                                  constant half *lut [[buffer(1)]],
                                  device const half *scale [[buffer(2)]],
                                  device const half *x [[buffer(3)]],
                                  device float *y32 [[buffer(4)]],
                                  device half *y16 [[buffer(5)]],
                                  constant uint &O [[buffer(6)]],
                                  constant uint &K [[buffer(7)]],
                                  constant uint &write_f16 [[buffer(8)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half2 tl2[256];
    threadgroup float4 red[3 * 32 * 2]; // 3 SGs x 32 rows x 2 float4s = 3 KB!
    tl2[tid] = half2(lut[tid & 15u], lut[tid >> 4]);
    tl2[tid + 128u] = half2(lut[(tid + 128u) & 15u], lut[(tid + 128u) >> 4]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint lr16 = lane & 15u, hk = lane >> 4, nK32 = K >> 5;
    const ulong base_tg = (ulong)tg * nK32 * 32ul + lane;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    float4 b0 = float4(0.0f), b1 = float4(0.0f);

    for (uint ks = sgi; ks < nK32; ks += 4u) {
        uint4 pk = idx32[base_tg + (ulong)ks * 32ul];
        const device half4 *xp = (const device half4 *)(x + (ulong)(ks * 32u + hk * 16u) * 8u);
        uint words[4] = { pk.x, pk.y, pk.z, pk.w };
        for (uint j = 0u; j < 4u; j++) {
            uint w = words[j];
            const device half4 *x4 = xp + j * 8u;
            half2 p0 = tl2[w & 255u];
            float4 x00 = float4(x4[0]), x01 = float4(x4[1]);
            a0 = fma(float(p0.x), x00, a0); a1 = fma(float(p0.x), x01, a1);
            b0 = fma(float(p0.y), x00, b0); b1 = fma(float(p0.y), x01, b1);

            half2 p1 = tl2[(w >> 8) & 255u];
            float4 x10 = float4(x4[2]), x11 = float4(x4[3]);
            a0 = fma(float(p1.x), x10, a0); a1 = fma(float(p1.x), x11, a1);
            b0 = fma(float(p1.y), x10, b0); b1 = fma(float(p1.y), x11, b1);

            half2 p2 = tl2[(w >> 16) & 255u];
            float4 x20 = float4(x4[4]), x21 = float4(x4[5]);
            a0 = fma(float(p2.x), x20, a0); a1 = fma(float(p2.x), x21, a1);
            b0 = fma(float(p2.y), x20, b0); b1 = fma(float(p2.y), x21, b1);

            half2 p3 = tl2[w >> 24];
            float4 x30 = float4(x4[6]), x31 = float4(x4[7]);
            a0 = fma(float(p3.x), x30, a0); a1 = fma(float(p3.x), x31, a1);
            b0 = fma(float(p3.y), x30, b0); b1 = fma(float(p3.y), x31, b1);
        }
    }
    a0 += simd_shuffle_xor(a0, 16); a1 += simd_shuffle_xor(a1, 16);
    b0 += simd_shuffle_xor(b0, 16); b1 += simd_shuffle_xor(b1, 16);
    if (sgi > 0u && hk == 0u) {
        uint b = (sgi - 1u) * 64u + lr16 * 4u;
        red[b + 0u] = a0; red[b + 1u] = a1; red[b + 2u] = b0; red[b + 3u] = b1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u && hk == 0u) {
        uint b = lr16 * 4u;
        a0 += red[b + 0u] + red[64u + b + 0u] + red[128u + b + 0u];
        a1 += red[b + 1u] + red[64u + b + 1u] + red[128u + b + 1u];
        b0 += red[b + 2u] + red[64u + b + 2u] + red[128u + b + 2u];
        b1 += red[b + 3u] + red[64u + b + 3u] + red[128u + b + 3u];
        uint r0 = tg * 32u + lr16 * 2u, r1 = r0 + 1u;
        float s0 = float(scale[r0]), s1 = float(scale[r1]);
        a0 *= s0; a1 *= s0; b0 *= s1; b1 *= s1;
        if (write_f16) {
            device half4 *o0 = (device half4 *)(y16 + (ulong)r0 * 8u);
            device half4 *o1 = (device half4 *)(y16 + (ulong)r1 * 8u);
            o0[0] = half4(a0); o0[1] = half4(a1); o1[0] = half4(b0); o1[1] = half4(b1);
        } else {
            device float4 *o0 = (device float4 *)(y32 + (ulong)r0 * 8u);
            device float4 *o1 = (device float4 *)(y32 + (ulong)r1 * 8u);
            o0[0] = a0; o0[1] = a1; o1[0] = b0; o1[1] = b1;
        }
    }
}
)";

static double runT(id<MTL4CommandQueue> q4, id<MTL4CommandAllocator> al, id<MTL4CommandBuffer> cb,
                   id<MTL4ArgumentTable> at, id<MTLBuffer> cbuf, id<MTLSharedEvent> ev, uint64_t *val,
                   void (^enc)(M4Enc *m)) {
    double ts[25];
    for (int it = -5; it < 25; it++) {
        double t0 = now_us();
        [al reset]; [cb beginCommandBufferWithAllocator:al];
        id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setArgumentTable:at];
        M4Enc m = {e, at, (uint8_t *)cbuf.contents, cbuf.gpuAddress, 0u};
        enc(&m);
        [e endEncoding]; [cb endCommandBuffer];
        uint64_t v = ++(*val); [q4 commit:&cb count:1]; [q4 signalEvent:ev value:v];
        while (ev.signaledValue < v) {}
        if (it >= 0) ts[it] = (now_us() - t0) / 1e3;
    }
    qsort(ts, 25, sizeof(double), cmp_double);
    return ts[12];
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        NSString *baseSrc = [NSString stringWithContentsOfFile:@"/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/tp2/src/tp2_mix_v2.metal"
                                                      encoding:NSUTF8StringEncoding error:&err];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0; opts.preprocessorMacros = @{@"T_VAL": @8};
        id<MTLLibrary> lib = [dev newLibraryWithSource:[baseSrc stringByAppendingString:kFastKernels] options:opts error:&err];
        if (!lib) { fprintf(stderr, "compile err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> (^mkP)(NSString *) = ^id<MTLComputePipelineState>(NSString *n) {
            NSError *e2=nil; return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e2];
        };

        id<MTLComputePipelineState> p_i8_b   = mkP(@"i8_mmT_lr");
        id<MTLComputePipelineState> p_i8_v1  = mkP(@"draft_i8_vec16_f32");
        id<MTLComputePipelineState> p_i8_v2  = mkP(@"draft_i8_vec16_2r");
        id<MTLComputePipelineState> p_l4_1sg = mkP(@"lut4_mmT_lr_sg1_32");
        id<MTLComputePipelineState> p_l4_4sg = mkP(@"lut4_mmT_lr_4sg_32");
        id<MTLComputePipelineState> p_ld_1sg = mkP(@"draft_lut4_direct_1sg");
        id<MTLComputePipelineState> p_ld_4sg = mkP(@"draft_lut4_direct_4sg");

        NSString *dir = @"/Users/anemll/tp2deploy/drafter_tp2/tp1";
        DLut4 fc = { loadBuf(dev,[dir stringByAppendingPathComponent:@"fc.lut4t32"]), loadBuf(dev,[dir stringByAppendingPathComponent:@"fc.lut"]), loadBuf(dev,[dir stringByAppendingPathComponent:@"fc.scale"]), 5120, 12800 };
        DI8 akp_a[5], mkp_a[5]; DLut4 q_a[5], k_a[5], v_a[5], o_a[5], g_a[5], u_a[5], d_a[5];
        DI8 *akp=akp_a, *mkp=mkp_a; DLut4 *qa=q_a, *ka=k_a, *va=v_a, *oa=o_a, *ga=g_a, *ua=u_a, *da=d_a;
        for (int i=0;i<5;i++) {
            NSString *ld = [dir stringByAppendingFormat:@"/L%d", i];
            akp[i]=(DI8){loadBuf(dev,[ld stringByAppendingPathComponent:@"akp.i8"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"akp.scale"]),1280,5120};
            mkp[i]=(DI8){loadBuf(dev,[ld stringByAppendingPathComponent:@"mkp.i8"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"mkp.scale"]),1280,5120};
            qa[i]=(DLut4){loadBuf(dev,[ld stringByAppendingPathComponent:@"q.lut4t32"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"q.lut"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"q.scale"]),2048,5120};
            ka[i]=(DLut4){loadBuf(dev,[ld stringByAppendingPathComponent:@"k.lut4t32"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"k.lut"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"k.scale"]),512,5120};
            va[i]=(DLut4){loadBuf(dev,[ld stringByAppendingPathComponent:@"v.lut4t32"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"v.lut"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"v.scale"]),512,5120};
            oa[i]=(DLut4){loadBuf(dev,[ld stringByAppendingPathComponent:@"o.lut4t32"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"o.lut"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"o.scale"]),5120,2048};
            ga[i]=(DLut4){loadBuf(dev,[ld stringByAppendingPathComponent:@"gate.lut4t32"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"gate.lut"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"gate.scale"]),9216,5120};
            ua[i]=(DLut4){loadBuf(dev,[ld stringByAppendingPathComponent:@"up.lut4t32"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"up.lut"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"up.scale"]),9216,5120};
            da[i]=(DLut4){loadBuf(dev,[ld stringByAppendingPathComponent:@"down.lut4t32"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"down.lut"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"down.scale"]),5120,9216};
        }
        id<MTLBuffer> x16=allocBuf(dev,12800u*8u*2u), y32=allocBuf(dev,9216u*8u*4u), y32b=allocBuf(dev,9216u*8u*4u), y16=allocBuf(dev,5120u*8u*2u), dummy=allocBuf(dev,256u), cbuf=allocBuf(dev,65536u);
        // Fill x16 with non-trivial values to verify exact numerical parity!
        _Float16 *xp = (_Float16 *)x16.contents;
        for (int i=0;i<12800*8;i++) xp[i] = (_Float16)(((i * 17) % 100 - 50) * 0.02f);

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new]; rsd.initialCapacity = 512;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err];
        void (^addL)(DLut4) = ^(DLut4 w){ [rs addAllocation:w.idx]; [rs addAllocation:w.lut]; [rs addAllocation:w.sc]; };
        addL(fc);
        for (int i=0;i<5;i++){ [rs addAllocation:akp[i].w8]; [rs addAllocation:akp[i].sc]; [rs addAllocation:mkp[i].w8]; [rs addAllocation:mkp[i].sc]; addL(qa[i]); addL(ka[i]); addL(va[i]); addL(oa[i]); addL(ga[i]); addL(ua[i]); addL(da[i]); }
        [rs addAllocation:x16]; [rs addAllocation:y32]; [rs addAllocation:y32b]; [rs addAllocation:y16]; [rs addAllocation:dummy]; [rs addAllocation:cbuf];
        [rs commit]; [q4 addResidencySet:rs];

        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new]; atd.maxBufferBindCount = 16;
        id<MTL4CommandAllocator> al = [dev newCommandAllocator]; id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTLSharedEvent> ev = [dev newSharedEvent]; uint64_t val = 0;

        // Verify parity of draft_i8_vec16_2r and draft_lut4_direct_4sg vs baseline!
        (void)runT(q4, al, cb, at, cbuf, ev, &val, ^(M4Enc *m) {
            uint32_t z=0;
            [m->e setComputePipelineState:p_i8_b];
            m4Buf(m,akp[0].w8,0); m4Buf(m,akp[0].sc,1); m4Buf(m,x16,2); m4Buf(m,dummy,3); m4Buf(m,dummy,4); m4Buf(m,y32,5);
            m4Bytes(m,&akp[0].O,4,6); m4Bytes(m,&akp[0].K,4,7); m4Bytes(m,&z,4,8);
            [m->e dispatchThreadgroups:MTLSizeMake(40,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [m->e setComputePipelineState:p_i8_v2];
            m4Buf(m,akp[0].w8,0); m4Buf(m,akp[0].sc,1); m4Buf(m,x16,2); m4Buf(m,y32b,3); m4Bytes(m,&akp[0].O,4,4); m4Bytes(m,&akp[0].K,4,5);
            [m->e dispatchThreadgroups:MTLSizeMake(160,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        });
        float maxd_i8 = 0; float *p1=(float*)y32.contents, *p2=(float*)y32b.contents;
        for (int i=0;i<1280*8;i++) { float d=fabsf(p1[i]-p2[i]); if (d>maxd_i8) maxd_i8=d; }

        (void)runT(q4, al, cb, at, cbuf, ev, &val, ^(M4Enc *m) {
            uint32_t z=0;
            [m->e setComputePipelineState:p_l4_4sg];
            m4Buf(m,qa[0].idx,0); m4Buf(m,qa[0].lut,1); m4Buf(m,qa[0].sc,2); m4Buf(m,x16,3); m4Buf(m,dummy,4); m4Buf(m,dummy,5); m4Buf(m,y32,6); m4Buf(m,dummy,7);
            m4Bytes(m,&qa[0].O,4,8); m4Bytes(m,&qa[0].K,4,9); m4Bytes(m,&z,4,10); m4Bytes(m,&z,4,11);
            [m->e dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [m->e setComputePipelineState:p_ld_4sg];
            m4Buf(m,qa[0].idx,0); m4Buf(m,qa[0].lut,1); m4Buf(m,qa[0].sc,2); m4Buf(m,x16,3); m4Buf(m,y32b,4); m4Buf(m,dummy,5);
            m4Bytes(m,&qa[0].O,4,6); m4Bytes(m,&qa[0].K,4,7); m4Bytes(m,&z,4,8);
            [m->e dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        });
        float maxd_l4 = 0;
        for (int i=0;i<2048*8;i++) { float d=fabsf(p1[i]-p2[i]); if (d>maxd_l4) maxd_l4=d; }
        printf("Parity check: i8 max_diff=%.2e | lut4_direct max_diff=%.2e\n", maxd_i8, maxd_l4);

        // Warmup clocks
        (void)runT(q4, al, cb, at, cbuf, ev, &val, ^(M4Enc *m) {
            uint32_t z=0;
            for (int r=0;r<4;r++) for (int l=0;l<5;l++) {
                [m->e setComputePipelineState:p_l4_1sg];
                m4Buf(m,ga[l].idx,0); m4Buf(m,ga[l].lut,1); m4Buf(m,ga[l].sc,2); m4Buf(m,x16,3); m4Buf(m,dummy,4); m4Buf(m,dummy,5); m4Buf(m,y32,6); m4Buf(m,dummy,7);
                m4Bytes(m,&ga[l].O,4,8); m4Bytes(m,&ga[l].K,4,9); m4Bytes(m,&z,4,10); m4Bytes(m,&z,4,11);
                [m->e dispatchThreadgroups:MTLSizeMake(ga[l].O/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            }
        });

        // Bench INT8
        double ti_b = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ uint32_t z=0; for(int l=0;l<5;l++) for(int k=0;k<2;k++){ DI8 *w=k?&mkp[l]:&akp[l]; [m->e setComputePipelineState:p_i8_b]; m4Buf(m,w->w8,0); m4Buf(m,w->sc,1); m4Buf(m,x16,2); m4Buf(m,dummy,3); m4Buf(m,dummy,4); m4Buf(m,y32,5); m4Bytes(m,&w->O,4,6); m4Bytes(m,&w->K,4,7); m4Bytes(m,&z,4,8); [m->e dispatchThreadgroups:MTLSizeMake(40,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m); } });
        double ti_1 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++) for(int k=0;k<2;k++){ DI8 *w=k?&mkp[l]:&akp[l]; [m->e setComputePipelineState:p_i8_v1]; m4Buf(m,w->w8,0); m4Buf(m,w->sc,1); m4Buf(m,x16,2); m4Buf(m,y32,3); m4Bytes(m,&w->O,4,4); m4Bytes(m,&w->K,4,5); [m->e dispatchThreadgroups:MTLSizeMake(320,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m); } });
        double ti_2 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++) for(int k=0;k<2;k++){ DI8 *w=k?&mkp[l]:&akp[l]; [m->e setComputePipelineState:p_i8_v2]; m4Buf(m,w->w8,0); m4Buf(m,w->sc,1); m4Buf(m,x16,2); m4Buf(m,y32,3); m4Bytes(m,&w->O,4,4); m4Bytes(m,&w->K,4,5); [m->e dispatchThreadgroups:MTLSizeMake(160,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m); } });
        printf("5L akp+mkp (65.5 MB): base=%.3f (%.0f) | vec16_1r=%.3f (%.0f) | vec16_2r=%.3f (%.0f GB/s)\n", ti_b, 65.5/ti_b, ti_1, 65.5/ti_1, ti_2, 65.5/ti_2);

        // Bench LUT4 direct vs matmul2d across ALL shapes: fc, q+k+v, o, gate+up, down!
        void (^encB)(M4Enc*,id<MTLComputePipelineState>,NSUInteger,const DLut4*,uint32_t) = ^(M4Enc *m, id<MTLComputePipelineState> p, NSUInteger nt, const DLut4 *w, uint32_t f16){
            uint32_t z=0; [m->e setComputePipelineState:p];
            m4Buf(m,w->idx,0); m4Buf(m,w->lut,1); m4Buf(m,w->sc,2); m4Buf(m,x16,3); m4Buf(m,dummy,4); m4Buf(m,dummy,5); m4Buf(m,y32,6); m4Buf(m,y16,7);
            m4Bytes(m,&w->O,4,8); m4Bytes(m,&w->K,4,9); m4Bytes(m,&z,4,10); m4Bytes(m,&f16,4,11);
            [m->e dispatchThreadgroups:MTLSizeMake(w->O/32,1,1) threadsPerThreadgroup:MTLSizeMake(nt,1,1)];
        };
        void (^encD)(M4Enc*,id<MTLComputePipelineState>,NSUInteger,const DLut4*,uint32_t) = ^(M4Enc *m, id<MTLComputePipelineState> p, NSUInteger nt, const DLut4 *w, uint32_t f16){
            [m->e setComputePipelineState:p];
            m4Buf(m,w->idx,0); m4Buf(m,w->lut,1); m4Buf(m,w->sc,2); m4Buf(m,x16,3); m4Buf(m,y32,4); m4Buf(m,y16,5);
            m4Bytes(m,&w->O,4,6); m4Bytes(m,&w->K,4,7); m4Bytes(m,&f16,4,8);
            [m->e dispatchThreadgroups:MTLSizeMake(w->O/32,1,1) threadsPerThreadgroup:MTLSizeMake(nt,1,1)];
        };

        double t_fc_b = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ encB(m,p_l4_1sg,32,&fc,1); });
        double t_fc_d1 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ encD(m,p_ld_1sg,32,&fc,1); });
        double t_fc_d4 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ encD(m,p_ld_4sg,128,&fc,1); });
        printf("fc (32.8 MB):         base1=%.3f | dir1=%.3f | dir4=%.3f (%.0f GB/s)\n", t_fc_b, t_fc_d1, t_fc_d4, 32.8/t_fc_d4);

        double t_qkv_b = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encB(m,p_l4_4sg,128,&qa[l],0); encB(m,p_l4_4sg,128,&ka[l],0); encB(m,p_l4_4sg,128,&va[l],0); m4Bar(m);} });
        double t_qkv_d1= runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encD(m,p_ld_1sg,32,&qa[l],0); encD(m,p_ld_1sg,32,&ka[l],0); encD(m,p_ld_1sg,32,&va[l],0); m4Bar(m);} });
        double t_qkv_d4= runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encD(m,p_ld_4sg,128,&qa[l],0); encD(m,p_ld_4sg,128,&ka[l],0); encD(m,p_ld_4sg,128,&va[l],0); m4Bar(m);} });
        printf("5L q+k+v (39.3 MB):   base4=%.3f | dir1=%.3f | dir4=%.3f (%.0f GB/s)\n", t_qkv_b, t_qkv_d1, t_qkv_d4, 39.3/t_qkv_d4);

        double t_o_b   = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encB(m,p_l4_1sg,32,&oa[l],1); m4Bar(m);} });
        double t_o_d1  = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encD(m,p_ld_1sg,32,&oa[l],1); m4Bar(m);} });
        double t_o_d4  = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encD(m,p_ld_4sg,128,&oa[l],1); m4Bar(m);} });
        printf("5L o_proj (26.2 MB):  base1=%.3f | dir1=%.3f | dir4=%.3f (%.0f GB/s)\n", t_o_b, t_o_d1, t_o_d4, 26.2/t_o_d1);

        double t_gu_b  = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encB(m,p_l4_1sg,32,&ga[l],0); encB(m,p_l4_1sg,32,&ua[l],0); m4Bar(m);} });
        double t_gu_d1 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encD(m,p_ld_1sg,32,&ga[l],0); encD(m,p_ld_1sg,32,&ua[l],0); m4Bar(m);} });
        double t_gu_d4 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encD(m,p_ld_4sg,128,&ga[l],0); encD(m,p_ld_4sg,128,&ua[l],0); m4Bar(m);} });
        printf("5L gate+up (236 MB):  base1=%.3f | dir1=%.3f | dir4=%.3f (%.0f GB/s)\n", t_gu_b, t_gu_d1, t_gu_d4, 235.9/t_gu_d1);

        double t_dn_b  = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encB(m,p_l4_1sg,32,&da[l],1); m4Bar(m);} });
        double t_dn_d1 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encD(m,p_ld_1sg,32,&da[l],1); m4Bar(m);} });
        double t_dn_d4 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ encD(m,p_ld_4sg,128,&da[l],1); m4Bar(m);} });
        printf("5L down (118 MB):     base1=%.3f | dir1=%.3f | dir4=%.3f (%.0f GB/s)\n", t_dn_b, t_dn_d1, t_dn_d4, 118.0/t_dn_d4);
    }
    return 0;
}
