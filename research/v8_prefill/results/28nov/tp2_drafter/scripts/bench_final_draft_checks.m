// Test final micro-optimizations on Apple M6 (153 GB/s):
//   1. akp+mkp INT8: vec16_2r (f32) vs vec16_4r (f32) vs vec16_2r_h4 (half4 FMA!) vs vec16_4r_h4 (half4 FMA!)
//   2. ring attn (W=2048): nc=4 vs nc=8 vs nc=16
//   3. Full 5L body (Rank 1 9216 baseline vs Balanced 8704 + all GPU opts!)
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
typedef struct { uint32_t max_slot, ck, nc, pad; } DraftAttnPrm;
typedef struct { __unsafe_unretained id<MTL4ComputeCommandEncoder> e; __unsafe_unretained id<MTL4ArgumentTable> at; uint8_t *cp; uint64_t cgpu; uint32_t coff; } M4Enc;
static inline void m4Buf(M4Enc *m, id<MTLBuffer> b, NSUInteger idx) { [m->at setAddress:b.gpuAddress atIndex:idx]; }
static inline void m4Bytes(M4Enc *m, const void *src, size_t len, NSUInteger idx) {
    uint32_t o = (m->coff + 15u) & ~15u; memcpy(m->cp + o, src, len);
    [m->at setAddress:(m->cgpu + (uint64_t)o) atIndex:idx]; m->coff = o + (uint32_t)len;
}
static inline void m4Bar(M4Enc *m) {
    [m->e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
}

static NSString *kKernels = @R"(
// 1. 4 rows/SG (16 rows/TG -> 80 TGs for O=1280) with float4 FMA
kernel void draft_i8_vec16_4r(device const int8_t *w8 [[buffer(0)]],
                              device const half *scale [[buffer(1)]],
                              device const half *x [[buffer(2)]],
                              device float *y [[buffer(3)]],
                              constant uint &O [[buffer(4)]],
                              constant uint &K [[buffer(5)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint o0 = tg * 16u + sgi * 4u;
    if (o0 >= O) return;
    const device uint4 *wr0 = (const device uint4 *)(w8 + (ulong)(o0 + 0u) * K);
    const device uint4 *wr1 = (const device uint4 *)(w8 + (ulong)(o0 + 1u) * K);
    const device uint4 *wr2 = (const device uint4 *)(w8 + (ulong)(o0 + 2u) * K);
    const device uint4 *wr3 = (const device uint4 *)(w8 + (ulong)(o0 + 3u) * K);
    float4 a0=0,a1=0, b0=0,b1=0, c0=0,c1=0, d0=0,d1=0;
    const uint n16 = K >> 4;
    for (uint k16 = lane; k16 < n16; k16 += 32u) {
        uint4 p0=wr0[k16], p1=wr1[k16], p2=wr2[k16], p3=wr3[k16];
        const device half4 *xp = (const device half4 *)(x + (ulong)(k16 * 16u) * 8u);
        uint w0a[4]={p0.x,p0.y,p0.z,p0.w}, w1a[4]={p1.x,p1.y,p1.z,p1.w}, w2a[4]={p2.x,p2.y,p2.z,p2.w}, w3a[4]={p3.x,p3.y,p3.z,p3.w};
        for (uint j = 0u; j < 4u; j++) {
            float4 u0=float4(as_type<char4>(w0a[j])), u1=float4(as_type<char4>(w1a[j]));
            float4 u2=float4(as_type<char4>(w2a[j])), u3=float4(as_type<char4>(w3a[j]));
            const device half4 *x4 = xp + j * 8u;
            float4 x0=float4(x4[0]), x1=float4(x4[1]);
            a0=fma(u0.x,x0,a0); a1=fma(u0.x,x1,a1); b0=fma(u1.x,x0,b0); b1=fma(u1.x,x1,b1);
            c0=fma(u2.x,x0,c0); c1=fma(u2.x,x1,c1); d0=fma(u3.x,x0,d0); d1=fma(u3.x,x1,d1);
            x0=float4(x4[2]); x1=float4(x4[3]);
            a0=fma(u0.y,x0,a0); a1=fma(u0.y,x1,a1); b0=fma(u1.y,x0,b0); b1=fma(u1.y,x1,b1);
            c0=fma(u2.y,x0,c0); c1=fma(u2.y,x1,c1); d0=fma(u3.y,x0,d0); d1=fma(u3.y,x1,d1);
            x0=float4(x4[4]); x1=float4(x4[5]);
            a0=fma(u0.z,x0,a0); a1=fma(u0.z,x1,a1); b0=fma(u1.z,x0,b0); b1=fma(u1.z,x1,b1);
            c0=fma(u2.z,x0,c0); c1=fma(u2.z,x1,c1); d0=fma(u3.z,x0,d0); d1=fma(u3.z,x1,d1);
            x0=float4(x4[6]); x1=float4(x4[7]);
            a0=fma(u0.w,x0,a0); a1=fma(u0.w,x1,a1); b0=fma(u1.w,x0,b0); b1=fma(u1.w,x1,b1);
            c0=fma(u2.w,x0,c0); c1=fma(u2.w,x1,c1); d0=fma(u3.w,x0,d0); d1=fma(u3.w,x1,d1);
        }
    }
    #define REDF4(v) v.x=simd_sum(v.x); v.y=simd_sum(v.y); v.z=simd_sum(v.z); v.w=simd_sum(v.w)
    REDF4(a0); REDF4(a1); REDF4(b0); REDF4(b1); REDF4(c0); REDF4(c1); REDF4(d0); REDF4(d1);
    #undef REDF4
    if (lane == 0u) {
        float s0=float(scale[o0]), s1=float(scale[o0+1u]), s2=float(scale[o0+2u]), s3=float(scale[o0+3u]);
        ((device float4 *)(y + (ulong)(o0+0u)*8u))[0]=a0*s0; ((device float4 *)(y + (ulong)(o0+0u)*8u))[1]=a1*s0;
        ((device float4 *)(y + (ulong)(o0+1u)*8u))[0]=b0*s1; ((device float4 *)(y + (ulong)(o0+1u)*8u))[1]=b1*s1;
        ((device float4 *)(y + (ulong)(o0+2u)*8u))[0]=c0*s2; ((device float4 *)(y + (ulong)(o0+2u)*8u))[1]=c1*s2;
        ((device float4 *)(y + (ulong)(o0+3u)*8u))[0]=d0*s3; ((device float4 *)(y + (ulong)(o0+3u)*8u))[1]=d1*s3;
    }
}

// 2. 2 rows/SG (8 rows/TG -> 160 TGs) with half4 inner FMA + fp32 outer accum per k16 (zero fp16 overflow, 2x ALU!)
kernel void draft_i8_vec16_2r_h4(device const int8_t *w8 [[buffer(0)]],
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
    float4 a0=0, a1=0, b0=0, b1=0;
    const uint n16 = K >> 4;
    for (uint k16 = lane; k16 < n16; k16 += 32u) {
        uint4 p0 = wr0[k16], p1 = wr1[k16];
        const device half4 *xp = (const device half4 *)(x + (ulong)(k16 * 16u) * 8u);
        half4 ha0=0, ha1=0, hb0=0, hb1=0;
        uint w0a[4]={p0.x,p0.y,p0.z,p0.w}, w1a[4]={p1.x,p1.y,p1.z,p1.w};
        for (uint j = 0u; j < 4u; j++) {
            half4 u = half4(as_type<char4>(w0a[j]));
            half4 v = half4(as_type<char4>(w1a[j]));
            const device half4 *x4 = xp + j * 8u;
            half4 x0=x4[0], x1=x4[1];
            ha0=fma(u.x,x0,ha0); ha1=fma(u.x,x1,ha1); hb0=fma(v.x,x0,hb0); hb1=fma(v.x,x1,hb1);
            x0=x4[2]; x1=x4[3];
            ha0=fma(u.y,x0,ha0); ha1=fma(u.y,x1,ha1); hb0=fma(v.y,x0,hb0); hb1=fma(v.y,x1,hb1);
            x0=x4[4]; x1=x4[5];
            ha0=fma(u.z,x0,ha0); ha1=fma(u.z,x1,ha1); hb0=fma(v.z,x0,hb0); hb1=fma(v.z,x1,hb1);
            x0=x4[6]; x1=x4[7];
            ha0=fma(u.w,x0,ha0); ha1=fma(u.w,x1,ha1); hb0=fma(v.w,x0,hb0); hb1=fma(v.w,x1,hb1);
        }
        a0 += float4(ha0); a1 += float4(ha1); b0 += float4(hb0); b1 += float4(hb1);
    }
    a0.x=simd_sum(a0.x); a0.y=simd_sum(a0.y); a0.z=simd_sum(a0.z); a0.w=simd_sum(a0.w);
    a1.x=simd_sum(a1.x); a1.y=simd_sum(a1.y); a1.z=simd_sum(a1.z); a1.w=simd_sum(a1.w);
    b0.x=simd_sum(b0.x); b0.y=simd_sum(b0.y); b0.z=simd_sum(b0.z); b0.w=simd_sum(b0.w);
    b1.x=simd_sum(b1.x); b1.y=simd_sum(b1.y); b1.z=simd_sum(b1.z); b1.w=simd_sum(b1.w);
    if (lane == 0u) {
        float s0=float(scale[o0]), s1=float(scale[o0+1u]);
        ((device float4 *)(y + (ulong)o0*8u))[0]=a0*s0; ((device float4 *)(y + (ulong)o0*8u))[1]=a1*s0;
        ((device float4 *)(y + (ulong)(o0+1u)*8u))[0]=b0*s1; ((device float4 *)(y + (ulong)(o0+1u)*8u))[1]=b1*s1;
    }
}

// 3. 4 rows/SG (16 rows/TG -> 80 TGs) with half4 inner FMA + fp32 outer accum!
kernel void draft_i8_vec16_4r_h4(device const int8_t *w8 [[buffer(0)]],
                                 device const half *scale [[buffer(1)]],
                                 device const half *x [[buffer(2)]],
                                 device float *y [[buffer(3)]],
                                 constant uint &O [[buffer(4)]],
                                 constant uint &K [[buffer(5)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint sgi = tid >> 5, lane = tid & 31u;
    const uint o0 = tg * 16u + sgi * 4u;
    if (o0 >= O) return;
    const device uint4 *wr0 = (const device uint4 *)(w8 + (ulong)(o0 + 0u) * K);
    const device uint4 *wr1 = (const device uint4 *)(w8 + (ulong)(o0 + 1u) * K);
    const device uint4 *wr2 = (const device uint4 *)(w8 + (ulong)(o0 + 2u) * K);
    const device uint4 *wr3 = (const device uint4 *)(w8 + (ulong)(o0 + 3u) * K);
    float4 a0=0,a1=0, b0=0,b1=0, c0=0,c1=0, d0=0,d1=0;
    const uint n16 = K >> 4;
    for (uint k16 = lane; k16 < n16; k16 += 32u) {
        uint4 p0=wr0[k16], p1=wr1[k16], p2=wr2[k16], p3=wr3[k16];
        const device half4 *xp = (const device half4 *)(x + (ulong)(k16 * 16u) * 8u);
        half4 ha0=0,ha1=0, hb0=0,hb1=0, hc0=0,hc1=0, hd0=0,hd1=0;
        uint w0a[4]={p0.x,p0.y,p0.z,p0.w}, w1a[4]={p1.x,p1.y,p1.z,p1.w}, w2a[4]={p2.x,p2.y,p2.z,p2.w}, w3a[4]={p3.x,p3.y,p3.z,p3.w};
        for (uint j = 0u; j < 4u; j++) {
            half4 u0=half4(as_type<char4>(w0a[j])), u1=half4(as_type<char4>(w1a[j]));
            half4 u2=half4(as_type<char4>(w2a[j])), u3=half4(as_type<char4>(w3a[j]));
            const device half4 *x4 = xp + j * 8u;
            half4 x0=x4[0], x1=x4[1];
            ha0=fma(u0.x,x0,ha0); ha1=fma(u0.x,x1,ha1); hb0=fma(u1.x,x0,hb0); hb1=fma(u1.x,x1,hb1);
            hc0=fma(u2.x,x0,hc0); hc1=fma(u2.x,x1,hc1); hd0=fma(u3.x,x0,hd0); hd1=fma(u3.x,x1,hd1);
            x0=x4[2]; x1=x4[3];
            ha0=fma(u0.y,x0,ha0); ha1=fma(u0.y,x1,ha1); hb0=fma(u1.y,x0,hb0); hb1=fma(u1.y,x1,hb1);
            hc0=fma(u2.y,x0,hc0); hc1=fma(u2.y,x1,hc1); hd0=fma(u3.y,x0,hd0); hd1=fma(u3.y,x1,hd1);
            x0=x4[4]; x1=x4[5];
            ha0=fma(u0.z,x0,ha0); ha1=fma(u0.z,x1,ha1); hb0=fma(u1.z,x0,hb0); hb1=fma(u1.z,x1,hb1);
            hc0=fma(u2.z,x0,hc0); hc1=fma(u2.z,x1,hc1); hd0=fma(u3.z,x0,hd0); hd1=fma(u3.z,x1,hd1);
            x0=x4[6]; x1=x4[7];
            ha0=fma(u0.w,x0,ha0); ha1=fma(u0.w,x1,ha1); hb0=fma(u1.w,x0,hb0); hb1=fma(u1.w,x1,hb1);
            hc0=fma(u2.w,x0,hc0); hc1=fma(u2.w,x1,hc1); hd0=fma(u3.w,x0,hd0); hd1=fma(u3.w,x1,hd1);
        }
        a0+=float4(ha0); a1+=float4(ha1); b0+=float4(hb0); b1+=float4(hb1);
        c0+=float4(hc0); c1+=float4(hc1); d0+=float4(hd0); d1+=float4(hd1);
    }
    #define REDF4(v) v.x=simd_sum(v.x); v.y=simd_sum(v.y); v.z=simd_sum(v.z); v.w=simd_sum(v.w)
    REDF4(a0); REDF4(a1); REDF4(b0); REDF4(b1); REDF4(c0); REDF4(c1); REDF4(d0); REDF4(d1);
    #undef REDF4
    if (lane == 0u) {
        float s0=float(scale[o0]), s1=float(scale[o0+1u]), s2=float(scale[o0+2u]), s3=float(scale[o0+3u]);
        ((device float4 *)(y + (ulong)(o0+0u)*8u))[0]=a0*s0; ((device float4 *)(y + (ulong)(o0+0u)*8u))[1]=a1*s0;
        ((device float4 *)(y + (ulong)(o0+1u)*8u))[0]=b0*s1; ((device float4 *)(y + (ulong)(o0+1u)*8u))[1]=b1*s1;
        ((device float4 *)(y + (ulong)(o0+2u)*8u))[0]=c0*s2; ((device float4 *)(y + (ulong)(o0+2u)*8u))[1]=c1*s2;
        ((device float4 *)(y + (ulong)(o0+3u)*8u))[0]=d0*s3; ((device float4 *)(y + (ulong)(o0+3u)*8u))[1]=d1*s3;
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
        id<MTLLibrary> lib = [dev newLibraryWithSource:[baseSrc stringByAppendingString:kKernels] options:opts error:&err];
        id<MTLComputePipelineState> (^mkP)(NSString *) = ^id<MTLComputePipelineState>(NSString *n) {
            NSError *e2=nil; return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e2];
        };
        id<MTLComputePipelineState> p_b = mkP(@"i8_mmT_lr");
        id<MTLComputePipelineState> p_4r = mkP(@"draft_i8_vec16_4r");
        id<MTLComputePipelineState> p_2h = mkP(@"draft_i8_vec16_2r_h4");
        id<MTLComputePipelineState> p_4h = mkP(@"draft_i8_vec16_4r_h4");
        id<MTLComputePipelineState> p_l4 = mkP(@"lut4_mmT_lr_sg1_32");
        id<MTLComputePipelineState> p_attn = mkP(@"draft_attn_ring");
        id<MTLComputePipelineState> p_amg  = mkP(@"draft_attn_merge");

        NSString *dir = @"/Users/anemll/tp2deploy/drafter_tp2/tp1";
        DI8 akp_a[5], mkp_a[5]; DI8 *akp=akp_a, *mkp=mkp_a;
        DLut4 ga_a[5]; DLut4 *ga = ga_a;
        id<MTLBuffer> rK[5], rV[5];
        for (int i=0;i<5;i++) {
            NSString *ld = [dir stringByAppendingFormat:@"/L%d", i];
            akp[i]=(DI8){loadBuf(dev,[ld stringByAppendingPathComponent:@"akp.i8"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"akp.scale"]),1280,5120};
            mkp[i]=(DI8){loadBuf(dev,[ld stringByAppendingPathComponent:@"mkp.i8"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"mkp.scale"]),1280,5120};
            ga[i]=(DLut4){loadBuf(dev,[ld stringByAppendingPathComponent:@"gate.lut4t32"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"gate.lut"]),loadBuf(dev,[ld stringByAppendingPathComponent:@"gate.scale"]),9216,5120};
            rK[i]=allocBuf(dev,4u*2056u*128u*2u); rV[i]=allocBuf(dev,4u*2056u*128u*2u);
        }
        id<MTLBuffer> x16=allocBuf(dev,5120u*8u*2u), y32=allocBuf(dev,9216u*8u*4u), y32b=allocBuf(dev,9216u*8u*4u), dummy=allocBuf(dev,256u), cbuf=allocBuf(dev,65536u);
        id<MTLBuffer> Q16=allocBuf(dev,4u*32u*128u*2u), ao=allocBuf(dev,2048u*8u*2u), vis=allocBuf(dev,8u*2048u);
        id<MTLBuffer> OP=allocBuf(dev,4u*16u*32u*128u*4u), MP=allocBuf(dev,4u*16u*32u*4u), LP=allocBuf(dev,4u*16u*32u*4u);
        memset(vis.contents, 1, 8u*2048u);
        _Float16 *xp = (_Float16 *)x16.contents; for (int i=0;i<5120*8;i++) xp[i] = (_Float16)(((i*17)%100-50)*0.02f);

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new]; rsd.initialCapacity = 512;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (int i=0;i<5;i++) {
            [rs addAllocation:akp[i].w8]; [rs addAllocation:akp[i].sc]; [rs addAllocation:mkp[i].w8]; [rs addAllocation:mkp[i].sc];
            [rs addAllocation:ga[i].idx]; [rs addAllocation:ga[i].lut]; [rs addAllocation:ga[i].sc];
            [rs addAllocation:rK[i]]; [rs addAllocation:rV[i]];
        }
        [rs addAllocation:x16]; [rs addAllocation:y32]; [rs addAllocation:y32b]; [rs addAllocation:dummy]; [rs addAllocation:cbuf];
        [rs addAllocation:Q16]; [rs addAllocation:ao]; [rs addAllocation:vis]; [rs addAllocation:OP]; [rs addAllocation:MP]; [rs addAllocation:LP];
        [rs commit]; [q4 addResidencySet:rs];

        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new]; atd.maxBufferBindCount = 16;
        id<MTL4CommandAllocator> al = [dev newCommandAllocator]; id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTLSharedEvent> ev = [dev newSharedEvent]; uint64_t val = 0;

        // Warmup
        (void)runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ uint32_t z=0; for(int r=0;r<4;r++) for(int l=0;l<5;l++){ [m->e setComputePipelineState:p_l4]; m4Buf(m,ga[l].idx,0); m4Buf(m,ga[l].lut,1); m4Buf(m,ga[l].sc,2); m4Buf(m,x16,3); m4Buf(m,dummy,4); m4Buf(m,dummy,5); m4Buf(m,y32,6); m4Buf(m,dummy,7); m4Bytes(m,&ga[l].O,4,8); m4Bytes(m,&ga[l].K,4,9); m4Bytes(m,&z,4,10); m4Bytes(m,&z,4,11); [m->e dispatchThreadgroups:MTLSizeMake(ga[l].O/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; } });

        // Parity check of half4 FMA vs baseline
        (void)runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){
            uint32_t z=0;
            [m->e setComputePipelineState:p_b]; m4Buf(m,akp[0].w8,0); m4Buf(m,akp[0].sc,1); m4Buf(m,x16,2); m4Buf(m,dummy,3); m4Buf(m,dummy,4); m4Buf(m,y32,5); m4Bytes(m,&akp[0].O,4,6); m4Bytes(m,&akp[0].K,4,7); m4Bytes(m,&z,4,8); [m->e dispatchThreadgroups:MTLSizeMake(40,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [m->e setComputePipelineState:p_4h]; m4Buf(m,akp[0].w8,0); m4Buf(m,akp[0].sc,1); m4Buf(m,x16,2); m4Buf(m,y32b,3); m4Bytes(m,&akp[0].O,4,4); m4Bytes(m,&akp[0].K,4,5); [m->e dispatchThreadgroups:MTLSizeMake(80,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        });
        float md = 0; float *p1=(float*)y32.contents, *p2=(float*)y32b.contents;
        for (int i=0;i<1280*8;i++) { float d=fabsf(p1[i]-p2[i]); if (d>md) md=d; }

        double tb = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ uint32_t z=0; for(int l=0;l<5;l++) for(int k=0;k<2;k++){ DI8 *w=k?&mkp[l]:&akp[l]; [m->e setComputePipelineState:p_b]; m4Buf(m,w->w8,0); m4Buf(m,w->sc,1); m4Buf(m,x16,2); m4Buf(m,dummy,3); m4Buf(m,dummy,4); m4Buf(m,y32,5); m4Bytes(m,&w->O,4,6); m4Bytes(m,&w->K,4,7); m4Bytes(m,&z,4,8); [m->e dispatchThreadgroups:MTLSizeMake(40,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m);} });
        double t4 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++) for(int k=0;k<2;k++){ DI8 *w=k?&mkp[l]:&akp[l]; [m->e setComputePipelineState:p_4r]; m4Buf(m,w->w8,0); m4Buf(m,w->sc,1); m4Buf(m,x16,2); m4Buf(m,y32,3); m4Bytes(m,&w->O,4,4); m4Bytes(m,&w->K,4,5); [m->e dispatchThreadgroups:MTLSizeMake(80,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m);} });
        double t2h= runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++) for(int k=0;k<2;k++){ DI8 *w=k?&mkp[l]:&akp[l]; [m->e setComputePipelineState:p_2h]; m4Buf(m,w->w8,0); m4Buf(m,w->sc,1); m4Buf(m,x16,2); m4Buf(m,y32,3); m4Bytes(m,&w->O,4,4); m4Bytes(m,&w->K,4,5); [m->e dispatchThreadgroups:MTLSizeMake(160,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m);} });
        double t4h= runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++) for(int k=0;k<2;k++){ DI8 *w=k?&mkp[l]:&akp[l]; [m->e setComputePipelineState:p_4h]; m4Buf(m,w->w8,0); m4Buf(m,w->sc,1); m4Buf(m,x16,2); m4Buf(m,y32,3); m4Bytes(m,&w->O,4,4); m4Bytes(m,&w->K,4,5); [m->e dispatchThreadgroups:MTLSizeMake(80,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m);} });
        printf("5L akp+mkp (65.5 MB, h4 max_diff=%.2e):\n", md);
        printf("  base=%.3f ms (%.0f GB/s) | 4r_f32=%.3f (%.0f) | 2r_h4=%.3f (%.0f) | 4r_h4=%.3f (%.0f GB/s)\n",
               tb, 65.5/tb, t4, 65.5/t4, t2h, 65.5/t2h, t4h, 65.5/t4h);

        id<MTLBuffer> __strong *rKp = rK, *rVp = rV;
        DraftAttnPrm dap8={2048,256,8,0}, dap16={2048,128,16,0};
        double tr8 = runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ [m->e setComputePipelineState:p_attn]; m4Buf(m,Q16,0); m4Buf(m,rKp[l],1); m4Buf(m,rVp[l],2); m4Buf(m,vis,3); m4Buf(m,OP,4); m4Buf(m,MP,5); m4Buf(m,LP,6); m4Bytes(m,&dap8,sizeof(dap8),7); m4Buf(m,ao,8); [m->e dispatchThreadgroups:MTLSizeMake(8,2,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m); [m->e setComputePipelineState:p_amg]; m4Buf(m,OP,0); m4Buf(m,MP,1); m4Buf(m,LP,2); m4Buf(m,ao,3); m4Bytes(m,&dap8.nc,4,4); [m->e dispatchThreadgroups:MTLSizeMake(16,8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m);} });
        double tr16= runT(q4,al,cb,at,cbuf,ev,&val,^(M4Enc *m){ for(int l=0;l<5;l++){ [m->e setComputePipelineState:p_attn]; m4Buf(m,Q16,0); m4Buf(m,rKp[l],1); m4Buf(m,rVp[l],2); m4Buf(m,vis,3); m4Buf(m,OP,4); m4Buf(m,MP,5); m4Buf(m,LP,6); m4Bytes(m,&dap16,sizeof(dap16),7); m4Buf(m,ao,8); [m->e dispatchThreadgroups:MTLSizeMake(16,2,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m); [m->e setComputePipelineState:p_amg]; m4Buf(m,OP,0); m4Buf(m,MP,1); m4Buf(m,LP,2); m4Buf(m,ao,3); m4Bytes(m,&dap16.nc,4,4); [m->e dispatchThreadgroups:MTLSizeMake(16,8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(m);} });
        printf("5L ring attn (W=2048): nc=8 (ck=256)=%.3f ms | nc=16 (ck=128)=%.3f ms\n", tr8, tr16);
    }
    return 0;
}
