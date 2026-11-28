// Clean warm-clock 4-Engine Concurrent Heterogeneous (ANE || GPU) benchmark on M6 Max:
//   Part A: 5L Drafter FFN core (8704 balanced ch/Mac): ANE(3072)||GPU(5632) and ANE(4096)||GPU(4608) vs GPU-only(8704)
//   Part B: 124,160-row TP2 lm_head (head_T8): ANE-only(124K) vs GPU-only(124K) vs ANE(62K)||GPU(62K) vs ANE(52K)||GPU(72K)
// Uses back-to-back bursts (no idle gaps!) + atomic spin-wait ANE thread + NEON FP16 sum for true zero-jitter timing.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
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

typedef void *(*fn_model_load)(const char *, int32_t, int32_t, char *, int32_t);
typedef void *(*fn_func_load)(void *, const char *, char *, int32_t);
typedef int32_t (*fn_func_desc)(void *, char *, int32_t);
typedef void *(*fn_buf_create)(int32_t, int32_t, const int64_t *, const int64_t *, char *, int32_t);
typedef void *(*fn_buf_addr)(void *);
typedef void *(*fn_bind_create)(void *, int32_t, const char **, void **, int32_t, const char **, void **,
                                int32_t, const char **, void **, char *, int32_t);
typedef int32_t (*fn_run)(int32_t, void **, double *, char *, int32_t);

static struct {
    void *h;
    fn_model_load model_load; fn_func_load func_load; fn_func_desc func_desc;
    fn_buf_create buf_create; fn_buf_addr buf_addr; fn_bind_create bind_create; fn_run run;
} CAI;

static void loadCAI(void) {
    const char *p = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge/coreai/swift_bridge/libcoreai_bridge.dylib";
    CAI.h = dlopen(p, RTLD_NOW | RTLD_GLOBAL);
    if (!CAI.h) { fprintf(stderr, "dlopen err: %s\n", dlerror()); exit(1); }
    CAI.model_load = dlsym(CAI.h, "cai_model_load"); CAI.func_load = dlsym(CAI.h, "cai_function_load");
    CAI.func_desc  = dlsym(CAI.h, "cai_function_describe"); CAI.buf_create = dlsym(CAI.h, "cai_buffer_create");
    CAI.buf_addr   = dlsym(CAI.h, "cai_buffer_address"); CAI.bind_create = dlsym(CAI.h, "cai_binding_create");
    CAI.run        = dlsym(CAI.h, "cai_run");
}

static void parseIO(void *fn, int64_t xsh[4], int64_t xst[4], int *xrk, int64_t ysh[4], int64_t yst[4], int *yrk, char in_nm[32], char out_nm[32]) {
    int n = CAI.func_desc(fn, NULL, 0);
    char *b = calloc((size_t)n + 32, 1);
    CAI.func_desc(fn, b, n + 32);
    NSDictionary *d = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:b length:strlen(b)] options:0 error:nil];
    free(b);
    NSDictionary *di = d[@"inputs"][0], *do_ = d[@"outputs"][0];
    strncpy(in_nm, [di[@"name"] UTF8String], 31); strncpy(out_nm, [do_[@"name"] UTF8String], 31);
    NSArray *ins = di[@"shape"], *ist = di[@"strides"], *outs = do_[@"shape"], *ost = do_[@"strides"];
    *xrk = (int)ins.count; *yrk = (int)outs.count;
    for (int i = 0; i < *xrk; i++) { xsh[i] = [ins[i] longLongValue]; xst[i] = [ist[i] longLongValue]; }
    for (int i = 0; i < *yrk; i++) { ysh[i] = [outs[i] longLongValue]; yst[i] = [ost[i] longLongValue]; }
}

// Fast NEON pack m[5120, 8] -> ANE strided buffer (stride xst1 >= 8)
static inline void neonPack8(const _Float16 *src, _Float16 *dst, int64_t xst1) {
    if (xst1 == 8) { memcpy(dst, src, 5120u * 16u); return; }
    for (int c = 0; c < 5120; c++) {
        float16x8_t v = vld1q_f16((const __fp16 *)(src + (size_t)c * 8u));
        vst1q_f16((__fp16 *)(dst + (size_t)c * (size_t)xst1), v);
    }
}
// Fast NEON FP16 accumulate: gpu_out[5120, 8] += ane_out[5120, yst1]
static inline void neonAddAne8(_Float16 *gout, const _Float16 *aout, int64_t yst1) {
    for (int c = 0; c < 5120; c++) {
        float16x8_t vg = vld1q_f16((const __fp16 *)(gout + (size_t)c * 8u));
        float16x8_t va = vld1q_f16((const __fp16 *)(aout + (size_t)c * (size_t)yst1));
        vst1q_f16((__fp16 *)(gout + (size_t)c * 8u), vaddq_f16(vg, va));
    }
}

// Atomic spin-wait worker thread (~0.3 us launch latency!)
typedef struct {
    _Atomic int state; // 0=idle, 1=run, 2=quit
    void *bind;
    const _Float16 *src_m;
    _Float16 *ane_in;
    int64_t xst1;
} SpinAne;

static void *spinAneMain(void *arg) {
    SpinAne *w = (SpinAne *)arg;
    char err[1024];
    for (;;) {
        int s;
        while ((s = atomic_load_explicit(&w->state, memory_order_acquire)) == 0) {}
        if (s == 2) break;
        if (w->src_m && w->ane_in) neonPack8(w->src_m, w->ane_in, w->xst1);
        if (CAI.run(1, &w->bind, NULL, err, sizeof err) != 0) { fprintf(stderr, "CAI.run err: %s\n", err); exit(1); }
        atomic_store_explicit(&w->state, 0, memory_order_release);
    }
    return NULL;
}

static id<MTLBuffer> allocBuf(id<MTLDevice> dev, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:(n < 64 ? 64 : n) options:MTLResourceStorageModeShared];
    memset(b.contents, 0, n);
    return b;
}
typedef struct { id<MTLBuffer> idx, lut, sc; uint32_t O, K; } DLut4;
static DLut4 makeLut4(id<MTLDevice> dev, uint32_t O, uint32_t K) {
    DLut4 w;
    w.idx = allocBuf(dev, (size_t)O * (size_t)K / 2u);
    w.lut = allocBuf(dev, 32u);
    w.sc  = allocBuf(dev, (size_t)O * 2u);
    // Fill with non-zero pattern so hardware never compresses zero pages!
    memset(w.idx.contents, 0x5A, (size_t)O * (size_t)K / 2u);
    _Float16 *lp = (_Float16 *)w.lut.contents;
    for (int i = 0; i < 16; i++) lp[i] = (_Float16)((i - 7.5f) * 0.1f);
    _Float16 *sp = (_Float16 *)w.sc.contents;
    for (uint32_t i = 0; i < O; i++) sp[i] = (_Float16)0.05f;
    w.O = O; w.K = K;
    return w;
}

typedef struct {
    __unsafe_unretained id<MTL4ComputeCommandEncoder> e;
    __unsafe_unretained id<MTL4ArgumentTable> at;
    uint8_t *cp; uint64_t cgpu; uint32_t coff;
} M4Enc;
static inline void m4Buf(M4Enc *m, id<MTLBuffer> b, NSUInteger idx) { [m->at setAddress:b.gpuAddress atIndex:idx]; }
static inline void m4Bytes(M4Enc *m, const void *src, size_t len, NSUInteger idx) {
    uint32_t o = (m->coff + 15u) & ~15u; memcpy(m->cp + o, src, len);
    [m->at setAddress:(m->cgpu + (uint64_t)o) atIndex:idx]; m->coff = o + (uint32_t)len;
}
static inline void m4Bar(M4Enc *m) {
    [m->e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
}

typedef struct {
    void *model;
    void *fns[5], *binds[5], *xbufs[5], *ybufs[5];
    int64_t xst1, yst1;
    int nf;
} AnePack;

static AnePack loadAnePack(const char *path, const char **names, int nf) {
    AnePack p; memset(&p, 0, sizeof p); p.nf = nf;
    char err[2048] = {0};
    p.model = CAI.model_load(path, 0, 1, err, sizeof err);
    if (!p.model) { fprintf(stderr, "model_load %s: %s\n", path, err); exit(1); }
    for (int i = 0; i < nf; i++) {
        p.fns[i] = CAI.func_load(p.model, names[i], err, sizeof err);
        if (!p.fns[i]) { fprintf(stderr, "func_load %s/%s: %s\n", path, names[i], err); exit(1); }
        int64_t xsh[4]={0}, xst[4]={0}, ysh[4]={0}, yst[4]={0}; int xrk=0, yrk=0; char inm[32] = {0}, onm[32] = {0};
        parseIO(p.fns[i], xsh, xst, &xrk, ysh, yst, &yrk, inm, onm);
        p.xst1 = (xrk >= 4) ? xst[1] : xst[0]; p.yst1 = (yrk >= 4) ? yst[1] : yst[0];
        p.xbufs[i] = CAI.buf_create(0, xrk, xsh, xst, err, sizeof err);
        p.ybufs[i] = CAI.buf_create(0, yrk, ysh, yst, err, sizeof err);
        const char *in_n[1] = {inm}, *out_n[1] = {onm};
        p.binds[i] = CAI.bind_create(p.fns[i], 1, in_n, &p.xbufs[i], 1, out_n, &p.ybufs[i], 0, NULL, NULL, err, sizeof err);
    }
    return p;
}

static double benchBurst(int warmup, int iters, void (^body)(void)) {
    double ts[40]; if (iters > 40) iters = 40;
    for (int it = -warmup; it < iters; it++) {
        double t0 = now_us();
        body();
        double dt = (now_us() - t0) / 1e3;
        if (it >= 0) ts[it] = dt;
    }
    qsort(ts, (size_t)iters, sizeof(double), cmp_double);
    return ts[iters / 2];
}

int main(void) {
    @autoreleasepool {
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2", 0);
        loadCAI();

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *merr = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/tp2/src/tp2_mix_v2.metal"
                                                  encoding:NSUTF8StringEncoding error:&merr];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.preprocessorMacros = @{@"T_VAL": @8};
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&merr];
        id<MTLComputePipelineState> p_1sg = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lut4_mmT_lr_sg1_32"] error:&merr];
        id<MTLComputePipelineState> p_2sg = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lut4_mmT_lr_2sg_32"] error:&merr];
        id<MTLComputePipelineState> p_4sg = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lut4_mmT_lr_4sg_32"] error:&merr];
        id<MTLComputePipelineState> p_sw  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"draft_swiglu_f16"] error:&merr];

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new]; rsd.initialCapacity = 1024;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&merr];
        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new]; atd.maxBufferBindCount = 16;
        id<MTL4CommandAllocator> al = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&merr];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        __block uint64_t val = 0;

        id<MTLBuffer> g0_16 = allocBuf(dev, 5120u*8u*2u), ffn_g32 = allocBuf(dev, 9216u*8u*4u);
        id<MTLBuffer> ffn_u32 = allocBuf(dev, 9216u*8u*4u), ffn_a16 = allocBuf(dev, 9216u*8u*2u);
        id<MTLBuffer> mix_send = allocBuf(dev, 5120u*8u*2u), dummy = allocBuf(dev, 256u), cbuf = allocBuf(dev, 65536u);
        id<MTLBuffer> head_out16 = allocBuf(dev, 124160u*8u*2u);
        [rs addAllocation:g0_16]; [rs addAllocation:ffn_g32]; [rs addAllocation:ffn_u32]; [rs addAllocation:ffn_a16];
        [rs addAllocation:mix_send]; [rs addAllocation:dummy]; [rs addAllocation:cbuf]; [rs addAllocation:head_out16];

        // Allocate FFN GPU weights for 8704, 5632, 4608 AND head GPU weights for 124160, 72064, 62080
        DLut4 g8704[5], u8704[5], d8704[5];
        DLut4 g5632[5], u5632[5], d5632[5];
        DLut4 g4608[5], u4608[5], d4608[5];
        void (^addL)(DLut4) = ^(DLut4 w) { [rs addAllocation:w.idx]; [rs addAllocation:w.lut]; [rs addAllocation:w.sc]; };
        for (int i = 0; i < 5; i++) {
            g8704[i] = makeLut4(dev, 8704u, 5120u); u8704[i] = makeLut4(dev, 8704u, 5120u); d8704[i] = makeLut4(dev, 5120u, 8704u);
            g5632[i] = makeLut4(dev, 5632u, 5120u); u5632[i] = makeLut4(dev, 5632u, 5120u); d5632[i] = makeLut4(dev, 5120u, 5632u);
            g4608[i] = makeLut4(dev, 4608u, 5120u); u4608[i] = makeLut4(dev, 4608u, 5120u); d4608[i] = makeLut4(dev, 5120u, 4608u);
            addL(g8704[i]); addL(u8704[i]); addL(d8704[i]);
            addL(g5632[i]); addL(u5632[i]); addL(d5632[i]);
            addL(g4608[i]); addL(u4608[i]); addL(d4608[i]);
        }
        DLut4 h124k = makeLut4(dev, 124160u, 5120u); addL(h124k);
        DLut4 h72k  = makeLut4(dev,  72064u, 5120u); addL(h72k);
        DLut4 h62k  = makeLut4(dev,  62080u, 5120u); addL(h62k);
        [rs commit]; [q4 addResidencySet:rs];

        void (^encLut4)(M4Enc *, id<MTLComputePipelineState>, NSUInteger, const DLut4 *, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t) =
        ^(M4Enc *m, id<MTLComputePipelineState> pso, NSUInteger nth, const DLut4 *w, id<MTLBuffer> x, id<MTLBuffer> o32, id<MTLBuffer> o16, uint32_t wf16) {
            uint32_t zero = 0u;
            [m->e setComputePipelineState:pso];
            m4Buf(m, w->idx, 0); m4Buf(m, w->lut, 1); m4Buf(m, w->sc, 2); m4Buf(m, x, 3);
            m4Buf(m, dummy, 4); m4Buf(m, dummy, 5); m4Buf(m, o32, 6); m4Buf(m, o16, 7);
            m4Bytes(m, &w->O, 4, 8); m4Bytes(m, &w->K, 4, 9); m4Bytes(m, &zero, 4, 10); m4Bytes(m, &wf16, 4, 11);
            [m->e dispatchThreadgroups:MTLSizeMake(w->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        };
        void (^runGpuFfn1)(const DLut4 *, const DLut4 *, const DLut4 *, uint32_t) =
        ^(const DLut4 *g, const DLut4 *u, const DLut4 *d, uint32_t F) {
            [al reset]; [cb beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setArgumentTable:at];
            M4Enc m = {e, at, (uint8_t *)cbuf.contents, cbuf.gpuAddress, 0u};
            encLut4(&m, p_1sg, 32, g, g0_16, ffn_g32, dummy, 0u);
            encLut4(&m, p_1sg, 32, u, g0_16, ffn_u32, dummy, 0u);
            m4Bar(&m);
            uint32_t fn = F * 8u;
            [e setComputePipelineState:p_sw]; m4Buf(&m, ffn_g32, 0); m4Buf(&m, ffn_u32, 1); m4Buf(&m, ffn_a16, 2); m4Bytes(&m, &fn, 4, 3);
            [e dispatchThreadgroups:MTLSizeMake((fn + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            m4Bar(&m);
            encLut4(&m, p_2sg, 64, d, ffn_a16, dummy, mix_send, 1u);
            [e endEncoding]; [cb endCommandBuffer];
            uint64_t v = ++val; [q4 commit:&cb count:1]; [q4 signalEvent:ev value:v];
            while (ev.signaledValue < v) {}
        };
        void (^runGpuHead)(const DLut4 *, id<MTLComputePipelineState>, NSUInteger) =
        ^(const DLut4 *h, id<MTLComputePipelineState> pso, NSUInteger nth) {
            [al reset]; [cb beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setArgumentTable:at];
            M4Enc m = {e, at, (uint8_t *)cbuf.contents, cbuf.gpuAddress, 0u};
            encLut4(&m, pso, nth, h, g0_16, dummy, head_out16, 1u);
            [e endEncoding]; [cb endCommandBuffer];
            uint64_t v = ++val; [q4 commit:&cb count:1]; [q4 signalEvent:ev value:v];
            while (ev.signaledValue < v) {}
        };

        // Start spin-wait ANE thread
        SpinAne sa; memset(&sa, 0, sizeof sa); atomic_init(&sa.state, 0);
        pthread_t th; pthread_create(&th, NULL, spinAneMain, &sa);

        const char *c5[5] = {"c0","c1","c2","c3","c4"};
        const char *h1[1] = {"h8"};
        const char *ht8[1] = {"head_T8"};
        AnePack aF3072 = loadAnePack("/tmp/tp2_draft_ane_bench/ffn_core_5l_F3072.aimodel", c5, 5);
        AnePack aF4096 = loadAnePack("/tmp/tp2_draft_ane_bench/ffn_core_5l_F4096.aimodel", c5, 5);
        AnePack aH124k = loadAnePack("/Users/anemll/tp2deploy/tp0/ane/head_tp0_half.aimodel", ht8, 1);
        AnePack aH62k  = loadAnePack("/tmp/tp2_draft_ane_bench/head_T8_62k.aimodel", h1, 1);
        AnePack aH52k  = loadAnePack("/tmp/tp2_draft_ane_bench/head_T8_52k.aimodel", h1, 1);

        char err[1024];
        DLut4 *g8704_p = g8704, *u8704_p = u8704, *d8704_p = d8704;
        DLut4 *g5632_p = g5632, *u5632_p = u5632, *d5632_p = d5632;
        DLut4 *g4608_p = g4608, *u4608_p = u4608, *d4608_p = d4608;
        SpinAne *sap = &sa;

        // Warmup GPU clocks!
        (void)benchBurst(0, 40, ^{ for (int i=0;i<5;i++) runGpuFfn1(&g8704_p[i], &u8704_p[i], &d8704_p[i], 8704u); });

        double t_g8704 = benchBurst(10, 25, ^{ for (int i=0;i<5;i++) runGpuFfn1(&g8704_p[i], &u8704_p[i], &d8704_p[i], 8704u); });
        double t_g5632 = benchBurst(10, 25, ^{ for (int i=0;i<5;i++) runGpuFfn1(&g5632_p[i], &u5632_p[i], &d5632_p[i], 5632u); });
        double t_g4608 = benchBurst(10, 25, ^{ for (int i=0;i<5;i++) runGpuFfn1(&g4608_p[i], &u4608_p[i], &d4608_p[i], 4608u); });

        AnePack *p3072 = &aF3072, *p4096 = &aF4096;
        double t_a3072 = benchBurst(10, 25, ^{ char e[512]; for (int i=0;i<5;i++) CAI.run(1, &p3072->binds[i], NULL, e, sizeof e); });
        double t_a4096 = benchBurst(10, 25, ^{ char e[512]; for (int i=0;i<5;i++) CAI.run(1, &p4096->binds[i], NULL, e, sizeof e); });

        // Warmup GPU again right before concurrent burst!
        (void)benchBurst(0, 20, ^{ for (int i=0;i<5;i++) runGpuFfn1(&g5632_p[i], &u5632_p[i], &d5632_p[i], 5632u); });
        double t_c3072 = benchBurst(10, 25, ^{
            for (int i = 0; i < 5; i++) {
                sap->bind = p3072->binds[i]; sap->src_m = (const _Float16 *)g0_16.contents;
                sap->ane_in = (_Float16 *)CAI.buf_addr(p3072->xbufs[i]); sap->xst1 = p3072->xst1;
                atomic_store_explicit(&sap->state, 1, memory_order_release);
                runGpuFfn1(&g5632_p[i], &u5632_p[i], &d5632_p[i], 5632u);
                while (atomic_load_explicit(&sap->state, memory_order_acquire) != 0) {}
                neonAddAne8((_Float16 *)mix_send.contents, (const _Float16 *)CAI.buf_addr(p3072->ybufs[i]), p3072->yst1);
            }
        });
        double t_c4096 = benchBurst(10, 25, ^{
            for (int i = 0; i < 5; i++) {
                sap->bind = p4096->binds[i]; sap->src_m = (const _Float16 *)g0_16.contents;
                sap->ane_in = (_Float16 *)CAI.buf_addr(p4096->xbufs[i]); sap->xst1 = p4096->xst1;
                atomic_store_explicit(&sap->state, 1, memory_order_release);
                runGpuFfn1(&g4608_p[i], &u4608_p[i], &d4608_p[i], 4608u);
                while (atomic_load_explicit(&sap->state, memory_order_acquire) != 0) {}
                neonAddAne8((_Float16 *)mix_send.contents, (const _Float16 *)CAI.buf_addr(p4096->ybufs[i]), p4096->yst1);
            }
        });

        double mb_f = 5.0 * 3.0 * 8704.0 * 5120.0 * 0.5 / 1e6;
        printf("=== PART A: 5L DRAFTER FFN CORE (Balanced 8704 ch/Mac = %.1f MB/Mac, %.1f MB 2-Mac) ===\n", mb_f, 2*mb_f);
        printf("  GPU-only 8704 ch (1sg/2sg):           %.3f ms  (%.0f GB/s 1-Mac | %.0f GB/s 2-Mac)\n", t_g8704, mb_f/t_g8704, 2*mb_f/t_g8704);
        printf("  Split 3072 ANE / 5632 GPU alone:      ANE=%.3f ms | GPU=%.3f ms\n", t_a3072, t_g5632);
        printf("  CONCURRENT ANE(3072) || GPU(5632):    %.3f ms  (%.0f GB/s 1-Mac | %.0f GB/s 2-Mac) -> %.2fx vs GPU-only!\n",
               t_c3072, mb_f/t_c3072, 2*mb_f/t_c3072, t_g8704/t_c3072);
        printf("  Split 4096 ANE / 4608 GPU alone:      ANE=%.3f ms | GPU=%.3f ms\n", t_a4096, t_g4608);
        printf("  CONCURRENT ANE(4096) || GPU(4608):    %.3f ms  (%.0f GB/s 1-Mac | %.0f GB/s 2-Mac) -> %.2fx vs GPU-only!\n\n",
               t_c4096, mb_f/t_c4096, 2*mb_f/t_c4096, t_g8704/t_c4096);

        // PART B: lm_head (124,160 x 5120 = 317.85 MB/Mac, 635.7 MB 2-Mac!)
        AnePack *pH124 = &aH124k, *pH62 = &aH62k, *pH52 = &aH52k;
        double t_ha124 = benchBurst(10, 25, ^{ char e[512]; CAI.run(1, &pH124->binds[0], NULL, e, sizeof e); });
        double t_ha62  = benchBurst(10, 25, ^{ char e[512]; CAI.run(1, &pH62->binds[0],  NULL, e, sizeof e); });
        double t_ha52  = benchBurst(10, 25, ^{ char e[512]; CAI.run(1, &pH52->binds[0],  NULL, e, sizeof e); });

        (void)benchBurst(0, 25, ^{ runGpuHead(&h124k, p_1sg, 32); });
        double t_hg124_1 = benchBurst(10, 25, ^{ runGpuHead(&h124k, p_1sg, 32); });
        double t_hg124_2 = benchBurst(10, 25, ^{ runGpuHead(&h124k, p_2sg, 64); });
        double t_hg124_4 = benchBurst(10, 25, ^{ runGpuHead(&h124k, p_4sg, 128); });
        double t_hg62    = benchBurst(10, 25, ^{ runGpuHead(&h62k,  p_1sg, 32); });
        double t_hg72    = benchBurst(10, 25, ^{ runGpuHead(&h72k,  p_1sg, 32); });

        double t_hc62 = benchBurst(10, 25, ^{
            sap->bind = pH62->binds[0]; sap->src_m = (const _Float16 *)g0_16.contents;
            sap->ane_in = (_Float16 *)CAI.buf_addr(pH62->xbufs[0]); sap->xst1 = pH62->xst1;
            atomic_store_explicit(&sap->state, 1, memory_order_release);
            runGpuHead(&h62k, p_1sg, 32);
            while (atomic_load_explicit(&sap->state, memory_order_acquire) != 0) {}
        });
        double t_hc52 = benchBurst(10, 25, ^{
            sap->bind = pH52->binds[0]; sap->src_m = (const _Float16 *)g0_16.contents;
            sap->ane_in = (_Float16 *)CAI.buf_addr(pH52->xbufs[0]); sap->xst1 = pH52->xst1;
            atomic_store_explicit(&sap->state, 1, memory_order_release);
            runGpuHead(&h72k, p_1sg, 32);
            while (atomic_load_explicit(&sap->state, memory_order_acquire) != 0) {}
        });

        double mb_h = 124160.0 * 5120.0 * 0.5 / 1e6; // 317.85 MB/Mac
        printf("=== PART B: TP2 LM_HEAD T=8 (124,160 rows/Mac = %.1f MB/Mac, %.1f MB 2-Mac) ===\n", mb_h, 2*mb_h);
        printf("  2x ANE-only (124K rows, live):        %.3f ms  (%.0f GB/s 1-Mac | %.0f GB/s 2-Mac)\n", t_ha124, mb_h/t_ha124, 2*mb_h/t_ha124);
        printf("  2x GPU-only (124K rows, 1/2/4sg):     %.3f / %.3f / %.3f ms  (best %.0f GB/s 1-Mac | %.0f GB/s 2-Mac)\n",
               t_hg124_1, t_hg124_2, t_hg124_4, mb_h/t_hg124_1, 2*mb_h/t_hg124_1);
        printf("  Split 62K ANE / 62K GPU alone:        ANE=%.3f ms | GPU=%.3f ms\n", t_ha62, t_hg62);
        printf("  CONCURRENT ANE(62K) || GPU(62K):      %.3f ms  (%.0f GB/s 1-Mac | %.0f GB/s 2-Mac) -> %.2fx vs ANE-only!\n",
               t_hc62, mb_h/t_hc62, 2*mb_h/t_hc62, t_ha124/t_hc62);
        printf("  Split 52K ANE / 72K GPU alone:        ANE=%.3f ms | GPU=%.3f ms\n", t_ha52, t_hg72);
        printf("  CONCURRENT ANE(52K) || GPU(72K):      %.3f ms  (%.0f GB/s 1-Mac | %.0f GB/s 2-Mac) -> %.2fx vs ANE-only!\n",
               t_hc52, mb_h/t_hc52, 2*mb_h/t_hc52, t_ha124/t_hc52);

        atomic_store_explicit(&sa.state, 2, memory_order_release);
        pthread_join(th, NULL);
    }
    return 0;
}
