// Diagnostic: measure exact inside-loop GPU time vs ANE time during CONCURRENT execution!
// Tests:
//   1. Known-ANE head_tp0_half (124K) || GPU h62k (62K) — proves whether ANE and GPU truly overlap on M6 Max!
//   2. head_T8_62k || GPU h62k — checks if head_T8_62k actually ran on ANE or fell back to GPU!
//   3. ffn_core_5l_F4096 (ANE) || GPU 4608 (warm-clocked with ka_spin!) — exact GPU vs ANE time inside concurrency!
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
    CAI.model_load = dlsym(CAI.h, "cai_model_load"); CAI.func_load = dlsym(CAI.h, "cai_function_load");
    CAI.func_desc  = dlsym(CAI.h, "cai_function_describe"); CAI.buf_create = dlsym(CAI.h, "cai_buffer_create");
    CAI.buf_addr   = dlsym(CAI.h, "cai_buffer_address"); CAI.bind_create = dlsym(CAI.h, "cai_binding_create");
    CAI.run        = dlsym(CAI.h, "cai_run");
}

typedef struct {
    void *model, *fns[5], *binds[5], *xbufs[5], *ybufs[5];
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
        int n = CAI.func_desc(p.fns[i], NULL, 0);
        char *b = calloc((size_t)n + 32, 1); CAI.func_desc(p.fns[i], b, n + 32);
        NSDictionary *d = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:b length:strlen(b)] options:0 error:nil];
        free(b);
        NSDictionary *di = d[@"inputs"][0], *do_ = d[@"outputs"][0];
        NSArray *ins = di[@"shape"], *ist = di[@"strides"], *outs = do_[@"shape"], *ost = do_[@"strides"];
        int64_t xsh[4]={0}, xst[4]={0}, ysh[4]={0}, yst[4]={0};
        int xrk = (int)ins.count, yrk = (int)outs.count;
        for (int k = 0; k < xrk; k++) { xsh[k] = [ins[k] longLongValue]; xst[k] = [ist[k] longLongValue]; }
        for (int k = 0; k < yrk; k++) { ysh[k] = [outs[k] longLongValue]; yst[k] = [ost[k] longLongValue]; }
        p.xst1 = (xrk >= 4) ? xst[1] : xst[0]; p.yst1 = (yrk >= 4) ? yst[1] : yst[0];
        p.xbufs[i] = CAI.buf_create(0, xrk, xsh, xst, err, sizeof err);
        p.ybufs[i] = CAI.buf_create(0, yrk, ysh, yst, err, sizeof err);
        const char *in_n[1] = {[di[@"name"] UTF8String]}, *out_n[1] = {[do_[@"name"] UTF8String]};
        p.binds[i] = CAI.bind_create(p.fns[i], 1, in_n, &p.xbufs[i], 1, out_n, &p.ybufs[i], 0, NULL, NULL, err, sizeof err);
    }
    return p;
}

typedef struct {
    _Atomic int state;
    void *bind;
    double last_ms;
} SpinAne;

static void *spinAneMain(void *arg) {
    SpinAne *w = (SpinAne *)arg; char err[1024];
    for (;;) {
        int s; while ((s = atomic_load_explicit(&w->state, memory_order_acquire)) == 0) {}
        if (s == 2) break;
        double t0 = now_us();
        if (CAI.run(1, &w->bind, NULL, err, sizeof err) != 0) { fprintf(stderr, "CAI err: %s\n", err); exit(1); }
        w->last_ms = (now_us() - t0) / 1e3;
        atomic_store_explicit(&w->state, 0, memory_order_release);
    }
    return NULL;
}

static id<MTLBuffer> allocBuf(id<MTLDevice> dev, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:(n < 64 ? 64 : n) options:MTLResourceStorageModeShared];
    memset(b.contents, 0x5A, n);
    return b;
}
typedef struct { id<MTLBuffer> idx, lut, sc; uint32_t O, K; } DLut4;
static DLut4 makeLut4(id<MTLDevice> dev, uint32_t O, uint32_t K) {
    DLut4 w = { allocBuf(dev, (size_t)O*K/2u), allocBuf(dev, 32u), allocBuf(dev, (size_t)O*2u), O, K };
    _Float16 *lp = (_Float16 *)w.lut.contents; for (int i=0;i<16;i++) lp[i] = (_Float16)((i-7.5f)*0.1f);
    _Float16 *sp = (_Float16 *)w.sc.contents; for (uint32_t i=0;i<O;i++) sp[i] = (_Float16)0.05f;
    return w;
}

typedef struct { __unsafe_unretained id<MTL4ComputeCommandEncoder> e; __unsafe_unretained id<MTL4ArgumentTable> at; uint8_t *cp; uint64_t cgpu; uint32_t coff; } M4Enc;
static inline void m4Buf(M4Enc *m, id<MTLBuffer> b, NSUInteger idx) { [m->at setAddress:b.gpuAddress atIndex:idx]; }
static inline void m4Bytes(M4Enc *m, const void *src, size_t len, NSUInteger idx) {
    uint32_t o = (m->coff + 15u) & ~15u; memcpy(m->cp + o, src, len);
    [m->at setAddress:(m->cgpu + (uint64_t)o) atIndex:idx]; m->coff = o + (uint32_t)len;
}
static inline void m4Bar(M4Enc *m) {
    [m->e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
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
        opts.languageVersion = MTLLanguageVersion4_0; opts.preprocessorMacros = @{@"T_VAL": @8};
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&merr];
        id<MTLComputePipelineState> p_1sg = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lut4_mmT_lr_sg1_32"] error:&merr];
        id<MTLComputePipelineState> p_sw  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"draft_swiglu_f16"] error:&merr];

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new]; rsd.initialCapacity = 512;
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
        id<MTLBuffer> head_out = allocBuf(dev, 124160u*8u*2u);
        [rs addAllocation:g0_16]; [rs addAllocation:ffn_g32]; [rs addAllocation:ffn_u32]; [rs addAllocation:ffn_a16];
        [rs addAllocation:mix_send]; [rs addAllocation:dummy]; [rs addAllocation:cbuf]; [rs addAllocation:head_out];

        DLut4 h62 = makeLut4(dev, 62080u, 5120u);
        DLut4 g46[5], u46[5], d46[5];
        void (^addL)(DLut4) = ^(DLut4 w) { [rs addAllocation:w.idx]; [rs addAllocation:w.lut]; [rs addAllocation:w.sc]; };
        addL(h62);
        for (int i=0;i<5;i++) { g46[i]=makeLut4(dev,4608u,5120u); u46[i]=makeLut4(dev,4608u,5120u); d46[i]=makeLut4(dev,5120u,4608u); addL(g46[i]); addL(u46[i]); addL(d46[i]); }
        [rs commit]; [q4 addResidencySet:rs];

        void (^encLut4)(M4Enc *, const DLut4 *, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t) =
        ^(M4Enc *m, const DLut4 *w, id<MTLBuffer> x, id<MTLBuffer> o32, id<MTLBuffer> o16, uint32_t wf16) {
            uint32_t zero = 0u;
            [m->e setComputePipelineState:p_1sg];
            m4Buf(m, w->idx, 0); m4Buf(m, w->lut, 1); m4Buf(m, w->sc, 2); m4Buf(m, x, 3);
            m4Buf(m, dummy, 4); m4Buf(m, dummy, 5); m4Buf(m, o32, 6); m4Buf(m, o16, 7);
            m4Bytes(m, &w->O, 4, 8); m4Bytes(m, &w->K, 4, 9); m4Bytes(m, &zero, 4, 10); m4Bytes(m, &wf16, 4, 11);
            [m->e dispatchThreadgroups:MTLSizeMake(w->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };
        double (^runH62)(void) = ^double{
            double t0 = now_us();
            [al reset]; [cb beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setArgumentTable:at];
            M4Enc m = {e, at, (uint8_t *)cbuf.contents, cbuf.gpuAddress, 0u};
            encLut4(&m, &h62, g0_16, dummy, head_out, 1u);
            [e endEncoding]; [cb endCommandBuffer];
            uint64_t v = ++val; [q4 commit:&cb count:1]; [q4 signalEvent:ev value:v];
            while (ev.signaledValue < v) {}
            return (now_us() - t0) / 1e3;
        };

        const char *ht8[1] = {"head_T8"}, *h1[1] = {"h8"}, *c5[5] = {"c0","c1","c2","c3","c4"};
        AnePack aH124 = loadAnePack("/Users/anemll/tp2deploy/tp0/ane/head_tp0_half.aimodel", ht8, 1);
        AnePack aH62  = loadAnePack("/tmp/tp2_draft_ane_bench/head_T8_62k.aimodel", h1, 1);
        AnePack aF4k  = loadAnePack("/tmp/tp2_draft_ane_bench/ffn_core_5l_F4096.aimodel", c5, 5);

        SpinAne sa; memset(&sa, 0, sizeof sa); atomic_init(&sa.state, 0);
        pthread_t th; pthread_create(&th, NULL, spinAneMain, &sa);

        // Warm GPU
        for (int i=0;i<30;i++) (void)runH62();
        double tg_solo = 0; for (int i=0;i<15;i++) tg_solo += runH62(); tg_solo /= 15.0;
        printf("GPU h62k SOLO:                        %.3f ms\n", tg_solo);

        // Test 1: Known-ANE head_tp0_half (124K) solo vs concurrent with GPU h62k
        char err[512];
        for (int i=0;i<5;i++) CAI.run(1, &aH124.binds[0], NULL, err, sizeof err);
        double ta124_solo = 0;
        for (int i=0;i<15;i++) { double t0=now_us(); CAI.run(1, &aH124.binds[0], NULL, err, sizeof err); ta124_solo += (now_us()-t0)/1e3; }
        ta124_solo /= 15.0;
        double tw=0, tg=0, ta=0;
        for (int i=0;i<15;i++) {
            double t0 = now_us();
            sa.bind = aH124.binds[0]; atomic_store_explicit(&sa.state, 1, memory_order_release);
            double dg = runH62();
            while (atomic_load_explicit(&sa.state, memory_order_acquire) != 0) {}
            tw += (now_us()-t0)/1e3; tg += dg; ta += sa.last_ms;
        }
        printf("TEST 1 [Known-ANE head124K || GPU h62K]: solo(ANE=%.3f, GPU=%.3f) -> CONC wall=%.3f ms (inside: ANE=%.3f, GPU=%.3f)\n",
               ta124_solo, tg_solo, tw/15, ta/15, tg/15);

        // Test 2: head_T8_62k || GPU h62k
        for (int i=0;i<5;i++) CAI.run(1, &aH62.binds[0], NULL, err, sizeof err);
        double ta62_solo = 0;
        for (int i=0;i<15;i++) { double t0=now_us(); CAI.run(1, &aH62.binds[0], NULL, err, sizeof err); ta62_solo += (now_us()-t0)/1e3; }
        ta62_solo /= 15.0;
        tw=0; tg=0; ta=0;
        for (int i=0;i<15;i++) {
            double t0 = now_us();
            sa.bind = aH62.binds[0]; atomic_store_explicit(&sa.state, 1, memory_order_release);
            double dg = runH62();
            while (atomic_load_explicit(&sa.state, memory_order_acquire) != 0) {}
            tw += (now_us()-t0)/1e3; tg += dg; ta += sa.last_ms;
        }
        printf("TEST 2 [Export head62K     || GPU h62K]: solo(ANE=%.3f, GPU=%.3f) -> CONC wall=%.3f ms (inside: ANE=%.3f, GPU=%.3f)\n",
               ta62_solo, tg_solo, tw/15, ta/15, tg/15);

        // Test 3: ffn_core_5l_F4096 || GPU 4608 (5 layers)
        DLut4 *g46p = g46, *u46p = u46, *d46p = d46;
        double (^runF46)(int) = ^double(int l){
            double t0 = now_us();
            [al reset]; [cb beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setArgumentTable:at];
            M4Enc m = {e, at, (uint8_t *)cbuf.contents, cbuf.gpuAddress, 0u};
            encLut4(&m, &g46p[l], g0_16, ffn_g32, dummy, 0u);
            encLut4(&m, &u46p[l], g0_16, ffn_u32, dummy, 0u); m4Bar(&m);
            uint32_t fn = 4608u * 8u;
            [e setComputePipelineState:p_sw]; m4Buf(&m, ffn_g32, 0); m4Buf(&m, ffn_u32, 1); m4Buf(&m, ffn_a16, 2); m4Bytes(&m, &fn, 4, 3);
            [e dispatchThreadgroups:MTLSizeMake((fn+255u)/256u,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(&m);
            encLut4(&m, &d46p[l], ffn_a16, dummy, mix_send, 1u);
            [e endEncoding]; [cb endCommandBuffer];
            uint64_t v = ++val; [q4 commit:&cb count:1]; [q4 signalEvent:ev value:v];
            while (ev.signaledValue < v) {}
            return (now_us() - t0) / 1e3;
        };
        for (int r=0;r<10;r++) for (int l=0;l<5;l++) (void)runF46(l);
        double tgf_solo = 0; for (int r=0;r<15;r++) for (int l=0;l<5;l++) tgf_solo += runF46(l); tgf_solo /= 15.0;
        double taf_solo = 0; for (int r=0;r<15;r++) { double t0=now_us(); for (int l=0;l<5;l++) CAI.run(1, &aF4k.binds[l], NULL, err, sizeof err); taf_solo += (now_us()-t0)/1e3; } taf_solo /= 15.0;
        // Re-warm GPU then run concurrent!
        for (int r=0;r<10;r++) for (int l=0;l<5;l++) (void)runF46(l);
        tw=0; tg=0; ta=0;
        for (int r=0;r<15;r++) {
            double t0 = now_us(); double sg=0, sa_t=0;
            for (int l=0;l<5;l++) {
                sa.bind = aF4k.binds[l]; atomic_store_explicit(&sa.state, 1, memory_order_release);
                sg += runF46(l);
                while (atomic_load_explicit(&sa.state, memory_order_acquire) != 0) {}
                sa_t += sa.last_ms;
            }
            tw += (now_us()-t0)/1e3; tg += sg; ta += sa_t;
        }
        printf("TEST 3 [5L ANE F4096       || GPU F4608]: solo(ANE=%.3f, GPU=%.3f) -> CONC wall=%.3f ms (inside: ANE=%.3f, GPU=%.3f)\n",
               taf_solo, tgf_solo, tw/15, ta/15, tg/15);

        atomic_store_explicit(&sa.state, 2, memory_order_release);
        pthread_join(th, NULL);
    }
    return 0;
}
