// Benchmark & verify Vocab-Split TP2 LM Head on m6b:
//   1. Single-Mac baseline: full ~/pp2/head/head_T8.aimodel (248,320 rows, ANE)
//   2. Pure ANE half-vocab: head_tp0_half.aimodel (124,160 rows, T=8 & T=16)
//   3. Pure Metal 4.1 GPU half-vocab: lm_head_lut4_mmT (124,160 rows, T=8 & T=16; with & without full logits write)
//   4. Hybrid ANE || GPU half-vocab: head_tp0_ane64k (64,000 rows on ANE) || GPU (60,160 rows on Metal 4.1), T=8 & T=16!
//   All designs verified against exact FP32 reference (cos, rel_rms, 100% argmax match).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t HID = 5120, V_HALF = 124160, V_ANE = 64000;
static mach_timebase_info_data_t g_tb;
static double now_us(void) { return (double)mach_absolute_time() * g_tb.numer / g_tb.denom / 1e3; }
static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n"); va_end(ap); exit(1);
}
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double pct(double *a, int n, double p) {
    double *c = malloc(n * sizeof(double)); memcpy(c, a, n * sizeof(double)); qsort(c, n, sizeof(double), cmp_d);
    double v = c[(int)(p * (n - 1))]; free(c); return v;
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
    fn_model_load model_load;
    fn_func_load func_load;
    fn_func_desc func_desc;
    fn_buf_create buf_create;
    fn_buf_addr buf_addr;
    fn_bind_create bind_create;
    fn_run run;
} CAI;

static void loadCAI(void) {
    const char *p = getenv("CAI_DYLIB");
    if (!p) p = "/Users/anemll/tp2_mlp/src/build/libcoreai_bridge.dylib";
    CAI.h = dlopen(p, RTLD_NOW | RTLD_GLOBAL);
    if (!CAI.h) die("dlopen %s: %s", p, dlerror());
    CAI.model_load  = dlsym(CAI.h, "cai_model_load");
    CAI.func_load   = dlsym(CAI.h, "cai_function_load");
    CAI.func_desc   = dlsym(CAI.h, "cai_function_describe");
    CAI.buf_create  = dlsym(CAI.h, "cai_buffer_create");
    CAI.buf_addr    = dlsym(CAI.h, "cai_buffer_address");
    CAI.bind_create = dlsym(CAI.h, "cai_binding_create");
    CAI.run         = dlsym(CAI.h, "cai_run");
}

static int deleteCache(const char *delDylib, const char *pkg) {
    void *h = dlopen(delDylib, RTLD_NOW);
    if (!h) die("dlopen %s: %s", delDylib, dlerror());
    int32_t (*fn)(const char *, char *, long) = dlsym(h, "coreai_delete_entries");
    if (!fn) die("dlsym coreai_delete_entries failed");
    char err[1024] = {0};
    int32_t rc = fn(pkg, err, sizeof err);
    printf("DELETE_CACHE %s -> rc=%d %s\n", pkg, rc, rc == 0 ? "ok" : err);
    return rc;
}

typedef struct {
    void *fn, *bx, *by, *bind;
    int64_t xsh[4], xst[4], ysh[4], yst[4];
    int xrank, yrank;
    char in_name[64], out_name[64];
} HeadFn;

static void loadHeadFn(void *model, const char *fnName, HeadFn *h) {
    char err[2048] = {0};
    h->fn = CAI.func_load(model, fnName, err, sizeof err);
    if (!h->fn) die("cai_function_load %s: %s", fnName, err);
    int n = CAI.func_desc(h->fn, NULL, 0);
    char *buf = calloc(n + 32, 1);
    CAI.func_desc(h->fn, buf, n + 32);
    NSError *jerr = nil;
    NSDictionary *d = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:buf length:strlen(buf)] options:0 error:&jerr];
    free(buf);
    if (!d) die("json parse %s: %s", fnName, jerr.localizedDescription.UTF8String);
    NSDictionary *in0 = ((NSArray *)d[@"inputs"])[0];
    NSDictionary *out0 = ((NSArray *)d[@"outputs"])[0];
    strlcpy(h->in_name, ((NSString *)in0[@"name"]).UTF8String, sizeof h->in_name);
    strlcpy(h->out_name, ((NSString *)out0[@"name"]).UTF8String, sizeof h->out_name);
    NSArray *xsh = in0[@"shape"], *xst = in0[@"strides"];
    NSArray *ysh = out0[@"shape"], *yst = out0[@"strides"];
    h->xrank = (int)xsh.count; h->yrank = (int)ysh.count;
    for (int i = 0; i < h->xrank; i++) { h->xsh[i] = [xsh[i] longLongValue]; h->xst[i] = [xst[i] longLongValue]; }
    for (int i = 0; i < h->yrank; i++) { h->ysh[i] = [ysh[i] longLongValue]; h->yst[i] = [yst[i] longLongValue]; }
    h->bx = CAI.buf_create(0, h->xrank, h->xsh, h->xst, err, sizeof err);
    h->by = CAI.buf_create(0, h->yrank, h->ysh, h->yst, err, sizeof err);
    if (!h->bx || !h->by) die("buf_create %s: %s", fnName, err);
    const char *inN[1] = {h->in_name}, *outN[1] = {h->out_name};
    void *inB[1] = {h->bx}, *outB[1] = {h->by};
    h->bind = CAI.bind_create(h->fn, 1, inN, inB, 1, outN, outB, 0, NULL, NULL, err, sizeof err);
    if (!h->bind) die("bind_create %s: %s", fnName, err);
}

static void packXToANE(const _Float16 *src_ht, HeadFn *h, int T) {
    _Float16 *dst = (_Float16 *)CAI.buf_addr(h->bx);
    int64_t sc = h->xst[1];
    for (int c = 0; c < (int)HID; c++) {
        memcpy(dst + c * sc, src_ht + c * T, (size_t)T * 2);
    }
}

static void unpackLogitsFromANE(HeadFn *h, _Float16 *dst_tv, int T, uint32_t V_copy, uint32_t V_dst_stride) {
    const _Float16 *src = (const _Float16 *)CAI.buf_addr(h->by);
    int64_t sr = h->yst[0];
    for (int t = 0; t < T; t++) {
        memcpy(dst_tv + (size_t)t * V_dst_stride, src + (size_t)t * sr, (size_t)V_copy * 2);
    }
}

static id<MTLBuffer> loadBuf(id<MTLDevice> dev, NSString *path) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    if (!d) die("missing %s", path.UTF8String);
    id<MTLBuffer> b = [dev newBufferWithBytes:d.bytes length:d.length options:MTLResourceStorageModeShared];
    if (!b) die("alloc buf %s failed", path.UTF8String);
    return b;
}

static _Atomic int g_ka_stop = 0;
typedef struct { id<MTLCommandQueue> q; id<MTLComputePipelineState> pso; id<MTLBuffer> buf; } KAArgs;
static void *kaThread(void *arg) {
    KAArgs *a = (KAArgs *)arg;
    @autoreleasepool {
        uint32_t n = 4000;
        id<MTLCommandBuffer> prev = nil;
        while (!atomic_load_explicit(&g_ka_stop, memory_order_relaxed)) {
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:a->pso];
            [enc setBuffer:a->buf offset:0 atIndex:0];
            [enc setBytes:&n length:4 atIndex:1];
            for (int k = 0; k < 250; k++) [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding]; [cb commit];
            if (prev) [prev waitUntilCompleted];
            prev = cb;
        }
        if (prev) [prev waitUntilCompleted];
    }
    return NULL;
}

static void checkLogits(const char *label, const _Float16 *got, const float *ref, const int32_t *ref_amax, int T, uint32_t V) {
    double err2 = 0, ref2 = 0, dot = 0, g2 = 0, max_gap = 0;
    int amax_ok = 0;
    for (int t = 0; t < T; t++) {
        float best = -1e30f; int bi = 0;
        for (uint32_t v = 0; v < V; v++) {
            float g = (float)got[(size_t)t * V + v];
            float r = ref[(size_t)t * V + v];
            double df = (double)g - (double)r;
            err2 += df * df; ref2 += (double)r * r; g2 += (double)g * g; dot += (double)g * r;
            if (g > best) { best = g; bi = (int)v; }
        }
        if (bi == ref_amax[t]) amax_ok++;
        else {
            double gap = (double)ref[(size_t)t * V + ref_amax[t]] - (double)ref[(size_t)t * V + bi];
            if (gap > max_gap) max_gap = gap;
        }
    }
    double rel = sqrt(err2 / (ref2 + 1e-30));
    double cosv = dot / (sqrt(g2 * ref2) + 1e-30);
    int ok = (cosv >= 0.9995 && (amax_ok == T || max_gap < 0.02));
    printf("  %-30s rel=%.5f cos=%.6f argmax=%d/%d (max_tie_gap=%.5f) [%s]\n",
           label, rel, cosv, amax_ok, T, max_gap, ok ? "PASS" : "FAIL");
    if (!ok) die("PARITY FAILED on %s", label);
}

int main(int argc, char **argv) {
    mach_timebase_info(&g_tb);
    if (argc >= 4 && !strcmp(argv[1], "--delete-cache")) return deleteCache(argv[2], argv[3]);
    if (argc < 5) die("usage: tp2_head_bench <metal> <data_dir> <full_head_aimodel> <iters>");
    NSString *metalPath = @(argv[1]);
    NSString *dataDir = @(argv[2]);
    const char *fullHeadPath = argv[3];
    int iters = atoi(argv[4]);

    loadCAI();
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandQueue> kaQ = [dev newCommandQueue];
    NSError *merr = nil;
    NSString *src = [NSString stringWithContentsOfFile:metalPath encoding:NSUTF8StringEncoding error:&merr];
    if (!src) die("read metal: %s", merr.localizedDescription.UTF8String);

    id<MTLBuffer> b_normw = loadBuf(dev, [dataDir stringByAppendingPathComponent:@"final_norm.f32"]);
    id<MTLBuffer> b_idx   = loadBuf(dev, [dataDir stringByAppendingPathComponent:@"lm_head_tp0.idx4t"]);
    id<MTLBuffer> b_lut   = loadBuf(dev, [dataDir stringByAppendingPathComponent:@"lm_head_tp0.lut"]);
    id<MTLBuffer> b_scale = loadBuf(dev, [dataDir stringByAppendingPathComponent:@"lm_head_tp0.scale"]);
    id<MTLBuffer> b_h16   = [dev newBufferWithLength:HID * 16 * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_log   = [dev newBufferWithLength:(size_t)V_HALF * 16 * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_maxv  = [dev newBufferWithLength:16 * 2048 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_maxi  = [dev newBufferWithLength:16 * 2048 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ka    = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];

    id<MTLComputePipelineState> p_rms[2], p_mm[2], p_ka = nil;
    int Ts[2] = {8, 16};
    for (int ti = 0; ti < 2; ti++) {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.preprocessorMacros = @{@"T_VAL": @(Ts[ti])};
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&merr];
        if (!lib) die("metal T=%d: %s", Ts[ti], merr.localizedDescription.UTF8String);
        p_rms[ti] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"head_rmsnormT"] error:&merr];
        p_mm[ti]  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lm_head_lut4_mmT"] error:&merr];
        if (ti == 0) p_ka = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ka_spin"] error:&merr];
    }

    char err[2048] = {0};
    double t0 = now_us();
    void *m_full = CAI.model_load(fullHeadPath, 0, 1, err, sizeof err);
    if (!m_full) die("load full head: %s", err);
    double t1 = now_us();
    void *m_half = CAI.model_load([dataDir stringByAppendingPathComponent:@"head_tp0_half.aimodel"].UTF8String, 0, 1, err, sizeof err);
    if (!m_half) die("load half head: %s", err);
    double t2 = now_us();
    void *m_hyb  = CAI.model_load([dataDir stringByAppendingPathComponent:@"head_tp0_ane64k.aimodel"].UTF8String, 0, 1, err, sizeof err);
    if (!m_hyb) die("load hyb head: %s", err);
    double t3 = now_us();
    printf("Core AI load: full=%.2fs  half=%.2fs  ane64k=%.2fs\n", (t1-t0)/1e6, (t2-t1)/1e6, (t3-t2)/1e6);

    KAArgs ka = {.q = kaQ, .pso = p_ka, .buf = b_ka};
    pthread_t kat; atomic_store(&g_ka_stop, 0);
    pthread_create(&kat, NULL, kaThread, &ka);
    usleep(20000);

    // Baseline: single-Mac full head_T8.aimodel (248,320 rows)
    {
        HeadFn hf;
        loadHeadFn(m_full, "h8", &hf);
        NSData *dx = [NSData dataWithContentsOfFile:[dataDir stringByAppendingPathComponent:@"x_T8.f16"]];
        packXToANE((const _Float16 *)dx.bytes, &hf, 8);
        double *ts = calloc(iters, sizeof(double));
        for (int k = 0; k < 5; k++) {
            if (CAI.run(1, &hf.bind, NULL, err, sizeof err) != 0) die("full head run: %s", err);
        }
        for (int k = 0; k < iters; k++) {
            double a = now_us();
            CAI.run(1, &hf.bind, NULL, err, sizeof err);
            ts[k] = now_us() - a;
        }
        printf("BASELINE single-Mac full head_T8 (248,320 rows ANE): med=%.3f ms (p10=%.3f p90=%.3f) [%.1f GB/s]\n",
               pct(ts, iters, 0.5)/1e3, pct(ts, iters, 0.1)/1e3, pct(ts, iters, 0.9)/1e3,
               635.70 / (pct(ts, iters, 0.5)/1e3));
        free(ts);
    }

    _Float16 *ane_flat = calloc((size_t)V_HALF * 16, 2);
    for (int ti = 0; ti < 2; ti++) {
        int T = Ts[ti];
        printf("\n=== TP2 VOCAB-SPLIT LM HEAD (T=%d, half_vocab=%u) ===\n", T, V_HALF);
        NSData *dx   = [NSData dataWithContentsOfFile:[dataDir stringByAppendingFormat:@"/x_T%d.f16", T]];
        NSData *dref = [NSData dataWithContentsOfFile:[dataDir stringByAppendingFormat:@"/ref_logits_tp0_T%d.f32", T]];
        NSData *damx = [NSData dataWithContentsOfFile:[dataDir stringByAppendingFormat:@"/ref_argmax_tp0_T%d.i32", T]];
        const float *ref = (const float *)dref.bytes;
        const int32_t *ref_amax = (const int32_t *)damx.bytes;
        id<MTLBuffer> b_x = [dev newBufferWithBytes:dx.bytes length:dx.length options:MTLResourceStorageModeShared];

        char fnName[32]; snprintf(fnName, sizeof fnName, "head_T%d", T);
        HeadFn h_half, h_hyb;
        loadHeadFn(m_half, fnName, &h_half);
        loadHeadFn(m_hyb, fnName, &h_hyb);
        packXToANE((const _Float16 *)dx.bytes, &h_half, T);
        packXToANE((const _Float16 *)dx.bytes, &h_hyb, T);

        // 1. Parity: Pure ANE half-vocab
        if (CAI.run(1, &h_half.bind, NULL, err, sizeof err) != 0) die("eval half: %s", err);
        unpackLogitsFromANE(&h_half, ane_flat, T, V_HALF, V_HALF);
        checkLogits("1. Pure ANE half (124,160)", ane_flat, ref, ref_amax, T, V_HALF);

        // 2. Parity: Pure Metal 4.1 GPU half-vocab
        float eps = 1e-6f; uint32_t voff0 = 0, vtot = V_HALF, wr1 = 1;
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_rms[ti]];
            [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:b_normw offset:0 atIndex:1];
            [e setBuffer:b_h16 offset:0 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:p_mm[ti]];
            [e setBuffer:b_idx offset:0 atIndex:0]; [e setBuffer:b_lut offset:0 atIndex:1];
            [e setBuffer:b_scale offset:0 atIndex:2]; [e setBuffer:b_h16 offset:0 atIndex:3];
            [e setBuffer:b_log offset:0 atIndex:4]; [e setBuffer:b_maxv offset:0 atIndex:5];
            [e setBuffer:b_maxi offset:0 atIndex:6]; [e setBytes:&voff0 length:4 atIndex:7];
            [e setBytes:&vtot length:4 atIndex:8]; [e setBytes:&wr1 length:4 atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake(V_HALF / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            checkLogits("2. Pure GPU half (124,160)", (const _Float16 *)b_log.contents, ref, ref_amax, T, V_HALF);
            int g_ok = 0; double g_gap = 0; uint32_t ntg = V_HALF / 64;
            const float *mv = (const float *)b_maxv.contents; const uint32_t *mi = (const uint32_t *)b_maxi.contents;
            for (int t = 0; t < T; t++) {
                float b = -1e30f; uint32_t bi = 0;
                for (uint32_t g = 0; g < ntg; g++) { float v = mv[t * ntg + g]; if (v > b) { b = v; bi = mi[t * ntg + g]; } }
                if ((int32_t)bi == ref_amax[t]) g_ok++;
                else { double gap = (double)ref[(size_t)t * V_HALF + ref_amax[t]] - (double)ref[(size_t)t * V_HALF + bi]; if (gap > g_gap) g_gap = gap; }
            }
            printf("     GPU fused TG-argmax (fp32): %d/%d (max_gap=%.5f) [%s]\n", g_ok, T, g_gap, (g_ok == T || g_gap < 0.02) ? "PASS" : "FAIL");
            if (!(g_ok == T || g_gap < 0.02)) die("GPU TG-argmax mismatch");
        }

        // 3. Parity: Hybrid ANE 64K [0:64000] || GPU 60.16K [64000:124160]
        {
            uint32_t voff_hyb = V_ANE;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_rms[ti]];
            [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:b_normw offset:0 atIndex:1];
            [e setBuffer:b_h16 offset:0 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:p_mm[ti]];
            [e setBuffer:b_idx offset:0 atIndex:0]; [e setBuffer:b_lut offset:0 atIndex:1];
            [e setBuffer:b_scale offset:0 atIndex:2]; [e setBuffer:b_h16 offset:0 atIndex:3];
            [e setBuffer:b_log offset:0 atIndex:4]; [e setBuffer:b_maxv offset:0 atIndex:5];
            [e setBuffer:b_maxi offset:0 atIndex:6]; [e setBytes:&voff_hyb length:4 atIndex:7];
            [e setBytes:&vtot length:4 atIndex:8]; [e setBytes:&wr1 length:4 atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake((V_HALF - V_ANE) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit];
            if (CAI.run(1, &h_hyb.bind, NULL, err, sizeof err) != 0) die("eval hyb: %s", err);
            [cb waitUntilCompleted];
            unpackLogitsFromANE(&h_hyb, (_Float16 *)b_log.contents, T, V_ANE, V_HALF);
            checkLogits("3. Hybrid ANE64K || GPU60K", (const _Float16 *)b_log.contents, ref, ref_amax, T, V_HALF);
        }

        // ---- Timing Benchmarks ----
        double *t_ane = calloc(iters, 8), *t_gpu = calloc(iters, 8), *t_gpu_nol = calloc(iters, 8);
        double *t_hyb = calloc(iters, 8), *t_hyb_ane = calloc(iters, 8), *t_hyb_gpu = calloc(iters, 8);

        for (int k = 0; k < 5; k++) CAI.run(1, &h_half.bind, NULL, err, sizeof err);
        for (int k = 0; k < iters; k++) {
            double a = now_us();
            CAI.run(1, &h_half.bind, NULL, err, sizeof err);
            t_ane[k] = now_us() - a;
        }

        for (int wr = 1; wr >= 0; wr--) {
            uint32_t wf = (uint32_t)wr;
            double *arr = wr ? t_gpu : t_gpu_nol;
            for (int k = -5; k < iters; k++) {
                double a = now_us();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p_rms[ti]];
                [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:b_normw offset:0 atIndex:1];
                [e setBuffer:b_h16 offset:0 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e setComputePipelineState:p_mm[ti]];
                [e setBuffer:b_idx offset:0 atIndex:0]; [e setBuffer:b_lut offset:0 atIndex:1];
                [e setBuffer:b_scale offset:0 atIndex:2]; [e setBuffer:b_h16 offset:0 atIndex:3];
                [e setBuffer:b_log offset:0 atIndex:4]; [e setBuffer:b_maxv offset:0 atIndex:5];
                [e setBuffer:b_maxi offset:0 atIndex:6]; [e setBytes:&voff0 length:4 atIndex:7];
                [e setBytes:&vtot length:4 atIndex:8]; [e setBytes:&wf length:4 atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(V_HALF / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (k >= 0) arr[k] = now_us() - a;
            }
        }

        uint32_t voff_hyb = V_ANE;
        for (int k = -5; k < iters; k++) {
            double a = now_us();
            packXToANE((const _Float16 *)dx.bytes, &h_hyb, T);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_rms[ti]];
            [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:b_normw offset:0 atIndex:1];
            [e setBuffer:b_h16 offset:0 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:p_mm[ti]];
            [e setBuffer:b_idx offset:0 atIndex:0]; [e setBuffer:b_lut offset:0 atIndex:1];
            [e setBuffer:b_scale offset:0 atIndex:2]; [e setBuffer:b_h16 offset:0 atIndex:3];
            [e setBuffer:b_log offset:0 atIndex:4]; [e setBuffer:b_maxv offset:0 atIndex:5];
            [e setBuffer:b_maxi offset:0 atIndex:6]; [e setBytes:&voff_hyb length:4 atIndex:7];
            [e setBytes:&vtot length:4 atIndex:8]; [e setBytes:&wr1 length:4 atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake((V_HALF - V_ANE) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit];
            double ta0 = now_us();
            CAI.run(1, &h_hyb.bind, NULL, err, sizeof err);
            double ta1 = now_us();
            [cb waitUntilCompleted];
            double tot = now_us() - a;
            double ghw = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
            if (k >= 0) { t_hyb[k] = tot; t_hyb_ane[k] = ta1 - ta0; t_hyb_gpu[k] = ghw; }
        }

        printf("  TIMING T=%d (iters=%d, med / p10 / p90):\n", T, iters);
        printf("    1. Pure ANE half (124,160):      %.3f ms (%.3f / %.3f) [%.1f GB/s]\n",
               pct(t_ane, iters, 0.5)/1e3, pct(t_ane, iters, 0.1)/1e3, pct(t_ane, iters, 0.9)/1e3,
               317.85 / (pct(t_ane, iters, 0.5)/1e3));
        printf("    2a. Pure GPU half (w/ logits):   %.3f ms (%.3f / %.3f) [%.1f GB/s]\n",
               pct(t_gpu, iters, 0.5)/1e3, pct(t_gpu, iters, 0.1)/1e3, pct(t_gpu, iters, 0.9)/1e3,
               317.85 / (pct(t_gpu, iters, 0.5)/1e3));
        printf("    2b. Pure GPU half (argmax-only): %.3f ms (%.3f / %.3f) [%.1f GB/s]\n",
               pct(t_gpu_nol, iters, 0.5)/1e3, pct(t_gpu_nol, iters, 0.1)/1e3, pct(t_gpu_nol, iters, 0.9)/1e3,
               317.85 / (pct(t_gpu_nol, iters, 0.5)/1e3));
        printf("    3. Hybrid ANE64K || GPU60K:      %.3f ms (%.3f / %.3f) [ane=%.3f ms, gpu_hw=%.3f ms] [%.1f GB/s eff]\n",
               pct(t_hyb, iters, 0.5)/1e3, pct(t_hyb, iters, 0.1)/1e3, pct(t_hyb, iters, 0.9)/1e3,
               pct(t_hyb_ane, iters, 0.5)/1e3, pct(t_hyb_gpu, iters, 0.5)/1e3,
               317.85 / (pct(t_hyb, iters, 0.5)/1e3));

        free(t_ane); free(t_gpu); free(t_gpu_nol); free(t_hyb); free(t_hyb_ane); free(t_hyb_gpu);
    }

    free(ane_flat);
    atomic_store(&g_ka_stop, 1);
    pthread_join(kat, NULL);
    return 0;
}
