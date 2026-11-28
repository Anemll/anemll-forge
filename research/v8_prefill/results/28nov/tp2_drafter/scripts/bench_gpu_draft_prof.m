// Standalone Metal 4 GPU profiler for the 5-layer TP2 Rank-1 (F=9216, bottleneck) DFlash2 drafter.
// Measures exact per-stage breakdown across all 5 distinct layers (DRAM-true!) and tests 1sg/2sg/4sg LUT4 & i8 kernels.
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

static id<MTLBuffer> allocBuf(id<MTLDevice> dev, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:(n < 64 ? 64 : n) options:MTLResourceStorageModeShared];
    memset(b.contents, 0, n);
    return b;
}

static id<MTLBuffer> loadBuf(id<MTLDevice> dev, NSString *path, size_t *out_b) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    if (!d) { fprintf(stderr, "missing %s\n", path.UTF8String); exit(1); }
    id<MTLBuffer> b = [dev newBufferWithBytes:d.bytes length:d.length options:MTLResourceStorageModeShared];
    if (out_b) *out_b = d.length;
    return b;
}

typedef struct { id<MTLBuffer> idx, lut, sc; uint32_t O, K; } DLut4;
typedef struct { id<MTLBuffer> w8, sc; uint32_t O, K; } DI8;
typedef struct {
    id<MTLBuffer> in_ln, post_ln, qn, kn, abase, mbase;
    DI8 akp, mkp;
    DLut4 q, k, v, o, gate, up, down;
    id<MTLBuffer> ring_K, ring_V;
} DLayer;

typedef struct { uint32_t max_slot, ck, nc, pad; } DraftAttnPrm;

typedef struct {
    __unsafe_unretained id<MTL4ComputeCommandEncoder> e;
    __unsafe_unretained id<MTL4ArgumentTable> at;
    uint8_t *cp;
    uint64_t cgpu;
    uint32_t coff;
} M4Enc;

static inline void m4Buf(M4Enc *m, id<MTLBuffer> b, NSUInteger idx) {
    [m->at setAddress:b.gpuAddress atIndex:idx];
}
static inline void m4Bytes(M4Enc *m, const void *src, size_t len, NSUInteger idx) {
    uint32_t o = (m->coff + 15u) & ~15u;
    memcpy(m->cp + o, src, len);
    [m->at setAddress:(m->cgpu + (uint64_t)o) atIndex:idx];
    m->coff = o + (uint32_t)len;
}
static inline void m4Bar(M4Enc *m) {
    [m->e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
}

static DLut4 loadDLut4(id<MTLDevice> dev, NSString *dir, NSString *pfx, uint32_t O, uint32_t K, size_t *tot) {
    DLut4 w; size_t b0=0, b1=0, b2=0;
    w.idx = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lut4t32", pfx], &b0);
    w.lut = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lut", pfx], &b1);
    w.sc  = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.scale", pfx], &b2);
    w.O = O; w.K = K;
    if (tot) *tot += b0 + b1 + b2;
    return w;
}
static DI8 loadDI8(id<MTLDevice> dev, NSString *dir, NSString *pfx, uint32_t O, uint32_t K, size_t *tot) {
    DI8 w; size_t b0=0, b1=0;
    w.w8 = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.i8", pfx], &b0);
    w.sc = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.scale", pfx], &b1);
    w.O = O; w.K = K;
    if (tot) *tot += b0 + b1;
    return w;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double run_timed(id<MTL4CommandQueue> q4, id<MTL4CommandAllocator> al, id<MTL4CommandBuffer> cb,
                        id<MTL4ArgumentTable> at, id<MTLBuffer> cbuf, id<MTLSharedEvent> ev, uint64_t *val,
                        int warmup, int iters, void (^enc)(M4Enc *m)) {
    double ts[64];
    if (iters > 64) iters = 64;
    for (int it = -warmup; it < iters; it++) {
        double t0 = now_us();
        [al reset];
        [cb beginCommandBufferWithAllocator:al];
        id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setArgumentTable:at];
        M4Enc m = {e, at, (uint8_t *)cbuf.contents, cbuf.gpuAddress, 0u};
        enc(&m);
        [e endEncoding];
        [cb endCommandBuffer];
        uint64_t v = ++(*val);
        [q4 commit:&cb count:1];
        [q4 signalEvent:ev value:v];
        while (ev.signaledValue < v) {}
        double dt = (now_us() - t0) / 1e3;
        if (it >= 0) ts[it] = dt;
    }
    qsort(ts, (size_t)iters, sizeof(double), cmp_double);
    return ts[iters / 2];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        int rank = (argc > 1) ? atoi(argv[1]) : 1;
        uint32_t F_mlp = (rank == 0) ? 8192u : 9216u;
        NSString *dir = [NSString stringWithFormat:@"/Users/anemll/tp2deploy/drafter_tp2/tp%d", rank];
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;

        NSString *src = [NSString stringWithContentsOfFile:@"/Users/anemll/Documents/Codex/ios-prefill-20261030/tp2osrv/tp2/src/tp2_mix_v2.metal"
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "metal read err\n"); return 1; }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.preprocessorMacros = @{@"T_VAL": @8};
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) { fprintf(stderr, "metal compile err: %s\n", err.localizedDescription.UTF8String); return 1; }

        id<MTLComputePipelineState> (^mkP)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
            NSError *e2 = nil;
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) { fprintf(stderr, "missing kernel %s\n", name.UTF8String); exit(1); }
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e2];
            if (!p) { fprintf(stderr, "pso err %s: %s\n", name.UTF8String, e2.localizedDescription.UTF8String); exit(1); }
            return p;
        };

        id<MTLComputePipelineState> p_lut4_1sg = mkP(@"lut4_mmT_lr_sg1_32");
        id<MTLComputePipelineState> p_lut4_2sg = mkP(@"lut4_mmT_lr_2sg_32");
        id<MTLComputePipelineState> p_lut4_4sg = mkP(@"lut4_mmT_lr_4sg_32");
        id<MTLComputePipelineState> p_i8_4sg   = mkP(@"i8_mmT_lr");
        id<MTLComputePipelineState> p_i8_1sg   = mkP(@"i8_mmT_lr_sg1");
        id<MTLComputePipelineState> p_rms  = mkP(@"draft_rms_mask");
        id<MTLComputePipelineState> p_gc0  = mkP(@"draft_gconv0");
        id<MTLComputePipelineState> p_gc1  = mkP(@"draft_gconv1_add");
        id<MTLComputePipelineState> p_qkv  = mkP(@"draft_qkv_rope");
        id<MTLComputePipelineState> p_ckv  = mkP(@"draft_ctx_kv_write");
        id<MTLComputePipelineState> p_attn = mkP(@"draft_attn_ring");
        id<MTLComputePipelineState> p_amg  = mkP(@"draft_attn_merge");
        id<MTLComputePipelineState> p_sw   = mkP(@"draft_swiglu_f16");
        id<MTLComputePipelineState> p_fin  = mkP(@"draft_final_rms_hx");
        id<MTLComputePipelineState> p_hp   = mkP(@"draft_sel_hp");

        size_t tot = 0, b = 0;
        id<MTLBuffer> hidden_norm = loadBuf(dev, [dir stringByAppendingPathComponent:@"hidden_norm.f32"], &b); tot += b;
        id<MTLBuffer> final_norm  = loadBuf(dev, [dir stringByAppendingPathComponent:@"final_norm.f32"], &b); tot += b;
        id<MTLBuffer> head_nw     = loadBuf(dev, [dir stringByAppendingPathComponent:@"head_normw.f32"], &b); tot += b;
        id<MTLBuffer> sel_hp      = loadBuf(dev, [dir stringByAppendingPathComponent:@"selector_hp.f16"], &b); tot += b;
        DLut4 fc = loadDLut4(dev, dir, @"fc", 5120u, 12800u, &tot);
        DLayer L_arr[5];
        DLayer *L = L_arr;
        for (int i = 0; i < 5; i++) {
            NSString *ld = [dir stringByAppendingFormat:@"/L%d", i];
            L[i].in_ln   = loadBuf(dev, [ld stringByAppendingPathComponent:@"in_ln.f32"], &b); tot += b;
            L[i].post_ln = loadBuf(dev, [ld stringByAppendingPathComponent:@"post_ln.f32"], &b); tot += b;
            L[i].qn      = loadBuf(dev, [ld stringByAppendingPathComponent:@"q_norm.f32"], &b); tot += b;
            L[i].kn      = loadBuf(dev, [ld stringByAppendingPathComponent:@"k_norm.f32"], &b); tot += b;
            L[i].abase   = loadBuf(dev, [ld stringByAppendingPathComponent:@"abase.f32"], &b); tot += b;
            L[i].mbase   = loadBuf(dev, [ld stringByAppendingPathComponent:@"mbase.f32"], &b); tot += b;
            L[i].akp  = loadDI8(dev, ld, @"akp", 1280u, 5120u, &tot);
            L[i].mkp  = loadDI8(dev, ld, @"mkp", 1280u, 5120u, &tot);
            L[i].q    = loadDLut4(dev, ld, @"q", 2048u, 5120u, &tot);
            L[i].k    = loadDLut4(dev, ld, @"k", 512u, 5120u, &tot);
            L[i].v    = loadDLut4(dev, ld, @"v", 512u, 5120u, &tot);
            L[i].o    = loadDLut4(dev, ld, @"o", 5120u, 2048u, &tot);
            L[i].gate = loadDLut4(dev, ld, @"gate", F_mlp, 5120u, &tot);
            L[i].up   = loadDLut4(dev, ld, @"up",   F_mlp, 5120u, &tot);
            L[i].down = loadDLut4(dev, ld, @"down", 5120u, F_mlp, &tot);
            L[i].ring_K = allocBuf(dev, 4u * 2056u * 128u * 2u);
            L[i].ring_V = allocBuf(dev, 4u * 2056u * 128u * 2u);
        }
        id<MTLBuffer> x32 = allocBuf(dev, 5120u*8u*4u), n16 = allocBuf(dev, 5120u*8u*2u), g0_16 = allocBuf(dev, 5120u*8u*2u);
        id<MTLBuffer> dyn32 = allocBuf(dev, 1280u*8u*4u), q32 = allocBuf(dev, 2048u*8u*4u), k32 = allocBuf(dev, 512u*8u*4u), v32 = allocBuf(dev, 512u*8u*4u);
        id<MTLBuffer> Q16 = allocBuf(dev, 4u*32u*128u*2u), attn_out16 = allocBuf(dev, 2048u*8u*2u), y16 = allocBuf(dev, 5120u*8u*2u);
        id<MTLBuffer> ffn_g32 = allocBuf(dev, 9216u*8u*4u), ffn_u32 = allocBuf(dev, 9216u*8u*4u), ffn_a16 = allocBuf(dev, 9216u*8u*2u);
        id<MTLBuffer> OP = allocBuf(dev, 4u*4u*32u*128u*4u), MP = allocBuf(dev, 4u*4u*32u*4u), LP = allocBuf(dev, 4u*4u*32u*4u);
        id<MTLBuffer> vis = allocBuf(dev, 8u*2048u), qcs = allocBuf(dev, 8u*64u*2u*4u), ccs = allocBuf(dev, 8u*64u*2u*4u);
        id<MTLBuffer> feat16 = allocBuf(dev, 12800u*8u*2u), fused32 = allocBuf(dev, 5120u*8u*4u), fused16 = allocBuf(dev, 5120u*8u*2u);
        id<MTLBuffer> x_norm16 = allocBuf(dev, 5120u*8u*2u), hx16 = allocBuf(dev, 5120u*8u*2u), r_out = allocBuf(dev, 8u*4u);
        id<MTLBuffer> hp_out = allocBuf(dev, 7u*256u*2u), dummy = allocBuf(dev, 256u), mix_send = allocBuf(dev, 5120u*8u*2u);
        memset(vis.contents, 1, 8u*2048u);

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new]; rsd.initialCapacity = 1024;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err];
        void (^addB)(id<MTLBuffer>) = ^(id<MTLBuffer> buf) { if (buf) [rs addAllocation:buf]; };
        void (^addL4)(DLut4) = ^(DLut4 w) { addB(w.idx); addB(w.lut); addB(w.sc); };
        void (^addI8)(DI8)   = ^(DI8 w)   { addB(w.w8); addB(w.sc); };
        addB(hidden_norm); addB(final_norm); addB(head_nw); addB(sel_hp); addL4(fc);
        for (int i = 0; i < 5; i++) {
            addB(L[i].in_ln); addB(L[i].post_ln); addB(L[i].qn); addB(L[i].kn); addB(L[i].abase); addB(L[i].mbase);
            addI8(L[i].akp); addI8(L[i].mkp);
            addL4(L[i].q); addL4(L[i].k); addL4(L[i].v); addL4(L[i].o);
            addL4(L[i].gate); addL4(L[i].up); addL4(L[i].down);
            addB(L[i].ring_K); addB(L[i].ring_V);
        }
        addB(x32); addB(n16); addB(g0_16); addB(dyn32); addB(q32); addB(k32); addB(v32);
        addB(Q16); addB(attn_out16); addB(y16); addB(ffn_g32); addB(ffn_u32); addB(ffn_a16);
        addB(OP); addB(MP); addB(LP); addB(vis); addB(qcs); addB(ccs); addB(feat16); addB(fused32); addB(fused16);
        addB(x_norm16); addB(hx16); addB(r_out); addB(hp_out); addB(dummy); addB(mix_send);
        id<MTLBuffer> cbuf = allocBuf(dev, 65536); addB(cbuf);
        [rs commit];
        [q4 addResidencySet:rs];

        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new]; atd.maxBufferBindCount = 16;
        id<MTL4CommandAllocator> al = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        uint64_t val = 0;

        void (^encLut4)(M4Enc *, id<MTLComputePipelineState>, NSUInteger, const DLut4 *, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, uint32_t) =
        ^(M4Enc *m, id<MTLComputePipelineState> pso, NSUInteger nth, const DLut4 *w, id<MTLBuffer> x, id<MTLBuffer> o32, id<MTLBuffer> o16, uint32_t wf16) {
            uint32_t zero = 0u;
            [m->e setComputePipelineState:pso];
            m4Buf(m, w->idx, 0); m4Buf(m, w->lut, 1); m4Buf(m, w->sc, 2); m4Buf(m, x, 3);
            m4Buf(m, dummy, 4); m4Buf(m, dummy, 5); m4Buf(m, o32, 6); m4Buf(m, o16, 7);
            m4Bytes(m, &w->O, 4, 8); m4Bytes(m, &w->K, 4, 9); m4Bytes(m, &zero, 4, 10); m4Bytes(m, &wf16, 4, 11);
            [m->e dispatchThreadgroups:MTLSizeMake(w->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        };
        void (^encI8)(M4Enc *, id<MTLComputePipelineState>, NSUInteger, const DI8 *, id<MTLBuffer>, id<MTLBuffer>) =
        ^(M4Enc *m, id<MTLComputePipelineState> pso, NSUInteger nth, const DI8 *w, id<MTLBuffer> x, id<MTLBuffer> o32) {
            uint32_t zero = 0u;
            [m->e setComputePipelineState:pso];
            m4Buf(m, w->w8, 0); m4Buf(m, w->sc, 1); m4Buf(m, x, 2); m4Buf(m, dummy, 3); m4Buf(m, dummy, 4); m4Buf(m, o32, 5);
            m4Bytes(m, &w->O, 4, 6); m4Bytes(m, &w->K, 4, 7); m4Bytes(m, &zero, 4, 8);
            [m->e dispatchThreadgroups:MTLSizeMake(w->O / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        };

        printf("=== Metal 4 GPU Drafter Profile: TP2 Rank %d (F_mlp=%u, %.1f MB weights) ===\n", rank, F_mlp, (double)tot / 1e6);
        DraftAttnPrm dap = {2048u, 512u, 4u, 0u};
        uint32_t slots_arr[8] = {0,1,2,3,4,5,6,7};
        uint32_t *slots = slots_arr;
        float ms1 = 1.0f;

        // Warm up GPU clocks to full P-state (~150 ms of heavy FFN matmuls) so early kernels aren't throttled!
        (void)run_timed(q4, al, cb, at, cbuf, ev, &val, 0, 50, ^(M4Enc *m) {
            for (int l=0;l<5;l++){ encLut4(m, p_lut4_1sg, 32, &L[l].gate, g0_16, ffn_g32, dummy, 0u); encLut4(m, p_lut4_1sg, 32, &L[l].up, g0_16, ffn_u32, dummy, 0u); m4Bar(m);}
        });

        // 1. Per-stage timings across 5 distinct layers
        double t_fc_1sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) { encLut4(m, p_lut4_1sg, 32, &fc, feat16, dummy, mix_send, 1u); });
        double t_fc_2sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) { encLut4(m, p_lut4_2sg, 64, &fc, feat16, dummy, mix_send, 1u); });
        double t_fc_4sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) { encLut4(m, p_lut4_4sg, 128, &fc, feat16, dummy, mix_send, 1u); });
        printf("  fc (5120x12800, 32.8 MB):      1sg=%.3f ms | 2sg=%.3f ms | 4sg=%.3f ms\n", t_fc_1sg, t_fc_2sg, t_fc_4sg);

        double t_ctxkv = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            [m->e setComputePipelineState:p_rms];
            m4Buf(m, fused32, 0); m4Buf(m, hidden_norm, 1); m4Buf(m, fused16, 2); m4Bytes(m, &ms1, 4, 3);
            [m->e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            m4Bar(m);
            for (int l = 0; l < 5; l++) {
                encLut4(m, p_lut4_4sg, 128, &L[l].k, fused16, k32, dummy, 0u);
                encLut4(m, p_lut4_4sg, 128, &L[l].v, fused16, v32, dummy, 0u);
                m4Bar(m);
                [m->e setComputePipelineState:p_ckv];
                m4Buf(m, k32, 0); m4Buf(m, v32, 1); m4Buf(m, L[l].kn, 2); m4Buf(m, ccs, 3);
                m4Bytes(m, slots, 32, 4); m4Buf(m, L[l].ring_K, 5); m4Buf(m, L[l].ring_V, 6);
                [m->e dispatchThreadgroups:MTLSizeMake(4, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                m4Bar(m);
            }
        });
        printf("  5L ctx_kv (k+v+ckv, 13.1 MB):  %.3f ms\n", t_ctxkv);

        double t_kp_4sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            for (int l = 0; l < 5; l++) { encI8(m, p_i8_4sg, 128, &L[l].akp, n16, dyn32); m4Bar(m); encI8(m, p_i8_4sg, 128, &L[l].mkp, n16, dyn32); m4Bar(m); }
        });
        double t_kp_1sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            for (int l = 0; l < 5; l++) { encI8(m, p_i8_1sg, 32, &L[l].akp, n16, dyn32); m4Bar(m); encI8(m, p_i8_1sg, 32, &L[l].mkp, n16, dyn32); m4Bar(m); }
        });
        printf("  5L akp+mkp (10x i8, 65.5 MB):  4sg=%.3f ms (%.0f GB/s) | 1sg=%.3f ms\n", t_kp_4sg, 65.5/t_kp_4sg, t_kp_1sg);

        double t_qkv = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            for (int l = 0; l < 5; l++) {
                encLut4(m, p_lut4_4sg, 128, &L[l].q, g0_16, q32, dummy, 0u);
                encLut4(m, p_lut4_4sg, 128, &L[l].k, g0_16, k32, dummy, 0u);
                encLut4(m, p_lut4_4sg, 128, &L[l].v, g0_16, v32, dummy, 0u);
                m4Bar(m);
            }
        });
        double t_qkv_2sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            for (int l = 0; l < 5; l++) {
                encLut4(m, p_lut4_2sg, 64, &L[l].q, g0_16, q32, dummy, 0u);
                encLut4(m, p_lut4_4sg, 128, &L[l].k, g0_16, k32, dummy, 0u);
                encLut4(m, p_lut4_4sg, 128, &L[l].v, g0_16, v32, dummy, 0u);
                m4Bar(m);
            }
        });
        printf("  5L q+k+v (39.3 MB):            4sg=%.3f ms (%.0f GB/s) | q2sg=%.3f ms\n", t_qkv, 39.3/t_qkv, t_qkv_2sg);

        double t_ring = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            for (int l = 0; l < 5; l++) {
                [m->e setComputePipelineState:p_qkv];
                m4Buf(m, q32, 0); m4Buf(m, k32, 1); m4Buf(m, v32, 2); m4Buf(m, L[l].qn, 3); m4Buf(m, L[l].kn, 4);
                m4Buf(m, qcs, 5); m4Buf(m, Q16, 6); m4Buf(m, L[l].ring_K, 7); m4Buf(m, L[l].ring_V, 8);
                [m->e dispatchThreadgroups:MTLSizeMake(24, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                m4Bar(m);
                [m->e setComputePipelineState:p_attn];
                m4Buf(m, Q16, 0); m4Buf(m, L[l].ring_K, 1); m4Buf(m, L[l].ring_V, 2); m4Buf(m, vis, 3);
                m4Buf(m, OP, 4); m4Buf(m, MP, 5); m4Buf(m, LP, 6); m4Bytes(m, &dap, sizeof(dap), 7); m4Buf(m, attn_out16, 8);
                [m->e dispatchThreadgroups:MTLSizeMake(dap.nc, 2, 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                m4Bar(m);
                [m->e setComputePipelineState:p_amg];
                m4Buf(m, OP, 0); m4Buf(m, MP, 1); m4Buf(m, LP, 2); m4Buf(m, attn_out16, 3); m4Bytes(m, &dap.nc, 4, 4);
                [m->e dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                m4Bar(m);
            }
        });
        printf("  5L d_qkv+ring(W=2048)+amg:     %.3f ms\n", t_ring);

        double t_o_1sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) { for (int l=0;l<5;l++){ encLut4(m, p_lut4_1sg, 32, &L[l].o, attn_out16, dummy, mix_send, 1u); m4Bar(m);} });
        double t_o_2sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) { for (int l=0;l<5;l++){ encLut4(m, p_lut4_2sg, 64, &L[l].o, attn_out16, dummy, mix_send, 1u); m4Bar(m);} });
        double t_o_4sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) { for (int l=0;l<5;l++){ encLut4(m, p_lut4_4sg, 128, &L[l].o, attn_out16, dummy, mix_send, 1u); m4Bar(m);} });
        printf("  5L o_proj (26.2 MB):           1sg=%.3f ms | 2sg=%.3f ms | 4sg=%.3f ms\n", t_o_1sg, t_o_2sg, t_o_4sg);

        double t_gu_1sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            for (int l=0;l<5;l++){ encLut4(m, p_lut4_1sg, 32, &L[l].gate, g0_16, ffn_g32, dummy, 0u); encLut4(m, p_lut4_1sg, 32, &L[l].up, g0_16, ffn_u32, dummy, 0u); m4Bar(m);}
        });
        double t_gu_2sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            for (int l=0;l<5;l++){ encLut4(m, p_lut4_2sg, 64, &L[l].gate, g0_16, ffn_g32, dummy, 0u); encLut4(m, p_lut4_2sg, 64, &L[l].up, g0_16, ffn_u32, dummy, 0u); m4Bar(m);}
        });
        double t_gu_4sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            for (int l=0;l<5;l++){ encLut4(m, p_lut4_4sg, 128, &L[l].gate, g0_16, ffn_g32, dummy, 0u); encLut4(m, p_lut4_4sg, 128, &L[l].up, g0_16, ffn_u32, dummy, 0u); m4Bar(m);}
        });
        double gu_mb = (double)F_mlp * 5120.0 * 0.5 * 10.0 / 1e6;
        printf("  5L gate+up (%.1f MB):         1sg=%.3f ms (%.0f GB/s) | 2sg=%.3f ms | 4sg=%.3f ms\n", gu_mb, t_gu_1sg, gu_mb/t_gu_1sg, t_gu_2sg, t_gu_4sg);

        double t_dn_1sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) { for (int l=0;l<5;l++){ encLut4(m, p_lut4_1sg, 32, &L[l].down, ffn_a16, dummy, mix_send, 1u); m4Bar(m);} });
        double t_dn_2sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) { for (int l=0;l<5;l++){ encLut4(m, p_lut4_2sg, 64, &L[l].down, ffn_a16, dummy, mix_send, 1u); m4Bar(m);} });
        double t_dn_4sg = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) { for (int l=0;l<5;l++){ encLut4(m, p_lut4_4sg, 128, &L[l].down, ffn_a16, dummy, mix_send, 1u); m4Bar(m);} });
        double dn_mb = (double)F_mlp * 5120.0 * 0.5 * 5.0 / 1e6;
        printf("  5L down (%.1f MB):            1sg=%.3f ms (%.0f GB/s) | 2sg=%.3f ms | 4sg=%.3f ms\n", dn_mb, t_dn_1sg, dn_mb/t_dn_1sg, t_dn_2sg, t_dn_4sg);

        double t_glue = run_timed(q4, al, cb, at, cbuf, ev, &val, 5, 25, ^(M4Enc *m) {
            uint32_t fn = F_mlp * 8u;
            for (int l = 0; l < 5; l++) {
                [m->e setComputePipelineState:p_rms]; m4Buf(m,x32,0); m4Buf(m,L[l].in_ln,1); m4Buf(m,n16,2); m4Bytes(m,&ms1,4,3);
                [m->e dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(m);
                [m->e setComputePipelineState:p_gc0]; m4Buf(m,n16,0); m4Buf(m,dyn32,1); m4Buf(m,L[l].abase,2); m4Buf(m,g0_16,3);
                [m->e dispatchThreadgroups:MTLSizeMake(20,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(m);
                [m->e setComputePipelineState:p_gc1]; m4Buf(m,x32,0); m4Buf(m,y16,1); m4Buf(m,dyn32,2); m4Buf(m,L[l].abase,3);
                [m->e dispatchThreadgroups:MTLSizeMake(20,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(m);
                [m->e setComputePipelineState:p_rms]; m4Buf(m,x32,0); m4Buf(m,L[l].post_ln,1); m4Buf(m,n16,2); m4Bytes(m,&ms1,4,3);
                [m->e dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(m);
                [m->e setComputePipelineState:p_gc0]; m4Buf(m,n16,0); m4Buf(m,dyn32,1); m4Buf(m,L[l].mbase,2); m4Buf(m,g0_16,3);
                [m->e dispatchThreadgroups:MTLSizeMake(20,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(m);
                [m->e setComputePipelineState:p_sw]; m4Buf(m,ffn_g32,0); m4Buf(m,ffn_u32,1); m4Buf(m,ffn_a16,2); m4Bytes(m,&fn,4,3);
                [m->e dispatchThreadgroups:MTLSizeMake((fn+255u)/256u,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(m);
                [m->e setComputePipelineState:p_gc1]; m4Buf(m,x32,0); m4Buf(m,y16,1); m4Buf(m,dyn32,2); m4Buf(m,L[l].mbase,3);
                [m->e dispatchThreadgroups:MTLSizeMake(20,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(m);
            }
            [m->e setComputePipelineState:p_fin]; m4Buf(m,x32,0); m4Buf(m,final_norm,1); m4Buf(m,head_nw,2); m4Buf(m,x_norm16,3); m4Buf(m,hx16,4); m4Buf(m,r_out,5);
            [m->e dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(m);
        });
        printf("  5L glue (rms+gc0+gc1+sw+fin):  %.3f ms\n", t_glue);

        // 2. Full 5L Attn-only and 5L FFN-only (exact split-CB per layer!)
        double t_5l_attn_cb = 0, t_5l_ffn_cb = 0;
        {
            double ts[25];
            for (int it = -5; it < 25; it++) {
                double t0 = now_us();
                for (int l = 0; l < 5; l++) {
                    [al reset]; [cb beginCommandBufferWithAllocator:al];
                    id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setArgumentTable:at];
                    M4Enc m = {e, at, (uint8_t *)cbuf.contents, cbuf.gpuAddress, 0u};
                    [e setComputePipelineState:p_rms]; m4Buf(&m,x32,0); m4Buf(&m,L[l].in_ln,1); m4Buf(&m,n16,2); m4Bytes(&m,&ms1,4,3);
                    [e dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(&m);
                    encI8(&m, p_i8_4sg, 128, &L[l].akp, n16, dyn32); m4Bar(&m);
                    [e setComputePipelineState:p_gc0]; m4Buf(&m,n16,0); m4Buf(&m,dyn32,1); m4Buf(&m,L[l].abase,2); m4Buf(&m,g0_16,3);
                    [e dispatchThreadgroups:MTLSizeMake(20,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(&m);
                    encLut4(&m, p_lut4_4sg, 128, &L[l].q, g0_16, q32, dummy, 0u);
                    encLut4(&m, p_lut4_4sg, 128, &L[l].k, g0_16, k32, dummy, 0u);
                    encLut4(&m, p_lut4_4sg, 128, &L[l].v, g0_16, v32, dummy, 0u); m4Bar(&m);
                    [e setComputePipelineState:p_qkv]; m4Buf(&m,q32,0); m4Buf(&m,k32,1); m4Buf(&m,v32,2); m4Buf(&m,L[l].qn,3); m4Buf(&m,L[l].kn,4);
                    m4Buf(&m,qcs,5); m4Buf(&m,Q16,6); m4Buf(&m,L[l].ring_K,7); m4Buf(&m,L[l].ring_V,8);
                    [e dispatchThreadgroups:MTLSizeMake(24,8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(&m);
                    [e setComputePipelineState:p_attn]; m4Buf(&m,Q16,0); m4Buf(&m,L[l].ring_K,1); m4Buf(&m,L[l].ring_V,2); m4Buf(&m,vis,3);
                    m4Buf(&m,OP,4); m4Buf(&m,MP,5); m4Buf(&m,LP,6); m4Bytes(&m,&dap,sizeof(dap),7); m4Buf(&m,attn_out16,8);
                    [e dispatchThreadgroups:MTLSizeMake(dap.nc,2,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(&m);
                    [e setComputePipelineState:p_amg]; m4Buf(&m,OP,0); m4Buf(&m,MP,1); m4Buf(&m,LP,2); m4Buf(&m,attn_out16,3); m4Bytes(&m,&dap.nc,4,4);
                    [e dispatchThreadgroups:MTLSizeMake(16,8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; m4Bar(&m);
                    encLut4(&m, p_lut4_1sg, 32, &L[l].o, attn_out16, dummy, mix_send, 1u);
                    [e endEncoding]; [cb endCommandBuffer];
                    uint64_t v = ++val; [q4 commit:&cb count:1]; [q4 signalEvent:ev value:v];
                    while (ev.signaledValue < v) {}
                }
                if (it >= 0) ts[it] = (now_us() - t0) / 1e3;
            }
            qsort(ts, 25, sizeof(double), cmp_double); t_5l_attn_cb = ts[12];
        }
        {
            double ts[25]; uint32_t fn = F_mlp * 8u;
            for (int it = -5; it < 25; it++) {
                double t0 = now_us();
                for (int l = 0; l < 5; l++) {
                    [al reset]; [cb beginCommandBufferWithAllocator:al];
                    id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setArgumentTable:at];
                    M4Enc m = {e, at, (uint8_t *)cbuf.contents, cbuf.gpuAddress, 0u};
                    [e setComputePipelineState:p_gc1]; m4Buf(&m,x32,0); m4Buf(&m,y16,1); m4Buf(&m,dyn32,2); m4Buf(&m,L[l].abase,3);
                    [e dispatchThreadgroups:MTLSizeMake(20,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(&m);
                    [e setComputePipelineState:p_rms]; m4Buf(&m,x32,0); m4Buf(&m,L[l].post_ln,1); m4Buf(&m,n16,2); m4Bytes(&m,&ms1,4,3);
                    [e dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(&m);
                    encI8(&m, p_i8_4sg, 128, &L[l].mkp, n16, dyn32); m4Bar(&m);
                    [e setComputePipelineState:p_gc0]; m4Buf(&m,n16,0); m4Buf(&m,dyn32,1); m4Buf(&m,L[l].mbase,2); m4Buf(&m,g0_16,3);
                    [e dispatchThreadgroups:MTLSizeMake(20,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(&m);
                    encLut4(&m, p_lut4_1sg, 32, &L[l].gate, g0_16, ffn_g32, dummy, 0u);
                    encLut4(&m, p_lut4_1sg, 32, &L[l].up,   g0_16, ffn_u32, dummy, 0u); m4Bar(&m);
                    [e setComputePipelineState:p_sw]; m4Buf(&m,ffn_g32,0); m4Buf(&m,ffn_u32,1); m4Buf(&m,ffn_a16,2); m4Bytes(&m,&fn,4,3);
                    [e dispatchThreadgroups:MTLSizeMake((fn+255u)/256u,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; m4Bar(&m);
                    encLut4(&m, p_lut4_1sg, 32, &L[l].down, ffn_a16, dummy, mix_send, 1u);
                    [e endEncoding]; [cb endCommandBuffer];
                    uint64_t v = ++val; [q4 commit:&cb count:1]; [q4 signalEvent:ev value:v];
                    while (ev.signaledValue < v) {}
                }
                if (it >= 0) ts[it] = (now_us() - t0) / 1e3;
            }
            qsort(ts, 25, sizeof(double), cmp_double); t_5l_ffn_cb = ts[12];
        }
        printf("  5L GPU Attn (5 CBs, W=2048):   %.3f ms\n", t_5l_attn_cb);
        printf("  5L GPU FFN  (5 CBs, 1sg):      %.3f ms  (%.1f MB -> %.0f GB/s)\n", t_5l_ffn_cb, gu_mb+dn_mb+32.8, (gu_mb+dn_mb+32.8)/t_5l_ffn_cb);
        printf("  5L GPU Body (fc+ctxkv+A+F):    %.3f ms  (+11x RDMA 0.38ms = %.3f ms)\n",
               t_fc_1sg + t_ctxkv + t_5l_attn_cb + t_5l_ffn_cb,
               t_fc_1sg + t_ctxkv + t_5l_attn_cb + t_5l_ffn_cb + 0.38);
    }
    return 0;
}
