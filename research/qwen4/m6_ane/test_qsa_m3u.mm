// Apple9 (M3 Ultra) FP16-KV QSA prefill attention: shared qsa_attend_prefill_kernel vs the
// qsa_attend_prefill_m3u_* variants on identical random data. Checks bit-exact outputs and
// reports GPU time. No model needed.
//
//   clang++ -std=c++17 -O2 -ObjC++ -fobjc-arc test_qsa_m3u.mm -framework Foundation -framework Metal -o /tmp/test_qsa_m3u
//   /tmp/test_qsa_m3u [T=4067] [reps=5] [pos_start=0]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "q4_dense_kernels_src.h"

struct QsaFullArgsHost { uint32_t pos_start, T, max_ctx; };

int main(int argc, char **argv) {
    @autoreleasepool {
        const uint32_t T = argc > 1 ? atoi(argv[1]) : 4067;
        const int reps = argc > 2 ? atoi(argv[2]) : 5;
        const uint32_t pos = argc > 3 ? atoi(argv[3]) : 0;
        const uint32_t ctx = pos + T + 64;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kQ4DenseMetalSource) options:nil error:&err];
        if (!lib) { NSLog(@"%@", err); return 1; }
        auto pso = [&](NSString *n) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [lib newFunctionWithName:n];
            if (!f) return nil;
            return [dev newComputePipelineStateWithFunction:f error:&err];
        };
        auto buf = [&](size_t n) { return [dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.f, 1.f);
        auto q_in = buf((size_t)T * 16 * 256 * 2), k = buf((size_t)ctx * 2 * 256 * 2), v = buf((size_t)ctx * 2 * 256 * 2);
        auto g = buf((size_t)T * 16 * 256 * 4), o_ref = buf((size_t)T * 16 * 256 * 4), o = buf((size_t)T * 16 * 256 * 4);
        for (size_t i = 0; i < (size_t)T * 16 * 256; ++i) ((__fp16 *)q_in.contents)[i] = (__fp16)(nd(rng) * 0.5f);
        for (size_t i = 0; i < (size_t)ctx * 2 * 256; ++i) {
            ((__fp16 *)k.contents)[i] = (__fp16)(nd(rng) * 0.5f);
            ((__fp16 *)v.contents)[i] = (__fp16)nd(rng);
        }
        for (size_t i = 0; i < (size_t)T * 16 * 256; ++i) ((float *)g.contents)[i] = nd(rng);
        QsaFullArgsHost a = {pos, T, ctx};
        auto run = [&](id<MTLComputePipelineState> p, id<MTLBuffer> out, int tok, size_t tgmem, int nthreads) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p];
            [e setBuffer:q_in offset:0 atIndex:0];
            [e setBuffer:k offset:0 atIndex:1];
            [e setBuffer:v offset:0 atIndex:2];
            [e setBuffer:g offset:0 atIndex:3];
            [e setBuffer:out offset:0 atIndex:4];
            [e setBytes:&a length:sizeof(a) atIndex:5];
            [e setThreadgroupMemoryLength:tgmem atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(2, (T + tok - 1) / tok, 1) threadsPerThreadgroup:MTLSizeMake(32, nthreads / 32, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { NSLog(@"%@", cb.error); exit(1); }
            return 1e3 * (cb.GPUEndTime - cb.GPUStartTime);
        };
        auto median = [](std::vector<double> x) { std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
        auto timed = [&](id<MTLComputePipelineState> p, id<MTLBuffer> out, int tok, size_t tgmem, int nthreads) {
            std::vector<double> t;
            for (int r = 0; r <= reps; ++r) { double ms = run(p, out, tok, tgmem, nthreads); if (r) t.push_back(ms); }
            return median(t);
        };
        // Dense-causal FLOPs (QK^T + PV), for scale.
        double gflop = 0;
        for (uint32_t t = 0; t < T; ++t) gflop += 2.0 * 2 * 16 * 256 * (pos + t + 1);
        gflop /= 1e9;
        const size_t n = (size_t)T * 16 * 256;
        double t_ref = timed(pso(@"qsa_attend_prefill_kernel"), o_ref, 2, 27648, 128);
        printf("T=%u pos=%u  shared qsa_attend_prefill_kernel: %.2f ms (%.2f TFLOPS dense-eq)\n", T, pos, t_ref, gflop / t_ref);
        struct V { int tok, qdev, split; } vs[] = {{2,0,0},{2,1,0},{2,1,1},{4,0,1},{4,1,0},{4,1,1},{8,1,1},{3,1,0},{6,1,0},{8,1,0}};
        for (auto vv : vs) {
            NSString *name = [NSString stringWithFormat:@"qsa_attend_prefill_m3u_t%d_q%d_s%d", vv.tok, vv.qdev, vv.split];
            id<MTLComputePipelineState> p = pso(name);
            if (!p) { printf("  %s: missing\n", name.UTF8String); continue; }
            const size_t kw = vv.split ? 128 : 256;
            const size_t tgmem = (vv.qdev ? 0 : (size_t)vv.tok * 4096) + 32 * kw * 2 + (size_t)vv.tok * 256 * 6;
            memset(o.contents, 0xff, n * 4);
            double t = timed(p, o, vv.tok, tgmem, 64 * vv.tok);
            size_t diff = 0; double maxd = 0;
            const float *r = (const float *)o_ref.contents, *x = (const float *)o.contents;
            for (size_t i = 0; i < n; ++i) if (memcmp(r + i, x + i, 4)) { ++diff; maxd = std::max(maxd, (double)fabsf(r[i] - x[i])); }
            printf("  %-34s tgmem=%5zu B  %7.2f ms (%.2fx, %.2f TFLOPS)  %s",
                   name.UTF8String, tgmem, t, t_ref / t, gflop / t, diff ? "DIFFERENT" : "BIT-EXACT");
            if (diff) printf(" (%zu/%zu, max_abs=%.3g)", diff, n, maxd);
            printf("\n");
        }
    }
}
