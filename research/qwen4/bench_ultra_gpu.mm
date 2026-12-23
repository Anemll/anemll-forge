// Standalone Apple Silicon GPU microbenchmark (no model files required).
// Measures the 4 hardware primitives that govern M5 Ultra / M5 Max / M3 Ultra decode speed:
//   1. CPU<->GPU command-buffer handoff gaps (ahead vs shared-event spin vs pre-encoded vs waitUntilCompleted)
//   2. Sustained & scattered GPU read bandwidth (shared vs private, 16/64/352 KB blocks)
//   3. Concurrent-encoder memoryBarrierWithScope cost across small..large grids (pure Metal + NAX IQ4_XS)
//   4. NAX dense verify matmul SIMD-group count (Q4H_DENSE_NSG = 2, 4, 8, 16) on real Qwen4-35B shapes
//
// Build & run (~1s compile, ~10s run):
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal \
//     research/qwen4/bench_ultra_gpu.mm -o /tmp/bench_ultra_gpu && /tmp/bench_ultra_gpu

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "m6_ane/q4_dense_kernels_src.h"

struct DenseArgs {
    uint64_t off;
    uint32_t K, N, T;
    float alpha;
    uint32_t nsg, rb;
};

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = (size_t)(p * (double)(v.size() - 1));
    if (idx >= v.size()) idx = v.size() - 1;
    return v[idx];
}

static const char *kUtilMetalSrc = R"(
#include <metal_stdlib>
using namespace metal;

kernel void fma_work(device float *b [[buffer(0)]],
                     constant uint &n [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    float v = b[t];
    for (uint i = 0; i < n; ++i) v = fma(v, 0.999f, 0.5f);
    b[t] = v;
}

kernel void read_bw(device const uint4 *b [[buffer(0)]],
                    device const uint *blk [[buffer(1)]],
                    device uint *o [[buffer(2)]],
                    constant uint &n4 [[buffer(3)]],
                    uint g [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]],
                    uint nt [[threads_per_threadgroup]]) {
    device const uint4 *p = b + (ulong)blk[g] * n4;
    uint4 a = 0;
    for (uint i = t; i + 3 * nt < n4; i += 4 * nt) {
        a ^= p[i];
        a += p[i + nt];
        a ^= p[i + 2 * nt];
        a += p[i + 3 * nt];
    }
    if (a.x == 0x12345678u && a.y == 77u) o[t] = a.z;
}

kernel void barrier_ping(device uint4 *buf [[buffer(0)]],
                         constant uint &stride4 [[buffer(1)]],
                         uint g [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
    uint idx = g * stride4 + t;
    uint4 v = buf[idx];
    v ^= uint4(1u, 3u, 5u, 7u);
    buf[idx] = v;
}
)";

static void run_handoff_bench(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> utilLib) {
    printf("\n=== 1. CPU<->GPU Command-Buffer Handoff Gaps ===\n");
    NSError *err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[utilLib newFunctionWithName:@"fma_work"] error:&err];
    if (!p) { printf("  ERROR: %s\n", err.localizedDescription.UTF8String); return; }
    id<MTLBuffer> buf = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    uint64_t val = 0;

    auto mk = [&](uint32_t iters) {
        id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:p];
        [en setBuffer:buf offset:0 atIndex:0];
        [en setBytes:&iters length:4 atIndex:1];
        [en dispatchThreads:MTLSizeMake(1 << 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [en endEncoding];
        [cb encodeSignalEvent:ev value:++val];
        return cb;
    };

    const char *names[] = {
        "all committed ahead",
        "spin on event, then encode + commit",
        "pre-encoded ahead, commit on event",
        "waitUntilCompleted, encode, commit",
    };

    for (int mode = 0; mode < 4; ++mode) {
        std::vector<double> gaps;
        for (int r = 0; r < 50; ++r) {
            std::vector<id<MTLCommandBuffer>> cs;
            if (mode == 0) {
                for (int i = 0; i < 5; ++i) cs.push_back(mk(4000));
                for (id<MTLCommandBuffer> c : cs) [c commit];
                [cs.back() waitUntilCompleted];
            } else if (mode == 1) {
                for (int i = 0; i < 5; ++i) {
                    id<MTLCommandBuffer> c = mk(4000);
                    [c commit];
                    uint64_t w = val;
                    while (ev.signaledValue < w) {}
                    cs.push_back(c);
                }
            } else if (mode == 2) {
                std::vector<uint64_t> vs;
                for (int i = 0; i < 5; ++i) {
                    id<MTLCommandBuffer> c = mk(4000);
                    [c enqueue];
                    cs.push_back(c);
                    vs.push_back(val);
                }
                for (int i = 0; i < 5; ++i) {
                    [cs[i] commit];
                    while (ev.signaledValue < vs[i]) {}
                }
            } else {
                for (int i = 0; i < 5; ++i) {
                    id<MTLCommandBuffer> c = mk(4000);
                    [c commit];
                    [c waitUntilCompleted];
                    cs.push_back(c);
                }
            }
            [cs.back() waitUntilCompleted];
            if (r < 10) continue;
            for (size_t i = 1; i < cs.size(); ++i) {
                gaps.push_back((cs[i].GPUStartTime - cs[i - 1].GPUEndTime) * 1e6);
            }
        }
        printf("  %-38s median %5.0f us | p90 %5.0f us\n",
               names[mode], percentile(gaps, 0.5), percentile(gaps, 0.9));
    }
    fflush(stdout);
}

static void run_bandwidth_bench(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> utilLib, uint64_t ramGB) {
    const size_t totalBytes = (ramGB >= 64) ? (1024ull << 20) : (512ull << 20);
    printf("\n=== 2. GPU Read Bandwidth (%zu MiB working set, best of 8) ===\n", totalBytes >> 20);
    NSError *err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[utilLib newFunctionWithName:@"read_bw"] error:&err];
    if (!p) { printf("  ERROR: %s\n", err.localizedDescription.UTF8String); return; }

    id<MTLBuffer> bs = [dev newBufferWithLength:totalBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bp = [dev newBufferWithLength:totalBytes options:MTLResourceStorageModePrivate];
    if (!bs || !bp) { printf("  ERROR: failed to allocate %zu MiB buffers\n", totalBytes >> 20); return; }
    // Touch pages once so OS maps physical memory before timing.
    uint64_t *raw = (uint64_t *)bs.contents;
    for (size_t i = 0; i < totalBytes / 8; i += 2048) raw[i] = i * 0x9e3779b97f4a7c15ull;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:bs sourceOffset:0 toBuffer:bp destinationOffset:0 size:totalBytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    id<MTLBuffer> out = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];

    for (uint32_t kb : {16u, 64u, 352u}) {
        for (int sc = 0; sc < 2; ++sc) {
            uint32_t n4 = (kb * 1024u) / 16u;
            uint32_t nb = (uint32_t)(totalBytes / (kb * 1024ull));
            std::vector<uint32_t> ids(nb);
            for (uint32_t i = 0; i < nb; ++i) ids[i] = i;
            if (sc) std::shuffle(ids.begin(), ids.end(), std::mt19937(7));
            uint32_t use = nb; // read full working set to defeat large Ultra SLC
            id<MTLBuffer> bi = [dev newBufferWithBytes:ids.data() length:nb * 4 options:MTLResourceStorageModeShared];
            double best[2] = {0.0, 0.0};
            id<MTLBuffer> bufs[2] = {bs, bp};
            for (int r = 0; r < 8; ++r) {
                for (int k = 0; k < 2; ++k) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                    [en setComputePipelineState:p];
                    [en setBuffer:bufs[k] offset:0 atIndex:0];
                    [en setBuffer:bi offset:0 atIndex:1];
                    [en setBuffer:out offset:0 atIndex:2];
                    [en setBytes:&n4 length:4 atIndex:3];
                    [en dispatchThreadgroups:MTLSizeMake(use, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [en endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    double dt = cb.GPUEndTime - cb.GPUStartTime;
                    if (dt > 0) best[k] = std::max(best[k], (double)use * kb * 1024.0 / 1e9 / dt);
                }
            }
            printf("  block %3u KB %-10s  shared %6.1f GB/s | private %6.1f GB/s\n",
                   kb, sc ? "scattered" : "sequential", best[0], best[1]);
        }
    }
    fflush(stdout);
}

static void run_barrier_ping_bench(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> utilLib) {
    printf("\n=== 3. Pure Barrier Latency (Concurrent Encoder, Tiny 1-Read/Write Wave) ===\n");
    NSError *err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[utilLib newFunctionWithName:@"barrier_ping"] error:&err];
    if (!p) { printf("  ERROR: %s\n", err.localizedDescription.UTF8String); return; }

    const uint32_t stride4 = 64;
    const uint32_t maxTG = 1536;
    id<MTLBuffer> buf = [dev newBufferWithLength:(size_t)maxTG * stride4 * 16 options:MTLResourceStorageModePrivate];

    for (uint32_t tg : {1u, 16u, 32u, 64u, 128u, 256u, 512u, 1536u}) {
        double med[2] = {0.0, 0.0};
        for (int bar = 0; bar < 2; ++bar) {
            std::vector<double> v;
            const int W = 400;
            for (int r = 0; r < 15; ++r) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> en = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [en setComputePipelineState:p];
                [en setBuffer:buf offset:0 atIndex:0];
                [en setBytes:&stride4 length:4 atIndex:1];
                for (int i = 0; i < W; ++i) {
                    [en dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    if (bar) [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [en endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (r >= 3) v.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / W);
            }
            med[bar] = percentile(v, 0.5);
        }
        printf("  TGs=%4u  no-barrier %5.2f us | with-barrier %5.2f us | delta +%5.2f us/barrier\n",
               tg, med[0], med[1], med[1] - med[0]);
    }
    fflush(stdout);
}

static void run_nax_dense_bench(id<MTLDevice> dev, id<MTLCommandQueue> q, uint64_t ramGB) {
    printf("\n=== 4. NAX Dense Verify Kernels: Barrier Cost & Q4H_DENSE_NSG Sweep (T=5) ===\n");
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = (MTLLanguageVersion)(4 << 16);
    opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @"1"};
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kQ4DenseMetalSource) options:opts error:&err];
    if (!lib) {
        printf("  [SKIP] Metal 4 NAX tensor library unavailable on this GPU (%s)\n",
               err ? err.localizedDescription.UTF8String : "unsupported");
        return;
    }

    const size_t WB = (ramGB >= 64) ? (1024ull << 20) : (512ull << 20);
    id<MTLBuffer> w = [dev newBufferWithLength:WB options:MTLResourceStorageModeShared];
    {
        std::mt19937_64 rng(5);
        uint64_t *u = (uint64_t *)w.contents;
        for (size_t i = 0; i < WB / 8; i += 8) {
            uint64_t x = rng() & 0x3fff3fff3fff3fffull;
            u[i] = x; u[i+1] = x; u[i+2] = x; u[i+3] = x;
            u[i+4] = x; u[i+5] = x; u[i+6] = x; u[i+7] = x;
        }
    }
    id<MTLBuffer> x = [dev newBufferWithLength:4096 * 16 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [dev newBufferWithLength:12288 * 16 * 4 options:MTLResourceStorageModeShared];
    for (int i = 0; i < 4096 * 16; ++i) ((float *)x.contents)[i] = ((i * 7919) % 2048 - 1024) / 1024.0f;

    // 4a. IQ4_XS K=2048 barrier vs no-barrier across real Qwen4 grid sizes (nsg=4)
    {
        MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
        short nsg = 4;
        int K = 2048;
        [fc setConstantValue:&nsg type:MTLDataTypeShort atIndex:0];
        [fc setConstantValue:&K type:MTLDataTypeInt atIndex:1];
        id<MTLFunction> fn = [lib newFunctionWithName:@"q4_mma_iq4_xs_nt1_rt1" constantValues:fc error:&err];
        id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (pso) {
            printf("  -- 4a. IQ4_XS K=2048 (T=5, nsg=4) With vs Without Barrier --\n");
            size_t off = 0;
            const uint32_t rb = (2048 / 256) * 136;
            for (uint32_t tg : {32u, 64u, 128u, 256u, 512u, 1536u}) {
                const size_t bytes = (size_t)rb * tg * 8;
                double med[2] = {0.0, 0.0};
                for (int bar = 0; bar < 2; ++bar) {
                    std::vector<double> v;
                    const int W = (tg >= 1024) ? 60 : 120;
                    for (int r = 0; r < 12; ++r) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        [en setComputePipelineState:pso];
                        [en setBuffer:x offset:0 atIndex:1];
                        [en setBuffer:y offset:0 atIndex:2];
                        [en setThreadgroupMemoryLength:4 * 256 atIndex:0];
                        for (int i = 0; i < W; ++i) {
                            if (off + bytes > WB) off = 0;
                            DenseArgs a{0, 2048, tg * 8, 5, 1.0f, 4, rb};
                            [en setBuffer:w offset:off atIndex:0];
                            [en setBytes:&a length:sizeof(a) atIndex:3];
                            [en dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            if (bar) [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            off += (bytes + 255) & ~255ull;
                        }
                        [en endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.error) { printf("  ERR: %s\n", cb.error.localizedDescription.UTF8String); break; }
                        if (r >= 2) v.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / W);
                    }
                    med[bar] = percentile(v, 0.5);
                }
                double bw_bar = med[1] > 0 ? (double)bytes / med[1] / 1e3 : 0.0;
                double bw_nob = med[0] > 0 ? (double)bytes / med[0] / 1e3 : 0.0;
                printf("  TGs=%4u (%5.2f MB/wave): with-bar %6.1f us (%5.0f GB/s) | no-bar %6.1f us (%5.0f GB/s) | delta +%5.1f us\n",
                       tg, bytes / 1e6, med[1], bw_bar, med[0], bw_nob, med[1] - med[0]);
            }
        }
    }

    // 4b. Real Qwen4-35B verify dense shapes: Q4H_DENSE_NSG = 2, 4, 8, 16
    printf("  -- 4b. Real Qwen4-35B Verify Shapes: nsg = 2, 4, 8, 16 (T=5, with barrier) --\n");
    struct Shape {
        const char *name;
        NSString *fn;
        int K;
        uint32_t rb;
        uint32_t tgs;
    } shapes[] = {
        {"GDN out   (IQ4_XS, 256 TG, K=4096)", @"q4_mma_iq4_xs_nt1_rt1", 4096, (4096 / 256) * 136, 256},
        {"GDN in    (IQ4_XS,1536 TG, K=2048)", @"q4_mma_iq4_xs_nt1_rt1", 2048, (2048 / 256) * 136, 1536},
        {"ShExp up  (Q8_0,    64 TG, K=2048)", @"q4_mma_q8_0_nt1_rt1",   2048, (2048 / 32)  * 34,  64},
        {"ShExp dn  (Q8_0,   256 TG, K=512 )", @"q4_mma_q8_0_nt1_rt1",   512,  (512  / 32)  * 34,  256},
    };

    size_t off = 0;
    for (const auto &sh : shapes) {
        printf("  %-36s:", sh.name);
        const size_t bytes = (size_t)sh.rb * sh.tgs * 8;
        for (int nsg : {2, 4, 8, 16}) {
            MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
            short g = (short)nsg;
            int K = sh.K;
            [fc setConstantValue:&g type:MTLDataTypeShort atIndex:0];
            [fc setConstantValue:&K type:MTLDataTypeInt atIndex:1];
            id<MTLFunction> fn = [lib newFunctionWithName:sh.fn constantValues:fc error:&err];
            id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!pso) { printf("  nsg%-2d n/a   ", nsg); continue; }
            std::vector<double> v;
            const int W = (sh.tgs >= 1024) ? 50 : 80;
            for (int r = 0; r < 12; ++r) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> en = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [en setComputePipelineState:pso];
                [en setBuffer:x offset:0 atIndex:1];
                [en setBuffer:y offset:0 atIndex:2];
                [en setThreadgroupMemoryLength:(size_t)nsg * 256 atIndex:0];
                for (int i = 0; i < W; ++i) {
                    if (off + bytes > WB) off = 0;
                    DenseArgs a{0, (uint32_t)sh.K, sh.tgs * 8, 5, 1.0f, (uint32_t)nsg, sh.rb};
                    [en setBuffer:w offset:off atIndex:0];
                    [en setBytes:&a length:sizeof(a) atIndex:3];
                    [en dispatchThreadgroups:MTLSizeMake(sh.tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
                    [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    off += (bytes + 255) & ~255ull;
                }
                [en endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) { v.clear(); break; }
                if (r >= 2) v.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / W);
            }
            if (!v.empty()) {
                double us = percentile(v, 0.5);
                printf("  nsg%-2d %6.1f us", nsg, us);
            } else {
                printf("  nsg%-2d ERR   ", nsg);
            }
        }
        printf("\n");
        fflush(stdout);
    }

    // 4c. The verify uses three weight formats for the GDN and attention products; the best layout can differ by format.
    printf("  -- 4c. Layout per weight format, us per wave (T=5, with barrier; SIMD groups x output rows per threadgroup) --\n");
    struct Fmt { const char *name, *fn; uint32_t b256; } fmts[] = {{"IQ4_XS", "iq4_xs", 136}, {"Q4_K", "q4_K", 144}, {"Q5_K", "q5_K", 176}};
    struct Dim { const char *name; int K; uint32_t N; } dims[] = {{"out", 4096, 2048}, {"in ", 2048, 12288}};
    for (const auto &d : dims) for (const auto &f : fmts) {
        printf("  %s %-6s:", d.name, f.name);
        const uint32_t rb = (uint32_t)d.K / 256 * f.b256;
        const size_t bytes = (size_t)rb * d.N;
        for (int nt : {1, 2}) for (int nsg : {4, 8, 16}) {
            MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
            short g = (short)nsg;
            int K = d.K;
            [fc setConstantValue:&g type:MTLDataTypeShort atIndex:0];
            [fc setConstantValue:&K type:MTLDataTypeInt atIndex:1];
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithFormat:@"q4_mma_%s_nt%d_rt1", f.fn, nt] constantValues:fc error:&err];
            id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!pso) { printf("  %dx%d n/a", nsg, 8 * nt); continue; }
            std::vector<double> v;
            const int W = d.N > 4096 ? 24 : 60;
            for (int r = 0; r < 9; ++r) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> en = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [en setComputePipelineState:pso];
                [en setBuffer:x offset:0 atIndex:1];
                [en setBuffer:y offset:0 atIndex:2];
                [en setThreadgroupMemoryLength:(size_t)nsg * nt * 256 atIndex:0];
                for (int i = 0; i < W; ++i) {
                    if (off + bytes > WB) off = 0;
                    DenseArgs a{0, (uint32_t)d.K, d.N, 5, 1.0f, (uint32_t)nsg, rb};
                    [en setBuffer:w offset:off atIndex:0];
                    [en setBytes:&a length:sizeof(a) atIndex:3];
                    [en dispatchThreadgroups:MTLSizeMake(d.N / (8 * nt), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
                    [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    off += (bytes + 255) & ~255ull;
                }
                [en endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) { v.clear(); break; }
                if (r >= 2) v.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / W);
            }
            if (v.empty()) printf("  %dx%d ERR", nsg, 8 * nt);
            else printf("  %dx%d %.1f", nsg, 8 * nt, percentile(v, 0.5));
        }
        printf("\n");
        fflush(stdout);
    }
}

// --load <seconds>: keep every core busy, as the full-speed reference for the GPU clock sample.
static int run_load(id<MTLDevice> dev, id<MTLCommandQueue> q, double seconds) {
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kUtilMetalSrc) options:nil error:&err];
    id<MTLComputePipelineState> p = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fma_work"] error:&err] : nil;
    if (!p) { fprintf(stderr, "ERROR: %s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLBuffer> b = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModePrivate];
    const uint32_t iters = 20000;
    const double end = CFAbsoluteTimeGetCurrent() + seconds;
    while (CFAbsoluteTimeGetCurrent() < end) {
        id<MTLCommandBuffer> last = nil;
        for (int i = 0; i < 4; ++i) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
            [en setComputePipelineState:p];
            [en setBuffer:b offset:0 atIndex:0];
            [en setBytes:&iters length:4 atIndex:1];
            [en dispatchThreads:MTLSizeMake(1 << 18, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [en endEncoding];
            [cb commit];
            last = cb;
        }
        [last waitUntilCompleted];
    }
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "ERROR: no Metal device\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (argc > 2 && !strcmp(argv[1], "--load")) return run_load(dev, q, atof(argv[2]));
        uint64_t ramGB = NSProcessInfo.processInfo.physicalMemory / (1024ull * 1024ull * 1024ull);
        printf("ANEMLL Forge Standalone GPU Microbenchmark\n");
        printf("  Device: %s | RAM: %llu GB | MaxWorkingSet: %.1f GB\n",
               dev.name.UTF8String, ramGB, dev.recommendedMaxWorkingSetSize / 1e9);

        NSError *err = nil;
        id<MTLLibrary> utilLib = [dev newLibraryWithSource:@(kUtilMetalSrc) options:nil error:&err];
        if (!utilLib) { fprintf(stderr, "ERROR: util library compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }

        // Brief ~150 ms GPU warmup so DVFS ramps out of idle P-state before timing.
        {
            id<MTLComputePipelineState> wp = [dev newComputePipelineStateWithFunction:[utilLib newFunctionWithName:@"fma_work"] error:&err];
            if (wp) {
                id<MTLBuffer> wb = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModePrivate];
                uint32_t iters = 20000;
                for (int w = 0; w < 12; ++w) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                    [en setComputePipelineState:wp];
                    [en setBuffer:wb offset:0 atIndex:0];
                    [en setBytes:&iters length:4 atIndex:1];
                    [en dispatchThreads:MTLSizeMake(1 << 18, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [en endEncoding];
                    [cb commit];
                    if (w == 11) [cb waitUntilCompleted];
                }
            }
        }

        run_handoff_bench(dev, q, utilLib);
        run_bandwidth_bench(dev, q, utilLib, ramGB);
        run_barrier_ping_bench(dev, q, utilLib);
        run_nax_dense_bench(dev, q, ramGB);
        printf("\n=== DONE ===\n");
    }
    return 0;
}
