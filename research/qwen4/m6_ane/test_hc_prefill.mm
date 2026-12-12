// Compare the two Q8 mHC prefill layouts using the Metal source embedded in the app.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include "qwen4_m6_hybrid_engine.mm"

// Use the app's RMSNorm from the hybrid library as the reference. Offset
// the input views to emulate a tile inside a longer prefill allocation.
static void test_combine_norm(id<MTLDevice> device, id<MTLCommandQueue> queue,
                              id<MTLLibrary> dense, MTLCompileOptions *options) {
    NSError *err = nil;
    auto hybrid = [device newLibraryWithSource:kHybridMetalSource options:options error:&err];
    if (!hybrid) NSLog(@"%@", err);
    assert(hybrid);
    auto pipeline = [&](id<MTLLibrary> lib, NSString *name) {
        NSError *error = nil;
        auto pso = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        if (!pso) NSLog(@"%@", error);
        assert(pso);
        return pso;
    };
    auto combine = pipeline(dense, @"mhc_combine_moe_sh_f32_kernel");
    auto norm = pipeline(hybrid, @"hc_norm_and_down_q8");
    auto fused = pipeline(dense, @"mhc_combine_moe_sh_norm_f32");
    constexpr size_t pad = 256;
    auto alloc = [&](size_t n) {
        auto b = [device newBufferWithLength:n * sizeof(float) + 2 * pad options:MTLResourceStorageModeShared];
        assert(b);
        memset(b.contents, 0xff, b.length);
        return b;
    };
    std::mt19937 rng(42);
    for (uint32_t t : {1u, 63u, 2048u, 2944u, 2945u}) {
        @autoreleasepool {
            auto moe = alloc(t * 2048), shared = alloc(t * 2048);
            auto inj = alloc(t * 4), weight = alloc(8192);
            id<MTLBuffer> res[] = {alloc(t * 8192), alloc(t * 8192)};
            id<MTLBuffer> out[] = {alloc(t * 8192), alloc(t * 8192)};
            for (id<MTLBuffer> b in @[moe, shared, inj, weight, res[0]]) {
                auto data = (float *)b.contents;
                for (size_t i = pad / 4; i < (b.length - pad) / 4; ++i)
                    data[i] = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
            }
            memcpy(res[1].contents, res[0].contents, res[0].length);
            double ms[2] = {};
            for (int v : {0, 1, 1, 0}) {
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                auto bind = [&](int n, id<MTLBuffer> b) { [enc setBuffer:b offset:pad atIndex:n]; };
                [enc setComputePipelineState:v ? fused : combine];
                bind(0, res[v]); bind(1, moe); bind(2, shared); bind(3, inj);
                if (v) {
                    bind(4, weight); bind(5, out[v]);
                    [enc dispatchThreadgroups:MTLSizeMake(t, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setBytes:&t length:sizeof(t) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(2048, t, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:norm];
                    bind(0, res[v]); bind(1, weight); bind(2, weight); bind(3, weight);
                    bind(4, out[v]); bind(5, moe); bind(6, inj);
                    [enc setBytes:&t length:sizeof(t) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(4, t, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(!cb.error);
                ms[v] += (cb.GPUEndTime - cb.GPUStartTime) * 500;
            }
            for (auto pair : {res, out}) {
                assert(memcmp(pair[0].contents, pair[1].contents, pair[0].length) == 0);
                auto data = (const uint8_t *)pair[0].contents;
                for (size_t i = 0; i < pad; ++i)
                    assert(data[i] == 0xff && data[pair[0].length - i - 1] == 0xff);
                for (size_t i = pad; i < pair[0].length - pad; i += sizeof(float))
                    assert(std::isfinite(*(const float *)(data + i)));
            }
            printf("T=%u separate=%.3f ms fused=%.3f ms\n", t, ms[0], ms[1]);
        }
    }
    puts("PASS fused mHC residual and RMSNorm match bitwise with intact guards");
}

int main() {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        assert(device);
        if (![device supportsFamily:(MTLGPUFamily)1010] || device.maxThreadgroupMemoryLength < 24576) {
            puts("SKIP wide mHC requires Apple10 and 24 KiB of threadgroup memory");
            return 0;
        }
        auto queue = [device newCommandQueue];
        auto alloc = [&](size_t bytes) {
            auto b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        id<MTLComputePipelineState> pipelines[2][2];
        auto options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)(4 << 16);
        options.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:@(kQ4DenseMetalSource) options:options error:&err];
        if (!lib) { NSLog(@"%@", err); return 1; }
        test_combine_norm(device, queue, lib, options);
        for (int wide : {0, 1}) {
            for (int up : {0, 1}) {
                NSString *prefix = up ? @"m4_hc_up_mix_q8_" : @"m4_hc_down_q8_";
                NSString *name = [prefix stringByAppendingString:wide ? @"wide" : @"nax"];
                pipelines[wide][up] = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
                if (!pipelines[wide][up]) { NSLog(@"%@", err); return 1; }
            }
        }
        constexpr uint32_t cap = 8960;
        constexpr NSUInteger offset = 256;
        auto x = alloc(cap * 8192 * sizeof(float));
        auto wd = alloc(8192 * 260), wu = alloc(8192 * 256);
        auto sd = alloc(260 * sizeof(float)), su = alloc(8192 * sizeof(float));
        std::mt19937 rng(10);
        for (id<MTLBuffer> b in @[x, sd, su]) {
            float scale = b == x ? 1.0f : 0.00025f;
            for (size_t i = 0; i < b.length / sizeof(float); i++)
                ((float *)b.contents)[i] = std::uniform_real_distribution<float>(-scale, scale)(rng);
        }
        for (id<MTLBuffer> b in @[wd, wu])
            for (size_t i = 0; i < b.length; i++) ((int8_t *)b.contents)[i] = int8_t(rng());
        for (uint32_t t : {24u, 63u, 64u, 65u, 128u, 1023u, 1024u, 1025u, 2944u, 3072u, 8887u, cap}) {
            @autoreleasepool {
                id<MTLBuffer> lo[2], inj[2], out[2];
                double times[2] = {};
                for (int wide : {0, 1}) {
                    lo[wide] = alloc(2 * offset + t * 256 * sizeof(float));
                    inj[wide] = alloc(2 * offset + t * 4 * sizeof(float));
                    out[wide] = alloc(2 * offset + t * 2048 * sizeof(float));
                    for (id<MTLBuffer> b in @[lo[wide], inj[wide], out[wide]])
                        memset(b.contents, 0xff, b.length);
                }
                // Repeat in reverse order for GPU timing. Both pipelines must write
                // the entire live region and leave both 256-byte guards untouched.
                for (int wide : {0, 1, 1, 0}) {
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pipelines[wide][0]];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:wd offset:0 atIndex:1];
                    [enc setBuffer:sd offset:0 atIndex:2];
                    [enc setBuffer:lo[wide] offset:offset atIndex:3];
                    [enc setBuffer:inj[wide] offset:offset atIndex:4];
                    [enc setBytes:&t length:sizeof(t) atIndex:5];
                    [enc setThreadgroupMemoryLength:wide ? 24576 : 16384 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((t + 63) / 64, wide ? 3 : 5, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc setComputePipelineState:pipelines[wide][1]];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:lo[wide] offset:offset atIndex:1];
                    [enc setBuffer:wu offset:0 atIndex:2];
                    [enc setBuffer:su offset:0 atIndex:3];
                    [enc setBuffer:out[wide] offset:offset atIndex:4];
                    [enc setBytes:&t length:sizeof(t) atIndex:5];
                    [enc setThreadgroupMemoryLength:wide ? 4096 : 16384 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((t + 63) / 64, 32, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error) { NSLog(@"%@", cb.error); return 1; }
                    times[wide] += (cb.GPUEndTime - cb.GPUStartTime) * 500;
                }
                for (auto pair : {lo, inj, out}) {
                    auto a = pair[0], b = pair[1];
                    assert(memcmp(a.contents, b.contents, a.length) == 0);
                    auto data = (const uint8_t *)a.contents;
                    for (size_t i = 0; i < offset; ++i)
                        assert(data[i] == 0xff && data[a.length - i - 1] == 0xff);
                    for (size_t i = offset; i < a.length - offset; i += sizeof(float))
                        assert(std::isfinite(*(const float *)(data + i)));
                }
                printf("T=%u base=%.3f ms wide=%.3f ms\n", t, times[0], times[1]);
            }
        }
        puts("PASS mHC projection, injection and gated output match bitwise with intact guards");
    }
}
