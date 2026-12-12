// Test the embedded Metal kernels on both sides of the 16-bit route boundary.
// No model files needed. See ../ios_qwen4_verify/DUO_BENCHMARK.md.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "q4_moe_kernels_src.h"

static int checkRoutes(bool nax) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device) return 1;
        if (nax && ![device supportsFamily:(MTLGPUFamily)1010]) {
            puts("NAX route test skipped on this GPU");
            return 0;
        }
        NSError *error = nil;
        auto options = [MTLCompileOptions new];
        if (nax) {
            options.languageVersion = (MTLLanguageVersion)(4 << 16);
            options.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
        }
        auto lib = [device newLibraryWithSource:@(kQ4MoeMetalSource) options:options error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        auto pipeline = [&](NSString *name) {
            NSError *err = nil;
            auto p = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if (!p) { NSLog(@"%@", err); exit(1); }
            return p;
        };
        auto buffer = [&](size_t size) {
            auto b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
            if (!b) exit(1);
            return b;
        };
        constexpr uint32_t T = 8960, P = T * 8;
        constexpr uint32_t routes[] = { 65535, 65536, P - 1 };
        constexpr size_t stride = 4096 * 144;
        // Q4_K with unit scales, zero minimum, all nibbles 1.
        // Every element in each projection matrix is exactly 1/2048.
        auto slab = buffer(3 * stride);
        for (size_t off = 0; off < slab.length; off += 144) {
            auto *block = (uint8_t *)slab.contents + off;
            *(__fp16 *)block = (__fp16)(1.f / 2048);
            memset(block + 2, 0, 2);
            memset(block + 4, 1, 12);
            memset(block + 16, 0x11, 128);
        }
        auto x = buffer(T * 2048 * sizeof(float)), weights = buffer(P * sizeof(float));
        auto slots = buffer(4), offsets = buffer(8), pairs = buffer(sizeof(routes));
        auto act = buffer(P * 512 * sizeof(__fp16)), down = buffer(P * 2048 * (nax ? sizeof(__fp16) : sizeof(float)));
        ((int32_t *)slots.contents)[0] = 0;
        ((uint32_t *)offsets.contents)[0] = 0;
        ((uint32_t *)offsets.contents)[1] = 3;
        memcpy(pairs.contents, routes, sizeof(routes));
        for (int i = 0; i < 3; ++i) {
            std::fill_n((float *)x.contents + (routes[i] >> 3) * 2048, 2048, float(i + 1));
            ((float *)weights.contents)[routes[i]] = 0.5f;
        }
        struct {
            uint64_t gate, up, down, gateStride, upStride, downStride;
            uint32_t tokens, groups;
        } args = {0, stride, 2 * stride, stride, stride, stride, T, 1};
        auto queue = [device newCommandQueue];
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline(nax ? @"moe_gu_nax_q4_K" : @"moe_gu_mm_q4_K")];
        int index = 0;
        for (id<MTLBuffer> b in @[slab, x, slots, offsets, pairs, act])
            [enc setBuffer:b offset:0 atIndex:index++];
        [enc setBytes:&args length:sizeof(args) atIndex:index];
        [enc setThreadgroupMemoryLength:(nax ? 16384 : 8192) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1,8,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];
        [enc setComputePipelineState:pipeline(nax ? @"moe_down_nax_q4_K" : @"moe_down_mm_q4_K")];
        index = 0;
        for (id<MTLBuffer> b in @[slab, act, weights, slots, offsets, pairs, down])
            [enc setBuffer:b offset:0 atIndex:index++];
        [enc setBytes:&args length:sizeof(args) atIndex:index];
        [enc setThreadgroupMemoryLength:8192 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1,32,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { NSLog(@"%@", cb.error); return 1; }
        for (int i = 0; i < 3; ++i) {
            const float v = i + 1;
            float expected = (__fp16)(v * v / (1 + expf(-v)));
            for (int j = 0; j < 512; ++j)
                if (((__fp16 *)act.contents)[routes[i] * 512 + j] != expected) return 1;
            for (int j = 0; j < 2048; ++j) {
                int off = routes[i] * 2048 + j;
                float value = nax ? ((const __fp16 *)down.contents)[off] : ((const float *)down.contents)[off];
                if (value != expected / 8) return 1;
            }
            printf("PASS %s route=%u token=%u\n", nax ? "NAX" : "MMA", routes[i], routes[i] >> 3);
        }
    }
    return 0;
}

int main() {
    return checkRoutes(false) || checkRoutes(true);
}
