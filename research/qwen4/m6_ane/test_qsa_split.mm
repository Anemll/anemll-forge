// Build on a Mac with clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation
// -framework Metal test_qsa_split.mm -o /tmp/test_qsa_split
// Runs the iOS shader source directly. No model, Core AI cache or downloads.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include "q4_dense_kernels_src.h"

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "No Metal device\n"); return 1; }
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(kQ4DenseMetalSource)
                                                      options:nil error:&error];
        if (!library) { NSLog(@"%@", error); return 1; }
        auto pipeline = [&](NSString *name) {
            NSError *err = nil;
            auto pso = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&err];
            if (!pso) { NSLog(@"%@", err); exit(1); }
            return pso;
        };
        auto serial = pipeline(@"qsa_attend_gate_kernel");
        auto part = pipeline(@"qsa_gate_split_part");
        auto one = pipeline(@"qsa_gate_split_one");
        auto reduce = pipeline(@"qsa_gate_split_reduce");
        id<MTLComputePipelineState> splitNax = nil, split64 = nil, prefillNorm64 = nil;
        id<MTLComputePipelineState> splitOnly = nil, prefillOnly = nil;
        id<MTLComputePipelineState> splitUnchanged = nil, prefillUnchanged = nil;
        constexpr size_t splitBytes = 64 * 98 + 16 * 256 * sizeof(__fp16);
        if ([device supportsFamily:(MTLGPUFamily)1010]) {
            auto opts = [MTLCompileOptions new];
            opts.languageVersion = (MTLLanguageVersion)(4 << 16);
            opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1, @"Q4_QSA_WIDE": @1};
            auto lib = [device newLibraryWithSource:@(kQ4DenseMetalSource) options:opts error:&error];
            if (!lib) { NSLog(@"%@", error); return 1; }
            splitNax = [device newComputePipelineStateWithFunction:
                        [lib newFunctionWithName:@"qsa_gate_split_nax"] error:&error];
            if (!splitNax || splitNax.threadExecutionWidth != 32 ||
                splitNax.maxTotalThreadsPerThreadgroup < 64 ||
                splitNax.staticThreadgroupMemoryLength + splitBytes > device.maxThreadgroupMemoryLength) {
                NSLog(@"NAX split unavailable: %@", error);
                return 1;
            }
            opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1, @"Q4_QSA_DEEP": @1,
                                        @"Q4_QSA_HEAD_ORDER": @1, @"Q4_QSA_NORM64": @3};
            lib = [device newLibraryWithSource:@(kQ4DenseMetalSource) options:opts error:&error];
            if (!lib) { NSLog(@"%@", error); return 1; }
            split64 = [device newComputePipelineStateWithFunction:
                       [lib newFunctionWithName:@"qsa_gate_split_nax"] error:&error];
            prefillNorm64 = [device newComputePipelineStateWithFunction:
                             [lib newFunctionWithName:@"qsa_attend_prefill_kernel"] error:&error];
            if (!split64 || !prefillNorm64 || split64.maxTotalThreadsPerThreadgroup < 64 ||
                prefillNorm64.maxTotalThreadsPerThreadgroup < 256) {
                NSLog(@"NAX norm64 unavailable: %@", error);
                return 1;
            }
            for (int mask : {1, 2}) {
                opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1, @"Q4_QSA_DEEP": @1,
                                            @"Q4_QSA_HEAD_ORDER": @1, @"Q4_QSA_NORM64": @(mask)};
                lib = [device newLibraryWithSource:@(kQ4DenseMetalSource) options:opts error:&error];
                if (!lib) { NSLog(@"%@", error); return 1; }
                auto pf = [device newComputePipelineStateWithFunction:
                           [lib newFunctionWithName:@"qsa_attend_prefill_kernel"] error:&error];
                auto dec = [device newComputePipelineStateWithFunction:
                            [lib newFunctionWithName:@"qsa_gate_split_nax"] error:&error];
                if (!pf || !dec) { NSLog(@"%@", error); return 1; }
                if (mask == 1) { prefillOnly = pf; splitUnchanged = dec; }
                else { prefillUnchanged = pf; splitOnly = dec; }
            }
        }
        auto queue = [device newCommandQueue];
        auto buffer = [&](size_t size) {
            auto b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
            if (!b) { fprintf(stderr, "Buffer allocation failed\n"); exit(1); }
            return b;
        };
        constexpr uint32_t ctx = 65536, rows = 12 * 16, dim = 256;
        auto q = buffer(rows * dim * sizeof(__fp16));
        auto k = buffer(ctx * 2 * dim * sizeof(__fp16));
        auto v = buffer(k.length);
        auto gate = buffer(rows * dim * sizeof(float));
        auto baseline = buffer(gate.length), result = buffer(gate.length);
        auto partial = buffer(64 * 16 * dim * sizeof(float));
        auto stats = buffer(64 * 16 * 2 * sizeof(float));
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> sample(-1.5f, 1.5f);
        for (id<MTLBuffer> b in @[q, k, v]) {
            for (size_t i = 0; i < b.length / sizeof(__fp16); ++i)
                ((__fp16 *)b.contents)[i] = (__fp16)sample(rng);
        }
        for (size_t i = 0; i < rows * dim; ++i) ((float *)gate.contents)[i] = sample(rng);
        for (uint32_t t = 1; t <= 12; ++t) {
            for (uint32_t pos : {512u, 513u, 514u, 515u, 4093u, 4096u, 8191u, 17847u, ctx - t, 1024u}) {
                // Force a future key to dominate the second query by >200
                // logit units. The first row must exclude it even in max().
                if (pos == 1024 && t != 2) continue;
                const bool adversarial = pos == 1024 || (pos == 8191 && t > 1);
                auto *q0 = (__fp16 *)q.contents;
                auto *future = (__fp16 *)k.contents + (pos + 1) * 2 * dim;
                __fp16 saved[3 * dim];
                if (adversarial) {
                    std::copy_n(q0, dim, saved);
                    std::copy_n(q0 + 16 * dim, dim, saved + dim);
                    std::copy_n(future, dim, saved + 2 * dim);
                    std::fill_n(q0, dim, (__fp16)2);
                    std::fill_n(q0 + 16 * dim, dim, (__fp16)2);
                    std::fill_n(future, dim, (__fp16)8);
                }
                @autoreleasepool {
                    const uint32_t splits = 64 / t;
                    const uint32_t args[] = { pos, t, ctx };
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    [enc setBuffer:q offset:0 atIndex:0];
                    [enc setBuffer:k offset:0 atIndex:1];
                    [enc setBuffer:v offset:0 atIndex:2];
                    [enc setBuffer:gate offset:0 atIndex:3];
                    [enc setBuffer:baseline offset:0 atIndex:4];
                    [enc setBytes:args length:sizeof(args) atIndex:5];
                    [enc setComputePipelineState:serial];
                    [enc dispatchThreadgroups:MTLSizeMake(2,t,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error) { NSLog(@"%@", cb.error); return 1; }
                    double serialMs = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;

                    auto split = [&](id<MTLComputePipelineState> pipeline) {
                        cb = [queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pipeline];
                        [enc setBuffer:q offset:0 atIndex:0];
                        [enc setBuffer:k offset:0 atIndex:1];
                        [enc setBuffer:v offset:0 atIndex:2];
                        [enc setBytes:args length:sizeof(args) atIndex:5];
                        [enc setBuffer:partial offset:0 atIndex:3];
                        [enc setBuffer:stats offset:0 atIndex:4];
                        const bool nax = pipeline != part && pipeline != one;
                        if (nax) [enc setThreadgroupMemoryLength:splitBytes atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(2,(t+1)/2,splits)
                            threadsPerThreadgroup:(nax ? MTLSizeMake(32,2,1) : MTLSizeMake(256,1,1))];
                        [enc setComputePipelineState:reduce];
                        [enc setBuffer:partial offset:0 atIndex:0];
                        [enc setBuffer:stats offset:0 atIndex:1];
                        [enc setBuffer:gate offset:0 atIndex:2];
                        [enc setBuffer:result offset:0 atIndex:3];
                        [enc setBytes:&splits length:sizeof(splits) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(16,t,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.error) { NSLog(@"%@", cb.error); exit(1); }
                        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                    };
                    const double splitMs = split(part);
                    if (t == 1) {
                        const size_t size = 16 * dim * sizeof(float);
                        std::vector<uint8_t> savedRow(size);
                        memcpy(savedRow.data(), result.contents, size);
                        memset(result.contents, 0xff, size);
                        const double oneMs = split(one);
                        if (memcmp(savedRow.data(), result.contents, size)) {
                            fprintf(stderr, "Single-query mismatch at pos=%u\n", pos);
                            return 1;
                        }
                        printf("pos=%u paired_ms=%.3f single_ms=%.3f\n", pos, splitMs, oneMs);
                    }
                    float maxDiff = 0;
                    for (uint32_t i = 0; i < t * 16 * dim; ++i) {
                        float delta = fabsf(((float *)baseline.contents)[i] - ((float *)result.contents)[i]);
                        if (!std::isfinite(delta)) return 1;
                        maxDiff = std::max(maxDiff, delta);
                    }
                    printf("T=%u pos=%u splits=%u serial_ms=%.3f split_ms=%.3f max_abs=%.8g\n",
                           t, pos, splits, serialMs, splitMs, maxDiff);
                    if (maxDiff > 1e-5f) return 1;
                    if (splitNax && t >= 3 && pos >= 4093) {
                        // Poison unread rows. The last range may have a short
                        // tail and the final query pair may contain one row.
                        auto *tail = (__fp16 *)v.contents + (pos + t) * 2 * dim;
                        size_t extra = std::min(64u, ctx - pos - t) * 2 * dim;
                        std::vector<__fp16> keep(tail, tail + extra);
                        std::fill_n(tail, extra, (__fp16)NAN);
                        // The serial kernel uses half dot products. For
                        // large logits those can differ substantially from
                        // FP32 NAX. Check all adversarial rows directly
                        // against double-precision causal attention.
                        std::vector<float> cpu;
                        const float *ref = (float *)baseline.contents;
                        if (adversarial) {
                            cpu.resize(t * 16 * dim);
                            for (uint32_t row = 0; row < t; ++row) {
                                for (uint32_t head = 0; head < 16; ++head) {
                                    const uint32_t base = (row * 16 + head) * dim;
                                    double acc[dim] = {}, m = -INFINITY, l = 0;
                                    for (uint32_t j = 0; j <= pos + row; ++j) {
                                        const size_t off = (2 * j + head / 8) * dim;
                                        const auto *key = (const __fp16 *)k.contents + off;
                                        const auto *val = (const __fp16 *)v.contents + off;
                                        double score = 0;
                                        for (uint32_t d = 0; d < dim; ++d)
                                            score += double(q0[base+d]) * double(key[d]);
                                        score /= 16;
                                        const double next = std::max(m, score);
                                        const double scale = exp(m - next), w = exp(score - next);
                                        l = l * scale + w;
                                        for (uint32_t d = 0; d < dim; ++d)
                                            acc[d] = scale * acc[d] + w * double(val[d]);
                                        m = next;
                                    }
                                    for (uint32_t d = 0; d < dim; ++d) {
                                        double g = ((const float *)gate.contents)[base+d];
                                        cpu[base+d] = float(acc[d] / l / (1 + exp(-g)));
                                    }
                                }
                            }
                            ref = cpu.data();
                        }
                        for (id<MTLComputePipelineState> mode in @[splitNax, split64]) {
                            memset(result.contents, 0xff, result.length);
                            memset(partial.contents, 0xff, partial.length);
                            memset(stats.contents, 0xff, stats.length);
                            double naxMs = split(mode);
                            const float *got = (float *)result.contents;
                            double errorSq = 0, normSq = 0;
                            float worst = 0;
                            for (uint32_t i = 0; i < t * 16 * dim; ++i) {
                                float delta = fabsf(ref[i] - got[i]);
                                if (!std::isfinite(delta)) return 1;
                                worst = std::max(worst, delta);
                                errorSq += double(delta) * delta;
                                normSq += double(ref[i]) * ref[i];
                            }
                            auto guards = [](id<MTLBuffer> b, size_t valid) {
                                const auto *ptr = (const uint8_t *)b.contents;
                                return std::all_of(ptr + valid * sizeof(float), ptr + b.length,
                                                   [](uint8_t x){return x == 0xff;});
                            };
                            if (!guards(result, t * 16 * dim) || !guards(partial, t * splits * 16 * dim)
                                || !guards(stats, t * splits * 16 * 2)) return 1;
                            const double rel = sqrt(errorSq / normSq);
                            printf("NAX decode T=%u pos=%u ms=%.4f max_abs=%.8g rel_l2=%.8g norm=%u\n",
                                   t, pos, naxMs, worst, rel, mode == split64 ? 64 : 32);
                            if (!std::isfinite(rel) || rel > 0.001 || worst > 0.00012f) return 1;
                            const size_t used = size_t(t) * 16 * dim * sizeof(float);
                            std::vector<uint8_t> copy(used);
                            memcpy(copy.data(), result.contents, used);
                            memset(result.contents, 0xff, result.length);
                            split(mode == split64 ? splitOnly : splitUnchanged);
                            if (memcmp(copy.data(), result.contents, used)) {
                                fprintf(stderr, "Decode stage selection mismatch at T=%u pos=%u\n", t, pos);
                                return 1;
                            }
                        }
                        if (pos == 17847 && getenv("Q4H_TEST_NORM64_TIMING")) {
                            // Same split count and same reduction. Both pipelines
                            // have already run on these exact inputs above.
                            for (int trial = 1; trial <= 6; ++trial) {
                                double ms[2];
                                for (int step = 0; step < 2; ++step) {
                                    const int mode = step ^ (trial & 1);
                                    ms[mode] = split(mode ? split64 : splitNax);
                                }
                                printf("timing T=%u trial=%d norm32_ms=%.4f norm64_ms=%.4f\n", t, trial, ms[0], ms[1]);
                            }
                        }
                        std::copy(keep.begin(), keep.end(), tail);
                    }
                    if (adversarial) {
                        std::copy_n(saved, dim, q0);
                        std::copy_n(saved + dim, dim, q0 + 16 * dim);
                        std::copy_n(saved + 2 * dim, dim, future);
                    }
                }
            }
        }
        // Check packed, padded NAX queries against an independent float
        // reference, including causal tails on both sides of a tile boundary.
        if (![device supportsFamily:(MTLGPUFamily)1010]) {
            printf("NAX prefill skipped on this GPU\n");
            return 0;
        }
        auto mma = pipeline(@"qsa_attend_prefill_kernel");
        auto makePrefill = [&](int width, bool deep = false, bool headOrder = false) {
            auto opts = [MTLCompileOptions new];
            opts.languageVersion = (MTLLanguageVersion)(4 << 16);
            if (width == 128) opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1, @"Q4_QSA_128": @1};
            else if (headOrder) opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1, @"Q4_QSA_DEEP": @1,
                                                           @"Q4_QSA_HEAD_ORDER": @1};
            else if (deep) opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1, @"Q4_QSA_DEEP": @1};
            else if (width == 64) opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1, @"Q4_QSA_WIDE": @1};
            else opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
            NSError *err = nil;
            auto nax = [device newLibraryWithSource:@(kQ4DenseMetalSource) options:opts error:&err];
            if (!nax) { NSLog(@"%@", err); exit(1); }
            auto pso = [device newComputePipelineStateWithFunction:
                        [nax newFunctionWithName:@"qsa_attend_prefill_kernel"] error:&err];
            if (!pso) { NSLog(@"%@", err); exit(1); }
            return pso;
        };
        auto prefill32 = makePrefill(32), prefill64 = makePrefill(64), prefill128 = makePrefill(128);
        auto prefillDeep = makePrefill(64, true);
        auto prefillByHead = makePrefill(64, true, true);
        const auto *keys = (const __fp16 *)k.contents;
        const auto *values = (const __fp16 *)v.contents;
        // Optional paired timing on the two long-prompt tiles. Reuse the
        // same inputs, warm up each PSO once and alternate submission order.
        if (getenv("Q4H_TEST_NORM64_TIMING")) {
            for (uint32_t t : {8960u, 8887u}) @autoreleasepool {
                const uint32_t pad = (t + 7) & ~7u, pos = t == 8960 ? 0 : 8960;
                const uint32_t args[] = {pos, t, pos+t};
                auto packed = buffer(pad * 16 * dim * sizeof(__fp16));
                auto gates = buffer(t * 16 * dim * sizeof(float));
                auto orig = buffer(gates.length), alt = buffer(gates.length);
                std::mt19937 gen(448);
                for (size_t i = 0; i < packed.length / sizeof(__fp16); ++i)
                    ((__fp16 *)packed.contents)[i] = (__fp16)sample(gen);
                for (size_t i = 0; i < gates.length / sizeof(float); ++i)
                    ((float *)gates.contents)[i] = sample(gen);
                for (int trial = 0; trial <= 6; ++trial) {
                    double ms[2];
                    for (int step = 0; step < 2; ++step) {
                        const int mode = step ^ (trial & 1);
                        auto cb = [queue commandBuffer];
                        auto enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:mode ? prefillNorm64 : prefillByHead];
                        int index = 0;
                        for (id<MTLBuffer> b in @[packed, k, v, gates, (mode ? alt : orig)])
                            [enc setBuffer:b offset:0 atIndex:index++];
                        [enc setBytes:args length:sizeof(args) atIndex:5];
                        [enc setThreadgroupMemoryLength:25088 atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(2, pad/8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.error) { NSLog(@"%@", cb.error); return 1; }
                        ms[mode] = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                    }
                    if (trial) printf("timing T=%u trial=%d norm32_ms=%.4f norm64_ms=%.4f\n", t, trial, ms[0], ms[1]);
                }
                double diff = 0, norm = 0;
                for (size_t i = 0; i < orig.length / sizeof(float); ++i) {
                    double value = ((float *)orig.contents)[i], d = ((float *)alt.contents)[i] - value;
                    diff += d*d;
                    norm += value*value;
                }
                const double rel = sqrt(diff / norm);
                printf("long T=%u norm64_rel_l2=%.8g\n", t, rel);
                if (!std::isfinite(rel) || rel > 0.001) return 1;
            }
        }
        for (uint32_t t : {16u, 17u, 23u, 32u, 65u}) {
            for (uint32_t pos : {0u, 96u, 513u, 17847u, ctx - t}) {
                @autoreleasepool {
                    uint32_t pad = (t + 7) & ~7u;
                    auto packed = buffer(pad * 16 * dim * sizeof(__fp16));
                    auto gates = buffer(t * 16 * dim * sizeof(float));
                    auto out = buffer(gates.length), control = buffer(gates.length), wider = buffer(gates.length);
                    auto deep = buffer(gates.length);
                    auto byHead = buffer(gates.length);
                    auto norm64 = buffer(gates.length);
                    auto singleStage = buffer(gates.length), controlStage = buffer(gates.length);
                    memset(norm64.contents, 0xff, norm64.length);
                    memset(byHead.contents, 0xff, byHead.length);
                    auto *queries = (__fp16 *)packed.contents;
                    auto *g = (float *)gates.contents;
                    for (uint32_t i = 0; i < pad * 16 * dim; ++i) queries[i] = (__fp16)sample(rng);
                    for (uint32_t i = 0; i < t * 16 * dim; ++i) g[i] = sample(rng);
                    // Force two unchanged 32-key blocks followed by a new
                    // maximum in just one row of the last query pair.
                    std::vector<__fp16> savedKeys;
                    if (pos == 96) {
                        auto *mutableKeys = (__fp16 *)k.contents;
                        savedKeys.assign(keys, keys + (pos + t) * 2 * dim);
                        std::fill_n(mutableKeys, savedKeys.size(), (__fp16)0);
                        std::fill_n(queries, pad * 16 * dim, (__fp16)0);
                        std::fill_n(queries + ((pad + t - 1) * 8 + 7) * dim, dim, (__fp16)1);
                        std::fill_n(mutableKeys + ((pos + t - 1) * 2 + 1) * dim, dim, (__fp16)1);
                    }
                    // A masked zero times an out-of-range NaN is still NaN.
                    // Catch vector loads past the live cache at a partial tile.
                    auto *tail = (__fp16 *)v.contents + (pos + t) * 2 * dim;
                    size_t padding = std::min(128u, ctx - pos - t) * 2 * dim;
                    std::fill_n(tail, padding, (__fp16)NAN);
                    const uint32_t args[] = {pos, t, pos + t};
                    auto unpacked = buffer(packed.length), fallback = buffer(gates.length);
                    for (uint32_t row = 0; row < t; ++row)
                        for (uint32_t group = 0; group < 2; ++group)
                            std::copy_n(queries + (group * pad + row) * 8 * dim, 8 * dim,
                                (__fp16 *)unpacked.contents + (2 * row + group) * 8 * dim);
                    auto cb = [queue commandBuffer];
                    auto encode = [&](id<MTLComputePipelineState> pso, uint32_t width, id<MTLBuffer> dst) {
                        auto enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso];
                        int binding = 0;
                        for (id<MTLBuffer> b in @[packed, k, v, gates, dst])
                            [enc setBuffer:b offset:0 atIndex:binding++];
                        [enc setBytes:args length:sizeof(args) atIndex:5];
                        [enc setThreadgroupMemoryLength:(width == 64 ? 25088 : 12544) atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(2, width == 128 ? (t + 1) / 2 : pad / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, width == 128 ? 4 : 8, 1)];
                        [enc endEncoding];
                    };
                    encode(prefill32, 32, control);
                    encode(prefill64, 64, out);
                    encode(prefill128, 128, wider);
                    encode(prefillDeep, 64, deep);
                    encode(prefillByHead, 64, byHead);
                    encode(prefillNorm64, 64, norm64);
                    encode(prefillOnly, 64, singleStage);
                    encode(prefillUnchanged, 64, controlStage);
                    auto enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mma];
                    int index = 0;
                    for (id<MTLBuffer> b in @[unpacked, k, v, gates, fallback])
                        [enc setBuffer:b offset:0 atIndex:index++];
                    [enc setBytes:args length:sizeof(args) atIndex:5];
                    [enc setThreadgroupMemoryLength:27648 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(2, (t + 1) / 2, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error) { NSLog(@"%@", cb.error); return 1; }

                    if (memcmp(out.contents, control.contents, out.length) != 0) {
                        fprintf(stderr, "32/64-key mismatch T=%u pos=%u\n", t, pos);
                        return 1;
                    }
                    if (memcmp(wider.contents, control.contents, wider.length) != 0) {
                        fprintf(stderr, "32/128-key mismatch T=%u pos=%u\n", t, pos);
                        return 1;
                    }
                    if (memcmp(byHead.contents, deep.contents, deep.length) != 0) {
                        fprintf(stderr, "K/V head order mismatch T=%u pos=%u\n", t, pos);
                        return 1;
                    }
                    if (memcmp(byHead.contents, controlStage.contents, byHead.length) ||
                        memcmp(norm64.contents, singleStage.contents, norm64.length)) {
                        fprintf(stderr, "Prefill stage selection mismatch T=%u pos=%u\n", t, pos);
                        return 1;
                    }
                    if (memcmp(deep.contents, control.contents, deep.length) != 0) {
                        fprintf(stderr, "64-key depth 256 mismatch T=%u pos=%u\n", t, pos);
                        return 1;
                    }
                    double normErr = 0, normRef = 0;
                    for (size_t i = 0; i < t * 16 * dim; ++i) {
                        const float ref = ((const float *)byHead.contents)[i];
                        const float delta = ref - ((const float *)norm64.contents)[i];
                        if (!std::isfinite(delta)) return 1;
                        normErr += double(delta) * delta;
                        normRef += double(ref) * ref;
                    }
                    const double rel = sqrt(normErr / normRef);
                    if (!std::isfinite(rel) || rel > 0.001) return 1;
                    float maxDiff = 0;
                    for (uint32_t row : {0u, t - 2, t - 1}) {
                        for (uint32_t h : {0u, 7u, 8u, 15u}) {
                            const auto *query = queries + (((h / 8) * pad + row) * 8 + h % 8) * dim;
                            float acc[dim] = {}, m = -INFINITY, l = 0;
                            for (uint32_t j = 0; j <= pos + row; ++j) {
                                uint32_t offset = (2 * j + h / 8) * dim;
                                float score = 0;
                                for (uint32_t d = 0; d < dim; ++d)
                                    score += float(query[d]) * float(keys[offset + d]);
                                score /= 16;
                                float next = std::max(m, score);
                                float rescale = expf(m - next), w = expf(score - next);
                                for (uint32_t d = 0; d < dim; ++d)
                                    acc[d] = rescale * acc[d] + w * float(values[offset + d]);
                                l = rescale * l + w;
                                m = next;
                            }
                            for (uint32_t d = 0; d < dim; ++d) {
                                uint32_t i = (row * 16 + h) * dim + d;
                                float ref = acc[d] / (l * (1.0f + expf(-g[i])));
                                float delta = fabsf(ref - ((const float *)out.contents)[i]);
                                if (!std::isfinite(delta)) return 1;
                                maxDiff = std::max(maxDiff, delta);
                                float normDelta = fabsf(ref - ((const float *)norm64.contents)[i]);
                                if (!std::isfinite(normDelta)) return 1;
                                maxDiff = std::max(maxDiff, normDelta);
                                float fallbackDelta = fabsf(ref - ((const float *)fallback.contents)[i]);
                                if (!std::isfinite(fallbackDelta)) return 1;
                                maxDiff = std::max(maxDiff, fallbackDelta);
                            }
                        }
                    }
                    if (!savedKeys.empty()) std::copy(savedKeys.begin(), savedKeys.end(), (__fp16 *)k.contents);
                    for (size_t i = 0; i < padding; ++i) tail[i] = (__fp16)sample(rng);
                    printf("prefill T=%u pos=%u max_abs=%.8g norm64_rel_l2=%.8g\n", t, pos, maxDiff, rel);
                    if (maxDiff > 5e-4f) return 1; // FP16 probabilities in NAX
                }
            }
        }
        puts("PASS NAX 32/64/128-key control outputs agree, NAX and MMA samples match CPU");
        puts("PASS norm64 stage masks, causal tails, guards and numerical checks");
    }
    return 0;
}
