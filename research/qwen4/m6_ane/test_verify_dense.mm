// Compare SIMD MMA with both NAX verification tiles on a Metal 4 Mac.
// Compile with the same flags as test_qsa_split.mm. No model files required.
#include "qwen4_m6_hybrid_engine.mm"
#include <cassert>
#include <memory>
#include <random>

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        if (![dev supportsFamily:(MTLGPUFamily)1010]) {
            puts("SKIP verification tile requires NAX");
            return 0;
        }
        auto queue = [dev newCommandQueue];
        auto alloc = [&](size_t n) {
            auto b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        auto state = std::make_unique<q4_m4_state>();
        auto *s = state.get();
        auto options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)(4 << 16);
        options.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:@(kQ4DenseMetalSource) options:options error:&err];
        if (!lib) { NSLog(@"%@", err); return 1; }
        s->mma_lib = lib;
        std::mt19937 rng(6001);
        for (auto qt : {Q4_TYPE_Q5_K, Q4_TYPE_BF16, Q4_TYPE_Q4_K, Q4_TYPE_Q8_0,
                        Q4_TYPE_Q6_K, Q4_TYPE_IQ4_XS, Q4_TYPE_F16}) {
            @autoreleasepool {
                const char *tag = m4_qt_tag(qt);
                auto fn = [lib newFunctionWithName:[NSString stringWithFormat:@"q4_verify_nax_%s", tag]];
                auto pso = [dev newComputePipelineStateWithFunction:fn error:&err];
                if (!pso) { NSLog(@"%@",err); return 1; }
                assert(pso.maxTotalThreadsPerThreadgroup >= 128);
                s->pso_verify_nax[qt] = pso;
                auto fn16 = [lib newFunctionWithName:[NSString stringWithFormat:@"q4_verify_nax16_%s", tag]];
                auto pso16 = [dev newComputePipelineStateWithFunction:fn16 error:&err];
                assert(pso16.maxTotalThreadsPerThreadgroup >= 128);
                const uint32_t K = 2048, N = qt == Q4_TYPE_Q5_K ? 65536 : qt == Q4_TYPE_BF16 ? 512 : 4096;
                const int reps = N > 6000 ? 3 : 18;
                const size_t bytes = q4_row_size(qt, K);
                auto w = alloc(N * bytes);
                auto ptr = (uint8_t *)w.contents;
                // Random packed codes, with finite scales for each quantization format.
                for (size_t i = 0; i < w.length; ++i) ptr[i] = rng() & 255;
                const int block = (qt == Q4_TYPE_BF16 || qt == Q4_TYPE_F16) ? 1 : qt == Q4_TYPE_Q8_0 ? 32 : 256;
                const int stride = bytes / (K / block);
                for (size_t i = 0; i < w.length; i += stride) {
                    auto at = ptr + i;
                    if (qt == Q4_TYPE_BF16) *(uint16_t *)at = 0x3c00 | (rng() & 0x807f);
                    else if (qt == Q4_TYPE_F16) *(uint16_t *)at = 0x2400 | (rng() & 0x83ff);
                    else if (qt == Q4_TYPE_Q6_K) *(__fp16 *)(at + stride - 2) = (__fp16).00013f;
                    else {
                        *(__fp16 *)at = (__fp16).00031f;
                        if (qt == Q4_TYPE_Q4_K || qt == Q4_TYPE_Q5_K) *(__fp16 *)(at + 2) = (__fp16).001f;
                    }
                }
                auto x = alloc(K * 12 * sizeof(float)), a = alloc(N * 13 * sizeof(float)), b = alloc(a.length);
                auto c = alloc(a.length);
                for (int i = 0; i < K * 12; ++i)
                    ((float *)x.contents)[i] = (int(rng() % 2048) - 1024) / 1024.f;
                for (int t : {6, 8, 9, 10, 11, 12}) {
                    auto run = [&](int mode, uint32_t k, uint32_t n, int count) {
                        const auto before = s->verify_nax_calls;
                        const auto before16 = s->verify_cols16_calls;
                        s->verify_nax_rows = mode ? t : 0;
                        s->pso_verify_nax16[qt] = mode == 2 ? pso16 : nil;
                        auto cb = [queue commandBuffer];
                        auto enc = [cb computeCommandEncoder];
                        for (int i = 0; i < count; ++i)
                            m4_encode_raw_mm(enc, s, dev, qt, w, 0, k, n, x, 0, mode == 2 ? c : mode ? b : a, 0, t);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.error) { NSLog(@"%@", cb.error); exit(2); }
                        assert(s->verify_nax_calls - before == (mode && t > 8 ? count : 0));
                        assert(s->verify_cols16_calls - before16 == (mode == 2 && t > 8 && k % 128 == 0 ? count : 0));
                        return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / count;
                    };
                    memset(a.contents, 0xff, a.length);
                    memset(b.contents, 0xff, b.length);
                    memset(c.contents, 0xff, c.length);
                    double v[3][6];
                    for (int i = 0; i < 7; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            int mode = (j + i) % 3;
                            double time = run(mode, K, N, reps);
                            if (i) v[mode][i-1] = time;
                        }
                        assert(!memcmp(b.contents, c.contents, N * t * sizeof(float)));
                    }
                    for (auto &values : v) std::sort(values, values + 6);
                    auto median = [&](int m) { return (v[m][2] + v[m][3]) / 2; };
                    double err2 = 0, norm = 0;
                    for (int i = 0; i < N * t; ++i) {
                        float ref = ((float *)a.contents)[i], got = ((float *)b.contents)[i];
                        assert(std::isfinite(ref) && std::isfinite(got));
                        err2 += (ref-got) * (ref-got);
                        norm += ref * ref;
                    }
                    for (int i = N * t; i < N * (t+1); ++i) {
                        assert(std::isnan(((float *)b.contents)[i]));
                        assert(std::isnan(((float *)c.contents)[i]));
                    }
                    printf("%s T=%d MMA=%.2f cols64=%.2f cols16=%.2f us relerr=%g\n",
                           tag, t, median(0), median(1), median(2), sqrt(err2/norm));
                    assert(norm > 0 && (t <= 8 ? err2 == 0 : sqrt(err2/norm) < .001));
                    if (t == 12) {
                        // Partial column tile with a guard, then K divisible
                        // by 32 but not 128 for formats supporting that size.
                        for (int k : {2048, 96}) {
                            if (k % block) continue;
                            constexpr int n = 67;
                            memset(b.contents, 0xff, b.length);
                            memset(c.contents, 0xfe, c.length);
                            run(1, k, n, 1);
                            run(2, k, n, 1);
                            assert(!memcmp(b.contents, c.contents, n * t * sizeof(float)));
                            for (int i = n*t; i < n*t+64; ++i)
                                assert(((uint32_t *)c.contents)[i] == 0xfefefefeu);
                        }
                    }
                }
            }
        }
        puts("PASS verification tiles match bitwise, guarded tails, K fallback and MMA relative L2 below 0.001");
    }
}
