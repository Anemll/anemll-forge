// Compare batched and direct bindings with the production Metal dispatchers.
#include "qwen4_m6_hybrid_engine.mm"
#include <cassert>
#include <array>
#include <memory>
#include <random>

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        if (![dev supportsFamily:(MTLGPUFamily)1010] ||
            dev.argumentBuffersSupport != MTLArgumentBuffersTier2) {
            puts("SKIP needs Metal 4 NAX and Tier 2 argument buffers");
            return 0;
        }
        auto queue = [dev newCommandQueue];
        auto options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)(4 << 16);
        options.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:@(kQ4DenseMetalSource) options:options error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        auto pipeline = [&](NSString *name) {
            NSError *err = nil;
            auto fn = [lib newFunctionWithName:name];
            assert(fn);
            auto pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) NSLog(@"%@", err);
            assert(pso);
            return pso;
        };
        auto pack = pipeline(@"q4_pack_ane_blocks");
        auto merge = pipeline(@"q4_combine_ane_blocks");
        auto scalarPack = pipeline(@"f32_row_to_fp16_col_kernel");
        auto scalarMerge = pipeline(@"mhc_combine_single_ane_f16_kernel");
        auto alloc = [&](size_t bytes) {
            auto b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        // Alternate paths with distinct outputs so a stale pending flag,
        // transposed row index or a read from the other backend is visible.
        @autoreleasepool {
            auto eng = std::make_unique<q4h_engine>();
            auto s = std::make_unique<q4_m4_state>();
            eng->dev = dev;
            constexpr int T = 6, stride = 16;
            eng->buf_res_hc = alloc(T * Q4_HC_DIM * sizeof(float));
            eng->buf_inject = alloc(T * Q4_HC * sizeof(float));
            eng->buf_moe_out = alloc(T * Q4_D * sizeof(float));
            s->buf_sh_out = alloc(T * Q4_D * sizeof(float));
            auto surface = alloc(stride * Q4_D * sizeof(_Float16));
            eng->surf_buf_cache[surface.contents] = surface;
            s->ane_sh_out_ptr = surface.contents;
            s->ane_sh_out_stride = stride;
            s->pso_comb_moe_sh = pipeline(@"mhc_combine_moe_sh_f32_kernel");
            s->pso_comb_moe_sh_ane_f16 = pipeline(@"mhc_combine_moe_sh_ane_f16_kernel");
            memset(eng->buf_inject.contents, 0, eng->buf_inject.length);
            std::fill_n((float *)eng->buf_moe_out.contents, T * Q4_D, 1.f);
            for (int row = 0; row < T; ++row) for (int d = 0; d < Q4_D; ++d) {
                ((float *)s->buf_sh_out.contents)[row * Q4_D + d] = 10 + row;
                ((_Float16 *)surface.contents)[d * stride + row] = 20 + row;
            }
            auto &plan = s->shared_schedule;
            plan.threshold = 3;
            for (int misses : {0,3,2,8,0}) {
                const int rows = misses ? T : 1;
                auto *out = (float *)eng->buf_res_hc.contents;
                std::fill_n(out, T * Q4_HC_DIM, 0.f);
                assert(!s->ane_shexp_pending);
                if (plan.choose(misses)) s->ane_shexp_pending = true;
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                m4_encode_comb_moe_sh_auto(eng.get(), s.get(), enc, rows);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(!cb.error && !s->ane_shexp_pending);
                for (int i = 0; i < T * Q4_HC_DIM; ++i) {
                    const int row = i / Q4_HC_DIM;
                    assert(out[i] == (row < rows ? (misses >= 3 ? 21 : 11) + row : 0));
                }
            }
            assert(plan.ane == 2 && plan.gpu == 3 && plan.ane_misses == 11 && plan.gpu_misses == 2);
            puts("PASS shared schedule, miss boundary, alternating ANE and GPU outputs and untouched rows");
        }
        std::mt19937 rng(91);
        std::uniform_real_distribution<float> sample(-2.0f, 2.0f);
        for (const auto dims : {std::array<int,3>{1,128,128}, {3,64,96},
                                            {22,128,160}, {23,128,128}, {24,128,128}, {70,128,128}}) {
            @autoreleasepool {
                const int count = dims[0], block = dims[1], stride = dims[2];
                auto ep = std::make_unique<q4h_engine>();
                auto sp = std::make_unique<q4_m4_state>();
                auto *eng = ep.get();
                auto *s = sp.get();
                constexpr int off = 7;
                const int cap = off + block * count + 3;
                eng->dev = dev;
                eng->m4_state = s;
                eng->scratch_cap_T = cap;
                eng->buf_cur_f32 = alloc(size_t(cap) * Q4_D * sizeof(float));
                eng->buf_inject = alloc(size_t(cap) * Q4_HC * sizeof(float));
                auto direct = alloc(size_t(cap) * Q4_HC_DIM * sizeof(float));
                auto batch = alloc(direct.length);
                for (auto b : {eng->buf_cur_f32, eng->buf_inject, direct}) {
                    float *p = (float *)b.contents;
                    for (size_t i = 0; i < b.length / sizeof(float); ++i) p[i] = sample(rng);
                }
                memcpy(batch.contents, direct.contents, direct.length);
                s->pso_f32_to_ane_f16 = scalarPack;
                s->pso_comb_single_ane_f16 = scalarMerge;
                std::vector<void *> ptrs(count);
                std::vector<id<MTLBuffer>> buffers(count);
                const size_t bytes = size_t(stride) * Q4_D * sizeof(__fp16);
                for (int i = 0; i < count; ++i) {
                    buffers[i] = alloc(bytes + 128);
                    ptrs[i] = buffers[i].contents;
                    q4h_register_metal_buf(eng, ptrs[i], (__bridge void *)buffers[i]);
                }
                auto run = [&](bool grouped) {
                    s->pso_pack_ane_blocks = grouped ? pack : nil;
                    s->pso_combine_ane_blocks = grouped ? merge : nil;
                    eng->buf_res_hc = grouped ? batch : direct;
                    for (auto b : buffers) memset(b.contents, 0xff, b.length);
                    double elapsed = 0;
                    for (bool combine : {false, true}) {
                        auto cb = [queue commandBuffer];
                        auto enc = [cb computeCommandEncoder];
                        if (!combine)
                            m4_encode_pack_p64_uniform(eng, s, enc, count, stride, block, ptrs.data(), off);
                        else
                            m4_encode_comb_p64_uniform(eng, s, enc, count, stride, block, ptrs.data(), off);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        assert(!cb.error);
                        elapsed += (cb.GPUEndTime - cb.GPUStartTime) * 1000;
                    }
                    const float *src = (const float *)eng->buf_cur_f32.contents;
                    for (int b = 0; b < count; ++b) {
                        auto *buf = (const __fp16 *)ptrs[b];
                        for (int d = 0; d < Q4_D; ++d) {
                            for (int r = 0; r < block; ++r)
                                assert(buf[d*stride+r] == (__fp16)src[(off+b*block+r)*Q4_D+d]);
                            for (int r = block; r < stride; ++r)
                                assert(std::isnan(float(buf[d*stride+r])));
                        }
                        for (int i = 0; i < 128; ++i)
                            assert(((const uint8_t *)buf)[bytes+i] == 0xff);
                    }
                    return elapsed;
                };
                const double original = run(false), grouped = run(true);
                assert(s->pf_surface_batches == (count == 1 ? 0 : 2));
                assert(s->pf_surface_blocks == s->pf_surface_batches * count);
                assert(!memcmp(direct.contents, batch.contents, direct.length));
                assert(!m4_batch_gdn_surfaces(eng, s, nil, count, stride, block, ptrs.data(), off+4, false));
                assert(!m4_batch_gdn_surfaces(eng, s, nil, count, stride+1, block, ptrs.data(), off, true));
                ptrs[0] = nullptr;
                assert(!m4_batch_gdn_surfaces(eng, s, nil, count, stride, block, ptrs.data(), off, false));
                printf("blocks=%d width=%d stride=%d direct_ms=%.3f batched_ms=%.3f\n",
                       count, block, stride, original, grouped);
            }
        }
        puts("PASS GDN pack and residual combine, exact buffers, stride, offsets, guards and fallback");
    }
}
