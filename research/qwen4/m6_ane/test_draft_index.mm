// Exercise the real draft index, including rollbacks and the indexed attention reader.
#include "qwen4_m6_hybrid_engine.mm"
#include <cassert>
#include <memory>
#include <numeric>
#include <random>

int main() {
    @autoreleasepool {
        auto engine = std::make_unique<q4h_engine>();
        auto state = std::make_unique<q4_m4_state>();
        auto *eng = engine.get();
        auto *s = state.get();
        auto dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:(MTLGPUFamily)1010]) return 77;
        eng->dev = dev;
        eng->queue = [dev newCommandQueue];
        auto opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:@(kQ4DenseMetalSource) options:opts error:&err];
        if (!lib) NSLog(@"%@", err);
        assert(lib);
        s->mma_lib = lib;
        s->has_nax = true;
        auto pso = [&](NSString *name) {
            NSError *error = nil;
            auto result = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
            if (!result) NSLog(@"%@", error);
            assert(result);
            return result;
        };
        auto alloc = [&](size_t size) {
            auto b = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        auto execute = [&](auto encode) {
            auto cb = [eng->queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) NSLog(@"%@", cb.error);
            assert(cb.status == MTLCommandBufferStatusCompleted);
            return (cb.GPUEndTime - cb.GPUStartTime) * 1000;
        };
        constexpr uint32_t cap = 65536;
        s->max_ctx = cap;
        auto &idx = s->draft_index;
        idx.select = pso(@"qsa_index_select");
        idx.score = pso(@"qsa_index_scores");
        idx.normalize = pso(@"qsa_index_query");
        idx.pool = pso(@"qsa_index_pool");
        idx.attend = pso(@"qsa_gate_split_indexed");
        idx.blocks = alloc(514 * 4);
        idx.scores = alloc(cap / 4 * 4);
        auto *scores = (uint32_t *)idx.scores.contents;
        auto *blocks = (uint32_t *)idx.blocks.contents;
        std::mt19937 rng(42);
        auto compare = [&](uint32_t n) {
            std::vector<uint32_t> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return scores[a] > scores[b]; });
            std::sort(order.begin(), order.begin() + 512);
            assert(std::equal(order.begin(), order.begin() + 512, blocks));
            assert(blocks[512] == n && blocks[513] == 0xfeedface);
        };
        for (uint32_t n : {512u, 513u, 1536u, 4461u, 8192u, 16384u}) {
            for (int mode = 0; mode < 4; ++mode) {
                for (uint32_t i = 0; i < n; ++i)
                    scores[i] = mode == 0 ? 0 : mode == 1 ? rng() % 13 : mode == 2 ? i : rng();
                blocks[513] = 0xfeedface;
                execute([&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:idx.select];
                    [enc setBuffer:idx.scores offset:0 atIndex:0];
                    [enc setBuffer:idx.blocks offset:0 atIndex:1];
                    [enc setBytes:&n length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                });
                compare(n);
            }
        }
        puts("PASS four-pass radix top 512 with ties, full context and output guard");
        // Identity projections make the expected pooled keys independent of Metal.
        idx.raw = alloc(cap * 128 * 4);
        idx.pooled = alloc(cap / 4 * 128 * 2);
        idx.query_f32 = alloc(512 * 4);
        idx.query_f16 = alloc(512 * 2);
        s->pso_mv_t1[Q4_TYPE_BF16] = pso(@"dense_mv_bf16_t1");
        s->pso_mm_nax[Q4_TYPE_BF16] = pso(@"q4_mm_nax_bf16");
        s->pso_mm64x32[Q4_TYPE_BF16] = pso(@"q4_mm64x32_bf16");
        s->pso_gate_split_part = pso(@"qsa_gate_split_part");
        s->pso_qsa_attend = pso(@"qsa_attend_gate_kernel");
        s->pso_gate_split_one = pso(@"qsa_gate_split_one");
        s->pso_gate_split_reduce = pso(@"qsa_gate_split_reduce");
        auto weight = alloc(512 * Q4_D * 2);
        auto norm = alloc(128 * 4);
        memset(weight.contents, 0, weight.length);
        for (int i = 0; i < 512; ++i) ((uint16_t *)weight.contents)[i * Q4_D + i] = 0x3f80;
        float *scale = (float *)norm.contents;
        for (int i = 0; i < 128; ++i) scale[i] = .5f + i / 128.f;
        s->dense_bufs = {weight, norm};
        idx.kn = idx.qn = {0, Q4_TYPE_F32, 128, 1, 1, true};
        idx.key = {0, Q4_TYPE_BF16, Q4_D, 128, 0, true};
        idx.query = {0, Q4_TYPE_BF16, Q4_D, 512, 0, true};
        eng->buf_cur_f32 = alloc(Q4_D * 128 * 4);
        float *input = (float *)eng->buf_cur_f32.contents;
        for (int i = 0; i < 128 * Q4_D; ++i) input[i] = (int(rng() % 65) - 32) / 32.f;
        assert(!m4_append_draft_index(eng, s, nil, {1, 1, cap}));
        assert(!m4_append_draft_index(eng, s, nil, {0, cap + 1, cap}));
        assert(!m4_append_draft_index(eng, s, nil, {0, 0, cap}));
        auto *raw = (float *)idx.raw.contents;
        constexpr uint32_t pos = 17844;
        std::vector<uint16_t> expectedRaw((pos + 8) * 128);
        execute([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t off = 0; off < pos; ) {
                uint32_t n = std::min(128u, pos - off);
                if (!off) n = 125;
                assert(m4_append_draft_index(eng, s, enc, {off, n, cap}));
                for (uint32_t j = 0; j < n; ++j) for (int d = 0; d < 128; ++d)
                    expectedRaw[(off + j) * 128 + d] = f32_to_fp16(input[j * Q4_D + d]);
                off += n;
            }
        });
        for (uint32_t j = 0; j < pos * 128; ++j) assert(raw[j] == fp16_to_f32(expectedRaw[j]));
        eng->qsa_buf_splitk_o = alloc(64 * 16 * 256 * 4);
        eng->qsa_buf_splitk_ml = alloc(64 * 16 * 2 * 4);
        s->buf_q_fp16 = alloc(4096 * 2);
        s->buf_q_gate = alloc(4096 * 4);
        s->buf_gdn_out = alloc(4096 * 4);
        std::fill_n((float *)s->buf_q_gate.contents, 4096, .75f);
        s->qsa_k[0] = alloc((pos + 8) * 1024);
        s->qsa_v[0] = alloc((pos + 8) * 1024);
        s->qsa_k[1] = alloc(2052 * 1024);
        s->qsa_v[1] = alloc(2052 * 1024);
        for (auto b : {s->qsa_k[0], s->qsa_v[0], s->buf_q_fp16})
            for (size_t j = 0; j < b.length / 2; ++j) ((__fp16 *)b.contents)[j] = (int(rng() % 65) - 32) / 32.f;
        eng->qsa_k_norm[0].assign(scale, scale + 128);
        eng->qsa_ik_raw[0] = alloc(expectedRaw.size() * 2);
        eng->qsa_ik_pool[0] = alloc(idx.pooled.length);
        double sparse = 0, dense = 0;
        for (uint32_t j : {0u, 1u, 2u, 3u, 1u, 2u, 3u, 4u}) {
            uint32_t p = pos + j;
            for (int i = 0; i < 128; ++i) {
                input[i] = (int(rng() % 65) - 32) / 32.f;
                expectedRaw[p * 128 + i] = f32_to_fp16(input[i]);
            }
            sparse += execute([&](id<MTLComputeCommandEncoder> enc) {
                m4_draft_attention(eng, s, enc, 0, {p, 1, cap});
            });
            assert(idx.filled == p + 1);
            compare(idx.filled / 4);
            const auto *query = (const __fp16 *)idx.query_f16.contents;
            const auto *keys = (const __fp16 *)idx.pooled.contents;
            for (int h = 0; h < 4; ++h) {
                const auto *x = input + h * 128;
                const double inv = 1. / sqrt(std::inner_product(x, x + 128, x, 0.) / 128. + Q4_EPS);
                for (int d = 0; d < 128; ++d) {
                    double z = x[d] * scale[d] * inv;
                    if (d < 64) {
                        double phi = p / pow(1e7, (d % 32) / 32.);
                        int other = d ^ 32;
                        z = z * cos(phi) + (d < 32 ? -1. : 1.) * x[other] * scale[other] * inv * sin(phi);
                    }
                    assert(fabs(query[h * 128 + d] - z) < .012);
                }
            }
            for (uint32_t b = 0; b < idx.filled / 4; ++b) {
                float cpu = 0, gpu;
                for (int h = 0; h < 4; ++h) {
                    float dot = 0;
                    for (int d = 0; d < 128; ++d)
                        dot += float(query[h * 128 + d]) * float(keys[b * 128 + d]);
                    cpu += std::max(0.f, dot);
                }
                memcpy(&gpu, scores + b, sizeof(gpu));
                assert(fabsf(cpu - gpu) < .0005f);
            }
            std::vector<float> output(4096);
            memcpy(output.data(), s->buf_gdn_out.contents, output.size() * 4);
            if ((p + 1) % 4 == 0) {
                memcpy(eng->qsa_ik_raw[0].contents, expectedRaw.data(), expectedRaw.size() * 2);
                for (int block : {0, 31, 32, int(p / 4)}) {
                    qsa_compute_pooled_block(eng, 0, block);
                    for (int d = 0; d < 128; ++d) {
                        int k = block * 128 + d;
                        float cpu = fp16_to_f32(((uint16_t *)eng->qsa_ik_pool[0].contents)[k]);
                        assert(fabsf(cpu - float(((__fp16 *)idx.pooled.contents)[k])) < .01f);
                    }
                }
            }
            // Compare with the dense one-query kernel on a physically gathered cache.
            uint32_t len = 2048 + (p + 1) % 4;
            for (auto pair : {s->qsa_k, s->qsa_v}) for (uint32_t t = 0; t < len; ++t) {
                uint32_t src = blocks[t / 4] * 4 + t % 4;
                assert(src <= p);
                memcpy((char *)pair[1].contents + t * 1024, (char *)pair[0].contents + src * 1024, 1024);
            }
            execute([&](id<MTLComputeCommandEncoder> enc) { m4_encode_qsa_decode(eng, s, enc, 1, {len - 1, 1, cap}); });
            assert(!memcmp(output.data(), s->buf_gdn_out.contents, 4096 * 4));
            dense += execute([&](id<MTLComputeCommandEncoder> enc) { m4_encode_qsa_decode(eng, s, enc, 0, {p, 1, cap}); });
        }
        assert(idx.calls == 8);
        for (uint32_t p : {6143u, 0u, 1u, 6144u}) {
            std::vector<float> output(4096);
            execute([&](id<MTLComputeCommandEncoder> enc) { m4_draft_attention(eng, s, enc, 0, {p, 1, cap}); });
            memcpy(output.data(), s->buf_gdn_out.contents, output.size() * 4);
            execute([&](id<MTLComputeCommandEncoder> enc) { m4_encode_qsa_decode(eng, s, enc, 0, {p, 1, cap}); });
            assert(!memcmp(output.data(), s->buf_gdn_out.contents, 4096 * 4));
            assert(idx.calls == 8);
        }
        assert(idx.filled == 2);
        puts("PASS normalized queries, all block scores, short context and missing-prefix fallback");
        printf("PASS index projection, pooling, rollback, trailing keys and attention. GPU ms x8 sparse %.3f dense %.3f\n", sparse, dense);
    }
}
