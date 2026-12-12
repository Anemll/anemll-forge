// Compare partial K/V projections against the full NAX dispatch on a Metal Mac.
#include "qwen4_m6_hybrid_engine.mm"
#include <cassert>
#include <memory>
#include <random>

// Exercise the same registered Metal buffers used by CoreAI. A loopback
// stands in for the expert so every padded and live element is predictable.
static void test_shared_buffers(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    auto engine = std::make_unique<q4h_engine>();
    auto state = std::make_unique<q4_m4_state>();
    auto *eng = engine.get();
    auto *s = state.get();
    eng->dev = dev;
    eng->m4_state = s;
    auto pipeline = [&](NSString *name) {
        NSError *err = nil;
        auto pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
        if (!pso) NSLog(@"%@", err);
        assert(pso);
        return pso;
    };
    s->pso_f32_to_ane_f16 = pipeline(@"f32_row_to_fp16_col_kernel");
    s->pso_fp16_to_f32 = pipeline(@"fp16_col_to_f32_row_kernel");
    auto alloc = [&](size_t bytes) {
        auto b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        assert(b);
        return b;
    };
    constexpr int cap = 4160, off = 32;
    constexpr size_t bytes = cap * size_t(Q4_D) * sizeof(float);
    eng->buf_cur_f32 = alloc(bytes);
    s->buf_sh_out = alloc(bytes);
    float *x = (float *)eng->buf_cur_f32.contents;
    for (size_t i = 0; i < cap * Q4_D; ++i) x[i] = float(int(i % 317) - 150) / 100.f;
    auto start = [](void *, int, int) {};
    auto finish = [](void *) { return true; };
    for (int block : {512, 3072}) {
        const int count = 3072 / block;
        const int stride = block + 32;
        void *ptrs[q4_m4_state::PF_SH_COUNT];
        for (int i = 0; i < count; ++i) {
            auto b = alloc(Q4_D * stride * sizeof(__fp16));
            ptrs[i] = b.contents;
            q4h_register_metal_buf(eng, ptrs[i], (__bridge void *)b);
        }
        auto bind = [&](int rows, int n, int inputStride) {
            return q4h_m4_hybrid_set_pf_sh(eng, s, start, finish, rows, n, ptrs, ptrs,
                                            inputStride, stride, true);
        };
        assert(!bind(0, count, stride));
        assert(!bind(block, s->PF_SH_COUNT + 1, stride));
        assert(!bind(block, count, block - 1));
        if (block == 3072) assert(!bind(block, 2, stride));
        assert(bind(block, count, stride));
        assert(s->pf_sh_qsa);
        assert(!m4_pack_pf_sh(eng, s, nil, off, block == 3072 ? 2047 : 511));
        assert(!m4_pack_pf_sh(eng, s, nil, off, 3073));
        for (int rows : {512, 513, 2048, 2944, 2999, 3072}) {
            if (block == 3072 && rows < 2048) continue;
            @autoreleasepool {
                memset(s->buf_sh_out.contents, 0xff, bytes);
                for (int i = 0; i < count; ++i) memset(ptrs[i], 0xff, stride * Q4_D * 2);
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                int blocks = m4_pack_pf_sh(eng, s, enc, off, rows);
                assert(blocks == (rows + block - 1) / block);
                m4_unpack_pf_sh(s, enc, blocks, off, rows);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(!cb.error);
                const auto *y = (const float *)s->buf_sh_out.contents;
                for (int t = 0; t < cap; ++t) for (int d = 0; d < Q4_D; ++d) {
                    int i = t * Q4_D + d;
                    if (t < off || t >= off + rows) assert(std::isnan(y[i]));
                    else assert(y[i] == float((__fp16)x[i]));
                }
                auto last = (const __fp16 *)ptrs[blocks - 1];
                for (int d = 0; d < Q4_D; ++d) {
                    for (int t = rows - (blocks - 1) * block; t < block; ++t)
                        assert(last[d * stride + t] == 0);
                    for (int t = block; t < stride; ++t) assert(std::isnan(float(last[d * stride + t])));
                }
            }
        }
    }
    eng->has_nax = true;
    s->pf_duo_two_pass = true;
    const size_t sharedBytes = m4_compute_scratch_arena_bytes(eng, 8960);
    s->pf_sh_count = 0;
    const size_t normalBytes = m4_compute_scratch_arena_bytes(eng, 8960);
    assert(normalBytes - sharedBytes == 8960ULL * (4 * 512 + Q4_N_EXP) * sizeof(float));
    s->pf_sh_count = 1;
    assert(!m4_pack_pf_sh(eng, s, nil, off, 3073));
    m4_set_scratch_cap(eng, s, 8960);
    assert(s->pf_shared_scratch && s->buf_sh_g && s->buf_sh_u && s->buf_sh_act);
    assert(s->buf_k_in == s->buf_attn_out && s->buf_k_in != s->buf_v_in);
    assert(s->buf_sh_g == s->buf_qkvz && s->buf_sh_u == s->buf_v_in);
    assert(s->buf_sh_act == s->buf_conv_out && eng->buf_router_logits == s->buf_conv_out);
    // A failed launch can disable offload before the scratch arena shrinks.
    s->pf_sh_count = 0;
    m4_set_scratch_cap(eng, s, M4_MAX_T);
    assert(!s->pf_shared_scratch && s->buf_sh_g != s->buf_qkvz && s->buf_sh_u != s->buf_v_in);
    assert(s->buf_k_in && s->buf_k_in != s->buf_attn_out);
    assert(s->buf_sh_act != s->buf_conv_out && eng->buf_router_logits != s->buf_conv_out);
    puts("PASS independent prefill scratch reuse, accounting and decode restoration");
    puts("PASS p512 and p3072 shared-expert packing, tail padding, strided outputs, offsets and fallback");
}

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        assert(dev);
        if (![dev supportsFamily:(MTLGPUFamily)1010]) {
            puts("SKIP K/V tail requires NAX");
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
        s->has_nax = true;
        auto options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)(4 << 16);
        options.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:@(kQ4DenseMetalSource) options:options error:&err];
        if (!lib) { NSLog(@"%@", err); return 1; }
        test_shared_buffers(dev, queue, lib);
        auto fn = [lib newFunctionWithName:@"q4_mm_nax_bf16"];
        s->pso_mm_nax[Q4_TYPE_BF16] = [dev newComputePipelineStateWithFunction:fn error:&err];
        assert(s->pso_mm_nax[Q4_TYPE_BF16]);
        constexpr size_t prefix = 1024, cap = prefix + 17 * 128, width = 512;
        constexpr size_t stride = width * sizeof(float);
        auto x = alloc(cap * Q4_D * sizeof(float));
        auto staged = alloc(x.length);
        s->buf_k_in = alloc(cap * stride);
        s->buf_v_in = alloc(cap * stride);
        auto refK = alloc(cap * stride), refV = alloc(cap * stride);
        m4_size_kv_tail(dev, s, 0);
        auto &L = s->layers[3];
        L.is_qsa = true;
        std::mt19937 random(51);
        std::uniform_real_distribution<float> sample(-1, 1);
        for (int i = 0; i < cap * Q4_D; ++i) ((float *)x.contents)[i] = sample(random);
        for (auto r : {&L.attn_k, &L.attn_v}) {
            *r = {256, Q4_TYPE_BF16, Q4_D, width, (uint16_t)s->dense_bufs.size(), true};
            auto w = alloc(r->off + Q4_D * width * sizeof(uint16_t));
            auto data = (uint16_t *)((uint8_t *)w.contents + r->off);
            for (int i = 0; i < Q4_D * width; ++i) {
                float f = sample(random) * 0.05f;
                uint32_t bits;
                memcpy(&bits, &f, 4);
                data[i] = bits >> 16;
            }
            s->dense_bufs.push_back(w);
        }
        assert(!m4_kv_tail_rows(s, L, 1024) && !m4_kv_tail_rows(s, L, 999));
        L.attn_k.type = Q4_TYPE_Q8_0;
        assert(!m4_kv_tail_rows(s, L, 1079));
        L.attn_k.type = Q4_TYPE_BF16;
        assert(m4_kv_tail_rows(s, L, 8887) == 55);
        for (int tail : {1, 6, 32, 55, 64, 127, 1079, 2103, 2175}) {
            @autoreleasepool {
                m4_size_kv_tail(dev, s, tail / 128);
                int T = prefix + tail;
                assert(m4_kv_tail_rows(s, L, T) == tail);
                for (id<MTLBuffer> b in @[s->buf_k_in, s->buf_v_in]) memset(b.contents, 0xff, b.length);
                // The GPU produces the input for both projections. The CPU can
                // prepare K before the producer completes, but cannot read x yet.
                memset(staged.contents, 0xff, staged.length);
                auto producer = [queue commandBuffer];
                auto blit = [producer blitCommandEncoder];
                [blit copyFromBuffer:x sourceOffset:0 toBuffer:staged destinationOffset:0 size:x.length];
                [blit endEncoding];
                [producer commit];
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                m4_encode_dense_mm(enc, s, dev, L.attn_k, x, 0, refK, 0, T);
                m4_encode_dense_mm(enc, s, dev, L.attn_v, x, 0, refV, 0, T);
                m4_encode_dense_mm(enc, s, dev, L.attn_k, staged, 0, s->buf_k_in, 0, prefix);
                m4_encode_dense_mm(enc, s, dev, L.attn_v, staged, 0, s->buf_v_in, 0, prefix);
                [enc endEncoding];
                [cb commit];
                m4_project_kv_tail(s, L, (const float *)staged.contents + prefix * Q4_D, tail, producer);
                assert(producer.status == MTLCommandBufferStatusCompleted && !producer.error);
                auto copy = [queue commandBuffer];
                m4_encode_kv_tail_copy(s, copy, prefix, tail);
                [copy commit];
                [copy waitUntilCompleted];
                assert(!cb.error && !copy.error);
                double worst = 0, square = 0;
                for (int v : {0, 1}) {
                    auto ref = (const float *)(v ? refV : refK).contents;
                    auto got = (const float *)(v ? s->buf_v_in : s->buf_k_in).contents;
                    assert(!memcmp(ref, got, prefix * stride));
                    for (size_t i = prefix * width; i < T * width; ++i) {
                        double delta = (double)ref[i] - got[i];
                        assert(std::isfinite(delta));
                        worst = std::max(worst, std::abs(delta));
                        square += delta * delta;
                    }
                    auto bytes = (const uint8_t *)got;
                    for (size_t i = T * stride; i < cap * stride; ++i) assert(bytes[i] == 0xff);
                }
                printf("tail=%d max_abs=%.8g rms=%.8g\n", tail, worst, sqrt(square / (2 * tail * width)));
                assert(worst < 2e-5);
            }
        }
        assert(s->kv_tail_calls == 18 && s->kv_tail_rows == 285 + 1079 + 2103 + 2175);
        m4_size_kv_tail(dev, s, 99);
        assert(!m4_kv_tail_rows(s, L, 8960));
        assert(m4_kv_tail_rows(s, L, 8887) == 2103);
        assert(m4_kv_tail_rows(s, L, 1079) == 55);
        s->kv_tail_input.resize(127 * Q4_D);
        assert(!m4_kv_tail_rows(s, L, 8887));
        m4_size_kv_tail(dev, s, 0);
        assert(s->kv_tail_input.size() == 128 * Q4_D && s->kv_tail.length == 128 * 2 * stride);
        assert(m4_kv_tail_rows(s, L, 8887) == 55);
        assert(s->kv_prepare_ms > 0 && s->kv_prefix_wait_ms >= 0 && s->kv_prepare_ms <= s->kv_tail_ms);
        puts("PASS NAX prefix and Accelerate K/V tail including fallback and bounds checks");
    }
}
