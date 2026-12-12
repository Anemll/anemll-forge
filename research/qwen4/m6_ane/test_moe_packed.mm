// Compare both complete prefill paths through the production route planner
// and encoder, including gather, scatter and top-8 reduction. No model needed.
#include "qwen4_m6_hybrid_engine.mm"
#include <cassert>
#include <memory>
#include <random>

int main() {
    @autoreleasepool {
        auto engine = std::make_unique<q4h_engine>();
        auto state = std::make_unique<q4_m4_state>();
        auto *eng = engine.get();
        auto *s = state.get();
        auto dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:(MTLGPUFamily)1010]) {
            puts("Packed prefill test requires an Apple10 GPU or newer");
            return 77;
        }
        eng->dev = dev;
        eng->queue = [dev newCommandQueue];
        eng->has_nax = true;
        auto opts = [MTLCompileOptions new];
        opts.languageVersion = (MTLLanguageVersion)(4 << 16);
        opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1};
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:@(kQ4MoeMetalSource) options:opts error:&err];
        if (!lib) { NSLog(@"%@", err); return 1; }
        auto packed_lib = lib;
        if (getenv("TEST_MOE_FP_GRID")) {
            opts.preprocessorMacros = @{@"Q4_HAS_TENSOR": @1, @"Q4_IQ_FP16": @1};
            packed_lib = [dev newLibraryWithSource:@(kQ4MoeMetalSource) options:opts error:&err];
            if (!packed_lib) { NSLog(@"%@", err); return 1; }
        }
        auto pipeline = [&](NSString *name) {
            auto library = [name containsString:@"_packed_"] ? packed_lib : lib;
            auto p = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&err];
            assert(p);
            return p;
        };
        auto buffer = [&](size_t n) {
            auto b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        auto pack = pipeline(@"moe_pack_routes");
        auto &layer = eng->layers[0];
        layer.gate_type = layer.up_type = Q4_TYPE_IQ2_S;
        layer.down_type = Q4_TYPE_IQ3_S;
        eng->pso_moe_gu_nax[layer.gate_type] = pipeline(@"moe_gu_nax_iq2_s");
        eng->pso_moe_down_nax[layer.down_type] = pipeline(@"moe_down_nax_iq3_s");
        eng->pso_moe_gu_packed[layer.gate_type] = pipeline(@"moe_gu_packed_iq2_s");
        eng->pso_moe_down_packed[layer.down_type] = pipeline(@"moe_down_packed_iq3_s");
        eng->pso_moe_reduce8_f16 = pipeline(@"moe_reduce_8_f16_kernel");

        constexpr int experts = 64, cap = 8193, off = 17;
        constexpr size_t pairs = cap * Q4_TOP_K;
        const size_t gate = q4_row_size(layer.gate_type, Q4_D) * Q4_FF;
        const size_t down = q4_row_size(layer.down_type, Q4_FF) * Q4_D;
        auto slab = buffer((2 * gate + down) * experts);
        std::mt19937 rng(451);
        auto bytes = (uint8_t *)slab.contents;
        for (size_t i = 0; i < slab.length; i += 4) *(uint32_t *)(bytes + i) = rng();
        for (size_t i = 0; i < slab.length; ) {
            *(__fp16 *)(bytes + i) = 0.00024f + (rng() % 30) * 0.00001f;
            i += (i < 2 * gate * experts ? gate : down) / (Q4_D * Q4_FF / 256);
        }
        eng->buf_moe_grp_slots = buffer(pairs * 4);
        eng->buf_moe_grp_offs = buffer((pairs + 1) * 4);
        eng->buf_moe_grp_tk = buffer(pairs * 4);
        eng->buf_cur_f32 = buffer((cap + off) * Q4_D * sizeof(float));
        eng->buf_r_wts = buffer((cap + off) * Q4_TOP_K * sizeof(float));
        eng->buf_moe_act = buffer(pairs * Q4_FF * sizeof(__fp16));
        eng->buf_moe_out = buffer((cap + off + 1) * Q4_D * sizeof(float));
        s->buf_conv_out = buffer(pairs * Q4_D * sizeof(__fp16));
        for (int i = 0; i < (cap + off) * Q4_D; ++i)
            ((float *)eng->buf_cur_f32.contents)[i] = (int(rng() % 1024) - 512) / 512.f;
        for (int i = 0; i < (cap + off) * Q4_TOP_K; ++i)
            ((float *)eng->buf_r_wts.contents)[i] = float(10 + rng() % 40) / 200.f;
        std::vector<int32_t> ids(pairs);
        for (auto &e : ids) e = rng() % experts;
        // Exercise every partial width, including the 32/33 crossover.
        // The final duplicate width of 32 rounds the route count to 2,048 x 8.
        size_t cursor = 0;
        for (int e = 0; e < experts; ++e) {
            const int count = (e < 32 ? 256 : 192) + (e == 63 ? 32 : e + 1);
            std::fill_n(ids.begin() + cursor, count, e);
            cursor += count;
        }
        assert(cursor == 2048 * Q4_TOP_K);
        std::shuffle(ids.begin(), ids.begin() + cursor, rng);

        eng->pso_moe_pack = pack;
        assert(!m4_group_prefill_routes(eng, s, 0, ids.data(), 2047).packed);
        s->wf_active = true;
        assert(!m4_group_prefill_routes(eng, s, 0, ids.data(), 2048).packed);
        s->wf_active = false;
        for (int T : {2048, 2871, 3072, 5815, 6016, cap}) {
            std::vector<float> ref;
            for (bool packed : {false, true}) {
                eng->pso_moe_pack = packed ? pack : nil;
                auto plan = m4_group_prefill_routes(eng, s, 0, ids.data(), T);
                assert(plan.packed == packed);
                auto starts = (uint32_t *)eng->buf_moe_grp_offs.contents;
                auto slots = (int32_t *)eng->buf_moe_grp_slots.contents;
                auto idx = (uint32_t *)eng->buf_moe_grp_tk.contents;
                assert(starts[0] == 0 && starts[plan.groups] == T * Q4_TOP_K);
                std::vector<bool> seen(T * Q4_TOP_K);
                bool widths[65] = {};
                for (unsigned g = 0; g < plan.groups; ++g) {
                    assert(starts[g+1] - starts[g] <= (packed ? 64 : 32));
                    widths[starts[g+1] - starts[g]] = true;
                    for (unsigned i = starts[g]; i < starts[g+1]; ++i) {
                        assert(idx[i] < seen.size() && !seen[idx[i]] && ids[idx[i]] == slots[g]);
                        seen[idx[i]] = true;
                    }
                }
                if (packed && T == 2048) {
                    for (int width = 1; width <= 64; ++width) assert(widths[width]);
                }
                MoeMmArgsHost args = {0, gate * experts, 2 * gate * experts,
                                      gate, gate, down, uint32_t(T), plan.groups};
                auto dst = (float *)eng->buf_moe_out.contents + off * Q4_D;
                std::fill_n(dst - 1, T * Q4_D + 2, NAN);
                auto cb = [eng->queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                auto fallback = eng->pso_moe_gu_nax[layer.gate_type];
                if (packed && T == 2048) eng->pso_moe_gu_nax[layer.gate_type] = nil;
                m4_encode_moe_mm_slice(eng, s, enc, 0, T, slab, args, 0, plan.groups, true, off, packed);
                eng->pso_moe_gu_nax[layer.gate_type] = fallback;
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) { NSLog(@"%@", cb.error); return 1; }
                assert(std::isnan(dst[-1]) && std::isnan(dst[T * Q4_D]));
                if (!packed) ref.assign(dst, dst + T * Q4_D);
                for (size_t i = 0; i < ref.size(); ++i) assert(std::isfinite(dst[i]) && ref[i] == dst[i]);
                printf("T=%d groups=%u packed=%d gpu_ms=%.3f\n", T, plan.groups, packed,
                       1e3 * (cb.GPUEndTime - cb.GPUStartTime));
            }
        }
        assert(s->pf_packed_tiles == 6);
        puts("PASS grouped and packed prefill agree on all reduced outputs");
    }
}
