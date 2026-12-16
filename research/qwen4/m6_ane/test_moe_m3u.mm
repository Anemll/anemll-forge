// Apple9 (M3 Ultra) routed-MoE prefill benchmark: the production route planner and
// encoder (m4_group_prefill_routes + m4_encode_moe_mm_slice, non-NAX path) on all 256
// experts at a real prompt length, plus per-kernel GPU times. No model needed.
//
//   clang++ -std=c++17 -O3 -ObjC++ -fobjc-arc -I. test_moe_m3u.mm \
//       -framework Foundation -framework Metal -framework Accelerate -o /tmp/test_moe_m3u
//   /tmp/test_moe_m3u [T=4067] [gate=iq2_xxs] [down=iq3_s] [reps=5] [ref.bin to write/compare]
#include "qwen4_m6_hybrid_engine.mm"
#include <cassert>
#include <memory>
#include <random>
#include <algorithm>

static int type_of(const char *t) {
    struct { const char *n; int tp; } m[] = {
        {"iq1_s", Q4_TYPE_IQ1_S}, {"iq1_m", Q4_TYPE_IQ1_M}, {"iq2_xxs", Q4_TYPE_IQ2_XXS},
        {"iq2_xs", Q4_TYPE_IQ2_XS}, {"iq2_s", Q4_TYPE_IQ2_S}, {"iq3_xxs", Q4_TYPE_IQ3_XXS},
        {"iq3_s", Q4_TYPE_IQ3_S}, {"q4_k", Q4_TYPE_Q4_K}};
    for (auto &e : m) if (!strcmp(e.n, t)) return e.tp;
    fprintf(stderr, "unknown type %s\n", t); exit(2);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const int T = argc > 1 ? atoi(argv[1]) : 4067;
        const char *gname = argc > 2 ? argv[2] : "iq2_xxs";
        const char *dname = argc > 3 ? argv[3] : "iq3_s";
        const int reps = argc > 4 ? atoi(argv[4]) : 5;
        const char *ref_path = argc > 5 ? argv[5] : nullptr;
        auto engine = std::make_unique<q4h_engine>();
        auto state = std::make_unique<q4_m4_state>();
        auto *eng = engine.get();
        auto *s = state.get();
        auto dev = MTLCreateSystemDefaultDevice();
        eng->dev = dev;
        eng->queue = [dev newCommandQueue];
        eng->has_nax = false;  // Apple9 path
        NSError *err = nil;
        NSDictionary *macros = getenv("TEST_MOE_MACROS_M3U") ? @{@"Q4_M3U_TEST": @1} : @{};
        auto opts = [MTLCompileOptions new];
        opts.preprocessorMacros = macros;
        auto lib = [dev newLibraryWithSource:@(kQ4MoeMetalSource) options:opts error:&err];
        if (!lib) { NSLog(@"%@", err); return 1; }
        auto pipeline = [&](NSString *name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) { NSLog(@"missing %@", name); exit(1); }
            auto p = [dev newComputePipelineStateWithFunction:fn error:&err];
            assert(p);
            return p;
        };
        auto buffer = [&](size_t n) {
            auto b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        auto &layer = eng->layers[0];
        layer.gate_type = layer.up_type = type_of(gname);
        layer.down_type = type_of(dname);
        eng->pso_moe_gu_mm[layer.gate_type] = pipeline([NSString stringWithFormat:@"moe_gu_mm_%s", gname]);
        eng->pso_moe_down_mm[layer.down_type] = pipeline([NSString stringWithFormat:@"moe_down_mm_%s", dname]);
        eng->pso_moe_reduce8 = pipeline(@"moe_reduce_8_kernel");

        constexpr int experts = Q4_N_EXP;
        const size_t pairs = (size_t)T * Q4_TOP_K;
        const size_t gate = q4_row_size(layer.gate_type, Q4_D) * Q4_FF;
        const size_t down = q4_row_size(layer.down_type, Q4_FF) * Q4_D;
        auto slab = buffer((2 * gate + down) * experts);
        std::mt19937 rng(451);
        auto bytes = (uint8_t *)slab.contents;
        for (size_t i = 0; i + 4 <= slab.length; i += 4) *(uint32_t *)(bytes + i) = rng();
        // Keep every super-block scale small and finite (first fp16 of each 256-value block).
        for (size_t i = 0; i < slab.length; ) {
            *(__fp16 *)(bytes + i) = 0.00024f + (rng() % 30) * 0.00001f;
            i += (i < 2 * gate * experts ? gate : down) / (Q4_D * Q4_FF / 256);
        }
        eng->buf_moe_grp_slots = buffer((pairs + experts) * 4);
        eng->buf_moe_grp_offs = buffer((pairs + experts + 1) * 4);
        eng->buf_moe_grp_tk = buffer(pairs * 4);
        eng->buf_cur_f32 = buffer((size_t)T * Q4_D * sizeof(float));
        eng->buf_r_wts = buffer(pairs * sizeof(float));
        eng->buf_moe_act = buffer(pairs * Q4_FF * sizeof(__fp16));
        eng->buf_moe_down_tmp = buffer(pairs * Q4_D * sizeof(float));
        eng->buf_moe_out = buffer((size_t)T * Q4_D * sizeof(float));
        s->buf_conv_out = buffer(pairs * Q4_D * sizeof(__fp16));
        for (size_t i = 0; i < (size_t)T * Q4_D; ++i)
            ((float *)eng->buf_cur_f32.contents)[i] = (int(rng() % 1024) - 512) / 512.f;
        for (size_t i = 0; i < pairs; ++i)
            ((float *)eng->buf_r_wts.contents)[i] = float(10 + rng() % 40) / 200.f;
        // Top-8 distinct experts per token, uniform: ~T*8/256 routes per expert.
        std::vector<int32_t> ids(pairs);
        std::vector<int> perm(experts);
        for (int t = 0; t < T; ++t) {
            std::iota(perm.begin(), perm.end(), 0);
            for (int k = 0; k < Q4_TOP_K; ++k) {
                std::swap(perm[k], perm[k + rng() % (experts - k)]);
                ids[(size_t)t * Q4_TOP_K + k] = perm[k];
            }
        }
        auto plan = m4_group_prefill_routes(eng, s, 0, ids.data(), T);
        MoeMmArgsHost args = {0, gate * experts, 2 * gate * experts, gate, gate, down, uint32_t(T), plan.groups};
        auto run = [&](auto &&encode) {
            auto cb = [eng->queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { NSLog(@"%@", cb.error); exit(1); }
            return 1e3 * (cb.GPUEndTime - cb.GPUStartTime);
        };
        auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        std::vector<double> full, gu, dn, rd;
        for (int r = 0; r < reps + 1; ++r) {  // first rep warms caches/pipelines, not counted
            double t_full = run([&](id<MTLComputeCommandEncoder> enc) {
                m4_encode_moe_mm_slice(eng, s, enc, 0, T, slab, args, 0, plan.groups, true, 0, false);
            });
            // Per-kernel: same dispatches as m4_encode_moe_mm_slice's non-NAX branch.
            MoeMmArgsHost a = args; a.n_active = plan.groups;
            double t_gu = run([&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:eng->pso_moe_gu_mm[layer.gate_type]];
                [enc setBuffer:slab offset:0 atIndex:0];
                [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_grp_offs offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_grp_tk offset:0 atIndex:4];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:5];
                [enc setBytes:&a length:sizeof(a) atIndex:6];
                [enc setThreadgroupMemoryLength:8192 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(plan.groups, Q4_FF / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            });
            double t_dn = run([&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:eng->pso_moe_down_mm[layer.down_type]];
                [enc setBuffer:slab offset:0 atIndex:0];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
                [enc setBuffer:eng->buf_r_wts offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_grp_offs offset:0 atIndex:4];
                [enc setBuffer:eng->buf_moe_grp_tk offset:0 atIndex:5];
                [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:6];
                [enc setBytes:&a length:sizeof(a) atIndex:7];
                [enc setThreadgroupMemoryLength:8192 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(plan.groups, Q4_D / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            });
            uint32_t uT = T;
            double t_rd = run([&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:eng->pso_moe_reduce8];
                [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
                [enc setBytes:&uT length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(Q4_D / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            });
            if (r) { full.push_back(t_full); gu.push_back(t_gu); dn.push_back(t_dn); rd.push_back(t_rd); }
        }
        // FLOPs actually done: 3 projections of 2048x512 per route.
        const double gflop = 2.0 * pairs * (3.0 * Q4_D * Q4_FF) / 1e9;
        const double f = median(full);

        // M3U variant (TEST_M3U=1): x->half once, gate/up split one projection per threadgroup,
        // SwiGLU pass, then the unchanged down + reduce8. Replaces only the gate/up kernel.
        const bool m3u = getenv("TEST_M3U") && atoi(getenv("TEST_M3U")) != 0;
        if (m3u) {
            auto to_half = pipeline(@"moe_x_to_half_m3u");
            auto gu_split = pipeline([NSString stringWithFormat:@"moe_gu_split_mm_m3u_%s", gname]);
            auto swiglu = pipeline(@"moe_swiglu_m3u");
            auto xh = buffer((size_t)T * Q4_D * sizeof(__fp16));
            auto gu_tmp = buffer(pairs * 1024 * sizeof(float));
            MoeMmArgsHost a = args; a.n_active = plan.groups;
            const uint32_t n4 = (uint32_t)((size_t)T * Q4_D / 4), np = (uint32_t)pairs;
            auto enc_m3u_gu = [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:to_half];
                [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:0];
                [enc setBuffer:xh offset:0 atIndex:1];
                [enc setBytes:&n4 length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:gu_split];
                [enc setBuffer:slab offset:0 atIndex:0];
                [enc setBuffer:xh offset:0 atIndex:1];
                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_grp_offs offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_grp_tk offset:0 atIndex:4];
                [enc setBuffer:gu_tmp offset:0 atIndex:5];
                [enc setBytes:&a length:sizeof(a) atIndex:6];
                [enc setThreadgroupMemoryLength:8192 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(plan.groups, 2 * Q4_FF / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:swiglu];
                [enc setBuffer:gu_tmp offset:0 atIndex:0];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
                [enc setBytes:&np length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(Q4_FF, np, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            // Exactness of the activations alone: the original gate/up kernel vs the split path.
            run([&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:eng->pso_moe_gu_mm[layer.gate_type]];
                [enc setBuffer:slab offset:0 atIndex:0];
                [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_grp_offs offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_grp_tk offset:0 atIndex:4];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:5];
                [enc setBytes:&a length:sizeof(a) atIndex:6];
                [enc setThreadgroupMemoryLength:8192 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(plan.groups, Q4_FF / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            });
            std::vector<uint16_t> act_ref((uint16_t *)eng->buf_moe_act.contents, (uint16_t *)eng->buf_moe_act.contents + pairs * Q4_FF);
            memset(eng->buf_moe_act.contents, 0xff, pairs * Q4_FF * 2);
            run(enc_m3u_gu);
            size_t act_diff = 0;
            for (size_t i = 0; i < act_ref.size(); ++i) act_diff += act_ref[i] != ((uint16_t *)eng->buf_moe_act.contents)[i];
            printf("m3u gate/up activations vs original: %s (%zu/%zu halves differ)\n", act_diff ? "DIFFERENT" : "BIT-EXACT", act_diff, act_ref.size());
            std::vector<double> m3u_gu, m3u_full;
            for (int r = 0; r < reps + 1; ++r) {
                double tg = run(enc_m3u_gu);
                double tf = run([&](id<MTLComputeCommandEncoder> enc) {
                    enc_m3u_gu(enc);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    // unchanged down + reduce8 from the production encoder, gate/up already done
                    [enc setComputePipelineState:eng->pso_moe_down_mm[layer.down_type]];
                    [enc setBuffer:slab offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_r_wts offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_moe_grp_offs offset:0 atIndex:4];
                    [enc setBuffer:eng->buf_moe_grp_tk offset:0 atIndex:5];
                    [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:6];
                    [enc setBytes:&a length:sizeof(a) atIndex:7];
                    [enc setThreadgroupMemoryLength:8192 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(plan.groups, Q4_D / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    uint32_t uT = T;
                    [enc setComputePipelineState:eng->pso_moe_reduce8];
                    [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
                    [enc setBytes:&uT length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(Q4_D / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                });
                if (r) { m3u_gu.push_back(tg); m3u_full.push_back(tf); }
            }
            printf("m3u: gate_up(x2h+split+swiglu)=%.2f ms  full_slice=%.2f ms (%.2f TFLOPS)  x40 layers=%.0f ms  [orig full %.2f ms]\n",
                   median(m3u_gu), median(m3u_full), gflop / median(m3u_full), 40 * median(m3u_full), f);
            if (ref_path) {
                if (FILE *fp = fopen(ref_path, "rb")) {
                    const size_t n = (size_t)T * Q4_D;
                    std::vector<float> ref(n);
                    size_t got = fread(ref.data(), 4, n, fp); fclose(fp);
                    const float *out = (const float *)eng->buf_moe_out.contents;
                    size_t diff = 0;
                    for (size_t i = 0; i < n && got == n; ++i) diff += ref[i] != out[i];
                    printf("m3u full MoE output vs reference: %s (%zu/%zu differ)\n", diff ? "DIFFERENT" : "BIT-EXACT", diff, n);
                }
            }
        }
        printf("T=%d gate/up=%s down=%s groups=%u routes/expert=%.1f\n", T, gname, dname, plan.groups, (double)pairs / experts);
        printf("full_slice=%.2f ms (%.2f TFLOPS)  gate_up=%.2f ms  down=%.2f ms  reduce8=%.2f ms  x40 layers=%.0f ms\n",
               f, gflop / f, median(gu), median(dn), median(rd), 40 * f);
        // Bit-exact reference for future variants.
        run([&](id<MTLComputeCommandEncoder> enc) {
            m4_encode_moe_mm_slice(eng, s, enc, 0, T, slab, args, 0, plan.groups, true, 0, false);
        });
        const float *out = (const float *)eng->buf_moe_out.contents;
        const size_t n = (size_t)T * Q4_D;
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) bad += !std::isfinite(out[i]);
        printf("output finite: %s (%zu non-finite)\n", bad ? "NO" : "yes", bad);
        if (ref_path) {
            FILE *fp = fopen(ref_path, "rb");
            if (!fp) {
                fp = fopen(ref_path, "wb"); fwrite(out, 4, n, fp); fclose(fp);
                printf("wrote reference %s\n", ref_path);
            } else {
                std::vector<float> ref(n);
                size_t got = fread(ref.data(), 4, n, fp); fclose(fp);
                size_t diff = 0; double maxd = 0;
                for (size_t i = 0; i < n && got == n; ++i)
                    if (ref[i] != out[i]) { ++diff; maxd = std::max(maxd, (double)fabsf(ref[i] - out[i])); }
                printf("vs reference: %s (%zu/%zu differ, max_abs=%.3g)\n", diff ? "DIFFERENT" : "BIT-EXACT", diff, n, maxd);
            }
        }
    }
}
