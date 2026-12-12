// Opt-in iOS diagnostic compiled only with -DQ4H_TEST_VERIFY_TILES=1.
// Compare both tile shapes in the same process with the mapped model.
// There are no router, cache or other inference dependencies in this test.
static bool m4_test_verify_tiles(q4h_engine_t *eng, q4_m4_state *s, bool reverse) {
    if (s->ane_layer_mask != 1 || !s->has_nax) return false;
    const auto &key = eng->small_map.at("blk.1.ple_key.weight");
    std::vector<M4TensorRef> refs{{key.offset, Q4_TYPE_F16, Q4_D, Q4_HC_DIM, 0, true}};
    for (int il = 0; il < 40; ++il) {
        const auto &l = s->layers[il];
        if (l.is_qsa)
            refs.insert(refs.end(), {l.attn_q, l.attn_k, l.attn_v, l.attn_output});
        else if (il != 0)
            refs.insert(refs.end(), {l.attn_qkv_gate, l.ssm_beta_alpha, l.ssm_out});
        refs.insert(refs.end(), {l.sh_gate, l.sh_up, l.sh_down});
    }
    const size_t head = refs.size();
    refs.push_back(s->lm_head);
    if (head != 248 || refs.back().N != M4_FULL_VOCAB) return false;
    // Separate dispatch state keeps inference counters and pipeline selection unchanged.
    auto dispatch = std::make_unique<q4_m4_state>();
    size_t max_k = 0, columns = 0;
    for (size_t i = 0; i < refs.size(); ++i) {
        const auto &w = refs[i];
        if (!w.valid || !w.K || !w.N || w.K % 128 || w.type >= 32 ||
            !s->pso_verify_nax[w.type] || !s->pso_verify_nax16[w.type] ||
            (i && w.buf_idx >= s->dense_bufs.size())) return false;
        const auto buf = i ? s->dense_bufs[w.buf_idx] : eng->buf_small;
        const size_t row = q4_row_size(w.type, w.K);
        if (!buf || !row || w.off > buf.length || w.N > (buf.length - w.off) / row) return false;
        max_k = std::max(max_k, size_t(w.K));
        columns += w.N;
        dispatch->pso_verify_nax[w.type] = s->pso_verify_nax[w.type];
    }
    auto alloc = [&](size_t n) {
        return [eng->dev newBufferWithLength:12 * n * sizeof(float) options:MTLResourceStorageModeShared];
    };
    auto x = alloc(max_k), a = alloc(columns), b = alloc(columns);
    if (!x || !a || !b) return false;
    uint32_t seed = 42;
    for (size_t i = 0; i < 12 * max_k; ++i) {
        seed = seed * 1664525u + 1013904223u;
        ((float *)x.contents)[i] = (int(seed >> 16) - 32768) / 32768.f;
    }
    for (int t : {12, 11, 10, 9}) {
        dispatch->verify_nax_rows = t;
        const size_t bytes = columns * t * sizeof(float);
        for (int trial = 0; trial <= 6; ++trial) {
            // Trial zero warms the weight pages. Alternate which shape runs first.
            double ms[2][2] = {};
            for (int step = 0; step < 2; ++step) {
                const int narrow = (trial + step + reverse) % 2;
                auto out = narrow ? b : a;
                memset(out.contents, narrow ? 0xfe : 0xff, bytes);
                const auto before = dispatch->verify_nax_calls;
                const auto before16 = dispatch->verify_cols16_calls;
                size_t offset = 0;
                for (int part = 0; part < 2; ++part) {
                    @autoreleasepool {
                        auto cb = [eng->queue commandBuffer];
                        auto enc = [cb computeCommandEncoder];
                        for (size_t i = part ? head : 0; i < (part ? refs.size() : head); ++i) {
                            const auto &w = refs[i];
                            dispatch->pso_verify_nax16[w.type] = narrow ? s->pso_verify_nax16[w.type] : nil;
                            m4_encode_raw_mm(enc, dispatch.get(), eng->dev, w.type,
                                             i ? s->dense_bufs[w.buf_idx] : eng->buf_small,
                                             w.off, w.K, w.N, x, 0, out, offset, t);
                            offset += size_t(t) * w.N * sizeof(float);
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        ms[narrow][part] = 1000 * (cb.GPUEndTime - cb.GPUStartTime);
                        if (cb.status != MTLCommandBufferStatusCompleted || !(ms[narrow][part] > 0)) return false;
                    }
                }
                if (offset != bytes || dispatch->verify_nax_calls - before != refs.size() ||
                    dispatch->verify_cols16_calls - before16 != narrow * refs.size()) return false;
            }
            if (memcmp(a.contents, b.contents, bytes)) return false;
            if (!trial) {
                for (size_t i = 0; i < columns * t; ++i)
                    if (!std::isfinite(((const float *)a.contents)[i])) return false;
            }
            printf("[verify_tiles] t=%d trial=%d first=%d floats=%zu dense64=%.4f dense16=%.4f "
                   "head64=%.4f head16=%.4f\n", t, trial, (trial + reverse) % 2 ? 16 : 64, columns * t,
                   ms[0][0], ms[1][0], ms[0][1], ms[1][1]);
        }
    }
    printf("[verify_tiles] PASS pairs=28 projections=%u narrow=%u\n",
           dispatch->verify_nax_calls, dispatch->verify_cols16_calls);
    return true;
}
