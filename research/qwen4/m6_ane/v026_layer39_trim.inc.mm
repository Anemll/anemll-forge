// Q4H_PF_LAST_TRIM=3 (off by default): shorter last trunk layer during prefill.
//
// Only the last prompt row needs logits, and no later trunk layer reads layer 39's output.
// So layer 39 stores K, V and the sparse-attention keys for every row, then runs
// query, attention, experts and head on the last ~256 rows of the final chunk only.
// The drafter (blk.40) still sees every prompt token: for the skipped rows it gets the
// layer-38 output in place of the layer-39 output.
//
// The kept rows start on a multiple of 16 because prefill attention shares key-block
// selection between neighbouring query rows. They run the kernels the whole chunk would have
// used (kernel_rows): INT8 prefill starts at 2,048 rows and would otherwise be skipped here.
//
// The idea was studied in Qwen4ExpPromptLastRow.swift (Copyright (c) 2026 Eigen Labs, MIT).
// Notices: V026_THIRD_PARTY_NOTICES.md.
//
// Included by q4_metal4_full.inc.mm before m4_hybrid_run_gpu_layers_impl.

static bool m4_trim39_enabled() {
    static const bool on = [] {
        const char *e = getenv("Q4H_PF_LAST_TRIM");
        const int v = e ? atoi(e) : 0;
        if (v != 0 && v != 3) fprintf(stderr, "[q4h_m4] Q4H_PF_LAST_TRIM=%d is not in this build (only 3): trim is off\n", v);
        return v == 3 && getenv("Q4H_PF_EVAL") == nullptr;   // the evaluation hook reads rows the trim skips
    }();
    return on;
}

static void m4_trim39_begin(q4_m4_state *s, int n_tokens) {
    id<MTLBuffer> stash = s->trim39.stash;
    s->trim39 = {};
    s->trim39.stash = stash;
    if (m4_trim39_enabled()) s->trim39.total = n_tokens;
}

static void m4_trim39_end(q4_m4_state *s) {
    if (s->trim39.rows_seen)
        printf("[q4h_m4] layer-39 trim: full layer on %d of %d rows\n", s->trim39.rows_full, s->trim39.rows_seen);
    m4_trim39_begin(s, 0);
}

// Rows that run the whole layer: -1 = no trim, 0 = K/V only, otherwise the tail length.
static int m4_trim39_plan(q4h_engine_t *eng, q4_m4_state *s, int T, int pos0, bool save_gdn_rb, bool use_seq_pf, bool skip_last_moe) {
    auto &t = s->trim39;
    t.keep = -1;
    if (!t.total || !s->pf_active) return -1;
    if (t.end < 0) t.end = pos0 + t.total;
    if (T < 256 || save_gdn_rb || use_seq_pf || skip_last_moe || s->wf_active || !s->layers[39].is_qsa ||
        !eng->all_experts_resident || !eng->vision_spans.empty() || s->ane_layer_mask || s->ane_shexp_launch) return -1;
    const int tail = 256 + ((T - 256) & 15);
    const int keep = pos0 + T >= t.end ? tail : 0;
    if (keep > T / 2) return -1;
    t.keep = keep;
    t.rows = T;
    t.rows_seen += T;
    t.rows_full += keep;
    return keep;
}

static void m4_trim39_run(q4h_engine_t *eng, q4_m4_state *s, int T, int pos0, int keep) {
    const auto &L = s->layers[39];
    const int q = L.qsa_idx;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_encode_layer_prefix_cb(eng, s, cb, enc, 39, T, false);

        const QsaFullArgsHost all = { (uint32_t)pos0, (uint32_t)T, (uint32_t)s->max_ctx };
        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in, 0, T, 0, 1.0f, false);
        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in, 0, T, 0, 1.0f, true);
        m4_encode_qsa_prep_kv(eng, s, enc, L, q, all);
        m4_m3u_append_qsa_index_cb(eng, s, cb, enc, q, all, /*reuse_x_f16=*/true);

        if (keep > 0) {
            // Move the tail to row 0 (keep <= T/2, so the ranges are disjoint). The layer-38
            // residuals it overwrites are still needed by the drafter: keep them in the stash.
            const size_t row = (size_t)(T - keep), res_bytes = (size_t)keep * Q4_HC_DIM * sizeof(float);
            if (!s->trim39.stash || s->trim39.stash.length < res_bytes)
                s->trim39.stash = [eng->dev newBufferWithLength:res_bytes options:MTLResourceStorageModeShared];
            [enc endEncoding];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:eng->buf_res_hc sourceOffset:0 toBuffer:s->trim39.stash destinationOffset:0 size:res_bytes];
            const auto down = [&](id<MTLBuffer> buf, size_t width) {
                [blit copyFromBuffer:buf sourceOffset:row * width * sizeof(float) toBuffer:buf destinationOffset:0
                                size:(size_t)keep * width * sizeof(float)];
            };
            down(eng->buf_cur_f32, Q4_D);
            down(eng->buf_res_hc, Q4_HC_DIM);
            down(eng->buf_inject, Q4_HC);
            [blit endEncoding];
            enc = [cb computeCommandEncoder];

            s->trim39.kernel_rows = T;
            const QsaFullArgsHost tail = { (uint32_t)(pos0 + T - keep), (uint32_t)keep, (uint32_t)s->max_ctx };
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, keep, 0, 1.0f, false);
            m4_prepare_qsa_query(eng, s, enc, 39, tail);
            if (!s->x_f16_ok && s->pso_m3u_dense_x2h && s->buf_m3u_x_f16 &&
                s->buf_m3u_x_f16.length >= (size_t)keep * Q4_D * sizeof(uint16_t)) {
                const uint32_t n4 = (uint32_t)((size_t)keep * Q4_D / 4);   // the index update below reuses FP16 rows
                [enc setComputePipelineState:s->pso_m3u_dense_x2h];
                [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:0];
                [enc setBuffer:s->buf_m3u_x_f16 offset:0 atIndex:1];
                [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                s->x_f16_ok = true;
            }
            m4_attend_qsa_cb(eng, s, cb, enc, q, tail);
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, keep);
            if (s->m3u_mps_dense && !s->next_route.logits) {
                m4_encode_hc_mix_cb(eng, s, cb, enc, 39, true, keep, 0, false, /*combine_single=*/true);
            } else {
                const uint32_t uK = (uint32_t)keep;
                [enc setComputePipelineState:s->pso_comb_single];
                [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
                [enc setBuffer:s->buf_attn_out offset:0 atIndex:1];
                [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
                [enc setBytes:&uK length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(Q4_D, uK, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                m4_encode_hc_mix_cb(eng, s, cb, enc, 39, true, keep);
            }
            m4_encode_router(eng, enc, 39, keep);
        }
        [enc endEncoding];
        q4h_commit_and_wait_fast(eng, cb, -2);
        if (cb.error) fprintf(stderr, "[q4h_m4] ERROR layer-39 trim command buffer: %s\n", cb.error.localizedDescription.UTF8String);
        if (cb.GPUEndTime > cb.GPUStartTime) {
            const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            s->stats.ms_trunk_gpu += ms;
            s->site_ms[4] += ms;
            s->pf_trunk_type_ms[1] += ms;
        }
        m4_collect_pending_gpu_times(s);
        if (keep > 0) m4_run_ffn_shexp_and_moe_async(eng, s, 39, keep);
        s->trim39.kernel_rows = 0;
    }
}

// Give the drafter all T rows: layer-38 rows, then the kept layer-39 rows in their place.
// The previous chunk's pending row is still needed by this chunk's drafter update, so the
// new one waits in `pending` until m4_trim39_finish_pending.
static void m4_trim39_save_h(q4h_engine_t *eng, q4_m4_state *s, int T) {
    auto &t = s->trim39;
    float *res = (float *)eng->buf_res_hc.contents;
    if (t.keep > 0) {
        const size_t bytes = (size_t)t.keep * Q4_HC_DIM * sizeof(float);
        memcpy(res + (size_t)(T - t.keep) * Q4_HC_DIM, res, bytes);
        memcpy(res, t.stash.contents, bytes);
    }
    const float *last = res + (size_t)(T - 1) * Q4_HC_DIM;
    t.pending.assign(last, last + Q4_HC_DIM);
    m4_save_prefill_h(eng, s, T);
}

static bool m4_trim39_finish_pending(q4h_engine_t *eng, q4_m4_state *s, int step) {
    auto &t = s->trim39;
    if (t.keep < 0 || t.rows != step || t.pending.empty()) return false;
    memcpy(eng->pending_h.data(), t.pending.data(), Q4_HC_DIM * sizeof(float));
    t.pending.clear();
    t.keep = -1;
    s->pf_saved_h = nil;
    return true;
}
