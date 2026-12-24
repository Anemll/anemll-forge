// =================================================================================================
// q4_ane_prefill.inc.mm — TRUE 3-WAY PARALLEL REVERSE-WAVEFRONT SINGLE-PASS 2K/4K PREFILL ENGINE:
//   Exact reverse of anemll-forge V8 hybrid prefill, adapted for Qwen4-35B-A3B MoE:
//     1. CoreAI ANE (p256+p64): 30L GDN + 10L QSA In/Out + 40L ShExp + MTP40 + LM Head
//     2. Metal 4 NAX GPU:       Tile-pipelined mHC + Router + NAX Routed MoE + Combine + Next-Attn-HC
//                               running SIMULTANEOUSLY with ANE Mixer(tile b+1) & ANE ShExp(tile b)!
//     3. NVMe F_NOCACHE:        2-buf Zero-Alloc SLRU-Tail Borrowed Async Sequential Layer Prefetch (10 GB ONCE!)
//                               starting at tile 0 of layer L (75% earlier!) while ANE & GPU run!
//
// Cross-layer wavefront (il=1..38): ANE starts Layer il+1 Tile 0 Mixer while GPU finishes Layer il Tile K-1 MoE!
// Zero AGXMetal leak (mmap+NoCopy+munmap + @autoreleasepool + MADV_FREE).
// =================================================================================================

static constexpr int Q4_PF_MAX_TILES = 8;
static constexpr int Q4_PF_GRP_BUFS  = 4;

struct q4_ane_pf_state {
    int n_tokens = 0;
    int n_pad    = 0;
    int n_tiles  = 1;

    // Dedicated Metal command queues + serial GCD queues:
    //   ffn_q / ffn_queue: tiny 1.5 ms hc_combine + FFN_hc + Router (NEVER waits behind NAX MoE!)
    //   gpu_q / moe_queue: NAX Routed MoE + moe_combine + next_attn_hc
    id<MTLCommandQueue> ffn_queue = nil;
    id<MTLCommandQueue> moe_queue = nil;
    dispatch_queue_t    ffn_q     = nil;
    dispatch_queue_t    gpu_q     = nil;

    // Reclaimable mmap+NoCopy+munmap temporary prefill buffers (freed synchronously in q4h_ane_pf_end!)
    id<MTLBuffer> buf_res_hc       = nil; // [n_pad, 8192] f32
    id<MTLBuffer> buf_cur_f32      = nil; // [n_pad, 2048] f32
    id<MTLBuffer> buf_inject       = nil; // [n_pad, 4] f32
    id<MTLBuffer> buf_r_ids        = nil; // [n_pad, 8] i32
    id<MTLBuffer> buf_r_wts        = nil; // [n_pad, 8] f32
    id<MTLBuffer> buf_ffn_scratch  = nil; // [n_pad, 8452] f32 — DEDICATED to ffn_queue so cb_ffn NEVER stalls behind NAX MoE!
    id<MTLBuffer> buf_hc_scratch   = nil; // max([n_pad, 8452] f32, [n_pad, 8, 2048] f16) — ALIASED with moe_down_f16!
    id<MTLBuffer> buf_ane_io[2]    = {nil, nil}; // Ping-pong [2048, n_pad] f16 attn_cur by (il & 1)!
    id<MTLBuffer> buf_ffn_io       = nil; // [2048, n_pad] f16 ffn_cur for ANE ShExp!
    id<MTLBuffer> buf_attn_out     = nil; // [2048, n_pad] f16 attn_out from ANE Mixer!
    id<MTLBuffer> buf_sh_out       = nil; // [2048, n_pad] f16 sh_out from ANE ShExp!
    id<MTLBuffer> buf_sh_g         = nil; // [max_tile, 512] f32 GPU ShExp scratch
    id<MTLBuffer> buf_sh_u         = nil; // [max_tile, 512] f32 GPU ShExp scratch
    id<MTLBuffer> buf_sh_act       = nil; // [max_tile, 512] f32 GPU ShExp scratch
    id<MTLBuffer> buf_sh_out_f32   = nil; // [max_tile, 2048] f32 GPU ShExp output
    id<MTLBuffer> buf_moe_out      = nil; // [n_pad, 2048] f32 (also holds ple_emb before blk.1!)
    id<MTLBuffer> buf_moe_act      = nil; // [n_pad, 8, 512] f16
    std::vector<uint16_t> tok_emb_bf16;   // [n_tokens * 2048] BF16 saved once -> ZERO SSD preads during MTP40 catchup!
    id<MTLBuffer> buf_grp_slots[Q4_PF_GRP_BUFS] = {};
    id<MTLBuffer> buf_grp_offs[Q4_PF_GRP_BUFS]  = {};
    id<MTLBuffer> buf_grp_tk[Q4_PF_GRP_BUFS]    = {};
    id<MTLCommandBuffer> grp_cb[Q4_PF_GRP_BUFS] = {};
    int           grp_seq = 0;

    // 2-buf ping-pong async sequential F_NOCACHE layer prefetch (borrowed zero-alloc from SLRU tail!)
    M4PrefetchSlot pf_slots[2];
    int    pf_n_bufs = 0;
    size_t pf_max_layer_sz = 0;
    bool   pf_borrowed_slru = false;
    size_t slru_borrow_start = 0;
    size_t slru_borrow_len   = 0;
    size_t gguf_file_size    = 0;

    // Tile-wavefront synchronization primitives (100% race-free per-tile cycle!)
    dispatch_semaphore_t sem_ffn_ready[Q4_PF_MAX_TILES]  = {};
    dispatch_semaphore_t sem_next_ready[Q4_PF_MAX_TILES] = {};
    id<MTLCommandBuffer> prev_layer_last_moe_cb = nil;
    id<MTLCommandBuffer> last_combine_cb        = nil;

    // Profiling telemetry
    double ms_io_wait   = 0.0;
    double ms_wait_ffn  = 0.0;
    double ms_wait_next = 0.0;
    std::atomic<uint64_t> us_moe_gpu{0};
};

// Immortal heap map so __cxa_finalize_ranges during exit() never destroys ANE prefill state mid-inference.
static auto &g_ane_pf = *new std::unordered_map<const q4h_engine *, q4_ane_pf_state>();

static void ane_pf_start_layer_io(q4h_engine_t *eng, q4_ane_pf_state &pf, int il, int slot_idx) {
    if (slot_idx < 0 || slot_idx >= pf.pf_n_bufs || il < 0 || il >= 40) return;
    M4PrefetchSlot *ps = &pf.pf_slots[slot_idx];
    dispatch_group_wait(ps->grp, DISPATCH_TIME_FOREVER);
    ps->il = il;
    ps->ok.store(false, std::memory_order_relaxed);

    constexpr size_t kAlign = 16384;
    const auto &L = eng->layers[il];
    struct ReadT { uint64_t al_off; size_t al_sz; size_t dst_off; };
    ReadT rt[3];
    const uint64_t raw_offs[3] = { L.gate_off, L.up_off, L.down_off };
    const size_t   nbs[3]      = { (size_t)Q4_N_EXP * L.gate_exp_bytes,
                                   (size_t)Q4_N_EXP * L.up_exp_bytes,
                                   (size_t)Q4_N_EXP * L.down_exp_bytes };
    size_t cur = 0;
    uint64_t data_offs[3] = {};
    for (int p = 0; p < 3; p++) {
        uint64_t al_off = raw_offs[p] & ~(uint64_t)(kAlign - 1);
        size_t   lead   = (size_t)(raw_offs[p] - al_off);
        size_t   al_sz  = (lead + nbs[p] + kAlign - 1) & ~(kAlign - 1);
        if (pf.gguf_file_size > 0 && al_off + al_sz > pf.gguf_file_size) al_sz = (size_t)(pf.gguf_file_size - al_off);
        data_offs[p] = cur + lead;
        rt[p] = { al_off, al_sz, cur };
        cur += (al_sz + kAlign - 1) & ~(kAlign - 1);
    }
    if (cur > ps->cap) return;
    ps->off_gate = data_offs[0];
    ps->off_up   = data_offs[1];
    ps->off_down = data_offs[2];
    ps->bytes    = nbs[0] + nbs[1] + nbs[2];

    const int fd = eng->gguf_fd;
    uint8_t *dst_base = (uint8_t *)ps->mem;
    ReadT r0 = rt[0], r1 = rt[1], r2 = rt[2];

    dispatch_group_async(ps->grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        const ReadT rts[3] = { r0, r1, r2 };
        const ReadT *rtsp = rts;
        std::atomic<bool> ok{true};
        std::atomic<bool> *okp = &ok;
        dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t lane) {
            constexpr size_t kBlk = 4ULL * 1024ULL * 1024ULL;
            for (int p = 0; p < 3; p++) {
                const size_t total = rtsp[p].al_sz;
                const size_t n_blks = (total + kBlk - 1) / kBlk;
                for (size_t b = lane; b < n_blks; b += 8) {
                    size_t off = b * kBlk;
                    size_t len = std::min(kBlk, total - off);
                    size_t done = 0;
                    while (done < len) {
                        ssize_t r = ::pread(fd, dst_base + rtsp[p].dst_off + off + done, len - done, (off_t)(rtsp[p].al_off + off + done));
                        if (r <= 0) { okp->store(false, std::memory_order_relaxed); return; }
                        done += (size_t)r;
                    }
                }
            }
        });
        ps->ok.store(ok.load(std::memory_order_relaxed), std::memory_order_release);
    });
}

static inline void ane_pf_copy_2d_f16(const uint16_t *src, size_t src_stride, uint16_t *dst, size_t dst_stride, int T) {
    const size_t bytes = (size_t)T * sizeof(uint16_t);
    if (T >= 128) {
        dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t w) {
            size_t d0 = w * (Q4_D / 8), d1 = d0 + (Q4_D / 8);
            for (size_t d = d0; d < d1; d++) memcpy(dst + d * dst_stride, src + d * src_stride, bytes);
        });
    } else {
        for (size_t d = 0; d < Q4_D; d++) memcpy(dst + d * dst_stride, src + d * src_stride, bytes);
    }
}

extern "C" {

bool q4h_ane_pf_begin(q4h_engine_t *eng, const int32_t *tokens, int n_tokens, int n_tiles) {
    @autoreleasepool {
    if (!eng || n_tokens <= 0) return false;
    g_ane_pf.erase(eng);
    eng->qsa_pf_calls = 0;
    eng->qsa_pf_wall_ms = 0.0;
    eng->qsa_pf_gpu_ms = 0.0;
    auto &pf = g_ane_pf[eng];
    pf.n_tokens = n_tokens;
    pf.n_pad    = (n_tokens + 63) & ~63;
    pf.n_tiles  = std::max(1, std::min(Q4_PF_MAX_TILES, n_tiles));
    const size_t np = (size_t)pf.n_pad;

    pf.ffn_queue = [eng->dev newCommandQueue];
    pf.moe_queue = [eng->dev newCommandQueue];
    pf.ffn_q     = dispatch_queue_create("com.anemll.q4h.ane_pf.ffn", DISPATCH_QUEUE_SERIAL);
    pf.gpu_q     = dispatch_queue_create("com.anemll.q4h.ane_pf.gpu", DISPATCH_QUEUE_SERIAL);
    for (int ti = 0; ti < pf.n_tiles; ti++) {
        pf.sem_ffn_ready[ti]  = dispatch_semaphore_create(0);
        pf.sem_next_ready[ti] = dispatch_semaphore_create(0);
    }

    struct stat gst{};
    if (::fstat(eng->gguf_fd, &gst) == 0) pf.gguf_file_size = (size_t)gst.st_size;
    pf.pf_max_layer_sz = m4_compute_max_pf_layer_bytes(eng);

    double t0 = CFAbsoluteTimeGetCurrent();
    // 1. Borrow 2 * pf_max_layer_sz (~510 MiB) from SLRU tail (ZERO extra RAM spike, MADV_FREE on end!)
    const size_t need_pf = 2 * pf.pf_max_layer_sz;
    if (eng->slru_mem != nullptr && eng->slru_bytes >= need_pf) {
        size_t bstart = (eng->slru_bytes - need_pf) & ~16383ULL;
        for (int il = 0; il < 40; il++) {
            size_t end_off = eng->layers[il].slab_byte_off +
                             (size_t)eng->layer_lru[il].n_slots * eng->layers[il].slot_bytes;
            if (end_off > bstart) eng->layer_lru[il].init(eng->layer_lru[il].n_slots);
        }
        uint8_t *bptr = (uint8_t *)eng->slru_mem + bstart;
        pf.pf_borrowed_slru  = true;
        pf.slru_borrow_start = bstart;
        pf.slru_borrow_len   = (eng->slru_bytes - bstart) & ~16383ULL;
        for (int i = 0; i < 2; i++) {
            pf.pf_slots[i].grp = dispatch_group_create();
            pf.pf_slots[i].buf = [eng->dev newBufferWithBytesNoCopy:(bptr + (size_t)i * pf.pf_max_layer_sz)
                                                             length:pf.pf_max_layer_sz
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
            pf.pf_slots[i].mem = pf.pf_slots[i].buf ? pf.pf_slots[i].buf.contents : nullptr;
            pf.pf_slots[i].cap = pf.pf_max_layer_sz;
            pf.pf_slots[i].il  = -1;
        }
        pf.pf_n_bufs = (pf.pf_slots[0].buf && pf.pf_slots[1].buf) ? 2 : 0;
    } else {
        for (int i = 0; i < 2; i++) {
            pf.pf_slots[i].grp = dispatch_group_create();
            pf.pf_slots[i].buf = m4_alloc_reclaimable_buf(eng->dev, pf.pf_max_layer_sz);
            pf.pf_slots[i].mem = pf.pf_slots[i].buf ? pf.pf_slots[i].buf.contents : nullptr;
            pf.pf_slots[i].cap = pf.pf_max_layer_sz;
            pf.pf_slots[i].il  = -1;
        }
        pf.pf_n_bufs = (pf.pf_slots[0].buf && pf.pf_slots[1].buf) ? 2 : 0;
    }

    // 2. Allocate compact reclaimable scratch (separate ffn_scratch so cb_ffn NEVER stalls behind NAX MoE!)
    const size_t hc_bytes = std::max(np * (Q4_HC_DIM + 260) * sizeof(float), np * Q4_TOP_K * Q4_D * sizeof(uint16_t));
    const size_t ffn_scr_bytes = np * (Q4_HC_DIM + 260) * sizeof(float);
    pf.buf_res_hc      = m4_alloc_reclaimable_buf(eng->dev, np * Q4_HC_DIM * sizeof(float));
    pf.buf_cur_f32     = m4_alloc_reclaimable_buf(eng->dev, np * Q4_D * sizeof(float));
    pf.buf_inject      = m4_alloc_reclaimable_buf(eng->dev, np * Q4_HC * sizeof(float));
    pf.buf_r_ids       = m4_alloc_reclaimable_buf(eng->dev, np * Q4_TOP_K * sizeof(int32_t));
    pf.buf_r_wts       = m4_alloc_reclaimable_buf(eng->dev, np * Q4_TOP_K * sizeof(float));
    pf.buf_ffn_scratch = m4_alloc_reclaimable_buf(eng->dev, ffn_scr_bytes);
    pf.buf_hc_scratch  = m4_alloc_reclaimable_buf(eng->dev, hc_bytes);
    pf.buf_ane_io[0]   = m4_alloc_reclaimable_buf(eng->dev, (size_t)Q4_D * np * sizeof(uint16_t));
    pf.buf_ane_io[1]   = m4_alloc_reclaimable_buf(eng->dev, (size_t)Q4_D * np * sizeof(uint16_t));
    pf.buf_ffn_io      = m4_alloc_reclaimable_buf(eng->dev, (size_t)Q4_D * np * sizeof(uint16_t));
    pf.buf_attn_out    = m4_alloc_reclaimable_buf(eng->dev, (size_t)Q4_D * np * sizeof(uint16_t));
    pf.buf_sh_out      = eng->use_gpu_shexp ? nil : m4_alloc_reclaimable_buf(eng->dev, (size_t)Q4_D * np * sizeof(uint16_t));
    if (eng->use_gpu_shexp) {
        size_t max_tile = (size_t)((n_tokens + std::max(1, n_tiles) - 1) / std::max(1, n_tiles)) + 64;
        pf.buf_sh_g       = m4_alloc_reclaimable_buf(eng->dev, max_tile * Q4_FF * sizeof(float));
        pf.buf_sh_u       = m4_alloc_reclaimable_buf(eng->dev, max_tile * Q4_FF * sizeof(float));
        pf.buf_sh_act     = m4_alloc_reclaimable_buf(eng->dev, max_tile * Q4_FF * sizeof(float));
        pf.buf_sh_out_f32 = m4_alloc_reclaimable_buf(eng->dev, max_tile * Q4_D  * sizeof(float));
    }
    pf.buf_moe_out     = m4_alloc_reclaimable_buf(eng->dev, np * Q4_D * sizeof(float));
    pf.buf_moe_act     = m4_alloc_reclaimable_buf(eng->dev, np * Q4_TOP_K * Q4_FF * sizeof(uint16_t));
    for (int g = 0; g < Q4_PF_GRP_BUFS; g++) {
        pf.buf_grp_slots[g] = m4_alloc_reclaimable_buf(eng->dev, (size_t)(Q4_N_EXP + np * Q4_TOP_K) * sizeof(int32_t));
        pf.buf_grp_offs[g]  = m4_alloc_reclaimable_buf(eng->dev, (size_t)(Q4_N_EXP + np * Q4_TOP_K + 1) * sizeof(uint32_t));
        pf.buf_grp_tk[g]    = m4_alloc_reclaimable_buf(eng->dev, np * Q4_TOP_K * sizeof(uint32_t));
    }

    if (pf.pf_n_bufs < 2 || !pf.buf_res_hc || !pf.buf_hc_scratch || !pf.buf_ffn_scratch || !pf.buf_moe_act || !pf.buf_ane_io[1] || (!eng->use_gpu_shexp && !pf.buf_sh_out) || (eng->use_gpu_shexp && !pf.buf_sh_out_f32)) {
        fprintf(stderr, "[q4h_ane_pf] alloc failed (n_tok=%d avail=%.0f MiB)\n",
                n_tokens, m4_avail_memory_bytes() / (1024.0 * 1024.0));
        return false;
    }

    // 3. Kick off async Layer 0 SSD prefetch IMMEDIATELY while CPU embeds + gathers PLE!
    ane_pf_start_layer_io(eng, pf, 0, 0);

    // 4. Deduplicated BF16 token embed (4x fewer F_NOCACHE preads!) + vision span override + MRoPE positions!
    size_t prev_len = eng->token_history.size();
    for (int t = 0; t < n_tokens; t++) eng->token_history.push_back(tokens[t]);
    q4h_update_mrope_range(eng, (int)prev_len, n_tokens);

    float *res_hc = (float *)pf.buf_res_hc.contents;
    if (pf.n_pad > n_tokens) {
        memset(res_hc + (size_t)n_tokens * Q4_HC_DIM, 0, (size_t)(pf.n_pad - n_tokens) * Q4_HC_DIM * sizeof(float));
    }
    pf.tok_emb_bf16.resize((size_t)n_tokens * Q4_D);
    uint16_t *emb_save = pf.tok_emb_bf16.data();
    const uint16_t *tok_tbl = !eng->tok_embd_ram.empty() ? eng->tok_embd_ram.data() : eng->tok_embd_mmap;
    const uint64_t tok_off  = eng->tok_embd_info.file_off;
    const int      gguf_fd  = eng->gguf_fd;
    auto f32_to_bf16_bits = [](float v) -> uint16_t {
        uint32_t u = 0;
        memcpy(&u, &v, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (uint16_t)(u >> 16);
    };
    if (tok_tbl) {
        dispatch_apply((size_t)n_tokens, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
            float *dst0 = res_hc + (t * Q4_HC) * Q4_D;
            if (const float *vis = q4h_find_vision_emb(eng, (int)prev_len + (int)t)) {
                memcpy(dst0, vis, Q4_D * sizeof(float));
                for (int d = 0; d < Q4_D; d++) emb_save[t * Q4_D + d] = f32_to_bf16_bits(vis[d]);
            } else {
                const uint16_t *src_bf16 = tok_tbl + (size_t)tokens[t] * Q4_D;
                memcpy(emb_save + t * Q4_D, src_bf16, Q4_D * sizeof(uint16_t));
                for (int d = 0; d < Q4_D; d++) dst0[d] = bf16_to_f32(src_bf16[d]);
            }
            for (int h = 1; h < Q4_HC; h++) memcpy(res_hc + (t * Q4_HC + h) * Q4_D, dst0, Q4_D * sizeof(float));
        });
    } else {
        // Deduplicate unique token IDs before parallel pread (3236 tokens -> ~750 unique reads = 4x faster!)
        std::unordered_map<int32_t, int> tok_to_u;
        tok_to_u.reserve((size_t)n_tokens);
        std::vector<int32_t> uniq_toks;
        std::vector<int> tok_uidx((size_t)n_tokens);
        for (int t = 0; t < n_tokens; t++) {
            auto it_u = tok_to_u.find(tokens[t]);
            if (it_u == tok_to_u.end()) {
                int uid = (int)uniq_toks.size();
                tok_to_u[tokens[t]] = uid;
                uniq_toks.push_back(tokens[t]);
                tok_uidx[t] = uid;
            } else {
                tok_uidx[t] = it_u->second;
            }
        }
        std::vector<uint16_t> uniq_buf(uniq_toks.size() * Q4_D);
        uint16_t *ubp = uniq_buf.data();
        const int32_t *utp = uniq_toks.data();
        const size_t n_uniq = uniq_toks.size();
        dispatch_apply(16, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t w) {
            for (size_t u = w; u < n_uniq; u += 16) {
                ::pread(gguf_fd, ubp + u * Q4_D, Q4_D * sizeof(uint16_t), (off_t)(tok_off + (uint64_t)utp[u] * Q4_D * 2));
            }
        });
        const int *uidp = tok_uidx.data();
        dispatch_apply((size_t)n_tokens, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
            float *dst0 = res_hc + (t * Q4_HC) * Q4_D;
            if (const float *vis = q4h_find_vision_emb(eng, (int)prev_len + (int)t)) {
                memcpy(dst0, vis, Q4_D * sizeof(float));
                for (int d = 0; d < Q4_D; d++) emb_save[t * Q4_D + d] = f32_to_bf16_bits(vis[d]);
            } else {
                const uint16_t *src_bf16 = ubp + (size_t)uidp[t] * Q4_D;
                memcpy(emb_save + t * Q4_D, src_bf16, Q4_D * sizeof(uint16_t));
                for (int d = 0; d < Q4_D; d++) dst0[d] = bf16_to_f32(src_bf16[d]);
            }
            for (int h = 1; h < Q4_HC; h++) memcpy(res_hc + (t * Q4_HC + h) * Q4_D, dst0, Q4_D * sizeof(float));
        });
    }

    const int n_gram   = (int)eng->ple_ngram_size;
    const int n_heads  = (int)eng->ple_n_heads;
    const int per_gram = (int)eng->ple_heads_per_ngram;
    const int32_t eos  = eng->ple_eos_token_id;
    std::vector<int32_t> row_ids((size_t)n_tokens * n_heads);
    for (int t = 0; t < n_tokens; t++) {
        int cur_idx = (int)prev_len + t;
        int64_t ctx[8];
        ctx[0] = eng->token_history[cur_idx];
        bool cut = false;
        for (int s = 1; s < n_gram; s++) {
            int p = cur_idx - s;
            int32_t tok = (cut || p < 0) ? -1 : eng->token_history[p];
            cut = cut || (tok < 0) || (tok == eos);
            ctx[s] = cut ? eos : tok;
        }
        for (int n = 2; n <= n_gram; n++) {
            uint64_t mixed = (uint64_t)ctx[0] * eng->ple_multipliers[0];
            for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * eng->ple_multipliers[j];
            int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; g++) {
                int hi = base + g;
                row_ids[(size_t)t * n_heads + hi] = (int32_t)(mixed % eng->ple_head_vocab_sizes[hi] + eng->ple_head_offsets[hi]);
            }
        }
    }
    const size_t row_bytes = eng->ple_row_bytes;
    const int total_rows = n_tokens * n_heads;
    const uint64_t ple_off = eng->ple_embd_info.file_off;
    const uint32_t ple_hdim = eng->ple_head_dim;
    const int32_t *rids = row_ids.data();
    float *ple_dst = (float *)pf.buf_moe_out.contents;
    const uint8_t *ple_base = (const uint8_t *)eng->ple_mmap;
    const int ple_fd = eng->ple_fd;
    dispatch_apply(16, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t w) {
        uint8_t raw[256];
        for (int r = (int)w; r < total_rows; r += 16) {
            size_t off = (size_t)(ple_off + (uint64_t)rids[r] * row_bytes);
            if (ple_base) {
                q4_dequant_iq4_nl(ple_base + off, ple_dst + (size_t)r * ple_hdim, (int)ple_hdim);
            } else {
                ::pread(ple_fd, raw, row_bytes, (off_t)off);
                q4_dequant_iq4_nl(raw, ple_dst + (size_t)r * ple_hdim, (int)ple_hdim);
            }
        }
    });
    if (eng->ple_mmap && eng->ple_file_size > 0) {
        ::madvise(eng->ple_mmap, eng->ple_file_size, MADV_DONTNEED);
    }
    printf("[q4h_ane_pf] begin n_tok=%d n_pad=%d tiles=%d borrow=%d layer=%.1f MiB avail=%.0f MiB init=%.1f ms\n",
           n_tokens, pf.n_pad, pf.n_tiles, (int)pf.pf_borrowed_slru, pf.pf_max_layer_sz / (1024.0 * 1024.0),
           m4_avail_memory_bytes() / (1024.0 * 1024.0), (CFAbsoluteTimeGetCurrent() - t0) * 1000.0);
    fflush(stdout);
    return true;
    }
}

void q4h_ane_pf_sync_all(q4h_engine_t *eng) {
    auto &pf = g_ane_pf.at(eng);
    if (pf.ffn_q) {
        dispatch_sync(pf.ffn_q, ^{});
    }
    if (pf.gpu_q) {
        dispatch_sync(pf.gpu_q, ^{});
    }
    if (pf.last_combine_cb) {
        [pf.last_combine_cb waitUntilCompleted];
        pf.last_combine_cb = nil;
    }
    if (pf.prev_layer_last_moe_cb) {
        [pf.prev_layer_last_moe_cb waitUntilCompleted];
        pf.prev_layer_last_moe_cb = nil;
    }
}

void q4h_ane_pf_prep_attn(q4h_engine_t *eng, int il) {
    @autoreleasepool {
    auto &pf = g_ane_pf.at(eng);
    const auto &ep = g_extra_psos.at(eng);
    const int T = pf.n_tokens;
    const int T_pad = pf.n_pad;

    if (il == 1) {
        // Drain il==0 GPU combine before CPU blk.1 PLE causal conv!
        q4h_ane_pf_sync_all(eng);

        const uint8_t *sb = (const uint8_t *)eng->small_mmap;
        const auto &si_key  = eng->small_map.at("blk.1.ple_key.weight");
        const auto &si_val  = eng->small_map.at("blk.1.ple_value.weight");
        const auto &si_nk   = eng->small_map.at("blk.1.ple_norm_key.weight");
        const auto &si_nq   = eng->small_map.at("blk.1.ple_norm_query.weight");
        const auto &si_nc   = eng->small_map.at("blk.1.ple_norm_conv.weight");
        const auto &si_conv = eng->small_map.at("blk.1.ple_conv1d.weight");
        const float  *w_nk   = (const float  *)(sb + si_nk.offset);
        const float  *w_nq   = (const float  *)(sb + si_nq.offset);
        const float  *w_nc   = (const float  *)(sb + si_nc.offset);
        const __fp16 *w_conv = (const __fp16 *)(sb + si_conv.offset);

        const float *ple_all = (const float *)pf.buf_moe_out.contents;
        float *res_hc = (float *)pf.buf_res_hc.contents;
        const float inv_sqrt_d = 1.0f / sqrtf((float)Q4_D);
        constexpr int kHist = 9;
        std::vector<float> gated((size_t)T * Q4_HC_DIM);
        std::vector<float> padded((size_t)(kHist + T) * Q4_HC_DIM);
        memcpy(padded.data(), eng->ple_conv_hist.data(), (size_t)kHist * Q4_HC_DIM * sizeof(float));

        for (int t0 = 0; t0 < T; t0 += Q4_MAX_T) {
            int st = std::min(Q4_MAX_T, T - t0);
            memcpy(eng->buf_ple_emb.contents, ple_all + (size_t)t0 * Q4_D, (size_t)st * Q4_D * sizeof(float));
            uint32_t uS = (uint32_t)st;
            id<MTLCommandBuffer> cb = [pf.moe_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(st >= 16 ? ep.pso_ple_kv_mma : ep.pso_ple_kv)];
            [enc setBuffer:eng->buf_ple_emb offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small   offset:si_val.offset atIndex:1];
            [enc setBuffer:eng->buf_small   offset:si_key.offset atIndex:2];
            [enc setBuffer:eng->buf_ple_val offset:0 atIndex:3];
            [enc setBuffer:eng->buf_ple_key offset:0 atIndex:4];
            [enc setBytes:&uS length:4 atIndex:5];
            if (st >= 16) [enc dispatchThreadgroups:MTLSizeMake(10240 / 16, (uS + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            else          [enc dispatchThreadgroups:MTLSizeMake(10240, (uS + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const float *val_s = (const float *)eng->buf_ple_val.contents;
            const float *key_s = (const float *)eng->buf_ple_key.contents;
            float *g_base = gated.data() + (size_t)t0 * Q4_HC_DIM;
            float *n_base = padded.data() + (size_t)(kHist + t0) * Q4_HC_DIM;
            dispatch_apply((size_t)st, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t u) {
                const float *val = val_s + u * Q4_D;
                const float *key = key_s + u * Q4_HC_DIM;
                const float *hid = res_hc + (size_t)(t0 + (int)u) * Q4_HC_DIM;
                for (int h = 0; h < Q4_HC; h++) {
                    int off = h * Q4_D;
                    float ssk = 0.0f, ssq = 0.0f;
                    for (int d = 0; d < Q4_D; d++) { ssk += key[off + d] * key[off + d]; ssq += hid[off + d] * hid[off + d]; }
                    float ik = 1.0f / sqrtf(ssk / Q4_D + Q4_EPS), iq = 1.0f / sqrtf(ssq / Q4_D + Q4_EPS);
                    float dot = 0.0f;
                    for (int d = 0; d < Q4_D; d++) dot += (key[off + d] * ik * w_nk[off + d]) * (hid[off + d] * iq * w_nq[off + d]);
                    float sc = dot * inv_sqrt_d;
                    float g = 1.0f / (1.0f + expf(-((sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f)) * sqrtf(std::max(fabsf(sc), 1e-6f)))));
                    float ssg = 0.0f;
                    float *gd = g_base + u * Q4_HC_DIM + off;
                    for (int d = 0; d < Q4_D; d++) { float gv = val[d] * g; gd[d] = gv; ssg += gv * gv; }
                    float ig = 1.0f / sqrtf(ssg / Q4_D + Q4_EPS);
                    float *nd = n_base + u * Q4_HC_DIM + off;
                    for (int d = 0; d < Q4_D; d++) nd[d] = gd[d] * ig * w_nc[off + d];
                }
            });
        }
        const float *pad_p = padded.data();
        const float *gat_p = gated.data();
        dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
            float *dst = res_hc + t * Q4_HC_DIM;
            const float *g = gat_p + t * Q4_HC_DIM;
            const float *p0 = pad_p + (t + 0) * Q4_HC_DIM;
            const float *p1 = pad_p + (t + 3) * Q4_HC_DIM;
            const float *p2 = pad_p + (t + 6) * Q4_HC_DIM;
            const float *p3 = pad_p + (t + 9) * Q4_HC_DIM;
            for (int c = 0; c < Q4_HC_DIM; c++) {
                float cv = p0[c] * (float)w_conv[c * 4 + 0] + p1[c] * (float)w_conv[c * 4 + 1]
                         + p2[c] * (float)w_conv[c * 4 + 2] + p3[c] * (float)w_conv[c * 4 + 3];
                float silu_cv = cv / (1.0f + expf(-cv));
                dst[c] += g[c] + silu_cv;
            }
        });
        memcpy(eng->ple_conv_hist.data(), padded.data() + (size_t)T * Q4_HC_DIM, (size_t)kHist * Q4_HC_DIM * sizeof(float));
    }

    char kn[64], kd[64], ku[64];
    snprintf(kn, sizeof(kn), "blk.%d.hc_attn_norm.weight", il);
    snprintf(kd, sizeof(kd), "blk.%d.hc_attn_down_inject.weight", il);
    snprintf(ku, sizeof(ku), "blk.%d.hc_attn_up.weight", il);
    const auto &sn = eng->small_map.at(kn);
    const auto &sd = eng->small_map.at(kd);
    const auto &su = eng->small_map.at(ku);

    uint32_t uT = (uint32_t)T_pad, uStride = (uint32_t)T_pad, uNOut = 260;
    size_t lo_off = (size_t)T_pad * Q4_HC_DIM * sizeof(float);

    id<MTLCommandBuffer> cb = [pf.moe_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:pf.buf_res_hc offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small offset:sn.offset atIndex:1];
    [enc setBuffer:eng->buf_small offset:sd.offset atIndex:2];
    [enc setBuffer:eng->buf_small offset:sd.scale_offset atIndex:3];
    [enc setBuffer:pf.buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:pf.buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:pf.buf_inject offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (ep.pso_down_q8_nax) {
        [enc setComputePipelineState:ep.pso_down_q8_nax];
        [enc setBuffer:pf.buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small offset:sd.scale_offset atIndex:2];
        [enc setBuffer:pf.buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:pf.buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setBytes:&uNOut length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 63) / 64, (uT + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ep.pso_down_q8_mma];
        [enc setBuffer:pf.buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small offset:sd.scale_offset atIndex:2];
        [enc setBuffer:pf.buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:pf.buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setBytes:&uNOut length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 15) / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (ep.pso_up_q8_nax) {
        [enc setComputePipelineState:ep.pso_up_q8_nax];
        [enc setBuffer:pf.buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:pf.buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small offset:su.scale_offset atIndex:3];
        [enc setBuffer:pf.buf_ane_io[il & 1] offset:0 atIndex:4];
        [enc setBuffer:pf.buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uStride length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 64, (uT + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ep.pso_up_q8_mma];
        [enc setBuffer:pf.buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:pf.buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small offset:su.scale_offset atIndex:3];
        [enc setBuffer:pf.buf_ane_io[il & 1] offset:0 atIndex:4];
        [enc setBuffer:pf.buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uStride length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    // All tiles for il==0 or il==1 are immediately ready for ANE Mixer!
    for (int ti = 0; ti < pf.n_tiles; ti++) {
        dispatch_semaphore_signal(pf.sem_next_ready[ti]);
    }
    }
}

void q4h_ane_pf_wait_tile_attn_ready(q4h_engine_t *eng, int tile_idx) {
    auto &pf = g_ane_pf.at(eng);
    double t0 = CFAbsoluteTimeGetCurrent();
    dispatch_semaphore_wait(pf.sem_next_ready[tile_idx], DISPATCH_TIME_FOREVER);
    pf.ms_wait_next += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

void q4h_ane_pf_copy_to_ane_attn(q4h_engine_t *eng, int il, int t_off, int T, int ane_stride, void *ane_cur_fp16) {
    const auto &pf = g_ane_pf.at(eng);
    const uint16_t *src = (const uint16_t *)pf.buf_ane_io[il & 1].contents + t_off;
    ane_pf_copy_2d_f16(src, (size_t)pf.n_pad, (uint16_t *)ane_cur_fp16, (size_t)ane_stride, T);
}

void q4h_ane_pf_copy_from_ane_attn(q4h_engine_t *eng, int t_off, int T, int ane_stride, const void *ane_out_fp16) {
    auto &pf = g_ane_pf.at(eng);
    uint16_t *dst = (uint16_t *)pf.buf_attn_out.contents + t_off;
    ane_pf_copy_2d_f16((const uint16_t *)ane_out_fp16, (size_t)ane_stride, dst, (size_t)pf.n_pad, T);
}

void q4h_ane_pf_copy_to_ane_sh(q4h_engine_t *eng, int t_off, int T, int ane_stride, void *ane_cur_fp16) {
    const auto &pf = g_ane_pf.at(eng);
    const uint16_t *src = (const uint16_t *)pf.buf_ffn_io.contents + t_off;
    ane_pf_copy_2d_f16(src, (size_t)pf.n_pad, (uint16_t *)ane_cur_fp16, (size_t)ane_stride, T);
}

void q4h_ane_pf_copy_from_ane_sh(q4h_engine_t *eng, int t_off, int T, int ane_stride, const void *ane_out_fp16) {
    auto &pf = g_ane_pf.at(eng);
    uint16_t *dst = (uint16_t *)pf.buf_sh_out.contents + t_off;
    ane_pf_copy_2d_f16((const uint16_t *)ane_out_fp16, (size_t)ane_stride, dst, (size_t)pf.n_pad, T);
}

void q4h_ane_pf_submit_tile_ffn_moe(q4h_engine_t *eng, int il, int tile_idx, int t_off, int tile_len) {
    auto *pfp = &g_ane_pf.at(eng);
    // Stage 1 on dedicated ffn_q / ffn_queue + buf_ffn_scratch: NEVER stalls behind NAX MoE(tile - 1)!
    dispatch_async(pfp->ffn_q, ^{
        @autoreleasepool {
        auto &pf = *pfp;
        const auto &ep = g_extra_psos.at(eng);

        char kn[64], kd[64], ku[64], kr[64];
        snprintf(kn, sizeof(kn), "blk.%d.hc_ffn_norm.weight", il);
        snprintf(kd, sizeof(kd), "blk.%d.hc_ffn_down_inject.weight", il);
        snprintf(ku, sizeof(ku), "blk.%d.hc_ffn_up.weight", il);
        snprintf(kr, sizeof(kr), "blk.%d.ffn_gate_inp.weight", il);
        const auto &sn = eng->small_map.at(kn);
        const auto &sd = eng->small_map.at(kd);
        const auto &su = eng->small_map.at(ku);
        const auto &sr = eng->small_map.at(kr);

        const uint32_t uT      = (uint32_t)tile_len;
        const uint32_t uStride = (uint32_t)pf.n_pad;
        const uint32_t uNOut   = 260;
        const size_t   lo_off  = (size_t)tile_len * Q4_HC_DIM * sizeof(float);

        const NSUInteger off_res  = (NSUInteger)((size_t)t_off * Q4_HC_DIM * sizeof(float));
        const NSUInteger off_cur  = (NSUInteger)((size_t)t_off * Q4_D * sizeof(float));
        const NSUInteger off_inj  = (NSUInteger)((size_t)t_off * Q4_HC * sizeof(float));
        const NSUInteger off_rids = (NSUInteger)((size_t)t_off * Q4_TOP_K * sizeof(int32_t));
        const NSUInteger off_rwts = (NSUInteger)((size_t)t_off * Q4_TOP_K * sizeof(float));
        const NSUInteger off_col  = (NSUInteger)((size_t)t_off * sizeof(uint16_t));

        // 1. Tile GPU CB on ffn_queue: hc_combine(attn_out) + FFN hc_mix (into buf_ffn_io & buf_cur_f32) + Router top-8!
        id<MTLCommandBuffer> cb = [pf.ffn_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:eng->pso_hc_combine];
        [enc setBuffer:pf.buf_res_hc   offset:off_res atIndex:0];
        [enc setBuffer:pf.buf_attn_out offset:off_col atIndex:1];
        [enc setBuffer:pf.buf_inject   offset:off_inj atIndex:2];
        [enc setBytes:&uT      length:4 atIndex:3];
        [enc setBytes:&uStride length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:ep.pso_norm];
        [enc setBuffer:pf.buf_res_hc      offset:off_res atIndex:0];
        [enc setBuffer:eng->buf_small     offset:sn.offset atIndex:1];
        [enc setBuffer:eng->buf_small     offset:sd.offset atIndex:2];
        [enc setBuffer:eng->buf_small     offset:sd.scale_offset atIndex:3];
        [enc setBuffer:pf.buf_ffn_scratch offset:0 atIndex:4];
        [enc setBuffer:pf.buf_ffn_scratch offset:lo_off atIndex:5];
        [enc setBuffer:pf.buf_inject      offset:off_inj atIndex:6];
        [enc setBytes:&uT length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (ep.pso_down_q8_nax) {
            [enc setComputePipelineState:ep.pso_down_q8_nax];
            [enc setBuffer:pf.buf_ffn_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small     offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_small     offset:sd.scale_offset atIndex:2];
            [enc setBuffer:pf.buf_ffn_scratch offset:lo_off atIndex:3];
            [enc setBuffer:pf.buf_inject      offset:off_inj atIndex:4];
            [enc setBytes:&uT    length:4 atIndex:5];
            [enc setBytes:&uNOut length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((260 + 63) / 64, (uT + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:ep.pso_down_q8_mma];
            [enc setBuffer:pf.buf_ffn_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small     offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_small     offset:sd.scale_offset atIndex:2];
            [enc setBuffer:pf.buf_ffn_scratch offset:lo_off atIndex:3];
            [enc setBuffer:pf.buf_inject      offset:off_inj atIndex:4];
            [enc setBytes:&uT    length:4 atIndex:5];
            [enc setBytes:&uNOut length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((260 + 15) / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (ep.pso_up_q8_nax) {
            [enc setComputePipelineState:ep.pso_up_q8_nax];
            [enc setBuffer:pf.buf_ffn_scratch offset:0 atIndex:0];
            [enc setBuffer:pf.buf_ffn_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small     offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_small     offset:su.scale_offset atIndex:3];
            [enc setBuffer:pf.buf_ffn_io      offset:off_col atIndex:4];
            [enc setBuffer:pf.buf_cur_f32     offset:off_cur atIndex:5];
            [enc setBytes:&uT      length:4 atIndex:6];
            [enc setBytes:&uStride length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 64, (uT + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:ep.pso_up_q8_mma];
            [enc setBuffer:pf.buf_ffn_scratch offset:0 atIndex:0];
            [enc setBuffer:pf.buf_ffn_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small     offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_small     offset:su.scale_offset atIndex:3];
            [enc setBuffer:pf.buf_ffn_io      offset:off_col atIndex:4];
            [enc setBuffer:pf.buf_cur_f32     offset:off_cur atIndex:5];
            [enc setBytes:&uT      length:4 atIndex:6];
            [enc setBytes:&uStride length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        // Stage 2 on gpu_q / moe_queue: enqueue Router + NAX MoE BEFORE waking ANE so Combine(tile) always orders strictly AFTER MoE(tile)!
        // ShExp on ANE does NOT depend on Router, so waking ANE right after up_q8_mma cuts wait_ffn immediately!
        const size_t r_off = sr.offset;
        dispatch_async(pf.gpu_q, ^{
            @autoreleasepool {
            auto &pf2 = *pfp;
            const auto &ep2 = g_extra_psos.at(eng);
            const int slot_idx = il & 1;
            M4PrefetchSlot *ps = &pf2.pf_slots[slot_idx];
            if (tile_idx == 0) {
                if (pf2.prev_layer_last_moe_cb) {
                    [pf2.prev_layer_last_moe_cb waitUntilCompleted];
                    pf2.prev_layer_last_moe_cb = nil;
                }
            } else {
                // Ensure previous tile's MoE finished using buf_hc_scratch before router writes logits into it!
                int prev_gbuf = (pf2.grp_seq - 1 + Q4_PF_GRP_BUFS) % Q4_PF_GRP_BUFS;
                if (pf2.grp_cb[prev_gbuf]) {
                    [pf2.grp_cb[prev_gbuf] waitUntilCompleted];
                    pf2.grp_cb[prev_gbuf] = nil;
                }
            }

            {
                id<MTLCommandBuffer> rcb = [pf2.moe_queue commandBuffer];
                id<MTLComputeCommandEncoder> renc = [rcb computeCommandEncoder];
                uint32_t uT2 = (uint32_t)tile_len;
                if (ep2.pso_router_nax) {
                    [renc setComputePipelineState:ep2.pso_router_nax];
                    [renc setBuffer:pf2.buf_cur_f32    offset:off_cur atIndex:0];
                    [renc setBuffer:eng->buf_small     offset:r_off   atIndex:1];
                    [renc setBuffer:pf2.buf_hc_scratch offset:0       atIndex:2];
                    [renc setBytes:&uT2 length:4 atIndex:3];
                    [renc dispatchThreadgroups:MTLSizeMake(256 / 64, (uT2 + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [renc setComputePipelineState:ep2.pso_router_mma];
                    [renc setBuffer:pf2.buf_cur_f32    offset:off_cur atIndex:0];
                    [renc setBuffer:eng->buf_small     offset:r_off   atIndex:1];
                    [renc setBuffer:pf2.buf_hc_scratch offset:0       atIndex:2];
                    [renc setBytes:&uT2 length:4 atIndex:3];
                    [renc dispatchThreadgroups:MTLSizeMake(256 / 16, (uT2 + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [renc setComputePipelineState:ep2.pso_router_topk];
                [renc setBuffer:pf2.buf_hc_scratch offset:0        atIndex:0];
                [renc setBuffer:pf2.buf_r_ids      offset:off_rids atIndex:1];
                [renc setBuffer:pf2.buf_r_wts      offset:off_rwts atIndex:2];
                [renc setBytes:&uT2 length:4 atIndex:3];
                [renc dispatchThreadgroups:MTLSizeMake(uT2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [renc endEncoding];
                [rcb commit];
                [rcb waitUntilCompleted];
            }

            if (tile_idx == 0) {
                double tw0 = CFAbsoluteTimeGetCurrent();
                dispatch_group_wait(ps->grp, DISPATCH_TIME_FOREVER);
                pf2.ms_io_wait += (CFAbsoluteTimeGetCurrent() - tw0) * 1000.0;
                eng->stats.ssd_bytes_read += ps->bytes;
                if (il + 1 < 40) {
                    ane_pf_start_layer_io(eng, pf2, il + 1, (il + 1) & 1);
                }
            }

            const int gbuf = (pf2.grp_seq++) % Q4_PF_GRP_BUFS;
            if (pf2.grp_cb[gbuf]) {
                [pf2.grp_cb[gbuf] waitUntilCompleted];
                pf2.grp_cb[gbuf] = nil;
            }
            const int32_t *r_ids = (const int32_t *)pf2.buf_r_ids.contents + (size_t)t_off * Q4_TOP_K;
            uint16_t exp_cnt[Q4_N_EXP] = {};
            for (int i = 0; i < tile_len * Q4_TOP_K; i++) exp_cnt[r_ids[i]]++;

            int32_t  *act_slots = (int32_t  *)pf2.buf_grp_slots[gbuf].contents;
            uint32_t *pair_offs = (uint32_t *)pf2.buf_grp_offs[gbuf].contents;
            uint32_t *pair_tk   = (uint32_t *)pf2.buf_grp_tk[gbuf].contents;
            uint32_t cur_off[Q4_N_EXP];
            uint32_t ng = 0, running = 0;
            for (int e = 0; e < Q4_N_EXP; e++) {
                uint32_t c = exp_cnt[e];
                if (c > 0) {
                    cur_off[e] = running;
                    uint32_t off = running;
                    while (c > 0) {
                        uint32_t take = (c > 32u) ? 32u : c;
                        act_slots[ng] = e;
                        pair_offs[ng] = off;
                        off += take; c -= take; ng++;
                    }
                    running = off;
                }
            }
            pair_offs[ng] = running;
            for (int t = 0; t < tile_len; t++) {
                for (int k = 0; k < Q4_TOP_K; k++) {
                    int e = r_ids[t * Q4_TOP_K + k];
                    pair_tk[cur_off[e]++] = (uint32_t)((t << 3) | k);
                }
            }

            const auto &L = eng->layers[il];
            const bool use_nax = eng->has_nax && eng->pso_moe_gu_nax[L.gate_type] && eng->pso_moe_down_nax[L.down_type];
            MoeMmArgsHost a = {
                ps->off_gate, ps->off_up, ps->off_down,
                (uint64_t)L.gate_exp_bytes, (uint64_t)L.up_exp_bytes, (uint64_t)L.down_exp_bytes,
                (uint32_t)tile_len, ng,
            };

            id<MTLCommandBuffer> mcb = [pf2.moe_queue commandBuffer];
            id<MTLComputeCommandEncoder> menc = [mcb computeCommandEncoder];

            [menc setComputePipelineState:(use_nax ? eng->pso_moe_gu_nax[L.gate_type] : eng->pso_moe_gu_mm[L.gate_type])];
            [menc setBuffer:ps->buf                offset:0       atIndex:0];
            [menc setBuffer:pf2.buf_cur_f32        offset:off_cur atIndex:1];
            [menc setBuffer:pf2.buf_grp_slots[gbuf] offset:0      atIndex:2];
            [menc setBuffer:pf2.buf_grp_offs[gbuf]  offset:0      atIndex:3];
            [menc setBuffer:pf2.buf_grp_tk[gbuf]    offset:0      atIndex:4];
            [menc setBuffer:pf2.buf_moe_act        offset:0       atIndex:5];
            [menc setBytes:&a length:sizeof(a) atIndex:6];
            [menc setThreadgroupMemoryLength:(use_nax ? 16384 : 8192) atIndex:0];
            [menc dispatchThreadgroups:MTLSizeMake((NSUInteger)ng, Q4_FF / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [menc setComputePipelineState:(use_nax ? eng->pso_moe_down_nax[L.down_type] : eng->pso_moe_down_mm[L.down_type])];
            [menc setBuffer:ps->buf                offset:0        atIndex:0];
            [menc setBuffer:pf2.buf_moe_act        offset:0        atIndex:1];
            [menc setBuffer:pf2.buf_r_wts          offset:off_rwts atIndex:2];
            [menc setBuffer:pf2.buf_grp_slots[gbuf] offset:0       atIndex:3];
            [menc setBuffer:pf2.buf_grp_offs[gbuf]  offset:0       atIndex:4];
            [menc setBuffer:pf2.buf_grp_tk[gbuf]    offset:0       atIndex:5];
            [menc setBuffer:pf2.buf_hc_scratch     offset:0        atIndex:6];
            [menc setBytes:&a length:sizeof(a) atIndex:7];
            [menc setThreadgroupMemoryLength:8192 atIndex:0];
            [menc dispatchThreadgroups:MTLSizeMake((NSUInteger)ng, Q4_D / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            uint32_t uTreal = (uint32_t)tile_len;
            [menc setComputePipelineState:(use_nax ? eng->pso_moe_reduce8_f16 : eng->pso_moe_reduce8)];
            [menc setBuffer:pf2.buf_hc_scratch offset:0       atIndex:0];
            [menc setBuffer:pf2.buf_moe_out    offset:off_cur atIndex:1];
            [menc setBytes:&uTreal length:4 atIndex:2];
            [menc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)tile_len, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [menc endEncoding];
            std::atomic<uint64_t> *us_ptr = &pf2.us_moe_gpu;
            [mcb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                if (c.GPUEndTime > c.GPUStartTime) {
                    us_ptr->fetch_add((uint64_t)((c.GPUEndTime - c.GPUStartTime) * 1e6), std::memory_order_relaxed);
                }
            }];
            [mcb commit];
            pf2.grp_cb[gbuf] = mcb;
            if (tile_idx == pf2.n_tiles - 1) {
                pf2.prev_layer_last_moe_cb = mcb;
            }
            }
        });
        // buf_ffn_io[:, tile] is ready & NAX MoE is enqueued! Immediately wake ANE so ShExp(tile) runs with ~0 ms wait!
        dispatch_semaphore_signal(pf.sem_ffn_ready[tile_idx]);
        }
    });
}

void q4h_ane_pf_wait_tile_ffn_ready(q4h_engine_t *eng, int tile_idx) {
    auto &pf = g_ane_pf.at(eng);
    double t0 = CFAbsoluteTimeGetCurrent();
    dispatch_semaphore_wait(pf.sem_ffn_ready[tile_idx], DISPATCH_TIME_FOREVER);
    pf.ms_wait_ffn += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

void q4h_ane_pf_submit_tile_combine_next(q4h_engine_t *eng, int il, int tile_idx, int t_off, int tile_len) {
    auto *pfp = &g_ane_pf.at(eng);
    dispatch_async(pfp->gpu_q, ^{
        @autoreleasepool {
        auto &pf = *pfp;
        const auto &ep = g_extra_psos.at(eng);

        const uint32_t uT      = (uint32_t)tile_len;
        const uint32_t uStride = (uint32_t)pf.n_pad;
        const uint32_t uNOut   = 260;
        const size_t   lo_off  = (size_t)tile_len * Q4_HC_DIM * sizeof(float);

        const NSUInteger off_res = (NSUInteger)((size_t)t_off * Q4_HC_DIM * sizeof(float));
        const NSUInteger off_cur = (NSUInteger)((size_t)t_off * Q4_D * sizeof(float));
        const NSUInteger off_inj = (NSUInteger)((size_t)t_off * Q4_HC * sizeof(float));
        const NSUInteger off_col = (NSUInteger)((size_t)t_off * sizeof(uint16_t));

        id<MTLCommandBuffer> cb = [pf.moe_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (eng->use_gpu_shexp) {
            encode_gpu_shexp_pf(eng, enc, pf.buf_cur_f32, off_cur,
                                pf.buf_sh_g, pf.buf_sh_u, pf.buf_sh_act, pf.buf_sh_out_f32,
                                il, tile_len);
            encode_gpu_combine_f32_pf(eng, enc, pf.buf_res_hc, off_res,
                                      pf.buf_moe_out, off_cur, pf.buf_sh_out_f32,
                                      pf.buf_inject, off_inj, tile_len);
        } else {
            [enc setComputePipelineState:ep.pso_moe_combine];
            [enc setBuffer:pf.buf_res_hc  offset:off_res atIndex:0];
            [enc setBuffer:pf.buf_moe_out offset:off_cur atIndex:1];
            [enc setBuffer:pf.buf_sh_out  offset:off_col atIndex:2];
            [enc setBuffer:pf.buf_inject  offset:off_inj atIndex:3];
            [enc setBytes:&uT      length:4 atIndex:4];
            [enc setBytes:&uStride length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(Q4_D, (NSUInteger)uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        // For il in 1..38: FUSE next layer's attn hc_mix for this tile into buf_ane_io[(il+1)&1]!
        const bool fuse_next = (il >= 1 && il < 39);
        if (fuse_next) {
            int next_il = il + 1;
            char kn[64], kd[64], ku[64];
            snprintf(kn, sizeof(kn), "blk.%d.hc_attn_norm.weight", next_il);
            snprintf(kd, sizeof(kd), "blk.%d.hc_attn_down_inject.weight", next_il);
            snprintf(ku, sizeof(ku), "blk.%d.hc_attn_up.weight", next_il);
            const auto &sn = eng->small_map.at(kn);
            const auto &sd = eng->small_map.at(kd);
            const auto &su = eng->small_map.at(ku);

            [enc setComputePipelineState:ep.pso_norm];
            [enc setBuffer:pf.buf_res_hc     offset:off_res atIndex:0];
            [enc setBuffer:eng->buf_small    offset:sn.offset atIndex:1];
            [enc setBuffer:eng->buf_small    offset:sd.offset atIndex:2];
            [enc setBuffer:eng->buf_small    offset:sd.scale_offset atIndex:3];
            [enc setBuffer:pf.buf_hc_scratch offset:0 atIndex:4];
            [enc setBuffer:pf.buf_hc_scratch offset:lo_off atIndex:5];
            [enc setBuffer:pf.buf_inject     offset:off_inj atIndex:6];
            [enc setBytes:&uT length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (ep.pso_down_q8_nax) {
                [enc setComputePipelineState:ep.pso_down_q8_nax];
                [enc setBuffer:pf.buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_small    offset:sd.offset atIndex:1];
                [enc setBuffer:eng->buf_small    offset:sd.scale_offset atIndex:2];
                [enc setBuffer:pf.buf_hc_scratch offset:lo_off atIndex:3];
                [enc setBuffer:pf.buf_inject     offset:off_inj atIndex:4];
                [enc setBytes:&uT    length:4 atIndex:5];
                [enc setBytes:&uNOut length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((260 + 63) / 64, (uT + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:ep.pso_down_q8_mma];
                [enc setBuffer:pf.buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_small    offset:sd.offset atIndex:1];
                [enc setBuffer:eng->buf_small    offset:sd.scale_offset atIndex:2];
                [enc setBuffer:pf.buf_hc_scratch offset:lo_off atIndex:3];
                [enc setBuffer:pf.buf_inject     offset:off_inj atIndex:4];
                [enc setBytes:&uT    length:4 atIndex:5];
                [enc setBytes:&uNOut length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((260 + 15) / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (ep.pso_up_q8_nax) {
                [enc setComputePipelineState:ep.pso_up_q8_nax];
                [enc setBuffer:pf.buf_hc_scratch      offset:0 atIndex:0];
                [enc setBuffer:pf.buf_hc_scratch      offset:lo_off atIndex:1];
                [enc setBuffer:eng->buf_small         offset:su.offset atIndex:2];
                [enc setBuffer:eng->buf_small         offset:su.scale_offset atIndex:3];
                [enc setBuffer:pf.buf_ane_io[next_il & 1] offset:off_col atIndex:4];
                [enc setBuffer:pf.buf_cur_f32         offset:off_cur atIndex:5];
                [enc setBytes:&uT      length:4 atIndex:6];
                [enc setBytes:&uStride length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 64, (uT + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:ep.pso_up_q8_mma];
                [enc setBuffer:pf.buf_hc_scratch      offset:0 atIndex:0];
                [enc setBuffer:pf.buf_hc_scratch      offset:lo_off atIndex:1];
                [enc setBuffer:eng->buf_small         offset:su.offset atIndex:2];
                [enc setBuffer:eng->buf_small         offset:su.scale_offset atIndex:3];
                [enc setBuffer:pf.buf_ane_io[next_il & 1] offset:off_col atIndex:4];
                [enc setBuffer:pf.buf_cur_f32         offset:off_cur atIndex:5];
                [enc setBytes:&uT      length:4 atIndex:6];
                [enc setBytes:&uStride length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        [enc endEncoding];
        if (fuse_next) {
            dispatch_semaphore_t sem = pf.sem_next_ready[tile_idx];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                (void)c;
                dispatch_semaphore_signal(sem);
            }];
        }
        [cb commit];
        pf.last_combine_cb = cb;
        }
    });
}

void q4h_ane_pf_head_mix(q4h_engine_t *eng, int ane_stride, void *ane_h1_fp16) {
    q4h_ane_pf_sync_all(eng);
    auto &pf = g_ane_pf.at(eng);
    const float *last_h = (const float *)pf.buf_res_hc.contents + (size_t)(pf.n_tokens - 1) * Q4_HC_DIM;
    memcpy(eng->buf_res_hc.contents, last_h, Q4_HC_DIM * sizeof(float));
    q4h_head_mix_to_ane(eng, 1, true, ane_stride, ane_h1_fp16);
}

void q4h_ane_pf_mtp_prep_block_and_hc_mix(q4h_engine_t *eng, const int32_t *tokens, int t_off, int T, bool use_pending_t0, int ane_stride, void *ane_cur_fp16) {
    q4h_ane_pf_sync_all(eng);
    auto &pf = g_ane_pf.at(eng);
    const float *all_h = (const float *)pf.buf_res_hc.contents;
    if (use_pending_t0) {
        if (t_off == 0) {
            if (T > 1) memcpy(eng->saved_trunk_h.data(), all_h, (size_t)(T - 1) * Q4_HC_DIM * sizeof(float));
        } else {
            memcpy(eng->pending_h.data(), all_h + (size_t)(t_off - 1) * Q4_HC_DIM, Q4_HC_DIM * sizeof(float));
            if (T > 1) memcpy(eng->saved_trunk_h.data(), all_h + (size_t)t_off * Q4_HC_DIM, (size_t)(T - 1) * Q4_HC_DIM * sizeof(float));
        }
    } else {
        memcpy(eng->saved_trunk_h.data(), all_h + (size_t)t_off * Q4_HC_DIM, (size_t)T * Q4_HC_DIM * sizeof(float));
    }
    const uint16_t *pre_bf16 = !pf.tok_emb_bf16.empty() ? (pf.tok_emb_bf16.data() + (size_t)t_off * Q4_D) : nullptr;
    mtp_prep_batch_and_hc_mix_impl(eng, tokens, pre_bf16, T, use_pending_t0, ane_stride, ane_cur_fp16);
}

void q4h_ane_pf_end(q4h_engine_t *eng) {
    double t0 = CFAbsoluteTimeGetCurrent();
    auto it = g_ane_pf.find(eng);
    if (it == g_ane_pf.end()) return;

    q4h_ane_pf_sync_all(eng);
    double io_ms   = it->second.ms_io_wait;
    double moe_ms  = it->second.us_moe_gpu.load(std::memory_order_relaxed) / 1000.0;
    double wffn_ms = it->second.ms_wait_ffn;
    double wnxt_ms = it->second.ms_wait_next;
    bool borrowed  = it->second.pf_borrowed_slru;
    size_t bstart  = it->second.slru_borrow_start;
    size_t blen    = it->second.slru_borrow_len;

    @autoreleasepool {
        auto &pf = it->second;
        for (int g = 0; g < Q4_PF_GRP_BUFS; g++) {
            if (pf.grp_cb[g]) { [pf.grp_cb[g] waitUntilCompleted]; pf.grp_cb[g] = nil; }
        }
        if (pf.buf_res_hc && pf.n_tokens > 0) {
            const float *last_h = (const float *)pf.buf_res_hc.contents + (size_t)(pf.n_tokens - 1) * Q4_HC_DIM;
            memcpy(eng->pending_h.data(), last_h, Q4_HC_DIM * sizeof(float));
        }
        for (int i = 0; i < 2; i++) {
            if (pf.pf_slots[i].grp) dispatch_group_wait(pf.pf_slots[i].grp, DISPATCH_TIME_FOREVER);
            pf.pf_slots[i].buf = nil;
        }
        pf.ffn_queue = nil;
        pf.moe_queue = nil;
        pf.ffn_q = nil;
        pf.gpu_q = nil;
        g_ane_pf.erase(it);
    }
    if (borrowed && blen > 0 && eng->slru_mem != nullptr) {
        ::madvise((uint8_t *)eng->slru_mem + bstart, blen, MADV_DONTNEED);
    }
    q4h_post_prefill_trim(eng);
    printf("[q4h_ane_pf] end | moe_io_wait=%.1f ms moe_nax_gpu=%.1f ms qsa_gpu=%.1f ms qsa_wall=%.1f ms (n=%llu nax=%d) wait_ffn=%.1f ms wait_next=%.1f ms release=%.1f ms avail_post=%.0f MiB\n",
           io_ms, moe_ms, eng->qsa_pf_gpu_ms, eng->qsa_pf_wall_ms, (unsigned long long)eng->qsa_pf_calls, (int)eng->qsa_has_nax,
           wffn_ms, wnxt_ms, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0,
           m4_avail_memory_bytes() / (1024.0 * 1024.0));
    fflush(stdout);
}

} // extern "C"
