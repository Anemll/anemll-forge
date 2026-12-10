// ============================================================================
// Standalone Zero-llama.cpp Metal 4 Full-Decode Engine for Qwen4-35B-A3B (V2)
// Included at the bottom of qwen4_m6_hybrid_engine.mm
//   - Zero-footprint mmap(PROT_READ) of dense weights (0 MB dirty RAM -> unlocks 4.8-5.0 GB MoE cache!)
//   - 3x concurrent NVMe QD (gate/up/down parallel dispatch_apply)
//   - 16-row/TG 8KB-SRAM shX tiled dense_mm (post-dot dl/nml)
//   - Register-resident single-load/single-store GDN recurrence & 0.4ms rollback
//   - 8Q-per-1KV shared-SRAM FlashAttention + fused sigmoid gate
//   - 0.15ms K/V-only blk.40 MTP catch-up + Q5_K 98K draft / 248K lossless verify LM Head
// ============================================================================

static constexpr int M4_MAX_T          = 128;
static constexpr int M4_MAX_VERIFY_T   = 8;
static constexpr int M4_DRAFT_VOCAB    = 73728;
static constexpr int M4_FULL_VOCAB     = 248320;
static constexpr int M4_N_GDN          = 30;
static constexpr int M4_N_QSA          = 11; // 10 trunk + 1 MTP (blk.40)

struct PleArgsHost {
    uint32_t T;
    uint32_t save_snap;
    uint32_t n_keep;
};

struct M4MmaEntry {
    id<MTLComputePipelineState> pso = nil;
    int nsg = 8;
};

struct DenseMMArgsHost {
    uint64_t w_off;
    uint32_t K;
    uint32_t N;
    uint32_t T;
    float    alpha;
    uint32_t nsg;
    uint32_t row_bytes;
};

struct GdnArgsHost {
    uint32_t T;
    uint32_t layer_gdn_idx;
    uint32_t save_rollback;
    uint32_t n_keep;
};

struct QsaFullArgsHost {
    uint32_t pos_start;
    uint32_t T;
    uint32_t max_ctx;
};

struct M4TensorRef {
    uint64_t off     = 0;
    uint32_t type    = Q4_TYPE_F32;
    uint32_t K       = 0;
    uint32_t N       = 0;
    uint16_t buf_idx = 0;
    bool     valid   = false;
};

struct M4LayerWeights {
    bool is_qsa = false;
    int  gdn_idx = -1; // 0..29
    int  qsa_idx = -1; // 0..10
    // GDN
    M4TensorRef attn_qkv_gate;
    M4TensorRef ssm_beta_alpha;
    M4TensorRef ssm_conv1d;
    M4TensorRef ssm_a;
    M4TensorRef ssm_dt;
    M4TensorRef ssm_norm;
    M4TensorRef ssm_out;
    // QSA
    M4TensorRef attn_q;
    M4TensorRef attn_k;
    M4TensorRef attn_v;
    M4TensorRef attn_q_norm;
    M4TensorRef attn_k_norm;
    M4TensorRef attn_output;
    // ShExp
    M4TensorRef sh_gate;
    M4TensorRef sh_up;
    M4TensorRef sh_down;
    M4TensorRef sh_gate_inp;
};

struct q4_m4_state {
    int max_ctx = 4096;
    int pos = 0;
    int gdn_ping = 0;

    // Zero-footprint mmap(PROT_READ) dense weight views (0 MB dirty phys_footprint on iOS!)
    int                        gguf_mmap_fd   = -1;
    void                      *gguf_mmap_ptr  = nullptr;
    size_t                     gguf_mmap_size = 0;
    int                        mtp_mmap_fd    = -1;
    void                      *mtp_mmap_ptr   = nullptr;
    size_t                     mtp_mmap_size  = 0;
    std::vector<id<MTLBuffer>> dense_bufs;
    std::vector<void *>        fallback_allocs; // only populated if NoCopy fails

    M4LayerWeights layers[Q4_N_LAYER];
    M4TensorRef    lm_head;

    // Pipelines from kQ4DenseMetalSource (V6: FC-specialized MMA cache + T=1 matvec + GPU PLE!)
    id<MTLLibrary>                          mma_lib = nil;
    std::unordered_map<uint64_t, M4MmaEntry> mma_cache;
    id<MTLComputePipelineState> pso_mv_t1[32]       = {};
    id<MTLComputePipelineState> pso_mm_f32          = nil;
    id<MTLComputePipelineState> pso_mhc_down_t1     = nil;
    id<MTLComputePipelineState> pso_mhc_up_t1       = nil;
    id<MTLComputePipelineState> pso_mhc_down_mma[2] = {};
    id<MTLComputePipelineState> pso_mhc_up_mma[2]   = {};
    id<MTLComputePipelineState> pso_ple_norm_gate   = nil;
    id<MTLComputePipelineState> pso_ple_conv_add    = nil;
    id<MTLComputePipelineState> pso_ple_hist_rb     = nil;
    id<MTLComputePipelineState> pso_shexp_swiglu    = nil;
    id<MTLComputePipelineState> pso_shexp_gate      = nil;
    id<MTLComputePipelineState> pso_comb_moe_sh     = nil;
    id<MTLComputePipelineState> pso_comb_single     = nil;
    id<MTLComputePipelineState> pso_fp16_to_f32     = nil;
    id<MTLComputePipelineState> pso_gdn_conv        = nil;
    id<MTLComputePipelineState> pso_gdn_save_qkv    = nil;
    id<MTLComputePipelineState> pso_gdn_conv_rb     = nil;
    id<MTLComputePipelineState> pso_gdn_recur       = nil;
    id<MTLComputePipelineState> pso_gdn_norm_gate   = nil;
    id<MTLComputePipelineState> pso_gdn_rec_rb      = nil;
    id<MTLComputePipelineState> pso_qsa_prep_q      = nil;
    id<MTLComputePipelineState> pso_qsa_prep_kv     = nil;
    id<MTLComputePipelineState> pso_qsa_attend      = nil;
    id<MTLComputePipelineState> pso_argmax_s1       = nil;
    id<MTLComputePipelineState> pso_argmax_s2       = nil;

    // GDN persistent & rollback states (30 layers)
    id<MTLBuffer> gdn_conv_state[M4_N_GDN] = {};
    id<MTLBuffer> gdn_conv_bak[M4_N_GDN]   = {};
    id<MTLBuffer> gdn_qkv_saved[M4_N_GDN]  = {};
    id<MTLBuffer> gdn_rec_state[2][M4_N_GDN] = {};
    id<MTLBuffer> gdn_step_kvbg[M4_N_GDN]  = {};

    // QSA KV caches (10 trunk + 1 MTP blk.40)
    id<MTLBuffer> qsa_k[M4_N_QSA] = {};
    id<MTLBuffer> qsa_v[M4_N_QSA] = {};

    // Scratch buffers
    id<MTLBuffer> buf_dummy_ane = nil; // [2048, M4_MAX_T] fp16
    id<MTLBuffer> buf_qkvz      = nil; // [M4_MAX_T, 12288] f32
    id<MTLBuffer> buf_ba        = nil; // [M4_MAX_T, 64] f32
    id<MTLBuffer> buf_conv_out  = nil; // [M4_MAX_T, 8192] f32
    id<MTLBuffer> buf_gdn_out   = nil; // [M4_MAX_T, 4096] f32
    id<MTLBuffer> buf_q_full    = nil; // [M4_MAX_T, 8192] f32
    id<MTLBuffer> buf_k_in      = nil; // [M4_MAX_T, 512] f32
    id<MTLBuffer> buf_v_in      = nil; // [M4_MAX_T, 512] f32
    id<MTLBuffer> buf_q_fp16    = nil; // [M4_MAX_T, 4096] f16
    id<MTLBuffer> buf_q_gate    = nil; // [M4_MAX_T, 4096] f32
    id<MTLBuffer> buf_attn_out  = nil; // [M4_MAX_T, 2048] f32
    id<MTLBuffer> buf_sh_g      = nil; // [M4_MAX_T, 512] f32
    id<MTLBuffer> buf_sh_u      = nil; // [M4_MAX_T, 512] f32
    id<MTLBuffer> buf_sh_act    = nil; // [M4_MAX_T, 512] f32
    id<MTLBuffer> buf_sh_out    = nil; // [M4_MAX_T, 2048] f32
    id<MTLBuffer> buf_head_f16  = nil; // [2048, M4_MAX_VERIFY_T] fp16
    id<MTLBuffer> buf_head_f32  = nil; // [M4_MAX_VERIFY_T, 2048] f32
    id<MTLBuffer> buf_logits    = nil; // [M4_MAX_VERIFY_T, 248320] f32
    id<MTLBuffer> buf_am_val    = nil; // [M4_MAX_VERIFY_T, 256] f32
    id<MTLBuffer> buf_am_idx    = nil; // [M4_MAX_VERIFY_T, 256] i32
    id<MTLBuffer> buf_am_out    = nil; // [M4_MAX_VERIFY_T] i32
    id<MTLBuffer> buf_ple_gated = nil; // [M4_MAX_T, 8192] f32
    id<MTLBuffer> buf_ple_normed= nil; // [M4_MAX_T, 8192] f32
    id<MTLBuffer> buf_ple_hist  = nil; // [9, 8192] f32
    id<MTLBuffer> buf_ple_snap  = nil; // [17, 8192] f32
    id<MTLBuffer> buf_miss_scratch = nil; // lazily allocated 16-slot streaming miss buffer for zero-thrash prefill!
    size_t        miss_scratch_slot_bytes = 0;

    id<MTLCommandBuffer> pending_shexp_cb = nil;
    id<MTLCommandBuffer> pending_moe_cb   = nil;

    q4h_m4_stats_t stats = {};
};

static const char *m4_qt_tag(uint32_t qt) {
    switch (qt) {
        case Q4_TYPE_F16:    return "f16";
        case Q4_TYPE_Q4_K:   return "q4_K";
        case Q4_TYPE_Q5_K:   return "q5_K";
        case Q4_TYPE_Q6_K:   return "q6_K";
        case Q4_TYPE_Q8_0:   return "q8_0";
        case Q4_TYPE_IQ4_XS: return "iq4_xs";
        case Q4_TYPE_BF16:   return "bf16";
        default:             return nullptr;
    }
}

static M4MmaEntry m4_get_mma_pso(q4_m4_state *s, id<MTLDevice> dev, uint32_t qt, int nt, int rt, int req_nsg, uint32_t K) {
    int nt_idx = (nt == 4) ? 2 : ((nt == 2) ? 1 : 0);
    int rt_idx = (rt == 4) ? 2 : ((rt == 2) ? 1 : 0);
    uint64_t key = ((uint64_t)qt << 40) | ((uint64_t)nt_idx << 36) | ((uint64_t)rt_idx << 32) | ((uint64_t)req_nsg << 24) | (uint64_t)K;
    auto it = s->mma_cache.find(key);
    if (it != s->mma_cache.end()) return it->second;

    const char *tag = m4_qt_tag(qt);
    char kname[64];
    snprintf(kname, sizeof(kname), "q4_mma_%s_nt%d_rt%d", tag, nt, rt);
    NSString *nsName = [NSString stringWithUTF8String:kname];

    int nsg = req_nsg;
    id<MTLComputePipelineState> pso = nil;
    while (nsg >= 1) {
        MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
        int16_t fc_nsg = (int16_t)nsg;
        int32_t fc_k   = (int32_t)K;
        [fcv setConstantValue:&fc_nsg type:MTLDataTypeShort atIndex:0];
        [fcv setConstantValue:&fc_k   type:MTLDataTypeInt   atIndex:1];
        NSError *err = nil;
        id<MTLFunction> fn = [s->mma_lib newFunctionWithName:nsName constantValues:fcv error:&err];
        if (!fn) {
            fprintf(stderr, "[q4h_m4] FATAL: FC function %s (nsg=%d, K=%u) failed: %s\n",
                    kname, nsg, K, err ? err.localizedDescription.UTF8String : "");
            break;
        }
        pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "[q4h_m4] FATAL: FC PSO %s (nsg=%d, K=%u) failed: %s\n",
                    kname, nsg, K, err ? err.localizedDescription.UTF8String : "");
            break;
        }
        if (nsg == 1 || (int)pso.maxTotalThreadsPerThreadgroup >= nsg * 32) break;
        nsg >>= 1;
    }
    M4MmaEntry entry{ pso, nsg };
    s->mma_cache[key] = entry;
    return entry;
}

static inline void m4_encode_raw_mm(
        id<MTLComputeCommandEncoder> enc,
        q4_m4_state *s,
        id<MTLDevice> dev,
        uint32_t qt,
        id<MTLBuffer> buf_w, uint64_t w_off,
        uint32_t K, uint32_t N_use,
        id<MTLBuffer> buf_x, size_t x_off,
        id<MTLBuffer> buf_y, size_t y_off,
        int T,
        float alpha = 1.0f) {
    uint32_t rbytes = (uint32_t)q4_row_size(qt, K);

    [enc setBuffer:buf_w offset:0     atIndex:0];
    [enc setBuffer:buf_x offset:x_off atIndex:1];
    [enc setBuffer:buf_y offset:y_off atIndex:2];

    if (qt == Q4_TYPE_F32) {
        DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, 4u, rbytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setComputePipelineState:s->pso_mm_f32];
        [enc dispatchThreadgroups:MTLSizeMake((N_use + 7) / 8, (uint32_t)T, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }

    if (T == 1) {
        DenseMMArgsHost a = { w_off, K, N_use, 1u, alpha, 2u, rbytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setComputePipelineState:s->pso_mv_t1[qt]];
        if (qt == Q4_TYPE_Q5_K || qt == Q4_TYPE_Q4_K) {
            [enc dispatchThreadgroups:MTLSizeMake((N_use + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((N_use + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        return;
    }

    // T >= 2: Function-constant specialized Apple GPU hardware simdgroup MMA (RT=1 for T<=8, RT=2 for T>8 — ZERO reg spill!)
    int rt = (T > 8) ? 2 : 1;
    int k_step = (qt == Q4_TYPE_Q8_0 || qt == Q4_TYPE_IQ4_XS || qt == Q4_TYPE_F16) ? 32 : 64;
    int n_steps = (int)(K / (uint32_t)k_step);
    int req_nsg = (N_use <= 64) ? 32 : (N_use <= 6144 ? 16 : 8);
    while (req_nsg > 1 && req_nsg > n_steps) req_nsg >>= 1;

    int nt_smem = 16384 / (req_nsg * rt * 256);
    int nt_rows = (int)(N_use / (128 * 8));
    int nt = 4;
    while (nt > 1 && (nt > nt_smem || nt > nt_rows)) nt >>= 1;

    M4MmaEntry me = m4_get_mma_pso(s, dev, qt, nt, rt, req_nsg, K);
    size_t smem = (size_t)me.nsg * (size_t)nt * (size_t)rt * 64 * sizeof(float);
    DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, (uint32_t)me.nsg, rbytes };
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setThreadgroupMemoryLength:smem atIndex:0];
    [enc setComputePipelineState:me.pso];
    uint32_t rows0 = (uint32_t)(8 * nt);
    uint32_t rows1 = (uint32_t)(8 * rt);
    [enc dispatchThreadgroups:MTLSizeMake((N_use + rows0 - 1) / rows0, ((uint32_t)T + rows1 - 1) / rows1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)me.nsg, 1)];
}

static inline void m4_encode_dense_mm(
        id<MTLComputeCommandEncoder> enc,
        q4_m4_state *s,
        id<MTLDevice> dev,
        const M4TensorRef &ref,
        id<MTLBuffer> buf_x, size_t x_off,
        id<MTLBuffer> buf_y, size_t y_off,
        int T,
        uint32_t override_N = 0,
        float alpha = 1.0f) {
    uint32_t N_use = override_N ? override_N : ref.N;
    m4_encode_raw_mm(enc, s, dev, ref.type, s->dense_bufs[ref.buf_idx], ref.off,
                     ref.K, N_use, buf_x, x_off, buf_y, y_off, T, alpha);
}

static inline void m4_encode_hc_mix(
        q4h_engine_t *eng,
        const q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, bool is_ffn, int T) {
    const char *kind = is_ffn ? "ffn" : "attn";
    char kn[64], kd[64], ku[64];
    snprintf(kn, sizeof(kn), "blk.%d.hc_%s_norm.weight", il, kind);
    snprintf(kd, sizeof(kd), "blk.%d.hc_%s_down_inject.weight", il, kind);
    snprintf(ku, sizeof(ku), "blk.%d.hc_%s_up.weight", il, kind);
    const auto &sn = eng->small_map.at(kn);
    const auto &sd = eng->small_map.at(kd);
    const auto &su = eng->small_map.at(ku);
    const auto &ep = g_extra_psos.at(eng);

    uint32_t uT = (uint32_t)T;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);

    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:1];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:2];
    [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject     offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (T == 1) {
        [enc setComputePipelineState:s->pso_mhc_down_t1];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject     offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:s->pso_mhc_up_t1];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
        [enc setBuffer:eng->buf_cur_f32    offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        int rt = (T > 8) ? 2 : 1;
        int rt_idx = rt - 1;
        uint32_t rows1 = (uint32_t)(8 * rt);
        uint32_t gy = (uT + rows1 - 1) / rows1;

        [enc setComputePipelineState:s->pso_mhc_down_mma[rt_idx]];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject     offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];

        [enc setComputePipelineState:s->pso_mhc_up_mma[rt_idx]];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
        [enc setBuffer:eng->buf_cur_f32    offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
}

static inline void m4_encode_router(
        q4h_engine_t *eng,
        id<MTLComputeCommandEncoder> enc,
        int il, int T) {
    char kr[64];
    snprintf(kr, sizeof(kr), "blk.%d.ffn_gate_inp.weight", il);
    const auto &sr = eng->small_map.at(kr);
    const auto &ep = g_extra_psos.at(eng);
    uint32_t uT = (uint32_t)T;

    if (T >= 16) {
        [enc setComputePipelineState:ep.pso_router_mma];
        [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small         offset:sr.offset atIndex:1];
        [enc setBuffer:eng->buf_router_logits offset:0 atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256 / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ep.pso_router_vec];
        [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small         offset:sr.offset atIndex:1];
        [enc setBuffer:eng->buf_router_logits offset:0 atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc setComputePipelineState:ep.pso_router_topk];
    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:0];
    [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:1];
    [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static inline void m4_encode_shexp(
        q4h_engine_t *eng,
        q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, int T) {
    const auto &L = s->layers[il];
    m4_encode_dense_mm(enc, s, eng->dev, L.sh_gate, eng->buf_cur_f32, 0, s->buf_sh_g, 0, T);
    m4_encode_dense_mm(enc, s, eng->dev, L.sh_up,   eng->buf_cur_f32, 0, s->buf_sh_u, 0, T);

    uint32_t uN = (uint32_t)(T * Q4_FF);
    [enc setComputePipelineState:s->pso_shexp_swiglu];
    [enc setBuffer:s->buf_sh_g   offset:0 atIndex:0];
    [enc setBuffer:s->buf_sh_u   offset:0 atIndex:1];
    [enc setBuffer:s->buf_sh_act offset:0 atIndex:2];
    [enc setBytes:&uN length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(uN, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, T);

    uint32_t uT = (uint32_t)T;
    [enc setComputePipelineState:s->pso_shexp_gate];
    [enc setBuffer:eng->buf_cur_f32                   offset:0 atIndex:0];
    [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
    [enc setBuffer:s->buf_sh_out                      offset:0 atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void m4_encode_moe_grouped_slice(
        q4h_engine_t *eng,
        id<MTLComputeCommandEncoder> enc,
        int il, int T,
        id<MTLBuffer> slab_buf,
        const MoeArgsHost &args,
        uint32_t grp_start,
        uint32_t n_grp,
        bool use_grp8,
        bool do_reduce,
        size_t cur_off = 0,
        size_t wts_off = 0,
        size_t out_off = 0) {
    const auto &L = eng->layers[il];
    if (n_grp > 0) {
        MoeArgsHost a = args;
        a.n_active = n_grp;
        size_t s_off = (size_t)grp_start * sizeof(int32_t);
        size_t o_off = (size_t)grp_start * sizeof(uint32_t);

        [enc setComputePipelineState:(use_grp8 ? eng->pso_moe_gu_grp8[L.gate_type] : eng->pso_moe_gu_grp[L.gate_type])];
        [enc setBuffer:slab_buf               offset:0       atIndex:0];
        [enc setBuffer:eng->buf_cur_f32       offset:cur_off atIndex:1];
        [enc setBuffer:eng->buf_moe_grp_slots offset:s_off   atIndex:2];
        [enc setBuffer:eng->buf_moe_grp_offs  offset:o_off   atIndex:3];
        [enc setBuffer:eng->buf_moe_grp_tk    offset:0       atIndex:4];
        [enc setBuffer:eng->buf_moe_act       offset:0       atIndex:5];
        [enc setBytes:&a length:sizeof(a) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, (NSUInteger)n_grp, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:(use_grp8 ? eng->pso_moe_down_grp8[L.down_type] : eng->pso_moe_down_grp[L.down_type])];
        [enc setBuffer:slab_buf               offset:0       atIndex:0];
        [enc setBuffer:eng->buf_moe_act       offset:0       atIndex:1];
        [enc setBuffer:eng->buf_r_wts         offset:wts_off atIndex:2];
        [enc setBuffer:eng->buf_moe_grp_slots offset:s_off   atIndex:3];
        [enc setBuffer:eng->buf_moe_grp_offs  offset:o_off   atIndex:4];
        [enc setBuffer:eng->buf_moe_grp_tk    offset:0       atIndex:5];
        [enc setBuffer:eng->buf_moe_down_tmp  offset:0       atIndex:6];
        [enc setBytes:&a length:sizeof(a) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(use_grp8 ? (Q4_D / 128) : (Q4_D / 64), (NSUInteger)n_grp, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    if (do_reduce) {
        uint32_t uT = (uint32_t)T;
        [enc setComputePipelineState:eng->pso_moe_reduce8];
        [enc setBuffer:eng->buf_moe_down_tmp offset:0       atIndex:0];
        [enc setBuffer:eng->buf_moe_out      offset:out_off atIndex:1];
        [enc setBytes:&uT length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1)
       threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

static inline void m4_encode_moe(
        q4h_engine_t *eng,
        id<MTLComputeCommandEncoder> enc,
        int il, int T,
        id<MTLBuffer> slab_buf,
        id<MTLBuffer> ids_buf,
        const MoeArgsHost &args,
        bool use_grouped, bool use_grp8) {
    const auto &L = eng->layers[il];
    if (use_grouped) {
        m4_encode_moe_grouped_slice(eng, enc, il, T, slab_buf, args, 0, args.n_active, use_grp8, true);
    } else {
        [enc setComputePipelineState:eng->pso_moe_gu[L.gate_type]];
        [enc setBuffer:slab_buf         offset:0 atIndex:0];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
        [enc setBuffer:ids_buf          offset:0 atIndex:2];
        [enc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, (NSUInteger)T)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:eng->pso_moe_down[L.down_type]];
        [enc setBuffer:slab_buf         offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
        [enc setBuffer:ids_buf          offset:0 atIndex:2];
        [enc setBuffer:eng->buf_r_wts   offset:0 atIndex:3];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1)
            threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
    }
}

static void m4_collect_pending_gpu_times(q4_m4_state *s) {
    if (s->pending_shexp_cb) {
        if (s->pending_shexp_cb.GPUEndTime > s->pending_shexp_cb.GPUStartTime) {
            s->stats.ms_shexp += (s->pending_shexp_cb.GPUEndTime - s->pending_shexp_cb.GPUStartTime) * 1000.0;
        }
        s->pending_shexp_cb = nil;
    }
    if (s->pending_moe_cb) {
        if (s->pending_moe_cb.GPUEndTime > s->pending_moe_cb.GPUStartTime) {
            s->stats.ms_moe_gpu += (s->pending_moe_cb.GPUEndTime - s->pending_moe_cb.GPUStartTime) * 1000.0;
        }
        s->pending_moe_cb = nil;
    }
}

static void m4_run_ffn_shexp_and_moe_async(q4h_engine_t *eng, q4_m4_state *s, int il, int T) {
    const bool is_mtp = (il == 40);
    const auto &L = eng->layers[il];
    uint8_t *slab_mem = (is_mtp ? (uint8_t *)eng->mtp_slru_mem : (uint8_t *)eng->slru_mem) + L.slab_byte_off;
    id<MTLBuffer> slab_buf = is_mtp ? eng->buf_mtp_slru : eng->buf_slru;
    layer_class_lru &lru = eng->layer_lru[il];
    const int    n_pool_slots  = lru.n_slots;
    const size_t slot_bytes    = L.slot_bytes;
    const size_t slot_off_gate = L.slot_off_gate;
    const size_t slot_off_up   = L.slot_off_up;
    const size_t slot_off_down = L.slot_off_down;

    const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents;
    id<MTLBuffer> ids_buf = eng->buf_r_ids;

    struct miss_job { int exp_id; int slot; };
    int n_misses = 0;
    miss_job misses[Q4_N_EXP];
    bool slot_is_miss[Q4_N_EXP] = {};

    // Zero-Thrash Streaming Prefill MoE for large T (T >= 16):
    //   1. Runs ShExp + ALL SLRU-cached HIT experts in ONE grp8 pass directly from buf_slru (ZERO evictions!)
    //   2. Fills any remaining empty SLRU slots (cold start) once without evicting anything
    //   3. Streams remaining MISS experts in 16-expert batches through a tiny ~18 MiB scratch buffer,
    //      processing ALL tokens in the 128-token chunk that use each expert -> EVERY expert read AT MOST ONCE
    //      per 128 tokens, ZERO SLRU cache pollution / thrashing!
    if (!eng->all_experts_resident && T >= 16) {
        uint16_t exp_cnt[Q4_N_EXP] = {};
        int n_uniq = 0;
        for (int i = 0; i < T * Q4_TOP_K; i++) {
            int e = r_ids[i];
            if (exp_cnt[e] == 0) n_uniq++;
            exp_cnt[e]++;
        }
        if (n_uniq > n_pool_slots) {
            int hit_exps[Q4_N_EXP], n_hit_e = 0;
            int cand_miss[Q4_N_EXP], n_cand_miss = 0;
            int fill_exps[Q4_N_EXP], fill_slots[Q4_N_EXP], n_fill_e = 0;
            int stream_exps[Q4_N_EXP], n_stream_e = 0;
            int exp_slru_slot[Q4_N_EXP];
            memset(exp_slru_slot, -1, sizeof(exp_slru_slot));

            // Exact llama-moe-cache.cpp CRF weighting: prefill = 1.0f (class 0), decode = 4.0f (class 2), clock += 1!
            const float crf_w = 1.0f;
            lru.pin_gen++;
            for (int e = 0; e < Q4_N_EXP; e++) {
                if (exp_cnt[e] == 0) continue;
                if (lru.slot_of[e] >= 0) {
                    lru.pinned[e] = lru.pin_gen;
                    bool dummy = false;
                    exp_slru_slot[e] = lru.acquire(e, crf_w, dummy);
                    hit_exps[n_hit_e++] = e;
                    eng->layer_hits[il]++;
                    if (!is_mtp) eng->stats.slru_hits++; else eng->stats.mtp_hits++;
                } else {
                    cand_miss[n_cand_miss++] = e;
                    eng->layer_misses[il]++;
                    if (!is_mtp) eng->stats.slru_misses++; else eng->stats.mtp_misses++;
                }
            }
            // Sort misses by descending frequency: admit hottest misses up to (n_pool_slots - n_hit_e) into SLRU (class 0),
            // and stream ONLY the low-frequency tail through buf_miss_scratch (zero self-eviction, hot decode experts stay protected!)
            std::sort(cand_miss, cand_miss + n_cand_miss, [&](int a, int b) { return exp_cnt[a] > exp_cnt[b]; });
            int max_admit = std::max(0, n_pool_slots - n_hit_e);
            for (int i = 0; i < n_cand_miss; i++) {
                int e = cand_miss[i];
                if (n_fill_e < max_admit && (lru.n_filled < n_pool_slots || exp_cnt[e] >= 2)) {
                    lru.pinned[e] = lru.pin_gen;
                    bool hit = false;
                    int sl = lru.acquire(e, crf_w, hit);
                    exp_slru_slot[e] = sl;
                    fill_exps[n_fill_e] = e;
                    fill_slots[n_fill_e] = sl;
                    n_fill_e++;
                } else {
                    stream_exps[n_stream_e++] = e;
                }
            }
            lru.end_batch(T);
            std::sort(stream_exps, stream_exps + n_stream_e);

            // Build per-expert pair index once for ALL T*8 pairs (super fast O(T*8) bucket sort!)
            uint32_t exp_head[Q4_N_EXP], exp_cur[Q4_N_EXP];
            uint16_t all_tk[M4_MAX_T * Q4_TOP_K];
            uint32_t run_all = 0;
            for (int e = 0; e < Q4_N_EXP; e++) {
                exp_head[e] = run_all;
                exp_cur[e]  = run_all;
                run_all += exp_cnt[e];
            }
            for (int t = 0; t < T; t++) {
                for (int k = 0; k < Q4_TOP_K; k++) {
                    int e = r_ids[t * Q4_TOP_K + k];
                    all_tk[exp_cur[e]++] = (uint16_t)((t << 3) | k);
                }
            }

            int32_t  *act_slots = (int32_t  *)eng->buf_moe_grp_slots.contents;
            uint32_t *pair_offs = (uint32_t *)eng->buf_moe_grp_offs.contents;
            uint16_t *pair_tk   = (uint16_t *)eng->buf_moe_grp_tk.contents;
            auto pack_groups = [&](const int *exps, const int *slots_override, int n_exps, uint32_t &out_ngrp, uint32_t &out_run) {
                uint32_t ng = 0, rr = 0;
                for (int i = 0; i < n_exps; i++) {
                    int e = exps[i];
                    int sl = slots_override ? slots_override[i] : exp_slru_slot[e];
                    uint32_t c = exp_cnt[e];
                    uint32_t src_off = exp_head[e];
                    memcpy(pair_tk + rr, all_tk + src_off, c * sizeof(uint16_t));
                    uint32_t off = rr;
                    while (c > 0) {
                        uint32_t take = (c > 8u) ? 8u : c;
                        act_slots[ng] = sl;
                        pair_offs[ng] = off;
                        off += take; c -= take; ng++;
                    }
                    rr = off;
                }
                pair_offs[ng] = rr;
                out_ngrp = ng;
                out_run  = rr;
            };

            const int fetch_fd = (is_mtp && eng->mtp_fd >= 0) ? eng->mtp_fd : eng->gguf_fd;
            const layer_exp_info Li = L;
            id<MTLCommandBuffer> prev_cb = nil;

            // Pass 0: ShExp + ALL SLRU HIT experts (async while CPU starts SSD reads!)
            uint32_t ng_hit = 0, run_hit = 0;
            pack_groups(hit_exps, nullptr, n_hit_e, ng_hit, run_hit);
            bool hit_is_last = (n_fill_e == 0 && n_stream_e == 0);
            MoeArgsHost a_slru = { (uint64_t)L.slab_byte_off, (uint64_t)slot_bytes, (uint64_t)slot_off_gate, (uint64_t)slot_off_up, (uint64_t)slot_off_down, (uint32_t)T, ng_hit };
            {
                id<MTLCommandBuffer> cb0 = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                m4_encode_shexp(eng, s, enc0, il, T);
                if (ng_hit > 0 || hit_is_last) {
                    m4_encode_moe_grouped_slice(eng, enc0, il, T, slab_buf, a_slru, 0, ng_hit, true, hit_is_last);
                }
                [enc0 endEncoding];
                [cb0 commit];
                prev_cb = cb0;
            }
            if (hit_is_last) {
                s->pending_shexp_cb = nil;
                s->pending_moe_cb   = prev_cb;
                return;
            }

            // Pass 1: Cold SLRU fills (no eviction!)
            if (n_fill_e > 0) {
                double t_io0 = CFAbsoluteTimeGetCurrent();
                const int *fe = fill_exps;
                const int *fs = fill_slots;
                dispatch_apply((size_t)n_fill_e * 3, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
                    size_t m = j / 3, p = j % 3;
                    int e = fe[m];
                    uint8_t *base = slab_mem + (size_t)fs[m] * Li.slot_bytes;
                    if (p == 0)      ::pread(fetch_fd, base + Li.slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
                    else if (p == 1) ::pread(fetch_fd, base + Li.slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
                    else             ::pread(fetch_fd, base + Li.slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
                });
                eng->stats.ssd_bytes_read += (uint64_t)n_fill_e * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes);
                double io_ms = (CFAbsoluteTimeGetCurrent() - t_io0) * 1000.0;
                eng->stats.ms_ssd_io += io_ms;
                s->stats.ms_moe_io   += io_ms;

                [prev_cb waitUntilCompleted];
                if (prev_cb.GPUEndTime > prev_cb.GPUStartTime) s->stats.ms_shexp += (prev_cb.GPUEndTime - prev_cb.GPUStartTime) * 1000.0;

                uint32_t ng_fill = 0, run_fill = 0;
                pack_groups(fill_exps, fill_slots, n_fill_e, ng_fill, run_fill);
                bool fill_is_last = (n_stream_e == 0);
                a_slru.n_active = ng_fill;
                id<MTLCommandBuffer> cb1 = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                m4_encode_moe_grouped_slice(eng, enc1, il, T, slab_buf, a_slru, 0, ng_fill, true, fill_is_last);
                [enc1 endEncoding];
                [cb1 commit];
                prev_cb = cb1;
                if (fill_is_last) {
                    s->pending_shexp_cb = nil;
                    s->pending_moe_cb   = prev_cb;
                    return;
                }
            }

            // Pass 2..M: Stream remaining misses in batches of 16 through buf_miss_scratch (ZERO SLRU eviction!)
            static constexpr int STREAM_BATCH = 16;
            if (!s->buf_miss_scratch || s->miss_scratch_slot_bytes < slot_bytes) {
                size_t max_sb = slot_bytes;
                for (int l = 0; l < 40; l++) max_sb = std::max(max_sb, eng->layers[l].slot_bytes);
                s->miss_scratch_slot_bytes = max_sb;
                s->buf_miss_scratch = [eng->dev newBufferWithLength:(size_t)STREAM_BATCH * max_sb options:MTLResourceStorageModeShared];
            }
            uint8_t *scratch_mem = (uint8_t *)s->buf_miss_scratch.contents;
            int local_slots[STREAM_BATCH];
            for (int k = 0; k < STREAM_BATCH; k++) local_slots[k] = k;

            for (int b0 = 0; b0 < n_stream_e; b0 += STREAM_BATCH) {
                int bn = std::min(STREAM_BATCH, n_stream_e - b0);
                bool is_last_batch = (b0 + bn == n_stream_e);

                // For b0 > 0, wait before overwriting buf_miss_scratch; for b0 == 0, overlap pread with Pass 0/1 GPU!
                if (b0 > 0) {
                    [prev_cb waitUntilCompleted];
                    if (prev_cb.GPUEndTime > prev_cb.GPUStartTime) s->stats.ms_moe_gpu += (prev_cb.GPUEndTime - prev_cb.GPUStartTime) * 1000.0;
                }

                double t_io0 = CFAbsoluteTimeGetCurrent();
                const int *se = stream_exps + b0;
                dispatch_apply((size_t)bn * 3, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
                    size_t m = j / 3, p = j % 3;
                    int e = se[m];
                    uint8_t *base = scratch_mem + m * Li.slot_bytes;
                    if (p == 0)      ::pread(fetch_fd, base + Li.slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
                    else if (p == 1) ::pread(fetch_fd, base + Li.slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
                    else             ::pread(fetch_fd, base + Li.slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
                });
                eng->stats.ssd_bytes_read += (uint64_t)bn * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes);
                double io_ms = (CFAbsoluteTimeGetCurrent() - t_io0) * 1000.0;
                eng->stats.ms_ssd_io += io_ms;
                s->stats.ms_moe_io   += io_ms;

                if (b0 == 0) {
                    [prev_cb waitUntilCompleted];
                    if (prev_cb.GPUEndTime > prev_cb.GPUStartTime) {
                        if (n_fill_e == 0) s->stats.ms_shexp   += (prev_cb.GPUEndTime - prev_cb.GPUStartTime) * 1000.0;
                        else               s->stats.ms_moe_gpu += (prev_cb.GPUEndTime - prev_cb.GPUStartTime) * 1000.0;
                    }
                }

                uint32_t ng_st = 0, run_st = 0;
                pack_groups(se, local_slots, bn, ng_st, run_st);
                MoeArgsHost a_st = { 0ULL, (uint64_t)slot_bytes, (uint64_t)slot_off_gate, (uint64_t)slot_off_up, (uint64_t)slot_off_down, (uint32_t)T, ng_st };
                id<MTLCommandBuffer> cbs = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> encs = [cbs computeCommandEncoder];
                m4_encode_moe_grouped_slice(eng, encs, il, T, s->buf_miss_scratch, a_st, 0, ng_st, true, is_last_batch);
                [encs endEncoding];
                [cbs commit];
                prev_cb = cbs;
            }
            s->pending_shexp_cb = nil;
            s->pending_moe_cb   = prev_cb;
            return;
        }
    }

    if (eng->all_experts_resident) {
        eng->layer_hits[il] += (uint64_t)T * Q4_TOP_K;
        if (!is_mtp) eng->stats.slru_hits += (uint64_t)T * Q4_TOP_K;
        else         eng->stats.mtp_hits  += (uint64_t)T * Q4_TOP_K;
    } else {
        ids_buf = eng->buf_moe_slot_ids;
        int32_t *slot_ids = (int32_t *)eng->buf_moe_slot_ids.contents;
        lru.begin_batch(T, r_ids);
        const float crf_w = (T > 8) ? 1.0f : 4.0f; // Exact llama-moe-cache.cpp: prefill=1.0 (class 0), decode=4.0 (class 2)!
        uint8_t seen_u[Q4_N_EXP] = {};
        int uniq_list[Q4_N_EXP], n_uniq = 0;
        for (int i = 0; i < T * Q4_TOP_K; i++) {
            int e = r_ids[i];
            if (!seen_u[e]) { seen_u[e] = 1; uniq_list[n_uniq++] = e; }
        }
        int exp_to_slot[Q4_N_EXP];
        memset(exp_to_slot, -1, sizeof(exp_to_slot));
        int miss_exps[Q4_N_EXP], n_miss_e = 0;

        // Exact llama-moe-cache.cpp 2-pass plan:
        // Pass 1: update CRF & promote ALL HITs BEFORE choosing any victims!
        for (int i = 0; i < n_uniq; i++) {
            int e = uniq_list[i];
            if (lru.slot_of[e] >= 0) {
                bool hit = false;
                exp_to_slot[e] = lru.acquire(e, crf_w, hit);
                eng->layer_hits[il]++;
                if (!is_mtp) eng->stats.slru_hits++; else eng->stats.mtp_hits++;
            } else {
                miss_exps[n_miss_e++] = e;
            }
        }
        // Pass 2: sort misses by ascending expert ID (sequential NVMe offsets!) & acquire victims
        std::sort(miss_exps, miss_exps + n_miss_e);
        for (int i = 0; i < n_miss_e; i++) {
            int e = miss_exps[i];
            bool hit = false;
            int slot = lru.acquire(e, crf_w, hit);
            eng->layer_misses[il]++;
            if (!is_mtp) eng->stats.slru_misses++; else eng->stats.mtp_misses++;
            exp_to_slot[e] = slot;
            misses[n_misses++] = miss_job{e, slot};
            slot_is_miss[slot] = true;
        }
        lru.end_batch(T);

        for (int i = 0; i < T * Q4_TOP_K; i++) {
            slot_ids[i] = exp_to_slot[r_ids[i]];
        }
    }

    // Build grouped active-expert schedule BEFORE SSD I/O, partitioned into [HIT groups | MISS groups]!
    // That lets GPU execute ShExp + ALL HIT MoE experts (~95% of layer work!) CONCURRENTLY with SSD pread of the 1-2 misses!
    const bool use_grouped = (T >= 4);
    const bool use_grp8    = (T >= 16);
    const uint32_t max_chk = use_grp8 ? 8u : 4u;
    uint32_t n_active = 0;
    uint32_t n_act_hit = 0;
    uint32_t n_act_miss = 0;
    if (use_grouped) {
        const int32_t *ids_src = (const int32_t *)ids_buf.contents;
        uint16_t cnt[Q4_N_EXP] = {};
        const int n_pairs = T * Q4_TOP_K;
        for (int i = 0; i < n_pairs; i++) cnt[ids_src[i]]++;
        int32_t  *act_slots = (int32_t  *)eng->buf_moe_grp_slots.contents;
        uint32_t *pair_offs = (uint32_t *)eng->buf_moe_grp_offs.contents;
        uint16_t *pair_tk   = (uint16_t *)eng->buf_moe_grp_tk.contents;
        uint32_t cur_off[Q4_N_EXP];
        uint32_t running = 0;

        auto emit_pass = [&](bool want_miss) {
            for (int sl = 0; sl < n_pool_slots; sl++) {
                uint32_t c = cnt[sl];
                if (c > 0 && slot_is_miss[sl] == want_miss) {
                    cur_off[sl] = running;
                    uint32_t off = running;
                    while (c > 0) {
                        uint32_t take = (c > max_chk) ? max_chk : c;
                        act_slots[n_active] = sl;
                        pair_offs[n_active] = off;
                        off += take;
                        c -= take;
                        n_active++;
                    }
                    running = off;
                }
            }
        };
        emit_pass(false);
        n_act_hit = n_active;
        emit_pass(true);
        n_act_miss = n_active - n_act_hit;
        pair_offs[n_active] = running;

        for (int t = 0; t < T; t++) {
            for (int k = 0; k < Q4_TOP_K; k++) {
                int sl = ids_src[t * Q4_TOP_K + k];
                pair_tk[cur_off[sl]++] = (uint16_t)((t << 3) | k);
            }
        }
    }

    MoeArgsHost args = {
        (uint64_t)L.slab_byte_off,
        (uint64_t)slot_bytes,
        (uint64_t)slot_off_gate,
        (uint64_t)slot_off_up,
        (uint64_t)slot_off_down,
        (uint32_t)T,
        n_active,
    };

    id<MTLCommandBuffer> sh_cb = nil;
    if (n_misses > 0) {
        // CB 1 (ASYNC): Run ShExp + ALL HIT MoE experts on GPU RIGHT NOW while CPU runs 3x-QD NVMe pread!
        sh_cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [sh_cb computeCommandEncoder];
        m4_encode_shexp(eng, s, enc, il, T);
        if (use_grouped && n_act_hit > 0) {
            m4_encode_moe_grouped_slice(eng, enc, il, T, slab_buf, args, 0, n_act_hit, use_grp8, false);
        }
        [enc endEncoding];
        [sh_cb commit];

        double t_io0 = CFAbsoluteTimeGetCurrent();
        int fetch_fd = (is_mtp && eng->mtp_fd >= 0) ? eng->mtp_fd : eng->gguf_fd;
        const layer_exp_info Li = L;
        const miss_job *mp = misses;
        dispatch_apply((size_t)n_misses * 3, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
            size_t m = j / 3;
            size_t p = j % 3;
            int e = mp[m].exp_id;
            uint8_t *base = slab_mem + (size_t)mp[m].slot * slot_bytes;
            if (p == 0) {
                ::pread(fetch_fd, base + slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
            } else if (p == 1) {
                ::pread(fetch_fd, base + slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
            } else {
                ::pread(fetch_fd, base + slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
            }
        });
        eng->stats.ssd_bytes_read += (uint64_t)n_misses * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes);
        double io_ms = (CFAbsoluteTimeGetCurrent() - t_io0) * 1000.0;
        eng->stats.ms_ssd_io += io_ms;
        s->stats.ms_moe_io   += io_ms;

        // CB 2 (ASYNC): Run ONLY the 1-2 newly fetched MISS experts + moe_reduce8!
        id<MTLCommandBuffer> moe_cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [moe_cb computeCommandEncoder];
        if (use_grouped) {
            m4_encode_moe_grouped_slice(eng, enc2, il, T, slab_buf, args, n_act_hit, n_act_miss, use_grp8, true);
        } else {
            m4_encode_moe(eng, enc2, il, T, slab_buf, ids_buf, args, false, false);
        }
        [enc2 endEncoding];
        [moe_cb commit];
        s->pending_shexp_cb = sh_cb;
        s->pending_moe_cb   = moe_cb;
    } else {
        // Hot 100%-hit path: fuse ShExp + MoE in ONE command buffer!
        id<MTLCommandBuffer> moe_cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [moe_cb computeCommandEncoder];
        m4_encode_shexp(eng, s, enc, il, T);
        m4_encode_moe(eng, enc, il, T, slab_buf, ids_buf, args, use_grouped, use_grp8);
        [enc endEncoding];
        [moe_cb commit];
        s->pending_shexp_cb = nil;
        s->pending_moe_cb   = moe_cb;
    }
}

static void m4_encode_head_and_argmax(
        q4h_engine_t *eng,
        q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int T, bool last_only, bool is_mtp, uint32_t vocab_limit) {
    const char *kn = is_mtp ? "blk.40.nextn.hc_head_norm.weight" : "output_hc_norm.weight";
    const char *kd = is_mtp ? "blk.40.nextn.hc_head_down.weight" : "output_hc_down.weight";
    const char *ku = is_mtp ? "blk.40.nextn.hc_head_up.weight"   : "output_hc_up.weight";
    const auto &sn = eng->small_map.at(kn);
    const auto &sd = eng->small_map.at(kd);
    const auto &su = eng->small_map.at(ku);
    const auto &ep = g_extra_psos.at(eng);

    int T_out = last_only ? 1 : T;
    uint32_t uT = (uint32_t)T;
    uint32_t uTOut = (uint32_t)T_out;
    uint32_t uStride = (uint32_t)M4_MAX_VERIFY_T;
    uint32_t uTOff = last_only ? (uint32_t)(T - 1) : 0;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);

    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:1];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:2];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject     offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ep.pso_down_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(256, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ep.pso_up_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
    [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
    [enc setBuffer:s->buf_head_f16     offset:0 atIndex:3];
    [enc setBytes:&uT length:4 atIndex:4];
    [enc setBytes:&uStride length:4 atIndex:5];
    [enc setBytes:&uTOff length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:s->pso_fp16_to_f32];
    [enc setBuffer:s->buf_head_f16 offset:0 atIndex:0];
    [enc setBuffer:s->buf_head_f32 offset:0 atIndex:1];
    [enc setBytes:&uTOut   length:4 atIndex:2];
    [enc setBytes:&uStride length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(Q4_D, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    m4_encode_dense_mm(enc, s, eng->dev, s->lm_head, s->buf_head_f32, 0, s->buf_logits, 0, T_out, vocab_limit);

    [enc setComputePipelineState:s->pso_argmax_s1];
    [enc setBuffer:s->buf_logits offset:0 atIndex:0];
    [enc setBuffer:s->buf_am_val offset:0 atIndex:1];
    [enc setBuffer:s->buf_am_idx offset:0 atIndex:2];
    [enc setBytes:&vocab_limit length:4 atIndex:3];
    [enc setBytes:&uTOut       length:4 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(256, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:s->pso_argmax_s2];
    [enc setBuffer:s->buf_am_val offset:0 atIndex:0];
    [enc setBuffer:s->buf_am_idx offset:0 atIndex:1];
    [enc setBuffer:s->buf_am_out offset:0 atIndex:2];
    [enc setBytes:&uTOut length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(uTOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void m4_forward_trunk(
        q4h_engine_t *eng, q4_m4_state *s,
        const int32_t *tokens, int T, int pos0,
        bool need_logits, bool last_only,
        bool save_trunk_h, bool save_gdn_rb,
        int32_t *out_toks) {
    double t_all0 = CFAbsoluteTimeGetCurrent();

    double t_ep0 = CFAbsoluteTimeGetCurrent();
    q4h_embed_and_ple_gather(eng, tokens, T);
    s->stats.ms_embed_ple += (CFAbsoluteTimeGetCurrent() - t_ep0) * 1000.0;

    uint32_t uT = (uint32_t)T;
    int rd_ping = s->gdn_ping;
    int wr_ping = 1 - rd_ping;

    for (int il = 0; il < 40; il++) {
        const auto &L = s->layers[il];

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (il == 0) {
            // Overlap PLE blk.1 key & value FP16 MMA projections right inside Layer 0 CB (ZERO extra wait!)
            const auto &si_val = eng->small_map.at("blk.1.ple_value.weight");
            const auto &si_key = eng->small_map.at("blk.1.ple_key.weight");
            m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, si_val.offset,
                             Q4_D, Q4_D, eng->buf_ple_emb, 0, eng->buf_ple_val, 0, T);
            m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, si_key.offset,
                             Q4_D, Q4_HC_DIM, eng->buf_ple_emb, 0, eng->buf_ple_key, 0, T);
        }

        if (il >= 1) {
            [enc setComputePipelineState:s->pso_comb_moe_sh];
            [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
            [enc setBuffer:s->buf_sh_out    offset:0 atIndex:2];
            [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        if (il == 1) {
            // 100% GPU-resident PLE blk.1 (norm + gate + dilated causal conv1d + residual add + snap)!
            const auto &si_nk   = eng->small_map.at("blk.1.ple_norm_key.weight");
            const auto &si_nq   = eng->small_map.at("blk.1.ple_norm_query.weight");
            const auto &si_nc   = eng->small_map.at("blk.1.ple_norm_conv.weight");
            const auto &si_conv = eng->small_map.at("blk.1.ple_conv1d.weight");

            [enc setComputePipelineState:s->pso_ple_norm_gate];
            [enc setBuffer:eng->buf_res_hc    offset:0            atIndex:0];
            [enc setBuffer:eng->buf_ple_val   offset:0            atIndex:1];
            [enc setBuffer:eng->buf_ple_key   offset:0            atIndex:2];
            [enc setBuffer:eng->buf_small     offset:si_nk.offset atIndex:3];
            [enc setBuffer:eng->buf_small     offset:si_nq.offset atIndex:4];
            [enc setBuffer:eng->buf_small     offset:si_nc.offset atIndex:5];
            [enc setBuffer:s->buf_ple_gated   offset:0            atIndex:6];
            [enc setBuffer:s->buf_ple_normed  offset:0            atIndex:7];
            [enc setBytes:&uT length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            PleArgsHost pa = { uT, (save_gdn_rb && T <= 8) ? 1u : 0u, 0u };
            [enc setComputePipelineState:s->pso_ple_conv_add];
            [enc setBuffer:eng->buf_res_hc    offset:0              atIndex:0];
            [enc setBuffer:s->buf_ple_gated   offset:0              atIndex:1];
            [enc setBuffer:s->buf_ple_normed  offset:0              atIndex:2];
            [enc setBuffer:eng->buf_small     offset:si_conv.offset atIndex:3];
            [enc setBuffer:s->buf_ple_hist    offset:0              atIndex:4];
            [enc setBuffer:s->buf_ple_snap    offset:0              atIndex:5];
            [enc setBytes:&pa length:sizeof(pa) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        m4_encode_hc_mix(eng, s, enc, il, false, T);

        if (!L.is_qsa) {
            int g = L.gdn_idx;
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_qkv_gate,  eng->buf_cur_f32, 0, s->buf_qkvz, 0, T);
            m4_encode_dense_mm(enc, s, eng->dev, L.ssm_beta_alpha, eng->buf_cur_f32, 0, s->buf_ba,   0, T);

            if (save_gdn_rb) {
                [enc setComputePipelineState:s->pso_gdn_save_qkv];
                [enc setBuffer:s->buf_qkvz         offset:0 atIndex:0];
                [enc setBuffer:s->gdn_qkv_saved[g] offset:0 atIndex:1];
                [enc setBytes:&uT length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            GdnArgsHost ga = { uT, (uint32_t)g, save_gdn_rb ? 1u : 0u, 0u };
            [enc setComputePipelineState:s->pso_gdn_conv];
            [enc setBuffer:s->buf_qkvz                             offset:0 atIndex:0];
            [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx]     offset:L.ssm_conv1d.off atIndex:1];
            [enc setBuffer:s->gdn_conv_state[g]                    offset:0 atIndex:2];
            [enc setBuffer:s->gdn_conv_bak[g]                      offset:0 atIndex:3];
            [enc setBuffer:s->buf_conv_out                         offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:s->pso_gdn_recur];
            [enc setBuffer:s->buf_conv_out                         offset:0 atIndex:0];
            [enc setBuffer:s->buf_qkvz                             offset:0 atIndex:1];
            [enc setBuffer:s->buf_ba                               offset:0 atIndex:2];
            [enc setBuffer:s->dense_bufs[L.ssm_a.buf_idx]          offset:L.ssm_a.off    atIndex:3];
            [enc setBuffer:s->dense_bufs[L.ssm_dt.buf_idx]         offset:L.ssm_dt.off   atIndex:4];
            [enc setBuffer:s->dense_bufs[L.ssm_norm.buf_idx]       offset:L.ssm_norm.off atIndex:5];
            [enc setBuffer:s->gdn_rec_state[rd_ping][g]            offset:0 atIndex:6];
            [enc setBuffer:s->gdn_rec_state[wr_ping][g]            offset:0 atIndex:7];
            [enc setBuffer:s->buf_gdn_out                          offset:0 atIndex:8];
            [enc setBuffer:s->gdn_step_kvbg[g]                     offset:0 atIndex:9];
            [enc setBytes:&ga length:sizeof(ga) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:s->pso_gdn_norm_gate];
            [enc setBuffer:s->buf_gdn_out                          offset:0 atIndex:0];
            [enc setBuffer:s->buf_qkvz                             offset:0 atIndex:1];
            [enc setBuffer:s->dense_bufs[L.ssm_norm.buf_idx]       offset:L.ssm_norm.off atIndex:2];
            [enc setBytes:&uT length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, uT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            m4_encode_dense_mm(enc, s, eng->dev, L.ssm_out, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
        } else {
            int q = L.qsa_idx;
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, T);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, T);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, T);

            QsaFullArgsHost qa = { (uint32_t)pos0, uT, (uint32_t)s->max_ctx };
            [enc setComputePipelineState:s->pso_qsa_prep_q];
            [enc setBuffer:s->buf_q_full                         offset:0 atIndex:0];
            [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx]  offset:L.attn_q_norm.off atIndex:1];
            [enc setBuffer:s->buf_q_fp16                         offset:0 atIndex:2];
            [enc setBuffer:s->buf_q_gate                         offset:0 atIndex:3];
            [enc setBytes:&qa length:sizeof(qa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:s->pso_qsa_prep_kv];
            [enc setBuffer:s->buf_k_in                           offset:0 atIndex:0];
            [enc setBuffer:s->buf_v_in                           offset:0 atIndex:1];
            [enc setBuffer:s->dense_bufs[L.attn_k_norm.buf_idx]  offset:L.attn_k_norm.off atIndex:2];
            [enc setBuffer:s->qsa_k[q]                           offset:0 atIndex:3];
            [enc setBuffer:s->qsa_v[q]                           offset:0 atIndex:4];
            [enc setBytes:&qa length:sizeof(qa) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:s->pso_qsa_attend];
            [enc setBuffer:s->buf_q_fp16  offset:0 atIndex:0];
            [enc setBuffer:s->qsa_k[q]    offset:0 atIndex:1];
            [enc setBuffer:s->qsa_v[q]    offset:0 atIndex:2];
            [enc setBuffer:s->buf_q_gate  offset:0 atIndex:3];
            [enc setBuffer:s->buf_gdn_out offset:0 atIndex:4];
            [enc setBytes:&qa length:sizeof(qa) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            m4_encode_dense_mm(enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
        }

        [enc setComputePipelineState:s->pso_comb_single];
        [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
        [enc setBuffer:s->buf_attn_out  offset:0 atIndex:1];
        [enc setBuffer:eng->buf_inject  offset:0 atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        m4_encode_hc_mix(eng, s, enc, il, true, T);
        m4_encode_router(eng, enc, il, T);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        m4_collect_pending_gpu_times(s);

        m4_run_ffn_shexp_and_moe_async(eng, s, il, T);
    }

    // Finalize layer 39 combine + optional LM Head + GPU Argmax in 1 CB!
    {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:s->pso_comb_moe_sh];
        [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
        [enc setBuffer:s->buf_sh_out    offset:0 atIndex:2];
        [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        if (need_logits) {
            m4_encode_head_and_argmax(eng, s, enc, T, last_only, false, M4_FULL_VOCAB);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        m4_collect_pending_gpu_times(s);
        if (need_logits) {
            if (cb.GPUEndTime > cb.GPUStartTime) {
                s->stats.ms_head += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            int T_out = last_only ? 1 : T;
            const int32_t *am = (const int32_t *)s->buf_am_out.contents;
            for (int i = 0; i < T_out; i++) out_toks[i] = am[i];
        }
    }

    if (save_trunk_h) {
        q4h_save_trunk_h(eng, T);
    }
    s->stats.ms_trunk += (CFAbsoluteTimeGetCurrent() - t_all0) * 1000.0;
}

static void m4_mtp_fill_eh_in_cpu(q4h_engine_t *eng, const int32_t *toks, int T, bool is_single, int h_src, int trunk_idx, bool use_pending_t0) {
    const uint8_t *sb = (const uint8_t *)eng->small_mmap;
    const auto &s_enorm = eng->small_map.at("blk.40.nextn.enorm.weight");
    const auto &s_hnorm = eng->small_map.at("blk.40.nextn.hnorm.weight");
    const float *w_enorm = (const float *)(sb + s_enorm.offset);
    const float *w_hnorm = (const float *)(sb + s_hnorm.offset);

    float *eh_in_all = (float *)eng->buf_mtp_eh_in.contents;
    const float *saved_h = eng->saved_trunk_h.data();
    const float *pend_h  = eng->pending_h.data();
    const float *mtp_h   = eng->saved_mtp_h.data();
    const uint16_t *tok_tbl = !eng->tok_embd_ram.empty() ? eng->tok_embd_ram.data() : eng->tok_embd_mmap;
    const uint64_t tok_off  = eng->tok_embd_info.file_off;
    const int      gguf_fd  = eng->gguf_fd;

    auto do_prep = ^(size_t t) {
        uint16_t row_buf[Q4_D];
        const uint16_t *bf16 = tok_tbl ? (tok_tbl + (size_t)toks[t] * Q4_D) : row_buf;
        if (!tok_tbl) {
            ::pread(gguf_fd, row_buf, Q4_D * sizeof(uint16_t), (off_t)(tok_off + (uint64_t)toks[t] * Q4_D * 2));
        }
        float e_f32[Q4_D];
        float sse = 0.0f;
        for (int d = 0; d < Q4_D; d++) {
            float v = bf16_to_f32(bf16[d]);
            e_f32[d] = v;
            sse += v * v;
        }
        float ie = 1.0f / sqrtf(sse / (float)Q4_D + Q4_EPS);
        for (int d = 0; d < Q4_D; d++) e_f32[d] *= ie * w_enorm[d];

        const float *h_ptr = pend_h;
        if (is_single) {
            if (h_src == 1)      h_ptr = saved_h + (size_t)trunk_idx * Q4_HC_DIM;
            else if (h_src == 2) h_ptr = mtp_h;
        } else {
            h_ptr = (use_pending_t0 && t == 0)
                ? pend_h
                : (saved_h + (size_t)(use_pending_t0 ? (t - 1) : t) * Q4_HC_DIM);
        }
        float ssh = 0.0f;
        for (int i = 0; i < Q4_HC_DIM; i++) ssh += h_ptr[i] * h_ptr[i];
        float ih = 1.0f / sqrtf(ssh / (float)Q4_HC_DIM + Q4_EPS);

        float *eh_in = eh_in_all + t * Q4_HC * (2 * Q4_D);
        for (int c = 0; c < Q4_HC; c++) {
            float *row = eh_in + (size_t)c * (2 * Q4_D);
            memcpy(row, e_f32, Q4_D * sizeof(float));
            for (int d = 0; d < Q4_D; d++) {
                int idx = c * Q4_D + d;
                row[Q4_D + d] = h_ptr[idx] * ih * w_hnorm[idx];
            }
        }
    };
    if (T == 1) do_prep(0);
    else        dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), do_prep);
}

static void m4_mtp_kv_catchup(q4h_engine_t *eng, q4_m4_state *s, const int32_t *toks, int T, int pos0, bool use_pending_t0) {
    if (T <= 0) return;
    double t0 = CFAbsoluteTimeGetCurrent();
    m4_mtp_fill_eh_in_cpu(eng, toks, T, false, 0, 0, use_pending_t0);

    const auto &L = s->layers[40];
    const auto &ep = g_extra_psos.at(eng);
    const auto &s_eh = eng->small_map.at("blk.40.nextn.eh_proj.weight");
    int q = L.qsa_idx;
    uint32_t uT = (uint32_t)T;
    QsaFullArgsHost qa = { (uint32_t)pos0, uT, (uint32_t)s->max_ctx };

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, s_eh.offset,
                     2 * Q4_D, Q4_D, eng->buf_mtp_eh_in, 0, eng->buf_res_hc, 0, T * Q4_HC);

    m4_encode_hc_mix(eng, s, enc, 40, false, T);
    m4_encode_dense_mm(enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in, 0, T);
    m4_encode_dense_mm(enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in, 0, T);
    [enc setComputePipelineState:s->pso_qsa_prep_kv];
    [enc setBuffer:s->buf_k_in                          offset:0 atIndex:0];
    [enc setBuffer:s->buf_v_in                          offset:0 atIndex:1];
    [enc setBuffer:s->dense_bufs[L.attn_k_norm.buf_idx] offset:L.attn_k_norm.off atIndex:2];
    [enc setBuffer:s->qsa_k[q]                          offset:0 atIndex:3];
    [enc setBuffer:s->qsa_v[q]                          offset:0 atIndex:4];
    [enc setBytes:&qa length:sizeof(qa) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(2, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    s->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

static int32_t m4_mtp_draft_t1(q4h_engine_t *eng, q4_m4_state *s, int32_t tok, int pos, int h_src, int trunk_idx) {
    double t0 = CFAbsoluteTimeGetCurrent();
    m4_mtp_fill_eh_in_cpu(eng, &tok, 1, true, h_src, trunk_idx, false);

    const auto &L = s->layers[40];
    const auto &ep = g_extra_psos.at(eng);
    const auto &s_eh = eng->small_map.at("blk.40.nextn.eh_proj.weight");
    int q = L.qsa_idx;
    uint32_t uT = 1;
    QsaFullArgsHost qa = { (uint32_t)pos, 1u, (uint32_t)s->max_ctx };

    {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, s_eh.offset,
                         2 * Q4_D, Q4_D, eng->buf_mtp_eh_in, 0, eng->buf_res_hc, 0, Q4_HC);

        m4_encode_hc_mix(eng, s, enc, 40, false, 1);
        m4_encode_dense_mm(enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, 1);
        m4_encode_dense_mm(enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, 1);
        m4_encode_dense_mm(enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, 1);

        [enc setComputePipelineState:s->pso_qsa_prep_q];
        [enc setBuffer:s->buf_q_full                        offset:0 atIndex:0];
        [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx] offset:L.attn_q_norm.off atIndex:1];
        [enc setBuffer:s->buf_q_fp16                        offset:0 atIndex:2];
        [enc setBuffer:s->buf_q_gate                        offset:0 atIndex:3];
        [enc setBytes:&qa length:sizeof(qa) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:s->pso_qsa_prep_kv];
        [enc setBuffer:s->buf_k_in                          offset:0 atIndex:0];
        [enc setBuffer:s->buf_v_in                          offset:0 atIndex:1];
        [enc setBuffer:s->dense_bufs[L.attn_k_norm.buf_idx] offset:L.attn_k_norm.off atIndex:2];
        [enc setBuffer:s->qsa_k[q]                          offset:0 atIndex:3];
        [enc setBuffer:s->qsa_v[q]                          offset:0 atIndex:4];
        [enc setBytes:&qa length:sizeof(qa) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:s->pso_qsa_attend];
        [enc setBuffer:s->buf_q_fp16  offset:0 atIndex:0];
        [enc setBuffer:s->qsa_k[q]    offset:0 atIndex:1];
        [enc setBuffer:s->qsa_v[q]    offset:0 atIndex:2];
        [enc setBuffer:s->buf_q_gate  offset:0 atIndex:3];
        [enc setBuffer:s->buf_gdn_out offset:0 atIndex:4];
        [enc setBytes:&qa length:sizeof(qa) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        m4_encode_dense_mm(enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, 1);

        [enc setComputePipelineState:s->pso_comb_single];
        [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
        [enc setBuffer:s->buf_attn_out offset:0 atIndex:1];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        m4_encode_hc_mix(eng, s, enc, 40, true, 1);
        m4_encode_router(eng, enc, 40, 1);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    // Fused single-CB hot path for L40_MTP (99.8% SLRU hit -> ShExp + MoE + Combine + 73K Head + Argmax in ONE CB!)
    {
        const auto &LM = eng->layers[40];
        uint8_t *slab_mem = (uint8_t *)eng->mtp_slru_mem + LM.slab_byte_off;
        id<MTLBuffer> slab_buf = eng->buf_mtp_slru;
        layer_class_lru &lru = eng->layer_lru[40];
        const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents;
        id<MTLBuffer> ids_buf = eng->buf_r_ids;
        struct mtp_miss { int exp_id; int slot; };
        int n_misses = 0;
        mtp_miss misses[Q4_TOP_K];

        if (eng->all_experts_resident) {
            eng->layer_hits[40] += Q4_TOP_K;
            eng->stats.mtp_hits += Q4_TOP_K;
        } else {
            ids_buf = eng->buf_moe_slot_ids;
            int32_t *slot_ids = (int32_t *)eng->buf_moe_slot_ids.contents;
            lru.begin_batch(1, r_ids);
            int m_exps[Q4_TOP_K], n_me = 0;
            for (int r = 0; r < Q4_TOP_K; r++) {
                int e = r_ids[r];
                if (lru.slot_of[e] >= 0) {
                    bool hit = false;
                    slot_ids[r] = lru.acquire(e, 4.0f, hit);
                    eng->layer_hits[40]++; eng->stats.mtp_hits++;
                } else {
                    m_exps[n_me++] = r;
                }
            }
            for (int i = 0; i < n_me; i++) {
                int r = m_exps[i];
                int e = r_ids[r];
                bool hit = false;
                int slot = lru.acquire(e, 4.0f, hit);
                eng->layer_misses[40]++; eng->stats.mtp_misses++;
                misses[n_misses++] = mtp_miss{e, slot};
                slot_ids[r] = slot;
            }
            lru.end_batch(1);
        }

        if (n_misses > 0) {
            int fetch_fd = (eng->mtp_fd >= 0) ? eng->mtp_fd : eng->gguf_fd;
            const layer_exp_info Li = LM;
            const mtp_miss *mp = misses;
            dispatch_apply((size_t)n_misses * 3, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
                size_t m = j / 3, p = j % 3;
                int e = mp[m].exp_id;
                uint8_t *base = slab_mem + (size_t)mp[m].slot * Li.slot_bytes;
                if (p == 0)      ::pread(fetch_fd, base + Li.slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
                else if (p == 1) ::pread(fetch_fd, base + Li.slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
                else             ::pread(fetch_fd, base + Li.slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
            });
            eng->stats.ssd_bytes_read += (uint64_t)n_misses * (LM.gate_exp_bytes + LM.up_exp_bytes + LM.down_exp_bytes);
        }

        MoeArgsHost margs = {
            (uint64_t)LM.slab_byte_off, (uint64_t)LM.slot_bytes,
            (uint64_t)LM.slot_off_gate, (uint64_t)LM.slot_off_up, (uint64_t)LM.slot_off_down,
            1u, 0u
        };

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_encode_shexp(eng, s, enc, 40, 1);
        m4_encode_moe(eng, enc, 40, 1, slab_buf, ids_buf, margs, false, false);
        [enc setComputePipelineState:s->pso_comb_moe_sh];
        [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
        [enc setBuffer:s->buf_sh_out    offset:0 atIndex:2];
        [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        m4_encode_head_and_argmax(eng, s, enc, 1, true, true, M4_DRAFT_VOCAB);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    q4h_mtp_save_h(eng);
    int32_t draft_tok = ((const int32_t *)s->buf_am_out.contents)[0];
    s->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    return draft_tok;
}

static void m4_rollback_gdn_gpu(q4h_engine_t *eng, q4_m4_state *s, int n_keep) {
    double t0 = CFAbsoluteTimeGetCurrent();
    int rd_ping = s->gdn_ping;
    int wr_ping = 1 - rd_ping;
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int g = 0; g < M4_N_GDN; g++) {
        GdnArgsHost ga = { 0u, (uint32_t)g, 0u, (uint32_t)n_keep };
        [enc setComputePipelineState:s->pso_gdn_conv_rb];
        [enc setBuffer:s->gdn_conv_bak[g]   offset:0 atIndex:0];
        [enc setBuffer:s->gdn_qkv_saved[g]  offset:0 atIndex:1];
        [enc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:2];
        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:s->pso_gdn_rec_rb];
        [enc setBuffer:s->gdn_rec_state[rd_ping][g] offset:0 atIndex:0];
        [enc setBuffer:s->gdn_rec_state[wr_ping][g] offset:0 atIndex:1];
        [enc setBuffer:s->gdn_step_kvbg[g]          offset:0 atIndex:2];
        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    {
        PleArgsHost pa = { 0u, 0u, (uint32_t)n_keep };
        [enc setComputePipelineState:s->pso_ple_hist_rb];
        [enc setBuffer:s->buf_ple_snap offset:0 atIndex:0];
        [enc setBuffer:s->buf_ple_hist offset:0 atIndex:1];
        [enc setBytes:&pa length:sizeof(pa) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    s->gdn_ping = wr_ping;
    s->stats.ms_gdn_rb += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

extern "C" {

bool q4h_m4_init(q4h_engine_t *eng, int max_ctx) {
    if (!eng) return false;
    if (eng->m4_state) q4h_m4_free(eng);
    double t0 = CFAbsoluteTimeGetCurrent();

    auto *s = new q4_m4_state();
    s->max_ctx = std::max(512, max_ctx);
    eng->m4_state = s;

    // 1. Compile kQ4DenseMetalSource pipelines
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:kQ4DenseMetalSource];
    id<MTLLibrary> lib = [eng->dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "[q4h_m4] FATAL: Metal dense shader compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        q4h_m4_free(eng);
        return false;
    }
    s->mma_lib = lib;
    auto mk = [&](const char *name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) { fprintf(stderr, "[q4h_m4] FATAL: missing kernel %s\n", name); return nil; }
        NSError *e = nil;
        id<MTLComputePipelineState> pso = [eng->dev newComputePipelineStateWithFunction:fn error:&e];
        if (!pso) fprintf(stderr, "[q4h_m4] FATAL: PSO %s failed: %s\n", name, e ? e.localizedDescription.UTF8String : "");
        return pso;
    };
    s->pso_mv_t1[Q4_TYPE_F16]    = mk("dense_mv_f16_t1");
    s->pso_mv_t1[Q4_TYPE_Q4_K]   = mk("dense_mv_q4_K_t1");
    s->pso_mv_t1[Q4_TYPE_Q5_K]   = mk("dense_mv_q5_K_t1");
    s->pso_mv_t1[Q4_TYPE_Q6_K]   = mk("dense_mv_q6_K_t1");
    s->pso_mv_t1[Q4_TYPE_Q8_0]   = mk("dense_mv_q8_0_t1");
    s->pso_mv_t1[Q4_TYPE_IQ4_XS] = mk("dense_mv_iq4_xs_t1");
    s->pso_mv_t1[Q4_TYPE_BF16]   = mk("dense_mv_bf16_t1");
    s->pso_mm_f32             = mk("dense_mm_f32");
    s->pso_mhc_down_t1        = mk("m4_hc_down_q8_t1");
    s->pso_mhc_up_t1          = mk("m4_hc_up_mix_q8_t1");
    s->pso_mhc_down_mma[0]    = mk("m4_hc_down_q8_mma_rt1");
    s->pso_mhc_down_mma[1]    = mk("m4_hc_down_q8_mma_rt2");
    s->pso_mhc_up_mma[0]      = mk("m4_hc_up_mix_q8_mma_rt1");
    s->pso_mhc_up_mma[1]      = mk("m4_hc_up_mix_q8_mma_rt2");
    s->pso_ple_norm_gate      = mk("ple_norm_gate_kernel");
    s->pso_ple_conv_add       = mk("ple_conv_add_kernel");
    s->pso_ple_hist_rb        = mk("ple_hist_rollback_kernel");
    s->pso_shexp_swiglu       = mk("shexp_swiglu_kernel");
    s->pso_shexp_gate         = mk("shexp_gate_scale_kernel");
    s->pso_comb_moe_sh        = mk("mhc_combine_moe_sh_f32_kernel");
    s->pso_comb_single        = mk("mhc_combine_single_f32_kernel");
    s->pso_fp16_to_f32        = mk("fp16_col_to_f32_row_kernel");
    s->pso_gdn_conv           = mk("gdn_conv1d_silu_kernel");
    s->pso_gdn_save_qkv       = mk("gdn_save_qkv_kernel");
    s->pso_gdn_conv_rb        = mk("gdn_conv_rollback_kernel");
    s->pso_gdn_recur          = mk("gdn_recur_norm_gate_kernel");
    s->pso_gdn_norm_gate      = mk("gdn_norm_gate_inplace_kernel");
    s->pso_gdn_rec_rb         = mk("gdn_rec_rollback_kernel");
    s->pso_qsa_prep_q         = mk("qsa_prep_q_kernel");
    s->pso_qsa_prep_kv        = mk("qsa_prep_kv_kernel");
    s->pso_qsa_attend         = mk("qsa_attend_gate_kernel");
    s->pso_argmax_s1          = mk("argmax_f32_s1");
    s->pso_argmax_s2          = mk("argmax_f32_s2");
    if (!s->pso_mv_t1[Q4_TYPE_Q5_K] || !s->pso_mv_t1[Q4_TYPE_IQ4_XS] || !s->pso_mhc_down_mma[0] || !s->pso_ple_conv_add || !s->pso_gdn_recur || !s->pso_qsa_attend || !s->pso_argmax_s2) {
        q4h_m4_free(eng);
        return false;
    }

    // 2. Zero-footprint mmap(PROT_READ) of main GGUF (+ optional MTP GGUF) for all 441 dense tensors!
    //    Clean file-backed pages count as 0 MB dirty phys_footprint on iOS -> +1.23 GB free for MoE cache!
    struct stat st_g{};
    s->gguf_mmap_fd = ::open(eng->gguf_path.c_str(), O_RDONLY);
    if (s->gguf_mmap_fd < 0 || ::fstat(s->gguf_mmap_fd, &st_g) != 0) {
        fprintf(stderr, "[q4h_m4] FATAL: open gguf_mmap_fd failed\n");
        q4h_m4_free(eng);
        return false;
    }
    s->gguf_mmap_size = (size_t)st_g.st_size;
    s->gguf_mmap_ptr  = ::mmap(nullptr, s->gguf_mmap_size, PROT_READ, MAP_PRIVATE, s->gguf_mmap_fd, 0);
    if (s->gguf_mmap_ptr == MAP_FAILED) {
        s->gguf_mmap_ptr = nullptr;
        fprintf(stderr, "[q4h_m4] FATAL: mmap main GGUF failed\n");
        q4h_m4_free(eng);
        return false;
    }
    eng->tok_embd_mmap = (const uint16_t *)((const uint8_t *)s->gguf_mmap_ptr + eng->tok_embd_info.file_off);

    if (!eng->mtp_path.empty()) {
        struct stat st_m{};
        s->mtp_mmap_fd = ::open(eng->mtp_path.c_str(), O_RDONLY);
        if (s->mtp_mmap_fd >= 0 && ::fstat(s->mtp_mmap_fd, &st_m) == 0) {
            s->mtp_mmap_size = (size_t)st_m.st_size;
            s->mtp_mmap_ptr  = ::mmap(nullptr, s->mtp_mmap_size, PROT_READ, MAP_PRIVATE, s->mtp_mmap_fd, 0);
            if (s->mtp_mmap_ptr == MAP_FAILED) s->mtp_mmap_ptr = nullptr;
        }
    }

    struct TensorBind {
        bool         from_mtp;
        uint64_t     file_off;
        size_t       nbytes;
        M4TensorRef *ref;
    };
    std::vector<TensorBind> binds;
    size_t total_dense_bytes = 0;

    auto add_tensor = [&](const std::string &name, bool from_mtp, M4TensorRef &ref) -> bool {
        bool actual_mtp = (from_mtp && !eng->mtp_tensors.empty() && s->mtp_mmap_ptr != nullptr);
        const auto &tmap = actual_mtp ? eng->mtp_tensors : eng->gguf_tensors;
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            fprintf(stderr, "[q4h_m4] FATAL: tensor not found: %s (mtp=%d)\n", name.c_str(), (int)actual_mtp);
            return false;
        }
        const auto &ti = it->second;
        uint32_t K = (uint32_t)ti.dims[0];
        uint32_t N = 1;
        for (size_t d = 1; d < ti.dims.size(); d++) N *= (uint32_t)ti.dims[d];
        size_t nbytes = q4_row_size(ti.type, K) * (size_t)N;
        if (!s->pso_mv_t1[ti.type] && ti.type != Q4_TYPE_F32) {
            fprintf(stderr, "[q4h_m4] FATAL: unsupported dense quant type %u for %s\n", ti.type, name.c_str());
            return false;
        }
        ref.type  = ti.type;
        ref.K     = K;
        ref.N     = N;
        ref.valid = true;
        binds.push_back(TensorBind{ actual_mtp, ti.file_off, nbytes, &ref });
        total_dense_bytes += nbytes;
        return true;
    };

    int gdn_i = 0, qsa_i = 0;
    for (int il = 0; il < Q4_N_LAYER; il++) {
        auto &L = s->layers[il];
        bool from_mtp = (il == 40);
        bool is_qsa = (il % 4 == 3) || (il == 40);
        L.is_qsa = is_qsa;
        std::string p = "blk." + std::to_string(il) + ".";
        bool ok = true;
        if (!is_qsa) {
            L.gdn_idx = gdn_i++;
            ok &= add_tensor(p + "attn_qkv_gate.weight",  from_mtp, L.attn_qkv_gate);
            ok &= add_tensor(p + "ssm_beta_alpha.weight", from_mtp, L.ssm_beta_alpha);
            ok &= add_tensor(p + "ssm_conv1d.weight",     from_mtp, L.ssm_conv1d);
            ok &= add_tensor(p + "ssm_a",                 from_mtp, L.ssm_a);
            ok &= add_tensor(p + "ssm_dt.bias",           from_mtp, L.ssm_dt);
            ok &= add_tensor(p + "ssm_norm.weight",       from_mtp, L.ssm_norm);
            ok &= add_tensor(p + "ssm_out.weight",        from_mtp, L.ssm_out);
        } else {
            L.qsa_idx = qsa_i++;
            ok &= add_tensor(p + "attn_q.weight",         from_mtp, L.attn_q);
            ok &= add_tensor(p + "attn_k.weight",         from_mtp, L.attn_k);
            ok &= add_tensor(p + "attn_v.weight",         from_mtp, L.attn_v);
            ok &= add_tensor(p + "attn_q_norm.weight",    from_mtp, L.attn_q_norm);
            ok &= add_tensor(p + "attn_k_norm.weight",    from_mtp, L.attn_k_norm);
            ok &= add_tensor(p + "attn_output.weight",    from_mtp, L.attn_output);
        }
        ok &= add_tensor(p + "ffn_gate_shexp.weight",     from_mtp, L.sh_gate);
        ok &= add_tensor(p + "ffn_up_shexp.weight",       from_mtp, L.sh_up);
        ok &= add_tensor(p + "ffn_down_shexp.weight",     from_mtp, L.sh_down);
        ok &= add_tensor(p + "ffn_gate_inp_shexp.weight", from_mtp, L.sh_gate_inp);
        if (!ok) { q4h_m4_free(eng); return false; }
    }
    if (!add_tensor("output.weight", false, s->lm_head)) {
        q4h_m4_free(eng);
        return false;
    }

    // Group dense tensors by (from_mtp, file_off) into 16 KiB-aligned zero-copy Metal views (<= 2 GiB each)!
    std::sort(binds.begin(), binds.end(), [](const TensorBind &a, const TensorBind &b) {
        if (a.from_mtp != b.from_mtp) return a.from_mtp < b.from_mtp;
        return a.file_off < b.file_off;
    });

    const size_t max_view = std::min<size_t>((size_t)eng->dev.maxBufferLength, 512ULL * 1024ULL * 1024ULL);
    size_t idx = 0;
    size_t n_nocopy_views = 0;
    size_t total_view_bytes = 0;
    while (idx < binds.size()) {
        bool is_mtp = binds[idx].from_mtp;
        uint8_t *base_ptr = (uint8_t *)(is_mtp ? s->mtp_mmap_ptr : s->gguf_mmap_ptr);
        uint64_t v_start = binds[idx].file_off & ~16383ULL;
        uint64_t v_end   = (binds[idx].file_off + binds[idx].nbytes + 16383ULL) & ~16383ULL;
        size_t j = idx + 1;
        while (j < binds.size() && binds[j].from_mtp == is_mtp) {
            uint64_t cand_end = (binds[j].file_off + binds[j].nbytes + 16383ULL) & ~16383ULL;
            // NEVER span across MoE expert gaps! Only merge tensors within <= 64 KiB of each other!
            if (binds[j].file_off <= v_end + 65536ULL && cand_end - v_start <= max_view) {
                v_end = std::max(v_end, cand_end);
                j++;
            } else {
                break;
            }
        }
        size_t v_len = (size_t)(v_end - v_start);
        total_view_bytes += v_len;
        id<MTLBuffer> vbuf = [eng->dev newBufferWithBytesNoCopy:(base_ptr + v_start)
                                                         length:v_len
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (vbuf) {
            uint16_t bidx = (uint16_t)s->dense_bufs.size();
            s->dense_bufs.push_back(vbuf);
            n_nocopy_views++;
            for (size_t k = idx; k < j; k++) {
                binds[k].ref->buf_idx = bidx;
                binds[k].ref->off     = binds[k].file_off - v_start;
            }
        } else {
            // Fallback: pack just this group's dense tensors into a compact heap buffer
            size_t pack_sz = 0;
            for (size_t k = idx; k < j; k++) pack_sz = ((pack_sz + 255ULL) & ~255ULL) + binds[k].nbytes;
            pack_sz = (pack_sz + 16383ULL) & ~16383ULL;
            void *mem = nullptr;
            if (::posix_memalign(&mem, 16384, pack_sz) != 0 || !mem) { q4h_m4_free(eng); return false; }
            s->fallback_allocs.push_back(mem);
            size_t p_off = 0;
            uint16_t bidx = (uint16_t)s->dense_bufs.size();
            for (size_t k = idx; k < j; k++) {
                p_off = (p_off + 255ULL) & ~255ULL;
                memcpy((uint8_t *)mem + p_off, base_ptr + binds[k].file_off, binds[k].nbytes);
                binds[k].ref->buf_idx = bidx;
                binds[k].ref->off     = p_off;
                p_off += binds[k].nbytes;
            }
            id<MTLBuffer> fbuf = [eng->dev newBufferWithBytesNoCopy:mem length:pack_sz options:MTLResourceStorageModeShared deallocator:nil];
            s->dense_bufs.push_back(fbuf);
        }
        idx = j;
    }

    // 3. Allocate GDN states, QSA KV caches, and scratch buffers
    for (int g = 0; g < M4_N_GDN; g++) {
        s->gdn_conv_state[g]   = [eng->dev newBufferWithLength:8192 * 3 * sizeof(float) options:MTLResourceStorageModeShared];
        s->gdn_conv_bak[g]     = [eng->dev newBufferWithLength:8192 * 3 * sizeof(float) options:MTLResourceStorageModeShared];
        s->gdn_qkv_saved[g]    = [eng->dev newBufferWithLength:M4_MAX_VERIFY_T * 8192 * sizeof(float) options:MTLResourceStorageModeShared];
        s->gdn_rec_state[0][g] = [eng->dev newBufferWithLength:32 * 128 * 128 * sizeof(float) options:MTLResourceStorageModeShared];
        s->gdn_rec_state[1][g] = [eng->dev newBufferWithLength:32 * 128 * 128 * sizeof(float) options:MTLResourceStorageModeShared];
        s->gdn_step_kvbg[g]    = [eng->dev newBufferWithLength:M4_MAX_VERIFY_T * 32 * 258 * sizeof(float) options:MTLResourceStorageModeShared];
    }
    for (int q = 0; q < M4_N_QSA; q++) {
        s->qsa_k[q] = [eng->dev newBufferWithLength:(size_t)s->max_ctx * 2 * 256 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        s->qsa_v[q] = [eng->dev newBufferWithLength:(size_t)s->max_ctx * 2 * 256 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    }

    s->buf_dummy_ane = [eng->dev newBufferWithLength:(size_t)Q4_D * M4_MAX_T * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    s->buf_qkvz      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 12288 * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_ba        = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 64    * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_conv_out  = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 8192  * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_gdn_out   = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 4096  * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_q_full    = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 8192  * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_k_in      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_v_in      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_q_fp16    = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 4096  * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    s->buf_q_gate    = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 4096  * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_attn_out  = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 2048  * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_sh_g      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_sh_u      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_sh_act    = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_sh_out    = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 2048  * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_head_f16  = [eng->dev newBufferWithLength:(size_t)Q4_D * M4_MAX_VERIFY_T * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    s->buf_head_f32  = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * Q4_D * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_logits    = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * M4_FULL_VOCAB * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_am_val     = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * 256 * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_am_idx     = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * 256 * sizeof(int32_t) options:MTLResourceStorageModeShared];
    s->buf_am_out     = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * sizeof(int32_t) options:MTLResourceStorageModeShared];
    s->buf_ple_gated  = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_ple_normed = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_ple_hist   = [eng->dev newBufferWithLength:(size_t)9  * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_ple_snap   = [eng->dev newBufferWithLength:(size_t)17 * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];

    // Pre-warm exact FC-specialized MMA pipelines for all dense shapes (RT=1, RT=2 -> zero first-cycle stutter!)
    auto warm_mma = [&](uint32_t qt, uint32_t K, uint32_t N) {
        if (qt == Q4_TYPE_F32 || !m4_qt_tag(qt)) return;
        for (int rt = 1; rt <= 2; rt++) {
            int k_step = (qt == Q4_TYPE_Q8_0 || qt == Q4_TYPE_IQ4_XS || qt == Q4_TYPE_F16) ? 32 : 64;
            int n_steps = (int)(K / (uint32_t)k_step);
            int req_nsg = (N <= 64) ? 32 : (N <= 6144 ? 16 : 8);
            while (req_nsg > 1 && req_nsg > n_steps) req_nsg >>= 1;
            int nt_smem = 16384 / (req_nsg * rt * 256);
            int nt_rows = (int)(N / (128 * 8));
            int nt = 4;
            while (nt > 1 && (nt > nt_smem || nt > nt_rows)) nt >>= 1;
            m4_get_mma_pso(s, eng->dev, qt, nt, rt, req_nsg, K);
        }
    };
    for (const auto &b : binds) warm_mma(b.ref->type, b.ref->K, b.ref->N);
    warm_mma(Q4_TYPE_F16, Q4_D, Q4_D);
    warm_mma(Q4_TYPE_F16, Q4_D, Q4_HC_DIM);
    warm_mma(Q4_TYPE_F16, 2 * Q4_D, Q4_D);

    q4h_m4_reset(eng);
    double kv_mb = (2.0 * M4_N_QSA * s->max_ctx * 2 * 256 * 2) / (1024.0 * 1024.0);
    double gdn_mb = (M4_N_GDN * (2 * 32 * 128 * 128 * 4 + 2 * 8192 * 3 * 4 + M4_MAX_VERIFY_T * (8192 + 32 * 258) * 4)) / (1024.0 * 1024.0);
    printf("[ANEMLL-FORGE Qwen4 M4 V9] Exact ClassLRU(HL=128,w=1/4) + FC-MMA + half8x8 IQ4_XS/F16 + GPU/mmap PLE Ready in %.2fs: dense=%.1f MiB (%zu/%zu mmap views, %zu FC PSOs) | GDN=%.1f MiB | QSA KV=%.1f MiB (ctx=%d)\n",
           CFAbsoluteTimeGetCurrent() - t0,
           total_dense_bytes / (1024.0 * 1024.0),
           n_nocopy_views, s->dense_bufs.size(), s->mma_cache.size(), gdn_mb, kv_mb, s->max_ctx);
    fflush(stdout);
    return true;
}

void q4h_m4_free(q4h_engine_t *eng) {
    if (!eng || !eng->m4_state) return;
    eng->tok_embd_mmap = nullptr;
    auto *s = (q4_m4_state *)eng->m4_state;
    if (s->pending_moe_cb)   [s->pending_moe_cb waitUntilCompleted];
    if (s->pending_shexp_cb) [s->pending_shexp_cb waitUntilCompleted];
    s->dense_bufs.clear();
    for (void *p : s->fallback_allocs) ::free(p);
    s->fallback_allocs.clear();
    if (s->gguf_mmap_ptr) ::munmap(s->gguf_mmap_ptr, s->gguf_mmap_size);
    if (s->mtp_mmap_ptr)  ::munmap(s->mtp_mmap_ptr,  s->mtp_mmap_size);
    if (s->gguf_mmap_fd >= 0) ::close(s->gguf_mmap_fd);
    if (s->mtp_mmap_fd >= 0)  ::close(s->mtp_mmap_fd);
    delete s;
    eng->m4_state = nullptr;
}

void q4h_m4_reset(q4h_engine_t *eng) {
    if (!eng) return;
    q4h_reset(eng);
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    s->pos = 0;
    s->gdn_ping = 0;
    for (int g = 0; g < M4_N_GDN; g++) {
        memset(s->gdn_conv_state[g].contents,   0, s->gdn_conv_state[g].length);
        memset(s->gdn_conv_bak[g].contents,     0, s->gdn_conv_bak[g].length);
        memset(s->gdn_rec_state[0][g].contents, 0, s->gdn_rec_state[0][g].length);
        memset(s->gdn_rec_state[1][g].contents, 0, s->gdn_rec_state[1][g].length);
    }
    if (s->buf_ple_hist) memset(s->buf_ple_hist.contents, 0, s->buf_ple_hist.length);
    if (s->buf_ple_snap) memset(s->buf_ple_snap.contents, 0, s->buf_ple_snap.length);
    s->stats = {};
}

void q4h_m4_reset_stats(q4h_engine_t *eng) {
    if (!eng) return;
    q4h_reset_stats(eng);
    auto *s = (q4_m4_state *)eng->m4_state;
    if (s) s->stats = {};
}

void q4h_m4_get_stats(const q4h_engine_t *eng, q4h_m4_stats_t *out) {
    if (!out) return;
    if (!eng || !eng->m4_state) { memset(out, 0, sizeof(*out)); return; }
    *out = ((const q4_m4_state *)eng->m4_state)->stats;
}

int q4h_m4_pos(const q4h_engine_t *eng) {
    if (!eng || !eng->m4_state) return 0;
    return ((const q4_m4_state *)eng->m4_state)->pos;
}

int32_t q4h_m4_prefill(q4h_engine_t *eng, const int32_t *tokens, int n_tokens, bool enable_mtp) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || n_tokens <= 0) return -1;
    int32_t next_tok = -1;
    int i = 0;
    while (i < n_tokens) {
        int step = std::min(M4_MAX_T, n_tokens - i);
        bool is_last = (i + step == n_tokens);
        m4_forward_trunk(eng, s, tokens + i, step, s->pos,
                         /*need_logits=*/is_last, /*last_only=*/true,
                         /*save_trunk_h=*/enable_mtp, /*save_gdn_rb=*/false,
                         &next_tok);
        s->gdn_ping = 1 - s->gdn_ping;
        if (enable_mtp) {
            m4_mtp_kv_catchup(eng, s, tokens + i, step, s->pos, /*use_pending_t0=*/true);
            q4h_set_pending_h_from_trunk(eng, step - 1);
        }
        s->pos += step;
        i += step;
    }
    return next_tok;
}

int32_t q4h_m4_decode_t1(q4h_engine_t *eng, int32_t tok) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || s->pos >= s->max_ctx) return -1;
    int32_t out_tok = -1;
    m4_forward_trunk(eng, s, &tok, 1, s->pos,
                     /*need_logits=*/true, /*last_only=*/true,
                     /*save_trunk_h=*/false, /*save_gdn_rb=*/false,
                     &out_tok);
    s->gdn_ping = 1 - s->gdn_ping;
    s->pos += 1;
    s->stats.n_cycles += 1;
    s->stats.n_emitted += 1;
    return out_tok;
}

int q4h_m4_decode_cycle_mtp(q4h_engine_t *eng, int32_t last_tok, int n_draft, int32_t *out_emitted) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !out_emitted) return 0;
    if (n_draft < 1) n_draft = 1;
    if (n_draft > M4_MAX_VERIFY_T - 1) n_draft = M4_MAX_VERIFY_T - 1;
    int pos0 = s->pos;
    if (pos0 + n_draft + 1 >= s->max_ctx) {
        int32_t nxt = q4h_m4_decode_t1(eng, last_tok);
        out_emitted[0] = nxt;
        return 1;
    }

    int32_t drafts[M4_MAX_VERIFY_T];
    int32_t d_tok = last_tok;
    for (int k = 0; k < n_draft; k++) {
        d_tok = m4_mtp_draft_t1(eng, s, d_tok, pos0 + k, /*h_src=*/(k == 0 ? 0 : 2), /*trunk_idx=*/0);
        drafts[k] = d_tok;
    }

    q4h_snapshot_seq(eng);
    int32_t vtoks[M4_MAX_VERIFY_T];
    vtoks[0] = last_tok;
    for (int k = 0; k < n_draft; k++) vtoks[k + 1] = drafts[k];

    int T_ver = n_draft + 1;
    int32_t preds[M4_MAX_VERIFY_T];
    m4_forward_trunk(eng, s, vtoks, T_ver, pos0,
                     /*need_logits=*/true, /*last_only=*/false,
                     /*save_trunk_h=*/true, /*save_gdn_rb=*/true,
                     preds);

    int n_acc = 0;
    for (int k = 0; k < n_draft; k++) {
        if (preds[k] == drafts[k]) n_acc++;
        else break;
    }
    int32_t bonus = preds[n_acc];

    if (n_acc == n_draft) {
        s->gdn_ping = 1 - s->gdn_ping;
    } else {
        m4_rollback_gdn_gpu(eng, s, 1 + n_acc);
        q4h_commit_prefix_seq(eng, 1 + n_acc);
    }

    if (n_acc > 0) {
        m4_mtp_kv_catchup(eng, s, drafts, n_acc, pos0 + 1, /*use_pending_t0=*/false);
    }
    q4h_set_pending_h_from_trunk(eng, n_acc);

    for (int k = 0; k < n_acc; k++) out_emitted[k] = drafts[k];
    out_emitted[n_acc] = bonus;
    int n_emit = n_acc + 1;

    s->pos = pos0 + n_emit;
    s->stats.n_cycles         += 1;
    s->stats.n_emitted        += (uint64_t)n_emit;
    s->stats.n_draft_proposed += (uint64_t)n_draft;
    s->stats.n_draft_accepted += (uint64_t)n_acc;
    return n_emit;
}

} // extern "C"
