#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4h_engine q4h_engine_t;

typedef struct {
    uint64_t slru_hits;
    uint64_t slru_misses;
    uint64_t mtp_hits;
    uint64_t mtp_misses;
    uint64_t ssd_bytes_read;
    double   ms_embed_ple;
    double   ms_ple_pread;
    double   ms_ple_blk1_cpu;
    double   ms_hc;
    double   ms_hc_gpu_exec;
    double   ms_hc_attn;
    double   ms_hc_post_route;
    double   ms_router;
    double   ms_ssd_io;
    double   ms_lru_cpu;
    double   ms_moe_gpu;
    double   ms_moe_alloc;
    double   ms_moe_compute;
    double   ms_moe_readback;
    double   ms_mtp;
} q4h_stats_t;

// Initialize standalone Qwen4-35B-A3B Hybrid Engine backend (Metal 4 + ggml-metal IQ1..IQ3/Q4K + F_NOCACHE SLRU/PLE).
q4h_engine_t *q4h_init(
    const char *gguf_path,
    const char *ple_path,
    const char *small_bin_path,
    const char *manifest_json_path,
    int         moe_cache_mib);

void q4h_free(q4h_engine_t *eng);

// Reset sequence state (token history, PLE dilated conv history, position) while keeping warm SLRU expert cache.
void q4h_reset(q4h_engine_t *eng);

// Drop one-shot prefill PLE pages from UBC & keep small_weights.bin warm in UBC (zero post-prefill decode stall!).
void q4h_post_prefill_trim(q4h_engine_t *eng);

// Reset stats counters.
void q4h_reset_stats(q4h_engine_t *eng);
void q4h_get_stats(const q4h_engine_t *eng, q4h_stats_t *out);
void q4h_get_layer_cache_stats(const q4h_engine_t *eng, uint64_t *hits_41, uint64_t *misses_41, int32_t *slots_41);

// Exact llama.cpp tokenizer / detokenizer (loaded vocab_only).
int  q4h_tokenize(q4h_engine_t *eng, const char *text, int32_t *out_toks, int max_toks);
int  q4h_detokenize_token(q4h_engine_t *eng, int32_t tok, char *buf, int buf_cap);
bool q4h_is_eog(q4h_engine_t *eng, int32_t tok);

// 1. Embed T tokens (BF16 pread -> res_hc [T, 4, 2048]) + PLE 16-head F_NOCACHE IQ4_NL gather -> ple_emb [T, 2048].
void q4h_embed_and_ple_gather(q4h_engine_t *eng, const int32_t *tokens, int T);

// 2. Apply exact blk.1 PLE fusion into res_hc (before blk.1 attn_mix).
void q4h_apply_ple_blk1(q4h_engine_t *eng, int T);

// 3. Run mHC mixer (attn or ffn) on res_hc -> writes cur [1, 2048, 1, T] FP16 (row stride in elements = ane_T_stride)
//    directly into ANE's zero-copy IOSurface pointer, and saves inject [T, 4].
void q4h_hc_mix_to_ane(q4h_engine_t *eng, int il, bool is_ffn, int T, int ane_T_stride, void *ane_cur_fp16);

// 4. FUSED post-attention: combine ANE mixer output into res_hc + run FFN hc_mix (into ane_ffn_cur_fp16) + run Router top-8!
//    Saves 80 blocking Metal command buffer waits/token (1 command buffer instead of 3)!
void q4h_post_attn_and_route(
    q4h_engine_t *eng, int il, int T,
    int ane_out_stride, const void *ane_attn_out_fp16,
    int ane_cur_stride, void *ane_ffn_cur_fp16);

// 5. Fetch missing experts via 8T F_NOCACHE pread into SLRU + run ggml-metal Routed-MoE (run on background thread
//    CONCURRENTLY with ANE ShExp so ShExp hides behind BOTH SSD pread AND Metal MoE!).
void q4h_moe_fetch_and_run_metal(q4h_engine_t *eng, int il, int T);

// 6. Scatter-add routed MoE outputs + ANE ShExp output [1, 2048, 1, T] FP16 and combine into res_hc!
void q4h_moe_finish_and_combine(q4h_engine_t *eng, int il, int T, int ane_T_stride, const void *ane_shexp_fp16);

// 6b. FUSED: combine routed MoE + ANE ShExp for layer il into res_hc AND immediately run attn hc_mix for next_il -> next_ane_cur_fp16 in 1 Metal CB!
void q4h_moe_combine_and_next_hc(
    q4h_engine_t *eng, int il, int T,
    int sh_out_stride, const void *ane_shexp_fp16,
    int next_il, int next_cur_stride, void *next_ane_cur_fp16);

// 6c. FUSED il==39: combine routed MoE + ANE ShExp into res_hc AND immediately run output_hc head mix in 1 Metal CB!
void q4h_moe_combine_and_head_mix(
    q4h_engine_t *eng, int T, bool last_only,
    int sh_out_stride, const void *ane_shexp_fp16,
    int head_stride, void *ane_h_fp16);

// 6d. SINGLE-CB FUSED DECODE LAYER (zero Task.detached, zero 2nd CB, zero snprintf/map lookups!):
//     - q4h_moe_start_fused: starts ClassLRU + cb_hits + 3x-QD NVMe pread on persistent decode_moe_q (overlaps with ANE ShExp!)
//     - q4h_moe_finish_fused: waits pread, encodes MISSes + reduce8 + moe_combine + (next_attn_hc | head_mix | mtp_head_mix) in ONE CB!
//       mode: 0 = next_il attn_hc, 1 = il==39 head_mix (next_il!=0 => last_only), 2 = il==40 mtp_head_mix+save_h, 3 = combine_only (next_il!=0 => save_mtp_h)
void q4h_moe_start_fused(q4h_engine_t *eng, int il, int T);
void q4h_moe_finish_fused(
    q4h_engine_t *eng, int il, int T,
    int sh_out_stride, const void *ane_shexp_fp16,
    int next_il, int next_stride, void *next_fp16,
    int mode);

// 7. Run final output_hc mixer on res_hc -> writes h [1, 2048, 1, T_out] FP16 into ANE lm_head IOSurface!
//    Extracts only the last token if last_only=true (T_out=1), else all T tokens (T_out=T).
void q4h_head_mix_to_ane(q4h_engine_t *eng, int T, bool last_only, int ane_T_stride, void *ane_h_fp16);

// 8. Dec 7 MTP3 & exact causal rollback helpers:
//    Snapshot/commit token_history + blk.1 PLE conv history (exact, < 0.02 ms).
void q4h_snapshot_seq(q4h_engine_t *eng);
void q4h_commit_prefix_seq(q4h_engine_t *eng, int n_keep);
// Look up a speculative continuation in the committed history. The caller
// must verify every returned token. On a miss, output remains untouched.
// Consensus requires all equally long matches to agree on a single span.
bool q4h_lookup_continuation(const q4h_engine_t *eng, const int32_t *suffix,
                             int suffix_len, int min_match, int32_t *out, int count, bool consensus);

//    Save post-blk.39 trunk res_hc[0..T-1] (T <= 4) and update pending_h = saved_trunk_h[trunk_idx].
void q4h_save_trunk_h(q4h_engine_t *eng, int T);
void q4h_set_pending_h_from_trunk(q4h_engine_t *eng, int trunk_idx);

//    Prepare blk.40 MTP input res_hc[0] = eh_proj @ concat(enorm(tok), hnorm(h)) on Metal GPU (~0.15 ms).
//    h_src: 0 = pending_h, 1 = saved_trunk_h[trunk_idx], 2 = saved_mtp_h.
void q4h_mtp_prep_input(q4h_engine_t *eng, int32_t tok, int h_src, int trunk_idx);

//    Prepare blk.40 MTP input batch res_hc[0..T-1]: if use_pending_t0, t=0 uses pending_h and t=1..T-1 use saved_trunk_h[t-1].
void q4h_mtp_prep_input_batch(q4h_engine_t *eng, const int32_t *toks, int T, bool use_pending_t0);

//    Fast parallel commit of 30 GDN layers' T=4 intermediate states (n_acc in 0..3) -> zero rollback replay!
void q4h_commit_gdn_t4_states(
    int n_layers, int n_acc,
    void *const *conv_dsts, const void *const *conv_all_srcs, int conv_dst_s1, int conv_src_s1,
    void *const *rec_dsts,  const void *const *rec_all_srcs,  size_t rec_copy_bytes, size_t rec_src_stride0);

//    Save post-blk.40 res_hc[0] into saved_mtp_h for the next draft step.
void q4h_mtp_save_h(q4h_engine_t *eng);

//    Run blk.40.nextn.hc_head_* mixer on res_hc[0] -> writes h [1, 2048, 1, 1] FP16 into ANE lm_head_t1 IOSurface.
void q4h_mtp_head_mix_to_ane(q4h_engine_t *eng, int ane_T_stride, void *ane_h_fp16);

//    FUSED MTP decode helpers (eliminate 10 blocking GPU CB waits per MTP5 cycle!):
void q4h_mtp_prep_and_hc_mix(q4h_engine_t *eng, int32_t tok, int h_src, int trunk_idx, int ane_T_stride, void *ane_cur_fp16);
void q4h_mtp_prep_batch_and_hc_mix(q4h_engine_t *eng, const int32_t *toks, int T, bool use_pending_t0, int ane_T_stride, void *ane_cur_fp16);
void q4h_moe_combine_save_and_mtp_head(q4h_engine_t *eng, int sh_stride, const void *ane_shexp_fp16, int head_stride, void *ane_h_fp16);

// Helper: compute exact RoPE cos/sin FP16 tables (T, 64) starting at pos_start.
void q4h_fill_rope_fp16(int pos_start, int T, void *cos_fp16, void *sin_fp16);

// 9. M6 96K Metal QSA Block-4 Sparse Attention + KV Cache (10 trunk QSA layers + 1 MTP blk.40)
void q4h_qsa_init(q4h_engine_t *eng, int max_ctx);
void q4h_qsa_init_mask(q4h_engine_t *eng, int max_ctx, uint64_t ane_layer_mask);
void q4h_qsa_reset(q4h_engine_t *eng);
void q4h_qsa_truncate(q4h_engine_t *eng, int qsa_slot, int n_keep);
void q4h_qsa_attend(
    q4h_engine_t *eng, int qsa_slot, int pos0, int T,
    const void *q_fp16,  int q_s0,  int q_s1,
    const void *k_fp16,  int k_s0,  int k_s1,
    const void *v_fp16,  int v_s0,  int v_s1,
    const void *iq_fp16, int iq_s0, int iq_s1,
    const void *ik_fp16, int ik_s0,
    void       *out_fp16, int out_s0);

// Async non-blocking QSA attention submit/wait for 2-slot ping-pong ANE(qsa_in/out) || GPU(QSA_M) overlap!
void q4h_qsa_attend_async(
    q4h_engine_t *eng, int qsa_slot, int pos0, int T,
    const void *q_fp16,  int q_s0,  int q_s1,
    const void *k_fp16,  int k_s0,  int k_s1,
    const void *v_fp16,  int v_s0,  int v_s1,
    const void *iq_fp16, int iq_s0, int iq_s1,
    const void *ik_fp16, int ik_s0,
    void       *out_fp16, int out_s0);
void q4h_qsa_attend_wait(q4h_engine_t *eng);

// Fast KV-only append for blk.40 MTP catchup (appends K, V, IK_raw & pools 4-tok blocks with ZERO GPU dispatch!).
void q4h_qsa_append_kv_only(
    q4h_engine_t *eng, int qsa_slot, int pos0, int T,
    const void *k_fp16,  int k_s0,  int k_s1,
    const void *v_fp16,  int v_s0,  int v_s1,
    const void *ik_fp16, int ik_s0);

// Fast FP16 logits helpers (directly over ANE lm_head IOSurface!)
void q4h_argmax_fp16(const void *logits_fp16, int T, int row_stride, int vocab, int32_t *out_ids);
void q4h_argmax_fp16_with_margin(const void *logits_fp16, int row_stride, int vocab, int32_t *out_id, float *out_margin);
void q4h_copy_logits_row_f32(const void *logits_fp16, int row_idx, int row_stride, int vocab, float *out_f32);
int  q4h_vocab_size(q4h_engine_t *eng);

// Helper: build C11 code prompt string matching o3_code_mtp3_c3500.log exactly.
const char *q4h_get_code_prompt(void);

// 10. Standalone Metal 4 Full-Decode Engine (GDN + QSA + ShExp + MoE + LM Head + MTP3/4/5)
typedef struct {
    double   ms_trunk;
    double   ms_trunk_gpu;
    double   ms_shexp;
    double   ms_moe_io;
    double   ms_moe_gpu;
    double   ms_head;
    double   ms_gdn_rb;
    double   ms_mtp;
    double   ms_embed_ple;
    uint64_t n_cycles;
    uint64_t n_emitted;
    uint64_t n_draft_proposed;
    uint64_t n_draft_accepted;
    // Expert cache fills during decode, also included in the aggregate SSD counters.
    uint64_t trunk_read_bytes;
    uint64_t mtp_read_bytes;
    double   ms_mtp_io;
} q4h_m4_stats_t;

bool    q4h_m4_init(q4h_engine_t *eng, int max_ctx);
void    q4h_m4_free(q4h_engine_t *eng);
void    q4h_m4_reset(q4h_engine_t *eng);
void    q4h_m4_reset_stats(q4h_engine_t *eng);
void    q4h_m4_get_stats(const q4h_engine_t *eng, q4h_m4_stats_t *out);
int     q4h_m4_pos(const q4h_engine_t *eng);
int32_t q4h_m4_prefill(q4h_engine_t *eng, const int32_t *tokens, int n_tokens, bool enable_mtp);
int32_t q4h_m4_decode_t1(q4h_engine_t *eng, int32_t tok);
int     q4h_m4_decode_cycle_mtp(q4h_engine_t *eng, int32_t last_tok, int n_draft, int32_t *out_emitted);

// 11. TRUE 3-Way Parallel Reverse-Wavefront Single-Pass Prefill:
//     CoreAI ANE (Mixer + ShExp, p256/p64) || Metal 4 NAX GPU (mHC + Router + Routed MoE) || F_NOCACHE NVMe (10 GB ONCE!)
bool q4h_ane_pf_begin(q4h_engine_t *eng, const int32_t *tokens, int n_tokens, int n_tiles);
void q4h_ane_pf_prep_attn(q4h_engine_t *eng, int il);
void q4h_ane_pf_wait_tile_attn_ready(q4h_engine_t *eng, int tile_idx);
void q4h_ane_pf_copy_to_ane_attn(q4h_engine_t *eng, int il, int t_off, int T, int ane_stride, void *ane_cur_fp16);
void q4h_ane_pf_copy_from_ane_attn(q4h_engine_t *eng, int t_off, int T, int ane_stride, const void *ane_out_fp16);
void q4h_ane_pf_submit_tile_ffn_moe(q4h_engine_t *eng, int il, int tile_idx, int t_off, int tile_len);
void q4h_ane_pf_wait_tile_ffn_ready(q4h_engine_t *eng, int tile_idx);
void q4h_ane_pf_copy_to_ane_sh(q4h_engine_t *eng, int t_off, int T, int ane_stride, void *ane_cur_fp16);
void q4h_ane_pf_copy_from_ane_sh(q4h_engine_t *eng, int t_off, int T, int ane_stride, const void *ane_out_fp16);
void q4h_ane_pf_submit_tile_combine_next(q4h_engine_t *eng, int il, int tile_idx, int t_off, int tile_len);
void q4h_ane_pf_sync_all(q4h_engine_t *eng);
void q4h_ane_pf_head_mix(q4h_engine_t *eng, int ane_stride, void *ane_h1_fp16);
void q4h_ane_pf_mtp_prep_block_and_hc_mix(q4h_engine_t *eng, const int32_t *tokens, int t_off, int T, bool use_pending_t0, int ane_stride, void *ane_cur_fp16);
void q4h_ane_pf_end(q4h_engine_t *eng);

// 12. ComputeStream Direct MTLBuffer Hardware ANE<->Metal Chaining + 0-MB mmap Metal 4 Q5_K LM Head:
void *q4h_get_metal_device(q4h_engine_t *eng);
void *q4h_get_metal_queue(q4h_engine_t *eng);
void  q4h_register_metal_buf(q4h_engine_t *eng, const void *ptr, void *mtl_buf);

// Non-blocking hardware-chained Metal encoders on eng->queue (ordered in HW with CoreAI ComputeStream!):
void q4h_hc_mix_to_ane_async(q4h_engine_t *eng, int il, bool is_ffn, int T, int ane_T_stride, void *ane_cur_fp16);
void q4h_mtp_prep_and_hc_mix_async(q4h_engine_t *eng, int32_t tok, int h_src, int trunk_idx, int ane_T_stride, void *ane_cur_fp16);
void q4h_mtp_prep_batch_and_hc_mix_async(q4h_engine_t *eng, const int32_t *toks, int T, bool use_pending_t0, int ane_T_stride, void *ane_cur_fp16);
void q4h_moe_finish_fused_async(
    q4h_engine_t *eng, int il, int T,
    int sh_out_stride, const void *ane_shexp_fp16,
    int next_il, int next_stride, void *next_fp16,
    int mode);
void q4h_qsa_attend_stream(
    q4h_engine_t *eng, int qsa_slot, int pos0, int T,
    const void *q_fp16,  int q_s0,  int q_s1,
    const void *k_fp16,  int k_s0,  int k_s1,
    const void *v_fp16,  int v_s0,  int v_s1,
    const void *iq_fp16, int iq_s0, int iq_s1,
    const void *ik_fp16, int ik_s0,
    void       *out_fp16, int out_s0);
void q4h_qsa_append_kv_only_stream(
    q4h_engine_t *eng, int qsa_slot, int pos0, int T,
    const void *k_fp16,  int k_s0,  int k_s1,
    const void *v_fp16,  int v_s0,  int v_s1,
    const void *ik_fp16, int ik_s0);

// 0-MB dirty mmap(PROT_READ) Q5_K Metal 4 LM Head (frees 382 MB wired ANE RAM + 30 dB exact Q5_K precision!):
bool q4h_gpu_head_init(q4h_engine_t *eng);
// Fused layer 39/40 MoE finish + combine + head_mix + Q5_K lm_head + argmax/margin in ONE Metal CB!
// mode=1: il==39 trunk verify (vocab=248320, last_only=(next_il!=0)); mode=2: il==40 MTP draft (vocab=vocab_limit, T=1, saves mtp_h).
void q4h_moe_finish_and_gpu_head(
    q4h_engine_t *eng, int il, int T,
    int sh_out_stride, const void *ane_shexp_fp16,
    int mode, bool last_only, int vocab_limit,
    int32_t *out_ids, float *out_margin,
    int32_t *out_top5_ids, float *out_top5_vals);
// Standalone head_mix + Q5_K lm_head + top5 from current buf_res_hc (used after 3-way p64 prefill!).
void q4h_gpu_head_after_prefill(
    q4h_engine_t *eng,
    int32_t *out_id,
    int32_t *out_top5_ids, float *out_top5_vals);

// Enable 0-MB dirty mmap Metal GPU ShExp (eliminates 40 ANE ShExp calls/cyc + 126 MB ANE RAM!).
void q4h_set_gpu_shexp(q4h_engine_t *eng, bool enable);

// Zero-RAM GPU GDN prefix commit for rec_next bundles (eliminates 180 MB recAll6!):
//   run_gpu_rec=false (nAcc==5): copies conv_all only (0.08 ms), ANE already wrote exact new_rec!
//   run_gpu_rec=true  (nAcc<5):  copies conv_all + runs 1-CB Metal GPU prefix commit across n_layers (~0.7 ms)!
void q4h_commit_gdn_rec_gpu(
    q4h_engine_t *eng,
    int n_layers, int n_acc, bool run_gpu_rec,
    void *const *conv_dsts, const void *const *conv_all_srcs, int conv_dst_s1, int conv_src_s1,
    const void *const *rec_ins, void *const *rec_outs, int rec_s0, int rec_s1,
    const void *const *kh_srcs, int kh_s0, int kh_s1,
    const void *const *vh_srcs, int vh_s0, int vh_s1,
    const void *const *bg_srcs, int bg_s0, int bg_s1);

// 13. Interleaved Hybrid K CoreAI ANE (INT8 Mode-2) + (40 - K) Metal 4 NAX Engine:
//     Zero duplicate weights, zero duplicate GDN states, zero duplicate QSA KV caches!
bool    q4h_m4_init_hybrid(q4h_engine_t *eng, int max_ctx, uint64_t ane_layer_mask);
// Select the h19p T6 + p128 defaults per session without changing process-wide overrides.
typedef enum {
    Q4H_LONG_AUTO, Q4H_LONG_DUO, Q4H_LONG_DUO_TAIL, Q4H_LONG_DUO_COMPACT,
    Q4H_LONG_DUO_RETRIEVAL
} q4h_long_profile_t;
typedef enum {
    Q4H_KV_FP16 = 0,
    Q4H_KV_K8   = 2,
    Q4H_KV_KV8  = 3
} q4h_kv_fmt_t;
void         q4h_m4_set_kv_fmt(q4h_engine_t *eng, q4h_kv_fmt_t fmt);
q4h_kv_fmt_t q4h_m4_get_kv_fmt(const q4h_engine_t *eng);

bool    q4h_m4_init_hybrid_configured(q4h_engine_t *eng, int max_ctx, uint64_t ane_layer_mask, bool duo,
                                      q4h_long_profile_t profile);
// Lets the CoreAI loader select the matching shared-expert bundle for this session.
bool    q4h_m4_duo_long_active(const q4h_engine_t *eng);
int     q4h_m4_hybrid_prefill_begin(q4h_engine_t *eng, int n_tokens, bool *out_use_seq_pf);
void    q4h_m4_hybrid_plan_passage(q4h_engine_t *eng, const int32_t *tokens, int n);
void    q4h_m4_hybrid_prefill_end(q4h_engine_t *eng, int n_tokens);
// True only when the retrieval preset prepared a compact draft head for this turn.
bool    q4h_m4_hybrid_retrieval_drafts(const q4h_engine_t *eng);
// Split T6 verification is currently enabled only for the single GDN layer at index 0.
bool    q4h_m4_hybrid_split_verify(const q4h_engine_t *eng, int rows);
void    q4h_m4_hybrid_end_decode(q4h_engine_t *eng);
void    q4h_m4_profile_decode_boundary(bool begin);
void    q4h_m4_hybrid_trunk_begin(q4h_engine_t *eng, const int32_t *tokens, int T, bool use_seq_pf);
void    q4h_m4_hybrid_run_gpu_layers(
    q4h_engine_t *eng, int il_start, int il_end,
    int T, int pos0, bool save_gdn_rb,
    bool use_seq_pf, bool seed_slru_from_pf);
void    q4h_m4_hybrid_run_gpu_layer_trunk_only(
    q4h_engine_t *eng, int il, int T, int pos0);
void    q4h_m4_hybrid_gpu_moe_tile_zc(
    q4h_engine_t *eng, int il, int tile_idx, int n_tiles,
    int t_off, int T_tile, int T_full,
    bool early_pf, int n_p64, int p64_stride, int block_t,
    void *const *next_p64_cur_ptrs);
void    q4h_m4_hybrid_ane_pre(
    q4h_engine_t *eng, int il, int T, bool save_gdn_rb,
    int ane_cur_stride, void *ane_cur_fp16);
void    q4h_m4_hybrid_pack_cur(q4h_engine_t *eng, int t_off, int T_blk, int ane_stride, void *ane_cur_fp16);
void    q4h_m4_hybrid_unpack_out(q4h_engine_t *eng, int t_off, int T_blk, int ane_stride, const void *ane_out_fp16);
void    q4h_m4_hybrid_ane_post(
    q4h_engine_t *eng, int il, int T,
    int ane_out_stride, const void *ane_out_fp16,
    bool use_seq_pf, bool seed_slru_from_pf);
void    q4h_m4_hybrid_ane_post_half(
    q4h_engine_t *eng, int il, int t_off, int T_half, int T_full,
    bool is_first_half, bool is_last_half);
void    q4h_m4_hybrid_ane_post_tile(
    q4h_engine_t *eng, int il, int tile_idx, int n_tiles,
    int t_off, int T_tile, int T_full,
    bool early_pf, bool fuse_next_per_tile);
void    q4h_m4_hybrid_ane_pre_zc(
    q4h_engine_t *eng, int il, int T,
    int n_p64, int p64_stride, int block_t, void *const *p64_cur_ptrs);
void    q4h_m4_hybrid_ane_post_tile_zc(
    q4h_engine_t *eng, int il, int tile_idx, int n_tiles,
    int t_off, int T_tile, int T_full,
    bool early_pf, bool fuse_next_per_tile,
    bool run_gpu_gdn_tail,
    int n_p64, int p64_stride, int block_t,
    const void *const *p64_out_ptrs,
    void *const *next_p64_cur_ptrs);
void    q4h_m4_hybrid_wait_next_tile(q4h_engine_t *eng, int il, int tile_idx);
void    q4h_m4_hybrid_set_active_ane_mask(q4h_engine_t *eng, uint64_t active_mask);
typedef void (*q4h_ane_shexp_launch_fn)(void *ctx, int il, int T);
typedef void (*q4h_ane_shexp_wait_fn)(void *ctx);
// Separate p512 or p3072 surfaces for GDN and optional tiled QSA prefill. The
// launch receives a count of independently padded blocks of the registered size.
typedef bool (*q4h_ane_pf_sh_wait_fn)(void *ctx);
bool q4h_m4_hybrid_set_pf_sh(
    q4h_engine_t *eng, void *ctx, q4h_ane_shexp_launch_fn launch_fn,
    q4h_ane_pf_sh_wait_fn wait_fn, int block, int count, void *const *inputs,
    void *const *outputs, int input_stride, int output_stride, bool include_qsa);
void    q4h_m4_hybrid_set_ane_shexp(
    q4h_engine_t *eng, void *ctx,
    q4h_ane_shexp_launch_fn launch_fn,
    q4h_ane_shexp_wait_fn wait_fn,
    void *sh_in_fp16, int sh_in_stride,
    const void *sh_out_fp16, int sh_out_stride);
void    q4h_m4_hybrid_sync_gdn_state(
    q4h_engine_t *eng, int il, bool ane_to_gpu, bool to_rd_ping,
    void *ane_conv_fp16, int conv_s1,
    void *ane_rec_fp16, int rec_s0, int rec_s1);
// Sampling for every trunk token pick; temperature <= 0 restores greedy. Returns false if unavailable (then greedy).
bool    q4h_m4_set_sampling(q4h_engine_t *eng, float temperature, float top_p, int top_k, uint64_t seed);
// Position after the last row of the pass about to run. The noise is keyed by position, so every pass that picks tokens
// must set it: layer 0 may run on the ANE, and a trimmed last layer sees fewer rows. The chained decode steps set it themselves.
void    q4h_m4_sampling_position(q4h_engine_t *eng, int end_pos);
void    q4h_m4_hybrid_trunk_finish(
    q4h_engine_t *eng, int T,
    bool need_logits, bool last_only, bool save_trunk_h,
    int32_t *out_toks,
    int32_t *out_top5_ids, float *out_top5_vals);
void    q4h_m4_hybrid_commit_gpu_gdn(q4h_engine_t *eng, int n_keep, bool full_accept);
int32_t q4h_m4_hybrid_mtp_draft_t1(
    q4h_engine_t *eng, int32_t tok, int pos,
    int h_src, int trunk_idx, float *out_margin);
int     q4h_m4_hybrid_mtp_draft_batch(
    q4h_engine_t *eng, int32_t last_tok, int pos0,
    int max_drafts, float min_margin, float hi_margin,
    int32_t *out_drafts, float *out_margins);   // returns the drafts run, which can stop early on the margins
void    q4h_m4_hybrid_mtp_catchup(
    q4h_engine_t *eng, const int32_t *toks, int T, int pos0,
    bool use_pending_t0, bool from_prefill_step);
void    q4h_m4_hybrid_set_pending_h_prefill(q4h_engine_t *eng, int step);
void    q4h_m4_hybrid_copy_logits_f32(q4h_engine_t *eng, int row_idx, float *out_f32);

// 14. Forge-Style Zero-Copy Multi-Tile Cross-Layer Wavefront Prefill (ANE Mixers || GPU MoE + QSA):
//     Uses 2 ping-pong tile activation slots (wf_res_hc[2], wf_ple_*[2]) + per-layer GDN ping-pong
//     + zero-copy GPU f32<->fp16 IOSurface pack/unpack (ZERO CPU transpose, ZERO per-block loop!).
bool    q4h_m4_wf_begin(q4h_engine_t *eng, int tile_cap);
void    q4h_m4_wf_end(q4h_engine_t *eng, int n_tiles_processed);
void    q4h_m4_wf_tile_embed(q4h_engine_t *eng, int slot, const int32_t *tokens, int T_tile);
void    q4h_m4_wf_gpu_ane_pre_blocks(
    q4h_engine_t *eng, int slot, int il, int T_tile,
    int n_blk, const int32_t *blk_lens, const int32_t *blk_strides,
    void *const *blk_cur_ptrs);
void    q4h_m4_wf_gpu_ane_post_blocks(
    q4h_engine_t *eng, int slot, int il, int T_tile,
    int n_blk, const int32_t *blk_lens, const int32_t *blk_strides,
    const void *const *blk_out_ptrs,
    int next_gpu_end, int pos_tile,
    int next_ane_il, int next_n_blk,
    const int32_t *next_blk_lens, const int32_t *next_blk_strides,
    void *const *next_blk_cur_ptrs);
void    q4h_m4_wf_gpu_run_layers(
    q4h_engine_t *eng, int slot, int il_start, int il_end,
    int T_tile, int pos_tile,
    int next_ane_il, int next_n_blk,
    const int32_t *next_blk_lens, const int32_t *next_blk_strides,
    void *const *next_blk_cur_ptrs);
void    q4h_m4_wf_qsa_attend_blocks(
    q4h_engine_t *eng, int qsa_slot, int pos_tile, int n_blk,
    const int32_t *blk_lens,
    const void *const *q_ptrs, int q_s0, int q_s1,
    const void *const *k_ptrs, int k_s0, int k_s1,
    const void *const *v_ptrs, int v_s0, int v_s1,
    const void *const *iq_ptrs, int iq_s0, int iq_s1,
    const void *const *ik_ptrs, int ik_s0,
    void *const *ao_ptrs, int ao_s1);
void    q4h_m4_wf_tile_finish(
    q4h_engine_t *eng, int slot, int T_tile,
    bool need_logits, bool save_for_mtp, int32_t *out_tok);

// Prefix state snapshot (.q4state): saves/restores full recurrent GDN + QSA KV + PLE + token_history + ANE GDN blob (~44 MiB @ 512 tok, ~15 ms restore).
bool    q4h_m4_save_prefix_state(
    q4h_engine_t *eng, const char *path,
    int pos, uint64_t prefix_hash,
    const void *ane_blob, size_t ane_blob_bytes);
bool    q4h_m4_load_prefix_state(
    q4h_engine_t *eng, const char *path,
    uint64_t expected_hash,
    void *ane_blob_out, size_t expected_ane_blob_bytes,
    int *out_pos);

// Fast in-RAM prompt-end GDN/PLE snapshot for OpenAI Server Mode (`pi` tool-loop prefix reuse):
// Snapshots only the ~33 MiB recurrent GDN + PLE + token_history state (~1 ms memcpy, 0 bytes KV copied)
// so follow-up turns that re-render the previous assistant message still reuse 100% of the prompt KV cache!
bool    q4h_m4_snapshot_prompt_state(q4h_engine_t *eng, int pos);
bool    q4h_m4_restore_prompt_state(q4h_engine_t *eng, int expected_pos);
void    q4h_m4_clear_prompt_snapshot(q4h_engine_t *eng);

// Reactive emergency cold-tail SLRU trim (keeps full SLRU capacity untouched; MADV_FREE_REUSABLE only on coldest CRF tail).
// pressure_level: 0 = background/proactive, 1 = OS warning (gentle), 2 = OS critical (obeys vm-pageshortage even when avail >= 1500 MiB),
//                 3 = repeated/escalated OS critical (steps down further to prevent Jetsam).
// Returns reclaimed MiB (0.0 if nothing to trim).
double  q4h_m4_trim_cold_slru(q4h_engine_t *eng, double target_avail_mb, double min_keep_frac);
double  q4h_m4_trim_cold_slru_ex(q4h_engine_t *eng, double target_avail_mb, double min_keep_frac, int pressure_level);

// Dynamic KV-cache <-> Streaming SLRU cache sharing:
// Keeps 100% SLRU capacity while context pos <= 16384; as pos grows past 16K in 4K steps,
// proportionally trims & MADV_FREE_REUSABLEs only the coldest SLRU tail slots to offset
// demand-paged QSA KV growth (22 KiB/tok). Restores 100% SLRU capacity on q4h_m4_reset().
// Returns reclaimed MiB (0.0 on fast-path no-op).
double  q4h_m4_sync_kv_slru_budget(q4h_engine_t *eng, int current_pos);

// Relaxes any post-trim soft slot cap once cooldown has elapsed and iOS memory headroom is healthy.
void    q4h_m4_maybe_relax_slru_cap(q4h_engine_t *eng);

// Reports summed trunk SLRU slot counts (filled, soft-capped active limit, total capacity).
void    q4h_m4_slru_fill_info(q4h_engine_t *eng, int *out_filled, int *out_active, int *out_total);

// Unconditionally releases any mlock'd SLRU expert cache pages back to XNU (safe on background, Safari, memory pressure, or teardown).
void    q4h_m4_unlock_slab(q4h_engine_t *eng);

// Configures expert-cache mlock pinning mode (bitmask: 1=prefill seeds, 16=decode fill; 0=off) and byte cap in MiB.
void    q4h_m4_set_lock_slab(q4h_engine_t *eng, int mode, int cap_mib);

// Configures opt-in ProMoE-style preemptible speculative expert prefetch for interactive decode:
//   0 = Off (0 MB overhead)
//   1 = D1 Adaptive (history12 91% cutoff, cap=6, chunk=0, 4 workers, pure-EMA gate — default)
//   2 = D1 Always (history12 82% cutoff, cap=6, chunk=0, 4 workers, vacant zero-copy, steady always-on)
//   3 = D2 Wide (wide_d2, cap=8, 128 KiB cross-bank pause-resume, 4 workers, adaptive)
// Explicit Q4H_NEXT_MISSES / Q4H_NEXT_HITS env vars always take precedence for CLI benchmarks.
void    q4h_m4_set_preempt_prefetch(q4h_engine_t *eng, int mode);

// Returns current system-wide kernel wired memory as a fraction of physical RAM (0.0 on error).
double  q4h_m4_system_wired_frac(void);

// Reports live all-resident expert preload progress during q4h_init (total_layers > 0 while/after preloading).
void    q4h_get_preload_progress(int *out_done_layers, int *out_total_layers, double *out_bytes_loaded, double *out_bytes_total);

// Requests cooperative cancellation of an in-progress q4h_init / q4h_m4_init_hybrid_configured call.
void    q4h_set_init_cancel(bool cancel);

// Optional KV cache budget hint (MiB) set immediately before q4h_init so macOS resident/streaming
// auto-sizing accounts for the selected context window and KV format (FP16 / K8 / KV8).
void    q4h_set_init_kv_hint_mib(int kv_mib);

// Query actual loaded model memory metrics (returns false if eng == NULL).
bool    q4h_get_model_mem_info(const q4h_engine_t *eng, double *out_experts_mib, double *out_dense_mib,
                               bool *out_all_resident, bool *out_mmap_direct);

// Native Multimodal Vision Adapter support (Qwen4-35B-A3B ViT-27L + interleaved MRoPE [11, 11, 10]):
// Register encoded visual token spans [token_start, token_start + token_count) before prefill so
// embedding gather injects the CoreAI Vision embeddings directly into res_hc + MTP40 tok_emb_bf16
// and computes exact 3D MRoPE positions (t, h, w) + mrope_delta for all subsequent text/decode tokens.
void    q4h_m4_clear_vision_spans(q4h_engine_t *eng);
void    q4h_m4_add_vision_span(q4h_engine_t *eng, int token_start, int token_count,
                               int grid_h, int grid_w, const float *emb_f32);
int32_t q4h_m4_get_mrope_delta(q4h_engine_t *eng);
void    q4h_m4_set_mrope_delta(q4h_engine_t *eng, int32_t delta);
void    q4h_fill_mrope_fp16(q4h_engine_t *eng, int pos_start, int T, void *cos_fp16, void *sin_fp16);

// GPU-Chained single-wait decode step: Verify -> Accept/Reject -> Rollback || Catchup -> Gated Draft (zero Handoff #1!).
// Returns >= 0 (number of raw drafts written to out_drafts/out_margins) on success, or -1 if caller should fall back.
int     q4h_m4_hybrid_decode_step_chained(
    q4h_engine_t *eng,
    const int32_t *verify_toks, int T, int pos0, int max_keep,
    int max_drafts, float min_margin, float hi_margin,
    int32_t *out_n_acc,
    int32_t *out_tgt_preds,
    int32_t *out_drafts,
    float   *out_margins);

// Drafts copied from repeated text (Q4H_CONTEXT_COPY=1).
bool    q4h_m4_copy_enabled(void);
int     q4h_m4_copy_propose(q4h_engine_t *eng, int32_t last_tok, int32_t head_tok, int max_drafts,
                            int pos0, int32_t *out_drafts, bool *out_was_short);
void    q4h_m4_copy_outcome(q4h_engine_t *eng, bool used_copy, bool was_short, int n_drafted, int n_accepted);
void    q4h_m4_copy_print_stats(q4h_engine_t *eng);
int     q4h_m4_hybrid_decode_step_copied(
    q4h_engine_t *eng,
    const int32_t *verify_toks, int T, int pos0, int max_keep, bool kv_has_pos0,
    int32_t *out_n_acc,
    int32_t *out_tgt_preds);

#ifdef __cplusplus
}
#endif
