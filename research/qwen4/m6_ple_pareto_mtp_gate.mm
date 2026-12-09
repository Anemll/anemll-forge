#import <Foundation/Foundation.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"
#include "common.h"
#include "speculative.h"

static constexpr uint64_t BF16_PLE_OFF = 24389828608ULL; // exact offset in Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf

struct ParetoCtx {
    int mode = 0; // 0=BF16 ref, 1=IQ4_NL native, 2=BF16->VQ 2x64 LS (8.00 GB), 3=BF16->VQ 4x256 4x32 LS (6.40 GB), 4=BF16->VQ 4x256 LS (5.44 GB)
    int bf16_fd = -1;
    std::vector<float> cb_2x64;  // 64 * 2
    std::vector<float> cb_4x256; // 256 * 4
    uint64_t rows_served = 0;
};

static inline float fp16_round(float x) {
    __fp16 h = (__fp16)x;
    return (float)h;
}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16;
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

static void read_bf16_row(int fd, int32_t row_id, float *dst128) {
    uint16_t raw[128];
    off_t off = (off_t)(BF16_PLE_OFF + (uint64_t)row_id * 256ULL);
    if (::pread(fd, raw, 256, off) != 256) {
        std::memset(dst128, 0, 128 * sizeof(float));
        return;
    }
    for (int i = 0; i < 128; i++) dst128[i] = bf16_to_f32(raw[i]);
}

static void quant_vq_ls_block(float *blk, int len, const float *cb, int K, int d) {
    double ss = 0.0;
    for (int i = 0; i < len; i++) ss += (double)blk[i] * (double)blk[i];
    float rms = (float)std::sqrt(ss / len);
    if (rms < 1e-7f) {
        std::memset(blk, 0, len * sizeof(float));
        return;
    }
    float inv_r = 1.0f / rms;
    float c_rec[128];
    for (int i = 0; i < len; i += d) {
        float x[4] = {0, 0, 0, 0};
        for (int j = 0; j < d; j++) x[j] = blk[i + j] * inv_r;
        int best_k = 0;
        float best_d2 = 1e30f;
        for (int k = 0; k < K; k++) {
            const float *c = cb + k * d;
            float d2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = x[j] - c[j];
                d2 += diff * diff;
            }
            if (d2 < best_d2) { best_d2 = d2; best_k = k; }
        }
        const float *bc = cb + best_k * d;
        for (int j = 0; j < d; j++) c_rec[i + j] = bc[j];
    }
    // Least-squares optimal scale stored in FP16: s_ls = (x . c) / (c . c)
    double num = 0.0, den = 0.0;
    for (int i = 0; i < len; i++) {
        num += (double)blk[i] * (double)c_rec[i];
        den += (double)c_rec[i] * (double)c_rec[i];
    }
    float s_ls = (den > 1e-12) ? fp16_round((float)(num / den)) : 0.0f;
    for (int i = 0; i < len; i++) blk[i] = c_rec[i] * s_ls;
}

static bool pareto_cb_eval(struct ggml_tensor *t, bool ask, void *user_data) {
    ParetoCtx *hc = (ParetoCtx *)user_data;
    if (hc->mode == 1) return true; // native IQ4_NL untouched
    if (ask) {
        return t && t->name[0] && std::strcmp(t->name, "ple_embd") == 0;
    }
    if (!t || std::strcmp(t->name, "ple_embd") != 0) return true;

    ggml_tensor *node = t->src[0];
    while (node && node->op != GGML_OP_GET_ROWS) node = node->src[0];
    if (!node || !node->src[1]) return true;
    ggml_tensor *rows_t = node->src[1];
    const size_t n_rows = ggml_nelements(rows_t);
    std::vector<int32_t> row_ids(n_rows);
    ggml_backend_tensor_get(rows_t, row_ids.data(), 0, n_rows * sizeof(int32_t));

    std::vector<float> buf(n_rows * 128);
    for (size_t r = 0; r < n_rows; r++) {
        float *row = buf.data() + r * 128;
        read_bf16_row(hc->bf16_fd, row_ids[r], row);
        if (hc->mode == 2) {
            quant_vq_ls_block(row, 128, hc->cb_2x64.data(), 64, 2);
        } else if (hc->mode == 3) {
            for (int b = 0; b < 4; b++) {
                quant_vq_ls_block(row + b * 32, 32, hc->cb_4x256.data(), 256, 4);
            }
        } else if (hc->mode == 4) {
            quant_vq_ls_block(row, 128, hc->cb_4x256.data(), 256, 4);
        }
    }
    hc->rows_served += n_rows;
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(float));
    return true;
}

static llama_token argmax_logits(const float *lg, int n_vocab) {
    int best = 0;
    float best_v = lg[0];
    for (int v = 1; v < n_vocab; v++) if (lg[v] > best_v) { best_v = lg[v]; best = v; }
    return best;
}

static void eval_corpus(
        llama_context *ctx,
        const llama_vocab *vocab,
        const std::vector<llama_token> &toks,
        std::vector<std::vector<float>> &lp_out,
        std::vector<double> &nll_pos) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const int n = (int)toks.size();
    const int n_vocab = llama_vocab_n_tokens(vocab);
    lp_out.assign(n - 1, {});
    nll_pos.assign(n - 1, 0.0);
    const int chunk = 128;
    for (int i = 0; i < n - 1; i += chunk) {
        int m = std::min(chunk, (n - 1) - i);
        common_batch cb(ctx);
        for (int j = 0; j < m; j++) cb.add(toks[i + j], i + j, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get()) != 0) exit(1);
        for (int j = 0; j < m; j++) {
            const float *lg = llama_get_logits_ith(ctx, j);
            float mx = lg[0];
            for (int v = 1; v < n_vocab; v++) if (lg[v] > mx) mx = lg[v];
            double se = 0.0;
            for (int v = 0; v < n_vocab; v++) se += std::exp((double)(lg[v] - mx));
            float lse = mx + (float)std::log(se);
            lp_out[i + j].resize(n_vocab);
            for (int v = 0; v < n_vocab; v++) lp_out[i + j][v] = lg[v] - lse;
            nll_pos[i + j] = -(double)lp_out[i + j][toks[i + j + 1]];
        }
    }
}

struct MtpRes {
    double mean_committed = 0.0;
    double acc_pct = 0.0;
    double d1 = 0.0, d2 = 0.0, d3 = 0.0;
    int cycles = 0;
    std::vector<llama_token> toks;
};

static MtpRes eval_mtp3(
        llama_context *ctx,
        llama_context *ctx_dft,
        common_speculative *spec,
        const llama_vocab *vocab,
        const std::string &prompt,
        int n_gen) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_memory_clear(llama_get_memory(ctx_dft), true);
    std::vector<llama_token> ptoks(2048);
    int np = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), ptoks.data(), (int)ptoks.size(), false, true);
    ptoks.resize(np);

    common_batch pb(ctx);
    for (int i = 0; i < np; i++) pb.add(ptoks[i], i, 0, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, pb.get()) != 0) exit(1);
    if (!common_speculative_process(spec, pb)) exit(1);
    common_speculative_begin(spec, 0, ptoks);

    const int n_vocab = llama_vocab_n_tokens(vocab);
    MtpRes res;
    llama_token cur = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab);
    res.toks.push_back(cur);
    llama_tokens all_p = ptoks;
    int cur_pos = np;
    int n_drafted = 0, n_acc = 0;
    int pos_acc[3] = {0, 0, 0};

    while ((int)res.toks.size() < n_gen) {
        if (llama_vocab_is_eog(vocab, cur)) break;
        int rem = n_gen - (int)res.toks.size();
        int n_try = std::min(3, std::max(0, rem - 1));
        llama_tokens draft;
        if (n_try > 0) {
            auto &dp = common_speculative_get_draft_params(spec, 0);
            dp.drafting = true; dp.n_max = n_try; dp.pos0 = cur_pos;
            dp.id_last = cur; dp.prompt = &all_p; dp.result = &draft; dp.temp = 0.0f;
            common_speculative_draft(spec);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, cur_pos, -1);
        }
        common_batch vb(ctx);
        vb.add(cur, cur_pos, 0, true);
        for (size_t k = 0; k < draft.size(); k++) vb.add(draft[k], cur_pos + 1 + (int)k, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, vb.get()) != 0) exit(1);
        if (!common_speculative_process(spec, vb)) exit(1);

        std::vector<llama_token> acc;
        acc.push_back(argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab));
        for (size_t k = 0; k < draft.size(); k++) {
            if (acc.back() == draft[k]) {
                acc.push_back(argmax_logits(llama_get_logits_ith(ctx, (int)k + 1), n_vocab));
            } else break;
        }
        int n_d_acc = (int)acc.size() - 1;
        res.cycles++;
        n_drafted += (int)draft.size();
        n_acc += n_d_acc;
        for (int k = 0; k < n_d_acc && k < 3; k++) pos_acc[k]++;

        all_p.push_back(cur);
        for (int k = 0; k < n_d_acc; k++) all_p.push_back(draft[k]);
        cur_pos += (int)acc.size();
        llama_memory_seq_rm(llama_get_memory(ctx), 0, cur_pos, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, cur_pos, -1);
        common_speculative_accept(spec, 0, (int)acc.size());
        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, cur_pos, -1);

        for (llama_token tk : acc) {
            if ((int)res.toks.size() >= n_gen) break;
            res.toks.push_back(tk);
            if (llama_vocab_is_eog(vocab, tk)) break;
        }
        cur = res.toks.back();
    }
    res.mean_committed = res.cycles ? (double)(res.toks.size() - 1) / res.cycles : 0.0;
    res.acc_pct = n_drafted ? 100.0 * n_acc / n_drafted : 0.0;
    if (res.cycles) {
        res.d1 = (double)pos_acc[0] / res.cycles;
        res.d2 = (double)pos_acc[1] / res.cycles;
        res.d3 = (double)pos_acc[2] / res.cycles;
    }
    return res;
}

int main() {
    const char *model_path = "/Volumes/SSD4TB/Qwen4-35B-A3B/ista_iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    const char *ple_path   = "/Volumes/SSD4TB/Qwen4-35B-A3B/engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file";
    const char *bf16_path  = "/Volumes/SSD4TB/Qwen4-35B-A3B/ds4/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf";
    const char *cb_path    = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ista_m6/ple_codebooks.bin";

    ParetoCtx hc;
    hc.bf16_fd = ::open(bf16_path, O_RDONLY);
    if (hc.bf16_fd < 0) { fprintf(stderr, "Cannot open BF16 GGUF\n"); return 1; }
    FILE *fp = fopen(cb_path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open codebooks\n"); return 1; }
    uint32_t hdr[4];
    fread(hdr, sizeof(uint32_t), 4, fp);
    hc.cb_2x64.resize(64 * 2);
    hc.cb_4x256.resize(256 * 4);
    fread(hc.cb_2x64.data(), sizeof(float), 64 * 2, fp);
    fread(hc.cb_4x256.data(), sizeof(float), 256 * 4, fp);
    fclose(fp);

    llama_backend_init();
    std::vector<llama_model_tensor_buft_override> overrides = {
        { "per_layer_token_embd\\.weight", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
    mparams.load_mtp = true;
    mparams.tensor_buft_overrides = overrides.data();

    const char *splits[2] = { model_path, ple_path };
    llama_model *model = llama_model_load_from_splits(splits, 2, mparams);
    if (!model) return 1;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 128;
    cparams.n_ubatch = 128;
    cparams.n_threads = 6;
    cparams.n_threads_batch = 6;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.n_rs_seq = 3;
    cparams.cb_eval = pareto_cb_eval;
    cparams.cb_eval_user_data = &hc;

    llama_context *ctx = llama_init_from_model(model, cparams);
    llama_context_params dparams = cparams;
    dparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    dparams.n_rs_seq = 0;
    dparams.ctx_other = ctx;
    llama_context *ctx_dft = llama_init_from_model(model, dparams);
    common_params_speculative sparams;
    sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    sparams.draft.n_max = 3; sparams.draft.n_min = 0; sparams.draft.p_min = 0.0f;
    sparams.draft.ctx_tgt = ctx; sparams.draft.ctx_dft = ctx_dft; sparams.draft.backend_sampling = false;
    common_speculative *spec = common_speculative_init(sparams, 1);

    const llama_vocab *vocab = llama_model_get_vocab(model);

    // Load exact llama.cpp/grammars/json.gbnf
    FILE *gf = fopen("/Volumes/SSD4TB/src/llama.cpp/grammars/json.gbnf", "rb");
    std::string gbnf(4096, '\0');
    size_t gn = gf ? fread(gbnf.data(), 1, gbnf.size(), gf) : 0;
    if (gf) fclose(gf);
    gbnf.resize(gn);

    // Find exact token span of the 17-token comment line in json.gbnf!
    std::string comment_marker = "# Optional space:";
    size_t cpos = gbnf.find(comment_marker);
    std::string gbnf_prefix = gbnf.substr(0, cpos);
    std::string gbnf_comment = gbnf.substr(cpos, gbnf.find('\n', cpos) - cpos);

    std::vector<llama_token> gtoks(1024), ptoks(1024), ctoks(1024);
    int ng = llama_tokenize(vocab, gbnf.c_str(), (int)gbnf.size(), gtoks.data(), 1024, true, true);
    gtoks.resize(ng);
    int np_pre = llama_tokenize(vocab, gbnf_prefix.c_str(), (int)gbnf_prefix.size(), ptoks.data(), 1024, true, true);
    int nc_len = llama_tokenize(vocab, gbnf_comment.c_str(), (int)gbnf_comment.size(), ctoks.data(), 1024, false, true);
    int c_start = np_pre - 1;
    int c_end = std::min(ng - 1, c_start + nc_len);
    printf("=== json.gbnf Regression Test: total_toks=%d | 17-tok comment span=[%d..%d) (%d preds) ===\n",
           ng, c_start, c_end, c_end - c_start);

    const char *mnames[5] = {
        "BF16 ref        (40.96 GB)",
        "IQ4_NL          (11.52 GB)",
        "VQ 2x64 LS      ( 8.00 GB)",
        "VQ 4x256 4x32LS ( 6.40 GB)",
        "VQ 4x256 LS     ( 5.44 GB)"
    };

    std::vector<std::vector<float>> bf16_lp;
    std::vector<double> bf16_nll;

    printf("\n--- [1] Exact llama.cpp/grammars/json.gbnf + 17-Token Verbatim Comment Gate ---\n");
    for (int m = 0; m < 5; m++) {
        hc.mode = m; hc.rows_served = 0;
        std::vector<std::vector<float>> lp;
        std::vector<double> nll_p;
        eval_corpus(ctx, vocab, gtoks, lp, nll_p);
        double tot_nll = 0.0, com_nll = 0.0, rest_nll = 0.0;
        int n_com = 0, n_rest = 0;
        for (int i = 0; i < (int)nll_p.size(); i++) {
            tot_nll += nll_p[i];
            if (i >= c_start && i < c_end) { com_nll += nll_p[i]; n_com++; }
            else { rest_nll += nll_p[i]; n_rest++; }
        }
        double ppl_all = std::exp(tot_nll / nll_p.size());
        double ppl_com = std::exp(com_nll / std::max(1, n_com));
        double ppl_rest = std::exp(rest_nll / std::max(1, n_rest));

        if (m == 0) {
            bf16_lp = lp; bf16_nll = nll_p;
            printf("  %-27s | All PPL=%6.3f | 17-tok Comment PPL=%6.2f | Rest PPL=%6.3f | KL_vs_BF16=0.0000 | Top1=100.0%%\n",
                   mnames[m], ppl_all, ppl_com, ppl_rest);
        } else {
            double kl_sum = 0.0; int top1 = 0;
            int n_v = (int)lp[0].size();
            for (int i = 0; i < (int)lp.size(); i++) {
                int bp = 0, bq = 0; double kl = 0.0;
                for (int v = 0; v < n_v; v++) {
                    if (bf16_lp[i][v] > bf16_lp[i][bp]) bp = v;
                    if (lp[i][v] > lp[i][bq]) bq = v;
                    double pv = std::exp((double)bf16_lp[i][v]);
                    if (pv > 1e-12) kl += pv * ((double)bf16_lp[i][v] - (double)lp[i][v]);
                }
                kl_sum += kl; if (bp == bq) top1++;
            }
            printf("  %-27s | All PPL=%6.3f | 17-tok Comment PPL=%6.2f | Rest PPL=%6.3f | KL_vs_BF16=%6.4f | Top1=%5.1f%%\n",
                   mnames[m], ppl_all, ppl_com, ppl_rest, kl_sum / lp.size(), 100.0 * top1 / lp.size());
        }
        fflush(stdout);
    }

    // [2] MTP3 Acceptance Gate on C11 Code (n=128) & Prose (n=96)
    std::string p_code =
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nImplement a lock-free SPSC ring buffer in C11 with acquire/release atomics, cache-line padding, push/pop API, and unit tests for wraparound and full/empty edge cases.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";
    std::string p_prose =
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nIn one concise paragraph, explain why a B+ tree reduces NVMe SSD reads compared to a binary search tree for 100 million keys with 16 KiB pages.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";

    printf("\n--- [2] Dec 7 Built-in MTP3 Acceptance Gate (C11 Code n=128 & Prose n=96) ---\n");
    for (int m = 0; m < 5; m++) {
        hc.mode = m;
        MtpRes rc = eval_mtp3(ctx, ctx_dft, spec, vocab, p_code, 128);
        MtpRes rp = eval_mtp3(ctx, ctx_dft, spec, vocab, p_prose, 96);
        printf("  %-27s | CODE: %.2f tok/cyc (%.1f%%, %.2f/%.2f/%.2f) | PROSE: %.2f tok/cyc (%.1f%%, %.2f/%.2f/%.2f)\n",
               mnames[m],
               rc.mean_committed, rc.acc_pct, rc.d1, rc.d2, rc.d3,
               rp.mean_committed, rp.acc_pct, rp.d1, rp.d2, rp.d3);
        fflush(stdout);
    }

    common_speculative_free(spec);
    llama_free(ctx_dft);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    ::close(hc.bf16_fd);
    return 0;
}
