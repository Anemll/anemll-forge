#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"
#include "common.h"

struct PleHookCtx {
    int mode = 0; // 0=IQ4_NL (untouched), 1=VQ 2x64 (8.0GB), 2=VQ 4x256 (5.44GB), 3=Zero-PLE (0GB)
    std::vector<float> cb_2x64;  // 64 * 2
    std::vector<float> cb_4x256; // 256 * 4
    uint64_t rows_transformed = 0;
};

static inline float fp16_round(float x) {
    __fp16 h = (__fp16)x;
    return (float)h;
}

static void quant_dequant_row_vq(float *row, int dim, const float *cb, int K, int d) {
    // Row RMS scale in FP16 (matches bench_ple_vq2x16.py)
    double ss = 0.0;
    for (int i = 0; i < dim; i++) ss += (double)row[i] * (double)row[i];
    float scale = fp16_round((float)std::sqrt(ss / dim));
    if (scale < 1e-7f) return;
    float inv_s = 1.0f / scale;

    for (int i = 0; i < dim; i += d) {
        float x[4] = {0, 0, 0, 0};
        for (int j = 0; j < d; j++) x[j] = row[i + j] * inv_s;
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
        for (int j = 0; j < d; j++) row[i + j] = bc[j] * scale;
    }
}

static bool ple_cb_eval(struct ggml_tensor *t, bool ask, void *user_data) {
    PleHookCtx *hc = (PleHookCtx *)user_data;
    if (hc->mode == 0) return true;
    if (ask) {
        return t && t->name[0] && std::strcmp(t->name, "ple_embd") == 0;
    }
    if (!t || std::strcmp(t->name, "ple_embd") != 0) return true;
    // t is [2048, n_tokens] = 16 heads * 128 dim per token, float32
    const size_t nbytes = ggml_nbytes(t);
    const size_t n_floats = nbytes / sizeof(float);
    std::vector<float> buf(n_floats);
    ggml_backend_tensor_get(t, buf.data(), 0, nbytes);
    const size_t n_rows = n_floats / 128;
    if (hc->mode == 3) {
        std::fill(buf.begin(), buf.end(), 0.0f);
    } else if (hc->mode == 1) {
        for (size_t r = 0; r < n_rows; r++) {
            quant_dequant_row_vq(buf.data() + r * 128, 128, hc->cb_2x64.data(), 64, 2);
        }
    } else if (hc->mode == 2) {
        for (size_t r = 0; r < n_rows; r++) {
            quant_dequant_row_vq(buf.data() + r * 128, 128, hc->cb_4x256.data(), 256, 4);
        }
    }
    hc->rows_transformed += n_rows;
    ggml_backend_tensor_set(t, buf.data(), 0, nbytes);
    return true;
}

static void eval_text_logits(
        llama_context *ctx,
        const llama_vocab *vocab,
        const std::vector<llama_token> &toks,
        std::vector<std::vector<float>> &all_logprobs,
        double &nll_out) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const int n = (int)toks.size();
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int chunk = 128;
    all_logprobs.clear();
    all_logprobs.resize(n - 1);
    double nll = 0.0;

    for (int i = 0; i < n - 1; i += chunk) {
        int m = std::min(chunk, (n - 1) - i);
        common_batch cb(ctx);
        for (int j = 0; j < m; j++) {
            cb.add(toks[i + j], i + j, 0, true);
        }
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get());
        if (rc != 0) { fprintf(stderr, "eval failed rc=%d\n", rc); exit(1); }
        for (int j = 0; j < m; j++) {
            const float *lg = llama_get_logits_ith(ctx, j);
            float mx = lg[0];
            for (int v = 1; v < n_vocab; v++) if (lg[v] > mx) mx = lg[v];
            double sum_exp = 0.0;
            for (int v = 0; v < n_vocab; v++) sum_exp += std::exp((double)(lg[v] - mx));
            float lse = mx + (float)std::log(sum_exp);
            all_logprobs[i + j].resize(n_vocab);
            for (int v = 0; v < n_vocab; v++) all_logprobs[i + j][v] = lg[v] - lse;
            llama_token target = toks[i + j + 1];
            nll -= (double)all_logprobs[i + j][target];
        }
    }
    nll_out = nll / (n - 1);
}

int main(int argc, char **argv) {
    const char *model_path = "/Volumes/SSD4TB/Qwen4-35B-A3B/ista_iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    const char *ple_path   = "/Volumes/SSD4TB/Qwen4-35B-A3B/engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file";
    const char *cb_path    = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ista_m6/ple_codebooks.bin";
    (void)argc; (void)argv;

    PleHookCtx hc;
    FILE *fp = fopen(cb_path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", cb_path); return 1; }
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
    mparams.load_mtp = false;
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
    cparams.cb_eval = ple_cb_eval;
    cparams.cb_eval_user_data = &hc;

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 1;
    const llama_vocab *vocab = llama_model_get_vocab(model);

    // Multi-domain evaluation corpus: C11 systems code + NVMe/B+tree prose + MoE math + factual trivia
    std::string eval_text =
        "/* Lock-free SPSC ring buffer in C11 using acquire/release atomics */\n"
        "#include <stdatomic.h>\n#include <stdbool.h>\n#include <stddef.h>\n"
        "typedef struct {\n"
        "    _Alignas(64) atomic_size_t head;\n"
        "    _Alignas(64) atomic_size_t tail;\n"
        "    size_t mask;\n"
        "    int *buf;\n"
        "} spsc_t;\n"
        "bool spsc_push(spsc_t *q, int val) {\n"
        "    size_t h = atomic_load_explicit(&q->head, memory_order_relaxed);\n"
        "    size_t t = atomic_load_explicit(&q->tail, memory_order_acquire);\n"
        "    if (h - t > q->mask) return false;\n"
        "    q->buf[h & q->mask] = val;\n"
        "    atomic_store_explicit(&q->head, h + 1, memory_order_release);\n"
        "    return true;\n"
        "}\n\n"
        "In a B+ tree with 16 KiB pages and 16-byte key/pointer entries, each internal node holds roughly 1,000 keys, "
        "giving a fan-out of 1,000. For 100 million keys, tree height is ceil(log_1000(1e8)) = 3 levels, requiring at most "
        "3 NVMe page reads instead of log_2(1e8) = 27 random reads for a binary search tree. For write-heavy workloads, "
        "LSM trees convert random writes into sequential SSTable flushes at the cost of read and space amplification.\n\n"
        "Consider a 40-layer Mixture-of-Experts transformer with 256 routed experts per layer, top-8 activation, hidden "
        "dimension 2048, and expert intermediate width 512. Each routed expert has 3 * 2048 * 512 = 3,145,728 parameters. "
        "At 2.75 bits per weight, all 10,240 experts occupy roughly 10.08 GB on flash storage, while a 3.2 GB wired GPU "
        "SLRU cache achieves approximately 90% hit rate, reducing per-token NAND traffic from 315 MB to 32.6 MB.\n\n"
        "The capital of Japan is Tokyo, the Treaty of Westphalia was signed in 1648, the chemical symbol for tungsten is W, "
        "and the speed of light in vacuum is exactly 299,792,458 meters per second.\n";

    std::vector<llama_token> toks(1024);
    int n_toks = llama_tokenize(vocab, eval_text.c_str(), (int)eval_text.size(), toks.data(), (int)toks.size(), true, true);
    toks.resize(n_toks);
    printf("=== End-to-End Qwen4-35B-A3B (ISTA 2.75 bpw) PLE Precision Sweep (%d tokens) ===\n", n_toks);

    const char *names[4] = {
        "IQ4_NL  (11.52 GB, baseline)",
        "VQ 2x64 ( 8.00 GB, 3.12 bpw)",
        "VQ 4x256( 5.44 GB, 2.12 bpw)",
        "Zero-PLE( 0.00 GB, ablation)"
    };
    std::vector<std::vector<float>> ref_lp;
    double ref_nll = 0.0;

    for (int m = 0; m < 4; m++) {
        hc.mode = m;
        hc.rows_transformed = 0;
        std::vector<std::vector<float>> lp;
        double nll = 0.0;
        eval_text_logits(ctx, vocab, toks, lp, nll);
        double ppl = std::exp(nll);
        if (m == 0) {
            ref_lp = std::move(lp);
            ref_nll = nll;
            printf("  %-30s | PPL = %6.3f | dPPL =  +0.00%% | Mean KL = 0.0000 | Top-1 = 100.0%% | rows=%llu\n",
                   names[m], ppl, (unsigned long long)hc.rows_transformed);
        } else {
            double kl_sum = 0.0;
            int top1_match = 0;
            int n_pos = (int)lp.size();
            int n_vocab = (int)lp[0].size();
            for (int i = 0; i < n_pos; i++) {
                const auto &p = ref_lp[i];
                const auto &q = lp[i];
                int bp = 0, bq = 0;
                double kl = 0.0;
                for (int v = 0; v < n_vocab; v++) {
                    if (p[v] > p[bp]) bp = v;
                    if (q[v] > q[bq]) bq = v;
                    double pv = std::exp((double)p[v]);
                    if (pv > 1e-12) kl += pv * ((double)p[v] - (double)q[v]);
                }
                kl_sum += kl;
                if (bp == bq) top1_match++;
            }
            double dppl = (ppl / std::exp(ref_nll) - 1.0) * 100.0;
            printf("  %-30s | PPL = %6.3f | dPPL = %+6.2f%% | Mean KL = %6.4f | Top-1 = %5.1f%% | rows=%llu\n",
                   names[m], ppl, dppl, kl_sum / n_pos, 100.0 * top1_match / n_pos,
                   (unsigned long long)hc.rows_transformed);
        }
        fflush(stdout);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
