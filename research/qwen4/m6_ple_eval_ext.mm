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
    int mode = 0; // 0=IQ4_NL, 1=VQ 2x64 (8.00 GB), 2=VQ 4x256 (5.44 GB), 3=Zero-PLE (0 GB)
    std::vector<float> cb_2x64;
    std::vector<float> cb_4x256;
    uint64_t rows_transformed = 0;
};

static inline float fp16_round(float x) {
    __fp16 h = (__fp16)x;
    return (float)h;
}

static void quant_dequant_row_vq(float *row, int dim, const float *cb, int K, int d) {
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

static llama_token argmax_logits(const float *lg, int n_vocab) {
    int best = 0;
    float best_v = lg[0];
    for (int v = 1; v < n_vocab; v++) {
        if (lg[v] > best_v) { best_v = lg[v]; best = v; }
    }
    return best;
}

static std::string run_greedy(
        llama_context *ctx,
        const llama_vocab *vocab,
        const std::string &prompt,
        int n_gen,
        std::vector<llama_token> &out_toks) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<llama_token> ptoks(8192);
    int n_ptoks = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), ptoks.data(), (int)ptoks.size(), false, true);
    ptoks.resize(n_ptoks);

    const int chunk = 256;
    for (int i = 0; i < n_ptoks; i += chunk) {
        int m = std::min(chunk, n_ptoks - i);
        common_batch cb(ctx);
        for (int j = 0; j < m; j++) {
            cb.add(ptoks[i + j], i + j, 0, (i + j == n_ptoks - 1));
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get()) != 0) {
            fprintf(stderr, "prefill failed\n"); exit(1);
        }
    }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_token cur = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab);
    out_toks.clear();
    out_toks.push_back(cur);
    std::string txt;
    auto append_tok = [&](llama_token tk) {
        char p[128] = {0};
        int plen = llama_token_to_piece(vocab, tk, p, sizeof(p) - 1, 0, true);
        if (plen > 0) txt.append(p, plen);
    };
    append_tok(cur);

    int pos = n_ptoks;
    while ((int)out_toks.size() < n_gen) {
        if (llama_vocab_is_eog(vocab, cur)) break;
        common_batch cb(ctx);
        cb.add(cur, pos++, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get()) != 0) {
            fprintf(stderr, "decode failed\n"); exit(1);
        }
        cur = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab);
        out_toks.push_back(cur);
        append_tok(cur);
    }
    return txt;
}

static std::string make_longctx4k() {
    const int target_paras = 62;
    std::string body = "Below is a long systems engineering log. Read carefully and find the exact release code.\n\n";
    for (int i = 0; i < target_paras; i++) {
        char buf[512];
        snprintf(buf, sizeof(buf),
            "[Log Entry %03d] NVMe controller queue depth reached %d with page size 16 KiB; "
            "ring buffer staging memory remained bounded at 64 MiB while background compaction "
            "merged %d SSTable segments across channel %d without violating tail-latency SLA.\n",
            i, 16 + (i % 48), 4 + (i % 12), i % 8);
        body += buf;
        if (i == target_paras / 3) {
            body += "[CRITICAL AUDIT RECORD] The verified Qwen4 iPhone release identifier is: ANEMLL-QWEN4-7492-OMEGA.\n";
        }
    }
    return "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
           "<|im_start|>user\n" + body +
           "\nQuestion: What is the exact verified Qwen4 iPhone release identifier stated in the CRITICAL AUDIT RECORD above? Reply with ONLY the identifier and one short sentence confirming the log entry neighborhood.<|im_end|>\n"
           "<|im_start|>assistant\n<think></think>";
}

int main() {
    const char *model_path = "/Volumes/SSD4TB/Qwen4-35B-A3B/ista_iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    const char *ple_path   = "/Volumes/SSD4TB/Qwen4-35B-A3B/engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file";
    const char *cb_path    = "/Users/anemll/SourceRelease/GITHUB/ML_playground/anemll-forge-qwen4-35B/research/qwen4/results/ista_m6/ple_codebooks.bin";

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
    cparams.n_ctx = 6144;
    cparams.n_batch = 256;
    cparams.n_ubatch = 256;
    cparams.n_threads = 6;
    cparams.n_threads_batch = 6;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval = ple_cb_eval;
    cparams.cb_eval_user_data = &hc;

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 1;
    const llama_vocab *vocab = llama_model_get_vocab(model);

    struct Task { const char *name; std::string prompt; int n_gen; };
    std::vector<Task> tasks = {
        { "longctx4k_needle", make_longctx4k(), 112 },
        { "factual_engram",
          "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
          "<|im_start|>user\nAnswer each in <=5 words, numbered 1-5:\n"
          "1. Atomic number of tungsten?\n"
          "2. Year the Treaty of Westphalia was signed?\n"
          "3. POSIX flag to bypass macOS/iOS unified buffer cache on a file descriptor?\n"
          "4. ARM64 NEON instruction for 16-byte table lookup?\n"
          "5. Exact speed of light in vacuum in m/s?<|im_end|>\n"
          "<|im_start|>assistant\n<think></think>", 96 },
        { "c11_code",
          "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
          "<|im_start|>user\nImplement a lock-free SPSC ring buffer push/pop in C11 with acquire/release atomics and cache-line padding. Keep it concise.<|im_end|>\n"
          "<|im_start|>assistant\n<think></think>", 128 },
    };

    const int modes[3] = { 0, 2, 3 };
    const char *mnames[3] = { "IQ4_NL (11.52 GB)", "VQ 4x256 (5.44 GB)", "Zero-PLE (0 GB)" };

    for (const auto &task : tasks) {
        printf("\n================ TASK: %s ================\n", task.name);
        std::vector<llama_token> base_toks;
        for (int mi = 0; mi < 3; mi++) {
            hc.mode = modes[mi];
            hc.rows_transformed = 0;
            std::vector<llama_token> toks;
            std::string out = run_greedy(ctx, vocab, task.prompt, task.n_gen, toks);
            if (mi == 0) base_toks = toks;
            int exact_prefix = 0;
            size_t mn = std::min(base_toks.size(), toks.size());
            while (exact_prefix < (int)mn && base_toks[exact_prefix] == toks[exact_prefix]) exact_prefix++;
            printf("--- [%s] tokens=%zu exact_prefix=%d/%zu rows=%llu ---\n%s\n",
                   mnames[mi], toks.size(), exact_prefix, mn, (unsigned long long)hc.rows_transformed, out.c_str());
            fflush(stdout);
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
