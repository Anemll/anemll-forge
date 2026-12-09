#import <Foundation/Foundation.h>
#include <arm_neon.h>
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

static constexpr uint32_t QVQ4_MAGIC = 0x34515651;
static constexpr uint64_t QVQ4_HDR   = 8192;
static constexpr uint32_t QVQ4_ROW_B = 34;

struct Qvq4Sidecar {
    int fd = -1;
    uint64_t n_rows = 0;
    alignas(64) float cb[256 * 4]; // 4 KiB L1-resident codebook

    bool open_file(const char *path, bool nocache = false) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        if (nocache) {
            ::fcntl(fd, F_NOCACHE, 1);
            ::fcntl(fd, F_RDAHEAD, 0);
        }
        uint8_t hdr[QVQ4_HDR];
        if (::pread(fd, hdr, QVQ4_HDR, 0) != (ssize_t)QVQ4_HDR) {
            ::close(fd); fd = -1; return false;
        }
        uint32_t magic = 0, ver = 0, dim = 0, K = 0, d = 0, rb = 0;
        std::memcpy(&magic, hdr + 0, 4);
        std::memcpy(&ver, hdr + 4, 4);
        std::memcpy(&n_rows, hdr + 8, 8);
        std::memcpy(&dim, hdr + 16, 4);
        std::memcpy(&K, hdr + 20, 4);
        std::memcpy(&d, hdr + 24, 4);
        std::memcpy(&rb, hdr + 28, 4);
        if (magic != QVQ4_MAGIC || dim != 128 || K != 256 || d != 4 || rb != QVQ4_ROW_B) {
            fprintf(stderr, "Bad QVQ4 header: magic=%08x dim=%u K=%u d=%u rb=%u\n", magic, dim, K, d, rb);
            ::close(fd); fd = -1; return false;
        }
        std::memcpy(cb, hdr + 32, sizeof(cb));
        return true;
    }

    ~Qvq4Sidecar() {
        if (fd >= 0) ::close(fd);
    }

    inline void read_and_dequant_row(int32_t row_id, float *dst128) const {
        uint8_t raw[QVQ4_ROW_B];
        off_t off = (off_t)(QVQ4_HDR + (uint64_t)row_id * QVQ4_ROW_B);
        ssize_t n = ::pread(fd, raw, QVQ4_ROW_B, off);
        if (n != (ssize_t)QVQ4_ROW_B) {
            std::memset(dst128, 0, 128 * sizeof(float));
            return;
        }
        __fp16 sc_h;
        std::memcpy(&sc_h, raw, 2);
        float32x4_t vsc = vdupq_n_f32((float)sc_h);
        const uint8_t *codes = raw + 2;
        for (int i = 0; i < 32; i++) {
            float32x4_t c = vld1q_f32(cb + ((size_t)codes[i] << 2));
            vst1q_f32(dst128 + (i << 2), vmulq_f32(c, vsc));
        }
    }
};

struct SidecarHookCtx {
    bool use_sidecar = false;
    const Qvq4Sidecar *sc = nullptr;
    uint64_t rows_served = 0;
    double pread_neon_ms = 0.0;
};

static bool sidecar_cb_eval(struct ggml_tensor *t, bool ask, void *user_data) {
    SidecarHookCtx *hc = (SidecarHookCtx *)user_data;
    if (!hc->use_sidecar) return true;
    if (ask) {
        return t && t->name[0] && std::strcmp(t->name, "ple_embd") == 0;
    }
    if (!t || std::strcmp(t->name, "ple_embd") != 0) return true;

    // Locate ggml_get_rows -> src[1] (int32 row indices [16 * n_tokens])
    ggml_tensor *node = t->src[0];
    while (node && node->op != GGML_OP_GET_ROWS) {
        node = node->src[0];
    }
    if (!node || !node->src[1]) {
        fprintf(stderr, "ERROR: could not find GET_ROWS row index tensor for ple_embd!\n");
        return true;
    }
    ggml_tensor *rows_t = node->src[1];
    const size_t n_rows = ggml_nelements(rows_t);
    std::vector<int32_t> row_ids(n_rows);
    ggml_backend_tensor_get(rows_t, row_ids.data(), 0, n_rows * sizeof(int32_t));

    std::vector<float> out_buf(n_rows * 128);
    double t0 = CFAbsoluteTimeGetCurrent();
    for (size_t r = 0; r < n_rows; r++) {
        hc->sc->read_and_dequant_row(row_ids[r], out_buf.data() + r * 128);
    }
    hc->pread_neon_ms += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    hc->rows_served += n_rows;

    ggml_backend_tensor_set(t, out_buf.data(), 0, out_buf.size() * sizeof(float));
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

static void eval_ppl_kl(
        llama_context *ctx,
        const llama_vocab *vocab,
        const std::vector<llama_token> &toks,
        std::vector<std::vector<float>> &all_lp,
        double &nll_out) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const int n = (int)toks.size();
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int chunk = 128;
    all_lp.assign(n - 1, {});
    double nll = 0.0;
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
            all_lp[i + j].resize(n_vocab);
            for (int v = 0; v < n_vocab; v++) all_lp[i + j][v] = lg[v] - lse;
            nll -= (double)all_lp[i + j][toks[i + j + 1]];
        }
    }
    nll_out = nll / (n - 1);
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
        for (int j = 0; j < m; j++) cb.add(ptoks[i + j], i + j, 0, (i + j == n_ptoks - 1));
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get()) != 0) exit(1);
    }
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_token cur = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab);
    out_toks.clear();
    out_toks.push_back(cur);
    std::string txt;
    auto app = [&](llama_token tk) {
        char p[128] = {0};
        int plen = llama_token_to_piece(vocab, tk, p, sizeof(p) - 1, 0, true);
        if (plen > 0) txt.append(p, plen);
    };
    app(cur);
    int pos = n_ptoks;
    while ((int)out_toks.size() < n_gen) {
        if (llama_vocab_is_eog(vocab, cur)) break;
        common_batch cb(ctx);
        cb.add(cur, pos++, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get()) != 0) exit(1);
        cur = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab);
        out_toks.push_back(cur);
        app(cur);
    }
    return txt;
}

static void bench_sidecar_speed(const char *path) {
    printf("\n=== Direct QVQ4 (34 B/row) NEON + pread Microbenchmark ===\n");
    for (int nc = 0; nc <= 1; nc++) {
        Qvq4Sidecar sc;
        if (!sc.open_file(path, nc == 1)) continue;
        // 200 simulated tokens x 16 random heads = 3,200 rows
        std::vector<int32_t> ids(200 * 16);
        uint64_t rng = 0x123456789abcdefULL;
        for (auto &x : ids) {
            rng = rng * 6364136223846793005ULL + 1;
            x = (int32_t)((rng >> 33) % sc.n_rows);
        }
        float out[128];
        double t0 = CFAbsoluteTimeGetCurrent();
        for (int32_t id : ids) sc.read_and_dequant_row(id, out);
        double el_ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
        printf("  mode=%-9s | 200 tok (3,200 heads): %.2f ms total -> %.3f ms/tok (%.1f us/row)\n",
               nc ? "F_NOCACHE" : "OS_cached", el_ms, el_ms / 200.0, (el_ms * 1000.0) / 3200.0);
    }
    fflush(stdout);
}

int main() {
    const char *model_path = "/Volumes/SSD4TB/Qwen4-35B-A3B/ista_iq2s/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    const char *ple_path   = "/Volumes/SSD4TB/Qwen4-35B-A3B/engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file";
    const char *sc_path    = "/Volumes/SSD4TB/Qwen4-35B-A3B/engram/qwen4_ple_vq4x256_bf16.bin";

    bench_sidecar_speed(sc_path);

    Qvq4Sidecar sc;
    if (!sc.open_file(sc_path, false)) {
        fprintf(stderr, "Failed to open QVQ4 sidecar %s\n", sc_path);
        return 1;
    }
    SidecarHookCtx hc;
    hc.sc = &sc;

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
    cparams.cb_eval = sidecar_cb_eval;
    cparams.cb_eval_user_data = &hc;

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 1;
    const llama_vocab *vocab = llama_model_get_vocab(model);

    // 1. Exact 535-token PPL / KL / Top-1 comparison: IQ4_NL (11.52 GB) vs Direct BF16 -> QVQ4 (5.44 GB)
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

    printf("\n=== End-to-End Direct BF16 -> QVQ4 (5.44 GB) Sidecar vs IQ4_NL (11.52 GB) (%d tokens) ===\n", n_toks);
    hc.use_sidecar = false;
    std::vector<std::vector<float>> ref_lp, qvq_lp;
    double ref_nll = 0.0, qvq_nll = 0.0;
    eval_ppl_kl(ctx, vocab, toks, ref_lp, ref_nll);
    printf("  IQ4_NL (11.52 GB)           | PPL = %6.3f | dPPL =  +0.00%% | Mean KL = 0.0000 | Top-1 = 100.0%%\n", std::exp(ref_nll));

    hc.use_sidecar = true;
    hc.rows_served = 0;
    hc.pread_neon_ms = 0.0;
    eval_ppl_kl(ctx, vocab, toks, qvq_lp, qvq_nll);
    double kl_sum = 0.0;
    int t1 = 0;
    int n_pos = (int)qvq_lp.size();
    int n_vocab = (int)qvq_lp[0].size();
    for (int i = 0; i < n_pos; i++) {
        int bp = 0, bq = 0;
        double kl = 0.0;
        for (int v = 0; v < n_vocab; v++) {
            if (ref_lp[i][v] > ref_lp[i][bp]) bp = v;
            if (qvq_lp[i][v] > qvq_lp[i][bq]) bq = v;
            double pv = std::exp((double)ref_lp[i][v]);
            if (pv > 1e-12) kl += pv * ((double)ref_lp[i][v] - (double)qvq_lp[i][v]);
        }
        kl_sum += kl;
        if (bp == bq) t1++;
    }
    double dppl = (std::exp(qvq_nll) / std::exp(ref_nll) - 1.0) * 100.0;
    printf("  Direct BF16->QVQ4 (5.44 GB) | PPL = %6.3f | dPPL = %+6.2f%% | Mean KL = %6.4f | Top-1 = %5.1f%% | rows=%llu (%.2f ms pread+NEON)\n",
           std::exp(qvq_nll), dppl, kl_sum / n_pos, 100.0 * t1 / n_pos,
           (unsigned long long)hc.rows_served, hc.pread_neon_ms);
    fflush(stdout);

    // 2. Generation quality: factual Engram + C11 code
    std::string p_fact =
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nAnswer each in <=5 words, numbered 1-5:\n"
        "1. Atomic number of tungsten?\n"
        "2. Year the Treaty of Westphalia was signed?\n"
        "3. POSIX flag to bypass macOS/iOS unified buffer cache on a file descriptor?\n"
        "4. ARM64 NEON instruction for 16-byte table lookup?\n"
        "5. Exact speed of light in vacuum in m/s?<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";
    std::string p_code =
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nImplement a lock-free SPSC ring buffer push/pop in C11 with acquire/release atomics and cache-line padding. Keep it concise.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";

    for (auto &[tname, pr, ngen] : std::vector<std::tuple<const char*, std::string, int>>{
            {"factual_engram", p_fact, 64}, {"c11_code", p_code, 128}}) {
        printf("\n=== TASK: %s ===\n", tname);
        std::vector<llama_token> btoks, qtoks;
        hc.use_sidecar = false;
        std::string bout = run_greedy(ctx, vocab, pr, ngen, btoks);
        hc.use_sidecar = true;
        hc.rows_served = 0;
        std::string qout = run_greedy(ctx, vocab, pr, ngen, qtoks);
        int ep = 0;
        size_t mn = std::min(btoks.size(), qtoks.size());
        while (ep < (int)mn && btoks[ep] == qtoks[ep]) ep++;
        printf("  [IQ4_NL 11.52 GB] %s\n", bout.c_str());
        printf("  [Direct BF16->QVQ4 5.44 GB | exact_prefix=%d/%zu | rows=%llu] %s\n",
               ep, mn, (unsigned long long)hc.rows_served, qout.c_str());
        fflush(stdout);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
