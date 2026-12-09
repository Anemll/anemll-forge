#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"
#include "common.h"

struct DumpCtx {
    std::string out_dir;
    std::unordered_set<std::string> targets;
    std::unordered_set<std::string> dumped;
};

static bool dump_cb_eval(struct ggml_tensor *t, bool ask, void *user_data) {
    DumpCtx *dc = (DumpCtx *)user_data;
    if (!t || !t->name[0]) return true;
    std::string name(t->name);
    if (ask) {
        return dc->targets.count(name) > 0 && dc->dumped.count(name) == 0;
    }
    if (dc->targets.count(name) == 0 || dc->dumped.count(name) > 0) return true;
    dc->dumped.insert(name);
    const size_t nb = ggml_nbytes(t);
    std::vector<uint8_t> buf(nb);
    ggml_backend_tensor_get(t, buf.data(), 0, nb);
    std::string safe = name;
    for (char &c : safe) if (c == '/' || c == ':') c = '_';
    std::string path = dc->out_dir + "/" + safe + ".bin";
    FILE *fp = fopen(path.c_str(), "wb");
    if (fp) {
        int64_t hdr[6] = { (int64_t)t->type, (int64_t)ggml_n_dims(t), t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
        fwrite(hdr, sizeof(int64_t), 6, fp);
        fwrite(buf.data(), 1, nb, fp);
        fclose(fp);
        printf("DUMPED %-26s type=%d ne=[%lld,%lld,%lld,%lld] bytes=%zu -> %s\n",
               name.c_str(), (int)t->type,
               (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
               nb, path.c_str());
    }
    return true;
}

int main() {
    const char *model_path = "/Volumes/SSD4TB/Qwen4-35B-A3B/ds4/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf";
    DumpCtx dc;
    dc.out_dir = "/Volumes/SSD4TB/tmp/qwen4_blk0_ref";
    dc.targets = {
        "model.input_embed", "hc_init",
        "hc_norm-0", "hc_inject-0", "hc_gate-0", "hc_mixed-0",
        "linear_attn_qkvz-0", "beta_alpha-0", "conv_output_silu-0",
        "q_conv_predelta-0", "k_conv_predelta-0", "v_conv_predelta-0",
        "final_output-0", "linear_attn_out-0", "hc_combine-0",
        "ffn_shexp_gated-0", "ffn_moe_out-0", "ffn_out-0", "l_last-0"
    };

    llama_backend_init();
    std::vector<llama_model_tensor_buft_override> overrides = {
        { "per_layer_token_embd\\.weight", ggml_backend_cpu_buffer_type() },
        { "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
    mparams.load_mtp = false;
    mparams.tensor_buft_overrides = overrides.data();

    llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "Failed to load DS4 BF16 GGUF\n"); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = 16;
    cparams.n_ubatch = 16;
    cparams.n_threads = 6;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval = dump_cb_eval;
    cparams.cb_eval_user_data = &dc;

    llama_context *ctx = llama_init_from_model(model, cparams);
    const llama_vocab *vocab = llama_model_get_vocab(model);

    // Exact 4 tokens (T=4) for blk.0 parity verification!
    std::vector<llama_token> toks = { 248045, 8678, 198, 24342 };
    common_batch cb(ctx);
    for (int i = 0; i < (int)toks.size(); i++) cb.add(toks[i], i, 0, i == 3);
    int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get());
    printf("llama_process rc=%d | dumped %zu tensors\n", rc, dc.dumped.size());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
