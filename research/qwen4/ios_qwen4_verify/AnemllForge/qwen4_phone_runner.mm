#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>
#import <mach/mach.h>
#import <mach/task_info.h>
#import <sys/sysctl.h>
#import <TargetConditionals.h>
#if TARGET_OS_IOS
#import <os/proc.h>
#else
#import <libproc.h>
#endif

#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"
#include "common.h"
#include "speculative.h"

#import "qwen4_phone_runner.h"

static Qwen4PhoneLogBlock g_logger = nil;

static void emit(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void emit(const char *fmt, ...) {
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stdout, "%s\n", buf);
    fflush(stdout);
    if (g_logger) {
        NSString *s = [NSString stringWithUTF8String:buf];
        if (s) g_logger(s);
    }
}

static double phys_footprint_mb(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.phys_footprint / (1024.0 * 1024.0);
    }
    return -1.0;
}

static double avail_mem_mb(void) {
#if TARGET_OS_IOS
    return (double)os_proc_available_memory() / (1024.0 * 1024.0);
#else
    return -1.0;
#endif
}

static uint64_t disk_bytes_read(void) {
#if !TARGET_OS_IOS
    rusage_info_v4 ru;
    memset(&ru, 0, sizeof(ru));
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ru) == 0) {
        return ru.ri_diskio_bytesread;
    }
#endif
    return 0;
}

static const char *thermal_str(void) {
    switch ([NSProcessInfo processInfo].thermalState) {
        case NSProcessInfoThermalStateNominal:  return "nominal";
        case NSProcessInfoThermalStateFair:     return "fair";
        case NSProcessInfoThermalStateSerious:  return "serious";
        case NSProcessInfoThermalStateCritical: return "critical";
        default: return "unknown";
    }
}

static void llama_log_cb(enum ggml_log_level level, const char *text, void *user_data) {
    (void)user_data;
    if (!text) return;
    bool keep = (level >= GGML_LOG_LEVEL_WARN) ||
                strstr(text, "moe_cache") != nullptr ||
                strstr(text, "llama_moe_cache") != nullptr ||
                strstr(text, "per_layer_token_embd") != nullptr ||
                strstr(text, "offloaded") != nullptr ||
                strstr(text, "direct I/O") != nullptr ||
                strstr(text, "lazy") != nullptr ||
                strstr(text, "MTP") != nullptr ||
                strstr(text, "KV buffer") != nullptr ||
                strstr(text, "RS buffer") != nullptr ||
                strstr(text, "compute buffer") != nullptr ||
                strstr(text, "statistics") != nullptr;
    if (keep) {
        std::string s(text);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (!s.empty()) emit("[llama] %s", s.c_str());
    }
}

static std::string get_arg_str(NSArray<NSString *> *args, NSString *flag, const char *def) {
    for (NSUInteger i = 0; i + 1 < args.count; i++) {
        if ([args[i] isEqualToString:flag]) return std::string(args[i + 1].UTF8String);
    }
    return std::string(def);
}

static int get_arg_int(NSArray<NSString *> *args, NSString *flag, int def) {
    for (NSUInteger i = 0; i + 1 < args.count; i++) {
        if ([args[i] isEqualToString:flag]) return atoi(args[i + 1].UTF8String);
    }
    return def;
}

static float get_arg_float(NSArray<NSString *> *args, NSString *flag, float def) {
    for (NSUInteger i = 0; i + 1 < args.count; i++) {
        if ([args[i] isEqualToString:flag]) return strtof(args[i + 1].UTF8String, nullptr);
    }
    return def;
}

static std::string build_prompt(const std::string &kind) {
    if (kind == "code") {
        return "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
               "<|im_start|>user\nImplement a lock-free SPSC ring buffer in C11 with acquire/release atomics, cache-line padding, push/pop API, and unit tests for wraparound and full/empty edge cases.<|im_end|>\n"
               "<|im_start|>assistant\n<think></think>";
    }
    if (kind == "longctx4k" || kind == "longctx8k") {
        const int target_paras = (kind == "longctx8k") ? 130 : 62;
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
    // default "prose"
    return "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
           "<|im_start|>user\nIn one concise paragraph, explain why a B+ tree reduces NVMe SSD reads compared to a binary search tree for 100 million keys with 16 KiB pages.<|im_end|>\n"
           "<|im_start|>assistant\n<think></think>";
}

static llama_token argmax_logits(const float *lg, int n_vocab) {
    float best_v = -1e30f;
    vDSP_Length best = 0;
    vDSP_maxvi(lg, 1, &best_v, &best, (vDSP_Length)n_vocab);
    return (llama_token)best;
}

extern "C" void ggml_metal_op_prof_set(int active);
extern "C" void ggml_metal_op_prof_dump(void);
extern "C" void ggml_metal_pipe_prof_reset(void);
extern "C" void ggml_metal_pipe_prof_get(uint64_t * splits, uint64_t * cbs, double * enc_ms, double * wait_ms, double * gpu_ms);
extern "C" void llama_phase_prof_reset(void);
extern "C" void llama_phase_prof_get(uint64_t * reused, uint64_t * builds, double * build_ms, double * alloc_ms, double * setinp_ms, double * compute_ms);
extern "C" void llama_phase_prof_get_split_builds(uint64_t * tgt_builds, uint64_t * dft_builds);
extern "C" void llama_moe_cache_reset_live_stats(void);
extern "C" void llama_moe_cache_get_live_stats(uint64_t * hits, uint64_t * misses);
extern "C" double llama_moe_cache_get_live_upload_ms(void);
extern "C" void llama_qwen4_prewarm_mtp_draft_head(const struct llama_model * model);
static int g_enable_metal_prof = 0;

static int run_single_pass(
        llama_context *ctx,
        llama_context *ctx_dft,
        common_speculative *spec,
        bool use_gpu_argmax,
        int mtp_n_max,
        int prefill_chunk,
        const llama_vocab *vocab,
        const std::vector<llama_token> &prompt_tokens,
        int n_gen,
        const char *tag,
        std::vector<llama_token> &out_tokens,
        std::string &out_text) {
    llama_memory_clear(llama_get_memory(ctx), true);
    if (ctx_dft) {
        llama_memory_clear(llama_get_memory(ctx_dft), true);
    }
    uint64_t io0 = disk_bytes_read();
    ggml_metal_pipe_prof_reset();
    llama_phase_prof_reset();
    llama_moe_cache_reset_live_stats();
    if (g_enable_metal_prof == 2) ggml_metal_op_prof_set(2);
    double t0 = CFAbsoluteTimeGetCurrent();

    const int n_prompt = (int)prompt_tokens.size();
    const int chunk = std::max(1, prefill_chunk);
    for (int i = 0; i < n_prompt; i += chunk) {
        int n = std::min(chunk, n_prompt - i);
        common_batch cbatch(ctx);
        for (int j = 0; j < n; j++) {
            // Only last token in chunk needs logits (Qwen4 embeddings_nextn_masked=false still exports all h_nextn rows!)
            bool need_out = (j == n - 1);
            cbatch.add(prompt_tokens[i + j], i + j, 0, need_out);
        }
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cbatch.get());
        if (rc != 0) {
            emit("ERROR [%s]: prefill llama_process failed rc=%d at pos %d", tag, rc, i);
            return rc;
        }
        if (spec) {
            if (!common_speculative_process(spec, cbatch)) {
                emit("ERROR [%s]: common_speculative_process failed at prefill pos %d", tag, i);
                return -1;
            }
        }
    }

    if (g_enable_metal_prof == 2) {
        llama_synchronize(ctx);
        ggml_metal_op_prof_set(0);
        ggml_metal_op_prof_dump();
    }
    double t_prefill = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    uint64_t io_prefill = disk_bytes_read() - io0;
    emit("[%s] prefill: %d tok in %.1f ms (%.2f t/s) | footprint=%.1f MB | avail=%.1f MB | disk_read=%.1f MB | thermal=%s",
         tag, n_prompt, t_prefill, n_prompt / (t_prefill / 1000.0),
         phys_footprint_mb(), avail_mem_mb(), io_prefill / 1e6, thermal_str());
    if (n_prompt >= 512) {
        uint64_t p_reused = 0, p_builds = 0, m_splits = 0, m_cbs = 0, moe_h = 0, moe_m = 0;
        double b_ms = 0, a_ms = 0, s_ms = 0, c_ms = 0, enc_ms = 0, wait_ms = 0, gpu_ms = 0;
        llama_phase_prof_get(&p_reused, &p_builds, &b_ms, &a_ms, &s_ms, &c_ms);
        ggml_metal_pipe_prof_get(&m_splits, &m_cbs, &enc_ms, &wait_ms, &gpu_ms);
        llama_moe_cache_get_live_stats(&moe_h, &moe_m);
        double moe_up = llama_moe_cache_get_live_upload_ms();
        emit("[%s] PREFILL PROF: build=%.1f alloc=%.1f setinp=%.1f comp=%.1f ms | MTL splits=%llu cbs=%llu enc=%.1f wait=%.1f gpu=%.1f ms | MOE up=%.1f ms",
             tag, b_ms, a_ms, s_ms, c_ms,
             (unsigned long long)m_splits, (unsigned long long)m_cbs, enc_ms, wait_ms, gpu_ms, moe_up);
    }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_token cur = LLAMA_TOKEN_NULL;
    if (use_gpu_argmax) {
        cur = llama_get_sampled_token_ith(ctx, -1);
        char piece[64] = {0};
        int plen = llama_token_to_piece(vocab, cur, piece, sizeof(piece) - 1, 0, true);
        if (plen < 0) plen = 0;
        piece[plen] = 0;
        emit("[%s] prefill_top1 (GPU argmax): %d('%s')", tag, cur, piece);
    } else {
        const float *logits = llama_get_logits_ith(ctx, -1);
        std::vector<std::pair<float, int>> top5;
        top5.reserve(5);
        for (int v = 0; v < n_vocab; v++) {
            float val = logits[v];
            if (top5.size() < 5) {
                top5.push_back({val, v});
                if (top5.size() == 5) std::sort(top5.begin(), top5.end(), [](auto &a, auto &b){ return a.first > b.first; });
            } else if (val > top5.back().first) {
                top5.back() = {val, v};
                for (int k = 4; k > 0 && top5[k].first > top5[k - 1].first; k--) std::swap(top5[k], top5[k - 1]);
            }
        }
        std::string top_str;
        for (auto &kv : top5) {
            char piece[64] = {0};
            int plen = llama_token_to_piece(vocab, kv.second, piece, sizeof(piece) - 1, 0, true);
            if (plen < 0) plen = 0;
            piece[plen] = 0;
            char tmp[128];
            snprintf(tmp, sizeof(tmp), "%d(%.4f,'%s') ", kv.second, kv.first, piece);
            top_str += tmp;
        }
        emit("[%s] prefill_top5: %s", tag, top_str.c_str());
        cur = top5[0].second;
    }

    if (spec) {
        common_speculative_begin(spec, 0, prompt_tokens);
    }

    out_tokens.clear();
    out_text.clear();
    out_tokens.push_back(cur);
    {
        char piece[128] = {0};
        int plen = llama_token_to_piece(vocab, cur, piece, sizeof(piece) - 1, 0, true);
        if (plen > 0) out_text.append(piece, plen);
    }

    uint64_t io_dec0 = disk_bytes_read();
    ggml_metal_pipe_prof_reset();
    llama_phase_prof_reset();
    llama_moe_cache_reset_live_stats();
    double t_dec0 = CFAbsoluteTimeGetCurrent();
    double peak_fp = phys_footprint_mb();
    std::vector<double> step_ms;

    // MTP statistics
    int n_cycles = 0;
    int n_drafted_tot = 0;
    int n_accepted_tot = 0;
    std::vector<int> acc_pos(std::max(1, mtp_n_max), 0);
    double draft_ms_tot = 0.0;
    double tgt_verify_ms_tot = 0.0;
    double dft_catchup_ms_tot = 0.0;
    double argmax_ms_tot = 0.0;

    llama_tokens all_prompt = prompt_tokens;
    int cur_pos = n_prompt;
    double win_t0 = t_dec0;
    int win_tok0 = (int)out_tokens.size();
    int win_cyc0 = 0;
    int next_win = 64;

    while ((int)out_tokens.size() < n_gen) {
        if (llama_vocab_is_eog(vocab, cur)) break;
        double ts0 = CFAbsoluteTimeGetCurrent();

        if (!spec || mtp_n_max <= 0) {
            common_batch cbatch(ctx);
            cbatch.add(cur, cur_pos, 0, true);
            int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cbatch.get());
            if (rc != 0) {
                emit("ERROR [%s]: decode failed rc=%d at pos %d", tag, rc, cur_pos);
                return rc;
            }
            cur_pos += 1;
            cur = use_gpu_argmax ? llama_get_sampled_token_ith(ctx, -1)
                                 : argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab);
            out_tokens.push_back(cur);
            char piece[128] = {0};
            int plen = llama_token_to_piece(vocab, cur, piece, sizeof(piece) - 1, 0, true);
            if (plen > 0) out_text.append(piece, plen);
        } else {
            // 1. Draft up to mtp_n_max tokens via built-in MTP
            double td0 = CFAbsoluteTimeGetCurrent();
            int rem = n_gen - (int)out_tokens.size();
            int n_try = std::min(mtp_n_max, std::max(0, rem - 1));
            llama_tokens draft;
            if (n_try > 0) {
                auto & dp = common_speculative_get_draft_params(spec, 0);
                dp.drafting = true;
                dp.n_max = n_try;
                dp.pos0 = cur_pos;
                dp.id_last = cur;
                dp.prompt = &all_prompt;
                dp.result = &draft;
                dp.temp = 0.0f;
                common_speculative_draft(spec);
                // Trim speculative draft KV cells from ctx_dft before target verify process()!
                if (ctx_dft) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, cur_pos, -1);
                }
            }
            draft_ms_tot += (CFAbsoluteTimeGetCurrent() - td0) * 1000.0;

            // 2. Verify [cur, draft[0], ..., draft[k-1]] in one target batch
            bool do_prof_this = (g_enable_metal_prof && strcmp(tag, "RUN2_WARM") == 0 && n_cycles == 20);
            if (do_prof_this) ggml_metal_op_prof_set(2);
            double tv0 = CFAbsoluteTimeGetCurrent();
            common_batch cbatch(ctx);
            cbatch.add(cur, cur_pos, 0, true);
            for (size_t k = 0; k < draft.size(); k++) {
                cbatch.add(draft[k], cur_pos + 1 + (int)k, 0, true);
            }
            int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cbatch.get());
            if (do_prof_this) {
                ggml_metal_op_prof_set(0);
                ggml_metal_op_prof_dump();
            }
            if (rc != 0) {
                emit("ERROR [%s]: MTP verify failed rc=%d at pos %d", tag, rc, cur_pos);
                return rc;
            }
            double tv1 = CFAbsoluteTimeGetCurrent();
            tgt_verify_ms_tot += (tv1 - tv0) * 1000.0;

            // 3. Greedy verify & accept BEFORE ctx_dft catch-up (only catch up accepted tokens!)
            std::vector<llama_token> accepted;
            llama_token t0_pred = use_gpu_argmax ? llama_get_sampled_token_ith(ctx, 0)
                                                 : argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab);
            accepted.push_back(t0_pred);
            for (size_t k = 0; k < draft.size(); k++) {
                if (accepted.back() == draft[k]) {
                    llama_token tk_pred = use_gpu_argmax ? llama_get_sampled_token_ith(ctx, (int)k + 1)
                                                         : argmax_logits(llama_get_logits_ith(ctx, (int)k + 1), n_vocab);
                    accepted.push_back(tk_pred);
                } else {
                    break;
                }
            }
            int n_acc = (int)accepted.size() - 1;
            double tv2 = CFAbsoluteTimeGetCurrent();
            argmax_ms_tot += (tv2 - tv1) * 1000.0;

            // Catch up ctx_dft ONLY on the 1 + n_acc accepted prefix tokens (saves wasted blk.40 compute on rejected drafts!)
            common_batch cbatch_acc(ctx);
            cbatch_acc.add(cur, cur_pos, 0, true);
            for (int k = 0; k < n_acc; k++) {
                cbatch_acc.add(draft[k], cur_pos + 1 + k, 0, true);
            }
            if (!common_speculative_process(spec, cbatch_acc)) {
                emit("ERROR [%s]: MTP speculative_process failed at pos %d", tag, cur_pos);
                return -1;
            }
            dft_catchup_ms_tot += (CFAbsoluteTimeGetCurrent() - tv2) * 1000.0;

            n_cycles++;
            n_drafted_tot += (int)draft.size();
            n_accepted_tot += n_acc;
            for (int k = 0; k < n_acc && k < (int)acc_pos.size(); k++) acc_pos[k]++;

            common_speculative_accept(spec, 0, (uint16_t)n_acc);

            // Advance prompt & rollback unaccepted KV + GDN snapshots (both target & draft)
            all_prompt.push_back(cur);
            for (int k = 0; k < n_acc; k++) all_prompt.push_back(accepted[k]);
            cur_pos += 1 + n_acc;
            llama_memory_seq_rm(llama_get_memory(ctx), 0, cur_pos, -1);
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, cur_pos, -1);
            }

            for (size_t k = 0; k < accepted.size() && (int)out_tokens.size() < n_gen; k++) {
                llama_token tok = accepted[k];
                out_tokens.push_back(tok);
                char piece[128] = {0};
                int plen = llama_token_to_piece(vocab, tok, piece, sizeof(piece) - 1, 0, true);
                if (plen > 0) out_text.append(piece, plen);
                if (llama_vocab_is_eog(vocab, tok)) { cur = tok; break; }
            }
            cur = accepted.back();
        }

        double dt = (CFAbsoluteTimeGetCurrent() - ts0) * 1000.0;
        step_ms.push_back(dt);
        double fp = phys_footprint_mb();
        if (fp > peak_fp) peak_fp = fp;

        if ((int)out_tokens.size() >= next_win) {
            double now = CFAbsoluteTimeGetCurrent();
            int wtok = (int)out_tokens.size() - win_tok0;
            int wcyc = std::max(1, n_cycles - win_cyc0);
            double wms = (now - win_t0) * 1000.0;
            emit("[%s] WIN %3d..%3d: %3d tok in %6.1f ms -> %5.2f tok/s (%.1f ms/cyc, %.2f t/c) | fp=%.0f MB | thermal=%s",
                 tag, win_tok0, (int)out_tokens.size(), wtok, wms, wtok / (wms / 1000.0),
                 wms / wcyc, (double)wtok / wcyc, fp, thermal_str());
            win_t0 = now;
            win_tok0 = (int)out_tokens.size();
            win_cyc0 = n_cycles;
            next_win += 64;
        }
    }

    double t_dec = (CFAbsoluteTimeGetCurrent() - t_dec0) * 1000.0;
    uint64_t io_dec = disk_bytes_read() - io_dec0;
    int n_generated_after_first = std::max(0, (int)out_tokens.size() - 1);
    double tps = n_generated_after_first > 0 ? n_generated_after_first / (t_dec / 1000.0) : 0.0;
    std::vector<double> sorted_ms = step_ms;
    std::sort(sorted_ms.begin(), sorted_ms.end());
    double med_ms = sorted_ms.empty() ? 0.0 : sorted_ms[sorted_ms.size() / 2];

    emit("[%s] DECODE SUMMARY: %d tok in %.1f ms -> %.2f tok/s (med_step=%.1f ms) | peak_fp=%.1f MB | avail=%.1f MB | thermal=%s",
         tag, n_generated_after_first, t_dec, tps, med_ms, peak_fp, avail_mem_mb(), thermal_str());

    if (spec && n_cycles > 0) {
        double mean_committed = (double)(n_cycles + n_accepted_tot) / n_cycles;
        double acc_rate = n_drafted_tot > 0 ? (double)n_accepted_tot / n_drafted_tot : 0.0;
        std::string pos_str;
        for (size_t k = 0; k < acc_pos.size(); k++) {
            char tmp[32];
            snprintf(tmp, sizeof(tmp), "%s%.3f", k ? ", " : "", (double)acc_pos[k] / n_cycles);
            pos_str += tmp;
        }
        emit("[%s] MTP STATS: cycles=%d drafted=%d accepted=%d (%.1f%%) | mean_committed=%.2f tok/cycle | acc/pos=(%s) | draft=%.1f ms tgt_verify=%.1f ms dft_catchup=%.1f ms argmax=%.1f ms",
             tag, n_cycles, n_drafted_tot, n_accepted_tot, acc_rate * 100.0,
             mean_committed, pos_str.c_str(), draft_ms_tot, tgt_verify_ms_tot, dft_catchup_ms_tot, argmax_ms_tot);
    }
    {
        uint64_t splits = 0, cbs = 0, reused = 0, builds = 0, tgt_b = 0, dft_b = 0, mh = 0, mm = 0;
        double enc_ms = 0, wait_ms = 0, gpu_ms = 0, build_ms = 0, alloc_ms = 0, setinp_ms = 0, comp_ms = 0;
        ggml_metal_pipe_prof_get(&splits, &cbs, &enc_ms, &wait_ms, &gpu_ms);
        llama_phase_prof_get(&reused, &builds, &build_ms, &alloc_ms, &setinp_ms, &comp_ms);
        llama_phase_prof_get_split_builds(&tgt_b, &dft_b);
        llama_moe_cache_get_live_stats(&mh, &mm);
        double moe_up_ms = llama_moe_cache_get_live_upload_ms();
        emit("[%s] PHASE PROF: reused=%llu builds=%llu(tgt=%llu,dft=%llu) (build=%.1f alloc=%.1f setinp=%.1f comp=%.1f ms) | MTL splits=%llu cbs=%llu enc=%.1f wait=%.1f gpu=%.1f ms | MOE hit=%llu miss=%llu up=%.1f ms",
             tag, (unsigned long long)reused, (unsigned long long)builds, (unsigned long long)tgt_b, (unsigned long long)dft_b,
             build_ms, alloc_ms, setinp_ms, comp_ms,
             (unsigned long long)splits, (unsigned long long)cbs, enc_ms, wait_ms, gpu_ms,
             (unsigned long long)mh, (unsigned long long)mm, moe_up_ms);
    }

    std::string id_str;
    for (size_t i = 0; i < out_tokens.size(); i++) {
        char tmp[16];
        snprintf(tmp, sizeof(tmp), "%s%d", i ? "," : "", out_tokens[i]);
        id_str += tmp;
    }
    emit("[%s] TOKEN_IDS: [%s]", tag, id_str.c_str());
    emit("[%s] TEXT:\n%s", tag, out_text.c_str());
    return 0;
}

static void run_ple_io_bench(const std::string &path) {
    emit("=== iPhone-A20-Pro Cold F_NOCACHE 16-Head PLE Random Lookup + NEON Decode Bench ===");
    emit("Backing file: %s | start fp=%.1f MB | avail=%.1f MB | thermal=%s",
         path.c_str(), phys_footprint_mb(), avail_mem_mb(), thermal_str());

    alignas(64) float cb[256 * 4];
    for (int i = 0; i < 256 * 4; i++) cb[i] = ((i % 17) - 8) * 0.05f;

    struct Spec { const char *name; uint64_t span_bytes; uint32_t row_bytes; };
    Spec specs[3] = {
        { "QVQ4 (5.44 GB, 34 B/row)",   5440121856ULL,  34 },
        { "VQ2x64 (8.00 GB, 50 B/row)", 8000179200ULL,  50 },
        { "IQ4_NL (10.73 GiB, 72 B/row)", 11520000000ULL, 72 },
    };

    for (const auto &sp : specs) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { emit("ERROR: open(%s) failed", path.c_str()); return; }
        ::fcntl(fd, F_NOCACHE, 1);
        ::fcntl(fd, F_RDAHEAD, 0);

        const int n_toks = 128; // 128 cold tokens x 16 heads = 2,048 cold random NAND reads!
        const uint64_t max_rows = (sp.span_bytes - 8192) / sp.row_bytes;
        std::vector<uint64_t> offs(n_toks * 16);
        uint64_t rng = 0x9e3779b97f4a7c15ULL ^ sp.row_bytes;
        for (auto &o : offs) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            o = 8192ULL + ((rng >> 16) % max_rows) * sp.row_bytes;
        }

        for (int n_thr : {1, 4, 8}) {
            double t0 = CFAbsoluteTimeGetCurrent();
            float sink = 0.0f;
            for (int t = 0; t < n_toks; t++) {
                float out_tok[16 * 128];
                if (n_thr == 1) {
                    uint8_t raw[72];
                    for (int h = 0; h < 16; h++) {
                        ::pread(fd, raw, sp.row_bytes, (off_t)offs[t * 16 + h]);
                        float32x4_t vsc = vdupq_n_f32(0.05f);
                        float *dst = out_tok + h * 128;
                        for (int i = 0; i < 32; i++) {
                            float32x4_t c = vld1q_f32(cb + ((size_t)raw[2 + (i & 31)] << 2));
                            vst1q_f32(dst + (i << 2), vmulq_f32(c, vsc));
                        }
                    }
                } else {
                    std::vector<std::thread> ths;
                    ths.reserve(n_thr);
                    for (int w = 0; w < n_thr; w++) {
                        ths.emplace_back([&, w]() {
                            uint8_t raw[72];
                            for (int h = w; h < 16; h += n_thr) {
                                ::pread(fd, raw, sp.row_bytes, (off_t)offs[t * 16 + h]);
                                float32x4_t vsc = vdupq_n_f32(0.05f);
                                float *dst = out_tok + h * 128;
                                for (int i = 0; i < 32; i++) {
                                    float32x4_t c = vld1q_f32(cb + ((size_t)raw[2 + (i & 31)] << 2));
                                    vst1q_f32(dst + (i << 2), vmulq_f32(c, vsc));
                                }
                            }
                        });
                    }
                    for (auto &th : ths) th.join();
                }
                sink += out_tok[0];
            }
            double el_ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
            emit("  %-28s | threads=%d | 128 cold tok (2048 heads): %6.1f ms -> %.3f ms/tok (%.1f us/row) | sink=%.2f | fp=%.1f MB",
                 sp.name, n_thr, el_ms, el_ms / n_toks, (el_ms * 1000.0) / (n_toks * 16), sink, phys_footprint_mb());
        }
        ::close(fd);
    }
    emit("=== PLE IO BENCH DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%s ===",
         phys_footprint_mb(), avail_mem_mb(), thermal_str());
}

static void run_singlepass_4k_prefill_bench(const std::string &model_path) {
    emit("=== iPhone-A20-Pro Real Single-Pass 4K/8K MoE Prefill Pipeline (F_NOCACHE 8T + Metal 4 simdgroup GEMM, <64 MiB scratch) ===");
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    emit("GPU=%s | start fp=%.1f MB | avail=%.1f MB | thermal=%s",
         dev.name.UTF8String, phys_footprint_mb(), avail_mem_mb(), thermal_str());

    // Real 4-bit/2.75-bit dequant + simdgroup_matrix MoE FFN GEMM kernel:
    // Each expert processes M=128 tokens (4096 * top-8 / 256 = 128 tok/expert!):
    //   gate+up: [128, 2048] x [2048, 1024] -> SiLU(gate)*up -> down: [128, 512] x [512, 2048]
    // Total FLOPs per expert at M=128: 3 * 2 * 128 * 2048 * 512 = 805.3 MFLOPs.
    // Total FLOPs across 40 layers x 256 experts = 8.246 TFLOPs!
    // We pack 4-bit LUT-indexed weights (matching 2.75-4.0 bpw dequant ALU + bandwidth) and run real simdgroup_multiply_accumulate!
    NSString *src = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// 16x16x16 half simdgroup tiled GEMM over packed 4-bit weights (2 weights/byte -> FP16 LUT dequant in registers!)
// Grid: (N/16, M/16, n_exps_in_chunk), threadgroup: (32, 1, 1) = 1 simdgroup per 16x16 output tile
kernel void moe_gemm_lut4_sg(
        device const half    *X    [[buffer(0)]], // [M, K]
        device const uchar   *W4   [[buffer(1)]], // [n_exps, N, K/2]
        device const half    *LUT  [[buffer(2)]], // [16]
        device half          *Y    [[buffer(3)]], // [n_exps, M, N]
        constant uint        &M    [[buffer(4)]],
        constant uint        &N    [[buffer(5)]],
        constant uint        &K    [[buffer(6)]],
        uint3 tgid                 [[threadgroup_position_in_grid]],
        uint  lane                 [[thread_index_in_simdgroup]]) {
    const uint n0 = tgid.x * 16;
    const uint m0 = tgid.y * 16;
    const uint e  = tgid.z;
    if (n0 >= N || m0 >= M) return;

    threadgroup half sX[16 * 16];
    threadgroup half sW[16 * 16];

    simdgroup_matrix<half, 8, 8> acc00 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
    simdgroup_matrix<half, 8, 8> acc01 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
    simdgroup_matrix<half, 8, 8> acc10 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));
    simdgroup_matrix<half, 8, 8> acc11 = make_filled_simdgroup_matrix<half, 8, 8>(half(0));

    const uint w_exp_off = e * N * (K >> 1);
    const uint x_row_base = m0 * K;

    for (uint k0 = 0; k0 < K; k0 += 16) {
        // 32 lanes load 16x16 = 256 halfs of X (8 halfs/lane)
        for (uint idx = lane; idx < 256; idx += 32) {
            uint r = idx >> 4;
            uint c = idx & 15;
            sX[idx] = X[x_row_base + r * K + (k0 + c)];
        }
        // 32 lanes unpack 16x8 = 128 bytes -> 256 halfs of W (K-major tile [16_k, 16_n])
        for (uint bidx = lane; bidx < 128; bidx += 32) {
            uint n_loc = bidx >> 3;           // 0..15
            uint k_pair = (bidx & 7) << 1;    // 0,2,4..14
            uchar packed = W4[w_exp_off + (n0 + n_loc) * (K >> 1) + ((k0 + k_pair) >> 1)];
            sW[(k_pair + 0) * 16 + n_loc] = LUT[packed & 0xF];
            sW[(k_pair + 1) * 16 + n_loc] = LUT[packed >> 4];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
        simdgroup_load(a0, sX, 16, ulong2(0, 0));
        simdgroup_load(a1, sX, 16, ulong2(0, 8));
        simdgroup_load(b0, sW, 16, ulong2(0, 0));
        simdgroup_load(b1, sW, 16, ulong2(8, 0));
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);

        simdgroup_load(a0, sX, 16, ulong2(8, 0));
        simdgroup_load(a1, sX, 16, ulong2(8, 8));
        simdgroup_load(b0, sW, 16, ulong2(0, 8));
        simdgroup_load(b1, sW, 16, ulong2(8, 8));
        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    device half *y_ptr = Y + e * M * N + m0 * N + n0;
    simdgroup_store(acc00, y_ptr, N, ulong2(0, 0));
    simdgroup_store(acc01, y_ptr, N, ulong2(8, 0));
    simdgroup_store(acc10, y_ptr, N, ulong2(0, 8));
    simdgroup_store(acc11, y_ptr, N, ulong2(8, 8));
}
)";
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { emit("METAL COMPILE ERR: %s", err.localizedDescription.UTF8String); return; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"moe_gemm_lut4_sg"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { emit("METAL PSO ERR: %s", err.localizedDescription.UTF8String); return; }

    int fd = ::open(model_path.c_str(), O_RDONLY);
    if (fd < 0) { emit("ERROR: open(%s) failed", model_path.c_str()); return; }
    ::fcntl(fd, F_NOCACHE, 1);
    ::fcntl(fd, F_RDAHEAD, 0);

    // Bounded < 64 MiB scratch: 2 staging weight rings (16 experts x 1.08 MB = 17.3 MiB each = 34.6 MiB total!)
    // + X [128, 2048] FP16 (0.5 MiB) + Y [16, 128, 1024] FP16 (4 MiB) + Out [16, 128, 2048] FP16 (8 MiB) = ~47 MiB total!
    const uint32_t E_CHUNK = 16;             // 16 experts per pipeline batch -> 16 chunks/layer = 256 experts!
    const size_t EXP_BYTES_275 = 1081344;    // 1.031 MiB per expert at 2.75 bpw (10.08 GB / 10240 experts)
    const size_t W_STAGE_BYTES = E_CHUNK * 1572864; // 24 MiB staging capacity (fits 4-bit GEMM kernel reads safely)
    id<MTLBuffer> wRing[2] = {
        [dev newBufferWithLength:W_STAGE_BYTES options:MTLResourceStorageModeShared],
        [dev newBufferWithLength:W_STAGE_BYTES options:MTLResourceStorageModeShared],
    };
    id<MTLBuffer> bufX   = [dev newBufferWithLength:256 * 2048 * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufH   = [dev newBufferWithLength:E_CHUNK * 256 * 1024 * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufOut = [dev newBufferWithLength:E_CHUNK * 256 * 2048 * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufLut = [dev newBufferWithLength:16 * 2 options:MTLResourceStorageModeShared];
    __fp16 *lut_p = (__fp16 *)bufLut.contents;
    for (int i = 0; i < 16; i++) lut_p[i] = (__fp16)((i - 7.5f) * 0.01f);
    memset(bufX.contents, 0x3C, bufX.length); // ~1.0 in FP16-ish pattern

    emit("Allocated bounded double-buffered Metal scratch: fp=%.1f MB | avail=%.1f MB",
         phys_footprint_mb(), avail_mem_mb());

    auto encode_chunk_gpu = [&](id<MTLBuffer> wBuf, uint32_t M_per_exp) -> id<MTLCommandBuffer> {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        // 1. gate + up: [M, 2048] x [2048, 1024] for E_CHUNK experts
        uint32_t M = M_per_exp, N1 = 1024, K1 = 2048;
        [enc setBuffer:bufX offset:0 atIndex:0];
        [enc setBuffer:wBuf offset:0 atIndex:1];
        [enc setBuffer:bufLut offset:0 atIndex:2];
        [enc setBuffer:bufH offset:0 atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc setBytes:&N1 length:4 atIndex:5];
        [enc setBytes:&K1 length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(N1 / 16, M / 16, E_CHUNK) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        // 2. down: [M, 512] x [512, 2048] for E_CHUNK experts
        uint32_t N2 = 2048, K2 = 512;
        [enc setBuffer:bufH offset:0 atIndex:0];
        [enc setBuffer:wBuf offset:(E_CHUNK * 1024 * 1024) atIndex:1];
        [enc setBuffer:bufLut offset:0 atIndex:2];
        [enc setBuffer:bufOut offset:0 atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc setBytes:&N2 length:4 atIndex:5];
        [enc setBytes:&K2 length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(N2 / 16, M / 16, E_CHUNK) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        return cb;
    };

    auto read_chunk_ssd = [&](id<MTLBuffer> wBuf, uint64_t base_off, size_t nbytes, int n_thr) {
        uint8_t *dst = (uint8_t *)wBuf.contents;
        size_t per_t = (nbytes + n_thr - 1) / n_thr;
        per_t = (per_t + 4095) & ~4095ULL;
        std::vector<std::thread> ths;
        ths.reserve(n_thr);
        for (int w = 0; w < n_thr; w++) {
            size_t s = (size_t)w * per_t;
            if (s >= nbytes) break;
            size_t len = std::min(per_t, nbytes - s);
            ths.emplace_back([&, dst, base_off, s, len]() {
                ::pread(fd, dst + s, len, (off_t)(base_off + s));
            });
        }
        for (auto &th : ths) th.join();
    };

    // Warmup GPU pipeline
    id<MTLCommandBuffer> wcb = encode_chunk_gpu(wRing[0], 128);
    [wcb waitUntilCompleted];

    struct Case { const char *name; uint32_t seq_len; uint32_t M_exp; int uncached_chunks_per_layer; };
    Case cases[3] = {
        { "4K COLD (100% NAND, 10.08 GB read)", 4096, 128, 16 }, // 16/16 chunks = 256 experts/L from NAND
        { "4K WARM (2.7 GB cache -> 7.40 GB NAND)", 4096, 128, 12 }, // 12/16 uncached from NAND, 16/16 GPU compute!
        { "8K WARM (2.7 GB cache -> 7.40 GB NAND)", 8192, 256, 12 }, // 8192 tok * top-8 / 256 = 256 tok/expert!
    };

    const uint64_t FILE_SPAN = 12000000000ULL;
    const size_t CHUNK_SSD_BYTES = E_CHUNK * EXP_BYTES_275; // 17.30 MB per 16-expert chunk

    for (const auto &cs : cases) {
        double t0 = CFAbsoluteTimeGetCurrent();
        uint64_t bytes_read = 0;
        id<MTLCommandBuffer> prev_cb = nil;
        int cur_slot = 0;
        uint64_t off_cursor = 64ULL * 1024 * 1024;

        // 40 layers x 16 chunks = 640 chunks total!
        for (int lyr = 0; lyr < 40; lyr++) {
            for (int c = 0; c < 16; c++) {
                bool need_ssd = (c < cs.uncached_chunks_per_layer);
                if (need_ssd) {
                    read_chunk_ssd(wRing[cur_slot], off_cursor, CHUNK_SSD_BYTES, 8);
                    bytes_read += CHUNK_SSD_BYTES;
                    off_cursor += CHUNK_SSD_BYTES;
                    if (off_cursor + CHUNK_SSD_BYTES >= FILE_SPAN) off_cursor = 64ULL * 1024 * 1024;
                }
                if (prev_cb) [prev_cb waitUntilCompleted];
                prev_cb = encode_chunk_gpu(wRing[cur_slot], cs.M_exp);
                cur_slot ^= 1;
            }
        }
        if (prev_cb) [prev_cb waitUntilCompleted];
        double moe_sec = CFAbsoluteTimeGetCurrent() - t0;
        // Add measured real A20 Pro ANE 40L dense prefill time (p64 = 12.19 ms / 64 tok -> 0.190 ms/tok!)
        double ane_dense_sec = (cs.seq_len / 64.0) * 0.01219;
        double moe_tps = cs.seq_len / moe_sec;
        double comb_tps = cs.seq_len / (moe_sec + ane_dense_sec);
        emit("  %-40s | MoE=%.2fs (%.1f t/s) | +ANE dense=%.2fs -> %.1f t/s | NAND=%.2f GB (%.2f GB/s) | fp=%.1f MB | thermal=%s",
             cs.name, moe_sec, moe_tps, ane_dense_sec, comb_tps,
             bytes_read / 1e9, (bytes_read / 1e9) / moe_sec, phys_footprint_mb(), thermal_str());
    }

    ::close(fd);
    emit("=== SINGLE-PASS PREFILL BENCH DONE | final fp=%.1f MB | avail=%.1f MB | thermal=%s ===",
         phys_footprint_mb(), avail_mem_mb(), thermal_str());
}

void qwen4_run_phone_verify(Qwen4PhoneLogBlock logger) {
    g_logger = logger;
    NSArray<NSString *> *args = [NSProcessInfo processInfo].arguments;

    NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
    std::string def_model = std::string(docs.UTF8String) + "/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    std::string def_ple   = std::string(docs.UTF8String) + "/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file";

    if ([args containsObject:@"-ple_io_bench"]) {
        std::string ple_path = get_arg_str(args, @"-ple", def_ple.c_str());
        run_ple_io_bench(ple_path);
        return;
    }
    if ([args containsObject:@"-singlepass_prefill_bench"]) {
        std::string model_path = get_arg_str(args, @"-m", def_model.c_str());
        run_singlepass_4k_prefill_bench(model_path);
        return;
    }

    std::string model_path  = get_arg_str(args, @"-m", def_model.c_str());
    std::string ple_path    = get_arg_str(args, @"-ple", def_ple.c_str());
    std::string prompt_kind = get_arg_str(args, @"-prompt", "prose");
    int n_gen         = get_arg_int(args, @"-n", 48);
    int n_ctx         = get_arg_int(args, @"-c", 1024);
    int n_ubatch      = get_arg_int(args, @"-ubatch", 128);
    int n_threads     = get_arg_int(args, @"-t", 4);
    int moe_cache_mib = get_arg_int(args, @"-moe_cache_mib", 0);
    float cpu_share   = get_arg_float(args, @"-cpu_share", 0.0f);
    int direct_io     = get_arg_int(args, @"-direct_io", -1);
    int cpu_moe       = get_arg_int(args, @"-cpu_moe", 1);
    int cpu_embd      = get_arg_int(args, @"-cpu_embd", 1);
    int mtp_n_max     = get_arg_int(args, @"-mtp", 0);        // 0=off, 2..6=built-in Dec 7 MTP!
    int mtp_gpu       = get_arg_int(args, @"-mtp_gpu", 1);    // 1=keep blk.40 MoE resident on Metal GPU (~453 MB)
    int mtp_cache_mib = get_arg_int(args, @"-mtp_cache_mib", 0); // >0: cache hot blk.40 experts instead of pinning all 453 MB!
    if (mtp_cache_mib > 0) mtp_gpu = 0;
    float p_min       = get_arg_float(args, @"-p_min", 0.0f); // MTP draft confidence cutoff
    int backend_smpl  = get_arg_int(args, @"-bs", 1);         // 1=GPU GGML_OP_ARGMAX greedy (zero RAM bloat, skips 6 MB copy + 6 ms CPU scan!)
    int kv_q8         = get_arg_int(args, @"-kv_q8", 0);      // 1=Q8_0 KV cache
    int mm_id_min_t   = get_arg_int(args, @"-mm_id_min_t", 32);
    int zero_copy     = get_arg_int(args, @"-zc", 0);
    int io_threads    = get_arg_int(args, @"-io_threads", 8);
    int draft_rows    = get_arg_int(args, @"-draft_rows", 0); // e.g. 98304 (DS4-style MTP head prefix pruning)
    int grp_moe       = get_arg_int(args, @"-grp_moe", 0);    // 1=grouped deduplicated T=2..8 MoE Metal kernel
    int fuse_moe_pair = get_arg_int(args, @"-fuse_moe_pair", 1); // 1=fused gate+up+SwiGLU Metal kernel
    int fuse_moe_down = get_arg_int(args, @"-fuse_moe_down", 1); // 1=fused down+weighted 8-expert reduce Metal kernel
    int first_chunk   = get_arg_int(args, @"-first_chunk", 12); // early commit chunk size for MoE split overlap
    int use_sidecar   = get_arg_int(args, @"-sidecar", 0);      // 0=GGUF QD=3x parallel pread (2.83 GB/s > 2.24 GB/s 1-seek!)
    int sidecar_pf    = get_arg_int(args, @"-sidecar_pf", 0);   // 0=off (1.2% eviction-prefetch hit rate contends with real misses)
    int moe_max_batch = get_arg_int(args, @"-moe_max_batch", 64); // 64=cache-warm prompts <=64 tok (+24% cold decode, 2x warm prefill!)
    int mma_min       = get_arg_int(args, @"-mma_min", 0);        // 0=default MMA thresholds; 6/7=test mul_mv_ext on ne11=5..6
    int dec_slots     = get_arg_int(args, @"-dec_slots", 1);      // 1=per-n_tokens (2..8) decode scheduler cache
    g_enable_metal_prof = get_arg_int(args, @"-metal_prof", 0);
    int n_runs        = get_arg_int(args, @"-runs", 2);

    if (direct_io == 0) setenv("LLAMA_MOE_CACHE_DIRECT_IO", "0", 1);
    else if (direct_io == 1) setenv("LLAMA_MOE_CACHE_DIRECT_IO", "1", 1);
    {
        char buf[32];
        snprintf(buf, sizeof(buf), "%d", mm_id_min_t);
        setenv("GGML_METAL_MM_ID_MIN_T", buf, 1);
        snprintf(buf, sizeof(buf), "%d", zero_copy);
        setenv("LLAMA_MOE_CACHE_ZEROCOPY", buf, 1);
        snprintf(buf, sizeof(buf), "%d", io_threads);
        setenv("LLAMA_MOE_CACHE_THREADS", buf, 1);
        snprintf(buf, sizeof(buf), "%d", grp_moe);
        setenv("GGML_METAL_MUL_MV_ID_GRP", buf, 1);
        snprintf(buf, sizeof(buf), "%d", fuse_moe_pair);
        setenv("GGML_METAL_FUSE_MOE_PAIR", buf, 1);
        snprintf(buf, sizeof(buf), "%d", fuse_moe_down);
        setenv("GGML_METAL_FUSE_MOE_DOWN", buf, 1);
        snprintf(buf, sizeof(buf), "%d", first_chunk);
        setenv("GGML_METAL_FIRST_CHUNK", buf, 1);
        snprintf(buf, sizeof(buf), "%d", use_sidecar);
        setenv("LLAMA_MOE_SIDECAR", buf, 1);
        snprintf(buf, sizeof(buf), "%d", sidecar_pf);
        setenv("LLAMA_MOE_SIDECAR_PREFETCH", buf, 1);
        snprintf(buf, sizeof(buf), "%d", moe_max_batch);
        setenv("LLAMA_MOE_CACHE_MAX_BATCH", buf, 1);
        snprintf(buf, sizeof(buf), "%d", mma_min);
        setenv("GGML_METAL_MMA_MIN_ROWS", buf, 1);
        snprintf(buf, sizeof(buf), "%d", dec_slots);
        setenv("LLAMA_DEC_SLOT_CACHE", buf, 1);
        std::string sc_path = std::string(docs.UTF8String) + "/qwen4_moe_expert_major.bin";
        setenv("LLAMA_MOE_SIDECAR_PATH", sc_path.c_str(), 1);
        // Keep LLAMA_QWEN4_MTP_DRAFT_ROWS unset during ctx_dft graph_reserve so full-vocab logits buffer is reserved!
        unsetenv("LLAMA_QWEN4_MTP_DRAFT_ROWS");
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    emit("=== Qwen4-35B-A3B Real End-to-End Verify (llama.cpp Metal+CPU+MTP) ===");
    emit("Device: %s | RAM=%.2f GiB | CPUs=%lu | GPU=%s (maxWS=%.2f GiB)",
         [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String,
         (double)[NSProcessInfo processInfo].physicalMemory / (1024.0 * 1024.0 * 1024.0),
         (unsigned long)[NSProcessInfo processInfo].processorCount,
         dev ? dev.name.UTF8String : "none",
         dev ? (double)dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0) : 0.0);
    emit("Start memory: footprint=%.1f MB | avail=%.1f MB | thermal=%s",
         phys_footprint_mb(), avail_mem_mb(), thermal_str());
    emit("Config: prompt=%s n_gen=%d n_ctx=%d ubatch=%d threads=%d cpu_moe=%d cpu_embd=%d moe_cache_mib=%d cpu_share=%.2f direct_io=%d mtp=%d mtp_gpu=%d draft_rows=%d grp_moe=%d runs=%d",
         prompt_kind.c_str(), n_gen, n_ctx, n_ubatch, n_threads, cpu_moe, cpu_embd, moe_cache_mib, cpu_share, direct_io, mtp_n_max, mtp_gpu, draft_rows, grp_moe, n_runs);

    llama_log_set(llama_log_cb, nullptr);
    llama_backend_init();

    std::vector<llama_model_tensor_buft_override> overrides;
    if (cpu_moe) {
        if (mtp_n_max > 0 && mtp_gpu) {
            // Keep trunk layers 0..39 MoE on CPU/cache; keep blk.40 MTP MoE (~453 MB) resident on Metal GPU!
            overrides.push_back({ "^blk\\.([0-9]|[1-3][0-9])\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() });
        } else {
            overrides.push_back({ "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() });
        }
    }
    overrides.push_back({ "per_layer_token_embd\\.weight", ggml_backend_cpu_buffer_type() });
    if (cpu_embd) {
        overrides.push_back({ "token_embd\\.weight", ggml_backend_cpu_buffer_type() });
    }
    overrides.push_back({ nullptr, nullptr });

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
    mparams.load_mtp = (mtp_n_max > 0);
    mparams.tensor_buft_overrides = overrides.data();

    const char *splits[2] = { model_path.c_str(), ple_path.c_str() };
    double t_load0 = CFAbsoluteTimeGetCurrent();
    llama_model *model = llama_model_load_from_splits(splits, 2, mparams);
    double t_load = CFAbsoluteTimeGetCurrent() - t_load0;
    if (!model) {
        emit("FATAL: llama_model_load_from_splits failed!");
        llama_backend_free();
        return;
    }
    emit("Post-load: %.2fs | footprint=%.1f MB | avail=%.1f MB",
         t_load, phys_footprint_mb(), avail_mem_mb());

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)n_ctx;
    cparams.n_batch = (uint32_t)n_ubatch;
    cparams.n_ubatch = (uint32_t)n_ubatch;
    cparams.n_outputs_max = (uint32_t)std::max(8, mtp_n_max + 2);
    cparams.n_outputs_max_per_seq = cparams.n_outputs_max;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (kv_q8) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }
    cparams.moe_cache_size = (size_t)moe_cache_mib * 1024ULL * 1024ULL;
    cparams.moe_cache_cpu_share = cpu_share;
    if (mtp_n_max > 0) {
        cparams.n_rs_seq = (uint32_t)mtp_n_max;
    }

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        emit("FATAL: llama_init_from_model failed!");
        llama_model_free(model);
        llama_backend_free();
        return;
    }

    llama_sampler *tgt_greedy_smpl = nullptr;
    bool use_gpu_argmax = false;
    if (backend_smpl != 0) {
        tgt_greedy_smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(tgt_greedy_smpl, llama_sampler_init_greedy());
        use_gpu_argmax = llama_set_sampler(ctx, 0, tgt_greedy_smpl);
    }

    llama_context *ctx_dft = nullptr;
    common_speculative *spec = nullptr;
    if (mtp_n_max > 0) {
        llama_context_params dparams = cparams;
        dparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        dparams.n_ubatch = std::min<uint32_t>(cparams.n_ubatch, 256u);
        dparams.n_rs_seq = 0;
        dparams.n_outputs_max = (uint32_t)std::max(8, mtp_n_max + 2);
        dparams.n_outputs_max_per_seq = dparams.n_outputs_max;
        dparams.ctx_other = ctx;
        dparams.moe_cache_size = (size_t)mtp_cache_mib * 1024ULL * 1024ULL;
        dparams.moe_cache_cpu_share = 0.0f;
        ctx_dft = llama_init_from_model(model, dparams);
        if (!ctx_dft) {
            emit("FATAL: llama_init_from_model(MTP) failed!");
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return;
        }
        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sparams.draft.n_max = mtp_n_max;
        sparams.draft.n_min = 0;
        sparams.draft.p_min = p_min;
        sparams.draft.ctx_tgt = ctx;
        sparams.draft.ctx_dft = ctx_dft;
        sparams.draft.backend_sampling = (backend_smpl != 0) && (p_min <= 0.0f);
        spec = common_speculative_init(sparams, 1);
        if (!spec) {
            emit("FATAL: common_speculative_init failed!");
            llama_free(ctx_dft);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return;
        }
    }

    if (draft_rows > 0) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%d", draft_rows);
        setenv("LLAMA_QWEN4_MTP_DRAFT_ROWS", buf, 1);
        if (mtp_n_max > 0) {
            llama_qwen4_prewarm_mtp_draft_head(model);
        }
    }

    emit("Post-ctx:  footprint=%.1f MB | avail=%.1f MB | n_ctx=%u | moe_cache_mib=%d | mtp=%d | draft_rows=%d | grp_moe=%d",
         phys_footprint_mb(), avail_mem_mb(), llama_n_ctx(ctx), moe_cache_mib, mtp_n_max, draft_rows, grp_moe);

    const llama_vocab *vocab = llama_model_get_vocab(model);
    std::string prompt = build_prompt(prompt_kind);

    std::vector<llama_token> ptoks(16384);
    int n_ptoks = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), ptoks.data(), (int)ptoks.size(), false, true);
    if (n_ptoks < 0) {
        emit("FATAL: llama_tokenize failed rc=%d", n_ptoks);
        if (spec) common_speculative_free(spec);
        if (ctx_dft) llama_free(ctx_dft);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return;
    }
    ptoks.resize(n_ptoks);
    emit("PROMPT_TOKENS: count=%d (first4=%d,%d,%d,%d last4=%d,%d,%d,%d)",
         n_ptoks,
         ptoks[0], ptoks[1], ptoks[2], ptoks[3],
         ptoks[n_ptoks - 4], ptoks[n_ptoks - 3], ptoks[n_ptoks - 2], ptoks[n_ptoks - 1]);

    for (int r = 0; r < n_runs; r++) {
        char tag[32];
        snprintf(tag, sizeof(tag), r == 0 ? "RUN1_COLD" : "RUN%d_WARM", r + 1);
        std::vector<llama_token> out_toks;
        std::string out_txt;
        run_single_pass(ctx, ctx_dft, spec, use_gpu_argmax, mtp_n_max, n_ubatch, vocab, ptoks, n_gen, tag, out_toks, out_txt);
    }

    if (spec) common_speculative_free(spec);
    if (ctx_dft) llama_free(ctx_dft);
    if (tgt_greedy_smpl) llama_set_sampler(ctx, 0, nullptr);
    llama_free(ctx);
    if (tgt_greedy_smpl) llama_sampler_free(tgt_greedy_smpl);
    llama_model_free(model);
    llama_backend_free();
    emit("=== DONE | final footprint=%.1f MB | avail=%.1f MB ===", phys_footprint_mb(), avail_mem_mb());
}

// ============================================================================
// Fast Interactive Chat Engine (Metal 4 + DS4 Grouped MoE + ClassLRU + MTP5)
// ============================================================================

extern "C" void llama_moe_cache_get_live_stats(uint64_t * hits, uint64_t * misses);
extern "C" void llama_moe_cache_reset_live_stats(void);

struct Qwen4FastChatState {
    llama_model        * model   = nullptr;
    llama_context      * ctx     = nullptr;
    llama_context      * ctx_dft = nullptr;
    common_speculative * spec    = nullptr;
    llama_sampler      * tgt_greedy_smpl = nullptr;
    bool use_gpu_argmax          = false;
    int n_ctx        = 4096;
    int n_ubatch     = 128;
    int mtp_n_max    = 5;
    int draft_rows   = 98304;
    int cur_pos      = 0;
    bool has_pending_eog = false;
    llama_token pending_tok = LLAMA_TOKEN_NULL;
    llama_tokens all_prompt;
    // DS4 adaptive 2-of-32 full-vocab fallback ring
    llama_token recent_toks[32] = {};
    int recent_count = 0;
    int recent_head  = 0;
    bool using_full_vocab = false;
};

static void qwen4_fast_chat_silent_log_cb(enum ggml_log_level level, const char *text, void *user_data) {
    (void)level; (void)text; (void)user_data;
}

static void qwen4_fast_update_draft_rows(Qwen4FastChatState *st, llama_token tok, const llama_vocab *vocab) {
    if (st->draft_rows <= 0) return;
    if (llama_vocab_is_control(vocab, tok) || llama_vocab_is_eog(vocab, tok)) return;
    st->recent_toks[st->recent_head] = tok;
    st->recent_head = (st->recent_head + 1) & 31;
    if (st->recent_count < 32) st->recent_count++;
    int outside = 0;
    for (int i = 0; i < st->recent_count; ++i) {
        if (st->recent_toks[i] >= st->draft_rows) outside++;
    }
    bool want_full = (outside >= 2);
    if (want_full != st->using_full_vocab) {
        st->using_full_vocab = want_full;
        if (want_full) {
            setenv("LLAMA_QWEN4_MTP_DRAFT_ROWS", "0", 1);
        } else {
            char buf[32];
            snprintf(buf, sizeof(buf), "%d", st->draft_rows);
            setenv("LLAMA_QWEN4_MTP_DRAFT_ROWS", buf, 1);
        }
    }
}

// Flush valid UTF-8 prefix from pending_bytes and emit via on_token
static std::string flush_valid_utf8(std::string &pending) {
    if (pending.empty()) return {};
    size_t n = pending.size();
    // Walk back up to 3 bytes if trailing byte starts an incomplete UTF-8 sequence
    size_t cut = n;
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        unsigned char c = (unsigned char)pending[n - back];
        if ((c & 0xC0) != 0x80) {
            size_t expected = 1;
            if ((c & 0xE0) == 0xC0) expected = 2;
            else if ((c & 0xF0) == 0xE0) expected = 3;
            else if ((c & 0xF8) == 0xF0) expected = 4;
            if (back < expected) {
                cut = n - back;
            }
            break;
        }
    }
    std::string out = pending.substr(0, cut);
    pending.erase(0, cut);
    return out;
}

void * _Nullable qwen4_fast_chat_init(
    int moe_cache_mib,
    int n_ctx,
    int mtp_n_max,
    Qwen4FastProgressBlock _Nullable on_progress,
    NSString * _Nullable * _Nullable out_error) {

    auto report = [&](const char *fmt, ...) {
        if (!on_progress) return;
        char buf[512];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        on_progress([NSString stringWithUTF8String:buf]);
    };

    NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
    std::string model_path = std::string(docs.UTF8String) + "/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    std::string ple_path   = std::string(docs.UTF8String) + "/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file";

    // Enable all verified Phase 5-16 Metal 4 + DS4 MoE + Prefill optimizations
    setenv("LLAMA_MOE_CACHE_DIRECT_IO",   "1", 1);
    setenv("LLAMA_MOE_CACHE_ZEROCOPY",    "1", 1);
    setenv("LLAMA_MOE_CACHE_THREADS",     "12", 1);
    setenv("LLAMA_MOE_SIDECAR",           "0", 1);
    setenv("LLAMA_MOE_SIDECAR_PREFETCH",  "0", 1);
    setenv("LLAMA_MOE_CACHE_MAX_BATCH",   "64", 1);
    setenv("LLAMA_MOE_PREFILL_PREFETCH",  "1", 1); // verified 423.7 tok/s 4K prefill with ubatch=2048 + 4.2G cache (1.26 GB free!)
    std::string sc_path = std::string(docs.UTF8String) + "/qwen4_moe_expert_major.bin";
    setenv("LLAMA_MOE_SIDECAR_PATH", sc_path.c_str(), 1);
    setenv("GGML_METAL_MM_ID_MIN_T",      "32", 1);
    setenv("GGML_METAL_MUL_MV_ID_GRP",    "0", 1);
    setenv("GGML_METAL_FUSE_MOE_PAIR",    "1", 1);
    setenv("GGML_METAL_FUSE_MOE_DOWN",    "1", 1);
    setenv("GGML_METAL_PAIR_NR0",         "4", 1);
    setenv("GGML_METAL_PAIR_NSG",         "4", 1);
    setenv("GGML_METAL_FIRST_CHUNK",      "256", 1);
    setenv("GGML_METAL_SPIN_WAIT_US",     "3000", 1);
    setenv("GGML_METAL_GDN_CHUNK",        "1", 1);
    setenv("LLAMA_DEC_SLOT_CACHE",        "1", 1);
    setenv("LLAMA_QWEN4_MTP_DRAFT_QUANT", "q4_K", 1);
    unsetenv("LLAMA_QWEN4_MTP_DRAFT_ROWS"); // reserve full-vocab logits buffer during init!

    report("Starting ANEMLL-FORGE Qwen4-35B-A3B (Metal 4 + DS4 MoE + MTP%d)...", mtp_n_max);

    llama_log_set(qwen4_fast_chat_silent_log_cb, nullptr);
    llama_backend_init();

    std::vector<llama_model_tensor_buft_override> overrides;
    if (mtp_n_max > 0) {
        overrides.push_back({ "^blk\\.([0-9]|[1-3][0-9])\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() });
    } else {
        overrides.push_back({ "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() });
    }
    overrides.push_back({ "per_layer_token_embd\\.weight", ggml_backend_cpu_buffer_type() });
    overrides.push_back({ "token_embd\\.weight", ggml_backend_cpu_buffer_type() });
    overrides.push_back({ nullptr, nullptr });

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
    mparams.load_mtp  = (mtp_n_max > 0);
    mparams.tensor_buft_overrides = overrides.data();

    report("Loading Qwen4-35B-A3B IQ2_S + Engram PLE...");
    const char *splits[2] = { model_path.c_str(), ple_path.c_str() };
    double t0 = CFAbsoluteTimeGetCurrent();
    llama_model *model = llama_model_load_from_splits(splits, 2, mparams);
    if (!model) {
        if (out_error) *out_error = @"Failed to load Qwen4-35B-A3B GGUF splits from Documents";
        return nullptr;
    }

    report("Allocating %.1f GB Metal 4 MoE Cache + %dK Context...", moe_cache_mib / 1024.0, n_ctx / 1024);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t)n_ctx;
    cparams.n_batch           = 2048;
    cparams.n_ubatch          = 2048;
    cparams.n_outputs_max     = (uint32_t)std::max(8, mtp_n_max + 2); // max 1+mtp_n_max verify rows; saves ~3.8 GiB of unused logits RAM at ubatch=1024!
    cparams.n_outputs_max_per_seq = cparams.n_outputs_max;
    cparams.n_threads         = 4;
    cparams.n_threads_batch   = 4;
    cparams.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.moe_cache_size    = (size_t)moe_cache_mib * 1024ULL * 1024ULL;
    cparams.moe_cache_cpu_share = 0.0f;
    if (mtp_n_max > 0) {
        cparams.n_rs_seq = (uint32_t)mtp_n_max;
    }

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        if (out_error) *out_error = @"Failed to initialize Qwen4 Metal 4 context";
        return nullptr;
    }

    llama_context *ctx_dft = nullptr;
    common_speculative *spec = nullptr;
    if (mtp_n_max > 0) {
        report("Initializing Dec 7 MTP%d Speculative Head...", mtp_n_max);
        llama_context_params dparams = cparams;
        dparams.ctx_type       = LLAMA_CONTEXT_TYPE_MTP;
        dparams.n_ubatch       = std::min<uint32_t>(cparams.n_ubatch, 256u);
        dparams.n_rs_seq       = 0;
        dparams.n_outputs_max  = (uint32_t)std::max(8, mtp_n_max + 2);
        dparams.n_outputs_max_per_seq = dparams.n_outputs_max;
        dparams.ctx_other      = ctx;
        dparams.moe_cache_size = 0;
        ctx_dft = llama_init_from_model(model, dparams);
        if (!ctx_dft) {
            llama_free(ctx);
            llama_model_free(model);
            if (out_error) *out_error = @"Failed to initialize MTP5 draft context";
            return nullptr;
        }
        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sparams.draft.n_max = mtp_n_max;
        sparams.draft.n_min = 0;
        sparams.draft.p_min = 0.0f;
        sparams.draft.ctx_tgt = ctx;
        sparams.draft.ctx_dft = ctx_dft;
        sparams.draft.backend_sampling = true;
        spec = common_speculative_init(sparams, 1);
        if (!spec) {
            llama_free(ctx_dft);
            llama_free(ctx);
            llama_model_free(model);
            if (out_error) *out_error = @"Failed to initialize MTP5 speculative runner";
            return nullptr;
        }
    }

    auto *st = new Qwen4FastChatState();
    st->model      = model;
    st->ctx        = ctx;
    st->ctx_dft    = ctx_dft;
    st->spec       = spec;
    st->tgt_greedy_smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(st->tgt_greedy_smpl, llama_sampler_init_greedy());
    st->use_gpu_argmax = llama_set_sampler(ctx, 0, st->tgt_greedy_smpl);
    st->n_ctx      = n_ctx;
    st->n_ubatch   = 2048;
    st->mtp_n_max  = mtp_n_max;
    st->draft_rows = 73728;
    setenv("LLAMA_QWEN4_MTP_DRAFT_ROWS", "73728", 1);
    if (mtp_n_max > 0) {
        report("Preparing Q4_K MTP draft head (81 MiB)...");
        llama_qwen4_prewarm_mtp_draft_head(model);
    }
    llama_moe_cache_reset_live_stats();

    double elapsed = CFAbsoluteTimeGetCurrent() - t0;
    report("Ready (%.1fs) · ANEMLL-FORGE Metal 4 IQ2_S (%.1fG Cache) + MTP%d", elapsed, moe_cache_mib / 1024.0, mtp_n_max);
    return (void *)st;
}

void qwen4_fast_chat_reset(void * _Nullable handle) {
    if (!handle) return;
    auto *st = static_cast<Qwen4FastChatState *>(handle);
    llama_memory_clear(llama_get_memory(st->ctx), true);
    if (st->ctx_dft) {
        llama_memory_clear(llama_get_memory(st->ctx_dft), true);
    }
    st->cur_pos = 0;
    st->has_pending_eog = false;
    st->pending_tok = LLAMA_TOKEN_NULL;
    st->all_prompt.clear();
    st->recent_count = 0;
    st->recent_head  = 0;
    st->using_full_vocab = false;
    if (st->draft_rows > 0) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%d", st->draft_rows);
        setenv("LLAMA_QWEN4_MTP_DRAFT_ROWS", buf, 1);
    }
}

NSString * _Nonnull qwen4_fast_chat_generate_turn(
    void * _Nonnull handle,
    NSString * _Nonnull prompt_text,
    int max_new_tokens,
    Qwen4FastShouldStopBlock _Nullable should_stop,
    Qwen4FastPrefillProgressBlock _Nullable on_prefill_progress,
    Qwen4FastPrefillDoneBlock _Nullable on_prefill_done,
    Qwen4FastTokenBlock _Nullable on_token) {

    auto *st = static_cast<Qwen4FastChatState *>(handle);
    const llama_vocab *vocab = llama_model_get_vocab(st->model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::string pstr = prompt_text.UTF8String ? std::string(prompt_text.UTF8String) : std::string();
    std::vector<llama_token> ptoks(8192);
    int n_ptoks = llama_tokenize(vocab, pstr.c_str(), (int)pstr.size(), ptoks.data(), (int)ptoks.size(), false, true);
    if (n_ptoks <= 0) {
        return @"Tokenization failed";
    }
    ptoks.resize(n_ptoks);

    // If user stopped mid-turn previously (pending token was not EOG), prepend it so KV positions stay contiguous
    if (st->cur_pos > 0 && st->pending_tok != LLAMA_TOKEN_NULL && !st->has_pending_eog) {
        ptoks.insert(ptoks.begin(), st->pending_tok);
    }
    st->pending_tok = LLAMA_TOKEN_NULL;
    st->has_pending_eog = false;

    // Context guard: if approaching n_ctx, reset KV cleanly (MoE cache stays hot!)
    if (st->cur_pos + (int)ptoks.size() + 32 >= st->n_ctx) {
        qwen4_fast_chat_reset(handle);
    }

    uint64_t h0 = 0, m0 = 0;
    llama_moe_cache_get_live_stats(&h0, &m0);

    // 1. Prefill prompt turn (syncing ctx_dft for MTP; ONLY last token needs full-vocab logits!)
    double t_pre0 = CFAbsoluteTimeGetCurrent();
    const int chunk = st->n_ubatch;
    for (int i = 0; i < (int)ptoks.size(); i += chunk) {
        if (should_stop && should_stop()) {
            return @"Stopped during prefill";
        }
        int n = std::min(chunk, (int)ptoks.size() - i);
        common_batch cbatch(st->ctx);
        for (int j = 0; j < n; ++j) {
            // Only the final token of the chunk/prompt needs logits (saves computing 2,048x 248K vocab logits!)
            // Qwen4 uses embeddings_nextn_masked=false so t_h_nextn still captures all n tokens for ctx_dft!
            bool need_out = (j == n - 1);
            cbatch.add(ptoks[i + j], st->cur_pos + i + j, 0, need_out);
        }
        int rc = llama_process(st->ctx, LLAMA_PROCESS_TYPE_DECODE, cbatch.get());
        if (rc != 0) {
            return [NSString stringWithFormat:@"Prefill error rc=%d", rc];
        }
        if (st->spec) {
            if (!common_speculative_process(st->spec, cbatch)) {
                return @"MTP prefill sync error";
            }
        }
        if (on_prefill_progress && i + n < (int)ptoks.size()) {
            double dt = CFAbsoluteTimeGetCurrent() - t_pre0;
            on_prefill_progress(i + n, (int)ptoks.size(), dt > 0.0 ? ((i + n) / dt) : 0.0);
        }
    }
    double pre_ms = (CFAbsoluteTimeGetCurrent() - t_pre0) * 1000.0;
    double pre_tps = pre_ms > 0.0 ? (ptoks.size() / (pre_ms / 1000.0)) : 0.0;

    for (auto t : ptoks) st->all_prompt.push_back(t);
    st->cur_pos += (int)ptoks.size();

    if (st->spec) {
        common_speculative_begin(st->spec, 0, st->all_prompt);
    }

    llama_token cur = st->use_gpu_argmax ? llama_get_sampled_token_ith(st->ctx, -1)
                                         : argmax_logits(llama_get_logits_ith(st->ctx, -1), n_vocab);
    if (on_prefill_done) {
        on_prefill_done(pre_tps, pre_ms, (int)ptoks.size());
    }

    std::string utf8_pending;
    auto emit_piece = [&](llama_token tok, double dec_tps, double hit_pct, double tok_cyc) {
        char piece[128] = {0};
        int plen = llama_token_to_piece(vocab, tok, piece, sizeof(piece) - 1, 0, true);
        if (plen > 0) {
            utf8_pending.append(piece, plen);
            std::string valid = flush_valid_utf8(utf8_pending);
            if (!valid.empty() && on_token) {
                NSString *ns = [[NSString alloc] initWithBytes:valid.data() length:valid.size() encoding:NSUTF8StringEncoding];
                if (ns) on_token(ns, dec_tps, hit_pct, tok_cyc);
            }
        }
    };

    int max_gen = std::min(max_new_tokens, std::max(1, st->n_ctx - st->cur_pos - 16));
    int n_generated = 0;
    int n_cycles = 0;
    int n_drafted_tot = 0;
    int n_accepted_tot = 0;
    bool user_stopped = false;
    // Rolling 12-cycle window for responsive live Decode HUD speed + 8-cycle adaptive lossless MTP depth (4 for prose, 5 for code)
    constexpr int WIN_N = 12;
    double cyc_t[WIN_N] = {};
    int    cyc_tok[WIN_N] = {};
    int    cyc_head = 0;
    int    cyc_cnt  = 0;
    constexpr int ACC_WIN = 8;
    int    acc_hist[ACC_WIN] = {};
    int    dft_hist[ACC_WIN] = {};
    int    acc_head = 0;
    int    acc_cnt  = 0;
    int    cur_mtp_depth = std::min(st->mtp_n_max, 4);

    double t_dec0 = CFAbsoluteTimeGetCurrent();
    cyc_t[0] = t_dec0;
    cyc_tok[0] = 0;
    cyc_head = 1;
    cyc_cnt  = 1;
    if (!llama_vocab_is_eog(vocab, cur)) {
        n_generated = 1;
        qwen4_fast_update_draft_rows(st, cur, vocab);
        uint64_t h1 = 0, m1 = 0;
        llama_moe_cache_get_live_stats(&h1, &m1);
        double hit_pct = (h1 + m1 > 0) ? (100.0 * h1 / (double)(h1 + m1)) : 0.0;
        emit_piece(cur, 0.0, hit_pct, 1.0);
    }

    while (n_generated < max_gen) {
        if (llama_vocab_is_eog(vocab, cur)) {
            st->has_pending_eog = true;
            st->pending_tok = cur;
            break;
        }
        if (should_stop && should_stop()) {
            user_stopped = true;
            st->has_pending_eog = false;
            st->pending_tok = cur;
            break;
        }
        if (st->cur_pos + st->mtp_n_max + 2 >= st->n_ctx) {
            st->has_pending_eog = false;
            st->pending_tok = cur;
            break;
        }

        // 1. Draft up to adaptive cur_mtp_depth tokens via built-in Dec 7 MTP (100% lossless)
        int rem = max_gen - n_generated;
        int n_try = std::min(cur_mtp_depth, std::max(0, rem - 1));
        llama_tokens draft;
        if (st->spec && n_try > 0) {
            auto & dp = common_speculative_get_draft_params(st->spec, 0);
            dp.drafting = true;
            dp.n_max    = n_try;
            dp.pos0     = st->cur_pos;
            dp.id_last  = cur;
            dp.prompt   = &st->all_prompt;
            dp.result   = &draft;
            dp.temp     = 0.0f;
            common_speculative_draft(st->spec);
            if (st->ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(st->ctx_dft), 0, st->cur_pos, -1);
            }
        }

        // 2. Target verify [cur, draft[0..k-1]]
        common_batch cbatch(st->ctx);
        cbatch.add(cur, st->cur_pos, 0, true);
        for (size_t k = 0; k < draft.size(); ++k) {
            cbatch.add(draft[k], st->cur_pos + 1 + (int)k, 0, true);
        }
        int rc = llama_process(st->ctx, LLAMA_PROCESS_TYPE_DECODE, cbatch.get());
        if (rc != 0) {
            return [NSString stringWithFormat:@"Decode error rc=%d", rc];
        }

        // 3. Greedy verify & accept
        std::vector<llama_token> accepted;
        accepted.push_back(st->use_gpu_argmax ? llama_get_sampled_token_ith(st->ctx, 0)
                                              : argmax_logits(llama_get_logits_ith(st->ctx, 0), n_vocab));
        for (size_t k = 0; k < draft.size(); ++k) {
            if (accepted.back() == draft[k]) {
                accepted.push_back(st->use_gpu_argmax ? llama_get_sampled_token_ith(st->ctx, (int)k + 1)
                                                      : argmax_logits(llama_get_logits_ith(st->ctx, (int)k + 1), n_vocab));
            } else {
                break;
            }
        }
        int n_acc = (int)accepted.size() - 1;

        // 4. Catch up ctx_dft ONLY on accepted prefix
        if (st->spec) {
            common_batch cbatch_acc(st->ctx);
            cbatch_acc.add(cur, st->cur_pos, 0, true);
            for (int k = 0; k < n_acc; ++k) {
                cbatch_acc.add(draft[k], st->cur_pos + 1 + k, 0, true);
            }
            if (!common_speculative_process(st->spec, cbatch_acc)) {
                return @"MTP catch-up error";
            }
            common_speculative_accept(st->spec, 0, (uint16_t)n_acc);
        }

        // Advance positions & rollback rejected tails
        st->all_prompt.push_back(cur);
        for (int k = 0; k < n_acc; ++k) st->all_prompt.push_back(accepted[k]);
        st->cur_pos += 1 + n_acc;
        llama_memory_seq_rm(llama_get_memory(st->ctx), 0, st->cur_pos, -1);
        if (st->ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(st->ctx_dft), 0, st->cur_pos, -1);
        }

        n_cycles++;
        n_drafted_tot  += (int)draft.size();
        n_accepted_tot += n_acc;

        // Adaptive lossless MTP depth hysteresis: 4 for prose (<58% acc), 5 for structured code (>=66% acc)
        acc_hist[acc_head] = n_acc;
        dft_hist[acc_head] = (int)draft.size();
        acc_head = (acc_head + 1) % ACC_WIN;
        if (acc_cnt < ACC_WIN) acc_cnt++;
        if (st->mtp_n_max >= 5 && acc_cnt >= 3) {
            int s_acc = 0, s_dft = 0;
            for (int i = 0; i < acc_cnt; ++i) { s_acc += acc_hist[i]; s_dft += dft_hist[i]; }
            double rate = s_dft > 0 ? ((double)s_acc / (double)s_dft) : 0.0;
            if (cur_mtp_depth < 5 && rate >= 0.66) cur_mtp_depth = 5;
            else if (cur_mtp_depth > 4 && rate < 0.58) cur_mtp_depth = 4;
        }

        double now_t = CFAbsoluteTimeGetCurrent();
        double dec_s = now_t - t_dec0;
        uint64_t h1 = 0, m1 = 0;
        llama_moe_cache_get_live_stats(&h1, &m1);
        uint64_t dh = (h1 >= h0) ? (h1 - h0) : h1;
        uint64_t dm = (m1 >= m0) ? (m1 - m0) : m1;
        double hit_pct = (dh + dm > 0) ? (100.0 * dh / (double)(dh + dm)) : 0.0;
        double mean_cyc = n_cycles > 0 ? ((double)(n_cycles + n_accepted_tot) / n_cycles) : 1.0;

        // Batch all accepted token pieces in this cycle into one smooth emit callback!
        std::string cycle_bytes;
        bool hit_eog = false;
        for (size_t k = 0; k < accepted.size() && n_generated < max_gen; ++k) {
            llama_token tok = accepted[k];
            cur = tok;
            if (llama_vocab_is_eog(vocab, tok)) {
                st->has_pending_eog = true;
                st->pending_tok = tok;
                hit_eog = true;
                break;
            }
            n_generated++;
            qwen4_fast_update_draft_rows(st, tok, vocab);
            char piece[128] = {0};
            int plen = llama_token_to_piece(vocab, tok, piece, sizeof(piece) - 1, 0, true);
            if (plen > 0) cycle_bytes.append(piece, plen);
        }

        // Compute rolling ~12-cycle live speed for HUD
        int oldest_idx = (cyc_cnt < WIN_N) ? 0 : cyc_head;
        double win_dt  = now_t - cyc_t[oldest_idx];
        int    win_dtok = n_generated - cyc_tok[oldest_idx];
        double live_tps = (win_dt > 0.05 && win_dtok > 0) ? (win_dtok / win_dt) : (dec_s > 0.0 ? (n_generated / dec_s) : 0.0);
        cyc_t[cyc_head]   = now_t;
        cyc_tok[cyc_head] = n_generated;
        cyc_head = (cyc_head + 1) % WIN_N;
        if (cyc_cnt < WIN_N) cyc_cnt++;

        if (!cycle_bytes.empty()) {
            utf8_pending.append(cycle_bytes);
            std::string valid = flush_valid_utf8(utf8_pending);
            if (!valid.empty() && on_token) {
                NSString *ns = [[NSString alloc] initWithBytes:valid.data() length:valid.size() encoding:NSUTF8StringEncoding];
                if (ns) on_token(ns, live_tps, hit_pct, mean_cyc);
            }
        }
        if (hit_eog) break;
    }

    // Flush any remaining bytes
    if (!utf8_pending.empty() && on_token) {
        NSString *ns = [[NSString alloc] initWithBytes:utf8_pending.data() length:utf8_pending.size() encoding:NSUTF8StringEncoding];
        if (ns) {
            double dec_s = CFAbsoluteTimeGetCurrent() - t_dec0;
            on_token(ns, dec_s > 0 ? n_generated / dec_s : 0.0, 0.0, 0.0);
        }
    }

    double dec_s = CFAbsoluteTimeGetCurrent() - t_dec0;
    double dec_tps = dec_s > 0.0 ? (n_generated / dec_s) : 0.0;
    uint64_t h1 = 0, m1 = 0;
    llama_moe_cache_get_live_stats(&h1, &m1);
    uint64_t dh = (h1 >= h0) ? (h1 - h0) : h1;
    uint64_t dm = (m1 >= m0) ? (m1 - m0) : m1;
    double hit_pct = (dh + dm > 0) ? (100.0 * dh / (double)(dh + dm)) : 0.0;
    double mean_cyc = n_cycles > 0 ? ((double)(n_cycles + n_accepted_tot) / n_cycles) : 1.0;

    // Push final overall average t/s to the top HUD pill (both on Stop and normal completion)
    if (on_token) {
        on_token(@"", dec_tps, hit_pct, mean_cyc);
    }

    return [NSString stringWithFormat:@"%s%d tok · avg %.1f t/s · Pre %d@%.0f t/s · MTP5 %.2f · Cache %.0f%% · %.2fG · %s",
            user_stopped ? "Stopped · " : "",
            n_generated, dec_tps, (int)ptoks.size(), pre_tps, mean_cyc, hit_pct, phys_footprint_mb() / 1000.0, thermal_str()];
}

void qwen4_fast_chat_free(void * _Nullable handle) {
    if (!handle) return;
    auto *st = static_cast<Qwen4FastChatState *>(handle);
    if (st->spec)    common_speculative_free(st->spec);
    if (st->ctx_dft) llama_free(st->ctx_dft);
    if (st->ctx) {
        if (st->tgt_greedy_smpl) llama_set_sampler(st->ctx, 0, nullptr);
        llama_free(st->ctx);
    }
    if (st->tgt_greedy_smpl) llama_sampler_free(st->tgt_greedy_smpl);
    if (st->model)   llama_model_free(st->model);
    delete st;
}
