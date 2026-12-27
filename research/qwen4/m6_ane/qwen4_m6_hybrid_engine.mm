#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreFoundation/CoreFoundation.h>
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "qwen4_m6_hybrid_engine.h"
#include "q4_quants.h"
#include "q4_bpe_tokenizer.h"
#include "q4_moe_kernels_src.h"
#include "q4_dense_kernels_src.h"
#include "q4_i8_prefill_src.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <mach/mach.h>
#include <list>
#include <string>
#include <sys/mman.h>
#include <sys/mount.h>
#include <mutex>
#include <vector>
#import <Metal/Metal.h>

// Q4H_PROFILE_SITES=1 records the GPU interval of every command buffer so
// prefill can report how long the GPU was actually busy (the union), not
// just the per-stage sums.
static std::mutex &g_q4h_cb_mu = *new std::mutex();
static std::vector<std::pair<double, double>> &g_q4h_cb_iv = *new std::vector<std::pair<double, double>>();
static const bool g_q4h_cb_prof = getenv("Q4H_PROFILE_SITES") != nullptr;
static inline id<MTLCommandBuffer> q4h_new_cb(id<MTLCommandQueue> queue) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (g_q4h_cb_prof) {
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.GPUEndTime > done.GPUStartTime) {
                std::lock_guard<std::mutex> hold(g_q4h_cb_mu);
                g_q4h_cb_iv.emplace_back(done.GPUStartTime, done.GPUEndTime);
            }
        }];
    }
    return cb;
}
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

// CRITICAL for Apple A20 Pro (h19p) / M6 (h18g) dual-ANE vs A19 Pro (h18p) / M5 (h17) single-ANE:
// Must run BEFORE main() and BEFORE CoreAI/MPSGraph initializes any global state.
// Mode 2 compiles & loads ONLY the bonded dual-ANE variant (~1.0x wired memory, full dual-ANE speed);
// Mode 1 compiles & loads ONLY the non-bonded single-ANE variant (~1.0x wired memory, required on A19 Pro h18p);
// Mode 0 loads BOTH bonded + non-bonded (~2.0x wired memory — never use!).
__attribute__((constructor))
static void q4h_force_ane_bonded_mode2(void) {
    if (!getenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE")) {
        const char *mode = "2";
#if TARGET_OS_IPHONE
        char machine[64] = {0};
        size_t sz = sizeof(machine) - 1;
        if (sysctlbyname("hw.machine", machine, &sz, nullptr, 0) == 0) {
            // H13/H14 ANE (M1 iPad13,*, M2 iPad14,*, Vision Pro M2 RealityDevice14,*) -> Mode 0!
            // Single-ANE iOS/iPadOS devices -> Mode 1:
            //   iPhone16,* = iPhone 15 Pro / 15 Pro Max (A17 Pro, h16p)
            //   iPhone17,* = iPhone 16 / 16 Pro (A18 / A18 Pro, h17p)
            //   iPhone18,* = iPhone 17 / 17 Pro / 17 Pro Max (A19 / A19 Pro, h18p)
            //   iPad15,*/iPad16,*/iPad17,* = M3/M4/M5 iPad (h15/h16/h17 single-ANE)
            // Dual-ANE devices (iPhone19,*+ A20/A20 Pro h19p, future M6+ iPad) -> Mode 2.
            if (strncmp(machine, "iPad13,", 7) == 0 ||
                strncmp(machine, "iPad14,", 7) == 0 ||
                strncmp(machine, "RealityDevice14,", 16) == 0) {
                mode = "0";
            } else if (strncmp(machine, "iPhone16,", 9) == 0 ||
                strncmp(machine, "iPhone17,", 9) == 0 ||
                strncmp(machine, "iPhone18,", 9) == 0 ||
                strncmp(machine, "iPad15,", 7) == 0 ||
                strncmp(machine, "iPad16,", 7) == 0 ||
                strncmp(machine, "iPad17,", 7) == 0) {
                mode = "1";
            }
        }
#else
        // macOS Apple Silicon: M1/M2 (H13/H14) -> Mode 0 (pre-bonded ANE);
        // M3/M4/M5 single-ANE -> Mode 1; M3 Ultra / M6 (H18g) & H19+ -> Mode 2.
        char brand[128] = {0};
        size_t sz = sizeof(brand) - 1;
        if (sysctlbyname("machdep.cpu.brand_string", brand, &sz, nullptr, 0) == 0) {
            if (strstr(brand, "Apple M1") != nullptr || strstr(brand, "Apple M2") != nullptr) {
                mode = "0";
            } else if ((strstr(brand, "Apple M3") != nullptr && strstr(brand, "Ultra") == nullptr) ||
                strstr(brand, "Apple M4") != nullptr || strstr(brand, "Apple M5") != nullptr ||
                strstr(brand, "Apple A17") != nullptr || strstr(brand, "Apple A18") != nullptr ||
                strstr(brand, "Apple A19") != nullptr) {
                mode = "1";
            }
        }
#endif
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", mode, 1);
    }
}

static constexpr int Q4_D       = 2048;
static constexpr int Q4_HC      = 4;
static constexpr int Q4_HC_DIM  = 8192;
static constexpr int Q4_HC_LR   = 256;
static constexpr int Q4_N_EXP   = 256;
static constexpr int Q4_TOP_K   = 8;
static constexpr int Q4_FF      = 512;
static constexpr int Q4_N_LAYER = 41;
static constexpr int Q4_MAX_T   = 128;
static constexpr int Q4_VERIFY_ROWS = 12; // Two six-row recurrent blocks.
static constexpr float Q4_EPS   = 1e-6f;

// The ordinary per-layer targets stay in effect unless the CLI explicitly
// requests a wider verifier. Do not raise the floor beyond the byte budget.
static int q4h_slot_floor(int rows, size_t budget, size_t one_per_layer) {
    if (rows < 9 || rows > Q4_VERIFY_ROWS || !one_per_layer) return 32;
    const int slots = rows * Q4_TOP_K;
    return budget / one_per_layer >= size_t(slots) ? slots : 32;
}

// Per-layer exact-size slab layout (zero wasted padding! avg 961 KiB/expert vs 1344 KiB fixed -> +40% more cached experts!)
// Plus dedicated blk.40 MTP Q4_K pool (112 slots = 189 MiB, exact ClassLRU)
static constexpr size_t MTP_SLOT_OFF_GATE = 0;
static constexpr size_t MTP_SLOT_OFF_UP   = 589824;
static constexpr size_t MTP_SLOT_OFF_DOWN = 1179648;
static constexpr size_t MTP_SLOT_BYTES    = 1769472;
#if TARGET_OS_IPHONE
static constexpr int    MTP_SLRU_SLOTS    = 128; // iPhone: 216 MiB ClassLRU (~92% MTP hit + lazy QSA KV + FP16 GDN leaves >1000 MB UBC headroom!)
#else
static constexpr int    MTP_SLRU_SLOTS    = 256; // macOS: full blk.40 MTP MoE resident in UMA RAM (453 MiB)
#endif

struct gguf_tensor_info {
    std::vector<int64_t> dims;
    uint32_t             type = Q4_TYPE_F32;
    uint64_t             file_off = 0;
};

struct small_tensor_info {
    size_t offset = 0;
    size_t scale_offset = 0;
    size_t nbytes = 0;
    int    dtype = 0; // 0=f32, 1=f16, 2=q8
};

struct layer_exp_info {
    uint32_t  gate_type = Q4_TYPE_IQ2_S;
    uint32_t  up_type   = Q4_TYPE_IQ2_S;
    uint32_t  down_type = Q4_TYPE_IQ2_S;
    uint64_t  gate_off = 0, up_off = 0, down_off = 0;
    size_t    gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
    // Exact per-layer slab offsets inside contiguous slru_mem (256-byte aligned sub-tensors, zero wasted padding!)
    size_t    slot_off_gate = 0, slot_off_up = 0, slot_off_down = 0, slot_bytes = 0;
    size_t    slab_byte_off = 0;
};

// The three highest diversity weights in kLayerSlotWeight also lead the
// distinct-expert counts on the six training prompts at twelve rows.
static constexpr bool q4h_diverse_layer(int i) { return i == 0 || i == 14 || i == 39; }

// Redistribute existing slots before assigning slab offsets. Keep the
// original allocation intact if the new one cannot pin a complete batch.
static bool q4h_diverse_layout(const layer_exp_info *layers, int *slots, int target,
                                size_t budget, int floor) {
    if (floor != Q4_VERIFY_ROWS * Q4_TOP_K ||
        (target != 144 && target != 160 && target != 192)) return false;
    int next[40];
    size_t used = 0;
    for (int i = 0; i < 40; ++i) {
        if (slots[i] < floor || slots[i] > Q4_N_EXP || !layers[i].slot_bytes) return false;
        if (q4h_diverse_layer(i) && slots[i] > target) return false;
        next[i] = q4h_diverse_layer(i) ? target : slots[i];
        used += layers[i].slot_bytes * next[i];
    }
    // Take one at a time from the layers that have donated the fewest.
    while (used > budget) {
        int take = -1;
        for (int i = 0; i < 40; ++i)
            if (!q4h_diverse_layer(i) && next[i] > floor &&
                (take < 0 || slots[i] - next[i] < slots[take] - next[take])) take = i;
        if (take < 0) return false;
        --next[take];
        used -= layers[take].slot_bytes;
    }
    // Variable expert sizes can leave room to return smaller slots.
    for (;;) {
        int give = -1;
        for (int i = 0; i < 40; ++i)
            if (next[i] < slots[i] && layers[i].slot_bytes <= budget - used &&
                (give < 0 || slots[i] - next[i] > slots[give] - next[give])) give = i;
        if (give < 0) break;
        ++next[give];
        used += layers[give].slot_bytes;
    }
    std::copy_n(next, 40, slots);
    return true;
}

// Exact per-layer ClassLRU (CRF with half-life=256 tokens, true batch-count weighting, 8 frequency classes, O(1) flat arrays)
struct layer_class_lru {
    static constexpr int   N_CLASS = 8;
    static constexpr float CRF_HALF_LIFE = 128.0f; // Exact llama-moe-cache.cpp half-life (128 tokens)

    int      n_slots = 0;
    int      active_slots = 0;
    int      n_filled = 0;
    int64_t  clock = 0;
    int      slot_of[Q4_N_EXP];
    float    crf[Q4_N_EXP];
    int64_t  last_use[Q4_N_EXP];
    std::vector<int>     key_of;   // [n_slots] expert id in slot
    std::vector<int>     prev;     // [n_slots]
    std::vector<int>     next;     // [n_slots]
    std::vector<int8_t>  list_of;  // [n_slots]
    int      head[N_CLASS];
    int      tail[N_CLASS];
    uint32_t pin_gen = 0;
    uint32_t pinned[Q4_N_EXP];     // protects experts in the current T-token batch from self-eviction!

    void init(int slots) {
        n_slots = slots;
        active_slots = slots;
        n_filled = 0;
        clock = 0;
        pin_gen = 0;
        for (int e = 0; e < Q4_N_EXP; e++) {
            slot_of[e] = -1;
            crf[e] = 0.0f;
            last_use[e] = -1;
            pinned[e] = 0;
        }
        key_of.assign(slots, -1);
        prev.assign(slots, -1);
        next.assign(slots, -1);
        list_of.assign(slots, -1);
        for (int c = 0; c < N_CLASS; c++) { head[c] = -1; tail[c] = -1; }
    }

    inline void unlink(int s) {
        int c = list_of[s];
        if (c < 0) return;
        int p = prev[s], n = next[s];
        if (p >= 0) next[p] = n; else head[c] = n;
        if (n >= 0) prev[n] = p; else tail[c] = p;
        prev[s] = next[s] = -1;
        list_of[s] = -1;
    }

    inline void push_tail(int c, int s) {
        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) next[tail[c]] = s; else head[c] = s;
        tail[c] = s;
        list_of[s] = (int8_t)c;
    }

    inline int crf_to_class(float val) const {
        if (val <= 1.0f) return 0;
        int c = (int)floorf(log2f(val));
        if (c < 0) c = 0;
        if (c >= N_CLASS) c = N_CLASS - 1;
        return c;
    }

    inline void touch_crf(int e, float w) {
        if (last_use[e] >= 0) {
            float dt = (float)(clock - last_use[e]);
            if (dt > 0.0f) crf[e] *= exp2f(-dt / CRF_HALF_LIFE);
        }
        crf[e] += w;
        last_use[e] = clock;
    }

    void begin_batch(int T, const int32_t *r_ids) {
        pin_gen++;
        for (int i = 0; i < T * Q4_TOP_K; i++) pinned[r_ids[i]] = pin_gen;
    }

    // Exact llama-moe-cache.cpp clock advance AFTER plan: prefill advances by 1, decode by T!
    void end_batch(int T, bool wide_verify = false) {
        clock += (T > 8 && !wide_verify) ? 1 : T;
    }

    int acquire(int e, float inc, bool &was_hit) {
        touch_crf(e, inc);
        int cls = crf_to_class(crf[e]);

        int s = slot_of[e];
        if (s >= 0) {
            was_hit = true;
            unlink(s);
            push_tail(cls, s);
            return s;
        }
        was_hit = false;
        const int lim = (active_slots > 0 && active_slots <= n_slots) ? active_slots : n_slots;
        if (n_filled < lim) {
            s = n_filled++;
        } else {
            // Exact ClassLRU victim selection: pick unpinned head with max (age / 2^class)
            int best_s = -1;
            double best_score = -1.0;
            for (int c = 0; c < N_CLASS; c++) {
                int cand = head[c];
                while (cand >= 0 && pinned[key_of[cand]] == pin_gen) cand = next[cand];
                if (cand < 0) continue;
                int ke = key_of[cand];
                double age = (double)std::max<int64_t>(0, clock - last_use[ke]);
                double score = ldexp(age, -c);
                if (score > best_score) {
                    best_score = score;
                    best_s = cand;
                }
            }
            if (best_s < 0) {
                for (int c = 0; c < N_CLASS; c++) {
                    if (head[c] >= 0) { best_s = head[c]; break; }
                }
            }
            s = best_s;
            int old_e = key_of[s];
            unlink(s);
            slot_of[old_e] = -1;
        }
        key_of[s] = e;
        slot_of[e] = s;
        push_tail(cls, s);
        return s;
    }
};

// Owned by the synchronous verification loop, from trunk begin to finish.
// Include asynchronous expert submissions, but never count GPU timestamps
// as CPU waits. Layer 40 denotes the output head.
struct Q4HVerifyTiming {
    bool active = false;
    int layer = 0, submissions = 0, waits = 0, fallbacks = 0;
    int chained_experts = 0, split_experts = 0;
    int max_submit_layer = -1, max_wait_layer = -1;
    double submit = 0, wait = 0, fallback = 0, max_submit = 0, max_wait = 0;
    int gpu_samples = 0, max_gpu_layer = -1;
    double gpu_ms = 0, max_gpu = 0;
    int timed_waits = 0;
    double before_gpu = 0, inside_gpu = 0, after_gpu = 0;
    double prior_gpu_ms = 0, kernel_ms = 0, overlap_ms = 0;
    int prior_valid = 0, prior_total = 0, kernel_valid = 0;
    double before_first_ms = 0, between_ms = 0, max_gap_ms = 0;
    int max_gap_layer = 0;

    // Measure the union of the two preceding GPU intervals and its
    // intersection with this buffer's kernel interval. All inputs are
    // uptime seconds. No interval may extend past the blocking prefix.
    struct Interval {
        double left = 0, right = 0;
        bool valid() const { return left > 0 && left < right && std::isfinite(right); }
        Interval clipped(Interval range) const {
            if (!valid() || !range.valid()) return {};
            return {std::max(left, range.left), std::min(right, range.right)};
        }
        double ms() const { return valid() ? (right - left) * 1000 : 0; }
    };
    void prefix(Interval range, Interval first, Interval second, Interval kernel) {
        auto prior = [&](Interval part) {
            const auto a = first.clipped(part), b = second.clipped(part);
            return a.ms() + b.ms() - a.clipped(b).ms();
        };
        const auto k = kernel.clipped(range);
        prior_gpu_ms += prior(range);
        kernel_ms += k.ms();
        overlap_ms += prior(k);
        // Split only the unaccounted time. The earliest start can precede
        // the timeout. With no valid prior timestamp leave it unassigned.
        const double gap = std::max(0., range.ms() - prior(range) - k.ms() + prior(k));
        if (gap > max_gap_ms) { max_gap_ms = gap; max_gap_layer = layer; }
        if (first.valid() && second.valid() && second.left < first.left) std::swap(first, second);
        if (!first.valid()) first = second;
        if (first.valid()) {
            const Interval before{range.left, std::min(first.left, range.right)};
            before_first_ms += before.ms() - k.clipped(before).ms();
            if (second.valid() && first.right < second.left) {
                const auto between = Interval{first.right, second.left}.clipped(range);
                between_ms += between.ms() - k.clipped(between).ms();
            }
        }
    }

    // Intersect the blocking wait with this command buffer's host-time
    // interval. Earlier buffers may still be executing during before_gpu.
    void split_wait(double start, double resume, double begin, double end) {
        if (!(start <= resume && begin > 0 && begin < end && end <= resume + 0.0001)) return;
        const double a = std::clamp(begin, start, resume);
        const double b = std::clamp(end, a, resume);
        before_gpu += (a - start) * 1000;
        inside_gpu += (b - a) * 1000;
        after_gpu += (resume - b) * 1000;
        ++timed_waits;
    }
};

struct q4h_engine {
    // Metal
    id<MTLDevice>               dev = nil;
    id<MTLCommandQueue>         queue = nil;
    id<MTLCommandQueue>         moe_queue = nil;
    id<MTLSharedEvent>          moe_ev = nil;
    uint64_t                    moe_ev_val = 0;
    id<MTLSharedEvent>          spin_ev = nil;
    uint64_t                    spin_val = 0;
    std::atomic<uint64_t>       delayed_polls{0};
    Q4HVerifyTiming             verify_timing;
    id<MTLComputePipelineState> pso_hc_mix_q8 = nil;
    id<MTLComputePipelineState> pso_hc_mix_f16 = nil;
    id<MTLComputePipelineState> pso_hc_combine = nil;
    id<MTLComputePipelineState> pso_router = nil;
    id<MTLBuffer>               buf_small = nil;
    id<MTLBuffer>               buf_res_hc = nil;   // [Q4_MAX_T, 4, 2048] f32
    id<MTLBuffer>               buf_cur_f32 = nil;  // [Q4_MAX_T, 2048] f32
    id<MTLBuffer>               buf_cur_f16 = nil;  // [Q4_MAX_T, 2048] f16 (pre-converted for moe_gu_grp_f16)
    id<MTLBuffer>               buf_inject = nil;   // [Q4_MAX_T, 4] f32
    id<MTLBuffer>               buf_r_ids = nil;    // [Q4_MAX_T, 8] i32
    id<MTLBuffer>               buf_r_wts = nil;    // [Q4_MAX_T, 8] f32
    id<MTLBuffer>               buf_hc_scratch = nil; // [Q4_MAX_T, 8192] f32 (xn) + [Q4_MAX_T, 260] f32 (lo)
    id<MTLBuffer>               buf_mtp_eh_in = nil;  // [4, 4096] f32
    id<MTLBuffer>               buf_ple_emb = nil;    // [Q4_MAX_T, 2048] f32
    id<MTLBuffer>               buf_ple_val = nil;    // [Q4_MAX_T, 2048] f32
    id<MTLBuffer>               buf_ple_key = nil;    // [Q4_MAX_T, 8192] f32
    id<MTLBuffer>               buf_router_logits = nil; // [Q4_MAX_T, 256] f32
    std::unordered_map<const void *, id<MTLBuffer>> surf_buf_cache;
    std::mutex                                      surf_buf_mu;

    // Small weights mmap + pre-cached per-layer tensor offsets (zero snprintf / unordered_map lookups in hot decode loop!)
    struct layer_small_cache {
        small_tensor_info attn_n{}, attn_d{}, attn_u{};
        small_tensor_info ffn_n{},  ffn_d{},  ffn_u{}, router{};
    };
    int    small_fd = -1;
    void  *small_mmap = nullptr;
    size_t small_size = 0;
    size_t small_mmap_len = 0;
    std::unordered_map<std::string, small_tensor_info> small_map;
    layer_small_cache layer_sm[Q4_N_LAYER];
    small_tensor_info head_n{}, head_d{}, head_u{};
    small_tensor_info mtp_head_n{}, mtp_head_d{}, mtp_head_u{};

    // Persistent GCD queue + semaphore for single-CB fused decode MoE + Combine + NextHC (zero Task.detached / 2nd CB!)
    dispatch_queue_t     decode_moe_q    = nil;
    dispatch_semaphore_t sem_moe_io_done = nil;
    struct fused_moe_prep {
        bool already_ran          = false;
        bool moe_already_computed = false;
        bool shexp_done_in_hit_cb = false;
        bool use_grouped          = false;
        bool use_grp8       = false;
        bool split_overlap  = false;
        bool is_mtp         = false;
        uint64_t hit_ev_val = 0;
        int  n_pool_slots   = 0;
        int  n_pairs        = 0;
        size_t slot_bytes   = 0;
        size_t slot_off_gate = 0, slot_off_up = 0, slot_off_down = 0;
        int  exp_hit_slot[Q4_N_EXP];
        int  exp_miss_slot[Q4_N_EXP];
    } fused_prep;

    // GGUF, PLE & optional Dec 7 refreshed MTP GGUF file descriptors
    int gguf_fd = -1;
    int ple_fd  = -1;
    int mtp_fd  = -1;
    std::string gguf_path;
    std::string mtp_path;
    std::unordered_map<std::string, gguf_tensor_info> gguf_tensors;
    std::unordered_map<std::string, gguf_tensor_info> mtp_tensors;
    void *m4_state = nullptr;
    bool  use_gpu_shexp = false;
    gguf_tensor_info tok_embd_info;
    gguf_tensor_info ple_embd_info;
    layer_exp_info   layers[Q4_N_LAYER];

    // PLE metadata
    uint32_t              ple_ngram_size = 3;
    uint32_t              ple_heads_per_ngram = 8;
    uint32_t              ple_n_heads = 16;
    uint32_t              ple_head_dim = 128;
    int32_t               ple_eos_token_id = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;
    std::vector<int32_t>  token_history;
    struct VisionSpan {
        int token_start = 0;
        int token_count = 0;
        int grid_h = 0;
        int grid_w = 0;
        int mrope_base = -1;
        bool delta_applied = false;
        std::vector<float> emb_f32; // [token_count * Q4_D]
    };
    std::vector<VisionSpan> vision_spans;
    int32_t                 mrope_delta = 0;
    id<MTLBuffer>           buf_mrope_pos = nil; // uint4[mrope_pos_cap]: (t, h, w, 0)
    int                     mrope_pos_cap = 0;
    std::vector<float>    ple_emb_cur;      // [Q4_MAX_T * 2048]
    std::vector<float>    ple_conv_hist;    // [9 * 8192] (dil=3, kern=4 -> hist=9)
    size_t                snap_tok_hist_len = 0;
    std::vector<float>    snap_ple_padded;  // nine history rows plus the verification batch

    // M6 fast zero-syscall mmap for PLE (11.4 GB lazy MADV_RANDOM) + resident BF16 token_embd (970 MiB, 1 seq read!)
    void                 *ple_mmap = nullptr;
    size_t                ple_file_size = 0;
    std::vector<uint16_t> tok_embd_ram;     // [vocab * 2048] BF16 resident in M6 UMA RAM!
    const uint16_t       *tok_embd_mmap = nullptr; // Zero-syscall mmap pointer (set by q4h_m4_init!)
    size_t                ple_row_bytes = 72;

    // Dec 7 MTP3 hidden states (post-blk.39 trunk h & post-blk.40 mtp h)
    std::vector<float>    saved_trunk_h;    // [Q4_MAX_T * 8192]
    std::vector<float>    pending_h;        // [8192]
    std::vector<float>    saved_mtp_h;      // [8192]

    // Standalone Qwen4 GPT-2 BPE Tokenizer (100% bit-exact)
    q4_bpe_tokenizer      tok;

    // Pure Metal 4 Routed MoE + per-layer exact-slab ClassLRU expert cache
    bool                        has_nax               = false;
    id<MTLComputePipelineState> pso_moe_gu[32]        = {};
    id<MTLComputePipelineState> pso_moe_gu_grp[32]    = {};
    id<MTLComputePipelineState> pso_moe_gu_grp_f16[32] = {};
    id<MTLComputePipelineState> pso_moe_gu_grp_nr4[32] = {};
    id<MTLComputePipelineState> pso_moe_gu_grp8[32]   = {};
    id<MTLComputePipelineState> pso_moe_gu_grp8reg[32] = {};
    id<MTLComputePipelineState> pso_moe_gu_mm[32]     = {};
    id<MTLComputePipelineState> pso_moe_pack = nil;
    id<MTLComputePipelineState> pso_moe_gu_packed[32] = {};
    id<MTLComputePipelineState> pso_moe_down_packed[32] = {};
    id<MTLComputePipelineState> pso_moe_gu_nax[32]    = {};
    id<MTLComputePipelineState> pso_moe_down[32]      = {};
    id<MTLComputePipelineState> pso_moe_down_grp[32]  = {};
    id<MTLComputePipelineState> pso_moe_down_grp_w64[32] = {};
    id<MTLComputePipelineState> pso_moe_down_grp_w64_fp[32] = {};
    id<MTLComputePipelineState> pso_moe_down_grp8[32] = {};
    id<MTLComputePipelineState> pso_moe_down_grp8_w64[32] = {};
    id<MTLComputePipelineState> pso_moe_down_mm[32]   = {};
    id<MTLComputePipelineState> pso_moe_down_nax[32]  = {};
    id<MTLComputePipelineState> pso_moe_reduce8       = nil;
    id<MTLComputePipelineState> pso_moe_reduce8_f16   = nil;
    id<MTLComputePipelineState> pso_moe_group_gpu     = nil;
    id<MTLComputePipelineState> pso_moe_group_gpu4    = nil;
    id<MTLComputePipelineState> pso_moe_group_gpu4_f16 = nil;
    id<MTLComputePipelineState> pso_moe_router_topk_group_gpu4_f16 = nil;
    // v0.2.6 decode opt MoE PSOs (Q4H_DEC_MOE_REG=0 uses untouched v0.2.5 PSOs above)
    id<MTLComputePipelineState> pso_moe_gu_t1_lowreg[32]           = {};
    id<MTLComputePipelineState> pso_moe_gu_grp_lowreg[32]          = {};
    id<MTLComputePipelineState> pso_moe_gu_grp_f16_lowreg[32]      = {};
    id<MTLComputePipelineState> pso_moe_gu_grp_nr4_lowreg[32]      = {};
    id<MTLComputePipelineState> pso_moe_down_grp_lowreg[32]        = {};
    id<MTLComputePipelineState> pso_moe_down_grp_w64_lowreg[32]    = {};
    id<MTLComputePipelineState> pso_moe_down_grp_w64_fp_lowreg[32] = {};
    id<MTLComputePipelineState> pso_moe_router_topk_group_gpu4_bm_nof16 = nil;
    id<MTLComputePipelineState> pso_moe_router_topk_group_gpu4_bm_f16   = nil;
    int                   scratch_cap_T               = Q4_MAX_T;
    void                 *slru_mem = nullptr;
    size_t                slru_bytes = 0;
    int                   slru_slots_per_layer = 0;
    int                   diverse_slots = 0;
    id<MTLBuffer>         buf_slru = nil;
    layer_class_lru       layer_lru[Q4_N_LAYER];

    // Dedicated blk.40 MTP Q4_K slab (zero-copy Metal buffer)
    void                 *mtp_slru_mem = nullptr;
    size_t                mtp_slru_bytes = 0;
    id<MTLBuffer>         buf_mtp_slru = nil;

    // Standalone Metal 4 MoE scratch & output buffers (single-queue async GPU||ANE overlap!)
    id<MTLBuffer>         buf_moe_act       = nil; // [Q4_MAX_T, 8, 512] f32
    id<MTLBuffer>         buf_moe_down_tmp  = nil; // [Q4_MAX_T, 8, 2048] f32
    id<MTLBuffer>         buf_moe_out       = nil; // [Q4_MAX_T, 2048] f32
    id<MTLBuffer>         buf_moe_slot_ids  = nil; // [Q4_MAX_T, 8] i32 (used when !all_experts_resident)
    id<MTLBuffer>         buf_moe_grp_slots = nil; // [256] i32
    id<MTLBuffer>         buf_moe_grp_offs  = nil; // [257] u32
    id<MTLBuffer>         buf_moe_grp_tk    = nil; // [Q4_MAX_T * 8] u32 (token << 3 | k)
    id<MTLCommandBuffer>  pending_moe_cb    = nil;
    bool                  all_experts_resident = false;
    bool                  mmap_direct_experts  = false;
    double                experts_total_mib    = 0.0;
    double                dense_total_mib      = 0.0;
    int                   kv_fmt               = Q4H_KV_FP16;

    // 96K Metal QSA Sparse Block-4 Attention state (10 trunk QSA + 1 MTP blk.40)
    int                   qsa_max_ctx = 0;
    int                   qsa_max_blocks = 0;
    bool                  qsa_has_nax = false;
    id<MTLComputePipelineState> pso_qsa_pack = nil;
    id<MTLComputePipelineState> pso_qsa_pack_dec = nil;
    id<MTLComputePipelineState> pso_qsa_pack_kv = nil;
    id<MTLComputePipelineState> pso_qsa_dense = nil;
    id<MTLComputePipelineState> pso_qsa_prefill = nil;
    id<MTLComputePipelineState> pso_qsa_splitk_part = nil;
    id<MTLComputePipelineState> pso_qsa_splitk_red = nil;
    id<MTLComputePipelineState> pso_qsa_score = nil;
    id<MTLComputePipelineState> pso_qsa_sparse = nil;
    uint64_t              qsa_pf_calls   = 0;
    double                qsa_pf_wall_ms = 0.0;
    double                qsa_pf_gpu_ms  = 0.0;
    id<MTLCommandBuffer>  pending_qsa_cb = nil;
    id<MTLBuffer>         pending_qsa_out_fb = nil;
    void                 *pending_qsa_out_dst = nullptr;
    size_t                pending_qsa_out_bytes = 0;
    double                pending_qsa_t0 = 0.0;
    id<MTLBuffer>         qsa_buf_splitk_o = nil; // [8, 16, 8, 256] f32 (1 MiB)
    id<MTLBuffer>         qsa_buf_splitk_ml = nil;// [8, 16, 8, 2] f32 (8 KiB)
    id<MTLBuffer>         qsa_k_cache[11] = {};   // [max_ctx, 2, 256] f16
    id<MTLBuffer>         qsa_v_cache[11] = {};   // [max_ctx, 2, 256] f16
    id<MTLBuffer>         qsa_ik_raw[11]  = {};   // [max_ctx, 128] f16
    id<MTLBuffer>         qsa_ik_pool[11] = {};   // [max_ctx/4, 128] f16
    std::vector<float>    qsa_k_norm[11];         // [128] f32
    id<MTLBuffer>         qsa_buf_q = nil;        // [Q4_MAX_T, 16, 256] f16
    id<MTLBuffer>         qsa_buf_iq = nil;       // [Q4_MAX_T, 4, 128] f16
    id<MTLBuffer>         qsa_buf_out = nil;      // [Q4_MAX_T, 16, 256] f16
    id<MTLBuffer>         qsa_buf_scores = nil;   // [Q4_MAX_T, max_blocks] f32
    id<MTLBuffer>         qsa_buf_sel = nil;      // [Q4_MAX_T, 2056] i32
    id<MTLBuffer>         qsa_buf_nsel = nil;     // [Q4_MAX_T] i32

    q4h_stats_t stats = {};
    uint64_t    layer_hits[Q4_N_LAYER]   = {};
    uint64_t    layer_misses[Q4_N_LAYER] = {};
};

// ---------------- GGUF minimal header parser ----------------
struct gguf_reader {
    const uint8_t *b;
    size_t         len;
    size_t         pos = 0;

    template <typename T>
    T read() {
        T v{};
        if (pos + sizeof(T) <= len) memcpy(&v, b + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string read_str() {
        uint64_t n = read<uint64_t>();
        std::string s;
        if (pos + n <= len) s.assign((const char *)(b + pos), (size_t)n);
        pos += (size_t)n;
        return s;
    }
    void skip_val(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: pos += 1; break;
            case 2: case 3: pos += 2; break;
            case 4: case 5: case 6: pos += 4; break;
            case 10: case 11: case 12: pos += 8; break;
            case 8: { uint64_t n = read<uint64_t>(); pos += (size_t)n; break; }
            case 9: {
                uint32_t et = read<uint32_t>();
                uint64_t n  = read<uint64_t>();
                for (uint64_t i = 0; i < n; i++) skip_val(et);
                break;
            }
            default: break;
        }
    }
    uint64_t read_u64_any(uint32_t t) {
        switch (t) {
            case 0: return read<uint8_t>();
            case 1: return (uint64_t)read<int8_t>();
            case 2: return read<uint16_t>();
            case 3: return (uint64_t)read<int16_t>();
            case 4: return read<uint32_t>();
            case 5: return (uint64_t)read<int32_t>();
            case 10: return read<uint64_t>();
            case 11: return (uint64_t)read<int64_t>();
            default: skip_val(t); return 0;
        }
    }
};

static bool parse_gguf_header(
        int fd,
        std::unordered_map<std::string, gguf_tensor_info> &tmap,
        q4h_engine *eng_meta) {
    // Read up to 32 MiB header (covers full tokenizer vocab + merges + metadata + all tensor headers)
    std::vector<uint8_t> hdr(32 * 1024 * 1024);
    ssize_t nread = ::pread(fd, hdr.data(), hdr.size(), 0);
    if (nread < 24) return false;

    gguf_reader r{hdr.data(), (size_t)nread, 0};
    uint32_t magic = r.read<uint32_t>();
    if (magic != 0x46554747u) return false; // "GGUF"
    (void)r.read<uint32_t>(); // version
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv      = r.read<uint64_t>();
    uint64_t align     = 32;

    for (uint64_t i = 0; i < n_kv; i++) {
        std::string k = r.read_str();
        uint32_t t = r.read<uint32_t>();
        if (k == "general.alignment") {
            align = r.read_u64_any(t);
        } else if (eng_meta && k == "qwen4exp.ple.ngram_size") {
            eng_meta->ple_ngram_size = (uint32_t)r.read_u64_any(t);
        } else if (eng_meta && k == "qwen4exp.ple.heads_per_ngram") {
            eng_meta->ple_heads_per_ngram = (uint32_t)r.read_u64_any(t);
        } else if (eng_meta && k == "qwen4exp.ple.eos_token_id") {
            eng_meta->ple_eos_token_id = (int32_t)r.read_u64_any(t);
        } else if (eng_meta && k == "qwen4exp.ple.layer_multipliers" && t == 9) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n  = r.read<uint64_t>();
            eng_meta->ple_multipliers.resize((size_t)n);
            for (uint64_t j = 0; j < n; j++) eng_meta->ple_multipliers[(size_t)j] = r.read_u64_any(et);
        } else if (eng_meta && k == "qwen4exp.ple.head_offsets" && t == 9) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n  = r.read<uint64_t>();
            eng_meta->ple_head_offsets.resize((size_t)n);
            for (uint64_t j = 0; j < n; j++) eng_meta->ple_head_offsets[(size_t)j] = (uint32_t)r.read_u64_any(et);
        } else if (eng_meta && k == "qwen4exp.ple.head_vocab_sizes" && t == 9) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n  = r.read<uint64_t>();
            eng_meta->ple_head_vocab_sizes.resize((size_t)n);
            for (uint64_t j = 0; j < n; j++) eng_meta->ple_head_vocab_sizes[(size_t)j] = (uint32_t)r.read_u64_any(et);
        } else if (eng_meta && k == "tokenizer.ggml.tokens" && t == 9) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n  = r.read<uint64_t>();
            eng_meta->tok.id_to_token.resize((size_t)n);
            if (et == 8) {
                for (uint64_t j = 0; j < n; j++) eng_meta->tok.id_to_token[(size_t)j] = r.read_str();
            } else {
                for (uint64_t j = 0; j < n; j++) r.skip_val(et);
            }
        } else if (eng_meta && k == "tokenizer.ggml.token_type" && t == 9) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n  = r.read<uint64_t>();
            eng_meta->tok.token_type.resize((size_t)n);
            for (uint64_t j = 0; j < n; j++) eng_meta->tok.token_type[(size_t)j] = (int32_t)r.read_u64_any(et);
        } else if (eng_meta && k == "tokenizer.ggml.merges" && t == 9) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n  = r.read<uint64_t>();
            eng_meta->tok.merge_rank.reserve((size_t)n * 2);
            if (et == 8) {
                for (uint64_t j = 0; j < n; j++) eng_meta->tok.merge_rank[r.read_str()] = (int32_t)j;
            } else {
                for (uint64_t j = 0; j < n; j++) r.skip_val(et);
            }
        } else if (eng_meta && k == "tokenizer.ggml.eos_token_id") {
            eng_meta->tok.eos_id = (int32_t)r.read_u64_any(t);
        } else if (eng_meta && k == "tokenizer.ggml.padding_token_id") {
            eng_meta->tok.pad_id = (int32_t)r.read_u64_any(t);
        } else {
            r.skip_val(t);
        }
    }

    struct raw_t { std::string name; gguf_tensor_info info; };
    std::vector<raw_t> list;
    list.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; i++) {
        raw_t rt;
        rt.name = r.read_str();
        uint32_t nd = r.read<uint32_t>();
        rt.info.dims.resize(nd);
        for (uint32_t d = 0; d < nd; d++) rt.info.dims[d] = (int64_t)r.read<uint64_t>();
        rt.info.type = r.read<uint32_t>();
        rt.info.file_off = r.read<uint64_t>();
        list.push_back(std::move(rt));
    }

    uint64_t data_off = (r.pos + align - 1) / align * align;
    for (auto &rt : list) {
        rt.info.file_off += data_off;
        tmap[rt.name] = std::move(rt.info);
    }
    if (eng_meta) {
        eng_meta->ple_n_heads = (eng_meta->ple_ngram_size - 1) * eng_meta->ple_heads_per_ngram;
        if (!eng_meta->tok.id_to_token.empty()) {
            eng_meta->tok.finalize();
        }
    }
    return true;
}

// ---------------- Metal 4 shaders for mHC + Router ----------------
static NSString *const kHybridMetalSource = @R"(
#include <metal_stdlib>
#ifdef Q4_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// Exact build_hc_mix (q8 2D weights: hc_attn_down_inject / hc_attn_up / hc_ffn_*)
// Step 1: grouped RMSNorm over each of the 4 streams -> xn [T, 8192]
// Step 2: lo_inject [T, 260] = (1/4) * W_down_inject @ xn -> save inject[T, 4], silu(lo[T, 256])
// Step 3: gate [T, 8192] = W_up @ lo -> cur[d, t] = (1/4) * sum_{h=0..3} xn[t, h, d] * sigmoid(gate[t, h, d])
// We split into 3 ultra-fast fused kernels (1 command buffer, < 0.08 ms/layer!).

kernel void hc_norm_and_down_q8(
        device const float  *res_hc   [[buffer(0)]], // [T, 4, 2048]
        device const float  *w_norm   [[buffer(1)]], // [8192]
        device const char   *w_di_q8  [[buffer(2)]], // [260, 8192]
        device const float  *w_di_sc  [[buffer(3)]], // [260]
        device float        *xn_out   [[buffer(4)]], // [T, 8192]
        device float        *lo_out   [[buffer(5)]], // [T, 256]
        device float        *inj_out  [[buffer(6)]], // [T, 4]
        constant uint       &T        [[buffer(7)]],
        uint2 tgid                    [[threadgroup_position_in_grid]],
        uint  tid                     [[thread_index_in_threadgroup]]) {
    // Pass A (tgid.y == 0..T-1): tgid.x == 0..3 computes RMSNorm for stream h
    uint t = tgid.y;
    if (t >= T) return;
    if (tgid.x < 4) {
        uint h = tgid.x;
        device const float *x = res_hc + (t * 4 + h) * 2048;
        device const float *wn = w_norm + h * 2048;
        device float *xo = xn_out + (t * 4 + h) * 2048;
        float ss = 0.0f;
        for (uint i = tid; i < 2048; i += 256) {
            float v = x[i];
            ss += v * v;
        }
        threadgroup float sh[256];
        sh[tid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) sh[tid] += sh[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = rsqrt(sh[0] / 2048.0f + 1e-6f);
        for (uint i = tid; i < 2048; i += 256) {
            xo[i] = x[i] * inv * wn[i];
        }
    }
}

kernel void hc_down_q8_kernel(
        device const float  *xn       [[buffer(0)]], // [T, 8192]
        device const char   *w_di_q8  [[buffer(1)]], // [260, 8192]
        device const float  *w_di_sc  [[buffer(2)]], // [260]
        device float        *lo_out   [[buffer(3)]], // [T, 256]
        device float        *inj_out  [[buffer(4)]], // [T, 4]
        constant uint       &T        [[buffer(5)]],
        constant uint       &N_OUT    [[buffer(6)]], // 260 or 256
        uint2 tgid                    [[threadgroup_position_in_grid]],
        uint  lane                    [[thread_index_in_simdgroup]]) {
    uint row = tgid.x;
    uint t0  = tgid.y * 8;
    if (row >= N_OUT || t0 >= T) return;
    uint n_tok = min(8u, T - t0);
    device const char4 *w4 = (device const char4 *)(w_di_q8 + row * 8192);
    float sc = w_di_sc[row] * 0.25f;

    if (n_tok == 1) {
        device const float4 *x0 = (device const float4 *)(xn + t0 * 8192);
        float a0 = 0.0f;
        for (uint k = lane; k < 2048; k += 32) a0 += dot(float4(w4[k]), x0[k]);
        a0 = simd_sum(a0) * sc;
        if (lane == 0) {
            if (row < 256) lo_out[t0 * 256 + row] = a0 / (1.0f + exp(-a0));
            else           inj_out[t0 * 4 + (row - 256)] = a0;
        }
    } else if (n_tok <= 4) {
        device const float4 *x0 = (device const float4 *)(xn + (t0 + 0) * 8192);
        device const float4 *x1 = (device const float4 *)(xn + (t0 + min(1u, n_tok - 1)) * 8192);
        device const float4 *x2 = (device const float4 *)(xn + (t0 + min(2u, n_tok - 1)) * 8192);
        device const float4 *x3 = (device const float4 *)(xn + (t0 + min(3u, n_tok - 1)) * 8192);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint k = lane; k < 2048; k += 32) {
            float4 wv = float4(w4[k]);
            a0 += dot(wv, x0[k]);
            a1 += dot(wv, x1[k]);
            a2 += dot(wv, x2[k]);
            a3 += dot(wv, x3[k]);
        }
        float acc[4] = { simd_sum(a0) * sc, simd_sum(a1) * sc, simd_sum(a2) * sc, simd_sum(a3) * sc };
        if (lane == 0) {
            for (uint u = 0; u < n_tok; u++) {
                uint t = t0 + u;
                if (row < 256) lo_out[t * 256 + row] = acc[u] / (1.0f + exp(-acc[u]));
                else           inj_out[t * 4 + (row - 256)] = acc[u];
            }
        }
    } else {
        device const float4 *x0 = (device const float4 *)(xn + (t0 + 0) * 8192);
        device const float4 *x1 = (device const float4 *)(xn + (t0 + 1) * 8192);
        device const float4 *x2 = (device const float4 *)(xn + (t0 + 2) * 8192);
        device const float4 *x3 = (device const float4 *)(xn + (t0 + 3) * 8192);
        device const float4 *x4 = (device const float4 *)(xn + (t0 + 4) * 8192);
        device const float4 *x5 = (device const float4 *)(xn + (t0 + min(5u, n_tok - 1)) * 8192);
        device const float4 *x6 = (device const float4 *)(xn + (t0 + min(6u, n_tok - 1)) * 8192);
        device const float4 *x7 = (device const float4 *)(xn + (t0 + min(7u, n_tok - 1)) * 8192);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint k = lane; k < 2048; k += 32) {
            float4 wv = float4(w4[k]);
            a0 += dot(wv, x0[k]); a1 += dot(wv, x1[k]); a2 += dot(wv, x2[k]); a3 += dot(wv, x3[k]);
            a4 += dot(wv, x4[k]); a5 += dot(wv, x5[k]); a6 += dot(wv, x6[k]); a7 += dot(wv, x7[k]);
        }
        float acc[8] = {
            simd_sum(a0) * sc, simd_sum(a1) * sc, simd_sum(a2) * sc, simd_sum(a3) * sc,
            simd_sum(a4) * sc, simd_sum(a5) * sc, simd_sum(a6) * sc, simd_sum(a7) * sc
        };
        if (lane == 0) {
            for (uint u = 0; u < n_tok; u++) {
                uint t = t0 + u;
                if (row < 256) lo_out[t * 256 + row] = acc[u] / (1.0f + exp(-acc[u]));
                else           inj_out[t * 4 + (row - 256)] = acc[u];
            }
        }
    }
}

kernel void hc_up_and_mix_q8_kernel(
        device const float  *xn       [[buffer(0)]], // [T, 4, 2048]
        device const float  *lo       [[buffer(1)]], // [T, 256]
        device const char   *w_up_q8  [[buffer(2)]], // [8192, 256]
        device const float  *w_up_sc  [[buffer(3)]], // [8192]
        device half         *ane_cur  [[buffer(4)]], // [2048, ane_T_stride]
        device float        *cur_f32  [[buffer(5)]], // [T, 2048]
        constant uint       &T        [[buffer(6)]],
        constant uint       &T_stride [[buffer(7)]],
        uint2 tgid                    [[threadgroup_position_in_grid]],
        uint  lane                    [[thread_index_in_simdgroup]]) {
    uint d  = tgid.x; // 0..2047
    uint t0 = tgid.y * 8;
    if (d >= 2048 || t0 >= T) return;
    uint n_tok = min(8u, T - t0);

    if (n_tok == 1) {
        device const float4 *l0 = (device const float4 *)(lo + t0 * 256);
        float mixed = 0.0f;
        for (uint h = 0; h < 4; h++) {
            uint row = h * 2048 + d;
            device const char4 *w4 = (device const char4 *)(w_up_q8 + row * 256);
            float g = 0.0f;
            for (uint k = lane; k < 64; k += 32) g += dot(float4(w4[k]), l0[k]);
            g = simd_sum(g) * w_up_sc[row];
            if (lane == 0) mixed += xn[(t0 * 4 + h) * 2048 + d] / (1.0f + exp(-g));
        }
        if (lane == 0) {
            mixed *= 0.25f;
            ane_cur[d * T_stride + t0] = half(mixed);
            cur_f32[t0 * 2048 + d]     = mixed;
        }
    } else if (n_tok <= 4) {
        device const float4 *l0 = (device const float4 *)(lo + (t0 + 0) * 256);
        device const float4 *l1 = (device const float4 *)(lo + (t0 + min(1u, n_tok - 1)) * 256);
        device const float4 *l2 = (device const float4 *)(lo + (t0 + min(2u, n_tok - 1)) * 256);
        device const float4 *l3 = (device const float4 *)(lo + (t0 + min(3u, n_tok - 1)) * 256);
        float mix[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint h = 0; h < 4; h++) {
            uint row = h * 2048 + d;
            device const char4 *w4 = (device const char4 *)(w_up_q8 + row * 256);
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            for (uint k = lane; k < 64; k += 32) {
                float4 wv = float4(w4[k]);
                g0 += dot(wv, l0[k]); g1 += dot(wv, l1[k]); g2 += dot(wv, l2[k]); g3 += dot(wv, l3[k]);
            }
            float sc = w_up_sc[row];
            float gs[4] = { simd_sum(g0) * sc, simd_sum(g1) * sc, simd_sum(g2) * sc, simd_sum(g3) * sc };
            if (lane == 0) {
                for (uint u = 0; u < n_tok; u++) {
                    mix[u] += xn[((t0 + u) * 4 + h) * 2048 + d] / (1.0f + exp(-gs[u]));
                }
            }
        }
        if (lane == 0) {
            for (uint u = 0; u < n_tok; u++) {
                float mv = mix[u] * 0.25f;
                ane_cur[d * T_stride + (t0 + u)] = half(mv);
                cur_f32[(t0 + u) * 2048 + d]     = mv;
            }
        }
    } else {
        device const float4 *l0 = (device const float4 *)(lo + (t0 + 0) * 256);
        device const float4 *l1 = (device const float4 *)(lo + (t0 + 1) * 256);
        device const float4 *l2 = (device const float4 *)(lo + (t0 + 2) * 256);
        device const float4 *l3 = (device const float4 *)(lo + (t0 + 3) * 256);
        device const float4 *l4 = (device const float4 *)(lo + (t0 + 4) * 256);
        device const float4 *l5 = (device const float4 *)(lo + (t0 + min(5u, n_tok - 1)) * 256);
        device const float4 *l6 = (device const float4 *)(lo + (t0 + min(6u, n_tok - 1)) * 256);
        device const float4 *l7 = (device const float4 *)(lo + (t0 + min(7u, n_tok - 1)) * 256);
        float mix[8] = {0,0,0,0,0,0,0,0};
        for (uint h = 0; h < 4; h++) {
            uint row = h * 2048 + d;
            device const char4 *w4 = (device const char4 *)(w_up_q8 + row * 256);
            float g0=0, g1=0, g2=0, g3=0, g4=0, g5=0, g6=0, g7=0;
            for (uint k = lane; k < 64; k += 32) {
                float4 wv = float4(w4[k]);
                g0 += dot(wv, l0[k]); g1 += dot(wv, l1[k]); g2 += dot(wv, l2[k]); g3 += dot(wv, l3[k]);
                g4 += dot(wv, l4[k]); g5 += dot(wv, l5[k]); g6 += dot(wv, l6[k]); g7 += dot(wv, l7[k]);
            }
            float sc = w_up_sc[row];
            float gs[8] = {
                simd_sum(g0)*sc, simd_sum(g1)*sc, simd_sum(g2)*sc, simd_sum(g3)*sc,
                simd_sum(g4)*sc, simd_sum(g5)*sc, simd_sum(g6)*sc, simd_sum(g7)*sc
            };
            if (lane == 0) {
                for (uint u = 0; u < n_tok; u++) {
                    mix[u] += xn[((t0 + u) * 4 + h) * 2048 + d] / (1.0f + exp(-gs[u]));
                }
            }
        }
        if (lane == 0) {
            for (uint u = 0; u < n_tok; u++) {
                float mv = mix[u] * 0.25f;
                ane_cur[d * T_stride + (t0 + u)] = half(mv);
                cur_f32[(t0 + u) * 2048 + d]     = mv;
            }
        }
    }
}

// Fast HW-MMA (simdgroup_float8x8) Dec 7 MTP eh_proj for T >= 4 (N_rows = T*4, 64x less DRAM reads!)
kernel void mtp_eh_proj_f16_mma_kernel(
        device const float *eh_in    [[buffer(0)]], // [N_rows, 4096]
        device const half  *w_eh     [[buffer(1)]], // [2048, 4096]
        device float       *res_hc   [[buffer(2)]], // [N_rows, 2048]
        constant uint      &N_rows   [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint d0 = tgid.x * 16;
    const uint r0 = tgid.y * 16;
    if (d0 >= 2048 || r0 >= N_rows) return;

    const uint sg   = tid >> 5;
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    threadgroup float shW[16][32];
    threadgroup float shX[32][16];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_r = tid >> 3;
    const uint w_c = (tid & 7u) * 4;
    const uint x_n = tid >> 3;
    const uint x_c = (tid & 7u) * 4;
    const uint g_row = r0 + x_n;

    for (uint k0 = 0; k0 < 4096; k0 += 32) {
        half4 wv = *(device const half4 *)(w_eh + (size_t)(d0 + w_r) * 4096 + k0 + w_c);
        shW[w_r][w_c + 0] = float(wv.x); shW[w_r][w_c + 1] = float(wv.y);
        shW[w_r][w_c + 2] = float(wv.z); shW[w_r][w_c + 3] = float(wv.w);
        if (g_row < N_rows) {
            float4 xv = *(device const float4 *)(eh_in + (size_t)g_row * 4096 + k0 + x_c);
            shX[x_c + 0][x_n] = xv.x; shX[x_c + 1][x_n] = xv.y;
            shX[x_c + 2][x_n] = xv.z; shX[x_c + 3][x_n] = xv.w;
        } else {
            shX[x_c + 0][x_n] = 0.0f; shX[x_c + 1][x_n] = 0.0f;
            shX[x_c + 2][x_n] = 0.0f; shX[x_c + 3][x_n] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &shW[sg_m * 8][kk], 32);
            simdgroup_load(mb, &shX[kk][sg_n * 8], 16);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float shO[16][16];
    simdgroup_store(acc, &shO[sg_m * 8][sg_n * 8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256; idx += 128) {
        uint d = idx >> 4;
        uint u = idx & 15u;
        uint r = r0 + u;
        if (r < N_rows) res_hc[(size_t)r * 2048 + (d0 + d)] = shO[d][u];
    }
}

// Dec 7 MTP eh_proj batch: res_hc[t, c, d] = sum_{k=0..4095} W_eh[d, k] * eh_in[t, c, k] (Grid: (2048, T, 1))
kernel void mtp_eh_proj_f16_kernel(
        device const float *eh_in    [[buffer(0)]], // [T, 4, 4096]
        device const half  *w_eh     [[buffer(1)]], // [2048, 4096]
        device float       *res_hc   [[buffer(2)]], // [T, 4, 2048]
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  lane                   [[thread_index_in_simdgroup]]) {
    uint d = tgid.x; // 0..2047
    uint t = tgid.y; // 0..T-1
    if (d >= 2048) return;
    size_t base_in = (size_t)t * 4 * 4096;
    device const half4 *w4 = (device const half4 *)(w_eh + (size_t)d * 4096);
    device const float4 *x0 = (device const float4 *)(eh_in + base_in + 0 * 4096);
    device const float4 *x1 = (device const float4 *)(eh_in + base_in + 1 * 4096);
    device const float4 *x2 = (device const float4 *)(eh_in + base_in + 2 * 4096);
    device const float4 *x3 = (device const float4 *)(eh_in + base_in + 3 * 4096);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane; k < 1024; k += 32) {
        float4 wv = float4(w4[k]);
        a0 += dot(wv, x0[k]);
        a1 += dot(wv, x1[k]);
        a2 += dot(wv, x2[k]);
        a3 += dot(wv, x3[k]);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0) {
        size_t base_out = (size_t)t * 4 * 2048;
        res_hc[base_out + 0 * 2048 + d] = a0;
        res_hc[base_out + 1 * 2048 + d] = a1;
        res_hc[base_out + 2 * 2048 + d] = a2;
        res_hc[base_out + 3 * 2048 + d] = a3;
    }
}

kernel void hc_down_f16_kernel(
        device const float *xn      [[buffer(0)]], // [T, 8192]
        device const half  *w_down  [[buffer(1)]], // [256, 8192]
        device float       *lo_out  [[buffer(2)]], // [T, 256]
        constant uint      &T       [[buffer(3)]],
        uint2 tgid                  [[threadgroup_position_in_grid]],
        uint  lane                  [[thread_index_in_simdgroup]]) {
    uint row = tgid.x;
    uint t   = tgid.y;
    if (row >= 256 || t >= T) return;
    device const float *x = xn + t * 8192;
    device const half  *w = w_down + row * 8192;
    float acc = 0.0f;
    for (uint k = lane * 4; k < 8192; k += 128) {
        acc += float(w[k + 0]) * x[k + 0] + float(w[k + 1]) * x[k + 1]
             + float(w[k + 2]) * x[k + 2] + float(w[k + 3]) * x[k + 3];
    }
    acc = simd_sum(acc) * 0.25f;
    if (lane == 0) lo_out[t * 256 + row] = acc / (1.0f + exp(-acc));
}

kernel void hc_up_and_mix_f16_kernel(
        device const float *xn       [[buffer(0)]], // [T, 4, 2048]
        device const float *lo       [[buffer(1)]], // [T, 256]
        device const half  *w_up     [[buffer(2)]], // [8192, 256]
        device half        *ane_cur  [[buffer(3)]], // [2048, T_stride]
        constant uint      &T        [[buffer(4)]],
        constant uint      &T_stride [[buffer(5)]],
        constant uint      &t_off    [[buffer(6)]], // T-1 if last_only, else 0
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  lane                   [[thread_index_in_simdgroup]]) {
    uint d = tgid.x;
    uint t_out = tgid.y;
    uint t = t_off + t_out;
    if (d >= 2048 || t >= T) return;
    device const float *l = lo + t * 256;
    float mixed = 0.0f;
    for (uint h = 0; h < 4; h++) {
        uint row = h * 2048 + d;
        device const half *w = w_up + row * 256;
        float g = 0.0f;
        for (uint k = lane * 2; k < 256; k += 64) {
            g += float(w[k + 0]) * l[k + 0] + float(w[k + 1]) * l[k + 1];
        }
        g = simd_sum(g);
        if (lane == 0) mixed += xn[(t * 4 + h) * 2048 + d] / (1.0f + exp(-g));
    }
    if (lane == 0) ane_cur[d * T_stride + t_out] = half(mixed * 0.25f);
}

// Exact build_hc_combine: res_hc[t, h, d] += 2 * sigmoid(inject[t, h]) * block_out[d, t]
kernel void hc_combine_kernel(
        device float       *res_hc   [[buffer(0)]], // [T, 4, 2048]
        device const half  *ane_out  [[buffer(1)]], // [2048, T_stride]
        device const float *inject   [[buffer(2)]], // [T, 4]
        constant uint      &T        [[buffer(3)]],
        constant uint      &T_stride [[buffer(4)]],
        uint2 gid                    [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= 2048 || t >= T) return;
    float b = float(ane_out[d * T_stride + t]);
    for (uint h = 0; h < 4; h++) {
        float w = 2.0f / (1.0f + exp(-inject[t * 4 + h]));
        res_hc[(t * 4 + h) * 2048 + d] += b * w;
    }
}

// Combine fused MoE sum [T, 2048] + ANE ShExp [2048, T_stride] directly into res_hc [T, 4, 2048] on GPU!
kernel void moe_combine_kernel(
        device float       *res_hc   [[buffer(0)]], // [T, 4, 2048]
        device const float *moe_sum  [[buffer(1)]], // [T, 2048]
        device const half  *ane_sh   [[buffer(2)]], // [2048, T_stride]
        device const float *inject   [[buffer(3)]], // [T, 4]
        constant uint      &T        [[buffer(4)]],
        constant uint      &T_stride [[buffer(5)]],
        uint2 gid                    [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= 2048 || t >= T) return;
    float v = moe_sum[t * 2048 + d] + float(ane_sh[d * T_stride + t]);
    for (uint h = 0; h < 4; h++) {
        float w = 2.0f / (1.0f + exp(-inject[t * 4 + h]));
        res_hc[(t * 4 + h) * 2048 + d] += v * w;
    }
}

// Fast Metal PLE blk.1 key (8192x2048 f16) + value (2048x2048 f16) GEMM with 8-token weight reuse!
// Grid: (10240, ceil(T/8), 1), TG: (32, 1, 1)
kernel void ple_kv_f16_kernel(
        device const float *ple_emb  [[buffer(0)]], // [T, 2048]
        device const half  *w_val    [[buffer(1)]], // [2048, 2048]
        device const half  *w_key    [[buffer(2)]], // [8192, 2048]
        device float       *val_out  [[buffer(3)]], // [T, 2048]
        device float       *key_out  [[buffer(4)]], // [T, 8192]
        constant uint      &T        [[buffer(5)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  lane                   [[thread_index_in_simdgroup]]) {
    uint r_all = tgid.x;
    uint t0    = tgid.y * 8;
    if (r_all >= 10240 || t0 >= T) return;
    uint n_tok = min(8u, T - t0);
    bool is_val = (r_all < 2048);
    uint row = is_val ? r_all : (r_all - 2048);
    device const half4 *w4 = (device const half4 *)((is_val ? w_val : w_key) + (size_t)row * 2048);

    if (n_tok == 1) {
        device const float4 *e0 = (device const float4 *)(ple_emb + t0 * 2048);
        float a0 = 0.0f;
        for (uint k = lane; k < 512; k += 32) a0 += dot(float4(w4[k]), e0[k]);
        a0 = simd_sum(a0);
        if (lane == 0) {
            if (is_val) val_out[t0 * 2048 + row] = a0;
            else        key_out[t0 * 8192 + row] = a0;
        }
    } else if (n_tok <= 4) {
        device const float4 *e0 = (device const float4 *)(ple_emb + (t0 + 0) * 2048);
        device const float4 *e1 = (device const float4 *)(ple_emb + (t0 + min(1u, n_tok - 1)) * 2048);
        device const float4 *e2 = (device const float4 *)(ple_emb + (t0 + min(2u, n_tok - 1)) * 2048);
        device const float4 *e3 = (device const float4 *)(ple_emb + (t0 + min(3u, n_tok - 1)) * 2048);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint k = lane; k < 512; k += 32) {
            float4 wv = float4(w4[k]);
            a0 += dot(wv, e0[k]); a1 += dot(wv, e1[k]); a2 += dot(wv, e2[k]); a3 += dot(wv, e3[k]);
        }
        float acc[4] = { simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3) };
        if (lane == 0) {
            for (uint u = 0; u < n_tok; u++) {
                if (is_val) val_out[(t0 + u) * 2048 + row] = acc[u];
                else        key_out[(t0 + u) * 8192 + row] = acc[u];
            }
        }
    } else {
        device const float4 *e0 = (device const float4 *)(ple_emb + (t0 + 0) * 2048);
        device const float4 *e1 = (device const float4 *)(ple_emb + (t0 + 1) * 2048);
        device const float4 *e2 = (device const float4 *)(ple_emb + (t0 + 2) * 2048);
        device const float4 *e3 = (device const float4 *)(ple_emb + (t0 + 3) * 2048);
        device const float4 *e4 = (device const float4 *)(ple_emb + (t0 + 4) * 2048);
        device const float4 *e5 = (device const float4 *)(ple_emb + (t0 + min(5u, n_tok - 1)) * 2048);
        device const float4 *e6 = (device const float4 *)(ple_emb + (t0 + min(6u, n_tok - 1)) * 2048);
        device const float4 *e7 = (device const float4 *)(ple_emb + (t0 + min(7u, n_tok - 1)) * 2048);
        float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
        for (uint k = lane; k < 512; k += 32) {
            float4 wv = float4(w4[k]);
            a0 += dot(wv, e0[k]); a1 += dot(wv, e1[k]); a2 += dot(wv, e2[k]); a3 += dot(wv, e3[k]);
            a4 += dot(wv, e4[k]); a5 += dot(wv, e5[k]); a6 += dot(wv, e6[k]); a7 += dot(wv, e7[k]);
        }
        float acc[8] = {
            simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3),
            simd_sum(a4), simd_sum(a5), simd_sum(a6), simd_sum(a7)
        };
        if (lane == 0) {
            for (uint u = 0; u < n_tok; u++) {
                if (is_val) val_out[(t0 + u) * 2048 + row] = acc[u];
                else        key_out[(t0 + u) * 8192 + row] = acc[u];
            }
        }
    }
}

// Exact Router: ffn_gate_inp [256, 2048] F32 @ cur_f32 [T, 2048] -> softmax -> top-8 -> renorm
// Coalesced 8-simdgroup x 4-token-reuse! Grid: (ceil(T/4), 1, 1), TG: (256, 1, 1)
kernel void router_top8_kernel(
        device const float *cur_f32  [[buffer(0)]], // [T, 2048]
        device const float *w_router [[buffer(1)]], // [256, 2048]
        device int         *out_ids  [[buffer(2)]], // [T, 8]
        device float       *out_wts  [[buffer(3)]], // [T, 8]
        constant uint      &T        [[buffer(4)]],
        uint  tg_t                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    uint t0 = tg_t * 4;
    if (t0 >= T) return;
    uint n_tok = min(4u, T - t0);
    uint sg   = tid >> 5;   // 0..7
    uint lane = tid & 31u;  // 0..31

    threadgroup float logits[4][256];
    device const float4 *x0 = (device const float4 *)(cur_f32 + (t0 + 0) * 2048);
    device const float4 *x1 = (device const float4 *)(cur_f32 + (t0 + min(1u, n_tok - 1)) * 2048);
    device const float4 *x2 = (device const float4 *)(cur_f32 + (t0 + min(2u, n_tok - 1)) * 2048);
    device const float4 *x3 = (device const float4 *)(cur_f32 + (t0 + min(3u, n_tok - 1)) * 2048);

    if (n_tok == 1) {
        for (uint e = sg; e < 256; e += 8) {
            device const float4 *w4 = (device const float4 *)(w_router + e * 2048);
            float a0 = 0.0f;
            for (uint k = lane; k < 512; k += 32) a0 += dot(w4[k], x0[k]);
            a0 = simd_sum(a0);
            if (lane == 0) logits[0][e] = a0;
        }
    } else {
        for (uint e = sg; e < 256; e += 8) {
            device const float4 *w4 = (device const float4 *)(w_router + e * 2048);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint k = lane; k < 512; k += 32) {
                float4 wv = w4[k];
                a0 += dot(wv, x0[k]); a1 += dot(wv, x1[k]); a2 += dot(wv, x2[k]); a3 += dot(wv, x3[k]);
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
            if (lane == 0) {
                logits[0][e] = a0;
                if (n_tok > 1) logits[1][e] = a1;
                if (n_tok > 2) logits[2][e] = a2;
                if (n_tok > 3) logits[3][e] = a3;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_tok) {
        uint u = tid;
        uint t = t0 + u;
        float mx = logits[u][0];
        for (int e = 1; e < 256; e++) mx = max(mx, logits[u][e]);
        float sum = 0.0f;
        for (int e = 0; e < 256; e++) {
            logits[u][e] = exp(logits[u][e] - mx);
            sum += logits[u][e];
        }
        float inv_s = 1.0f / sum;
        for (int e = 0; e < 256; e++) logits[u][e] *= inv_s;

        int   best_i[8];
        float best_v[8];
        for (int r = 0; r < 8; r++) { best_i[r] = -1; best_v[r] = -1.0f; }
        for (int e = 0; e < 256; e++) {
            float v = logits[u][e];
            if (v > best_v[7]) {
                int p = 7;
                while (p > 0 && v > best_v[p - 1]) {
                    best_v[p] = best_v[p - 1];
                    best_i[p] = best_i[p - 1];
                    p--;
                }
                best_v[p] = v;
                best_i[p] = e;
            }
        }
        float top_sum = 0.0f;
        for (int r = 0; r < 8; r++) top_sum += best_v[r];
        float inv_top = 1.0f / max(top_sum, 1e-12f);
        for (int r = 0; r < 8; r++) {
            out_ids[t * 8 + r] = best_i[r];
            out_wts[t * 8 + r] = best_v[r] * inv_top;
        }
    }
}
// Fast HW-MMA (simdgroup_float8x8) hc_down_q8 for T >= 16 (BM=16, BN=16, BK=32, 4 SGs = 128 threads)
kernel void hc_down_q8_mma_kernel(
        device const float  *xn       [[buffer(0)]], // [T, 8192]
        device const char   *w_di_q8  [[buffer(1)]], // [260, 8192]
        device const float  *w_di_sc  [[buffer(2)]], // [260]
        device float        *lo_out   [[buffer(3)]], // [T, 256]
        device float        *inj_out  [[buffer(4)]], // [T, 4]
        constant uint       &T        [[buffer(5)]],
        constant uint       &N_OUT    [[buffer(6)]], // 260 or 256
        uint2 tgid                    [[threadgroup_position_in_grid]],
        uint  tid                     [[thread_index_in_threadgroup]]) {
    const uint row0 = tgid.x * 16;
    const uint t0   = tgid.y * 16;
    if (row0 >= N_OUT || t0 >= T) return;

    const uint sg   = tid >> 5;   // 0..3
    const uint sg_m = sg >> 1;    // 0..1
    const uint sg_n = sg & 1u;    // 0..1

    threadgroup float shW[16][32];
    threadgroup float shX[32][16];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_r = tid >> 3;         // 0..15 (16 rows)
    const uint w_c = (tid & 7u) * 4;   // 0,4,8..28 (32 cols)
    const uint x_n = tid >> 3;         // 0..15 (16 tokens)
    const uint x_c = (tid & 7u) * 4;   // 0,4,8..28 (32 cols)
    const uint g_row = row0 + w_r;
    const uint g_tok = t0 + x_n;

    for (uint k0 = 0; k0 < 8192; k0 += 32) {
        if (g_row < N_OUT) {
            char4 wv = *(device const char4 *)(w_di_q8 + (size_t)g_row * 8192 + k0 + w_c);
            shW[w_r][w_c + 0] = float(wv.x);
            shW[w_r][w_c + 1] = float(wv.y);
            shW[w_r][w_c + 2] = float(wv.z);
            shW[w_r][w_c + 3] = float(wv.w);
        } else {
            shW[w_r][w_c + 0] = 0.0f; shW[w_r][w_c + 1] = 0.0f;
            shW[w_r][w_c + 2] = 0.0f; shW[w_r][w_c + 3] = 0.0f;
        }
        if (g_tok < T) {
            float4 xv = *(device const float4 *)(xn + (size_t)g_tok * 8192 + k0 + x_c);
            shX[x_c + 0][x_n] = xv.x;
            shX[x_c + 1][x_n] = xv.y;
            shX[x_c + 2][x_n] = xv.z;
            shX[x_c + 3][x_n] = xv.w;
        } else {
            shX[x_c + 0][x_n] = 0.0f; shX[x_c + 1][x_n] = 0.0f;
            shX[x_c + 2][x_n] = 0.0f; shX[x_c + 3][x_n] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &shW[sg_m * 8][kk], 32);
            simdgroup_load(mb, &shX[kk][sg_n * 8], 16);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float shO[16][16];
    simdgroup_store(acc, &shO[sg_m * 8][sg_n * 8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256; idx += 128) {
        uint r = idx >> 4;
        uint u = idx & 15u;
        uint row = row0 + r;
        uint t   = t0 + u;
        if (row < N_OUT && t < T) {
            float v = shO[r][u] * w_di_sc[row] * 0.25f;
            if (row < 256) lo_out[t * 256 + row] = v / (1.0f + exp(-v));
            else           inj_out[t * 4 + (row - 256)] = v;
        }
    }
}

// Fast HW-MMA (simdgroup_float8x8) hc_up_and_mix_q8 for T >= 16 (BM=16, BN=16, BK=32, 4 SGs = 128 threads)
// Loads lo[t0..t0+15, 0..255] ONCE into threadgroup memory and reuses across all 4 HC streams!
kernel void hc_up_and_mix_q8_mma_kernel(
        device const float  *xn       [[buffer(0)]], // [T, 4, 2048]
        device const float  *lo       [[buffer(1)]], // [T, 256]
        device const char   *w_up_q8  [[buffer(2)]], // [8192, 256]
        device const float  *w_up_sc  [[buffer(3)]], // [8192]
        device half         *ane_cur  [[buffer(4)]], // [2048, ane_T_stride]
        device float        *cur_f32  [[buffer(5)]], // [T, 2048]
        constant uint       &T        [[buffer(6)]],
        constant uint       &T_stride [[buffer(7)]],
        uint2 tgid                    [[threadgroup_position_in_grid]],
        uint  tid                     [[thread_index_in_threadgroup]]) {
    const uint d0 = tgid.x * 16;
    const uint t0 = tgid.y * 16;
    if (d0 >= 2048 || t0 >= T) return;

    const uint sg   = tid >> 5;
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    threadgroup float shL[256][16];
    threadgroup float shW[16][32];
    threadgroup float shO[16][16];
    threadgroup float shMix[16][16];

    // Load lo[t0..t0+15, 0..255] once into shL (4096 floats / 128 threads = 32 floats = 8 float4 per thread)
    for (uint idx = tid; idx < 1024; idx += 128) {
        uint u = idx >> 6;          // 0..15 (16 tokens)
        uint c = (idx & 63u) * 4;   // 0,4..252 (256 cols)
        uint g_tok = t0 + u;
        if (g_tok < T) {
            float4 lv = *(device const float4 *)(lo + (size_t)g_tok * 256 + c);
            shL[c + 0][u] = lv.x; shL[c + 1][u] = lv.y; shL[c + 2][u] = lv.z; shL[c + 3][u] = lv.w;
        } else {
            shL[c + 0][u] = 0.0f; shL[c + 1][u] = 0.0f; shL[c + 2][u] = 0.0f; shL[c + 3][u] = 0.0f;
        }
    }
    for (uint idx = tid; idx < 256; idx += 128) shMix[idx >> 4][idx & 15u] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint w_r = tid >> 3;         // 0..15
    const uint w_c = (tid & 7u) * 4;   // 0..28

    for (uint h = 0; h < 4; h++) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint row_base = h * 2048 + d0;
        for (uint k0 = 0; k0 < 256; k0 += 32) {
            char4 wv = *(device const char4 *)(w_up_q8 + (size_t)(row_base + w_r) * 256 + k0 + w_c);
            shW[w_r][w_c + 0] = float(wv.x);
            shW[w_r][w_c + 1] = float(wv.y);
            shW[w_r][w_c + 2] = float(wv.z);
            shW[w_r][w_c + 3] = float(wv.w);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, &shW[sg_m * 8][kk], 32);
                simdgroup_load(mb, &shL[k0 + kk][sg_n * 8], 16);
                simdgroup_multiply_accumulate(acc, ma, mb, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc, &shO[sg_m * 8][sg_n * 8], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 256; idx += 128) {
            uint r = idx >> 4;
            uint u = idx & 15u;
            uint t = t0 + u;
            if (t < T) {
                float g = shO[r][u] * w_up_sc[row_base + r];
                float sig = 1.0f / (1.0f + exp(-g));
                shMix[r][u] += xn[(t * 4 + h) * 2048 + (d0 + r)] * sig;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < 256; idx += 128) {
        uint r = idx >> 4;
        uint u = idx & 15u;
        uint t = t0 + u;
        if (t < T) {
            float mv = shMix[r][u] * 0.25f;
            ane_cur[(d0 + r) * T_stride + t] = half(mv);
            cur_f32[t * 2048 + (d0 + r)]     = mv;
        }
    }
}

// Fast HW-MMA (simdgroup_float8x8) ple_kv_f16 for T >= 16 (BM=16, BN=16, BK=32, 4 SGs = 128 threads)
kernel void ple_kv_f16_mma_kernel(
        device const float *ple_emb  [[buffer(0)]], // [T, 2048]
        device const half  *w_val    [[buffer(1)]], // [2048, 2048]
        device const half  *w_key    [[buffer(2)]], // [8192, 2048]
        device float       *val_out  [[buffer(3)]], // [T, 2048]
        device float       *key_out  [[buffer(4)]], // [T, 8192]
        constant uint      &T        [[buffer(5)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint r0 = tgid.x * 16;
    const uint t0 = tgid.y * 16;
    if (r0 >= 10240 || t0 >= T) return;

    const bool is_val = (r0 < 2048);
    const uint base_r = is_val ? r0 : (r0 - 2048);
    device const half *W = is_val ? w_val : w_key;

    const uint sg   = tid >> 5;
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    threadgroup float shW[16][32];
    threadgroup float shX[32][16];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_r = tid >> 3;
    const uint w_c = (tid & 7u) * 4;
    const uint x_n = tid >> 3;
    const uint x_c = (tid & 7u) * 4;
    const uint g_tok = t0 + x_n;

    for (uint k0 = 0; k0 < 2048; k0 += 32) {
        half4 wv = *(device const half4 *)(W + (size_t)(base_r + w_r) * 2048 + k0 + w_c);
        shW[w_r][w_c + 0] = float(wv.x); shW[w_r][w_c + 1] = float(wv.y);
        shW[w_r][w_c + 2] = float(wv.z); shW[w_r][w_c + 3] = float(wv.w);
        if (g_tok < T) {
            float4 xv = *(device const float4 *)(ple_emb + (size_t)g_tok * 2048 + k0 + x_c);
            shX[x_c + 0][x_n] = xv.x; shX[x_c + 1][x_n] = xv.y;
            shX[x_c + 2][x_n] = xv.z; shX[x_c + 3][x_n] = xv.w;
        } else {
            shX[x_c + 0][x_n] = 0.0f; shX[x_c + 1][x_n] = 0.0f;
            shX[x_c + 2][x_n] = 0.0f; shX[x_c + 3][x_n] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &shW[sg_m * 8][kk], 32);
            simdgroup_load(mb, &shX[kk][sg_n * 8], 16);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float shO[16][16];
    simdgroup_store(acc, &shO[sg_m * 8][sg_n * 8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256; idx += 128) {
        uint r = idx >> 4;
        uint u = idx & 15u;
        uint t = t0 + u;
        if (t < T) {
            if (is_val) val_out[t * 2048 + (base_r + r)] = shO[r][u];
            else        key_out[t * 8192 + (base_r + r)] = shO[r][u];
        }
    }
}

// Parallel Router Pass 1a (T < 16): 64 TGs x 4 SGs = all 256 experts in parallel across all M6 GPU cores!
kernel void router_logits_vec_kernel(
        device const float *cur_f32  [[buffer(0)]], // [T, 2048]
        device const float *w_router [[buffer(1)]], // [256, 2048]
        device float       *logits   [[buffer(2)]], // [T, 256]
        constant uint      &T        [[buffer(3)]],
        uint  tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]],
        uint  tptg                   [[threads_per_threadgroup]]) {
    uint sg   = tid >> 5;
    uint lane = tid & 31u;
    uint e    = tgid * (tptg >> 5) + sg;
    if (e >= 256) return;
    device const float4 *w4 = (device const float4 *)(w_router + (size_t)e * 2048);
    if (T == 1) {
        device const float4 *x0 = (device const float4 *)cur_f32;
        float a0 = 0.0f;
        for (uint k = lane; k < 512; k += 32) a0 += dot(w4[k], x0[k]);
        a0 = simd_sum(a0);
        if (lane == 0) logits[e] = a0;
    } else if (T <= 4) {
        device const float4 *x0 = (device const float4 *)(cur_f32 + 0 * 2048);
        device const float4 *x1 = (device const float4 *)(cur_f32 + min(1u, T - 1) * 2048);
        device const float4 *x2 = (device const float4 *)(cur_f32 + min(2u, T - 1) * 2048);
        device const float4 *x3 = (device const float4 *)(cur_f32 + min(3u, T - 1) * 2048);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint k = lane; k < 512; k += 32) {
            float4 wv = w4[k];
            a0 += dot(wv, x0[k]); a1 += dot(wv, x1[k]); a2 += dot(wv, x2[k]); a3 += dot(wv, x3[k]);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            logits[0 * 256 + e] = a0;
            if (T > 1) logits[1 * 256 + e] = a1;
            if (T > 2) logits[2 * 256 + e] = a2;
            if (T > 3) logits[3 * 256 + e] = a3;
        }
    } else if (T <= 8) {
        device const float4 *x0 = (device const float4 *)(cur_f32 + 0 * 2048);
        device const float4 *x1 = (device const float4 *)(cur_f32 + min(1u, T - 1) * 2048);
        device const float4 *x2 = (device const float4 *)(cur_f32 + min(2u, T - 1) * 2048);
        device const float4 *x3 = (device const float4 *)(cur_f32 + min(3u, T - 1) * 2048);
        device const float4 *x4 = (device const float4 *)(cur_f32 + min(4u, T - 1) * 2048);
        device const float4 *x5 = (device const float4 *)(cur_f32 + min(5u, T - 1) * 2048);
        device const float4 *x6 = (device const float4 *)(cur_f32 + min(6u, T - 1) * 2048);
        device const float4 *x7 = (device const float4 *)(cur_f32 + min(7u, T - 1) * 2048);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        for (uint k = lane; k < 512; k += 32) {
            float4 wv = w4[k];
            a0 += dot(wv, x0[k]); a1 += dot(wv, x1[k]); a2 += dot(wv, x2[k]); a3 += dot(wv, x3[k]);
            a4 += dot(wv, x4[k]); a5 += dot(wv, x5[k]); a6 += dot(wv, x6[k]); a7 += dot(wv, x7[k]);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
        if (lane == 0) {
            logits[0 * 256 + e] = a0;
            if (T > 1) logits[1 * 256 + e] = a1;
            if (T > 2) logits[2 * 256 + e] = a2;
            if (T > 3) logits[3 * 256 + e] = a3;
            if (T > 4) logits[4 * 256 + e] = a4;
            if (T > 5) logits[5 * 256 + e] = a5;
            if (T > 6) logits[6 * 256 + e] = a6;
            if (T > 7) logits[7 * 256 + e] = a7;
        }
    } else {
        for (uint t = 0; t < T; t++) {
            device const float4 *xt = (device const float4 *)(cur_f32 + t * 2048);
            float a = 0.0f;
            for (uint k = lane; k < 512; k += 32) a += dot(w4[k], xt[k]);
            a = simd_sum(a);
            if (lane == 0) logits[t * 256 + e] = a;
        }
    }
}

// Parallel Router Pass 1b (T >= 16): HW-MMA 16x16x32 across (16, ceil(T/16)) TGs!
kernel void router_logits_mma_kernel(
        device const float *cur_f32  [[buffer(0)]], // [T, 2048]
        device const float *w_router [[buffer(1)]], // [256, 2048]
        device float       *logits   [[buffer(2)]], // [T, 256]
        constant uint      &T        [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint e0 = tgid.x * 16;
    const uint t0 = tgid.y * 16;
    if (e0 >= 256 || t0 >= T) return;

    const uint sg   = tid >> 5;
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    threadgroup float shW[16][32];
    threadgroup float shX[32][16];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_r = tid >> 3;
    const uint w_c = (tid & 7u) * 4;
    const uint x_n = tid >> 3;
    const uint x_c = (tid & 7u) * 4;
    const uint g_tok = t0 + x_n;

    for (uint k0 = 0; k0 < 2048; k0 += 32) {
        float4 wv = *(device const float4 *)(w_router + (size_t)(e0 + w_r) * 2048 + k0 + w_c);
        shW[w_r][w_c + 0] = wv.x; shW[w_r][w_c + 1] = wv.y;
        shW[w_r][w_c + 2] = wv.z; shW[w_r][w_c + 3] = wv.w;
        if (g_tok < T) {
            float4 xv = *(device const float4 *)(cur_f32 + (size_t)g_tok * 2048 + k0 + x_c);
            shX[x_c + 0][x_n] = xv.x; shX[x_c + 1][x_n] = xv.y;
            shX[x_c + 2][x_n] = xv.z; shX[x_c + 3][x_n] = xv.w;
        } else {
            shX[x_c + 0][x_n] = 0.0f; shX[x_c + 1][x_n] = 0.0f;
            shX[x_c + 2][x_n] = 0.0f; shX[x_c + 3][x_n] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &shW[sg_m * 8][kk], 32);
            simdgroup_load(mb, &shX[kk][sg_n * 8], 16);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float shO[16][16];
    simdgroup_store(acc, &shO[sg_m * 8][sg_n * 8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256; idx += 128) {
        uint r = idx >> 4;
        uint u = idx & 15u;
        uint t = t0 + u;
        if (t < T) logits[t * 256 + (e0 + r)] = shO[r][u];
    }
}

// Parallel Router Pass 1a-F16 (T < 16): reads compact FP16 router weights (41 MiB vs 82 MiB F32 -> 2x BW!)
kernel void router_logits_vec_f16_kernel(
        device const float *cur_f32  [[buffer(0)]], // [T, 2048]
        device const half  *w_router [[buffer(1)]], // [256, 2048]
        device float       *logits   [[buffer(2)]], // [T, 256]
        constant uint      &T        [[buffer(3)]],
        uint  tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]],
        uint  tptg                   [[threads_per_threadgroup]]) {
    uint sg   = tid >> 5;
    uint lane = tid & 31u;
    uint e    = tgid * (tptg >> 5) + sg;
    if (e >= 256) return;
    device const half4 *w4 = (device const half4 *)(w_router + (size_t)e * 2048);
    if (T == 1) {
        device const float4 *x0 = (device const float4 *)cur_f32;
        float a0 = 0.0f;
        for (uint k = lane; k < 512; k += 32) a0 += dot(float4(w4[k]), x0[k]);
        a0 = simd_sum(a0);
        if (lane == 0) logits[e] = a0;
    } else if (T <= 4) {
        device const float4 *x0 = (device const float4 *)(cur_f32 + 0 * 2048);
        device const float4 *x1 = (device const float4 *)(cur_f32 + min(1u, T - 1) * 2048);
        device const float4 *x2 = (device const float4 *)(cur_f32 + min(2u, T - 1) * 2048);
        device const float4 *x3 = (device const float4 *)(cur_f32 + min(3u, T - 1) * 2048);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint k = lane; k < 512; k += 32) {
            float4 wv = float4(w4[k]);
            a0 += dot(wv, x0[k]); a1 += dot(wv, x1[k]); a2 += dot(wv, x2[k]); a3 += dot(wv, x3[k]);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            logits[0 * 256 + e] = a0;
            if (T > 1) logits[1 * 256 + e] = a1;
            if (T > 2) logits[2 * 256 + e] = a2;
            if (T > 3) logits[3 * 256 + e] = a3;
        }
    } else if (T <= 8) {
        device const float4 *x0 = (device const float4 *)(cur_f32 + 0 * 2048);
        device const float4 *x1 = (device const float4 *)(cur_f32 + min(1u, T - 1) * 2048);
        device const float4 *x2 = (device const float4 *)(cur_f32 + min(2u, T - 1) * 2048);
        device const float4 *x3 = (device const float4 *)(cur_f32 + min(3u, T - 1) * 2048);
        device const float4 *x4 = (device const float4 *)(cur_f32 + min(4u, T - 1) * 2048);
        device const float4 *x5 = (device const float4 *)(cur_f32 + min(5u, T - 1) * 2048);
        device const float4 *x6 = (device const float4 *)(cur_f32 + min(6u, T - 1) * 2048);
        device const float4 *x7 = (device const float4 *)(cur_f32 + min(7u, T - 1) * 2048);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        for (uint k = lane; k < 512; k += 32) {
            float4 wv = float4(w4[k]);
            a0 += dot(wv, x0[k]); a1 += dot(wv, x1[k]); a2 += dot(wv, x2[k]); a3 += dot(wv, x3[k]);
            a4 += dot(wv, x4[k]); a5 += dot(wv, x5[k]); a6 += dot(wv, x6[k]); a7 += dot(wv, x7[k]);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
        if (lane == 0) {
            logits[0 * 256 + e] = a0;
            if (T > 1) logits[1 * 256 + e] = a1;
            if (T > 2) logits[2 * 256 + e] = a2;
            if (T > 3) logits[3 * 256 + e] = a3;
            if (T > 4) logits[4 * 256 + e] = a4;
            if (T > 5) logits[5 * 256 + e] = a5;
            if (T > 6) logits[6 * 256 + e] = a6;
            if (T > 7) logits[7 * 256 + e] = a7;
        }
    } else {
        for (uint t = 0; t < T; t++) {
            device const float4 *xt = (device const float4 *)(cur_f32 + t * 2048);
            float a = 0.0f;
            for (uint k = lane; k < 512; k += 32) a += dot(float4(w4[k]), xt[k]);
            a = simd_sum(a);
            if (lane == 0) logits[t * 256 + e] = a;
        }
    }
}

// Parallel Router Pass 1b-F16 (T >= 16): HW-MMA 16x16x32 reading compact FP16 router weights!
kernel void router_logits_mma_f16_kernel(
        device const float *cur_f32  [[buffer(0)]], // [T, 2048]
        device const half  *w_router [[buffer(1)]], // [256, 2048]
        device float       *logits   [[buffer(2)]], // [T, 256]
        constant uint      &T        [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint e0 = tgid.x * 16;
    const uint t0 = tgid.y * 16;
    if (e0 >= 256 || t0 >= T) return;

    const uint sg   = tid >> 5;
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    threadgroup float shW[16][32];
    threadgroup float shX[32][16];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint w_r = tid >> 3;
    const uint w_c = (tid & 7u) * 4;
    const uint x_n = tid >> 3;
    const uint x_c = (tid & 7u) * 4;
    const uint g_tok = t0 + x_n;

    for (uint k0 = 0; k0 < 2048; k0 += 32) {
        float4 wv = float4(*(device const half4 *)(w_router + (size_t)(e0 + w_r) * 2048 + k0 + w_c));
        shW[w_r][w_c + 0] = wv.x; shW[w_r][w_c + 1] = wv.y;
        shW[w_r][w_c + 2] = wv.z; shW[w_r][w_c + 3] = wv.w;
        if (g_tok < T) {
            float4 xv = *(device const float4 *)(cur_f32 + (size_t)g_tok * 2048 + k0 + x_c);
            shX[x_c + 0][x_n] = xv.x; shX[x_c + 1][x_n] = xv.y;
            shX[x_c + 2][x_n] = xv.z; shX[x_c + 3][x_n] = xv.w;
        } else {
            shX[x_c + 0][x_n] = 0.0f; shX[x_c + 1][x_n] = 0.0f;
            shX[x_c + 2][x_n] = 0.0f; shX[x_c + 3][x_n] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &shW[sg_m * 8][kk], 32);
            simdgroup_load(mb, &shX[kk][sg_n * 8], 16);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float shO[16][16];
    simdgroup_store(acc, &shO[sg_m * 8][sg_n * 8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 256; idx += 128) {
        uint r = idx >> 4;
        uint u = idx & 15u;
        uint t = t0 + u;
        if (t < T) logits[t * 256 + (e0 + r)] = shO[r][u];
    }
}

#ifdef Q4_HAS_TENSOR
// Metal 4.0 Hardware NAX hc_down_q8 (BM=64, BN=64, BK=32, 4 SGs = 128 threads, 8 KB shmem -> ~8-10x faster!)
kernel void hc_down_q8_nax_kernel(
        device const float  *xn       [[buffer(0)]], // [T, 8192]
        device const char   *w_di_q8  [[buffer(1)]], // [N_OUT, 8192]
        device const float  *w_di_sc  [[buffer(2)]], // [N_OUT]
        device float        *lo_out   [[buffer(3)]], // [T, 256]
        device float        *inj_out  [[buffer(4)]], // [T, 4]
        constant uint       &T        [[buffer(5)]],
        constant uint       &N_OUT    [[buffer(6)]],
        uint2 tgid                    [[threadgroup_position_in_grid]],
        uint  tid                     [[thread_index_in_threadgroup]]) {
    const uint row0 = tgid.x * 64;
    const uint t0   = tgid.y * 64;
    if (row0 >= N_OUT || t0 >= T) return;

    const uint sg   = tid >> 5;
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    threadgroup half shW[64][32];
    threadgroup half shX[64][32];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> mm;

    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&shW[sg_m * 32][0], dextents<int32_t, 2>(32, 32));
    auto tX = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&shX[sg_n * 32][0], dextents<int32_t, 2>(32, 32));
    auto cO = mm.template get_destination_cooperative_tensor<decltype(tW), decltype(tX), float>();
    #pragma unroll
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    for (uint k0 = 0; k0 < 8192; k0 += 32) {
        #pragma unroll
        for (uint m = 0; m < 4; m++) {
            uint idx4 = tid + m * 128;
            uint r    = idx4 >> 3;
            uint c    = (idx4 & 7u) * 4;
            uint gr   = row0 + r;
            uint gt   = t0 + r;
            if (gr < N_OUT) {
                char4 wv = *(device const char4 *)(w_di_q8 + (size_t)gr * 8192 + k0 + c);
                *(threadgroup half4 *)(&shW[r][c]) = half4(half(wv.x), half(wv.y), half(wv.z), half(wv.w));
            } else {
                *(threadgroup half4 *)(&shW[r][c]) = half4(0.0h);
            }
            if (gt < T) {
                float4 xv = *(device const float4 *)(xn + (size_t)gt * 8192 + k0 + c);
                *(threadgroup half4 *)(&shX[r][c]) = half4(xv);
            } else {
                *(threadgroup half4 *)(&shX[r][c]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tW, tX, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint t   = t0   + sg_n * 32 + (uint)idx[0];
            uint row = row0 + sg_m * 32 + (uint)idx[1];
            if (row < N_OUT && t < T) {
                float v = cO[i] * w_di_sc[row] * 0.25f;
                if (row < 256) lo_out[(size_t)t * 256 + row] = v / (1.0f + exp(-v));
                else           inj_out[(size_t)t * 4 + (row - 256)] = v;
            }
        }
    }
}

// Metal 4.0 Hardware NAX hc_up_and_mix_q8 (BM=64, BN=32, BK=64, 4 SGs = 128 threads, 24 KB shmem, zero shMix!)
kernel void hc_up_and_mix_q8_nax_kernel(
        device const float  *xn       [[buffer(0)]], // [T, 4, 2048]
        device const float  *lo       [[buffer(1)]], // [T, 256]
        device const char   *w_up_q8  [[buffer(2)]], // [8192, 256]
        device const float  *w_up_sc  [[buffer(3)]], // [8192]
        device half         *ane_cur  [[buffer(4)]], // [2048, T_stride]
        device float        *cur_f32  [[buffer(5)]], // [T, 2048]
        constant uint       &T        [[buffer(6)]],
        constant uint       &T_stride [[buffer(7)]],
        uint2 tgid                    [[threadgroup_position_in_grid]],
        uint  tid                     [[thread_index_in_threadgroup]]) {
    const uint d0 = tgid.x * 64;
    const uint t0 = tgid.y * 32;
    if (d0 >= 2048 || t0 >= T) return;

    const uint sg = tid >> 5; // 0..3 -> 16 output rows each

    threadgroup half shL[32][256];
    threadgroup half shW[64][64];

    // Load lo[t0..t0+31, 0..255] ONCE into shL (2048 float4s / 128 threads = 16 float4s/thread)
    #pragma unroll
    for (uint m = 0; m < 16; m++) {
        uint idx4 = tid + m * 128;
        uint u    = idx4 >> 6;        // 0..31
        uint c    = (idx4 & 63u) * 4; // 0,4..252
        uint gt   = t0 + u;
        if (gt < T) {
            float4 lv = *(device const float4 *)(lo + (size_t)gt * 256 + c);
            *(threadgroup half4 *)(&shL[u][c]) = half4(lv);
        } else {
            *(threadgroup half4 *)(&shL[u][c]) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> mm;

    auto tW      = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&shW[sg * 16][0], dextents<int32_t, 2>(64, 16));
    auto tL_base = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&shL[0][0], dextents<int32_t, 2>(256, 32));

    auto cMix = mm.template get_destination_cooperative_tensor<decltype(tW), decltype(tL_base), float>();
    #pragma unroll
    for (uint i = 0; i < cMix.get_capacity(); ++i) {
        if (cMix.is_valid_element(i)) cMix[i] = 0.0f;
    }

    for (uint h = 0; h < 4; h++) {
        auto cO = mm.template get_destination_cooperative_tensor<decltype(tW), decltype(tL_base), float>();
        #pragma unroll
        for (uint i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) cO[i] = 0.0f;
        }
        const uint row_base = h * 2048 + d0;
        for (uint k0 = 0; k0 < 256; k0 += 64) {
            #pragma unroll
            for (uint m = 0; m < 8; m++) {
                uint idx4 = tid + m * 128;
                uint r    = idx4 >> 4;        // 0..63
                uint c    = (idx4 & 15u) * 4; // 0,4..60
                char4 wv = *(device const char4 *)(w_up_q8 + (size_t)(row_base + r) * 256 + k0 + c);
                *(threadgroup half4 *)(&shW[r][c]) = half4(half(wv.x), half(wv.y), half(wv.z), half(wv.w));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sL = tL_base.slice((int)k0, 0);
            mm.run(tW, sL, cO);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint t = t0 + (uint)idx[0];
                uint d = d0 + sg * 16 + (uint)idx[1];
                if (t < T) {
                    float g = cO[i] * w_up_sc[h * 2048 + d];
                    cMix[i] += xn[((size_t)t * 4 + h) * 2048 + d] / (1.0f + exp(-g));
                }
            }
        }
    }

    #pragma unroll
    for (uint i = 0; i < cMix.get_capacity(); ++i) {
        if (cMix.is_valid_element(i)) {
            auto idx = cMix.get_multidimensional_index(i);
            uint t = t0 + (uint)idx[0];
            uint d = d0 + sg * 16 + (uint)idx[1];
            if (t < T) {
                float mv = cMix[i] * 0.25f;
                ane_cur[(size_t)d * T_stride + t] = half(mv);
                cur_f32[(size_t)t * 2048 + d]     = mv;
            }
        }
    }
}

// Metal 4.0 Hardware NAX Router logits (BM=64, BN=64, BK=32, 4 SGs = 128 threads, 8 KB shmem -> ~8x faster!)
kernel void router_logits_nax_kernel(
        device const float *cur_f32  [[buffer(0)]], // [T, 2048]
        device const float *w_router [[buffer(1)]], // [256, 2048]
        device float       *logits   [[buffer(2)]], // [T, 256]
        constant uint      &T        [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint e0 = tgid.x * 64;
    const uint t0 = tgid.y * 64;
    if (e0 >= 256 || t0 >= T) return;

    const uint sg   = tid >> 5;
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    threadgroup half shW[64][32];
    threadgroup half shX[64][32];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> mm;

    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&shW[sg_m * 32][0], dextents<int32_t, 2>(32, 32));
    auto tX = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&shX[sg_n * 32][0], dextents<int32_t, 2>(32, 32));
    auto cO = mm.template get_destination_cooperative_tensor<decltype(tW), decltype(tX), float>();
    #pragma unroll
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    for (uint k0 = 0; k0 < 2048; k0 += 32) {
        #pragma unroll
        for (uint m = 0; m < 4; m++) {
            uint idx4 = tid + m * 128;
            uint r    = idx4 >> 3;
            uint c    = (idx4 & 7u) * 4;
            uint ge   = e0 + r;
            uint gt   = t0 + r;
            float4 wv = *(device const float4 *)(w_router + (size_t)ge * 2048 + k0 + c);
            *(threadgroup half4 *)(&shW[r][c]) = half4(wv);
            if (gt < T) {
                float4 xv = *(device const float4 *)(cur_f32 + (size_t)gt * 2048 + k0 + c);
                *(threadgroup half4 *)(&shX[r][c]) = half4(xv);
            } else {
                *(threadgroup half4 *)(&shX[r][c]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tW, tX, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint t = t0 + sg_n * 32 + (uint)idx[0];
            uint e = e0 + sg_m * 32 + (uint)idx[1];
            if (t < T && e < 256) logits[(size_t)t * 256 + e] = cO[i];
        }
    }
}

// Metal 4.0 Hardware NAX Dec 7 MTP eh_proj (BM=64, BN=64, BK=32, 4 SGs = 128 threads, 8 KB shmem -> ~10x faster!)
kernel void mtp_eh_proj_f16_nax_kernel(
        device const float *eh_in    [[buffer(0)]], // [N_rows, 4096]
        device const half  *w_eh     [[buffer(1)]], // [2048, 4096]
        device float       *res_hc   [[buffer(2)]], // [N_rows, 2048]
        constant uint      &N_rows   [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint d0 = tgid.x * 64;
    const uint r0 = tgid.y * 64;
    if (d0 >= 2048 || r0 >= N_rows) return;

    const uint sg   = tid >> 5;
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    threadgroup half shW[64][32];
    threadgroup half shX[64][32];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<1>> mm;

    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&shW[sg_m * 32][0], dextents<int32_t, 2>(32, 32));
    auto tX = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&shX[sg_n * 32][0], dextents<int32_t, 2>(32, 32));
    auto cO = mm.template get_destination_cooperative_tensor<decltype(tW), decltype(tX), float>();
    #pragma unroll
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    for (uint k0 = 0; k0 < 4096; k0 += 32) {
        #pragma unroll
        for (uint m = 0; m < 4; m++) {
            uint idx4 = tid + m * 128;
            uint r    = idx4 >> 3;
            uint c    = (idx4 & 7u) * 4;
            uint gd   = d0 + r;
            uint gr   = r0 + r;
            *(threadgroup half4 *)(&shW[r][c]) = *(device const half4 *)(w_eh + (size_t)gd * 4096 + k0 + c);
            if (gr < N_rows) {
                float4 xv = *(device const float4 *)(eh_in + (size_t)gr * 4096 + k0 + c);
                *(threadgroup half4 *)(&shX[r][c]) = half4(xv);
            } else {
                *(threadgroup half4 *)(&shX[r][c]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tW, tX, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint row = r0 + sg_n * 32 + (uint)idx[0];
            uint d   = d0 + sg_m * 32 + (uint)idx[1];
            if (row < N_rows && d < 2048) res_hc[(size_t)row * 2048 + d] = cO[i];
        }
    }
}
#endif

// Parallel Router Pass 2: Softmax + exact deterministic top-8 per token (1 simdgroup per token!)
// Parallel 32-lane SIMD Top-8 Router Selection (0 TG-mem, 0 barriers, 8 simd_max iterations!)
kernel void router_topk_kernel(
        device const float *logits   [[buffer(0)]], // [T, 256]
        device int         *out_ids  [[buffer(1)]], // [T, 8]
        device float       *out_wts  [[buffer(2)]], // [T, 8]
        constant uint      &T        [[buffer(3)]],
        uint  tg_t                   [[threadgroup_position_in_grid]],
        uint  lane                   [[thread_index_in_simdgroup]]) {
    if (tg_t >= T) return;
    device const float *lg = logits + (size_t)tg_t * 256;

    float vals[8];
    float lmax = -1e30f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        float v = lg[j * 32u + lane];
        vals[j] = v;
        lmax = max(lmax, v);
    }
    float mx = simd_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        float p = exp(vals[j] - mx);
        vals[j] = p;
        lsum += p;
    }
    float inv_s = 1.0f / simd_sum(lsum);
    #pragma unroll
    for (uint j = 0; j < 8; ++j) vals[j] *= inv_s;

    int   best_i[8];
    float best_v[8];
    float top_sum = 0.0f;
    #pragma unroll
    for (uint r = 0; r < 8; ++r) {
        float lv = -1.0f;
        uint  li = 999u;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            if (vals[j] > lv) {
                lv = vals[j];
                li = j * 32u + lane;
            }
        }
        float gv = simd_max(lv);
        uint  gi = simd_min((lv == gv) ? li : 999u);
        if ((gi & 31u) == lane) {
            vals[gi >> 5] = -2.0f;
        }
        best_i[r] = (int)gi;
        best_v[r] = gv;
        top_sum += gv;
    }
    if (lane < 8u) {
        float inv_top = 1.0f / max(top_sum, 1e-12f);
        out_ids[(size_t)tg_t * 8 + lane] = best_i[lane];
        out_wts[(size_t)tg_t * 8 + lane] = best_v[lane] * inv_top;
    }
}
static inline half2 h8_1024_plus(ushort2 q) {
    return as_type<half2>(q | ushort2(0x6400u));
}
static inline short h8_lane_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
static inline short h8_lane_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }

// V6 Zero-Staging simdgroup_half8x8 x simdgroup_float8x8 mHC Down+Inject for T=2..15 (8-tok tile!)
kernel void hc_down_q8_h8_kernel(
        device const float *xn      [[buffer(0)]],
        device const char  *w_di_q8 [[buffer(1)]],
        device const float *w_di_sc [[buffer(2)]],
        device       float *lo_out  [[buffer(3)]],
        device       float *inj_out [[buffer(4)]],
        constant     uint  &T       [[buffer(5)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 16;
    constexpr half q_bias = 1024.0h + 128.0h;
    const short fm = h8_lane_fm(tiisg);
    const short fn = h8_lane_fn(tiisg);
    const int i01 = (int)tgpig.x * 8;
    const int i11 = (int)tgpig.y * 8;
    const int r0_in = min(i01 + (int)fm, 259);

    device const ushort *x = (device const ushort *)(w_di_q8 + (size_t)r0_in * 8192) + 2 * fn;
    device const float2 *y0 = (device const float2 *)(xn + (size_t)min(i11 + (int)fn + 0, (int)T - 1) * 8192 + 8 * (fm >> 1) + 2 * (fm & 1));
    device const float2 *y1 = (device const float2 *)(xn + (size_t)min(i11 + (int)fn + 1, (int)T - 1) * 8192 + 8 * (fm >> 1) + 2 * (fm & 1));

    simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (int ib = (int)sgitg; ib < 256; ib += NSG) {
        device const ushort *qs = x + ib * 16;
        ushort4 qc = ushort4(qs[0], qs[1], qs[2], qs[3]) ^ ushort4(0x8080u);
        float2 b00 = y0[ib * 16 + 0], b01 = y1[ib * 16 + 0];
        float2 b10 = y0[ib * 16 + 2], b11 = y1[ib * 16 + 2];
        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            const ushort2 w  = (s < 2) ? qc.xy : qc.zw;
            const ushort2 qq = (s & 1) ? (w >> 8) : w;
            const half2 h = h8_1024_plus(qq & 0x00FFu) - q_bias;
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;
            const float2 v0 = (s >= 2) ? b10 : b00;
            const float2 v1 = (s >= 2) ? b11 : b01;
            simdgroup_float8x8 mb;
            mb.thread_elements()[0] = (s & 1) ? v0.y : v0.x;
            mb.thread_elements()[1] = (s & 1) ? v1.y : v1.x;
            simdgroup_multiply_accumulate(mp, ma, mb, mp);
        }
    }
    threadgroup float red[NSG * 64];
    red[sgitg * 64 + 2 * tiisg + 0] = mp.thread_elements()[0];
    red[sgitg * 64 + 2 * tiisg + 1] = mp.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const short tid = sgitg * 32 + tiisg;
    if (tid < 64) {
        float sum = 0.0f;
        #pragma unroll
        for (short sg = 0; sg < NSG; ++sg) sum += red[sg * 64 + tid];
        const short l = tid / 2, e = tid % 2;
        const int r0 = i01 + h8_lane_fm(l);
        const int r1 = i11 + h8_lane_fn(l) + e;
        if (r0 < 260 && r1 < (int)T) {
            float v = sum * (w_di_sc[r0] * 0.25f);
            if (r0 < 256) lo_out[(size_t)r1 * 256 + r0] = v / (1.0f + exp(-v));
            else          inj_out[(size_t)r1 * 4 + (r0 - 256)] = v;
        }
    }
}

// V6 Zero-Staging simdgroup_half8x8 x simdgroup_float8x8 mHC Up+Mix for T=2..15 (writes BOTH ane_cur FP16 & cur_f32!)
kernel void hc_up_and_mix_q8_h8_kernel(
        device const float *xn       [[buffer(0)]],
        device const float *lo       [[buffer(1)]],
        device const char  *w_up_q8  [[buffer(2)]],
        device const float *w_up_sc  [[buffer(3)]],
        device       half  *ane_cur  [[buffer(4)]],
        device       float *cur_f32  [[buffer(5)]],
        constant     uint  &T        [[buffer(6)]],
        constant     uint  &T_stride [[buffer(7)]],
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr half q_bias = 1024.0h + 128.0h;
    const short fm = h8_lane_fm(tiisg);
    const short fn = h8_lane_fn(tiisg);
    const int d0  = (int)tgpig.x * 8;
    const int i11 = (int)tgpig.y * 8;
    const int d_in = min(d0 + (int)fm, 2047);

    device const float2 *yp0 = (device const float2 *)(lo + (size_t)min(i11 + (int)fn + 0, (int)T - 1) * 256 + 8 * (fm >> 1) + 2 * (fm & 1));
    device const float2 *yp1 = (device const float2 *)(lo + (size_t)min(i11 + (int)fn + 1, (int)T - 1) * 256 + 8 * (fm >> 1) + 2 * (fm & 1));
    float2 b0_a0 = yp0[sgitg * 16 + 0], b0_a1 = yp1[sgitg * 16 + 0];
    float2 b1_a0 = yp0[sgitg * 16 + 2], b1_a1 = yp1[sgitg * 16 + 2];
    float2 b0_b0 = yp0[(sgitg + 4) * 16 + 0], b0_b1 = yp1[(sgitg + 4) * 16 + 0];
    float2 b1_b0 = yp0[(sgitg + 4) * 16 + 2], b1_b1 = yp1[(sgitg + 4) * 16 + 2];

    threadgroup float red[NSG * 64];
    const short tid = sgitg * 32 + tiisg;
    const bool is_out = (tid < 64);
    const short out_l = is_out ? (tid / 2) : 0;
    const short out_e = is_out ? (tid % 2) : 0;
    const int out_d = d0 + h8_lane_fm(out_l);
    const int out_t = i11 + h8_lane_fn(out_l) + out_e;
    float mix = 0.0f;

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        device const ushort *x = (device const ushort *)(w_up_q8 + (size_t)(h * 2048 + d_in) * 256) + 2 * fn;
        simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
        #pragma unroll
        for (short b = 0; b < 2; ++b) {
            device const ushort *qs = x + (sgitg + b * 4) * 16;
            ushort4 qc = ushort4(qs[0], qs[1], qs[2], qs[3]) ^ ushort4(0x8080u);
            #pragma unroll
            for (short s = 0; s < 4; ++s) {
                const ushort2 w  = (s < 2) ? qc.xy : qc.zw;
                const ushort2 qq = (s & 1) ? (w >> 8) : w;
                const half2 hf = h8_1024_plus(qq & 0x00FFu) - q_bias;
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = hf.x;
                ma.thread_elements()[1] = hf.y;
                const float2 v0 = (b == 0) ? ((s >= 2) ? b1_a0 : b0_a0) : ((s >= 2) ? b1_b0 : b0_b0);
                const float2 v1 = (b == 0) ? ((s >= 2) ? b1_a1 : b0_a1) : ((s >= 2) ? b1_b1 : b0_b1);
                simdgroup_float8x8 mb;
                mb.thread_elements()[0] = (s & 1) ? v0.y : v0.x;
                mb.thread_elements()[1] = (s & 1) ? v1.y : v1.x;
                simdgroup_multiply_accumulate(mp, ma, mb, mp);
            }
        }
        red[sgitg * 64 + 2 * tiisg + 0] = mp.thread_elements()[0];
        red[sgitg * 64 + 2 * tiisg + 1] = mp.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_out && out_d < 2048 && out_t < (int)T) {
            float sum = red[0 * 64 + tid] + red[1 * 64 + tid] + red[2 * 64 + tid] + red[3 * 64 + tid];
            float g = sum * w_up_sc[h * 2048 + out_d];
            mix += xn[((size_t)out_t * 4 + h) * 2048 + out_d] / (1.0f + exp(-g));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (is_out && out_d < 2048 && out_t < (int)T) {
        float mv = mix * 0.25f;
        ane_cur[(size_t)out_d * T_stride + out_t] = half(mv);
        cur_f32[(size_t)out_t * 2048 + out_d]     = mv;
    }
}
)";

// Extra pipeline pointers stored cleanly via static map or fields -> let's hold in a small helper struct!
struct extra_psos {
    id<MTLComputePipelineState> pso_norm = nil;
    id<MTLComputePipelineState> pso_down_q8 = nil;
    id<MTLComputePipelineState> pso_up_q8 = nil;
    id<MTLComputePipelineState> pso_down_q8_h8 = nil;
    id<MTLComputePipelineState> pso_up_q8_h8 = nil;
    id<MTLComputePipelineState> pso_down_q8_mma = nil;
    id<MTLComputePipelineState> pso_up_q8_mma = nil;
    id<MTLComputePipelineState> pso_down_q8_nax = nil;
    id<MTLComputePipelineState> pso_up_q8_nax = nil;
    id<MTLComputePipelineState> pso_down_f16 = nil;
    id<MTLComputePipelineState> pso_up_f16 = nil;
    id<MTLComputePipelineState> pso_mtp_eh = nil;
    id<MTLComputePipelineState> pso_mtp_eh_mma = nil;
    id<MTLComputePipelineState> pso_mtp_eh_nax = nil;
    id<MTLComputePipelineState> pso_moe_combine = nil;
    id<MTLComputePipelineState> pso_ple_kv = nil;
    id<MTLComputePipelineState> pso_ple_kv_mma = nil;
    id<MTLComputePipelineState> pso_router_vec = nil;
    id<MTLComputePipelineState> pso_router_mma = nil;
    id<MTLComputePipelineState> pso_router_vec_f16 = nil;
    id<MTLComputePipelineState> pso_router_mma_f16 = nil;
    id<MTLComputePipelineState> pso_router_nax = nil;
    id<MTLComputePipelineState> pso_router_topk = nil;
};
// Immortal heap map so __cxa_finalize_ranges during exit() never destroys Metal PSOs while a worker thread is mid-layer.
static auto &g_extra_psos = *new std::unordered_map<const q4h_engine *, extra_psos>();

static inline float fp16_to_f32(uint16_t h) {
    __fp16 f;
    memcpy(&f, &h, 2);
    return (float)f;
}
static inline uint16_t f32_to_fp16(float v) {
    __fp16 f = (__fp16)v;
    uint16_t h;
    memcpy(&h, &f, 2);
    return h;
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

struct MoeArgsHost {
    uint64_t slab_off;
    uint64_t slot_bytes;
    uint64_t off_gate;
    uint64_t off_up;
    uint64_t off_down;
    uint32_t T;
    uint32_t n_active;
};

// Zero skips the shared event. Otherwise bound the event wait so a failed
// command buffer that never signals can still reach waitUntilCompleted.
static inline int q4h_event_window_us() {
    static const int window = [] {
        const char *e = getenv("Q4H_SPIN_US");
        return e ? atoi(e) : 0;
    }();
    return window;
}

// Only newly committed, predictably long GPU operations supply a positive
// hint. Keep the regular polling cadence near completion and for small jobs.
static inline int q4h_poll_lead_us() {
    static const int lead = [] {
        const char *s = getenv("Q4H_POLL_LEAD_US");
        if (!s) return 0;
        char *end = nullptr;
        long us = strtol(s, &end, 10);
        return end != s && !*end && us > 0 && us <= 500 ? int(us) : 0;
    }();
    return lead;
}

static inline void q4h_submit(q4h_engine *eng, id<MTLCommandBuffer> cb) {
    auto &trace = eng->verify_timing;
    if (!trace.active) { [cb commit]; return; }
    const double start = CFAbsoluteTimeGetCurrent();
    [cb commit];
    const double ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0;
    ++trace.submissions;
    trace.submit += ms;
    if (ms >= trace.max_submit) {
        trace.max_submit = ms;
        trace.max_submit_layer = trace.layer;
    }
}

static void m4_profile_wait_prefix(q4h_engine *eng, id<MTLCommandBuffer> cb, double start, double end);

static inline void q4h_wait_impl(q4h_engine *eng, id<MTLCommandBuffer> cb, uint64_t target, int sleep_hint_us) {
    auto timeout = [&]() {
        auto &trace = eng->verify_timing;
        if (!trace.active) { [cb waitUntilCompleted]; return; }
        // Metal host times use uptime in seconds, not the wall clock.
        const double start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
        [cb waitUntilCompleted];
        const double resume = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
        ++trace.fallbacks;
        trace.fallback += (resume - start) * 1000.0;
        // Sample only buffers that already required a blocking completion.
        // Their GPU interval can start before the host starts waiting.
        if (cb.status == MTLCommandBufferStatusCompleted) {
            const double begin = cb.GPUStartTime, end = cb.GPUEndTime;
            if (begin > 0 && end > begin) {
                const double ms = (end - begin) * 1000;
                ++trace.gpu_samples;
                trace.gpu_ms += ms;
                const int prior_samples = trace.timed_waits;
                trace.split_wait(start, resume, begin, end);
                if (begin > start && trace.timed_waits != prior_samples)
                    m4_profile_wait_prefix(eng, cb, start, std::min(resume, begin));
                if (ms >= trace.max_gpu) {
                    trace.max_gpu = ms;
                    trace.max_gpu_layer = trace.layer;
                }
            }
        }
    };
    const int spin_us = q4h_event_window_us();
    static const long poll_ns = [] {
        const char *p = getenv("Q4H_POLL_NS");
        return p ? atol(p) : 8000L;
    }();
    static const bool wait_event = [] {
        const char *e = getenv("Q4H_WAIT_EVENT");
        return e && atoi(e) == 1;
    }();
    if (spin_us > 0 && eng->spin_ev && target > 0) {
        if (eng->spin_ev.signaledValue >= target) return;
        if (wait_event) {
            if (@available(iOS 15.0, macOS 12.0, *)) {
                const uint64_t ms = (uint64_t(spin_us) + 999) / 1000;
                if (![eng->spin_ev waitUntilSignaledValue:target timeoutMS:ms]) {
                    timeout();
                }
                return;
            }
        }
        const double limit = (double)spin_us * 1e-6;
        const double t0 = CFAbsoluteTimeGetCurrent();
        if (sleep_hint_us > 0 && q4h_poll_lead_us()) {
            const long us = std::min({q4h_poll_lead_us(), sleep_hint_us, spin_us});
            const struct timespec initial = {0, us * 1000};
            nanosleep(&initial, nullptr);
            eng->delayed_polls.fetch_add(1, std::memory_order_relaxed);
        }
        while (eng->spin_ev.signaledValue < target) {
            if ((CFAbsoluteTimeGetCurrent() - t0) > limit) {
                timeout();
                return;
            }
            struct timespec ts = {0, poll_ns};
            nanosleep(&ts, nullptr);
        }
    } else {
        [cb waitUntilCompleted];
    }
}

static inline void q4h_wait_committed_fast(q4h_engine *eng, id<MTLCommandBuffer> cb, uint64_t target, int sleep_hint_us = -1) {
    auto &trace = eng->verify_timing;
    if (!trace.active) { q4h_wait_impl(eng, cb, target, sleep_hint_us); return; }
    const double start = CFAbsoluteTimeGetCurrent();
    q4h_wait_impl(eng, cb, target, sleep_hint_us);
    const double ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0;
    ++trace.waits;
    trace.wait += ms;
    if (ms >= trace.max_wait) {
        trace.max_wait = ms;
        trace.max_wait_layer = trace.layer;
    }
}

static inline uint64_t q4h_submit_for_wait(q4h_engine *eng, id<MTLCommandBuffer> cb, int sleep_hint_us) {
    uint64_t target = 0;
    if (q4h_event_window_us() > 0 && eng->spin_ev && sleep_hint_us != -2) {
        target = ++eng->spin_val;
        [cb encodeSignalEvent:eng->spin_ev value:target];
    }
    q4h_submit(eng, cb);
    return target;
}

static inline void q4h_commit_and_wait_fast(q4h_engine *eng, id<MTLCommandBuffer> cb, int sleep_hint_us = -1) {
    const auto target = q4h_submit_for_wait(eng, cb, sleep_hint_us);
    q4h_wait_committed_fast(eng, cb, target, sleep_hint_us);
}

static id<MTLBuffer> get_cached_ane_buf(q4h_engine *eng, const void *ptr, size_t min_bytes) {
    std::lock_guard<std::mutex> lk(eng->surf_buf_mu);
    auto it = eng->surf_buf_cache.find(ptr);
    if (it != eng->surf_buf_cache.end()) return it->second;
    size_t aligned = (min_bytes + 16383ULL) & ~16383ULL;
    id<MTLBuffer> b = [eng->dev newBufferWithBytesNoCopy:(void *)ptr length:aligned options:MTLResourceStorageModeShared deallocator:nil];
    if (b) eng->surf_buf_cache[ptr] = b;
    return b;
}

static void encode_gpu_shexp_decode(q4h_engine_t *eng, id<MTLComputeCommandEncoder> enc, int il, int T);
static void encode_gpu_combine_f32(q4h_engine_t *eng, id<MTLComputeCommandEncoder> enc, int T);
static void encode_gpu_shexp_pf(q4h_engine_t *eng, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> buf_x, size_t x_off,
                                id<MTLBuffer> buf_g, id<MTLBuffer> buf_u,
                                id<MTLBuffer> buf_act, id<MTLBuffer> buf_out,
                                int il, int T);
static void encode_gpu_combine_f32_pf(q4h_engine_t *eng, id<MTLComputeCommandEncoder> enc,
                                      id<MTLBuffer> buf_res, size_t off_res,
                                      id<MTLBuffer> buf_moe, size_t off_moe,
                                      id<MTLBuffer> buf_sh,
                                      id<MTLBuffer> buf_inj, size_t off_inj,
                                      int T);

extern "C" {

// Live all-resident expert preload progress & cooperative cancel flag for UI feedback.
static std::atomic<int>      g_q4h_preload_done_layers{0};
static std::atomic<int>      g_q4h_preload_total_layers{0};
static std::atomic<uint64_t> g_q4h_preload_bytes_loaded{0};
static std::atomic<uint64_t> g_q4h_preload_bytes_total{0};
static std::atomic<bool>     g_q4h_init_cancel{false};
static std::atomic<int>      g_q4h_init_kv_hint_mib{0};

extern "C" void q4h_get_preload_progress(int *out_done_layers, int *out_total_layers, double *out_bytes_loaded, double *out_bytes_total) {
    if (out_done_layers)  *out_done_layers  = g_q4h_preload_done_layers.load(std::memory_order_relaxed);
    if (out_total_layers) *out_total_layers = g_q4h_preload_total_layers.load(std::memory_order_relaxed);
    if (out_bytes_loaded) *out_bytes_loaded = (double)g_q4h_preload_bytes_loaded.load(std::memory_order_relaxed);
    if (out_bytes_total)  *out_bytes_total  = (double)g_q4h_preload_bytes_total.load(std::memory_order_relaxed);
}

extern "C" void q4h_set_init_cancel(bool cancel) {
    g_q4h_init_cancel.store(cancel, std::memory_order_release);
}

extern "C" void q4h_set_init_kv_hint_mib(int kv_mib) {
    g_q4h_init_kv_hint_mib.store(kv_mib > 0 ? kv_mib : 0, std::memory_order_release);
}

extern "C" bool q4h_get_model_mem_info(const q4h_engine_t *eng, double *out_experts_mib, double *out_dense_mib,
                                       bool *out_all_resident, bool *out_mmap_direct) {
    if (!eng) return false;
    if (out_experts_mib)  *out_experts_mib  = eng->experts_total_mib;
    if (out_dense_mib)    *out_dense_mib    = eng->dense_total_mib;
    if (out_all_resident) *out_all_resident = eng->all_experts_resident;
    if (out_mmap_direct)  *out_mmap_direct  = eng->mmap_direct_experts;
    return true;
}

q4h_engine_t *q4h_init(
        const char *gguf_path,
        const char *ple_path,
        const char *small_bin_path,
        const char *manifest_json_path,
        int         moe_cache_mib) {
    g_q4h_preload_done_layers.store(0, std::memory_order_relaxed);
    g_q4h_preload_total_layers.store(0, std::memory_order_relaxed);
    g_q4h_preload_bytes_loaded.store(0, std::memory_order_relaxed);
    g_q4h_preload_bytes_total.store(0, std::memory_order_relaxed);
    auto *eng = new q4h_engine();

    // 1. Open GGUF & PLE files (macOS M6 uses mmap+MADV_RANDOM for PLE + preloaded token_embd -> zero USB lock contention!)
    eng->gguf_fd = ::open(gguf_path, O_RDONLY);
    eng->ple_fd  = ::open(ple_path, O_RDONLY);
    if (eng->gguf_fd < 0 || eng->ple_fd < 0) {
        fprintf(stderr, "[q4h] FATAL: open gguf=%d ple=%d failed\n", eng->gguf_fd, eng->ple_fd);
        q4h_free(eng);
        return nullptr;
    }
    ::fcntl(eng->gguf_fd, F_RDAHEAD, 0);
    ::fcntl(eng->ple_fd,  F_RDAHEAD, 0);
#if TARGET_OS_IPHONE
    ::fcntl(eng->gguf_fd, F_NOCACHE, 1);
    ::fcntl(eng->ple_fd,  F_NOCACHE, 1);
#endif

    std::unordered_map<std::string, gguf_tensor_info> gmap, pmap, mmap_mtp;
    if (!parse_gguf_header(eng->gguf_fd, gmap, eng) || !parse_gguf_header(eng->ple_fd, pmap, nullptr)) {
        fprintf(stderr, "[q4h] FATAL: parse_gguf_header failed\n");
        q4h_free(eng);
        return nullptr;
    }
    const char *mtp_env = std::getenv("Q4H_MTP_GGUF");
    bool use_sep_mtp = false;
    if (mtp_env && mtp_env[0]) {
        eng->mtp_fd = ::open(mtp_env, O_RDONLY);
        if (eng->mtp_fd >= 0) {
            if (parse_gguf_header(eng->mtp_fd, mmap_mtp, nullptr) && mmap_mtp.count("blk.40.ffn_gate_exps.weight")) {
                use_sep_mtp = true;
                printf("[ANEMLL-FORGE Qwen4] Using Dec 7 refreshed blk.40 Routed MoE from: %s\n", mtp_env);
            } else {
                ::close(eng->mtp_fd);
                eng->mtp_fd = -1;
            }
        }
    }
    eng->gguf_path = gguf_path ? gguf_path : "";
    eng->mtp_path  = (use_sep_mtp && mtp_env) ? mtp_env : "";
    eng->gguf_tensors = std::move(gmap);
    eng->mtp_tensors  = std::move(mmap_mtp);
    // The file may be one the user chose (Q4H_MODEL_GGUF). Refuse what the engine cannot read: a missing tensor
    // would throw below, and token embeddings are read as BF16 rows whatever the file says.
    {
        auto has = [](const auto &tensors, const std::string &name, std::vector<int64_t> dims) {
            auto it = tensors.find(name);
            if (it != tensors.end() && it->second.dims.size() >= dims.size() &&
                std::equal(dims.begin(), dims.end(), it->second.dims.begin())) return true;
            fprintf(stderr, "[q4h] FATAL: not a Qwen4-35B-A3B target GGUF: %s is missing or has another shape\n", name.c_str());
            return false;
        };
        bool ok = has(eng->gguf_tensors, "token_embd.weight", {Q4_D});
        for (int il = 0; ok && il < Q4_N_LAYER; il++) {
            const auto &tensors = (il == 40 && use_sep_mtp) ? eng->mtp_tensors : eng->gguf_tensors;
            const std::string p = "blk." + std::to_string(il) + ".ffn_";
            ok = has(tensors, p + "gate_exps.weight", {Q4_D, Q4_FF, Q4_N_EXP}) &&
                 has(tensors, p + "up_exps.weight",   {Q4_D, Q4_FF, Q4_N_EXP}) &&
                 has(tensors, p + "down_exps.weight", {Q4_FF, Q4_D, Q4_N_EXP});
        }
        if (ok && eng->gguf_tensors.at("token_embd.weight").type != Q4_TYPE_BF16) {
            fprintf(stderr, "[q4h] FATAL: token_embd.weight has GGUF type %u; this engine reads only BF16 (type 30)\n",
                    eng->gguf_tensors.at("token_embd.weight").type);
            ok = false;
        }
        if (!ok) {
            q4h_free(eng);
            return nullptr;
        }
    }
    eng->tok_embd_info = eng->gguf_tensors.at("token_embd.weight");
    eng->ple_embd_info = pmap.at("per_layer_token_embd.weight");
    for (int il = 0; il < Q4_N_LAYER; il++) {
        auto &src_map = (il == 40 && use_sep_mtp) ? eng->mtp_tensors : eng->gguf_tensors;
        char kbuf[64];
        snprintf(kbuf, sizeof(kbuf), "blk.%d.ffn_gate_exps.weight", il);
        auto &tg = src_map.at(kbuf);
        snprintf(kbuf, sizeof(kbuf), "blk.%d.ffn_up_exps.weight", il);
        auto &tu = src_map.at(kbuf);
        snprintf(kbuf, sizeof(kbuf), "blk.%d.ffn_down_exps.weight", il);
        auto &td = src_map.at(kbuf);
        auto &L = eng->layers[il];
        L.gate_type = tg.type; L.gate_off = tg.file_off; L.gate_exp_bytes = q4_row_size(tg.type, Q4_D) * Q4_FF;
        L.up_type   = tu.type; L.up_off   = tu.file_off; L.up_exp_bytes   = q4_row_size(tu.type, Q4_D) * Q4_FF;
        L.down_type = td.type; L.down_off = td.file_off; L.down_exp_bytes = q4_row_size(td.type, Q4_FF) * Q4_D;
    }

    // 2. Verify standalone Qwen4 GPT-2 BPE tokenizer loaded from GGUF header
    if (eng->tok.vocab_size() <= 0) {
        fprintf(stderr, "[q4h] FATAL: standalone GGUF tokenizer load failed (0 tokens)\n");
        q4h_free(eng);
        return nullptr;
    }

    // 3. Parse small_weights_manifest.json & mmap small_weights.bin zero-copy
    // On iOS (or when QWEN4_COMPACT_SMALL=1/2), auto-build a compact 0-MB-dirty mmap cache:
    //   mode 1 (default iOS): router F32->F16 (-41 MiB) + HC Q8->Q4_1 (-124 MiB) = -165 MiB UBC saved!
    //   mode 2 (lossless):    router F32->F16 (-41 MiB) + HC stays Q8
    //   mode 0 (default Mac): raw small_weights.bin (487.4 MiB)
    int compact_small_mode = 0;
#if TARGET_OS_IPHONE
    compact_small_mode = 2; // Default iOS: lossless router F32->F16 (-41 MiB UBC, -3.1 ms/cyc) + exact HC Q8!
#endif
    if (const char *cs = getenv("QWEN4_COMPACT_SMALL")) {
        compact_small_mode = atoi(cs);
    }

    std::string active_small_bin  = small_bin_path;
    std::string active_small_json = manifest_json_path;

    if (compact_small_mode == 1 || compact_small_mode == 2) {
        std::string sbp(small_bin_path);
        size_t sl = sbp.find_last_of('/');
        std::string sdir = (sl != std::string::npos) ? sbp.substr(0, sl) : ".";
        const char *tag = (compact_small_mode == 1) ? "v1" : "v2";
        std::string c_bin  = sdir + "/small_weights_compact_" + tag + ".bin";
        std::string c_json = sdir + "/small_weights_compact_" + tag + ".json";
        struct stat cst{}, cjst{};
        bool have_compact = (::stat(c_bin.c_str(), &cst) == 0 && cst.st_size > 200LL * 1024 * 1024 &&
                             ::stat(c_json.c_str(), &cjst) == 0 && cjst.st_size > 1000);
        const char *ncm_env = getenv("Q4H_NO_CACHE_MUTATIONS");
        const bool no_cache_mut = (ncm_env && atoi(ncm_env) != 0);
        if (!have_compact && no_cache_mut) {
            printf("[ANEMLL-FORGE Qwen4] Q4H_NO_CACHE_MUTATIONS=1: skipping on-disk %s build (using read-only small_weights.bin)\n",
                   c_bin.c_str());
            fflush(stdout);
        } else if (!have_compact) {
            double tb0 = CFAbsoluteTimeGetCurrent();
            NSData *orig_jd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:manifest_json_path]];
            NSDictionary *orig_dict = orig_jd ? [NSJSONSerialization JSONObjectWithData:orig_jd options:0 error:nil] : nil;
            int orig_fd = ::open(small_bin_path, O_RDONLY);
            struct stat ost{};
            if (orig_dict && orig_fd >= 0 && ::fstat(orig_fd, &ost) == 0 && ost.st_size > 0) {
                void *orig_mm = ::mmap(nullptr, (size_t)ost.st_size, PROT_READ, MAP_PRIVATE, orig_fd, 0);
                if (orig_mm != MAP_FAILED) {
                    struct BuildJob {
                        std::string name;
                        uint64_t src_off, src_sc_off, src_nbytes;
                        uint64_t dst_off, dst_sc_off, dst_nbytes;
                        int rows, cols;
                        int kind; // 0=copy, 1=f32->f16, 2=q8->q41, 3=q8 copy+scales
                        NSArray *shape;
                        std::string dst_dtype;
                    };
                    NSArray<NSString *> *sortedKeys = [[orig_dict allKeys] sortedArrayUsingSelector:@selector(compare:)];
                    std::vector<BuildJob> jobs;
                    jobs.reserve(sortedKeys.count);
                    uint64_t cur_off = 0;
                    for (NSString *k in sortedKeys) {
                        NSDictionary *v = orig_dict[k];
                        BuildJob j{};
                        j.name = k.UTF8String;
                        j.src_off    = [v[@"offset"] unsignedLongLongValue];
                        j.src_sc_off = v[@"scale_offset"] ? [v[@"scale_offset"] unsignedLongLongValue] : 0;
                        j.src_nbytes = [v[@"nbytes"] unsignedLongLongValue];
                        j.shape      = v[@"shape"];
                        NSString *dt = v[@"dtype"];
                        bool is_router = (j.name.find(".ffn_gate_inp.weight") != std::string::npos);
                        bool is_hc_q8  = ([dt isEqualToString:@"q8"] &&
                                          (j.name.find(".hc_attn_") != std::string::npos ||
                                           j.name.find(".hc_ffn_") != std::string::npos));
                        cur_off = (cur_off + 63ULL) & ~63ULL;
                        j.dst_off = cur_off;
                        if (is_router && [dt isEqualToString:@"f32"]) {
                            j.kind = 1;
                            j.dst_dtype = "f16";
                            j.dst_nbytes = j.src_nbytes / 2;
                            cur_off += j.dst_nbytes;
                        } else if (compact_small_mode == 1 && is_hc_q8 && j.shape.count == 2) {
                            j.kind = 2;
                            j.rows = [j.shape[0] intValue];
                            j.cols = [j.shape[1] intValue];
                            j.dst_dtype = "q41";
                            j.dst_nbytes = (uint64_t)j.rows * (uint64_t)(j.cols / 32) * 20ULL;
                            cur_off += j.dst_nbytes;
                        } else if ([dt isEqualToString:@"q8"] && j.shape.count == 2) {
                            j.kind = 3;
                            j.rows = [j.shape[0] intValue];
                            j.cols = [j.shape[1] intValue];
                            j.dst_dtype = "q8";
                            j.dst_nbytes = j.src_nbytes;
                            cur_off += j.dst_nbytes;
                            cur_off = (cur_off + 63ULL) & ~63ULL;
                            j.dst_sc_off = cur_off;
                            cur_off += (uint64_t)j.rows * sizeof(float);
                        } else {
                            j.kind = 0;
                            j.dst_dtype = dt.UTF8String;
                            j.dst_nbytes = j.src_nbytes;
                            cur_off += j.dst_nbytes;
                        }
                        jobs.push_back(std::move(j));
                    }
                    uint64_t total_out = (cur_off + 16383ULL) & ~16383ULL;
                    std::string tmp_bin  = c_bin  + ".tmp";
                    std::string tmp_json = c_json + ".tmp";
                    int out_fd = ::open(tmp_bin.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
                    if (out_fd >= 0 && ::ftruncate(out_fd, (off_t)total_out) == 0) {
                        const uint8_t *src_base = (const uint8_t *)orig_mm;
                        __block bool write_ok = true;
                        dispatch_apply(jobs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
                            const BuildJob &j = jobs[idx];
                            auto pwrite_all = [&](const void *buf, size_t n, uint64_t off) -> bool {
                                const uint8_t *p = (const uint8_t *)buf;
                                size_t done = 0;
                                while (done < n) {
                                    ssize_t w = ::pwrite(out_fd, p + done, n - done, (off_t)(off + done));
                                    if (w <= 0) return false;
                                    done += (size_t)w;
                                }
                                return true;
                            };
                            if (j.kind == 0) {
                                if (!pwrite_all(src_base + j.src_off, (size_t)j.dst_nbytes, j.dst_off)) write_ok = false;
                            } else if (j.kind == 3) {
                                if (!pwrite_all(src_base + j.src_off, (size_t)j.dst_nbytes, j.dst_off)) write_ok = false;
                                if (!pwrite_all(src_base + j.src_sc_off, (size_t)j.rows * sizeof(float), j.dst_sc_off)) write_ok = false;
                            } else if (j.kind == 1) {
                                size_t n_el = (size_t)(j.src_nbytes / 4);
                                const float *sf = (const float *)(src_base + j.src_off);
                                std::vector<uint16_t> out16(n_el);
                                for (size_t i = 0; i < n_el; i++) out16[i] = f32_to_fp16(sf[i]);
                                if (!pwrite_all(out16.data(), out16.size() * 2, j.dst_off)) write_ok = false;
                            } else if (j.kind == 2) {
                                struct __attribute__((packed)) host_q4_1 {
                                    uint16_t d;
                                    uint16_t m;
                                    uint8_t  qs[16];
                                };
                                static_assert(sizeof(host_q4_1) == 20, "q4_1 block must be 20B");
                                const int nb = j.cols / 32;
                                const int8_t *sq = (const int8_t *)(src_base + j.src_off);
                                const float  *sc = (const float  *)(src_base + j.src_sc_off);
                                std::vector<host_q4_1> outb((size_t)j.rows * (size_t)nb);
                                for (int r = 0; r < j.rows; r++) {
                                    const float rsc = sc[r];
                                    const int8_t *rq = sq + (size_t)r * (size_t)j.cols;
                                    host_q4_1 *ob = outb.data() + (size_t)r * (size_t)nb;
                                    for (int ib = 0; ib < nb; ib++) {
                                        float vals[32];
                                        float wmin = 1e30f, wmax = -1e30f;
                                        const int8_t *gq = rq + ib * 32;
                                        for (int i = 0; i < 32; i++) {
                                            float v = (float)gq[i] * rsc;
                                            vals[i] = v;
                                            if (v < wmin) wmin = v;
                                            if (v > wmax) wmax = v;
                                        }
                                        float d = (wmax > wmin) ? ((wmax - wmin) / 15.0f) : 0.0f;
                                        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                                        ob[ib].d = f32_to_fp16(d);
                                        ob[ib].m = f32_to_fp16(wmin);
                                        for (int i = 0; i < 16; i++) {
                                            int q0 = (int)lrintf((vals[2 * i + 0] - wmin) * inv_d);
                                            int q1 = (int)lrintf((vals[2 * i + 1] - wmin) * inv_d);
                                            q0 = (q0 < 0) ? 0 : ((q0 > 15) ? 15 : q0);
                                            q1 = (q1 < 0) ? 0 : ((q1 > 15) ? 15 : q1);
                                            ob[ib].qs[i] = (uint8_t)(q0 | (q1 << 4));
                                        }
                                    }
                                }
                                if (!pwrite_all(outb.data(), outb.size() * sizeof(host_q4_1), j.dst_off)) write_ok = false;
                            }
                        });
                        ::close(out_fd);
                        if (write_ok) {
                            NSMutableDictionary *new_dict = [NSMutableDictionary dictionaryWithCapacity:jobs.size()];
                            for (const auto &j : jobs) {
                                NSMutableDictionary *entry = [NSMutableDictionary dictionary];
                                entry[@"offset"] = @(j.dst_off);
                                entry[@"nbytes"] = @(j.dst_nbytes);
                                entry[@"dtype"]  = [NSString stringWithUTF8String:j.dst_dtype.c_str()];
                                if (j.shape) entry[@"shape"] = j.shape;
                                if (j.dst_sc_off > 0) entry[@"scale_offset"] = @(j.dst_sc_off);
                                new_dict[[NSString stringWithUTF8String:j.name.c_str()]] = entry;
                            }
                            NSData *nd = [NSJSONSerialization dataWithJSONObject:new_dict options:0 error:nil];
                            if (nd && [nd writeToFile:[NSString stringWithUTF8String:tmp_json.c_str()] atomically:YES]) {
                                ::rename(tmp_bin.c_str(), c_bin.c_str());
                                ::rename(tmp_json.c_str(), c_json.c_str());
                                have_compact = true;
                                printf("[ANEMLL-FORGE Qwen4] Built %s (%.1f MiB vs %.1f MiB, saved %.1f MiB UBC) in %.2fs\n",
                                       c_bin.c_str(), total_out / (1024.0 * 1024.0),
                                       ost.st_size / (1024.0 * 1024.0),
                                       (ost.st_size - (double)total_out) / (1024.0 * 1024.0),
                                       CFAbsoluteTimeGetCurrent() - tb0);
                                fflush(stdout);
                            }
                        } else {
                            ::unlink(tmp_bin.c_str());
                        }
                    } else if (out_fd >= 0) {
                        ::close(out_fd);
                        ::unlink(tmp_bin.c_str());
                    }
                    ::munmap(orig_mm, (size_t)ost.st_size);
                }
                ::close(orig_fd);
            }
        }
        if (have_compact) {
            active_small_bin  = c_bin;
            active_small_json = c_json;
        }
    }

    NSData *jdata = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:active_small_json.c_str()]];
    NSDictionary *jdict = jdata ? [NSJSONSerialization JSONObjectWithData:jdata options:0 error:nil] : nil;
    if (!jdict) {
        fprintf(stderr, "[q4h] FATAL: manifest JSON load failed: %s\n", active_small_json.c_str());
        q4h_free(eng);
        return nullptr;
    }
    for (NSString *key in jdict) {
        NSDictionary *v = jdict[key];
        small_tensor_info si;
        si.offset = [v[@"offset"] unsignedLongLongValue];
        si.scale_offset = v[@"scale_offset"] ? [v[@"scale_offset"] unsignedLongLongValue] : 0;
        si.nbytes = [v[@"nbytes"] unsignedLongLongValue];
        NSString *dt = v[@"dtype"];
        si.dtype = [dt isEqualToString:@"q41"] ? 3 : ([dt isEqualToString:@"q8"] ? 2 : ([dt isEqualToString:@"f16"] ? 1 : 0));
        eng->small_map[key.UTF8String] = si;
    }

    eng->small_fd = ::open(active_small_bin.c_str(), O_RDONLY);
    struct stat st{};
    if (eng->small_fd < 0 || ::fstat(eng->small_fd, &st) != 0) {
        fprintf(stderr, "[q4h] FATAL: open %s failed\n", active_small_bin.c_str());
        q4h_free(eng);
        return nullptr;
    }
    eng->small_size = (size_t)st.st_size;
    size_t small_aligned = (eng->small_size + 16383) & ~16383ULL;
    // MAP_SHARED | PROT_READ: clean file-backed pages (0 MB dirty phys_footprint on iOS Metal NoCopy!)
    eng->small_mmap = ::mmap(nullptr, eng->small_size, PROT_READ, MAP_SHARED, eng->small_fd, 0);
    eng->small_mmap_len = eng->small_size;
    if (eng->small_mmap == MAP_FAILED) {
        eng->small_mmap = nullptr;
        fprintf(stderr, "[q4h] FATAL: mmap small_weights.bin failed\n");
        q4h_free(eng);
        return nullptr;
    }

    // Pre-cache all 41 layers' small_weights offsets (zero snprintf / unordered_map lookups in decode hot loop!)
    for (int il = 0; il < Q4_N_LAYER; il++) {
        char kn[64], kd[64], ku[64], fn[64], fd[64], fu[64], fr[64];
        snprintf(kn, sizeof(kn), "blk.%d.hc_attn_norm.weight", il);
        snprintf(kd, sizeof(kd), "blk.%d.hc_attn_down_inject.weight", il);
        snprintf(ku, sizeof(ku), "blk.%d.hc_attn_up.weight", il);
        snprintf(fn, sizeof(fn), "blk.%d.hc_ffn_norm.weight", il);
        snprintf(fd, sizeof(fd), "blk.%d.hc_ffn_down_inject.weight", il);
        snprintf(fu, sizeof(fu), "blk.%d.hc_ffn_up.weight", il);
        snprintf(fr, sizeof(fr), "blk.%d.ffn_gate_inp.weight", il);
        eng->layer_sm[il].attn_n = eng->small_map.at(kn);
        eng->layer_sm[il].attn_d = eng->small_map.at(kd);
        eng->layer_sm[il].attn_u = eng->small_map.at(ku);
        eng->layer_sm[il].ffn_n  = eng->small_map.at(fn);
        eng->layer_sm[il].ffn_d  = eng->small_map.at(fd);
        eng->layer_sm[il].ffn_u  = eng->small_map.at(fu);
        eng->layer_sm[il].router = eng->small_map.at(fr);
    }
    eng->head_n     = eng->small_map.at("output_hc_norm.weight");
    eng->head_d     = eng->small_map.at("output_hc_down.weight");
    eng->head_u     = eng->small_map.at("output_hc_up.weight");
    eng->mtp_head_n = eng->small_map.at("blk.40.nextn.hc_head_norm.weight");
    eng->mtp_head_d = eng->small_map.at("blk.40.nextn.hc_head_down.weight");
    eng->mtp_head_u = eng->small_map.at("blk.40.nextn.hc_head_up.weight");
    eng->decode_moe_q    = dispatch_queue_create("com.anemll.q4h.decode_moe", DISPATCH_QUEUE_SERIAL);
    eng->sem_moe_io_done = dispatch_semaphore_create(0);

    // 4. Metal 4 device, shaders & buffers
    eng->dev = MTLCreateSystemDefaultDevice();
    eng->queue = [eng->dev newCommandQueue];
    eng->moe_queue = [eng->dev newCommandQueue];
    eng->moe_ev = [eng->dev newSharedEvent];
    eng->moe_ev_val = 0;
    eng->spin_ev = [eng->dev newSharedEvent];
    eng->spin_val = 0;
    NSError *err = nil;
    id<MTLLibrary> lib = nil;
    bool hybrid_nax = false;
    const bool dev_has_nax = [eng->dev supportsFamily:(MTLGPUFamily)5002] && [eng->dev supportsFamily:(MTLGPUFamily)1010];
    if (dev_has_nax) {
        MTLCompileOptions *hopts = [MTLCompileOptions new];
        hopts.languageVersion = (MTLLanguageVersion)(4 << 16);
        hopts.preprocessorMacros = @{ @"Q4_HAS_TENSOR": @(1) };
        lib = [eng->dev newLibraryWithSource:kHybridMetalSource options:hopts error:&err];
        if (lib) {
            hybrid_nax = true;
        } else {
            fprintf(stderr, "[q4h] WARN Metal 4 NAX hybrid mHC compile failed (%s), falling back to Metal 3\n",
                    err ? err.localizedDescription.UTF8String : "");
        }
    }
    if (!lib) {
        lib = [eng->dev newLibraryWithSource:kHybridMetalSource options:nil error:&err];
    }
    if (!lib) {
        fprintf(stderr, "[q4h] FATAL: Metal shader compile failed: %s\n", err.localizedDescription.UTF8String);
        q4h_free(eng);
        return nullptr;
    }
    extra_psos ep;
    ep.pso_norm        = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_norm_and_down_q8"] error:&err];
    ep.pso_down_q8     = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_down_q8_kernel"] error:&err];
    ep.pso_up_q8       = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_up_and_mix_q8_kernel"] error:&err];
    ep.pso_down_q8_h8  = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_down_q8_h8_kernel"] error:&err];
    ep.pso_up_q8_h8    = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_up_and_mix_q8_h8_kernel"] error:&err];
    ep.pso_down_q8_mma = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_down_q8_mma_kernel"] error:&err];
    ep.pso_up_q8_mma   = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_up_and_mix_q8_mma_kernel"] error:&err];
    if (hybrid_nax) {
        ep.pso_down_q8_nax = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_down_q8_nax_kernel"] error:&err];
        ep.pso_up_q8_nax   = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_up_and_mix_q8_nax_kernel"] error:&err];
        ep.pso_router_nax  = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_logits_nax_kernel"] error:&err];
        ep.pso_mtp_eh_nax  = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mtp_eh_proj_f16_nax_kernel"] error:&err];
    }
    ep.pso_down_f16    = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_down_f16_kernel"] error:&err];
    ep.pso_up_f16      = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_up_and_mix_f16_kernel"] error:&err];
    ep.pso_mtp_eh      = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mtp_eh_proj_f16_kernel"] error:&err];
    ep.pso_mtp_eh_mma  = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mtp_eh_proj_f16_mma_kernel"] error:&err];
    ep.pso_moe_combine = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_combine_kernel"] error:&err];
    ep.pso_ple_kv      = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ple_kv_f16_kernel"] error:&err];
    ep.pso_ple_kv_mma  = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ple_kv_f16_mma_kernel"] error:&err];
    ep.pso_router_vec  = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_logits_vec_kernel"] error:&err];
    ep.pso_router_mma  = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_logits_mma_kernel"] error:&err];
    ep.pso_router_vec_f16 = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_logits_vec_f16_kernel"] error:&err];
    ep.pso_router_mma_f16 = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_logits_mma_f16_kernel"] error:&err];
    ep.pso_router_topk = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_topk_kernel"] error:&err];
    g_extra_psos[eng] = ep;
    eng->pso_hc_combine = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_combine_kernel"] error:&err];
    eng->pso_router     = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_top8_kernel"] error:&err];

    // Wrap small_weights.bin zero-copy into Metal (fallback to shared copy only if NoCopy unavailable)
    bool small_zc = false;
    eng->buf_small = [eng->dev newBufferWithBytesNoCopy:eng->small_mmap length:small_aligned options:MTLResourceStorageModeShared deallocator:nil];
    if (eng->buf_small) {
        small_zc = true;
    } else {
        eng->buf_small = [eng->dev newBufferWithBytes:eng->small_mmap length:eng->small_size options:MTLResourceStorageModeShared];
    }
    printf("[ANEMLL-FORGE Qwen4] small_weights.bin=%.1f MiB zero_copy=%d\n", eng->small_size / (1024.0 * 1024.0), (int)small_zc);
    fflush(stdout);
    eng->buf_res_hc     = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    eng->buf_cur_f32    = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_D * sizeof(float)      options:MTLResourceStorageModeShared];
    eng->buf_cur_f16    = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_D * sizeof(uint16_t)   options:MTLResourceStorageModeShared];
    eng->buf_inject     = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_HC * sizeof(float)     options:MTLResourceStorageModeShared];
    eng->buf_r_ids      = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_TOP_K * sizeof(int32_t) options:MTLResourceStorageModeShared];
    eng->buf_r_wts      = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_TOP_K * sizeof(float)   options:MTLResourceStorageModeShared];
    eng->buf_hc_scratch = [eng->dev newBufferWithLength:Q4_MAX_T * (Q4_HC_DIM + 260) * sizeof(float) options:MTLResourceStorageModeShared];
    eng->buf_mtp_eh_in  = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_HC * (2 * Q4_D) * sizeof(float) options:MTLResourceStorageModeShared];
    eng->buf_ple_emb    = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_D * sizeof(float)      options:MTLResourceStorageModeShared];
    eng->buf_ple_val    = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_D * sizeof(float)      options:MTLResourceStorageModeShared];
    eng->buf_ple_key    = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    eng->buf_router_logits = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_N_EXP * sizeof(float) options:MTLResourceStorageModeShared];

    eng->ple_emb_cur.resize(Q4_MAX_T * Q4_D, 0.0f);
    eng->ple_conv_hist.resize(9 * Q4_HC_DIM, 0.0f);
    eng->snap_ple_padded.resize((9 + Q4_VERIFY_ROWS) * Q4_HC_DIM, 0.0f);
    eng->saved_trunk_h.resize(Q4_MAX_T * Q4_HC_DIM, 0.0f);
    eng->pending_h.resize(Q4_HC_DIM, 0.0f);
    eng->saved_mtp_h.resize(Q4_HC_DIM, 0.0f);
    eng->ple_row_bytes = q4_row_size(eng->ple_embd_info.type, eng->ple_head_dim);

    // Zero-footprint read-only mmap(MADV_RANDOM) of PLE Engram file on BOTH macOS & iOS!
    // (Clean file-backed pages cost 0 MB dirty phys_footprint and eliminate 96 pread syscalls/cyc -> -2.2 ms/cyc!)
    {
        struct stat pst{};
        if (::fstat(eng->ple_fd, &pst) == 0 && pst.st_size > 0) {
            eng->ple_file_size = (size_t)pst.st_size;
            void *pm = ::mmap(nullptr, eng->ple_file_size, PROT_READ, MAP_SHARED, eng->ple_fd, 0);
            if (pm != MAP_FAILED) {
                ::madvise(pm, eng->ple_file_size, MADV_RANDOM);
                eng->ple_mmap = pm;
            }
        }
    }

#if !TARGET_OS_IPHONE
    // macOS: Preload BF16 token_embd.weight (~970 MiB, 1 single sequential read -> 0.002 ms lookup forever!)
    if (moe_cache_mib <= 0) {
        size_t n_vocab = (eng->tok_embd_info.dims.size() >= 2) ? (size_t)eng->tok_embd_info.dims[1] : 248320ULL;
        size_t n_el = n_vocab * Q4_D;
        eng->tok_embd_ram.resize(n_el);
        int tfd = ::open(gguf_path, O_RDONLY);
        int rfd = (tfd >= 0) ? tfd : eng->gguf_fd;
        uint8_t *dst = (uint8_t *)eng->tok_embd_ram.data();
        size_t want = n_el * 2, done = 0;
        while (done < want) {
            ssize_t r = ::pread(rfd, dst + done, want - done, (off_t)(eng->tok_embd_info.file_off + done));
            if (r <= 0) break;
            done += (size_t)r;
        }
        if (tfd >= 0) ::close(tfd);
    }
#endif

    // 5. Compile standalone Metal 4 Routed MoE kernels (ALL 8 IQ1/IQ2/IQ3/Q4_K quant types)
    {
        bool want_nax = [eng->dev supportsFamily:(MTLGPUFamily)5002] && [eng->dev supportsFamily:(MTLGPUFamily)1010];
        NSString *moeSrc = [NSString stringWithUTF8String:kQ4MoeMetalSource];
        id<MTLLibrary> moe_lib = nil;
        const char *grid = getenv("Q4H_MOE_FP_GRID");
        const int fp_grid_mode = grid ? atoi(grid) : 0;
        const bool fp_grid = (fp_grid_mode >= 1);
        const bool sign_xor = (fp_grid_mode >= 2);
        if (want_nax) {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = (MTLLanguageVersion)(4 << 16);
            NSMutableDictionary *macros = [NSMutableDictionary dictionaryWithObject:@1 forKey:@"Q4_HAS_TENSOR"];
            if (fp_grid)  macros[@"Q4_IQ_FP16"] = @1;
            if (sign_xor) macros[@"Q4_SIGN_XOR"] = @1;
            opts.preprocessorMacros = macros;
            moe_lib = [eng->dev newLibraryWithSource:moeSrc options:opts error:&err];
            if (!moe_lib && fp_grid) {
                fprintf(stderr, "[q4h] MoE FP16 grid unavailable: %s\n", err.localizedDescription.UTF8String);
                q4h_free(eng);
                return nullptr;
            }
            if (!moe_lib) {
                fprintf(stderr, "[q4h] WARN: Metal 4 NAX MoE compile failed (%s), falling back to Metal 3\n",
                        err ? err.localizedDescription.UTF8String : "");
                want_nax = false;
            }
        }
        if (!moe_lib && (fp_grid || sign_xor)) {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            NSMutableDictionary *macros = [NSMutableDictionary dictionary];
            if (fp_grid)  macros[@"Q4_IQ_FP16"] = @1;
            if (sign_xor) macros[@"Q4_SIGN_XOR"] = @1;
            opts.preprocessorMacros = macros;
            moe_lib = [eng->dev newLibraryWithSource:moeSrc options:opts error:&err];
        }
        if (!moe_lib) {
            moe_lib = [eng->dev newLibraryWithSource:moeSrc options:nil error:&err];
        }
        if (!moe_lib) {
            fprintf(stderr, "[q4h] FATAL: Standalone Metal MoE shader compile failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            q4h_free(eng);
            return nullptr;
        }
        eng->has_nax = want_nax;
        struct moe_type_entry { uint32_t tp; const char *tag; };
        const moe_type_entry entries[] = {
            { Q4_TYPE_Q4_K,    "q4_K"    },
            { Q4_TYPE_IQ4_XS,  "iq4_xs"  },
            { Q4_TYPE_Q3_K,    "q3_K"    },
            { Q4_TYPE_Q2_K,    "q2_K"    },
            { Q4_TYPE_IQ2_XXS, "iq2_xxs" },
            { Q4_TYPE_IQ2_XS,  "iq2_xs"  },
            { Q4_TYPE_IQ2_S,   "iq2_s"   },
            { Q4_TYPE_IQ3_XXS, "iq3_xxs" },
            { Q4_TYPE_IQ3_S,   "iq3_s"   },
            { Q4_TYPE_IQ1_S,   "iq1_s"   },
            { Q4_TYPE_IQ1_M,   "iq1_m"   },
        };
        eng->pso_moe_reduce8     = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:@"moe_reduce_8_kernel"] error:&err];
        eng->pso_moe_reduce8_f16 = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:@"moe_reduce_8_f16_kernel"] error:&err];
        if (id<MTLFunction> fn_grp = [moe_lib newFunctionWithName:@"moe_group_routes_gpu"]) {
            eng->pso_moe_group_gpu = [eng->dev newComputePipelineStateWithFunction:fn_grp error:nil];
        }
        if (id<MTLFunction> fn_grp4 = [moe_lib newFunctionWithName:@"moe_group_routes_gpu4"]) {
            eng->pso_moe_group_gpu4 = [eng->dev newComputePipelineStateWithFunction:fn_grp4 error:nil];
        }
        if (id<MTLFunction> fn_grp4f = [moe_lib newFunctionWithName:@"moe_group_routes_gpu4_f16"]) {
            eng->pso_moe_group_gpu4_f16 = [eng->dev newComputePipelineStateWithFunction:fn_grp4f error:nil];
        }
        if (id<MTLFunction> fn_rtg4f = [moe_lib newFunctionWithName:@"moe_router_topk_group_gpu4_f16"]) {
            eng->pso_moe_router_topk_group_gpu4_f16 = [eng->dev newComputePipelineStateWithFunction:fn_rtg4f error:nil];
        }
        if (id<MTLFunction> fn_rtgbm0 = [moe_lib newFunctionWithName:@"moe_router_topk_group_gpu4_bm_nof16"]) {
            eng->pso_moe_router_topk_group_gpu4_bm_nof16 = [eng->dev newComputePipelineStateWithFunction:fn_rtgbm0 error:nil];
        }
        if (id<MTLFunction> fn_rtgbm1 = [moe_lib newFunctionWithName:@"moe_router_topk_group_gpu4_bm_f16"]) {
            eng->pso_moe_router_topk_group_gpu4_bm_f16 = [eng->dev newComputePipelineStateWithFunction:fn_rtgbm1 error:nil];
        }
        const char *pack = getenv("Q4H_MOE_PACKED");
        if (eng->has_nax && (pack ? atoi(pack) != 0 : true)) {   // macOS NAX too: 4K resident prefill MoE 360 -> 264 ms on the M5 Max
            auto build = [&](NSString *name) -> id<MTLComputePipelineState> {
                auto fn = [moe_lib newFunctionWithName:name];
                return fn ? [eng->dev newComputePipelineStateWithFunction:fn error:nullptr] : nil;
            };
            eng->pso_moe_pack = build(@"moe_pack_routes");
            for (const auto &e : entries) {
                bool gate = false, down = false;
                for (int il = 0; il < 40; ++il) {
                    gate |= eng->layers[il].gate_type == e.tp;
                    down |= eng->layers[il].down_type == e.tp;
                }
                if (gate) eng->pso_moe_gu_packed[e.tp] = build([NSString stringWithFormat:@"moe_gu_packed_%s", e.tag]);
                if (down) eng->pso_moe_down_packed[e.tp] = build([NSString stringWithFormat:@"moe_down_packed_%s", e.tag]);
            }
        }
        for (const auto &e : entries) {
            NSString *n_gu        = [NSString stringWithFormat:@"moe_gu_%s",        e.tag];
            NSString *n_gu_grp    = [NSString stringWithFormat:@"moe_gu_grp_%s",    e.tag];
            NSString *n_gu_grp8   = [NSString stringWithFormat:@"moe_gu_grp8_%s",   e.tag];
            NSString *n_gu_mm     = [NSString stringWithFormat:@"moe_gu_mm_%s",     e.tag];
            NSString *n_down      = [NSString stringWithFormat:@"moe_down_%s",      e.tag];
            NSString *n_down_grp  = [NSString stringWithFormat:@"moe_down_grp_%s",  e.tag];
            NSString *n_down_grp8 = [NSString stringWithFormat:@"moe_down_grp8_%s", e.tag];
            NSString *n_down_mm   = [NSString stringWithFormat:@"moe_down_mm_%s",   e.tag];
            eng->pso_moe_gu[e.tp]        = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_gu]        error:&err];
            eng->pso_moe_gu_grp[e.tp]    = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_gu_grp]    error:&err];
            NSString *n_gu_grp_f16 = [NSString stringWithFormat:@"moe_gu_grp_f16_%s", e.tag];
            eng->pso_moe_gu_grp_f16[e.tp] = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_gu_grp_f16] error:nil];
            NSString *n_gu_grp_nr4 = [NSString stringWithFormat:@"moe_gu_grp_nr4_%s", e.tag];
            eng->pso_moe_gu_grp_nr4[e.tp] = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_gu_grp_nr4] error:nil];
            eng->pso_moe_gu_grp8[e.tp]   = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_gu_grp8]   error:&err];
            NSString *n_gu_grp8reg = [NSString stringWithFormat:@"moe_gu_grp8reg_%s", e.tag];
            eng->pso_moe_gu_grp8reg[e.tp] = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_gu_grp8reg] error:nil];
            eng->pso_moe_gu_mm[e.tp]     = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_gu_mm]     error:&err];
            eng->pso_moe_down[e.tp]      = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_down]      error:&err];
            NSString *n_down_grp_w64 = [NSString stringWithFormat:@"moe_down_grp_w64_%s", e.tag];
            NSString *n_down_grp_w64_fp = [NSString stringWithFormat:@"moe_down_grp_w64_fp_%s", e.tag];
            NSString *n_down_grp8_w64 = [NSString stringWithFormat:@"moe_down_grp8_w64_%s", e.tag];
            eng->pso_moe_down_grp[e.tp]  = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_down_grp]  error:&err];
            if (id<MTLFunction> fn_w64 = [moe_lib newFunctionWithName:n_down_grp_w64])
                eng->pso_moe_down_grp_w64[e.tp] = [eng->dev newComputePipelineStateWithFunction:fn_w64 error:nil];
            if (id<MTLFunction> fn_w64fp = [moe_lib newFunctionWithName:n_down_grp_w64_fp])
                eng->pso_moe_down_grp_w64_fp[e.tp] = [eng->dev newComputePipelineStateWithFunction:fn_w64fp error:nil];
            auto mk_moe_lr = [&](const char *fmt) -> id<MTLComputePipelineState> {
                NSString *nm = [NSString stringWithFormat:[NSString stringWithUTF8String:fmt], e.tag];
                id<MTLFunction> fn = [moe_lib newFunctionWithName:nm];
                return fn ? [eng->dev newComputePipelineStateWithFunction:fn error:nil] : nil;
            };
            eng->pso_moe_gu_t1_lowreg[e.tp]           = mk_moe_lr("moe_gu_t1_lowreg_%s");
            eng->pso_moe_gu_grp_lowreg[e.tp]          = mk_moe_lr("moe_gu_grp_lowreg_%s");
            eng->pso_moe_gu_grp_f16_lowreg[e.tp]      = mk_moe_lr("moe_gu_grp_f16_lowreg_%s");
            eng->pso_moe_gu_grp_nr4_lowreg[e.tp]      = mk_moe_lr("moe_gu_grp_nr4_lowreg_%s");
            eng->pso_moe_down_grp_lowreg[e.tp]        = mk_moe_lr("moe_down_grp_lowreg_%s");
            eng->pso_moe_down_grp_w64_lowreg[e.tp]    = mk_moe_lr("moe_down_grp_w64_lowreg_%s");
            eng->pso_moe_down_grp_w64_fp_lowreg[e.tp] = mk_moe_lr("moe_down_grp_w64_fp_lowreg_%s");
            eng->pso_moe_down_grp8[e.tp] = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_down_grp8] error:&err];
            if (id<MTLFunction> fn_d8w64 = [moe_lib newFunctionWithName:n_down_grp8_w64])
                eng->pso_moe_down_grp8_w64[e.tp] = [eng->dev newComputePipelineStateWithFunction:fn_d8w64 error:nil];
            eng->pso_moe_down_mm[e.tp]   = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_down_mm]   error:&err];
            if (eng->has_nax) {
                NSString *n_gu_nax   = [NSString stringWithFormat:@"moe_gu_nax_%s",   e.tag];
                NSString *n_down_nax = [NSString stringWithFormat:@"moe_down_nax_%s", e.tag];
                eng->pso_moe_gu_nax[e.tp]   = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_gu_nax]   error:&err];
                eng->pso_moe_down_nax[e.tp] = [eng->dev newComputePipelineStateWithFunction:[moe_lib newFunctionWithName:n_down_nax] error:&err];
                if (!eng->pso_moe_gu_nax[e.tp] || !eng->pso_moe_down_nax[e.tp]) eng->has_nax = false;
            }
            if (!eng->pso_moe_gu[e.tp] || !eng->pso_moe_gu_grp[e.tp] || !eng->pso_moe_gu_grp8[e.tp] || !eng->pso_moe_gu_mm[e.tp] ||
                !eng->pso_moe_down[e.tp] || !eng->pso_moe_down_grp[e.tp] || !eng->pso_moe_down_grp8[e.tp] || !eng->pso_moe_down_mm[e.tp] ||
                !eng->pso_moe_reduce8 || !eng->pso_moe_reduce8_f16) {
                fprintf(stderr, "[q4h] FATAL: MoE PSO build failed for %s: %s\n",
                        e.tag, err ? err.localizedDescription.UTF8String : "unknown");
                q4h_free(eng);
                return nullptr;
            }
        }
        int grid_projections = 0;
        for (int il = 0; il < Q4_N_LAYER; il++) {
            const auto &L = eng->layers[il];
            if (L.gate_type != L.up_type || L.gate_type >= 32 || L.down_type >= 32 ||
                !eng->pso_moe_gu[L.gate_type] || !eng->pso_moe_down[L.down_type]) {
                fprintf(stderr, "[q4h] FATAL: unsupported MoE quant types on blk.%d (gate=%u up=%u down=%u)\n",
                        il, L.gate_type, L.up_type, L.down_type);
                q4h_free(eng);
                return nullptr;
            }
            for (auto type : {L.gate_type, L.up_type, L.down_type})
                grid_projections += type == Q4_TYPE_IQ2_XXS || type == Q4_TYPE_IQ2_XS ||
                                    type == Q4_TYPE_IQ2_S || type == Q4_TYPE_IQ3_XXS || type == Q4_TYPE_IQ3_S;
        }
        if (fp_grid)
            printf("[q4h] MoE FP16 grid projections=%d/%d\n", grid_projections, 3 * Q4_N_LAYER);
    }

    // Compute exact 256B-aligned per-layer expert slot sizes (ZERO wasted padding!)
    size_t sum_1slot_all40 = 0;
    for (int il = 0; il < 40; il++) {
        auto &L = eng->layers[il];
        L.slot_off_gate = 0;
        L.slot_off_up   = (L.gate_exp_bytes + 255ULL) & ~255ULL;
        L.slot_off_down = L.slot_off_up + ((L.up_exp_bytes + 255ULL) & ~255ULL);
        L.slot_bytes    = L.slot_off_down + ((L.down_exp_bytes + 255ULL) & ~255ULL);
        L.slot_bytes    = (L.slot_bytes + 255ULL) & ~255ULL;
        sum_1slot_all40 += L.slot_bytes;
    }
    const size_t experts_bytes = (size_t)Q4_N_EXP * sum_1slot_all40;
    size_t dense_bytes = 0;
    for (const auto &kv : eng->gguf_tensors) {
        const std::string &name = kv.first;
        const auto &ti = kv.second;
        if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") continue;
        if (name.rfind("blk.40.", 0) == 0) continue;
        if (name.size() > 12 && name.compare(name.size() - 12, 12, "_exps.weight") == 0) continue;
        if (name != "output.weight" && name.rfind("blk.", 0) != 0) continue;
        if (ti.dims.empty()) continue;
        uint32_t K = (uint32_t)ti.dims[0];
        size_t N = 1;
        for (size_t d = 1; d < ti.dims.size(); d++) N *= (size_t)ti.dims[d];
        dense_bytes += q4_row_size(ti.type, K) * N;
    }
    eng->experts_total_mib = (double)experts_bytes / (1024.0 * 1024.0);
    eng->dense_total_mib   = (double)dense_bytes   / (1024.0 * 1024.0);

    int effective_cache_mib = moe_cache_mib;
    int slots_per_layer = (effective_cache_mib <= 0)
        ? Q4_N_EXP
        : std::max(32, std::min(Q4_N_EXP, (int)((size_t)effective_cache_mib * 1024ULL * 1024ULL / sum_1slot_all40)));
#if !TARGET_OS_IPHONE
    bool can_mmap_direct = (getenv("Q4H_MAC_PRELOAD_COPY") == nullptr);
    int spread_layer = -1;
    if (can_mmap_direct) {
        for (int il = 0; il < Q4_N_LAYER; il++) {
            const auto &L = eng->layers[il];
            if (!L.gate_exp_bytes || L.gate_exp_bytes != L.up_exp_bytes ||
                L.gate_type != L.up_type || !L.down_exp_bytes) {
                can_mmap_direct = false;
                break;
            }
            // One Metal view spans the three arrays of a layer. If the file stores them far apart, the views
            // overlap and add up to many times the file, which the GPU cannot hold: copy the experts instead.
            const uint64_t first = std::min({L.gate_off, L.up_off, L.down_off});
            const uint64_t last  = std::max({L.gate_off + (uint64_t)Q4_N_EXP * L.gate_exp_bytes,
                                             L.up_off   + (uint64_t)Q4_N_EXP * L.up_exp_bytes,
                                             L.down_off + (uint64_t)Q4_N_EXP * L.down_exp_bytes});
            if (last - first > 2ULL * Q4_N_EXP * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes)) {
                spread_layer = il;
                can_mmap_direct = false;
                break;
            }
        }
    }
    // Dynamic macOS resident / streaming budget calculation (handles larger custom GGUFs such as Q4_K-Routed-BF16
    // alongside IQ2_S without hardcoding 10240 MiB or a 4x RAM floor):
    //   - Contiguous zero-copy (can_mmap_direct): weights live in OS UBC with 0 MB duplicate copy, so promote to
    //     all-256 resident whenever experts + dense + base (~1 GiB) + KV fits inside Metal recommendedMaxWorkingSetSize
    //     (leaving >=1.25 GiB scratch headroom) and physical RAM (leaving >=6 GiB for macOS/apps).
    //   - Scattered layout (!can_mmap_direct): copying experts to anonymous RAM doubles peak memory, so require
    //     2*experts + dense + base + KV + 8 GiB <= physical RAM.
    //   - Streaming fallback: clamp anonymous SLRU budget if dense + KV would otherwise push over safe working set.
    {
        uint64_t memsize = 0; size_t msz = sizeof(memsize);
        const bool have_mem = (sysctlbyname("hw.memsize", &memsize, &msz, nullptr, 0) == 0 && memsize > 0);
        const uint64_t rec_ws = eng->dev ? (uint64_t)eng->dev.recommendedMaxWorkingSetSize : 0ULL;
        const int kv_hint_mib = g_q4h_init_kv_hint_mib.load(std::memory_order_acquire);
        const size_t kv_bytes = (size_t)(kv_hint_mib > 0 ? kv_hint_mib : 1073) * 1024ULL * 1024ULL;
        const size_t fixed_base_bytes = 1024ULL * 1024ULL * 1024ULL; // MTP (432 MiB) + small_weights (490 MiB) + GDN (88 MiB)
        const size_t metal_headroom   = 1280ULL * 1024ULL * 1024ULL; // 1.25 GiB Metal scratch/activation headroom
        // Measured on 32 GiB desktop macOS: kernel wired (~2.8 GiB) + compressed/active apps (~8.6 GiB) ~= 11.4 GiB.
        // Simultaneously wiring > (memsize - 12 GiB) of 41-layer mmap views in IOGPUCommandQueueSubmitCommandBuffers
        // evicts UBC pages mid-submit and thrashes synchronous disk faults. Keeps 32 GiB Macs safely <= 20 GiB
        // (IQ2_S / IQ3_S resident) while unlocking 48/64/128/256 GiB Macs for 100% resident Q4_K.
        const size_t os_headroom      = 12ULL * 1024ULL * 1024ULL * 1024ULL;
        const size_t total_ws         = experts_bytes + dense_bytes + fixed_base_bytes + kv_bytes;

        if (effective_cache_mib >= 10240 && slots_per_layer < Q4_N_EXP && have_mem) {
            const bool fits_ws = (rec_ws == 0) || (total_ws + metal_headroom <= rec_ws);
            bool promote = false;
            if (can_mmap_direct) {
                const bool fits_ram = (total_ws + os_headroom <= memsize);
                promote = fits_ws && fits_ram;
            } else {
                const size_t copy_need = 2ULL * experts_bytes + dense_bytes + fixed_base_bytes + kv_bytes +
                                         (8ULL * 1024ULL * 1024ULL * 1024ULL);
                promote = fits_ws && (copy_need <= memsize);
            }
            const double gi = 1024.0 * 1024.0 * 1024.0;
            if (promote) {
                slots_per_layer = Q4_N_EXP;
                printf("[ANEMLL-FORGE Qwen4 M6] Resident budget: experts=%.2f + dense=%.2f + base=%.2f + kv=%.2f = %.2f GiB "
                       "(recWS=%.2f, phys=%.1f, contig=%d) -> RESIDENT %s\n",
                       experts_bytes / gi, dense_bytes / gi, fixed_base_bytes / gi, kv_bytes / gi, total_ws / gi,
                       rec_ws / gi, memsize / gi, (int)can_mmap_direct,
                       can_mmap_direct ? "mmap_direct" : "ram_copy");
            } else {
                printf("[ANEMLL-FORGE Qwen4 M6] Resident budget: experts=%.2f + dense=%.2f + base=%.2f + kv=%.2f = %.2f GiB "
                       "(recWS=%.2f, phys=%.1f, contig=%d) -> ClassLRU streaming%s\n",
                       experts_bytes / gi, dense_bytes / gi, fixed_base_bytes / gi, kv_bytes / gi, total_ws / gi,
                       rec_ws / gi, memsize / gi, (int)can_mmap_direct,
                       (can_mmap_direct && kv_hint_mib > 1100) ? " (switch to KV8 or shorter ctx for resident)" : "");
            }
            fflush(stdout);
        }

        if (effective_cache_mib > 0 && slots_per_layer < Q4_N_EXP && have_mem) {
            size_t safe_total = (memsize > os_headroom) ? (size_t)(memsize - os_headroom) : 0;
            if (rec_ws > metal_headroom) safe_total = std::min(safe_total, (size_t)(rec_ws - metal_headroom));
            const size_t non_slru = dense_bytes + fixed_base_bytes + kv_bytes;
            if (safe_total > non_slru) {
                const int max_slru_mib = std::max(1280, (int)((safe_total - non_slru) / (1024ULL * 1024ULL)));
                if (effective_cache_mib > max_slru_mib) {
                    printf("[ANEMLL-FORGE Qwen4 M6] Clamping streaming SLRU %d -> %d MiB (dense=%.1f MiB + kv=%zu MiB)\n",
                           effective_cache_mib, max_slru_mib, eng->dense_total_mib, kv_bytes / (1024ULL * 1024ULL));
                    fflush(stdout);
                    effective_cache_mib = max_slru_mib;
                    slots_per_layer = std::max(32, std::min(Q4_N_EXP, (int)((size_t)effective_cache_mib * 1024ULL * 1024ULL / sum_1slot_all40)));
                }
            }
        }
    }
#endif
    eng->slru_slots_per_layer = slots_per_layer;

    // Empirical Zipf water-filling per-layer slot weights (from 9-bucket 1024-tok iPhone-A20-Pro sweep; mean=1.000).
    // Gives high-entropy layers (L00, L39, L14, L18, L02, L38) more slots and concentrated layers (L19, L20, L06, L15) fewer.
    static constexpr float kLayerSlotWeight[40] = {
        1.242f, 1.045f, 1.121f, 0.924f, 1.045f, 0.970f, 0.833f, 0.879f, 0.970f, 0.970f,
        0.909f, 0.970f, 1.076f, 1.076f, 1.152f, 0.864f, 0.939f, 1.061f, 1.106f, 0.667f,
        0.818f, 1.045f, 1.045f, 1.091f, 0.864f, 0.985f, 1.106f, 0.939f, 1.015f, 1.000f,
        0.970f, 0.864f, 0.894f, 1.015f, 1.015f, 1.061f, 1.091f, 1.076f, 1.121f, 1.167f
    };
    int layer_slots[40];
    if (slots_per_layer == Q4_N_EXP) {
        for (int il = 0; il < 40; il++) layer_slots[il] = Q4_N_EXP;
    } else {
        const size_t budget_bytes = (size_t)effective_cache_mib * 1024ULL * 1024ULL;
        const char *verify = getenv("Q4H_VERIFY_ROWS");
        const int floor_slots = q4h_slot_floor(verify ? atoi(verify) : 0, budget_bytes, sum_1slot_all40);
        if (floor_slots > 32)
            printf("[q4h] verification floor=%d slots per layer\n", floor_slots);
        const double f_base = (double)budget_bytes / (double)sum_1slot_all40;
        double target_f[40];
        size_t total_b = 0;
        for (int il = 0; il < 40; il++) {
            target_f[il] = f_base * (double)kLayerSlotWeight[il];
            int s = (int)llround(target_f[il]);
            s = std::max(floor_slots, std::min(Q4_N_EXP, s));
            layer_slots[il] = s;
            total_b += (size_t)s * eng->layers[il].slot_bytes;
        }
        // Trim 1 slot at a time from most-over-target layers if rounding exceeded exact byte budget
        while (total_b > budget_bytes) {
            int hi = -1;
            double best_ov = -1e9;
            for (int il = 0; il < 40; il++) {
                if (layer_slots[il] > floor_slots) {
                    double ov = (double)layer_slots[il] - target_f[il];
                    if (ov > best_ov) { best_ov = ov; hi = il; }
                }
            }
            if (hi < 0) break;
            layer_slots[hi]--;
            total_b -= eng->layers[hi].slot_bytes;
        }
        // Fill remaining budget up to exact byte cap (eliminates ~40-50 MiB integer truncation waste!)
        while (true) {
            int lo = -1;
            double best_def = -1e9;
            for (int il = 0; il < 40; il++) {
                if (layer_slots[il] < Q4_N_EXP && total_b + eng->layers[il].slot_bytes <= budget_bytes) {
                    double def = target_f[il] - (double)layer_slots[il];
                    if (def > best_def) { best_def = def; lo = il; }
                }
            }
            if (lo < 0) break;
            layer_slots[lo]++;
            total_b += eng->layers[lo].slot_bytes;
        }
        if (const char *v = getenv("Q4H_DIVERSE_SLOTS")) {
            const int target = !strcmp(v,"144") ? 144 : !strcmp(v,"160") ? 160 : !strcmp(v,"192") ? 192 : 0;
            if (q4h_diverse_layout(eng->layers, layer_slots, target, budget_bytes, floor_slots))
                eng->diverse_slots = target;
        }
    }
    // On macOS, when all 256/256 experts fit, use true zero-copy mmap(PROT_READ, MAP_SHARED)
    // Metal views directly over the GGUF + MTP files instead of copying 10 GB into posix_memalign:
    //   - 0 MB dirty anonymous expert RAM (eliminates 20 GB UBC + anonymous double-buffering!)
    //   - Instant boot (~0.2s when warm in OS UBC; ~3s sequential warm-up when cold)
    //   - Cached pages persist in macOS Unified Buffer Cache across app restarts!
    // NOTE: Kept strictly macOS-only: iPadOS aggressively purges clean file-backed UBC pages
    // (~26% wired), causing 8.5 s/cyc GPU page-fault stalls (0.62 t/s vs 68 t/s with ClassLRU).
    bool use_mmap_direct = false;
#if !TARGET_OS_IPHONE
    if (slots_per_layer == Q4_N_EXP) {
        use_mmap_direct = can_mmap_direct;
        if (!use_mmap_direct && spread_layer >= 0) {
            printf("[ANEMLL-FORGE Qwen4 M6] experts of layer %d are spread over the file: copying all experts to RAM\n", spread_layer);
        }
    }
#endif

    const char *mtp_direct = getenv("Q4H_MTP_DIRECT");
    int default_mtp_slots = MTP_SLRU_SLOTS;
#if !TARGET_OS_IPHONE
    {
        uint64_t memsize = 0; size_t msz = sizeof(memsize);
        if (sysctlbyname("hw.memsize", &memsize, &msz, nullptr, 0) == 0 && memsize > 0 && memsize < (12ULL << 30)) {
            default_mtp_slots = 96; // 8 GB macOS (e.g., MacBook Neo A18 Pro): 162 MiB vs 453 MiB avoids XNU swap cliff
        }
    }
#endif
    int mtp_slots = (slots_per_layer == Q4_N_EXP || (mtp_direct && atoi(mtp_direct) == 2)) ? Q4_N_EXP : default_mtp_slots;
    if (const char *ms = getenv("Q4H_MTP_SLOTS")) {
        int v = atoi(ms);
        if (v >= 32 && v <= Q4_N_EXP) mtp_slots = v;
    }

    if (use_mmap_direct) {
        for (int il = 0; il < 40; il++) {
            eng->layers[il].slab_byte_off = 0;
            eng->layer_lru[il].init(Q4_N_EXP);
        }
        eng->layers[40].slot_off_gate = MTP_SLOT_OFF_GATE;
        eng->layers[40].slot_off_up   = MTP_SLOT_OFF_UP;
        eng->layers[40].slot_off_down = MTP_SLOT_OFF_DOWN;
        eng->layers[40].slot_bytes    = MTP_SLOT_BYTES;
        eng->layers[40].slab_byte_off = 0;
        eng->layer_lru[40].init(Q4_N_EXP);
        eng->slru_mem = nullptr;
        eng->slru_bytes = 0;
        eng->buf_slru = nil;
        eng->mtp_slru_mem = nullptr;
        eng->mtp_slru_bytes = 0;
        eng->buf_mtp_slru = nil;
        eng->all_experts_resident = true;
        eng->mmap_direct_experts = true;
        printf("[ANEMLL-FORGE Qwen4 M6] Zero-copy mmap MoE enabled (41x256 experts direct from GGUF, 0 MB dirty RAM, OS UBC cached!)\n");
        fflush(stdout);
    } else {
        size_t cur_slab_off = 0;
        for (int il = 0; il < 40; il++) {
            auto &L = eng->layers[il];
            L.slab_byte_off = cur_slab_off;
            cur_slab_off += (size_t)layer_slots[il] * L.slot_bytes;
            cur_slab_off = (cur_slab_off + 255ULL) & ~255ULL;
            eng->layer_lru[il].init(layer_slots[il]);
        }
        eng->slru_bytes = (cur_slab_off + 16383ULL) & ~16383ULL;
        if (::posix_memalign(&eng->slru_mem, 16384, eng->slru_bytes) != 0 || !eng->slru_mem) {
            fprintf(stderr, "[q4h] FATAL: posix_memalign SLRU (%zu B) failed\n", eng->slru_bytes);
            q4h_free(eng);
            return nullptr;
        }
        eng->buf_slru = [eng->dev newBufferWithBytesNoCopy:eng->slru_mem length:eng->slru_bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!eng->buf_slru) {
            fprintf(stderr, "[q4h] FATAL: Metal zero-copy buffer(SLRU, %zu B) failed\n", eng->slru_bytes);
            q4h_free(eng);
            return nullptr;
        }

        // Dedicated blk.40 MTP Q4_K slab (zero-copy Metal buffer, runtime-tunable via Q4H_MTP_SLOTS).
        // When full-resident mode is active (slots_per_layer == Q4_N_EXP), allocate all 256 MTP slots
        // so the 41-layer resident preload never overruns mtp_slru_mem.
        eng->layers[40].slot_off_gate = MTP_SLOT_OFF_GATE;
        eng->layers[40].slot_off_up   = MTP_SLOT_OFF_UP;
        eng->layers[40].slot_off_down = MTP_SLOT_OFF_DOWN;
        eng->layers[40].slot_bytes    = MTP_SLOT_BYTES;
        eng->layers[40].slab_byte_off = 0;
        eng->mtp_slru_bytes = ((size_t)mtp_slots * MTP_SLOT_BYTES + 16383ULL) & ~16383ULL;
        if (::posix_memalign(&eng->mtp_slru_mem, 16384, eng->mtp_slru_bytes) != 0 || !eng->mtp_slru_mem) {
            fprintf(stderr, "[q4h] FATAL: posix_memalign MTP SLRU (%zu B) failed\n", eng->mtp_slru_bytes);
            q4h_free(eng);
            return nullptr;
        }
        eng->buf_mtp_slru = [eng->dev newBufferWithBytesNoCopy:eng->mtp_slru_mem length:eng->mtp_slru_bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!eng->buf_mtp_slru) {
            fprintf(stderr, "[q4h] FATAL: Metal zero-copy buffer(MTP SLRU, %zu B) failed\n", eng->mtp_slru_bytes);
            q4h_free(eng);
            return nullptr;
        }
        eng->layer_lru[40].init(mtp_slots);
    }

    // Standalone Metal 4 MoE scratch & output buffers (2x grp halves for overlapped HITs || SSD || MISSes!)
    eng->buf_moe_act       = [eng->dev newBufferWithLength:(size_t)Q4_MAX_T * Q4_TOP_K * Q4_FF * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    eng->buf_moe_down_tmp  = [eng->dev newBufferWithLength:(size_t)Q4_MAX_T * Q4_TOP_K * Q4_D * sizeof(float)  options:MTLResourceStorageModeShared];
    eng->buf_moe_out       = [eng->dev newBufferWithLength:(size_t)Q4_MAX_T * Q4_D * sizeof(float)             options:MTLResourceStorageModeShared];
    eng->buf_moe_slot_ids  = [eng->dev newBufferWithLength:(size_t)Q4_MAX_T * Q4_TOP_K * sizeof(int32_t)      options:MTLResourceStorageModeShared];
    eng->buf_moe_grp_slots = [eng->dev newBufferWithLength:2ULL * (size_t)(Q4_N_EXP + Q4_MAX_T * Q4_TOP_K) * sizeof(int32_t)     options:MTLResourceStorageModeShared];
    eng->buf_moe_grp_offs  = [eng->dev newBufferWithLength:2ULL * (size_t)(Q4_N_EXP + Q4_MAX_T * Q4_TOP_K + 1) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    eng->buf_moe_grp_tk    = [eng->dev newBufferWithLength:2ULL * (size_t)Q4_MAX_T * Q4_TOP_K * sizeof(uint32_t)     options:MTLResourceStorageModeShared];

    // M6 mlp-in-ram preload (only used if explicit Q4H_MAC_PRELOAD_COPY=1; uses F_NOCACHE to avoid 20 GB double-buffering)
    g_q4h_preload_done_layers.store(0, std::memory_order_relaxed);
    g_q4h_preload_total_layers.store(0, std::memory_order_relaxed);
    g_q4h_preload_bytes_loaded.store(0, std::memory_order_relaxed);
    g_q4h_preload_bytes_total.store(0, std::memory_order_relaxed);
    if (slots_per_layer == Q4_N_EXP && !use_mmap_direct) {
        double tp0 = CFAbsoluteTimeGetCurrent();
        g_q4h_preload_bytes_total.store((uint64_t)(eng->slru_bytes + eng->mtp_slru_bytes), std::memory_order_relaxed);
        g_q4h_preload_total_layers.store(41, std::memory_order_release);
        int seq_fd = ::open(gguf_path, O_RDONLY);
        if (seq_fd >= 0) ::fcntl(seq_fd, F_NOCACHE, 1);
        int read_fd = (seq_fd >= 0) ? seq_fd : eng->gguf_fd;
        int mtp_read_fd = (eng->mtp_fd >= 0) ? eng->mtp_fd : read_fd;
        auto pread_all = [](int fd, void *dst, size_t nbytes, off_t off) {
            uint8_t *p = (uint8_t *)dst;
            size_t done = 0;
            while (done < nbytes) {
                if (g_q4h_init_cancel.load(std::memory_order_relaxed)) break;
                ssize_t r = ::pread(fd, p + done, nbytes - done, off + (off_t)done);
                if (r <= 0) break;
                done += (size_t)r;
            }
        };
        dispatch_apply(41, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t il) {
            if (g_q4h_init_cancel.load(std::memory_order_relaxed)) return;
            const auto &L = eng->layers[il];
            const bool is_mtp = (il == 40);
            int fd_use = is_mtp ? mtp_read_fd : read_fd;
            uint8_t *slab_mem = (is_mtp ? (uint8_t *)eng->mtp_slru_mem : (uint8_t *)eng->slru_mem) + L.slab_byte_off;
            std::vector<uint8_t> tmp(std::max({L.gate_exp_bytes, L.up_exp_bytes, L.down_exp_bytes}) * Q4_N_EXP);
            auto load_scatter = [&](uint64_t file_off, size_t exp_bytes, size_t slot_off) {
                if (g_q4h_init_cancel.load(std::memory_order_relaxed)) return;
                pread_all(fd_use, tmp.data(), exp_bytes * Q4_N_EXP, (off_t)file_off);
                for (int e = 0; e < Q4_N_EXP; e++) {
                    memcpy(slab_mem + (size_t)e * L.slot_bytes + slot_off, tmp.data() + (size_t)e * exp_bytes, exp_bytes);
                }
                g_q4h_preload_bytes_loaded.fetch_add((uint64_t)(exp_bytes * Q4_N_EXP), std::memory_order_relaxed);
            };
            load_scatter(L.gate_off, L.gate_exp_bytes, L.slot_off_gate);
            load_scatter(L.up_off,   L.up_exp_bytes,   L.slot_off_up);
            load_scatter(L.down_off, L.down_exp_bytes, L.slot_off_down);
            g_q4h_preload_done_layers.fetch_add(1, std::memory_order_relaxed);
        });
        if (seq_fd >= 0) ::close(seq_fd);
        if (g_q4h_init_cancel.load(std::memory_order_relaxed)) {
            printf("[ANEMLL-FORGE Qwen4] Init cancelled during preload.\n");
            q4h_free(eng);
            return nullptr;
        }
        eng->all_experts_resident = true;
        printf("[ANEMLL-FORGE Qwen4 M6] Preloaded ALL 41x256 experts into UMA Metal RAM (%.1f MiB) in %.2fs (ZERO SSD misses!)\n",
               (eng->slru_bytes + eng->mtp_slru_bytes) / (1024.0 * 1024.0),
               CFAbsoluteTimeGetCurrent() - tp0);
    }
    if (g_q4h_init_cancel.load(std::memory_order_relaxed)) {
        q4h_free(eng);
        return nullptr;
    }

    int total_slots = 0, min_sl = Q4_N_EXP, max_sl = 0;
    for (int il = 0; il < 40; il++) {
        int s = eng->layer_lru[il].n_slots;
        total_slots += s;
        if (s < min_sl) min_sl = s;
        if (s > max_sl) max_sl = s;
    }
    if (eng->diverse_slots)
        printf("[q4h] diverse cache slots=%d layers=0,14,39 min=%d total=%d bytes=%zu\n",
               eng->diverse_slots, min_sl, total_slots, eng->slru_bytes);
    // Parallel 8-thread UBC warm of small_weights.bin (490 MiB) so mHC/Router never page-fault in IOGPU!
    if (eng->buf_small && eng->buf_small.length > 0) {
        const uint8_t *sp = (const uint8_t *)eng->buf_small.contents;
        const size_t slen = eng->buf_small.length;
        std::atomic<uint64_t> sink{0};
        std::atomic<uint64_t> *sink_p = &sink;
        dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            uint64_t acc = 0;
            for (size_t off = w * 16384; off < slen; off += 8 * 16384) acc += sp[off];
            sink_p->fetch_add(acc, std::memory_order_relaxed);
        });
    }
    printf("[ANEMLL-FORGE Qwen4] Initialized Hybrid Engine: ClassLRU=%d..%d/layer (%d total, %.1f MiB exact-slab, HL=128 water-fill) + %d MTP-Q4K (%.1f MiB) | small=%.1f MiB | PLE=%u heads\n",
           min_sl, max_sl, total_slots, eng->slru_bytes / (1024.0 * 1024.0),
           mtp_slots, eng->mtp_slru_bytes / (1024.0 * 1024.0),
           eng->small_size / (1024.0 * 1024.0), eng->ple_n_heads);
    fflush(stdout);
    return eng;
}

static void gpu_head_free_for(q4h_engine_t *eng);

void q4h_free(q4h_engine_t *eng) {
    if (!eng) return;
    gpu_head_free_for(eng);
    q4h_m4_free(eng);
    if (eng->pending_moe_cb) {
        [eng->pending_moe_cb waitUntilCompleted];
        eng->pending_moe_cb = nil;
    }
    g_extra_psos.erase(eng);
    eng->buf_mtp_slru = nil;
    eng->buf_slru     = nil;
    eng->buf_small    = nil;
    eng->surf_buf_cache.clear();
    if (eng->mtp_slru_mem) ::free(eng->mtp_slru_mem);
    if (eng->slru_mem) {
        if (eng->slru_bytes) ::munlock(eng->slru_mem, eng->slru_bytes);
        ::free(eng->slru_mem);
    }
    if (eng->small_mmap) ::munmap(eng->small_mmap, eng->small_mmap_len > 0 ? eng->small_mmap_len : eng->small_size);
    if (eng->ple_mmap) ::munmap(eng->ple_mmap, eng->ple_file_size);
    if (eng->small_fd >= 0) ::close(eng->small_fd);
    if (eng->gguf_fd >= 0) ::close(eng->gguf_fd);
    if (eng->ple_fd >= 0) ::close(eng->ple_fd);
    if (eng->mtp_fd >= 0) ::close(eng->mtp_fd);
    delete eng;
}

static void q4h_ensure_mrope_buf(q4h_engine_t *eng, int min_cap) {
    if (!eng || !eng->dev) return;
    int need = std::max(min_cap, 4096);
    if (eng->buf_mrope_pos && eng->mrope_pos_cap >= need) return;
    int new_cap = std::max(need, eng->mrope_pos_cap > 0 ? eng->mrope_pos_cap * 2 : 32768);
    id<MTLBuffer> nb = [eng->dev newBufferWithLength:(size_t)new_cap * 4u * sizeof(uint32_t)
                                            options:MTLResourceStorageModeShared];
    uint32_t *dst = (uint32_t *)nb.contents;
    int old_cap = eng->mrope_pos_cap;
    if (eng->buf_mrope_pos && old_cap > 0) {
        memcpy(dst, eng->buf_mrope_pos.contents, (size_t)old_cap * 4u * sizeof(uint32_t));
    }
    for (int p = old_cap; p < new_cap; ++p) {
        uint32_t v = (uint32_t)std::max(0, p + eng->mrope_delta);
        dst[p * 4 + 0] = v;
        dst[p * 4 + 1] = v;
        dst[p * 4 + 2] = v;
        dst[p * 4 + 3] = 0u;
    }
    eng->buf_mrope_pos = nb;
    eng->mrope_pos_cap = new_cap;
}

static inline const float *q4h_find_vision_emb(const q4h_engine_t *eng, int cur_pos) {
    if (!eng || eng->vision_spans.empty()) return nullptr;
    for (const auto &sp : eng->vision_spans) {
        if (cur_pos >= sp.token_start && cur_pos < sp.token_start + sp.token_count) {
            return sp.emb_f32.data() + (size_t)(cur_pos - sp.token_start) * Q4_D;
        }
    }
    return nullptr;
}

static void q4h_update_mrope_range(q4h_engine_t *eng, int pos_start, int T) {
    if (!eng || T <= 0) return;
    q4h_ensure_mrope_buf(eng, pos_start + T + 64);
    uint32_t *dst = (uint32_t *)eng->buf_mrope_pos.contents;
    const bool has_spans = !eng->vision_spans.empty();
    for (int t = 0; t < T; ++t) {
        int p = pos_start + t;
        bool hit = false;
        if (has_spans) {
            for (auto &sp : eng->vision_spans) {
                if (p >= sp.token_start && p < sp.token_start + sp.token_count) {
                    int k = p - sp.token_start;
                    int gw = sp.grid_w > 0 ? sp.grid_w : sp.token_count;
                    int gh = sp.grid_h > 0 ? sp.grid_h : 1;
                    if (sp.mrope_base < 0) {
                        sp.mrope_base = std::max(0, sp.token_start + eng->mrope_delta);
                    }
                    uint32_t base = (uint32_t)sp.mrope_base;
                    dst[p * 4 + 0] = base;
                    dst[p * 4 + 1] = base + (uint32_t)(k / gw);
                    dst[p * 4 + 2] = base + (uint32_t)(k % gw);
                    dst[p * 4 + 3] = 0u;
                    if (k + 1 == sp.token_count && !sp.delta_applied) {
                        eng->mrope_delta -= sp.token_count - std::max(gh, gw);
                        sp.delta_applied = true;
                    }
                    hit = true;
                    break;
                }
            }
        }
        if (!hit) {
            uint32_t v = (uint32_t)std::max(0, p + eng->mrope_delta);
            dst[p * 4 + 0] = v;
            dst[p * 4 + 1] = v;
            dst[p * 4 + 2] = v;
            dst[p * 4 + 3] = 0u;
        }
    }
}

void q4h_m4_clear_vision_spans(q4h_engine_t *eng) {
    if (!eng) return;
    eng->vision_spans.clear();
}

void q4h_m4_add_vision_span(q4h_engine_t *eng, int token_start, int token_count,
                            int grid_h, int grid_w, const float *emb_f32) {
    if (!eng || !emb_f32 || token_count <= 0 || token_start < 0) return;
    q4h_engine::VisionSpan sp;
    sp.token_start = token_start;
    sp.token_count = token_count;
    sp.grid_h = grid_h > 0 ? grid_h : 1;
    sp.grid_w = grid_w > 0 ? grid_w : token_count;
    sp.emb_f32.assign(emb_f32, emb_f32 + (size_t)token_count * Q4_D);
    eng->vision_spans.push_back(std::move(sp));
}

int32_t q4h_m4_get_mrope_delta(q4h_engine_t *eng) {
    return eng ? eng->mrope_delta : 0;
}

void q4h_m4_set_mrope_delta(q4h_engine_t *eng, int32_t delta) {
    if (!eng) return;
    eng->mrope_delta = delta;
}

void q4h_reset(q4h_engine_t *eng) {
    eng->token_history.clear();
    eng->vision_spans.clear();
    eng->mrope_delta = 0;
    if (eng->buf_mrope_pos && eng->mrope_pos_cap > 0) {
        uint32_t *dst = (uint32_t *)eng->buf_mrope_pos.contents;
        for (int p = 0; p < eng->mrope_pos_cap; ++p) {
            uint32_t v = (uint32_t)p;
            dst[p * 4 + 0] = v;
            dst[p * 4 + 1] = v;
            dst[p * 4 + 2] = v;
            dst[p * 4 + 3] = 0u;
        }
    }
    std::fill(eng->ple_conv_hist.begin(), eng->ple_conv_hist.end(), 0.0f);
    std::fill(eng->snap_ple_padded.begin(), eng->snap_ple_padded.end(), 0.0f);
    std::fill(eng->saved_trunk_h.begin(), eng->saved_trunk_h.end(), 0.0f);
    std::fill(eng->pending_h.begin(), eng->pending_h.end(), 0.0f);
    std::fill(eng->saved_mtp_h.begin(), eng->saved_mtp_h.end(), 0.0f);
    eng->snap_tok_hist_len = 0;
}

void q4h_post_prefill_trim(q4h_engine_t *eng) {
    if (!eng) return;
    if (eng->ple_mmap && eng->ple_file_size > 0) {
        ::madvise(eng->ple_mmap, eng->ple_file_size, MADV_DONTNEED);
    }
    if (eng->buf_small && eng->buf_small.length > 0) {
        const uint8_t *sp = (const uint8_t *)eng->buf_small.contents;
        const size_t slen = eng->buf_small.length;
        std::atomic<uint64_t> sink{0};
        std::atomic<uint64_t> *sink_p = &sink;
        dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            uint64_t acc = 0;
            for (size_t off = w * 16384; off < slen; off += 8 * 16384) acc += sp[off];
            sink_p->fetch_add(acc, std::memory_order_relaxed);
        });
    }
}

void q4h_reset_stats(q4h_engine_t *eng) {
    eng->stats = {};
    memset(eng->layer_hits, 0, sizeof(eng->layer_hits));
    memset(eng->layer_misses, 0, sizeof(eng->layer_misses));
}

void q4h_get_stats(const q4h_engine_t *eng, q4h_stats_t *out) {
    *out = eng->stats;
}

void q4h_get_layer_cache_stats(const q4h_engine_t *eng, uint64_t *hits_41, uint64_t *misses_41, int32_t *slots_41) {
    for (int il = 0; il < Q4_N_LAYER; il++) {
        if (hits_41)   hits_41[il]   = eng->layer_hits[il];
        if (misses_41) misses_41[il] = eng->layer_misses[il];
        if (slots_41)  slots_41[il]  = eng->layer_lru[il].n_slots;
    }
}

int q4h_tokenize(q4h_engine_t *eng, const char *text, int32_t *out_toks, int max_toks) {
    return eng->tok.tokenize(text, out_toks, max_toks);
}

int q4h_detokenize_token(q4h_engine_t *eng, int32_t tok, char *buf, int buf_cap) {
    return eng->tok.detokenize_token(tok, buf, buf_cap);
}

bool q4h_is_eog(q4h_engine_t *eng, int32_t tok) {
    return eng->tok.is_eog(tok);
}

// ple_out / group: write the n-gram rows to another buffer from a background group and return after the token embeddings.
static void q4h_embed_and_ple_gather_to(q4h_engine_t *eng, const int32_t *tokens, int T, float *ple_out, dispatch_group_t group) {
    double t0 = CFAbsoluteTimeGetCurrent();
    float *res_hc = (float *)eng->buf_res_hc.contents;

    // 1. Token embeddings from resident BF16 RAM table (or F_NOCACHE pread fallback on iOS / low-RAM)
    //    plus native multimodal vision embedding injection & 3D MRoPE position update!
    size_t prev_len = eng->token_history.size();
    for (int t = 0; t < T; t++) eng->token_history.push_back(tokens[t]);
    q4h_update_mrope_range(eng, (int)prev_len, T);

    const uint16_t *tok_tbl = !eng->tok_embd_ram.empty() ? eng->tok_embd_ram.data() : eng->tok_embd_mmap;
    const uint64_t tok_off  = eng->tok_embd_info.file_off;
    const int      gguf_fd  = eng->gguf_fd;
    auto do_tok = ^(size_t t) {
        float *dst0 = res_hc + (t * Q4_HC) * Q4_D;
        if (const float *vis = q4h_find_vision_emb(eng, (int)prev_len + (int)t)) {
            memcpy(dst0, vis, Q4_D * sizeof(float));
        } else {
            uint16_t row_buf[Q4_D];
            const uint16_t *src_bf16 = tok_tbl ? (tok_tbl + (size_t)tokens[t] * Q4_D) : row_buf;
            if (!tok_tbl) {
                ::pread(gguf_fd, row_buf, Q4_D * sizeof(uint16_t), (off_t)(tok_off + (uint64_t)tokens[t] * Q4_D * 2));
            }
            for (int d = 0; d < Q4_D; d++) dst0[d] = bf16_to_f32(src_bf16[d]);
        }
        for (int h = 1; h < Q4_HC; h++) memcpy(res_hc + (t * Q4_HC + h) * Q4_D, dst0, Q4_D * sizeof(float));
    };
    if (T == 1) do_tok(0);
    else        dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), do_tok);

    // 2. Exact PLE 16-head n-gram hash + zero-syscall mmap(MADV_RANDOM) dequant!
    const int n_gram   = (int)eng->ple_ngram_size;
    const int n_heads  = (int)eng->ple_n_heads;
    const int per_gram = (int)eng->ple_heads_per_ngram;
    const int32_t eos  = eng->ple_eos_token_id;
    std::vector<int32_t> row_ids(T * n_heads);

    for (int t = 0; t < T; t++) {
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
                row_ids[t * n_heads + hi] = (int32_t)(mixed % eng->ple_head_vocab_sizes[hi] + eng->ple_head_offsets[hi]);
            }
        }
    }

    const size_t row_bytes = eng->ple_row_bytes;
    const int total_rows = T * n_heads;
    const int n_thr = std::min(16, total_rows);
    uint64_t ple_off = eng->ple_embd_info.file_off;
    uint32_t ple_hdim = eng->ple_head_dim;
    float *ple_dst = ple_out ?: (float *)eng->buf_ple_emb.contents;
    const uint8_t *ple_base = (const uint8_t *)eng->ple_mmap;
    int ple_fd = eng->ple_fd;

    dispatch_block_t gather = ^{ const int32_t *rids = row_ids.data(); dispatch_apply((size_t)n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t w) {
        uint8_t raw[256];
        for (int r = (int)w; r < total_rows; r += n_thr) {
            size_t off = (size_t)(ple_off + (uint64_t)rids[r] * row_bytes);
            if (ple_base) {
                q4_dequant_iq4_nl(ple_base + off, ple_dst + (size_t)r * ple_hdim, (int)ple_hdim);
            } else {
                ::pread(ple_fd, raw, row_bytes, (off_t)off);
                q4_dequant_iq4_nl(raw, ple_dst + (size_t)r * ple_hdim, (int)ple_hdim);
            }
        }
    }); };
    if (group) dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), gather); else gather();
    eng->stats.ssd_bytes_read += (uint64_t)total_rows * row_bytes;
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_embed_ple += ms;
    eng->stats.ms_ple_pread += ms;
}

void q4h_embed_and_ple_gather(q4h_engine_t *eng, const int32_t *tokens, int T) { q4h_embed_and_ple_gather_to(eng, tokens, T, nullptr, nil); }

void q4h_apply_ple_blk1(q4h_engine_t *eng, int T) {
    // Exact qwen4exp.cpp build_ple (runs ONCE on blk.1) — GPU ple_kv_f16 + parallel CPU norm/conv!
    double t0 = CFAbsoluteTimeGetCurrent();
    const uint8_t *sb = (const uint8_t *)eng->small_mmap;
    const auto &si_key   = eng->small_map.at("blk.1.ple_key.weight");       // [8192, 2048] f16
    const auto &si_val   = eng->small_map.at("blk.1.ple_value.weight");     // [2048, 2048] f16
    const auto &si_nk    = eng->small_map.at("blk.1.ple_norm_key.weight");  // [8192] f32
    const auto &si_nq    = eng->small_map.at("blk.1.ple_norm_query.weight");// [8192] f32
    const auto &si_nc    = eng->small_map.at("blk.1.ple_norm_conv.weight"); // [8192] f32
    const auto &si_conv  = eng->small_map.at("blk.1.ple_conv1d.weight");    // [8192, 4] f16

    const float  *w_nk   = (const float  *)(sb + si_nk.offset);
    const float  *w_nq   = (const float  *)(sb + si_nq.offset);
    const float  *w_nc   = (const float  *)(sb + si_nc.offset);
    const __fp16 *w_conv = (const __fp16 *)(sb + si_conv.offset);

    // 1. Dispatch ple_value (2048x2048) + ple_key (8192x2048) on Metal GPU (HW-MMA for T >= 16!)
    const auto &ep = g_extra_psos.at(eng);
    uint32_t uT = (uint32_t)T;
    {
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (T >= 16) {
            [enc setComputePipelineState:ep.pso_ple_kv_mma];
            [enc setBuffer:eng->buf_ple_emb offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small   offset:si_val.offset atIndex:1];
            [enc setBuffer:eng->buf_small   offset:si_key.offset atIndex:2];
            [enc setBuffer:eng->buf_ple_val offset:0 atIndex:3];
            [enc setBuffer:eng->buf_ple_key offset:0 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(10240 / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:ep.pso_ple_kv];
            [enc setBuffer:eng->buf_ple_emb offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small   offset:si_val.offset atIndex:1];
            [enc setBuffer:eng->buf_small   offset:si_key.offset atIndex:2];
            [enc setBuffer:eng->buf_ple_val offset:0 atIndex:3];
            [enc setBuffer:eng->buf_ple_key offset:0 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(10240, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    float *res_hc = (float *)eng->buf_res_hc.contents;
    const float *val_all = (const float *)eng->buf_ple_val.contents;
    const float *key_all = (const float *)eng->buf_ple_key.contents;
    std::vector<float> gated(T * Q4_HC_DIM);
    std::vector<float> normed(T * Q4_HC_DIM);
    float *gated_p = gated.data();
    float *normed_p = normed.data();

    const float inv_sqrt_d = 1.0f / sqrtf((float)Q4_D);
    auto do_norm_gate = ^(size_t t) {
        const float *val = val_all + t * Q4_D;
        const float *key = key_all + t * Q4_HC_DIM;
        const float *hid = res_hc + t * Q4_HC_DIM;
        for (int h = 0; h < Q4_HC; h++) {
            int off = h * Q4_D;
            float ssk = 0.0f, ssq = 0.0f;
            for (int d = 0; d < Q4_D; d++) {
                ssk += key[off + d] * key[off + d];
                ssq += hid[off + d] * hid[off + d];
            }
            float ik = 1.0f / sqrtf(ssk / Q4_D + Q4_EPS);
            float iq = 1.0f / sqrtf(ssq / Q4_D + Q4_EPS);
            float dot = 0.0f;
            for (int d = 0; d < Q4_D; d++) {
                float kn = key[off + d] * ik * w_nk[off + d];
                float qn = hid[off + d] * iq * w_nq[off + d];
                dot += kn * qn;
            }
            float s = dot * inv_sqrt_d;
            float mag = sqrtf(std::max(fabsf(s), 1e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            float g = 1.0f / (1.0f + expf(-(sgn * mag)));

            float ssg = 0.0f;
            float *g_dst = gated_p + t * Q4_HC_DIM + off;
            for (int d = 0; d < Q4_D; d++) {
                float gv = val[d] * g;
                g_dst[d] = gv;
                ssg += gv * gv;
            }
            float ig = 1.0f / sqrtf(ssg / Q4_D + Q4_EPS);
            float *n_dst = normed_p + t * Q4_HC_DIM + off;
            for (int d = 0; d < Q4_D; d++) {
                n_dst[d] = g_dst[d] * ig * w_nc[off + d];
            }
        }
    };
    if (T == 1) do_norm_gate(0);
    else        dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), do_norm_gate);

    // Dilated depthwise causal conv1d (kern=4, dil=3 -> hist=9):
    const int hist = 9;
    std::vector<float> padded((hist + T) * Q4_HC_DIM);
    memcpy(padded.data(), eng->ple_conv_hist.data(), hist * Q4_HC_DIM * sizeof(float));
    memcpy(padded.data() + hist * Q4_HC_DIM, normed.data(), T * Q4_HC_DIM * sizeof(float));
    if (T <= Q4_VERIFY_ROWS) {
        memcpy(eng->snap_ple_padded.data(), padded.data(), (hist + T) * Q4_HC_DIM * sizeof(float));
    }
    memcpy(eng->ple_conv_hist.data(), padded.data() + T * Q4_HC_DIM, hist * Q4_HC_DIM * sizeof(float));

    const float *pad_p = padded.data();
    auto do_conv = ^(size_t t) {
        float *hid = res_hc + t * Q4_HC_DIM;
        const float *gt = gated_p + t * Q4_HC_DIM;
        const float *p0 = pad_p + (t + 0) * Q4_HC_DIM;
        const float *p3 = pad_p + (t + 3) * Q4_HC_DIM;
        const float *p6 = pad_p + (t + 6) * Q4_HC_DIM;
        const float *p9 = pad_p + (t + 9) * Q4_HC_DIM;
        for (int c = 0; c < Q4_HC_DIM; c++) {
            const __fp16 *wc = w_conv + (size_t)c * 4;
            float acc = (float)wc[0] * p0[c] + (float)wc[1] * p3[c]
                      + (float)wc[2] * p6[c] + (float)wc[3] * p9[c];
            float co = acc / (1.0f + expf(-acc)); // silu
            hid[c] += gt[c] + co;
        }
    };
    if (T == 1) do_conv(0);
    else        dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), do_conv);

    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_embed_ple += ms;
    eng->stats.ms_ple_blk1_cpu += ms;
}

static void hc_mix_to_ane_impl(q4h_engine_t *eng, int il, bool is_ffn, int T, int ane_T_stride, void *ane_cur_fp16, bool sync) {
    double t0 = CFAbsoluteTimeGetCurrent();
    const char *kind = is_ffn ? "ffn" : "attn";
    char kn[64], kd[64], ku[64];
    snprintf(kn, sizeof(kn), "blk.%d.hc_%s_norm.weight", il, kind);
    snprintf(kd, sizeof(kd), "blk.%d.hc_%s_down_inject.weight", il, kind);
    snprintf(ku, sizeof(ku), "blk.%d.hc_%s_up.weight", il, kind);

    const auto &sn = eng->small_map.at(kn);
    const auto &sd = eng->small_map.at(kd);
    const auto &su = eng->small_map.at(ku);
    const auto &ep = g_extra_psos.at(eng);

    size_t ane_bytes = (size_t)Q4_D * ane_T_stride * 2;
    id<MTLBuffer> bufAne = get_cached_ane_buf(eng, ane_cur_fp16, ane_bytes);
    bool fallback = (bufAne == nil);
    if (fallback) bufAne = [eng->dev newBufferWithLength:ane_bytes options:MTLResourceStorageModeShared];

    uint32_t uT = (uint32_t)T, uStride = (uint32_t)ane_T_stride, uNOut = 260;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Grouped RMSNorm -> xn
    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small  offset:sn.offset atIndex:1];
    [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:2];
    [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 2. Down + Inject (T>=16: 16x16 MMA, T=2..15: V6 zero-staging half8x8 MMA, T=1: vec!)
    if (T >= 16) {
        [enc setComputePipelineState:ep.pso_down_q8_mma];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setBytes:&uNOut length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 15) / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8_mma];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufAne          offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uStride length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (T >= 2) {
        [enc setComputePipelineState:ep.pso_down_q8_h8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8_h8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufAne          offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uStride length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ep.pso_down_q8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setBytes:&uNOut length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(260, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufAne          offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uStride length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    if (sync || fallback) {
        [cb waitUntilCompleted];
        if (fallback) memcpy(ane_cur_fp16, bufAne.contents, ane_bytes);
        if (cb.GPUEndTime > cb.GPUStartTime) eng->stats.ms_hc_gpu_exec += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_hc += ms;
    eng->stats.ms_hc_attn += ms;
}

void q4h_hc_mix_to_ane(q4h_engine_t *eng, int il, bool is_ffn, int T, int ane_T_stride, void *ane_cur_fp16) {
    hc_mix_to_ane_impl(eng, il, is_ffn, T, ane_T_stride, ane_cur_fp16, true);
}

void q4h_hc_mix_to_ane_async(q4h_engine_t *eng, int il, bool is_ffn, int T, int ane_T_stride, void *ane_cur_fp16) {
    hc_mix_to_ane_impl(eng, il, is_ffn, T, ane_T_stride, ane_cur_fp16, false);
}

void q4h_post_attn_and_route(
        q4h_engine_t *eng, int il, int T,
        int ane_out_stride, const void *ane_attn_out_fp16,
        int ane_cur_stride, void *ane_ffn_cur_fp16) {
    // FUSED 1-CommandBuffer pass: hc_combine(attn_out) -> ffn hc_mix -> router_top8!
    double t0 = CFAbsoluteTimeGetCurrent();
    const auto &lsm = eng->layer_sm[il];
    const auto &sn = lsm.ffn_n;
    const auto &sd = lsm.ffn_d;
    const auto &su = lsm.ffn_u;
    const auto &sr = lsm.router;
    const auto &ep = g_extra_psos.at(eng);

    size_t out_bytes = (size_t)Q4_D * ane_out_stride * 2;
    size_t cur_bytes = (size_t)Q4_D * ane_cur_stride * 2;
    id<MTLBuffer> bufOut = get_cached_ane_buf(eng, ane_attn_out_fp16, out_bytes);
    if (!bufOut) bufOut = [eng->dev newBufferWithBytes:ane_attn_out_fp16 length:out_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufCur = get_cached_ane_buf(eng, ane_ffn_cur_fp16, cur_bytes);
    bool fallback = (bufCur == nil);
    if (fallback) bufCur = [eng->dev newBufferWithLength:cur_bytes options:MTLResourceStorageModeShared];

    uint32_t uT = (uint32_t)T, uOutS = (uint32_t)ane_out_stride, uCurS = (uint32_t)ane_cur_stride, uNOut = 260;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Combine ANE attn_out into res_hc
    [enc setComputePipelineState:eng->pso_hc_combine];
    [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
    [enc setBuffer:bufOut          offset:0 atIndex:1];
    [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc setBytes:&uOutS length:4 atIndex:4];
    [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    // 2. FFN grouped RMSNorm
    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small  offset:sn.offset atIndex:1];
    [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:2];
    [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 3 & 4. FFN down+inject & up+mix (T>=16: 16x16 MMA, T=2..15: V6 zero-staging half8x8 MMA, T=1: vec!)
    if (T >= 16) {
        [enc setComputePipelineState:ep.pso_down_q8_mma];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setBytes:&uNOut length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 15) / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8_mma];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufCur          offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uCurS length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (T >= 2) {
        [enc setComputePipelineState:ep.pso_down_q8_h8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8_h8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufCur          offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uCurS length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ep.pso_down_q8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setBytes:&uNOut length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(260, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufCur          offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uCurS length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // 5. Parallel Router (64-TG vec for T < 16 or HW-MMA for T >= 16) + per-token top-8!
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

    [enc endEncoding];
    q4h_commit_and_wait_fast(eng, cb);
    if (fallback) memcpy(ane_ffn_cur_fp16, bufCur.contents, cur_bytes);
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_hc += ms;
    eng->stats.ms_hc_post_route += ms;
    if (cb.GPUEndTime > cb.GPUStartTime) eng->stats.ms_hc_gpu_exec += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

static void head_mix_impl(
        q4h_engine_t *eng, int T, bool last_only, int ane_T_stride, void *ane_h_fp16,
        const char *kn, const char *kd, const char *ku, bool is_mtp) {
    double t0 = CFAbsoluteTimeGetCurrent();
    const auto &sn = eng->small_map.at(kn);
    const auto &sd = eng->small_map.at(kd);
    const auto &su = eng->small_map.at(ku);
    const auto &ep = g_extra_psos.at(eng);

    int T_out = last_only ? 1 : T;
    uint32_t uT = (uint32_t)T, uStride = (uint32_t)ane_T_stride, uTOff = last_only ? (uint32_t)(T - 1) : 0;
    size_t ane_bytes = (size_t)Q4_D * ane_T_stride * 2;
    id<MTLBuffer> bufAne = get_cached_ane_buf(eng, ane_h_fp16, ane_bytes);
    bool fallback = (bufAne == nil);
    if (fallback) bufAne = [eng->dev newBufferWithLength:ane_bytes options:MTLResourceStorageModeShared];

    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);
    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small  offset:sn.offset atIndex:1];
    [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:2];
    [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ep.pso_down_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(256, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ep.pso_up_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
    [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
    [enc setBuffer:bufAne          offset:0 atIndex:3];
    [enc setBytes:&uT length:4 atIndex:4];
    [enc setBytes:&uStride length:4 atIndex:5];
    [enc setBytes:&uTOff length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, (uint32_t)T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (fallback) memcpy(ane_h_fp16, bufAne.contents, ane_bytes);
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    if (is_mtp) eng->stats.ms_mtp += ms;
    else        eng->stats.ms_hc  += ms;
}

void q4h_head_mix_to_ane(q4h_engine_t *eng, int T, bool last_only, int ane_T_stride, void *ane_h_fp16) {
    head_mix_impl(eng, T, last_only, ane_T_stride, ane_h_fp16,
                  "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false);
}

void q4h_snapshot_seq(q4h_engine_t *eng) {
    eng->snap_tok_hist_len = eng->token_history.size();
}

bool q4h_lookup_continuation(const q4h_engine_t *eng, const int32_t *suffix,
                             int suffix_len, int min_match, int32_t *out, int count, bool consensus) {
    constexpr int window = 16;
    if (!eng || !suffix || !out || suffix_len <= 0 || suffix_len > window ||
        count <= 0 || count >= Q4_VERIFY_ROWS || min_match < 3 || min_match > window) return false;
    const auto &history = eng->token_history;
    if (history.size() < size_t(min_match + count)) return false;

    // The pending input token and any neural drafts are not yet in the
    // committed prefix. Match their suffix together with the preceding text.
    int32_t query[window];
    const int prefix = int(std::min<size_t>(history.size(), window - suffix_len));
    std::copy_n(history.end() - prefix, prefix, query);
    std::copy_n(suffix, suffix_len, query + prefix);
    const int length = prefix + suffix_len;
    int best = min_match - 1;
    size_t next = 0;
    bool conflict = false;
    // Search backwards so an equally long match favors the latest example.
    for (size_t end = history.size() - count; end >= size_t(best); --end) {
        if (history[end - 1] != query[length - 1]) continue;
        int n = 1;
        while (n < length && size_t(n) < end && history[end - n - 1] == query[length - n - 1]) ++n;
        if (consensus && next && n == best &&
            !std::equal(history.begin() + end, history.begin() + end + count, history.begin() + next))
            conflict = true;
        if (n <= best) continue;
        next = end;
        best = n;
        conflict = false;
        if (n == length && !consensus) break;
    }
    if (!next || conflict) return false;
    if (consensus) {
        // Avoid copying the original formatting across a clause boundary.
        // Reject the whole tail so MTP can continue without a KV gap.
        for (int i = 0; i < count; ++i) {
            const uint32_t id = history[next + i];
            if (id >= eng->tok.id_to_bytes.size() || eng->tok.is_eog(id) ||
                (id < eng->tok.token_type.size() && eng->tok.token_type[id] != 1)) return false;
            const auto &bytes = eng->tok.id_to_bytes[id];
            if (bytes.empty() || bytes == " ") return false;
            const size_t start = bytes.front() == ' ' ? 1 : 0;
            for (size_t j = start; j < bytes.size(); ++j) {
                const unsigned char c = bytes[j];
                if (c >= 128 || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                    (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '/') continue;
                return false;
            }
        }
    }
    std::copy_n(history.begin() + next, count, out);
    return true;
}

void q4h_commit_prefix_seq(q4h_engine_t *eng, int n_keep) {
    if (eng->snap_tok_hist_len + (size_t)n_keep <= eng->token_history.size()) {
        eng->token_history.resize(eng->snap_tok_hist_len + (size_t)n_keep);
    }
    // Exact causal rollback of blk.1 PLE conv1d history (padded[n_keep .. n_keep+8])
    memcpy(eng->ple_conv_hist.data(),
           eng->snap_ple_padded.data() + (size_t)n_keep * Q4_HC_DIM,
           9 * Q4_HC_DIM * sizeof(float));
}

void q4h_save_trunk_h(q4h_engine_t *eng, int T) {
    int n = std::min(T, eng->scratch_cap_T);
    memcpy(eng->saved_trunk_h.data(), eng->buf_res_hc.contents, (size_t)n * Q4_HC_DIM * sizeof(float));
}

void q4h_set_pending_h_from_trunk(q4h_engine_t *eng, int trunk_idx) {
    if (trunk_idx < 0 || trunk_idx >= eng->scratch_cap_T) return;
    memcpy(eng->pending_h.data(),
           eng->saved_trunk_h.data() + (size_t)trunk_idx * Q4_HC_DIM,
           Q4_HC_DIM * sizeof(float));
}

void q4h_mtp_prep_input(q4h_engine_t *eng, int32_t tok, int h_src, int trunk_idx) {
    double t0 = CFAbsoluteTimeGetCurrent();
    const uint8_t *sb = (const uint8_t *)eng->small_mmap;
    const auto &s_enorm = eng->small_map.at("blk.40.nextn.enorm.weight");
    const auto &s_hnorm = eng->small_map.at("blk.40.nextn.hnorm.weight");
    const auto &s_eh    = eng->small_map.at("blk.40.nextn.eh_proj.weight");
    const float *w_enorm = (const float *)(sb + s_enorm.offset);
    const float *w_hnorm = (const float *)(sb + s_hnorm.offset);

    // 1. Token embedding from resident BF16 RAM table (or pread fallback on iOS / low-RAM)
    const uint16_t *tok_tbl = !eng->tok_embd_ram.empty() ? eng->tok_embd_ram.data() : eng->tok_embd_mmap;
    uint16_t row_buf[Q4_D];
    const uint16_t *cached_bf16 = tok_tbl ? (tok_tbl + (size_t)tok * Q4_D) : row_buf;
    if (!tok_tbl) {
        ::pread(eng->gguf_fd, row_buf, Q4_D * sizeof(uint16_t), (off_t)(eng->tok_embd_info.file_off + (uint64_t)tok * Q4_D * 2));
    }
    float e_f32[Q4_D];
    float sse = 0.0f;
    for (int d = 0; d < Q4_D; d++) {
        float v = bf16_to_f32(cached_bf16[d]);
        e_f32[d] = v;
        sse += v * v;
    }
    float ie = 1.0f / sqrtf(sse / (float)Q4_D + Q4_EPS);
    for (int d = 0; d < Q4_D; d++) e_f32[d] *= ie * w_enorm[d];

    // 2. Single 8192-dim RMSNorm on selected h vector (exact qwen4exp.cpp line 642!)
    const float *h_ptr = eng->pending_h.data();
    if (h_src == 1)      h_ptr = eng->saved_trunk_h.data() + (size_t)trunk_idx * Q4_HC_DIM;
    else if (h_src == 2) h_ptr = eng->saved_mtp_h.data();

    float ssh = 0.0f;
    for (int i = 0; i < Q4_HC_DIM; i++) ssh += h_ptr[i] * h_ptr[i];
    float ih = 1.0f / sqrtf(ssh / (float)Q4_HC_DIM + Q4_EPS);

    float *eh_in = (float *)eng->buf_mtp_eh_in.contents; // [4, 4096]
    for (int c = 0; c < Q4_HC; c++) {
        float *row = eh_in + (size_t)c * (2 * Q4_D);
        memcpy(row, e_f32, Q4_D * sizeof(float));
        for (int d = 0; d < Q4_D; d++) {
            int idx = c * Q4_D + d;
            row[Q4_D + d] = h_ptr[idx] * ih * w_hnorm[idx];
        }
    }

    // 3. Dispatch mtp_eh_proj [2048, 4096] FP16 @ eh_in [1, 4, 4096] -> buf_res_hc[0] on Metal GPU!
    const auto &ep = g_extra_psos.at(eng);
    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ep.pso_mtp_eh];
    [enc setBuffer:eng->buf_mtp_eh_in offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small     offset:s_eh.offset atIndex:1];
    [enc setBuffer:eng->buf_res_hc    offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    eng->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

void q4h_mtp_prep_input_batch(q4h_engine_t *eng, const int32_t *toks, int T, bool use_pending_t0) {
    double t0 = CFAbsoluteTimeGetCurrent();
    const uint8_t *sb = (const uint8_t *)eng->small_mmap;
    const auto &s_enorm = eng->small_map.at("blk.40.nextn.enorm.weight");
    const auto &s_hnorm = eng->small_map.at("blk.40.nextn.hnorm.weight");
    const auto &s_eh    = eng->small_map.at("blk.40.nextn.eh_proj.weight");
    const float *w_enorm = (const float *)(sb + s_enorm.offset);
    const float *w_hnorm = (const float *)(sb + s_hnorm.offset);

    float *eh_in_all = (float *)eng->buf_mtp_eh_in.contents;
    const float *saved_h = eng->saved_trunk_h.data();
    const float *pend_h  = eng->pending_h.data();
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

        const float *h_ptr = (use_pending_t0 && t == 0)
            ? pend_h
            : (saved_h + (size_t)(use_pending_t0 ? (t - 1) : t) * Q4_HC_DIM);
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

    const auto &ep = g_extra_psos.at(eng);
    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (T >= 4 && ep.pso_mtp_eh_mma) {
        uint32_t uRows = (uint32_t)(T * Q4_HC);
        [enc setComputePipelineState:ep.pso_mtp_eh_mma];
        [enc setBuffer:eng->buf_mtp_eh_in offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small     offset:s_eh.offset atIndex:1];
        [enc setBuffer:eng->buf_res_hc    offset:0 atIndex:2];
        [enc setBytes:&uRows length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 16, (uRows + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ep.pso_mtp_eh];
        [enc setBuffer:eng->buf_mtp_eh_in offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small     offset:s_eh.offset atIndex:1];
        [enc setBuffer:eng->buf_res_hc    offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    eng->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

void q4h_commit_gdn_t4_states(
        int n_layers, int n_acc,
        void *const *conv_dsts, const void *const *conv_all_srcs, int conv_dst_s1, int conv_src_s1,
        void *const *rec_dsts,  const void *const *rec_all_srcs,  size_t rec_copy_bytes, size_t rec_src_stride0) {
    const int c_off = n_acc + 1; // slice [c_off .. c_off + 2] from (1, 8192, 1, 7)
    const size_t r_off = (size_t)n_acc * rec_src_stride0;
    dispatch_apply((size_t)n_layers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
        uint16_t *cd = (uint16_t *)conv_dsts[i];
        const uint16_t *cs = (const uint16_t *)conv_all_srcs[i];
        for (int c = 0; c < Q4_HC_DIM; c++) {
            uint16_t *dr = cd + (size_t)c * conv_dst_s1;
            const uint16_t *sr = cs + (size_t)c * conv_src_s1 + c_off;
            dr[0] = sr[0];
            dr[1] = sr[1];
            dr[2] = sr[2];
        }
        memcpy(rec_dsts[i], (const uint8_t *)rec_all_srcs[i] + r_off, rec_copy_bytes);
    });
}

void q4h_mtp_save_h(q4h_engine_t *eng) {
    memcpy(eng->saved_mtp_h.data(), eng->buf_res_hc.contents, Q4_HC_DIM * sizeof(float));
}

void q4h_mtp_head_mix_to_ane(q4h_engine_t *eng, int ane_T_stride, void *ane_h_fp16) {
    head_mix_impl(eng, 1, true, ane_T_stride, ane_h_fp16,
                  "blk.40.nextn.hc_head_norm.weight",
                  "blk.40.nextn.hc_head_down.weight",
                  "blk.40.nextn.hc_head_up.weight", true);
}

static void mtp_prep_and_hc_mix_impl(q4h_engine_t *eng, int32_t tok, int h_src, int trunk_idx, int ane_T_stride, void *ane_cur_fp16, bool sync) {
    double t0 = CFAbsoluteTimeGetCurrent();
    const uint8_t *sb = (const uint8_t *)eng->small_mmap;
    const auto &s_enorm = eng->small_map.at("blk.40.nextn.enorm.weight");
    const auto &s_hnorm = eng->small_map.at("blk.40.nextn.hnorm.weight");
    const auto &s_eh    = eng->small_map.at("blk.40.nextn.eh_proj.weight");
    const auto &sn      = eng->small_map.at("blk.40.hc_attn_norm.weight");
    const auto &sd      = eng->small_map.at("blk.40.hc_attn_down_inject.weight");
    const auto &su      = eng->small_map.at("blk.40.hc_attn_up.weight");
    const float *w_enorm = (const float *)(sb + s_enorm.offset);
    const float *w_hnorm = (const float *)(sb + s_hnorm.offset);

    const uint16_t *tok_tbl = !eng->tok_embd_ram.empty() ? eng->tok_embd_ram.data() : eng->tok_embd_mmap;
    uint16_t row_buf[Q4_D];
    const uint16_t *cached_bf16 = tok_tbl ? (tok_tbl + (size_t)tok * Q4_D) : row_buf;
    if (!tok_tbl) {
        ::pread(eng->gguf_fd, row_buf, Q4_D * sizeof(uint16_t), (off_t)(eng->tok_embd_info.file_off + (uint64_t)tok * Q4_D * 2));
    }
    float e_f32[Q4_D];
    float sse = 0.0f;
    for (int d = 0; d < Q4_D; d++) {
        float v = bf16_to_f32(cached_bf16[d]);
        e_f32[d] = v;
        sse += v * v;
    }
    float ie = 1.0f / sqrtf(sse / (float)Q4_D + Q4_EPS);
    for (int d = 0; d < Q4_D; d++) e_f32[d] *= ie * w_enorm[d];

    const float *h_ptr = eng->pending_h.data();
    if (h_src == 1)      h_ptr = eng->saved_trunk_h.data() + (size_t)trunk_idx * Q4_HC_DIM;
    else if (h_src == 2) h_ptr = eng->saved_mtp_h.data();

    float ssh = 0.0f;
    for (int i = 0; i < Q4_HC_DIM; i++) ssh += h_ptr[i] * h_ptr[i];
    float ih = 1.0f / sqrtf(ssh / (float)Q4_HC_DIM + Q4_EPS);

    float *eh_in = (float *)eng->buf_mtp_eh_in.contents;
    for (int c = 0; c < Q4_HC; c++) {
        float *row = eh_in + (size_t)c * (2 * Q4_D);
        memcpy(row, e_f32, Q4_D * sizeof(float));
        for (int d = 0; d < Q4_D; d++) {
            int idx = c * Q4_D + d;
            row[Q4_D + d] = h_ptr[idx] * ih * w_hnorm[idx];
        }
    }

    const auto &ep = g_extra_psos.at(eng);
    size_t ane_bytes = (size_t)Q4_D * ane_T_stride * 2;
    id<MTLBuffer> bufAne = get_cached_ane_buf(eng, ane_cur_fp16, ane_bytes);
    bool fallback = (bufAne == nil);
    if (fallback) bufAne = [eng->dev newBufferWithLength:ane_bytes options:MTLResourceStorageModeShared];

    uint32_t uT = 1, uStride = (uint32_t)ane_T_stride, uNOut = 260;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:ep.pso_mtp_eh];
    [enc setBuffer:eng->buf_mtp_eh_in offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small     offset:s_eh.offset atIndex:1];
    [enc setBuffer:eng->buf_res_hc    offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:1];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:2];
    [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject     offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ep.pso_down_q8];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
    [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
    [enc setBuffer:eng->buf_inject     offset:0 atIndex:4];
    [enc setBytes:&uT length:4 atIndex:5];
    [enc setBytes:&uNOut length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(260, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ep.pso_up_q8];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
    [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
    [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
    [enc setBuffer:bufAne              offset:0 atIndex:4];
    [enc setBuffer:eng->buf_cur_f32    offset:0 atIndex:5];
    [enc setBytes:&uT length:4 atIndex:6];
    [enc setBytes:&uStride length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    if (sync || fallback) {
        q4h_commit_and_wait_fast(eng, cb);
        if (fallback) memcpy(ane_cur_fp16, bufAne.contents, ane_bytes);
    } else {
        [cb commit];
    }
    eng->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

void q4h_mtp_prep_and_hc_mix(q4h_engine_t *eng, int32_t tok, int h_src, int trunk_idx, int ane_T_stride, void *ane_cur_fp16) {
    mtp_prep_and_hc_mix_impl(eng, tok, h_src, trunk_idx, ane_T_stride, ane_cur_fp16, true);
}

void q4h_mtp_prep_and_hc_mix_async(q4h_engine_t *eng, int32_t tok, int h_src, int trunk_idx, int ane_T_stride, void *ane_cur_fp16) {
    mtp_prep_and_hc_mix_impl(eng, tok, h_src, trunk_idx, ane_T_stride, ane_cur_fp16, false);
}

static void mtp_prep_batch_and_hc_mix_impl(
        q4h_engine_t *eng, const int32_t *toks, const uint16_t *preloaded_bf16,
        int T, bool use_pending_t0, int ane_T_stride, void *ane_cur_fp16, bool sync = true) {
    double t0 = CFAbsoluteTimeGetCurrent();
    const uint8_t *sb = (const uint8_t *)eng->small_mmap;
    const auto &s_enorm = eng->small_map.at("blk.40.nextn.enorm.weight");
    const auto &s_hnorm = eng->small_map.at("blk.40.nextn.hnorm.weight");
    const auto &s_eh    = eng->small_map.at("blk.40.nextn.eh_proj.weight");
    const auto &sn      = eng->small_map.at("blk.40.hc_attn_norm.weight");
    const auto &sd      = eng->small_map.at("blk.40.hc_attn_down_inject.weight");
    const auto &su      = eng->small_map.at("blk.40.hc_attn_up.weight");
    const float *w_enorm = (const float *)(sb + s_enorm.offset);
    const float *w_hnorm = (const float *)(sb + s_hnorm.offset);

    float *eh_in_all = (float *)eng->buf_mtp_eh_in.contents;
    const float *saved_h = eng->saved_trunk_h.data();
    const float *pend_h  = eng->pending_h.data();
    const uint16_t *tok_tbl = !eng->tok_embd_ram.empty() ? eng->tok_embd_ram.data() : eng->tok_embd_mmap;
    const uint64_t tok_off  = eng->tok_embd_info.file_off;
    const int      gguf_fd  = eng->gguf_fd;
    auto do_prep = ^(size_t t) {
        uint16_t row_buf[Q4_D];
        const uint16_t *bf16 = preloaded_bf16
            ? (preloaded_bf16 + t * Q4_D)
            : (tok_tbl ? (tok_tbl + (size_t)toks[t] * Q4_D) : row_buf);
        if (!preloaded_bf16 && !tok_tbl) {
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

        const float *h_ptr = (use_pending_t0 && t == 0)
            ? pend_h
            : (saved_h + (size_t)(use_pending_t0 ? (t - 1) : t) * Q4_HC_DIM);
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

    const auto &ep = g_extra_psos.at(eng);
    size_t ane_bytes = (size_t)Q4_D * ane_T_stride * 2;
    id<MTLBuffer> bufAne = get_cached_ane_buf(eng, ane_cur_fp16, ane_bytes);
    bool fallback = (bufAne == nil);
    if (fallback) bufAne = [eng->dev newBufferWithLength:ane_bytes options:MTLResourceStorageModeShared];

    uint32_t uT = (uint32_t)T, uStride = (uint32_t)ane_T_stride, uNOut = 260;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    if (T >= 16 && ep.pso_mtp_eh_nax) {
        uint32_t uRows = (uint32_t)(T * Q4_HC);
        [enc setComputePipelineState:ep.pso_mtp_eh_nax];
        [enc setBuffer:eng->buf_mtp_eh_in offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small     offset:s_eh.offset atIndex:1];
        [enc setBuffer:eng->buf_res_hc    offset:0 atIndex:2];
        [enc setBytes:&uRows length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 64, (uRows + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (T >= 4 && ep.pso_mtp_eh_mma) {
        uint32_t uRows = (uint32_t)(T * Q4_HC);
        [enc setComputePipelineState:ep.pso_mtp_eh_mma];
        [enc setBuffer:eng->buf_mtp_eh_in offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small     offset:s_eh.offset atIndex:1];
        [enc setBuffer:eng->buf_res_hc    offset:0 atIndex:2];
        [enc setBytes:&uRows length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 16, (uRows + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ep.pso_mtp_eh];
        [enc setBuffer:eng->buf_mtp_eh_in offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small     offset:s_eh.offset atIndex:1];
        [enc setBuffer:eng->buf_res_hc    offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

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

    if (T >= 16) {
        if (ep.pso_down_q8_nax) {
            [enc setComputePipelineState:ep.pso_down_q8_nax];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
            [enc setBuffer:eng->buf_inject     offset:0 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc setBytes:&uNOut length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((260 + 63) / 64, (uT + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:ep.pso_down_q8_mma];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
            [enc setBuffer:eng->buf_inject     offset:0 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc setBytes:&uNOut length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((260 + 15) / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (ep.pso_up_q8_nax) {
            [enc setComputePipelineState:ep.pso_up_q8_nax];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
            [enc setBuffer:bufAne              offset:0 atIndex:4];
            [enc setBuffer:eng->buf_cur_f32    offset:0 atIndex:5];
            [enc setBytes:&uT length:4 atIndex:6];
            [enc setBytes:&uStride length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 64, (uT + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:ep.pso_up_q8_mma];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
            [enc setBuffer:bufAne              offset:0 atIndex:4];
            [enc setBuffer:eng->buf_cur_f32    offset:0 atIndex:5];
            [enc setBytes:&uT length:4 atIndex:6];
            [enc setBytes:&uStride length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else if (T >= 2) {
        [enc setComputePipelineState:ep.pso_down_q8_h8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject     offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8_h8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufAne              offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32    offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uStride length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ep.pso_down_q8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject     offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setBytes:&uNOut length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(260, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufAne              offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32    offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uStride length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    [enc endEncoding];
    if (sync || fallback) {
        q4h_commit_and_wait_fast(eng, cb);
        if (fallback) memcpy(ane_cur_fp16, bufAne.contents, ane_bytes);
    } else {
        [cb commit];
    }
    eng->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

void q4h_mtp_prep_batch_and_hc_mix(q4h_engine_t *eng, const int32_t *toks, int T, bool use_pending_t0, int ane_T_stride, void *ane_cur_fp16) {
    mtp_prep_batch_and_hc_mix_impl(eng, toks, nullptr, T, use_pending_t0, ane_T_stride, ane_cur_fp16, true);
}

void q4h_mtp_prep_batch_and_hc_mix_async(q4h_engine_t *eng, const int32_t *toks, int T, bool use_pending_t0, int ane_T_stride, void *ane_cur_fp16) {
    mtp_prep_batch_and_hc_mix_impl(eng, toks, nullptr, T, use_pending_t0, ane_T_stride, ane_cur_fp16, false);
}

void q4h_moe_combine_save_and_mtp_head(q4h_engine_t *eng, int sh_stride, const void *ane_shexp_fp16, int head_stride, void *ane_h_fp16) {
    double t0 = CFAbsoluteTimeGetCurrent();
    id<MTLCommandBuffer> prev_moe_cb = eng->pending_moe_cb;
    eng->pending_moe_cb = nil;

    const auto &sn = eng->small_map.at("blk.40.nextn.hc_head_norm.weight");
    const auto &sd = eng->small_map.at("blk.40.nextn.hc_head_down.weight");
    const auto &su = eng->small_map.at("blk.40.nextn.hc_head_up.weight");
    const auto &ep = g_extra_psos.at(eng);

    size_t sh_bytes  = (size_t)Q4_D * sh_stride * 2;
    size_t hd_bytes  = (size_t)Q4_D * head_stride * 2;
    id<MTLBuffer> bufSh  = get_cached_ane_buf(eng, ane_shexp_fp16, sh_bytes);
    if (!bufSh) bufSh = [eng->dev newBufferWithBytes:ane_shexp_fp16 length:sh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufAne = get_cached_ane_buf(eng, ane_h_fp16, hd_bytes);
    bool fallback = (bufAne == nil);
    if (fallback) bufAne = [eng->dev newBufferWithLength:hd_bytes options:MTLResourceStorageModeShared];

    uint32_t uT = 1, uShS = (uint32_t)sh_stride, uStride = (uint32_t)head_stride, uTOff = 0;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:ep.pso_moe_combine];
    [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
    [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
    [enc setBuffer:bufSh            offset:0 atIndex:2];
    [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
    [enc setBytes:&uT   length:4 atIndex:4];
    [enc setBytes:&uShS length:4 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:1];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:2];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject     offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ep.pso_down_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ep.pso_up_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
    [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
    [enc setBuffer:bufAne              offset:0 atIndex:3];
    [enc setBytes:&uT length:4 atIndex:4];
    [enc setBytes:&uStride length:4 atIndex:5];
    [enc setBytes:&uTOff length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (fallback) memcpy(ane_h_fp16, bufAne.contents, hd_bytes);
    memcpy(eng->saved_mtp_h.data(), eng->buf_res_hc.contents, Q4_HC_DIM * sizeof(float));
    if (prev_moe_cb && prev_moe_cb.GPUEndTime > prev_moe_cb.GPUStartTime) {
        double mms = (prev_moe_cb.GPUEndTime - prev_moe_cb.GPUStartTime) * 1000.0;
        eng->stats.ms_moe_compute += mms;
        eng->stats.ms_moe_gpu += mms;
    }
    eng->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

void q4h_moe_fetch_and_run_metal(q4h_engine_t *eng, int il, int T) {
    // TRUE 3-WAY OVERLAP:
    //   1. Exact 2-pass ClassLRU (promote all HITs first, sort MISSes ascending by exp_id, advance clock!).
    //   2. Immediately launch Metal 4 MoE for SLRU HITs (cb_hits) BEFORE SSD pread!
    //   3. Fetch MISSes via F_NOCACHE GCD pread CONCURRENTLY with BOTH GPU cb_hits AND ANE ShExp!
    //   4. Launch Metal 4 MoE for MISSes (cb_misses) + moe_reduce_8 asynchronously as pending_moe_cb!
    //   (For T>=16 when unique experts > n_pool_slots, streams MISSes via a temporary 32-expert bank -> 0 slot collisions!)
    if (eng->pending_moe_cb) {
        [eng->pending_moe_cb waitUntilCompleted];
        eng->pending_moe_cb = nil;
    }
    double ts0 = CFAbsoluteTimeGetCurrent();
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
    const int n_pairs = T * Q4_TOP_K;
    const bool use_grouped = (T >= 4);
    const bool use_grp8    = (T >= 16);
    const uint32_t max_chk = use_grp8 ? 8u : 4u;

    // 2x half offsets inside buf_moe_grp_* so cb_hits (half 0) and cb_misses (half 1) never race!
    const size_t half_slots = (size_t)(Q4_N_EXP + Q4_MAX_T * Q4_TOP_K);
    const size_t half_offs  = (size_t)(Q4_N_EXP + Q4_MAX_T * Q4_TOP_K + 1);
    const size_t half_tk    = (size_t)(Q4_MAX_T * Q4_TOP_K);

    // Helper: build grouped chunk tables into half (0 or 1) for a subset of (t,k) pairs with assigned slots
    auto build_grp_half = [&](int half_idx, const int32_t *pair_slots, int max_slot_cap) -> uint32_t {
        uint16_t cnt[Q4_N_EXP] = {};
        for (int i = 0; i < n_pairs; i++) {
            int s = pair_slots[i];
            if (s >= 0) cnt[s]++;
        }
        int32_t  *act_slots = (int32_t  *)eng->buf_moe_grp_slots.contents + half_idx * half_slots;
        uint32_t *pair_offs = (uint32_t *)eng->buf_moe_grp_offs.contents  + half_idx * half_offs;
        uint32_t *pair_tk   = (uint32_t *)eng->buf_moe_grp_tk.contents    + half_idx * half_tk;
        uint32_t cur_off[Q4_N_EXP];
        uint32_t n_act = 0, running = 0;
        for (int s = 0; s < max_slot_cap; s++) {
            uint32_t c = cnt[s];
            if (c > 0) {
                cur_off[s] = running;
                uint32_t off = running;
                while (c > 0) {
                    uint32_t take = (c > max_chk) ? max_chk : c;
                    act_slots[n_act] = s;
                    pair_offs[n_act] = off;
                    off += take;
                    c -= take;
                    n_act++;
                }
                running = off;
            }
        }
        pair_offs[n_act] = running;
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < Q4_TOP_K; k++) {
                int s = pair_slots[t * Q4_TOP_K + k];
                if (s >= 0) pair_tk[cur_off[s]++] = (uint32_t)((t << 3) | k);
            }
        }
        return n_act;
    };

    auto encode_grp_pass = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> wbuf, uint64_t slab_off, int half_idx, uint32_t n_act) {
        if (n_act == 0) return;
        MoeArgsHost a = {
            slab_off, (uint64_t)slot_bytes, (uint64_t)slot_off_gate, (uint64_t)slot_off_up,
            (uint64_t)slot_off_down, (uint32_t)T, n_act,
        };
        const NSUInteger off_sl = (NSUInteger)(half_idx * half_slots * sizeof(int32_t));
        const NSUInteger off_of = (NSUInteger)(half_idx * half_offs  * sizeof(uint32_t));
        const NSUInteger off_tk = (NSUInteger)(half_idx * half_tk    * sizeof(uint32_t));

        [enc setComputePipelineState:(use_grp8 ? eng->pso_moe_gu_grp8[L.gate_type] : eng->pso_moe_gu_grp[L.gate_type])];
        [enc setBuffer:wbuf                   offset:0      atIndex:0];
        [enc setBuffer:eng->buf_cur_f32       offset:0      atIndex:1];
        [enc setBuffer:eng->buf_moe_grp_slots offset:off_sl atIndex:2];
        [enc setBuffer:eng->buf_moe_grp_offs  offset:off_of atIndex:3];
        [enc setBuffer:eng->buf_moe_grp_tk    offset:off_tk atIndex:4];
        [enc setBuffer:eng->buf_moe_act       offset:0      atIndex:5];
        [enc setBytes:&a length:sizeof(a) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, (NSUInteger)n_act, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:(use_grp8 ? eng->pso_moe_down_grp8[L.down_type] : eng->pso_moe_down_grp[L.down_type])];
        [enc setBuffer:wbuf                   offset:0      atIndex:0];
        [enc setBuffer:eng->buf_moe_act       offset:0      atIndex:1];
        [enc setBuffer:eng->buf_r_wts         offset:0      atIndex:2];
        [enc setBuffer:eng->buf_moe_grp_slots offset:off_sl atIndex:3];
        [enc setBuffer:eng->buf_moe_grp_offs  offset:off_of atIndex:4];
        [enc setBuffer:eng->buf_moe_grp_tk    offset:off_tk atIndex:5];
        [enc setBuffer:eng->buf_moe_down_tmp  offset:0      atIndex:6];
        [enc setBytes:&a length:sizeof(a) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(use_grp8 ? (Q4_D / 128) : (Q4_D / 64), (NSUInteger)n_act, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    };

    if (eng->all_experts_resident) {
        eng->layer_hits[il] += (uint64_t)n_pairs;
        if (!is_mtp) eng->stats.slru_hits += (uint64_t)n_pairs;
        else         eng->stats.mtp_hits  += (uint64_t)n_pairs;
        double tg0 = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (use_grouped) {
            uint32_t n_act = build_grp_half(0, r_ids, Q4_N_EXP);
            encode_grp_pass(enc, slab_buf, (uint64_t)L.slab_byte_off, 0, n_act);
            uint32_t uT = (uint32_t)T;
            [enc setComputePipelineState:eng->pso_moe_reduce8];
            [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
            [enc setBytes:&uT length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            MoeArgsHost a = { (uint64_t)L.slab_byte_off, (uint64_t)slot_bytes, (uint64_t)slot_off_gate,
                              (uint64_t)slot_off_up, (uint64_t)slot_off_down, (uint32_t)T, 0 };
            [enc setComputePipelineState:eng->pso_moe_gu[L.gate_type]];
            [enc setBuffer:slab_buf offset:0 atIndex:0]; [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_ids offset:0 atIndex:2]; [enc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, (NSUInteger)T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc setComputePipelineState:eng->pso_moe_down[L.down_type]];
            [enc setBuffer:slab_buf offset:0 atIndex:0]; [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_ids offset:0 atIndex:2]; [enc setBuffer:eng->buf_r_wts offset:0 atIndex:3];
            [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4]; [enc setBytes:&a length:sizeof(a) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
        }
        [enc endEncoding];
        [cb commit];
        eng->pending_moe_cb = cb;
        eng->stats.ms_moe_alloc += (CFAbsoluteTimeGetCurrent() - tg0) * 1000.0;
        return;
    }

    // 1. Exact 2-pass ClassLRU: collect unique experts, promote ALL HITs first, sort MISSes ascending by exp_id!
    uint16_t batch_cnt[Q4_N_EXP] = {};
    int uniq_exps[Q4_N_EXP];
    int n_uniq = 0;
    for (int i = 0; i < n_pairs; i++) {
        int e = r_ids[i];
        if (batch_cnt[e] == 0) uniq_exps[n_uniq++] = e;
        batch_cnt[e]++;
    }
    const float w_mult = (T > 8) ? 1.0f : 4.0f; // Exact llama-moe-cache.cpp: decode weight 4x vs prefill 1x!
    lru.begin_batch(T, r_ids);

    int exp_hit_slot[Q4_N_EXP];
    memset(exp_hit_slot, -1, sizeof(exp_hit_slot));
    int miss_exps[Q4_N_EXP];
    int n_misses = 0;
    int n_hits_uniq = 0;

    // Pass 1: Promote ALL SLRU HITs first (protects every hit in batch before any miss can evict!)
    for (int u = 0; u < n_uniq; u++) {
        int e = uniq_exps[u];
        if (lru.slot_of[e] >= 0) {
            bool hit = false;
            int s = lru.acquire(e, w_mult, hit);
            exp_hit_slot[e] = s;
            n_hits_uniq++;
            eng->layer_hits[il]++;
            if (!is_mtp) eng->stats.slru_hits++; else eng->stats.mtp_hits++;
        } else {
            miss_exps[n_misses++] = e;
            eng->layer_misses[il]++;
            if (!is_mtp) eng->stats.slru_misses++; else eng->stats.mtp_misses++;
        }
    }
    if (n_misses > 1) std::sort(miss_exps, miss_exps + n_misses);

    // Fast check: can all unique experts fit simultaneously in SLRU?
    const bool overflow_slru = (n_uniq > n_pool_slots);
    const bool split_overlap = use_grouped && (n_hits_uniq > 0) && (n_misses > 0);

    // 1b. Launch GPU cb_hits IMMEDIATELY BEFORE pread() so GPU MoE(HITs) || NVMe pread || ANE ShExp run in parallel!
    int32_t hit_pair_slots[Q4_MAX_T * Q4_TOP_K];
    if (split_overlap) {
        for (int i = 0; i < n_pairs; i++) hit_pair_slots[i] = exp_hit_slot[r_ids[i]];
        uint32_t n_act_h = build_grp_half(0, hit_pair_slots, n_pool_slots);
        if (n_act_h > 0) {
            id<MTLCommandBuffer> cb_h = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc_h = [cb_h computeCommandEncoder];
            encode_grp_pass(enc_h, slab_buf, (uint64_t)L.slab_byte_off, 0, n_act_h);
            [enc_h endEncoding];
            [cb_h commit]; // NON-BLOCKING: overlaps with pread() AND ANE ShExp!
        }
    }

    int fetch_fd = (is_mtp && eng->mtp_fd >= 0) ? eng->mtp_fd : eng->gguf_fd;
    const layer_exp_info Li = L;

    // 2a. Overflow path (e.g. T=64 prefill where n_uniq > n_pool_slots): stream misses via 32-exp temp bank -> ZERO collisions!
    if (overflow_slru) {
        lru.end_batch(T);
        double t_io0 = CFAbsoluteTimeGetCurrent();
        eng->stats.ms_lru_cpu += (t_io0 - ts0) * 1000.0;
        @autoreleasepool {
            constexpr int kBank = 32;
            const size_t bank_sz = ((size_t)kBank * slot_bytes + 16383ULL) & ~16383ULL;
            id<MTLBuffer> buf_bank = [eng->dev newBufferWithLength:bank_sz options:MTLResourceStorageModeShared];
            uint8_t *bank_mem = (uint8_t *)buf_bank.contents;
            id<MTLCommandBuffer> last_cb = nil;
            for (int m0 = 0; m0 < n_misses; m0 += kBank) {
                int cnt = std::min(kBank, n_misses - m0);
                int exp_to_b[Q4_N_EXP];
                memset(exp_to_b, -1, sizeof(exp_to_b));
                for (int j = 0; j < cnt; j++) exp_to_b[miss_exps[m0 + j]] = j;
                if (last_cb) [last_cb waitUntilCompleted];
                const int *mep = miss_exps + m0;
                double tio_a = CFAbsoluteTimeGetCurrent();
                dispatch_apply((size_t)cnt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
                    int e = mep[j];
                    uint8_t *base = bank_mem + j * slot_bytes;
                    ::pread(fetch_fd, base + slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
                    ::pread(fetch_fd, base + slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
                    ::pread(fetch_fd, base + slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
                });
                eng->stats.ms_ssd_io += (CFAbsoluteTimeGetCurrent() - tio_a) * 1000.0;
                eng->stats.ssd_bytes_read += (uint64_t)cnt * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes);

                int32_t m_slots[Q4_MAX_T * Q4_TOP_K];
                for (int i = 0; i < n_pairs; i++) m_slots[i] = exp_to_b[r_ids[i]];
                uint32_t n_act_m = build_grp_half(1, m_slots, cnt);
                id<MTLCommandBuffer> cb_m = q4h_new_cb(eng->queue);
                id<MTLComputeCommandEncoder> enc_m = [cb_m computeCommandEncoder];
                encode_grp_pass(enc_m, buf_bank, 0, 1, n_act_m);
                if (m0 + cnt >= n_misses) {
                    uint32_t uT = (uint32_t)T;
                    [enc_m setComputePipelineState:eng->pso_moe_reduce8];
                    [enc_m setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                    [enc_m setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
                    [enc_m setBytes:&uT length:4 atIndex:2];
                    [enc_m dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                [enc_m endEncoding];
                [cb_m commit];
                last_cb = cb_m;
            }
            if (last_cb) [last_cb waitUntilCompleted];
            [buf_bank setPurgeableState:MTLPurgeableStateEmpty];
        }
        return;
    }

    // 2b. Normal path (ALL decode T=1/4/6 & small prefill): acquire SLRU slots for misses & pread CONCURRENTLY with cb_hits!
    struct miss_job { int exp_id; int slot; };
    miss_job misses[Q4_N_EXP];
    int exp_miss_slot[Q4_N_EXP];
    memset(exp_miss_slot, -1, sizeof(exp_miss_slot));
    for (int m = 0; m < n_misses; m++) {
        int e = miss_exps[m];
        bool hit = false;
        int s = lru.acquire(e, w_mult, hit);
        exp_miss_slot[e] = s;
        misses[m] = miss_job{e, s};
    }
    lru.end_batch(T);

    double t_io0 = CFAbsoluteTimeGetCurrent();
    eng->stats.ms_lru_cpu += (t_io0 - ts0) * 1000.0;

    if (n_misses > 0) {
        // 3x-QD NVMe pread: issue gate, up, and down concurrently (3.1+ GB/s vs 2.3 GB/s serial!)
        const miss_job *mp = misses;
        dispatch_apply((size_t)n_misses * 3, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
            size_t m = j / 3;
            size_t p = j % 3;
            int e = mp[m].exp_id;
            uint8_t *base = slab_mem + (size_t)mp[m].slot * slot_bytes;
            if (p == 0)      ::pread(fetch_fd, base + slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
            else if (p == 1) ::pread(fetch_fd, base + slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
            else             ::pread(fetch_fd, base + slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
        });
        eng->stats.ssd_bytes_read += (uint64_t)n_misses * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes);
    }
    eng->stats.ms_ssd_io += (CFAbsoluteTimeGetCurrent() - t_io0) * 1000.0;

    // 3. Final GPU pass: MISSes (or all pairs if !split_overlap) + moe_reduce_8, committed ASYNC!
    double tg0 = CFAbsoluteTimeGetCurrent();
    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (use_grouped) {
        if (split_overlap) {
            int32_t miss_pair_slots[Q4_MAX_T * Q4_TOP_K];
            for (int i = 0; i < n_pairs; i++) miss_pair_slots[i] = exp_miss_slot[r_ids[i]];
            uint32_t n_act_m = build_grp_half(1, miss_pair_slots, n_pool_slots);
            encode_grp_pass(enc, slab_buf, (uint64_t)L.slab_byte_off, 1, n_act_m);
        } else {
            int32_t all_slots[Q4_MAX_T * Q4_TOP_K];
            for (int i = 0; i < n_pairs; i++) {
                int e = r_ids[i];
                all_slots[i] = (exp_hit_slot[e] >= 0) ? exp_hit_slot[e] : exp_miss_slot[e];
            }
            uint32_t n_act = build_grp_half(0, all_slots, n_pool_slots);
            encode_grp_pass(enc, slab_buf, (uint64_t)L.slab_byte_off, 0, n_act);
        }
        uint32_t uT = (uint32_t)T;
        [enc setComputePipelineState:eng->pso_moe_reduce8];
        [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
        [enc setBytes:&uT length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        int32_t *slot_ids = (int32_t *)eng->buf_moe_slot_ids.contents;
        for (int i = 0; i < n_pairs; i++) {
            int e = r_ids[i];
            slot_ids[i] = (exp_hit_slot[e] >= 0) ? exp_hit_slot[e] : exp_miss_slot[e];
        }
        MoeArgsHost a = { (uint64_t)L.slab_byte_off, (uint64_t)slot_bytes, (uint64_t)slot_off_gate,
                          (uint64_t)slot_off_up, (uint64_t)slot_off_down, (uint32_t)T, 0 };
        [enc setComputePipelineState:eng->pso_moe_gu[L.gate_type]];
        [enc setBuffer:slab_buf offset:0 atIndex:0]; [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
        [enc setBuffer:eng->buf_moe_slot_ids offset:0 atIndex:2]; [enc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, (NSUInteger)T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:eng->pso_moe_down[L.down_type]];
        [enc setBuffer:slab_buf offset:0 atIndex:0]; [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
        [enc setBuffer:eng->buf_moe_slot_ids offset:0 atIndex:2]; [enc setBuffer:eng->buf_r_wts offset:0 atIndex:3];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4]; [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
    }
    [enc endEncoding];
    [cb commit]; // NON-BLOCKING: executes concurrently with ANE ShExp!
    eng->pending_moe_cb = cb;

    double tg1 = CFAbsoluteTimeGetCurrent();
    eng->stats.ms_moe_alloc += (tg1 - tg0) * 1000.0;
}

void q4h_moe_finish_and_combine(q4h_engine_t *eng, int il, int T, int ane_T_stride, const void *ane_shexp_fp16) {
    (void)il;
    double tg0 = CFAbsoluteTimeGetCurrent();
    if (eng->pending_moe_cb) {
        id<MTLCommandBuffer> mcb = eng->pending_moe_cb;
        [mcb waitUntilCompleted];
        if (mcb.GPUEndTime > mcb.GPUStartTime) {
            eng->stats.ms_moe_compute += (mcb.GPUEndTime - mcb.GPUStartTime) * 1000.0;
        }
        eng->pending_moe_cb = nil;
    }

    // Zero-copy read of fused [T, 2048] F32 MoE sum directly from buf_moe_out!
    const float    *mo     = (const float *)eng->buf_moe_out.contents;
    const uint16_t *sh     = (const uint16_t *)ane_shexp_fp16;
    float          *res_hc = (float *)eng->buf_res_hc.contents;
    const float    *inj    = (const float *)eng->buf_inject.contents;

    auto do_comb = ^(size_t t) {
        const float w0 = 2.0f / (1.0f + expf(-inj[t * Q4_HC + 0]));
        const float w1 = 2.0f / (1.0f + expf(-inj[t * Q4_HC + 1]));
        const float w2 = 2.0f / (1.0f + expf(-inj[t * Q4_HC + 2]));
        const float w3 = 2.0f / (1.0f + expf(-inj[t * Q4_HC + 3]));
        const float *m = mo + t * Q4_D;
        float *r0 = res_hc + (t * Q4_HC + 0) * Q4_D;
        float *r1 = res_hc + (t * Q4_HC + 1) * Q4_D;
        float *r2 = res_hc + (t * Q4_HC + 2) * Q4_D;
        float *r3 = res_hc + (t * Q4_HC + 3) * Q4_D;
        for (int d = 0; d < Q4_D; d++) {
            float v = m[d] + fp16_to_f32(sh[d * ane_T_stride + t]);
            r0[d] += v * w0;
            r1[d] += v * w1;
            r2[d] += v * w2;
            r3[d] += v * w3;
        }
    };
    if (T <= 4) { for (int t = 0; t < T; t++) do_comb((size_t)t); }
    else        { dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), do_comb); }

    double ms = (CFAbsoluteTimeGetCurrent() - tg0) * 1000.0;
    eng->stats.ms_moe_readback += ms;
    eng->stats.ms_moe_gpu += ms;
}

void q4h_moe_start_fused(q4h_engine_t *eng, int il, int T) {
    dispatch_async(eng->decode_moe_q, ^{
        @autoreleasepool {
        auto &fp = eng->fused_prep;
        const bool is_mtp = (il == 40);
        const int n_pairs = T * Q4_TOP_K;
        const int n_pool_slots = eng->layer_lru[il].n_slots;
        const bool use_grouped = (T >= 2);
        const bool use_grp8 = (T >= 2 && T <= 8);

        if (eng->all_experts_resident || T > 16) {
            fp.already_ran = true;
            q4h_moe_fetch_and_run_metal(eng, il, T);
            dispatch_semaphore_signal(eng->sem_moe_io_done);
            return;
        }

        double ts0 = CFAbsoluteTimeGetCurrent();
        const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents;
        const auto &L = eng->layers[il];
        auto &lru = eng->layer_lru[il];

        const size_t slot_bytes    = L.slot_bytes;
        const size_t slot_off_gate = L.slot_off_gate;
        const size_t slot_off_up   = L.slot_off_up;
        const size_t slot_off_down = L.slot_off_down;
        uint8_t *slab_mem = (is_mtp ? (uint8_t *)eng->mtp_slru_mem : (uint8_t *)eng->slru_mem) + L.slab_byte_off;
        id<MTLBuffer> slab_buf = is_mtp ? eng->buf_mtp_slru : eng->buf_slru;

        uint16_t batch_cnt[Q4_N_EXP] = {};
        int uniq_exps[Q4_N_EXP];
        int n_uniq = 0;
        for (int i = 0; i < n_pairs; i++) {
            int e = r_ids[i];
            if (batch_cnt[e] == 0) uniq_exps[n_uniq++] = e;
            batch_cnt[e]++;
        }
        if (n_uniq > n_pool_slots) {
            fp.already_ran = true;
            q4h_moe_fetch_and_run_metal(eng, il, T);
            dispatch_semaphore_signal(eng->sem_moe_io_done);
            return;
        }

        const float w_mult = (T > 8) ? 1.0f : 4.0f;
        lru.begin_batch(T, r_ids);
        memset(fp.exp_hit_slot,  -1, sizeof(fp.exp_hit_slot));
        memset(fp.exp_miss_slot, -1, sizeof(fp.exp_miss_slot));
        int miss_exps[Q4_N_EXP];
        int n_misses = 0, n_hits_uniq = 0;
        for (int u = 0; u < n_uniq; u++) {
            int e = uniq_exps[u];
            if (lru.slot_of[e] >= 0) {
                bool hit = false;
                fp.exp_hit_slot[e] = lru.acquire(e, w_mult, hit);
                n_hits_uniq++;
                eng->layer_hits[il]++;
                if (!is_mtp) eng->stats.slru_hits++; else eng->stats.mtp_hits++;
            } else {
                miss_exps[n_misses++] = e;
                eng->layer_misses[il]++;
                if (!is_mtp) eng->stats.slru_misses++; else eng->stats.mtp_misses++;
            }
        }
        if (n_misses > 1) std::sort(miss_exps, miss_exps + n_misses);

        const bool split_overlap = use_grouped && (n_hits_uniq > 0) && (n_misses > 0);
        // When use_gpu_shexp is true and n_misses == 0, run MoE + ShExp + combine + next_hc in ONE CB (no moe_queue roundtrip!)
        const bool all_hits_overlap = (!eng->use_gpu_shexp) && (n_hits_uniq > 0) && (n_misses == 0);
        fp.shexp_done_in_hit_cb = false;
        const size_t half_slots = (size_t)(Q4_N_EXP + Q4_MAX_T * Q4_TOP_K);
        const size_t half_offs  = half_slots + 1;
        const size_t half_tk    = (size_t)(Q4_MAX_T * Q4_TOP_K);
        const uint32_t max_chk  = use_grp8 ? 8u : 32u;

        // Immediately commit GPU cb_hits BEFORE pread() (or full MoE + reduce8 when n_misses == 0!)
        // so GPU MoE(HITs) || NVMe pread || ANE ShExp run in parallel with ZERO wait on ShExp!
        if (all_hits_overlap && !use_grouped) {
            int32_t *slot_ids = (int32_t *)eng->buf_moe_slot_ids.contents;
            for (int i = 0; i < n_pairs; i++) slot_ids[i] = fp.exp_hit_slot[r_ids[i]];
            MoeArgsHost a = { (uint64_t)L.slab_byte_off, (uint64_t)slot_bytes, (uint64_t)slot_off_gate,
                              (uint64_t)slot_off_up, (uint64_t)slot_off_down, (uint32_t)T, 0 };
            id<MTLCommandBuffer> cb_h = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc_h = [cb_h computeCommandEncoder];
            [enc_h setComputePipelineState:eng->pso_moe_gu[L.gate_type]];
            [enc_h setBuffer:slab_buf offset:0 atIndex:0]; [enc_h setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
            [enc_h setBuffer:eng->buf_moe_slot_ids offset:0 atIndex:2]; [enc_h setBuffer:eng->buf_moe_act offset:0 atIndex:3];
            [enc_h setBytes:&a length:sizeof(a) atIndex:4];
            [enc_h dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, (NSUInteger)T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc_h setComputePipelineState:eng->pso_moe_down[L.down_type]];
            [enc_h setBuffer:slab_buf offset:0 atIndex:0]; [enc_h setBuffer:eng->buf_moe_act offset:0 atIndex:1];
            [enc_h setBuffer:eng->buf_moe_slot_ids offset:0 atIndex:2]; [enc_h setBuffer:eng->buf_r_wts offset:0 atIndex:3];
            [enc_h setBuffer:eng->buf_moe_out offset:0 atIndex:4]; [enc_h setBytes:&a length:sizeof(a) atIndex:5];
            [enc_h dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
            [enc_h endEncoding];
            [cb_h commit];
        } else if (split_overlap || all_hits_overlap) {
            uint16_t cnt[Q4_N_EXP] = {};
            int32_t hit_pair_slots[Q4_MAX_T * Q4_TOP_K];
            for (int i = 0; i < n_pairs; i++) {
                int s = fp.exp_hit_slot[r_ids[i]];
                hit_pair_slots[i] = s;
                if (s >= 0 && s < n_pool_slots) cnt[s]++;
            }
            int32_t  *act_slots = (int32_t  *)eng->buf_moe_grp_slots.contents;
            uint32_t *pair_offs = (uint32_t *)eng->buf_moe_grp_offs.contents;
            uint32_t *pair_tk   = (uint32_t *)eng->buf_moe_grp_tk.contents;
            uint32_t cur_off[Q4_N_EXP];
            uint32_t n_act_h = 0, running = 0;
            for (int s = 0; s < n_pool_slots; s++) {
                uint32_t c = cnt[s];
                if (c > 0) {
                    cur_off[s] = running;
                    uint32_t off = running;
                    while (c > 0) {
                        uint32_t take = (c > max_chk) ? max_chk : c;
                        act_slots[n_act_h] = s;
                        pair_offs[n_act_h] = off;
                        off += take; c -= take; n_act_h++;
                    }
                    running = off;
                }
            }
            pair_offs[n_act_h] = running;
            for (int t = 0; t < T; t++) {
                for (int k = 0; k < Q4_TOP_K; k++) {
                    int s = hit_pair_slots[t * Q4_TOP_K + k];
                    if (s >= 0) pair_tk[cur_off[s]++] = (uint32_t)((t << 3) | k);
                }
            }
            uint64_t hit_ev_val = 0;
            if (n_act_h > 0) {
                MoeArgsHost a = { (uint64_t)L.slab_byte_off, (uint64_t)slot_bytes, (uint64_t)slot_off_gate,
                                  (uint64_t)slot_off_up, (uint64_t)slot_off_down, (uint32_t)T, n_act_h };
                id<MTLCommandQueue> hit_q = eng->moe_queue ? eng->moe_queue : eng->queue;
                id<MTLCommandBuffer> cb_h = [hit_q commandBuffer];
                id<MTLComputeCommandEncoder> enc_h = [cb_h computeCommandEncoder];
                [enc_h setComputePipelineState:(use_grp8 ? eng->pso_moe_gu_grp8[L.gate_type] : eng->pso_moe_gu_grp[L.gate_type])];
                [enc_h setBuffer:slab_buf offset:0 atIndex:0];
                [enc_h setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
                [enc_h setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                [enc_h setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:3];
                [enc_h setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:4];
                [enc_h setBuffer:eng->buf_moe_act       offset:0 atIndex:5];
                [enc_h setBytes:&a length:sizeof(a) atIndex:6];
                [enc_h dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, (NSUInteger)n_act_h, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                [enc_h setComputePipelineState:(use_grp8 ? eng->pso_moe_down_grp8[L.down_type] : eng->pso_moe_down_grp[L.down_type])];
                [enc_h setBuffer:slab_buf offset:0 atIndex:0];
                [enc_h setBuffer:eng->buf_moe_act offset:0 atIndex:1];
                [enc_h setBuffer:eng->buf_r_wts   offset:0 atIndex:2];
                [enc_h setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                [enc_h setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:4];
                [enc_h setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:5];
                [enc_h setBuffer:eng->buf_moe_down_tmp  offset:0 atIndex:6];
                [enc_h setBytes:&a length:sizeof(a) atIndex:7];
                [enc_h dispatchThreadgroups:MTLSizeMake(use_grp8 ? (Q4_D / 128) : (Q4_D / 64), (NSUInteger)n_act_h, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                if (all_hits_overlap) {
                    uint32_t uT = (uint32_t)T;
                    [enc_h setComputePipelineState:eng->pso_moe_reduce8];
                    [enc_h setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                    [enc_h setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
                    [enc_h setBytes:&uT length:4 atIndex:2];
                    [enc_h dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (eng->use_gpu_shexp && split_overlap) {
                    // Overlap GPU ShExp with NVMe SSD pread on moe_queue -> 0.0 ms exposed ShExp on miss layers!
                    encode_gpu_shexp_decode(eng, enc_h, il, T);
                    fp.shexp_done_in_hit_cb = true;
                }
                [enc_h endEncoding];
                if (eng->moe_queue && eng->moe_ev) {
                    hit_ev_val = ++eng->moe_ev_val;
                    [cb_h encodeSignalEvent:eng->moe_ev value:hit_ev_val];
                }
                [cb_h commit];
            }
            fp.hit_ev_val = hit_ev_val;
        } else {
            fp.hit_ev_val = 0;
        }

        struct miss_job { int exp_id; int slot; };
        miss_job misses[Q4_N_EXP];
        for (int m = 0; m < n_misses; m++) {
            int e = miss_exps[m];
            bool hit = false;
            int s = lru.acquire(e, w_mult, hit);
            fp.exp_miss_slot[e] = s;
            misses[m] = miss_job{e, s};
        }
        lru.end_batch(T);

        double t_io0 = CFAbsoluteTimeGetCurrent();
        eng->stats.ms_lru_cpu += (t_io0 - ts0) * 1000.0;

        if (n_misses > 0) {
            int fetch_fd = (is_mtp && eng->mtp_fd >= 0) ? eng->mtp_fd : eng->gguf_fd;
            const layer_exp_info Li = L;
            const miss_job *mp = misses;
            dispatch_apply((size_t)n_misses * 3, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
                size_t m = j / 3;
                size_t p = j % 3;
                int e = mp[m].exp_id;
                uint8_t *base = slab_mem + (size_t)mp[m].slot * slot_bytes;
                if (p == 0)      ::pread(fetch_fd, base + slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
                else if (p == 1) ::pread(fetch_fd, base + slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
                else             ::pread(fetch_fd, base + slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
            });
            eng->stats.ssd_bytes_read += (uint64_t)n_misses * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes);
        }
        eng->stats.ms_ssd_io += (CFAbsoluteTimeGetCurrent() - t_io0) * 1000.0;

        fp.already_ran          = false;
        fp.moe_already_computed = all_hits_overlap;
        fp.use_grouped          = use_grouped;
        fp.use_grp8      = use_grp8;
        fp.split_overlap = split_overlap;
        fp.is_mtp        = is_mtp;
        fp.n_pool_slots  = n_pool_slots;
        fp.n_pairs       = n_pairs;
        fp.slot_bytes    = slot_bytes;
        fp.slot_off_gate = slot_off_gate;
        fp.slot_off_up   = slot_off_up;
        fp.slot_off_down = slot_off_down;
        (void)half_slots; (void)half_offs; (void)half_tk;
        dispatch_semaphore_signal(eng->sem_moe_io_done);
        }
    });
}

static void moe_finish_fused_impl(
        q4h_engine_t *eng, int il, int T,
        int sh_out_stride, const void *ane_shexp_fp16,
        int next_il, int next_stride, void *next_fp16,
        int mode, bool sync) {
    dispatch_semaphore_wait(eng->sem_moe_io_done, DISPATCH_TIME_FOREVER);
    auto &fp = eng->fused_prep;

    if (fp.already_ran) {
        if (mode == 0) {
            q4h_moe_combine_and_next_hc(eng, il, T, sh_out_stride, ane_shexp_fp16, next_il, next_stride, next_fp16);
        } else if (mode == 1) {
            q4h_moe_combine_and_head_mix(eng, T, (next_il != 0), sh_out_stride, ane_shexp_fp16, next_stride, next_fp16);
        } else if (mode == 2) {
            q4h_moe_combine_save_and_mtp_head(eng, sh_out_stride, ane_shexp_fp16, next_stride, next_fp16);
        } else {
            q4h_moe_finish_and_combine(eng, il, T, sh_out_stride, ane_shexp_fp16);
            if (il == 40 && next_il != 0) q4h_mtp_save_h(eng);
        }
        return;
    }

    // SINGLE METAL COMMAND BUFFER: MISSes + moe_reduce8 + moe_combine + (next_attn_hc | head_mix | mtp_head_mix)!
    double t0 = CFAbsoluteTimeGetCurrent();
    const auto &L  = eng->layers[il];
    const auto &ep = g_extra_psos.at(eng);
    const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents;
    id<MTLBuffer> slab_buf = fp.is_mtp ? eng->buf_mtp_slru : eng->buf_slru;

    const bool gpu_sh = (ane_shexp_fp16 == nullptr);
    id<MTLBuffer> bufSh = nil;
    if (!gpu_sh) {
        size_t sh_bytes = (size_t)Q4_D * sh_out_stride * 2;
        bufSh = get_cached_ane_buf(eng, ane_shexp_fp16, sh_bytes);
        if (!bufSh) bufSh = [eng->dev newBufferWithBytes:ane_shexp_fp16 length:sh_bytes options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> bufNext = nil;
    size_t next_bytes = 0;
    bool next_fallback = false;
    if (mode == 0 || mode == 1 || mode == 2) {
        next_bytes = (size_t)Q4_D * next_stride * 2;
        bufNext = get_cached_ane_buf(eng, next_fp16, next_bytes);
        next_fallback = (bufNext == nil);
        if (next_fallback) bufNext = [eng->dev newBufferWithLength:next_bytes options:MTLResourceStorageModeShared];
    }

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    if (fp.hit_ev_val > 0 && eng->moe_ev) {
        [cb encodeWaitForEvent:eng->moe_ev value:fp.hit_ev_val];
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Routed MoE (MISSes or all pairs) + moe_reduce8 (skipped when n_misses==0 already ran in cb_h || ANE ShExp!)
    if (!fp.moe_already_computed && fp.use_grouped) {
        const int half_idx = fp.split_overlap ? 1 : 0;
        const size_t half_slots = (size_t)(Q4_N_EXP + Q4_MAX_T * Q4_TOP_K);
        const size_t half_offs  = half_slots + 1;
        const size_t half_tk    = (size_t)(Q4_MAX_T * Q4_TOP_K);
        const uint32_t max_chk  = fp.use_grp8 ? 8u : 32u;

        uint16_t cnt[Q4_N_EXP] = {};
        int32_t pair_slots[Q4_MAX_T * Q4_TOP_K];
        for (int i = 0; i < fp.n_pairs; i++) {
            int e = r_ids[i];
            int s = fp.split_overlap ? fp.exp_miss_slot[e]
                                     : ((fp.exp_hit_slot[e] >= 0) ? fp.exp_hit_slot[e] : fp.exp_miss_slot[e]);
            pair_slots[i] = s;
            if (s >= 0 && s < fp.n_pool_slots) cnt[s]++;
        }
        int32_t  *act_slots = (int32_t  *)eng->buf_moe_grp_slots.contents + half_idx * half_slots;
        uint32_t *pair_offs = (uint32_t *)eng->buf_moe_grp_offs.contents  + half_idx * half_offs;
        uint32_t *pair_tk   = (uint32_t *)eng->buf_moe_grp_tk.contents    + half_idx * half_tk;
        uint32_t cur_off[Q4_N_EXP];
        uint32_t n_act = 0, running = 0;
        for (int s = 0; s < fp.n_pool_slots; s++) {
            uint32_t c = cnt[s];
            if (c > 0) {
                cur_off[s] = running;
                uint32_t off = running;
                while (c > 0) {
                    uint32_t take = (c > max_chk) ? max_chk : c;
                    act_slots[n_act] = s;
                    pair_offs[n_act] = off;
                    off += take; c -= take; n_act++;
                }
                running = off;
            }
        }
        pair_offs[n_act] = running;
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < Q4_TOP_K; k++) {
                int s = pair_slots[t * Q4_TOP_K + k];
                if (s >= 0) pair_tk[cur_off[s]++] = (uint32_t)((t << 3) | k);
            }
        }
        if (n_act > 0) {
            MoeArgsHost a = { (uint64_t)L.slab_byte_off, (uint64_t)fp.slot_bytes, (uint64_t)fp.slot_off_gate,
                              (uint64_t)fp.slot_off_up, (uint64_t)fp.slot_off_down, (uint32_t)T, n_act };
            const NSUInteger off_sl = (NSUInteger)(half_idx * half_slots * sizeof(int32_t));
            const NSUInteger off_of = (NSUInteger)(half_idx * half_offs  * sizeof(uint32_t));
            const NSUInteger off_tk = (NSUInteger)(half_idx * half_tk    * sizeof(uint32_t));
            [enc setComputePipelineState:(fp.use_grp8 ? eng->pso_moe_gu_grp8[L.gate_type] : eng->pso_moe_gu_grp[L.gate_type])];
            [enc setBuffer:slab_buf offset:0 atIndex:0];
            [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
            [enc setBuffer:eng->buf_moe_grp_slots offset:off_sl atIndex:2];
            [enc setBuffer:eng->buf_moe_grp_offs  offset:off_of atIndex:3];
            [enc setBuffer:eng->buf_moe_grp_tk    offset:off_tk atIndex:4];
            [enc setBuffer:eng->buf_moe_act       offset:0      atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, (NSUInteger)n_act, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:(fp.use_grp8 ? eng->pso_moe_down_grp8[L.down_type] : eng->pso_moe_down_grp[L.down_type])];
            [enc setBuffer:slab_buf offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_wts   offset:0 atIndex:2];
            [enc setBuffer:eng->buf_moe_grp_slots offset:off_sl atIndex:3];
            [enc setBuffer:eng->buf_moe_grp_offs  offset:off_of atIndex:4];
            [enc setBuffer:eng->buf_moe_grp_tk    offset:off_tk atIndex:5];
            [enc setBuffer:eng->buf_moe_down_tmp  offset:0      atIndex:6];
            [enc setBytes:&a length:sizeof(a) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(fp.use_grp8 ? (Q4_D / 128) : (Q4_D / 64), (NSUInteger)n_act, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        uint32_t uT = (uint32_t)T;
        [enc setComputePipelineState:eng->pso_moe_reduce8];
        [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
        [enc setBytes:&uT length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else if (!fp.moe_already_computed) {
        int32_t *slot_ids = (int32_t *)eng->buf_moe_slot_ids.contents;
        for (int i = 0; i < fp.n_pairs; i++) {
            int e = r_ids[i];
            slot_ids[i] = (fp.exp_hit_slot[e] >= 0) ? fp.exp_hit_slot[e] : fp.exp_miss_slot[e];
        }
        MoeArgsHost a = { (uint64_t)L.slab_byte_off, (uint64_t)fp.slot_bytes, (uint64_t)fp.slot_off_gate,
                          (uint64_t)fp.slot_off_up, (uint64_t)fp.slot_off_down, (uint32_t)T, 0 };
        [enc setComputePipelineState:eng->pso_moe_gu[L.gate_type]];
        [enc setBuffer:slab_buf offset:0 atIndex:0]; [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
        [enc setBuffer:eng->buf_moe_slot_ids offset:0 atIndex:2]; [enc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, (NSUInteger)T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:eng->pso_moe_down[L.down_type]];
        [enc setBuffer:slab_buf offset:0 atIndex:0]; [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
        [enc setBuffer:eng->buf_moe_slot_ids offset:0 atIndex:2]; [enc setBuffer:eng->buf_r_wts offset:0 atIndex:3];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4]; [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
    }

    // 2. Fused ShExp (if GPU) + moe_combine -> res_hc in the EXACT SAME encoder!
    uint32_t uT = (uint32_t)T, uShS = (uint32_t)sh_out_stride, uNextS = (uint32_t)next_stride, uNOut = 260;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);
    if (gpu_sh) {
        if (!fp.shexp_done_in_hit_cb) encode_gpu_shexp_decode(eng, enc, il, T);
        encode_gpu_combine_f32(eng, enc, T);
    } else {
        [enc setComputePipelineState:ep.pso_moe_combine];
        [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
        [enc setBuffer:bufSh            offset:0 atIndex:2];
        [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
        [enc setBytes:&uT   length:4 atIndex:4];
        [enc setBytes:&uShS length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // 3. Fused next_il attn_hc OR head_mix OR mtp_head_mix in the EXACT SAME encoder!
    if (mode == 0) {
        const auto &nsm = eng->layer_sm[next_il];
        [enc setComputePipelineState:ep.pso_norm];
        [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small      offset:nsm.attn_n.offset atIndex:1];
        [enc setBuffer:eng->buf_small      offset:nsm.attn_d.offset atIndex:2];
        [enc setBuffer:eng->buf_small      offset:nsm.attn_d.scale_offset atIndex:3];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
        [enc setBuffer:eng->buf_inject     offset:0 atIndex:6];
        [enc setBytes:&uT length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (T >= 2) {
            [enc setComputePipelineState:ep.pso_down_q8_h8];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:nsm.attn_d.offset atIndex:1];
            [enc setBuffer:eng->buf_small      offset:nsm.attn_d.scale_offset atIndex:2];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
            [enc setBuffer:eng->buf_inject     offset:0 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            [enc setComputePipelineState:ep.pso_up_q8_h8];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:nsm.attn_u.offset atIndex:2];
            [enc setBuffer:eng->buf_small      offset:nsm.attn_u.scale_offset atIndex:3];
            [enc setBuffer:bufNext             offset:0 atIndex:4];
            [enc setBuffer:eng->buf_cur_f32    offset:0 atIndex:5];
            [enc setBytes:&uT length:4 atIndex:6];
            [enc setBytes:&uNextS length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:ep.pso_down_q8];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:nsm.attn_d.offset atIndex:1];
            [enc setBuffer:eng->buf_small      offset:nsm.attn_d.scale_offset atIndex:2];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
            [enc setBuffer:eng->buf_inject     offset:0 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc setBytes:&uNOut length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(260, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:ep.pso_up_q8];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:nsm.attn_u.offset atIndex:2];
            [enc setBuffer:eng->buf_small      offset:nsm.attn_u.scale_offset atIndex:3];
            [enc setBuffer:bufNext             offset:0 atIndex:4];
            [enc setBuffer:eng->buf_cur_f32    offset:0 atIndex:5];
            [enc setBytes:&uT length:4 atIndex:6];
            [enc setBytes:&uNextS length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    } else if (mode == 1 || mode == 2) {
        const auto &hn = (mode == 1) ? eng->head_n : eng->mtp_head_n;
        const auto &hd = (mode == 1) ? eng->head_d : eng->mtp_head_d;
        const auto &hu = (mode == 1) ? eng->head_u : eng->mtp_head_u;
        const bool last_only = (mode == 1 && next_il != 0);
        uint32_t uTOff = last_only ? (uint32_t)(T - 1) : 0u;
        uint32_t uTOut = last_only ? 1u : uT;

        [enc setComputePipelineState:ep.pso_norm];
        [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small      offset:hn.offset atIndex:1];
        [enc setBuffer:eng->buf_small      offset:hd.offset atIndex:2];
        [enc setBuffer:eng->buf_small      offset:hd.offset atIndex:3];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
        [enc setBuffer:eng->buf_inject     offset:0 atIndex:6];
        [enc setBytes:&uT length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ep.pso_down_f16];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small      offset:hd.offset atIndex:1];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_f16];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small      offset:hu.offset atIndex:2];
        [enc setBuffer:bufNext             offset:0 atIndex:3];
        [enc setBytes:&uT     length:4 atIndex:4];
        [enc setBytes:&uNextS length:4 atIndex:5];
        [enc setBytes:&uTOff  length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    [enc endEncoding];
    const bool need_cpu_after = next_fallback || (mode == 2) || (il == 40 && mode == 3 && next_il != 0);
    if (sync || need_cpu_after) {
        q4h_commit_and_wait_fast(eng, cb);
        if (next_fallback) memcpy(next_fp16, bufNext.contents, next_bytes);
        if (mode == 2 || (il == 40 && mode == 3 && next_il != 0)) {
            memcpy(eng->saved_mtp_h.data(), eng->buf_res_hc.contents, Q4_HC_DIM * sizeof(float));
        }
        if (cb.GPUEndTime > cb.GPUStartTime) {
            eng->stats.ms_hc_gpu_exec += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
    } else {
        [cb commit];
    }

    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_hc += ms;
    if (mode == 0) eng->stats.ms_hc_attn += ms;
}

void q4h_moe_finish_fused(
        q4h_engine_t *eng, int il, int T,
        int sh_out_stride, const void *ane_shexp_fp16,
        int next_il, int next_stride, void *next_fp16,
        int mode) {
    moe_finish_fused_impl(eng, il, T, sh_out_stride, ane_shexp_fp16, next_il, next_stride, next_fp16, mode, true);
}

void q4h_moe_finish_fused_async(
        q4h_engine_t *eng, int il, int T,
        int sh_out_stride, const void *ane_shexp_fp16,
        int next_il, int next_stride, void *next_fp16,
        int mode) {
    moe_finish_fused_impl(eng, il, T, sh_out_stride, ane_shexp_fp16, next_il, next_stride, next_fp16, mode, false);
}

void q4h_moe_combine_and_next_hc(
        q4h_engine_t *eng, int il, int T,
        int sh_out_stride, const void *ane_shexp_fp16,
        int next_il, int next_cur_stride, void *next_ane_cur_fp16) {
    (void)il;
    // FUSED 1-CommandBuffer pass on the SAME eng->queue as pending_moe_cb:
    // FIFO ordering on Metal serial queue means ZERO CPU wait between MoE and moe_combine + next_hc!
    double t0 = CFAbsoluteTimeGetCurrent();
    id<MTLCommandBuffer> prev_moe_cb = eng->pending_moe_cb;
    eng->pending_moe_cb = nil;

    char kn[64], kd[64], ku[64];
    snprintf(kn, sizeof(kn), "blk.%d.hc_attn_norm.weight", next_il);
    snprintf(kd, sizeof(kd), "blk.%d.hc_attn_down_inject.weight", next_il);
    snprintf(ku, sizeof(ku), "blk.%d.hc_attn_up.weight", next_il);
    const auto &sn = eng->small_map.at(kn);
    const auto &sd = eng->small_map.at(kd);
    const auto &su = eng->small_map.at(ku);
    const auto &ep = g_extra_psos.at(eng);

    size_t sh_bytes  = (size_t)Q4_D * sh_out_stride * 2;
    size_t cur_bytes = (size_t)Q4_D * next_cur_stride * 2;
    id<MTLBuffer> bufSh  = get_cached_ane_buf(eng, ane_shexp_fp16, sh_bytes);
    if (!bufSh) bufSh = [eng->dev newBufferWithBytes:ane_shexp_fp16 length:sh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufCur = get_cached_ane_buf(eng, next_ane_cur_fp16, cur_bytes);
    bool fallback = (bufCur == nil);
    if (fallback) bufCur = [eng->dev newBufferWithLength:cur_bytes options:MTLResourceStorageModeShared];

    uint32_t uT = (uint32_t)T, uShS = (uint32_t)sh_out_stride, uCurS = (uint32_t)next_cur_stride, uNOut = 260;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Combine fused MoE sum [T, 2048] + ANE ShExp into res_hc on GPU (zero CPU touch!)
    [enc setComputePipelineState:ep.pso_moe_combine];
    [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
    [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
    [enc setBuffer:bufSh            offset:0 atIndex:2];
    [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
    [enc setBytes:&uT   length:4 atIndex:4];
    [enc setBytes:&uShS length:4 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    // 2. next_il Grouped RMSNorm -> xn
    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small  offset:sn.offset atIndex:1];
    [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:2];
    [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 3 & 4. next_il Down+Inject & Up+Mix (T>=16: 16x16 MMA, T=2..15: V6 zero-staging half8x8 MMA, T=1: vec!)
    if (T >= 16) {
        [enc setComputePipelineState:ep.pso_down_q8_mma];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setBytes:&uNOut length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 15) / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8_mma];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufCur          offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uCurS length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (T >= 2) {
        [enc setComputePipelineState:ep.pso_down_q8_h8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8_h8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufCur          offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uCurS length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:ep.pso_down_q8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setBytes:&uNOut length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(260, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:ep.pso_up_q8];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
        [enc setBuffer:bufCur          offset:0 atIndex:4];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
        [enc setBytes:&uT length:4 atIndex:6];
        [enc setBytes:&uCurS length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D, (uT + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (fallback) memcpy(next_ane_cur_fp16, bufCur.contents, cur_bytes);
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_hc += ms;
    eng->stats.ms_hc_attn += ms;
    if (cb.GPUEndTime > cb.GPUStartTime) eng->stats.ms_hc_gpu_exec += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    if (prev_moe_cb && prev_moe_cb.GPUEndTime > prev_moe_cb.GPUStartTime) {
        double mms = (prev_moe_cb.GPUEndTime - prev_moe_cb.GPUStartTime) * 1000.0;
        eng->stats.ms_moe_compute += mms;
        eng->stats.ms_moe_gpu += mms;
    }
}

void q4h_moe_combine_and_head_mix(
        q4h_engine_t *eng, int T, bool last_only,
        int sh_out_stride, const void *ane_shexp_fp16,
        int head_stride, void *ane_h_fp16) {
    double t0 = CFAbsoluteTimeGetCurrent();
    id<MTLCommandBuffer> prev_moe_cb = eng->pending_moe_cb;
    eng->pending_moe_cb = nil;

    const auto &sn = eng->small_map.at("output_hc_norm.weight");
    const auto &sd = eng->small_map.at("output_hc_down.weight");
    const auto &su = eng->small_map.at("output_hc_up.weight");
    const auto &ep = g_extra_psos.at(eng);

    size_t sh_bytes = (size_t)Q4_D * sh_out_stride * 2;
    size_t hd_bytes = (size_t)Q4_D * head_stride * 2;
    id<MTLBuffer> bufSh = get_cached_ane_buf(eng, ane_shexp_fp16, sh_bytes);
    if (!bufSh) bufSh = [eng->dev newBufferWithBytes:ane_shexp_fp16 length:sh_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufAne = get_cached_ane_buf(eng, ane_h_fp16, hd_bytes);
    bool fallback = (bufAne == nil);
    if (fallback) bufAne = [eng->dev newBufferWithLength:hd_bytes options:MTLResourceStorageModeShared];

    int T_out = last_only ? 1 : T;
    uint32_t uT = (uint32_t)T, uShS = (uint32_t)sh_out_stride, uStride = (uint32_t)head_stride;
    uint32_t uTOff = last_only ? (uint32_t)(T - 1) : 0;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:ep.pso_moe_combine];
    [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
    [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
    [enc setBuffer:bufSh            offset:0 atIndex:2];
    [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
    [enc setBytes:&uT   length:4 atIndex:4];
    [enc setBytes:&uShS length:4 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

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
    [enc setBuffer:bufAne              offset:0 atIndex:3];
    [enc setBytes:&uT length:4 atIndex:4];
    [enc setBytes:&uStride length:4 atIndex:5];
    [enc setBytes:&uTOff length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, (uint32_t)T_out, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (fallback) memcpy(ane_h_fp16, bufAne.contents, hd_bytes);
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_hc += ms;
    if (cb.GPUEndTime > cb.GPUStartTime) eng->stats.ms_hc_gpu_exec += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    if (prev_moe_cb && prev_moe_cb.GPUEndTime > prev_moe_cb.GPUStartTime) {
        double mms = (prev_moe_cb.GPUEndTime - prev_moe_cb.GPUStartTime) * 1000.0;
        eng->stats.ms_moe_compute += mms;
        eng->stats.ms_moe_gpu += mms;
    }
}

void q4h_fill_mrope_fp16(q4h_engine_t *eng, int pos_start, int T, void *cos_fp16, void *sin_fp16) {
    if (!eng || T <= 0) {
        q4h_fill_rope_fp16(pos_start, T, cos_fp16, sin_fp16);
        return;
    }
    constexpr int ROT = 64;
    constexpr double BASE = 10000000.0;
    uint16_t *c_out = (uint16_t *)cos_fp16;
    uint16_t *s_out = (uint16_t *)sin_fp16;
    const uint32_t *pos3 = (eng->buf_mrope_pos) ? (const uint32_t *)eng->buf_mrope_pos.contents : nullptr;
    const int hist_len = (int)eng->token_history.size();
    const int cap = eng->mrope_pos_cap;
    const int32_t delta = eng->mrope_delta;
    double inv_freq[ROT / 2];
    for (int i = 0; i < ROT / 2; i++) {
        inv_freq[i] = 1.0 / pow(BASE, (2.0 * i) / (double)ROT);
    }
    for (int t = 0; t < T; t++) {
        int p = pos_start + t;
        uint32_t px, py, pz;
        if (pos3 && p >= 0 && p < cap && p < hist_len) {
            px = pos3[p * 4 + 0];
            py = pos3[p * 4 + 1];
            pz = pos3[p * 4 + 2];
        } else {
            uint32_t v = (uint32_t)std::max(0, p + delta);
            px = py = pz = v;
        }
        for (int i = 0; i < ROT / 2; i++) {
            int m = i % 3;
            double pv = (double)(m == 0 ? px : (m == 1 ? py : pz));
            double ang = pv * inv_freq[i];
            uint16_t cv = f32_to_fp16((float)cos(ang));
            uint16_t sv = f32_to_fp16((float)sin(ang));
            c_out[t * ROT + i]            = cv;
            c_out[t * ROT + i + ROT / 2]  = cv;
            s_out[t * ROT + i]            = sv;
            s_out[t * ROT + i + ROT / 2]  = sv;
        }
    }
}

void q4h_fill_rope_fp16(int pos_start, int T, void *cos_fp16, void *sin_fp16) {
    constexpr int ROT = 64;
    constexpr double BASE = 10000000.0;
    uint16_t *c_out = (uint16_t *)cos_fp16;
    uint16_t *s_out = (uint16_t *)sin_fp16;
    double inv_freq[ROT / 2];
    for (int i = 0; i < ROT / 2; i++) {
        inv_freq[i] = 1.0 / pow(BASE, (2.0 * i) / (double)ROT);
    }
    for (int t = 0; t < T; t++) {
        double p = (double)(pos_start + t);
        for (int i = 0; i < ROT / 2; i++) {
            double ang = p * inv_freq[i];
            uint16_t cv = f32_to_fp16((float)cos(ang));
            uint16_t sv = f32_to_fp16((float)sin(ang));
            c_out[t * ROT + i]            = cv;
            c_out[t * ROT + i + ROT / 2]  = cv;
            s_out[t * ROT + i]            = sv;
            s_out[t * ROT + i + ROT / 2]  = sv;
        }
    }
}

const char *q4h_get_code_prompt(void) {
    return "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
           "<|im_start|>user\nImplement a lock-free SPSC ring buffer in C11 with acquire/release atomics, cache-line padding, push/pop API, and unit tests for wraparound and full/empty edge cases.<|im_end|>\n"
           "<|im_start|>assistant\n<think></think>";
}

// ============================================================================
// M6 96K Metal QSA Block-4 Sparse Attention + KV Cache (10 trunk + 1 MTP)
// ============================================================================

static NSString *const kQsaMetalSrc = @R"(
#include <metal_stdlib>
#ifdef Q4_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct QsaAttnArgs {
    uint pos0;
    uint T;
    uint max_ctx;
    uint n_blocks;
    uint max_blocks;
    uint out_s0;
};

// Online-softmax GQA FlashAttention (8 Q heads share 1 KV head in 1 TG -> 8x less K/V DRAM reads!)
// Grid: (2, T, 1), Threadgroup: (256, 1, 1) -> 8 simdgroups = 8 Q heads per KV head!
kernel void qsa_dense_attn(
        device const half   *Q      [[buffer(0)]], // [T, 16, 256]
        device const half   *K      [[buffer(1)]], // [max_ctx, 2, 256]
        device const half   *V      [[buffer(2)]], // [max_ctx, 2, 256]
        device       half   *Out    [[buffer(3)]], // [4096, out_s0]
        constant QsaAttnArgs &a     [[buffer(4)]],
        uint3 tgid                  [[threadgroup_position_in_grid]],
        uint  tid                   [[thread_index_in_threadgroup]]) {
    const uint kvh  = tgid.x;        // 0..1
    const uint t    = tgid.y;        // 0..T-1
    const uint sg   = tid >> 5;      // 0..7
    const uint lane = tid & 31u;     // 0..31
    const uint h    = kvh * 8 + sg;  // 0..15
    const uint d0   = lane * 8;
    const uint end  = a.pos0 + t;

    device const half *qp = Q + ((size_t)t * 16 + h) * 256 + d0;
    float qr[8];
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint r = 0; r < 8; r++) qr[r] = float(qp[r]);

    float m = -1e30f;
    float l = 0.0f;

    threadgroup half ks[4][256];
    threadgroup half vs[4][256];

    for (uint j0 = 0; j0 <= end; j0 += 4) {
        uint cnt = min(4u, end - j0 + 1u);
        for (uint b = 0; b < cnt; b++) {
            size_t kv_off = ((size_t)(j0 + b) * 2 + kvh) * 256 + tid;
            ks[b][tid] = K[kv_off];
            vs[b][tid] = V[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0; b < cnt; b++) {
            float dot = 0.0f;
            for (uint r = 0; r < 8; r++) dot = fma(qr[r], float(ks[b][d0 + r]), dot);
            dot = simd_sum(dot) * 0.0625f;

            float m_new = max(m, dot);
            float alpha = exp(m - m_new);
            float p     = exp(dot - m_new);
            l = l * alpha + p;
            m = m_new;

            for (uint r = 0; r < 8; r++) acc[r] = fma(p, float(vs[b][d0 + r]), acc[r] * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint c_base = h * 256 + d0;
    for (uint r = 0; r < 8; r++) Out[(size_t)(c_base + r) * a.out_s0 + t] = half(acc[r] * inv_l);
}

static inline short qsa_mma_lane_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
static inline short qsa_mma_lane_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }

struct QsaPackArgs {
    uint pos0;
    uint T;
    uint T_pad8;
    uint q_s0;
    uint q_s1;
    uint k_s0;
    uint k_s1;
    uint v_s0;
    uint v_s1;
};

// Zero-copy GPU QKV packer for prefill:
//   - Packs Q from ANE IOSurface [T, 16, 256] -> [2 (kvh), T_pad8, 8 (qh_in_kvh), 256] (contiguous for 8-tok NAX!)
//   - Appends K, V directly into [max_ctx+32, 2, 256] KV cache!
// Grid: (1, 20, T_pad8), Threadgroup: (64, 1, 1) -> 64 threads x 4 halfs = 256 dims
kernel void qsa_pack_qkv(
        device const half   *Q_src   [[buffer(0)]],
        device const half   *K_src   [[buffer(1)]],
        device const half   *V_src   [[buffer(2)]],
        device       half   *Q_dst   [[buffer(3)]], // [2, T_pad8, 8, 256]
        device       half   *K_dst   [[buffer(4)]], // [max_ctx+32, 2, 256]
        device       half   *V_dst   [[buffer(5)]], // [max_ctx+32, 2, 256]
        constant QsaPackArgs &p      [[buffer(6)]],
        uint3 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint y  = tgid.y; // 0..15: Q, 16..17: K, 18..19: V
    const uint t  = tgid.z; // 0..T_pad8-1
    const uint d0 = tid * 4;
    if (y < 16u) {
        const uint kvh = y >> 3;
        const uint qh  = y & 7u;
        device half4 *dst = (device half4 *)(Q_dst + (((size_t)kvh * p.T_pad8 + t) * 8 + qh) * 256 + d0);
        if (t < p.T) {
            device const half *sp = Q_src + (size_t)t * p.q_s0 + (size_t)y * p.q_s1 + d0;
            *dst = half4(sp[0], sp[1], sp[2], sp[3]);
        } else {
            *dst = half4(0.0h);
        }
    } else if (t < p.T) {
        const uint pos = p.pos0 + t;
        if (y < 18u) {
            const uint h = y - 16u;
            device const half *sp = K_src + (size_t)t * p.k_s0 + (size_t)h * p.k_s1 + d0;
            *(device half4 *)(K_dst + ((size_t)pos * 2 + h) * 256 + d0) = half4(sp[0], sp[1], sp[2], sp[3]);
        } else {
            const uint h = y - 18u;
            device const half *sp = V_src + (size_t)t * p.v_s0 + (size_t)h * p.v_s1 + d0;
            *(device half4 *)(V_dst + ((size_t)pos * 2 + h) * 256 + d0) = half4(sp[0], sp[1], sp[2], sp[3]);
        }
    }
}

// Zero-copy GPU QKV packer for decode (T <= 8): packs Q -> [T, 16, 256], K/V -> KV cache (0 CPU sync!)
// Grid: (1, 20, T), TG: (64, 1, 1)
kernel void qsa_pack_decode(
        device const half   *Q_src   [[buffer(0)]],
        device const half   *K_src   [[buffer(1)]],
        device const half   *V_src   [[buffer(2)]],
        device       half   *Q_dst   [[buffer(3)]], // [T, 16, 256]
        device       half   *K_dst   [[buffer(4)]], // [max_ctx+32, 2, 256]
        device       half   *V_dst   [[buffer(5)]], // [max_ctx+32, 2, 256]
        constant QsaPackArgs &p      [[buffer(6)]],
        uint3 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint y  = tgid.y;
    const uint t  = tgid.z;
    const uint d0 = tid * 4;
    if (t >= p.T) return;
    if (y < 16u) {
        device const half *sp = Q_src + (size_t)t * p.q_s0 + (size_t)y * p.q_s1 + d0;
        *(device half4 *)(Q_dst + ((size_t)t * 16 + y) * 256 + d0) = half4(sp[0], sp[1], sp[2], sp[3]);
    } else {
        const uint pos = p.pos0 + t;
        if (y < 18u) {
            const uint h = y - 16u;
            device const half *sp = K_src + (size_t)t * p.k_s0 + (size_t)h * p.k_s1 + d0;
            *(device half4 *)(K_dst + ((size_t)pos * 2 + h) * 256 + d0) = half4(sp[0], sp[1], sp[2], sp[3]);
        } else {
            const uint h = y - 18u;
            device const half *sp = V_src + (size_t)t * p.v_s0 + (size_t)h * p.v_s1 + d0;
            *(device half4 *)(V_dst + ((size_t)pos * 2 + h) * 256 + d0) = half4(sp[0], sp[1], sp[2], sp[3]);
        }
    }
}

// Zero-copy GPU KV-only append for MTP catchup: Grid (1, 4, T), TG (64, 1, 1)
kernel void qsa_pack_kv_only(
        device const half   *K_src   [[buffer(0)]],
        device const half   *V_src   [[buffer(1)]],
        device       half   *K_dst   [[buffer(2)]],
        device       half   *V_dst   [[buffer(3)]],
        constant QsaPackArgs &p      [[buffer(4)]],
        uint3 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint y  = tgid.y; // 0..1: K, 2..3: V
    const uint t  = tgid.z;
    const uint d0 = tid * 4;
    if (t >= p.T) return;
    const uint pos = p.pos0 + t;
    if (y < 2u) {
        device const half *sp = K_src + (size_t)t * p.k_s0 + (size_t)y * p.k_s1 + d0;
        *(device half4 *)(K_dst + ((size_t)pos * 2 + y) * 256 + d0) = half4(sp[0], sp[1], sp[2], sp[3]);
    } else {
        const uint h = y - 2u;
        device const half *sp = V_src + (size_t)t * p.v_s0 + (size_t)h * p.v_s1 + d0;
        *(device half4 *)(V_dst + ((size_t)pos * 2 + h) * 256 + d0) = half4(sp[0], sp[1], sp[2], sp[3]);
    }
}

// Metal 4.0 Hardware NAX 8-Token/TG FlashAttention-2 Prefill Kernel (4x less KV DRAM traffic + 2x NAX M=16 tile!)
//   - Q4_HAS_TENSOR: Grid (2, ceil(T/8), 1), TG (32, 8, 1) -> 8 simdgroups = 4 token-pairs (8 tok) x 2 D-halves, shmem = 28672 B
//     Q is read directly from L1/L2 in packed [2, T_pad8, 8, 256] layout (zero sh_q!), sharing sh_kv across ALL 8 tokens!
//   - Fallback (!Q4_HAS_TENSOR): Grid (2, ceil(T/2), 1), TG (32, 4, 1) -> 4 simdgroups (2 tok x 2 D-halves), shmem = 27648 B
kernel void qsa_prefill_attn_mma(
        device       half   *Q      [[buffer(0)]], // NAX: [2, T_pad8, 8, 256] | Fallback: [T, 16, 256]
        device const half   *K      [[buffer(1)]], // [max_ctx + 32, 2, 256]
        device const half   *V      [[buffer(2)]], // [max_ctx + 32, 2, 256]
        device       half   *Out    [[buffer(3)]], // [4096, out_s0]
        constant QsaAttnArgs &a     [[buffer(4)]],
        threadgroup  char   *shmem  [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int kvh = (int)tgpig.x;
    const float scale = 0.0625f;

#ifdef Q4_HAS_TENSOR
    const int t0 = (int)tgpig.y * 8;
    if (kvh >= 2 || t0 >= (int)a.T) return;

    const int  t_pair      = (int)(sgitg >> 1); // 0..3 (4 pairs = 8 tokens per TG!)
    const int  half_id     = (int)(sgitg & 1);  // 0..1 (left 128 vs right 128 dims)
    const uint tid         = (uint)sgitg * 32u + (uint)tiisg; // 0..255
    const int  tok0        = t0 + t_pair * 2;
    const int  tok1        = tok0 + 1;
    const int  seq_len0    = (tok0 < (int)a.T) ? ((int)a.pos0 + tok0 + 1) : 0;
    const int  seq_len1    = (tok1 < (int)a.T) ? ((int)a.pos0 + tok1 + 1) : 0;
    const int  max_seq_len = (int)a.pos0 + min(t0 + 7, (int)a.T - 1) + 1;
    const int  d_off       = half_id * 128;
    const uint T_pad8      = (a.T + 7u) & ~7u;

    // shmem = 28672 B: sh_kv (16384 B) + sh_s (8192 B) + sh_p (4096 B)
    threadgroup half  *sh_kv  = (threadgroup half  *)(shmem);         // 32 * 256 * 2     = 16384 B
    threadgroup float *sh_s   = (threadgroup float *)(shmem + 16384); // 4 * 16 * 32 * 4  = 8192 B
    threadgroup half  *sh_p   = (threadgroup half  *)(shmem + 24576); // 4 * 16 * 32 * 2  = 4096 B
    threadgroup float *sh_s_p = sh_s + t_pair * 512;
    threadgroup half  *sh_p_p = sh_p + t_pair * 512;

    device half *Q_pair_ptr = Q + ((size_t)kvh * T_pad8 + (size_t)tok0) * 8 * 256;

    float m_row[16], l_row[16];
    #pragma unroll
    for (int r = 0; r < 16; r++) { m_row[r] = -1e30f; l_row[r] = 0.0f; }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<1>> mm_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<1>> mm_pv;

    auto tQ_base = tensor<device half,      dextents<int32_t, 2>, tensor_inline>(Q_pair_ptr, dextents<int32_t, 2>(256, 16));
    auto tK_base = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(sh_kv + half_id * 16 * 256, dextents<int32_t, 2>(256, 16));
    auto tP_base = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(sh_p_p, dextents<int32_t, 2>(32, 16));
    auto tV_base = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(sh_kv, dextents<int32_t, 2>(256, 32));
    auto tS_full = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sh_s_p, dextents<int32_t, 2>(32, 16));

    auto cO0 = mm_pv.template get_destination_cooperative_tensor<decltype(tP_base), decltype(tV_base), float>();
    auto cO1 = mm_pv.template get_destination_cooperative_tensor<decltype(tP_base), decltype(tV_base), float>();
    #pragma unroll
    for (uint i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    for (int j0 = 0; j0 < max_seq_len; j0 += 32) {
        // 1. 256-thread coalesced load of K[j0..j0+31, 0..255] into sh_kv (8 half4s/thread, shared by 8 tokens!)
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            int idx4 = (int)tid + m * 256;
            int kr   = idx4 >> 6;
            int kc4  = idx4 & 63;
            int j    = j0 + kr;
            ((threadgroup half4 *)sh_kv)[idx4] = (j < max_seq_len)
                ? ((device const half4 *)(K + ((size_t)j * 2 + (size_t)kvh) * 256))[kc4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. NAX Q[16,256] @ K[16,256]^T -> S[16,16] (half_id=0: keys 0..15, half_id=1: keys 16..31)
        if (tok0 < (int)a.T) {
            auto cQK = mm_qk.template get_destination_cooperative_tensor<decltype(tQ_base), decltype(tK_base), float>();
            #pragma unroll
            for (uint i = 0; i < cQK.get_capacity(); ++i) {
                if (cQK.is_valid_element(i)) cQK[i] = 0.0f;
            }
            #pragma unroll
            for (int kd = 0; kd < 256; kd += 64) {
                auto sQ = tQ_base.slice(kd, 0);
                auto sK = tK_base.slice(kd, 0);
                mm_qk.run(sQ, sK, cQK);
            }
            auto sS = tS_full.slice(half_id * 16, 0);
            cQK.store(sS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax over all 32 keys for 16 rows (2 tokens x 8 Q heads)
        if (tok0 < (int)a.T) {
            const bool v0 = (j0 + (int)tiisg < seq_len0);
            const bool v1 = (j0 + (int)tiisg < seq_len1);
            float exp_row[16];
            #pragma unroll
            for (int r = 0; r < 16; r++) {
                const bool kv = (r < 8) ? v0 : v1;
                float sc = kv ? (sh_s_p[r * 32 + tiisg] * scale) : -1e30f;
                float rmax = simd_max(sc);
                float m_new = max(m_row[r], rmax);
                float eo = (m_new > -1e29f) ? exp(m_row[r] - m_new) : 0.0f;
                float w  = kv ? exp(sc - m_new) : 0.0f;
                l_row[r] = l_row[r] * eo + simd_sum(w);
                m_row[r] = m_new;
                exp_row[r] = eo;
                if (half_id == 0) sh_p_p[r * 32 + tiisg] = half(w);
            }
            #pragma unroll
            for (uint i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float eo = exp_row[idx[1]];
                    cO0[i] *= eo;
                    cO1[i] *= eo;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. 256-thread coalesced load of V[j0..j0+31, 0..255] into sh_kv (shared by 8 tokens!)
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            int idx4 = (int)tid + m * 256;
            int vr   = idx4 >> 6;
            int vc4  = idx4 & 63;
            int j    = j0 + vr;
            ((threadgroup half4 *)sh_kv)[idx4] = (j < max_seq_len)
                ? ((device const half4 *)(V + ((size_t)j * 2 + (size_t)kvh) * 256))[vc4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. NAX P[16,32] @ V[32,128] -> cO0[16,64], cO1[16,64]
        if (tok0 < (int)a.T) {
            auto sV0 = tV_base.slice(d_off + 0,  0);
            auto sV1 = tV_base.slice(d_off + 64, 0);
            mm_pv.run(tP_base, sV0, cO0);
            mm_pv.run(tP_base, sV1, cO1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Direct register-to-ANE-IOSurface epilogue: Out[4096, out_s0] FP16
    if (tok0 < (int)a.T) {
        float inv_l[16];
        #pragma unroll
        for (int r = 0; r < 16; r++) inv_l[r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        #pragma unroll
        for (uint i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                int r    = (int)idx[1];
                int my_t = tok0 + (r >> 3);
                if (my_t < (int)a.T) {
                    int qh   = kvh * 8 + (r & 7);
                    int col0 = d_off + (int)idx[0];
                    int col1 = d_off + 64 + (int)idx[0];
                    Out[(size_t)((size_t)qh * 256 + (size_t)col0) * a.out_s0 + (size_t)my_t] = half(cO0[i] * inv_l[r]);
                    Out[(size_t)((size_t)qh * 256 + (size_t)col1) * a.out_s0 + (size_t)my_t] = half(cO1[i] * inv_l[r]);
                }
            }
        }
    }
#else
    const int t0 = (int)tgpig.y * 2;
    if (kvh >= 2 || t0 >= (int)a.T) return;

    const int  t_local     = (int)(sgitg >> 1);
    const int  half_id     = (int)(sgitg & 1);
    const uint tid         = (uint)sgitg * 32u + (uint)tiisg;
    const int  my_t        = min(t0 + t_local, (int)a.T - 1);
    const int  my_seq_len  = (int)a.pos0 + my_t + 1;
    const int  max_seq_len = (int)a.pos0 + min(t0 + 1, (int)a.T - 1) + 1;
    const int  d_off       = half_id * 128;

    threadgroup half  *sh_q    = (threadgroup half  *)(shmem);
    threadgroup half  *sh_kv   = (threadgroup half  *)(shmem + 8192);
    threadgroup float *sh_s    = (threadgroup float *)(shmem + 24576);
    threadgroup half  *sh_p    = (threadgroup half  *)(shmem + 26624);
    threadgroup half  *sh_q_t  = sh_q + t_local * 2048;
    threadgroup float *sh_s_t  = sh_s + t_local * 256;
    threadgroup half  *sh_p_t  = sh_p + t_local * 256;

    #pragma unroll
    for (int m = 0; m < 8; m++) {
        int idx4 = (int)tid + m * 128;
        int tl   = idx4 >> 9;
        int rem  = idx4 & 511;
        int qh   = rem >> 6;
        int c4   = rem & 63;
        int tok  = min(t0 + tl, (int)a.T - 1);
        ((threadgroup half4 *)sh_q)[idx4] =
            ((device const half4 *)(Q + ((size_t)tok * 16 + (size_t)kvh * 8 + (size_t)qh) * 256))[c4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_row[8], l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_row[r] = -1e30f; l_row[r] = 0.0f; }

    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (int d = 0; d < 16; d++) mo[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const short fm = qsa_mma_lane_fm(tiisg);
    const short fn = qsa_mma_lane_fn(tiisg);

    for (int j0 = 0; j0 < max_seq_len; j0 += 32) {
        #pragma unroll
        for (int m = 0; m < 16; m++) {
            int idx4 = (int)tid + m * 128;
            int kr   = idx4 >> 6;
            int kc4  = idx4 & 63;
            int j    = j0 + kr;
            ((threadgroup half4 *)sh_kv)[idx4] = (j < max_seq_len)
                ? ((device const half4 *)(K + ((size_t)j * 2 + (size_t)kvh) * 256))[kc4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int bk = 0; bk < 2; bk++) {
            simdgroup_float8x8 ms = make_filled_simdgroup_matrix<float, 8>(0.0f);
            const int k_row = half_id * 16 + bk * 8;
            #pragma unroll
            for (int d = 0; d < 32; d++) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sh_q_t + d * 8, 256, 0, false);
                simdgroup_load(mk, sh_kv + k_row * 256 + d * 8, 256, 0, true);
                simdgroup_multiply_accumulate(ms, mq, mk, ms);
            }
            simdgroup_store(ms, sh_s_t + k_row, 32, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool key_valid = (j0 + (int)tiisg < my_seq_len);
        float exp_row[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            float sc = key_valid ? (sh_s_t[r * 32 + tiisg] * scale) : -1e30f;
            float rmax = simd_max(sc);
            float m_new = max(m_row[r], rmax);
            float eo = (m_new > -1e29f) ? exp(m_row[r] - m_new) : 0.0f;
            float w  = key_valid ? exp(sc - m_new) : 0.0f;
            l_row[r] = l_row[r] * eo + simd_sum(w);
            m_row[r] = m_new;
            exp_row[r] = eo;
            if (half_id == 0) sh_p_t[r * 32 + tiisg] = half(w);
        }

        const float eo_my = exp_row[fm];
        if (eo_my != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 16; d++) {
                mo[d].thread_elements()[0] *= eo_my;
                mo[d].thread_elements()[1] *= eo_my;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int m = 0; m < 16; m++) {
            int idx4 = (int)tid + m * 128;
            int vr   = idx4 >> 6;
            int vc4  = idx4 & 63;
            int j    = j0 + vr;
            ((threadgroup half4 *)sh_kv)[idx4] = (j < max_seq_len)
                ? ((device const half4 *)(V + ((size_t)j * 2 + (size_t)kvh) * 256))[vc4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mp[4];
        #pragma unroll
        for (int bk = 0; bk < 4; bk++) {
            simdgroup_load(mp[bk], sh_p_t + bk * 8, 32, 0, false);
        }
        #pragma unroll
        for (int d = 0; d < 16; d++) {
            #pragma unroll
            for (int bk = 0; bk < 4; bk++) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sh_kv + (bk * 8) * 256 + d_off + d * 8, 256, 0, false);
                simdgroup_multiply_accumulate(mo[d], mp[bk], mv, mo[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t0 + t_local < (int)a.T) {
        const float inv_l = (l_row[fm] > 0.0f) ? (1.0f / l_row[fm]) : 0.0f;
        const int qh = kvh * 8 + (int)fm;
        #pragma unroll
        for (int d = 0; d < 16; d++) {
            int c0 = d_off + d * 8 + (int)fn;
            Out[(size_t)((size_t)qh * 256 + (size_t)(c0 + 0)) * a.out_s0 + (size_t)my_t] = half(mo[d].thread_elements()[0] * inv_l);
            Out[(size_t)((size_t)qh * 256 + (size_t)(c0 + 1)) * a.out_s0 + (size_t)my_t] = half(mo[d].thread_elements()[1] * inv_l);
        }
    }
#endif
}

// Split-K Decode FlashAttention (8 K-splits -> 96 TGs for T=6 at 3K-5K ctx -> ~6x faster post-prefill decode QSA!)
// Grid: (2, T, 8), Threadgroup: (256, 1, 1)
kernel void qsa_dense_splitk_part(
        device const half   *Q       [[buffer(0)]], // [T, 16, 256]
        device const half   *K       [[buffer(1)]], // [max_ctx, 2, 256]
        device const half   *V       [[buffer(2)]], // [max_ctx, 2, 256]
        device       float  *PartO   [[buffer(3)]], // [T, 16, 8, 256]
        device       float2 *PartML  [[buffer(4)]], // [T, 16, 8] -> (m, l)
        constant QsaAttnArgs &a      [[buffer(5)]],
        uint3 tgid                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    const uint kvh   = tgid.x;
    const uint t     = tgid.y;
    const uint sp    = tgid.z;       // 0..7
    const uint sg    = tid >> 5;     // 0..7
    const uint lane  = tid & 31u;
    const uint h     = kvh * 8 + sg;
    const uint d0    = lane * 8;
    const uint end   = a.pos0 + t;
    const uint total = end + 1u;
    const uint chunk = (total + 7u) >> 3;
    const uint j_beg = sp * chunk;
    const uint j_end = min(total, j_beg + chunk);

    device const half *qp = Q + ((size_t)t * 16 + h) * 256 + d0;
    float qr[8];
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint r = 0; r < 8; r++) qr[r] = float(qp[r]);

    float m = -1e30f;
    float l = 0.0f;

    threadgroup half ks[4][256];
    threadgroup half vs[4][256];

    for (uint j0 = j_beg; j0 < j_end; j0 += 4) {
        uint cnt = min(4u, j_end - j0);
        for (uint b = 0; b < cnt; b++) {
            size_t kv_off = ((size_t)(j0 + b) * 2 + kvh) * 256 + tid;
            ks[b][tid] = K[kv_off];
            vs[b][tid] = V[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0; b < cnt; b++) {
            float dot = 0.0f;
            for (uint r = 0; r < 8; r++) dot = fma(qr[r], float(ks[b][d0 + r]), dot);
            dot = simd_sum(dot) * 0.0625f;

            float m_new = max(m, dot);
            float alpha = (m > -1e20f) ? exp(m - m_new) : 0.0f;
            float p     = exp(dot - m_new);
            l = l * alpha + p;
            m = m_new;

            for (uint r = 0; r < 8; r++) acc[r] = fma(p, float(vs[b][d0 + r]), acc[r] * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    size_t po_base = (((size_t)t * 16 + h) * 8 + sp) * 256 + d0;
    for (uint r = 0; r < 8; r++) PartO[po_base + r] = acc[r];
    if (lane == 0) PartML[((size_t)t * 16 + h) * 8 + sp] = float2(m, l);
}

// Split-K Reduce: Grid: (16, T, 1), Threadgroup: (256, 1, 1)
kernel void qsa_dense_splitk_reduce(
        device const float  *PartO   [[buffer(0)]], // [T, 16, 8, 256]
        device const float2 *PartML  [[buffer(1)]], // [T, 16, 8]
        device       half   *Out     [[buffer(2)]], // [4096, out_s0]
        constant QsaAttnArgs &a      [[buffer(3)]],
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  d                      [[thread_index_in_threadgroup]]) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    device const float2 *ml = PartML + ((size_t)t * 16 + h) * 8;
    float mmax = -1e30f;
    for (uint s = 0; s < 8; s++) {
        if (ml[s].y > 0.0f) mmax = max(mmax, ml[s].x);
    }
    float lsum = 0.0f;
    float osum = 0.0f;
    for (uint s = 0; s < 8; s++) {
        float ls = ml[s].y;
        if (ls > 0.0f) {
            float w = exp(ml[s].x - mmax);
            lsum += ls * w;
            osum += PartO[(((size_t)t * 16 + h) * 8 + s) * 256 + d] * w;
        }
    }
    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    Out[(size_t)(h * 256 + d) * a.out_s0 + t] = half(osum * inv_l);
}

// Block-4 Lightning Indexer Scorer: score[t, b] = sum_{h=0..3} max(0, dot(IQ[t,h], IK_pool[b])) * (1/sqrt(128))
// Grid: (ceil(n_blocks/32), T, 1), Threadgroup: (32, 1, 1)
kernel void qsa_score_blocks(
        device const half   *IQ     [[buffer(0)]], // [T, 4, 128]
        device const half   *IKP    [[buffer(1)]], // [max_blocks, 128]
        device       float  *Scores [[buffer(2)]], // [T, max_blocks]
        constant QsaAttnArgs &a     [[buffer(3)]],
        uint3 gid                   [[thread_position_in_grid]]) {
    const uint b = gid.x;
    const uint t = gid.y;
    if (b >= a.n_blocks || t >= a.T) return;
    const uint pos = a.pos0 + t;
    if ((b * 4 + 3) > pos) {
        Scores[(size_t)t * a.max_blocks + b] = -1e30f;
        return;
    }
    device const half *kp = IKP + (size_t)b * 128;
    float total = 0.0f;
    for (uint h = 0; h < 4; h++) {
        device const half *qp = IQ + ((size_t)t * 4 + h) * 128;
        float dot = 0.0f;
        for (uint d = 0; d < 128; d += 4) {
            dot = fma(float(qp[d+0]), float(kp[d+0]), dot);
            dot = fma(float(qp[d+1]), float(kp[d+1]), dot);
            dot = fma(float(qp[d+2]), float(kp[d+2]), dot);
            dot = fma(float(qp[d+3]), float(kp[d+3]), dot);
        }
        total += max(0.0f, dot);
    }
    Scores[(size_t)t * a.max_blocks + b] = total * 0.0883883476f; // 1 / sqrt(128)
}

// Sparse GQA FlashAttention (8 Q heads share 1 KV head in 1 TG -> 8x less K/V DRAM reads!)
// Grid: (2, T, 1), Threadgroup: (256, 1, 1)
kernel void qsa_sparse_attn(
        device const half   *Q      [[buffer(0)]], // [T, 16, 256]
        device const half   *K      [[buffer(1)]], // [max_ctx, 2, 256]
        device const half   *V      [[buffer(2)]], // [max_ctx, 2, 256]
        device const int    *Sel    [[buffer(3)]], // [T, 2056]
        device const int    *NSel   [[buffer(4)]], // [T]
        device       half   *Out    [[buffer(5)]], // [4096, out_s0]
        constant QsaAttnArgs &a     [[buffer(6)]],
        uint3 tgid                  [[threadgroup_position_in_grid]],
        uint  tid                   [[thread_index_in_threadgroup]]) {
    const uint kvh  = tgid.x;
    const uint t    = tgid.y;
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    const uint h    = kvh * 8 + sg;
    const uint d0   = lane * 8;
    const int  n    = NSel[t];

    device const half *qp = Q + ((size_t)t * 16 + h) * 256 + d0;
    float qr[8];
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint r = 0; r < 8; r++) qr[r] = float(qp[r]);

    float m = -1e30f;
    float l = 0.0f;
    device const int *sp = Sel + (size_t)t * 2056;

    threadgroup half ks[4][256];
    threadgroup half vs[4][256];

    for (int i0 = 0; i0 < n; i0 += 4) {
        int cnt = min(4, n - i0);
        for (int b = 0; b < cnt; b++) {
            uint j = (uint)sp[i0 + b];
            size_t kv_off = ((size_t)j * 2 + kvh) * 256 + tid;
            ks[b][tid] = K[kv_off];
            vs[b][tid] = V[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int b = 0; b < cnt; b++) {
            float dot = 0.0f;
            for (uint r = 0; r < 8; r++) dot = fma(qr[r], float(ks[b][d0 + r]), dot);
            dot = simd_sum(dot) * 0.0625f;

            float m_new = max(m, dot);
            float alpha = exp(m - m_new);
            float p     = exp(dot - m_new);
            l = l * alpha + p;
            m = m_new;

            for (uint r = 0; r < 8; r++) acc[r] = fma(p, float(vs[b][d0 + r]), acc[r] * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint c_base = h * 256 + d0;
    for (uint r = 0; r < 8; r++) Out[(size_t)(c_base + r) * a.out_s0 + t] = half(acc[r] * inv_l);
}
)";

struct QsaAttnArgsHost {
    uint32_t pos0;
    uint32_t T;
    uint32_t max_ctx;
    uint32_t n_blocks;
    uint32_t max_blocks;
    uint32_t out_s0;
};

struct QsaPackArgsHost {
    uint32_t pos0;
    uint32_t T;
    uint32_t T_pad8;
    uint32_t q_s0;
    uint32_t q_s1;
    uint32_t k_s0;
    uint32_t k_s1;
    uint32_t v_s0;
    uint32_t v_s1;
};

void q4h_qsa_init(q4h_engine_t *eng, int max_ctx) {
    q4h_qsa_init_mask(eng, max_ctx, ~0ULL);
}

void q4h_qsa_init_mask(q4h_engine_t *eng, int max_ctx, uint64_t ane_layer_mask) {
    if (!eng || max_ctx <= 0) return;
    eng->qsa_max_ctx = max_ctx;
    eng->qsa_max_blocks = (max_ctx + 3) / 4;

    NSError *err = nil;
    id<MTLLibrary> lib = nil;
    eng->qsa_has_nax = false;
    if (eng->has_nax) {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = (MTLLanguageVersion)(4 << 16);
        opts.preprocessorMacros = @{ @"Q4_HAS_TENSOR": @(1) };
        lib = [eng->dev newLibraryWithSource:kQsaMetalSrc options:opts error:&err];
        if (lib) {
            eng->qsa_has_nax = true;
        } else {
            fprintf(stderr, "[q4h_qsa] WARN Metal 4 NAX compile failed (%s), falling back to Metal 3\n",
                    err ? err.localizedDescription.UTF8String : "");
        }
    }
    if (!lib) {
        lib = [eng->dev newLibraryWithSource:kQsaMetalSrc options:nil error:&err];
    }
    if (!lib) {
        fprintf(stderr, "[q4h_qsa] FATAL Metal compile: %s\n", err.localizedDescription.UTF8String);
        return;
    }
    eng->pso_qsa_pack        = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_pack_qkv"] error:&err];
    eng->pso_qsa_pack_dec    = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_pack_decode"] error:&err];
    eng->pso_qsa_pack_kv     = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_pack_kv_only"] error:&err];
    eng->pso_qsa_dense       = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_dense_attn"] error:&err];
    eng->pso_qsa_prefill     = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_prefill_attn_mma"] error:&err];
    eng->pso_qsa_splitk_part = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_dense_splitk_part"] error:&err];
    eng->pso_qsa_splitk_red  = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_dense_splitk_reduce"] error:&err];
    eng->pso_qsa_score       = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_score_blocks"] error:&err];
    eng->pso_qsa_sparse      = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"qsa_sparse_attn"] error:&err];
    eng->qsa_buf_splitk_o    = [eng->dev newBufferWithLength:(size_t)8 * 16 * 8 * 256 * sizeof(float) options:MTLResourceStorageModeShared];
    eng->qsa_buf_splitk_ml   = [eng->dev newBufferWithLength:(size_t)8 * 16 * 8 * 2 * sizeof(float)   options:MTLResourceStorageModeShared];

    const bool need_ik = (max_ctx > 6144);
    const int qsa_layers[11] = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40};
    int n_alloc_qsa = 0;
    auto alloc_lazy_kv = [&](size_t bytes) -> id<MTLBuffer> {
        size_t al = (bytes + 16383ULL) & ~16383ULL;
        void *p = ::mmap(nullptr, al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) return [eng->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b = [eng->dev newBufferWithBytesNoCopy:p length:al options:MTLResourceStorageModeShared
                                                 deallocator:^(void *ptr, NSUInteger l) { ::munmap(ptr, l); }];
        if (!b) { ::munmap(p, al); return [eng->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; }
        return b;
    };
    for (int s = 0; s < 11; s++) {
        bool want = ((ane_layer_mask & (1ULL << qsa_layers[s])) != 0);
        if (want) {
            // Lazy demand-paged anonymous mmap: 0 MB wired for untouched positions up to max_ctx=5120!
            eng->qsa_k_cache[s] = alloc_lazy_kv((size_t)(max_ctx + 32) * 2 * 256 * sizeof(uint16_t));
            eng->qsa_v_cache[s] = alloc_lazy_kv((size_t)(max_ctx + 32) * 2 * 256 * sizeof(uint16_t));
            if (need_ik) {
                eng->qsa_ik_raw[s]  = [eng->dev newBufferWithLength:(size_t)max_ctx * 128 * sizeof(uint16_t)     options:MTLResourceStorageModeShared];
                eng->qsa_ik_pool[s] = [eng->dev newBufferWithLength:(size_t)eng->qsa_max_blocks * 128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            }
            n_alloc_qsa++;
        } else {
            eng->qsa_k_cache[s] = nil;
            eng->qsa_v_cache[s] = nil;
            eng->qsa_ik_raw[s]  = nil;
            eng->qsa_ik_pool[s] = nil;
        }

        char key[64];
        snprintf(key, sizeof(key), "blk.%d.indexer.k_norm.weight", qsa_layers[s]);
        eng->qsa_k_norm[s].assign(128, 1.0f);
        auto it = eng->small_map.find(key);
        if (it != eng->small_map.end()) {
            memcpy(eng->qsa_k_norm[s].data(), (const uint8_t *)eng->small_mmap + it->second.offset, 128 * sizeof(float));
        }
    }
    eng->qsa_buf_q      = [eng->dev newBufferWithLength:(size_t)((Q4_MAX_T + 7) & ~7) * 16 * 256 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    eng->qsa_buf_out    = [eng->dev newBufferWithLength:(size_t)Q4_MAX_T * 16 * 256 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    if (need_ik) {
        eng->qsa_buf_iq     = [eng->dev newBufferWithLength:(size_t)Q4_MAX_T * 4  * 128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        eng->qsa_buf_scores = [eng->dev newBufferWithLength:(size_t)Q4_MAX_T * eng->qsa_max_blocks * sizeof(float) options:MTLResourceStorageModeShared];
        eng->qsa_buf_sel    = [eng->dev newBufferWithLength:(size_t)Q4_MAX_T * 2056 * sizeof(int32_t) options:MTLResourceStorageModeShared];
        eng->qsa_buf_nsel   = [eng->dev newBufferWithLength:(size_t)Q4_MAX_T * sizeof(int32_t) options:MTLResourceStorageModeShared];
    }

    double mb = ((double)n_alloc_qsa * ((double)max_ctx * (2 * 256 * 2 + 2 * 256 * 2 + (need_ik ? 128 * 2 : 0)) + (need_ik ? (double)eng->qsa_max_blocks * 128 * 2 : 0))) / (1024.0 * 1024.0);
    printf("[ANEMLL-FORGE Qwen4 M6] Initialized 96K Metal QSA KV+Indexer Cache: max_ctx=%d (%d/11 ANE layers, %.1f MiB, NAX-8tok=%d)\n",
           max_ctx, n_alloc_qsa, mb, (int)eng->qsa_has_nax);
    fflush(stdout);
}

void q4h_qsa_reset(q4h_engine_t *eng) {
    if (!eng) return;
    // Reclaim demand-paged ANE QSA KV pages back to XNU after long prefill/conversation!
    for (int s = 0; s < 11; s++) {
        if (eng->qsa_k_cache[s]) ::madvise(eng->qsa_k_cache[s].contents, eng->qsa_k_cache[s].length, MADV_FREE);
        if (eng->qsa_v_cache[s]) ::madvise(eng->qsa_v_cache[s].contents, eng->qsa_v_cache[s].length, MADV_FREE);
    }
}

void q4h_qsa_truncate(q4h_engine_t *eng, int qsa_slot, int n_keep) {
    (void)eng; (void)qsa_slot; (void)n_keep; // pos0 tracks valid prefix!
}

static void qsa_compute_pooled_block(q4h_engine_t *eng, int s, int blk) {
    const uint16_t *ik_raw = (const uint16_t *)eng->qsa_ik_raw[s].contents;
    uint16_t *ik_pool = (uint16_t *)eng->qsa_ik_pool[s].contents + (size_t)blk * 128;
    const float *kn = eng->qsa_k_norm[s].data();

    float m[128];
    for (int d = 0; d < 128; d++) {
        float acc = 0.0f;
        for (int i = 0; i < 4; i++) acc += fp16_to_f32(ik_raw[((size_t)blk * 4 + i) * 128 + d]);
        m[d] = acc * 0.25f;
    }
    float ss = 0.0f;
    for (int d = 0; d < 128; d++) ss += m[d] * m[d];
    float inv = 1.0f / sqrtf(ss / 128.0f + Q4_EPS);
    for (int d = 0; d < 128; d++) m[d] = m[d] * inv * kn[d];

    // Partial RoPE (ROT=64, BASE=1e7) rotated to first member pos = blk * 4
    constexpr int ROT = 64;
    constexpr double BASE = 10000000.0;
    double p = (double)(blk * 4);
    for (int i = 0; i < ROT / 2; i++) {
        double ang = p / pow(BASE, (2.0 * i) / (double)ROT);
        float cv = (float)cos(ang), sv = (float)sin(ang);
        float x0 = m[i], x1 = m[i + ROT / 2];
        m[i]           = x0 * cv - x1 * sv;
        m[i + ROT / 2] = x1 * cv + x0 * sv;
    }
    for (int d = 0; d < 128; d++) ik_pool[d] = f32_to_fp16(m[d]);
}

void q4h_qsa_append_kv_only(
        q4h_engine_t *eng, int qsa_slot, int pos0, int T,
        const void *k_fp16,  int k_s0,  int k_s1,
        const void *v_fp16,  int v_s0,  int v_s1,
        const void *ik_fp16, int ik_s0) {
    const uint16_t *ks  = (const uint16_t *)k_fp16;
    const uint16_t *vs  = (const uint16_t *)v_fp16;
    const uint16_t *iks = (const uint16_t *)ik_fp16;
    uint16_t *kc  = (uint16_t *)eng->qsa_k_cache[qsa_slot].contents;
    uint16_t *vc  = (uint16_t *)eng->qsa_v_cache[qsa_slot].contents;
    uint16_t *ikr = eng->qsa_ik_raw[qsa_slot] ? (uint16_t *)eng->qsa_ik_raw[qsa_slot].contents : nullptr;
    for (int t = 0; t < T; t++) {
        int pos = pos0 + t;
        for (int h = 0; h < 2; h++) {
            memcpy(kc + ((size_t)pos * 2 + h) * 256, ks + (size_t)t * k_s0 + (size_t)h * k_s1, 256 * sizeof(uint16_t));
            memcpy(vc + ((size_t)pos * 2 + h) * 256, vs + (size_t)t * v_s0 + (size_t)h * v_s1, 256 * sizeof(uint16_t));
        }
        if (ikr) memcpy(ikr + (size_t)pos * 128, iks + (size_t)t * ik_s0, 128 * sizeof(uint16_t));
    }
    if (eng->qsa_max_ctx > 6144) {
        int blk_first = pos0 / 4;
        int blk_last  = (pos0 + T) / 4 - 1;
        for (int b = blk_first; b <= blk_last; b++) {
            qsa_compute_pooled_block(eng, qsa_slot, b);
        }
    }
}

void q4h_qsa_attend_wait(q4h_engine_t *eng) {
    if (!eng || !eng->pending_qsa_cb) return;
    id<MTLCommandBuffer> cb = eng->pending_qsa_cb;
    eng->pending_qsa_cb = nil;
    [cb waitUntilCompleted];
    if (eng->pending_qsa_out_fb && eng->pending_qsa_out_dst) {
        memcpy(eng->pending_qsa_out_dst, eng->pending_qsa_out_fb.contents, eng->pending_qsa_out_bytes);
    }
    eng->pending_qsa_out_fb = nil;
    eng->pending_qsa_out_dst = nullptr;
    eng->pending_qsa_out_bytes = 0;
    eng->qsa_pf_calls++;
    eng->qsa_pf_wall_ms += (CFAbsoluteTimeGetCurrent() - eng->pending_qsa_t0) * 1000.0;
    if (cb.GPUEndTime > cb.GPUStartTime) {
        eng->qsa_pf_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
}

void q4h_qsa_attend_async(
        q4h_engine_t *eng, int qsa_slot, int pos0, int T,
        const void *q_fp16,  int q_s0,  int q_s1,
        const void *k_fp16,  int k_s0,  int k_s1,
        const void *v_fp16,  int v_s0,  int v_s1,
        const void *iq_fp16, int iq_s0, int iq_s1,
        const void *ik_fp16, int ik_s0,
        void       *out_fp16, int out_s0) {
    q4h_qsa_attend_wait(eng);
    const int end_pos = pos0 + T - 1;
    const bool use_sparse = (end_pos + 1 > 6144);
    const bool need_ik = (eng->qsa_max_ctx > 6144);

    if (!use_sparse && !need_ik && T >= 16 && eng->qsa_has_nax && eng->pso_qsa_pack && eng->pso_qsa_prefill) {
        eng->pending_qsa_t0 = CFAbsoluteTimeGetCurrent();
        const uint32_t T_pad8 = (uint32_t)((T + 7) & ~7);
        size_t q_bytes   = ((size_t)(T - 1) * q_s0 + 15 * (size_t)q_s1 + 256) * sizeof(uint16_t);
        size_t k_bytes   = ((size_t)(T - 1) * k_s0 +  1 * (size_t)k_s1 + 256) * sizeof(uint16_t);
        size_t v_bytes   = ((size_t)(T - 1) * v_s0 +  1 * (size_t)v_s1 + 256) * sizeof(uint16_t);
        size_t out_bytes = (size_t)4096 * out_s0 * sizeof(uint16_t);

        id<MTLBuffer> bufQ   = get_cached_ane_buf(eng, q_fp16, q_bytes);
        id<MTLBuffer> bufK   = get_cached_ane_buf(eng, k_fp16, k_bytes);
        id<MTLBuffer> bufV   = get_cached_ane_buf(eng, v_fp16, v_bytes);
        id<MTLBuffer> bufOut = get_cached_ane_buf(eng, out_fp16, out_bytes);
        if (!bufQ)   bufQ   = [eng->dev newBufferWithBytes:q_fp16 length:q_bytes options:MTLResourceStorageModeShared];
        if (!bufK)   bufK   = [eng->dev newBufferWithBytes:k_fp16 length:k_bytes options:MTLResourceStorageModeShared];
        if (!bufV)   bufV   = [eng->dev newBufferWithBytes:v_fp16 length:v_bytes options:MTLResourceStorageModeShared];
        bool out_fallback = (bufOut == nil);
        if (out_fallback) bufOut = [eng->dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

        QsaPackArgsHost pargs = {
            (uint32_t)pos0, (uint32_t)T, T_pad8,
            (uint32_t)q_s0, (uint32_t)q_s1,
            (uint32_t)k_s0, (uint32_t)k_s1,
            (uint32_t)v_s0, (uint32_t)v_s1,
        };
        QsaAttnArgsHost args = {
            (uint32_t)pos0, (uint32_t)T, (uint32_t)eng->qsa_max_ctx,
            (uint32_t)((end_pos + 1) / 4), (uint32_t)eng->qsa_max_blocks, (uint32_t)out_s0,
        };

        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:eng->pso_qsa_pack];
        [enc setBuffer:bufQ                        offset:0 atIndex:0];
        [enc setBuffer:bufK                        offset:0 atIndex:1];
        [enc setBuffer:bufV                        offset:0 atIndex:2];
        [enc setBuffer:eng->qsa_buf_q              offset:0 atIndex:3];
        [enc setBuffer:eng->qsa_k_cache[qsa_slot]  offset:0 atIndex:4];
        [enc setBuffer:eng->qsa_v_cache[qsa_slot]  offset:0 atIndex:5];
        [enc setBytes:&pargs length:sizeof(pargs)  atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 20, T_pad8) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:eng->pso_qsa_prefill];
        [enc setBuffer:eng->qsa_buf_q              offset:0 atIndex:0];
        [enc setBuffer:eng->qsa_k_cache[qsa_slot]  offset:0 atIndex:1];
        [enc setBuffer:eng->qsa_v_cache[qsa_slot]  offset:0 atIndex:2];
        [enc setBuffer:bufOut                      offset:0 atIndex:3];
        [enc setBytes:&args length:sizeof(args)    atIndex:4];
        [enc setThreadgroupMemoryLength:28672 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)(T_pad8 / 8), 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [enc endEncoding];
        [cb commit];
        eng->pending_qsa_cb = cb;
        if (out_fallback) {
            eng->pending_qsa_out_fb = bufOut;
            eng->pending_qsa_out_dst = out_fp16;
            eng->pending_qsa_out_bytes = out_bytes;
        }
        return;
    }

    q4h_qsa_attend(eng, qsa_slot, pos0, T,
                   q_fp16, q_s0, q_s1, k_fp16, k_s0, k_s1, v_fp16, v_s0, v_s1,
                   iq_fp16, iq_s0, iq_s1, ik_fp16, ik_s0, out_fp16, out_s0);
}

void q4h_qsa_attend(
        q4h_engine_t *eng, int qsa_slot, int pos0, int T,
        const void *q_fp16,  int q_s0,  int q_s1,
        const void *k_fp16,  int k_s0,  int k_s1,
        const void *v_fp16,  int v_s0,  int v_s1,
        const void *iq_fp16, int iq_s0, int iq_s1,
        const void *ik_fp16, int ik_s0,
        void       *out_fp16, int out_s0) {
    const uint16_t *qs  = (const uint16_t *)q_fp16;
    const uint16_t *ks  = (const uint16_t *)k_fp16;
    const uint16_t *vs  = (const uint16_t *)v_fp16;
    const uint16_t *iqs = (const uint16_t *)iq_fp16;
    const uint16_t *iks = (const uint16_t *)ik_fp16;

    const int end_pos = pos0 + T - 1;
    const bool use_sparse = (end_pos + 1 > 6144);
    const bool need_ik = (eng->qsa_max_ctx > 6144);

    // Fast Zero-Copy GPU Path for Metal 4 NAX 8-Token/TG Prefill (ZERO CPU memcpy, 4x less KV DRAM traffic!)
    if (!use_sparse && !need_ik && T >= 16 && eng->qsa_has_nax && eng->pso_qsa_pack && eng->pso_qsa_prefill) {
        double tw0 = CFAbsoluteTimeGetCurrent();
        const uint32_t T_pad8 = (uint32_t)((T + 7) & ~7);
        size_t q_bytes   = ((size_t)(T - 1) * q_s0 + 15 * (size_t)q_s1 + 256) * sizeof(uint16_t);
        size_t k_bytes   = ((size_t)(T - 1) * k_s0 +  1 * (size_t)k_s1 + 256) * sizeof(uint16_t);
        size_t v_bytes   = ((size_t)(T - 1) * v_s0 +  1 * (size_t)v_s1 + 256) * sizeof(uint16_t);
        size_t out_bytes = (size_t)4096 * out_s0 * sizeof(uint16_t);

        id<MTLBuffer> bufQ   = get_cached_ane_buf(eng, q_fp16, q_bytes);
        id<MTLBuffer> bufK   = get_cached_ane_buf(eng, k_fp16, k_bytes);
        id<MTLBuffer> bufV   = get_cached_ane_buf(eng, v_fp16, v_bytes);
        id<MTLBuffer> bufOut = get_cached_ane_buf(eng, out_fp16, out_bytes);
        if (!bufQ)   bufQ   = [eng->dev newBufferWithBytes:q_fp16 length:q_bytes options:MTLResourceStorageModeShared];
        if (!bufK)   bufK   = [eng->dev newBufferWithBytes:k_fp16 length:k_bytes options:MTLResourceStorageModeShared];
        if (!bufV)   bufV   = [eng->dev newBufferWithBytes:v_fp16 length:v_bytes options:MTLResourceStorageModeShared];
        bool out_fallback = (bufOut == nil);
        if (out_fallback) bufOut = [eng->dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

        QsaPackArgsHost pargs = {
            (uint32_t)pos0, (uint32_t)T, T_pad8,
            (uint32_t)q_s0, (uint32_t)q_s1,
            (uint32_t)k_s0, (uint32_t)k_s1,
            (uint32_t)v_s0, (uint32_t)v_s1,
        };
        QsaAttnArgsHost args = {
            (uint32_t)pos0, (uint32_t)T, (uint32_t)eng->qsa_max_ctx,
            (uint32_t)((end_pos + 1) / 4), (uint32_t)eng->qsa_max_blocks, (uint32_t)out_s0,
        };

        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:eng->pso_qsa_pack];
        [enc setBuffer:bufQ                        offset:0 atIndex:0];
        [enc setBuffer:bufK                        offset:0 atIndex:1];
        [enc setBuffer:bufV                        offset:0 atIndex:2];
        [enc setBuffer:eng->qsa_buf_q              offset:0 atIndex:3];
        [enc setBuffer:eng->qsa_k_cache[qsa_slot]  offset:0 atIndex:4];
        [enc setBuffer:eng->qsa_v_cache[qsa_slot]  offset:0 atIndex:5];
        [enc setBytes:&pargs length:sizeof(pargs)  atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 20, T_pad8) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:eng->pso_qsa_prefill];
        [enc setBuffer:eng->qsa_buf_q              offset:0 atIndex:0];
        [enc setBuffer:eng->qsa_k_cache[qsa_slot]  offset:0 atIndex:1];
        [enc setBuffer:eng->qsa_v_cache[qsa_slot]  offset:0 atIndex:2];
        [enc setBuffer:bufOut                      offset:0 atIndex:3];
        [enc setBytes:&args length:sizeof(args)    atIndex:4];
        [enc setThreadgroupMemoryLength:28672 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)(T_pad8 / 8), 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (out_fallback) memcpy(out_fp16, bufOut.contents, out_bytes);
        eng->qsa_pf_calls++;
        eng->qsa_pf_wall_ms += (CFAbsoluteTimeGetCurrent() - tw0) * 1000.0;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            eng->qsa_pf_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        return;
    }

    uint16_t *kc  = (uint16_t *)eng->qsa_k_cache[qsa_slot].contents;
    uint16_t *vc  = (uint16_t *)eng->qsa_v_cache[qsa_slot].contents;
    uint16_t *ikr = (uint16_t *)eng->qsa_ik_raw[qsa_slot].contents;
    uint16_t *qd  = (uint16_t *)eng->qsa_buf_q.contents;

    // 1. Append K, V, IK_raw into KV cache + copy Q into contiguous Metal buffer (parallel when T >= 64!)
    auto copy_t = ^(size_t t) {
        int pos = pos0 + (int)t;
        for (int h = 0; h < 2; h++) {
            memcpy(kc + ((size_t)pos * 2 + h) * 256, ks + t * (size_t)k_s0 + (size_t)h * k_s1, 256 * sizeof(uint16_t));
            memcpy(vc + ((size_t)pos * 2 + h) * 256, vs + t * (size_t)v_s0 + (size_t)h * v_s1, 256 * sizeof(uint16_t));
        }
        if (need_ik) {
            memcpy(ikr + (size_t)pos * 128, iks + t * (size_t)ik_s0, 128 * sizeof(uint16_t));
        }
        for (int h = 0; h < 16; h++) {
            memcpy(qd + (t * 16 + h) * 256, qs + t * (size_t)q_s0 + (size_t)h * q_s1, 256 * sizeof(uint16_t));
        }
    };
    if (T >= 64) {
        dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), copy_t);
    } else {
        for (int t = 0; t < T; t++) copy_t((size_t)t);
    }

    // 2. Pool any newly completed 4-token blocks ONLY when sparse (> 6144 ctx) can trigger!
    if (need_ik) {
        int blk_first = pos0 / 4;
        int blk_last  = (pos0 + T) / 4 - 1;
        for (int b = blk_first; b <= blk_last; b++) {
            qsa_compute_pooled_block(eng, qsa_slot, b);
        }
    }

    QsaAttnArgsHost args = {
        (uint32_t)pos0,
        (uint32_t)T,
        (uint32_t)eng->qsa_max_ctx,
        (uint32_t)((end_pos + 1) / 4),
        (uint32_t)eng->qsa_max_blocks,
        (uint32_t)out_s0,
    };

    size_t out_bytes = (size_t)4096 * out_s0 * sizeof(uint16_t);
    id<MTLBuffer> bufAneOut = get_cached_ane_buf(eng, out_fp16, out_bytes);
    bool out_fallback = (bufAneOut == nil);
    if (out_fallback) bufAneOut = [eng->dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

    if (!use_sparse) {
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (T >= 16 && eng->pso_qsa_prefill) {
            if (eng->qsa_has_nax) {
                // Pack Q to [2, T_pad8, 8, 256] when need_ik=true (96K M6 path)
                const uint32_t T_pad8 = (uint32_t)((T + 7) & ~7);
                uint16_t *qtmp = (uint16_t *)eng->qsa_buf_out.contents;
                memcpy(qtmp, qd, (size_t)T * 16 * 256 * sizeof(uint16_t));
                memset(qd, 0, (size_t)T_pad8 * 16 * 256 * sizeof(uint16_t));
                for (int t = 0; t < T; t++) {
                    for (int kvh = 0; kvh < 2; kvh++) {
                        memcpy(qd + ((size_t)kvh * T_pad8 + (size_t)t) * 8 * 256,
                               qtmp + ((size_t)t * 16 + (size_t)kvh * 8) * 256,
                               8 * 256 * sizeof(uint16_t));
                    }
                }
                [enc setComputePipelineState:eng->pso_qsa_prefill];
                [enc setBuffer:eng->qsa_buf_q               offset:0 atIndex:0];
                [enc setBuffer:eng->qsa_k_cache[qsa_slot]   offset:0 atIndex:1];
                [enc setBuffer:eng->qsa_v_cache[qsa_slot]   offset:0 atIndex:2];
                [enc setBuffer:bufAneOut                    offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc setThreadgroupMemoryLength:28672 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)(T_pad8 / 8), 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            } else {
                [enc setComputePipelineState:eng->pso_qsa_prefill];
                [enc setBuffer:eng->qsa_buf_q               offset:0 atIndex:0];
                [enc setBuffer:eng->qsa_k_cache[qsa_slot]   offset:0 atIndex:1];
                [enc setBuffer:eng->qsa_v_cache[qsa_slot]   offset:0 atIndex:2];
                [enc setBuffer:bufAneOut                    offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc setThreadgroupMemoryLength:27648 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)((T + 1) / 2), 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
        } else if (T <= 8 && end_pos >= 512 && eng->pso_qsa_splitk_part && eng->pso_qsa_splitk_red) {
            [enc setComputePipelineState:eng->pso_qsa_splitk_part];
            [enc setBuffer:eng->qsa_buf_q               offset:0 atIndex:0];
            [enc setBuffer:eng->qsa_k_cache[qsa_slot]   offset:0 atIndex:1];
            [enc setBuffer:eng->qsa_v_cache[qsa_slot]   offset:0 atIndex:2];
            [enc setBuffer:eng->qsa_buf_splitk_o        offset:0 atIndex:3];
            [enc setBuffer:eng->qsa_buf_splitk_ml       offset:0 atIndex:4];
            [enc setBytes:&args length:sizeof(args) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)T, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:eng->pso_qsa_splitk_red];
            [enc setBuffer:eng->qsa_buf_splitk_o        offset:0 atIndex:0];
            [enc setBuffer:eng->qsa_buf_splitk_ml       offset:0 atIndex:1];
            [enc setBuffer:bufAneOut                    offset:0 atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(16, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:eng->pso_qsa_dense];
            [enc setBuffer:eng->qsa_buf_q               offset:0 atIndex:0];
            [enc setBuffer:eng->qsa_k_cache[qsa_slot]   offset:0 atIndex:1];
            [enc setBuffer:eng->qsa_v_cache[qsa_slot]   offset:0 atIndex:2];
            [enc setBuffer:bufAneOut                    offset:0 atIndex:3];
            [enc setBytes:&args length:sizeof(args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        q4h_commit_and_wait_fast(eng, cb);
    } else {
        // 3a. Copy IQ into contiguous Metal buffer and score all pooled blocks on GPU
        uint16_t *iqd = (uint16_t *)eng->qsa_buf_iq.contents;
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < 4; h++) {
                memcpy(iqd + ((size_t)t * 4 + h) * 128, iqs + (size_t)t * iq_s0 + (size_t)h * iq_s1, 128 * sizeof(uint16_t));
            }
        }
        {
            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:eng->pso_qsa_score];
            [enc setBuffer:eng->qsa_buf_iq              offset:0 atIndex:0];
            [enc setBuffer:eng->qsa_ik_pool[qsa_slot]   offset:0 atIndex:1];
            [enc setBuffer:eng->qsa_buf_scores          offset:0 atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((args.n_blocks + 31) / 32, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        // 3b. Parallel top-512 block selection + trailing incomplete block per token!
        const float *scores = (const float *)eng->qsa_buf_scores.contents;
        int32_t *sel  = (int32_t *)eng->qsa_buf_sel.contents;
        int32_t *nsel = (int32_t *)eng->qsa_buf_nsel.contents;
        int max_blocks = eng->qsa_max_blocks;
        int n_thr = std::min(12, T);
        auto do_topk = ^(size_t w) {
            std::vector<int> idx_buf;
            for (int t = (int)w; t < T; t += n_thr) {
                int pos = pos0 + t;
                int n_vis_blk = (pos + 1) / 4;
                int32_t *sp = sel + (size_t)t * 2056;
                int cnt = 0;
                if (n_vis_blk <= 512) {
                    for (int j = 0; j <= pos; j++) sp[cnt++] = j;
                } else {
                    const float *sc = scores + (size_t)t * max_blocks;
                    idx_buf.resize(n_vis_blk);
                    for (int b = 0; b < n_vis_blk; b++) idx_buf[b] = b;
                    std::nth_element(idx_buf.begin(), idx_buf.begin() + 512, idx_buf.end(),
                                     [sc](int a, int b) { return sc[a] > sc[b]; });
                    std::sort(idx_buf.begin(), idx_buf.begin() + 512);
                    for (int i = 0; i < 512; i++) {
                        int b0 = idx_buf[i] * 4;
                        sp[cnt++] = b0 + 0;
                        sp[cnt++] = b0 + 1;
                        sp[cnt++] = b0 + 2;
                        sp[cnt++] = b0 + 3;
                    }
                    for (int j = n_vis_blk * 4; j <= pos; j++) sp[cnt++] = j;
                }
                nsel[t] = cnt;
            }
        };
        if (n_thr == 1) do_topk(0);
        else dispatch_apply((size_t)n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), do_topk);

        // 3c. Run sparse FlashAttention directly into ANE attn_o IOSurface (zero CPU transpose!)
        {
            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:eng->pso_qsa_sparse];
            [enc setBuffer:eng->qsa_buf_q               offset:0 atIndex:0];
            [enc setBuffer:eng->qsa_k_cache[qsa_slot]   offset:0 atIndex:1];
            [enc setBuffer:eng->qsa_v_cache[qsa_slot]   offset:0 atIndex:2];
            [enc setBuffer:eng->qsa_buf_sel             offset:0 atIndex:3];
            [enc setBuffer:eng->qsa_buf_nsel            offset:0 atIndex:4];
            [enc setBuffer:bufAneOut                    offset:0 atIndex:5];
            [enc setBytes:&args length:sizeof(args) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    if (out_fallback) memcpy(out_fp16, bufAneOut.contents, out_bytes);
}

void q4h_argmax_fp16(const void *logits_fp16, int T, int row_stride, int vocab, int32_t *out_ids) {
    const __fp16 *lg = (const __fp16 *)logits_fp16;
    auto do_row = ^(size_t t) {
        const __fp16 *row = lg + t * (size_t)row_stride;
        __fp16 best_v = (__fp16)-65504.0f;
        int32_t best_i = 0;
        for (int v = 0; v < vocab; v++) {
            __fp16 val = row[v];
            if (val > best_v) { best_v = val; best_i = v; }
        }
        out_ids[t] = best_i;
    };
    if (T <= 1) { if (T == 1) do_row(0); }
    else        { dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), do_row); }
}

void q4h_argmax_fp16_with_margin(const void *logits_fp16, int row_stride, int vocab, int32_t *out_id, float *out_margin) {
    (void)row_stride;
    const __fp16 *row = (const __fp16 *)logits_fp16;
    __fp16 best1 = (__fp16)-65504.0f, best2 = (__fp16)-65504.0f;
    int32_t best_i = 0;
    for (int v = 0; v < vocab; v++) {
        __fp16 val = row[v];
        if (val > best1) { best2 = best1; best1 = val; best_i = v; }
        else if (val > best2) { best2 = val; }
    }
    *out_id = best_i;
    *out_margin = (float)best1 - (float)best2;
}

void q4h_copy_logits_row_f32(const void *logits_fp16, int row_idx, int row_stride, int vocab, float *out_f32) {
    const uint16_t *row = (const uint16_t *)logits_fp16 + (size_t)row_idx * row_stride;
    for (int v = 0; v < vocab; v++) out_f32[v] = fp16_to_f32(row[v]);
}

int q4h_vocab_size(q4h_engine_t *eng) {
    return (eng && eng->tok.vocab_size() > 0) ? eng->tok.vocab_size() : 248320;
}

void *q4h_get_metal_device(q4h_engine_t *eng) {
    return eng ? (__bridge void *)eng->dev : nullptr;
}

void *q4h_get_metal_queue(q4h_engine_t *eng) {
    return eng ? (__bridge void *)eng->queue : nullptr;
}

void q4h_register_metal_buf(q4h_engine_t *eng, const void *ptr, void *mtl_buf) {
    if (!eng || !ptr || !mtl_buf) return;
    std::lock_guard<std::mutex> lk(eng->surf_buf_mu);
    eng->surf_buf_cache[ptr] = (__bridge id<MTLBuffer>)mtl_buf;
}

void q4h_qsa_attend_stream(
        q4h_engine_t *eng, int qsa_slot, int pos0, int T,
        const void *q_fp16,  int q_s0,  int q_s1,
        const void *k_fp16,  int k_s0,  int k_s1,
        const void *v_fp16,  int v_s0,  int v_s1,
        const void *iq_fp16, int iq_s0, int iq_s1,
        const void *ik_fp16, int ik_s0,
        void       *out_fp16, int out_s0) {
    const int end_pos = pos0 + T - 1;
    const bool use_sparse = (end_pos + 1 > 6144);
    const bool need_ik = (eng->qsa_max_ctx > 6144);
    if (!use_sparse && !need_ik && T <= 8 && eng->pso_qsa_pack_dec) {
        size_t q_bytes   = ((size_t)(T - 1) * q_s0 + 15 * (size_t)q_s1 + 256) * sizeof(uint16_t);
        size_t k_bytes   = ((size_t)(T - 1) * k_s0 +  1 * (size_t)k_s1 + 256) * sizeof(uint16_t);
        size_t v_bytes   = ((size_t)(T - 1) * v_s0 +  1 * (size_t)v_s1 + 256) * sizeof(uint16_t);
        size_t out_bytes = (size_t)4096 * out_s0 * sizeof(uint16_t);
        id<MTLBuffer> bufQ   = get_cached_ane_buf(eng, q_fp16, q_bytes);
        id<MTLBuffer> bufK   = get_cached_ane_buf(eng, k_fp16, k_bytes);
        id<MTLBuffer> bufV   = get_cached_ane_buf(eng, v_fp16, v_bytes);
        id<MTLBuffer> bufOut = get_cached_ane_buf(eng, out_fp16, out_bytes);
        if (bufQ && bufK && bufV && bufOut) {
            QsaPackArgsHost pargs = {
                (uint32_t)pos0, (uint32_t)T, (uint32_t)T,
                (uint32_t)q_s0, (uint32_t)q_s1,
                (uint32_t)k_s0, (uint32_t)k_s1,
                (uint32_t)v_s0, (uint32_t)v_s1,
            };
            QsaAttnArgsHost args = {
                (uint32_t)pos0, (uint32_t)T, (uint32_t)eng->qsa_max_ctx,
                (uint32_t)((end_pos + 1) / 4), (uint32_t)eng->qsa_max_blocks, (uint32_t)out_s0,
            };
            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:eng->pso_qsa_pack_dec];
            [enc setBuffer:bufQ                       offset:0 atIndex:0];
            [enc setBuffer:bufK                       offset:0 atIndex:1];
            [enc setBuffer:bufV                       offset:0 atIndex:2];
            [enc setBuffer:eng->qsa_buf_q             offset:0 atIndex:3];
            [enc setBuffer:eng->qsa_k_cache[qsa_slot] offset:0 atIndex:4];
            [enc setBuffer:eng->qsa_v_cache[qsa_slot] offset:0 atIndex:5];
            [enc setBytes:&pargs length:sizeof(pargs) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 20, (NSUInteger)T) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            if (end_pos >= 512 && eng->pso_qsa_splitk_part && eng->pso_qsa_splitk_red) {
                [enc setComputePipelineState:eng->pso_qsa_splitk_part];
                [enc setBuffer:eng->qsa_buf_q             offset:0 atIndex:0];
                [enc setBuffer:eng->qsa_k_cache[qsa_slot] offset:0 atIndex:1];
                [enc setBuffer:eng->qsa_v_cache[qsa_slot] offset:0 atIndex:2];
                [enc setBuffer:eng->qsa_buf_splitk_o      offset:0 atIndex:3];
                [enc setBuffer:eng->qsa_buf_splitk_ml     offset:0 atIndex:4];
                [enc setBytes:&args length:sizeof(args)   atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)T, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:eng->pso_qsa_splitk_red];
                [enc setBuffer:eng->qsa_buf_splitk_o      offset:0 atIndex:0];
                [enc setBuffer:eng->qsa_buf_splitk_ml     offset:0 atIndex:1];
                [enc setBuffer:bufOut                     offset:0 atIndex:2];
                [enc setBytes:&args length:sizeof(args)   atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(16, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:eng->pso_qsa_dense];
                [enc setBuffer:eng->qsa_buf_q             offset:0 atIndex:0];
                [enc setBuffer:eng->qsa_k_cache[qsa_slot] offset:0 atIndex:1];
                [enc setBuffer:eng->qsa_v_cache[qsa_slot] offset:0 atIndex:2];
                [enc setBuffer:bufOut                     offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args)   atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            return;
        }
    }
    q4h_qsa_attend(eng, qsa_slot, pos0, T,
                   q_fp16, q_s0, q_s1, k_fp16, k_s0, k_s1, v_fp16, v_s0, v_s1,
                   iq_fp16, iq_s0, iq_s1, ik_fp16, ik_s0, out_fp16, out_s0);
}

void q4h_qsa_append_kv_only_stream(
        q4h_engine_t *eng, int qsa_slot, int pos0, int T,
        const void *k_fp16,  int k_s0,  int k_s1,
        const void *v_fp16,  int v_s0,  int v_s1,
        const void *ik_fp16, int ik_s0) {
    const bool need_ik = (eng->qsa_max_ctx > 6144);
    if (!need_ik && eng->pso_qsa_pack_kv) {
        size_t k_bytes = ((size_t)(T - 1) * k_s0 + 1 * (size_t)k_s1 + 256) * sizeof(uint16_t);
        size_t v_bytes = ((size_t)(T - 1) * v_s0 + 1 * (size_t)v_s1 + 256) * sizeof(uint16_t);
        id<MTLBuffer> bufK = get_cached_ane_buf(eng, k_fp16, k_bytes);
        id<MTLBuffer> bufV = get_cached_ane_buf(eng, v_fp16, v_bytes);
        if (bufK && bufV) {
            QsaPackArgsHost pargs = {
                (uint32_t)pos0, (uint32_t)T, (uint32_t)T,
                0u, 0u, (uint32_t)k_s0, (uint32_t)k_s1, (uint32_t)v_s0, (uint32_t)v_s1,
            };
            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:eng->pso_qsa_pack_kv];
            [enc setBuffer:bufK                       offset:0 atIndex:0];
            [enc setBuffer:bufV                       offset:0 atIndex:1];
            [enc setBuffer:eng->qsa_k_cache[qsa_slot] offset:0 atIndex:2];
            [enc setBuffer:eng->qsa_v_cache[qsa_slot] offset:0 atIndex:3];
            [enc setBytes:&pargs length:sizeof(pargs) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 4, (NSUInteger)T) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            return;
        }
    }
    q4h_qsa_append_kv_only(eng, qsa_slot, pos0, T, k_fp16, k_s0, k_s1, v_fp16, v_s0, v_s1, ik_fp16, ik_s0);
}

} // extern "C"

#include "v026_context_copy.inc.mm"
#include "q4_metal4_full.inc.mm"
#include "q4_ane_prefill.inc.mm"

// ============================================================================
// 0-MB Dirty mmap(PROT_READ) Metal 4 Q5_K LM Head (frees 382 MB wired ANE RAM!)
// ============================================================================
namespace {
struct q4h_gpu_head_state {
    int            mmap_fd    = -1;
    void          *mmap_ptr   = nullptr;
    size_t         mmap_len   = 0;
    uint64_t       w_off      = 0;
    uint32_t       w_type     = 0;
    uint32_t       vocab      = 248320;
    uint32_t       row_bytes  = 0;
    id<MTLBuffer>  buf_w      = nil;
    id<MTLBuffer>  buf_h_f16  = nil; // [2048, 8] fp16 (stride=8)
    id<MTLBuffer>  buf_h_f32  = nil; // [8, 2048] f32
    id<MTLBuffer>  buf_logits = nil; // [8, 248320] f32 (~7.9 MiB)
    id<MTLBuffer>  buf_am_val = nil; // [8, 256] f32
    id<MTLBuffer>  buf_am_idx = nil; // [8, 256] i32
    id<MTLBuffer>  buf_am_out = nil; // [8] i32
    id<MTLComputePipelineState> pso_fp16_to_f32 = nil;
    id<MTLComputePipelineState> pso_mv_t1       = nil;
    id<MTLComputePipelineState> pso_mv_tN       = nil;
    id<MTLComputePipelineState> pso_mma_t6      = nil;
    int                         mma_nsg         = 8;
    id<MTLComputePipelineState> pso_argmax_s1   = nil;
    id<MTLComputePipelineState> pso_argmax_s2   = nil;

    // 0-MB dirty mmap GPU ShExp (41 layers: BF16 for blk.0..39, Q4_K for Dec7 blk.40) + GPU GDN prefix commit!
    struct ShTensorRef {
        id<MTLBuffer> buf = nil;
        uint64_t off      = 0;
        uint32_t type     = 0;
        uint32_t K        = 0;
        uint32_t N        = 0;
        uint32_t row_bytes = 0;
    };
    struct ShLayer {
        ShTensorRef gate, up, down, gate_inp;
    };
    int     gguf_mmap_fd   = -1;
    void   *gguf_mmap_ptr  = nullptr;
    size_t  gguf_mmap_len  = 0;
    int     mtp_mmap_fd    = -1;
    void   *mtp_mmap_ptr   = nullptr;
    size_t  mtp_mmap_len   = 0;
    ShLayer sh[41];
    bool    shexp_ready    = false;
    id<MTLBuffer> buf_sh_g   = nil; // [8, 512] f32
    id<MTLBuffer> buf_sh_u   = nil; // [8, 512] f32
    id<MTLBuffer> buf_sh_act = nil; // [8, 512] f32
    id<MTLBuffer> buf_sh_out = nil; // [8, 2048] f32
    id<MTLComputePipelineState> pso_bf16_t1      = nil;
    id<MTLComputePipelineState> pso_bf16_tN      = nil;
    id<MTLComputePipelineState> pso_bf16_nax     = nil;
    id<MTLComputePipelineState> pso_bf16_64x32   = nil;
    id<MTLComputePipelineState> pso_q8_0_t1      = nil;
    id<MTLComputePipelineState> pso_q8_0_tN      = nil;
    id<MTLComputePipelineState> pso_q8_0_nax     = nil;
    id<MTLComputePipelineState> pso_q8_0_64x32   = nil;
    id<MTLComputePipelineState> pso_q4k_t1       = nil;
    id<MTLComputePipelineState> pso_shexp_swiglu = nil;
    id<MTLComputePipelineState> pso_shexp_gate   = nil;
    id<MTLComputePipelineState> pso_combine_f32  = nil;
    id<MTLComputePipelineState> pso_gdn_commit   = nil;
};
// Immortal heap map so __cxa_finalize_ranges during exit() never tears down GPU head Metal objects mid-inference.
static auto &g_gpu_head = *new std::unordered_map<q4h_engine_t *, q4h_gpu_head_state>();
} // namespace

static void gpu_head_free_for(q4h_engine_t *eng) {
    auto it = g_gpu_head.find(eng);
    if (it == g_gpu_head.end()) return;
    auto &gh = it->second;
    gh.buf_w = nil;
    gh.buf_h_f16 = nil; gh.buf_h_f32 = nil; gh.buf_logits = nil;
    gh.buf_am_val = nil; gh.buf_am_idx = nil; gh.buf_am_out = nil;
    gh.buf_sh_g = nil; gh.buf_sh_u = nil; gh.buf_sh_act = nil; gh.buf_sh_out = nil;
    for (int i = 0; i < 41; i++) {
        gh.sh[i].gate.buf = nil; gh.sh[i].up.buf = nil;
        gh.sh[i].down.buf = nil; gh.sh[i].gate_inp.buf = nil;
    }
    if (gh.mmap_ptr && gh.mmap_ptr != MAP_FAILED) ::munmap(gh.mmap_ptr, gh.mmap_len);
    if (gh.mmap_fd >= 0) ::close(gh.mmap_fd);
    if (gh.gguf_mmap_ptr && gh.gguf_mmap_ptr != MAP_FAILED) ::munmap(gh.gguf_mmap_ptr, gh.gguf_mmap_len);
    if (gh.gguf_mmap_fd >= 0) ::close(gh.gguf_mmap_fd);
    if (gh.mtp_mmap_ptr && gh.mtp_mmap_ptr != MAP_FAILED) ::munmap(gh.mtp_mmap_ptr, gh.mtp_mmap_len);
    if (gh.mtp_mmap_fd >= 0) ::close(gh.mtp_mmap_fd);
    g_gpu_head.erase(it);
}

static inline void encode_sh_mm(
        id<MTLComputeCommandEncoder> enc,
        const q4h_gpu_head_state &gh,
        const q4h_gpu_head_state::ShTensorRef &ref,
        id<MTLBuffer> buf_x, size_t x_off,
        id<MTLBuffer> buf_y, size_t y_off,
        int T) {
    [enc setBuffer:ref.buf offset:0     atIndex:0];
    [enc setBuffer:buf_x   offset:x_off atIndex:1];
    [enc setBuffer:buf_y   offset:y_off atIndex:2];
    if (ref.type == Q4_TYPE_Q4_K) {
        DenseMMArgsHost a = { ref.off, ref.K, ref.N, 1u, 1.0f, 2u, ref.row_bytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setComputePipelineState:gh.pso_q4k_t1];
        [enc dispatchThreadgroups:MTLSizeMake((ref.N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        return;
    }
    const bool is_q8 = (ref.type == Q4_TYPE_Q8_0);
    if (T == 1) {
        DenseMMArgsHost a = { ref.off, ref.K, ref.N, 1u, 1.0f, 4u, ref.row_bytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setComputePipelineState:(is_q8 ? gh.pso_q8_0_t1 : gh.pso_bf16_t1)];
        [enc dispatchThreadgroups:MTLSizeMake((ref.N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else if (T <= 8) {
        DenseMMArgsHost a = { ref.off, ref.K, ref.N, (uint32_t)T, 1.0f, 4u, ref.row_bytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setComputePipelineState:(is_q8 ? gh.pso_q8_0_tN : gh.pso_bf16_tN)];
        [enc dispatchThreadgroups:MTLSizeMake((ref.N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else if (T >= 24 && (is_q8 ? gh.pso_q8_0_nax : gh.pso_bf16_nax)) {
        DenseMMArgsHost a = { ref.off, ref.K, ref.N, (uint32_t)T, 1.0f, 4u, ref.row_bytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setThreadgroupMemoryLength:4096 atIndex:0];
        [enc setComputePipelineState:(is_q8 ? gh.pso_q8_0_nax : gh.pso_bf16_nax)];
        [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)T + 127) / 128, (ref.N + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        DenseMMArgsHost a = { ref.off, ref.K, ref.N, (uint32_t)T, 1.0f, 4u, ref.row_bytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setThreadgroupMemoryLength:8192 atIndex:0];
        [enc setComputePipelineState:(is_q8 ? gh.pso_q8_0_64x32 : gh.pso_bf16_64x32)];
        [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)T + 31) / 32, (ref.N + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
}

static void encode_gpu_shexp_pf(
        q4h_engine_t *eng, id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> buf_x, size_t x_off,
        id<MTLBuffer> buf_g, id<MTLBuffer> buf_u,
        id<MTLBuffer> buf_act, id<MTLBuffer> buf_out,
        int il, int T) {
    const auto &gh = g_gpu_head.at(eng);
    const auto &sh = gh.sh[il];
    encode_sh_mm(enc, gh, sh.gate, buf_x, x_off, buf_g, 0, T);
    encode_sh_mm(enc, gh, sh.up,   buf_x, x_off, buf_u, 0, T);
    uint32_t uN = (uint32_t)(T * Q4_FF);
    [enc setComputePipelineState:gh.pso_shexp_swiglu];
    [enc setBuffer:buf_g   offset:0 atIndex:0];
    [enc setBuffer:buf_u   offset:0 atIndex:1];
    [enc setBuffer:buf_act offset:0 atIndex:2];
    [enc setBytes:&uN length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(uN, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    encode_sh_mm(enc, gh, sh.down, buf_act, 0, buf_out, 0, T);
    uint32_t uT = (uint32_t)T;
    [enc setComputePipelineState:gh.pso_shexp_gate];
    [enc setBuffer:buf_x           offset:x_off          atIndex:0];
    [enc setBuffer:sh.gate_inp.buf offset:sh.gate_inp.off atIndex:1];
    [enc setBuffer:buf_out         offset:0              atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_gpu_shexp_decode(q4h_engine_t *eng, id<MTLComputeCommandEncoder> enc, int il, int T) {
    const auto &gh = g_gpu_head.at(eng);
    encode_gpu_shexp_pf(eng, enc, eng->buf_cur_f32, 0, gh.buf_sh_g, gh.buf_sh_u, gh.buf_sh_act, gh.buf_sh_out, il, T);
}

static void encode_gpu_combine_f32_pf(
        q4h_engine_t *eng, id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> buf_res, size_t off_res,
        id<MTLBuffer> buf_moe, size_t off_moe,
        id<MTLBuffer> buf_sh,
        id<MTLBuffer> buf_inj, size_t off_inj,
        int T) {
    const auto &gh = g_gpu_head.at(eng);
    uint32_t uT = (uint32_t)T;
    [enc setComputePipelineState:gh.pso_combine_f32];
    [enc setBuffer:buf_res offset:off_res atIndex:0];
    [enc setBuffer:buf_moe offset:off_moe atIndex:1];
    [enc setBuffer:buf_sh  offset:0       atIndex:2];
    [enc setBuffer:buf_inj offset:off_inj atIndex:3];
    [enc setBytes:&uT length:4 atIndex:4];
    [enc dispatchThreads:MTLSizeMake(Q4_D, (NSUInteger)uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static void encode_gpu_combine_f32(q4h_engine_t *eng, id<MTLComputeCommandEncoder> enc, int T) {
    const auto &gh = g_gpu_head.at(eng);
    encode_gpu_combine_f32_pf(eng, enc, eng->buf_res_hc, 0, eng->buf_moe_out, 0, gh.buf_sh_out, eng->buf_inject, 0, T);
}

static void encode_gpu_head_mm_and_argmax(
        id<MTLComputeCommandEncoder> enc,
        const q4h_gpu_head_state &gh,
        int T_out, uint32_t vocab_limit,
        bool run_argmax) {
    uint32_t uTOut = (uint32_t)T_out;
    uint32_t uStride = 8u;
    [enc setComputePipelineState:gh.pso_fp16_to_f32];
    [enc setBuffer:gh.buf_h_f16 offset:0 atIndex:0];
    [enc setBuffer:gh.buf_h_f32 offset:0 atIndex:1];
    [enc setBytes:&uTOut   length:4 atIndex:2];
    [enc setBytes:&uStride length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(Q4_D, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    uint32_t N_use = (vocab_limit > 0 && vocab_limit < gh.vocab) ? vocab_limit : gh.vocab;
    [enc setBuffer:gh.buf_w      offset:0 atIndex:0];
    [enc setBuffer:gh.buf_h_f32  offset:0 atIndex:1];
    [enc setBuffer:gh.buf_logits offset:0 atIndex:2];
    if (T_out == 1) {
        DenseMMArgsHost a = { gh.w_off, Q4_D, N_use, 1u, 1.0f, 2u, gh.row_bytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setComputePipelineState:gh.pso_mv_t1];
        if (gh.w_type == Q4_TYPE_Q5_K || gh.w_type == Q4_TYPE_Q4_K) {
            [enc dispatchThreadgroups:MTLSizeMake((N_use + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((N_use + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
    } else if (gh.pso_mv_tN && T_out <= 8) {
        DenseMMArgsHost a = { gh.w_off, Q4_D, N_use, uTOut, 1.0f, 4u, gh.row_bytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setComputePipelineState:gh.pso_mv_tN];
        [enc dispatchThreadgroups:MTLSizeMake((N_use + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        size_t smem = (size_t)gh.mma_nsg * 4u * 1u * 64u * sizeof(float);
        DenseMMArgsHost a = { gh.w_off, Q4_D, N_use, uTOut, 1.0f, (uint32_t)gh.mma_nsg, gh.row_bytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setThreadgroupMemoryLength:smem atIndex:0];
        [enc setComputePipelineState:gh.pso_mma_t6];
        [enc dispatchThreadgroups:MTLSizeMake((N_use + 31) / 32, (uTOut + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)gh.mma_nsg, 1)];
    }

    if (run_argmax) {
        [enc setComputePipelineState:gh.pso_argmax_s1];
        [enc setBuffer:gh.buf_logits offset:0 atIndex:0];
        [enc setBuffer:gh.buf_am_val offset:0 atIndex:1];
        [enc setBuffer:gh.buf_am_idx offset:0 atIndex:2];
        [enc setBytes:&N_use length:4 atIndex:3];
        [enc setBytes:&uTOut length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(256, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:gh.pso_argmax_s2];
        [enc setBuffer:gh.buf_am_val offset:0 atIndex:0];
        [enc setBuffer:gh.buf_am_idx offset:0 atIndex:1];
        [enc setBuffer:gh.buf_am_out offset:0 atIndex:2];
        [enc setBytes:&uTOut length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(uTOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

extern "C" {

bool q4h_gpu_head_init(q4h_engine_t *eng) {
    if (!eng) return false;
    if (g_gpu_head.count(eng)) return true;
    auto it = eng->gguf_tensors.find("output.weight");
    if (it == eng->gguf_tensors.end()) {
        fprintf(stderr, "[q4h_gpu_head] FATAL: missing output.weight in GGUF\n");
        return false;
    }
    const auto &ti = it->second;
    const uint32_t vocab = (uint32_t)ti.dims[1];
    const uint32_t rbytes = (uint32_t)q4_row_size(ti.type, Q4_D);
    const size_t total_bytes = (size_t)vocab * rbytes;

    // Zero-dirty-RAM page-aligned mmap(PROT_READ, MAP_PRIVATE) of ONLY output.weight (~348 MB clean file pages!)
    const size_t pg = (size_t)getpagesize();
    const uint64_t map_off = ti.file_off & ~(uint64_t)(pg - 1);
    const uint64_t rel_off = ti.file_off - map_off;
    const size_t map_len = ((rel_off + total_bytes) + pg - 1) & ~(pg - 1);

    int fd = ::open(eng->gguf_path.c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "[q4h_gpu_head] FATAL: open gguf failed\n"); return false; }
    void *ptr = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, (off_t)map_off);
    if (ptr == MAP_FAILED) { ::close(fd); fprintf(stderr, "[q4h_gpu_head] FATAL: mmap output.weight failed\n"); return false; }
    ::madvise(ptr, map_len, MADV_WILLNEED);

    id<MTLBuffer> buf_w = [eng->dev newBufferWithBytesNoCopy:ptr length:map_len options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf_w) { ::munmap(ptr, map_len); ::close(fd); fprintf(stderr, "[q4h_gpu_head] FATAL: newBufferWithBytesNoCopy failed\n"); return false; }

    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:kQ4DenseMetalSource];
    id<MTLLibrary> lib = [eng->dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        ::munmap(ptr, map_len); ::close(fd);
        fprintf(stderr, "[q4h_gpu_head] FATAL: dense metal compile failed: %s\n", err ? err.localizedDescription.UTF8String : "");
        return false;
    }

    const char *tag = m4_qt_tag(ti.type);
    char mv_name[64], mma_name[64];
    snprintf(mv_name,  sizeof(mv_name),  "dense_mv_%s_t1", tag);
    snprintf(mma_name, sizeof(mma_name), "q4_mma_%s_nt4_rt1", tag);

    q4h_gpu_head_state gh{};
    gh.mmap_fd   = fd;
    gh.mmap_ptr  = ptr;
    gh.mmap_len  = map_len;
    gh.w_off     = rel_off;
    gh.w_type    = ti.type;
    gh.vocab     = vocab;
    gh.row_bytes = rbytes;
    gh.buf_w     = buf_w;

    auto mk = [&](const char *nm) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
        if (!fn) return nil;
        NSError *e = nil;
        return [eng->dev newComputePipelineStateWithFunction:fn error:&e];
    };
    gh.pso_fp16_to_f32 = mk("fp16_col_to_f32_row_kernel");
    gh.pso_mv_t1       = mk(mv_name);
    gh.pso_mv_tN       = (ti.type == Q4_TYPE_Q5_K) ? mk("dense_mv_q5_K_tN") : nil;
    gh.pso_argmax_s1   = mk("argmax_f32_s1");
    gh.pso_argmax_s2   = mk("argmax_f32_s2");
    gh.pso_bf16_t1      = mk("dense_mv_bf16_t1");
    gh.pso_bf16_tN      = mk("dense_mv_bf16_tN");
    gh.pso_bf16_nax     = mk("q4_mm_nax_bf16");
    gh.pso_bf16_64x32   = mk("q4_mm64x32_bf16");
    gh.pso_q8_0_t1      = mk("dense_mv_q8_0_t1");
    gh.pso_q8_0_tN      = mk("dense_mv_q8_0_tN");
    gh.pso_q8_0_nax     = mk("q4_mm_nax_q8_0");
    gh.pso_q8_0_64x32   = mk("q4_mm64x32_q8_0");
    gh.pso_q4k_t1       = mk("dense_mv_q4_K_t1");
    gh.pso_shexp_swiglu = mk("shexp_swiglu_kernel");
    gh.pso_shexp_gate   = mk("shexp_gate_scale_kernel");
    gh.pso_combine_f32  = mk("mhc_combine_moe_sh_f32_kernel");
    gh.pso_gdn_commit   = mk("gdn_commit_prefix_kernel");

    int nsg = 8;
    while (nsg >= 1) {
        MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
        int16_t fc_nsg = (int16_t)nsg;
        int32_t fc_k   = (int32_t)Q4_D;
        [fcv setConstantValue:&fc_nsg type:MTLDataTypeShort atIndex:0];
        [fcv setConstantValue:&fc_k   type:MTLDataTypeInt   atIndex:1];
        NSError *e = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:mma_name] constantValues:fcv error:&e];
        if (fn) {
            id<MTLComputePipelineState> pso = [eng->dev newComputePipelineStateWithFunction:fn error:&e];
            if (pso && (nsg == 1 || (int)pso.maxTotalThreadsPerThreadgroup >= nsg * 32)) {
                gh.pso_mma_t6 = pso;
                gh.mma_nsg = nsg;
                break;
            }
        }
        nsg >>= 1;
    }

    if (!gh.pso_fp16_to_f32 || !gh.pso_mv_t1 || !gh.pso_mma_t6 || !gh.pso_argmax_s1 || !gh.pso_argmax_s2) {
        fprintf(stderr, "[q4h_gpu_head] FATAL: missing PSOs for %s\n", tag);
        ::munmap(ptr, map_len); ::close(fd);
        return false;
    }

    gh.buf_h_f16  = [eng->dev newBufferWithLength:(size_t)Q4_D * 8 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    gh.buf_h_f32  = [eng->dev newBufferWithLength:(size_t)8 * Q4_D * sizeof(float)    options:MTLResourceStorageModeShared];
    gh.buf_logits = [eng->dev newBufferWithLength:(size_t)8 * vocab * sizeof(float)   options:MTLResourceStorageModeShared];
    gh.buf_am_val = [eng->dev newBufferWithLength:(size_t)8 * 256 * sizeof(float)     options:MTLResourceStorageModeShared];
    gh.buf_am_idx = [eng->dev newBufferWithLength:(size_t)8 * 256 * sizeof(int32_t)   options:MTLResourceStorageModeShared];
    gh.buf_am_out = [eng->dev newBufferWithLength:(size_t)8 * sizeof(int32_t)         options:MTLResourceStorageModeShared];
    gh.buf_sh_g   = [eng->dev newBufferWithLength:(size_t)8 * Q4_FF * sizeof(float)   options:MTLResourceStorageModeShared];
    gh.buf_sh_u   = [eng->dev newBufferWithLength:(size_t)8 * Q4_FF * sizeof(float)   options:MTLResourceStorageModeShared];
    gh.buf_sh_act = [eng->dev newBufferWithLength:(size_t)8 * Q4_FF * sizeof(float)   options:MTLResourceStorageModeShared];
    gh.buf_sh_out = [eng->dev newBufferWithLength:(size_t)8 * Q4_D  * sizeof(float)   options:MTLResourceStorageModeShared];

    // Zero-dirty-RAM mmap of 41 layers' ShExp weights (BF16 from GGUF + Q4_K blk.40 from Dec7 MTP GGUF!)
    {
        struct stat st{};
        int gfd = ::open(eng->gguf_path.c_str(), O_RDONLY);
        if (gfd >= 0 && ::fstat(gfd, &st) == 0 && st.st_size > 0) {
            void *gp = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, gfd, 0);
            if (gp != MAP_FAILED) { gh.gguf_mmap_fd = gfd; gh.gguf_mmap_ptr = gp; gh.gguf_mmap_len = (size_t)st.st_size; }
            else { ::close(gfd); }
        } else if (gfd >= 0) { ::close(gfd); }

        if (!eng->mtp_path.empty()) {
            struct stat mst{};
            int mfd = ::open(eng->mtp_path.c_str(), O_RDONLY);
            if (mfd >= 0 && ::fstat(mfd, &mst) == 0 && mst.st_size > 0) {
                void *mp = ::mmap(nullptr, (size_t)mst.st_size, PROT_READ, MAP_PRIVATE, mfd, 0);
                if (mp != MAP_FAILED) { gh.mtp_mmap_fd = mfd; gh.mtp_mmap_ptr = mp; gh.mtp_mmap_len = (size_t)mst.st_size; }
                else { ::close(mfd); }
            } else if (mfd >= 0) { ::close(mfd); }
        }

        bool sh_ok = (gh.gguf_mmap_ptr != nullptr && gh.pso_bf16_t1 && gh.pso_bf16_tN && gh.pso_shexp_swiglu && gh.pso_shexp_gate && gh.pso_combine_f32);
        auto bind_sh = [&](const std::string &name, bool from_mtp, q4h_gpu_head_state::ShTensorRef &out) -> bool {
            const auto &tmap = (from_mtp && gh.mtp_mmap_ptr) ? eng->mtp_tensors : eng->gguf_tensors;
            auto it2 = tmap.find(name);
            if (it2 == tmap.end()) return false;
            const auto &ti2 = it2->second;
            uint8_t *base = (uint8_t *)((from_mtp && gh.mtp_mmap_ptr) ? gh.mtp_mmap_ptr : gh.gguf_mmap_ptr);
            uint32_t K = (uint32_t)ti2.dims[0];
            uint32_t N = (ti2.dims.size() >= 2 && ti2.dims[1] > 0) ? (uint32_t)ti2.dims[1] : 1u;
            uint32_t rb = (uint32_t)q4_row_size(ti2.type, K);
            size_t nb = (size_t)N * rb;
            uint64_t v0 = ti2.file_off & ~(uint64_t)(pg - 1);
            uint64_t ro = ti2.file_off - v0;
            size_t   vl = ((ro + nb) + pg - 1) & ~(pg - 1);
            id<MTLBuffer> b = [eng->dev newBufferWithBytesNoCopy:(base + v0) length:vl options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) return false;
            out = { b, ro, ti2.type, K, N, rb };
            return true;
        };
        for (int il = 0; il < 41 && sh_ok; il++) {
            bool from_mtp = (il == 40 && gh.mtp_mmap_ptr != nullptr);
            std::string p = "blk." + std::to_string(il) + ".";
            sh_ok &= bind_sh(p + "ffn_gate_shexp.weight",     from_mtp, gh.sh[il].gate);
            sh_ok &= bind_sh(p + "ffn_up_shexp.weight",       from_mtp, gh.sh[il].up);
            sh_ok &= bind_sh(p + "ffn_down_shexp.weight",     from_mtp, gh.sh[il].down);
            sh_ok &= bind_sh(p + "ffn_gate_inp_shexp.weight", from_mtp, gh.sh[il].gate_inp);
        }
        gh.shexp_ready = sh_ok;
    }

    g_gpu_head[eng] = gh;

    printf("[ANEMLL-FORGE Qwen4] Initialized 0-MB dirty mmap GPU LM Head (%s, %u x %d, %.1f MiB clean) + 41L GPU ShExp=%d + GPU GDN Commit=%d\n",
           tag, vocab, Q4_D, total_bytes / (1024.0 * 1024.0), (int)gh.shexp_ready, (int)(gh.pso_gdn_commit != nil));
    fflush(stdout);
    return true;
}

void q4h_moe_finish_and_gpu_head(
        q4h_engine_t *eng, int il, int T,
        int sh_out_stride, const void *ane_shexp_fp16,
        int mode, bool last_only, int vocab_limit,
        int32_t *out_ids, float *out_margin,
        int32_t *out_top5_ids, float *out_top5_vals) {
    if (!g_gpu_head.count(eng)) q4h_gpu_head_init(eng);
    const auto &gh = g_gpu_head.at(eng);

    double t_io0 = CFAbsoluteTimeGetCurrent();
    dispatch_semaphore_wait(eng->sem_moe_io_done, DISPATCH_TIME_FOREVER);
    double io_ms = (CFAbsoluteTimeGetCurrent() - t_io0) * 1000.0;
    auto &fp = eng->fused_prep;

    double t0 = CFAbsoluteTimeGetCurrent();
    const auto &L  = eng->layers[il];
    const auto &ep = g_extra_psos.at(eng);
    const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents;
    id<MTLBuffer> slab_buf = fp.is_mtp ? eng->buf_mtp_slru : eng->buf_slru;

    const bool gpu_sh = (ane_shexp_fp16 == nullptr);
    id<MTLBuffer> bufSh = nil;
    if (!gpu_sh) {
        size_t sh_bytes = (size_t)Q4_D * sh_out_stride * 2;
        bufSh = get_cached_ane_buf(eng, ane_shexp_fp16, sh_bytes);
        if (!bufSh) bufSh = [eng->dev newBufferWithBytes:ane_shexp_fp16 length:sh_bytes options:MTLResourceStorageModeShared];
    }

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    if (fp.hit_ev_val > 0 && eng->moe_ev) {
        [cb encodeWaitForEvent:eng->moe_ev value:fp.hit_ev_val];
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Routed MoE (MISSes or all pairs) + moe_reduce8 (unless already ran on moe_queue || ANE ShExp!)
    if (!fp.already_ran && !fp.moe_already_computed && fp.use_grouped) {
        const int half_idx = fp.split_overlap ? 1 : 0;
        const size_t half_slots = (size_t)(Q4_N_EXP + Q4_MAX_T * Q4_TOP_K);
        const size_t half_offs  = half_slots + 1;
        const size_t half_tk    = (size_t)(Q4_MAX_T * Q4_TOP_K);
        const uint32_t max_chk  = fp.use_grp8 ? 8u : 32u;

        uint16_t cnt[Q4_N_EXP] = {};
        int32_t pair_slots[Q4_MAX_T * Q4_TOP_K];
        for (int i = 0; i < fp.n_pairs; i++) {
            int e = r_ids[i];
            int s = fp.split_overlap ? fp.exp_miss_slot[e]
                                     : ((fp.exp_hit_slot[e] >= 0) ? fp.exp_hit_slot[e] : fp.exp_miss_slot[e]);
            pair_slots[i] = s;
            if (s >= 0 && s < fp.n_pool_slots) cnt[s]++;
        }
        int32_t  *act_slots = (int32_t  *)eng->buf_moe_grp_slots.contents + half_idx * half_slots;
        uint32_t *pair_offs = (uint32_t *)eng->buf_moe_grp_offs.contents  + half_idx * half_offs;
        uint32_t *pair_tk   = (uint32_t *)eng->buf_moe_grp_tk.contents    + half_idx * half_tk;
        uint32_t cur_off[Q4_N_EXP];
        uint32_t n_act = 0, running = 0;
        for (int s = 0; s < fp.n_pool_slots; s++) {
            uint32_t c = cnt[s];
            if (c > 0) {
                cur_off[s] = running;
                uint32_t off = running;
                while (c > 0) {
                    uint32_t take = (c > max_chk) ? max_chk : c;
                    act_slots[n_act] = s;
                    pair_offs[n_act] = off;
                    off += take; c -= take; n_act++;
                }
                running = off;
            }
        }
        pair_offs[n_act] = running;
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < Q4_TOP_K; k++) {
                int s = pair_slots[t * Q4_TOP_K + k];
                if (s >= 0) pair_tk[cur_off[s]++] = (uint32_t)((t << 3) | k);
            }
        }
        if (n_act > 0) {
            MoeArgsHost a = { (uint64_t)L.slab_byte_off, (uint64_t)fp.slot_bytes, (uint64_t)fp.slot_off_gate,
                              (uint64_t)fp.slot_off_up, (uint64_t)fp.slot_off_down, (uint32_t)T, n_act };
            const NSUInteger off_sl = (NSUInteger)(half_idx * half_slots * sizeof(int32_t));
            const NSUInteger off_of = (NSUInteger)(half_idx * half_offs  * sizeof(uint32_t));
            const NSUInteger off_tk = (NSUInteger)(half_idx * half_tk    * sizeof(uint32_t));
            [enc setComputePipelineState:(fp.use_grp8 ? eng->pso_moe_gu_grp8[L.gate_type] : eng->pso_moe_gu_grp[L.gate_type])];
            [enc setBuffer:slab_buf offset:0 atIndex:0];
            [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
            [enc setBuffer:eng->buf_moe_grp_slots offset:off_sl atIndex:2];
            [enc setBuffer:eng->buf_moe_grp_offs  offset:off_of atIndex:3];
            [enc setBuffer:eng->buf_moe_grp_tk    offset:off_tk atIndex:4];
            [enc setBuffer:eng->buf_moe_act       offset:0      atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, (NSUInteger)n_act, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:(fp.use_grp8 ? eng->pso_moe_down_grp8[L.down_type] : eng->pso_moe_down_grp[L.down_type])];
            [enc setBuffer:slab_buf offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_wts   offset:0 atIndex:2];
            [enc setBuffer:eng->buf_moe_grp_slots offset:off_sl atIndex:3];
            [enc setBuffer:eng->buf_moe_grp_offs  offset:off_of atIndex:4];
            [enc setBuffer:eng->buf_moe_grp_tk    offset:off_tk atIndex:5];
            [enc setBuffer:eng->buf_moe_down_tmp  offset:0      atIndex:6];
            [enc setBytes:&a length:sizeof(a) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(fp.use_grp8 ? (Q4_D / 128) : (Q4_D / 64), (NSUInteger)n_act, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        uint32_t uT = (uint32_t)T;
        [enc setComputePipelineState:eng->pso_moe_reduce8];
        [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
        [enc setBytes:&uT length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else if (!fp.already_ran && !fp.moe_already_computed) {
        int32_t *slot_ids = (int32_t *)eng->buf_moe_slot_ids.contents;
        for (int i = 0; i < fp.n_pairs; i++) {
            int e = r_ids[i];
            slot_ids[i] = (fp.exp_hit_slot[e] >= 0) ? fp.exp_hit_slot[e] : fp.exp_miss_slot[e];
        }
        MoeArgsHost a = { (uint64_t)L.slab_byte_off, (uint64_t)fp.slot_bytes, (uint64_t)fp.slot_off_gate,
                          (uint64_t)fp.slot_off_up, (uint64_t)fp.slot_off_down, (uint32_t)T, 0 };
        [enc setComputePipelineState:eng->pso_moe_gu[L.gate_type]];
        [enc setBuffer:slab_buf offset:0 atIndex:0]; [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
        [enc setBuffer:eng->buf_moe_slot_ids offset:0 atIndex:2]; [enc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, (NSUInteger)T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:eng->pso_moe_down[L.down_type]];
        [enc setBuffer:slab_buf offset:0 atIndex:0]; [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
        [enc setBuffer:eng->buf_moe_slot_ids offset:0 atIndex:2]; [enc setBuffer:eng->buf_r_wts offset:0 atIndex:3];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4]; [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
    }

    // 2. Fused ShExp (if GPU) + moe_combine
    uint32_t uT = (uint32_t)T, uShS = (uint32_t)sh_out_stride;
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);
    if (gpu_sh) {
        if (!fp.shexp_done_in_hit_cb) encode_gpu_shexp_decode(eng, enc, il, T);
        encode_gpu_combine_f32(eng, enc, T);
    } else {
        [enc setComputePipelineState:ep.pso_moe_combine];
        [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
        [enc setBuffer:bufSh            offset:0 atIndex:2];
        [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
        [enc setBytes:&uT   length:4 atIndex:4];
        [enc setBytes:&uShS length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // 3. output_hc or mtp_head_hc -> gh.buf_h_f16 (stride=8)
    const auto &hn = (mode == 1) ? eng->head_n : eng->mtp_head_n;
    const auto &hd = (mode == 1) ? eng->head_d : eng->mtp_head_d;
    const auto &hu = (mode == 1) ? eng->head_u : eng->mtp_head_u;
    const int T_out = last_only ? 1 : T;
    uint32_t uTOff = last_only ? (uint32_t)(T - 1) : 0u;
    uint32_t uTOut = (uint32_t)T_out;
    uint32_t uHStr = 8u;

    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:hn.offset atIndex:1];
    [enc setBuffer:eng->buf_small      offset:hd.offset atIndex:2];
    [enc setBuffer:eng->buf_small      offset:hd.offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject     offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ep.pso_down_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:hd.offset atIndex:1];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(256, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ep.pso_up_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
    [enc setBuffer:eng->buf_small      offset:hu.offset atIndex:2];
    [enc setBuffer:gh.buf_h_f16        offset:0 atIndex:3];
    [enc setBytes:&uT    length:4 atIndex:4];
    [enc setBytes:&uHStr length:4 atIndex:5];
    [enc setBytes:&uTOff length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    // 4. Q5_K LM Head + GPU Argmax (ALL IN THE EXACT SAME CB!)
    const bool need_cpu_scan = (out_margin != nullptr) || (out_top5_ids != nullptr);
    uint32_t N_use = (vocab_limit > 0 && (uint32_t)vocab_limit < gh.vocab) ? (uint32_t)vocab_limit : gh.vocab;
    encode_gpu_head_mm_and_argmax(enc, gh, T_out, N_use, !need_cpu_scan);

    [enc endEncoding];
    q4h_commit_and_wait_fast(eng, cb);

    if (mode == 2) {
        memcpy(eng->saved_mtp_h.data(), eng->buf_res_hc.contents, Q4_HC_DIM * sizeof(float));
    }

    if (!need_cpu_scan) {
        const int32_t *am = (const int32_t *)gh.buf_am_out.contents;
        for (int t = 0; t < T_out; t++) out_ids[t] = am[t];
    } else {
        // Exact top-1 / top-2 margin & optional top-5 over FP32 logits (for T_out==1 draft or prefill top-5!)
        const float *lp = (const float *)gh.buf_logits.contents;
        int32_t t5_i[5] = {-1,-1,-1,-1,-1};
        float   t5_v[5] = {-1e30f,-1e30f,-1e30f,-1e30f,-1e30f};
        for (uint32_t v = 0; v < N_use; v++) {
            float val = lp[v];
            if (val > t5_v[4]) {
                int k = 4;
                while (k > 0 && val > t5_v[k - 1]) {
                    t5_v[k] = t5_v[k - 1];
                    t5_i[k] = t5_i[k - 1];
                    k--;
                }
                t5_v[k] = val;
                t5_i[k] = (int32_t)v;
            }
        }
        out_ids[0] = t5_i[0];
        if (out_margin) *out_margin = t5_v[0] - t5_v[1];
        if (out_top5_ids && out_top5_vals) {
            for (int k = 0; k < 5; k++) { out_top5_ids[k] = t5_i[k]; out_top5_vals[k] = t5_v[k]; }
        }
    }
    (void)t0;
}

void q4h_gpu_head_after_prefill(
        q4h_engine_t *eng,
        int32_t *out_id,
        int32_t *out_top5_ids, float *out_top5_vals) {
    q4h_ane_pf_sync_all(eng);
    if (!g_gpu_head.count(eng)) q4h_gpu_head_init(eng);
    const auto &gh = g_gpu_head.at(eng);
    auto &pf = g_ane_pf.at(eng);
    const float *last_h = (const float *)pf.buf_res_hc.contents + (size_t)(pf.n_tokens - 1) * Q4_HC_DIM;
    memcpy(eng->buf_res_hc.contents, last_h, Q4_HC_DIM * sizeof(float));

    const auto &ep = g_extra_psos.at(eng);
    size_t lo_off = (size_t)Q4_MAX_T * Q4_HC_DIM * sizeof(float);
    uint32_t uT = 1u, uHStr = 8u, uTOff = 0u;

    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ep.pso_norm];
    [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:eng->head_n.offset atIndex:1];
    [enc setBuffer:eng->buf_small      offset:eng->head_d.offset atIndex:2];
    [enc setBuffer:eng->buf_small      offset:eng->head_d.offset atIndex:3];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
    [enc setBuffer:eng->buf_inject     offset:0 atIndex:6];
    [enc setBytes:&uT length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ep.pso_down_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:eng->head_d.offset atIndex:1];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ep.pso_up_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
    [enc setBuffer:eng->buf_small      offset:eng->head_u.offset atIndex:2];
    [enc setBuffer:gh.buf_h_f16        offset:0 atIndex:3];
    [enc setBytes:&uT    length:4 atIndex:4];
    [enc setBytes:&uHStr length:4 atIndex:5];
    [enc setBytes:&uTOff length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    encode_gpu_head_mm_and_argmax(enc, gh, 1, gh.vocab, false);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const float *lp = (const float *)gh.buf_logits.contents;
    int32_t t5_i[5] = {-1,-1,-1,-1,-1};
    float   t5_v[5] = {-1e30f,-1e30f,-1e30f,-1e30f,-1e30f};
    for (uint32_t v = 0; v < gh.vocab; v++) {
        float val = lp[v];
        if (val > t5_v[4]) {
            int k = 4;
            while (k > 0 && val > t5_v[k - 1]) {
                t5_v[k] = t5_v[k - 1];
                t5_i[k] = t5_i[k - 1];
                k--;
            }
            t5_v[k] = val;
            t5_i[k] = (int32_t)v;
        }
    }
    if (out_id) *out_id = t5_i[0];
    if (out_top5_ids && out_top5_vals) {
        for (int k = 0; k < 5; k++) { out_top5_ids[k] = t5_i[k]; out_top5_vals[k] = t5_v[k]; }
    }
}

void q4h_set_gpu_shexp(q4h_engine_t *eng, bool enable) {
    if (!eng) return;
    if (enable && !g_gpu_head.count(eng)) q4h_gpu_head_init(eng);
    eng->use_gpu_shexp = enable && g_gpu_head.count(eng) && g_gpu_head.at(eng).shexp_ready;
}

void q4h_commit_gdn_rec_gpu(
        q4h_engine_t *eng,
        int n_layers, int n_acc, bool run_gpu_rec,
        void *const *conv_dsts, const void *const *conv_all_srcs, int conv_dst_s1, int conv_src_s1,
        const void *const *rec_ins, void *const *rec_outs, int rec_s0, int rec_s1,
        const void *const *kh_srcs, int kh_s0, int kh_s1,
        const void *const *vh_srcs, int vh_s0, int vh_s1,
        const void *const *bg_srcs, int bg_s0, int bg_s1) {
    const int c_off = n_acc + 1;
    // Start 1-CB Metal GPU prefix commit FIRST (overlaps with CPU conv_all copy!)
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputePipelineState> pso_commit = nil;
    if (run_gpu_rec && eng) {
        if (g_gpu_head.count(eng)) pso_commit = g_gpu_head.at(eng).pso_gdn_commit;
        if (!pso_commit && eng->m4_state) pso_commit = ((const q4_m4_state *)eng->m4_state)->pso_gdn_commit;
    }
    if (run_gpu_rec && eng && pso_commit) {
        {
            struct GdnCommitArgsHost {
                uint32_t n_steps, rec_s0, rec_s1, kh_s0, kh_s1, vh_s0, vh_s1, bg_s0, bg_s1;
            };
            GdnCommitArgsHost a = {
                (uint32_t)(n_acc + 1),
                (uint32_t)rec_s0, (uint32_t)rec_s1,
                (uint32_t)kh_s0,  (uint32_t)kh_s1,
                (uint32_t)vh_s0,  (uint32_t)vh_s1,
                (uint32_t)bg_s0,  (uint32_t)bg_s1,
            };
            cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_commit];
            [enc setBytes:&a length:sizeof(a) atIndex:5];
            const size_t rec_b = (size_t)32 * rec_s0 * 2;
            const size_t kh_b  = (size_t)16 * kh_s0 * 2;
            const size_t vh_b  = (size_t)32 * vh_s0 * 2;
            const size_t bg_b  = (size_t)32 * bg_s0 * 2;
            for (int i = 0; i < n_layers; i++) {
                id<MTLBuffer> bIn  = get_cached_ane_buf(eng, rec_ins[i],  rec_b);
                id<MTLBuffer> bOut = get_cached_ane_buf(eng, rec_outs[i], rec_b);
                id<MTLBuffer> bK   = get_cached_ane_buf(eng, kh_srcs[i],  kh_b);
                id<MTLBuffer> bV   = get_cached_ane_buf(eng, vh_srcs[i],  vh_b);
                id<MTLBuffer> bBG  = get_cached_ane_buf(eng, bg_srcs[i],  bg_b);
                if (bIn && bOut && bK && bV && bBG) {
                    [enc setBuffer:bIn  offset:0 atIndex:0];
                    [enc setBuffer:bOut offset:0 atIndex:1];
                    [enc setBuffer:bK   offset:0 atIndex:2];
                    [enc setBuffer:bV   offset:0 atIndex:3];
                    [enc setBuffer:bBG  offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            [enc endEncoding];
            [cb commit];
        }
    }
    // Copy tiny conv_all (48 KB/layer) on GCD in parallel with GPU!
    dispatch_apply((size_t)n_layers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
        uint16_t *cd = (uint16_t *)conv_dsts[i];
        const uint16_t *cs = (const uint16_t *)conv_all_srcs[i];
        for (int c = 0; c < Q4_HC_DIM; c++) {
            uint16_t *dr = cd + (size_t)c * conv_dst_s1;
            const uint16_t *sr = cs + (size_t)c * conv_src_s1 + c_off;
            dr[0] = sr[0]; dr[1] = sr[1]; dr[2] = sr[2];
        }
    });
    if (cb) [cb waitUntilCompleted];
}

} // extern "C"
