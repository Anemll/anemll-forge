#include <numeric>
#include <random>
// ============================================================================
// Standalone Metal 4 Full-Decode Engine for Qwen4-35B-A3B (V10)
// Included at the bottom of qwen4_m6_hybrid_engine.mm
//   - Zero-footprint mmap(PROT_READ) of dense weights (0 MB dirty RAM -> unlocks 4.8-5.0 GB MoE cache!)
//   - Shared-SRAM 64x32 simdgroup_half8x8 MMA for Dense + mHC + Grouped MoE (T >= 24/32)!
//   - Async next-layer full-layer sequential F_NOCACHE SSD prefill prefetch (zero-copy NoCopy MTLBuffer!)
//   - Dynamic step=512 prefill scratch arena released immediately after prefill (0 MB decode RAM!)
// ============================================================================

#include <atomic>
#include <memory>
#include <sched.h>
#include <sys/resource.h>
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include "q4_predict.h"
#include "q4_idx_raw_madv.h"
#if TARGET_OS_IOS
#include <os/proc.h>
#else
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#endif

static constexpr int M4_MAX_T          = 128;
static constexpr int M4_PREFILL_MAX_T  = 4224;
static constexpr int M4_MAX_VERIFY_T   = Q4_VERIFY_ROWS;
static constexpr int M4_DRAFT_VOCAB    = 73728;
static constexpr int M4_FULL_VOCAB     = 248320;
static constexpr int M4_N_GDN          = 30;
static constexpr int M4_N_QSA          = 11; // 10 trunk + 1 MTP (blk.40)

// The GGUF planes are tightly packed and can begin inside a 16 KiB page.
// Optional staging keeps the actual pread aligned without padding cache slots.
struct M4DecodeStaging {
    static constexpr size_t page = 16384, workers = 8, stride = 1 << 20;
    std::unique_ptr<uint8_t, decltype(&free)> data{nullptr, free};
    uint64_t projections = 0, extra = 0, fallbacks = 0;

    void allocate() {
        void *ptr = nullptr;
        if (!data && !posix_memalign(&ptr, page, workers * stride))
            data.reset(static_cast<uint8_t *>(ptr));
    }
};

// Only advise complete pages of evicted slots, never pages shared with a
// neighbor. The pinned batch cannot read an evicted slot until the refill
// completes. The kernel may choose to retain any of the old pages.
struct M4EvictedPages {
    bool enabled = false;
    uint64_t slots = 0, bytes = 0, failures = 0;
    double ms = 0;

    static std::pair<uintptr_t, size_t> interior(uintptr_t begin, size_t bytes, size_t page) {
        const size_t skip = (-begin) & (page - 1);
        if (skip >= bytes) return {0, 0};
        return {begin + skip, (bytes - skip) & ~(page - 1)};
    }

    void discard(uint8_t *slot, size_t length) {
        const auto [start, len] = interior(reinterpret_cast<uintptr_t>(slot), length, vm_page_size);
        if (!len) return;
        ++slots;
        if (::madvise(reinterpret_cast<void *>(start), len, MADV_FREE)) ++failures;
        else bytes += len;
    }
};

// Read the three projections straight into distinct, pinned miss slots.
// One command buffer per layer. Only the caller submits the GPU consumer,
// after waitUntilCompleted and any necessary synchronous retry.
struct M4ExpertIO {
    id<MTLIOCommandQueue> queue = nil;
    id<MTLIOFileHandle> file = nil;
    uint64_t batches = 0, experts = 0, bytes = 0, failures = 0;
    bool open(id<MTLDevice> dev, const std::string &path) {
        NSError *error = nil;
        auto *name = [NSString stringWithUTF8String:path.c_str()];
        if (!name.length) return false;
        file = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:name] error:&error];
        if (!file) return false;
        auto *desc = [MTLIOCommandQueueDescriptor new];
        desc.type = MTLIOCommandQueueTypeConcurrent;
        desc.priority = MTLIOPriorityHigh;
        queue = [dev newIOCommandQueueWithDescriptor:desc error:&error];
        if (!queue) file = nil;
        return queue != nil;
    }

    template<class Job>
    id<MTLIOCommandBuffer> submit(uint8_t *slab, const layer_exp_info &l, const Job *jobs, int count) {
        id<MTLIOCommandBuffer> cmd = [queue commandBuffer];
        if (!cmd) { ++failures; return nil; }
        for (int i = 0; i < count; ++i) {
            const uint64_t e = jobs[i].exp_id;
            auto *dst = slab + size_t(jobs[i].slot) * l.slot_bytes;
            [cmd loadBytes:dst + l.slot_off_gate size:l.gate_exp_bytes sourceHandle:file
                sourceHandleOffset:l.gate_off + e * l.gate_exp_bytes];
            [cmd loadBytes:dst + l.slot_off_up size:l.up_exp_bytes sourceHandle:file
                sourceHandleOffset:l.up_off + e * l.up_exp_bytes];
            [cmd loadBytes:dst + l.slot_off_down size:l.down_exp_bytes sourceHandle:file
                sourceHandleOffset:l.down_off + e * l.down_exp_bytes];
        }
        [cmd commit];
        ++batches;
        experts += count;
        bytes += count * (l.gate_exp_bytes + l.up_exp_bytes + l.down_exp_bytes);
        return cmd;
    }

    bool finish(id<MTLIOCommandBuffer> cmd) {
        [cmd waitUntilCompleted];
        if (cmd.status == MTLIOStatusComplete) return true;
        ++failures;
        return false;
    }
};

static size_t m4_stage_projection(int fd, size_t file_size, uint64_t offset, size_t bytes,
                                  uint8_t *dst, uint8_t *staging) {
    constexpr size_t mask = M4DecodeStaging::page - 1;
    const size_t lead = offset & mask;
    if (!staging || !bytes || bytes > M4DecodeStaging::stride - lead ||
        offset >= file_size || bytes > file_size - offset) return 0;
    const size_t begin = offset - lead;
    const size_t total = std::min(file_size - begin, (lead + bytes + mask) & ~mask);
    for (size_t done = 0; done < total;) {
        const auto n = ::pread(fd, staging + done, total - done, (off_t)(begin + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        done += size_t(n);
    }
    memcpy(dst, staging + lead, bytes);
    return total;
}

struct MoeMmArgsHost {
    uint64_t off_gate;
    uint64_t off_up;
    uint64_t off_down;
    uint64_t stride_gate;
    uint64_t stride_up;
    uint64_t stride_down;
    uint32_t T;
    uint32_t n_active;
};

struct M4PrefetchSlot {
    void            *mem      = nullptr;
    size_t           cap      = 0;
    id<MTLBuffer>    buf      = nil;
    int              il       = -1;
    uint64_t         off_gate = 0;
    uint64_t         off_up   = 0;
    uint64_t         off_down = 0;
    uint64_t         bytes    = 0;
    std::atomic<bool> ok{false};
    dispatch_group_t grp      = nil;
};

// The two independent prefill buffers finish with layers 38 and 39. Keep
// their original, projection-major layout until the end of this decode.
// Each buffer still belongs to the prefill scheduler until it has drained.
struct M4TailPlanes {
    id<MTLBuffer> buf = nil;
    uint64_t gate = 0, up = 0, down = 0;
    uint64_t calls = 0, rows = 0;
    bool sliced = false;
    std::vector<id<MTLBuffer>> views;
    uint64_t binds = 0, declarations = 0, declared_bytes = 0;

    bool retain_layer(int il, const M4PrefetchSlot &src, const layer_exp_info &l) {
        if (il < 38 || il > 39 || src.il != il || buf || !src.buf ||
            !src.ok.load(std::memory_order_acquire) || src.buf.contents != src.mem ||
            !src.mem || src.cap > src.buf.length || l.gate_exp_bytes != l.up_exp_bytes) return false;
        // Gate and up use a common stride in the fused kernel. Down can
        // have another quantization and receives its own stride at encode.
        auto fits = [&](uint64_t off, size_t bytes, size_t end) {
            return bytes && off < end && bytes <= (end - off) / Q4_N_EXP;
        };
        if (!fits(src.off_gate, l.gate_exp_bytes, src.off_up) ||
            !fits(src.off_up, l.up_exp_bytes, src.off_down) ||
            !fits(src.off_down, l.down_exp_bytes, src.cap) ||
            src.bytes != Q4_N_EXP * (l.gate_exp_bytes + l.up_exp_bytes + l.down_exp_bytes)) return false;
        gate = src.off_gate;
        up = src.off_up;
        down = src.off_down;
        buf = src.buf;
        return true;
    }

    // The original planes are far apart, so no single expert view can
    // span them cheaply. Snapshot separate gate, up and down addresses
    // and declare only the selected regions on this command encoder.
    bool bind(id<MTLDevice> dev, id<MTLComputeCommandEncoder> enc, const layer_exp_info &l,
              const int32_t *ids, uint32_t count, MoeArgsHost &args) {
        constexpr int limit = M4_MAX_VERIFY_T * Q4_TOP_K;
        constexpr size_t mask = 16383;
        if (!sliced || !buf || !ids || !count || count > limit ||
            (uintptr_t(buf.contents) & mask)) return false;
        if (views.empty()) views.resize(3 * Q4_N_EXP);
        __unsafe_unretained id<MTLResource> resources[3 * limit];
        uint64_t addresses[3 * Q4_N_EXP] = {};
        const size_t offsets[] = {gate, up, down};
        const size_t stride[] = {l.gate_exp_bytes, l.up_exp_bytes, l.down_exp_bytes};
        size_t bytes = 0;
        int n = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const unsigned e = ids[i];
            if (e >= Q4_N_EXP) return false;
            if (addresses[e]) continue;
            for (int p = 0; p < 3; ++p) {
                const size_t k = p * Q4_N_EXP + e;
                const size_t off = offsets[p] + e * stride[p];
                const size_t base = off & ~mask;
                const size_t end = (off + stride[p] + mask) & ~mask;
                if (end <= base || end > buf.length) return false;
                if (!views[k]) {
                    // Keep the parent mmap alive for any outstanding GPU use.
                    id<MTLBuffer> owner = buf;
                    views[k] = [dev newBufferWithBytesNoCopy:(uint8_t *)owner.contents + base
                              length:end - base options:MTLResourceStorageModeShared
                              deallocator:^(void *, NSUInteger) { (void)owner; }];
                }
                id<MTLBuffer> v = views[k];
                if (!v.gpuAddress) return false;
                addresses[k] = v.gpuAddress + (off - base);
                resources[n++] = v;
                bytes += v.length;
            }
        }
        id<MTLBuffer> table = [dev newBufferWithBytes:addresses length:sizeof(addresses)
                                                options:MTLResourceStorageModeShared];
        if (!table) return false;
        [enc useResources:resources count:n usage:MTLResourceUsageRead];
        [enc setBuffer:table offset:0 atIndex:0];
        args.slot_bytes = args.off_gate = args.off_up = args.off_down = 0;
        ++binds;
        declarations += n;
        declared_bytes += bytes;
        return true;
    }
};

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

struct ExpMpPairArgsHost {
    uint64_t wq_off;
    uint64_t wk_off;
    uint64_t wv_off;
    uint32_t K;
    uint32_t N_q;
    uint32_t N_k;
    uint32_t N_v;
    uint32_t stride_k;
    uint32_t stride_v;
    uint32_t tiles_q;
    uint32_t T;
    uint32_t nsg;
    uint32_t row_bytes;
    float    alpha;
    uint32_t _pad;
};
static_assert(sizeof(ExpMpPairArgsHost) == 72, "ExpMpPairArgsHost size must match Metal ExpMpPairArgs");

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

// Stage-1 Thin-KV / compact QSA indexer: the raw f32 indexer keys
// [max_ctx, 128] are written sequentially and pooled into the 8x smaller
// pooled buffer per 4-token block; rows below the block of the current
// position are never read again. Return whole 16 KiB pages of that dead
// prefix to the OS (MADV_FREE_REUSABLE) so long contexts do not keep
// ~64 MiB/layer of f32 history resident. Virtual layout unchanged.
static void m4_idx_raw_reuse(id<MTLBuffer> buf, size_t *freed) {
    if (buf && freed && *freed && buf.contents)
        ::madvise((uint8_t *)buf.contents, *freed, MADV_FREE_REUSE);
    if (freed) *freed = 0;
}

static void m4_idx_raw_release_dead(id<MTLBuffer> buf, size_t *freed, size_t dead_bytes) {
    static const int enabled = []() {
        const char *e = getenv("Q4H_IDX_RAW_MADV");
        return e ? atoi(e) != 0 : 1;
    }();
    if (!enabled || !buf || !freed || !buf.contents) return;
    const size_t end = q4_idx_raw::release_end(dead_bytes, buf.length);
    if (end <= *freed) return;
    if (::madvise((uint8_t *)buf.contents + *freed, end - *freed, MADV_FREE_REUSABLE) == 0) {
        *freed = end;
        static bool announced = false;
        if (!announced) {
            announced = true;
            printf("[q4h_m4] indexer raw prefix release ON (MADV_FREE_REUSABLE, dead rows returned to OS)\n");
            fflush(stdout);
        }
    } else {
        static bool warned = false;
        if (!warned) { warned = true; fprintf(stderr, "[q4h_m4] idx raw MADV_FREE_REUSABLE failed: %s\n", strerror(errno)); }
    }
}

// A continuation that starts below the already released boundary (a rewind that
// skipped reset / restore_prompt_state and landed more than the resident tail
// back) would write rows into pages still marked MADV_FREE_REUSABLE. Darwin
// requires MADV_FREE_REUSE before those pages are used again; reclaim the whole
// released prefix and reset the boundary so the later release starts from 0.
static void m4_idx_raw_prepare_write(id<MTLBuffer> buf, size_t *freed, size_t write_offset) {
    if (!buf || !freed || !buf.contents) return;
    if (!q4_idx_raw::write_needs_reuse(write_offset, *freed)) return;
    const size_t reuse_len = *freed;
    if (::madvise((uint8_t *)buf.contents, reuse_len, MADV_FREE_REUSE) == 0) {
        *freed = 0;
    } else {
        static bool warned = false;
        if (!warned) { warned = true; fprintf(stderr, "[q4h_m4] idx raw MADV_FREE_REUSE failed: %s\n", strerror(errno)); }
    }
}

struct M4TensorRef {
    uint64_t off     = 0;
    uint32_t type    = Q4_TYPE_F32;
    uint32_t K       = 0;
    uint32_t N       = 0;
    uint16_t buf_idx = 0;
    bool     valid   = false;
};

// Only blk.40 proposals use these optional buffers. Full-model attention
// remains unchanged, including when a proposal is rejected and replayed.
struct M4DraftIndex {
    M4TensorRef key, query, kn, qn;
    id<MTLComputePipelineState> pool = nil, normalize = nil, score = nil, select = nil, attend = nil;
    id<MTLBuffer> raw = nil, pooled = nil, query_f32 = nil, query_f16 = nil, scores = nil, blocks = nil, scratch_row = nil;
    uint32_t filled = 0, pooled_blocks = 0, calls = 0;
    uint64_t scanned = 0, selected = 0;
    size_t raw_freed_bytes = 0;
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

// Retain a small route histogram for a passage that overlaps the prompt's
// final query. No token IDs, hidden states or additional weights are saved.
struct M4PassageSeed {
    static constexpr int span = 48, layers = 12;
    int start = -1, matches = 0, length = 0, step_start = 0;
    int captured[layers] = {}, seeded_layers = 0, extra_slots = 0;
    uint16_t counts[layers][Q4_N_EXP] = {};
    bool rerank_only = false;

    bool plan(const int32_t *tokens, int n, int window) {
        if (!tokens || window < 4 || window > 256 || n < window + 2 * span) return false;
        const int end = n - window;
        // Limit each query term to eight previous occurrences. Common
        // punctuation and repeated template words carry little information.
        std::unordered_map<int32_t, int> frequency;
        for (int i = end; i < n; ++i) frequency[tokens[i]] = 0;
        for (int i = 0; i < end; ++i) {
            auto it = frequency.find(tokens[i]);
            if (it != frequency.end()) ++it->second;
        }
        std::vector<int> positions;
        for (int i = 0; i < end - span; ++i) {
            auto it = frequency.find(tokens[i]);
            if (it != frequency.end() && it->second <= 8) positions.push_back(i);
        }
        // Search for distinct terms in a single span, breaking ties by
        // recency. Leave separation from the regular recent-route window.
        for (size_t i = 0; i < positions.size(); ++i) {
            int first = positions[i], last = first, distinct = 0;
            for (size_t j = i; j < positions.size() && positions[j] < first + span; ++j) {
                last = positions[j];
                int &mark = frequency[tokens[last]];
                if (mark != -1 - first) { mark = -1 - first; ++distinct; }
            }
            if (distinct >= 4 && distinct >= matches) {
                matches = distinct;
                start = std::max(0, first + (last - first + 1 - span) / 2);
            }
        }
        length = n;
        return start >= 0;
    }

    void record(int il, int offset, const int32_t *routes, int T) {
        if (unsigned(il) >= layers || start < 0 || !routes || T <= 0 || offset < 0) return;
        const int first = step_start + offset;
        const int lo = std::max(first, start), hi = std::min(first + T, start + span);
        if (lo >= hi || lo != start + captured[il]) return;
        for (int i = (lo - first) * Q4_TOP_K; i < (hi - first) * Q4_TOP_K; ++i) {
            const int expert = routes[i];
            if (unsigned(expert) >= Q4_N_EXP) { captured[il] = -1; return; }
            ++counts[il][expert];
        }
        captured[il] += hi - lo;
    }
};

// Predict next-layer work without changing the verified top eight.
struct M4NextRoute {
    static constexpr int max_rows = M4_MAX_VERIFY_T, max_count = 24;
    struct Candidate { int id; float margin; };
    Candidate choices[max_count];
    int count = 0, limit = 0, layer = -1, queued = -1;
    id<MTLBuffer> logits = nil;
    uint64_t passes = 0, batches = 0, requested = 0, used = 0, bytes = 0, failures = 0;
    double ms = 0;

    void observe(int il, const int32_t *routes, int rows) {
        if (queued == il && routes && rows > 0 && rows <= max_rows) {
            bool active[Q4_N_EXP] = {};
            for (int j = 0; j < rows * Q4_TOP_K; ++j) {
                if (unsigned(routes[j]) < Q4_N_EXP) active[routes[j]] = true;
            }
            for (int j = 0; j < count; ++j) used += active[choices[j].id];
        }
        queued = -1;
        count = 0;
    }

    // One score per distinct eligible expert. A large positive gap above the
    // eighth logit leaves room for the residual to change before verification.
    void select(const float *logits, int rows, const layer_class_lru &cache, int seeded, float cutoff, bool cold = false) {
        count = 0;
        if (!logits || (!cold && seeded < 1) || rows < 1 || rows > max_rows || limit < 1 || limit > max_count ||
            !std::isfinite(cutoff) || cutoff < 0.f) return;
        float best[Q4_N_EXP];
        std::fill_n(best, Q4_N_EXP, -1.f);
        for (int t = 0; t < rows; ++t) {
            const float *x = logits + size_t(t)*Q4_N_EXP;
            int ids[Q4_TOP_K];
            int n = 0;
            for (int e = 0; e < Q4_N_EXP; ++e) {
                const float y = x[e];
                if (!std::isfinite(y)) return;
                if (n == Q4_TOP_K && y <= x[ids[n-1]]) continue;
                int k = std::min(n, Q4_TOP_K-1);
                while (k && x[ids[k-1]] < y) { ids[k] = ids[k-1]; --k; }
                ids[k] = e;
                if (n < Q4_TOP_K) ++n;
            }
            const float boundary = x[ids[Q4_TOP_K-1]];
            for (int e : ids) best[e] = std::max(best[e], x[e] - boundary);
        }
        for (int e = 0; e < Q4_N_EXP; ++e) {
            const float margin = best[e];
            const int slot = cache.slot_of[e];
            if (margin < cutoff || !std::isfinite(margin)) continue;
            const bool fresh = slot >= 0 && slot < seeded && slot < cache.n_filled && cache.last_use[e] == 0;
            if (cold ? slot >= 0 : !fresh) continue;
            if (count == limit && margin <= choices[count-1].margin) continue;
            int k = std::min(count, limit-1);
            while (k && choices[k-1].margin < margin) { choices[k] = choices[k-1]; --k; }
            choices[k] = {e,margin};
            if (count < limit) ++count;
        }
    }
};

// The one-layer projection can also identify likely first uses of weights
// retained during prefill. The workers only read occupied, untouched slots.
// Finish before the target layer can evict or overwrite any of them.
struct M4SeedWarm {
    M4NextRoute plan;
    dispatch_group_t group = dispatch_group_create();
    size_t offsets[M4NextRoute::max_count] = {};
    uint64_t finished[M4NextRoute::max_count] = {};
    uint64_t issued = 0, ready = 0, elapsed = 0, waited = 0;

    ~M4SeedWarm() {
        if (plan.queued >= 0) dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    }

    void start(int il, const float *scores, int rows, const layer_class_lru &cache,
               int seeded, const layer_exp_info &l, const void *mem, size_t bytes) {
        if (!group || plan.queued >= 0 || il < 1 || il >= 40 || !mem || seeded <= 0 ||
            seeded > cache.n_filled || cache.n_filled > cache.n_slots || cache.n_slots > Q4_N_EXP ||
            !l.slot_bytes || l.slab_byte_off >= bytes ||
            l.slot_bytes > (bytes - l.slab_byte_off) / seeded) return;
        const auto begin = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        ++plan.passes;
        plan.select(scores, rows, cache, seeded, .125f);
        const int count = plan.count;
        if (count) {
            const size_t stride = l.slot_bytes;
            for (int i = 0; i < count; ++i)
                offsets[i] = l.slab_byte_off + size_t(cache.slot_of[plan.choices[i].id]) * stride;
            plan.queued = il;
            plan.requested += count;
            plan.bytes += count * stride;
            ++plan.batches;
            const auto *base = static_cast<const volatile uint8_t *>(mem);
            const auto *starts = offsets;
            auto *done = finished;
            const int lanes = std::min(2, count);
            issued = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            for (int lane = 0; lane < lanes; ++lane) {
                dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                    constexpr size_t mask = 16383;
                    for (int j = lane; j < count; j += lanes) {
                        const size_t end = starts[j] + stride;
                        for (size_t off = starts[j]; off < end; off = (off | mask) + 1)
                            (void)base[off];
                        done[j] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    }
                });
            }
        }
        plan.ms += (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - begin) * 1e-6;
    }

    void finish(int il, const int32_t *routes, int rows) {
        if (plan.queued < 0) return;
        const auto demand = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        waited += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - demand;
        elapsed += *std::max_element(finished, finished + plan.count) - issued;
        if (plan.queued != il || !routes || rows < 1 || rows > M4_MAX_VERIFY_T) {
            ++plan.failures;
        } else {
            const auto *end = routes + rows * Q4_TOP_K;
            for (int j = 0; j < plan.count; ++j)
                if (finished[j] <= demand && std::find(routes, end, plan.choices[j].id) != end)
                    ++ready;
        }
        plan.observe(il, routes, rows);
    }
};

struct M4ReadCounters {
    uint64_t projected = 0, copied = 0, read_bytes = 0, saved_bytes = 0, failures = 0;
    uint64_t ready = 0, late = 0, window_ns = 0, early_ns = 0, late_ns = 0;
    double waited = 0;
    void add(const M4ReadCounters &other) {
        projected += other.projected; copied += other.copied;
        read_bytes += other.read_bytes; saved_bytes += other.saved_bytes;
        failures += other.failures; waited += other.waited;
        ready += other.ready; late += other.late; window_ns += other.window_ns;
        early_ns += other.early_ns; late_ns += other.late_ns;
    }
};

// Estimate the bytes that can arrive before the next router asks for them.
// Only completed D1 batches update the estimate. Use separate time windows
// for recurrent and attention targets and one storage rate for the device.
struct M4ReadWindow {
    int cutoff = 0;
    double ns[2] = {1350000., 2000000.};
    double bytes_per_ns = 3.6;
    uint64_t samples = 0, trimmed = 0, limited = 0, selected = 0, last_bytes = 0;
    uint64_t extra = 0, extra_used = 0, extra_ready = 0, extra_bytes = 0, extra_saved = 0;
    int ordinary = 0;

    int admit(int il, const M4NextRoute &plan, size_t bytes) {
        const double budget = ns[il % 4 == 3] * bytes_per_ns * .85;
        // Keep at least the top choice for feedback even on a slow read.
        const int keep = std::min(plan.count, std::max(1, int(budget / bytes)));
        selected += plan.count;
        trimmed += plan.count - keep;
        limited += keep < plan.count;
        ordinary = keep;
        while (ordinary && plan.choices[ordinary-1].margin < q4_predict::original.wide_cutoff)
            --ordinary;
        extra += keep - ordinary;
        extra_bytes += (keep - ordinary) * bytes;
        last_bytes = keep * bytes;
        return keep;
    }

    void observe(int il, uint64_t issued, uint64_t demand, uint64_t last) {
        if (!last_bytes || demand <= issued || last <= issued) return;
        // Bound long GPU stalls and avoid fitting bandwidth to single reads
        // where fixed dispatch and storage latency dominate.
        auto &estimate = ns[il % 4 == 3];
        estimate += .25 * (std::clamp(double(demand-issued), 500000., 2500000.) - estimate);
        if (last_bytes >= 2000000) {
            const double rate = std::clamp(double(last_bytes) / (last-issued), 1., 4.5);
            bytes_per_ns += .125 * (rate - bytes_per_ns);
        }
        ++samples;
    }
};

// A separate CPU-to-GPU timeline for the joined demand worker. The normal
// GPU-to-CPU completion event can signal independently of this timeline.
struct M4DemandFence {
    id<MTLSharedEvent> event = nil;
    uint64_t batches = 0, early = 0, lead_ns = 0, signal_ns = 0;

    void record(uint64_t committed, uint64_t filled, uint64_t signaled) {
        if (committed < filled) {
            ++early;
            lead_ns += filled - committed;
        }
        signal_ns += signaled - filled;
    }
};

// A zero completion target still means the command was submitted when
// polling is disabled. Track submission separately to prevent a second commit.
struct M4TrunkSubmission {
    bool submitted = false;
    uint64_t target = 0;
};

// Inspect the actual pinned hits of split batches. Never touch boundary
// pages shared with adjacent slots being filled by the demand worker.
struct M4HitPages {
    using Interval = Q4HVerifyTiming::Interval;
    struct Sample {
        int slots = 0, cold = 0, pages = 0, absent = 0, out = 0, touched = 0;
        uint64_t join_ns = 0;
        double issued = 0, to_gpu = -1, kernel = -1;
        double before = 0, inside = 0, after = 0;

        // Partition only the unaccounted wait preceding the hit buffer.
        // Exclude the current buffer's kernel interval, already accounted for.
        void attribute(Interval wait, Interval current, Interval earlier) {
            if (!wait.valid() || !earlier.valid()) return;
            const auto net = [&](Interval span) {
                const auto part = span.clipped(wait);
                return part.ms() - part.clipped(current).ms();
            };
            before += net({wait.left, earlier.left});
            inside += net(earlier);
            after += net({earlier.right, wait.right});
        }
    };
    Sample samples[40];
    Sample *pending = nullptr;
    int mode, failures = 0;
    unsigned completed = 0;
    bool stalled = false, previous_stall = false;
    const size_t page = size_t(getpagesize());
    uint64_t scan_ns = 0, join_ns = 0;
    dispatch_group_t group = dispatch_group_create();
    std::vector<const uint8_t *> touches;

    using Probe = int (*)(const void *, size_t, char *);
    const Probe probe;
    explicit M4HitPages(int m, Probe query = ::mincore) : mode(m), probe(query) {}
    ~M4HitPages() { finish(); }

    // Modes 5 and 6 keep the timing samples on every split, including
    // those where we skip mincore and leave the GPU schedule untouched.
    bool should_probe(int layer) const {
        if (mode == 5) return completed >= 2 && layer < 18;
        if (mode == 6) return (stalled || previous_stall) && layer < 18;
        return true;
    }
    void observe(double inside_ms) {
        // Compare at the same microsecond precision as the logged interval.
        if (std::llround(inside_ms * 1000) >= 5000) stalled = true;
    }
    void next_pass() {
        ++completed;
        previous_stall = stalled;
        stalled = false;
    }

    // 'late' initially marks true misses. Deferring a cold hit only changes
    // its Metal slice. The cache, read jobs and route weights stay unchanged.
    void inspect(int il, const uint16_t *counts, bool *late, int slots, const uint8_t *base,
                 size_t length, size_t stride) {
        if (unsigned(il) >= 40 || !counts || !late || !base || slots <= 0 || slots > Q4_N_EXP ||
            !stride || stride > length / slots || stride / page > 512 || !group || !touches.empty()) {
            ++failures;
            return;
        }
        auto &s = samples[il];
        pending = &s;
        if (!should_probe(il)) {
            for (int i = 0; i < slots; ++i) s.slots += counts[i] && !late[i];
            return;
        }
        const auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        char flags[512];
        for (int i = 0; i < slots; ++i) {
            if (!counts[i] || late[i]) continue;
            ++s.slots;
            const auto [addr, len] = M4EvictedPages::interior(uintptr_t(base + i * stride), stride, page);
            if (!len) continue;
            const auto *ptr = reinterpret_cast<const uint8_t *>(addr);
            // Most cold slots in full scans had every interior page out.
            // Sample one center page to avoid probing entire MiB ranges.
            const bool sample = mode >= 3;
            const size_t n_full = len / page;
            const uint8_t *query = sample ? ptr + n_full / 2 * page : ptr;
            if (probe(query, sample ? page : len, flags)) { ++failures; continue; }
            const int prior = s.absent;
            const int n = sample ? 1 : int(n_full);
            s.pages += n;
            for (int j = 0; j < n; ++j) {
                if (flags[j] & MINCORE_INCORE) continue;
                ++s.absent;
                s.out += (flags[j] & MINCORE_PAGED_OUT) != 0;
                if (mode == 2) touches.push_back(ptr + j * page);
            }
            if (s.absent > prior) {
                ++s.cold;
                if (mode >= 4) {
                    for (size_t j = 0; j < n_full; ++j) touches.push_back(ptr + j * page);
                }
                if (mode == 2 || mode >= 4) late[i] = true;
            }
        }
        s.touched = int(touches.size());
        const auto *addresses = touches.data();
        const size_t count = touches.size(), lanes = std::min<size_t>(count, 2);
        for (size_t k = 0; k < lanes; ++k) {
            dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                for (size_t j = k; j < count; j += lanes)
                    (void)*static_cast<const volatile uint8_t *>(addresses[j]);
            });
        }
        scan_ns += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
    }
    void finish() {
        if (touches.empty()) return;
        const auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        const auto waited = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
        join_ns += waited;
        if (pending) pending->join_ns += waited;
        touches.clear();
    }
    void collect(id<MTLCommandBuffer> cb) {
        auto *s = pending;
        pending = nullptr;
        if (!s || !s->issued || !cb) return;
        if (mode == 6) observe(s->inside);
        const Interval gpu{cb.GPUStartTime, cb.GPUEndTime}, k{cb.kernelStartTime, cb.kernelEndTime};
        if (gpu.valid() && gpu.left >= s->issued) {
            s->to_gpu = (gpu.left - s->issued) * 1000;
            if (k.valid()) s->kernel = k.clipped({s->issued, gpu.left}).ms();
        }
    }
    void report() {
        printf("[q4h_m4] hit pages mode=%d page=%zu scan_ms=%.3f join_ms=%.3f failures=%d\n",
               mode, page, scan_ns * 1e-6, join_ns * 1e-6, failures);
        for (int il = 0; il < 40; ++il) {
            auto &s = samples[il];
            if (s.issued)
                printf("[q4h_m4] hit L%d slots=%d cold=%d pages=%d absent=%d out=%d touched=%d to_gpu=%.3f kernel=%.3f gap=%.3f/%.3f/%.3f join_ns=%llu\n",
                       il, s.slots, s.cold, s.pages, s.absent, s.out, s.touched, s.to_gpu, s.kernel,
                       s.before, s.inside, s.after, (unsigned long long)s.join_ns);
            s = {};
        }
        failures = 0;
        scan_ns = join_ns = 0;
        pending = nullptr;
        next_pass();
    }
};

struct M4PreemptCtrl {
    int mode = 0;           // 0=off, 1=preempt+D2-pause, 2=preempt+D2-abort
    size_t chunk_bytes = 0; // 0=whole plane, else 64K/128K/256K chunked pread
    int workers = 0;        // 0=3*count, else 1..8 priority-ordered worker pool
    int iopol = 0;          // 0=USER_INTERACTIVE, 1=USER_INITIATED, 2=UTILITY+IOPOL_UTILITY
    std::atomic<int> demand_active{0};
    std::atomic<uint64_t> skipped_planes{0};
    std::atomic<uint64_t> aborted_chunks{0};
    std::atomic<uint64_t> reclaimed_experts{0};
    std::atomic<uint64_t> helped_planes{0};
    std::atomic<uint64_t> paused_chunks{0};
    std::atomic<uint64_t> actual_bytes{0};
    std::atomic<uint64_t> saved_spec_bytes{0};
    std::atomic<uint64_t> early_batches{0};
    // Adaptive miss-rate gate: pauses next-route GPU matmul + predictor when SLRU hit rate
    // is high enough that small 1-2 miss reads already hide behind GPU ShExp + HIT MoE.
    bool adaptive_enabled = false;
    bool adaptive_active = false;
    float adaptive_miss_ema = 2.0f;
    uint64_t adaptive_skipped = 0;
};

// Stage speculative reads outside the occupied LRU. An unused prediction
// cannot evict a weight, alter a route or overwrite a verified slot.
struct M4NextReads : M4ReadCounters {
    std::unique_ptr<q4_predict::History> predictor;
    std::unique_ptr<M4SeedWarm> warm;
    M4ReadWindow window;
    static constexpr int capacity = 8;
    static constexpr size_t stride = 2 << 20;
    std::unique_ptr<M4NextReads> odd;
    std::shared_ptr<M4PreemptCtrl> preempt;
    std::unique_ptr<uint8_t, decltype(&free)> storage{nullptr, free};
    dispatch_group_t reads = nil;
    // One short-lived task per layer with misses. Only the caller reuses
    // the prediction bank, after the demand task and its copies finish.
    dispatch_group_t demand_group = nil;
    M4DemandFence fence;
    std::unique_ptr<M4HitPages> hit_pages;
    uint64_t demand_batches = 0, demand_misses = 0, demand_bytes = 0, demand_saved = 0;
    double demand_elapsed_ms = 0, demand_wait_ms = 0, drain_ms = 0;
    uint64_t prepared_trunks = 0;
    double prepare_ms = 0;
    int layer = -1, count = 0, slots = 0, ids[capacity] = {};
    bool vacant = false;
    int first = 0, borrowed = 0;
    uint8_t *dest[capacity] = {};
    uint64_t vacant_reads = 0, in_place = 0, in_place_bytes = 0, bypassed = 0;
    bool complete[capacity * 3] = {};
    uint64_t issued_ns = 0, finished_ns[capacity * 3] = {};
    // Lock-free early-preemption & chunked speculative I/O state (opt-in via Q4H_NEXT_PREEMPT):
    std::atomic<int> next_task{0};
    std::atomic<uint8_t> bank_cancel{0};
    std::atomic<uint8_t> slot_cancel[capacity];
    std::atomic<uint8_t> slot_needed[capacity];
    // 0=PENDING, 1=RUNNING, 2=DONE_OK, 3=CANCELLED/RECLAIMED, 4=IO_ERROR
    std::atomic<int> plane_state[capacity * 3];
    bool plane_helped[capacity * 3] = {};
    bool expert_reclaimed[capacity] = {};
    bool preempted_this_layer = false;

    M4NextReads() {
        for (int i = 0; i < capacity; ++i) {
            slot_cancel[i].store(0, std::memory_order_relaxed);
            slot_needed[i].store(0, std::memory_order_relaxed);
        }
        for (int t = 0; t < capacity * 3; ++t) plane_state[t].store(0, std::memory_order_relaxed);
    }

    int distance() const { return odd ? 2 : 1; }
    M4NextReads &bank(int il) { return odd && (il & 1) ? *odd : *this; }
    bool preempt_enabled() const { return preempt && preempt->mode > 0; }

    ~M4NextReads() {
        if (preempt_enabled() && count) bank_cancel.store(1, std::memory_order_release);
        join();
    }

    bool allocate(int limit = 3, int ahead = 1) {
        void *ptr = nullptr;
        if (storage || limit < 1 || limit > capacity || ahead < 1 || ahead > 2 ||
            posix_memalign(&ptr, 16384, limit * stride)) return false;
        storage.reset(static_cast<uint8_t *>(ptr));
        slots = limit;
        if (!preempt) preempt = std::make_shared<M4PreemptCtrl>();
        if (ahead == 2) {
            odd = std::make_unique<M4NextReads>();
            odd->preempt = preempt;
            if (!odd->allocate(limit)) return false;
        }
        reads = dispatch_group_create();
        return reads != nil;
    }

    void cancel_and_join_all() {
        if (preempt_enabled() && count) {
            bank_cancel.store(1, std::memory_order_release);
            for (int i = 0; i < count; ++i) slot_cancel[i].store(1, std::memory_order_release);
        }
        join();
        count = 0;
        borrowed = 0;
        layer = -1;
        preempted_this_layer = false;
        if (odd) odd->cancel_and_join_all();
        if (demand_group) dispatch_group_wait(demand_group, DISPATCH_TIME_FOREVER);
    }

    void join() {
        if (!count) return;
        const double start = CFAbsoluteTimeGetCurrent();
        dispatch_group_wait(reads, DISPATCH_TIME_FOREVER);
        waited += (CFAbsoluteTimeGetCurrent() - start) * 1000;
    }

    uint64_t submit(int fd, int il, const layer_exp_info &l, const M4NextRoute &plan,
                    const q4h_engine_t *eng = nullptr) {
        if (count || !storage || !reads || plan.count <= 0 || plan.count > slots ||
            unsigned(il) >= 40 || fd < 0 || !l.slot_bytes || l.slot_bytes > stride) return 0;
        const size_t len[3] = {l.gate_exp_bytes, l.up_exp_bytes, l.down_exp_bytes};
        const size_t off[3] = {l.slot_off_gate, l.slot_off_up, l.slot_off_down};
        const uint64_t src[3] = {l.gate_off, l.up_off, l.down_off};
        for (int p = 0; p < 3; ++p)
            if (!len[p] || len[p] > l.slot_bytes || off[p] > l.slot_bytes - len[p]) return 0;
        for (int i = 0; i < plan.count; ++i)
            if (unsigned(plan.choices[i].id) >= Q4_N_EXP) return 0;
        layer = il;
        // The prior demand worker has joined before the caller can submit
        // the next forecast, even when ranking overlaps the previous reads.
        count = window.cutoff ? window.admit(il, plan, len[0] + len[1] + len[2]) : plan.count;
        first = borrowed = 0;
        preempted_this_layer = false;
        uint8_t *slab = nullptr;
        if (vacant && eng && !odd && eng->slru_mem && !eng->all_experts_resident) {
            const auto &cache = eng->layer_lru[il];
            const int lim = (cache.active_slots > 0 && cache.active_slots <= cache.n_slots)
                          ? cache.active_slots : cache.n_slots;
            if (cache.n_filled >= 0 && cache.n_filled < lim && cache.n_slots <= Q4_N_EXP &&
                l.slab_byte_off < eng->slru_bytes &&
                l.slot_bytes <= (eng->slru_bytes - l.slab_byte_off) / cache.n_slots) {
                first = cache.n_filled;
                borrowed = std::min(count, lim - first);
                slab = static_cast<uint8_t *>(eng->slru_mem) + l.slab_byte_off;
                vacant_reads += borrowed;
            }
        }
        issued_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (preempt_enabled()) {
            next_task.store(0, std::memory_order_relaxed);
            bank_cancel.store(0, std::memory_order_relaxed);
            for (int i = 0; i < count; ++i) {
                ids[i] = plan.choices[i].id;
                dest[i] = i < borrowed ? slab + (first + i) * l.slot_bytes : storage.get() + i * stride;
                slot_cancel[i].store(0, std::memory_order_relaxed);
                slot_needed[i].store(0, std::memory_order_relaxed);
                expert_reclaimed[i] = false;
                for (int p = 0; p < 3; ++p) {
                    const int t = i * 3 + p;
                    plane_state[t].store(0, std::memory_order_relaxed);
                    plane_helped[t] = false;
                    complete[t] = false;
                    finished_ns[t] = 0;
                }
            }
            const int total_tasks = count * 3;
            const int n_workers = (preempt->workers > 0)
                ? std::min(total_tasks, preempt->workers)
                : total_tasks;
            const int iopol = preempt->iopol;
            const qos_class_t qos = (iopol == 2) ? QOS_CLASS_UTILITY
                                  : (iopol == 1) ? QOS_CLASS_USER_INITIATED
                                                 : QOS_CLASS_USER_INTERACTIVE;
            auto queue = dispatch_get_global_queue(qos, 0);
            const size_t chunk = preempt->chunk_bytes;
            const int mode = preempt->mode;
            auto *self = this;
            auto ctrl = preempt;
            const size_t l0 = len[0], l1 = len[1], l2 = len[2];
            const size_t o0 = off[0], o1 = off[1], o2 = off[2];
            const uint64_t s0 = src[0], s1 = src[1], s2 = src[2];
            for (int w = 0; w < n_workers; ++w) {
                dispatch_group_async(reads, queue, ^{
                    int prev_iop = -1;
                    if (iopol == 2) {
                        prev_iop = getiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD);
                        if (prev_iop >= 0) setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_UTILITY);
                    }
                    const size_t tlen[3] = {l0, l1, l2};
                    const size_t toff[3] = {o0, o1, o2};
                    const uint64_t tsrc[3] = {s0, s1, s2};
                    for (;;) {
                        if (self->bank_cancel.load(std::memory_order_acquire)) break;
                        const int task = self->next_task.fetch_add(1, std::memory_order_relaxed);
                        if (task >= total_tasks) break;
                        const int i = task / 3, p = task % 3;
                        const size_t size = tlen[p];
                        int exp = 0;
                        if (!self->plane_state[task].compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
                            continue;
                        }
                        if (self->slot_cancel[i].load(std::memory_order_acquire) ||
                            self->bank_cancel.load(std::memory_order_acquire)) {
                            self->complete[task] = false;
                            self->plane_state[task].store(3, std::memory_order_release);
                            ctrl->skipped_planes.fetch_add(1, std::memory_order_relaxed);
                            ctrl->saved_spec_bytes.fetch_add(size, std::memory_order_relaxed);
                            continue;
                        }
                        uint8_t *dst = self->dest[i] + toff[p];
                        const off_t pos = off_t(tsrc[p] + uint64_t(self->ids[i]) * size);
                        size_t done = 0;
                        bool ok = true;
                        bool aborted = false;
                        while (done < size) {
                            if (self->slot_cancel[i].load(std::memory_order_acquire) ||
                                self->bank_cancel.load(std::memory_order_acquire)) {
                                ok = false;
                                aborted = true;
                                ctrl->aborted_chunks.fetch_add(1, std::memory_order_relaxed);
                                ctrl->saved_spec_bytes.fetch_add(size - done, std::memory_order_relaxed);
                                break;
                            }
                            if (!self->slot_needed[i].load(std::memory_order_acquire) &&
                                ctrl->demand_active.load(std::memory_order_acquire) > 0) {
                                if (mode >= 2) {
                                    ok = false;
                                    aborted = true;
                                    ctrl->aborted_chunks.fetch_add(1, std::memory_order_relaxed);
                                    ctrl->saved_spec_bytes.fetch_add(size - done, std::memory_order_relaxed);
                                    break;
                                }
                                ctrl->paused_chunks.fetch_add(1, std::memory_order_relaxed);
                                while (ctrl->demand_active.load(std::memory_order_acquire) > 0 &&
                                       !self->slot_cancel[i].load(std::memory_order_acquire) &&
                                       !self->bank_cancel.load(std::memory_order_acquire) &&
                                       !self->slot_needed[i].load(std::memory_order_acquire)) {
                                    usleep(25);
                                }
                                continue;
                            }
                            const size_t step = chunk ? std::min(chunk, size - done) : (size - done);
                            if (::pread(fd, dst + done, step, pos + off_t(done)) != ssize_t(step)) {
                                ok = false;
                                break;
                            }
                            done += step;
                            ctrl->actual_bytes.fetch_add(step, std::memory_order_relaxed);
                        }
                        self->finished_ns[task] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                        self->complete[task] = ok;
                        self->plane_state[task].store(ok ? 2 : (aborted ? 3 : 4), std::memory_order_release);
                    }
                    if (iopol == 2 && prev_iop >= 0) {
                        setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, prev_iop);
                    }
                });
            }
        } else {
            auto queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            for (int i = 0; i < count; ++i) {
                ids[i] = plan.choices[i].id;
                dest[i] = i < borrowed ? slab + (first + i) * l.slot_bytes : storage.get() + i * stride;
                for (int p = 0; p < 3; ++p) {
                    auto *dst = dest[i] + off[p];
                    const size_t size = len[p];
                    const off_t pos = off_t(src[p] + uint64_t(ids[i]) * size);
                    bool *ok = complete + i * 3 + p;
                    auto *done = finished_ns + i * 3 + p;
                    dispatch_group_async(reads, queue, ^{
                        *ok = ::pread(fd, dst, size, pos) == ssize_t(size);
                        *done = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    });
                }
            }
        }
        projected += count;
        const uint64_t bytes = count * (len[0] + len[1] + len[2]);
        read_bytes += bytes;
        return bytes;
    }

    // Signal cancellation of false-positive predictions the instant router
    // misses are known, before GPU encoding or demand I/O begins. Idempotent.
    template<class Job>
    void preempt_router(int il, const layer_exp_info &l, const Job *misses, int n) {
        if (!preempt_enabled() || !count || preempted_this_layer) return;
        preempted_this_layer = true;
        const size_t len[3] = {l.gate_exp_bytes, l.up_exp_bytes, l.down_exp_bytes};
        if (il != layer || n <= 0) {
            bank_cancel.store(1, std::memory_order_release);
            for (int i = 0; i < count; ++i) {
                slot_cancel[i].store(1, std::memory_order_release);
                for (int p = 0; p < 3; ++p) {
                    int exp = 0;
                    if (plane_state[3 * i + p].compare_exchange_strong(exp, 3, std::memory_order_acq_rel)) {
                        preempt->skipped_planes.fetch_add(1, std::memory_order_relaxed);
                        preempt->saved_spec_bytes.fetch_add(len[p], std::memory_order_relaxed);
                    }
                }
            }
            return;
        }
        for (int i = 0; i < count; ++i) {
            bool matched = false;
            for (int j = 0; j < n; ++j) {
                if (misses[j].exp_id == ids[i]) { matched = true; break; }
            }
            if (!matched) {
                slot_cancel[i].store(1, std::memory_order_release);
                for (int p = 0; p < 3; ++p) {
                    int exp = 0;
                    if (plane_state[3 * i + p].compare_exchange_strong(exp, 3, std::memory_order_acq_rel)) {
                        preempt->skipped_planes.fetch_add(1, std::memory_order_relaxed);
                        preempt->saved_spec_bytes.fetch_add(len[p], std::memory_order_relaxed);
                    }
                }
            } else {
                slot_needed[i].store(1, std::memory_order_release);
                // Reclaim true-positive experts whose 3 planes have not started at all:
                // demand fetch() will read them directly into slab_mem at USER_INTERACTIVE priority.
                int claimed = 0;
                for (int p = 0; p < 3; ++p) {
                    int exp = 0;
                    if (plane_state[3 * i + p].compare_exchange_strong(exp, 3, std::memory_order_acq_rel)) {
                        plane_helped[3 * i + p] = true;
                        ++claimed;
                    }
                }
                if (claimed == 3) {
                    expert_reclaimed[i] = true;
                    preempt->reclaimed_experts.fetch_add(1, std::memory_order_relaxed);
                    preempt->saved_spec_bytes.fetch_add(len[0] + len[1] + len[2], std::memory_order_relaxed);
                } else if (claimed > 0) {
                    for (int p = 0; p < 3; ++p) {
                        if (plane_helped[3 * i + p]) {
                            preempt->helped_planes.fetch_add(1, std::memory_order_relaxed);
                            preempt->saved_spec_bytes.fetch_add(len[p], std::memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }

    // The real router acquired its slots in ordinary sorted order. Exchange
    // destinations only among its pinned misses, before encoding addresses.
    // The writers still own the incoming bytes until consume() joins them.
    // Any borrowed slot beyond the admitted prefix remains a safe copy source.
    template<class Job>
    void place(int il, layer_class_lru &cache, Job *jobs, int n, int *by_expert) const {
        if (il != layer || !borrowed || !n) return;
        bool changed = false;
        for (int i = 0; i < std::min(borrowed, n); ++i) {
            int src = -1, dst = -1;
            for (int j = 0; j < n; ++j) {
                if (jobs[j].exp_id == ids[i]) src = j;
                if (jobs[j].slot == first + i) dst = j;
            }
            if (src >= 0 && dst >= 0 && src != dst) {
                std::swap(jobs[src].slot, jobs[dst].slot);
                changed = true;
            }
        }
        if (!changed) return;
        // All hits were promoted first. Rebuild just the miss tails, in
        // the original key order, so future victim choices stay unchanged.
        for (int j = 0; j < n; ++j) cache.unlink(jobs[j].slot);
        for (int j = 0; j < n; ++j) {
            const int slot = jobs[j].slot, e = jobs[j].exp_id;
            cache.key_of[slot] = e;
            cache.slot_of[e] = by_expert[e] = slot;
            cache.push_tail(cache.crf_to_class(cache.crf[e]), slot);
        }
    }

    // Join before inspecting status, even on an all-hit layer or error.
    // Short reads invalidate the whole expert so the regular loader retries.
    template<class Job>
    uint64_t consume(int il, const layer_exp_info &l, Job *misses, int n, uint64_t demand = 0) {
        if (!count) return 0;
        // The ordinary demand reader would start here. Compare this time
        // against all three completed reads only after the group has joined.
        if (!demand) demand = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (preempt_enabled()) preempt_router(il, l, misses, n);
        join();
        if (window.cutoff && layer == il && std::all_of(complete, complete + 3*count, [](bool x){ return x; }))
            window.observe(il, issued_ns, demand, *std::max_element(finished_ns, finished_ns + 3*count));
        int matched = 0;
        const bool is_preempt = preempt_enabled();
        for (int i = 0; i < count; ++i) {
            if (is_preempt) {
                bool io_err = false;
                for (int p = 0; p < 3; ++p)
                    if (plane_state[3 * i + p].load(std::memory_order_relaxed) == 4) io_err = true;
                if (io_err) { ++failures; continue; }
                if (expert_reclaimed[i] || !complete[3*i] || !complete[3*i+1] || !complete[3*i+2]) continue;
            } else if (!complete[3*i] || !complete[3*i+1] || !complete[3*i+2]) {
                ++failures;
                continue;
            }
            if (il != layer) continue;
            for (int j = 0; j < n; ++j) {
                if (misses[j].exp_id != ids[i]) continue;
                misses[j].prefetched = dest[i];
                const auto finish = *std::max_element(finished_ns + 3*i, finished_ns + 3*i + 3);
                window_ns += demand - issued_ns;
                if (finish <= demand) { ++ready; early_ns += demand - finish; }
                else { ++late; late_ns += finish - demand; }
                if (window.cutoff && i >= window.ordinary) {
                    ++window.extra_used;
                    window.extra_ready += finish <= demand;
                    window.extra_saved += l.gate_exp_bytes + l.up_exp_bytes + l.down_exp_bytes;
                }
                ++matched;
                break;
            }
        }
        count = 0;
        borrowed = 0;
        layer = -1;
        preempted_this_layer = false;
        copied += matched;
        const uint64_t bytes = matched * (l.gate_exp_bytes + l.up_exp_bytes + l.down_exp_bytes);
        saved_bytes += bytes;
        return bytes;
    }

    // Immediate demand load: cancels false-positive speculative reads, launches
    // unpredicted & reclaimed demand preads immediately WITHOUT waiting on join(),
    // copies completed predictions, helps PENDING planes of half-started true
    // positives directly into slab_mem, and joins only at the end.
    template<class Job>
    uint64_t load_preempt(int fd, int il, const layer_exp_info &l, Job *jobs, int n,
                          uint8_t *slab, uint64_t demand = 0) {
        if (!demand) demand = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        struct DemandGuard {
            std::atomic<int> *c;
            explicit DemandGuard(std::atomic<int> *p) : c(p) { if (c) c->fetch_add(1, std::memory_order_acq_rel); }
            ~DemandGuard() { if (c) c->fetch_sub(1, std::memory_order_release); }
        } guard(preempt ? &preempt->demand_active : nullptr);

        preempt_router(il, l, jobs, n);

        int pred_slot[Q4_N_EXP];
        for (int j = 0; j < n; ++j) {
            pred_slot[j] = -1;
            if (il == layer && count > 0) {
                for (int i = 0; i < count; ++i) {
                    if (!expert_reclaimed[i] && ids[i] == jobs[j].exp_id) {
                        pred_slot[j] = i;
                        break;
                    }
                }
            }
        }
        if (count > 0) preempt->early_batches.fetch_add(1, std::memory_order_relaxed);

        const size_t total_jobs = size_t(n) * 3;
        const size_t sz0 = l.gate_exp_bytes, sz1 = l.up_exp_bytes, sz2 = l.down_exp_bytes;
        const size_t tg0 = l.slot_off_gate, tg1 = l.slot_off_up, tg2 = l.slot_off_down;
        const uint64_t sr0 = l.gate_off, sr1 = l.up_off, sr2 = l.down_off;
        auto *self = this;
        const int *ps = pred_slot;
        const int b_first = first, b_count = borrowed;
        const size_t s_bytes = l.slot_bytes;
        dispatch_apply(total_jobs, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t k) {
            const size_t sizes[3] = {sz0, sz1, sz2};
            const size_t targets[3] = {tg0, tg1, tg2};
            const uint64_t sources[3] = {sr0, sr1, sr2};
            const size_t j = k / 3, plane = k % 3;
            const auto &job = jobs[j];
            const size_t len = sizes[plane];
            uint8_t *dst = slab + size_t(job.slot) * s_bytes + targets[plane];
            const uint64_t src = sources[plane] + uint64_t(job.exp_id) * len;
            const int pi = ps[j];
            if (pi >= 0) {
                const int task = 3 * pi + int(plane);
                if (self->plane_helped[task]) {
                    const bool ok = ::pread(fd, dst, len, (off_t)src) == ssize_t(len);
                    self->finished_ns[task] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    self->complete[task] = ok;
                    self->plane_state[task].store(ok ? 2 : 4, std::memory_order_release);
                    return;
                }
                int st = self->plane_state[task].load(std::memory_order_acquire);
                int spins = 0;
                while (st == 1 && spins < 200) {
                    usleep(10);
                    ++spins;
                    st = self->plane_state[task].load(std::memory_order_acquire);
                }
                if (st == 2) {
                    if (dst != self->dest[pi] + targets[plane])
                        memcpy(dst, self->dest[pi] + targets[plane], len);
                    return;
                }
                // If still running after 2 ms (e.g. OS throttled background thread),
                // cancel this staging slot and read directly into disjoint slab_mem
                // (never skip wait if vacant-borrowing into the same dst).
                if (st == 1) {
                    if (dst == self->dest[pi] + targets[plane]) {
                        while ((st = self->plane_state[task].load(std::memory_order_acquire)) == 1) usleep(10);
                        if (st == 2) return;
                    } else {
                        self->slot_cancel[pi].store(1, std::memory_order_release);
                    }
                }
                // Fallback for aborted/failed/timed-out speculative plane: read directly into dst.
                ::pread(fd, dst, len, (off_t)src);
                return;
            }
            // If vacant borrowing was active and a cancelled borrowed slot is reused by
            // an unpredicted miss, wait for its cancelled writer to exit before overwriting.
            if (b_count > 0 && job.slot >= b_first && job.slot < b_first + b_count) {
                const int bi = job.slot - b_first;
                const int task = 3 * bi + int(plane);
                while (self->plane_state[task].load(std::memory_order_acquire) == 1) usleep(10);
            }
            ::pread(fd, dst, len, (off_t)src);
        });

        // Release D2 pause before join() so other bank can resume while we reap.
        if (preempt) {
            preempt->demand_active.fetch_sub(1, std::memory_order_release);
            guard.c = nullptr;
        }
        const uint64_t reused = consume(il, l, jobs, n, demand);
        if (vacant && reused) {
            int placed = 0;
            for (int j = 0; j < n; ++j)
                placed += jobs[j].prefetched == slab + size_t(jobs[j].slot) * l.slot_bytes;
            in_place += placed;
            in_place_bytes += placed * (l.gate_exp_bytes + l.up_exp_bytes + l.down_exp_bytes);
            if (placed == n) ++bypassed;
        }
        return reused;
    }

    template<class Job, class Fetch>
    uint64_t load(int il, const layer_exp_info &l, Job *jobs, int n, uint8_t *slab,
                  const Fetch &fetch, uint64_t demand = 0) {
        uint64_t reused = consume(il, l, jobs, n, demand);
        int placed = 0;
        if (vacant && reused) {
            for (int j = 0; j < n; ++j)
                placed += jobs[j].prefetched == slab + size_t(jobs[j].slot) * l.slot_bytes;
            in_place += placed;
            in_place_bytes += placed * (l.gate_exp_bytes + l.up_exp_bytes + l.down_exp_bytes);
        }
        if (placed < n) fetch();
        else ++bypassed;
        return reused;
    }
};

// Use experts just below the router cutoff as cache candidates only.
// The top eight executed by the model and their weights stay untouched.
struct M4RouterSeed {
    int extra_limit = 0, layer = -1, rows = 0, layers = 0, extra_slots = 0;
    int fill_percent = 0;
    uint16_t near_count[Q4_N_EXP] = {};
    double ms = 0;

    // The cache assigns different capacities to layers according to
    // expert diversity. Preserve that distribution for the initial fill
    // while leaving space for misses. Never enlarge the caller's budget.
    int initial_limit(int slots, int budget) const {
        if (fill_percent <= 0 || fill_percent > 100 || slots <= 0 || slots > Q4_N_EXP)
            return budget;
        return std::min(budget, (slots * fill_percent + 50) / 100);
    }

    // Bound speculative admissions per layer. The layer's slot capacity,
    // configured seed ceiling and available-memory check still apply.
    static int parse_limit(const char *v, int maximum = 16) {
        if (!v || *v < '1' || *v > '9') return 0;
        int n = 0;
        for (; *v; ++v) {
            if (*v < '0' || *v > '9') return 0;
            n = 10 * n + (*v - '0');
            if (n > maximum) return 0;
        }
        return n;
    }

    bool capture(int il, int T, int window, const float *logits, const int32_t *routes) {
        layer = -1;
        if (unsigned(il) >= 40 || !logits || !routes || window < 1 || window > 256 || T < window)
            return false;
        memset(near_count, 0, sizeof(near_count));
        int order[Q4_N_EXP];
        for (int t = T - window; t < T; ++t) {
            const auto *x = logits + size_t(t) * Q4_N_EXP;
            for (int e = 0; e < Q4_N_EXP; ++e) {
                if (!std::isfinite(x[e])) return false;
                order[e] = e;
            }
            std::partial_sort(order, order + 2 * Q4_TOP_K, order + Q4_N_EXP, [x](int a, int b) {
                return x[a] != x[b] ? x[a] > x[b] : a < b;
            });
            for (int k = 0; k < Q4_TOP_K; ++k) {
                if (routes[size_t(t) * Q4_TOP_K + k] != order[k]) return false;
                ++near_count[order[Q4_TOP_K + k]];
            }
        }
        layer = il;
        rows = window;
        return true;
    }
};

// Decode only. Allow the shared ANE call to overlap an already known
// batch of reads. Keep hot layers on the existing Metal shared path.
struct M4SharedSchedule {
    int threshold = 0;
    uint64_t ane = 0, gpu = 0, ane_misses = 0, gpu_misses = 0;

    bool choose(int misses) {
        if (misses >= threshold) {
            ++ane;
            ane_misses += misses;
            return true;
        }
        ++gpu;
        gpu_misses += misses;
        return false;
    }
};

// The two last layers stay in separate prefetch buffers until catch-up.
// A plan owns just the ranked expert IDs, never a pointer into scratch.
struct M4TailSeed {
    int rows = 0, selected = 0, count = 0;
    int ids[Q4_N_EXP] = {};
};

// Optional read budget for the proposal model only. The target still uses
// the original top eight at every layer, including for rejected proposals.
struct M4DraftRouter {
    int cap = 0, steps = 0, reduced = 0, cold = 0, fetched = 0;
    int startup = 0, failures = 0;
    int drop_pct = 0, peak_ppm = 0;
    uint64_t total_ppm = 0;

    bool enabled() const { return cap || drop_pct; }

    void select(const layer_class_lru &cache, const float *logits, int32_t *ids, float *weights) {
        if (!enabled()) return;
        ++steps;
        int misses = 0;
        double total = 0;
        bool routed[Q4_N_EXP] = {};
        for (int i = 0; i < Q4_TOP_K; ++i) {
            const int e = ids[i];
            if (unsigned(e) >= Q4_N_EXP || routed[e] || !std::isfinite(logits[e]) ||
                (drop_pct && (!std::isfinite(weights[i]) || weights[i] < 0 ||
                              (i && weights[i] > weights[i-1])))) {
                ++failures;
                return;
            }
            if (drop_pct) total += weights[i];
            routed[e] = true;
            misses += cache.slot_of[e] < 0;
        }
        // On an empty cache the first proposal needs eight distinct slots.
        const int floor = std::max(0, Q4_TOP_K - cache.n_filled);
        int budget = std::max(cap, floor);
        double dropped = 0;
        if (drop_pct) {
            // Work backwards from the least important miss. Preserve the
            // winning expert and every cache hit. The true top-eight weights
            // still bound the omitted mass even when none of the eight hit.
            if (cap || drop_pct < 1 || drop_pct > 50 || std::abs(total - 1.) > 1e-5) {
                ++failures;
                return;
            }
            budget = misses;
            for (int i = Q4_TOP_K - 1; i > 0 && budget > floor; --i) {
                if (cache.slot_of[ids[i]] >= 0) continue;
                if ((dropped + weights[i]) * 100. > total * drop_pct) break;
                dropped += weights[i];
                --budget;
            }
        }
        cold += misses;
        fetched += std::min(budget, misses);
        if (cap) startup += std::max(0, std::min(budget, misses) - cap);
        if (misses <= budget) return; // preserve the GPU weights bit for bit

        // router_topk_kernel returns descending scores with lower IDs first
        // on ties. Keep all hits and the highest scoring misses. Replace the
        // remaining misses with the best hits outside the original top eight.
        int candidates[Q4_N_EXP], n = 0;
        for (int e = 0; e < Q4_N_EXP; ++e)
            if (!routed[e] && cache.slot_of[e] >= 0 && std::isfinite(logits[e]))
                candidates[n++] = e;
        const int replace = misses - budget;
        if (n < replace) {
            ++failures;
            fetched += replace;
            return;
        }
        std::partial_sort(candidates, candidates + replace, candidates + n, [&](int a, int b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        int kept = 0, seen = 0;
        for (int i = 0; i < Q4_TOP_K; ++i)
            if (cache.slot_of[ids[i]] >= 0 || ++seen <= budget) ids[kept++] = ids[i];
        std::copy_n(candidates, replace, ids + kept);
        float sum = 0;
        for (int i = 0; i < Q4_TOP_K; ++i) {
            weights[i] = std::exp(logits[ids[i]] - logits[ids[0]]);
            sum += weights[i];
        }
        for (int i = 0; i < Q4_TOP_K; ++i) weights[i] /= sum;
        if (drop_pct) {
            const int ppm = int(std::lround(1e6 * dropped / total));
            peak_ppm = std::max(peak_ppm, ppm);
            total_ppm += ppm;
        }
        ++reduced;
    }
};

// Optional T=1 proposal head. Only drafts use compact indices. The full
// verifier always sees real token IDs and scores the entire vocabulary.
struct M4DraftVocabulary {
    static constexpr uint32_t max_prompt = 2048, max_punctuation = 2048;
    uint32_t prefix = M4_DRAFT_VOCAB, prompt = 0;
    bool spacing_forms = false;
    uint32_t variants = 0;
    std::vector<int32_t> ids;
    id<MTLBuffer> weights = nil;
    int calls = 0, wins = 0, accepted = 0;
    uint32_t pending = 0, cycle_calls = 0;
    std::vector<uint32_t> recent_rows;
    uint32_t recent_pending = 0, replacements = 0, retained = 0;
    bool verb_hint = false;
    uint32_t verb_pending = 0, verb_changed = 0, verb_kept = 0;
    size_t prompt_length = 0, prompt_rows = 0;
    double setup_ms = 0;

    uint32_t rows() const { return prefix + uint32_t(ids.size()); }

    void select(const q4_bpe_tokenizer &tok, const std::vector<int32_t> &history, uint32_t limit,
                bool forms = false) {
        prefix = limit;
        const uint32_t n = uint32_t(std::min<size_t>(M4_FULL_VOCAB, tok.id_to_bytes.size()));
        std::vector<uint8_t> seen(n);
        auto eligible = [&](uint32_t i) {
            return i >= prefix && i < n && !seen[i] && !tok.id_to_bytes[i].empty() &&
                   (i >= tok.token_type.size() || tok.token_type[i] == 1) && !tok.is_eog(i);
        };
        for (auto it = history.rbegin(); it != history.rend() && ids.size() < max_prompt; ++it) {
            if (!eligible(*it)) continue;
            seen[*it] = 1;
            ids.push_back(*it);
        }
        // After a quote or markup a word in the prompt may recur without
        // its leading space, or vice versa. Keep the exact pieces first.
        spacing_forms = forms && prefix == 16384 && !tok.byte_to_u8[' '].empty();
        if (spacing_forms) {
            const auto &space = tok.byte_to_u8[' '];
            std::vector<uint8_t> visited(n);
            for (auto it = history.rbegin(); it != history.rend() && ids.size() < max_prompt && variants < 256; ++it) {
                const uint32_t id = *it;
                if (id >= n || id >= tok.id_to_token.size() || visited[id] || tok.is_eog(id) ||
                    (id < tok.token_type.size() && tok.token_type[id] != 1)) continue;
                visited[id] = 1;
                const auto &bytes = tok.id_to_bytes[id];
                if (bytes.empty()) continue;
                const size_t start = bytes.front() == ' ';
                if (start == bytes.size() || !std::all_of(bytes.begin() + start, bytes.end(), [](unsigned char c) {
                    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 128;
                })) continue;
                const auto &piece = tok.id_to_token[id];
                if (start && piece.compare(0, space.size(), space)) continue;
                auto match = tok.tok_to_id.find(start ? piece.substr(space.size()) : space + piece);
                if (match == tok.tok_to_id.end() || !eligible(match->second)) continue;
                seen[match->second] = 1;
                ids.push_back(match->second);
                ++variants;
            }
        }
        prompt = uint32_t(ids.size());
        // Include short combinations of delimiters, whitespace and markup
        // even if the exact merged piece never occurred in the prompt.
        const uint32_t budget = (spacing_forms ? max_prompt : prompt) + max_punctuation;
        for (uint32_t i = prefix; i < n && ids.size() < budget; ++i) {
            const auto &bytes = tok.id_to_bytes[i];
            if (bytes.size() > 4 || !eligible(i)) continue;
            if (std::all_of(bytes.begin(), bytes.end(), [](unsigned char c) {
                return (c >= ' ' && c <= '/') || (c >= ':' && c <= '@') ||
                       (c >= '[' && c <= '`') || (c >= '{' && c <= '~') ||
                       c == '\n' || c == '\t' || c == '\r';
            })) ids.push_back(i);
        }
    }

    // Optional retrieval hint for the proposal model. Keep the final prompt
    // window fixed through decode, including after a speculative rewind.
    static bool word_piece(const q4_bpe_tokenizer &tok, uint32_t id) {
        if (id >= tok.id_to_bytes.size() || tok.is_eog(id) ||
            (id < tok.token_type.size() && tok.token_type[id] != 1)) return false;
        const auto &bytes = tok.id_to_bytes[id];
        return std::any_of(bytes.begin(), bytes.end(), [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 128;
        });
    }

    void prepare_recent(const q4_bpe_tokenizer &tok, const std::vector<int32_t> &history) {
        recent_rows.clear();
        prompt_length = history.size();
        const size_t first = history.size() > 64 ? history.size() - 64 : 0;
        for (size_t i = first; i < history.size(); ++i) {
            uint32_t row = history[i];
            if (!word_piece(tok, row)) continue;
            if (row >= prefix) {
                auto it = std::find(ids.begin(), ids.begin() + prompt, history[i]);
                if (it == ids.begin() + prompt) continue;
                row = prefix + uint32_t(it - ids.begin());
            }
            if (std::find(recent_rows.begin(), recent_rows.end(), row) == recent_rows.end())
                recent_rows.push_back(row);
        }
        prompt_rows = recent_rows.size();
    }

    // Rebuild from committed tokens only. A rejected suffix cannot add
    // formatting hints to later batches. Skip spaces and ordinary text.
    void refresh_formatting(const q4_bpe_tokenizer &tok, const std::vector<int32_t> &history) {
        recent_rows.resize(prompt_rows);
        if (history.size() <= prompt_length + 1) return;
        const size_t first = std::max(prompt_length, history.size() > 64 ? history.size() - 64 : 0);
        for (size_t i = first + 1; i < history.size(); ++i) {
            uint32_t row = history[i];
            if (row >= tok.id_to_bytes.size() || tok.is_eog(row) ||
                (row < tok.token_type.size() && tok.token_type[row] != 1)) continue;
            const auto &bytes = tok.id_to_bytes[row];
            if (bytes.empty() || bytes.size() > 4 || bytes.find_first_not_of(' ') == std::string::npos ||
                !std::all_of(bytes.begin(), bytes.end(), [](unsigned char c) {
                    return (c >= ' ' && c <= '/') || (c >= ':' && c <= '@') ||
                           (c >= '[' && c <= '\x60') || (c >= '{' && c <= '~');
                })) continue;
            if (std::find(history.begin() + first, history.begin() + i, history[i]) == history.begin() + i)
                continue;
            if (row >= prefix) {
                auto it = std::find(ids.begin(), ids.end(), history[i]);
                if (it == ids.end()) continue;
                row = prefix + uint32_t(it - ids.begin());
            }
            if (std::find(recent_rows.begin() + prompt_rows, recent_rows.end(), row) == recent_rows.end())
                recent_rows.push_back(row);
        }
    }

    // Only challenge a word outside the window. The verifier always scores
    // the unmodified full vocabulary. Preserve its choice on every mismatch.
    uint32_t propose_recent(const q4_bpe_tokenizer &tok, uint32_t winner,
                            const float *logits, float *confidence) {
        if (!word_piece(tok, winner < prefix ? winner : ids[winner - prefix])) return winner;
        uint32_t best = winner;
        float high = logits[winner], second = -1e30f;
        for (uint32_t row : recent_rows) {
            if (row == winner) return winner;
            const float score = logits[row] + 3.0f;
            if (score > high) {
                second = high;
                high = score;
                best = row;
            } else if (score > second) second = score;
        }
        if (best != winner) {
            if (confidence) *confidence = high - second;
            ++replacements;
            if (cycle_calls < M4_MAX_VERIFY_T) recent_pending |= 1u << cycle_calls;
        }
        return best;
    }

    // Optional tie break for short English questions. When the top two
    // draft rows are regular forms of a verb from "did/does ... <verb>?",
    // prefer the corresponding tense. Never edit the logits or the verifier.
    uint32_t propose_verb(const q4_bpe_tokenizer &tok, const std::vector<int32_t> &history,
                          uint32_t winner, const float *logits, float *confidence) {
        constexpr float bonus = .5f;
        if (!verb_hint || !confidence || !(*confidence >= 0 && *confidence < bonus) ||
            !logits || winner >= rows() || rows() < 2 || prompt_length > history.size() ||
            cycle_calls >= M4_MAX_VERIFY_T) return winner;
        auto id = [&](uint32_t row) -> uint32_t { return row < prefix ? row : ids[row-prefix]; };
        if (!word_piece(tok, id(winner))) return winner;
        const auto &word = tok.id_to_bytes[id(winner)];
        if (word.size() < 5 || word.front() != ' ' ||
            (word.back() != 's' && word.back() != 'd')) return winner;
        uint32_t second = winner == 0 ? 1 : 0;
        for (uint32_t i = 0; i < rows(); ++i)
            if (i != winner && logits[i] > logits[second]) second = i;
        const float gap = logits[winner] - logits[second];
        if (!(gap >= 0 && gap < bonus) || !word_piece(tok, id(second))) return winner;
        const auto &other = tok.id_to_bytes[id(second)];
        const size_t start = prompt_length > 64 ? prompt_length - 64 : 0;
        for (size_t j = prompt_length; j > start; --j) {
            const uint32_t q = history[j-1];
            if (q >= tok.id_to_bytes.size() || tok.id_to_bytes[q] != "?") continue;
            if (j < start + 3 || !word_piece(tok, history[j-2])) return winner;
            const auto &base = tok.id_to_bytes[history[j-2]];
            if (base.size() < 4 || base.front() != ' ' ||
                base.find_first_not_of("abcdefghijklmnopqrstuvwxyz", 1) != std::string::npos) return winner;
            const auto past = base + (base.back() == 'e' ? "d" : "ed");
            const auto present = base + "s";
            for (size_t k = j-2; k > start && j-k <= 6; --k) {
                const uint32_t token = history[k-1];
                if (!word_piece(tok, token)) break;
                const auto &aux = tok.id_to_bytes[token];
                const bool did = aux == " did" || aux == "Did" || aux == " Did";
                const bool does = aux == " does" || aux == "Does" || aux == " Does";
                if (!did && !does) continue;
                if (word != (did ? present : past) || other != (did ? past : present)) return winner;
                *confidence = bonus - gap;
                verb_pending |= 1u << cycle_calls;
                ++verb_changed;
                return second;
            }
            return winner;
        }
        return winner;
    }

    // argmax_f32_s1 reports the best logit in each of 256 strided
    // groups. Rescan the winning group, including any appended rows.
    float margin(uint32_t winner, const float *logits, const float *maxima) const {
        const uint32_t group = (winner >> 8) & 255u;
        float runner_up = -1e30f;
        for (uint32_t b = 0; b < 256; ++b)
            if (b != group) runner_up = std::max(runner_up, maxima[b]);
        const uint32_t count = rows();
        for (uint32_t base = group * 256; base < count; base += 65536) {
            const uint32_t end = std::min(base + 256, count);
            for (uint32_t j = base; j < end; ++j)
                if (j != winner) runner_up = std::max(runner_up, logits[j]);
        }
        return logits[winner] - runner_up;
    }

    int32_t resolve(uint32_t row) {
        if (!weights) return int32_t(row);
        ++calls;
        const auto draft_index = cycle_calls++;
        if (row < prefix) return int32_t(row);
        ++wins;
        if (draft_index < M4_MAX_VERIFY_T) pending |= 1u << draft_index;
        return ids[row - prefix];
    }

    void commit(int n_keep) {
        const uint32_t mask = (1u << std::clamp(n_keep - 1, 0, M4_MAX_VERIFY_T)) - 1;
        accepted += __builtin_popcount(pending & mask);
        retained += __builtin_popcount(recent_pending & mask);
        verb_kept += __builtin_popcount(verb_pending & mask);
        pending = recent_pending = verb_pending = cycle_calls = 0;
    }
};

#if Q4H_ROUTE_TRACE
#include "q4_route_trace.inc.mm"
#endif

// Wraps a compute encoder so that every dispatch takes its size from a table the GPU can zero: a whole draft step is skipped without
// a CPU round trip. The sizes the encoded work asks for are recorded in `full`. All other messages go to the real encoder.
static constexpr int Q4_GATE_SLOTS = 64;
@interface Q4GatedEncoder : NSObject { @public id<MTLComputeCommandEncoder> real; id<MTLBuffer> cond; uint32_t *full; size_t base; int n, bad; } @end
@implementation Q4GatedEncoder
- (id)forwardingTargetForSelector:(SEL)sel { return real; }
- (BOOL)respondsToSelector:(SEL)sel { return [real respondsToSelector:sel]; }
- (MTLDispatchType)dispatchType { return real.dispatchType; }
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    if (n >= Q4_GATE_SLOTS) { ++bad; return; }
    full[n * 3] = (uint32_t)g.width; full[n * 3 + 1] = (uint32_t)g.height; full[n * 3 + 2] = (uint32_t)g.depth;
    [real dispatchThreadgroupsWithIndirectBuffer:cond indirectBufferOffset:base + (size_t)n++ * 12 threadsPerThreadgroup:t];
}
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    if (g.width % t.width || g.height % t.height || g.depth % t.depth) { ++bad; return; }
    [self dispatchThreadgroups:MTLSizeMake(g.width / t.width, g.height / t.height, g.depth / t.depth) threadsPerThreadgroup:t];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)b indirectBufferOffset:(NSUInteger)o threadsPerThreadgroup:(MTLSize)t { ++bad; }
@end

// Q4H_PF_LAST_TRIM=3, see v026_layer39_trim.inc.mm
struct M4Trim39 {
    int total = 0, end = -1;             // rows in this prefill and the position after its last row
    int keep = -1, rows = 0;             // current chunk: kept tail rows (-1 = untrimmed) and its length
    int rows_seen = 0, rows_full = 0;
    int kernel_rows = 0;                 // > 0 while the kept rows run: choose kernels as for a chunk this long
    id<MTLBuffer> stash = nil;
    std::vector<float> pending;
};

// Mirrors Q4Sample in q4_dense_kernels.metal.
struct Q4SampleHost { float inv_temp; float top_p; uint32_t top_k, seed_lo, seed_hi, pos, n; };

struct q4_m4_state {
    M4Trim39 trim39;
    M4ContextCopyProposer copy;          // Q4H_CONTEXT_COPY=1, see v026_context_copy.inc.mm
#if Q4H_ROUTE_TRACE
    M4RouteTrace route_trace;
#endif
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
    id<MTLBuffer>              mtp_experts = nil;
    MoeArgsHost                mtp_args = {};
    struct M4DirectMmapLayer {
        id<MTLBuffer> buf = nil;
        uint64_t off_gate = 0, off_up = 0, off_down = 0;
        uint64_t stride_gu = 0, stride_down = 0;
    };
    M4DirectMmapLayer          mmap_experts[Q4_N_LAYER];
    uint64_t                   mtp_direct_calls = 0;
    int                        mtp_seed_slots = 0, mtp_seed_used = 0;
    bool                       mtp_seed_unused[Q4_N_EXP] = {};
    dispatch_group_t           mtp_load = nil;
    size_t                     mtp_loaded = 0;
    std::vector<id<MTLBuffer>> dense_bufs;
    id<MTLResidencySet> decode_residency = nil;
    int hot_slots = 0, hot_layers = 0;
    uint64_t hot_references = 0, slot_references = 0;
    std::vector<void *>        fallback_allocs; // only populated if NoCopy fails

    M4LayerWeights layers[Q4_N_LAYER];
    M4TensorRef    lm_head;

    // Pipelines from kQ4DenseMetalSource (V11: Metal 4 NAX 64x128 + Chunk16 GDN + 64x32 MMA + FC-MMA + T=1 matvec!)
    bool                                    has_nax = false;
    id<MTLLibrary>                          mma_lib = nil;
    std::unordered_map<uint64_t, M4MmaEntry> mma_cache;
    id<MTLComputePipelineState> pso_mv_t1[32]       = {};
    id<MTLComputePipelineState> pso_mm64x32[32]     = {};
    id<MTLComputePipelineState> pso_mm64x64_a9[32]  = {};
    id<MTLComputePipelineState> pso_mm_nax[32]      = {};
    id<MTLComputePipelineState> pso_verify_nax[32]  = {};
    id<MTLComputePipelineState> pso_verify_nax16[32] = {};
    int verify_nax_rows = 0;
    uint32_t verify_nax_calls = 0, verify_nax_heads = 0, verify_nax_tokens = 0;
    uint32_t verify_cols16_calls = 0, verify_cols16_heads = 0;
    id<MTLComputePipelineState> pso_mm_f32          = nil;
    id<MTLComputePipelineState> pso_mhc_down_t1     = nil;
    id<MTLComputePipelineState> pso_mhc_down_t8_vec = nil;
    id<MTLComputePipelineState> pso_mhc_up_t1       = nil;
    id<MTLComputePipelineState> pso_mhc_down_mma[2] = {};
    id<MTLComputePipelineState> pso_mhc_up_mma[2]   = {};
    id<MTLComputePipelineState> pso_mhc_down_sk2    = nil;
    id<MTLComputePipelineState> pso_mhc_up_sk2      = nil;
    id<MTLComputePipelineState> pso_mhc_down_q41_sk2 = nil;
    id<MTLComputePipelineState> pso_mhc_up_q41_sk2  = nil;
    id<MTLComputePipelineState> pso_mhc_down_mm64x32 = nil;
    id<MTLComputePipelineState> pso_mhc_up_mm64x32   = nil;
    id<MTLComputePipelineState> pso_mhc_down_nax    = nil;
    id<MTLComputePipelineState> pso_mhc_up_nax      = nil;
    id<MTLComputePipelineState> pso_mhc_down_q41_t1      = nil;
    id<MTLComputePipelineState> pso_mhc_down_q41_t8_vec  = nil;
    id<MTLComputePipelineState> pso_mhc_up_q41_t1        = nil;
    id<MTLComputePipelineState> pso_mhc_down_q41_mma[2]  = {};
    id<MTLComputePipelineState> pso_mhc_up_q41_mma[2]    = {};
    id<MTLComputePipelineState> pso_mhc_down_q41_mm64x32 = nil;
    id<MTLComputePipelineState> pso_mhc_up_q41_mm64x32   = nil;
    id<MTLComputePipelineState> pso_mhc_down_q41_nax     = nil;
    id<MTLComputePipelineState> pso_mhc_up_q41_nax       = nil;
    id<MTLComputePipelineState> pso_ple_norm_gate   = nil;
    id<MTLComputePipelineState> pso_ple_conv_add    = nil;
    id<MTLComputePipelineState> pso_ple_hist_rb     = nil;
    id<MTLComputePipelineState> pso_shexp_swiglu    = nil;
    id<MTLComputePipelineState> pso_shexp_gate      = nil;
    id<MTLComputePipelineState> pso_comb_moe_sh     = nil;
    id<MTLComputePipelineState> pso_comb_moe_norm   = nil;
    id<MTLComputePipelineState> pso_comb_moe_norm4  = nil;
    id<MTLComputePipelineState> pso_comb_moe8_norm4 = nil;
    id<MTLComputePipelineState> pso_up_f16_to_f32   = nil;
    id<MTLComputePipelineState> pso_comb_moe_sh_ane_f16 = nil;
    id<MTLComputePipelineState> pso_comb_single     = nil;
    id<MTLComputePipelineState> pso_comb_single_norm4 = nil;
    id<MTLComputePipelineState> pso_mtp_step_prep   = nil;
    id<MTLComputePipelineState> pso_fp16_to_f32     = nil;
    id<MTLComputePipelineState> pso_f32_to_ane_f16  = nil;
    id<MTLComputePipelineState> pso_pack_ane_blocks = nil, pso_combine_ane_blocks = nil;
    int pf_surface_batches = 0, pf_surface_blocks = 0;
    id<MTLComputePipelineState> pso_comb_single_ane_f16 = nil;
    id<MTLComputePipelineState> pso_gdn_conv        = nil;
    id<MTLComputePipelineState> pso_gdn_conv_par    = nil;
    id<MTLComputePipelineState> pso_gdn_conv_upd    = nil;
    id<MTLComputePipelineState> pso_gdn_save_qkv    = nil;
    id<MTLComputePipelineState> pso_gdn_conv_rb     = nil;
    id<MTLComputePipelineState> pso_gdn_recur       = nil;
    id<MTLComputePipelineState> pso_gdn_recur_w8    = nil; // 256-TG decode GDN recurrence for Ultra GPUs (Q4H_GDN_REC_W8)
    id<MTLComputePipelineState> pso_gdn_conv_recur  = nil; // Fused conv1d+SiLU+decode recurrence (Q4H_GDN_CONV_FUSE)
    id<MTLComputePipelineState> pso_gdn_conv_upd_bak = nil; // Companion conv state update + rollback backup (overlaps gdn_norm_gate)
    id<MTLComputePipelineState> pso_gdn_chunk16     = nil;
    id<MTLComputePipelineState> pso_gdn_norm_gate   = nil;
    // v0.2.6 benchmark candidates, off by default (v026_ab/README.md)
    id<MTLComputePipelineState> pso_gdn_norm_gate_fast  = nil;   // Q4H_PF_GDN_FAST=1
    id<MTLComputePipelineState> pso_pf_router_exact_f16 = nil;   // Q4H_PF_ROUTER_FAST=2
    id<MTLComputePipelineState> pso_pf_router_exact_f32 = nil;
    id<MTLComputePipelineState> pso_gdn_rec_rb      = nil;
    id<MTLComputePipelineState> pso_qsa_prep_q      = nil;
    id<MTLComputePipelineState> pso_qsa_prep_kv     = nil;
    id<MTLComputePipelineState> pso_qsa_attend      = nil;
    id<MTLComputePipelineState> pso_qsa_attend_pre  = nil;
    NSUInteger qsa_prefill_keys = 32;
    unsigned qsa_norm64 = 0; // bit 0 for prefill, bit 1 for split decode
    uint64_t qsa_norm64_pf_rows = 0;
    uint32_t qsa_norm64_pf_calls = 0;
    id<MTLComputePipelineState> pso_gate_split_part = nil;
    id<MTLComputePipelineState> pso_gate_split_nax = nil;
    static constexpr NSUInteger qsa_split_bytes = 64 * 98 + 16 * 256 * sizeof(uint16_t);
    uint32_t qsa_nax_decode_calls = 0, qsa_nax_decode_rows = 0;
    id<MTLComputePipelineState> pso_gate_split_one = nil;
    id<MTLComputePipelineState> pso_gate_split_reduce = nil;
    // Two-stage output head: a 1-bit copy of the Hadamard-rotated head (64 MB) picks 1,024 rows per position, the Q5_K rows
    // decide. Stored rows are scattered token ids, the 73,728 draft rows first, so one copy serves verifier and drafter.
    bool head1b = false, head1b_want = false, head1b_logits_stale = false;
    // Sampling (temperature > 0); off = the greedy argmax path, nothing extra encoded or allocated.
    bool smp_on = false;
    Q4SampleHost smp = {};
    uint32_t smp_end = 0;   // position after the pass's last input row; every pass sets it, whichever unit runs layer 0
    id<MTLComputePipelineState> pso_smp = nil, pso_smp_cands = nil, pso_h1_exact_all = nil, pso_h1_exact_all_q6k = nil;
    id<MTLBuffer> buf_smp = nil;
    int  head1b_T = 0;
    id<MTLBuffer> h1_bits = nil, h1_rs = nil, h1_ids = nil, h1_sgn = nil, h1_planes = nil, h1_meta = nil, h1_cand = nil,
                  h1_pv = nil, h1_pi = nil, h1_dval = nil, h1_didx = nil;
    id<MTLComputePipelineState> pso_h1_rotate = nil, pso_h1_exact = nil, pso_h1_exact_q6k = nil, pso_h1_best = nil, pso_h1_best_draft = nil, pso_h1_scan[9] = {};
    id<MTLComputePipelineState> pso_argmax_s1       = nil;
    id<MTLComputePipelineState> pso_argmax_s2       = nil;
    id<MTLComputePipelineState> pso_mv_tN_q5k       = nil;
    id<MTLComputePipelineState> pso_mv_q40_soa_t1   = nil;
    id<MTLComputePipelineState> pso_mv_q40_soa_t1_am = nil;
    id<MTLComputePipelineState> pso_mv_f16_t4       = nil;
    id<MTLComputePipelineState> pso_gdn_commit      = nil;

    // Zero-dirty-RAM mmap(PROT_READ) 128B-aligned SoA Q4_0 73K MTP Draft Head (81.0 MiB on disk, 0 MB dirty RAM!)
    int           draft_q40_fd    = -1;
    void         *draft_q40_ptr   = nullptr;
    size_t        draft_q40_size  = 0;
    id<MTLBuffer> buf_draft_q40   = nil;
    uint32_t      draft_q40_vocab = 0;
    M4DraftVocabulary draft_vocab;
    M4DraftRouter draft_router;

    // Hybrid ANE + Metal 4 NAX layer mask (bit il = 1 -> layer il attention/GDN mixer runs on CoreAI ANE!)
    uint64_t ane_layer_mask = 0;

    // Fast in-RAM prompt-end GDN/PLE snapshot for Server Mode prefix rewind (~33 MiB, 0 bytes KV copied).
    struct M4PromptRamSnapshot {
        int pos = 0;
        std::vector<int32_t> token_history;
        std::vector<float>   ple_conv_hist;
        std::vector<float>   saved_trunk_h;
        std::vector<float>   saved_mtp_h;
        std::vector<float>   pending_h;
        std::vector<uint8_t> ple_hist_bytes;
        std::vector<uint8_t> gdn_blob;
        int32_t mrope_delta = 0;
        void clear() {
            pos = 0;
            mrope_delta = 0;
            token_history.clear(); token_history.shrink_to_fit();
            ple_conv_hist.clear(); ple_conv_hist.shrink_to_fit();
            saved_trunk_h.clear(); saved_trunk_h.shrink_to_fit();
            saved_mtp_h.clear();   saved_mtp_h.shrink_to_fit();
            pending_h.clear();     pending_h.shrink_to_fit();
            ple_hist_bytes.clear(); ple_hist_bytes.shrink_to_fit();
            gdn_blob.clear();      gdn_blob.shrink_to_fit();
        }
    };
    M4PromptRamSnapshot prompt_snap;
    int      fused_next_ane_il = -1;
    uint64_t fused_next_ane_ev = 0;
    bool     fused_next_ane_packed = false;
    void    *t6_ane_cur_ptr    = nullptr;
    int      t6_ane_cur_stride = 0;
    bool     cur_save_gdn_rb   = false;
    // Parallel ANE Shared Expert (ShExp) || GPU Routed MoE callbacks + zero-copy IOSurfaces (T <= 6)
    void                   *ane_shexp_ctx     = nullptr;
    q4h_ane_shexp_launch_fn ane_shexp_launch  = nullptr;
    q4h_ane_shexp_wait_fn   ane_shexp_wait    = nullptr;
    void                   *ane_sh_in_ptr     = nullptr;
    int                     ane_sh_in_stride  = 0;
    const void             *ane_sh_out_ptr    = nullptr;
    int                     ane_sh_out_stride = 0;
    bool                    ane_shexp_pending = false;
    M4SharedSchedule        shared_schedule;
    bool                    chain_gpu_trunk = false;

    // Dedicated prefill buffers. Decode and the GDN stream can run on
    // their own queues without replacing the activation buffer bindings.
    static constexpr int PF_SH_COUNT = 8;
    int pf_sh_block = 0;
    void *pf_sh_ctx = nullptr;
    q4h_ane_shexp_launch_fn pf_sh_launch = nullptr;
    q4h_ane_pf_sh_wait_fn pf_sh_wait = nullptr;
    id<MTLBuffer> pf_sh_in[PF_SH_COUNT] = {}, pf_sh_out[PF_SH_COUNT] = {};
    int pf_sh_count = 0, pf_sh_in_stride = 0, pf_sh_out_stride = 0;
    int pf_sh_tiles = 0, pf_sh_blocks = 0, pf_sh_rows = 0;
    bool pf_shared_scratch = false, pf_sh_qsa = false;
    id<MTLCommandBuffer> pf_routed_cb = nil;

    // Single-pass iOS N-tile within-layer + cross-layer wavefront handoff CBs (2-buffered by target layer parity, 0 MB RAM!)
    static constexpr int M4_IOS_MAX_TILES = 16;
    id<MTLCommandBuffer> ios_next_tile_cb[2][M4_IOS_MAX_TILES] = {};

    // 2-Tile Cross-Layer Wavefront state (ping-pong tile slots + per-layer GPU GDN ping)
    bool          wf_active       = false;
    int           wf_tile_cap     = 0;
    int           wf_gdn_ping[M4_N_GDN] = {};
    id<MTLBuffer> wf_res_hc[2]    = {};
    id<MTLBuffer> wf_ple_emb[2]   = {};
    id<MTLBuffer> wf_ple_val[2]   = {};
    id<MTLBuffer> wf_ple_key[2]   = {};
    id<MTLBuffer> wf_inject[2]    = {};
    id<MTLBuffer> wf_saved_res_hc  = nil;
    id<MTLBuffer> wf_saved_ple_emb = nil;
    id<MTLBuffer> wf_saved_ple_val = nil;
    id<MTLBuffer> wf_saved_ple_key = nil;
    id<MTLBuffer> wf_saved_inject  = nil;

    // GDN persistent & rollback states (30 layers)
    id<MTLBuffer> gdn_conv_state[M4_N_GDN] = {};
    id<MTLBuffer> gdn_conv_bak[M4_N_GDN]   = {};
    id<MTLBuffer> gdn_qkv_saved[M4_N_GDN]  = {};
    id<MTLBuffer> gdn_rec_state[2][M4_N_GDN] = {};
    id<MTLBuffer> gdn_step_kvbg[M4_N_GDN]  = {};

    // QSA KV caches (10 trunk + 1 MTP blk.40) + optional per-(pos, kvh) f32 scales for K8 / KV8
    q4h_kv_fmt_t  kv_fmt = Q4H_KV_FP16;
    id<MTLBuffer> qsa_k[M4_N_QSA]  = {};
    id<MTLBuffer> qsa_v[M4_N_QSA]  = {};
    id<MTLBuffer> qsa_ks[M4_N_QSA] = {};
    id<MTLBuffer> qsa_vs[M4_N_QSA] = {};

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
    // Unwaited async decode CBs (rollback & KV catchup can overlap on GPU, so track both independently!):
    // finish both before any CPU access to buf_res_hc, buf_conv_out, GDN, PLE, or KV state.
    id<MTLCommandBuffer> unwaited_rb_cb = nil;
    id<MTLCommandBuffer> unwaited_cu_cb = nil;
    id<MTLBuffer> buf_ple_snap  = nil; // [9 + M4_MAX_VERIFY_T, 8192] f32
    static constexpr int M4_MISS_BANK_EXPS = 32;
    id<MTLBuffer>    buf_miss_bank[2]     = { nil, nil }; // double-buffered 32-expert heavy-first read-ahead banks (~84 MiB total, purged after prefill!)
    dispatch_group_t miss_bank_grp[2]     = { nil, nil };
    size_t           miss_bank_slot_bytes = 0;

    // V10: Dynamic prefill scratch capacity + async full-layer sequential SSD prefetch (freed immediately after prefill!)
    int            scratch_cap_T    = M4_MAX_T;
    M4PrefetchSlot pf_slots[2];
    int            pf_n_bufs        = 0;
    size_t         pf_max_layer_sz  = 0;
    bool           pf_borrowed_slru = false;
    size_t         pf_borrow_start  = 0;
    size_t         pf_borrow_len    = 0;
    int            pf_remaining     = 0;
    bool           pf_active        = false;
    int            pf_seed_limit    = 0;
    M4RouterSeed   pf_router_seed;
    M4TailSeed     pf_tail_seed[2];
    M4TailPlanes   tail_planes[2];
    int            tail_layers = 0;
    bool has_tail(int il) const {
        return il >= 38 && il <= 39 && tail_planes[il - 38].buf != nil;
    }
    int            pf_seed_window   = 40;
    size_t         pf_seed_reserve  = 2048ULL << 20;
    size_t         pf_seeded_bytes  = 0;
    // Q4H_LOCK_SLAB bit mask. 1 wires seeded expert slots as they are
    // written so the compressor cannot take them before decode. 2 wires the
    // whole cache once prefill scratch is released. 4 wires the file-backed
    // dense weights whenever they are warmed. 8 wires the used attention
    // key and value rows at the end of prefill. 16 wires cache slots as
    // they fill during decode, up to Q4H_LOCK_CAP_MIB spread evenly.
    double         site_ms[24] = {}; // prefill GPU interval per accounting site
    int            lock_slab = 0;
    bool           lock_paused = false;
    std::atomic<bool> lock_active{false};
    int            lock_slots[40] = {};       // slots already pinned per layer (bit 16)
    size_t         lock_cap = 1600ULL << 20;  // most cache bytes pinning may wire (safe on 12 GB iOS)
    size_t         lock_min_avail = 1400ULL << 20; // stop pinning before iOS hits wired limit / starves mmap LM head
    uint64_t       lock_bytes = 0, lock_fail = 0;
    int            lock_last_errno = 0;
    double         lock_ms = 0;
    static bool system_wired_exceeds(double max_frac, size_t *out_wired = nullptr, size_t *out_total = nullptr) {
#if TARGET_OS_IOS
        const uint64_t total = [NSProcessInfo processInfo].physicalMemory;
        if (out_total) *out_total = (size_t)total;
        if (total == 0) return false;
        vm_statistics64_data_t vm = {};
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) != KERN_SUCCESS) {
            return false;
        }
        const size_t wired = (size_t)vm.wire_count * (size_t)vm_page_size;
        if (out_wired) *out_wired = wired;
        return (double)wired > (double)total * max_frac;
#else
        (void)max_frac; (void)out_wired; (void)out_total;
        return false;
#endif
    }
    bool lock_range(void *ptr, size_t len) {
        // A prefill that borrows cache memory as scratch is already short
        // of memory and later hands that range back to the kernel. Pin
        // nothing until the next long prefill that does not borrow.
        if (pf_borrowed_slru) lock_paused = true;
        if (!lock_slab || !ptr || !len || lock_fail >= 2 || lock_paused) return false;
#if TARGET_OS_IOS
        const size_t avail = os_proc_available_memory();
        if ((avail > 0 && avail < lock_min_avail) || system_wired_exceeds(0.56)) {
            lock_paused = true;
            return false;
        }
#endif
        const uintptr_t a = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(vm_page_size - 1);
        const uintptr_t b = (reinterpret_cast<uintptr_t>(ptr) + len + vm_page_size - 1) & ~uintptr_t(vm_page_size - 1);
        const size_t span = size_t(b - a);
        if (lock_cap > 0 && lock_bytes + span > lock_cap) {
            return false;
        }
        const double t0 = CFAbsoluteTimeGetCurrent();
        if (::mlock(reinterpret_cast<void *>(a), span)) {
            lock_last_errno = errno;
            ++lock_fail;
            lock_ms += (CFAbsoluteTimeGetCurrent() - t0) * 1000;
            return false;
        }
        lock_active.store(true, std::memory_order_release);
        lock_bytes += span;
        lock_ms += (CFAbsoluteTimeGetCurrent() - t0) * 1000;
        return true;
    }
    int            pf_seeded_slots[40] = {};
    double         slru_soft_cap_until = 0.0;
    int            slru_kv_cap_slots[40] = {};
    int            slru_kv_share_bucket = 0;
    std::unique_ptr<M4PassageSeed> pf_passage;
    bool           pf_duo_two_pass = false;
    bool           pf_ple_trimmed = false;
    bool           pf_warm_decode = false;
    id<MTLBuffer>  pf_saved_h = nil;
    bool           duo_defaults = false;
    bool           duo_long = false;
    bool           duo_tail = false;
    bool           compact_drafts = false;
    bool           retrieval_drafts = false;
    M4DraftIndex   draft_index;
    bool           profile_vm = false;
    bool           first_head_probe = false;
    int            draft_steps = 0, draft_waits = 0;
    double         draft_router_wait_ms = 0, draft_output_wait_ms = 0;
    bool           decode_layer_views = false;
    id<MTLComputePipelineState> pso_mhc_down_wide = nil;
    id<MTLComputePipelineState> pso_mhc_up_wide = nil;
    id<MTLBuffer>  decode_slabs[40] = {};
    int decode_window_slots = 0;
    bool prepare_decode_windows = false, rank_seed_evictions = false;
    int prepared_windows = 0;
    dispatch_group_t decode_reads = nil;
    M4ExpertIO expert_io;
    M4NextRoute next_route;
    std::unique_ptr<M4NextReads> next_reads;
    M4DecodeStaging staging;
    M4EvictedPages evicted;
    uint64_t decode_read_batches = 0;
    double decode_read_elapsed_ms = 0, decode_read_wait_ms = 0;
    std::vector<id<MTLBuffer>> decode_windows[40];
    uint64_t window_attempts = 0, window_slices = 0, window_buffers = 0, window_bytes = 0;
    int            pf_packed_tiles  = 0;
    double         pf_trunk_type_ms[2] = {0, 0};   // prefill trunk GPU time: [0] GDN layers, [1] QSA layers
    size_t         pf_handoff_bytes = 0;
    // Optional Accelerate projection overlaps the first GPU key projection
    // and ANE GDN. The input aliases the later MoE output.
    std::vector<float> ple_value_f32;
    dispatch_group_t ple_group = nil;
    // Verify pass in several command buffers: layer 0 starts while the n-gram rows are read into buf_ple_async.
    id<MTLComputePipelineState> pso_mtp_gate = nil;     // GPU-side stop of the draft loop (Q4H_MTP_GATE)
    id<MTLBuffer> buf_gate_full = nil, buf_gate_cond = nil;
    // GPU-chained Verify -> Accept/Reject -> Rollback || Catchup -> Draft (eliminates Handoff #1 CPU sync!)
    id<MTLComputePipelineState> pso_verify_accept_chain = nil, pso_mtp_catchup_eh = nil;
    id<MTLBuffer> buf_chain_out = nil, buf_chain_ple = nil, buf_chain_gdn = nil, buf_chain_qa = nil, buf_chain_pend_h = nil;
    id<MTLBuffer> buf_rb_full = nil, buf_rb_cond = nil, buf_cu_full = nil, buf_cu_cond = nil;
    int32_t chain_eog_ids[8] = {};
    uint32_t chain_n_eog = 0;
    bool gpu_chain_enabled = false;
    id<MTLBuffer> buf_eh_q8 = nil;                      // Q8_0 copy of the draft's FP16 input projection, 16.8 -> 8.9 MB per step (Q4H_EH_Q8)
    bool split_commit = false, ple_split = false;
    id<MTLComputePipelineState> pso_hc_down_vrow[9] = {};   // [rows 2..8]: exact-row hyper-connection down product (Q4H_HC_VROW / Q4H_HC_VROW_T8)
    id<MTLComputePipelineState> pso_vrow[32][5] = {};   // [weight type][rows]: exact-row verifier products (Q4H_VROW)
    id<MTLBuffer> buf_ple_async = nil;
    std::vector<id<MTLCommandBuffer>> split_cbs;
    bool ple_pending = false;
    bool ple_prefill = false;
    id<MTLBuffer> kv_tail = nil;
    std::vector<float> kv_tail_weights, kv_tail_input;
    int kv_tail_calls = 0, kv_tail_rows = 0;
    double kv_tail_ms = 0, kv_prepare_ms = 0, kv_prefix_wait_ms = 0;
    double kv_projection_gpu_ms = 0, kv_projection_gap_ms = 0;
    int kv_projection_samples = 0;
    int ple_calls = 0;
    double ple_gemm_ms = 0, ple_join_ms = 0;

    id<MTLCommandBuffer>         pending_shexp_cb  = nil;
    id<MTLCommandBuffer>         pending_moe_cb    = nil;
    id<MTLCommandBuffer>         resident_graph_cb = nil;
    id<MTLComputeCommandEncoder> resident_graph_enc = nil;
    int                          resident_graph_T   = 0;
    bool                         resident_graph_moe8 = false;
    bool                         is_wide_a9_resident = false;
    bool                         is_resident_mac     = false;
    bool                         is_wide_gpu         = false;
    bool                         is_ultra            = false; // M1/M2/M3/M5 Ultra (60-80 core dual-die GPU)
    bool                         is_nax_max          = false; // Resident NAX Max & Ultra (M5 Max 40c / M5 Ultra 64c/80c; excludes non-NAX & iOS)
    bool                         is_nax_m6           = false; // Resident narrow NAX M6 (12c) only
    // Resident NAX Macs that run the M5 Max prefill paths: Max / Ultra, and the M6 (12 cores, measured 21 Dec 2026:
    // 4K prefill 1,228 -> 1,505 tok/s). The FP16 weight cache stays off on the M6: no gain there, 2.8 GB more footprint.
    bool                         nax_resident_opt    = false;
    bool                         resident_decode_opt = false; // NAX + non-NAX resident Macs (M1/M2/M3/M4/M5/M6): hardware-agnostic v0.2.4 decode wins
    bool                         ios_decode_opt      = false; // iOS A17/A18 (8 GB, 1920 MiB SLRU) & 12 GB+ iOS NAX (A19/A20): verified zero-RAM v0.2.5 decode kernels + compensated HEAD1B
    bool                         ios_a19_nax_opt     = false; // iOS A19 Pro (12 GB NAX, 0L ANE GDN): verified M5/M6 NAX prefill (GDN pipe12 + Sparse QSA + I8=7) & M6 verify layout
    bool                         gpu_chain_default   = false; // Default GPU chaining ON only on tested resident Macs (M1/M3/M4/M5/M6); M2 opt-in via Q4H_GPU_CHAIN=1
    int                          i8_prefill          = 0;     // M6: INT8 prefill products (Q4H_I8_PREFILL bits: 1 experts, 2 dense, 4 mHC mix, 8 FP16 router)
    id<MTLComputePipelineState>  pso_i8_quant = nil, pso_i8_quant_f16 = nil, pso_i8_dense = nil, pso_i8_deq[32] = {}, pso_i8_pack = nil, pso_i8_gu[32] = {}, pso_i8_down[32] = {}, pso_i8_hc_comb[3] = {}, pso_i8_hc_down = nil, pso_i8_hc_up = nil, pso_pf_router = nil;
    // v0.2.6 exact4 bit-exact prefill optimizations (default ON on s->is_nax_m6 only; opt-in elsewhere)
    int                          pf_shexp_gate_fast       = 0; // Q4H_PF_SHEXP_GATE_FAST=0|1|2
    int                          pf_mhc_fast              = 0; // Q4H_PF_MHC_FAST=0|1 (lossless only)
    int                          pf_mhc1_mask             = 6; // Q4H_MHC1_MASK (bit 2=down_fused_q, bit 4=up_mix_fast)
    id<MTLComputePipelineState>  pso_shexp_gate_tiled     = nil;
    id<MTLComputePipelineState>  pso_i8_quant_sh_gate     = nil;
    id<MTLComputePipelineState>  pso_sh_swiglu_i8_quant   = nil;
    id<MTLComputePipelineState>  pso_i8_dense_db_rowscale = nil;
    id<MTLComputePipelineState>  pso_i8_hc_down_fused     = nil;
    id<MTLComputePipelineState>  pso_i8_hc_up_fast        = nil;
    // v0.2.6 decode optimizations (default ON on resident NAX Max & Ultra: M5 Max 40c / M5 Ultra 64c/80c)
    int                          dec_h1_fast              = 0; // Q4H_DEC_H1_FAST
    int                          dec_h1_scan256           = 0; // Q4H_DEC_H1_SCAN256
    int                          dec_rtg_fast             = 0; // Q4H_DEC_RTG_FAST
    int                          dec_sched_fast           = 0; // Q4H_DEC_SCHED_FAST
    int                          dec_eh_fast              = 0; // Q4H_DEC_EH_FAST
    int                          dec_hc_head_fast         = 0; // Q4H_DEC_HC_HEAD_FAST
    int                          dec_shexp_fold           = 0; // Q4H_DEC_SHEXP_FOLD (1=all T<=8, 2=MMA T=5..8 only)
    int                          dec_mtp_moe_fast         = 0; // Q4H_DEC_MTP_MOE_FAST
    int                          dec_moe_reg              = 0; // Q4H_DEC_MOE_REG (0=untouched v0.2.5 MoE, 1=_lowreg)
    int                          dec_wide_spread          = 0; // Q4H_WIDE_SPREAD (binary 0/1 only)
    int                          exp_qsa_qk_lanes         = 0; // Q4H_QSA_QK_LANES (default 0 on ALL chips; opt-in =2)
    id<MTLComputePipelineState>  pso_mhc_down_t1_sg4            = nil;
    id<MTLComputePipelineState>  pso_mhc_up_mma_f16             = nil;
    id<MTLComputePipelineState>  pso_eh_proj_q8_t4              = nil;
    id<MTLComputePipelineState>  pso_hc_down_f16_vec            = nil;
    id<MTLComputePipelineState>  pso_hc_up_f16_to_f32_vec       = nil;
    id<MTLComputePipelineState>  pso_h1_rotate_fast             = nil;
    id<MTLComputePipelineState>  pso_h1_scan_1_tg256            = nil;
    id<MTLComputePipelineState>  pso_h1_exact_t1_256            = nil;
    id<MTLComputePipelineState>  pso_h1_exact_t1_256_q6k        = nil;
    id<MTLComputePipelineState>  pso_h1_best_fast               = nil;
    id<MTLComputePipelineState>  pso_mtp_step_prep_h1_256       = nil;
    id<MTLComputePipelineState>  pso_qsa_prep_qkv_lanes         = nil;
    std::unordered_map<uint64_t, M4MmaEntry> exp_mp_mma_cache;
    id<MTLComputePipelineState>  pso_exp_shexp_gu_vrow[32][5]   = {};
    id<MTLComputePipelineState>  pso_exp_wide_shexp_gate        = nil;
    id<MTLComputePipelineState>  pso_exp_wide_gdn_norm_gate     = nil;
    id<MTLComputePipelineState>  pso_exp_wide_qsa_split_reduce  = nil;
    id<MTLComputePipelineState>  pso_exp_wide_shexp_swiglu      = nil;
    id<MTLComputePipelineState>  pso_exp_wide_comb_single_norm4 = nil;
    id<MTLComputePipelineState>  pso_exp_wide_comb_moe8_norm4   = nil;
    id<MTLBuffer>                buf_i8_x = nil, buf_i8_w = nil, buf_i8_moe = nil, buf_i8_hc = nil;
    bool                         x_f16_ok = false, x_i8_ok = false;   // which converted forms of the current dense input exist (reuse_x_f16)
    bool                         m6_dense_layout     = false;
    // M3 Ultra only (Apple9, no NAX): split routed-MoE prefill gate/up, Q4H_M3U_OPT=0 disables.
    bool                         is_m3_ultra         = false;
    bool                         is_m1_mac           = false;
    bool                         is_a18_mac          = false;
    bool                         a18_amx             = false;
    id<MTLBuffer>                buf_m3u_gu_tmp      = nil; // reclaimable FP16 gate/up scratch for banked streaming prefill
    dispatch_queue_t             amx_q               = nil;
    dispatch_group_t             amx_grp             = nil;
    bool                         amx_shexp_pending   = false;
    std::vector<float>           amx_w_f32;   // 4 MiB reusable weight dequant scratch (freed in prefill_end)
    std::vector<float>           amx_sh_g;    // [T, 512] float (freed in prefill_end)
    std::vector<float>           amx_sh_u;    // [T, 512] float (freed in prefill_end)
    double                       amx_shexp_ms        = 0.0;
    double                       amx_qsa_kv_ms       = 0.0;
    int                          amx_shexp_calls     = 0;
    int                          amx_qsa_kv_calls    = 0;
    bool                         m3u_opt             = false; // is_m3_ultra && Q4H_M3U_OPT != 0
    bool                         m3u_moe_prefill     = false;
    bool                         m3u_mps_dense       = false;
    // M5 Max port: dequantized FP16 copies of the dense weights the MPS prefill path uses, built on first use.
    std::unordered_map<uint64_t, id<MTLBuffer>> nax_w_f16_cache;
    size_t                       nax_w_f16_bytes     = 0, nax_w_f16_cap = 0;
    bool                         nax_keep_scratch    = false; // M5 Max port: keep the prefill scratch arena between prompts
    int                          nax_mps_min_T       = 0;     // M5 Max port: dense projections of T >= this through MPS FP16 GEMM (0 = off)
    bool                         m3u_qsa_sparse      = false;
    int                          nax_qsa_idx_min_prompt = 2048;  // NAX: build the block index only for prompts this long (sparse needs > 512 visible blocks)
    bool                         nax_qsa_idx_skip    = false;
    int                          nax_hc_f16          = 0;     // M5 Max port: FP16 normalized streams in the prefill mHC mix (T >= 256)
    id<MTLComputePipelineState>  pso_nax_qsa_sparse_pf = nil;  // tensor sparse prefill attend (Q4H_NAX_QSA_TENSOR=0: M3U kernel)
    int                          nax_hc_mps          = 0;     // mix down / up projections through MPS FP16 GEMM (needs nax_hc_f16)
    id<MTLBuffer>                buf_nax_hc_xn       = nil;   // [T, 8192] fp16 normalized streams for the MPS mix
    id<MTLComputePipelineState>  pso_nax_hcm_deq = nil, pso_nax_hcm_act = nil, pso_nax_hcm_mix = nil,
                                 pso_nax_hcm_deq_up = nil, pso_nax_hcm_mix_h = nil;
    id<MTLComputePipelineState>  pso_nax_hcx_comb_moe = nil, pso_nax_hcx_comb_single = nil, pso_nax_hcx_norm = nil,
                                 pso_nax_hcx_down = nil, pso_nax_hcx_up = nil;
    int                          nax_gdn             = 0;     // M5 Max port: M3U GDN recurrence kernel on NAX (0 = chunk16)
    uint32_t                     nax_qsa_sparse_min_blk = 0; // NAX: dense tensor attention below this many key blocks (Q4H_NAX_QSA_SPARSE_MIN, tokens)
    int                          nax_qsa_sparse_mode = 3; // bit0 prefill sparse attend, bit1 decode sparse attend
    bool                         nax_qsa_sparse      = false; // M5 Max port: sparse QSA on NAX (Q4H_NAX_QSA_SPARSE=1)
    struct M4M3uQsaIdx {
        M4TensorRef   q_proj, k_proj, q_norm, k_norm;
        id<MTLBuffer> raw    = nil; // [max_ctx, 128] float
        id<MTLBuffer> pooled = nil; // [max_ctx / 4, 128] half
        uint32_t      filled = 0;
        size_t        raw_freed_bytes = 0; // MADV_FREE_REUSABLE prefix of raw (dead rows)
    };
    M4M3uQsaIdx                  m3u_qsa_idx[10];
    id<MTLComputePipelineState>  pso_m3u_idx_pool       = nil;
    id<MTLComputePipelineState>  pso_m3u_idx_qbatch     = nil;
    id<MTLComputePipelineState>  pso_m3u_idx_scores_pf  = nil;
    id<MTLComputePipelineState>  pso_m3u_idx_sel_pf     = nil;
    id<MTLComputePipelineState>  pso_m3u_idx_scores_dec = nil;
    id<MTLComputePipelineState>  pso_m3u_idx_sel_dec    = nil;
    id<MTLComputePipelineState>  pso_m3u_qsa_sparse_pf  = nil;
    id<MTLComputePipelineState>  pso_m3u_qsa_sparse_dec = nil;
    id<MTLComputePipelineState>  pso_m3u_mtp_eh_f16     = nil;
    id<MTLBuffer>                buf_m3u_mtp_toks       = nil;
    id<MTLBuffer>                buf_m3u_mtp_pend       = nil;
    id<MTLBuffer>                buf_m3u_iq_f32         = nil;
    id<MTLBuffer>                buf_m3u_iq_f16         = nil;
    id<MTLBuffer>                buf_m3u_idx_scores     = nil;
    id<MTLBuffer>                buf_m3u_idx_blocks     = nil;
    id<MTLBuffer>                buf_m3u_dec_scores     = nil;
    id<MTLBuffer>                buf_m3u_dec_blocks     = nil;
    id<MTLResidencySet>          m3u_residency_set      = nil;
    id<MTLComputePipelineState>  pso_m3u_qsa_pre     = nil;   // FP16 KV prefill attention, 4 tokens/TG
    id<MTLComputePipelineState>  pso_m3u_gdn_prep    = nil;   // M3U in-place GDN Q/K L2-norm + beta/log_g
    id<MTLComputePipelineState>  pso_m3u_gdn_c8      = nil;   // M3U register-resident C=8 GDN recurrence
    id<MTLComputePipelineState>  pso_m3u_gdn_pipe12  = nil;   // M3U software-pipelined 12-tok FP32-state GDN recurrence
    id<MTLComputePipelineState>  pso_m3u_gdn_pipe12_w16 = nil; // 512-TG pipelined-12 GDN recurrence for 60-80c Ultra GPUs (Q4H_GDN_PIPE12_W16)
    id<MTLComputePipelineState>  pso_m3u_mhc_comb_moe    = nil;
    id<MTLComputePipelineState>  pso_m3u_mhc_comb_single = nil;
    id<MTLComputePipelineState>  pso_m3u_mhc_norm        = nil;
    id<MTLComputePipelineState>  pso_m3u_mhc_deq         = nil;
    id<MTLComputePipelineState>  pso_m3u_mhc_act         = nil;
    id<MTLComputePipelineState>  pso_m3u_mhc_up          = nil;
    id<MTLComputePipelineState>  pso_m3u_shexp_swiglu    = nil;
    id<MTLComputePipelineState>  pso_m3u_x_to_half   = nil;
    id<MTLComputePipelineState>  pso_m3u_swiglu      = nil;
    id<MTLComputePipelineState>  pso_m3u_swiglu_f16  = nil;
    id<MTLComputePipelineState>  pso_m3u_grp_pf      = nil;
    id<MTLComputePipelineState>  pso_m3u_grp4_f16    = nil;
    id<MTLComputePipelineState>  pso_m3u_gu_split[32]     = {};
    id<MTLComputePipelineState>  pso_m3u_gu_split_f16[32] = {};
    id<MTLComputePipelineState>  pso_m3u_gu_fused_f16[32] = {};
    id<MTLComputePipelineState>  pso_m3u_down_f16[32]     = {};
    id<MTLComputePipelineState>  pso_m3u_dense_x2h   = nil;
    id<MTLComputePipelineState>  pso_m3u_deq_f16[32] = {};
    // Apple7 (M1 family) optimized T=2..8 decode dense MMA & MoE pipelines
    bool                         m1_mma              = false;
    bool                         m1_moe              = false;
    id<MTLComputePipelineState>  pso_m1_q5k_nt2_sg2  = nil;
    id<MTLComputePipelineState>  pso_m1_q5k_nt2_sg4  = nil;
    id<MTLComputePipelineState>  pso_m1_q5k_nt2_sg8  = nil;
    id<MTLComputePipelineState>  pso_m1_q4k_nt2_sg8  = nil;
    id<MTLComputePipelineState>  pso_m1_iq4xs_nt2_sg8 = nil;
    id<MTLComputePipelineState>  pso_m1_iq4xs_ks_nt2_sg8 = nil;
    id<MTLComputePipelineState>  pso_m1_bf16_nt1_sg8  = nil;
    id<MTLComputePipelineState>  pso_m1_bf16_nt1_sg16 = nil;
    id<MTLComputePipelineState>  pso_m1_rtg2_f16     = nil;
    id<MTLComputePipelineState>  pso_m1_moe_gu[32]   = {};
    id<MTLComputePipelineState>  pso_m1_moe_dn[32]   = {};
    id<MTLBuffer>                buf_m3u_xh          = nil; // [T, 2048] half, grown on demand
    id<MTLBuffer>                buf_m3u_w_f16       = nil; // [N, K] half scratch (<= 48 MiB), M3U only
    id<MTLBuffer>                buf_m3u_x_f16       = nil; // [T, K] half scratch, M3U only
    NSMutableDictionary         *m3u_mps_cache       = nil; // cached MPSMatrixMultiplication by (T,N,K,alpha)
    id<MTLBuffer>                buf_moe_ind_gu     = nil;
    id<MTLBuffer>                buf_moe_ind_dn     = nil;
    id<MTLBuffer>                buf_tok_embd_bf16  = nil;
    size_t                       tok_embd_buf_off   = 0;
    id<MTLBuffer>                buf_mtp_batch_toks    = nil;
    id<MTLBuffer>                buf_mtp_batch_margins = nil;
    int chat_prefetch_mode = 0; // 0=off, 1=D1 Adaptive (91% pure-EMA), 2=D1 Always (82% + vacant), 3=D2 Wide (Experimental)

    q4h_m4_stats_t stats = {};
};

// v026_layer39_trim.inc.mm
static void m4_trim39_begin(q4_m4_state *s, int n_tokens);
static void m4_trim39_end(q4_m4_state *s);
static inline int m4_kernel_rows(const q4_m4_state *s, int T) { return s && s->trim39.kernel_rows > T ? s->trim39.kernel_rows : T; }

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

    if (qt == Q4_TYPE_F16 && T == 4 && (K % 256u) == 0u && alpha == 1.0f && s->pso_mv_f16_t4) {
        DenseMMArgsHost a = { w_off, K, N_use, 4u, alpha, 4u, rbytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setComputePipelineState:s->pso_mv_f16_t4];
        [enc dispatchThreadgroups:MTLSizeMake((N_use + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }

    // A 16-row tile fits a complete two-block verification. Keep the
    // prefill kernel and the fast single-MMA path for 1..8 rows unchanged.
    const bool verify = T == s->verify_nax_rows && T > 8 && T <= M4_MAX_VERIFY_T &&
                        s->pso_verify_nax[qt] && K % 32 == 0;
    if (alpha == 1.0f && (verify || (T >= 24 && s->pso_mm_nax[qt]))) {
        // The narrower tile reads 128 weights per row. Keep 32-aligned
        // reductions and all prefill work on the original 64-column tile.
        const bool narrow = verify && K % 128 == 0 && s->pso_verify_nax16[qt];
        const uint32_t cols = narrow ? 16 : 64;
        DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, 1.0f, 4u, rbytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setThreadgroupMemoryLength:4096 atIndex:0];
        if (verify) {
            ++s->verify_nax_calls;
            s->verify_cols16_calls += narrow;
            if (N_use == M4_FULL_VOCAB) {
                ++s->verify_nax_heads;
                s->verify_cols16_heads += narrow;
                s->verify_nax_tokens += T;
            }
        }
        [enc setComputePipelineState:narrow ? s->pso_verify_nax16[qt] :
                                     verify ? s->pso_verify_nax[qt] : s->pso_mm_nax[qt]];
        [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)T + 127) / 128, (N_use + cols - 1) / cols, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }

    static int s_mm64x64 = -1;
    if (s_mm64x64 < 0) {
        const char *e64 = getenv("Q4H_MM64X64");
        s_mm64x64 = e64 ? atoi(e64) : 1;
    }
    if (!s->has_nax && s_mm64x64 > 0 && T >= 64 && s->pso_mm64x64_a9[qt]) {
        DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, 8u, rbytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setThreadgroupMemoryLength:16384 atIndex:0];
        [enc setComputePipelineState:s->pso_mm64x64_a9[qt]];
        [enc dispatchThreadgroups:MTLSizeMake((N_use + 63) / 64, ((uint32_t)T + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        return;
    }

    static int s_m3u_short_mma = -1;
    if (s_m3u_short_mma < 0) {
        const char *esm = getenv("Q4H_M3U_SHORT_MMA");
        s_m3u_short_mma = esm ? atoi(esm) : (s->m3u_opt ? 64 : 0);
    }
    const int min_mm64x32_T = (s->m3u_opt && s_m3u_short_mma > 24) ? (s_m3u_short_mma + 1) : 24;
    if (T >= min_mm64x32_T && s->pso_mm64x32[qt]) {
        DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, 4u, rbytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setThreadgroupMemoryLength:8192 atIndex:0];
        [enc setComputePipelineState:s->pso_mm64x32[qt]];
        [enc dispatchThreadgroups:MTLSizeMake(((uint32_t)T + 31) / 32, (N_use + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }

    // T == 2..8 on Apple7 (M1 family): superblock-loop low-register MMA (1.5-5.6x faster on Q5_K/Q4_K/IQ4_XS/BF16!)
    if (s->m1_mma && T >= 2 && T <= 8) {
        if (qt == Q4_TYPE_BF16 && (K & 31u) == 0 && s->pso_m1_bf16_nt1_sg8) {
            const bool use16 = (N_use <= 128u && K >= 512u && s->pso_m1_bf16_nt1_sg16 != nil);
            uint32_t nsg = use16 ? 16u : 8u;
            DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, nsg, rbytes };
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setThreadgroupMemoryLength:(size_t)nsg * 64u * sizeof(float) atIndex:0];
            [enc setComputePipelineState:(use16 ? s->pso_m1_bf16_nt1_sg16 : s->pso_m1_bf16_nt1_sg8)];
            [enc dispatchThreadgroups:MTLSizeMake((N_use + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
            return;
        }
        if ((K & 255u) == 0) {
            if (qt == Q4_TYPE_IQ4_XS) {
                if (N_use >= 4096u && s->pso_m1_iq4xs_nt2_sg8) {
                    DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, 8u, rbytes };
                    [enc setBytes:&a length:sizeof(a) atIndex:3];
                    [enc setComputePipelineState:s->pso_m1_iq4xs_nt2_sg8];
                    [enc dispatchThreadgroups:MTLSizeMake((N_use + 127u) / 128u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    return;
                }
                if (N_use < 4096u && s->pso_m1_iq4xs_ks_nt2_sg8) {
                    DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, 8u, rbytes };
                    [enc setBytes:&a length:sizeof(a) atIndex:3];
                    [enc setThreadgroupMemoryLength:(size_t)8u * 2u * 64u * sizeof(float) atIndex:0];
                    [enc setComputePipelineState:s->pso_m1_iq4xs_ks_nt2_sg8];
                    [enc dispatchThreadgroups:MTLSizeMake((N_use + 15u) / 16u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    return;
                }
            }
            if (qt == Q4_TYPE_Q5_K && s->pso_m1_q5k_nt2_sg2) {
                id<MTLComputePipelineState> pso = (N_use > 65536u) ? s->pso_m1_q5k_nt2_sg2
                    : ((K >= 4096u && s->pso_m1_q5k_nt2_sg8) ? s->pso_m1_q5k_nt2_sg8
                       : (s->pso_m1_q5k_nt2_sg4 ?: s->pso_m1_q5k_nt2_sg2));
                uint32_t nsg = (pso == s->pso_m1_q5k_nt2_sg8) ? 8u : ((pso == s->pso_m1_q5k_nt2_sg4) ? 4u : 2u);
                DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, nsg, rbytes };
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc setThreadgroupMemoryLength:(size_t)nsg * 2u * 64u * sizeof(float) atIndex:0];
                [enc setComputePipelineState:pso];
                [enc dispatchThreadgroups:MTLSizeMake((N_use + 15u) / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
                return;
            }
            if (qt == Q4_TYPE_Q4_K && s->pso_m1_q4k_nt2_sg8 && K >= 2048u) {
                DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, 8u, rbytes };
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc setThreadgroupMemoryLength:(size_t)8u * 2u * 64u * sizeof(float) atIndex:0];
                [enc setComputePipelineState:s->pso_m1_q4k_nt2_sg8];
                [enc dispatchThreadgroups:MTLSizeMake((N_use + 15u) / 16u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                return;
            }
        }
    }

    // T == 2..23: Function-constant specialized Apple GPU hardware simdgroup MMA (RT=1 for T<=8, RT=2 for T>8 — ZERO reg spill!)
    if (T <= 4 && qt < 32 && s->pso_vrow[qt][T] && alpha == 1.0f && K % 512 == 0 && N_use % 4 == 0 && N_use >= 512 && N_use < 65536 && (T == 2 || qt == Q4_TYPE_Q8_0 || K == 2048)) {
        DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, 1.0f, 1u, rbytes };
        [enc setBytes:&a length:sizeof(a) atIndex:3]; [enc setComputePipelineState:s->pso_vrow[qt][T]];
        [enc dispatchThreadgroups:MTLSizeMake(N_use / (qt == Q4_TYPE_IQ4_XS ? 4 : 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    int rt = (T > 8) ? 2 : 1;
    int k_step = (qt == Q4_TYPE_Q8_0 || qt == Q4_TYPE_IQ4_XS || qt == Q4_TYPE_F16) ? 32 : 64;
    int n_steps = (int)(K / (uint32_t)k_step);
    static int s_head_nsg  = -1;
    static int s_head_nt   = -1;
    static int s_q8_nt     = -1;
    static int s_dense_nsg = -1;
    static int s_dense_nt  = -1;
    if (s_head_nsg < 0) {
        const bool res_mac = s->is_resident_mac;
        const bool a18_mac = s->is_a18_mac;
        const char *e = getenv("Q4H_HEAD_NSG");
        s_head_nsg = e ? atoi(e) : ((res_mac || a18_mac) ? 2 : 8);
        if (s_head_nsg != 1 && s_head_nsg != 2 && s_head_nsg != 4 && s_head_nsg != 8 && s_head_nsg != 16) s_head_nsg = 8;
        const char *eh = getenv("Q4H_HEAD_NT");
        s_head_nt = eh ? atoi(eh) : ((res_mac || a18_mac) ? 1 : 4);
        if (s_head_nt != 1 && s_head_nt != 2 && s_head_nt != 4) s_head_nt = 4;
        const char *eq = getenv("Q4H_Q8_NT");
        s_q8_nt = eq ? atoi(eq) : ((res_mac || a18_mac) ? 1 : 4);
        if (s_q8_nt != 1 && s_q8_nt != 2 && s_q8_nt != 4) s_q8_nt = 4;
        const bool ultra_nax = s->is_ultra && s->has_nax;
        const char *edn = getenv("Q4H_DENSE_NSG");
        s_dense_nsg = edn ? atoi(edn) : (a18_mac ? 8 : (ultra_nax ? 8 : (res_mac ? 4 : 0)));
        if (s_dense_nsg != 0 && s_dense_nsg != 1 && s_dense_nsg != 2 && s_dense_nsg != 4 && s_dense_nsg != 8 && s_dense_nsg != 16) s_dense_nsg = 0;
        const char *edt = getenv("Q4H_DENSE_NT");
        s_dense_nt = edt ? atoi(edt) : (a18_mac ? 2 : (res_mac ? 1 : 0));
        if (s_dense_nt != 0 && s_dense_nt != 1 && s_dense_nt != 2 && s_dense_nt != 4) s_dense_nt = 0;
    }
    int req_nsg = (N_use <= 64) ? 32
        : (N_use > 65536 ? s_head_nsg
           : ((qt == Q4_TYPE_F16 && s->is_resident_mac) ? 8
              : (s_dense_nsg > 0 ? s_dense_nsg : (N_use <= 6144 ? 16 : 8))));
    while (req_nsg > 1 && req_nsg > n_steps) req_nsg >>= 1;

    int nt_smem = 16384 / (req_nsg * rt * 256);
    int nt_rows = (int)(N_use / (128 * 8));
    int nt = (N_use > 65536) ? s_head_nt
        : ((s_dense_nt > 0 && N_use >= 512) ? s_dense_nt
           : ((qt == Q4_TYPE_Q8_0 && N_use >= 4096) ? s_q8_nt : 4));
    // M6 verify layouts, fastest of nsg 1-8 x nt 1-4 per weight format (m6_opt/bench_verify_dense.mm). Q4H_M6_LAYOUT=0
    // restores the common layout.
    if (s->m6_dense_layout && rt == 1 && N_use >= 512) {
        int g = 0, r = 1;
        if (N_use > 65536)               { g = 4; r = 2; }
        else if (qt == Q4_TYPE_IQ4_XS)   { g = 8; r = 2; }
        else if (qt == Q4_TYPE_Q4_K)     { g = 4; r = 2; }
        else if (qt == Q4_TYPE_Q5_K || qt == Q4_TYPE_Q8_0) { g = 8; r = 1; }
        if (g) {
            while (g > 1 && g > n_steps) g >>= 1;
            req_nsg = g; nt = r; nt_smem = 16384 / (req_nsg * rt * 256);
        }
    }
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

static M4MmaEntry m4_get_shexp_swiglu_mma_pso(
        q4_m4_state *s, id<MTLDevice> dev, uint32_t qt, int req_nsg, uint32_t K) {
    const uint64_t key = ((uint64_t)qt << 40) | ((uint64_t)req_nsg << 24) | (uint64_t)K;
    auto it = s->exp_mp_mma_cache.find(key);
    if (it != s->exp_mp_mma_cache.end()) return it->second;

    const char *tag = m4_qt_tag(qt);
    if (!tag) return M4MmaEntry{ nil, 0 };
    char kname[96];
    snprintf(kname, sizeof(kname), "exp_mp_shexp_gu_swiglu_mma_%s_rt1", tag);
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
        if (!fn) break;
        pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) break;
        if (nsg == 1 || (int)pso.maxTotalThreadsPerThreadgroup >= nsg * 32) break;
        nsg >>= 1;
    }
    M4MmaEntry entry{ pso, nsg };
    s->exp_mp_mma_cache[key] = entry;
    return entry;
}

static inline bool m4_encode_dec_shexp_gu_swiglu(
        id<MTLComputeCommandEncoder> enc, q4_m4_state *s, id<MTLDevice> dev,
        const M4TensorRef &r_gate, const M4TensorRef &r_up,
        id<MTLBuffer> buf_x, size_t x_off, id<MTLBuffer> buf_act, size_t act_off, int T) {
    if (s->dec_shexp_fold <= 0 || T < 1 || T > 8) return false;
    if (r_gate.type != r_up.type || r_gate.K != r_up.K || r_gate.N != r_up.N) return false;
    const uint32_t qt = r_gate.type;
    if (qt >= 32 || !m4_qt_tag(qt) || (r_gate.K % 64u) != 0u) return false;
    const uint32_t rbytes = (uint32_t)q4_row_size(qt, r_gate.K);

    // dec_shexp_fold == 2 restricts fusion strictly to 0-ULP MMA (T=5..8).
    if (s->dec_shexp_fold == 1 && T <= 4 && s->pso_exp_shexp_gu_vrow[qt][T]) {
        ExpMpPairArgsHost a = {
            0ULL, r_gate.off, r_up.off, r_gate.K, 0u, r_gate.N, r_up.N,
            r_gate.N, r_up.N, 0u, (uint32_t)T, 1u, rbytes, 1.0f, 0u
        };
        [enc setComputePipelineState:s->pso_exp_shexp_gu_vrow[qt][T]];
        [enc setBuffer:s->dense_bufs[r_gate.buf_idx] offset:0       atIndex:0];
        [enc setBuffer:s->dense_bufs[r_up.buf_idx]   offset:0       atIndex:1];
        [enc setBuffer:buf_x                         offset:x_off   atIndex:2];
        [enc setBuffer:buf_act                       offset:act_off atIndex:3];
        [enc setBuffer:buf_act                       offset:act_off atIndex:4];
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(r_gate.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return true;
    }
    if (T <= 4) return false;

    const int k_step  = (qt == Q4_TYPE_Q8_0 || qt == Q4_TYPE_IQ4_XS || qt == Q4_TYPE_F16) ? 32 : 64;
    const int n_steps = (int)(r_gate.K / (uint32_t)k_step);
    int req_nsg = (qt == Q4_TYPE_Q4_K && s->m6_dense_layout) ? 4 : 8;
    while (req_nsg > 1 && req_nsg > n_steps) req_nsg >>= 1;

    M4MmaEntry me = m4_get_shexp_swiglu_mma_pso(s, dev, qt, req_nsg, r_gate.K);
    if (!me.pso) return false;
    ExpMpPairArgsHost a = {
        0ULL, r_gate.off, r_up.off, r_gate.K, 0u, r_gate.N, r_up.N,
        r_gate.N, r_up.N, 0u, (uint32_t)T, (uint32_t)me.nsg, rbytes, 1.0f, 0u
    };
    [enc setComputePipelineState:me.pso];
    [enc setBuffer:s->dense_bufs[r_gate.buf_idx] offset:0       atIndex:0];
    [enc setBuffer:s->dense_bufs[r_up.buf_idx]   offset:0       atIndex:1];
    [enc setBuffer:buf_x                         offset:x_off   atIndex:2];
    [enc setBuffer:buf_act                       offset:act_off atIndex:3];
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    [enc setThreadgroupMemoryLength:(size_t)me.nsg * 2u * 64u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((r_gate.N + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)me.nsg, 1)];
    return true;
}

static inline bool m4_va_near_2gb(uint64_t a0, size_t len) {
    if (len == 0 || len >= (512ULL << 20)) return false;
    // Keep a 32 MiB guard band around every 2 GiB GPU VA boundary (Apple7 MPSMatrixMultiplication bug).
    constexpr uint64_t kGuard = 32ULL << 20;
    const uint64_t a1 = a0 + (uint64_t)len - 1ULL;
    if ((a0 >> 31) != (a1 >> 31)) return true;
    const uint64_t lo = a0 & 0x7fffffffULL;
    const uint64_t hi = a1 & 0x7fffffffULL;
    return (lo < kGuard) || (hi > (0x80000000ULL - kGuard));
}

static id<MTLBuffer> m4_alloc_metal_buf_no2g(id<MTLDevice> dev, size_t len, MTLResourceOptions opts) {
    id<MTLBuffer> buf = [dev newBufferWithLength:len options:opts];
#if !TARGET_OS_IPHONE
    if (buf && m4_va_near_2gb(buf.gpuAddress, buf.length)) {
        std::vector<id<MTLBuffer>> held;
        for (int tries = 0; tries < 16; ++tries) {
            if (!m4_va_near_2gb(buf.gpuAddress, buf.length)) break;
            held.push_back(buf);
            id<MTLBuffer> next = [dev newBufferWithLength:len options:opts];
            if (!next) break;
            buf = next;
        }
    }
#endif
    return buf;
}

static void m4_build_i8_prefill(q4h_engine_t *eng, q4_m4_state *s) {
    auto lib = [&](const char *base, NSString *part) -> id<MTLLibrary> {
        auto o = [MTLCompileOptions new]; o.languageVersion = (MTLLanguageVersion)(4 << 16); o.preprocessorMacros = @{ @"Q4_HAS_TENSOR": @1, part: @1 }; NSError *e = nil;
        id<MTLLibrary> l = [eng->dev newLibraryWithSource:[@(base) stringByAppendingString:@(kQ4I8PrefillSource)] options:o error:&e];
        if (!l) fprintf(stderr, "[q4h_m4] INT8 prefill unavailable: %s\n", e.localizedDescription.UTF8String);
        return l; };
    auto mk = [&](id<MTLLibrary> l, NSString *n) -> id<MTLComputePipelineState> {
        auto f = l ? [l newFunctionWithName:n] : nil; id<MTLComputePipelineState> p = f ? [eng->dev newComputePipelineStateWithFunction:f error:nil] : nil;
        return p && p.maxTotalThreadsPerThreadgroup >= 128 && p.threadExecutionWidth == 32 ? p : nil; };
    static const struct { int tp; NSString *tag; } dense[] = {{Q4_TYPE_Q5_K, @"q5_K"}, {Q4_TYPE_Q4_K, @"q4_K"}, {Q4_TYPE_IQ4_XS, @"iq4_xs"}, {Q4_TYPE_Q8_0, @"q8_0"}},
        moe[] = {{Q4_TYPE_IQ2_XXS, @"iq2_xxs"}, {Q4_TYPE_IQ2_XS, @"iq2_xs"}, {Q4_TYPE_IQ2_S, @"iq2_s"}, {Q4_TYPE_IQ3_XXS, @"iq3_xxs"}, {Q4_TYPE_IQ3_S, @"iq3_s"}, {Q4_TYPE_IQ1_S, @"iq1_s"}, {Q4_TYPE_IQ1_M, @"iq1_m"}, {Q4_TYPE_Q4_K, @"q4_K"}, {Q4_TYPE_IQ4_XS, @"iq4_xs"}, {Q4_TYPE_Q3_K, @"q3_K"}, {Q4_TYPE_Q2_K, @"q2_K"}};
    if (s->i8_prefill & 14) {
        auto l = lib(kQ4DenseMetalSource, @"Q4_I8_DENSE"); s->pso_i8_quant = mk(l, @"i8_quant_f32"); s->pso_i8_dense = (s->i8_prefill & 2) ? mk(l, @"i8_dense_128_0") : nil;
        for (auto &t : dense) s->pso_i8_deq[t.tp] = mk(l, [@"i8_deq_w_" stringByAppendingString:t.tag]);
        if (s->i8_prefill & 8) s->pso_pf_router = mk(l, @"router_pf_nax");
        if (s->i8_prefill & 4) {
            for (int m = 0; m < 3; ++m) s->pso_i8_hc_comb[m] = mk(l, [NSString stringWithFormat:@"hc_i8_comb_%d", m]);
            s->pso_i8_quant_f16 = mk(l, @"i8_quant_f16"); s->pso_i8_hc_down = mk(l, @"hc_i8_down"); s->pso_i8_hc_up = mk(l, @"hc_i8_up_mix");
            if (!s->pso_i8_hc_comb[0] || !s->pso_i8_hc_comb[1] || !s->pso_i8_hc_comb[2] || s->pso_i8_hc_comb[2].maxTotalThreadsPerThreadgroup < 256 || !s->pso_i8_quant_f16 || !s->pso_i8_hc_up) s->pso_i8_hc_down = nil;
        }
        if (s->pf_shexp_gate_fast >= 2 && (s->i8_prefill & 2)) {
            s->pso_i8_quant_sh_gate = mk(l, @"i8_quant_f32_shexp_gate");
            if (s->pso_i8_quant_sh_gate && s->pso_i8_quant_sh_gate.maxTotalThreadsPerThreadgroup < 256)
                s->pso_i8_quant_sh_gate = nil;
            s->pso_sh_swiglu_i8_quant   = mk(l, @"shexp_swiglu_i8_quant_f32");
            s->pso_i8_dense_db_rowscale = mk(l, @"i8_dense_db_rowscale_128_0");
        }
        if (s->pf_mhc_fast >= 1 && (s->i8_prefill & 4)) {
            if (s->pf_mhc1_mask & 2) s->pso_i8_hc_down_fused = mk(l, @"hc_i8_down_fused_q");
            if (s->pf_mhc1_mask & 4) s->pso_i8_hc_up_fast    = mk(l, @"hc_i8_up_mix_fast");
        }
    }
    if (s->i8_prefill & 1) {
        auto l = lib(kQ4MoeMetalSource, @"Q4_I8_MOE"); if (!s->pso_i8_quant) s->pso_i8_quant = mk(l, @"i8_quant_f32"); s->pso_i8_quant_f16 = mk(l, @"i8_quant_f16"); s->pso_i8_pack = mk(l, @"moe_i8_pack");
        for (auto &t : moe) {
            bool g = false, d = false; for (int il = 0; il < 40; ++il) { g |= eng->layers[il].gate_type == t.tp; d |= eng->layers[il].down_type == t.tp; }
            if (g) s->pso_i8_gu[t.tp] = mk(l, [@"moe_gu_i8_128_" stringByAppendingString:t.tag]);
            if (d) s->pso_i8_down[t.tp] = mk(l, [@"moe_down_i8_128_" stringByAppendingString:t.tag]);
        }
    }
    printf("[q4h_m4] INT8 prefill: experts %s, dense %s, mHC mix %s, FP16 router %s\n", s->pso_i8_pack && s->pso_i8_quant_f16 ? "on" : "off", s->pso_i8_dense && s->pso_i8_quant ? "on" : "off", s->pso_i8_hc_down ? "on" : "off", s->pso_pf_router ? "on" : "off");
}
static inline bool m4_i8_moe(const q4_m4_state *s, const q4h_engine_t *eng, int il) {
    return s->pso_i8_quant && s->pso_i8_quant_f16 && s->pso_i8_pack && s->pso_i8_gu[eng->layers[il].gate_type] && s->pso_i8_down[eng->layers[il].down_type]; }
static inline void m4_conc_barrier(id<MTLComputeCommandEncoder> enc);
// [rows, K] floats -> INT8 at dst[0], scales per row and 128 inputs at dst[sc_off]
static inline void m4_i8_quant(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, id<MTLBuffer> x, size_t x_off, id<MTLBuffer> dst, size_t q_off, size_t sc_off, uint32_t rows, uint32_t K) {
    const uint32_t a[3] = {K, rows, 128}; [enc setComputePipelineState:pso]; [enc setBuffer:x offset:x_off atIndex:0]; [enc setBuffer:dst offset:q_off atIndex:1]; [enc setBuffer:dst offset:sc_off atIndex:2]; [enc setBytes:a length:sizeof a atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((K / 128 + 3) / 4, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static inline bool m4_i8_reserve(id<MTLDevice> dev, id<MTLBuffer> __strong &b, size_t n) {
    if (!b || b.length < n) b = m4_alloc_metal_buf_no2g(dev, n, MTLResourceStorageModePrivate); return b != nil; }

static inline void m4_encode_raw_mm_cb(
        id<MTLCommandBuffer> cb,
        id<MTLComputeCommandEncoder> __strong &enc,
        q4_m4_state *s,
        id<MTLDevice> dev,
        int qt,
        id<MTLBuffer> w_buf, size_t w_off,
        uint32_t K, uint32_t N_use,
        id<MTLBuffer> buf_x, size_t x_off,
        id<MTLBuffer> buf_y, size_t y_off,
        int T,
        float alpha = 1.0f,
        bool reuse_x_f16 = false) {
#if !TARGET_OS_IPHONE
    static int s_m3u_mps_min = -1;
    if (s_m3u_mps_min < 0) {
        const char *emm = getenv("Q4H_M3U_MPS_MIN_T");
        s_m3u_mps_min = emm ? atoi(emm) : 65;
    }
    const int mps_min_T = std::max(24, s_m3u_mps_min);
    const bool nax_mps = s->nax_mps_min_T > 0 && m4_kernel_rows(s, T) >= s->nax_mps_min_T;
    if (!reuse_x_f16) s->x_f16_ok = s->x_i8_ok = false;
    static const int i8_min_T = [] { const char *e = getenv("Q4H_I8_MIN_T"); return e ? std::max(256, atoi(e)) : 2048; }();
    if (m4_kernel_rows(s, T) >= i8_min_T && s->pso_i8_dense && s->pso_i8_quant && qt < 32 && s->pso_i8_deq[qt] && K % 512 == 0 && N_use % 64 == 0) {
        const size_t xb = (size_t)T * K, wb = (size_t)N_use * K;
        if (m4_i8_reserve(dev, s->buf_i8_x, xb + xb / 32) && m4_i8_reserve(dev, s->buf_i8_w, wb + wb / 32)) {
            if (!s->x_i8_ok) m4_i8_quant(enc, s->pso_i8_quant, buf_x, x_off, s->buf_i8_x, 0, xb, (uint32_t)T, K);
            s->x_i8_ok = true;
            DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, 0u, (uint32_t)q4_row_size(qt, K) };
            [enc setComputePipelineState:s->pso_i8_deq[qt]]; [enc setBuffer:w_buf offset:0 atIndex:0]; [enc setBuffer:s->buf_i8_w offset:0 atIndex:1]; [enc setBytes:&a length:sizeof a atIndex:2]; [enc setBuffer:s->buf_i8_w offset:wb atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(K / 512, (N_use + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            m4_conc_barrier(enc);
            const uint32_t rt = ((uint32_t)T + 63) / 64, walk = 16, g[4] = {K, N_use, (uint32_t)T, walk};
            [enc setComputePipelineState:s->pso_i8_dense]; [enc setBuffer:s->buf_i8_x offset:0 atIndex:0]; [enc setBuffer:s->buf_i8_w offset:0 atIndex:1]; [enc setBuffer:s->buf_i8_x offset:xb atIndex:2]; [enc setBuffer:s->buf_i8_w offset:wb atIndex:3];
            [enc setBuffer:buf_y offset:y_off atIndex:4]; [enc setBytes:g length:sizeof g atIndex:5]; [enc setThreadgroupMemoryLength:8192 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(walk, (rt + walk - 1) / walk * (N_use / 64), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            m4_conc_barrier(enc);
            return;
        }
    }
    if (cb && ((s->m3u_mps_dense && T >= mps_min_T) || nax_mps) && N_use >= 64 && (K & 15u) == 0u &&
        s->pso_m3u_dense_x2h && (qt == Q4_TYPE_F16 || s->pso_m3u_deq_f16[qt])) {
        const size_t x_bytes = (size_t)T * (size_t)K * sizeof(uint16_t);
        if (!s->buf_m3u_x_f16 || s->buf_m3u_x_f16.length < x_bytes)
            s->buf_m3u_x_f16 = m4_alloc_metal_buf_no2g(dev, x_bytes, MTLResourceStorageModePrivate);
        id<MTLBuffer> w_f16_buf = w_buf;
        size_t w_f16_off = w_off;
        bool w_cached = false, w_fill = false;
        if (qt != Q4_TYPE_F16 && nax_mps && s->nax_w_f16_cap) {
            const size_t w_bytes = (size_t)N_use * (size_t)K * sizeof(uint16_t);
            const uint64_t key = (uint64_t)(uintptr_t)(__bridge void *)w_buf * 1000003ull ^ ((uint64_t)w_off << 8) ^
                                 ((uint64_t)N_use << 44) ^ (uint64_t)qt;
            auto it = s->nax_w_f16_cache.find(key);
            if (it != s->nax_w_f16_cache.end() && it->second.length >= w_bytes) {
                w_f16_buf = it->second; w_f16_off = 0; w_cached = true;
            } else if (it == s->nax_w_f16_cache.end() && s->nax_w_f16_bytes + w_bytes <= s->nax_w_f16_cap) {
                id<MTLBuffer> nb = [dev newBufferWithLength:w_bytes options:MTLResourceStorageModePrivate];
                if (nb) {
                    s->nax_w_f16_cache[key] = nb; s->nax_w_f16_bytes += w_bytes;
                    w_f16_buf = nb; w_f16_off = 0; w_cached = true; w_fill = true;
                }
            }
        }
        if (qt != Q4_TYPE_F16 && !w_cached) {
            const size_t w_bytes = (size_t)N_use * (size_t)K * sizeof(uint16_t);
            if (!s->buf_m3u_w_f16 || s->buf_m3u_w_f16.length < w_bytes)
                s->buf_m3u_w_f16 = m4_alloc_metal_buf_no2g(dev, w_bytes, MTLResourceStorageModePrivate);
            w_f16_buf = s->buf_m3u_w_f16;
            w_f16_off = 0;
        }
        if (s->buf_m3u_x_f16 && w_f16_buf) {
            if (!reuse_x_f16 || (s->x_i8_ok && !s->x_f16_ok)) {
                uint32_t n4 = (uint32_t)(((size_t)T * (size_t)K) >> 2);
                [enc setComputePipelineState:s->pso_m3u_dense_x2h];
                [enc setBuffer:buf_x            offset:x_off atIndex:0];
                [enc setBuffer:s->buf_m3u_x_f16 offset:0     atIndex:1];
                [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            s->x_f16_ok = true;
            if (qt != Q4_TYPE_F16 && (!w_cached || w_fill)) {
                uint32_t rbytes = (uint32_t)q4_row_size(qt, K);
                DenseMMArgsHost a = { w_off, K, N_use, (uint32_t)T, alpha, 0u, rbytes };
                [enc setComputePipelineState:s->pso_m3u_deq_f16[qt]];
                [enc setBuffer:w_buf            offset:0 atIndex:0];
                [enc setBuffer:w_f16_buf        offset:0 atIndex:1];
                [enc setBytes:&a length:sizeof(a) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(K >> 4, N_use, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            }
            [enc endEncoding];

            if (!s->m3u_mps_cache) s->m3u_mps_cache = [NSMutableDictionary new];
            uint32_t abits = 0;
            memcpy(&abits, &alpha, sizeof(abits));
            NSString *key = [NSString stringWithFormat:@"%d:%u:%u:%u", T, N_use, K, abits];
            MPSMatrixMultiplication *mm = s->m3u_mps_cache[key];
            if (!mm) {
                mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                       transposeLeft:NO
                                                      transposeRight:YES
                                                          resultRows:(NSUInteger)T
                                                       resultColumns:(NSUInteger)N_use
                                                     interiorColumns:(NSUInteger)K
                                                               alpha:(double)alpha
                                                                beta:0.0];
                s->m3u_mps_cache[key] = mm;
            }
            MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)T
                                                                            columns:(NSUInteger)K
                                                                           rowBytes:(NSUInteger)K * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)N_use
                                                                            columns:(NSUInteger)K
                                                                           rowBytes:(NSUInteger)K * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)T
                                                                            columns:(NSUInteger)N_use
                                                                           rowBytes:(NSUInteger)N_use * 4
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:s->buf_m3u_x_f16 offset:0         descriptor:dA];
            MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:w_f16_buf        offset:w_f16_off descriptor:dB];
            MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:buf_y            offset:y_off     descriptor:dC];
            [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            enc = [cb computeCommandEncoder];
            return;
        }
    }
#endif
    (void)cb; (void)reuse_x_f16;
    m4_encode_raw_mm(enc, s, dev, qt, w_buf, w_off, K, N_use, buf_x, x_off, buf_y, y_off, T, alpha);
}

static inline void m4_encode_dense_mm_cb(
        id<MTLCommandBuffer> cb,
        id<MTLComputeCommandEncoder> __strong &enc,
        q4_m4_state *s,
        id<MTLDevice> dev,
        const M4TensorRef &ref,
        id<MTLBuffer> buf_x, size_t x_off,
        id<MTLBuffer> buf_y, size_t y_off,
        int T,
        uint32_t override_N = 0,
        float alpha = 1.0f,
        bool reuse_x_f16 = false) {
    uint32_t N_use = override_N ? override_N : ref.N;
    m4_encode_raw_mm_cb(cb, enc, s, dev, ref.type, s->dense_bufs[ref.buf_idx], ref.off,
                        ref.K, N_use, buf_x, x_off, buf_y, y_off, T, alpha, reuse_x_f16);
}

static inline void m4_conc_barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

static inline bool m4_encode_hc_mix(
        q4h_engine_t *eng,
        const q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, bool is_ffn, int T,
        int t_off = 0, bool combine_moe = false, bool combine_single = false, bool combine_moe8 = false,
        bool want_cur_f16 = false);

static inline void m4_encode_hc_mix_cb(
        q4h_engine_t *eng,
        q4_m4_state *s,
        id<MTLCommandBuffer> cb,
        id<MTLComputeCommandEncoder> __strong &enc,
        int il, bool is_ffn, int T,
        int t_off = 0, bool combine_moe = false, bool combine_single = false, bool combine_moe8 = false) {
    const auto &lsm = eng->layer_sm[il];
    const auto &sn = is_ffn ? lsm.ffn_n : lsm.attn_n;
    const auto &sd = is_ffn ? lsm.ffn_d : lsm.attn_d;
    const auto &su = is_ffn ? lsm.ffn_u : lsm.attn_u;
#if !TARGET_OS_IPHONE
    static int s_m3u_mps_hc_min = -1;
    if (s_m3u_mps_hc_min < 0) {
        const char *emh = getenv("Q4H_M3U_MPS_MIN_T");
        s_m3u_mps_hc_min = emh ? atoi(emh) : 65;
    }
    const int mps_hc_min_T = std::max(24, s_m3u_mps_hc_min);
    if (cb && s->m3u_mps_dense && T >= mps_hc_min_T && !combine_moe8 && sd.dtype != 3 && su.dtype != 3 &&
        s->pso_m3u_mhc_comb_moe && s->pso_m3u_mhc_comb_single && s->pso_m3u_mhc_norm &&
        s->pso_m3u_mhc_deq && s->pso_m3u_mhc_act && s->pso_m3u_mhc_up) {
        const size_t x_bytes = (size_t)T * Q4_HC_DIM * sizeof(uint16_t);
        const size_t w_bytes = (size_t)260 * Q4_HC_DIM * sizeof(uint16_t);
        if (!s->buf_m3u_x_f16 || s->buf_m3u_x_f16.length < x_bytes)
            s->buf_m3u_x_f16 = m4_alloc_metal_buf_no2g(eng->dev, x_bytes, MTLResourceStorageModePrivate);
        if (!s->buf_m3u_w_f16 || s->buf_m3u_w_f16.length < w_bytes)
            s->buf_m3u_w_f16 = m4_alloc_metal_buf_no2g(eng->dev, w_bytes, MTLResourceStorageModePrivate);
        if (s->buf_m3u_x_f16 && s->buf_m3u_w_f16) {
            const uint32_t uT = (uint32_t)T;
            const size_t lo_off  = (size_t)eng->scratch_cap_T * Q4_HC_DIM * sizeof(float);
            const size_t res_off = (size_t)t_off * Q4_HC_DIM * sizeof(float);
            const size_t inj_off = (size_t)t_off * Q4_HC     * sizeof(float);
            const size_t cur_off = (size_t)t_off * Q4_D      * sizeof(float);

            // 1. Fused residual add + RMSNorm directly to FP16 xn_h (halves DRAM traffic vs f32!)
            if (combine_moe) {
                [enc setComputePipelineState:s->pso_m3u_mhc_comb_moe];
                [enc setBuffer:eng->buf_res_hc  offset:res_off   atIndex:0];
                [enc setBuffer:eng->buf_moe_out offset:cur_off   atIndex:1];
                [enc setBuffer:s->buf_sh_out    offset:cur_off   atIndex:2];
                [enc setBuffer:eng->buf_inject  offset:inj_off   atIndex:3];
                [enc setBuffer:eng->buf_small   offset:sn.offset atIndex:4];
                [enc setBuffer:s->buf_m3u_x_f16 offset:0         atIndex:5];
            } else if (combine_single) {
                [enc setComputePipelineState:s->pso_m3u_mhc_comb_single];
                [enc setBuffer:eng->buf_res_hc  offset:res_off   atIndex:0];
                [enc setBuffer:s->buf_attn_out  offset:cur_off   atIndex:1];
                [enc setBuffer:eng->buf_inject  offset:inj_off   atIndex:2];
                [enc setBuffer:eng->buf_small   offset:sn.offset atIndex:3];
                [enc setBuffer:s->buf_m3u_x_f16 offset:0         atIndex:4];
            } else {
                [enc setComputePipelineState:s->pso_m3u_mhc_norm];
                [enc setBuffer:eng->buf_res_hc  offset:res_off   atIndex:0];
                [enc setBuffer:eng->buf_small   offset:sn.offset atIndex:1];
                [enc setBuffer:s->buf_m3u_x_f16 offset:0         atIndex:2];
            }
            [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2. Dequant w_di_q8 [260, 8192] int8 -> half (exact integer representation!)
            const uint32_t wn4 = (260u * Q4_HC_DIM) >> 2;
            [enc setComputePipelineState:s->pso_m3u_mhc_deq];
            [enc setBuffer:eng->buf_small   offset:sd.offset atIndex:0];
            [enc setBuffer:s->buf_m3u_w_f16 offset:0         atIndex:1];
            [enc setBytes:&wn4 length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wn4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            // 3. MPS FP16 GEMM: [T, 8192] x [260, 8192]^T -> [T, 260] float in buf_hc_scratch[0]
            if (!s->m3u_mps_cache) s->m3u_mps_cache = [NSMutableDictionary new];
            NSString *key = [NSString stringWithFormat:@"%d:260:%u:1065353216", T, (uint32_t)Q4_HC_DIM];
            MPSMatrixMultiplication *mm = s->m3u_mps_cache[key];
            if (!mm) {
                mm = [[MPSMatrixMultiplication alloc] initWithDevice:eng->dev
                                                       transposeLeft:NO
                                                      transposeRight:YES
                                                          resultRows:(NSUInteger)T
                                                       resultColumns:260
                                                     interiorColumns:(NSUInteger)Q4_HC_DIM
                                                               alpha:1.0
                                                                beta:0.0];
                s->m3u_mps_cache[key] = mm;
            }
            MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)T
                                                                            columns:(NSUInteger)Q4_HC_DIM
                                                                           rowBytes:(NSUInteger)Q4_HC_DIM * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:260
                                                                            columns:(NSUInteger)Q4_HC_DIM
                                                                           rowBytes:(NSUInteger)Q4_HC_DIM * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)T
                                                                            columns:260
                                                                           rowBytes:260 * 4
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:s->buf_m3u_x_f16 offset:0 descriptor:dA];
            MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:s->buf_m3u_w_f16 offset:0 descriptor:dB];
            MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:eng->buf_hc_scratch offset:0 descriptor:dC];
            [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];

            enc = [cb computeCommandEncoder];
            // 4. Scale + SiLU -> lo_f16 [T, 256] + inj_out [T, 4]
            [enc setComputePipelineState:s->pso_m3u_mhc_act];
            [enc setBuffer:eng->buf_hc_scratch offset:0               atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:1];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off          atIndex:2];
            [enc setBuffer:eng->buf_inject     offset:inj_off         atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(260, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            m4_conc_barrier(enc);

            // 5. Fused direct-register Up + Sigmoid + Mix (8 KB shmem high occupancy!)
            [enc setComputePipelineState:s->pso_m3u_mhc_up];
            [enc setBuffer:s->buf_m3u_x_f16    offset:0               atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off          atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset       atIndex:2];
            [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off         atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc setThreadgroupMemoryLength:8192 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((uT + 31) / 32, Q4_D / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return;
        }
    }
#endif
    static const int hc_i8_min_T_env = [] { const char *e = getenv("Q4H_I8_MIN_T"); return e ? std::max(256, atoi(e)) : 0; }();
    const int hc_i8_min_T = hc_i8_min_T_env ? hc_i8_min_T_env : (s->ios_a19_nax_opt ? 512 : 2048);
    if (s->pso_i8_hc_down && m4_kernel_rows(s, T) >= hc_i8_min_T && !combine_moe8 && sd.dtype != 3 && su.dtype != 3) {   // NAX: INT8 products, gates stay in registers
        const bool use_down_fused = (s->pf_mhc_fast >= 1) && ((s->pf_mhc1_mask & 2) != 0) && (s->pso_i8_hc_down_fused != nil);
        const bool use_up_fast    = (s->pf_mhc_fast >= 1) && ((s->pf_mhc1_mask & 4) != 0) && (s->pso_i8_hc_up_fast != nil);
        const size_t n = (size_t)T * Q4_HC_DIM, q_off = 2 * n, sc_off = q_off + n, lo_off = sc_off + n / 32;
        const size_t lq_off = use_down_fused ? lo_off : (lo_off + (size_t)T * 512), ls_off = lq_off + (size_t)T * 256;
        if (m4_i8_reserve(eng->dev, s->buf_i8_hc, ls_off + (size_t)T * 8)) {
            const uint32_t uT = (uint32_t)T; const int mode = combine_moe ? 2 : combine_single ? 1 : 0; id<MTLBuffer> hb = s->buf_i8_hc;
            const size_t cur_off = (size_t)t_off * Q4_D * sizeof(float), inj_off = (size_t)t_off * Q4_HC * sizeof(float);
            auto set = [&](id<MTLComputePipelineState> p, std::initializer_list<std::pair<id<MTLBuffer>, size_t>> bs) { [enc setComputePipelineState:p]; int i = 0; for (auto &b : bs) [enc setBuffer:b.first offset:b.second atIndex:i++]; };
            set(s->pso_i8_hc_comb[mode], {{eng->buf_res_hc, (size_t)t_off * Q4_HC_DIM * sizeof(float)}, {mode == 2 ? eng->buf_moe_out : s->buf_attn_out, cur_off}, {s->buf_sh_out, cur_off}, {eng->buf_inject, inj_off}, {eng->buf_small, sn.offset}, {hb, 0}, {hb, q_off}, {hb, sc_off}});
            [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; m4_conc_barrier(enc);
            if (use_down_fused) {
                set(s->pso_i8_hc_down_fused, {{hb, q_off}, {eng->buf_small, sd.offset}, {hb, sc_off}, {eng->buf_small, sd.scale_offset}, {hb, lq_off}, {hb, ls_off}, {eng->buf_inject, inj_off}});
                [enc setBytes:&uT length:4 atIndex:7]; [enc setThreadgroupMemoryLength:16384 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(2, (uT + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; m4_conc_barrier(enc);
            } else {
                set(s->pso_i8_hc_down, {{hb, q_off}, {eng->buf_small, sd.offset}, {hb, sc_off}, {eng->buf_small, sd.scale_offset}, {hb, lo_off}, {eng->buf_inject, inj_off}}); [enc setBytes:&uT length:4 atIndex:6]; [enc setThreadgroupMemoryLength:8192 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(5, (uT + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; m4_conc_barrier(enc);
                m4_i8_quant(enc, s->pso_i8_quant_f16, hb, lo_off, hb, lq_off, ls_off, uT, 256); m4_conc_barrier(enc);
            }
            set(use_up_fast ? s->pso_i8_hc_up_fast : s->pso_i8_hc_up, {{hb, lq_off}, {eng->buf_small, su.offset}, {hb, ls_off}, {eng->buf_small, su.scale_offset}, {hb, 0}, {eng->buf_cur_f32, cur_off}}); [enc setBytes:&uT length:4 atIndex:6]; [enc setThreadgroupMemoryLength:16384 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(64, (uT + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; m4_conc_barrier(enc);
            return;
        }
    }
#if !TARGET_OS_IPHONE
    // M5 Max (NAX): norm to FP16, both low-rank projections through MPS FP16 GEMM, then one gate + mix kernel.
    if (cb && s->nax_hc_mps && m4_kernel_rows(s, T) >= std::max(256, s->nax_hc_f16) && !combine_moe8 && sd.dtype != 3 && su.dtype != 3) {
        const uint32_t uT = (uint32_t)T;
        const size_t x_bytes = (size_t)T * Q4_HC_DIM * sizeof(uint16_t);
        const size_t w_bytes = (size_t)Q4_HC_DIM * 260 * sizeof(uint16_t);
        if (!s->buf_nax_hc_xn || s->buf_nax_hc_xn.length < x_bytes)
            s->buf_nax_hc_xn = m4_alloc_metal_buf_no2g(eng->dev, x_bytes, MTLResourceStorageModePrivate);
        if (!s->buf_m3u_w_f16 || s->buf_m3u_w_f16.length < w_bytes)
            s->buf_m3u_w_f16 = m4_alloc_metal_buf_no2g(eng->dev, w_bytes, MTLResourceStorageModePrivate);
        const size_t lo_off  = (size_t)eng->scratch_cap_T * Q4_HC_DIM * sizeof(float);
        const size_t res_off = (size_t)t_off * Q4_HC_DIM * sizeof(float);
        const size_t inj_off = (size_t)t_off * Q4_HC     * sizeof(float);
        const size_t cur_off = (size_t)t_off * Q4_D      * sizeof(float);
        if (combine_moe) {
            [enc setComputePipelineState:s->pso_nax_hcx_comb_moe];
            [enc setBuffer:eng->buf_res_hc  offset:res_off   atIndex:0];
            [enc setBuffer:eng->buf_moe_out offset:cur_off   atIndex:1];
            [enc setBuffer:s->buf_sh_out    offset:cur_off   atIndex:2];
            [enc setBuffer:eng->buf_inject  offset:inj_off   atIndex:3];
            [enc setBuffer:eng->buf_small   offset:sn.offset atIndex:4];
            [enc setBuffer:s->buf_nax_hc_xn offset:0         atIndex:5];
        } else if (combine_single) {
            [enc setComputePipelineState:s->pso_nax_hcx_comb_single];
            [enc setBuffer:eng->buf_res_hc  offset:res_off   atIndex:0];
            [enc setBuffer:s->buf_attn_out  offset:cur_off   atIndex:1];
            [enc setBuffer:eng->buf_inject  offset:inj_off   atIndex:2];
            [enc setBuffer:eng->buf_small   offset:sn.offset atIndex:3];
            [enc setBuffer:s->buf_nax_hc_xn offset:0         atIndex:4];
        } else {
            [enc setComputePipelineState:s->pso_nax_hcx_norm];
            [enc setBuffer:eng->buf_res_hc  offset:res_off   atIndex:0];
            [enc setBuffer:eng->buf_small   offset:sn.offset atIndex:1];
            [enc setBuffer:s->buf_nax_hc_xn offset:0         atIndex:2];
        }
        [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        auto deq = [&](size_t w_off, uint32_t n) {       // int8 -> fp16, exact
            const uint32_t n4 = n >> 2;
            [enc setComputePipelineState:s->pso_nax_hcm_deq];
            [enc setBuffer:eng->buf_small   offset:w_off atIndex:0];
            [enc setBuffer:s->buf_m3u_w_f16 offset:0     atIndex:1];
            [enc setBytes:&n4 length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto gemm = [&](id<MTLBuffer> x, size_t x_off, NSUInteger N, NSUInteger K, bool half_out = false) {   // [T, K] x [N, K]^T -> scratch[0]
            if (!s->m3u_mps_cache) s->m3u_mps_cache = [NSMutableDictionary new];
            NSString *key = [NSString stringWithFormat:@"%d:%lu:%lu:1065353216", T, (unsigned long)N, (unsigned long)K];
            MPSMatrixMultiplication *mm = s->m3u_mps_cache[key];
            if (!mm) {
                mm = [[MPSMatrixMultiplication alloc] initWithDevice:eng->dev transposeLeft:NO transposeRight:YES
                                                          resultRows:(NSUInteger)T resultColumns:N interiorColumns:K
                                                               alpha:1.0 beta:0.0];
                s->m3u_mps_cache[key] = mm;
            }
            auto desc = [&](NSUInteger rows, NSUInteger cols, MPSDataType dt, NSUInteger es) {
                return [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:cols * es dataType:dt];
            };
            MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:x offset:x_off descriptor:desc((NSUInteger)T, K, MPSDataTypeFloat16, 2)];
            MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:s->buf_m3u_w_f16 offset:0 descriptor:desc(N, K, MPSDataTypeFloat16, 2)];
            MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:eng->buf_hc_scratch offset:0
                                                   descriptor:(half_out ? desc((NSUInteger)T, N, MPSDataTypeFloat16, 2)
                                                                        : desc((NSUInteger)T, N, MPSDataTypeFloat32, 4))];
            [enc endEncoding];
            [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            enc = [cb computeCommandEncoder];
        };
        deq(sd.offset, 260u * Q4_HC_DIM);
        gemm(s->buf_nax_hc_xn, 0, 260, Q4_HC_DIM);                       // raw down [T, 260]
        [enc setComputePipelineState:s->pso_nax_hcm_act];                // scale + SiLU -> lo fp16 [T, 256], inject [T, 4]
        [enc setBuffer:eng->buf_hc_scratch offset:0               atIndex:0];
        [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:1];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off          atIndex:2];
        [enc setBuffer:eng->buf_inject     offset:inj_off         atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(260, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        if (s->pso_nax_hcm_deq_up && s->pso_nax_hcm_mix_h) {             // scaled FP16 up weights -> FP16 gate logits
            [enc setComputePipelineState:s->pso_nax_hcm_deq_up];
            [enc setBuffer:eng->buf_small   offset:su.offset       atIndex:0];
            [enc setBuffer:eng->buf_small   offset:su.scale_offset atIndex:1];
            [enc setBuffer:s->buf_m3u_w_f16 offset:0               atIndex:2];
            [enc dispatchThreads:MTLSizeMake(64, Q4_HC_DIM, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            gemm(eng->buf_hc_scratch, lo_off, Q4_HC_DIM, 256, true);
            [enc setComputePipelineState:s->pso_nax_hcm_mix_h];
            [enc setBuffer:s->buf_nax_hc_xn    offset:0       atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:0       atIndex:1];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:2];
            [enc setBytes:&uT length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(Q4_D / 4, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            return;
        }
        deq(su.offset, (uint32_t)Q4_HC_DIM * 256u);
        gemm(eng->buf_hc_scratch, lo_off, Q4_HC_DIM, 256);               // raw gates [T, 4 * 2048]
        [enc setComputePipelineState:s->pso_nax_hcm_mix];
        [enc setBuffer:s->buf_nax_hc_xn    offset:0               atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:0               atIndex:1];
        [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_cur_f32    offset:cur_off         atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D / 4, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        return;
    }
#endif
    m4_encode_hc_mix(eng, s, enc, il, is_ffn, T, t_off, combine_moe, combine_single, combine_moe8);
}

// Profiling only (Q4H_HC_REP bits: 2 down, 4 up + mix; FP16 prefill mix of T >= 2048): the stage is dispatched
// 5 times, so (GPU time with the bit - without) / 4 is its cost. Results stay valid, the stages are idempotent.
static inline int m4_hc_rep() {
    static const int v = [] { const char *e = getenv("Q4H_HC_REP"); return e ? atoi(e) : 0; }();
    return v;
}

static inline bool m4_encode_hc_mix(
        q4h_engine_t *eng,
        const q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, bool is_ffn, int T,
        int t_off, bool combine_moe, bool combine_single, bool combine_moe8,
        bool want_cur_f16) {
    const auto &lsm = eng->layer_sm[il];
    const auto &sn = is_ffn ? lsm.ffn_n : lsm.attn_n;
    const auto &sd = is_ffn ? lsm.ffn_d : lsm.attn_d;
    const auto &su = is_ffn ? lsm.ffn_u : lsm.attn_u;
    const auto &ep = g_extra_psos.at(eng);

    uint32_t uT = (uint32_t)T;
    size_t lo_off  = (size_t)eng->scratch_cap_T * Q4_HC_DIM * sizeof(float);
    size_t res_off = (size_t)t_off * Q4_HC_DIM * sizeof(float);
    size_t inj_off = (size_t)t_off * Q4_HC     * sizeof(float);
    size_t cur_off = (size_t)t_off * Q4_D      * sizeof(float);

    // M5 Max: FP16 normalized streams for long prefill tiles. The norm writes half xn into the front of
    // buf_hc_scratch (half the bytes of the FP32 layout); the down and up + mix tiles read it as half.
    if (s->nax_hc_f16 && m4_kernel_rows(s, T) >= std::max(256, s->nax_hc_f16) && !combine_moe8 && sd.dtype != 3 && su.dtype != 3) {
        const int hrep = m4_kernel_rows(s, T) >= 2048 ? m4_hc_rep() : 0;
        if (combine_moe) {
            [enc setComputePipelineState:s->pso_nax_hcx_comb_moe];
            [enc setBuffer:eng->buf_res_hc     offset:res_off   atIndex:0];
            [enc setBuffer:eng->buf_moe_out    offset:cur_off   atIndex:1];
            [enc setBuffer:s->buf_sh_out       offset:cur_off   atIndex:2];
            [enc setBuffer:eng->buf_inject     offset:inj_off   atIndex:3];
            [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:4];
            [enc setBuffer:eng->buf_hc_scratch offset:0         atIndex:5];
        } else if (combine_single) {
            [enc setComputePipelineState:s->pso_nax_hcx_comb_single];
            [enc setBuffer:eng->buf_res_hc     offset:res_off   atIndex:0];
            [enc setBuffer:s->buf_attn_out     offset:cur_off   atIndex:1];
            [enc setBuffer:eng->buf_inject     offset:inj_off   atIndex:2];
            [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:3];
            [enc setBuffer:eng->buf_hc_scratch offset:0         atIndex:4];
        } else {
            [enc setComputePipelineState:s->pso_nax_hcx_norm];
            [enc setBuffer:eng->buf_res_hc     offset:res_off   atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:1];
            [enc setBuffer:eng->buf_hc_scratch offset:0         atIndex:2];
        }
        [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4_conc_barrier(enc);
        [enc setComputePipelineState:s->pso_nax_hcx_down];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
        [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
        [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setThreadgroupMemoryLength:64 * 64 * sizeof(float) atIndex:0];
        for (int r = 0; r < ((hrep & 2) ? 5 : 1); ++r)
        [enc dispatchThreadgroups:MTLSizeMake((uT + 63) / 64, (260 + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        m4_conc_barrier(enc);
        [enc setComputePipelineState:s->pso_nax_hcx_up];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
        [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
        [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:4];
        [enc setBytes:&uT length:4 atIndex:5];
        [enc setThreadgroupMemoryLength:16384 atIndex:0];
        for (int r = 0; r < ((hrep & 4) ? 5 : 1); ++r)
        [enc dispatchThreadgroups:MTLSizeMake((uT + 63) / 64, Q4_D / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return false;
    }

    // Fuse residual update + RMSNorm into 1 kernel (zero intermediate DRAM round-trip, 1 fewer barrier).
    const bool fused_moe8    = combine_moe8 && s->pso_comb_moe8_norm4;
    const bool fused_moe_big = !fused_moe8 && combine_moe && m4_kernel_rows(s, T) >= 2048 && s->pso_comb_moe_norm;
    const bool fused_moe4    = !fused_moe8 && combine_moe && !fused_moe_big && s->pso_comb_moe_norm4;
    const bool fused_single4 = !fused_moe8 && !combine_moe && combine_single && s->pso_comb_single_norm4;
    const bool fused = fused_moe8 || fused_moe_big || fused_moe4 || fused_single4;
    if (fused_moe8) {
        [enc setComputePipelineState:(s->dec_wide_spread && s->pso_exp_wide_comb_moe8_norm4) ? s->pso_exp_wide_comb_moe8_norm4 : s->pso_comb_moe8_norm4];
        [enc setBuffer:eng->buf_res_hc       offset:res_off atIndex:0];
        [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:1];
        [enc setBuffer:s->buf_sh_out         offset:cur_off atIndex:2];
        [enc setBuffer:eng->buf_inject       offset:inj_off atIndex:3];
        [enc setBuffer:eng->buf_small        offset:sn.offset atIndex:4];
        [enc setBuffer:eng->buf_hc_scratch   offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4_conc_barrier(enc);
    } else if (combine_moe) {
        [enc setComputePipelineState:fused_moe_big ? s->pso_comb_moe_norm
                                                   : (fused_moe4 ? s->pso_comb_moe_norm4 : s->pso_comb_moe_sh)];
        [enc setBuffer:eng->buf_res_hc  offset:res_off atIndex:0];
        [enc setBuffer:eng->buf_moe_out offset:cur_off atIndex:1];
        [enc setBuffer:s->buf_sh_out    offset:cur_off atIndex:2];
        [enc setBuffer:eng->buf_inject  offset:inj_off atIndex:3];
        if (fused_moe_big) {
            [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:4];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (fused_moe4) {
            [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:4];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setBytes:&uT length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        m4_conc_barrier(enc);
    } else if (fused_single4) {
        [enc setComputePipelineState:(s->dec_wide_spread && s->pso_exp_wide_comb_single_norm4) ? s->pso_exp_wide_comb_single_norm4 : s->pso_comb_single_norm4];
        [enc setBuffer:eng->buf_res_hc     offset:res_off atIndex:0];
        [enc setBuffer:s->buf_attn_out     offset:cur_off atIndex:1];
        [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:2];
        [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:3];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4_conc_barrier(enc);
    }
    if (!fused) {
        [enc setComputePipelineState:ep.pso_norm];
        [enc setBuffer:eng->buf_res_hc     offset:res_off atIndex:0];
        [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:1];
        [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:2];
        [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:3];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
        [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:6];
        [enc setBytes:&uT length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4_conc_barrier(enc);
    }

    const bool down_q41 = (sd.dtype == 3);
    const bool up_q41   = (su.dtype == 3);

    if (T == 1) {
        if (down_q41) {
            [enc setComputePipelineState:s->pso_mhc_down_q41_t1];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
            [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(260, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (s->dec_hc_head_fast > 0 && s->pso_mhc_down_t1_sg4) {
            [enc setComputePipelineState:s->pso_mhc_down_t1_sg4];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
            [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            [enc setComputePipelineState:s->pso_mhc_down_t1];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
            [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(260, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        m4_conc_barrier(enc);

        if (up_q41) {
            [enc setComputePipelineState:s->pso_mhc_up_q41_t1];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
        } else {
            [enc setComputePipelineState:s->pso_mhc_up_t1];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else if (T >= 24 && s->pso_mhc_down_nax && s->pso_mhc_up_nax) {
        const bool wide_ok = m4_kernel_rows(s, T) >= 2048 && !down_q41 && !up_q41;
        const bool wide = wide_ok && s->pso_mhc_down_wide, up_direct = wide_ok && s->pso_mhc_up_wide;
        const int hrep = m4_kernel_rows(s, T) >= 2048 ? m4_hc_rep() : 0;
        if (down_q41) {
            [enc setComputePipelineState:s->pso_mhc_down_q41_nax];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
            [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
        } else {
            [enc setComputePipelineState:wide ? s->pso_mhc_down_wide : s->pso_mhc_down_nax];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
            [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
        }
        const NSUInteger width = wide ? 96 : 64;
        [enc setThreadgroupMemoryLength:width * 64 * sizeof(float) atIndex:0];
        for (int r = 0; r < ((hrep & 2) ? 5 : 1); ++r)
        [enc dispatchThreadgroups:MTLSizeMake((uT + 63) / 64, (260 + width - 1) / width, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        if (up_q41) {
            [enc setComputePipelineState:s->pso_mhc_up_q41_nax];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
        } else {
            [enc setComputePipelineState:up_direct ? s->pso_mhc_up_wide : s->pso_mhc_up_nax];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
        }
        [enc setThreadgroupMemoryLength:up_direct ? 4096 : 16384 atIndex:0];
        for (int r = 0; r < ((hrep & 4) ? 5 : 1); ++r)
        [enc dispatchThreadgroups:MTLSizeMake((uT + 63) / 64, Q4_D / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else if (T >= ((s->m3u_opt && (!getenv("Q4H_M3U_SHORT_MMA") || atoi(getenv("Q4H_M3U_SHORT_MMA")) > 24)) ? 65 : 24) && s->pso_mhc_down_mm64x32 && s->pso_mhc_up_mm64x32) {
        if (down_q41) {
            [enc setComputePipelineState:s->pso_mhc_down_q41_mm64x32];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
            [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
        } else {
            [enc setComputePipelineState:s->pso_mhc_down_mm64x32];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
            [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
            [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
        }
        [enc setThreadgroupMemoryLength:8192 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((uT + 31) / 32, (260 + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        if (s->m3u_opt) m4_conc_barrier(enc);

        if (up_q41) {
            [enc setComputePipelineState:s->pso_mhc_up_q41_mm64x32];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
        } else {
            [enc setComputePipelineState:s->pso_mhc_up_mm64x32];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
        }
        [enc setThreadgroupMemoryLength:8192 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((uT + 31) / 32, Q4_D / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        const bool hc_vrow = T >= 2 && T <= 8 && !down_q41 && s->pso_hc_down_vrow[T];
        int rt = (T > 8) ? 2 : 1;
        int rt_idx = rt - 1;
        uint32_t rows1 = (uint32_t)(8 * rt);
        uint32_t gy = (uT + rows1 - 1) / rows1;

        static int s_mhc_t8_vec = -1;
        if (s_mhc_t8_vec < 0) {
            const char *emv = getenv("Q4H_MHC_T8_VEC");
            s_mhc_t8_vec = emv ? atoi(emv) : 0;
        }
        static int s_mhc_sk2 = -1;
        if (s_mhc_sk2 < 0) {
            const char *esk = getenv("Q4H_HC_SK2");
            s_mhc_sk2 = esk ? atoi(esk) : 0;
        }
        const bool use_sk2 = (s_mhc_sk2 > 0 && T >= 2 && T <= 8 && s_mhc_t8_vec == 0
                              && (down_q41 ? (s->pso_mhc_down_q41_sk2 != nil) : (s->pso_mhc_down_sk2 != nil))
                              && (up_q41   ? (s->pso_mhc_up_q41_sk2   != nil) : (s->pso_mhc_up_sk2   != nil)));
        if (use_sk2) {
            if (down_q41) {
                [enc setComputePipelineState:s->pso_mhc_down_q41_sk2];
                [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
                [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
                [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:3];
                [enc setBytes:&uT length:4 atIndex:4];
            } else {
                [enc setComputePipelineState:s->pso_mhc_down_sk2];
                [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
                [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
                [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
                [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:4];
                [enc setBytes:&uT length:4 atIndex:5];
            }
            [enc dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, 1, 2) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            m4_conc_barrier(enc);
            if (up_q41) {
                [enc setComputePipelineState:s->pso_mhc_up_q41_sk2];
                [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
                [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
                [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:3];
                [enc setBytes:&uT length:4 atIndex:4];
            } else {
                [enc setComputePipelineState:s->pso_mhc_up_sk2];
                [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
                [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
                [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
                [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:4];
                [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:5];
                [enc setBytes:&uT length:4 atIndex:6];
            }
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return false;
        }
        if (s_mhc_t8_vec > 0 && T >= 2 && T <= 8 && (down_q41 ? (s->pso_mhc_down_q41_t8_vec != nil) : (s->pso_mhc_down_t8_vec != nil))) {
            if (down_q41) {
                [enc setComputePipelineState:s->pso_mhc_down_q41_t8_vec];
                [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
                [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
                [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:3];
                [enc setBytes:&uT length:4 atIndex:4];
            } else {
                [enc setComputePipelineState:s->pso_mhc_down_t8_vec];
                [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
                [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
                [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
                [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:4];
                [enc setBytes:&uT length:4 atIndex:5];
            }
            [enc dispatchThreadgroups:MTLSizeMake(260, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            if (down_q41) {
                [enc setComputePipelineState:s->pso_mhc_down_q41_mma[rt_idx]];
                [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
                [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
                [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:3];
                [enc setBytes:&uT length:4 atIndex:4];
            } else {
                [enc setComputePipelineState:hc_vrow ? s->pso_hc_down_vrow[T] : s->pso_mhc_down_mma[rt_idx]];
                [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
                [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
                [enc setBuffer:eng->buf_small      offset:sd.scale_offset atIndex:2];
                [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
                [enc setBuffer:eng->buf_inject     offset:inj_off atIndex:4];
                [enc setBytes:&uT length:4 atIndex:5];
            }
            if (hc_vrow) [enc dispatchThreadgroups:MTLSizeMake(130, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            else [enc dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 16, 1)];
        }
        m4_conc_barrier(enc);

        if (up_q41) {
            [enc setComputePipelineState:s->pso_mhc_up_q41_mma[rt_idx]];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return false;
        } else {
            const bool write_f16 = (want_cur_f16 && rt_idx == 0 && cur_off == 0 &&
                                    s->pso_mhc_up_mma_f16 != nil && eng->buf_cur_f16 != nil);
            [enc setComputePipelineState:(write_f16 ? s->pso_mhc_up_mma_f16 : s->pso_mhc_up_mma[rt_idx])];
            [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
            [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
            [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
            [enc setBuffer:eng->buf_small      offset:su.scale_offset atIndex:3];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            if (write_f16) [enc setBuffer:eng->buf_cur_f16 offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return write_f16;
        }
    }
    return false;
}

static inline void m4_encode_router(
        q4h_engine_t *eng,
        id<MTLComputeCommandEncoder> enc,
        int il, int T,
        int t_off = 0, id<MTLBuffer> probe = nil) {
    const auto &sr = eng->layer_sm[il].router;
    const auto &ep = g_extra_psos.at(eng);
    uint32_t uT = (uint32_t)T;
    size_t cur_off = (size_t)t_off * Q4_D     * sizeof(float);
    size_t id_off  = (size_t)t_off * Q4_TOP_K * sizeof(int32_t);
    size_t wt_off  = (size_t)t_off * Q4_TOP_K * sizeof(float);

    const bool is_f16 = (sr.dtype == 1);
    auto *s = (q4_m4_state *)eng->m4_state;
    if (id<MTLComputePipelineState> fused = (!probe && s && T >= 256) ? (is_f16 ? s->pso_pf_router_exact_f16 : s->pso_pf_router_exact_f32) : nil) {
        [enc setComputePipelineState:fused];
        [enc setBuffer:eng->buf_cur_f32 offset:cur_off   atIndex:0];
        [enc setBuffer:eng->buf_small   offset:sr.offset atIndex:1];
        [enc setBuffer:eng->buf_r_ids   offset:id_off    atIndex:2];
        [enc setBuffer:eng->buf_r_wts   offset:wt_off    atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc setThreadgroupMemoryLength:16384 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, (uT + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    static const int router_i8_min_T = [] { const char *e = getenv("Q4H_I8_MIN_T"); return e ? std::max(256, atoi(e)) : 2048; }();
    if (m4_kernel_rows(s, T) >= router_i8_min_T && s && s->pso_pf_router && (is_f16 || (s->pso_m3u_dense_x2h && m4_i8_reserve(eng->dev, s->buf_i8_w, 256 * Q4_D * sizeof(uint16_t))))) {
        if (!is_f16) {   // FP32 router weights: round to FP16 first
            const uint32_t n4 = 256 * Q4_D / 4;
            [enc setComputePipelineState:s->pso_m3u_dense_x2h];
            [enc setBuffer:eng->buf_small offset:sr.offset atIndex:0]; [enc setBuffer:s->buf_i8_w offset:0 atIndex:1]; [enc setBytes:&n4 length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; m4_conc_barrier(enc);
        }
        [enc setComputePipelineState:s->pso_pf_router];
        [enc setBuffer:eng->buf_cur_f32       offset:cur_off atIndex:0];
        [enc setBuffer:(is_f16 ? eng->buf_small : s->buf_i8_w) offset:(is_f16 ? sr.offset : 0) atIndex:1];
        [enc setBuffer:eng->buf_router_logits offset:0 atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(4, (uT + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (T >= 16) {
        [enc setComputePipelineState:(is_f16 ? ep.pso_router_mma_f16 : ep.pso_router_mma)];
        [enc setBuffer:eng->buf_cur_f32       offset:cur_off atIndex:0];
        [enc setBuffer:eng->buf_small         offset:sr.offset atIndex:1];
        [enc setBuffer:eng->buf_router_logits offset:0 atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256 / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:(is_f16 ? ep.pso_router_vec_f16 : ep.pso_router_vec)];
        [enc setBuffer:eng->buf_cur_f32       offset:cur_off atIndex:0];
        [enc setBuffer:eng->buf_small         offset:sr.offset atIndex:1];
        [enc setBuffer:(probe ? probe : eng->buf_router_logits) offset:0 atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (probe) return;
    }
    m4_conc_barrier(enc);
    [enc setComputePipelineState:ep.pso_router_topk];
    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:0];
    [enc setBuffer:eng->buf_r_ids         offset:id_off atIndex:1];
    [enc setBuffer:eng->buf_r_wts         offset:wt_off atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static inline void m4_encode_next_route(q4h_engine_t *eng, q4_m4_state *s,
                                       id<MTLComputeCommandEncoder> enc, int il, int T) {
#if Q4H_ROUTE_TRACE
    const int trace_target = il + s->route_trace.distance;
    if (s->route_trace.forecast && il >= 0 && trace_target < 40 && T >= 1 && T <= s->route_trace.max_rows) {
        m4_encode_hc_mix(eng, s, enc, trace_target, true, T);
        m4_encode_router(eng, enc, trace_target, T, 0, s->route_trace.forecast);
    }
#endif
    auto &next = s->next_route;
    if (!next.logits || unsigned(il) >= 39 || T < 1 || T > M4_MAX_VERIFY_T) return;
    if (s->next_reads && s->next_reads->preempt && s->next_reads->preempt->adaptive_enabled &&
        !s->next_reads->preempt->adaptive_active) {
        ++s->next_reads->preempt->adaptive_skipped;
        return;
    }
    const int target = il + (s->next_reads ? s->next_reads->distance() : 1);
    if (target >= 40) return;
    // Project the current post-attention residual through the target layer's
    // FFN normalization, mHC and router. The actual FFN immediately replaces
    // the scratch and injection coefficients before anything consumes them.
    m4_encode_hc_mix(eng, s, enc, target, true, T);
    m4_encode_router(eng, enc, target, T, 0, next.logits);
    next.layer = target;
    ++next.passes;
}


// ============================================================================
// Apple A18 Pro (MacBook Neo) Heterogeneous CPU AMX (Accelerate cblas_sgemm) Helpers
// Runs at 1.69 TFLOPS FP32 CONCURRENTLY with 5-core Apple9 GPU + H17 ANE!
// Zero persistent RAM: all scratch buffers are freed in q4h_m4_hybrid_prefill_end.
// ============================================================================
static inline void m4_dequant_q8_0_to_f32(const uint8_t *src, float *dst, int N, int K) {
    const int nb = K / 32;
    const size_t row_bytes = (size_t)nb * 34;
    for (int r = 0; r < N; ++r) {
        const uint8_t *rp = src + (size_t)r * row_bytes;
        float *out = dst + (size_t)r * K;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *bp = rp + b * 34;
            const float d = fp16_to_f32(*(const uint16_t *)bp);
            const int8_t *qs = (const int8_t *)(bp + 2);
            float *ob = out + b * 32;
            float32x4_t vd = vdupq_n_f32(d);
            for (int i = 0; i < 32; i += 16) {
                int8x16_t q8 = vld1q_s8(qs + i);
                int16x8_t lo = vmovl_s8(vget_low_s8(q8));
                int16x8_t hi = vmovl_s8(vget_high_s8(q8));
                vst1q_f32(ob + i +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vd));
                vst1q_f32(ob + i +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vd));
                vst1q_f32(ob + i +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vd));
                vst1q_f32(ob + i + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vd));
            }
        }
    }
}

static inline void m4_dequant_bf16_to_f32(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t b = vld1q_u16(src + i);
        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(b)), 16);
        uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(b)), 16);
        vst1q_f32(dst + i + 0, vreinterpretq_f32_u32(lo));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(hi));
    }
    for (; i < n; ++i) {
        uint32_t u = (uint32_t)src[i] << 16;
        memcpy(&dst[i], &u, 4);
    }
}

static inline void m4_amx_shexp_wait(q4_m4_state *s) {
    if (s->amx_shexp_pending && s->amx_grp) {
        dispatch_group_wait(s->amx_grp, DISPATCH_TIME_FOREVER);
        s->amx_shexp_pending = false;
    }
}

static inline bool m4_can_amx_shexp(const q4_m4_state *s, int il, int T) {
    if (!s->a18_amx || !s->amx_q || !s->amx_grp || T < 32 || il < 0 || il >= 40) return false;
    const auto &L = s->layers[il];
    return L.sh_gate.type == Q4_TYPE_Q8_0 && L.sh_up.type == Q4_TYPE_Q8_0 &&
           L.sh_down.type == Q4_TYPE_Q8_0 && L.sh_gate_inp.type == Q4_TYPE_F32 &&
           s->dense_bufs[L.sh_gate.buf_idx].contents != nullptr &&
           s->dense_bufs[L.sh_up.buf_idx].contents   != nullptr &&
           s->dense_bufs[L.sh_down.buf_idx].contents != nullptr &&
           s->dense_bufs[L.sh_gate_inp.buf_idx].contents != nullptr;
}

static inline void m4_amx_shexp_launch(q4h_engine_t *eng, q4_m4_state *s, int il, int T, int t_off = 0) {
    m4_amx_shexp_wait(s);
    const auto &L = s->layers[il];
    const uint8_t *w_gate = (const uint8_t *)s->dense_bufs[L.sh_gate.buf_idx].contents + L.sh_gate.off;
    const uint8_t *w_up   = (const uint8_t *)s->dense_bufs[L.sh_up.buf_idx].contents   + L.sh_up.off;
    const uint8_t *w_down = (const uint8_t *)s->dense_bufs[L.sh_down.buf_idx].contents + L.sh_down.off;
    const float   *w_ginp = (const float   *)((const uint8_t *)s->dense_bufs[L.sh_gate_inp.buf_idx].contents + L.sh_gate_inp.off);
    const float   *cur    = (const float   *)eng->buf_cur_f32.contents + (size_t)t_off * Q4_D;
    float         *sh_out = (float         *)s->buf_sh_out.contents    + (size_t)t_off * Q4_D;
    if (s->amx_w_f32.size() < (size_t)Q4_D * Q4_FF) s->amx_w_f32.resize((size_t)Q4_D * Q4_FF);
    if (s->amx_sh_g.size()  < (size_t)T * Q4_FF)    s->amx_sh_g.resize((size_t)T * Q4_FF);
    if (s->amx_sh_u.size()  < (size_t)T * Q4_FF)    s->amx_sh_u.resize((size_t)T * Q4_FF);
    float *wbuf = s->amx_w_f32.data();
    float *gbuf = s->amx_sh_g.data();
    float *ubuf = s->amx_sh_u.data();
    s->amx_shexp_pending = true;
    dispatch_group_async(s->amx_grp, s->amx_q, ^{
        double t0 = CFAbsoluteTimeGetCurrent();
        m4_dequant_q8_0_to_f32(w_gate, wbuf, Q4_FF, Q4_D);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, Q4_FF, Q4_D, 1.0f, cur, Q4_D, wbuf, Q4_D, 0.0f, gbuf, Q4_FF);
        m4_dequant_q8_0_to_f32(w_up, wbuf, Q4_FF, Q4_D);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, Q4_FF, Q4_D, 1.0f, cur, Q4_D, wbuf, Q4_D, 0.0f, ubuf, Q4_FF);
        const size_t n_act = (size_t)T * Q4_FF;
        for (size_t i = 0; i < n_act; ++i) {
            float g = gbuf[i];
            gbuf[i] = (g / (1.0f + expf(-g))) * ubuf[i];
        }
        m4_dequant_q8_0_to_f32(w_down, wbuf, Q4_D, Q4_FF);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, Q4_D, Q4_FF, 1.0f, gbuf, Q4_FF, wbuf, Q4_FF, 0.0f, sh_out, Q4_D);
        for (int t = 0; t < T; ++t) {
            float dot = 0.0f;
            vDSP_dotpr(cur + (size_t)t * Q4_D, 1, w_ginp, 1, &dot, Q4_D);
            float sc = 1.0f / (1.0f + expf(-dot));
            vDSP_vsmul(sh_out + (size_t)t * Q4_D, 1, &sc, sh_out + (size_t)t * Q4_D, 1, Q4_D);
        }
        s->amx_shexp_ms += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
        s->amx_shexp_calls++;
    });
}

static inline void m4_amx_qsa_kv(q4h_engine_t *eng, q4_m4_state *s, const M4LayerWeights &L, int T, id<MTLCommandBuffer> prefix_cb) {
    m4_amx_shexp_wait(s);
    if (s->amx_w_f32.size() < (size_t)512 * Q4_D) s->amx_w_f32.resize((size_t)512 * Q4_D);
    float *wbuf = s->amx_w_f32.data();
    const uint16_t *wk = (const uint16_t *)((const uint8_t *)s->dense_bufs[L.attn_k.buf_idx].contents + L.attn_k.off);
    const uint16_t *wv = (const uint16_t *)((const uint8_t *)s->dense_bufs[L.attn_v.buf_idx].contents + L.attn_v.off);
    // Pre-dequant K weight while GPU finishes prefix_cb
    m4_dequant_bf16_to_f32(wk, wbuf, (size_t)512 * Q4_D);
    if (prefix_cb) [prefix_cb waitUntilCompleted];
    double t0 = CFAbsoluteTimeGetCurrent();
    const float *cur = (const float *)eng->buf_cur_f32.contents;
    float *k_out = (float *)s->buf_k_in.contents;
    float *v_out = (float *)s->buf_v_in.contents;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, 512, Q4_D, 1.0f, cur, Q4_D, wbuf, Q4_D, 0.0f, k_out, 512);
    m4_dequant_bf16_to_f32(wv, wbuf, (size_t)512 * Q4_D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, 512, Q4_D, 1.0f, cur, Q4_D, wbuf, Q4_D, 0.0f, v_out, 512);
    s->amx_qsa_kv_ms += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    s->amx_qsa_kv_calls++;
}

static inline void m4_encode_shexp_cb(
        q4h_engine_t *eng,
        q4_m4_state *s,
        id<MTLCommandBuffer> cb,
        id<MTLComputeCommandEncoder> __strong &enc,
        int il, int T,
        int t_off = 0) {
    const auto &L = s->layers[il];
    size_t cur_off = (size_t)t_off * Q4_D * sizeof(float);
#if !TARGET_OS_IPHONE
    if (cb && s->m3u_mps_dense && T >= 65 && s->pso_m3u_shexp_swiglu && s->pso_m3u_dense_x2h &&
        L.sh_gate.type == L.sh_up.type && (L.sh_gate.type == Q4_TYPE_F16 || s->pso_m3u_deq_f16[L.sh_gate.type])) {
        const size_t x_bytes = (size_t)T * Q4_D * sizeof(uint16_t);
        const size_t w_bytes = (size_t)(2 * Q4_FF) * Q4_D * sizeof(uint16_t);
        if (!s->buf_m3u_x_f16 || s->buf_m3u_x_f16.length < x_bytes)
            s->buf_m3u_x_f16 = m4_alloc_metal_buf_no2g(eng->dev, x_bytes, MTLResourceStorageModePrivate);
        if (!s->buf_m3u_w_f16 || s->buf_m3u_w_f16.length < w_bytes)
            s->buf_m3u_w_f16 = m4_alloc_metal_buf_no2g(eng->dev, w_bytes, MTLResourceStorageModePrivate);
        if (s->buf_m3u_x_f16 && s->buf_m3u_w_f16) {
            const uint32_t uT = (uint32_t)T;
            const uint32_t n4 = (uint32_t)(((size_t)T * Q4_D) >> 2);
            [enc setComputePipelineState:s->pso_m3u_dense_x2h];
            [enc setBuffer:eng->buf_cur_f32 offset:cur_off atIndex:0];
            [enc setBuffer:s->buf_m3u_x_f16 offset:0       atIndex:1];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            const int qt = L.sh_gate.type;
            const uint32_t rbytes = (uint32_t)q4_row_size(qt, Q4_D);
            const size_t half_w = (size_t)Q4_FF * Q4_D * sizeof(uint16_t);
            if (qt != Q4_TYPE_F16) {
                DenseMMArgsHost ag = { L.sh_gate.off, Q4_D, Q4_FF, uT, 1.0f, 0u, rbytes };
                [enc setComputePipelineState:s->pso_m3u_deq_f16[qt]];
                [enc setBuffer:s->dense_bufs[L.sh_gate.buf_idx] offset:0 atIndex:0];
                [enc setBuffer:s->buf_m3u_w_f16                 offset:0 atIndex:1];
                [enc setBytes:&ag length:sizeof(ag) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(Q4_D >> 4, Q4_FF, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                DenseMMArgsHost au = { L.sh_up.off, Q4_D, Q4_FF, uT, 1.0f, 0u, rbytes };
                [enc setBuffer:s->dense_bufs[L.sh_up.buf_idx] offset:0      atIndex:0];
                [enc setBuffer:s->buf_m3u_w_f16               offset:half_w atIndex:1];
                [enc setBytes:&au length:sizeof(au) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(Q4_D >> 4, Q4_FF, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            } else {
                const uint32_t nw4 = (uint32_t)(half_w / 8);
                [enc setComputePipelineState:s->pso_m3u_dense_x2h];
                (void)nw4; // sh_gate/sh_up are quantized in Qwen4-35B-A3B
            }
            if (qt != Q4_TYPE_F16) {
                [enc endEncoding];
                if (!s->m3u_mps_cache) s->m3u_mps_cache = [NSMutableDictionary new];
                NSString *skey = [NSString stringWithFormat:@"sh_gu_f16:%d", T];
                MPSMatrixMultiplication *smm = s->m3u_mps_cache[skey];
                if (!smm) {
                    smm = [[MPSMatrixMultiplication alloc] initWithDevice:eng->dev
                                                            transposeLeft:NO
                                                           transposeRight:YES
                                                               resultRows:(NSUInteger)T
                                                            resultColumns:(NSUInteger)(2 * Q4_FF)
                                                          interiorColumns:(NSUInteger)Q4_D
                                                                    alpha:1.0
                                                                     beta:0.0];
                    s->m3u_mps_cache[skey] = smm;
                }
                MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)T
                                                                                columns:Q4_D
                                                                               rowBytes:Q4_D * 2
                                                                               dataType:MPSDataTypeFloat16];
                MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:(2 * Q4_FF)
                                                                                columns:Q4_D
                                                                               rowBytes:Q4_D * 2
                                                                               dataType:MPSDataTypeFloat16];
                MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)T
                                                                                columns:(2 * Q4_FF)
                                                                               rowBytes:(2 * Q4_FF) * 2
                                                                               dataType:MPSDataTypeFloat16];
                MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:s->buf_m3u_x_f16 offset:0 descriptor:dA];
                MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:s->buf_m3u_w_f16 offset:0 descriptor:dB];
                MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:s->buf_sh_g      offset:0 descriptor:dC];
                [smm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];

                enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:s->pso_m3u_shexp_swiglu];
                [enc setBuffer:s->buf_sh_g      offset:0 atIndex:0];
                [enc setBuffer:s->buf_m3u_x_f16 offset:0 atIndex:1];
                [enc setBytes:&uT length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(Q4_FF / 4, uT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, cur_off, T, 0, 1.0f, /*reuse_x_f16=*/true);

                if (s->pf_shexp_gate_fast >= 1 && T >= 16 && s->pso_shexp_gate_tiled) {
                    [enc setComputePipelineState:s->pso_shexp_gate_tiled];
                    [enc setBuffer:eng->buf_cur_f32                     offset:cur_off atIndex:0];
                    [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                    [enc setBuffer:s->buf_sh_out                        offset:cur_off atIndex:2];
                    [enc setBytes:&uT length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, (uT + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:s->pso_shexp_gate];
                    [enc setBuffer:eng->buf_cur_f32                     offset:cur_off atIndex:0];
                    [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                    [enc setBuffer:s->buf_sh_out                        offset:cur_off atIndex:2];
                    [enc setBytes:&uT length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                return;
            }
        }
    }
#endif
    static const int sh_i8_min_T = [] { const char *e = getenv("Q4H_I8_MIN_T"); return e ? std::max(256, atoi(e)) : 2048; }();
    if (s->pf_shexp_gate_fast >= 2 && m4_kernel_rows(s, T) >= sh_i8_min_T &&
        s->pso_i8_dense && s->pso_i8_quant && s->pso_i8_quant_sh_gate &&
        s->pso_sh_swiglu_i8_quant && s->pso_i8_dense_db_rowscale &&
        L.sh_gate.type < 32 && s->pso_i8_deq[L.sh_gate.type] &&
        L.sh_up.type   < 32 && s->pso_i8_deq[L.sh_up.type] &&
        L.sh_down.type < 32 && s->pso_i8_deq[L.sh_down.type] &&
        L.sh_gate_inp.type == Q4_TYPE_F32 &&
        s->buf_sh_act && s->buf_sh_act.length >= (size_t)T * sizeof(float)) {
        const uint32_t uT = (uint32_t)T;
        const size_t xb_in = (size_t)T * Q4_D;
        const size_t wb_gu = (size_t)Q4_FF * Q4_D;
        const size_t xb_ff = (size_t)T * Q4_FF;
        const size_t wb_dn = (size_t)Q4_D * Q4_FF;
        if (m4_i8_reserve(eng->dev, s->buf_i8_x, xb_in + xb_in / 32) &&
            m4_i8_reserve(eng->dev, s->buf_i8_w, std::max(wb_gu + wb_gu / 32, wb_dn + wb_dn / 32))) {
            [enc setComputePipelineState:s->pso_i8_quant_sh_gate];
            [enc setBuffer:eng->buf_cur_f32                     offset:cur_off           atIndex:0];
            [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
            [enc setBuffer:s->buf_i8_x                          offset:0                 atIndex:2];
            [enc setBuffer:s->buf_i8_x                          offset:xb_in             atIndex:3];
            [enc setBuffer:s->buf_sh_act                        offset:0                 atIndex:4];
            [enc setBytes:&uT length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, (uT + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            s->x_i8_ok = true;

            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.sh_gate, eng->buf_cur_f32, cur_off, s->buf_sh_g, 0, T, 0, 1.0f, true);
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.sh_up,   eng->buf_cur_f32, cur_off, s->buf_sh_u, 0, T, 0, 1.0f, true);

            [enc setComputePipelineState:s->pso_sh_swiglu_i8_quant];
            [enc setBuffer:s->buf_sh_g offset:0     atIndex:0];
            [enc setBuffer:s->buf_sh_u offset:0     atIndex:1];
            [enc setBuffer:s->buf_i8_x offset:0     atIndex:2];
            [enc setBuffer:s->buf_i8_x offset:xb_ff atIndex:3];
            [enc setBytes:&uT length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, uT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            DenseMMArgsHost ad = { L.sh_down.off, Q4_FF, Q4_D, uT, 1.0f, 0u, (uint32_t)q4_row_size(L.sh_down.type, Q4_FF) };
            [enc setComputePipelineState:s->pso_i8_deq[L.sh_down.type]];
            [enc setBuffer:s->dense_bufs[L.sh_down.buf_idx] offset:0 atIndex:0];
            [enc setBuffer:s->buf_i8_w offset:0     atIndex:1];
            [enc setBytes:&ad length:sizeof(ad) atIndex:2];
            [enc setBuffer:s->buf_i8_w offset:wb_dn atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 512, (Q4_D + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            m4_conc_barrier(enc);

            const uint32_t rt = (uT + 63u) / 64u, walk = 16u;
            const uint32_t g_args[4] = { Q4_FF, Q4_D, uT, walk };
            [enc setComputePipelineState:s->pso_i8_dense_db_rowscale];
            [enc setBuffer:s->buf_i8_x   offset:0       atIndex:0];
            [enc setBuffer:s->buf_i8_w   offset:0       atIndex:1];
            [enc setBuffer:s->buf_i8_x   offset:xb_ff   atIndex:2];
            [enc setBuffer:s->buf_i8_w   offset:wb_dn   atIndex:3];
            [enc setBuffer:s->buf_sh_out offset:cur_off atIndex:4];
            [enc setBytes:g_args length:sizeof(g_args) atIndex:5];
            [enc setBuffer:s->buf_sh_act offset:0       atIndex:6];
            [enc setThreadgroupMemoryLength:16384 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(walk, (rt + walk - 1u) / walk * (Q4_D / 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            m4_conc_barrier(enc);
            s->x_i8_ok = false;
            return;
        }
    }
    m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.sh_gate, eng->buf_cur_f32, cur_off, s->buf_sh_g, 0, T, 0, 1.0f, false);
    m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.sh_up,   eng->buf_cur_f32, cur_off, s->buf_sh_u, 0, T, 0, 1.0f, true);

    uint32_t uN = (uint32_t)(T * Q4_FF);
    [enc setComputePipelineState:s->pso_shexp_swiglu];
    [enc setBuffer:s->buf_sh_g   offset:0 atIndex:0];
    [enc setBuffer:s->buf_sh_u   offset:0 atIndex:1];
    [enc setBuffer:s->buf_sh_act offset:0 atIndex:2];
    [enc setBytes:&uN length:4 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(uN, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, cur_off, T, 0, 1.0f, false);

    uint32_t uT = (uint32_t)T;
    if (s->pf_shexp_gate_fast >= 1 && T >= 16 && s->pso_shexp_gate_tiled) {
        [enc setComputePipelineState:s->pso_shexp_gate_tiled];
        [enc setBuffer:eng->buf_cur_f32                   offset:cur_off atIndex:0];
        [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
        [enc setBuffer:s->buf_sh_out                      offset:cur_off atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, (uT + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:s->pso_shexp_gate];
        [enc setBuffer:eng->buf_cur_f32                   offset:cur_off atIndex:0];
        [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
        [enc setBuffer:s->buf_sh_out                      offset:cur_off atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static inline void m4_encode_shexp(
        q4h_engine_t *eng,
        q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, int T,
        int t_off = 0) {
    m4_encode_shexp_cb(eng, s, nil, enc, il, T, t_off);
}

// The physical layout does not change when the cache replaces an expert.
// Only the GPU address in the selected slot is read by the shader.
static id<MTLBuffer> m4_expert_window(q4h_engine_t *eng, q4_m4_state *s, int il, int w) {
    if (il < 0 || il >= 40) return nil;
    const auto &L = eng->layers[il];
    const int width = s->decode_window_slots, slots = eng->layer_lru[il].n_slots;
    if (width <= 0 || slots <= 0 || slots > Q4_N_EXP || w < 0 ||
        w >= (slots + width - 1) / width || !eng->slru_mem || !L.slot_bytes ||
        L.slab_byte_off >= eng->slru_bytes ||
        L.slot_bytes > (eng->slru_bytes - L.slab_byte_off) / slots) return nil;
    auto &views = s->decode_windows[il];
    if (views.empty()) views.resize((slots + width - 1) / width);
    if (size_t(w) >= views.size()) return nil;
    if (!views[w]) {
        constexpr size_t mask = 16383;
        const int last = std::min(slots, (w + 1) * width);
        const size_t begin = (L.slab_byte_off + w * width * L.slot_bytes) & ~mask;
        const size_t end = (L.slab_byte_off + last * L.slot_bytes + mask) & ~mask;
        if (end <= begin || end > eng->slru_bytes) return nil;
        views[w] = [eng->dev newBufferWithBytesNoCopy:(uint8_t *)eng->slru_mem + begin
                              length:end - begin options:MTLResourceStorageModeShared deallocator:nil];
    }
    return views[w];
}

// The regular router still supplies all IDs, weights and addresses. The
// early declarations only ask Metal for read access to selected cache views.
// These views do not pin LRU slots or influence eviction and admission.
static void m4_declare_next_hits(q4h_engine_t *eng, q4_m4_state *s,
                                 id<MTLComputeCommandEncoder> enc, int il, int rows) {
    auto &next = s->next_route;
    if (!next.logits || s->next_reads || unsigned(il) >= 39 || next.layer != il + 1) return;
    const auto begin = CFAbsoluteTimeGetCurrent();
    const int target = next.layer;
    next.layer = -1;
    const auto &cache = eng->layer_lru[target];
    next.select((const float *)next.logits.contents, rows, cache, s->pf_seeded_slots[target], .125f);
    __unsafe_unretained id<MTLResource> views[M4NextRoute::max_count];
    int n = 0;
    for (int j = 0; j < next.count; ++j) {
        const auto c = next.choices[j];
        auto view = m4_expert_window(eng, s, target, cache.slot_of[c.id]);
        if (!view) { ++next.failures; continue; }
        next.bytes += view.length;
        next.choices[n] = c;
        views[n++] = view;
    }
    next.count = n;
    if (n) {
        [enc useResources:views count:n usage:MTLResourceUsageRead];
        next.queued = target;
        next.requested += n;
        ++next.batches;
    }
    next.ms += (CFAbsoluteTimeGetCurrent() - begin) * 1000;
}

// Build the slot table only after ClassLRU has pinned its hits and assigned
// every miss. Views cover physical slots, so a replacement reuses the mapping.
// Each slice declares only its own windows. setBytes snapshots the table
// before the CPU can start routing another layer.
static bool m4_bind_active_slots(q4h_engine_t *eng, id<MTLComputeCommandEncoder> enc,
                                 int il, id<MTLBuffer> slab, const int32_t *slots,
                                 uint32_t count, MoeArgsHost &args) {
    auto *s = (q4_m4_state *)eng->m4_state;
    constexpr int limit = M4_MAX_VERIFY_T * Q4_TOP_K;
    if (!s || s->decode_window_slots <= 0 || !args.T || args.T > M4_MAX_VERIFY_T ||
        il < 0 || il >= 40 || eng->all_experts_resident || !slab) return false;
    if (slab != eng->buf_slru && !(slab == nil && s->decode_layer_views)) {
        if (!s->has_tail(il) || slab != s->tail_planes[il - 38].buf) return false;
        return s->tail_planes[il - 38].bind(eng->dev, enc, eng->layers[il], slots, count, args);
    }
    ++s->window_attempts;
    if (!eng->slru_mem || !slots || !count || count > limit) return false;
    const auto &L = eng->layers[il];
    const auto &lru = eng->layer_lru[il];
    if (lru.n_slots > Q4_N_EXP || args.slot_bytes != L.slot_bytes ||
        args.slab_off != L.slab_byte_off) return false;
    const int width = s->decode_window_slots;
    __unsafe_unretained id<MTLResource> resources[limit];
    uint64_t addresses[Q4_N_EXP] = {};
    bool seen[Q4_N_EXP] = {};
    int used = 0;
    size_t bytes = 0;
    constexpr size_t mask = 16383;
    for (uint32_t i = 0; i < count; ++i) {
        const int slot = slots[i];
        if (slot < 0 || slot >= lru.n_filled || slot >= lru.n_slots) return false;
        if (addresses[slot]) continue;
        const int w = slot / width;
        const size_t base = (L.slab_byte_off + (w * width) * L.slot_bytes) & ~mask;
        id<MTLBuffer> view = m4_expert_window(eng, s, il, w);
        const uint64_t gpu = view.gpuAddress;
        if (!gpu) return false;
        addresses[slot] = gpu + (L.slab_byte_off + slot * L.slot_bytes - base);
        if (!seen[w]) {
            seen[w] = true;
            if (s->hot_slots) {
                ++s->slot_references;
                const int first = s->rank_seed_evictions ? s->pf_seeded_slots[il] - s->hot_slots : 0;
                if (il < s->hot_layers && w >= first && w < first + s->hot_slots) ++s->hot_references;
            }
            resources[used++] = view;
            bytes += view.length;
        }
    }
    [enc useResources:resources count:used usage:MTLResourceUsageRead];
    [enc setBytes:addresses length:sizeof(addresses) atIndex:0];
    args.slot_bytes = 0;
    ++s->window_slices;
    s->window_buffers += used;
    s->window_bytes += bytes;
    return true;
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
        size_t out_off = 0,
        size_t down_stride = 0) {
    const auto &L = eng->layers[il];
    if (n_grp > 0) {
        MoeArgsHost a = args;
        a.n_active = n_grp;
        size_t s_off = (size_t)grp_start * sizeof(int32_t);
        size_t o_off = (size_t)grp_start * sizeof(uint32_t);

        [enc setComputePipelineState:(use_grp8 ? eng->pso_moe_gu_grp8[L.gate_type] : eng->pso_moe_gu_grp[L.gate_type])];
        if (!m4_bind_active_slots(eng, enc, il, slab_buf,
                                  (const int32_t *)eng->buf_moe_grp_slots.contents + grp_start,
                                  n_grp, a))
            [enc setBuffer:slab_buf offset:0 atIndex:0];
        [enc setBuffer:eng->buf_cur_f32       offset:cur_off atIndex:1];
        [enc setBuffer:eng->buf_moe_grp_slots offset:s_off   atIndex:2];
        [enc setBuffer:eng->buf_moe_grp_offs  offset:o_off   atIndex:3];
        [enc setBuffer:eng->buf_moe_grp_tk    offset:0       atIndex:4];
        [enc setBuffer:eng->buf_moe_act       offset:0       atIndex:5];
        [enc setBytes:&a length:sizeof(a) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, (NSUInteger)n_grp, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:(use_grp8 ? eng->pso_moe_down_grp8[L.down_type] : eng->pso_moe_down_grp[L.down_type])];
        if (down_stride && a.slot_bytes) a.slot_bytes = down_stride;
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
        bool use_grouped, bool use_grp8, size_t down_stride = 0) {
    const auto &L = eng->layers[il];
    if (use_grouped) {
        m4_encode_moe_grouped_slice(eng, enc, il, T, slab_buf, args, 0, args.n_active, use_grp8, true,
                                    0, 0, 0, down_stride);
    } else {
        [enc setComputePipelineState:eng->pso_moe_gu[L.gate_type]];
        MoeArgsHost a = args;
        if (eng->all_experts_resident || eng->mmap_direct_experts ||
            !m4_bind_active_slots(eng, enc, il, slab_buf,
                                  (const int32_t *)ids_buf.contents, T * Q4_TOP_K, a))
            [enc setBuffer:slab_buf offset:0 atIndex:0];
        [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
        [enc setBuffer:ids_buf          offset:0 atIndex:2];
        [enc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, (NSUInteger)T)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:eng->pso_moe_down[L.down_type]];
        if (down_stride && a.slot_bytes) a.slot_bytes = down_stride;
        [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
        [enc setBuffer:ids_buf          offset:0 atIndex:2];
        [enc setBuffer:eng->buf_r_wts   offset:0 atIndex:3];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4];
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1)
            threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
    }
}

// The engine retains these buffers until the layer boundary. Read only
// available timestamps after the regular wait, without another fence.
static void m4_profile_wait_prefix(q4h_engine *eng, id<MTLCommandBuffer> cb, double start, double end) {
    auto *s = static_cast<q4_m4_state *>(eng->m4_state);
    if (!s) return;
    auto &trace = eng->verify_timing;
    using Interval = Q4HVerifyTiming::Interval;
    auto prior = [&](id<MTLCommandBuffer> earlier) -> Interval {
        if (!earlier || earlier == cb) return {};
        ++trace.prior_total;
        if (earlier.status != MTLCommandBufferStatusCompleted) return {};
        Interval gpu{earlier.GPUStartTime, earlier.GPUEndTime};
        trace.prior_valid += gpu.valid();
        return gpu;
    };
    Interval kernel{cb.kernelStartTime, cb.kernelEndTime};
    trace.kernel_valid += kernel.valid();
    const auto hit = prior(s->pending_shexp_cb), tail = prior(s->pending_moe_cb);
    trace.prefix({start, end}, hit, tail, kernel);
    if (s->next_reads && s->next_reads->hit_pages && hit.valid() && (!tail.valid() || hit.left <= tail.left)) {
        auto cb_hit = s->pending_shexp_cb;
        if (auto *sample = s->next_reads->hit_pages->pending)
            sample->attribute({start, std::min(end, hit.left)}, kernel, {cb_hit.kernelStartTime, cb_hit.kernelEndTime});
    }
}

static void m4_collect_pending_gpu_times(q4_m4_state *s) {
    m4_amx_shexp_wait(s);
    if (s->pf_routed_cb) {
        if (s->pf_routed_cb.GPUEndTime > s->pf_routed_cb.GPUStartTime)
            s->stats.ms_moe_gpu += (s->pf_routed_cb.GPUEndTime - s->pf_routed_cb.GPUStartTime) * 1000.0, s->site_ms[0] += (s->pf_routed_cb.GPUEndTime - s->pf_routed_cb.GPUStartTime) * 1000.0;
        s->pf_routed_cb = nil;
    }
    if (s->pending_shexp_cb) {
        if (s->next_reads && s->next_reads->hit_pages)
            s->next_reads->hit_pages->collect(s->pending_shexp_cb);
        if (s->pending_shexp_cb.GPUEndTime > s->pending_shexp_cb.GPUStartTime) {
            s->stats.ms_shexp += (s->pending_shexp_cb.GPUEndTime - s->pending_shexp_cb.GPUStartTime) * 1000.0;
        }
        s->pending_shexp_cb = nil;
    }
    if (s->pending_moe_cb) {
        if (s->pending_moe_cb.GPUEndTime > s->pending_moe_cb.GPUStartTime) {
            s->stats.ms_moe_gpu += (s->pending_moe_cb.GPUEndTime - s->pending_moe_cb.GPUStartTime) * 1000.0; s->site_ms[1] += (s->pending_moe_cb.GPUEndTime - s->pending_moe_cb.GPUStartTime) * 1000.0;
        }
        s->pending_moe_cb = nil;
    }
}

// Build one complete tile in expert order. Packed and original NAX
// kernels consume the same permutation but accept different group sizes.
struct M4PrefillRoutes {
    uint32_t groups;
    bool packed;
};

static M4PrefillRoutes m4_group_prefill_routes(q4h_engine_t *eng, q4_m4_state *s,
                                               int il, const int32_t *routes, int T, int t_off = 0) {
    if (s->pf_passage) s->pf_passage->record(il, t_off, routes, T);
    const auto &L = eng->layers[il];
    static const int pack_min = [] {   // smallest tile that uses 64-route packed groups
        const char *e = getenv("Q4H_MOE_PACK_MIN");
        return e ? std::max(256, atoi(e)) : 2048;
    }();
    const bool packed = T >= pack_min && !s->wf_active && eng->has_nax && eng->pso_moe_pack &&
        eng->pso_moe_gu_packed[L.gate_type] && eng->pso_moe_down_packed[L.down_type] &&
        s->buf_conv_out.length >= (size_t)T * Q4_TOP_K * Q4_D * sizeof(uint16_t);
    static bool told = false;
    if (!told && T >= 2048 && getenv("Q4H_MOE_PACKED")) {
        told = true;
        printf("[q4h_m4] packed MoE check: packed=%d wf=%d nax=%d pack=%d gu=%d down=%d conv_out=%zu need=%zu\n", packed,
               s->wf_active, eng->has_nax, eng->pso_moe_pack != nil, eng->pso_moe_gu_packed[L.gate_type] != nil,
               eng->pso_moe_down_packed[L.down_type] != nil, (size_t)s->buf_conv_out.length,
               (size_t)T * Q4_TOP_K * Q4_D * sizeof(uint16_t));
    }
    const size_t i8_x = (size_t)T * Q4_D, i8_a = (size_t)T * Q4_TOP_K * Q4_FF;
    const size_t i8_need = i8_x + i8_x / 32 + i8_a + i8_a / 32;
    const bool use_i8_moe = packed && m4_i8_moe(s, eng, il) && m4_i8_reserve(eng->dev, s->buf_i8_moe, i8_need);
    const uint32_t group_size = packed ? (use_i8_moe ? 128 : 64) : 32;
    const size_t total_pairs = (T > 0) ? (size_t)T * Q4_TOP_K : 0;
    const size_t need_slots = (Q4_N_EXP + total_pairs) * sizeof(int32_t);
    const size_t need_offs  = (Q4_N_EXP + total_pairs + 1) * sizeof(uint32_t);
    const size_t need_tk    = total_pairs * sizeof(uint32_t);
    if (!eng->buf_moe_grp_slots || eng->buf_moe_grp_slots.length < need_slots)
        eng->buf_moe_grp_slots = [eng->dev newBufferWithLength:std::max<size_t>(need_slots, 4096) options:MTLResourceStorageModeShared];
    if (!eng->buf_moe_grp_offs || eng->buf_moe_grp_offs.length < need_offs)
        eng->buf_moe_grp_offs = [eng->dev newBufferWithLength:std::max<size_t>(need_offs, 4096) options:MTLResourceStorageModeShared];
    if (!eng->buf_moe_grp_tk || eng->buf_moe_grp_tk.length < need_tk)
        eng->buf_moe_grp_tk = [eng->dev newBufferWithLength:std::max<size_t>(need_tk, 4096) options:MTLResourceStorageModeShared];
    auto slots = static_cast<int32_t *>(eng->buf_moe_grp_slots.contents);
    auto offsets = static_cast<uint32_t *>(eng->buf_moe_grp_offs.contents);
    auto pairs = static_cast<uint32_t *>(eng->buf_moe_grp_tk.contents);
    // Snapshot and validate route IDs so both passes see identical [0, Q4_N_EXP) values (no TOCTOU / OOB write).
    std::vector<uint8_t> exp_ids(total_pairs);
    uint32_t counts[Q4_N_EXP] = {}, cursor[Q4_N_EXP];
    bool had_oob_route = false;
    for (size_t i = 0; i < total_pairs; ++i) {
        uint32_t e = (uint32_t)routes[i];
        if (e >= Q4_N_EXP) {
            e = 0;
            had_oob_route = true;
        }
        exp_ids[i] = (uint8_t)e;
        ++counts[e];
    }
    if (had_oob_route) {
        static std::atomic<bool> logged_oob{false};
        if (!logged_oob.exchange(true)) {
            printf("[q4h_m4] WARNING: clamped out-of-range router expert ID in m4_group_prefill_routes (il=%d T=%d)\n", il, T);
        }
    }
    uint32_t groups = 0, start = 0;
    for (int e = 0; e < Q4_N_EXP; ++e) {
        cursor[e] = start;
        for (uint32_t i = 0; i < counts[e]; i += group_size) {
            slots[groups] = e;
            offsets[groups++] = start + i;
        }
        start += counts[e];
    }
    offsets[groups] = start;
    // Top-8 is stored token-major, so the flat index is (token << 3) | rank.
    for (size_t i = 0; i < total_pairs; ++i) pairs[cursor[exp_ids[i]]++] = (uint32_t)i;
    return { groups, packed };
}

// Profiling only (Q4H_MOE_REP bits: 1 pack, 2 gate/up, 4 down, 8 reduce; packed prefill tiles): the stage is
// dispatched 5 times, so (MoE GPU time with the bit - without) / 4 is its cost. The stages are idempotent.
static inline int m4_moe_rep() {
    static const int v = [] { const char *e = getenv("Q4H_MOE_REP"); return e ? atoi(e) : 0; }();
    return v;
}

static inline void m4_encode_moe_mm_slice(
        q4h_engine_t *eng,
        q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, int T,
        id<MTLBuffer> slab_buf,
        const MoeMmArgsHost &args,
        uint32_t grp_start,
        uint32_t n_grp,
        bool do_reduce,
        int t_off = 0, bool packed = false) {
    const auto &L = eng->layers[il];
    // The packed planner already verified both packed pipelines. They
    // use half scratch even if a separate 32-route pipeline is missing.
    const bool use_nax = packed || (eng->has_nax && eng->pso_moe_gu_nax[L.gate_type] &&
                                    eng->pso_moe_down_nax[L.down_type]);
    id<MTLBuffer> down_buf = use_nax ? s->buf_conv_out : eng->buf_moe_down_tmp;
    const size_t cur_off = (size_t)t_off * Q4_D     * sizeof(float);
    const size_t wt_off  = (size_t)t_off * Q4_TOP_K * sizeof(float);
    const size_t out_off = (size_t)t_off * Q4_D     * sizeof(float);
    if (n_grp > 0) {
        MoeMmArgsHost a = args;
        a.n_active = n_grp;
        size_t s_off = (size_t)grp_start * sizeof(int32_t);
        size_t o_off = (size_t)grp_start * sizeof(uint32_t);

        // In a complete prefill tile the down output is still dead. Use
        // its 8 x 2048 half elements per token for the sorted input until
        // gate/up finishes. Split hit/miss batches must keep previous outputs.
        const int mrep = T >= 2048 ? m4_moe_rep() : 0;
        const size_t i8x = (size_t)T * Q4_D, i8a = (size_t)T * Q4_TOP_K * Q4_FF, i8xs = i8x, i8q = i8xs + i8x / 32, i8qs = i8q + i8a;
        const bool i8 = packed && m4_i8_moe(s, eng, il) && m4_i8_reserve(eng->dev, s->buf_i8_moe, i8qs + i8a / 32);   // reserve buf_i8_moe for both streaming & resident packed prefill
        if (i8) {
            m4_i8_quant(enc, s->pso_i8_quant, eng->buf_cur_f32, cur_off, s->buf_i8_moe, 0, i8xs, (uint32_t)T, Q4_D); m4_conc_barrier(enc);
            [enc setComputePipelineState:s->pso_i8_pack]; [enc setBuffer:s->buf_i8_moe offset:0 atIndex:0]; [enc setBuffer:eng->buf_moe_grp_tk offset:0 atIndex:1]; [enc setBuffer:down_buf offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T * Q4_TOP_K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; m4_conc_barrier(enc); ++s->pf_packed_tiles;
        } else if (packed) {
            [enc setComputePipelineState:eng->pso_moe_pack];
            [enc setBuffer:eng->buf_cur_f32    offset:cur_off atIndex:0];
            [enc setBuffer:eng->buf_moe_grp_tk offset:0       atIndex:1];
            [enc setBuffer:down_buf            offset:0       atIndex:2];
            for (int r = 0; r < ((mrep & 1) ? 5 : 1); ++r)
            [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T * Q4_TOP_K, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            ++s->pf_packed_tiles;
        }
        const int gu_rows = packed ? 32 : 64;
        auto gu = use_nax ? eng->pso_moe_gu_nax[L.gate_type] : eng->pso_moe_gu_mm[L.gate_type];
        auto down = use_nax ? eng->pso_moe_down_nax[L.down_type] : eng->pso_moe_down_mm[L.down_type];
        // M3 Ultra: complete resident slices only. Split hit/miss batches keep earlier partial
        // results in buf_moe_down_tmp, which the split path borrows as its gate/up scratch.
        const size_t m3u_xh_len = (size_t)T * Q4_D * sizeof(uint16_t);
        const bool m3u_complete = (grp_start == 0 && do_reduce);
        const size_t m3u_gu_f16_len = (size_t)T * Q4_TOP_K * 2 * Q4_FF * sizeof(uint16_t);
        const bool m3u_banked_f16 = !m3u_complete && s->is_a18_mac && s->m3u_moe_prefill && !use_nax && !packed &&
                                    s->pso_m3u_gu_split_f16[L.gate_type] && s->pso_m3u_swiglu_f16;
        const bool m3u_f16 = s->m3u_moe_prefill && !use_nax && !packed && m3u_complete &&
                             s->pso_m3u_gu_split_f16[L.gate_type] &&
                             s->pso_m3u_down_f16[L.down_type] && s->pso_m3u_swiglu_f16 && eng->pso_moe_reduce8_f16 &&
                             eng->buf_moe_down_tmp.length >= m3u_gu_f16_len;
        const bool m3u = m3u_f16 || m3u_banked_f16 || (s->m3u_moe_prefill && !use_nax && !packed && m3u_complete &&
                         s->pso_m3u_gu_split[L.gate_type] &&
                         eng->buf_moe_down_tmp.length >= (size_t)T * Q4_TOP_K * 2 * Q4_FF * sizeof(float));
        if (m3u && (!s->buf_m3u_xh || s->buf_m3u_xh.length < m3u_xh_len))
            s->buf_m3u_xh = [eng->dev newBufferWithLength:m3u_xh_len options:MTLResourceStorageModePrivate];
        if (m3u_banked_f16 && (!s->buf_m3u_gu_tmp || s->buf_m3u_gu_tmp.length < m3u_gu_f16_len))
            s->buf_m3u_gu_tmp = [eng->dev newBufferWithLength:m3u_gu_f16_len options:MTLResourceStorageModePrivate];
        id<MTLBuffer> m3u_gu_buf = m3u_banked_f16 ? s->buf_m3u_gu_tmp : eng->buf_moe_down_tmp;
        const bool m3u_use_f16_gu = m3u_f16 || m3u_banked_f16;
        if (m3u && s->buf_m3u_xh && m3u_gu_buf) {
            const uint32_t n4 = (uint32_t)((size_t)T * Q4_D / 4);
            const uint32_t n_pairs = (uint32_t)T * Q4_TOP_K;
            [enc setComputePipelineState:s->pso_m3u_x_to_half];
            [enc setBuffer:eng->buf_cur_f32 offset:cur_off atIndex:0];
            [enc setBuffer:s->buf_m3u_xh    offset:0       atIndex:1];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            m4_conc_barrier(enc);
            [enc setComputePipelineState:(m3u_use_f16_gu ? s->pso_m3u_gu_split_f16[L.gate_type] : s->pso_m3u_gu_split[L.gate_type])];
            [enc setBuffer:slab_buf               offset:0     atIndex:0];
            [enc setBuffer:s->buf_m3u_xh          offset:0     atIndex:1];
            [enc setBuffer:eng->buf_moe_grp_slots offset:s_off atIndex:2];
            [enc setBuffer:eng->buf_moe_grp_offs  offset:o_off atIndex:3];
            [enc setBuffer:eng->buf_moe_grp_tk    offset:0     atIndex:4];
            [enc setBuffer:m3u_gu_buf             offset:0     atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc setThreadgroupMemoryLength:8192 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_grp, 2 * Q4_FF / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            m4_conc_barrier(enc);
            if (m3u_use_f16_gu) {
                [enc setComputePipelineState:s->pso_m3u_swiglu_f16];
                [enc setBuffer:m3u_gu_buf       offset:0 atIndex:0];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
                [enc setBytes:&n_pairs length:sizeof(n_pairs) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(Q4_FF / 4, n_pairs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:s->pso_m3u_swiglu];
                [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                [enc setBuffer:eng->buf_moe_act      offset:0 atIndex:1];
                [enc setBytes:&n_pairs length:sizeof(n_pairs) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(Q4_FF, n_pairs, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            m4_conc_barrier(enc);
        } else {
        [enc setComputePipelineState:(i8 ? s->pso_i8_gu[L.gate_type] : packed ? eng->pso_moe_gu_packed[L.gate_type] : gu)];
        if (i8) [enc setBuffer:s->buf_i8_moe offset:i8xs atIndex:7];
        [enc setBuffer:slab_buf               offset:0       atIndex:0];
        [enc setBuffer:(packed ? down_buf : eng->buf_cur_f32) offset:(packed ? 0 : cur_off) atIndex:1];
        [enc setBuffer:eng->buf_moe_grp_slots offset:s_off   atIndex:2];
        [enc setBuffer:eng->buf_moe_grp_offs  offset:o_off   atIndex:3];
        [enc setBuffer:eng->buf_moe_grp_tk    offset:0       atIndex:4];
        [enc setBuffer:eng->buf_moe_act       offset:0       atIndex:5];
        [enc setBytes:&a length:sizeof(a) atIndex:6];
        [enc setThreadgroupMemoryLength:(use_nax ? 16384 : 8192) atIndex:0];
        for (int r = 0; r < ((mrep & 2) ? 5 : 1); ++r)
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_grp, Q4_FF / gu_rows, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }

        if (i8) { m4_conc_barrier(enc); m4_i8_quant(enc, s->pso_i8_quant_f16, eng->buf_moe_act, 0, s->buf_i8_moe, i8q, i8qs, (uint32_t)T * Q4_TOP_K, Q4_FF); m4_conc_barrier(enc); }
        [enc setComputePipelineState:(i8 ? s->pso_i8_down[L.down_type] : m3u_f16 && s->buf_m3u_xh ? s->pso_m3u_down_f16[L.down_type] : (packed ? eng->pso_moe_down_packed[L.down_type] : down))];
        [enc setBuffer:slab_buf               offset:0      atIndex:0];
        [enc setBuffer:(i8 ? s->buf_i8_moe : eng->buf_moe_act) offset:(i8 ? i8q : 0) atIndex:1];
        if (i8) [enc setBuffer:s->buf_i8_moe offset:i8qs atIndex:8];
        [enc setBuffer:eng->buf_r_wts         offset:wt_off atIndex:2];
        [enc setBuffer:eng->buf_moe_grp_slots offset:s_off  atIndex:3];
        [enc setBuffer:eng->buf_moe_grp_offs  offset:o_off  atIndex:4];
        [enc setBuffer:eng->buf_moe_grp_tk    offset:0      atIndex:5];
        [enc setBuffer:down_buf               offset:0      atIndex:6];
        [enc setBytes:&a length:sizeof(a) atIndex:7];
        [enc setThreadgroupMemoryLength:(packed ? 16384 : 8192) atIndex:0];
        for (int r = 0; r < ((mrep & 4) ? 5 : 1); ++r)
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_grp, Q4_D / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    if (do_reduce) {
        const bool m3u_red_f16 = s->m3u_moe_prefill && !use_nax && !packed && grp_start == 0 &&
                                 s->pso_m3u_gu_split_f16[L.gate_type] &&
                                 s->pso_m3u_down_f16[L.down_type] && s->pso_m3u_swiglu_f16 && eng->pso_moe_reduce8_f16 && s->buf_m3u_xh;
        uint32_t uT = (uint32_t)T;
        [enc setComputePipelineState:((use_nax || m3u_red_f16) ? eng->pso_moe_reduce8_f16 : eng->pso_moe_reduce8)];
        [enc setBuffer:down_buf         offset:0       atIndex:0];
        [enc setBuffer:eng->buf_moe_out offset:out_off atIndex:1];
        [enc setBytes:&uT length:4 atIndex:2];
        for (int r = 0; r < ((m4_moe_rep() & 8) ? 5 : 1); ++r)
        [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1)
       threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

static size_t m4_avail_memory_bytes() {
#if TARGET_OS_IOS
    return os_proc_available_memory();
#else
    return 4ULL * 1024ULL * 1024ULL * 1024ULL;
#endif
}

static void m4_log_mem(const char *tag, const char *extra = "") {
    static const bool enabled = [] {
        const char *v = getenv("Q4H_DEBUG_MEM");
        return v && atoi(v) > 0;
    }();
    if (!enabled) return;
    task_vm_info_data_t info = {};
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    int decompressions = -1;
    double fp = 0, intl = 0, comp = 0, ext = 0, pur = 0;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &cnt) == KERN_SUCCESS) {
        fp   = (double)info.phys_footprint / (1024.0 * 1024.0);
        intl = (double)info.internal / (1024.0 * 1024.0);
        comp = (double)info.compressed / (1024.0 * 1024.0);
        ext  = (double)info.external / (1024.0 * 1024.0);
        pur  = (double)info.purgeable_volatile_pmap / (1024.0 * 1024.0);
        if (cnt >= TASK_VM_INFO_REV5_COUNT) decompressions = info.decompressions;
    }
    // Cumulative task counts, including file faults outside explicit reads.
    // A missing counter is reported separately from a zero measurement.
    task_events_info_data_t events = {};
    cnt = TASK_EVENTS_INFO_COUNT;
    bool have_events = task_info(mach_task_self(), TASK_EVENTS_INFO, (task_info_t)&events, &cnt) == KERN_SUCCESS
                    && cnt >= TASK_EVENTS_INFO_COUNT;
    double avail = (double)m4_avail_memory_bytes() / (1024.0 * 1024.0);
    printf("[MEM %-20s] fp=%6.1f MiB | avail=%6.1f MiB | int=%6.1f comp=%5.1f ext=%6.1f pur=%5.1f "
           "faults=%d pageins=%d decomp=%d %s\n", tag, fp, avail, intl, comp, ext, pur,
           have_events ? events.faults : -1, have_events ? events.pageins : -1, decompressions, extra ? extra : "");
    fflush(stdout);
}

void q4h_m4_profile_decode_boundary(bool begin) {
    m4_log_mem(begin ? "decode_begin" : "decode_end");
}

// Inspect the actual head subrange of the dense view. A residency snapshot
// is not a fault trace. Use task counter differences for the head interval.
static void m4_profile_head_pages(const q4_m4_state *s, const char *stage) {
    if (!s->profile_vm) return;
    const auto &head = s->lm_head;
    if (!head.valid || head.buf_idx >= s->dense_bufs.size() || head.type != Q4_TYPE_Q5_K ||
        head.N != M4_FULL_VOCAB || head.K != Q4_D) return;
    id<MTLBuffer> b = s->dense_bufs[head.buf_idx];
    const size_t bytes = size_t(head.N) * q4_row_size(head.type, head.K);
    if (!b.contents || !bytes || head.off > b.length || bytes > b.length - head.off) return;
    const size_t page = size_t(getpagesize());
    const uintptr_t base = uintptr_t(b.contents) + head.off;
    const size_t lead = base % page;
    const size_t pages = (lead + bytes + page - 1) / page;
    const double start = CFAbsoluteTimeGetCurrent();
    std::vector<char> vec(pages);
    const int rc = ::mincore((const void *)(base - lead), lead + bytes, vec.data());
    int resident = -1;
    if (!rc) resident = int(std::count_if(vec.begin(), vec.end(), [](char c) { return c & MINCORE_INCORE; }));
    printf("[q4h_m4] head pages %s bytes=%zu page=%zu resident=%d/%zu scan_ms=%.3f\n",
           stage, bytes, page, resident, pages, (CFAbsoluteTimeGetCurrent() - start) * 1000);
}

static id<MTLBuffer> m4_alloc_reclaimable_buf(id<MTLDevice> dev, size_t len) {
    if (len < 65536) return m4_alloc_metal_buf_no2g(dev, len, MTLResourceStorageModeShared);
    size_t al_len = (len + 16383ULL) & ~16383ULL;
    auto alloc_once = [&]() -> id<MTLBuffer> {
        void *ptr = ::mmap(nullptr, al_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (ptr == MAP_FAILED) {
            return m4_alloc_metal_buf_no2g(dev, len, MTLResourceStorageModeShared);
        }
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:ptr
                                                 length:al_len
                                                options:MTLResourceStorageModeShared
                                            deallocator:^(void *p, NSUInteger l) {
                                                ::munmap(p, (size_t)l);
                                            }];
        if (!b) {
            ::munmap(ptr, al_len);
            return m4_alloc_metal_buf_no2g(dev, len, MTLResourceStorageModeShared);
        }
        return b;
    };
    id<MTLBuffer> buf = alloc_once();
#if !TARGET_OS_IPHONE
    if (buf && m4_va_near_2gb(buf.gpuAddress, buf.length)) {
        std::vector<id<MTLBuffer>> held;
        for (int tries = 0; tries < 16; ++tries) {
            if (!m4_va_near_2gb(buf.gpuAddress, buf.length)) break;
            held.push_back(buf);
            id<MTLBuffer> next = alloc_once();
            if (!next) break;
            buf = next;
        }
    }
#endif
    return buf;
}

static inline void m4_purge_and_nil(__strong id<MTLBuffer> &buf, bool do_purge = true) {
    if (buf) {
        if (do_purge) [buf setPurgeableState:MTLPurgeableStateEmpty];
        buf = nil;
    }
}

static bool m4_share_prefill_scratch(const q4h_engine_t *eng, int cap_T) {
    auto *s = (const q4_m4_state *)eng->m4_state;
    return s && s->pf_sh_count && cap_T > M4_PREFILL_MAX_T;
}

static size_t m4_compute_scratch_arena_bytes(const q4h_engine_t *eng, int cap_T) {
    const bool share = m4_share_prefill_scratch(eng, cap_T);
    auto al = [](size_t b) -> size_t { return (b + 16383ULL) & ~16383ULL; };
    size_t sum = 0;
    sum += al((size_t)cap_T * 12288 * sizeof(float));
    sum += al((size_t)cap_T * 64    * sizeof(float));
    sum += al((size_t)cap_T * 8192  * sizeof(float));
    sum += al((size_t)cap_T * 4096  * sizeof(float));
    sum += al((size_t)cap_T * 512   * sizeof(float)) * (share ? 1 : 2);
    sum += al((size_t)cap_T * 4096  * sizeof(uint16_t));
    sum += al((size_t)cap_T * 2048  * sizeof(float));
    if (!share) sum += al((size_t)cap_T * 512   * sizeof(float)) * 3;
    sum += al((size_t)cap_T * Q4_HC_DIM * sizeof(float));
    sum += al((size_t)cap_T * Q4_D * sizeof(float));
    sum += al((size_t)cap_T * Q4_HC * sizeof(float));
    sum += al((size_t)cap_T * Q4_TOP_K * sizeof(int32_t));
    sum += al((size_t)cap_T * Q4_TOP_K * sizeof(float));
    sum += al((size_t)cap_T * Q4_D * sizeof(float));
    sum += al((size_t)cap_T * Q4_HC_DIM * sizeof(float));
    if (!share) sum += al((size_t)cap_T * Q4_N_EXP * sizeof(float));
    if (!eng->has_nax) sum += al((size_t)cap_T * Q4_TOP_K * Q4_D * sizeof(float));
    sum += al((size_t)cap_T * Q4_TOP_K * sizeof(int32_t));
    sum += al((size_t)(Q4_N_EXP + cap_T * Q4_TOP_K) * sizeof(int32_t));
    sum += al((size_t)(Q4_N_EXP + cap_T * Q4_TOP_K + 1) * sizeof(uint32_t));
    sum += al((size_t)cap_T * Q4_TOP_K * sizeof(uint32_t));
    return sum;
}

static void m4_miss_banks_release(q4_m4_state *s) {
    for (int i = 0; i < 2; i++) {
        if (s->miss_bank_grp[i]) {
            dispatch_group_wait(s->miss_bank_grp[i], DISPATCH_TIME_FOREVER);
        }
        m4_purge_and_nil(s->buf_miss_bank[i]);
    }
    s->miss_bank_slot_bytes = 0;
}

// Join before layer zero can overwrite the input and before shrinking or
// freeing scratch on cancellation. All scheduling is on the engine thread.
static void m4_join_ple(q4_m4_state *s) {
    if (!s->ple_pending) return;
    double start = CFAbsoluteTimeGetCurrent();
    dispatch_group_wait(s->ple_group, DISPATCH_TIME_FOREVER);
    s->ple_join_ms += (CFAbsoluteTimeGetCurrent() - start) * 1000.0;
    s->ple_pending = false;
}

static inline void m4_finish_unwaited_cu(q4_m4_state *s) {
    if (s->unwaited_cu_cb) { [s->unwaited_cu_cb waitUntilCompleted]; s->unwaited_cu_cb = nil; }
}

static inline void m4_finish_unwaited(q4_m4_state *s) {
    if (s->unwaited_rb_cb) { [s->unwaited_rb_cb waitUntilCompleted]; s->unwaited_rb_cb = nil; }
    if (s->unwaited_cu_cb) { [s->unwaited_cu_cb waitUntilCompleted]; s->unwaited_cu_cb = nil; }
}

static void m4_set_scratch_cap(q4h_engine_t *eng, q4_m4_state *s, int cap_T, uint8_t *borrowed_arena = nullptr, size_t borrowed_cap = 0) {
    m4_join_ple(s);
    m4_finish_unwaited(s);
    if (cap_T < M4_MAX_T) cap_T = M4_MAX_T;
    if (s->scratch_cap_T == cap_T && eng->scratch_cap_T == cap_T && !borrowed_arena) return;
    @autoreleasepool {
        // NEVER purge NoCopy views pointing into eng->slru_mem!
        const bool do_purge = !s->pf_borrowed_slru;
        s->buf_q_full = nil; s->buf_q_gate = nil; s->buf_sh_out = nil;
        s->buf_ple_gated = nil; s->buf_ple_normed = nil; eng->buf_moe_act = nil;
        eng->buf_hc_scratch = nil; eng->buf_moe_out = nil; eng->buf_ple_emb = nil;
        if (s->pf_shared_scratch) {
            // Drop aliases before releasing their owning buffers.
            s->buf_k_in = nil;
            s->buf_sh_g = nil;
            s->buf_sh_u = nil;
            s->buf_sh_act = nil;
            eng->buf_router_logits = nil;
        }
        s->pf_shared_scratch = m4_share_prefill_scratch(eng, cap_T);
        m4_purge_and_nil(s->buf_qkvz, do_purge);      m4_purge_and_nil(s->buf_ba, do_purge);
        m4_purge_and_nil(s->buf_conv_out, do_purge);  m4_purge_and_nil(s->buf_gdn_out, do_purge);
        m4_purge_and_nil(s->buf_k_in, do_purge);      m4_purge_and_nil(s->buf_v_in, do_purge);
        m4_purge_and_nil(s->buf_q_fp16, do_purge);    m4_purge_and_nil(s->buf_attn_out, do_purge);
        m4_purge_and_nil(s->buf_sh_g, do_purge);      m4_purge_and_nil(s->buf_sh_u, do_purge);
        m4_purge_and_nil(s->buf_sh_act, do_purge);
        m4_purge_and_nil(eng->buf_res_hc, do_purge);        m4_purge_and_nil(eng->buf_cur_f32, do_purge);
        m4_purge_and_nil(eng->buf_inject, do_purge);        m4_purge_and_nil(eng->buf_r_ids, do_purge);
        m4_purge_and_nil(eng->buf_r_wts, do_purge);
        m4_purge_and_nil(eng->buf_ple_val, do_purge);
        m4_purge_and_nil(eng->buf_ple_key, do_purge);       m4_purge_and_nil(eng->buf_router_logits, do_purge);
        m4_purge_and_nil(eng->buf_moe_slot_ids, do_purge);
        m4_purge_and_nil(eng->buf_moe_grp_slots, do_purge); m4_purge_and_nil(eng->buf_moe_grp_offs, do_purge);
        m4_purge_and_nil(eng->buf_moe_grp_tk, do_purge);
        if (!eng->has_nax || cap_T <= M4_MAX_T) m4_purge_and_nil(eng->buf_moe_down_tmp, do_purge);

        // Allocation modes:
        //   1) borrowed_arena != nullptr: zero-alloc 16 KiB NoCopy slices out of already-faulted eng->slru_mem tail (0 MB extra RAM!)
        //   2) cap_T > M4_MAX_T: mmap+NoCopy+munmap -> 100% immediate XNU phys_footprint reclaim on shrink!
        //   3) cap_T == M4_MAX_T: normal small persistent decode buffers
        size_t arena_cur = 0;
        auto alloc_scr = [&](size_t bytes) -> id<MTLBuffer> {
            if (borrowed_arena) {
                size_t al_len = (bytes + 16383ULL) & ~16383ULL;
                if (arena_cur + al_len <= borrowed_cap) {
                    void *p = borrowed_arena + arena_cur;
                    arena_cur += al_len;
                    id<MTLBuffer> b = [eng->dev newBufferWithBytesNoCopy:p length:al_len options:MTLResourceStorageModeShared deallocator:nil];
                    if (b) return b;
                }
            }
            return (cap_T > M4_MAX_T)
                ? m4_alloc_reclaimable_buf(eng->dev, bytes)
                : [eng->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };

        // Resize s buffers first so disjoint MoE buffers can alias them (saves ~180 MiB at T=2560!)
        s->buf_qkvz      = alloc_scr((size_t)cap_T * 12288 * sizeof(float));
        s->buf_ba        = alloc_scr((size_t)cap_T * 64    * sizeof(float));
        s->buf_conv_out  = alloc_scr((size_t)cap_T * 8192  * sizeof(float));
        s->buf_gdn_out   = alloc_scr((size_t)cap_T * 4096  * sizeof(float));
        s->buf_q_full    = s->buf_qkvz;     // [cap_T, 8192] f32 <= [cap_T, 12288] f32 (QSA-only)
        s->buf_v_in      = alloc_scr((size_t)cap_T * 512   * sizeof(float));
        s->buf_q_fp16    = alloc_scr((size_t)cap_T * 4096  * sizeof(uint16_t));
        s->buf_q_gate    = s->buf_conv_out; // [cap_T, 4096] f32 <= [cap_T, 8192] f32 (QSA-only)
        s->buf_attn_out  = alloc_scr((size_t)cap_T * 2048  * sizeof(float));
        // The K cache update precedes attention output. QKVZ and HC
        // workspace are idle between the router and the next HC mix.
        s->buf_k_in = s->pf_shared_scratch ? s->buf_attn_out :
                      alloc_scr((size_t)cap_T * 512 * sizeof(float));
        // K/V and convolution scratch die before FFN routing. The router
        // consumes its logits before the shared expert uses its activation.
        // These aliases are GPU-only, ordered on eng->queue. No
        // alias overlaps the residual or per-tile output passed to CoreAI.
        if (s->pf_shared_scratch) {
            s->buf_sh_g = s->buf_qkvz;
            s->buf_sh_u = s->buf_v_in;
            s->buf_sh_act = s->buf_conv_out;
        } else {
            s->buf_sh_g   = alloc_scr((size_t)cap_T * 512 * sizeof(float));
            s->buf_sh_u   = alloc_scr((size_t)cap_T * 512 * sizeof(float));
            s->buf_sh_act = alloc_scr((size_t)cap_T * 512 * sizeof(float));
        }
        s->buf_sh_out    = s->buf_attn_out; // [cap_T, 2048] f32 (disjoint: attn_out consumed before FFN, sh_out consumed before next attn!)
        s->buf_ple_gated  = s->buf_qkvz;     // [cap_T, 8192] f32 <= [cap_T, 12288] f32 (blk.1 pre-attn only)
        s->buf_ple_normed = s->buf_conv_out; // [cap_T, 8192] f32 == [cap_T, 8192] f32  (blk.1 pre-attn only)

        // Resize eng buffers with 100% disjoint aliasing (saves ~305 MiB at T=4224!):
        //   hc_scratch (8452 f32) <= buf_qkvz (12288 f32) [disjoint: hc_mix runs strictly before/after GDN/QSA & PLE!]
        //   ple_emb (2048 f32)    <= buf_gdn_out (4096 f32) [disjoint: read at start of L00 before L00 GDN writes gdn_out!]
        //   moe_out (2048 f32)    <= buf_gdn_out (4096 f32) [disjoint: comb_moe_sh consumes moe_out before GDN/QSA runs!]
        //   moe_act (4096 f16)    == buf_q_fp16 (4096 f16)  [disjoint: QSA-only vs MoE-only!]
        eng->buf_res_hc        = alloc_scr((size_t)cap_T * Q4_HC_DIM * sizeof(float));
        eng->buf_cur_f32       = alloc_scr((size_t)cap_T * Q4_D * sizeof(float));
        eng->buf_inject        = alloc_scr((size_t)cap_T * Q4_HC * sizeof(float));
        eng->buf_r_ids         = alloc_scr((size_t)cap_T * Q4_TOP_K * sizeof(int32_t));
        eng->buf_r_wts         = alloc_scr((size_t)cap_T * Q4_TOP_K * sizeof(float));
        eng->buf_hc_scratch    = s->buf_qkvz;
        eng->buf_ple_emb       = s->buf_gdn_out;
        eng->buf_ple_val       = alloc_scr((size_t)cap_T * Q4_D * sizeof(float));
        eng->buf_ple_key       = alloc_scr((size_t)cap_T * Q4_HC_DIM * sizeof(float));
        eng->buf_router_logits = s->pf_shared_scratch ? s->buf_conv_out :
                                 alloc_scr((size_t)cap_T * Q4_N_EXP * sizeof(float));
        eng->buf_moe_act       = s->buf_q_fp16;
        if (!eng->has_nax || cap_T <= M4_MAX_T) {
            eng->buf_moe_down_tmp = alloc_scr((size_t)cap_T * Q4_TOP_K * Q4_D * sizeof(float));
        }
        eng->buf_moe_out       = s->buf_gdn_out;
        eng->buf_moe_slot_ids  = alloc_scr((size_t)cap_T * Q4_TOP_K * sizeof(int32_t));
        eng->buf_moe_grp_slots = alloc_scr((size_t)(Q4_N_EXP + cap_T * Q4_TOP_K) * sizeof(int32_t));
        eng->buf_moe_grp_offs  = alloc_scr((size_t)(Q4_N_EXP + cap_T * Q4_TOP_K + 1) * sizeof(uint32_t));
        eng->buf_moe_grp_tk    = alloc_scr((size_t)cap_T * Q4_TOP_K * sizeof(uint32_t));

        eng->scratch_cap_T = cap_T;
        s->scratch_cap_T   = cap_T;

        // Independent mappings are demand-zero. On the large Duo pass
        // the GPU can fault scratch in as it writes each intermediate.
        if (cap_T > M4_PREFILL_MAX_T && !borrowed_arena) {
            const char *lazy = getenv("Q4H_PF_LAZY_SCRATCH");
            if (lazy ? atoi(lazy) != 0 : s->pf_duo_two_pass) return;
        }
        if (cap_T > M4_MAX_T) {
            // Parallel 8-lane page pre-fault so IOGPU does NOT single-thread fault scratch pages on L00!
            struct MutSpan { uint8_t *p; size_t len; };
            id<MTLBuffer> bufs[] = {
                s->buf_qkvz, s->buf_ba, s->buf_conv_out, s->buf_gdn_out,
                s->pf_shared_scratch ? nil : s->buf_k_in, s->buf_v_in, s->buf_q_fp16, s->buf_attn_out,
                s->pf_shared_scratch ? nil : s->buf_sh_g,
                s->pf_shared_scratch ? nil : s->buf_sh_u,
                s->pf_shared_scratch ? nil : s->buf_sh_act,
                eng->buf_res_hc, eng->buf_cur_f32, eng->buf_inject,
                eng->buf_r_ids, eng->buf_r_wts,
                eng->buf_ple_val, eng->buf_ple_key,
                s->pf_shared_scratch ? nil : eng->buf_router_logits,
                eng->buf_moe_slot_ids, eng->buf_moe_grp_slots,
                eng->buf_moe_grp_offs, eng->buf_moe_grp_tk
            };
            std::vector<MutSpan> spans;
            spans.reserve(32);
            for (id<MTLBuffer> b : bufs) {
                if (b && b.length >= 16384) spans.push_back({ (uint8_t *)b.contents, b.length });
            }
            if (!eng->has_nax && eng->buf_moe_down_tmp) {
                spans.push_back({ (uint8_t *)eng->buf_moe_down_tmp.contents, eng->buf_moe_down_tmp.length });
            }
            const size_t n_sp = spans.size();
            const MutSpan *sp = spans.data();
            dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
                for (size_t i = 0; i < n_sp; i++) {
                    uint8_t *p = sp[i].p;
                    size_t len = sp[i].len;
                    for (size_t off = w * 16384; off < len; off += 8 * 16384) p[off] = 0;
                }
            });
        }
    }
}

static void m4_end_decode_residency(q4_m4_state *s) {
    if (!s || !s->decode_residency) return;
    if (@available(iOS 18.0, macOS 15.0, *)) [s->decode_residency endResidency];
    s->decode_residency = nil;
    if (s->hot_slots) {
        printf("[q4h_m4] hot windows slots=%d layers=%d references=%llu/%llu\n",
               s->hot_slots, s->hot_layers, s->hot_references, s->slot_references);
        s->hot_slots = s->hot_layers = 0;
        s->hot_references = s->slot_references = 0;
    }
}

void q4h_m4_hybrid_end_decode(q4h_engine_t *eng) {
    auto *s = eng ? (q4_m4_state *)eng->m4_state : nullptr;
    if (!s) return;
    m4_profile_head_pages(s, "end_decode");
    if (s->lock_slab & 16) {
        int slots = 0;
        for (int il = 0; il < 40; ++il) slots += s->lock_slots[il];
        printf("[q4h_m4] fill lock slots=%d cap_MiB=%zu MiB=%.1f failures=%llu errno=%d paused=%d ms=%.2f\n",
               slots, s->lock_cap >> 20, s->lock_bytes / 1048576.0,
               (unsigned long long)s->lock_fail, s->lock_last_errno, s->lock_paused ? 1 : 0, s->lock_ms);
    }
#if Q4H_ROUTE_TRACE
    s->route_trace.finish();
#endif
    s->chain_gpu_trunk = false;
    for (int i = 0; i < 2; ++i) {
        auto &p = s->tail_planes[i];
        if (!p.buf) continue;
        printf("[q4h_m4] retained experts layer=%d bytes=%zu batches=%llu rows=%llu\n",
               38 + i, size_t(p.buf.length), p.calls, p.rows);
        if (p.sliced)
            printf("[q4h_m4] projection views layer=%d binds=%llu regions=%llu bytes=%llu\n",
                   38 + i, p.binds, p.declarations, p.declared_bytes);
        p = {};
    }
    if (s->shared_schedule.threshold) {
        const auto &sh = s->shared_schedule;
        printf("[q4h_m4] shared schedule min_misses=%d ane=%llu gpu=%llu ane_misses=%llu gpu_misses=%llu\n",
               sh.threshold, sh.ane, sh.gpu, sh.ane_misses, sh.gpu_misses);
        s->shared_schedule = {};
    }
    if (s->draft_router.enabled()) {
        const auto &r = s->draft_router;
        if (r.drop_pct)
            printf("[q4h_m4] draft router drop_pct=%d steps=%d reduced=%d cold=%d fetched=%d peak_ppm=%d total_ppm=%llu failures=%d\n",
                   r.drop_pct, r.steps, r.reduced, r.cold, r.fetched, r.peak_ppm, r.total_ppm, r.failures);
        else
            printf("[q4h_m4] draft router cap=%d steps=%d reduced=%d cold=%d fetched=%d startup=%d failures=%d\n",
                   r.cap, r.steps, r.reduced, r.cold, r.fetched, r.startup, r.failures);
        s->draft_router = {};
    }
    if (s->next_reads) {
        const auto &n = s->next_route;
        const auto &reader = *s->next_reads;
        M4ReadCounters r = reader;
        if (reader.odd) r.add(*reader.odd);
        if (const auto &w = reader.window; w.cutoff)
            printf("[q4h_m4] read window cutoff=%d samples=%llu selected=%llu trimmed=%llu limited=%llu "
                   "extra=%llu/%llu ready=%llu extra_bytes=%llu saved=%llu gdn_us=%.2f qsa_us=%.2f GBps=%.3f\n",
                   w.cutoff, w.samples, w.selected, w.trimmed, w.limited,
                   w.extra_used, w.extra, w.extra_ready, w.extra_bytes, w.extra_saved,
                   w.ns[0]*.001, w.ns[1]*.001, w.bytes_per_ns);
        if (reader.demand_group)
            printf("[q4h_m4] parallel demand batches=%llu misses=%llu bytes=%llu saved=%llu elapsed_ms=%.3f wait_ms=%.3f drain_ms=%.3f\n",
                   reader.demand_batches, reader.demand_misses, reader.demand_bytes, reader.demand_saved,
                   reader.demand_elapsed_ms, reader.demand_wait_ms, reader.drain_ms);
        if (reader.prepared_trunks)
            printf("[q4h_m4] prepared trunks batches=%llu encode_ms=%.3f\n",
                   reader.prepared_trunks, reader.prepare_ms);
        if (const auto &f = reader.fence; f.event)
            printf("[q4h_m4] demand fence batches=%llu early=%llu lead_ms=%.3f signal_ms=%.3f completed=%llu\n",
                   f.batches, f.early, f.lead_ns * 1e-6, f.signal_ns * 1e-6, f.event.signaledValue);
        if (const auto *w = reader.warm.get()) {
            const auto &p = w->plan;
            printf("[q4h_m4] seed lookahead cap=%d passes=%llu batches=%llu used=%llu/%llu ready=%llu bytes=%llu "
                   "plan_ms=%.3f worker_ms=%.3f wait_ms=%.3f failures=%llu\n",
                   p.limit, p.passes, p.batches, p.used, p.requested, w->ready, p.bytes,
                   p.ms, w->elapsed * 1e-6, w->waited * 1e-6, p.failures + (p.queued >= 0));
        }
        if (const auto *p = reader.predictor.get())
            printf("[q4h_m4] history model wide=%d predicted=%u observed=%u history=%u observe_ms=%.3f %s\n",
                   int(p->wide), p->predicted, p->observed, p->with_history, p->observe_ms, p->model->label);
        if (reader.vacant)
            printf("[q4h_m4] vacant slots issued=%llu in_place=%llu bytes=%llu bypassed=%llu\n",
                   reader.vacant_reads, reader.in_place, reader.in_place_bytes, reader.bypassed);
        printf("[q4h_m4] read deadlines distance=%d ready=%llu late=%llu window_us=%.2f early_us=%.2f late_us=%.2f\n",
               reader.distance(), r.ready, r.late, r.copied ? r.window_ns * .001 / r.copied : 0.,
               r.ready ? r.early_ns * .001 / r.ready : 0., r.late ? r.late_ns * .001 / r.late : 0.);
        if (reader.preempt && reader.preempt->mode > 0) {
            const auto &pc = *reader.preempt;
            printf("[q4h_m4] preempt reads mode=%d chunk_kb=%zu workers=%d iopol=%d "
                   "skipped_planes=%llu aborted_chunks=%llu reclaimed_exp=%llu helped_planes=%llu "
                   "paused_chunks=%llu early_batches=%llu adaptive_skip=%llu actual_MB=%.3f saved_spec_MB=%.3f planned_MB=%.3f\n",
                   pc.mode, pc.chunk_bytes / 1024, pc.workers, pc.iopol,
                   (unsigned long long)pc.skipped_planes.load(),
                   (unsigned long long)pc.aborted_chunks.load(),
                   (unsigned long long)pc.reclaimed_experts.load(),
                   (unsigned long long)pc.helped_planes.load(),
                   (unsigned long long)pc.paused_chunks.load(),
                   (unsigned long long)pc.early_batches.load(),
                   (unsigned long long)pc.adaptive_skipped,
                   pc.actual_bytes.load() / 1e6,
                   pc.saved_spec_bytes.load() / 1e6,
                   r.read_bytes / 1e6);
        }
        printf("[q4h_m4] next reads cap=%d passes=%llu used=%llu/%llu requested=%llu reused=%llu failures=%llu join_ms=%.3f plan_ms=%.3f\n",
               n.limit, n.passes, r.copied, r.projected, r.read_bytes, r.saved_bytes, r.failures, r.waited, n.ms);
        s->next_reads.reset();
        s->next_route = {};
    } else if (s->next_route.logits) {
        const auto &n = s->next_route;
        printf("[q4h_m4] next hits cap=%d passes=%llu batches=%llu used=%llu/%llu bytes=%llu failures=%llu plan_ms=%.3f\n",
               n.limit, n.passes, n.batches, n.used, n.requested, n.bytes, n.failures, n.ms);
        s->next_route = {};
    }
    if (s->expert_io.queue) {
        const auto &io = s->expert_io;
        printf("[q4h_m4] Metal IO batches=%llu experts=%llu bytes=%llu errors=%llu\n",
               io.batches, io.experts, io.bytes, io.failures);
        s->expert_io = {};
    }
    if (s->evicted.enabled) {
        const auto &e = s->evicted;
        printf("[q4h_m4] discard victims slots=%llu advised_bytes=%llu errors=%llu ms=%.3f\n",
               e.slots, e.bytes, e.failures, e.ms);
        s->evicted = {true};
    }
    auto &idx = s->draft_index;
    if (idx.raw) {
        printf("[q4h_m4] draft index calls=%u visible=%llu selected=%llu\n",
               idx.calls, idx.scanned, idx.selected);
        idx.calls = 0;
        idx.scanned = idx.selected = 0;
    }
    s->first_head_probe = false;
    s->draft_steps = s->draft_waits = 0;
    s->draft_router_wait_ms = s->draft_output_wait_ms = 0;
    m4_end_decode_residency(s);
    auto &v = s->draft_vocab;
    if (v.weights) {
        printf("[q4h_m4] draft vocabulary prefix=%u prompt=%u punctuation=%zu rows=%u "
               "calls=%d extra_wins=%d extra_accepted=%d setup=%.2f ms\n",
               v.prefix, v.prompt, v.ids.size() - v.prompt, v.rows(),
               v.calls, v.wins, v.accepted, v.setup_ms);
        if (v.spacing_forms)
            printf("[q4h_m4] draft forms exact=%u variants=%u budget=%u\n",
                   v.prompt - v.variants, v.variants, M4DraftVocabulary::max_prompt + M4DraftVocabulary::max_punctuation);
        if (v.prompt_rows)
            printf("[q4h_m4] draft recent window=64 rows=%zu replacements=%u accepted=%u\n",
                   v.prompt_rows, v.replacements, v.retained);
        if (v.verb_hint)
            printf("[q4h_m4] draft verb replacements=%u accepted=%u\n", v.verb_changed, v.verb_kept);
        v = {};
    }
}

// Request either dense trunk views or the same number of top-ranked
// single-slot views per selected layer. Always keep normal Metal bindings.
static void m4_begin_decode_residency(id<MTLDevice> dev, q4_m4_state *s, int cap_mib, size_t avail,
                                      q4h_engine_t *eng = nullptr, int hot_slots = 0, int layers = 40) {
    constexpr size_t MiB = 1ULL << 20;
    constexpr size_t reserve = 1536 * MiB;
    if (!dev || !s || s->decode_residency || cap_mib <= 0 || avail <= reserve) return;
    if (hot_slots && (!eng || eng->all_experts_resident || hot_slots < 1 || hot_slots > 128 ||
        layers < 1 || layers > 40 || layers * hot_slots > 640 ||
        s->decode_window_slots != 1 || !s->pf_duo_two_pass || !s->pf_seeded_bytes ||
        s->pf_borrowed_slru || s->pf_n_bufs || s->pf_remaining || s->wf_active)) return;
    if (@available(iOS 18.0, macOS 15.0, *)) {
        if (![dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) return;
        const size_t cap = std::min(avail - reserve, std::min(512, cap_mib) * MiB);
        const double t0 = CFAbsoluteTimeGetCurrent();
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.label = @"Q4 trunk decode";
        desc.initialCapacity = hot_slots ? layers * hot_slots : s->dense_bufs.size();
        NSError *error = nil;
        id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:desc error:&error];
        if (!set) {
            printf("[q4h_m4] decode residency unavailable code=%ld\n", (long)error.code);
            return;
        }
        size_t bytes = 0;
        auto add_view = [&](id<MTLBuffer> view) {
            if (!view || !view.length || [set containsAllocation:view]) return false;
            const size_t cost = std::max(view.length, view.allocatedSize);
            if (cost > cap - bytes) return false;
            [set addAllocation:view];
            bytes += cost;
            return true;
        };
        auto add = [&](const M4TensorRef &ref) {
            if (ref.valid && ref.buf_idx < s->dense_bufs.size()) add_view(s->dense_bufs[ref.buf_idx]);
        };
        for (int il = 0; il < (hot_slots ? layers : Q4_N_LAYER); ++il) {
            if (hot_slots) {
                const int n = s->pf_seeded_slots[il];
                if (n < hot_slots || n != eng->layer_lru[il].n_filled) return;
                const int first = s->rank_seed_evictions ? n - hot_slots : 0;
                for (int w = first; w < first + hot_slots; ++w)
                    if (!add_view(m4_expert_window(eng, s, il, w))) return;
                continue;
            }
            const auto &L = s->layers[il];
            if (L.is_qsa) {
                add(L.attn_q); add(L.attn_k); add(L.attn_v); add(L.attn_output);
            } else {
                add(L.attn_qkv_gate); add(L.ssm_out);
            }
        }
        if (!bytes) return;
        [set commit];
        if (set.allocatedSize > cap || (hot_slots && set.allocationCount != size_t(layers * hot_slots))) return;
        [set requestResidency];
        s->decode_residency = set;
        s->hot_slots = hot_slots;
        s->hot_layers = hot_slots ? layers : 0;
        printf("[q4h_m4] %s residency views=%lu bytes=%zu cap=%zu setup=%.2f ms\n",
               hot_slots ? "expert" : "decode", (unsigned long)set.allocationCount,
               bytes, cap, (CFAbsoluteTimeGetCurrent() - t0) * 1000);
    }
}

static void m4_warm_dense_mmap(const q4h_engine_t *eng, const q4_m4_state *s) {
    if (!s) return;
    struct BufSpan { const uint8_t *p; size_t len; };
    std::vector<BufSpan> spans;
    spans.reserve(s->dense_bufs.size() + 36);
    auto push_chunked = [&](const uint8_t *base, size_t total) {
        if (!base || total == 0) return;
        constexpr size_t kChunk = 16ULL * 1024ULL * 1024ULL;
        for (size_t off = 0; off < total; off += kChunk) {
            spans.push_back({ base + off, std::min(kChunk, total - off) });
        }
    };
    for (id<MTLBuffer> db : s->dense_bufs) {
        if (db && db.length > 0) push_chunked((const uint8_t *)db.contents, db.length);
    }
    if (s->buf_draft_q40 && s->buf_draft_q40.length > 0) {
        push_chunked((const uint8_t *)s->buf_draft_q40.contents, s->buf_draft_q40.length);
    }
    if (eng && eng->buf_small && eng->buf_small.length > 0) {
        push_chunked((const uint8_t *)eng->buf_small.contents, eng->buf_small.length);
    }
    const size_t n_db = spans.size();
    if (n_db == 0) return;
    bool seq_single = false;
#if !TARGET_OS_IPHONE
    if (s->gguf_mmap_fd >= 0) {
        struct statfs sfs{};
        if (::fstatfs(s->gguf_mmap_fd, &sfs) == 0 && strcmp(sfs.f_fstypename, "apfs") != 0) {
            seq_single = true;
        }
    }
#endif
    const BufSpan *sp = spans.data();
    if (seq_single) {
        // macOS exFAT issues single 16 KiB USB reads per mmap page fault (~7 MB/s), whereas 4 MiB pread()
        // streams at 125-276 MB/s and populates the exact same OS Unified Buffer Cache pages.
        const uint8_t *gbase = (const uint8_t *)s->gguf_mmap_ptr;
        const uint8_t *gend  = gbase ? (gbase + s->gguf_mmap_size) : nullptr;
        struct FileSpan { size_t off; size_t len; const uint8_t *ptr; };
        std::vector<FileSpan> gguf_spans;
        std::vector<BufSpan> other_spans;
        for (const auto &sp_i : spans) {
            if (gbase && sp_i.p >= gbase && sp_i.p + sp_i.len <= gend) {
                gguf_spans.push_back({ (size_t)(sp_i.p - gbase), sp_i.len, sp_i.p });
            } else {
                other_spans.push_back(sp_i);
            }
        }
        std::sort(gguf_spans.begin(), gguf_spans.end(), [](const FileSpan &a, const FileSpan &b) { return a.off < b.off; });
        std::vector<FileSpan> merged;
        for (const auto &fs : gguf_spans) {
            if (!merged.empty() && fs.off <= merged.back().off + merged.back().len) {
                size_t new_end = std::max(merged.back().off + merged.back().len, fs.off + fs.len);
                merged.back().len = new_end - merged.back().off;
            } else {
                merged.push_back(fs);
            }
        }
        constexpr size_t kChunk = 4ULL << 20;
        std::vector<uint8_t> scratch(kChunk);
        const size_t pg = (size_t)vm_kernel_page_size;
        std::vector<char> mc_vec;
        for (const auto &ms : merged) {
            if (g_q4h_init_cancel.load(std::memory_order_relaxed)) break;
            const size_t npg = (ms.len + pg - 1) / pg;
            if (mc_vec.size() < npg) mc_vec.resize(npg);
            size_t res_pg = 0;
            if (::mincore((void *)ms.ptr, ms.len, mc_vec.data()) == 0) {
                for (size_t p = 0; p < npg; p++) if (mc_vec[p] & 1) res_pg++;
            }
            if (npg > 0 && (double)res_pg / (double)npg >= 0.95) continue;
            size_t pos = 0;
            while (pos < ms.len && !g_q4h_init_cancel.load(std::memory_order_relaxed)) {
                const size_t n = std::min(kChunk, ms.len - pos);
                ssize_t r = ::pread(s->gguf_mmap_fd, scratch.data(), n, (off_t)(ms.off + pos));
                if (r <= 0) break;
                pos += (size_t)r;
            }
        }
        uint64_t acc = 0;
        for (const auto &os : other_spans) {
            if (g_q4h_init_cancel.load(std::memory_order_relaxed)) break;
            for (size_t off = 0; off < os.len; off += 16384) acc += os.p[off];
        }
        static volatile uint64_t s_seq_sink = 0;
        s_seq_sink ^= acc;
    } else {
        std::atomic<uint64_t> sink{0};
        std::atomic<uint64_t> *sink_p = &sink;
        dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            uint64_t acc = 0;
            for (size_t b = w; b < n_db; b += 8) {
                const uint8_t *p = sp[b].p;
                size_t len = sp[b].len;
                for (size_t off = 0; off < len; off += 16384) acc += p[off];
            }
            sink_p->fetch_add(acc, std::memory_order_relaxed);
        });
    }
    if (s->lock_slab & 4) {
        const double t0 = CFAbsoluteTimeGetCurrent();
        size_t bytes = 0, failures = 0;
        for (size_t b = 0; b < n_db; ++b) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(sp[b].p) & ~uintptr_t(vm_page_size - 1);
            const uintptr_t e = (reinterpret_cast<uintptr_t>(sp[b].p) + sp[b].len + vm_page_size - 1) &
                                ~uintptr_t(vm_page_size - 1);
            if (::mlock(reinterpret_cast<void *>(a), e - a)) ++failures; else bytes += e - a;
        }
        printf("[q4h_m4] dense lock MiB=%.1f failures=%zu errno=%d ms=%.2f\n", bytes / 1048576.0, failures,
               failures ? errno : 0, (CFAbsoluteTimeGetCurrent() - t0) * 1000);
    }
}

static size_t m4_compute_max_pf_layer_bytes(const q4h_engine_t *eng) {
    constexpr size_t kAlign = 16384;
    size_t max_sz = 0;
    for (int il = 0; il < 40; il++) {
        const auto &L = eng->layers[il];
        size_t cur = 0;
        const uint64_t offs[3] = { L.gate_off, L.up_off, L.down_off };
        const size_t   nbs[3]  = { (size_t)Q4_N_EXP * L.gate_exp_bytes,
                                   (size_t)Q4_N_EXP * L.up_exp_bytes,
                                   (size_t)Q4_N_EXP * L.down_exp_bytes };
        for (int p = 0; p < 3; p++) {
            size_t lead = (size_t)(offs[p] & (kAlign - 1));
            size_t al_sz = (lead + nbs[p] + kAlign - 1) & ~(kAlign - 1);
            cur += al_sz;
        }
        if (cur > max_sz) max_sz = cur;
    }
    return (max_sz + kAlign - 1) & ~(kAlign - 1);
}

static void m4_pf_release(q4_m4_state *s) {
    const bool do_purge = !s->pf_borrowed_slru;
    for (int i = 0; i < 2; i++) {
        s->pf_tail_seed[i] = {};
        if (s->pf_slots[i].grp) {
            dispatch_group_wait(s->pf_slots[i].grp, DISPATCH_TIME_FOREVER);
        }
        // A retained buffer must never become purgeable while it is still
        // in use, even after the last prefill command buffer has finished.
        const bool retained = s->tail_planes[i].buf && s->tail_planes[i].buf == s->pf_slots[i].buf;
        m4_purge_and_nil(s->pf_slots[i].buf, do_purge && !retained);
        s->pf_slots[i].mem = nullptr;
        s->pf_slots[i].cap = 0;
        s->pf_slots[i].il  = -1;
        s->pf_slots[i].ok.store(false, std::memory_order_relaxed);
    }
    s->pf_n_bufs = 0;
}

static int m4_pf_alloc(q4h_engine_t *eng, q4_m4_state *s, int want_bufs, uint8_t *borrowed_base = nullptr) {
    if (want_bufs <= 0) return 0;
    if (s->pf_max_layer_sz == 0) s->pf_max_layer_sz = m4_compute_max_pf_layer_bytes(eng);
    size_t sz = s->pf_max_layer_sz;
    int got = 0;
    for (int i = 0; i < want_bufs && i < 2; i++) {
        if (!s->pf_slots[i].grp) s->pf_slots[i].grp = dispatch_group_create();
        id<MTLBuffer> buf = nil;
        if (borrowed_base) {
            buf = [eng->dev newBufferWithBytesNoCopy:(borrowed_base + (size_t)i * sz)
                                              length:sz
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
        } else {
            // 16 KiB VM-aligned mmap+NoCopy+munmap -> 100% immediate phys_footprint reclaim on release!
            buf = m4_alloc_reclaimable_buf(eng->dev, sz);
        }
        if (!buf) break;
        s->pf_slots[i].mem = buf.contents;
        s->pf_slots[i].cap = sz;
        s->pf_slots[i].buf = buf;
        s->pf_slots[i].il  = -1;
        s->pf_slots[i].ok.store(false, std::memory_order_relaxed);
        got++;
    }
    s->pf_n_bufs = got;
    return got;
}

static void m4_pf_prepare_and_dispatch(q4h_engine_t *eng, q4_m4_state *s, int il, int slot_idx, id<MTLCommandBuffer> wait_cb) {
    if (slot_idx < 0 || slot_idx >= s->pf_n_bufs || il < 0 || il >= 40) return;
    M4PrefetchSlot *ps = &s->pf_slots[slot_idx];
    dispatch_group_wait(ps->grp, DISPATCH_TIME_FOREVER);
    ps->il = il;
    ps->ok.store(false, std::memory_order_relaxed);

    constexpr size_t kAlign = 16384;
    const auto &L = eng->layers[il];
    struct ReadTensor { uint64_t al_off; size_t al_sz; size_t dst_off; };
    ReadTensor rt[3];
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
        if (al_off + al_sz > s->gguf_mmap_size) al_sz = (size_t)(s->gguf_mmap_size - al_off);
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
    ReadTensor r0 = rt[0], r1 = rt[1], r2 = rt[2];

    // Capture layer's dense mmap views so background thread re-warms them if UBC ever evicted pages during decode!
    struct DenseSpan { const uint8_t *p; size_t len; };
    std::vector<DenseSpan> d_spans;
    {
        const auto &DL = s->layers[il];
        uint16_t bidxs[8];
        int nb = 0;
        auto add_ref = [&](const M4TensorRef &r) {
            if (!r.valid || r.buf_idx >= s->dense_bufs.size()) return;
            for (int k = 0; k < nb; k++) if (bidxs[k] == r.buf_idx) return;
            if (nb < 8) bidxs[nb++] = r.buf_idx;
        };
        if (!DL.is_qsa) { add_ref(DL.attn_qkv_gate); add_ref(DL.ssm_out); }
        else            { add_ref(DL.attn_q); add_ref(DL.attn_k); add_ref(DL.attn_v); add_ref(DL.attn_output); }
        add_ref(DL.sh_gate); add_ref(DL.sh_up); add_ref(DL.sh_down);
        d_spans.reserve(nb);
        for (int k = 0; k < nb; k++) {
            id<MTLBuffer> db = s->dense_bufs[bidxs[k]];
            if (db && db.length > 0) d_spans.push_back({ (const uint8_t *)db.contents, db.length });
        }
    }

    auto run_io = ^{
        constexpr size_t kChunk = 2ULL * 1024ULL * 1024ULL;
        struct SubJob { uint64_t off; size_t sz; uint8_t *dst; };
        std::vector<SubJob> subs;
        subs.reserve(160);
        const ReadTensor arr[3] = { r0, r1, r2 };
        for (int p = 0; p < 3; p++) {
            for (size_t o = 0; o < arr[p].al_sz; o += kChunk) {
                size_t len = std::min(kChunk, arr[p].al_sz - o);
                subs.push_back({ arr[p].al_off + o, len, dst_base + arr[p].dst_off + o });
            }
        }
        std::atomic<bool> ok{true};
        std::atomic<size_t> next_idx{0};
        const size_t n_sub = subs.size();
        const SubJob *sp = subs.data();
        std::atomic<bool> *ok_p = &ok;
        std::atomic<size_t> *np = &next_idx;
        dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t) {
            while (ok_p->load(std::memory_order_relaxed)) {
                size_t idx = np->fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_sub) break;
                const SubJob &sj = sp[idx];
                size_t done = 0;
                while (done < sj.sz) {
                    ssize_t n = ::pread(fd, sj.dst + done, sj.sz - done, (off_t)(sj.off + done));
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) { ok_p->store(false, std::memory_order_relaxed); break; }
                    done += (size_t)n;
                }
            }
        });
        volatile uint64_t d_acc = 0;
        for (const auto &ds : d_spans) {
            for (size_t off = 0; off < ds.len; off += 16384) d_acc += ds.p[off];
        }
        (void)d_acc;
        ps->ok.store(ok.load(std::memory_order_relaxed), std::memory_order_release);
    };

    if (wait_cb) {
        // Race-free 1-buf overlap: enter group synchronously BEFORE committing wait_cb!
        dispatch_group_enter(ps->grp);
        dispatch_group_t grp = ps->grp;
        [wait_cb addCompletedHandler:^(id<MTLCommandBuffer>) {
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                run_io();
                dispatch_group_leave(grp);
            });
        }];
    } else {
        dispatch_group_async(ps->grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), run_io);
    }
}

static void m4_pf_start(q4h_engine_t *eng, q4_m4_state *s, int il, int slot_idx) {
    m4_pf_prepare_and_dispatch(eng, s, il, slot_idx, nil);
}

static bool m4_pf_wait(q4_m4_state *s, int il, int slot_idx, double &wait_ms) {
    if (slot_idx < 0 || slot_idx >= s->pf_n_bufs) return false;
    M4PrefetchSlot *ps = &s->pf_slots[slot_idx];
    if (ps->il != il) return false;
    double tw0 = CFAbsoluteTimeGetCurrent();
    dispatch_group_wait(ps->grp, DISPATCH_TIME_FOREVER);
    wait_ms = (CFAbsoluteTimeGetCurrent() - tw0) * 1000.0;
    return ps->ok.load(std::memory_order_acquire);
}

// Once layer 3 has run, both layer 1 PLE projections are dead. On the
// final independent pass only, keep just enough scratch for one draft
// catch-up batch. The full residual buffer becomes the saved hidden state.
static void m4_trim_final_ple(q4h_engine_t *eng, q4_m4_state *s) {
    if (s->pf_remaining || s->pf_borrowed_slru || s->wf_active || s->ple_pending ||
        s->pf_ple_trimmed || s->scratch_cap_T <= M4_MAX_T) return;
    const size_t bytes = size_t(Q4_MAX_T) * Q4_HC_DIM * sizeof(float);
    if (eng->buf_ple_key.length <= bytes || eng->buf_ple_key.length != eng->buf_res_hc.length) return;
    id<MTLBuffer> small = [eng->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!small) return;
    const size_t released = eng->buf_ple_key.length + eng->buf_ple_val.length - bytes;
    m4_purge_and_nil(eng->buf_ple_key);
    m4_purge_and_nil(eng->buf_ple_val);
    eng->buf_ple_key = small;
    s->pf_ple_trimmed = true;
    printf("[q4h_hybrid_pf] released %.1f MiB of final PLE scratch\n", released / 1048576.0);
}

// The packed expert dispatch reuses the logit storage. Sample after
// routing completes and before that dispatch, once for each final layer.
static void m4_capture_router_seed(q4h_engine_t *eng, q4_m4_state *s, int il, int T,
                                    const int32_t *routes) {
    auto &plan = s->pf_router_seed;
    if (!plan.extra_limit || s->pf_remaining || s->pf_borrowed_slru || s->wf_active ||
        !s->pf_duo_two_pass || !s->duo_long || T < s->pf_seed_window ||
        eng->buf_router_logits.length < size_t(T) * Q4_N_EXP * sizeof(float)) return;
    const double start = CFAbsoluteTimeGetCurrent();
    plan.capture(il, T, s->pf_seed_window, (const float *)eng->buf_router_logits.contents, routes);
    plan.ms += (CFAbsoluteTimeGetCurrent() - start) * 1000;
}

static int m4_seed_room(const q4_m4_state *s, const layer_exp_info &L, int n) {
    const size_t avail = m4_avail_memory_bytes();
    if (avail <= s->pf_seed_reserve || !L.slot_bytes) return 0;
    return (int)std::min<size_t>(n, (avail - s->pf_seed_reserve) / L.slot_bytes);
}

// The caller has checked the source layer, empty destination, slot count,
// memory reserve and bounds of the independent expert arena.
static void m4_copy_seed(q4h_engine_t *eng, q4_m4_state *s, int il, int *ids, int n, int T) {
    auto &lru = eng->layer_lru[il];
    const auto &L = eng->layers[il];
    const auto &ps = s->pf_slots[il & 1];
    // All seeded experts start in the same frequency class. Fill the
    // least frequent first so ClassLRU evicts those before the hottest.
    if (s->rank_seed_evictions) std::reverse(ids, ids + n);
    auto src = static_cast<const uint8_t *>(ps.mem);
    auto base = static_cast<uint8_t *>(eng->slru_mem) + L.slab_byte_off;
    for (int i = 0; i < n; ++i) {
        int e = ids[i];
        bool hit = false;
        int slot = lru.acquire(e, 1.0f, hit);
        auto dst = base + slot * L.slot_bytes;
        memcpy(dst + L.slot_off_gate, src + ps.off_gate + e * L.gate_exp_bytes, L.gate_exp_bytes);
        memcpy(dst + L.slot_off_up,   src + ps.off_up   + e * L.up_exp_bytes,   L.up_exp_bytes);
        memcpy(dst + L.slot_off_down, src + ps.off_down + e * L.down_exp_bytes, L.down_exp_bytes);
    }
    lru.end_batch(T);
    if ((s->lock_slab & 1) && s->lock_range(base, size_t(n) * L.slot_bytes)) {
        s->lock_slots[il] = n;
    }
    s->pf_seeded_bytes += n * L.slot_bytes;
    s->pf_seeded_slots[il] = n;
    if (s->prepare_decode_windows && s->decode_window_slots && !s->pf_borrowed_slru) {
        // Prepare only complete windows backed by freshly written slots.
        // Missing views and any partial final window are handled at decode.
        for (int w = 0; w < n / s->decode_window_slots; ++w) {
            if (!m4_expert_window(eng, s, il, w)) break;
            ++s->prepared_windows;
        }
    }
}

// The final prefill tile still has all expert weights in the ping-pong
// buffer. Copy only the most frequent recent routes into empty decode
// slots while the GPU reads the same weights. Never touch the borrowed
// arena or evict warm slots. The last two layers can wait until the
// large scratch buffers are released, before losing the source weights.
static void m4_seed_decode_cache(q4h_engine_t *eng, q4_m4_state *s, int il,
                                 const int32_t *routes, int T) {
    if (!s->pf_seed_limit || s->pf_remaining != 0 || !s->pf_borrow_start ||
        s->pf_n_bufs != 2 || il < 0 || il >= 40 || T <= 0) return;
    const auto &ps = s->pf_slots[il & 1];
    if (ps.il != il || !ps.ok.load(std::memory_order_acquire)) return;
    if (il == 3) {
        const char *trim = getenv("Q4H_TRIM_PLE");
        if (trim ? atoi(trim) != 0 : s->pf_duo_two_pass) m4_trim_final_ple(eng, s);
    }
    auto &lru = eng->layer_lru[il];
    const auto &L = eng->layers[il];
    if (lru.n_filled || L.slab_byte_off >= s->pf_borrow_start || !L.slot_bytes) return;
    auto &plan = s->pf_router_seed;
    const bool extended = plan.extra_limit && plan.layer == il && plan.rows == s->pf_seed_window &&
                          T >= plan.rows;
    const bool diverse = extended && eng->diverse_slots && q4h_diverse_layer(il) &&
                         s->pf_duo_two_pass && !s->pf_borrowed_slru && !s->wf_active &&
                         !plan.fill_percent && !s->tail_layers && lru.n_slots == eng->diverse_slots;
    int n = std::min({diverse ? eng->diverse_slots : s->pf_seed_limit, lru.n_slots,
                      int((s->pf_borrow_start - L.slab_byte_off) / L.slot_bytes)});
    if (n <= 0) return;
#if !Q4H_ROUTE_TRACE
    if (extended && il >= 40 - s->tail_layers && s->pf_duo_two_pass && s->pf_warm_decode &&
        !s->pf_borrowed_slru && !s->wf_active && s->decode_window_slots == 1 &&
        !eng->all_experts_resident && !plan.fill_percent && !s->decode_reads &&
        m4_avail_memory_bytes() >= s->pf_seed_reserve) {
        if (s->tail_planes[il - 38].retain_layer(il, ps, L)) {
            const char *views = getenv("Q4H_RETAIN_EXPERT_VIEWS");
            s->tail_planes[il - 38].sliced = views && !strcmp(views, "1");
            // No cache copies for this layer. Its unoccupied LRU can still
            // service ordinary reads after the retained buffer is released.
            plan.layer = -1;
            return;
        }
    }
#endif
    if (extended) n = plan.initial_limit(lru.n_slots, n);
    const int now = m4_seed_room(s, L, n);
    const bool defer = now < n && il >= 38 && extended && (plan.extra_limit > 4 || diverse) &&
                       s->pf_duo_two_pass && s->pf_warm_decode && !s->pf_borrowed_slru &&
                       !s->wf_active && s->scratch_cap_T > M4_MAX_T;
    if (!defer) n = now;
    if (!n) return;

    int count[Q4_N_EXP] = {}, ids[Q4_N_EXP], used = 0;
    for (int i = T * Q4_TOP_K - 1; i >= std::max(0, T - s->pf_seed_window) * Q4_TOP_K; --i) {
        int e = routes[i];
        if ((unsigned)e >= Q4_N_EXP) return;
        if (count[e]++ == 0) ids[used++] = e;
    }
    const int slot_budget = n;
    const int selected = std::min(n, used);
    // Five votes for a selected expert, one for ranks 9 through 16.
    const int scale = extended ? 5 : 1;
    if (extended) {
        for (int e = 0; e < Q4_N_EXP; ++e) {
            if (!count[e] && plan.near_count[e]) ids[used++] = e;
            count[e] = scale * count[e] + plan.near_count[e];
        }
        // In the larger layers admit all ranked candidates up to the
        // physical limit. Do not fill an unused slot with a zero-vote ID.
        n = diverse ? std::min(n, used) : std::min({n, used, selected + plan.extra_limit});
        if (!defer) {
            ++plan.layers;
            plan.extra_slots += n - selected;
        }
        plan.layer = -1;
    }
    // A recent route has twice the weight of a matching passage route.
    // Keep the original cap, layer budget and available-memory guard.
    auto *passage = s->pf_passage.get();
    if (passage && il < M4PassageSeed::layers && passage->captured[il] == M4PassageSeed::span) {
        const int before = std::min(n, used);
        for (int e = 0; e < Q4_N_EXP; ++e) {
            const int bonus = passage->counts[il][e];
            if (!count[e] && bonus) ids[used++] = e;
            count[e] = 2 * count[e] + scale * bonus;
        }
        n = std::min({slot_budget, used, before + (passage->rerank_only ? 0 : 16)});
        ++passage->seeded_layers;
        passage->extra_slots += n - before;
    }
    n = std::min(n, used);
    std::partial_sort(ids, ids + n, ids + used, [&](int a, int b) {
        return count[a] != count[b] ? count[a] > count[b] : a < b;
    });
    if (defer) {
        auto &tail = s->pf_tail_seed[il - 38];
        tail.rows = T;
        tail.selected = selected;
        tail.count = n;
        std::copy_n(ids, n, tail.ids);
        return;
    }
    m4_copy_seed(eng, s, il, ids, n, T);
}

static void m4_finish_tail_seed(q4h_engine_t *eng, q4_m4_state *s) {
    if (!s->pf_tail_seed[0].count && !s->pf_tail_seed[1].count) return;
    const double begin = CFAbsoluteTimeGetCurrent();
    int layers = 0, requested = 0, filled = 0;
    for (int i = 0; i < 2; ++i) {
        auto &tail = s->pf_tail_seed[i];
        if (!tail.count) continue;
        const int il = 38 + i;
        const int count = tail.count;
        tail.count = 0;
        requested += count;
        const auto &ps = s->pf_slots[i];
        const auto &L = eng->layers[il];
        const auto &lru = eng->layer_lru[il];
        if (s->pf_n_bufs != 2 || s->pf_borrowed_slru || s->pf_remaining || s->wf_active ||
            s->scratch_cap_T > M4_MAX_T || !s->pf_warm_decode || !s->pf_duo_two_pass ||
            !ps.mem || ps.il != il || !ps.ok.load(std::memory_order_acquire) ||
            lru.n_filled || count > lru.n_slots || !L.slot_bytes ||
            L.slab_byte_off >= s->pf_borrow_start ||
            size_t(count) > (s->pf_borrow_start - L.slab_byte_off) / L.slot_bytes) continue;
        const int n = m4_seed_room(s, L, count);
        if (!n) continue;
        m4_copy_seed(eng, s, il, tail.ids, n, tail.rows);
        ++s->pf_router_seed.layers;
        s->pf_router_seed.extra_slots += std::max(0, n - tail.selected);
        ++layers;
        filled += n;
    }
    printf("[q4h_hybrid_pf] tail seed layers=%d filled=%d requested=%d ms=%.3f\n",
           layers, filled, requested, (CFAbsoluteTimeGetCurrent() - begin) * 1000);
}

// The last pass inserts its selected experts into empty layer caches in
// frequency order. During draft KV catch-up no trunk routes or slots change.
// Read only seeded pages, leaving the cache contents and replacement order intact.
static std::pair<size_t, size_t> m4_warm_seed_range(
        const q4h_engine_t *eng, const q4_m4_state *s, int il, int limit) {
    if (il < 0 || il >= 40 || limit <= 0 || !eng->slru_mem || s->pf_borrowed_slru) return {};
    const auto &lru = eng->layer_lru[il];
    const auto &L = eng->layers[il];
    const int n = s->pf_seeded_slots[il];
    if (n <= 0 || n != lru.n_filled || n > lru.n_slots || !L.slot_bytes ||
        L.slab_byte_off >= eng->slru_bytes ||
        L.slot_bytes > (eng->slru_bytes - L.slab_byte_off) / n) return {};
    const int take = std::min(n, limit);
    const int first = s->rank_seed_evictions ? n - take : 0;
    return {L.slab_byte_off + first * L.slot_bytes, take * L.slot_bytes};
}

static size_t m4_warm_seed_pages(const q4h_engine_t *eng, const q4_m4_state *s, int limit) {
    if (limit <= 0 || !s->pf_duo_two_pass || !s->pf_seeded_bytes ||
        m4_avail_memory_bytes() < s->pf_seed_reserve) return 0;
    // Each worker visits independent ranges. Finish on the early layers,
    // which will be used first. Include partial pages at either end.
    const auto *slab = static_cast<const volatile uint8_t *>(eng->slru_mem);
    std::atomic<size_t> total{0};
    auto *bytes = &total;
    dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t worker) {
        constexpr size_t page = 16384;
        size_t len = 0;
        for (int il = 39 - int(worker); il >= 0; il -= 4) {
            const auto [start, size] = m4_warm_seed_range(eng, s, il, limit);
            if (!size) continue;
            len += size;
            for (size_t off = start; off < start + size; off = (off & ~(page - 1)) + page)
                (void)slab[off];
        }
        bytes->fetch_add(len, std::memory_order_relaxed);
    });
    return total.load(std::memory_order_relaxed);
}

// The final trunk pass has finished writing its K/V buffers. The draft
// catch-up runs concurrently on a separate attention layer. Validate all
// ranges before touching any pages and leave unused context demand-paged.
static size_t m4_warm_attention_pages(const q4_m4_state *s, int pos0, int T, size_t avail) {
    if (!s->duo_long || !s->pf_duo_two_pass || s->pf_borrowed_slru ||
        avail < s->pf_seed_reserve || pos0 < 0 || T <= 0 || pos0 > s->max_ctx ||
        T > s->max_ctx - pos0) return 0;
    constexpr int trunk = M4_N_QSA - 1;
    const size_t size = size_t(pos0 + T) * 2 * 256 * sizeof(uint16_t);
    const auto &draft = s->layers[40];
    if (!draft.is_qsa || draft.qsa_idx < 0 || draft.qsa_idx >= M4_N_QSA) return 0;
    bool seen[M4_N_QSA] = {};
    seen[draft.qsa_idx] = true;
    const volatile uint8_t *spans[2 * trunk];
    int n = 0;
    for (int il = 0; il < 40; ++il) {
        const auto &layer = s->layers[il];
        if (!layer.is_qsa) continue;
        const int q = layer.qsa_idx;
        if (q < 0 || q >= M4_N_QSA || seen[q]) return 0;
        seen[q] = true;
        for (id<MTLBuffer> b : {s->qsa_k[q], s->qsa_v[q]}) {
            if (b.length < size || b.storageMode != MTLStorageModeShared || !b.contents ||
                b == s->qsa_k[draft.qsa_idx] || b == s->qsa_v[draft.qsa_idx]) return 0;
            spans[n++] = static_cast<const volatile uint8_t *>(b.contents);
        }
    }
    if (n != 2 * trunk) return 0;
    const auto *data = spans;
    dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t worker) {
        constexpr size_t page = 16384;
        for (int i = n - 1 - int(worker); i >= 0; i -= 4) {
            const auto *base = data[i];
            (void)base[0];
            for (size_t off = page - (uintptr_t(base) & (page - 1)); off < size; off += page)
                (void)base[off];
        }
    });
    return size * n;
}

static id<MTLBuffer> m4_ensure_buf_slru(q4h_engine_t *eng) {
    if (!eng || !eng->slru_mem || !eng->slru_bytes) return nil;
    if (!eng->buf_slru) {
        eng->buf_slru = [eng->dev newBufferWithBytesNoCopy:eng->slru_mem
                                                   length:eng->slru_bytes
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
    }
    return eng->buf_slru;
}

// Only slots below n_filled can be referenced by the decode route plan.
// Round the mapping outwards to pages and retain a small number of spare
// slots (capped at active_slots so trimmed cold tails stay unmapped from IOGPU).
static id<MTLBuffer> m4_decode_layer_view(q4h_engine_t *eng, q4_m4_state *s, int il,
                                          size_t &slab_off) {
    const auto &lru = eng->layer_lru[il];
    const auto &L = eng->layers[il];
    if (!lru.n_filled || !L.slot_bytes) return nil;
    constexpr size_t pageMask = 16383;
    const size_t start = L.slab_byte_off & ~pageMask;
    const size_t lead = L.slab_byte_off - start;
    const size_t need = lead + size_t(lru.n_filled) * L.slot_bytes;
    const int cap_slots = std::max(lru.n_filled, std::min(lru.n_slots, lru.active_slots > 0 ? lru.active_slots : lru.n_slots));
    const size_t cap_bytes = (lead + size_t(cap_slots) * L.slot_bytes + pageMask) & ~pageMask;
    id<MTLBuffer> view = s->decode_slabs[il];
    if (!view || view.length < need || view.length > cap_bytes) {
        int slots = std::min(cap_slots, (lru.n_filled + 15) & ~15);
        size_t bytes = (lead + size_t(slots) * L.slot_bytes + pageMask) & ~pageMask;
        if (start >= eng->slru_bytes || bytes > eng->slru_bytes - start) return nil;
        s->decode_slabs[il] = nil;
        view = [eng->dev newBufferWithBytesNoCopy:(uint8_t *)eng->slru_mem + start
                                          length:bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!view) return nil;
        s->decode_slabs[il] = view;
    }
    slab_off = lead;
    return view;
}

static inline void m4_encode_layer_prefix(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, int T, bool save_gdn_rb, bool cpu_ple_value = false);

// A non-nil next_trunk belongs to the next GPU layer. End the expert encoder
// but let that layer append its work and commit both encoders together.
// The optional block may append commands synchronously during the read.
// The caller normally submits after the join. With a demand event we may
// submit here once all encoders are finished and the GPU wait is in place.
using M4AppendTrunk = void (^)(id<MTLCommandBuffer>);
static void m4_run_ffn_shexp_and_moe_async(q4h_engine_t *eng, q4_m4_state *s, int il, int T,
        bool use_seq_pf = false, bool seed_slru_from_pf = false, id<MTLCommandBuffer> next_trunk = nil,
        M4AppendTrunk append_trunk = nil, M4TrunkSubmission *submission = nullptr) {
    const bool is_mtp = (il == 40);
    const auto &L = eng->layers[il];
    uint8_t *raw_slab = is_mtp ? (uint8_t *)eng->mtp_slru_mem : (uint8_t *)eng->slru_mem;
    uint8_t *slab_mem = raw_slab ? (raw_slab + L.slab_byte_off) : nullptr;
    id<MTLBuffer> slab_buf = is_mtp ? eng->buf_mtp_slru : eng->buf_slru;
    layer_class_lru &lru = eng->layer_lru[il];
    auto *planes = !use_seq_pf && !s->pf_n_bufs && T > 0 && T <= M4_MAX_VERIFY_T &&
        s->has_tail(il) ? &s->tail_planes[il - 38] : nullptr;
    const int    n_pool_slots  = planes ? Q4_N_EXP : lru.n_slots;
    const int    previous_filled = lru.n_filled;
    const size_t slot_bytes    = L.slot_bytes;
    const size_t slot_off_gate = L.slot_off_gate;
    const size_t slot_off_up   = L.slot_off_up;
    const size_t slot_off_down = L.slot_off_down;

    const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents;
    id<MTLBuffer> ids_buf = eng->buf_r_ids;

    struct miss_job { int exp_id; int slot; const uint8_t *prefetched = nullptr; };
    int n_misses = 0;
    miss_job misses[Q4_N_EXP];
    bool slot_is_miss[Q4_N_EXP] = {};

    // V10 Fast Path: Zero-Copy Async Full-Layer Sequential SSD Prefetch + 64x32 simdgroup_half8x8 MoE MMA!
    if (use_seq_pf && !is_mtp && s->pf_n_bufs > 0) {
        const int slot_idx = (s->pf_n_bufs >= 2) ? (il & 1) : 0;
        double wait_ms = 0.0;
        if (m4_pf_wait(s, il, slot_idx, wait_ms)) {
            M4PrefetchSlot *ps = &s->pf_slots[slot_idx];
            eng->stats.ssd_bytes_read += ps->bytes;
            eng->stats.ms_ssd_io += wait_ms;
            s->stats.ms_moe_io   += wait_ms;

            const auto [ng, packed] = m4_group_prefill_routes(eng, s, il, r_ids, T);

            // Legacy caller flag is retained for ABI compatibility. Only
            // the hybrid prefill scheduler can enable safe slab seeding.
            (void)seed_slru_from_pf;

            // Ping-pong 2-buf: start prefetching il+1 IMMEDIATELY into the other buffer (overlaps MoE(il) + Trunk(il+1)!)
            if (s->pf_n_bufs >= 2 && il + 1 < 40) {
                m4_pf_start(eng, s, il + 1, (il + 1) & 1);
            }

            MoeMmArgsHost mm_args = {
                ps->off_gate, ps->off_up, ps->off_down,
                (uint64_t)L.gate_exp_bytes, (uint64_t)L.up_exp_bytes, (uint64_t)L.down_exp_bytes,
                (uint32_t)T, ng
            };

            const bool fuse_pf_ane = ((il + 1) >= 2 && (il + 1) < 40 && ((s->ane_layer_mask & (1ULL << (il + 1))) != 0));
            s->fused_next_ane_il = -1;
            s->fused_next_ane_ev = 0;

            const bool use_amx_sh = m4_can_amx_shexp(s, il, T);
            if (use_amx_sh) m4_amx_shexp_launch(eng, s, il, T);
            id<MTLCommandBuffer> moe_cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [moe_cb computeCommandEncoder];
            if (!use_amx_sh) m4_encode_shexp(eng, s, enc, il, T);
            m4_encode_moe_mm_slice(eng, s, enc, il, T, ps->buf, mm_args, 0, ng, true, 0, packed);
            if (fuse_pf_ane && !use_amx_sh) {
                m4_encode_hc_mix(eng, s, enc, il + 1, false, T, 0, /*combine_moe=*/true);
                s->fused_next_ane_il = il + 1;
                s->fused_next_ane_ev = 0;
            }
            [enc endEncoding];
            if (s->pf_n_bufs == 1 && il + 1 < 40) {
                m4_pf_prepare_and_dispatch(eng, s, il + 1, 0, moe_cb);
            }
            [moe_cb commit];
            m4_seed_decode_cache(eng, s, il, r_ids, T);
            if (use_amx_sh) {
                // Join AMX ShExp while GPU is executing moe_cb (~250 ms >> ~28 ms AMX -> 100% hidden!)
                // Guarantees buf_sh_out is 100% complete before any subsequent GPU CB reads it.
                m4_amx_shexp_wait(s);
                if (fuse_pf_ane) {
                    id<MTLCommandBuffer> hc_cb = q4h_new_cb(eng->queue);
                    id<MTLComputeCommandEncoder> henc = [hc_cb computeCommandEncoder];
                    m4_encode_hc_mix(eng, s, henc, il + 1, false, T, 0, /*combine_moe=*/true);
                    [henc endEncoding];
                    [hc_cb commit];
                    s->fused_next_ane_il = il + 1;
                    s->fused_next_ane_ev = 0;
                    moe_cb = hc_cb;
                }
            }
            s->pending_shexp_cb = nil;
            s->pending_moe_cb   = moe_cb;
            return;
        }
    }

    // V14 Zero-Thrash Heavy-First Double-Buffered Banked Read-Ahead Prefill MoE (T >= 16 when full-layer seq_pf inactive):
    //   1. Runs ShExp + ALL SLRU-HIT experts in CB_0 directly from buf_slru (ZERO evictions!) while 8-lane pread fills Bank 0
    //   2. Sorts MISS experts heavy-first (descending token count) in 32-expert banks (ascending file offset within each bank!)
    //      so long-running heavy GPU NAX blocks hide SSD read latency of the next bank, finishing the short long-tail at the end!
    //   3. Packs ALL groups once into buf_moe_grp_* so consecutive banks queue back-to-back with ZERO CPU-GPU bubbles!
    if (!eng->all_experts_resident && T >= 16) {
        uint16_t exp_cnt[Q4_N_EXP] = {};
        for (int i = 0; i < T * Q4_TOP_K; i++) {
            exp_cnt[r_ids[i]]++;
        }
        {
            int hit_exps[Q4_N_EXP], n_hit_e = 0;
            int cand_miss[Q4_N_EXP], n_cand_miss = 0;
            int fill_exps[Q4_N_EXP], fill_slots[Q4_N_EXP], n_fill_e = 0;
            int stream_exps[Q4_N_EXP], n_stream_e = 0;
            int exp_slru_slot[Q4_N_EXP];
            memset(exp_slru_slot, -1, sizeof(exp_slru_slot));

            // Exact llama-moe-cache.cpp policy: prefill (T >= 16) NEVER evicts warm decode experts!
            // It only reads HITs from buf_slru, fills genuinely EMPTY cold slots (if T < 192), and streams all other misses.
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
            // Heavy-first ordering (descending token count): longest GPU compute first to hide SSD read-ahead, long-tail last!
            std::sort(cand_miss, cand_miss + n_cand_miss, [&](int a, int b) {
                if (exp_cnt[a] != exp_cnt[b]) return exp_cnt[a] > exp_cnt[b];
                return a < b;
            });
            // On large prefill (T >= 192), NEVER grow/pollute buf_slru; on smaller prefill (16..191), ONLY fill empty slots (ZERO evictions!).
            int max_admit = (T >= 192) ? 0 : std::max(0, n_pool_slots - lru.n_filled);
            for (int i = 0; i < n_cand_miss; i++) {
                int e = cand_miss[i];
                if (n_fill_e < max_admit && lru.n_filled < n_pool_slots) {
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

            // Partition stream_exps (already heavy-first!) into banks (8 for short prefill/tight RAM -> <=16 MiB, 32 for large prefill)
            const int BANK_EXPS = (T < 192 || m4_avail_memory_bytes() < 320ULL * 1024ULL * 1024ULL) ? 8 : q4_m4_state::M4_MISS_BANK_EXPS;
            const int n_batches = (n_stream_e + BANK_EXPS - 1) / BANK_EXPS;
            for (int b = 0; b < n_batches; b++) {
                int b0 = b * BANK_EXPS;
                int b1 = std::min(n_stream_e, b0 + BANK_EXPS);
                std::sort(stream_exps + b0, stream_exps + b1);
            }

            // Build per-expert pair index ONCE for ALL T*8 pairs, then flat-pack HIT + FILL + ALL MISS BANKS!
            const bool use_mm = (T >= 32);
            const uint32_t chunk_sz = use_mm ? 32u : 8u;
            uint32_t exp_head[Q4_N_EXP], exp_cur[Q4_N_EXP];
            std::vector<uint32_t> all_tk((size_t)T * Q4_TOP_K);
            uint32_t run_all = 0;
            for (int e = 0; e < Q4_N_EXP; e++) {
                exp_head[e] = run_all;
                exp_cur[e]  = run_all;
                run_all += exp_cnt[e];
            }
            for (int t = 0; t < T; t++) {
                for (int k = 0; k < Q4_TOP_K; k++) {
                    int e = r_ids[t * Q4_TOP_K + k];
                    all_tk[exp_cur[e]++] = (uint32_t)((t << 3) | k);
                }
            }

            int32_t  *act_slots = (int32_t  *)eng->buf_moe_grp_slots.contents;
            uint32_t *pair_offs = (uint32_t *)eng->buf_moe_grp_offs.contents;
            uint32_t *pair_tk   = (uint32_t *)eng->buf_moe_grp_tk.contents;
            uint32_t total_ng = 0, total_rr = 0;
            auto append_groups = [&](const int *exps, const int *slots_override, int n_exps, uint32_t &out_start, uint32_t &out_cnt) {
                out_start = total_ng;
                for (int i = 0; i < n_exps; i++) {
                    int e = exps[i];
                    int sl = slots_override ? slots_override[i] : exp_slru_slot[e];
                    uint32_t c = exp_cnt[e];
                    memcpy(pair_tk + total_rr, all_tk.data() + exp_head[e], c * sizeof(uint32_t));
                    uint32_t off = total_rr;
                    while (c > 0) {
                        uint32_t take = (c > chunk_sz) ? chunk_sz : c;
                        act_slots[total_ng] = sl;
                        pair_offs[total_ng] = off;
                        off += take; c -= take; total_ng++;
                    }
                    total_rr = off;
                }
                pair_offs[total_ng] = total_rr;
                out_cnt = total_ng - out_start;
            };

            uint32_t g_hit_s = 0, g_hit_n = 0;
            append_groups(hit_exps, nullptr, n_hit_e, g_hit_s, g_hit_n);
            uint32_t g_fill_s = 0, g_fill_n = 0;
            if (n_fill_e > 0) append_groups(fill_exps, fill_slots, n_fill_e, g_fill_s, g_fill_n);

            int local_slots[q4_m4_state::M4_MISS_BANK_EXPS];
            for (int k = 0; k < BANK_EXPS; k++) local_slots[k] = k;
            uint32_t b_grp_s[32] = {}, b_grp_n[32] = {};
            for (int b = 0; b < n_batches; b++) {
                int b0 = b * BANK_EXPS;
                int bn = std::min(BANK_EXPS, n_stream_e - b0);
                append_groups(stream_exps + b0, local_slots, bn, b_grp_s[b], b_grp_n[b]);
            }

            const int fetch_fd = (is_mtp && eng->mtp_fd >= 0) ? eng->mtp_fd : eng->gguf_fd;
            const layer_exp_info Li = L;

            // Allocate double-buffered miss banks lazily (purged via munmap right after prefill!)
            if (n_batches > 0 && (!s->buf_miss_bank[0] || !s->buf_miss_bank[1] ||
                                  s->miss_bank_slot_bytes < slot_bytes ||
                                  s->buf_miss_bank[0].length < (size_t)BANK_EXPS * slot_bytes)) {
                size_t max_sb = slot_bytes;
                for (int l = 0; l < 40; l++) max_sb = std::max(max_sb, eng->layers[l].slot_bytes);
                s->miss_bank_slot_bytes = max_sb;
                for (int k = 0; k < 2; k++) {
                    if (!s->miss_bank_grp[k]) s->miss_bank_grp[k] = dispatch_group_create();
                    m4_purge_and_nil(s->buf_miss_bank[k]);
                    s->buf_miss_bank[k] = m4_alloc_reclaimable_buf(eng->dev, (size_t)BANK_EXPS * max_sb);
                }
            }

            auto start_bank_read = [&](int b) {
                int bk = b & 1;
                int b0 = b * BANK_EXPS;
                int bn = std::min(BANK_EXPS, n_stream_e - b0);
                uint8_t *dst_mem = (uint8_t *)s->buf_miss_bank[bk].contents;
                std::vector<int> exps_copy(stream_exps + b0, stream_exps + b0 + bn);
                eng->stats.ssd_bytes_read += (uint64_t)bn * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes);
                dispatch_group_async(s->miss_bank_grp[bk], dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                    const int *se = exps_copy.data();
                    const size_t n_jobs = (size_t)bn * 3;
                    std::atomic<size_t> next_j{0};
                    std::atomic<size_t> *np = &next_j;
                    dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t) {
                        for (;;) {
                            size_t j = np->fetch_add(1, std::memory_order_relaxed);
                            if (j >= n_jobs) break;
                            size_t m = j / 3, p = j % 3;
                            int e = se[m];
                            uint8_t *base = dst_mem + m * Li.slot_bytes;
                            if (p == 0)      ::pread(fetch_fd, base + Li.slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
                            else if (p == 1) ::pread(fetch_fd, base + Li.slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
                            else             ::pread(fetch_fd, base + Li.slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
                        }
                    });
                });
            };

            // Kick off Bank 0 async SSD read IMMEDIATELY while CPU encodes CB_0 and GPU runs ShExp + ALL SLRU-HITs!
            bool batch0_started = false;
            if (n_batches > 0 && n_fill_e == 0) {
                start_bank_read(0);
                batch0_started = true;
            }

            // Pass 0: ShExp + ALL SLRU-HIT experts (runs asynchronously on GPU concurrently with Bank 0 SSD read!)
            bool hit_is_last = (n_fill_e == 0 && n_batches == 0);
            id<MTLBuffer> v14_slab_buf = slab_buf;
            size_t v14_slab_off = L.slab_byte_off;
            if (s->decode_layer_views && !is_mtp && !eng->all_experts_resident && (g_hit_n > 0 || n_fill_e > 0)) {
                id<MTLBuffer> view = m4_decode_layer_view(eng, s, il, v14_slab_off);
                if (view) v14_slab_buf = view;
            }
            if (!v14_slab_buf && !is_mtp && (g_hit_n > 0 || n_fill_e > 0)) {
                v14_slab_buf = m4_ensure_buf_slru(eng);
                v14_slab_off = L.slab_byte_off;
            }
            MoeArgsHost a_slru = { (uint64_t)v14_slab_off, (uint64_t)slot_bytes, (uint64_t)slot_off_gate, (uint64_t)slot_off_up, (uint64_t)slot_off_down, (uint32_t)T, g_hit_n };
            MoeMmArgsHost mm_slru = {
                (uint64_t)v14_slab_off + slot_off_gate,
                (uint64_t)v14_slab_off + slot_off_up,
                (uint64_t)v14_slab_off + slot_off_down,
                (uint64_t)slot_bytes, (uint64_t)slot_bytes, (uint64_t)slot_bytes,
                (uint32_t)T, g_hit_n
            };
            id<MTLCommandBuffer> last_cb = nil;
            {
                const bool use_amx_sh = !is_mtp && m4_can_amx_shexp(s, il, T);
                if (use_amx_sh) m4_amx_shexp_launch(eng, s, il, T);
                id<MTLCommandBuffer> cb0 = q4h_new_cb(eng->queue);
                id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                if (!use_amx_sh) m4_encode_shexp(eng, s, enc0, il, T);
                if (g_hit_n > 0 || hit_is_last) {
                    if (use_mm) m4_encode_moe_mm_slice(eng, s, enc0, il, T, v14_slab_buf, mm_slru, g_hit_s, g_hit_n, hit_is_last);
                    else        m4_encode_moe_grouped_slice(eng, enc0, il, T, v14_slab_buf, a_slru, g_hit_s, g_hit_n, true, hit_is_last);
                }
                [enc0 endEncoding];
                [cb0 commit];
                last_cb = cb0;
            }
            if (hit_is_last) {
                m4_amx_shexp_wait(s);
                s->pending_shexp_cb = nil;
                s->pending_moe_cb   = last_cb;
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

                if (n_batches > 0 && !batch0_started) {
                    start_bank_read(0);
                    batch0_started = true;
                }

                bool fill_is_last = (n_batches == 0);
                a_slru.n_active  = g_fill_n;
                mm_slru.n_active = g_fill_n;
                id<MTLCommandBuffer> cb1 = q4h_new_cb(eng->queue);
                id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                if (use_mm) m4_encode_moe_mm_slice(eng, s, enc1, il, T, v14_slab_buf, mm_slru, g_fill_s, g_fill_n, fill_is_last);
                else        m4_encode_moe_grouped_slice(eng, enc1, il, T, v14_slab_buf, a_slru, g_fill_s, g_fill_n, true, fill_is_last);
                [enc1 endEncoding];
                [cb1 commit];
                last_cb = cb1;
                if (fill_is_last) {
                    s->pending_shexp_cb = nil;
                    s->pending_moe_cb   = last_cb;
                    return;
                }
            }

            // Pass 2..B: Double-buffered ping-pong Heavy-First Async Read-Ahead over miss banks!
            id<MTLCommandBuffer> bank_cb[2] = { nil, nil };
            for (int b = 0; b < n_batches; b++) {
                int bk = b & 1;
                bool is_last_batch = (b == n_batches - 1);

                double tw0 = CFAbsoluteTimeGetCurrent();
                dispatch_group_wait(s->miss_bank_grp[bk], DISPATCH_TIME_FOREVER);
                double wait_ms = (CFAbsoluteTimeGetCurrent() - tw0) * 1000.0;
                eng->stats.ms_ssd_io += wait_ms;
                s->stats.ms_moe_io   += wait_ms;

                MoeArgsHost a_st = { 0ULL, (uint64_t)slot_bytes, (uint64_t)slot_off_gate, (uint64_t)slot_off_up, (uint64_t)slot_off_down, (uint32_t)T, b_grp_n[b] };
                MoeMmArgsHost mm_st = {
                    (uint64_t)slot_off_gate, (uint64_t)slot_off_up, (uint64_t)slot_off_down,
                    (uint64_t)slot_bytes, (uint64_t)slot_bytes, (uint64_t)slot_bytes,
                    (uint32_t)T, b_grp_n[b]
                };
                id<MTLCommandBuffer> cbs = q4h_new_cb(eng->queue);
                id<MTLComputeCommandEncoder> encs = [cbs computeCommandEncoder];
                if (use_mm) m4_encode_moe_mm_slice(eng, s, encs, il, T, s->buf_miss_bank[bk], mm_st, b_grp_s[b], b_grp_n[b], is_last_batch);
                else        m4_encode_moe_grouped_slice(eng, encs, il, T, s->buf_miss_bank[bk], a_st, b_grp_s[b], b_grp_n[b], true, is_last_batch);
                [encs endEncoding];
                [cbs commit];
                bank_cb[bk] = cbs;
                last_cb     = cbs;

                // Start async read of next bank (b+1) into the OTHER bank buffer immediately!
                if (!is_last_batch) {
                    int nbk = (b + 1) & 1;
                    if (bank_cb[nbk]) {
                        [bank_cb[nbk] waitUntilCompleted];
                        if (bank_cb[nbk].GPUEndTime > bank_cb[nbk].GPUStartTime) {
                            s->stats.ms_moe_gpu += (bank_cb[nbk].GPUEndTime - bank_cb[nbk].GPUStartTime) * 1000.0; s->site_ms[2] += (bank_cb[nbk].GPUEndTime - bank_cb[nbk].GPUStartTime) * 1000.0;
                        }
                        bank_cb[nbk] = nil;
                    }
                    start_bank_read(b + 1);
                }
            }
            m4_amx_shexp_wait(s);
            // Note: bank_cb[(n_batches-2)&1] (if any) will finish before next layer's CB_0; collect last_cb on next layer!
            s->pending_shexp_cb = (n_batches >= 2) ? bank_cb[(n_batches - 2) & 1] : nil;
            s->pending_moe_cb   = last_cb;
            return;
        }
    }

    // The packed inputs are ready when the router completes. Overlap the
    // shared expert with CPU cache lookup and grouping as well as GPU work.
#if Q4H_ROUTE_TRACE
    if (!is_mtp) s->route_trace.record(eng, il, T);
#endif
    if (!is_mtp && s->next_reads && s->next_reads->warm)
        s->next_reads->warm->finish(il, r_ids, T);
    if (s->next_route.logits && !is_mtp) s->next_route.observe(il, r_ids, T);
    if (!is_mtp && il > 0 && s->next_reads && s->next_reads->predictor) {
        auto &p = *s->next_reads->predictor;
        const double begin = CFAbsoluteTimeGetCurrent();
        p.observe(il, T, (const float *)eng->buf_router_logits.contents);
        p.observe_ms += (CFAbsoluteTimeGetCurrent() - begin) * 1000;
    }
    const bool can_use_ane = !is_mtp && T <= 6 && s->ane_shexp_launch && s->ane_sh_out_ptr;
    const bool scheduled = can_use_ane && s->shared_schedule.threshold && !use_seq_pf;
    auto launch_shared = [&]() {
        s->ane_shexp_launch(s->ane_shexp_ctx, il, T);
        s->ane_shexp_pending = true;
    };
    bool use_ane_shexp = can_use_ane && !scheduled;
    if (use_ane_shexp) launch_shared();

    if (planes) {
        // Unmodified expert IDs address each of the three projection arrays.
        slab_buf = planes->buf;
        ++planes->calls;
        planes->rows += T;
        bool seen[Q4_N_EXP] = {};
        for (int i = 0; i < T * Q4_TOP_K; ++i) {
            const int e = r_ids[i];
            if (!seen[e]) {
                seen[e] = true;
                ++eng->layer_hits[il];
                ++eng->stats.slru_hits;
            }
        }
    } else if (eng->all_experts_resident) {
        eng->layer_hits[il] += (uint64_t)T * Q4_TOP_K;
        if (!is_mtp) eng->stats.slru_hits += (uint64_t)T * Q4_TOP_K;
        else         eng->stats.mtp_hits  += (uint64_t)T * Q4_TOP_K;
    } else {
        ids_buf = eng->buf_moe_slot_ids;
        int32_t *slot_ids = (int32_t *)eng->buf_moe_slot_ids.contents;
        lru.begin_batch(T, r_ids);
        const bool wide_verify = T > 8 && T <= M4_MAX_VERIFY_T && s->cur_save_gdn_rb &&
                                 !is_mtp && s->ane_layer_mask == 1;
        const float crf_w = (T > 8 && !wide_verify) ? 1.0f : 4.0f;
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
        if (!is_mtp && s->next_reads && s->next_reads->vacant)
            s->next_reads->place(il, lru, misses, n_misses, exp_to_slot);
        lru.end_batch(T, wide_verify);
        // Signal early preemption of false-positive speculative reads immediately
        // once real router misses are known (even before encoding GPU sh_cb!).
        if (!is_mtp && s->next_reads && s->next_reads->preempt_enabled()) {
            s->next_reads->bank(il).preempt_router(il, L, misses, n_misses);
            auto &pc = *s->next_reads->preempt;
            if (pc.adaptive_enabled) {
                pc.adaptive_miss_ema = pc.adaptive_miss_ema * 0.97f + float(n_misses) * 0.03f;
                // Pure EMA hysteresis (no single-layer hair-trigger): engage only under sustained
                // heavy-SSD pressure (SLRU <= ~89%, >2.6 misses/layer) and stay 100% idle through
                // warm 91-95% SLRU chat (<2.1 misses/layer) to avoid 4x idle_wakeups / CLPC downclocking.
                if (pc.adaptive_active && pc.adaptive_miss_ema < 2.10f) {
                    pc.adaptive_active = false;
                } else if (!pc.adaptive_active && pc.adaptive_miss_ema > 2.60f) {
                    pc.adaptive_active = true;
                }
            }
        }

        for (int i = 0; i < T * Q4_TOP_K; i++) {
            slot_ids[i] = exp_to_slot[r_ids[i]];
        }
    }

    // Count each missing routed expert once, even if several tokens
    // selected it. The normal fixed backend still launches before lookup.
    if (scheduled) {
        use_ane_shexp = s->shared_schedule.choose(n_misses);
        if (use_ane_shexp) launch_shared();
    }

    // After pinning, no hit can alias a destination in this read plan.
    // Kick off immutable misses before encoding either slice. The worker
    // joins before the first command buffer that consumes any of them.
    auto *reader = is_mtp ? nullptr : s->next_reads.get();
    auto *ahead = reader ? &reader->bank(il) : nullptr;
    // Only dispatch through async demand_group + load_preempt when this layer actually has
    // prefetched experts to consume/preempt. When ahead->count == 0 (e.g. adaptive gate idle
    // on high-SLRU warm turns), use direct synchronous fetch() so the main decode thread stays
    // on P-cores (no dispatch_group_wait sleep!) while keeping chained GPU trunks at full speed.
    const bool has_ahead = ahead && ahead->count > 0;
    const bool parallel = reader && reader->demand_group && has_ahead;
    const bool early_reads = n_misses && (s->decode_reads || parallel) && !is_mtp && T <= M4_MAX_VERIFY_T;
    const bool gated = early_reads && parallel && next_trunk && append_trunk && submission && reader->fence.event;
    const uint64_t ticket = gated ? ++reader->fence.batches : 0;
    uint64_t filled_ns = 0, signaled_ns = 0, committed_ns = 0;
    const int fetch_fd = (is_mtp && eng->mtp_fd >= 0) ? eng->mtp_fd : eng->gguf_fd;
    const layer_exp_info Li = L;
    miss_job *mp = misses;
    uint64_t reused = 0;
    const auto fetch = [=]() {
        if (s->evicted.enabled && !is_mtp && T <= 6 && previous_filled > 0) {
            const double begin = CFAbsoluteTimeGetCurrent();
            for (int i = 0; i < n_misses; ++i) {
                int slot = mp[i].slot;
                if (slot >= 0 && slot < previous_filled)
                    s->evicted.discard(slab_mem + size_t(slot) * Li.slot_bytes, Li.slot_bytes);
            }
            s->evicted.ms += (CFAbsoluteTimeGetCurrent() - begin) * 1000;
        }
        const size_t jobs = size_t(n_misses) * 3;
        auto &staging = s->staging;
        const bool staged = staging.data && !is_mtp && T <= M4_MAX_VERIFY_T;
        const size_t workers = staged ? std::min(jobs, M4DecodeStaging::workers) : jobs;
        struct Totals { size_t extra, fallbacks; } totals[M4DecodeStaging::workers] = {};
        auto *counts = totals;
        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t worker) {
            const size_t sizes[3] = {Li.gate_exp_bytes, Li.up_exp_bytes, Li.down_exp_bytes};
            const size_t targets[3] = {Li.slot_off_gate, Li.slot_off_up, Li.slot_off_down};
            const uint64_t sources[3] = {Li.gate_off, Li.up_off, Li.down_off};
            for (size_t j = worker; j < jobs; j += workers) {
                const auto &job = mp[j / 3];
                const size_t plane = j % 3, len = sizes[plane];
                uint8_t *dst = slab_mem + size_t(job.slot) * Li.slot_bytes + targets[plane];
                const uint64_t src = sources[plane] + uint64_t(job.exp_id) * len;
                if (job.prefetched) {
                    if (dst != job.prefetched + targets[plane])
                        memcpy(dst, job.prefetched + targets[plane], len);
                    continue;
                }
                if (staged) {
                    auto *tmp = staging.data.get() + worker * M4DecodeStaging::stride;
                    const size_t read = m4_stage_projection(fetch_fd, s->gguf_mmap_size, src, len, dst, tmp);
                    if (read) {
                        counts[worker].extra += read - len;
                        continue;
                    }
                    ++counts[worker].fallbacks;
                }
                ::pread(fetch_fd, dst, len, (off_t)src);
            }
        });
        if (staged) {
            staging.projections += jobs;
            for (size_t w = 0; w < workers; ++w) {
                staging.extra += totals[w].extra;
                staging.fallbacks += totals[w].fallbacks;
            }
        }
    };
    double io_ms = 0;
    const double io_start = early_reads ? CFAbsoluteTimeGetCurrent() : 0;
    id<MTLIOCommandBuffer> io_cmd = nil;
    if (early_reads && !parallel && s->expert_io.queue)
        io_cmd = s->expert_io.submit(slab_mem, Li, mp, n_misses);
    if (early_reads && !io_cmd) {
        double *elapsed = &io_ms;
        uint64_t *saved = &reused;
        uint64_t *filled = &filled_ns, *signaled = &signaled_ns;
        // Measure readiness at demand, before GCD scheduling. While the
        // worker resolves the previous forecast the CPU uses only route IDs
        // and slot metadata. The early GPU slice touches only pinned hits.
        const auto demand = parallel ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
        dispatch_group_async(parallel ? reader->demand_group : s->decode_reads,
                             dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
            if (parallel) {
                if (ahead->preempt_enabled())
                    *saved = ahead->load_preempt(fetch_fd, il, Li, mp, n_misses, slab_mem, demand);
                else
                    *saved = ahead->load(il, Li, mp, n_misses, slab_mem, fetch, demand);
            } else fetch();
            *elapsed = (CFAbsoluteTimeGetCurrent() - io_start) * 1000.0;
            if (ticket) {
                // All copies, direct reads and retries finished. The worker
                // owns no GPU resources after publishing this value.
                *filled = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                reader->fence.event.signaledValue = ticket;
                *signaled = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            }
        });
    }

    if (reader && reader->warm && il >= 0 && il < 39 && s->next_route.layer == il + 1) {
        reader->warm->start(il + 1, (const float *)s->next_route.logits.contents, T,
                           eng->layer_lru[il + 1], s->pf_seeded_slots[il + 1],
                           eng->layers[il + 1], eng->slru_mem, eng->slru_bytes);
    }

    // Build the grouped schedule, partitioned into hit and miss slices.
    // That lets GPU execute ShExp + ALL HIT MoE experts (~95% of layer work!) CONCURRENTLY with SSD pread of the 1-2 misses!
    static int s_grp8_t = -1;
    if (s_grp8_t < 0) {
        const char *ge = getenv("Q4H_MOE_GRP8_T");
        s_grp8_t = ge ? atoi(ge) : 16;
    }
    const bool use_grouped = (T >= 4);
    auto *hit_pages = parallel && early_reads && use_grouped && !ticket && !planes &&
                      !eng->all_experts_resident && eng->verify_timing.active && L.slab_byte_off < eng->slru_bytes
                      ? reader->hit_pages.get() : nullptr;
    const bool use_mm64    = (T >= 32);
    const bool use_grp8    = (T >= s_grp8_t && !use_mm64);
    // M5 Max resident prefill: the packed tile (64 routes per group, inputs gathered in expert order as FP16).
    // Complete all-hit layers only: a split hit/miss batch must keep the earlier down outputs.
    const bool use_packed  = m4_kernel_rows(s, T) >= 2048 && !is_mtp && !planes && n_misses == 0 && eng->all_experts_resident &&
                             !s->wf_active && eng->has_nax && eng->pso_moe_pack &&
                             eng->pso_moe_gu_packed[L.gate_type] && eng->pso_moe_down_packed[L.down_type] &&
                             s->buf_conv_out.length >= (size_t)T * Q4_TOP_K * Q4_D * sizeof(uint16_t);
    const uint32_t max_chk = use_packed ? 64u : (use_mm64 ? 32u : (use_grp8 ? 8u : 4u));
    uint32_t n_active = 0;
    uint32_t n_act_hit = 0;
    uint32_t n_act_miss = 0;
    if (use_grouped) {
        const int32_t *ids_src = (const int32_t *)ids_buf.contents;
        uint16_t cnt[Q4_N_EXP] = {};
        const int n_pairs = T * Q4_TOP_K;
        for (int i = 0; i < n_pairs; i++) cnt[ids_src[i]]++;
        if (hit_pages)
            hit_pages->inspect(il, cnt, slot_is_miss, n_pool_slots, slab_mem,
                               eng->slru_bytes - L.slab_byte_off, slot_bytes);
        int32_t  *act_slots = (int32_t  *)eng->buf_moe_grp_slots.contents;
        uint32_t *pair_offs = (uint32_t *)eng->buf_moe_grp_offs.contents;
        uint32_t *pair_tk   = (uint32_t *)eng->buf_moe_grp_tk.contents;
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
        if (use_packed && getenv("Q4H_MOE_FILL")) {   // tile fill of the packed prefill groups
            uint32_t slots32 = 0, slots64 = 0, g16 = 0, g8 = 0, routes = 0, used = 0;
            for (int sl = 0; sl < n_pool_slots; sl++) {
                for (uint32_t c = cnt[sl]; c > 0; c -= std::min(c, 64u)) {
                    const uint32_t take = std::min(c, 64u);
                    routes += take; used += take <= 32 ? 32 : 64;
                    (take <= 32 ? slots32 : slots64)++; g16 += take <= 16; g8 += take <= 8;
                }
            }
            printf("[MOE_FILL L%d] routes=%u groups64=%u groups32=%u (<=16: %u, <=8: %u) fill=%.1f%%\n",
                   il, routes, slots64, slots32, g16, g8, 100.0 * routes / used);
        }
        n_act_hit = n_active;
        emit_pass(true);
        n_act_miss = n_active - n_act_hit;
        pair_offs[n_active] = running;

        for (int t = 0; t < T; t++) {
            for (int k = 0; k < Q4_TOP_K; k++) {
                int sl = ids_src[t * Q4_TOP_K + k];
                pair_tk[cur_off[sl]++] = (uint32_t)((t << 3) | k);
            }
        }
    }

    const bool use_direct_mmap = !planes && eng->mmap_direct_experts && s->mmap_experts[il].buf != nil;
    if (use_direct_mmap) {
        slab_buf = s->mmap_experts[il].buf;
    }
    size_t slab_off = L.slab_byte_off;
    if (s->decode_layer_views && !s->decode_window_slots && T <= 8 && !is_mtp && !eng->all_experts_resident) {
        id<MTLBuffer> view = m4_decode_layer_view(eng, s, il, slab_off);
        if (view) slab_buf = view;
    }
    if (!slab_buf && !planes && !use_direct_mmap && !is_mtp && !s->decode_window_slots) {
        slab_buf = m4_ensure_buf_slru(eng);
        slab_off = L.slab_byte_off;
    }
    MoeArgsHost args = {
        (uint64_t)slab_off,
        (uint64_t)slot_bytes,
        (uint64_t)slot_off_gate,
        (uint64_t)slot_off_up,
        (uint64_t)slot_off_down,
        (uint32_t)T,
        n_active,
    };
    if (planes)
        args = {0, L.gate_exp_bytes, planes->gate, planes->up, planes->down, uint32_t(T), n_active};
    else if (use_direct_mmap) {
        const auto &me = s->mmap_experts[il];
        args = {0, me.stride_gu, me.off_gate, me.off_up, me.off_down, uint32_t(T), n_active};
    }
    MoeMmArgsHost mm_args = {
        (uint64_t)slab_off + slot_off_gate,
        (uint64_t)slab_off + slot_off_up,
        (uint64_t)slab_off + slot_off_down,
        (uint64_t)slot_bytes,
        (uint64_t)slot_bytes,
        (uint64_t)slot_bytes,
        (uint32_t)T,
        n_active,
    };
    if (use_direct_mmap) {
        const auto &me = s->mmap_experts[il];
        mm_args = {me.off_gate, me.off_up, me.off_down, me.stride_gu, me.stride_gu, me.stride_down, uint32_t(T), n_active};
    }
    const size_t direct_down_stride = use_direct_mmap
        ? (size_t)s->mmap_experts[il].stride_down
        : (planes ? L.down_exp_bytes : 0);

    const bool fuse_next_ane = (!is_mtp && T <= 8 && (il + 1) >= 1 && (il + 1) < 40 &&
                                ((s->ane_layer_mask & (1ULL << (il + 1))) != 0));
    s->fused_next_ane_il = -1;
    s->fused_next_ane_ev = 0;
    s->fused_next_ane_packed = false;

    auto encode_fused_next_ane = [&](id<MTLComputeCommandEncoder> e_next) {
        if (!fuse_next_ane) return;
        m4_encode_layer_prefix(eng, s, e_next, il + 1, T, s->cur_save_gdn_rb);
        if (T <= 6 && s->t6_ane_cur_ptr && s->t6_ane_cur_stride > 0 && s->pso_f32_to_ane_f16) {
            uint32_t blen = (uint32_t)T;
            uint32_t bstr = (uint32_t)s->t6_ane_cur_stride;
            uint32_t pad  = (blen < 6u && bstr >= 6u) ? 6u : blen;
            size_t dst_bytes = (size_t)Q4_D * (size_t)bstr * sizeof(uint16_t);
            id<MTLBuffer> dst_buf = get_cached_ane_buf(eng, s->t6_ane_cur_ptr, dst_bytes);
            if (dst_buf) {
                [e_next setComputePipelineState:s->pso_f32_to_ane_f16];
                [e_next setBuffer:eng->buf_cur_f32 offset:0 atIndex:0];
                [e_next setBuffer:dst_buf          offset:0 atIndex:1];
                [e_next setBytes:&blen length:4 atIndex:2];
                [e_next setBytes:&pad  length:4 atIndex:3];
                [e_next setBytes:&bstr length:4 atIndex:4];
                [e_next dispatchThreads:MTLSizeMake(Q4_D, pad, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                s->fused_next_ane_packed = true;
            }
        }
    };

    // The demand worker only uses the old bank and its pinned destinations.
    // Score the next layer on the calling thread while it reads. Defer actual
    // submission until all consumers of the bank have returned.
    auto &next = s->next_route;
    const int target = reader ? il + reader->distance() : 40;
    // Consume the current layer tag before building the next encoder. Its
    // forecast writes the same GPU buffer only after the eventual commit.
    const bool forecast = target < 40 && next.layer == target;
    if (forecast) next.layer = -1;
    bool planned = false;
    const auto plan_reads = [&]() {
        if (reader->predictor) {
            // The one-layer mask keeps the GPU source unchanged until
            // this function returns. No subsequent ANE prefix can write it.
            q4_predict::History::Choice candidates[M4NextReads::capacity];
            next.count = reader->predictor->select(target, T, (const float *)eng->buf_cur_f32.contents,
                (const float *)next.logits.contents, eng->layer_lru[target].slot_of, next.limit, candidates);
            for (int i = 0; i < next.count; ++i)
                next.choices[i] = {candidates[i].id, candidates[i].value};
        } else {
            next.select((const float *)next.logits.contents, T, eng->layer_lru[target], 0, .3125f, true);
        }
        planned = true;
    };

    auto finish_experts = [&](id<MTLCommandBuffer> cb) {
        if (next_trunk) {
            // The combined GPU interval will be counted once with the trunk.
            if (eng->verify_timing.active) ++eng->verify_timing.chained_experts;
            s->pending_moe_cb = nil;
        } else {
            q4h_submit(eng, cb);
            s->pending_moe_cb = cb;
        }
    };
    if (ahead && forecast && !planned && fuse_next_ane && n_misses == 0) {
        const auto start = CFAbsoluteTimeGetCurrent();
        plan_reads();
        next.ms += (CFAbsoluteTimeGetCurrent() - start) * 1000;
    }
    id<MTLCommandBuffer> sh_cb = nil;
    if (n_misses > 0) {
        // CB 1 (ASYNC): Run ShExp (if GPU) + ALL HIT MoE experts on GPU RIGHT NOW while CPU runs 3x-QD NVMe pread!
        if (!use_ane_shexp || (use_grouped && n_act_hit > 0)) {
            sh_cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [sh_cb computeCommandEncoder];
            if (!use_ane_shexp) m4_encode_shexp(eng, s, enc, il, T);
            if (use_grouped && n_act_hit > 0) {
                if (use_mm64) m4_encode_moe_mm_slice(eng, s, enc, il, T, slab_buf, mm_args, 0, n_act_hit, false);
                else          m4_encode_moe_grouped_slice(eng, enc, il, T, slab_buf, args, 0, n_act_hit, use_grp8, false);
            }
            if (s->next_route.logits) m4_declare_next_hits(eng, s, enc, il, T);
            [enc endEncoding];
            if (hit_pages && hit_pages->pending)
                hit_pages->pending->issued = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
            q4h_submit(eng, sh_cb);
            if (eng->verify_timing.active) ++eng->verify_timing.split_experts;
        }

        if (!early_reads) {
            const double t0 = CFAbsoluteTimeGetCurrent();
            if (ahead) {
                if (ahead->preempt_enabled())
                    reused = ahead->load_preempt(fetch_fd, il, L, misses, n_misses, slab_mem);
                else
                    reused = ahead->load(il, L, misses, n_misses, slab_mem, fetch);
            } else fetch();
            io_ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
        }

        // CB 2 (ASYNC): Run ONLY the 1-2 newly fetched MISS experts + moe_reduce8 (+ fused next ANE pre)!
        id<MTLCommandBuffer> moe_cb = next_trunk ?: q4h_new_cb(eng->queue);
        if (ticket) [moe_cb encodeWaitForEvent:reader->fence.event value:ticket];
        id<MTLComputeCommandEncoder> enc2 = [moe_cb computeCommandEncoder];
        if (use_grouped) {
            if (use_mm64) m4_encode_moe_mm_slice(eng, s, enc2, il, T, slab_buf, mm_args, n_act_hit, n_act_miss, true);
            else          m4_encode_moe_grouped_slice(eng, enc2, il, T, slab_buf, args, n_act_hit, n_act_miss, use_grp8, true);
        } else {
            m4_encode_moe(eng, enc2, il, T, slab_buf, ids_buf, args, false, false);
        }
        encode_fused_next_ane(enc2);
        [enc2 endEncoding];
        if (fuse_next_ane && use_ane_shexp && s->ane_shexp_wait) {
            s->ane_shexp_wait(s->ane_shexp_ctx);
        }
        if (fuse_next_ane && eng->spin_ev) {
            uint64_t tv = ++eng->spin_val;
            [moe_cb encodeSignalEvent:eng->spin_ev value:tv];
            s->fused_next_ane_il = il + 1;
            s->fused_next_ane_ev = tv;
        } else if (fuse_next_ane) {
            s->fused_next_ane_il = il + 1;
        }
        if (parallel && early_reads && forecast) {
            const auto start = CFAbsoluteTimeGetCurrent();
            plan_reads();
            next.ms += (CFAbsoluteTimeGetCurrent() - start) * 1000;
        }
        if (parallel && early_reads && next_trunk && append_trunk) {
            const auto start = CFAbsoluteTimeGetCurrent();
            append_trunk(next_trunk);
            reader->prepare_ms += (CFAbsoluteTimeGetCurrent() - start) * 1000;
            ++reader->prepared_trunks;
            if (ticket) {
                // plan_reads has already consumed all CPU-visible router
                // outputs. The next trunk may now overwrite them on the GPU.
                submission->target = q4h_submit_for_wait(eng, next_trunk, 500);
                submission->submitted = true;
                committed_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            }
        }
        if (early_reads) {
            const double t0 = CFAbsoluteTimeGetCurrent();
            if (io_cmd) {
                // Count submission through observed completion, including the
                // overlap with encoding the GPU work. Retry only after the
                // writer has stopped, before consuming any part of the batch.
                if (!s->expert_io.finish(io_cmd)) fetch();
                io_ms = (CFAbsoluteTimeGetCurrent() - io_start) * 1000.0;
            } else if (parallel) {
                dispatch_group_wait(reader->demand_group, DISPATCH_TIME_FOREVER);
                reader->demand_wait_ms += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
                if (ticket) reader->fence.record(committed_ns, filled_ns, signaled_ns);
                reader->demand_elapsed_ms += io_ms;
                reader->demand_misses += n_misses;
                reader->demand_saved += reused;
                reader->demand_bytes += uint64_t(n_misses) * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes) - reused;
                ++reader->demand_batches;
            } else {
                dispatch_group_wait(s->decode_reads, DISPATCH_TIME_FOREVER);
            }
            if (!parallel) {
                s->decode_read_wait_ms += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
                s->decode_read_elapsed_ms += io_ms;
                ++s->decode_read_batches;
            }
        }
        const uint64_t read_bytes = uint64_t(n_misses) * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes) - reused;
        eng->stats.ssd_bytes_read += read_bytes;
        eng->stats.ms_ssd_io += io_ms;
        if (is_mtp) {
            s->stats.mtp_read_bytes += read_bytes;
            s->stats.ms_mtp_io += io_ms;
        } else {
            s->stats.trunk_read_bytes += read_bytes;
            s->stats.ms_moe_io += io_ms;
        }
        if (!parallel && ahead && forecast && !planned && fuse_next_ane) {
            const auto start = CFAbsoluteTimeGetCurrent();
            plan_reads();
            next.ms += (CFAbsoluteTimeGetCurrent() - start) * 1000;
        }
        if (hit_pages) hit_pages->finish();
        finish_experts(moe_cb);
        s->pending_shexp_cb = sh_cb;
    } else if (fuse_next_ane && use_ane_shexp) {
        // Hot 100%-hit path with ANE ShExp + next ANE layer: commit GPU MoE IMMEDIATELY so GPU(MoE) || ANE(ShExp)
        // overlap 100%, wait for ANE ShExp while GPU runs MoE, then queue tiny fused next-ANE prefix CB!
        id<MTLCommandBuffer> moe_cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [moe_cb computeCommandEncoder];
        if (use_mm64) m4_encode_moe_mm_slice(eng, s, enc, il, T, slab_buf, mm_args, 0, n_active, true);
        else          m4_encode_moe(eng, enc, il, T, slab_buf, ids_buf, args, use_grouped, use_grp8,
                                    direct_down_stride);
        if (s->next_route.logits) m4_declare_next_hits(eng, s, enc, il, T);
        [enc endEncoding];
        q4h_submit(eng, moe_cb);

        id<MTLCommandBuffer> pre_cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc_p = [pre_cb computeCommandEncoder];
        encode_fused_next_ane(enc_p);
        [enc_p endEncoding];
        if (s->ane_shexp_wait) s->ane_shexp_wait(s->ane_shexp_ctx);
        if (eng->spin_ev) {
            uint64_t tv = ++eng->spin_val;
            [pre_cb encodeSignalEvent:eng->spin_ev value:tv];
            s->fused_next_ane_il = il + 1;
            s->fused_next_ane_ev = tv;
        } else {
            s->fused_next_ane_il = il + 1;
        }
        q4h_submit(eng, pre_cb);
        s->pending_shexp_cb = moe_cb;
        s->pending_moe_cb   = pre_cb;
    } else {
        // Hot 100%-hit path: fuse ShExp (if GPU) + MoE (+ fused next ANE pre) in ONE command buffer!
        id<MTLCommandBuffer> moe_cb = next_trunk ?: q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [moe_cb computeCommandEncoder];
        if (!use_ane_shexp) m4_encode_shexp_cb(eng, s, moe_cb, enc, il, T);
        if (use_mm64) m4_encode_moe_mm_slice(eng, s, enc, il, T, slab_buf, mm_args, 0, n_active, true, 0,
                                             use_packed && n_act_miss == 0);
        else          m4_encode_moe(eng, enc, il, T, slab_buf, ids_buf, args, use_grouped, use_grp8,
                                    direct_down_stride);
        if (s->next_route.logits) m4_declare_next_hits(eng, s, enc, il, T);
        encode_fused_next_ane(enc);
        [enc endEncoding];
        if (fuse_next_ane && eng->spin_ev) {
            uint64_t tv = ++eng->spin_val;
            [moe_cb encodeSignalEvent:eng->spin_ev value:tv];
            s->fused_next_ane_il = il + 1;
            s->fused_next_ane_ev = tv;
        } else if (fuse_next_ane) {
            s->fused_next_ane_il = il + 1;
        }
        finish_experts(moe_cb);
        s->pending_shexp_cb = nil;
    }
    if (ahead) {
        if (!n_misses && ahead->count) {
            const auto start = CFAbsoluteTimeGetCurrent();
            ahead->consume(il, L, misses, 0);
            const double elapsed = (CFAbsoluteTimeGetCurrent() - start) * 1000;
            if (parallel) reader->drain_ms += elapsed;
            eng->stats.ms_ssd_io += elapsed;
            s->stats.ms_moe_io += elapsed;
        }
        if (forecast) {
            const auto start = CFAbsoluteTimeGetCurrent();
            if (!planned) plan_reads();
            // With distance two, demand for L and speculation for L+2
            // use the same bank. The copy in fetch() has already returned.
            // In interactive chat mode, skip speculative reads when headroom is tight
            // (< 1,350 MiB) so prefetch never nudges 5.75 GB / 32K sessions into a pLvl=1 trim.
            const bool low_mem_chat = s->chat_prefetch_mode > 0 && m4_avail_memory_bytes() < (1350ULL << 20);
            const auto bytes = (s->has_tail(target) || low_mem_chat) ? 0 :
                ahead->submit(fetch_fd, target, eng->layers[target], next, eng);
            eng->stats.ssd_bytes_read += bytes;
            s->stats.trunk_read_bytes += bytes;
            next.ms += (CFAbsoluteTimeGetCurrent() - start) * 1000;
        }
    }
}

static inline bool m4_use_fused_am(const q4_m4_state *s) {
    static int s_fused_am = -1;
    if (s_fused_am < 0) {
        const char *efa = getenv("Q4H_FUSED_AM");
        s_fused_am = efa ? atoi(efa) : (s->is_wide_gpu ? 1 : 0);
    }
    return s_fused_am > 0;
}

static void m4_q5k_row_f32(const uint8_t *p, float *y) {   // one 2,048-weight row
    for (int b = 0; b < Q4_D / 256; ++b, p += 176, y += 256) {
        const float d = *(const __fp16 *)p, m = *(const __fp16 *)(p + 2);
        const uint8_t *s = p + 4, *qh = p + 16, *qs = p + 48;
        for (int j = 0; j < 8; ++j) {
            const int sc = j < 4 ? s[j] & 63 : (s[4 + j] & 15) | ((s[j - 4] >> 2) & 48);
            const int mn = j < 4 ? s[4 + j] & 63 : (s[4 + j] >> 4) | ((s[j] >> 2) & 48);
            const uint8_t *q = qs + 32 * (j >> 1);
            const float ds = d * sc, ms = m * mn;
            for (int k = 0; k < 32; ++k)
                y[32 * j + k] = ds * (((j & 1) ? q[k] >> 4 : q[k] & 15) + 16 * ((qh[k] >> j) & 1)) - ms;
        }
    }
}

static void m4_q6k_row_f32(const uint8_t *p, float *y) {   // one 2,048-weight Q6_K row (8 x 210 = 1,680 B)
    for (int b = 0; b < Q4_D / 256; ++b, p += 210, y += 256) {
        const uint8_t *ql = p;
        const uint8_t *qh = p + 128;
        const int8_t  *sc = (const int8_t *)(p + 192);
        __fp16 dh;
        memcpy(&dh, p + 208, 2);
        const float d = (float)dh;
        for (int n = 0; n < 2; ++n) {
            const uint8_t *qlh = ql + n * 64;
            const uint8_t *qhh = qh + n * 32;
            const int8_t  *sch = sc + n * 8;
            float *yh = y + n * 128;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int)((qlh[l]      & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((qlh[l]      >> 4)  | (((qhh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((qlh[l + 32] >> 4)  | (((qhh[l] >> 6) & 3) << 4)) - 32;
                yh[l +  0] = d * sch[is + 0] * q1;
                yh[l + 32] = d * sch[is + 2] * q2;
                yh[l + 64] = d * sch[is + 4] * q3;
                yh[l + 96] = d * sch[is + 6] * q4;
            }
        }
    }
}

static void m4_build_head1b(q4h_engine_t *eng, q4_m4_state *s, bool want) {
    const auto &h = s->lm_head;
    const bool is_q5k = (h.type == Q4_TYPE_Q5_K);
    const bool is_q6k = (h.type == Q4_TYPE_Q6_K);
    id<MTLComputePipelineState> exact_pso = is_q6k ? s->pso_h1_exact_q6k : s->pso_h1_exact;
    if (!want || !h.valid || (!is_q5k && !is_q6k) || h.K != Q4_D || h.N < M4_FULL_VOCAB || h.buf_idx >= s->dense_bufs.size() ||
        !s->dense_bufs[h.buf_idx].contents || !s->pso_h1_rotate || !exact_pso || !s->pso_h1_best || !s->pso_h1_best_draft) return;
    for (int t = 1; t <= 8; ++t) if (!s->pso_h1_scan[t]) return;
    const double t0 = CFAbsoluteTimeGetCurrent();
    const uint32_t V = M4_FULL_VOCAB, Vd = M4_DRAFT_VOCAB;
    auto buf = [&](size_t n) { return [eng->dev newBufferWithLength:n options:MTLResourceStorageModeShared]; };
    s->h1_bits = buf((size_t)V * 256); s->h1_rs = buf((size_t)V * 4); s->h1_ids = buf((size_t)V * 4); s->h1_sgn = buf(256);
    s->h1_planes = buf(8 * 1024); s->h1_meta = buf(64); s->h1_cand = buf(8 * 4096); s->h1_pv = buf(8 * 512); s->h1_pi = buf(8 * 256);
    s->h1_dval = buf(4096 * 4); s->h1_didx = buf(4096 * 4);
    if (!s->h1_bits || !s->h1_rs || !s->h1_ids || !s->h1_dval || !s->h1_didx) return;
    for (int i = 0; i < 4096; ++i) ((float *)s->h1_dval.contents)[i] = -1e30f;
    memset(s->h1_didx.contents, 0, 4096 * 4);
    std::mt19937 rng(1);
    for (int i = 0; i < 256; ++i) ((uint8_t *)s->h1_sgn.contents)[i] = (uint8_t)rng();
    auto *ids = (uint32_t *)s->h1_ids.contents;
    auto scatter = [&](uint32_t base, uint32_t n) {
        uint64_t a = 150001; while (std::gcd(a, (uint64_t)n) != 1) a += 2;
        for (uint64_t i = 0; i < n; ++i) ids[base + i] = base + (uint32_t)(i * a % n);
    };
    scatter(0, Vd); scatter(Vd, V - Vd);
    const auto *w = (const uint8_t *)s->dense_bufs[h.buf_idx].contents + h.off;
    const auto *sg = (const uint8_t *)s->h1_sgn.contents;
    auto *bits = (uint8_t *)s->h1_bits.contents; auto *rs = (__fp16 *)s->h1_rs.contents;
    dispatch_apply((V + 511) / 512, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
        float v[Q4_D];
        for (size_t r = b * 512; r < std::min<size_t>((b + 1) * 512, V); ++r) {
            if (is_q6k) {
                m4_q6k_row_f32(w + (size_t)ids[r] * 1680, v);
            } else {
                m4_q5k_row_f32(w + (size_t)ids[r] * 1408, v);
            }
            for (int k = 0; k < Q4_D; ++k) if ((sg[k >> 3] >> (k & 7)) & 1) v[k] = -v[k];
            for (int n = 1; n < Q4_D; n <<= 1)
                for (int i = 0; i < Q4_D; i += 2 * n)
                    for (int k = i; k < i + n; ++k) { const float a = v[k], c = v[k + n]; v[k] = a + c; v[k + n] = a - c; }
            float l1 = 0; int ones = 0; uint8_t *d = bits + r * 256; memset(d, 0, 256);
            for (int k = 0; k < Q4_D; ++k) { l1 += fabsf(v[k]); if (v[k] > 0) { d[k >> 3] |= 1 << (k & 7); ++ones; } }
            rs[2 * r] = l1 / Q4_D; rs[2 * r + 1] = 7.5f * (2 * ones - Q4_D);
        }
    });
    s->head1b = true;
    printf("[q4h_m4] two-stage output head on (%s, 1-bit shortlist %.1f MB, built in %.0f ms)\n",
           is_q6k ? "Q6_K" : "Q5_K", V * 264 / 1e6, (CFAbsoluteTimeGetCurrent() - t0) * 1e3);
}

// Pick each trunk row's token from the candidates in buf_smp into buf_am_out (where argmax would put it).
static void m4_encode_sample_pick(q4_m4_state *s, id<MTLComputeCommandEncoder> enc, int T, bool last_only, uint32_t n) {
    Q4SampleHost a = s->smp;
    a.pos = s->smp_end - (last_only ? 1u : (uint32_t)T);   // row 0's input position
    a.n = n;
    [enc setComputePipelineState:s->pso_smp];
    [enc setBuffer:s->buf_smp offset:0 atIndex:0]; [enc setBuffer:s->buf_am_out offset:0 atIndex:1];
    [enc setBytes:&a length:sizeof(a) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(last_only ? 1 : T, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

// Exact argmax of the Q5_K head over the shortlist. draft: one row over the draft vocabulary, result in h1_didx / h1_dval.
static void m4_encode_head1b(q4_m4_state *s, id<MTLComputeCommandEncoder> enc, int T, bool draft) {
    const bool sample = !draft && s->smp_on;   // drafts stay greedy
    struct { uint32_t rows, T, lo, hi; } a = {draft ? (uint32_t)M4_DRAFT_VOCAB : (uint32_t)M4_FULL_VOCAB, (uint32_t)T,
                                              (uint32_t)s->lm_head.off, (uint32_t)(s->lm_head.off >> 32)};
    const bool fast_rot = (s->dec_h1_fast > 0 && s->pso_h1_rotate_fast != nil);
    [enc setComputePipelineState:(fast_rot ? s->pso_h1_rotate_fast : s->pso_h1_rotate)];
    [enc setBuffer:s->buf_head_f32 offset:0 atIndex:0]; [enc setBuffer:s->h1_sgn offset:0 atIndex:1];
    [enc setBuffer:s->h1_planes offset:0 atIndex:2];    [enc setBuffer:s->h1_meta offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    m4_conc_barrier(enc);
    if (T == 1 && s->dec_h1_scan256 > 0 && s->pso_h1_scan_1_tg256 != nil) {
        [enc setComputePipelineState:s->pso_h1_scan_1_tg256];
        [enc setBuffer:s->h1_bits offset:0 atIndex:0];   [enc setBuffer:s->h1_rs offset:0 atIndex:1];
        [enc setBuffer:s->h1_planes offset:0 atIndex:2]; [enc setBuffer:s->h1_meta offset:0 atIndex:3];
        [enc setBuffer:s->h1_cand offset:0 atIndex:4];   [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        [enc setComputePipelineState:s->pso_h1_scan[T]];
        [enc setBuffer:s->h1_bits offset:0 atIndex:0];   [enc setBuffer:s->h1_rs offset:0 atIndex:1];
        [enc setBuffer:s->h1_planes offset:0 atIndex:2]; [enc setBuffer:s->h1_meta offset:0 atIndex:3];
        [enc setBuffer:s->h1_cand offset:0 atIndex:4];   [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    m4_conc_barrier(enc);
    const bool head_is_q6k = (s->lm_head.type == Q4_TYPE_Q6_K);
    id<MTLComputePipelineState> exact_t1_pso  = head_is_q6k ? s->pso_h1_exact_t1_256_q6k : s->pso_h1_exact_t1_256;
    id<MTLComputePipelineState> exact_all_pso = head_is_q6k ? s->pso_h1_exact_all_q6k    : s->pso_h1_exact_all;
    id<MTLComputePipelineState> exact_pso     = head_is_q6k ? s->pso_h1_exact_q6k        : s->pso_h1_exact;
    if (draft && T == 1 && s->dec_h1_fast > 0 && exact_t1_pso != nil && s->pso_mtp_step_prep_h1_256 != nil) {
        [enc setComputePipelineState:exact_t1_pso];
        [enc setBuffer:s->dense_bufs[s->lm_head.buf_idx] offset:0 atIndex:0];
        [enc setBuffer:s->h1_ids offset:0 atIndex:1];       [enc setBuffer:s->h1_cand offset:0 atIndex:2];
        [enc setBuffer:s->buf_head_f32 offset:0 atIndex:3]; [enc setBuffer:s->h1_pv offset:0 atIndex:4];
        [enc setBuffer:s->h1_pi offset:0 atIndex:5];        [enc setBytes:&a length:sizeof(a) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:sample ? exact_all_pso : exact_pso];
    [enc setBuffer:s->dense_bufs[s->lm_head.buf_idx] offset:0 atIndex:0];
    [enc setBuffer:s->h1_ids offset:0 atIndex:1];       [enc setBuffer:s->h1_cand offset:0 atIndex:2];
    [enc setBuffer:s->buf_head_f32 offset:0 atIndex:3]; [enc setBuffer:sample ? s->buf_smp : s->h1_pv offset:0 atIndex:4];
    [enc setBuffer:s->h1_pi offset:0 atIndex:5];        [enc setBytes:&a length:sizeof(a) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(64, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    m4_conc_barrier(enc);
    if (sample) { m4_encode_sample_pick(s, enc, T, false, 1024u); return; }
    if (!draft && s->dec_h1_fast > 0 && s->pso_h1_best_fast != nil) {
        [enc setComputePipelineState:s->pso_h1_best_fast];
        [enc setBuffer:s->h1_pv offset:0 atIndex:0]; [enc setBuffer:s->h1_pi offset:0 atIndex:1];
        [enc setBuffer:s->buf_am_out offset:0 atIndex:2];
        [enc setBuffer:s->h1_meta offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        [enc setComputePipelineState:draft ? s->pso_h1_best_draft : s->pso_h1_best];
        [enc setBuffer:s->h1_pv offset:0 atIndex:0]; [enc setBuffer:s->h1_pi offset:0 atIndex:1];
        [enc setBuffer:draft ? s->h1_didx : s->buf_am_out offset:0 atIndex:2];
        [enc setBuffer:draft ? s->h1_dval : s->h1_meta offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
}
static inline bool m4_head1b_draft(const q4_m4_state *s) {
    return s->head1b && !s->draft_vocab.weights && s->draft_vocab.prefix == (uint32_t)M4_DRAFT_VOCAB;
}

// Research only: append the output head's inputs (T x 2048 floats) to $Q4H_DUMP_HEAD.verify / .draft.
static void m4_dump_head_input(q4_m4_state *s, int T, const char *kind) {
    static const char *path = getenv("Q4H_DUMP_HEAD");
    if (!path || !s->buf_head_f32) return;
    if (FILE *f = fopen((std::string(path) + "." + kind).c_str(), "ab")) {
        fwrite(s->buf_head_f32.contents, sizeof(float) * Q4_D, (size_t)T, f);
        fclose(f);
    }
}

static void m4_encode_head_and_argmax(
        q4h_engine_t *eng,
        q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int T, bool last_only, bool is_mtp, uint32_t vocab_limit,
        bool fuse_comb_moe = false, bool fuse_comb_moe8 = false, bool skip_argmax_s2 = false) {
    const char *kn = is_mtp ? "blk.40.nextn.hc_head_norm.weight" : "output_hc_norm.weight";
    const char *kd = is_mtp ? "blk.40.nextn.hc_head_down.weight" : "output_hc_down.weight";
    const char *ku = is_mtp ? "blk.40.nextn.hc_head_up.weight"   : "output_hc_up.weight";
    const auto &sn = eng->small_map.at(kn);
    const auto &sd = eng->small_map.at(kd);
    const auto &su = eng->small_map.at(ku);
    const auto &ep = g_extra_psos.at(eng);

    int T_out = last_only ? 1 : T;
    // When last_only && T > 1 (e.g. 4K prefill!), only normalize/project the single final token T-1 (4067x less work!)
    const bool slice_last = (last_only && T > 1);
    const size_t res_off  = slice_last ? (size_t)(T - 1) * Q4_HC_DIM * sizeof(float) : 0;
    uint32_t uT = slice_last ? 1u : (uint32_t)T;
    uint32_t uTOut = (uint32_t)T_out;
    uint32_t uStride = (uint32_t)M4_MAX_VERIFY_T;
    uint32_t uTOff = (last_only && !slice_last) ? (uint32_t)(T - 1) : 0;
    size_t lo_off = (size_t)eng->scratch_cap_T * Q4_HC_DIM * sizeof(float);

    if (fuse_comb_moe8 && !slice_last && s->pso_comb_moe8_norm4) {
        [enc setComputePipelineState:(s->dec_wide_spread && s->pso_exp_wide_comb_moe8_norm4) ? s->pso_exp_wide_comb_moe8_norm4 : s->pso_comb_moe8_norm4];
        [enc setBuffer:eng->buf_res_hc       offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:1];
        [enc setBuffer:s->buf_sh_out         offset:0 atIndex:2];
        [enc setBuffer:eng->buf_inject       offset:0 atIndex:3];
        [enc setBuffer:eng->buf_small        offset:sn.offset atIndex:4];
        [enc setBuffer:eng->buf_hc_scratch   offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4_conc_barrier(enc);
    } else if (fuse_comb_moe && !slice_last && s->pso_comb_moe_norm4) {
        [enc setComputePipelineState:s->pso_comb_moe_norm4];
        [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out    offset:0 atIndex:1];
        [enc setBuffer:s->buf_sh_out       offset:0 atIndex:2];
        [enc setBuffer:eng->buf_inject     offset:0 atIndex:3];
        [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:4];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4_conc_barrier(enc);
    } else {
        [enc setComputePipelineState:ep.pso_norm];
        [enc setBuffer:eng->buf_res_hc     offset:res_off atIndex:0];
        [enc setBuffer:eng->buf_small      offset:sn.offset atIndex:1];
        [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:2];
        [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:3];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:4];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:5];
        [enc setBuffer:eng->buf_inject     offset:0 atIndex:6];
        [enc setBytes:&uT length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4_conc_barrier(enc);
    }

    [enc setComputePipelineState:(s->dec_hc_head_fast > 0 && s->pso_hc_down_f16_vec) ? s->pso_hc_down_f16_vec : ep.pso_down_f16];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small      offset:sd.offset atIndex:1];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(256, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    m4_conc_barrier(enc);

    if (s->dec_hc_head_fast > 0 && s->pso_hc_up_f16_to_f32_vec) {
        [enc setComputePipelineState:s->pso_hc_up_f16_to_f32_vec];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
        [enc setBuffer:s->buf_head_f32     offset:0 atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc setBytes:&uTOff length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 8, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        m4_conc_barrier(enc);
    } else if (s->pso_up_f16_to_f32) {
        [enc setComputePipelineState:s->pso_up_f16_to_f32];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
        [enc setBuffer:s->buf_head_f32     offset:0 atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc setBytes:&uTOff length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        m4_conc_barrier(enc);
    } else {
        [enc setComputePipelineState:ep.pso_up_f16];
        [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
        [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
        [enc setBuffer:eng->buf_small      offset:su.offset atIndex:2];
        [enc setBuffer:s->buf_head_f16     offset:0 atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc setBytes:&uStride length:4 atIndex:5];
        [enc setBytes:&uTOff length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_D, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        m4_conc_barrier(enc);

        [enc setComputePipelineState:s->pso_fp16_to_f32];
        [enc setBuffer:s->buf_head_f16 offset:0 atIndex:0];
        [enc setBuffer:s->buf_head_f32 offset:0 atIndex:1];
        [enc setBytes:&uTOut   length:4 atIndex:2];
        [enc setBytes:&uStride length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        m4_conc_barrier(enc);
    }

    if (!is_mtp) s->head1b_logits_stale = false;
    if (is_mtp && skip_argmax_s2 && T_out == 1 && m4_head1b_draft(s)) {
        m4_encode_head1b(s, enc, 1, true);
        return;
    }
    if (!is_mtp && s->head1b && !last_only && !skip_argmax_s2 && T_out <= 8 && vocab_limit == (uint32_t)M4_FULL_VOCAB) {
        m4_encode_head1b(s, enc, T_out, false);
        s->head1b_logits_stale = true;   // m4_full_logits rebuilds buf_logits if a caller asks for them
        s->head1b_T = T_out;
        return;
    }

    static int s_head_mvtn = -1;
    if (s_head_mvtn < 0) {
        const char *e = getenv("Q4H_HEAD_MVTN");
        s_head_mvtn = e ? atoi(e) : 0;
    }
    bool fused_am_s1 = false;
    if (is_mtp && T_out == 1 && s->buf_draft_q40 && s->pso_mv_q40_soa_t1 && vocab_limit <= s->draft_q40_vocab) {
        const auto &v = s->draft_vocab;
        DenseMMArgsHost a = { 0ULL, Q4_D, vocab_limit, 1u, 1.0f, 4u, 1152u };
        if (m4_use_fused_am(s) && skip_argmax_s2 && !v.weights && s->pso_mv_q40_soa_t1_am) {
            [enc setComputePipelineState:s->pso_mv_q40_soa_t1_am];
            [enc setBuffer:s->buf_draft_q40 offset:0 atIndex:0];
            [enc setBuffer:s->buf_head_f32  offset:0 atIndex:1];
            [enc setBuffer:s->buf_logits    offset:0 atIndex:2];
            [enc setBuffer:s->buf_am_val    offset:0 atIndex:3];
            [enc setBuffer:s->buf_am_idx    offset:0 atIndex:4];
            [enc setBytes:&a length:sizeof(a) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2048, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            fused_am_s1 = true;
        } else {
            [enc setComputePipelineState:s->pso_mv_q40_soa_t1];
            [enc setBuffer:s->buf_draft_q40 offset:0 atIndex:0];
            [enc setBuffer:s->buf_head_f32  offset:0 atIndex:1];
            [enc setBuffer:s->buf_logits    offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((vocab_limit + 15u) / 16u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            if (v.weights) {
                m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_Q5_K, v.weights, 0, Q4_D,
                                 uint32_t(v.ids.size()), s->buf_head_f32, 0,
                                 s->buf_logits, size_t(vocab_limit) * sizeof(float), 1);
                vocab_limit = v.rows();
            }
        }
    } else if (s_head_mvtn > 0 && T_out >= 2 && T_out <= 8 && s->lm_head.type == Q4_TYPE_Q5_K && s->pso_mv_tN_q5k) {
        uint32_t rbytes = (uint32_t)q4_row_size(s->lm_head.type, s->lm_head.K);
        DenseMMArgsHost a = { s->lm_head.off, s->lm_head.K, vocab_limit, (uint32_t)T_out, 1.0f, 4u, rbytes };
        [enc setComputePipelineState:s->pso_mv_tN_q5k];
        [enc setBuffer:s->dense_bufs[s->lm_head.buf_idx] offset:0 atIndex:0];
        [enc setBuffer:s->buf_head_f32                   offset:0 atIndex:1];
        [enc setBuffer:s->buf_logits                     offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((vocab_limit + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        m4_encode_dense_mm(enc, s, eng->dev, s->lm_head, s->buf_head_f32, 0, s->buf_logits, 0, T_out, vocab_limit);
    }

    if (!fused_am_s1) {
        m4_conc_barrier(enc);
        [enc setComputePipelineState:s->pso_argmax_s1];
        [enc setBuffer:s->buf_logits offset:0 atIndex:0];
        [enc setBuffer:s->buf_am_val offset:0 atIndex:1];
        [enc setBuffer:s->buf_am_idx offset:0 atIndex:2];
        [enc setBytes:&vocab_limit length:4 atIndex:3];
        [enc setBytes:&uTOut       length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(256, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (!skip_argmax_s2 && !is_mtp && s->smp_on) {
        m4_conc_barrier(enc);
        [enc setComputePipelineState:s->pso_smp_cands];
        [enc setBuffer:s->buf_logits offset:0 atIndex:0]; [enc setBuffer:s->buf_smp offset:0 atIndex:1];
        [enc setBytes:&vocab_limit length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1024, uTOut, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        m4_conc_barrier(enc);
        m4_encode_sample_pick(s, enc, T, last_only, 4096u);
    } else if (!skip_argmax_s2) {
        m4_conc_barrier(enc);
        [enc setComputePipelineState:s->pso_argmax_s2];
        [enc setBuffer:s->buf_am_val offset:0 atIndex:0];
        [enc setBuffer:s->buf_am_idx offset:0 atIndex:1];
        [enc setBuffer:s->buf_am_out offset:0 atIndex:2];
        [enc setBytes:&uTOut length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(uTOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

// The two-stage head leaves buf_logits untouched: run the full head on the kept inputs for callers that need every score.
static void m4_full_logits(q4h_engine_t *eng, q4_m4_state *s) {
    if (!s->head1b_logits_stale) return;
    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    m4_encode_dense_mm(enc, s, eng->dev, s->lm_head, s->buf_head_f32, 0, s->buf_logits, 0, s->head1b_T, M4_FULL_VOCAB);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    s->head1b_logits_stale = false;
}

static inline size_t m4_kv_k_elem_bytes(q4h_kv_fmt_t fmt) {
    return (fmt == Q4H_KV_K8 || fmt == Q4H_KV_KV8) ? sizeof(int8_t) : sizeof(uint16_t);
}
static inline size_t m4_kv_v_elem_bytes(q4h_kv_fmt_t fmt) {
    return (fmt == Q4H_KV_KV8) ? sizeof(int8_t) : sizeof(uint16_t);
}
static inline bool m4_kv_has_ks(q4h_kv_fmt_t fmt) {
    return fmt == Q4H_KV_K8 || fmt == Q4H_KV_KV8;
}
static inline bool m4_kv_has_vs(q4h_kv_fmt_t fmt) {
    return fmt == Q4H_KV_KV8;
}
static inline size_t m4_kv_bytes_per_tok_layer(q4h_kv_fmt_t fmt) {
    return 2ULL * 256ULL * (m4_kv_k_elem_bytes(fmt) + m4_kv_v_elem_bytes(fmt))
         + (m4_kv_has_ks(fmt) ? 2ULL * sizeof(float) : 0ULL)
         + (m4_kv_has_vs(fmt) ? 2ULL * sizeof(float) : 0ULL);
}
static inline const char *m4_kv_fmt_name(q4h_kv_fmt_t fmt) {
    switch (fmt) {
        case Q4H_KV_K8:   return "k8";
        case Q4H_KV_KV8:  return "kv8";
        default:          return "fp16";
    }
}

template <class LayerT>
static inline void m4_encode_qsa_prep_kv(
        q4h_engine_t *eng, q4_m4_state *s, id<MTLComputeCommandEncoder> enc,
        const LayerT &L, int q, const QsaFullArgsHost &qa,
        id<MTLBuffer> qa_buf = nil, size_t qa_off = 0) {
    q4h_ensure_mrope_buf(eng, (int)(qa.pos_start + qa.T + 16));
    [enc setComputePipelineState:s->pso_qsa_prep_kv];
    [enc setBuffer:s->buf_k_in                          offset:0 atIndex:0];
    [enc setBuffer:s->buf_v_in                          offset:0 atIndex:1];
    [enc setBuffer:s->dense_bufs[L.attn_k_norm.buf_idx] offset:L.attn_k_norm.off atIndex:2];
    [enc setBuffer:s->qsa_k[q]                          offset:0 atIndex:3];
    [enc setBuffer:s->qsa_v[q]                          offset:0 atIndex:4];
    if (qa_buf) [enc setBuffer:qa_buf offset:qa_off atIndex:5];
    else        [enc setBytes:&qa length:sizeof(qa) atIndex:5];
    if (m4_kv_has_ks(s->kv_fmt)) [enc setBuffer:s->qsa_ks[q] offset:0 atIndex:6];
    if (m4_kv_has_vs(s->kv_fmt)) [enc setBuffer:s->qsa_vs[q] offset:0 atIndex:7];
    [enc setBuffer:eng->buf_mrope_pos                   offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(2, qa.T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// NAX scores (float), probabilities (half) and one float scale per
// 32-key block need 98 bytes per key for each pair of query tokens.
static inline void m4_dispatch_prefill_attention(id<MTLComputeCommandEncoder> enc,
                                                 q4_m4_state *s, NSUInteger tokens) {
    // Dense kernels can fall back to Metal 3 independently of MoE.
    // Match the grid and storage to the actual attention library.
    if (!s->has_nax) {
        [enc setThreadgroupMemoryLength:27648 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(2, (tokens + 1) / 2, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    if (s->kv_fmt != Q4H_KV_FP16) {
        [enc setThreadgroupMemoryLength:28928 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(2, (tokens + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        return;
    }
    const NSUInteger keys = s->qsa_prefill_keys;
    if (s->qsa_norm64 & 1) {
        ++s->qsa_norm64_pf_calls;
        s->qsa_norm64_pf_rows += tokens;
    }
    const NSUInteger pairs = keys == 128 ? 1 : 4;
    const NSUInteger groups = keys == 128 ? 4 : 8;
    const NSUInteger tile = 2 * pairs;
    [enc setThreadgroupMemoryLength:pairs * keys * 98 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(2, (tokens + tile - 1) / tile, 1)
        threadsPerThreadgroup:MTLSizeMake(32, groups, 1)];
}

// Use the shared split-K scratch already allocated by q4h_qsa_init_mask.
// Draft and verifier run on the same ordered queue. The 64 token/split pairs
// fit [8,16,8,256] even for T=1, where a serial scan uses just two groups.
struct QsaIdxBatchArgsHost {
    uint32_t pos_start;
    uint32_t T;
    uint32_t n_qblk;
    uint32_t n_kblk;
};

static inline bool m4_m3u_append_qsa_index_cb(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLCommandBuffer> cb,
        id<MTLComputeCommandEncoder> __strong &enc,
        int q, const QsaFullArgsHost &qa, bool reuse_x_f16) {
    if (!s->m3u_qsa_sparse || q < 0 || q >= 10 || !qa.T) return false;
    if (s->nax_qsa_idx_skip && s->m3u_qsa_idx[q].filled == 0) return false;   // short prompt on NAX: stay dense
    auto &idx = s->m3u_qsa_idx[q];
    if (!idx.raw || !idx.pooled || qa.pos_start > idx.filled ||
        qa.pos_start >= (uint32_t)s->max_ctx || qa.T > (uint32_t)s->max_ctx - qa.pos_start) return false;
    m4_idx_raw_prepare_write(idx.raw, &idx.raw_freed_bytes,
                             (size_t)qa.pos_start * q4_idx_raw::kRowBytes);
    if (cb) {
        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, idx.k_proj, eng->buf_cur_f32, 0,
                              idx.raw, (size_t)qa.pos_start * 128u * sizeof(float), (int)qa.T, 0, 1.0f, reuse_x_f16);
    } else {
        m4_encode_dense_mm(enc, s, eng->dev, idx.k_proj, eng->buf_cur_f32, 0,
                           idx.raw, (size_t)qa.pos_start * 128u * sizeof(float), (int)qa.T);
    }
    m4_conc_barrier(enc);
    idx.filled = qa.pos_start + qa.T;
    // Rows below the block of qa.pos_start are dead (already pooled; only the
    // current 4-token block is read by qsa_index_pool).
    m4_idx_raw_release_dead(idx.raw, &idx.raw_freed_bytes,
                            q4_idx_raw::dead_bytes(qa.pos_start));
    const uint32_t n = idx.filled / 4u - qa.pos_start / 4u;
    if (n > 0u) {
        q4h_ensure_mrope_buf(eng, (int)(qa.pos_start + qa.T + 16));
        [enc setComputePipelineState:s->pso_m3u_idx_pool];
        [enc setBuffer:idx.raw offset:0 atIndex:0];
        [enc setBuffer:s->dense_bufs[idx.k_norm.buf_idx] offset:idx.k_norm.off atIndex:1];
        [enc setBuffer:idx.pooled offset:0 atIndex:2];
        [enc setBytes:&qa length:sizeof(qa) atIndex:3];
        [enc setBuffer:eng->buf_mrope_pos offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        m4_conc_barrier(enc);
    }
    return true;
}

static inline void m4_encode_qsa_decode(
        q4h_engine_t *eng, q4_m4_state *s, id<MTLComputeCommandEncoder> enc,
        int q, const QsaFullArgsHost &qa, const M4DraftIndex *index = nullptr,
        id<MTLBuffer> qa_buf = nil, size_t qa_off = 0) {
    // M3 Ultra Native Qwen4 QSA Top-512 Block-4 Sparse Decode (T = 1..8, pos >= 2052)!
    if (s->m3u_qsa_sparse && !index && q >= 0 && q < 10 && s->pso_m3u_qsa_sparse_dec && qa.T >= 1u && qa.T <= 8u) {
        id<MTLComputeCommandEncoder> enc_ref = enc;
        const bool ok_idx = m4_m3u_append_qsa_index_cb(eng, s, nil, enc_ref, q, qa, false);
        if (ok_idx && (s->nax_qsa_sparse_mode & 2) && (qa.pos_start / 4u) > 512u && s->buf_m3u_dec_scores && s->buf_m3u_dec_blocks) {
            const auto &idx = s->m3u_qsa_idx[q];
            const size_t iq_f32_bytes = (size_t)qa.T * 512u * sizeof(float);
            const size_t iq_f16_bytes = (size_t)qa.T * 512u * sizeof(uint16_t);
            if (!s->buf_m3u_iq_f32 || s->buf_m3u_iq_f32.length < iq_f32_bytes)
                s->buf_m3u_iq_f32 = [eng->dev newBufferWithLength:std::max(iq_f32_bytes, (size_t)8 * 512 * 4) options:MTLResourceStorageModePrivate];
            if (!s->buf_m3u_iq_f16 || s->buf_m3u_iq_f16.length < iq_f16_bytes)
                s->buf_m3u_iq_f16 = [eng->dev newBufferWithLength:std::max(iq_f16_bytes, (size_t)8 * 512 * 2) options:MTLResourceStorageModePrivate];
            if (s->buf_m3u_iq_f32 && s->buf_m3u_iq_f16) {
                m4_encode_dense_mm(enc, s, eng->dev, idx.q_proj, eng->buf_cur_f32, 0, s->buf_m3u_iq_f32, 0, (int)qa.T);
                m4_conc_barrier(enc);
                q4h_ensure_mrope_buf(eng, (int)(qa.pos_start + qa.T + 16));
                [enc setComputePipelineState:s->pso_m3u_idx_qbatch];
                [enc setBuffer:s->buf_m3u_iq_f32 offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[idx.q_norm.buf_idx] offset:idx.q_norm.off atIndex:1];
                [enc setBuffer:s->buf_m3u_iq_f16 offset:0 atIndex:2];
                [enc setBytes:&qa length:sizeof(qa) atIndex:3];
                [enc setBuffer:eng->buf_mrope_pos offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4, qa.T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                m4_conc_barrier(enc);

                const uint32_t n_kblk = (qa.pos_start + qa.T) / 4u;
                const uint32_t n_kblk_al = (n_kblk + 3u) & ~3u;
                QsaIdxBatchArgsHost ia = { qa.pos_start, qa.T, qa.T, n_kblk_al };
                [enc setComputePipelineState:s->pso_m3u_idx_scores_dec];
                [enc setBuffer:s->buf_m3u_iq_f16     offset:0 atIndex:0];
                [enc setBuffer:idx.pooled            offset:0 atIndex:1];
                [enc setBuffer:s->buf_m3u_dec_scores offset:0 atIndex:2];
                [enc setBytes:&ia length:sizeof(ia) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_kblk + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                m4_conc_barrier(enc);

                [enc setComputePipelineState:s->pso_m3u_idx_sel_dec];
                [enc setBuffer:s->buf_m3u_dec_scores offset:0 atIndex:0];
                [enc setBuffer:s->buf_m3u_dec_blocks offset:0 atIndex:1];
                [enc setBytes:&ia length:sizeof(ia) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(qa.T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                m4_conc_barrier(enc);

                const uint32_t splits = 64u / qa.T;
                [enc setComputePipelineState:s->pso_m3u_qsa_sparse_dec];
                [enc setBuffer:s->buf_q_fp16         offset:0 atIndex:0];
                [enc setBuffer:s->qsa_k[q]           offset:0 atIndex:1];
                [enc setBuffer:s->qsa_v[q]           offset:0 atIndex:2];
                [enc setBuffer:eng->qsa_buf_splitk_o offset:0 atIndex:3];
                [enc setBuffer:eng->qsa_buf_splitk_ml offset:0 atIndex:4];
                [enc setBytes:&qa length:sizeof(qa) atIndex:5];
                [enc setBuffer:s->buf_m3u_dec_blocks offset:0 atIndex:6];
                if (s->kv_fmt != Q4H_KV_FP16) {
                    [enc setBuffer:(s->qsa_ks[q] ?: s->buf_dummy_ane) offset:0 atIndex:7];
                    [enc setBuffer:(s->qsa_vs[q] ?: s->buf_dummy_ane) offset:0 atIndex:8];
                }
                [enc dispatchThreadgroups:MTLSizeMake(2, qa.T, splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                m4_conc_barrier(enc);

                [enc setComputePipelineState:s->pso_gate_split_reduce];
                [enc setBuffer:eng->qsa_buf_splitk_o  offset:0 atIndex:0];
                [enc setBuffer:eng->qsa_buf_splitk_ml offset:0 atIndex:1];
                [enc setBuffer:s->buf_q_gate          offset:0 atIndex:2];
                [enc setBuffer:s->buf_gdn_out         offset:0 atIndex:3];
                [enc setBytes:&splits length:sizeof(splits) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(16, qa.T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
        }
    }
    const uint32_t split_min_pos = (s->is_wide_gpu && eng->mmap_direct_experts) ? 32u : 512u;
    const bool split = qa.pos_start >= split_min_pos && qa.T >= 1 && qa.T <= M4_MAX_VERIFY_T &&
                       s->pso_gate_split_part && s->pso_gate_split_reduce;
    // The one-row pipeline saves the duplicate softmax of an odd tail.
    // Keep the paired pipeline for longer scans where the benefit reversed.
    const bool single = qa.T == 1 && qa.pos_start < 18 * 1024 && s->pso_gate_split_one;
    // Each NAX partition needs at least one complete 64-key tile. Keep
    // single-token draft steps and short or two-token scans on the SIMD path.
    const bool nax = split && s->kv_fmt == Q4H_KV_FP16 && s->pso_gate_split_nax && qa.T >= 3 && qa.pos_start >= 4096;
    auto part = index ? index->attend : nax ? s->pso_gate_split_nax :
                single ? s->pso_gate_split_one : s->pso_gate_split_part;
    [enc setComputePipelineState:split ? part : s->pso_qsa_attend];
    [enc setBuffer:s->buf_q_fp16 offset:0 atIndex:0];
    [enc setBuffer:s->qsa_k[q]   offset:0 atIndex:1];
    [enc setBuffer:s->qsa_v[q]   offset:0 atIndex:2];
    if (qa_buf) [enc setBuffer:qa_buf offset:qa_off atIndex:5];
    else        [enc setBytes:&qa length:sizeof(qa) atIndex:5];
    if (!split) {
        [enc setBuffer:s->buf_q_gate  offset:0 atIndex:3];
        [enc setBuffer:s->buf_gdn_out offset:0 atIndex:4];
        if (s->kv_fmt != Q4H_KV_FP16) {
            [enc setBuffer:(s->qsa_ks[q] ?: s->buf_dummy_ane) offset:0 atIndex:6];
            [enc setBuffer:(s->qsa_vs[q] ?: s->buf_dummy_ane) offset:0 atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(2, qa.T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    const uint32_t max_splits = 64u / qa.T;
    const uint32_t splits = (qa.pos_start < 512u)
        ? std::min(max_splits, std::max(2u, (qa.pos_start + 31u) / 32u))
        : max_splits;
    [enc setBuffer:eng->qsa_buf_splitk_o  offset:0 atIndex:3];
    [enc setBuffer:eng->qsa_buf_splitk_ml offset:0 atIndex:4];
    if (index) [enc setBuffer:index->blocks offset:0 atIndex:6];
    if (s->kv_fmt != Q4H_KV_FP16) {
        if (!index) [enc setBuffer:s->buf_dummy_ane offset:0 atIndex:6];
        [enc setBuffer:(s->qsa_ks[q] ?: s->buf_dummy_ane) offset:0 atIndex:7];
        [enc setBuffer:(s->qsa_vs[q] ?: s->buf_dummy_ane) offset:0 atIndex:8];
    }
    if (nax) {
        [enc setThreadgroupMemoryLength:s->qsa_split_bytes atIndex:0];
        ++s->qsa_nax_decode_calls;
        s->qsa_nax_decode_rows += qa.T;
    }
    [enc dispatchThreadgroups:MTLSizeMake(2, (qa.T + 1) / 2, splits)
        threadsPerThreadgroup:(nax ? MTLSizeMake(32, 2, 1) : MTLSizeMake(256, 1, 1))];
    m4_conc_barrier(enc);

    if (s->dec_wide_spread > 0 && s->pso_exp_wide_qsa_split_reduce) {
        [enc setComputePipelineState:s->pso_exp_wide_qsa_split_reduce];
        [enc setBuffer:eng->qsa_buf_splitk_o  offset:0 atIndex:0];
        [enc setBuffer:eng->qsa_buf_splitk_ml offset:0 atIndex:1];
        [enc setBuffer:s->buf_q_gate          offset:0 atIndex:2];
        [enc setBuffer:s->buf_gdn_out         offset:0 atIndex:3];
        [enc setBytes:&splits length:sizeof(splits) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32, qa.T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        [enc setComputePipelineState:s->pso_gate_split_reduce];
        [enc setBuffer:eng->qsa_buf_splitk_o  offset:0 atIndex:0];
        [enc setBuffer:eng->qsa_buf_splitk_ml offset:0 atIndex:1];
        [enc setBuffer:s->buf_q_gate          offset:0 atIndex:2];
        [enc setBuffer:s->buf_gdn_out         offset:0 atIndex:3];
        [enc setBytes:&splits length:sizeof(splits) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(16, qa.T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

// The head has finished consuming the residuals. MTP catch-up reads the
// saved rows through buf_ple_key and writes its intermediate values through
// buf_res_hc. The last pass needs only Q4_MAX_T rows for those writes.
// Keep the wavefront scheduler's independently owned slot bindings intact.
static void m4_save_prefill_h(q4h_engine_t *eng, q4_m4_state *s, int T) {
    const size_t bytes = (size_t)T * Q4_HC_DIM * sizeof(float);
    if (!s->wf_active && (s->pf_ple_trimmed || eng->buf_res_hc.length == eng->buf_ple_key.length)) {
        id<MTLBuffer> saved = eng->buf_res_hc;
        eng->buf_res_hc = eng->buf_ple_key;
        eng->buf_ple_key = saved;
        s->pf_handoff_bytes += bytes;
    } else {
        memcpy(eng->buf_ple_key.contents, eng->buf_res_hc.contents, bytes);
    }
}

static inline void m4_encode_gdn_recur_decode(
        const q4_m4_state *s, id<MTLComputeCommandEncoder> enc,
        const M4LayerWeights &L, int g, int rd_ping, int wr_ping, const GdnArgsHost &ga) {
    const bool w8 = (s->pso_gdn_recur_w8 != nil);
    [enc setComputePipelineState:(w8 ? s->pso_gdn_recur_w8 : s->pso_gdn_recur)];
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
    if (w8) {
        [enc dispatchThreadgroups:MTLSizeMake(32, 8, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
}

static inline void m4_encode_gdn_norm_gate(
        const q4_m4_state *s, id<MTLComputeCommandEncoder> enc, const M4LayerWeights &L, uint32_t uT) {
    if (s->pso_gdn_norm_gate_fast) {
        [enc setComputePipelineState:s->pso_gdn_norm_gate_fast];
        [enc setBuffer:s->buf_gdn_out                    offset:0 atIndex:0];
        [enc setBuffer:s->buf_qkvz                       offset:0 atIndex:1];
        [enc setBuffer:s->dense_bufs[L.ssm_norm.buf_idx] offset:L.ssm_norm.off atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8, (uT + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    if (s->dec_wide_spread > 0 && s->pso_exp_wide_gdn_norm_gate) {
        [enc setComputePipelineState:s->pso_exp_wide_gdn_norm_gate];
        [enc setBuffer:s->buf_gdn_out                    offset:0 atIndex:0];
        [enc setBuffer:s->buf_qkvz                       offset:0 atIndex:1];
        [enc setBuffer:s->dense_bufs[L.ssm_norm.buf_idx] offset:L.ssm_norm.off atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return;
    }
    [enc setComputePipelineState:s->pso_gdn_norm_gate];
    [enc setBuffer:s->buf_gdn_out                    offset:0 atIndex:0];
    [enc setBuffer:s->buf_qkvz                       offset:0 atIndex:1];
    [enc setBuffer:s->dense_bufs[L.ssm_norm.buf_idx] offset:L.ssm_norm.off atIndex:2];
    [enc setBytes:&uT length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(32, uT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void m4_encode_gdn_recur_chunk(
        q4_m4_state *s, id<MTLComputeCommandEncoder> enc,
        const M4LayerWeights &L, int g, int rd_ping, int wr_ping, const GdnArgsHost &ga) {
    if ((s->m3u_opt || (s->nax_gdn && ga.T >= 256u)) && s->pso_m3u_gdn_prep && (s->pso_m3u_gdn_pipe12_w16 || s->pso_m3u_gdn_pipe12 || s->pso_m3u_gdn_c8)) {   // NAX: long prefill chunks only
        const uint32_t uT = ga.T;
        [enc setComputePipelineState:s->pso_m3u_gdn_prep];
        [enc setBuffer:s->buf_conv_out                   offset:0 atIndex:0];
        [enc setBuffer:s->buf_ba                         offset:0 atIndex:1];
        [enc setBuffer:s->dense_bufs[L.ssm_a.buf_idx]    offset:L.ssm_a.off  atIndex:2];
        [enc setBuffer:s->dense_bufs[L.ssm_dt.buf_idx]   offset:L.ssm_dt.off atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        m4_conc_barrier(enc);
        if (s->pso_m3u_gdn_pipe12_w16) {
            [enc setComputePipelineState:s->pso_m3u_gdn_pipe12_w16];
            [enc setBuffer:s->buf_conv_out                   offset:0 atIndex:0];
            [enc setBuffer:s->buf_ba                         offset:0 atIndex:1];
            [enc setBuffer:s->gdn_rec_state[rd_ping][g]      offset:0 atIndex:2];
            [enc setBuffer:s->gdn_rec_state[wr_ping][g]      offset:0 atIndex:3];
            [enc setBuffer:s->buf_gdn_out                    offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(16, 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        if (s->pso_m3u_gdn_pipe12) {
            [enc setComputePipelineState:s->pso_m3u_gdn_pipe12];
            [enc setBuffer:s->buf_conv_out                   offset:0 atIndex:0];
            [enc setBuffer:s->buf_ba                         offset:0 atIndex:1];
            [enc setBuffer:s->gdn_rec_state[rd_ping][g]      offset:0 atIndex:2];
            [enc setBuffer:s->gdn_rec_state[wr_ping][g]      offset:0 atIndex:3];
            [enc setBuffer:s->buf_gdn_out                    offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(8, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:s->pso_m3u_gdn_c8];
        [enc setBuffer:s->buf_conv_out                   offset:0 atIndex:0];
        [enc setBuffer:s->buf_ba                         offset:0 atIndex:1];
        [enc setBuffer:s->gdn_rec_state[rd_ping][g]      offset:0 atIndex:2];
        [enc setBuffer:s->gdn_rec_state[wr_ping][g]      offset:0 atIndex:3];
        [enc setBuffer:s->buf_gdn_out                    offset:0 atIndex:4];
        [enc setBytes:&ga length:sizeof(ga) atIndex:5];
        [enc setThreadgroupMemoryLength:4096 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(32, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        return;
    }
    [enc setComputePipelineState:s->pso_gdn_chunk16];
    [enc setBuffer:s->buf_conv_out                   offset:0 atIndex:0];
    [enc setBuffer:s->buf_ba                         offset:0 atIndex:1];
    [enc setBuffer:s->dense_bufs[L.ssm_a.buf_idx]    offset:L.ssm_a.off  atIndex:2];
    [enc setBuffer:s->dense_bufs[L.ssm_dt.buf_idx]   offset:L.ssm_dt.off atIndex:3];
    [enc setBuffer:s->gdn_rec_state[rd_ping][g]      offset:0 atIndex:4];
    [enc setBuffer:s->gdn_rec_state[wr_ping][g]      offset:0 atIndex:5];
    [enc setBuffer:s->buf_gdn_out                    offset:0 atIndex:6];
    [enc setBytes:&ga length:sizeof(ga) atIndex:7];
    [enc setThreadgroupMemoryLength:23296 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

static inline void m4_prepare_qsa_query(q4h_engine_t *eng, q4_m4_state *s, id<MTLComputeCommandEncoder> enc,
                                        int il, const QsaFullArgsHost &qa) {
    q4h_ensure_mrope_buf(eng, (int)(qa.pos_start + qa.T + 16));
    const auto &L = s->layers[il];
    const uint32_t uT = qa.T;
    uint32_t q_prep_y = (uT >= 16 && s->has_nax) ? ((uT + 7u) & ~7u) : uT;
    [enc setComputePipelineState:s->pso_qsa_prep_q];
    [enc setBuffer:s->buf_q_full                         offset:0 atIndex:0];
    [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx]  offset:L.attn_q_norm.off atIndex:1];
    [enc setBuffer:s->buf_q_fp16                         offset:0 atIndex:2];
    [enc setBuffer:s->buf_q_gate                         offset:0 atIndex:3];
    [enc setBytes:&qa length:sizeof(qa) atIndex:4];
    [enc setBuffer:eng->buf_mrope_pos                    offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(16, q_prep_y, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void m4_attend_qsa(q4h_engine_t *eng, q4_m4_state *s, id<MTLComputeCommandEncoder> enc,
                                 int q, const QsaFullArgsHost &qa) {
    const uint32_t uT = qa.T;
    if (uT >= 16 && s->pso_qsa_attend_pre) {
        // The dynamic allocation must match the key tile selected at library compile time.
        const bool m3u_qsa = s->pso_m3u_qsa_pre && !s->has_nax;
        [enc setComputePipelineState:(m3u_qsa ? s->pso_m3u_qsa_pre : s->pso_qsa_attend_pre)];
        [enc setBuffer:s->buf_q_fp16  offset:0 atIndex:0];
        [enc setBuffer:s->qsa_k[q]    offset:0 atIndex:1];
        [enc setBuffer:s->qsa_v[q]    offset:0 atIndex:2];
        [enc setBuffer:s->buf_q_gate  offset:0 atIndex:3];
        [enc setBuffer:s->buf_gdn_out offset:0 atIndex:4];
        [enc setBytes:&qa length:sizeof(qa) atIndex:5];
        if (s->kv_fmt != Q4H_KV_FP16) {
            [enc setBuffer:(s->qsa_ks[q] ?: s->buf_dummy_ane) offset:0 atIndex:6];
            [enc setBuffer:(s->qsa_vs[q] ?: s->buf_dummy_ane) offset:0 atIndex:7];
        }
        if (m3u_qsa) {
            if (s->is_m1_mac && s->kv_fmt == Q4H_KV_FP16) {
                // M1 Max dense QSA: qsa_attend_prefill_m3u_t6_q1_s0 (+26% faster than t4_q1_s0 on Apple7!)
                [enc setThreadgroupMemoryLength:25600 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(2, (uT + 5) / 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 12, 1)];
            } else {
                // qsa_attend_prefill_m3u_t4_q1_s0: 16 KiB K/V tile + 4 x 1.5 KiB scores/probabilities.
                [enc setThreadgroupMemoryLength:22528 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(2, (uT + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
        } else {
            m4_dispatch_prefill_attention(enc, s, uT);
        }
    } else {
        m4_encode_qsa_decode(eng, s, enc, q, qa);
    }
}

static inline void m4_attend_qsa_cb(q4h_engine_t *eng, q4_m4_state *s,
                                    id<MTLCommandBuffer> cb,
                                    id<MTLComputeCommandEncoder> __strong &enc,
                                    int q, const QsaFullArgsHost &qa) {
    const uint32_t uT = qa.T;
    if (uT >= 16 && s->m3u_qsa_sparse && q >= 0 && q < 10) {
        const bool ok_idx = m4_m3u_append_qsa_index_cb(eng, s, cb, enc, q, qa, /*reuse_x_f16=*/true);
        const uint32_t n_qblk = (uT + 3u) / 4u;
        const uint32_t n_kblk = (qa.pos_start + uT) / 4u;
        const uint32_t n_kblk_al = (n_kblk + 3u) & ~3u;
        if (ok_idx && (s->nax_qsa_sparse_mode & 1) && n_kblk > 512u && n_kblk > s->nax_qsa_sparse_min_blk && (s->pso_nax_qsa_sparse_pf || s->pso_m3u_qsa_sparse_pf)) {
            const auto &idx = s->m3u_qsa_idx[q];
            const size_t iq_f32_b = (size_t)uT * 512u * sizeof(float);
            const size_t iq_f16_b = (size_t)uT * 512u * sizeof(uint16_t);
            const size_t sc_b     = (size_t)n_qblk * (size_t)n_kblk_al * sizeof(uint32_t);
            const size_t bl_b     = (size_t)n_qblk * 512u * sizeof(uint32_t);
            if (!s->buf_m3u_iq_f32 || s->buf_m3u_iq_f32.length < iq_f32_b)
                s->buf_m3u_iq_f32 = m4_alloc_metal_buf_no2g(eng->dev, iq_f32_b, MTLResourceStorageModePrivate);
            if (!s->buf_m3u_iq_f16 || s->buf_m3u_iq_f16.length < iq_f16_b)
                s->buf_m3u_iq_f16 = [eng->dev newBufferWithLength:iq_f16_b options:MTLResourceStorageModePrivate];
            if (!s->buf_m3u_idx_scores || s->buf_m3u_idx_scores.length < sc_b)
                s->buf_m3u_idx_scores = [eng->dev newBufferWithLength:sc_b options:MTLResourceStorageModePrivate];
            if (!s->buf_m3u_idx_blocks || s->buf_m3u_idx_blocks.length < bl_b)
                s->buf_m3u_idx_blocks = [eng->dev newBufferWithLength:bl_b options:MTLResourceStorageModePrivate];
            if (s->buf_m3u_iq_f32 && s->buf_m3u_iq_f16 && s->buf_m3u_idx_scores && s->buf_m3u_idx_blocks) {
                if (cb) {
                    m4_encode_dense_mm_cb(cb, enc, s, eng->dev, idx.q_proj, eng->buf_cur_f32, 0,
                                          s->buf_m3u_iq_f32, 0, (int)uT, 0, 1.0f, /*reuse_x_f16=*/true);
                } else {
                    m4_encode_dense_mm(enc, s, eng->dev, idx.q_proj, eng->buf_cur_f32, 0, s->buf_m3u_iq_f32, 0, (int)uT);
                }
                m4_conc_barrier(enc);   // both branches: without it the next kernel read the previous layer's queries (output changed from run to run)
                q4h_ensure_mrope_buf(eng, (int)(qa.pos_start + uT + 16));
                [enc setComputePipelineState:s->pso_m3u_idx_qbatch];
                [enc setBuffer:s->buf_m3u_iq_f32 offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[idx.q_norm.buf_idx] offset:idx.q_norm.off atIndex:1];
                [enc setBuffer:s->buf_m3u_iq_f16 offset:0 atIndex:2];
                [enc setBytes:&qa length:sizeof(qa) atIndex:3];
                [enc setBuffer:eng->buf_mrope_pos offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4, uT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                m4_conc_barrier(enc);

                QsaIdxBatchArgsHost ia = { qa.pos_start, uT, n_qblk, n_kblk_al };
                [enc setComputePipelineState:s->pso_m3u_idx_scores_pf];
                [enc setBuffer:s->buf_m3u_iq_f16     offset:0 atIndex:0];
                [enc setBuffer:idx.pooled            offset:0 atIndex:1];
                [enc setBuffer:s->buf_m3u_idx_scores offset:0 atIndex:2];
                [enc setBytes:&ia length:sizeof(ia) atIndex:3];
                [enc setThreadgroupMemoryLength:8192 atIndex:0];
                static const int qrep = [] { const char *e = getenv("Q4H_QSA_REP"); return e ? atoi(e) : 0; }();   // profiling: 1 scores, 2 select, 4 attend, x5
                for (int r = 0; r < ((qrep & 1) ? 5 : 1); ++r)
                [enc dispatchThreadgroups:MTLSizeMake((n_kblk + 63u) / 64u, n_qblk, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                m4_conc_barrier(enc);

                [enc setComputePipelineState:s->pso_m3u_idx_sel_pf];
                [enc setBuffer:s->buf_m3u_idx_scores offset:0 atIndex:0];
                [enc setBuffer:s->buf_m3u_idx_blocks offset:0 atIndex:1];
                [enc setBytes:&ia length:sizeof(ia) atIndex:2];
                for (int r = 0; r < ((qrep & 2) ? 5 : 1); ++r)
                [enc dispatchThreadgroups:MTLSizeMake(n_qblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                m4_conc_barrier(enc);

                [enc setComputePipelineState:(s->pso_nax_qsa_sparse_pf ? s->pso_nax_qsa_sparse_pf : s->pso_m3u_qsa_sparse_pf)];
                [enc setBuffer:s->buf_q_fp16         offset:0 atIndex:0];
                [enc setBuffer:s->qsa_k[q]           offset:0 atIndex:1];
                [enc setBuffer:s->qsa_v[q]           offset:0 atIndex:2];
                [enc setBuffer:s->buf_q_gate         offset:0 atIndex:3];
                [enc setBuffer:s->buf_gdn_out        offset:0 atIndex:4];
                [enc setBytes:&qa length:sizeof(qa) atIndex:5];
                [enc setBuffer:s->buf_m3u_idx_blocks offset:0 atIndex:6];
                if (s->pso_nax_qsa_sparse_pf) {
                    [enc setBuffer:(s->qsa_ks[q] ?: s->buf_dummy_ane) offset:0 atIndex:7];
                    [enc setBuffer:(s->qsa_vs[q] ?: s->buf_dummy_ane) offset:0 atIndex:8];
                    for (int r = 0; r < ((qrep & 4) ? 5 : 1); ++r)
                    [enc dispatchThreadgroups:MTLSizeMake(2, n_qblk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                [enc setBuffer:(s->qsa_ks[q] ?: s->buf_dummy_ane) offset:0 atIndex:7];
                [enc setBuffer:(s->qsa_vs[q] ?: s->buf_dummy_ane) offset:0 atIndex:8];
                [enc setThreadgroupMemoryLength:26368 atIndex:0];
                for (int r = 0; r < ((qrep & 4) ? 5 : 1); ++r)
                [enc dispatchThreadgroups:MTLSizeMake(2, (uT + 1u) / 2u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                return;
            }
        }
    }
    m4_attend_qsa(eng, s, enc, q, qa);
}

static void m4_forward_trunk(
        q4h_engine_t *eng, q4_m4_state *s,
        const int32_t *tokens, int T, int pos0,
        bool need_logits, bool last_only,
        bool save_trunk_h, bool save_gdn_rb,
        int32_t *out_toks,
        bool use_seq_pf = false,
        bool seed_slru_from_pf = false) {
    double t_all0 = CFAbsoluteTimeGetCurrent();

    if (use_seq_pf && s->pf_n_bufs > 0) {
        m4_pf_start(eng, s, 0, 0);
    }

    double t_ep0 = CFAbsoluteTimeGetCurrent();
    q4h_embed_and_ple_gather(eng, tokens, T);
    s->stats.ms_embed_ple += (CFAbsoluteTimeGetCurrent() - t_ep0) * 1000.0;

    uint32_t uT = (uint32_t)T;
    int rd_ping = s->gdn_ping;
    int wr_ping = 1 - rd_ping;

    for (int il = 0; il < 40; il++) {
        @autoreleasepool {
        const auto &L = s->layers[il];

        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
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

            PleArgsHost pa = { uT, (save_gdn_rb && T <= M4_MAX_VERIFY_T) ? 1u : 0u, 0u };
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
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_qkv_gate,  eng->buf_cur_f32, 0, s->buf_qkvz, 0, T, 0, 1.0f, false);
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.ssm_beta_alpha, eng->buf_cur_f32, 0, s->buf_ba,   0, T, 0, 1.0f, true);

            if (save_gdn_rb) {
                [enc setComputePipelineState:s->pso_gdn_save_qkv];
                [enc setBuffer:s->buf_qkvz         offset:0 atIndex:0];
                [enc setBuffer:s->gdn_qkv_saved[g] offset:0 atIndex:1];
                [enc setBytes:&uT length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            GdnArgsHost ga = { uT, (uint32_t)g, save_gdn_rb ? 1u : 0u, 0u };
            if (T >= 32 && !save_gdn_rb && s->pso_gdn_conv_par && s->pso_gdn_conv_upd) {
                [enc setComputePipelineState:s->pso_gdn_conv_par];
                [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:s->pso_gdn_conv_upd];
                [enc setBuffer:s->buf_qkvz          offset:0 atIndex:0];
                [enc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:1];
                [enc setBytes:&ga length:sizeof(ga) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:s->pso_gdn_conv];
                [enc setBuffer:s->buf_qkvz                             offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx]     offset:L.ssm_conv1d.off atIndex:1];
                [enc setBuffer:s->gdn_conv_state[g]                    offset:0 atIndex:2];
                [enc setBuffer:s->gdn_conv_bak[g]                      offset:0 atIndex:3];
                [enc setBuffer:s->buf_conv_out                         offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            if (((T >= 32 && s->pso_gdn_chunk16) || (T >= 16 && s->m3u_opt && s->pso_m3u_gdn_c8)) && !save_gdn_rb) {
                m4_encode_gdn_recur_chunk(s, enc, L, g, rd_ping, wr_ping, ga);
            } else {
                m4_encode_gdn_recur_decode(s, enc, L, g, rd_ping, wr_ping, ga);
            }

            m4_encode_gdn_norm_gate(s, enc, L, uT);

            m4_encode_dense_mm(enc, s, eng->dev, L.ssm_out, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
        } else {
            int q = L.qsa_idx;
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, T);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, T);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, T);

            QsaFullArgsHost qa = { (uint32_t)pos0, uT, (uint32_t)s->max_ctx };
            m4_prepare_qsa_query(eng, s, enc, il, qa);
            m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa);

            m4_attend_qsa(eng, s, enc, q, qa);
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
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
        q4h_commit_and_wait_fast(eng, cb, (T > 8) ? -2 : -1);
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[3] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        m4_collect_pending_gpu_times(s);

        m4_run_ffn_shexp_and_moe_async(eng, s, il, T, use_seq_pf, seed_slru_from_pf);
        } // @autoreleasepool
    }

    // Finalize layer 39 combine + optional LM Head + GPU Argmax in 1 CB!
    @autoreleasepool {
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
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
        q4h_commit_and_wait_fast(eng, cb, (T > 8) ? -2 : (need_logits ? 4500 : -1));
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
        if (T > M4_MAX_T) {
            m4_save_prefill_h(eng, s, T);
        } else {
            q4h_save_trunk_h(eng, T);
        }
    }
    s->stats.ms_trunk += (CFAbsoluteTimeGetCurrent() - t_all0) * 1000.0;
}

static void m4_mtp_fill_eh_in_cpu(q4h_engine_t *eng, const int32_t *toks, int T, bool is_single, int h_src, int trunk_idx, bool use_pending_t0, int saved_off = 0, const float *saved_h_override = nullptr, float *destination = nullptr, int pos_base = -1) {
    const uint8_t *sb = (const uint8_t *)eng->small_mmap;
    const auto &s_enorm = eng->small_map.at("blk.40.nextn.enorm.weight");
    const auto &s_hnorm = eng->small_map.at("blk.40.nextn.hnorm.weight");
    const float *w_enorm = (const float *)(sb + s_enorm.offset);
    const float *w_hnorm = (const float *)(sb + s_hnorm.offset);

    float *eh_in_all = destination ? destination : (float *)eng->buf_mtp_eh_in.contents;
    const float *saved_h = saved_h_override ? saved_h_override : eng->saved_trunk_h.data();
    const float *pend_h  = eng->pending_h.data();
    const float *mtp_h   = eng->saved_mtp_h.data();
    const uint16_t *tok_tbl = !eng->tok_embd_ram.empty() ? eng->tok_embd_ram.data() : eng->tok_embd_mmap;
    const uint64_t tok_off  = eng->tok_embd_info.file_off;
    const int      gguf_fd  = eng->gguf_fd;
    const bool     check_vis = (pos_base >= 0 && !eng->vision_spans.empty());

    auto do_prep = ^(size_t t) {
        float e_f32[Q4_D];
        float sse = 0.0f;
        const float *vis = check_vis ? q4h_find_vision_emb(eng, pos_base + (int)t) : nullptr;
        if (vis) {
            for (int d = 0; d < Q4_D; d++) {
                float v = vis[d];
                e_f32[d] = v;
                sse += v * v;
            }
        } else {
            uint16_t row_buf[Q4_D];
            const uint16_t *bf16 = tok_tbl ? (tok_tbl + (size_t)toks[t] * Q4_D) : row_buf;
            if (!tok_tbl) {
                ::pread(gguf_fd, row_buf, Q4_D * sizeof(uint16_t), (off_t)(tok_off + (uint64_t)toks[t] * Q4_D * 2));
            }
            for (int d = 0; d < Q4_D; d++) {
                float v = bf16_to_f32(bf16[d]);
                e_f32[d] = v;
                sse += v * v;
            }
        }
        float ie = 1.0f / sqrtf(sse / (float)Q4_D + Q4_EPS);
        for (int d = 0; d < Q4_D; d++) e_f32[d] *= ie * w_enorm[d];

        const float *h_ptr = pend_h;
        if (is_single) {
            if (h_src == 1)      h_ptr = saved_h + (size_t)trunk_idx * Q4_HC_DIM;
            else if (h_src == 2) h_ptr = mtp_h;
        } else {
            size_t g_t = (size_t)saved_off + t;
            h_ptr = (use_pending_t0 && g_t == 0)
                ? pend_h
                : (saved_h + (size_t)(use_pending_t0 ? (g_t - 1) : g_t) * Q4_HC_DIM);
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

// Append projections using the same input as the draft K/V path. Recompute
// any newly complete four-token group, including a split across two calls.
static bool m4_append_draft_index(q4h_engine_t *eng, q4_m4_state *s, id<MTLComputeCommandEncoder> __strong &enc,
                                  const QsaFullArgsHost &qa, id<MTLCommandBuffer> cb = nil, bool reuse_x_f16 = false) {
    auto &idx = s->draft_index;
    if (!idx.raw || !qa.T || qa.pos_start > idx.filled || qa.pos_start >= uint32_t(s->max_ctx) ||
        qa.T > uint32_t(s->max_ctx) - qa.pos_start) return false;
    m4_idx_raw_prepare_write(idx.raw, &idx.raw_freed_bytes,
                             size_t(qa.pos_start) * q4_idx_raw::kRowBytes);
    if (cb) {
        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, idx.key, eng->buf_cur_f32, 0, idx.raw,
                              size_t(qa.pos_start) * 128 * sizeof(float), (int)qa.T, 0, 1.0f, reuse_x_f16);
    } else {
        m4_encode_dense_mm(enc, s, eng->dev, idx.key, eng->buf_cur_f32, 0, idx.raw,
                           size_t(qa.pos_start) * 128 * sizeof(float), qa.T);
    }
    m4_conc_barrier(enc);
    idx.filled = qa.pos_start + qa.T;
    const uint32_t first_blk = std::min(idx.pooled_blocks, qa.pos_start / 4u);
    m4_idx_raw_release_dead(idx.raw, &idx.raw_freed_bytes,
                            q4_idx_raw::dead_bytes(first_blk * 4u));
    const uint32_t end_blk = idx.filled / 4u;
    if (end_blk > first_blk) {
        const uint32_t n = end_blk - first_blk;
        QsaFullArgsHost pa = { first_blk * 4u, n * 4u, qa.max_ctx };
        q4h_ensure_mrope_buf(eng, (int)(end_blk * 4u + 16u));
        [enc setComputePipelineState:idx.pool];
        [enc setBuffer:idx.raw offset:0 atIndex:0];
        [enc setBuffer:s->dense_bufs[idx.kn.buf_idx] offset:idx.kn.off atIndex:1];
        [enc setBuffer:idx.pooled offset:0 atIndex:2];
        [enc setBytes:&pa length:sizeof(pa) atIndex:3];
        [enc setBuffer:eng->buf_mrope_pos offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        m4_conc_barrier(enc);
        idx.pooled_blocks = end_blk;
    }
    return true;
}

static void m4_draft_attention(q4h_engine_t *eng, q4_m4_state *s, id<MTLComputeCommandEncoder> enc,
                               int q, const QsaFullArgsHost &qa) {
    if (!m4_append_draft_index(eng, s, enc, qa) || qa.T != 1 || qa.pos_start < 6144) {
        m4_encode_qsa_decode(eng, s, enc, q, qa);
        return;
    }
    auto &idx = s->draft_index;
    m4_encode_dense_mm(enc, s, eng->dev, idx.query, eng->buf_cur_f32, 0, idx.query_f32, 0, 1);
    m4_conc_barrier(enc);
    q4h_ensure_mrope_buf(eng, (int)(qa.pos_start + qa.T + 16));
    [enc setComputePipelineState:idx.normalize];
    [enc setBuffer:idx.query_f32 offset:0 atIndex:0];
    [enc setBuffer:s->dense_bufs[idx.qn.buf_idx] offset:idx.qn.off atIndex:1];
    [enc setBuffer:idx.query_f16 offset:0 atIndex:2];
    [enc setBytes:&qa length:sizeof(qa) atIndex:3];
    [enc setBuffer:eng->buf_mrope_pos offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    m4_conc_barrier(enc);
    const uint32_t n = idx.filled / 4;
    if (s->m3u_opt && s->pso_m3u_idx_scores_dec && s->pso_m3u_idx_sel_dec) {
        const uint32_t n_al = (n + 3u) & ~3u;
        QsaIdxBatchArgsHost ia = { idx.filled, 1u, 1u, n_al };
        [enc setComputePipelineState:s->pso_m3u_idx_scores_dec];
        [enc setBuffer:idx.query_f16 offset:0 atIndex:0];
        [enc setBuffer:idx.pooled    offset:0 atIndex:1];
        [enc setBuffer:idx.scores    offset:0 atIndex:2];
        [enc setBytes:&ia length:sizeof(ia) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        m4_conc_barrier(enc);
        [enc setComputePipelineState:s->pso_m3u_idx_sel_dec];
        [enc setBuffer:idx.scores offset:0 atIndex:0];
        [enc setBuffer:idx.blocks offset:0 atIndex:1];
        [enc setBytes:&ia length:sizeof(ia) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4_conc_barrier(enc);
    } else {
        [enc setComputePipelineState:idx.score];
        [enc setBuffer:idx.query_f16 offset:0 atIndex:0];
        [enc setBuffer:idx.pooled offset:0 atIndex:1];
        [enc setBuffer:idx.scores offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        m4_conc_barrier(enc);
        [enc setComputePipelineState:idx.select];
        [enc setBuffer:idx.scores offset:0 atIndex:0];
        [enc setBuffer:idx.blocks offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof(n) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m4_conc_barrier(enc);
    }
    QsaFullArgsHost reduced = qa;
    reduced.pos_start = 2048 + idx.filled % 4 - 1;
    m4_encode_qsa_decode(eng, s, enc, q, reduced, &idx);
    ++idx.calls;
    idx.scanned += idx.filled;
    idx.selected += reduced.pos_start + 1;
}

static void m4_mtp_kv_catchup(q4h_engine_t *eng, q4_m4_state *s, const int32_t *toks, int T, int pos0, bool use_pending_t0) {
    if (T <= 0) return;
    double t0 = CFAbsoluteTimeGetCurrent();
    const auto &L = s->layers[40];
    const auto &s_eh = eng->small_map.at("blk.40.nextn.eh_proj.weight");
    int q = L.qsa_idx;

#if !TARGET_OS_IPHONE
    // M3 Ultra GPU-side MTP KV catchup: eliminates CPU m4_mtp_fill_eh_in_cpu + 16 sync bubbles!
    if (s->m3u_opt && eng->all_experts_resident && s->m3u_mps_dense && T > Q4_MAX_T && !s->wf_active &&
        s->pso_m3u_mtp_eh_f16 && s->buf_tok_embd_bf16 && eng->vision_spans.empty()) {
        id<MTLBuffer> saved_h_buf = s->pf_saved_h ?: eng->buf_ple_key;
        const size_t toks_b = (size_t)T * sizeof(int32_t);
        if (!s->buf_m3u_mtp_toks || s->buf_m3u_mtp_toks.length < toks_b)
            s->buf_m3u_mtp_toks = [eng->dev newBufferWithLength:std::max(toks_b, (size_t)4096 * 4) options:MTLResourceStorageModeShared];
        if (!s->buf_m3u_mtp_pend)
            s->buf_m3u_mtp_pend = [eng->dev newBufferWithLength:Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        if (saved_h_buf && s->buf_m3u_mtp_toks && s->buf_m3u_mtp_pend) {
            memcpy(s->buf_m3u_mtp_toks.contents, toks, toks_b);
            memcpy(s->buf_m3u_mtp_pend.contents, eng->pending_h.data(), Q4_HC_DIM * sizeof(float));
            const auto &s_enorm = eng->small_map.at("blk.40.nextn.enorm.weight");
            const auto &s_hnorm = eng->small_map.at("blk.40.nextn.hnorm.weight");
            const int max_sub = std::min(T, std::min(eng->scratch_cap_T, 2048));
            const size_t eh_f16_b = (size_t)max_sub * Q4_HC * (2 * Q4_D) * sizeof(uint16_t);
            if (!s->buf_m3u_x_f16 || s->buf_m3u_x_f16.length < eh_f16_b)
                s->buf_m3u_x_f16 = m4_alloc_metal_buf_no2g(eng->dev, eh_f16_b, MTLResourceStorageModePrivate);
            if (s->buf_m3u_x_f16) {
                id<MTLCommandBuffer> last_cb = nil;
                int off = 0;
                while (off < T) {
                    @autoreleasepool {
                    int sub = std::min(max_sub, T - off);
                    uint32_t uSub = (uint32_t)sub;
                    QsaFullArgsHost qa = { (uint32_t)(pos0 + off), uSub, (uint32_t)s->max_ctx };
                    struct { uint32_t T, saved_off, use_pending_t0, _pad; } ea = {
                        uSub, (uint32_t)off, use_pending_t0 ? 1u : 0u, 0u
                    };
                    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:s->pso_m3u_mtp_eh_f16];
                    [enc setBuffer:s->buf_m3u_mtp_toks  offset:(size_t)off * sizeof(int32_t) atIndex:0];
                    [enc setBuffer:s->buf_tok_embd_bf16 offset:s->tok_embd_buf_off           atIndex:1];
                    [enc setBuffer:saved_h_buf          offset:0                             atIndex:2];
                    [enc setBuffer:s->buf_m3u_mtp_pend  offset:0                             atIndex:3];
                    [enc setBuffer:eng->buf_small       offset:s_enorm.offset                atIndex:4];
                    [enc setBuffer:eng->buf_small       offset:s_hnorm.offset                atIndex:5];
                    [enc setBuffer:s->buf_m3u_x_f16     offset:0                             atIndex:6];
                    [enc setBytes:&ea length:sizeof(ea) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(uSub, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    m4_encode_raw_mm_cb(cb, enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, s_eh.offset,
                                        2 * Q4_D, Q4_D, eng->buf_mtp_eh_in, 0, eng->buf_res_hc, 0, sub * Q4_HC,
                                        1.0f, /*reuse_x_f16=*/true);
                    m4_encode_hc_mix_cb(eng, s, cb, enc, 40, false, sub);
                    m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in, 0, sub, 0, 1.0f, false);
                    m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in, 0, sub, 0, 1.0f, true);
                    m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa);
                    m4_append_draft_index(eng, s, enc, qa, cb, /*reuse_x_f16=*/true);
                    [enc endEncoding];
                    [cb commit];
                    last_cb = cb;
                    off += sub;
                    }
                }
                [last_cb waitUntilCompleted];
                s->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
                return;
            }
        }
    }
#endif

    const float *saved_h_src = (T > M4_MAX_T)
        ? (const float *)(s->pf_saved_h ?: eng->buf_ple_key).contents : eng->saved_trunk_h.data();
    // No GDN convolution or MoE runs during draft KV catch-up. Reuse
    // the idle convolution buffer to prepare the next batch on the CPU
    // while the GPU projects the previous one. Both use the same queue.
    const bool pipeline = T > Q4_MAX_T && !s->wf_active &&
                          s->buf_conv_out.length >= eng->buf_mtp_eh_in.length;
    const bool async_decode_cu = !pipeline && T <= M4_MAX_VERIFY_T && eng->all_experts_resident &&
                                 s->ane_layer_mask == 0 && !s->wf_active &&
                                 s->buf_conv_out.length >= (size_t)T * Q4_HC * 2 * Q4_D * sizeof(float);
    id<MTLCommandBuffer> previous = nil;
    if (async_decode_cu || pipeline) m4_finish_unwaited_cu(s); // protect s->buf_conv_out if another catchup is still in flight
    int off = 0;
    while (off < T) {
        @autoreleasepool {
        int sub = std::min(Q4_MAX_T, T - off);
        id<MTLBuffer> input = async_decode_cu ? s->buf_conv_out
            : (pipeline && ((off / Q4_MAX_T) & 1) ? s->buf_conv_out : eng->buf_mtp_eh_in);
        m4_mtp_fill_eh_in_cpu(eng, toks + off, sub, false, 0, 0, use_pending_t0,
                              off, saved_h_src, (float *)input.contents, pos0 + off);

        uint32_t uSub = (uint32_t)sub;
        QsaFullArgsHost qa = { (uint32_t)(pos0 + off), uSub, (uint32_t)s->max_ctx };

        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = async_decode_cu
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cb computeCommandEncoder];
        m4_encode_raw_mm_cb(cb, enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, s_eh.offset,
                            2 * Q4_D, Q4_D, input, 0, eng->buf_res_hc, 0, sub * Q4_HC);
        m4_conc_barrier(enc);

        m4_encode_hc_mix_cb(eng, s, cb, enc, 40, false, sub);
        m4_conc_barrier(enc);
        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in, 0, sub, 0, 1.0f, false);
        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in, 0, sub, 0, 1.0f, true);
        m4_conc_barrier(enc);
        m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa);
        m4_conc_barrier(enc);
        m4_append_draft_index(eng, s, enc, qa);
        [enc endEncoding];
        if (async_decode_cu) {
            [cb commit];
            s->unwaited_cu_cb = cb;
        } else if (pipeline) {
            [cb commit];
            [previous waitUntilCompleted]; // Release its input for the next iteration.
            previous = cb;
        } else {
            q4h_commit_and_wait_fast(eng, cb);
        }
        off += sub;
        }
    }
    [previous waitUntilCompleted];
    s->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

// Bind the three equal-stride expert arrays as one read-only Metal view.
// The MTP routing result is then a direct array index, so the draft can
// stay in one command buffer. Fall back to ClassLRU on incompatible files.
static bool m4_bind_mmap_direct_experts(q4h_engine_t *eng, q4_m4_state *s) {
    if (!eng->mmap_direct_experts) return true;
    struct WarmSlice {
        int    fd;
        void  *ptr;
        size_t file_off;
        size_t len;
        bool   cold;
    };
    WarmSlice slices[Q4_N_LAYER]{};
    size_t total_view_bytes = 0;
    for (int il = 0; il < Q4_N_LAYER; il++) {
        const auto &L = eng->layers[il];
        const bool is_mtp = (il == 40);
        void *base_ptr = (is_mtp && s->mtp_mmap_ptr) ? s->mtp_mmap_ptr : s->gguf_mmap_ptr;
        const int slice_fd = (is_mtp && s->mtp_mmap_ptr) ? s->mtp_mmap_fd : s->gguf_mmap_fd;
        const size_t file_sz = (is_mtp && s->mtp_mmap_ptr) ? s->mtp_mmap_size : s->gguf_mmap_size;
        if (!base_ptr || !L.gate_exp_bytes || L.gate_exp_bytes != L.up_exp_bytes ||
            L.gate_type != L.up_type || !L.down_exp_bytes) {
            fprintf(stderr, "[q4h_m4] FATAL: mmap direct experts incompatible at layer %d\n", il);
            return false;
        }
        const uint64_t g_end = L.gate_off + (uint64_t)Q4_N_EXP * L.gate_exp_bytes;
        const uint64_t u_end = L.up_off   + (uint64_t)Q4_N_EXP * L.up_exp_bytes;
        const uint64_t d_end = L.down_off + (uint64_t)Q4_N_EXP * L.down_exp_bytes;
        const uint64_t first = std::min({L.gate_off, L.up_off, L.down_off});
        const uint64_t last  = std::max({g_end, u_end, d_end});
        if (last > file_sz) {
            fprintf(stderr, "[q4h_m4] FATAL: mmap direct experts OOB at layer %d\n", il);
            return false;
        }
        const size_t begin = (size_t)(first & ~16383ULL);
        const size_t end   = (size_t)((last + 16383ULL) & ~16383ULL);
        const size_t len   = end - begin;
        if (len > eng->dev.maxBufferLength) {
            fprintf(stderr, "[q4h_m4] FATAL: mmap direct layer %d len=%zu > maxBufferLength=%llu\n",
                    il, len, (unsigned long long)eng->dev.maxBufferLength);
            return false;
        }
        id<MTLBuffer> buf = [eng->dev newBufferWithBytesNoCopy:(uint8_t *)base_ptr + begin
                                                        length:len
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
        if (!buf) {
            fprintf(stderr, "[q4h_m4] FATAL: newBufferWithBytesNoCopy failed for mmap layer %d (%zu B)\n", il, len);
            return false;
        }
        auto &me = s->mmap_experts[il];
        me.buf         = buf;
        me.off_gate    = L.gate_off - begin;
        me.off_up      = L.up_off   - begin;
        me.off_down    = L.down_off - begin;
        me.stride_gu   = L.gate_exp_bytes;
        me.stride_down = L.down_exp_bytes;
        slices[il]     = {slice_fd, (uint8_t *)base_ptr + begin, begin, len, false};
        total_view_bytes += len;
        if (is_mtp && me.stride_gu == me.stride_down) {
            s->mtp_experts = buf;
            s->mtp_args    = {0, me.stride_gu, me.off_gate, me.off_up, me.off_down, 1, 0};
        }
    }
    printf("[q4h_m4] Bound 41/41 zero-copy mmap MoE views (%.1f MiB logical, 0 MB dirty RAM, OS UBC cached!)\n",
           total_view_bytes / (1024.0 * 1024.0));
    fflush(stdout);

#if !TARGET_OS_IPHONE
    // On macOS, a brand-new / freshly copied / newly mounted GGUF starts cold in the OS page cache.
    // Letting Metal synchronously fault ~10 GB of random 940 KiB experts during Cycle 0-2 causes
    // ~4.4s/cycle (0.8 tok/s) stalls. Probe residency via mincore() (<3 ms): if already >=85% warm
    // in macOS UBC, skip immediately (0 ms restart); otherwise stream cold slices sequentially into
    // OS UBC through a single 4 MiB buffer (0 MB dirty RAM, ~2-3s on internal SSD, cancellable).
    const char *warm_env = getenv("Q4H_MAC_WARM_MMAP");
    const bool want_warm = (!warm_env || strcmp(warm_env, "0") != 0);
    if (want_warm && !g_q4h_init_cancel.load(std::memory_order_relaxed)) {
        auto avail_mb_now = []() -> double {
            vm_statistics64_data_t vm{};
            mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) != KERN_SUCCESS) {
                return 0.0;
            }
            const uint64_t avail_pg = (uint64_t)vm.free_count + (uint64_t)vm.inactive_count + (uint64_t)vm.purgeable_count;
            return (double)(avail_pg * (uint64_t)vm_kernel_page_size) / 1e6;
        };
        const size_t pg = (size_t)vm_kernel_page_size;
        uint64_t total_pages = 0;
        uint64_t res_pages = 0;
        uint64_t cold_bytes = 0;
        int cold_layers = 0;
        std::vector<char> mc_vec;
        for (int il = 0; il < Q4_N_LAYER; il++) {
            const size_t npg = (slices[il].len + pg - 1) / pg;
            if (mc_vec.size() < npg) mc_vec.resize(npg);
            uint64_t l_res = 0;
            if (::mincore(slices[il].ptr, slices[il].len, mc_vec.data()) == 0) {
                for (size_t p = 0; p < npg; p++) {
                    if (mc_vec[p] & 1) l_res++;
                }
            }
            total_pages += npg;
            res_pages += l_res;
            if (npg > 0 && (double)l_res / (double)npg < 0.90) {
                slices[il].cold = true;
                cold_bytes += slices[il].len;
                cold_layers++;
            }
        }
        const double res_pct = total_pages > 0 ? (100.0 * (double)res_pages / (double)total_pages) : 100.0;
        const double start_avail_mb = avail_mb_now();
        if (res_pct >= 85.0 || cold_layers == 0) {
            if (res_pct < 99.5 && start_avail_mb >= 6000.0) {
                for (int il = 0; il < Q4_N_LAYER; il++) {
                    ::madvise(slices[il].ptr, slices[il].len, MADV_WILLNEED);
                }
            }
            printf("[q4h_m4] mmap MoE already warm in OS UBC (%.1f%% resident) — instant boot!\n", res_pct);
            fflush(stdout);
        } else if (start_avail_mb >= 5500.0) {
            const double t_w0 = CFAbsoluteTimeGetCurrent();
            g_q4h_preload_done_layers.store(0, std::memory_order_relaxed);
            g_q4h_preload_total_layers.store(cold_layers, std::memory_order_relaxed);
            g_q4h_preload_bytes_loaded.store(0, std::memory_order_relaxed);
            g_q4h_preload_bytes_total.store(cold_bytes, std::memory_order_relaxed);
            constexpr size_t kChunk = 4ULL << 20;
            std::vector<uint8_t> scratch(kChunk);
            uint64_t warmed_bytes = 0;
            int done_layers = 0;
            bool stopped_mem = false;
            bool cancelled = false;
            for (int il = 0; il < Q4_N_LAYER; il++) {
                if (!slices[il].cold) continue;
                if (g_q4h_init_cancel.load(std::memory_order_relaxed)) {
                    cancelled = true;
                    break;
                }
                if ((done_layers & 3) == 3 && avail_mb_now() < 3500.0) {
                    stopped_mem = true;
                    break;
                }
                const auto &sl = slices[il];
                size_t pos = 0;
                while (pos < sl.len) {
                    if (g_q4h_init_cancel.load(std::memory_order_relaxed)) {
                        cancelled = true;
                        break;
                    }
                    const size_t n = std::min(kChunk, sl.len - pos);
                    ssize_t r = ::pread(sl.fd, scratch.data(), n, (off_t)(sl.file_off + pos));
                    if (r <= 0) break;
                    pos += (size_t)r;
                    warmed_bytes += (uint64_t)r;
                    g_q4h_preload_bytes_loaded.store(warmed_bytes, std::memory_order_relaxed);
                }
                if (cancelled) break;
                done_layers++;
                g_q4h_preload_done_layers.store(done_layers, std::memory_order_relaxed);
            }
            const double dt = std::max(1e-3, CFAbsoluteTimeGetCurrent() - t_w0);
            if (cancelled) {
                g_q4h_preload_done_layers.store(0, std::memory_order_relaxed);
                g_q4h_preload_total_layers.store(0, std::memory_order_relaxed);
                g_q4h_preload_bytes_loaded.store(0, std::memory_order_relaxed);
                g_q4h_preload_bytes_total.store(0, std::memory_order_relaxed);
                return false;
            }
            g_q4h_preload_done_layers.store(cold_layers, std::memory_order_relaxed);
            printf("[q4h_m4] Warmed %.1f/%.1f MiB mmap MoE into OS UBC in %.2fs (%.0f MB/s, was %.1f%% resident%s)\n",
                   warmed_bytes / (1024.0 * 1024.0), cold_bytes / (1024.0 * 1024.0),
                   dt, (warmed_bytes / (1024.0 * 1024.0)) / dt, res_pct,
                   stopped_mem ? ", stopped early for RAM headroom" : "");
            fflush(stdout);
        }
    }
#endif
    return true;
}

static void m4_bind_mtp_experts(q4h_engine_t *eng, q4_m4_state *s) {
    const char *mode = getenv("Q4H_MTP_DIRECT");
    if (!mode || eng->all_experts_resident) return;
    if (atoi(mode) == 2) {
        if (eng->layer_lru[40].n_slots == Q4_N_EXP && eng->layer_lru[40].n_filled == 0)
            s->mtp_load = dispatch_group_create();
        return;
    }
    if (atoi(mode) != 1 || !s->mtp_mmap_ptr) return;
    const auto &L = eng->layers[40];
    const uint64_t stride = L.gate_exp_bytes;
    if (!stride || stride != L.up_exp_bytes || stride != L.down_exp_bytes ||
        L.gate_type != L.up_type || stride > s->mtp_mmap_size / Q4_N_EXP) return;
    const uint64_t bytes = stride * Q4_N_EXP;
    const uint64_t first = std::min({L.gate_off, L.up_off, L.down_off});
    const uint64_t last = std::max({L.gate_off, L.up_off, L.down_off});
    if (last > s->mtp_mmap_size - bytes) return;
    const size_t begin = first & ~16383ULL;
    const size_t end = (last + bytes + 16383ULL) & ~16383ULL;
    if (end - begin > std::min<size_t>(eng->dev.maxBufferLength, 512ULL << 20)) return;
    auto *ptr = static_cast<uint8_t *>(s->mtp_mmap_ptr) + begin;
    s->mtp_experts = [eng->dev newBufferWithBytesNoCopy:ptr length:end-begin
                                 options:MTLResourceStorageModeShared deallocator:nil];
    if (!s->mtp_experts) return;
    s->mtp_args = {0, stride, L.gate_off - begin, L.up_off - begin, L.down_off - begin, 1, 0};
    printf("[q4h_m4] MTP direct %.1f MiB GGUF view, %llu bytes/projection/expert\n",
           (end - begin) / 1048576.0, (unsigned long long)stride);
}

// Before prefill allow for its full scratch allocation. After final scratch
// release, budget the actual remaining trunk cache and all draft experts.
// Retain the prefill reserve during catch-up and 768 MiB after both caches fill.
static bool m4_draft_budget(const q4h_engine_t *eng, const q4_m4_state *s, size_t avail,
                            size_t draft = Q4_N_EXP * MTP_SLOT_BYTES) {
    if (!s->duo_long || !s->pf_duo_two_pass || !s->pf_warm_decode || !s->pf_saved_h ||
        s->pf_remaining || s->pf_n_bufs || s->pf_borrowed_slru || s->scratch_cap_T > M4_MAX_T)
        return avail >= (3072ULL << 20);
    constexpr size_t guard = 768ULL << 20;
    if (!s->pf_seeded_bytes || s->pf_seeded_bytes > eng->slru_bytes ||
        avail < draft + guard || avail - draft < s->pf_seed_reserve) return false;
    return eng->slru_bytes - s->pf_seeded_bytes <= avail - draft - guard;
}

// Both the resident loader and the prompt-ranked loader write into an
// empty slab. Callers publish only complete three-projection loads.
static size_t m4_read_mtp_slots(int fd, layer_exp_info L, uint8_t *mem,
                                const int *ids, size_t count) {
    std::atomic<size_t> loaded{0};
    auto *total = &loaded;
    dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t worker) {
        for (size_t i = worker; i < 3 * count; i += 8) {
            const size_t slot = i % count, col = i / count;
            const size_t e = ids ? ids[slot] : slot;
            const uint64_t src = col == 0 ? L.gate_off : col == 1 ? L.up_off : L.down_off;
            const size_t size = L.gate_exp_bytes;
            uint8_t *dst = mem + slot * L.slot_bytes + col * size;
            size_t done = 0;
            while (done < size) {
                ssize_t n = ::pread(fd, dst + done, size - done, (off_t)(src + e * size + done));
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) return;
                done += (size_t)n;
                total->fetch_add((size_t)n, std::memory_order_relaxed);
            }
        }
    });
    return loaded.load();
}

// Optionally fill all 256 draft slots before decoding. The existing cache
// layout stays valid for other consumers. No partial load is published.
static void m4_prime_mtp(q4h_engine_t *eng, q4_m4_state *s) {
    if (!s->mtp_load || s->mtp_experts || eng->layer_lru[40].n_filled) return;
    const auto L = eng->layers[40];
    if (L.gate_exp_bytes != MTP_SLOT_OFF_UP || L.up_exp_bytes != MTP_SLOT_OFF_UP ||
        L.down_exp_bytes != MTP_SLOT_OFF_UP || !eng->mtp_slru_mem ||
        eng->buf_mtp_slru.length < Q4_N_EXP * MTP_SLOT_BYTES ||
        !m4_draft_budget(eng, s, m4_avail_memory_bytes())) return;
    int fd = eng->mtp_fd >= 0 ? eng->mtp_fd : eng->gguf_fd;
    auto *mem = static_cast<uint8_t *>(eng->mtp_slru_mem);
    dispatch_group_async(s->mtp_load, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        s->mtp_loaded = m4_read_mtp_slots(fd, L, mem, nullptr, Q4_N_EXP);
    });
}

static void m4_join_mtp(q4h_engine_t *eng, q4_m4_state *s) {
    if (!s->mtp_load) return;
    dispatch_group_wait(s->mtp_load, DISPATCH_TIME_FOREVER);
    s->mtp_load = nil;
    eng->stats.ssd_bytes_read += s->mtp_loaded;
    auto &lru = eng->layer_lru[40];
    if (s->mtp_loaded != Q4_N_EXP * MTP_SLOT_BYTES || lru.n_filled) return;
    for (int e = 0; e < Q4_N_EXP; ++e) {
        bool hit = false;
        lru.acquire(e, 1.0f, hit);
    }
    s->mtp_experts = eng->buf_mtp_slru;
    s->mtp_args = {0, MTP_SLOT_BYTES, MTP_SLOT_OFF_GATE, MTP_SLOT_OFF_UP, MTP_SLOT_OFF_DOWN, 1, 0};
    printf("[q4h_m4] MTP resident %zu MiB, 256 experts ready\n", s->mtp_loaded >> 20);
}

// Seed the ordinary draft cache only when it is cold. Budget the entire
// eventual cache, including slots that will be filled later during decode.
static bool m4_can_seed_mtp(const q4h_engine_t *eng, const q4_m4_state *s,
                            int limit, size_t available) {
    const auto &lru = eng->layer_lru[40];
    const auto &L = eng->layers[40];
    if (limit < 1 || limit > 128 || limit > lru.n_slots || lru.n_slots > Q4_N_EXP ||
        lru.n_filled || lru.clock || eng->all_experts_resident || s->mtp_seed_slots ||
        s->mtp_experts || s->mtp_load || !s->duo_long || !s->pf_duo_two_pass ||
        !s->pf_warm_decode || !s->pf_saved_h || s->wf_active || s->pf_borrowed_slru ||
        s->pf_n_bufs || s->pf_remaining || s->scratch_cap_T > M4_MAX_T ||
        !eng->mtp_slru_mem || eng->buf_mtp_slru.contents != eng->mtp_slru_mem ||
        L.slab_byte_off || L.slot_bytes != MTP_SLOT_BYTES || L.slot_off_gate != MTP_SLOT_OFF_GATE ||
        L.slot_off_up != MTP_SLOT_OFF_UP || L.slot_off_down != MTP_SLOT_OFF_DOWN ||
        L.gate_exp_bytes != MTP_SLOT_OFF_UP || L.up_exp_bytes != MTP_SLOT_OFF_UP ||
        L.down_exp_bytes != MTP_SLOT_OFF_UP) return false;
    const size_t bytes = lru.n_slots * MTP_SLOT_BYTES;
    return eng->buf_mtp_slru.length >= bytes && m4_draft_budget(eng, s, available, bytes);
}

static int m4_seed_mtp_routes(q4h_engine_t *eng, q4_m4_state *s, int limit,
                              const int32_t *routes, int rows, size_t available) {
    if (!routes || rows < 1 || rows > Q4_MAX_T || !m4_can_seed_mtp(eng, s, limit, available)) return 0;
    int count[Q4_N_EXP] = {}, ids[Q4_N_EXP], n = 0;
    for (int i = 0; i < rows * Q4_TOP_K; ++i) {
        int e = routes[i];
        if (unsigned(e) >= Q4_N_EXP) return 0;
        if (!count[e]++) ids[n++] = e;
    }
    const int slots = std::min(n, limit);
    std::partial_sort(ids, ids + slots, ids + n, [&](int a, int b) {
        return count[a] != count[b] ? count[a] > count[b] : a < b;
    });
    // First in a frequency class is evicted first. Put the hottest last.
    std::reverse(ids, ids + slots);
    const int fd = eng->mtp_fd >= 0 ? eng->mtp_fd : eng->gguf_fd;
    const size_t bytes = m4_read_mtp_slots(fd, eng->layers[40],
        static_cast<uint8_t *>(eng->mtp_slru_mem), ids, slots);
    eng->stats.ssd_bytes_read += bytes;
    if (bytes != slots * MTP_SLOT_BYTES) return 0;
    auto &lru = eng->layer_lru[40];
    for (int j = 0; j < slots; ++j) {
        bool hit = false;
        lru.acquire(ids[j], 1.0f, hit);
        s->mtp_seed_unused[ids[j]] = true;
    }
    lru.end_batch(rows);
    s->mtp_seed_slots = slots;
    return slots;
}

// After catch-up the final batch's pre-attention residual and normalized
// activations are still in scratch. Project queries against the existing
// causal K/V, stopping at the router. No draft or verifier state advances.
static void m4_seed_mtp_tail(q4h_engine_t *eng, q4_m4_state *s, int T, int pos0) {
    const int limit = M4RouterSeed::parse_limit(getenv("Q4H_MTP_SEED"), 128);
    if (!limit || T <= Q4_MAX_T || pos0 < 0 || T > s->max_ctx - pos0) return;
    const int rows = (T - 1) % Q4_MAX_T + 1;
    if (rows < 16 || !s->has_nax || !s->pso_qsa_attend_pre ||
        !m4_can_seed_mtp(eng, s, limit, m4_avail_memory_bytes())) return;
    const double start = CFAbsoluteTimeGetCurrent();
    const auto &L = s->layers[40];
    const QsaFullArgsHost qa = {uint32_t(pos0 + T - rows), uint32_t(rows), uint32_t(s->max_ctx)};
    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return;
    m4_encode_dense_mm(enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, rows);
    m4_prepare_qsa_query(eng, s, enc, 40, qa);
    m4_attend_qsa(eng, s, enc, L.qsa_idx, qa);
    m4_encode_dense_mm(enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, rows);
    [enc setComputePipelineState:s->pso_comb_single];
    [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
    [enc setBuffer:s->buf_attn_out offset:0 atIndex:1];
    [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
    [enc setBytes:&qa.T length:sizeof(qa.T) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(Q4_D, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    m4_encode_hc_mix(eng, s, enc, 40, true, rows);
    m4_encode_router(eng, enc, 40, rows);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return;
    const double routed = CFAbsoluteTimeGetCurrent();
    const int slots = m4_seed_mtp_routes(eng, s, limit, (const int32_t *)eng->buf_r_ids.contents,
                                         rows, m4_avail_memory_bytes());
    printf("[q4h_hybrid_pf] MTP seed limit=%d rows=%d slots=%d bytes=%zu route_ms=%.3f load_ms=%.3f\n",
           limit, rows, slots, slots * MTP_SLOT_BYTES, (routed - start) * 1000,
           (CFAbsoluteTimeGetCurrent() - routed) * 1000);
}

static int32_t m4_mtp_draft_t1(q4h_engine_t *eng, q4_m4_state *s, int32_t tok, int pos, int h_src, int trunk_idx, float *out_margin = nullptr) {
    if (s->profile_vm && s->draft_steps++ == 0) m4_log_mem("draft_begin");
    auto draft_wait = [&](id<MTLCommandBuffer> cb, bool tail) {
        if (!s->profile_vm) { q4h_commit_and_wait_fast(eng, cb, tail ? 500 : 250); return; }
        const double start = CFAbsoluteTimeGetCurrent();
        q4h_commit_and_wait_fast(eng, cb, tail ? 500 : 250);
        ++s->draft_waits;
        (tail ? s->draft_output_wait_ms : s->draft_router_wait_ms) += (CFAbsoluteTimeGetCurrent() - start) * 1000;
    };
    double t0 = CFAbsoluteTimeGetCurrent();
    m4_join_mtp(eng, s);
    m4_amx_shexp_wait(s);
    if (s->amx_shexp_calls || s->amx_qsa_kv_calls) {
        printf("[q4h_a18_amx] prefill AMX offload: ShExp=%d calls (%.1f ms) | QSA_KV=%d calls (%.1f ms)\n",
               s->amx_shexp_calls, s->amx_shexp_ms, s->amx_qsa_kv_calls, s->amx_qsa_kv_ms);
        s->amx_shexp_calls = 0; s->amx_shexp_ms = 0.0;
        s->amx_qsa_kv_calls = 0; s->amx_qsa_kv_ms = 0.0;
    }
    if (!eng->all_experts_resident) {
        s->buf_m3u_x_f16  = nil;
        s->buf_m3u_w_f16  = nil;
        s->buf_m3u_xh     = nil;
        s->buf_m3u_gu_tmp = nil;
        s->buf_i8_x       = nil;
        s->buf_i8_w       = nil;
        s->buf_i8_moe     = nil;
        s->buf_i8_hc      = nil;
        std::vector<float>().swap(s->amx_w_f32);
        std::vector<float>().swap(s->amx_sh_g);
        std::vector<float>().swap(s->amx_sh_u);
    }
    m4_mtp_fill_eh_in_cpu(eng, &tok, 1, true, h_src, trunk_idx, false);

    const auto &L = s->layers[40];
    const auto &ep = g_extra_psos.at(eng);
    const auto &s_eh = eng->small_map.at("blk.40.nextn.eh_proj.weight");
    int q = L.qsa_idx;
    uint32_t uT = 1;
    auto encode_tail = [&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:s->pso_comb_moe_sh];
        [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
        [enc setBuffer:s->buf_sh_out    offset:0 atIndex:2];
        [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        m4_encode_head_and_argmax(eng, s, enc, 1, true, true, s->draft_vocab.prefix);
    };
    QsaFullArgsHost qa = { (uint32_t)pos, 1u, (uint32_t)s->max_ctx };

    {
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, s_eh.offset,
                         2 * Q4_D, Q4_D, eng->buf_mtp_eh_in, 0, eng->buf_res_hc, 0, Q4_HC);

        m4_encode_hc_mix(eng, s, enc, 40, false, 1);
        m4_encode_dense_mm(enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, 1);
        m4_encode_dense_mm(enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, 1);
        m4_encode_dense_mm(enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, 1);

        q4h_update_mrope_range(eng, pos, 1);
        [enc setComputePipelineState:s->pso_qsa_prep_q];
        [enc setBuffer:s->buf_q_full                        offset:0 atIndex:0];
        [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx] offset:L.attn_q_norm.off atIndex:1];
        [enc setBuffer:s->buf_q_fp16                        offset:0 atIndex:2];
        [enc setBuffer:s->buf_q_gate                        offset:0 atIndex:3];
        [enc setBytes:&qa length:sizeof(qa) atIndex:4];
        [enc setBuffer:eng->buf_mrope_pos                   offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa);

        m4_draft_attention(eng, s, enc, q, qa);

        m4_encode_dense_mm(enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, 1);

        [enc setComputePipelineState:s->pso_comb_single];
        [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
        [enc setBuffer:s->buf_attn_out offset:0 atIndex:1];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        m4_encode_hc_mix(eng, s, enc, 40, true, 1);
        m4_encode_router(eng, enc, 40, 1);
        if (s->mtp_experts) {
            m4_encode_shexp(eng, s, enc, 40, 1);
            m4_encode_moe(eng, enc, 40, 1, s->mtp_experts, eng->buf_r_ids, s->mtp_args, false, false);
            encode_tail(enc);
            ++s->mtp_direct_calls;
        }

        [enc endEncoding];
        draft_wait(cb, false);
    }

    if (!s->mtp_experts) {
        const auto &LM = eng->layers[40];
        uint8_t *slab_mem = (uint8_t *)eng->mtp_slru_mem + LM.slab_byte_off;
        id<MTLBuffer> slab_buf = eng->buf_mtp_slru;
        layer_class_lru &lru = eng->layer_lru[40];
        auto *r_ids = static_cast<int32_t *>(eng->buf_r_ids.contents);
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
            if (s->draft_router.enabled())
                s->draft_router.select(lru, static_cast<const float *>(eng->buf_router_logits.contents),
                                       r_ids, static_cast<float *>(eng->buf_r_wts.contents));
            lru.begin_batch(1, r_ids);
            int m_exps[Q4_TOP_K], n_me = 0;
            for (int r = 0; r < Q4_TOP_K; r++) {
                int e = r_ids[r];
                if (s->mtp_seed_slots && s->mtp_seed_unused[e]) {
                    s->mtp_seed_unused[e] = false;
                    if (lru.slot_of[e] >= 0) ++s->mtp_seed_used;
                }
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

        MoeArgsHost margs = {
            (uint64_t)LM.slab_byte_off, (uint64_t)LM.slot_bytes,
            (uint64_t)LM.slot_off_gate, (uint64_t)LM.slot_off_up, (uint64_t)LM.slot_off_down,
            1u, 0u
        };

        if (n_misses > 0) {
            // Overlap ShExp + ALL HIT blk.40 Q4_K experts on GPU concurrently with NVMe pread of missing experts!
            const int n_hit = Q4_TOP_K - n_misses;
            const bool split_hit_miss = (n_hit > 0 && eng->pso_moe_gu_grp[LM.gate_type] && eng->pso_moe_down_grp[LM.down_type]);
            if (split_hit_miss) {
                int32_t  *g_slots = (int32_t  *)eng->buf_moe_grp_slots.contents;
                uint32_t *g_offs  = (uint32_t *)eng->buf_moe_grp_offs.contents;
                uint32_t *g_tk    = (uint32_t *)eng->buf_moe_grp_tk.contents;
                const int32_t *slot_ids = (const int32_t *)eng->buf_moe_slot_ids.contents;
                bool is_miss_r[Q4_TOP_K] = {};
                for (int i = 0; i < n_misses; i++) {
                    for (int r = 0; r < Q4_TOP_K; r++) {
                        if (!is_miss_r[r] && r_ids[r] == misses[i].exp_id) { is_miss_r[r] = true; break; }
                    }
                }
                int idx = 0;
                for (int r = 0; r < Q4_TOP_K; r++) {
                    if (!is_miss_r[r]) { g_slots[idx] = slot_ids[r]; g_offs[idx] = (uint32_t)idx; g_tk[idx] = (uint32_t)r; idx++; }
                }
                for (int r = 0; r < Q4_TOP_K; r++) {
                    if (is_miss_r[r])  { g_slots[idx] = slot_ids[r]; g_offs[idx] = (uint32_t)idx; g_tk[idx] = (uint32_t)r; idx++; }
                }
                g_offs[idx] = (uint32_t)idx;
            }
            id<MTLCommandBuffer> sh_cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> sh_enc = [sh_cb computeCommandEncoder];
            m4_encode_shexp(eng, s, sh_enc, 40, 1);
            if (split_hit_miss) {
                m4_encode_moe_grouped_slice(eng, sh_enc, 40, 1, slab_buf, margs, 0, (uint32_t)n_hit, false, false);
            }
            [sh_enc endEncoding];
            [sh_cb commit];

            int fetch_fd = (eng->mtp_fd >= 0) ? eng->mtp_fd : eng->gguf_fd;
            const layer_exp_info Li = LM;
            const mtp_miss *mp = misses;
            const double read_start = CFAbsoluteTimeGetCurrent();
            dispatch_apply((size_t)n_misses * 3, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
                size_t m = j / 3, p = j % 3;
                int e = mp[m].exp_id;
                uint8_t *base = slab_mem + (size_t)mp[m].slot * Li.slot_bytes;
                if (p == 0)      ::pread(fetch_fd, base + Li.slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
                else if (p == 1) ::pread(fetch_fd, base + Li.slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
                else             ::pread(fetch_fd, base + Li.slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
            });
            // Include the same reads in both sides of the reported bandwidth.
            const double read_ms = (CFAbsoluteTimeGetCurrent() - read_start) * 1000.0;
            const uint64_t read_bytes = uint64_t(n_misses) * (LM.gate_exp_bytes + LM.up_exp_bytes + LM.down_exp_bytes);
            eng->stats.ssd_bytes_read += read_bytes;
            eng->stats.ms_ssd_io += read_ms;
            s->stats.mtp_read_bytes += read_bytes;
            s->stats.ms_mtp_io += read_ms;

            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (split_hit_miss) {
                m4_encode_moe_grouped_slice(eng, enc, 40, 1, slab_buf, margs, (uint32_t)n_hit, (uint32_t)n_misses, false, true);
            } else {
                m4_encode_moe(eng, enc, 40, 1, slab_buf, ids_buf, margs, false, false);
            }
            encode_tail(enc);
            [enc endEncoding];
            draft_wait(cb, true);
        } else {
            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            m4_encode_shexp(eng, s, enc, 40, 1);
            m4_encode_moe(eng, enc, 40, 1, slab_buf, ids_buf, margs, false, false);
            encode_tail(enc);
            [enc endEncoding];
            draft_wait(cb, true);
        }
    }

    m4_dump_head_input(s, 1, "draft");
    q4h_mtp_save_h(eng);
    uint32_t row = ((const uint32_t *)s->buf_am_out.contents)[0];
    auto &v = s->draft_vocab;
    if (row >= v.rows()) {
        // End the proposal batch. Only the verifier may emit a terminator.
        if (out_margin) *out_margin = 0;
        return eng->tok.eos_id;
    }
    if (out_margin) *out_margin = v.margin(row, (const float *)s->buf_logits.contents,
                                         (const float *)s->buf_am_val.contents);
    if (v.prompt_rows) {
        if (!v.cycle_calls) v.refresh_formatting(eng->tok, eng->token_history);
        const auto *scores = (const float *)s->buf_logits.contents;
        const auto hint = v.propose_recent(eng->tok, row, scores, out_margin);
        row = hint != row || !v.verb_hint ? hint :
            v.propose_verb(eng->tok, eng->token_history, row, scores, out_margin);
    }
    s->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    return v.resolve(row);
}

static void m4_rollback_gdn_gpu(q4h_engine_t *eng, q4_m4_state *s, int n_keep) {
    double t0 = CFAbsoluteTimeGetCurrent();
    int rd_ping = s->gdn_ping;
    int wr_ping = 1 - rd_ping;
    const bool async_rb = eng->all_experts_resident && s->ane_layer_mask == 0;
    id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> enc = async_rb
        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
        : [cb computeCommandEncoder];
    for (int g = 0; g < M4_N_GDN; g++) {
        if (!s->gdn_rec_state[0][g]) continue;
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
    if (async_rb) {
        [cb commit];
        s->unwaited_rb_cb = cb;
    } else {
        q4h_commit_and_wait_fast(eng, cb);
    }
    s->gdn_ping = wr_ping;
    s->stats.ms_gdn_rb += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
}

extern "C" {

bool q4h_m4_init(q4h_engine_t *eng, int max_ctx) {
    return q4h_m4_init_hybrid(eng, max_ctx, 0ULL);
}

bool q4h_m4_init_hybrid(q4h_engine_t *eng, int max_ctx, uint64_t ane_layer_mask) {
    return q4h_m4_init_hybrid_configured(eng, max_ctx, ane_layer_mask, false, Q4H_LONG_AUTO);
}

bool q4h_m4_duo_long_active(const q4h_engine_t *eng) {
    const auto *s = eng ? (const q4_m4_state *)eng->m4_state : nullptr;
    return s && s->duo_long && s->has_nax;
}

// Keep the partial tile in the default path. For the long-prompt experiment
// only, let Accelerate take a bounded number of full tiles just before it.
static void m4_size_kv_tail(id<MTLDevice> dev, q4_m4_state *s, int extra_tiles) {
    const size_t rows = 128 * (1 + std::clamp(extra_tiles, 0, 16));
    const size_t bytes = rows * 1024 * sizeof(float);
    if (s->kv_tail.length == bytes) return;
    auto output = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!output) return; // Preserve the smaller working set on allocation failure.
    s->kv_tail = output;
    std::vector<float>(rows * Q4_D).swap(s->kv_tail_input);
    s->kv_tail_weights.resize(512 * Q4_D);
}

#ifdef Q4H_TEST_VERIFY_TILES
#include "test_verify_device.inc.mm"
#endif

void q4h_m4_set_kv_fmt(q4h_engine_t *eng, q4h_kv_fmt_t fmt) {
    if (!eng) return;
    int v = (int)fmt;
    if (v < Q4H_KV_FP16 || v > Q4H_KV_KV8) v = Q4H_KV_FP16;
    eng->kv_fmt = v;
}

q4h_kv_fmt_t q4h_m4_get_kv_fmt(const q4h_engine_t *eng) {
    if (!eng) return Q4H_KV_FP16;
    if (eng->m4_state) return ((const q4_m4_state *)eng->m4_state)->kv_fmt;
    return (q4h_kv_fmt_t)eng->kv_fmt;
}

bool q4h_m4_init_hybrid_configured(q4h_engine_t *eng, int max_ctx, uint64_t ane_layer_mask, bool duo,
                                      q4h_long_profile_t profile) {
    if (!eng) return false;
    if (eng->m4_state) q4h_m4_free(eng);
    double t0 = CFAbsoluteTimeGetCurrent();

    auto *s = new q4_m4_state();
    s->kv_fmt = (q4h_kv_fmt_t)eng->kv_fmt;
    if (const char *kv_env = getenv("Q4H_KV_FMT")) {
        if (!strcasecmp(kv_env, "k8")) s->kv_fmt = Q4H_KV_K8;
        else if (!strcasecmp(kv_env, "kv8")) s->kv_fmt = Q4H_KV_KV8;
        else s->kv_fmt = Q4H_KV_FP16;
        eng->kv_fmt = (int)s->kv_fmt;
    }
    s->duo_defaults = duo && eng->has_nax;
    const char *vm = getenv("Q4H_DUO_VM");
    const char *profile_cycles = getenv("Q4H_PROFILE_CYCLES");
    s->profile_vm = vm && !strcmp(vm, "1") && profile_cycles && !strcmp(profile_cycles, "1");
    // Opt in per session. A context change can recreate the engine in the
    // same app process, so never expand this preset into global setenv calls.
    const char *preset = getenv("Q4H_DUO_LONG");
    const bool compact = profile == Q4H_LONG_DUO_COMPACT || profile == Q4H_LONG_DUO_RETRIEVAL;
    const bool accelerate_tail = profile == Q4H_LONG_DUO_TAIL || compact;
    const bool long_preset = accelerate_tail || profile == Q4H_LONG_DUO;
    s->duo_long = s->duo_defaults && max_ctx > 16384 && (preset ? !strcmp(preset, "1") : long_preset);
    auto option = [s](const char *name, int long_default) {
        const char *value = getenv(name);
        return value ? atoi(value) : (s->duo_long ? long_default : 0);
    };
    s->decode_layer_views = s->duo_defaults || !eng->all_experts_resident;
    if (const char *views = getenv("Q4H_DECODE_LAYER_VIEWS")) s->decode_layer_views = atoi(views) > 0;
    if (s->decode_layer_views && eng->has_nax && eng->dev.argumentBuffersSupport == MTLArgumentBuffersTier2) {
        const int slots = option("Q4H_DECODE_WINDOW_SLOTS", 1);
        if (slots == 1 || slots == 2 || slots == 4 || slots == 8) s->decode_window_slots = slots;
    }
    if (const char *prepare = getenv("Q4H_DECODE_WINDOW_PREPARE"))
        s->prepare_decode_windows = atoi(prepare) == 1;
    s->rank_seed_evictions = option("Q4H_PREFILL_SEED_RANKED", 1) == 1;
    s->evicted.enabled = s->duo_long && option("Q4H_DROP_EVICTED", 0) == 1;
    s->lock_slab = option("Q4H_LOCK_SLAB", 0);
    if (const char *cap = getenv("Q4H_LOCK_CAP_MIB")) s->lock_cap = size_t(std::max(0, atoi(cap))) << 20;
    if (const char *ma = getenv("Q4H_LOCK_MIN_AVAIL_MIB")) s->lock_min_avail = size_t(std::max(256, atoi(ma))) << 20;
    if (const char *overlap = getenv("Q4H_OVERLAP_DECODE_READS"); overlap && atoi(overlap) == 1)
        s->decode_reads = dispatch_group_create();
    if (const char *align = getenv("Q4H_DECODE_ALIGNED_READS"); align && atoi(align) == 1)
        s->staging.allocate();
    s->max_ctx = std::max(512, max_ctx);
    s->ane_layer_mask = ane_layer_mask;
    eng->m4_state = s;

    if (eng->has_nax && option("Q4H_ACCELERATE_KV_TAIL", accelerate_tail ? 1 : 0) == 1)
        m4_size_kv_tail(eng->dev, s, 0);
    // Scope the tuned ordering and larger cold cache fill to the selected
    // tail profile. Keep ordinary sessions and short contexts unchanged.
    s->duo_tail = s->duo_long && accelerate_tail && s->kv_tail;
    s->is_wide_a9_resident = !eng->has_nax && eng->mmap_direct_experts;
    s->is_resident_mac     = eng->mmap_direct_experts;
    {
        NSString *gname = eng->dev.name ?: @"";
        s->is_ultra = [gname containsString:@"Ultra"];
        s->is_wide_gpu = !eng->has_nax || [gname containsString:@"Max"] || s->is_ultra;
        s->nax_resident_opt = eng->has_nax && eng->all_experts_resident &&
                              (s->is_wide_gpu || [gname containsString:@"M6"] || [gname containsString:@"M5"]);
        s->is_nax_max = eng->has_nax && eng->all_experts_resident &&
                        ([gname containsString:@"Max"] || s->is_ultra);
        s->is_nax_m6  = eng->has_nax && eng->all_experts_resident &&
                        [gname containsString:@"M6"] && !s->is_wide_gpu;
        s->is_a18_mac  = !eng->has_nax && ([gname containsString:@"A18"] || [gname containsString:@"A17"]);
        s->is_m1_mac   = !eng->has_nax && ([gname containsString:@"M1"] || [gname containsString:@"M2"]);
        s->is_m3_ultra = !eng->has_nax && ([gname containsString:@"M3"] || [gname containsString:@"M4"] || s->is_m1_mac || s->is_a18_mac);
        s->resident_decode_opt = s->nax_resident_opt || (!eng->has_nax && eng->all_experts_resident && !s->is_a18_mac);
#if TARGET_OS_IPHONE
        const bool ios_nax_12g_init = eng->has_nax && [NSProcessInfo processInfo].physicalMemory >= (10ULL << 30);
        s->ios_decode_opt = s->is_a18_mac || ios_nax_12g_init;
        s->ios_a19_nax_opt = ios_nax_12g_init && [gname containsString:@"A19"];
#endif
        // Enable GPU-chained decode by default on tested resident Mac families (M1/M3/M4/M5/M6);
        // keep untested M2 off by default until validated (opt-in via Q4H_GPU_CHAIN=1).
        const bool chain_tested_mac = [gname containsString:@"M1"] || [gname containsString:@"M3"] ||
                                      [gname containsString:@"M4"] || [gname containsString:@"M5"] ||
                                      [gname containsString:@"M6"];
        s->gpu_chain_default = s->resident_decode_opt && chain_tested_mac;
        { const char *sc = getenv("Q4H_SPLIT_COMMIT"); s->split_commit = sc ? atoi(sc) != 0 : s->resident_decode_opt;
          if (s->split_commit) s->buf_ple_async = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * Q4_D * sizeof(float) options:MTLResourceStorageModeShared];
          if (s->split_commit && !s->ple_group) s->ple_group = dispatch_group_create(); }
        const char *layout = getenv("Q4H_M6_LAYOUT");
        s->m6_dense_layout = layout ? atoi(layout) != 0 : (s->ios_a19_nax_opt || (s->nax_resident_opt && ([gname containsString:@"M6"] || (s->is_wide_gpu && !s->is_ultra))));
        const char *i8 = getenv("Q4H_I8_PREFILL");
        // Default 7 = MoE (1) + dense (2) + mHC mix (4) at T >= 2048 (T >= 512 on A19 Pro iOS NAX; pure FP16/FP32 for short turns;
        // FP32 MoE router stays exact at all T; bit 8 FP16 router remains opt-in via Q4H_I8_PREFILL=15)
        s->i8_prefill = eng->has_nax ? (i8 ? atoi(i8) : ((s->nax_resident_opt || s->ios_a19_nax_opt) ? 7 : 0)) : 0;
        {
            const char *esg = getenv("Q4H_PF_SHEXP_GATE_FAST");
            const char *emh = getenv("Q4H_PF_MHC_FAST");
            const char *emm = getenv("Q4H_MHC1_MASK");
            s->pf_shexp_gate_fast = esg ? atoi(esg) : (s->is_nax_m6 ? 2 : 0);
            const int mhc_req = emh ? atoi(emh) : (s->is_nax_m6 ? 1 : 0);
            if (mhc_req > 1)
                fprintf(stderr, "[q4h_m4] Q4H_PF_MHC_FAST=%d is not in this build (only bit-exact 1): clamping to 1\n", mhc_req);
            s->pf_mhc_fast  = (mhc_req >= 1) ? 1 : 0;
            s->pf_mhc1_mask = emm ? atoi(emm) : 6;
        }
        if (s->i8_prefill) m4_build_i8_prefill(eng, s);
        // M3/M4 family (Apple9), M1/M2 family (Apple7/Apple8: Mac, iPad, Vision Pro M2), and Apple A17 Pro / A18 (non-NAX)
        const char *amx_env = getenv("Q4H_A18_AMX");
        s->a18_amx = amx_env ? (atoi(amx_env) != 0) : s->is_a18_mac;
        if (s->a18_amx) {
            s->amx_q   = dispatch_queue_create("com.anemll.qwen4.a18_amx", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
            s->amx_grp = dispatch_group_create();
            printf("[q4h_m4] Apple A17/A18 heterogeneous CPU AMX (Accelerate) offload ON (Q4H_A18_AMX=1)\n");
        }
    }
    s->compact_drafts = s->duo_tail && compact;
    s->retrieval_drafts = s->duo_tail && profile == Q4H_LONG_DUO_RETRIEVAL;
    if (s->duo_tail) printf("[q4h_m4] Duo Accelerate tail profile active\n");
    const char *blas = getenv("Q4H_ACCELERATE_PLE");
    int ple_mode = blas ? atoi(blas) : (s->duo_defaults ? 2 : 0);
    if (ple_mode && (ane_layer_mask & 1)) {
        const auto &value = eng->small_map.at("blk.1.ple_value.weight");
        if (value.nbytes == (size_t)Q4_D * Q4_D * sizeof(uint16_t)) {
            const auto *src = (const uint16_t *)((const uint8_t *)eng->small_mmap + value.offset);
            s->ple_group = dispatch_group_create();
            s->ple_prefill = ple_mode >= 2;
            s->ple_value_f32.resize(Q4_D * Q4_D);
            for (size_t i = 0; i < s->ple_value_f32.size(); ++i)
                s->ple_value_f32[i] = fp16_to_f32(src[i]);
            printf("[q4h_m4] Accelerate PLE value projection enabled (16 MiB)\n");
        }
    }

    // 1. Compile kQ4DenseMetalSource pipelines (Metal 4.0 Hardware NAX on Apple10+/M5+/A19+/A20 Pro!)
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:kQ4DenseMetalSource];
    bool want_nax = eng->has_nax;
    id<MTLLibrary> lib = nil;
    if (want_nax) {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = (MTLLanguageVersion)(4 << 16);
        const char *keys = getenv("Q4H_QSA_KEYS");
        // Compile one attention layout per session. Wider QK products
        // are opt-in until whole-prompt timings improve consistently.
        const int depth = option("Q4H_QSA_DEPTH", 256);
        const int width = keys ? atoi(keys) : 64;
        if (width == 128 && eng->dev.maxThreadgroupMemoryLength >= 12544) {
            opts.preprocessorMacros = @{ @"Q4_HAS_TENSOR": @1, @"Q4_QSA_128": @1 };
            s->qsa_prefill_keys = 128;
        } else if (width != 32 && eng->dev.maxThreadgroupMemoryLength >= 25088) {
            if (depth == 256) {
                if (option("Q4H_QSA_HEAD_ORDER", s->duo_tail ? 1 : 0) == 1) {
                    opts.preprocessorMacros = @{ @"Q4_HAS_TENSOR": @1, @"Q4_QSA_DEEP": @1, @"Q4_QSA_HEAD_ORDER": @1 };
                    printf("[q4h_m4] NAX prefill order=head_longest_first\n");
                } else {
                    opts.preprocessorMacros = @{ @"Q4_HAS_TENSOR": @1, @"Q4_QSA_DEEP": @1 };
                }
                printf("[q4h_m4] NAX QK depth=256\n");
            } else {
                opts.preprocessorMacros = @{ @"Q4_HAS_TENSOR": @1, @"Q4_QSA_WIDE": @1 };
            }
            s->qsa_prefill_keys = 64;
        } else {
            opts.preprocessorMacros = @{ @"Q4_HAS_TENSOR": @1 };
        }
        const char *norm = getenv("Q4H_QSA_NORM64");
        if (norm && norm[0] >= '1' && norm[0] <= '3' && !norm[1] && s->qsa_prefill_keys == 64) {
            NSMutableDictionary *macros = [opts.preprocessorMacros mutableCopy];
            s->qsa_norm64 = unsigned(norm[0] - '0');
            macros[@"Q4_QSA_NORM64"] = @(s->qsa_norm64);
            opts.preprocessorMacros = macros;
        }
        const char *hb_env = getenv("Q4H_MMA_HALF_B");
        if (hb_env && atoi(hb_env) != 0) {
            NSMutableDictionary *macros = [opts.preprocessorMacros mutableCopy];
            macros[@"Q4_MMA_HALF_B"] = @1;
            opts.preprocessorMacros = macros;
        }
        lib = [eng->dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            s->qsa_norm64 = 0;
            fprintf(stderr, "[q4h_m4] WARN: Metal 4 NAX dense compile failed (%s), falling back to Metal 3\n",
                    err ? err.localizedDescription.UTF8String : "");
            want_nax = false;
        }
    }
    if (!lib) {
        const char *hb_env = getenv("Q4H_MMA_HALF_B");
        const bool use_hb = hb_env ? (atoi(hb_env) != 0) : s->is_a18_mac;
        if (use_hb) {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.preprocessorMacros = @{ @"Q4_MMA_HALF_B": @1 };
            lib = [eng->dev newLibraryWithSource:src options:opts error:&err];
        }
        if (!lib) lib = [eng->dev newLibraryWithSource:src options:nil error:&err];
    }
    if (!lib) {
        fprintf(stderr, "[q4h_m4] FATAL: Metal dense shader compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        q4h_m4_free(eng);
        return false;
    }
    s->has_nax = want_nax;
    if (s->duo_long && want_nax) printf("[q4h_m4] Duo long context preset active\n");
    if (want_nax) printf("[q4h_m4] NAX prefill attention keys=%zu duo=%d layer_views=%d\n",
                         size_t(s->qsa_prefill_keys), s->duo_defaults, s->decode_layer_views);
    s->mma_lib = lib;
        if (const char *eq = getenv("Q4H_EH_Q8"); (eq ? atoi(eq) != 0 : s->resident_decode_opt) && eng->small_map.count("blk.40.nextn.eh_proj.weight")) {
            const __fp16 *w = (const __fp16 *)((const uint8_t *)eng->buf_small.contents + eng->small_map.at("blk.40.nextn.eh_proj.weight").offset);
            const int K = 2 * Q4_D, nb = K / 32; const size_t rb = q4_row_size(Q4_TYPE_Q8_0, K); s->buf_eh_q8 = [eng->dev newBufferWithLength:rb * Q4_D options:MTLResourceStorageModeShared];
            uint8_t *out = (uint8_t *)s->buf_eh_q8.contents;
            dispatch_apply(Q4_D, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                for (int b = 0; b < nb; ++b) {
                    const __fp16 *x = w + r * K + b * 32; float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, fabsf((float)x[i]));
                    const __fp16 d = (__fp16)(m / 127.0f); const float inv = d > 0 ? 1.0f / (float)d : 0.0f; uint8_t *o = out + r * rb + b * 34; memcpy(o, &d, 2);
                    for (int i = 0; i < 32; ++i) ((int8_t *)o)[2 + i] = (int8_t)std::clamp((int)lrintf((float)x[i] * inv), -127, 127);
                } });
        }
        if (const char *mg = getenv("Q4H_MTP_GATE"); (mg ? atoi(mg) != 0 : (s->resident_decode_opt || s->ios_decode_opt))) if (auto f = [lib newFunctionWithName:@"q4_mtp_gate"]) {
            s->pso_mtp_gate = [eng->dev newComputePipelineStateWithFunction:f error:nil]; const size_t n = (size_t)M4_MAX_VERIFY_T * Q4_GATE_SLOTS * 12;
            s->buf_gate_full = [eng->dev newBufferWithLength:n options:MTLResourceStorageModeShared]; s->buf_gate_cond = [eng->dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        }
        if (const char *gc = getenv("Q4H_GPU_CHAIN"); (gc ? atoi(gc) != 0 : s->gpu_chain_default) && s->pso_mtp_gate) {
            auto fa = [lib newFunctionWithName:@"q4_verify_accept_chain_kernel"];
            auto fc = [lib newFunctionWithName:@"q4_mtp_catchup_eh_kernel"];
            if (fa && fc) {
                s->pso_verify_accept_chain = [eng->dev newComputePipelineStateWithFunction:fa error:nil];
                s->pso_mtp_catchup_eh      = [eng->dev newComputePipelineStateWithFunction:fc error:nil];
                if (s->pso_verify_accept_chain && s->pso_mtp_catchup_eh) {
                    s->buf_chain_out = [eng->dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                    s->buf_chain_ple = [eng->dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                    s->buf_chain_gdn = [eng->dev newBufferWithLength:(size_t)M4_N_GDN * sizeof(GdnArgsHost) options:MTLResourceStorageModeShared];
                    s->buf_chain_qa  = [eng->dev newBufferWithLength:(size_t)(1 + M4_MAX_VERIFY_T) * sizeof(QsaFullArgsHost) options:MTLResourceStorageModeShared];
                    s->buf_chain_pend_h = [eng->dev newBufferWithLength:(size_t)Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
                    const size_t gate_bytes = (size_t)Q4_GATE_SLOTS * 12;
                    s->buf_rb_full   = [eng->dev newBufferWithLength:gate_bytes options:MTLResourceStorageModeShared];
                    s->buf_rb_cond   = [eng->dev newBufferWithLength:gate_bytes options:MTLResourceStorageModeShared];
                    s->buf_cu_full   = [eng->dev newBufferWithLength:gate_bytes options:MTLResourceStorageModeShared];
                    s->buf_cu_cond   = [eng->dev newBufferWithLength:gate_bytes options:MTLResourceStorageModeShared];
                    s->chain_n_eog = 0;
                    auto add_eog = [&](int32_t id) {
                        if (id < 0 || s->chain_n_eog >= 8) return;
                        for (uint32_t i = 0; i < s->chain_n_eog; ++i) if (s->chain_eog_ids[i] == id) return;
                        s->chain_eog_ids[s->chain_n_eog++] = id;
                    };
                    add_eog(eng->tok.eos_id);
                    for (int32_t id = 248000; id < M4_FULL_VOCAB && s->chain_n_eog < 8; ++id) {
                        if (eng->tok.is_eog(id)) add_eog(id);
                    }
                    s->gpu_chain_enabled = true;
                    printf("[q4h_m4] GPU-chained verify->accept->rollback->draft on (Q4H_GPU_CHAIN=1, eog=%u)\n", s->chain_n_eog);
                }
            }
        }
        if (const char *hv = getenv("Q4H_HC_VROW"); (hv ? atoi(hv) != 0 : (s->resident_decode_opt || s->ios_decode_opt))) {
            // On wide NAX GPUs (M5 Max 40c / M5 Ultra 64-80c), exact-row scalar HC down loses to MMA at T=3..4
            // (+0.42 ms on M5 Max, +0.51..0.62 ms on M5 Ultra at T=4); keep T=2 only unless Q4H_HC_VROW=1 is explicit.
            const int max_t = (hv && atoi(hv) == 1) ? 4 : ((s->is_wide_gpu && eng->has_nax) ? 2 : 4);
            int n = 0, total = max_t - 1;
            for (int t = 2; t <= max_t; ++t) if (auto f = [lib newFunctionWithName:[NSString stringWithFormat:@"hc_down_vrow_%d_2", t]]) n += (s->pso_hc_down_vrow[t] = [eng->dev newComputePipelineStateWithFunction:f error:nil]) != nil;
            const char *hv8 = getenv("Q4H_HC_VROW_T8");
            if (hv8 && atoi(hv8) != 0) {
                total += 4;
                for (int t = 5; t <= 8; ++t) if (auto f = [lib newFunctionWithName:[NSString stringWithFormat:@"hc_down_vrow_wide_%d_2", t]]) n += (s->pso_hc_down_vrow[t] = [eng->dev newComputePipelineStateWithFunction:f error:nil]) != nil;
            }
            printf("[q4h_m4] exact-row hyper-connection kernels: %d of %d (max_t=%d)\n", n, total, max_t); }
        if (const char *vr = getenv("Q4H_VROW"); (vr ? atoi(vr) != 0 : (s->resident_decode_opt || s->ios_decode_opt)) && s->mma_lib) {
            static const struct { int tp, rows; NSString *tag; } k[] = {{Q4_TYPE_IQ4_XS, 2, @"iq4_xs"}, {Q4_TYPE_Q4_K, 2, @"q4_K"}, {Q4_TYPE_Q5_K, 2, @"q5_K"}, {Q4_TYPE_Q5_K, 3, @"q5_K"},
                                                                        {Q4_TYPE_Q8_0, 2, @"q8_0"}, {Q4_TYPE_Q8_0, 3, @"q8_0"}, {Q4_TYPE_Q8_0, 4, @"q8_0"}};
            for (auto &v : k) if (auto f = [s->mma_lib newFunctionWithName:[NSString stringWithFormat:@"q4_vrow_%@_%d", v.tag, v.rows]]) s->pso_vrow[v.tp][v.rows] = [eng->dev newComputePipelineStateWithFunction:f error:nil];
            int n = 0; for (auto &v : k) n += s->pso_vrow[v.tp][v.rows] != nil; printf("[q4h_m4] exact-row kernels: %d of 7\n", n);
        }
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
    s->pso_mm64x32[Q4_TYPE_F16]    = mk("q4_mm64x32_f16");
    s->pso_mm64x32[Q4_TYPE_Q4_K]   = mk("q4_mm64x32_q4_K");
    s->pso_mm64x32[Q4_TYPE_Q5_K]   = mk("q4_mm64x32_q5_K");
    s->pso_mm64x32[Q4_TYPE_Q6_K]   = mk("q4_mm64x32_q6_K");
    s->pso_mm64x32[Q4_TYPE_Q8_0]   = mk("q4_mm64x32_q8_0");
    s->pso_mm64x32[Q4_TYPE_IQ4_XS] = mk("q4_mm64x32_iq4_xs");
    s->pso_mm64x32[Q4_TYPE_BF16]   = mk("q4_mm64x32_bf16");
    if (!s->has_nax) {
        s->pso_mm64x64_a9[Q4_TYPE_F16]    = mk("q4_mm64x64_a9_f16");
        s->pso_mm64x64_a9[Q4_TYPE_Q4_K]   = mk("q4_mm64x64_a9_q4_K");
        s->pso_mm64x64_a9[Q4_TYPE_Q5_K]   = mk("q4_mm64x64_a9_q5_K");
        s->pso_mm64x64_a9[Q4_TYPE_Q6_K]   = mk("q4_mm64x64_a9_q6_K");
        s->pso_mm64x64_a9[Q4_TYPE_Q8_0]   = mk("q4_mm64x64_a9_q8_0");
        s->pso_mm64x64_a9[Q4_TYPE_IQ4_XS] = mk("q4_mm64x64_a9_iq4_xs");
        s->pso_mm64x64_a9[Q4_TYPE_BF16]   = mk("q4_mm64x64_a9_bf16");
    }
    // M3 Ultra-only routed-MoE prefill kernels (q4_moe_kernels.metal *_m3u, compiled out under
    // Q4_HAS_TENSOR). Built from the embedded MoE source only on M3 Ultra; Q4H_M3U_OPT=0 keeps
    // every M3 Ultra dispatch on the shared kernels for A/B runs.
    if (s->is_m3_ultra && !s->has_nax) {
        const char *m3u_env = getenv("Q4H_M3U_OPT");
        s->m3u_opt = !m3u_env || atoi(m3u_env) != 0;
        s->m3u_moe_prefill = s->m3u_opt;
#if !TARGET_OS_IPHONE
        const char *mps_env = getenv("Q4H_M3U_MPS");
        s->m3u_mps_dense = s->m3u_opt && (!mps_env || atoi(mps_env) != 0);
#endif
    }
#if !TARGET_OS_IPHONE
    if (s->has_nax) {
        NSString *gname = eng->dev.name ?: @"";
        const bool mps_scratch_default = s->nax_resident_opt && (s->is_wide_gpu || [gname containsString:@"M6"]);
        const char *nm = getenv("Q4H_NAX_MPS");
        s->nax_mps_min_T = nm ? atoi(nm) : (mps_scratch_default ? 256 : 0);
        if (s->nax_mps_min_T == 1) s->nax_mps_min_T = 256;
        const char *wc = getenv("Q4H_NAX_MPS_WCACHE_MB");   // FP16 weight cache for the MPS path, MiB (0 = dequantize per call)
        s->nax_w_f16_cap = (size_t)(wc ? std::max(0, atoi(wc)) : ((s->is_wide_gpu && eng->all_experts_resident) ? 4096 : 0)) << 20;
        const char *ks = getenv("Q4H_NAX_KEEP_SCRATCH");
        s->nax_keep_scratch = ks ? atoi(ks) != 0 : mps_scratch_default;
    }
    if (s->m3u_mps_dense || s->nax_mps_min_T) {
        s->pso_m3u_dense_x2h = mk("q4_f32_to_f16_m3u");
        s->pso_m3u_deq_f16[Q4_TYPE_Q4_K]   = mk("q4_deq_w_f16_m3u_q4_K");
        s->pso_m3u_deq_f16[Q4_TYPE_Q5_K]   = mk("q4_deq_w_f16_m3u_q5_K");
        s->pso_m3u_deq_f16[Q4_TYPE_Q6_K]   = mk("q4_deq_w_f16_m3u_q6_K");
        s->pso_m3u_deq_f16[Q4_TYPE_Q8_0]   = mk("q4_deq_w_f16_m3u_q8_0");
        s->pso_m3u_deq_f16[Q4_TYPE_IQ4_XS] = mk("q4_deq_w_f16_m3u_iq4_xs");
        s->pso_m3u_deq_f16[Q4_TYPE_BF16]   = mk("q4_deq_w_f16_m3u_bf16");
        if (!s->pso_m3u_dense_x2h || !s->pso_m3u_deq_f16[Q4_TYPE_IQ4_XS]) {
            fprintf(stderr, "[q4h_m4] WARN: M3 Ultra MPS dense dequant kernels unavailable, using shared kernels\n");
            s->m3u_mps_dense = false;
            s->nax_mps_min_T = 0;
        } else if (s->nax_mps_min_T) {
            printf("[q4h_m4] NAX dequant + MPS FP16 dense prefill on for T >= %d (Q4H_NAX_MPS)\n", s->nax_mps_min_T);
        } else {
            printf("[q4h_m4] M3 Ultra dequant-once + MPS FP16 dense prefill on (Q4H_M3U_MPS=1)\n");
        }
    }
#endif
    if (s->is_m1_mac) {
        const char *em1 = getenv("Q4H_M1_MMA");
        if (!em1 || atoi(em1) != 0) {
            s->pso_m1_q5k_nt2_sg2      = mk("q4_mma_q5_K_m1_nt2_sg2");
            s->pso_m1_q5k_nt2_sg4      = mk("q4_mma_q5_K_m1_nt2_sg4");
            s->pso_m1_q5k_nt2_sg8      = mk("q4_mma_q5_K_m1_nt2_sg8");
            s->pso_m1_q4k_nt2_sg8      = mk("q4_mma_q4_K_m1_nt2_sg8");
            s->pso_m1_iq4xs_nt2_sg8    = mk("q4_mma_iq4_xs_m1_nt2_sg8");
            s->pso_m1_iq4xs_ks_nt2_sg8 = mk("q4_mma_iq4_xs_m1_ks_nt2_sg8");
            s->pso_m1_bf16_nt1_sg8     = mk("q4_mma_bf16_m1_nt1_sg8");
            s->pso_m1_bf16_nt1_sg16    = mk("q4_mma_bf16_m1_nt1_sg16");
            if (s->pso_m1_q5k_nt2_sg2 && s->pso_m1_iq4xs_nt2_sg8) {
                s->m1_mma = true;
                printf("[q4h_m4] Apple M1/M2 superblock-loop + BF16 decode MMA on (Q4H_M1_MMA=1)\n");
            }
        }
    }
    if (s->m3u_moe_prefill) {
        const double tc0 = CFAbsoluteTimeGetCurrent();
        NSError *me = nil;
        id<MTLLibrary> mlib = [eng->dev newLibraryWithSource:[NSString stringWithUTF8String:kQ4MoeMetalSource]
                                                     options:nil error:&me];
        auto mk_moe = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = mlib ? [mlib newFunctionWithName:name] : nil;
            if (!fn) return nil;
            NSError *e = nil;
            return [eng->dev newComputePipelineStateWithFunction:fn error:&e];
        };
        s->pso_m3u_x_to_half  = mk_moe(@"moe_x_to_half_m3u");
        s->pso_m3u_swiglu     = mk_moe(@"moe_swiglu_m3u");
        s->pso_m3u_swiglu_f16 = mk_moe(@"moe_swiglu_f16_v4_m3u");
        s->pso_m3u_grp_pf     = mk_moe(@"moe_group_prefill_m3u");
        s->pso_m3u_grp4_f16   = mk_moe(@"moe_group_chunk4_f16_m3u");
        static const struct { int tp; const char *tag; } m3u_types[] = {
            {Q4_TYPE_Q4_K, "q4_K"}, {Q4_TYPE_IQ4_XS, "iq4_xs"}, {Q4_TYPE_Q3_K, "q3_K"}, {Q4_TYPE_Q2_K, "q2_K"},
            {Q4_TYPE_IQ2_XXS, "iq2_xxs"}, {Q4_TYPE_IQ2_XS, "iq2_xs"},
            {Q4_TYPE_IQ2_S, "iq2_s"}, {Q4_TYPE_IQ3_XXS, "iq3_xxs"}, {Q4_TYPE_IQ3_S, "iq3_s"},
            {Q4_TYPE_IQ1_S, "iq1_s"}, {Q4_TYPE_IQ1_M, "iq1_m"}};
        const char *m3u_s40_env = getenv("Q4H_M3U_MOE_STR40");
        const bool m3u_str40 = (!m3u_s40_env || atoi(m3u_s40_env) != 0);
        for (const auto &t : m3u_types) {
            s->pso_m3u_gu_split[t.tp]     = mk_moe([NSString stringWithFormat:@"moe_gu_split_mm_m3u_%s", t.tag]);
            s->pso_m3u_gu_split_f16[t.tp] = mk_moe([NSString stringWithFormat:(m3u_str40 ? @"moe_gu_split_f16_str40_m3u_%s" : @"moe_gu_split_f16_m3u_%s"), t.tag]);
            s->pso_m3u_gu_fused_f16[t.tp] = mk_moe([NSString stringWithFormat:@"moe_gu_fused_f16_str40_m3u_%s", t.tag]);
            s->pso_m3u_down_f16[t.tp]     = mk_moe([NSString stringWithFormat:(m3u_str40 ? @"moe_down_f16_str40_m3u_%s" : @"moe_down_f16_m3u_%s"), t.tag]);
        }
        if (s->is_m1_mac) {
            const char *emo = getenv("Q4H_M1_MOE");
            if (!emo || atoi(emo) != 0) {
                s->pso_m1_rtg2_f16 = mk_moe(@"moe_router_topk_group_gpu2_f16");
                for (const auto &t : m3u_types) {
                    s->pso_m1_moe_gu[t.tp] = mk_moe([NSString stringWithFormat:@"moe_gu_grp2_f16_m1_%s", t.tag]);
                    s->pso_m1_moe_dn[t.tp] = mk_moe([NSString stringWithFormat:@"moe_down_grp2_w64_m1_%s", t.tag]);
                }
                if (s->pso_m1_rtg2_f16 && s->pso_m1_moe_gu[Q4_TYPE_IQ2_XXS] && s->pso_m1_moe_dn[Q4_TYPE_IQ3_S]) {
                    s->m1_moe = true;
                    printf("[q4h_m4] Apple M1 chunk-2 low-reg MoE decode on (Q4H_M1_MOE=1)\n");
                }
            }
        }
        if (!s->pso_m3u_x_to_half || !s->pso_m3u_swiglu) {
            fprintf(stderr, "[q4h_m4] WARN: M3 Ultra MoE prefill kernels unavailable (%s), using shared kernels\n",
                    me ? me.localizedDescription.UTF8String : "missing function");
            s->m3u_moe_prefill = false;
        } else {
            printf("[q4h_m4] M3 Ultra split MoE prefill on (Q4H_M3U_OPT=1, %.0f ms compile)\n",
                   (CFAbsoluteTimeGetCurrent() - tc0) * 1000.0);
        }
    }
    if (s->has_nax) {
        s->pso_mm_nax[Q4_TYPE_F16]    = mk("q4_mm_nax_f16");
        s->pso_mm_nax[Q4_TYPE_Q4_K]   = mk("q4_mm_nax_q4_K");
        s->pso_mm_nax[Q4_TYPE_Q5_K]   = mk("q4_mm_nax_q5_K");
        s->pso_mm_nax[Q4_TYPE_Q6_K]   = mk("q4_mm_nax_q6_K");
        s->pso_mm_nax[Q4_TYPE_Q8_0]   = mk("q4_mm_nax_q8_0");
        s->pso_mm_nax[Q4_TYPE_IQ4_XS] = mk("q4_mm_nax_iq4_xs");
        s->pso_mm_nax[Q4_TYPE_BF16]   = mk("q4_mm_nax_bf16");
        const char *verify = getenv("Q4H_NAX_VERIFY");
        if (verify && !strcmp(verify, "1")) {
            const char *cols = getenv("Q4H_NAX_VERIFY_COLS");
            for (int type : {Q4_TYPE_Q4_K, Q4_TYPE_Q5_K, Q4_TYPE_Q6_K, Q4_TYPE_Q8_0,
                             Q4_TYPE_IQ4_XS, Q4_TYPE_BF16, Q4_TYPE_F16}) {
                char name[64];
                snprintf(name, sizeof(name), "q4_verify_nax_%s", m4_qt_tag(type));
                auto pso = mk(name);
                if (pso.maxTotalThreadsPerThreadgroup >= 128) s->pso_verify_nax[type] = pso;
                if (cols && !strcmp(cols, "16")) {
                    snprintf(name, sizeof(name), "q4_verify_nax16_%s", m4_qt_tag(type));
                    auto tile = mk(name);
                    if (tile.maxTotalThreadsPerThreadgroup >= 128) s->pso_verify_nax16[type] = tile;
                }
            }
        }
        s->pso_mhc_down_nax           = mk("m4_hc_down_q8_nax");
        s->pso_mhc_up_nax             = mk("m4_hc_up_mix_q8_nax");
        const char *wide = getenv("Q4H_HC_WIDE");
        if (wide && atoi(wide) >= 1 && eng->dev.maxThreadgroupMemoryLength >= 24576) {   // 2 = direct up only, 3 = wide down only
            if (atoi(wide) != 2) s->pso_mhc_down_wide = mk("m4_hc_down_q8_wide");
            if (atoi(wide) != 3) s->pso_mhc_up_wide = mk("m4_hc_up_mix_q8_wide");
            if ((s->pso_mhc_down_wide && s->pso_mhc_down_wide.maxTotalThreadsPerThreadgroup < 128) ||
                (s->pso_mhc_up_wide && s->pso_mhc_up_wide.maxTotalThreadsPerThreadgroup < 128)) {
                s->pso_mhc_down_wide = nil;
                s->pso_mhc_up_wide = nil;
            } else {
                printf("[q4h_m4] wide mHC enabled for large Q8 prefill batches\n");
            }
        }
        s->pso_mhc_down_q41_nax       = mk("m4_hc_down_q41_nax");
        s->pso_mhc_up_q41_nax         = mk("m4_hc_up_mix_q41_nax");
    }
    s->pso_mm_f32             = mk("dense_mm_f32");
    s->pso_mhc_down_t1        = mk("m4_hc_down_q8_t1");
    s->pso_mhc_down_t8_vec    = mk("m4_hc_down_q8_t8_vec");
    s->pso_mhc_up_t1          = mk("m4_hc_up_mix_q8_t1");
    s->pso_mhc_down_mma[0]    = mk("m4_hc_down_q8_mma_rt1");
    s->pso_mhc_down_mma[1]    = mk("m4_hc_down_q8_mma_rt2");
    s->pso_mhc_up_mma[0]      = mk("m4_hc_up_mix_q8_mma_rt1");
    s->pso_mhc_up_mma[1]      = mk("m4_hc_up_mix_q8_mma_rt2");
    {
        auto opt_nax_max = [&](const char *name) {
            const char *e = getenv(name);
            return e ? atoi(e) : (s->is_nax_max ? 1 : 0);
        };
        s->dec_h1_fast      = opt_nax_max("Q4H_DEC_H1_FAST");
        s->dec_h1_scan256   = opt_nax_max("Q4H_DEC_H1_SCAN256");
        s->dec_rtg_fast     = opt_nax_max("Q4H_DEC_RTG_FAST");
        s->dec_sched_fast   = opt_nax_max("Q4H_DEC_SCHED_FAST");
        s->dec_eh_fast      = opt_nax_max("Q4H_DEC_EH_FAST");
        const char *ehc     = getenv("Q4H_DEC_HC_HEAD_FAST");
        s->dec_hc_head_fast = ehc ? atoi(ehc) : 0; // Opt-in only (1-ULP FP16 head rounding diff)
        const char *esf     = getenv("Q4H_DEC_SHEXP_FOLD");
        s->dec_shexp_fold   = esf ? atoi(esf) : (s->is_nax_max ? 2 : 0); // 2 = MMA T=5..8 only (byte-exact on Max & Ultra)
        s->dec_mtp_moe_fast = opt_nax_max("Q4H_DEC_MTP_MOE_FAST");
        s->dec_moe_reg      = opt_nax_max("Q4H_DEC_MOE_REG");
        const char *ews     = getenv("Q4H_WIDE_SPREAD");
        s->dec_wide_spread  = ews ? (atoi(ews) != 0 ? 1 : 0) : 0; // Opt-in only (+0.1-0.2% flat on Max & Ultra)
        const char *eql     = getenv("Q4H_QSA_QK_LANES");
        s->exp_qsa_qk_lanes = eql ? atoi(eql) : 0; // Strictly opt-in (default 0 on ALL chips)

        if (s->dec_hc_head_fast > 0) {
            s->pso_mhc_down_t1_sg4      = mk("m4_hc_down_q8_t1_sg4");
            s->pso_hc_down_f16_vec      = mk("hc_down_f16_vec_kernel");
            s->pso_hc_up_f16_to_f32_vec = mk("hc_up_and_mix_f16_to_f32_vec_kernel");
        }
        if (s->dec_rtg_fast > 0) {
            s->pso_mhc_up_mma_f16 = mk("m4_hc_up_mix_q8_mma_f16_rt1");
        }
        if (s->dec_eh_fast > 0) {
            s->pso_eh_proj_q8_t4 = mk("eh_proj_q8_t4_kernel");
        }
        if (s->dec_shexp_fold == 1) {
            static const struct { uint32_t qt; const char *tag; } kQt[] = {
                { Q4_TYPE_Q5_K, "q5_K" }, { Q4_TYPE_Q4_K, "q4_K" }, { Q4_TYPE_IQ4_XS, "iq4_xs" },
                { Q4_TYPE_Q8_0, "q8_0" }, { Q4_TYPE_Q6_K, "q6_K" }, { Q4_TYPE_F16, "f16" },
                { Q4_TYPE_BF16, "bf16" },
            };
            for (const auto &q : kQt) {
                for (int t = 1; t <= 4; ++t) {
                    char buf[96];
                    snprintf(buf, sizeof(buf), "exp_mp_shexp_gu_swiglu_vrow_%s_t%d", q.tag, t);
                    s->pso_exp_shexp_gu_vrow[q.qt][t] = mk(buf);
                }
            }
        }
        if (s->dec_wide_spread > 0) {
            s->pso_exp_wide_shexp_gate        = mk("exp_wide_shexp_gate_scale_kernel");
            s->pso_exp_wide_gdn_norm_gate     = mk("exp_wide_gdn_norm_gate_kernel");
            s->pso_exp_wide_qsa_split_reduce  = mk("exp_wide_qsa_split_reduce_kernel");
            s->pso_exp_wide_shexp_swiglu      = mk("exp_wide_shexp_swiglu_kernel");
            s->pso_exp_wide_comb_single_norm4 = mk("exp_wide_comb_single_norm4_f32");
            s->pso_exp_wide_comb_moe8_norm4   = mk("exp_wide_comb_moe8_sh_norm4_f32");
        }
        if (s->exp_qsa_qk_lanes >= 2 && s->kv_fmt == Q4H_KV_FP16) {
            s->pso_qsa_prep_qkv_lanes = mk("qsa_prep_qkv_lanes_kernel");
        }
        if (s->dec_h1_fast || s->dec_h1_scan256 || s->dec_rtg_fast || s->dec_sched_fast ||
            s->dec_eh_fast || s->dec_hc_head_fast || s->dec_shexp_fold || s->dec_mtp_moe_fast ||
            s->dec_moe_reg || s->dec_wide_spread || s->exp_qsa_qk_lanes) {
            printf("[q4h_m4] v026 decode_opt (is_nax_max=%d): h1=%d scan256=%d rtg=%d sched=%d eh=%d hc_head=%d shexp=%d mtpmoe=%d moereg=%d ws=%d qkv_lanes=%d\n",
                   s->is_nax_max ? 1 : 0, s->dec_h1_fast, s->dec_h1_scan256, s->dec_rtg_fast,
                   s->dec_sched_fast, s->dec_eh_fast, s->dec_hc_head_fast, s->dec_shexp_fold,
                   s->dec_mtp_moe_fast, s->dec_moe_reg, s->dec_wide_spread, s->exp_qsa_qk_lanes);
        }
    }
    s->pso_mhc_down_sk2       = mk("m4_hc_down_q8_mma_sk2");
    s->pso_mhc_up_sk2         = mk("m4_hc_up_mix_q8_mma_sk2");
    s->pso_mhc_down_q41_sk2   = mk("m4_hc_down_q41_mma_sk2");
    s->pso_mhc_up_q41_sk2     = mk("m4_hc_up_mix_q41_mma_sk2");
    s->pso_mhc_down_mm64x32   = mk("m4_hc_down_q8_mm64x32");
    s->pso_mhc_up_mm64x32     = mk("m4_hc_up_mix_q8_mm64x32");
    s->pso_mhc_down_q41_t1      = mk("m4_hc_down_q41_t1");
    s->pso_mhc_down_q41_t8_vec  = mk("m4_hc_down_q41_t8_vec");
    s->pso_mhc_up_q41_t1        = mk("m4_hc_up_mix_q41_t1");
    s->pso_mhc_down_q41_mma[0]  = mk("m4_hc_down_q41_mma_rt1");
    s->pso_mhc_down_q41_mma[1]  = mk("m4_hc_down_q41_mma_rt2");
    s->pso_mhc_up_q41_mma[0]    = mk("m4_hc_up_mix_q41_mma_rt1");
    s->pso_mhc_up_q41_mma[1]    = mk("m4_hc_up_mix_q41_mma_rt2");
    s->pso_mhc_down_q41_mm64x32 = mk("m4_hc_down_q41_mm64x32");
    s->pso_mhc_up_q41_mm64x32   = mk("m4_hc_up_mix_q41_mm64x32");
    s->pso_ple_norm_gate      = mk("ple_norm_gate_kernel");
    s->pso_ple_conv_add       = mk("ple_conv_add_kernel");
    s->pso_ple_hist_rb        = mk("ple_hist_rollback_kernel");
    s->pso_shexp_swiglu       = mk("shexp_swiglu_kernel");
    s->pso_shexp_gate         = mk("shexp_gate_scale_kernel");
    s->pso_comb_moe_sh        = mk("mhc_combine_moe_sh_f32_kernel");
    s->pso_comb_moe_norm4     = mk("mhc_combine_moe_sh_norm4_f32");
    s->pso_comb_moe8_norm4    = mk("mhc_combine_moe8_sh_norm4_f32");
    s->pso_up_f16_to_f32      = mk("hc_up_and_mix_f16_to_f32_kernel");
    s->pso_comb_single_norm4  = mk("mhc_combine_single_norm4_f32");
    s->pso_mtp_step_prep      = mk("mtp_step_prep_gpu_kernel");
    if (const char *fuse = getenv("Q4H_HC_FUSE"); fuse && atoi(fuse) == 1) {
        s->pso_comb_moe_norm = mk("mhc_combine_moe_sh_norm_f32");
        if (s->pso_comb_moe_norm.maxTotalThreadsPerThreadgroup < 256) s->pso_comb_moe_norm = nil;
        if (s->pso_comb_moe_norm) printf("[q4h_m4] fused mHC residual + RMSNorm for large prefill batches\n");
    }
    s->pso_comb_moe_sh_ane_f16 = mk("mhc_combine_moe_sh_ane_f16_kernel");
    s->pso_comb_single        = mk("mhc_combine_single_f32_kernel");
    if (option("Q4H_ANE_PF_BATCH", 1) == 1 && s->has_nax &&
        eng->dev.argumentBuffersSupport == MTLArgumentBuffersTier2) {
        auto pack = mk("q4_pack_ane_blocks"), combine = mk("q4_combine_ane_blocks");
        if (pack.maxTotalThreadsPerThreadgroup >= 256 && combine.maxTotalThreadsPerThreadgroup >= 256) {
            s->pso_pack_ane_blocks = pack;
            s->pso_combine_ane_blocks = combine;
        }
    }
    s->pso_fp16_to_f32        = mk("fp16_col_to_f32_row_kernel");
    s->pso_f32_to_ane_f16     = mk("f32_row_to_fp16_col_kernel");
    s->pso_comb_single_ane_f16 = mk("mhc_combine_single_ane_f16_kernel");
    s->pso_gdn_conv           = mk("gdn_conv1d_silu_kernel");
    s->pso_gdn_conv_par       = mk("gdn_conv1d_silu_parallel_kernel");
    s->pso_gdn_conv_upd       = mk("gdn_conv_update_state_kernel");
    s->pso_gdn_save_qkv       = mk("gdn_save_qkv_kernel");
    s->pso_gdn_conv_rb        = mk("gdn_conv_rollback_kernel");
    s->pso_gdn_recur          = mk("gdn_recur_norm_gate_kernel");
    {
        const char *gw8 = getenv("Q4H_GDN_REC_W8");
        if (gw8 && atoi(gw8) != 0) {
            s->pso_gdn_recur_w8 = mk("gdn_recur_norm_gate_w8_kernel");
            if (s->pso_gdn_recur_w8) printf("[q4h_m4] Ultra 256-TG decode GDN recurrence on (Q4H_GDN_REC_W8=1)\n");
        }
        const char *gcf = getenv("Q4H_GDN_CONV_FUSE");
        if (!s->pso_gdn_recur_w8 && (gcf ? (atoi(gcf) != 0) : (s->resident_decode_opt || s->ios_decode_opt))) {
            s->pso_gdn_conv_recur   = mk("gdn_conv_recur_fused_kernel");
            s->pso_gdn_conv_upd_bak = mk("gdn_conv_update_bak_kernel");
            if (s->pso_gdn_conv_recur && s->pso_gdn_conv_upd_bak)
                printf("[q4h_m4] fused GDN conv1d+recur decode on (Q4H_GDN_CONV_FUSE=1)\n");
        }
    }
    s->pso_gdn_chunk16        = mk("gdn_recur_chunk16_kernel");
    s->pso_gdn_norm_gate      = mk("gdn_norm_gate_inplace_kernel");
    {
        const bool pf_default_nax = s->nax_resident_opt; // Verified byte-exact on M5/M5 Max/M5 Ultra/M6
        const char *eg = getenv("Q4H_PF_GDN_FAST");
        const int gdn_v = eg ? atoi(eg) : (pf_default_nax ? 1 : 0);
        if (gdn_v == 1) s->pso_gdn_norm_gate_fast = mk("gdn_norm_gate_fast_kernel");
        const char *er = getenv("Q4H_PF_ROUTER_FAST");
        const int rtr_v = er ? atoi(er) : (pf_default_nax ? 2 : 0);
        if (rtr_v == 2 && eng->has_nax) {
            s->pso_pf_router_exact_f16 = mk("router_pf_nax_fused_exact_f16");
            s->pso_pf_router_exact_f32 = mk("router_pf_nax_fused_exact_f32");
        }
        if (s->pf_shexp_gate_fast >= 1) {
            s->pso_shexp_gate_tiled = mk("shexp_gate_scale_tiled_f32");
            if (s->pso_shexp_gate_tiled && s->pso_shexp_gate_tiled.maxTotalThreadsPerThreadgroup < 256)
                s->pso_shexp_gate_tiled = nil;
        }
    }
    if (s->pso_gdn_norm_gate_fast || s->pso_pf_router_exact_f16 || s->pso_pf_router_exact_f32)
        printf("[q4h_m4] v026 prefill kernels: router=%d norm_gate=%d\n",
               (s->pso_pf_router_exact_f16 && s->pso_pf_router_exact_f32) ? 2 : 0, s->pso_gdn_norm_gate_fast ? 1 : 0);
    if (s->pf_shexp_gate_fast > 0 || s->pf_mhc_fast > 0)
        printf("[q4h_m4] v026 exact4 prefill: shexp=%d (tiled=%d i8_fused=%d) mhc=%d (mask=%d down=%d up=%d)\n",
               s->pf_shexp_gate_fast,
               (int)(s->pso_shexp_gate_tiled != nil),
               (int)(s->pso_i8_quant_sh_gate && s->pso_sh_swiglu_i8_quant && s->pso_i8_dense_db_rowscale),
               s->pf_mhc_fast, s->pf_mhc1_mask,
               (int)(s->pso_i8_hc_down_fused != nil),
               (int)(s->pso_i8_hc_up_fast != nil));
    s->pso_gdn_rec_rb         = mk("gdn_rec_rollback_kernel");
    s->pso_qsa_prep_q         = mk("qsa_prep_q_kernel");
    const char *kv_sfx = (s->kv_fmt == Q4H_KV_K8)  ? "_k8"
                       : (s->kv_fmt == Q4H_KV_KV8) ? "_kv8" : "";
    auto mk_kv = [&](const char *fp16_name, const char *fmt_prefix) -> id<MTLComputePipelineState> {
        if (s->kv_fmt == Q4H_KV_FP16) return mk(fp16_name);
        std::string full = std::string(fmt_prefix) + kv_sfx;
        return mk(full.c_str());
    };
    s->pso_qsa_prep_kv        = (s->kv_fmt == Q4H_KV_FP16)
        ? mk("qsa_prep_kv_kernel")
        : mk((std::string("qsa_prep_kv") + kv_sfx + "_kernel").c_str());
    s->pso_qsa_attend         = mk_kv("qsa_attend_gate_kernel", "qsa_attend_gate");
    s->pso_qsa_attend_pre     = mk_kv("qsa_attend_prefill_kernel", "qsa_attend_prefill");
    if (s->has_nax) {   // M5 Max port: try the M3U GDN recurrence kernels on NAX (Q4H_NAX_GDN=1 C=8, 2 pipelined-12)
        const char *ng = getenv("Q4H_NAX_GDN");
        s->nax_gdn = ng ? atoi(ng) : ((s->nax_resident_opt || s->ios_a19_nax_opt) ? 2 : 0);   // M5/M6 resident & A19 Pro iOS: pipelined-12 by default
        if (s->nax_gdn) {
            s->pso_m3u_gdn_prep = mk("gdn_prep_qk_m3u");
            if (s->nax_gdn == 2) {
                s->pso_m3u_gdn_pipe12 = mk("gdn_recur_pipe12_m3u");
                const char *gp16 = getenv("Q4H_GDN_PIPE12_W16");
                if (gp16 && atoi(gp16) != 0) {
                    s->pso_m3u_gdn_pipe12_w16 = mk("gdn_recur_pipe12_w16");
                    if (s->pso_m3u_gdn_pipe12_w16) printf("[q4h_m4] Ultra 512-TG prefill GDN pipe12 on (Q4H_GDN_PIPE12_W16=1)\n");
                }
            } else s->pso_m3u_gdn_c8 = mk("gdn_recur_c8_m3u");
            if (!s->pso_m3u_gdn_prep || !(s->pso_m3u_gdn_pipe12_w16 || s->pso_m3u_gdn_pipe12 || s->pso_m3u_gdn_c8)) s->nax_gdn = 0;
            printf("[q4h_m4] NAX GDN recurrence variant %d\n", s->nax_gdn);
        }
    }
    if (s->has_nax) {
        const char *hx = getenv("Q4H_NAX_HC_F16");
        s->nax_hc_f16 = hx ? atoi(hx) : (s->nax_resident_opt ? 1 : 0);
        if (s->nax_hc_f16) {
            s->pso_nax_hcx_comb_moe    = mk("mhc_combine_moe_sh_norm_f16_m3u");
            s->pso_nax_hcx_comb_single = mk("mhc_combine_single_norm_f16_m3u");
            s->pso_nax_hcx_norm        = mk("mhc_norm_f16_m3u");
            s->pso_nax_hcx_down        = mk("m4_hc_down_q8_nax_xh");
            s->pso_nax_hcx_up          = mk("m4_hc_up_mix_q8_nax_xh");
            if (!s->pso_nax_hcx_comb_moe || !s->pso_nax_hcx_comb_single || !s->pso_nax_hcx_norm ||
                !s->pso_nax_hcx_down || !s->pso_nax_hcx_up ||
                s->pso_nax_hcx_comb_moe.maxTotalThreadsPerThreadgroup < 256) s->nax_hc_f16 = 0;
            const char *hm = getenv("Q4H_NAX_HC_MPS");
            s->nax_hc_mps = (s->nax_hc_f16 && (hm ? atoi(hm) : 1)) ? 1 : 0;   // FP16 gates: 4K 4,870 -> 5,030 tok/s
            if (s->nax_hc_mps) {
                s->pso_nax_hcm_deq = mk("mhc_deq_q8_f16_m3u");
                s->pso_nax_hcm_act = mk("mhc_down_act_f16_m3u");
                s->pso_nax_hcm_mix = mk("mhc_mix_f16_nax");
                if (s->nax_hc_mps >= 1 && (!hm || atoi(hm) != 2)) {   // Q4H_NAX_HC_MPS=2: FP32 gates (first version)
                    s->pso_nax_hcm_deq_up = mk("mhc_deq_up_q8_sc_f16_nax");
                    s->pso_nax_hcm_mix_h  = mk("mhc_mix_f16g_nax");
                }
                if (!s->pso_nax_hcm_deq || !s->pso_nax_hcm_act || !s->pso_nax_hcm_mix) s->nax_hc_mps = 0;
            }
            printf("[q4h_m4] NAX FP16 mHC mix %s%s\n", s->nax_hc_f16 ? "on" : "unavailable", s->nax_hc_mps ? " (MPS down / up)" : "");
        }
    }
    if (s->m3u_opt && !s->has_nax) {
        s->pso_m3u_gdn_prep        = mk("gdn_prep_qk_m3u");
        s->pso_m3u_gdn_c8          = mk("gdn_recur_c8_m3u");
        const char *m3u_gp_env     = getenv("Q4H_M3U_GDN_PIPE");
        if (!m3u_gp_env || atoi(m3u_gp_env) != 0) {
            s->pso_m3u_gdn_pipe12  = mk("gdn_recur_pipe12_m3u");
            const char *gp16 = getenv("Q4H_GDN_PIPE12_W16");
            if (gp16 && atoi(gp16) != 0) {
                s->pso_m3u_gdn_pipe12_w16 = mk("gdn_recur_pipe12_w16");
                if (s->pso_m3u_gdn_pipe12_w16) printf("[q4h_m4] Ultra 512-TG prefill GDN pipe12 on (Q4H_GDN_PIPE12_W16=1)\n");
            }
        }
        s->pso_m3u_mhc_comb_moe    = mk("mhc_combine_moe_sh_norm_f16_m3u");
        s->pso_m3u_mhc_comb_single = mk("mhc_combine_single_norm_f16_m3u");
        s->pso_m3u_mhc_norm        = mk("mhc_norm_f16_m3u");
        s->pso_m3u_mhc_deq         = mk("mhc_deq_q8_f16_m3u");
        s->pso_m3u_mhc_act         = mk("mhc_down_act_f16_m3u");
        s->pso_m3u_mhc_up          = mk("m4_hc_up_mix_q8_f16_m3u");
        const char *m3u_shf_env    = getenv("Q4H_M3U_SHEXP_FUSE");
        if (!m3u_shf_env || atoi(m3u_shf_env) != 0)
            s->pso_m3u_shexp_swiglu = mk("shexp_swiglu_f16_m3u");
        s->pso_m3u_mtp_eh_f16      = mk("mtp_fill_eh_in_f16_m3u");
        if (s->pso_m3u_gdn_prep && s->pso_m3u_gdn_pipe12)
            printf("[q4h_m4] M3 Ultra pipelined-12 FP32-state GDN recurrence on (Q4H_M3U_GDN_PIPE=1)\n");
        else if (s->pso_m3u_gdn_prep && s->pso_m3u_gdn_c8)
            printf("[q4h_m4] M3 Ultra register-resident C=8 GDN recurrence on (Q4H_M3U_OPT=1)\n");
        if (s->pso_m3u_mhc_up && s->pso_m3u_mhc_act)
            printf("[q4h_m4] M3 Ultra FP16+MPS mHC mix on (Q4H_M3U_MPS=1)\n");
    }
    if (s->m3u_opt && !s->has_nax) {
        // M3 Ultra / M1: Q read from device (M1 uses t6_q1_s0 for FP16 dense: +26% faster on Apple7!).
        NSString *qsa_m3u_name = (s->kv_fmt == Q4H_KV_KV8) ? @"qsa_attend_prefill_m3u_kv8"
                               : (s->kv_fmt == Q4H_KV_K8)  ? @"qsa_attend_prefill_m3u_k8"
                               : s->is_m1_mac              ? @"qsa_attend_prefill_m3u_t6_q1_s0"
                                                           : @"qsa_attend_prefill_m3u_t4_q1_s0";
        if (id<MTLFunction> fn = [lib newFunctionWithName:qsa_m3u_name]) {
            NSError *e = nil;
            s->pso_m3u_qsa_pre = [eng->dev newComputePipelineStateWithFunction:fn error:&e];
        }
        if (!s->pso_m3u_qsa_pre) fprintf(stderr, "[q4h_m4] WARN: M3 Ultra QSA prefill kernel unavailable, using shared kernel\n");
    }
    const char *split = getenv("Q4H_QSA_SPLIT");
    if (!eng->qsa_buf_splitk_o)
        eng->qsa_buf_splitk_o  = [eng->dev newBufferWithLength:(size_t)8 * 16 * 8 * 256 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!eng->qsa_buf_splitk_ml)
        eng->qsa_buf_splitk_ml = [eng->dev newBufferWithLength:(size_t)8 * 16 * 8 * 2 * sizeof(float)   options:MTLResourceStorageModeShared];
    if ((!split || atoi(split) != 0) && eng->qsa_buf_splitk_o && eng->qsa_buf_splitk_ml) {
        s->pso_gate_split_part = mk_kv("qsa_gate_split_part", "qsa_gate_split_part");
        if (s->kv_fmt == Q4H_KV_FP16 && option("Q4H_QSA_NAX_DECODE", 1) == 1 && s->has_nax &&
            eng->dev.maxThreadgroupMemoryLength >= s->qsa_split_bytes) {
            auto pso = mk("qsa_gate_split_nax");
            if (pso.threadExecutionWidth == 32 && pso.maxTotalThreadsPerThreadgroup >= 64 &&
                pso.staticThreadgroupMemoryLength + s->qsa_split_bytes <= eng->dev.maxThreadgroupMemoryLength)
                s->pso_gate_split_nax = pso;
        }
        const char *one = getenv("Q4H_QSA_ONE");
        if (one && atoi(one) != 0) {
            s->pso_gate_split_one = mk_kv("qsa_gate_split_one", "qsa_gate_split_one");
            if (s->pso_gate_split_one.maxTotalThreadsPerThreadgroup < 256) s->pso_gate_split_one = nil;
        }
        s->pso_gate_split_reduce = mk("qsa_gate_split_reduce");
    }
    // M5 Max port (Dec 2026): the same top-512 block-4 sparse QSA on NAX GPUs, Q4H_NAX_QSA_SPARSE=1.
    {
        const char *nax_sp_env = getenv("Q4H_NAX_QSA_SPARSE");
        const bool nax_sp_default = s->nax_resident_opt || s->ios_a19_nax_opt;   // M5/M6 resident & A19 Pro iOS
        s->nax_qsa_sparse = s->has_nax && (nax_sp_env ? atoi(nax_sp_env) != 0 : nax_sp_default);
        if (!nax_sp_env) nax_sp_env = "1";
        if (const char *ip = getenv("Q4H_NAX_QSA_SPARSE_PROMPT")) s->nax_qsa_idx_min_prompt = atoi(ip);
        if (const char *mn = getenv("Q4H_NAX_QSA_SPARSE_MIN")) s->nax_qsa_sparse_min_blk = (uint32_t)atoi(mn) / 4u;
        s->nax_qsa_sparse_mode = s->nax_qsa_sparse ? atoi(nax_sp_env) : 3; // debug: 1 = both, 2 = prefill only, 3 = both, 4 = decode only, 8 = index only
        if (s->nax_qsa_sparse_mode == 1) s->nax_qsa_sparse_mode = 3; else if (s->nax_qsa_sparse_mode == 2) s->nax_qsa_sparse_mode = 1; else if (s->nax_qsa_sparse_mode == 4) s->nax_qsa_sparse_mode = 2; else if (s->nax_qsa_sparse_mode == 8) s->nax_qsa_sparse_mode = 0;
    }
    if ((s->m3u_opt && !s->has_nax) || s->nax_qsa_sparse) {   // FP16, K8 and KV8!
        const char *m3u_sp_env = getenv("Q4H_M3U_QSA_SPARSE");
        if ((s->nax_qsa_sparse || !m3u_sp_env || atoi(m3u_sp_env) != 0) && s->pso_gate_split_reduce) {
            const char *so = getenv("Q4H_QSA_SORTED");   // block lists in a fixed order: repeatable output
            const bool sel_sorted = (so ? atoi(so) != 0 : (s->resident_decode_opt || s->ios_decode_opt)) && s->max_ctx <= 131072;
            printf("[q4h_m4] sparse attention block order: %s (max_ctx %d)\n", sel_sorted ? "sorted" : "as found", (int)s->max_ctx);
            s->pso_m3u_idx_pool       = mk("qsa_index_pool");
            s->pso_m3u_idx_qbatch     = mk("qsa_index_query_batch_m3u");
            s->pso_m3u_idx_scores_pf  = mk("qsa_index_scores_blk4_m3u");
            s->pso_m3u_idx_sel_pf     = mk(sel_sorted ? "qsa_index_select_pf_sorted" : "qsa_index_select_pf_m3u");
            s->pso_m3u_idx_scores_dec = mk("qsa_index_scores_dec_m3u");
            s->pso_m3u_idx_sel_dec    = mk(sel_sorted ? "qsa_index_select_dec_sorted" : "qsa_index_select_dec_m3u");
            s->pso_m3u_qsa_sparse_pf  = mk_kv("qsa_attend_sparse_prefill_m3u", "qsa_attend_sparse_prefill_m3u");
            if (s->has_nax && s->nax_qsa_sparse) {
                const char *qt = getenv("Q4H_NAX_QSA_TENSOR");
                if (!qt || atoi(qt) != 0) {
                    s->pso_nax_qsa_sparse_pf = mk_kv("qsa_attend_sparse_prefill_nax", "qsa_attend_sparse_prefill_nax");
                    if (s->pso_nax_qsa_sparse_pf && s->pso_nax_qsa_sparse_pf.maxTotalThreadsPerThreadgroup < 256)
                        s->pso_nax_qsa_sparse_pf = nil;
                    printf("[q4h_m4] NAX tensor sparse prefill attend %s\n", s->pso_nax_qsa_sparse_pf ? "on" : "unavailable");
                }
            }
            s->pso_m3u_qsa_sparse_dec = mk_kv("qsa_gate_split_indexed_batch_m3u", "qsa_gate_split_indexed_batch");
        }
    }
    s->pso_argmax_s1          = mk("argmax_f32_s1");
    s->pso_argmax_s2          = mk("argmax_f32_s2");
    s->pso_smp = mk("q4_sample_kernel"); s->pso_smp_cands = mk("q4_sample_cands");
    s->pso_h1_exact_all = mk("h1_exact_all"); s->pso_h1_exact_all_q6k = mk("h1_exact_all_q6k");
    {
        const char *h1 = getenv("Q4H_HEAD1B");
        // Enabled on resident Macs, 12 GB+ iOS NAX (A19/A20 Duo @ 4,416 MiB SLRU), and 8 GB iOS A17/A18 (@ 1,920 MiB SLRU):
        // cuts HeadWall 4-5x (30 -> 6.4 ms on A17 Pro) when paired with -128 MiB compensated SLRU.
        s->head1b_want = h1 ? atoi(h1) != 0 : (s->resident_decode_opt || s->ios_decode_opt);
        if (s->head1b_want) {
            s->pso_h1_rotate = mk("h1_rotate"); s->pso_h1_exact = mk("h1_exact"); s->pso_h1_exact_q6k = mk("h1_exact_q6k");
            s->pso_h1_best = mk("h1_best"); s->pso_h1_best_draft = mk("h1_best_draft");
            if (s->dec_h1_fast > 0) {
                s->pso_h1_rotate_fast       = mk("h1_rotate_fast");
                s->pso_h1_exact_t1_256      = mk("h1_exact_t1_256");
                s->pso_h1_exact_t1_256_q6k  = mk("h1_exact_t1_256_q6k");
                s->pso_h1_best_fast         = mk("h1_best_fast");
                s->pso_mtp_step_prep_h1_256 = mk("mtp_step_prep_gpu_h1_256_kernel");
            }
            if (s->dec_h1_scan256 > 0) {
                s->pso_h1_scan_1_tg256 = mk("h1_scan_1_tg256");
            }
            for (int t = 1; t <= 8; ++t) s->pso_h1_scan[t] = mk([NSString stringWithFormat:@"h1_scan_%d", t].UTF8String);
        }
    }
    s->pso_mv_tN_q5k          = mk("dense_mv_q5_K_tN");
    s->pso_mv_q40_soa_t1      = mk("dense_mv_q4_0_soa_t1");
    s->pso_mv_q40_soa_t1_am   = mk("dense_mv_q4_0_soa_t1_am");
    s->pso_mv_f16_t4          = mk("dense_mv_f16_t4");
    s->pso_gdn_commit         = mk("gdn_commit_prefix_kernel");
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
    s->gguf_mmap_ptr  = ::mmap(nullptr, s->gguf_mmap_size, PROT_READ, MAP_SHARED, s->gguf_mmap_fd, 0);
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
            s->mtp_mmap_ptr  = ::mmap(nullptr, s->mtp_mmap_size, PROT_READ, MAP_SHARED, s->mtp_mmap_fd, 0);
            if (s->mtp_mmap_ptr == MAP_FAILED) s->mtp_mmap_ptr = nullptr;
        }
    }

    m4_bind_mtp_experts(eng, s);
    if (!m4_bind_mmap_direct_experts(eng, s)) {
        q4h_m4_free(eng);
        return false;
    }
    if (g_q4h_init_cancel.load(std::memory_order_relaxed)) {
        q4h_m4_free(eng);
        return false;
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

    // Check all optional tensors before adding any views. Fall back to
    // dense proposals on unsupported devices, files and context sizes.
    const char *sparse = getenv("Q4H_MTP_SPARSE");
    const bool m3u_mtp_sparse = s->m3u_opt && !s->has_nax &&
                                (!sparse || atoi(sparse) != 0) &&
                                s->pso_gate_split_part && s->pso_gate_split_reduce &&
                                s->pso_mv_t1[Q4_TYPE_BF16] && s->pso_mm64x32[Q4_TYPE_BF16] && s->max_ctx <= 65536;
    // M5 Max (wide NAX, resident): the drafter's attention is otherwise dense over the whole context, 12 us per
    // draft step at short context and 388 us after a 64K prompt (7 steps per cycle). Q4H_MTP_SPARSE=0 disables.
    const bool nax_wide_mtp_sparse = s->nax_resident_opt &&
                                     (!sparse || atoi(sparse) != 0) &&
                                     s->pso_gate_split_part && s->pso_gate_split_reduce && s->pso_mv_t1[Q4_TYPE_BF16] &&
                                     s->pso_mm_nax[Q4_TYPE_BF16] && s->pso_mm64x32[Q4_TYPE_BF16] && s->max_ctx <= 65536;
    if (m3u_mtp_sparse || nax_wide_mtp_sparse || (sparse && !strcmp(sparse, "1") && s->duo_long && s->has_nax &&
        s->pso_gate_split_part && s->pso_gate_split_reduce && s->pso_mv_t1[Q4_TYPE_BF16] &&
        s->pso_mm_nax[Q4_TYPE_BF16] && s->pso_mm64x32[Q4_TYPE_BF16] && s->max_ctx <= 65536)) {
        auto &idx = s->draft_index;
        const auto &weights = eng->mtp_tensors.empty() || !s->mtp_mmap_ptr ? eng->gguf_tensors : eng->mtp_tensors;
        const std::string p = "blk.40.indexer.";
        auto matches = [&](const char *key, uint32_t type, std::vector<int64_t> shape) {
            auto it = weights.find(p + key);
            if (it == weights.end() || it->second.type != type || it->second.dims != shape) return false;
            const size_t length = &weights == &eng->mtp_tensors ? s->mtp_mmap_size : s->gguf_mmap_size;
            const size_t bytes = q4_row_size(type, shape[0]) * (shape.size() == 1 ? 1 : shape[1]);
            return it->second.file_off <= length && bytes <= length - it->second.file_off;
        };
        if (matches("q_proj.weight", Q4_TYPE_BF16, {Q4_D, 512}) &&
            matches("k_proj.weight", Q4_TYPE_BF16, {Q4_D, 128}) &&
            matches("q_norm.weight", Q4_TYPE_F32, {128}) && matches("k_norm.weight", Q4_TYPE_F32, {128})) {
            idx.pool = mk("qsa_index_pool");
            idx.normalize = mk("qsa_index_query");
            idx.score = mk("qsa_index_scores");
            idx.select = mk("qsa_index_select");
            idx.attend = mk_kv("qsa_gate_split_indexed", "qsa_gate_split_indexed");
            if (idx.pool.maxTotalThreadsPerThreadgroup >= 128 && idx.normalize.maxTotalThreadsPerThreadgroup >= 128 &&
                idx.score.threadExecutionWidth == 32 && idx.pool.threadExecutionWidth == 32 &&
                idx.normalize.threadExecutionWidth == 32 && idx.select.maxTotalThreadsPerThreadgroup >= 256 &&
                idx.attend.threadExecutionWidth == 32 && idx.attend.maxTotalThreadsPerThreadgroup >= 256) {
                auto alloc = [&](size_t len) { return m4_alloc_reclaimable_buf(eng->dev, len); };
                idx.raw = alloc(size_t(s->max_ctx) * 128 * sizeof(float));
                idx.pooled = alloc((s->max_ctx / 4) * 128 * sizeof(uint16_t));
                idx.scores = alloc((((s->max_ctx / 4) + 3u) & ~3u) * sizeof(uint32_t));
                idx.query_f32 = alloc(512 * sizeof(float));
                idx.query_f16 = alloc(512 * sizeof(uint16_t));
                idx.blocks = alloc(513 * sizeof(uint32_t));
                idx.scratch_row = alloc(128 * sizeof(float));
                if (idx.raw && idx.pooled && idx.scores && idx.query_f32 && idx.query_f16 && idx.blocks && idx.scratch_row) {
                    add_tensor(p + "q_proj.weight", true, idx.query);
                    add_tensor(p + "k_proj.weight", true, idx.key);
                    add_tensor(p + "q_norm.weight", true, idx.qn);
                    add_tensor(p + "k_norm.weight", true, idx.kn);
                } else idx = {};
            }
        }
    }
    // M3 Ultra / M1 Native Qwen4 QSA Top-512 Block-4 Sparse Attention across all 10 trunk QSA layers (FP16, K8, KV8)!
    if (((s->m3u_opt && !s->has_nax) || s->nax_qsa_sparse) &&
        s->pso_m3u_idx_pool && s->pso_m3u_idx_qbatch && s->pso_m3u_idx_scores_pf &&
        s->pso_m3u_idx_sel_pf && s->pso_m3u_idx_scores_dec && s->pso_m3u_idx_sel_dec &&
        (s->pso_m3u_qsa_sparse_pf || s->pso_nax_qsa_sparse_pf) && s->pso_m3u_qsa_sparse_dec) {
        bool all_ok = true;
        int qi = 0;
        for (int il = 3; il < 40; il += 4, ++qi) {
            std::string ip = "blk." + std::to_string(il) + ".indexer.";
            auto &ix = s->m3u_qsa_idx[qi];
            all_ok &= add_tensor(ip + "q_proj.weight", false, ix.q_proj);
            all_ok &= add_tensor(ip + "k_proj.weight", false, ix.k_proj);
            all_ok &= add_tensor(ip + "q_norm.weight", false, ix.q_norm);
            all_ok &= add_tensor(ip + "k_norm.weight", false, ix.k_norm);
        }
        if (all_ok) {
            for (int qi2 = 0; qi2 < 10; ++qi2) {
                auto &ix = s->m3u_qsa_idx[qi2];
                ix.raw    = m4_alloc_reclaimable_buf(eng->dev, (size_t)s->max_ctx * 128u * sizeof(float));
                ix.pooled = m4_alloc_reclaimable_buf(eng->dev, (size_t)(s->max_ctx / 4) * 128u * sizeof(uint16_t));
                if (!ix.raw || !ix.pooled) { all_ok = false; break; }
            }
            s->buf_m3u_dec_scores = [eng->dev newBufferWithLength:(size_t)8 * (size_t)(((s->max_ctx / 4) + 3u) & ~3u) * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
            s->buf_m3u_dec_blocks = [eng->dev newBufferWithLength:(size_t)8 * 513u * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
            if (all_ok && s->buf_m3u_dec_scores && s->buf_m3u_dec_blocks) {
                s->m3u_qsa_sparse = true;
                printf("[q4h_m4] %s QSA top-512 block-4 sparse attention on (10L, max_ctx=%d)\n", s->nax_qsa_sparse ? "NAX" : "M3 Ultra", s->max_ctx);
            }
        }
    }
    int gdn_i = 0, qsa_i = 0;
    for (int il = 0; il < Q4_N_LAYER; il++) {
        auto &L = s->layers[il];
        bool from_mtp = (il == 40);
        bool is_qsa = (il % 4 == 3) || (il == 40);
        bool on_ane = (!from_mtp) && ((ane_layer_mask & (1ULL << il)) != 0);
        L.is_qsa = is_qsa;
        std::string p = "blk." + std::to_string(il) + ".";
        bool ok = true;
        if (!is_qsa) {
            L.gdn_idx = gdn_i++;
            if (!on_ane) {
                ok &= add_tensor(p + "attn_qkv_gate.weight",  from_mtp, L.attn_qkv_gate);
                ok &= add_tensor(p + "ssm_beta_alpha.weight", from_mtp, L.ssm_beta_alpha);
                ok &= add_tensor(p + "ssm_conv1d.weight",     from_mtp, L.ssm_conv1d);
                ok &= add_tensor(p + "ssm_a",                 from_mtp, L.ssm_a);
                ok &= add_tensor(p + "ssm_dt.bias",           from_mtp, L.ssm_dt);
                ok &= add_tensor(p + "ssm_norm.weight",       from_mtp, L.ssm_norm);
                ok &= add_tensor(p + "ssm_out.weight",        from_mtp, L.ssm_out);
            }
        } else {
            L.qsa_idx = qsa_i++;
            if (!on_ane) {
                ok &= add_tensor(p + "attn_q.weight",         from_mtp, L.attn_q);
                ok &= add_tensor(p + "attn_k.weight",         from_mtp, L.attn_k);
                ok &= add_tensor(p + "attn_v.weight",         from_mtp, L.attn_v);
                ok &= add_tensor(p + "attn_q_norm.weight",    from_mtp, L.attn_q_norm);
                ok &= add_tensor(p + "attn_k_norm.weight",    from_mtp, L.attn_k_norm);
                ok &= add_tensor(p + "attn_output.weight",    from_mtp, L.attn_output);
            }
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

    // 3. Allocate GDN states & QSA KV caches ONLY for GPU layers (skip ANE layers -> 0 duplicate RAM!)
    int n_gpu_gdn = 0, n_gpu_qsa = 0;
    for (int il = 0; il < Q4_N_LAYER; il++) {
        const auto &L = s->layers[il];
        bool on_ane = (il < 40) && ((ane_layer_mask & (1ULL << il)) != 0);
        if (on_ane) continue;
        if (!L.is_qsa) {
            int g = L.gdn_idx;
            s->gdn_conv_state[g]   = [eng->dev newBufferWithLength:8192 * 3 * sizeof(float) options:MTLResourceStorageModeShared];
            s->gdn_conv_bak[g]     = [eng->dev newBufferWithLength:8192 * 3 * sizeof(float) options:MTLResourceStorageModeShared];
            s->gdn_qkv_saved[g]    = [eng->dev newBufferWithLength:M4_MAX_VERIFY_T * 8192 * sizeof(float) options:MTLResourceStorageModeShared];
            s->gdn_rec_state[0][g] = [eng->dev newBufferWithLength:32 * 128 * 128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            s->gdn_rec_state[1][g] = [eng->dev newBufferWithLength:32 * 128 * 128 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            s->gdn_step_kvbg[g]    = [eng->dev newBufferWithLength:M4_MAX_VERIFY_T * 32 * 258 * sizeof(float) options:MTLResourceStorageModeShared];
            n_gpu_gdn++;
        } else {
            int q = L.qsa_idx;
            // Lazy demand-paged anonymous mmap: 0 MB wired for untouched positions up to max_ctx!
            const size_t k_eb = m4_kv_k_elem_bytes(s->kv_fmt);
            const size_t v_eb = m4_kv_v_elem_bytes(s->kv_fmt);
            s->qsa_k[q] = m4_alloc_reclaimable_buf(eng->dev, (size_t)s->max_ctx * 2 * 256 * k_eb);
            s->qsa_v[q] = m4_alloc_reclaimable_buf(eng->dev, (size_t)s->max_ctx * 2 * 256 * v_eb);
            if (m4_kv_has_ks(s->kv_fmt))
                s->qsa_ks[q] = m4_alloc_reclaimable_buf(eng->dev, (size_t)s->max_ctx * 2 * sizeof(float));
            if (m4_kv_has_vs(s->kv_fmt))
                s->qsa_vs[q] = m4_alloc_reclaimable_buf(eng->dev, (size_t)s->max_ctx * 2 * sizeof(float));
            n_gpu_qsa++;
        }
    }

    s->buf_dummy_ane = [eng->dev newBufferWithLength:(size_t)Q4_D * M4_MAX_T * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    s->buf_qkvz      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 12288 * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_ba        = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 64    * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_conv_out  = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 8192  * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_gdn_out   = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 4096  * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_q_full    = s->buf_qkvz;
    s->buf_k_in      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_v_in      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_q_fp16    = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 4096  * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    s->buf_q_gate    = s->buf_conv_out;
    s->buf_attn_out  = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 2048  * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_sh_g      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_sh_u      = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_sh_act    = [eng->dev newBufferWithLength:(size_t)M4_MAX_T * 512   * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_sh_out    = s->buf_attn_out;
    s->buf_head_f16  = [eng->dev newBufferWithLength:(size_t)Q4_D * M4_MAX_VERIFY_T * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    s->buf_head_f32  = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * Q4_D * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_logits    = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * M4_FULL_VOCAB * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_am_val     = [eng->dev newBufferWithLength:std::max<size_t>((size_t)M4_MAX_VERIFY_T * 256, 4096) * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_am_idx     = [eng->dev newBufferWithLength:std::max<size_t>((size_t)M4_MAX_VERIFY_T * 256, 2048) * sizeof(int32_t) options:MTLResourceStorageModeShared];
    s->buf_am_out     = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * sizeof(int32_t) options:MTLResourceStorageModeShared];
    s->buf_ple_gated  = s->buf_qkvz;
    s->buf_ple_normed = s->buf_conv_out;
    s->buf_ple_hist   = [eng->dev newBufferWithLength:(size_t)9  * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_ple_snap   = [eng->dev newBufferWithLength:(size_t)(9 + M4_MAX_VERIFY_T) * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    s->buf_moe_ind_gu = [eng->dev newBufferWithLength:16 options:MTLResourceStorageModePrivate];
    s->buf_moe_ind_dn = [eng->dev newBufferWithLength:16 options:MTLResourceStorageModePrivate];
    s->buf_mtp_batch_toks    = [eng->dev newBufferWithLength:M4_MAX_VERIFY_T * sizeof(int32_t) options:MTLResourceStorageModeShared];
    s->buf_mtp_batch_margins = [eng->dev newBufferWithLength:M4_MAX_VERIFY_T * sizeof(float)   options:MTLResourceStorageModeShared];
    if (s->gguf_mmap_ptr && eng->tok_embd_info.file_off < s->gguf_mmap_size) {
        const size_t pg = 16384;
        size_t n_vocab = (eng->tok_embd_info.dims.size() >= 2) ? (size_t)eng->tok_embd_info.dims[1] : (size_t)M4_FULL_VOCAB;
        size_t raw_off = (size_t)eng->tok_embd_info.file_off;
        size_t raw_len = n_vocab * Q4_D * sizeof(uint16_t);
        size_t p0 = raw_off & ~(pg - 1);
        size_t p1 = std::min(s->gguf_mmap_size, (raw_off + raw_len + pg - 1) & ~(pg - 1));
        if (p1 > p0) {
            s->buf_tok_embd_bf16 = [eng->dev newBufferWithBytesNoCopy:(uint8_t *)s->gguf_mmap_ptr + p0
                                                              length:(p1 - p0)
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil];
            s->tok_embd_buf_off = raw_off - p0;
        }
    }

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

    // Build/mmap 0-MB dirty RAM 128B-aligned SoA Q4_0 73K MTP Draft Head (81.0 MiB on disk, ~0.77 ms/draft!)
    if (s->lm_head.type == Q4_TYPE_Q5_K && s->lm_head.K == Q4_D && s->lm_head.N >= M4_DRAFT_VOCAB && s->pso_mv_q40_soa_t1) {
        const uint32_t Vd = M4_DRAFT_VOCAB;
        const size_t expected_sz = (size_t)Vd * 1152ULL;
        std::string gdir = eng->gguf_path;
        size_t sl = gdir.find_last_of('/');
        std::string cache_path = (sl != std::string::npos ? gdir.substr(0, sl + 1) : "") + "draft_head_q4_0_73k.bin";
        struct stat dst{};
        bool need_build = (::stat(cache_path.c_str(), &dst) != 0 || (size_t)dst.st_size != expected_sz);
        if (!need_build) {
            // Sanity-check against all-zero corrupt files (e.g., exFAT fskit MAP_SHARED flush drop).
            int cfd = ::open(cache_path.c_str(), O_RDONLY);
            if (cfd >= 0) {
                uint8_t chk[4096];
                ssize_t nr = ::pread(cfd, chk, sizeof(chk), 0);
                ::close(cfd);
                bool any_nz = false;
                for (ssize_t i = 0; i < nr; i++) { if (chk[i] != 0) { any_nz = true; break; } }
                if (nr != (ssize_t)sizeof(chk) || !any_nz) need_build = true;
            } else {
                need_build = true;
            }
        }
        const char *ncm_env = getenv("Q4H_NO_CACHE_MUTATIONS");
        const bool no_cache_mut = (ncm_env && atoi(ncm_env) != 0);
        if (need_build) {
            double tq0 = CFAbsoluteTimeGetCurrent();
            std::string tmp_path = cache_path + ".tmp";
            const size_t map_len = (expected_sz + 16383ULL) & ~16383ULL;
            uint8_t *out_base = (uint8_t *)::calloc(1, no_cache_mut ? map_len : expected_sz);
            if (out_base) {
                const uint8_t *src_q5k = (const uint8_t *)s->dense_bufs[s->lm_head.buf_idx].contents + s->lm_head.off;
                const size_t q5k_row_b = q4_row_size(Q4_TYPE_Q5_K, Q4_D); // 8 * 176 = 1408 B
                dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t wid) {
                    const uint32_t r0 = (uint32_t)((wid * Vd) / 8);
                    const uint32_t r1 = (uint32_t)(((wid + 1) * Vd) / 8);
                    for (uint32_t row = r0; row < r1; row++) {
                        const uint8_t *rp = src_q5k + (size_t)row * q5k_row_b;
                        uint8_t *dst_row = out_base + (size_t)row * 1152ULL;
                        __fp16  *dst_d   = (__fp16 *)dst_row;
                        uint8_t *dst_q   = dst_row + 128;
                        for (int ib = 0; ib < 8; ib++) {
                            const uint8_t *blk = rp + (size_t)ib * 176;
                            float d    = (float)(*(const __fp16 *)(blk + 0));
                            float dmin = (float)(*(const __fp16 *)(blk + 2));
                            const uint8_t *sc = blk + 4;
                            const uint8_t *qh = blk + 16;
                            const uint8_t *qs = blk + 48;
                            for (int j = 0; j < 8; j++) {
                                uint8_t s_u, m_u;
                                if (j < 4) {
                                    s_u = sc[j] & 63u;
                                    m_u = sc[j + 4] & 63u;
                                } else {
                                    s_u = (uint8_t)((sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4));
                                    m_u = (uint8_t)((sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4));
                                }
                                float ds = d * (float)s_u;
                                float ms = dmin * (float)m_u;
                                const uint8_t *ql = qs + 32 * (j >> 1);
                                const uint8_t hm = (uint8_t)(1u << j);
                                const bool hi_nib = ((j & 1) != 0);
                                float vals[32];
                                float amax = 0.0f, max_v = 0.0f;
                                for (int l = 0; l < 32; l++) {
                                    int qv = (hi_nib ? (ql[l] >> 4) : (ql[l] & 0xFu)) + ((qh[l] & hm) ? 16 : 0);
                                    float v = ds * (float)qv - ms;
                                    vals[l] = v;
                                    float av = fabsf(v);
                                    if (av > amax) { amax = av; max_v = v; }
                                }
                                float qd = max_v / -8.0f;
                                float id = (qd != 0.0f) ? (1.0f / qd) : 0.0f;
                                int b_idx = ib * 8 + j;
                                dst_d[b_idx] = (__fp16)qd;
                                uint8_t *qb = dst_q + b_idx * 16;
                                for (int k = 0; k < 16; k++) {
                                    int q0 = (int)(vals[k]      * id + 8.5f);
                                    int q1 = (int)(vals[k + 16] * id + 8.5f);
                                    q0 = std::max(0, std::min(15, q0));
                                    q1 = std::max(0, std::min(15, q1));
                                    qb[k] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
                                }
                            }
                        }
                    }
                });
                if (no_cache_mut) {
                    id<MTLBuffer> db = [eng->dev newBufferWithBytes:out_base length:map_len options:MTLResourceStorageModeShared];
                    ::free(out_base);
                    if (db) {
                        s->buf_draft_q40   = db;
                        s->draft_q40_vocab = Vd;
                        printf("[q4h_m4] Built in-memory SoA Q4_0 73K draft head (%.1f MiB, Q4H_NO_CACHE_MUTATIONS=1; no disk write) in %.2fs\n",
                               expected_sz / (1024.0 * 1024.0), CFAbsoluteTimeGetCurrent() - tq0);
                        fflush(stdout);
                    }
                } else {
                    int wfd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                    bool ok = (wfd >= 0);
                    if (ok) {
                        size_t off = 0;
                        while (off < expected_sz) {
                            size_t chunk = std::min<size_t>(4ULL * 1024ULL * 1024ULL, expected_sz - off);
                            ssize_t nw = ::write(wfd, out_base + off, chunk);
                            if (nw <= 0) { ok = false; break; }
                            off += (size_t)nw;
                        }
                        if (ok) ::fsync(wfd);
                        ::close(wfd);
                    }
                    ::free(out_base);
                    if (ok) {
                        ::rename(tmp_path.c_str(), cache_path.c_str());
                        printf("[q4h_m4] Built 0-MB mmap SoA Q4_0 73K draft head (%.1f MiB) in %.2fs\n",
                               expected_sz / (1024.0 * 1024.0), CFAbsoluteTimeGetCurrent() - tq0);
                        fflush(stdout);
                    }
                }
            }
        }
        int rfd = s->buf_draft_q40 ? -1 : ::open(cache_path.c_str(), O_RDONLY);
        if (rfd >= 0) {
            size_t map_len = (expected_sz + 16383ULL) & ~16383ULL;
            void *rp = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, rfd, 0);
            if (rp != MAP_FAILED) {
                id<MTLBuffer> db = [eng->dev newBufferWithBytesNoCopy:rp length:map_len options:MTLResourceStorageModeShared deallocator:nil];
                if (db) {
                    s->draft_q40_fd    = rfd;
                    s->draft_q40_ptr   = rp;
                    s->draft_q40_size  = map_len;
                    s->buf_draft_q40   = db;
                    s->draft_q40_vocab = Vd;
                } else {
                    ::munmap(rp, map_len); ::close(rfd);
                }
            } else {
                ::close(rfd);
            }
        }
    }

    q4h_m4_reset(eng);
    m4_warm_dense_mmap(eng, s);
    m4_build_head1b(eng, s, s->head1b_want);
#ifdef Q4H_TEST_VERIFY_TILES
    if (const auto *test = getenv("Q4H_TEST_VERIFY_TILES");
        test && (!strcmp(test, "1") || !strcmp(test, "2")) && !m4_test_verify_tiles(eng, s, test[0] == '2')) {
        fprintf(stderr, "[verify_tiles] FAILED\n");
        q4h_m4_free(eng);
        return false;
    }
#endif
    // M3 Ultra persistent MTLResidencySet attached to eng->queue: keeps all resident weights/KV/experts
    // permanently wired in the GPU MMU so Cycle 1 after prefill has ZERO 27-42 ms IOGPU wiring stall!
#if !TARGET_OS_IPHONE
    if (s->m3u_opt && eng->all_experts_resident) {
        const char *res_env = getenv("Q4H_M3U_RESIDENCY");
        // Wiring 13.3 GiB into a persistent MTLResidencySet hits the GPU wired limit on 24-32 GB Macs
        // (causing 20 tok/s decode thrashing on 24 GB M4 Pro vs 130-137 tok/s without it); default ON only at >= 36 GB.
        const bool default_res = [NSProcessInfo processInfo].physicalMemory >= (36ULL << 30);
        if (res_env ? (atoi(res_env) != 0) : default_res) {
            if (@available(macOS 15.0, *)) {
                if ([eng->dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) {
                    double tr0 = CFAbsoluteTimeGetCurrent();
                    MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
                    desc.label = @"Q4 M3U persistent model";
                    desc.initialCapacity = s->dense_bufs.size() + 160;
                    NSError *err = nil;
                    id<MTLResidencySet> set = [eng->dev newResidencySetWithDescriptor:desc error:&err];
                    if (set) {
                        auto add_b = [&](id<MTLBuffer> b) {
                            if (b && b.length > 0 && ![set containsAllocation:b]) [set addAllocation:b];
                        };
                        for (id<MTLBuffer> db : s->dense_bufs) add_b(db);
                        for (int il = 0; il < Q4_N_LAYER; ++il) add_b(s->mmap_experts[il].buf);
                        add_b(eng->buf_slru);
                        add_b(s->mtp_experts);
                        add_b(eng->buf_mtp_slru);
                        add_b(s->buf_draft_q40);
                        add_b(eng->buf_small);
                        add_b(s->buf_tok_embd_bf16);
                        for (int q = 0; q < M4_N_QSA; ++q) {
                            add_b(s->qsa_k[q]); add_b(s->qsa_v[q]);
                            add_b(s->qsa_ks[q]); add_b(s->qsa_vs[q]);
                        }
                        for (int g = 0; g < M4_N_GDN; ++g) {
                            add_b(s->gdn_rec_state[0][g]); add_b(s->gdn_rec_state[1][g]);
                            add_b(s->gdn_conv_state[g]);   add_b(s->gdn_conv_bak[g]);
                            add_b(s->gdn_step_kvbg[g]);    add_b(s->gdn_qkv_saved[g]);
                        }
                        for (int qi = 0; qi < 10; ++qi) {
                            add_b(s->m3u_qsa_idx[qi].pooled);
                            add_b(s->m3u_qsa_idx[qi].raw);
                        }
                        add_b(s->draft_index.pooled);
                        add_b(s->draft_index.raw);
                        add_b(s->draft_index.scores);
                        add_b(s->draft_index.blocks);
                        add_b(s->buf_m3u_dec_scores);
                        add_b(s->buf_m3u_dec_blocks);
                        add_b(eng->qsa_buf_splitk_o);
                        add_b(eng->qsa_buf_splitk_ml);
                        add_b(eng->buf_cur_f16);
                        add_b(eng->buf_moe_act);
                        add_b(eng->buf_moe_out);
                        add_b(eng->buf_moe_down_tmp);
                        add_b(s->buf_logits);
                        add_b(s->buf_am_idx);
                        add_b(s->buf_am_val);
                        add_b(s->buf_mtp_batch_toks);
                        add_b(s->buf_mtp_batch_margins);
                        [set commit];
                        [set requestResidency];
                        [eng->queue addResidencySet:set];
                        s->m3u_residency_set = set;
                        printf("[q4h_m4] M3U persistent residency set: %lu bufs, %.1f GiB wired in %.1f ms\n",
                               (unsigned long)set.allocationCount,
                               (double)set.allocatedSize / (1024.0 * 1024.0 * 1024.0),
                               (CFAbsoluteTimeGetCurrent() - tr0) * 1000.0);
                    }
                }
            }
        }
    }
#endif
    // 1-CB GPU IOMMU page-table pre-wire for persistent buffers so first prompt has ZERO cold L00 stall!
    @autoreleasepool {
        id<MTLCommandBuffer> wcb = q4h_new_cb(eng->queue);
        id<MTLBlitCommandEncoder> blit = [wcb blitCommandEncoder];
        if (eng->buf_small && eng->buf_small.length >= 4) {
            [blit copyFromBuffer:eng->buf_small sourceOffset:0 toBuffer:s->buf_dummy_ane destinationOffset:0 size:4];
        }
        for (int g = 0; g < M4_N_GDN; g++) {
            if (!s->gdn_rec_state[0][g]) continue;
            [blit copyFromBuffer:s->gdn_rec_state[0][g] sourceOffset:0 toBuffer:s->buf_dummy_ane destinationOffset:0 size:4];
            [blit copyFromBuffer:s->gdn_rec_state[1][g] sourceOffset:0 toBuffer:s->buf_dummy_ane destinationOffset:0 size:4];
        }
        for (int q = 0; q < M4_N_QSA; q++) {
            if (!s->qsa_k[q]) continue;
            [blit copyFromBuffer:s->qsa_k[q] sourceOffset:0 toBuffer:s->buf_dummy_ane destinationOffset:0 size:4];
            [blit copyFromBuffer:s->qsa_v[q] sourceOffset:0 toBuffer:s->buf_dummy_ane destinationOffset:0 size:4];
            if (s->qsa_ks[q]) [blit copyFromBuffer:s->qsa_ks[q] sourceOffset:0 toBuffer:s->buf_dummy_ane destinationOffset:0 size:4];
            if (s->qsa_vs[q]) [blit copyFromBuffer:s->qsa_vs[q] sourceOffset:0 toBuffer:s->buf_dummy_ane destinationOffset:0 size:4];
        }
        for (id<MTLBuffer> db : s->dense_bufs) {
            if (db && db.length >= 4) [blit copyFromBuffer:db sourceOffset:0 toBuffer:s->buf_dummy_ane destinationOffset:0 size:4];
        }
        if (s->buf_draft_q40 && s->buf_draft_q40.length >= 4) {
            [blit copyFromBuffer:s->buf_draft_q40 sourceOffset:0 toBuffer:s->buf_dummy_ane destinationOffset:0 size:4];
        }
        [blit endEncoding];
        [wcb commit];
        [wcb waitUntilCompleted];
    }
    double kv_mb = ((double)n_gpu_qsa * (double)s->max_ctx * (double)m4_kv_bytes_per_tok_layer(s->kv_fmt)) / (1024.0 * 1024.0);
    double gdn_mb = (n_gpu_gdn * (2 * 32 * 128 * 128 * 2 + 2 * 8192 * 3 * 4 + M4_MAX_VERIFY_T * (8192 + 32 * 258) * 4)) / (1024.0 * 1024.0);
    printf("[ANEMLL-FORGE Qwen4 M4 V15 Hybrid] Metal4 NAX=%d | gpu_gdn=%d/30 gpu_qsa=%d/11 (ane_mask=0x%llx) Ready in %.2fs: dense=%.1f MiB (%zu/%zu mmap views, %zu FC PSOs) | GDN=%.1f MiB | QSA KV=%.1f MiB (ctx=%d, fmt=%s)\n",
           (int)s->has_nax, n_gpu_gdn, n_gpu_qsa, (unsigned long long)ane_layer_mask,
           CFAbsoluteTimeGetCurrent() - t0,
           total_dense_bytes / (1024.0 * 1024.0),
           n_nocopy_views, s->dense_bufs.size(), s->mma_cache.size(), gdn_mb, kv_mb, s->max_ctx,
           m4_kv_fmt_name(s->kv_fmt));
    fflush(stdout);
    return true;
}

void q4h_m4_free(q4h_engine_t *eng) {
    if (!eng || !eng->m4_state) return;
    eng->tok_embd_mmap = nullptr;
    auto *s = (q4_m4_state *)eng->m4_state;
    m4_finish_unwaited(s);
    m4_end_decode_residency(s);
#if !TARGET_OS_IPHONE
    if (s->m3u_residency_set) {
        if (@available(macOS 15.0, *)) {
            if (eng->queue) [eng->queue removeResidencySet:s->m3u_residency_set];
            [s->m3u_residency_set endResidency];
        }
        s->m3u_residency_set = nil;
    }
#endif
    m4_join_ple(s);
    if (auto naps = eng->delayed_polls.load(std::memory_order_relaxed))
        printf("[q4h_m4] poll lead_us=%d waits=%llu\n", q4h_poll_lead_us(), naps);
    if (s->staging.projections)
        printf("[q4h_m4] aligned reads projections=%llu extra_bytes=%llu fallbacks=%llu\n",
               s->staging.projections, s->staging.extra, s->staging.fallbacks);
    if (s->decode_read_batches)
        printf("[q4h_m4] early decode reads batches=%llu elapsed=%.2f ms join=%.2f ms\n",
               s->decode_read_batches, s->decode_read_elapsed_ms, s->decode_read_wait_ms);
    if (s->prepared_windows || s->rank_seed_evictions)
        printf("[q4h_m4] seed ranked=%d prepared_windows=%d\n", s->rank_seed_evictions, s->prepared_windows);
    if (s->window_attempts)
        printf("[q4h_m4] decode windows slots=%d slices=%llu buffers=%llu declared_MB=%.2f fallbacks=%llu\n",
               s->decode_window_slots, s->window_slices, s->window_buffers, s->window_bytes / 1e6,
               s->window_attempts - s->window_slices);
    if (s->pf_surface_batches)
        printf("[q4h_m4] GDN surface batches=%d blocks=%d\n", s->pf_surface_batches, s->pf_surface_blocks);
    if (s->qsa_nax_decode_calls)
        printf("[q4h_m4] NAX split decode calls=%u token_layers=%u\n",
               s->qsa_nax_decode_calls, s->qsa_nax_decode_rows);
    if (s->qsa_norm64)
        printf("[q4h_m4] NAX norm64 mask=%u prefill_calls=%u prefill_rows=%llu verify_calls=%u verify_rows=%u\n",
               s->qsa_norm64, s->qsa_norm64_pf_calls, s->qsa_norm64_pf_rows,
               (s->qsa_norm64 & 2) ? s->qsa_nax_decode_calls : 0,
               (s->qsa_norm64 & 2) ? s->qsa_nax_decode_rows : 0);
    if (s->verify_nax_calls)
        printf("[q4h_m4] NAX verify dense calls=%u heads=%u rows=%u\n",
               s->verify_nax_calls, s->verify_nax_heads, s->verify_nax_tokens);
    if (s->verify_cols16_calls)
        printf("[q4h_m4] NAX verify tile cols=16 k=128 calls=%u heads=%u\n",
               s->verify_cols16_calls, s->verify_cols16_heads);
    if (s->pf_sh_blocks)
        printf("[q4h_m4] ANE shared prefill tiles=%d p%d_calls=%d token_layers=%d\n",
               s->pf_sh_tiles, s->pf_sh_block, s->pf_sh_blocks, s->pf_sh_rows);
    if (s->kv_tail_calls)
        printf("[q4h_m4] Accelerate KV tail calls=%d token_layers=%d convert+gemm=%.2f ms "
               "prepare_k=%.2f ms prefix_wait=%.2f ms projection_gpu=%.2f ms gap=%.2f ms samples=%d\n",
               s->kv_tail_calls, s->kv_tail_rows, s->kv_tail_ms, s->kv_prepare_ms, s->kv_prefix_wait_ms,
               s->kv_projection_gpu_ms, s->kv_projection_gap_ms, s->kv_projection_samples);
    if (s->ple_calls)
        printf("[q4h_m4] Accelerate PLE calls=%d gemm=%.2f ms join=%.2f ms\n",
               s->ple_calls, s->ple_gemm_ms, s->ple_join_ms);
    if (s->pending_moe_cb)   [s->pending_moe_cb waitUntilCompleted];
    if (s->pending_shexp_cb) [s->pending_shexp_cb waitUntilCompleted];
    m4_pf_release(s);
    m4_miss_banks_release(s);
    if (s->mtp_load) dispatch_group_wait(s->mtp_load, DISPATCH_TIME_FOREVER);
    if (s->mtp_seed_slots)
        printf("[q4h_m4] MTP seed used=%d slots=%d\n", s->mtp_seed_used, s->mtp_seed_slots);
    if (s->mtp_direct_calls) {
        printf("[q4h_m4] MTP direct drafts=%llu routed_MB=%.2f (logical projection accesses)\n",
               (unsigned long long)s->mtp_direct_calls,
               s->mtp_direct_calls * Q4_TOP_K * 3 * eng->layers[40].gate_exp_bytes / 1e6);
    }
    s->mtp_experts = nil;
    for (int il = 0; il < Q4_N_LAYER; il++) s->mmap_experts[il].buf = nil;
    s->dense_bufs.clear();
    s->buf_draft_q40 = nil;
    if (s->draft_q40_ptr) ::munmap(s->draft_q40_ptr, s->draft_q40_size);
    if (s->draft_q40_fd >= 0) ::close(s->draft_q40_fd);
    for (void *p : s->fallback_allocs) ::free(p);
    s->fallback_allocs.clear();
    if (s->gguf_mmap_ptr) ::munmap(s->gguf_mmap_ptr, s->gguf_mmap_size);
    if (s->mtp_mmap_ptr)  ::munmap(s->mtp_mmap_ptr,  s->mtp_mmap_size);
    if (s->gguf_mmap_fd >= 0) ::close(s->gguf_mmap_fd);
    if (s->mtp_mmap_fd >= 0)  ::close(s->mtp_mmap_fd);
    delete s;
    eng->m4_state = nullptr;
}

static inline void m4_drain_queue(q4h_engine_t *eng) {
    if (!eng || !eng->queue) return;
    @autoreleasepool {
        id<MTLCommandBuffer> drain = q4h_new_cb(eng->queue);
        [drain commit];
        [drain waitUntilCompleted];
    }
}

void q4h_m4_reset(q4h_engine_t *eng) {
    if (!eng) return;
    if (auto *s0 = (q4_m4_state *)eng->m4_state) m4_finish_unwaited(s0);
    m4_drain_queue(eng);
    q4h_reset(eng);
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    s->copy.reset();
    s->draft_index.filled = s->draft_index.pooled_blocks = s->draft_index.calls = 0;
    s->draft_index.scanned = s->draft_index.selected = 0;
    m4_idx_raw_reuse(s->draft_index.raw, &s->draft_index.raw_freed_bytes);
    for (int qi = 0; qi < 10; ++qi) { s->m3u_qsa_idx[qi].filled = 0; m4_idx_raw_reuse(s->m3u_qsa_idx[qi].raw, &s->m3u_qsa_idx[qi].raw_freed_bytes); }
    m4_end_decode_residency(s);
    s->draft_vocab = {};
    s->pf_router_seed = {};
    s->shared_schedule = {};
    s->chain_gpu_trunk = false;
    s->expert_io = {};
    s->next_reads.reset();
    s->next_route = {};
    s->pos = 0;
    s->gdn_ping = 0;
    for (int g = 0; g < M4_N_GDN; g++) {
        if (!s->gdn_rec_state[0][g]) continue;
        memset(s->gdn_conv_state[g].contents,   0, s->gdn_conv_state[g].length);
        memset(s->gdn_conv_bak[g].contents,     0, s->gdn_conv_bak[g].length);
        memset(s->gdn_rec_state[0][g].contents, 0, s->gdn_rec_state[0][g].length);
        memset(s->gdn_rec_state[1][g].contents, 0, s->gdn_rec_state[1][g].length);
    }
    if (!s->m3u_residency_set) {
        for (int q = 0; q < M4_N_QSA; q++) {
            if (s->qsa_k[q])  ::madvise(s->qsa_k[q].contents,  s->qsa_k[q].length,  MADV_FREE);
            if (s->qsa_v[q])  ::madvise(s->qsa_v[q].contents,  s->qsa_v[q].length,  MADV_FREE);
            if (s->qsa_ks[q]) ::madvise(s->qsa_ks[q].contents, s->qsa_ks[q].length, MADV_FREE);
            if (s->qsa_vs[q]) ::madvise(s->qsa_vs[q].contents, s->qsa_vs[q].length, MADV_FREE);
        }
    }
    // Restore full SLRU active_slots once lazy QSA KV tail is MADV_FREE'd (unless under active pressure cap).
    s->slru_kv_share_bucket = 0;
    for (int il = 0; il < 40; il++) {
        s->slru_kv_cap_slots[il] = 0;
        if (!eng->all_experts_resident && s->slru_soft_cap_until <= 0.0) {
            eng->layer_lru[il].active_slots = eng->layer_lru[il].n_slots;
        }
    }
    if (s->buf_ple_hist) memset(s->buf_ple_hist.contents, 0, s->buf_ple_hist.length);
    if (s->buf_ple_snap) memset(s->buf_ple_snap.contents, 0, s->buf_ple_snap.length);
    s->prompt_snap.clear();
    s->fused_next_ane_il = -1;
    s->fused_next_ane_ev = 0;
    if (s->resident_graph_enc) {
        [s->resident_graph_enc endEncoding];
        [s->resident_graph_cb commit];
        [s->resident_graph_cb waitUntilCompleted];
        s->resident_graph_enc = nil;
        s->resident_graph_cb  = nil;
        s->resident_graph_T   = 0;
    }
    s->pending_shexp_cb  = nil;
    s->pending_moe_cb    = nil;
    for (int p = 0; p < 2; p++) {
        for (int k = 0; k < q4_m4_state::M4_IOS_MAX_TILES; k++) s->ios_next_tile_cb[p][k] = nil;
    }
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

namespace {
struct Q4PrefixStateHeader {
    uint32_t magic;
    uint32_t version;
    int32_t  pos;
    int32_t  gdn_ping;
    uint64_t ane_layer_mask;
    uint64_t prefix_hash;
    uint32_t n_tok_hist;
    uint32_t n_gpu_gdn;
    uint32_t n_gpu_qsa;
    uint32_t ple_hist_bytes;
    uint32_t ple_conv_floats;
    uint32_t saved_trunk_floats;
    uint32_t saved_mtp_floats;
    uint32_t pending_h_floats;
    uint64_t ane_blob_bytes;
};

static bool q4_write_all(int fd, const void *ptr, size_t n) {
    const uint8_t *p = (const uint8_t *)ptr;
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        done += (size_t)w;
    }
    return true;
}

static bool q4_read_all(int fd, void *ptr, size_t n) {
    uint8_t *p = (uint8_t *)ptr;
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, p + done, n - done);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += (size_t)r;
    }
    return true;
}
} // namespace

bool q4h_m4_save_prefix_state(
    q4h_engine_t *eng, const char *path,
    int pos, uint64_t prefix_hash,
    const void *ane_blob, size_t ane_blob_bytes)
{
    if (!eng || !eng->m4_state || !path || pos <= 0) return false;
    m4_drain_queue(eng);
    auto *s = (q4_m4_state *)eng->m4_state;
    m4_finish_unwaited(s);
    if (pos > s->max_ctx) return false;

    uint32_t n_gpu_gdn = 0, n_gpu_qsa = 0;
    for (int g = 0; g < M4_N_GDN; g++) if (s->gdn_rec_state[0][g]) n_gpu_gdn++;
    for (int q = 0; q < M4_N_QSA; q++) if (s->qsa_k[q] && s->qsa_v[q]) n_gpu_qsa++;

    Q4PrefixStateHeader hdr{};
    hdr.magic              = 0x54533451U; // "Q4ST"
    hdr.version            = 1U | ((uint32_t)s->kv_fmt << 8);
    hdr.pos                = (int32_t)pos;
    hdr.gdn_ping           = (int32_t)(s->gdn_ping & 1);
    hdr.ane_layer_mask     = s->ane_layer_mask;
    hdr.prefix_hash        = prefix_hash;
    hdr.n_tok_hist         = (uint32_t)eng->token_history.size();
    hdr.n_gpu_gdn          = n_gpu_gdn;
    hdr.n_gpu_qsa          = n_gpu_qsa;
    hdr.ple_hist_bytes     = s->buf_ple_hist ? (uint32_t)s->buf_ple_hist.length : 0U;
    hdr.ple_conv_floats    = (uint32_t)eng->ple_conv_hist.size();
    hdr.saved_trunk_floats = (uint32_t)eng->saved_trunk_h.size();
    hdr.saved_mtp_floats   = (uint32_t)eng->saved_mtp_h.size();
    hdr.pending_h_floats   = (uint32_t)eng->pending_h.size();
    hdr.ane_blob_bytes     = (uint64_t)ane_blob_bytes;

    std::string tmp_path = std::string(path) + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;

    bool ok = q4_write_all(fd, &hdr, sizeof(hdr));
    if (ok && hdr.n_tok_hist > 0)
        ok = q4_write_all(fd, eng->token_history.data(), (size_t)hdr.n_tok_hist * sizeof(int32_t));
    if (ok && hdr.ple_conv_floats > 0)
        ok = q4_write_all(fd, eng->ple_conv_hist.data(), (size_t)hdr.ple_conv_floats * sizeof(float));
    if (ok && hdr.saved_trunk_floats > 0)
        ok = q4_write_all(fd, eng->saved_trunk_h.data(), (size_t)hdr.saved_trunk_floats * sizeof(float));
    if (ok && hdr.saved_mtp_floats > 0)
        ok = q4_write_all(fd, eng->saved_mtp_h.data(), (size_t)hdr.saved_mtp_floats * sizeof(float));
    if (ok && hdr.pending_h_floats > 0)
        ok = q4_write_all(fd, eng->pending_h.data(), (size_t)hdr.pending_h_floats * sizeof(float));
    if (ok && hdr.ple_hist_bytes > 0)
        ok = q4_write_all(fd, s->buf_ple_hist.contents, (size_t)hdr.ple_hist_bytes);

    const int active_ping = s->gdn_ping & 1;
    for (int g = 0; ok && g < M4_N_GDN; g++) {
        if (!s->gdn_rec_state[0][g]) continue;
        ok = q4_write_all(fd, s->gdn_conv_state[g].contents, s->gdn_conv_state[g].length)
          && q4_write_all(fd, s->gdn_rec_state[active_ping][g].contents, s->gdn_rec_state[active_ping][g].length);
    }

    const size_t k_bytes  = (size_t)pos * 2ULL * 256ULL * m4_kv_k_elem_bytes(s->kv_fmt);
    const size_t v_bytes  = (size_t)pos * 2ULL * 256ULL * m4_kv_v_elem_bytes(s->kv_fmt);
    const size_t sc_bytes = (size_t)pos * 2ULL * sizeof(float);
    for (int q = 0; ok && q < M4_N_QSA; q++) {
        if (!s->qsa_k[q] || !s->qsa_v[q]) continue;
        ok = q4_write_all(fd, s->qsa_k[q].contents, k_bytes)
          && q4_write_all(fd, s->qsa_v[q].contents, v_bytes);
        if (ok && m4_kv_has_ks(s->kv_fmt) && s->qsa_ks[q]) ok = q4_write_all(fd, s->qsa_ks[q].contents, sc_bytes);
        if (ok && m4_kv_has_vs(s->kv_fmt) && s->qsa_vs[q]) ok = q4_write_all(fd, s->qsa_vs[q].contents, sc_bytes);
    }

    if (ok && ane_blob_bytes > 0 && ane_blob) {
        ok = q4_write_all(fd, ane_blob, ane_blob_bytes);
    }

    ::close(fd);
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), path) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

bool q4h_m4_load_prefix_state(
    q4h_engine_t *eng, const char *path,
    uint64_t expected_hash,
    void *ane_blob_out, size_t expected_ane_blob_bytes,
    int *out_pos)
{
    if (!eng || !eng->m4_state || !path) return false;
    m4_drain_queue(eng);
    auto *s = (q4_m4_state *)eng->m4_state;
    m4_finish_unwaited(s);

    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;

    Q4PrefixStateHeader hdr{};
    if (!q4_read_all(fd, &hdr, sizeof(hdr))) { ::close(fd); return false; }

    uint32_t n_gpu_gdn = 0, n_gpu_qsa = 0;
    for (int g = 0; g < M4_N_GDN; g++) if (s->gdn_rec_state[0][g]) n_gpu_gdn++;
    for (int q = 0; q < M4_N_QSA; q++) if (s->qsa_k[q] && s->qsa_v[q]) n_gpu_qsa++;

    const uint32_t expect_ver = 1U | ((uint32_t)s->kv_fmt << 8);
    if (hdr.magic != 0x54533451U || hdr.version != expect_ver ||
        hdr.ane_layer_mask != s->ane_layer_mask ||
        hdr.prefix_hash != expected_hash ||
        hdr.pos <= 0 || hdr.pos >= s->max_ctx - 64 ||
        hdr.n_gpu_gdn != n_gpu_gdn || hdr.n_gpu_qsa != n_gpu_qsa ||
        hdr.ane_blob_bytes != (uint64_t)expected_ane_blob_bytes ||
        hdr.ple_hist_bytes != (s->buf_ple_hist ? (uint32_t)s->buf_ple_hist.length : 0U) ||
        hdr.ple_conv_floats != (uint32_t)eng->ple_conv_hist.size() ||
        hdr.saved_trunk_floats != (uint32_t)eng->saved_trunk_h.size() ||
        hdr.saved_mtp_floats != (uint32_t)eng->saved_mtp_h.size() ||
        hdr.pending_h_floats != (uint32_t)eng->pending_h.size()) {
        ::close(fd);
        return false;
    }

    q4h_m4_reset(eng);
    eng->token_history.resize(hdr.n_tok_hist);

    bool ok = true;
    if (ok && hdr.n_tok_hist > 0)
        ok = q4_read_all(fd, eng->token_history.data(), (size_t)hdr.n_tok_hist * sizeof(int32_t));
    if (ok && hdr.ple_conv_floats > 0)
        ok = q4_read_all(fd, eng->ple_conv_hist.data(), (size_t)hdr.ple_conv_floats * sizeof(float));
    if (ok && hdr.saved_trunk_floats > 0)
        ok = q4_read_all(fd, eng->saved_trunk_h.data(), (size_t)hdr.saved_trunk_floats * sizeof(float));
    if (ok && hdr.saved_mtp_floats > 0)
        ok = q4_read_all(fd, eng->saved_mtp_h.data(), (size_t)hdr.saved_mtp_floats * sizeof(float));
    if (ok && hdr.pending_h_floats > 0)
        ok = q4_read_all(fd, eng->pending_h.data(), (size_t)hdr.pending_h_floats * sizeof(float));
    if (ok && hdr.ple_hist_bytes > 0)
        ok = q4_read_all(fd, s->buf_ple_hist.contents, (size_t)hdr.ple_hist_bytes);

    for (int g = 0; ok && g < M4_N_GDN; g++) {
        if (!s->gdn_rec_state[0][g]) continue;
        ok = q4_read_all(fd, s->gdn_conv_state[g].contents, s->gdn_conv_state[g].length)
          && q4_read_all(fd, s->gdn_rec_state[0][g].contents, s->gdn_rec_state[0][g].length);
        if (ok) {
            memcpy(s->gdn_conv_bak[g].contents, s->gdn_conv_state[g].contents, s->gdn_conv_state[g].length);
            memset(s->gdn_rec_state[1][g].contents, 0, s->gdn_rec_state[1][g].length);
        }
    }

    const size_t k_bytes  = (size_t)hdr.pos * 2ULL * 256ULL * m4_kv_k_elem_bytes(s->kv_fmt);
    const size_t v_bytes  = (size_t)hdr.pos * 2ULL * 256ULL * m4_kv_v_elem_bytes(s->kv_fmt);
    const size_t sc_bytes = (size_t)hdr.pos * 2ULL * sizeof(float);
    for (int q = 0; ok && q < M4_N_QSA; q++) {
        if (!s->qsa_k[q] || !s->qsa_v[q]) continue;
        ok = q4_read_all(fd, s->qsa_k[q].contents, k_bytes)
          && q4_read_all(fd, s->qsa_v[q].contents, v_bytes);
        if (ok && m4_kv_has_ks(s->kv_fmt) && s->qsa_ks[q]) ok = q4_read_all(fd, s->qsa_ks[q].contents, sc_bytes);
        if (ok && m4_kv_has_vs(s->kv_fmt) && s->qsa_vs[q]) ok = q4_read_all(fd, s->qsa_vs[q].contents, sc_bytes);
    }

    if (ok && expected_ane_blob_bytes > 0 && ane_blob_out) {
        ok = q4_read_all(fd, ane_blob_out, expected_ane_blob_bytes);
    }
    ::close(fd);

    if (!ok) {
        q4h_m4_reset(eng);
        return false;
    }

    s->pos = hdr.pos;
    s->gdn_ping = 0;
    eng->snap_tok_hist_len = eng->token_history.size();
    if (out_pos) *out_pos = hdr.pos;
    return true;
}

bool q4h_m4_snapshot_prompt_state(q4h_engine_t *eng, int pos) {
    if (!eng || !eng->m4_state || pos <= 0) return false;
    auto *s = (q4_m4_state *)eng->m4_state;
    m4_finish_unwaited(s);
    if (pos > s->max_ctx) return false;

    size_t gdn_total = 0;
    const int active_ping = s->gdn_ping & 1;
    for (int g = 0; g < M4_N_GDN; g++) {
        if (!s->gdn_rec_state[0][g]) continue;
        gdn_total += s->gdn_conv_state[g].length + s->gdn_rec_state[active_ping][g].length;
    }

    auto &sn = s->prompt_snap;
    sn.pos = pos;
    sn.mrope_delta = eng->mrope_delta;
    sn.token_history = eng->token_history;
    sn.ple_conv_hist = eng->ple_conv_hist;
    sn.saved_trunk_h = eng->saved_trunk_h;
    sn.saved_mtp_h   = eng->saved_mtp_h;
    sn.pending_h     = eng->pending_h;
    if (s->buf_ple_hist && s->buf_ple_hist.length > 0) {
        sn.ple_hist_bytes.resize(s->buf_ple_hist.length);
        memcpy(sn.ple_hist_bytes.data(), s->buf_ple_hist.contents, s->buf_ple_hist.length);
    } else {
        sn.ple_hist_bytes.clear();
    }
    sn.gdn_blob.resize(gdn_total);
    size_t off = 0;
    for (int g = 0; g < M4_N_GDN; g++) {
        if (!s->gdn_rec_state[0][g]) continue;
        const size_t csz = s->gdn_conv_state[g].length;
        const size_t rsz = s->gdn_rec_state[active_ping][g].length;
        memcpy(sn.gdn_blob.data() + off, s->gdn_conv_state[g].contents, csz);
        off += csz;
        memcpy(sn.gdn_blob.data() + off, s->gdn_rec_state[active_ping][g].contents, rsz);
        off += rsz;
    }
    return true;
}

bool q4h_m4_restore_prompt_state(q4h_engine_t *eng, int expected_pos) {
    if (!eng || !eng->m4_state || expected_pos <= 0) return false;
    auto *s = (q4_m4_state *)eng->m4_state;
    m4_finish_unwaited(s);
    const auto &sn = s->prompt_snap;
    if (sn.pos != expected_pos) return false;

    size_t expected_gdn = 0;
    for (int g = 0; g < M4_N_GDN; g++) {
        if (!s->gdn_rec_state[0][g]) continue;
        expected_gdn += s->gdn_conv_state[g].length + s->gdn_rec_state[0][g].length;
    }
    if (sn.gdn_blob.size() != expected_gdn) return false;

    s->draft_index.filled = s->draft_index.pooled_blocks = s->draft_index.calls = 0;
    s->draft_index.scanned = s->draft_index.selected = 0;
    m4_idx_raw_reuse(s->draft_index.raw, &s->draft_index.raw_freed_bytes);
    for (int qi = 0; qi < 10; ++qi) { s->m3u_qsa_idx[qi].filled = 0; m4_idx_raw_reuse(s->m3u_qsa_idx[qi].raw, &s->m3u_qsa_idx[qi].raw_freed_bytes); }
    m4_end_decode_residency(s);
    s->draft_vocab = {};
    s->pf_router_seed = {};
    s->shared_schedule = {};
    s->chain_gpu_trunk = false;
    s->expert_io = {};
    s->next_reads.reset();
    s->next_route = {};
    s->fused_next_ane_il = -1;

    eng->token_history = sn.token_history;
    eng->mrope_delta   = sn.mrope_delta;
    // Drop any vision spans added at or after the restored prompt boundary so rewinding past
    // an aborted multimodal turn does not leave stale future spans behind.
    eng->vision_spans.erase(
        std::remove_if(eng->vision_spans.begin(), eng->vision_spans.end(),
                       [expected_pos](const q4h_engine::VisionSpan &sp) { return sp.token_start >= expected_pos; }),
        eng->vision_spans.end());
    eng->ple_conv_hist = sn.ple_conv_hist;
    eng->saved_trunk_h = sn.saved_trunk_h;
    eng->saved_mtp_h   = sn.saved_mtp_h;
    eng->pending_h     = sn.pending_h;
    eng->snap_tok_hist_len = eng->token_history.size();
    if (s->buf_ple_hist && sn.ple_hist_bytes.size() == s->buf_ple_hist.length) {
        memcpy(s->buf_ple_hist.contents, sn.ple_hist_bytes.data(), sn.ple_hist_bytes.size());
    }

    size_t off = 0;
    for (int g = 0; g < M4_N_GDN; g++) {
        if (!s->gdn_rec_state[0][g]) continue;
        const size_t csz = s->gdn_conv_state[g].length;
        const size_t rsz = s->gdn_rec_state[0][g].length;
        memcpy(s->gdn_conv_state[g].contents, sn.gdn_blob.data() + off, csz);
        memcpy(s->gdn_conv_bak[g].contents,   sn.gdn_blob.data() + off, csz);
        off += csz;
        memcpy(s->gdn_rec_state[0][g].contents, sn.gdn_blob.data() + off, rsz);
        memset(s->gdn_rec_state[1][g].contents, 0, rsz);
        off += rsz;
    }

    s->pos = sn.pos;
    s->gdn_ping = 0;
    return true;
}

void q4h_m4_clear_prompt_snapshot(q4h_engine_t *eng) {
    if (!eng || !eng->m4_state) return;
    ((q4_m4_state *)eng->m4_state)->prompt_snap.clear();
}

static void m4_unlock_slab_now(q4h_engine_t *eng, q4_m4_state *s, bool pause_until_prefill);
static void m4_slru_trim_cold_for_prefill(q4h_engine_t *eng, size_t borrow_start, size_t target_avail_bytes);

int32_t q4h_m4_prefill(q4h_engine_t *eng, const int32_t *tokens, int n_tokens, bool enable_mtp) {
    @autoreleasepool {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || n_tokens <= 0) return -1;

    // V12: Adaptive single-pass step up to 2560 (10 GB SSD ONCE!) + 2-buf ping-pong sequential prefetch!
    //      ALL temporary buffers are released immediately before returning -> 0.0 MiB decode RAM cost!
    double t_alloc0 = CFAbsoluteTimeGetCurrent();
    int step_cap = M4_MAX_T;
    bool use_seq_pf = false;
    size_t slru_borrow_start = 0;
    size_t slru_borrow_len   = 0;
    if (n_tokens >= 192) {
        size_t avail = m4_avail_memory_bytes();
        constexpr size_t kGuard = 256ULL * 1024ULL * 1024ULL;
        auto scr_delta_bytes = [&](int cap) -> size_t {
            // ~205 KiB per token across aliased eng+s buffers (saved_trunk_h & sh_out & moe_down_f16 aliased!)
            size_t per_tok = eng->has_nax ? (205ULL * 1024ULL) : (295ULL * 1024ULL);
            return (size_t)std::max(0, cap - M4_MAX_T) * per_tok;
        };
        int max_want = std::min(M4_PREFILL_MAX_T, ((n_tokens + 63) & ~63));
        const int cands[] = { 4224, 2560, 2112, 1280, 512, 256 };
        if (eng->all_experts_resident) {
            for (int c : cands) {
                int cap = std::min(c, max_want);
                if (cap > M4_MAX_T && avail >= scr_delta_bytes(cap) + kGuard) { step_cap = cap; break; }
            }
        } else {
            if (s->pf_max_layer_sz == 0) s->pf_max_layer_sz = m4_compute_max_pf_layer_bytes(eng);
            size_t pf1 = s->pf_max_layer_sz;
            constexpr size_t kSeqPfMargin = 1280ULL * 1024ULL * 1024ULL; // Keep >= 1.25 GiB free to prevent iOS VM compressor storm!
            constexpr size_t kBankBytes   = 96ULL   * 1024ULL * 1024ULL; // 2 x 32-expert heavy-first read-ahead banks
            constexpr size_t kBankMargin  = 256ULL  * 1024ULL * 1024ULL;
            int want_pf = 0;
            uint8_t *borrowed_scr_ptr = nullptr;
            size_t   borrowed_scr_cap = 0;
            int      n_slru_inv       = 0;
            const int min_seq_pf_cap = std::min(max_want, 1280);

            // Tier 1 (PREFERRED — Zero-Alloc SLRU-Tail Arena Borrowing, 0.0 MB extra RAM spike!):
            // Borrows 2*pf1 + scratch directly from eng->slru_mem tail on BOTH cold & warm large prefills (>= 512 tok).
            // Prevents a +1.5 GB throwaway memory spike from evicting 1.72 GB of mmap dense/small weights out of iOS UBC!
            if (n_tokens >= 512 && eng->slru_mem != nullptr) {
                for (int c : cands) {
                    int cap = std::min(c, max_want);
                    if (cap < min_seq_pf_cap) continue;
                    size_t scr_arena = m4_compute_scratch_arena_bytes(eng, cap);
                    size_t need = 2 * pf1 + scr_arena;
                    if (eng->slru_bytes >= need) {
                        size_t borrow_start = (eng->slru_bytes - need) & ~16383ULL;
                        // Evict low-frequency/cold SLRU slots (keeping hot decode experts!) so iOS keeps >= 3.6 GiB free!
                        m4_slru_trim_cold_for_prefill(eng, borrow_start, 3600ULL * 1024ULL * 1024ULL);
                        avail = m4_avail_memory_bytes();
                        for (int il = 0; il < 40; il++) {
                            size_t end_off = eng->layers[il].slab_byte_off +
                                             (size_t)eng->layer_lru[il].n_slots * eng->layers[il].slot_bytes;
                            if (end_off > borrow_start) {
                                if (eng->layer_lru[il].n_filled > 0) n_slru_inv++;
                                eng->layer_lru[il].init(eng->layer_lru[il].n_slots);
                            }
                        }
                        uint8_t *bptr = (uint8_t *)eng->slru_mem + borrow_start;
                        m4_unlock_slab_now(eng, s, /*pause_until_prefill=*/true);
                        s->pf_borrowed_slru = true;
                        int got = m4_pf_alloc(eng, s, 2, bptr);
                        if (got == 2) {
                            step_cap = cap;
                            want_pf = 2;
                            use_seq_pf = true;
                            borrowed_scr_ptr = bptr + 2 * pf1;
                            borrowed_scr_cap = scr_arena;
                            slru_borrow_start = borrow_start;
                            slru_borrow_len   = (eng->slru_bytes - borrow_start) & ~16383ULL;
                        } else {
                            m4_pf_release(s);
                            s->pf_borrowed_slru = false;
                        }
                        break;
                    }
                }
            }
            // Tier 1b (fallback for < 512 tok or small SLRU): Separate mmap+munmap 2-buf ping-pong
            if (want_pf == 0) {
                for (int c : cands) {
                    int cap = std::min(c, max_want);
                    if (cap < min_seq_pf_cap) continue;
                    size_t scr = scr_delta_bytes(cap);
                    if (avail >= 2 * pf1 + scr + kSeqPfMargin) {
                        step_cap = cap; want_pf = 2; break;
                    }
                }
            }
            // Tier 2 (fallback if SLRU too small to borrow): Keep SLRU-HITs in RAM + 2-bank Heavy-First Read-Ahead!
            if (want_pf == 0) {
                for (int c : cands) {
                    int cap = std::min(c, max_want);
                    if (cap < 256) continue;
                    size_t scr = scr_delta_bytes(cap);
                    if (avail >= kBankBytes + scr + kBankMargin) {
                        step_cap = cap; break;
                    }
                }
            }
            if (want_pf > 0 && !s->pf_borrowed_slru) {
                int got = m4_pf_alloc(eng, s, want_pf);
                use_seq_pf = (got > 0);
            }
            if (step_cap > M4_MAX_T) {
                char ebuf[128];
                snprintf(ebuf, sizeof(ebuf), "(pf1=%.1fMiB scr=%.1fMiB borrow=%.1fMiB)",
                         pf1 / 1048576.0, borrowed_scr_cap / 1048576.0, s->pf_borrow_len / 1048576.0);
                m4_log_mem("pf_after_pf_alloc", ebuf);
                m4_set_scratch_cap(eng, s, step_cap, borrowed_scr_ptr, borrowed_scr_cap);
                m4_log_mem("pf_after_scratch");
            }
            double alloc_ms = (CFAbsoluteTimeGetCurrent() - t_alloc0) * 1000.0;
            printf("[q4h_m4_prefill] n_tok=%d step_cap=%d seq_pf=%d (bufs=%d, borrow=%d inv=%dL, nax=%d, layer=%.1f MiB, avail=%.0f MiB, alloc=%.1f ms)\n",
                   n_tokens, step_cap, (int)use_seq_pf, s->pf_n_bufs, (int)s->pf_borrowed_slru, n_slru_inv, (int)s->has_nax,
                   s->pf_max_layer_sz / (1024.0 * 1024.0), avail / (1024.0 * 1024.0), alloc_ms);
            fflush(stdout);
        }
        if (eng->all_experts_resident) {
            if (step_cap > M4_MAX_T) m4_set_scratch_cap(eng, s, step_cap);
            double alloc_ms = (CFAbsoluteTimeGetCurrent() - t_alloc0) * 1000.0;
            printf("[q4h_m4_prefill] n_tok=%d step_cap=%d seq_pf=0 (resident, nax=%d, avail=%.0f MiB, alloc=%.1f ms)\n",
                   n_tokens, step_cap, (int)s->has_nax, avail / (1024.0 * 1024.0), alloc_ms);
            fflush(stdout);
        }
    }

    int32_t next_tok = -1;
    int i = 0;
    while (i < n_tokens) {
        int step = std::min(step_cap, n_tokens - i);
        bool is_last = (i + step == n_tokens);
        bool chunk_pf = use_seq_pf && (step >= 192 || s->pf_borrowed_slru);
        m4_forward_trunk(eng, s, tokens + i, step, s->pos,
                         /*need_logits=*/is_last, /*last_only=*/true,
                         /*save_trunk_h=*/enable_mtp, /*save_gdn_rb=*/false,
                         &next_tok,
                         /*use_seq_pf=*/chunk_pf,
                         /*seed_slru_from_pf=*/false);
        s->gdn_ping = 1 - s->gdn_ping;
        if (enable_mtp) {
            m4_mtp_kv_catchup(eng, s, tokens + i, step, s->pos, /*use_pending_t0=*/true);
            if (step > M4_MAX_T) {
                memcpy(eng->pending_h.data(),
                       (const float *)eng->buf_ple_key.contents + (size_t)(step - 1) * Q4_HC_DIM,
                       Q4_HC_DIM * sizeof(float));
            } else {
                q4h_set_pending_h_from_trunk(eng, step - 1);
            }
        }
        s->pos += step;
        i += step;
    }

    // Release temporary prefill buffers immediately inside @autoreleasepool so decode keeps 100% RAM headroom!
    double t_free0 = CFAbsoluteTimeGetCurrent();
    @autoreleasepool {
        m4_amx_shexp_wait(s); if (s->pending_moe_cb)   { [s->pending_moe_cb waitUntilCompleted];   s->pending_moe_cb = nil; }
        if (s->pending_shexp_cb) { [s->pending_shexp_cb waitUntilCompleted]; s->pending_shexp_cb = nil; }
        for (int p = 0; p < 2; p++) {
            for (int k = 0; k < q4_m4_state::M4_IOS_MAX_TILES; k++) s->ios_next_tile_cb[p][k] = nil;
        }
        if (s->pf_n_bufs > 0) m4_pf_release(s);
        m4_miss_banks_release(s);
        if (s->scratch_cap_T > M4_MAX_T && !(s->m3u_opt && eng->all_experts_resident))
            m4_set_scratch_cap(eng, s, M4_MAX_T);
        s->pf_borrowed_slru = false;
    }
    double free_ms = (CFAbsoluteTimeGetCurrent() - t_free0) * 1000.0;
    // Drop dead invalidated SLRU tail pages (zero compression cost) + one-shot prefill PLE UBC pages,
    // then keep dense_bufs + buf_small hot in UBC so post-prefill decode has ZERO IOGPU page-fault stalls!
    double rewarm_ms = 0.0;
    if (n_tokens >= 192) {
        double t_rw0 = CFAbsoluteTimeGetCurrent();
        if (slru_borrow_len > 0 && eng->slru_mem != nullptr) {
            ::madvise((uint8_t *)eng->slru_mem + slru_borrow_start, slru_borrow_len, MADV_FREE);
        }
        if (!eng->mmap_direct_experts && eng->ple_mmap != nullptr && eng->ple_file_size > 0) {
            ::madvise(eng->ple_mmap, eng->ple_file_size, MADV_DONTNEED);
        }
        m4_warm_dense_mmap(eng, s);
        rewarm_ms = (CFAbsoluteTimeGetCurrent() - t_rw0) * 1000.0;
        size_t avail_post = m4_avail_memory_bytes();
        printf("[q4h_m4_prefill] release=%.1f ms rewarm=%.1f ms avail_post=%.0f MiB\n",
               free_ms, rewarm_ms, avail_post / (1024.0 * 1024.0));
        fflush(stdout);
    }

    return next_tok;
    } // @autoreleasepool — drains ALL temporary MTLBuffer/CB autoreleases so munmap runs synchronously!
}

int32_t q4h_m4_decode_t1(q4h_engine_t *eng, int32_t tok) {
    @autoreleasepool {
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
}

int q4h_m4_decode_cycle_mtp(q4h_engine_t *eng, int32_t last_tok, int n_draft, int32_t *out_emitted) {
    @autoreleasepool {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !out_emitted) return 0;
    if (n_draft < 1) n_draft = 1;
    // The standalone C API still has an eight-token output buffer.
    if (n_draft > 7) n_draft = 7;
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
}

// ============================================================================
// Interleaved Hybrid K CoreAI ANE (INT8 Mode-2) + (40 - K) Metal 4 NAX API
// ============================================================================

// Unconditionally release any mlock'd SLRU expert pages back to XNU.
// Safe to call even if nothing is pinned or while memory pressure is active.
static void m4_unlock_slab_now(q4h_engine_t *eng, q4_m4_state *s, bool pause_until_prefill) {
    if (!eng || !eng->slru_mem || !eng->slru_bytes) return;
    if (s) {
        const bool was_locked = s->lock_active.exchange(false, std::memory_order_acq_rel) || s->lock_bytes > 0;
        if (was_locked) {
            ::munlock(eng->slru_mem, eng->slru_bytes);
        }
        memset(s->lock_slots, 0, sizeof(s->lock_slots));
        s->lock_bytes = 0;
        s->lock_fail = 0;
        s->lock_last_errno = 0;
        s->lock_ms = 0;
        if (pause_until_prefill) s->lock_paused = true;
    } else {
        ::munlock(eng->slru_mem, eng->slru_bytes);
    }
}

// Compact hot (highest-CRF) SLRU experts to [0..keep_n) per layer and MADV_FREE_REUSABLE the cold/low-frequency tail.
// Keeps full SLRU capacity (n_slots) untouched; optionally soft-caps active_slots = keep_n to prevent sawtooth refill.
// Returns reclaimed MiB.
static double m4_slru_trim_cold_core(
    q4h_engine_t *eng, size_t borrow_start, size_t target_avail_bytes,
    double min_keep_frac, double sys_wired_thresh, bool apply_soft_cap, int pressure_level, const char *tag)
{
    if (!eng || eng->all_experts_resident || !eng->slru_mem) return 0.0;
    // Always unpin before any early-return check so backgrounding / memory pressure
    // never leaves gigabytes of wired RAM locked when avail >= target_avail_bytes.
    m4_unlock_slab_now(eng, (q4_m4_state *)eng->m4_state, /*pause_until_prefill=*/true);

    const bool is_critical  = (pressure_level >= 2);
    const bool is_emergency = (pressure_level >= 3);

    size_t avail_now = m4_avail_memory_bytes();
    size_t sys_wired = 0, sys_total = 0;
    const bool sys_wired_high = (sys_wired_thresh > 0.0) &&
        q4_m4_state::system_wired_exceeds(sys_wired_thresh, &sys_wired, &sys_total);
    const double wired_pre_frac = q4h_m4_system_wired_frac();
    // If both kernel wired RAM (< 66%) and per-process headroom (>= 1800 MiB) are already healthy,
    // stop trimming — avoids chopping SLRU down to 50% hit rate on delayed/duplicate OS signals.
    if (wired_pre_frac < 0.66 && avail_now >= (1800ULL << 20)) return 0.0;
    // On OS CRITICAL (level >= 2), iOS may be hitting system-wide vm-pageshortage (e.g. high compressor + wired)
    // even while per-process os_proc_available_memory() still reports >= 1500 MiB and wired alone < 74%.
    if (!is_critical && avail_now >= target_avail_bytes && !sys_wired_high) return 0.0;

    size_t filled_bytes = 0;
    size_t cap_bytes = 0;
    for (int il = 0; il < 40; il++) {
        size_t layer_cap = (size_t)eng->layer_lru[il].n_slots * eng->layers[il].slot_bytes;
        size_t end_off = eng->layers[il].slab_byte_off + layer_cap;
        if (end_off > borrow_start) continue; // borrowed tail is invalidated separately
        cap_bytes += layer_cap;
        filled_bytes += (size_t)eng->layer_lru[il].n_filled * eng->layers[il].slot_bytes;
    }
    const size_t min_filled_floor = is_critical ? (256ULL * 1024ULL * 1024ULL) : (512ULL * 1024ULL * 1024ULL);
    if (filled_bytes < min_filled_floor) return 0.0;
    // Prevent compounding trim loops on gentle WARNING/proactive trims when MADV_FREE_REUSABLE hasn't yet
    // reduced kernel wire_count. Bypass these floors on OS CRITICAL (>= 2) so we actually obey iOS before Jetsam!
    if (cap_bytes > 0 && !is_critical) {
        if (apply_soft_cap && avail_now >= (1500ULL << 20) && filled_bytes <= (size_t)(cap_bytes * 0.78)) {
            return 0.0;
        }
        if (avail_now >= (700ULL << 20) && filled_bytes <= (size_t)(cap_bytes * 0.58)) {
            return 0.0;
        }
    }

    size_t deficit = (avail_now < target_avail_bytes) ? (target_avail_bytes - avail_now) : 0;
    const bool gentle_wired_only = !is_critical && apply_soft_cap && (avail_now >= (1500ULL << 20));
    if (sys_wired_high && sys_total > 0) {
        const double wired_drop = gentle_wired_only ? 0.035 : (is_emergency ? 0.14 : (is_critical ? 0.10 : 0.08));
        const double wired_floor = is_emergency ? 0.60 : (is_critical ? 0.64 : 0.66);
        const size_t target_wired = (size_t)((double)sys_total * std::max(wired_floor, sys_wired_thresh - wired_drop));
        if (sys_wired > target_wired) {
            deficit = std::max(deficit, sys_wired - target_wired);
        }
    }
    // On explicit OS CRITICAL (>= 2), guarantee a meaningful release step even if per-process avail looked healthy
    // (handles system-wide vm-pageshortage caused by high kernel compressor or sibling apps/daemons).
    // Now that IOGPU actually unwires trimmed pages, 18-28% (~1.0 GB) drops wired ~79% -> ~68% without killing SLRU hit rate!
    if (is_critical) {
        const double min_release_frac = is_emergency ? 0.22 : 0.15;
        const size_t min_step = (size_t)((double)filled_bytes * min_release_frac);
        if (deficit < min_step) deficit = min_step;
    }
    double keep_frac = 1.0 - (double)deficit / (double)filled_bytes;
    // Only allow dropping below min_keep_frac on imminent per-process Jetsam (< 700 MiB avail).
    const double eff_min_keep = (avail_now < (700ULL << 20))
        ? std::min(min_keep_frac, 0.30)
        : (gentle_wired_only ? std::max(min_keep_frac, 0.88) : min_keep_frac);
    if (keep_frac < eff_min_keep) keep_frac = eff_min_keep;
    const double noop_thresh = is_critical ? 0.96 : (gentle_wired_only ? 0.96 : 0.92);
    if (keep_frac > noop_thresh) return 0.0;

    double t0 = CFAbsoluteTimeGetCurrent();
    const double wired_pre = q4h_m4_system_wired_frac();
    // Unmap Metal/IOGPU MTLBuffer views referencing the SLRU slab BEFORE MADV_FREE_REUSABLE so
    // the kernel actually unwires evicted cold-tail pages from vm_page_wire_count (preventing fc-thrashing)!
    // Subsequent decode cycles lazily rebuild per-layer s->decode_slabs[il] covering ONLY [0..keep_n).
    @autoreleasepool {
        auto *ms = (q4_m4_state *)eng->m4_state;
        if (ms) {
            m4_end_decode_residency(ms);
            for (int il = 0; il < 40; il++) {
                ms->decode_slabs[il] = nil;
                ms->decode_windows[il].clear();
            }
            if (ms->decode_layer_views && !eng->all_experts_resident && eng->buf_slru) {
                eng->buf_slru = nil;
            }
        }
    }
    std::atomic<size_t> reclaimed_bytes{0};
    std::atomic<size_t> copied_bytes{0};
    std::atomic<int>    kept_slots_total{0};
    std::atomic<int>    evicted_slots_total{0};
    std::atomic<size_t> *rec_p  = &reclaimed_bytes;
    std::atomic<size_t> *cop_p  = &copied_bytes;
    std::atomic<int>    *kept_p = &kept_slots_total;
    std::atomic<int>    *ev_p   = &evicted_slots_total;

    dispatch_apply(40, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t il_sz) {
        int il = (int)il_sz;
        const auto &L = eng->layers[il];
        auto &lru = eng->layer_lru[il];
        size_t end_off = L.slab_byte_off + (size_t)lru.n_slots * L.slot_bytes;
        if (end_off > borrow_start) return;
        int old_filled = lru.n_filled;
        if (old_filled <= 24) return;

        int keep_n = std::max(24, (int)floor((double)old_filled * keep_frac));
        if (keep_n >= old_filled - 4) return;

        // Rank filled slots [0..old_filled) by current decayed ClassLRU frequency (CRF)
        struct SlotScore { int slot; float score; };
        SlotScore sc[Q4_N_EXP];
        for (int s = 0; s < old_filled; s++) {
            int e = lru.key_of[s];
            float v = 0.0f;
            if (e >= 0 && e < Q4_N_EXP) {
                v = lru.crf[e];
                if (lru.last_use[e] >= 0) {
                    float dt = (float)(lru.clock - lru.last_use[e]);
                    if (dt > 0.0f) v *= exp2f(-dt / layer_class_lru::CRF_HALF_LIFE);
                }
            }
            sc[s] = { s, v };
        }
        std::nth_element(sc, sc + keep_n, sc + old_filled, [](const SlotScore &a, const SlotScore &b) {
            return a.score > b.score;
        });

        bool is_keep[Q4_N_EXP] = {};
        for (int i = 0; i < keep_n; i++) is_keep[sc[i].slot] = true;

        uint8_t *slab = (uint8_t *)eng->slru_mem + L.slab_byte_off;
        size_t sb = L.slot_bytes;

        // Minimal in-place compaction: move ONLY hot experts at s >= keep_n into evicted slots < keep_n
        int cold_idx = 0;
        size_t local_copy = 0;
        for (int hot_s = keep_n; hot_s < old_filled; hot_s++) {
            if (!is_keep[hot_s]) {
                int old_e = lru.key_of[hot_s];
                if (old_e >= 0) lru.slot_of[old_e] = -1;
                lru.key_of[hot_s] = -1;
                continue;
            }
            while (cold_idx < keep_n && is_keep[cold_idx]) cold_idx++;
            if (cold_idx >= keep_n) break;
            int cold_e = lru.key_of[cold_idx];
            int hot_e  = lru.key_of[hot_s];
            if (cold_e >= 0) lru.slot_of[cold_e] = -1;
            memcpy(slab + (size_t)cold_idx * sb, slab + (size_t)hot_s * sb, sb);
            local_copy += sb;
            lru.key_of[cold_idx] = hot_e;
            if (hot_e >= 0) lru.slot_of[hot_e] = cold_idx;
            lru.key_of[hot_s] = -1;
            is_keep[cold_idx] = true;
            cold_idx++;
        }

        // Rebuild ClassLRU doubly-linked frequency lists for [0..keep_n) preserving
        // BOTH decayed frequency class AND true LRU recency order (oldest at head, newest at tail).
        struct KeptSlot { int slot; int cls; int64_t last_use; };
        KeptSlot kept[Q4_N_EXP];
        int n_kept_valid = 0;
        for (int c = 0; c < layer_class_lru::N_CLASS; c++) { lru.head[c] = -1; lru.tail[c] = -1; }
        for (int s = 0; s < lru.n_slots; s++) { lru.prev[s] = -1; lru.next[s] = -1; lru.list_of[s] = -1; }
        for (int s = 0; s < keep_n; s++) {
            int e = lru.key_of[s];
            if (e < 0 || e >= Q4_N_EXP) continue;
            float v = lru.crf[e];
            if (lru.last_use[e] >= 0) {
                float dt = (float)(lru.clock - lru.last_use[e]);
                if (dt > 0.0f) v *= exp2f(-dt / layer_class_lru::CRF_HALF_LIFE);
            }
            kept[n_kept_valid++] = { s, lru.crf_to_class(v), lru.last_use[e] };
        }
        std::sort(kept, kept + n_kept_valid, [](const KeptSlot &a, const KeptSlot &b) {
            return a.last_use < b.last_use;
        });
        for (int i = 0; i < n_kept_valid; i++) {
            lru.push_tail(kept[i].cls, kept[i].slot);
        }
        lru.n_filled = keep_n;
        if (apply_soft_cap) {
            lru.active_slots = std::min(lru.n_slots, keep_n);
        }

        // Page-aligned MADV_FREE_REUSABLE on the evicted cold tail [keep_n..old_filled)
        uintptr_t p0 = ((uintptr_t)(slab + (size_t)keep_n * sb) + 16383ULL) & ~16383ULL;
        uintptr_t p1 = ((uintptr_t)(slab + (size_t)old_filled * sb)) & ~16383ULL;
        if (p1 > p0) {
            size_t len = (size_t)(p1 - p0);
            ::madvise((void *)p0, len, MADV_FREE_REUSABLE);
            rec_p->fetch_add(len, std::memory_order_relaxed);
        }
        cop_p->fetch_add(local_copy, std::memory_order_relaxed);
        kept_p->fetch_add(keep_n, std::memory_order_relaxed);
        ev_p->fetch_add(old_filled - keep_n, std::memory_order_relaxed);
    });

    double dt_ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    size_t avail_post = m4_avail_memory_bytes();
    const double wired_post = q4h_m4_system_wired_frac();
    double rec_mb = reclaimed_bytes.load() / 1048576.0;
    if (apply_soft_cap && rec_mb > 0.0 && eng->m4_state) {
        const double hold_sec = (wired_post < 0.66 && avail_post >= (2000ULL << 20)) ? 45.0 : 90.0;
        ((q4_m4_state *)eng->m4_state)->slru_soft_cap_until = CFAbsoluteTimeGetCurrent() + hold_sec;
    }
    printf("[%s] kept=%d hot / evicted=%d cold slots | copied=%.0f MiB reclaimed=%.0f MiB in %.1f ms | avail: %.0f -> %.0f MiB | wired: %.0f%% -> %.0f%%%s\n",
           tag, kept_slots_total.load(), evicted_slots_total.load(),
           copied_bytes.load() / 1048576.0, rec_mb,
           dt_ms, avail_now / 1048576.0, avail_post / 1048576.0,
           wired_pre * 100.0, wired_post * 100.0,
           apply_soft_cap ? " (soft-capped 90s)" : "");
    fflush(stdout);
    return rec_mb;
}

static void m4_slru_trim_cold_for_prefill(q4h_engine_t *eng, size_t borrow_start, size_t target_avail_bytes) {
    (void)m4_slru_trim_cold_core(eng, borrow_start, target_avail_bytes, 0.35, 0.74, /*apply_soft_cap=*/false, /*pressure_level=*/0, "q4h_slru_trim");
}

double q4h_m4_trim_cold_slru_ex(q4h_engine_t *eng, double target_avail_mb, double min_keep_frac, int pressure_level) {
    if (!eng || !eng->m4_state || eng->all_experts_resident || !eng->slru_mem) return 0.0;
    auto *s = (q4_m4_state *)eng->m4_state;
    if (s->pf_borrowed_slru) return 0.0; // Never trim SLRU tail while prefill owns it
    m4_join_ple(s);
    if (s->decode_reads) dispatch_group_wait(s->decode_reads, DISPATCH_TIME_FOREVER);
    if (s->mtp_load)     dispatch_group_wait(s->mtp_load, DISPATCH_TIME_FOREVER);
    if (s->next_reads) {
        s->next_reads->cancel_and_join_all();
        s->next_route.layer = -1;
    }
    if (s->pending_shexp_cb) { [s->pending_shexp_cb waitUntilCompleted]; s->pending_shexp_cb = nil; }
    m4_amx_shexp_wait(s); if (s->pending_moe_cb)   { [s->pending_moe_cb waitUntilCompleted];   s->pending_moe_cb = nil; }
    const bool is_bg_trim   = (pressure_level == 0 && min_keep_frac < 0.50);
    const bool is_critical  = (pressure_level >= 2);
    const bool is_emergency = (pressure_level >= 3);
    const double floor_keep = is_emergency ? 0.20 : (is_critical ? 0.30 : 0.35);
    double clamped_keep = std::max(floor_keep, std::min(0.90, min_keep_frac));
    size_t target_bytes = (size_t)(std::max(512.0, target_avail_mb) * 1048576.0);
    // Background trims (level 0, min_keep < 0.50) release pages without locking active_slots.
    // Foreground trims soft-cap active_slots = keep_n for 90s to prevent trim->refill sawtooth loops.
    // Warning (level 1) stays gentle (80% wired); Critical (level 2/3) obeys iOS vm-pageshortage directly!
    const double wired_thresh = is_bg_trim ? 0.74 : (is_critical ? 0.74 : 0.80);
    return m4_slru_trim_cold_core(eng, eng->slru_bytes, target_bytes, clamped_keep,
                                  wired_thresh, /*apply_soft_cap=*/!is_bg_trim, pressure_level,
                                  is_emergency ? "q4h_slru_trim_crit2" : (is_critical ? "q4h_slru_trim_crit" : "q4h_slru_trim_pressure"));
}

double q4h_m4_trim_cold_slru(q4h_engine_t *eng, double target_avail_mb, double min_keep_frac) {
    const int inferred_level = (min_keep_frac < 0.50) ? 0 : (min_keep_frac <= 0.58 ? 2 : 1);
    return q4h_m4_trim_cold_slru_ex(eng, target_avail_mb, min_keep_frac, inferred_level);
}

double q4h_m4_sync_kv_slru_budget(q4h_engine_t *eng, int current_pos) {
    if (!eng || !eng->m4_state || eng->all_experts_resident || eng->mmap_direct_experts || !eng->slru_mem) {
        return 0.0;
    }
    auto *s = (q4_m4_state *)eng->m4_state;
    const int clamped_pos = std::max(0, std::min(current_pos, s->max_ctx));
    // Quantize above 16K in 4K-token steps (88 MiB KV per step -> ~2-3 slots/layer, max 12 steps to 64K).
    const int bucket_4k = (clamped_pos > 16384) ? ((clamped_pos - 16384 + 4095) / 4096) : 0;
    if (bucket_4k == s->slru_kv_share_bucket) return 0.0;

    int n_qsa_active = 0;
    for (int q = 0; q < M4_N_QSA; q++) {
        if (s->qsa_k[q]) n_qsa_active++;
    }
    if (n_qsa_active == 0) {
        s->slru_kv_share_bucket = bucket_4k;
        return 0.0;
    }

    size_t total_slru_bytes = 0;
    int total_slots = 0;
    for (int il = 0; il < 40; il++) {
        total_slru_bytes += (size_t)eng->layer_lru[il].n_slots * eng->layers[il].slot_bytes;
        total_slots += eng->layer_lru[il].n_slots;
    }
    if (total_slru_bytes == 0) {
        s->slru_kv_share_bucket = bucket_4k;
        return 0.0;
    }

    // Exact QSA KV footprint for active KV format (FP16/BF16: 22 KiB/tok, K8: 16.59 KiB/tok, KV8: 11.17 KiB/tok).
    const size_t kv_bytes_per_tok = (size_t)n_qsa_active * m4_kv_bytes_per_tok_layer(s->kv_fmt);
    const size_t extra_kv_bytes   = (size_t)bucket_4k * 4096ULL * kv_bytes_per_tok;
    double keep_ratio = 1.0;
    if (bucket_4k > 0) {
        keep_ratio = (extra_kv_bytes < total_slru_bytes)
            ? (1.0 - (double)extra_kv_bytes / (double)total_slru_bytes)
            : 0.45;
        keep_ratio = std::max(0.45, std::min(1.0, keep_ratio));
    }

    int target_caps[40];
    bool need_evict = false;
    for (int il = 0; il < 40; il++) {
        const auto &lru = eng->layer_lru[il];
        int cap = (bucket_4k == 0)
            ? lru.n_slots
            : std::max(std::min(24, lru.n_slots), (int)floor((double)lru.n_slots * keep_ratio));
        target_caps[il] = cap;
        if (lru.n_filled > cap) need_evict = true;
    }

    double t0 = CFAbsoluteTimeGetCurrent();
    const double wired_pre = q4h_m4_system_wired_frac();
    // Unmap Metal/IOGPU MTLBuffer views referencing the SLRU slab BEFORE MADV_FREE_REUSABLE so
    // the kernel actually unwires evicted cold-tail pages from vm_page_wire_count (preventing fc-thrashing)!
    // Subsequent decode cycles lazily rebuild per-layer s->decode_slabs[il] covering ONLY [0..keep_n).
    @autoreleasepool {
        auto *ms = (q4_m4_state *)eng->m4_state;
        if (ms) {
            m4_end_decode_residency(ms);
            for (int il = 0; il < 40; il++) {
                ms->decode_slabs[il] = nil;
                ms->decode_windows[il].clear();
            }
            if (ms->decode_layer_views && !eng->all_experts_resident && eng->buf_slru) {
                eng->buf_slru = nil;
            }
        }
    }
    std::atomic<size_t> reclaimed_bytes{0};
    std::atomic<size_t> unlocked_bytes{0};
    std::atomic<int>    evicted_slots_total{0};

    if (need_evict) {
        // Quiesce async readers & GPU encoders before compacting SLRU slots.
        m4_join_ple(s);
        if (s->decode_reads) dispatch_group_wait(s->decode_reads, DISPATCH_TIME_FOREVER);
        if (s->mtp_load)     dispatch_group_wait(s->mtp_load, DISPATCH_TIME_FOREVER);
        if (s->next_reads) {
            s->next_reads->cancel_and_join_all();
            s->next_route.layer = -1;
        }
        if (s->pending_shexp_cb) { [s->pending_shexp_cb waitUntilCompleted]; s->pending_shexp_cb = nil; }
        m4_amx_shexp_wait(s); if (s->pending_moe_cb)   { [s->pending_moe_cb waitUntilCompleted];   s->pending_moe_cb = nil; }

        // Keep active hot SLRU slots pinned: only munlock the evicted tail page range [p0, p1)
        // right before MADV_FREE_REUSABLE instead of unpinning the entire SLRU slab.
        const bool whole_slab_locked = ((s->lock_slab & 2) != 0) &&
            s->lock_active.load(std::memory_order_acquire);
        const uintptr_t page_sz = (vm_page_size > 0) ? (uintptr_t)vm_page_size : 16384ULL;
        const uintptr_t page_mask = page_sz - 1ULL;

        std::atomic<size_t> *rec_p = &reclaimed_bytes;
        std::atomic<size_t> *ul_p  = &unlocked_bytes;
        std::atomic<int>    *ev_p  = &evicted_slots_total;
        const int *caps_p = target_caps;
        dispatch_apply(40, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t il_sz) {
            int il = (int)il_sz;
            const auto &L = eng->layers[il];
            auto &lru = eng->layer_lru[il];
            const int keep_n = caps_p[il];
            const int old_filled = lru.n_filled;
            if (old_filled <= keep_n) return;

            struct SlotScore { int slot; float score; };
            SlotScore sc[Q4_N_EXP];
            for (int si = 0; si < old_filled; si++) {
                int e = lru.key_of[si];
                float v = 0.0f;
                if (e >= 0 && e < Q4_N_EXP) {
                    v = lru.crf[e];
                    if (lru.last_use[e] >= 0) {
                        float dt = (float)(lru.clock - lru.last_use[e]);
                        if (dt > 0.0f) v *= exp2f(-dt / layer_class_lru::CRF_HALF_LIFE);
                    }
                }
                sc[si] = { si, v };
            }
            std::nth_element(sc, sc + keep_n, sc + old_filled, [](const SlotScore &a, const SlotScore &b) {
                return a.score > b.score;
            });

            bool is_keep[Q4_N_EXP] = {};
            for (int i = 0; i < keep_n; i++) is_keep[sc[i].slot] = true;

            uint8_t *slab = (uint8_t *)eng->slru_mem + L.slab_byte_off;
            const size_t sb = L.slot_bytes;
            int cold_idx = 0;
            for (int hot_s = keep_n; hot_s < old_filled; hot_s++) {
                if (!is_keep[hot_s]) {
                    int old_e = lru.key_of[hot_s];
                    if (old_e >= 0) lru.slot_of[old_e] = -1;
                    lru.key_of[hot_s] = -1;
                    continue;
                }
                while (cold_idx < keep_n && is_keep[cold_idx]) cold_idx++;
                if (cold_idx >= keep_n) break;
                int cold_e = lru.key_of[cold_idx];
                int hot_e  = lru.key_of[hot_s];
                if (cold_e >= 0) lru.slot_of[cold_e] = -1;
                memcpy(slab + (size_t)cold_idx * sb, slab + (size_t)hot_s * sb, sb);
                lru.key_of[cold_idx] = hot_e;
                if (hot_e >= 0) lru.slot_of[hot_e] = cold_idx;
                lru.key_of[hot_s] = -1;
                is_keep[cold_idx] = true;
                cold_idx++;
            }

            struct KeptSlot { int slot; int cls; int64_t last_use; };
            KeptSlot kept[Q4_N_EXP];
            int n_kept_valid = 0;
            for (int c = 0; c < layer_class_lru::N_CLASS; c++) { lru.head[c] = -1; lru.tail[c] = -1; }
            for (int si = 0; si < lru.n_slots; si++) { lru.prev[si] = -1; lru.next[si] = -1; lru.list_of[si] = -1; }
            for (int si = 0; si < keep_n; si++) {
                int e = lru.key_of[si];
                if (e < 0 || e >= Q4_N_EXP) continue;
                float v = lru.crf[e];
                if (lru.last_use[e] >= 0) {
                    float dt = (float)(lru.clock - lru.last_use[e]);
                    if (dt > 0.0f) v *= exp2f(-dt / layer_class_lru::CRF_HALF_LIFE);
                }
                kept[n_kept_valid++] = { si, lru.crf_to_class(v), lru.last_use[e] };
            }
            std::sort(kept, kept + n_kept_valid, [](const KeptSlot &a, const KeptSlot &b) {
                return a.last_use < b.last_use;
            });
            for (int i = 0; i < n_kept_valid; i++) {
                lru.push_tail(kept[i].cls, kept[i].slot);
            }
            lru.n_filled = keep_n;

            uintptr_t p0 = ((uintptr_t)(slab + (size_t)keep_n * sb) + page_mask) & ~page_mask;
            uintptr_t p1 = ((uintptr_t)(slab + (size_t)old_filled * sb)) & ~page_mask;
            const int prev_locked = s->lock_slots[il];
            if (p1 > p0) {
                size_t len = (size_t)(p1 - p0);
                if (whole_slab_locked || prev_locked > keep_n) {
                    uintptr_t p_lock_end = whole_slab_locked
                        ? p1
                        : std::min(p1, ((uintptr_t)(slab + (size_t)prev_locked * sb) + page_mask) & ~page_mask);
                    if (p_lock_end > p0) {
                        size_t ul_len = (size_t)(p_lock_end - p0);
                        ::munlock((void *)p0, ul_len);
                        ul_p->fetch_add(ul_len, std::memory_order_relaxed);
                    }
                }
                ::madvise((void *)p0, len, MADV_FREE_REUSABLE);
                rec_p->fetch_add(len, std::memory_order_relaxed);
            }
            if (prev_locked > keep_n) {
                s->lock_slots[il] = keep_n;
            }
            ev_p->fetch_add(old_filled - keep_n, std::memory_order_relaxed);
        });

        const size_t ul_total = unlocked_bytes.load(std::memory_order_relaxed);
        if (ul_total > 0) {
            s->lock_bytes = (ul_total < s->lock_bytes) ? (s->lock_bytes - ul_total) : 0;
            bool any_locked_slots = false;
            for (int il = 0; il < 40; il++) {
                if (s->lock_slots[il] > 0) { any_locked_slots = true; break; }
            }
            if (s->lock_bytes == 0 && !any_locked_slots && !whole_slab_locked) {
                s->lock_active.store(false, std::memory_order_release);
            }
        }
    }

    int active_total = 0;
    const bool under_pressure_cap = (s->slru_soft_cap_until > 0.0);
    for (int il = 0; il < 40; il++) {
        auto &lru = eng->layer_lru[il];
        const int cap = target_caps[il];
        s->slru_kv_cap_slots[il] = (bucket_4k > 0) ? cap : 0;
        const int cur = (lru.active_slots > 0 && lru.active_slots <= lru.n_slots) ? lru.active_slots : lru.n_slots;
        if (bucket_4k > 0) {
            lru.active_slots = under_pressure_cap ? std::min(cur, cap) : cap;
        } else if (!under_pressure_cap) {
            lru.active_slots = lru.n_slots;
        }
        active_total += lru.active_slots;
    }
    s->slru_kv_share_bucket = bucket_4k;

    const double dt_ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    const double rec_mb = reclaimed_bytes.load() / 1048576.0;
    const double ul_mb = unlocked_bytes.load() / 1048576.0;
    printf("[q4h_kv_share] pos=%d (extra_kv=%.0f MiB) -> SLRU active=%d/%d slots (evicted=%d, unlocked=%.0f MiB, reclaimed=%.0f MiB in %.1f ms)\n",
           clamped_pos, extra_kv_bytes / 1048576.0, active_total, total_slots,
           evicted_slots_total.load(), ul_mb, rec_mb, dt_ms);
    fflush(stdout);
    return rec_mb;
}

void q4h_m4_maybe_relax_slru_cap(q4h_engine_t *eng) {
    if (!eng || !eng->m4_state || eng->all_experts_resident) return;
    auto *s = (q4_m4_state *)eng->m4_state;
    if (s->slru_soft_cap_until <= 0.0) return;
    const double now = CFAbsoluteTimeGetCurrent();
    if (now < s->slru_soft_cap_until) return;
    const size_t avail = m4_avail_memory_bytes();
    const double wired = q4h_m4_system_wired_frac();
    // Step active_slots back up gradually (+12% every 45s) when both headroom (>= 2000 MiB)
    // and kernel wired (< 68%) are healthy. Never exceed the active KV-sharing cap above 16K.
    if (avail >= (2000ULL << 20) && wired < 0.68) {
        bool all_full = true;
        int new_active_total = 0, cap_total = 0;
        for (int il = 0; il < 40; il++) {
            auto &lru = eng->layer_lru[il];
            const int kv_lim = (s->slru_kv_cap_slots[il] > 0 && s->slru_kv_cap_slots[il] < lru.n_slots)
                             ? s->slru_kv_cap_slots[il] : lru.n_slots;
            int cur = (lru.active_slots > 0 && lru.active_slots <= lru.n_slots) ? lru.active_slots : lru.n_slots;
            if (cur < kv_lim) {
                int step = std::max(1, (int)ceil((double)lru.n_slots * 0.12));
                cur = std::min(kv_lim, cur + step);
                lru.active_slots = cur;
            }
            if (cur < kv_lim) all_full = false;
            new_active_total += cur;
            cap_total += kv_lim;
        }
        s->slru_soft_cap_until = all_full ? 0.0 : (now + 45.0);
        printf("[q4h_slru_cap] stepped soft cap -> %d/%d slots (avail=%.0f MiB)\n",
               new_active_total, cap_total, avail / 1048576.0);
        fflush(stdout);
    } else {
        s->slru_soft_cap_until = now + 45.0;
    }
}

void q4h_m4_slru_fill_info(q4h_engine_t *eng, int *out_filled, int *out_active, int *out_total) {
    int f = 0, a = 0, t = 0;
    if (eng) {
        if (eng->mmap_direct_experts) {
            f = a = t = 40 * Q4_N_EXP;
        } else {
            for (int il = 0; il < 40; il++) {
                const auto &lru = eng->layer_lru[il];
                f += lru.n_filled;
                a += (lru.active_slots > 0 && lru.active_slots <= lru.n_slots) ? lru.active_slots : lru.n_slots;
                t += lru.n_slots;
            }
        }
    }
    if (out_filled) *out_filled = f;
    if (out_active) *out_active = a;
    if (out_total)  *out_total  = t;
}

void q4h_m4_unlock_slab(q4h_engine_t *eng) {
    if (!eng || eng->all_experts_resident || !eng->slru_mem) return;
    auto *s = (q4_m4_state *)eng->m4_state;
    const bool had_pins = s && (s->lock_active.load(std::memory_order_acquire) || s->lock_bytes > 0);
    const double prev_mb = s ? (s->lock_bytes / 1048576.0) : 0.0;
    m4_unlock_slab_now(eng, s, /*pause_until_prefill=*/true);
    if (had_pins) {
        printf("[q4h_m4] unlocked pinned SLRU slab (%.1f MiB) | avail=%.0f MiB\n",
               prev_mb, m4_avail_memory_bytes() / 1048576.0);
        fflush(stdout);
    }
}

static inline bool m4_want_chain_gpu_trunk(const q4_m4_state *s) {
    if (!s || s->ane_shexp_launch) return false;
    const char *chain = getenv("Q4H_CHAIN_GPU_TRUNK");
    // Default ON whenever GPU shared experts are active (fuses MoE(L) + Trunk(L+1) into 1 CB
    // across all contiguous GPU transitions); Q4H_CHAIN_GPU_TRUNK=0 still disables for A/B tests.
    return !chain || strcmp(chain, "0") != 0;
}

static void m4_activate_chat_preempt_prefetch(q4h_engine_t *eng, q4_m4_state *s) {
    if (!eng || !s || s->chat_prefetch_mode <= 0 || eng->all_experts_resident) return;
    if (s->next_reads || s->next_route.logits) return;
    if (getenv("Q4H_NEXT_MISSES") || getenv("Q4H_NEXT_HITS")) return;
    if (s->decode_reads || s->evicted.enabled || s->staging.data) return;
    const bool wide_d2   = (s->chat_prefetch_mode >= 3);
    const bool d1_always = (s->chat_prefetch_mode == 2);
    const char *cap_env = getenv("Q4H_NEXT_CAP");
    const int cap = cap_env ? std::clamp(atoi(cap_env), 1, M4NextReads::capacity) : (wide_d2 ? 8 : 6);
    const int ahead = wide_d2 ? 2 : 1;
    auto reads = std::make_unique<M4NextReads>();
    if (!reads->allocate(cap, ahead)) return;
    auto &pc = *reads->preempt;
    pc.mode = 1;                    // targeted false-positive cancel + D2 cross-bank pause-and-resume
    // D1 has ~88-95% hit rate (most planes never cancel), so whole-plane pread (chunk=0)
    // cuts syscalls 3x and avoids CPU contention with ANE GDN; D2 Wide (~75% hit) keeps 128 KiB chunks.
    const char *ck_env = getenv("Q4H_NEXT_CHUNK_KB");
    pc.chunk_bytes = ck_env ? (size_t(std::clamp(atoi(ck_env), 0, 1024)) * 1024) : (wide_d2 ? (128 * 1024) : 0);
    pc.workers = 4;                 // 4 workers saturate NVMe QD without starving ANE GDN or P-cores
    // Always use QOS_CLASS_USER_INITIATED (iopol=1) rather than QOS_CLASS_UTILITY (iopol=2)
    // in interactive chat: under tight memory (<900 MB avail), XNU starves UTILITY/IOPOL_UTILITY
    // threads for seconds, causing priority inversion when demand join() waits on them.
    pc.iopol = 1;
    const char *adapt = getenv("Q4H_NEXT_ADAPTIVE");
    // mode=1 (D1 Adaptive): pure-EMA gate ON (starts idle at 2.0, engages >2.60, disengages <2.10) — zero warm overhead, +10-18% heavy SSD.
    // mode=2 (D1 Always 82%): steady always-on cadence (adaptive OFF) + vacant zero-copy cold fill.
    // mode=3 (D2 Wide): 2-layer lookahead with adaptive gate ON.
    pc.adaptive_enabled = adapt ? (strcmp(adapt, "0") != 0) : !d1_always;
    pc.adaptive_active = !pc.adaptive_enabled;
    pc.adaptive_miss_ema = 2.0f;
    reads->predictor = std::make_unique<q4_predict::History>();
    reads->predictor->wide = wide_d2;
    reads->predictor->model = wide_d2 ? &q4_predict::distance_two : &q4_predict::twelve;
    int prob_pct = d1_always ? 82 : (wide_d2 ? 0 : 91);
    if (const char *prob = getenv("Q4H_NEXT_PROB")) {
        prob_pct = std::clamp(atoi(prob), 50, 99);
    }
    if (prob_pct >= 50 && prob_pct <= 99 && (d1_always || getenv("Q4H_NEXT_PROB"))) {
        const float pf = float(prob_pct) / 100.f;
        reads->predictor->custom_cutoff = std::log(pf / (1.f - pf));
        reads->predictor->has_custom_cutoff = true;
    }
    const char *vac_env = getenv("Q4H_NEXT_VACANT");
    // mode=2 enables zero-copy vacant SLRU writes during cold fill; Q4H_NEXT_VACANT=0/1 overrides.
    reads->vacant = (ahead == 1) && (vac_env ? !strcmp(vac_env, "1") : d1_always);
    reads->demand_group = dispatch_group_create();
    s->chain_gpu_trunk = m4_want_chain_gpu_trunk(s);
    const char *fence_env = getenv("Q4H_DEMAND_FENCE");
    const bool want_fence = (!fence_env || strcmp(fence_env, "0") != 0);
    if (want_fence && s->chain_gpu_trunk && reads->demand_group) {
        reads->fence.event = [eng->dev newSharedEvent];
    }
    id<MTLBuffer> logits = [eng->dev newBufferWithLength:Q4_N_EXP * M4_MAX_VERIFY_T * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
    if (!logits || !reads->demand_group) return;
    s->next_route = {};
    s->next_route.limit = cap;
    s->next_route.logits = logits;
    s->next_reads = std::move(reads);
    printf("[q4h_m4] preempt prefetch active: mode=%d (D%d %s cap=%d prob=%d%% vac=%d chunk=%zuKB workers=%d iopol=%d chain=%d fence=%d adaptive=%d)\n",
           s->chat_prefetch_mode, ahead, wide_d2 ? "wide_d2" : "history12", cap, prob_pct,
           s->next_reads->vacant ? 1 : 0, pc.chunk_bytes / 1024, pc.workers, pc.iopol,
           s->chain_gpu_trunk ? 1 : 0, s->next_reads->fence.event ? 1 : 0, pc.adaptive_enabled ? 1 : 0);
    fflush(stdout);
}

void q4h_m4_set_preempt_prefetch(q4h_engine_t *eng, int mode) {
    if (!eng || !eng->m4_state) return;
    if (getenv("Q4H_NEXT_MISSES") || getenv("Q4H_NEXT_HITS")) return;
    auto *s = (q4_m4_state *)eng->m4_state;
    const int clamped = std::clamp(mode, 0, 3);
    if (s->chat_prefetch_mode == clamped && ((clamped == 0) == (!s->next_reads))) return;
    s->chat_prefetch_mode = clamped;
    s->next_reads.reset();
    s->next_route = {};
    if (clamped > 0) {
        m4_activate_chat_preempt_prefetch(eng, s);
    } else {
        printf("[q4h_m4] preempt prefetch disabled\n");
        fflush(stdout);
    }
}

void q4h_m4_set_lock_slab(q4h_engine_t *eng, int mode, int cap_mib) {
    if (!eng || !eng->m4_state || eng->all_experts_resident) return;
    auto *s = (q4_m4_state *)eng->m4_state;
    // Explicit env var always wins for CLI benchmarks.
    if (getenv("Q4H_LOCK_SLAB")) return;
    if (mode <= 0) {
        m4_unlock_slab_now(eng, s, /*pause_until_prefill=*/false);
        s->lock_slab = 0;
        return;
    }
    s->lock_slab = mode;
    if (!getenv("Q4H_LOCK_CAP_MIB") && cap_mib > 0) {
        // Keep mlock strictly bounded on 12 GB iOS so kernel wired RAM never approaches
        // system-wide vm-pageshortage (Metal + CoreAI ANE + iOS base already wire ~5-6 GB).
        const size_t safe_cap_mib = 1600;
        const size_t max_by_slru = (size_t)((double)eng->slru_bytes * 0.50);
        const size_t req = std::min<size_t>(size_t(cap_mib), safe_cap_mib) << 20;
        s->lock_cap = max_by_slru > 0 ? std::min(req, max_by_slru) : req;
    }
    s->lock_paused = false;
    s->lock_fail = 0;
    s->lock_last_errno = 0;
}

double q4h_m4_system_wired_frac(void) {
    const uint64_t total = [NSProcessInfo processInfo].physicalMemory;
    if (total == 0) return 0.0;
    vm_statistics64_data_t vm = {};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) != KERN_SUCCESS) {
        return 0.0;
    }
    const double wired = (double)vm.wire_count * (double)vm_page_size;
    return wired / (double)total;
}

bool q4h_m4_hybrid_retrieval_drafts(const q4h_engine_t *eng) {
    auto *s = eng ? (const q4_m4_state *)eng->m4_state : nullptr;
    return s && s->retrieval_drafts && s->draft_vocab.weights != nil;
}

bool q4h_m4_hybrid_split_verify(const q4h_engine_t *eng, int rows) {
    auto *s = eng ? (const q4_m4_state *)eng->m4_state : nullptr;
    if (!s || rows < 7 || rows > M4_MAX_VERIFY_T || s->ane_layer_mask != 1 ||
        s->ane_shexp_launch || eng->all_experts_resident || !s->has_nax) return false;
#if Q4H_ROUTE_TRACE
    if (s->route_trace.stream && rows > s->route_trace.max_rows) return false;
#endif
    // No active expert can be evicted within a verification batch.
    for (int il = 0; il < 40; ++il)
        if (eng->layer_lru[il].n_slots < rows * Q4_TOP_K) return false;
    return true;
}

void q4h_m4_hybrid_plan_passage(q4h_engine_t *eng, const int32_t *tokens, int n) {
    auto *s = eng ? (q4_m4_state *)eng->m4_state : nullptr;
    if (!s || !s->duo_long || !s->pf_duo_two_pass || !s->pf_seed_limit ||
        s->pf_borrowed_slru || s->pf_n_bufs != 2 || s->pf_remaining != n) return;
    const char *mode = getenv("Q4H_PREFILL_PASSAGE");
    if (!mode && s->retrieval_drafts) mode = "2";
    if (!mode || (strcmp(mode, "1") && strcmp(mode, "2"))) return;
    auto plan = std::make_unique<M4PassageSeed>();
    plan->rerank_only = mode[0] == '2';
    if (plan->plan(tokens, n, s->pf_seed_window)) s->pf_passage = std::move(plan);
}

int q4h_m4_hybrid_prefill_begin(q4h_engine_t *eng, int n_tokens, bool *out_use_seq_pf) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || n_tokens <= 0) { if (out_use_seq_pf) *out_use_seq_pf = false; return M4_MAX_T; }
    m4_finish_unwaited(s);
    if (s->nax_qsa_sparse) {   // decide once per fresh context: index (and sparse QSA) only for long prompts
        bool fresh = true;
        for (int qi = 0; qi < 10; ++qi) fresh = fresh && s->m3u_qsa_idx[qi].filled == 0;
        if (fresh) s->nax_qsa_idx_skip = n_tokens < s->nax_qsa_idx_min_prompt;
    }
    m4_end_decode_residency(s);
    for (auto &p : s->tail_planes) p = {};
    // The mask changes during streamed prefill. Check the decode configuration
    // here, before Swift temporarily enables all thirty recurrent layers.
    s->tail_layers = s->ane_layer_mask == 1 && !s->ane_shexp_launch ?
        M4RouterSeed::parse_limit(getenv("Q4H_RETAIN_EXPERT_TAIL"), 2) : 0;
    s->draft_vocab = {};
    if (s->kv_tail && s->duo_long && n_tokens >= 8192 && m4_avail_memory_bytes() > (1536ULL << 20)) {
        if (const char *tiles = getenv("Q4H_KV_TAIL_TILES"))
            m4_size_kv_tail(eng->dev, s, atoi(tiles));
    }
    // Only a prompt long enough to borrow cache memory as scratch needs the
    // pins released. Short follow-up turns keep them (and re-enable pinning if paused by background/trim).
    if (s->lock_slab && eng->slru_mem) {
        if (n_tokens >= 512) {
            m4_unlock_slab_now(eng, s, /*pause_until_prefill=*/false);
            s->lock_paused = false;
        } else if (s->lock_paused && !s->pf_borrowed_slru) {
            // Returning to foreground after background unlock: allow fresh fill-pinning if headroom is healthy.
            s->lock_paused = false;
            s->lock_fail = 0;
            s->lock_last_errno = 0;
        }
    }
    memset(s->site_ms, 0, sizeof(s->site_ms));
    { std::lock_guard<std::mutex> hold(g_q4h_cb_mu); g_q4h_cb_iv.clear(); }
    m4_log_mem("pf_begin_entry");
    s->pf_passage.reset();
    s->pf_router_seed = {};
    s->shared_schedule = {};
    s->chain_gpu_trunk = false;
    s->pf_remaining = n_tokens;
    s->pf_active = true;
    m4_trim39_begin(s, n_tokens);
    s->expert_io = {};
    s->next_reads.reset();
    s->next_route = {};
    s->draft_router = {};
    s->pf_duo_two_pass = false;
    s->pf_ple_trimmed = false;
    s->pf_seeded_bytes = 0;
    memset(s->pf_seeded_slots, 0, sizeof(s->pf_seeded_slots));
    s->pf_packed_tiles = 0;
    s->pf_trunk_type_ms[0] = s->pf_trunk_type_ms[1] = 0;
    s->pf_handoff_bytes = 0;
    const char *seed_limit = getenv("Q4H_PREFILL_SEED");
    // Short prompts are more sensitive to the cost of touching cold cache
    // pages. Reserve the automatic read/copy tradeoff for long prefill.
    s->pf_seed_limit = seed_limit ? std::max(0, std::min(128, atoi(seed_limit)))
                                  : (n_tokens >= 8192 ? 48 : 0);
    const char *window = getenv("Q4H_PREFILL_SEED_WINDOW");
    s->pf_seed_window = window ? std::clamp(atoi(window), 1, 256) : 40;
    s->pf_seed_reserve = 2048ULL << 20;
    double t_alloc0 = CFAbsoluteTimeGetCurrent();
    int step_cap = M4_MAX_T;
    bool use_seq_pf = false;
    s->pf_borrow_start = 0;
    s->pf_borrow_len   = 0;

    if (n_tokens >= 192) {
        size_t avail = m4_avail_memory_bytes();
        constexpr size_t kGuard = 256ULL * 1024ULL * 1024ULL;
        auto scr_delta_bytes = [&](int cap) -> size_t {
            size_t per_tok = eng->has_nax ? (205ULL * 1024ULL) : (295ULL * 1024ULL);
            return (size_t)std::max(0, cap - M4_MAX_T) * per_tok;
        };
        // Each sequential pass streams every expert slab. Only expand in the
        // borrowed arena on a cold start with room for the p128 IOSurfaces,
        // the next Core AI bundle, KV growth and the mapped dense weights.
        // A (token << 3 | k) pair can now exceed 16 bits. Per-expert
        // counts are still 16-bit since top-k selects each expert once.
        constexpr int kWide = 6144, kMaxWide = 8960;
        static_assert(kMaxWide <= UINT16_MAX, "per-expert counter overflow");
        int max_want = std::min(M4_PREFILL_MAX_T, ((n_tokens + 63) & ~63));
        const int cands[] = { M4_PREFILL_MAX_T, 2560, 2112, 1280, 512, 256 };
        if (eng->all_experts_resident) {
            const char *rc_env = getenv("Q4H_RESIDENT_PF_CAP");
            const uint64_t phys_mem = [NSProcessInfo processInfo].physicalMemory;
            // On macOS m4_avail_memory_bytes() returns a constant 4 GiB, so check physicalMemory.
            // 8192-tok chunks measured +4.2..6.7% on 80-core M5 Ultra (halving 64K chunks 16->8),
            // whereas 40-core M5 Max is faster at 4224 (better SLC fit and ~1 GB lower footprint).
            const int res_max = rc_env
                ? std::clamp(atoi(rc_env), 256, kMaxWide)
                : ((s->is_ultra && eng->has_nax && phys_mem >= (64ULL << 30)) ? 8192 : M4_PREFILL_MAX_T);
            int res_want = std::min(res_max, ((n_tokens + 63) & ~63));
            const int res_cands[] = { res_max, M4_PREFILL_MAX_T, 2560, 2112, 1280, 512, 256 };
            for (int c : res_cands) {
                int cap = std::min(c, res_want);
                if (cap > M4_MAX_T && avail >= scr_delta_bytes(cap) + kGuard) { step_cap = cap; break; }
            }
            if (step_cap > M4_PREFILL_MAX_T) {
                static int last_wide_cap = 0;
                if (step_cap != last_wide_cap) {
                    last_wide_cap = step_cap;
                    printf("[q4h_m4] wide resident prefill chunk cap=%d (Q4H_RESIDENT_PF_CAP)\n", step_cap);
                }
            }
            if (step_cap > M4_MAX_T) m4_set_scratch_cap(eng, s, step_cap);
        } else {
            if (s->pf_max_layer_sz == 0) s->pf_max_layer_sz = m4_compute_max_pf_layer_bytes(eng);
            size_t pf1 = s->pf_max_layer_sz;
            constexpr size_t kSeqPfMargin = 1280ULL * 1024ULL * 1024ULL;
            constexpr size_t kBankBytes   = 96ULL   * 1024ULL * 1024ULL;
            constexpr size_t kBankMargin  = 256ULL  * 1024ULL * 1024ULL;
            int want_pf = 0;
            uint8_t *borrowed_scr_ptr = nullptr;
            size_t   borrowed_scr_cap = 0;
            int      n_slru_inv       = 0;
            const int min_seq_pf_cap = std::min(max_want, 1280);

            if (n_tokens >= 512 && eng->slru_mem != nullptr) {
                // Only widen automatically when two passes replace three,
                // the expert cache is cold and no existing slots must move.
                const char *two = getenv("Q4H_PF_TWO_PASS");
                const char *independent = getenv("Q4H_PF_INDEPENDENT");
                bool empty = s->pf_seed_limit && n_tokens >= 8192;
                for (int il = 0; il < 40 && empty; ++il) empty = !eng->layer_lru[il].n_filled;
                const bool auto_two = s->duo_defaults && s->has_nax && empty &&
                    n_tokens > 2 * kWide && n_tokens <= 2 * kMaxWide &&
                    (!two || atoi(two)) && (!independent || atoi(independent));
                int wide = 0;
                if (n_tokens > M4_PREFILL_MAX_T && eng->has_nax) {
                    const bool larger = two ? atoi(two) != 0 : auto_two;
                    for (int limit : { kMaxWide, kWide }) {
                        if (limit == kMaxWide && !larger) continue;
                        int passes = (n_tokens + limit - 1) / limit;
                        int cap = ((n_tokens + passes - 1) / passes + 127) & ~127;
                        if (cap <= M4_PREFILL_MAX_T) continue;
                        size_t need = 2 * pf1 + m4_compute_scratch_arena_bytes(eng, cap);
                        if (s->pf_sh_count)
                            printf("[q4h_hybrid_pf] shared scratch cap=%d need=%.1f MiB headroom=%.1f MiB\n",
                                   cap, need / 1048576., (double(avail) - need) / 1048576.);
                        if (eng->slru_bytes >= need && avail >= need + (3072ULL << 20)) {
                            wide = cap;
                            break;
                        }
                    }
                }
                // With an empty expert cache, independent reclaimable buffers
                // can leave all 40 layers available to seed on the last pass.
                const bool use_duo = auto_two && wide > kWide;
                const bool cold = empty && (independent ? atoi(independent) != 0 : use_duo);
                size_t reserve = s->pf_seed_reserve;
                if (cold && eng->has_nax) {
                    if (const char *value = getenv("Q4H_PREFILL_RESERVE_MIB")) {
                        int mib = atoi(value);
                        if (mib >= 1280 && mib < 2048) reserve = size_t(mib) << 20;
                    } else if (use_duo) {
                        reserve = 1280ULL << 20;
                    }
                }
                // Leave room for the first layers to seed. Never relax the
                // 3 GiB wide-pass guard, even with a smaller copy reserve.
                const size_t independent_margin = std::max<size_t>(3072ULL << 20, reserve + (1408ULL << 20));
                for (int c : { wide, M4_PREFILL_MAX_T, 2560, 2112, 1280, 512, 256 }) {
                    int cap = (c == wide) ? wide : std::min(c, max_want);
                    if (cap < min_seq_pf_cap) continue;
                    size_t scr_arena = m4_compute_scratch_arena_bytes(eng, cap);
                    size_t need = 2 * pf1 + scr_arena;
                    if (cold && avail >= need + independent_margin) {
                        step_cap = cap;
                        want_pf = 2;
                        // Only a cold, independent arena can opt into a smaller
                        // reserve. Check headroom again before every layer copy.
                        s->pf_seed_reserve = reserve;
                        s->pf_duo_two_pass = use_duo;
                        if (use_duo && !seed_limit) s->pf_seed_limit = s->duo_tail ? 96 : (s->duo_long ? 80 : 64);
                        if (use_duo) printf("[q4h_hybrid_pf] cold seed limit=%d\n", s->pf_seed_limit);
                        if (use_duo && s->duo_long) {
                            const char *near = getenv("Q4H_PREFILL_NEAR");
                            s->pf_router_seed.extra_limit = near ? M4RouterSeed::parse_limit(near) :
                                                                   (s->retrieval_drafts ? 4 : 0);
                            s->pf_router_seed.fill_percent = M4RouterSeed::parse_limit(getenv("Q4H_PREFILL_FILL_PCT"), 100);
                        }
                        s->pf_borrow_start = eng->slru_bytes;
                        break;
                    }
                    if (eng->slru_bytes >= need) {
                        size_t borrow_start = (eng->slru_bytes - need) & ~16383ULL;
                        // Evict low-frequency/cold SLRU slots (keeping hot decode experts!) so iOS keeps >= 3.6 GiB free!
                        m4_slru_trim_cold_for_prefill(eng, borrow_start, 3600ULL * 1024ULL * 1024ULL);
                        avail = m4_avail_memory_bytes();
                        for (int il = 0; il < 40; il++) {
                            size_t end_off = eng->layers[il].slab_byte_off +
                                             (size_t)eng->layer_lru[il].n_slots * eng->layers[il].slot_bytes;
                            if (end_off > borrow_start) {
                                if (eng->layer_lru[il].n_filled > 0) n_slru_inv++;
                                eng->layer_lru[il].init(eng->layer_lru[il].n_slots);
                            }
                        }
                        uint8_t *bptr = (uint8_t *)eng->slru_mem + borrow_start;
                        m4_unlock_slab_now(eng, s, /*pause_until_prefill=*/true);
                        s->pf_borrowed_slru = true;
                        int got = m4_pf_alloc(eng, s, 2, bptr);
                        if (got == 2) {
                            step_cap = cap;
                            want_pf = 2;
                            use_seq_pf = true;
                            borrowed_scr_ptr = bptr + 2 * pf1;
                            borrowed_scr_cap = scr_arena;
                            s->pf_borrow_start = borrow_start;
                            s->pf_borrow_len   = (eng->slru_bytes - borrow_start) & ~16383ULL;
                        } else {
                            m4_pf_release(s);
                            s->pf_borrowed_slru = false;
                        }
                        break;
                    }
                }
            }
            if (want_pf == 0) {
                for (int c : cands) {
                    int cap = std::min(c, max_want);
                    if (cap < min_seq_pf_cap) continue;
                    size_t scr = scr_delta_bytes(cap);
                    if (avail >= 2 * pf1 + scr + kSeqPfMargin) { step_cap = cap; want_pf = 2; break; }
                }
            }
            if (want_pf == 0) {
                for (int c : cands) {
                    int cap = std::min(c, max_want);
                    if (cap < 256) continue;
                    size_t scr = scr_delta_bytes(cap);
                    if (avail >= kBankBytes + scr + kBankMargin) { step_cap = cap; break; }
                }
            }
            if (want_pf > 0 && !s->pf_borrowed_slru) {
                int got = m4_pf_alloc(eng, s, want_pf);
                use_seq_pf = (got > 0);
            }
            if (step_cap > M4_MAX_T) {
                char ebuf[128];
                snprintf(ebuf, sizeof(ebuf), "(pf1=%.1fMiB scr=%.1fMiB borrow=%.1fMiB)",
                         pf1 / 1048576.0, borrowed_scr_cap / 1048576.0, s->pf_borrow_len / 1048576.0);
                m4_log_mem("pf_after_pf_alloc", ebuf);
                m4_set_scratch_cap(eng, s, step_cap, borrowed_scr_ptr, borrowed_scr_cap);
                m4_log_mem("pf_after_scratch");
            }
            double alloc_ms = (CFAbsoluteTimeGetCurrent() - t_alloc0) * 1000.0;
            printf("[q4h_hybrid_pf] n_tok=%d step_cap=%d seq_pf=%d (bufs=%d, borrow=%d inv=%dL, nax=%d, avail=%.0f MiB, alloc=%.1f ms)\n",
                   n_tokens, step_cap, (int)use_seq_pf, s->pf_n_bufs, (int)s->pf_borrowed_slru, n_slru_inv, (int)s->has_nax,
                   avail / (1024.0 * 1024.0), alloc_ms);
            fflush(stdout);
        }
    }
    // Load resident draft weights after scratch release when possible,
    // avoiding competition with the main model's expert cache.
    const char *warm = getenv("Q4H_WARM_DECODE");
    s->pf_warm_decode = (warm ? atoi(warm) != 0 : s->pf_duo_two_pass) && s->pf_seed_limit &&
                        s->pf_n_bufs == 2 && !s->pf_borrowed_slru && s->pf_borrow_start;
    if (!s->pf_warm_decode) m4_prime_mtp(eng, s);
    if (out_use_seq_pf) *out_use_seq_pf = use_seq_pf;
    return step_cap;
}

void q4h_m4_hybrid_prefill_end(q4h_engine_t *eng, int n_tokens) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
#if Q4H_ROUTE_TRACE
    s->route_trace.begin(eng);
#endif
    m4_join_ple(s);
    m4_join_mtp(eng, s);
    m4_log_mem("pf_end_entry");
    s->pf_saved_h = nil;
    s->pf_active = false;
    m4_trim39_end(s);
    s->pf_warm_decode = false;
    s->pf_duo_two_pass = false;
    if (s->pf_handoff_bytes)
        printf("[q4h_hybrid_pf] handed off %.1f MiB of hidden states without copying\n",
               s->pf_handoff_bytes / 1048576.0);
    if (s->pf_packed_tiles)
        printf("[q4h_hybrid_pf] packed MoE tiles=%d\n", s->pf_packed_tiles);
    if (s->pf_seeded_bytes)
        printf("[q4h_hybrid_pf] seeded %.1f MiB of decode experts (last %d tokens, reserve %zu MiB)\n",
               s->pf_seeded_bytes / 1048576.0, s->pf_seed_window, s->pf_seed_reserve >> 20);
    if (auto *p = s->pf_passage.get()) {
        printf("[q4h_hybrid_pf] passage rerank_only=%d matches=%d layers=%d extra_slots=%d\n",
               p->rerank_only, p->matches, p->seeded_layers, p->extra_slots);
        s->pf_passage.reset();
    }
    const auto &near = s->pf_router_seed;
    if (near.extra_limit) {
        if (eng->diverse_slots) {
            const auto *filled = s->pf_seeded_slots;
            int regular = 0, overflow = 0;
            for (int i = 0; i < 40; ++i) {
                if (!q4h_diverse_layer(i)) regular += filled[i];
                const int cap = q4h_diverse_layer(i) ? eng->diverse_slots : s->pf_seed_limit;
                overflow += std::max(0, filled[i] - std::min(cap, eng->layer_lru[i].n_slots));
            }
            printf("[q4h_hybrid_pf] diverse seed slots=%d layer0=%d layer14=%d layer39=%d regular=%d overflow=%d\n",
                   eng->diverse_slots, filled[0], filled[14], filled[39], regular, overflow);
        }
        if (near.fill_percent) {
            int filled = 0, capped = 0, overflow = 0;
            for (int il = 0; il < 40; ++il) {
                const int limit = near.initial_limit(eng->layer_lru[il].n_slots, s->pf_seed_limit);
                filled += s->pf_seeded_slots[il];
                capped += limit;
                overflow += std::max(0, s->pf_seeded_slots[il] - limit);
            }
            printf("[q4h_hybrid_pf] proportional seed percent=%d filled=%d cap=%d overflow=%d\n",
                   near.fill_percent, filled, capped, overflow);
        }
        printf("[q4h_hybrid_pf] router seed limit=%d layers=%d extra_slots=%d rank_ms=%.2f\n",
               near.extra_limit, near.layers, near.extra_slots, near.ms);
        s->pf_router_seed = {};
    }
    s->pf_seed_limit = 0;
    s->chain_gpu_trunk = m4_want_chain_gpu_trunk(s);
    if (s->chat_prefetch_mode > 0 && !s->next_reads) {
        m4_activate_chat_preempt_prefetch(eng, s);
    }
    double t_free0 = CFAbsoluteTimeGetCurrent();
    @autoreleasepool {
        m4_amx_shexp_wait(s); if (s->pending_moe_cb)   { [s->pending_moe_cb waitUntilCompleted];   s->pending_moe_cb = nil; }
        if (s->pending_shexp_cb) { [s->pending_shexp_cb waitUntilCompleted]; s->pending_shexp_cb = nil; }
        for (int p = 0; p < 2; p++) {
            for (int k = 0; k < q4_m4_state::M4_IOS_MAX_TILES; k++) s->ios_next_tile_cb[p][k] = nil;
        }
        if (s->pf_n_bufs > 0) m4_pf_release(s);
        m4_miss_banks_release(s);
        // M3 Ultra and the M5 Max (resident, wide GPU) keep the prefill scratch arena: re-allocating and
        // pre-faulting it costs about 30 ms at the start of every 4K prefill.
        if (s->scratch_cap_T > M4_MAX_T && !((s->m3u_opt || s->nax_keep_scratch) && eng->all_experts_resident))
            m4_set_scratch_cap(eng, s, M4_MAX_T);
        if (s->kv_tail) m4_size_kv_tail(eng->dev, s, 0);
        s->pf_borrowed_slru = false;
    }
    m4_log_mem("pf_end_after_rel");
    s->pf_ple_trimmed = false;
    double free_ms = (CFAbsoluteTimeGetCurrent() - t_free0) * 1000.0;
    if (n_tokens >= 192) {
        double t_rw0 = CFAbsoluteTimeGetCurrent();
        if (s->pf_borrow_len > 0 && eng->slru_mem != nullptr) {
            ::madvise((uint8_t *)eng->slru_mem + s->pf_borrow_start, s->pf_borrow_len, MADV_FREE_REUSABLE);
        }
        m4_log_mem("pf_end_after_madv");
        s->pf_borrow_start = 0;
        s->pf_borrow_len   = 0;
        if (!eng->mmap_direct_experts && eng->ple_mmap != nullptr && eng->ple_file_size > 0) {
            ::madvise(eng->ple_mmap, eng->ple_file_size, MADV_DONTNEED);
        }
        size_t ext_pre_rw = 0;
        {
            task_vm_info_data_t vmi;
            mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vmi, &vcnt) == KERN_SUCCESS) {
                ext_pre_rw = (size_t)vmi.external;
            }
        }
        if (ext_pre_rw > 0 && ext_pre_rw < 500ULL * 1024ULL * 1024ULL) {
            m4_warm_dense_mmap(eng, s);
        }
        if (s->lock_slab) {
            if ((s->lock_slab & 2) && eng->slru_mem) s->lock_range(eng->slru_mem, eng->slru_bytes);
            if (s->lock_slab & 8) {
                // Attention reads every cached key and value row on each decode pass.
                const size_t rows = std::min<size_t>(size_t(n_tokens) + 512, size_t(s->max_ctx));
                for (int q = 0; q < M4_N_QSA; ++q)
                    for (id<MTLBuffer> b : {s->qsa_k[q], s->qsa_v[q]})
                        if (b) s->lock_range(b.contents, std::min<size_t>(b.length, rows * 2 * 256 * sizeof(uint16_t)));
            }
            printf("[q4h_m4] slab lock mode=%d MiB=%.1f cap_MiB=%zu failures=%llu errno=%d paused=%d ms=%.2f\n",
                   s->lock_slab, s->lock_bytes / 1048576.0, s->lock_cap >> 20,
                   (unsigned long long)s->lock_fail, s->lock_last_errno, s->lock_paused ? 1 : 0, s->lock_ms);
        }
        if (getenv("Q4H_PROFILE_SITES")) {
            {
                std::lock_guard<std::mutex> hold(g_q4h_cb_mu);
                auto iv = g_q4h_cb_iv;
                std::sort(iv.begin(), iv.end());
                double busy = 0, sum = 0, end = 0, first = iv.empty() ? 0 : iv.front().first, last = 0;
                for (auto [a, b] : iv) {
                    sum += b - a;
                    if (b > end) { busy += b - std::max(a, end); end = b; }
                    last = std::max(last, b);
                }
                printf("[q4h_m4] gpu busy buffers=%zu union_s=%.3f sum_s=%.3f span_s=%.3f\n",
                       iv.size(), busy, sum, last - first);
                // Idle gaps between consecutive command buffers, by size.
                double e2 = 0, g_small = 0, g_mid = 0, g_big = 0, g_max = 0; int n_small = 0, n_mid = 0, n_big = 0;
                for (auto [a2, b2] : iv) {
                    if (e2 > 0 && a2 > e2) {
                        const double g = (a2 - e2) * 1e3;
                        if (g < 0.5) { g_small += g; ++n_small; } else if (g < 5) { g_mid += g; ++n_mid; } else { g_big += g; ++n_big; }
                        g_max = std::max(g_max, g);
                    }
                    e2 = std::max(e2, b2);
                }
                printf("[q4h_m4] trunk by layer type: GDN x30 = %.0f ms, QSA x10 = %.0f ms\n", s->pf_trunk_type_ms[0], s->pf_trunk_type_ms[1]);
                printf("[q4h_m4] gpu idle gaps: <0.5ms n=%d %.0f ms | 0.5-5ms n=%d %.0f ms | >5ms n=%d %.0f ms | max %.1f ms\n",
                       n_small, g_small, n_mid, g_mid, n_big, g_big, g_max);
            }
            static const char *site_names[] = {"M:m4_collect_pending_gpu_times", "M:m4_collect_pending_gpu_times", "M:m4_run_ffn_shexp_and_moe_async", "T:m4_forward_trunk", "T:m4_hybrid_run_gpu_layers_impl", "T:m4_hybrid_run_gpu_layers_impl", "T:q4h_m4_hybrid_ane_pre", "T:q4h_m4_hybrid_ane_post", "T:q4h_m4_hybrid_ane_post_tile", "T:q4h_m4_hybrid_ane_pre_zc", "T:q4h_m4_hybrid_ane_pre_zc", "T:q4h_m4_hybrid_gpu_moe_tile_zc", "T:q4h_m4_hybrid_ane_post_tile_zc", "M:m4_wf_run_moe_and_comb", "T:m4_wf_run_moe_and_comb", "T:m4_wf_run_gpu_layers_range", "T:q4h_m4_wf_gpu_ane_pre_blocks", "T:q4h_m4_wf_gpu_ane_post_blocks"};
            printf("[q4h_m4] gpu sites");
            for (int i = 0; i < 18; ++i)
                if (s->site_ms[i] > 0.5) printf(" %d:%s=%.0f", i, site_names[i], s->site_ms[i]);
            printf("\n");
        }
        m4_log_mem("pf_end_after_rewarm");
        double rewarm_ms = (CFAbsoluteTimeGetCurrent() - t_rw0) * 1000.0;
        size_t avail_post = m4_avail_memory_bytes();
        printf("[q4h_hybrid_pf] release=%.1f ms rewarm=%.1f ms avail_post=%.0f MiB | gpu_split(trunk=%.0f moe=%.0f io=%.0f head=%.0f)\n",
               free_ms, rewarm_ms, avail_post / (1024.0 * 1024.0),
               s->stats.ms_trunk_gpu, s->stats.ms_moe_gpu, s->stats.ms_moe_io, s->stats.ms_head);
        fflush(stdout);
    }
}

// Pin the filled prefix of each layer's cache, a fixed share of every layer
// so the total stays under the cap. Only newly filled slots cost a call.
static void m4_lock_filled(q4h_engine_t *eng, q4_m4_state *s) {
    if (!eng->slru_mem || !eng->slru_bytes || s->pf_borrowed_slru || s->lock_paused || s->lock_fail >= 2) return;
    const double share = std::min(1.0, double(s->lock_cap) / double(eng->slru_bytes));
    for (int il = 0; il < 40; ++il) {
        if (s->lock_paused || s->lock_fail >= 2) break;
        const auto &lru = eng->layer_lru[il];
        const auto &L = eng->layers[il];
        const int limit = std::min<int>(lru.n_filled, int(lru.n_slots * share));
        if (limit <= s->lock_slots[il] || !L.slot_bytes) continue;
        if (s->lock_range(static_cast<uint8_t *>(eng->slru_mem) + L.slab_byte_off + size_t(s->lock_slots[il]) * L.slot_bytes,
                          size_t(limit - s->lock_slots[il]) * L.slot_bytes)) {
            s->lock_slots[il] = limit;
        }
    }
}

// Q4H_PROFILE_SITES: GPU busy and idle time of the decode cycles, printed every 20 cycles. Called at the start of a verify.
static double g_verify_t0 = 0, g_verify_ms[M4_MAX_VERIFY_T + 1] = {}; static int g_verify_n[M4_MAX_VERIFY_T + 1] = {};
static void m4_profile_verify_done(int T) {   // start of the verify to its tokens, mean per row count since launch
    if (!g_verify_t0 || T < 1 || T > M4_MAX_VERIFY_T) return;
    const double ms = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9 - g_verify_t0) * 1e3; g_verify_t0 = 0; if (ms > 60) return;
    g_verify_ms[T] += ms; ++g_verify_n[T]; static int n = 0; if (++n % 40) return;
    printf("[q4h_m4] verify ms by rows:"); for (int t = 1; t <= M4_MAX_VERIFY_T; ++t) if (g_verify_n[t]) printf(" %d=%.2f(%d)", t, g_verify_ms[t] / g_verify_n[t], g_verify_n[t]); printf("\n");
}
static void m4_profile_decode_gaps(int T) {
    static const bool on = getenv("Q4H_PROFILE_SITES") != nullptr; if (!on) return;
    static const bool log_iv = [] { const char *v = getenv("Q4H_PROFILE_IV"); return v && !strcmp(v, "1"); }();
    static int iv_left = 120;
    g_verify_t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
    static double t_last = 0, wall = 0, busy = 0, lead = 0, g_small = 0, g_big = 0, longest = 0; static int n = 0, ncb = 0, nT = 0, n_gap = 0;
    // The CPU sees a buffer's signal before its completion handler has run, so a buffer can be missing when its cycle ends.
    // Report every cycle one call later, when its buffers are all there.
    static std::vector<std::pair<double, double>> kept; static double t_prev = 0; static int T_prev = 0;
    { std::lock_guard<std::mutex> hold(g_q4h_cb_mu); kept.insert(kept.end(), g_q4h_cb_iv.begin(), g_q4h_cb_iv.end()); g_q4h_cb_iv.clear(); }
    const double real_now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; const double t0 = t_prev, now = t_last; t_prev = t_last; t_last = real_now; std::swap(T, T_prev);
    std::vector<std::pair<double, double>> iv; for (auto &x : kept) if (x.first >= t0 && x.first < now) iv.push_back(x);
    kept.erase(std::remove_if(kept.begin(), kept.end(), [&](const std::pair<double, double> &x) { return x.first < now; }), kept.end());
    if (!t0 || now - t0 > 0.2 || iv.empty()) return;
    std::sort(iv.begin(), iv.end()); double end = 0, big = 0;
    if (log_iv && iv_left > 0) {
        --iv_left;
        printf("[q4h_m4] IV next_T=%d wall=%.0f", T, (now - t0) * 1e6);
        for (auto [a, b] : iv) if (a >= t0) printf(" %.0f-%.0f", (a - t0) * 1e6, (b - t0) * 1e6);
        printf("\n");
    }
    for (auto [a, b] : iv) { if (a < t0) continue; if (!end) lead += a - t0; else if (a > end) { (a - end < 5e-4 ? g_small : g_big) += a - end; ++n_gap; }
        if (b > end) { busy += b - std::max(a, end); end = b; } big = std::max(big, b - a); ++ncb; }
    wall += now - t0; longest += big; nT += T;
    if (++n == 20) { printf("[q4h_m4] decode gpu per cycle: wall %.2f ms, busy %.2f (longest buffer %.2f), begin to first start %.2f, gaps <0.5 ms %.2f, longer gaps %.2f, "
        "last end to next begin %.2f | %.1f buffers, %.1f gaps, T %.1f\n", wall * 50, busy * 50, longest * 50, lead * 50, g_small * 50, g_big * 50, (wall - busy - lead - g_small - g_big) * 50,
        ncb / 20.0, n_gap / 20.0, nT / 20.0); n = ncb = nT = n_gap = 0; wall = busy = lead = g_small = g_big = longest = 0; }
}

void q4h_m4_hybrid_trunk_begin(q4h_engine_t *eng, const int32_t *tokens, int T, bool use_seq_pf) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    m4_finish_unwaited(s);
    if (!use_seq_pf && !s->pf_active) m4_profile_decode_gaps(T);
    if ((s->lock_slab & 16) && !use_seq_pf) m4_lock_filled(eng, s);
    if (s->decode_residency && m4_avail_memory_bytes() < (768ULL << 20)) {
        m4_end_decode_residency(s);
        printf("[q4h_m4] decode residency released under memory pressure\n");
    }
    static const bool profile = [] {
        const char *v = getenv("Q4H_PROFILE_CYCLES");
        return v && !strcmp(v, "1");
    }();
    if (profile) {
        if (s->profile_vm && !use_seq_pf && T > 0 && T <= M4_MAX_VERIFY_T) {
            if (s->draft_steps) m4_log_mem("draft_end");
            printf("[q4h_m4] draft sync steps=%d waits=%d route_ms=%.3f output_ms=%.3f\n",
                   s->draft_steps, s->draft_waits, s->draft_router_wait_ms, s->draft_output_wait_ms);
            s->draft_steps = s->draft_waits = 0;
            s->draft_router_wait_ms = s->draft_output_wait_ms = 0;
        }
        eng->verify_timing = {};
        eng->verify_timing.active = !use_seq_pf && T > 0 && T <= M4_MAX_VERIFY_T;
        if (eng->verify_timing.active) m4_log_mem("verify_begin");
    }
    m4_join_ple(s);
    if (s->pf_passage) s->pf_passage->step_start = s->pf_passage->length - s->pf_remaining;
    if (s->pf_seed_limit && s->pf_remaining > 0) s->pf_remaining -= T;
    if (use_seq_pf && s->pf_n_bufs > 0) {
        m4_pf_start(eng, s, 0, 0);
    }
    double t_ep0 = CFAbsoluteTimeGetCurrent();
    s->ple_split = s->split_commit && s->buf_ple_async && !use_seq_pf && T >= 1 && T <= M4_MAX_VERIFY_T && eng->all_experts_resident &&
                   !s->ane_shexp_launch && s->ane_layer_mask == 0;
    if (s->ple_split) { q4h_embed_and_ple_gather_to(eng, tokens, T, (float *)s->buf_ple_async.contents, s->ple_group); s->ple_pending = true; }
    else q4h_embed_and_ple_gather(eng, tokens, T);
    s->stats.ms_embed_ple += (CFAbsoluteTimeGetCurrent() - t_ep0) * 1000.0;
}

static inline void m4_wait_pending_ane_shexp(q4_m4_state *s) {
    if (s->ane_shexp_pending && s->ane_shexp_wait) {
        s->ane_shexp_wait(s->ane_shexp_ctx);
    }
}

static inline void m4_encode_comb_moe_sh_auto(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc, int T) {
    uint32_t uT = (uint32_t)T;
    if (s->ane_shexp_pending && s->ane_sh_out_ptr && s->ane_sh_out_stride > 0 && s->pso_comb_moe_sh_ane_f16) {
        s->ane_shexp_pending = false;
        uint32_t bstr = (uint32_t)s->ane_sh_out_stride;
        size_t src_bytes = (size_t)Q4_D * (size_t)bstr * sizeof(uint16_t);
        id<MTLBuffer> sh_buf = get_cached_ane_buf(eng, s->ane_sh_out_ptr, src_bytes);
        if (sh_buf) {
            [enc setComputePipelineState:s->pso_comb_moe_sh_ane_f16];
            [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
            [enc setBuffer:sh_buf           offset:0 atIndex:2];
            [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
            [enc setBytes:&uT   length:4 atIndex:4];
            [enc setBytes:&bstr length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
    }
    s->ane_shexp_pending = false;
    [enc setComputePipelineState:s->pso_comb_moe_sh];
    [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
    [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
    [enc setBuffer:s->buf_sh_out    offset:0 atIndex:2];
    [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
    [enc setBytes:&uT length:4 atIndex:4];
    [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static inline void m4_encode_pack_shexp_ane(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc, int T) {
    if (T > 6 || !s->ane_shexp_launch || !s->ane_sh_in_ptr || s->ane_sh_in_stride <= 0 || !s->pso_f32_to_ane_f16) return;
    uint32_t blen = (uint32_t)T;
    uint32_t bstr = (uint32_t)s->ane_sh_in_stride;
    uint32_t pad  = (blen < 6u && bstr >= 6u) ? 6u : blen;
    size_t dst_bytes = (size_t)Q4_D * (size_t)bstr * sizeof(uint16_t);
    id<MTLBuffer> dst_buf = get_cached_ane_buf(eng, s->ane_sh_in_ptr, dst_bytes);
    if (!dst_buf) return;
    [enc setComputePipelineState:s->pso_f32_to_ane_f16];
    [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:0];
    [enc setBuffer:dst_buf          offset:0 atIndex:1];
    [enc setBytes:&blen length:4 atIndex:2];
    [enc setBytes:&pad  length:4 atIndex:3];
    [enc setBytes:&bstr length:4 atIndex:4];
    [enc dispatchThreads:MTLSizeMake(Q4_D, pad, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static inline void m4_encode_layer_prefix_cb(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLCommandBuffer> cb,
        id<MTLComputeCommandEncoder> __strong &enc,
        int il, int T, bool save_gdn_rb, bool cpu_ple_value = false) {
    uint32_t uT = (uint32_t)T;
    if (il == 0 && !s->ple_split) {
        const auto &si_val = eng->small_map.at("blk.1.ple_value.weight");
        const auto &si_key = eng->small_map.at("blk.1.ple_key.weight");
        if (cpu_ple_value) {
            const float *input = (const float *)eng->buf_ple_emb.contents;
            float *output = (float *)eng->buf_ple_val.contents;
            s->ple_pending = true;
            ++s->ple_calls;
            dispatch_group_async(s->ple_group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                double start = CFAbsoluteTimeGetCurrent();
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            T, Q4_D, Q4_D, 1.0f, input, Q4_D,
                            s->ple_value_f32.data(), Q4_D, 0.0f, output, Q4_D);
                s->ple_gemm_ms += (CFAbsoluteTimeGetCurrent() - start) * 1000.0;
            });
            m4_encode_raw_mm_cb(cb, enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, si_key.offset,
                                Q4_D, Q4_HC_DIM, eng->buf_ple_emb, 0, eng->buf_ple_key, 0, T, 1.0f, false);
        } else {
            m4_encode_raw_mm_cb(cb, enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, si_val.offset,
                                Q4_D, Q4_D, eng->buf_ple_emb, 0, eng->buf_ple_val, 0, T, 1.0f, false);
            m4_encode_raw_mm_cb(cb, enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, si_key.offset,
                                Q4_D, Q4_HC_DIM, eng->buf_ple_emb, 0, eng->buf_ple_key, 0, T, 1.0f, true);
        }
    }
    if (il >= 2 && ((T >= 2048 && s->pso_comb_moe_norm) || s->pso_comb_moe_norm4 || (s->m3u_mps_dense && T >= 64)) && !s->ane_shexp_pending) {
        m4_encode_hc_mix_cb(eng, s, cb, enc, il, false, T, 0, /*combine_moe=*/true);
        return;
    }
    if (il >= 1) {
        m4_encode_comb_moe_sh_auto(eng, s, enc, T);
        m4_conc_barrier(enc);
    }
    if (il == 1) {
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
        m4_conc_barrier(enc);

        PleArgsHost pa = { uT, (save_gdn_rb && T <= M4_MAX_VERIFY_T) ? 1u : 0u, 0u };
        [enc setComputePipelineState:s->pso_ple_conv_add];
        [enc setBuffer:eng->buf_res_hc    offset:0              atIndex:0];
        [enc setBuffer:s->buf_ple_gated   offset:0              atIndex:1];
        [enc setBuffer:s->buf_ple_normed  offset:0              atIndex:2];
        [enc setBuffer:eng->buf_small     offset:si_conv.offset atIndex:3];
        [enc setBuffer:s->buf_ple_hist    offset:0              atIndex:4];
        [enc setBuffer:s->buf_ple_snap    offset:0              atIndex:5];
        [enc setBytes:&pa length:sizeof(pa) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        m4_conc_barrier(enc);
    }
    m4_encode_hc_mix_cb(eng, s, cb, enc, il, false, T);
}

static inline void m4_encode_layer_prefix(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, int T, bool save_gdn_rb, bool cpu_ple_value) {
    m4_encode_layer_prefix_cb(eng, s, nil, enc, il, T, save_gdn_rb, cpu_ple_value);
}

// Each NAX dense tile covers 128 rows. Stage the optional partial K/V tile
// independently so CPU and Metal never write the same buffer concurrently.
static int m4_kv_tail_rows(const q4_m4_state *s, const M4LayerWeights &L, int T) {
    if (!s->kv_tail || !s->has_nax || T < 1024 || T % 128 == 0 || !L.is_qsa ||
        !s->pso_mm_nax[Q4_TYPE_BF16]) return 0;
    for (const auto &r : {L.attn_k, L.attn_v}) {
        if (!r.valid || r.type != Q4_TYPE_BF16 || r.K != Q4_D || r.N != 512 ||
            r.buf_idx >= s->dense_bufs.size()) return 0;
        auto buf = s->dense_bufs[r.buf_idx];
        if (!buf.contents || r.off > buf.length ||
            buf.length - r.off < size_t(512) * Q4_D * sizeof(uint16_t)) return 0;
    }
    // Leave at least 1,024 aligned rows for NAX. Both staging allocations
    // must cover the tail, including the complete K and V output planes.
    const size_t capacity = std::min(s->kv_tail_input.size() / Q4_D,
                                     size_t(s->kv_tail.length / (1024 * sizeof(float))));
    if (capacity < 128 || s->kv_tail_weights.size() < 512 * Q4_D) return 0;
    const int extra = std::min(int(capacity / 128) - 1, (T - 1024) / 128);
    return T % 128 + 128 * extra;
}

static void m4_project_kv_tail(q4_m4_state *s, const M4LayerWeights &L, const float *x, int rows,
                               id<MTLCommandBuffer> prefix) {
    const double t0 = CFAbsoluteTimeGetCurrent();
    float *weights = s->kv_tail_weights.data();
    auto convert = [&](const auto &r) {
        // Match the NAX weight conversion to half before FP32 accumulation.
        auto src = (const uint16_t *)((const uint8_t *)s->dense_bufs[r.buf_idx].contents + r.off);
        for (int i = 0; i < 512 * Q4_D; ++i)
            weights[i] = (float)(__fp16)bf16_to_f32(src[i]);
    };
    // K is immutable. Expand it while Metal produces x, then reuse the same
    // 4 MiB workspace for V after the first projection has consumed K.
    convert(L.attn_k);
    const double ready = CFAbsoluteTimeGetCurrent();
    [prefix waitUntilCompleted];
    const double start = CFAbsoluteTimeGetCurrent();
    s->kv_prepare_ms += (ready - t0) * 1000;
    s->kv_prefix_wait_ms += (start - ready) * 1000;
    float *out = (float *)s->kv_tail.contents;
    // Identity projections on NAX truncate the FP32 input to ten fraction
    // bits. A cast to half would round instead. Keep the original buffer
    // read-only while Metal consumes the complete Q projection.
    float *input = s->kv_tail_input.data();
    for (int i = 0; i < rows * Q4_D; ++i) {
        uint32_t bits;
        memcpy(&bits, x + i, sizeof(bits));
        bits &= 0xffffe000u;
        memcpy(input + i, &bits, sizeof(bits));
    }
    for (int plane = 0; plane < 2; ++plane) {
        if (plane) convert(L.attn_v);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, 512, Q4_D,
                    1.0f, input, Q4_D, weights, Q4_D, 0.0f, out, 512);
        out += rows * 512;
    }
    s->kv_tail_calls += 2;
    s->kv_tail_rows += rows;
    s->kv_tail_ms += (ready - t0 + CFAbsoluteTimeGetCurrent() - start) * 1000;
}

static void m4_encode_kv_tail_copy(q4_m4_state *s, id<MTLCommandBuffer> cb, int prefix, int rows) {
    const size_t offset = (size_t)prefix * 512 * sizeof(float);
    const size_t size = (size_t)rows * 512 * sizeof(float);
    auto blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:s->kv_tail sourceOffset:0 toBuffer:s->buf_k_in destinationOffset:offset size:size];
    [blit copyFromBuffer:s->kv_tail sourceOffset:size toBuffer:s->buf_v_in destinationOffset:offset size:size];
    [blit endEncoding];
}

// Paths that expect the n-gram rows in buf_ple_emb before layer 0
static void m4_ple_unsplit(q4h_engine_t *eng, q4_m4_state *s, int T) {
    if (!s->ple_split) return;
    m4_join_ple(s); memcpy(eng->buf_ple_emb.contents, s->buf_ple_async.contents, (size_t)T * Q4_D * sizeof(float)); s->ple_split = false;
}

#include "v026_layer39_trim.inc.mm"

static void m4_hybrid_run_gpu_layers_impl(
        q4h_engine_t *eng, int il_start, int il_end,
        int T, int pos0, bool save_gdn_rb,
        bool use_seq_pf, bool seed_slru_from_pf, bool skip_last_moe) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    uint32_t uT = (uint32_t)T;
    int rd_ping = s->gdn_ping;
    int wr_ping = 1 - rd_ping;

    // Resident Continuous Single-CB 40-Layer + LM Head GPU Graph:
    // When all 256 experts/layer are resident in UMA RAM (32+ GB Resident / mmap-direct) and all 40 layers
    // run on GPU (GPU ShExp), encode ALL 40 layers (trunk + router + ShExp + direct 8-way MoE) into ONE
    // single MTLCommandBuffer + ONE MTLComputeCommandEncoder with ZERO inter-layer CPU round-trips,
    // leaving the encoder open for q4h_m4_hybrid_trunk_finish to append LM Head + Argmax in the same CB!
    static int s_resident_graph = -1;
    if (s_resident_graph < 0) {
        const char *e = getenv("Q4H_RESIDENT_GRAPH");
        s_resident_graph = e ? atoi(e) : 1;
    }
    static int s_m3u_short_graph = -1;
    if (s_m3u_short_graph < 0) {
        const char *esg = getenv("Q4H_M3U_SHORT_GRAPH");
        s_m3u_short_graph = esg ? atoi(esg) : 1;
    }
    const bool m3u_short_pf_graph =
        (s_m3u_short_graph > 0) && s->m3u_opt && !save_gdn_rb &&
        T > M4_MAX_VERIFY_T && T <= 64 &&
        s->pso_m3u_grp4_f16 != nil && eng->buf_cur_f16 != nil &&
        eng->buf_cur_f16.length >= (size_t)T * Q4_D * sizeof(uint16_t) &&
        eng->buf_moe_down_tmp.length >= (size_t)T * Q4_TOP_K * Q4_D * sizeof(float);
    const bool use_resident_graph =
        (s_resident_graph > 0) &&
        eng->all_experts_resident &&
        (eng->mmap_direct_experts || eng->buf_slru != nil) &&
        !s->ane_shexp_launch &&
        !use_seq_pf && !skip_last_moe &&
        ((T >= 1 && T <= M4_MAX_VERIFY_T) || m3u_short_pf_graph) &&
        il_start == 0 && il_end == 40 &&
        s->ane_layer_mask == 0;
    if (!use_resident_graph) m4_ple_unsplit(eng, s, T);
    if (use_resident_graph) {
        if (s->resident_graph_enc) {
            [s->resident_graph_enc endEncoding];
            [s->resident_graph_cb commit];
            [s->resident_graph_cb waitUntilCompleted];
            s->resident_graph_enc = nil;
            s->resident_graph_cb  = nil;
        }
        static int s_resident_gpu_grp = -1;
        if (s_resident_gpu_grp < 0) {
            const char *eg = getenv("Q4H_RESIDENT_GPU_GRP");
            s_resident_gpu_grp = eg ? atoi(eg) : (eng->all_experts_resident ? 3 : 0);
        }
        static int s_profile_40l = -1;
        static int s_profile_40l_cnt = 0;
        if (s_profile_40l < 0) {
            const char *ep = getenv("Q4H_PROFILE_40L");
            s_profile_40l = ep ? atoi(ep) : 0;
        }
        const bool do_prof = s_profile_40l > 0 && (s_profile_40l == 1 || T == s_profile_40l) && ++s_profile_40l_cnt >= 10 && s_profile_40l_cnt < 20;   // 1: any batch, n: n rows
        if (do_prof) m4_ple_unsplit(eng, s, T);
        if (do_prof) {
            double t_prefix = 0, t_gdn_mm = 0, t_gdn_rec = 0, t_qsa_mm = 0, t_qsa_att = 0;
            double t_comb_hc = 0, t_router = 0, t_shexp = 0, t_moe_gu = 0, t_moe_dn = 0;
            auto run_stage = [&](double &acc, auto &&fn) {
                id<MTLCommandBuffer> pcb = q4h_new_cb(eng->queue);
                id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
                fn(penc);
                [penc endEncoding];
                [pcb commit];
                [pcb waitUntilCompleted];
                if (pcb.GPUEndTime > pcb.GPUStartTime) acc += (pcb.GPUEndTime - pcb.GPUStartTime) * 1000.0;
            };
            for (int il = 0; il < 40; il++) {
                const auto &L = s->layers[il];
                run_stage(t_prefix, [&](id<MTLComputeCommandEncoder> penc) {
                    m4_encode_layer_prefix(eng, s, penc, il, T, save_gdn_rb);
                });
                if (!L.is_qsa) {
                    int g = L.gdn_idx;
                    run_stage(t_gdn_mm, [&](id<MTLComputeCommandEncoder> penc) {
                        m4_encode_dense_mm(penc, s, eng->dev, L.attn_qkv_gate,  eng->buf_cur_f32, 0, s->buf_qkvz, 0, T);
                        m4_encode_dense_mm(penc, s, eng->dev, L.ssm_beta_alpha, eng->buf_cur_f32, 0, s->buf_ba,   0, T);
                    });
                    run_stage(t_gdn_rec, [&](id<MTLComputeCommandEncoder> penc) {
                        if (save_gdn_rb) {
                            [penc setComputePipelineState:s->pso_gdn_save_qkv];
                            [penc setBuffer:s->buf_qkvz         offset:0 atIndex:0];
                            [penc setBuffer:s->gdn_qkv_saved[g] offset:0 atIndex:1];
                            [penc setBytes:&uT length:4 atIndex:2];
                            [penc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                        GdnArgsHost ga = { uT, (uint32_t)g, save_gdn_rb ? 1u : 0u, 0u };
                        if (!s->pso_gdn_recur_w8 && s->pso_gdn_conv_recur && s->pso_gdn_conv_upd_bak) {
                            [penc setComputePipelineState:s->pso_gdn_conv_recur];
                            [penc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                            [penc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                            [penc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                            [penc setBuffer:s->buf_ba                           offset:0 atIndex:3];
                            [penc setBuffer:s->dense_bufs[L.ssm_a.buf_idx]      offset:L.ssm_a.off      atIndex:4];
                            [penc setBuffer:s->dense_bufs[L.ssm_dt.buf_idx]     offset:L.ssm_dt.off     atIndex:5];
                            [penc setBuffer:s->gdn_rec_state[rd_ping][g]        offset:0 atIndex:6];
                            [penc setBuffer:s->gdn_rec_state[wr_ping][g]        offset:0 atIndex:7];
                            [penc setBuffer:s->buf_gdn_out                      offset:0 atIndex:8];
                            [penc setBuffer:s->gdn_step_kvbg[g]                 offset:0 atIndex:9];
                            [penc setBytes:&ga length:sizeof(ga) atIndex:10];
                            [penc dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                            [penc setComputePipelineState:s->pso_gdn_conv_upd_bak];
                            [penc setBuffer:s->buf_qkvz          offset:0 atIndex:0];
                            [penc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:1];
                            [penc setBuffer:s->gdn_conv_bak[g]   offset:0 atIndex:2];
                            [penc setBytes:&ga length:sizeof(ga) atIndex:3];
                            [penc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else {
                            [penc setComputePipelineState:s->pso_gdn_conv];
                            [penc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                            [penc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                            [penc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                            [penc setBuffer:s->gdn_conv_bak[g]                  offset:0 atIndex:3];
                            [penc setBuffer:s->buf_conv_out                     offset:0 atIndex:4];
                            [penc setBytes:&ga length:sizeof(ga) atIndex:5];
                            [penc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                            m4_encode_gdn_recur_decode(s, penc, L, g, rd_ping, wr_ping, ga);
                        }

                        m4_encode_gdn_norm_gate(s, penc, L, uT);
                    });
                    run_stage(t_gdn_mm, [&](id<MTLComputeCommandEncoder> penc) {
                        m4_encode_dense_mm(penc, s, eng->dev, L.ssm_out, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
                    });
                } else {
                    int q = L.qsa_idx;
                    run_stage(t_qsa_mm, [&](id<MTLComputeCommandEncoder> penc) {
                        m4_encode_dense_mm(penc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, T);
                        m4_encode_dense_mm(penc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, T);
                        m4_encode_dense_mm(penc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, T);
                    });
                    run_stage(t_qsa_att, [&](id<MTLComputeCommandEncoder> penc) {
                        QsaFullArgsHost qa = { (uint32_t)pos0, uT, (uint32_t)s->max_ctx };
                        m4_prepare_qsa_query(eng, s, penc, il, qa);
                        m4_encode_qsa_prep_kv(eng, s, penc, L, q, qa);
                        m4_encode_qsa_decode(eng, s, penc, q, qa);
                    });
                    run_stage(t_qsa_mm, [&](id<MTLComputeCommandEncoder> penc) {
                        m4_encode_dense_mm(penc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
                    });
                }
                run_stage(t_comb_hc, [&](id<MTLComputeCommandEncoder> penc) {
                    [penc setComputePipelineState:s->pso_comb_single];
                    [penc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
                    [penc setBuffer:s->buf_attn_out offset:0 atIndex:1];
                    [penc setBuffer:eng->buf_inject offset:0 atIndex:2];
                    [penc setBytes:&uT length:4 atIndex:3];
                    [penc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    m4_encode_hc_mix(eng, s, penc, il, true, T);
                });
                run_stage(t_router, [&](id<MTLComputeCommandEncoder> penc) {
                    m4_encode_router(eng, penc, il, T);
                });
                run_stage(t_shexp, [&](id<MTLComputeCommandEncoder> penc) {
                    m4_encode_shexp(eng, s, penc, il, T);
                });
                const auto &EL = eng->layers[il];
                id<MTLBuffer> slab_buf = eng->mmap_direct_experts ? s->mmap_experts[il].buf : eng->buf_slru;
                MoeArgsHost margs = eng->mmap_direct_experts
                    ? MoeArgsHost{ 0ULL, s->mmap_experts[il].stride_gu,
                                   s->mmap_experts[il].off_gate, s->mmap_experts[il].off_up, s->mmap_experts[il].off_down,
                                   uT, 0u }
                    : MoeArgsHost{ (uint64_t)EL.slab_byte_off, (uint64_t)EL.slot_bytes,
                                   (uint64_t)EL.slot_off_gate, (uint64_t)EL.slot_off_up, (uint64_t)EL.slot_off_down,
                                   uT, 0u };
                const size_t down_stride = eng->mmap_direct_experts ? s->mmap_experts[il].stride_down : 0;
                if (s_profile_40l >= 2 && T >= 2 && T <= 8 && eng->pso_moe_router_topk_group_gpu4_f16 &&
                    eng->buf_cur_f16 && eng->pso_moe_gu_grp_f16[EL.gate_type] && eng->pso_moe_down_grp_w64_fp[EL.down_type]) {
                    const bool pm1 = (s->m1_moe && s->pso_m1_rtg2_f16 && s->pso_m1_moe_gu[EL.gate_type] && s->pso_m1_moe_dn[EL.down_type]);
                    run_stage(t_router, [&](id<MTLComputeCommandEncoder> penc) {
                        [penc setComputePipelineState:(pm1 ? s->pso_m1_rtg2_f16 : eng->pso_moe_router_topk_group_gpu4_f16)];
                        [penc setBuffer:eng->buf_router_logits offset:0 atIndex:0];
                        [penc setBuffer:eng->buf_r_ids         offset:0 atIndex:1];
                        [penc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
                        [penc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                        [penc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:4];
                        [penc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:5];
                        [penc setBuffer:s->buf_moe_ind_gu      offset:0 atIndex:6];
                        [penc setBuffer:s->buf_moe_ind_dn      offset:0 atIndex:7];
                        [penc setBuffer:eng->buf_cur_f32       offset:0 atIndex:8];
                        [penc setBuffer:eng->buf_cur_f16       offset:0 atIndex:9];
                        [penc setBytes:&uT length:4 atIndex:10];
                        [penc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    run_stage(t_moe_gu, [&](id<MTLComputeCommandEncoder> penc) {
                        MoeArgsHost ga = margs;
                        ga.n_active = uT * Q4_TOP_K;
                        [penc setComputePipelineState:(pm1 ? s->pso_m1_moe_gu[EL.gate_type] : eng->pso_moe_gu_grp_f16[EL.gate_type])];
                        [penc setBuffer:slab_buf               offset:0 atIndex:0];
                        [penc setBuffer:eng->buf_cur_f16       offset:0 atIndex:1];
                        [penc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                        [penc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:3];
                        [penc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:4];
                        [penc setBuffer:eng->buf_moe_act       offset:0 atIndex:5];
                        [penc setBytes:&ga length:sizeof(ga) atIndex:6];
                        [penc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_gu indirectBufferOffset:0
                                              threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    });
                    run_stage(t_moe_dn, [&](id<MTLComputeCommandEncoder> penc) {
                        MoeArgsHost da = margs;
                        da.n_active = uT * Q4_TOP_K;
                        if (down_stride && da.slot_bytes) da.slot_bytes = down_stride;
                        [penc setComputePipelineState:(pm1 ? s->pso_m1_moe_dn[EL.down_type] : eng->pso_moe_down_grp_w64_fp[EL.down_type])];
                        [penc setBuffer:slab_buf               offset:0 atIndex:0];
                        [penc setBuffer:eng->buf_moe_act       offset:0 atIndex:1];
                        [penc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
                        [penc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                        [penc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:4];
                        [penc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:5];
                        [penc setBuffer:eng->buf_moe_down_tmp  offset:0 atIndex:6];
                        [penc setBytes:&da length:sizeof(da) atIndex:7];
                        [penc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_dn indirectBufferOffset:0
                                              threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [penc setComputePipelineState:eng->pso_moe_reduce8];
                        [penc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                        [penc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
                        [penc setBytes:&uT length:4 atIndex:2];
                        [penc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    });
                } else {
                run_stage(t_moe_gu, [&](id<MTLComputeCommandEncoder> penc) {
                    [penc setComputePipelineState:eng->pso_moe_gu[EL.gate_type]];
                    MoeArgsHost a = margs;
                    [penc setBuffer:slab_buf offset:0 atIndex:0];
                    [penc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
                    [penc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
                    [penc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
                    [penc setBytes:&a length:sizeof(a) atIndex:4];
                    [penc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, (NSUInteger)T)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                });
                run_stage(t_moe_dn, [&](id<MTLComputeCommandEncoder> penc) {
                    [penc setComputePipelineState:eng->pso_moe_down[EL.down_type]];
                    MoeArgsHost a = margs;
                    if (down_stride && a.slot_bytes) a.slot_bytes = down_stride;
                    [penc setBuffer:slab_buf offset:0 atIndex:0];
                    [penc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
                    [penc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
                    [penc setBuffer:eng->buf_r_wts   offset:0 atIndex:3];
                    [penc setBuffer:eng->buf_moe_out offset:0 atIndex:4];
                    [penc setBytes:&a length:sizeof(a) atIndex:5];
                    [penc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
                });
                }
                eng->layer_hits[il] += (uint64_t)(T * Q4_TOP_K);
                eng->stats.slru_hits += (uint64_t)(T * Q4_TOP_K);
            }
            double sum = t_prefix + t_gdn_mm + t_gdn_rec + t_qsa_mm + t_qsa_att + t_comb_hc + t_router + t_shexp + t_moe_gu + t_moe_dn;
            printf("[PROFILE_40L T=%d] prefix=%.2f gdn_mm=%.2f gdn_rec=%.2f qsa_mm=%.2f qsa_att=%.2f comb_hc=%.2f router=%.2f shexp=%.2f moe_gu=%.2f moe_dn=%.2f | sum=%.2f ms\n",
                   T, t_prefix, t_gdn_mm, t_gdn_rec, t_qsa_mm, t_qsa_att, t_comb_hc, t_router, t_shexp, t_moe_gu, t_moe_dn, sum);
            fflush(stdout);
            return;
        }
        static int s_resident_conc = -1;
        if (s_resident_conc < 0) {
            const char *ec = getenv("Q4H_RESIDENT_CONC");
            s_resident_conc = ec ? atoi(ec) : 1;
        }
        const bool use_conc = (s_resident_conc > 0);
        const int gpu_grp_mode = (((T >= 2 && T <= 8) || m3u_short_pf_graph) && s->buf_moe_ind_gu && s->buf_moe_ind_dn) ? s_resident_gpu_grp : 0;
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = use_conc
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cb computeCommandEncoder];
        const auto &ep_res = g_extra_psos.at(eng);
        bool prev_moe8 = false;
        for (int il = 0; il < 40; il++) {
            const auto &L = s->layers[il];
            if (s->ple_split && (il == 1 || il == 4 || il == 14)) {   // the GPU starts on what is encoded so far
                if (il == 4) m4_join_ple(s);
                [enc endEncoding]; [cb commit]; s->split_cbs.push_back(cb); cb = q4h_new_cb(eng->queue);
                enc = use_conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
                if (il == 1) {
                    m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, eng->small_map.at("blk.1.ple_value.weight").offset, Q4_D, Q4_D, s->buf_ple_async, 0, eng->buf_ple_val, 0, T);
                    m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, eng->small_map.at("blk.1.ple_key.weight").offset, Q4_D, Q4_HC_DIM, s->buf_ple_async, 0, eng->buf_ple_key, 0, T);
                }
            }
            if (il >= 1) m4_conc_barrier(enc);
            if (il >= 2 && prev_moe8 && s->pso_comb_moe8_norm4) {
                m4_encode_hc_mix(eng, s, enc, il, false, T, 0, false, false, /*combine_moe8=*/true);
            } else {
                m4_encode_layer_prefix(eng, s, enc, il, T, save_gdn_rb);
            }
            m4_conc_barrier(enc);
            if (!L.is_qsa) {
                int g = L.gdn_idx;
                if (s->dec_sched_fast > 0 && T <= 8) {
                    m4_encode_dense_mm(enc, s, eng->dev, L.ssm_beta_alpha, eng->buf_cur_f32, 0, s->buf_ba,   0, T);
                    m4_encode_dense_mm(enc, s, eng->dev, L.attn_qkv_gate,  eng->buf_cur_f32, 0, s->buf_qkvz, 0, T);
                } else {
                    m4_encode_dense_mm(enc, s, eng->dev, L.attn_qkv_gate,  eng->buf_cur_f32, 0, s->buf_qkvz, 0, T);
                    m4_encode_dense_mm(enc, s, eng->dev, L.ssm_beta_alpha, eng->buf_cur_f32, 0, s->buf_ba,   0, T);
                }
                m4_conc_barrier(enc);
                if (save_gdn_rb) {
                    [enc setComputePipelineState:s->pso_gdn_save_qkv];
                    [enc setBuffer:s->buf_qkvz         offset:0 atIndex:0];
                    [enc setBuffer:s->gdn_qkv_saved[g] offset:0 atIndex:1];
                    [enc setBytes:&uT length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                GdnArgsHost ga = { uT, (uint32_t)g, save_gdn_rb ? 1u : 0u, 0u };
                const bool use_fused_gdn = (!m3u_short_pf_graph && !s->pso_gdn_recur_w8 &&
                                            s->pso_gdn_conv_recur && s->pso_gdn_conv_upd_bak);
                bool defer_conv_upd = false;
                if (use_fused_gdn) {
                    // Wave A (CONCURRENT with gdn_save_qkv): fused conv1d+SiLU+recurrence (conv_state read-only -> race-free!)
                    [enc setComputePipelineState:s->pso_gdn_conv_recur];
                    [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                    [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                    [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                    [enc setBuffer:s->buf_ba                           offset:0 atIndex:3];
                    [enc setBuffer:s->dense_bufs[L.ssm_a.buf_idx]      offset:L.ssm_a.off      atIndex:4];
                    [enc setBuffer:s->dense_bufs[L.ssm_dt.buf_idx]     offset:L.ssm_dt.off     atIndex:5];
                    [enc setBuffer:s->gdn_rec_state[rd_ping][g]        offset:0 atIndex:6];
                    [enc setBuffer:s->gdn_rec_state[wr_ping][g]        offset:0 atIndex:7];
                    [enc setBuffer:s->buf_gdn_out                      offset:0 atIndex:8];
                    [enc setBuffer:s->gdn_step_kvbg[g]                 offset:0 atIndex:9];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    m4_conc_barrier(enc);

                    // Wave B: gdn_norm_gate (defer conv_state update to Wave C when dec_sched_fast > 0)
                    m4_encode_gdn_norm_gate(s, enc, L, uT);
                    if (s->dec_sched_fast > 0) {
                        defer_conv_upd = true;
                    } else {
                        [enc setComputePipelineState:s->pso_gdn_conv_upd_bak];
                        [enc setBuffer:s->buf_qkvz          offset:0 atIndex:0];
                        [enc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:1];
                        [enc setBuffer:s->gdn_conv_bak[g]   offset:0 atIndex:2];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    m4_conc_barrier(enc);
                } else {
                    if (m3u_short_pf_graph && T >= 32 && s->pso_gdn_conv_par && s->pso_gdn_conv_upd) {
                        [enc setComputePipelineState:s->pso_gdn_conv_par];
                        [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                        [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                        [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                        [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:3];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        m4_conc_barrier(enc);
                        [enc setComputePipelineState:s->pso_gdn_conv_upd];
                        [enc setBuffer:s->buf_qkvz          offset:0 atIndex:0];
                        [enc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:1];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        m4_conc_barrier(enc);
                    } else {
                        [enc setComputePipelineState:s->pso_gdn_conv];
                        [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                        [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                        [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                        [enc setBuffer:s->gdn_conv_bak[g]                  offset:0 atIndex:3];
                        [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:4];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        m4_conc_barrier(enc);
                    }

                    if (m3u_short_pf_graph) {
                        m4_encode_gdn_recur_chunk(s, enc, L, g, rd_ping, wr_ping, ga);
                    } else {
                        m4_encode_gdn_recur_decode(s, enc, L, g, rd_ping, wr_ping, ga);
                    }
                    m4_conc_barrier(enc);

                    m4_encode_gdn_norm_gate(s, enc, L, uT);
                    m4_conc_barrier(enc);
                }

                m4_encode_dense_mm(enc, s, eng->dev, L.ssm_out, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
                if (defer_conv_upd) {
                    [enc setComputePipelineState:s->pso_gdn_conv_upd_bak];
                    [enc setBuffer:s->buf_qkvz          offset:0 atIndex:0];
                    [enc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:1];
                    [enc setBuffer:s->gdn_conv_bak[g]   offset:0 atIndex:2];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            } else {
                int q = L.qsa_idx;
                m4_encode_dense_mm(enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, T);
                m4_encode_dense_mm(enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, T);
                m4_encode_dense_mm(enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, T);
                m4_conc_barrier(enc);
                QsaFullArgsHost qa = { (uint32_t)pos0, uT, (uint32_t)s->max_ctx };
                if (T < 16 && s->pso_qsa_prep_qkv_lanes) {
                    q4h_update_mrope_range(eng, (int)qa.pos_start, (int)qa.T);
                    [enc setComputePipelineState:s->pso_qsa_prep_qkv_lanes];
                    [enc setBuffer:s->buf_q_full                        offset:0 atIndex:0];
                    [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx] offset:L.attn_q_norm.off atIndex:1];
                    [enc setBuffer:s->buf_q_fp16                        offset:0 atIndex:2];
                    [enc setBuffer:s->buf_q_gate                        offset:0 atIndex:3];
                    [enc setBuffer:s->buf_k_in                          offset:0 atIndex:4];
                    [enc setBuffer:s->buf_v_in                          offset:0 atIndex:5];
                    [enc setBuffer:s->dense_bufs[L.attn_k_norm.buf_idx] offset:L.attn_k_norm.off atIndex:6];
                    [enc setBuffer:s->qsa_k[q]                          offset:0 atIndex:7];
                    [enc setBuffer:s->qsa_v[q]                          offset:0 atIndex:8];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:9];
                    [enc setBuffer:eng->buf_mrope_pos                   offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(18, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    m4_prepare_qsa_query(eng, s, enc, il, qa);
                    m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa);
                }
                m4_conc_barrier(enc);
                if (m3u_short_pf_graph) {
                    m4_attend_qsa_cb(eng, s, nil, enc, q, qa);
                } else {
                    m4_encode_qsa_decode(eng, s, enc, q, qa);
                }
                m4_conc_barrier(enc);
                m4_encode_dense_mm(enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
            }
            m4_conc_barrier(enc);
            const bool want_rtg_f16 = (s->dec_rtg_fast > 0 && gpu_grp_mode == 3 && T >= 2 && T <= 8 &&
                                       eng->pso_moe_router_topk_group_gpu4_bm_nof16 != nil && eng->buf_cur_f16 != nil);
            bool cur_f16_ready = false;
            if (s->pso_comb_single_norm4) {
                cur_f16_ready = m4_encode_hc_mix(eng, s, enc, il, true, T, 0, false, /*combine_single=*/true, false, want_rtg_f16);
            } else {
                [enc setComputePipelineState:s->pso_comb_single];
                [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
                [enc setBuffer:s->buf_attn_out offset:0 atIndex:1];
                [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
                [enc setBytes:&uT length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                m4_conc_barrier(enc);
                cur_f16_ready = m4_encode_hc_mix(eng, s, enc, il, true, T, 0, false, false, false, want_rtg_f16);
            }
            m4_conc_barrier(enc);

            // Wave 1 (CONCURRENT): Router logits || ShExp gate+up (+SwiGLU when dec_shexp_fold > 0)!
            {
                const auto &sr = eng->layer_sm[il].router;
                const bool is_f16 = (sr.dtype == 1);
                if (T >= 16) {
                    [enc setComputePipelineState:(is_f16 ? ep_res.pso_router_mma_f16 : ep_res.pso_router_mma)];
                    [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_small         offset:sr.offset atIndex:1];
                    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:2];
                    [enc setBytes:&uT length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(256 / 16, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:(is_f16 ? ep_res.pso_router_vec_f16 : ep_res.pso_router_vec)];
                    [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_small         offset:sr.offset atIndex:1];
                    [enc setBuffer:eng->buf_router_logits offset:0 atIndex:2];
                    [enc setBytes:&uT length:4 atIndex:3];
                    if (s->dec_rtg_fast > 0)
                        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    else
                        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
            const bool gu_swiglu_done = m4_encode_dec_shexp_gu_swiglu(enc, s, eng->dev, L.sh_gate, L.sh_up, eng->buf_cur_f32, 0, s->buf_sh_act, 0, T);
            if (!gu_swiglu_done) {
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_gate, eng->buf_cur_f32, 0, s->buf_sh_g, 0, T);
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_up,   eng->buf_cur_f32, 0, s->buf_sh_u, 0, T);
            }
            m4_conc_barrier(enc);

            const auto &EL = eng->layers[il];
            static int s_fused_rtg = -1;
            if (s_fused_rtg < 0) {
                const char *efr = getenv("Q4H_FUSED_RTG");
                s_fused_rtg = efr ? atoi(efr) : 1;
            }
            const bool use_fused_rtg = (s_fused_rtg > 0 && gpu_grp_mode == 3 && T >= 2 && T <= 8 &&
                                        eng->pso_moe_router_topk_group_gpu4_f16 && eng->buf_cur_f16 && eng->pso_moe_gu_grp[EL.gate_type] &&
                                        (eng->pso_moe_down_grp_w64[EL.down_type] || eng->pso_moe_down_grp[EL.down_type]));
            const bool use_m1_grp2 = (use_fused_rtg && s->m1_moe && s->pso_m1_rtg2_f16 &&
                                      s->pso_m1_moe_gu[EL.gate_type] && s->pso_m1_moe_dn[EL.down_type]);

            // Wave 2 (CONCURRENT): Router topk (+ fused chunk-2/4 grouping + cur_f32->f16!) || (ShExp down if fused, else ShExp SwiGLU)!
            if (use_fused_rtg) {
                id<MTLComputePipelineState> rtg_pso = use_m1_grp2
                    ? s->pso_m1_rtg2_f16
                    : ((s->dec_rtg_fast > 0 && cur_f16_ready && eng->pso_moe_router_topk_group_gpu4_bm_nof16)
                        ? eng->pso_moe_router_topk_group_gpu4_bm_nof16
                        : ((s->dec_rtg_fast > 0 && eng->pso_moe_router_topk_group_gpu4_bm_f16)
                            ? eng->pso_moe_router_topk_group_gpu4_bm_f16
                            : eng->pso_moe_router_topk_group_gpu4_f16));
                [enc setComputePipelineState:rtg_pso];
                [enc setBuffer:eng->buf_router_logits offset:0 atIndex:0];
                [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:1];
                [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:4];
                [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:5];
                [enc setBuffer:s->buf_moe_ind_gu      offset:0 atIndex:6];
                [enc setBuffer:s->buf_moe_ind_dn      offset:0 atIndex:7];
                [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:8];
                [enc setBuffer:eng->buf_cur_f16       offset:0 atIndex:9];
                [enc setBytes:&uT length:4 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:ep_res.pso_router_topk];
                [enc setBuffer:eng->buf_router_logits offset:0 atIndex:0];
                [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:1];
                [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
                [enc setBytes:&uT length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            bool sh_down_done = false;
            if (gu_swiglu_done) {
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, T);
                sh_down_done = true;
            } else {
                uint32_t uN = (uint32_t)(T * Q4_FF);
                if (s->dec_wide_spread > 0 && s->pso_exp_wide_shexp_swiglu) {
                    [enc setComputePipelineState:s->pso_exp_wide_shexp_swiglu];
                    [enc setBuffer:s->buf_sh_g   offset:0 atIndex:0];
                    [enc setBuffer:s->buf_sh_u   offset:0 atIndex:1];
                    [enc setBuffer:s->buf_sh_act offset:0 atIndex:2];
                    [enc setBytes:&uN length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((uN + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:s->pso_shexp_swiglu];
                    [enc setBuffer:s->buf_sh_g   offset:0 atIndex:0];
                    [enc setBuffer:s->buf_sh_u   offset:0 atIndex:1];
                    [enc setBuffer:s->buf_sh_act offset:0 atIndex:2];
                    [enc setBytes:&uN length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(uN, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            m4_conc_barrier(enc);

            id<MTLBuffer> slab_buf = eng->mmap_direct_experts ? s->mmap_experts[il].buf : eng->buf_slru;
            MoeArgsHost margs = eng->mmap_direct_experts
                ? MoeArgsHost{ 0ULL, s->mmap_experts[il].stride_gu,
                               s->mmap_experts[il].off_gate, s->mmap_experts[il].off_up, s->mmap_experts[il].off_down,
                               uT, 0u }
                : MoeArgsHost{ (uint64_t)EL.slab_byte_off, (uint64_t)EL.slot_bytes,
                               (uint64_t)EL.slot_off_gate, (uint64_t)EL.slot_off_up, (uint64_t)EL.slot_off_down,
                               uT, 0u };
            const size_t down_stride = eng->mmap_direct_experts ? s->mmap_experts[il].stride_down : 0;

            if (gpu_grp_mode == 4 && eng->pso_moe_group_gpu && eng->pso_moe_gu_grp8reg[EL.gate_type] && eng->pso_moe_down_grp8_w64[EL.down_type]) {
                // Wave 3a (CONCURRENT): Full 1..8 unique-expert GPU route dedup || ShExp down!
                uint32_t n_pairs = uT * Q4_TOP_K;
                [enc setComputePipelineState:eng->pso_moe_group_gpu];
                [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:0];
                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:1];
                [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:3];
                [enc setBuffer:s->buf_moe_ind_gu      offset:0 atIndex:4];
                [enc setBuffer:s->buf_moe_ind_dn      offset:0 atIndex:5];
                [enc setBytes:&n_pairs length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, T);
                m4_conc_barrier(enc);

                // Wave 3b (CONCURRENT): Register-only 1..8 unique-expert moe_gu_grp8reg || ShExp gate!
                MoeArgsHost ga = margs;
                ga.n_active = n_pairs;
                [enc setComputePipelineState:eng->pso_moe_gu_grp8reg[EL.gate_type]];
                [enc setBuffer:slab_buf               offset:0 atIndex:0];
                [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:1];
                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:4];
                [enc setBuffer:eng->buf_moe_act       offset:0 atIndex:5];
                [enc setBytes:&ga length:sizeof(ga) atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_gu indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc setComputePipelineState:s->pso_shexp_gate];
                [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                [enc setBytes:&uT length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                m4_conc_barrier(enc);

                // Wave 4: Register-only 1..8 unique-expert 64-TG-wide moe_down_grp8_w64!
                MoeArgsHost da = ga;
                if (down_stride && da.slot_bytes) da.slot_bytes = down_stride;
                [enc setComputePipelineState:eng->pso_moe_down_grp8_w64[EL.down_type]];
                [enc setBuffer:slab_buf               offset:0 atIndex:0];
                [enc setBuffer:eng->buf_moe_act       offset:0 atIndex:1];
                [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:4];
                [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:5];
                [enc setBuffer:eng->buf_moe_down_tmp  offset:0 atIndex:6];
                [enc setBytes:&da length:sizeof(da) atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_dn indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                if (il == 0 || !s->pso_comb_moe8_norm4) {
                    m4_conc_barrier(enc);
                    [enc setComputePipelineState:eng->pso_moe_reduce8];
                    [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
                    [enc setBytes:&uT length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    prev_moe8 = false;
                } else {
                    prev_moe8 = true;
                }
            } else if ((gpu_grp_mode == 2 || gpu_grp_mode == 3) && eng->pso_moe_group_gpu4 && eng->pso_moe_gu_grp[EL.gate_type]) {
                static int s_moe_gu_f16 = -1;
                if (s_moe_gu_f16 < 0) {
                    const char *ef = getenv("Q4H_MOE_GU_F16");
                    s_moe_gu_f16 = ef ? atoi(ef) : (s->is_wide_gpu || s->nax_resident_opt ? 1 : 0);
                }
                static int s_moe_dn_fp = -1;
                if (s_moe_dn_fp < 0) {
                    const char *ed = getenv("Q4H_MOE_DN_FP");
                    s_moe_dn_fp = ed ? atoi(ed) : 1;
                }
                const bool use_gu_f16 = (s_moe_gu_f16 > 0 && eng->buf_cur_f16 &&
                                         (m3u_short_pf_graph ? (s->pso_m3u_grp4_f16 != nil) : (eng->pso_moe_group_gpu4_f16 != nil)) &&
                                         eng->pso_moe_gu_grp_f16[EL.gate_type]);
                uint32_t n_pairs = uT * Q4_TOP_K;
                if (!use_fused_rtg) {
                    // Wave 3a (CONCURRENT): GPU chunk-4 route dedup (+ FREE cur_f32->cur_f16!) || ShExp down!
                    if (use_gu_f16) {
                        [enc setComputePipelineState:(m3u_short_pf_graph ? s->pso_m3u_grp4_f16 : eng->pso_moe_group_gpu4_f16)];
                        [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:0];
                        [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:1];
                        [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:2];
                        [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:3];
                        [enc setBuffer:s->buf_moe_ind_gu      offset:0 atIndex:4];
                        [enc setBuffer:s->buf_moe_ind_dn      offset:0 atIndex:5];
                        [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:6];
                        [enc setBuffer:eng->buf_cur_f16       offset:0 atIndex:7];
                        [enc setBytes:&n_pairs length:4 atIndex:8];
                    } else {
                        [enc setComputePipelineState:eng->pso_moe_group_gpu4];
                        [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:0];
                        [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:1];
                        [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:2];
                        [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:3];
                        [enc setBuffer:s->buf_moe_ind_gu      offset:0 atIndex:4];
                        [enc setBuffer:s->buf_moe_ind_dn      offset:0 atIndex:5];
                        [enc setBytes:&n_pairs length:4 atIndex:6];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (!sh_down_done) {
                        m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, T);
                        sh_down_done = true;
                    }
                    m4_conc_barrier(enc);
                }

                // Wave 3 (CONCURRENT): Register-only moe_gu_grp4 || (sh_down when fused_rtg && !sh_down_done, else sh_gate)!
                static int s_moe_gu_nr = -1;
                if (s_moe_gu_nr < 0) {
                    const char *e = getenv("Q4H_MOE_GU_NR");
                    s_moe_gu_nr = e ? atoi(e) : 2;
                }
                const bool moe_lr = (s->dec_moe_reg > 0);
                auto pick_gu = [&](auto &lr_arr, auto &orig_arr) {
                    return (moe_lr && lr_arr[EL.gate_type]) ? lr_arr[EL.gate_type] : orig_arr[EL.gate_type];
                };
                MoeArgsHost ga = margs;
                ga.n_active = n_pairs;
                id<MTLComputePipelineState> pso_gu = (use_m1_grp2 && use_gu_f16)
                    ? s->pso_m1_moe_gu[EL.gate_type]
                    : (use_gu_f16
                        ? pick_gu(eng->pso_moe_gu_grp_f16_lowreg, eng->pso_moe_gu_grp_f16)
                        : ((s_moe_gu_nr == 4 && eng->pso_moe_gu_grp_nr4[EL.gate_type])
                           ? pick_gu(eng->pso_moe_gu_grp_nr4_lowreg, eng->pso_moe_gu_grp_nr4)
                           : pick_gu(eng->pso_moe_gu_grp_lowreg, eng->pso_moe_gu_grp)));
                [enc setComputePipelineState:pso_gu];
                [enc setBuffer:slab_buf               offset:0 atIndex:0];
                [enc setBuffer:(use_gu_f16 ? eng->buf_cur_f16 : eng->buf_cur_f32) offset:0 atIndex:1];
                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:4];
                [enc setBuffer:eng->buf_moe_act       offset:0 atIndex:5];
                [enc setBytes:&ga length:sizeof(ga) atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_gu indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                bool sh_gate_done = false;
                if (use_fused_rtg && !sh_down_done) {
                    m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, T);
                    sh_down_done = true;
                } else {
                    if (s->dec_wide_spread > 0 && s->pso_exp_wide_shexp_gate) {
                        [enc setComputePipelineState:s->pso_exp_wide_shexp_gate];
                        [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                        [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                        [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                        [enc setBytes:&uT length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(8, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc setComputePipelineState:s->pso_shexp_gate];
                        [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                        [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                        [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                        [enc setBytes:&uT length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    sh_gate_done = true;
                }
                m4_conc_barrier(enc);

                // Wave 4 (CONCURRENT): moe_down_grp_w64_fp || (sh_gate if not yet done)!
                if (gpu_grp_mode == 3 && (eng->pso_moe_down_grp_w64[EL.down_type] || eng->pso_moe_down_grp[EL.down_type])) {
                    auto pick_dn = [&](auto &lr_arr, auto &orig_arr) {
                        return (moe_lr && lr_arr[EL.down_type]) ? lr_arr[EL.down_type] : orig_arr[EL.down_type];
                    };
                    MoeArgsHost da = ga;
                    if (down_stride && da.slot_bytes) da.slot_bytes = down_stride;
                    id<MTLComputePipelineState> pso_dn = use_m1_grp2
                        ? s->pso_m1_moe_dn[EL.down_type]
                        : ((s_moe_dn_fp > 0 && eng->pso_moe_down_grp_w64_fp[EL.down_type])
                            ? pick_dn(eng->pso_moe_down_grp_w64_fp_lowreg, eng->pso_moe_down_grp_w64_fp)
                            : (eng->pso_moe_down_grp_w64[EL.down_type]
                                ? pick_dn(eng->pso_moe_down_grp_w64_lowreg, eng->pso_moe_down_grp_w64)
                                : pick_dn(eng->pso_moe_down_grp_lowreg, eng->pso_moe_down_grp)));
                    [enc setComputePipelineState:pso_dn];
                    [enc setBuffer:slab_buf               offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_moe_act       offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:4];
                    [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:5];
                    [enc setBuffer:eng->buf_moe_down_tmp  offset:0 atIndex:6];
                    [enc setBytes:&da length:sizeof(da) atIndex:7];
                    [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_dn indirectBufferOffset:0
                                          threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    if (!sh_gate_done) {
                        if (s->dec_wide_spread > 0 && s->pso_exp_wide_shexp_gate) {
                            [enc setComputePipelineState:s->pso_exp_wide_shexp_gate];
                            [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                            [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                            [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                            [enc setBytes:&uT length:4 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(8, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        } else {
                            [enc setComputePipelineState:s->pso_shexp_gate];
                            [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                            [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                            [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                            [enc setBytes:&uT length:4 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(1, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    }
                    // Layers 1..39 fuse moe_reduce8 directly into the next layer's mhc_combine_moe8_sh_norm4_f32!
                    // Only layer 0 (followed by layer 1 PLE) still needs standalone moe_reduce8.
                    if (il == 0 || !s->pso_comb_moe8_norm4) {
                        m4_conc_barrier(enc);
                        [enc setComputePipelineState:eng->pso_moe_reduce8];
                        [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                        [enc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
                        [enc setBytes:&uT length:4 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1)
                       threadsPerThreadgroup:MTLSizeMake(s->dec_wide_spread > 0 ? 32 : 64, 1, 1)];
                        prev_moe8 = false;
                    } else {
                        prev_moe8 = true;
                    }
                } else {
                    MoeArgsHost da = margs;
                    if (down_stride && da.slot_bytes) da.slot_bytes = down_stride;
                    [enc setComputePipelineState:eng->pso_moe_down[EL.down_type]];
                    [enc setBuffer:slab_buf        offset:0 atIndex:0];
                    [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
                    [enc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
                    [enc setBuffer:eng->buf_r_wts   offset:0 atIndex:3];
                    [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4];
                    [enc setBytes:&da length:sizeof(da) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
                    prev_moe8 = false;
                }
            } else {
                prev_moe8 = false;
                // Wave 3 (CONCURRENT): Direct 8-way MoE gate+up+SwiGLU || ShExp down!
                [enc setComputePipelineState:eng->pso_moe_gu[EL.gate_type]];
                [enc setBuffer:slab_buf        offset:0 atIndex:0];
                [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
                [enc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
                [enc setBytes:&margs length:sizeof(margs) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, (NSUInteger)T)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, T);
                m4_conc_barrier(enc);

                // Wave 4 (CONCURRENT): Direct 8-way MoE down+reduce || ShExp gate!
                MoeArgsHost da = margs;
                if (down_stride && da.slot_bytes) da.slot_bytes = down_stride;
                [enc setComputePipelineState:eng->pso_moe_down[EL.down_type]];
                [enc setBuffer:slab_buf        offset:0 atIndex:0];
                [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
                [enc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
                [enc setBuffer:eng->buf_r_wts   offset:0 atIndex:3];
                [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4];
                [enc setBytes:&da length:sizeof(da) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
                [enc setComputePipelineState:s->pso_shexp_gate];
                [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                [enc setBytes:&uT length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, uT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            eng->layer_hits[il] += (uint64_t)(T * Q4_TOP_K);
            eng->stats.slru_hits += (uint64_t)(T * Q4_TOP_K);
        }
        s->ple_split = false;
        s->resident_graph_cb   = cb;
        s->resident_graph_enc  = enc;
        s->resident_graph_T    = T;
        s->resident_graph_moe8 = prev_moe8;
        return;
    }

    static int s_prof_pf = -1;
    if (s_prof_pf < 0) {
        const char *ep = getenv("Q4H_PROFILE_PF");
        s_prof_pf = ep ? atoi(ep) : 0;
    }
    if (s_prof_pf > 0 && T >= 1024 && il_start == 0 && il_end == 40) {
        static bool pf_dumped = false;
        if (!pf_dumped) {
            pf_dumped = true;
            auto t_cb = [&](const char *name, auto &&fn) {
                double ms = 1e9;                // best of 3: the first pass pays page faults and PSO warm-up
                for (int rep = 0; rep < 3; ++rep) {
                    id<MTLCommandBuffer> pcb = q4h_new_cb(eng->queue);
                    id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
                    fn(pcb, penc);
                    [penc endEncoding];
                    [pcb commit];
                    [pcb waitUntilCompleted];
                    if (pcb.GPUEndTime > pcb.GPUStartTime) ms = std::min(ms, (pcb.GPUEndTime - pcb.GPUStartTime) * 1000.0);
                }
                printf("  [PF_STAGE T=%d] %-16s = %.2f ms\n", T, name, ms);
            };
            printf("[PROFILE_PF T=%d] Layer 0 (GDN) & Layer 2 (QSA) exact GPU stages:\n", T);
            const auto &L0 = s->layers[0];
            t_cb("L0_prefix", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) { m4_encode_layer_prefix_cb(eng, s, pcb, pe, 0, T, false); });
            t_cb("L5_prefix(mix)", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) { m4_encode_layer_prefix_cb(eng, s, pcb, pe, 5, T, false); });
            t_cb("L0_qkv_gate", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) { m4_encode_dense_mm_cb(pcb, pe, s, eng->dev, L0.attn_qkv_gate, eng->buf_cur_f32, 0, s->buf_qkvz, 0, T, 0, 1.0f, false); });
            t_cb("L0_ba", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) { m4_encode_dense_mm_cb(pcb, pe, s, eng->dev, L0.ssm_beta_alpha, eng->buf_cur_f32, 0, s->buf_ba, 0, T, 0, 1.0f, true); });
            GdnArgsHost ga0 = { uT, 0u, 0u, 0u };
            t_cb("L0_gdn_conv", [&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> __strong &pe) {
                [pe setComputePipelineState:s->pso_gdn_conv_par];
                [pe setBuffer:s->buf_qkvz offset:0 atIndex:0];
                [pe setBuffer:s->dense_bufs[L0.ssm_conv1d.buf_idx] offset:L0.ssm_conv1d.off atIndex:1];
                [pe setBuffer:s->gdn_conv_state[0] offset:0 atIndex:2];
                [pe setBuffer:s->buf_conv_out offset:0 atIndex:3];
                [pe setBytes:&ga0 length:sizeof(ga0) atIndex:4];
                [pe dispatchThreadgroups:MTLSizeMake(8192 / 64, (uT + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            });
            t_cb("L0_gdn_recur", [&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> __strong &pe) {
                m4_encode_gdn_recur_chunk(s, pe, L0, 0, rd_ping, wr_ping, ga0);
            });
            t_cb("L0_gdn_normgate", [&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> __strong &pe) {
                m4_encode_gdn_norm_gate(s, pe, L0, uT);
            });
            t_cb("L0_ssm_out", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) { m4_encode_dense_mm_cb(pcb, pe, s, eng->dev, L0.ssm_out, s->buf_gdn_out, 0, s->buf_attn_out, 0, T); });
            t_cb("L0_comb+hc_ffn", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) {
                m4_encode_hc_mix_cb(eng, s, pcb, pe, 0, true, T, 0, false, true);
            });
            t_cb("L0_router", [&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> __strong &pe) { m4_encode_router(eng, pe, 0, T); });
            t_cb("L0_shexp", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) { m4_encode_shexp_cb(eng, s, pcb, pe, 0, T); });
            const auto &L2 = s->layers[3];
            int q2 = L2.qsa_idx;
            QsaFullArgsHost qa2 = { (uint32_t)pos0, uT, (uint32_t)s->max_ctx };
            t_cb("L3_qsa_qkv", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) {
                m4_encode_dense_mm_cb(pcb, pe, s, eng->dev, L2.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, T, 0, 1.0f, false);
                m4_encode_dense_mm_cb(pcb, pe, s, eng->dev, L2.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, T, 0, 1.0f, true);
                m4_encode_dense_mm_cb(pcb, pe, s, eng->dev, L2.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, T, 0, 1.0f, true);
            });
            t_cb("L3_qsa_prep", [&](id<MTLCommandBuffer>, id<MTLComputeCommandEncoder> __strong &pe) {
                m4_prepare_qsa_query(eng, s, pe, 3, qa2);
                m4_encode_qsa_prep_kv(eng, s, pe, L2, q2, qa2);
            });
            t_cb("L3_qsa_attend", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) { m4_attend_qsa_cb(eng, s, pcb, pe, q2, qa2); });
            t_cb("L3_qsa_out", [&](id<MTLCommandBuffer> pcb, id<MTLComputeCommandEncoder> __strong &pe) { m4_encode_dense_mm_cb(pcb, pe, s, eng->dev, L2.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, T); });
            fflush(stdout);
        }
    }

    // Swift passes a contiguous GPU range. Keep the final layer independent
    // so no work is deferred across an ANE handoff, output head or return.
    const bool chain = s->chain_gpu_trunk && !s->ane_shexp_launch &&
                       (!s->next_route.logits || s->next_reads) &&
                       save_gdn_rb && !use_seq_pf && !skip_last_moe && T >= 1 && T <= M4_MAX_VERIFY_T;
    const bool overlap = chain && s->next_reads && s->next_reads->demand_group;
    const auto encode_trunk = [&](int il, id<MTLCommandBuffer> __strong &cb, bool need_wait_sh,
                                  id<MTLCommandBuffer> __strong &prefix_cb,
                                  id<MTLCommandBuffer> __strong &projection_cb) {
        const auto &L = s->layers[il];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_encode_layer_prefix_cb(eng, s, cb, enc, il, T, save_gdn_rb);

        if (!L.is_qsa) {
            int g = L.gdn_idx;
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_qkv_gate,  eng->buf_cur_f32, 0, s->buf_qkvz, 0, T, 0, 1.0f, false);
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.ssm_beta_alpha, eng->buf_cur_f32, 0, s->buf_ba,   0, T, 0, 1.0f, true);

            if (save_gdn_rb) {
                [enc setComputePipelineState:s->pso_gdn_save_qkv];
                [enc setBuffer:s->buf_qkvz         offset:0 atIndex:0];
                [enc setBuffer:s->gdn_qkv_saved[g] offset:0 atIndex:1];
                [enc setBytes:&uT length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            GdnArgsHost ga = { uT, (uint32_t)g, save_gdn_rb ? 1u : 0u, 0u };
            if (T >= 32 && !save_gdn_rb && s->pso_gdn_conv_par && s->pso_gdn_conv_upd) {
                [enc setComputePipelineState:s->pso_gdn_conv_par];
                [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:s->pso_gdn_conv_upd];
                [enc setBuffer:s->buf_qkvz          offset:0 atIndex:0];
                [enc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:1];
                [enc setBytes:&ga length:sizeof(ga) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:s->pso_gdn_conv];
                [enc setBuffer:s->buf_qkvz                             offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx]     offset:L.ssm_conv1d.off atIndex:1];
                [enc setBuffer:s->gdn_conv_state[g]                    offset:0 atIndex:2];
                [enc setBuffer:s->gdn_conv_bak[g]                      offset:0 atIndex:3];
                [enc setBuffer:s->buf_conv_out                         offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            if (((T >= 32 && s->pso_gdn_chunk16) || (T >= 16 && s->m3u_opt && s->pso_m3u_gdn_c8)) && !save_gdn_rb) {
                m4_encode_gdn_recur_chunk(s, enc, L, g, rd_ping, wr_ping, ga);
            } else {
                m4_encode_gdn_recur_decode(s, enc, L, g, rd_ping, wr_ping, ga);
            }

            m4_encode_gdn_norm_gate(s, enc, L, uT);

            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.ssm_out, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
        } else {
            int q = L.qsa_idx;
            const bool use_amx_kv = s->a18_amx && T >= 64 && !need_wait_sh &&
                                    L.attn_k.type == Q4_TYPE_BF16 && L.attn_v.type == Q4_TYPE_BF16 &&
                                    s->dense_bufs[L.attn_k.buf_idx].contents != nullptr &&
                                    s->dense_bufs[L.attn_v.buf_idx].contents != nullptr &&
                                    s->buf_k_in.contents != nullptr && s->buf_v_in.contents != nullptr;
            const int tail = (!use_amx_kv && use_seq_pf && !need_wait_sh) ? m4_kv_tail_rows(s, L, T) : 0;
            if (use_amx_kv || tail) {
                [enc endEncoding];
                prefix_cb = cb;
                [prefix_cb commit];
                cb = q4h_new_cb(eng->queue);
                enc = [cb computeCommandEncoder];
            }
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, T, 0, 1.0f, false);
            if (use_amx_kv) {
                [enc endEncoding];
                [cb commit];
                m4_amx_qsa_kv(eng, s, L, T, prefix_cb);
                cb = q4h_new_cb(eng->queue);
                enc = [cb computeCommandEncoder];
            } else {
                m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, T - tail, 0, 1.0f, tail == 0);
                m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, T - tail, 0, 1.0f, tail == 0);
                if (tail) {
                    [enc endEncoding];
                    projection_cb = cb;
                    [projection_cb commit];
                    const auto *cur = (const float *)eng->buf_cur_f32.contents;
                    m4_project_kv_tail(s, L, cur + size_t(T - tail) * Q4_D, tail, prefix_cb);
                    cb = q4h_new_cb(eng->queue);
                    m4_encode_kv_tail_copy(s, cb, T - tail, tail);
                    enc = [cb computeCommandEncoder];
                }
            }

            QsaFullArgsHost qa = { (uint32_t)pos0, uT, (uint32_t)s->max_ctx };
            q4h_ensure_mrope_buf(eng, (int)(qa.pos_start + qa.T + 16));
            uint32_t q_prep_y = (T >= 16 && s->has_nax) ? ((uT + 7u) & ~7u) : uT;
            [enc setComputePipelineState:s->pso_qsa_prep_q];
            [enc setBuffer:s->buf_q_full                         offset:0 atIndex:0];
            [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx]  offset:L.attn_q_norm.off atIndex:1];
            [enc setBuffer:s->buf_q_fp16                         offset:0 atIndex:2];
            [enc setBuffer:s->buf_q_gate                         offset:0 atIndex:3];
            [enc setBytes:&qa length:sizeof(qa) atIndex:4];
            [enc setBuffer:eng->buf_mrope_pos                    offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(16, q_prep_y, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa);
            m4_attend_qsa_cb(eng, s, cb, enc, q, qa);

            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
        }

        if (s->m3u_mps_dense && T >= 24 && !s->next_route.logits) {
            m4_encode_hc_mix_cb(eng, s, cb, enc, il, true, T, 0, false, /*combine_single=*/true);
        } else {
            [enc setComputePipelineState:s->pso_comb_single];
            [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
            [enc setBuffer:s->buf_attn_out  offset:0 atIndex:1];
            [enc setBuffer:eng->buf_inject  offset:0 atIndex:2];
            [enc setBytes:&uT length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            if (!use_seq_pf) m4_encode_next_route(eng, s, enc, il, T);
            m4_encode_hc_mix_cb(eng, s, cb, enc, il, true, T);
        }
        m4_encode_router(eng, enc, il, T);
        if (!(skip_last_moe && il == il_end - 1)) {
            m4_encode_pack_shexp_ane(eng, s, enc, T);
        }

        [enc endEncoding];
    };

    // M3 Ultra Zero-Sync Continuous Multi-Layer Resident Prefill:
    // Eliminates all 40 per-layer CPU-GPU sync drains via 1-TG GPU moe_group_prefill_m3u + indirect dispatch!
    const bool m3u_nosync = s->m3u_opt && s->m3u_moe_prefill && eng->all_experts_resident && !eng->has_nax &&
                            !save_gdn_rb && !use_seq_pf && !s->ane_shexp_launch && !s->pf_passage &&
                            !s->pf_router_seed.extra_limit && T >= 16 &&
                            s->pso_m3u_grp_pf && s->pso_m3u_x_to_half && s->pso_m3u_swiglu_f16 &&
                            s->buf_moe_ind_gu && s->buf_moe_ind_dn && eng->pso_moe_reduce8_f16 &&
                            eng->buf_moe_down_tmp.length >= (size_t)T * Q4_TOP_K * 2 * Q4_FF * sizeof(uint16_t);
    if (m3u_nosync) {
        const size_t m3u_xh_len = (size_t)T * Q4_D * sizeof(uint16_t);
        if (!s->buf_m3u_xh || s->buf_m3u_xh.length < m3u_xh_len)
            s->buf_m3u_xh = [eng->dev newBufferWithLength:m3u_xh_len options:MTLResourceStorageModePrivate];
        if (s->buf_m3u_xh) {
            static int s_m3u_short_moe4 = -1;
            if (s_m3u_short_moe4 < 0) {
                const char *em4 = getenv("Q4H_M3U_SHORT_MOE4");
                s_m3u_short_moe4 = em4 ? atoi(em4) : 1;
            }
            const bool use_short_moe4 = (s_m3u_short_moe4 > 0) && (T <= 64) &&
                                        s->pso_m3u_grp4_f16 != nil && eng->buf_cur_f16 != nil &&
                                        eng->buf_cur_f16.length >= (size_t)T * Q4_D * sizeof(uint16_t) &&
                                        eng->buf_moe_down_tmp.length >= (size_t)T * Q4_TOP_K * Q4_D * sizeof(float);
            const bool single_cb_short = (T <= 128);
            id<MTLCommandBuffer> shared_cb = single_cb_short ? q4h_new_cb(eng->queue) : nil;
            id<MTLCommandBuffer> last_cb = nil;
            for (int il = il_start; il < il_end; il++) {
                @autoreleasepool {
                    const auto &EL = eng->layers[il];
                    const bool layer_ok = s->pso_m3u_gu_split_f16[EL.gate_type] && s->pso_m3u_down_f16[EL.down_type];
                    if (!layer_ok) {
                        // Rare fallback if an unsupported quant type appears
                        if (shared_cb) { [shared_cb commit]; [shared_cb waitUntilCompleted]; shared_cb = q4h_new_cb(eng->queue); }
                        if (last_cb) { [last_cb waitUntilCompleted]; last_cb = nil; }
                        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
                        id<MTLCommandBuffer> p1 = nil, p2 = nil;
                        encode_trunk(il, cb, false, p1, p2);
                        q4h_commit_and_wait_fast(eng, cb, -2);
                        if (!(skip_last_moe && il == il_end - 1))
                            m4_run_ffn_shexp_and_moe_async(eng, s, il, T, false, false);
                        continue;
                    }
                    id<MTLCommandBuffer> cb = shared_cb ?: q4h_new_cb(eng->queue);
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    m4_encode_layer_prefix_cb(eng, s, cb, enc, il, T, false);

                    const auto &L = s->layers[il];
                    if (!L.is_qsa) {
                        int g = L.gdn_idx;
                        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_qkv_gate,  eng->buf_cur_f32, 0, s->buf_qkvz, 0, T, 0, 1.0f, false);
                        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.ssm_beta_alpha, eng->buf_cur_f32, 0, s->buf_ba,   0, T, 0, 1.0f, true);
                        GdnArgsHost ga = { uT, (uint32_t)g, 0u, 0u };
                        if (T >= 32 && s->pso_gdn_conv_par && s->pso_gdn_conv_upd) {
                            [enc setComputePipelineState:s->pso_gdn_conv_par];
                            [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                            [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                            [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                            [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:3];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [enc setComputePipelineState:s->pso_gdn_conv_upd];
                            [enc setBuffer:s->buf_qkvz          offset:0 atIndex:0];
                            [enc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:1];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else {
                            [enc setComputePipelineState:s->pso_gdn_conv];
                            [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                            [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                            [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                            [enc setBuffer:s->gdn_conv_bak[g]                  offset:0 atIndex:3];
                            [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:4];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                        m4_encode_gdn_recur_chunk(s, enc, L, g, rd_ping, wr_ping, ga);
                        m4_encode_gdn_norm_gate(s, enc, L, uT);
                        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.ssm_out, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
                    } else {
                        int q = L.qsa_idx;
                        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, T, 0, 1.0f, false);
                        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, T, 0, 1.0f, true);
                        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, T, 0, 1.0f, true);
                        QsaFullArgsHost qa = { (uint32_t)pos0, uT, (uint32_t)s->max_ctx };
                        m4_prepare_qsa_query(eng, s, enc, il, qa);
                        m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa);
                        m4_attend_qsa_cb(eng, s, cb, enc, q, qa);
                        m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
                    }

                    m4_encode_hc_mix_cb(eng, s, cb, enc, il, true, T, 0, false, /*combine_single=*/true);
                    m4_encode_router(eng, enc, il, T);

                    if (!(skip_last_moe && il == il_end - 1)) {
                        m4_encode_shexp_cb(eng, s, cb, enc, il, T);

                        // GPU-side 1-TG route grouping + indirect MoE (0 CPU sync!)
                        const uint32_t n_pairs = uT * Q4_TOP_K;
                        if (use_short_moe4 && eng->pso_moe_gu_grp_f16[EL.gate_type] &&
                            (eng->pso_moe_down_grp_w64_fp[EL.down_type] || eng->pso_moe_down_grp_w64[EL.down_type])) {
                            [enc setComputePipelineState:s->pso_m3u_grp4_f16];
                            [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:0];
                            [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:1];
                            [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:2];
                            [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:3];
                            [enc setBuffer:s->buf_moe_ind_gu      offset:0 atIndex:4];
                            [enc setBuffer:s->buf_moe_ind_dn      offset:0 atIndex:5];
                            [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:6];
                            [enc setBuffer:eng->buf_cur_f16       offset:0 atIndex:7];
                            [enc setBytes:&n_pairs length:4 atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            id<MTLBuffer> slab_buf = eng->mmap_direct_experts ? s->mmap_experts[il].buf : eng->buf_slru;
                            MoeArgsHost ga = eng->mmap_direct_experts
                                ? MoeArgsHost{ 0ULL, s->mmap_experts[il].stride_gu,
                                               s->mmap_experts[il].off_gate, s->mmap_experts[il].off_up, s->mmap_experts[il].off_down,
                                               uT, n_pairs }
                                : MoeArgsHost{ (uint64_t)EL.slab_byte_off, (uint64_t)EL.slot_bytes,
                                               (uint64_t)EL.slot_off_gate, (uint64_t)EL.slot_off_up, (uint64_t)EL.slot_off_down,
                                               uT, n_pairs };
                            [enc setComputePipelineState:eng->pso_moe_gu_grp_f16[EL.gate_type]];
                            [enc setBuffer:slab_buf               offset:0 atIndex:0];
                            [enc setBuffer:eng->buf_cur_f16       offset:0 atIndex:1];
                            [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                            [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:3];
                            [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:4];
                            [enc setBuffer:eng->buf_moe_act       offset:0 atIndex:5];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:6];
                            [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_gu indirectBufferOffset:0
                                                  threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                            MoeArgsHost da = ga;
                            if (eng->mmap_direct_experts && s->mmap_experts[il].stride_down && da.slot_bytes)
                                da.slot_bytes = s->mmap_experts[il].stride_down;
                            id<MTLComputePipelineState> pso_dn = eng->pso_moe_down_grp_w64_fp[EL.down_type]
                                ?: eng->pso_moe_down_grp_w64[EL.down_type];
                            [enc setComputePipelineState:pso_dn];
                            [enc setBuffer:slab_buf               offset:0 atIndex:0];
                            [enc setBuffer:eng->buf_moe_act       offset:0 atIndex:1];
                            [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
                            [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                            [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:4];
                            [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:5];
                            [enc setBuffer:eng->buf_moe_down_tmp  offset:0 atIndex:6];
                            [enc setBytes:&da length:sizeof(da) atIndex:7];
                            [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_dn indirectBufferOffset:0
                                                  threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                            [enc setComputePipelineState:eng->pso_moe_reduce8];
                            [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                            [enc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
                            [enc setBytes:&uT length:4 atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        } else {
                            const uint32_t n4      = (uint32_t)((size_t)T * Q4_D / 4);
                            static int s_m3u_moe_mode = -1;
                            if (s_m3u_moe_mode < 0) {
                                const char *emm = getenv("Q4H_M3U_MOE_MODE");
                                s_m3u_moe_mode = emm ? atoi(emm) : 1;
                            }
                            [enc setComputePipelineState:s->pso_m3u_grp_pf];
                            [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:0];
                            [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:1];
                            [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:2];
                            [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:3];
                            [enc setBuffer:s->buf_moe_ind_gu      offset:0 atIndex:4];
                            [enc setBuffer:s->buf_moe_ind_dn      offset:0 atIndex:5];
                            [enc setBytes:&n_pairs length:4 atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc setComputePipelineState:s->pso_m3u_x_to_half];
                            [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:0];
                            [enc setBuffer:s->buf_m3u_xh    offset:0 atIndex:1];
                            [enc setBytes:&n4 length:4 atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            id<MTLBuffer> slab_buf = nil;
                            MoeMmArgsHost ma = {};
                            if (eng->mmap_direct_experts && s->mmap_experts[il].buf != nil) {
                                const auto &me = s->mmap_experts[il];
                                slab_buf = me.buf;
                                ma = { me.off_gate, me.off_up, me.off_down, me.stride_gu, me.stride_gu, me.stride_down, uT, 0u };
                            } else {
                                slab_buf = eng->buf_slru;
                                ma = { (uint64_t)EL.slab_byte_off + EL.slot_off_gate,
                                       (uint64_t)EL.slab_byte_off + EL.slot_off_up,
                                       (uint64_t)EL.slab_byte_off + EL.slot_off_down,
                                       (uint64_t)EL.slot_bytes, (uint64_t)EL.slot_bytes, (uint64_t)EL.slot_bytes, uT, 0u };
                            }

                            if (s_m3u_moe_mode >= 1 && s->pso_m3u_gu_fused_f16[EL.gate_type]) {
                                [enc setComputePipelineState:s->pso_m3u_gu_fused_f16[EL.gate_type]];
                                [enc setBuffer:slab_buf               offset:0 atIndex:0];
                                [enc setBuffer:s->buf_m3u_xh          offset:0 atIndex:1];
                                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                                [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:3];
                                [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:4];
                                [enc setBuffer:eng->buf_moe_act       offset:0 atIndex:5];
                                [enc setBytes:&ma length:sizeof(ma) atIndex:6];
                                [enc setThreadgroupMemoryLength:8192 atIndex:0];
                                [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_gu
                                                       indirectBufferOffset:0
                                                      threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                                [enc setComputePipelineState:s->pso_m3u_down_f16[EL.down_type]];
                                [enc setBuffer:slab_buf               offset:0 atIndex:0];
                                [enc setBuffer:eng->buf_moe_act       offset:0 atIndex:1];
                                [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
                                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                                [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:4];
                                [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:5];
                                [enc setBuffer:eng->buf_moe_down_tmp  offset:0 atIndex:6];
                                [enc setBytes:&ma length:sizeof(ma) atIndex:7];
                                [enc setThreadgroupMemoryLength:8192 atIndex:0];
                                [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_dn
                                                       indirectBufferOffset:0
                                                      threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            } else {
                                [enc setComputePipelineState:s->pso_m3u_gu_split_f16[EL.gate_type]];
                                [enc setBuffer:slab_buf               offset:0 atIndex:0];
                                [enc setBuffer:s->buf_m3u_xh          offset:0 atIndex:1];
                                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:2];
                                [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:3];
                                [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:4];
                                [enc setBuffer:eng->buf_moe_down_tmp  offset:0 atIndex:5];
                                [enc setBytes:&ma length:sizeof(ma) atIndex:6];
                                [enc setThreadgroupMemoryLength:8192 atIndex:0];
                                [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_gu
                                                       indirectBufferOffset:0
                                                      threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                                [enc setComputePipelineState:s->pso_m3u_swiglu_f16];
                                [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                                [enc setBuffer:eng->buf_moe_act      offset:0 atIndex:1];
                                [enc setBytes:&n_pairs length:4 atIndex:2];
                                [enc dispatchThreads:MTLSizeMake(Q4_FF / 4, n_pairs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                [enc setComputePipelineState:s->pso_m3u_down_f16[EL.down_type]];
                                [enc setBuffer:slab_buf               offset:0 atIndex:0];
                                [enc setBuffer:eng->buf_moe_act       offset:0 atIndex:1];
                                [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
                                [enc setBuffer:eng->buf_moe_grp_slots offset:0 atIndex:3];
                                [enc setBuffer:eng->buf_moe_grp_offs  offset:0 atIndex:4];
                                [enc setBuffer:eng->buf_moe_grp_tk    offset:0 atIndex:5];
                                [enc setBuffer:eng->buf_moe_down_tmp  offset:0 atIndex:6];
                                [enc setBytes:&ma length:sizeof(ma) atIndex:7];
                                [enc setThreadgroupMemoryLength:8192 atIndex:0];
                                [enc dispatchThreadgroupsWithIndirectBuffer:s->buf_moe_ind_dn
                                                       indirectBufferOffset:0
                                                      threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            }

                            [enc setComputePipelineState:eng->pso_moe_reduce8_f16];
                            [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                            [enc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
                            [enc setBytes:&uT length:4 atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                    }

                    [enc endEncoding];
                    if (!shared_cb) {
                        if (g_q4h_cb_prof) {
                            const int lt = L.is_qsa ? 1 : 0;
                            [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                                if (c.GPUEndTime > c.GPUStartTime) {
                                    std::lock_guard<std::mutex> hold(g_q4h_cb_mu);
                                    s->pf_trunk_type_ms[lt] += (c.GPUEndTime - c.GPUStartTime) * 1000.0;
                                }
                            }];
                        }
                        [cb commit];
                        last_cb = cb;
                    }
                }
            }
            if (shared_cb) {
                [shared_cb commit];
                last_cb = shared_cb;
            }
            s->pending_shexp_cb = nil;
            s->pending_moe_cb   = last_cb;
            return;
        }
    }

    id<MTLCommandBuffer> carry = nil;
    __block bool prepared = false;
    M4TrunkSubmission submission;
    for (int il = il_start; il < il_end; il++) {
        if (il == 39) {
            const int keep = m4_trim39_plan(eng, s, T, pos0, save_gdn_rb, use_seq_pf, skip_last_moe);
            if (keep >= 0) { m4_trim39_run(eng, s, T, pos0, keep); continue; }
        }
        if (T >= 192 && (il == 4 || il == 39)) m4_log_mem(il == 4 ? "pf_L04" : "pf_L39");
        @autoreleasepool {
        if (eng->verify_timing.active) eng->verify_timing.layer = il;
        const bool need_wait_sh = (il >= 1 && s->ane_shexp_pending);
        id<MTLCommandBuffer> prefix_cb = nil, projection_cb = nil;
        id<MTLCommandBuffer> cb = carry ?: q4h_new_cb(eng->queue);
        carry = nil;
        if (!prepared) encode_trunk(il, cb, need_wait_sh, prefix_cb, projection_cb);
        prepared = false;
        if (need_wait_sh && s->ane_shexp_wait) s->ane_shexp_wait(s->ane_shexp_ctx);
        if (submission.submitted) {
            q4h_wait_committed_fast(eng, cb, submission.target, 500);
            submission = {};
        } else {
            q4h_commit_and_wait_fast(eng, cb, (T > M4_MAX_VERIFY_T) ? -2 : 500);
        }
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[4] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            s->pf_trunk_type_ms[s->layers[il].is_qsa ? 1 : 0] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        // QSA routes the entire pass once, even when the experts run in tiles.
        if (s->pf_router_seed.extra_limit && use_seq_pf && s->layers[il].is_qsa)
            m4_capture_router_seed(eng, s, il, T, (const int32_t *)eng->buf_r_ids.contents);
        if (projection_cb) {
            s->stats.ms_trunk_gpu += (prefix_cb.GPUEndTime - prefix_cb.GPUStartTime +
                                      projection_cb.GPUEndTime - projection_cb.GPUStartTime) * 1000; s->site_ms[5] += (prefix_cb.GPUEndTime - prefix_cb.GPUStartTime +
                                      projection_cb.GPUEndTime - projection_cb.GPUStartTime) * 1000;
            // Measure the interval between the aligned projections and the
            // blit that consumes the suffix. It includes scheduling delays.
            if (projection_cb.GPUStartTime > 0 && projection_cb.GPUEndTime > projection_cb.GPUStartTime &&
                cb.GPUStartTime >= projection_cb.GPUEndTime) {
                s->kv_projection_gpu_ms += (projection_cb.GPUEndTime - projection_cb.GPUStartTime) * 1000;
                s->kv_projection_gap_ms += (cb.GPUStartTime - projection_cb.GPUEndTime) * 1000;
                ++s->kv_projection_samples;
            }
        }
        m4_collect_pending_gpu_times(s);

        if (!(skip_last_moe && il == il_end - 1)) {
            if (chain && il + 1 < il_end && !(s->ane_layer_mask & (1ULL << (il + 1))))
                carry = q4h_new_cb(eng->queue);
            M4AppendTrunk append = nil;
            if (carry && overlap) {
                append = ^(id<MTLCommandBuffer> pending) {
                    // Verification never takes the prefill-only path that
                    // submits partial buffers for the Accelerate tail.
                    id<MTLCommandBuffer> prefix = nil, projection = nil;
                    encode_trunk(il + 1, pending, false, prefix, projection);
                    prepared = true;
                };
            }
            m4_run_ffn_shexp_and_moe_async(eng, s, il, T, use_seq_pf, seed_slru_from_pf, carry, append, &submission);
        }
        }
    }
}

void q4h_m4_hybrid_run_gpu_layers(
        q4h_engine_t *eng, int il_start, int il_end,
        int T, int pos0, bool save_gdn_rb,
        bool use_seq_pf, bool seed_slru_from_pf) {
    m4_hybrid_run_gpu_layers_impl(eng, il_start, il_end, T, pos0, save_gdn_rb, use_seq_pf, seed_slru_from_pf, false);
}

void q4h_m4_hybrid_run_gpu_layer_trunk_only(
        q4h_engine_t *eng, int il, int T, int pos0) {
    m4_hybrid_run_gpu_layers_impl(eng, il, il + 1, T, pos0, false, true, false, true);
}

void q4h_m4_hybrid_pack_cur(q4h_engine_t *eng, int t_off, int T_blk, int ane_stride, void *ane_cur_fp16) {
    if (!eng || !ane_cur_fp16 || T_blk <= 0) return;
    const float *src = (const float *)eng->buf_cur_f32.contents + (size_t)t_off * Q4_D;
    __fp16 *dst = (__fp16 *)ane_cur_fp16;
    const int pad_end = (T_blk < 6 && ane_stride >= 6) ? 6 : T_blk;
    if (T_blk <= 8) {
        for (int d = 0; d < Q4_D; d++) {
            __fp16 *dr = dst + (size_t)d * ane_stride;
            for (int t = 0; t < T_blk; t++) dr[t] = (__fp16)src[(size_t)t * Q4_D + d];
            for (int t = T_blk; t < pad_end; t++) dr[t] = (__fp16)0.0f;
        }
    } else {
        // Cache-blocked 4x4 NEON transpose f32[T_blk, 2048] -> f16[2048, ane_stride] (zero L1 thrash, ~8x faster!)
        dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t w) {
            const int d0 = (int)(w * (Q4_D / 4));
            const int d1 = d0 + (Q4_D / 4);
            for (int t = 0; t < T_blk; t += 4) {
                const int nt = std::min(4, T_blk - t);
                if (nt == 4) {
                    const float *s0 = src + (size_t)(t + 0) * Q4_D + d0;
                    const float *s1 = src + (size_t)(t + 1) * Q4_D + d0;
                    const float *s2 = src + (size_t)(t + 2) * Q4_D + d0;
                    const float *s3 = src + (size_t)(t + 3) * Q4_D + d0;
                    for (int d = d0; d < d1; d += 4, s0 += 4, s1 += 4, s2 += 4, s3 += 4) {
                        #if defined(__aarch64__)
                        float16x4_t r0 = vcvt_f16_f32(vld1q_f32(s0));
                        float16x4_t r1 = vcvt_f16_f32(vld1q_f32(s1));
                        float16x4_t r2 = vcvt_f16_f32(vld1q_f32(s2));
                        float16x4_t r3 = vcvt_f16_f32(vld1q_f32(s3));
                        float16x4_t t0 = vtrn1_f16(r0, r1);
                        float16x4_t t1 = vtrn2_f16(r0, r1);
                        float16x4_t t2 = vtrn1_f16(r2, r3);
                        float16x4_t t3 = vtrn2_f16(r2, r3);
                        uint32x2_t c0 = vtrn1_u32(vreinterpret_u32_f16(t0), vreinterpret_u32_f16(t2));
                        uint32x2_t c1 = vtrn1_u32(vreinterpret_u32_f16(t1), vreinterpret_u32_f16(t3));
                        uint32x2_t c2 = vtrn2_u32(vreinterpret_u32_f16(t0), vreinterpret_u32_f16(t2));
                        uint32x2_t c3 = vtrn2_u32(vreinterpret_u32_f16(t1), vreinterpret_u32_f16(t3));
                        vst1_f16(dst + (size_t)(d + 0) * ane_stride + t, vreinterpret_f16_u32(c0));
                        vst1_f16(dst + (size_t)(d + 1) * ane_stride + t, vreinterpret_f16_u32(c1));
                        vst1_f16(dst + (size_t)(d + 2) * ane_stride + t, vreinterpret_f16_u32(c2));
                        vst1_f16(dst + (size_t)(d + 3) * ane_stride + t, vreinterpret_f16_u32(c3));
                        #else
                        for (int dd = 0; dd < 4; dd++) {
                            dst[(size_t)(d + dd) * ane_stride + t + 0] = (__fp16)s0[dd];
                            dst[(size_t)(d + dd) * ane_stride + t + 1] = (__fp16)s1[dd];
                            dst[(size_t)(d + dd) * ane_stride + t + 2] = (__fp16)s2[dd];
                            dst[(size_t)(d + dd) * ane_stride + t + 3] = (__fp16)s3[dd];
                        }
                        #endif
                    }
                } else {
                    for (int tt = 0; tt < nt; tt++) {
                        const float *sr = src + (size_t)(t + tt) * Q4_D;
                        for (int d = d0; d < d1; d++) {
                            dst[(size_t)d * ane_stride + t + tt] = (__fp16)sr[d];
                        }
                    }
                }
            }
        });
    }
}

void q4h_m4_hybrid_unpack_out(q4h_engine_t *eng, int t_off, int T_blk, int ane_stride, const void *ane_out_fp16) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !ane_out_fp16 || T_blk <= 0) return;
    const __fp16 *src = (const __fp16 *)ane_out_fp16;
    float *dst = (float *)s->buf_attn_out.contents + (size_t)t_off * Q4_D;
    if (T_blk <= 8) {
        for (int d = 0; d < Q4_D; d++) {
            const __fp16 *sr = src + (size_t)d * ane_stride;
            for (int t = 0; t < T_blk; t++) dst[(size_t)t * Q4_D + d] = (float)sr[t];
        }
    } else {
        // Cache-blocked 4x4 NEON transpose f16[2048, ane_stride] -> f32[T_blk, 2048] (contiguous float4 stores!)
        dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t w) {
            const int d0 = (int)(w * (Q4_D / 4));
            const int d1 = d0 + (Q4_D / 4);
            for (int t = 0; t < T_blk; t += 4) {
                const int nt = std::min(4, T_blk - t);
                if (nt == 4) {
                    float *o0 = dst + (size_t)(t + 0) * Q4_D + d0;
                    float *o1 = dst + (size_t)(t + 1) * Q4_D + d0;
                    float *o2 = dst + (size_t)(t + 2) * Q4_D + d0;
                    float *o3 = dst + (size_t)(t + 3) * Q4_D + d0;
                    for (int d = d0; d < d1; d += 4, o0 += 4, o1 += 4, o2 += 4, o3 += 4) {
                        #if defined(__aarch64__)
                        float16x4_t r0 = vld1_f16(src + (size_t)(d + 0) * ane_stride + t);
                        float16x4_t r1 = vld1_f16(src + (size_t)(d + 1) * ane_stride + t);
                        float16x4_t r2 = vld1_f16(src + (size_t)(d + 2) * ane_stride + t);
                        float16x4_t r3 = vld1_f16(src + (size_t)(d + 3) * ane_stride + t);
                        float16x4_t t0 = vtrn1_f16(r0, r1);
                        float16x4_t t1 = vtrn2_f16(r0, r1);
                        float16x4_t t2 = vtrn1_f16(r2, r3);
                        float16x4_t t3 = vtrn2_f16(r2, r3);
                        uint32x2_t c0 = vtrn1_u32(vreinterpret_u32_f16(t0), vreinterpret_u32_f16(t2));
                        uint32x2_t c1 = vtrn1_u32(vreinterpret_u32_f16(t1), vreinterpret_u32_f16(t3));
                        uint32x2_t c2 = vtrn2_u32(vreinterpret_u32_f16(t0), vreinterpret_u32_f16(t2));
                        uint32x2_t c3 = vtrn2_u32(vreinterpret_u32_f16(t1), vreinterpret_u32_f16(t3));
                        vst1q_f32(o0, vcvt_f32_f16(vreinterpret_f16_u32(c0)));
                        vst1q_f32(o1, vcvt_f32_f16(vreinterpret_f16_u32(c1)));
                        vst1q_f32(o2, vcvt_f32_f16(vreinterpret_f16_u32(c2)));
                        vst1q_f32(o3, vcvt_f32_f16(vreinterpret_f16_u32(c3)));
                        #else
                        for (int dd = 0; dd < 4; dd++) {
                            o0[dd] = (float)src[(size_t)(d + dd) * ane_stride + t + 0];
                            o1[dd] = (float)src[(size_t)(d + dd) * ane_stride + t + 1];
                            o2[dd] = (float)src[(size_t)(d + dd) * ane_stride + t + 2];
                            o3[dd] = (float)src[(size_t)(d + dd) * ane_stride + t + 3];
                        }
                        #endif
                    }
                } else {
                    for (int tt = 0; tt < nt; tt++) {
                        float *dr = dst + (size_t)(t + tt) * Q4_D;
                        for (int d = d0; d < d1; d++) {
                            dr[d] = (float)src[(size_t)d * ane_stride + t + tt];
                        }
                    }
                }
            }
        });
    }
}

void q4h_m4_hybrid_ane_pre(
        q4h_engine_t *eng, int il, int T, bool save_gdn_rb,
        int ane_cur_stride, void *ane_cur_fp16) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    if (eng->verify_timing.active) eng->verify_timing.layer = il;
    s->cur_save_gdn_rb = save_gdn_rb;
    s->verify_nax_rows = il == 0 && save_gdn_rb && T > 8 && T <= M4_MAX_VERIFY_T &&
                         s->ane_layer_mask == 1 ? T : 0;
    if (T <= 6 && ane_cur_fp16 && ane_cur_stride > 0) {
        s->t6_ane_cur_ptr = ane_cur_fp16;
        s->t6_ane_cur_stride = ane_cur_stride;
    }
    bool gpu_packed = false;
    if (s->fused_next_ane_il == il && s->pending_moe_cb) {
        if (T > 8 || s->fused_next_ane_ev == 0) {
            [s->pending_moe_cb waitUntilCompleted];
        } else {
            q4h_wait_committed_fast(eng, s->pending_moe_cb, s->fused_next_ane_ev);
        }
        gpu_packed = (s->fused_next_ane_packed && ane_cur_fp16 == s->t6_ane_cur_ptr);
        s->fused_next_ane_il = -1;
        s->fused_next_ane_ev = 0;
        s->fused_next_ane_packed = false;
        m4_collect_pending_gpu_times(s);
    } else {
        if (il >= 1) m4_wait_pending_ane_shexp(s);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            const bool use_blas = il == 0 && T <= M4_MAX_VERIFY_T && !s->ple_value_f32.empty();
            m4_encode_layer_prefix(eng, s, enc, il, T, save_gdn_rb, use_blas);
            if (T <= 6 && ane_cur_fp16 && ane_cur_stride > 0 && s->pso_f32_to_ane_f16) {
                uint32_t blen = (uint32_t)T;
                uint32_t bstr = (uint32_t)ane_cur_stride;
                uint32_t pad  = (blen < 6u && bstr >= 6u) ? 6u : blen;
                size_t dst_bytes = (size_t)Q4_D * (size_t)bstr * sizeof(uint16_t);
                id<MTLBuffer> dst_buf = get_cached_ane_buf(eng, ane_cur_fp16, dst_bytes);
                if (dst_buf) {
                    [enc setComputePipelineState:s->pso_f32_to_ane_f16];
                    [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:0];
                    [enc setBuffer:dst_buf          offset:0 atIndex:1];
                    [enc setBytes:&blen length:4 atIndex:2];
                    [enc setBytes:&pad  length:4 atIndex:3];
                    [enc setBytes:&bstr length:4 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(Q4_D, pad, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    gpu_packed = true;
                }
            }
            [enc endEncoding];
            q4h_commit_and_wait_fast(eng, cb, (T > M4_MAX_VERIFY_T) ? -2 : -1);
            if (cb.GPUEndTime > cb.GPUStartTime) {
                s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[6] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            m4_collect_pending_gpu_times(s);
        }
    }
    if (!gpu_packed && ane_cur_fp16 && ane_cur_stride > 0) {
        q4h_m4_hybrid_pack_cur(eng, 0, T, ane_cur_stride, ane_cur_fp16);
    }
}

void q4h_m4_hybrid_ane_post(
        q4h_engine_t *eng, int il, int T,
        int ane_out_stride, const void *ane_out_fp16,
        bool use_seq_pf, bool seed_slru_from_pf) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    if (il == 0) m4_join_ple(s);
    id<MTLBuffer> ane_out_buf = nil;
    if (ane_out_fp16 && ane_out_stride > 0 && s->pso_comb_single_ane_f16) {
        size_t src_bytes = (size_t)Q4_D * (size_t)ane_out_stride * sizeof(uint16_t);
        ane_out_buf = get_cached_ane_buf(eng, ane_out_fp16, src_bytes);
    }
    if (!ane_out_buf && ane_out_fp16 && ane_out_stride > 0) {
        q4h_m4_hybrid_unpack_out(eng, 0, T, ane_out_stride, ane_out_fp16);
    }
    @autoreleasepool {
        uint32_t uT = (uint32_t)T;
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (ane_out_buf) {
            uint32_t bstr = (uint32_t)ane_out_stride;
            [enc setComputePipelineState:s->pso_comb_single_ane_f16];
            [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
            [enc setBuffer:ane_out_buf     offset:0 atIndex:1];
            [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
            [enc setBytes:&uT   length:4 atIndex:3];
            [enc setBytes:&bstr length:4 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:s->pso_comb_single];
            [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
            [enc setBuffer:s->buf_attn_out  offset:0 atIndex:1];
            [enc setBuffer:eng->buf_inject  offset:0 atIndex:2];
            [enc setBytes:&uT length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        if (!use_seq_pf) m4_encode_next_route(eng, s, enc, il, T);
        m4_encode_hc_mix(eng, s, enc, il, true, T);
        m4_encode_router(eng, enc, il, T);
        m4_encode_pack_shexp_ane(eng, s, enc, T);

        [enc endEncoding];
        q4h_commit_and_wait_fast(eng, cb);
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[7] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        m4_run_ffn_shexp_and_moe_async(eng, s, il, T, use_seq_pf, seed_slru_from_pf);
    }
}

// N-Tile Within-Layer + Cross-Layer Wavefront ANE || GPU MoE || Early NVMe Prefetch for Single-Pass Prefill:
//   - early_pf=true: starts m4_pf_start(il+1, (il+1)&1) on tile 0 right after m4_pf_wait(il),
//     hiding il+1's ~80 ms NVMe read behind ALL tiles 0..n_tiles-1 of layer il!
//   - fuse_next_per_tile=true (when il+1 >= 2 is ALSO an ANE GDN layer running the same tile layout):
//     fuses comb_moe_sh(tile k) + hc_mix(il+1, tile k) into moe_cb(tile k) and stores moe_cb in
//     ios_next_tile_cb[(il+1)&1][tile_idx], letting ANE start layer il+1 tile 0 IMMEDIATELY while GPU
//     finishes layer il's last tile (0 ms cross-layer bubble, 0 MB extra RAM)!
void q4h_m4_hybrid_ane_post_tile(
        q4h_engine_t *eng, int il, int tile_idx, int n_tiles,
        int t_off, int T_tile, int T_full,
        bool early_pf, bool fuse_next_per_tile) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || T_tile <= 0) return;
    if (il == 0) m4_join_ple(s);
    const bool is_first = (tile_idx == 0);
    const bool is_last  = (tile_idx == n_tiles - 1);
    @autoreleasepool {
        const auto &L = eng->layers[il];
        uint32_t uTh = (uint32_t)T_tile;
        size_t res_off = (size_t)t_off * Q4_HC_DIM * sizeof(float);
        size_t d_off   = (size_t)t_off * Q4_D      * sizeof(float);
        size_t inj_off = (size_t)t_off * Q4_HC     * sizeof(float);

        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:s->pso_comb_single];
        [enc setBuffer:eng->buf_res_hc offset:res_off atIndex:0];
        [enc setBuffer:s->buf_attn_out offset:d_off   atIndex:1];
        [enc setBuffer:eng->buf_inject offset:inj_off atIndex:2];
        [enc setBytes:&uTh length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uTh, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        m4_encode_hc_mix(eng, s, enc, il, true, T_tile, t_off);
        m4_encode_router(eng, enc, il, T_tile, t_off);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[8] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        m4_collect_pending_gpu_times(s);

        const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents + (size_t)t_off * Q4_TOP_K;
        const auto [ng, packed] = m4_group_prefill_routes(eng, s, il, r_ids, T_tile, t_off);

        id<MTLBuffer> slab_buf = nil;
        MoeMmArgsHost mm_args = {};
        if (eng->all_experts_resident) {
            if (eng->mmap_direct_experts && s->mmap_experts[il].buf != nil) {
                const auto &me = s->mmap_experts[il];
                slab_buf = me.buf;
                mm_args = {
                    me.off_gate, me.off_up, me.off_down,
                    me.stride_gu, me.stride_gu, me.stride_down,
                    (uint32_t)T_tile, ng
                };
            } else {
                slab_buf = eng->buf_slru;
                mm_args = {
                    (uint64_t)L.slab_byte_off + L.slot_off_gate,
                    (uint64_t)L.slab_byte_off + L.slot_off_up,
                    (uint64_t)L.slab_byte_off + L.slot_off_down,
                    (uint64_t)L.slot_bytes, (uint64_t)L.slot_bytes, (uint64_t)L.slot_bytes,
                    (uint32_t)T_tile, ng
                };
            }
        } else {
            const int slot_idx = (s->pf_n_bufs >= 2) ? (il & 1) : 0;
            if (is_first) {
                double wait_ms = 0.0;
                m4_pf_wait(s, il, slot_idx, wait_ms);
                eng->stats.ssd_bytes_read += s->pf_slots[slot_idx].bytes;
                eng->stats.ms_ssd_io += wait_ms;
                s->stats.ms_moe_io   += wait_ms;
                // [cb waitUntilCompleted] above guarantees layer il-1's MoE (slot (il+1)&1) has 100% finished,
                // and m4_pf_wait(il) guarantees NVMe is idle -> start prefetching il+1 RIGHT NOW!
                if (early_pf && s->pf_n_bufs >= 2 && il + 1 < 40) {
                    m4_pf_start(eng, s, il + 1, (il + 1) & 1);
                }
            }
            M4PrefetchSlot *ps = &s->pf_slots[slot_idx];
            slab_buf = ps->buf;
            mm_args = {
                ps->off_gate, ps->off_up, ps->off_down,
                (uint64_t)L.gate_exp_bytes, (uint64_t)L.up_exp_bytes, (uint64_t)L.down_exp_bytes,
                (uint32_t)T_tile, ng
            };
            if (!early_pf && is_last && s->pf_n_bufs >= 2 && il + 1 < 40) {
                m4_pf_start(eng, s, il + 1, (il + 1) & 1);
            }
        }

        const bool can_next_ane = ((il + 1) >= 2 && (il + 1) < 40 &&
                                   ((s->ane_layer_mask & (1ULL << (il + 1))) != 0));
        const bool do_per_tile  = (fuse_next_per_tile && can_next_ane &&
                                   tile_idx >= 0 && tile_idx < q4_m4_state::M4_IOS_MAX_TILES);
        const bool fuse_pf_ane  = (!do_per_tile && is_last && can_next_ane);
        s->fused_next_ane_il = -1;
        s->fused_next_ane_ev = 0;

        id<MTLCommandBuffer> moe_cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> menc = [moe_cb computeCommandEncoder];
        m4_encode_shexp(eng, s, menc, il, T_tile, t_off);
        m4_encode_moe_mm_slice(eng, s, menc, il, T_tile, slab_buf, mm_args, 0, ng, true, t_off, packed);
        if (do_per_tile) {
            m4_encode_hc_mix(eng, s, menc, il + 1, false, T_tile, t_off, /*combine_moe=*/true);
        } else if (fuse_pf_ane) {
            m4_encode_hc_mix(eng, s, menc, il + 1, false, T_full, 0, /*combine_moe=*/true);
            s->fused_next_ane_il = il + 1;
            s->fused_next_ane_ev = 0;
        }
        [menc endEncoding];
        if (!eng->all_experts_resident && is_last && s->pf_n_bufs == 1 && il + 1 < 40) {
            m4_pf_prepare_and_dispatch(eng, s, il + 1, 0, moe_cb);
        }
        [moe_cb commit];
        if (is_last) m4_seed_decode_cache(eng, s, il, r_ids, T_tile);
        if (do_per_tile) {
            s->ios_next_tile_cb[(il + 1) & 1][tile_idx] = moe_cb;
        }
        s->pending_shexp_cb = nil;
        s->pending_moe_cb   = moe_cb;
    }
}

static inline void m4_encode_pack_p64_uniform(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int n_p64, int p64_stride, int block_t, void *const *p64_cur_ptrs, int base_t_off);

void q4h_m4_hybrid_wait_next_tile(q4h_engine_t *eng, int il, int tile_idx) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || tile_idx < 0 || tile_idx >= q4_m4_state::M4_IOS_MAX_TILES) return;
    id<MTLCommandBuffer> cb = s->ios_next_tile_cb[il & 1][tile_idx];
    if (cb) {
        [cb waitUntilCompleted];
        s->ios_next_tile_cb[il & 1][tile_idx] = nil;
    }
}

void q4h_m4_hybrid_set_active_ane_mask(q4h_engine_t *eng, uint64_t active_mask) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    s->ane_layer_mask = active_mask;
}

bool q4h_m4_hybrid_set_pf_sh(
        q4h_engine_t *eng, void *ctx, q4h_ane_shexp_launch_fn launch_fn,
        q4h_ane_pf_sh_wait_fn wait_fn, int block, int count, void *const *inputs,
        void *const *outputs, int input_stride, int output_stride, bool include_qsa) {
    auto *s = eng ? (q4_m4_state *)eng->m4_state : nullptr;
    if (!s) return false;
    s->pf_sh_count = 0;
    if (!ctx || !launch_fn || !wait_fn || !inputs || !outputs ||
        count < 1 || count > s->PF_SH_COUNT ||
        (block != 512 && block != 3072) || (block == 3072 && count != 1) ||
        input_stride < block || output_stride < block ||
        !s->pso_f32_to_ane_f16 || !s->pso_fp16_to_f32) return false;
    for (int i = 0; i < count; ++i) {
        if (!inputs[i] || !outputs[i]) return false;
        s->pf_sh_in[i] = get_cached_ane_buf(eng, inputs[i], size_t(Q4_D) * input_stride * 2);
        s->pf_sh_out[i] = get_cached_ane_buf(eng, outputs[i], size_t(Q4_D) * output_stride * 2);
        if (s->pf_sh_in[i].length < size_t(Q4_D) * input_stride * 2 ||
            s->pf_sh_out[i].length < size_t(Q4_D) * output_stride * 2) return false;
    }
    s->pf_sh_ctx = ctx;
    s->pf_sh_launch = launch_fn;
    s->pf_sh_wait = wait_fn;
    s->pf_sh_in_stride = input_stride;
    s->pf_sh_out_stride = output_stride;
    s->pf_sh_block = block;
    s->pf_sh_qsa = include_qsa;
    s->pf_sh_count = count;
    return true;
}

static bool m4_can_pack_pf_sh(const q4_m4_state *s, int rows) {
    // A large surface replaces six p512 calls for a full tile. Avoid
    // spending a 3072-row evaluation on a mostly empty final block.
    const int min_rows = s->pf_sh_block == 3072 ? 2048 : 512;
    return s->pf_sh_count > 0 && rows >= min_rows && rows <= s->pf_sh_count * s->pf_sh_block;
}

static int m4_pack_pf_sh(q4h_engine_t *eng, q4_m4_state *s,
                         id<MTLComputeCommandEncoder> enc, int off, int T) {
    const uint32_t block = s->pf_sh_block;
    if (!m4_can_pack_pf_sh(s, T)) return 0;
    int count = (T + block - 1) / block;
    uint32_t stride = s->pf_sh_in_stride;
    [enc setComputePipelineState:s->pso_f32_to_ane_f16];
    for (int i = 0; i < count; ++i) {
        uint32_t rows = std::min(block, T - i * block);
        size_t offset = size_t(off + i * block) * Q4_D * sizeof(float);
        [enc setBuffer:eng->buf_cur_f32 offset:offset atIndex:0];
        [enc setBuffer:s->pf_sh_in[i] offset:0 atIndex:1];
        [enc setBytes:&rows length:4 atIndex:2];
        [enc setBytes:&block length:4 atIndex:3];
        [enc setBytes:&stride length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, block, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
    return count;
}

static void m4_unpack_pf_sh(q4_m4_state *s, id<MTLComputeCommandEncoder> enc,
                            int count, int off, int T) {
    const uint32_t block = s->pf_sh_block;
    uint32_t stride = s->pf_sh_out_stride;
    [enc setComputePipelineState:s->pso_fp16_to_f32];
    for (int i = 0; i < count; ++i) {
        uint32_t rows = std::min(block, T - i * block);
        size_t offset = size_t(off + i * block) * Q4_D * sizeof(float);
        [enc setBuffer:s->pf_sh_out[i] offset:0 atIndex:0];
        [enc setBuffer:s->buf_sh_out offset:offset atIndex:1];
        [enc setBytes:&rows length:4 atIndex:2];
        [enc setBytes:&stride length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(Q4_D, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
}

void q4h_m4_hybrid_set_ane_shexp(
        q4h_engine_t *eng, void *ctx,
        q4h_ane_shexp_launch_fn launch_fn,
        q4h_ane_shexp_wait_fn wait_fn,
        void *sh_in_fp16, int sh_in_stride,
        const void *sh_out_fp16, int sh_out_stride) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    s->ane_shexp_ctx     = ctx;
    s->ane_shexp_launch  = launch_fn;
    s->ane_shexp_wait    = wait_fn;
    s->ane_sh_in_ptr     = sh_in_fp16;
    s->ane_sh_in_stride  = sh_in_stride;
    s->ane_sh_out_ptr    = sh_out_fp16;
    s->ane_sh_out_stride = sh_out_stride;
    s->ane_shexp_pending = false;
}

void q4h_m4_hybrid_sync_gdn_state(
        q4h_engine_t *eng, int il, bool ane_to_gpu, bool to_rd_ping,
        void *ane_conv_fp16, int conv_s1,
        void *ane_rec_fp16, int rec_s0, int rec_s1) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || il < 0 || il >= 40) return;
    const auto &L = s->layers[il];
    if (L.is_qsa || L.gdn_idx < 0 || L.gdn_idx >= M4_N_GDN) return;
    const int g = L.gdn_idx;
    if (!s->gdn_conv_state[g] || !s->gdn_rec_state[0][g] || !s->gdn_rec_state[1][g]) return;

    // If GPU will subsequently run a GDN tail on this layer, write ANE's mid-layer state to rd_ping
    // so GPU GDN reads rd_ping and writes the final post-T state to wr_ping (1 - s->gdn_ping).
    const int gpu_slot = (ane_to_gpu && !to_rd_ping) ? (1 - s->gdn_ping) : s->gdn_ping;
    float  *gpu_conv = (float  *)s->gdn_conv_state[g].contents;
    __fp16 *gpu_rec  = (__fp16 *)s->gdn_rec_state[gpu_slot][g].contents;
    __fp16 *ane_conv = (__fp16 *)ane_conv_fp16;
    __fp16 *ane_rec  = (__fp16 *)ane_rec_fp16;

    if (ane_conv && conv_s1 >= 3) {
        if (ane_to_gpu) {
            for (int c = 0; c < Q4_HC_DIM; c++) {
                const __fp16 *sr = ane_conv + (size_t)c * conv_s1;
                float *dr = gpu_conv + (size_t)c * 3;
                dr[0] = (float)sr[0];
                dr[1] = (float)sr[1];
                dr[2] = (float)sr[2];
            }
        } else {
            for (int c = 0; c < Q4_HC_DIM; c++) {
                const float *sr = gpu_conv + (size_t)c * 3;
                __fp16 *dr = ane_conv + (size_t)c * conv_s1;
                dr[0] = (__fp16)sr[0];
                dr[1] = (__fp16)sr[1];
                dr[2] = (__fp16)sr[2];
            }
        }
    }
    if (ane_rec && rec_s1 >= 128 && rec_s0 >= 128 * rec_s1) {
        // ANE GDN bundles scale V and rec_state by GDN_SV = 64.0 to lift states out of FP16 subnormals!
        constexpr float kAneToGpuScale = 1.0f / 64.0f;
        constexpr float kGpuToAneScale = 64.0f;
        if (ane_to_gpu) {
            for (int h = 0; h < 32; h++) {
                const __fp16 *sh = ane_rec + (size_t)h * rec_s0;
                __fp16 *dh = gpu_rec + (size_t)h * 16384;
                for (int dk = 0; dk < 128; dk++) {
                    const __fp16 *sr = sh + (size_t)dk * rec_s1;
                    __fp16 *dr = dh + (size_t)dk * 128;
                    for (int dv = 0; dv < 128; dv++) {
                        dr[dv] = (__fp16)((float)sr[dv] * kAneToGpuScale);
                    }
                }
            }
        } else {
            for (int h = 0; h < 32; h++) {
                const __fp16 *sh = gpu_rec + (size_t)h * 16384;
                __fp16 *dh = ane_rec + (size_t)h * rec_s0;
                for (int dk = 0; dk < 128; dk++) {
                    const __fp16 *sr = sh + (size_t)dk * 128;
                    __fp16 *dr = dh + (size_t)dk * rec_s1;
                    for (int dv = 0; dv < 128; dv++) {
                        dr[dv] = (__fp16)((float)sr[dv] * kGpuToAneScale);
                    }
                }
            }
        }
    }
}

void q4h_m4_hybrid_ane_post_half(
        q4h_engine_t *eng, int il, int t_off, int T_half, int T_full,
        bool is_first_half, bool is_last_half) {
    int tile_idx = is_first_half ? 0 : (is_last_half ? 1 : 0);
    int n_tiles  = (is_first_half && is_last_half) ? 1 : 2;
    q4h_m4_hybrid_ane_post_tile(eng, il, tile_idx, n_tiles, t_off, T_half, T_full, true, false);
}

// Research only (Q4H_PF_EVAL=file, once per process): after a prefill, run the full output head at 192 positions of the prompt and
// write each position (int32) and its FP16 logits. Compared offline by m6_opt/pf_eval.py.
static void m4_prefill_eval(q4h_engine_t *eng, q4_m4_state *s, int T) {
    static const char *path = getenv("Q4H_PF_EVAL");
    if (!path || T < 512) return;
    FILE *f = fopen(path, "wb"); path = nullptr; if (!f) return;
    std::vector<uint16_t> h(M4_FULL_VOCAB);
    for (int i = 0; i < 192; ++i) @autoreleasepool {
        const int32_t p = 64 + (int32_t)((int64_t)i * (T - 66) / 191);
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue); id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_encode_head_and_argmax(eng, s, enc, p + 1, true, false, M4_FULL_VOCAB); [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        m4_dump_head_input(s, 1, "eval");   // with Q4H_DUMP_HEAD: the row behind these logits
        m4_full_logits(eng, s); const float *l = (const float *)s->buf_logits.contents;
        for (int v = 0; v < M4_FULL_VOCAB; ++v) { __fp16 x = l[v]; memcpy(&h[v], &x, 2); }
        fwrite(&p, 4, 1, f); fwrite(h.data(), 2, h.size(), f);
    }
    fclose(f); printf("[q4h_m4] prefill eval: 192 positions written\n");
}

bool q4h_m4_set_sampling(q4h_engine_t *eng, float temperature, float top_p, int top_k, uint64_t seed) {
    auto *s = eng ? (q4_m4_state *)eng->m4_state : nullptr;
    if (!s) return false;
    s->smp_on = false;
    if (!(temperature > 0.0f)) return true;
    if (!s->pso_smp || !s->pso_smp_cands || !s->pso_h1_exact_all) return false;
    if (!s->buf_smp) s->buf_smp = [eng->dev newBufferWithLength:(size_t)M4_MAX_VERIFY_T * 4096 * 8 options:MTLResourceStorageModeShared];
    if (!s->buf_smp) return false;
    s->smp = {1.0f / std::max(temperature, 1e-4f), std::clamp(top_p, 0.0f, 1.0f),   // top_p 0 keeps the top token only
              top_k > 0 ? (uint32_t)top_k : 0u, (uint32_t)seed, (uint32_t)(seed >> 32), 0u, 0u};
    s->smp_on = true;
    return true;
}

void q4h_m4_sampling_position(q4h_engine_t *eng, int end_pos) {
    if (auto *s = eng ? (q4_m4_state *)eng->m4_state : nullptr) s->smp_end = (uint32_t)end_pos;
}

void q4h_m4_hybrid_trunk_finish(
        q4h_engine_t *eng, int T,
        bool need_logits, bool last_only, bool save_trunk_h,
        int32_t *out_toks,
        int32_t *out_top5_ids, float *out_top5_vals) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    const bool trimmed = s->trim39.keep >= 0 && s->trim39.rows == T;
    if (trimmed && s->trim39.keep == 0) {   // not the last chunk: nothing for the head to do
        if (save_trunk_h) m4_trim39_save_h(eng, s, T);
        s->verify_nax_rows = 0;
        return;
    }
    const int T_head = trimmed ? s->trim39.keep : T;
    auto &trace = eng->verify_timing;
    if (trace.active) trace.layer = 40;
    const bool profile_head = trace.active && s->profile_vm && need_logits && save_trunk_h && !out_top5_ids;
    if (profile_head && s->first_head_probe) {
        m4_profile_head_pages(s, "first_head");
        s->first_head_probe = false;
    }
    if (profile_head) m4_log_mem("head_begin");
    const double prior_wait = trace.wait;
    m4_wait_pending_ane_shexp(s);
    @autoreleasepool {
        const bool from_resident_graph = (s->resident_graph_cb != nil && s->resident_graph_enc != nil && s->resident_graph_T == T);
        const bool from_res_moe8 = from_resident_graph && s->resident_graph_moe8;
        id<MTLCommandBuffer> cb = from_resident_graph ? s->resident_graph_cb : q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = from_resident_graph ? s->resident_graph_enc : [cb computeCommandEncoder];
        if (from_resident_graph) {
            s->resident_graph_cb   = nil;
            s->resident_graph_enc  = nil;
            s->resident_graph_T    = 0;
            s->resident_graph_moe8 = false;
            m4_conc_barrier(enc);
        }
        if (need_logits && from_resident_graph && !last_only && (from_res_moe8 ? (s->pso_comb_moe8_norm4 != nil) : (s->pso_comb_moe_norm4 != nil))) {
            m4_encode_head_and_argmax(eng, s, enc, T, last_only, false, M4_FULL_VOCAB,
                                      /*fuse_comb_moe=*/!from_res_moe8, /*fuse_comb_moe8=*/from_res_moe8);
        } else {
            if (from_res_moe8) {
                uint32_t uT_r = (uint32_t)T;
                [enc setComputePipelineState:eng->pso_moe_reduce8];
                [enc setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                [enc setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
                [enc setBytes:&uT_r length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                m4_conc_barrier(enc);
            }
            if (trimmed) s->trim39.kernel_rows = T;
            m4_encode_comb_moe_sh_auto(eng, s, enc, T_head);
            s->trim39.kernel_rows = 0;
            m4_conc_barrier(enc);

            if (need_logits) {
                m4_encode_head_and_argmax(eng, s, enc, T_head, last_only, false, M4_FULL_VOCAB);
            }
        }
        [enc endEncoding];
        q4h_commit_and_wait_fast(eng, cb, (T > M4_MAX_VERIFY_T) ? -2 : (need_logits ? 4500 : -1));
        for (auto &part : s->split_cbs) if (part.error) fprintf(stderr, "[q4h_m4] verify command buffer failed: %s\n", part.error.localizedDescription.UTF8String);
        s->split_cbs.clear(); m4_profile_verify_done(T);
        m4_collect_pending_gpu_times(s);
        if (profile_head) {
            m4_log_mem("head_end");
            printf("[q4h_m4] head wait_ms=%.3f\n", trace.wait - prior_wait);
        }
        if (need_logits) {
            if (cb.GPUEndTime > cb.GPUStartTime) {
                if (from_resident_graph) s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                else s->stats.ms_head += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            int T_out = last_only ? 1 : T;
            const int32_t *am = (const int32_t *)s->buf_am_out.contents;
            m4_dump_head_input(s, T_out, "verify");
            if (out_toks) {
                for (int i = 0; i < T_out; i++) out_toks[i] = am[i];
            }
            if (out_top5_ids && out_top5_vals && T_out == 1) {
                m4_full_logits(eng, s);
                const float *lg = (const float *)s->buf_logits.contents;
                int32_t t5i[5] = {0, 0, 0, 0, 0};
                float   t5v[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                for (int v = 0; v < M4_FULL_VOCAB; v++) {
                    float val = lg[v];
                    if (val > t5v[4]) {
                        int k = 4;
                        while (k > 0 && val > t5v[k - 1]) {
                            t5v[k] = t5v[k - 1]; t5i[k] = t5i[k - 1]; k--;
                        }
                        t5v[k] = val; t5i[k] = v;
                    }
                }
                for (int k = 0; k < 5; k++) { out_top5_ids[k] = t5i[k]; out_top5_vals[k] = t5v[k]; }
            }
        }
    }
    if (need_logits && last_only && T >= 512) m4_prefill_eval(eng, s, T);   // before the hidden states are handed to the drafter
    if (save_trunk_h) {
        if (trimmed) {
            m4_trim39_save_h(eng, s, T);
        } else if (T > M4_MAX_T) {
            m4_save_prefill_h(eng, s, T);
        } else {
            q4h_save_trunk_h(eng, T);
        }
    }
    s->verify_nax_rows = 0;
    if (trace.active) {
        trace.active = false;
        m4_log_mem("verify_end");
        if (need_logits && save_trunk_h && !out_top5_ids) {
            if (trace.chained_experts)
                printf("[q4h_m4] verify chain folded=%d split=%d\n", trace.chained_experts, trace.split_experts);
            printf("[q4h_m4] verify host rows=%d submit=%d/%.3f wait=%d/%.3f fallback=%d/%.3f "
                   "max_submit=L%d/%.3f max_wait=L%d/%.3f ms\n",
                   T, trace.submissions, trace.submit, trace.waits, trace.wait,
                   trace.fallbacks, trace.fallback, trace.max_submit_layer, trace.max_submit,
                   trace.max_wait_layer, trace.max_wait);
            printf("[q4h_m4] timeout gpu samples=%d/%d sum=%.3f max=L%d/%.3f ms\n",
                   trace.gpu_samples, trace.fallbacks, trace.gpu_ms, trace.max_gpu_layer, trace.max_gpu);
            printf("[q4h_m4] timeout wait samples=%d before=%.3f inside=%.3f after=%.3f ms\n",
                   trace.timed_waits, trace.before_gpu, trace.inside_gpu, trace.after_gpu);
            const double other = trace.before_gpu - trace.prior_gpu_ms - trace.kernel_ms + trace.overlap_ms;
            printf("[q4h_m4] wait prefix prior=%d/%d kernel=%d prior_ms=%.3f kernel_ms=%.3f both_ms=%.3f other_ms=%.3f\n",
                   trace.prior_valid, trace.prior_total, trace.kernel_valid, trace.prior_gpu_ms, trace.kernel_ms,
                   trace.overlap_ms, std::max(0.0, other));
            if (s->next_reads && s->next_reads->demand_group && trace.chained_experts)
                printf("[q4h_m4] wait gaps before_prior_ms=%.3f between_ms=%.3f remaining_ms=%.3f peak=L%d/%.3f\n",
                       trace.before_first_ms, trace.between_ms,
                       std::max(0., other - trace.before_first_ms - trace.between_ms),
                       trace.max_gap_layer, trace.max_gap_ms);
            if (s->next_reads && s->next_reads->hit_pages) s->next_reads->hit_pages->report();
        }
    }
}

void q4h_m4_hybrid_commit_gpu_gdn(q4h_engine_t *eng, int n_keep, bool full_accept) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    if (s->draft_vocab.weights) s->draft_vocab.commit(n_keep);
    if (full_accept) {
        s->gdn_ping = 1 - s->gdn_ping;
    } else {
        m4_rollback_gdn_gpu(eng, s, n_keep);
    }
}

int32_t q4h_m4_hybrid_mtp_draft_t1(
        q4h_engine_t *eng, int32_t tok, int pos,
        int h_src, int trunk_idx, float *out_margin) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return -1;
    return m4_mtp_draft_t1(eng, s, tok, pos, h_src, trunk_idx, out_margin);
}

// Single-CB concurrent multi-step MTP draft: runs all max_drafts steps of blk.40
// back-to-back on GPU with ZERO inter-step CPU syncs, returning exact tokens & margins!
int q4h_m4_hybrid_mtp_draft_batch(
        q4h_engine_t *eng, int32_t last_tok, int pos0,
        int max_drafts, float min_margin, float hi_margin,
        int32_t *out_drafts, float *out_margins) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || max_drafts <= 0 || max_drafts > M4_MAX_VERIFY_T || !out_drafts || !out_margins) return 0;
    if (!s->mtp_experts || !s->buf_tok_embd_bf16 || !s->pso_mtp_step_prep ||
        !s->buf_mtp_batch_toks || !s->buf_mtp_batch_margins ||
        s->draft_vocab.weights || s->draft_vocab.prompt_rows) return 0;
    static int s_mtp_batch = -1;
    if (s_mtp_batch < 0) {
        const char *e = getenv("Q4H_MTP_BATCH");
        s_mtp_batch = e ? atoi(e) : 1;
    }
    if (s_mtp_batch <= 0) return 0;

    double t0 = CFAbsoluteTimeGetCurrent();
    m4_join_mtp(eng, s);
    m4_mtp_fill_eh_in_cpu(eng, &last_tok, 1, true, /*h_src=*/0, /*trunk_idx=*/0, false);

    const auto &L = s->layers[40];
    const auto &ep = g_extra_psos.at(eng);
    const auto &s_eh    = eng->small_map.at("blk.40.nextn.eh_proj.weight");
    const auto &s_enorm = eng->small_map.at("blk.40.nextn.enorm.weight");
    const auto &s_hnorm = eng->small_map.at("blk.40.nextn.hnorm.weight");
    const auto &sr      = eng->layer_sm[40].router;
    const auto &EL      = eng->layers[40];
    const int q = L.qsa_idx;
    const uint32_t uT = 1;
    const uint32_t vocab_rows = s->draft_vocab.rows();
    const uint32_t total_vocab = (eng->tok_embd_info.dims.size() >= 2)
        ? (uint32_t)eng->tok_embd_info.dims[1] : (uint32_t)M4_FULL_VOCAB;

    struct MtpStepPrepArgsHost { uint32_t step, do_eh, vocab_rows, total_vocab; };

    static int s_prof_mtp = -1;
    static int s_prof_mtp_cnt = 0;
    if (s_prof_mtp < 0) {
        const char *em = getenv("Q4H_PROFILE_MTP");
        s_prof_mtp = em ? atoi(em) : 0;
    }
    if (s_prof_mtp > 0 && ++s_prof_mtp_cnt == 10) {
        auto tm = [&](const char *name, auto &&fn) {
            id<MTLCommandBuffer> pcb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
            fn(penc);
            [penc endEncoding];
            [pcb commit];
            [pcb waitUntilCompleted];
            double us = (pcb.GPUEndTime > pcb.GPUStartTime) ? (pcb.GPUEndTime - pcb.GPUStartTime) * 1e6 : 0.0;
            printf("  [MTP_STAGE] %-16s = %.1f us\n", name, us);
            return us;
        };
        printf("[PROFILE_MTP 1-step blk.40 pos=%d]:\n", pos0);
        double tot = 0;
        QsaFullArgsHost qa = { (uint32_t)pos0, 1u, (uint32_t)s->max_ctx };
        tot += tm("eh_proj", [&](id<MTLComputeCommandEncoder> pe) {
            m4_encode_raw_mm(pe, s, eng->dev, Q4_TYPE_F16, eng->buf_small, s_eh.offset,
                             2 * Q4_D, Q4_D, eng->buf_mtp_eh_in, 0, eng->buf_res_hc, 0, Q4_HC);
        });
        tot += tm("hc1", [&](id<MTLComputeCommandEncoder> pe) { m4_encode_hc_mix(eng, s, pe, 40, false, 1); });
        tot += tm("qkv", [&](id<MTLComputeCommandEncoder> pe) {
            m4_encode_dense_mm(pe, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, 1);
            m4_encode_dense_mm(pe, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, 1);
            m4_encode_dense_mm(pe, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, 1);
        });
        tot += tm("prep_qkv", [&](id<MTLComputeCommandEncoder> pe) {
            q4h_update_mrope_range(eng, pos0, 1);
            [pe setComputePipelineState:s->pso_qsa_prep_q];
            [pe setBuffer:s->buf_q_full offset:0 atIndex:0];
            [pe setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx] offset:L.attn_q_norm.off atIndex:1];
            [pe setBuffer:s->buf_q_fp16 offset:0 atIndex:2];
            [pe setBuffer:s->buf_q_gate offset:0 atIndex:3];
            [pe setBytes:&qa length:sizeof(qa) atIndex:4];
            [pe setBuffer:eng->buf_mrope_pos offset:0 atIndex:5];
            [pe dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            m4_encode_qsa_prep_kv(eng, s, pe, L, q, qa);
        });
        tot += tm("draft_attn", [&](id<MTLComputeCommandEncoder> pe) { m4_draft_attention(eng, s, pe, q, qa); });
        tot += tm("attn_o", [&](id<MTLComputeCommandEncoder> pe) { m4_encode_dense_mm(pe, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, 1); });
        tot += tm("comb_hc2", [&](id<MTLComputeCommandEncoder> pe) { m4_encode_hc_mix(eng, s, pe, 40, true, 1, 0, false, true); });
        tot += tm("router", [&](id<MTLComputeCommandEncoder> pe) { m4_encode_router(eng, pe, 40, 1); });
        tot += tm("shexp", [&](id<MTLComputeCommandEncoder> pe) { m4_encode_shexp(eng, s, pe, 40, 1); });
        tot += tm("moe_gu", [&](id<MTLComputeCommandEncoder> pe) {
            [pe setComputePipelineState:eng->pso_moe_gu[EL.gate_type]];
            [pe setBuffer:s->mtp_experts offset:0 atIndex:0];
            [pe setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
            [pe setBuffer:eng->buf_r_ids offset:0 atIndex:2];
            [pe setBuffer:eng->buf_moe_act offset:0 atIndex:3];
            [pe setBytes:&s->mtp_args length:sizeof(s->mtp_args) atIndex:4];
            [pe dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        });
        tot += tm("moe_dn", [&](id<MTLComputeCommandEncoder> pe) {
            [pe setComputePipelineState:eng->pso_moe_down[EL.down_type]];
            [pe setBuffer:s->mtp_experts offset:0 atIndex:0];
            [pe setBuffer:eng->buf_moe_act offset:0 atIndex:1];
            [pe setBuffer:eng->buf_r_ids offset:0 atIndex:2];
            [pe setBuffer:eng->buf_r_wts offset:0 atIndex:3];
            [pe setBuffer:eng->buf_moe_out offset:0 atIndex:4];
            [pe setBytes:&s->mtp_args length:sizeof(s->mtp_args) atIndex:5];
            [pe dispatchThreadgroups:MTLSizeMake(Q4_D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
        });
        tot += tm("head+q40+am", [&](id<MTLComputeCommandEncoder> pe) {
            m4_encode_head_and_argmax(eng, s, pe, 1, true, true, s->draft_vocab.prefix, true);
        });
        printf("  [MTP_STAGE] TOTAL 1-step     = %.1f us (7x = %.2f ms)\n", tot, tot * 7e-3);
        fflush(stdout);
    }

    // Early exit: one command buffer per step, with one step queued ahead of the confidence check, so the GPU never
    // waits for the CPU and at most one step past the last useful draft is run. The caller drops draft k when the
    // margin of draft k-1 is under its threshold, so nothing it would have used is skipped. A single command buffer
    // with every step (the wide-GPU schedule) costs a 12-core M6 about 1.3 ms per unused step.
    // Q4H_MTP_EARLY=0 / 1 overrides; thresholds of 0 also select the single command buffer.
    static int s_mtp_early = -1;
    if (s_mtp_early < 0) {
        const char *e = getenv("Q4H_MTP_EARLY");
        s_mtp_early = e ? atoi(e) : ((s->resident_decode_opt || s->ios_decode_opt) ? 1 : 0);
    }
    // Gated: all steps in one command buffer, step k+1 switched off on the GPU by the margin of draft k. `bad` counts dispatches the
    // table cannot express; one of them disables the gate for the session and the step loop below runs instead.
    static bool s_gate_ok = true;
    const bool gated = s_gate_ok && s->pso_mtp_gate && s_mtp_early > 0 && min_margin > 0.0f && max_drafts > 2;
    const bool early = !gated && s_mtp_early > 0 && min_margin > 0.0f && max_drafts > 2;
    int n_run = max_drafts;

    @autoreleasepool {
        id<MTLCommandBuffer> step_cb[M4_MAX_VERIFY_T] = {};
        uint64_t step_target[M4_MAX_VERIFY_T] = {};
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        id<MTLComputeCommandEncoder> plain = enc; int gate_bad = 0; const size_t gate_stride = (size_t)Q4_GATE_SLOTS * 12;
        if (gated) { memset(s->buf_gate_full.contents, 0, max_drafts * gate_stride); memset(s->buf_gate_cond.contents, 0, max_drafts * gate_stride);
                     int32_t *tk = (int32_t *)s->buf_mtp_batch_toks.contents; for (int k = 0; k < max_drafts; ++k) tk[k] = -1; }
        for (int k = 0; k < max_drafts; ++k) {
            Q4GatedEncoder *ge = nil;
            if (gated) {
                if (k > 0) m4_conc_barrier(plain);
                ge = [Q4GatedEncoder new]; ge->real = plain; ge->cond = s->buf_gate_cond; ge->base = k * gate_stride; ge->n = ge->bad = 0;
                ge->full = (uint32_t *)((uint8_t *)s->buf_gate_full.contents + k * gate_stride); enc = (id<MTLComputeCommandEncoder>)ge;
            } else if (early && k > 0) {
                [enc endEncoding];
                step_cb[k - 1] = cb;
                step_target[k - 1] = q4h_submit_for_wait(eng, cb, 1500);
                enc = nil;
                if (k >= 2) {
                    // Steps 0..k-1 are committed. Step k is useful only if draft k-1 will be used.
                    q4h_wait_committed_fast(eng, step_cb[k - 2], step_target[k - 2], 1500);
                    const float m = ((const float *)s->buf_mtp_batch_margins.contents)[k - 2];
                    const int32_t t = ((const int32_t *)s->buf_mtp_batch_toks.contents)[k - 2];
                    const float need = (k - 1 >= 3) ? hi_margin : min_margin;
                    if (m < need || (uint32_t)t >= vocab_rows || eng->tok.is_eog(t)) { n_run = k; break; }
                }
                cb = q4h_new_cb(eng->queue);
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            } else if (k > 0) {
                m4_conc_barrier(enc);
            }
            QsaFullArgsHost qa = { (uint32_t)(pos0 + k), 1u, (uint32_t)s->max_ctx };
            if (s->dec_eh_fast > 0 && s->buf_eh_q8 && s->pso_eh_proj_q8_t4) {
                DenseMMArgsHost eha = { 0u, 2u * Q4_D, Q4_D, (uint32_t)Q4_HC, 1.0f, 1u, (uint32_t)q4_row_size(Q4_TYPE_Q8_0, 2 * Q4_D) };
                [enc setComputePipelineState:s->pso_eh_proj_q8_t4];
                [enc setBuffer:s->buf_eh_q8        offset:0 atIndex:0];
                [enc setBuffer:eng->buf_mtp_eh_in  offset:0 atIndex:1];
                [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:2];
                [enc setBytes:&eha length:sizeof(eha) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                m4_encode_raw_mm(enc, s, eng->dev, s->buf_eh_q8 ? Q4_TYPE_Q8_0 : Q4_TYPE_F16, s->buf_eh_q8 ?: eng->buf_small, s->buf_eh_q8 ? 0 : s_eh.offset,
                                 2 * Q4_D, Q4_D, eng->buf_mtp_eh_in, 0, eng->buf_res_hc, 0, Q4_HC);
            }
            m4_conc_barrier(enc);

            m4_encode_hc_mix(eng, s, enc, 40, false, 1);
            m4_conc_barrier(enc);

            // Q || K || V concurrent!
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, 1);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, 1);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, 1);
            m4_conc_barrier(enc);

            // prep_q || prep_kv concurrent!
            q4h_update_mrope_range(eng, pos0 + k, 1);
            if (s->pso_qsa_prep_qkv_lanes) {
                [enc setComputePipelineState:s->pso_qsa_prep_qkv_lanes];
                [enc setBuffer:s->buf_q_full                        offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx] offset:L.attn_q_norm.off atIndex:1];
                [enc setBuffer:s->buf_q_fp16                        offset:0 atIndex:2];
                [enc setBuffer:s->buf_q_gate                        offset:0 atIndex:3];
                [enc setBuffer:s->buf_k_in                          offset:0 atIndex:4];
                [enc setBuffer:s->buf_v_in                          offset:0 atIndex:5];
                [enc setBuffer:s->dense_bufs[L.attn_k_norm.buf_idx] offset:L.attn_k_norm.off atIndex:6];
                [enc setBuffer:s->qsa_k[q]                          offset:0 atIndex:7];
                [enc setBuffer:s->qsa_v[q]                          offset:0 atIndex:8];
                [enc setBytes:&qa length:sizeof(qa) atIndex:9];
                [enc setBuffer:eng->buf_mrope_pos                   offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(18, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:s->pso_qsa_prep_q];
                [enc setBuffer:s->buf_q_full                        offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx] offset:L.attn_q_norm.off atIndex:1];
                [enc setBuffer:s->buf_q_fp16                        offset:0 atIndex:2];
                [enc setBuffer:s->buf_q_gate                        offset:0 atIndex:3];
                [enc setBytes:&qa length:sizeof(qa) atIndex:4];
                [enc setBuffer:eng->buf_mrope_pos                   offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa);
            }
            m4_conc_barrier(enc);

            m4_draft_attention(eng, s, enc, q, qa);
            m4_conc_barrier(enc);

            m4_encode_dense_mm(enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, 1);
            m4_conc_barrier(enc);

            if (s->pso_comb_single_norm4) {
                m4_encode_hc_mix(eng, s, enc, 40, true, 1, 0, false, /*combine_single=*/true);
            } else {
                [enc setComputePipelineState:s->pso_comb_single];
                [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
                [enc setBuffer:s->buf_attn_out offset:0 atIndex:1];
                [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
                [enc setBytes:&uT length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                m4_conc_barrier(enc);
                m4_encode_hc_mix(eng, s, enc, 40, true, 1);
            }
            m4_conc_barrier(enc);

            // Wave 1: Router vec || ShExp gate+up (+SwiGLU when dec_shexp_fold > 0)!
            const bool is_f16 = (sr.dtype == 1);
            [enc setComputePipelineState:(is_f16 ? ep.pso_router_vec_f16 : ep.pso_router_vec)];
            [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small         offset:sr.offset atIndex:1];
            [enc setBuffer:eng->buf_router_logits offset:0 atIndex:2];
            [enc setBytes:&uT length:4 atIndex:3];
            if (s->dec_rtg_fast > 0)
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            const bool mtp_gu_swiglu = m4_encode_dec_shexp_gu_swiglu(enc, s, eng->dev, L.sh_gate, L.sh_up, eng->buf_cur_f32, 0, s->buf_sh_act, 0, 1);
            if (!mtp_gu_swiglu) {
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_gate, eng->buf_cur_f32, 0, s->buf_sh_g, 0, 1);
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_up,   eng->buf_cur_f32, 0, s->buf_sh_u, 0, 1);
            }
            m4_conc_barrier(enc);

            // Wave 2: Router topk || (ShExp down if fused, else ShExp SwiGLU)!
            [enc setComputePipelineState:ep.pso_router_topk];
            [enc setBuffer:eng->buf_router_logits offset:0 atIndex:0];
            [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
            [enc setBytes:&uT length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (mtp_gu_swiglu) {
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, 1);
            } else {
                uint32_t uN = (uint32_t)Q4_FF;
                if (s->dec_wide_spread > 0 && s->pso_exp_wide_shexp_swiglu) {
                    [enc setComputePipelineState:s->pso_exp_wide_shexp_swiglu];
                    [enc setBuffer:s->buf_sh_g   offset:0 atIndex:0];
                    [enc setBuffer:s->buf_sh_u   offset:0 atIndex:1];
                    [enc setBuffer:s->buf_sh_act offset:0 atIndex:2];
                    [enc setBytes:&uN length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((uN + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:s->pso_shexp_swiglu];
                    [enc setBuffer:s->buf_sh_g   offset:0 atIndex:0];
                    [enc setBuffer:s->buf_sh_u   offset:0 atIndex:1];
                    [enc setBuffer:s->buf_sh_act offset:0 atIndex:2];
                    [enc setBytes:&uN length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(uN, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            m4_conc_barrier(enc);

            // Wave 3: MoE gate+up || (ShExp down if not yet done)!
            id<MTLComputePipelineState> pso_mtp_gu = (s->dec_mtp_moe_fast > 0 && eng->pso_moe_gu_t1_lowreg[EL.gate_type])
                ? eng->pso_moe_gu_t1_lowreg[EL.gate_type] : eng->pso_moe_gu[EL.gate_type];
            [enc setComputePipelineState:pso_mtp_gu];
            [enc setBuffer:s->mtp_experts  offset:0 atIndex:0];
            [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
            [enc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
            [enc setBytes:&s->mtp_args length:sizeof(s->mtp_args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            if (!mtp_gu_swiglu) {
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, 1);
            }
            m4_conc_barrier(enc);

            // Wave 4: MoE down+reduce || ShExp gate!
            [enc setComputePipelineState:eng->pso_moe_down[EL.down_type]];
            [enc setBuffer:s->mtp_experts  offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
            [enc setBuffer:eng->buf_r_wts   offset:0 atIndex:3];
            [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4];
            [enc setBytes:&s->mtp_args length:sizeof(s->mtp_args) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
            if (s->dec_wide_spread > 0 && s->pso_exp_wide_shexp_gate) {
                [enc setComputePipelineState:s->pso_exp_wide_shexp_gate];
                [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                [enc setBytes:&uT length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:s->pso_shexp_gate];
                [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                [enc setBytes:&uT length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            m4_conc_barrier(enc);

            // Fused comb_moe_sh + head_norm + hc_up_f32 + draft head + argmax_s1 (argmax_s2 fused into mtp_step_prep_gpu!)
            m4_encode_head_and_argmax(eng, s, enc, 1, true, true, s->draft_vocab.prefix,
                                      /*fuse_comb_moe=*/true, /*fuse_comb_moe8=*/false, /*skip_argmax_s2=*/true);
            m4_conc_barrier(enc);

            // Fused argmax_s2 + exact margin + next step's eh_in on GPU!
            const bool h1 = m4_head1b_draft(s);
            const bool direct_h1 = (h1 && s->dec_h1_fast > 0 && s->pso_h1_exact_t1_256 != nil && s->pso_mtp_step_prep_h1_256 != nil);
            const bool used_2048_am = h1 || (m4_use_fused_am(s) && s->pso_mv_q40_soa_t1_am != nil && !s->draft_vocab.weights);
            MtpStepPrepArgsHost pa = { (uint32_t)k, (k + 1 < max_drafts) ? 1u : 0u, vocab_rows, total_vocab | (used_2048_am ? 0x80000000u : 0u) };
            [enc setComputePipelineState:(direct_h1 ? s->pso_mtp_step_prep_h1_256 : s->pso_mtp_step_prep)];
            [enc setBuffer:(direct_h1 ? s->h1_pi : (h1 ? s->h1_didx : s->buf_am_idx)) offset:0 atIndex:0];
            [enc setBuffer:s->buf_logits            offset:0 atIndex:1];
            [enc setBuffer:(direct_h1 ? s->h1_pv : (h1 ? s->h1_dval : s->buf_am_val)) offset:0 atIndex:2];
            [enc setBuffer:s->buf_tok_embd_bf16     offset:s->tok_embd_buf_off atIndex:3];
            [enc setBuffer:eng->buf_res_hc          offset:0 atIndex:4];
            [enc setBuffer:eng->buf_small           offset:s_enorm.offset atIndex:5];
            [enc setBuffer:eng->buf_small           offset:s_hnorm.offset atIndex:6];
            [enc setBuffer:eng->buf_mtp_eh_in       offset:0 atIndex:7];
            [enc setBuffer:s->buf_mtp_batch_toks    offset:0 atIndex:8];
            [enc setBuffer:s->buf_mtp_batch_margins offset:0 atIndex:9];
            [enc setBytes:&pa length:sizeof(pa) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++s->mtp_direct_calls;
            if (gated) {
                if (k + 1 < max_drafts) {
                    m4_conc_barrier(plain);
                    struct { uint32_t k, n, vocab_rows; float need; } g = { (uint32_t)k, Q4_GATE_SLOTS * 3, vocab_rows, (k + 1 >= 3) ? hi_margin : min_margin };
                    [enc setComputePipelineState:s->pso_mtp_gate];
                    [enc setBuffer:s->buf_mtp_batch_margins offset:0 atIndex:0]; [enc setBuffer:s->buf_mtp_batch_toks offset:0 atIndex:1];
                    [enc setBuffer:s->buf_gate_full offset:(k + 1) * gate_stride atIndex:2]; [enc setBuffer:s->buf_gate_cond offset:(k + 1) * gate_stride atIndex:3];
                    [enc setBytes:&g length:sizeof(g) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((Q4_GATE_SLOTS * 3 + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                gate_bad += ge->bad; if (k == 0) memcpy(s->buf_gate_cond.contents, s->buf_gate_full.contents, gate_stride);
                static bool said = false; if (!said) { said = true; printf("[q4h_m4] draft loop stops on the GPU: %d dispatches per step, %d not covered\n", ge->n, ge->bad); }
            }
        }
        if (gated) {
            [plain endEncoding];
            if (gate_bad) { fprintf(stderr, "[q4h_m4] draft gate off: %d dispatches not covered\n", gate_bad); s_gate_ok = false; n_run = 0; }   // not submitted
            else { q4h_commit_and_wait_fast(eng, cb, 1500); const int32_t *tk = (const int32_t *)s->buf_mtp_batch_toks.contents; n_run = 0; while (n_run < max_drafts && tk[n_run] != -1) ++n_run; }
        } else if (enc) {
            [enc endEncoding];
            q4h_commit_and_wait_fast(eng, cb, 1500);
        } else {
            // Stopped early: let the step that was queued ahead finish before its buffers are reused.
            q4h_wait_committed_fast(eng, step_cb[n_run - 1], step_target[n_run - 1], 1500);
        }
    }

    q4h_mtp_save_h(eng);
    const int32_t *gtoks = (const int32_t *)s->buf_mtp_batch_toks.contents;
    const float   *gmarg = (const float   *)s->buf_mtp_batch_margins.contents;
    for (int k = 0; k < n_run; ++k) {
        uint32_t row = (uint32_t)gtoks[k];
        if (row >= vocab_rows) {
            out_drafts[k]  = eng->tok.eos_id;
            out_margins[k] = 0.0f;
        } else {
            out_drafts[k]  = (int32_t)row;
            out_margins[k] = gmarg[k];
        }
    }
    if (s->unwaited_cu_cb && s->unwaited_cu_cb.status >= MTLCommandBufferStatusCompleted) s->unwaited_cu_cb = nil;
    if (s->unwaited_rb_cb && s->unwaited_rb_cb.status >= MTLCommandBufferStatusCompleted) s->unwaited_rb_cb = nil;
    s->stats.ms_mtp += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    return n_run;
}

// GPU-Chained single-wait decode step:
//   1. Encodes & commits 40-layer Verify + LM Head + Argmax WITHOUT waiting (GPU immediately starts 8-12 ms verify!).
//   2. While GPU runs Verify, CPU encodes cb_post (Wave 0: accept/reject + draft0 eh_in + dynamic args/gates,
//      Wave 1a: gated catchup eh_in || gated 61-dispatch GDN/PLE rollback, Wave 1b: gated catchup KV,
//      Wave 2: gated MTP draft batch with dynamic pos0) and commits cb_post right behind cb_verify (0-1 us GPU gap!).
//   3. Single CPU wait at end of cb_post — eliminates Handoff #1 (~290-314 us GPU idle) completely!
//
// skip_draft: the next cycle copies its drafts, so no drafts are computed (max_drafts = 0).
// kv_has_pos0: the drafter's KV already holds pos0, which is so when the previous cycle ran the drafter.
static int m4_decode_step_chained_impl(
        q4h_engine_t *eng,
        const int32_t *verify_toks, int T, int pos0, int max_keep,
        int max_drafts, float min_margin, float hi_margin,
        bool skip_draft, bool kv_has_pos0,
        int32_t *out_n_acc,
        int32_t *out_tgt_preds,
        int32_t *out_drafts,
        float   *out_margins) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !s->gpu_chain_enabled || !s->pso_verify_accept_chain || !s->pso_mtp_catchup_eh || !s->pso_mtp_gate || !s->buf_chain_pend_h) return -1;
    static bool s_chain_ok = true;
    if (!s_chain_ok) return -1;
    if (!verify_toks || !out_n_acc || !out_tgt_preds) return -1;
    if (T < 1 || T > M4_MAX_VERIFY_T || max_keep <= T) return -1;
    if (!skip_draft && (!out_drafts || !out_margins || max_drafts < 2 || max_drafts > M4_MAX_VERIFY_T || min_margin <= 0.0f)) return -1;
    if (!eng->all_experts_resident || !(eng->mmap_direct_experts || eng->buf_slru != nil) ||
        s->ane_layer_mask != 0 || s->ane_shexp_launch) return -1;
    // Skip chaining when 40L stage profiling or non-resident graph is requested.
    static const bool chain_env_ok = [] {
        const char *p40 = getenv("Q4H_PROFILE_40L");
        const char *pm  = getenv("Q4H_PROFILE_MTP");
        const char *rg  = getenv("Q4H_RESIDENT_GRAPH");
        return !(p40 && atoi(p40) > 0) && !(pm && atoi(pm) > 0) && !(rg && atoi(rg) <= 0);
    }();
    if (!chain_env_ok) return -1;
    if (!s->mtp_experts || !s->buf_tok_embd_bf16 || !s->pso_mtp_step_prep ||
        !s->buf_mtp_batch_toks || !s->buf_mtp_batch_margins ||
        s->draft_vocab.weights || s->draft_vocab.prompt_rows || !eng->vision_spans.empty()) return -1;
    if (pos0 + T + max_drafts + 4 >= s->max_ctx) return -1;
    // Stay below 6144 where blk.40 switches to sparse draft_index (dynamic indexer not yet chained).
    if (pos0 + T + max_drafts >= 6144) return -1;
    // Avoid straddling split_min_pos so all dynamic draft positions share the exact same QSA split mode.
    const uint32_t split_min_pos = (s->is_wide_gpu && eng->mmap_direct_experts) ? 32u : 512u;
    if (!skip_draft && (uint32_t)(pos0 + 1) < split_min_pos && (uint32_t)(pos0 + T + max_drafts) >= split_min_pos) return -1;
    if (T > 1 && s->buf_conv_out.length < (size_t)(T - 1) * Q4_HC * 2 * Q4_D * sizeof(float)) return -1;

    m4_join_mtp(eng, s);
    if (!s->mtp_experts) return -1;

    struct VerifyChainArgsHost {
        int32_t  verify_toks[12];
        int32_t  eog_ids[8];
        uint32_t T;
        uint32_t pos0;
        uint32_t max_keep;
        uint32_t max_ctx;
        uint32_t max_drafts;
        uint32_t total_vocab;
        uint32_t n_eog;
        uint32_t rb_u32_count;
        uint32_t cu_u32_count;
        uint32_t d0_u32_count;
    };
    struct VerifyChainOutHost {
        uint32_t n_acc;
        uint32_t n_keep;
        int32_t  bonus_tok;
        uint32_t stop_draft;
    };

    const int rd_ping = s->gdn_ping;
    const int wr_ping = 1 - rd_ping;
    const uint32_t vocab_rows = s->draft_vocab.rows();
    const uint32_t total_vocab = (eng->tok_embd_info.dims.size() >= 2)
        ? (uint32_t)eng->tok_embd_info.dims[1] : (uint32_t)M4_FULL_VOCAB;

    // 1. Snapshot PLE n-gram token history & start Verify pass immediately (commits split CBs 1..3 + final CB WITHOUT waiting!).
    const double t_cyc0 = CFAbsoluteTimeGetCurrent();
    q4h_snapshot_seq(eng);
    q4h_m4_sampling_position(eng, pos0 + T);
    q4h_m4_hybrid_trunk_begin(eng, verify_toks, T, false);
    m4_hybrid_run_gpu_layers_impl(eng, 0, 40, T, pos0, /*save_gdn_rb=*/true,
                                  /*use_seq_pf=*/false, /*seed_slru_from_pf=*/false, /*skip_last_moe=*/false);

    // Safe post-verify fallback: if the resident graph or indirect dispatch gate cannot cover this cycle,
    // NEVER return -1 (which would re-run verify on already-advanced state). Instead finish this cycle's
    // accept/rollback/catchup cleanly on CPU, disable future chaining, and return 0 (no pre-computed drafts).
    auto finish_cycle_cpu_fallback = [&]() -> int {
        s->verify_nax_rows = 0;
        int n_acc = 0;
        while (n_acc + 1 < T && verify_toks[n_acc + 1] == out_tgt_preds[n_acc]) ++n_acc;
        const int n_keep = n_acc + 1;
        q4h_m4_hybrid_commit_gpu_gdn(eng, n_keep, n_acc == T - 1);
        if (n_keep < T) q4h_commit_prefix_seq(eng, n_keep);
        if (!kv_has_pos0)   m4_mtp_kv_catchup(eng, s, verify_toks, n_keep, pos0, true);
        else if (n_acc > 0) m4_mtp_kv_catchup(eng, s, verify_toks + 1, n_acc, pos0 + 1, false);
        q4h_set_pending_h_from_trunk(eng, n_acc);
        s_chain_ok = false;
        *out_n_acc = (int32_t)n_acc;
        return 0;
    };

    const bool track_draft_idx = s->draft_index.raw != nil && s->draft_index.scratch_row != nil &&
                                 (uint32_t)(pos0 + 1) <= s->draft_index.filled &&
                                 (uint32_t)(pos0 + T + 1) <= (uint32_t)s->max_ctx;

    int n_run = 0;
    @autoreleasepool {
        const bool from_resident_graph = (s->resident_graph_cb != nil && s->resident_graph_enc != nil && s->resident_graph_T == T);
        if (!from_resident_graph) {
            // Resident graph was not used: finish the already-started verify cleanly without re-running it.
            q4h_m4_hybrid_trunk_finish(eng, T, true, false, true, out_tgt_preds, nullptr, nullptr);
            return finish_cycle_cpu_fallback();
        }
        const bool from_res_moe8 = s->resident_graph_moe8;
        id<MTLCommandBuffer> cb_verify = s->resident_graph_cb;
        id<MTLComputeCommandEncoder> enc_v = s->resident_graph_enc;
        s->resident_graph_cb   = nil;
        s->resident_graph_enc  = nil;
        s->resident_graph_T    = 0;
        s->resident_graph_moe8 = false;
        m4_conc_barrier(enc_v);
        if (from_res_moe8 ? (s->pso_comb_moe8_norm4 != nil) : (s->pso_comb_moe_norm4 != nil)) {
            m4_encode_head_and_argmax(eng, s, enc_v, T, /*last_only=*/false, /*is_mtp=*/false, M4_FULL_VOCAB,
                                      /*fuse_comb_moe=*/!from_res_moe8, /*fuse_comb_moe8=*/from_res_moe8);
        } else {
            if (from_res_moe8) {
                uint32_t uT_r = (uint32_t)T;
                [enc_v setComputePipelineState:eng->pso_moe_reduce8];
                [enc_v setBuffer:eng->buf_moe_down_tmp offset:0 atIndex:0];
                [enc_v setBuffer:eng->buf_moe_out      offset:0 atIndex:1];
                [enc_v setBytes:&uT_r length:4 atIndex:2];
                [enc_v dispatchThreads:MTLSizeMake(Q4_D / 4, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                m4_conc_barrier(enc_v);
            }
            m4_encode_comb_moe_sh_auto(eng, s, enc_v, T);
            m4_conc_barrier(enc_v);
            m4_encode_head_and_argmax(eng, s, enc_v, T, /*last_only=*/false, /*is_mtp=*/false, M4_FULL_VOCAB);
        }
        [enc_v endEncoding];
        [cb_verify commit]; // GPU starts running 40L + Head right now!
        static const bool dump_rows = getenv("Q4H_DUMP_HEAD") != nullptr;   // correctness runs only: the unchained path already dumps
        if (dump_rows) { [cb_verify waitUntilCompleted]; m4_dump_head_input(s, T, "verify"); }

        // 2. While GPU runs Verify (8-12 ms), encode cb_post: Accept -> Rollback || Catchup -> Gated Draft!
        q4h_ensure_mrope_buf(eng, pos0 + T + max_drafts + 16);
        const auto &L       = s->layers[40];
        const auto &ep      = g_extra_psos.at(eng);
        const auto &s_eh    = eng->small_map.at("blk.40.nextn.eh_proj.weight");
        const auto &s_enorm = eng->small_map.at("blk.40.nextn.enorm.weight");
        const auto &s_hnorm = eng->small_map.at("blk.40.nextn.hnorm.weight");
        const auto &sr      = eng->layer_sm[40].router;
        const auto &EL      = eng->layers[40];
        const int q         = L.qsa_idx;
        const uint32_t uT1  = 1u;

        const size_t gate_stride = (size_t)Q4_GATE_SLOTS * 12;
        memset(s->buf_rb_full.contents, 0, gate_stride);
        memset(s->buf_rb_cond.contents, 0, gate_stride);
        memset(s->buf_cu_full.contents, 0, gate_stride);
        memset(s->buf_cu_cond.contents, 0, gate_stride);
        memset(s->buf_gate_full.contents, 0, (size_t)max_drafts * gate_stride);
        memset(s->buf_gate_cond.contents, 0, (size_t)max_drafts * gate_stride);
        {
            int32_t *tk = (int32_t *)s->buf_mtp_batch_toks.contents;
            float   *mg = (float   *)s->buf_mtp_batch_margins.contents;
            for (int k = 0; k < max_drafts; ++k) { tk[k] = -1; mg[k] = -1e9f; }
        }

        VerifyChainArgsHost ca = {};
        for (int i = 0; i < T; ++i) ca.verify_toks[i] = verify_toks[i];
        for (uint32_t i = 0; i < s->chain_n_eog; ++i) ca.eog_ids[i] = s->chain_eog_ids[i];
        ca.T            = (uint32_t)T;
        ca.pos0         = (uint32_t)pos0;
        ca.max_keep     = (uint32_t)max_keep;
        ca.max_ctx      = (uint32_t)s->max_ctx;
        ca.max_drafts   = (uint32_t)max_drafts;
        ca.total_vocab  = total_vocab;
        ca.n_eog        = s->chain_n_eog;
        ca.rb_u32_count = (uint32_t)(Q4_GATE_SLOTS * 3);
        ca.cu_u32_count = (skip_draft && !kv_has_pos0) ? 0u : 144u; // 3 buckets x 16 slots x 3 u32s (n_acc==1, n_acc==2, n_acc>=3)
        ca.d0_u32_count = skip_draft ? 0u : (uint32_t)(Q4_GATE_SLOTS * 3);

        // CB 1 (cb_accept): Wave 0 — Accept/Reject + dynamic args/gates + Draft step 0 eh_in (~10 us).
        id<MTLCommandBuffer> cb_accept = q4h_new_cb(eng->queue);
        {
            id<MTLComputeCommandEncoder> enc_a = [cb_accept computeCommandEncoder];
            [enc_a setComputePipelineState:s->pso_verify_accept_chain];
            [enc_a setBuffer:s->buf_am_out         offset:0              atIndex:0];
            [enc_a setBuffer:eng->buf_res_hc       offset:0              atIndex:1];
            [enc_a setBuffer:s->buf_tok_embd_bf16  offset:s->tok_embd_buf_off atIndex:2];
            [enc_a setBuffer:eng->buf_small        offset:s_enorm.offset atIndex:3];
            [enc_a setBuffer:eng->buf_small        offset:s_hnorm.offset atIndex:4];
            [enc_a setBuffer:eng->buf_mtp_eh_in    offset:0              atIndex:5];
            [enc_a setBuffer:s->buf_chain_out      offset:0              atIndex:6];
            [enc_a setBuffer:s->buf_chain_ple      offset:0              atIndex:7];
            [enc_a setBuffer:s->buf_chain_gdn      offset:0              atIndex:8];
            [enc_a setBuffer:s->buf_chain_qa       offset:0              atIndex:9];
            [enc_a setBuffer:s->buf_rb_full        offset:0              atIndex:10];
            [enc_a setBuffer:s->buf_rb_cond        offset:0              atIndex:11];
            [enc_a setBuffer:s->buf_cu_full        offset:0              atIndex:12];
            [enc_a setBuffer:s->buf_cu_cond        offset:0              atIndex:13];
            [enc_a setBuffer:s->buf_gate_full      offset:0              atIndex:14];
            [enc_a setBuffer:s->buf_gate_cond      offset:0              atIndex:15];
            [enc_a setBytes:&ca length:sizeof(ca)                        atIndex:16];
            [enc_a setBuffer:s->buf_chain_pend_h   offset:0              atIndex:17];
            [enc_a dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc_a endEncoding];
        }

        // CB 2 (cb_rb): 61x Gated Rollback (GDN conv + GDN rec + PLE hist).
        // Separate CB with ZERO shared buffers vs cb_post so Metal overlaps rollback 100% with catchup + draft!
        int gate_bad = 0;
        id<MTLCommandBuffer> cb_rb = q4h_new_cb(eng->queue);
        {
            id<MTLComputeCommandEncoder> erb_plain = [cb_rb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            Q4GatedEncoder *grb = [Q4GatedEncoder new];
            grb->real = erb_plain; grb->cond = s->buf_rb_cond; grb->base = 0; grb->n = grb->bad = 0;
            grb->full = (uint32_t *)s->buf_rb_full.contents;
            id<MTLComputeCommandEncoder> erb = (id<MTLComputeCommandEncoder>)grb;
            for (int g = 0; g < M4_N_GDN; ++g) {
                if (!s->gdn_rec_state[0][g]) continue;
                const size_t goff = (size_t)g * sizeof(GdnArgsHost);
                [erb setComputePipelineState:s->pso_gdn_conv_rb];
                [erb setBuffer:s->gdn_conv_bak[g]   offset:0    atIndex:0];
                [erb setBuffer:s->gdn_qkv_saved[g]  offset:0    atIndex:1];
                [erb setBuffer:s->gdn_conv_state[g] offset:0    atIndex:2];
                [erb setBuffer:s->buf_chain_gdn     offset:goff atIndex:3];
                [erb dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [erb setComputePipelineState:s->pso_gdn_rec_rb];
                [erb setBuffer:s->gdn_rec_state[rd_ping][g] offset:0    atIndex:0];
                [erb setBuffer:s->gdn_rec_state[wr_ping][g] offset:0    atIndex:1];
                [erb setBuffer:s->gdn_step_kvbg[g]          offset:0    atIndex:2];
                [erb setBuffer:s->buf_chain_gdn             offset:goff atIndex:3];
                [erb dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            [erb setComputePipelineState:s->pso_ple_hist_rb];
            [erb setBuffer:s->buf_ple_snap  offset:0 atIndex:0];
            [erb setBuffer:s->buf_ple_hist  offset:0 atIndex:1];
            [erb setBuffer:s->buf_chain_ple offset:0 atIndex:2];
            [erb dispatchThreadgroups:MTLSizeMake(Q4_HC_DIM / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            gate_bad += grb->bad;
            [erb_plain endEncoding];
        }

        // CB 3 (cb_post): 3-bucket Gated MTP KV Catchup (exact sub=1, sub=2, or sub=T-1) + Gated Draft Batch!
        // After two copied cycles in a row it is not needed: the drafter's KV update runs below instead.
        id<MTLCommandBuffer> cb_post = (skip_draft && !kv_has_pos0) ? nil : q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> plain = [cb_post computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        if (cb_post && T > 1) {
            auto encode_cu_bucket = [&](int bucket_idx, int cu_sub) {
                Q4GatedEncoder *gcu = [Q4GatedEncoder new];
                gcu->real = plain;
                gcu->cond = s->buf_cu_cond;
                gcu->base = (size_t)bucket_idx * 16u * 12u;
                gcu->n = gcu->bad = 0;
                gcu->full = (uint32_t *)s->buf_cu_full.contents + (size_t)bucket_idx * 48u;
                id<MTLComputeCommandEncoder> ecu = (id<MTLComputeCommandEncoder>)gcu;

                [ecu setComputePipelineState:s->pso_mtp_catchup_eh];
                [ecu setBuffer:s->buf_chain_out     offset:0              atIndex:0];
                [ecu setBuffer:eng->buf_res_hc      offset:0              atIndex:1];
                [ecu setBuffer:s->buf_tok_embd_bf16 offset:s->tok_embd_buf_off atIndex:2];
                [ecu setBuffer:eng->buf_small       offset:s_enorm.offset atIndex:3];
                [ecu setBuffer:eng->buf_small       offset:s_hnorm.offset atIndex:4];
                [ecu setBuffer:s->buf_conv_out      offset:0              atIndex:5];
                [ecu setBytes:&ca length:sizeof(ca)                       atIndex:6];
                [ecu dispatchThreadgroups:MTLSizeMake((NSUInteger)cu_sub, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                m4_conc_barrier(plain);

                m4_encode_raw_mm(ecu, s, eng->dev, Q4_TYPE_F16,
                                 eng->buf_small, s_eh.offset,
                                 2 * Q4_D, Q4_D, s->buf_conv_out, 0, eng->buf_res_hc, 0, cu_sub * Q4_HC);
                m4_conc_barrier(plain);

                m4_encode_hc_mix(eng, s, ecu, 40, false, cu_sub);
                m4_conc_barrier(plain);

                m4_encode_dense_mm(ecu, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in, 0, cu_sub);
                m4_encode_dense_mm(ecu, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in, 0, cu_sub);
                if (track_draft_idx) {
                    m4_idx_raw_prepare_write(s->draft_index.raw, &s->draft_index.raw_freed_bytes,
                                             (size_t)(pos0 + 1) * q4_idx_raw::kRowBytes);
                    m4_encode_dense_mm(ecu, s, eng->dev, s->draft_index.key, eng->buf_cur_f32, 0,
                                       s->draft_index.raw, (size_t)(pos0 + 1) * 128u * sizeof(float), cu_sub);
                }
                m4_conc_barrier(plain);

                QsaFullArgsHost qa_cu_hint = { (uint32_t)(pos0 + 1), (uint32_t)cu_sub, (uint32_t)s->max_ctx };
                m4_encode_qsa_prep_kv(eng, s, ecu, L, q, qa_cu_hint, s->buf_chain_qa, 0);
                if (gcu->n > 16) ++gate_bad;
                gate_bad += gcu->bad;
            };
            encode_cu_bucket(0, 1);
            if (T >= 3) { m4_conc_barrier(plain); encode_cu_bucket(1, 2); }
            if (T >= 4) { m4_conc_barrier(plain); encode_cu_bucket(2, T - 1); }
            m4_conc_barrier(plain);
        }

        // Wave 2: GPU-Gated MTP Draft Batch (k = 0..max_drafts-1) using dynamic buf_chain_qa[1 + k]!
        struct MtpStepPrepArgsHost { uint32_t step, do_eh, vocab_rows, total_vocab; };
        for (int k = 0; !skip_draft && k < max_drafts; ++k) {
            if (k > 0) m4_conc_barrier(plain);
            Q4GatedEncoder *ge = [Q4GatedEncoder new];
            ge->real = plain; ge->cond = s->buf_gate_cond; ge->base = (size_t)k * gate_stride; ge->n = ge->bad = 0;
            ge->full = (uint32_t *)((uint8_t *)s->buf_gate_full.contents + (size_t)k * gate_stride);
            id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)ge;

            const size_t qa_off = (size_t)(1 + k) * sizeof(QsaFullArgsHost);
            // Upper-bound pos_hint for split count selection (safe for all actual pos in [pos0+1+k .. pos0+T+k])
            QsaFullArgsHost qa_hint = { (uint32_t)(pos0 + T + k), 1u, (uint32_t)s->max_ctx };

            if (s->dec_eh_fast > 0 && s->buf_eh_q8 && s->pso_eh_proj_q8_t4) {
                DenseMMArgsHost eha = { 0u, 2u * Q4_D, Q4_D, (uint32_t)Q4_HC, 1.0f, 1u, (uint32_t)q4_row_size(Q4_TYPE_Q8_0, 2 * Q4_D) };
                [enc setComputePipelineState:s->pso_eh_proj_q8_t4];
                [enc setBuffer:s->buf_eh_q8        offset:0 atIndex:0];
                [enc setBuffer:eng->buf_mtp_eh_in  offset:0 atIndex:1];
                [enc setBuffer:eng->buf_res_hc     offset:0 atIndex:2];
                [enc setBytes:&eha length:sizeof(eha) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                m4_encode_raw_mm(enc, s, eng->dev, s->buf_eh_q8 ? Q4_TYPE_Q8_0 : Q4_TYPE_F16,
                                 s->buf_eh_q8 ?: eng->buf_small, s->buf_eh_q8 ? 0 : s_eh.offset,
                                 2 * Q4_D, Q4_D, eng->buf_mtp_eh_in, 0, eng->buf_res_hc, 0, Q4_HC);
            }
            m4_conc_barrier(plain);

            m4_encode_hc_mix(eng, s, enc, 40, false, 1);
            m4_conc_barrier(plain);

            m4_encode_dense_mm(enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, 1);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, 1);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, 1);
            if (k == 0 && track_draft_idx) {
                m4_encode_dense_mm(enc, s, eng->dev, s->draft_index.key, eng->buf_cur_f32, 0,
                                   s->draft_index.scratch_row, 0, 1);
            }
            m4_conc_barrier(plain);

            if (s->pso_qsa_prep_qkv_lanes) {
                [enc setComputePipelineState:s->pso_qsa_prep_qkv_lanes];
                [enc setBuffer:s->buf_q_full                        offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx] offset:L.attn_q_norm.off atIndex:1];
                [enc setBuffer:s->buf_q_fp16                        offset:0 atIndex:2];
                [enc setBuffer:s->buf_q_gate                        offset:0 atIndex:3];
                [enc setBuffer:s->buf_k_in                          offset:0 atIndex:4];
                [enc setBuffer:s->buf_v_in                          offset:0 atIndex:5];
                [enc setBuffer:s->dense_bufs[L.attn_k_norm.buf_idx] offset:L.attn_k_norm.off atIndex:6];
                [enc setBuffer:s->qsa_k[q]                          offset:0 atIndex:7];
                [enc setBuffer:s->qsa_v[q]                          offset:0 atIndex:8];
                [enc setBuffer:s->buf_chain_qa                      offset:qa_off atIndex:9];
                [enc setBuffer:eng->buf_mrope_pos                   offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(18, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:s->pso_qsa_prep_q];
                [enc setBuffer:s->buf_q_full                        offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx] offset:L.attn_q_norm.off atIndex:1];
                [enc setBuffer:s->buf_q_fp16                        offset:0 atIndex:2];
                [enc setBuffer:s->buf_q_gate                        offset:0 atIndex:3];
                [enc setBuffer:s->buf_chain_qa                      offset:qa_off atIndex:4];
                [enc setBuffer:eng->buf_mrope_pos                   offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa_hint, s->buf_chain_qa, qa_off);
            }
            m4_conc_barrier(plain);

            m4_encode_qsa_decode(eng, s, enc, q, qa_hint, nullptr, s->buf_chain_qa, qa_off);
            m4_conc_barrier(plain);

            m4_encode_dense_mm(enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, 1);
            m4_conc_barrier(plain);

            if (s->pso_comb_single_norm4) {
                m4_encode_hc_mix(eng, s, enc, 40, true, 1, 0, false, /*combine_single=*/true);
            } else {
                [enc setComputePipelineState:s->pso_comb_single];
                [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
                [enc setBuffer:s->buf_attn_out offset:0 atIndex:1];
                [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
                [enc setBytes:&uT1 length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(Q4_D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                m4_conc_barrier(plain);
                m4_encode_hc_mix(eng, s, enc, 40, true, 1);
            }
            m4_conc_barrier(plain);

            const bool is_f16 = (sr.dtype == 1);
            [enc setComputePipelineState:(is_f16 ? ep.pso_router_vec_f16 : ep.pso_router_vec)];
            [enc setBuffer:eng->buf_cur_f32       offset:0 atIndex:0];
            [enc setBuffer:eng->buf_small         offset:sr.offset atIndex:1];
            [enc setBuffer:eng->buf_router_logits offset:0 atIndex:2];
            [enc setBytes:&uT1 length:4 atIndex:3];
            if (s->dec_rtg_fast > 0)
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            const bool mtp_gu_swiglu = m4_encode_dec_shexp_gu_swiglu(enc, s, eng->dev, L.sh_gate, L.sh_up, eng->buf_cur_f32, 0, s->buf_sh_act, 0, 1);
            if (!mtp_gu_swiglu) {
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_gate, eng->buf_cur_f32, 0, s->buf_sh_g, 0, 1);
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_up,   eng->buf_cur_f32, 0, s->buf_sh_u, 0, 1);
            }
            m4_conc_barrier(plain);

            [enc setComputePipelineState:ep.pso_router_topk];
            [enc setBuffer:eng->buf_router_logits offset:0 atIndex:0];
            [enc setBuffer:eng->buf_r_ids         offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_wts         offset:0 atIndex:2];
            [enc setBytes:&uT1 length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (mtp_gu_swiglu) {
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, 1);
            } else {
                uint32_t uN = (uint32_t)Q4_FF;
                if (s->dec_wide_spread > 0 && s->pso_exp_wide_shexp_swiglu) {
                    [enc setComputePipelineState:s->pso_exp_wide_shexp_swiglu];
                    [enc setBuffer:s->buf_sh_g   offset:0 atIndex:0];
                    [enc setBuffer:s->buf_sh_u   offset:0 atIndex:1];
                    [enc setBuffer:s->buf_sh_act offset:0 atIndex:2];
                    [enc setBytes:&uN length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((uN + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:s->pso_shexp_swiglu];
                    [enc setBuffer:s->buf_sh_g   offset:0 atIndex:0];
                    [enc setBuffer:s->buf_sh_u   offset:0 atIndex:1];
                    [enc setBuffer:s->buf_sh_act offset:0 atIndex:2];
                    [enc setBytes:&uN length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(uN, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            m4_conc_barrier(plain);

            id<MTLComputePipelineState> pso_mtp_gu = (s->dec_mtp_moe_fast > 0 && eng->pso_moe_gu_t1_lowreg[EL.gate_type])
                ? eng->pso_moe_gu_t1_lowreg[EL.gate_type] : eng->pso_moe_gu[EL.gate_type];
            [enc setComputePipelineState:pso_mtp_gu];
            [enc setBuffer:s->mtp_experts  offset:0 atIndex:0];
            [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
            [enc setBuffer:eng->buf_moe_act offset:0 atIndex:3];
            [enc setBytes:&s->mtp_args length:sizeof(s->mtp_args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_FF / 8, Q4_TOP_K, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            if (!mtp_gu_swiglu) {
                m4_encode_dense_mm(enc, s, eng->dev, L.sh_down, s->buf_sh_act, 0, s->buf_sh_out, 0, 1);
            }
            m4_conc_barrier(plain);

            [enc setComputePipelineState:eng->pso_moe_down[EL.down_type]];
            [enc setBuffer:s->mtp_experts  offset:0 atIndex:0];
            [enc setBuffer:eng->buf_moe_act offset:0 atIndex:1];
            [enc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
            [enc setBuffer:eng->buf_r_wts   offset:0 atIndex:3];
            [enc setBuffer:eng->buf_moe_out offset:0 atIndex:4];
            [enc setBytes:&s->mtp_args length:sizeof(s->mtp_args) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4_D / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, Q4_TOP_K, 1)];
            if (s->dec_wide_spread > 0 && s->pso_exp_wide_shexp_gate) {
                [enc setComputePipelineState:s->pso_exp_wide_shexp_gate];
                [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                [enc setBytes:&uT1 length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:s->pso_shexp_gate];
                [enc setBuffer:eng->buf_cur_f32                     offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.sh_gate_inp.buf_idx] offset:L.sh_gate_inp.off atIndex:1];
                [enc setBuffer:s->buf_sh_out                        offset:0 atIndex:2];
                [enc setBytes:&uT1 length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            m4_conc_barrier(plain);

            m4_encode_head_and_argmax(eng, s, enc, 1, true, true, s->draft_vocab.prefix,
                                      /*fuse_comb_moe=*/true, /*fuse_comb_moe8=*/false, /*skip_argmax_s2=*/true);
            m4_conc_barrier(plain);

            const bool h1 = m4_head1b_draft(s);
            const bool direct_h1 = (h1 && s->dec_h1_fast > 0 && s->pso_h1_exact_t1_256 != nil && s->pso_mtp_step_prep_h1_256 != nil);
            const bool used_2048_am = h1 || (m4_use_fused_am(s) && s->pso_mv_q40_soa_t1_am != nil && !s->draft_vocab.weights);
            MtpStepPrepArgsHost pa = { (uint32_t)k, (k + 1 < max_drafts) ? 1u : 0u, vocab_rows, total_vocab | (used_2048_am ? 0x80000000u : 0u) };
            [enc setComputePipelineState:(direct_h1 ? s->pso_mtp_step_prep_h1_256 : s->pso_mtp_step_prep)];
            [enc setBuffer:(direct_h1 ? s->h1_pi : (h1 ? s->h1_didx : s->buf_am_idx)) offset:0 atIndex:0];
            [enc setBuffer:s->buf_logits            offset:0 atIndex:1];
            [enc setBuffer:(direct_h1 ? s->h1_pv : (h1 ? s->h1_dval : s->buf_am_val)) offset:0 atIndex:2];
            [enc setBuffer:s->buf_tok_embd_bf16     offset:s->tok_embd_buf_off atIndex:3];
            [enc setBuffer:eng->buf_res_hc          offset:0 atIndex:4];
            [enc setBuffer:eng->buf_small           offset:s_enorm.offset atIndex:5];
            [enc setBuffer:eng->buf_small           offset:s_hnorm.offset atIndex:6];
            [enc setBuffer:eng->buf_mtp_eh_in       offset:0 atIndex:7];
            [enc setBuffer:s->buf_mtp_batch_toks    offset:0 atIndex:8];
            [enc setBuffer:s->buf_mtp_batch_margins offset:0 atIndex:9];
            [enc setBytes:&pa length:sizeof(pa) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++s->mtp_direct_calls;
            if (k + 1 < max_drafts) {
                m4_conc_barrier(plain);
                struct { uint32_t k, n, vocab_rows; float need; } g = { (uint32_t)k, Q4_GATE_SLOTS * 3, vocab_rows, (k + 1 >= 3) ? hi_margin : min_margin };
                [enc setComputePipelineState:s->pso_mtp_gate];
                [enc setBuffer:s->buf_mtp_batch_margins offset:0 atIndex:0];
                [enc setBuffer:s->buf_mtp_batch_toks    offset:0 atIndex:1];
                [enc setBuffer:s->buf_gate_full offset:(size_t)(k + 1) * gate_stride atIndex:2];
                [enc setBuffer:s->buf_gate_cond offset:(size_t)(k + 1) * gate_stride atIndex:3];
                [enc setBytes:&g length:sizeof(g) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((Q4_GATE_SLOTS * 3 + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            gate_bad += ge->bad;
        }
        [plain endEncoding];
        if (gate_bad > 0) {
            fprintf(stderr, "[q4h_m4] GPU chain disabled: %d dispatches not covered\n", gate_bad);
            [cb_verify waitUntilCompleted];
            s->split_cbs.clear();
            const int32_t *am = (const int32_t *)s->buf_am_out.contents;
            for (int i = 0; i < T; ++i) out_tgt_preds[i] = am[i];
            q4h_save_trunk_h(eng, T);
            return finish_cycle_cpu_fallback();
        }

        // Commit cb_accept -> cb_rb || cb_post while GPU is still busy with cb_verify; single wait at end of cb_post!
        [cb_accept commit];
        if (cb_post) [cb_rb commit];   // otherwise the wait below commits it
        q4h_commit_and_wait_fast(eng, cb_post ?: cb_rb, 4500);
        if (cb_rb.status < MTLCommandBufferStatusCompleted) [cb_rb waitUntilCompleted];
        for (auto &part : s->split_cbs) if (part.error) fprintf(stderr, "[q4h_m4] verify command buffer failed: %s\n", part.error.localizedDescription.UTF8String);
        if (cb_verify.error) fprintf(stderr, "[q4h_m4] verify final CB failed: %s\n", cb_verify.error.localizedDescription.UTF8String);
        if (cb_accept.error) fprintf(stderr, "[q4h_m4] chained accept CB failed: %s\n", cb_accept.error.localizedDescription.UTF8String);
        if (cb_rb.error)     fprintf(stderr, "[q4h_m4] chained rb CB failed: %s\n", cb_rb.error.localizedDescription.UTF8String);
        if (cb_post.error)   fprintf(stderr, "[q4h_m4] chained post CB failed: %s\n", cb_post.error.localizedDescription.UTF8String);
        if (g_verify_t0 && T >= 1 && T <= M4_MAX_VERIFY_T && cb_verify.GPUEndTime > g_verify_t0) {
            const double vms = (cb_verify.GPUEndTime - g_verify_t0) * 1e3;
            g_verify_t0 = 0;
            if (vms > 0 && vms < 60) {
                g_verify_ms[T] += vms; ++g_verify_n[T];
                static int vn = 0;
                if (++vn % 40 == 0) {
                    printf("[q4h_m4] verify ms by rows:");
                    for (int t = 1; t <= M4_MAX_VERIFY_T; ++t) if (g_verify_n[t]) printf(" %d=%.2f(%d)", t, g_verify_ms[t] / g_verify_n[t], g_verify_n[t]);
                    printf("\n");
                }
            }
        }
        s->split_cbs.clear();
        m4_collect_pending_gpu_times(s);
        if (cb_verify.GPUEndTime > cb_verify.GPUStartTime) s->stats.ms_trunk_gpu += (cb_verify.GPUEndTime - cb_verify.GPUStartTime) * 1000.0;
        if (cb_post.GPUEndTime > cb_post.GPUStartTime)     s->stats.ms_mtp       += (cb_post.GPUEndTime - cb_post.GPUStartTime) * 1000.0;
    }

    // Both rollback (n_keep < T) and full accept (n_keep == T) leave committed GDN state in wr_ping!
    s->gdn_ping = wr_ping;
    s->verify_nax_rows = 0;

    const VerifyChainOutHost out = *(const VerifyChainOutHost *)s->buf_chain_out.contents;
    *out_n_acc = (int32_t)out.n_acc;
    if ((int)out.n_keep < T) {
        q4h_commit_prefix_seq(eng, (int)out.n_keep);
    }
    if (skip_draft && !kv_has_pos0) {
        // pending_h still holds the row before pos0, and rollback left the trunk rows alone.
        q4h_save_trunk_h(eng, (int)out.n_keep);
        m4_mtp_kv_catchup(eng, s, verify_toks, (int)out.n_keep, pos0, /*use_pending_t0=*/true);
    } else if (track_draft_idx) {
        auto &idx = s->draft_index;
        const uint32_t bonus_pos = (uint32_t)pos0 + out.n_keep;
        idx.pooled_blocks = std::min(idx.pooled_blocks, (uint32_t)(pos0 + 1) / 4u);
        if (!skip_draft && out.stop_draft == 0u) {
            m4_idx_raw_prepare_write(idx.raw, &idx.raw_freed_bytes,
                                     (size_t)bonus_pos * q4_idx_raw::kRowBytes);
            memcpy((float *)idx.raw.contents + (size_t)bonus_pos * 128u,
                   idx.scratch_row.contents, 128u * sizeof(float));
            idx.filled = bonus_pos + 1u;
        } else {
            idx.filled = bonus_pos;
        }
    }
    const int32_t *am = (const int32_t *)s->buf_am_out.contents;
    for (int i = 0; i < T; ++i) out_tgt_preds[i] = am[i];

    // Unconditionally keep eng->pending_h exact on every chained cycle (handles EOG, non-EOG cutoffs, and remaining==1).
    if ((int)out.n_acc >= 0 && (int)out.n_acc < eng->scratch_cap_T) {
        memcpy(eng->pending_h.data(),
               (const float *)s->buf_chain_pend_h.contents,
               Q4_HC_DIM * sizeof(float));
    }
    if (skip_draft) return 0;
    const int32_t *gtoks = (const int32_t *)s->buf_mtp_batch_toks.contents;
    const float   *gmarg = (const float   *)s->buf_mtp_batch_margins.contents;
    n_run = 0;
    if (out.stop_draft == 0u) {
        while (n_run < max_drafts && gtoks[n_run] != -1) ++n_run;
        for (int k = 0; k < n_run; ++k) {
            uint32_t row = (uint32_t)gtoks[k];
            out_drafts[k]  = (row >= vocab_rows) ? eng->tok.eos_id : (int32_t)row;
            out_margins[k] = (row >= vocab_rows) ? 0.0f : gmarg[k];
        }
    }
    (void)t_cyc0;
    return n_run;
}

int q4h_m4_hybrid_decode_step_chained(
        q4h_engine_t *eng,
        const int32_t *verify_toks, int T, int pos0, int max_keep,
        int max_drafts, float min_margin, float hi_margin,
        int32_t *out_n_acc,
        int32_t *out_tgt_preds,
        int32_t *out_drafts,
        float   *out_margins) {
    return m4_decode_step_chained_impl(eng, verify_toks, T, pos0, max_keep, max_drafts, min_margin, hi_margin,
                                       /*skip_draft=*/false, /*kv_has_pos0=*/true,
                                       out_n_acc, out_tgt_preds, out_drafts, out_margins);
}

int q4h_m4_hybrid_decode_step_copied(
        q4h_engine_t *eng,
        const int32_t *verify_toks, int T, int pos0, int max_keep, bool kv_has_pos0,
        int32_t *out_n_acc,
        int32_t *out_tgt_preds) {
    return m4_decode_step_chained_impl(eng, verify_toks, T, pos0, max_keep, 0, 0.0f, 0.0f,
                                       /*skip_draft=*/true, kv_has_pos0,
                                       out_n_acc, out_tgt_preds, nullptr, nullptr);
}

bool q4h_m4_copy_enabled(void) { return m4_context_copy_enabled(); }

int q4h_m4_copy_propose(q4h_engine_t *eng, int32_t last_tok, int32_t head_tok, int max_drafts,
                        int pos0, int32_t *out_drafts, bool *out_was_short) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !m4_context_copy_enabled()) return 0;
    s->copy.sync_from_history(eng->token_history.data(), (int)eng->token_history.size(), last_tok);
    const auto is_eog = [](const void *ctx, int32_t tok) { return static_cast<const q4h_engine_t *>(ctx)->tok.is_eog(tok); };
    return s->copy.propose(max_drafts, out_drafts, out_was_short, head_tok, is_eog, eng, pos0);
}

void q4h_m4_copy_outcome(q4h_engine_t *eng, bool used_copy, bool was_short, int n_drafted, int n_accepted) {
    if (auto *s = (q4_m4_state *)eng->m4_state; s && m4_context_copy_enabled())
        s->copy.record_outcome(used_copy, n_accepted > 0, was_short, n_drafted, n_accepted);
}

void q4h_m4_copy_print_stats(q4h_engine_t *eng) {
    if (auto *s = (q4_m4_state *)eng->m4_state; s && m4_context_copy_enabled()) s->copy.print_stats();
}

static void m4_prepare_draft_vocab(q4h_engine_t *eng, q4_m4_state *s, const char *setting, size_t avail) {
    if (!setting || !s->duo_long || !s->pf_duo_two_pass || avail < (1536ULL << 20)) return;
    const uint32_t prefix = !strcmp(setting, "16384") ? 16384 :
                            !strcmp(setting, "32768") ? 32768 :
                            !strcmp(setting, "73728") ? M4_DRAFT_VOCAB : 0;
    const auto &head = s->lm_head;
    if (!prefix || !s->buf_draft_q40 || !s->pso_mv_q40_soa_t1 || prefix > s->draft_q40_vocab ||
        !s->pso_mv_t1[Q4_TYPE_Q5_K] || !head.valid || head.type != Q4_TYPE_Q5_K ||
        head.K != Q4_D || head.N < M4_FULL_VOCAB || head.buf_idx >= s->dense_bufs.size()) return;
    const double start = CFAbsoluteTimeGetCurrent();
    const auto src = s->dense_bufs[head.buf_idx];
    const size_t stride = q4_row_size(head.type, head.K);
    if (!src.contents || !stride || head.off > src.length ||
        M4_FULL_VOCAB > (src.length - head.off) / stride) return;
    M4DraftVocabulary v;
    const auto forms = getenv("Q4H_DRAFT_FORMS");
    v.select(eng->tok, eng->token_history, prefix, forms && !strcmp(forms, "1"));
    if (v.ids.empty()) return;
    if (const char *recent = getenv("Q4H_DRAFT_RECENT"); recent ? !strcmp(recent, "1") : s->retrieval_drafts)
        v.prepare_recent(eng->tok, eng->token_history);
    if (const char *hint = getenv("Q4H_DRAFT_VERB"))
        v.verb_hint = v.prompt_rows && !strcmp(hint, "1");
    v.weights = [eng->dev newBufferWithLength:v.ids.size() * stride options:MTLResourceStorageModeShared];
    if (!v.weights.contents) return;
    const auto *base = static_cast<const uint8_t *>(src.contents) + head.off;
    auto *dst = static_cast<uint8_t *>(v.weights.contents);
    for (size_t i = 0; i < v.ids.size(); ++i)
        memcpy(dst + i * stride, base + v.ids[i] * stride, stride);
    v.setup_ms = (CFAbsoluteTimeGetCurrent() - start) * 1000;
    s->draft_vocab = std::move(v);
}

void q4h_m4_hybrid_mtp_catchup(
        q4h_engine_t *eng, const int32_t *toks, int T, int pos0,
        bool use_pending_t0, bool from_prefill_step) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || T <= 0) return;
    dispatch_group_t group = nil;
    if (from_prefill_step && s->pf_warm_decode && s->pf_seeded_bytes && s->pf_remaining == 0 && !s->wf_active &&
        !s->pf_borrowed_slru && s->pf_n_bufs == 2 && T > M4_MAX_T &&
        eng->buf_ple_key.length >= size_t(T) * Q4_HC_DIM * sizeof(float)) {
        // The final trunk and head have completed. Keep the full hidden
        // state alive through catch-up and return the other large scratch
        // allocations before touching decode pages.
        s->pf_saved_h = eng->buf_ple_key;
        eng->buf_ple_key = nil;
        // Neither prefetch buffer aliases the independent scratch arena.
        // Reduce scratch first if admission had to wait for headroom.
        const bool deferred = s->pf_tail_seed[0].count || s->pf_tail_seed[1].count;
        if (!deferred) m4_pf_release(s);
        m4_set_scratch_cap(eng, s, M4_MAX_T);
        if (deferred) {
            m4_finish_tail_seed(eng, s);
            m4_pf_release(s);
        }
        m4_log_mem("before_decode_warm");
        if (s->duo_long && s->pf_duo_two_pass && s->ane_shexp_launch && s->ane_shexp_wait &&
            s->ane_sh_in_ptr && s->ane_sh_out_ptr && s->pso_comb_moe_sh_ane_f16) {
            s->shared_schedule.threshold =
                M4RouterSeed::parse_limit(getenv("Q4H_ANE_SHARED_MIN_MISSES"), 6 * Q4_TOP_K);
        }
        if (s->duo_long && s->pf_duo_two_pass && s->decode_window_slots == 1) {
            s->chain_gpu_trunk = m4_want_chain_gpu_trunk(s);
            auto &next = s->next_route;
            next.limit = M4RouterSeed::parse_limit(getenv("Q4H_NEXT_HITS"), M4NextRoute::max_count);
            if (!next.limit && !s->decode_reads && !s->evicted.enabled && !s->staging.data) {
                next.limit = M4RouterSeed::parse_limit(getenv("Q4H_NEXT_MISSES"), M4NextReads::capacity);
                if (next.limit) {
                    auto reads = std::make_unique<M4NextReads>();
                    const int distance = M4RouterSeed::parse_limit(getenv("Q4H_NEXT_DISTANCE"), 2);
                    if (reads->allocate(next.limit, distance == 2 ? 2 : 1)) {
                        if (const int pm = M4RouterSeed::parse_limit(getenv("Q4H_NEXT_PREEMPT"), 2); pm > 0) {
                            auto &pc = *reads->preempt;
                            pc.mode = pm;
                            const char *ck = getenv("Q4H_NEXT_CHUNK_KB");
                            const int chunk_kb = ck ? std::clamp(atoi(ck), 0, 1024) : 128;
                            pc.chunk_bytes = size_t(chunk_kb) * 1024;
                            const char *wk = getenv("Q4H_NEXT_WORKERS");
                            pc.workers = wk ? std::clamp(atoi(wk), 0, 8) : 3;
                            const char *ip = getenv("Q4H_NEXT_IOPOL");
                            pc.iopol = ip ? std::clamp(atoi(ip), 0, 2) : 0;
                        }
                        s->next_reads = std::move(reads);
                    } else next.limit = 0;
                }
            }
            if (next.limit)
                next.logits = [eng->dev newBufferWithLength:Q4_N_EXP * M4_MAX_VERIFY_T * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
            if (!next.logits) s->next_reads.reset();
            if (s->next_reads && next.logits && s->ane_layer_mask == 1 && !s->ane_shexp_launch) {
                const char *vacant = getenv("Q4H_NEXT_VACANT");
                s->next_reads->vacant = s->next_reads->distance() == 1 && vacant && !strcmp(vacant, "1");
                const char *model = getenv("Q4H_NEXT_MODEL");
                const bool fit12 = model && (!strcmp(model, "history12") || !strcmp(model, "wide12"));
                const bool d2 = model && (!strcmp(model, "history_d2") || !strcmp(model, "wide_d2"));
                if (d2 && s->next_reads->distance() != 2) {
                    fprintf(stderr, "[q4h_m4] ERROR dedicated D2 predictor needs two layers of lookahead\n");
                    s->next_reads.reset();
                    next.logits = nil;
                    next.limit = 0;
                } else if (model && (fit12 || d2 || !strcmp(model, "history") || !strcmp(model, "wide"))) {
                    s->next_reads->predictor = std::make_unique<q4_predict::History>();
                    auto &p = *s->next_reads->predictor;
                    p.wide = !strncmp(model, "wide", 4);
                    if (fit12) p.model = &q4_predict::twelve;
                    if (d2) p.model = &q4_predict::distance_two;
                    if (const char *prob = getenv("Q4H_NEXT_PROB")) {
                        const int pct = std::clamp(atoi(prob), 50, 99);
                        if (pct >= 50 && pct <= 99) {
                            const float pf = float(pct) / 100.f;
                            p.custom_cutoff = std::log(pf / (1.f - pf));
                            p.has_custom_cutoff = true;
                        }
                    }
                    if (const auto opt = getenv("Q4H_NEXT_OVERLAP"); opt && !strcmp(opt, "1"))
                        s->next_reads->demand_group = dispatch_group_create();
                    if (const auto opt = getenv("Q4H_DEMAND_FENCE"); opt && !strcmp(opt, "1") &&
                        s->chain_gpu_trunk && s->next_reads->demand_group)
                        s->next_reads->fence.event = [eng->dev newSharedEvent];
                    if (const int mode = M4RouterSeed::parse_limit(getenv("Q4H_HIT_PAGES"), 6);
                        mode && s->chain_gpu_trunk && s->next_reads->demand_group && !s->next_reads->fence.event &&
                        !s->next_reads->vacant && !s->tail_layers)
                        s->next_reads->hit_pages = std::make_unique<M4HitPages>(mode);
                    const char *window = getenv("Q4H_NEXT_WINDOW");
                    if (window && (!strcmp(window, "40") || !strcmp(window, "55")) &&
                        !strcmp(model, "wide") && next.limit == 8 && s->next_reads->distance() == 1 &&
                        s->next_reads->demand_group && !s->tail_layers) {
                        s->next_reads->window.cutoff = atoi(window);
                        if (s->next_reads->window.cutoff == 40) {
                            // Use the original fitted network with the logit
                            // of probability .40 for the relaxed trial only.
                            static const auto relaxed = [] {
                                auto network = q4_predict::original;
                                network.wide_cutoff = std::log(.40f / .60f);
                                return network;
                            }();
                            p.model = &relaxed;
                        }
                    }
                    const int warm = M4RouterSeed::parse_limit(getenv("Q4H_SEED_LOOKAHEAD"), M4NextRoute::max_count);
                    if (warm && !s->next_reads->hit_pages && s->next_reads->distance() == 1 && !s->pf_borrowed_slru &&
                        !eng->all_experts_resident && !s->tail_layers) {
                        s->next_reads->warm = std::make_unique<M4SeedWarm>();
                        s->next_reads->warm->plan.limit = warm;
                    }
                }
            }
        }
        if (s->decode_reads && s->duo_long && s->pf_duo_two_pass &&
            s->pf_seeded_bytes && !s->pf_borrowed_slru && s->decode_window_slots == 1) {
            if (const char *io = getenv("Q4H_METAL_IO"); io && !strcmp(io, "1")) {
                if (s->staging.data || s->evicted.enabled ||
                    !s->expert_io.open(eng->dev, eng->gguf_path))
                    fprintf(stderr, "[q4h_m4] Metal IO unavailable, using pread\n");
            }
        }
        s->first_head_probe = s->profile_vm;
        m4_prime_mtp(eng, s);
        const char *setting = getenv("Q4H_DRAFT_PREFIX");
        if (!setting && s->compact_drafts) setting = "32768";
        if (setting) m4_prepare_draft_vocab(eng, s, setting, m4_avail_memory_bytes());
        if (const char *cap = getenv("Q4H_DECODE_RESIDENCY_MIB"))
            m4_begin_decode_residency(eng->dev, s, atoi(cap), m4_avail_memory_bytes());
        else if (const int hot = M4RouterSeed::parse_limit(getenv("Q4H_HOT_EXPERT_SLOTS"), 128)) {
            const char *layers = getenv("Q4H_HOT_EXPERT_LAYERS");
            m4_begin_decode_residency(eng->dev, s, 512, m4_avail_memory_bytes(), eng, hot,
                                      layers ? M4RouterSeed::parse_limit(layers, 40) : 40);
        }
        group = dispatch_group_create();
        const char *seed = getenv("Q4H_WARM_SEED_SLOTS");
        const int limit = seed ? std::clamp(atoi(seed), 0, 128) : 0;
        const char *attention = getenv("Q4H_WARM_ATTENTION");
        const bool warm_attention = attention && !strcmp(attention, "1") && s->duo_long && s->pf_duo_two_pass;
        dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            m4_profile_head_pages(s, "before_warm");
            double t0 = CFAbsoluteTimeGetCurrent();
            m4_warm_dense_mmap(eng, s);
            printf("[q4h_hybrid_pf] warm dense=%.1f ms\n", (CFAbsoluteTimeGetCurrent() - t0) * 1000.0);
            m4_profile_head_pages(s, "after_warm");
            if (warm_attention) {
                const double start = CFAbsoluteTimeGetCurrent();
                const size_t bytes = m4_warm_attention_pages(s, pos0, T, m4_avail_memory_bytes());
                printf("[q4h_hybrid_pf] warm attention tokens=%lld layers=%d bytes=%zu elapsed=%.2f ms\n",
                       (long long)pos0 + T, bytes ? M4_N_QSA - 1 : 0, bytes,
                       (CFAbsoluteTimeGetCurrent() - start) * 1000);
            }
            if (limit) {
                const double start = CFAbsoluteTimeGetCurrent();
                const size_t size = m4_warm_seed_pages(eng, s, limit);
                printf("[q4h_hybrid_pf] warm seed slots=%d bytes=%zu elapsed=%.2f ms\n",
                       limit, size, (CFAbsoluteTimeGetCurrent() - start) * 1000);
            }
        });
    }
    m4_mtp_kv_catchup(eng, s, toks, T, pos0, use_pending_t0);
    if (group) {
        m4_seed_mtp_tail(eng, s, T, pos0);
        if (s->duo_long && s->pf_duo_two_pass && s->decode_window_slots == 1 &&
            !eng->all_experts_resident && !s->mtp_experts && !s->mtp_load && !s->mtp_seed_slots) {
            s->draft_router.cap = M4RouterSeed::parse_limit(getenv("Q4H_MTP_MISS_CAP"), Q4_TOP_K - 1);
            if (!s->draft_router.cap)
                s->draft_router.drop_pct = M4RouterSeed::parse_limit(getenv("Q4H_MTP_DROP_PCT"), 50);
        }
        double t0 = CFAbsoluteTimeGetCurrent();
        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        printf("[q4h_hybrid_pf] warm join=%.1f ms\n", (CFAbsoluteTimeGetCurrent() - t0) * 1000.0);
        m4_log_mem("after_decode_warm");
    }
}

void q4h_m4_hybrid_set_pending_h_prefill(q4h_engine_t *eng, int step) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || step <= 0) return;
    if (m4_trim39_finish_pending(eng, s, step)) return;
    if (step > M4_MAX_T) {
        memcpy(eng->pending_h.data(),
               (const float *)(s->pf_saved_h ?: eng->buf_ple_key).contents + (size_t)(step - 1) * Q4_HC_DIM,
               Q4_HC_DIM * sizeof(float));
        s->pf_saved_h = nil;
    } else {
        q4h_set_pending_h_from_trunk(eng, step - 1);
    }
}

void q4h_m4_hybrid_copy_logits_f32(q4h_engine_t *eng, int row_idx, float *out_f32) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !out_f32 || row_idx < 0 || row_idx >= M4_MAX_VERIFY_T || !s->buf_logits) return;
    m4_full_logits(eng, s);
    memcpy(out_f32,
           (const float *)s->buf_logits.contents + (size_t)row_idx * M4_FULL_VOCAB,
           (size_t)M4_FULL_VOCAB * sizeof(float));
}

// ============================================================================
// 14. Forge-Style Zero-Copy 2-Tile Cross-Layer Wavefront Prefill
//     (ANE Mixers || GPU MoE + QSA + GPU Layers, ZERO CPU pack/unpack!)
// ============================================================================
static inline void m4_wf_select_slot(q4h_engine_t *eng, q4_m4_state *s, int slot) {
    int sl = slot & 1;
    eng->buf_res_hc  = s->wf_res_hc[sl];
    eng->buf_ple_emb = s->wf_ple_emb[sl];
    eng->buf_ple_val = s->wf_ple_val[sl];
    eng->buf_ple_key = s->wf_ple_key[sl];
    eng->buf_inject  = s->wf_inject[sl];
}

static inline void m4_wf_encode_layer_prefix_nocomb(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, int T) {
    uint32_t uT = (uint32_t)T;
    if (il == 0) {
        const auto &si_val = eng->small_map.at("blk.1.ple_value.weight");
        const auto &si_key = eng->small_map.at("blk.1.ple_key.weight");
        m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, si_val.offset,
                         Q4_D, Q4_D, eng->buf_ple_emb, 0, eng->buf_ple_val, 0, T);
        m4_encode_raw_mm(enc, s, eng->dev, Q4_TYPE_F16, eng->buf_small, si_key.offset,
                         Q4_D, Q4_HC_DIM, eng->buf_ple_emb, 0, eng->buf_ple_key, 0, T);
    }
    if (il == 1) {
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

        PleArgsHost pa = { uT, 0u, 0u };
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
}

static inline void m4_wf_encode_pack_blocks(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int n_blk, const int32_t *blk_lens, const int32_t *blk_strides,
        void *const *blk_cur_ptrs, int base_t_off = 0) {
    if (!s->pso_f32_to_ane_f16 || n_blk <= 0 || !blk_cur_ptrs) return;
    [enc setComputePipelineState:s->pso_f32_to_ane_f16];
    int t_off = base_t_off;
    for (int b = 0; b < n_blk; b++) {
        uint32_t blen = (uint32_t)blk_lens[b];
        uint32_t bstr = (uint32_t)blk_strides[b];
        uint32_t pad  = (blen < 6u && bstr >= 6u) ? 6u : blen;
        size_t dst_bytes = (size_t)Q4_D * (size_t)bstr * sizeof(uint16_t);
        id<MTLBuffer> dst_buf = get_cached_ane_buf(eng, blk_cur_ptrs[b], dst_bytes);
        if (!dst_buf) continue;
        [enc setBuffer:eng->buf_cur_f32 offset:(size_t)t_off * Q4_D * sizeof(float) atIndex:0];
        [enc setBuffer:dst_buf          offset:0 atIndex:1];
        [enc setBytes:&blen length:4 atIndex:2];
        [enc setBytes:&pad  length:4 atIndex:3];
        [enc setBytes:&bstr length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, pad, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        t_off += (int)blen;
    }
}

static inline void m4_wf_encode_comb_ane_blocks(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int n_blk, const int32_t *blk_lens, const int32_t *blk_strides,
        const void *const *blk_out_ptrs, int base_t_off = 0) {
    if (!s->pso_comb_single_ane_f16 || n_blk <= 0 || !blk_out_ptrs) return;
    [enc setComputePipelineState:s->pso_comb_single_ane_f16];
    int t_off = base_t_off;
    for (int b = 0; b < n_blk; b++) {
        uint32_t blen = (uint32_t)blk_lens[b];
        uint32_t bstr = (uint32_t)blk_strides[b];
        size_t src_bytes = (size_t)Q4_D * (size_t)bstr * sizeof(uint16_t);
        id<MTLBuffer> src_buf = get_cached_ane_buf(eng, blk_out_ptrs[b], src_bytes);
        if (!src_buf) continue;
        [enc setBuffer:eng->buf_res_hc offset:(size_t)t_off * Q4_HC_DIM * sizeof(float) atIndex:0];
        [enc setBuffer:src_buf         offset:0 atIndex:1];
        [enc setBuffer:eng->buf_inject offset:(size_t)t_off * Q4_HC * sizeof(float) atIndex:2];
        [enc setBytes:&blen length:4 atIndex:3];
        [enc setBytes:&bstr length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, blen, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        t_off += (int)blen;
    }
}

// Batch the uniform p64/p128 surfaces without changing their CoreAI
// bindings. Only the separately registered buffers may be used indirectly.
// An unsupported layout takes the existing direct-binding path.
static bool m4_batch_gdn_surfaces(
        q4h_engine_t *eng, q4_m4_state *s, id<MTLComputeCommandEncoder> enc,
        int count, int stride, int block, const void *const *ptrs,
        int base_t_off, bool combine) {
    auto pso = combine ? s->pso_combine_ane_blocks : s->pso_pack_ane_blocks;
    constexpr int limit = 128;
    if (!pso || count < 2 || count > limit || (block != 64 && block != 128) ||
        stride < block || stride % 4 || base_t_off < 0 ||
        base_t_off > eng->scratch_cap_T - count * block) return false;
    uint64_t addresses[limit];
    __unsafe_unretained id<MTLResource> resources[limit];
    const size_t bytes = size_t(Q4_D) * stride * sizeof(uint16_t);
    {
        std::lock_guard<std::mutex> lk(eng->surf_buf_mu);
        for (int i = 0; i < count; ++i) {
            auto it = eng->surf_buf_cache.find(ptrs[i]);
            if (it == eng->surf_buf_cache.end() || it->second.length < bytes) return false;
            addresses[i] = it->second.gpuAddress;
            if (!addresses[i] || (addresses[i] & 7)) return false;
            resources[i] = it->second;
        }
        [enc useResources:resources count:count usage:combine ? MTLResourceUsageRead : MTLResourceUsageWrite];
    }
    [enc setComputePipelineState:pso];
    const uint32_t layout[2] = {uint32_t(block), uint32_t(stride)};
    if (combine) {
        [enc setBuffer:eng->buf_res_hc offset:size_t(base_t_off) * Q4_HC_DIM * sizeof(float) atIndex:0];
        [enc setBuffer:eng->buf_inject offset:size_t(base_t_off) * Q4_HC * sizeof(float) atIndex:3];
    } else {
        [enc setBuffer:eng->buf_cur_f32 offset:size_t(base_t_off) * Q4_D * sizeof(float) atIndex:0];
    }
    [enc setBytes:addresses length:count * sizeof(uint64_t) atIndex:1];
    [enc setBytes:layout length:sizeof(layout) atIndex:2];
    if (combine) {
        [enc dispatchThreads:MTLSizeMake(Q4_D, block, count)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    } else {
        [enc dispatchThreads:MTLSizeMake(Q4_D / 4, block / 4, count)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    ++s->pf_surface_batches;
    s->pf_surface_blocks += count;
    return true;
}

static inline void m4_encode_pack_p64_uniform(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int n_p64, int p64_stride, int block_t, void *const *p64_cur_ptrs, int base_t_off) {
    if (!s->pso_f32_to_ane_f16 || n_p64 <= 0 || !p64_cur_ptrs) return;
    if (m4_batch_gdn_surfaces(eng, s, enc, n_p64, p64_stride, block_t,
                              p64_cur_ptrs, base_t_off, false)) return;
    if (block_t <= 0) block_t = 64;
    [enc setComputePipelineState:s->pso_f32_to_ane_f16];
    uint32_t blen = (uint32_t)block_t;
    uint32_t pad  = (uint32_t)block_t;
    uint32_t bstr = (uint32_t)p64_stride;
    size_t dst_bytes = (size_t)Q4_D * (size_t)bstr * sizeof(uint16_t);
    for (int b = 0; b < n_p64; b++) {
        id<MTLBuffer> dst_buf = get_cached_ane_buf(eng, p64_cur_ptrs[b], dst_bytes);
        if (!dst_buf) continue;
        int t_off = base_t_off + b * block_t;
        [enc setBuffer:eng->buf_cur_f32 offset:(size_t)t_off * Q4_D * sizeof(float) atIndex:0];
        [enc setBuffer:dst_buf          offset:0 atIndex:1];
        [enc setBytes:&blen length:4 atIndex:2];
        [enc setBytes:&pad  length:4 atIndex:3];
        [enc setBytes:&bstr length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, pad, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
}

static inline void m4_encode_comb_p64_uniform(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int n_p64, int p64_stride, int block_t, const void *const *p64_out_ptrs, int base_t_off) {
    if (!s->pso_comb_single_ane_f16 || n_p64 <= 0 || !p64_out_ptrs) return;
    if (m4_batch_gdn_surfaces(eng, s, enc, n_p64, p64_stride, block_t,
                              p64_out_ptrs, base_t_off, true)) return;
    if (block_t <= 0) block_t = 64;
    [enc setComputePipelineState:s->pso_comb_single_ane_f16];
    uint32_t blen = (uint32_t)block_t;
    uint32_t bstr = (uint32_t)p64_stride;
    size_t src_bytes = (size_t)Q4_D * (size_t)bstr * sizeof(uint16_t);
    for (int b = 0; b < n_p64; b++) {
        id<MTLBuffer> src_buf = get_cached_ane_buf(eng, p64_out_ptrs[b], src_bytes);
        if (!src_buf) continue;
        int t_off = base_t_off + b * block_t;
        [enc setBuffer:eng->buf_res_hc offset:(size_t)t_off * Q4_HC_DIM * sizeof(float) atIndex:0];
        [enc setBuffer:src_buf         offset:0 atIndex:1];
        [enc setBuffer:eng->buf_inject offset:(size_t)t_off * Q4_HC * sizeof(float) atIndex:2];
        [enc setBytes:&blen length:4 atIndex:3];
        [enc setBytes:&bstr length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, blen, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
}

void q4h_m4_hybrid_ane_pre_zc(
        q4h_engine_t *eng, int il, int T,
        int n_p64, int p64_stride, int block_t, void *const *p64_cur_ptrs) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s) return;
    s->cur_save_gdn_rb = false;
    @autoreleasepool {
        if (s->fused_next_ane_il == il && s->pending_moe_cb) {
            s->fused_next_ane_il = -1;
            s->fused_next_ane_ev = 0;
            if (n_p64 > 0 && p64_cur_ptrs && s->pso_f32_to_ane_f16) {
                id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                m4_encode_pack_p64_uniform(eng, s, enc, n_p64, p64_stride, block_t, p64_cur_ptrs, 0);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.GPUEndTime > cb.GPUStartTime) {
                    s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[9] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                }
            } else {
                [s->pending_moe_cb waitUntilCompleted];
            }
            m4_collect_pending_gpu_times(s);
        } else {
            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            m4_encode_layer_prefix(eng, s, enc, il, T, false, il == 0 && s->ple_prefill);
            if (n_p64 > 0 && p64_cur_ptrs && s->pso_f32_to_ane_f16) {
                m4_encode_pack_p64_uniform(eng, s, enc, n_p64, p64_stride, block_t, p64_cur_ptrs, 0);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.GPUEndTime > cb.GPUStartTime) {
                s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0, s->site_ms[10] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            m4_collect_pending_gpu_times(s);
        }
    }
}

// Encode Metal 4 NAX GPU GDN for a contiguous token slice [slice_off .. slice_off + T_slice)
// Reading buf_cur_f32[slice_off..] and writing buf_attn_out[slice_off..], reading gdn_rec_state[rd_ping] -> wr_ping.
static inline void m4_encode_gpu_gdn_slice(
        q4h_engine_t *eng, q4_m4_state *s,
        id<MTLComputeCommandEncoder> enc,
        int il, int slice_off, int T_slice) {
    if (T_slice <= 0) return;
    const auto &L = s->layers[il];
    if (L.is_qsa || L.gdn_idx < 0 || L.gdn_idx >= M4_N_GDN) return;
    const int g = L.gdn_idx;
    const int rd_ping = s->gdn_ping;
    const int wr_ping = 1 - rd_ping;
    const uint32_t uT = (uint32_t)T_slice;
    const size_t cur_byte_off = (size_t)slice_off * Q4_D * sizeof(float);

    m4_encode_dense_mm(enc, s, eng->dev, L.attn_qkv_gate,  eng->buf_cur_f32, cur_byte_off, s->buf_qkvz, 0, T_slice);
    m4_encode_dense_mm(enc, s, eng->dev, L.ssm_beta_alpha, eng->buf_cur_f32, cur_byte_off, s->buf_ba,   0, T_slice);

    GdnArgsHost ga = { uT, (uint32_t)g, 0u, 0u };
    if (T_slice >= 32 && s->pso_gdn_conv_par && s->pso_gdn_conv_upd) {
        [enc setComputePipelineState:s->pso_gdn_conv_par];
        [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
        [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
        [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
        [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:3];
        [enc setBytes:&ga length:sizeof(ga) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:s->pso_gdn_conv_upd];
        [enc setBuffer:s->buf_qkvz          offset:0 atIndex:0];
        [enc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:1];
        [enc setBytes:&ga length:sizeof(ga) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        [enc setComputePipelineState:s->pso_gdn_conv];
        [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
        [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
        [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
        [enc setBuffer:s->gdn_conv_bak[g]                  offset:0 atIndex:3];
        [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:4];
        [enc setBytes:&ga length:sizeof(ga) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    if ((T_slice >= 32 && s->pso_gdn_chunk16) || (T_slice >= 16 && s->m3u_opt && s->pso_m3u_gdn_c8)) {
        m4_encode_gdn_recur_chunk(s, enc, L, g, rd_ping, wr_ping, ga);
    } else {
        m4_encode_gdn_recur_decode(s, enc, L, g, rd_ping, wr_ping, ga);
    }

    m4_encode_gdn_norm_gate(s, enc, L, uT);

    m4_encode_dense_mm(enc, s, eng->dev, L.ssm_out, s->buf_gdn_out, 0, s->buf_attn_out, cur_byte_off, T_slice);
}

// Both tiled paths arrive with routing complete. Keep expert reads, the
// optional ANE join and the handoff to the next GDN tile identical.
static void m4_run_routed_tile(
        q4h_engine_t *eng, q4_m4_state *s, int il, int tile_idx, int n_tiles,
        int t_off, int T_tile, int T_full, bool early_pf, bool fuse_next_per_tile,
        bool allow_full_fusion, int sh_blocks, int n_p64, int p64_stride,
        int block_t, void *const *next_p64_cur_ptrs) {
    const bool is_first = tile_idx == 0;
    const bool is_last = tile_idx == n_tiles - 1;
    const auto &L = eng->layers[il];
    if (sh_blocks) s->pf_sh_launch(s->pf_sh_ctx, il, sh_blocks);

    const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents + (size_t)t_off * Q4_TOP_K;
    // Tiled GDN logits start at zero while route IDs use the pass offset.
    if (s->pf_router_seed.extra_limit && is_last && !s->layers[il].is_qsa)
        m4_capture_router_seed(eng, s, il, T_tile, r_ids);
    const auto [ng, packed] = m4_group_prefill_routes(eng, s, il, r_ids, T_tile, t_off);

    id<MTLBuffer> slab_buf = nil;
    MoeMmArgsHost mm_args = {};
    if (eng->all_experts_resident) {
        if (eng->mmap_direct_experts && s->mmap_experts[il].buf != nil) {
            const auto &me = s->mmap_experts[il];
            slab_buf = me.buf;
            mm_args = {
                me.off_gate, me.off_up, me.off_down,
                me.stride_gu, me.stride_gu, me.stride_down,
                (uint32_t)T_tile, ng
            };
        } else {
            slab_buf = eng->buf_slru;
            mm_args = {
                (uint64_t)L.slab_byte_off + L.slot_off_gate,
                (uint64_t)L.slab_byte_off + L.slot_off_up,
                (uint64_t)L.slab_byte_off + L.slot_off_down,
                (uint64_t)L.slot_bytes, (uint64_t)L.slot_bytes, (uint64_t)L.slot_bytes,
                (uint32_t)T_tile, ng
            };
        }
    } else {
        const int slot_idx = (s->pf_n_bufs >= 2) ? (il & 1) : 0;
        if (is_first) {
            double wait_ms = 0.0;
            m4_pf_wait(s, il, slot_idx, wait_ms);
            eng->stats.ssd_bytes_read += s->pf_slots[slot_idx].bytes;
            eng->stats.ms_ssd_io += wait_ms;
            s->stats.ms_moe_io   += wait_ms;
            if (early_pf && s->pf_n_bufs >= 2 && il + 1 < 40) {
                m4_pf_start(eng, s, il + 1, (il + 1) & 1);
            }
        }
        M4PrefetchSlot *ps = &s->pf_slots[slot_idx];
        slab_buf = ps->buf;
        mm_args = {
            ps->off_gate, ps->off_up, ps->off_down,
            (uint64_t)L.gate_exp_bytes, (uint64_t)L.up_exp_bytes, (uint64_t)L.down_exp_bytes,
            (uint32_t)T_tile, ng
        };
        if (!early_pf && is_last && s->pf_n_bufs >= 2 && il + 1 < 40) {
            m4_pf_start(eng, s, il + 1, (il + 1) & 1);
        }
    }

    const bool can_next_ane = ((il + 1) >= 2 && (il + 1) < 40 &&
                               ((s->ane_layer_mask & (1ULL << (il + 1))) != 0));
    const bool do_per_tile  = (fuse_next_per_tile && can_next_ane &&
                               tile_idx >= 0 && tile_idx < q4_m4_state::M4_IOS_MAX_TILES);
    const bool fuse_pf_ane  = (allow_full_fusion && !do_per_tile && is_last && can_next_ane);
    s->fused_next_ane_il = -1;
    s->fused_next_ane_ev = 0;

    const bool use_amx_sh = (!sh_blocks && m4_can_amx_shexp(s, il, T_tile));
    if (use_amx_sh) m4_amx_shexp_launch(eng, s, il, T_tile, t_off);
    id<MTLCommandBuffer> moe_cb = q4h_new_cb(eng->queue);
    id<MTLComputeCommandEncoder> menc = [moe_cb computeCommandEncoder];
    if (!sh_blocks && !use_amx_sh) m4_encode_shexp(eng, s, menc, il, T_tile, t_off);
    m4_encode_moe_mm_slice(eng, s, menc, il, T_tile, slab_buf, mm_args, 0, ng, true, t_off, packed);
    if (use_amx_sh) {
        [menc endEncoding];
        [moe_cb commit];
        s->pf_routed_cb = moe_cb;
        m4_amx_shexp_wait(s);
        moe_cb = q4h_new_cb(eng->queue);
        menc = [moe_cb computeCommandEncoder];
    } else if (sh_blocks) {
        // Submit all routed work before waiting for the independent ANE
        // stream. The following buffer consumes both outputs in queue order.
        [menc endEncoding];
        [moe_cb commit];
        s->pf_routed_cb = moe_cb;
        const bool ready = s->pf_sh_wait(s->pf_sh_ctx);
        moe_cb = q4h_new_cb(eng->queue);
        menc = [moe_cb computeCommandEncoder];
        if (ready) {
            m4_unpack_pf_sh(s, menc, sh_blocks, t_off, T_tile);
            ++s->pf_sh_tiles;
            s->pf_sh_blocks += sh_blocks;
            s->pf_sh_rows += T_tile;
        } else {
            // Never consume stale ANE output on a failed launch.
            s->pf_sh_count = 0;
            m4_encode_shexp(eng, s, menc, il, T_tile, t_off);
        }
    }
    if (do_per_tile) {
        m4_encode_hc_mix(eng, s, menc, il + 1, false, T_tile, t_off, /*combine_moe=*/true);
        if (n_p64 > 0 && next_p64_cur_ptrs && s->pso_f32_to_ane_f16) {
            m4_encode_pack_p64_uniform(eng, s, menc, n_p64, p64_stride, block_t, next_p64_cur_ptrs, t_off);
        }
    } else if (fuse_pf_ane) {
        m4_encode_hc_mix(eng, s, menc, il + 1, false, T_full, 0, /*combine_moe=*/true);
        s->fused_next_ane_il = il + 1;
        s->fused_next_ane_ev = 0;
    }
    [menc endEncoding];
    if (!eng->all_experts_resident && is_last && s->pf_n_bufs == 1 && il + 1 < 40) {
        m4_pf_prepare_and_dispatch(eng, s, il + 1, 0, moe_cb);
    }
    [moe_cb commit];
    if (is_last) m4_seed_decode_cache(eng, s, il, r_ids, T_tile);
    if (do_per_tile) {
        s->ios_next_tile_cb[(il + 1) & 1][tile_idx] = moe_cb;
    }
    s->pending_shexp_cb = nil;
    s->pending_moe_cb   = moe_cb;
}

void q4h_m4_hybrid_gpu_moe_tile_zc(
        q4h_engine_t *eng, int il, int tile_idx, int n_tiles,
        int t_off, int T_tile, int T_full,
        bool early_pf, int n_p64, int p64_stride, int block_t,
        void *const *next_p64_cur_ptrs) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || T_tile <= 0) return;
    @autoreleasepool {
        // A QSA layer has already computed the router for the entire pass.
        // Queue packing behind the previous tile's readback. Its completion
        // also protects the route buffers before the CPU repopulates them.
        int sh_blocks = 0;
        if (s->pf_sh_qsa && s->layers[il].is_qsa && m4_can_pack_pf_sh(s, T_tile)) {
            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            sh_blocks = m4_pack_pf_sh(eng, s, enc, t_off, T_tile);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) sh_blocks = 0;
            if (cb.GPUEndTime > cb.GPUStartTime)
                s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[11] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            m4_collect_pending_gpu_times(s);
        } else if (tile_idx && s->pending_moe_cb) {
            [s->pending_moe_cb waitUntilCompleted];
            m4_collect_pending_gpu_times(s);
        }
        m4_run_routed_tile(eng, s, il, tile_idx, n_tiles, t_off, T_tile, T_full,
                           early_pf, true, false, sh_blocks,
                           n_p64, p64_stride, block_t, next_p64_cur_ptrs);
    }
}

void q4h_m4_hybrid_ane_post_tile_zc(
        q4h_engine_t *eng, int il, int tile_idx, int n_tiles,
        int t_off, int T_tile, int T_full,
        bool early_pf, bool fuse_next_per_tile,
        bool run_gpu_gdn_tail,
        int n_p64, int p64_stride, int block_t,
        const void *const *p64_out_ptrs,
        void *const *next_p64_cur_ptrs) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || T_tile <= 0) return;
    if (il == 0) m4_join_ple(s);
    if (block_t <= 0) block_t = 64;
    @autoreleasepool {
        uint32_t uTh = (uint32_t)T_tile;
        size_t res_off = (size_t)t_off * Q4_HC_DIM * sizeof(float);
        size_t d_off   = (size_t)t_off * Q4_D      * sizeof(float);
        size_t inj_off = (size_t)t_off * Q4_HC     * sizeof(float);

        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        int ane_t  = (n_p64 > 0 && p64_out_ptrs && s->pso_comb_single_ane_f16) ? (n_p64 * block_t) : 0;
        int tail_t = T_tile - ane_t;
        if (run_gpu_gdn_tail && tail_t > 0) {
            m4_encode_gpu_gdn_slice(eng, s, enc, il, t_off + ane_t, tail_t);
        }
        if (ane_t > 0) {
            m4_encode_comb_p64_uniform(eng, s, enc, n_p64, p64_stride, block_t, p64_out_ptrs, t_off);
            if (tail_t > 0) {
                int tail_off = t_off + ane_t;
                uint32_t uTail = (uint32_t)tail_t;
                [enc setComputePipelineState:s->pso_comb_single];
                [enc setBuffer:eng->buf_res_hc offset:(size_t)tail_off * Q4_HC_DIM * sizeof(float) atIndex:0];
                [enc setBuffer:s->buf_attn_out offset:(size_t)tail_off * Q4_D      * sizeof(float) atIndex:1];
                [enc setBuffer:eng->buf_inject offset:(size_t)tail_off * Q4_HC     * sizeof(float) atIndex:2];
                [enc setBytes:&uTail length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(Q4_D, uTail, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        } else {
            [enc setComputePipelineState:s->pso_comb_single];
            [enc setBuffer:eng->buf_res_hc offset:res_off atIndex:0];
            [enc setBuffer:s->buf_attn_out offset:d_off   atIndex:1];
            [enc setBuffer:eng->buf_inject offset:inj_off atIndex:2];
            [enc setBytes:&uTh length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(Q4_D, uTh, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        m4_encode_hc_mix(eng, s, enc, il, true, T_tile, t_off);
        m4_encode_router(eng, enc, il, T_tile, t_off);
        const int sh_blocks = m4_pack_pf_sh(eng, s, enc, t_off, T_tile);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[12] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        m4_collect_pending_gpu_times(s);
        m4_run_routed_tile(eng, s, il, tile_idx, n_tiles, t_off, T_tile, T_full,
                           early_pf, fuse_next_per_tile, true, sh_blocks,
                           n_p64, p64_stride, block_t, next_p64_cur_ptrs);
    }
}

static void m4_wf_run_moe_and_comb(
        q4h_engine_t *eng, q4_m4_state *s,
        int il, int T,
        int fuse_next_ane_il, int next_n_blk,
        const int32_t *next_blk_lens, const int32_t *next_blk_strides,
        void *const *next_blk_cur_ptrs) {
    uint32_t uT = (uint32_t)T;
    if (eng->all_experts_resident && T >= 32) {
        const auto &L = eng->layers[il];
        const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents;
        uint16_t exp_cnt[Q4_N_EXP] = {};
        const int n_pairs = T * Q4_TOP_K;
        for (int i = 0; i < n_pairs; i++) exp_cnt[r_ids[i]]++;

        int32_t  *act_slots = (int32_t  *)eng->buf_moe_grp_slots.contents;
        uint32_t *pair_offs = (uint32_t *)eng->buf_moe_grp_offs.contents;
        uint32_t *pair_tk   = (uint32_t *)eng->buf_moe_grp_tk.contents;
        uint32_t cur_off[Q4_N_EXP];
        uint32_t ng = 0, running = 0;
        for (int e = 0; e < Q4_N_EXP; e++) {
            uint32_t c = exp_cnt[e];
            if (c == 0) continue;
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
        pair_offs[ng] = running;
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < Q4_TOP_K; k++) {
                int e = r_ids[t * Q4_TOP_K + k];
                pair_tk[cur_off[e]++] = (uint32_t)((t << 3) | k);
            }
        }
        id<MTLBuffer> wf_slab_buf = eng->buf_slru;
        MoeMmArgsHost mm_args = {
            (uint64_t)L.slab_byte_off + L.slot_off_gate,
            (uint64_t)L.slab_byte_off + L.slot_off_up,
            (uint64_t)L.slab_byte_off + L.slot_off_down,
            (uint64_t)L.slot_bytes, (uint64_t)L.slot_bytes, (uint64_t)L.slot_bytes,
            uT, ng
        };
        if (eng->mmap_direct_experts && s->mmap_experts[il].buf != nil) {
            const auto &me = s->mmap_experts[il];
            wf_slab_buf = me.buf;
            mm_args = {
                me.off_gate, me.off_up, me.off_down,
                me.stride_gu, me.stride_gu, me.stride_down,
                uT, ng
            };
        }
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_encode_shexp(eng, s, enc, il, T, 0);
        m4_encode_moe_mm_slice(eng, s, enc, il, T, wf_slab_buf, mm_args, 0, ng, true, 0);
        [enc setComputePipelineState:s->pso_comb_moe_sh];
        [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
        [enc setBuffer:s->buf_sh_out    offset:0 atIndex:2];
        [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        if (fuse_next_ane_il >= 0) {
            m4_wf_encode_layer_prefix_nocomb(eng, s, enc, fuse_next_ane_il, T);
            m4_wf_encode_pack_blocks(eng, s, enc, next_n_blk, next_blk_lens, next_blk_strides, next_blk_cur_ptrs);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_moe_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[13] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
    } else {
        m4_run_ffn_shexp_and_moe_async(eng, s, il, T, false, false);
        if (s->pending_moe_cb) { [s->pending_moe_cb waitUntilCompleted]; }
        m4_collect_pending_gpu_times(s);
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:s->pso_comb_moe_sh];
        [enc setBuffer:eng->buf_res_hc  offset:0 atIndex:0];
        [enc setBuffer:eng->buf_moe_out offset:0 atIndex:1];
        [enc setBuffer:s->buf_sh_out    offset:0 atIndex:2];
        [enc setBuffer:eng->buf_inject  offset:0 atIndex:3];
        [enc setBytes:&uT length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        if (fuse_next_ane_il >= 0) {
            m4_wf_encode_layer_prefix_nocomb(eng, s, enc, fuse_next_ane_il, T);
            m4_wf_encode_pack_blocks(eng, s, enc, next_n_blk, next_blk_lens, next_blk_strides, next_blk_cur_ptrs);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[14] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
    }
}

static void m4_wf_run_gpu_layers_range(
        q4h_engine_t *eng, q4_m4_state *s,
        int il_start, int il_end, int T, int pos0,
        int next_ane_il, int next_n_blk,
        const int32_t *next_blk_lens, const int32_t *next_blk_strides,
        void *const *next_blk_cur_ptrs) {
    uint32_t uT = (uint32_t)T;
    for (int il = il_start; il < il_end; il++) {
        @autoreleasepool {
        const auto &L = s->layers[il];
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_wf_encode_layer_prefix_nocomb(eng, s, enc, il, T);

        if (!L.is_qsa) {
            int g = L.gdn_idx;
            int rd_ping = s->wf_gdn_ping[g];
            int wr_ping = 1 - rd_ping;
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_qkv_gate,  eng->buf_cur_f32, 0, s->buf_qkvz, 0, T);
            m4_encode_dense_mm(enc, s, eng->dev, L.ssm_beta_alpha, eng->buf_cur_f32, 0, s->buf_ba,   0, T);

            GdnArgsHost ga = { uT, (uint32_t)g, 0u, 0u };
            if (T >= 32 && s->pso_gdn_conv_par && s->pso_gdn_conv_upd) {
                [enc setComputePipelineState:s->pso_gdn_conv_par];
                [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(8192, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:s->pso_gdn_conv_upd];
                [enc setBuffer:s->buf_qkvz          offset:0 atIndex:0];
                [enc setBuffer:s->gdn_conv_state[g] offset:0 atIndex:1];
                [enc setBytes:&ga length:sizeof(ga) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc setComputePipelineState:s->pso_gdn_conv];
                [enc setBuffer:s->buf_qkvz                         offset:0 atIndex:0];
                [enc setBuffer:s->dense_bufs[L.ssm_conv1d.buf_idx] offset:L.ssm_conv1d.off atIndex:1];
                [enc setBuffer:s->gdn_conv_state[g]                offset:0 atIndex:2];
                [enc setBuffer:s->gdn_conv_bak[g]                  offset:0 atIndex:3];
                [enc setBuffer:s->buf_conv_out                     offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(8192 / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            if ((T >= 32 && s->pso_gdn_chunk16) || (T >= 16 && s->m3u_opt && s->pso_m3u_gdn_c8)) {
                m4_encode_gdn_recur_chunk(s, enc, L, g, rd_ping, wr_ping, ga);
            } else {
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
            }

            m4_encode_gdn_norm_gate(s, enc, L, uT);

            m4_encode_dense_mm(enc, s, eng->dev, L.ssm_out, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
            s->wf_gdn_ping[g] = wr_ping;
        } else {
            int q = L.qsa_idx;
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_q, eng->buf_cur_f32, 0, s->buf_q_full, 0, T);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_k, eng->buf_cur_f32, 0, s->buf_k_in,   0, T);
            m4_encode_dense_mm(enc, s, eng->dev, L.attn_v, eng->buf_cur_f32, 0, s->buf_v_in,   0, T);

            QsaFullArgsHost qa = { (uint32_t)pos0, uT, (uint32_t)s->max_ctx };
            q4h_ensure_mrope_buf(eng, (int)(qa.pos_start + qa.T + 16));
            uint32_t q_prep_y = (T >= 16 && s->has_nax) ? ((uT + 7u) & ~7u) : uT;
            [enc setComputePipelineState:s->pso_qsa_prep_q];
            [enc setBuffer:s->buf_q_full                        offset:0 atIndex:0];
            [enc setBuffer:s->dense_bufs[L.attn_q_norm.buf_idx] offset:L.attn_q_norm.off atIndex:1];
            [enc setBuffer:s->buf_q_fp16                        offset:0 atIndex:2];
            [enc setBuffer:s->buf_q_gate                        offset:0 atIndex:3];
            [enc setBytes:&qa length:sizeof(qa) atIndex:4];
            [enc setBuffer:eng->buf_mrope_pos                   offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(16, q_prep_y, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            m4_encode_qsa_prep_kv(eng, s, enc, L, q, qa);
            m4_attend_qsa(eng, s, enc, q, qa);
            m4_encode_dense_mm_cb(cb, enc, s, eng->dev, L.attn_output, s->buf_gdn_out, 0, s->buf_attn_out, 0, T);
        }

        [enc setComputePipelineState:s->pso_comb_single];
        [enc setBuffer:eng->buf_res_hc offset:0 atIndex:0];
        [enc setBuffer:s->buf_attn_out offset:0 atIndex:1];
        [enc setBuffer:eng->buf_inject offset:0 atIndex:2];
        [enc setBytes:&uT length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        m4_encode_hc_mix(eng, s, enc, il, true, T);
        m4_encode_router(eng, enc, il, T);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[15] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }

        int fuse_il = (il == il_end - 1 && next_ane_il == il_end) ? next_ane_il : -1;
        m4_wf_run_moe_and_comb(eng, s, il, T, fuse_il, next_n_blk, next_blk_lens, next_blk_strides, next_blk_cur_ptrs);
        }
    }
}

bool q4h_m4_wf_begin(q4h_engine_t *eng, int tile_cap) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || tile_cap <= 0) return false;
    int cap = std::max(M4_MAX_T, (tile_cap + 63) & ~63);
    @autoreleasepool {
        m4_amx_shexp_wait(s); if (s->pending_moe_cb)   { [s->pending_moe_cb waitUntilCompleted];   s->pending_moe_cb = nil; }
        if (s->pending_shexp_cb) { [s->pending_shexp_cb waitUntilCompleted]; s->pending_shexp_cb = nil; }
        for (int p = 0; p < 2; p++) {
            for (int k = 0; k < q4_m4_state::M4_IOS_MAX_TILES; k++) s->ios_next_tile_cb[p][k] = nil;
        }
        m4_set_scratch_cap(eng, s, cap);
        s->wf_saved_res_hc  = eng->buf_res_hc;
        s->wf_saved_ple_emb = eng->buf_ple_emb;
        s->wf_saved_ple_val = eng->buf_ple_val;
        s->wf_saved_ple_key = eng->buf_ple_key;
        s->wf_saved_inject  = eng->buf_inject;
        for (int sl = 0; sl < 2; sl++) {
            s->wf_res_hc[sl]  = [eng->dev newBufferWithLength:(size_t)cap * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
            s->wf_ple_emb[sl] = [eng->dev newBufferWithLength:(size_t)cap * Q4_D      * sizeof(float) options:MTLResourceStorageModeShared];
            s->wf_ple_val[sl] = [eng->dev newBufferWithLength:(size_t)cap * Q4_D      * sizeof(float) options:MTLResourceStorageModeShared];
            s->wf_ple_key[sl] = [eng->dev newBufferWithLength:(size_t)cap * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
            s->wf_inject[sl]  = [eng->dev newBufferWithLength:(size_t)cap * Q4_HC     * sizeof(float) options:MTLResourceStorageModeShared];
            if (!s->wf_res_hc[sl] || !s->wf_ple_emb[sl] || !s->wf_ple_val[sl] || !s->wf_ple_key[sl] || !s->wf_inject[sl]) {
                return false;
            }
        }
        for (int g = 0; g < M4_N_GDN; g++) s->wf_gdn_ping[g] = s->gdn_ping;
        s->wf_tile_cap = cap;
        s->wf_active   = true;
    }
    return true;
}

void q4h_m4_wf_end(q4h_engine_t *eng, int n_tiles_processed) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !s->wf_active) return;
    @autoreleasepool {
        eng->buf_res_hc  = s->wf_saved_res_hc;
        eng->buf_ple_emb = s->wf_saved_ple_emb;
        eng->buf_ple_val = s->wf_saved_ple_val;
        eng->buf_ple_key = s->wf_saved_ple_key;
        eng->buf_inject  = s->wf_saved_inject;
        s->wf_saved_res_hc = nil; s->wf_saved_ple_emb = nil;
        s->wf_saved_ple_val = nil; s->wf_saved_ple_key = nil; s->wf_saved_inject = nil;
        for (int sl = 0; sl < 2; sl++) {
            m4_purge_and_nil(s->wf_res_hc[sl],  true);
            m4_purge_and_nil(s->wf_ple_emb[sl], true);
            m4_purge_and_nil(s->wf_ple_val[sl], true);
            m4_purge_and_nil(s->wf_ple_key[sl], true);
            m4_purge_and_nil(s->wf_inject[sl],  true);
        }
        s->gdn_ping = (s->gdn_ping + n_tiles_processed) & 1;
        s->wf_active = false;
        s->wf_tile_cap = 0;
        if (s->scratch_cap_T > M4_MAX_T && !(s->m3u_opt && eng->all_experts_resident))
            m4_set_scratch_cap(eng, s, M4_MAX_T);
    }
}

void q4h_m4_wf_tile_embed(q4h_engine_t *eng, int slot, const int32_t *tokens, int T_tile) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !s->wf_active || T_tile <= 0) return;
    m4_wf_select_slot(eng, s, slot);
    q4h_embed_and_ple_gather(eng, tokens, T_tile);
}

void q4h_m4_wf_gpu_ane_pre_blocks(
        q4h_engine_t *eng, int slot, int il, int T_tile,
        int n_blk, const int32_t *blk_lens, const int32_t *blk_strides,
        void *const *blk_cur_ptrs) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !s->wf_active || T_tile <= 0) return;
    @autoreleasepool {
        m4_wf_select_slot(eng, s, slot);
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_wf_encode_layer_prefix_nocomb(eng, s, enc, il, T_tile);
        m4_wf_encode_pack_blocks(eng, s, enc, n_blk, blk_lens, blk_strides, blk_cur_ptrs);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[16] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
    }
}

void q4h_m4_wf_gpu_ane_post_blocks(
        q4h_engine_t *eng, int slot, int il, int T_tile,
        int n_blk, const int32_t *blk_lens, const int32_t *blk_strides,
        const void *const *blk_out_ptrs,
        int next_gpu_end, int pos_tile,
        int next_ane_il, int next_n_blk,
        const int32_t *next_blk_lens, const int32_t *next_blk_strides,
        void *const *next_blk_cur_ptrs) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !s->wf_active || T_tile <= 0) return;
    @autoreleasepool {
        m4_wf_select_slot(eng, s, slot);
        id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m4_wf_encode_comb_ane_blocks(eng, s, enc, n_blk, blk_lens, blk_strides, blk_out_ptrs);
        m4_encode_hc_mix(eng, s, enc, il, true, T_tile);
        m4_encode_router(eng, enc, il, T_tile);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.GPUEndTime > cb.GPUStartTime) {
            s->stats.ms_trunk_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; s->site_ms[17] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }

        const bool has_gpu_run = (next_gpu_end > il + 1);
        int fuse_il = (!has_gpu_run && next_ane_il == il + 1) ? next_ane_il : -1;
        m4_wf_run_moe_and_comb(eng, s, il, T_tile, fuse_il, next_n_blk, next_blk_lens, next_blk_strides, next_blk_cur_ptrs);

        if (has_gpu_run) {
            m4_wf_run_gpu_layers_range(eng, s, il + 1, next_gpu_end, T_tile, pos_tile,
                                       next_ane_il, next_n_blk, next_blk_lens, next_blk_strides, next_blk_cur_ptrs);
        }
    }
}

void q4h_m4_wf_gpu_run_layers(
        q4h_engine_t *eng, int slot, int il_start, int il_end,
        int T_tile, int pos_tile,
        int next_ane_il, int next_n_blk,
        const int32_t *next_blk_lens, const int32_t *next_blk_strides,
        void *const *next_blk_cur_ptrs) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !s->wf_active || T_tile <= 0) return;
    m4_wf_select_slot(eng, s, slot);
    m4_wf_run_gpu_layers_range(eng, s, il_start, il_end, T_tile, pos_tile,
                               next_ane_il, next_n_blk, next_blk_lens, next_blk_strides, next_blk_cur_ptrs);
}

void q4h_m4_wf_qsa_attend_blocks(
        q4h_engine_t *eng, int qsa_slot, int pos_tile, int n_blk,
        const int32_t *blk_lens,
        const void *const *q_ptrs, int q_s0, int q_s1,
        const void *const *k_ptrs, int k_s0, int k_s1,
        const void *const *v_ptrs, int v_s0, int v_s1,
        const void *const *iq_ptrs, int iq_s0, int iq_s1,
        const void *const *ik_ptrs, int ik_s0,
        void *const *ao_ptrs, int ao_s1) {
    int t_off = 0;
    for (int b = 0; b < n_blk; b++) {
        int blen = blk_lens[b];
        q4h_qsa_attend_async(
            eng, qsa_slot, pos_tile + t_off, blen,
            q_ptrs[b], q_s0, q_s1,
            k_ptrs[b], k_s0, k_s1,
            v_ptrs[b], v_s0, v_s1,
            iq_ptrs[b], iq_s0, iq_s1,
            ik_ptrs[b], ik_s0,
            ao_ptrs[b], ao_s1);
        t_off += blen;
    }
    q4h_qsa_attend_wait(eng);
}

void q4h_m4_wf_tile_finish(
        q4h_engine_t *eng, int slot, int T_tile,
        bool need_logits, bool save_for_mtp, int32_t *out_tok) {
    auto *s = (q4_m4_state *)eng->m4_state;
    if (!s || !s->wf_active || T_tile <= 0) return;
    @autoreleasepool {
        m4_wf_select_slot(eng, s, slot);
        if (need_logits) {
            id<MTLCommandBuffer> cb = q4h_new_cb(eng->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            m4_encode_head_and_argmax(eng, s, enc, T_tile, true, false, M4_FULL_VOCAB);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.GPUEndTime > cb.GPUStartTime) {
                s->stats.ms_head += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            if (out_tok) *out_tok = ((const int32_t *)s->buf_am_out.contents)[0];
        }
        if (save_for_mtp) {
            if (T_tile > M4_MAX_T) {
                const size_t total_b = (size_t)T_tile * Q4_HC_DIM * sizeof(float);
                uint8_t *dst_p = (uint8_t *)eng->buf_ple_key.contents;
                const uint8_t *src_p = (const uint8_t *)eng->buf_res_hc.contents;
                dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t w) {
                    size_t b0 = (w * total_b) / 8;
                    size_t b1 = ((w + 1) * total_b) / 8;
                    memcpy(dst_p + b0, src_p + b0, b1 - b0);
                });
            } else {
                q4h_save_trunk_h(eng, T_tile);
            }
        }
    }
}

} // extern "C"
