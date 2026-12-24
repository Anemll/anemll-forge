#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>

#include "qwen4_hybrid_engine.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

static constexpr int Q4_D       = 2048;
static constexpr int Q4_HC      = 4;
static constexpr int Q4_HC_DIM  = 8192;
static constexpr int Q4_HC_LR   = 256;
static constexpr int Q4_N_EXP   = 256;
static constexpr int Q4_TOP_K   = 8;
static constexpr int Q4_FF      = 512;
static constexpr int Q4_N_LAYER = 41;
static constexpr int Q4_MAX_T   = 128;
static constexpr float Q4_EPS   = 1e-6f;

// Per-layer exact-size slab layout (zero wasted padding! avg 961 KiB/expert vs 1344 KiB fixed -> +40% more cached experts!)
// Plus dedicated blk.40 MTP Q4_K pool (112 slots = 189 MiB, exact ClassLRU)
static constexpr size_t MTP_SLOT_OFF_GATE = 0;
static constexpr size_t MTP_SLOT_OFF_UP   = 589824;
static constexpr size_t MTP_SLOT_OFF_DOWN = 1179648;
static constexpr size_t MTP_SLOT_BYTES    = 1769472;
static constexpr int    MTP_SLRU_SLOTS    = 112;

struct gguf_tensor_info {
    std::vector<int64_t> dims;
    ggml_type            type = GGML_TYPE_F32;
    uint64_t             file_off = 0;
};

struct small_tensor_info {
    size_t offset = 0;
    size_t scale_offset = 0;
    size_t nbytes = 0;
    int    dtype = 0; // 0=f32, 1=f16, 2=q8
};

struct layer_exp_info {
    ggml_type gate_type = GGML_TYPE_IQ2_S;
    ggml_type up_type   = GGML_TYPE_IQ2_S;
    ggml_type down_type = GGML_TYPE_IQ2_S;
    uint64_t  gate_off = 0, up_off = 0, down_off = 0;
    size_t    gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
    // Exact per-layer slab offsets inside contiguous slru_mem (256-byte aligned sub-tensors, zero wasted padding!)
    size_t    slot_off_gate = 0, slot_off_up = 0, slot_off_down = 0, slot_bytes = 0;
    size_t    slab_byte_off = 0;
};

// Exact per-layer ClassLRU (mirrors llama-moe-cache.cpp: CRF with half-life=128 tokens, 8 frequency classes, O(1) flat arrays!)
struct layer_class_lru {
    static constexpr int   N_CLASS = 8;
    static constexpr float CRF_HALF_LIFE = 128.0f;

    int      n_slots = 0;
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

    void begin_batch(int T, const int32_t *r_ids) {
        clock += T;
        pin_gen++;
        for (int i = 0; i < T * Q4_TOP_K; i++) pinned[r_ids[i]] = pin_gen;
    }

    int acquire(int e, bool &was_hit) {
        // Decay CRF & increment frequency
        if (last_use[e] >= 0) {
            float dt = (float)(clock - last_use[e]);
            if (dt > 0.0f) crf[e] *= exp2f(-dt / CRF_HALF_LIFE);
        }
        crf[e] += 1.0f;
        last_use[e] = clock;
        int cls = crf_to_class(crf[e]);

        int s = slot_of[e];
        if (s >= 0) {
            was_hit = true;
            unlink(s);
            push_tail(cls, s);
            return s;
        }
        was_hit = false;
        if (n_filled < n_slots) {
            s = n_filled++;
        } else {
            // Exact ClassLRU victim selection: pick unpinned head with max (age / 2^class)
            int best_s = -1;
            float best_score = -1.0f;
            for (int c = 0; c < N_CLASS; c++) {
                int cand = head[c];
                while (cand >= 0 && pinned[key_of[cand]] == pin_gen) cand = next[cand];
                if (cand < 0) continue;
                int ke = key_of[cand];
                float age = (float)std::max<int64_t>(1, clock - last_use[ke]);
                float score = age / (float)(1 << c);
                if (score > best_score) {
                    best_score = score;
                    best_s = cand;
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

struct q4h_engine {
    // Metal
    id<MTLDevice>               dev = nil;
    id<MTLCommandQueue>         queue = nil;
    id<MTLComputePipelineState> pso_hc_mix_q8 = nil;
    id<MTLComputePipelineState> pso_hc_mix_f16 = nil;
    id<MTLComputePipelineState> pso_hc_combine = nil;
    id<MTLComputePipelineState> pso_router = nil;
    id<MTLBuffer>               buf_small = nil;
    id<MTLBuffer>               buf_res_hc = nil;   // [Q4_MAX_T, 4, 2048] f32
    id<MTLBuffer>               buf_cur_f32 = nil;  // [Q4_MAX_T, 2048] f32
    id<MTLBuffer>               buf_inject = nil;   // [Q4_MAX_T, 4] f32
    id<MTLBuffer>               buf_r_ids = nil;    // [Q4_MAX_T, 8] i32
    id<MTLBuffer>               buf_r_wts = nil;    // [Q4_MAX_T, 8] f32
    id<MTLBuffer>               buf_hc_scratch = nil; // [Q4_MAX_T, 8192] f32 (xn) + [Q4_MAX_T, 260] f32 (lo)
    id<MTLBuffer>               buf_mtp_eh_in = nil;  // [4, 4096] f32
    std::unordered_map<const void *, id<MTLBuffer>> surf_buf_cache;

    // Small weights mmap
    int    small_fd = -1;
    void  *small_mmap = nullptr;
    size_t small_size = 0;
    std::unordered_map<std::string, small_tensor_info> small_map;

    // GGUF & PLE file descriptors (F_NOCACHE)
    int gguf_fd = -1;
    int ple_fd  = -1;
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
    std::vector<float>    ple_emb_cur;      // [Q4_MAX_T * 2048]
    std::vector<float>    ple_conv_hist;    // [9 * 8192] (dil=3, kern=4 -> hist=9)
    size_t                snap_tok_hist_len = 0;
    std::vector<float>    snap_ple_padded;  // [(9 + 4) * 8192] exact causal rollback for T <= 4

    // Dec 7 MTP3 hidden states (post-blk.39 trunk h & post-blk.40 mtp h)
    std::vector<float>    saved_trunk_h;    // [4 * 8192]
    std::vector<float>    pending_h;        // [8192]
    std::vector<float>    saved_mtp_h;      // [8192]

    // Tokenizer (vocab_only llama_model)
    llama_model       *vocab_model = nullptr;
    const llama_vocab *vocab = nullptr;

    // ggml-metal backend + zero-copy per-layer exact-slab ClassLRU expert cache
    ggml_backend_t        mtl_backend = nullptr;
    ggml_backend_dev_t    mtl_dev = nullptr;
    void                 *slru_mem = nullptr;
    size_t                slru_bytes = 0;
    int                   slru_slots_per_layer = 0;
    ggml_backend_buffer_t slru_buf = nullptr;
    layer_class_lru       layer_lru[Q4_N_LAYER];

    // Dedicated blk.40 MTP Q4_K ClassLRU slab (112 slots = 189 MiB, zero-copy in ggml-metal)
    void                 *mtp_slru_mem = nullptr;
    size_t                mtp_slru_bytes = 0;
    ggml_backend_buffer_t mtp_slru_buf = nullptr;

    // Persistent ggml scratch for 1-layer fused ggml_mul_mat_id MoE graph
    ggml_gallocr_t        moe_allocr = nullptr;
    std::vector<uint8_t>  moe_ctx_buf;
    ggml_context         *moe_ctx = nullptr;
    ggml_cgraph          *moe_gf = nullptr;
    ggml_tensor          *moe_out_tensor = nullptr; // [2048, 8, T] F32
    ggml_backend_buffer_t moe_io_buf = nullptr;
    void                 *moe_io_mem = nullptr;
    size_t                moe_io_bytes = 0;
    std::vector<float>    moe_out_host;             // [Q4_MAX_T * Q4_TOP_K * Q4_D]

    q4h_stats_t stats = {};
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
    // Read up to 16 MiB header (covers full tokenizer vocab + metadata + all tensor headers)
    std::vector<uint8_t> hdr(16 * 1024 * 1024);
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
        rt.info.type = (ggml_type)r.read<uint32_t>();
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
    }
    return true;
}

// ---------------- Metal 4 shaders for mHC + Router ----------------
static NSString *const kHybridMetalSource = @R"(
#include <metal_stdlib>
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
    uint t   = tgid.y;
    if (row >= N_OUT || t >= T) return;
    device const float4 *x4 = (device const float4 *)(xn + t * 8192);
    device const char4  *w4 = (device const char4  *)(w_di_q8 + row * 8192);
    float acc = 0.0f;
    for (uint k = lane; k < 2048; k += 32) {
        acc += dot(float4(w4[k]), x4[k]);
    }
    acc = simd_sum(acc) * w_di_sc[row] * 0.25f; // * (1 / HC)
    if (lane == 0) {
        if (row < 256) {
            lo_out[t * 256 + row] = acc / (1.0f + exp(-acc)); // silu(lo)
        } else {
            inj_out[t * 4 + (row - 256)] = acc;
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
    uint d = tgid.x; // 0..2047
    uint t = tgid.y; // 0..T-1
    if (d >= 2048 || t >= T) return;
    device const float4 *l4 = (device const float4 *)(lo + t * 256);
    float mixed = 0.0f;
    for (uint h = 0; h < 4; h++) {
        uint row = h * 2048 + d;
        device const char4 *w4 = (device const char4 *)(w_up_q8 + row * 256);
        float g = 0.0f;
        for (uint k = lane; k < 64; k += 32) {
            g += dot(float4(w4[k]), l4[k]);
        }
        g = simd_sum(g) * w_up_sc[row];
        if (lane == 0) {
            float sig = 1.0f / (1.0f + exp(-g));
            mixed += xn[(t * 4 + h) * 2048 + d] * sig;
        }
    }
    if (lane == 0) {
        mixed *= 0.25f;
        ane_cur[d * T_stride + t] = half(mixed);
        cur_f32[t * 2048 + d]     = mixed;
    }
}

// Dec 7 MTP eh_proj: res_hc[0, c, d] = sum_{k=0..4095} W_eh[d, k] * eh_in[c, k] (2048 x 4096 FP16, ~0.15 ms!)
kernel void mtp_eh_proj_f16_kernel(
        device const float *eh_in    [[buffer(0)]], // [4, 4096]
        device const half  *w_eh     [[buffer(1)]], // [2048, 4096]
        device float       *res_hc   [[buffer(2)]], // [4, 2048]
        uint2 tgid                   [[threadgroup_position_in_grid]],
        uint  lane                   [[thread_index_in_simdgroup]]) {
    uint d = tgid.x; // 0..2047
    if (d >= 2048) return;
    device const half4 *w4 = (device const half4 *)(w_eh + d * 4096);
    device const float4 *x0 = (device const float4 *)(eh_in + 0 * 4096);
    device const float4 *x1 = (device const float4 *)(eh_in + 1 * 4096);
    device const float4 *x2 = (device const float4 *)(eh_in + 2 * 4096);
    device const float4 *x3 = (device const float4 *)(eh_in + 3 * 4096);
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
        res_hc[0 * 2048 + d] = a0;
        res_hc[1 * 2048 + d] = a1;
        res_hc[2 * 2048 + d] = a2;
        res_hc[3 * 2048 + d] = a3;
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

// Exact Router: ffn_gate_inp [256, 2048] F32 @ cur_f32 [T, 2048] -> softmax -> top-8 -> renorm
kernel void router_top8_kernel(
        device const float *cur_f32  [[buffer(0)]], // [T, 2048]
        device const float *w_router [[buffer(1)]], // [256, 2048]
        device int         *out_ids  [[buffer(2)]], // [T, 8]
        device float       *out_wts  [[buffer(3)]], // [T, 8]
        constant uint      &T        [[buffer(4)]],
        uint  tg_t                   [[threadgroup_position_in_grid]],
        uint  tid                    [[thread_index_in_threadgroup]]) {
    if (tg_t >= T) return;
    // 256 threads in threadgroup: thread tid computes logit for expert tid (0..255)!
    device const float *x = cur_f32 + tg_t * 2048;
    device const float *w = w_router + tid * 2048;
    float acc = 0.0f;
    for (uint k = 0; k < 2048; k += 4) {
        acc += w[k + 0] * x[k + 0] + w[k + 1] * x[k + 1] + w[k + 2] * x[k + 2] + w[k + 3] * x[k + 3];
    }
    threadgroup float logits[256];
    logits[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float mx = logits[0];
        for (int e = 1; e < 256; e++) mx = max(mx, logits[e]);
        float sum = 0.0f;
        for (int e = 0; e < 256; e++) {
            logits[e] = exp(logits[e] - mx);
            sum += logits[e];
        }
        float inv_s = 1.0f / sum;
        for (int e = 0; e < 256; e++) logits[e] *= inv_s;

        // Top-8 selection (exact deterministic tie-break by smaller index)
        int   best_i[8];
        float best_v[8];
        for (int r = 0; r < 8; r++) { best_i[r] = -1; best_v[r] = -1.0f; }
        for (int e = 0; e < 256; e++) {
            float v = logits[e];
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
            out_ids[tg_t * 8 + r] = best_i[r];
            out_wts[tg_t * 8 + r] = best_v[r] * inv_top;
        }
    }
}
)";

// Extra pipeline pointers stored cleanly via static map or fields -> let's hold in a small helper struct!
struct extra_psos {
    id<MTLComputePipelineState> pso_norm = nil;
    id<MTLComputePipelineState> pso_down_q8 = nil;
    id<MTLComputePipelineState> pso_up_q8 = nil;
    id<MTLComputePipelineState> pso_down_f16 = nil;
    id<MTLComputePipelineState> pso_up_f16 = nil;
    id<MTLComputePipelineState> pso_mtp_eh = nil;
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

static void q4h_quiet_log(enum ggml_log_level level, const char *text, void *user_data) {
    (void)level; (void)text; (void)user_data;
}

static id<MTLBuffer> get_cached_ane_buf(q4h_engine *eng, const void *ptr, size_t min_bytes) {
    auto it = eng->surf_buf_cache.find(ptr);
    if (it != eng->surf_buf_cache.end()) return it->second;
    size_t aligned = (min_bytes + 16383ULL) & ~16383ULL;
    id<MTLBuffer> b = [eng->dev newBufferWithBytesNoCopy:(void *)ptr length:aligned options:MTLResourceStorageModeShared deallocator:nil];
    if (b) eng->surf_buf_cache[ptr] = b;
    return b;
}

extern "C" {

q4h_engine_t *q4h_init(
        const char *gguf_path,
        const char *ple_path,
        const char *small_bin_path,
        const char *manifest_json_path,
        int         moe_cache_mib) {
    auto *eng = new q4h_engine();
    llama_log_set(q4h_quiet_log, nullptr);
    ggml_log_set(q4h_quiet_log, nullptr);

    // 1. Open GGUF & PLE files with F_NOCACHE
    eng->gguf_fd = ::open(gguf_path, O_RDONLY);
    eng->ple_fd  = ::open(ple_path, O_RDONLY);
    if (eng->gguf_fd < 0 || eng->ple_fd < 0) {
        fprintf(stderr, "[q4h] FATAL: open gguf=%d ple=%d failed\n", eng->gguf_fd, eng->ple_fd);
        q4h_free(eng);
        return nullptr;
    }
    ::fcntl(eng->gguf_fd, F_NOCACHE, 1);
    ::fcntl(eng->gguf_fd, F_RDAHEAD, 0);
    ::fcntl(eng->ple_fd,  F_NOCACHE, 1);
    ::fcntl(eng->ple_fd,  F_RDAHEAD, 0);

    std::unordered_map<std::string, gguf_tensor_info> gmap, pmap;
    if (!parse_gguf_header(eng->gguf_fd, gmap, eng) || !parse_gguf_header(eng->ple_fd, pmap, nullptr)) {
        fprintf(stderr, "[q4h] FATAL: parse_gguf_header failed\n");
        q4h_free(eng);
        return nullptr;
    }
    eng->tok_embd_info = gmap.at("token_embd.weight");
    eng->ple_embd_info = pmap.at("per_layer_token_embd.weight");
    for (int il = 0; il < Q4_N_LAYER; il++) {
        char kbuf[64];
        snprintf(kbuf, sizeof(kbuf), "blk.%d.ffn_gate_exps.weight", il);
        auto &tg = gmap.at(kbuf);
        snprintf(kbuf, sizeof(kbuf), "blk.%d.ffn_up_exps.weight", il);
        auto &tu = gmap.at(kbuf);
        snprintf(kbuf, sizeof(kbuf), "blk.%d.ffn_down_exps.weight", il);
        auto &td = gmap.at(kbuf);
        auto &L = eng->layers[il];
        L.gate_type = tg.type; L.gate_off = tg.file_off; L.gate_exp_bytes = ggml_row_size(tg.type, Q4_D) * Q4_FF;
        L.up_type   = tu.type; L.up_off   = tu.file_off; L.up_exp_bytes   = ggml_row_size(tu.type, Q4_D) * Q4_FF;
        L.down_type = td.type; L.down_off = td.file_off; L.down_exp_bytes = ggml_row_size(td.type, Q4_FF) * Q4_D;
    }

    // 2. Load vocab_only llama_model for bit-exact tokenization
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    const char *splits[2] = { gguf_path, ple_path };
    eng->vocab_model = llama_model_load_from_splits(splits, 2, mparams);
    if (!eng->vocab_model) {
        fprintf(stderr, "[q4h] FATAL: vocab_only llama_model_load_from_file failed\n");
        q4h_free(eng);
        return nullptr;
    }
    eng->vocab = llama_model_get_vocab(eng->vocab_model);

    // 3. Parse small_weights_manifest.json & mmap small_weights.bin zero-copy
    NSData *jdata = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:manifest_json_path]];
    NSDictionary *jdict = jdata ? [NSJSONSerialization JSONObjectWithData:jdata options:0 error:nil] : nil;
    if (!jdict) {
        fprintf(stderr, "[q4h] FATAL: manifest JSON load failed: %s\n", manifest_json_path);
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
        si.dtype = [dt isEqualToString:@"q8"] ? 2 : ([dt isEqualToString:@"f16"] ? 1 : 0);
        eng->small_map[key.UTF8String] = si;
    }

    eng->small_fd = ::open(small_bin_path, O_RDONLY);
    struct stat st{};
    if (eng->small_fd < 0 || ::fstat(eng->small_fd, &st) != 0) {
        fprintf(stderr, "[q4h] FATAL: open small_weights.bin failed\n");
        q4h_free(eng);
        return nullptr;
    }
    eng->small_size = (size_t)st.st_size;
    size_t small_aligned = (eng->small_size + 16383) & ~16383ULL;
    eng->small_mmap = ::mmap(nullptr, eng->small_size, PROT_READ, MAP_PRIVATE, eng->small_fd, 0);
    if (eng->small_mmap == MAP_FAILED) {
        eng->small_mmap = nullptr;
        fprintf(stderr, "[q4h] FATAL: mmap small_weights.bin failed\n");
        q4h_free(eng);
        return nullptr;
    }

    // 4. Metal 4 device, shaders & buffers
    eng->dev = MTLCreateSystemDefaultDevice();
    eng->queue = [eng->dev newCommandQueue];
    NSError *err = nil;
    id<MTLLibrary> lib = [eng->dev newLibraryWithSource:kHybridMetalSource options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "[q4h] FATAL: Metal shader compile failed: %s\n", err.localizedDescription.UTF8String);
        q4h_free(eng);
        return nullptr;
    }
    extra_psos ep;
    ep.pso_norm     = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_norm_and_down_q8"] error:&err];
    ep.pso_down_q8  = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_down_q8_kernel"] error:&err];
    ep.pso_up_q8    = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_up_and_mix_q8_kernel"] error:&err];
    ep.pso_down_f16 = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_down_f16_kernel"] error:&err];
    ep.pso_up_f16   = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_up_and_mix_f16_kernel"] error:&err];
    ep.pso_mtp_eh   = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mtp_eh_proj_f16_kernel"] error:&err];
    g_extra_psos[eng] = ep;
    eng->pso_hc_combine = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hc_combine_kernel"] error:&err];
    eng->pso_router     = [eng->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"router_top8_kernel"] error:&err];

    // Wrap small_weights.bin zero-copy into Metal (fallback to shared copy if file tail isn't page-aligned)
    eng->buf_small = [eng->dev newBufferWithBytesNoCopy:eng->small_mmap length:small_aligned options:MTLResourceStorageModeShared deallocator:nil];
    if (!eng->buf_small) {
        eng->buf_small = [eng->dev newBufferWithBytes:eng->small_mmap length:eng->small_size options:MTLResourceStorageModeShared];
    }
    eng->buf_res_hc     = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_HC_DIM * sizeof(float) options:MTLResourceStorageModeShared];
    eng->buf_cur_f32    = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_D * sizeof(float)      options:MTLResourceStorageModeShared];
    eng->buf_inject     = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_HC * sizeof(float)     options:MTLResourceStorageModeShared];
    eng->buf_r_ids      = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_TOP_K * sizeof(int32_t) options:MTLResourceStorageModeShared];
    eng->buf_r_wts      = [eng->dev newBufferWithLength:Q4_MAX_T * Q4_TOP_K * sizeof(float)   options:MTLResourceStorageModeShared];
    eng->buf_hc_scratch = [eng->dev newBufferWithLength:Q4_MAX_T * (Q4_HC_DIM + 260) * sizeof(float) options:MTLResourceStorageModeShared];
    eng->buf_mtp_eh_in  = [eng->dev newBufferWithLength:Q4_HC * (2 * Q4_D) * sizeof(float)   options:MTLResourceStorageModeShared];

    eng->ple_emb_cur.resize(Q4_MAX_T * Q4_D, 0.0f);
    eng->ple_conv_hist.resize(9 * Q4_HC_DIM, 0.0f);
    eng->snap_ple_padded.resize(13 * Q4_HC_DIM, 0.0f);
    eng->saved_trunk_h.resize(4 * Q4_HC_DIM, 0.0f);
    eng->pending_h.resize(Q4_HC_DIM, 0.0f);
    eng->saved_mtp_h.resize(Q4_HC_DIM, 0.0f);

    // 5. Initialize ggml-metal backend + zero-copy per-layer exact-slab ClassLRU cache
    eng->mtl_backend = ggml_backend_metal_init();
    if (!eng->mtl_backend) {
        fprintf(stderr, "[q4h] FATAL: ggml_backend_metal_init failed\n");
        q4h_free(eng);
        return nullptr;
    }
    eng->mtl_dev = ggml_backend_get_device(eng->mtl_backend);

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
    int slots_per_layer = std::max(32, std::min(Q4_N_EXP, (int)((size_t)moe_cache_mib * 1024ULL * 1024ULL / sum_1slot_all40)));
    eng->slru_slots_per_layer = slots_per_layer;
    size_t cur_slab_off = 0;
    for (int il = 0; il < 40; il++) {
        auto &L = eng->layers[il];
        L.slab_byte_off = cur_slab_off;
        cur_slab_off += (size_t)slots_per_layer * L.slot_bytes;
        cur_slab_off = (cur_slab_off + 255ULL) & ~255ULL;
        eng->layer_lru[il].init(slots_per_layer);
    }
    eng->slru_bytes = (cur_slab_off + 16383ULL) & ~16383ULL;
    if (::posix_memalign(&eng->slru_mem, 16384, eng->slru_bytes) != 0 || !eng->slru_mem) {
        fprintf(stderr, "[q4h] FATAL: posix_memalign SLRU (%zu B) failed\n", eng->slru_bytes);
        q4h_free(eng);
        return nullptr;
    }
    eng->slru_buf = ggml_backend_dev_buffer_from_host_ptr(eng->mtl_dev, eng->slru_mem, eng->slru_bytes, eng->slru_bytes);
    if (!eng->slru_buf) {
        fprintf(stderr, "[q4h] FATAL: ggml_backend_dev_buffer_from_host_ptr(SLRU) failed\n");
        q4h_free(eng);
        return nullptr;
    }

    // Dedicated blk.40 MTP Q4_K ClassLRU cache (112 slots = 189 MiB zero-copy)
    eng->layers[40].slot_off_gate = MTP_SLOT_OFF_GATE;
    eng->layers[40].slot_off_up   = MTP_SLOT_OFF_UP;
    eng->layers[40].slot_off_down = MTP_SLOT_OFF_DOWN;
    eng->layers[40].slot_bytes    = MTP_SLOT_BYTES;
    eng->layers[40].slab_byte_off = 0;
    eng->mtp_slru_bytes = ((size_t)MTP_SLRU_SLOTS * MTP_SLOT_BYTES + 16383ULL) & ~16383ULL;
    if (::posix_memalign(&eng->mtp_slru_mem, 16384, eng->mtp_slru_bytes) != 0 || !eng->mtp_slru_mem) {
        fprintf(stderr, "[q4h] FATAL: posix_memalign MTP SLRU (%zu B) failed\n", eng->mtp_slru_bytes);
        q4h_free(eng);
        return nullptr;
    }
    eng->mtp_slru_buf = ggml_backend_dev_buffer_from_host_ptr(eng->mtl_dev, eng->mtp_slru_mem, eng->mtp_slru_bytes, eng->mtp_slru_bytes);
    if (!eng->mtp_slru_buf) {
        fprintf(stderr, "[q4h] FATAL: ggml_backend_dev_buffer_from_host_ptr(MTP SLRU) failed\n");
        q4h_free(eng);
        return nullptr;
    }
    eng->layer_lru[40].init(MTP_SLRU_SLOTS);
    eng->moe_out_host.resize(Q4_MAX_T * Q4_TOP_K * Q4_D);

    // Persistent IO buffer for X_u inputs to ggml-metal MoE graph (Q4_MAX_T * Q4_TOP_K * Q4_D * 4 = 8 MiB)
    eng->moe_io_bytes = (Q4_MAX_T * Q4_TOP_K * Q4_D * sizeof(float) + 16383ULL) & ~16383ULL;
    ::posix_memalign(&eng->moe_io_mem, 16384, eng->moe_io_bytes);
    eng->moe_io_buf = ggml_backend_dev_buffer_from_host_ptr(eng->mtl_dev, eng->moe_io_mem, eng->moe_io_bytes, eng->moe_io_bytes);
    eng->moe_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(eng->mtl_backend));
    eng->moe_ctx_buf.resize(8 * 1024 * 1024);

    printf("[ANEMLL-FORGE Qwen4] Initialized Hybrid Engine: ClassLRU=%d/layer (%d total, %.1f MiB exact-slab) + %d MTP-Q4K (%.1f MiB) | small=%.1f MiB | PLE=%u heads\n",
           slots_per_layer, slots_per_layer * 40, eng->slru_bytes / (1024.0 * 1024.0),
           MTP_SLRU_SLOTS, eng->mtp_slru_bytes / (1024.0 * 1024.0),
           eng->small_size / (1024.0 * 1024.0), eng->ple_n_heads);
    fflush(stdout);
    return eng;
}

void q4h_free(q4h_engine_t *eng) {
    if (!eng) return;
    g_extra_psos.erase(eng);
    if (eng->moe_ctx) { ggml_free(eng->moe_ctx); eng->moe_ctx = nullptr; }
    if (eng->moe_allocr) ggml_gallocr_free(eng->moe_allocr);
    if (eng->moe_io_buf) ggml_backend_buffer_free(eng->moe_io_buf);
    if (eng->moe_io_mem) ::free(eng->moe_io_mem);
    if (eng->mtp_slru_buf) ggml_backend_buffer_free(eng->mtp_slru_buf);
    if (eng->mtp_slru_mem) ::free(eng->mtp_slru_mem);
    if (eng->slru_buf) ggml_backend_buffer_free(eng->slru_buf);
    if (eng->slru_mem) ::free(eng->slru_mem);
    if (eng->mtl_backend) ggml_backend_free(eng->mtl_backend);
    if (eng->vocab_model) llama_model_free(eng->vocab_model);
    if (eng->small_mmap) ::munmap(eng->small_mmap, eng->small_size);
    if (eng->small_fd >= 0) ::close(eng->small_fd);
    if (eng->gguf_fd >= 0) ::close(eng->gguf_fd);
    if (eng->ple_fd >= 0) ::close(eng->ple_fd);
    delete eng;
}

void q4h_reset(q4h_engine_t *eng) {
    eng->token_history.clear();
    std::fill(eng->ple_conv_hist.begin(), eng->ple_conv_hist.end(), 0.0f);
    std::fill(eng->snap_ple_padded.begin(), eng->snap_ple_padded.end(), 0.0f);
    std::fill(eng->saved_trunk_h.begin(), eng->saved_trunk_h.end(), 0.0f);
    std::fill(eng->pending_h.begin(), eng->pending_h.end(), 0.0f);
    std::fill(eng->saved_mtp_h.begin(), eng->saved_mtp_h.end(), 0.0f);
    eng->snap_tok_hist_len = 0;
}

void q4h_reset_stats(q4h_engine_t *eng) {
    eng->stats = {};
}

void q4h_get_stats(const q4h_engine_t *eng, q4h_stats_t *out) {
    *out = eng->stats;
}

int q4h_tokenize(q4h_engine_t *eng, const char *text, int32_t *out_toks, int max_toks) {
    return llama_tokenize(eng->vocab, text, (int32_t)strlen(text), out_toks, max_toks, false, true);
}

int q4h_detokenize_token(q4h_engine_t *eng, int32_t tok, char *buf, int buf_cap) {
    int n = llama_token_to_piece(eng->vocab, tok, buf, buf_cap - 1, 0, true);
    if (n < 0) n = 0;
    if (n < buf_cap) buf[n] = '\0';
    return n;
}

bool q4h_is_eog(q4h_engine_t *eng, int32_t tok) {
    return llama_vocab_is_eog(eng->vocab, tok);
}

void q4h_embed_and_ple_gather(q4h_engine_t *eng, const int32_t *tokens, int T) {
    double t0 = CFAbsoluteTimeGetCurrent();
    float *res_hc = (float *)eng->buf_res_hc.contents;
    uint16_t raw_bf16[Q4_D];

    // 1. Token embeddings (BF16 pread -> broadcast to 4 HC streams)
    size_t prev_len = eng->token_history.size();
    for (int t = 0; t < T; t++) {
        eng->token_history.push_back(tokens[t]);
        off_t off = (off_t)(eng->tok_embd_info.file_off + (uint64_t)tokens[t] * Q4_D * 2);
        ::pread(eng->gguf_fd, raw_bf16, Q4_D * 2, off);
        for (int h = 0; h < Q4_HC; h++) {
            float *dst = res_hc + (t * Q4_HC + h) * Q4_D;
            for (int d = 0; d < Q4_D; d++) dst[d] = bf16_to_f32(raw_bf16[d]);
        }
    }

    // 2. Exact PLE 16-head n-gram hash + 8T F_NOCACHE pread + exact ggml IQ4_NL dequant!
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

    const size_t row_bytes = ggml_row_size(eng->ple_embd_info.type, eng->ple_head_dim); // 72 B for IQ4_NL (128 vals)
    const auto *traits = ggml_get_type_traits(eng->ple_embd_info.type);
    const int total_rows = T * n_heads;
    const int n_thr = std::min(8, total_rows);
    int ple_fd = eng->ple_fd;
    uint64_t ple_off = eng->ple_embd_info.file_off;
    uint32_t ple_hdim = eng->ple_head_dim;
    const int32_t *rids = row_ids.data();
    float *ple_dst = eng->ple_emb_cur.data();
    dispatch_apply((size_t)n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t w) {
        uint8_t raw[256];
        for (int r = (int)w; r < total_rows; r += n_thr) {
            off_t off = (off_t)(ple_off + (uint64_t)rids[r] * row_bytes);
            ::pread(ple_fd, raw, row_bytes, off);
            traits->to_float(raw, ple_dst + (size_t)r * ple_hdim, ple_hdim);
        }
    });
    eng->stats.ssd_bytes_read += (uint64_t)total_rows * row_bytes;
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_embed_ple += ms;
    eng->stats.ms_ple_pread += ms;
}

void q4h_apply_ple_blk1(q4h_engine_t *eng, int T) {
    // Exact qwen4exp.cpp build_ple (runs ONCE on blk.1)
    double t0 = CFAbsoluteTimeGetCurrent();
    const uint8_t *sb = (const uint8_t *)eng->small_mmap;
    const auto &si_key   = eng->small_map.at("blk.1.ple_key.weight");       // [8192, 2048] f16
    const auto &si_val   = eng->small_map.at("blk.1.ple_value.weight");     // [2048, 2048] f16
    const auto &si_nk    = eng->small_map.at("blk.1.ple_norm_key.weight");  // [8192] f32
    const auto &si_nq    = eng->small_map.at("blk.1.ple_norm_query.weight");// [8192] f32
    const auto &si_nc    = eng->small_map.at("blk.1.ple_norm_conv.weight"); // [8192] f32
    const auto &si_conv  = eng->small_map.at("blk.1.ple_conv1d.weight");    // [8192, 4] f16

    const __fp16 *w_key  = (const __fp16 *)(sb + si_key.offset);
    const __fp16 *w_val  = (const __fp16 *)(sb + si_val.offset);
    const float  *w_nk   = (const float  *)(sb + si_nk.offset);
    const float  *w_nq   = (const float  *)(sb + si_nq.offset);
    const float  *w_nc   = (const float  *)(sb + si_nc.offset);
    const __fp16 *w_conv = (const __fp16 *)(sb + si_conv.offset);

    float *res_hc = (float *)eng->buf_res_hc.contents;
    std::vector<float> gated(T * Q4_HC_DIM, 0.0f);
    std::vector<float> normed(T * Q4_HC_DIM, 0.0f);

    // Parallelize ple_key (8192x2048) + ple_value (2048x2048) across 6 threads even at T=1! (12.7 ms -> ~1.5 ms!)
    for (int t = 0; t < T; t++) {
        const float *emb = eng->ple_emb_cur.data() + t * Q4_D;
        const float *hid = res_hc + t * Q4_HC_DIM;
        float val[Q4_D];
        float key[Q4_HC_DIM];
        const int n_thr = 6;
        float *val_p = val;
        float *key_p = key;
        dispatch_apply((size_t)n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t w) {
            for (int r = (int)w; r < Q4_D; r += n_thr) {
                const __fp16 *wr = w_val + (size_t)r * Q4_D;
                float acc = 0.0f;
                for (int k = 0; k < Q4_D; k += 4) {
                    acc += (float)wr[k] * emb[k] + (float)wr[k+1] * emb[k+1]
                         + (float)wr[k+2] * emb[k+2] + (float)wr[k+3] * emb[k+3];
                }
                val_p[r] = acc;
            }
            for (int r = (int)w; r < Q4_HC_DIM; r += n_thr) {
                const __fp16 *wr = w_key + (size_t)r * Q4_D;
                float acc = 0.0f;
                for (int k = 0; k < Q4_D; k += 4) {
                    acc += (float)wr[k] * emb[k] + (float)wr[k+1] * emb[k+1]
                         + (float)wr[k+2] * emb[k+2] + (float)wr[k+3] * emb[k+3];
                }
                key_p[r] = acc;
            }
        });

        const float inv_sqrt_d = 1.0f / sqrtf((float)Q4_D);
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
            for (int d = 0; d < Q4_D; d++) {
                float gv = val[d] * g;
                gated[t * Q4_HC_DIM + off + d] = gv;
                ssg += gv * gv;
            }
            float ig = 1.0f / sqrtf(ssg / Q4_D + Q4_EPS);
            for (int d = 0; d < Q4_D; d++) {
                normed[t * Q4_HC_DIM + off + d] = gated[t * Q4_HC_DIM + off + d] * ig * w_nc[off + d];
            }
        }
    }

    // Dilated depthwise causal conv1d (kern=4, dil=3 -> hist=9):
    // out[c, t] = sum_{k=0..3} w[c, k] * padded[c, t + k * 3]
    const int hist = 9;
    std::vector<float> padded((hist + T) * Q4_HC_DIM);
    memcpy(padded.data(), eng->ple_conv_hist.data(), hist * Q4_HC_DIM * sizeof(float));
    memcpy(padded.data() + hist * Q4_HC_DIM, normed.data(), T * Q4_HC_DIM * sizeof(float));
    if (T <= 4) {
        memcpy(eng->snap_ple_padded.data(), padded.data(), (hist + T) * Q4_HC_DIM * sizeof(float));
    }
    // Update persistent conv history with last 9 columns
    memcpy(eng->ple_conv_hist.data(), padded.data() + T * Q4_HC_DIM, hist * Q4_HC_DIM * sizeof(float));

    for (int t = 0; t < T; t++) {
        float *hid = res_hc + t * Q4_HC_DIM;
        const float *gt = gated.data() + t * Q4_HC_DIM;
        for (int c = 0; c < Q4_HC_DIM; c++) {
            const __fp16 *wc = w_conv + (size_t)c * 4;
            float acc = (float)wc[0] * padded[(t + 0) * Q4_HC_DIM + c]
                      + (float)wc[1] * padded[(t + 3) * Q4_HC_DIM + c]
                      + (float)wc[2] * padded[(t + 6) * Q4_HC_DIM + c]
                      + (float)wc[3] * padded[(t + 9) * Q4_HC_DIM + c];
            float co = acc / (1.0f + expf(-acc)); // silu
            hid[c] += gt[c] + co;
        }
    }
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_embed_ple += ms;
    eng->stats.ms_ple_blk1_cpu += ms;
}

void q4h_hc_mix_to_ane(q4h_engine_t *eng, int il, bool is_ffn, int T, int ane_T_stride, void *ane_cur_fp16) {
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

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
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

    // 2. Down + Inject (260 rows x 8192 q8)
    [enc setComputePipelineState:ep.pso_down_q8];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
    [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
    [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
    [enc setBytes:&uT length:4 atIndex:5];
    [enc setBytes:&uNOut length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(260, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    // 3. Up (8192 x 256 q8) + Sigmoid gate + Mean -> ANE IOSurface (zero-copy!) + cur_f32
    [enc setComputePipelineState:ep.pso_up_q8];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
    [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
    [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
    [enc setBuffer:bufAne          offset:0 atIndex:4];
    [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
    [enc setBytes:&uT length:4 atIndex:6];
    [enc setBytes:&uStride length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (fallback) memcpy(ane_cur_fp16, bufAne.contents, ane_bytes);
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
    eng->stats.ms_hc += ms;
    eng->stats.ms_hc_attn += ms;
    if (cb.GPUEndTime > cb.GPUStartTime) eng->stats.ms_hc_gpu_exec += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

void q4h_post_attn_and_route(
        q4h_engine_t *eng, int il, int T,
        int ane_out_stride, const void *ane_attn_out_fp16,
        int ane_cur_stride, void *ane_ffn_cur_fp16) {
    // FUSED 1-CommandBuffer pass: hc_combine(attn_out) -> ffn hc_mix -> router_top8!
    double t0 = CFAbsoluteTimeGetCurrent();
    char kn[64], kd[64], ku[64], kr[64];
    snprintf(kn, sizeof(kn), "blk.%d.hc_ffn_norm.weight", il);
    snprintf(kd, sizeof(kd), "blk.%d.hc_ffn_down_inject.weight", il);
    snprintf(ku, sizeof(ku), "blk.%d.hc_ffn_up.weight", il);
    snprintf(kr, sizeof(kr), "blk.%d.ffn_gate_inp.weight", il);
    const auto &sn = eng->small_map.at(kn);
    const auto &sd = eng->small_map.at(kd);
    const auto &su = eng->small_map.at(ku);
    const auto &sr = eng->small_map.at(kr);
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

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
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

    // 3. FFN down+inject
    [enc setComputePipelineState:ep.pso_down_q8];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small  offset:sd.offset atIndex:1];
    [enc setBuffer:eng->buf_small  offset:sd.scale_offset atIndex:2];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:3];
    [enc setBuffer:eng->buf_inject offset:0 atIndex:4];
    [enc setBytes:&uT length:4 atIndex:5];
    [enc setBytes:&uNOut length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(260, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    // 4. FFN up+mix -> ANE cur IOSurface + cur_f32
    [enc setComputePipelineState:ep.pso_up_q8];
    [enc setBuffer:eng->buf_hc_scratch offset:0 atIndex:0];
    [enc setBuffer:eng->buf_hc_scratch offset:lo_off atIndex:1];
    [enc setBuffer:eng->buf_small  offset:su.offset atIndex:2];
    [enc setBuffer:eng->buf_small  offset:su.scale_offset atIndex:3];
    [enc setBuffer:bufCur          offset:0 atIndex:4];
    [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:5];
    [enc setBytes:&uT length:4 atIndex:6];
    [enc setBytes:&uCurS length:4 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(Q4_D, uT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    // 5. Router top-8 in the EXACT SAME command buffer!
    [enc setComputePipelineState:eng->pso_router];
    [enc setBuffer:eng->buf_cur_f32 offset:0 atIndex:0];
    [enc setBuffer:eng->buf_small   offset:sr.offset atIndex:1];
    [enc setBuffer:eng->buf_r_ids   offset:0 atIndex:2];
    [enc setBuffer:eng->buf_r_wts   offset:0 atIndex:3];
    [enc setBytes:&uT length:4 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(uT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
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
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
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
    int n = std::min(T, 4);
    memcpy(eng->saved_trunk_h.data(), eng->buf_res_hc.contents, (size_t)n * Q4_HC_DIM * sizeof(float));
}

void q4h_set_pending_h_from_trunk(q4h_engine_t *eng, int trunk_idx) {
    if (trunk_idx < 0 || trunk_idx >= 4) return;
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

    // 1. Read token embedding (BF16 -> F32) + RMSNorm(2048)
    uint16_t raw_bf16[Q4_D];
    off_t off = (off_t)(eng->tok_embd_info.file_off + (uint64_t)tok * Q4_D * 2);
    ::pread(eng->gguf_fd, raw_bf16, Q4_D * 2, off);
    float e_f32[Q4_D];
    float sse = 0.0f;
    for (int d = 0; d < Q4_D; d++) {
        float v = bf16_to_f32(raw_bf16[d]);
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

    // 3. Dispatch mtp_eh_proj [2048, 4096] FP16 @ eh_in [4, 4096] -> buf_res_hc[0] on Metal GPU!
    const auto &ep = g_extra_psos.at(eng);
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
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

void q4h_mtp_save_h(q4h_engine_t *eng) {
    memcpy(eng->saved_mtp_h.data(), eng->buf_res_hc.contents, Q4_HC_DIM * sizeof(float));
}

void q4h_mtp_head_mix_to_ane(q4h_engine_t *eng, int ane_T_stride, void *ane_h_fp16) {
    head_mix_impl(eng, 1, true, ane_T_stride, ane_h_fp16,
                  "blk.40.nextn.hc_head_norm.weight",
                  "blk.40.nextn.hc_head_down.weight",
                  "blk.40.nextn.hc_head_up.weight", true);
}

void q4h_moe_fetch_and_run_metal(q4h_engine_t *eng, int il, int T) {
    // Runs on a concurrent thread WHILE ANE executes ShExp!
    // 1. Acquire per-layer exact-slab ClassLRU slots & build [8, T] slot-ID matrix (ne02 = ~78 instead of 2209!)
    double ts0 = CFAbsoluteTimeGetCurrent();
    const bool is_mtp = (il == 40);
    const auto &L = eng->layers[il];
    uint8_t *slab_mem = (is_mtp ? (uint8_t *)eng->mtp_slru_mem : (uint8_t *)eng->slru_mem) + L.slab_byte_off;
    ggml_backend_buffer_t pool_buf = is_mtp ? eng->mtp_slru_buf : eng->slru_buf;
    layer_class_lru &lru = eng->layer_lru[il];
    const int    n_pool_slots  = lru.n_slots;
    const size_t slot_bytes    = L.slot_bytes;
    const size_t slot_off_gate = L.slot_off_gate;
    const size_t slot_off_up   = L.slot_off_up;
    const size_t slot_off_down = L.slot_off_down;

    const int32_t *r_ids = (const int32_t *)eng->buf_r_ids.contents;
    const float   *r_wts = (const float   *)eng->buf_r_wts.contents;

    uint8_t *io_base = (uint8_t *)eng->moe_io_mem;
    float   *x_io    = (float *)io_base;
    size_t   off_ids = ((size_t)T * Q4_D * sizeof(float) + 255ULL) & ~255ULL;
    int32_t *ids_io  = (int32_t *)(io_base + off_ids);
    size_t   off_wts = off_ids + (((size_t)T * Q4_TOP_K * sizeof(int32_t) + 255ULL) & ~255ULL);
    float   *wts_io  = (float *)(io_base + off_wts);

    lru.begin_batch(T, r_ids);
    int exp_to_slot[Q4_N_EXP];
    memset(exp_to_slot, -1, sizeof(exp_to_slot));
    struct miss_job { int exp_id; int slot; };
    miss_job misses[32];
    int n_misses = 0;

    for (int t = 0; t < T; t++) {
        for (int r = 0; r < Q4_TOP_K; r++) {
            int e = r_ids[t * Q4_TOP_K + r];
            int slot = exp_to_slot[e];
            if (slot < 0) {
                bool hit = false;
                slot = lru.acquire(e, hit);
                if (!is_mtp) {
                    if (hit) eng->stats.slru_hits++;
                    else     eng->stats.slru_misses++;
                } else {
                    if (hit) eng->stats.mtp_hits++;
                    else     eng->stats.mtp_misses++;
                }
                exp_to_slot[e] = slot;
                if (!hit) misses[n_misses++] = miss_job{e, slot};
            }
            ids_io[t * Q4_TOP_K + r] = slot;
            wts_io[t * Q4_TOP_K + r] = r_wts[t * Q4_TOP_K + r];
        }
    }

    double t_io0 = CFAbsoluteTimeGetCurrent();
    eng->stats.ms_lru_cpu += (t_io0 - ts0) * 1000.0;

    // 2. Fetch missing experts via zero-overhead GCD dispatch_apply (8T F_NOCACHE pread straight into zero-copy slab!)
    if (n_misses > 0) {
        int gguf_fd = eng->gguf_fd;
        const layer_exp_info Li = L;
        const miss_job *mp = misses;
        dispatch_apply((size_t)n_misses, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t m) {
            int e = mp[m].exp_id;
            uint8_t *base = slab_mem + (size_t)mp[m].slot * slot_bytes;
            ::pread(gguf_fd, base + slot_off_gate, Li.gate_exp_bytes, (off_t)(Li.gate_off + (uint64_t)e * Li.gate_exp_bytes));
            ::pread(gguf_fd, base + slot_off_up,   Li.up_exp_bytes,   (off_t)(Li.up_off   + (uint64_t)e * Li.up_exp_bytes));
            ::pread(gguf_fd, base + slot_off_down, Li.down_exp_bytes, (off_t)(Li.down_off + (uint64_t)e * Li.down_exp_bytes));
        });
        eng->stats.ssd_bytes_read += (uint64_t)n_misses * (L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes);
    }
    eng->stats.ms_ssd_io += (CFAbsoluteTimeGetCurrent() - t_io0) * 1000.0;

    // 3. Build & execute ONE fused 5-node ggml_mul_mat_id Metal graph directly over per-layer slab (ne02 = ~78!)
    double tg0 = CFAbsoluteTimeGetCurrent();
    memcpy(x_io, eng->buf_cur_f32.contents, (size_t)T * Q4_D * sizeof(float));

    if (eng->moe_ctx) { ggml_free(eng->moe_ctx); eng->moe_ctx = nullptr; }
    ggml_init_params gp = { eng->moe_ctx_buf.size(), eng->moe_ctx_buf.data(), true };
    eng->moe_ctx = ggml_init(gp);
    eng->moe_gf  = ggml_new_graph_custom(eng->moe_ctx, 64, false);

    ggml_tensor *X_t = ggml_new_tensor_3d(eng->moe_ctx, GGML_TYPE_F32, Q4_D, 1, T);
    X_t->buffer = eng->moe_io_buf; X_t->data = (void *)x_io;

    ggml_tensor *ids_t = ggml_new_tensor_2d(eng->moe_ctx, GGML_TYPE_I32, Q4_TOP_K, T);
    ids_t->buffer = eng->moe_io_buf; ids_t->data = (void *)ids_io;

    ggml_tensor *wts_t = ggml_new_tensor_3d(eng->moe_ctx, GGML_TYPE_F32, 1, Q4_TOP_K, T);
    wts_t->buffer = eng->moe_io_buf; wts_t->data = (void *)wts_io;

    ggml_tensor *Wg = ggml_new_tensor_3d(eng->moe_ctx, L.gate_type, Q4_D, Q4_FF, n_pool_slots);
    Wg->nb[2] = slot_bytes; Wg->nb[3] = slot_bytes * (size_t)n_pool_slots;
    Wg->buffer = pool_buf; Wg->data = slab_mem + slot_off_gate;

    ggml_tensor *Wu = ggml_new_tensor_3d(eng->moe_ctx, L.up_type, Q4_D, Q4_FF, n_pool_slots);
    Wu->nb[2] = slot_bytes; Wu->nb[3] = slot_bytes * (size_t)n_pool_slots;
    Wu->buffer = pool_buf; Wu->data = slab_mem + slot_off_up;

    ggml_tensor *Wd = ggml_new_tensor_3d(eng->moe_ctx, L.down_type, Q4_FF, Q4_D, n_pool_slots);
    Wd->nb[2] = slot_bytes; Wd->nb[3] = slot_bytes * (size_t)n_pool_slots;
    Wd->buffer = pool_buf; Wd->data = slab_mem + slot_off_down;

    ggml_tensor *gate = ggml_mul_mat_id(eng->moe_ctx, Wg, X_t, ids_t);
    ggml_tensor *up   = ggml_mul_mat_id(eng->moe_ctx, Wu, X_t, ids_t);
    ggml_tensor *act  = ggml_swiglu_split(eng->moe_ctx, gate, up);
    ggml_tensor *down = ggml_mul_mat_id(eng->moe_ctx, Wd, act, ids_t);
    ggml_tensor *wout = ggml_mul(eng->moe_ctx, down, wts_t);

    ggml_build_forward_expand(eng->moe_gf, wout);
    eng->moe_out_tensor = wout;

    ggml_gallocr_alloc_graph(eng->moe_allocr, eng->moe_gf);
    double tg1 = CFAbsoluteTimeGetCurrent();
    ggml_backend_graph_compute(eng->mtl_backend, eng->moe_gf);
    double tg2 = CFAbsoluteTimeGetCurrent();
    eng->stats.ms_moe_alloc   += (tg1 - tg0) * 1000.0;
    eng->stats.ms_moe_compute += (tg2 - tg1) * 1000.0;
    eng->stats.ms_moe_gpu     += (tg2 - tg0) * 1000.0;
}

void q4h_moe_finish_and_combine(q4h_engine_t *eng, int il, int T, int ane_T_stride, const void *ane_shexp_fp16) {
    (void)il;
    double tg0 = CFAbsoluteTimeGetCurrent();
    ggml_backend_synchronize(eng->mtl_backend);

    // Single contiguous read of [2048, 8, T] weighted expert outputs!
    size_t n_el = (size_t)T * Q4_TOP_K * Q4_D;
    ggml_backend_tensor_get(eng->moe_out_tensor, eng->moe_out_host.data(), 0, n_el * sizeof(float));

    const float    *mo     = eng->moe_out_host.data();
    const uint16_t *sh     = (const uint16_t *)ane_shexp_fp16;
    float          *res_hc = (float *)eng->buf_res_hc.contents;
    const float    *inj    = (const float *)eng->buf_inject.contents;

    for (int t = 0; t < T; t++) {
        float w_inj[4];
        for (int h = 0; h < Q4_HC; h++) w_inj[h] = 2.0f / (1.0f + expf(-inj[t * Q4_HC + h]));
        const float *m0 = mo + ((size_t)t * Q4_TOP_K + 0) * Q4_D;
        const float *m1 = mo + ((size_t)t * Q4_TOP_K + 1) * Q4_D;
        const float *m2 = mo + ((size_t)t * Q4_TOP_K + 2) * Q4_D;
        const float *m3 = mo + ((size_t)t * Q4_TOP_K + 3) * Q4_D;
        const float *m4 = mo + ((size_t)t * Q4_TOP_K + 4) * Q4_D;
        const float *m5 = mo + ((size_t)t * Q4_TOP_K + 5) * Q4_D;
        const float *m6 = mo + ((size_t)t * Q4_TOP_K + 6) * Q4_D;
        const float *m7 = mo + ((size_t)t * Q4_TOP_K + 7) * Q4_D;
        float *r0 = res_hc + ((size_t)t * Q4_HC + 0) * Q4_D;
        float *r1 = res_hc + ((size_t)t * Q4_HC + 1) * Q4_D;
        float *r2 = res_hc + ((size_t)t * Q4_HC + 2) * Q4_D;
        float *r3 = res_hc + ((size_t)t * Q4_HC + 3) * Q4_D;
        const float w0 = w_inj[0], w1 = w_inj[1], w2 = w_inj[2], w3 = w_inj[3];
        for (int d = 0; d < Q4_D; d++) {
            float v = (m0[d] + m1[d] + m2[d] + m3[d]) + (m4[d] + m5[d] + m6[d] + m7[d])
                    + fp16_to_f32(sh[d * ane_T_stride + t]);
            r0[d] += v * w0;
            r1[d] += v * w1;
            r2[d] += v * w2;
            r3[d] += v * w3;
        }
    }
    double ms = (CFAbsoluteTimeGetCurrent() - tg0) * 1000.0;
    eng->stats.ms_moe_readback += ms;
    eng->stats.ms_moe_gpu += ms;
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

} // extern "C"
