// Minimal C/NEON fast-dispatch library for Arch 3A TP2 decode loop (libtp2_fast_dispatch.dylib).
// Replaces the hot per-cycle Python/NumPy/PyTorch overhead (~4-7 ms/cycle):
//   1. tp2_drafter_prep:        RoPE cos/sin + feat fill + attention mask + anchor embed (zero Python/Torch allocs)
//   2. tp2_drafter_commit_ring: write n accepted K/V rows across all draft layers into ring slots
//   3. tp2_drafter_head_prep:   hidden[1:] / normw -> shared head input hx + fp16 RMS row factors r[7]
//   4. tp2_drafter_topk_tree:   zero-copy NEON single-pass top-k on 7 x 248,320 fp16 + BF16/FP16 selector + build_tree
//   5. tp2_sample_dist_f16:     zero-copy NEON top-k + presence/DRY/temp/min_p/top_p sampling distribution on 248K fp16
//   6. tp2_gather_emb_ht:       direct gather+transpose emb[tok] -> ctrl->emb[5120, T]
//
// Build:
//   xcrun clang -O3 -Wall -Wextra -shared -fPIC -o libtp2_fast_dispatch.dylib tp2_fast_dispatch.c -lm
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---- Dtype helpers (0 = fp32, 1 = fp16, 2 = bf16) ------------------------------------------------------------------
static inline void read_vec256_f32(const void *table, int dtype, int64_t row, float out[256]) {
    if (dtype == 2) {
        // BF16 -> FP32 via NEON left-shift by 16
        const uint16_t *p = (const uint16_t *)table + row * 256;
        for (int i = 0; i < 256; i += 8) {
            uint16x8_t v = vld1q_u16(p + i);
            uint32x4_t lo = vshll_n_u16(vget_low_u16(v), 16);
            uint32x4_t hi = vshll_n_u16(vget_high_u16(v), 16);
            vst1q_f32(out + i,     vreinterpretq_f32_u32(lo));
            vst1q_f32(out + i + 4, vreinterpretq_f32_u32(hi));
        }
    } else if (dtype == 1) {
        const __fp16 *p = (const __fp16 *)table + row * 256;
        for (int i = 0; i < 256; i += 8) {
            float16x8_t h = vld1q_f16((const float16_t *)(p + i));
            vst1q_f32(out + i,     vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(out + i + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
    } else {
        memcpy(out, (const float *)table + row * 256, 256 * sizeof(float));
    }
}

static inline float dot256_f32(const float a[256], const float b[256]) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 256; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

static inline void store_f32_or_f16(void *dst, int is_f16, int64_t idx, float val) {
    if (is_f16) ((__fp16 *)dst)[idx] = (__fp16)val;
    else ((float *)dst)[idx] = val;
}

// ---- 1. Single-pass NEON threshold-filtered top-K on fp16 row (V = 248,320, K <= 1024) -----------------------------
typedef struct {
    float val;
    int32_t idx;
} ValIdx;

static inline void minheap_sift_down(ValIdx *h, int k, int i) {
    ValIdx x = h[i];
    for (;;) {
        int l = 2 * i + 1;
        if (l >= k) break;
        int r = l + 1;
        int sm = (r < k && (h[r].val < h[l].val || (h[r].val == h[l].val && h[r].idx > h[l].idx))) ? r : l;
        if (x.val < h[sm].val || (x.val == h[sm].val && x.idx > h[sm].idx)) break;
        h[i] = h[sm];
        i = sm;
    }
    h[i] = x;
}

// Exact top-K (descending by value, ascending by index on ties) from an fp16 row of length V.
// Uses a 32-wide NEON threshold filter so >99.9% of elements skip the min-heap completely (~12 us per 248K row!).
static void neon_topk_f16(const __fp16 *row, int V, int K, ValIdx *out) {
    if (K > V) K = V;
    for (int i = 0; i < K; i++) {
        out[i].val = (float)row[i];
        out[i].idx = i;
    }
    for (int i = K / 2 - 1; i >= 0; i--) minheap_sift_down(out, K, i);

    float thresh = out[0].val;
    float16x8_t vth = vdupq_n_f16((float16_t)thresh);
    int i = K;
    // Align to 8 elements
    while (i < V && (i & 7)) {
        float v = (float)row[i];
        if (v > thresh || (v == thresh && i < out[0].idx)) {
            out[0].val = v; out[0].idx = i;
            minheap_sift_down(out, K, 0);
            thresh = out[0].val;
            vth = vdupq_n_f16((float16_t)thresh);
        }
        i++;
    }
    int V32 = V - 31;
    for (; i < V32; i += 32) {
        float16x8_t v0 = vld1q_f16((const float16_t *)(row + i));
        float16x8_t v1 = vld1q_f16((const float16_t *)(row + i + 8));
        float16x8_t v2 = vld1q_f16((const float16_t *)(row + i + 16));
        float16x8_t v3 = vld1q_f16((const float16_t *)(row + i + 24));
        // Use >= so exact ties at thresh are also checked (preserving torch.topk deterministic tie handling)
        uint16x8_t m = vorrq_u16(
            vorrq_u16(vcgeq_f16(v0, vth), vcgeq_f16(v1, vth)),
            vorrq_u16(vcgeq_f16(v2, vth), vcgeq_f16(v3, vth))
        );
        if (__builtin_expect(vmaxvq_u16(m) != 0, 0)) {
            for (int j = 0; j < 32; j++) {
                float v = (float)row[i + j];
                if (v > thresh || (v == thresh && (i + j) < out[0].idx)) {
                    out[0].val = v; out[0].idx = i + j;
                    minheap_sift_down(out, K, 0);
                    thresh = out[0].val;
                    vth = vdupq_n_f16((float16_t)thresh);
                }
            }
        }
    }
    for (; i < V; i++) {
        float v = (float)row[i];
        if (v > thresh || (v == thresh && i < out[0].idx)) {
            out[0].val = v; out[0].idx = i;
            minheap_sift_down(out, K, 0);
            thresh = out[0].val;
        }
    }
    // Sort K elements descending (value desc, idx asc)
    for (int a = 1; a < K; a++) {
        ValIdx key = out[a];
        int b = a - 1;
        while (b >= 0 && (out[b].val < key.val || (out[b].val == key.val && out[b].idx > key.idx))) {
            out[b + 1] = out[b];
            b--;
        }
        out[b + 1] = key;
    }
}

// ---- 2. Drafter pre-run prep: RoPE + feat fill + additive mask + anchor embedding ----------------------------------
static void fill_rope_rows(void *cos_dst, void *sin_dst, int is_f16, int64_t row_stride,
                           const int64_t *pos, int nrows, int dim, double theta) {
    static double c_theta = -1.0;
    static int c_dim = -1;
    static double inv[64];
    int half = dim / 2;
    if (theta != c_theta || dim != c_dim) {
        for (int j = 0; j < half; j++) inv[j] = 1.0 / pow(theta, (double)(2 * j) / (double)dim);
        c_theta = theta;
        c_dim = dim;
    }
    for (int r = 0; r < nrows; r++) {
        double p = (double)pos[r];
        int64_t base = (int64_t)r * row_stride;
        for (int j = 0; j < half; j++) {
            double ang = p * inv[j];
            float c = (float)cos(ang), s = (float)sin(ang);
            store_f32_or_f16(cos_dst, is_f16, base + j, c);
            store_f32_or_f16(cos_dst, is_f16, base + half + j, c);
            store_f32_or_f16(sin_dst, is_f16, base + j, s);
            store_f32_or_f16(sin_dst, is_f16, base + half + j, s);
        }
    }
}

void tp2_drafter_prep(
    // Context features: n_rows x 25600 fp16 -> feat(1, 25600, 1, R) fp16
    const __fp16 *const *row_ptrs, const int64_t *row_pos, int n_rows,
    __fp16 *feat_dst, int64_t feat_c_stride, int64_t feat_t_stride, float feat_scale, int R,
    // Context RoPE (R x 128) & Query RoPE (T x 128)
    void *ctx_cos, void *ctx_sin, int ctx_rope_f16, int64_t ctx_rope_stride,
    void *q_cos, void *q_sin, int q_rope_f16, int64_t q_rope_stride,
    double theta, int64_t p0, int T,
    // Attention mask (T x (W + R + T))
    void *mask_dst, int mask_f16, int64_t mask_row_stride,
    const int64_t *slot_pos, int W, int window,
    // Anchor embedding (1, 5120, 1, 1) fp16
    const __fp16 *anchor_emb, __fp16 *anchor_dst, int64_t anchor_c_stride
) {
    // 1. Fill feat [25600, R] fp16 in 4-way GCD parallel (zero unused columns, scale valid columns)
    dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(4, par_q, ^(size_t sl) {
        int c0 = (int)(sl * 6400u), c1 = c0 + 6400;
        if (feat_t_stride == 1) {
            for (int c = c0; c < c1; c++) {
                __fp16 *d = feat_dst + (int64_t)c * feat_c_stride;
                for (int j = 0; j < n_rows; j++) d[j] = (__fp16)((float)row_ptrs[j][c] * feat_scale);
                for (int j = n_rows; j < R; j++) d[j] = (__fp16)0.0f;
            }
        } else {
            for (int c = c0; c < c1; c++) {
                __fp16 *d = feat_dst + (int64_t)c * feat_c_stride;
                for (int j = 0; j < n_rows; j++) d[(int64_t)j * feat_t_stride] = (__fp16)((float)row_ptrs[j][c] * feat_scale);
                for (int j = n_rows; j < R; j++) d[(int64_t)j * feat_t_stride] = (__fp16)0.0f;
            }
        }
    });

    // 2. Context RoPE (0 for unused rows j >= n_rows) and Query RoPE (p0 .. p0 + T - 1)
    int64_t cpos[64];
    for (int j = 0; j < R && j < 64; j++) cpos[j] = (j < n_rows) ? row_pos[j] : 0;
    fill_rope_rows(ctx_cos, ctx_sin, ctx_rope_f16, ctx_rope_stride, cpos, R, 128, theta);

    int64_t qpos[16];
    for (int t = 0; t < T && t < 16; t++) qpos[t] = p0 + t;
    fill_rope_rows(q_cos, q_sin, q_rope_f16, q_rope_stride, qpos, T, 128, theta);

    // 3. Attention mask: [T, W + R + T] (4-way GCD parallel for W=2048)
    const float NEG = -1e4f;
    const __fp16 NEG16 = (__fp16)NEG;
    const __fp16 ZERO16 = (__fp16)0.0f;
    dispatch_apply((size_t)T, par_q, ^(size_t tu) {
        int t = (int)tu;
        int64_t qp = p0 + t;
        if (mask_f16) {
            __fp16 *m = (__fp16 *)mask_dst + (int64_t)t * mask_row_stride;
            for (int w = 0; w < W; w++) {
                int64_t sp = slot_pos[w];
                m[w] = (sp >= 0 && llabs(qp - sp) < window) ? ZERO16 : NEG16;
            }
            for (int j = 0; j < R; j++) {
                m[W + j] = (j < n_rows && llabs(qp - row_pos[j]) < window) ? ZERO16 : NEG16;
            }
            for (int q = 0; q < T; q++) m[W + R + q] = ZERO16;
        } else {
            float *m = (float *)mask_dst + (int64_t)t * mask_row_stride;
            for (int w = 0; w < W; w++) {
                int64_t sp = slot_pos[w];
                m[w] = (sp >= 0 && llabs(qp - sp) < window) ? 0.0f : NEG;
            }
            for (int j = 0; j < R; j++) {
                m[W + j] = (j < n_rows && llabs(qp - row_pos[j]) < window) ? 0.0f : NEG;
            }
            for (int q = 0; q < T; q++) m[W + R + q] = 0.0f;
        }
    });

    // 4. Anchor embedding (optional: pass anchor_emb = NULL if Python handles unrot)
    if (anchor_emb && anchor_dst) {
        if (anchor_c_stride == 1) {
            memcpy(anchor_dst, anchor_emb, 5120 * sizeof(__fp16));
        } else {
            for (int c = 0; c < 5120; c++) anchor_dst[(int64_t)c * anchor_c_stride] = anchor_emb[c];
        }
    }
}

// ---- 3. Drafter ring commit across all L layers (zero Python loops) ------------------------------------------------
void tp2_drafter_commit_ring(
    int L, int n_rows, int W, int n_kv_heads, int head_dim,
    const int64_t *row_pos, int64_t *slot_pos,
    __fp16 *const *ring_k, __fp16 *const *ring_v,
    int64_t rk_h_stride, int64_t rk_s_stride, int64_t rv_h_stride, int64_t rv_s_stride,
    const __fp16 *const *new_k, const __fp16 *const *new_v,
    int64_t nk_h_stride, int64_t nk_t_stride, int64_t nv_h_stride, int64_t nv_t_stride
) {
    size_t row_bytes = (size_t)head_dim * sizeof(__fp16);
    for (int j = 0; j < n_rows; j++) {
        int64_t p = row_pos[j];
        int64_t s = p % W;
        for (int i = 0; i < L; i++) {
            __fp16 *dk = ring_k[i], *dv = ring_v[i];
            const __fp16 *sk = new_k[i], *sv = new_v[i];
            for (int h = 0; h < n_kv_heads; h++) {
                memcpy(dk + (int64_t)h * rk_h_stride + s * rk_s_stride,
                       sk + (int64_t)h * nk_h_stride + (int64_t)j * nk_t_stride, row_bytes);
                memcpy(dv + (int64_t)h * rv_h_stride + s * rv_s_stride,
                       sv + (int64_t)h * nv_h_stride + (int64_t)j * nv_t_stride, row_bytes);
            }
        }
        slot_pos[s] = p;
    }
}

// ---- 4. Drafter shared-head prep: hidden[1..T-1] / normw -> hx + row RMS factors r[0..T-2] -------------------------
void tp2_drafter_head_prep(
    const __fp16 *hidden, int64_t hid_c_stride, int64_t hid_t_stride,
    const float *normw,
    __fp16 *hx, int64_t hx_c_stride, int64_t hx_t_stride,
    int H, int T,
    float *out_r
) {
    int n_out = T - 1;
    double part_ss[4][16];
    memset(part_ss, 0, sizeof part_ss);
    double (*pss)[16] = part_ss;
    int chunk = (H + 3) / 4;
    dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(4, par_q, ^(size_t sl) {
        int c0 = (int)sl * chunk, c1 = c0 + chunk;
        if (c1 > H) c1 = H;
        double ls[16] = {0};
        if (hid_t_stride == 1 && hx_t_stride == 1 && n_out == 7) {
            for (int c = c0; c < c1; c++) {
                float inv_nw = 1.0f / normw[c];
                const __fp16 *src = hidden + (int64_t)c * hid_c_stride + 1;
                __fp16 *dst = hx + (int64_t)c * hx_c_stride;
                for (int t = 0; t < 7; t++) {
                    __fp16 vh = (__fp16)((float)src[t] * inv_nw);
                    dst[t] = vh;
                    float vf = (float)vh;
                    ls[t] += (double)vf * (double)vf;
                }
                dst[7] = (__fp16)0.0f;
            }
        } else {
            for (int c = c0; c < c1; c++) {
                float inv_nw = 1.0f / normw[c];
                const __fp16 *src = hidden + (int64_t)c * hid_c_stride;
                __fp16 *dst = hx + (int64_t)c * hx_c_stride;
                for (int t = 0; t < n_out; t++) {
                    __fp16 vh = (__fp16)((float)src[(int64_t)(t + 1) * hid_t_stride] * inv_nw);
                    dst[(int64_t)t * hx_t_stride] = vh;
                    float vf = (float)vh;
                    ls[t] += (double)vf * (double)vf;
                }
                dst[(int64_t)n_out * hx_t_stride] = (__fp16)0.0f;
            }
        }
        for (int t = 0; t < n_out; t++) pss[sl][t] = ls[t];
    });
    for (int t = 0; t < n_out; t++) {
        double tot = part_ss[0][t] + part_ss[1][t] + part_ss[2][t] + part_ss[3][t];
        out_r[t] = sqrtf((float)(tot / (double)H) + 1e-6f);
    }
}

// ---- 5. Zero-copy NEON top-K on 7 x 248,320 fp16 + BF16/FP16 selector + best-first build_tree ----------------------
typedef struct {
    double nlp;
    int32_t tie;
    int32_t row;
    int32_t d;
    int32_t tok;
} TreeHeapItem;

static inline void theap_push(TreeHeapItem *h, int *n, TreeHeapItem x) {
    int i = (*n)++;
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (h[p].nlp < x.nlp || (h[p].nlp == x.nlp && h[p].tie < x.tie)) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = x;
}

static inline TreeHeapItem theap_pop(TreeHeapItem *h, int *n) {
    TreeHeapItem top = h[0];
    TreeHeapItem x = h[--(*n)];
    int i = 0;
    for (;;) {
        int l = 2 * i + 1;
        if (l >= *n) break;
        int r = l + 1;
        int sm = (r < *n && (h[r].nlp < h[l].nlp || (h[r].nlp == h[l].nlp && h[r].tie < h[l].tie))) ? r : l;
        if (x.nlp < h[sm].nlp || (x.nlp == h[sm].nlp && x.tie < h[sm].tie)) break;
        h[i] = h[sm];
        i = sm;
    }
    if (*n > 0) h[i] = x;
    return top;
}

// Shared selector + best-first tree builder from precomputed cand[n_depth][top_k] & unary[n_depth][top_k]
static void _drafter_build_tree_core(
    const int32_t cand[8][32], const float unary[8][32],
    const float hp[8][256], const float S_tab[8][32][256],
    const void *pc_table, int sel_dtype,
    int32_t anchor, int n_depth, int top_k, int n_nodes, int topc, double tau,
    int32_t *out_parent, int64_t *out_tok, int32_t *out_depth, int32_t *out_is_chain
) {
    int32_t pc_key[64];
    float pc_val[64][256];
    int pc_n = 0;

    float s_buf[32];
    float q_vec[256];
    #define SCORE_CHILDREN(D_IDX, PRED_TOK) do { \
        int _sc_d = (D_IDX); \
        int32_t _sc_pred = (PRED_TOK); \
        int _pi = -1; \
        for (int _k = 0; _k < pc_n; _k++) if (pc_key[_k] == _sc_pred) { _pi = _k; break; } \
        if (_pi < 0) { \
            _pi = pc_n++; \
            pc_key[_pi] = _sc_pred; \
            read_vec256_f32(pc_table, sel_dtype, (int64_t)_sc_pred, pc_val[_pi]); \
        } \
        for (int _c = 0; _c < 256; _c += 4) { \
            vst1q_f32(q_vec + _c, vmulq_f32(vld1q_f32(pc_val[_pi] + _c), vld1q_f32(hp[_sc_d] + _c))); \
        } \
        for (int _k = 0; _k < top_k; _k++) { \
            s_buf[_k] = unary[_sc_d][_k] + dot256_f32(S_tab[_sc_d][_k], q_vec); \
        } \
    } while (0)

    double prob[32];
    int n_tok = 1;
    out_parent[0] = -1;
    out_tok[0] = anchor;
    out_depth[0] = 0;
    prob[0] = 1.0;

    TreeHeapItem heap[256];
    int hn = 0;
    int32_t tie = 0;

    #define PUSH_NODE(ROW_IDX, D_IDX) do { \
        int _pn_row = (ROW_IDX); \
        int _pn_d = (D_IDX); \
        double _z[32], _zmax = -1e300, _zsum = 0.0; \
        for (int _k = 0; _k < top_k; _k++) { _z[_k] = (double)s_buf[_k] / tau; if (_z[_k] > _zmax) _zmax = _z[_k]; } \
        for (int _k = 0; _k < top_k; _k++) _zsum += exp(_z[_k] - _zmax); \
        double _lse = log(_zsum); \
        double _base = log(prob[_pn_row] > 1e-30 ? prob[_pn_row] : 1e-30); \
        int _ord[32]; \
        for (int _k = 0; _k < top_k; _k++) _ord[_k] = _k; \
        int _lim = topc < top_k ? topc : top_k; \
        for (int _a = 0; _a < _lim; _a++) { \
            int _best = _a; \
            for (int _b = _a + 1; _b < top_k; _b++) { \
                if (s_buf[_ord[_b]] > s_buf[_ord[_best]]) _best = _b; \
            } \
            int _tmp = _ord[_a]; _ord[_a] = _ord[_best]; _ord[_best] = _tmp; \
            int _o = _ord[_a]; \
            double _lp = (_z[_o] - _zmax) - _lse; \
            TreeHeapItem _item = { -(_base + _lp), ++tie, _pn_row, _pn_d, cand[_pn_d][_o] }; \
            theap_push(heap, &hn, _item); \
        } \
    } while (0)

    SCORE_CHILDREN(0, anchor);
    PUSH_NODE(0, 0);

    while (hn > 0 && n_tok < n_nodes + 1) {
        TreeHeapItem it = theap_pop(heap, &hn);
        int new_row = n_tok++;
        out_parent[new_row] = it.row;
        out_tok[new_row] = it.tok;
        out_depth[new_row] = it.d + 1;
        prob[new_row] = exp(-it.nlp);
        if (it.d + 1 < n_depth) {
            SCORE_CHILDREN(it.d + 1, it.tok);
            PUSH_NODE(new_row, it.d + 1);
        }
    }

    int is_ch = 1;
    int32_t pred = anchor;
    for (int d = 0; d < n_depth && d + 1 < n_tok; d++) {
        SCORE_CHILDREN(d, pred);
        int best = 0;
        for (int k = 1; k < top_k; k++) if (s_buf[k] > s_buf[best]) best = k;
        pred = cand[d][best];
        if (out_parent[d + 1] != d || out_tok[d + 1] != pred) is_ch = 0;
    }
    if (out_is_chain) {
        out_is_chain[0] = is_ch;
        out_is_chain[1] = (n_tok >= 8 && out_depth[7] == 7) ? (int32_t)(prob[7] * 10000.0 + 0.5) : 0;
    }

    #undef SCORE_CHILDREN
    #undef PUSH_NODE
}

// Reads hlog (n_depth x V fp16) + dout["hp"] directly, runs NEON top-k (K=16),
// evaluates selector S[d] @ (pc[pred] * hp[d]) directly from BF16/FP16 tables,
// and builds the exact best-first tree of size (n_nodes + 1) matching tree_verify.py:build_tree!
void tp2_drafter_topk_tree(
    const __fp16 *hlog, int64_t hlog_row_stride, int V,
    const float *row_r,             // nullable (NULL if not shared head)
    const __fp16 *hp_buf, int64_t hp_c_stride, int64_t hp_t_stride, // dout["hp"] (1, 256, 1, T)
    const void *pc_table, const void *sc_table, int sel_dtype,      // 0=f32, 1=f16, 2=bf16
    int32_t anchor, int n_depth, int top_k, int n_nodes, int topc, double tau,
    int32_t *out_parent,            // [n_nodes + 1]
    int64_t *out_tok,               // [n_nodes + 1]
    int32_t *out_depth,             // [n_nodes + 1]
    int32_t *out_is_chain           // [1]: 1 if tree == chain else 0
) {
    float hp[8][256];
    ValIdx tk[8][32];
    float unary[8][32];
    int32_t cand[8][32];
    float S_tab[8][32][256];

    if (top_k > 32) top_k = 32;
    if (n_depth > 8) n_depth = 8;
    if (n_nodes > 31) n_nodes = 31;
    float (*hp_p)[256] = hp;
    ValIdx (*tk_p)[32] = tk;
    float (*unary_p)[32] = unary;
    int32_t (*cand_p)[32] = cand;
    float (*S_tab_p)[32][256] = S_tab;
    dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)n_depth, par_q, ^(size_t du) {
        int d = (int)du;
        for (int c = 0; c < 256; c++) {
            hp_p[d][c] = (float)hp_buf[(int64_t)c * hp_c_stride + (int64_t)(d + 1) * hp_t_stride];
        }
        neon_topk_f16(hlog + (int64_t)d * hlog_row_stride, V, top_k, tk_p[d]);
        float rmul = row_r ? row_r[d] : 1.0f;
        for (int k = 0; k < top_k; k++) {
            cand_p[d][k] = tk_p[d][k].idx;
            unary_p[d][k] = tk_p[d][k].val * rmul;
            read_vec256_f32(sc_table, sel_dtype, (int64_t)cand_p[d][k], S_tab_p[d][k]);
        }
    });
    _drafter_build_tree_core(cand, unary, hp, S_tab, pc_table, sel_dtype,
                             anchor, n_depth, top_k, n_nodes, topc, tau,
                             out_parent, out_tok, out_depth, out_is_chain);
}

// Same exact tree builder from pre-merged distributed TP2 draft-head top-K (uint32 ids, float vals)!
void tp2_drafter_tree_from_topk(
    const uint32_t *cand_ids, const float *cand_vals,
    const float *row_r,
    const __fp16 *hp_buf, int64_t hp_c_stride, int64_t hp_t_stride,
    const void *pc_table, const void *sc_table, int sel_dtype,
    int32_t anchor, int n_depth, int top_k, int n_nodes, int topc, double tau,
    int32_t *out_parent, int64_t *out_tok, int32_t *out_depth, int32_t *out_is_chain
) {
    float hp[8][256];
    float unary[8][32];
    int32_t cand[8][32];
    float S_tab[8][32][256];

    if (top_k > 32) top_k = 32;
    if (n_depth > 8) n_depth = 8;
    if (n_nodes > 31) n_nodes = 31;
    for (int d = 0; d < n_depth; d++) {
        for (int c = 0; c < 256; c++) {
            hp[d][c] = (float)hp_buf[(int64_t)c * hp_c_stride + (int64_t)(d + 1) * hp_t_stride];
        }
        float rmul = row_r ? row_r[d] : 1.0f;
        for (int k = 0; k < top_k; k++) {
            int32_t tid = (int32_t)cand_ids[d * top_k + k];
            cand[d][k] = tid;
            unary[d][k] = cand_vals[d * top_k + k] * rmul;
            read_vec256_f32(sc_table, sel_dtype, (int64_t)tid, S_tab[d][k]);
        }
    }
    _drafter_build_tree_core(cand, unary, hp, S_tab, pc_table, sel_dtype,
                             anchor, n_depth, top_k, n_nodes, topc, tau,
                             out_parent, out_tok, out_depth, out_is_chain);
}

// ---- 6. Zero-copy NEON fast sampling distribution on 248,320 fp16 logits (top_k <= 1024) ----------------------------
// Exact match to qwen38_server.py:Engine.dist (top_k, presence, DRY, temp, min_p, top_p).
int tp2_sample_dist_f16(
    const __fp16 *logits_row, int V,
    double temp, double top_p, int top_k,
    const double *seen, double presence,
    const int32_t *dry_toks, const double *dry_pens, int n_dry,
    double min_p,
    int64_t *out_ids, double *out_probs
) {
    int k = (top_k > 0 && top_k < V) ? top_k : 1024;
    if (k > 1024) k = 1024;
    ValIdx tk[1024];
    neon_topk_f16(logits_row, V, k, tk);

    double z[1024];
    for (int i = 0; i < k; i++) {
        int32_t id = tk[i].idx;
        double val = (double)tk[i].val;
        if (presence != 0.0 && seen) val -= presence * seen[id];
        if (n_dry > 0) {
            for (int d = 0; d < n_dry; d++) {
                if (dry_toks[d] == id) { val -= dry_pens[d]; break; }
            }
        }
        z[i] = val / temp;
    }

    double zmax = z[0];
    for (int i = 1; i < k; i++) if (z[i] > zmax) zmax = z[i];
    double p[1024], psum = 0.0, pmax = 0.0;
    for (int i = 0; i < k; i++) {
        p[i] = exp(z[i] - zmax);
        psum += p[i];
    }
    double inv_s = 1.0 / psum;
    for (int i = 0; i < k; i++) {
        p[i] *= inv_s;
        if (p[i] > pmax) pmax = p[i];
    }
    if (min_p > 0.0) {
        double thr = min_p * pmax;
        double ns = 0.0;
        for (int i = 0; i < k; i++) {
            if (p[i] < thr) p[i] = 0.0;
            ns += p[i];
        }
        if (ns > 0.0) {
            double inv_n = 1.0 / ns;
            for (int i = 0; i < k; i++) p[i] *= inv_n;
        }
    }

    // Sort indices by probability descending
    int ord[1024];
    for (int i = 0; i < k; i++) ord[i] = i;
    for (int a = 1; a < k; a++) {
        int key = ord[a], b = a - 1;
        while (b >= 0 && p[ord[b]] < p[key]) { ord[b + 1] = ord[b]; b--; }
        ord[b + 1] = key;
    }

    // Top-p nucleus cutoff (exact searchsorted(cumsum, top_p) + 1 semantics)
    double cum = 0.0, keep_sum = 0.0;
    int n_keep = 0;
    for (int i = 0; i < k; i++) {
        int oi = ord[i];
        double pi = p[oi];
        out_ids[n_keep] = tk[oi].idx;
        out_probs[n_keep] = pi;
        n_keep++;
        cum += pi;
        keep_sum += pi;
        if (cum >= top_p) break;
    }
    if (keep_sum > 0.0) {
        double inv_k = 1.0 / keep_sum;
        for (int i = 0; i < n_keep; i++) out_probs[i] *= inv_k;
    }
    return n_keep;
}

// ---- 6b. Sampling distribution directly from pre-merged RDMA top-K (0 TCP, < 1 us/row!) ----------------------------
int tp2_sample_dist_topk(
    const uint32_t *ids_in, const float *vals_in, int K,
    double temp, double top_p,
    const double *seen, double presence,
    const int32_t *dry_toks, const double *dry_pens, int n_dry,
    double min_p,
    int64_t *out_ids, double *out_probs
) {
    int k = K;
    if (k > 1024) k = 1024;
    double z[1024];
    for (int i = 0; i < k; i++) {
        uint32_t id = ids_in[i];
        double val = (double)vals_in[i];
        if (presence != 0.0 && seen) val -= presence * seen[id];
        if (n_dry > 0) {
            for (int d = 0; d < n_dry; d++) {
                if ((uint32_t)dry_toks[d] == id) { val -= dry_pens[d]; break; }
            }
        }
        z[i] = val / temp;
    }

    double zmax = z[0];
    for (int i = 1; i < k; i++) if (z[i] > zmax) zmax = z[i];
    double p[1024], psum = 0.0, pmax = 0.0;
    for (int i = 0; i < k; i++) {
        p[i] = exp(z[i] - zmax);
        psum += p[i];
    }
    double inv_s = 1.0 / psum;
    for (int i = 0; i < k; i++) {
        p[i] *= inv_s;
        if (p[i] > pmax) pmax = p[i];
    }
    if (min_p > 0.0) {
        double thr = min_p * pmax;
        double ns = 0.0;
        for (int i = 0; i < k; i++) {
            if (p[i] < thr) p[i] = 0.0;
            ns += p[i];
        }
        if (ns > 0.0) {
            double inv_n = 1.0 / ns;
            for (int i = 0; i < k; i++) p[i] *= inv_n;
        }
    }

    int ord[1024];
    for (int i = 0; i < k; i++) ord[i] = i;
    for (int a = 1; a < k; a++) {
        int key = ord[a], b = a - 1;
        while (b >= 0 && p[ord[b]] < p[key]) { ord[b + 1] = ord[b]; b--; }
        ord[b + 1] = key;
    }

    double cum = 0.0, keep_sum = 0.0;
    int n_keep = 0;
    for (int i = 0; i < k; i++) {
        int oi = ord[i];
        double pi = p[oi];
        out_ids[n_keep] = (int64_t)ids_in[oi];
        out_probs[n_keep] = pi;
        n_keep++;
        cum += pi;
        keep_sum += pi;
        if (cum >= top_p) break;
    }
    if (keep_sum > 0.0) {
        double inv_k = 1.0 / keep_sum;
        for (int i = 0; i < n_keep; i++) out_probs[i] *= inv_k;
    }
    return n_keep;
}

// ---- 7. Direct embedding gather + transpose emb[tok[0..T-1]] -> ctrl->emb[5120, T] ---------------------------------
void tp2_gather_emb_ht(const __fp16 *emb_table, const int64_t *tok, int T, int H, __fp16 *dst_ht) {
    if (T == 8) {
        const __fp16 *r0 = emb_table + tok[0] * H, *r1 = emb_table + tok[1] * H;
        const __fp16 *r2 = emb_table + tok[2] * H, *r3 = emb_table + tok[3] * H;
        const __fp16 *r4 = emb_table + tok[4] * H, *r5 = emb_table + tok[5] * H;
        const __fp16 *r6 = emb_table + tok[6] * H, *r7 = emb_table + tok[7] * H;
        for (int c = 0; c < H; c++) {
            __fp16 *d = dst_ht + (int64_t)c * 8;
            d[0] = r0[c]; d[1] = r1[c]; d[2] = r2[c]; d[3] = r3[c];
            d[4] = r4[c]; d[5] = r5[c]; d[6] = r6[c]; d[7] = r7[c];
        }
    } else {
        const __fp16 *rp[16];
        for (int t = 0; t < T; t++) rp[t] = emb_table + tok[t] * H;
        for (int c = 0; c < H; c++) {
            __fp16 *d = dst_ht + (int64_t)c * T;
            for (int t = 0; t < T; t++) d[t] = rp[t][c];
        }
    }
}

// ---- 8. Single-pass 32-wide NEON exact FP16 argmax (248K fp16 in ~10 us, matching np.argmax(row.astype(f32))) ------
int32_t tp2_argmax_f16(const __fp16 *row, int V) {
    if (V <= 0) return 0;
    float best_v = (float)row[0];
    int32_t best_i = 0;
    float16x8_t vbest = vdupq_n_f16((float16_t)best_v);
    int i = 1;
    while (i < V && (i & 7)) {
        float v = (float)row[i];
        if (v > best_v) { best_v = v; best_i = i; vbest = vdupq_n_f16((float16_t)best_v); }
        i++;
    }
    int V32 = V - 31;
    for (; i < V32; i += 32) {
        float16x8_t v0 = vld1q_f16((const float16_t *)(row + i));
        float16x8_t v1 = vld1q_f16((const float16_t *)(row + i + 8));
        float16x8_t v2 = vld1q_f16((const float16_t *)(row + i + 16));
        float16x8_t v3 = vld1q_f16((const float16_t *)(row + i + 24));
        uint16x8_t m = vorrq_u16(
            vorrq_u16(vcgtq_f16(v0, vbest), vcgtq_f16(v1, vbest)),
            vorrq_u16(vcgtq_f16(v2, vbest), vcgtq_f16(v3, vbest))
        );
        if (__builtin_expect(vmaxvq_u16(m) != 0, 0)) {
            for (int j = 0; j < 32; j++) {
                float v = (float)row[i + j];
                if (v > best_v) { best_v = v; best_i = i + j; }
            }
            vbest = vdupq_n_f16((float16_t)best_v);
        }
    }
    for (; i < V; i++) {
        float v = (float)row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    return best_i;
}
