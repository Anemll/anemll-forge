// Batched multi-slot decode kernels (appended to kernels.metal at T = 64).
// Supports B = 1..8 active client slots packed into rows [8*s .. 8*s + 7] of the T = 64 batch.
// Every projection (rms_fwht4, lut_gemm, dense_splitk, lowrank, gdn_norm_fwht4, out) runs ONCE across all B slots;
// these kernels handle per-slot GDN state (non-destructive during verify + exact k-step commit) and per-slot KV8
// attention prep / combine (reusing dec_attn_r4 from dec_kernels_tree.metal verbatim).

struct BatchSlotAttnPrm {
    uint n;
    uint p0;
    uint ck;
    uint nc;
    uint start[5];
    uint rows[5];
    uint row0;
    uint pad;
};

// 1. Per-slot causal conv1d + SiLU + L2-norm Q/K/V, reading CS[slot] read-only and saving raw inputs into cand_qkv.
// Grid: (80 head-slots, 8 tokens) x 128 threads.
kernel void gdn_conv_qkv_slot(
    device const float *qkv [[buffer(0)]],
    device const float *cs [[buffer(1)]],
    device const float *cw [[buffer(2)]],
    device float *cand_qkv [[buffer(3)]],
    device float *Q [[buffer(4)]],
    device float *Kh [[buffer(5)]],
    device float *V [[buffer(6)]],
    constant uint &row0 [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint CD = 10240;
    threadgroup float part[4];
    uint h = g.x, t = g.y;
    uint c = h * 128 + d;
    float r0 = qkv[c * T + row0 + t];
    cand_qkv[t * CD + c] = r0;
    float rm1 = (t >= 1) ? qkv[c * T + row0 + t - 1] : cs[(t + 2) * CD + c];
    float rm2 = (t >= 2) ? qkv[c * T + row0 + t - 2] : cs[(t + 1) * CD + c];
    float rm3 = (t >= 3) ? qkv[c * T + row0 + t - 3] : cs[t * CD + c];
    float v = silu_f(rm3 * cw[c] + rm2 * cw[CD + c] + rm1 * cw[2 * CD + c] + r0 * cw[3 * CD + c]);
    uint row = row0 + t;
    if (h < 32) {
        float s = simd_sum(v * v);
        if (sl == 0) part[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r = rsqrt(part[0] + part[1] + part[2] + part[3] + 1e-6f);
        if (h < 16) Q[(h * T + row) * 128 + d] = v * r * rsqrt(128.0f);
        else Kh[((h - 16) * T + row) * 128 + d] = v * r;
    } else {
        V[((h - 32) * T + row) * 128 + d] = v;
    }
}

// 2. Per-slot DeltaNet recurrence over 8 verify rows: reads S[slot] read-only (non-destructive for speculative rollback),
//    writes O for rows [row0 .. row0+7], and records the 8-step (K, V, G, B) tape for exact k-step commit.
// Grid: (48 heads, 4 row-blocks) x 128 threads.
kernel void gdn_rec_slot(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *g [[buffer(3)]],
    device const float *beta [[buffer(4)]],
    device const float *S [[buffer(5)]],
    device float *o [[buffer(6)]],
    device float *tape_k [[buffer(7)]],
    device float *tape_v [[buffer(8)]],
    device float *tape_g [[buffer(9)]],
    device float *tape_b [[buffer(10)]],
    constant uint &row0 [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float kt[128], qt[128];
    uint h = tg.x, i = tg.y * 32 + tid / 4, l = tid % 4, kh = h / 3;
    float s[32];
    for (uint j = 0; j < 32; j++) s[j] = S[(h * 128 + i) * 128 + l * 32 + j];
    for (uint t = 0; t < 8; t++) {
        uint row = row0 + t;
        float k_in = k[(kh * T + row) * 128 + tid];
        float q_in = q[(kh * T + row) * 128 + tid];
        kt[tid] = k_in;
        qt[tid] = q_in;
        if (tg.y == 0 && (h % 3) == 0) {
            tape_k[(kh * 8 + t) * 128 + tid] = k_in;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gt = g[h * T + row];
        float bt = beta[h * T + row];
        float vt = v[(h * T + row) * 128 + i];
        if (tg.y == 0 && tid == 0) {
            tape_g[h * 8 + t] = gt;
            tape_b[h * 8 + t] = bt;
        }
        if (l == 0) {
            tape_v[(h * 8 + t) * 128 + i] = vt;
        }
        float dot = 0.0f;
        for (uint j = 0; j < 32; j++) { s[j] *= gt; dot += s[j] * kt[l * 32 + j]; }
        dot = quad_sum(dot);
        float u = bt * (vt - dot), out = 0.0f;
        for (uint j = 0; j < 32; j++) { s[j] += u * kt[l * 32 + j]; out += s[j] * qt[l * 32 + j]; }
        out = quad_sum(out);
        if (l == 0) o[(h * T + row) * 128 + i] = out;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3a. Exact k-step conv state commit for a single slot (k in 0..8).
// Grid: 10240 threads (256/tg).
kernel void gdn_commit_conv_slot(
    device float *cs [[buffer(0)]],
    device const float *cand_qkv [[buffer(1)]],
    constant uint &k [[buffer(2)]],
    uint c [[thread_position_in_grid]]
) {
    const uint CD = 10240;
    if (c >= CD || k == 0) return;
    float seq[11];
    seq[0] = cs[0 * CD + c];
    seq[1] = cs[1 * CD + c];
    seq[2] = cs[2 * CD + c];
    for (uint t = 0; t < k; t++) seq[3 + t] = cand_qkv[t * CD + c];
    cs[0 * CD + c] = seq[k + 0];
    cs[1 * CD + c] = seq[k + 1];
    cs[2 * CD + c] = seq[k + 2];
}

// 3b. Exact k-step DeltaNet recurrent state commit for a single slot (k in 0..8).
// Grid: (48 heads, 4 row-blocks) x 128 threads.
kernel void gdn_commit_rec_slot(
    device float *S [[buffer(0)]],
    device const float *tape_k [[buffer(1)]],
    device const float *tape_v [[buffer(2)]],
    device const float *tape_g [[buffer(3)]],
    device const float *tape_b [[buffer(4)]],
    constant uint &k [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (k == 0) return;
    threadgroup float kt[128];
    uint h = tg.x, i = tg.y * 32 + tid / 4, l = tid % 4, kh = h / 3;
    float s[32];
    for (uint j = 0; j < 32; j++) s[j] = S[(h * 128 + i) * 128 + l * 32 + j];
    for (uint t = 0; t < k; t++) {
        kt[tid] = tape_k[(kh * 8 + t) * 128 + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gt = tape_g[h * 8 + t];
        float bt = tape_b[h * 8 + t];
        float vt = tape_v[(h * 8 + t) * 128 + i];
        float dot = 0.0f;
        for (uint j = 0; j < 32; j++) { s[j] *= gt; dot += s[j] * kt[l * 32 + j]; }
        dot = quad_sum(dot);
        float u = bt * (vt - dot);
        for (uint j = 0; j < 32; j++) { s[j] += u * kt[l * 32 + j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 32; j++) S[(h * 128 + i) * 128 + l * 32 + j] = s[j];
}

// 4. Per-slot attention prep: RMSNorm Q/K, partial RoPE at p0 + t, INT8 Q -> Q8[24][8][256] / QS[24][8],
//    and INT8 K/V + fp16 scales directly into the slot's segmented KV8 cache (bit-exact with dec_prep).
// Grid: (32 heads: 24 q + 4 k + 4 v, 8 rows) x 256 threads.
kernel void attn_prep_slot(
    device const float *qg [[buffer(0)]],
    device const float *kp [[buffer(1)]],
    device const float *vp [[buffer(2)]],
    device const float *qn [[buffer(3)]],
    device const float *kn [[buffer(4)]],
    device const float *cs [[buffer(5)]],
    device int8_t *Q8 [[buffer(6)]],
    device float *QS [[buffer(7)]],
    device int8_t *K0 [[buffer(8)]], device int8_t *K1 [[buffer(9)]], device int8_t *K2 [[buffer(10)]],
    device int8_t *K3 [[buffer(11)]], device int8_t *K4 [[buffer(12)]],
    device half *KS0 [[buffer(13)]], device half *KS1 [[buffer(14)]], device half *KS2 [[buffer(15)]],
    device half *KS3 [[buffer(16)]], device half *KS4 [[buffer(17)]],
    device int8_t *V0 [[buffer(18)]], device int8_t *V1 [[buffer(19)]], device int8_t *V2 [[buffer(20)]],
    device int8_t *V3 [[buffer(21)]], device int8_t *V4 [[buffer(22)]],
    device half *VS0 [[buffer(23)]], device half *VS1 [[buffer(24)]], device half *VS2 [[buffer(25)]],
    device half *VS3 [[buffer(26)]], device half *VS4 [[buffer(27)]],
    constant BatchSlotAttnPrm &p [[buffer(28)]],
    constant float &eps [[buffer(29)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float part[8], buf[256];
    uint h = g.x, t = g.y;
    uint row = p.row0 + t;
    float v;
    if (h < 24) v = qg[(h * 512 + d) * T + row];
    else if (h < 28) v = kp[((h - 24) * 256 + d) * T + row];
    else v = vp[((h - 28) * 256 + d) * T + row];

    if (h < 28) {
        float s = simd_sum(v * v);
        if (sl == 0) part[sgi] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += part[i];
        v = v * rsqrt(tot / 256.0f + eps) * (h < 24 ? qn[d] : kn[d]);
        buf[d] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < 64) {
            uint pos = p.p0 + t;
            float c = cs[(pos * 64 + d) * 2];
            float sn = cs[(pos * 64 + d) * 2 + 1];
            float rot = d < 32 ? -buf[d + 32] : buf[d - 32];
            v = buf[d] * c + rot * sn;
        }
        if (h < 24) {
            float am = simd_max(fabs(v));
            if (sl == 0) part[sgi] = am;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mq = part[0];
            for (uint i = 1; i < 8; i++) mq = max(mq, part[i]);
            float sq = mq > 0.0f ? mq / 127.0f : 1.0f;
            Q8[(h * 8 + t) * 256 + d] = int8_t(clamp(rint(v / sq), -127.0f, 127.0f));
            if (d == 0) QS[h * 8 + t] = sq * 0.0625f;
            return;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float hv = float(half(v));
    float am = simd_max(fabs(hv));
    if (sl == 0) part[sgi] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = part[0];
    for (uint i = 1; i < 8; i++) m = max(m, part[i]);
    uint pos = p.p0 + t, sg = 0;
    for (uint i = 1; i < 5; ++i) if (p.rows[i] && pos >= p.start[i]) sg = i;
    uint R = p.rows[sg], r = pos - p.start[sg];
    half sc = half(max(m / 127.0f, 1e-6f));
    int8_t code = int8_t(clamp(rint(precise::divide(hv, float(sc))), -127.0f, 127.0f));
    if (h < 28) {
        uint kh = h - 24;
        device int8_t *K = sg == 0 ? K0 : sg == 1 ? K1 : sg == 2 ? K2 : sg == 3 ? K3 : K4;
        device half *KS = sg == 0 ? KS0 : sg == 1 ? KS1 : sg == 2 ? KS2 : sg == 3 ? KS3 : KS4;
        K[kh * 256 * R + d * R + r] = code;
        if (d == 0) KS[kh * R + r] = sc;
    } else {
        uint vh = h - 28;
        device int8_t *V = sg == 0 ? V0 : sg == 1 ? V1 : sg == 2 ? V2 : sg == 3 ? V3 : V4;
        device half *VS = sg == 0 ? VS0 : sg == 1 ? VS1 : sg == 2 ? VS2 : sg == 3 ? VS3 : VS4;
        V[(vh * R + r) * 256 + d] = code;
        if (d == 0) VS[vh * R + r] = sc;
    }
}

// 5. Merge dec_attn_r4 chunks for one slot, multiply by sigmoid(gate) from BIG, write into ON[6144][T] at row0 + t.
// Grid: (256, 48, 4) threads (256/tg).
kernel void dec_combine_gate_batch(
    device const float *OP [[buffer(0)]],
    device const float *MP [[buffer(1)]],
    device const float *LP [[buffer(2)]],
    device const float *qg [[buffer(3)]],
    device float *ON [[buffer(4)]],
    constant BatchSlotAttnPrm &p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint M = 16, QSP = 3;
    uint d = gid.x, j = gid.y, gh = gid.z;
    uint qi = j / M, r = j % M, h = gh * 6 + j / 8, t = j % 8;
    float Mx = -INFINITY;
    for (uint c = 0; c < p.nc; ++c) Mx = max(Mx, MP[((gh * p.nc + c) * QSP + qi) * M + r]);
    float num = 0.0f, den = 0.0f;
    for (uint c = 0; c < p.nc; ++c) {
        uint s = (gh * p.nc + c) * QSP + qi;
        float mc = MP[s * M + r];
        if (mc == -INFINITY) continue;
        float w = exp(mc - Mx);
        num += w * OP[(s * M + r) * 256 + d];
        den += w * LP[s * M + r];
    }
    uint row = p.row0 + t;
    float gv = qg[(h * 512 + 256 + d) * T + row];
    ON[(h * 256 + d) * T + row] = (num / den) / (1.0f + exp(-gv));
}

// 6. Strided fp16 [C][64] (ANE ffn_L IOSurface) <-> packed fp32 [C][T] (T = 16, 32, or 64).
kernel void from_half_strided(
    device const half *x64 [[buffer(0)]],
    device float *outT [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    uint c = i / T, t = i % T;
    outT[i] = float(x64[c * 64 + t]);
}

kernel void to_half_strided(
    device const float *inT [[buffer(0)]],
    device half *out64 [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    uint c = i / T, t = i % T;
    out64[c * 64 + t] = half(inT[i]);
}

// 7. Per-1024-channel-block INT8 activation quantization generalized for T in {16, 32, 64}.
// Grid: (C / 1024, T / min(T, 32)), 256 threads.
kernel void quant8_blk_t(
    device const half *x [[buffer(0)]],
    device int8_t *x8 [[buffer(1)]],
    device float *xs [[buffer(2)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TW = (T < 32) ? T : 32;
    constexpr uint CG = 256 / TW;
    constexpr uint NJ = 1024 / CG;
    threadgroup float m8[16][32];
    uint b = g.x, tt = tid % TW, t = g.y * TW + tt, cg = tid / TW;
    float m = 0.0f;
    for (uint j = 0; j < NJ; j++) {
        m = max(m, abs(float(x[(b * 1024 + cg + CG * j) * T + t])));
    }
    m8[cg][tt] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mm = 0.0f;
    for (uint q = 0; q < CG; q++) mm = max(mm, m8[q][tt]);
    float sc = mm > 0.0f ? mm / 127.0f : 1.0f;
    float inv = 1.0f / sc;
    if (cg == 0) xs[b * T + t] = sc;
    for (uint j = 0; j < NJ; j++) {
        uint e = (b * 1024 + cg + CG * j) * T + t;
        x8[e] = int8_t(rint(float(x[e]) * inv));
    }
}
