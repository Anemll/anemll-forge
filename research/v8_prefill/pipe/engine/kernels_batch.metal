// Batched multi-slot decode kernels (appended to kernels.metal at T in {16, 32, 64}).
// Supports B = 1..8 active client slots packed into rows [8*b .. 8*b + 7] of the T-column batch,
// with unified chain8 + tree8 topology per slot and 3D-grid (tg.z = b) single-launch slot batching.

struct BatchSlotMeta {
    uint slot_id;        // slot index 0..maxSlots-1
    uint row0;           // b * 8
    uint ctap_packed[8]; // row t: 4 bytes [tap0..tap3] in 0..10 (0..2 = CS[0..2], 3..10 = qkv[row0 + idx - 3])
    uint parent_packed0; // bytes 0..3: parent[0..3] (0xff = -1 root)
    uint parent_packed1; // bytes 0..3: parent[4..7]
    uint depth_packed0;  // bytes 0..3: depth[0..3] (0..7)
    uint depth_packed1;  // bytes 0..3: depth[4..7]
    uint p0;             // base KV position for this slot
    uint pad;
};

struct BatchCommitMeta {
    uint slot_id;      // slot index 0..maxSlots-1
    uint k;            // accepted count 0..8
    uint path_packed0; // bytes 0..3: path[0..3]
    uint path_packed1; // bytes 0..3: path[4..7]
};

struct BatchSlotAttnPrm {
    uint n;
    uint p0;
    uint ck;
    uint nc;
    uint start[5];
    uint rows[5];
    uint row0;
    uint depth_packed0;
    uint depth_packed1;
    uint pad;
};

struct BatchKvCompactPrm {
    uint p0;
    uint k;
    uint path_packed0;
    uint path_packed1;
    uint start[5];
    uint rows[5];
};

inline int unpack_parent(uint p0, uint p1, uint t) {
    uint b = (t < 4) ? ((p0 >> (8u * t)) & 0xffu) : ((p1 >> (8u * (t - 4u))) & 0xffu);
    return (b == 0xffu) ? -1 : int(b);
}

inline uint unpack_u8(uint p0, uint p1, uint t) {
    return (t < 4) ? ((p0 >> (8u * t)) & 0xffu) : ((p1 >> (8u * (t - 4u))) & 0xffu);
}

// 1. Batched 3D-grid causal conv1d + SiLU + L2-norm Q/K/V across ALL B slots (supports chain8 & tree8 via ctap_packed).
// Grid: (80 head-slots, 8 rows, B slots) x 128 threads.
kernel void gdn_conv_qkv_batch(
    device const float *qkv [[buffer(0)]],
    device const float *cs_all [[buffer(1)]],
    device const float *cw [[buffer(2)]],
    device float *cand_all [[buffer(3)]],
    device float *Q [[buffer(4)]],
    device float *Kh [[buffer(5)]],
    device float *V [[buffer(6)]],
    device const BatchSlotMeta *meta [[buffer(7)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint CD = 10240;
    threadgroup float part[4];
    uint h = g.x, t = g.y, b = g.z;
    BatchSlotMeta m = meta[b];
    uint sid = m.slot_id, row0 = m.row0;
    uint c = h * 128 + d;
    device const float *cs = cs_all + sid * (3u * CD);
    device float *cand_qkv = cand_all + sid * (8u * CD);

    float r0 = qkv[c * T + row0 + t];
    cand_qkv[t * CD + c] = r0;

    uint tp = m.ctap_packed[t];
    uint i0 = tp & 0xffu, i1 = (tp >> 8u) & 0xffu, i2 = (tp >> 16u) & 0xffu, i3 = (tp >> 24u) & 0xffu;
    float rm3 = (i0 < 3u) ? cs[i0 * CD + c] : qkv[c * T + row0 + (i0 - 3u)];
    float rm2 = (i1 < 3u) ? cs[i1 * CD + c] : qkv[c * T + row0 + (i1 - 3u)];
    float rm1 = (i2 < 3u) ? cs[i2 * CD + c] : qkv[c * T + row0 + (i2 - 3u)];
    float cur = (i3 < 3u) ? cs[i3 * CD + c] : qkv[c * T + row0 + (i3 - 3u)];
    float v = silu_f(rm3 * cw[c] + rm2 * cw[CD + c] + rm1 * cw[2 * CD + c] + cur * cw[3 * CD + c]);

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

// 2. Batched 3D-grid exact DeltaNet recurrence across ALL B slots (supports arbitrary tree8 & chain8 with ZERO state copies!).
// Uses exact linear decomposition over immutable initial state S_0 + ancestor updates u_a * (k_a . k_t / q_t).
// Grid: (48 heads, 4 row-blocks, B slots) x 128 threads.
kernel void gdn_rec_batch(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *g [[buffer(3)]],
    device const float *beta [[buffer(4)]],
    device const float *S_all [[buffer(5)]],
    device float *o [[buffer(6)]],
    device float *tape_k_all [[buffer(7)]],
    device float *tape_v_all [[buffer(8)]],
    device float *tape_g_all [[buffer(9)]],
    device float *tape_b_all [[buffer(10)]],
    device const BatchSlotMeta *meta [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float kt[8][128], qt[128];
    threadgroup float red_kk[8][4], red_kq[8][4];
    uint h = tg.x, i = tg.y * 32 + tid / 4, l = tid % 4, kh = h / 3, b = tg.z;
    BatchSlotMeta m = meta[b];
    uint sid = m.slot_id, row0 = m.row0;

    int par[8];
    for (uint t = 0; t < 8; t++) par[t] = unpack_parent(m.parent_packed0, m.parent_packed1, t);

    device const float *S = S_all + sid * (48u * 128u * 128u);
    device float *tape_k = tape_k_all + sid * (16u * 8u * 128u);
    device float *tape_v = tape_v_all + sid * (48u * 8u * 128u);
    device float *tape_g = tape_g_all + sid * (48u * 8u);
    device float *tape_b = tape_b_all + sid * (48u * 8u);

    float s0[32];
    for (uint j = 0; j < 32; j++) s0[j] = S[(h * 128 + i) * 128 + l * 32 + j];

    float u_hist[8], g_hist[8];
    for (uint t = 0; t < 8; t++) {
        uint row = row0 + t;
        float k_in = k[(kh * T + row) * 128 + tid];
        float q_in = q[(kh * T + row) * 128 + tid];
        kt[t][tid] = k_in;
        qt[tid] = q_in;
        if (tg.y == 0 && (h % 3) == 0) {
            tape_k[(kh * 8 + t) * 128 + tid] = k_in;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute k[a] . k[t] and k[a] . q[t] across 128 dims once per threadgroup for all a <= t
        for (uint a = 0; a <= t; a++) {
            float ka = kt[a][tid];
            float skk = simd_sum(ka * k_in);
            float skq = simd_sum(ka * q_in);
            if (sl == 0) {
                red_kk[a][sgi] = skk;
                red_kq[a][sgi] = skq;
            }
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

        float dot0 = 0.0f, out0 = 0.0f;
        for (uint j = 0; j < 32; j++) {
            float sv = s0[j];
            dot0 += sv * kt[t][l * 32 + j];
            out0 += sv * qt[l * 32 + j];
        }
        dot0 = quad_sum(dot0);
        out0 = quad_sum(out0);

        float dec_acc = gt, dot_hist = 0.0f, out_hist = 0.0f;
        int a = par[t];
        while (a >= 0) {
            float kk_at = red_kk[a][0] + red_kk[a][1] + red_kk[a][2] + red_kk[a][3];
            float kq_at = red_kq[a][0] + red_kq[a][1] + red_kq[a][2] + red_kq[a][3];
            float ua = u_hist[a];
            dot_hist += dec_acc * ua * kk_at;
            out_hist += dec_acc * ua * kq_at;
            dec_acc *= g_hist[a];
            a = par[a];
        }
        float dot = dec_acc * dot0 + dot_hist;
        float ut = bt * (vt - dot);
        u_hist[t] = ut;
        g_hist[t] = gt;
        float kq_tt = red_kq[t][0] + red_kq[t][1] + red_kq[t][2] + red_kq[t][3];
        float out = dec_acc * out0 + out_hist + ut * kq_tt;
        if (l == 0) o[(h * T + row) * 128 + i] = out;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3a. Batched exact path-based conv state commit across ALL B slots (supports chain & tree paths!).
// Grid: (40 blocks of 256 channels, B slots) x 256 threads.
kernel void gdn_commit_conv_batch(
    device float *cs_all [[buffer(0)]],
    device const float *cand_all [[buffer(1)]],
    device const BatchCommitMeta *cmeta [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint CD = 10240;
    uint c = tg.x * 256 + tid;
    BatchCommitMeta cm = cmeta[tg.y];
    if (c >= CD || cm.k == 0) return;
    device float *cs = cs_all + cm.slot_id * (3u * CD);
    device const float *cand_qkv = cand_all + cm.slot_id * (8u * CD);
    float seq[11];
    seq[0] = cs[0 * CD + c];
    seq[1] = cs[1 * CD + c];
    seq[2] = cs[2 * CD + c];
    for (uint s = 0; s < cm.k; s++) {
        uint r = unpack_u8(cm.path_packed0, cm.path_packed1, s);
        seq[3 + s] = cand_qkv[r * CD + c];
    }
    cs[0 * CD + c] = seq[cm.k + 0];
    cs[1 * CD + c] = seq[cm.k + 1];
    cs[2 * CD + c] = seq[cm.k + 2];
}

// 3b. Batched exact path-based DeltaNet recurrent state commit across ALL B slots (supports chain & tree paths!).
// Grid: (48 heads, 4 row-blocks, B slots) x 128 threads.
kernel void gdn_commit_rec_batch(
    device float *S_all [[buffer(0)]],
    device const float *tape_k_all [[buffer(1)]],
    device const float *tape_v_all [[buffer(2)]],
    device const float *tape_g_all [[buffer(3)]],
    device const float *tape_b_all [[buffer(4)]],
    device const BatchCommitMeta *cmeta [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    BatchCommitMeta cm = cmeta[tg.z];
    if (cm.k == 0) return;
    threadgroup float kt[128];
    uint h = tg.x, i = tg.y * 32 + tid / 4, l = tid % 4, kh = h / 3;
    uint sid = cm.slot_id;
    device float *S = S_all + sid * (48u * 128u * 128u);
    device const float *tape_k = tape_k_all + sid * (16u * 8u * 128u);
    device const float *tape_v = tape_v_all + sid * (48u * 8u * 128u);
    device const float *tape_g = tape_g_all + sid * (48u * 8u);
    device const float *tape_b = tape_b_all + sid * (48u * 8u);

    float s[32];
    for (uint j = 0; j < 32; j++) s[j] = S[(h * 128 + i) * 128 + l * 32 + j];
    for (uint step = 0; step < cm.k; step++) {
        uint t = unpack_u8(cm.path_packed0, cm.path_packed1, step);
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

// 4. Per-slot attention prep: RMSNorm Q/K, partial RoPE at p0 + depth[t] (supports chain & tree8!),
//    INT8 Q -> Q8[24][8][256] / QS[24][8], and INT8 K/V + fp16 scales into KV8 cache at p0 + t.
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
            uint depth_t = unpack_u8(p.depth_packed0, p.depth_packed1, t);
            uint rope_pos = p.p0 + depth_t;
            float c = cs[(rope_pos * 64 + d) * 2];
            float sn = cs[(rope_pos * 64 + d) * 2 + 1];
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

// 4b. In-place GPU KV8 compaction for branched tree accept: copies p0 + path[step] -> p0 + step (step = 1..k-1).
// Ascending step order is safe in-place because path[step] >= step (topological order).
// Grid: (4 KV heads) x 256 threads.
kernel void kv8_compact_slot(
    device int8_t *K0 [[buffer(0)]], device int8_t *K1 [[buffer(1)]], device int8_t *K2 [[buffer(2)]],
    device int8_t *K3 [[buffer(3)]], device int8_t *K4 [[buffer(4)]],
    device half *KS0 [[buffer(5)]], device half *KS1 [[buffer(6)]], device half *KS2 [[buffer(7)]],
    device half *KS3 [[buffer(8)]], device half *KS4 [[buffer(9)]],
    device int8_t *V0 [[buffer(10)]], device int8_t *V1 [[buffer(11)]], device int8_t *V2 [[buffer(12)]],
    device int8_t *V3 [[buffer(13)]], device int8_t *V4 [[buffer(14)]],
    device half *VS0 [[buffer(15)]], device half *VS1 [[buffer(16)]], device half *VS2 [[buffer(17)]],
    device half *VS3 [[buffer(18)]], device half *VS4 [[buffer(19)]],
    constant BatchKvCompactPrm &p [[buffer(20)]],
    uint kh [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    for (uint step = 1; step < p.k; step++) {
        uint src_row = unpack_u8(p.path_packed0, p.path_packed1, step);
        if (src_row == step) continue;
        uint sp = p.p0 + src_row, dp = p.p0 + step;
        uint ssg = 0, dsg = 0;
        for (uint i = 1; i < 5; ++i) {
            if (p.rows[i] && sp >= p.start[i]) ssg = i;
            if (p.rows[i] && dp >= p.start[i]) dsg = i;
        }
        uint sR = p.rows[ssg], sr = sp - p.start[ssg];
        uint dR = p.rows[dsg], dr = dp - p.start[dsg];

        device int8_t *Ks = ssg == 0 ? K0 : ssg == 1 ? K1 : ssg == 2 ? K2 : ssg == 3 ? K3 : K4;
        device int8_t *Kd = dsg == 0 ? K0 : dsg == 1 ? K1 : dsg == 2 ? K2 : dsg == 3 ? K3 : K4;
        Kd[kh * 256 * dR + d * dR + dr] = Ks[kh * 256 * sR + d * sR + sr];

        device int8_t *Vs = ssg == 0 ? V0 : ssg == 1 ? V1 : ssg == 2 ? V2 : ssg == 3 ? V3 : V4;
        device int8_t *Vd = dsg == 0 ? V0 : dsg == 1 ? V1 : dsg == 2 ? V2 : dsg == 3 ? V3 : V4;
        Vd[(kh * dR + dr) * 256 + d] = Vs[(kh * sR + sr) * 256 + d];

        if (d == 0) {
            device half *KSs = ssg == 0 ? KS0 : ssg == 1 ? KS1 : ssg == 2 ? KS2 : ssg == 3 ? KS3 : KS4;
            device half *KSd = dsg == 0 ? KS0 : dsg == 1 ? KS1 : dsg == 2 ? KS2 : dsg == 3 ? KS3 : KS4;
            KSd[kh * dR + dr] = KSs[kh * sR + sr];

            device half *VSs = ssg == 0 ? VS0 : ssg == 1 ? VS1 : ssg == 2 ? VS2 : ssg == 3 ? VS3 : VS4;
            device half *VSd = dsg == 0 ? VS0 : dsg == 1 ? VS1 : dsg == 2 ? VS2 : dsg == 3 ? VS3 : VS4;
            VSd[kh * dR + dr] = VSs[kh * sR + sr];
        }
        threadgroup_barrier(mem_flags::mem_device);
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

// 6b. Arbitrary-stride fp16 [C][stride] (ANE dvb_B{S} IOSurface) -> packed fp32 [C][T], zeroing t >= validT.
kernel void from_half_stride_param(
    device const half *x [[buffer(0)]],
    device float *outT [[buffer(1)]],
    constant uint &stride [[buffer(2)]],
    constant uint &validT [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    uint c = i / T, t = i % T;
    outT[i] = t < validT ? float(x[c * stride + t]) : 0.0f;
}

// 6c. Batched ANE-split attention prep & combine (for V8DecBatch: ANE dva/dvba/dvb + GPU KV8 attention).
// ANE output strides in halves: q/g [24][S*8][256], kt/vt [4][S*8][256], o [1][6144][1][S*8].
struct DecSlotStrides {
    uint qh, qt, kh, kt, vh, vt, gh, gt, oc, t_off;
};

// Grid: (32 heads: 24 q + 4 k + 4 v, 8 rows) x 256 threads per slot.
kernel void dec_prep_ane_slot(
    device const half *qh [[buffer(0)]],
    device const half *kt [[buffer(1)]],
    device const half *vt [[buffer(2)]],
    device int8_t *Q8 [[buffer(3)]],
    device float *QS [[buffer(4)]],
    device int8_t *K0 [[buffer(5)]], device int8_t *K1 [[buffer(6)]],
    device int8_t *K2 [[buffer(7)]], device int8_t *K3 [[buffer(8)]],
    device int8_t *K4 [[buffer(9)]],
    device half *KS0 [[buffer(10)]], device half *KS1 [[buffer(11)]],
    device half *KS2 [[buffer(12)]], device half *KS3 [[buffer(13)]],
    device half *KS4 [[buffer(14)]],
    device int8_t *V0 [[buffer(15)]], device int8_t *V1 [[buffer(16)]],
    device int8_t *V2 [[buffer(17)]], device int8_t *V3 [[buffer(18)]],
    device int8_t *V4 [[buffer(19)]],
    device half *VS0 [[buffer(20)]], device half *VS1 [[buffer(21)]],
    device half *VS2 [[buffer(22)]], device half *VS3 [[buffer(23)]],
    device half *VS4 [[buffer(24)]],
    constant BatchSlotAttnPrm &p [[buffer(25)]],
    constant DecSlotStrides &st [[buffer(26)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float part[8];
    uint h = g.x, t = g.y, rt = st.t_off + t;
    float v = h < 24
        ? float(qh[h * st.qh + rt * st.qt + d])
        : h < 28
            ? float(kt[(h - 24) * st.kh + rt * st.kt + d])
            : float(vt[(h - 28) * st.vh + rt * st.vt + d]);
    float am = simd_max(fabs(v));
    if (sl == 0) part[sgi] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = part[0];
    for (uint i = 1; i < 8; i++) m = max(m, part[i]);
    if (h < 24) {
        float sq = m > 0.0f ? m / 127.0f : 1.0f;
        Q8[(h * 8 + t) * 256 + d] = int8_t(clamp(rint(v / sq), -127.0f, 127.0f));
        if (d == 0) QS[h * 8 + t] = sq * 0.0625f;
        return;
    }
    uint pos = p.p0 + t, sg = 0;
    for (uint i = 1; i < 5; ++i) if (p.rows[i] && pos >= p.start[i]) sg = i;
    uint R = p.rows[sg], r = pos - p.start[sg];
    half sc = half(max(m / 127.0f, 1e-6f));
    int8_t code = int8_t(clamp(rint(precise::divide(v, float(sc))), -127.0f, 127.0f));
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

// Merge dec_attn_r4 chunks for one slot, multiply by sigmoid(gate) from ANE gt, write into ANE o IOSurface.
// Grid: (256, 48, 4) threads (256/tg).
kernel void dec_combine_gate_ane_slot(
    device const float *OP [[buffer(0)]],
    device const float *MP [[buffer(1)]],
    device const float *LP [[buffer(2)]],
    device half *o [[buffer(3)]],
    constant BatchSlotAttnPrm &p [[buffer(4)]],
    device const half *gt [[buffer(5)]],
    constant DecSlotStrides &st [[buffer(6)]],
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
    uint rt = st.t_off + t;
    float gv = float(gt[h * st.gh + rt * st.gt + d]);
    o[(h * 256 + d) * st.oc + rt] = half((num / den) / (1.0f + exp(-gv)));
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

// 8a. Batched GPU LM head (4-bit global-LUT tile-major [V/32][K/64][64][16] x INT8 activations -> [T][V] fp16).
// Streams the 606 MiB vocab projection ONCE across ALL B slots (T in {16, 32, 64}).
// Grid: (V / 32) threadgroups x 128 threads.
kernel void lm_head_lut4_i8(
    device const uchar *w4 [[buffer(0)]],
    device const int8_t *x8 [[buffer(1)]],
    device const float *xs [[buffer(2)]],
    device const float *scale [[buffer(3)]],
    device const float *lut [[buffer(4)]],
    device half *out [[buffer(5)]],
    constant uint &V [[buffer(6)]],
    constant uint &K [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TM = 32, KS = 64;
    threadgroup int8_t W[2 * KS * TM] __attribute__((aligned(16)));
    threadgroup int8_t PAL8[16];
    threadgroup ushort PAL2[256];
    threadgroup float psc_tg;

    if (tid == 0) {
        float m = 0.0f;
        for (uint i = 0; i < 16; i++) m = max(m, fabs(lut[i]));
        psc_tg = (m > 0.0f) ? (m / 127.0f) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float psc = psc_tg;
    if (tid < 16) {
        PAL8[tid] = int8_t(clamp(rint(lut[tid] / psc), -127.0f, 127.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256; i += 128) {
        PAL2[i] = ushort(uchar(PAL8[i & 15u])) | ushort(ushort(uchar(PAL8[i >> 4u])) << 8u);
    }

    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA0(W, dextents<int32_t, 2>(TM, KS));
    constexpr auto d = matmul2d_descriptor(TM, T, KS, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cI = op.template get_destination_cooperative_tensor<decltype(tA0), tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>, int32_t>();
    auto cF = op.template get_destination_cooperative_tensor<decltype(tA0), tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>, float>();
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) if (cF.is_valid_element(i)) { cF[i] = 0.0f; cI[i] = 0; }

    uint kt_n = K / KS;
    device const uchar *row_base = w4 + size_t(tg) * size_t(kt_n) * 1024ul;
    uint c_loc = tid >> 1u, hr = tid & 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Preload tile 0 into half 0
    {
        uint2 pk = *(device const uint2 *)(row_base + tid * 8u);
        uint4 o = uint4(
            uint(PAL2[pk.x & 0xffu]) | (uint(PAL2[(pk.x >> 8u) & 0xffu]) << 16u),
            uint(PAL2[(pk.x >> 16u) & 0xffu]) | (uint(PAL2[(pk.x >> 24u) & 0xffu]) << 16u),
            uint(PAL2[pk.y & 0xffu]) | (uint(PAL2[(pk.y >> 8u) & 0xffu]) << 16u),
            uint(PAL2[(pk.y >> 16u) & 0xffu]) | (uint(PAL2[(pk.y >> 24u) & 0xffu]) << 16u)
        );
        *(threadgroup uint4 *)(W + c_loc * TM + hr * 16u) = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0; kt < kt_n; kt++) {
        uint k0 = kt * KS;
        tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tAc(W + (kt & 1u) * (KS * TM), dextents<int32_t, 2>(TM, KS));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB((device int8_t *)x8 + k0 * T, dextents<int32_t, 2>(T, KS));
        op.run(tAc, tB, cI);
        if (kt + 1u < kt_n) {
            uint2 pk = *(device const uint2 *)(row_base + size_t(kt + 1u) * 1024ul + tid * 8u);
            uint4 o = uint4(
                uint(PAL2[pk.x & 0xffu]) | (uint(PAL2[(pk.x >> 8u) & 0xffu]) << 16u),
                uint(PAL2[(pk.x >> 16u) & 0xffu]) | (uint(PAL2[(pk.x >> 24u) & 0xffu]) << 16u),
                uint(PAL2[pk.y & 0xffu]) | (uint(PAL2[(pk.y >> 8u) & 0xffu]) << 16u),
                uint(PAL2[(pk.y >> 16u) & 0xffu]) | (uint(PAL2[(pk.y >> 24u) & 0xffu]) << 16u)
            );
            *(threadgroup uint4 *)(W + ((kt + 1u) & 1u) * (KS * TM) + c_loc * TM + hr * 16u) = o;
        }
        if ((k0 + KS) % 1024u == 0u) {
            uint blk = k0 / 1024u;
            for (uint16_t i = 0; i < cI.get_capacity(); ++i) {
                if (!cI.is_valid_element(i)) continue;
                auto ix = cI.get_multidimensional_index(i);
                cF[i] += float(cI[i]) * xs[blk * T + ix[0]];
                cI[i] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (!cF.is_valid_element(i)) continue;
        auto ix = cF.get_multidimensional_index(i);
        uint t = ix[0], v = tg * TM + ix[1];
        out[size_t(t) * size_t(V) + size_t(v)] = half(cF[i] * psc * scale[v]);
    }
}

// 8b. Exact FP16-palette variant of batched GPU LM head (zero quantization vs ANE head_T8).
kernel void lm_head_lut4_f16(
    device const uchar *w4 [[buffer(0)]],
    device const half *x16 [[buffer(1)]],
    device const float *scale [[buffer(2)]],
    device const float *lut [[buffer(3)]],
    device half *out [[buffer(4)]],
    constant uint &V [[buffer(5)]],
    constant uint &K [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint TM = 32, KS = 64;
    threadgroup half W[2 * KS * TM] __attribute__((aligned(16)));
    threadgroup half PAL[16];
    threadgroup half2 PAL2[256];

    if (tid < 16) PAL[tid] = half(lut[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 256; i += 128) {
        PAL2[i] = half2(PAL[i & 15u], PAL[i >> 4u]);
    }

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA0(W, dextents<int32_t, 2>(TM, KS));
    constexpr auto d = matmul2d_descriptor(TM, T, KS, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto cF = op.template get_destination_cooperative_tensor<decltype(tA0), tensor<device half, dextents<int32_t, 2>, tensor_inline>, float>();
    for (uint16_t i = 0; i < cF.get_capacity(); ++i) if (cF.is_valid_element(i)) cF[i] = 0.0f;

    uint kt_n = K / KS;
    device const uchar *row_base = w4 + size_t(tg) * size_t(kt_n) * 1024ul;
    uint c_loc = tid >> 1u, hr = tid & 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint2 pk = *(device const uint2 *)(row_base + tid * 8u);
        threadgroup half2 *dst = (threadgroup half2 *)(W + c_loc * TM + hr * 16u);
        dst[0] = PAL2[pk.x & 0xffu];
        dst[1] = PAL2[(pk.x >> 8u) & 0xffu];
        dst[2] = PAL2[(pk.x >> 16u) & 0xffu];
        dst[3] = PAL2[(pk.x >> 24u) & 0xffu];
        dst[4] = PAL2[pk.y & 0xffu];
        dst[5] = PAL2[(pk.y >> 8u) & 0xffu];
        dst[6] = PAL2[(pk.y >> 16u) & 0xffu];
        dst[7] = PAL2[(pk.y >> 24u) & 0xffu];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0; kt < kt_n; kt++) {
        uint k0 = kt * KS;
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tAc(W + (kt & 1u) * (KS * TM), dextents<int32_t, 2>(TM, KS));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half *)x16 + k0 * T, dextents<int32_t, 2>(T, KS));
        op.run(tAc, tB, cF);
        if (kt + 1u < kt_n) {
            uint2 pk = *(device const uint2 *)(row_base + size_t(kt + 1u) * 1024ul + tid * 8u);
            threadgroup half2 *dst = (threadgroup half2 *)(W + ((kt + 1u) & 1u) * (KS * TM) + c_loc * TM + hr * 16u);
            dst[0] = PAL2[pk.x & 0xffu];
            dst[1] = PAL2[(pk.x >> 8u) & 0xffu];
            dst[2] = PAL2[(pk.x >> 16u) & 0xffu];
            dst[3] = PAL2[(pk.x >> 24u) & 0xffu];
            dst[4] = PAL2[pk.y & 0xffu];
            dst[5] = PAL2[(pk.y >> 8u) & 0xffu];
            dst[6] = PAL2[(pk.y >> 16u) & 0xffu];
            dst[7] = PAL2[(pk.y >> 24u) & 0xffu];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < cF.get_capacity(); ++i) {
        if (!cF.is_valid_element(i)) continue;
        auto ix = cF.get_multidimensional_index(i);
        uint t = ix[0], v = tg * TM + ix[1];
        out[size_t(t) * size_t(V) + size_t(v)] = half(cF[i] * scale[v]);
    }
}
