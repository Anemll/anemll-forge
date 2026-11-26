// Arch 3A TP2 v2 Runtime (Metal 4.1 + Core AI mode 2 bonded + Real ibverbs UC RDMA AllReduce):
//   - Real-prompt p0=256 non-zero GDN state + branched tree8 verify + non-prefix GDN commit parity
//   - Full p0=8192 multi-chunk (nc=8) branched tree8 INT8 KV attention parity
//   - Real Metal 4.1 VQ3 2x64+pcs 6-bit packed GPU FFN slice co-executing with Core AI ANE_6K
//   - Supports both Base (lr=64 Attn, lr=0 FFN) and Super-Adapter sa_p64 (lr=192 Attn, lr=96 FFN)
//   - Supports T=8 and T=16, Rank 0 (6K ANE + 2K GPU) and Rank 1 (6K ANE + 3K GPU)
//   - Real two-Mac ibverbs UC RDMA AllReduce (--rdma-tp2) + same-executable cache delete (--delete-cache)
//
// Build:
//   xcrun clang -O3 -Wall -fobjc-arc -framework Foundation -framework Metal -lrdma -o tp2_arch3a_v2 tp2_arch3a_v2.m
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <arm_neon.h>
#import <arpa/inet.h>
#import <dlfcn.h>
#import <errno.h>
#import <infiniband/verbs.h>
#import <mach/mach.h>
#import <mach/mach_time.h>
#import <math.h>
#import <netinet/in.h>
#import <netinet/tcp.h>
#import <pthread.h>
#import <stdatomic.h>
#import <stdint.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>
#import <sys/mman.h>
#import <sys/socket.h>
#import <sys/stat.h>
#import <fcntl.h>
#import <unistd.h>

#define HID 5120
#define LMAX 98304
#define RDMA_RING 4
#define RDMA_SEND_ID 0xffffffffULL
#define SHM_SLOT_BYTES 262144

typedef struct {
    _Atomic uint64_t cmd_seq;
    uint8_t pad0[56];
    _Atomic uint64_t ack_seq;
    uint8_t pad1[56];
    _Atomic uint64_t rel_seq;
    uint8_t pad2[56];
    _Atomic uint32_t cmd_op;
    _Atomic uint32_t cmd_bytes;
    _Atomic uint32_t recv_slot;
    _Atomic uint32_t ready;
    uint8_t pad3[16384 - 208];
    uint8_t send_buf[SHM_SLOT_BYTES];
    uint8_t recv_buf[RDMA_RING][SHM_SLOT_BYTES];
} Tp2Shm;

static mach_timebase_info_data_t g_tb;
static double now_us(void) { return (double)mach_absolute_time() * g_tb.numer / g_tb.denom / 1e3; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "tp2_arch3a_v2: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap); exit(1);
}

// ---- Core AI C Bridge ----------------------------------------------------------------------------------------------
typedef void *(*fn_model_load)(const char *, int32_t, int32_t, char *, int32_t);
typedef void *(*fn_func_load)(void *, const char *, char *, int32_t);
typedef int32_t (*fn_func_desc)(void *, char *, int32_t);
typedef void *(*fn_buf_create)(int32_t, int32_t, const int64_t *, const int64_t *, char *, int32_t);
typedef void *(*fn_buf_addr)(void *);
typedef void *(*fn_bind_create)(void *, int32_t, const char **, void **, int32_t, const char **, void **,
                                int32_t, const char **, void **, char *, int32_t);
typedef int32_t (*fn_run)(int32_t, void **, double *, char *, int32_t);
typedef int32_t (*fn_cache_del)(const char *, char *, long);

static struct {
    void *h;
    fn_model_load model_load;
    fn_func_load func_load;
    fn_func_desc func_desc;
    fn_buf_create buf_create;
    fn_buf_addr buf_addr;
    fn_bind_create bind_create;
    fn_run run;
} CAI;

static void loadCAI(const char *dylib) {
    if (CAI.h) return;
    CAI.h = dlopen(dylib, RTLD_NOW | RTLD_GLOBAL);
    if (!CAI.h) die("dlopen %s: %s", dylib, dlerror());
    CAI.model_load = dlsym(CAI.h, "cai_model_load");
    CAI.func_load = dlsym(CAI.h, "cai_function_load");
    CAI.func_desc = dlsym(CAI.h, "cai_function_describe");
    CAI.buf_create = dlsym(CAI.h, "cai_buffer_create");
    CAI.buf_addr = dlsym(CAI.h, "cai_buffer_address");
    CAI.bind_create = dlsym(CAI.h, "cai_binding_create");
    CAI.run = dlsym(CAI.h, "cai_run");
}

static void parse4(const char *p, int64_t out[4]) {
    p = strchr(p, '['); p++;
    for (int i = 0; i < 4; i++) {
        while (*p == ' ' || *p == ',') p++;
        out[i] = strtoll(p, (char **)&p, 10);
    }
}
static void describeIO(void *fn, const char *sec, int64_t sh[4], int64_t st[4]) {
    int n = CAI.func_desc(fn, NULL, 0);
    char *b = calloc(n + 32, 1); CAI.func_desc(fn, b, n + 32);
    char key[32]; snprintf(key, sizeof key, "\"%s\"", sec);
    char *s = strstr(b, key);
    parse4(strstr(s, "\"shape\""), sh);
    parse4(strstr(s, "\"strides\""), st);
    free(b);
}

typedef struct {
    void *fn[4], *x[4], *y[4], *bind[4];
    int64_t xst[4][4], yst[4][4];
    int T;
} ANE4;

static void loadANE4FromModel(void *m, ANE4 *a, const char *suffix, int T) {
    char err[2048];
    a->T = T;
    for (int i = 0; i < 4; i++) {
        char nm[64];
        snprintf(nm, sizeof nm, "ffn_L%d%s", i, suffix ? suffix : "");
        a->fn[i] = CAI.func_load(m, nm, err, sizeof err);
        if (!a->fn[i]) die("func %s: %s", nm, err);
        int64_t xsh[4], ysh[4];
        describeIO(a->fn[i], "inputs", xsh, a->xst[i]);
        describeIO(a->fn[i], "outputs", ysh, a->yst[i]);
        a->x[i] = CAI.buf_create(0, 4, xsh, a->xst[i], err, sizeof err);
        a->y[i] = CAI.buf_create(0, 4, ysh, a->yst[i], err, sizeof err);
        const char *xn[] = {"x"}, *yn[] = {"y"};
        void *xb[] = {a->x[i]}, *yb[] = {a->y[i]};
        a->bind[i] = CAI.bind_create(a->fn[i], 1, xn, xb, 1, yn, yb, 0, NULL, NULL, err, sizeof err);
    }
}

// ---- NEON fp16 layout & residual helpers ---------------------------------------------------------------------------
static inline void packToANE(const _Float16 *src, _Float16 *dst, int64_t sc, int T) {
    if (T == 8) {
        for (int c = 0; c < HID; c++) vst1q_f16((float16_t *)(dst + c * sc), vld1q_f16((const float16_t *)(src + c * 8)));
    } else {
        for (int c = 0; c < HID; c++) {
            const float16_t *s = (const float16_t *)(src + c * 16);
            float16_t *d = (float16_t *)(dst + c * sc);
            vst1q_f16(d, vld1q_f16(s));
            vst1q_f16(d + 8, vld1q_f16(s + 8));
        }
    }
}

// x[c,t] = x[c,t] + r0[c,t] + r1[c,t], writing both contiguous x and ANE-strided dst_ane!
static inline void add3AndPackANE(_Float16 *x, const _Float16 *r0, const _Float16 *r1,
                                  _Float16 *dst_ane, int64_t sc, int T) {
    if (T == 8) {
        for (int c = 0; c < HID; c++) {
            int o = c * 8;
            float16x8_t vx = vld1q_f16((const float16_t *)(x + o));
            float16x8_t v0 = vld1q_f16((const float16_t *)(r0 + o));
            float16x8_t v1 = vld1q_f16((const float16_t *)(r1 + o));
            float16x8_t s = vaddq_f16(vx, vaddq_f16(v0, v1));
            vst1q_f16((float16_t *)(x + o), s);
            vst1q_f16((float16_t *)(dst_ane + c * sc), s);
        }
    } else {
        for (int c = 0; c < HID; c++) {
            int o = c * 16;
            float16_t *d = (float16_t *)(dst_ane + c * sc);
            for (int k = 0; k < 16; k += 8) {
                float16x8_t s = vaddq_f16(vld1q_f16((const float16_t *)(x + o + k)),
                                          vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + k)),
                                                    vld1q_f16((const float16_t *)(r1 + o + k))));
                vst1q_f16((float16_t *)(x + o + k), s);
                vst1q_f16(d + k, s);
            }
        }
    }
}

// dst[c,t] = y_ane[c*sc + t] + y_gpu[c*T + t] (packs ANE + GPU FFN slices into contiguous RDMA send buffer!)
static inline void sumAneAndGpuFFN(const _Float16 *y_ane, int64_t sc, const _Float16 *y_gpu,
                                   _Float16 *dst, int T) {
    if (T == 8) {
        for (int c = 0; c < HID; c++) {
            float16x8_t va = vld1q_f16((const float16_t *)(y_ane + c * sc));
            float16x8_t vg = vld1q_f16((const float16_t *)(y_gpu + c * 8));
            vst1q_f16((float16_t *)(dst + c * 8), vaddq_f16(va, vg));
        }
    } else {
        for (int c = 0; c < HID; c++) {
            const float16_t *a = (const float16_t *)(y_ane + c * sc);
            const float16_t *g = (const float16_t *)(y_gpu + c * 16);
            float16_t *d = (float16_t *)(dst + c * 16);
            vst1q_f16(d, vaddq_f16(vld1q_f16(a), vld1q_f16(g)));
            vst1q_f16(d + 8, vaddq_f16(vld1q_f16(a + 8), vld1q_f16(g + 8)));
        }
    }
}

static inline void unpackANE(const _Float16 *y_ane, int64_t sc, _Float16 *dst, int T) {
    if (T == 8) {
        for (int c = 0; c < HID; c++) vst1q_f16((float16_t *)(dst + c * 8), vld1q_f16((const float16_t *)(y_ane + c * sc)));
    } else {
        for (int c = 0; c < HID; c++) {
            const float16_t *a = (const float16_t *)(y_ane + c * sc);
            float16_t *d = (float16_t *)(dst + c * 16);
            vst1q_f16(d, vld1q_f16(a));
            vst1q_f16(d + 8, vld1q_f16(a + 8));
        }
    }
}

// ---- Real ibverbs UC RDMA AllReduce Transport (macOS rdma_en2 <-> rdma_en3) ----------------------------------------
typedef struct { uint16_t lid; uint32_t qpn, psn; } qpinfo_t;
typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *rmr;
    uint8_t *rbuf;
    size_t slot, msg;
    uint16_t lid;
    enum ibv_mtu mtu;
    qpinfo_t me;
    int pend[RDMA_RING], ph, pn;
    int tcp_fd;
} rdma_t;

static void xfer_exact(int fd, void *in, const void *out, size_t n) {
    const uint8_t *w = out; size_t sent = 0;
    while (sent < n) { ssize_t k = send(fd, w + sent, n - sent, 0); if (k <= 0) die("tcp send"); sent += k; }
    uint8_t *r = in; size_t got = 0;
    while (got < n) { ssize_t k = recv(fd, r + got, n - got, 0); if (k <= 0) die("tcp recv"); got += k; }
}
static void tcp_barrier(int fd) { char a = 'B', b = 0; xfer_exact(fd, &b, &a, 1); }

static int tcp_connect_or_listen(const char *peer, int port) {
    int fd, one = 1;
    if (!peer) {
        int l = socket(AF_INET, SOCK_STREAM, 0);
        setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port), .sin_addr.s_addr = INADDR_ANY};
        if (bind(l, (void *)&a, sizeof a) || listen(l, 1)) die("tcp listen %d: %s", port, strerror(errno));
        printf("RDMA: listening on TCP port %d...\n", port); fflush(stdout);
        if ((fd = accept(l, NULL, NULL)) < 0) die("tcp accept");
        close(l);
    } else {
        struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port)};
        if (inet_pton(AF_INET, peer, &a.sin_addr) != 1) die("bad peer IP: %s", peer);
        for (int i = 0;; i++) {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            if (!connect(fd, (void *)&a, sizeof a)) break;
            close(fd);
            if (i > 300) die("tcp connect %s:%d failed", peer, port);
            usleep(100000);
        }
    }
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    return fd;
}

static void rdma_post_recv(rdma_t *r, int slot) {
    struct ibv_sge sge = {.addr = (uintptr_t)(r->rbuf + slot * r->slot), .length = (uint32_t)r->msg, .lkey = r->rmr->lkey};
    struct ibv_recv_wr wr = {.wr_id = (uint64_t)slot, .sg_list = &sge, .num_sge = 1}, *bad;
    if (ibv_post_recv(r->qp, &wr, &bad)) die("ibv_post_recv: %s", strerror(errno));
}

static void rdma_open(rdma_t *r, const char *devname, const char *peer, int port, size_t max_msg) {
    memset(r, 0, sizeof *r);
    r->tcp_fd = tcp_connect_or_listen(peer, port);
    int n = 0;
    struct ibv_device **list = ibv_get_device_list(&n);
    struct ibv_device *dev = NULL;
    for (int i = 0; i < n; i++) if (!strcmp(ibv_get_device_name(list[i]), devname)) dev = list[i];
    if (!dev) die("RDMA device %s not found", devname);
    r->ctx = ibv_open_device(dev);
    ibv_free_device_list(list);
    if (!r->ctx) die("ibv_open_device %s failed", devname);
    struct ibv_port_attr pa;
    if (ibv_query_port(r->ctx, 1, &pa)) die("ibv_query_port");
    r->lid = pa.lid; r->mtu = pa.active_mtu;
    r->pd = ibv_alloc_pd(r->ctx);
    r->cq = ibv_create_cq(r->ctx, 32, NULL, NULL, 0);
    r->slot = (max_msg + 16383) & ~(size_t)16383;
    if (posix_memalign((void **)&r->rbuf, 16384, r->slot * RDMA_RING)) die("memalign rbuf");
    memset(r->rbuf, 0, r->slot * RDMA_RING);
    r->rmr = ibv_reg_mr(r->pd, r->rbuf, r->slot * RDMA_RING, IBV_ACCESS_LOCAL_WRITE);
    if (!r->rmr) die("ibv_reg_mr rbuf: %s", strerror(errno));
}

static void rdma_connect_msg(rdma_t *r, size_t msg) {
    if (r->qp) {
        ibv_destroy_qp(r->qp);
        struct ibv_wc wc[16]; while (ibv_poll_cq(r->cq, 16, wc) > 0) {}
    }
    r->msg = msg; r->ph = r->pn = 0;
    struct ibv_qp_init_attr ia = {.send_cq = r->cq, .recv_cq = r->cq, .qp_type = IBV_QPT_UC,
        .cap = {.max_send_wr = 8, .max_recv_wr = RDMA_RING, .max_send_sge = 1, .max_recv_sge = 1}};
    r->qp = ibv_create_qp(r->pd, &ia);
    if (!r->qp) die("ibv_create_qp: %s", strerror(errno));
    struct ibv_qp_attr a = {.qp_state = IBV_QPS_INIT, .pkey_index = 0, .port_num = 1, .qp_access_flags = 0};
    if (ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) die("QP->INIT");
    for (int i = 0; i < RDMA_RING; i++) rdma_post_recv(r, i);
    r->me = (qpinfo_t){.lid = r->lid, .qpn = r->qp->qp_num, .psn = (uint32_t)(lrand48() & 0xffffff)};
    qpinfo_t rem; xfer_exact(r->tcp_fd, &rem, &r->me, sizeof rem);
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTR, .path_mtu = r->mtu, .dest_qp_num = rem.qpn, .rq_psn = rem.psn,
        .ah_attr = {.is_global = 0, .dlid = rem.lid, .sl = 0, .src_path_bits = 0, .port_num = 1}};
    int rc = ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN);
    if (rc) die("QP->RTR: %s", strerror(rc));
    a = (struct ibv_qp_attr){.qp_state = IBV_QPS_RTS, .sq_psn = r->me.psn};
    if (ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN)) die("QP->RTS");
    tcp_barrier(r->tcp_fd);
}

static inline int rdma_exchange_mr(rdma_t *r, void *sptr, struct ibv_mr *smr, size_t bytes) {
    struct ibv_sge sge = {.addr = (uintptr_t)sptr, .length = (uint32_t)bytes, .lkey = smr->lkey};
    struct ibv_send_wr wr = {.wr_id = RDMA_SEND_ID, .sg_list = &sge, .num_sge = 1,
                             .opcode = IBV_WR_SEND, .send_flags = IBV_SEND_SIGNALED}, *bad;
    if (ibv_post_send(r->qp, &wr, &bad)) die("ibv_post_send: %s", strerror(errno));
    int sent = 0; double t0 = now_us();
    while (!sent || !r->pn) {
        struct ibv_wc wc[8];
        int n = ibv_poll_cq(r->cq, 8, wc);
        if (n < 0) die("ibv_poll_cq");
        for (int i = 0; i < n; i++) {
            if (wc[i].status != IBV_WC_SUCCESS) die("RDMA wc error: %s", ibv_wc_status_str(wc[i].status));
            if (wc[i].wr_id == RDMA_SEND_ID) { sent = 1; continue; }
            r->pend[(r->ph + r->pn++) % RDMA_RING] = (int)wc[i].wr_id;
        }
        if (!n && now_us() - t0 > 5e6) die("RDMA exchange timeout (5s)");
    }
    int slot = r->pend[r->ph];
    r->ph = (r->ph + 1) % RDMA_RING;
    r->pn--;
    return slot;
}

// ---- File / Metal Buffers ------------------------------------------------------------------------------------------
static id<MTLBuffer> loadBuf(id<MTLDevice> dev, NSString *path, size_t *outBytes) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    if (!d) die("missing %s", path.UTF8String);
    if (outBytes) *outBytes = d.length;
    id<MTLBuffer> b = [dev newBufferWithLength:d.length options:MTLResourceStorageModeShared];
    memcpy(b.contents, d.bytes, d.length);
    return b;
}

static id<MTLBuffer> loadVQ2x16Tiled(id<MTLDevice> dev, NSString *path, uint32_t O, uint32_t K) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    if (!d) die("missing %s", path.UTF8String);
    const uint8_t *src = (const uint8_t *)d.bytes;
    uint32_t nTG = O / 64, nK = K / 64, K2 = K / 2;
    id<MTLBuffer> b = [dev newBufferWithLength:(size_t)nTG * nK * 128 * 8 options:MTLResourceStorageModeShared];
    uint32_t *dst = (uint32_t *)b.contents;
    for (uint32_t tg = 0; tg < nTG; tg++) {
        for (uint32_t ks = 0; ks < nK; ks++) {
            for (uint32_t tid = 0; tid < 128; tid++) {
                uint32_t lr = tid & 31u, lq = tid >> 5;
                const uint8_t *p = src + (size_t)(tg * 32 + lr) * K2 + ks * 32 + lq * 8;
                uint32_t v0 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                uint32_t v1 = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
                size_t idx = ((size_t)tg * nK + ks) * 128 + tid;
                dst[idx * 2] = v0;
                dst[idx * 2 + 1] = v1;
            }
        }
    }
    return b;
}

static id<MTLBuffer> allocBuf(id<MTLDevice> dev, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n > 0 ? n : 64 options:MTLResourceStorageModeShared];
    memset(b.contents, 0, b.length);
    return b;
}

typedef struct {
    id<MTLBuffer> idx, lut, sc, lra, lrb;
    uint32_t O, K, R_LR;
} VQProj;

typedef struct {
    id<MTLBuffer> w8, sc, lra, lrb;
    uint32_t O, K, R_LR;
} I8Proj;

typedef struct {
    int is_attn;
    id<MTLBuffer> ln1, ln2, rot_in, rot_out, rot_mlp_in, rot_mlp_mid_gpu;
    // GDN
    VQProj qkv, z, out;
    id<MTLBuffer> ab, cw, dt, nega, nw, CS, S;
    // Attn
    VQProj q, o;
    I8Proj k, v;
    id<MTLBuffer> qn, kn, K8, KS, V8, VS;
    // GPU FFN VQ3 2x64 slice
    uint32_t F_gpu;
    VQProj ffn_g, ffn_u, ffn_d;
} LayerGPU;

typedef struct {
    int32_t parent[16];
    uint32_t tap[64];
    uint32_t commit_len;
    uint32_t commit_path[16];
} TreeGDNPrm;

typedef struct {
    uint32_t n, p0, ck, nc, Lmax, tree_mode;
    uint32_t anc[16];
} AttnPrm;

static void buildTreePrm(TreeGDNPrm *tp, AttnPrm *ap, const int *parent, const int *commit_path, int commit_len, int T) {
    memset(tp, 0, sizeof *tp);
    memset(ap, 0, sizeof *ap);
    ap->tree_mode = 1;
    tp->commit_len = (uint32_t)commit_len;
    for (int i = 0; i < commit_len; i++) tp->commit_path[i] = (uint32_t)commit_path[i];
    for (int t = 0; t < T; t++) {
        tp->parent[t] = parent[t];
        int path[16], plen = 0, cur = t;
        uint32_t mask = 0;
        while (cur >= 0) {
            mask |= (1u << cur);
            path[plen++] = cur;
            cur = parent[cur];
        }
        ap->anc[t] = mask;
        // Reverse path -> seq = [0, 1, 2, 3+path[plen-1], ..., 3+path[0]]
        uint32_t seq[20];
        seq[0] = 0; seq[1] = 1; seq[2] = 2;
        for (int j = 0; j < plen; j++) seq[3 + j] = (uint32_t)(3 + path[plen - 1 - j]);
        int slen = 3 + plen;
        for (int j = 0; j < 4; j++) tp->tap[t * 4 + j] = seq[slen - 4 + j];
    }
}

static void buildChainPrm(TreeGDNPrm *tp, AttnPrm *ap, int T) {
    int par[16], cp[16];
    for (int t = 0; t < T; t++) { par[t] = t - 1; cp[t] = t; }
    buildTreePrm(tp, ap, par, cp, T > 4 ? 4 : T, T);
    ap->tree_mode = 0;
}

static void fillRoPEForDepths(float *cs, uint32_t p0, const int *depths, int T) {
    for (int t = 0; t < T; t++) {
        double pos = (double)(p0 + depths[t]);
        for (int d = 0; d < 64; d++) {
            int f = d % 32;
            double ang = pos / pow(10000000.0, (double)(2 * f) / 64.0);
            cs[(t * 64 + d) * 2] = (float)cos(ang);
            cs[(t * 64 + d) * 2 + 1] = (float)sin(ang);
        }
    }
}

static void loadVQ2x16Proj(id<MTLDevice> dev, NSString *dir, NSString *p, uint32_t O, uint32_t K, VQProj *out) {
    out->O = O; out->K = K;
    out->idx = loadVQ2x16Tiled(dev, [dir stringByAppendingFormat:@"/%@.idx4", p], O, K);
    out->lut = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lut", p], NULL);
    out->sc  = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.scale", p], NULL);
    size_t lraB = 0;
    out->lra = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lra", p], &lraB);
    out->lrb = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lrb", p], NULL);
    out->R_LR = (uint32_t)(lraB / ((size_t)O * 2));
}

static void loadVQ2x64Proj(id<MTLDevice> dev, NSString *dir, NSString *p, uint32_t O, uint32_t K, id<MTLBuffer> dummy, VQProj *out) {
    out->O = O; out->K = K;
    out->idx = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.idx6t", p], NULL);
    out->lut = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lut", p], NULL);
    out->sc  = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.scale", p], NULL);
    NSString *lraP = [dir stringByAppendingFormat:@"/%@.lra", p];
    if ([[NSFileManager defaultManager] fileExistsAtPath:lraP]) {
        size_t lraB = 0;
        out->lra = loadBuf(dev, lraP, &lraB);
        out->lrb = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lrb", p], NULL);
        out->R_LR = (uint32_t)(lraB / ((size_t)O * 2));
    } else {
        out->lra = dummy; out->lrb = dummy; out->R_LR = 0;
    }
}

static void loadI8Proj(id<MTLDevice> dev, NSString *dir, NSString *p, uint32_t O, uint32_t K, I8Proj *out) {
    out->O = O; out->K = K;
    out->w8  = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.i8", p], NULL);
    out->sc  = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.scale", p], NULL);
    size_t lraB = 0;
    out->lra = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lra", p], &lraB);
    out->lrb = loadBuf(dev, [dir stringByAppendingFormat:@"/%@.lrb", p], NULL);
    out->R_LR = (uint32_t)(lraB / ((size_t)O * 2));
}

static void loadRank4(id<MTLDevice> dev, NSString *root, int rank, id<MTLBuffer> dummy, LayerGPU L[4]) {
    for (int i = 0; i < 4; i++) {
        memset((void *)&L[i], 0, sizeof(LayerGPU));
        NSString *d = [root stringByAppendingFormat:@"/gpu_tp%d/L%d", rank, i];
        size_t scBytes = 0;
        (void)loadBuf(dev, [d stringByAppendingPathComponent:@"ffn_gate.scale"], &scBytes);
        uint32_t F_gpu = (uint32_t)(scBytes / 2);
        L[i].is_attn = (i == 3);
        L[i].F_gpu = F_gpu;
        L[i].ln1 = loadBuf(dev, [d stringByAppendingPathComponent:@"ln1.f32"], NULL);
        L[i].ln2 = loadBuf(dev, [d stringByAppendingPathComponent:@"ln2.f32"], NULL);
        L[i].rot_in = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_in.f32"], NULL);
        L[i].rot_out = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_out.f32"], NULL);
        L[i].rot_mlp_in = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mlp_in.f32"], NULL);
        L[i].rot_mlp_mid_gpu = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mlp_mid_gpu.f32"], NULL);
        if (!L[i].is_attn) {
            loadVQ2x16Proj(dev, d, @"qkv", 5120, HID, &L[i].qkv);
            loadVQ2x16Proj(dev, d, @"z", 3072, HID, &L[i].z);
            loadVQ2x16Proj(dev, d, @"out", HID, 3072, &L[i].out);
            L[i].ab = loadBuf(dev, [d stringByAppendingPathComponent:@"ab.f16"], NULL);
            L[i].cw = loadBuf(dev, [d stringByAppendingPathComponent:@"convw.f32"], NULL);
            L[i].dt = loadBuf(dev, [d stringByAppendingPathComponent:@"dt.f32"], NULL);
            L[i].nega = loadBuf(dev, [d stringByAppendingPathComponent:@"nega.f32"], NULL);
            L[i].nw = loadBuf(dev, [d stringByAppendingPathComponent:@"normw.f32"], NULL);
            L[i].CS = allocBuf(dev, 3 * 5120 * 4);
            L[i].S = allocBuf(dev, 24 * 128 * 128 * 4);
        } else {
            loadVQ2x16Proj(dev, d, @"q", 6144, HID, &L[i].q);
            loadI8Proj(dev, d, @"k", 512, HID, &L[i].k);
            loadI8Proj(dev, d, @"v", 512, HID, &L[i].v);
            loadVQ2x16Proj(dev, d, @"o", HID, 3072, &L[i].o);
            L[i].qn = loadBuf(dev, [d stringByAppendingPathComponent:@"qn.f32"], NULL);
            L[i].kn = loadBuf(dev, [d stringByAppendingPathComponent:@"kn.f32"], NULL);
            L[i].K8 = allocBuf(dev, (size_t)2 * 256 * LMAX);
            L[i].KS = allocBuf(dev, (size_t)2 * LMAX * 2);
            L[i].V8 = allocBuf(dev, (size_t)2 * LMAX * 256);
            L[i].VS = allocBuf(dev, (size_t)2 * LMAX * 2);
        }
        loadVQ2x64Proj(dev, d, @"ffn_gate", F_gpu, HID, dummy, &L[i].ffn_g);
        loadVQ2x64Proj(dev, d, @"ffn_up", F_gpu, HID, dummy, &L[i].ffn_u);
        loadVQ2x64Proj(dev, d, @"ffn_down", HID, F_gpu, dummy, &L[i].ffn_d);
    }
}

// ---- Metal 4.1 Pipelines + Scratch ---------------------------------------------------------------------------------
typedef struct {
    int T;
    id<MTLComputePipelineState> rmsnorm, fwht, vq2x16, vq2x64, ffn_sm, i8, dsk, skr;
    id<MTLComputePipelineState> g_conv, g_conv_c, g_qkv, g_gates, g_rec, g_rec_c, g_norm;
    id<MTLComputePipelineState> a_prep, a_attn, a_comb, a_comp, ka_spin;
    id<MTLBuffer> h32, h16, hrot, qkv_or_qg, z_or_kp, vp, ab_out, conv, qh, kh, vh, beta, dec, o_raw, U_pend;
    id<MTLBuffer> on, orot, part[3], tr32[3], tr16[3], Q8, QS, OP, MP, LP, cs, dummy;
    id<MTLBuffer> ffn_g32, ffn_u32, ffn_a32, ffn_arot, ffn_y16, mix_y16, ka_buf;
} PipeT;

static id<MTLComputePipelineState> mkP(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *n) {
    NSError *e = nil;
    id<MTLFunction> f = [lib newFunctionWithName:n];
    if (!f) die("missing kernel %s", n.UTF8String);
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) die("pso %s: %s", n.UTF8String, e.localizedDescription.UTF8String);
    return p;
}

static void initPipeT(id<MTLDevice> dev, NSString *metalSrc, int T, PipeT *P) {
    memset((void *)P, 0, sizeof *P);
    P->T = T;
    NSError *e = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_1;
    NSString *src = [NSString stringWithFormat:@"#define T_VAL %d\n%@", T, metalSrc];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&e];
    if (!lib) die("metal T=%d compile: %s", T, e.localizedDescription.UTF8String);

    P->rmsnorm  = mkP(dev, lib, @"rmsnormT");
    P->fwht     = mkP(dev, lib, @"fwht1024_T");
    P->vq2x16   = mkP(dev, lib, @"vq2x16_mmT_lr");
    P->vq2x64   = mkP(dev, lib, @"vq2x64_mmT_lr");
    P->ffn_sm   = mkP(dev, lib, @"ffn_silu_mulT");
    P->i8       = mkP(dev, lib, @"i8_mmT_lr");
    P->dsk      = mkP(dev, lib, @"dense_splitkT");
    P->skr      = mkP(dev, lib, @"splitk_reduceT");
    P->g_conv   = mkP(dev, lib, @"gdn_convT_tree");
    P->g_conv_c = mkP(dev, lib, @"gdn_conv_commit");
    P->g_qkv    = mkP(dev, lib, @"gdn_qkvT");
    P->g_gates  = mkP(dev, lib, @"gdn_gatesT");
    P->g_rec    = mkP(dev, lib, @"gdn_recT_tree");
    P->g_rec_c  = mkP(dev, lib, @"gdn_state_commit");
    P->g_norm   = mkP(dev, lib, @"gdn_normT");
    P->a_prep   = mkP(dev, lib, @"attn_prepT_i8");
    P->a_attn   = mkP(dev, lib, @"dec_attn_r4_tp2_T");
    P->a_comb   = mkP(dev, lib, @"attn_combine_gateT");
    P->a_comp   = mkP(dev, lib, @"attn_compact_kv");
    P->ka_spin  = mkP(dev, lib, @"ka_spin");

    P->h32 = allocBuf(dev, HID * T * 4);
    P->h16 = allocBuf(dev, HID * T * 2);
    P->hrot = allocBuf(dev, HID * T * 2);
    P->qkv_or_qg = allocBuf(dev, 6144 * T * 4);
    P->z_or_kp = allocBuf(dev, 3072 * T * 4);
    P->vp = allocBuf(dev, 512 * T * 4);
    P->ab_out = allocBuf(dev, 64 * T * 4);
    P->conv = allocBuf(dev, 5120 * T * 4);
    P->qh = allocBuf(dev, 8 * T * 128 * 4);
    P->kh = allocBuf(dev, 8 * T * 128 * 4);
    P->vh = allocBuf(dev, 24 * T * 128 * 4);
    P->beta = allocBuf(dev, 24 * T * 4);
    P->dec = allocBuf(dev, 24 * T * 4);
    P->o_raw = allocBuf(dev, 24 * T * 128 * 4);
    P->U_pend = allocBuf(dev, 24 * T * 128 * 4);
    P->on = allocBuf(dev, 3072 * T * 4);
    P->orot = allocBuf(dev, 3072 * T * 2);
    for (int s = 0; s < 3; s++) {
        P->part[s] = allocBuf(dev, 8 * 192 * T * 4);
        P->tr32[s] = allocBuf(dev, 192 * T * 4);
        P->tr16[s] = allocBuf(dev, 192 * T * 2);
    }
    P->Q8 = allocBuf(dev, 12 * T * 256);
    P->QS = allocBuf(dev, 12 * T * 4);
    uint32_t maxNC = 96, qsp = (6 * T) / 16;
    P->OP = allocBuf(dev, (size_t)2 * maxNC * qsp * 16 * 256 * 4);
    P->MP = allocBuf(dev, (size_t)2 * maxNC * qsp * 16 * 4);
    P->LP = allocBuf(dev, (size_t)2 * maxNC * qsp * 16 * 4);
    P->cs = allocBuf(dev, T * 64 * 2 * 4);
    P->dummy = allocBuf(dev, 256);
    P->ffn_g32 = allocBuf(dev, 9216 * T * 4);
    P->ffn_u32 = allocBuf(dev, 9216 * T * 4);
    P->ffn_a32 = allocBuf(dev, 9216 * T * 4);
    P->ffn_arot = allocBuf(dev, 9216 * T * 2);
    P->ffn_y16 = allocBuf(dev, HID * T * 2);
    P->mix_y16 = allocBuf(dev, HID * T * 2);
    P->ka_buf = allocBuf(dev, 4096);
}

static void encDense1(id<MTLComputeCommandEncoder> e, PipeT *P, int sl, id<MTLBuffer> W, id<MTLBuffer> x,
                      uint32_t O, uint32_t K, uint32_t splits) {
    uint32_t KS = K / splits;
    [e setComputePipelineState:P->dsk];
    [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:P->part[sl] offset:0 atIndex:2];
    [e setBytes:&O length:4 atIndex:3]; [e setBytes:&K length:4 atIndex:4]; [e setBytes:&KS length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(O / 32, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encDense2(id<MTLComputeCommandEncoder> e, PipeT *P, int sl, id<MTLBuffer> y32, id<MTLBuffer> y16,
                      uint32_t O, uint32_t splits, uint32_t wf16) {
    uint32_t n = O * (uint32_t)P->T;
    [e setComputePipelineState:P->skr];
    [e setBuffer:P->part[sl] offset:0 atIndex:0]; [e setBuffer:y32 offset:0 atIndex:1]; [e setBuffer:y16 offset:0 atIndex:2];
    [e setBytes:&n length:4 atIndex:3]; [e setBytes:&splits length:4 atIndex:4]; [e setBytes:&wf16 length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encVQ2x16Body(id<MTLComputeCommandEncoder> e, PipeT *P, int sl, VQProj *pr, id<MTLBuffer> x,
                          id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    [e setComputePipelineState:P->vq2x16];
    [e setBuffer:pr->idx offset:0 atIndex:0]; [e setBuffer:pr->lut offset:0 atIndex:1];
    [e setBuffer:pr->sc offset:0 atIndex:2]; [e setBuffer:x offset:0 atIndex:3];
    [e setBuffer:pr->lra offset:0 atIndex:4]; [e setBuffer:P->tr16[sl] offset:0 atIndex:5];
    [e setBuffer:y32 offset:0 atIndex:6]; [e setBuffer:y16 offset:0 atIndex:7];
    [e setBytes:&pr->O length:4 atIndex:8]; [e setBytes:&pr->K length:4 atIndex:9];
    [e setBytes:&pr->R_LR length:4 atIndex:10]; [e setBytes:&wf16 length:4 atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(pr->O / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encVQ2x64Body(id<MTLComputeCommandEncoder> e, PipeT *P, int sl, VQProj *pr, id<MTLBuffer> x,
                          id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    [e setComputePipelineState:P->vq2x64];
    [e setBuffer:pr->idx offset:0 atIndex:0]; [e setBuffer:pr->lut offset:0 atIndex:1];
    [e setBuffer:pr->sc offset:0 atIndex:2]; [e setBuffer:x offset:0 atIndex:3];
    [e setBuffer:pr->lra offset:0 atIndex:4]; [e setBuffer:P->tr16[sl] offset:0 atIndex:5];
    [e setBuffer:y32 offset:0 atIndex:6]; [e setBuffer:y16 offset:0 atIndex:7];
    [e setBytes:&pr->O length:4 atIndex:8]; [e setBytes:&pr->K length:4 atIndex:9];
    [e setBytes:&pr->R_LR length:4 atIndex:10]; [e setBytes:&wf16 length:4 atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(pr->O / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encI8Body(id<MTLComputeCommandEncoder> e, PipeT *P, int sl, I8Proj *pr, id<MTLBuffer> x, id<MTLBuffer> y32) {
    [e setComputePipelineState:P->i8];
    [e setBuffer:pr->w8 offset:0 atIndex:0]; [e setBuffer:pr->sc offset:0 atIndex:1];
    [e setBuffer:x offset:0 atIndex:2]; [e setBuffer:pr->lra offset:0 atIndex:3];
    [e setBuffer:P->tr16[sl] offset:0 atIndex:4]; [e setBuffer:y32 offset:0 atIndex:5];
    [e setBytes:&pr->O length:4 atIndex:6]; [e setBytes:&pr->K length:4 atIndex:7];
    [e setBytes:&pr->R_LR length:4 atIndex:8];
    [e dispatchThreadgroups:MTLSizeMake(pr->O / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encodeHalfMixer(id<MTLComputeCommandEncoder> e, PipeT *P, LayerGPU *L,
                            id<MTLBuffer> xbuf, id<MTLBuffer> r0, id<MTLBuffer> r1, uint32_t add_res,
                            id<MTLBuffer> out_f16, uint32_t p0, const TreeGDNPrm *tp, const AttnPrm *ap_in) {
    int T = P->T;
    float eps = 1e-6f;
    [e setComputePipelineState:P->rmsnorm];
    [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:r0 offset:0 atIndex:1]; [e setBuffer:r1 offset:0 atIndex:2];
    [e setBuffer:L->ln1 offset:0 atIndex:3]; [e setBuffer:P->h32 offset:0 atIndex:4]; [e setBuffer:P->h16 offset:0 atIndex:5];
    [e setBytes:&add_res length:4 atIndex:6]; [e setBytes:&eps length:4 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:P->fwht];
    [e setBuffer:P->h32 offset:0 atIndex:0]; [e setBuffer:L->rot_in offset:0 atIndex:1]; [e setBuffer:P->hrot offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(5, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    if (!L->is_attn) {
        // ab uses h16 (already ready after rmsnorm), so run ab splitk concurrently with fwht!
        encDense1(e, P, 2, L->ab, P->h16, 64, HID, 8);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense1(e, P, 0, L->qkv.lrb, P->hrot, L->qkv.R_LR, HID, 8);
        encDense1(e, P, 1, L->z.lrb, P->hrot, L->z.R_LR, HID, 8);
        encDense2(e, P, 2, P->ab_out, P->dummy, 64, 8, 0);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->qkv.R_LR, 8, 1);
        encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->z.R_LR, 8, 1);
        [e setComputePipelineState:P->g_gates];
        [e setBuffer:P->ab_out offset:0 atIndex:0]; [e setBuffer:L->dt offset:0 atIndex:1];
        [e setBuffer:L->nega offset:0 atIndex:2]; [e setBuffer:P->beta offset:0 atIndex:3]; [e setBuffer:P->dec offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(24, T, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Concurrent qkv || z!
        encVQ2x16Body(e, P, 0, &L->qkv, P->hrot, P->qkv_or_qg, P->dummy, 0);
        encVQ2x16Body(e, P, 1, &L->z, P->hrot, P->z_or_kp, P->dummy, 0);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->g_conv];
        [e setBuffer:P->qkv_or_qg offset:0 atIndex:0]; [e setBuffer:L->CS offset:0 atIndex:1];
        [e setBuffer:L->cw offset:0 atIndex:2]; [e setBuffer:P->conv offset:0 atIndex:3];
        [e setBytes:tp length:sizeof(TreeGDNPrm) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((5120 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->g_qkv];
        [e setBuffer:P->conv offset:0 atIndex:0]; [e setBuffer:P->qh offset:0 atIndex:1];
        [e setBuffer:P->kh offset:0 atIndex:2]; [e setBuffer:P->vh offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(40, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->g_rec];
        [e setBuffer:P->qh offset:0 atIndex:0]; [e setBuffer:P->kh offset:0 atIndex:1]; [e setBuffer:P->vh offset:0 atIndex:2];
        [e setBuffer:P->dec offset:0 atIndex:3]; [e setBuffer:P->beta offset:0 atIndex:4];
        [e setBuffer:L->S offset:0 atIndex:5]; [e setBuffer:P->o_raw offset:0 atIndex:6];
        [e setBuffer:P->U_pend offset:0 atIndex:7]; [e setBytes:tp length:sizeof(TreeGDNPrm) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->g_norm];
        [e setBuffer:P->o_raw offset:0 atIndex:0]; [e setBuffer:P->z_or_kp offset:0 atIndex:1];
        [e setBuffer:L->nw offset:0 atIndex:2]; [e setBuffer:P->on offset:0 atIndex:3]; [e setBytes:&eps length:4 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(24, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->fwht];
        [e setBuffer:P->on offset:0 atIndex:0]; [e setBuffer:L->rot_out offset:0 atIndex:1]; [e setBuffer:P->orot offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(3, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense1(e, P, 0, L->out.lrb, P->orot, L->out.R_LR, 3072, 6);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->out.R_LR, 6, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encVQ2x16Body(e, P, 0, &L->out, P->orot, P->dummy, out_f16, 1);
    } else {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense1(e, P, 0, L->q.lrb, P->hrot, L->q.R_LR, HID, 8);
        encDense1(e, P, 1, L->k.lrb, P->hrot, L->k.R_LR, HID, 8);
        encDense1(e, P, 2, L->v.lrb, P->hrot, L->v.R_LR, HID, 8);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->q.R_LR, 8, 1);
        encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->k.R_LR, 8, 1);
        encDense2(e, P, 2, P->tr32[2], P->tr16[2], L->v.R_LR, 8, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Concurrent q || k || v!
        encVQ2x16Body(e, P, 0, &L->q, P->hrot, P->qkv_or_qg, P->dummy, 0);
        encI8Body(e, P, 1, &L->k, P->hrot, P->z_or_kp);
        encI8Body(e, P, 2, &L->v, P->hrot, P->vp);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t lm = LMAX;
        [e setComputePipelineState:P->a_prep];
        [e setBuffer:P->qkv_or_qg offset:0 atIndex:0]; [e setBuffer:P->z_or_kp offset:0 atIndex:1]; [e setBuffer:P->vp offset:0 atIndex:2];
        [e setBuffer:L->qn offset:0 atIndex:3]; [e setBuffer:L->kn offset:0 atIndex:4]; [e setBuffer:P->cs offset:0 atIndex:5];
        [e setBuffer:P->Q8 offset:0 atIndex:6]; [e setBuffer:P->QS offset:0 atIndex:7];
        [e setBuffer:L->K8 offset:0 atIndex:8]; [e setBuffer:L->KS offset:0 atIndex:9];
        [e setBuffer:L->V8 offset:0 atIndex:10]; [e setBuffer:L->VS offset:0 atIndex:11];
        [e setBytes:&p0 length:4 atIndex:12]; [e setBytes:&lm length:4 atIndex:13]; [e setBytes:&eps length:4 atIndex:14];
        [e dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        AttnPrm ap = *ap_in;
        uint32_t n = p0 + (uint32_t)T;
        uint32_t ck = (n <= 1024) ? 256 : 1024;
        uint32_t nc = (n + ck - 1) / ck;
        ap.n = n; ap.p0 = p0; ap.ck = ck; ap.nc = nc; ap.Lmax = LMAX;
        uint32_t qsp = (uint32_t)(6 * T) / 16;

        [e setComputePipelineState:P->a_attn];
        [e setBuffer:P->Q8 offset:0 atIndex:0]; [e setBuffer:P->QS offset:0 atIndex:1];
        [e setBuffer:L->K8 offset:0 atIndex:2]; [e setBuffer:L->KS offset:0 atIndex:3];
        [e setBuffer:L->V8 offset:0 atIndex:4]; [e setBuffer:L->VS offset:0 atIndex:5];
        [e setBuffer:P->OP offset:0 atIndex:6]; [e setBuffer:P->MP offset:0 atIndex:7]; [e setBuffer:P->LP offset:0 atIndex:8];
        [e setBytes:&ap length:sizeof(ap) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(nc, qsp, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->a_comb];
        [e setBuffer:P->OP offset:0 atIndex:0]; [e setBuffer:P->MP offset:0 atIndex:1]; [e setBuffer:P->LP offset:0 atIndex:2];
        [e setBuffer:P->qkv_or_qg offset:0 atIndex:3]; [e setBuffer:P->on offset:0 atIndex:4]; [e setBytes:&ap length:sizeof(ap) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(16, 6 * T, 2) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->fwht];
        [e setBuffer:P->on offset:0 atIndex:0]; [e setBuffer:L->rot_out offset:0 atIndex:1]; [e setBuffer:P->orot offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(3, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense1(e, P, 0, L->o.lrb, P->orot, L->o.R_LR, 3072, 6);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->o.R_LR, 6, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encVQ2x16Body(e, P, 0, &L->o, P->orot, P->dummy, out_f16, 1);
    }
}

// Real Metal 4.1 VQ3 2x64 GPU FFN slice (2048, 3072, or 4096 ch) with concurrent gate || up!
static void encodeGpuFFNSlice(id<MTLComputeCommandEncoder> e, PipeT *P, LayerGPU *L,
                              id<MTLBuffer> xbuf, id<MTLBuffer> y_out_f16) {
    int T = P->T;
    float eps = 1e-6f;
    uint32_t add0 = 0;
    [e setComputePipelineState:P->rmsnorm];
    [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:P->dummy offset:0 atIndex:1]; [e setBuffer:P->dummy offset:0 atIndex:2];
    [e setBuffer:L->ln2 offset:0 atIndex:3]; [e setBuffer:P->h32 offset:0 atIndex:4]; [e setBuffer:P->h16 offset:0 atIndex:5];
    [e setBytes:&add0 length:4 atIndex:6]; [e setBytes:&eps length:4 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:P->fwht];
    [e setBuffer:P->h32 offset:0 atIndex:0]; [e setBuffer:L->rot_mlp_in offset:0 atIndex:1]; [e setBuffer:P->hrot offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(5, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (L->ffn_g.R_LR > 0) {
        encDense1(e, P, 0, L->ffn_g.lrb, P->hrot, L->ffn_g.R_LR, HID, 8);
        encDense1(e, P, 1, L->ffn_u.lrb, P->hrot, L->ffn_u.R_LR, HID, 8);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->ffn_g.R_LR, 8, 1);
        encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->ffn_u.R_LR, 8, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    // Concurrent gate || up!
    encVQ2x64Body(e, P, 0, &L->ffn_g, P->hrot, P->ffn_g32, P->dummy, 0);
    encVQ2x64Body(e, P, 1, &L->ffn_u, P->hrot, P->ffn_u32, P->dummy, 0);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    uint32_t n = L->F_gpu * (uint32_t)T;
    [e setComputePipelineState:P->ffn_sm];
    [e setBuffer:P->ffn_g32 offset:0 atIndex:0]; [e setBuffer:P->ffn_u32 offset:0 atIndex:1];
    [e setBuffer:P->ffn_a32 offset:0 atIndex:2]; [e setBytes:&n length:4 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:P->fwht];
    [e setBuffer:P->ffn_a32 offset:0 atIndex:0]; [e setBuffer:L->rot_mlp_mid_gpu offset:0 atIndex:1]; [e setBuffer:P->ffn_arot offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(L->F_gpu / 1024, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    uint32_t d_splits = (L->F_gpu == 2048) ? 4 : (L->F_gpu == 3072 ? 6 : 8);
    if (L->ffn_d.R_LR > 0) {
        encDense1(e, P, 0, L->ffn_d.lrb, P->ffn_arot, L->ffn_d.R_LR, L->F_gpu, d_splits);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->ffn_d.R_LR, d_splits, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    encVQ2x64Body(e, P, 0, &L->ffn_d, P->ffn_arot, P->dummy, y_out_f16, 1);
}

// ---- Keep-alive thread ---------------------------------------------------------------------------------------------
static _Atomic int g_ka_stop = 0;
typedef struct { id<MTLCommandQueue> q; id<MTLComputePipelineState> pso; id<MTLBuffer> buf; } KAArgs;
static void *kaThread(void *arg) {
    KAArgs *a = (KAArgs *)arg;
    @autoreleasepool {
        uint32_t n = 4000;
        id<MTLCommandBuffer> prev = nil;
        while (!atomic_load_explicit(&g_ka_stop, memory_order_relaxed)) {
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:a->pso];
            [enc setBuffer:a->buf offset:0 atIndex:0];
            [enc setBytes:&n length:4 atIndex:1];
            for (int k = 0; k < 250; k++) [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            if (prev) [prev waitUntilCompleted];
            prev = cb;
        }
        if (prev) [prev waitUntilCompleted];
    }
    return NULL;
}

static void busyWaitUs(double us) { double t0 = now_us(); while (now_us() - t0 < us) {} }

static int checkF32(const char *label, const float *got, NSString *refPath, size_t n, double tol) {
    NSData *d = [NSData dataWithContentsOfFile:refPath];
    if (!d) die("missing ref %s", refPath.UTF8String);
    const float *ref = (const float *)d.bytes;
    double err2 = 0, ref2 = 0, dot = 0, g2 = 0, maxa = 0;
    for (size_t i = 0; i < n; i++) {
        double a = got[i], b = ref[i], df = a - b;
        err2 += df * df; ref2 += b * b; g2 += a * a; dot += a * b;
        if (fabs(df) > maxa) maxa = fabs(df);
    }
    double rel = sqrt(err2 / (ref2 + 1e-30));
    double cosv = dot / (sqrt(g2 * ref2) + 1e-30);
    int ok = (rel <= tol && isfinite(rel));
    printf("  %-36s rel=%.5f  cos=%.6f  max_abs=%.4f  [%s]\n", label, rel, cosv, maxa, ok ? "PASS" : "FAIL");
    return ok;
}

static void copyF16ToF32Sum(const _Float16 *a, const _Float16 *b, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = (float)a[i] + (float)b[i];
}

static void loadInitKV(NSString *refDir, const char *pfx, int rank, LayerGPU *L, uint32_t nKeys) {
    NSData *k8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/%@_K8_tp%d.i8", @(pfx), rank]];
    NSData *ks = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/%@_KS_tp%d.f16", @(pfx), rank]];
    NSData *v8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/%@_V8_tp%d.i8", @(pfx), rank]];
    NSData *vs = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/%@_VS_tp%d.f16", @(pfx), rank]];
    if (!k8 || !ks || !v8 || !vs) die("missing init KV %s rank %d", pfx, rank);
    const int8_t *sk = (const int8_t *)k8.bytes, *sv = (const int8_t *)v8.bytes;
    const uint16_t *sks = (const uint16_t *)ks.bytes, *svs = (const uint16_t *)vs.bytes;
    int8_t *dk = (int8_t *)L->K8.contents, *dv = (int8_t *)L->V8.contents;
    uint16_t *dks = (uint16_t *)L->KS.contents, *dvs = (uint16_t *)L->VS.contents;
    for (int kh = 0; kh < 2; kh++) {
        for (int d = 0; d < 256; d++)
            memcpy(dk + ((size_t)kh * 256 + d) * LMAX, sk + ((size_t)kh * 256 + d) * nKeys, nKeys);
        memcpy(dks + (size_t)kh * LMAX, sks + (size_t)kh * nKeys, nKeys * 2);
        memcpy(dv + (size_t)kh * LMAX * 256, sv + (size_t)kh * nKeys * 256, (size_t)nKeys * 256);
        memcpy(dvs + (size_t)kh * LMAX, svs + (size_t)kh * nKeys, nKeys * 2);
    }
}

// ---- Mode 1: Real-prompt p0=256 branched tree8 + GPU VQ3 FFN + GDN commit + p0=8192 parity -------------------------
static int runVerifyReal(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc, NSString *dataDir, NSString *tag) {
    printf("\n=== VERIFY_REAL [%s]: p0=256 Real Embeddings + Branched Tree8 + Hybrid ANE_6K||GPU_2K/3K + GDN Commit + p0=8192 KV ===\n",
           tag.UTF8String);
    PipeT P; initPipeT(dev, metalSrc, 8, &P);
    LayerGPU L0[4], L1[4];
    loadRank4(dev, dataDir, 0, P.dummy, L0);
    loadRank4(dev, dataDir, 1, P.dummy, L1);

    NSString *refDir = [dataDir stringByAppendingPathComponent:@"ref_real"];
    char err[2048];
    void *m0 = CAI.model_load([dataDir stringByAppendingFormat:@"/tp0_ffn6k_%@_L00-03.aimodel", tag].UTF8String, 0, 1, err, sizeof err);
    void *m1 = CAI.model_load([dataDir stringByAppendingFormat:@"/tp1_ffn6k_%@_L00-03.aimodel", tag].UTF8String, 0, 1, err, sizeof err);
    if (!m0 || !m1) die("CAI load 6k: %s", err);
    ANE4 ane0, ane1;
    loadANE4FromModel(m0, &ane0, @"_T8".UTF8String, 8);
    loadANE4FromModel(m1, &ane1, @"_T8".UTF8String, 8);

    const int tree_parent[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
    const int tree_depth[8] = {0, 1, 2, 3, 1, 2, 2, 3};
    const int commit_path[4] = {0, 1, 6, 7};
    TreeGDNPrm tp; AttnPrm ap;
    buildTreePrm(&tp, &ap, tree_parent, commit_path, 4, 8);

    // Load initial real p0=256 states
    for (int i = 0; i < 3; i++) {
        NSData *cs0 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_CS_L%d_tp0.f32", i]];
        NSData *s0  = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_S_L%d_tp0.f32", i]];
        NSData *cs1 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_CS_L%d_tp1.f32", i]];
        NSData *s1  = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_S_L%d_tp1.f32", i]];
        memcpy(L0[i].CS.contents, cs0.bytes, cs0.length); memcpy(L0[i].S.contents, s0.bytes, s0.length);
        memcpy(L1[i].CS.contents, cs1.bytes, cs1.length); memcpy(L1[i].S.contents, s1.bytes, s1.length);
    }
    {
        NSData *k8_0 = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"init_K8_L3_tp0.i8"]];
        NSData *ks_0 = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"init_KS_L3_tp0.f16"]];
        NSData *v8_0 = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"init_V8_L3_tp0.i8"]];
        NSData *vs_0 = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"init_VS_L3_tp0.f16"]];
        NSData *k8_1 = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"init_K8_L3_tp1.i8"]];
        NSData *ks_1 = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"init_KS_L3_tp1.f16"]];
        NSData *v8_1 = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"init_V8_L3_tp1.i8"]];
        NSData *vs_1 = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"init_VS_L3_tp1.f16"]];
        LayerGPU *Ls[2] = {&L0[3], &L1[3]};
        NSData *K8s[2] = {k8_0, k8_1}, *KSs[2] = {ks_0, ks_1}, *V8s[2] = {v8_0, v8_1}, *VSs[2] = {vs_0, vs_1};
        for (int r = 0; r < 2; r++) {
            const int8_t *sk = (const int8_t *)K8s[r].bytes, *sv = (const int8_t *)V8s[r].bytes;
            const uint16_t *sks = (const uint16_t *)KSs[r].bytes, *svs = (const uint16_t *)VSs[r].bytes;
            int8_t *dk = (int8_t *)Ls[r]->K8.contents, *dv = (int8_t *)Ls[r]->V8.contents;
            uint16_t *dks = (uint16_t *)Ls[r]->KS.contents, *dvs = (uint16_t *)Ls[r]->VS.contents;
            for (int kh = 0; kh < 2; kh++) {
                for (int d = 0; d < 256; d++) memcpy(dk + ((size_t)kh * 256 + d) * LMAX, sk + ((size_t)kh * 256 + d) * 256, 256);
                memcpy(dks + (size_t)kh * LMAX, sks + (size_t)kh * 256, 256 * 2);
                memcpy(dv + (size_t)kh * LMAX * 256, sv + (size_t)kh * 256 * 256, (size_t)256 * 256);
                memcpy(dvs + (size_t)kh * LMAX, svs + (size_t)kh * 256, 256 * 2);
            }
        }
    }

    id<MTLBuffer> xbuf = loadBuf(dev, [refDir stringByAppendingPathComponent:@"x0_tree.f16"], NULL);
    id<MTLBuffer> m0_out = allocBuf(dev, HID * 8 * 2), m1_out = allocBuf(dev, HID * 8 * 2);
    id<MTLBuffer> gffn0 = allocBuf(dev, HID * 8 * 2), gffn1 = allocBuf(dev, HID * 8 * 2);
    float *tmp = calloc(HID * 8, 4);
    int all_ok = 1;

    fillRoPEForDepths((float *)P.cs.contents, 256, tree_depth, 8);

    for (int i = 0; i < 4; i++) {
        // 1. Half-mixers TP0 & TP1
        id<MTLCommandBuffer> cb0 = [q commandBuffer];
        id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeHalfMixer(e0, &P, &L0[i], xbuf, P.dummy, P.dummy, 0, m0_out, 256, &tp, &ap);
        if (i < 3) {
            [e0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [e0 setComputePipelineState:P.g_rec_c];
            [e0 setBuffer:P.kh offset:0 atIndex:0]; [e0 setBuffer:P.dec offset:0 atIndex:1];
            [e0 setBuffer:P.U_pend offset:0 atIndex:2]; [e0 setBuffer:L0[i].S offset:0 atIndex:3];
            [e0 setBytes:&tp length:sizeof(tp) atIndex:4];
            [e0 dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [e0 endEncoding]; [cb0 commit]; [cb0 waitUntilCompleted];

        id<MTLCommandBuffer> cb1 = [q commandBuffer];
        id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeHalfMixer(e1, &P, &L1[i], xbuf, P.dummy, P.dummy, 0, m1_out, 256, &tp, &ap);
        if (i < 3) {
            [e1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [e1 setComputePipelineState:P.g_rec_c];
            [e1 setBuffer:P.kh offset:0 atIndex:0]; [e1 setBuffer:P.dec offset:0 atIndex:1];
            [e1 setBuffer:P.U_pend offset:0 atIndex:2]; [e1 setBuffer:L1[i].S offset:0 atIndex:3];
            [e1 setBytes:&tp length:sizeof(tp) atIndex:4];
            [e1 dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [e1 endEncoding]; [cb1 commit]; [cb1 waitUntilCompleted];

        copyF16ToF32Sum((const _Float16 *)m0_out.contents, (const _Float16 *)m1_out.contents, tmp, HID * 8);
        char lbl[64];
        snprintf(lbl, sizeof lbl, "L%d tree8 p0=256 mix_delta", i);
        all_ok &= checkF32(lbl, tmp, [refDir stringByAppendingFormat:@"/mix_delta_L%d.f32", i], HID * 8, i == 3 ? 0.02 : 0.01);

        // Verify post-commit GDN state for non-prefix accepted branch [0, 1, 6, 7]!
        if (i < 3) {
            snprintf(lbl, sizeof lbl, "L%d non-prefix commit_S tp0", i);
            all_ok &= checkF32(lbl, (const float *)L0[i].S.contents, [refDir stringByAppendingFormat:@"/commit_S_L%d_tp0.f32", i], 24 * 128 * 128, 0.01);
        }

        // Residual update x_mid = x + m0 + m1, pack into ANE x0 & x1
        add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)m0_out.contents, (const _Float16 *)m1_out.contents,
                       (_Float16 *)CAI.buf_addr(ane0.x[i]), ane0.xst[i][1], 8);
        packToANE((const _Float16 *)xbuf.contents, (_Float16 *)CAI.buf_addr(ane1.x[i]), ane1.xst[i][1], 8);

        // 2. Hybrid FFN: ANE || GPU (TP0 & TP1)
        id<MTLCommandBuffer> cbf0 = [q commandBuffer];
        id<MTLComputeCommandEncoder> ef0 = [cbf0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeGpuFFNSlice(ef0, &P, &L0[i], xbuf, gffn0);
        [ef0 endEncoding]; [cbf0 commit];
        if (CAI.run(1, &ane0.bind[i], NULL, err, sizeof err) != 0) die("cai ane0 L%d: %s", i, err);
        [cbf0 waitUntilCompleted];

        id<MTLCommandBuffer> cbf1 = [q commandBuffer];
        id<MTLComputeCommandEncoder> ef1 = [cbf1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeGpuFFNSlice(ef1, &P, &L1[i], xbuf, gffn1);
        [ef1 endEncoding]; [cbf1 commit];
        if (CAI.run(1, &ane1.bind[i], NULL, err, sizeof err) != 0) die("cai ane1 L%d: %s", i, err);
        [cbf1 waitUntilCompleted];

        // Check standalone GPU VQ3 2x64 slice against exact FP32 slice reference!
        const _Float16 *g0p = (const _Float16 *)gffn0.contents;
        for (int k = 0; k < HID * 8; k++) tmp[k] = (float)g0p[k];
        snprintf(lbl, sizeof lbl, "L%d GPU VQ3 2x64 %uKch slice", i, L0[i].F_gpu / 1024);
        all_ok &= checkF32(lbl, tmp, [refDir stringByAppendingFormat:@"/ffn_gpu0_L%d.f32", i], HID * 8, 0.01);

        // Combine all 4 FFN pieces (ANE0_6K + GPU0_2K + ANE1_6K + GPU1_3K)
        _Float16 *y0_tot = calloc(HID * 8, 2), *y1_tot = calloc(HID * 8, 2);
        sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(ane0.y[i]), ane0.yst[i][1], g0p, y0_tot, 8);
        sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(ane1.y[i]), ane1.yst[i][1], (const _Float16 *)gffn1.contents, y1_tot, 8);
        copyF16ToF32Sum(y0_tot, y1_tot, tmp, HID * 8);
        snprintf(lbl, sizeof lbl, "L%d Hybrid FFN (ANE6K+GPU2/3K)", i);
        all_ok &= checkF32(lbl, tmp, [refDir stringByAppendingFormat:@"/ffn_delta_L%d.f32", i], HID * 8, 0.015);

        // Update x = x_mid + y0_tot + y1_tot
        _Float16 *xp = (_Float16 *)xbuf.contents;
        for (int k = 0; k < HID * 8; k++) {
            float v = (float)xp[k] + (float)y0_tot[k] + (float)y1_tot[k];
            xp[k] = (_Float16)v;
            tmp[k] = v;
        }
        snprintf(lbl, sizeof lbl, "L%d cumulative after_layer", i);
        all_ok &= checkF32(lbl, tmp, [refDir stringByAppendingFormat:@"/after_layer_L%d.f32", i], HID * 8, 0.015);
        free(y0_tot); free(y1_tot);
    }

    // 3. Full p0=8192 multi-chunk (nc=8) branched tree8 INT8 KV attention parity on L3!
    NSData *x2_ref = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"after_layer_L2.f32"]];
    const float *x2f = (const float *)x2_ref.bytes;
    _Float16 *xp = (_Float16 *)xbuf.contents;
    for (int k = 0; k < HID * 8; k++) xp[k] = (_Float16)x2f[k];
    loadInitKV(refDir, "kv8k", 0, &L0[3], 8192);
    loadInitKV(refDir, "kv8k", 1, &L1[3], 8192);
    fillRoPEForDepths((float *)P.cs.contents, 8192, tree_depth, 8);

    id<MTLCommandBuffer> cb0 = [q commandBuffer];
    id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    encodeHalfMixer(e0, &P, &L0[3], xbuf, P.dummy, P.dummy, 0, m0_out, 8192, &tp, &ap);
    [e0 endEncoding]; [cb0 commit]; [cb0 waitUntilCompleted];

    id<MTLCommandBuffer> cb1 = [q commandBuffer];
    id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    encodeHalfMixer(e1, &P, &L1[3], xbuf, P.dummy, P.dummy, 0, m1_out, 8192, &tp, &ap);
    [e1 endEncoding]; [cb1 commit]; [cb1 waitUntilCompleted];

    copyF16ToF32Sum((const _Float16 *)m0_out.contents, (const _Float16 *)m1_out.contents, tmp, HID * 8);
    all_ok &= checkF32("L3 FULL p0=8192 nc=8 tree8 KV", tmp, [refDir stringByAppendingPathComponent:@"mix_delta_L3_p8192.f32"], HID * 8, 0.025);

    free(tmp);
    printf("VERIFY_REAL [%s]: %s\n", tag.UTF8String, all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

// ---- Mode 2: Comprehensive Single-Mac Timing (Hybrid ANE_6K||GPU_2K/3K vs Pure ANE_8K, T=8 & T=16, Commit) -----------
static void runBenchSingle(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc, NSString *dataDir, NSString *tag, int iters) {
    printf("\n=== BENCH_V2 [%s]: Pure ANE_8K vs Real Hybrid ANE_6K||GPU_2K(R0) & ANE_6K||GPU_3K(R1), T=8 & T=16 (iters=%d) ===\n",
           tag.UTF8String, iters);
    PipeT P8, P16;
    initPipeT(dev, metalSrc, 8, &P8);
    initPipeT(dev, metalSrc, 16, &P16);
    LayerGPU L0[4], L1[4];
    loadRank4(dev, dataDir, 0, P8.dummy, L0);
    loadRank4(dev, dataDir, 1, P8.dummy, L1);

    char err[2048];
    void *m0_6k = CAI.model_load([dataDir stringByAppendingFormat:@"/tp0_ffn6k_%@_L00-03.aimodel", tag].UTF8String, 0, 1, err, sizeof err);
    void *m1_6k = CAI.model_load([dataDir stringByAppendingFormat:@"/tp1_ffn6k_%@_L00-03.aimodel", tag].UTF8String, 0, 1, err, sizeof err);
    void *m0_8k = CAI.model_load([dataDir stringByAppendingFormat:@"/tp0_ffn8k_%@_L00-03.aimodel", tag].UTF8String, 0, 1, err, sizeof err);
    if (!m0_6k || !m1_6k || !m0_8k) die("CAI load bench: %s", err);

    ANE4 a0_6k_8, a0_6k_16, a1_6k_8, a1_6k_16, a0_8k_8;
    loadANE4FromModel(m0_6k, &a0_6k_8, @"_T8".UTF8String, 8);
    loadANE4FromModel(m0_6k, &a0_6k_16, @"_T16".UTF8String, 16);
    loadANE4FromModel(m1_6k, &a1_6k_8, @"_T8".UTF8String, 8);
    loadANE4FromModel(m1_6k, &a1_6k_16, @"_T16".UTF8String, 16);
    loadANE4FromModel(m0_8k, &a0_8k_8, @"_T8".UTF8String, 8);

    // Start keep-alive thread
    id<MTLCommandQueue> kaQ = [dev newCommandQueue];
    KAArgs kaA = {kaQ, P8.ka_spin, P8.ka_buf};
    atomic_store(&g_ka_stop, 0);
    pthread_t kaTid;
    pthread_create(&kaTid, NULL, kaThread, &kaA);
    usleep(20000);

    id<MTLBuffer> x8 = allocBuf(dev, HID * 8 * 2), r0_8 = allocBuf(dev, HID * 8 * 2), r1_8 = allocBuf(dev, HID * 8 * 2);
    id<MTLBuffer> x16 = allocBuf(dev, HID * 16 * 2), r0_16 = allocBuf(dev, HID * 16 * 2), r1_16 = allocBuf(dev, HID * 16 * 2);
    _Float16 *send8 = calloc(HID * 8, 2), *send16 = calloc(HID * 16, 2);
    double *ts = calloc(iters, sizeof(double)), *tg = calloc(iters, sizeof(double)), *ta = calloc(iters, sizeof(double));

    const int tree_parent8[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
    const int tree_depth8[8] = {0, 1, 2, 3, 1, 2, 2, 3};
    const int commit_path[4] = {0, 1, 6, 7};
    TreeGDNPrm tp8; AttnPrm ap8;
    buildTreePrm(&tp8, &ap8, tree_parent8, commit_path, 4, 8);
    fillRoPEForDepths((float *)P8.cs.contents, 8192, tree_depth8, 8);

    TreeGDNPrm tp16; AttnPrm ap16;
    buildChainPrm(&tp16, &ap16, 16);
    int d16[16]; for (int i = 0; i < 16; i++) d16[i] = i;
    fillRoPEForDepths((float *)P16.cs.contents, 8192, d16, 16);

    // 1. Standalone FFN comparison (Pure ANE_8K vs Real Hybrid ANE_6K||GPU_2K R0 vs ANE_6K||GPU_3K R1 vs T=16 R0)
    for (int it = -10; it < iters; it++) {
        double t0 = now_us();
        for (int i = 0; i < 4; i++) CAI.run(1, &a0_8k_8.bind[i], NULL, err, sizeof err);
        if (it >= 0) ts[it] = (now_us() - t0) / 4.0;
    }
    qsort(ts, iters, sizeof(double), cmpd);
    printf("FFN_PURE_ANE8K_R0_T8   [%s]: med %6.1f us/L (p10 %5.1f p90 %5.1f) | 64L=%5.2f ms\n",
           tag.UTF8String, ts[iters/2], ts[iters/10], ts[iters*9/10], ts[iters/2]*64.0/1e3);

    // Standalone GPU VQ3 FFN slice timing
    for (int rk = 0; rk < 2; rk++) {
        LayerGPU *L = rk ? L1 : L0;
        for (int it = -10; it < iters; it++) {
            double t0 = now_us(), hw = 0;
            for (int i = 0; i < 4; i++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(e, &P8, &L[i], x8, P8.ffn_y16);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                hw += (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
            }
            if (it >= 0) { ts[it] = (now_us() - t0) / 4.0; tg[it] = hw / 4.0; }
        }
        qsort(ts, iters, sizeof(double), cmpd); qsort(tg, iters, sizeof(double), cmpd);
        printf("FFN_GPU_VQ3_R%d_%uKCH_ALONE [%s]: wall %5.1f us/L (hw %5.1f us/L)\n",
               rk, L[0].F_gpu / 1024, tag.UTF8String, ts[iters/2], tg[iters/2]);
    }

    // Real Hybrid ANE || GPU (R0 T=8, R1 T=8, R0 T=16, R1 T=16)
    for (int mode = 0; mode < 4; mode++) {
        int rk = (mode == 1 || mode == 3) ? 1 : 0;
        int is16 = (mode >= 2);
        LayerGPU *L = rk ? L1 : L0;
        PipeT *P = is16 ? &P16 : &P8;
        ANE4 *A = (mode == 0) ? &a0_6k_8 : (mode == 1 ? &a1_6k_8 : (mode == 2 ? &a0_6k_16 : &a1_6k_16));
        id<MTLBuffer> xb = is16 ? x16 : x8;
        _Float16 *sb = is16 ? send16 : send8;
        int Tv = is16 ? 16 : 8;
        uint32_t gpuK = L[0].F_gpu / 1024;
        uint32_t aneK = (rk ? 9 : 8) - gpuK;
        for (int it = -10; it < iters; it++) {
            double t0 = now_us(), hw = 0, an = 0;
            for (int i = 0; i < 4; i++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(e, P, &L[i], xb, P->ffn_y16);
                [e endEncoding]; [cb commit];
                double ta0 = now_us();
                CAI.run(1, &A->bind[i], NULL, err, sizeof err);
                an += now_us() - ta0;
                [cb waitUntilCompleted];
                hw += (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(A->y[i]), A->yst[i][1], (const _Float16 *)P->ffn_y16.contents, sb, Tv);
            }
            if (it >= 0) { ts[it] = (now_us() - t0) / 4.0; tg[it] = hw / 4.0; ta[it] = an / 4.0; }
        }
        qsort(ts, iters, sizeof(double), cmpd); qsort(tg, iters, sizeof(double), cmpd); qsort(ta, iters, sizeof(double), cmpd);
        printf("FFN_HYB_R%d_%uK+%uK_T%-2d  [%s]: wall %5.1f us/L (p10 %5.1f p90 %5.1f | ANE %5.1f GPUhw %5.1f) | 64L=%5.2f ms\n",
               rk, aneK, gpuK, Tv, tag.UTF8String, ts[iters/2], ts[iters/10], ts[iters*9/10], ta[iters/2], tg[iters/2], ts[iters/2]*64.0/1e3);
    }

    // 2. Full 4-layer Tree8 & T=16 Arch 3A loop with REAL Hybrid FFN (R0, R1, and R0 T=16) + 2x23us sim RDMA
    uint32_t ctxs[4] = {8192, 32768, 65536, 98304};
    for (int mode = 0; mode < 3; mode++) {
        LayerGPU *L = (mode == 1) ? L1 : L0;
        PipeT *P = (mode == 2) ? &P16 : &P8;
        ANE4 *A = (mode == 0) ? &a0_6k_8 : (mode == 1 ? &a1_6k_8 : &a0_6k_16);
        id<MTLBuffer> xb = (mode == 2) ? x16 : x8;
        id<MTLBuffer> r0b = (mode == 2) ? r0_16 : r0_8, r1b = (mode == 2) ? r1_16 : r1_8;
        _Float16 *sb = (mode == 2) ? send16 : send8;
        int Tv = (mode == 2) ? 16 : 8;
        double rdma_us = (mode == 2) ? 26.0 : 23.0;
        TreeGDNPrm *tp = (mode == 2) ? &tp16 : &tp8;
        AttnPrm *ap = (mode == 2) ? &ap16 : &ap8;
        const char *mn = (mode == 0) ? "ARCH3A_HYB_R0_TREE8" : (mode == 1 ? "ARCH3A_HYB_R1_TREE8" : "ARCH3A_HYB_R0_T16  ");
        for (int ci = 0; ci < 4; ci++) {
            uint32_t ctx = ctxs[ci];
            uint32_t p0 = ctx - (uint32_t)Tv;
            for (int it = -6; it < iters; it++) {
                double t0 = now_us();
                for (int i = 0; i < 4; i++) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encodeHalfMixer(e, P, &L[i], xb, r0b, r1b, 1, P->mix_y16, p0, tp, ap);
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    busyWaitUs(rdma_us);
                    add3AndPackANE((_Float16 *)xb.contents, (const _Float16 *)P->mix_y16.contents, (const _Float16 *)r1b.contents,
                                   (_Float16 *)CAI.buf_addr(A->x[i]), A->xst[i][1], Tv);

                    id<MTLCommandBuffer> cbf = [q commandBuffer];
                    id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encodeGpuFFNSlice(ef, P, &L[i], xb, P->ffn_y16);
                    [ef endEncoding]; [cbf commit];
                    CAI.run(1, &A->bind[i], NULL, err, sizeof err);
                    [cbf waitUntilCompleted];
                    sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(A->y[i]), A->yst[i][1], (const _Float16 *)P->ffn_y16.contents, sb, Tv);
                    busyWaitUs(rdma_us);
                }
                if (it >= 0) ts[it] = now_us() - t0;
            }
            qsort(ts, iters, sizeof(double), cmpd);
            printf("%s [%s] ctx=%5u: 4L=%6.1fus (p10 %6.1f p90 %6.1f) | 64L=%5.2f ms\n",
                   mn, tag.UTF8String, ctx, ts[iters/2], ts[iters/10], ts[iters*9/10], ts[iters/2]*16.0/1e3);
        }
    }

    // 3. Measure full 64-layer accepted-row state commit (48 GDN conv+state commit + 16 Attn KV compact in 1 CB!)
    for (int it = -6; it < iters; it++) {
        double t0 = now_us();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        uint32_t p0c = 8192, lm = LMAX;
        for (int rep = 0; rep < 16; rep++) {
            for (int i = 0; i < 3; i++) {
                [e setComputePipelineState:P8.g_conv_c];
                [e setBuffer:P8.qkv_or_qg offset:0 atIndex:0]; [e setBuffer:L0[i].CS offset:0 atIndex:1];
                [e setBytes:&tp8 length:sizeof(tp8) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake((5120 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e setComputePipelineState:P8.g_rec_c];
                [e setBuffer:P8.kh offset:0 atIndex:0]; [e setBuffer:P8.dec offset:0 atIndex:1];
                [e setBuffer:P8.U_pend offset:0 atIndex:2]; [e setBuffer:L0[i].S offset:0 atIndex:3];
                [e setBytes:&tp8 length:sizeof(tp8) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [e setComputePipelineState:P8.a_comp];
            [e setBuffer:L0[3].K8 offset:0 atIndex:0]; [e setBuffer:L0[3].KS offset:0 atIndex:1];
            [e setBuffer:L0[3].V8 offset:0 atIndex:2]; [e setBuffer:L0[3].VS offset:0 atIndex:3];
            [e setBytes:&tp8 length:sizeof(tp8) atIndex:4]; [e setBytes:&p0c length:4 atIndex:5]; [e setBytes:&lm length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(1, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (it >= 0) { ts[it] = now_us() - t0; tg[it] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6; }
    }
    qsort(ts, iters, sizeof(double), cmpd); qsort(tg, iters, sizeof(double), cmpd);
    printf("COMMIT_64L_STATE (48 GDN + 16 KV): wall %6.1f us (hw %6.1f us) = %.2f ms\n",
           ts[iters/2], tg[iters/2], ts[iters/2]/1e3);

    atomic_store(&g_ka_stop, 1);
    pthread_join(kaTid, NULL);
    free(send8); free(send16); free(ts); free(tg); free(ta);
}

// ---- Mode 3: REAL TWO-MAC RDMA ALLREDUCE (Rank 0 on m6 <-> Rank 1 on m6b) ------------------------------------------
static int runRdmaTP2(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc, NSString *dataDir, NSString *tag,
                      int rank, const char *devname, const char *peer, int port, int T, int iters) {
    printf("\n=== RDMA_TP2 [%s] rank=%d dev=%s peer=%s T=%d iters=%d ===\n",
           tag.UTF8String, rank, devname, peer ? peer : "LISTEN", T, iters);
    PipeT P; initPipeT(dev, metalSrc, T, &P);
    LayerGPU L[4];
    loadRank4(dev, dataDir, rank, P.dummy, L);

    char err[2048];
    NSString *anePath = [dataDir stringByAppendingFormat:@"/tp%d_ffn6k_%@_L00-03.aimodel", rank, tag];
    void *m = CAI.model_load(anePath.UTF8String, 0, 1, err, sizeof err);
    if (!m) die("CAI load %s: %s", anePath.UTF8String, err);
    ANE4 A;
    loadANE4FromModel(m, &A, T == 16 ? "_T16" : "_T8", T);

    size_t msgBytes = (size_t)HID * (size_t)T * 2; // 80 KB (T=8) or 160 KB (T=16)
    rdma_t rdma;
    rdma_open(&rdma, devname, peer, port, msgBytes);
    rdma_connect_msg(&rdma, msgBytes);

    // Zero-copy Metal shared buffers registered directly as RDMA MRs!
    id<MTLBuffer> xbuf = allocBuf(dev, msgBytes);
    id<MTLBuffer> ffn_send = allocBuf(dev, msgBytes);
    struct ibv_mr *mr_mix = ibv_reg_mr(rdma.pd, P.mix_y16.contents, msgBytes, IBV_ACCESS_LOCAL_WRITE);
    struct ibv_mr *mr_ffn = ibv_reg_mr(rdma.pd, ffn_send.contents, msgBytes, IBV_ACCESS_LOCAL_WRITE);
    if (!mr_mix || !mr_ffn) die("ibv_reg_mr Metal shared buf failed: %s", strerror(errno));
    printf("RDMA zero-copy Metal MRs registered OK (msg=%zu B, slot=%zu B)\n", msgBytes, rdma.slot);

    // 1. Live two-Mac parity verification on real p0=256 branched tree8!
    NSString *refDir = [dataDir stringByAppendingPathComponent:@"ref_real"];
    const int tree_parent8[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
    const int tree_depth8[8] = {0, 1, 2, 3, 1, 2, 2, 3};
    const int commit_path[4] = {0, 1, 6, 7};
    TreeGDNPrm tp; AttnPrm ap;
    if (T == 8) buildTreePrm(&tp, &ap, tree_parent8, commit_path, 4, 8);
    else buildChainPrm(&tp, &ap, T);

    if (T == 8) {
        NSData *x0d = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"x0_tree.f16"]];
        memcpy(xbuf.contents, x0d.bytes, msgBytes);
        for (int i = 0; i < 3; i++) {
            NSData *csd = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_CS_L%d_tp%d.f32", i, rank]];
            NSData *sd  = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_S_L%d_tp%d.f32", i, rank]];
            memcpy(L[i].CS.contents, csd.bytes, csd.length); memcpy(L[i].S.contents, sd.bytes, sd.length);
        }
        {
            NSData *k8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_K8_L3_tp%d.i8", rank]];
            NSData *ks = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_KS_L3_tp%d.f16", rank]];
            NSData *v8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_V8_L3_tp%d.i8", rank]];
            NSData *vs = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_VS_L3_tp%d.f16", rank]];
            const int8_t *sk = k8.bytes, *sv = v8.bytes; const uint16_t *sks = ks.bytes, *svs = vs.bytes;
            int8_t *dk = L[3].K8.contents, *dv = L[3].V8.contents; uint16_t *dks = L[3].KS.contents, *dvs = L[3].VS.contents;
            for (int kh = 0; kh < 2; kh++) {
                for (int d = 0; d < 256; d++) memcpy(dk + ((size_t)kh * 256 + d) * LMAX, sk + ((size_t)kh * 256 + d) * 256, 256);
                memcpy(dks + (size_t)kh * LMAX, sks + (size_t)kh * 256, 256 * 2);
                memcpy(dv + (size_t)kh * LMAX * 256, sv + (size_t)kh * 256 * 256, (size_t)256 * 256);
                memcpy(dvs + (size_t)kh * LMAX, svs + (size_t)kh * 256, 256 * 2);
            }
        }
        fillRoPEForDepths((float *)P.cs.contents, 256, tree_depth8, 8);
        tcp_barrier(rdma.tcp_fd);
        for (int i = 0; i < 4; i++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encodeHalfMixer(e, &P, &L[i], xbuf, P.dummy, P.dummy, 0, P.mix_y16, 256, &tp, &ap);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            int sl1 = rdma_exchange_mr(&rdma, P.mix_y16.contents, mr_mix, msgBytes);
            add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)P.mix_y16.contents,
                           (const _Float16 *)(rdma.rbuf + sl1 * rdma.slot),
                           (_Float16 *)CAI.buf_addr(A.x[i]), A.xst[i][1], 8);
            rdma_post_recv(&rdma, sl1);

            id<MTLCommandBuffer> cbf = [q commandBuffer];
            id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encodeGpuFFNSlice(ef, &P, &L[i], xbuf, P.ffn_y16);
            [ef endEncoding]; [cbf commit];
            CAI.run(1, &A.bind[i], NULL, err, sizeof err);
            [cbf waitUntilCompleted];
            sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(A.y[i]), A.yst[i][1], (const _Float16 *)P.ffn_y16.contents,
                            (_Float16 *)ffn_send.contents, 8);
            int sl2 = rdma_exchange_mr(&rdma, ffn_send.contents, mr_ffn, msgBytes);
            _Float16 *xp = (_Float16 *)xbuf.contents, *f0 = (_Float16 *)ffn_send.contents, *f1 = (_Float16 *)(rdma.rbuf + sl2 * rdma.slot);
            for (int k = 0; k < HID * 8; k++) xp[k] = (_Float16)((float)xp[k] + (float)f0[k] + (float)f1[k]);
            rdma_post_recv(&rdma, sl2);
        }
        float *got = calloc(HID * 8, 4);
        const _Float16 *xp = (const _Float16 *)xbuf.contents;
        for (int k = 0; k < HID * 8; k++) got[k] = (float)xp[k];
        int ok = checkF32("LIVE_2MAC_RDMA L3 after_layer", got, [refDir stringByAppendingPathComponent:@"after_layer_L3.f32"], HID * 8, 0.015);
        free(got);
        if (!ok) return 1;
    }

    // 2. Timed lockstep two-Mac RDMA benchmark at 8K / 32K / 64K / 96K!
    // Reset xbuf to real finite x0_tree at the start of every 4L iteration so residual sums never overflow fp16 -> Inf/NaN!
    _Float16 *x0_finite = calloc(HID * T, 2);
    if (T == 8) {
        NSData *x0d = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"x0_tree.f16"]];
        memcpy(x0_finite, x0d.bytes, msgBytes);
    } else {
        NSData *x0d = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"x0_tree.f16"]];
        const _Float16 *s8 = (const _Float16 *)x0d.bytes;
        for (int c = 0; c < HID; c++) for (int t = 0; t < T; t++) x0_finite[c * T + t] = s8[c * 8 + (t & 7)];
    }
    // Also populate finite KV scales across LMAX so attention reads realistic finite values (no NaN/subnormal traps)
    {
        _Float16 *ks = (_Float16 *)L[3].KS.contents, *vs = (_Float16 *)L[3].VS.contents;
        for (size_t k = 0; k < (size_t)2 * LMAX; k++) {
            if ((float)ks[k] == 0.0f) ks[k] = (_Float16)0.02f;
            if ((float)vs[k] == 0.0f) vs[k] = (_Float16)0.02f;
        }
    }

    id<MTLCommandQueue> kaQ = [dev newCommandQueue];
    KAArgs kaA = {kaQ, P.ka_spin, P.ka_buf};
    atomic_store(&g_ka_stop, 0);
    pthread_t kaTid;
    pthread_create(&kaTid, NULL, kaThread, &kaA);
    usleep(20000);

    double *ts = calloc(iters, sizeof(double)), *tmix = calloc(iters, sizeof(double)), *tffn = calloc(iters, sizeof(double));
    double *tane = calloc(iters, sizeof(double)), *tghw = calloc(iters, sizeof(double));
    double *tr1 = calloc(iters, sizeof(double)), *tr2 = calloc(iters, sizeof(double));
    uint32_t ctxs[4] = {8192, 32768, 65536, 98304};
    for (int ci = 0; ci < 4; ci++) {
        uint32_t ctx = ctxs[ci], p0 = ctx - (uint32_t)T;
        tcp_barrier(rdma.tcp_fd);
        for (int it = -10; it < iters; it++) {
            memcpy(xbuf.contents, x0_finite, msgBytes);
            double t0 = now_us(), m_tot = 0, f_tot = 0, a_tot = 0, g_tot = 0, r1_tot = 0, r2_tot = 0;
            for (int i = 0; i < 4; i++) {
                double tm0 = now_us();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixer(e, &P, &L[i], xbuf, P.dummy, P.dummy, 0, P.mix_y16, p0, &tp, &ap);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                m_tot += now_us() - tm0;

                double trs = now_us();
                int sl1 = rdma_exchange_mr(&rdma, P.mix_y16.contents, mr_mix, msgBytes);
                add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)P.mix_y16.contents,
                               (const _Float16 *)(rdma.rbuf + sl1 * rdma.slot),
                               (_Float16 *)CAI.buf_addr(A.x[i]), A.xst[i][1], T);
                rdma_post_recv(&rdma, sl1);
                r1_tot += now_us() - trs;

                double tf0 = now_us();
                id<MTLCommandBuffer> cbf = [q commandBuffer];
                id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(ef, &P, &L[i], xbuf, P.ffn_y16);
                [ef endEncoding]; [cbf commit];
                double ta0 = now_us();
                CAI.run(1, &A.bind[i], NULL, err, sizeof err);
                a_tot += now_us() - ta0;
                [cbf waitUntilCompleted];
                g_tot += (cbf.GPUEndTime - cbf.GPUStartTime) * 1e6;
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(A.y[i]), A.yst[i][1], (const _Float16 *)P.ffn_y16.contents,
                                (_Float16 *)ffn_send.contents, T);
                f_tot += now_us() - tf0;

                double trs2 = now_us();
                int sl2 = rdma_exchange_mr(&rdma, ffn_send.contents, mr_ffn, msgBytes);
                _Float16 *xp = (_Float16 *)xbuf.contents, *f0 = (_Float16 *)ffn_send.contents, *f1 = (_Float16 *)(rdma.rbuf + sl2 * rdma.slot);
                for (int k = 0; k < HID * T; k += 8) {
                    float16x8_t s = vaddq_f16(vld1q_f16((const float16_t *)(xp + k)),
                                              vaddq_f16(vld1q_f16((const float16_t *)(f0 + k)), vld1q_f16((const float16_t *)(f1 + k))));
                    vst1q_f16((float16_t *)(xp + k), s);
                }
                rdma_post_recv(&rdma, sl2);
                r2_tot += now_us() - trs2;
            }
            if (it >= 0) {
                ts[it] = now_us() - t0; tmix[it] = m_tot / 4.0; tffn[it] = f_tot / 4.0;
                tane[it] = a_tot / 4.0; tghw[it] = g_tot / 4.0;
                tr1[it] = r1_tot / 4.0; tr2[it] = r2_tot / 4.0;
            }
        }
        int nans = 0;
        const _Float16 *xp = (const _Float16 *)xbuf.contents;
        for (int k = 0; k < HID * T; k++) if (!isfinite((float)xp[k])) nans++;
        qsort(ts, iters, sizeof(double), cmpd); qsort(tmix, iters, sizeof(double), cmpd); qsort(tffn, iters, sizeof(double), cmpd);
        qsort(tane, iters, sizeof(double), cmpd); qsort(tghw, iters, sizeof(double), cmpd);
        qsort(tr1, iters, sizeof(double), cmpd); qsort(tr2, iters, sizeof(double), cmpd);
        printf("LIVE_2MAC_RDMA [%s] rank=%d T=%2d ctx=%5u: 4L=%6.1fus (p10 %6.1f p90 %6.1f) | mix=%5.1f ffn=%5.1f(ane=%5.1f gpuhw=%5.1f) ar1=%5.1f ar2=%5.1f us | nan=%d | 64L=%5.2f ms\n",
               tag.UTF8String, rank, T, ctx, ts[iters/2], ts[iters/10], ts[iters*9/10],
               tmix[iters/2], tffn[iters/2], tane[iters/2], tghw[iters/2], tr1[iters/2], tr2[iters/2], nans, ts[iters/2]*16.0/1e3);
    }

    atomic_store(&g_ka_stop, 1);
    pthread_join(kaTid, NULL);
    free(x0_finite); free(ts); free(tmix); free(tffn); free(tane); free(tghw); free(tr1); free(tr2);
    ibv_dereg_mr(mr_mix); ibv_dereg_mr(mr_ffn);
    return 0;
}

// ---- Mode 4: Single-Mac 3-Way Input Diagnostic (Zero vs Real-Finite-Reset vs Unreset-NaN) --------------------------
static void runDiagNaN(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc, NSString *dataDir, NSString *tag, int rank, int iters) {
    printf("\n=== DIAG_NAN [%s] rank=%d (iters=%d): Zero vs Real-Finite-Reset vs Unreset-Overflow ===\n",
           tag.UTF8String, rank, iters);
    PipeT P; initPipeT(dev, metalSrc, 8, &P);
    LayerGPU L[4];
    loadRank4(dev, dataDir, rank, P.dummy, L);
    NSString *refDir = [dataDir stringByAppendingPathComponent:@"ref_real"];
    NSData *x0d = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"x0_tree.f16"]];

    char err[2048];
    NSString *anePath = [dataDir stringByAppendingFormat:@"/tp%d_ffn6k_%@_L00-03.aimodel", rank, tag];
    void *m = CAI.model_load(anePath.UTF8String, 0, 1, err, sizeof err);
    if (!m) die("CAI load %s: %s", anePath.UTF8String, err);
    ANE4 A; loadANE4FromModel(m, &A, "_T8", 8);

    const int tree_parent8[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
    const int tree_depth8[8] = {0, 1, 2, 3, 1, 2, 2, 3};
    const int commit_path[4] = {0, 1, 6, 7};
    TreeGDNPrm tp; AttnPrm ap;
    buildTreePrm(&tp, &ap, tree_parent8, commit_path, 4, 8);
    fillRoPEForDepths((float *)P.cs.contents, 8192, tree_depth8, 8);

    id<MTLCommandQueue> kaQ = [dev newCommandQueue];
    KAArgs kaA = {kaQ, P.ka_spin, P.ka_buf};
    atomic_store(&g_ka_stop, 0);
    pthread_t kaTid;
    pthread_create(&kaTid, NULL, kaThread, &kaA);
    usleep(20000);

    id<MTLBuffer> xbuf = allocBuf(dev, HID * 8 * 2), ffn_send = allocBuf(dev, HID * 8 * 2);
    double *ts = calloc(iters, sizeof(double)), *tm = calloc(iters, sizeof(double)), *tf = calloc(iters, sizeof(double));
    double *ta = calloc(iters, sizeof(double)), *tg = calloc(iters, sizeof(double));
    const char *names[5] = {"1_BASE_FINITE   ", "2_WITH_IBV_MR   ", "3_SLEEP3S_NOQOS ", "4_SLEEP3S_UIQOS ", "5_NO_KA_UIQOS   "};
    struct ibv_context *ictx = NULL; struct ibv_pd *ipd = NULL; struct ibv_mr *im1 = NULL, *im2 = NULL;
    double *tpk = calloc(iters, sizeof(double)), *tsm = calloc(iters, sizeof(double)), *trs = calloc(iters, sizeof(double));

    for (int mode = 0; mode < 5; mode++) {
        if (mode == 1) {
            int nd = 0; struct ibv_device **dl = ibv_get_device_list(&nd);
            for (int d = 0; d < nd; d++) if (!strcmp(ibv_get_device_name(dl[d]), "rdma_en2")) ictx = ibv_open_device(dl[d]);
            ibv_free_device_list(dl);
            if (ictx) {
                ipd = ibv_alloc_pd(ictx);
                im1 = ibv_reg_mr(ipd, P.mix_y16.contents, HID * 8 * 2, IBV_ACCESS_LOCAL_WRITE);
                im2 = ibv_reg_mr(ipd, ffn_send.contents, HID * 8 * 2, IBV_ACCESS_LOCAL_WRITE);
            }
        }
        if (mode == 2) {
            sleep(3);
        }
        if (mode == 3) {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            sleep(3);
        }
        if (mode == 4) {
            atomic_store(&g_ka_stop, 1);
            pthread_join(kaTid, NULL);
        }
        uint32_t p0 = 8192 - 8;
        for (int it = -10; it < iters; it++) {
            memcpy(xbuf.contents, x0d.bytes, HID * 8 * 2);
            double t0 = now_us(), m_t = 0, f_t = 0, a_t = 0, g_t = 0, pk_t = 0, sm_t = 0, rs_t = 0;
            for (int i = 0; i < 4; i++) {
                double tm0 = now_us();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixer(e, &P, &L[i], xbuf, P.dummy, P.dummy, 0, P.mix_y16, p0, &tp, &ap);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                m_t += now_us() - tm0;

                busyWaitUs(23.0);
                double tp0 = now_us();
                add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)P.mix_y16.contents, (const _Float16 *)P.mix_y16.contents,
                               (_Float16 *)CAI.buf_addr(A.x[i]), A.xst[i][1], 8);
                pk_t += now_us() - tp0;

                double tf0 = now_us();
                id<MTLCommandBuffer> cbf = [q commandBuffer];
                id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(ef, &P, &L[i], xbuf, P.ffn_y16);
                [ef endEncoding]; [cbf commit];
                double ta0 = now_us();
                CAI.run(1, &A.bind[i], NULL, err, sizeof err);
                a_t += now_us() - ta0;
                [cbf waitUntilCompleted];
                g_t += (cbf.GPUEndTime - cbf.GPUStartTime) * 1e6;
                double tsm0 = now_us();
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(A.y[i]), A.yst[i][1], (const _Float16 *)P.ffn_y16.contents,
                                (_Float16 *)ffn_send.contents, 8);
                sm_t += now_us() - tsm0;
                f_t += now_us() - tf0;

                busyWaitUs(23.0);
                double trs0 = now_us();
                _Float16 *xp = (_Float16 *)xbuf.contents, *f0 = (_Float16 *)ffn_send.contents;
                for (int k = 0; k < HID * 8; k += 8) {
                    float16x8_t v0 = vld1q_f16((const float16_t *)(f0 + k));
                    vst1q_f16((float16_t *)(xp + k), vaddq_f16(vld1q_f16((const float16_t *)(xp + k)), vaddq_f16(v0, v0)));
                }
                rs_t += now_us() - trs0;
            }
            if (it >= 0) {
                ts[it] = now_us() - t0; tm[it] = m_t / 4.0; tf[it] = f_t / 4.0; ta[it] = a_t / 4.0; tg[it] = g_t / 4.0;
                tpk[it] = pk_t / 4.0; tsm[it] = sm_t / 4.0; trs[it] = rs_t / 4.0;
            }
        }
        qsort(ts, iters, sizeof(double), cmpd); qsort(tm, iters, sizeof(double), cmpd); qsort(tf, iters, sizeof(double), cmpd);
        qsort(ta, iters, sizeof(double), cmpd); qsort(tg, iters, sizeof(double), cmpd);
        qsort(tpk, iters, sizeof(double), cmpd); qsort(tsm, iters, sizeof(double), cmpd); qsort(trs, iters, sizeof(double), cmpd);
        printf("%s: 4L=%6.1fus (64L=%5.2f ms) | mix=%5.1f pk=%4.1f ffn=%5.1f(ane=%5.1f g=%5.1f) sm=%4.1f rs=%4.1f\n",
               names[mode], ts[iters/2], ts[iters/2]*16.0/1e3, tm[iters/2], tpk[iters/2], tf[iters/2], ta[iters/2], tg[iters/2], tsm[iters/2], trs[iters/2]);
    }
    if (im1) ibv_dereg_mr(im1);
    if (im2) ibv_dereg_mr(im2);
    if (ipd) ibv_dealloc_pd(ipd);
    if (ictx) ibv_close_device(ictx);
    free(ts); free(tm); free(tf); free(ta); free(tg); free(tpk); free(tsm); free(trs);
}

static inline uint32_t shm_exchange(Tp2Shm *shm, uint64_t *seqp, uint32_t bytes) {
    uint64_t s = ++(*seqp);
    atomic_store_explicit(&shm->cmd_op, 1, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, bytes, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {}
    return atomic_load_explicit(&shm->recv_slot, memory_order_relaxed);
}
static inline void shm_release(Tp2Shm *shm, uint64_t seq) {
    atomic_store_explicit(&shm->rel_seq, seq, memory_order_release);
}
static inline void shm_barrier(Tp2Shm *shm, uint64_t *seqp) {
    uint64_t s = ++(*seqp);
    atomic_store_explicit(&shm->cmd_op, 2, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {}
}
static inline void shm_quit(Tp2Shm *shm, uint64_t *seqp) {
    uint64_t s = ++(*seqp);
    atomic_store_explicit(&shm->cmd_op, 3, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {}
}

// ---- Mode 5: Zero-Socket Live Two-Mac RDMA via Separate Helper Process (--rdma-shm) --------------------------------
static int runRdmaShm(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc, NSString *dataDir, NSString *tag,
                      int rank, const char *shm_name, int T, int iters) {
    printf("\n=== RDMA_SHM [%s] rank=%d shm=%s T=%d iters=%d ===\n", tag.UTF8String, rank, shm_name, T, iters);
    PipeT P; initPipeT(dev, metalSrc, T, &P);
    LayerGPU L[4];
    loadRank4(dev, dataDir, rank, P.dummy, L);

    char err[2048];
    NSString *anePath = [dataDir stringByAppendingFormat:@"/tp%d_ffn6k_%@_L00-03.aimodel", rank, tag];
    void *m = CAI.model_load(anePath.UTF8String, 0, 1, err, sizeof err);
    if (!m) die("CAI load %s: %s", anePath.UTF8String, err);
    ANE4 A;
    loadANE4FromModel(m, &A, T == 16 ? "_T16" : "_T8", T);

    // Attach to helper's POSIX shared memory (wait up to 30s for helper to create & set ready=1)
    int sfd = -1;
    for (int w = 0; w < 300; w++) {
        sfd = shm_open(shm_name, O_RDWR, 0600);
        if (sfd >= 0) break;
        usleep(100000);
    }
    if (sfd < 0) die("shm_open %s failed: %s", shm_name, strerror(errno));
    Tp2Shm *shm = (Tp2Shm *)mmap(NULL, sizeof(Tp2Shm), PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    if (shm == MAP_FAILED) die("mmap shm: %s", strerror(errno));
    close(sfd);
    for (int w = 0; w < 300 && !atomic_load_explicit(&shm->ready, memory_order_acquire); w++) usleep(100000);
    if (!atomic_load_explicit(&shm->ready, memory_order_acquire)) die("helper never signaled ready");

    size_t msgBytes = (size_t)HID * (size_t)T * 2;
    uint64_t seq = 0;
    // Zero-copy Metal shared buffer directly backed by shm->send_buf!
    id<MTLBuffer> mix_shm = [dev newBufferWithBytesNoCopy:shm->send_buf length:SHM_SLOT_BYTES
                                                  options:MTLResourceStorageModeShared deallocator:nil];
    if (!mix_shm) die("newBufferWithBytesNoCopy on shm->send_buf failed");
    id<MTLBuffer> xbuf = allocBuf(dev, msgBytes);
    printf("SHM zero-copy Metal buffer attached OK (msg=%zu B, ZERO sockets in compute proc)\n", msgBytes);

    NSString *refDir = [dataDir stringByAppendingPathComponent:@"ref_real"];
    const int tree_parent8[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
    const int tree_depth8[8] = {0, 1, 2, 3, 1, 2, 2, 3};
    const int commit_path[4] = {0, 1, 6, 7};
    TreeGDNPrm tp; AttnPrm ap;
    if (T == 8) buildTreePrm(&tp, &ap, tree_parent8, commit_path, 4, 8);
    else buildChainPrm(&tp, &ap, T);

    // 1. Live two-Mac parity verification through separate RDMA helper (T=8)
    if (T == 8) {
        NSData *x0d = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"x0_tree.f16"]];
        memcpy(xbuf.contents, x0d.bytes, msgBytes);
        for (int i = 0; i < 3; i++) {
            NSData *csd = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_CS_L%d_tp%d.f32", i, rank]];
            NSData *sd  = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_S_L%d_tp%d.f32", i, rank]];
            memcpy(L[i].CS.contents, csd.bytes, csd.length); memcpy(L[i].S.contents, sd.bytes, sd.length);
        }
        {
            NSData *k8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_K8_L3_tp%d.i8", rank]];
            NSData *ks = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_KS_L3_tp%d.f16", rank]];
            NSData *v8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_V8_L3_tp%d.i8", rank]];
            NSData *vs = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_VS_L3_tp%d.f16", rank]];
            const int8_t *sk = k8.bytes, *sv = v8.bytes; const uint16_t *sks = ks.bytes, *svs = vs.bytes;
            int8_t *dk = L[3].K8.contents, *dv = L[3].V8.contents; uint16_t *dks = L[3].KS.contents, *dvs = L[3].VS.contents;
            for (int kh = 0; kh < 2; kh++) {
                for (int d = 0; d < 256; d++) memcpy(dk + ((size_t)kh * 256 + d) * LMAX, sk + ((size_t)kh * 256 + d) * 256, 256);
                memcpy(dks + (size_t)kh * LMAX, sks + (size_t)kh * 256, 256 * 2);
                memcpy(dv + (size_t)kh * LMAX * 256, sv + (size_t)kh * 256 * 256, (size_t)256 * 256);
                memcpy(dvs + (size_t)kh * LMAX, svs + (size_t)kh * 256, 256 * 2);
            }
        }
        fillRoPEForDepths((float *)P.cs.contents, 256, tree_depth8, 8);
        shm_barrier(shm, &seq);
        for (int i = 0; i < 4; i++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encodeHalfMixer(e, &P, &L[i], xbuf, P.dummy, P.dummy, 0, mix_shm, 256, &tp, &ap);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            uint32_t sl1 = shm_exchange(shm, &seq, (uint32_t)msgBytes);
            add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                           (const _Float16 *)shm->recv_buf[sl1],
                           (_Float16 *)CAI.buf_addr(A.x[i]), A.xst[i][1], 8);
            shm_release(shm, seq);

            id<MTLCommandBuffer> cbf = [q commandBuffer];
            id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encodeGpuFFNSlice(ef, &P, &L[i], xbuf, P.ffn_y16);
            [ef endEncoding]; [cbf commit];
            CAI.run(1, &A.bind[i], NULL, err, sizeof err);
            [cbf waitUntilCompleted];
            sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(A.y[i]), A.yst[i][1], (const _Float16 *)P.ffn_y16.contents,
                            (_Float16 *)shm->send_buf, 8);
            uint32_t sl2 = shm_exchange(shm, &seq, (uint32_t)msgBytes);
            _Float16 *xp = (_Float16 *)xbuf.contents, *f0 = (_Float16 *)shm->send_buf, *f1 = (_Float16 *)shm->recv_buf[sl2];
            for (int k = 0; k < HID * 8; k++) xp[k] = (_Float16)((float)xp[k] + (float)f0[k] + (float)f1[k]);
            shm_release(shm, seq);
        }
        float *got = calloc(HID * 8, 4);
        const _Float16 *xp = (const _Float16 *)xbuf.contents;
        for (int k = 0; k < HID * 8; k++) got[k] = (float)xp[k];
        int ok = checkF32("LIVE_2MAC_SHM L3 after_layer", got, [refDir stringByAppendingPathComponent:@"after_layer_L3.f32"], HID * 8, 0.015);
        free(got);
        if (!ok) { shm_quit(shm, &seq); return 1; }
    }

    // 2. Timed lockstep two-Mac benchmark (finite x reset every iteration + full per-stage timers!)
    _Float16 *x0_finite = calloc(HID * T, 2);
    {
        NSData *x0d = [NSData dataWithContentsOfFile:[refDir stringByAppendingPathComponent:@"x0_tree.f16"]];
        const _Float16 *s8 = (const _Float16 *)x0d.bytes;
        for (int c = 0; c < HID; c++) for (int t = 0; t < T; t++) x0_finite[c * T + t] = s8[c * 8 + (t & 7)];
        _Float16 *ks = (_Float16 *)L[3].KS.contents, *vs = (_Float16 *)L[3].VS.contents;
        for (size_t k = 0; k < (size_t)2 * LMAX; k++) {
            if ((float)ks[k] == 0.0f) ks[k] = (_Float16)0.02f;
            if ((float)vs[k] == 0.0f) vs[k] = (_Float16)0.02f;
        }
    }
    int d16[16]; for (int i = 0; i < 16; i++) d16[i] = i;
    fillRoPEForDepths((float *)P.cs.contents, 8192, T == 8 ? tree_depth8 : d16, T);

    id<MTLCommandQueue> kaQ = [dev newCommandQueue];
    KAArgs kaA = {kaQ, P.ka_spin, P.ka_buf};
    atomic_store(&g_ka_stop, 0);
    pthread_t kaTid;
    pthread_create(&kaTid, NULL, kaThread, &kaA);
    usleep(20000);

    double *ts = calloc(iters, sizeof(double)), *tmix = calloc(iters, sizeof(double)), *tex1 = calloc(iters, sizeof(double));
    double *tpk = calloc(iters, sizeof(double)), *tffn = calloc(iters, sizeof(double)), *tane = calloc(iters, sizeof(double));
    double *tghw = calloc(iters, sizeof(double)), *tsm = calloc(iters, sizeof(double)), *tex2 = calloc(iters, sizeof(double));
    double *trs = calloc(iters, sizeof(double));
    uint32_t ctxs[4] = {8192, 32768, 65536, 98304};
    for (int ci = 0; ci < 4; ci++) {
        uint32_t ctx = ctxs[ci], p0 = ctx - (uint32_t)T;
        shm_barrier(shm, &seq);
        for (int it = -10; it < iters; it++) {
            memcpy(xbuf.contents, x0_finite, msgBytes);
            double t0 = now_us(), m_t = 0, e1_t = 0, pk_t = 0, f_t = 0, a_t = 0, g_t = 0, sm_t = 0, e2_t = 0, rs_t = 0;
            for (int i = 0; i < 4; i++) {
                double tm0 = now_us();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixer(e, &P, &L[i], xbuf, P.dummy, P.dummy, 0, mix_shm, p0, &tp, &ap);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                m_t += now_us() - tm0;

                double te1 = now_us();
                uint32_t sl1 = shm_exchange(shm, &seq, (uint32_t)msgBytes);
                e1_t += now_us() - te1;

                double tpk0 = now_us();
                add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                               (const _Float16 *)shm->recv_buf[sl1],
                               (_Float16 *)CAI.buf_addr(A.x[i]), A.xst[i][1], T);
                shm_release(shm, seq);
                pk_t += now_us() - tpk0;

                double tf0 = now_us();
                id<MTLCommandBuffer> cbf = [q commandBuffer];
                id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(ef, &P, &L[i], xbuf, P.ffn_y16);
                [ef endEncoding]; [cbf commit];
                double ta0 = now_us();
                CAI.run(1, &A.bind[i], NULL, err, sizeof err);
                a_t += now_us() - ta0;
                [cbf waitUntilCompleted];
                g_t += (cbf.GPUEndTime - cbf.GPUStartTime) * 1e6;
                f_t += now_us() - tf0;

                double tsm0 = now_us();
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(A.y[i]), A.yst[i][1], (const _Float16 *)P.ffn_y16.contents,
                                (_Float16 *)shm->send_buf, T);
                sm_t += now_us() - tsm0;

                double te2 = now_us();
                uint32_t sl2 = shm_exchange(shm, &seq, (uint32_t)msgBytes);
                e2_t += now_us() - te2;

                double trs0 = now_us();
                _Float16 *xp = (_Float16 *)xbuf.contents, *f0 = (_Float16 *)shm->send_buf, *f1 = (_Float16 *)shm->recv_buf[sl2];
                for (int k = 0; k < HID * T; k += 8) {
                    float16x8_t s = vaddq_f16(vld1q_f16((const float16_t *)(xp + k)),
                                              vaddq_f16(vld1q_f16((const float16_t *)(f0 + k)), vld1q_f16((const float16_t *)(f1 + k))));
                    vst1q_f16((float16_t *)(xp + k), s);
                }
                shm_release(shm, seq);
                rs_t += now_us() - trs0;
            }
            if (it >= 0) {
                ts[it] = now_us() - t0; tmix[it] = m_t / 4.0; tex1[it] = e1_t / 4.0; tpk[it] = pk_t / 4.0;
                tffn[it] = f_t / 4.0; tane[it] = a_t / 4.0; tghw[it] = g_t / 4.0;
                tsm[it] = sm_t / 4.0; tex2[it] = e2_t / 4.0; trs[it] = rs_t / 4.0;
            }
        }
        int nans = 0;
        const _Float16 *xp = (const _Float16 *)xbuf.contents;
        for (int k = 0; k < HID * T; k++) if (!isfinite((float)xp[k])) nans++;
        qsort(ts, iters, sizeof(double), cmpd); qsort(tmix, iters, sizeof(double), cmpd); qsort(tex1, iters, sizeof(double), cmpd);
        qsort(tpk, iters, sizeof(double), cmpd); qsort(tffn, iters, sizeof(double), cmpd); qsort(tane, iters, sizeof(double), cmpd);
        qsort(tghw, iters, sizeof(double), cmpd); qsort(tsm, iters, sizeof(double), cmpd); qsort(tex2, iters, sizeof(double), cmpd);
        qsort(trs, iters, sizeof(double), cmpd);
        printf("LIVE_2MAC_SHM [%s] rank=%d T=%2d ctx=%5u: 4L=%6.1fus (p10 %6.1f p90 %6.1f) | nan=%d | 64L=%5.2f ms\n",
               tag.UTF8String, rank, T, ctx, ts[iters/2], ts[iters/10], ts[iters*9/10], nans, ts[iters/2]*16.0/1e3);
        printf("  STAGES rank=%d T=%2d ctx=%5u (us/L): mix=%5.1f ex1=%5.1f pk=%4.1f | ffn=%5.1f(ane=%5.1f g=%5.1f) sm=%4.1f ex2=%5.1f rs=%4.1f\n",
               rank, T, ctx, tmix[iters/2], tex1[iters/2], tpk[iters/2], tffn[iters/2], tane[iters/2], tghw[iters/2], tsm[iters/2], tex2[iters/2], trs[iters/2]);
    }

    atomic_store(&g_ka_stop, 1);
    pthread_join(kaTid, NULL);
    shm_quit(shm, &seq);
    munmap(shm, sizeof(Tp2Shm));
    free(x0_finite); free(ts); free(tmix); free(tex1); free(tpk); free(tffn); free(tane); free(tghw); free(tsm); free(tex2); free(trs);
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        mach_timebase_info(&g_tb);
        if (argc < 2) die("usage: --verify-real | --bench-single | --rdma-tp2 | --delete-cache");
        if (!strcmp(argv[1], "--delete-cache")) {
            void *dh = dlopen(argv[2], RTLD_NOW | RTLD_GLOBAL);
            if (!dh) die("dlopen %s: %s", argv[2], dlerror());
            fn_cache_del del = dlsym(dh, "coreai_delete_entries");
            if (!del) die("missing coreai_delete_entries in %s", argv[2]);
            char err[1024] = {0};
            int rc = del(argv[3], err, sizeof err);
            printf("DELETE_CACHE %s -> rc=%d %s\n", argv[3], rc, rc == 0 ? "ok" : err);
            return rc == 0 ? 0 : 1;
        }

        const char *caiDylib = getenv("CAI_DYLIB");
        if (!caiDylib) caiDylib = "/Users/anemll/SourceRelease/GITHUB/ML_playground/ane-vector-lut/coreai/libcoreai_bridge.dylib";
        loadCAI(caiDylib);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *e = nil;

        if (!strcmp(argv[1], "--verify-real")) {
            NSString *metalSrc = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&e];
            return runVerifyReal(dev, q, metalSrc, @(argv[3]), @(argv[4]));
        } else if (!strcmp(argv[1], "--bench-single")) {
            NSString *metalSrc = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&e];
            int iters = argc > 5 ? atoi(argv[5]) : 60;
            runBenchSingle(dev, q, metalSrc, @(argv[3]), @(argv[4]), iters);
            return 0;
        } else if (!strcmp(argv[1], "--diag-nan")) {
            NSString *metalSrc = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&e];
            int rank = atoi(argv[5]);
            int iters = argc > 6 ? atoi(argv[6]) : 60;
            runDiagNaN(dev, q, metalSrc, @(argv[3]), @(argv[4]), rank, iters);
            return 0;
        } else if (!strcmp(argv[1], "--rdma-shm")) {
            NSString *metalSrc = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&e];
            NSString *dataDir = @(argv[3]);
            NSString *tag = @(argv[4]);
            int rank = atoi(argv[5]);
            const char *shm_name = argv[6];
            int T = atoi(argv[7]);
            int iters = argc > 8 ? atoi(argv[8]) : 80;
            return runRdmaShm(dev, q, metalSrc, dataDir, tag, rank, shm_name, T, iters);
        } else if (!strcmp(argv[1], "--rdma-tp2")) {
            NSString *metalSrc = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&e];
            NSString *dataDir = @(argv[3]);
            NSString *tag = @(argv[4]);
            int rank = atoi(argv[5]);
            const char *devname = argv[6];
            const char *peer = strcmp(argv[7], "listen") ? argv[7] : NULL;
            int port = atoi(argv[8]);
            int T = atoi(argv[9]);
            int iters = argc > 10 ? atoi(argv[10]) : 80;
            return runRdmaTP2(dev, q, metalSrc, dataDir, tag, rank, devname, peer, port, T, iters);
        }
        die("unknown mode %s", argv[1]);
    }
    return 0;
}
