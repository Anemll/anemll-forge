// Full 64-Layer Arch 3A TP2 Engine (sa_4k: R0 = 4K ANE + 4K GPU, R1 = 5K ANE + 4K GPU + Half-Vocab ANE Head).
// Reuses verified tp2_mix_v2.metal kernels (Metal 4.1) + Core AI mode 2 bonded (8 FFN chunks x 8L + 1 half-head).
//
// Modes:
//   --delete-cache <del_dylib> <pkg1> [pkg2 ...]
//   --bench-rank64 <metal> <rank_dir> <rank> <T> <iters> <Lmax>
//   --parity-2rank64 <metal> <model64_dir> <embed_npy> <case_dir> <max_gen>
//   --rdma-shm-64l <metal> <rank_dir> <rank> <shm_name> <T> <iters> <Lmax>
//
// Build:
//   xcrun clang -O3 -Wall -Wno-deprecated-declarations -fobjc-arc -framework Foundation -framework Metal \
//     -o tp2_engine_64l tp2_engine_64l.m
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <arm_neon.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define NLAYERS 64
#define NCHUNKS 8
#define HID 5120
#define VOCAB 248320
#define V_HALF 124160
#define RDMA_RING 4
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
    fprintf(stderr, "tp2_engine_64l: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap); exit(1);
}

static void printMem(const char *tag) {
    task_vm_info_data_t vmi; mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    double phys_gb = 0, rss_gb = 0;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vmi, &cnt) == KERN_SUCCESS) {
        phys_gb = (double)vmi.phys_footprint / (1024.0 * 1024.0 * 1024.0);
        rss_gb = (double)vmi.resident_size / (1024.0 * 1024.0 * 1024.0);
    }
    vm_statistics64_data_t vm; mach_msg_type_number_t hcnt = HOST_VM_INFO64_COUNT;
    double wired_gb = 0, free_gb = 0;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &hcnt) == KERN_SUCCESS) {
        vm_size_t ps = 0; host_page_size(mach_host_self(), &ps);
        wired_gb = (double)vm.wire_count * ps / (1024.0 * 1024.0 * 1024.0);
        free_gb  = (double)(vm.free_count + vm.speculative_count) * ps / (1024.0 * 1024.0 * 1024.0);
    }
    printf("MEM [%-24s]: phys_footprint=%.2f GiB  rss=%.2f GiB | host wired=%.2f GiB  free=%.2f GiB\n",
           tag, phys_gb, rss_gb, wired_gb, free_gb);
    fflush(stdout);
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

static void loadCAI(void) {
    if (CAI.h) return;
    const char *p = getenv("CAI_DYLIB");
    if (!p) p = "/Users/anemll/tp2_mlp/src/build/libcoreai_bridge.dylib";
    CAI.h = dlopen(p, RTLD_NOW | RTLD_GLOBAL);
    if (!CAI.h) die("dlopen %s: %s", p, dlerror());
    CAI.model_load  = dlsym(CAI.h, "cai_model_load");
    CAI.func_load   = dlsym(CAI.h, "cai_function_load");
    CAI.func_desc   = dlsym(CAI.h, "cai_function_describe");
    CAI.buf_create  = dlsym(CAI.h, "cai_buffer_create");
    CAI.buf_addr    = dlsym(CAI.h, "cai_buffer_address");
    CAI.bind_create = dlsym(CAI.h, "cai_binding_create");
    CAI.run         = dlsym(CAI.h, "cai_run");
}

static void describeIOJson(void *fn, int64_t xsh[4], int64_t xst[4], int *xrk,
                           int64_t ysh[4], int64_t yst[4], int *yrk,
                           char in_nm[64], char out_nm[64]) {
    int n = CAI.func_desc(fn, NULL, 0);
    char *b = calloc(n + 32, 1);
    CAI.func_desc(fn, b, n + 32);
    NSError *e = nil;
    NSDictionary *d = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:b length:strlen(b)] options:0 error:&e];
    free(b);
    if (!d) die("cai_function_describe json: %s", e.localizedDescription.UTF8String);
    NSDictionary *i0 = ((NSArray *)d[@"inputs"])[0];
    NSDictionary *o0 = ((NSArray *)d[@"outputs"])[0];
    strlcpy(in_nm, ((NSString *)i0[@"name"]).UTF8String, 64);
    strlcpy(out_nm, ((NSString *)o0[@"name"]).UTF8String, 64);
    NSArray *xs = i0[@"shape"], *xt = i0[@"strides"], *ys = o0[@"shape"], *yt = o0[@"strides"];
    *xrk = (int)xs.count; *yrk = (int)ys.count;
    for (int k = 0; k < *xrk; k++) { xsh[k] = [xs[k] longLongValue]; xst[k] = [xt[k] longLongValue]; }
    for (int k = 0; k < *yrk; k++) { ysh[k] = [ys[k] longLongValue]; yst[k] = [yt[k] longLongValue]; }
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

static inline void add3AndPackANE(_Float16 *x, const _Float16 *r0, const _Float16 *r1,
                                  _Float16 *dst_ane, int64_t sc, int T) {
    if (T == 8) {
        for (int c = 0; c < HID; c++) {
            int o = c * 8;
            float16x8_t v = vaddq_f16(vld1q_f16((const float16_t *)(x + o)),
                                      vaddq_f16(vld1q_f16((const float16_t *)(r0 + o)),
                                                vld1q_f16((const float16_t *)(r1 + o))));
            vst1q_f16((float16_t *)(x + o), v);
            vst1q_f16((float16_t *)(dst_ane + c * sc), v);
        }
    } else {
        for (int c = 0; c < HID; c++) {
            int o = c * 16;
            float16x8_t v0 = vaddq_f16(vld1q_f16((const float16_t *)(x + o)),
                                       vaddq_f16(vld1q_f16((const float16_t *)(r0 + o)),
                                                 vld1q_f16((const float16_t *)(r1 + o))));
            float16x8_t v1 = vaddq_f16(vld1q_f16((const float16_t *)(x + o + 8)),
                                       vaddq_f16(vld1q_f16((const float16_t *)(r0 + o + 8)),
                                                 vld1q_f16((const float16_t *)(r1 + o + 8))));
            vst1q_f16((float16_t *)(x + o), v0);
            vst1q_f16((float16_t *)(x + o + 8), v1);
            vst1q_f16((float16_t *)(dst_ane + c * sc), v0);
            vst1q_f16((float16_t *)(dst_ane + c * sc + 8), v1);
        }
    }
}

static inline void add3InPlace(_Float16 *x, const _Float16 *r0, const _Float16 *r1, int T) {
    size_t n = (size_t)HID * T;
    for (size_t i = 0; i < n; i += 8) {
        float16x8_t v = vaddq_f16(vld1q_f16((const float16_t *)(x + i)),
                                  vaddq_f16(vld1q_f16((const float16_t *)(r0 + i)),
                                            vld1q_f16((const float16_t *)(r1 + i))));
        vst1q_f16((float16_t *)(x + i), v);
    }
}

static inline void sumAneAndGpuFFN(const _Float16 *y_ane, int64_t sc, const _Float16 *y_gpu, _Float16 *dst, int T) {
    if (T == 8) {
        for (int c = 0; c < HID; c++) {
            float16x8_t s = vaddq_f16(vld1q_f16((const float16_t *)(y_ane + c * sc)),
                                      vld1q_f16((const float16_t *)(y_gpu + c * 8)));
            vst1q_f16((float16_t *)(dst + c * 8), s);
        }
    } else {
        for (int c = 0; c < HID; c++) {
            float16x8_t s0 = vaddq_f16(vld1q_f16((const float16_t *)(y_ane + c * sc)),
                                       vld1q_f16((const float16_t *)(y_gpu + c * 16)));
            float16x8_t s1 = vaddq_f16(vld1q_f16((const float16_t *)(y_ane + c * sc + 8)),
                                       vld1q_f16((const float16_t *)(y_gpu + c * 16 + 8)));
            vst1q_f16((float16_t *)(dst + c * 16), s0);
            vst1q_f16((float16_t *)(dst + c * 16 + 8), s1);
        }
    }
}

// ---- Metal Buffers & Layer Structures ------------------------------------------------------------------------------
static id<MTLBuffer> loadBuf(id<MTLDevice> dev, NSString *path, size_t *outBytes) {
    @autoreleasepool {
        NSData *d = [NSData dataWithContentsOfFile:path];
        if (!d) die("missing %s", path.UTF8String);
        if (outBytes) *outBytes = d.length;
        id<MTLBuffer> b = [dev newBufferWithBytes:d.bytes length:d.length options:MTLResourceStorageModeShared];
        if (!b) die("alloc buf %s failed", path.UTF8String);
        return b;
    }
}
static id<MTLBuffer> allocBuf(id<MTLDevice> dev, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n > 0 ? n : 64 options:MTLResourceStorageModeShared];
    if (!b) die("allocBuf %zu failed", n);
    memset(b.contents, 0, b.length);
    return b;
}

typedef struct { id<MTLBuffer> idx, lut, sc, lra, lrb; uint32_t O, K, R_LR, is_scalar; } VQProj;
typedef struct { id<MTLBuffer> w8, sc, lra, lrb; uint32_t O, K, R_LR; } I8Proj;

typedef struct {
    int is_attn;
    uint32_t F_gpu;
    id<MTLBuffer> ln1, ln2, rot_in, rot_out, rot_mlp_in, rot_mlp_mid_gpu;
    // GDN weights & persistent + deferred-commit pending states
    VQProj qkv, z, out;
    id<MTLBuffer> ab, cw, dt, nega, nw, CS, S;
    id<MTLBuffer> pend_qkv, pend_kh, pend_dec, pend_U;
    // Attn weights & persistent KV
    VQProj q, o;
    I8Proj k, v;
    id<MTLBuffer> qn, kn, K8, KS, V8, VS;
    // GPU FFN slice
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
    for (int t = 0; t < T; t++) {
        tp->parent[t] = parent[t];
        int path[16], plen = 0, cur = t;
        uint32_t mask = 0;
        while (cur >= 0) { mask |= (1u << cur); path[plen++] = cur; cur = parent[cur]; }
        ap->anc[t] = mask;
        int seq[20], slen = 0;
        seq[slen++] = 0; seq[slen++] = 1; seq[slen++] = 2;
        for (int k = plen - 1; k >= 0; k--) seq[slen++] = 3 + path[k];
        for (int j = 0; j < 4; j++) tp->tap[t * 4 + j] = (uint32_t)seq[slen - 4 + j];
    }
    tp->commit_len = (uint32_t)commit_len;
    for (int m = 0; m < commit_len; m++) tp->commit_path[m] = (uint32_t)commit_path[m];
}

static void buildChainPrm(TreeGDNPrm *tp, AttnPrm *ap, int T, int commit_len) {
    int parent[16], cpath[16];
    for (int t = 0; t < T; t++) { parent[t] = t - 1; cpath[t] = t; }
    buildTreePrm(tp, ap, parent, cpath, commit_len, T);
}

static void fillRoPEForDepths(float *cs, uint32_t p0, const int *depths, int T) {
    for (int t = 0; t < T; t++) {
        double pos = (double)(p0 + (uint32_t)depths[t]);
        for (int j = 0; j < 32; j++) {
            double ang = pos / pow(10000000.0, (double)(2 * j) / 64.0);
            float c = (float)cos(ang), s = (float)sin(ang);
            cs[(t * 64 + j) * 2] = c; cs[(t * 64 + j) * 2 + 1] = s;
            cs[(t * 64 + 32 + j) * 2] = c; cs[(t * 64 + 32 + j) * 2 + 1] = s;
        }
    }
}

static void loadVQ2x16PreTiled(id<MTLDevice> dev, NSString *d, NSString *pfx, uint32_t O, uint32_t K, VQProj *p) {
    p->O = O; p->K = K;
    NSString *lut4P = [d stringByAppendingFormat:@"/%@.lut4t", pfx];
    if ([[NSFileManager defaultManager] fileExistsAtPath:lut4P]) {
        p->is_scalar = 1;
        p->idx = loadBuf(dev, lut4P, NULL);
    } else {
        p->is_scalar = 0;
        p->idx = loadBuf(dev, [d stringByAppendingFormat:@"/%@.idx4t", pfx], NULL);
    }
    p->lut = loadBuf(dev, [d stringByAppendingFormat:@"/%@.lut", pfx], NULL);
    p->sc  = loadBuf(dev, [d stringByAppendingFormat:@"/%@.scale", pfx], NULL);
    size_t lraB = 0;
    p->lra = loadBuf(dev, [d stringByAppendingFormat:@"/%@.lra", pfx], &lraB);
    p->lrb = loadBuf(dev, [d stringByAppendingFormat:@"/%@.lrb", pfx], NULL);
    p->R_LR = (uint32_t)(lraB / ((size_t)O * 2));
}
static void loadVQ2x64PreTiled(id<MTLDevice> dev, NSString *d, NSString *pfx, uint32_t O, uint32_t K, id<MTLBuffer> dummy, VQProj *p) {
    p->O = O; p->K = K;
    p->idx = loadBuf(dev, [d stringByAppendingFormat:@"/%@.idx6t", pfx], NULL);
    p->lut = loadBuf(dev, [d stringByAppendingFormat:@"/%@.lut", pfx], NULL);
    p->sc  = loadBuf(dev, [d stringByAppendingFormat:@"/%@.scale", pfx], NULL);
    NSString *lraP = [d stringByAppendingFormat:@"/%@.lra", pfx];
    if ([[NSFileManager defaultManager] fileExistsAtPath:lraP]) {
        size_t lraB = 0;
        p->lra = loadBuf(dev, lraP, &lraB);
        p->lrb = loadBuf(dev, [d stringByAppendingFormat:@"/%@.lrb", pfx], NULL);
        p->R_LR = (uint32_t)(lraB / ((size_t)O * 2));
    } else {
        p->lra = dummy; p->lrb = dummy; p->R_LR = 0;
    }
}
static void loadI8Proj(id<MTLDevice> dev, NSString *d, NSString *pfx, uint32_t O, uint32_t K, I8Proj *p) {
    p->O = O; p->K = K;
    p->w8 = loadBuf(dev, [d stringByAppendingFormat:@"/%@.i8", pfx], NULL);
    p->sc = loadBuf(dev, [d stringByAppendingFormat:@"/%@.scale", pfx], NULL);
    size_t lraB = 0;
    p->lra = loadBuf(dev, [d stringByAppendingFormat:@"/%@.lra", pfx], &lraB);
    p->lrb = loadBuf(dev, [d stringByAppendingFormat:@"/%@.lrb", pfx], NULL);
    p->R_LR = (uint32_t)(lraB / ((size_t)O * 2));
}

// ---- Rank 64-Layer State (GPU + Core AI ANE + Head) ----------------------------------------------------------------
typedef struct {
    int rank;
    int T;
    uint32_t Lmax;
    LayerGPU L[NLAYERS];
    void *ane_models[NCHUNKS];
    void *ane_fn[NLAYERS], *ane_x[NLAYERS], *ane_y[NLAYERS], *ane_bind[NLAYERS];
    int64_t ane_xst[NLAYERS], ane_yst[NLAYERS];
    void *head_model, *head_fn, *head_x, *head_y, *head_bind;
    int64_t head_xst, head_yst;
} Rank64;

static void loadRank64(id<MTLDevice> dev, NSString *rankDir, int rank, int T, uint32_t Lmax, id<MTLBuffer> dummy, Rank64 *R) {
    memset((void *)R, 0, sizeof *R);
    R->rank = rank; R->T = T; R->Lmax = Lmax;
    double t0 = now_us();

    // Load Core AI ANE models FIRST (before GPU buffers) so cold ANE compile never compresses Metal buffers!
    char err[2048] = {0};
    for (int c = 0; c < NCHUNKS; c++) {
        int l0 = c * 8, l1 = l0 + 7;
        NSString *pkg = (rank == 0)
            ? [rankDir stringByAppendingFormat:@"/ane/tp0_ffn4k_L%02d-%02d.aimodel", l0, l1]
            : [rankDir stringByAppendingFormat:@"/ane/tp1_ffn5k_L%02d-%02d.aimodel", l0, l1];
        R->ane_models[c] = CAI.model_load(pkg.UTF8String, 0, 1, err, sizeof err);
        if (!R->ane_models[c]) die("CAI load chunk %s: %s", pkg.UTF8String, err);
        for (int i = l0; i <= l1; i++) {
            char fnm[64]; snprintf(fnm, sizeof fnm, "ffn_L%d_T%d", i, T);
            R->ane_fn[i] = CAI.func_load(R->ane_models[c], fnm, err, sizeof err);
            if (!R->ane_fn[i]) die("func %s: %s", fnm, err);
            int64_t xsh[4], xst[4], ysh[4], yst[4]; int xrk = 0, yrk = 0;
            char in_nm[64], out_nm[64];
            describeIOJson(R->ane_fn[i], xsh, xst, &xrk, ysh, yst, &yrk, in_nm, out_nm);
            R->ane_xst[i] = xst[1]; R->ane_yst[i] = yst[1];
            R->ane_x[i] = CAI.buf_create(0, xrk, xsh, xst, err, sizeof err);
            R->ane_y[i] = CAI.buf_create(0, yrk, ysh, yst, err, sizeof err);
            const char *xn[] = {in_nm}, *yn[] = {out_nm};
            void *xb[] = {R->ane_x[i]}, *yb[] = {R->ane_y[i]};
            R->ane_bind[i] = CAI.bind_create(R->ane_fn[i], 1, xn, xb, 1, yn, yb, 0, NULL, NULL, err, sizeof err);
        }
    }
    NSString *hpkg = [rankDir stringByAppendingFormat:@"/ane/head_tp%d_half.aimodel", rank];
    R->head_model = CAI.model_load(hpkg.UTF8String, 0, 1, err, sizeof err);
    if (!R->head_model) die("CAI load head %s: %s", hpkg.UTF8String, err);
    char hfn[32]; snprintf(hfn, sizeof hfn, "head_T%d", T);
    R->head_fn = CAI.func_load(R->head_model, hfn, err, sizeof err);
    if (!R->head_fn) die("head func %s: %s", hfn, err);
    int64_t hxsh[4], hxst[4], hysh[4], hyst[4]; int hxrk = 0, hyrk = 0;
    char hin[64], hout[64];
    describeIOJson(R->head_fn, hxsh, hxst, &hxrk, hysh, hyst, &hyrk, hin, hout);
    R->head_xst = hxst[1]; R->head_yst = hyst[0];
    R->head_x = CAI.buf_create(0, hxrk, hxsh, hxst, err, sizeof err);
    R->head_y = CAI.buf_create(0, hyrk, hysh, hyst, err, sizeof err);
    const char *hxn[] = {hin}, *hyn[] = {hout};
    void *hxb[] = {R->head_x}, *hyb[] = {R->head_y};
    R->head_bind = CAI.bind_create(R->head_fn, 1, hxn, hxb, 1, hyn, hyb, 0, NULL, NULL, err, sizeof err);
    double t1 = now_us();

    for (int i = 0; i < NLAYERS; i++) {
        NSString *d = [rankDir stringByAppendingFormat:@"/gpu/L%d", i];
        size_t scBytes = 0;
        (void)loadBuf(dev, [d stringByAppendingPathComponent:@"ffn_gate.scale"], &scBytes);
        uint32_t F_gpu = (uint32_t)(scBytes / 2);
        R->L[i].is_attn = (i % 4 == 3);
        R->L[i].F_gpu = F_gpu;
        R->L[i].ln1 = loadBuf(dev, [d stringByAppendingPathComponent:@"ln1.f32"], NULL);
        R->L[i].ln2 = loadBuf(dev, [d stringByAppendingPathComponent:@"ln2.f32"], NULL);
        R->L[i].rot_in = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_in.f32"], NULL);
        R->L[i].rot_out = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_out.f32"], NULL);
        R->L[i].rot_mlp_in = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mlp_in.f32"], NULL);
        R->L[i].rot_mlp_mid_gpu = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mlp_mid_gpu.f32"], NULL);
        if (!R->L[i].is_attn) {
            loadVQ2x16PreTiled(dev, d, @"qkv", 5120, HID, &R->L[i].qkv);
            loadVQ2x16PreTiled(dev, d, @"z", 3072, HID, &R->L[i].z);
            loadVQ2x16PreTiled(dev, d, @"out", HID, 3072, &R->L[i].out);
            R->L[i].ab   = loadBuf(dev, [d stringByAppendingPathComponent:@"ab.f16"], NULL);
            R->L[i].cw   = loadBuf(dev, [d stringByAppendingPathComponent:@"convw.f32"], NULL);
            R->L[i].dt   = loadBuf(dev, [d stringByAppendingPathComponent:@"dt.f32"], NULL);
            R->L[i].nega = loadBuf(dev, [d stringByAppendingPathComponent:@"nega.f32"], NULL);
            R->L[i].nw   = loadBuf(dev, [d stringByAppendingPathComponent:@"normw.f32"], NULL);
            R->L[i].CS = allocBuf(dev, 3 * 5120 * 4);
            R->L[i].S  = allocBuf(dev, 24 * 128 * 128 * 4);
            R->L[i].pend_qkv = allocBuf(dev, 5120 * T * 4);
            R->L[i].pend_kh  = allocBuf(dev, 8 * T * 128 * 4);
            R->L[i].pend_dec = allocBuf(dev, 24 * T * 4);
            R->L[i].pend_U   = allocBuf(dev, 24 * T * 128 * 4);
        } else {
            loadVQ2x16PreTiled(dev, d, @"q", 6144, HID, &R->L[i].q);
            loadI8Proj(dev, d, @"k", 512, HID, &R->L[i].k);
            loadI8Proj(dev, d, @"v", 512, HID, &R->L[i].v);
            loadVQ2x16PreTiled(dev, d, @"o", HID, 3072, &R->L[i].o);
            R->L[i].qn = loadBuf(dev, [d stringByAppendingPathComponent:@"qn.f32"], NULL);
            R->L[i].kn = loadBuf(dev, [d stringByAppendingPathComponent:@"kn.f32"], NULL);
            R->L[i].K8 = allocBuf(dev, (size_t)2 * 256 * Lmax);
            R->L[i].KS = allocBuf(dev, (size_t)2 * Lmax * 2);
            R->L[i].V8 = allocBuf(dev, (size_t)2 * Lmax * 256);
            R->L[i].VS = allocBuf(dev, (size_t)2 * Lmax * 2);
        }
        loadVQ2x64PreTiled(dev, d, @"ffn_gate", F_gpu, HID, dummy, &R->L[i].ffn_g);
        loadVQ2x64PreTiled(dev, d, @"ffn_up",   F_gpu, HID, dummy, &R->L[i].ffn_u);
        loadVQ2x64PreTiled(dev, d, @"ffn_down", HID, F_gpu, dummy, &R->L[i].ffn_d);
    }
    double t2 = now_us();
    printf("LOAD Rank %d (64L, T=%d, Lmax=%u): ANE(8 chunks+head)=%.2fs  GPU=%.2fs\n",
           rank, T, Lmax, (t1 - t0) / 1e6, (t2 - t1) / 1e6);
    fflush(stdout);
}

static void resetState64(Rank64 *R) {
    for (int i = 0; i < NLAYERS; i++) {
        if (!R->L[i].is_attn) {
            memset(R->L[i].CS.contents, 0, R->L[i].CS.length);
            memset(R->L[i].S.contents, 0, R->L[i].S.length);
        }
    }
}

// ---- Metal 4.1 Pipelines + Scratch ---------------------------------------------------------------------------------
typedef struct {
    int T;
    id<MTLComputePipelineState> rmsnorm, fwht, vq2x16, lut4, vq2x64, ffn_sm, i8, dsk, skr;
    id<MTLComputePipelineState> g_conv, g_conv_c, g_qkv, g_gates, g_rec, g_rec_c, g_norm;
    id<MTLComputePipelineState> a_prep, a_attn, a_comb, a_comp, ka_spin;
    id<MTLBuffer> h32, h16, hrot, qkv_or_qg, z_or_kp, vp, ab_out, conv, qh, vh, beta, o_raw;
    id<MTLBuffer> on, orot, part[3], tr32[3], tr16[3], Q8, QS, OP, MP, LP, cs, dummy;
    id<MTLBuffer> ffn_g32, ffn_u32, ffn_a32, ffn_arot, ffn_y16, ka_buf;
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
    P->lut4     = mkP(dev, lib, @"lut4_mmT_lr");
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
    P->vh = allocBuf(dev, 24 * T * 128 * 4);
    P->beta = allocBuf(dev, 24 * T * 4);
    P->o_raw = allocBuf(dev, 24 * T * 128 * 4);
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
    P->ka_buf = allocBuf(dev, 4096);
}

static void encDense1(id<MTLComputeCommandEncoder> e, PipeT *P, int s, id<MTLBuffer> W, id<MTLBuffer> x, uint32_t O, uint32_t K, uint32_t splits) {
    uint32_t chunk = K / splits;
    [e setComputePipelineState:P->dsk];
    [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:P->part[s] offset:0 atIndex:2];
    [e setBytes:&O length:4 atIndex:3]; [e setBytes:&K length:4 atIndex:4]; [e setBytes:&chunk length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(O / 32, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static void encDense2(id<MTLComputeCommandEncoder> e, PipeT *P, int s, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t O, uint32_t splits, uint32_t wf16) {
    uint32_t n = O * (uint32_t)P->T;
    [e setComputePipelineState:P->skr];
    [e setBuffer:P->part[s] offset:0 atIndex:0]; [e setBuffer:y32 offset:0 atIndex:1]; [e setBuffer:y16 offset:0 atIndex:2];
    [e setBytes:&n length:4 atIndex:3]; [e setBytes:&splits length:4 atIndex:4]; [e setBytes:&wf16 length:4 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
static void encVQ2x16Body(id<MTLComputeCommandEncoder> e, PipeT *P, int s, VQProj *pr, id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    [e setComputePipelineState:pr->is_scalar ? P->lut4 : P->vq2x16];
    [e setBuffer:pr->idx offset:0 atIndex:0]; [e setBuffer:pr->lut offset:0 atIndex:1]; [e setBuffer:pr->sc offset:0 atIndex:2];
    [e setBuffer:x offset:0 atIndex:3]; [e setBuffer:pr->lra offset:0 atIndex:4]; [e setBuffer:P->tr16[s] offset:0 atIndex:5];
    [e setBuffer:y32 offset:0 atIndex:6]; [e setBuffer:y16 offset:0 atIndex:7];
    [e setBytes:&pr->O length:4 atIndex:8]; [e setBytes:&pr->K length:4 atIndex:9]; [e setBytes:&pr->R_LR length:4 atIndex:10];
    [e setBytes:&wf16 length:4 atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(pr->O / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static void encVQ2x64Body(id<MTLComputeCommandEncoder> e, PipeT *P, int s, VQProj *pr, id<MTLBuffer> x, id<MTLBuffer> y32, id<MTLBuffer> y16, uint32_t wf16) {
    [e setComputePipelineState:P->vq2x64];
    [e setBuffer:pr->idx offset:0 atIndex:0]; [e setBuffer:pr->lut offset:0 atIndex:1]; [e setBuffer:pr->sc offset:0 atIndex:2];
    [e setBuffer:x offset:0 atIndex:3]; [e setBuffer:pr->lra offset:0 atIndex:4]; [e setBuffer:P->tr16[s] offset:0 atIndex:5];
    [e setBuffer:y32 offset:0 atIndex:6]; [e setBuffer:y16 offset:0 atIndex:7];
    [e setBytes:&pr->O length:4 atIndex:8]; [e setBytes:&pr->K length:4 atIndex:9]; [e setBytes:&pr->R_LR length:4 atIndex:10];
    [e setBytes:&wf16 length:4 atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(pr->O / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static void encI8Body(id<MTLComputeCommandEncoder> e, PipeT *P, int s, I8Proj *pr, id<MTLBuffer> x, id<MTLBuffer> y32) {
    [e setComputePipelineState:P->i8];
    [e setBuffer:pr->w8 offset:0 atIndex:0]; [e setBuffer:pr->sc offset:0 atIndex:1]; [e setBuffer:x offset:0 atIndex:2];
    [e setBuffer:pr->lra offset:0 atIndex:3]; [e setBuffer:P->tr16[s] offset:0 atIndex:4]; [e setBuffer:y32 offset:0 atIndex:5];
    [e setBytes:&pr->O length:4 atIndex:6]; [e setBytes:&pr->K length:4 atIndex:7]; [e setBytes:&pr->R_LR length:4 atIndex:8];
    [e dispatchThreadgroups:MTLSizeMake(pr->O / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encodeHalfMixer(id<MTLComputeCommandEncoder> e, PipeT *P, LayerGPU *L, uint32_t Lmax,
                            id<MTLBuffer> xbuf, id<MTLBuffer> out_f16,
                            uint32_t p0, const TreeGDNPrm *tp, const AttnPrm *ap_in) {
    int T = P->T;
    float eps = 1e-6f;
    uint32_t add0 = 0;
    [e setComputePipelineState:P->rmsnorm];
    [e setBuffer:xbuf offset:0 atIndex:0]; [e setBuffer:P->dummy offset:0 atIndex:1]; [e setBuffer:P->dummy offset:0 atIndex:2];
    [e setBuffer:L->ln1 offset:0 atIndex:3]; [e setBuffer:P->h32 offset:0 atIndex:4]; [e setBuffer:P->h16 offset:0 atIndex:5];
    [e setBytes:&add0 length:4 atIndex:6]; [e setBytes:&eps length:4 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:P->fwht];
    [e setBuffer:P->h32 offset:0 atIndex:0]; [e setBuffer:L->rot_in offset:0 atIndex:1]; [e setBuffer:P->hrot offset:0 atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(5, T, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

    if (!L->is_attn) {
        // ab uses h16 (ready after rmsnorm), run ab splitk concurrently with fwht!
        encDense1(e, P, 2, L->ab, P->h16, 64, HID, 8);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense1(e, P, 0, L->qkv.lrb, P->hrot, L->qkv.R_LR, HID, 8);
        encDense1(e, P, 1, L->z.lrb,   P->hrot, L->z.R_LR,   HID, 8);
        encDense2(e, P, 2, P->ab_out,  P->dummy, 64,         8, 0);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->qkv.R_LR, 8, 1);
        encDense2(e, P, 1, P->tr32[1], P->tr16[1], L->z.R_LR,   8, 1);
        [e setComputePipelineState:P->g_gates];
        [e setBuffer:P->ab_out offset:0 atIndex:0]; [e setBuffer:L->dt offset:0 atIndex:1]; [e setBuffer:L->nega offset:0 atIndex:2];
        [e setBuffer:P->beta offset:0 atIndex:3]; [e setBuffer:L->pend_dec offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(24, T, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Concurrent qkv || z! Write qkv directly into L->pend_qkv for deferred post-verify commit!
        encVQ2x16Body(e, P, 0, &L->qkv, P->hrot, L->pend_qkv, P->dummy, 0);
        encVQ2x16Body(e, P, 1, &L->z,   P->hrot, P->z_or_kp,  P->dummy, 0);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->g_conv];
        [e setBuffer:L->pend_qkv offset:0 atIndex:0]; [e setBuffer:L->CS offset:0 atIndex:1];
        [e setBuffer:L->cw offset:0 atIndex:2]; [e setBuffer:P->conv offset:0 atIndex:3];
        [e setBytes:tp length:sizeof(*tp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((5120 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->g_qkv];
        [e setBuffer:P->conv offset:0 atIndex:0]; [e setBuffer:P->qh offset:0 atIndex:1];
        [e setBuffer:L->pend_kh offset:0 atIndex:2]; [e setBuffer:P->vh offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(40, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:P->g_rec];
        [e setBuffer:P->qh offset:0 atIndex:0]; [e setBuffer:L->pend_kh offset:0 atIndex:1]; [e setBuffer:P->vh offset:0 atIndex:2];
        [e setBuffer:L->pend_dec offset:0 atIndex:3]; [e setBuffer:P->beta offset:0 atIndex:4];
        [e setBuffer:L->S offset:0 atIndex:5]; [e setBuffer:P->o_raw offset:0 atIndex:6]; [e setBuffer:L->pend_U offset:0 atIndex:7];
        [e setBytes:tp length:sizeof(*tp) atIndex:8];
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
        encVQ2x16Body(e, P, 0, &L->q, P->hrot, P->qkv_or_qg, P->dummy, 0);
        encI8Body(e, P, 1, &L->k, P->hrot, P->z_or_kp);
        encI8Body(e, P, 2, &L->v, P->hrot, P->vp);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t lm = Lmax;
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
        ap.n = n; ap.p0 = p0; ap.ck = ck; ap.nc = nc; ap.Lmax = Lmax;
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

    uint32_t d_splits = 8;
    if (L->ffn_d.R_LR > 0) {
        encDense1(e, P, 0, L->ffn_d.lrb, P->ffn_arot, L->ffn_d.R_LR, L->F_gpu, d_splits);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encDense2(e, P, 0, P->tr32[0], P->tr16[0], L->ffn_d.R_LR, d_splits, 1);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    encVQ2x64Body(e, P, 0, &L->ffn_d, P->ffn_arot, P->dummy, y_out_f16, 1);
}

static void commitRank64(id<MTLCommandQueue> q, PipeT *P, Rank64 *R, uint32_t p0, const TreeGDNPrm *tp) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    uint32_t lm = R->Lmax;
    for (int i = 0; i < NLAYERS; i++) {
        LayerGPU *L = &R->L[i];
        if (!L->is_attn) {
            [e setComputePipelineState:P->g_conv_c];
            [e setBuffer:L->pend_qkv offset:0 atIndex:0]; [e setBuffer:L->CS offset:0 atIndex:1];
            [e setBytes:tp length:sizeof(*tp) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake((5120 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [e setComputePipelineState:P->g_rec_c];
            [e setBuffer:L->pend_kh offset:0 atIndex:0]; [e setBuffer:L->pend_dec offset:0 atIndex:1];
            [e setBuffer:L->pend_U offset:0 atIndex:2]; [e setBuffer:L->S offset:0 atIndex:3];
            [e setBytes:tp length:sizeof(*tp) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [e setComputePipelineState:P->a_comp];
            [e setBuffer:L->K8 offset:0 atIndex:0]; [e setBuffer:L->KS offset:0 atIndex:1];
            [e setBuffer:L->V8 offset:0 atIndex:2]; [e setBuffer:L->VS offset:0 atIndex:3];
            [e setBytes:tp length:sizeof(*tp) atIndex:4];
            [e setBytes:&p0 length:4 atIndex:5]; [e setBytes:&lm length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

// Local half-vocab argmax per row t=0..T-1
typedef struct { float val; uint32_t tok; } BestTok;
static void localHeadArgmax(Rank64 *R, int T, BestTok out[16]) {
    const _Float16 *y = (const _Float16 *)CAI.buf_addr(R->head_y);
    uint32_t vbase = (R->rank == 0) ? 0u : (uint32_t)V_HALF;
    for (int t = 0; t < T; t++) {
        const float16_t *row = (const float16_t *)(y + (size_t)t * R->head_yst);
        float16x8_t vmax = vdupq_n_f16((float16_t)-65504.0f);
        for (uint32_t v = 0; v < V_HALF; v += 8) vmax = vmaxq_f16(vmax, vld1q_f16(row + v));
        float16_t best16 = vmaxvq_f16(vmax);
        float16x8_t vbest = vdupq_n_f16(best16);
        uint32_t bi = 0;
        for (uint32_t v = 0; v < V_HALF; v += 8) {
            if (vmaxvq_u16(vceqq_f16(vld1q_f16(row + v), vbest))) {
                for (uint32_t k = 0; k < 8; k++) {
                    if (row[v + k] == best16) { bi = vbase + v + k; goto found_tok64; }
                }
            }
        }
    found_tok64:
        out[t].val = (float)best16; out[t].tok = bi;
    }
}

// ---- GPU Clock Keep-Alive ------------------------------------------------------------------------------------------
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
            [enc endEncoding]; [cb commit];
            if (prev) [prev waitUntilCompleted];
            prev = cb;
        }
        if (prev) [prev waitUntilCompleted];
    }
    return NULL;
}

static void busyWaitUs(double us) { double t0 = now_us(); while (now_us() - t0 < us) {} }

// ---- Mode 1: Single-Rank Real 64-Layer Bench + Wired RAM Audit -----------------------------------------------------
static int runBenchRank64(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc,
                          NSString *rankDir, int rank, int T, int iters, uint32_t Lmax) {
    printMem("before_load");
    PipeT P; initPipeT(dev, metalSrc, T, &P);
    Rank64 *R = calloc(1, sizeof(Rank64));
    loadRank64(dev, rankDir, rank, T, Lmax, P.dummy, R);
    printMem("after_load_64L");

    id<MTLCommandQueue> kaQ = [dev newCommandQueue];
    KAArgs ka = {kaQ, P.ka_spin, P.ka_buf};
    atomic_store(&g_ka_stop, 0);
    pthread_t kat; pthread_create(&kat, NULL, kaThread, &ka);
    usleep(20000);

    id<MTLBuffer> xbuf = allocBuf(dev, HID * T * 2);
    id<MTLBuffer> mix_out = allocBuf(dev, HID * T * 2);
    id<MTLBuffer> peer_buf = allocBuf(dev, HID * T * 2);
    _Float16 *xinit = calloc(HID * T, 2);
    for (int i = 0; i < HID * T; i++) xinit[i] = (_Float16)(0.05f * sinf((float)i * 0.013f));
    _Float16 *send_tmp = calloc(HID * T, 2);

    const int tree_parent8[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
    const int tree_depth8[8]  = {0, 1, 2, 3, 1, 2, 2, 3};
    const int commit_path4[4] = {0, 1, 6, 7};
    TreeGDNPrm tp; AttnPrm ap;
    if (T == 8) buildTreePrm(&tp, &ap, tree_parent8, commit_path4, 4, 8);
    else buildChainPrm(&tp, &ap, 16, 4);

    char err[2048] = {0};
    double sim_ex_us = (T == 8) ? 20.5 : 38.0;
    uint32_t ctxs[4] = {8192, 32768, 65536, 98304};
    double *tot_arr = calloc(iters, sizeof(double));
    double *lay_arr = calloc(iters, sizeof(double));
    double *hd_arr  = calloc(iters, sizeof(double));
    double *cm_arr  = calloc(iters, sizeof(double));
    double *mix_arr = calloc(iters, sizeof(double));
    double *ffn_arr = calloc(iters, sizeof(double));
    double *ane_arr = calloc(iters, sizeof(double));
    double *ghw_arr = calloc(iters, sizeof(double));
    BestTok best[16];

    // Quick A/B diagnostic at ctx=8192: (a) 4L L0..L3 x16 (nan=0) vs (b) 64L reset_x each layer (nan=0) vs (c) 64L no-reset
    if (T == 8) {
        uint32_t p0 = 8192 - 8;
        int depths[8]; for (int t = 0; t < 8; t++) depths[t] = tree_depth8[t];
        fillRoPEForDepths((float *)P.cs.contents, p0, depths, 8);
        for (int diag = 0; diag < 2; diag++) {
            int nL = (diag == 0) ? 4 : 64;
            int reps = (diag == 0) ? 16 : 1;
            int dit = 20;
            double *dt = calloc(dit, 8), *dm = calloc(dit, 8), *df = calloc(dit, 8), *da = calloc(dit, 8), *dg = calloc(dit, 8);
            for (int it = -3; it < dit; it++) {
                double sm = 0, sf = 0, sa = 0, sg = 0;
                double t0 = now_us();
                for (int r = 0; r < reps; r++) {
                    for (int i = 0; i < nL; i++) {
                        memcpy(xbuf.contents, xinit, HID * 8 * 2); // keep x finite (nan=0)
                        double tm0 = now_us();
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        encodeHalfMixer(e, &P, &R->L[i], Lmax, xbuf, mix_out, p0, &tp, &ap);
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        sm += now_us() - tm0;
                        busyWaitUs(sim_ex_us);
                        add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)mix_out.contents,
                                       (const _Float16 *)peer_buf.contents,
                                       (_Float16 *)CAI.buf_addr(R->ane_x[i]), R->ane_xst[i], 8);
                        double tf0 = now_us();
                        id<MTLCommandBuffer> cbf = [q commandBuffer];
                        id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        encodeGpuFFNSlice(ef, &P, &R->L[i], xbuf, P.ffn_y16);
                        [ef endEncoding]; [cbf commit];
                        double ta0 = now_us();
                        if (CAI.run(1, &R->ane_bind[i], NULL, err, sizeof err) != 0) die("ANE L%d: %s", i, err);
                        sa += now_us() - ta0;
                        [cbf waitUntilCompleted];
                        sf += now_us() - tf0;
                        sg += (cbf.GPUEndTime - cbf.GPUStartTime) * 1e6;
                        sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R->ane_y[i]), R->ane_yst[i],
                                        (const _Float16 *)P.ffn_y16.contents, send_tmp, 8);
                        busyWaitUs(sim_ex_us);
                        add3InPlace((_Float16 *)xbuf.contents, send_tmp, (const _Float16 *)peer_buf.contents, 8);
                    }
                }
                if (it >= 0) {
                    dt[it] = (now_us() - t0) / 1e3;
                    dm[it] = sm / 64.0; df[it] = sf / 64.0; da[it] = sa / 64.0; dg[it] = sg / 64.0;
                }
            }
            qsort(dt, dit, 8, cmpd); qsort(dm, dit, 8, cmpd); qsort(df, dit, 8, cmpd); qsort(da, dit, 8, cmpd); qsort(dg, dit, 8, cmpd);
            printf("DIAG_FINITE_%s (ctx=8192, nan=0): 64L=%.2f ms | per-L us: mix=%.1f ffn=%.1f (ane=%.1f gpuhw=%.1f)\n",
                   diag == 0 ? "L0-3x16 " : "ALL_64L ", dt[dit/2], dm[dit/2], df[dit/2], da[dit/2], dg[dit/2]);
            fflush(stdout);
            free(dt); free(dm); free(df); free(da); free(dg);
        }
    }

    for (int ci = 0; ci < 4; ci++) {
        uint32_t ctx = ctxs[ci];
        if (ctx > Lmax) continue;
        uint32_t p0 = ctx - (uint32_t)T;
        int depths[16];
        for (int t = 0; t < T; t++) depths[t] = (T == 8) ? tree_depth8[t] : t;
        fillRoPEForDepths((float *)P.cs.contents, p0, depths, T);

        for (int it = -3; it < iters; it++) {
            double sm = 0, sf = 0, sa = 0, sg = 0;
            double t0 = now_us();
            for (int i = 0; i < NLAYERS; i++) {
                // Keep hidden state finite (single-rank solo bench has peer_buf=0 so un-reset x drifts to NaN!)
                memcpy(xbuf.contents, xinit, HID * T * 2);
                double tm0 = now_us();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixer(e, &P, &R->L[i], Lmax, xbuf, mix_out, p0, &tp, &ap);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                sm += now_us() - tm0;
                busyWaitUs(sim_ex_us);
                add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)mix_out.contents,
                               (const _Float16 *)peer_buf.contents,
                               (_Float16 *)CAI.buf_addr(R->ane_x[i]), R->ane_xst[i], T);
                double tf0 = now_us();
                id<MTLCommandBuffer> cbf = [q commandBuffer];
                id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(ef, &P, &R->L[i], xbuf, P.ffn_y16);
                [ef endEncoding]; [cbf commit];
                double ta0 = now_us();
                if (CAI.run(1, &R->ane_bind[i], NULL, err, sizeof err) != 0) die("ANE L%d: %s", i, err);
                sa += now_us() - ta0;
                [cbf waitUntilCompleted];
                sf += now_us() - tf0;
                sg += (cbf.GPUEndTime - cbf.GPUStartTime) * 1e6;
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R->ane_y[i]), R->ane_yst[i],
                                (const _Float16 *)P.ffn_y16.contents, send_tmp, T);
                busyWaitUs(sim_ex_us);
                add3InPlace((_Float16 *)xbuf.contents, send_tmp, (const _Float16 *)peer_buf.contents, T);
            }
            double t_lay = now_us();
            packToANE((const _Float16 *)xbuf.contents, (_Float16 *)CAI.buf_addr(R->head_x), R->head_xst, T);
            if (CAI.run(1, &R->head_bind, NULL, err, sizeof err) != 0) die("ANE head: %s", err);
            localHeadArgmax(R, T, best);
            double t_hd = now_us();
            commitRank64(q, &P, R, p0, &tp);
            double t_end = now_us();
            if (it >= 0) {
                lay_arr[it] = (t_lay - t0) / 1e3;
                hd_arr[it]  = (t_hd - t_lay) / 1e3;
                cm_arr[it]  = (t_end - t_hd) / 1e3;
                tot_arr[it] = (t_end - t0) / 1e3;
                mix_arr[it] = sm / 64.0;
                ffn_arr[it] = sf / 64.0;
                ane_arr[it] = sa / 64.0;
                ghw_arr[it] = sg / 64.0;
            }
        }
        qsort(tot_arr, iters, sizeof(double), cmpd);
        qsort(lay_arr, iters, sizeof(double), cmpd);
        qsort(hd_arr,  iters, sizeof(double), cmpd);
        qsort(cm_arr,  iters, sizeof(double), cmpd);
        qsort(mix_arr, iters, sizeof(double), cmpd);
        qsort(ffn_arr, iters, sizeof(double), cmpd);
        qsort(ane_arr, iters, sizeof(double), cmpd);
        qsort(ghw_arr, iters, sizeof(double), cmpd);
        int nans = 0; const _Float16 *xp = (const _Float16 *)xbuf.contents;
        for (int k = 0; k < HID * T; k++) if (!isfinite((float)xp[k])) nans++;
        printf("REAL_64L_R%d_T%-2d ctx=%5u: total=%.2f ms (p10 %.2f p90 %.2f) | 64L=%.2f head=%.2f cm=%.2f | us/L: mix=%.1f ffn=%.1f (ane=%.1f g=%.1f) | nan=%d\n",
               rank, T, ctx, tot_arr[iters/2], tot_arr[iters/10], tot_arr[iters*9/10],
               lay_arr[iters/2], hd_arr[iters/2], cm_arr[iters/2],
               mix_arr[iters/2], ffn_arr[iters/2], ane_arr[iters/2], ghw_arr[iters/2], nans);
        fflush(stdout);
    }
    printMem("after_bench_64L");
    atomic_store(&g_ka_stop, 1);
    pthread_join(kat, NULL);
    free(tot_arr); free(lay_arr); free(hd_arr); free(cm_arr); free(mix_arr); free(ffn_arr); free(ane_arr); free(ghw_arr);
    free(xinit); free(send_tmp); free(R);
    return 0;
}

// ---- Mode 2: Full 64-Layer Two-Rank Token-Level Parity Gate on One Mac (Zero 8765 Interruption!) -------------------
static void loadEmbedNpy(const char *path, const uint16_t **out_ptr, size_t *out_rows) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("open embed %s: %s", path, strerror(errno));
    struct stat st; fstat(fd, &st);
    const uint8_t *m = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) die("mmap embed failed");
    uint16_t hlen = (uint16_t)m[8] | ((uint16_t)m[9] << 8);
    size_t hdr = 10 + hlen;
    *out_ptr = (const uint16_t *)(m + hdr);
    *out_rows = (st.st_size - hdr) / (HID * 2);
}

static void fillEmbedBatch(const uint16_t *emb, const int32_t *ids, int count, int T, _Float16 *dst_ht) {
    memset(dst_ht, 0, (size_t)HID * T * 2);
    for (int t = 0; t < count; t++) {
        const uint16_t *row = emb + (size_t)ids[t] * HID;
        uint16_t *d = (uint16_t *)dst_ht;
        for (int c = 0; c < HID; c++) d[c * T + t] = row[c];
    }
}

static void step2Rank64(id<MTLCommandQueue> q, PipeT *P, Rank64 *R0, Rank64 *R1,
                        id<MTLBuffer> xbuf, id<MTLBuffer> m0, id<MTLBuffer> m1,
                        _Float16 *f0, _Float16 *f1, uint32_t p0, const TreeGDNPrm *tp, const AttnPrm *ap,
                        BestTok global_best[8], float *top_margin) {
    const int T = 8;
    char err[2048] = {0};
    for (int i = 0; i < NLAYERS; i++) {
        // Rank 0 & Rank 1 half-mixers
        id<MTLCommandBuffer> cb0 = [q commandBuffer];
        id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeHalfMixer(e0, P, &R0->L[i], R0->Lmax, xbuf, m0, p0, tp, ap);
        [e0 endEncoding]; [cb0 commit]; [cb0 waitUntilCompleted];

        id<MTLCommandBuffer> cb1 = [q commandBuffer];
        id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeHalfMixer(e1, P, &R1->L[i], R1->Lmax, xbuf, m1, p0, tp, ap);
        [e1 endEncoding]; [cb1 commit]; [cb1 waitUntilCompleted];

        add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)m0.contents, (const _Float16 *)m1.contents,
                       (_Float16 *)CAI.buf_addr(R0->ane_x[i]), R0->ane_xst[i], T);
        packToANE((const _Float16 *)xbuf.contents, (_Float16 *)CAI.buf_addr(R1->ane_x[i]), R1->ane_xst[i], T);

        // Rank 0 Hybrid FFN
        id<MTLCommandBuffer> cbf0 = [q commandBuffer];
        id<MTLComputeCommandEncoder> ef0 = [cbf0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeGpuFFNSlice(ef0, P, &R0->L[i], xbuf, P->ffn_y16);
        [ef0 endEncoding]; [cbf0 commit];
        if (CAI.run(1, &R0->ane_bind[i], NULL, err, sizeof err) != 0) die("R0 ANE L%d: %s", i, err);
        [cbf0 waitUntilCompleted];
        sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R0->ane_y[i]), R0->ane_yst[i],
                        (const _Float16 *)P->ffn_y16.contents, f0, T);

        // Rank 1 Hybrid FFN
        id<MTLCommandBuffer> cbf1 = [q commandBuffer];
        id<MTLComputeCommandEncoder> ef1 = [cbf1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeGpuFFNSlice(ef1, P, &R1->L[i], xbuf, P->ffn_y16);
        [ef1 endEncoding]; [cbf1 commit];
        if (CAI.run(1, &R1->ane_bind[i], NULL, err, sizeof err) != 0) die("R1 ANE L%d: %s", i, err);
        [cbf1 waitUntilCompleted];
        sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R1->ane_y[i]), R1->ane_yst[i],
                        (const _Float16 *)P->ffn_y16.contents, f1, T);

        add3InPlace((_Float16 *)xbuf.contents, f0, f1, T);
    }
    // TP2 Vocab-Split ANE LM Head (Rank 0 [0:124160] + Rank 1 [124160:248320])
    packToANE((const _Float16 *)xbuf.contents, (_Float16 *)CAI.buf_addr(R0->head_x), R0->head_xst, T);
    packToANE((const _Float16 *)xbuf.contents, (_Float16 *)CAI.buf_addr(R1->head_x), R1->head_xst, T);
    if (CAI.run(1, &R0->head_bind, NULL, err, sizeof err) != 0) die("R0 head: %s", err);
    if (CAI.run(1, &R1->head_bind, NULL, err, sizeof err) != 0) die("R1 head: %s", err);
    BestTok b0[16], b1[16];
    localHeadArgmax(R0, T, b0);
    localHeadArgmax(R1, T, b1);
    for (int t = 0; t < T; t++) {
        global_best[t] = (b0[t].val >= b1[t].val) ? b0[t] : b1[t];
        if (top_margin) top_margin[t] = fabsf(b0[t].val - b1[t].val);
    }
}

static int runParity2Rank64(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc,
                            NSString *model64Dir, const char *embedPath, NSString *casesDir, int maxGen) {
    printMem("parity_before_load");
    const uint32_t Lmax = 4096;
    PipeT P; initPipeT(dev, metalSrc, 8, &P);
    Rank64 *R0 = calloc(1, sizeof(Rank64)), *R1 = calloc(1, sizeof(Rank64));
    loadRank64(dev, [model64Dir stringByAppendingPathComponent:@"tp0"], 0, 8, Lmax, P.dummy, R0);
    loadRank64(dev, [model64Dir stringByAppendingPathComponent:@"tp1"], 1, 8, Lmax, P.dummy, R1);
    printMem("parity_after_load_2x64L");

    const uint16_t *emb = NULL; size_t emb_rows = 0;
    loadEmbedNpy(embedPath, &emb, &emb_rows);
    printf("Loaded mmap embed_tokens: %zu rows\n", emb_rows);

    id<MTLBuffer> xbuf = allocBuf(dev, HID * 8 * 2);
    id<MTLBuffer> m0 = allocBuf(dev, HID * 8 * 2), m1 = allocBuf(dev, HID * 8 * 2);
    _Float16 *f0 = calloc(HID * 8, 2), *f1 = calloc(HID * 8, 2);

    NSArray *files = [[[NSFileManager defaultManager] contentsOfDirectoryAtPath:casesDir error:nil]
                      sortedArrayUsingSelector:@selector(compare:)];
    int tot_tf_match = 0, tot_tf_n = 0, tot_ar_match = 0, tot_ar_n = 0;

    for (NSString *fn in files) {
        if (![fn hasSuffix:@"_prompt.i32"]) continue;
        NSString *cname = [fn stringByReplacingOccurrencesOfString:@"_prompt.i32" withString:@""];
        NSData *dp = [NSData dataWithContentsOfFile:[casesDir stringByAppendingPathComponent:fn]];
        NSData *dg = [NSData dataWithContentsOfFile:[casesDir stringByAppendingFormat:@"/%@_refgen.i32", cname]];
        if (!dp || !dg) continue;
        const int32_t *pids = (const int32_t *)dp.bytes; int plen = (int)(dp.length / 4);
        const int32_t *gids = (const int32_t *)dg.bytes; int glen = (int)(dg.length / 4);
        if (glen > maxGen) glen = maxGen;

        // ---- Test 1: Teacher-Forced Exact Greedy Match + Logit Gap across full prompt + served completion ----
        resetState64(R0); resetState64(R1);
        int32_t *all = malloc((size_t)(plen + glen) * 4);
        memcpy(all, pids, (size_t)plen * 4);
        memcpy(all + plen, gids, (size_t)glen * 4);
        int tf_match = 0, first_diff = -1;
        double max_ref_gap = 0.0;
        int32_t *tf_preds = calloc(glen, 4);

        uint32_t p0 = 0;
        int total_in = plen + glen - 1; // last token predicts gids[glen-1]
        while ((int)p0 < total_in) {
            int k1 = total_in - (int)p0; if (k1 > 8) k1 = 8;
            fillEmbedBatch(emb, all + p0, k1, 8, (_Float16 *)xbuf.contents);
            int depths[8]; for (int t = 0; t < 8; t++) depths[t] = t;
            fillRoPEForDepths((float *)P.cs.contents, p0, depths, 8);
            TreeGDNPrm tp; AttnPrm ap; buildChainPrm(&tp, &ap, 8, k1);
            BestTok gb[8];
            step2Rank64(q, &P, R0, R1, xbuf, m0, m1, f0, f1, p0, &tp, &ap, gb, NULL);
            commitRank64(q, &P, R0, p0, &tp);
            commitRank64(q, &P, R1, p0, &tp);
            for (int t = 0; t < k1; t++) {
                int pos = (int)p0 + t;
                if (pos >= plen - 1) {
                    int gi = pos - (plen - 1);
                    if (gi < glen) {
                        tf_preds[gi] = (int32_t)gb[t].tok;
                        if ((int32_t)gb[t].tok == gids[gi]) {
                            tf_match++;
                        } else {
                            if (first_diff < 0) first_diff = gi;
                            // Compute exact logit gap between TP2 argmax and served token!
                            uint32_t ref_tok = (uint32_t)gids[gi];
                            Rank64 *Rr = (ref_tok < V_HALF) ? R0 : R1;
                            uint32_t loc = (ref_tok < V_HALF) ? ref_tok : (ref_tok - V_HALF);
                            const _Float16 *ry = (const _Float16 *)CAI.buf_addr(Rr->head_y);
                            float ref_v = (float)ry[(size_t)t * Rr->head_yst + loc];
                            double gap = (double)gb[t].val - (double)ref_v;
                            if (gap > max_ref_gap) max_ref_gap = gap;
                        }
                    }
                }
            }
            p0 += (uint32_t)k1;
        }
        tot_tf_match += tf_match; tot_tf_n += glen;
        printf("PARITY_TF [%-16s] prompt=%3d gen=%3d: greedy_match=%3d/%3d (%.1f%%) first_diff=%d max_diff_gap=%.4f\n",
               cname.UTF8String, plen, glen, tf_match, glen, 100.0 * tf_match / glen, first_diff, max_ref_gap);
        fflush(stdout);

        // ---- Test 2: Free-Running Autoregressive Generation (prefill prompt, then decode glen tokens via T=8) ----
        resetState64(R0); resetState64(R1);
        int32_t *ar_gen = calloc(glen, 4);
        p0 = 0;
        BestTok gb[8];
        while ((int)p0 < plen) {
            int k1 = plen - (int)p0; if (k1 > 8) k1 = 8;
            fillEmbedBatch(emb, pids + p0, k1, 8, (_Float16 *)xbuf.contents);
            int depths[8]; for (int t = 0; t < 8; t++) depths[t] = t;
            fillRoPEForDepths((float *)P.cs.contents, p0, depths, 8);
            TreeGDNPrm tp; AttnPrm ap; buildChainPrm(&tp, &ap, 8, k1);
            step2Rank64(q, &P, R0, R1, xbuf, m0, m1, f0, f1, p0, &tp, &ap, gb, NULL);
            commitRank64(q, &P, R0, p0, &tp);
            commitRank64(q, &P, R1, p0, &tp);
            if ((int)p0 + k1 == plen) ar_gen[0] = (int32_t)gb[k1 - 1].tok;
            p0 += (uint32_t)k1;
        }
        // Speculative verify check: verify 8-token chunks using served tokens as draft, or step-by-step free-running!
        // Run free-running greedy decode (each step feeds the last generated token at slot 0, commits k1=1)
        for (int gi = 1; gi < glen; gi++) {
            int32_t tok = ar_gen[gi - 1];
            fillEmbedBatch(emb, &tok, 1, 8, (_Float16 *)xbuf.contents);
            int depths[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            fillRoPEForDepths((float *)P.cs.contents, p0, depths, 8);
            TreeGDNPrm tp; AttnPrm ap; buildChainPrm(&tp, &ap, 8, 1);
            step2Rank64(q, &P, R0, R1, xbuf, m0, m1, f0, f1, p0, &tp, &ap, gb, NULL);
            commitRank64(q, &P, R0, p0, &tp);
            commitRank64(q, &P, R1, p0, &tp);
            ar_gen[gi] = (int32_t)gb[0].tok;
            p0 += 1;
        }
        int ar_match = 0, ar_prefix = 0;
        for (int gi = 0; gi < glen; gi++) if (ar_gen[gi] == gids[gi]) ar_match++;
        while (ar_prefix < glen && ar_gen[ar_prefix] == gids[ar_prefix]) ar_prefix++;
        tot_ar_match += ar_match; tot_ar_n += glen;
        printf("PARITY_AR [%-16s] prompt=%3d gen=%3d: exact_prefix=%3d/%3d  total_match=%3d/%3d (%.1f%%)\n",
               cname.UTF8String, plen, glen, ar_prefix, glen, ar_match, glen, 100.0 * ar_match / glen);
        fflush(stdout);

        [[NSData dataWithBytes:ar_gen length:(size_t)glen * 4]
            writeToFile:[casesDir stringByAppendingFormat:@"/%@_tp2gen.i32", cname] atomically:YES];
        [[NSData dataWithBytes:tf_preds length:(size_t)glen * 4]
            writeToFile:[casesDir stringByAppendingFormat:@"/%@_tp2tf.i32", cname] atomically:YES];
        free(all); free(tf_preds); free(ar_gen);
    }

    printf("\n=== 64L TOKEN-LEVEL PARITY SUMMARY ===\n");
    printf("  Teacher-Forced Greedy Match: %d / %d (%.2f%%)\n", tot_tf_match, tot_tf_n, 100.0 * tot_tf_match / (tot_tf_n ? tot_tf_n : 1));
    printf("  Free-Running Greedy Match:   %d / %d (%.2f%%)\n", tot_ar_match, tot_ar_n, 100.0 * tot_ar_match / (tot_ar_n ? tot_ar_n : 1));
    free(f0); free(f1); free(R0); free(R1);
    return (tot_tf_n > 0 && (double)tot_tf_match / tot_tf_n >= 0.95) ? 0 : 1;
}

// ---- Mode 2b: Low-RAM Streaming 8-Layer Chunk Parity (--parity-chunk & --parity-heads, <2 GiB RAM, 0 swap!) -------
static void loadChunk8(id<MTLDevice> dev, NSString *rankDir, int rank, int chunk, uint32_t Lmax, id<MTLBuffer> dummy, Rank64 *R) {
    memset((void *)R, 0, sizeof *R);
    R->rank = rank; R->T = 8; R->Lmax = Lmax;
    int l0 = chunk * 8, l1 = l0 + 7;
    for (int i = l0; i <= l1; i++) {
        NSString *d = [rankDir stringByAppendingFormat:@"/gpu/L%d", i];
        size_t scBytes = 0;
        (void)loadBuf(dev, [d stringByAppendingPathComponent:@"ffn_gate.scale"], &scBytes);
        uint32_t F_gpu = (uint32_t)(scBytes / 2);
        R->L[i].is_attn = (i % 4 == 3);
        R->L[i].F_gpu = F_gpu;
        R->L[i].ln1 = loadBuf(dev, [d stringByAppendingPathComponent:@"ln1.f32"], NULL);
        R->L[i].ln2 = loadBuf(dev, [d stringByAppendingPathComponent:@"ln2.f32"], NULL);
        R->L[i].rot_in = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_in.f32"], NULL);
        R->L[i].rot_out = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_out.f32"], NULL);
        R->L[i].rot_mlp_in = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mlp_in.f32"], NULL);
        R->L[i].rot_mlp_mid_gpu = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mlp_mid_gpu.f32"], NULL);
        if (!R->L[i].is_attn) {
            loadVQ2x16PreTiled(dev, d, @"qkv", 5120, HID, &R->L[i].qkv);
            loadVQ2x16PreTiled(dev, d, @"z", 3072, HID, &R->L[i].z);
            loadVQ2x16PreTiled(dev, d, @"out", HID, 3072, &R->L[i].out);
            R->L[i].ab = loadBuf(dev, [d stringByAppendingPathComponent:@"ab.f16"], NULL);
            R->L[i].cw = loadBuf(dev, [d stringByAppendingPathComponent:@"convw.f32"], NULL);
            R->L[i].dt = loadBuf(dev, [d stringByAppendingPathComponent:@"dt.f32"], NULL);
            R->L[i].nega = loadBuf(dev, [d stringByAppendingPathComponent:@"nega.f32"], NULL);
            R->L[i].nw = loadBuf(dev, [d stringByAppendingPathComponent:@"normw.f32"], NULL);
            R->L[i].CS = allocBuf(dev, 3 * 5120 * 4);
            R->L[i].S  = allocBuf(dev, 24 * 128 * 128 * 4);
            R->L[i].pend_qkv = allocBuf(dev, 5120 * 8 * 4);
            R->L[i].pend_kh  = allocBuf(dev, 8 * 8 * 128 * 4);
            R->L[i].pend_dec = allocBuf(dev, 24 * 8 * 4);
            R->L[i].pend_U   = allocBuf(dev, 24 * 8 * 128 * 4);
        } else {
            loadVQ2x16PreTiled(dev, d, @"q", 6144, HID, &R->L[i].q);
            loadI8Proj(dev, d, @"k", 512, HID, &R->L[i].k);
            loadI8Proj(dev, d, @"v", 512, HID, &R->L[i].v);
            loadVQ2x16PreTiled(dev, d, @"o", HID, 3072, &R->L[i].o);
            R->L[i].qn = loadBuf(dev, [d stringByAppendingPathComponent:@"qn.f32"], NULL);
            R->L[i].kn = loadBuf(dev, [d stringByAppendingPathComponent:@"kn.f32"], NULL);
            R->L[i].K8 = allocBuf(dev, (size_t)2 * 256 * Lmax);
            R->L[i].KS = allocBuf(dev, (size_t)2 * Lmax * 2);
            R->L[i].V8 = allocBuf(dev, (size_t)2 * Lmax * 256);
            R->L[i].VS = allocBuf(dev, (size_t)2 * Lmax * 2);
        }
        loadVQ2x64PreTiled(dev, d, @"ffn_gate", F_gpu, HID, dummy, &R->L[i].ffn_g);
        loadVQ2x64PreTiled(dev, d, @"ffn_up",   F_gpu, HID, dummy, &R->L[i].ffn_u);
        loadVQ2x64PreTiled(dev, d, @"ffn_down", HID, F_gpu, dummy, &R->L[i].ffn_d);
    }
    char err[2048] = {0};
    NSString *pkg = (rank == 0)
        ? [rankDir stringByAppendingFormat:@"/ane/tp0_ffn4k_L%02d-%02d.aimodel", l0, l1]
        : [rankDir stringByAppendingFormat:@"/ane/tp1_ffn5k_L%02d-%02d.aimodel", l0, l1];
    R->ane_models[chunk] = CAI.model_load(pkg.UTF8String, 0, 1, err, sizeof err);
    if (!R->ane_models[chunk]) die("CAI load %s: %s", pkg.UTF8String, err);
    for (int i = l0; i <= l1; i++) {
        char fnm[64]; snprintf(fnm, sizeof fnm, "ffn_L%d_T8", i);
        R->ane_fn[i] = CAI.func_load(R->ane_models[chunk], fnm, err, sizeof err);
        if (!R->ane_fn[i]) die("func %s: %s", fnm, err);
        int64_t xsh[4], xst[4], ysh[4], yst[4]; int xrk = 0, yrk = 0;
        char in_nm[64], out_nm[64];
        describeIOJson(R->ane_fn[i], xsh, xst, &xrk, ysh, yst, &yrk, in_nm, out_nm);
        R->ane_xst[i] = xst[1]; R->ane_yst[i] = yst[1];
        R->ane_x[i] = CAI.buf_create(0, xrk, xsh, xst, err, sizeof err);
        R->ane_y[i] = CAI.buf_create(0, yrk, ysh, yst, err, sizeof err);
        const char *xn[] = {in_nm}, *yn[] = {out_nm};
        void *xb[] = {R->ane_x[i]}, *yb[] = {R->ane_y[i]};
        R->ane_bind[i] = CAI.bind_create(R->ane_fn[i], 1, xn, xb, 1, yn, yb, 0, NULL, NULL, err, sizeof err);
    }
}

static void commitChunk8(id<MTLCommandQueue> q, PipeT *P, Rank64 *R, int chunk, uint32_t p0, const TreeGDNPrm *tp) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    uint32_t lm = R->Lmax;
    int l0 = chunk * 8, l1 = l0 + 7;
    for (int i = l0; i <= l1; i++) {
        LayerGPU *L = &R->L[i];
        if (!L->is_attn) {
            [e setComputePipelineState:P->g_conv_c];
            [e setBuffer:L->pend_qkv offset:0 atIndex:0]; [e setBuffer:L->CS offset:0 atIndex:1];
            [e setBytes:tp length:sizeof(*tp) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake((5120 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:P->g_rec_c];
            [e setBuffer:L->pend_kh offset:0 atIndex:0]; [e setBuffer:L->pend_dec offset:0 atIndex:1];
            [e setBuffer:L->pend_U offset:0 atIndex:2]; [e setBuffer:L->S offset:0 atIndex:3];
            [e setBytes:tp length:sizeof(*tp) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(24, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [e setComputePipelineState:P->a_comp];
            [e setBuffer:L->K8 offset:0 atIndex:0]; [e setBuffer:L->KS offset:0 atIndex:1];
            [e setBuffer:L->V8 offset:0 atIndex:2]; [e setBuffer:L->VS offset:0 atIndex:3];
            [e setBytes:tp length:sizeof(*tp) atIndex:4];
            [e setBytes:&p0 length:4 atIndex:5]; [e setBytes:&lm length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(256, 2, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
}

static int runParityChunk(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc,
                          NSString *model64Dir, const char *embedPath, NSString *casesDir, int chunk, int maxGen) {
    const uint32_t Lmax = 2048;
    PipeT P; initPipeT(dev, metalSrc, 8, &P);
    Rank64 *R0 = calloc(1, sizeof(Rank64)), *R1 = calloc(1, sizeof(Rank64));
    loadChunk8(dev, [model64Dir stringByAppendingPathComponent:@"tp0"], 0, chunk, Lmax, P.dummy, R0);
    loadChunk8(dev, [model64Dir stringByAppendingPathComponent:@"tp1"], 1, chunk, Lmax, P.dummy, R1);

    const uint16_t *emb = NULL; size_t emb_rows = 0;
    if (chunk == 0) loadEmbedNpy(embedPath, &emb, &emb_rows);

    id<MTLBuffer> xbuf = allocBuf(dev, HID * 8 * 2);
    id<MTLBuffer> m0 = allocBuf(dev, HID * 8 * 2), m1 = allocBuf(dev, HID * 8 * 2);
    _Float16 *f0 = calloc(HID * 8, 2), *f1 = calloc(HID * 8, 2);
    char err[2048] = {0};

    NSArray *files = [[[NSFileManager defaultManager] contentsOfDirectoryAtPath:casesDir error:nil]
                      sortedArrayUsingSelector:@selector(compare:)];
    int l0 = chunk * 8, l1 = l0 + 7;
    for (NSString *fn in files) {
        if (![fn hasSuffix:@"_prompt.i32"]) continue;
        NSString *cname = [fn stringByReplacingOccurrencesOfString:@"_prompt.i32" withString:@""];
        NSData *dp = [NSData dataWithContentsOfFile:[casesDir stringByAppendingPathComponent:fn]];
        NSData *dg = [NSData dataWithContentsOfFile:[casesDir stringByAppendingFormat:@"/%@_refgen.i32", cname]];
        if (!dp || !dg) continue;
        const int32_t *pids = (const int32_t *)dp.bytes; int plen = (int)(dp.length / 4);
        const int32_t *gids = (const int32_t *)dg.bytes; int glen = (int)(dg.length / 4);
        if (glen > maxGen) glen = maxGen;
        int total_in = plen + glen - 1;

        // Reset GDN state for this prompt
        for (int i = l0; i <= l1; i++) {
            if (!R0->L[i].is_attn) {
                memset(R0->L[i].CS.contents, 0, R0->L[i].CS.length); memset(R0->L[i].S.contents, 0, R0->L[i].S.length);
                memset(R1->L[i].CS.contents, 0, R1->L[i].CS.length); memset(R1->L[i].S.contents, 0, R1->L[i].S.length);
            }
        }

        // Load input hidden states [total_in, HID] fp16 (from embeddings for chunk 0, or prev chunk file)
        uint16_t *H = calloc((size_t)total_in * HID, 2);
        if (chunk == 0) {
            for (int p = 0; p < plen; p++) memcpy(H + (size_t)p * HID, emb + (size_t)pids[p] * HID, HID * 2);
            for (int g = 0; g < glen - 1; g++) memcpy(H + (size_t)(plen + g) * HID, emb + (size_t)gids[g] * HID, HID * 2);
        } else {
            NSData *dh = [NSData dataWithContentsOfFile:[casesDir stringByAppendingFormat:@"/%@_H.f16", cname]];
            if (!dh || dh.length < (size_t)total_in * HID * 2) die("missing prev H for %s", cname.UTF8String);
            memcpy(H, dh.bytes, (size_t)total_in * HID * 2);
        }

        uint32_t p0 = 0;
        while ((int)p0 < total_in) {
            int k1 = total_in - (int)p0; if (k1 > 8) k1 = 8;
            // Transpose [k1, HID] -> [HID, 8] into xbuf
            uint16_t *xd = (uint16_t *)xbuf.contents;
            memset(xd, 0, HID * 8 * 2);
            for (int t = 0; t < k1; t++) {
                const uint16_t *row = H + (size_t)(p0 + t) * HID;
                for (int c = 0; c < HID; c++) xd[c * 8 + t] = row[c];
            }
            int depths[8]; for (int t = 0; t < 8; t++) depths[t] = t;
            fillRoPEForDepths((float *)P.cs.contents, p0, depths, 8);
            TreeGDNPrm tp; AttnPrm ap; buildChainPrm(&tp, &ap, 8, k1);

            for (int i = l0; i <= l1; i++) {
                id<MTLCommandBuffer> cb0 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixer(e0, &P, &R0->L[i], Lmax, xbuf, m0, p0, &tp, &ap);
                [e0 endEncoding]; [cb0 commit]; [cb0 waitUntilCompleted];

                id<MTLCommandBuffer> cb1 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixer(e1, &P, &R1->L[i], Lmax, xbuf, m1, p0, &tp, &ap);
                [e1 endEncoding]; [cb1 commit]; [cb1 waitUntilCompleted];

                add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)m0.contents, (const _Float16 *)m1.contents,
                               (_Float16 *)CAI.buf_addr(R0->ane_x[i]), R0->ane_xst[i], 8);
                packToANE((const _Float16 *)xbuf.contents, (_Float16 *)CAI.buf_addr(R1->ane_x[i]), R1->ane_xst[i], 8);

                id<MTLCommandBuffer> cbf0 = [q commandBuffer];
                id<MTLComputeCommandEncoder> ef0 = [cbf0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(ef0, &P, &R0->L[i], xbuf, P.ffn_y16);
                [ef0 endEncoding]; [cbf0 commit];
                if (CAI.run(1, &R0->ane_bind[i], NULL, err, sizeof err) != 0) die("R0 ANE L%d: %s", i, err);
                [cbf0 waitUntilCompleted];
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R0->ane_y[i]), R0->ane_yst[i],
                                (const _Float16 *)P.ffn_y16.contents, f0, 8);

                id<MTLCommandBuffer> cbf1 = [q commandBuffer];
                id<MTLComputeCommandEncoder> ef1 = [cbf1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(ef1, &P, &R1->L[i], xbuf, P.ffn_y16);
                [ef1 endEncoding]; [cbf1 commit];
                if (CAI.run(1, &R1->ane_bind[i], NULL, err, sizeof err) != 0) die("R1 ANE L%d: %s", i, err);
                [cbf1 waitUntilCompleted];
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R1->ane_y[i]), R1->ane_yst[i],
                                (const _Float16 *)P.ffn_y16.contents, f1, 8);

                add3InPlace((_Float16 *)xbuf.contents, f0, f1, 8);
            }
            commitChunk8(q, &P, R0, chunk, p0, &tp);
            commitChunk8(q, &P, R1, chunk, p0, &tp);
            // Transpose [HID, 8] back into H[p0..p0+k1-1]
            for (int t = 0; t < k1; t++) {
                uint16_t *row = H + (size_t)(p0 + t) * HID;
                for (int c = 0; c < HID; c++) row[c] = xd[c * 8 + t];
            }
            p0 += (uint32_t)k1;
        }
        [[NSData dataWithBytes:H length:(size_t)total_in * HID * 2]
            writeToFile:[casesDir stringByAppendingFormat:@"/%@_H.f16", cname] atomically:YES];
        free(H);
    }
    printf("PARITY_CHUNK %d (L%02d-%02d) DONE\n", chunk, l0, l1);
    printMem("parity_chunk_end");
    free(f0); free(f1); free(R0); free(R1);
    return 0;
}

static int runParityHeads(NSString *model64Dir, NSString *casesDir, int maxGen) {
    char err[2048] = {0};
    Rank64 *R0 = calloc(1, sizeof(Rank64)), *R1 = calloc(1, sizeof(Rank64));
    R0->rank = 0; R1->rank = 1;
    Rank64 *Rs[2] = {R0, R1};
    for (int rk = 0; rk < 2; rk++) {
        NSString *hpkg = [model64Dir stringByAppendingFormat:@"/tp%d/ane/head_tp%d_half.aimodel", rk, rk];
        Rs[rk]->head_model = CAI.model_load(hpkg.UTF8String, 0, 1, err, sizeof err);
        if (!Rs[rk]->head_model) die("load head %s: %s", hpkg.UTF8String, err);
        Rs[rk]->head_fn = CAI.func_load(Rs[rk]->head_model, "head_T8", err, sizeof err);
        int64_t hxsh[4], hxst[4], hysh[4], hyst[4]; int hxrk = 0, hyrk = 0; char hin[64], hout[64];
        describeIOJson(Rs[rk]->head_fn, hxsh, hxst, &hxrk, hysh, hyst, &hyrk, hin, hout);
        Rs[rk]->head_xst = hxst[1]; Rs[rk]->head_yst = hyst[0];
        Rs[rk]->head_x = CAI.buf_create(0, hxrk, hxsh, hxst, err, sizeof err);
        Rs[rk]->head_y = CAI.buf_create(0, hyrk, hysh, hyst, err, sizeof err);
        const char *hxn[] = {hin}, *hyn[] = {hout}; void *hxb[] = {Rs[rk]->head_x}, *hyb[] = {Rs[rk]->head_y};
        Rs[rk]->head_bind = CAI.bind_create(Rs[rk]->head_fn, 1, hxn, hxb, 1, hyn, hyb, 0, NULL, NULL, err, sizeof err);
    }
    _Float16 *xt = calloc(HID * 8, 2);
    NSArray *files = [[[NSFileManager defaultManager] contentsOfDirectoryAtPath:casesDir error:nil]
                      sortedArrayUsingSelector:@selector(compare:)];
    int tot_m = 0, tot_n = 0;
    for (NSString *fn in files) {
        if (![fn hasSuffix:@"_prompt.i32"]) continue;
        NSString *cname = [fn stringByReplacingOccurrencesOfString:@"_prompt.i32" withString:@""];
        NSData *dp = [NSData dataWithContentsOfFile:[casesDir stringByAppendingPathComponent:fn]];
        NSData *dg = [NSData dataWithContentsOfFile:[casesDir stringByAppendingFormat:@"/%@_refgen.i32", cname]];
        NSData *dh = [NSData dataWithContentsOfFile:[casesDir stringByAppendingFormat:@"/%@_H.f16", cname]];
        if (!dp || !dg || !dh) continue;
        int plen = (int)(dp.length / 4), glen = (int)(dg.length / 4);
        if (glen > maxGen) glen = maxGen;
        const int32_t *gids = (const int32_t *)dg.bytes;
        const uint16_t *H = (const uint16_t *)dh.bytes;
        int32_t *preds = calloc(glen, 4);
        int match = 0, first_diff = -1; double max_gap = 0, sum_gap = 0; int n_diff = 0;

        for (int g0 = 0; g0 < glen; g0 += 8) {
            int k1 = glen - g0; if (k1 > 8) k1 = 8;
            memset(xt, 0, HID * 8 * 2);
            for (int t = 0; t < k1; t++) {
                const uint16_t *row = H + (size_t)(plen - 1 + g0 + t) * HID;
                uint16_t *xd = (uint16_t *)xt;
                for (int c = 0; c < HID; c++) xd[c * 8 + t] = row[c];
            }
            packToANE(xt, (_Float16 *)CAI.buf_addr(R0->head_x), R0->head_xst, 8);
            packToANE(xt, (_Float16 *)CAI.buf_addr(R1->head_x), R1->head_xst, 8);
            if (CAI.run(1, &R0->head_bind, NULL, err, sizeof err) != 0) die("R0 head: %s", err);
            if (CAI.run(1, &R1->head_bind, NULL, err, sizeof err) != 0) die("R1 head: %s", err);
            BestTok b0[16], b1[16];
            localHeadArgmax(R0, 8, b0); localHeadArgmax(R1, 8, b1);
            for (int t = 0; t < k1; t++) {
                BestTok gb = (b0[t].val >= b1[t].val) ? b0[t] : b1[t];
                int gi = g0 + t;
                preds[gi] = (int32_t)gb.tok;
                if ((int32_t)gb.tok == gids[gi]) {
                    match++;
                } else {
                    if (first_diff < 0) first_diff = gi;
                    uint32_t rtok = (uint32_t)gids[gi];
                    Rank64 *Rr = (rtok < V_HALF) ? R0 : R1;
                    uint32_t loc = (rtok < V_HALF) ? rtok : (rtok - V_HALF);
                    const _Float16 *ry = (const _Float16 *)CAI.buf_addr(Rr->head_y);
                    double gap = (double)gb.val - (double)(float)ry[(size_t)t * Rr->head_yst + loc];
                    if (gap > max_gap) max_gap = gap;
                    sum_gap += gap; n_diff++;
                }
            }
        }
        tot_m += match; tot_n += glen;
        printf("PARITY_64L_TF [%-16s] prompt=%3d gen=%3d: greedy_match=%3d/%3d (%.1f%%) first_diff=%d mean_diff_gap=%.4f max_diff_gap=%.4f\n",
               cname.UTF8String, plen, glen, match, glen, 100.0 * match / glen, first_diff,
               n_diff ? sum_gap / n_diff : 0.0, max_gap);
        [[NSData dataWithBytes:preds length:(size_t)glen * 4]
            writeToFile:[casesDir stringByAppendingFormat:@"/%@_tp2tf.i32", cname] atomically:YES];
        free(preds);
    }
    printf("\n=== FULL 64-LAYER 2-RANK TOKEN-LEVEL PARITY SUMMARY ===\n");
    printf("  Teacher-Forced Exact Greedy Match vs served v8_dec8ts_sa: %d / %d (%.2f%%)\n",
           tot_m, tot_n, 100.0 * tot_m / (tot_n ? tot_n : 1));
    free(xt); free(R0); free(R1);
    return (tot_n > 0 && (double)tot_m / tot_n >= 0.95) ? 0 : 1;
}

static int checkRefF32(const char *lbl, const float *got, NSString *path, size_t n) {
    NSData *d = [NSData dataWithContentsOfFile:path];
    if (!d) die("missing ref %s", path.UTF8String);
    const float *ref = (const float *)d.bytes;
    double e2 = 0, r2 = 0, g2 = 0, dot = 0, mx = 0;
    for (size_t i = 0; i < n; i++) {
        double a = got[i], b = ref[i], df = a - b;
        e2 += df*df; r2 += b*b; g2 += a*a; dot += a*b; if (fabs(df) > mx) mx = fabs(df);
    }
    double rel = sqrt(e2 / (r2 + 1e-30)), cosv = dot / (sqrt(g2 * r2) + 1e-30);
    printf("  %-28s rel=%.5f cos=%.6f max=%.4f [%s]\n", lbl, rel, cosv, mx, (rel < 0.02 && isfinite(rel)) ? "PASS" : "FAIL");
    return (rel < 0.02 && isfinite(rel));
}

static int runVerifyC0(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc, NSString *model64Dir, NSString *refDir) {
    const uint32_t Lmax = 2048;
    PipeT P; initPipeT(dev, metalSrc, 8, &P);
    Rank64 *R0 = calloc(1, sizeof(Rank64)), *R1 = calloc(1, sizeof(Rank64));
    loadChunk8(dev, [model64Dir stringByAppendingPathComponent:@"tp0"], 0, 0, Lmax, P.dummy, R0);
    loadChunk8(dev, [model64Dir stringByAppendingPathComponent:@"tp1"], 1, 0, Lmax, P.dummy, R1);

    for (int i = 0; i < 3; i++) {
        NSData *cs0 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_CS_L%d_tp0.f32", i]];
        NSData *s0  = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_S_L%d_tp0.f32", i]];
        NSData *cs1 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_CS_L%d_tp1.f32", i]];
        NSData *s1  = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_S_L%d_tp1.f32", i]];
        memcpy(R0->L[i].CS.contents, cs0.bytes, cs0.length); memcpy(R0->L[i].S.contents, s0.bytes, s0.length);
        memcpy(R1->L[i].CS.contents, cs1.bytes, cs1.length); memcpy(R1->L[i].S.contents, s1.bytes, s1.length);
    }
    Rank64 *Rs[2] = {R0, R1};
    for (int r = 0; r < 2; r++) {
        NSData *k8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_K8_L3_tp%d.i8", r]];
        NSData *ks = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_KS_L3_tp%d.f16", r]];
        NSData *v8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_V8_L3_tp%d.i8", r]];
        NSData *vs = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_VS_L3_tp%d.f16", r]];
        int8_t *dk = (int8_t *)Rs[r]->L[3].K8.contents, *dv = (int8_t *)Rs[r]->L[3].V8.contents;
        uint16_t *dks = (uint16_t *)Rs[r]->L[3].KS.contents, *dvs = (uint16_t *)Rs[r]->L[3].VS.contents;
        for (int kh = 0; kh < 2; kh++) {
            for (int d = 0; d < 256; d++) memcpy(dk + ((size_t)kh * 256 + d) * Lmax, (const int8_t *)k8.bytes + ((size_t)kh * 256 + d) * 256, 256);
            memcpy(dks + (size_t)kh * Lmax, (const uint16_t *)ks.bytes + (size_t)kh * 256, 512);
            memcpy(dv + (size_t)kh * Lmax * 256, (const int8_t *)v8.bytes + (size_t)kh * 256 * 256, 256 * 256);
            memcpy(dvs + (size_t)kh * Lmax, (const uint16_t *)vs.bytes + (size_t)kh * 256, 512);
        }
    }
    const int tp_par[8] = {-1, 0, 1, 2, 0, 4, 1, 6}, tp_dep[8] = {0, 1, 2, 3, 1, 2, 2, 3}, cp[4] = {0, 1, 6, 7};
    TreeGDNPrm tp; AttnPrm ap; buildTreePrm(&tp, &ap, tp_par, cp, 4, 8);
    fillRoPEForDepths((float *)P.cs.contents, 256, tp_dep, 8);
    id<MTLBuffer> xbuf = loadBuf(dev, [refDir stringByAppendingPathComponent:@"x0_tree.f16"], NULL);
    id<MTLBuffer> m0 = allocBuf(dev, HID * 8 * 2), m1 = allocBuf(dev, HID * 8 * 2);
    _Float16 *f0 = calloc(HID * 8, 2), *f1 = calloc(HID * 8, 2);
    float *tmp = calloc(HID * 8, 4);
    char err[2048] = {0};

    for (int i = 0; i < 4; i++) {
        id<MTLCommandBuffer> cb0 = [q commandBuffer]; id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeHalfMixer(e0, &P, &R0->L[i], Lmax, xbuf, m0, 256, &tp, &ap); [e0 endEncoding]; [cb0 commit]; [cb0 waitUntilCompleted];
        id<MTLCommandBuffer> cb1 = [q commandBuffer]; id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeHalfMixer(e1, &P, &R1->L[i], Lmax, xbuf, m1, 256, &tp, &ap); [e1 endEncoding]; [cb1 commit]; [cb1 waitUntilCompleted];
        for (int k = 0; k < HID * 8; k++) tmp[k] = (float)((const _Float16 *)m0.contents)[k] + (float)((const _Float16 *)m1.contents)[k];
        char lbl[64]; snprintf(lbl, sizeof lbl, "L%d mix_delta", i);
        checkRefF32(lbl, tmp, [refDir stringByAppendingFormat:@"/mix_delta_L%d.f32", i], HID * 8);

        add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)m0.contents, (const _Float16 *)m1.contents,
                       (_Float16 *)CAI.buf_addr(R0->ane_x[i]), R0->ane_xst[i], 8);
        packToANE((const _Float16 *)xbuf.contents, (_Float16 *)CAI.buf_addr(R1->ane_x[i]), R1->ane_xst[i], 8);

        id<MTLCommandBuffer> cbf0 = [q commandBuffer]; id<MTLComputeCommandEncoder> ef0 = [cbf0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeGpuFFNSlice(ef0, &P, &R0->L[i], xbuf, P.ffn_y16); [ef0 endEncoding]; [cbf0 commit];
        if (CAI.run(1, &R0->ane_bind[i], NULL, err, sizeof err) != 0) die("R0 ANE L%d: %s", i, err);
        [cbf0 waitUntilCompleted];
        for (int k = 0; k < HID * 8; k++) tmp[k] = (float)((const _Float16 *)P.ffn_y16.contents)[k];
        snprintf(lbl, sizeof lbl, "L%d gpu0_ffn", i);
        checkRefF32(lbl, tmp, [refDir stringByAppendingFormat:@"/ffn_gpu0_L%d.f32", i], HID * 8);
        sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R0->ane_y[i]), R0->ane_yst[i], (const _Float16 *)P.ffn_y16.contents, f0, 8);

        id<MTLCommandBuffer> cbf1 = [q commandBuffer]; id<MTLComputeCommandEncoder> ef1 = [cbf1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encodeGpuFFNSlice(ef1, &P, &R1->L[i], xbuf, P.ffn_y16); [ef1 endEncoding]; [cbf1 commit];
        if (CAI.run(1, &R1->ane_bind[i], NULL, err, sizeof err) != 0) die("R1 ANE L%d: %s", i, err);
        [cbf1 waitUntilCompleted];
        sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R1->ane_y[i]), R1->ane_yst[i], (const _Float16 *)P.ffn_y16.contents, f1, 8);

        for (int k = 0; k < HID * 8; k++) tmp[k] = (float)f0[k] + (float)f1[k];
        snprintf(lbl, sizeof lbl, "L%d ffn_delta", i);
        checkRefF32(lbl, tmp, [refDir stringByAppendingFormat:@"/ffn_delta_L%d.f32", i], HID * 8);

        add3InPlace((_Float16 *)xbuf.contents, f0, f1, 8);
        for (int k = 0; k < HID * 8; k++) tmp[k] = (float)((const _Float16 *)xbuf.contents)[k];
        snprintf(lbl, sizeof lbl, "L%d after_layer", i);
        checkRefF32(lbl, tmp, [refDir stringByAppendingFormat:@"/after_layer_L%d.f32", i], HID * 8);
    }
    free(tmp); free(f0); free(f1); free(R0); free(R1);
    return 0;
}

static int runVerifyLayerMixer(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc,
                               NSString *model64Dir, NSString *refDir, int Lidx) {
    const uint32_t Lmax = 2048;
    PipeT P; initPipeT(dev, metalSrc, 8, &P);
    LayerGPU L0, L1;
    memset((void *)&L0, 0, sizeof L0); memset((void *)&L1, 0, sizeof L1);
    LayerGPU *Ls[2] = {&L0, &L1};
    for (int r = 0; r < 2; r++) {
        NSString *d = [model64Dir stringByAppendingFormat:@"/tp%d/gpu/L%d", r, Lidx];
        Ls[r]->is_attn = (Lidx % 4 == 3);
        Ls[r]->ln1 = loadBuf(dev, [d stringByAppendingPathComponent:@"ln1.f32"], NULL);
        Ls[r]->rot_in = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_in.f32"], NULL);
        Ls[r]->rot_out = loadBuf(dev, [d stringByAppendingPathComponent:@"rot_mix_out.f32"], NULL);
        if (!Ls[r]->is_attn) {
            loadVQ2x16PreTiled(dev, d, @"qkv", 5120, HID, &Ls[r]->qkv);
            loadVQ2x16PreTiled(dev, d, @"z", 3072, HID, &Ls[r]->z);
            loadVQ2x16PreTiled(dev, d, @"out", HID, 3072, &Ls[r]->out);
            Ls[r]->ab   = loadBuf(dev, [d stringByAppendingPathComponent:@"ab.f16"], NULL);
            Ls[r]->cw   = loadBuf(dev, [d stringByAppendingPathComponent:@"convw.f32"], NULL);
            Ls[r]->dt   = loadBuf(dev, [d stringByAppendingPathComponent:@"dt.f32"], NULL);
            Ls[r]->nega = loadBuf(dev, [d stringByAppendingPathComponent:@"nega.f32"], NULL);
            Ls[r]->nw   = loadBuf(dev, [d stringByAppendingPathComponent:@"normw.f32"], NULL);
            Ls[r]->CS = allocBuf(dev, 3 * 5120 * 4);
            Ls[r]->S  = allocBuf(dev, 24 * 128 * 128 * 4);
            Ls[r]->pend_qkv = allocBuf(dev, 5120 * 8 * 4);
            Ls[r]->pend_kh  = allocBuf(dev, 8 * 8 * 128 * 4);
            Ls[r]->pend_dec = allocBuf(dev, 24 * 8 * 4);
            Ls[r]->pend_U   = allocBuf(dev, 24 * 8 * 128 * 4);
            NSData *cs = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_CS_L%d_tp%d.f32", Lidx, r]];
            NSData *s  = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_S_L%d_tp%d.f32", Lidx, r]];
            if (cs) memcpy(Ls[r]->CS.contents, cs.bytes, cs.length);
            if (s)  memcpy(Ls[r]->S.contents, s.bytes, s.length);
        } else {
            loadVQ2x16PreTiled(dev, d, @"q", 6144, HID, &Ls[r]->q);
            loadI8Proj(dev, d, @"k", 512, HID, &Ls[r]->k);
            loadI8Proj(dev, d, @"v", 512, HID, &Ls[r]->v);
            loadVQ2x16PreTiled(dev, d, @"o", HID, 3072, &Ls[r]->o);
            Ls[r]->qn = loadBuf(dev, [d stringByAppendingPathComponent:@"qn.f32"], NULL);
            Ls[r]->kn = loadBuf(dev, [d stringByAppendingPathComponent:@"kn.f32"], NULL);
            Ls[r]->K8 = allocBuf(dev, (size_t)2 * 256 * Lmax);
            Ls[r]->KS = allocBuf(dev, (size_t)2 * Lmax * 2);
            Ls[r]->V8 = allocBuf(dev, (size_t)2 * Lmax * 256);
            Ls[r]->VS = allocBuf(dev, (size_t)2 * Lmax * 2);
            NSData *k8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_K8_L%d_tp%d.i8", Lidx, r]];
            NSData *ks = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_KS_L%d_tp%d.f16", Lidx, r]];
            NSData *v8 = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_V8_L%d_tp%d.i8", Lidx, r]];
            NSData *vs = [NSData dataWithContentsOfFile:[refDir stringByAppendingFormat:@"/init_VS_L%d_tp%d.f16", Lidx, r]];
            int8_t *dk = (int8_t *)Ls[r]->K8.contents, *dv = (int8_t *)Ls[r]->V8.contents;
            uint16_t *dks = (uint16_t *)Ls[r]->KS.contents, *dvs = (uint16_t *)Ls[r]->VS.contents;
            for (int kh = 0; kh < 2; kh++) {
                for (int d_ = 0; d_ < 256; d_++) memcpy(dk + ((size_t)kh * 256 + d_) * Lmax, (const int8_t *)k8.bytes + ((size_t)kh * 256 + d_) * 256, 256);
                memcpy(dks + (size_t)kh * Lmax, (const uint16_t *)ks.bytes + (size_t)kh * 256, 512);
                memcpy(dv + (size_t)kh * Lmax * 256, (const int8_t *)v8.bytes + (size_t)kh * 256 * 256, 256 * 256);
                memcpy(dvs + (size_t)kh * Lmax, (const uint16_t *)vs.bytes + (size_t)kh * 256, 512);
            }
        }
    }
    const int tp_par[8] = {-1, 0, 1, 2, 0, 4, 1, 6}, tp_dep[8] = {0, 1, 2, 3, 1, 2, 2, 3}, cp[4] = {0, 1, 6, 7};
    TreeGDNPrm tp; AttnPrm ap; buildTreePrm(&tp, &ap, tp_par, cp, 4, 8);
    fillRoPEForDepths((float *)P.cs.contents, 256, tp_dep, 8);
    id<MTLBuffer> xbuf = loadBuf(dev, [refDir stringByAppendingPathComponent:@"x0_tree.f16"], NULL);
    id<MTLBuffer> m0 = allocBuf(dev, HID * 8 * 2), m1 = allocBuf(dev, HID * 8 * 2);
    id<MTLCommandBuffer> cb0 = [q commandBuffer]; id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    encodeHalfMixer(e0, &P, &L0, Lmax, xbuf, m0, 256, &tp, &ap); [e0 endEncoding]; [cb0 commit]; [cb0 waitUntilCompleted];
    id<MTLCommandBuffer> cb1 = [q commandBuffer]; id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    encodeHalfMixer(e1, &P, &L1, Lmax, xbuf, m1, 256, &tp, &ap); [e1 endEncoding]; [cb1 commit]; [cb1 waitUntilCompleted];
    float *tmp = calloc(HID * 8, 4);
    for (int k = 0; k < HID * 8; k++) tmp[k] = (float)((const _Float16 *)m0.contents)[k] + (float)((const _Float16 *)m1.contents)[k];
    char lbl[64]; snprintf(lbl, sizeof lbl, "L%d mix_delta (scalar=%u)", Lidx, L0.is_attn ? L0.q.is_scalar : L0.qkv.is_scalar);
    int ok = checkRefF32(lbl, tmp, [refDir stringByAppendingFormat:@"/mix_delta_L%d.f32", Lidx], HID * 8);
    free(tmp);
    return ok ? 0 : 1;
}

// ---- Mode 3: Real Two-Mac 64-Layer Live RDMA SHM Helper Benchmark --------------------------------------------------
static inline uint32_t shmExchange(Tp2Shm *shm, uint64_t *seq, uint32_t bytes) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, 1, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_bytes, bytes, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 15e6) die("shmExchange timeout (15s)");
    }
    return atomic_load_explicit(&shm->recv_slot, memory_order_relaxed);
}
static inline void shmRelease(Tp2Shm *shm, uint64_t seq) {
    atomic_store_explicit(&shm->rel_seq, seq, memory_order_release);
}
static inline void shmBarrier(Tp2Shm *shm, uint64_t *seq) {
    uint64_t s = ++(*seq);
    atomic_store_explicit(&shm->cmd_op, 2, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, s, memory_order_release);
    double t0 = now_us();
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < s) {
        if (now_us() - t0 > 120e6) die("shmBarrier timeout (120s)");
    }
}

static int runRdmaShm64(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString *metalSrc,
                        NSString *rankDir, int rank, const char *shmName, int T, int iters, uint32_t Lmax) {
    int sfd = -1;
    for (int k = 0; k < 300; k++) { sfd = shm_open(shmName, O_RDWR, 0600); if (sfd >= 0) break; usleep(50000); }
    if (sfd < 0) die("shm_open %s: %s", shmName, strerror(errno));
    Tp2Shm *shm = (Tp2Shm *)mmap(NULL, sizeof(Tp2Shm), PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    close(sfd);
    if (shm == MAP_FAILED) die("mmap shm failed");
    double tw = now_us();
    while (!atomic_load_explicit(&shm->ready, memory_order_acquire)) {
        if (now_us() - tw > 60e6) die("timeout (60s) waiting for helper shm->ready");
        usleep(10000);
    }
    uint64_t seq = 0;

    printMem("rdma64_before_load");
    PipeT P; initPipeT(dev, metalSrc, T, &P);
    Rank64 *R = calloc(1, sizeof(Rank64));
    loadRank64(dev, rankDir, rank, T, Lmax, P.dummy, R);
    printMem("rdma64_after_load");

    // Zero-copy Metal buffer directly over shm->send_buf!
    id<MTLBuffer> mix_send = [dev newBufferWithBytesNoCopy:shm->send_buf length:SHM_SLOT_BYTES
                                                   options:MTLResourceStorageModeShared deallocator:nil];
    if (!mix_send) die("newBufferWithBytesNoCopy on shm->send_buf failed");

    id<MTLCommandQueue> kaQ = [dev newCommandQueue];
    KAArgs ka = {kaQ, P.ka_spin, P.ka_buf};
    atomic_store(&g_ka_stop, 0);
    pthread_t kat; pthread_create(&kat, NULL, kaThread, &ka);
    usleep(20000);

    id<MTLBuffer> xbuf = allocBuf(dev, HID * T * 2);
    _Float16 *xinit = calloc(HID * T, 2);
    for (int i = 0; i < HID * T; i++) xinit[i] = (_Float16)(0.05f * sinf((float)i * 0.013f));
    const int tree_parent8[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
    const int tree_depth8[8]  = {0, 1, 2, 3, 1, 2, 2, 3};
    const int commit_path4[4] = {0, 1, 6, 7};
    TreeGDNPrm tp; AttnPrm ap;
    if (T == 8) buildTreePrm(&tp, &ap, tree_parent8, commit_path4, 4, 8);
    else buildChainPrm(&tp, &ap, 16, 4);

    uint32_t msgBytes = (uint32_t)(HID * T * 2);
    char err[2048] = {0};
    uint32_t ctxs[4] = {8192, 32768, 65536, 98304};
    double *tot_arr = calloc(iters, sizeof(double));
    double *lay_arr = calloc(iters, sizeof(double));
    double *hd_arr  = calloc(iters, sizeof(double));
    double *cm_arr  = calloc(iters, sizeof(double));
    BestTok best[16];

    for (int ci = 0; ci < 4; ci++) {
        uint32_t ctx = ctxs[ci];
        if (ctx > Lmax) continue;
        uint32_t p0 = ctx - (uint32_t)T;
        int depths[16];
        for (int t = 0; t < T; t++) depths[t] = (T == 8) ? tree_depth8[t] : t;
        fillRoPEForDepths((float *)P.cs.contents, p0, depths, T);
        shmBarrier(shm, &seq);

        for (int it = -5; it < iters; it++) {
            memcpy(xbuf.contents, xinit, HID * T * 2);
            double t0 = now_us();
            for (int i = 0; i < NLAYERS; i++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeHalfMixer(e, &P, &R->L[i], Lmax, xbuf, mix_send, p0, &tp, &ap);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                uint32_t sl1 = shmExchange(shm, &seq, msgBytes);
                add3AndPackANE((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                               (const _Float16 *)shm->recv_buf[sl1],
                               (_Float16 *)CAI.buf_addr(R->ane_x[i]), R->ane_xst[i], T);
                shmRelease(shm, seq);

                id<MTLCommandBuffer> cbf = [q commandBuffer];
                id<MTLComputeCommandEncoder> ef = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encodeGpuFFNSlice(ef, &P, &R->L[i], xbuf, P.ffn_y16);
                [ef endEncoding]; [cbf commit];
                if (CAI.run(1, &R->ane_bind[i], NULL, err, sizeof err) != 0) die("ANE L%d: %s", i, err);
                [cbf waitUntilCompleted];
                sumAneAndGpuFFN((const _Float16 *)CAI.buf_addr(R->ane_y[i]), R->ane_yst[i],
                                (const _Float16 *)P.ffn_y16.contents, (_Float16 *)shm->send_buf, T);
                uint32_t sl2 = shmExchange(shm, &seq, msgBytes);
                add3InPlace((_Float16 *)xbuf.contents, (const _Float16 *)shm->send_buf,
                            (const _Float16 *)shm->recv_buf[sl2], T);
                shmRelease(shm, seq);
            }
            double t_lay = now_us();
            packToANE((const _Float16 *)xbuf.contents, (_Float16 *)CAI.buf_addr(R->head_x), R->head_xst, T);
            if (CAI.run(1, &R->head_bind, NULL, err, sizeof err) != 0) die("ANE head: %s", err);
            localHeadArgmax(R, T, best);
            memcpy(shm->send_buf, best, (size_t)T * sizeof(BestTok));
            uint32_t slh = shmExchange(shm, &seq, msgBytes); // Apple TB4 UC RDMA requires send_len == posted recv_len
            const BestTok *peer_b = (const BestTok *)shm->recv_buf[slh];
            for (int t = 0; t < T; t++) if (peer_b[t].val > best[t].val) best[t] = peer_b[t];
            shmRelease(shm, seq);
            double t_hd = now_us();
            commitRank64(q, &P, R, p0, &tp);
            double t_end = now_us();
            if (it >= 0) {
                lay_arr[it] = (t_lay - t0) / 1e3;
                hd_arr[it]  = (t_hd - t_lay) / 1e3;
                cm_arr[it]  = (t_end - t_hd) / 1e3;
                tot_arr[it] = (t_end - t0) / 1e3;
            }
        }
        qsort(tot_arr, iters, sizeof(double), cmpd);
        qsort(lay_arr, iters, sizeof(double), cmpd);
        qsort(hd_arr,  iters, sizeof(double), cmpd);
        qsort(cm_arr,  iters, sizeof(double), cmpd);
        int nans = 0; const _Float16 *xp = (const _Float16 *)xbuf.contents;
        for (int k = 0; k < HID * T; k++) if (!isfinite((float)xp[k])) nans++;
        printf("LIVE_2MAC_64L_R%d_T%-2d ctx=%5u: total=%.2f ms (p10 %.2f p90 %.2f) | 64L=%.2f head+rdma=%.2f commit=%.2f | nan=%d\n",
               rank, T, ctx, tot_arr[iters/2], tot_arr[iters/10], tot_arr[iters*9/10],
               lay_arr[iters/2], hd_arr[iters/2], cm_arr[iters/2], nans);
        fflush(stdout);
    }

    // Tell helper to quit cleanly
    uint64_t qseq = ++seq;
    atomic_store_explicit(&shm->cmd_op, 3, memory_order_relaxed);
    atomic_store_explicit(&shm->cmd_seq, qseq, memory_order_release);
    while (atomic_load_explicit(&shm->ack_seq, memory_order_acquire) < qseq) {}

    atomic_store(&g_ka_stop, 1);
    pthread_join(kat, NULL);
    munmap(shm, sizeof(Tp2Shm));
    free(tot_arr); free(lay_arr); free(hd_arr); free(cm_arr); free(xinit); free(R);
    return 0;
}

int main(int argc, char **argv) {
    mach_timebase_info(&g_tb);
    if (argc < 2) die("usage: tp2_engine_64l [--delete-cache|--bench-rank64|--parity-2rank64|--rdma-shm-64l] ...");
    if (!strcmp(argv[1], "--delete-cache")) {
        if (argc < 4) die("usage: --delete-cache <del_dylib> <pkg1> [pkg2 ...]");
        void *h = dlopen(argv[2], RTLD_NOW);
        if (!h) die("dlopen %s: %s", argv[2], dlerror());
        fn_cache_del fn = dlsym(h, "coreai_delete_entries");
        if (!fn) die("dlsym coreai_delete_entries failed");
        int any_err = 0;
        for (int i = 3; i < argc; i++) {
            char err[1024] = {0};
            int32_t rc = fn(argv[i], err, sizeof err);
            printf("DELETE_CACHE %s -> rc=%d %s\n", argv[i], rc, rc == 0 ? "ok" : err);
            if (rc != 0) any_err = 1;
        }
        return any_err;
    }

    loadCAI();
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *merr = nil;
    NSString *metalSrc = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&merr];
    if (!metalSrc) die("read metal %s: %s", argv[2], merr.localizedDescription.UTF8String);

    if (!strcmp(argv[1], "--bench-rank64")) {
        if (argc < 8) die("usage: --bench-rank64 <metal> <rank_dir> <rank> <T> <iters> <Lmax>");
        return runBenchRank64(dev, q, metalSrc, @(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), (uint32_t)atoi(argv[7]));
    } else if (!strcmp(argv[1], "--parity-2rank64")) {
        if (argc < 7) die("usage: --parity-2rank64 <metal> <model64_dir> <embed_npy> <cases_dir> <max_gen>");
        return runParity2Rank64(dev, q, metalSrc, @(argv[3]), argv[4], @(argv[5]), atoi(argv[6]));
    } else if (!strcmp(argv[1], "--parity-chunk")) {
        if (argc < 8) die("usage: --parity-chunk <metal> <model64_dir> <embed_npy> <cases_dir> <chunk> <max_gen>");
        return runParityChunk(dev, q, metalSrc, @(argv[3]), argv[4], @(argv[5]), atoi(argv[6]), atoi(argv[7]));
    } else if (!strcmp(argv[1], "--parity-heads")) {
        if (argc < 6) die("usage: --parity-heads <metal> <model64_dir> <cases_dir> <max_gen>");
        return runParityHeads(@(argv[3]), @(argv[4]), atoi(argv[5]));
    } else if (!strcmp(argv[1], "--verify-c0")) {
        if (argc < 5) die("usage: --verify-c0 <metal> <model64_dir> <ref_dir>");
        return runVerifyC0(dev, q, metalSrc, @(argv[3]), @(argv[4]));
    } else if (!strcmp(argv[1], "--verify-layer")) {
        if (argc < 6) die("usage: --verify-layer <metal> <model64_dir> <ref_dir> <L>");
        return runVerifyLayerMixer(dev, q, metalSrc, @(argv[3]), @(argv[4]), atoi(argv[5]));
    } else if (!strcmp(argv[1], "--rdma-shm-64l")) {
        if (argc < 9) die("usage: --rdma-shm-64l <metal> <rank_dir> <rank> <shm_name> <T> <iters> <Lmax>");
        return runRdmaShm64(dev, q, metalSrc, @(argv[3]), atoi(argv[4]), argv[5], atoi(argv[6]), atoi(argv[7]), (uint32_t)atoi(argv[8]));
    }
    die("unknown mode %s", argv[1]);
    return 1;
}
